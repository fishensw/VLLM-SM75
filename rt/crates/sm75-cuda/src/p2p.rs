//! N×N GPU P2P peer-access topology matrix, hierarchical 2-level `PIX + NODE` domain
//! mapping (`pix_group_size = 2` on 4× Tesla T10 Switchtec 4052 pairs, `pix_group_size = 4`
//! + `node_group_id ∈ {0, 1}` on 8× Tesla T10 dual-root-complex hosts), and fixed-capacity
//! UVA Peer handle tables (up to `MAX_P2P_PEERS = 8`).

use crate::ffi::{
    CudartApi, CUDA_ERROR_NOT_READY, CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED,
    CUDA_EVENT_DISABLE_TIMING, CUDA_MEMCPY_DEFAULT, CUDA_MEMCPY_DEVICE_TO_DEVICE,
    CUDA_MEMCPY_DEVICE_TO_HOST, CUDA_MEMCPY_HOST_TO_DEVICE, CUDA_STREAM_NON_BLOCKING, CUDA_SUCCESS,
};
use crate::graph::is_thread_local_capture_active;
use crate::runtime::{
    cuda_check, ensure_cuda_module_loading_eager, AlignedHostAlloc,
    CudaEvent, CudaRuntime, CudaStream, HOST_BUFFER_ALIGNMENT,
};
use libc::{c_int, c_uint, c_void};
use parking_lot::Mutex;
use sm75_aot_sys::{Sm75AotLibrary, SM75_OK};
use sm75_core::{Result, Sm75Error};
use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicU8, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex as StdMutex, OnceLock, Weak};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

/// Maximum GPUs supported by Direct UVA P2P collectives and peer handle tables.
pub const MAX_P2P_PEERS: usize = 8;

/// Minimum FP16 element count for routing Prefill collectives to lossless Direct/Hier P2P AR.
pub const PREFILL_FP16_P2P_MIN_ELEMS: usize = 4096;

/// Minimum FP16 element count for routing opt-in `PrecisionMode::Int8Speed` Prefill collectives
/// to packed INT8 Group-128 transport (must also satisfy `(num_elems & 127) == 0`).
pub const PREFILL_INT8_AR_MIN_ELEMS: usize = 8192;

/// Number of pipelined device-side INT8 staging ring slots per direction (D2H + H2D) in
/// [`HostPinnedAsyncArEngine`] (`4 × 2 × 1,081,344 B = 8.25 MiB/GPU`, lazy-allocated only on
/// first INT8 AR call so default `PrecisionMode::Fp16Quality` pays 0 B VRAM).
pub const INT8_AR_RING_SLOTS: usize = 4;

/// Maximum FP16 elements per chunk in the bounded INT8 device staging ring (`1,048,576` elems =
/// `2 MiB` FP16 -> `1,081,344 B = 1.03125 MiB` packed INT8-g128).
pub const INT8_AR_RING_SLOT_MAX_ELEMS: usize = 1_048_576;

/// Packed byte footprint of one 128-element INT8 group (`128 × i8 + 1 × f32 = 132 B`).
pub const INT8_AR_GROUP_BYTES: usize = 132;

/// Maximum FP16 elements processed in a single pass of [`HostPinnedAsyncArEngine`] INT8-g128
/// AllReduce (`16 × 1,048,576 = 16,777,216` elems; larger payloads auto-tile seamlessly).
pub const INT8_AR_MAX_PASS_ELEMS: usize =
    HOST_PINNED_ASYNC_AR_MAX_CHUNKS * INT8_AR_RING_SLOT_MAX_ELEMS;

/// Exact packed byte length for `num_elems` (multiple of 128) in dual-section INT8-g128 layout:
/// `[q_i8[0..num_elems) | scale_f32[0..num_elems/128)]` (`132 B` per `128` elements).
#[inline]
pub const fn int8_ar_packed_bytes(num_elems: usize) -> usize {
    (num_elems / 128) * INT8_AR_GROUP_BYTES
}

/// Policy parsed from `SM75_ENABLE_P2P_DMA` (v0.2.1.0 Contract C-001b / C-002: default `"auto"`,
/// preserving explicit `"0"`, `"1"`, `"pinned"`, and `"direct"` overrides; strictly 100% lossless
/// FP16 collectives).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum P2pDmaMode {
    /// Automatically choose lossless FP16 `p2p_tp4_direct_rs_push4` (PCIe-Switch full-mesh P2P),
    /// 16-chunk AVX-512F/AVX2+F16C `HostPinnedPipe` (Xeon PHB/NODE cross-RC), 2-level PIX+NODE
    /// `p2p_hier_pix_node_ar` / `p2p_dma_*`, or NCCL FP16 fallback.
    Auto,
    /// Explicitly enabled (`SM75_ENABLE_P2P_DMA=1`).
    Enabled,
    /// Explicitly disabled (`SM75_ENABLE_P2P_DMA=0`): always use lossless NCCL FP16 on Prefill.
    Disabled,
    /// Explicitly select lossless FP16 `HostPinnedPipe` (`SM75_ENABLE_P2P_DMA=pinned|host_pinned`).
    Pinned,
    /// Explicitly select lossless FP16 `Tp4DirectRsPush4` (`SM75_ENABLE_P2P_DMA=direct`).
    Direct,
}

impl P2pDmaMode {
    /// Parse an optional `SM75_ENABLE_P2P_DMA` value (defaults to [`Self::Auto`]).
    pub fn parse_env_value(raw: Option<&str>) -> Self {
        match raw.map(str::trim).map(str::to_ascii_lowercase).as_deref() {
            Some("0" | "false" | "no" | "off" | "disabled") => Self::Disabled,
            Some("1" | "true" | "yes" | "on" | "enabled" | "force") => Self::Enabled,
            Some("pinned" | "host_pinned" | "host-pinned" | "hostpinned") => Self::Pinned,
            Some("direct" | "uva" | "push4") => Self::Direct,
            _ => Self::Auto,
        }
    }

    /// Read `SM75_ENABLE_P2P_DMA` from the process environment (default: [`Self::Auto`]).
    pub fn from_env() -> Self {
        let raw = std::env::var("SM75_ENABLE_P2P_DMA").ok();
        Self::parse_env_value(raw.as_deref())
    }

    /// Parse a typed tuning string from `sm75_core::tuning::EffectiveRuntimeConfig`.
    pub fn from_tuning_str(raw: &str) -> Self {
        Self::parse_env_value(Some(raw))
    }

    #[inline]
    pub fn is_enabled_or_auto(self) -> bool {
        !matches!(self, Self::Disabled)
    }

    #[inline]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Enabled => "1",
            Self::Disabled => "0",
            Self::Pinned => "pinned",
            Self::Direct => "direct",
        }
    }
}

/// Selected lossless FP16 Prefill AllReduce transport route (Contract C-001b / C-002 P0-1).
/// Strictly forbids any lossy FP8/INT8 AllReduce compression.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PrefillCollectiveRoute {
    /// Full-mesh PCIe-Switch P2P 1-hop Reduce-Scatter + Push4 lossless FP16 AllReduce.
    Tp4DirectRsPush4,
    /// 16-chunk AVX-512F/AVX2+F16C Pipelined Pinned-RAM Full-Duplex D2H + Balanced FP32 Sum + H2D.
    HostPinnedPipe,
    /// Dual-RC 2-level PIX SM-UVA + Cross-RC Copy-Engine DMA lossless FP16 AllReduce.
    HierPixNodeAr { intra_group_size: u32 },
    /// Lossless FP16 Copy-Engine DMA collective (`p2p_dma_reducescatter` / `p2p_dma_allgather`).
    CopyEngineDma,
    /// Lossless FP16 NCCL AllReduce fallback.
    NcclFp16,
}

/// Deterministic Prefill lossless FP16 AllReduce route selector (legacy 9-arg signature preserved
/// for backwards compatibility; prefer [`select_prefill_fp16_ar_route_v2`] on new callers).
#[allow(clippy::too_many_arguments)]
pub fn select_prefill_fp16_ar_route(
    mode: P2pDmaMode,
    world_size: usize,
    num_elems: usize,
    all_pairs_connected: bool,
    intra_pix_ok: bool,
    pix_group_size: u32,
    has_tp4_direct_rs_push4: bool,
    has_hier_pix_node_ar: bool,
    has_copy_engine_dma: bool,
) -> PrefillCollectiveRoute {
    if matches!(mode, P2pDmaMode::Disabled)
        || world_size <= 1
        || num_elems < PREFILL_FP16_P2P_MIN_ELEMS
    {
        return PrefillCollectiveRoute::NcclFp16;
    }

    if matches!(mode, P2pDmaMode::Pinned) && matches!(world_size, 2 | 4 | 8) {
        return PrefillCollectiveRoute::HostPinnedPipe;
    }

    // 1. Full-mesh P2P (e.g. 4x T10 Switchtec full-P2P, TP2/TP4/TP8): 1-hop Direct RS+Push4 FP16.
    if all_pairs_connected && has_tp4_direct_rs_push4 && matches!(world_size, 2 | 4 | 8) {
        return PrefillCollectiveRoute::Tp4DirectRsPush4;
    }

    if matches!(mode, P2pDmaMode::Direct) {
        return PrefillCollectiveRoute::NcclFp16;
    }

    // 2. Dual-RC / non-full-mesh P2P (or when Push4 symbol unavailable): 2-level PIX+NODE FP16 AR.
    let intra = pix_group_size.max(1) as usize;
    if intra_pix_ok
        && has_hier_pix_node_ar
        && intra >= 2
        && intra < world_size
        && world_size % intra == 0
    {
        return PrefillCollectiveRoute::HierPixNodeAr {
            intra_group_size: pix_group_size,
        };
    }

    // 3. Copy-Engine DMA fallback when available.
    if has_copy_engine_dma {
        return PrefillCollectiveRoute::CopyEngineDma;
    }

    // 4. Lossless NCCL FP16 fallback.
    PrefillCollectiveRoute::NcclFp16
}

/// Topology-aware Prefill lossless FP16 AllReduce route selector (Frozen Contract `C-001b`).
///
/// Distinguishes genuine PCIe-Switch full-mesh fabrics (where SM UVA `Tp4DirectRsPush4` runs at
/// switch line rate) from Xeon PHB/NODE cross-root-complex hosts (where 16-chunk AVX-512F/AVX2
/// `HostPinnedPipe` beats NCCL by 1.5x and SM UVA by 5.4x with 0% SM occupancy and 86.7% GEMM
/// overlap). Strictly 100% lossless FP16; Decode CUDA Graph hot paths never call this.
#[allow(clippy::too_many_arguments)]
pub fn select_prefill_fp16_ar_route_v2(
    mode: P2pDmaMode,
    world_size: usize,
    num_elems: usize,
    has_pcie_switch_full_mesh: bool,
    all_pairs_connected: bool,
    intra_pix_ok: bool,
    pix_group_size: u32,
    has_tp4_direct_rs_push4: bool,
    has_hier_pix_node_ar: bool,
    has_host_pinned_pipe: bool,
    has_copy_engine_dma: bool,
) -> PrefillCollectiveRoute {
    if matches!(mode, P2pDmaMode::Disabled)
        || world_size <= 1
        || num_elems < PREFILL_FP16_P2P_MIN_ELEMS
    {
        return PrefillCollectiveRoute::NcclFp16;
    }

    match mode {
        P2pDmaMode::Disabled => PrefillCollectiveRoute::NcclFp16,
        P2pDmaMode::Direct => {
            if all_pairs_connected && has_tp4_direct_rs_push4 && matches!(world_size, 2 | 4 | 8) {
                PrefillCollectiveRoute::Tp4DirectRsPush4
            } else {
                PrefillCollectiveRoute::NcclFp16
            }
        }
        P2pDmaMode::Pinned => {
            if has_host_pinned_pipe && matches!(world_size, 2 | 4 | 8) {
                PrefillCollectiveRoute::HostPinnedPipe
            } else {
                PrefillCollectiveRoute::NcclFp16
            }
        }
        P2pDmaMode::Auto | P2pDmaMode::Enabled => {
            if has_pcie_switch_full_mesh
                && all_pairs_connected
                && has_tp4_direct_rs_push4
                && matches!(world_size, 2 | 4 | 8)
            {
                return PrefillCollectiveRoute::Tp4DirectRsPush4;
            }
            if has_host_pinned_pipe && matches!(world_size, 2 | 4 | 8) {
                return PrefillCollectiveRoute::HostPinnedPipe;
            }
            let intra = pix_group_size.max(1) as usize;
            if intra_pix_ok
                && has_hier_pix_node_ar
                && intra >= 2
                && intra < world_size
                && world_size % intra == 0
            {
                return PrefillCollectiveRoute::HierPixNodeAr {
                    intra_group_size: pix_group_size,
                };
            }
            if has_copy_engine_dma {
                return PrefillCollectiveRoute::CopyEngineDma;
            }
            PrefillCollectiveRoute::NcclFp16
        }
    }
}

/// Half-mesh & Dual-RC aware Prefill lossless FP16 AllReduce route selector (Issue #20 fix).
///
/// When `all_pairs_connected && !dual_root_complex` (even if `has_pcie_switch_full_mesh == false`,
/// e.g. 4×Switchtec `pix=2` half-mesh pairs on single-RC or intra-socket islands), `Auto` selects
/// `Tp4DirectRsPush4` (`direct_p2p`) instead of collapsing to `HostPinnedPipe` (-30% prefill cliff!).
#[allow(clippy::too_many_arguments)]
pub fn select_prefill_fp16_ar_route_v3(
    mode: P2pDmaMode,
    world_size: usize,
    num_elems: usize,
    has_pcie_switch_full_mesh: bool,
    all_pairs_connected: bool,
    dual_root_complex: bool,
    intra_pix_ok: bool,
    pix_group_size: u32,
    has_tp4_direct_rs_push4: bool,
    has_hier_pix_node_ar: bool,
    has_host_pinned_pipe: bool,
    has_copy_engine_dma: bool,
) -> PrefillCollectiveRoute {
    let direct_eligible =
        has_pcie_switch_full_mesh || (all_pairs_connected && !dual_root_complex);
    select_prefill_fp16_ar_route_v2(
        mode,
        world_size,
        num_elems,
        direct_eligible,
        all_pairs_connected,
        intra_pix_ok,
        pix_group_size,
        has_tp4_direct_rs_push4,
        has_hier_pix_node_ar,
        has_host_pinned_pipe,
        has_copy_engine_dma,
    )
}

/// Auto-select the preferred lossless C-202 [`PrefillArRoute`] directly from a probed
/// [`P2pTopologyMatrix`], ensuring half-mesh single-RC hosts (`all_pairs_ok && !dual_root_complex`)
/// select `DirectP2pButterfly` instead of falling back to `HostPinnedAsyncCoarse`.
pub fn select_prefill_ar_route_auto(
    topology: &P2pTopologyMatrix,
    switch_full_mesh: bool,
    has_ce_p2p: bool,
) -> PrefillArRoute {
    let n = topology.world_size();
    if !matches!(n, 2 | 4 | 8) || !has_ce_p2p {
        return PrefillArRoute::HostPinnedAsyncCoarse;
    }
    let all_pairs = topology.all_pairs_connected();
    let dual_rc = topology.is_dual_root_complex();
    if all_pairs && (switch_full_mesh || !dual_rc) {
        return PrefillArRoute::DirectP2pButterfly;
    }
    if topology.intra_pix_ok() && topology.pix_group_size() >= 2 && matches!(n, 4 | 8) {
        return PrefillArRoute::HierP2pHostPinned;
    }
    if all_pairs && n == 2 {
        return PrefillArRoute::DirectP2pButterfly;
    }
    PrefillArRoute::HostPinnedAsyncCoarse
}

/// Inspect `/sys/bus/pci/devices/*/..` ancestor chains for `device_ids` and return `true` ONLY
/// when ALL GPUs share a real PCIe Switch parent beyond the root host bridge (`lca_depth >= 2`).
///
/// On Xeon multi-Root-Complex (`PHB`/`NODE`) hosts with zero PCIe Switch, cross-RC pairs have
/// `lca_depth == 0` and same-RC PHB pairs have `lca_depth == 1`, so this returns `false` and
/// directs Prefill collectives to `HostPinnedPipe` instead of choking SM UVA reads.
pub fn has_pcie_switch_full_mesh(runtime: &CudaRuntime, device_ids: &[i32]) -> bool {
    if device_ids.len() < 2 || runtime.is_mock() || !Path::new("/sys/bus/pci/devices").is_dir() {
        return false;
    }
    let paths: Vec<Option<PathBuf>> = device_ids
        .iter()
        .map(|&dev| {
            query_device_pci_bdf(runtime, dev).and_then(|bdf| resolve_sysfs_pci_device_path(&bdf))
        })
        .collect();
    has_pcie_switch_full_mesh_from_paths(&paths)
}

fn has_pcie_switch_full_mesh_from_paths(pci_paths: &[Option<PathBuf>]) -> bool {
    let n = pci_paths.len();
    if n < 2 {
        return false;
    }
    let mut chains: Vec<Vec<String>> = Vec::with_capacity(n);
    for p in pci_paths {
        let Some(path) = p.as_deref() else {
            return false;
        };
        let chain = pci_ancestor_chain(path);
        if chain.len() < 2 {
            return false;
        }
        chains.push(chain);
    }
    for i in 0..n {
        for j in (i + 1)..n {
            if pci_lca_depth(&chains[i], &chains[j]) < 2 {
                return false;
            }
        }
    }
    true
}

/// Returns `true` when `device_ids` has an even length `>= 2` and every adjacent pair
/// `(2k, 2k + 1)` shares a physical PCIe Switch upstream bridge (`pci_lca_depth >= 2`,
/// e.g. G292 4×Switchtec `pix=2` half-mesh or full-mesh PCIe Switch).
///
/// Returns `false` on direct CPU Root-Complex (`PHB` / `NODE`-only) platforms such as
/// X299 4×T10 where concurrent cross-root-port P2P DMA (`DirectP2pButterfly`) throttles
/// through the CPU mesh and `HostPinnedPipelined` is ~2× faster.
pub fn has_pcie_switch_pairs(runtime: &CudaRuntime, device_ids: &[i32]) -> bool {
    if device_ids.len() < 2
        || (device_ids.len() & 1) != 0
        || runtime.is_mock()
        || !Path::new("/sys/bus/pci/devices").is_dir()
    {
        return false;
    }
    let paths: Vec<Option<PathBuf>> = device_ids
        .iter()
        .map(|&dev| {
            query_device_pci_bdf(runtime, dev).and_then(|bdf| resolve_sysfs_pci_device_path(&bdf))
        })
        .collect();
    has_pcie_switch_pairs_from_paths(&paths)
}

fn has_pcie_switch_pairs_from_paths(pci_paths: &[Option<PathBuf>]) -> bool {
    let n = pci_paths.len();
    if n < 2 || (n & 1) != 0 {
        return false;
    }
    let mut chains: Vec<Vec<String>> = Vec::with_capacity(n);
    for p in pci_paths {
        let Some(path) = p.as_deref() else {
            return false;
        };
        let chain = pci_ancestor_chain(path);
        if chain.len() < 2 {
            return false;
        }
        chains.push(chain);
    }
    for pair in (0..n).step_by(2) {
        if pci_lca_depth(&chains[pair], &chains[pair + 1]) < 2 {
            return false;
        }
    }
    true
}

/* ========================================================================= */
/* HostPinnedAllReduceState (Frozen Contract C-001b) & HostPinnedDcpState    */
/* 100% Lossless FP16 + Balanced FP32 Sum (a+b)+(c+d), Double-Buffered [2],  */
/* 16-Chunk Full-Duplex D2H + Runtime SIMD (AVX-512F / AVX2+F16C) + H2D      */
/* ========================================================================= */

const CUDA_HOST_ALLOC_PORTABLE: c_uint = 0x01;
const HOST_PINNED_AR_CHUNKS: usize = 16;
/// 4-slot ring for `HostPinnedAllReduceState` (eliminates `begin_allgather_d2h` `epoch > 2` reuse stalls).
pub const HOST_PINNED_AR_SLOTS: usize = 4;
const HOST_PINNED_AR_SLOT_MASK: usize = HOST_PINNED_AR_SLOTS - 1;
const HOST_PINNED_DCP_SLOTS: usize = 2;
const HOST_PINNED_AG_CHUNKS: usize = 4;
const HOST_PINNED_DCP_CHUNKS: usize = 8;

/// Short `cudaEventQuery` spin budget before falling back to `cudaEventSynchronize`
/// (preserves `cudaDeviceScheduleBlockingSync` P8 idle power drop on Tesla T10 while
/// avoiding ~0.7 ms OS IRQ/futex sleep during active prefill collectives).
const FAST_EVENT_SYNC_SPINS: usize = 32_768;

/// Short atomic spin budget for cross-thread `CoarseSp4CommWorker` / ticket handoff
/// before parking on `Condvar::wait` (0% CPU when idle, <1 us wake when active).
const FAST_WORKER_HANDOFF_SPINS: usize = 16_384;

/// Low-latency event wait using `cudaEventQuery` spin-then-sleep fallback.
#[inline]
unsafe fn fast_event_sync(rt: &CudartApi, ev: *mut c_void, ctx: &str) -> Result<()> {
    if ev.is_null() {
        return Ok(());
    }
    for _ in 0..FAST_EVENT_SYNC_SPINS {
        let rc = (rt.event_query)(ev);
        if rc == CUDA_SUCCESS {
            return Ok(());
        }
        if rc != CUDA_ERROR_NOT_READY {
            return cuda_check(rc, ctx);
        }
        std::hint::spin_loop();
    }
    cuda_check((rt.event_synchronize)(ev), ctx)
}

/// Public low-latency [`CudaEvent`] wait helper using `cudaEventQuery` spin-then-sleep.
///
/// Spins up to `32_768` iterations on `cudaEventQuery` (~1 us latency under
/// `cudaDeviceScheduleBlockingSync`), then falls back to `cudaEventSynchronize` so idle
/// GPUs still drop to P8. Returns `Ok(())` immediately for mock CUDA events.
pub fn fast_event_sync_event(ev: &CudaEvent) -> Result<()> {
    if ev.raw().is_null() {
        return Ok(());
    }
    if let Some(rt) = standalone_cudart() {
        unsafe { fast_event_sync(rt, ev.raw(), "cudaEventSynchronize(fast_event_sync_event)") }
    } else {
        ev.synchronize()
    }
}

/// Parse an optional `SM75_HOST_COMM_ASYNC` value (default: `true`; `"0"|"false"|"no"|"off"|"disabled"` disables).
pub fn parse_host_comm_async_env(raw: Option<&str>) -> bool {
    !matches!(
        raw.map(str::trim).map(str::to_ascii_lowercase).as_deref(),
        Some("0" | "false" | "no" | "off" | "disabled")
    )
}

fn host_comm_async_from_env() -> bool {
    let raw = std::env::var("SM75_HOST_COMM_ASYNC").ok();
    parse_host_comm_async_env(raw.as_deref())
}

#[repr(align(64))]
struct CacheAlignedAtomicU64(AtomicU64);

impl CacheAlignedAtomicU64 {
    #[inline]
    fn new(v: u64) -> Self {
        Self(AtomicU64::new(v))
    }
}

struct AbortableBarrierState {
    generation: u64,
    arrived: usize,
    fault_reason: Option<String>,
}

/// Reusable multi-rank host barrier with atomic fault propagation so a CUDA or host error
/// on any single rank immediately wakes all remaining ranks with `Err(Sm75Error::Cuda)`
/// instead of spinning forever at 100% CPU.
pub struct AbortableBarrier {
    world_size: usize,
    faulted: Arc<AtomicBool>,
    gen_atomic: AtomicU64,
    state: StdMutex<AbortableBarrierState>,
    cv: Condvar,
}

impl std::fmt::Debug for AbortableBarrier {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AbortableBarrier")
            .field("world_size", &self.world_size)
            .field("aborted", &self.is_aborted())
            .field("generation", &self.gen_atomic.load(Ordering::Relaxed))
            .finish()
    }
}

impl AbortableBarrier {
    pub fn new(world_size: usize) -> Self {
        Self::with_fault_flag(world_size, Arc::new(AtomicBool::new(false)))
    }

    pub fn with_fault_flag(world_size: usize, faulted: Arc<AtomicBool>) -> Self {
        Self {
            world_size: world_size.max(1),
            faulted,
            gen_atomic: AtomicU64::new(0),
            state: StdMutex::new(AbortableBarrierState {
                generation: 0,
                arrived: 0,
                fault_reason: None,
            }),
            cv: Condvar::new(),
        }
    }

    #[inline]
    pub fn world_size(&self) -> usize {
        self.world_size
    }

    #[inline]
    pub fn fault_flag(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.faulted)
    }

    #[inline]
    pub fn is_aborted(&self) -> bool {
        self.faulted.load(Ordering::Acquire)
    }

    /// Trip the shared fault flag and wake every blocked rank immediately.
    pub fn abort(&self, reason: impl Into<String>) {
        self.faulted.store(true, Ordering::SeqCst);
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if guard.fault_reason.is_none() {
            guard.fault_reason = Some(reason.into());
        }
        self.cv.notify_all();
    }

    /// Clear any previous fault state once all ranks have exited the aborted collective.
    pub fn reset(&self) {
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        guard.arrived = 0;
        guard.fault_reason = None;
        guard.generation = guard.generation.wrapping_add(1);
        self.gen_atomic.store(guard.generation, Ordering::Release);
        self.faulted.store(false, Ordering::SeqCst);
    }

    /// Wait until all `world_size` ranks arrive OR any rank calls [`Self::abort`].
    pub fn wait(&self) -> Result<()> {
        if self.faulted.load(Ordering::Acquire) {
            let guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
            let reason = guard
                .fault_reason
                .clone()
                .unwrap_or_else(|| "peer rank faulted".to_string());
            return Err(Sm75Error::Cuda {
                code: -1,
                msg: format!("AbortableBarrier aborted: {reason}"),
            });
        }
        if self.world_size <= 1 {
            return Ok(());
        }
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if self.faulted.load(Ordering::Acquire) {
            let reason = guard
                .fault_reason
                .clone()
                .unwrap_or_else(|| "peer rank faulted".to_string());
            return Err(Sm75Error::Cuda {
                code: -1,
                msg: format!("AbortableBarrier aborted: {reason}"),
            });
        }
        let my_gen = guard.generation;
        guard.arrived += 1;
        if guard.arrived >= self.world_size {
            guard.arrived = 0;
            guard.generation = my_gen.wrapping_add(1);
            self.gen_atomic.store(guard.generation, Ordering::Release);
            self.cv.notify_all();
            return Ok(());
        }
        while guard.generation == my_gen {
            if self.faulted.load(Ordering::Acquire) {
                let reason = guard
                    .fault_reason
                    .clone()
                    .unwrap_or_else(|| "peer rank faulted".to_string());
                return Err(Sm75Error::Cuda {
                    code: -1,
                    msg: format!("AbortableBarrier aborted while waiting: {reason}"),
                });
            }
            let (g, _) = self
                .cv
                .wait_timeout(guard, Duration::from_millis(2))
                .unwrap_or_else(|e| e.into_inner());
            guard = g;
        }
        Ok(())
    }
}

/// Fault-aware replacement for unbounded `while slot.load(Acquire) < target { spin_loop(); }`.
/// Spins briefly for sub-microsecond active-prefill latency, then backs off cleanly while polling
/// `faulted` so a single-rank CUDA failure wakes all peers without burning 100% CPU forever.
#[inline]
fn wait_epoch_abortable(
    slot: &AtomicU64,
    target: u64,
    faulted: &AtomicBool,
    ctx: &str,
) -> Result<()> {
    if faulted.load(Ordering::Acquire) {
        return Err(Sm75Error::Cuda {
            code: -1,
            msg: format!("collective aborted by peer fault while waiting on {ctx}"),
        });
    }
    if target == 0 || slot.load(Ordering::Acquire) >= target {
        if faulted.load(Ordering::Acquire) {
            return Err(Sm75Error::Cuda {
                code: -1,
                msg: format!("collective aborted by peer fault while waiting on {ctx}"),
            });
        }
        return Ok(());
    }
    for _ in 0..FAST_WORKER_HANDOFF_SPINS {
        if faulted.load(Ordering::Acquire) {
            return Err(Sm75Error::Cuda {
                code: -1,
                msg: format!("collective aborted by peer fault while waiting on {ctx}"),
            });
        }
        if slot.load(Ordering::Acquire) >= target {
            if faulted.load(Ordering::Acquire) {
                return Err(Sm75Error::Cuda {
                    code: -1,
                    msg: format!("collective aborted by peer fault while waiting on {ctx}"),
                });
            }
            return Ok(());
        }
        std::hint::spin_loop();
    }
    let mut yields: u32 = 0;
    loop {
        if faulted.load(Ordering::Acquire) {
            return Err(Sm75Error::Cuda {
                code: -1,
                msg: format!("collective aborted by peer fault while waiting on {ctx}"),
            });
        }
        if slot.load(Ordering::Acquire) >= target {
            if faulted.load(Ordering::Acquire) {
                return Err(Sm75Error::Cuda {
                    code: -1,
                    msg: format!("collective aborted by peer fault while waiting on {ctx}"),
                });
            }
            return Ok(());
        }
        if yields < 64 {
            thread::yield_now();
            yields += 1;
        } else {
            thread::sleep(Duration::from_micros(50));
        }
    }
}

/// Parse a Linux sysfs CPU list string (e.g. `"0-15,32-47"`) into sorted CPU indices.
pub fn parse_linux_cpulist(raw: &str) -> Vec<usize> {
    let mut cpus = Vec::new();
    for tok in raw.trim().split(',') {
        let t = tok.trim();
        if t.is_empty() {
            continue;
        }
        if let Some((a, b)) = t.split_once('-') {
            if let (Ok(start), Ok(end)) = (a.trim().parse::<usize>(), b.trim().parse::<usize>()) {
                if start <= end && end < 4096 {
                    cpus.extend(start..=end);
                }
            }
        } else if let Ok(c) = t.parse::<usize>() {
            if c < 4096 {
                cpus.push(c);
            }
        }
    }
    cpus.sort_unstable();
    cpus.dedup();
    cpus
}

/// Best-effort bind the calling OS thread to CPUs belonging to Linux NUMA node `numa_node`
/// (`/sys/devices/system/node/node<N>/cpulist`). Safe no-op on non-Linux hosts.
pub fn bind_current_thread_to_numa_node(numa_node: i32) -> bool {
    if numa_node < 0 {
        return false;
    }
    #[cfg(target_os = "linux")]
    {
        let path = format!("/sys/devices/system/node/node{numa_node}/cpulist");
        let Ok(raw) = std::fs::read_to_string(&path) else {
            return false;
        };
        let cpus = parse_linux_cpulist(&raw);
        if cpus.is_empty() {
            return false;
        }
        unsafe {
            let mut set: libc::cpu_set_t = std::mem::zeroed();
            libc::CPU_ZERO(&mut set);
            let mut added = 0usize;
            for cpu in cpus {
                if cpu < libc::CPU_SETSIZE as usize {
                    libc::CPU_SET(cpu, &mut set);
                    added += 1;
                }
            }
            if added == 0 {
                return false;
            }
            libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set) == 0
        }
    }
    #[cfg(not(target_os = "linux"))]
    {
        false
    }
}

fn query_device_numa_nodes(runtime: &CudaRuntime, device_ids: &[i32]) -> Vec<i32> {
    if runtime.is_mock() || !Path::new("/sys/bus/pci/devices").is_dir() {
        return vec![0; device_ids.len()];
    }
    device_ids
        .iter()
        .map(|&dev| {
            query_device_pci_bdf(runtime, dev)
                .and_then(|bdf| sm75_core::read_pci_bdf_numa_node(&bdf))
                .unwrap_or(0)
        })
        .collect()
}

/// Query the host NUMA node ID for a single CUDA device (returns `0` in mock mode or when sysfs
/// NUMA metadata is unavailable).
pub fn query_device_numa_node(runtime: &CudaRuntime, device_id: i32) -> i32 {
    if runtime.is_mock() || !Path::new("/sys/bus/pci/devices").is_dir() {
        return 0;
    }
    query_device_pci_bdf(runtime, device_id)
        .and_then(|bdf| sm75_core::read_pci_bdf_numa_node(&bdf))
        .unwrap_or(0)
        .max(0)
}

struct PortablePinnedBytes {
    ptr: *mut u8,
    #[allow(dead_code)]
    cap_bytes: usize,
    _mock_backing: Option<AlignedHostAlloc>,
    is_real_cuda: bool,
}

// SAFETY: Exclusively owned portable CUDA pinned host memory (or aligned heap memory in MockCpu),
// accessed across worker threads only at disjoint slices/epochs guarded by acquire/release gates.
unsafe impl Send for PortablePinnedBytes {}
unsafe impl Sync for PortablePinnedBytes {}

impl PortablePinnedBytes {
    fn allocate(runtime: &CudaRuntime, bytes: usize) -> Result<Self> {
        let cap_bytes = bytes.max(256);
        if let Some(rt) = runtime.cudart.as_ref() {
            // Ensure standalone CUDART is warmed while creating pinned state.
            let _ = standalone_cudart();
            let mut ptr: *mut c_void = std::ptr::null_mut();
            cuda_check(
                unsafe { (rt.host_alloc)(&mut ptr, cap_bytes, CUDA_HOST_ALLOC_PORTABLE) },
                "cudaHostAlloc(Portable)",
            )?;
            if ptr.is_null() {
                return Err(Sm75Error::Cuda {
                    code: 2,
                    msg: format!("cudaHostAlloc(Portable) returned null for {cap_bytes} bytes"),
                });
            }
            unsafe {
                std::ptr::write_bytes(ptr as *mut u8, 0, cap_bytes);
            }
            Ok(Self {
                ptr: ptr as *mut u8,
                cap_bytes,
                _mock_backing: None,
                is_real_cuda: true,
            })
        } else {
            let backing = AlignedHostAlloc::new_zeroed(cap_bytes, HOST_BUFFER_ALIGNMENT)?;
            let ptr = backing.as_ptr() as *mut u8;
            Ok(Self {
                ptr,
                cap_bytes,
                _mock_backing: Some(backing),
                is_real_cuda: false,
            })
        }
    }

    /// Allocate pinned memory with NUMA-local first-touch by binding a short-lived allocator
    /// thread to `numa_node` on Linux so `cudaHostAlloc` + page zeroing pins physical DMA pages
    /// onto that socket's local DDR4 controller.
    fn allocate_on_numa(
        runtime: &CudaRuntime,
        bytes: usize,
        numa_node: Option<i32>,
    ) -> Result<Self> {
        #[cfg(target_os = "linux")]
        if let Some(node) = numa_node.filter(|&n| n >= 0) {
            if !runtime.is_mock() {
                return thread::scope(|s| {
                    let h = s.spawn(move || {
                        let _ = bind_current_thread_to_numa_node(node);
                        Self::allocate(runtime, bytes)
                    });
                    h.join().unwrap_or_else(|_| {
                        Err(Sm75Error::Cuda {
                            code: -1,
                            msg: format!("NUMA allocator thread panicked for node {node}"),
                        })
                    })
                });
            }
        }
        let _ = numa_node;
        Self::allocate(runtime, bytes)
    }

    /// Touch `[byte_off .. byte_off + byte_len)` page-by-page (4 KiB stride) on the calling
    /// thread to reinforce NUMA-local TLB/page residency for a rank's owned slice.
    fn first_touch_slice(&self, byte_off: usize, byte_len: usize) {
        if self.ptr.is_null() || byte_len == 0 || byte_off >= self.cap_bytes {
            return;
        }
        let end = byte_off.saturating_add(byte_len).min(self.cap_bytes);
        let mut off = byte_off;
        while off < end {
            unsafe {
                let p = self.ptr.add(off);
                let v = std::ptr::read_volatile(p);
                std::ptr::write_volatile(p, v);
            }
            off = off.saturating_add(4096);
        }
    }

    #[inline]
    fn as_mut_u16(&self) -> *mut u16 {
        self.ptr as *mut u16
    }

    #[inline]
    fn as_const_u16(&self) -> *const u16 {
        self.ptr as *const u16
    }

    #[inline]
    fn as_mut_f32(&self) -> *mut f32 {
        self.ptr as *mut f32
    }

    #[inline]
    fn as_const_f32(&self) -> *const f32 {
        self.ptr as *const f32
    }

    #[inline]
    fn as_mut_void(&self) -> *mut c_void {
        self.ptr as *mut c_void
    }

    #[inline]
    fn as_const_void(&self) -> *const c_void {
        self.ptr as *const c_void
    }
}

impl Drop for PortablePinnedBytes {
    fn drop(&mut self) {
        if self.is_real_cuda && !self.ptr.is_null() {
            if let Some(rt) = standalone_cudart() {
                let _ = unsafe { (rt.free_host)(self.ptr as *mut c_void) };
            }
            self.ptr = std::ptr::null_mut();
        }
    }
}

struct HostPinnedRankCuda<const N_CHUNKS: usize, const N_SLOTS: usize = HOST_PINNED_AR_SLOTS> {
    device_id: i32,
    stream_d2h: *mut c_void,
    stream_h2d: *mut c_void,
    ev_ready: [*mut c_void; N_SLOTS],
    ev_d2h: [[*mut c_void; N_CHUNKS]; N_SLOTS],
    ev_done: [*mut c_void; N_SLOTS],
    is_real_cuda: bool,
}

// SAFETY: Per-rank CUDA streams/events are only accessed by their owning rank thread (or its
// dedicated worker thread synchronized via happens-before queue/ticket handoff) and destroyed on
// Drop under that rank's device context.
unsafe impl<const N_CHUNKS: usize, const N_SLOTS: usize> Send for HostPinnedRankCuda<N_CHUNKS, N_SLOTS> {}
unsafe impl<const N_CHUNKS: usize, const N_SLOTS: usize> Sync for HostPinnedRankCuda<N_CHUNKS, N_SLOTS> {}

impl<const N_CHUNKS: usize, const N_SLOTS: usize> HostPinnedRankCuda<N_CHUNKS, N_SLOTS> {
    fn create(runtime: &CudaRuntime, device_id: i32) -> Result<Self> {
        let Some(rt) = runtime.cudart.as_ref() else {
            return Ok(Self {
                device_id,
                stream_d2h: std::ptr::null_mut(),
                stream_h2d: std::ptr::null_mut(),
                ev_ready: [std::ptr::null_mut(); N_SLOTS],
                ev_d2h: [[std::ptr::null_mut(); N_CHUNKS]; N_SLOTS],
                ev_done: [std::ptr::null_mut(); N_SLOTS],
                is_real_cuda: false,
            });
        };
        let _ = standalone_cudart();
        let prev_dev = runtime.current_device().unwrap_or(device_id);
        cuda_check(unsafe { (rt.set_device)(device_id) }, "cudaSetDevice")?;

        let mut res = Self {
            device_id,
            stream_d2h: std::ptr::null_mut(),
            stream_h2d: std::ptr::null_mut(),
            ev_ready: [std::ptr::null_mut(); N_SLOTS],
            ev_d2h: [[std::ptr::null_mut(); N_CHUNKS]; N_SLOTS],
            ev_done: [std::ptr::null_mut(); N_SLOTS],
            is_real_cuda: true,
        };

        let init_result = (|| -> Result<()> {
            unsafe {
                create_high_priority_comm_stream(
                    rt,
                    &mut res.stream_d2h,
                    "cudaStreamCreateWithFlags(host_pinned_d2h)",
                )?;
                create_high_priority_comm_stream(
                    rt,
                    &mut res.stream_h2d,
                    "cudaStreamCreateWithFlags(host_pinned_h2d)",
                )?;
            }
            for s in 0..N_SLOTS {
                cuda_check(
                    unsafe {
                        (rt.event_create_with_flags)(
                            &mut res.ev_ready[s],
                            CUDA_EVENT_DISABLE_TIMING,
                        )
                    },
                    "cudaEventCreateWithFlags(host_pinned_ready)",
                )?;
                cuda_check(
                    unsafe {
                        (rt.event_create_with_flags)(
                            &mut res.ev_done[s],
                            CUDA_EVENT_DISABLE_TIMING,
                        )
                    },
                    "cudaEventCreateWithFlags(host_pinned_done)",
                )?;
                for c in 0..N_CHUNKS {
                    cuda_check(
                        unsafe {
                            (rt.event_create_with_flags)(
                                &mut res.ev_d2h[s][c],
                                CUDA_EVENT_DISABLE_TIMING,
                            )
                        },
                        "cudaEventCreateWithFlags(host_pinned_d2h_chunk)",
                    )?;
                }
            }
            Ok(())
        })();

        let _ = unsafe { (rt.set_device)(prev_dev) };
        init_result?;
        Ok(res)
    }
}

impl<const N_CHUNKS: usize, const N_SLOTS: usize> Drop for HostPinnedRankCuda<N_CHUNKS, N_SLOTS> {
    fn drop(&mut self) {
        if !self.is_real_cuda {
            return;
        }
        let Some(rt) = standalone_cudart() else {
            return;
        };
        let mut prev_dev: c_int = self.device_id;
        let _ = unsafe { (rt.get_device)(&mut prev_dev) };
        let _ = unsafe { (rt.set_device)(self.device_id) };
        if !self.stream_d2h.is_null() {
            let _ = unsafe { (rt.stream_synchronize)(self.stream_d2h) };
        }
        if !self.stream_h2d.is_null() {
            let _ = unsafe { (rt.stream_synchronize)(self.stream_h2d) };
        }
        for s in 0..N_SLOTS {
            for c in 0..N_CHUNKS {
                if !self.ev_d2h[s][c].is_null() {
                    let _ = unsafe { (rt.event_destroy)(self.ev_d2h[s][c]) };
                    self.ev_d2h[s][c] = std::ptr::null_mut();
                }
            }
            if !self.ev_done[s].is_null() {
                let _ = unsafe { (rt.event_destroy)(self.ev_done[s]) };
                self.ev_done[s] = std::ptr::null_mut();
            }
            if !self.ev_ready[s].is_null() {
                let _ = unsafe { (rt.event_destroy)(self.ev_ready[s]) };
                self.ev_ready[s] = std::ptr::null_mut();
            }
        }
        if !self.stream_h2d.is_null() {
            let _ = unsafe { (rt.stream_destroy)(self.stream_h2d) };
            self.stream_h2d = std::ptr::null_mut();
        }
        if !self.stream_d2h.is_null() {
            let _ = unsafe { (rt.stream_destroy)(self.stream_d2h) };
            self.stream_d2h = std::ptr::null_mut();
        }
        let _ = unsafe { (rt.set_device)(prev_dev) };
    }
}

#[inline]
fn compute_aligned_chunk_bounds(total: usize, num_chunks: usize, idx: usize, align: usize) -> (usize, usize) {
    if total == 0 || num_chunks == 0 {
        return (0, 0);
    }
    let mask = !(align.saturating_sub(1));
    let start = if idx == 0 {
        0
    } else {
        (((idx * total) / num_chunks) & mask).min(total)
    };
    let end = if idx + 1 >= num_chunks {
        total
    } else {
        ((((idx + 1) * total) / num_chunks) & mask).min(total)
    };
    (start, end.max(start))
}

#[inline]
fn f16_bits_to_f32_exact(bits: u16) -> f32 {
    let sign = ((bits & 0x8000) as u32) << 16;
    let exp = ((bits >> 10) & 0x1F) as u32;
    let mant = (bits & 0x03FF) as u32;
    if exp == 0 {
        if mant == 0 {
            f32::from_bits(sign)
        } else {
            let v = (mant as f32) * f32::from_bits(0x3380_0000);
            if sign != 0 {
                -v
            } else {
                v
            }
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

#[inline]
fn f32_to_f16_bits_rne(val: f32) -> u16 {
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
        let shift = (-14 - unbiased) as u32;
        let sub_shift = shift + 13;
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

#[inline]
unsafe fn reduce_f16_balanced_scalar(
    inputs: &[*const u16],
    out: *mut u16,
    offset: usize,
    len: usize,
) {
    let tp = inputs.len();
    match tp {
        2 => {
            let p0 = inputs[0].add(offset);
            let p1 = inputs[1].add(offset);
            let dst = out.add(offset);
            for i in 0..len {
                let s = f16_bits_to_f32_exact(*p0.add(i)) + f16_bits_to_f32_exact(*p1.add(i));
                *dst.add(i) = f32_to_f16_bits_rne(s);
            }
        }
        4 => {
            let p0 = inputs[0].add(offset);
            let p1 = inputs[1].add(offset);
            let p2 = inputs[2].add(offset);
            let p3 = inputs[3].add(offset);
            let dst = out.add(offset);
            for i in 0..len {
                let s01 = f16_bits_to_f32_exact(*p0.add(i)) + f16_bits_to_f32_exact(*p1.add(i));
                let s23 = f16_bits_to_f32_exact(*p2.add(i)) + f16_bits_to_f32_exact(*p3.add(i));
                *dst.add(i) = f32_to_f16_bits_rne(s01 + s23);
            }
        }
        8 => {
            let p0 = inputs[0].add(offset);
            let p1 = inputs[1].add(offset);
            let p2 = inputs[2].add(offset);
            let p3 = inputs[3].add(offset);
            let p4 = inputs[4].add(offset);
            let p5 = inputs[5].add(offset);
            let p6 = inputs[6].add(offset);
            let p7 = inputs[7].add(offset);
            let dst = out.add(offset);
            for i in 0..len {
                let s01 = f16_bits_to_f32_exact(*p0.add(i)) + f16_bits_to_f32_exact(*p1.add(i));
                let s23 = f16_bits_to_f32_exact(*p2.add(i)) + f16_bits_to_f32_exact(*p3.add(i));
                let s45 = f16_bits_to_f32_exact(*p4.add(i)) + f16_bits_to_f32_exact(*p5.add(i));
                let s67 = f16_bits_to_f32_exact(*p6.add(i)) + f16_bits_to_f32_exact(*p7.add(i));
                *dst.add(i) = f32_to_f16_bits_rne((s01 + s23) + (s45 + s67));
            }
        }
        _ => {
            let dst = out.add(offset);
            for i in 0..len {
                let mut acc = 0.0f32;
                for &p in inputs {
                    acc += f16_bits_to_f32_exact(*p.add(offset + i));
                }
                *dst.add(i) = f32_to_f16_bits_rne(acc);
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[allow(unused_unsafe)]
unsafe fn reduce_f16_balanced_avx512f(
    inputs: &[*const u16],
    out: *mut u16,
    offset: usize,
    len: usize,
) {
    use std::arch::x86_64::{
        __m256i, _mm256_loadu_si256, _mm256_storeu_si256, _mm512_add_ps, _mm512_cvtph_ps,
        _mm512_cvtps_ph, _MM_FROUND_TO_NEAREST_INT,
    };
    let vec_len = len & !15usize;
    let tp = inputs.len();
    unsafe {
        match tp {
            2 => {
                let p0 = inputs[0].add(offset);
                let p1 = inputs[1].add(offset);
                let dst = out.add(offset);
                let mut i = 0usize;
                while i < vec_len {
                    let v0 = _mm512_cvtph_ps(_mm256_loadu_si256(p0.add(i) as *const __m256i));
                    let v1 = _mm512_cvtph_ps(_mm256_loadu_si256(p1.add(i) as *const __m256i));
                    let sum = _mm512_add_ps(v0, v1);
                    let res = _mm512_cvtps_ph(sum, _MM_FROUND_TO_NEAREST_INT);
                    _mm256_storeu_si256(dst.add(i) as *mut __m256i, res);
                    i += 16;
                }
            }
            4 => {
                let p0 = inputs[0].add(offset);
                let p1 = inputs[1].add(offset);
                let p2 = inputs[2].add(offset);
                let p3 = inputs[3].add(offset);
                let dst = out.add(offset);
                let mut i = 0usize;
                while i < vec_len {
                    let v0 = _mm512_cvtph_ps(_mm256_loadu_si256(p0.add(i) as *const __m256i));
                    let v1 = _mm512_cvtph_ps(_mm256_loadu_si256(p1.add(i) as *const __m256i));
                    let v2 = _mm512_cvtph_ps(_mm256_loadu_si256(p2.add(i) as *const __m256i));
                    let v3 = _mm512_cvtph_ps(_mm256_loadu_si256(p3.add(i) as *const __m256i));
                    let sum = _mm512_add_ps(_mm512_add_ps(v0, v1), _mm512_add_ps(v2, v3));
                    let res = _mm512_cvtps_ph(sum, _MM_FROUND_TO_NEAREST_INT);
                    _mm256_storeu_si256(dst.add(i) as *mut __m256i, res);
                    i += 16;
                }
            }
            8 => {
                let p0 = inputs[0].add(offset);
                let p1 = inputs[1].add(offset);
                let p2 = inputs[2].add(offset);
                let p3 = inputs[3].add(offset);
                let p4 = inputs[4].add(offset);
                let p5 = inputs[5].add(offset);
                let p6 = inputs[6].add(offset);
                let p7 = inputs[7].add(offset);
                let dst = out.add(offset);
                let mut i = 0usize;
                while i < vec_len {
                    let v0 = _mm512_cvtph_ps(_mm256_loadu_si256(p0.add(i) as *const __m256i));
                    let v1 = _mm512_cvtph_ps(_mm256_loadu_si256(p1.add(i) as *const __m256i));
                    let v2 = _mm512_cvtph_ps(_mm256_loadu_si256(p2.add(i) as *const __m256i));
                    let v3 = _mm512_cvtph_ps(_mm256_loadu_si256(p3.add(i) as *const __m256i));
                    let v4 = _mm512_cvtph_ps(_mm256_loadu_si256(p4.add(i) as *const __m256i));
                    let v5 = _mm512_cvtph_ps(_mm256_loadu_si256(p5.add(i) as *const __m256i));
                    let v6 = _mm512_cvtph_ps(_mm256_loadu_si256(p6.add(i) as *const __m256i));
                    let v7 = _mm512_cvtph_ps(_mm256_loadu_si256(p7.add(i) as *const __m256i));
                    let s03 = _mm512_add_ps(_mm512_add_ps(v0, v1), _mm512_add_ps(v2, v3));
                    let s47 = _mm512_add_ps(_mm512_add_ps(v4, v5), _mm512_add_ps(v6, v7));
                    let sum = _mm512_add_ps(s03, s47);
                    let res = _mm512_cvtps_ph(sum, _MM_FROUND_TO_NEAREST_INT);
                    _mm256_storeu_si256(dst.add(i) as *mut __m256i, res);
                    i += 16;
                }
            }
            _ => {
                reduce_f16_balanced_scalar(inputs, out, offset, len);
                return;
            }
        }
        if vec_len < len {
            reduce_f16_balanced_scalar(inputs, out, offset + vec_len, len - vec_len);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c")]
#[allow(unused_unsafe)]
unsafe fn reduce_f16_balanced_avx2_f16c(
    inputs: &[*const u16],
    out: *mut u16,
    offset: usize,
    len: usize,
) {
    use std::arch::x86_64::{
        __m128i, _mm256_add_ps, _mm256_cvtph_ps, _mm256_cvtps_ph, _mm_loadu_si128,
        _mm_storeu_si128, _MM_FROUND_TO_NEAREST_INT,
    };
    let vec_len = len & !7usize;
    let tp = inputs.len();
    unsafe {
        match tp {
            2 => {
                let p0 = inputs[0].add(offset);
                let p1 = inputs[1].add(offset);
                let dst = out.add(offset);
                let mut i = 0usize;
                while i < vec_len {
                    let v0 = _mm256_cvtph_ps(_mm_loadu_si128(p0.add(i) as *const __m128i));
                    let v1 = _mm256_cvtph_ps(_mm_loadu_si128(p1.add(i) as *const __m128i));
                    let sum = _mm256_add_ps(v0, v1);
                    let res = _mm256_cvtps_ph(sum, _MM_FROUND_TO_NEAREST_INT);
                    _mm_storeu_si128(dst.add(i) as *mut __m128i, res);
                    i += 8;
                }
            }
            4 => {
                let p0 = inputs[0].add(offset);
                let p1 = inputs[1].add(offset);
                let p2 = inputs[2].add(offset);
                let p3 = inputs[3].add(offset);
                let dst = out.add(offset);
                let mut i = 0usize;
                while i < vec_len {
                    let v0 = _mm256_cvtph_ps(_mm_loadu_si128(p0.add(i) as *const __m128i));
                    let v1 = _mm256_cvtph_ps(_mm_loadu_si128(p1.add(i) as *const __m128i));
                    let v2 = _mm256_cvtph_ps(_mm_loadu_si128(p2.add(i) as *const __m128i));
                    let v3 = _mm256_cvtph_ps(_mm_loadu_si128(p3.add(i) as *const __m128i));
                    let sum = _mm256_add_ps(_mm256_add_ps(v0, v1), _mm256_add_ps(v2, v3));
                    let res = _mm256_cvtps_ph(sum, _MM_FROUND_TO_NEAREST_INT);
                    _mm_storeu_si128(dst.add(i) as *mut __m128i, res);
                    i += 8;
                }
            }
            8 => {
                let p0 = inputs[0].add(offset);
                let p1 = inputs[1].add(offset);
                let p2 = inputs[2].add(offset);
                let p3 = inputs[3].add(offset);
                let p4 = inputs[4].add(offset);
                let p5 = inputs[5].add(offset);
                let p6 = inputs[6].add(offset);
                let p7 = inputs[7].add(offset);
                let dst = out.add(offset);
                let mut i = 0usize;
                while i < vec_len {
                    let v0 = _mm256_cvtph_ps(_mm_loadu_si128(p0.add(i) as *const __m128i));
                    let v1 = _mm256_cvtph_ps(_mm_loadu_si128(p1.add(i) as *const __m128i));
                    let v2 = _mm256_cvtph_ps(_mm_loadu_si128(p2.add(i) as *const __m128i));
                    let v3 = _mm256_cvtph_ps(_mm_loadu_si128(p3.add(i) as *const __m128i));
                    let v4 = _mm256_cvtph_ps(_mm_loadu_si128(p4.add(i) as *const __m128i));
                    let v5 = _mm256_cvtph_ps(_mm_loadu_si128(p5.add(i) as *const __m128i));
                    let v6 = _mm256_cvtph_ps(_mm_loadu_si128(p6.add(i) as *const __m128i));
                    let v7 = _mm256_cvtph_ps(_mm_loadu_si128(p7.add(i) as *const __m128i));
                    let s03 = _mm256_add_ps(_mm256_add_ps(v0, v1), _mm256_add_ps(v2, v3));
                    let s47 = _mm256_add_ps(_mm256_add_ps(v4, v5), _mm256_add_ps(v6, v7));
                    let sum = _mm256_add_ps(s03, s47);
                    let res = _mm256_cvtps_ph(sum, _MM_FROUND_TO_NEAREST_INT);
                    _mm_storeu_si128(dst.add(i) as *mut __m128i, res);
                    i += 8;
                }
            }
            _ => {
                reduce_f16_balanced_scalar(inputs, out, offset, len);
                return;
            }
        }
        if vec_len < len {
            reduce_f16_balanced_scalar(inputs, out, offset + vec_len, len - vec_len);
        }
    }
}

#[inline]
unsafe fn dispatch_reduce_f16_balanced(
    inputs: &[*const u16],
    out: *mut u16,
    offset: usize,
    len: usize,
) {
    if len == 0 {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx512f") {
            reduce_f16_balanced_avx512f(inputs, out, offset, len);
            return;
        }
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("f16c") {
            reduce_f16_balanced_avx2_f16c(inputs, out, offset, len);
            return;
        }
    }
    reduce_f16_balanced_scalar(inputs, out, offset, len);
}

#[inline(always)]
fn sanitize_finite_f32_cpu(x: f32) -> f32 {
    if x.is_finite() {
        x
    } else if x.is_nan() {
        0.0
    } else if x.is_sign_positive() {
        65504.0
    } else {
        -65504.0
    }
}

/// CPU reference quantizer matching `sm75_ar_quant_fp16_to_int8_g128` (dual-section layout:
/// `[q_i8[0..num_elems) | scale_f32[0..num_elems/128)]`). Used in MockCpu parity tests.
unsafe fn cpu_ar_quant_fp16_to_int8_g128(
    in_fp16: *const u16,
    out_packed: *mut u8,
    num_elems: usize,
) {
    let num_groups = num_elems / 128;
    let out_q = out_packed as *mut i8;
    let out_scales = out_packed.add(num_elems) as *mut f32;
    for g in 0..num_groups {
        let base = g * 128;
        let mut vals = [0.0f32; 128];
        let mut amax = 0.0f32;
        for i in 0..128 {
            let v = sanitize_finite_f32_cpu(f16_bits_to_f32_exact(*in_fp16.add(base + i)));
            vals[i] = v;
            let av = v.abs();
            if av > amax {
                amax = av;
            }
        }
        let scale = if amax > 1.0e-12f32 {
            amax / 127.0f32
        } else {
            0.0f32
        };
        let inv_scale = if scale > 0.0f32 {
            127.0f32 / amax
        } else {
            0.0f32
        };
        std::ptr::write_unaligned(out_scales.add(g), scale);
        for i in 0..128 {
            let q = (vals[i] * inv_scale)
                .round_ties_even()
                .clamp(-127.0f32, 127.0f32) as i8;
            *out_q.add(base + i) = q;
        }
    }
}

/// CPU reference dequantizer matching `sm75_ar_dequant_int8_g128_to_fp16`.
unsafe fn cpu_ar_dequant_int8_g128_to_fp16(
    in_packed: *const u8,
    out_fp16: *mut u16,
    num_elems: usize,
) {
    let num_groups = num_elems / 128;
    let in_q = in_packed as *const i8;
    let in_scales = in_packed.add(num_elems) as *const f32;
    for g in 0..num_groups {
        let base = g * 128;
        let s = sanitize_finite_f32_cpu(std::ptr::read_unaligned(in_scales.add(g)));
        for i in 0..128 {
            let v = (*in_q.add(base + i) as f32) * s;
            *out_fp16.add(base + i) = f32_to_f16_bits_rne(v);
        }
    }
}

/// Alias-safe (`out_packed == local_a`) CPU reference matching
/// `sm75_p2p_pair_reduce_int8_g128_to_int8_g128`.
unsafe fn cpu_pair_reduce_int8_g128_to_int8_g128(
    local_a: *const u8,
    peer_b: *const u8,
    out_packed: *mut u8,
    num_elems: usize,
) {
    let num_groups = num_elems / 128;
    let qa = local_a as *const i8;
    let qb = peer_b as *const i8;
    let sa_ptr = local_a.add(num_elems) as *const f32;
    let sb_ptr = peer_b.add(num_elems) as *const f32;
    let out_q = out_packed as *mut i8;
    let out_scales = out_packed.add(num_elems) as *mut f32;
    for g in 0..num_groups {
        let base = g * 128;
        let sa = sanitize_finite_f32_cpu(std::ptr::read_unaligned(sa_ptr.add(g)));
        let sb = sanitize_finite_f32_cpu(std::ptr::read_unaligned(sb_ptr.add(g)));
        let mut vals = [0.0f32; 128];
        let mut amax = 0.0f32;
        for i in 0..128 {
            let v = (*qa.add(base + i) as f32) * sa + (*qb.add(base + i) as f32) * sb;
            vals[i] = v;
            let av = v.abs();
            if av > amax {
                amax = av;
            }
        }
        let scale = if amax > 1.0e-12f32 {
            amax / 127.0f32
        } else {
            0.0f32
        };
        let inv_scale = if scale > 0.0f32 {
            127.0f32 / amax
        } else {
            0.0f32
        };
        std::ptr::write_unaligned(out_scales.add(g), scale);
        for i in 0..128 {
            let q = (vals[i] * inv_scale)
                .round_ties_even()
                .clamp(-127.0f32, 127.0f32) as i8;
            *out_q.add(base + i) = q;
        }
    }
}

/// CPU reference matching `sm75_p2p_pair_reduce_int8_g128_to_fp16`.
#[allow(dead_code)]
unsafe fn cpu_pair_reduce_int8_g128_to_fp16(
    local_a: *const u8,
    peer_b: *const u8,
    out_fp16: *mut u16,
    num_elems: usize,
) {
    let num_groups = num_elems / 128;
    let qa = local_a as *const i8;
    let qb = peer_b as *const i8;
    let sa_ptr = local_a.add(num_elems) as *const f32;
    let sb_ptr = peer_b.add(num_elems) as *const f32;
    for g in 0..num_groups {
        let base = g * 128;
        let sa = sanitize_finite_f32_cpu(std::ptr::read_unaligned(sa_ptr.add(g)));
        let sb = sanitize_finite_f32_cpu(std::ptr::read_unaligned(sb_ptr.add(g)));
        for i in 0..128 {
            let v = (*qa.add(base + i) as f32) * sa + (*qb.add(base + i) as f32) * sb;
            *out_fp16.add(base + i) = f32_to_f16_bits_rne(v);
        }
    }
}

unsafe fn reduce_int8_g128_to_int8_g128_scalar(
    inputs: &[*const u8],
    out_chunk: *mut u8,
    chunk_elems: usize,
    group_start: usize,
    group_count: usize,
) {
    let tp = inputs.len();
    let out_q = out_chunk as *mut i8;
    let out_scales = out_chunk.add(chunk_elems) as *mut f32;
    let mut vals = [0.0f32; 128];
    for g in group_start..(group_start + group_count) {
        let g_off = g * 128;
        let mut amax = 0.0f32;
        match tp {
            2 => {
                let (p0, p1) = (inputs[0] as *const i8, inputs[1] as *const i8);
                let s0 = sanitize_finite_f32_cpu(std::ptr::read_unaligned(
                    (inputs[0].add(chunk_elems) as *const f32).add(g),
                ));
                let s1 = sanitize_finite_f32_cpu(std::ptr::read_unaligned(
                    (inputs[1].add(chunk_elems) as *const f32).add(g),
                ));
                for i in 0..128 {
                    let v = (*p0.add(g_off + i) as f32) * s0 + (*p1.add(g_off + i) as f32) * s1;
                    vals[i] = v;
                    let av = v.abs();
                    if av > amax {
                        amax = av;
                    }
                }
            }
            4 => {
                let (p0, p1, p2, p3) = (
                    inputs[0] as *const i8,
                    inputs[1] as *const i8,
                    inputs[2] as *const i8,
                    inputs[3] as *const i8,
                );
                let s0 = sanitize_finite_f32_cpu(std::ptr::read_unaligned(
                    (inputs[0].add(chunk_elems) as *const f32).add(g),
                ));
                let s1 = sanitize_finite_f32_cpu(std::ptr::read_unaligned(
                    (inputs[1].add(chunk_elems) as *const f32).add(g),
                ));
                let s2 = sanitize_finite_f32_cpu(std::ptr::read_unaligned(
                    (inputs[2].add(chunk_elems) as *const f32).add(g),
                ));
                let s3 = sanitize_finite_f32_cpu(std::ptr::read_unaligned(
                    (inputs[3].add(chunk_elems) as *const f32).add(g),
                ));
                for i in 0..128 {
                    let a01 = (*p0.add(g_off + i) as f32) * s0 + (*p1.add(g_off + i) as f32) * s1;
                    let a23 = (*p2.add(g_off + i) as f32) * s2 + (*p3.add(g_off + i) as f32) * s3;
                    let v = a01 + a23;
                    vals[i] = v;
                    let av = v.abs();
                    if av > amax {
                        amax = av;
                    }
                }
            }
            8 => {
                let mut sc = [0.0f32; 8];
                for r in 0..8 {
                    sc[r] = sanitize_finite_f32_cpu(std::ptr::read_unaligned(
                        (inputs[r].add(chunk_elems) as *const f32).add(g),
                    ));
                }
                for i in 0..128 {
                    let a01 = (*(inputs[0] as *const i8).add(g_off + i) as f32) * sc[0]
                        + (*(inputs[1] as *const i8).add(g_off + i) as f32) * sc[1];
                    let a23 = (*(inputs[2] as *const i8).add(g_off + i) as f32) * sc[2]
                        + (*(inputs[3] as *const i8).add(g_off + i) as f32) * sc[3];
                    let a45 = (*(inputs[4] as *const i8).add(g_off + i) as f32) * sc[4]
                        + (*(inputs[5] as *const i8).add(g_off + i) as f32) * sc[5];
                    let a67 = (*(inputs[6] as *const i8).add(g_off + i) as f32) * sc[6]
                        + (*(inputs[7] as *const i8).add(g_off + i) as f32) * sc[7];
                    let v = (a01 + a23) + (a45 + a67);
                    vals[i] = v;
                    let av = v.abs();
                    if av > amax {
                        amax = av;
                    }
                }
            }
            _ => {
                let mut sc = [0.0f32; MAX_P2P_PEERS];
                for r in 0..tp {
                    sc[r] = sanitize_finite_f32_cpu(std::ptr::read_unaligned(
                        (inputs[r].add(chunk_elems) as *const f32).add(g),
                    ));
                }
                for i in 0..128 {
                    let mut v = 0.0f32;
                    for r in 0..tp {
                        v += (*(inputs[r] as *const i8).add(g_off + i) as f32) * sc[r];
                    }
                    vals[i] = v;
                    let av = v.abs();
                    if av > amax {
                        amax = av;
                    }
                }
            }
        }
        let scale = if amax > 1.0e-12f32 {
            amax / 127.0f32
        } else {
            0.0f32
        };
        let inv_scale = if scale > 0.0f32 {
            127.0f32 / amax
        } else {
            0.0f32
        };
        std::ptr::write_unaligned(out_scales.add(g), scale);
        for i in 0..128 {
            let q = (vals[i] * inv_scale)
                .round_ties_even()
                .clamp(-127.0f32, 127.0f32) as i8;
            *out_q.add(g_off + i) = q;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[allow(unused_unsafe)]
unsafe fn reduce_int8_g128_to_int8_g128_avx512f(
    inputs: &[*const u8],
    out_chunk: *mut u8,
    chunk_elems: usize,
    group_start: usize,
    group_count: usize,
) {
    use std::arch::x86_64::{
        __m128i, _mm512_add_ps, _mm512_cvtepi32_epi8, _mm512_cvtepi32_ps, _mm512_cvtepi8_epi32,
        _mm512_cvtps_epi32, _mm512_fmadd_ps, _mm512_loadu_ps, _mm512_max_ps, _mm512_min_ps,
        _mm512_mul_ps, _mm512_set1_ps, _mm512_setzero_ps, _mm512_storeu_ps, _mm512_sub_ps,
        _mm_loadu_si128, _mm_storeu_si128,
    };
    let tp = inputs.len();
    if !matches!(tp, 2 | 4 | 8) {
        reduce_int8_g128_to_int8_g128_scalar(inputs, out_chunk, chunk_elems, group_start, group_count);
        return;
    }
    let out_q = out_chunk;
    let out_scales = out_chunk.add(chunk_elems) as *mut f32;
    let mut buf = [0.0f32; 128];
    let mut max_lanes = [0.0f32; 16];
    unsafe {
        let vzero = _mm512_setzero_ps();
        let vlo = _mm512_set1_ps(-127.0f32);
        let vhi = _mm512_set1_ps(127.0f32);
        for g in group_start..(group_start + group_count) {
            let g_off = g * 128;
            let mut vmax = vzero;
            match tp {
                2 => {
                    let (p0, p1) = (inputs[0].add(g_off), inputs[1].add(g_off));
                    let vs0 = _mm512_set1_ps(sanitize_finite_f32_cpu(std::ptr::read_unaligned(
                        (inputs[0].add(chunk_elems) as *const f32).add(g),
                    )));
                    let vs1 = _mm512_set1_ps(sanitize_finite_f32_cpu(std::ptr::read_unaligned(
                        (inputs[1].add(chunk_elems) as *const f32).add(g),
                    )));
                    let mut i = 0usize;
                    while i < 128 {
                        let f0 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(
                            p0.add(i) as *const __m128i,
                        )));
                        let f1 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(
                            p1.add(i) as *const __m128i,
                        )));
                        let sum = _mm512_fmadd_ps(f1, vs1, _mm512_mul_ps(f0, vs0));
                        _mm512_storeu_ps(buf.as_mut_ptr().add(i), sum);
                        let av = _mm512_max_ps(sum, _mm512_sub_ps(vzero, sum));
                        vmax = _mm512_max_ps(vmax, av);
                        i += 16;
                    }
                }
                4 => {
                    let (p0, p1, p2, p3) = (
                        inputs[0].add(g_off),
                        inputs[1].add(g_off),
                        inputs[2].add(g_off),
                        inputs[3].add(g_off),
                    );
                    let vs0 = _mm512_set1_ps(sanitize_finite_f32_cpu(std::ptr::read_unaligned(
                        (inputs[0].add(chunk_elems) as *const f32).add(g),
                    )));
                    let vs1 = _mm512_set1_ps(sanitize_finite_f32_cpu(std::ptr::read_unaligned(
                        (inputs[1].add(chunk_elems) as *const f32).add(g),
                    )));
                    let vs2 = _mm512_set1_ps(sanitize_finite_f32_cpu(std::ptr::read_unaligned(
                        (inputs[2].add(chunk_elems) as *const f32).add(g),
                    )));
                    let vs3 = _mm512_set1_ps(sanitize_finite_f32_cpu(std::ptr::read_unaligned(
                        (inputs[3].add(chunk_elems) as *const f32).add(g),
                    )));
                    let mut i = 0usize;
                    while i < 128 {
                        let f0 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(
                            p0.add(i) as *const __m128i,
                        )));
                        let f1 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(
                            p1.add(i) as *const __m128i,
                        )));
                        let f2 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(
                            p2.add(i) as *const __m128i,
                        )));
                        let f3 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(
                            p3.add(i) as *const __m128i,
                        )));
                        let s01 = _mm512_fmadd_ps(f1, vs1, _mm512_mul_ps(f0, vs0));
                        let s23 = _mm512_fmadd_ps(f3, vs3, _mm512_mul_ps(f2, vs2));
                        let sum = _mm512_add_ps(s01, s23);
                        _mm512_storeu_ps(buf.as_mut_ptr().add(i), sum);
                        let av = _mm512_max_ps(sum, _mm512_sub_ps(vzero, sum));
                        vmax = _mm512_max_ps(vmax, av);
                        i += 16;
                    }
                }
                _ => {
                    let mut vs = [vzero; 8];
                    let mut p = [std::ptr::null::<u8>(); 8];
                    for r in 0..8 {
                        p[r] = inputs[r].add(g_off);
                        vs[r] = _mm512_set1_ps(sanitize_finite_f32_cpu(std::ptr::read_unaligned(
                            (inputs[r].add(chunk_elems) as *const f32).add(g),
                        )));
                    }
                    let mut i = 0usize;
                    while i < 128 {
                        let s01 = _mm512_fmadd_ps(
                            _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(
                                p[1].add(i) as *const __m128i,
                            ))),
                            vs[1],
                            _mm512_mul_ps(
                                _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(
                                    p[0].add(i) as *const __m128i,
                                ))),
                                vs[0],
                            ),
                        );
                        let s23 = _mm512_fmadd_ps(
                            _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(
                                p[3].add(i) as *const __m128i,
                            ))),
                            vs[3],
                            _mm512_mul_ps(
                                _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(
                                    p[2].add(i) as *const __m128i,
                                ))),
                                vs[2],
                            ),
                        );
                        let s45 = _mm512_fmadd_ps(
                            _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(
                                p[5].add(i) as *const __m128i,
                            ))),
                            vs[5],
                            _mm512_mul_ps(
                                _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(
                                    p[4].add(i) as *const __m128i,
                                ))),
                                vs[4],
                            ),
                        );
                        let s67 = _mm512_fmadd_ps(
                            _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(
                                p[7].add(i) as *const __m128i,
                            ))),
                            vs[7],
                            _mm512_mul_ps(
                                _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(
                                    p[6].add(i) as *const __m128i,
                                ))),
                                vs[6],
                            ),
                        );
                        let sum = _mm512_add_ps(_mm512_add_ps(s01, s23), _mm512_add_ps(s45, s67));
                        _mm512_storeu_ps(buf.as_mut_ptr().add(i), sum);
                        let av = _mm512_max_ps(sum, _mm512_sub_ps(vzero, sum));
                        vmax = _mm512_max_ps(vmax, av);
                        i += 16;
                    }
                }
            }
            _mm512_storeu_ps(max_lanes.as_mut_ptr(), vmax);
            let mut amax = 0.0f32;
            for &x in &max_lanes {
                if x > amax {
                    amax = x;
                }
            }
            let scale = if amax > 1.0e-12f32 {
                amax / 127.0f32
            } else {
                0.0f32
            };
            let inv_scale = if scale > 0.0f32 {
                127.0f32 / amax
            } else {
                0.0f32
            };
            std::ptr::write_unaligned(out_scales.add(g), scale);
            let v_inv = _mm512_set1_ps(inv_scale);
            let mut i = 0usize;
            while i < 128 {
                let v = _mm512_mul_ps(_mm512_loadu_ps(buf.as_ptr().add(i)), v_inv);
                let clamped = _mm512_min_ps(_mm512_max_ps(v, vlo), vhi);
                let qi8 = _mm512_cvtepi32_epi8(_mm512_cvtps_epi32(clamped));
                _mm_storeu_si128(out_q.add(g_off + i) as *mut __m128i, qi8);
                i += 16;
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(unused_unsafe)]
unsafe fn reduce_int8_g128_to_int8_g128_avx2_fma(
    inputs: &[*const u8],
    out_chunk: *mut u8,
    chunk_elems: usize,
    group_start: usize,
    group_count: usize,
) {
    use std::arch::x86_64::{
        __m128i, _mm256_add_ps, _mm256_castsi256_si128, _mm256_cvtepi32_ps, _mm256_cvtepi8_epi32,
        _mm256_cvtps_epi32, _mm256_extracti128_si256, _mm256_fmadd_ps, _mm256_loadu_ps,
        _mm256_max_ps, _mm256_min_ps, _mm256_mul_ps, _mm256_set1_ps, _mm256_setzero_ps,
        _mm256_storeu_ps, _mm256_sub_ps, _mm_loadl_epi64, _mm_packs_epi16, _mm_packs_epi32,
        _mm_storeu_si128,
    };
    let tp = inputs.len();
    if !matches!(tp, 2 | 4 | 8) {
        reduce_int8_g128_to_int8_g128_scalar(inputs, out_chunk, chunk_elems, group_start, group_count);
        return;
    }
    let out_q = out_chunk;
    let out_scales = out_chunk.add(chunk_elems) as *mut f32;
    let mut buf = [0.0f32; 128];
    let mut max_lanes = [0.0f32; 8];
    unsafe {
        let vzero = _mm256_setzero_ps();
        let vlo = _mm256_set1_ps(-127.0f32);
        let vhi = _mm256_set1_ps(127.0f32);
        for g in group_start..(group_start + group_count) {
            let g_off = g * 128;
            let mut vmax = vzero;
            match tp {
                2 => {
                    let (p0, p1) = (inputs[0].add(g_off), inputs[1].add(g_off));
                    let vs0 = _mm256_set1_ps(sanitize_finite_f32_cpu(std::ptr::read_unaligned(
                        (inputs[0].add(chunk_elems) as *const f32).add(g),
                    )));
                    let vs1 = _mm256_set1_ps(sanitize_finite_f32_cpu(std::ptr::read_unaligned(
                        (inputs[1].add(chunk_elems) as *const f32).add(g),
                    )));
                    let mut i = 0usize;
                    while i < 128 {
                        let f0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(
                            p0.add(i) as *const __m128i,
                        )));
                        let f1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(
                            p1.add(i) as *const __m128i,
                        )));
                        let sum = _mm256_fmadd_ps(f1, vs1, _mm256_mul_ps(f0, vs0));
                        _mm256_storeu_ps(buf.as_mut_ptr().add(i), sum);
                        let av = _mm256_max_ps(sum, _mm256_sub_ps(vzero, sum));
                        vmax = _mm256_max_ps(vmax, av);
                        i += 8;
                    }
                }
                4 => {
                    let (p0, p1, p2, p3) = (
                        inputs[0].add(g_off),
                        inputs[1].add(g_off),
                        inputs[2].add(g_off),
                        inputs[3].add(g_off),
                    );
                    let vs0 = _mm256_set1_ps(sanitize_finite_f32_cpu(std::ptr::read_unaligned(
                        (inputs[0].add(chunk_elems) as *const f32).add(g),
                    )));
                    let vs1 = _mm256_set1_ps(sanitize_finite_f32_cpu(std::ptr::read_unaligned(
                        (inputs[1].add(chunk_elems) as *const f32).add(g),
                    )));
                    let vs2 = _mm256_set1_ps(sanitize_finite_f32_cpu(std::ptr::read_unaligned(
                        (inputs[2].add(chunk_elems) as *const f32).add(g),
                    )));
                    let vs3 = _mm256_set1_ps(sanitize_finite_f32_cpu(std::ptr::read_unaligned(
                        (inputs[3].add(chunk_elems) as *const f32).add(g),
                    )));
                    let mut i = 0usize;
                    while i < 128 {
                        let f0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(
                            p0.add(i) as *const __m128i,
                        )));
                        let f1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(
                            p1.add(i) as *const __m128i,
                        )));
                        let f2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(
                            p2.add(i) as *const __m128i,
                        )));
                        let f3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(
                            p3.add(i) as *const __m128i,
                        )));
                        let s01 = _mm256_fmadd_ps(f1, vs1, _mm256_mul_ps(f0, vs0));
                        let s23 = _mm256_fmadd_ps(f3, vs3, _mm256_mul_ps(f2, vs2));
                        let sum = _mm256_add_ps(s01, s23);
                        _mm256_storeu_ps(buf.as_mut_ptr().add(i), sum);
                        let av = _mm256_max_ps(sum, _mm256_sub_ps(vzero, sum));
                        vmax = _mm256_max_ps(vmax, av);
                        i += 8;
                    }
                }
                _ => {
                    let mut vs = [vzero; 8];
                    let mut p = [std::ptr::null::<u8>(); 8];
                    for r in 0..8 {
                        p[r] = inputs[r].add(g_off);
                        vs[r] = _mm256_set1_ps(sanitize_finite_f32_cpu(std::ptr::read_unaligned(
                            (inputs[r].add(chunk_elems) as *const f32).add(g),
                        )));
                    }
                    let mut i = 0usize;
                    while i < 128 {
                        let s01 = _mm256_fmadd_ps(
                            _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(
                                p[1].add(i) as *const __m128i,
                            ))),
                            vs[1],
                            _mm256_mul_ps(
                                _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(
                                    p[0].add(i) as *const __m128i,
                                ))),
                                vs[0],
                            ),
                        );
                        let s23 = _mm256_fmadd_ps(
                            _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(
                                p[3].add(i) as *const __m128i,
                            ))),
                            vs[3],
                            _mm256_mul_ps(
                                _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(
                                    p[2].add(i) as *const __m128i,
                                ))),
                                vs[2],
                            ),
                        );
                        let s45 = _mm256_fmadd_ps(
                            _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(
                                p[5].add(i) as *const __m128i,
                            ))),
                            vs[5],
                            _mm256_mul_ps(
                                _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(
                                    p[4].add(i) as *const __m128i,
                                ))),
                                vs[4],
                            ),
                        );
                        let s67 = _mm256_fmadd_ps(
                            _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(
                                p[7].add(i) as *const __m128i,
                            ))),
                            vs[7],
                            _mm256_mul_ps(
                                _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(
                                    p[6].add(i) as *const __m128i,
                                ))),
                                vs[6],
                            ),
                        );
                        let sum = _mm256_add_ps(_mm256_add_ps(s01, s23), _mm256_add_ps(s45, s67));
                        _mm256_storeu_ps(buf.as_mut_ptr().add(i), sum);
                        let av = _mm256_max_ps(sum, _mm256_sub_ps(vzero, sum));
                        vmax = _mm256_max_ps(vmax, av);
                        i += 8;
                    }
                }
            }
            _mm256_storeu_ps(max_lanes.as_mut_ptr(), vmax);
            let mut amax = 0.0f32;
            for &x in &max_lanes {
                if x > amax {
                    amax = x;
                }
            }
            let scale = if amax > 1.0e-12f32 {
                amax / 127.0f32
            } else {
                0.0f32
            };
            let inv_scale = if scale > 0.0f32 {
                127.0f32 / amax
            } else {
                0.0f32
            };
            std::ptr::write_unaligned(out_scales.add(g), scale);
            let v_inv = _mm256_set1_ps(inv_scale);
            let mut i = 0usize;
            while i < 128 {
                let c0 = _mm256_min_ps(
                    _mm256_max_ps(_mm256_mul_ps(_mm256_loadu_ps(buf.as_ptr().add(i)), v_inv), vlo),
                    vhi,
                );
                let c1 = _mm256_min_ps(
                    _mm256_max_ps(
                        _mm256_mul_ps(_mm256_loadu_ps(buf.as_ptr().add(i + 8)), v_inv),
                        vlo,
                    ),
                    vhi,
                );
                let q0 = _mm256_cvtps_epi32(c0);
                let q1 = _mm256_cvtps_epi32(c1);
                let p0 = _mm_packs_epi32(
                    _mm256_castsi256_si128(q0),
                    _mm256_extracti128_si256(q0, 1),
                );
                let p1 = _mm_packs_epi32(
                    _mm256_castsi256_si128(q1),
                    _mm256_extracti128_si256(q1, 1),
                );
                let b16 = _mm_packs_epi16(p0, p1);
                _mm_storeu_si128(out_q.add(g_off + i) as *mut __m128i, b16);
                i += 16;
            }
        }
    }
}

#[inline]
unsafe fn dispatch_reduce_int8_g128_to_int8_g128(
    inputs: &[*const u8],
    out_chunk: *mut u8,
    chunk_elems: usize,
    group_start: usize,
    group_count: usize,
) {
    if group_count == 0 {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx512f") {
            reduce_int8_g128_to_int8_g128_avx512f(
                inputs,
                out_chunk,
                chunk_elems,
                group_start,
                group_count,
            );
            return;
        }
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            reduce_int8_g128_to_int8_g128_avx2_fma(
                inputs,
                out_chunk,
                chunk_elems,
                group_start,
                group_count,
            );
            return;
        }
    }
    reduce_int8_g128_to_int8_g128_scalar(inputs, out_chunk, chunk_elems, group_start, group_count);
}

unsafe fn reduce_int8_g128_to_f16_scalar(
    inputs: &[*const u8],
    out_f16: *mut u16,
    chunk_elems: usize,
    out_elem_base: usize,
    group_start: usize,
    group_count: usize,
) {
    let tp = inputs.len();
    for g in group_start..(group_start + group_count) {
        let g_off = g * 128;
        let dst = out_f16.add(out_elem_base + g_off);
        match tp {
            2 => {
                let (p0, p1) = (inputs[0] as *const i8, inputs[1] as *const i8);
                let s0 = sanitize_finite_f32_cpu(std::ptr::read_unaligned(
                    (inputs[0].add(chunk_elems) as *const f32).add(g),
                ));
                let s1 = sanitize_finite_f32_cpu(std::ptr::read_unaligned(
                    (inputs[1].add(chunk_elems) as *const f32).add(g),
                ));
                for i in 0..128 {
                    let v = (*p0.add(g_off + i) as f32) * s0 + (*p1.add(g_off + i) as f32) * s1;
                    *dst.add(i) = f32_to_f16_bits_rne(v);
                }
            }
            4 => {
                let (p0, p1, p2, p3) = (
                    inputs[0] as *const i8,
                    inputs[1] as *const i8,
                    inputs[2] as *const i8,
                    inputs[3] as *const i8,
                );
                let s0 = sanitize_finite_f32_cpu(std::ptr::read_unaligned(
                    (inputs[0].add(chunk_elems) as *const f32).add(g),
                ));
                let s1 = sanitize_finite_f32_cpu(std::ptr::read_unaligned(
                    (inputs[1].add(chunk_elems) as *const f32).add(g),
                ));
                let s2 = sanitize_finite_f32_cpu(std::ptr::read_unaligned(
                    (inputs[2].add(chunk_elems) as *const f32).add(g),
                ));
                let s3 = sanitize_finite_f32_cpu(std::ptr::read_unaligned(
                    (inputs[3].add(chunk_elems) as *const f32).add(g),
                ));
                for i in 0..128 {
                    let a01 = (*p0.add(g_off + i) as f32) * s0 + (*p1.add(g_off + i) as f32) * s1;
                    let a23 = (*p2.add(g_off + i) as f32) * s2 + (*p3.add(g_off + i) as f32) * s3;
                    *dst.add(i) = f32_to_f16_bits_rne(a01 + a23);
                }
            }
            8 => {
                let mut sc = [0.0f32; 8];
                for r in 0..8 {
                    sc[r] = sanitize_finite_f32_cpu(std::ptr::read_unaligned(
                        (inputs[r].add(chunk_elems) as *const f32).add(g),
                    ));
                }
                for i in 0..128 {
                    let a01 = (*(inputs[0] as *const i8).add(g_off + i) as f32) * sc[0]
                        + (*(inputs[1] as *const i8).add(g_off + i) as f32) * sc[1];
                    let a23 = (*(inputs[2] as *const i8).add(g_off + i) as f32) * sc[2]
                        + (*(inputs[3] as *const i8).add(g_off + i) as f32) * sc[3];
                    let a45 = (*(inputs[4] as *const i8).add(g_off + i) as f32) * sc[4]
                        + (*(inputs[5] as *const i8).add(g_off + i) as f32) * sc[5];
                    let a67 = (*(inputs[6] as *const i8).add(g_off + i) as f32) * sc[6]
                        + (*(inputs[7] as *const i8).add(g_off + i) as f32) * sc[7];
                    *dst.add(i) = f32_to_f16_bits_rne((a01 + a23) + (a45 + a67));
                }
            }
            _ => {
                let mut sc = [0.0f32; MAX_P2P_PEERS];
                for r in 0..tp {
                    sc[r] = sanitize_finite_f32_cpu(std::ptr::read_unaligned(
                        (inputs[r].add(chunk_elems) as *const f32).add(g),
                    ));
                }
                for i in 0..128 {
                    let mut v = 0.0f32;
                    for r in 0..tp {
                        v += (*(inputs[r] as *const i8).add(g_off + i) as f32) * sc[r];
                    }
                    *dst.add(i) = f32_to_f16_bits_rne(v);
                }
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[allow(unused_unsafe)]
unsafe fn reduce_int8_g128_to_f16_avx512f(
    inputs: &[*const u8],
    out_f16: *mut u16,
    chunk_elems: usize,
    out_elem_base: usize,
    group_start: usize,
    group_count: usize,
) {
    use std::arch::x86_64::{
        __m128i, __m256i, _mm256_storeu_si256, _mm512_add_ps, _mm512_cvtepi32_ps,
        _mm512_cvtepi8_epi32, _mm512_cvtps_ph, _mm512_fmadd_ps, _mm512_mul_ps, _mm512_set1_ps,
        _mm512_setzero_ps, _mm_loadu_si128, _MM_FROUND_TO_NEAREST_INT,
    };
    let tp = inputs.len();
    if !matches!(tp, 2 | 4 | 8) {
        reduce_int8_g128_to_f16_scalar(
            inputs,
            out_f16,
            chunk_elems,
            out_elem_base,
            group_start,
            group_count,
        );
        return;
    }
    unsafe {
        let vzero = _mm512_setzero_ps();
        for g in group_start..(group_start + group_count) {
            let g_off = g * 128;
            let dst = out_f16.add(out_elem_base + g_off);
            match tp {
                2 => {
                    let (p0, p1) = (inputs[0].add(g_off), inputs[1].add(g_off));
                    let vs0 = _mm512_set1_ps(sanitize_finite_f32_cpu(std::ptr::read_unaligned(
                        (inputs[0].add(chunk_elems) as *const f32).add(g),
                    )));
                    let vs1 = _mm512_set1_ps(sanitize_finite_f32_cpu(std::ptr::read_unaligned(
                        (inputs[1].add(chunk_elems) as *const f32).add(g),
                    )));
                    let mut i = 0usize;
                    while i < 128 {
                        let f0 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(
                            p0.add(i) as *const __m128i,
                        )));
                        let f1 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(
                            p1.add(i) as *const __m128i,
                        )));
                        let sum = _mm512_fmadd_ps(f1, vs1, _mm512_mul_ps(f0, vs0));
                        let res = _mm512_cvtps_ph(sum, _MM_FROUND_TO_NEAREST_INT);
                        _mm256_storeu_si256(dst.add(i) as *mut __m256i, res);
                        i += 16;
                    }
                }
                4 => {
                    let (p0, p1, p2, p3) = (
                        inputs[0].add(g_off),
                        inputs[1].add(g_off),
                        inputs[2].add(g_off),
                        inputs[3].add(g_off),
                    );
                    let vs0 = _mm512_set1_ps(sanitize_finite_f32_cpu(std::ptr::read_unaligned(
                        (inputs[0].add(chunk_elems) as *const f32).add(g),
                    )));
                    let vs1 = _mm512_set1_ps(sanitize_finite_f32_cpu(std::ptr::read_unaligned(
                        (inputs[1].add(chunk_elems) as *const f32).add(g),
                    )));
                    let vs2 = _mm512_set1_ps(sanitize_finite_f32_cpu(std::ptr::read_unaligned(
                        (inputs[2].add(chunk_elems) as *const f32).add(g),
                    )));
                    let vs3 = _mm512_set1_ps(sanitize_finite_f32_cpu(std::ptr::read_unaligned(
                        (inputs[3].add(chunk_elems) as *const f32).add(g),
                    )));
                    let mut i = 0usize;
                    while i < 128 {
                        let f0 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(
                            p0.add(i) as *const __m128i,
                        )));
                        let f1 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(
                            p1.add(i) as *const __m128i,
                        )));
                        let f2 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(
                            p2.add(i) as *const __m128i,
                        )));
                        let f3 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(
                            p3.add(i) as *const __m128i,
                        )));
                        let s01 = _mm512_fmadd_ps(f1, vs1, _mm512_mul_ps(f0, vs0));
                        let s23 = _mm512_fmadd_ps(f3, vs3, _mm512_mul_ps(f2, vs2));
                        let sum = _mm512_add_ps(s01, s23);
                        let res = _mm512_cvtps_ph(sum, _MM_FROUND_TO_NEAREST_INT);
                        _mm256_storeu_si256(dst.add(i) as *mut __m256i, res);
                        i += 16;
                    }
                }
                _ => {
                    let mut vs = [vzero; 8];
                    let mut p = [std::ptr::null::<u8>(); 8];
                    for r in 0..8 {
                        p[r] = inputs[r].add(g_off);
                        vs[r] = _mm512_set1_ps(sanitize_finite_f32_cpu(std::ptr::read_unaligned(
                            (inputs[r].add(chunk_elems) as *const f32).add(g),
                        )));
                    }
                    let mut i = 0usize;
                    while i < 128 {
                        let s01 = _mm512_fmadd_ps(
                            _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(
                                p[1].add(i) as *const __m128i,
                            ))),
                            vs[1],
                            _mm512_mul_ps(
                                _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(
                                    p[0].add(i) as *const __m128i,
                                ))),
                                vs[0],
                            ),
                        );
                        let s23 = _mm512_fmadd_ps(
                            _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(
                                p[3].add(i) as *const __m128i,
                            ))),
                            vs[3],
                            _mm512_mul_ps(
                                _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(
                                    p[2].add(i) as *const __m128i,
                                ))),
                                vs[2],
                            ),
                        );
                        let s45 = _mm512_fmadd_ps(
                            _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(
                                p[5].add(i) as *const __m128i,
                            ))),
                            vs[5],
                            _mm512_mul_ps(
                                _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(
                                    p[4].add(i) as *const __m128i,
                                ))),
                                vs[4],
                            ),
                        );
                        let s67 = _mm512_fmadd_ps(
                            _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(
                                p[7].add(i) as *const __m128i,
                            ))),
                            vs[7],
                            _mm512_mul_ps(
                                _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(
                                    p[6].add(i) as *const __m128i,
                                ))),
                                vs[6],
                            ),
                        );
                        let sum = _mm512_add_ps(_mm512_add_ps(s01, s23), _mm512_add_ps(s45, s67));
                        let res = _mm512_cvtps_ph(sum, _MM_FROUND_TO_NEAREST_INT);
                        _mm256_storeu_si256(dst.add(i) as *mut __m256i, res);
                        i += 16;
                    }
                }
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
#[allow(unused_unsafe)]
unsafe fn reduce_int8_g128_to_f16_avx2_fma_f16c(
    inputs: &[*const u8],
    out_f16: *mut u16,
    chunk_elems: usize,
    out_elem_base: usize,
    group_start: usize,
    group_count: usize,
) {
    use std::arch::x86_64::{
        __m128i, _mm256_add_ps, _mm256_cvtepi32_ps, _mm256_cvtepi8_epi32, _mm256_cvtps_ph,
        _mm256_fmadd_ps, _mm256_mul_ps, _mm256_set1_ps, _mm256_setzero_ps, _mm_loadl_epi64,
        _mm_storeu_si128, _MM_FROUND_TO_NEAREST_INT,
    };
    let tp = inputs.len();
    if !matches!(tp, 2 | 4 | 8) {
        reduce_int8_g128_to_f16_scalar(
            inputs,
            out_f16,
            chunk_elems,
            out_elem_base,
            group_start,
            group_count,
        );
        return;
    }
    unsafe {
        let vzero = _mm256_setzero_ps();
        for g in group_start..(group_start + group_count) {
            let g_off = g * 128;
            let dst = out_f16.add(out_elem_base + g_off);
            match tp {
                2 => {
                    let (p0, p1) = (inputs[0].add(g_off), inputs[1].add(g_off));
                    let vs0 = _mm256_set1_ps(sanitize_finite_f32_cpu(std::ptr::read_unaligned(
                        (inputs[0].add(chunk_elems) as *const f32).add(g),
                    )));
                    let vs1 = _mm256_set1_ps(sanitize_finite_f32_cpu(std::ptr::read_unaligned(
                        (inputs[1].add(chunk_elems) as *const f32).add(g),
                    )));
                    let mut i = 0usize;
                    while i < 128 {
                        let f0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(
                            p0.add(i) as *const __m128i,
                        )));
                        let f1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(
                            p1.add(i) as *const __m128i,
                        )));
                        let sum = _mm256_fmadd_ps(f1, vs1, _mm256_mul_ps(f0, vs0));
                        let res = _mm256_cvtps_ph(sum, _MM_FROUND_TO_NEAREST_INT);
                        _mm_storeu_si128(dst.add(i) as *mut __m128i, res);
                        i += 8;
                    }
                }
                4 => {
                    let (p0, p1, p2, p3) = (
                        inputs[0].add(g_off),
                        inputs[1].add(g_off),
                        inputs[2].add(g_off),
                        inputs[3].add(g_off),
                    );
                    let vs0 = _mm256_set1_ps(sanitize_finite_f32_cpu(std::ptr::read_unaligned(
                        (inputs[0].add(chunk_elems) as *const f32).add(g),
                    )));
                    let vs1 = _mm256_set1_ps(sanitize_finite_f32_cpu(std::ptr::read_unaligned(
                        (inputs[1].add(chunk_elems) as *const f32).add(g),
                    )));
                    let vs2 = _mm256_set1_ps(sanitize_finite_f32_cpu(std::ptr::read_unaligned(
                        (inputs[2].add(chunk_elems) as *const f32).add(g),
                    )));
                    let vs3 = _mm256_set1_ps(sanitize_finite_f32_cpu(std::ptr::read_unaligned(
                        (inputs[3].add(chunk_elems) as *const f32).add(g),
                    )));
                    let mut i = 0usize;
                    while i < 128 {
                        let f0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(
                            p0.add(i) as *const __m128i,
                        )));
                        let f1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(
                            p1.add(i) as *const __m128i,
                        )));
                        let f2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(
                            p2.add(i) as *const __m128i,
                        )));
                        let f3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(
                            p3.add(i) as *const __m128i,
                        )));
                        let s01 = _mm256_fmadd_ps(f1, vs1, _mm256_mul_ps(f0, vs0));
                        let s23 = _mm256_fmadd_ps(f3, vs3, _mm256_mul_ps(f2, vs2));
                        let sum = _mm256_add_ps(s01, s23);
                        let res = _mm256_cvtps_ph(sum, _MM_FROUND_TO_NEAREST_INT);
                        _mm_storeu_si128(dst.add(i) as *mut __m128i, res);
                        i += 8;
                    }
                }
                _ => {
                    let mut vs = [vzero; 8];
                    let mut p = [std::ptr::null::<u8>(); 8];
                    for r in 0..8 {
                        p[r] = inputs[r].add(g_off);
                        vs[r] = _mm256_set1_ps(sanitize_finite_f32_cpu(std::ptr::read_unaligned(
                            (inputs[r].add(chunk_elems) as *const f32).add(g),
                        )));
                    }
                    let mut i = 0usize;
                    while i < 128 {
                        let s01 = _mm256_fmadd_ps(
                            _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(
                                p[1].add(i) as *const __m128i,
                            ))),
                            vs[1],
                            _mm256_mul_ps(
                                _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(
                                    p[0].add(i) as *const __m128i,
                                ))),
                                vs[0],
                            ),
                        );
                        let s23 = _mm256_fmadd_ps(
                            _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(
                                p[3].add(i) as *const __m128i,
                            ))),
                            vs[3],
                            _mm256_mul_ps(
                                _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(
                                    p[2].add(i) as *const __m128i,
                                ))),
                                vs[2],
                            ),
                        );
                        let s45 = _mm256_fmadd_ps(
                            _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(
                                p[5].add(i) as *const __m128i,
                            ))),
                            vs[5],
                            _mm256_mul_ps(
                                _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(
                                    p[4].add(i) as *const __m128i,
                                ))),
                                vs[4],
                            ),
                        );
                        let s67 = _mm256_fmadd_ps(
                            _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(
                                p[7].add(i) as *const __m128i,
                            ))),
                            vs[7],
                            _mm256_mul_ps(
                                _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(
                                    p[6].add(i) as *const __m128i,
                                ))),
                                vs[6],
                            ),
                        );
                        let sum = _mm256_add_ps(_mm256_add_ps(s01, s23), _mm256_add_ps(s45, s67));
                        let res = _mm256_cvtps_ph(sum, _MM_FROUND_TO_NEAREST_INT);
                        _mm_storeu_si128(dst.add(i) as *mut __m128i, res);
                        i += 8;
                    }
                }
            }
        }
    }
}

#[inline]
unsafe fn dispatch_reduce_int8_g128_to_f16(
    inputs: &[*const u8],
    out_f16: *mut u16,
    chunk_elems: usize,
    out_elem_base: usize,
    group_start: usize,
    group_count: usize,
) {
    if group_count == 0 {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx512f") {
            reduce_int8_g128_to_f16_avx512f(
                inputs,
                out_f16,
                chunk_elems,
                out_elem_base,
                group_start,
                group_count,
            );
            return;
        }
        if std::is_x86_feature_detected!("avx2")
            && std::is_x86_feature_detected!("fma")
            && std::is_x86_feature_detected!("f16c")
        {
            reduce_int8_g128_to_f16_avx2_fma_f16c(
                inputs,
                out_f16,
                chunk_elems,
                out_elem_base,
                group_start,
                group_count,
            );
            return;
        }
    }
    reduce_int8_g128_to_f16_scalar(
        inputs,
        out_f16,
        chunk_elems,
        out_elem_base,
        group_start,
        group_count,
    );
}

unsafe fn reduce_f16_to_int8_g128_scalar(
    inputs: &[*const u16],
    out_chunk: *mut u8,
    chunk_elems: usize,
    in_elem_base: usize,
    group_start: usize,
    group_count: usize,
) {
    let n = inputs.len();
    let out_q = out_chunk as *mut i8;
    let out_scales = out_chunk.add(chunk_elems) as *mut f32;
    let mut vals = [0.0f32; 128];
    for g in group_start..(group_start + group_count) {
        let g_off = g * 128;
        let in_off = in_elem_base + g_off;
        let mut amax = 0.0f32;
        match n {
            2 => {
                let (p0, p1) = (inputs[0].add(in_off), inputs[1].add(in_off));
                for i in 0..128 {
                    let v = sanitize_finite_f32_cpu(
                        f16_bits_to_f32_exact(*p0.add(i)) + f16_bits_to_f32_exact(*p1.add(i)),
                    );
                    vals[i] = v;
                    let av = v.abs();
                    if av > amax {
                        amax = av;
                    }
                }
            }
            4 => {
                let (p0, p1, p2, p3) = (
                    inputs[0].add(in_off),
                    inputs[1].add(in_off),
                    inputs[2].add(in_off),
                    inputs[3].add(in_off),
                );
                for i in 0..128 {
                    let a01 = f16_bits_to_f32_exact(*p0.add(i)) + f16_bits_to_f32_exact(*p1.add(i));
                    let a23 = f16_bits_to_f32_exact(*p2.add(i)) + f16_bits_to_f32_exact(*p3.add(i));
                    let v = sanitize_finite_f32_cpu(a01 + a23);
                    vals[i] = v;
                    let av = v.abs();
                    if av > amax {
                        amax = av;
                    }
                }
            }
            _ => {
                for i in 0..128 {
                    let mut v = 0.0f32;
                    for r in 0..n {
                        v += f16_bits_to_f32_exact(*inputs[r].add(in_off + i));
                    }
                    let v = sanitize_finite_f32_cpu(v);
                    vals[i] = v;
                    let av = v.abs();
                    if av > amax {
                        amax = av;
                    }
                }
            }
        }
        let scale = if amax > 1.0e-12f32 {
            amax / 127.0f32
        } else {
            0.0f32
        };
        let inv_scale = if scale > 0.0f32 {
            127.0f32 / amax
        } else {
            0.0f32
        };
        std::ptr::write_unaligned(out_scales.add(g), scale);
        for i in 0..128 {
            let q = (vals[i] * inv_scale)
                .round_ties_even()
                .clamp(-127.0f32, 127.0f32) as i8;
            *out_q.add(g_off + i) = q;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[allow(unused_unsafe)]
unsafe fn reduce_f16_to_int8_g128_avx512f(
    inputs: &[*const u16],
    out_chunk: *mut u8,
    chunk_elems: usize,
    in_elem_base: usize,
    group_start: usize,
    group_count: usize,
) {
    use std::arch::x86_64::{
        __m128i, __m256i, _mm256_loadu_si256, _mm512_add_ps, _mm512_cvtepi32_epi8,
        _mm512_cvtph_ps, _mm512_cvtps_epi32, _mm512_loadu_ps, _mm512_max_ps, _mm512_min_ps,
        _mm512_mul_ps, _mm512_set1_ps, _mm512_setzero_ps, _mm512_storeu_ps, _mm512_sub_ps,
        _mm_storeu_si128,
    };
    let n = inputs.len();
    if !matches!(n, 2 | 4) {
        reduce_f16_to_int8_g128_scalar(
            inputs,
            out_chunk,
            chunk_elems,
            in_elem_base,
            group_start,
            group_count,
        );
        return;
    }
    let out_q = out_chunk;
    let out_scales = out_chunk.add(chunk_elems) as *mut f32;
    let mut buf = [0.0f32; 128];
    let mut max_lanes = [0.0f32; 16];
    let mut sum_lanes = [0.0f32; 16];
    unsafe {
        let vzero = _mm512_setzero_ps();
        let vlo = _mm512_set1_ps(-127.0f32);
        let vhi = _mm512_set1_ps(127.0f32);
        for g in group_start..(group_start + group_count) {
            let g_off = g * 128;
            let in_off = in_elem_base + g_off;
            let mut vmax = vzero;
            let mut v_abs_sum = vzero;
            if n == 2 {
                let (p0, p1) = (inputs[0].add(in_off), inputs[1].add(in_off));
                let mut i = 0usize;
                while i < 128 {
                    let v0 = _mm512_cvtph_ps(_mm256_loadu_si256(p0.add(i) as *const __m256i));
                    let v1 = _mm512_cvtph_ps(_mm256_loadu_si256(p1.add(i) as *const __m256i));
                    let sum = _mm512_add_ps(v0, v1);
                    _mm512_storeu_ps(buf.as_mut_ptr().add(i), sum);
                    let av = _mm512_max_ps(sum, _mm512_sub_ps(vzero, sum));
                    vmax = _mm512_max_ps(vmax, av);
                    v_abs_sum = _mm512_add_ps(v_abs_sum, av);
                    i += 16;
                }
            } else {
                let (p0, p1, p2, p3) = (
                    inputs[0].add(in_off),
                    inputs[1].add(in_off),
                    inputs[2].add(in_off),
                    inputs[3].add(in_off),
                );
                let mut i = 0usize;
                while i < 128 {
                    let v0 = _mm512_cvtph_ps(_mm256_loadu_si256(p0.add(i) as *const __m256i));
                    let v1 = _mm512_cvtph_ps(_mm256_loadu_si256(p1.add(i) as *const __m256i));
                    let v2 = _mm512_cvtph_ps(_mm256_loadu_si256(p2.add(i) as *const __m256i));
                    let v3 = _mm512_cvtph_ps(_mm256_loadu_si256(p3.add(i) as *const __m256i));
                    let sum = _mm512_add_ps(_mm512_add_ps(v0, v1), _mm512_add_ps(v2, v3));
                    _mm512_storeu_ps(buf.as_mut_ptr().add(i), sum);
                    let av = _mm512_max_ps(sum, _mm512_sub_ps(vzero, sum));
                    vmax = _mm512_max_ps(vmax, av);
                    v_abs_sum = _mm512_add_ps(v_abs_sum, av);
                    i += 16;
                }
            }
            _mm512_storeu_ps(max_lanes.as_mut_ptr(), vmax);
            _mm512_storeu_ps(sum_lanes.as_mut_ptr(), v_abs_sum);
            let mut amax = 0.0f32;
            let mut all_finite = true;
            for (&mx, &sm) in max_lanes.iter().zip(sum_lanes.iter()) {
                if !sm.is_finite() || !mx.is_finite() {
                    all_finite = false;
                } else if mx > amax {
                    amax = mx;
                }
            }
            if !all_finite {
                amax = 0.0f32;
                for v in &mut buf {
                    *v = sanitize_finite_f32_cpu(*v);
                    let av = v.abs();
                    if av > amax {
                        amax = av;
                    }
                }
            }
            let scale = if amax > 1.0e-12f32 {
                amax / 127.0f32
            } else {
                0.0f32
            };
            let inv_scale = if scale > 0.0f32 {
                127.0f32 / amax
            } else {
                0.0f32
            };
            std::ptr::write_unaligned(out_scales.add(g), scale);
            let v_inv = _mm512_set1_ps(inv_scale);
            let mut i = 0usize;
            while i < 128 {
                let v = _mm512_mul_ps(_mm512_loadu_ps(buf.as_ptr().add(i)), v_inv);
                let clamped = _mm512_min_ps(_mm512_max_ps(v, vlo), vhi);
                let qi8 = _mm512_cvtepi32_epi8(_mm512_cvtps_epi32(clamped));
                _mm_storeu_si128(out_q.add(g_off + i) as *mut __m128i, qi8);
                i += 16;
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c")]
#[allow(unused_unsafe)]
unsafe fn reduce_f16_to_int8_g128_avx2_f16c(
    inputs: &[*const u16],
    out_chunk: *mut u8,
    chunk_elems: usize,
    in_elem_base: usize,
    group_start: usize,
    group_count: usize,
) {
    use std::arch::x86_64::{
        __m128i, _mm256_add_ps, _mm256_castsi256_si128, _mm256_cvtph_ps, _mm256_cvtps_epi32,
        _mm256_extracti128_si256, _mm256_loadu_ps, _mm256_max_ps, _mm256_min_ps, _mm256_mul_ps,
        _mm256_set1_ps, _mm256_setzero_ps, _mm256_storeu_ps, _mm256_sub_ps, _mm_loadu_si128,
        _mm_packs_epi16, _mm_packs_epi32, _mm_storeu_si128,
    };
    let n = inputs.len();
    if !matches!(n, 2 | 4) {
        reduce_f16_to_int8_g128_scalar(
            inputs,
            out_chunk,
            chunk_elems,
            in_elem_base,
            group_start,
            group_count,
        );
        return;
    }
    let out_q = out_chunk;
    let out_scales = out_chunk.add(chunk_elems) as *mut f32;
    let mut buf = [0.0f32; 128];
    let mut max_lanes = [0.0f32; 8];
    let mut sum_lanes = [0.0f32; 8];
    unsafe {
        let vzero = _mm256_setzero_ps();
        let vlo = _mm256_set1_ps(-127.0f32);
        let vhi = _mm256_set1_ps(127.0f32);
        for g in group_start..(group_start + group_count) {
            let g_off = g * 128;
            let in_off = in_elem_base + g_off;
            let mut vmax = vzero;
            let mut v_abs_sum = vzero;
            if n == 2 {
                let (p0, p1) = (inputs[0].add(in_off), inputs[1].add(in_off));
                let mut i = 0usize;
                while i < 128 {
                    let v0 = _mm256_cvtph_ps(_mm_loadu_si128(p0.add(i) as *const __m128i));
                    let v1 = _mm256_cvtph_ps(_mm_loadu_si128(p1.add(i) as *const __m128i));
                    let sum = _mm256_add_ps(v0, v1);
                    _mm256_storeu_ps(buf.as_mut_ptr().add(i), sum);
                    let av = _mm256_max_ps(sum, _mm256_sub_ps(vzero, sum));
                    vmax = _mm256_max_ps(vmax, av);
                    v_abs_sum = _mm256_add_ps(v_abs_sum, av);
                    i += 8;
                }
            } else {
                let (p0, p1, p2, p3) = (
                    inputs[0].add(in_off),
                    inputs[1].add(in_off),
                    inputs[2].add(in_off),
                    inputs[3].add(in_off),
                );
                let mut i = 0usize;
                while i < 128 {
                    let v0 = _mm256_cvtph_ps(_mm_loadu_si128(p0.add(i) as *const __m128i));
                    let v1 = _mm256_cvtph_ps(_mm_loadu_si128(p1.add(i) as *const __m128i));
                    let v2 = _mm256_cvtph_ps(_mm_loadu_si128(p2.add(i) as *const __m128i));
                    let v3 = _mm256_cvtph_ps(_mm_loadu_si128(p3.add(i) as *const __m128i));
                    let sum = _mm256_add_ps(_mm256_add_ps(v0, v1), _mm256_add_ps(v2, v3));
                    _mm256_storeu_ps(buf.as_mut_ptr().add(i), sum);
                    let av = _mm256_max_ps(sum, _mm256_sub_ps(vzero, sum));
                    vmax = _mm256_max_ps(vmax, av);
                    v_abs_sum = _mm256_add_ps(v_abs_sum, av);
                    i += 8;
                }
            }
            _mm256_storeu_ps(max_lanes.as_mut_ptr(), vmax);
            _mm256_storeu_ps(sum_lanes.as_mut_ptr(), v_abs_sum);
            let mut amax = 0.0f32;
            let mut all_finite = true;
            for (&mx, &sm) in max_lanes.iter().zip(sum_lanes.iter()) {
                if !sm.is_finite() || !mx.is_finite() {
                    all_finite = false;
                } else if mx > amax {
                    amax = mx;
                }
            }
            if !all_finite {
                amax = 0.0f32;
                for v in &mut buf {
                    *v = sanitize_finite_f32_cpu(*v);
                    let av = v.abs();
                    if av > amax {
                        amax = av;
                    }
                }
            }
            let scale = if amax > 1.0e-12f32 {
                amax / 127.0f32
            } else {
                0.0f32
            };
            let inv_scale = if scale > 0.0f32 {
                127.0f32 / amax
            } else {
                0.0f32
            };
            std::ptr::write_unaligned(out_scales.add(g), scale);
            let v_inv = _mm256_set1_ps(inv_scale);
            let mut i = 0usize;
            while i < 128 {
                let c0 = _mm256_min_ps(
                    _mm256_max_ps(_mm256_mul_ps(_mm256_loadu_ps(buf.as_ptr().add(i)), v_inv), vlo),
                    vhi,
                );
                let c1 = _mm256_min_ps(
                    _mm256_max_ps(
                        _mm256_mul_ps(_mm256_loadu_ps(buf.as_ptr().add(i + 8)), v_inv),
                        vlo,
                    ),
                    vhi,
                );
                let q0 = _mm256_cvtps_epi32(c0);
                let q1 = _mm256_cvtps_epi32(c1);
                let p0 = _mm_packs_epi32(
                    _mm256_castsi256_si128(q0),
                    _mm256_extracti128_si256(q0, 1),
                );
                let p1 = _mm_packs_epi32(
                    _mm256_castsi256_si128(q1),
                    _mm256_extracti128_si256(q1, 1),
                );
                let b16 = _mm_packs_epi16(p0, p1);
                _mm_storeu_si128(out_q.add(g_off + i) as *mut __m128i, b16);
                i += 16;
            }
        }
    }
}

#[inline]
unsafe fn dispatch_reduce_f16_to_int8_g128(
    inputs: &[*const u16],
    out_chunk: *mut u8,
    chunk_elems: usize,
    in_elem_base: usize,
    group_start: usize,
    group_count: usize,
) {
    if group_count == 0 {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx512f") {
            reduce_f16_to_int8_g128_avx512f(
                inputs,
                out_chunk,
                chunk_elems,
                in_elem_base,
                group_start,
                group_count,
            );
            return;
        }
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("f16c") {
            reduce_f16_to_int8_g128_avx2_f16c(
                inputs,
                out_chunk,
                chunk_elems,
                in_elem_base,
                group_start,
                group_count,
            );
            return;
        }
    }
    reduce_f16_to_int8_g128_scalar(
        inputs,
        out_chunk,
        chunk_elems,
        in_elem_base,
        group_start,
        group_count,
    );
}

#[inline]
unsafe fn weighted_sum_f32_scalar(
    srcs: &[*const f32],
    weights: &[f32],
    dst: *mut f32,
    len: usize,
) {
    let n = srcs.len();
    match n {
        2 => {
            let p0 = srcs[0];
            let p1 = srcs[1];
            let w0 = weights[0];
            let w1 = weights[1];
            for i in 0..len {
                *dst.add(i) = (*p0.add(i)) * w0 + (*p1.add(i)) * w1;
            }
        }
        4 => {
            let p0 = srcs[0];
            let p1 = srcs[1];
            let p2 = srcs[2];
            let p3 = srcs[3];
            let (w0, w1, w2, w3) = (weights[0], weights[1], weights[2], weights[3]);
            for i in 0..len {
                let s01 = (*p0.add(i)) * w0 + (*p1.add(i)) * w1;
                let s23 = (*p2.add(i)) * w2 + (*p3.add(i)) * w3;
                *dst.add(i) = s01 + s23;
            }
        }
        _ => {
            for i in 0..len {
                let mut acc = 0.0f32;
                for r in 0..n {
                    acc += (*srcs[r].add(i)) * weights[r];
                }
                *dst.add(i) = acc;
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[allow(unused_unsafe)]
unsafe fn weighted_sum_f32_avx512f(
    srcs: &[*const f32],
    weights: &[f32],
    dst: *mut f32,
    len: usize,
) {
    use std::arch::x86_64::{
        _mm512_add_ps, _mm512_fmadd_ps, _mm512_loadu_ps, _mm512_mul_ps, _mm512_set1_ps,
        _mm512_storeu_ps,
    };
    let vec_len = len & !15usize;
    unsafe {
        match srcs.len() {
            2 => {
                let p0 = srcs[0];
                let p1 = srcs[1];
                let vw0 = _mm512_set1_ps(weights[0]);
                let vw1 = _mm512_set1_ps(weights[1]);
                let mut i = 0usize;
                while i < vec_len {
                    let a0 = _mm512_mul_ps(_mm512_loadu_ps(p0.add(i)), vw0);
                    let res = _mm512_fmadd_ps(_mm512_loadu_ps(p1.add(i)), vw1, a0);
                    _mm512_storeu_ps(dst.add(i), res);
                    i += 16;
                }
            }
            4 => {
                let (p0, p1, p2, p3) = (srcs[0], srcs[1], srcs[2], srcs[3]);
                let vw0 = _mm512_set1_ps(weights[0]);
                let vw1 = _mm512_set1_ps(weights[1]);
                let vw2 = _mm512_set1_ps(weights[2]);
                let vw3 = _mm512_set1_ps(weights[3]);
                let mut i = 0usize;
                while i < vec_len {
                    let s01 = _mm512_fmadd_ps(
                        _mm512_loadu_ps(p1.add(i)),
                        vw1,
                        _mm512_mul_ps(_mm512_loadu_ps(p0.add(i)), vw0),
                    );
                    let s23 = _mm512_fmadd_ps(
                        _mm512_loadu_ps(p3.add(i)),
                        vw3,
                        _mm512_mul_ps(_mm512_loadu_ps(p2.add(i)), vw2),
                    );
                    _mm512_storeu_ps(dst.add(i), _mm512_add_ps(s01, s23));
                    i += 16;
                }
            }
            _ => {
                weighted_sum_f32_scalar(srcs, weights, dst, len);
                return;
            }
        }
        if vec_len < len {
            let mut tail_srcs = [std::ptr::null::<f32>(); MAX_P2P_PEERS];
            for (r, &p) in srcs.iter().enumerate() {
                tail_srcs[r] = p.add(vec_len);
            }
            weighted_sum_f32_scalar(&tail_srcs[..srcs.len()], weights, dst.add(vec_len), len - vec_len);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(unused_unsafe)]
unsafe fn weighted_sum_f32_avx2_fma(
    srcs: &[*const f32],
    weights: &[f32],
    dst: *mut f32,
    len: usize,
) {
    use std::arch::x86_64::{
        _mm256_add_ps, _mm256_fmadd_ps, _mm256_loadu_ps, _mm256_mul_ps, _mm256_set1_ps,
        _mm256_storeu_ps,
    };
    let vec_len = len & !7usize;
    unsafe {
        match srcs.len() {
            2 => {
                let p0 = srcs[0];
                let p1 = srcs[1];
                let vw0 = _mm256_set1_ps(weights[0]);
                let vw1 = _mm256_set1_ps(weights[1]);
                let mut i = 0usize;
                while i < vec_len {
                    let a0 = _mm256_mul_ps(_mm256_loadu_ps(p0.add(i)), vw0);
                    let res = _mm256_fmadd_ps(_mm256_loadu_ps(p1.add(i)), vw1, a0);
                    _mm256_storeu_ps(dst.add(i), res);
                    i += 8;
                }
            }
            4 => {
                let (p0, p1, p2, p3) = (srcs[0], srcs[1], srcs[2], srcs[3]);
                let vw0 = _mm256_set1_ps(weights[0]);
                let vw1 = _mm256_set1_ps(weights[1]);
                let vw2 = _mm256_set1_ps(weights[2]);
                let vw3 = _mm256_set1_ps(weights[3]);
                let mut i = 0usize;
                while i < vec_len {
                    let s01 = _mm256_fmadd_ps(
                        _mm256_loadu_ps(p1.add(i)),
                        vw1,
                        _mm256_mul_ps(_mm256_loadu_ps(p0.add(i)), vw0),
                    );
                    let s23 = _mm256_fmadd_ps(
                        _mm256_loadu_ps(p3.add(i)),
                        vw3,
                        _mm256_mul_ps(_mm256_loadu_ps(p2.add(i)), vw2),
                    );
                    _mm256_storeu_ps(dst.add(i), _mm256_add_ps(s01, s23));
                    i += 8;
                }
            }
            _ => {
                weighted_sum_f32_scalar(srcs, weights, dst, len);
                return;
            }
        }
        if vec_len < len {
            let mut tail_srcs = [std::ptr::null::<f32>(); MAX_P2P_PEERS];
            for (r, &p) in srcs.iter().enumerate() {
                tail_srcs[r] = p.add(vec_len);
            }
            weighted_sum_f32_scalar(&tail_srcs[..srcs.len()], weights, dst.add(vec_len), len - vec_len);
        }
    }
}

#[inline]
unsafe fn dispatch_weighted_sum_f32(
    srcs: &[*const f32],
    weights: &[f32],
    dst: *mut f32,
    len: usize,
) {
    if len == 0 {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx512f") {
            weighted_sum_f32_avx512f(srcs, weights, dst, len);
            return;
        }
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            weighted_sum_f32_avx2_fma(srcs, weights, dst, len);
            return;
        }
    }
    weighted_sum_f32_scalar(srcs, weights, dst, len);
}

/// Channel identifier for [`CoarseSp4CommTicket`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CoarseCommChannel {
    ReduceScatter,
    AllGather,
    /// Full-token pipelined L3-resident FP16 AllReduce offloaded onto the rank's RS/AR worker thread.
    FullAllReduce,
}

struct CoarseTicketState {
    /// 0 = pending, 1 = H2D queued & `ev_done[slot]` recorded, 2 = failed (error in `err`).
    done: AtomicU8,
    err: Mutex<Option<String>>,
}

impl CoarseTicketState {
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

    fn finish_ok(&self, shared: &CoarseWorkerShared, epoch: u64) {
        let guard = shared.mu.lock().unwrap_or_else(|e| e.into_inner());
        self.done.store(1, Ordering::Release);
        let prev = shared.queued_epoch.load(Ordering::Relaxed);
        if epoch > prev {
            shared.queued_epoch.store(epoch, Ordering::Release);
        }
        shared.cv.notify_all();
        drop(guard);
    }

    fn finish_err(&self, shared: &CoarseWorkerShared, epoch: u64, msg: String) {
        *self.err.lock() = Some(msg);
        let guard = shared.mu.lock().unwrap_or_else(|e| e.into_inner());
        self.done.store(2, Ordering::Release);
        let prev = shared.queued_epoch.load(Ordering::Relaxed);
        if epoch > prev {
            shared.queued_epoch.store(epoch, Ordering::Release);
        }
        shared.cv.notify_all();
        drop(guard);
    }

    fn wait_queued(&self, shared: &CoarseWorkerShared) -> Result<()> {
        let mut status = self.done.load(Ordering::Acquire);
        if status == 0 {
            for _ in 0..FAST_WORKER_HANDOFF_SPINS {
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
                .clone()
                .unwrap_or_else(|| "CoarseSp4CommWorker failed".to_string());
            return Err(Sm75Error::Cuda { code: -1, msg });
        }
        Ok(())
    }
}

struct CoarseJob {
    channel: CoarseCommChannel,
    rank: usize,
    in_ptr: usize,
    out_ptr: usize,
    shard_elems: usize,
    epoch: u64,
    ticket: Arc<CoarseTicketState>,
    owner: Weak<HostPinnedAllReduceState>,
}

struct CoarseWorkerQueue {
    jobs: VecDeque<CoarseJob>,
    shutdown: bool,
}

struct CoarseWorkerShared {
    mu: StdMutex<CoarseWorkerQueue>,
    cv: Condvar,
    has_work: AtomicBool,
    shutdown_flag: AtomicBool,
    queued_epoch: AtomicU64,
    slot_submitted_epoch: [AtomicU64; HOST_PINNED_AR_SLOTS],
    slot_in_ev_consumed: [AtomicU64; HOST_PINNED_AR_SLOTS],
}

impl CoarseWorkerShared {
    fn new(initial_epoch: u64) -> Self {
        Self {
            mu: StdMutex::new(CoarseWorkerQueue {
                jobs: VecDeque::new(),
                shutdown: false,
            }),
            cv: Condvar::new(),
            has_work: AtomicBool::new(false),
            shutdown_flag: AtomicBool::new(false),
            queued_epoch: AtomicU64::new(initial_epoch),
            slot_submitted_epoch: std::array::from_fn(|_| AtomicU64::new(0)),
            slot_in_ev_consumed: std::array::from_fn(|_| AtomicU64::new(initial_epoch)),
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
        for _ in 0..FAST_WORKER_HANDOFF_SPINS {
            std::hint::spin_loop();
            if self.slot_in_ev_consumed[slot].load(Ordering::Acquire) >= target_epoch {
                return Ok(());
            }
            if faulted.load(Ordering::Acquire) || self.shutdown_flag.load(Ordering::Acquire) {
                return Err(Sm75Error::Cuda {
                    code: -1,
                    msg: "CoarseSp4CommWorker aborted while waiting for slot event handoff"
                        .to_string(),
                });
            }
        }
        let mut guard = self.mu.lock().unwrap_or_else(|e| e.into_inner());
        while self.slot_in_ev_consumed[slot].load(Ordering::Acquire) < target_epoch {
            if faulted.load(Ordering::Acquire) || guard.shutdown {
                return Err(Sm75Error::Cuda {
                    code: -1,
                    msg: "CoarseSp4CommWorker aborted while waiting for slot event handoff"
                        .to_string(),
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

    fn wait_for_queued_epoch(&self, target_epoch: u64) {
        if target_epoch == 0 || self.queued_epoch.load(Ordering::Acquire) >= target_epoch {
            return;
        }
        for _ in 0..FAST_WORKER_HANDOFF_SPINS {
            std::hint::spin_loop();
            if self.queued_epoch.load(Ordering::Acquire) >= target_epoch {
                return;
            }
        }
        let mut guard = self.mu.lock().unwrap_or_else(|e| e.into_inner());
        while self.queued_epoch.load(Ordering::Acquire) < target_epoch && !guard.shutdown {
            guard = self.cv.wait(guard).unwrap_or_else(|e| e.into_inner());
        }
    }
}

/// Per-rank non-blocking host comm helper thread executing coarse-shard RS or AG barrier +
/// SIMD FP32 reduction + single contiguous H2D off the GPU worker thread.
///
/// Separate workers for RS and AG eliminate cross-channel barrier deadlocks and allow
/// full-duplex D2H(RS) + H2D(AG) overlap on PCIe Gen3 x8 non-switch hosts.
struct CoarseSp4CommWorker {
    shared: Arc<CoarseWorkerShared>,
    handle: Option<JoinHandle<()>>,
}

impl CoarseSp4CommWorker {
    fn spawn(
        channel: CoarseCommChannel,
        rank: usize,
        device_id: i32,
        numa_node: i32,
        is_real_cuda: bool,
        initial_epoch: u64,
    ) -> Result<Self> {
        let shared = Arc::new(CoarseWorkerShared::new(initial_epoch));
        let shared_bg = Arc::clone(&shared);
        let ch_name = match channel {
            CoarseCommChannel::ReduceScatter | CoarseCommChannel::FullAllReduce => "rs",
            CoarseCommChannel::AllGather => "ag",
        };
        let handle = thread::Builder::new()
            .name(format!("sm75-sp4-{ch_name}-r{rank}"))
            .spawn(move || {
                let _ = bind_current_thread_to_numa_node(numa_node);
                let init_err = if is_real_cuda {
                    match standalone_cudart() {
                        Some(rt) => {
                            let rc = unsafe { (rt.set_device)(device_id) };
                            if rc != CUDA_SUCCESS {
                                Some(format!(
                                    "cudaSetDevice({device_id}) failed in {ch_name} worker r{rank}: rc={rc}"
                                ))
                            } else {
                                None
                            }
                        }
                        None => Some(format!(
                            "libcudart.so unavailable in {ch_name} worker r{rank}"
                        )),
                    }
                } else {
                    None
                };

                loop {
                    let job = {
                        // Active prefill fast path: spin briefly (<1 us handoff) before sleeping on Condvar (0% idle CPU).
                        if !shared_bg.has_work.load(Ordering::Acquire)
                            && !shared_bg.shutdown_flag.load(Ordering::Acquire)
                        {
                            for _ in 0..FAST_WORKER_HANDOFF_SPINS {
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
                    let slot = (job.epoch as usize) & HOST_PINNED_AR_SLOT_MASK;
                    if let Some(ref msg) = init_err {
                        if let Some(state) = job.owner.upgrade() {
                            state.abort();
                        }
                        shared_bg.mark_in_ev_consumed(slot, job.epoch);
                        job.ticket.finish_err(&shared_bg, job.epoch, msg.clone());
                        continue;
                    }
                    let Some(state) = job.owner.upgrade() else {
                        shared_bg.mark_in_ev_consumed(slot, job.epoch);
                        job.ticket.finish_err(
                            &shared_bg,
                            job.epoch,
                            "HostPinnedAllReduceState dropped before coarse job executed"
                                .to_string(),
                        );
                        continue;
                    };
                    if state.is_aborted() {
                        shared_bg.mark_in_ev_consumed(slot, job.epoch);
                        job.ticket.finish_err(
                            &shared_bg,
                            job.epoch,
                            "HostPinnedAllReduceState aborted before coarse job executed"
                                .to_string(),
                        );
                        continue;
                    }
                    let exec_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| unsafe {
                        match job.channel {
                            CoarseCommChannel::ReduceScatter => state
                                .finish_reduce_scatter_coarse_h2d_impl(
                                    job.rank,
                                    job.out_ptr as *mut c_void,
                                    job.shard_elems,
                                    job.epoch,
                                    None,
                                ),
                            CoarseCommChannel::AllGather => state
                                .finish_allgather_coarse_h2d_impl(
                                    job.rank,
                                    job.out_ptr as *mut c_void,
                                    job.shard_elems,
                                    job.epoch,
                                    None,
                                ),
                            CoarseCommChannel::FullAllReduce => state
                                .exec_full_ar_job_on_worker(
                                    job.rank,
                                    job.in_ptr as *const c_void,
                                    job.out_ptr as *mut c_void,
                                    job.shard_elems,
                                    job.epoch,
                                    &shared_bg,
                                ),
                        }
                    }));
                    match exec_res {
                        Ok(Ok(())) => {
                            shared_bg.mark_in_ev_consumed(slot, job.epoch);
                            job.ticket.finish_ok(&shared_bg, job.epoch);
                        }
                        Ok(Err(err)) => {
                            state.abort();
                            shared_bg.mark_in_ev_consumed(slot, job.epoch);
                            job.ticket
                                .finish_err(&shared_bg, job.epoch, err.to_string());
                        }
                        Err(_) => {
                            state.abort();
                            shared_bg.mark_in_ev_consumed(slot, job.epoch);
                            job.ticket.finish_err(
                                &shared_bg,
                                job.epoch,
                                "CoarseSp4CommWorker panicked during collective execution"
                                    .to_string(),
                            );
                        }
                    }
                }
            })
            .map_err(|e| Sm75Error::Cuda {
                code: -1,
                msg: format!("failed to spawn CoarseSp4CommWorker({ch_name}, r{rank}): {e}"),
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
            let drained: Vec<CoarseJob> = guard.jobs.drain(..).collect();
            self.shared.cv.notify_all();
            drained
        };
        for job in pending {
            let slot = (job.epoch as usize) & HOST_PINNED_AR_SLOT_MASK;
            self.shared.mark_in_ev_consumed(slot, job.epoch);
            job.ticket.finish_err(
                &self.shared,
                job.epoch,
                "CoarseSp4CommWorker shut down before job executed".to_string(),
            );
        }
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

impl Drop for CoarseSp4CommWorker {
    fn drop(&mut self) {
        self.shutdown();
    }
}

/// Async ticket returned by [`HostPinnedAllReduceState::submit_reduce_scatter_coarse`] and
/// [`HostPinnedAllReduceState::submit_allgather_coarse`]. Pass to
/// [`HostPinnedAllReduceState::wait_coarse_ticket`] on the consuming stream before reading
/// the output tensor so the GPU synchronizes solely via `cudaStreamWaitEvent(ev_done[slot])`.
pub struct CoarseSp4CommTicket {
    channel: CoarseCommChannel,
    rank: usize,
    epoch: u64,
    slot: usize,
    async_state: Option<(Arc<CoarseWorkerShared>, Arc<CoarseTicketState>)>,
}

impl CoarseSp4CommTicket {
    #[inline]
    pub fn channel(&self) -> CoarseCommChannel {
        self.channel
    }

    #[inline]
    pub fn rank(&self) -> usize {
        self.rank
    }

    #[inline]
    pub fn epoch(&self) -> u64 {
        self.epoch
    }

    #[inline]
    pub fn slot(&self) -> usize {
        self.slot
    }

    /// Returns `true` if the operation already executed and fenced synchronously on submission
    /// (e.g. `SM75_HOST_COMM_ASYNC=0` or zero-length tensor).
    #[inline]
    pub fn is_sync_completed(&self) -> bool {
        self.async_state.is_none()
    }

    /// Returns `true` once the helper thread has queued H2D and recorded `ev_done[slot]`.
    #[inline]
    pub fn is_ready(&self) -> bool {
        match &self.async_state {
            None => true,
            Some((_, ticket)) => ticket.is_done(),
        }
    }
}

static HOST_PINNED_AR_REGISTRY: OnceLock<Mutex<HashMap<Vec<i32>, Arc<HostPinnedAllReduceState>>>> =
    OnceLock::new();

/// 4-slot ring Pipelined Pinned-RAM Full-Duplex D2H + Balanced FP32 Sum `(a+b)+(c+d)` + H2D
/// AllReduce / ReduceScatter / AllGather (Contracts `C-001b` & `C-104`).
///
/// Supports `tp in {2, 4, 8}`, 100% lossless FP16 (zero compression), 0% SM occupancy, and:
/// - Legacy 16-chunk full-token AR & RS/AG methods (`slot = epoch & 3`, 100% backwards-compatible).
/// - Coarse-shard `tp`-chunk rotated RS (`1` event sync + `1` barrier + SIMD FP32 reduce + `1` H2D).
/// - Contiguous `[tp, shard_elems]` AG (`1` event sync + `1` barrier + `1` contiguous H2D).
/// - Optional per-rank async `CoarseSp4CommWorker` helper threads (`SM75_HOST_COMM_ASYNC`, default `1`).
pub struct HostPinnedAllReduceState {
    // Declared FIRST so worker threads are cleanly shut down and joined before freeing CUDA/pinned buffers.
    rs_workers: [Mutex<Option<CoarseSp4CommWorker>>; MAX_P2P_PEERS],
    ag_workers: [Mutex<Option<CoarseSp4CommWorker>>; MAX_P2P_PEERS],
    device_ids: Vec<i32>,
    world_size: usize,
    cap_elems: usize,
    ag_cap_shard_elems: usize,
    is_real_cuda: bool,
    coarse_async_enabled: AtomicBool,
    faulted: Arc<AtomicBool>,
    rank_numa_nodes: Vec<i32>,
    rank_socket_idx: Vec<usize>,
    rank_local_idx: Vec<usize>,
    socket_members: Vec<Vec<usize>>,
    num_sockets: usize,
    host_in: [Vec<PortablePinnedBytes>; HOST_PINNED_AR_SLOTS],
    socket_partials: Option<[Vec<PortablePinnedBytes>; HOST_PINNED_AR_SLOTS]>,
    host_out: [PortablePinnedBytes; HOST_PINNED_AR_SLOTS],
    ranks: Vec<HostPinnedRankCuda<HOST_PINNED_AR_CHUNKS, HOST_PINNED_AR_SLOTS>>,
    rank_epoch: [CacheAlignedAtomicU64; MAX_P2P_PEERS],
    d2h_ready: Box<
        [[[CacheAlignedAtomicU64; MAX_P2P_PEERS]; HOST_PINNED_AR_CHUNKS]; HOST_PINNED_AR_SLOTS],
    >,
    socket_reduce_ready: Box<
        [[[CacheAlignedAtomicU64; MAX_P2P_PEERS]; HOST_PINNED_AR_CHUNKS]; HOST_PINNED_AR_SLOTS],
    >,
    reduce_ready: Box<
        [[[CacheAlignedAtomicU64; MAX_P2P_PEERS]; HOST_PINNED_AR_CHUNKS]; HOST_PINNED_AR_SLOTS],
    >,
    rs_coarse_done: Box<[[CacheAlignedAtomicU64; MAX_P2P_PEERS]; HOST_PINNED_AR_SLOTS]>,
    slot_h2d_done: Box<[[CacheAlignedAtomicU64; MAX_P2P_PEERS]; HOST_PINNED_AR_SLOTS]>,
    // Dedicated 4-slot contiguous `[tp, ag_cap_shard_elems]` AllGather buffer shared safely across
    // legacy (`p * ag_cap_shard_elems`) and coarse (`p * shard_elems`) epochs with zero extra RAM.
    ag_host_buf: [PortablePinnedBytes; HOST_PINNED_AR_SLOTS],
    ag_ranks: Vec<HostPinnedRankCuda<HOST_PINNED_AG_CHUNKS, HOST_PINNED_AR_SLOTS>>,
    ag_rank_epoch: [CacheAlignedAtomicU64; MAX_P2P_PEERS],
    ag_d2h_ready: Box<
        [[[CacheAlignedAtomicU64; MAX_P2P_PEERS]; HOST_PINNED_AG_CHUNKS]; HOST_PINNED_AR_SLOTS],
    >,
    ag_h2d_done: Box<[[CacheAlignedAtomicU64; MAX_P2P_PEERS]; HOST_PINNED_AR_SLOTS]>,
}

impl std::fmt::Debug for HostPinnedAllReduceState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HostPinnedAllReduceState")
            .field("device_ids", &self.device_ids)
            .field("world_size", &self.world_size)
            .field("cap_elems", &self.cap_elems)
            .field("slots", &HOST_PINNED_AR_SLOTS)
            .field("num_sockets", &self.num_sockets)
            .field("rank_numa_nodes", &self.rank_numa_nodes)
            .field("coarse_async_enabled", &self.coarse_async_enabled())
            .field("is_aborted", &self.is_aborted())
            .field("is_real_cuda", &self.is_real_cuda)
            .finish()
    }
}

impl HostPinnedAllReduceState {
    /// Obtain or initialize the process-wide shared [`HostPinnedAllReduceState`] for `device_ids`
    /// with capacity `>= cap_elems` FP16 elements per rank per ring slot.
    pub fn get_or_init_for_group(
        runtime: &CudaRuntime,
        device_ids: &[i32],
        cap_elems: usize,
    ) -> Result<Arc<Self>> {
        let detected_numa = query_device_numa_nodes(runtime, device_ids);
        Self::get_or_init_for_group_with_numa(runtime, device_ids, cap_elems, &detected_numa)
    }

    /// Obtain or initialize [`HostPinnedAllReduceState`] with explicit per-rank NUMA node IDs
    /// (enables NUMA-local first-touch pinned allocation + 2-stage intra-socket then cross-UPI
    /// reduction whenever `numa_nodes` spans `> 1` sockets with `>= 2` GPUs per socket).
    pub fn get_or_init_for_group_with_numa(
        runtime: &CudaRuntime,
        device_ids: &[i32],
        cap_elems: usize,
        numa_nodes: &[i32],
    ) -> Result<Arc<Self>> {
        let tp = device_ids.len();
        if !matches!(tp, 2 | 4 | 8) {
            return Err(Sm75Error::InvalidConfig(format!(
                "HostPinnedAllReduceState requires world_size in {{2, 4, 8}}, got {tp}"
            )));
        }
        let rank_numa_nodes: Vec<i32> = if numa_nodes.len() == tp {
            numa_nodes.iter().map(|&n| n.max(0)).collect()
        } else {
            vec![0; tp]
        };
        let aligned_cap = (cap_elems.max(65_536) + 255) & !255usize;
        let key = device_ids.to_vec();
        let registry = HOST_PINNED_AR_REGISTRY.get_or_init(|| Mutex::new(HashMap::new()));
        let mut guard = registry.lock();
        if let Some(existing) = guard.get(&key) {
            if existing.cap_elems >= aligned_cap
                && existing.is_real_cuda == !runtime.is_mock()
                && existing.rank_numa_nodes == rank_numa_nodes
                && !existing.is_aborted()
            {
                return Ok(Arc::clone(existing));
            }
        }

        // Partition ranks into deterministic socket groups ordered by NUMA node ID.
        let mut by_numa: BTreeMap<i32, Vec<usize>> = BTreeMap::new();
        for (rank, &node) in rank_numa_nodes.iter().enumerate() {
            by_numa.entry(node).or_default().push(rank);
        }
        let socket_numa_ids: Vec<i32> = by_numa.keys().copied().collect();
        let socket_members: Vec<Vec<usize>> = by_numa.into_values().collect();
        let num_sockets = socket_members.len().max(1);
        let mut rank_socket_idx = vec![0usize; tp];
        let mut rank_local_idx = vec![0usize; tp];
        for (s_idx, members) in socket_members.iter().enumerate() {
            for (loc_idx, &r) in members.iter().enumerate() {
                rank_socket_idx[r] = s_idx;
                rank_local_idx[r] = loc_idx;
            }
        }
        let use_two_stage = num_sockets > 1 && socket_members.iter().all(|m| m.len() >= 2);

        let buf_bytes = aligned_cap
            .checked_mul(2)
            .ok_or_else(|| Sm75Error::InvalidConfig("HostPinnedAllReduceState cap_elems overflow".into()))?;
        let mut host_in_slots = Vec::with_capacity(HOST_PINNED_AR_SLOTS);
        for _ in 0..HOST_PINNED_AR_SLOTS {
            let mut slot_vec = Vec::with_capacity(tp);
            for r in 0..tp {
                slot_vec.push(PortablePinnedBytes::allocate_on_numa(
                    runtime,
                    buf_bytes,
                    Some(rank_numa_nodes[r]),
                )?);
            }
            host_in_slots.push(slot_vec);
        }
        let host_in: [Vec<PortablePinnedBytes>; HOST_PINNED_AR_SLOTS] = host_in_slots
            .try_into()
            .map_err(|_| Sm75Error::InvalidConfig("host_in slot init failed".into()))?;

        let socket_partials = if use_two_stage {
            let mut partial_slots = Vec::with_capacity(HOST_PINNED_AR_SLOTS);
            for _ in 0..HOST_PINNED_AR_SLOTS {
                let mut sock_vec = Vec::with_capacity(num_sockets);
                for &node_id in &socket_numa_ids {
                    sock_vec.push(PortablePinnedBytes::allocate_on_numa(
                        runtime,
                        buf_bytes,
                        Some(node_id),
                    )?);
                }
                partial_slots.push(sock_vec);
            }
            let arr: [Vec<PortablePinnedBytes>; HOST_PINNED_AR_SLOTS] = partial_slots
                .try_into()
                .map_err(|_| Sm75Error::InvalidConfig("socket_partials slot init failed".into()))?;
            Some(arr)
        } else {
            None
        };

        let mut host_out_slots = Vec::with_capacity(HOST_PINNED_AR_SLOTS);
        for s in 0..HOST_PINNED_AR_SLOTS {
            let out_node = socket_numa_ids.get(s % num_sockets).copied();
            host_out_slots.push(PortablePinnedBytes::allocate_on_numa(
                runtime,
                buf_bytes,
                out_node,
            )?);
        }
        let host_out: [PortablePinnedBytes; HOST_PINNED_AR_SLOTS] = host_out_slots
            .try_into()
            .map_err(|_| Sm75Error::InvalidConfig("host_out slot init failed".into()))?;

        let ag_cap_shard_elems = ((aligned_cap.div_ceil(tp) + 255) & !255usize).max(16_384);
        let ag_buf_bytes = ag_cap_shard_elems
            .checked_mul(tp)
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(|| Sm75Error::InvalidConfig("HostPinnedAllReduceState ag_cap overflow".into()))?;
        let mut ag_host_slots = Vec::with_capacity(HOST_PINNED_AR_SLOTS);
        for s in 0..HOST_PINNED_AR_SLOTS {
            let ag_node = socket_numa_ids.get(s % num_sockets).copied();
            ag_host_slots.push(PortablePinnedBytes::allocate_on_numa(
                runtime,
                ag_buf_bytes,
                ag_node,
            )?);
        }
        let ag_host_buf: [PortablePinnedBytes; HOST_PINNED_AR_SLOTS] = ag_host_slots
            .try_into()
            .map_err(|_| Sm75Error::InvalidConfig("ag_host_buf slot init failed".into()))?;

        let mut ranks = Vec::with_capacity(tp);
        let mut ag_ranks = Vec::with_capacity(tp);
        for &dev in device_ids {
            ranks.push(HostPinnedRankCuda::create(runtime, dev)?);
            ag_ranks.push(HostPinnedRankCuda::create(runtime, dev)?);
        }

        let d2h_ready: Box<
            [[[CacheAlignedAtomicU64; MAX_P2P_PEERS]; HOST_PINNED_AR_CHUNKS]; HOST_PINNED_AR_SLOTS],
        > = Box::new(std::array::from_fn(|_| {
            std::array::from_fn(|_| std::array::from_fn(|_| CacheAlignedAtomicU64::new(0)))
        }));
        let socket_reduce_ready: Box<
            [[[CacheAlignedAtomicU64; MAX_P2P_PEERS]; HOST_PINNED_AR_CHUNKS]; HOST_PINNED_AR_SLOTS],
        > = Box::new(std::array::from_fn(|_| {
            std::array::from_fn(|_| std::array::from_fn(|_| CacheAlignedAtomicU64::new(0)))
        }));
        let reduce_ready: Box<
            [[[CacheAlignedAtomicU64; MAX_P2P_PEERS]; HOST_PINNED_AR_CHUNKS]; HOST_PINNED_AR_SLOTS],
        > = Box::new(std::array::from_fn(|_| {
            std::array::from_fn(|_| std::array::from_fn(|_| CacheAlignedAtomicU64::new(0)))
        }));
        let rs_coarse_done: Box<[[CacheAlignedAtomicU64; MAX_P2P_PEERS]; HOST_PINNED_AR_SLOTS]> =
            Box::new(std::array::from_fn(|_| {
                std::array::from_fn(|_| CacheAlignedAtomicU64::new(0))
            }));
        let slot_h2d_done: Box<[[CacheAlignedAtomicU64; MAX_P2P_PEERS]; HOST_PINNED_AR_SLOTS]> =
            Box::new(std::array::from_fn(|_| {
                std::array::from_fn(|_| CacheAlignedAtomicU64::new(0))
            }));
        let rank_epoch: [CacheAlignedAtomicU64; MAX_P2P_PEERS] =
            std::array::from_fn(|_| CacheAlignedAtomicU64::new(0));
        let ag_d2h_ready: Box<
            [[[CacheAlignedAtomicU64; MAX_P2P_PEERS]; HOST_PINNED_AG_CHUNKS]; HOST_PINNED_AR_SLOTS],
        > = Box::new(std::array::from_fn(|_| {
            std::array::from_fn(|_| std::array::from_fn(|_| CacheAlignedAtomicU64::new(0)))
        }));
        let ag_h2d_done: Box<[[CacheAlignedAtomicU64; MAX_P2P_PEERS]; HOST_PINNED_AR_SLOTS]> =
            Box::new(std::array::from_fn(|_| {
                std::array::from_fn(|_| CacheAlignedAtomicU64::new(0))
            }));
        let ag_rank_epoch: [CacheAlignedAtomicU64; MAX_P2P_PEERS] =
            std::array::from_fn(|_| CacheAlignedAtomicU64::new(0));

        let state = Arc::new(Self {
            rs_workers: std::array::from_fn(|_| Mutex::new(None)),
            ag_workers: std::array::from_fn(|_| Mutex::new(None)),
            device_ids: key.clone(),
            world_size: tp,
            cap_elems: aligned_cap,
            ag_cap_shard_elems,
            is_real_cuda: !runtime.is_mock(),
            coarse_async_enabled: AtomicBool::new(host_comm_async_from_env()),
            faulted: Arc::new(AtomicBool::new(false)),
            rank_numa_nodes,
            rank_socket_idx,
            rank_local_idx,
            socket_members,
            num_sockets,
            host_in,
            socket_partials,
            host_out,
            ranks,
            rank_epoch,
            d2h_ready,
            socket_reduce_ready,
            reduce_ready,
            rs_coarse_done,
            slot_h2d_done,
            ag_host_buf,
            ag_ranks,
            ag_rank_epoch,
            ag_d2h_ready,
            ag_h2d_done,
        });
        guard.insert(key, Arc::clone(&state));
        Ok(state)
    }

    #[inline]
    pub fn world_size(&self) -> usize {
        self.world_size
    }

    #[inline]
    pub fn cap_elems(&self) -> usize {
        self.cap_elems
    }

    #[inline]
    pub fn ag_cap_shard_elems(&self) -> usize {
        self.ag_cap_shard_elems
    }

    #[inline]
    pub fn ring_slots(&self) -> usize {
        HOST_PINNED_AR_SLOTS
    }

    #[inline]
    pub fn device_ids(&self) -> &[i32] {
        &self.device_ids
    }

    #[inline]
    pub fn num_sockets(&self) -> usize {
        self.num_sockets
    }

    #[inline]
    pub fn uses_two_stage_numa_reduce(&self) -> bool {
        self.socket_partials.is_some()
    }

    #[inline]
    pub fn rank_numa_nodes(&self) -> &[i32] {
        &self.rank_numa_nodes
    }

    /// Touch rank `rank`'s pinned slices from the calling rank worker thread (after binding
    /// to its GPU's NUMA node) to warm NUMA-local pages and TLBs before the first collective.
    pub fn first_touch_rank_slice(&self, rank: usize) {
        if rank >= self.world_size {
            return;
        }
        let slice_bytes = (self.cap_elems / self.world_size).saturating_mul(2);
        let slice_off = rank.saturating_mul(slice_bytes);
        let ag_shard_bytes = self.ag_cap_shard_elems.saturating_mul(2);
        let ag_off = rank.saturating_mul(ag_shard_bytes);
        for slot in 0..HOST_PINNED_AR_SLOTS {
            self.host_in[slot][rank].first_touch_slice(0, self.cap_elems.saturating_mul(2));
            self.host_out[slot].first_touch_slice(slice_off, slice_bytes);
            self.ag_host_buf[slot].first_touch_slice(ag_off, ag_shard_bytes);
            if let Some(ref partials) = self.socket_partials {
                let s_idx = self.rank_socket_idx[rank];
                let sock_len = self.socket_members[s_idx].len().max(1);
                let loc_bytes = (self.cap_elems / sock_len).saturating_mul(2);
                let loc_off = self.rank_local_idx[rank].saturating_mul(loc_bytes);
                partials[slot][s_idx].first_touch_slice(loc_off, loc_bytes);
            }
        }
    }

    /// Signal an unrecoverable collective fault so any peer waiting on an epoch gate wakes up
    /// immediately with `Err` instead of spinning forever.
    #[inline]
    pub fn abort(&self) {
        self.faulted.store(true, Ordering::Release);
        for r in 0..self.world_size {
            for slot in [&self.rs_workers[r], &self.ag_workers[r]] {
                let shared = {
                    let guard = slot.lock();
                    guard.as_ref().map(|w| Arc::clone(&w.shared))
                };
                if let Some(shared) = shared {
                    let _mu = shared.mu.lock().unwrap_or_else(|e| e.into_inner());
                    shared.cv.notify_all();
                }
            }
        }
    }

    #[inline]
    pub fn fault_flag(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.faulted)
    }

    #[inline]
    pub fn is_aborted(&self) -> bool {
        self.faulted.load(Ordering::Acquire)
    }

    #[inline]
    pub fn reset_fault(&self) {
        self.faulted.store(false, Ordering::Release);
    }

    #[inline]
    pub fn coarse_async_enabled(&self) -> bool {
        self.coarse_async_enabled.load(Ordering::Acquire)
    }

    pub fn set_coarse_async_enabled(&self, enabled: bool) {
        self.coarse_async_enabled.store(enabled, Ordering::Release);
    }

    fn get_or_spawn_coarse_worker(
        &self,
        channel: CoarseCommChannel,
        rank: usize,
    ) -> Result<Arc<CoarseWorkerShared>> {
        let slot = match channel {
            CoarseCommChannel::ReduceScatter | CoarseCommChannel::FullAllReduce => {
                &self.rs_workers[rank]
            }
            CoarseCommChannel::AllGather => &self.ag_workers[rank],
        };
        let mut guard = slot.lock();
        if let Some(worker) = guard.as_ref() {
            return Ok(Arc::clone(&worker.shared));
        }
        let initial_epoch = match channel {
            CoarseCommChannel::ReduceScatter | CoarseCommChannel::FullAllReduce => {
                self.rank_epoch[rank].0.load(Ordering::Acquire)
            }
            CoarseCommChannel::AllGather => self.ag_rank_epoch[rank].0.load(Ordering::Acquire),
        };
        let worker = CoarseSp4CommWorker::spawn(
            channel,
            rank,
            self.device_ids[rank],
            self.rank_numa_nodes[rank],
            self.is_real_cuda,
            initial_epoch,
        )?;
        let shared = Arc::clone(&worker.shared);
        *guard = Some(worker);
        Ok(shared)
    }

    fn wait_worker_slot_if_spawned(&self, channel: CoarseCommChannel, rank: usize, slot: usize) {
        let worker_slot = match channel {
            CoarseCommChannel::ReduceScatter | CoarseCommChannel::FullAllReduce => {
                &self.rs_workers[rank]
            }
            CoarseCommChannel::AllGather => &self.ag_workers[rank],
        };
        let shared = {
            let guard = worker_slot.lock();
            guard.as_ref().map(|w| Arc::clone(&w.shared))
        };
        if let Some(shared) = shared {
            let prev_submitted = shared.slot_submitted_epoch[slot].load(Ordering::Acquire);
            if prev_submitted > 0 {
                shared.wait_for_queued_epoch(prev_submitted);
            }
        }
    }

    fn wait_all_worker_slots_if_spawned(&self, channel: CoarseCommChannel, rank: usize) {
        let worker_slot = match channel {
            CoarseCommChannel::ReduceScatter | CoarseCommChannel::FullAllReduce => {
                &self.rs_workers[rank]
            }
            CoarseCommChannel::AllGather => &self.ag_workers[rank],
        };
        let shared = {
            let guard = worker_slot.lock();
            guard.as_ref().map(|w| Arc::clone(&w.shared))
        };
        if let Some(shared) = shared {
            let max_submitted = shared
                .slot_submitted_epoch
                .iter()
                .map(|a| a.load(Ordering::Acquire))
                .max()
                .unwrap_or(0);
            if max_submitted > 0 {
                shared.wait_for_queued_epoch(max_submitted);
            }
        }
    }

    #[inline]
    fn validate_coarse_rs_args(&self, rank: usize, shard_elems: usize) -> Result<usize> {
        let tp = self.world_size;
        if rank >= tp {
            return Err(Sm75Error::InvalidConfig(format!(
                "HostPinnedAllReduceState coarse RS rank={rank} >= world_size={tp}"
            )));
        }
        let total_elems = shard_elems.checked_mul(tp).ok_or_else(|| {
            Sm75Error::InvalidConfig("coarse RS total_elems overflow".to_string())
        })?;
        if total_elems > self.cap_elems {
            return Err(Sm75Error::InvalidConfig(format!(
                "HostPinnedAllReduceState coarse RS total_elems={total_elems} > cap_elems={}",
                self.cap_elems
            )));
        }
        Ok(total_elems)
    }

    #[inline]
    fn validate_coarse_ag_args(&self, rank: usize, shard_elems: usize) -> Result<usize> {
        let tp = self.world_size;
        if rank >= tp {
            return Err(Sm75Error::InvalidConfig(format!(
                "HostPinnedAllReduceState coarse AG rank={rank} >= world_size={tp}"
            )));
        }
        if shard_elems > self.ag_cap_shard_elems {
            return Err(Sm75Error::InvalidConfig(format!(
                "HostPinnedAllReduceState coarse AG shard_elems={shard_elems} > ag_cap_shard_elems={}",
                self.ag_cap_shard_elems
            )));
        }
        shard_elems.checked_mul(tp).ok_or_else(|| {
            Sm75Error::InvalidConfig("coarse AG total_elems overflow".to_string())
        })
    }

    #[inline]
    fn chunk_count_for_elems(num_elems: usize) -> usize {
        if num_elems == 0 {
            0
        } else if num_elems < 65_536 {
            num_elems.div_ceil(4096).clamp(1, HOST_PINNED_AR_CHUNKS)
        } else {
            HOST_PINNED_AR_CHUNKS
        }
    }

    /// Stage 1 (non-blocking): fence `stream_d2h` on `compute_stream`, enqueue 16-chunk async D2H
    /// into this rank's double-buffered portable pinned input slot, and return monotonic `epoch`.
    ///
    /// # Safety
    /// `in_ptr` must be valid for `num_elems` FP16 elements (`num_elems * 2` bytes) on rank's GPU.
    pub unsafe fn begin_d2h(
        &self,
        rank: usize,
        in_ptr: *const c_void,
        num_elems: usize,
        compute_stream: &CudaStream,
    ) -> Result<u64> {
        let res = self.begin_d2h_inner(rank, in_ptr, num_elems, compute_stream);
        if res.is_err() {
            self.abort();
        }
        res
    }

    unsafe fn begin_d2h_inner(
        &self,
        rank: usize,
        in_ptr: *const c_void,
        num_elems: usize,
        compute_stream: &CudaStream,
    ) -> Result<u64> {
        if rank >= self.world_size {
            return Err(Sm75Error::InvalidConfig(format!(
                "HostPinnedAllReduceState::begin_d2h rank={rank} >= world_size={}",
                self.world_size
            )));
        }
        if num_elems > self.cap_elems {
            return Err(Sm75Error::InvalidConfig(format!(
                "HostPinnedAllReduceState::begin_d2h num_elems={num_elems} > cap_elems={}",
                self.cap_elems
            )));
        }
        let epoch = self.rank_epoch[rank].0.fetch_add(1, Ordering::Relaxed) + 1;
        let slot = (epoch as usize) & HOST_PINNED_AR_SLOT_MASK;
        // Wait for any prior async coarse RS job on `slot` to finish queueing H2D and recording
        // `ev_done[slot]` BEFORE calling `cudaEventSynchronize(ev_done[slot])` or bumping `rs_coarse_done`.
        self.wait_worker_slot_if_spawned(CoarseCommChannel::ReduceScatter, rank, slot);
        if num_elems == 0 {
            self.rs_coarse_done[slot][rank]
                .0
                .store(epoch, Ordering::Release);
            self.slot_h2d_done[slot][rank]
                .0
                .store(epoch, Ordering::Release);
            self.mark_worker_in_ev_consumed_if_spawned(
                CoarseCommChannel::ReduceScatter,
                rank,
                slot,
                epoch,
            );
            return Ok(epoch);
        }
        let tp = self.world_size;
        if epoch > HOST_PINNED_AR_SLOTS as u64 {
            let prev_ep = epoch - HOST_PINNED_AR_SLOTS as u64;
            if self.is_real_cuda {
                let rt = standalone_cudart().ok_or_else(|| Sm75Error::Cuda {
                    code: -1,
                    msg: "libcudart.so unavailable in HostPinnedAllReduceState::begin_d2h"
                        .to_string(),
                })?;
                fast_event_sync(
                    rt,
                    self.ranks[rank].ev_done[slot],
                    "cudaEventSynchronize(host_pinned_prev_slot_done)",
                )?;
            }
            self.slot_h2d_done[slot][rank]
                .0
                .store(prev_ep, Ordering::Release);
            for peer in 0..tp {
                wait_epoch_abortable(
                    &self.rs_coarse_done[slot][peer].0,
                    prev_ep,
                    &self.faulted,
                    "host_pinned_begin_d2h_prev_slot",
                )?;
                wait_epoch_abortable(
                    &self.slot_h2d_done[slot][peer].0,
                    prev_ep,
                    &self.faulted,
                    "host_pinned_begin_d2h_prev_slot_h2d",
                )?;
            }
        }
        let num_chunks = Self::chunk_count_for_elems(num_elems);
        let dst_base = self.host_in[slot][rank].as_mut_void();

        if self.is_real_cuda {
            let rt = standalone_cudart().ok_or_else(|| Sm75Error::Cuda {
                code: -1,
                msg: "libcudart.so unavailable in HostPinnedAllReduceState::begin_d2h".to_string(),
            })?;
            let rk = &self.ranks[rank];
            cuda_check(
                (rt.event_record)(rk.ev_ready[slot], compute_stream.raw()),
                "cudaEventRecord(host_pinned_ready)",
            )?;
            cuda_check(
                (rt.stream_wait_event)(rk.stream_d2h, rk.ev_ready[slot], 0),
                "cudaStreamWaitEvent(host_pinned_d2h)",
            )?;
            for c in 0..num_chunks {
                let (c_start, c_end) =
                    compute_aligned_chunk_bounds(num_elems, num_chunks, c, 16);
                let c_bytes = (c_end - c_start) * 2;
                if c_bytes > 0 {
                    let src = (in_ptr as *const u8).add(c_start * 2) as *const c_void;
                    let dst = (dst_base as *mut u8).add(c_start * 2) as *mut c_void;
                    cuda_check(
                        (rt.memcpy_async)(
                            dst,
                            src,
                            c_bytes,
                            CUDA_MEMCPY_DEVICE_TO_HOST,
                            rk.stream_d2h,
                        ),
                        "cudaMemcpyAsync(host_pinned_d2h)",
                    )?;
                }
                cuda_check(
                    (rt.event_record)(rk.ev_d2h[slot][c], rk.stream_d2h),
                    "cudaEventRecord(host_pinned_d2h_chunk)",
                )?;
            }
        } else {
            std::ptr::copy_nonoverlapping(
                in_ptr as *const u8,
                dst_base as *mut u8,
                num_elems * 2,
            );
        }
        self.mark_worker_in_ev_consumed_if_spawned(CoarseCommChannel::ReduceScatter, rank, slot, epoch);
        Ok(epoch)
    }

    /// Stage 2: per-chunk D2H sync -> all-rank atomic gate -> parallel `1/tp` SIMD balanced FP32
    /// reduction `(a+b)+(c+d)` -> all-rank atomic gate -> immediate async H2D on `stream_h2d`;
    /// finishes with GPU-side `compute_stream.wait_event(ev_done)` (ZERO host stall on final H2D).
    ///
    /// # Safety
    /// `out_ptr` must be valid for `num_elems` FP16 elements (`num_elems * 2` bytes) on rank's GPU,
    /// and `epoch` must match the value returned by the corresponding [`Self::begin_d2h`] call.
    pub unsafe fn finish_reduce_and_h2d(
        &self,
        rank: usize,
        out_ptr: *mut c_void,
        num_elems: usize,
        epoch: u64,
        compute_stream: &CudaStream,
    ) -> Result<()> {
        let res =
            self.finish_reduce_and_h2d_inner(rank, out_ptr, num_elems, epoch, compute_stream);
        if res.is_err() {
            self.abort();
        }
        res
    }

    unsafe fn finish_reduce_and_h2d_inner(
        &self,
        rank: usize,
        out_ptr: *mut c_void,
        num_elems: usize,
        epoch: u64,
        compute_stream: &CudaStream,
    ) -> Result<()> {
        if rank >= self.world_size {
            return Err(Sm75Error::InvalidConfig(format!(
                "HostPinnedAllReduceState::finish_reduce_and_h2d rank={rank} >= world_size={}",
                self.world_size
            )));
        }
        if num_elems > self.cap_elems {
            return Err(Sm75Error::InvalidConfig(format!(
                "HostPinnedAllReduceState::finish_reduce_and_h2d num_elems={num_elems} > cap_elems={}",
                self.cap_elems
            )));
        }
        if num_elems == 0 {
            return Ok(());
        }

        let slot = (epoch as usize) & HOST_PINNED_AR_SLOT_MASK;
        let tp = self.world_size;
        let num_chunks = Self::chunk_count_for_elems(num_elems);
        let mut in_ptrs = [std::ptr::null::<u16>(); MAX_P2P_PEERS];
        for r in 0..tp {
            in_ptrs[r] = self.host_in[slot][r].as_const_u16();
        }
        let host_out_u16 = self.host_out[slot].as_mut_u16();
        let host_out_void = self.host_out[slot].as_const_void();
        let rt_opt = if self.is_real_cuda {
            Some(standalone_cudart().ok_or_else(|| Sm75Error::Cuda {
                code: -1,
                msg: "libcudart.so unavailable in HostPinnedAllReduceState::finish_reduce_and_h2d"
                    .to_string(),
            })?)
        } else {
            None
        };
        let rk = &self.ranks[rank];

        for c in 0..num_chunks {
            let (c_start, c_end) = compute_aligned_chunk_bounds(num_elems, num_chunks, c, 16);
            let c_len = c_end - c_start;

            if let Some(rt) = rt_opt {
                fast_event_sync(
                    rt,
                    rk.ev_d2h[slot][c],
                    "cudaEventSynchronize(host_pinned_d2h_chunk)",
                )?;
            }

            // Signal this rank's chunk `c` D2H is visible in `host_in[slot][rank]`.
            self.d2h_ready[slot][c][rank]
                .0
                .store(epoch, Ordering::Release);

            if let Some(ref partials) = self.socket_partials {
                // 2-stage NUMA-aware reduction:
                // Stage 1 (intra-socket): each socket reduces its own GPUs into socket-local DDR4
                // buffer `socket_partials[slot][my_sock]` with ZERO cross-UPI reads.
                let my_sock = self.rank_socket_idx[rank];
                let my_local = self.rank_local_idx[rank];
                let members = &self.socket_members[my_sock];
                for &peer in members {
                    wait_epoch_abortable(
                        &self.d2h_ready[slot][c][peer].0,
                        epoch,
                        &self.faulted,
                        "host_pinned_ar_intra_socket_d2h",
                    )?;
                }
                let mut local_ptrs = [std::ptr::null::<u16>(); MAX_P2P_PEERS];
                for (i, &r) in members.iter().enumerate() {
                    local_ptrs[i] = in_ptrs[r];
                }
                let (loc_s, loc_e) =
                    compute_aligned_chunk_bounds(c_len, members.len(), my_local, 16);
                let loc_len = loc_e - loc_s;
                if loc_len > 0 {
                    dispatch_reduce_f16_balanced(
                        &local_ptrs[..members.len()],
                        partials[slot][my_sock].as_mut_u16(),
                        c_start + loc_s,
                        loc_len,
                    );
                }
                self.socket_reduce_ready[slot][c][rank]
                    .0
                    .store(epoch, Ordering::Release);
                for peer in 0..tp {
                    wait_epoch_abortable(
                        &self.socket_reduce_ready[slot][c][peer].0,
                        epoch,
                        &self.faulted,
                        "host_pinned_ar_cross_socket_partial",
                    )?;
                }

                // Stage 2 (cross-UPI): reduce only `num_sockets` compact partial buffers
                // (cuts cross-UPI read traffic by 4x on dual-socket 8-GPU hosts).
                let mut sock_ptrs = [std::ptr::null::<u16>(); MAX_P2P_PEERS];
                for s in 0..self.num_sockets {
                    sock_ptrs[s] = partials[slot][s].as_const_u16();
                }
                let (rel_s, rel_e) = compute_aligned_chunk_bounds(c_len, tp, rank, 16);
                let slice_start = c_start + rel_s;
                let slice_len = rel_e - rel_s;
                if slice_len > 0 {
                    dispatch_reduce_f16_balanced(
                        &sock_ptrs[..self.num_sockets],
                        host_out_u16,
                        slice_start,
                        slice_len,
                    );
                }
            } else {
                for peer in 0..tp {
                    wait_epoch_abortable(
                        &self.d2h_ready[slot][c][peer].0,
                        epoch,
                        &self.faulted,
                        "host_pinned_ar_d2h_ready",
                    )?;
                }

                // Reduce this rank's disjoint 1/tp slice of chunk `c` with runtime SIMD dispatch.
                let (rel_s, rel_e) = compute_aligned_chunk_bounds(c_len, tp, rank, 16);
                let slice_start = c_start + rel_s;
                let slice_len = rel_e - rel_s;
                if slice_len > 0 {
                    dispatch_reduce_f16_balanced(
                        &in_ptrs[..tp],
                        host_out_u16,
                        slice_start,
                        slice_len,
                    );
                }
            }

            // Signal this rank's slice of `host_out[slot]` is reduced.
            self.reduce_ready[slot][c][rank]
                .0
                .store(epoch, Ordering::Release);
            for peer in 0..tp {
                wait_epoch_abortable(
                    &self.reduce_ready[slot][c][peer].0,
                    epoch,
                    &self.faulted,
                    "host_pinned_ar_reduce_ready",
                )?;
            }

            // Immediately enqueue async H2D of fully reduced chunk `c` onto `stream_h2d`.
            let c_bytes = c_len * 2;
            if c_bytes > 0 {
                let src = (host_out_void as *const u8).add(c_start * 2) as *const c_void;
                let dst = (out_ptr as *mut u8).add(c_start * 2) as *mut c_void;
                if let Some(rt) = rt_opt {
                    cuda_check(
                        (rt.memcpy_async)(
                            dst,
                            src,
                            c_bytes,
                            CUDA_MEMCPY_HOST_TO_DEVICE,
                            rk.stream_h2d,
                        ),
                        "cudaMemcpyAsync(host_pinned_h2d)",
                    )?;
                } else {
                    std::ptr::copy_nonoverlapping(src as *const u8, dst as *mut u8, c_bytes);
                }
            }
        }

        if let Some(rt) = rt_opt {
            cuda_check(
                (rt.event_record)(rk.ev_done[slot], rk.stream_h2d),
                "cudaEventRecord(host_pinned_done)",
            )?;
            cuda_check(
                (rt.stream_wait_event)(compute_stream.raw(), rk.ev_done[slot], 0),
                "cudaStreamWaitEvent(host_pinned_done)",
            )?;
        }
        self.rs_coarse_done[slot][rank]
            .0
            .store(epoch, Ordering::Release);
        Ok(())
    }

    /// Blocking-free-tail lossless FP16 AllReduce Sum (`begin_d2h` + `finish_reduce_and_h2d`).
    /// Automatically tiles if `num_elems > self.cap_elems`.
    ///
    /// # Safety
    /// `in_ptr` and `out_ptr` must be valid for `num_elems` FP16 elements on rank's GPU.
    pub unsafe fn allreduce_fp16(
        &self,
        rank: usize,
        in_ptr: *const c_void,
        out_ptr: *mut c_void,
        num_elems: usize,
        compute_stream: &CudaStream,
    ) -> Result<()> {
        if num_elems == 0 {
            return Ok(());
        }
        let mut off = 0usize;
        while off < num_elems {
            let c_elems = (num_elems - off).min(self.cap_elems);
            let in_tile = (in_ptr as *const u8).add(off * 2) as *const c_void;
            let out_tile = (out_ptr as *mut u8).add(off * 2) as *mut c_void;
            let ep = self.begin_d2h(rank, in_tile, c_elems, compute_stream)?;
            self.finish_reduce_and_h2d(rank, out_tile, c_elems, ep, compute_stream)?;
            off += c_elems;
        }
        Ok(())
    }

    /// Stage 2 (ReduceScatter variant for Sequence-Parallel HyperConnection): pairs with
    /// [`Self::begin_d2h`] (`num_elems == shard_elems * world_size`), reduces ONLY this rank's
    /// contiguous shard `[rank * shard_elems .. (rank + 1) * shard_elems)` with balanced FP32
    /// SIMD `(a+b)+(c+d)` and immediately H2Ds `1/tp` bytes (`4x` less H2D DMA, zero mid-loop
    /// second barrier!). Finishes with GPU-side `compute_stream.wait_event(ev_done)` plus a
    /// lightweight trailing `reduce_ready` fence ensuring peers finish reading `host_in[slot]`.
    ///
    /// # Safety
    /// `out_shard_ptr` must be valid for `shard_elems` FP16 elements on rank's GPU, and `epoch`
    /// must match the value returned by [`Self::begin_d2h`] for `shard_elems * world_size` elems.
    pub unsafe fn finish_reduce_scatter_h2d(
        &self,
        rank: usize,
        out_shard_ptr: *mut c_void,
        shard_elems: usize,
        epoch: u64,
        compute_stream: &CudaStream,
    ) -> Result<()> {
        let res = self.finish_reduce_scatter_h2d_inner(
            rank,
            out_shard_ptr,
            shard_elems,
            epoch,
            compute_stream,
        );
        if res.is_err() {
            self.abort();
        }
        res
    }

    unsafe fn finish_reduce_scatter_h2d_inner(
        &self,
        rank: usize,
        out_shard_ptr: *mut c_void,
        shard_elems: usize,
        epoch: u64,
        compute_stream: &CudaStream,
    ) -> Result<()> {
        let tp = self.world_size;
        if rank >= tp {
            return Err(Sm75Error::InvalidConfig(format!(
                "HostPinnedAllReduceState::finish_reduce_scatter_h2d rank={rank} >= world_size={tp}"
            )));
        }
        let total_elems = shard_elems.checked_mul(tp).ok_or_else(|| {
            Sm75Error::InvalidConfig("finish_reduce_scatter_h2d total_elems overflow".to_string())
        })?;
        if total_elems > self.cap_elems {
            return Err(Sm75Error::InvalidConfig(format!(
                "HostPinnedAllReduceState::finish_reduce_scatter_h2d total_elems={total_elems} > cap_elems={}",
                self.cap_elems
            )));
        }
        if total_elems == 0 {
            return Ok(());
        }

        let slot = (epoch as usize) & HOST_PINNED_AR_SLOT_MASK;
        let num_chunks = Self::chunk_count_for_elems(total_elems);
        let my_start = rank * shard_elems;
        let my_end = my_start + shard_elems;
        let mut in_ptrs = [std::ptr::null::<u16>(); MAX_P2P_PEERS];
        for r in 0..tp {
            in_ptrs[r] = self.host_in[slot][r].as_const_u16();
        }
        let host_out_u16 = self.host_out[slot].as_mut_u16();
        let host_out_void = self.host_out[slot].as_const_void();
        let rt_opt = if self.is_real_cuda {
            Some(standalone_cudart().ok_or_else(|| Sm75Error::Cuda {
                code: -1,
                msg: "libcudart.so unavailable in HostPinnedAllReduceState::finish_reduce_scatter_h2d"
                    .to_string(),
            })?)
        } else {
            None
        };
        let rk = &self.ranks[rank];

        for c in 0..num_chunks {
            let (c_start, c_end) = compute_aligned_chunk_bounds(total_elems, num_chunks, c, 16);

            if let Some(rt) = rt_opt {
                fast_event_sync(
                    rt,
                    rk.ev_d2h[slot][c],
                    "cudaEventSynchronize(host_pinned_rs_d2h_chunk)",
                )?;
            }

            self.d2h_ready[slot][c][rank]
                .0
                .store(epoch, Ordering::Release);
            for peer in 0..tp {
                wait_epoch_abortable(
                    &self.d2h_ready[slot][c][peer].0,
                    epoch,
                    &self.faulted,
                    "host_pinned_rs_d2h_ready",
                )?;
            }

            // Intersect chunk `[c_start, c_end)` with THIS rank's disjoint shard `[my_start, my_end)`:
            // zero second barrier needed before H2D because every rank writes a disjoint range!
            let ov_s = c_start.max(my_start);
            let ov_e = c_end.min(my_end);
            if ov_e > ov_s {
                let ov_len = ov_e - ov_s;
                dispatch_reduce_f16_balanced(&in_ptrs[..tp], host_out_u16, ov_s, ov_len);
                let src = (host_out_void as *const u8).add(ov_s * 2) as *const c_void;
                let dst =
                    (out_shard_ptr as *mut u8).add((ov_s - my_start) * 2) as *mut c_void;
                let ov_bytes = ov_len * 2;
                if let Some(rt) = rt_opt {
                    cuda_check(
                        (rt.memcpy_async)(
                            dst,
                            src,
                            ov_bytes,
                            CUDA_MEMCPY_HOST_TO_DEVICE,
                            rk.stream_h2d,
                        ),
                        "cudaMemcpyAsync(host_pinned_rs_h2d)",
                    )?;
                } else {
                    std::ptr::copy_nonoverlapping(src as *const u8, dst as *mut u8, ov_bytes);
                }
            }
        }

        if let Some(rt) = rt_opt {
            cuda_check(
                (rt.event_record)(rk.ev_done[slot], rk.stream_h2d),
                "cudaEventRecord(host_pinned_rs_done)",
            )?;
            cuda_check(
                (rt.stream_wait_event)(compute_stream.raw(), rk.ev_done[slot], 0),
                "cudaStreamWaitEvent(host_pinned_rs_done)",
            )?;
        }

        // Single trailing barrier (after H2D is already queued) guaranteeing all peers have finished
        // reading `host_in[slot][0..tp]` before any rank can reuse `slot` in `epoch + HOST_PINNED_AR_SLOTS`.
        self.rs_coarse_done[slot][rank]
            .0
            .store(epoch, Ordering::Release);
        let last_c = num_chunks - 1;
        self.reduce_ready[slot][last_c][rank]
            .0
            .store(epoch, Ordering::Release);
        for peer in 0..tp {
            wait_epoch_abortable(
                &self.reduce_ready[slot][last_c][peer].0,
                epoch,
                &self.faulted,
                "host_pinned_rs_trailing_reduce_ready",
            )?;
        }
        Ok(())
    }

    /// Lossless FP16 ReduceScatter Sum (`begin_d2h` + `finish_reduce_scatter_h2d`).
    ///
    /// # Safety
    /// `in_full_ptr` must be valid for `shard_elems * world_size` FP16 elems and `out_shard_ptr`
    /// for `shard_elems` FP16 elems on rank's GPU.
    pub unsafe fn reduce_scatter_fp16(
        &self,
        rank: usize,
        in_full_ptr: *const c_void,
        out_shard_ptr: *mut c_void,
        shard_elems: usize,
        compute_stream: &CudaStream,
    ) -> Result<()> {
        let total_elems = shard_elems * self.world_size;
        if total_elems == 0 {
            return Ok(());
        }
        let ep = self.begin_d2h(rank, in_full_ptr, total_elems, compute_stream)?;
        self.finish_reduce_scatter_h2d(rank, out_shard_ptr, shard_elems, ep, compute_stream)
    }

    #[inline]
    fn ag_chunk_count_for_shard(shard_elems: usize) -> usize {
        if shard_elems == 0 {
            0
        } else if shard_elems < 16_384 {
            1
        } else {
            HOST_PINNED_AG_CHUNKS
        }
    }

    /// Stage 1 of lossless FP16 AllGather (non-blocking, dedicated 4-slot channel with
    /// zero slot collision against in-flight RS/AR): enqueues 4-chunk async D2H of `shard_elems`
    /// (`1/tp`) from `in_shard_ptr` into `ag_host_buf[slot]` and returns monotonic `epoch`.
    ///
    /// # Safety
    /// `in_shard_ptr` must be valid for `shard_elems` FP16 elements on rank's GPU.
    pub unsafe fn begin_allgather_d2h(
        &self,
        rank: usize,
        in_shard_ptr: *const c_void,
        shard_elems: usize,
        compute_stream: &CudaStream,
    ) -> Result<u64> {
        let res = self.begin_allgather_d2h_inner(rank, in_shard_ptr, shard_elems, compute_stream);
        if res.is_err() {
            self.abort();
        }
        res
    }

    unsafe fn begin_allgather_d2h_inner(
        &self,
        rank: usize,
        in_shard_ptr: *const c_void,
        shard_elems: usize,
        compute_stream: &CudaStream,
    ) -> Result<u64> {
        let tp = self.world_size;
        if rank >= tp {
            return Err(Sm75Error::InvalidConfig(format!(
                "HostPinnedAllReduceState::begin_allgather_d2h rank={rank} >= world_size={tp}"
            )));
        }
        if shard_elems > self.ag_cap_shard_elems {
            return Err(Sm75Error::InvalidConfig(format!(
                "HostPinnedAllReduceState::begin_allgather_d2h shard_elems={shard_elems} > ag_cap_shard_elems={}",
                self.ag_cap_shard_elems
            )));
        }
        let epoch = self.ag_rank_epoch[rank].0.fetch_add(1, Ordering::Relaxed) + 1;
        if shard_elems == 0 {
            return Ok(epoch);
        }
        let slot = (epoch as usize) & HOST_PINNED_AR_SLOT_MASK;
        // Wait for any prior async coarse AG job on `slot` before syncing `ev_done[slot]`.
        self.wait_worker_slot_if_spawned(CoarseCommChannel::AllGather, rank, slot);
        let num_chunks = Self::ag_chunk_count_for_shard(shard_elems);
        let dst_base = (self.ag_host_buf[slot].as_mut_void() as *mut u8)
            .add(rank * self.ag_cap_shard_elems * 2) as *mut c_void;

        // When reusing `slot` (`epoch > HOST_PINNED_AR_SLOTS`), ensure EVERY peer finished its
        // `epoch - HOST_PINNED_AR_SLOTS` H2D reads from `ag_host_buf[slot]` before overwriting.
        if epoch > HOST_PINNED_AR_SLOTS as u64 {
            let prev_ep = epoch - HOST_PINNED_AR_SLOTS as u64;
            if self.is_real_cuda {
                let rt = standalone_cudart().ok_or_else(|| Sm75Error::Cuda {
                    code: -1,
                    msg: "libcudart.so unavailable in begin_allgather_d2h".to_string(),
                })?;
                fast_event_sync(
                    rt,
                    self.ag_ranks[rank].ev_done[slot],
                    "cudaEventSynchronize(host_pinned_ag_prev_slot_done)",
                )?;
            }
            self.ag_h2d_done[slot][rank]
                .0
                .store(prev_ep, Ordering::Release);
            for peer in 0..tp {
                wait_epoch_abortable(
                    &self.ag_h2d_done[slot][peer].0,
                    prev_ep,
                    &self.faulted,
                    "host_pinned_ag_prev_slot",
                )?;
            }
        }

        if self.is_real_cuda {
            let rt = standalone_cudart().ok_or_else(|| Sm75Error::Cuda {
                code: -1,
                msg: "libcudart.so unavailable in HostPinnedAllReduceState::begin_allgather_d2h"
                    .to_string(),
            })?;
            let rk = &self.ag_ranks[rank];
            cuda_check(
                (rt.event_record)(rk.ev_ready[slot], compute_stream.raw()),
                "cudaEventRecord(host_pinned_ag_ready)",
            )?;
            cuda_check(
                (rt.stream_wait_event)(rk.stream_d2h, rk.ev_ready[slot], 0),
                "cudaStreamWaitEvent(host_pinned_ag_d2h)",
            )?;
            for c in 0..num_chunks {
                let (c_start, c_end) =
                    compute_aligned_chunk_bounds(shard_elems, num_chunks, c, 16);
                let c_bytes = (c_end - c_start) * 2;
                if c_bytes > 0 {
                    let src = (in_shard_ptr as *const u8).add(c_start * 2) as *const c_void;
                    let dst = (dst_base as *mut u8).add(c_start * 2) as *mut c_void;
                    cuda_check(
                        (rt.memcpy_async)(
                            dst,
                            src,
                            c_bytes,
                            CUDA_MEMCPY_DEVICE_TO_HOST,
                            rk.stream_d2h,
                        ),
                        "cudaMemcpyAsync(host_pinned_ag_d2h)",
                    )?;
                }
                cuda_check(
                    (rt.event_record)(rk.ev_d2h[slot][c], rk.stream_d2h),
                    "cudaEventRecord(host_pinned_ag_d2h_chunk)",
                )?;
            }
        } else {
            std::ptr::copy_nonoverlapping(
                in_shard_ptr as *const u8,
                dst_base as *mut u8,
                shard_elems * 2,
            );
        }
        Ok(epoch)
    }

    /// Stage 2 of lossless FP16 AllGather: waits per chunk on `ag_d2h_ready`, immediately enqueues
    /// async H2D from all `p in 0..tp` slices of `ag_host_buf[slot]` into `out_full_ptr + p * shard_elems * 2`
    /// (zero CPU math, 0% SM occupancy!), and fences `compute_stream` on `ev_done[slot]`.
    ///
    /// # Safety
    /// `out_full_ptr` must be valid for `shard_elems * world_size` FP16 elements on rank's GPU.
    pub unsafe fn finish_allgather_h2d(
        &self,
        rank: usize,
        out_full_ptr: *mut c_void,
        shard_elems: usize,
        epoch: u64,
        compute_stream: &CudaStream,
    ) -> Result<()> {
        let res =
            self.finish_allgather_h2d_inner(rank, out_full_ptr, shard_elems, epoch, compute_stream);
        if res.is_err() {
            self.abort();
        }
        res
    }

    unsafe fn finish_allgather_h2d_inner(
        &self,
        rank: usize,
        out_full_ptr: *mut c_void,
        shard_elems: usize,
        epoch: u64,
        compute_stream: &CudaStream,
    ) -> Result<()> {
        let tp = self.world_size;
        if rank >= tp {
            return Err(Sm75Error::InvalidConfig(format!(
                "HostPinnedAllReduceState::finish_allgather_h2d rank={rank} >= world_size={tp}"
            )));
        }
        if shard_elems > self.ag_cap_shard_elems {
            return Err(Sm75Error::InvalidConfig(format!(
                "HostPinnedAllReduceState::finish_allgather_h2d shard_elems={shard_elems} > ag_cap_shard_elems={}",
                self.ag_cap_shard_elems
            )));
        }
        if shard_elems == 0 {
            return Ok(());
        }

        let slot = (epoch as usize) & HOST_PINNED_AR_SLOT_MASK;
        let num_chunks = Self::ag_chunk_count_for_shard(shard_elems);
        let shard_bytes = shard_elems * 2;
        let rt_opt = if self.is_real_cuda {
            Some(standalone_cudart().ok_or_else(|| Sm75Error::Cuda {
                code: -1,
                msg: "libcudart.so unavailable in HostPinnedAllReduceState::finish_allgather_h2d"
                    .to_string(),
            })?)
        } else {
            None
        };
        let rk = &self.ag_ranks[rank];

        for c in 0..num_chunks {
            let (c_start, c_end) = compute_aligned_chunk_bounds(shard_elems, num_chunks, c, 16);
            let c_bytes = (c_end - c_start) * 2;

            if let Some(rt) = rt_opt {
                fast_event_sync(
                    rt,
                    rk.ev_d2h[slot][c],
                    "cudaEventSynchronize(host_pinned_ag_d2h_chunk)",
                )?;
            }

            self.ag_d2h_ready[slot][c][rank]
                .0
                .store(epoch, Ordering::Release);
            for peer in 0..tp {
                wait_epoch_abortable(
                    &self.ag_d2h_ready[slot][c][peer].0,
                    epoch,
                    &self.faulted,
                    "host_pinned_ag_d2h_ready",
                )?;
            }

            if c_bytes > 0 {
                for p in 0..tp {
                    let src = (self.ag_host_buf[slot].as_const_void() as *const u8)
                        .add(p * self.ag_cap_shard_elems * 2 + c_start * 2)
                        as *const c_void;
                    let dst = (out_full_ptr as *mut u8)
                        .add(p * shard_bytes + c_start * 2) as *mut c_void;
                    if let Some(rt) = rt_opt {
                        cuda_check(
                            (rt.memcpy_async)(
                                dst,
                                src,
                                c_bytes,
                                CUDA_MEMCPY_HOST_TO_DEVICE,
                                rk.stream_h2d,
                            ),
                            "cudaMemcpyAsync(host_pinned_ag_h2d)",
                        )?;
                    } else {
                        std::ptr::copy_nonoverlapping(src as *const u8, dst as *mut u8, c_bytes);
                    }
                }
            }
        }

        if let Some(rt) = rt_opt {
            cuda_check(
                (rt.event_record)(rk.ev_done[slot], rk.stream_h2d),
                "cudaEventRecord(host_pinned_ag_done)",
            )?;
            cuda_check(
                (rt.stream_wait_event)(compute_stream.raw(), rk.ev_done[slot], 0),
                "cudaStreamWaitEvent(host_pinned_ag_done)",
            )?;
        }
        Ok(())
    }

    /// Blocking-free-tail lossless FP16 AllGather (`begin_allgather_d2h` + `finish_allgather_h2d`).
    ///
    /// # Safety
    /// `in_shard_ptr` must be valid for `shard_elems` FP16 elements and `out_full_ptr` for
    /// `shard_elems * world_size` FP16 elements on rank's GPU.
    pub unsafe fn allgather_fp16(
        &self,
        rank: usize,
        in_shard_ptr: *const c_void,
        out_full_ptr: *mut c_void,
        shard_elems: usize,
        compute_stream: &CudaStream,
    ) -> Result<()> {
        if shard_elems == 0 {
            return Ok(());
        }
        let ep = self.begin_allgather_d2h(rank, in_shard_ptr, shard_elems, compute_stream)?;
        self.finish_allgather_h2d(rank, out_full_ptr, shard_elems, ep, compute_stream)
    }

    /* ===================================================================== */
    /* Contract C-104: Lossless Coarse-Shard `tp`-Chunk RS + 1-Copy AG       */
    /* 1 event sync + 1 cross-rank barrier + AVX-512F/AVX2+F16C FP32 reduce  */
    /* + 1 contiguous H2D copy (zero lossy compression, 4-slot ring).        */
    /* ===================================================================== */

    /// Stage 1 of lossless coarse-shard FP16 ReduceScatter: splits `[0 .. tp * shard_elems)`
    /// into `tp` shard-aligned chunks `[p * shard_elems .. (p + 1) * shard_elems)` copied in
    /// rotated order `p = (rank + k) % tp` onto `stream_d2h`, recording **1** event `ev_d2h[slot][0]`.
    ///
    /// Pairs with [`Self::finish_reduce_scatter_coarse_h2d`]. Up to `HOST_PINNED_AR_SLOTS` (`4`)
    /// epochs may be in flight simultaneously on this channel.
    ///
    /// # Safety
    /// `in_full_ptr` must be valid for `shard_elems * world_size` FP16 elements on rank's GPU.
    pub unsafe fn begin_reduce_scatter_coarse_d2h(
        &self,
        rank: usize,
        in_full_ptr: *const c_void,
        shard_elems: usize,
        compute_stream: &CudaStream,
    ) -> Result<u64> {
        let res = self.begin_reduce_scatter_coarse_d2h_inner(
            rank,
            in_full_ptr,
            shard_elems,
            compute_stream,
        );
        if res.is_err() {
            self.abort();
        }
        res
    }

    unsafe fn begin_reduce_scatter_coarse_d2h_inner(
        &self,
        rank: usize,
        in_full_ptr: *const c_void,
        shard_elems: usize,
        compute_stream: &CudaStream,
    ) -> Result<u64> {
        let total_elems = self.validate_coarse_rs_args(rank, shard_elems)?;
        let tp = self.world_size;
        let epoch = self.rank_epoch[rank].0.fetch_add(1, Ordering::Relaxed) + 1;
        let slot = (epoch as usize) & HOST_PINNED_AR_SLOT_MASK;
        // Wait for any prior async coarse RS job on `slot` before syncing `ev_done[slot]` or bumping `rs_coarse_done`.
        self.wait_worker_slot_if_spawned(CoarseCommChannel::ReduceScatter, rank, slot);
        if total_elems == 0 {
            self.rs_coarse_done[slot][rank]
                .0
                .store(epoch, Ordering::Release);
            self.slot_h2d_done[slot][rank]
                .0
                .store(epoch, Ordering::Release);
            self.mark_worker_in_ev_consumed_if_spawned(
                CoarseCommChannel::ReduceScatter,
                rank,
                slot,
                epoch,
            );
            return Ok(epoch);
        }

        // Wait for slot reuse safety (`epoch - HOST_PINNED_AR_SLOTS`) only when wrapping the 4-slot ring.
        if epoch > HOST_PINNED_AR_SLOTS as u64 {
            let prev_ep = epoch - HOST_PINNED_AR_SLOTS as u64;
            if self.is_real_cuda {
                let rt = standalone_cudart().ok_or_else(|| Sm75Error::Cuda {
                    code: -1,
                    msg: "libcudart.so unavailable in begin_reduce_scatter_coarse_d2h".to_string(),
                })?;
                fast_event_sync(
                    rt,
                    self.ranks[rank].ev_done[slot],
                    "cudaEventSynchronize(host_pinned_rs_coarse_prev_slot_done)",
                )?;
            }
            self.slot_h2d_done[slot][rank]
                .0
                .store(prev_ep, Ordering::Release);
            for peer in 0..tp {
                wait_epoch_abortable(
                    &self.rs_coarse_done[slot][peer].0,
                    prev_ep,
                    &self.faulted,
                    "host_pinned_rs_coarse_prev_slot",
                )?;
                wait_epoch_abortable(
                    &self.slot_h2d_done[slot][peer].0,
                    prev_ep,
                    &self.faulted,
                    "host_pinned_rs_coarse_prev_slot_h2d",
                )?;
            }
        }

        let dst_base = self.host_in[slot][rank].as_mut_void();
        let shard_bytes = shard_elems * 2;
        if self.is_real_cuda {
            let rt = standalone_cudart().ok_or_else(|| Sm75Error::Cuda {
                code: -1,
                msg: "libcudart.so unavailable in begin_reduce_scatter_coarse_d2h".to_string(),
            })?;
            let rk = &self.ranks[rank];
            cuda_check(
                (rt.event_record)(rk.ev_ready[slot], compute_stream.raw()),
                "cudaEventRecord(host_pinned_rs_coarse_ready)",
            )?;
            cuda_check(
                (rt.stream_wait_event)(rk.stream_d2h, rk.ev_ready[slot], 0),
                "cudaStreamWaitEvent(host_pinned_rs_coarse_d2h)",
            )?;
            for k in 0..tp {
                let target_shard = (rank + k) % tp;
                let byte_off = target_shard * shard_bytes;
                let src = (in_full_ptr as *const u8).add(byte_off) as *const c_void;
                let dst = (dst_base as *mut u8).add(byte_off) as *mut c_void;
                cuda_check(
                    (rt.memcpy_async)(
                        dst,
                        src,
                        shard_bytes,
                        CUDA_MEMCPY_DEVICE_TO_HOST,
                        rk.stream_d2h,
                    ),
                    "cudaMemcpyAsync(host_pinned_rs_coarse_d2h)",
                )?;
            }
            cuda_check(
                (rt.event_record)(rk.ev_d2h[slot][0], rk.stream_d2h),
                "cudaEventRecord(host_pinned_rs_coarse_d2h_done)",
            )?;
        } else {
            for k in 0..tp {
                let target_shard = (rank + k) % tp;
                let byte_off = target_shard * shard_bytes;
                let src = (in_full_ptr as *const u8).add(byte_off);
                let dst = (dst_base as *mut u8).add(byte_off);
                std::ptr::copy_nonoverlapping(src, dst, shard_bytes);
            }
        }
        self.mark_worker_in_ev_consumed_if_spawned(
            CoarseCommChannel::ReduceScatter,
            rank,
            slot,
            epoch,
        );
        Ok(epoch)
    }

    unsafe fn finish_reduce_scatter_coarse_h2d_impl(
        &self,
        rank: usize,
        out_shard_ptr: *mut c_void,
        shard_elems: usize,
        epoch: u64,
        wait_stream: Option<&CudaStream>,
    ) -> Result<()> {
        let total_elems = self.validate_coarse_rs_args(rank, shard_elems)?;
        if total_elems == 0 {
            return Ok(());
        }
        let tp = self.world_size;
        let slot = (epoch as usize) & HOST_PINNED_AR_SLOT_MASK;
        let my_start = rank * shard_elems;
        let shard_bytes = shard_elems * 2;
        let rk = &self.ranks[rank];
        let rt_opt = if self.is_real_cuda {
            Some(standalone_cudart().ok_or_else(|| Sm75Error::Cuda {
                code: -1,
                msg: "libcudart.so unavailable in finish_reduce_scatter_coarse_h2d".to_string(),
            })?)
        } else {
            None
        };

        // Exactly 1 CUDA event sync + 1 cross-rank barrier per ReduceScatter.
        if let Some(rt) = rt_opt {
            fast_event_sync(
                rt,
                rk.ev_d2h[slot][0],
                "cudaEventSynchronize(host_pinned_rs_coarse_d2h)",
            )?;
        }
        self.d2h_ready[slot][0][rank]
            .0
            .store(epoch, Ordering::Release);
        for peer in 0..tp {
            wait_epoch_abortable(
                &self.d2h_ready[slot][0][peer].0,
                epoch,
                &self.faulted,
                "host_pinned_rs_coarse_d2h_ready",
            )?;
        }

        // Lossless AVX-512F / AVX2+F16C balanced FP32 sum over this rank's contiguous shard.
        let mut in_ptrs = [std::ptr::null::<u16>(); MAX_P2P_PEERS];
        for r in 0..tp {
            in_ptrs[r] = self.host_in[slot][r].as_const_u16();
        }
        let host_out_u16 = self.host_out[slot].as_mut_u16();
        dispatch_reduce_f16_balanced(&in_ptrs[..tp], host_out_u16, my_start, shard_elems);

        // Signal peers we finished reading `host_in[slot][0..tp]` (zero spin wait here!).
        self.rs_coarse_done[slot][rank]
            .0
            .store(epoch, Ordering::Release);

        // Exactly 1 single contiguous H2D copy of this rank's reduced shard.
        let src = (self.host_out[slot].as_const_void() as *const u8).add(my_start * 2)
            as *const c_void;
        if let Some(rt) = rt_opt {
            cuda_check(
                (rt.memcpy_async)(
                    out_shard_ptr,
                    src,
                    shard_bytes,
                    CUDA_MEMCPY_HOST_TO_DEVICE,
                    rk.stream_h2d,
                ),
                "cudaMemcpyAsync(host_pinned_rs_coarse_h2d)",
            )?;
            cuda_check(
                (rt.event_record)(rk.ev_done[slot], rk.stream_h2d),
                "cudaEventRecord(host_pinned_rs_coarse_done)",
            )?;
            if let Some(cs) = wait_stream {
                cuda_check(
                    (rt.stream_wait_event)(cs.raw(), rk.ev_done[slot], 0),
                    "cudaStreamWaitEvent(host_pinned_rs_coarse_done)",
                )?;
            }
        } else {
            std::ptr::copy_nonoverlapping(src as *const u8, out_shard_ptr as *mut u8, shard_bytes);
        }
        Ok(())
    }

    /// Stage 2 of lossless coarse-shard FP16 ReduceScatter: performs **1** `cudaEventSynchronize`,
    /// **1** cross-rank barrier, balanced FP32 SIMD reduction over `[rank * shard .. (rank+1) * shard)`,
    /// and **1** single contiguous H2D copy, fencing `compute_stream` via `ev_done[slot]`.
    ///
    /// # Safety
    /// `out_shard_ptr` must be valid for `shard_elems` FP16 elements on rank's GPU, and `epoch`
    /// must match the value returned by [`Self::begin_reduce_scatter_coarse_d2h`].
    pub unsafe fn finish_reduce_scatter_coarse_h2d(
        &self,
        rank: usize,
        out_shard_ptr: *mut c_void,
        shard_elems: usize,
        epoch: u64,
        compute_stream: &CudaStream,
    ) -> Result<()> {
        let res = self.finish_reduce_scatter_coarse_h2d_impl(
            rank,
            out_shard_ptr,
            shard_elems,
            epoch,
            Some(compute_stream),
        );
        if res.is_err() {
            self.abort();
        }
        res
    }

    /// Convenience synchronous wrapper for lossless coarse-shard FP16 ReduceScatter.
    ///
    /// # Safety
    /// `in_full_ptr` must be valid for `shard_elems * world_size` FP16 elems and `out_shard_ptr`
    /// for `shard_elems` FP16 elems on rank's GPU.
    pub unsafe fn reduce_scatter_coarse_fp16(
        &self,
        rank: usize,
        in_full_ptr: *const c_void,
        out_shard_ptr: *mut c_void,
        shard_elems: usize,
        compute_stream: &CudaStream,
    ) -> Result<()> {
        if shard_elems == 0 {
            return Ok(());
        }
        let ep = self.begin_reduce_scatter_coarse_d2h(
            rank,
            in_full_ptr,
            shard_elems,
            compute_stream,
        )?;
        self.finish_reduce_scatter_coarse_h2d(
            rank,
            out_shard_ptr,
            shard_elems,
            ep,
            compute_stream,
        )
    }

    /// Stage 1 of lossless contiguous 1-copy FP16 AllGather: rank `p` D2Hs directly into
    /// `&ag_host_buf[slot][p * shard_elems]` (contiguous `[tp, shard_elems]` layout) and records
    /// **1** event `ev_d2h[slot][0]`.
    ///
    /// Pairs with [`Self::finish_allgather_coarse_h2d`]. Up to `HOST_PINNED_AR_SLOTS` (`4`) epochs
    /// may be in flight simultaneously on this channel.
    ///
    /// # Safety
    /// `in_shard_ptr` must be valid for `shard_elems` FP16 elements on rank's GPU.
    pub unsafe fn begin_allgather_coarse_d2h(
        &self,
        rank: usize,
        in_shard_ptr: *const c_void,
        shard_elems: usize,
        compute_stream: &CudaStream,
    ) -> Result<u64> {
        let res =
            self.begin_allgather_coarse_d2h_inner(rank, in_shard_ptr, shard_elems, compute_stream);
        if res.is_err() {
            self.abort();
        }
        res
    }

    unsafe fn begin_allgather_coarse_d2h_inner(
        &self,
        rank: usize,
        in_shard_ptr: *const c_void,
        shard_elems: usize,
        compute_stream: &CudaStream,
    ) -> Result<u64> {
        let total_elems = self.validate_coarse_ag_args(rank, shard_elems)?;
        let tp = self.world_size;
        let epoch = self.ag_rank_epoch[rank].0.fetch_add(1, Ordering::Relaxed) + 1;
        if total_elems == 0 {
            return Ok(epoch);
        }
        let slot = (epoch as usize) & HOST_PINNED_AR_SLOT_MASK;
        // Wait for any prior async coarse AG job on `slot` before syncing `ev_done[slot]`.
        self.wait_worker_slot_if_spawned(CoarseCommChannel::AllGather, rank, slot);
        let shard_bytes = shard_elems * 2;

        if epoch > HOST_PINNED_AR_SLOTS as u64 {
            let prev_ep = epoch - HOST_PINNED_AR_SLOTS as u64;
            if self.is_real_cuda {
                let rt = standalone_cudart().ok_or_else(|| Sm75Error::Cuda {
                    code: -1,
                    msg: "libcudart.so unavailable in begin_allgather_coarse_d2h".to_string(),
                })?;
                fast_event_sync(
                    rt,
                    self.ag_ranks[rank].ev_done[slot],
                    "cudaEventSynchronize(host_pinned_ag_coarse_prev_slot_done)",
                )?;
            }
            self.ag_h2d_done[slot][rank]
                .0
                .store(prev_ep, Ordering::Release);
            for peer in 0..tp {
                wait_epoch_abortable(
                    &self.ag_h2d_done[slot][peer].0,
                    prev_ep,
                    &self.faulted,
                    "host_pinned_ag_coarse_prev_slot",
                )?;
            }
        }

        let dst = (self.ag_host_buf[slot].as_mut_void() as *mut u8).add(rank * shard_bytes)
            as *mut c_void;
        if self.is_real_cuda {
            let rt = standalone_cudart().ok_or_else(|| Sm75Error::Cuda {
                code: -1,
                msg: "libcudart.so unavailable in begin_allgather_coarse_d2h".to_string(),
            })?;
            let rk = &self.ag_ranks[rank];
            cuda_check(
                (rt.event_record)(rk.ev_ready[slot], compute_stream.raw()),
                "cudaEventRecord(host_pinned_ag_coarse_ready)",
            )?;
            cuda_check(
                (rt.stream_wait_event)(rk.stream_d2h, rk.ev_ready[slot], 0),
                "cudaStreamWaitEvent(host_pinned_ag_coarse_d2h)",
            )?;
            cuda_check(
                (rt.memcpy_async)(
                    dst,
                    in_shard_ptr,
                    shard_bytes,
                    CUDA_MEMCPY_DEVICE_TO_HOST,
                    rk.stream_d2h,
                ),
                "cudaMemcpyAsync(host_pinned_ag_coarse_d2h)",
            )?;
            cuda_check(
                (rt.event_record)(rk.ev_d2h[slot][0], rk.stream_d2h),
                "cudaEventRecord(host_pinned_ag_coarse_d2h_done)",
            )?;
        } else {
            std::ptr::copy_nonoverlapping(in_shard_ptr as *const u8, dst as *mut u8, shard_bytes);
        }
        Ok(epoch)
    }

    unsafe fn finish_allgather_coarse_h2d_impl(
        &self,
        rank: usize,
        out_full_ptr: *mut c_void,
        shard_elems: usize,
        epoch: u64,
        wait_stream: Option<&CudaStream>,
    ) -> Result<()> {
        let total_elems = self.validate_coarse_ag_args(rank, shard_elems)?;
        if total_elems == 0 {
            return Ok(());
        }
        let tp = self.world_size;
        let slot = (epoch as usize) & HOST_PINNED_AR_SLOT_MASK;
        let total_bytes = total_elems * 2;
        let rk = &self.ag_ranks[rank];
        let rt_opt = if self.is_real_cuda {
            Some(standalone_cudart().ok_or_else(|| Sm75Error::Cuda {
                code: -1,
                msg: "libcudart.so unavailable in finish_allgather_coarse_h2d".to_string(),
            })?)
        } else {
            None
        };

        // Exactly 1 CUDA event sync + 1 cross-rank barrier + 1 single contiguous H2D copy.
        if let Some(rt) = rt_opt {
            fast_event_sync(
                rt,
                rk.ev_d2h[slot][0],
                "cudaEventSynchronize(host_pinned_ag_coarse_d2h)",
            )?;
        }
        self.ag_d2h_ready[slot][0][rank]
            .0
            .store(epoch, Ordering::Release);
        for peer in 0..tp {
            wait_epoch_abortable(
                &self.ag_d2h_ready[slot][0][peer].0,
                epoch,
                &self.faulted,
                "host_pinned_ag_coarse_d2h_ready",
            )?;
        }

        let src = self.ag_host_buf[slot].as_const_void();
        if let Some(rt) = rt_opt {
            cuda_check(
                (rt.memcpy_async)(
                    out_full_ptr,
                    src,
                    total_bytes,
                    CUDA_MEMCPY_HOST_TO_DEVICE,
                    rk.stream_h2d,
                ),
                "cudaMemcpyAsync(host_pinned_ag_coarse_h2d)",
            )?;
            cuda_check(
                (rt.event_record)(rk.ev_done[slot], rk.stream_h2d),
                "cudaEventRecord(host_pinned_ag_coarse_done)",
            )?;
            if let Some(cs) = wait_stream {
                cuda_check(
                    (rt.stream_wait_event)(cs.raw(), rk.ev_done[slot], 0),
                    "cudaStreamWaitEvent(host_pinned_ag_coarse_done)",
                )?;
            }
        } else {
            std::ptr::copy_nonoverlapping(src as *const u8, out_full_ptr as *mut u8, total_bytes);
        }
        Ok(())
    }

    /// Stage 2 of lossless contiguous 1-copy FP16 AllGather: performs **1** `cudaEventSynchronize`,
    /// **1** cross-rank barrier, and **1** single contiguous `total_elems * 2` B `cudaMemcpyAsync`
    /// H2D, fencing `compute_stream` via `ev_done[slot]`.
    ///
    /// # Safety
    /// `out_full_ptr` must be valid for `shard_elems * world_size` FP16 elements on rank's GPU.
    pub unsafe fn finish_allgather_coarse_h2d(
        &self,
        rank: usize,
        out_full_ptr: *mut c_void,
        shard_elems: usize,
        epoch: u64,
        compute_stream: &CudaStream,
    ) -> Result<()> {
        let res = self.finish_allgather_coarse_h2d_impl(
            rank,
            out_full_ptr,
            shard_elems,
            epoch,
            Some(compute_stream),
        );
        if res.is_err() {
            self.abort();
        }
        res
    }

    /// Convenience synchronous wrapper for lossless contiguous 1-copy FP16 AllGather.
    ///
    /// # Safety
    /// `in_shard_ptr` must be valid for `shard_elems` FP16 elements and `out_full_ptr` for
    /// `shard_elems * world_size` FP16 elements on rank's GPU.
    pub unsafe fn allgather_coarse_fp16(
        &self,
        rank: usize,
        in_shard_ptr: *const c_void,
        out_full_ptr: *mut c_void,
        shard_elems: usize,
        compute_stream: &CudaStream,
    ) -> Result<()> {
        if shard_elems == 0 {
            return Ok(());
        }
        let ep = self.begin_allgather_coarse_d2h(rank, in_shard_ptr, shard_elems, compute_stream)?;
        self.finish_allgather_coarse_h2d(rank, out_full_ptr, shard_elems, ep, compute_stream)
    }

    /// Submit a non-blocking coarse-shard FP16 ReduceScatter to this rank's dedicated
    /// `CoarseSp4CommWorker` helper thread (or run synchronously when `SM75_HOST_COMM_ASYNC=0`).
    ///
    /// The GPU worker thread returns immediately after enqueueing D2H so it can continue launching
    /// compute (`HC/4` or next microbatch), synchronizing via [`Self::wait_coarse_ticket`] only
    /// when `out_shard_ptr` is actually consumed.
    ///
    /// # Safety
    /// `in_full_ptr` (`shard_elems * world_size` FP16) and `out_shard_ptr` (`shard_elems` FP16)
    /// must remain valid on rank's GPU until [`Self::wait_coarse_ticket`] and the consuming stream
    /// finish.
    pub unsafe fn submit_reduce_scatter_coarse(
        self: &Arc<Self>,
        rank: usize,
        in_full_ptr: *const c_void,
        out_shard_ptr: *mut c_void,
        shard_elems: usize,
        compute_stream: &CudaStream,
    ) -> Result<CoarseSp4CommTicket> {
        if is_thread_local_capture_active() {
            return Err(Sm75Error::Cuda {
                code: -1,
                msg: "HostPinnedAllReduceState::submit_reduce_scatter_coarse cannot run inside CUDA Graph capture".to_string(),
            });
        }
        let total_elems = self.validate_coarse_rs_args(rank, shard_elems)?;
        if total_elems == 0 {
            return Ok(CoarseSp4CommTicket {
                channel: CoarseCommChannel::ReduceScatter,
                rank,
                epoch: 0,
                slot: 0,
                async_state: None,
            });
        }
        if !self.coarse_async_enabled() {
            let ep = self.begin_reduce_scatter_coarse_d2h(
                rank,
                in_full_ptr,
                shard_elems,
                compute_stream,
            )?;
            self.finish_reduce_scatter_coarse_h2d(
                rank,
                out_shard_ptr,
                shard_elems,
                ep,
                compute_stream,
            )?;
            return Ok(CoarseSp4CommTicket {
                channel: CoarseCommChannel::ReduceScatter,
                rank,
                epoch: ep,
                slot: (ep as usize) & HOST_PINNED_AR_SLOT_MASK,
                async_state: None,
            });
        }

        let shared = self.get_or_spawn_coarse_worker(CoarseCommChannel::ReduceScatter, rank)?;
        // `begin_reduce_scatter_coarse_d2h` waits on `slot_submitted_epoch[slot]` before touching `ev_done[slot]`.
        let epoch = self.begin_reduce_scatter_coarse_d2h(
            rank,
            in_full_ptr,
            shard_elems,
            compute_stream,
        )?;
        let slot = (epoch as usize) & HOST_PINNED_AR_SLOT_MASK;
        shared.mark_in_ev_consumed(slot, epoch);
        let ticket = Arc::new(CoarseTicketState::new());
        {
            let mut guard = shared.mu.lock().unwrap_or_else(|e| e.into_inner());
            guard.jobs.push_back(CoarseJob {
                channel: CoarseCommChannel::ReduceScatter,
                rank,
                in_ptr: 0,
                out_ptr: out_shard_ptr as usize,
                shard_elems,
                epoch,
                ticket: Arc::clone(&ticket),
                owner: Arc::downgrade(self),
            });
            shared.slot_submitted_epoch[slot].store(epoch, Ordering::Release);
            shared.has_work.store(true, Ordering::Release);
            shared.cv.notify_all();
        }
        Ok(CoarseSp4CommTicket {
            channel: CoarseCommChannel::ReduceScatter,
            rank,
            epoch,
            slot,
            async_state: Some((shared, ticket)),
        })
    }

    fn mark_worker_in_ev_consumed_if_spawned(
        &self,
        channel: CoarseCommChannel,
        rank: usize,
        slot: usize,
        epoch: u64,
    ) {
        let worker_slot = match channel {
            CoarseCommChannel::ReduceScatter | CoarseCommChannel::FullAllReduce => {
                &self.rs_workers[rank]
            }
            CoarseCommChannel::AllGather => &self.ag_workers[rank],
        };
        let shared = {
            let guard = worker_slot.lock();
            guard.as_ref().map(|w| Arc::clone(&w.shared))
        };
        if let Some(shared) = shared {
            shared.mark_in_ev_consumed(slot, epoch);
        }
    }

    unsafe fn exec_full_ar_job_on_worker(
        &self,
        rank: usize,
        in_ptr: *const c_void,
        out_ptr: *mut c_void,
        num_elems: usize,
        epoch: u64,
        shared: &CoarseWorkerShared,
    ) -> Result<()> {
        let tp = self.world_size;
        let slot = (epoch as usize) & HOST_PINNED_AR_SLOT_MASK;
        let rk = &self.ranks[rank];
        let rt_opt = if self.is_real_cuda {
            Some(standalone_cudart().ok_or_else(|| Sm75Error::Cuda {
                code: -1,
                msg: "libcudart.so unavailable in HostPinnedAllReduceState::exec_full_ar_job_on_worker".to_string(),
            })?)
        } else {
            None
        };

        // 1. Ring wraparound safety on background thread (ZERO spin barriers on main CUDA thread!).
        if epoch > HOST_PINNED_AR_SLOTS as u64 {
            let prev_ep = epoch - HOST_PINNED_AR_SLOTS as u64;
            if let Some(rt) = rt_opt {
                fast_event_sync(
                    rt,
                    rk.ev_done[slot],
                    "cudaEventSynchronize(host_pinned_async_ar_prev_slot_done)",
                )?;
            }
            self.slot_h2d_done[slot][rank]
                .0
                .store(prev_ep, Ordering::Release);
            for peer in 0..tp {
                wait_epoch_abortable(
                    &self.rs_coarse_done[slot][peer].0,
                    prev_ep,
                    &self.faulted,
                    "host_pinned_async_ar_prev_slot",
                )?;
                wait_epoch_abortable(
                    &self.slot_h2d_done[slot][peer].0,
                    prev_ep,
                    &self.faulted,
                    "host_pinned_async_ar_prev_slot_h2d",
                )?;
            }
        }

        // 2. Enqueue adaptive L3-resident D2H chunks onto high-priority `stream_d2h`.
        let num_chunks = compute_adaptive_l3_chunks(
            num_elems,
            HOST_PINNED_ASYNC_AR_DEFAULT_CHUNK_BYTES,
            HOST_PINNED_AR_CHUNKS,
        );
        let dst_base = self.host_in[slot][rank].as_mut_void();
        if let Some(rt) = rt_opt {
            cuda_check(
                (rt.stream_wait_event)(rk.stream_d2h, rk.ev_ready[slot], 0),
                "cudaStreamWaitEvent(host_pinned_async_ar_d2h)",
            )?;
            shared.mark_in_ev_consumed(slot, epoch);
            for c in 0..num_chunks {
                let (c_start, c_end) =
                    compute_aligned_chunk_bounds(num_elems, num_chunks, c, 16);
                let c_bytes = (c_end - c_start) * 2;
                if c_bytes > 0 {
                    let src = (in_ptr as *const u8).add(c_start * 2) as *const c_void;
                    let dst = (dst_base as *mut u8).add(c_start * 2) as *mut c_void;
                    cuda_check(
                        (rt.memcpy_async)(
                            dst,
                            src,
                            c_bytes,
                            CUDA_MEMCPY_DEVICE_TO_HOST,
                            rk.stream_d2h,
                        ),
                        "cudaMemcpyAsync(host_pinned_async_ar_d2h)",
                    )?;
                }
                cuda_check(
                    (rt.event_record)(rk.ev_d2h[slot][c], rk.stream_d2h),
                    "cudaEventRecord(host_pinned_async_ar_d2h_chunk)",
                )?;
            }
        } else {
            shared.mark_in_ev_consumed(slot, epoch);
            std::ptr::copy_nonoverlapping(in_ptr as *const u8, dst_base as *mut u8, num_elems * 2);
        }

        // 3. Per-chunk L3-resident D2H sync -> balanced FP32 SIMD reduce -> high-priority H2D.
        let mut in_ptrs = [std::ptr::null::<u16>(); MAX_P2P_PEERS];
        for r in 0..tp {
            in_ptrs[r] = self.host_in[slot][r].as_const_u16();
        }
        let host_out_u16 = self.host_out[slot].as_mut_u16();
        let host_out_void = self.host_out[slot].as_const_void();

        for c in 0..num_chunks {
            let (c_start, c_end) = compute_aligned_chunk_bounds(num_elems, num_chunks, c, 16);
            let c_len = c_end - c_start;

            if let Some(rt) = rt_opt {
                fast_event_sync(
                    rt,
                    rk.ev_d2h[slot][c],
                    "cudaEventSynchronize(host_pinned_async_ar_d2h_chunk)",
                )?;
            }
            self.d2h_ready[slot][c][rank]
                .0
                .store(epoch, Ordering::Release);

            if let Some(ref partials) = self.socket_partials {
                let my_sock = self.rank_socket_idx[rank];
                let my_local = self.rank_local_idx[rank];
                let members = &self.socket_members[my_sock];
                for &peer in members {
                    wait_epoch_abortable(
                        &self.d2h_ready[slot][c][peer].0,
                        epoch,
                        &self.faulted,
                        "host_pinned_async_ar_intra_socket_d2h",
                    )?;
                }
                let mut local_ptrs = [std::ptr::null::<u16>(); MAX_P2P_PEERS];
                for (i, &r) in members.iter().enumerate() {
                    local_ptrs[i] = in_ptrs[r];
                }
                let (loc_s, loc_e) =
                    compute_aligned_chunk_bounds(c_len, members.len(), my_local, 16);
                let loc_len = loc_e - loc_s;
                if loc_len > 0 {
                    dispatch_reduce_f16_balanced(
                        &local_ptrs[..members.len()],
                        partials[slot][my_sock].as_mut_u16(),
                        c_start + loc_s,
                        loc_len,
                    );
                }
                self.socket_reduce_ready[slot][c][rank]
                    .0
                    .store(epoch, Ordering::Release);
                for peer in 0..tp {
                    wait_epoch_abortable(
                        &self.socket_reduce_ready[slot][c][peer].0,
                        epoch,
                        &self.faulted,
                        "host_pinned_async_ar_cross_socket_partial",
                    )?;
                }
                let mut sock_ptrs = [std::ptr::null::<u16>(); MAX_P2P_PEERS];
                for s in 0..self.num_sockets {
                    sock_ptrs[s] = partials[slot][s].as_const_u16();
                }
                let (rel_s, rel_e) = compute_aligned_chunk_bounds(c_len, tp, rank, 16);
                let slice_len = rel_e - rel_s;
                if slice_len > 0 {
                    dispatch_reduce_f16_balanced(
                        &sock_ptrs[..self.num_sockets],
                        host_out_u16,
                        c_start + rel_s,
                        slice_len,
                    );
                }
            } else {
                for peer in 0..tp {
                    wait_epoch_abortable(
                        &self.d2h_ready[slot][c][peer].0,
                        epoch,
                        &self.faulted,
                        "host_pinned_async_ar_d2h_ready",
                    )?;
                }
                let (rel_s, rel_e) = compute_aligned_chunk_bounds(c_len, tp, rank, 16);
                let slice_len = rel_e - rel_s;
                if slice_len > 0 {
                    dispatch_reduce_f16_balanced(
                        &in_ptrs[..tp],
                        host_out_u16,
                        c_start + rel_s,
                        slice_len,
                    );
                }
            }

            self.reduce_ready[slot][c][rank]
                .0
                .store(epoch, Ordering::Release);
            for peer in 0..tp {
                wait_epoch_abortable(
                    &self.reduce_ready[slot][c][peer].0,
                    epoch,
                    &self.faulted,
                    "host_pinned_async_ar_reduce_ready",
                )?;
            }

            let c_bytes = c_len * 2;
            if c_bytes > 0 {
                let src = (host_out_void as *const u8).add(c_start * 2) as *const c_void;
                let dst = (out_ptr as *mut u8).add(c_start * 2) as *mut c_void;
                if let Some(rt) = rt_opt {
                    cuda_check(
                        (rt.memcpy_async)(
                            dst,
                            src,
                            c_bytes,
                            CUDA_MEMCPY_HOST_TO_DEVICE,
                            rk.stream_h2d,
                        ),
                        "cudaMemcpyAsync(host_pinned_async_ar_h2d)",
                    )?;
                } else {
                    std::ptr::copy_nonoverlapping(src as *const u8, dst as *mut u8, c_bytes);
                }
            }
        }

        if let Some(rt) = rt_opt {
            cuda_check(
                (rt.event_record)(rk.ev_done[slot], rk.stream_h2d),
                "cudaEventRecord(host_pinned_async_ar_done)",
            )?;
        }
        self.rs_coarse_done[slot][rank]
            .0
            .store(epoch, Ordering::Release);
        Ok(())
    }

    /// Submit a non-blocking L3-resident pipelined FP16 Full AllReduce to this rank's dedicated
    /// NUMA-pinned background thread (ZERO spin barriers and ZERO AVX2 reduction on the main CUDA
    /// launch thread!). Pairs with [`Self::wait_coarse_ticket`] and
    /// [`Self::drain_coarse_ticket_on_error`].
    ///
    /// # Safety
    /// `in_ptr` and `out_ptr` must remain valid for `num_elems` FP16 elements on rank's GPU until
    /// [`Self::wait_coarse_ticket`] (or [`Self::drain_coarse_ticket_on_error`]) and the consuming
    /// stream finish. MUST NOT be called during CUDA Graph capture.
    pub unsafe fn submit_allreduce_fp16_async(
        self: &Arc<Self>,
        rank: usize,
        in_ptr: *const c_void,
        out_ptr: *mut c_void,
        num_elems: usize,
        compute_stream: &CudaStream,
    ) -> Result<CoarseSp4CommTicket> {
        if is_thread_local_capture_active() {
            return Err(Sm75Error::Cuda {
                code: -1,
                msg: "HostPinnedAllReduceState::submit_allreduce_fp16_async cannot run inside CUDA Graph capture".to_string(),
            });
        }
        if rank >= self.world_size {
            return Err(Sm75Error::InvalidConfig(format!(
                "HostPinnedAllReduceState::submit_allreduce_fp16_async rank={rank} >= world_size={}",
                self.world_size
            )));
        }
        if num_elems == 0 {
            return Ok(CoarseSp4CommTicket {
                channel: CoarseCommChannel::FullAllReduce,
                rank,
                epoch: 0,
                slot: 0,
                async_state: None,
            });
        }
        if num_elems > self.cap_elems {
            self.allreduce_fp16(rank, in_ptr, out_ptr, num_elems, compute_stream)?;
            return Ok(CoarseSp4CommTicket {
                channel: CoarseCommChannel::FullAllReduce,
                rank,
                epoch: 0,
                slot: 0,
                async_state: None,
            });
        }
        if !self.coarse_async_enabled() {
            let ep = self.begin_d2h(rank, in_ptr, num_elems, compute_stream)?;
            self.finish_reduce_and_h2d(rank, out_ptr, num_elems, ep, compute_stream)?;
            return Ok(CoarseSp4CommTicket {
                channel: CoarseCommChannel::FullAllReduce,
                rank,
                epoch: ep,
                slot: (ep as usize) & HOST_PINNED_AR_SLOT_MASK,
                async_state: None,
            });
        }

        let shared = self.get_or_spawn_coarse_worker(CoarseCommChannel::FullAllReduce, rank)?;
        let epoch = self.rank_epoch[rank].0.fetch_add(1, Ordering::Relaxed) + 1;
        let slot = (epoch as usize) & HOST_PINNED_AR_SLOT_MASK;
        if epoch > HOST_PINNED_AR_SLOTS as u64 {
            let prev_ep = epoch - HOST_PINNED_AR_SLOTS as u64;
            if let Err(err) = shared.wait_for_in_ev_consumed(slot, prev_ep, &self.faulted) {
                self.abort();
                return Err(err);
            }
        }
        if self.is_real_cuda {
            let rt = standalone_cudart().ok_or_else(|| {
                self.abort();
                Sm75Error::Cuda {
                    code: -1,
                    msg: "libcudart.so unavailable in HostPinnedAllReduceState::submit_allreduce_fp16_async".to_string(),
                }
            })?;
            let rk = &self.ranks[rank];
            if let Err(err) = ensure_current_device(rt, rk.device_id).and_then(|()| {
                cuda_check(
                    (rt.event_record)(rk.ev_ready[slot], compute_stream.raw()),
                    "cudaEventRecord(host_pinned_async_ar_ready)",
                )
            }) {
                self.abort();
                return Err(err);
            }
        }
        let ticket = Arc::new(CoarseTicketState::new());
        {
            let mut guard = shared.mu.lock().unwrap_or_else(|e| e.into_inner());
            guard.jobs.push_back(CoarseJob {
                channel: CoarseCommChannel::FullAllReduce,
                rank,
                in_ptr: in_ptr as usize,
                out_ptr: out_ptr as usize,
                shard_elems: num_elems,
                epoch,
                ticket: Arc::clone(&ticket),
                owner: Arc::downgrade(self),
            });
            shared.slot_submitted_epoch[slot].store(epoch, Ordering::Release);
            shared.has_work.store(true, Ordering::Release);
            shared.cv.notify_all();
        }
        Ok(CoarseSp4CommTicket {
            channel: CoarseCommChannel::FullAllReduce,
            rank,
            epoch,
            slot,
            async_state: Some((shared, ticket)),
        })
    }

    /// Submit a non-blocking contiguous 1-copy FP16 AllGather to this rank's dedicated
    /// `CoarseSp4CommWorker` helper thread (or run synchronously when `SM75_HOST_COMM_ASYNC=0`).
    ///
    /// # Safety
    /// `in_shard_ptr` (`shard_elems` FP16) and `out_full_ptr` (`shard_elems * world_size` FP16)
    /// must remain valid on rank's GPU until [`Self::wait_coarse_ticket`] and the consuming stream
    /// finish.
    pub unsafe fn submit_allgather_coarse(
        self: &Arc<Self>,
        rank: usize,
        in_shard_ptr: *const c_void,
        out_full_ptr: *mut c_void,
        shard_elems: usize,
        compute_stream: &CudaStream,
    ) -> Result<CoarseSp4CommTicket> {
        if is_thread_local_capture_active() {
            return Err(Sm75Error::Cuda {
                code: -1,
                msg: "HostPinnedAllReduceState::submit_allgather_coarse cannot run inside CUDA Graph capture".to_string(),
            });
        }
        let total_elems = self.validate_coarse_ag_args(rank, shard_elems)?;
        if total_elems == 0 {
            return Ok(CoarseSp4CommTicket {
                channel: CoarseCommChannel::AllGather,
                rank,
                epoch: 0,
                slot: 0,
                async_state: None,
            });
        }
        if !self.coarse_async_enabled() {
            let ep = self.begin_allgather_coarse_d2h(
                rank,
                in_shard_ptr,
                shard_elems,
                compute_stream,
            )?;
            self.finish_allgather_coarse_h2d(
                rank,
                out_full_ptr,
                shard_elems,
                ep,
                compute_stream,
            )?;
            return Ok(CoarseSp4CommTicket {
                channel: CoarseCommChannel::AllGather,
                rank,
                epoch: ep,
                slot: (ep as usize) & HOST_PINNED_AR_SLOT_MASK,
                async_state: None,
            });
        }

        let shared = self.get_or_spawn_coarse_worker(CoarseCommChannel::AllGather, rank)?;
        // `begin_allgather_coarse_d2h` waits on `slot_submitted_epoch[slot]` before touching `ev_done[slot]`.
        let epoch = self.begin_allgather_coarse_d2h(
            rank,
            in_shard_ptr,
            shard_elems,
            compute_stream,
        )?;
        let slot = (epoch as usize) & HOST_PINNED_AR_SLOT_MASK;
        shared.mark_in_ev_consumed(slot, epoch);
        let ticket = Arc::new(CoarseTicketState::new());
        {
            let mut guard = shared.mu.lock().unwrap_or_else(|e| e.into_inner());
            guard.jobs.push_back(CoarseJob {
                channel: CoarseCommChannel::AllGather,
                rank,
                in_ptr: 0,
                out_ptr: out_full_ptr as usize,
                shard_elems,
                epoch,
                ticket: Arc::clone(&ticket),
                owner: Arc::downgrade(self),
            });
            shared.slot_submitted_epoch[slot].store(epoch, Ordering::Release);
            shared.has_work.store(true, Ordering::Release);
            shared.cv.notify_all();
        }
        Ok(CoarseSp4CommTicket {
            channel: CoarseCommChannel::AllGather,
            rank,
            epoch,
            slot,
            async_state: Some((shared, ticket)),
        })
    }

    /// Wait until the async helper thread has queued H2D and recorded `ev_done[slot]` for
    /// `ticket`, then fence `consume_stream` on `ev_done[slot]` via `cudaStreamWaitEvent`
    /// (zero host stall on the H2D DMA itself!). No-op when `ticket.is_sync_completed()`.
    pub fn wait_coarse_ticket(
        &self,
        ticket: CoarseSp4CommTicket,
        consume_stream: &CudaStream,
    ) -> Result<()> {
        let Some((shared, state)) = ticket.async_state else {
            return Ok(());
        };
        let sync_local_streams = || {
            if self.is_real_cuda && ticket.rank < self.world_size {
                if let Some(rt) = standalone_cudart() {
                    let (stream_d2h, stream_h2d) = match ticket.channel {
                        CoarseCommChannel::ReduceScatter | CoarseCommChannel::FullAllReduce => {
                            let rk = &self.ranks[ticket.rank];
                            (rk.stream_d2h, rk.stream_h2d)
                        }
                        CoarseCommChannel::AllGather => {
                            let rk = &self.ag_ranks[ticket.rank];
                            (rk.stream_d2h, rk.stream_h2d)
                        }
                    };
                    let _ = unsafe { (rt.stream_synchronize)(stream_d2h) };
                    let _ = unsafe { (rt.stream_synchronize)(stream_h2d) };
                }
            }
        };
        if let Err(err) = state.wait_queued(&shared) {
            sync_local_streams();
            return Err(err);
        }
        if self.is_real_cuda {
            let rt = match standalone_cudart() {
                Some(rt) => rt,
                None => {
                    return Err(Sm75Error::Cuda {
                        code: -1,
                        msg: "libcudart.so unavailable in wait_coarse_ticket".to_string(),
                    });
                }
            };
            let ev_done = match ticket.channel {
                CoarseCommChannel::ReduceScatter | CoarseCommChannel::FullAllReduce => {
                    self.ranks[ticket.rank].ev_done[ticket.slot]
                }
                CoarseCommChannel::AllGather => self.ag_ranks[ticket.rank].ev_done[ticket.slot],
            };
            if let Err(err) = cuda_check(
                unsafe { (rt.stream_wait_event)(consume_stream.raw(), ev_done, 0) },
                "cudaStreamWaitEvent(host_pinned_coarse_ticket)",
            ) {
                sync_local_streams();
                return Err(err);
            }
        }
        Ok(())
    }

    /// Best-effort error-path drain for an in-flight [`CoarseSp4CommTicket`]: waits for the
    /// helper thread to finish queuing and synchronizes the GPU completion event/streams so no
    /// dangling DMA reads or writes reclaimed `StaticArena` memory.
    pub fn drain_coarse_ticket_on_error(&self, ticket: CoarseSp4CommTicket) {
        let Some((shared, state)) = ticket.async_state else {
            return;
        };
        let queued_ok = state.wait_queued(&shared).is_ok();
        if self.is_real_cuda {
            if let Some(rt) = standalone_cudart() {
                let (ev_done, stream_d2h, stream_h2d) = match ticket.channel {
                    CoarseCommChannel::ReduceScatter | CoarseCommChannel::FullAllReduce => {
                        let rk = &self.ranks[ticket.rank];
                        (rk.ev_done[ticket.slot], rk.stream_d2h, rk.stream_h2d)
                    }
                    CoarseCommChannel::AllGather => {
                        let rk = &self.ag_ranks[ticket.rank];
                        (rk.ev_done[ticket.slot], rk.stream_d2h, rk.stream_h2d)
                    }
                };
                if queued_ok {
                    let _ = unsafe { (rt.event_synchronize)(ev_done) };
                } else {
                    let _ = unsafe { (rt.stream_synchronize)(stream_d2h) };
                    let _ = unsafe { (rt.stream_synchronize)(stream_h2d) };
                }
            }
        }
    }

    /// Alias for [`Self::wait_coarse_ticket`] paired with [`Self::submit_all_gather_i32_async`].
    #[inline]
    pub fn wait_all_gather_i32(
        &self,
        ticket: CoarseSp4CommTicket,
        consume_stream: &CudaStream,
    ) -> Result<()> {
        self.wait_coarse_ticket(ticket, consume_stream)
    }

    /// Non-blocking bitwise-exact `i32` AllGather (Contract `C-402` / B9):
    /// - Fast async path (`shard_i32_elems * 2 <= ag_cap_shard_elems && coarse_async_enabled()`):
    ///   reuses the 4-slot `ag_ranks` channel + `CoarseSp4CommWorker` (`submit_allgather_coarse`)
    ///   and returns `Ok(Some(ticket))` with ZERO host sync on the caller thread!
    /// - Fallback path (`shard_i32_elems == 0`, sync mode `!coarse_async_enabled()`, or
    ///   `shard_i32_elems * 2 > ag_cap_shard_elems`): completes cleanly fenced on `compute_stream`
    ///   and returns `Ok(None)`.
    ///
    /// # Safety
    /// `in_shard_i32` (`shard_i32_elems` `i32`) and `out_full_i32`
    /// (`shard_i32_elems * world_size` `i32`) must remain valid on `rank`'s GPU until
    /// [`Self::wait_coarse_ticket`] (or [`Self::drain_coarse_ticket_on_error`]) and the consuming
    /// stream finish.
    pub unsafe fn submit_all_gather_i32_async(
        self: &Arc<Self>,
        rank: usize,
        in_shard_i32: *const i32,
        out_full_i32: *mut i32,
        shard_i32_elems: usize,
        compute_stream: &CudaStream,
    ) -> Result<Option<CoarseSp4CommTicket>> {
        if is_thread_local_capture_active() {
            return Err(Sm75Error::Cuda {
                code: -1,
                msg: "HostPinnedAllReduceState::submit_all_gather_i32_async cannot run inside CUDA Graph capture".to_string(),
            });
        }
        let res = self.submit_all_gather_i32_async_inner(
            rank,
            in_shard_i32,
            out_full_i32,
            shard_i32_elems,
            compute_stream,
        );
        if res.is_err() {
            self.abort();
            if self.is_real_cuda && rank < self.world_size {
                if let Some(rt) = standalone_cudart() {
                    let rk = &self.ag_ranks[rank];
                    let _ = (rt.stream_synchronize)(rk.stream_d2h);
                    let _ = (rt.stream_synchronize)(rk.stream_h2d);
                }
            }
        }
        res
    }

    unsafe fn submit_all_gather_i32_async_inner(
        self: &Arc<Self>,
        rank: usize,
        in_shard_i32: *const i32,
        out_full_i32: *mut i32,
        shard_i32_elems: usize,
        compute_stream: &CudaStream,
    ) -> Result<Option<CoarseSp4CommTicket>> {
        let tp = self.world_size;
        if rank >= tp {
            return Err(Sm75Error::InvalidConfig(format!(
                "HostPinnedAllReduceState::all_gather_i32 rank={rank} >= world_size={tp}"
            )));
        }
        if shard_i32_elems == 0 {
            return Ok(None);
        }
        if in_shard_i32.is_null() || out_full_i32.is_null() {
            return Err(Sm75Error::InvalidConfig(
                "HostPinnedAllReduceState::all_gather_i32 null pointer".to_string(),
            ));
        }
        let shard_fp16_elems = shard_i32_elems.checked_mul(2).ok_or_else(|| {
            Sm75Error::InvalidConfig(
                "HostPinnedAllReduceState::all_gather_i32 element overflow".to_string(),
            )
        })?;
        let total_shard_bytes = shard_i32_elems.checked_mul(4).ok_or_else(|| {
            Sm75Error::InvalidConfig(
                "HostPinnedAllReduceState::all_gather_i32 byte overflow".to_string(),
            )
        })?;
        let _ = total_shard_bytes.checked_mul(tp).ok_or_else(|| {
            Sm75Error::InvalidConfig(
                "HostPinnedAllReduceState::all_gather_i32 total byte overflow".to_string(),
            )
        })?;

        if shard_fp16_elems <= self.ag_cap_shard_elems {
            let tk = self.submit_allgather_coarse(
                rank,
                in_shard_i32 as *const c_void,
                out_full_i32 as *mut c_void,
                shard_fp16_elems,
                compute_stream,
            )?;
            if tk.is_sync_completed() {
                return Ok(None);
            }
            return Ok(Some(tk));
        }

        // Tiled path: drain all in-flight AG worker jobs before touching `ag_ranks[rank].stream_h2d`.
        self.wait_all_worker_slots_if_spawned(CoarseCommChannel::AllGather, rank);
        let rt_opt = if self.is_real_cuda {
            let rt = standalone_cudart().ok_or_else(|| Sm75Error::Cuda {
                code: -1,
                msg: "libcudart.so unavailable in HostPinnedAllReduceState::all_gather_i32"
                    .to_string(),
            })?;
            ensure_current_device(rt, self.device_ids[rank])?;
            Some(rt)
        } else {
            None
        };

        let tile_cap_i32 = (self.ag_cap_shard_elems / 2).max(1);
        let rk = &self.ag_ranks[rank];
        let mut off = 0usize;
        let mut last_slot: Option<usize> = None;
        while off < shard_i32_elems {
            let ct_i32 = (shard_i32_elems - off).min(tile_cap_i32);
            let ct_fp16 = ct_i32 * 2;
            let ct_bytes = ct_i32 * 4;
            let in_tile = in_shard_i32.add(off) as *const c_void;

            let ep = self.begin_allgather_coarse_d2h(rank, in_tile, ct_fp16, compute_stream)?;
            let slot = (ep as usize) & HOST_PINNED_AR_SLOT_MASK;

            if let Some(rt) = rt_opt {
                fast_event_sync(
                    rt,
                    rk.ev_d2h[slot][0],
                    "cudaEventSynchronize(host_pinned_ag_i32_d2h)",
                )?;
            }
            self.ag_d2h_ready[slot][0][rank]
                .0
                .store(ep, Ordering::Release);
            for peer in 0..tp {
                wait_epoch_abortable(
                    &self.ag_d2h_ready[slot][0][peer].0,
                    ep,
                    &self.faulted,
                    "host_pinned_ag_i32_d2h_ready",
                )?;
            }

            for p in 0..tp {
                let src = (self.ag_host_buf[slot].as_const_void() as *const u8)
                    .add(p * ct_bytes) as *const c_void;
                let dst = (out_full_i32 as *mut u8).add(p * total_shard_bytes + off * 4)
                    as *mut c_void;
                if let Some(rt) = rt_opt {
                    cuda_check(
                        (rt.memcpy_async)(
                            dst,
                            src,
                            ct_bytes,
                            CUDA_MEMCPY_HOST_TO_DEVICE,
                            rk.stream_h2d,
                        ),
                        "cudaMemcpyAsync(host_pinned_ag_i32_h2d)",
                    )?;
                } else {
                    std::ptr::copy_nonoverlapping(src as *const u8, dst as *mut u8, ct_bytes);
                }
            }

            if let Some(rt) = rt_opt {
                cuda_check(
                    (rt.event_record)(rk.ev_done[slot], rk.stream_h2d),
                    "cudaEventRecord(host_pinned_ag_i32_done)",
                )?;
            }
            last_slot = Some(slot);
            off += ct_i32;
        }

        if let (Some(ls), Some(rt)) = (last_slot, rt_opt) {
            cuda_check(
                (rt.stream_wait_event)(compute_stream.raw(), rk.ev_done[ls], 0),
                "cudaStreamWaitEvent(host_pinned_ag_i32_done)",
            )?;
        }
        Ok(None)
    }

    /// Lossless bitwise-exact `i32` AllGather (Contract `C-402`): gathers `shard_i32_elems`
    /// `i32` values from every rank `0..world_size` into contiguous `[world_size, shard_i32_elems]`
    /// layout on `out_full_i32` (`N i32 == 2 * N u16`, zero arithmetic, zero NCCL fallback).
    ///
    /// Delegates to [`Self::submit_all_gather_i32_async`] + [`Self::wait_coarse_ticket`] for 100%
    /// backwards compatibility and FIFO serialization behind any in-flight `CoarseSp4CommWorker` job.
    ///
    /// # Safety
    /// `in_shard_i32` (`shard_i32_elems` `i32`) and `out_full_i32`
    /// (`shard_i32_elems * world_size` `i32`) must be valid device pointers on `rank`'s GPU.
    pub unsafe fn all_gather_i32(
        self: &Arc<Self>,
        rank: usize,
        in_shard_i32: *const i32,
        out_full_i32: *mut i32,
        shard_i32_elems: usize,
        compute_stream: &CudaStream,
    ) -> Result<()> {
        if let Some(tk) = self.submit_all_gather_i32_async(
            rank,
            in_shard_i32,
            out_full_i32,
            shard_i32_elems,
            compute_stream,
        )? {
            self.wait_coarse_ticket(tk, compute_stream)?;
        }
        Ok(())
    }
}

static HOST_PINNED_DCP_REGISTRY: OnceLock<Mutex<HashMap<Vec<i32>, Arc<HostPinnedDcpState>>>> =
    OnceLock::new();

/// Pipelined Pinned-RAM Copy-Engine DCP Q-AllGather & FP32 LSE-Reduce for Prefill on non-PCIe-Switch
/// hosts (eliminates 1.2 GB/s cross-RC SM UVA `__ldcg` stalls on GPU 2<->3 `NODE` pairs while
/// keeping Decode CUDA Graphs 100% untouched on existing in-graph UVA kernels).
pub struct HostPinnedDcpState {
    device_ids: Vec<i32>,
    dcp_size: usize,
    cap_tokens: usize,
    heads_per_rank: usize,
    head_dim: usize,
    is_real_cuda: bool,
    faulted: Arc<AtomicBool>,
    host_q_in: [Vec<PortablePinnedBytes>; HOST_PINNED_DCP_SLOTS],
    host_q_out: [PortablePinnedBytes; HOST_PINNED_DCP_SLOTS],
    host_po_in: [Vec<PortablePinnedBytes>; HOST_PINNED_DCP_SLOTS],
    host_lse_in: [Vec<PortablePinnedBytes>; HOST_PINNED_DCP_SLOTS],
    host_merged_out: [Vec<PortablePinnedBytes>; HOST_PINNED_DCP_SLOTS],
    ranks: Vec<HostPinnedRankCuda<HOST_PINNED_DCP_CHUNKS, HOST_PINNED_DCP_SLOTS>>,
    rank_epoch: [CacheAlignedAtomicU64; MAX_P2P_PEERS],
    d2h_ready: Box<
        [[[CacheAlignedAtomicU64; MAX_P2P_PEERS]; HOST_PINNED_DCP_CHUNKS]; HOST_PINNED_DCP_SLOTS],
    >,
    stage_ready: Box<
        [[[CacheAlignedAtomicU64; MAX_P2P_PEERS]; HOST_PINNED_DCP_CHUNKS]; HOST_PINNED_DCP_SLOTS],
    >,
}

impl HostPinnedDcpState {
    pub fn get_or_init_for_group(
        runtime: &CudaRuntime,
        device_ids: &[i32],
        cap_tokens: usize,
        heads_per_rank: usize,
        head_dim: usize,
    ) -> Result<Arc<Self>> {
        let dcp = device_ids.len();
        if !matches!(dcp, 2 | 4) {
            return Err(Sm75Error::InvalidConfig(format!(
                "HostPinnedDcpState requires dcp_size in {{2, 4}}, got {dcp}"
            )));
        }
        let tile_toks = cap_tokens.clamp(256, 1024);
        let key = device_ids.to_vec();
        let registry = HOST_PINNED_DCP_REGISTRY.get_or_init(|| Mutex::new(HashMap::new()));
        let mut guard = registry.lock();
        if let Some(existing) = guard.get(&key) {
            if existing.cap_tokens >= tile_toks
                && existing.heads_per_rank == heads_per_rank
                && existing.head_dim == head_dim
                && existing.is_real_cuda == !runtime.is_mock()
                && !existing.is_aborted()
            {
                return Ok(Arc::clone(existing));
            }
        }

        let total_heads = dcp * heads_per_rank;
        let q_in_bytes = tile_toks * heads_per_rank * head_dim * 2;
        let q_out_bytes = tile_toks * total_heads * head_dim * 2;
        let po_in_bytes = tile_toks * total_heads * head_dim * 4;
        let lse_in_bytes = tile_toks * total_heads * 4;
        let merged_out_bytes = tile_toks * heads_per_rank * head_dim * 4;

        let mut q_in_0 = Vec::with_capacity(dcp);
        let mut q_in_1 = Vec::with_capacity(dcp);
        let mut po_in_0 = Vec::with_capacity(dcp);
        let mut po_in_1 = Vec::with_capacity(dcp);
        let mut lse_in_0 = Vec::with_capacity(dcp);
        let mut lse_in_1 = Vec::with_capacity(dcp);
        let mut m_out_0 = Vec::with_capacity(dcp);
        let mut m_out_1 = Vec::with_capacity(dcp);
        for _ in 0..dcp {
            q_in_0.push(PortablePinnedBytes::allocate(runtime, q_in_bytes)?);
            q_in_1.push(PortablePinnedBytes::allocate(runtime, q_in_bytes)?);
            po_in_0.push(PortablePinnedBytes::allocate(runtime, po_in_bytes)?);
            po_in_1.push(PortablePinnedBytes::allocate(runtime, po_in_bytes)?);
            lse_in_0.push(PortablePinnedBytes::allocate(runtime, lse_in_bytes)?);
            lse_in_1.push(PortablePinnedBytes::allocate(runtime, lse_in_bytes)?);
            m_out_0.push(PortablePinnedBytes::allocate(runtime, merged_out_bytes)?);
            m_out_1.push(PortablePinnedBytes::allocate(runtime, merged_out_bytes)?);
        }
        let host_q_out = [
            PortablePinnedBytes::allocate(runtime, q_out_bytes)?,
            PortablePinnedBytes::allocate(runtime, q_out_bytes)?,
        ];
        let mut ranks = Vec::with_capacity(dcp);
        for &dev in device_ids {
            ranks.push(HostPinnedRankCuda::create(runtime, dev)?);
        }

        let d2h_ready: Box<
            [[[CacheAlignedAtomicU64; MAX_P2P_PEERS]; HOST_PINNED_DCP_CHUNKS]; HOST_PINNED_DCP_SLOTS],
        > = Box::new(std::array::from_fn(|_| {
            std::array::from_fn(|_| std::array::from_fn(|_| CacheAlignedAtomicU64::new(0)))
        }));
        let stage_ready: Box<
            [[[CacheAlignedAtomicU64; MAX_P2P_PEERS]; HOST_PINNED_DCP_CHUNKS]; HOST_PINNED_DCP_SLOTS],
        > = Box::new(std::array::from_fn(|_| {
            std::array::from_fn(|_| std::array::from_fn(|_| CacheAlignedAtomicU64::new(0)))
        }));
        let rank_epoch: [CacheAlignedAtomicU64; MAX_P2P_PEERS] =
            std::array::from_fn(|_| CacheAlignedAtomicU64::new(0));

        let state = Arc::new(Self {
            device_ids: key.clone(),
            dcp_size: dcp,
            cap_tokens: tile_toks,
            heads_per_rank,
            head_dim,
            is_real_cuda: !runtime.is_mock(),
            faulted: Arc::new(AtomicBool::new(false)),
            host_q_in: [q_in_0, q_in_1],
            host_q_out,
            host_po_in: [po_in_0, po_in_1],
            host_lse_in: [lse_in_0, lse_in_1],
            host_merged_out: [m_out_0, m_out_1],
            ranks,
            rank_epoch,
            d2h_ready,
            stage_ready,
        });
        guard.insert(key, Arc::clone(&state));
        Ok(state)
    }

    #[inline]
    pub fn dcp_size(&self) -> usize {
        self.dcp_size
    }

    #[inline]
    pub fn device_ids(&self) -> &[i32] {
        &self.device_ids
    }

    #[inline]
    pub fn abort(&self) {
        self.faulted.store(true, Ordering::Release);
    }

    #[inline]
    pub fn fault_flag(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.faulted)
    }

    #[inline]
    pub fn is_aborted(&self) -> bool {
        self.faulted.load(Ordering::Acquire)
    }

    /// Pipelined Host-Pinned Q-head AllGather: `[T, q_h * head_dim]` -> `[T, dcp * q_h * head_dim]`
    /// (row-interleaved per token, 100% layout-identical to `sm75_p2p_allgather_fp16`).
    ///
    /// # Safety
    /// `q_local` and `q_all_out` must be valid GPU pointers for `num_tokens` rows.
    pub unsafe fn allgather_q_fp16(
        &self,
        dcp_rank: usize,
        q_local: *const c_void,
        q_all_out: *mut c_void,
        num_tokens: usize,
        local_row_elems: usize,
        compute_stream: &CudaStream,
    ) -> Result<()> {
        let res = self.allgather_q_fp16_inner(
            dcp_rank,
            q_local,
            q_all_out,
            num_tokens,
            local_row_elems,
            compute_stream,
        );
        if res.is_err() {
            self.abort();
        }
        res
    }

    unsafe fn allgather_q_fp16_inner(
        &self,
        dcp_rank: usize,
        q_local: *const c_void,
        q_all_out: *mut c_void,
        num_tokens: usize,
        local_row_elems: usize,
        compute_stream: &CudaStream,
    ) -> Result<()> {
        if num_tokens == 0 {
            return Ok(());
        }
        if dcp_rank >= self.dcp_size || local_row_elems != self.heads_per_rank * self.head_dim {
            return Err(Sm75Error::InvalidConfig(format!(
                "HostPinnedDcpState::allgather_q_fp16 invalid args (dcp_rank={dcp_rank}, local_row_elems={local_row_elems})"
            )));
        }
        let dcp = self.dcp_size;
        let local_row_bytes = local_row_elems * 2;
        let all_row_bytes = dcp * local_row_bytes;
        let rt_opt = if self.is_real_cuda {
            Some(standalone_cudart().ok_or_else(|| Sm75Error::Cuda {
                code: -1,
                msg: "libcudart.so unavailable in HostPinnedDcpState::allgather_q_fp16".to_string(),
            })?)
        } else {
            None
        };
        let rk = &self.ranks[dcp_rank];

        let mut tok_off = 0usize;
        while tok_off < num_tokens {
            let ct = (num_tokens - tok_off).min(self.cap_tokens);
            let epoch = self.rank_epoch[dcp_rank].0.fetch_add(1, Ordering::Relaxed) + 1;
            let slot = (epoch as usize) & 1;
            let num_chunks = if ct < 64 {
                1
            } else {
                (ct.div_ceil(64)).clamp(1, HOST_PINNED_DCP_CHUNKS)
            };

            let q_in_base = self.host_q_in[slot][dcp_rank].as_mut_void();
            let q_out_base = self.host_q_out[slot].as_mut_void();
            let tile_in_gpu = (q_local as *const u8).add(tok_off * local_row_bytes) as *const c_void;
            let tile_out_gpu = (q_all_out as *mut u8).add(tok_off * all_row_bytes) as *mut c_void;

            if let Some(rt) = rt_opt {
                if epoch > HOST_PINNED_DCP_SLOTS as u64 {
                    fast_event_sync(
                        rt,
                        rk.ev_done[slot],
                        "cudaEventSynchronize(dcp_q_prev_done)",
                    )?;
                }
                cuda_check(
                    (rt.event_record)(rk.ev_ready[slot], compute_stream.raw()),
                    "cudaEventRecord(dcp_q_ready)",
                )?;
                cuda_check(
                    (rt.stream_wait_event)(rk.stream_d2h, rk.ev_ready[slot], 0),
                    "cudaStreamWaitEvent(dcp_q_d2h)",
                )?;
                for c in 0..num_chunks {
                    let (ts, te) = compute_aligned_chunk_bounds(ct, num_chunks, c, 1);
                    let bytes = (te - ts) * local_row_bytes;
                    if bytes > 0 {
                        cuda_check(
                            (rt.memcpy_async)(
                                (q_in_base as *mut u8).add(ts * local_row_bytes) as *mut c_void,
                                (tile_in_gpu as *const u8).add(ts * local_row_bytes) as *const c_void,
                                bytes,
                                CUDA_MEMCPY_DEVICE_TO_HOST,
                                rk.stream_d2h,
                            ),
                            "cudaMemcpyAsync(dcp_q_d2h)",
                        )?;
                    }
                    cuda_check(
                        (rt.event_record)(rk.ev_d2h[slot][c], rk.stream_d2h),
                        "cudaEventRecord(dcp_q_d2h_chunk)",
                    )?;
                }
            } else {
                std::ptr::copy_nonoverlapping(
                    tile_in_gpu as *const u8,
                    q_in_base as *mut u8,
                    ct * local_row_bytes,
                );
            }

            for c in 0..num_chunks {
                let (ts, te) = compute_aligned_chunk_bounds(ct, num_chunks, c, 1);
                let clen = te - ts;
                if let Some(rt) = rt_opt {
                    fast_event_sync(
                        rt,
                        rk.ev_d2h[slot][c],
                        "cudaEventSynchronize(dcp_q_d2h_chunk)",
                    )?;
                }
                self.d2h_ready[slot][c][dcp_rank]
                    .0
                    .store(epoch, Ordering::Release);
                for peer in 0..dcp {
                    wait_epoch_abortable(
                        &self.d2h_ready[slot][c][peer].0,
                        epoch,
                        &self.faulted,
                        "host_pinned_dcp_q_d2h_ready",
                    )?;
                }

                // Parallel interleave: each DCP rank packs its own 1/dcp tokens into `host_q_out`.
                let (rel_s, rel_e) = compute_aligned_chunk_bounds(clen, dcp, dcp_rank, 1);
                for t in (ts + rel_s)..(ts + rel_e) {
                    let dst_tok = (q_out_base as *mut u8).add(t * all_row_bytes);
                    for r in 0..dcp {
                        let src_tok =
                            (self.host_q_in[slot][r].as_const_void() as *const u8)
                                .add(t * local_row_bytes);
                        std::ptr::copy_nonoverlapping(
                            src_tok,
                            dst_tok.add(r * local_row_bytes),
                            local_row_bytes,
                        );
                    }
                }

                self.stage_ready[slot][c][dcp_rank]
                    .0
                    .store(epoch, Ordering::Release);
                for peer in 0..dcp {
                    wait_epoch_abortable(
                        &self.stage_ready[slot][c][peer].0,
                        epoch,
                        &self.faulted,
                        "host_pinned_dcp_q_stage_ready",
                    )?;
                }

                let out_bytes = clen * all_row_bytes;
                if out_bytes > 0 {
                    let src = (q_out_base as *const u8).add(ts * all_row_bytes) as *const c_void;
                    let dst = (tile_out_gpu as *mut u8).add(ts * all_row_bytes) as *mut c_void;
                    if let Some(rt) = rt_opt {
                        cuda_check(
                            (rt.memcpy_async)(
                                dst,
                                src,
                                out_bytes,
                                CUDA_MEMCPY_HOST_TO_DEVICE,
                                rk.stream_h2d,
                            ),
                            "cudaMemcpyAsync(dcp_q_h2d)",
                        )?;
                    } else {
                        std::ptr::copy_nonoverlapping(src as *const u8, dst as *mut u8, out_bytes);
                    }
                }
            }

            if let Some(rt) = rt_opt {
                cuda_check(
                    (rt.event_record)(rk.ev_done[slot], rk.stream_h2d),
                    "cudaEventRecord(dcp_q_done)",
                )?;
                cuda_check(
                    (rt.stream_wait_event)(compute_stream.raw(), rk.ev_done[slot], 0),
                    "cudaStreamWaitEvent(dcp_q_done)",
                )?;
            }
            tok_off += ct;
        }
        Ok(())
    }

    /// Pipelined Host-Pinned FP32 LSE-Reduce across `dcp` ranks (exact bit-compatible LSE math
    /// with `sm75_dcp_direct_a2a_lse_reduce_gated_fp16`, supporting both log2 and natural-log LSE).
    ///
    /// - `partial_out`: GPU FP32 `[num_tokens, dcp * heads_per_rank, head_dim]`
    /// - `partial_lse`: GPU FP32 `[num_tokens, dcp * heads_per_rank]`
    /// - `merged_out`: GPU FP32 `[num_tokens, heads_per_rank, head_dim]` (owned by `dcp_rank`)
    ///
    /// # Safety
    /// All GPU pointers must be valid for `num_tokens` rows on `dcp_rank`'s GPU.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn lse_reduce_f32(
        &self,
        dcp_rank: usize,
        partial_out: *const f32,
        partial_lse: *const f32,
        merged_out: *mut f32,
        num_tokens: usize,
        heads_per_rank: usize,
        head_dim: usize,
        is_lse_base_on_e: bool,
        compute_stream: &CudaStream,
    ) -> Result<()> {
        let res = self.lse_reduce_f32_inner(
            dcp_rank,
            partial_out,
            partial_lse,
            merged_out,
            num_tokens,
            heads_per_rank,
            head_dim,
            is_lse_base_on_e,
            compute_stream,
        );
        if res.is_err() {
            self.abort();
        }
        res
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn lse_reduce_f32_inner(
        &self,
        dcp_rank: usize,
        partial_out: *const f32,
        partial_lse: *const f32,
        merged_out: *mut f32,
        num_tokens: usize,
        heads_per_rank: usize,
        head_dim: usize,
        is_lse_base_on_e: bool,
        compute_stream: &CudaStream,
    ) -> Result<()> {
        if num_tokens == 0 {
            return Ok(());
        }
        if dcp_rank >= self.dcp_size
            || heads_per_rank != self.heads_per_rank
            || head_dim != self.head_dim
        {
            return Err(Sm75Error::InvalidConfig(format!(
                "HostPinnedDcpState::lse_reduce_f32 invalid args (dcp_rank={dcp_rank}, heads_per_rank={heads_per_rank}, head_dim={head_dim})"
            )));
        }
        let dcp = self.dcp_size;
        let total_heads = dcp * heads_per_rank;
        let po_tok_elems = total_heads * head_dim;
        let merged_tok_elems = heads_per_rank * head_dim;
        let lse_scale = if is_lse_base_on_e {
            std::f32::consts::LOG2_E
        } else {
            1.0f32
        };
        let rt_opt = if self.is_real_cuda {
            Some(standalone_cudart().ok_or_else(|| Sm75Error::Cuda {
                code: -1,
                msg: "libcudart.so unavailable in HostPinnedDcpState::lse_reduce_f32".to_string(),
            })?)
        } else {
            None
        };
        let rk = &self.ranks[dcp_rank];

        let mut tok_off = 0usize;
        while tok_off < num_tokens {
            let ct = (num_tokens - tok_off).min(self.cap_tokens);
            let epoch = self.rank_epoch[dcp_rank].0.fetch_add(1, Ordering::Relaxed) + 1;
            let slot = (epoch as usize) & 1;
            let num_chunks = if ct < 64 {
                1
            } else {
                (ct.div_ceil(64)).clamp(1, HOST_PINNED_DCP_CHUNKS)
            };

            let po_in_base = self.host_po_in[slot][dcp_rank].as_mut_void();
            let lse_in_base = self.host_lse_in[slot][dcp_rank].as_mut_void();
            let merged_base = self.host_merged_out[slot][dcp_rank].as_mut_f32();
            let tile_po_gpu = partial_out.add(tok_off * po_tok_elems) as *const c_void;
            let tile_lse_gpu = partial_lse.add(tok_off * total_heads) as *const c_void;
            let tile_merged_gpu = merged_out.add(tok_off * merged_tok_elems) as *mut c_void;

            if let Some(rt) = rt_opt {
                if epoch > HOST_PINNED_DCP_SLOTS as u64 {
                    fast_event_sync(
                        rt,
                        rk.ev_done[slot],
                        "cudaEventSynchronize(dcp_lse_prev_done)",
                    )?;
                }
                cuda_check(
                    (rt.event_record)(rk.ev_ready[slot], compute_stream.raw()),
                    "cudaEventRecord(dcp_lse_ready)",
                )?;
                cuda_check(
                    (rt.stream_wait_event)(rk.stream_d2h, rk.ev_ready[slot], 0),
                    "cudaStreamWaitEvent(dcp_lse_d2h)",
                )?;
                for c in 0..num_chunks {
                    let (ts, te) = compute_aligned_chunk_bounds(ct, num_chunks, c, 1);
                    let clen = te - ts;
                    if clen > 0 {
                        cuda_check(
                            (rt.memcpy_async)(
                                (po_in_base as *mut u8).add(ts * po_tok_elems * 4) as *mut c_void,
                                (tile_po_gpu as *const u8).add(ts * po_tok_elems * 4)
                                    as *const c_void,
                                clen * po_tok_elems * 4,
                                CUDA_MEMCPY_DEVICE_TO_HOST,
                                rk.stream_d2h,
                            ),
                            "cudaMemcpyAsync(dcp_po_d2h)",
                        )?;
                        cuda_check(
                            (rt.memcpy_async)(
                                (lse_in_base as *mut u8).add(ts * total_heads * 4) as *mut c_void,
                                (tile_lse_gpu as *const u8).add(ts * total_heads * 4)
                                    as *const c_void,
                                clen * total_heads * 4,
                                CUDA_MEMCPY_DEVICE_TO_HOST,
                                rk.stream_d2h,
                            ),
                            "cudaMemcpyAsync(dcp_lse_d2h)",
                        )?;
                    }
                    cuda_check(
                        (rt.event_record)(rk.ev_d2h[slot][c], rk.stream_d2h),
                        "cudaEventRecord(dcp_lse_d2h_chunk)",
                    )?;
                }
            } else {
                std::ptr::copy_nonoverlapping(
                    tile_po_gpu as *const u8,
                    po_in_base as *mut u8,
                    ct * po_tok_elems * 4,
                );
                std::ptr::copy_nonoverlapping(
                    tile_lse_gpu as *const u8,
                    lse_in_base as *mut u8,
                    ct * total_heads * 4,
                );
            }

            let mut po_ptrs = [std::ptr::null::<f32>(); MAX_P2P_PEERS];
            let mut lse_ptrs = [std::ptr::null::<f32>(); MAX_P2P_PEERS];
            for r in 0..dcp {
                po_ptrs[r] = self.host_po_in[slot][r].as_const_f32();
                lse_ptrs[r] = self.host_lse_in[slot][r].as_const_f32();
            }
            let head_base = dcp_rank * heads_per_rank;

            for c in 0..num_chunks {
                let (ts, te) = compute_aligned_chunk_bounds(ct, num_chunks, c, 1);
                let clen = te - ts;
                if let Some(rt) = rt_opt {
                    fast_event_sync(
                        rt,
                        rk.ev_d2h[slot][c],
                        "cudaEventSynchronize(dcp_lse_d2h_chunk)",
                    )?;
                }
                self.d2h_ready[slot][c][dcp_rank]
                    .0
                    .store(epoch, Ordering::Release);
                for peer in 0..dcp {
                    wait_epoch_abortable(
                        &self.d2h_ready[slot][c][peer].0,
                        epoch,
                        &self.faulted,
                        "host_pinned_dcp_lse_d2h_ready",
                    )?;
                }

                // Each rank merges ONLY its own `heads_per_rank` heads into its private `host_merged_out`.
                let mut head_srcs = [std::ptr::null::<f32>(); MAX_P2P_PEERS];
                let mut lse_vals = [f32::NEG_INFINITY; MAX_P2P_PEERS];
                let mut weights = [0.0f32; MAX_P2P_PEERS];
                for t in ts..te {
                    for h_loc in 0..heads_per_rank {
                        let h_abs = head_base + h_loc;
                        let lse_idx = t * total_heads + h_abs;
                        let mut lse_max = f32::NEG_INFINITY;
                        for r in 0..dcp {
                            let v = *lse_ptrs[r].add(lse_idx);
                            lse_vals[r] = v;
                            if v.is_finite() && v > lse_max {
                                lse_max = v;
                            }
                        }
                        let dst = merged_base.add(t * merged_tok_elems + h_loc * head_dim);
                        if !lse_max.is_finite() {
                            std::ptr::write_bytes(dst as *mut u8, 0, head_dim * 4);
                            continue;
                        }
                        let mut denom = 0.0f32;
                        for r in 0..dcp {
                            let v = lse_vals[r];
                            let e = if v.is_finite() {
                                ((v - lse_max) * lse_scale).exp2()
                            } else {
                                0.0f32
                            };
                            weights[r] = e;
                            denom += e;
                        }
                        if denom <= 0.0 || !denom.is_finite() {
                            std::ptr::write_bytes(dst as *mut u8, 0, head_dim * 4);
                            continue;
                        }
                        let inv_denom = 1.0f32 / denom;
                        let po_off = (t * total_heads + h_abs) * head_dim;
                        for r in 0..dcp {
                            weights[r] *= inv_denom;
                            head_srcs[r] = po_ptrs[r].add(po_off);
                        }
                        dispatch_weighted_sum_f32(&head_srcs[..dcp], &weights[..dcp], dst, head_dim);
                    }
                }

                // Immediately enqueue H2D of this rank's private merged chunk onto `stream_h2d`!
                let out_bytes = clen * merged_tok_elems * 4;
                if out_bytes > 0 {
                    let src = merged_base.add(ts * merged_tok_elems) as *const c_void;
                    let dst = (tile_merged_gpu as *mut u8).add(ts * merged_tok_elems * 4) as *mut c_void;
                    if let Some(rt) = rt_opt {
                        cuda_check(
                            (rt.memcpy_async)(
                                dst,
                                src,
                                out_bytes,
                                CUDA_MEMCPY_HOST_TO_DEVICE,
                                rk.stream_h2d,
                            ),
                            "cudaMemcpyAsync(dcp_merged_h2d)",
                        )?;
                    } else {
                        std::ptr::copy_nonoverlapping(src as *const u8, dst as *mut u8, out_bytes);
                    }
                }

                // Ensure peers finished reading `host_po_in[slot]` before slot reuse on next tile.
                self.stage_ready[slot][c][dcp_rank]
                    .0
                    .store(epoch, Ordering::Release);
                for peer in 0..dcp {
                    wait_epoch_abortable(
                        &self.stage_ready[slot][c][peer].0,
                        epoch,
                        &self.faulted,
                        "host_pinned_dcp_lse_stage_ready",
                    )?;
                }
            }

            if let Some(rt) = rt_opt {
                cuda_check(
                    (rt.event_record)(rk.ev_done[slot], rk.stream_h2d),
                    "cudaEventRecord(dcp_lse_done)",
                )?;
                cuda_check(
                    (rt.stream_wait_event)(compute_stream.raw(), rk.ev_done[slot], 0),
                    "cudaStreamWaitEvent(dcp_lse_done)",
                )?;
            }
            tok_off += ct;
        }
        Ok(())
    }
}

/* ========================================================================= */
/* Contract C-202: 100% Lossless FP16+FP32 CE-DMA Direct P2P Butterfly AR,   */
/* 2-Level Hierarchical Pair-P2P + HostPinned AR, Async Coarse 2-MB Full AR, */
/* Direct Pair-P2P CE-DMA DCP2, and 10 ms Startup Empirical Route Auto-Probe */
/* ========================================================================= */

type FnCudaMemcpyPeerAsync = unsafe extern "C" fn(
    *mut c_void,
    c_int,
    *const c_void,
    c_int,
    usize,
    *mut c_void,
) -> c_int;

type FnCudaMemcpy2DAsync = unsafe extern "C" fn(
    *mut c_void,
    usize,
    *const c_void,
    usize,
    usize,
    usize,
    c_int,
    *mut c_void,
) -> c_int;

type FnCudaDeviceGetStreamPriorityRange = unsafe extern "C" fn(*mut c_int, *mut c_int) -> c_int;
type FnCudaStreamCreateWithPriority =
    unsafe extern "C" fn(*mut *mut c_void, c_uint, c_int) -> c_int;

type FnSm75P2pPairReduceFp16 =
    unsafe extern "C" fn(*mut c_void, *const c_void, i64, *mut c_void) -> i32;
type FnSm75P2pPairCopyFp16 =
    unsafe extern "C" fn(*mut c_void, *const c_void, i64, *mut c_void) -> i32;
type FnSm75Dcp2PairP2pLseFp16Gated = unsafe extern "C" fn(
    *const c_void,
    *const f32,
    *const c_void,
    *const f32,
    *const c_void,
    *mut c_void,
    i32,
    i32,
    i32,
    i32,
    i32,
    *mut c_void,
) -> i32;
type FnSm75ArQuantFp16ToInt8G128 =
    unsafe extern "C" fn(*const c_void, *mut c_void, i64, *mut c_void) -> i32;
type FnSm75ArDequantInt8G128ToFp16 =
    unsafe extern "C" fn(*const c_void, *mut c_void, i64, *mut c_void) -> i32;
type FnSm75P2pPairReduceInt8G128ToInt8G128 =
    unsafe extern "C" fn(*const c_void, *const c_void, *mut c_void, i64, *mut c_void) -> i32;
type FnSm75P2pPairReduceInt8G128ToFp16 =
    unsafe extern "C" fn(*const c_void, *const c_void, *mut c_void, i64, *mut c_void) -> i32;

#[inline]
fn load_dyn_sym<T: Copy>(lib: &libloading::Library, sym: &[u8]) -> Option<T> {
    // SAFETY: Caller supplies matching C-ABI symbol signature and NUL-terminated name.
    unsafe { lib.get::<T>(sym).ok().map(|s| *s) }
}

struct PeerAsyncCudart {
    memcpy_peer_async: FnCudaMemcpyPeerAsync,
    memcpy_2d_async: Option<FnCudaMemcpy2DAsync>,
    device_get_stream_priority_range: Option<FnCudaDeviceGetStreamPriorityRange>,
    stream_create_with_priority: Option<FnCudaStreamCreateWithPriority>,
    _lib: libloading::Library,
}

// SAFETY: `cudaMemcpyPeerAsync` / `cudaMemcpy2DAsync` / stream priority APIs are thread-safe CUDART function pointers backed by `_lib`.
unsafe impl Send for PeerAsyncCudart {}
unsafe impl Sync for PeerAsyncCudart {}

static STANDALONE_PEER_ASYNC_CUDART: OnceLock<Option<PeerAsyncCudart>> = OnceLock::new();

fn standalone_peer_async_cudart() -> Option<&'static PeerAsyncCudart> {
    STANDALONE_PEER_ASYNC_CUDART
        .get_or_init(|| {
            ensure_cuda_module_loading_eager();
            for name in [
                "libcudart.so",
                "libcudart.so.13",
                "libcudart.so.12",
                "libcudart.so.11.0",
                "/usr/local/cuda/lib64/libcudart.so",
            ] {
                // SAFETY: Standard dynamic library loading for `libcudart.so`.
                if let Ok(lib) = unsafe { libloading::Library::new(name) } {
                    if let Some(f) =
                        load_dyn_sym::<FnCudaMemcpyPeerAsync>(&lib, b"cudaMemcpyPeerAsync\0")
                    {
                        let f2d =
                            load_dyn_sym::<FnCudaMemcpy2DAsync>(&lib, b"cudaMemcpy2DAsync\0");
                        let prio_range = load_dyn_sym::<FnCudaDeviceGetStreamPriorityRange>(
                            &lib,
                            b"cudaDeviceGetStreamPriorityRange\0",
                        );
                        let stream_prio = load_dyn_sym::<FnCudaStreamCreateWithPriority>(
                            &lib,
                            b"cudaStreamCreateWithPriority\0",
                        );
                        return Some(PeerAsyncCudart {
                            memcpy_peer_async: f,
                            memcpy_2d_async: f2d,
                            device_get_stream_priority_range: prio_range,
                            stream_create_with_priority: stream_prio,
                            _lib: lib,
                        });
                    }
                }
            }
            None
        })
        .as_ref()
}

/// Returns `true` when `cudaMemcpyPeerAsync` is dynamically available from `libcudart.so`.
pub fn has_cuda_memcpy_peer_async() -> bool {
    standalone_peer_async_cudart().is_some()
}

/// Returns `true` when `cudaMemcpy2DAsync` is dynamically available from `libcudart.so`.
pub fn has_cuda_memcpy_2d_async() -> bool {
    standalone_peer_async_cudart().is_some_and(|api| api.memcpy_2d_async.is_some())
}

/// Returns `true` when `cudaDeviceGetStreamPriorityRange` and `cudaStreamCreateWithPriority`
/// are dynamically available from `libcudart.so`.
pub fn has_cuda_stream_priority() -> bool {
    standalone_peer_async_cudart().is_some_and(|api| {
        api.device_get_stream_priority_range.is_some() && api.stream_create_with_priority.is_some()
    })
}

/// Create a non-blocking CUDA stream at the active device's highest priority (numerically
/// smallest `greatest_priority` returned by `cudaDeviceGetStreamPriorityRange`) so ultra-short
/// `sm75_p2p_pair_reduce_fp16` (<15 us) immediately preempts MoE Down at the GateUp->Down
/// boundary. Falls back cleanly to `cudaStreamCreateWithFlags(cudaStreamNonBlocking)`.
unsafe fn create_high_priority_comm_stream(
    rt: &CudartApi,
    out_stream: &mut *mut c_void,
    ctx: &str,
) -> Result<()> {
    if let Some(peer_api) = standalone_peer_async_cudart() {
        if let (Some(get_range), Some(create_prio)) = (
            peer_api.device_get_stream_priority_range,
            peer_api.stream_create_with_priority,
        ) {
            let mut least_prio: c_int = 0;
            let mut greatest_prio: c_int = 0;
            if get_range(&mut least_prio, &mut greatest_prio) == CUDA_SUCCESS
                && greatest_prio < least_prio
            {
                let rc = create_prio(out_stream, CUDA_STREAM_NON_BLOCKING, greatest_prio);
                if rc == CUDA_SUCCESS && !(*out_stream).is_null() {
                    return Ok(());
                }
            }
            let _ = rt.clear_last_error();
        }
    }
    *out_stream = std::ptr::null_mut();
    cuda_check(
        (rt.stream_create_with_flags)(out_stream, CUDA_STREAM_NON_BLOCKING),
        ctx,
    )
}

/// Owned high-priority non-blocking CUDA stream created via `cudaStreamCreateWithPriority` at
/// the active device's greatest priority (falling back cleanly to `cudaStreamCreateWithFlags`),
/// synchronizing and destroying safely on [`Drop`]. Works identically in MockCpu mode.
pub struct HighPriorityCudaStream {
    device_id: i32,
    raw: *mut c_void,
    is_real_cuda: bool,
}

// SAFETY: CUDA stream handle is thread-safe under CUDA Runtime API and destroyed on Drop under
// its owning `device_id`.
unsafe impl Send for HighPriorityCudaStream {}
unsafe impl Sync for HighPriorityCudaStream {}

impl std::fmt::Debug for HighPriorityCudaStream {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HighPriorityCudaStream")
            .field("device_id", &self.device_id)
            .field("raw", &self.raw)
            .field("is_real_cuda", &self.is_real_cuda)
            .finish()
    }
}

impl HighPriorityCudaStream {
    pub fn create(runtime: &CudaRuntime, device_id: i32) -> Result<Self> {
        let Some(rt) = runtime.cudart.as_ref() else {
            return Ok(Self {
                device_id,
                raw: std::ptr::null_mut(),
                is_real_cuda: false,
            });
        };
        let _ = standalone_cudart();
        let prev_dev = runtime.current_device().unwrap_or(device_id);
        let mut raw: *mut c_void = std::ptr::null_mut();
        let res = (|| -> Result<()> {
            cuda_check(
                unsafe { (rt.set_device)(device_id) },
                "cudaSetDevice(HighPriorityCudaStream)",
            )?;
            unsafe {
                create_high_priority_comm_stream(
                    rt,
                    &mut raw,
                    "cudaStreamCreateWithPriority(HighPriorityCudaStream)",
                )
            }
        })();
        let _ = unsafe { (rt.set_device)(prev_dev) };
        res?;
        Ok(Self {
            device_id,
            raw,
            is_real_cuda: true,
        })
    }

    #[inline]
    pub fn raw(&self) -> *mut c_void {
        self.raw
    }

    #[inline]
    pub fn device_id(&self) -> i32 {
        self.device_id
    }

    #[inline]
    pub fn is_real_cuda(&self) -> bool {
        self.is_real_cuda
    }

    #[inline]
    pub fn record_event(&self, event: &CudaEvent) -> Result<()> {
        if !self.is_real_cuda {
            return Ok(());
        }
        let rt = standalone_cudart().ok_or_else(|| Sm75Error::Cuda {
            code: -1,
            msg: "libcudart.so unavailable in HighPriorityCudaStream::record_event".to_string(),
        })?;
        unsafe {
            ensure_current_device(rt, self.device_id)?;
            cuda_check(
                (rt.event_record)(event.raw(), self.raw),
                "cudaEventRecord(HighPriorityCudaStream)",
            )
        }
    }

    #[inline]
    pub fn wait_event(&self, event: &CudaEvent) -> Result<()> {
        if !self.is_real_cuda {
            return Ok(());
        }
        let rt = standalone_cudart().ok_or_else(|| Sm75Error::Cuda {
            code: -1,
            msg: "libcudart.so unavailable in HighPriorityCudaStream::wait_event".to_string(),
        })?;
        unsafe {
            ensure_current_device(rt, self.device_id)?;
            cuda_check(
                (rt.stream_wait_event)(self.raw, event.raw(), 0),
                "cudaStreamWaitEvent(HighPriorityCudaStream)",
            )
        }
    }

    #[inline]
    pub fn synchronize(&self) -> Result<()> {
        if !self.is_real_cuda || self.raw.is_null() {
            return Ok(());
        }
        let rt = standalone_cudart().ok_or_else(|| Sm75Error::Cuda {
            code: -1,
            msg: "libcudart.so unavailable in HighPriorityCudaStream::synchronize".to_string(),
        })?;
        unsafe {
            ensure_current_device(rt, self.device_id)?;
            cuda_check(
                (rt.stream_synchronize)(self.raw),
                "cudaStreamSynchronize(HighPriorityCudaStream)",
            )
        }
    }

    /// # Safety
    /// `dst_host` and `src_dev` must be valid for `bytes` bytes (on host and `device_id`'s GPU).
    #[inline]
    pub unsafe fn memcpy_d2h_async(
        &self,
        dst_host: *mut c_void,
        src_dev: *const c_void,
        bytes: usize,
    ) -> Result<()> {
        if bytes == 0 {
            return Ok(());
        }
        if !self.is_real_cuda {
            std::ptr::copy_nonoverlapping(src_dev as *const u8, dst_host as *mut u8, bytes);
            return Ok(());
        }
        let rt = standalone_cudart().ok_or_else(|| Sm75Error::Cuda {
            code: -1,
            msg: "libcudart.so unavailable in HighPriorityCudaStream::memcpy_d2h_async".to_string(),
        })?;
        ensure_current_device(rt, self.device_id)?;
        cuda_check(
            (rt.memcpy_async)(
                dst_host,
                src_dev,
                bytes,
                CUDA_MEMCPY_DEVICE_TO_HOST,
                self.raw,
            ),
            "cudaMemcpyAsync(HighPriorityCudaStream D2H)",
        )
    }

    /// # Safety
    /// `dst_dev` and `src_host` must be valid for `bytes` bytes (on `device_id`'s GPU and host).
    #[inline]
    pub unsafe fn memcpy_h2d_async(
        &self,
        dst_dev: *mut c_void,
        src_host: *const c_void,
        bytes: usize,
    ) -> Result<()> {
        if bytes == 0 {
            return Ok(());
        }
        if !self.is_real_cuda {
            std::ptr::copy_nonoverlapping(src_host as *const u8, dst_dev as *mut u8, bytes);
            return Ok(());
        }
        let rt = standalone_cudart().ok_or_else(|| Sm75Error::Cuda {
            code: -1,
            msg: "libcudart.so unavailable in HighPriorityCudaStream::memcpy_h2d_async".to_string(),
        })?;
        ensure_current_device(rt, self.device_id)?;
        cuda_check(
            (rt.memcpy_async)(
                dst_dev,
                src_host,
                bytes,
                CUDA_MEMCPY_HOST_TO_DEVICE,
                self.raw,
            ),
            "cudaMemcpyAsync(HighPriorityCudaStream H2D)",
        )
    }

    /// # Safety
    /// `dst_dev` and `src_dev` must be valid for `bytes` bytes on `device_id`'s GPU.
    #[inline]
    pub unsafe fn memcpy_d2d_async(
        &self,
        dst_dev: *mut c_void,
        src_dev: *const c_void,
        bytes: usize,
    ) -> Result<()> {
        if bytes == 0 {
            return Ok(());
        }
        if !self.is_real_cuda {
            std::ptr::copy_nonoverlapping(src_dev as *const u8, dst_dev as *mut u8, bytes);
            return Ok(());
        }
        let rt = standalone_cudart().ok_or_else(|| Sm75Error::Cuda {
            code: -1,
            msg: "libcudart.so unavailable in HighPriorityCudaStream::memcpy_d2d_async".to_string(),
        })?;
        ensure_current_device(rt, self.device_id)?;
        cuda_check(
            (rt.memcpy_async)(
                dst_dev,
                src_dev,
                bytes,
                CUDA_MEMCPY_DEVICE_TO_DEVICE,
                self.raw,
            ),
            "cudaMemcpyAsync(HighPriorityCudaStream D2D)",
        )
    }
}

impl Drop for HighPriorityCudaStream {
    fn drop(&mut self) {
        if !self.is_real_cuda || self.raw.is_null() {
            return;
        }
        if let Some(rt) = standalone_cudart() {
            let mut prev_dev: c_int = self.device_id;
            let _ = unsafe { (rt.get_device)(&mut prev_dev) };
            let _ = unsafe { (rt.set_device)(self.device_id) };
            let _ = unsafe { (rt.stream_synchronize)(self.raw) };
            let _ = unsafe { (rt.stream_destroy)(self.raw) };
            let _ = unsafe { (rt.set_device)(prev_dev) };
        }
        self.raw = std::ptr::null_mut();
    }
}

struct C202AotSymbols {
    pair_reduce_fp16: FnSm75P2pPairReduceFp16,
    #[allow(dead_code)]
    pair_copy_fp16: Option<FnSm75P2pPairCopyFp16>,
    dcp2_pair_p2p_lse_fp16_gated: FnSm75Dcp2PairP2pLseFp16Gated,
    ar_quant_fp16_to_int8_g128: Option<FnSm75ArQuantFp16ToInt8G128>,
    ar_dequant_int8_g128_to_fp16: Option<FnSm75ArDequantInt8G128ToFp16>,
    pair_reduce_int8_g128_to_int8_g128: Option<FnSm75P2pPairReduceInt8G128ToInt8G128>,
    #[allow(dead_code)]
    pair_reduce_int8_g128_to_fp16: Option<FnSm75P2pPairReduceInt8G128ToFp16>,
    _lib: libloading::Library,
}

impl C202AotSymbols {
    #[inline]
    fn has_int8_ar_symbols(&self) -> bool {
        self.ar_quant_fp16_to_int8_g128.is_some()
            && self.ar_dequant_int8_g128_to_fp16.is_some()
            && self.pair_reduce_int8_g128_to_int8_g128.is_some()
            && self.pair_reduce_int8_g128_to_fp16.is_some()
    }
}

// SAFETY: Stateless C-ABI CUDA kernel launcher function pointers backed by `_lib`.
unsafe impl Send for C202AotSymbols {}
unsafe impl Sync for C202AotSymbols {}

static C202_AOT_SYMBOLS: OnceLock<Mutex<Option<Arc<C202AotSymbols>>>> = OnceLock::new();

fn try_load_c202_aot_symbols_from_path(path: &Path) -> Option<Arc<C202AotSymbols>> {
    ensure_cuda_module_loading_eager();
    // SAFETY: Standard dynamic library loading for `libvllm_sm75_aot.so`.
    let lib = unsafe { libloading::Library::new(path) }.ok()?;
    let pair_reduce_fp16 =
        load_dyn_sym::<FnSm75P2pPairReduceFp16>(&lib, b"sm75_p2p_pair_reduce_fp16\0")?;
    let pair_copy_fp16 =
        load_dyn_sym::<FnSm75P2pPairCopyFp16>(&lib, b"sm75_p2p_pair_copy_fp16\0");
    let dcp2_pair_p2p_lse_fp16_gated = load_dyn_sym::<FnSm75Dcp2PairP2pLseFp16Gated>(
        &lib,
        b"sm75_dcp2_pair_p2p_lse_fp16_gated\0",
    )?;
    let ar_quant_fp16_to_int8_g128 = load_dyn_sym::<FnSm75ArQuantFp16ToInt8G128>(
        &lib,
        b"sm75_ar_quant_fp16_to_int8_g128\0",
    );
    let ar_dequant_int8_g128_to_fp16 = load_dyn_sym::<FnSm75ArDequantInt8G128ToFp16>(
        &lib,
        b"sm75_ar_dequant_int8_g128_to_fp16\0",
    );
    let pair_reduce_int8_g128_to_int8_g128 =
        load_dyn_sym::<FnSm75P2pPairReduceInt8G128ToInt8G128>(
            &lib,
            b"sm75_p2p_pair_reduce_int8_g128_to_int8_g128\0",
        );
    let pair_reduce_int8_g128_to_fp16 = load_dyn_sym::<FnSm75P2pPairReduceInt8G128ToFp16>(
        &lib,
        b"sm75_p2p_pair_reduce_int8_g128_to_fp16\0",
    );
    Some(Arc::new(C202AotSymbols {
        pair_reduce_fp16,
        pair_copy_fp16,
        dcp2_pair_p2p_lse_fp16_gated,
        ar_quant_fp16_to_int8_g128,
        ar_dequant_int8_g128_to_fp16,
        pair_reduce_int8_g128_to_int8_g128,
        pair_reduce_int8_g128_to_fp16,
        _lib: lib,
    }))
}

/// Explicitly resolve and cache the Contract `C-202` AOT symbols (`sm75_p2p_pair_reduce_fp16`,
/// `sm75_p2p_pair_copy_fp16`, `sm75_dcp2_pair_p2p_lse_fp16_gated`) and optional Pillar-A INT8 AR
/// AOT symbols (`sm75_ar_quant_fp16_to_int8_g128`, `sm75_ar_dequant_int8_g128_to_fp16`,
/// `sm75_p2p_pair_reduce_int8_g128_to_int8_g128`, `sm75_p2p_pair_reduce_int8_g128_to_fp16`)
/// from `path`.
pub fn init_c202_aot_symbols_from_path(path: &Path) -> bool {
    let cell = C202_AOT_SYMBOLS.get_or_init(|| Mutex::new(None));
    let mut guard = cell.lock();
    if guard.is_some() {
        return true;
    }
    if let Some(syms) = try_load_c202_aot_symbols_from_path(path) {
        *guard = Some(syms);
        return true;
    }
    false
}

fn get_or_load_c202_aot_symbols() -> Option<Arc<C202AotSymbols>> {
    let cell = C202_AOT_SYMBOLS.get_or_init(|| Mutex::new(None));
    let mut guard = cell.lock();
    if let Some(ref existing) = *guard {
        return Some(Arc::clone(existing));
    }
    for cand in Sm75AotLibrary::search_candidates() {
        if let Some(syms) = try_load_c202_aot_symbols_from_path(&cand) {
            *guard = Some(Arc::clone(&syms));
            return Some(syms);
        }
    }
    None
}

/// Returns `true` when the Contract `C-202` AOT kernels are resolvable from `libvllm_sm75_aot.so`.
pub fn has_c202_aot_symbols() -> bool {
    get_or_load_c202_aot_symbols().is_some()
}

/// Returns `true` when all 4 Pillar-A INT8 Group-128 Prefill AR AOT kernels are resolvable from
/// `libvllm_sm75_aot.so` (`sm75_ar_quant_fp16_to_int8_g128`, `sm75_ar_dequant_int8_g128_to_fp16`,
/// `sm75_p2p_pair_reduce_int8_g128_to_int8_g128`, `sm75_p2p_pair_reduce_int8_g128_to_fp16`).
pub fn has_p2p_int8_ar_aot_symbols() -> bool {
    get_or_load_c202_aot_symbols().is_some_and(|s| s.has_int8_ar_symbols())
}

/// Lock-free fast-path + Condvar slow-path epoch gate for CPU-side `cudaEventRecord` ->
/// `cudaStreamWaitEvent` happens-before ordering (NEVER waits on GPU completion; zero busy burn
/// when descheduled).
#[repr(align(64))]
struct EventEpochGate {
    epoch: AtomicU64,
    waiters: AtomicU32,
    mu: StdMutex<()>,
    cv: Condvar,
}

impl EventEpochGate {
    fn new() -> Self {
        Self {
            epoch: AtomicU64::new(0),
            waiters: AtomicU32::new(0),
            mu: StdMutex::new(()),
            cv: Condvar::new(),
        }
    }

    #[inline]
    fn publish(&self, ep: u64) {
        self.epoch.store(ep, Ordering::SeqCst);
        if self.waiters.load(Ordering::SeqCst) > 0 {
            let _guard = self.mu.lock().unwrap_or_else(|e| e.into_inner());
            self.cv.notify_all();
        }
    }

    #[inline]
    fn notify_all(&self) {
        let _guard = self.mu.lock().unwrap_or_else(|e| e.into_inner());
        self.cv.notify_all();
    }

    #[inline]
    fn wait_abortable(&self, target: u64, faulted: &AtomicBool, ctx: &str) -> Result<()> {
        if target == 0 || self.epoch.load(Ordering::Acquire) >= target {
            return Ok(());
        }
        if faulted.load(Ordering::Acquire) {
            return Err(Sm75Error::Cuda {
                code: -1,
                msg: format!("EventEpochGate aborted by peer fault on {ctx}"),
            });
        }
        for _ in 0..256 {
            std::hint::spin_loop();
            if self.epoch.load(Ordering::Acquire) >= target {
                return Ok(());
            }
            if faulted.load(Ordering::Relaxed) {
                return Err(Sm75Error::Cuda {
                    code: -1,
                    msg: format!("EventEpochGate aborted by peer fault on {ctx}"),
                });
            }
        }
        let mut guard = self.mu.lock().unwrap_or_else(|e| e.into_inner());
        self.waiters.fetch_add(1, Ordering::SeqCst);
        let res = loop {
            if self.epoch.load(Ordering::SeqCst) >= target {
                break Ok(());
            }
            if faulted.load(Ordering::SeqCst) {
                break Err(Sm75Error::Cuda {
                    code: -1,
                    msg: format!("EventEpochGate aborted by peer fault on {ctx}"),
                });
            }
            let (g, _) = self
                .cv
                .wait_timeout(guard, Duration::from_millis(1))
                .unwrap_or_else(|e| e.into_inner());
            guard = g;
        };
        self.waiters.fetch_sub(1, Ordering::SeqCst);
        res
    }

    #[allow(dead_code)]
    #[inline]
    fn wait(&self, target: u64) {
        if target == 0 || self.epoch.load(Ordering::Acquire) >= target {
            return;
        }
        for _ in 0..256 {
            std::hint::spin_loop();
            if self.epoch.load(Ordering::Acquire) >= target {
                return;
            }
        }
        let mut guard = self.mu.lock().unwrap_or_else(|e| e.into_inner());
        self.waiters.fetch_add(1, Ordering::SeqCst);
        while self.epoch.load(Ordering::SeqCst) < target {
            guard = self.cv.wait(guard).unwrap_or_else(|e| e.into_inner());
        }
        self.waiters.fetch_sub(1, Ordering::SeqCst);
    }
}

struct OwnedDeviceBytes {
    device_id: i32,
    ptr: *mut c_void,
    #[allow(dead_code)]
    cap_bytes: usize,
    _mock_backing: Option<AlignedHostAlloc>,
    is_real_cuda: bool,
}

// SAFETY: Owned GPU allocation (or aligned host buffer in MockCpu) accessed across streams/threads
// strictly under event/epoch synchronization.
unsafe impl Send for OwnedDeviceBytes {}
unsafe impl Sync for OwnedDeviceBytes {}

impl OwnedDeviceBytes {
    fn allocate(runtime: &CudaRuntime, device_id: i32, bytes: usize) -> Result<Self> {
        let cap_bytes = bytes.max(256);
        if let Some(rt) = runtime.cudart.as_ref() {
            let _ = standalone_cudart();
            let prev_dev = runtime.current_device().unwrap_or(device_id);
            let mut ptr: *mut c_void = std::ptr::null_mut();
            let alloc_res = (|| -> Result<()> {
                cuda_check(unsafe { (rt.set_device)(device_id) }, "cudaSetDevice(OwnedDeviceBytes)")?;
                cuda_check(unsafe { (rt.malloc)(&mut ptr, cap_bytes) }, "cudaMalloc(OwnedDeviceBytes)")?;
                if ptr.is_null() {
                    return Err(Sm75Error::Cuda {
                        code: 2,
                        msg: format!("cudaMalloc returned null for {cap_bytes} B on GPU {device_id}"),
                    });
                }
                Ok(())
            })();
            let _ = unsafe { (rt.set_device)(prev_dev) };
            alloc_res?;
            Ok(Self {
                device_id,
                ptr,
                cap_bytes,
                _mock_backing: None,
                is_real_cuda: true,
            })
        } else {
            let backing = AlignedHostAlloc::new_zeroed(cap_bytes, HOST_BUFFER_ALIGNMENT)?;
            let ptr = backing.as_mut_ptr() as *mut c_void;
            Ok(Self {
                device_id,
                ptr,
                cap_bytes,
                _mock_backing: Some(backing),
                is_real_cuda: false,
            })
        }
    }

    fn allocate_standalone(is_real_cuda: bool, device_id: i32, bytes: usize) -> Result<Self> {
        let cap_bytes = bytes.max(256);
        if is_real_cuda {
            let rt = standalone_cudart().ok_or_else(|| Sm75Error::Cuda {
                code: -1,
                msg: "libcudart.so unavailable in OwnedDeviceBytes::allocate_standalone"
                    .to_string(),
            })?;
            let mut prev_dev: c_int = device_id;
            let _ = unsafe { (rt.get_device)(&mut prev_dev) };
            let mut ptr: *mut c_void = std::ptr::null_mut();
            let alloc_res = (|| -> Result<()> {
                cuda_check(
                    unsafe { (rt.set_device)(device_id) },
                    "cudaSetDevice(OwnedDeviceBytes::standalone)",
                )?;
                cuda_check(
                    unsafe { (rt.malloc)(&mut ptr, cap_bytes) },
                    "cudaMalloc(OwnedDeviceBytes::standalone)",
                )?;
                if ptr.is_null() {
                    return Err(Sm75Error::Cuda {
                        code: 2,
                        msg: format!(
                            "cudaMalloc returned null for {cap_bytes} B on GPU {device_id}"
                        ),
                    });
                }
                Ok(())
            })();
            let _ = unsafe { (rt.set_device)(prev_dev) };
            alloc_res?;
            Ok(Self {
                device_id,
                ptr,
                cap_bytes,
                _mock_backing: None,
                is_real_cuda: true,
            })
        } else {
            let backing = AlignedHostAlloc::new_zeroed(cap_bytes, HOST_BUFFER_ALIGNMENT)?;
            let ptr = backing.as_mut_ptr() as *mut c_void;
            Ok(Self {
                device_id,
                ptr,
                cap_bytes,
                _mock_backing: Some(backing),
                is_real_cuda: false,
            })
        }
    }

    #[inline]
    fn as_mut_void(&self) -> *mut c_void {
        self.ptr
    }

    #[inline]
    fn as_const_void(&self) -> *const c_void {
        self.ptr as *const c_void
    }
}

impl Drop for OwnedDeviceBytes {
    fn drop(&mut self) {
        if self.is_real_cuda && !self.ptr.is_null() {
            if let Some(rt) = standalone_cudart() {
                let mut prev_dev: c_int = self.device_id;
                let _ = unsafe { (rt.get_device)(&mut prev_dev) };
                let _ = unsafe { (rt.set_device)(self.device_id) };
                let _ = unsafe { (rt.free)(self.ptr) };
                let _ = unsafe { (rt.set_device)(prev_dev) };
            }
            self.ptr = std::ptr::null_mut();
        }
    }
}

#[inline]
unsafe fn ensure_current_device(rt: &CudartApi, device_id: i32) -> Result<()> {
    let mut cur: c_int = -1;
    if (rt.get_device)(&mut cur) == CUDA_SUCCESS && cur == device_id {
        return Ok(());
    }
    cuda_check((rt.set_device)(device_id), "cudaSetDevice")
}

unsafe fn enable_peer_access_pair(rt: &CudartApi, src_dev: i32, dst_dev: i32) -> Result<()> {
    if src_dev == dst_dev {
        return Ok(());
    }
    let mut can: c_int = 0;
    cuda_check(
        (rt.device_can_access_peer)(&mut can, src_dev, dst_dev),
        "cudaDeviceCanAccessPeer",
    )?;
    if can == 0 {
        return Err(Sm75Error::Cuda {
            code: -1,
            msg: format!("P2P peer access unavailable between GPU {src_dev} and GPU {dst_dev}"),
        });
    }
    let mut prev_dev: c_int = src_dev;
    let _ = (rt.get_device)(&mut prev_dev);
    let res = (|| -> Result<()> {
        cuda_check((rt.set_device)(src_dev), "cudaSetDevice(enable_peer)")?;
        let rc = (rt.device_enable_peer_access)(dst_dev, 0);
        if rc == CUDA_SUCCESS {
            Ok(())
        } else if rc == CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED {
            let _ = rt.clear_last_error();
            Ok(())
        } else {
            let _ = rt.clear_last_error();
            Err(Sm75Error::Cuda {
                code: rc,
                msg: format!(
                    "cudaDeviceEnablePeerAccess(src={src_dev}, dst={dst_dev}) failed: {rc}"
                ),
            })
        }
    })();
    let _ = (rt.set_device)(prev_dev);
    res
}

#[inline]
unsafe fn cuda_memcpy_peer_async_checked(
    dst: *mut c_void,
    dst_dev: i32,
    src: *const c_void,
    src_dev: i32,
    bytes: usize,
    stream: *mut c_void,
    is_real_cuda: bool,
) -> Result<()> {
    if bytes == 0 {
        return Ok(());
    }
    if is_real_cuda {
        let peer_api = standalone_peer_async_cudart().ok_or_else(|| Sm75Error::Cuda {
            code: -1,
            msg: "cudaMemcpyPeerAsync unavailable in libcudart.so".to_string(),
        })?;
        cuda_check(
            (peer_api.memcpy_peer_async)(dst, dst_dev, src, src_dev, bytes, stream),
            "cudaMemcpyPeerAsync",
        )
    } else {
        std::ptr::copy_nonoverlapping(src as *const u8, dst as *mut u8, bytes);
        Ok(())
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
unsafe fn cuda_memcpy_2d_d2d_async_checked(
    dst: *mut c_void,
    dpitch: usize,
    src: *const c_void,
    spitch: usize,
    width_bytes: usize,
    height_rows: usize,
    stream: *mut c_void,
    is_real_cuda: bool,
) -> Result<()> {
    if width_bytes == 0 || height_rows == 0 {
        return Ok(());
    }
    if width_bytes > spitch || width_bytes > dpitch {
        return Err(Sm75Error::InvalidConfig(format!(
            "cudaMemcpy2DAsync invalid pitch: width={width_bytes}, spitch={spitch}, dpitch={dpitch}"
        )));
    }
    if is_real_cuda {
        let f2d = standalone_peer_async_cudart()
            .and_then(|api| api.memcpy_2d_async)
            .ok_or_else(|| Sm75Error::Cuda {
                code: -1,
                msg: "cudaMemcpy2DAsync unavailable in libcudart.so".to_string(),
            })?;
        cuda_check(
            f2d(
                dst,
                dpitch,
                src,
                spitch,
                width_bytes,
                height_rows,
                CUDA_MEMCPY_DEVICE_TO_DEVICE,
                stream,
            ),
            "cudaMemcpy2DAsync(D2D)",
        )
    } else {
        for row in 0..height_rows {
            std::ptr::copy_nonoverlapping(
                (src as *const u8).add(row * spitch),
                (dst as *mut u8).add(row * dpitch),
                width_bytes,
            );
        }
        Ok(())
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
unsafe fn cuda_memcpy_2d_d2h_async_checked(
    dst_host: *mut c_void,
    dpitch: usize,
    src_dev: *const c_void,
    spitch: usize,
    width_bytes: usize,
    height_rows: usize,
    stream: *mut c_void,
    is_real_cuda: bool,
) -> Result<()> {
    if width_bytes == 0 || height_rows == 0 {
        return Ok(());
    }
    if width_bytes > spitch || width_bytes > dpitch {
        return Err(Sm75Error::InvalidConfig(format!(
            "cudaMemcpy2DAsync(D2H) invalid pitch: width={width_bytes}, spitch={spitch}, dpitch={dpitch}"
        )));
    }
    if is_real_cuda {
        let f2d = standalone_peer_async_cudart()
            .and_then(|api| api.memcpy_2d_async)
            .ok_or_else(|| Sm75Error::Cuda {
                code: -1,
                msg: "cudaMemcpy2DAsync unavailable in libcudart.so".to_string(),
            })?;
        cuda_check(
            f2d(
                dst_host,
                dpitch,
                src_dev,
                spitch,
                width_bytes,
                height_rows,
                CUDA_MEMCPY_DEVICE_TO_HOST,
                stream,
            ),
            "cudaMemcpy2DAsync(D2H)",
        )
    } else {
        for row in 0..height_rows {
            std::ptr::copy_nonoverlapping(
                (src_dev as *const u8).add(row * spitch),
                (dst_host as *mut u8).add(row * dpitch),
                width_bytes,
            );
        }
        Ok(())
    }
}

#[inline]
fn combine_lse_f32_pair(m0: f32, s0: f32, m1: f32, s1: f32) -> (f32, f32) {
    let v0 = s0 > 0.0 && m0.is_finite() && m0 > -1.0e30;
    let v1 = s1 > 0.0 && m1.is_finite() && m1 > -1.0e30;
    if v0 && v1 {
        let mx = m0.max(m1);
        let s = s0 * (m0 - mx).exp2() + s1 * (m1 - mx).exp2();
        (mx, s)
    } else if v0 {
        (m0, s0)
    } else if v1 {
        (m1, s1)
    } else {
        (-1.0e38, 0.0)
    }
}

#[inline]
fn dcp_recv_slot(receiver: usize, sender: usize) -> usize {
    if sender < receiver {
        sender
    } else {
        sender - 1
    }
}

#[inline]
unsafe fn call_pair_reduce_fp16(
    aot_opt: Option<&C202AotSymbols>,
    dst_fp16: *mut c_void,
    src_fp16: *const c_void,
    count: usize,
    stream: *mut c_void,
    is_real_cuda: bool,
) -> Result<()> {
    if count == 0 {
        return Ok(());
    }
    if is_real_cuda {
        let aot = aot_opt.ok_or_else(|| Sm75Error::Cuda {
            code: -2,
            msg: "C-202 AOT symbol sm75_p2p_pair_reduce_fp16 unavailable".to_string(),
        })?;
        let st = (aot.pair_reduce_fp16)(dst_fp16, src_fp16, count as i64, stream);
        if st != SM75_OK {
            return Err(Sm75Error::AotKernel {
                status: st,
                op: "sm75_p2p_pair_reduce_fp16",
            });
        }
        Ok(())
    } else {
        let inputs = [dst_fp16 as *const u16, src_fp16 as *const u16];
        dispatch_reduce_f16_balanced(&inputs, dst_fp16 as *mut u16, 0, count);
        Ok(())
    }
}

#[inline]
unsafe fn call_ar_quant_fp16_to_int8_g128(
    aot_opt: Option<&C202AotSymbols>,
    in_fp16: *const c_void,
    out_packed: *mut c_void,
    num_elems: usize,
    stream: *mut c_void,
    is_real_cuda: bool,
) -> Result<()> {
    if num_elems == 0 {
        return Ok(());
    }
    if is_real_cuda {
        let f = aot_opt
            .and_then(|s| s.ar_quant_fp16_to_int8_g128)
            .ok_or_else(|| Sm75Error::Cuda {
                code: -2,
                msg: "Pillar-A AOT symbol sm75_ar_quant_fp16_to_int8_g128 unavailable".to_string(),
            })?;
        let st = f(in_fp16, out_packed, num_elems as i64, stream);
        if st != SM75_OK {
            return Err(Sm75Error::AotKernel {
                status: st,
                op: "sm75_ar_quant_fp16_to_int8_g128",
            });
        }
        Ok(())
    } else {
        cpu_ar_quant_fp16_to_int8_g128(in_fp16 as *const u16, out_packed as *mut u8, num_elems);
        Ok(())
    }
}

#[inline]
unsafe fn call_ar_dequant_int8_g128_to_fp16(
    aot_opt: Option<&C202AotSymbols>,
    in_packed: *const c_void,
    out_fp16: *mut c_void,
    num_elems: usize,
    stream: *mut c_void,
    is_real_cuda: bool,
) -> Result<()> {
    if num_elems == 0 {
        return Ok(());
    }
    if is_real_cuda {
        let f = aot_opt
            .and_then(|s| s.ar_dequant_int8_g128_to_fp16)
            .ok_or_else(|| Sm75Error::Cuda {
                code: -2,
                msg: "Pillar-A AOT symbol sm75_ar_dequant_int8_g128_to_fp16 unavailable"
                    .to_string(),
            })?;
        let st = f(in_packed, out_fp16, num_elems as i64, stream);
        if st != SM75_OK {
            return Err(Sm75Error::AotKernel {
                status: st,
                op: "sm75_ar_dequant_int8_g128_to_fp16",
            });
        }
        Ok(())
    } else {
        cpu_ar_dequant_int8_g128_to_fp16(in_packed as *const u8, out_fp16 as *mut u16, num_elems);
        Ok(())
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
unsafe fn call_pair_reduce_int8_g128_to_int8(
    aot_opt: Option<&C202AotSymbols>,
    local_a_packed: *const c_void,
    peer_b_packed: *const c_void,
    out_packed: *mut c_void,
    num_elems: usize,
    stream: *mut c_void,
    is_real_cuda: bool,
) -> Result<()> {
    if num_elems == 0 {
        return Ok(());
    }
    if is_real_cuda {
        let f = aot_opt
            .and_then(|s| s.pair_reduce_int8_g128_to_int8_g128)
            .ok_or_else(|| Sm75Error::Cuda {
                code: -2,
                msg: "Pillar-A AOT symbol sm75_p2p_pair_reduce_int8_g128_to_int8_g128 unavailable"
                    .to_string(),
            })?;
        let st = f(
            local_a_packed,
            peer_b_packed,
            out_packed,
            num_elems as i64,
            stream,
        );
        if st != SM75_OK {
            return Err(Sm75Error::AotKernel {
                status: st,
                op: "sm75_p2p_pair_reduce_int8_g128_to_int8_g128",
            });
        }
        Ok(())
    } else {
        cpu_pair_reduce_int8_g128_to_int8_g128(
            local_a_packed as *const u8,
            peer_b_packed as *const u8,
            out_packed as *mut u8,
            num_elems,
        );
        Ok(())
    }
}

#[allow(dead_code)]
#[inline]
#[allow(clippy::too_many_arguments)]
unsafe fn call_pair_reduce_int8_g128_to_fp16(
    aot_opt: Option<&C202AotSymbols>,
    local_a_packed: *const c_void,
    peer_b_packed: *const c_void,
    out_fp16: *mut c_void,
    num_elems: usize,
    stream: *mut c_void,
    is_real_cuda: bool,
) -> Result<()> {
    if num_elems == 0 {
        return Ok(());
    }
    if is_real_cuda {
        let f = aot_opt
            .and_then(|s| s.pair_reduce_int8_g128_to_fp16)
            .ok_or_else(|| Sm75Error::Cuda {
                code: -2,
                msg: "Pillar-A AOT symbol sm75_p2p_pair_reduce_int8_g128_to_fp16 unavailable"
                    .to_string(),
            })?;
        let st = f(
            local_a_packed,
            peer_b_packed,
            out_fp16,
            num_elems as i64,
            stream,
        );
        if st != SM75_OK {
            return Err(Sm75Error::AotKernel {
                status: st,
                op: "sm75_p2p_pair_reduce_int8_g128_to_fp16",
            });
        }
        Ok(())
    } else {
        cpu_pair_reduce_int8_g128_to_fp16(
            local_a_packed as *const u8,
            peer_b_packed as *const u8,
            out_fp16 as *mut u16,
            num_elems,
        );
        Ok(())
    }
}

#[allow(clippy::too_many_arguments)]
unsafe fn cpu_dcp2_pair_lse_fp16_gated(
    local_o_fp16: *const u16,
    local_lse_f32_2: *const f32,
    peer_o_fp16: *const u16,
    peer_lse_f32_2: *const f32,
    gate_fp16: *const u16,
    out_fp16: *mut u16,
    num_queries: usize,
    num_q_heads: usize,
    head_dim: usize,
    group_offset: usize,
    out_heads: usize,
) {
    let has_gate = !gate_fp16.is_null();
    for row in 0..num_queries {
        for h_local in 0..out_heads {
            let h_global = group_offset + h_local;
            let lo = (row * num_q_heads + h_global) * 2;
            let m0 = *local_lse_f32_2.add(lo);
            let s0 = *local_lse_f32_2.add(lo + 1);
            let m1 = *peer_lse_f32_2.add(lo);
            let s1 = *peer_lse_f32_2.add(lo + 1);
            let v0 = s0 > 0.0 && m0.is_finite() && m0 > -1.0e30;
            let v1 = s1 > 0.0 && m1.is_finite() && m1 > -1.0e30;
            let (wl, wr) = if v0 && v1 {
                let mx = m0.max(m1);
                let a0 = s0 * (m0 - mx).exp2();
                let a1 = s1 * (m1 - mx).exp2();
                let dn = a0 + a1;
                if dn > 0.0 {
                    (a0 / dn, a1 / dn)
                } else {
                    (0.0, 0.0)
                }
            } else if v0 {
                (1.0, 0.0)
            } else if v1 {
                (0.0, 1.0)
            } else {
                (0.0, 0.0)
            };
            let ib = (row * num_q_heads + h_global) * head_dim;
            let ob = (row * out_heads + h_local) * head_dim;
            for d in 0..head_dim {
                let a = if wl > 0.0 {
                    f16_bits_to_f32_exact(*local_o_fp16.add(ib + d))
                } else {
                    0.0
                };
                let b = if wr > 0.0 {
                    f16_bits_to_f32_exact(*peer_o_fp16.add(ib + d))
                } else {
                    0.0
                };
                let mut y = wl.mul_add(a, wr * b);
                if has_gate {
                    let g = f16_bits_to_f32_exact(*gate_fp16.add(ob + d));
                    y /= 1.0 + (-g * std::f32::consts::LOG2_E).exp2();
                }
                *out_fp16.add(ob + d) = f32_to_f16_bits_rne(y);
            }
        }
    }
}

/// Public MockCpu reference implementation of `sm75_dcp2_pair_p2p_lse_fp16_gated` for exact
/// offline parity verification of head-split DCP2 merge stages.
///
/// # Safety
/// All non-null pointers must be valid host memory for the specified tensor dimensions.
#[allow(clippy::too_many_arguments)]
pub unsafe fn dcp2_pair_lse_fp16_gated_cpu_ref(
    local_o_fp16: *const c_void,
    local_lse_f32_2: *const f32,
    peer_o_fp16: *const c_void,
    peer_lse_f32_2: *const f32,
    gate_fp16: *const c_void,
    out_fp16: *mut c_void,
    num_queries: usize,
    num_q_heads: usize,
    head_dim: usize,
    group_offset: usize,
    out_heads: usize,
) {
    cpu_dcp2_pair_lse_fp16_gated(
        local_o_fp16 as *const u16,
        local_lse_f32_2,
        peer_o_fp16 as *const u16,
        peer_lse_f32_2,
        gate_fp16 as *const u16,
        out_fp16 as *mut u16,
        num_queries,
        num_q_heads,
        head_dim,
        group_offset,
        out_heads,
    );
}

#[inline]
#[allow(clippy::too_many_arguments)]
unsafe fn call_dcp2_pair_p2p_lse_fp16_gated(
    aot_opt: Option<&C202AotSymbols>,
    local_o_fp16: *const c_void,
    local_lse_f32_2: *const f32,
    peer_o_fp16: *const c_void,
    peer_lse_f32_2: *const f32,
    gate_fp16: *const c_void,
    out_fp16: *mut c_void,
    num_queries: usize,
    num_q_heads: usize,
    head_dim: usize,
    group_offset: usize,
    group_count: usize,
    stream: *mut c_void,
    is_real_cuda: bool,
) -> Result<()> {
    if num_queries == 0 {
        return Ok(());
    }
    if is_real_cuda {
        let aot = aot_opt.ok_or_else(|| Sm75Error::Cuda {
            code: -2,
            msg: "C-202 AOT symbol sm75_dcp2_pair_p2p_lse_fp16_gated unavailable".to_string(),
        })?;
        let st = (aot.dcp2_pair_p2p_lse_fp16_gated)(
            local_o_fp16,
            local_lse_f32_2,
            peer_o_fp16,
            peer_lse_f32_2,
            gate_fp16,
            out_fp16,
            num_queries as i32,
            num_q_heads as i32,
            head_dim as i32,
            group_offset as i32,
            group_count as i32,
            stream,
        );
        if st != SM75_OK {
            return Err(Sm75Error::AotKernel {
                status: st,
                op: "sm75_dcp2_pair_p2p_lse_fp16_gated",
            });
        }
        Ok(())
    } else {
        cpu_dcp2_pair_lse_fp16_gated(
            local_o_fp16 as *const u16,
            local_lse_f32_2,
            peer_o_fp16 as *const u16,
            peer_lse_f32_2,
            gate_fp16 as *const u16,
            out_fp16 as *mut u16,
            num_queries,
            num_q_heads,
            head_dim,
            group_offset,
            group_count,
        );
        Ok(())
    }
}

#[inline]
fn compute_butterfly_half_split(total_elems: usize) -> (usize, usize) {
    if total_elems == 0 {
        return (0, 0);
    }
    let half0 = if total_elems >= 16 {
        (((total_elems / 2) + 7) & !7usize).min(total_elems)
    } else {
        total_elems / 2
    };
    (half0, total_elems - half0)
}

#[inline]
fn compute_butterfly_half_split_aligned128(total_elems: usize) -> (usize, usize) {
    if total_elems == 0 {
        return (0, 0);
    }
    let half0 = (((total_elems / 2) + 64) & !127usize).min(total_elems);
    (half0, total_elems - half0)
}

/// Full lossless FP16+FP32 Prefill AllReduce route policy (Contract `C-202` / `C-702`),
/// explicitly distinguishing `"nccl"` (`NcclFp16`), `"host_pinned_pipelined"`, and `TP=1`
/// zero-alloc `"none"` alongside C-202 2-MB P2P/async routes.
/// Strictly 100% lossless FP16+FP32 — zero INT8/FP8 compression.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PrefillArRoutePolicy {
    /// Auto-select based on PCIe topology (10 ms probe on Switch full-mesh, pipelined on non-Switch).
    Auto,
    /// `TP=1` single-GPU zero-allocation bypass (no collective needed).
    None,
    /// 3-step `cudaMemcpyPeerAsync` CE-DMA Butterfly AllReduce.
    DirectP2pButterfly,
    /// 2-level Pair-P2P CE-DMA + 0.5x HostPinned cross-pair swap.
    HierP2pHostPinned,
    /// Async 2-4 coarse-chunk HostPinned 2-MB Full AR worker (`AsyncCoarseAr2MbWorker`).
    HostPinnedAsyncCoarse,
    /// 16-chunk AVX-512F/AVX2+F16C streaming pipelined HostPinned AllReduce.
    HostPinnedPipelined,
    /// Explicit lossless NCCL FP16 AllReduce (bypasses all custom P2P/HostPinned collectives).
    NcclFp16,
}

impl PrefillArRoutePolicy {
    /// Parse an optional `SM75_PREFILL_AR_ROUTE` / CLI tuning value without silently collapsing
    /// `"nccl"`, `"host_pinned_pipelined"`, or `"none"` into [`Self::Auto`].
    pub fn parse_env_value(raw: Option<&str>) -> Self {
        match raw.map(str::trim).map(str::to_ascii_lowercase).as_deref() {
            Some("nccl" | "nccl_fp16" | "nccl-fp16") => Self::NcclFp16,
            Some("none" | "off" | "disabled") => Self::None,
            Some("p2p" | "direct_p2p" | "direct-p2p" | "direct" | "butterfly" | "ce_butterfly") => {
                Self::DirectP2pButterfly
            }
            Some("hier_p2p" | "hier-p2p" | "hier" | "pair_p2p" | "pair-p2p") => {
                Self::HierP2pHostPinned
            }
            Some(
                "host"
                | "host_pinned_async"
                | "host-pinned-async"
                | "host_pinned"
                | "pinned_async"
                | "async_coarse",
            ) => Self::HostPinnedAsyncCoarse,
            Some(
                "host_pinned_pipelined"
                | "host-pinned-pipelined"
                | "host_pinned_pipe"
                | "pipelined",
            ) => Self::HostPinnedPipelined,
            _ => Self::Auto,
        }
    }

    /// Read `SM75_PREFILL_AR_ROUTE` from the process environment.
    pub fn from_env() -> Self {
        let raw = std::env::var("SM75_PREFILL_AR_ROUTE").ok();
        Self::parse_env_value(raw.as_deref())
    }

    /// Parse a canonical `sm75_core::tuning::PrefillArRouteMode` string.
    pub fn from_tuning_str(raw: &str) -> Self {
        Self::parse_env_value(Some(raw))
    }

    /// Collapse cleanly to [`Self::None`] (zero-alloc) whenever `world_size <= 1`.
    #[inline]
    pub fn for_world_size(self, world_size: usize) -> Self {
        if world_size <= 1 {
            Self::None
        } else {
            self
        }
    }

    /// Convert to a C-202 2-MB backend route, returning `None` when NCCL, `HostPinnedPipelined`,
    /// or `None` (`TP=1`) is requested so C-202 P2P buffers are NOT allocated.
    #[inline]
    pub fn to_c202_route(self) -> Option<PrefillArRoute> {
        match self {
            Self::Auto => Some(PrefillArRoute::Auto),
            Self::DirectP2pButterfly => Some(PrefillArRoute::DirectP2pButterfly),
            Self::HierP2pHostPinned => Some(PrefillArRoute::HierP2pHostPinned),
            Self::HostPinnedAsyncCoarse => Some(PrefillArRoute::HostPinnedAsyncCoarse),
            Self::None | Self::HostPinnedPipelined | Self::NcclFp16 => None,
        }
    }

    #[inline]
    pub fn uses_nccl(self) -> bool {
        matches!(self, Self::NcclFp16)
    }

    #[inline]
    pub fn is_noop(self) -> bool {
        matches!(self, Self::None)
    }

    #[inline]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::None => "none",
            Self::DirectP2pButterfly => "direct_p2p",
            Self::HierP2pHostPinned => "hier_p2p",
            Self::HostPinnedAsyncCoarse => "host_pinned_async",
            Self::HostPinnedPipelined => "host_pinned_pipelined",
            Self::NcclFp16 => "nccl",
        }
    }
}

/// Lossless FP16+FP32 C-202 Prefill AllReduce backend route (Contract `C-202`).
///
/// For full policy resolution including explicit `"nccl"` (`NcclFp16`), `"host_pinned_pipelined"`,
/// and `TP=1` `"none"`, prefer [`PrefillArRoutePolicy`] or [`Self::from_tuning_str`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PrefillArRoute {
    /// Run a 10 ms startup empirical micro-probe to pick the fastest lossless route for this host.
    Auto,
    /// 3-step `cudaMemcpyPeerAsync` CE-DMA Butterfly AllReduce (0 DDR4, 0 CPU sync, 100% overlap).
    DirectP2pButterfly,
    /// 2-level Pair-P2P CE-DMA (`0<->1` & `2<->3`) + 0.5× HostPinned cross-pair swap (`0<->2` & `1<->3`).
    HierP2pHostPinned,
    /// Async 2–4 coarse-chunk HostPinned 2-MB Full AR worker (`AsyncCoarseAr2MbWorker`).
    HostPinnedAsyncCoarse,
}

impl PrefillArRoute {
    /// Parse an optional `SM75_PREFILL_AR_ROUTE` value into a C-202 route, explicitly returning
    /// `None` when `"nccl"`, `"host_pinned_pipelined"`, or `"none"` is requested (never silently
    /// collapsing `"nccl"` into `Auto`!).
    pub fn parse_optional_env_value(raw: Option<&str>) -> Option<Self> {
        PrefillArRoutePolicy::parse_env_value(raw).to_c202_route()
    }

    /// Parse a canonical tuning string into an optional C-202 route (`None` for `"nccl"` /
    /// `"host_pinned_pipelined"` / `"none"`).
    pub fn from_tuning_str(raw: &str) -> Option<Self> {
        Self::parse_optional_env_value(Some(raw))
    }

    /// Returns `true` iff `raw` explicitly requests lossless NCCL FP16 (`"nccl"`).
    #[inline]
    pub fn is_nccl_requested(raw: Option<&str>) -> bool {
        PrefillArRoutePolicy::parse_env_value(raw).uses_nccl()
    }

    /// Returns `true` iff `SM75_PREFILL_AR_ROUTE` in the process environment requests `"nccl"`.
    #[inline]
    pub fn is_nccl_env() -> bool {
        let raw = std::env::var("SM75_PREFILL_AR_ROUTE").ok();
        Self::is_nccl_requested(raw.as_deref())
    }

    /// Parse an optional `SM75_PREFILL_AR_ROUTE` value into a C-202 [`PrefillArRoute`].
    /// Accepts lossless aliases (`"p2p"`, `"host"`); when `"nccl"` is passed, use
    /// [`PrefillArRoutePolicy::parse_env_value`] / [`Self::from_tuning_str`] to observe
    /// `NcclFp16` explicitly.
    pub fn parse_env_value(raw: Option<&str>) -> Self {
        match PrefillArRoutePolicy::parse_env_value(raw) {
            PrefillArRoutePolicy::DirectP2pButterfly => Self::DirectP2pButterfly,
            PrefillArRoutePolicy::HierP2pHostPinned => Self::HierP2pHostPinned,
            PrefillArRoutePolicy::HostPinnedAsyncCoarse => Self::HostPinnedAsyncCoarse,
            PrefillArRoutePolicy::NcclFp16 => {
                tracing::debug!(
                    "SM75_PREFILL_AR_ROUTE=nccl requested; prefer PrefillArRoutePolicy::NcclFp16 / P2pDmaMode::Disabled to bypass C-202"
                );
                Self::Auto
            }
            PrefillArRoutePolicy::Auto
            | PrefillArRoutePolicy::None
            | PrefillArRoutePolicy::HostPinnedPipelined => Self::Auto,
        }
    }

    /// Read `SM75_PREFILL_AR_ROUTE` from the process environment (default: [`Self::Auto`]).
    pub fn from_env() -> Self {
        let raw = std::env::var("SM75_PREFILL_AR_ROUTE").ok();
        Self::parse_env_value(raw.as_deref())
    }

    #[inline]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::DirectP2pButterfly => "direct_p2p",
            Self::HierP2pHostPinned => "hier_p2p",
            Self::HostPinnedAsyncCoarse => "host_pinned_async",
        }
    }
}

/// Policy-aware lossless FP16 Prefill AllReduce route selector honoring [`PrefillArRoutePolicy`]
/// (`NcclFp16` -> immediate lossless NCCL, `None`/`world_size <= 1` -> zero-alloc no-op,
/// `HostPinnedPipelined` -> streaming HostPinnedPipe when supported).
#[allow(clippy::too_many_arguments)]
pub fn select_prefill_fp16_ar_route_with_policy(
    mode: P2pDmaMode,
    policy: PrefillArRoutePolicy,
    world_size: usize,
    num_elems: usize,
    has_pcie_switch_full_mesh: bool,
    all_pairs_connected: bool,
    intra_pix_ok: bool,
    pix_group_size: u32,
    has_tp4_direct_rs_push4: bool,
    has_hier_pix_node_ar: bool,
    has_host_pinned_pipe: bool,
    has_copy_engine_dma: bool,
) -> PrefillCollectiveRoute {
    if world_size <= 1 || matches!(policy, PrefillArRoutePolicy::None | PrefillArRoutePolicy::NcclFp16) {
        return PrefillCollectiveRoute::NcclFp16;
    }
    if matches!(policy, PrefillArRoutePolicy::HostPinnedPipelined)
        && has_host_pinned_pipe
        && matches!(world_size, 2 | 4 | 8)
        && num_elems >= PREFILL_FP16_P2P_MIN_ELEMS
    {
        return PrefillCollectiveRoute::HostPinnedPipe;
    }
    select_prefill_fp16_ar_route_v2(
        mode,
        world_size,
        num_elems,
        has_pcie_switch_full_mesh,
        all_pairs_connected,
        intra_pix_ok,
        pix_group_size,
        has_tp4_direct_rs_push4,
        has_hier_pix_node_ar,
        has_host_pinned_pipe,
        has_copy_engine_dma,
    )
}

/// Detailed empirical timings returned by [`probe_best_prefill_ar_route_detailed`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PrefillArProbeResult {
    pub selected: PrefillArRoute,
    pub direct_p2p_us: Option<f64>,
    pub hier_p2p_us: Option<f64>,
    pub host_pinned_async_us: Option<f64>,
    pub elapsed_ms: f64,
}

/// Pure route selector from empirical micro-probe timings (in microseconds).
/// Prefers zero-DDR4 `DirectP2pButterfly` on a 5% tie, and half-DDR4 `HierP2pHostPinned` on a
/// 3% tie against `HostPinnedAsyncCoarse`, safely defaulting to `HostPinnedAsyncCoarse`.
pub fn select_best_route_from_timings(
    direct_p2p_us: Option<f64>,
    hier_p2p_us: Option<f64>,
    host_pinned_async_us: Option<f64>,
) -> PrefillArRoute {
    let valid = |v: Option<f64>| v.filter(|&x| x.is_finite() && x > 0.0);
    let d = valid(direct_p2p_us);
    let h = valid(hier_p2p_us);
    let p = valid(host_pinned_async_us);

    let mut best_us = f64::INFINITY;
    let mut best_route = PrefillArRoute::HostPinnedAsyncCoarse;
    if let Some(t) = p {
        best_us = t;
        best_route = PrefillArRoute::HostPinnedAsyncCoarse;
    }
    if let Some(t) = h {
        if t < best_us || (p.is_some() && t <= best_us * 1.03) {
            best_us = t.min(best_us);
            best_route = PrefillArRoute::HierP2pHostPinned;
        }
    }
    if let Some(t) = d {
        if t < best_us || t <= best_us * 1.05 {
            best_route = PrefillArRoute::DirectP2pButterfly;
        }
    }
    best_route
}

/* ------------------------------------------------------------------------- */
/* 1. DirectP2pButterflyArState (4-GPU CE-DMA 3-Step Butterfly, 0 DDR4)      */
/* ------------------------------------------------------------------------- */

/// Number of double-buffered microbatch slots in [`DirectP2pButterflyArState`].
pub const DIRECT_P2P_BUTTERFLY_SLOTS: usize = 2;

/// Non-blocking completion ticket returned by [`DirectP2pButterflyArState::begin_allreduce_slot`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DirectP2pButterflyTicket {
    rank: usize,
    slot: usize,
    epoch: u64,
    needs_wait: bool,
}

impl DirectP2pButterflyTicket {
    #[inline]
    pub fn rank(&self) -> usize {
        self.rank
    }

    #[inline]
    pub fn slot(&self) -> usize {
        self.slot
    }

    #[inline]
    pub fn epoch(&self) -> u64 {
        self.epoch
    }
}

struct DirectP2pButterflyRankCuda {
    device_id: i32,
    comm_streams: [*mut c_void; DIRECT_P2P_BUTTERFLY_SLOTS],
    ev_in_ready: [*mut c_void; DIRECT_P2P_BUTTERFLY_SLOTS],
    ev_step1_sent: [*mut c_void; DIRECT_P2P_BUTTERFLY_SLOTS],
    ev_step2_sent: [*mut c_void; DIRECT_P2P_BUTTERFLY_SLOTS],
    ev_step3_sent: [*mut c_void; DIRECT_P2P_BUTTERFLY_SLOTS],
    ev_step4_sent: [*mut c_void; DIRECT_P2P_BUTTERFLY_SLOTS],
    ev_slot_done: [*mut c_void; DIRECT_P2P_BUTTERFLY_SLOTS],
    own_buf: [OwnedDeviceBytes; DIRECT_P2P_BUTTERFLY_SLOTS],
    recv1_buf: [OwnedDeviceBytes; DIRECT_P2P_BUTTERFLY_SLOTS],
    recv2_buf: [OwnedDeviceBytes; DIRECT_P2P_BUTTERFLY_SLOTS],
    recv3_buf: Option<[OwnedDeviceBytes; DIRECT_P2P_BUTTERFLY_SLOTS]>,
    ag_recv_buf: [OwnedDeviceBytes; DIRECT_P2P_BUTTERFLY_SLOTS],
    is_real_cuda: bool,
}

// SAFETY: Per-rank CUDA streams/events/staging buffers accessed strictly under per-slot event ordering.
unsafe impl Send for DirectP2pButterflyRankCuda {}
unsafe impl Sync for DirectP2pButterflyRankCuda {}

impl DirectP2pButterflyRankCuda {
    fn create(
        runtime: &CudaRuntime,
        device_id: i32,
        half_bytes: usize,
        enable_quad_stage: bool,
    ) -> Result<Self> {
        let own_buf = [
            OwnedDeviceBytes::allocate(runtime, device_id, half_bytes)?,
            OwnedDeviceBytes::allocate(runtime, device_id, half_bytes)?,
        ];
        let recv1_buf = [
            OwnedDeviceBytes::allocate(runtime, device_id, half_bytes)?,
            OwnedDeviceBytes::allocate(runtime, device_id, half_bytes)?,
        ];
        let recv2_buf = [
            OwnedDeviceBytes::allocate(runtime, device_id, half_bytes)?,
            OwnedDeviceBytes::allocate(runtime, device_id, half_bytes)?,
        ];
        let recv3_buf = if enable_quad_stage {
            Some([
                OwnedDeviceBytes::allocate(runtime, device_id, half_bytes)?,
                OwnedDeviceBytes::allocate(runtime, device_id, half_bytes)?,
            ])
        } else {
            None
        };
        let ag_recv_buf = [
            OwnedDeviceBytes::allocate(runtime, device_id, half_bytes)?,
            OwnedDeviceBytes::allocate(runtime, device_id, half_bytes)?,
        ];

        let Some(rt) = runtime.cudart.as_ref() else {
            return Ok(Self {
                device_id,
                comm_streams: [std::ptr::null_mut(); DIRECT_P2P_BUTTERFLY_SLOTS],
                ev_in_ready: [std::ptr::null_mut(); DIRECT_P2P_BUTTERFLY_SLOTS],
                ev_step1_sent: [std::ptr::null_mut(); DIRECT_P2P_BUTTERFLY_SLOTS],
                ev_step2_sent: [std::ptr::null_mut(); DIRECT_P2P_BUTTERFLY_SLOTS],
                ev_step3_sent: [std::ptr::null_mut(); DIRECT_P2P_BUTTERFLY_SLOTS],
                ev_step4_sent: [std::ptr::null_mut(); DIRECT_P2P_BUTTERFLY_SLOTS],
                ev_slot_done: [std::ptr::null_mut(); DIRECT_P2P_BUTTERFLY_SLOTS],
                own_buf,
                recv1_buf,
                recv2_buf,
                recv3_buf,
                ag_recv_buf,
                is_real_cuda: false,
            });
        };

        let _ = standalone_cudart();
        let prev_dev = runtime.current_device().unwrap_or(device_id);
        let mut res = Self {
            device_id,
            comm_streams: [std::ptr::null_mut(); DIRECT_P2P_BUTTERFLY_SLOTS],
            ev_in_ready: [std::ptr::null_mut(); DIRECT_P2P_BUTTERFLY_SLOTS],
            ev_step1_sent: [std::ptr::null_mut(); DIRECT_P2P_BUTTERFLY_SLOTS],
            ev_step2_sent: [std::ptr::null_mut(); DIRECT_P2P_BUTTERFLY_SLOTS],
            ev_step3_sent: [std::ptr::null_mut(); DIRECT_P2P_BUTTERFLY_SLOTS],
            ev_step4_sent: [std::ptr::null_mut(); DIRECT_P2P_BUTTERFLY_SLOTS],
            ev_slot_done: [std::ptr::null_mut(); DIRECT_P2P_BUTTERFLY_SLOTS],
            own_buf,
            recv1_buf,
            recv2_buf,
            recv3_buf,
            ag_recv_buf,
            is_real_cuda: true,
        };

        let init_res = (|| -> Result<()> {
            cuda_check(unsafe { (rt.set_device)(device_id) }, "cudaSetDevice(butterfly)")?;
            for s in 0..DIRECT_P2P_BUTTERFLY_SLOTS {
                unsafe {
                    create_high_priority_comm_stream(
                        rt,
                        &mut res.comm_streams[s],
                        "cudaStreamCreateWithFlags(butterfly_comm)",
                    )?;
                }
                for ev_slot in [
                    &mut res.ev_in_ready[s],
                    &mut res.ev_step1_sent[s],
                    &mut res.ev_step2_sent[s],
                    &mut res.ev_step3_sent[s],
                    &mut res.ev_slot_done[s],
                ] {
                    cuda_check(
                        unsafe {
                            (rt.event_create_with_flags)(ev_slot, CUDA_EVENT_DISABLE_TIMING)
                        },
                        "cudaEventCreateWithFlags(butterfly)",
                    )?;
                }
                if enable_quad_stage {
                    cuda_check(
                        unsafe {
                            (rt.event_create_with_flags)(
                                &mut res.ev_step4_sent[s],
                                CUDA_EVENT_DISABLE_TIMING,
                            )
                        },
                        "cudaEventCreateWithFlags(butterfly_step4)",
                    )?;
                }
            }
            Ok(())
        })();
        let _ = unsafe { (rt.set_device)(prev_dev) };
        init_res?;
        Ok(res)
    }
}

impl Drop for DirectP2pButterflyRankCuda {
    fn drop(&mut self) {
        if !self.is_real_cuda {
            return;
        }
        let Some(rt) = standalone_cudart() else {
            return;
        };
        let mut prev_dev: c_int = self.device_id;
        let _ = unsafe { (rt.get_device)(&mut prev_dev) };
        let _ = unsafe { (rt.set_device)(self.device_id) };
        for s in 0..DIRECT_P2P_BUTTERFLY_SLOTS {
            if !self.comm_streams[s].is_null() {
                let _ = unsafe { (rt.stream_synchronize)(self.comm_streams[s]) };
            }
            for ev_slot in [
                &mut self.ev_slot_done[s],
                &mut self.ev_step4_sent[s],
                &mut self.ev_step3_sent[s],
                &mut self.ev_step2_sent[s],
                &mut self.ev_step1_sent[s],
                &mut self.ev_in_ready[s],
            ] {
                if !ev_slot.is_null() {
                    let _ = unsafe { (rt.event_destroy)(*ev_slot) };
                    *ev_slot = std::ptr::null_mut();
                }
            }
            if !self.comm_streams[s].is_null() {
                let _ = unsafe { (rt.stream_destroy)(self.comm_streams[s]) };
                self.comm_streams[s] = std::ptr::null_mut();
            }
        }
        let _ = unsafe { (rt.set_device)(prev_dev) };
    }
}

static DIRECT_P2P_BUTTERFLY_REGISTRY: OnceLock<
    Mutex<HashMap<Vec<i32>, Arc<DirectP2pButterflyArState>>>,
> = OnceLock::new();

/// 100% Lossless FP16+FP32 CE-DMA Direct P2P Butterfly AllReduce supporting `world_size ∈ {2, 4, 8}`
/// (Contract `C-202` / v0.2.2-beta7):
/// - Step 1 (`^1`, `0<->1`, `2<->3`, ...): `cudaMemcpyPeerAsync` 0.5× + local `sm75_p2p_pair_reduce_fp16`
/// - Step 2 (`^2`, `world_size >= 4`): `cudaMemcpyPeerAsync` 0.5× + local `sm75_p2p_pair_reduce_fp16`
/// - Step 3 (`^4`, `world_size == 8`): `cudaMemcpyPeerAsync` 0.5× + local `sm75_p2p_pair_reduce_fp16`
/// - Final AG (`^1`): `cudaMemcpyPeerAsync` 0.5× AllGather
///
/// Preserves the TP4 fast path bit-identically, allocates zero extra VRAM on TP2/TP4, and uses
/// fault-abortable `EventEpochGate` waits so a single-rank CUDA error immediately wakes all peers.
pub struct DirectP2pButterflyArState {
    device_ids: Vec<i32>,
    world_size: usize,
    cap_elems: usize,
    is_real_cuda: bool,
    faulted: Arc<AtomicBool>,
    aot: Option<Arc<C202AotSymbols>>,
    ranks: Vec<DirectP2pButterflyRankCuda>,
    slot_epoch: [[CacheAlignedAtomicU64; MAX_P2P_PEERS]; DIRECT_P2P_BUTTERFLY_SLOTS],
    auto_slot_seq: [CacheAlignedAtomicU64; MAX_P2P_PEERS],
    step1_gate: [[EventEpochGate; MAX_P2P_PEERS]; DIRECT_P2P_BUTTERFLY_SLOTS],
    step2_gate: [[EventEpochGate; MAX_P2P_PEERS]; DIRECT_P2P_BUTTERFLY_SLOTS],
    step3_gate: [[EventEpochGate; MAX_P2P_PEERS]; DIRECT_P2P_BUTTERFLY_SLOTS],
    step4_gate: [[EventEpochGate; MAX_P2P_PEERS]; DIRECT_P2P_BUTTERFLY_SLOTS],
    slot_done_gate: [[EventEpochGate; MAX_P2P_PEERS]; DIRECT_P2P_BUTTERFLY_SLOTS],
}

impl std::fmt::Debug for DirectP2pButterflyArState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DirectP2pButterflyArState")
            .field("device_ids", &self.device_ids)
            .field("world_size", &self.world_size)
            .field("cap_elems", &self.cap_elems)
            .field("slots", &DIRECT_P2P_BUTTERFLY_SLOTS)
            .field("is_aborted", &self.is_aborted())
            .field("is_real_cuda", &self.is_real_cuda)
            .finish()
    }
}

impl DirectP2pButterflyArState {
    /// Obtain or initialize the process-wide shared [`DirectP2pButterflyArState`] for
    /// `world_size ∈ {2, 4, 8}`.
    pub fn get_or_init_for_group(
        runtime: &CudaRuntime,
        device_ids: &[i32],
        cap_elems: usize,
    ) -> Result<Arc<Self>> {
        let tp = device_ids.len();
        if !matches!(tp, 2 | 4 | 8) {
            return Err(Sm75Error::InvalidConfig(format!(
                "DirectP2pButterflyArState requires world_size in {{2, 4, 8}}, got {tp}"
            )));
        }
        let aligned_cap = (cap_elems.max(65_536) + 255) & !255usize;
        let is_real_cuda = !runtime.is_mock();
        let key = device_ids.to_vec();
        let registry = DIRECT_P2P_BUTTERFLY_REGISTRY.get_or_init(|| Mutex::new(HashMap::new()));
        let mut guard = registry.lock();
        if let Some(existing) = guard.get(&key) {
            if existing.cap_elems >= aligned_cap
                && existing.is_real_cuda == is_real_cuda
                && !existing.is_aborted()
            {
                return Ok(Arc::clone(existing));
            }
        }

        let aot = if is_real_cuda {
            if !has_cuda_memcpy_peer_async() {
                return Err(Sm75Error::Cuda {
                    code: -1,
                    msg: "DirectP2pButterflyArState requires cudaMemcpyPeerAsync".to_string(),
                });
            }
            let syms = get_or_load_c202_aot_symbols().ok_or_else(|| Sm75Error::Cuda {
                code: -2,
                msg: "DirectP2pButterflyArState requires C-202 AOT symbol sm75_p2p_pair_reduce_fp16"
                    .to_string(),
            })?;
            let rt = runtime.cudart.as_ref().ok_or_else(|| Sm75Error::Cuda {
                code: -1,
                msg: "DirectP2pButterflyArState missing CudartApi".to_string(),
            })?;
            for r in 0..tp {
                unsafe {
                    enable_peer_access_pair(rt, device_ids[r], device_ids[r ^ 1])?;
                    if tp >= 4 {
                        enable_peer_access_pair(rt, device_ids[r], device_ids[r ^ 2])?;
                    }
                    if tp == 8 {
                        enable_peer_access_pair(rt, device_ids[r], device_ids[r ^ 4])?;
                    }
                }
            }
            Some(syms)
        } else {
            None
        };

        let half_cap = ((aligned_cap / 2) + 255) & !255usize;
        let half_bytes = half_cap.checked_mul(2).ok_or_else(|| {
            Sm75Error::InvalidConfig("DirectP2pButterflyArState cap_elems overflow".to_string())
        })?;
        let enable_quad_stage = tp == 8;
        let mut ranks = Vec::with_capacity(tp);
        for &dev in device_ids {
            ranks.push(DirectP2pButterflyRankCuda::create(
                runtime,
                dev,
                half_bytes,
                enable_quad_stage,
            )?);
        }

        let state = Arc::new(Self {
            device_ids: key.clone(),
            world_size: tp,
            cap_elems: aligned_cap,
            is_real_cuda,
            faulted: Arc::new(AtomicBool::new(false)),
            aot,
            ranks,
            slot_epoch: std::array::from_fn(|_| {
                std::array::from_fn(|_| CacheAlignedAtomicU64::new(0))
            }),
            auto_slot_seq: std::array::from_fn(|_| CacheAlignedAtomicU64::new(0)),
            step1_gate: std::array::from_fn(|_| std::array::from_fn(|_| EventEpochGate::new())),
            step2_gate: std::array::from_fn(|_| std::array::from_fn(|_| EventEpochGate::new())),
            step3_gate: std::array::from_fn(|_| std::array::from_fn(|_| EventEpochGate::new())),
            step4_gate: std::array::from_fn(|_| std::array::from_fn(|_| EventEpochGate::new())),
            slot_done_gate: std::array::from_fn(|_| {
                std::array::from_fn(|_| EventEpochGate::new())
            }),
        });
        guard.insert(key, Arc::clone(&state));
        Ok(state)
    }

    #[inline]
    pub fn world_size(&self) -> usize {
        self.world_size
    }

    #[inline]
    pub fn cap_elems(&self) -> usize {
        self.cap_elems
    }

    #[inline]
    pub fn device_ids(&self) -> &[i32] {
        &self.device_ids
    }

    #[inline]
    pub fn is_real_cuda(&self) -> bool {
        self.is_real_cuda
    }

    #[inline]
    pub fn has_int8_ar_aot(&self) -> bool {
        !self.is_real_cuda || self.aot.as_ref().is_some_and(|s| s.has_int8_ar_symbols())
    }

    /// Trip the shared collective fault flag and immediately wake every waiting peer gate.
    pub fn abort(&self) {
        self.faulted.store(true, Ordering::Release);
        for s in 0..DIRECT_P2P_BUTTERFLY_SLOTS {
            for r in 0..self.world_size {
                self.step1_gate[s][r].notify_all();
                self.step2_gate[s][r].notify_all();
                self.step3_gate[s][r].notify_all();
                self.step4_gate[s][r].notify_all();
                self.slot_done_gate[s][r].notify_all();
            }
        }
    }

    #[inline]
    pub fn fault_flag(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.faulted)
    }

    #[inline]
    pub fn is_aborted(&self) -> bool {
        self.faulted.load(Ordering::Acquire)
    }

    /// Non-blocking submission of a CE-DMA Butterfly AllReduce on `slot = mb & 1` for
    /// `world_size ∈ {2, 4, 8}`. Fences `comm_stream[slot]` on `producer_stream`, enqueues all
    /// P2P CE-DMA steps and local FP32 reductions, records `ev_slot_done[slot]`, and returns
    /// immediately so `producer_stream` can overlap the next microbatch's compute before calling
    /// [`Self::wait_ticket`].
    ///
    /// # Safety
    /// `in_ptr` and `out_ptr` (may alias) must be valid for `num_elems` FP16 elements on rank's GPU.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn begin_allreduce_slot(
        &self,
        rank: usize,
        in_ptr: *const c_void,
        out_ptr: *mut c_void,
        num_elems: usize,
        slot: usize,
        producer_stream: &CudaStream,
    ) -> Result<DirectP2pButterflyTicket> {
        let res = self.begin_allreduce_slot_inner(
            rank,
            in_ptr,
            out_ptr,
            num_elems,
            slot,
            producer_stream,
        );
        if res.is_err() && rank < self.world_size && num_elems > 0 && num_elems <= self.cap_elems {
            self.abort();
        }
        res
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn begin_allreduce_slot_inner(
        &self,
        rank: usize,
        in_ptr: *const c_void,
        out_ptr: *mut c_void,
        num_elems: usize,
        slot: usize,
        producer_stream: &CudaStream,
    ) -> Result<DirectP2pButterflyTicket> {
        let tp = self.world_size;
        if rank >= tp {
            return Err(Sm75Error::InvalidConfig(format!(
                "DirectP2pButterflyArState rank={rank} >= world_size={tp}"
            )));
        }
        let s = slot & (DIRECT_P2P_BUTTERFLY_SLOTS - 1);
        if num_elems == 0 {
            return Ok(DirectP2pButterflyTicket {
                rank,
                slot: s,
                epoch: 0,
                needs_wait: false,
            });
        }
        if num_elems > self.cap_elems {
            return Err(Sm75Error::InvalidConfig(format!(
                "DirectP2pButterflyArState::begin_allreduce_slot num_elems={num_elems} > cap_elems={}",
                self.cap_elems
            )));
        }

        let ep = self.slot_epoch[s][rank].0.fetch_add(1, Ordering::Relaxed) + 1;
        let pair_peer = rank ^ 1;
        let cross_peer = (tp >= 4).then_some(rank ^ 2);
        let quad_peer = (tp == 8).then_some(rank ^ 4);
        let (half0_len, half1_len) = compute_butterfly_half_split(num_elems);
        let (own_off, own_len, other_off, other_len) = if (rank & 1) == 0 {
            (0usize, half0_len, half0_len, half1_len)
        } else {
            (half0_len, half1_len, 0usize, half0_len)
        };
        let own_bytes = own_len * 2;
        let other_bytes = other_len * 2;

        let rk = &self.ranks[rank];
        let rk_pair = &self.ranks[pair_peer];
        let comm_stream = rk.comm_streams[s];

        let rt_opt = if self.is_real_cuda {
            let rt = standalone_cudart().ok_or_else(|| Sm75Error::Cuda {
                code: -1,
                msg: "libcudart.so unavailable in DirectP2pButterflyArState".to_string(),
            })?;
            ensure_current_device(rt, rk.device_id)?;
            Some(rt)
        } else {
            None
        };

        // 0. Fence comm_stream[s] on producer_stream (compute -> ev_in_ready -> comm).
        if let Some(rt) = rt_opt {
            cuda_check(
                (rt.event_record)(rk.ev_in_ready[s], producer_stream.raw()),
                "cudaEventRecord(butterfly_in_ready)",
            )?;
            cuda_check(
                (rt.stream_wait_event)(comm_stream, rk.ev_in_ready[s], 0),
                "cudaStreamWaitEvent(butterfly_in_ready)",
            )?;
        }

        // 0b. GPU-side slot reuse gate: ensure peers finished reading their `ep - 1` recv buffers.
        if ep > 1 {
            let prev_ep = ep - 1;
            self.slot_done_gate[s][pair_peer].wait_abortable(
                prev_ep,
                &self.faulted,
                "butterfly_prev_pair",
            )?;
            if let Some(rt) = rt_opt {
                cuda_check(
                    (rt.stream_wait_event)(comm_stream, rk_pair.ev_slot_done[s], 0),
                    "cudaStreamWaitEvent(butterfly_prev_pair_done)",
                )?;
            }
            if let Some(cp) = cross_peer {
                self.slot_done_gate[s][cp].wait_abortable(
                    prev_ep,
                    &self.faulted,
                    "butterfly_prev_cross",
                )?;
                if let Some(rt) = rt_opt {
                    cuda_check(
                        (rt.stream_wait_event)(comm_stream, self.ranks[cp].ev_slot_done[s], 0),
                        "cudaStreamWaitEvent(butterfly_prev_cross_done)",
                    )?;
                }
            }
            if let Some(qp) = quad_peer {
                self.slot_done_gate[s][qp].wait_abortable(
                    prev_ep,
                    &self.faulted,
                    "butterfly_prev_quad",
                )?;
                if let Some(rt) = rt_opt {
                    cuda_check(
                        (rt.stream_wait_event)(comm_stream, self.ranks[qp].ev_slot_done[s], 0),
                        "cudaStreamWaitEvent(butterfly_prev_quad_done)",
                    )?;
                }
            }
        }

        // 1. Step 1 (^1, 0.5x RS): local D2D own half + CE-DMA push other half -> pair_peer.
        if own_bytes > 0 {
            let src_own = (in_ptr as *const u8).add(own_off * 2) as *const c_void;
            if let Some(rt) = rt_opt {
                cuda_check(
                    (rt.memcpy_async)(
                        rk.own_buf[s].as_mut_void(),
                        src_own,
                        own_bytes,
                        CUDA_MEMCPY_DEVICE_TO_DEVICE,
                        comm_stream,
                    ),
                    "cudaMemcpyAsync(butterfly_own_stage)",
                )?;
            } else {
                std::ptr::copy(
                    src_own as *const u8,
                    rk.own_buf[s].as_mut_void() as *mut u8,
                    own_bytes,
                );
            }
        }
        if other_bytes > 0 {
            let src_other = (in_ptr as *const u8).add(other_off * 2) as *const c_void;
            cuda_memcpy_peer_async_checked(
                rk_pair.recv1_buf[s].as_mut_void(),
                rk_pair.device_id,
                src_other,
                rk.device_id,
                other_bytes,
                comm_stream,
                self.is_real_cuda,
            )?;
        }
        if let Some(rt) = rt_opt {
            cuda_check(
                (rt.event_record)(rk.ev_step1_sent[s], comm_stream),
                "cudaEventRecord(butterfly_step1_sent)",
            )?;
        }
        self.step1_gate[s][rank].publish(ep);

        // 1b. Wait for pair_peer's Step 1 push -> local lossless FP32 pair reduce.
        self.step1_gate[s][pair_peer].wait_abortable(
            ep,
            &self.faulted,
            "butterfly_step1_pair",
        )?;
        if let Some(rt) = rt_opt {
            cuda_check(
                (rt.stream_wait_event)(comm_stream, rk_pair.ev_step1_sent[s], 0),
                "cudaStreamWaitEvent(butterfly_step1_recv)",
            )?;
        }
        call_pair_reduce_fp16(
            self.aot.as_deref(),
            rk.own_buf[s].as_mut_void(),
            rk.recv1_buf[s].as_const_void(),
            own_len,
            comm_stream,
            self.is_real_cuda,
        )?;

        // 2. Step 2 (^2, 0.5x swap+reduce, world_size >= 4): CE-DMA push own_buf -> cross_peer's recv2_buf.
        if let Some(cp) = cross_peer {
            let rk_cross = &self.ranks[cp];
            if own_bytes > 0 {
                cuda_memcpy_peer_async_checked(
                    rk_cross.recv2_buf[s].as_mut_void(),
                    rk_cross.device_id,
                    rk.own_buf[s].as_const_void(),
                    rk.device_id,
                    own_bytes,
                    comm_stream,
                    self.is_real_cuda,
                )?;
            }
            if let Some(rt) = rt_opt {
                cuda_check(
                    (rt.event_record)(rk.ev_step2_sent[s], comm_stream),
                    "cudaEventRecord(butterfly_step2_sent)",
                )?;
            }
            self.step2_gate[s][rank].publish(ep);

            self.step2_gate[s][cp].wait_abortable(ep, &self.faulted, "butterfly_step2_cross")?;
            if let Some(rt) = rt_opt {
                cuda_check(
                    (rt.stream_wait_event)(comm_stream, rk_cross.ev_step2_sent[s], 0),
                    "cudaStreamWaitEvent(butterfly_step2_recv)",
                )?;
            }
            call_pair_reduce_fp16(
                self.aot.as_deref(),
                rk.own_buf[s].as_mut_void(),
                rk.recv2_buf[s].as_const_void(),
                own_len,
                comm_stream,
                self.is_real_cuda,
            )?;
        }

        // 2c. Step 3 (^4, 0.5x cross-quad swap+reduce, world_size == 8): CE-DMA push own_buf -> quad_peer's recv3_buf.
        if let Some(qp) = quad_peer {
            let rk_quad = &self.ranks[qp];
            let quad_recv_dst = rk_quad.recv3_buf.as_ref().ok_or_else(|| Sm75Error::Cuda {
                code: -1,
                msg: "DirectP2pButterflyArState TP8 missing recv3_buf".to_string(),
            })?;
            let my_recv3 = rk.recv3_buf.as_ref().ok_or_else(|| Sm75Error::Cuda {
                code: -1,
                msg: "DirectP2pButterflyArState TP8 missing local recv3_buf".to_string(),
            })?;
            if own_bytes > 0 {
                cuda_memcpy_peer_async_checked(
                    quad_recv_dst[s].as_mut_void(),
                    rk_quad.device_id,
                    rk.own_buf[s].as_const_void(),
                    rk.device_id,
                    own_bytes,
                    comm_stream,
                    self.is_real_cuda,
                )?;
            }
            if let Some(rt) = rt_opt {
                cuda_check(
                    (rt.event_record)(rk.ev_step4_sent[s], comm_stream),
                    "cudaEventRecord(butterfly_step4_sent)",
                )?;
            }
            self.step4_gate[s][rank].publish(ep);

            self.step4_gate[s][qp].wait_abortable(ep, &self.faulted, "butterfly_step4_quad")?;
            if let Some(rt) = rt_opt {
                cuda_check(
                    (rt.stream_wait_event)(comm_stream, rk_quad.ev_step4_sent[s], 0),
                    "cudaStreamWaitEvent(butterfly_step4_recv)",
                )?;
            }
            call_pair_reduce_fp16(
                self.aot.as_deref(),
                rk.own_buf[s].as_mut_void(),
                my_recv3[s].as_const_void(),
                own_len,
                comm_stream,
                self.is_real_cuda,
            )?;
        }

        // 3. Final AG (^1, 0.5x AG): CE-DMA push reduced own_buf -> pair_peer's ag_recv_buf,
        //    and unpack both halves into out_ptr.
        if own_bytes > 0 {
            cuda_memcpy_peer_async_checked(
                rk_pair.ag_recv_buf[s].as_mut_void(),
                rk_pair.device_id,
                rk.own_buf[s].as_const_void(),
                rk.device_id,
                own_bytes,
                comm_stream,
                self.is_real_cuda,
            )?;
        }
        if let Some(rt) = rt_opt {
            cuda_check(
                (rt.event_record)(rk.ev_step3_sent[s], comm_stream),
                "cudaEventRecord(butterfly_step3_sent)",
            )?;
        }
        self.step3_gate[s][rank].publish(ep);

        if own_bytes > 0 {
            let dst_own = (out_ptr as *mut u8).add(own_off * 2) as *mut c_void;
            if let Some(rt) = rt_opt {
                cuda_check(
                    (rt.memcpy_async)(
                        dst_own,
                        rk.own_buf[s].as_const_void(),
                        own_bytes,
                        CUDA_MEMCPY_DEVICE_TO_DEVICE,
                        comm_stream,
                    ),
                    "cudaMemcpyAsync(butterfly_out_own)",
                )?;
            } else {
                std::ptr::copy(
                    rk.own_buf[s].as_const_void() as *const u8,
                    dst_own as *mut u8,
                    own_bytes,
                );
            }
        }

        self.step3_gate[s][pair_peer].wait_abortable(
            ep,
            &self.faulted,
            "butterfly_step3_ag",
        )?;
        if let Some(rt) = rt_opt {
            cuda_check(
                (rt.stream_wait_event)(comm_stream, rk_pair.ev_step3_sent[s], 0),
                "cudaStreamWaitEvent(butterfly_step3_recv)",
            )?;
        }
        if other_bytes > 0 {
            let dst_other = (out_ptr as *mut u8).add(other_off * 2) as *mut c_void;
            if let Some(rt) = rt_opt {
                cuda_check(
                    (rt.memcpy_async)(
                        dst_other,
                        rk.ag_recv_buf[s].as_const_void(),
                        other_bytes,
                        CUDA_MEMCPY_DEVICE_TO_DEVICE,
                        comm_stream,
                    ),
                    "cudaMemcpyAsync(butterfly_out_other)",
                )?;
            } else {
                std::ptr::copy(
                    rk.ag_recv_buf[s].as_const_void() as *const u8,
                    dst_other as *mut u8,
                    other_bytes,
                );
            }
        }

        if let Some(rt) = rt_opt {
            cuda_check(
                (rt.event_record)(rk.ev_slot_done[s], comm_stream),
                "cudaEventRecord(butterfly_slot_done)",
            )?;
        }
        self.slot_done_gate[s][rank].publish(ep);

        Ok(DirectP2pButterflyTicket {
            rank,
            slot: s,
            epoch: ep,
            needs_wait: true,
        })
    }

    /// Fence `consume_stream` on the GPU completion event of `ticket` (zero CPU stall).
    pub fn wait_ticket(
        &self,
        ticket: DirectP2pButterflyTicket,
        consume_stream: &CudaStream,
    ) -> Result<()> {
        if !ticket.needs_wait || !self.is_real_cuda {
            return Ok(());
        }
        let rt = standalone_cudart().ok_or_else(|| Sm75Error::Cuda {
            code: -1,
            msg: "libcudart.so unavailable in DirectP2pButterflyArState::wait_ticket".to_string(),
        })?;
        let ev = self.ranks[ticket.rank].ev_slot_done[ticket.slot];
        if let Err(err) = cuda_check(
            unsafe { (rt.stream_wait_event)(consume_stream.raw(), ev, 0) },
            "cudaStreamWaitEvent(butterfly_done)",
        ) {
            if ticket.rank < self.world_size {
                let _ = unsafe {
                    (rt.stream_synchronize)(self.ranks[ticket.rank].comm_streams[ticket.slot])
                };
            }
            return Err(err);
        }
        Ok(())
    }

    /// Fence `consume_stream` on the GPU completion event of an async `i32` AllGather ticket
    /// returned by [`Self::begin_all_gather_i32_slot`] (0 host sync!).
    #[inline]
    pub fn wait_all_gather_i32(
        &self,
        ticket: DirectP2pButterflyTicket,
        consume_stream: &CudaStream,
    ) -> Result<()> {
        self.wait_ticket(ticket, consume_stream)
    }

    /// Best-effort error-path drain for an in-flight [`DirectP2pButterflyTicket`]: synchronizes
    /// the slot completion event so no dangling P2P CE-DMA touches reclaimed `StaticArena` memory.
    pub fn drain_ticket_on_error(&self, ticket: DirectP2pButterflyTicket) {
        if !ticket.needs_wait || !self.is_real_cuda {
            return;
        }
        if let Some(rt) = standalone_cudart() {
            let rk = &self.ranks[ticket.rank];
            if unsafe { (rt.event_synchronize)(rk.ev_slot_done[ticket.slot]) } != CUDA_SUCCESS {
                let _ = unsafe { (rt.stream_synchronize)(rk.comm_streams[ticket.slot]) };
            }
        }
    }

    /// Execute lossless CE-DMA Butterfly AllReduce on an explicit slot (`slot = mb & 1`),
    /// tiling automatically if `num_elems > self.cap_elems`, and fence `compute_stream`.
    ///
    /// # Safety
    /// `in_ptr` and `out_ptr` must be valid for `num_elems` FP16 elements on rank's GPU.
    pub unsafe fn allreduce_fp16_slot(
        &self,
        rank: usize,
        in_ptr: *const c_void,
        out_ptr: *mut c_void,
        num_elems: usize,
        slot: usize,
        compute_stream: &CudaStream,
    ) -> Result<()> {
        if num_elems == 0 {
            return Ok(());
        }
        let mut off = 0usize;
        while off < num_elems {
            let c_elems = (num_elems - off).min(self.cap_elems);
            let in_tile = (in_ptr as *const u8).add(off * 2) as *const c_void;
            let out_tile = (out_ptr as *mut u8).add(off * 2) as *mut c_void;
            let ticket =
                self.begin_allreduce_slot(rank, in_tile, out_tile, c_elems, slot, compute_stream)?;
            self.wait_ticket(ticket, compute_stream)?;
            off += c_elems;
        }
        Ok(())
    }

    /// Opt-in Pillar-A (`PrecisionMode::Int8Speed`) non-blocking CE-DMA Butterfly AllReduce using
    /// packed INT8 Group-128 (`132 B / 128 elems`, `-48.44%` PCIe bytes across RS + cross-pair +
    /// AG) with FP32 balanced pair reduction and ZERO extra VRAM (`rk.ag_recv_buf[s]` safely reused
    /// for Step-1 other-half staging before `ev_step1_sent[s]`).
    ///
    /// # Safety
    /// `in_ptr` and `out_ptr` (may alias) must be valid for `num_elems` FP16 elements on rank's GPU,
    /// with `(num_elems & 127) == 0` and `num_elems <= self.cap_elems`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn begin_allreduce_int8_g128_slot(
        &self,
        rank: usize,
        in_ptr: *const c_void,
        out_ptr: *mut c_void,
        num_elems: usize,
        slot: usize,
        producer_stream: &CudaStream,
    ) -> Result<DirectP2pButterflyTicket> {
        if is_thread_local_capture_active() {
            return Err(Sm75Error::Cuda {
                code: -1,
                msg: "DirectP2pButterflyArState::begin_allreduce_int8_g128_slot cannot run inside CUDA Graph capture".to_string(),
            });
        }
        let tp = self.world_size;
        if rank >= tp {
            return Err(Sm75Error::InvalidConfig(format!(
                "DirectP2pButterflyArState rank={rank} >= world_size={tp}"
            )));
        }
        let s = slot & (DIRECT_P2P_BUTTERFLY_SLOTS - 1);
        if num_elems == 0 {
            return Ok(DirectP2pButterflyTicket {
                rank,
                slot: s,
                epoch: 0,
                needs_wait: false,
            });
        }
        if (num_elems & 127) != 0 {
            return Err(Sm75Error::InvalidConfig(format!(
                "DirectP2pButterflyArState::begin_allreduce_int8_g128_slot requires num_elems % 128 == 0, got {num_elems}"
            )));
        }
        if num_elems > self.cap_elems {
            return Err(Sm75Error::InvalidConfig(format!(
                "DirectP2pButterflyArState::begin_allreduce_int8_g128_slot num_elems={num_elems} > cap_elems={}",
                self.cap_elems
            )));
        }
        if !self.has_int8_ar_aot() {
            return Err(Sm75Error::Cuda {
                code: -2,
                msg: "DirectP2pButterflyArState missing Pillar-A INT8 AR AOT symbols".to_string(),
            });
        }
        let res = self.begin_allreduce_int8_g128_slot_inner(
            rank,
            in_ptr,
            out_ptr,
            num_elems,
            s,
            producer_stream,
        );
        if res.is_err() {
            self.abort();
        }
        res
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn begin_allreduce_int8_g128_slot_inner(
        &self,
        rank: usize,
        in_ptr: *const c_void,
        out_ptr: *mut c_void,
        num_elems: usize,
        s: usize,
        producer_stream: &CudaStream,
    ) -> Result<DirectP2pButterflyTicket> {
        let tp = self.world_size;
        let ep = self.slot_epoch[s][rank].0.fetch_add(1, Ordering::Relaxed) + 1;
        let pair_peer = rank ^ 1;
        let cross_peer = (tp >= 4).then_some(rank ^ 2);
        let quad_peer = (tp == 8).then_some(rank ^ 4);
        let (half0_len, half1_len) = compute_butterfly_half_split_aligned128(num_elems);
        let (own_off, own_len, other_off, other_len) = if (rank & 1) == 0 {
            (0usize, half0_len, half0_len, half1_len)
        } else {
            (half0_len, half1_len, 0usize, half0_len)
        };
        let own_packed_bytes = int8_ar_packed_bytes(own_len);
        let other_packed_bytes = int8_ar_packed_bytes(other_len);

        let rk = &self.ranks[rank];
        let rk_pair = &self.ranks[pair_peer];
        let comm_stream = rk.comm_streams[s];

        let rt_opt = if self.is_real_cuda {
            let rt = standalone_cudart().ok_or_else(|| Sm75Error::Cuda {
                code: -1,
                msg: "libcudart.so unavailable in DirectP2pButterflyArState(INT8)".to_string(),
            })?;
            ensure_current_device(rt, rk.device_id)?;
            Some(rt)
        } else {
            None
        };

        // 0. Fence comm_stream[s] on producer_stream.
        if let Some(rt) = rt_opt {
            cuda_check(
                (rt.event_record)(rk.ev_in_ready[s], producer_stream.raw()),
                "cudaEventRecord(butterfly_int8_in_ready)",
            )?;
            cuda_check(
                (rt.stream_wait_event)(comm_stream, rk.ev_in_ready[s], 0),
                "cudaStreamWaitEvent(butterfly_int8_in_ready)",
            )?;
        }

        // 0b. GPU-side slot reuse gate.
        if ep > 1 {
            let prev_ep = ep - 1;
            self.slot_done_gate[s][pair_peer].wait_abortable(
                prev_ep,
                &self.faulted,
                "butterfly_int8_prev_pair",
            )?;
            if let Some(rt) = rt_opt {
                cuda_check(
                    (rt.stream_wait_event)(comm_stream, rk_pair.ev_slot_done[s], 0),
                    "cudaStreamWaitEvent(butterfly_int8_prev_pair_done)",
                )?;
            }
            if let Some(cp) = cross_peer {
                self.slot_done_gate[s][cp].wait_abortable(
                    prev_ep,
                    &self.faulted,
                    "butterfly_int8_prev_cross",
                )?;
                if let Some(rt) = rt_opt {
                    cuda_check(
                        (rt.stream_wait_event)(comm_stream, self.ranks[cp].ev_slot_done[s], 0),
                        "cudaStreamWaitEvent(butterfly_int8_prev_cross_done)",
                    )?;
                }
            }
            if let Some(qp) = quad_peer {
                self.slot_done_gate[s][qp].wait_abortable(
                    prev_ep,
                    &self.faulted,
                    "butterfly_int8_prev_quad",
                )?;
                if let Some(rt) = rt_opt {
                    cuda_check(
                        (rt.stream_wait_event)(comm_stream, self.ranks[qp].ev_slot_done[s], 0),
                        "cudaStreamWaitEvent(butterfly_int8_prev_quad_done)",
                    )?;
                }
            }
        }

        // 1. Step 1 (^1, 0.5x INT8-g128 RS): quant own -> own_buf, quant other -> ag_recv_buf
        //    (race-free: pair_peer waits on ev_step1_sent[s] before Final AG writes ag_recv_buf),
        //    then CE-DMA push packed other half -> pair_peer's recv1_buf.
        if own_len > 0 {
            let src_own = (in_ptr as *const u8).add(own_off * 2) as *const c_void;
            call_ar_quant_fp16_to_int8_g128(
                self.aot.as_deref(),
                src_own,
                rk.own_buf[s].as_mut_void(),
                own_len,
                comm_stream,
                self.is_real_cuda,
            )?;
        }
        if other_len > 0 {
            let src_other = (in_ptr as *const u8).add(other_off * 2) as *const c_void;
            call_ar_quant_fp16_to_int8_g128(
                self.aot.as_deref(),
                src_other,
                rk.ag_recv_buf[s].as_mut_void(),
                other_len,
                comm_stream,
                self.is_real_cuda,
            )?;
            cuda_memcpy_peer_async_checked(
                rk_pair.recv1_buf[s].as_mut_void(),
                rk_pair.device_id,
                rk.ag_recv_buf[s].as_const_void(),
                rk.device_id,
                other_packed_bytes,
                comm_stream,
                self.is_real_cuda,
            )?;
        }
        if let Some(rt) = rt_opt {
            cuda_check(
                (rt.event_record)(rk.ev_step1_sent[s], comm_stream),
                "cudaEventRecord(butterfly_int8_step1_sent)",
            )?;
        }
        self.step1_gate[s][rank].publish(ep);

        // 1b. Wait for pair_peer's Step 1 push -> in-place FP32 pair reduce -> INT8-g128.
        self.step1_gate[s][pair_peer].wait_abortable(
            ep,
            &self.faulted,
            "butterfly_int8_step1_pair",
        )?;
        if let Some(rt) = rt_opt {
            cuda_check(
                (rt.stream_wait_event)(comm_stream, rk_pair.ev_step1_sent[s], 0),
                "cudaStreamWaitEvent(butterfly_int8_step1_recv)",
            )?;
        }
        call_pair_reduce_int8_g128_to_int8(
            self.aot.as_deref(),
            rk.own_buf[s].as_const_void(),
            rk.recv1_buf[s].as_const_void(),
            rk.own_buf[s].as_mut_void(),
            own_len,
            comm_stream,
            self.is_real_cuda,
        )?;

        // 2. Step 2 (^2, 0.5x INT8-g128 swap+reduce, world_size >= 4).
        if let Some(cp) = cross_peer {
            let rk_cross = &self.ranks[cp];
            if own_packed_bytes > 0 {
                cuda_memcpy_peer_async_checked(
                    rk_cross.recv2_buf[s].as_mut_void(),
                    rk_cross.device_id,
                    rk.own_buf[s].as_const_void(),
                    rk.device_id,
                    own_packed_bytes,
                    comm_stream,
                    self.is_real_cuda,
                )?;
            }
            if let Some(rt) = rt_opt {
                cuda_check(
                    (rt.event_record)(rk.ev_step2_sent[s], comm_stream),
                    "cudaEventRecord(butterfly_int8_step2_sent)",
                )?;
            }
            self.step2_gate[s][rank].publish(ep);

            self.step2_gate[s][cp].wait_abortable(
                ep,
                &self.faulted,
                "butterfly_int8_step2_cross",
            )?;
            if let Some(rt) = rt_opt {
                cuda_check(
                    (rt.stream_wait_event)(comm_stream, rk_cross.ev_step2_sent[s], 0),
                    "cudaStreamWaitEvent(butterfly_int8_step2_recv)",
                )?;
            }
            call_pair_reduce_int8_g128_to_int8(
                self.aot.as_deref(),
                rk.own_buf[s].as_const_void(),
                rk.recv2_buf[s].as_const_void(),
                rk.own_buf[s].as_mut_void(),
                own_len,
                comm_stream,
                self.is_real_cuda,
            )?;
        }

        // 2c. Step 3 (^4, 0.5x cross-quad INT8-g128 swap+reduce, world_size == 8).
        if let Some(qp) = quad_peer {
            let rk_quad = &self.ranks[qp];
            let quad_recv_dst = rk_quad.recv3_buf.as_ref().ok_or_else(|| Sm75Error::Cuda {
                code: -1,
                msg: "DirectP2pButterflyArState(INT8) TP8 missing recv3_buf".to_string(),
            })?;
            let my_recv3 = rk.recv3_buf.as_ref().ok_or_else(|| Sm75Error::Cuda {
                code: -1,
                msg: "DirectP2pButterflyArState(INT8) TP8 missing local recv3_buf".to_string(),
            })?;
            if own_packed_bytes > 0 {
                cuda_memcpy_peer_async_checked(
                    quad_recv_dst[s].as_mut_void(),
                    rk_quad.device_id,
                    rk.own_buf[s].as_const_void(),
                    rk.device_id,
                    own_packed_bytes,
                    comm_stream,
                    self.is_real_cuda,
                )?;
            }
            if let Some(rt) = rt_opt {
                cuda_check(
                    (rt.event_record)(rk.ev_step4_sent[s], comm_stream),
                    "cudaEventRecord(butterfly_int8_step4_sent)",
                )?;
            }
            self.step4_gate[s][rank].publish(ep);

            self.step4_gate[s][qp].wait_abortable(
                ep,
                &self.faulted,
                "butterfly_int8_step4_quad",
            )?;
            if let Some(rt) = rt_opt {
                cuda_check(
                    (rt.stream_wait_event)(comm_stream, rk_quad.ev_step4_sent[s], 0),
                    "cudaStreamWaitEvent(butterfly_int8_step4_recv)",
                )?;
            }
            call_pair_reduce_int8_g128_to_int8(
                self.aot.as_deref(),
                rk.own_buf[s].as_const_void(),
                my_recv3[s].as_const_void(),
                rk.own_buf[s].as_mut_void(),
                own_len,
                comm_stream,
                self.is_real_cuda,
            )?;
        }

        // 3. Final AG (^1, 0.5x INT8-g128 AG): push packed own_buf -> pair_peer's ag_recv_buf,
        //    then dequant both halves directly into out_ptr.
        if own_packed_bytes > 0 {
            cuda_memcpy_peer_async_checked(
                rk_pair.ag_recv_buf[s].as_mut_void(),
                rk_pair.device_id,
                rk.own_buf[s].as_const_void(),
                rk.device_id,
                own_packed_bytes,
                comm_stream,
                self.is_real_cuda,
            )?;
        }
        if let Some(rt) = rt_opt {
            cuda_check(
                (rt.event_record)(rk.ev_step3_sent[s], comm_stream),
                "cudaEventRecord(butterfly_int8_step3_sent)",
            )?;
        }
        self.step3_gate[s][rank].publish(ep);

        if own_len > 0 {
            let dst_own = (out_ptr as *mut u8).add(own_off * 2) as *mut c_void;
            call_ar_dequant_int8_g128_to_fp16(
                self.aot.as_deref(),
                rk.own_buf[s].as_const_void(),
                dst_own,
                own_len,
                comm_stream,
                self.is_real_cuda,
            )?;
        }

        self.step3_gate[s][pair_peer].wait_abortable(
            ep,
            &self.faulted,
            "butterfly_int8_step3_ag",
        )?;
        if let Some(rt) = rt_opt {
            cuda_check(
                (rt.stream_wait_event)(comm_stream, rk_pair.ev_step3_sent[s], 0),
                "cudaStreamWaitEvent(butterfly_int8_step3_recv)",
            )?;
        }
        if other_len > 0 {
            let dst_other = (out_ptr as *mut u8).add(other_off * 2) as *mut c_void;
            call_ar_dequant_int8_g128_to_fp16(
                self.aot.as_deref(),
                rk.ag_recv_buf[s].as_const_void(),
                dst_other,
                other_len,
                comm_stream,
                self.is_real_cuda,
            )?;
        }

        if let Some(rt) = rt_opt {
            cuda_check(
                (rt.event_record)(rk.ev_slot_done[s], comm_stream),
                "cudaEventRecord(butterfly_int8_slot_done)",
            )?;
        }
        self.slot_done_gate[s][rank].publish(ep);

        Ok(DirectP2pButterflyTicket {
            rank,
            slot: s,
            epoch: ep,
            needs_wait: true,
        })
    }

    /// Execute opt-in INT8 Group-128 CE-DMA Butterfly AllReduce on `slot`, auto-tiling when
    /// `num_elems > self.cap_elems`, and fence `compute_stream`.
    ///
    /// # Safety
    /// `in_ptr` and `out_ptr` must be valid for `num_elems` FP16 elements (`(num_elems & 127) == 0`).
    pub unsafe fn allreduce_int8_g128_slot(
        &self,
        rank: usize,
        in_ptr: *const c_void,
        out_ptr: *mut c_void,
        num_elems: usize,
        slot: usize,
        compute_stream: &CudaStream,
    ) -> Result<()> {
        if num_elems == 0 {
            return Ok(());
        }
        if (num_elems & 127) != 0 {
            return Err(Sm75Error::InvalidConfig(format!(
                "DirectP2pButterflyArState::allreduce_int8_g128_slot requires num_elems % 128 == 0, got {num_elems}"
            )));
        }
        let tile_cap = self.cap_elems & !127usize;
        let mut off = 0usize;
        while off < num_elems {
            let c_elems = (num_elems - off).min(tile_cap);
            let in_tile = (in_ptr as *const u8).add(off * 2) as *const c_void;
            let out_tile = (out_ptr as *mut u8).add(off * 2) as *mut c_void;
            let ticket = self.begin_allreduce_int8_g128_slot(
                rank,
                in_tile,
                out_tile,
                c_elems,
                slot,
                compute_stream,
            )?;
            self.wait_ticket(ticket, compute_stream)?;
            off += c_elems;
        }
        Ok(())
    }

    /// Convenience wrapper auto-alternating double-buffered slots (`0, 1, 0, 1, ...`).
    ///
    /// # Safety
    /// `in_ptr` and `out_ptr` must be valid for `num_elems` FP16 elements on rank's GPU.
    pub unsafe fn allreduce_fp16(
        &self,
        rank: usize,
        in_ptr: *const c_void,
        out_ptr: *mut c_void,
        num_elems: usize,
        compute_stream: &CudaStream,
    ) -> Result<()> {
        if rank >= self.world_size {
            return Err(Sm75Error::InvalidConfig(format!(
                "DirectP2pButterflyArState rank={rank} >= world_size={}",
                self.world_size
            )));
        }
        if num_elems == 0 {
            return Ok(());
        }
        let mut off = 0usize;
        while off < num_elems {
            let c_elems = (num_elems - off).min(self.cap_elems);
            let seq = self.auto_slot_seq[rank].0.fetch_add(1, Ordering::Relaxed);
            let slot = (seq as usize) & (DIRECT_P2P_BUTTERFLY_SLOTS - 1);
            let in_tile = (in_ptr as *const u8).add(off * 2) as *const c_void;
            let out_tile = (out_ptr as *mut u8).add(off * 2) as *mut c_void;
            let ticket =
                self.begin_allreduce_slot(rank, in_tile, out_tile, c_elems, slot, compute_stream)?;
            self.wait_ticket(ticket, compute_stream)?;
            off += c_elems;
        }
        Ok(())
    }

    /// Slot-aware non-blocking CE-DMA Butterfly `i32` AllGather supporting `world_size ∈ {2, 4, 8}`
    /// on `comm_streams[slot]` with **ZERO host GPU-sync**, **ZERO DDR4**, and **ZERO NCCL**!
    ///
    /// Fences `comm_streams[slot]` on `producer_stream` via `ev_in_ready[slot]`, enqueues all
    /// butterfly CE-DMA peer transfers (auto-tiled if `shard_i32_elems` exceeds staging capacity),
    /// records `ev_slot_done[slot]`, and returns a [`DirectP2pButterflyTicket`] immediately so
    /// `producer_stream` can overlap local GPU work before calling [`Self::wait_all_gather_i32`].
    ///
    /// # Safety
    /// `in_shard_i32` (`shard_i32_elems` `i32`) and `out_full_i32`
    /// (`world_size * shard_i32_elems` `i32`) must remain valid on `rank`'s GPU until
    /// [`Self::wait_all_gather_i32`] (or [`Self::drain_ticket_on_error`]) and the consuming
    /// stream finish.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn begin_all_gather_i32_slot(
        &self,
        rank: usize,
        in_shard_i32: *const i32,
        out_full_i32: *mut i32,
        shard_i32_elems: usize,
        slot: usize,
        producer_stream: &CudaStream,
    ) -> Result<DirectP2pButterflyTicket> {
        let res = self.begin_all_gather_i32_slot_inner(
            rank,
            in_shard_i32,
            out_full_i32,
            shard_i32_elems,
            slot,
            producer_stream,
        );
        if res.is_err() {
            self.abort();
            if self.is_real_cuda && rank < self.world_size {
                if let Some(rt) = standalone_cudart() {
                    let s = slot & (DIRECT_P2P_BUTTERFLY_SLOTS - 1);
                    let _ = (rt.stream_synchronize)(self.ranks[rank].comm_streams[s]);
                }
            }
        }
        res
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn begin_all_gather_i32_slot_inner(
        &self,
        rank: usize,
        in_shard_i32: *const i32,
        out_full_i32: *mut i32,
        shard_i32_elems: usize,
        slot: usize,
        producer_stream: &CudaStream,
    ) -> Result<DirectP2pButterflyTicket> {
        let tp = self.world_size;
        if rank >= tp {
            return Err(Sm75Error::InvalidConfig(format!(
                "DirectP2pButterflyArState::all_gather_i32 rank={rank} >= world_size={tp}"
            )));
        }
        let s = slot & (DIRECT_P2P_BUTTERFLY_SLOTS - 1);
        if shard_i32_elems == 0 {
            return Ok(DirectP2pButterflyTicket {
                rank,
                slot: s,
                epoch: 0,
                needs_wait: false,
            });
        }
        if in_shard_i32.is_null() || out_full_i32.is_null() {
            return Err(Sm75Error::InvalidConfig(
                "DirectP2pButterflyArState::all_gather_i32 null pointer".to_string(),
            ));
        }
        let total_shard_bytes = shard_i32_elems.checked_mul(4).ok_or_else(|| {
            Sm75Error::InvalidConfig(
                "DirectP2pButterflyArState::all_gather_i32 byte overflow".to_string(),
            )
        })?;
        let _ = total_shard_bytes.checked_mul(tp).ok_or_else(|| {
            Sm75Error::InvalidConfig(
                "DirectP2pButterflyArState::all_gather_i32 total byte overflow".to_string(),
            )
        })?;

        let pair_peer = rank ^ 1;
        let cross_peer = (tp >= 4).then_some(rank ^ 2);
        let quad_peer = (tp == 8).then_some(rank ^ 4);
        let rk = &self.ranks[rank];
        let rk_pair = &self.ranks[pair_peer];
        let comm_stream = rk.comm_streams[s];
        let rt_opt = if self.is_real_cuda {
            let rt = standalone_cudart().ok_or_else(|| Sm75Error::Cuda {
                code: -1,
                msg: "libcudart.so unavailable in DirectP2pButterflyArState::all_gather_i32"
                    .to_string(),
            })?;
            ensure_current_device(rt, rk.device_id)?;
            Some(rt)
        } else {
            None
        };

        let copy_d2d = |dst: *mut c_void, src: *const c_void, bytes: usize, stream: *mut c_void, ctx: &str| -> Result<()> {
            if bytes == 0 || (dst as usize) == (src as usize) {
                return Ok(());
            }
            if let Some(rt) = rt_opt {
                cuda_check(
                    (rt.memcpy_async)(dst, src, bytes, CUDA_MEMCPY_DEVICE_TO_DEVICE, stream),
                    ctx,
                )
            } else {
                std::ptr::copy(src as *const u8, dst as *mut u8, bytes);
                Ok(())
            }
        };

        // 0. Fence comm_stream[s] on producer_stream ONCE before streaming tile(s).
        if let Some(rt) = rt_opt {
            cuda_check(
                (rt.event_record)(rk.ev_in_ready[s], producer_stream.raw()),
                "cudaEventRecord(butterfly_ag_i32_in_ready)",
            )?;
            cuda_check(
                (rt.stream_wait_event)(comm_stream, rk.ev_in_ready[s], 0),
                "cudaStreamWaitEvent(butterfly_ag_i32_in_ready)",
            )?;
        }

        let pack_factor = if tp == 8 { 4 } else { 1 };
        let tile_cap_i32 = (rk.recv1_buf[0].cap_bytes / (4 * pack_factor)).max(1);
        let mut off = 0usize;
        let mut last_ep = 0u64;
        while off < shard_i32_elems {
            let ct_i32 = (shard_i32_elems - off).min(tile_cap_i32);
            let ct_bytes = ct_i32 * 4;
            let ep = self.slot_epoch[s][rank].0.fetch_add(1, Ordering::Relaxed) + 1;

            let in_tile = in_shard_i32.add(off) as *const c_void;
            let dst_for = |peer_rank: usize| -> *mut c_void {
                (out_full_i32 as *mut u8).add(peer_rank * total_shard_bytes + off * 4)
                    as *mut c_void
            };

            // 0b. GPU-side slot reuse gate before overwriting peer staging buffers.
            if ep > 1 {
                let prev_ep = ep - 1;
                self.slot_done_gate[s][pair_peer].wait_abortable(
                    prev_ep,
                    &self.faulted,
                    "butterfly_ag_i32_prev_pair",
                )?;
                if let Some(rt) = rt_opt {
                    cuda_check(
                        (rt.stream_wait_event)(comm_stream, rk_pair.ev_slot_done[s], 0),
                        "cudaStreamWaitEvent(butterfly_ag_i32_prev_pair)",
                    )?;
                }
                if let Some(cp) = cross_peer {
                    self.slot_done_gate[s][cp].wait_abortable(
                        prev_ep,
                        &self.faulted,
                        "butterfly_ag_i32_prev_cross",
                    )?;
                    if let Some(rt) = rt_opt {
                        cuda_check(
                            (rt.stream_wait_event)(
                                comm_stream,
                                self.ranks[cp].ev_slot_done[s],
                                0,
                            ),
                            "cudaStreamWaitEvent(butterfly_ag_i32_prev_cross)",
                        )?;
                    }
                }
                if let Some(qp) = quad_peer {
                    self.slot_done_gate[s][qp].wait_abortable(
                        prev_ep,
                        &self.faulted,
                        "butterfly_ag_i32_prev_quad",
                    )?;
                    if let Some(rt) = rt_opt {
                        cuda_check(
                            (rt.stream_wait_event)(
                                comm_stream,
                                self.ranks[qp].ev_slot_done[s],
                                0,
                            ),
                            "cudaStreamWaitEvent(butterfly_ag_i32_prev_quad)",
                        )?;
                    }
                }
            }

            // 1. Step 1 (^1): local own D2D + pair CE-DMA push.
            copy_d2d(
                dst_for(rank),
                in_tile,
                ct_bytes,
                comm_stream,
                "cudaMemcpyAsync(butterfly_ag_i32_own)",
            )?;
            cuda_memcpy_peer_async_checked(
                rk_pair.recv1_buf[s].as_mut_void(),
                rk_pair.device_id,
                in_tile,
                rk.device_id,
                ct_bytes,
                comm_stream,
                self.is_real_cuda,
            )?;
            if let Some(rt) = rt_opt {
                cuda_check(
                    (rt.event_record)(rk.ev_step1_sent[s], comm_stream),
                    "cudaEventRecord(butterfly_ag_i32_step1)",
                )?;
            }
            self.step1_gate[s][rank].publish(ep);

            self.step1_gate[s][pair_peer].wait_abortable(
                ep,
                &self.faulted,
                "butterfly_ag_i32_step1",
            )?;
            if let Some(rt) = rt_opt {
                cuda_check(
                    (rt.stream_wait_event)(comm_stream, rk_pair.ev_step1_sent[s], 0),
                    "cudaStreamWaitEvent(butterfly_ag_i32_step1_recv)",
                )?;
            }
            copy_d2d(
                dst_for(pair_peer),
                rk.recv1_buf[s].as_const_void(),
                ct_bytes,
                comm_stream,
                "cudaMemcpyAsync(butterfly_ag_i32_pair)",
            )?;

            if tp == 4 {
                // 2. Step 2 (0<->2 & 1<->3): exact 4-GPU fast path pushing rank & pair_peer.
                let cp = rank ^ 2;
                let dp = rank ^ 3;
                let rk_cross = &self.ranks[cp];
                cuda_memcpy_peer_async_checked(
                    rk_cross.recv2_buf[s].as_mut_void(),
                    rk_cross.device_id,
                    in_tile,
                    rk.device_id,
                    ct_bytes,
                    comm_stream,
                    self.is_real_cuda,
                )?;
                cuda_memcpy_peer_async_checked(
                    rk_cross.ag_recv_buf[s].as_mut_void(),
                    rk_cross.device_id,
                    rk.recv1_buf[s].as_const_void(),
                    rk.device_id,
                    ct_bytes,
                    comm_stream,
                    self.is_real_cuda,
                )?;
                if let Some(rt) = rt_opt {
                    cuda_check(
                        (rt.event_record)(rk.ev_step2_sent[s], comm_stream),
                        "cudaEventRecord(butterfly_ag_i32_step2)",
                    )?;
                }
                self.step2_gate[s][rank].publish(ep);
                self.step3_gate[s][rank].publish(ep);

                self.step2_gate[s][cp].wait_abortable(
                    ep,
                    &self.faulted,
                    "butterfly_ag_i32_step2",
                )?;
                if let Some(rt) = rt_opt {
                    cuda_check(
                        (rt.stream_wait_event)(comm_stream, rk_cross.ev_step2_sent[s], 0),
                        "cudaStreamWaitEvent(butterfly_ag_i32_step2_recv)",
                    )?;
                }
                copy_d2d(
                    dst_for(cp),
                    rk.recv2_buf[s].as_const_void(),
                    ct_bytes,
                    comm_stream,
                    "cudaMemcpyAsync(butterfly_ag_i32_cross)",
                )?;
                copy_d2d(
                    dst_for(dp),
                    rk.ag_recv_buf[s].as_const_void(),
                    ct_bytes,
                    comm_stream,
                    "cudaMemcpyAsync(butterfly_ag_i32_diag)",
                )?;
            } else if tp == 8 {
                // Pack `[rank, rank^1]` contiguously into `rk.own_buf[s][0 .. 2*ct_bytes]`.
                let own_base = rk.own_buf[s].as_mut_void() as *mut u8;
                copy_d2d(
                    own_base as *mut c_void,
                    in_tile,
                    ct_bytes,
                    comm_stream,
                    "cudaMemcpyAsync(butterfly_ag_i32_pack0)",
                )?;
                copy_d2d(
                    own_base.add(ct_bytes) as *mut c_void,
                    rk.recv1_buf[s].as_const_void(),
                    ct_bytes,
                    comm_stream,
                    "cudaMemcpyAsync(butterfly_ag_i32_pack1)",
                )?;

                // 2. Step 2 (^2): push packed `[rank, rank^1]` -> `rk_cross.recv2_buf[s]`.
                let cp = rank ^ 2;
                let dp = rank ^ 3;
                let rk_cross = &self.ranks[cp];
                cuda_memcpy_peer_async_checked(
                    rk_cross.recv2_buf[s].as_mut_void(),
                    rk_cross.device_id,
                    rk.own_buf[s].as_const_void(),
                    rk.device_id,
                    ct_bytes * 2,
                    comm_stream,
                    self.is_real_cuda,
                )?;
                if let Some(rt) = rt_opt {
                    cuda_check(
                        (rt.event_record)(rk.ev_step2_sent[s], comm_stream),
                        "cudaEventRecord(butterfly_ag_i32_tp8_step2)",
                    )?;
                }
                self.step2_gate[s][rank].publish(ep);

                self.step2_gate[s][cp].wait_abortable(
                    ep,
                    &self.faulted,
                    "butterfly_ag_i32_tp8_step2",
                )?;
                if let Some(rt) = rt_opt {
                    cuda_check(
                        (rt.stream_wait_event)(comm_stream, rk_cross.ev_step2_sent[s], 0),
                        "cudaStreamWaitEvent(butterfly_ag_i32_tp8_step2_recv)",
                    )?;
                }
                let recv2_base = rk.recv2_buf[s].as_const_void() as *const u8;
                copy_d2d(
                    dst_for(cp),
                    recv2_base as *const c_void,
                    ct_bytes,
                    comm_stream,
                    "cudaMemcpyAsync(butterfly_ag_i32_tp8_cross)",
                )?;
                copy_d2d(
                    dst_for(dp),
                    recv2_base.add(ct_bytes) as *const c_void,
                    ct_bytes,
                    comm_stream,
                    "cudaMemcpyAsync(butterfly_ag_i32_tp8_diag)",
                )?;
                // Append `[rank^2, rank^3]` into `rk.own_buf[s][2*ct_bytes .. 4*ct_bytes]`.
                copy_d2d(
                    own_base.add(ct_bytes * 2) as *mut c_void,
                    rk.recv2_buf[s].as_const_void(),
                    ct_bytes * 2,
                    comm_stream,
                    "cudaMemcpyAsync(butterfly_ag_i32_tp8_pack23)",
                )?;

                // 3. Step 3 (^4): push all 4 quad shards `[rank, rank^1, rank^2, rank^3]` -> `rk_quad.recv3_buf[s]`.
                let qp = rank ^ 4;
                let rk_quad = &self.ranks[qp];
                let quad_recv_dst = rk_quad.recv3_buf.as_ref().ok_or_else(|| Sm75Error::Cuda {
                    code: -1,
                    msg: "DirectP2pButterflyArState TP8 missing recv3_buf".to_string(),
                })?;
                let my_recv3 = rk.recv3_buf.as_ref().ok_or_else(|| Sm75Error::Cuda {
                    code: -1,
                    msg: "DirectP2pButterflyArState TP8 missing local recv3_buf".to_string(),
                })?;
                cuda_memcpy_peer_async_checked(
                    quad_recv_dst[s].as_mut_void(),
                    rk_quad.device_id,
                    rk.own_buf[s].as_const_void(),
                    rk.device_id,
                    ct_bytes * 4,
                    comm_stream,
                    self.is_real_cuda,
                )?;
                if let Some(rt) = rt_opt {
                    cuda_check(
                        (rt.event_record)(rk.ev_step4_sent[s], comm_stream),
                        "cudaEventRecord(butterfly_ag_i32_tp8_step4)",
                    )?;
                }
                self.step4_gate[s][rank].publish(ep);

                self.step4_gate[s][qp].wait_abortable(
                    ep,
                    &self.faulted,
                    "butterfly_ag_i32_tp8_step4",
                )?;
                if let Some(rt) = rt_opt {
                    cuda_check(
                        (rt.stream_wait_event)(comm_stream, rk_quad.ev_step4_sent[s], 0),
                        "cudaStreamWaitEvent(butterfly_ag_i32_tp8_step4_recv)",
                    )?;
                }
                let recv3_base = my_recv3[s].as_const_void() as *const u8;
                for k in 0..4usize {
                    let remote_rank = rank ^ 4 ^ k;
                    copy_d2d(
                        dst_for(remote_rank),
                        recv3_base.add(k * ct_bytes) as *const c_void,
                        ct_bytes,
                        comm_stream,
                        "cudaMemcpyAsync(butterfly_ag_i32_tp8_remote)",
                    )?;
                }
            }

            if let Some(rt) = rt_opt {
                cuda_check(
                    (rt.event_record)(rk.ev_slot_done[s], comm_stream),
                    "cudaEventRecord(butterfly_ag_i32_done)",
                )?;
            }
            self.slot_done_gate[s][rank].publish(ep);
            last_ep = ep;
            off += ct_i32;
        }

        Ok(DirectP2pButterflyTicket {
            rank,
            slot: s,
            epoch: last_ep,
            needs_wait: true,
        })
    }

    /// Lossless CE-DMA Butterfly `i32` AllGather supporting `world_size ∈ {2, 4, 8}`
    /// (Contract `C-402` / v0.2.2-beta7): delegates to [`Self::begin_all_gather_i32_slot`] +
    /// [`Self::wait_all_gather_i32`] using an auto-alternating slot for 100% compatibility.
    ///
    /// # Safety
    /// `in_shard_i32` (`shard_i32_elems` `i32`) and `out_full_i32`
    /// (`world_size * shard_i32_elems` `i32`) must be valid device pointers on `rank`'s GPU.
    pub unsafe fn all_gather_i32(
        &self,
        rank: usize,
        in_shard_i32: *const i32,
        out_full_i32: *mut i32,
        shard_i32_elems: usize,
        compute_stream: &CudaStream,
    ) -> Result<()> {
        if rank >= self.world_size {
            return Err(Sm75Error::InvalidConfig(format!(
                "DirectP2pButterflyArState::all_gather_i32 rank={rank} >= world_size={}",
                self.world_size
            )));
        }
        let seq = self.auto_slot_seq[rank].0.fetch_add(1, Ordering::Relaxed);
        let slot = (seq as usize) & (DIRECT_P2P_BUTTERFLY_SLOTS - 1);
        let ticket = self.begin_all_gather_i32_slot(
            rank,
            in_shard_i32,
            out_full_i32,
            shard_i32_elems,
            slot,
            compute_stream,
        )?;
        self.wait_all_gather_i32(ticket, compute_stream)
    }
}

/* ------------------------------------------------------------------------- */
/* 2. HostPinnedAsyncArEngine (Unified L3-Resident & Coarse Async AR Engine) */
/*    4-Slot Ring, 1..=16 Adaptive L3 Chunks, High-Priority D2H/H2D Streams, */
/*    2-Stage NUMA Reduction, Dedicated NUMA-Pinned `sm75-ar2mb-r{rank}`     */
/* ------------------------------------------------------------------------- */

/// 4-slot ring for [`HostPinnedAsyncArEngine`].
pub const HOST_PINNED_ASYNC_AR_SLOTS: usize = 4;
const HOST_PINNED_ASYNC_AR_SLOT_MASK: usize = HOST_PINNED_ASYNC_AR_SLOTS - 1;
/// Maximum pipelined chunk count for [`HostPinnedAsyncArEngine`] (`1..=16`, L3-resident).
pub const HOST_PINNED_ASYNC_AR_MAX_CHUNKS: usize = 16;
/// Default L3-resident target chunk size (`1 MiB` -> `5x chunk ~= 5 MiB` fits in CPU L3 on 4-ch DDR4).
pub const HOST_PINNED_ASYNC_AR_DEFAULT_CHUNK_BYTES: usize = 1024 * 1024;
const HOST_PINNED_ASYNC_AR_MIN_CHUNK_BYTES: usize = 64 * 1024;
const HOST_PINNED_ASYNC_AR_MAX_CHUNK_BYTES: usize = 16 * 1024 * 1024;

/// Backwards-compatible alias for [`HOST_PINNED_ASYNC_AR_SLOTS`].
pub const ASYNC_COARSE_AR_2MB_SLOTS: usize = HOST_PINNED_ASYNC_AR_SLOTS;
/// Maximum coarse chunk count for legacy `parse_async_coarse_ar_chunks_env` (`1..=4`).
pub const ASYNC_COARSE_AR_2MB_MAX_CHUNKS: usize = 4;
/// Default coarse chunk count for legacy `parse_async_coarse_ar_chunks_env`.
pub const ASYNC_COARSE_AR_2MB_DEFAULT_CHUNKS: usize = 2;

/// Parse `SM75_ASYNC_COARSE_AR_CHUNKS` clamped to `1..=4` (default: `2`).
pub fn parse_async_coarse_ar_chunks_env(raw: Option<&str>) -> usize {
    match raw.and_then(|s| s.trim().parse::<usize>().ok()) {
        Some(v) => v.clamp(1, ASYNC_COARSE_AR_2MB_MAX_CHUNKS),
        None => ASYNC_COARSE_AR_2MB_DEFAULT_CHUNKS,
    }
}

/// Parse `SM75_HOST_PINNED_AR_CHUNK_BYTES` clamped to `64 KiB ..= 16 MiB` (default: `1 MiB`).
pub fn parse_host_pinned_ar_chunk_bytes_env(raw: Option<&str>) -> usize {
    match raw.and_then(|s| s.trim().parse::<usize>().ok()) {
        Some(v) => v.clamp(
            HOST_PINNED_ASYNC_AR_MIN_CHUNK_BYTES,
            HOST_PINNED_ASYNC_AR_MAX_CHUNK_BYTES,
        ),
        None => HOST_PINNED_ASYNC_AR_DEFAULT_CHUNK_BYTES,
    }
}

/// Compute adaptive L3-resident chunk count in `1..=max_chunks` (`0` when `num_elems == 0`).
#[inline]
pub fn compute_adaptive_l3_chunks(
    num_elems: usize,
    target_chunk_bytes: usize,
    max_chunks: usize,
) -> usize {
    if num_elems == 0 {
        return 0;
    }
    if num_elems < 65_536 {
        return 1;
    }
    let cap = max_chunks.clamp(1, HOST_PINNED_ASYNC_AR_MAX_CHUNKS);
    let target = target_chunk_bytes.clamp(
        HOST_PINNED_ASYNC_AR_MIN_CHUNK_BYTES,
        HOST_PINNED_ASYNC_AR_MAX_CHUNK_BYTES,
    );
    let total_bytes = num_elems.saturating_mul(2);
    total_bytes.div_ceil(target).clamp(1, cap)
}

/// Adaptive L3-resident vs fixed chunking policy for [`HostPinnedAsyncArEngine`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HostPinnedChunkPolicy {
    /// Dynamically size chunks around `target_chunk_bytes` (default `1 MiB`) capped at
    /// `max_chunks` (default `16`), yielding 8-16 L3-resident chunks on 8-24 MiB prefill
    /// activations and 1-4 chunks on smaller payloads.
    AdaptiveL3 {
        target_chunk_bytes: usize,
        max_chunks: usize,
    },
    /// Fixed chunk count in `1..=16` (e.g. `2..=4` for coarse mode).
    Fixed(usize),
}

impl Default for HostPinnedChunkPolicy {
    fn default() -> Self {
        Self::AdaptiveL3 {
            target_chunk_bytes: HOST_PINNED_ASYNC_AR_DEFAULT_CHUNK_BYTES,
            max_chunks: HOST_PINNED_ASYNC_AR_MAX_CHUNKS,
        }
    }
}

fn default_host_pinned_chunk_policy_from_env() -> HostPinnedChunkPolicy {
    if let Ok(raw) = std::env::var("SM75_ASYNC_COARSE_AR_CHUNKS") {
        if let Ok(v) = raw.trim().parse::<usize>() {
            return HostPinnedChunkPolicy::Fixed(v.clamp(1, HOST_PINNED_ASYNC_AR_MAX_CHUNKS));
        }
    }
    let raw_bytes = std::env::var("SM75_HOST_PINNED_AR_CHUNK_BYTES").ok();
    HostPinnedChunkPolicy::AdaptiveL3 {
        target_chunk_bytes: parse_host_pinned_ar_chunk_bytes_env(raw_bytes.as_deref()),
        max_chunks: HOST_PINNED_ASYNC_AR_MAX_CHUNKS,
    }
}

struct Ar2MbTicketState {
    done: AtomicU8,
    err: Mutex<Option<String>>,
}

impl Ar2MbTicketState {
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

    fn finish_ok(&self, shared: &Ar2MbWorkerShared, epoch: u64) {
        let guard = shared.mu.lock().unwrap_or_else(|e| e.into_inner());
        self.done.store(1, Ordering::Release);
        let prev = shared.queued_epoch.load(Ordering::Relaxed);
        if epoch > prev {
            shared.queued_epoch.store(epoch, Ordering::Release);
        }
        shared.cv.notify_all();
        drop(guard);
    }

    fn finish_err(&self, shared: &Ar2MbWorkerShared, epoch: u64, msg: String) {
        *self.err.lock() = Some(msg);
        let guard = shared.mu.lock().unwrap_or_else(|e| e.into_inner());
        self.done.store(2, Ordering::Release);
        let prev = shared.queued_epoch.load(Ordering::Relaxed);
        if epoch > prev {
            shared.queued_epoch.store(epoch, Ordering::Release);
        }
        shared.cv.notify_all();
        drop(guard);
    }

    fn wait_queued(&self, shared: &Ar2MbWorkerShared) -> Result<()> {
        let mut status = self.done.load(Ordering::Acquire);
        if status == 0 {
            for _ in 0..FAST_WORKER_HANDOFF_SPINS {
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
                .clone()
                .unwrap_or_else(|| "HostPinnedAsyncArEngine failed".to_string());
            return Err(Sm75Error::Cuda { code: -1, msg });
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Ar2MbJobKind {
    AllReduceFp16 {
        in_ptr: usize,
        num_elems: usize,
        num_chunks: usize,
    },
    AllReduceInt8G128 {
        in_ptr: usize,
        num_elems: usize,
        num_chunks: usize,
        oneway_d2h: bool,
    },
    AllGatherI32 {
        in_tile_ptr: usize,
        total_shard_bytes: usize,
        tile_byte_off: usize,
        tile_bytes: usize,
    },
}

struct Ar2MbJob {
    kind: Ar2MbJobKind,
    rank: usize,
    out_ptr: usize,
    epoch: u64,
    ticket: Arc<Ar2MbTicketState>,
    owner: Weak<HostPinnedAsyncArEngine>,
}

struct Ar2MbWorkerQueue {
    jobs: VecDeque<Ar2MbJob>,
    shutdown: bool,
}

struct Ar2MbWorkerShared {
    mu: StdMutex<Ar2MbWorkerQueue>,
    cv: Condvar,
    has_work: AtomicBool,
    shutdown_flag: AtomicBool,
    queued_epoch: AtomicU64,
    slot_submitted_epoch: [AtomicU64; HOST_PINNED_ASYNC_AR_SLOTS],
    slot_in_ev_consumed: [AtomicU64; HOST_PINNED_ASYNC_AR_SLOTS],
}

impl Ar2MbWorkerShared {
    fn new(initial_epoch: u64) -> Self {
        Self {
            mu: StdMutex::new(Ar2MbWorkerQueue {
                jobs: VecDeque::new(),
                shutdown: false,
            }),
            cv: Condvar::new(),
            has_work: AtomicBool::new(false),
            shutdown_flag: AtomicBool::new(false),
            queued_epoch: AtomicU64::new(initial_epoch),
            slot_submitted_epoch: std::array::from_fn(|_| AtomicU64::new(0)),
            slot_in_ev_consumed: std::array::from_fn(|_| AtomicU64::new(initial_epoch)),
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
        for _ in 0..FAST_WORKER_HANDOFF_SPINS {
            std::hint::spin_loop();
            if self.slot_in_ev_consumed[slot].load(Ordering::Acquire) >= target_epoch {
                return Ok(());
            }
            if faulted.load(Ordering::Acquire) || self.shutdown_flag.load(Ordering::Acquire) {
                return Err(Sm75Error::Cuda {
                    code: -1,
                    msg: "HostPinnedAsyncArEngine aborted while waiting for slot event reuse"
                        .to_string(),
                });
            }
        }
        let mut guard = self.mu.lock().unwrap_or_else(|e| e.into_inner());
        while self.slot_in_ev_consumed[slot].load(Ordering::Acquire) < target_epoch {
            if faulted.load(Ordering::Acquire) || guard.shutdown {
                return Err(Sm75Error::Cuda {
                    code: -1,
                    msg: "HostPinnedAsyncArEngine aborted while waiting for slot event reuse"
                        .to_string(),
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

    fn wait_for_queued_epoch(&self, target_epoch: u64) {
        if target_epoch == 0 || self.queued_epoch.load(Ordering::Acquire) >= target_epoch {
            return;
        }
        for _ in 0..FAST_WORKER_HANDOFF_SPINS {
            std::hint::spin_loop();
            if self.queued_epoch.load(Ordering::Acquire) >= target_epoch {
                return;
            }
        }
        let mut guard = self.mu.lock().unwrap_or_else(|e| e.into_inner());
        while self.queued_epoch.load(Ordering::Acquire) < target_epoch && !guard.shutdown {
            guard = self.cv.wait(guard).unwrap_or_else(|e| e.into_inner());
        }
    }
}

struct Ar2MbBgWorker {
    shared: Arc<Ar2MbWorkerShared>,
    handle: Option<JoinHandle<()>>,
}

impl Ar2MbBgWorker {
    fn spawn(
        rank: usize,
        device_id: i32,
        numa_node: i32,
        is_real_cuda: bool,
        initial_epoch: u64,
    ) -> Result<Self> {
        let shared = Arc::new(Ar2MbWorkerShared::new(initial_epoch));
        let shared_bg = Arc::clone(&shared);
        let handle = thread::Builder::new()
            .name(format!("sm75-ar2mb-r{rank}"))
            .spawn(move || {
                let _ = bind_current_thread_to_numa_node(numa_node);
                let init_err = if is_real_cuda {
                    match standalone_cudart() {
                        Some(rt) => {
                            let rc = unsafe { (rt.set_device)(device_id) };
                            if rc != CUDA_SUCCESS {
                                Some(format!(
                                    "cudaSetDevice({device_id}) failed in ar2mb worker r{rank}: rc={rc}"
                                ))
                            } else {
                                None
                            }
                        }
                        None => Some(format!("libcudart.so unavailable in ar2mb worker r{rank}")),
                    }
                } else {
                    None
                };

                loop {
                    let job = {
                        if !shared_bg.has_work.load(Ordering::Acquire)
                            && !shared_bg.shutdown_flag.load(Ordering::Acquire)
                        {
                            for _ in 0..FAST_WORKER_HANDOFF_SPINS {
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
                    let slot = (job.epoch as usize) & HOST_PINNED_ASYNC_AR_SLOT_MASK;
                    if let Some(ref msg) = init_err {
                        if let Some(state) = job.owner.upgrade() {
                            state.abort();
                        }
                        shared_bg.mark_in_ev_consumed(slot, job.epoch);
                        job.ticket.finish_err(&shared_bg, job.epoch, msg.clone());
                        continue;
                    }
                    let Some(state) = job.owner.upgrade() else {
                        shared_bg.mark_in_ev_consumed(slot, job.epoch);
                        job.ticket.finish_err(
                            &shared_bg,
                            job.epoch,
                            "HostPinnedAsyncArEngine dropped before job executed".to_string(),
                        );
                        continue;
                    };
                    if state.is_aborted() {
                        shared_bg.mark_in_ev_consumed(slot, job.epoch);
                        job.ticket.finish_err(
                            &shared_bg,
                            job.epoch,
                            "HostPinnedAsyncArEngine aborted before job executed".to_string(),
                        );
                        continue;
                    }
                    let exec_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| unsafe {
                        match job.kind {
                            Ar2MbJobKind::AllReduceFp16 {
                                in_ptr,
                                num_elems,
                                num_chunks,
                            } => state.exec_ar_job_on_worker(
                                job.rank,
                                in_ptr as *const c_void,
                                job.out_ptr as *mut c_void,
                                num_elems,
                                num_chunks,
                                job.epoch,
                                &shared_bg,
                            ),
                            Ar2MbJobKind::AllReduceInt8G128 {
                                in_ptr,
                                num_elems,
                                num_chunks,
                                oneway_d2h,
                            } => state.exec_ar_int8_job_on_worker(
                                job.rank,
                                in_ptr as *const c_void,
                                job.out_ptr as *mut c_void,
                                num_elems,
                                num_chunks,
                                oneway_d2h,
                                job.epoch,
                                &shared_bg,
                            ),
                            Ar2MbJobKind::AllGatherI32 {
                                in_tile_ptr,
                                total_shard_bytes,
                                tile_byte_off,
                                tile_bytes,
                            } => state.exec_ag_i32_job_on_worker(
                                job.rank,
                                in_tile_ptr as *const c_void,
                                job.out_ptr as *mut c_void,
                                total_shard_bytes,
                                tile_byte_off,
                                tile_bytes,
                                job.epoch,
                                &shared_bg,
                            ),
                        }
                    }));
                    match exec_res {
                        Ok(Ok(())) => {
                            shared_bg.mark_in_ev_consumed(slot, job.epoch);
                            job.ticket.finish_ok(&shared_bg, job.epoch);
                        }
                        Ok(Err(err)) => {
                            state.abort();
                            shared_bg.mark_in_ev_consumed(slot, job.epoch);
                            job.ticket
                                .finish_err(&shared_bg, job.epoch, err.to_string());
                        }
                        Err(_) => {
                            state.abort();
                            shared_bg.mark_in_ev_consumed(slot, job.epoch);
                            job.ticket.finish_err(
                                &shared_bg,
                                job.epoch,
                                "sm75-ar2mb worker panicked during collective execution"
                                    .to_string(),
                            );
                        }
                    }
                }
            })
            .map_err(|e| Sm75Error::Cuda {
                code: -1,
                msg: format!("failed to spawn Ar2MbBgWorker(r{rank}): {e}"),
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
            let drained: Vec<Ar2MbJob> = guard.jobs.drain(..).collect();
            self.shared.cv.notify_all();
            drained
        };
        for job in pending {
            let slot = (job.epoch as usize) & HOST_PINNED_ASYNC_AR_SLOT_MASK;
            self.shared.mark_in_ev_consumed(slot, job.epoch);
            job.ticket.finish_err(
                &self.shared,
                job.epoch,
                "HostPinnedAsyncArEngine shut down before job executed".to_string(),
            );
        }
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

impl Drop for Ar2MbBgWorker {
    fn drop(&mut self) {
        self.shutdown();
    }
}

/// Async completion ticket returned by [`HostPinnedAsyncArEngine::submit_allreduce_fp16`] and
/// [`HostPinnedAsyncArEngine::submit_all_gather_i32_async`].
pub struct HostPinnedAsyncArTicket {
    rank: usize,
    epoch: u64,
    slot: usize,
    num_chunks: usize,
    async_state: Option<(Arc<Ar2MbWorkerShared>, Arc<Ar2MbTicketState>)>,
}

/// Backwards-compatible alias for [`HostPinnedAsyncArTicket`].
pub type AsyncCoarseAr2MbTicket = HostPinnedAsyncArTicket;

impl HostPinnedAsyncArTicket {
    #[inline]
    pub fn rank(&self) -> usize {
        self.rank
    }

    #[inline]
    pub fn epoch(&self) -> u64 {
        self.epoch
    }

    #[inline]
    pub fn slot(&self) -> usize {
        self.slot
    }

    #[inline]
    pub fn num_chunks(&self) -> usize {
        self.num_chunks
    }

    #[inline]
    pub fn is_sync_completed(&self) -> bool {
        self.async_state.is_none()
    }

    #[inline]
    pub fn is_ready(&self) -> bool {
        match &self.async_state {
            None => true,
            Some((_, ticket)) => ticket.is_done(),
        }
    }
}

/// Lazy per-rank bounded device-side INT8 staging ring (`4` D2H + `4` H2D slots ×
/// `1,081,344 B` = `8.25 MiB/GPU`). Allocated only on first opt-in INT8 AR call so default
/// `PrecisionMode::Fp16Quality` pays `0 B` VRAM.
struct Int8ArRankRing {
    d2h_bufs: [OwnedDeviceBytes; INT8_AR_RING_SLOTS],
    h2d_bufs: [OwnedDeviceBytes; INT8_AR_RING_SLOTS],
    aot: Option<Arc<C202AotSymbols>>,
}

impl Int8ArRankRing {
    fn allocate(is_real_cuda: bool, device_id: i32) -> Result<Self> {
        let aot = if is_real_cuda {
            let syms = get_or_load_c202_aot_symbols().ok_or_else(|| Sm75Error::Cuda {
                code: -2,
                msg: "HostPinnedAsyncArEngine(INT8) missing libvllm_sm75_aot.so symbols"
                    .to_string(),
            })?;
            if !syms.has_int8_ar_symbols() {
                return Err(Sm75Error::Cuda {
                    code: -2,
                    msg: "HostPinnedAsyncArEngine(INT8) missing Pillar-A INT8 AR AOT symbols"
                        .to_string(),
                });
            }
            Some(syms)
        } else {
            None
        };
        let slot_bytes = int8_ar_packed_bytes(INT8_AR_RING_SLOT_MAX_ELEMS);
        let mut d2h_vec = Vec::with_capacity(INT8_AR_RING_SLOTS);
        let mut h2d_vec = Vec::with_capacity(INT8_AR_RING_SLOTS);
        for _ in 0..INT8_AR_RING_SLOTS {
            d2h_vec.push(OwnedDeviceBytes::allocate_standalone(
                is_real_cuda,
                device_id,
                slot_bytes,
            )?);
            h2d_vec.push(OwnedDeviceBytes::allocate_standalone(
                is_real_cuda,
                device_id,
                slot_bytes,
            )?);
        }
        let d2h_bufs: [OwnedDeviceBytes; INT8_AR_RING_SLOTS] = d2h_vec
            .try_into()
            .map_err(|_| Sm75Error::InvalidConfig("int8_ar d2h_bufs init failed".into()))?;
        let h2d_bufs: [OwnedDeviceBytes; INT8_AR_RING_SLOTS] = h2d_vec
            .try_into()
            .map_err(|_| Sm75Error::InvalidConfig("int8_ar h2d_bufs init failed".into()))?;
        Ok(Self {
            d2h_bufs,
            h2d_bufs,
            aot,
        })
    }
}

static HOST_PINNED_ASYNC_AR_REGISTRY: OnceLock<
    Mutex<HashMap<Vec<i32>, Arc<HostPinnedAsyncArEngine>>>,
> = OnceLock::new();

/// Unified parameterized async HostPinned AllReduce & bitwise-exact `i32` AllGather engine
/// (`world_size in {2, 4, 8}`, 100% lossless FP16+FP32 balanced SIMD `(a+b)+(c+d)`, zero INT8):
/// - Adaptive L3-resident chunking (`~1 MiB/chunk` -> `8-16` chunks on non-Switch 4-ch DDR4 hosts
///   so `5x chunk` fits in CPU L3 cache) OR explicit fixed `1..=16` chunks (e.g. `2..=4` coarse).
/// - Dedicated NUMA-pinned background thread `sm75-ar2mb-r{rank}` executing wraparound check,
///   per-chunk D2H on high-priority `stream_d2h`, AVX-512F/AVX2+F16C balanced FP32 reduction
///   (with 2-stage NUMA reduction on multi-socket hosts), and per-chunk H2D on high-priority
///   `stream_h2d` — ZERO spin barriers on the main CUDA launch thread!
/// - `wait_ticket` fences `consume_stream` via `cudaStreamWaitEvent(ev_done[slot])` (zero host
///   stall when overlapped behind sibling microbatch compute).
pub struct HostPinnedAsyncArEngine {
    // Declared FIRST so worker threads shut down and join before pinned/CUDA resources drop.
    workers: [Mutex<Option<Ar2MbBgWorker>>; MAX_P2P_PEERS],
    device_ids: Vec<i32>,
    world_size: usize,
    cap_elems: usize,
    is_real_cuda: bool,
    async_enabled: AtomicBool,
    /// `0` => `AdaptiveL3` using `target_chunk_bytes` + `max_adaptive_chunks`; `1..=16` => `Fixed(n)`.
    fixed_chunks: AtomicUsize,
    target_chunk_bytes: AtomicUsize,
    max_adaptive_chunks: AtomicUsize,
    faulted: Arc<AtomicBool>,
    rank_numa_nodes: Vec<i32>,
    rank_socket_idx: Vec<usize>,
    rank_local_idx: Vec<usize>,
    socket_members: Vec<Vec<usize>>,
    num_sockets: usize,
    host_in: [Vec<PortablePinnedBytes>; HOST_PINNED_ASYNC_AR_SLOTS],
    socket_partials: Option<[Vec<PortablePinnedBytes>; HOST_PINNED_ASYNC_AR_SLOTS]>,
    host_out: [PortablePinnedBytes; HOST_PINNED_ASYNC_AR_SLOTS],
    ranks: Vec<HostPinnedRankCuda<HOST_PINNED_ASYNC_AR_MAX_CHUNKS, HOST_PINNED_ASYNC_AR_SLOTS>>,
    // Declared AFTER `ranks` so CUDA streams sync & destroy before ring buffers free on Drop.
    int8_rings: [Mutex<Option<Arc<Int8ArRankRing>>>; MAX_P2P_PEERS],
    rank_epoch: [CacheAlignedAtomicU64; MAX_P2P_PEERS],
    d2h_ready: Box<
        [[[CacheAlignedAtomicU64; MAX_P2P_PEERS]; HOST_PINNED_ASYNC_AR_MAX_CHUNKS];
            HOST_PINNED_ASYNC_AR_SLOTS],
    >,
    socket_reduce_ready: Box<
        [[[CacheAlignedAtomicU64; MAX_P2P_PEERS]; HOST_PINNED_ASYNC_AR_MAX_CHUNKS];
            HOST_PINNED_ASYNC_AR_SLOTS],
    >,
    reduce_ready: Box<
        [[[CacheAlignedAtomicU64; MAX_P2P_PEERS]; HOST_PINNED_ASYNC_AR_MAX_CHUNKS];
            HOST_PINNED_ASYNC_AR_SLOTS],
    >,
    slot_h2d_done: Box<[[CacheAlignedAtomicU64; MAX_P2P_PEERS]; HOST_PINNED_ASYNC_AR_SLOTS]>,
}

/// Backwards-compatible alias for [`HostPinnedAsyncArEngine`].
pub type AsyncCoarseAr2MbWorker = HostPinnedAsyncArEngine;

impl std::fmt::Debug for HostPinnedAsyncArEngine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HostPinnedAsyncArEngine")
            .field("device_ids", &self.device_ids)
            .field("world_size", &self.world_size)
            .field("cap_elems", &self.cap_elems)
            .field("chunk_policy", &self.chunk_policy())
            .field("num_sockets", &self.num_sockets)
            .field("async_enabled", &self.async_enabled())
            .field("is_real_cuda", &self.is_real_cuda)
            .finish()
    }
}

impl HostPinnedAsyncArEngine {
    /// Obtain or initialize the process-wide shared [`HostPinnedAsyncArEngine`] for `device_ids`
    /// (`world_size in {2, 4, 8}`) with auto-detected NUMA topology and default L3-resident
    /// adaptive chunking (overridable via `SM75_HOST_PINNED_AR_CHUNK_BYTES` or
    /// `SM75_ASYNC_COARSE_AR_CHUNKS`).
    pub fn get_or_init_for_group(
        runtime: &CudaRuntime,
        device_ids: &[i32],
        cap_elems: usize,
    ) -> Result<Arc<Self>> {
        let detected_numa = query_device_numa_nodes(runtime, device_ids);
        Self::get_or_init_with_policy(
            runtime,
            device_ids,
            cap_elems,
            &detected_numa,
            default_host_pinned_chunk_policy_from_env(),
        )
    }

    /// Obtain or initialize the process-wide shared [`HostPinnedAsyncArEngine`] with explicit
    /// NUMA node mapping and [`HostPinnedChunkPolicy`] (`AdaptiveL3` or `Fixed`).
    pub fn get_or_init_with_policy(
        runtime: &CudaRuntime,
        device_ids: &[i32],
        cap_elems: usize,
        numa_nodes: &[i32],
        policy: HostPinnedChunkPolicy,
    ) -> Result<Arc<Self>> {
        let tp = device_ids.len();
        if !matches!(tp, 2 | 4 | 8) {
            return Err(Sm75Error::InvalidConfig(format!(
                "HostPinnedAsyncArEngine requires world_size in {{2, 4, 8}}, got {tp}"
            )));
        }
        let rank_numa_nodes: Vec<i32> = if numa_nodes.len() == tp {
            numa_nodes.iter().map(|&n| n.max(0)).collect()
        } else {
            vec![0; tp]
        };
        let aligned_cap = (cap_elems.max(65_536) + 255) & !255usize;
        let is_real_cuda = !runtime.is_mock();
        let key = device_ids.to_vec();
        let registry =
            HOST_PINNED_ASYNC_AR_REGISTRY.get_or_init(|| Mutex::new(HashMap::new()));
        let mut guard = registry.lock();
        if let Some(existing) = guard.get(&key) {
            if existing.cap_elems >= aligned_cap
                && existing.is_real_cuda == is_real_cuda
                && existing.rank_numa_nodes == rank_numa_nodes
                && !existing.is_aborted()
            {
                existing.set_chunk_policy(policy);
                return Ok(Arc::clone(existing));
            }
        }

        // Partition ranks into deterministic socket groups ordered by NUMA node ID.
        let mut by_numa: BTreeMap<i32, Vec<usize>> = BTreeMap::new();
        for (rank, &node) in rank_numa_nodes.iter().enumerate() {
            by_numa.entry(node).or_default().push(rank);
        }
        let socket_numa_ids: Vec<i32> = by_numa.keys().copied().collect();
        let socket_members: Vec<Vec<usize>> = by_numa.into_values().collect();
        let num_sockets = socket_members.len().max(1);
        let mut rank_socket_idx = vec![0usize; tp];
        let mut rank_local_idx = vec![0usize; tp];
        for (s_idx, members) in socket_members.iter().enumerate() {
            for (loc_idx, &r) in members.iter().enumerate() {
                rank_socket_idx[r] = s_idx;
                rank_local_idx[r] = loc_idx;
            }
        }
        let use_two_stage = num_sockets > 1 && socket_members.iter().all(|m| m.len() >= 2);

        let buf_bytes = aligned_cap.checked_mul(2).ok_or_else(|| {
            Sm75Error::InvalidConfig("HostPinnedAsyncArEngine cap_elems overflow".to_string())
        })?;
        let mut host_in_slots = Vec::with_capacity(HOST_PINNED_ASYNC_AR_SLOTS);
        for _ in 0..HOST_PINNED_ASYNC_AR_SLOTS {
            let mut slot_vec = Vec::with_capacity(tp);
            for r in 0..tp {
                slot_vec.push(PortablePinnedBytes::allocate_on_numa(
                    runtime,
                    buf_bytes,
                    Some(rank_numa_nodes[r]),
                )?);
            }
            host_in_slots.push(slot_vec);
        }
        let host_in: [Vec<PortablePinnedBytes>; HOST_PINNED_ASYNC_AR_SLOTS] = host_in_slots
            .try_into()
            .map_err(|_| Sm75Error::InvalidConfig("ar2mb host_in slot init failed".into()))?;

        let socket_partials = if use_two_stage {
            let mut partial_slots = Vec::with_capacity(HOST_PINNED_ASYNC_AR_SLOTS);
            for _ in 0..HOST_PINNED_ASYNC_AR_SLOTS {
                let mut sock_vec = Vec::with_capacity(num_sockets);
                for &node_id in &socket_numa_ids {
                    sock_vec.push(PortablePinnedBytes::allocate_on_numa(
                        runtime,
                        buf_bytes,
                        Some(node_id),
                    )?);
                }
                partial_slots.push(sock_vec);
            }
            let arr: [Vec<PortablePinnedBytes>; HOST_PINNED_ASYNC_AR_SLOTS] = partial_slots
                .try_into()
                .map_err(|_| {
                    Sm75Error::InvalidConfig("ar2mb socket_partials slot init failed".into())
                })?;
            Some(arr)
        } else {
            None
        };

        let mut host_out_slots = Vec::with_capacity(HOST_PINNED_ASYNC_AR_SLOTS);
        for s in 0..HOST_PINNED_ASYNC_AR_SLOTS {
            let out_node = socket_numa_ids.get(s % num_sockets).copied();
            host_out_slots.push(PortablePinnedBytes::allocate_on_numa(
                runtime,
                buf_bytes,
                out_node,
            )?);
        }
        let host_out: [PortablePinnedBytes; HOST_PINNED_ASYNC_AR_SLOTS] = host_out_slots
            .try_into()
            .map_err(|_| Sm75Error::InvalidConfig("ar2mb host_out slot init failed".into()))?;

        let mut ranks = Vec::with_capacity(tp);
        for &dev in device_ids {
            ranks.push(HostPinnedRankCuda::create(runtime, dev)?);
        }

        let d2h_ready = Box::new(std::array::from_fn(|_| {
            std::array::from_fn(|_| std::array::from_fn(|_| CacheAlignedAtomicU64::new(0)))
        }));
        let socket_reduce_ready = Box::new(std::array::from_fn(|_| {
            std::array::from_fn(|_| std::array::from_fn(|_| CacheAlignedAtomicU64::new(0)))
        }));
        let reduce_ready = Box::new(std::array::from_fn(|_| {
            std::array::from_fn(|_| std::array::from_fn(|_| CacheAlignedAtomicU64::new(0)))
        }));
        let slot_h2d_done = Box::new(std::array::from_fn(|_| {
            std::array::from_fn(|_| CacheAlignedAtomicU64::new(0))
        }));

        let (init_fixed, init_target, init_max) = match policy {
            HostPinnedChunkPolicy::AdaptiveL3 {
                target_chunk_bytes,
                max_chunks,
            } => (
                0usize,
                target_chunk_bytes.clamp(
                    HOST_PINNED_ASYNC_AR_MIN_CHUNK_BYTES,
                    HOST_PINNED_ASYNC_AR_MAX_CHUNK_BYTES,
                ),
                max_chunks.clamp(1, HOST_PINNED_ASYNC_AR_MAX_CHUNKS),
            ),
            HostPinnedChunkPolicy::Fixed(n) => (
                n.clamp(1, HOST_PINNED_ASYNC_AR_MAX_CHUNKS),
                HOST_PINNED_ASYNC_AR_DEFAULT_CHUNK_BYTES,
                HOST_PINNED_ASYNC_AR_MAX_CHUNKS,
            ),
        };

        let state = Arc::new(Self {
            workers: std::array::from_fn(|_| Mutex::new(None)),
            device_ids: key.clone(),
            world_size: tp,
            cap_elems: aligned_cap,
            is_real_cuda,
            async_enabled: AtomicBool::new(host_comm_async_from_env()),
            fixed_chunks: AtomicUsize::new(init_fixed),
            target_chunk_bytes: AtomicUsize::new(init_target),
            max_adaptive_chunks: AtomicUsize::new(init_max),
            faulted: Arc::new(AtomicBool::new(false)),
            rank_numa_nodes,
            rank_socket_idx,
            rank_local_idx,
            socket_members,
            num_sockets,
            host_in,
            socket_partials,
            host_out,
            ranks,
            int8_rings: std::array::from_fn(|_| Mutex::new(None)),
            rank_epoch: std::array::from_fn(|_| CacheAlignedAtomicU64::new(0)),
            d2h_ready,
            socket_reduce_ready,
            reduce_ready,
            slot_h2d_done,
        });
        guard.insert(key, Arc::clone(&state));
        Ok(state)
    }

    #[inline]
    pub fn abort(&self) {
        self.faulted.store(true, Ordering::Release);
        for r in 0..self.world_size {
            let shared = {
                let guard = self.workers[r].lock();
                guard.as_ref().map(|w| Arc::clone(&w.shared))
            };
            if let Some(shared) = shared {
                let _mu = shared.mu.lock().unwrap_or_else(|e| e.into_inner());
                shared.cv.notify_all();
            }
        }
    }

    #[inline]
    pub fn fault_flag(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.faulted)
    }

    #[inline]
    pub fn is_aborted(&self) -> bool {
        self.faulted.load(Ordering::Acquire)
    }

    #[inline]
    pub fn world_size(&self) -> usize {
        self.world_size
    }

    #[inline]
    pub fn cap_elems(&self) -> usize {
        self.cap_elems
    }

    #[inline]
    pub fn ring_slots(&self) -> usize {
        HOST_PINNED_ASYNC_AR_SLOTS
    }

    #[inline]
    pub fn device_ids(&self) -> &[i32] {
        &self.device_ids
    }

    #[inline]
    pub fn is_real_cuda(&self) -> bool {
        self.is_real_cuda
    }

    fn get_or_init_int8_ring(&self, rank: usize) -> Result<Arc<Int8ArRankRing>> {
        if rank >= self.world_size {
            return Err(Sm75Error::InvalidConfig(format!(
                "HostPinnedAsyncArEngine::get_or_init_int8_ring rank={rank} >= world_size={}",
                self.world_size
            )));
        }
        let mut guard = self.int8_rings[rank].lock();
        if let Some(ref ring) = *guard {
            return Ok(Arc::clone(ring));
        }
        let ring = Arc::new(Int8ArRankRing::allocate(
            self.is_real_cuda,
            self.device_ids[rank],
        )?);
        *guard = Some(Arc::clone(&ring));
        Ok(ring)
    }

    #[inline]
    pub fn num_sockets(&self) -> usize {
        self.num_sockets
    }

    #[inline]
    pub fn uses_two_stage_numa_reduce(&self) -> bool {
        self.socket_partials.is_some()
    }

    #[inline]
    pub fn rank_numa_nodes(&self) -> &[i32] {
        &self.rank_numa_nodes
    }

    /// Touch rank `rank`'s pinned slices on the calling thread to warm NUMA-local pages and TLBs.
    pub fn first_touch_rank_slice(&self, rank: usize) {
        if rank >= self.world_size {
            return;
        }
        let slice_bytes = (self.cap_elems / self.world_size).saturating_mul(2);
        let slice_off = rank.saturating_mul(slice_bytes);
        for slot in 0..HOST_PINNED_ASYNC_AR_SLOTS {
            self.host_in[slot][rank].first_touch_slice(0, self.cap_elems.saturating_mul(2));
            self.host_out[slot].first_touch_slice(slice_off, slice_bytes);
            if let Some(ref partials) = self.socket_partials {
                let s_idx = self.rank_socket_idx[rank];
                let sock_len = self.socket_members[s_idx].len().max(1);
                let loc_bytes = (self.cap_elems / sock_len).saturating_mul(2);
                let loc_off = self.rank_local_idx[rank].saturating_mul(loc_bytes);
                partials[slot][s_idx].first_touch_slice(loc_off, loc_bytes);
            }
        }
    }

    #[inline]
    pub fn chunk_policy(&self) -> HostPinnedChunkPolicy {
        let fixed = self.fixed_chunks.load(Ordering::Acquire);
        if fixed > 0 {
            HostPinnedChunkPolicy::Fixed(fixed.clamp(1, HOST_PINNED_ASYNC_AR_MAX_CHUNKS))
        } else {
            HostPinnedChunkPolicy::AdaptiveL3 {
                target_chunk_bytes: self.target_chunk_bytes.load(Ordering::Acquire),
                max_chunks: self.max_adaptive_chunks.load(Ordering::Acquire),
            }
        }
    }

    pub fn set_chunk_policy(&self, policy: HostPinnedChunkPolicy) {
        match policy {
            HostPinnedChunkPolicy::AdaptiveL3 {
                target_chunk_bytes,
                max_chunks,
            } => {
                self.target_chunk_bytes.store(
                    target_chunk_bytes.clamp(
                        HOST_PINNED_ASYNC_AR_MIN_CHUNK_BYTES,
                        HOST_PINNED_ASYNC_AR_MAX_CHUNK_BYTES,
                    ),
                    Ordering::Release,
                );
                self.max_adaptive_chunks.store(
                    max_chunks.clamp(1, HOST_PINNED_ASYNC_AR_MAX_CHUNKS),
                    Ordering::Release,
                );
                self.fixed_chunks.store(0, Ordering::Release);
            }
            HostPinnedChunkPolicy::Fixed(n) => {
                self.fixed_chunks.store(
                    n.clamp(1, HOST_PINNED_ASYNC_AR_MAX_CHUNKS),
                    Ordering::Release,
                );
            }
        }
    }

    #[inline]
    pub fn target_chunk_bytes(&self) -> usize {
        self.target_chunk_bytes.load(Ordering::Acquire)
    }

    #[inline]
    pub fn num_chunks(&self) -> usize {
        let fixed = self.fixed_chunks.load(Ordering::Acquire);
        if fixed > 0 {
            fixed
        } else {
            self.max_adaptive_chunks.load(Ordering::Acquire)
        }
    }

    /// Pin this engine to a fixed chunk count in `1..=16`.
    pub fn set_num_chunks(&self, chunks: usize) {
        self.set_chunk_policy(HostPinnedChunkPolicy::Fixed(chunks));
    }

    #[inline]
    pub fn async_enabled(&self) -> bool {
        self.async_enabled.load(Ordering::Acquire)
    }

    pub fn set_async_enabled(&self, enabled: bool) {
        self.async_enabled.store(enabled, Ordering::Release);
    }

    /// Compute the effective chunk count used for `num_elems` FP16 elements under the active
    /// [`HostPinnedChunkPolicy`].
    #[inline]
    pub fn effective_chunks(&self, num_elems: usize) -> usize {
        if num_elems == 0 {
            0
        } else if num_elems < 65_536 {
            1
        } else {
            let fixed = self.fixed_chunks.load(Ordering::Acquire);
            if fixed > 0 {
                fixed.clamp(1, HOST_PINNED_ASYNC_AR_MAX_CHUNKS)
            } else {
                compute_adaptive_l3_chunks(
                    num_elems,
                    self.target_chunk_bytes.load(Ordering::Acquire),
                    self.max_adaptive_chunks.load(Ordering::Acquire),
                )
            }
        }
    }

    fn get_or_spawn_worker(&self, rank: usize) -> Result<Arc<Ar2MbWorkerShared>> {
        let mut guard = self.workers[rank].lock();
        if let Some(worker) = guard.as_ref() {
            return Ok(Arc::clone(&worker.shared));
        }
        let initial_epoch = self.rank_epoch[rank].0.load(Ordering::Acquire);
        let worker = Ar2MbBgWorker::spawn(
            rank,
            self.device_ids[rank],
            self.rank_numa_nodes.get(rank).copied().unwrap_or(0),
            self.is_real_cuda,
            initial_epoch,
        )?;
        let shared = Arc::clone(&worker.shared);
        *guard = Some(worker);
        Ok(shared)
    }

    fn mark_worker_in_ev_consumed_if_spawned(&self, rank: usize, slot: usize, epoch: u64) {
        let shared = {
            let guard = self.workers[rank].lock();
            guard.as_ref().map(|w| Arc::clone(&w.shared))
        };
        if let Some(shared) = shared {
            shared.mark_in_ev_consumed(slot, epoch);
        }
    }

    fn wait_all_worker_slots_if_spawned(&self, rank: usize) {
        let shared = {
            let guard = self.workers[rank].lock();
            guard.as_ref().map(|w| Arc::clone(&w.shared))
        };
        if let Some(shared) = shared {
            let max_submitted = shared
                .slot_submitted_epoch
                .iter()
                .map(|a| a.load(Ordering::Acquire))
                .max()
                .unwrap_or(0);
            if max_submitted > 0 {
                shared.wait_for_queued_epoch(max_submitted);
            }
        }
    }

    unsafe fn wait_prev_slot_wraparound(&self, rank: usize, slot: usize, epoch: u64) -> Result<()> {
        if epoch <= HOST_PINNED_ASYNC_AR_SLOTS as u64 {
            return Ok(());
        }
        let tp = self.world_size;
        let prev_ep = epoch - HOST_PINNED_ASYNC_AR_SLOTS as u64;
        if self.is_real_cuda {
            let rt = standalone_cudart().ok_or_else(|| Sm75Error::Cuda {
                code: -1,
                msg: "libcudart.so unavailable in HostPinnedAsyncArEngine::wait_prev_slot_wraparound"
                    .to_string(),
            })?;
            fast_event_sync(
                rt,
                self.ranks[rank].ev_done[slot],
                "cudaEventSynchronize(ar2mb_prev_slot_done)",
            )?;
        }
        self.slot_h2d_done[slot][rank]
            .0
            .store(prev_ep, Ordering::Release);
        for peer in 0..tp {
            wait_epoch_abortable(
                &self.slot_h2d_done[slot][peer].0,
                prev_ep,
                &self.faulted,
                "ar2mb_prev_slot",
            )?;
        }
        Ok(())
    }

    unsafe fn enqueue_ar_d2h_chunks(
        &self,
        rank: usize,
        slot: usize,
        epoch: u64,
        in_ptr: *const c_void,
        num_elems: usize,
        num_chunks: usize,
        shared: Option<&Ar2MbWorkerShared>,
    ) -> Result<()> {
        let dst_base = self.host_in[slot][rank].as_mut_void();
        if self.is_real_cuda {
            let rt = standalone_cudart().ok_or_else(|| Sm75Error::Cuda {
                code: -1,
                msg: "libcudart.so unavailable in HostPinnedAsyncArEngine::enqueue_ar_d2h_chunks"
                    .to_string(),
            })?;
            let rk = &self.ranks[rank];
            cuda_check(
                (rt.stream_wait_event)(rk.stream_d2h, rk.ev_ready[slot], 0),
                "cudaStreamWaitEvent(ar2mb_d2h)",
            )?;
            if let Some(sh) = shared {
                sh.mark_in_ev_consumed(slot, epoch);
            }
            for c in 0..num_chunks {
                let (c_start, c_end) =
                    compute_aligned_chunk_bounds(num_elems, num_chunks, c, 16);
                let c_bytes = (c_end - c_start) * 2;
                if c_bytes > 0 {
                    let src = (in_ptr as *const u8).add(c_start * 2) as *const c_void;
                    let dst = (dst_base as *mut u8).add(c_start * 2) as *mut c_void;
                    cuda_check(
                        (rt.memcpy_async)(
                            dst,
                            src,
                            c_bytes,
                            CUDA_MEMCPY_DEVICE_TO_HOST,
                            rk.stream_d2h,
                        ),
                        "cudaMemcpyAsync(ar2mb_d2h)",
                    )?;
                }
                cuda_check(
                    (rt.event_record)(rk.ev_d2h[slot][c], rk.stream_d2h),
                    "cudaEventRecord(ar2mb_d2h_chunk)",
                )?;
            }
        } else {
            if let Some(sh) = shared {
                sh.mark_in_ev_consumed(slot, epoch);
            }
            std::ptr::copy_nonoverlapping(
                in_ptr as *const u8,
                dst_base as *mut u8,
                num_elems * 2,
            );
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn exec_ar_job_on_worker(
        &self,
        rank: usize,
        in_ptr: *const c_void,
        out_ptr: *mut c_void,
        num_elems: usize,
        num_chunks: usize,
        epoch: u64,
        shared: &Ar2MbWorkerShared,
    ) -> Result<()> {
        let slot = (epoch as usize) & HOST_PINNED_ASYNC_AR_SLOT_MASK;
        self.wait_prev_slot_wraparound(rank, slot, epoch)?;
        self.enqueue_ar_d2h_chunks(rank, slot, epoch, in_ptr, num_elems, num_chunks, Some(shared))?;
        self.finish_reduce_h2d_impl(rank, out_ptr, num_elems, num_chunks, epoch, None)
    }

    unsafe fn finish_reduce_h2d_impl(
        &self,
        rank: usize,
        out_ptr: *mut c_void,
        num_elems: usize,
        num_chunks: usize,
        epoch: u64,
        wait_stream: Option<&CudaStream>,
    ) -> Result<()> {
        let tp = self.world_size;
        let slot = (epoch as usize) & HOST_PINNED_ASYNC_AR_SLOT_MASK;
        let mut in_ptrs = [std::ptr::null::<u16>(); MAX_P2P_PEERS];
        for r in 0..tp {
            in_ptrs[r] = self.host_in[slot][r].as_const_u16();
        }
        let host_out_u16 = self.host_out[slot].as_mut_u16();
        let host_out_void = self.host_out[slot].as_const_void();
        let rt_opt = if self.is_real_cuda {
            Some(standalone_cudart().ok_or_else(|| Sm75Error::Cuda {
                code: -1,
                msg: "libcudart.so unavailable in HostPinnedAsyncArEngine::finish".to_string(),
            })?)
        } else {
            None
        };
        let rk = &self.ranks[rank];

        for c in 0..num_chunks {
            let (c_start, c_end) = compute_aligned_chunk_bounds(num_elems, num_chunks, c, 16);
            let c_len = c_end - c_start;

            if let Some(rt) = rt_opt {
                fast_event_sync(
                    rt,
                    rk.ev_d2h[slot][c],
                    "cudaEventSynchronize(ar2mb_d2h_chunk)",
                )?;
            }

            self.d2h_ready[slot][c][rank]
                .0
                .store(epoch, Ordering::Release);

            if let Some(ref partials) = self.socket_partials {
                // 2-stage NUMA-aware reduction on multi-socket hosts (4x less cross-UPI traffic).
                let my_sock = self.rank_socket_idx[rank];
                let my_local = self.rank_local_idx[rank];
                let members = &self.socket_members[my_sock];
                for &peer in members {
                    wait_epoch_abortable(
                        &self.d2h_ready[slot][c][peer].0,
                        epoch,
                        &self.faulted,
                        "ar2mb_intra_socket_d2h_ready",
                    )?;
                }
                let mut local_ptrs = [std::ptr::null::<u16>(); MAX_P2P_PEERS];
                for (i, &r) in members.iter().enumerate() {
                    local_ptrs[i] = in_ptrs[r];
                }
                let (loc_s, loc_e) =
                    compute_aligned_chunk_bounds(c_len, members.len(), my_local, 16);
                let loc_len = loc_e - loc_s;
                if loc_len > 0 {
                    dispatch_reduce_f16_balanced(
                        &local_ptrs[..members.len()],
                        partials[slot][my_sock].as_mut_u16(),
                        c_start + loc_s,
                        loc_len,
                    );
                }
                self.socket_reduce_ready[slot][c][rank]
                    .0
                    .store(epoch, Ordering::Release);
                for peer in 0..tp {
                    wait_epoch_abortable(
                        &self.socket_reduce_ready[slot][c][peer].0,
                        epoch,
                        &self.faulted,
                        "ar2mb_cross_socket_partial_ready",
                    )?;
                }
                let mut sock_ptrs = [std::ptr::null::<u16>(); MAX_P2P_PEERS];
                for s in 0..self.num_sockets {
                    sock_ptrs[s] = partials[slot][s].as_const_u16();
                }
                let (rel_s, rel_e) = compute_aligned_chunk_bounds(c_len, tp, rank, 16);
                let slice_len = rel_e - rel_s;
                if slice_len > 0 {
                    dispatch_reduce_f16_balanced(
                        &sock_ptrs[..self.num_sockets],
                        host_out_u16,
                        c_start + rel_s,
                        slice_len,
                    );
                }
            } else {
                for peer in 0..tp {
                    wait_epoch_abortable(
                        &self.d2h_ready[slot][c][peer].0,
                        epoch,
                        &self.faulted,
                        "ar2mb_d2h_ready",
                    )?;
                }

                let (rel_s, rel_e) = compute_aligned_chunk_bounds(c_len, tp, rank, 16);
                let slice_start = c_start + rel_s;
                let slice_len = rel_e - rel_s;
                if slice_len > 0 {
                    dispatch_reduce_f16_balanced(
                        &in_ptrs[..tp],
                        host_out_u16,
                        slice_start,
                        slice_len,
                    );
                }
            }

            self.reduce_ready[slot][c][rank]
                .0
                .store(epoch, Ordering::Release);
            for peer in 0..tp {
                wait_epoch_abortable(
                    &self.reduce_ready[slot][c][peer].0,
                    epoch,
                    &self.faulted,
                    "ar2mb_reduce_ready",
                )?;
            }

            let c_bytes = c_len * 2;
            if c_bytes > 0 {
                let src = (host_out_void as *const u8).add(c_start * 2) as *const c_void;
                let dst = (out_ptr as *mut u8).add(c_start * 2) as *mut c_void;
                if let Some(rt) = rt_opt {
                    cuda_check(
                        (rt.memcpy_async)(
                            dst,
                            src,
                            c_bytes,
                            CUDA_MEMCPY_HOST_TO_DEVICE,
                            rk.stream_h2d,
                        ),
                        "cudaMemcpyAsync(ar2mb_h2d)",
                    )?;
                } else {
                    std::ptr::copy_nonoverlapping(src as *const u8, dst as *mut u8, c_bytes);
                }
            }
        }

        if let Some(rt) = rt_opt {
            cuda_check(
                (rt.event_record)(rk.ev_done[slot], rk.stream_h2d),
                "cudaEventRecord(ar2mb_done)",
            )?;
            if let Some(cs) = wait_stream {
                cuda_check(
                    (rt.stream_wait_event)(cs.raw(), rk.ev_done[slot], 0),
                    "cudaStreamWaitEvent(ar2mb_done)",
                )?;
            }
        }
        Ok(())
    }

    /// Submit a non-blocking L3-resident (or coarse) Full AR to this rank's dedicated background
    /// worker thread (`sm75-ar2mb-r{rank}`). Returns immediately after recording `ev_ready[slot]`
    /// and signaling the background thread (ZERO spin barriers on the main CUDA launch thread!) so
    /// the GPU worker thread can immediately launch the sibling microbatch's compute before calling
    /// [`Self::wait_ticket`].
    ///
    /// # Safety
    /// `in_ptr` and `out_ptr` must remain valid for `num_elems` FP16 elements on rank's GPU until
    /// [`Self::wait_ticket`] (or [`Self::drain_ticket_on_error`]) and the consuming stream finish.
    /// MUST NOT be called during CUDA Graph capture.
    pub unsafe fn submit_allreduce_fp16(
        self: &Arc<Self>,
        rank: usize,
        in_ptr: *const c_void,
        out_ptr: *mut c_void,
        num_elems: usize,
        compute_stream: &CudaStream,
    ) -> Result<HostPinnedAsyncArTicket> {
        if is_thread_local_capture_active() {
            return Err(Sm75Error::Cuda {
                code: -1,
                msg: "HostPinnedAsyncArEngine::submit_allreduce_fp16 cannot run inside CUDA Graph capture".to_string(),
            });
        }
        let res = self.submit_allreduce_fp16_inner(rank, in_ptr, out_ptr, num_elems, compute_stream);
        if res.is_err() {
            self.abort();
        }
        res
    }

    unsafe fn submit_allreduce_fp16_inner(
        self: &Arc<Self>,
        rank: usize,
        in_ptr: *const c_void,
        out_ptr: *mut c_void,
        num_elems: usize,
        compute_stream: &CudaStream,
    ) -> Result<HostPinnedAsyncArTicket> {
        if rank >= self.world_size {
            return Err(Sm75Error::InvalidConfig(format!(
                "HostPinnedAsyncArEngine rank={rank} >= world_size={}",
                self.world_size
            )));
        }
        if num_elems == 0 {
            return Ok(HostPinnedAsyncArTicket {
                rank,
                epoch: 0,
                slot: 0,
                num_chunks: 0,
                async_state: None,
            });
        }
        if num_elems > self.cap_elems {
            self.allreduce_fp16(rank, in_ptr, out_ptr, num_elems, compute_stream)?;
            return Ok(HostPinnedAsyncArTicket {
                rank,
                epoch: 0,
                slot: 0,
                num_chunks: self.effective_chunks(self.cap_elems),
                async_state: None,
            });
        }

        let num_chunks = self.effective_chunks(num_elems);
        if !self.async_enabled() {
            self.wait_all_worker_slots_if_spawned(rank);
            let epoch = self.rank_epoch[rank].0.fetch_add(1, Ordering::Relaxed) + 1;
            let slot = (epoch as usize) & HOST_PINNED_ASYNC_AR_SLOT_MASK;
            self.wait_prev_slot_wraparound(rank, slot, epoch)?;
            if self.is_real_cuda {
                let rt = standalone_cudart().ok_or_else(|| Sm75Error::Cuda {
                    code: -1,
                    msg: "libcudart.so unavailable in HostPinnedAsyncArEngine::submit_sync"
                        .to_string(),
                })?;
                let rk = &self.ranks[rank];
                ensure_current_device(rt, rk.device_id)?;
                cuda_check(
                    (rt.event_record)(rk.ev_ready[slot], compute_stream.raw()),
                    "cudaEventRecord(ar2mb_sync_ready)",
                )?;
            }
            self.enqueue_ar_d2h_chunks(rank, slot, epoch, in_ptr, num_elems, num_chunks, None)?;
            self.mark_worker_in_ev_consumed_if_spawned(rank, slot, epoch);
            self.finish_reduce_h2d_impl(
                rank,
                out_ptr,
                num_elems,
                num_chunks,
                epoch,
                Some(compute_stream),
            )?;
            return Ok(HostPinnedAsyncArTicket {
                rank,
                epoch,
                slot,
                num_chunks,
                async_state: None,
            });
        }

        let shared = self.get_or_spawn_worker(rank)?;
        let epoch = self.rank_epoch[rank].0.fetch_add(1, Ordering::Relaxed) + 1;
        let slot = (epoch as usize) & HOST_PINNED_ASYNC_AR_SLOT_MASK;
        if epoch > HOST_PINNED_ASYNC_AR_SLOTS as u64 {
            let prev_ep = epoch - HOST_PINNED_ASYNC_AR_SLOTS as u64;
            shared.wait_for_in_ev_consumed(slot, prev_ep, &self.faulted)?;
        }
        if self.is_real_cuda {
            let rt = standalone_cudart().ok_or_else(|| Sm75Error::Cuda {
                code: -1,
                msg: "libcudart.so unavailable in HostPinnedAsyncArEngine::submit".to_string(),
            })?;
            let rk = &self.ranks[rank];
            ensure_current_device(rt, rk.device_id)?;
            cuda_check(
                (rt.event_record)(rk.ev_ready[slot], compute_stream.raw()),
                "cudaEventRecord(ar2mb_ready)",
            )?;
        }
        let ticket = Arc::new(Ar2MbTicketState::new());
        {
            let mut guard = shared.mu.lock().unwrap_or_else(|e| e.into_inner());
            guard.jobs.push_back(Ar2MbJob {
                kind: Ar2MbJobKind::AllReduceFp16 {
                    in_ptr: in_ptr as usize,
                    num_elems,
                    num_chunks,
                },
                rank,
                out_ptr: out_ptr as usize,
                epoch,
                ticket: Arc::clone(&ticket),
                owner: Arc::downgrade(self),
            });
            shared.slot_submitted_epoch[slot].store(epoch, Ordering::Release);
            shared.has_work.store(true, Ordering::Release);
            shared.cv.notify_all();
        }
        Ok(HostPinnedAsyncArTicket {
            rank,
            epoch,
            slot,
            num_chunks,
            async_state: Some((shared, ticket)),
        })
    }

    /// Wait until the background worker has queued H2D and recorded `ev_done[slot]`, then fence
    /// `consume_stream` on `ev_done[slot]` via `cudaStreamWaitEvent` (zero host stall on H2D).
    pub fn wait_ticket(
        &self,
        ticket: HostPinnedAsyncArTicket,
        consume_stream: &CudaStream,
    ) -> Result<()> {
        let Some((shared, state)) = ticket.async_state else {
            return Ok(());
        };
        let sync_local_streams = || {
            if self.is_real_cuda && ticket.rank < self.world_size {
                if let Some(rt) = standalone_cudart() {
                    let rk = &self.ranks[ticket.rank];
                    let _ = unsafe { (rt.stream_synchronize)(rk.stream_d2h) };
                    let _ = unsafe { (rt.stream_synchronize)(rk.stream_h2d) };
                }
            }
        };
        if let Err(err) = state.wait_queued(&shared) {
            sync_local_streams();
            return Err(err);
        }
        if self.is_real_cuda {
            let rt = match standalone_cudart() {
                Some(rt) => rt,
                None => {
                    return Err(Sm75Error::Cuda {
                        code: -1,
                        msg: "libcudart.so unavailable in HostPinnedAsyncArEngine::wait_ticket"
                            .to_string(),
                    });
                }
            };
            if let Err(err) = cuda_check(
                unsafe {
                    (rt.stream_wait_event)(
                        consume_stream.raw(),
                        self.ranks[ticket.rank].ev_done[ticket.slot],
                        0,
                    )
                },
                "cudaStreamWaitEvent(ar2mb_ticket)",
            ) {
                sync_local_streams();
                return Err(err);
            }
        }
        Ok(())
    }

    /// Alias for [`Self::wait_ticket`] paired with [`Self::submit_all_gather_i32_async`].
    #[inline]
    pub fn wait_all_gather_i32(
        &self,
        ticket: HostPinnedAsyncArTicket,
        consume_stream: &CudaStream,
    ) -> Result<()> {
        self.wait_ticket(ticket, consume_stream)
    }

    /// Best-effort error-path drain for an in-flight [`HostPinnedAsyncArTicket`]: waits for the
    /// background worker to finish queuing and synchronizes `ev_done[slot]` (or DMA streams) so no
    /// dangling DMA reads or writes reclaimed `StaticArena` memory.
    pub fn drain_ticket_on_error(&self, ticket: HostPinnedAsyncArTicket) {
        let Some((shared, state)) = ticket.async_state else {
            return;
        };
        let queued_ok = state.wait_queued(&shared).is_ok();
        if self.is_real_cuda {
            if let Some(rt) = standalone_cudart() {
                let rk = &self.ranks[ticket.rank];
                if queued_ok {
                    let _ = unsafe { (rt.event_synchronize)(rk.ev_done[ticket.slot]) };
                } else {
                    let _ = unsafe { (rt.stream_synchronize)(rk.stream_d2h) };
                    let _ = unsafe { (rt.stream_synchronize)(rk.stream_h2d) };
                }
            }
        }
    }

    /// Convenience wrapper tiling automatically when `num_elems > self.cap_elems`.
    ///
    /// # Safety
    /// `in_ptr` and `out_ptr` must be valid for `num_elems` FP16 elements on rank's GPU.
    pub unsafe fn allreduce_fp16(
        self: &Arc<Self>,
        rank: usize,
        in_ptr: *const c_void,
        out_ptr: *mut c_void,
        num_elems: usize,
        compute_stream: &CudaStream,
    ) -> Result<()> {
        if num_elems == 0 {
            return Ok(());
        }
        let mut off = 0usize;
        while off < num_elems {
            let c_elems = (num_elems - off).min(self.cap_elems);
            let in_tile = (in_ptr as *const u8).add(off * 2) as *const c_void;
            let out_tile = (out_ptr as *mut u8).add(off * 2) as *mut c_void;
            let ticket =
                self.submit_allreduce_fp16(rank, in_tile, out_tile, c_elems, compute_stream)?;
            self.wait_ticket(ticket, compute_stream)?;
            off += c_elems;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn enqueue_ar_d2h_chunks_int8(
        &self,
        rank: usize,
        slot: usize,
        epoch: u64,
        in_ptr: *const c_void,
        num_elems: usize,
        num_chunks: usize,
        shared: Option<&Ar2MbWorkerShared>,
    ) -> Result<()> {
        let ring = self.get_or_init_int8_ring(rank)?;
        let dst_base = self.host_in[slot][rank].as_mut_void();
        if self.is_real_cuda {
            let rt = standalone_cudart().ok_or_else(|| Sm75Error::Cuda {
                code: -1,
                msg: "libcudart.so unavailable in HostPinnedAsyncArEngine::enqueue_ar_d2h_chunks_int8"
                    .to_string(),
            })?;
            let rk = &self.ranks[rank];
            ensure_current_device(rt, rk.device_id)?;
            cuda_check(
                (rt.stream_wait_event)(rk.stream_d2h, rk.ev_ready[slot], 0),
                "cudaStreamWaitEvent(ar2mb_int8_d2h)",
            )?;
            if let Some(sh) = shared {
                sh.mark_in_ev_consumed(slot, epoch);
            }
            for c in 0..num_chunks {
                let (c_start, c_end) =
                    compute_aligned_chunk_bounds(num_elems, num_chunks, c, 128);
                let c_len = c_end - c_start;
                if c_len > 0 {
                    if c_len > INT8_AR_RING_SLOT_MAX_ELEMS || (c_len & 127) != 0 {
                        return Err(Sm75Error::InvalidConfig(format!(
                            "ar2mb_int8 chunk overflow/misalign: c_len={c_len}, max={INT8_AR_RING_SLOT_MAX_ELEMS}"
                        )));
                    }
                    let rslot = c & (INT8_AR_RING_SLOTS - 1);
                    let packed_off = int8_ar_packed_bytes(c_start);
                    let packed_bytes = int8_ar_packed_bytes(c_len);
                    let src_fp16 = (in_ptr as *const u8).add(c_start * 2) as *const c_void;
                    let dev_stage = ring.d2h_bufs[rslot].as_mut_void();
                    call_ar_quant_fp16_to_int8_g128(
                        ring.aot.as_deref(),
                        src_fp16,
                        dev_stage,
                        c_len,
                        rk.stream_d2h,
                        true,
                    )?;
                    let dst_host = (dst_base as *mut u8).add(packed_off) as *mut c_void;
                    cuda_check(
                        (rt.memcpy_async)(
                            dst_host,
                            dev_stage as *const c_void,
                            packed_bytes,
                            CUDA_MEMCPY_DEVICE_TO_HOST,
                            rk.stream_d2h,
                        ),
                        "cudaMemcpyAsync(ar2mb_int8_d2h)",
                    )?;
                }
                cuda_check(
                    (rt.event_record)(rk.ev_d2h[slot][c], rk.stream_d2h),
                    "cudaEventRecord(ar2mb_int8_d2h_chunk)",
                )?;
            }
        } else {
            if let Some(sh) = shared {
                sh.mark_in_ev_consumed(slot, epoch);
            }
            for c in 0..num_chunks {
                let (c_start, c_end) =
                    compute_aligned_chunk_bounds(num_elems, num_chunks, c, 128);
                let c_len = c_end - c_start;
                if c_len > 0 {
                    let packed_off = int8_ar_packed_bytes(c_start);
                    let src_fp16 = (in_ptr as *const u8).add(c_start * 2) as *const u16;
                    let dst_host = (dst_base as *mut u8).add(packed_off);
                    cpu_ar_quant_fp16_to_int8_g128(src_fp16, dst_host, c_len);
                }
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn exec_ar_int8_job_on_worker(
        &self,
        rank: usize,
        in_ptr: *const c_void,
        out_ptr: *mut c_void,
        num_elems: usize,
        num_chunks: usize,
        oneway_d2h: bool,
        epoch: u64,
        shared: &Ar2MbWorkerShared,
    ) -> Result<()> {
        let slot = (epoch as usize) & HOST_PINNED_ASYNC_AR_SLOT_MASK;
        self.wait_prev_slot_wraparound(rank, slot, epoch)?;
        self.enqueue_ar_d2h_chunks_int8(
            rank,
            slot,
            epoch,
            in_ptr,
            num_elems,
            num_chunks,
            Some(shared),
        )?;
        self.finish_reduce_h2d_int8_impl(
            rank,
            out_ptr,
            num_elems,
            num_chunks,
            oneway_d2h,
            epoch,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn finish_reduce_h2d_int8_impl(
        &self,
        rank: usize,
        out_ptr: *mut c_void,
        num_elems: usize,
        num_chunks: usize,
        oneway_d2h: bool,
        epoch: u64,
        wait_stream: Option<&CudaStream>,
    ) -> Result<()> {
        let ring = self.get_or_init_int8_ring(rank)?;
        let tp = self.world_size;
        let slot = (epoch as usize) & HOST_PINNED_ASYNC_AR_SLOT_MASK;
        let mut in_base_u8 = [std::ptr::null::<u8>(); MAX_P2P_PEERS];
        for r in 0..tp {
            in_base_u8[r] = self.host_in[slot][r].as_const_void() as *const u8;
        }
        let host_out_mut_u8 = self.host_out[slot].as_mut_void() as *mut u8;
        let host_out_u16 = self.host_out[slot].as_mut_u16();
        let host_out_void = self.host_out[slot].as_const_void();
        let rk = &self.ranks[rank];
        let rt_opt = if self.is_real_cuda {
            let rt = standalone_cudart().ok_or_else(|| Sm75Error::Cuda {
                code: -1,
                msg: "libcudart.so unavailable in HostPinnedAsyncArEngine::finish_int8".to_string(),
            })?;
            ensure_current_device(rt, rk.device_id)?;
            Some(rt)
        } else {
            None
        };

        for c in 0..num_chunks {
            let (c_start, c_end) = compute_aligned_chunk_bounds(num_elems, num_chunks, c, 128);
            let c_len = c_end - c_start;
            let packed_off = int8_ar_packed_bytes(c_start);
            let packed_bytes = int8_ar_packed_bytes(c_len);

            if let Some(rt) = rt_opt {
                fast_event_sync(
                    rt,
                    rk.ev_d2h[slot][c],
                    "cudaEventSynchronize(ar2mb_int8_d2h_chunk)",
                )?;
            }

            self.d2h_ready[slot][c][rank]
                .0
                .store(epoch, Ordering::Release);

            if let Some(ref partials) = self.socket_partials {
                // 2-stage NUMA reduction: Stage 1 reduces intra-socket INT8-g128 -> FP16 partials
                // (zero extra RAM, no intermediate quant hop); Stage 2 reduces FP16 partials ->
                // INT8-g128 (or FP16 when `oneway_d2h == true`).
                let my_sock = self.rank_socket_idx[rank];
                let my_local = self.rank_local_idx[rank];
                let members = &self.socket_members[my_sock];
                for &peer in members {
                    wait_epoch_abortable(
                        &self.d2h_ready[slot][c][peer].0,
                        epoch,
                        &self.faulted,
                        "ar2mb_int8_intra_socket_d2h_ready",
                    )?;
                }
                let mut local_chunk_ptrs = [std::ptr::null::<u8>(); MAX_P2P_PEERS];
                for (i, &r) in members.iter().enumerate() {
                    local_chunk_ptrs[i] = in_base_u8[r].add(packed_off);
                }
                let (loc_s, loc_e) =
                    compute_aligned_chunk_bounds(c_len, members.len(), my_local, 128);
                let loc_len = loc_e - loc_s;
                if loc_len > 0 {
                    dispatch_reduce_int8_g128_to_f16(
                        &local_chunk_ptrs[..members.len()],
                        partials[slot][my_sock].as_mut_u16(),
                        c_len,
                        c_start,
                        loc_s / 128,
                        loc_len / 128,
                    );
                }
                self.socket_reduce_ready[slot][c][rank]
                    .0
                    .store(epoch, Ordering::Release);
                for peer in 0..tp {
                    wait_epoch_abortable(
                        &self.socket_reduce_ready[slot][c][peer].0,
                        epoch,
                        &self.faulted,
                        "ar2mb_int8_cross_socket_partial_ready",
                    )?;
                }
                let mut sock_ptrs = [std::ptr::null::<u16>(); MAX_P2P_PEERS];
                for s in 0..self.num_sockets {
                    sock_ptrs[s] = partials[slot][s].as_const_u16();
                }
                let (rel_s, rel_e) = compute_aligned_chunk_bounds(c_len, tp, rank, 128);
                let slice_len = rel_e - rel_s;
                if slice_len > 0 {
                    if oneway_d2h {
                        dispatch_reduce_f16_balanced(
                            &sock_ptrs[..self.num_sockets],
                            host_out_u16,
                            c_start + rel_s,
                            slice_len,
                        );
                    } else {
                        dispatch_reduce_f16_to_int8_g128(
                            &sock_ptrs[..self.num_sockets],
                            host_out_mut_u8.add(packed_off),
                            c_len,
                            c_start,
                            rel_s / 128,
                            slice_len / 128,
                        );
                    }
                }
            } else {
                for peer in 0..tp {
                    wait_epoch_abortable(
                        &self.d2h_ready[slot][c][peer].0,
                        epoch,
                        &self.faulted,
                        "ar2mb_int8_d2h_ready",
                    )?;
                }
                let mut chunk_ptrs = [std::ptr::null::<u8>(); MAX_P2P_PEERS];
                for r in 0..tp {
                    chunk_ptrs[r] = in_base_u8[r].add(packed_off);
                }
                let (rel_s, rel_e) = compute_aligned_chunk_bounds(c_len, tp, rank, 128);
                let slice_len = rel_e - rel_s;
                if slice_len > 0 {
                    if oneway_d2h {
                        dispatch_reduce_int8_g128_to_f16(
                            &chunk_ptrs[..tp],
                            host_out_u16,
                            c_len,
                            c_start,
                            rel_s / 128,
                            slice_len / 128,
                        );
                    } else {
                        dispatch_reduce_int8_g128_to_int8_g128(
                            &chunk_ptrs[..tp],
                            host_out_mut_u8.add(packed_off),
                            c_len,
                            rel_s / 128,
                            slice_len / 128,
                        );
                    }
                }
            }

            self.reduce_ready[slot][c][rank]
                .0
                .store(epoch, Ordering::Release);
            for peer in 0..tp {
                wait_epoch_abortable(
                    &self.reduce_ready[slot][c][peer].0,
                    epoch,
                    &self.faulted,
                    "ar2mb_int8_reduce_ready",
                )?;
            }

            if c_len > 0 {
                let dst_fp16 = (out_ptr as *mut u8).add(c_start * 2) as *mut c_void;
                if oneway_d2h {
                    let c_bytes = c_len * 2;
                    let src_fp16 = (host_out_void as *const u8).add(c_start * 2) as *const c_void;
                    if let Some(rt) = rt_opt {
                        cuda_check(
                            (rt.memcpy_async)(
                                dst_fp16,
                                src_fp16,
                                c_bytes,
                                CUDA_MEMCPY_HOST_TO_DEVICE,
                                rk.stream_h2d,
                            ),
                            "cudaMemcpyAsync(ar2mb_int8_oneway_h2d)",
                        )?;
                    } else {
                        std::ptr::copy_nonoverlapping(
                            src_fp16 as *const u8,
                            dst_fp16 as *mut u8,
                            c_bytes,
                        );
                    }
                } else {
                    let src_packed = (host_out_void as *const u8).add(packed_off) as *const c_void;
                    if let Some(rt) = rt_opt {
                        let rslot = c & (INT8_AR_RING_SLOTS - 1);
                        let dev_stage = ring.h2d_bufs[rslot].as_mut_void();
                        cuda_check(
                            (rt.memcpy_async)(
                                dev_stage,
                                src_packed,
                                packed_bytes,
                                CUDA_MEMCPY_HOST_TO_DEVICE,
                                rk.stream_h2d,
                            ),
                            "cudaMemcpyAsync(ar2mb_int8_h2d)",
                        )?;
                        call_ar_dequant_int8_g128_to_fp16(
                            ring.aot.as_deref(),
                            dev_stage as *const c_void,
                            dst_fp16,
                            c_len,
                            rk.stream_h2d,
                            true,
                        )?;
                    } else {
                        cpu_ar_dequant_int8_g128_to_fp16(
                            src_packed as *const u8,
                            dst_fp16 as *mut u16,
                            c_len,
                        );
                    }
                }
            }
        }

        if let Some(rt) = rt_opt {
            cuda_check(
                (rt.event_record)(rk.ev_done[slot], rk.stream_h2d),
                "cudaEventRecord(ar2mb_int8_done)",
            )?;
            if let Some(cs) = wait_stream {
                cuda_check(
                    (rt.stream_wait_event)(cs.raw(), rk.ev_done[slot], 0),
                    "cudaStreamWaitEvent(ar2mb_int8_done)",
                )?;
            }
        }
        Ok(())
    }

    /// Submit a non-blocking Pillar-A INT8 Group-128 Prefill AllReduce (`-48.44%` PCIe D2H+H2D
    /// bytes, or 1-way INT8 D2H + FP16 H2D when `oneway_d2h == true`) to `sm75-ar2mb-r{rank}`.
    /// Lazily allocates a bounded `8.25 MiB/GPU` staging ring on first call (0 B extra pinned RAM).
    ///
    /// # Safety
    /// `in_ptr` and `out_ptr` must remain valid for `num_elems` FP16 elements (`(num_elems & 127) == 0`)
    /// until [`Self::wait_ticket`] (or [`Self::drain_ticket_on_error`]) and the consuming stream finish.
    /// MUST NOT be called during CUDA Graph capture.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn submit_allreduce_int8_g128(
        self: &Arc<Self>,
        rank: usize,
        in_ptr: *const c_void,
        out_ptr: *mut c_void,
        num_elems: usize,
        oneway_d2h: bool,
        compute_stream: &CudaStream,
    ) -> Result<HostPinnedAsyncArTicket> {
        if is_thread_local_capture_active() {
            return Err(Sm75Error::Cuda {
                code: -1,
                msg: "HostPinnedAsyncArEngine::submit_allreduce_int8_g128 cannot run inside CUDA Graph capture".to_string(),
            });
        }
        if rank >= self.world_size {
            return Err(Sm75Error::InvalidConfig(format!(
                "HostPinnedAsyncArEngine rank={rank} >= world_size={}",
                self.world_size
            )));
        }
        if num_elems == 0 {
            return Ok(HostPinnedAsyncArTicket {
                rank,
                epoch: 0,
                slot: 0,
                num_chunks: 0,
                async_state: None,
            });
        }
        if (num_elems & 127) != 0 {
            return Err(Sm75Error::InvalidConfig(format!(
                "HostPinnedAsyncArEngine::submit_allreduce_int8_g128 requires num_elems % 128 == 0, got {num_elems}"
            )));
        }
        let max_pass_elems = self.cap_elems.min(INT8_AR_MAX_PASS_ELEMS) & !127usize;
        if num_elems > max_pass_elems {
            self.allreduce_int8_g128(rank, in_ptr, out_ptr, num_elems, oneway_d2h, compute_stream)?;
            return Ok(HostPinnedAsyncArTicket {
                rank,
                epoch: 0,
                slot: 0,
                num_chunks: self.effective_chunks(max_pass_elems),
                async_state: None,
            });
        }
        // Validate AOT symbols & lazy-allocate bounded 8.25 MiB/GPU ring BEFORE advancing epoch.
        let _ring = self.get_or_init_int8_ring(rank)?;
        let res = self.submit_allreduce_int8_g128_inner(
            rank,
            in_ptr,
            out_ptr,
            num_elems,
            oneway_d2h,
            compute_stream,
        );
        if res.is_err() {
            self.abort();
        }
        res
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn submit_allreduce_int8_g128_inner(
        self: &Arc<Self>,
        rank: usize,
        in_ptr: *const c_void,
        out_ptr: *mut c_void,
        num_elems: usize,
        oneway_d2h: bool,
        compute_stream: &CudaStream,
    ) -> Result<HostPinnedAsyncArTicket> {
        let min_chunks = num_elems
            .div_ceil(INT8_AR_RING_SLOT_MAX_ELEMS)
            .clamp(1, HOST_PINNED_ASYNC_AR_MAX_CHUNKS);
        let num_chunks = self
            .effective_chunks(num_elems)
            .max(min_chunks)
            .clamp(1, HOST_PINNED_ASYNC_AR_MAX_CHUNKS);

        if !self.async_enabled() {
            self.wait_all_worker_slots_if_spawned(rank);
            let epoch = self.rank_epoch[rank].0.fetch_add(1, Ordering::Relaxed) + 1;
            let slot = (epoch as usize) & HOST_PINNED_ASYNC_AR_SLOT_MASK;
            self.wait_prev_slot_wraparound(rank, slot, epoch)?;
            if self.is_real_cuda {
                let rt = standalone_cudart().ok_or_else(|| Sm75Error::Cuda {
                    code: -1,
                    msg: "libcudart.so unavailable in HostPinnedAsyncArEngine::submit_int8_sync"
                        .to_string(),
                })?;
                let rk = &self.ranks[rank];
                ensure_current_device(rt, rk.device_id)?;
                cuda_check(
                    (rt.event_record)(rk.ev_ready[slot], compute_stream.raw()),
                    "cudaEventRecord(ar2mb_int8_sync_ready)",
                )?;
            }
            self.enqueue_ar_d2h_chunks_int8(
                rank,
                slot,
                epoch,
                in_ptr,
                num_elems,
                num_chunks,
                None,
            )?;
            self.mark_worker_in_ev_consumed_if_spawned(rank, slot, epoch);
            self.finish_reduce_h2d_int8_impl(
                rank,
                out_ptr,
                num_elems,
                num_chunks,
                oneway_d2h,
                epoch,
                Some(compute_stream),
            )?;
            return Ok(HostPinnedAsyncArTicket {
                rank,
                epoch,
                slot,
                num_chunks,
                async_state: None,
            });
        }

        let shared = self.get_or_spawn_worker(rank)?;
        let epoch = self.rank_epoch[rank].0.fetch_add(1, Ordering::Relaxed) + 1;
        let slot = (epoch as usize) & HOST_PINNED_ASYNC_AR_SLOT_MASK;
        if epoch > HOST_PINNED_ASYNC_AR_SLOTS as u64 {
            let prev_ep = epoch - HOST_PINNED_ASYNC_AR_SLOTS as u64;
            shared.wait_for_in_ev_consumed(slot, prev_ep, &self.faulted)?;
        }
        if self.is_real_cuda {
            let rt = standalone_cudart().ok_or_else(|| Sm75Error::Cuda {
                code: -1,
                msg: "libcudart.so unavailable in HostPinnedAsyncArEngine::submit_int8".to_string(),
            })?;
            let rk = &self.ranks[rank];
            ensure_current_device(rt, rk.device_id)?;
            cuda_check(
                (rt.event_record)(rk.ev_ready[slot], compute_stream.raw()),
                "cudaEventRecord(ar2mb_int8_ready)",
            )?;
        }
        let ticket = Arc::new(Ar2MbTicketState::new());
        {
            let mut guard = shared.mu.lock().unwrap_or_else(|e| e.into_inner());
            guard.jobs.push_back(Ar2MbJob {
                kind: Ar2MbJobKind::AllReduceInt8G128 {
                    in_ptr: in_ptr as usize,
                    num_elems,
                    num_chunks,
                    oneway_d2h,
                },
                rank,
                out_ptr: out_ptr as usize,
                epoch,
                ticket: Arc::clone(&ticket),
                owner: Arc::downgrade(self),
            });
            shared.slot_submitted_epoch[slot].store(epoch, Ordering::Release);
            shared.has_work.store(true, Ordering::Release);
            shared.cv.notify_all();
        }
        Ok(HostPinnedAsyncArTicket {
            rank,
            epoch,
            slot,
            num_chunks,
            async_state: Some((shared, ticket)),
        })
    }

    /// Execute Pillar-A INT8 Group-128 Prefill AllReduce, auto-tiling in passes of at most
    /// `cap_elems.min(INT8_AR_MAX_PASS_ELEMS) & !127` elements so the bounded `8.25 MiB/GPU` ring
    /// never overflows regardless of activation size.
    ///
    /// # Safety
    /// `in_ptr` and `out_ptr` must be valid for `num_elems` FP16 elements (`(num_elems & 127) == 0`).
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn allreduce_int8_g128(
        self: &Arc<Self>,
        rank: usize,
        in_ptr: *const c_void,
        out_ptr: *mut c_void,
        num_elems: usize,
        oneway_d2h: bool,
        compute_stream: &CudaStream,
    ) -> Result<()> {
        if num_elems == 0 {
            return Ok(());
        }
        if (num_elems & 127) != 0 {
            return Err(Sm75Error::InvalidConfig(format!(
                "HostPinnedAsyncArEngine::allreduce_int8_g128 requires num_elems % 128 == 0, got {num_elems}"
            )));
        }
        let max_pass_elems = self.cap_elems.min(INT8_AR_MAX_PASS_ELEMS) & !127usize;
        let mut off = 0usize;
        while off < num_elems {
            let c_elems = (num_elems - off).min(max_pass_elems);
            let in_tile = (in_ptr as *const u8).add(off * 2) as *const c_void;
            let out_tile = (out_ptr as *mut u8).add(off * 2) as *mut c_void;
            let ticket = self.submit_allreduce_int8_g128(
                rank,
                in_tile,
                out_tile,
                c_elems,
                oneway_d2h,
                compute_stream,
            )?;
            self.wait_ticket(ticket, compute_stream)?;
            off += c_elems;
        }
        Ok(())
    }

    unsafe fn enqueue_ag_i32_d2h(
        &self,
        rank: usize,
        slot: usize,
        epoch: u64,
        in_tile: *const c_void,
        tile_bytes: usize,
        shared: Option<&Ar2MbWorkerShared>,
    ) -> Result<()> {
        let host_dst = self.host_in[slot][rank].as_mut_void();
        if self.is_real_cuda {
            let rt = standalone_cudart().ok_or_else(|| Sm75Error::Cuda {
                code: -1,
                msg: "libcudart.so unavailable in HostPinnedAsyncArEngine::enqueue_ag_i32_d2h"
                    .to_string(),
            })?;
            let rk = &self.ranks[rank];
            cuda_check(
                (rt.stream_wait_event)(rk.stream_d2h, rk.ev_ready[slot], 0),
                "cudaStreamWaitEvent(ar2mb_ag_i32_d2h)",
            )?;
            if let Some(sh) = shared {
                sh.mark_in_ev_consumed(slot, epoch);
            }
            cuda_check(
                (rt.memcpy_async)(
                    host_dst,
                    in_tile,
                    tile_bytes,
                    CUDA_MEMCPY_DEVICE_TO_HOST,
                    rk.stream_d2h,
                ),
                "cudaMemcpyAsync(ar2mb_ag_i32_d2h)",
            )?;
            cuda_check(
                (rt.event_record)(rk.ev_d2h[slot][0], rk.stream_d2h),
                "cudaEventRecord(ar2mb_ag_i32_d2h_done)",
            )?;
        } else {
            if let Some(sh) = shared {
                sh.mark_in_ev_consumed(slot, epoch);
            }
            std::ptr::copy_nonoverlapping(in_tile as *const u8, host_dst as *mut u8, tile_bytes);
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn exec_ag_i32_job_on_worker(
        &self,
        rank: usize,
        in_tile: *const c_void,
        out_full_ptr: *mut c_void,
        total_shard_bytes: usize,
        tile_byte_off: usize,
        tile_bytes: usize,
        epoch: u64,
        shared: &Ar2MbWorkerShared,
    ) -> Result<()> {
        let slot = (epoch as usize) & HOST_PINNED_ASYNC_AR_SLOT_MASK;
        self.wait_prev_slot_wraparound(rank, slot, epoch)?;
        self.enqueue_ag_i32_d2h(rank, slot, epoch, in_tile, tile_bytes, Some(shared))?;
        self.finish_ag_i32_h2d_impl(
            rank,
            out_full_ptr,
            total_shard_bytes,
            tile_byte_off,
            tile_bytes,
            epoch,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn finish_ag_i32_h2d_impl(
        &self,
        rank: usize,
        out_full_ptr: *mut c_void,
        total_shard_bytes: usize,
        tile_byte_off: usize,
        tile_bytes: usize,
        epoch: u64,
        wait_stream: Option<&CudaStream>,
    ) -> Result<()> {
        let tp = self.world_size;
        let slot = (epoch as usize) & HOST_PINNED_ASYNC_AR_SLOT_MASK;
        let rt_opt = if self.is_real_cuda {
            Some(standalone_cudart().ok_or_else(|| Sm75Error::Cuda {
                code: -1,
                msg: "libcudart.so unavailable in HostPinnedAsyncArEngine::finish_ag_i32"
                    .to_string(),
            })?)
        } else {
            None
        };
        let rk = &self.ranks[rank];

        if let Some(rt) = rt_opt {
            fast_event_sync(
                rt,
                rk.ev_d2h[slot][0],
                "cudaEventSynchronize(ar2mb_ag_i32_d2h)",
            )?;
        }

        self.d2h_ready[slot][0][rank]
            .0
            .store(epoch, Ordering::Release);
        for peer in 0..tp {
            wait_epoch_abortable(
                &self.d2h_ready[slot][0][peer].0,
                epoch,
                &self.faulted,
                "ar2mb_ag_i32_d2h_ready",
            )?;
        }

        for p in 0..tp {
            let src = self.host_in[slot][p].as_const_void();
            let dst = (out_full_ptr as *mut u8).add(p * total_shard_bytes + tile_byte_off)
                as *mut c_void;
            if let Some(rt) = rt_opt {
                cuda_check(
                    (rt.memcpy_async)(
                        dst,
                        src,
                        tile_bytes,
                        CUDA_MEMCPY_HOST_TO_DEVICE,
                        rk.stream_h2d,
                    ),
                    "cudaMemcpyAsync(ar2mb_ag_i32_h2d)",
                )?;
            } else {
                std::ptr::copy_nonoverlapping(src as *const u8, dst as *mut u8, tile_bytes);
            }
        }

        if let Some(rt) = rt_opt {
            cuda_check(
                (rt.event_record)(rk.ev_done[slot], rk.stream_h2d),
                "cudaEventRecord(ar2mb_ag_i32_done)",
            )?;
            if let Some(cs) = wait_stream {
                cuda_check(
                    (rt.stream_wait_event)(cs.raw(), rk.ev_done[slot], 0),
                    "cudaStreamWaitEvent(ar2mb_ag_i32_done)",
                )?;
            }
        }
        Ok(())
    }

    /// Non-blocking bitwise-exact `i32` AllGather (Contract `C-402` / B9) routed through
    /// `sm75-ar2mb-r{rank}` (`Ar2MbJobKind::AllGatherI32`), auto-tiled for arbitrary
    /// `shard_i32_elems` with zero extra pinned RAM and zero NCCL fallback.
    ///
    /// # Safety
    /// `in_shard_i32` (`shard_i32_elems` `i32`) and `out_full_i32`
    /// (`shard_i32_elems * world_size` `i32`) must remain valid on `rank`'s GPU until
    /// [`Self::wait_all_gather_i32`] (or [`Self::drain_ticket_on_error`]) and the consuming
    /// stream finish. MUST NOT be called during CUDA Graph capture.
    pub unsafe fn submit_all_gather_i32_async(
        self: &Arc<Self>,
        rank: usize,
        in_shard_i32: *const i32,
        out_full_i32: *mut i32,
        shard_i32_elems: usize,
        compute_stream: &CudaStream,
    ) -> Result<HostPinnedAsyncArTicket> {
        if is_thread_local_capture_active() {
            return Err(Sm75Error::Cuda {
                code: -1,
                msg: "HostPinnedAsyncArEngine::submit_all_gather_i32_async cannot run inside CUDA Graph capture".to_string(),
            });
        }
        let res = self.submit_all_gather_i32_async_inner(
            rank,
            in_shard_i32,
            out_full_i32,
            shard_i32_elems,
            compute_stream,
        );
        if res.is_err() {
            self.abort();
            if self.is_real_cuda && rank < self.world_size {
                if let Some(rt) = standalone_cudart() {
                    let rk = &self.ranks[rank];
                    let _ = (rt.stream_synchronize)(rk.stream_d2h);
                    let _ = (rt.stream_synchronize)(rk.stream_h2d);
                }
            }
        }
        res
    }

    unsafe fn submit_all_gather_i32_async_inner(
        self: &Arc<Self>,
        rank: usize,
        in_shard_i32: *const i32,
        out_full_i32: *mut i32,
        shard_i32_elems: usize,
        compute_stream: &CudaStream,
    ) -> Result<HostPinnedAsyncArTicket> {
        let tp = self.world_size;
        if rank >= tp {
            return Err(Sm75Error::InvalidConfig(format!(
                "HostPinnedAsyncArEngine::all_gather_i32 rank={rank} >= world_size={tp}"
            )));
        }
        if shard_i32_elems == 0 {
            return Ok(HostPinnedAsyncArTicket {
                rank,
                epoch: 0,
                slot: 0,
                num_chunks: 0,
                async_state: None,
            });
        }
        if in_shard_i32.is_null() || out_full_i32.is_null() {
            return Err(Sm75Error::InvalidConfig(
                "HostPinnedAsyncArEngine::all_gather_i32 null pointer".to_string(),
            ));
        }
        let total_shard_bytes = shard_i32_elems.checked_mul(4).ok_or_else(|| {
            Sm75Error::InvalidConfig(
                "HostPinnedAsyncArEngine::all_gather_i32 byte overflow".to_string(),
            )
        })?;
        let _ = total_shard_bytes.checked_mul(tp).ok_or_else(|| {
            Sm75Error::InvalidConfig(
                "HostPinnedAsyncArEngine::all_gather_i32 total byte overflow".to_string(),
            )
        })?;

        let rt_opt = if self.is_real_cuda {
            let rt = standalone_cudart().ok_or_else(|| Sm75Error::Cuda {
                code: -1,
                msg: "libcudart.so unavailable in HostPinnedAsyncArEngine::all_gather_i32"
                    .to_string(),
            })?;
            ensure_current_device(rt, self.device_ids[rank])?;
            Some(rt)
        } else {
            None
        };

        let tile_cap_i32 = (self.cap_elems / 2).max(1);
        let async_mode = self.async_enabled();
        if !async_mode {
            self.wait_all_worker_slots_if_spawned(rank);
        }
        let shared_opt = if async_mode {
            Some(self.get_or_spawn_worker(rank)?)
        } else {
            None
        };

        let mut off = 0usize;
        let mut last_ticket: Option<HostPinnedAsyncArTicket> = None;
        while off < shard_i32_elems {
            let ct_i32 = (shard_i32_elems - off).min(tile_cap_i32);
            let ct_bytes = ct_i32 * 4;
            let tile_byte_off = off * 4;
            let in_tile = in_shard_i32.add(off) as *const c_void;
            let is_last = off + ct_i32 >= shard_i32_elems;

            let epoch = self.rank_epoch[rank].0.fetch_add(1, Ordering::Relaxed) + 1;
            let slot = (epoch as usize) & HOST_PINNED_ASYNC_AR_SLOT_MASK;

            if let Some(ref shared) = shared_opt {
                if epoch > HOST_PINNED_ASYNC_AR_SLOTS as u64 {
                    let prev_ep = epoch - HOST_PINNED_ASYNC_AR_SLOTS as u64;
                    if let Err(err) = shared.wait_for_in_ev_consumed(slot, prev_ep, &self.faulted) {
                        self.abort();
                        if let Some(prev) = last_ticket.take() {
                            self.drain_ticket_on_error(prev);
                        }
                        return Err(err);
                    }
                }
                if let Some(rt) = rt_opt {
                    if let Err(err) = cuda_check(
                        (rt.event_record)(self.ranks[rank].ev_ready[slot], compute_stream.raw()),
                        "cudaEventRecord(ar2mb_ag_i32_ready)",
                    ) {
                        self.abort();
                        if let Some(prev) = last_ticket.take() {
                            self.drain_ticket_on_error(prev);
                        }
                        return Err(err);
                    }
                }
                let ticket = Arc::new(Ar2MbTicketState::new());
                {
                    let mut guard = shared.mu.lock().unwrap_or_else(|e| e.into_inner());
                    guard.jobs.push_back(Ar2MbJob {
                        kind: Ar2MbJobKind::AllGatherI32 {
                            in_tile_ptr: in_tile as usize,
                            total_shard_bytes,
                            tile_byte_off,
                            tile_bytes: ct_bytes,
                        },
                        rank,
                        out_ptr: out_full_i32 as usize,
                        epoch,
                        ticket: Arc::clone(&ticket),
                        owner: Arc::downgrade(self),
                    });
                    shared.slot_submitted_epoch[slot].store(epoch, Ordering::Release);
                    shared.has_work.store(true, Ordering::Release);
                    shared.cv.notify_all();
                }
                last_ticket = Some(HostPinnedAsyncArTicket {
                    rank,
                    epoch,
                    slot,
                    num_chunks: 1,
                    async_state: Some((Arc::clone(shared), ticket)),
                });
            } else {
                let step_res = (|| -> Result<()> {
                    self.wait_prev_slot_wraparound(rank, slot, epoch)?;
                    if let Some(rt) = rt_opt {
                        cuda_check(
                            (rt.event_record)(
                                self.ranks[rank].ev_ready[slot],
                                compute_stream.raw(),
                            ),
                            "cudaEventRecord(ar2mb_ag_i32_sync_ready)",
                        )?;
                    }
                    self.enqueue_ag_i32_d2h(rank, slot, epoch, in_tile, ct_bytes, None)?;
                    self.mark_worker_in_ev_consumed_if_spawned(rank, slot, epoch);
                    self.finish_ag_i32_h2d_impl(
                        rank,
                        out_full_i32 as *mut c_void,
                        total_shard_bytes,
                        tile_byte_off,
                        ct_bytes,
                        epoch,
                        if is_last { Some(compute_stream) } else { None },
                    )
                })();
                if let Err(err) = step_res {
                    self.abort();
                    if let Some(prev) = last_ticket.take() {
                        self.drain_ticket_on_error(prev);
                    }
                    if let Some(rt) = rt_opt {
                        let rk = &self.ranks[rank];
                        let _ = (rt.stream_synchronize)(rk.stream_d2h);
                        let _ = (rt.stream_synchronize)(rk.stream_h2d);
                    }
                    return Err(err);
                }
                last_ticket = Some(HostPinnedAsyncArTicket {
                    rank,
                    epoch,
                    slot,
                    num_chunks: 1,
                    async_state: None,
                });
            }

            off += ct_i32;
        }

        Ok(last_ticket.unwrap_or(HostPinnedAsyncArTicket {
            rank,
            epoch: 0,
            slot: 0,
            num_chunks: 0,
            async_state: None,
        }))
    }

    /// Lossless bitwise-exact `i32` AllGather (Contract `C-402`) reusing `host_in` pinned ring
    /// buffers (`world_size in {2, 4, 8}`, zero extra RAM, zero NCCL fallback, auto-tiled for
    /// arbitrary `shard_i32_elems`). Delegates to [`Self::submit_all_gather_i32_async`] +
    /// [`Self::wait_all_gather_i32`] for 100% compatibility.
    ///
    /// # Safety
    /// `in_shard_i32` (`shard_i32_elems` `i32`) and `out_full_i32`
    /// (`shard_i32_elems * world_size` `i32`) must be valid device pointers on `rank`'s GPU.
    pub unsafe fn all_gather_i32(
        self: &Arc<Self>,
        rank: usize,
        in_shard_i32: *const i32,
        out_full_i32: *mut i32,
        shard_i32_elems: usize,
        compute_stream: &CudaStream,
    ) -> Result<()> {
        let ticket = self.submit_all_gather_i32_async(
            rank,
            in_shard_i32,
            out_full_i32,
            shard_i32_elems,
            compute_stream,
        )?;
        self.wait_all_gather_i32(ticket, compute_stream)
    }
}

/* ------------------------------------------------------------------------- */
/* 3. HierPairP2pHostPinnedState (Pair P2P CE 0.5x + Cross-Pair HostPinned)  */
/* ------------------------------------------------------------------------- */

/// Number of double-buffered microbatch slots in [`HierPairP2pHostPinnedState`].
pub const HIER_PAIR_P2P_SLOTS: usize = 2;

struct HierTicketState {
    done: AtomicU8,
    err: Mutex<Option<String>>,
}

impl HierTicketState {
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

    fn finish_ok(&self, shared: &HierWorkerShared, slot: usize, epoch: u64) {
        let guard = shared.mu.lock().unwrap_or_else(|e| e.into_inner());
        self.done.store(1, Ordering::Release);
        let prev = shared.slot_queued_epoch[slot].load(Ordering::Relaxed);
        if epoch > prev {
            shared.slot_queued_epoch[slot].store(epoch, Ordering::Release);
        }
        shared.cv.notify_all();
        drop(guard);
    }

    fn finish_err(&self, shared: &HierWorkerShared, slot: usize, epoch: u64, msg: String) {
        *self.err.lock() = Some(msg);
        let guard = shared.mu.lock().unwrap_or_else(|e| e.into_inner());
        self.done.store(2, Ordering::Release);
        let prev = shared.slot_queued_epoch[slot].load(Ordering::Relaxed);
        if epoch > prev {
            shared.slot_queued_epoch[slot].store(epoch, Ordering::Release);
        }
        shared.cv.notify_all();
        drop(guard);
    }

    fn wait_queued(&self, shared: &HierWorkerShared) -> Result<()> {
        let mut status = self.done.load(Ordering::Acquire);
        if status == 0 {
            for _ in 0..FAST_WORKER_HANDOFF_SPINS {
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
                .clone()
                .unwrap_or_else(|| "HierPairP2pHostPinnedState worker failed".to_string());
            return Err(Sm75Error::Cuda { code: -1, msg });
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum HierJobKind {
    AllReduceFp16 {
        num_elems: usize,
    },
    AllReduceInt8G128 {
        num_elems: usize,
        oneway_d2h: bool,
    },
    AllGatherI32 {
        in_ptr: usize,
        shard_i32_elems: usize,
        first_epoch: u64,
    },
}

struct HierJob {
    kind: HierJobKind,
    rank: usize,
    slot: usize,
    epoch: u64,
    out_ptr: usize,
    ticket: Arc<HierTicketState>,
    owner: Weak<HierPairP2pHostPinnedState>,
}

struct HierWorkerQueue {
    jobs: VecDeque<HierJob>,
    shutdown: bool,
}

struct HierWorkerShared {
    mu: StdMutex<HierWorkerQueue>,
    cv: Condvar,
    has_work: AtomicBool,
    shutdown_flag: AtomicBool,
    slot_submitted_epoch: [AtomicU64; HIER_PAIR_P2P_SLOTS],
    slot_queued_epoch: [AtomicU64; HIER_PAIR_P2P_SLOTS],
}

impl HierWorkerShared {
    fn new() -> Self {
        Self {
            mu: StdMutex::new(HierWorkerQueue {
                jobs: VecDeque::new(),
                shutdown: false,
            }),
            cv: Condvar::new(),
            has_work: AtomicBool::new(false),
            shutdown_flag: AtomicBool::new(false),
            slot_submitted_epoch: std::array::from_fn(|_| AtomicU64::new(0)),
            slot_queued_epoch: std::array::from_fn(|_| AtomicU64::new(0)),
        }
    }

    fn wait_for_slot_queued(&self, slot: usize, target_epoch: u64) {
        if target_epoch == 0 || self.slot_queued_epoch[slot].load(Ordering::Acquire) >= target_epoch
        {
            return;
        }
        for _ in 0..FAST_WORKER_HANDOFF_SPINS {
            std::hint::spin_loop();
            if self.slot_queued_epoch[slot].load(Ordering::Acquire) >= target_epoch {
                return;
            }
        }
        let mut guard = self.mu.lock().unwrap_or_else(|e| e.into_inner());
        while self.slot_queued_epoch[slot].load(Ordering::Acquire) < target_epoch && !guard.shutdown
        {
            guard = self.cv.wait(guard).unwrap_or_else(|e| e.into_inner());
        }
    }
}

struct HierBgWorker {
    shared: Arc<HierWorkerShared>,
    handle: Option<JoinHandle<()>>,
}

impl HierBgWorker {
    fn spawn(rank: usize, device_id: i32, numa_node: i32, is_real_cuda: bool) -> Result<Self> {
        let shared = Arc::new(HierWorkerShared::new());
        let shared_bg = Arc::clone(&shared);
        let handle = thread::Builder::new()
            .name(format!("sm75-hier-r{rank}"))
            .spawn(move || {
                let _ = bind_current_thread_to_numa_node(numa_node);
                let init_err = if is_real_cuda {
                    match standalone_cudart() {
                        Some(rt) => {
                            let rc = unsafe { (rt.set_device)(device_id) };
                            if rc != CUDA_SUCCESS {
                                Some(format!(
                                    "cudaSetDevice({device_id}) failed in hier worker r{rank}: rc={rc}"
                                ))
                            } else {
                                None
                            }
                        }
                        None => Some(format!("libcudart.so unavailable in hier worker r{rank}")),
                    }
                } else {
                    None
                };

                loop {
                    let job = {
                        if !shared_bg.has_work.load(Ordering::Acquire)
                            && !shared_bg.shutdown_flag.load(Ordering::Acquire)
                        {
                            for _ in 0..FAST_WORKER_HANDOFF_SPINS {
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
                        if let Some(state) = job.owner.upgrade() {
                            state.abort();
                        }
                        job.ticket
                            .finish_err(&shared_bg, job.slot, job.epoch, msg.clone());
                        continue;
                    }
                    let Some(state) = job.owner.upgrade() else {
                        job.ticket.finish_err(
                            &shared_bg,
                            job.slot,
                            job.epoch,
                            "HierPairP2pHostPinnedState dropped before job executed".to_string(),
                        );
                        continue;
                    };
                    if state.is_aborted() {
                        job.ticket.finish_err(
                            &shared_bg,
                            job.slot,
                            job.epoch,
                            "HierPairP2pHostPinnedState aborted before job executed".to_string(),
                        );
                        continue;
                    }
                    let res = unsafe {
                        match job.kind {
                            HierJobKind::AllReduceFp16 { num_elems } => state
                                .finish_step2_step3_impl(
                                    job.rank,
                                    job.slot,
                                    job.epoch,
                                    job.out_ptr as *mut c_void,
                                    num_elems,
                                    None,
                                ),
                            HierJobKind::AllReduceInt8G128 {
                                num_elems,
                                oneway_d2h,
                            } => state.finish_step2_step3_int8_impl(
                                job.rank,
                                job.slot,
                                job.epoch,
                                job.out_ptr as *mut c_void,
                                num_elems,
                                oneway_d2h,
                                None,
                            ),
                            HierJobKind::AllGatherI32 {
                                in_ptr,
                                shard_i32_elems,
                                first_epoch,
                            } => state.exec_all_gather_i32_tiles_impl(
                                job.rank,
                                job.slot,
                                first_epoch,
                                in_ptr as *const i32,
                                job.out_ptr as *mut i32,
                                shard_i32_elems,
                                None,
                            ),
                        }
                    };
                    match res {
                        Ok(()) => job.ticket.finish_ok(&shared_bg, job.slot, job.epoch),
                        Err(err) => {
                            state.abort();
                            job.ticket
                                .finish_err(&shared_bg, job.slot, job.epoch, err.to_string());
                        }
                    }
                }
            })
            .map_err(|e| Sm75Error::Cuda {
                code: -1,
                msg: format!("failed to spawn HierBgWorker(r{rank}): {e}"),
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
            let drained: Vec<HierJob> = guard.jobs.drain(..).collect();
            self.shared.cv.notify_all();
            drained
        };
        for job in pending {
            job.ticket.finish_err(
                &self.shared,
                job.slot,
                job.epoch,
                "HierPairP2pHostPinnedState shut down before job executed".to_string(),
            );
        }
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

impl Drop for HierBgWorker {
    fn drop(&mut self) {
        self.shutdown();
    }
}

/// Async completion ticket returned by [`HierPairP2pHostPinnedState::submit_allreduce_fp16_slot`]
/// and [`HierPairP2pHostPinnedState::begin_all_gather_i32_slot`].
pub struct HierPairP2pTicket {
    rank: usize,
    slot: usize,
    epoch: u64,
    needs_wait: bool,
    async_state: Option<(Arc<HierWorkerShared>, Arc<HierTicketState>)>,
}

impl HierPairP2pTicket {
    #[inline]
    pub fn rank(&self) -> usize {
        self.rank
    }

    #[inline]
    pub fn slot(&self) -> usize {
        self.slot
    }

    #[inline]
    pub fn epoch(&self) -> u64 {
        self.epoch
    }

    #[inline]
    pub fn is_sync_completed(&self) -> bool {
        self.async_state.is_none() && !self.needs_wait
    }

    #[inline]
    pub fn is_ready(&self) -> bool {
        match &self.async_state {
            None => true,
            Some((_, t)) => t.is_done(),
        }
    }
}

struct HierPairP2pRankCuda {
    device_id: i32,
    comm_streams: [*mut c_void; HIER_PAIR_P2P_SLOTS],
    ev_in_ready: [*mut c_void; HIER_PAIR_P2P_SLOTS],
    ev_step1_sent: [*mut c_void; HIER_PAIR_P2P_SLOTS],
    ev_d2h: [*mut c_void; HIER_PAIR_P2P_SLOTS],
    ev_step3_sent: [*mut c_void; HIER_PAIR_P2P_SLOTS],
    ev_slot_done: [*mut c_void; HIER_PAIR_P2P_SLOTS],
    own_buf: [OwnedDeviceBytes; HIER_PAIR_P2P_SLOTS],
    recv1_buf: [OwnedDeviceBytes; HIER_PAIR_P2P_SLOTS],
    ag_recv_buf: [OwnedDeviceBytes; HIER_PAIR_P2P_SLOTS],
    is_real_cuda: bool,
}

unsafe impl Send for HierPairP2pRankCuda {}
unsafe impl Sync for HierPairP2pRankCuda {}

impl HierPairP2pRankCuda {
    fn create(runtime: &CudaRuntime, device_id: i32, half_bytes: usize) -> Result<Self> {
        let own_buf = [
            OwnedDeviceBytes::allocate(runtime, device_id, half_bytes)?,
            OwnedDeviceBytes::allocate(runtime, device_id, half_bytes)?,
        ];
        let recv1_buf = [
            OwnedDeviceBytes::allocate(runtime, device_id, half_bytes)?,
            OwnedDeviceBytes::allocate(runtime, device_id, half_bytes)?,
        ];
        let ag_recv_buf = [
            OwnedDeviceBytes::allocate(runtime, device_id, half_bytes)?,
            OwnedDeviceBytes::allocate(runtime, device_id, half_bytes)?,
        ];

        let Some(rt) = runtime.cudart.as_ref() else {
            return Ok(Self {
                device_id,
                comm_streams: [std::ptr::null_mut(); HIER_PAIR_P2P_SLOTS],
                ev_in_ready: [std::ptr::null_mut(); HIER_PAIR_P2P_SLOTS],
                ev_step1_sent: [std::ptr::null_mut(); HIER_PAIR_P2P_SLOTS],
                ev_d2h: [std::ptr::null_mut(); HIER_PAIR_P2P_SLOTS],
                ev_step3_sent: [std::ptr::null_mut(); HIER_PAIR_P2P_SLOTS],
                ev_slot_done: [std::ptr::null_mut(); HIER_PAIR_P2P_SLOTS],
                own_buf,
                recv1_buf,
                ag_recv_buf,
                is_real_cuda: false,
            });
        };

        let _ = standalone_cudart();
        let prev_dev = runtime.current_device().unwrap_or(device_id);
        let mut res = Self {
            device_id,
            comm_streams: [std::ptr::null_mut(); HIER_PAIR_P2P_SLOTS],
            ev_in_ready: [std::ptr::null_mut(); HIER_PAIR_P2P_SLOTS],
            ev_step1_sent: [std::ptr::null_mut(); HIER_PAIR_P2P_SLOTS],
            ev_d2h: [std::ptr::null_mut(); HIER_PAIR_P2P_SLOTS],
            ev_step3_sent: [std::ptr::null_mut(); HIER_PAIR_P2P_SLOTS],
            ev_slot_done: [std::ptr::null_mut(); HIER_PAIR_P2P_SLOTS],
            own_buf,
            recv1_buf,
            ag_recv_buf,
            is_real_cuda: true,
        };

        let init_res = (|| -> Result<()> {
            cuda_check(unsafe { (rt.set_device)(device_id) }, "cudaSetDevice(hier_p2p)")?;
            for s in 0..HIER_PAIR_P2P_SLOTS {
                unsafe {
                    create_high_priority_comm_stream(
                        rt,
                        &mut res.comm_streams[s],
                        "cudaStreamCreateWithFlags(hier_comm)",
                    )?;
                }
                for ev_slot in [
                    &mut res.ev_in_ready[s],
                    &mut res.ev_step1_sent[s],
                    &mut res.ev_d2h[s],
                    &mut res.ev_step3_sent[s],
                    &mut res.ev_slot_done[s],
                ] {
                    cuda_check(
                        unsafe {
                            (rt.event_create_with_flags)(ev_slot, CUDA_EVENT_DISABLE_TIMING)
                        },
                        "cudaEventCreateWithFlags(hier)",
                    )?;
                }
            }
            Ok(())
        })();
        let _ = unsafe { (rt.set_device)(prev_dev) };
        init_res?;
        Ok(res)
    }
}

impl Drop for HierPairP2pRankCuda {
    fn drop(&mut self) {
        if !self.is_real_cuda {
            return;
        }
        let Some(rt) = standalone_cudart() else {
            return;
        };
        let mut prev_dev: c_int = self.device_id;
        let _ = unsafe { (rt.get_device)(&mut prev_dev) };
        let _ = unsafe { (rt.set_device)(self.device_id) };
        for s in 0..HIER_PAIR_P2P_SLOTS {
            if !self.comm_streams[s].is_null() {
                let _ = unsafe { (rt.stream_synchronize)(self.comm_streams[s]) };
            }
            for ev_slot in [
                &mut self.ev_slot_done[s],
                &mut self.ev_step3_sent[s],
                &mut self.ev_d2h[s],
                &mut self.ev_step1_sent[s],
                &mut self.ev_in_ready[s],
            ] {
                if !ev_slot.is_null() {
                    let _ = unsafe { (rt.event_destroy)(*ev_slot) };
                    *ev_slot = std::ptr::null_mut();
                }
            }
            if !self.comm_streams[s].is_null() {
                let _ = unsafe { (rt.stream_destroy)(self.comm_streams[s]) };
                self.comm_streams[s] = std::ptr::null_mut();
            }
        }
        let _ = unsafe { (rt.set_device)(prev_dev) };
    }
}

static HIER_PAIR_P2P_REGISTRY: OnceLock<
    Mutex<HashMap<Vec<i32>, Arc<HierPairP2pHostPinnedState>>>,
> = OnceLock::new();

/// 2-Level Hierarchical Pair-P2P + HostPinned Lossless FP16+FP32 AllReduce supporting
/// `world_size ∈ {2, 4, 8}` (Contract `C-202` / v0.2.2-beta7):
/// - Step 1 (`^1`, `0<->1`, `2<->3`, ...): intra-pair `cudaMemcpyPeerAsync` 0.5× + `sm75_p2p_pair_reduce_fp16`
/// - Step 2 (`world_size ∈ {4, 8}`): cross-pair 0.5× async HostPinned swap + `(world_size / 2)`-way
///   SIMD FP32 sum (halves DDR4 traffic vs flat HostPinned; skipped entirely on `world_size == 2`!)
/// - Step 3 (`^1`): intra-pair `cudaMemcpyPeerAsync` 0.5× AllGather
///
/// Only requires intra-pair P2P (`0<->1`, `2<->3`, `4<->5`, `6<->7`), making it ideal for G292
/// dual-socket 8-GPU hosts where cross-UPI P2P is unavailable or slow. Uses NUMA-local first-touch
/// pinned buffers and fault-abortable `EventEpochGate` waits.
pub struct HierPairP2pHostPinnedState {
    // Declared FIRST so worker threads shut down and join before pinned/CUDA resources drop.
    workers: [Mutex<Option<HierBgWorker>>; MAX_P2P_PEERS],
    device_ids: Vec<i32>,
    world_size: usize,
    cap_elems: usize,
    is_real_cuda: bool,
    async_enabled: AtomicBool,
    faulted: Arc<AtomicBool>,
    rank_numa_nodes: Vec<i32>,
    aot: Option<Arc<C202AotSymbols>>,
    ranks: Vec<HierPairP2pRankCuda>,
    host_in: [Vec<PortablePinnedBytes>; HIER_PAIR_P2P_SLOTS],
    host_out: [[PortablePinnedBytes; 2]; HIER_PAIR_P2P_SLOTS],
    slot_epoch: [[CacheAlignedAtomicU64; MAX_P2P_PEERS]; HIER_PAIR_P2P_SLOTS],
    auto_slot_seq: [CacheAlignedAtomicU64; MAX_P2P_PEERS],
    step1_gate: [[EventEpochGate; MAX_P2P_PEERS]; HIER_PAIR_P2P_SLOTS],
    d2h_gate: [[EventEpochGate; MAX_P2P_PEERS]; HIER_PAIR_P2P_SLOTS],
    reduce_gate: [[EventEpochGate; MAX_P2P_PEERS]; HIER_PAIR_P2P_SLOTS],
    step3_gate: [[EventEpochGate; MAX_P2P_PEERS]; HIER_PAIR_P2P_SLOTS],
    slot_done_gate: [[EventEpochGate; MAX_P2P_PEERS]; HIER_PAIR_P2P_SLOTS],
    host_free_gate: [[EventEpochGate; MAX_P2P_PEERS]; HIER_PAIR_P2P_SLOTS],
}

impl std::fmt::Debug for HierPairP2pHostPinnedState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HierPairP2pHostPinnedState")
            .field("device_ids", &self.device_ids)
            .field("world_size", &self.world_size)
            .field("cap_elems", &self.cap_elems)
            .field("slots", &HIER_PAIR_P2P_SLOTS)
            .field("async_enabled", &self.async_enabled())
            .field("is_aborted", &self.is_aborted())
            .field("is_real_cuda", &self.is_real_cuda)
            .finish()
    }
}

impl HierPairP2pHostPinnedState {
    /// Obtain or initialize the process-wide shared [`HierPairP2pHostPinnedState`] for
    /// `world_size ∈ {2, 4, 8}`.
    pub fn get_or_init_for_group(
        runtime: &CudaRuntime,
        device_ids: &[i32],
        cap_elems: usize,
    ) -> Result<Arc<Self>> {
        let tp = device_ids.len();
        if !matches!(tp, 2 | 4 | 8) {
            return Err(Sm75Error::InvalidConfig(format!(
                "HierPairP2pHostPinnedState requires world_size in {{2, 4, 8}}, got {tp}"
            )));
        }
        let aligned_cap = (cap_elems.max(65_536) + 255) & !255usize;
        let is_real_cuda = !runtime.is_mock();
        let key = device_ids.to_vec();
        let registry = HIER_PAIR_P2P_REGISTRY.get_or_init(|| Mutex::new(HashMap::new()));
        let mut guard = registry.lock();
        if let Some(existing) = guard.get(&key) {
            if existing.cap_elems >= aligned_cap
                && existing.is_real_cuda == is_real_cuda
                && !existing.is_aborted()
            {
                return Ok(Arc::clone(existing));
            }
        }

        let aot = if is_real_cuda {
            if !has_cuda_memcpy_peer_async() {
                return Err(Sm75Error::Cuda {
                    code: -1,
                    msg: "HierPairP2pHostPinnedState requires cudaMemcpyPeerAsync".to_string(),
                });
            }
            let syms = get_or_load_c202_aot_symbols().ok_or_else(|| Sm75Error::Cuda {
                code: -2,
                msg: "HierPairP2pHostPinnedState requires C-202 AOT symbol sm75_p2p_pair_reduce_fp16"
                    .to_string(),
            })?;
            let rt = runtime.cudart.as_ref().ok_or_else(|| Sm75Error::Cuda {
                code: -1,
                msg: "HierPairP2pHostPinnedState missing CudartApi".to_string(),
            })?;
            // Only intra-pair P2P (0<->1, 2<->3, 4<->5, 6<->7) is required!
            for r in 0..tp {
                unsafe {
                    enable_peer_access_pair(rt, device_ids[r], device_ids[r ^ 1])?;
                }
            }
            Some(syms)
        } else {
            None
        };

        let rank_numa_nodes = query_device_numa_nodes(runtime, device_ids);
        let half_cap = ((aligned_cap / 2) + 255) & !255usize;
        let half_bytes = half_cap.checked_mul(2).ok_or_else(|| {
            Sm75Error::InvalidConfig("HierPairP2pHostPinnedState cap_elems overflow".to_string())
        })?;
        let mut ranks = Vec::with_capacity(tp);
        for &dev in device_ids {
            ranks.push(HierPairP2pRankCuda::create(runtime, dev, half_bytes)?);
        }

        let mut host_in_slots = Vec::with_capacity(HIER_PAIR_P2P_SLOTS);
        for _ in 0..HIER_PAIR_P2P_SLOTS {
            let mut slot_vec = Vec::with_capacity(tp);
            for r in 0..tp {
                slot_vec.push(PortablePinnedBytes::allocate_on_numa(
                    runtime,
                    half_bytes,
                    rank_numa_nodes.get(r).copied(),
                )?);
            }
            host_in_slots.push(slot_vec);
        }
        let host_in: [Vec<PortablePinnedBytes>; HIER_PAIR_P2P_SLOTS] = host_in_slots
            .try_into()
            .map_err(|_| Sm75Error::InvalidConfig("hier host_in slot init failed".into()))?;
        let host_out = [
            [
                PortablePinnedBytes::allocate_on_numa(
                    runtime,
                    half_bytes,
                    rank_numa_nodes.first().copied(),
                )?,
                PortablePinnedBytes::allocate_on_numa(
                    runtime,
                    half_bytes,
                    rank_numa_nodes.last().copied(),
                )?,
            ],
            [
                PortablePinnedBytes::allocate_on_numa(
                    runtime,
                    half_bytes,
                    rank_numa_nodes.first().copied(),
                )?,
                PortablePinnedBytes::allocate_on_numa(
                    runtime,
                    half_bytes,
                    rank_numa_nodes.last().copied(),
                )?,
            ],
        ];

        let state = Arc::new(Self {
            workers: std::array::from_fn(|_| Mutex::new(None)),
            device_ids: key.clone(),
            world_size: tp,
            cap_elems: aligned_cap,
            is_real_cuda,
            async_enabled: AtomicBool::new(host_comm_async_from_env()),
            faulted: Arc::new(AtomicBool::new(false)),
            rank_numa_nodes,
            aot,
            ranks,
            host_in,
            host_out,
            slot_epoch: std::array::from_fn(|_| {
                std::array::from_fn(|_| CacheAlignedAtomicU64::new(0))
            }),
            auto_slot_seq: std::array::from_fn(|_| CacheAlignedAtomicU64::new(0)),
            step1_gate: std::array::from_fn(|_| std::array::from_fn(|_| EventEpochGate::new())),
            d2h_gate: std::array::from_fn(|_| std::array::from_fn(|_| EventEpochGate::new())),
            reduce_gate: std::array::from_fn(|_| std::array::from_fn(|_| EventEpochGate::new())),
            step3_gate: std::array::from_fn(|_| std::array::from_fn(|_| EventEpochGate::new())),
            slot_done_gate: std::array::from_fn(|_| {
                std::array::from_fn(|_| EventEpochGate::new())
            }),
            host_free_gate: std::array::from_fn(|_| {
                std::array::from_fn(|_| EventEpochGate::new())
            }),
        });
        guard.insert(key, Arc::clone(&state));
        Ok(state)
    }

    #[inline]
    pub fn world_size(&self) -> usize {
        self.world_size
    }

    #[inline]
    pub fn cap_elems(&self) -> usize {
        self.cap_elems
    }

    #[inline]
    pub fn device_ids(&self) -> &[i32] {
        &self.device_ids
    }

    #[inline]
    pub fn is_real_cuda(&self) -> bool {
        self.is_real_cuda
    }

    #[inline]
    pub fn has_int8_ar_aot(&self) -> bool {
        !self.is_real_cuda || self.aot.as_ref().is_some_and(|s| s.has_int8_ar_symbols())
    }

    pub fn abort(&self) {
        self.faulted.store(true, Ordering::Release);
        for s in 0..HIER_PAIR_P2P_SLOTS {
            for r in 0..self.world_size {
                self.step1_gate[s][r].notify_all();
                self.d2h_gate[s][r].notify_all();
                self.reduce_gate[s][r].notify_all();
                self.step3_gate[s][r].notify_all();
                self.slot_done_gate[s][r].notify_all();
                self.host_free_gate[s][r].notify_all();
            }
        }
    }

    #[inline]
    pub fn fault_flag(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.faulted)
    }

    #[inline]
    pub fn is_aborted(&self) -> bool {
        self.faulted.load(Ordering::Acquire)
    }

    #[inline]
    pub fn async_enabled(&self) -> bool {
        self.async_enabled.load(Ordering::Acquire)
    }

    pub fn set_async_enabled(&self, enabled: bool) {
        self.async_enabled.store(enabled, Ordering::Release);
    }

    fn get_or_spawn_worker(&self, rank: usize) -> Result<Arc<HierWorkerShared>> {
        let mut guard = self.workers[rank].lock();
        if let Some(worker) = guard.as_ref() {
            return Ok(Arc::clone(&worker.shared));
        }
        let worker = HierBgWorker::spawn(
            rank,
            self.device_ids[rank],
            self.rank_numa_nodes.get(rank).copied().unwrap_or(0),
            self.is_real_cuda,
        )?;
        let shared = Arc::clone(&worker.shared);
        *guard = Some(worker);
        Ok(shared)
    }

    fn wait_worker_slot_if_spawned(&self, rank: usize, slot: usize) {
        let shared = {
            let guard = self.workers[rank].lock();
            guard.as_ref().map(|w| Arc::clone(&w.shared))
        };
        if let Some(shared) = shared {
            let prev = shared.slot_submitted_epoch[slot].load(Ordering::Acquire);
            if prev > 0 {
                shared.wait_for_slot_queued(slot, prev);
            }
        }
    }

    unsafe fn finish_step2_step3_impl(
        &self,
        rank: usize,
        slot: usize,
        ep: u64,
        out_ptr: *mut c_void,
        num_elems: usize,
        wait_stream: Option<&CudaStream>,
    ) -> Result<()> {
        let tp = self.world_size;
        let pair_peer = rank ^ 1;
        let (half0_len, half1_len) = compute_butterfly_half_split(num_elems);
        let (own_off, own_len, other_off, other_len) = if (rank & 1) == 0 {
            (0usize, half0_len, half0_len, half1_len)
        } else {
            (half0_len, half1_len, 0usize, half0_len)
        };
        let own_bytes = own_len * 2;
        let other_bytes = other_len * 2;
        let half_id = rank & 1;

        let rk = &self.ranks[rank];
        let rk_pair = &self.ranks[pair_peer];
        let comm_stream = rk.comm_streams[slot];
        let rt_opt = if self.is_real_cuda {
            let rt = standalone_cudart().ok_or_else(|| Sm75Error::Cuda {
                code: -1,
                msg: "libcudart.so unavailable in HierPairP2pHostPinnedState".to_string(),
            })?;
            ensure_current_device(rt, rk.device_id)?;
            Some(rt)
        } else {
            None
        };

        // Step 2b (world_size >= 4): Wait for 0.5x D2H -> cross-pair rendezvous across all
        // `num_pairs = world_size / 2` same-parity peers -> parallel SIMD FP32 reduce -> 0.5x H2D.
        // (`world_size == 2` skips host DDR4 entirely!)
        if tp >= 4 {
            let num_pairs = tp / 2;
            let group_idx = rank / 2;
            if let Some(rt) = rt_opt {
                fast_event_sync(rt, rk.ev_d2h[slot], "cudaEventSynchronize(hier_step2_d2h)")?;
            }
            self.d2h_gate[slot][rank].publish(ep);
            for k in 0..num_pairs {
                let p = half_id + 2 * k;
                if p != rank {
                    self.d2h_gate[slot][p].wait_abortable(
                        ep,
                        &self.faulted,
                        "hier_step2_d2h",
                    )?;
                }
            }

            if own_len > 0 {
                let (s_off, s_len) = if num_pairs == 2 {
                    let split = (((own_len / 2) + 15) & !15usize).min(own_len);
                    if group_idx == 0 {
                        (0usize, split)
                    } else {
                        (split, own_len - split)
                    }
                } else {
                    let (s, e) =
                        compute_aligned_chunk_bounds(own_len, num_pairs, group_idx, 16);
                    (s, e - s)
                };
                if s_len > 0 {
                    let mut inputs = [std::ptr::null::<u16>(); MAX_P2P_PEERS];
                    for k in 0..num_pairs {
                        inputs[k] = self.host_in[slot][half_id + 2 * k].as_const_u16();
                    }
                    dispatch_reduce_f16_balanced(
                        &inputs[..num_pairs],
                        self.host_out[slot][half_id].as_mut_u16(),
                        s_off,
                        s_len,
                    );
                }
            }
            self.reduce_gate[slot][rank].publish(ep);
            for k in 0..num_pairs {
                let p = half_id + 2 * k;
                if p != rank {
                    self.reduce_gate[slot][p].wait_abortable(
                        ep,
                        &self.faulted,
                        "hier_step2_reduce",
                    )?;
                }
            }

            if own_bytes > 0 {
                if let Some(rt) = rt_opt {
                    cuda_check(
                        (rt.memcpy_async)(
                            rk.own_buf[slot].as_mut_void(),
                            self.host_out[slot][half_id].as_const_void(),
                            own_bytes,
                            CUDA_MEMCPY_HOST_TO_DEVICE,
                            comm_stream,
                        ),
                        "cudaMemcpyAsync(hier_step2_h2d)",
                    )?;
                } else {
                    std::ptr::copy_nonoverlapping(
                        self.host_out[slot][half_id].as_const_void() as *const u8,
                        rk.own_buf[slot].as_mut_void() as *mut u8,
                        own_bytes,
                    );
                }
            }
        }

        // Step 3 (^1, 0.5x AG): push own_buf -> pair_peer's ag_recv_buf + unpack both halves.
        if own_bytes > 0 {
            cuda_memcpy_peer_async_checked(
                rk_pair.ag_recv_buf[slot].as_mut_void(),
                rk_pair.device_id,
                rk.own_buf[slot].as_const_void(),
                rk.device_id,
                own_bytes,
                comm_stream,
                self.is_real_cuda,
            )?;
        }
        if let Some(rt) = rt_opt {
            cuda_check(
                (rt.event_record)(rk.ev_step3_sent[slot], comm_stream),
                "cudaEventRecord(hier_step3_sent)",
            )?;
        }
        self.step3_gate[slot][rank].publish(ep);

        if own_bytes > 0 {
            let dst_own = (out_ptr as *mut u8).add(own_off * 2) as *mut c_void;
            if let Some(rt) = rt_opt {
                cuda_check(
                    (rt.memcpy_async)(
                        dst_own,
                        rk.own_buf[slot].as_const_void(),
                        own_bytes,
                        CUDA_MEMCPY_DEVICE_TO_DEVICE,
                        comm_stream,
                    ),
                    "cudaMemcpyAsync(hier_out_own)",
                )?;
            } else {
                std::ptr::copy(
                    rk.own_buf[slot].as_const_void() as *const u8,
                    dst_own as *mut u8,
                    own_bytes,
                );
            }
        }

        self.step3_gate[slot][pair_peer].wait_abortable(
            ep,
            &self.faulted,
            "hier_step3_ag",
        )?;
        if let Some(rt) = rt_opt {
            cuda_check(
                (rt.stream_wait_event)(comm_stream, rk_pair.ev_step3_sent[slot], 0),
                "cudaStreamWaitEvent(hier_step3_recv)",
            )?;
        }
        if other_bytes > 0 {
            let dst_other = (out_ptr as *mut u8).add(other_off * 2) as *mut c_void;
            if let Some(rt) = rt_opt {
                cuda_check(
                    (rt.memcpy_async)(
                        dst_other,
                        rk.ag_recv_buf[slot].as_const_void(),
                        other_bytes,
                        CUDA_MEMCPY_DEVICE_TO_DEVICE,
                        comm_stream,
                    ),
                    "cudaMemcpyAsync(hier_out_other)",
                )?;
            } else {
                std::ptr::copy(
                    rk.ag_recv_buf[slot].as_const_void() as *const u8,
                    dst_other as *mut u8,
                    other_bytes,
                );
            }
        }

        if let Some(rt) = rt_opt {
            cuda_check(
                (rt.event_record)(rk.ev_slot_done[slot], comm_stream),
                "cudaEventRecord(hier_slot_done)",
            )?;
            if let Some(cs) = wait_stream {
                cuda_check(
                    (rt.stream_wait_event)(cs.raw(), rk.ev_slot_done[slot], 0),
                    "cudaStreamWaitEvent(hier_slot_done)",
                )?;
            }
        }
        self.slot_done_gate[slot][rank].publish(ep);
        Ok(())
    }

    /// Submit a non-blocking 2-level Hierarchical Pair-P2P + HostPinned AllReduce on `slot = mb & 1`
    /// for `world_size ∈ {2, 4, 8}`.
    /// Enqueues Step 1 pair CE-DMA + local FP32 reduce (+ Step 2a 0.5× D2H when `world_size >= 4`)
    /// non-blockingly, then delegates Step 2b + Step 3 to `sm75-hier-r{rank}` (when `async_enabled`
    /// and `world_size >= 4`; executes inline with zero DDR4 on `world_size == 2`).
    ///
    /// # Safety
    /// `in_ptr` and `out_ptr` (may alias) must be valid for `num_elems` FP16 elements on rank's GPU.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn submit_allreduce_fp16_slot(
        self: &Arc<Self>,
        rank: usize,
        in_ptr: *const c_void,
        out_ptr: *mut c_void,
        num_elems: usize,
        slot: usize,
        producer_stream: &CudaStream,
    ) -> Result<HierPairP2pTicket> {
        let tp = self.world_size;
        if rank >= tp {
            return Err(Sm75Error::InvalidConfig(format!(
                "HierPairP2pHostPinnedState rank={rank} >= world_size={tp}"
            )));
        }
        let s = slot & (HIER_PAIR_P2P_SLOTS - 1);
        if num_elems == 0 {
            return Ok(HierPairP2pTicket {
                rank,
                slot: s,
                epoch: 0,
                needs_wait: false,
                async_state: None,
            });
        }
        if num_elems > self.cap_elems {
            self.allreduce_fp16_slot(rank, in_ptr, out_ptr, num_elems, s, producer_stream)?;
            return Ok(HierPairP2pTicket {
                rank,
                slot: s,
                epoch: 0,
                needs_wait: false,
                async_state: None,
            });
        }

        // Ensure any prior background job on slot `s` finished queueing before touching `comm_streams[s]`.
        self.wait_worker_slot_if_spawned(rank, s);

        let ep = self.slot_epoch[s][rank].0.fetch_add(1, Ordering::Relaxed) + 1;
        let pair_peer = rank ^ 1;
        let half_id = rank & 1;
        let num_pairs = tp / 2;
        let (half0_len, half1_len) = compute_butterfly_half_split(num_elems);
        let (own_off, own_len, other_off, other_len) = if half_id == 0 {
            (0usize, half0_len, half0_len, half1_len)
        } else {
            (half0_len, half1_len, 0usize, half0_len)
        };
        let own_bytes = own_len * 2;
        let other_bytes = other_len * 2;

        let rk = &self.ranks[rank];
        let rk_pair = &self.ranks[pair_peer];
        let comm_stream = rk.comm_streams[s];
        let rt_opt = if self.is_real_cuda {
            let rt = standalone_cudart().ok_or_else(|| Sm75Error::Cuda {
                code: -1,
                msg: "libcudart.so unavailable in HierPairP2pHostPinnedState::submit".to_string(),
            })?;
            ensure_current_device(rt, rk.device_id)?;
            Some(rt)
        } else {
            None
        };

        let prep_res: Result<()> = (|| {
            // Slot reuse safety (`ep > 1`): GPU wait on pair_peer P2P buffers + host wait on same-parity peers.
            if ep > 1 {
                let prev_ep = ep - 1;
                self.slot_done_gate[s][pair_peer].wait_abortable(
                    prev_ep,
                    &self.faulted,
                    "hier_prev_pair",
                )?;
                if let Some(rt) = rt_opt {
                    cuda_check(
                        (rt.stream_wait_event)(comm_stream, rk_pair.ev_slot_done[s], 0),
                        "cudaStreamWaitEvent(hier_prev_pair_done)",
                    )?;
                    if tp >= 4 {
                        fast_event_sync(
                            rt,
                            rk.ev_slot_done[s],
                            "cudaEventSynchronize(hier_prev_done)",
                        )?;
                    }
                }
                if tp >= 4 {
                    self.host_free_gate[s][rank].publish(prev_ep);
                    for k in 0..num_pairs {
                        let p = half_id + 2 * k;
                        if p != rank {
                            self.host_free_gate[s][p].wait_abortable(
                                prev_ep,
                                &self.faulted,
                                "hier_prev_host_free",
                            )?;
                        }
                    }
                }
            }

            // Fence comm_stream[s] on producer_stream (`compute -> ev_in_ready -> comm`).
            if let Some(rt) = rt_opt {
                cuda_check(
                    (rt.event_record)(rk.ev_in_ready[s], producer_stream.raw()),
                    "cudaEventRecord(hier_in_ready)",
                )?;
                cuda_check(
                    (rt.stream_wait_event)(comm_stream, rk.ev_in_ready[s], 0),
                    "cudaStreamWaitEvent(hier_in_ready)",
                )?;
            }

            // Step 1 (^1, 0.5x RS): local D2D own half + CE-DMA push other half -> pair_peer.
            if own_bytes > 0 {
                let src_own = (in_ptr as *const u8).add(own_off * 2) as *const c_void;
                if let Some(rt) = rt_opt {
                    cuda_check(
                        (rt.memcpy_async)(
                            rk.own_buf[s].as_mut_void(),
                            src_own,
                            own_bytes,
                            CUDA_MEMCPY_DEVICE_TO_DEVICE,
                            comm_stream,
                        ),
                        "cudaMemcpyAsync(hier_own_stage)",
                    )?;
                } else {
                    std::ptr::copy(
                        src_own as *const u8,
                        rk.own_buf[s].as_mut_void() as *mut u8,
                        own_bytes,
                    );
                }
            }
            if other_bytes > 0 {
                let src_other = (in_ptr as *const u8).add(other_off * 2) as *const c_void;
                cuda_memcpy_peer_async_checked(
                    rk_pair.recv1_buf[s].as_mut_void(),
                    rk_pair.device_id,
                    src_other,
                    rk.device_id,
                    other_bytes,
                    comm_stream,
                    self.is_real_cuda,
                )?;
            }
            if let Some(rt) = rt_opt {
                cuda_check(
                    (rt.event_record)(rk.ev_step1_sent[s], comm_stream),
                    "cudaEventRecord(hier_step1_sent)",
                )?;
            }
            self.step1_gate[s][rank].publish(ep);

            self.step1_gate[s][pair_peer].wait_abortable(
                ep,
                &self.faulted,
                "hier_step1_pair",
            )?;
            if let Some(rt) = rt_opt {
                cuda_check(
                    (rt.stream_wait_event)(comm_stream, rk_pair.ev_step1_sent[s], 0),
                    "cudaStreamWaitEvent(hier_step1_recv)",
                )?;
            }
            call_pair_reduce_fp16(
                self.aot.as_deref(),
                rk.own_buf[s].as_mut_void(),
                rk.recv1_buf[s].as_const_void(),
                own_len,
                comm_stream,
                self.is_real_cuda,
            )?;

            // Step 2a (world_size >= 4): Enqueue 0.5x async D2H `own_buf -> host_in[s][rank]` + record `ev_d2h[s]`.
            if tp >= 4 {
                if own_bytes > 0 {
                    if let Some(rt) = rt_opt {
                        cuda_check(
                            (rt.memcpy_async)(
                                self.host_in[s][rank].as_mut_void(),
                                rk.own_buf[s].as_const_void(),
                                own_bytes,
                                CUDA_MEMCPY_DEVICE_TO_HOST,
                                comm_stream,
                            ),
                            "cudaMemcpyAsync(hier_step2_d2h)",
                        )?;
                    } else {
                        std::ptr::copy_nonoverlapping(
                            rk.own_buf[s].as_const_void() as *const u8,
                            self.host_in[s][rank].as_mut_void() as *mut u8,
                            own_bytes,
                        );
                    }
                }
                if let Some(rt) = rt_opt {
                    cuda_check(
                        (rt.event_record)(rk.ev_d2h[s], comm_stream),
                        "cudaEventRecord(hier_step2_d2h)",
                    )?;
                }
            }
            Ok(())
        })();
        if let Err(err) = prep_res {
            self.abort();
            return Err(err);
        }

        if tp == 2 || !self.async_enabled() {
            let fin_res = self.finish_step2_step3_impl(
                rank,
                s,
                ep,
                out_ptr,
                num_elems,
                Some(producer_stream),
            );
            if let Err(err) = fin_res {
                self.abort();
                return Err(err);
            }
            return Ok(HierPairP2pTicket {
                rank,
                slot: s,
                epoch: ep,
                needs_wait: false,
                async_state: None,
            });
        }

        let shared = self.get_or_spawn_worker(rank)?;
        let ticket = Arc::new(HierTicketState::new());
        {
            let mut guard = shared.mu.lock().unwrap_or_else(|e| e.into_inner());
            guard.jobs.push_back(HierJob {
                kind: HierJobKind::AllReduceFp16 { num_elems },
                rank,
                slot: s,
                epoch: ep,
                out_ptr: out_ptr as usize,
                ticket: Arc::clone(&ticket),
                owner: Arc::downgrade(self),
            });
            shared.slot_submitted_epoch[s].store(ep, Ordering::Release);
            shared.has_work.store(true, Ordering::Release);
            shared.cv.notify_all();
        }
        Ok(HierPairP2pTicket {
            rank,
            slot: s,
            epoch: ep,
            needs_wait: true,
            async_state: Some((shared, ticket)),
        })
    }

    /// Wait until the background worker has queued Step 3 AG and recorded `ev_slot_done[slot]`,
    /// then fence `consume_stream` on `ev_slot_done[slot]` via `cudaStreamWaitEvent`.
    pub fn wait_ticket(
        &self,
        ticket: HierPairP2pTicket,
        consume_stream: &CudaStream,
    ) -> Result<()> {
        let sync_local_stream = || {
            if self.is_real_cuda && ticket.rank < self.world_size {
                if let Some(rt) = standalone_cudart() {
                    let _ = unsafe {
                        (rt.stream_synchronize)(self.ranks[ticket.rank].comm_streams[ticket.slot])
                    };
                }
            }
        };
        if let Some((shared, state)) = ticket.async_state {
            if let Err(err) = state.wait_queued(&shared) {
                sync_local_stream();
                return Err(err);
            }
        }
        if ticket.needs_wait && self.is_real_cuda {
            let rt = match standalone_cudart() {
                Some(rt) => rt,
                None => {
                    return Err(Sm75Error::Cuda {
                        code: -1,
                        msg: "libcudart.so unavailable in HierPairP2pHostPinnedState::wait_ticket"
                            .to_string(),
                    });
                }
            };
            if let Err(err) = cuda_check(
                unsafe {
                    (rt.stream_wait_event)(
                        consume_stream.raw(),
                        self.ranks[ticket.rank].ev_slot_done[ticket.slot],
                        0,
                    )
                },
                "cudaStreamWaitEvent(hier_ticket)",
            ) {
                sync_local_stream();
                return Err(err);
            }
        }
        Ok(())
    }

    /// Alias for [`Self::wait_ticket`] paired with [`Self::begin_all_gather_i32_slot`].
    #[inline]
    pub fn wait_all_gather_i32(
        &self,
        ticket: HierPairP2pTicket,
        consume_stream: &CudaStream,
    ) -> Result<()> {
        self.wait_ticket(ticket, consume_stream)
    }

    /// Best-effort error-path drain for an in-flight [`HierPairP2pTicket`]: waits for the
    /// `sm75-hier-r{rank}` worker (if any) and synchronizes `ev_slot_done[slot]` (or
    /// `comm_streams[slot]`) so no dangling DMA touches reclaimed `StaticArena` memory.
    pub fn drain_ticket_on_error(&self, ticket: HierPairP2pTicket) {
        let queued_ok = if let Some((shared, state)) = ticket.async_state {
            state.wait_queued(&shared).is_ok()
        } else {
            true
        };
        if ticket.needs_wait && self.is_real_cuda {
            if let Some(rt) = standalone_cudart() {
                let rk = &self.ranks[ticket.rank];
                if queued_ok {
                    if unsafe { (rt.event_synchronize)(rk.ev_slot_done[ticket.slot]) }
                        != CUDA_SUCCESS
                    {
                        let _ = unsafe { (rt.stream_synchronize)(rk.comm_streams[ticket.slot]) };
                    }
                } else {
                    let _ = unsafe { (rt.stream_synchronize)(rk.comm_streams[ticket.slot]) };
                }
            }
        }
    }

    /// Execute lossless 2-level Pair-P2P + HostPinned AR on `slot`, tiling if `num_elems > cap_elems`.
    ///
    /// # Safety
    /// `in_ptr` and `out_ptr` must be valid for `num_elems` FP16 elements on rank's GPU.
    pub unsafe fn allreduce_fp16_slot(
        self: &Arc<Self>,
        rank: usize,
        in_ptr: *const c_void,
        out_ptr: *mut c_void,
        num_elems: usize,
        slot: usize,
        compute_stream: &CudaStream,
    ) -> Result<()> {
        if num_elems == 0 {
            return Ok(());
        }
        let mut off = 0usize;
        while off < num_elems {
            let c_elems = (num_elems - off).min(self.cap_elems);
            let in_tile = (in_ptr as *const u8).add(off * 2) as *const c_void;
            let out_tile = (out_ptr as *mut u8).add(off * 2) as *mut c_void;
            let ticket = self.submit_allreduce_fp16_slot(
                rank,
                in_tile,
                out_tile,
                c_elems,
                slot,
                compute_stream,
            )?;
            self.wait_ticket(ticket, compute_stream)?;
            off += c_elems;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn finish_step2_step3_int8_impl(
        &self,
        rank: usize,
        slot: usize,
        ep: u64,
        out_ptr: *mut c_void,
        num_elems: usize,
        oneway_d2h: bool,
        wait_stream: Option<&CudaStream>,
    ) -> Result<()> {
        let tp = self.world_size;
        let pair_peer = rank ^ 1;
        let (half0_len, half1_len) = compute_butterfly_half_split_aligned128(num_elems);
        let (own_off, own_len, other_off, other_len) = if (rank & 1) == 0 {
            (0usize, half0_len, half0_len, half1_len)
        } else {
            (half0_len, half1_len, 0usize, half0_len)
        };
        let own_packed_bytes = int8_ar_packed_bytes(own_len);
        let own_fp16_bytes = own_len * 2;
        let other_fp16_bytes = other_len * 2;
        let half_id = rank & 1;
        let ag_is_fp16 = tp >= 4 && oneway_d2h;

        let rk = &self.ranks[rank];
        let rk_pair = &self.ranks[pair_peer];
        let comm_stream = rk.comm_streams[slot];
        let rt_opt = if self.is_real_cuda {
            let rt = standalone_cudart().ok_or_else(|| Sm75Error::Cuda {
                code: -1,
                msg: "libcudart.so unavailable in HierPairP2pHostPinnedState(INT8)".to_string(),
            })?;
            ensure_current_device(rt, rk.device_id)?;
            Some(rt)
        } else {
            None
        };

        // Step 2b (world_size >= 4): Cross-pair host reduction of packed INT8-g128 halves.
        if tp >= 4 {
            let num_pairs = tp / 2;
            let group_idx = rank / 2;
            if let Some(rt) = rt_opt {
                fast_event_sync(
                    rt,
                    rk.ev_d2h[slot],
                    "cudaEventSynchronize(hier_int8_step2_d2h)",
                )?;
            }
            self.d2h_gate[slot][rank].publish(ep);
            for k in 0..num_pairs {
                let p = half_id + 2 * k;
                if p != rank {
                    self.d2h_gate[slot][p].wait_abortable(
                        ep,
                        &self.faulted,
                        "hier_int8_step2_d2h",
                    )?;
                }
            }

            if own_len > 0 {
                let (s_off, s_end) =
                    compute_aligned_chunk_bounds(own_len, num_pairs, group_idx, 128);
                let s_len = s_end - s_off;
                if s_len > 0 {
                    let mut inputs = [std::ptr::null::<u8>(); MAX_P2P_PEERS];
                    for k in 0..num_pairs {
                        inputs[k] = self.host_in[slot][half_id + 2 * k].as_const_void() as *const u8;
                    }
                    if oneway_d2h {
                        dispatch_reduce_int8_g128_to_f16(
                            &inputs[..num_pairs],
                            self.host_out[slot][half_id].as_mut_u16(),
                            own_len,
                            0,
                            s_off / 128,
                            s_len / 128,
                        );
                    } else {
                        dispatch_reduce_int8_g128_to_int8_g128(
                            &inputs[..num_pairs],
                            self.host_out[slot][half_id].as_mut_void() as *mut u8,
                            own_len,
                            s_off / 128,
                            s_len / 128,
                        );
                    }
                }
            }
            self.reduce_gate[slot][rank].publish(ep);
            for k in 0..num_pairs {
                let p = half_id + 2 * k;
                if p != rank {
                    self.reduce_gate[slot][p].wait_abortable(
                        ep,
                        &self.faulted,
                        "hier_int8_step2_reduce",
                    )?;
                }
            }

            let h2d_bytes = if oneway_d2h {
                own_fp16_bytes
            } else {
                own_packed_bytes
            };
            if h2d_bytes > 0 {
                if let Some(rt) = rt_opt {
                    cuda_check(
                        (rt.memcpy_async)(
                            rk.own_buf[slot].as_mut_void(),
                            self.host_out[slot][half_id].as_const_void(),
                            h2d_bytes,
                            CUDA_MEMCPY_HOST_TO_DEVICE,
                            comm_stream,
                        ),
                        "cudaMemcpyAsync(hier_int8_step2_h2d)",
                    )?;
                } else {
                    std::ptr::copy_nonoverlapping(
                        self.host_out[slot][half_id].as_const_void() as *const u8,
                        rk.own_buf[slot].as_mut_void() as *mut u8,
                        h2d_bytes,
                    );
                }
            }
        }

        // Step 3 (^1, 0.5x AG): push own_buf -> pair_peer's ag_recv_buf + unpack both halves.
        let ag_push_bytes = if ag_is_fp16 {
            own_fp16_bytes
        } else {
            own_packed_bytes
        };
        if ag_push_bytes > 0 {
            cuda_memcpy_peer_async_checked(
                rk_pair.ag_recv_buf[slot].as_mut_void(),
                rk_pair.device_id,
                rk.own_buf[slot].as_const_void(),
                rk.device_id,
                ag_push_bytes,
                comm_stream,
                self.is_real_cuda,
            )?;
        }
        if let Some(rt) = rt_opt {
            cuda_check(
                (rt.event_record)(rk.ev_step3_sent[slot], comm_stream),
                "cudaEventRecord(hier_int8_step3_sent)",
            )?;
        }
        self.step3_gate[slot][rank].publish(ep);

        if own_len > 0 {
            let dst_own = (out_ptr as *mut u8).add(own_off * 2) as *mut c_void;
            if ag_is_fp16 {
                if let Some(rt) = rt_opt {
                    cuda_check(
                        (rt.memcpy_async)(
                            dst_own,
                            rk.own_buf[slot].as_const_void(),
                            own_fp16_bytes,
                            CUDA_MEMCPY_DEVICE_TO_DEVICE,
                            comm_stream,
                        ),
                        "cudaMemcpyAsync(hier_int8_oneway_out_own)",
                    )?;
                } else {
                    std::ptr::copy(
                        rk.own_buf[slot].as_const_void() as *const u8,
                        dst_own as *mut u8,
                        own_fp16_bytes,
                    );
                }
            } else {
                call_ar_dequant_int8_g128_to_fp16(
                    self.aot.as_deref(),
                    rk.own_buf[slot].as_const_void(),
                    dst_own,
                    own_len,
                    comm_stream,
                    self.is_real_cuda,
                )?;
            }
        }

        self.step3_gate[slot][pair_peer].wait_abortable(
            ep,
            &self.faulted,
            "hier_int8_step3_ag",
        )?;
        if let Some(rt) = rt_opt {
            cuda_check(
                (rt.stream_wait_event)(comm_stream, rk_pair.ev_step3_sent[slot], 0),
                "cudaStreamWaitEvent(hier_int8_step3_recv)",
            )?;
        }
        if other_len > 0 {
            let dst_other = (out_ptr as *mut u8).add(other_off * 2) as *mut c_void;
            if ag_is_fp16 {
                if let Some(rt) = rt_opt {
                    cuda_check(
                        (rt.memcpy_async)(
                            dst_other,
                            rk.ag_recv_buf[slot].as_const_void(),
                            other_fp16_bytes,
                            CUDA_MEMCPY_DEVICE_TO_DEVICE,
                            comm_stream,
                        ),
                        "cudaMemcpyAsync(hier_int8_oneway_out_other)",
                    )?;
                } else {
                    std::ptr::copy(
                        rk.ag_recv_buf[slot].as_const_void() as *const u8,
                        dst_other as *mut u8,
                        other_fp16_bytes,
                    );
                }
            } else {
                call_ar_dequant_int8_g128_to_fp16(
                    self.aot.as_deref(),
                    rk.ag_recv_buf[slot].as_const_void(),
                    dst_other,
                    other_len,
                    comm_stream,
                    self.is_real_cuda,
                )?;
            }
        }

        if let Some(rt) = rt_opt {
            cuda_check(
                (rt.event_record)(rk.ev_slot_done[slot], comm_stream),
                "cudaEventRecord(hier_int8_slot_done)",
            )?;
            if let Some(cs) = wait_stream {
                cuda_check(
                    (rt.stream_wait_event)(cs.raw(), rk.ev_slot_done[slot], 0),
                    "cudaStreamWaitEvent(hier_int8_slot_done)",
                )?;
            }
        }
        self.slot_done_gate[slot][rank].publish(ep);
        Ok(())
    }

    /// Submit a non-blocking opt-in Pillar-A INT8 Group-128 2-level Pair-P2P + HostPinned AR on
    /// `slot = mb & 1` for `world_size ∈ {2, 4, 8}` with ZERO extra VRAM and ZERO extra pinned RAM.
    ///
    /// # Safety
    /// `in_ptr` and `out_ptr` (may alias) must be valid for `num_elems` FP16 elements
    /// (`(num_elems & 127) == 0`) on rank's GPU. MUST NOT be called during CUDA Graph capture.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn submit_allreduce_int8_g128_slot(
        self: &Arc<Self>,
        rank: usize,
        in_ptr: *const c_void,
        out_ptr: *mut c_void,
        num_elems: usize,
        slot: usize,
        oneway_d2h: bool,
        producer_stream: &CudaStream,
    ) -> Result<HierPairP2pTicket> {
        if is_thread_local_capture_active() {
            return Err(Sm75Error::Cuda {
                code: -1,
                msg: "HierPairP2pHostPinnedState::submit_allreduce_int8_g128_slot cannot run inside CUDA Graph capture".to_string(),
            });
        }
        let tp = self.world_size;
        if rank >= tp {
            return Err(Sm75Error::InvalidConfig(format!(
                "HierPairP2pHostPinnedState rank={rank} >= world_size={tp}"
            )));
        }
        let s = slot & (HIER_PAIR_P2P_SLOTS - 1);
        if num_elems == 0 {
            return Ok(HierPairP2pTicket {
                rank,
                slot: s,
                epoch: 0,
                needs_wait: false,
                async_state: None,
            });
        }
        if (num_elems & 127) != 0 {
            return Err(Sm75Error::InvalidConfig(format!(
                "HierPairP2pHostPinnedState::submit_allreduce_int8_g128_slot requires num_elems % 128 == 0, got {num_elems}"
            )));
        }
        if !self.has_int8_ar_aot() {
            return Err(Sm75Error::Cuda {
                code: -2,
                msg: "HierPairP2pHostPinnedState missing Pillar-A INT8 AR AOT symbols".to_string(),
            });
        }
        if num_elems > self.cap_elems {
            self.allreduce_int8_g128_slot(
                rank,
                in_ptr,
                out_ptr,
                num_elems,
                s,
                oneway_d2h,
                producer_stream,
            )?;
            return Ok(HierPairP2pTicket {
                rank,
                slot: s,
                epoch: 0,
                needs_wait: false,
                async_state: None,
            });
        }

        self.wait_worker_slot_if_spawned(rank, s);

        let ep = self.slot_epoch[s][rank].0.fetch_add(1, Ordering::Relaxed) + 1;
        let pair_peer = rank ^ 1;
        let half_id = rank & 1;
        let num_pairs = tp / 2;
        let (half0_len, half1_len) = compute_butterfly_half_split_aligned128(num_elems);
        let (own_off, own_len, other_off, other_len) = if half_id == 0 {
            (0usize, half0_len, half0_len, half1_len)
        } else {
            (half0_len, half1_len, 0usize, half0_len)
        };
        let own_packed_bytes = int8_ar_packed_bytes(own_len);
        let other_packed_bytes = int8_ar_packed_bytes(other_len);

        let rk = &self.ranks[rank];
        let rk_pair = &self.ranks[pair_peer];
        let comm_stream = rk.comm_streams[s];
        let rt_opt = if self.is_real_cuda {
            let rt = standalone_cudart().ok_or_else(|| Sm75Error::Cuda {
                code: -1,
                msg: "libcudart.so unavailable in HierPairP2pHostPinnedState::submit_int8"
                    .to_string(),
            })?;
            ensure_current_device(rt, rk.device_id)?;
            Some(rt)
        } else {
            None
        };

        let prep_res: Result<()> = (|| {
            if ep > 1 {
                let prev_ep = ep - 1;
                self.slot_done_gate[s][pair_peer].wait_abortable(
                    prev_ep,
                    &self.faulted,
                    "hier_int8_prev_pair",
                )?;
                if let Some(rt) = rt_opt {
                    cuda_check(
                        (rt.stream_wait_event)(comm_stream, rk_pair.ev_slot_done[s], 0),
                        "cudaStreamWaitEvent(hier_int8_prev_pair_done)",
                    )?;
                    if tp >= 4 {
                        fast_event_sync(
                            rt,
                            rk.ev_slot_done[s],
                            "cudaEventSynchronize(hier_int8_prev_done)",
                        )?;
                    }
                }
                if tp >= 4 {
                    self.host_free_gate[s][rank].publish(prev_ep);
                    for k in 0..num_pairs {
                        let p = half_id + 2 * k;
                        if p != rank {
                            self.host_free_gate[s][p].wait_abortable(
                                prev_ep,
                                &self.faulted,
                                "hier_int8_prev_host_free",
                            )?;
                        }
                    }
                }
            }

            if let Some(rt) = rt_opt {
                cuda_check(
                    (rt.event_record)(rk.ev_in_ready[s], producer_stream.raw()),
                    "cudaEventRecord(hier_int8_in_ready)",
                )?;
                cuda_check(
                    (rt.stream_wait_event)(comm_stream, rk.ev_in_ready[s], 0),
                    "cudaStreamWaitEvent(hier_int8_in_ready)",
                )?;
            }

            // Step 1 (^1, 0.5x INT8-g128 RS): quant own -> own_buf, quant other -> ag_recv_buf
            // (race-free before ev_step1_sent[s]), push packed other half -> pair_peer's recv1_buf.
            if own_len > 0 {
                let src_own = (in_ptr as *const u8).add(own_off * 2) as *const c_void;
                call_ar_quant_fp16_to_int8_g128(
                    self.aot.as_deref(),
                    src_own,
                    rk.own_buf[s].as_mut_void(),
                    own_len,
                    comm_stream,
                    self.is_real_cuda,
                )?;
            }
            if other_len > 0 {
                let src_other = (in_ptr as *const u8).add(other_off * 2) as *const c_void;
                call_ar_quant_fp16_to_int8_g128(
                    self.aot.as_deref(),
                    src_other,
                    rk.ag_recv_buf[s].as_mut_void(),
                    other_len,
                    comm_stream,
                    self.is_real_cuda,
                )?;
                cuda_memcpy_peer_async_checked(
                    rk_pair.recv1_buf[s].as_mut_void(),
                    rk_pair.device_id,
                    rk.ag_recv_buf[s].as_const_void(),
                    rk.device_id,
                    other_packed_bytes,
                    comm_stream,
                    self.is_real_cuda,
                )?;
            }
            if let Some(rt) = rt_opt {
                cuda_check(
                    (rt.event_record)(rk.ev_step1_sent[s], comm_stream),
                    "cudaEventRecord(hier_int8_step1_sent)",
                )?;
            }
            self.step1_gate[s][rank].publish(ep);

            self.step1_gate[s][pair_peer].wait_abortable(
                ep,
                &self.faulted,
                "hier_int8_step1_pair",
            )?;
            if let Some(rt) = rt_opt {
                cuda_check(
                    (rt.stream_wait_event)(comm_stream, rk_pair.ev_step1_sent[s], 0),
                    "cudaStreamWaitEvent(hier_int8_step1_recv)",
                )?;
            }
            call_pair_reduce_int8_g128_to_int8(
                self.aot.as_deref(),
                rk.own_buf[s].as_const_void(),
                rk.recv1_buf[s].as_const_void(),
                rk.own_buf[s].as_mut_void(),
                own_len,
                comm_stream,
                self.is_real_cuda,
            )?;

            // Step 2a (world_size >= 4): 0.5x async D2H of packed INT8-g128 bytes.
            if tp >= 4 {
                if own_packed_bytes > 0 {
                    if let Some(rt) = rt_opt {
                        cuda_check(
                            (rt.memcpy_async)(
                                self.host_in[s][rank].as_mut_void(),
                                rk.own_buf[s].as_const_void(),
                                own_packed_bytes,
                                CUDA_MEMCPY_DEVICE_TO_HOST,
                                comm_stream,
                            ),
                            "cudaMemcpyAsync(hier_int8_step2_d2h)",
                        )?;
                    } else {
                        std::ptr::copy_nonoverlapping(
                            rk.own_buf[s].as_const_void() as *const u8,
                            self.host_in[s][rank].as_mut_void() as *mut u8,
                            own_packed_bytes,
                        );
                    }
                }
                if let Some(rt) = rt_opt {
                    cuda_check(
                        (rt.event_record)(rk.ev_d2h[s], comm_stream),
                        "cudaEventRecord(hier_int8_step2_d2h)",
                    )?;
                }
            }
            Ok(())
        })();
        if let Err(err) = prep_res {
            self.abort();
            return Err(err);
        }

        if tp == 2 || !self.async_enabled() {
            let fin_res = self.finish_step2_step3_int8_impl(
                rank,
                s,
                ep,
                out_ptr,
                num_elems,
                oneway_d2h,
                Some(producer_stream),
            );
            if let Err(err) = fin_res {
                self.abort();
                return Err(err);
            }
            return Ok(HierPairP2pTicket {
                rank,
                slot: s,
                epoch: ep,
                needs_wait: false,
                async_state: None,
            });
        }

        let shared = self.get_or_spawn_worker(rank)?;
        let ticket = Arc::new(HierTicketState::new());
        {
            let mut guard = shared.mu.lock().unwrap_or_else(|e| e.into_inner());
            guard.jobs.push_back(HierJob {
                kind: HierJobKind::AllReduceInt8G128 {
                    num_elems,
                    oneway_d2h,
                },
                rank,
                slot: s,
                epoch: ep,
                out_ptr: out_ptr as usize,
                ticket: Arc::clone(&ticket),
                owner: Arc::downgrade(self),
            });
            shared.slot_submitted_epoch[s].store(ep, Ordering::Release);
            shared.has_work.store(true, Ordering::Release);
            shared.cv.notify_all();
        }
        Ok(HierPairP2pTicket {
            rank,
            slot: s,
            epoch: ep,
            needs_wait: true,
            async_state: Some((shared, ticket)),
        })
    }

    /// Execute opt-in Pillar-A INT8 Group-128 2-level Pair-P2P + HostPinned AR on `slot`,
    /// auto-tiling when `num_elems > self.cap_elems`, and fence `compute_stream`.
    ///
    /// # Safety
    /// `in_ptr` and `out_ptr` must be valid for `num_elems` FP16 elements (`(num_elems & 127) == 0`).
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn allreduce_int8_g128_slot(
        self: &Arc<Self>,
        rank: usize,
        in_ptr: *const c_void,
        out_ptr: *mut c_void,
        num_elems: usize,
        slot: usize,
        oneway_d2h: bool,
        compute_stream: &CudaStream,
    ) -> Result<()> {
        if num_elems == 0 {
            return Ok(());
        }
        if (num_elems & 127) != 0 {
            return Err(Sm75Error::InvalidConfig(format!(
                "HierPairP2pHostPinnedState::allreduce_int8_g128_slot requires num_elems % 128 == 0, got {num_elems}"
            )));
        }
        let tile_cap = self.cap_elems & !127usize;
        let mut off = 0usize;
        while off < num_elems {
            let c_elems = (num_elems - off).min(tile_cap);
            let in_tile = (in_ptr as *const u8).add(off * 2) as *const c_void;
            let out_tile = (out_ptr as *mut u8).add(off * 2) as *mut c_void;
            let ticket = self.submit_allreduce_int8_g128_slot(
                rank,
                in_tile,
                out_tile,
                c_elems,
                slot,
                oneway_d2h,
                compute_stream,
            )?;
            self.wait_ticket(ticket, compute_stream)?;
            off += c_elems;
        }
        Ok(())
    }

    /// Convenience wrapper auto-alternating double-buffered slots (`0, 1, 0, 1, ...`).
    ///
    /// # Safety
    /// `in_ptr` and `out_ptr` must be valid for `num_elems` FP16 elements on rank's GPU.
    pub unsafe fn allreduce_fp16(
        self: &Arc<Self>,
        rank: usize,
        in_ptr: *const c_void,
        out_ptr: *mut c_void,
        num_elems: usize,
        compute_stream: &CudaStream,
    ) -> Result<()> {
        if rank >= self.world_size {
            return Err(Sm75Error::InvalidConfig(format!(
                "HierPairP2pHostPinnedState rank={rank} >= world_size={}",
                self.world_size
            )));
        }
        if num_elems == 0 {
            return Ok(());
        }
        let mut off = 0usize;
        while off < num_elems {
            let c_elems = (num_elems - off).min(self.cap_elems);
            let seq = self.auto_slot_seq[rank].0.fetch_add(1, Ordering::Relaxed);
            let slot = (seq as usize) & (HIER_PAIR_P2P_SLOTS - 1);
            let in_tile = (in_ptr as *const u8).add(off * 2) as *const c_void;
            let out_tile = (out_ptr as *mut u8).add(off * 2) as *mut c_void;
            let ticket = self.submit_allreduce_fp16_slot(
                rank,
                in_tile,
                out_tile,
                c_elems,
                slot,
                compute_stream,
            )?;
            self.wait_ticket(ticket, compute_stream)?;
            off += c_elems;
        }
        Ok(())
    }

    /// Return `true` when [`HierPairP2pHostPinnedState`] should be enabled for this host
    /// topology and policy (delegates to [`should_enable_hier_pair_p2p`]).
    #[inline]
    pub fn should_enable(
        world_size: usize,
        p2p_dma_mode: P2pDmaMode,
        requested_route: PrefillArRoute,
        switch_full_mesh: bool,
        intra_pair_p2p: bool,
        has_ce_p2p: bool,
    ) -> bool {
        should_enable_hier_pair_p2p(
            world_size,
            p2p_dma_mode,
            requested_route,
            switch_full_mesh,
            intra_pair_p2p,
            has_ce_p2p,
        )
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn exec_all_gather_i32_tiles_impl(
        &self,
        rank: usize,
        slot: usize,
        first_epoch: u64,
        in_shard_i32: *const i32,
        out_full_i32: *mut i32,
        shard_i32_elems: usize,
        wait_stream: Option<&CudaStream>,
    ) -> Result<()> {
        let tp = self.world_size;
        let total_shard_bytes = shard_i32_elems * 4;
        let pair_peer = rank ^ 1;
        let half_id = rank & 1;
        let num_pairs = tp / 2;
        let other_same: Vec<usize> = (0..num_pairs)
            .map(|k| half_id + 2 * k)
            .filter(|&p| p != rank)
            .collect();
        let num_other_same = other_same.len();

        let rk = &self.ranks[rank];
        let rk_pair = &self.ranks[pair_peer];
        let comm_stream = rk.comm_streams[slot];
        let rt_opt = if self.is_real_cuda {
            let rt = standalone_cudart().ok_or_else(|| Sm75Error::Cuda {
                code: -1,
                msg: "libcudart.so unavailable in HierPairP2pHostPinnedState::all_gather_i32"
                    .to_string(),
            })?;
            ensure_current_device(rt, rk.device_id)?;
            Some(rt)
        } else {
            None
        };

        let copy_d2d = |dst: *mut c_void, src: *const c_void, bytes: usize, stream: *mut c_void, ctx: &str| -> Result<()> {
            if bytes == 0 || (dst as usize) == (src as usize) {
                return Ok(());
            }
            if let Some(rt) = rt_opt {
                cuda_check(
                    (rt.memcpy_async)(dst, src, bytes, CUDA_MEMCPY_DEVICE_TO_DEVICE, stream),
                    ctx,
                )
            } else {
                std::ptr::copy(src as *const u8, dst as *mut u8, bytes);
                Ok(())
            }
        };

        let pack_count = num_other_same.max(1);
        let tile_cap_i32 =
            (rk.recv1_buf[0].cap_bytes.min(self.host_in[0][0].cap_bytes) / (4 * pack_count)).max(1);
        let mut off = 0usize;
        let mut tile_idx = 0u64;
        while off < shard_i32_elems {
            let ct_i32 = (shard_i32_elems - off).min(tile_cap_i32);
            let ct_bytes = ct_i32 * 4;
            let ep = first_epoch + tile_idx;

            let in_tile = in_shard_i32.add(off) as *const c_void;
            let dst_for = |peer_rank: usize| -> *mut c_void {
                (out_full_i32 as *mut u8).add(peer_rank * total_shard_bytes + off * 4)
                    as *mut c_void
            };

            // Slot reuse safety (`ep > 1`): identical fence protocol to `submit_allreduce_fp16_slot`,
            // running off the caller thread on `sm75-hier-r{rank}` when async!
            if ep > 1 {
                let prev_ep = ep - 1;
                self.slot_done_gate[slot][pair_peer].wait_abortable(
                    prev_ep,
                    &self.faulted,
                    "hier_ag_i32_prev_pair",
                )?;
                if let Some(rt) = rt_opt {
                    cuda_check(
                        (rt.stream_wait_event)(comm_stream, rk_pair.ev_slot_done[slot], 0),
                        "cudaStreamWaitEvent(hier_ag_i32_prev_pair_done)",
                    )?;
                    if tp >= 4 {
                        fast_event_sync(
                            rt,
                            rk.ev_slot_done[slot],
                            "cudaEventSynchronize(hier_ag_i32_prev_done)",
                        )?;
                    }
                }
                if tp >= 4 {
                    self.host_free_gate[slot][rank].publish(prev_ep);
                    for &p in &other_same {
                        self.host_free_gate[slot][p].wait_abortable(
                            prev_ep,
                            &self.faulted,
                            "hier_ag_i32_prev_host_free",
                        )?;
                    }
                }
            }

            // 0. Fence comm_stream[slot] on producer_stream's `ev_in_ready[slot]` once on tile 0.
            if tile_idx == 0 {
                if let Some(rt) = rt_opt {
                    cuda_check(
                        (rt.stream_wait_event)(comm_stream, rk.ev_in_ready[slot], 0),
                        "cudaStreamWaitEvent(hier_ag_i32_in_ready)",
                    )?;
                }
            }

            // 1. Step 1 (^1): local own D2D + intra-pair CE-DMA (+ 1x D2H when tp >= 4).
            copy_d2d(
                dst_for(rank),
                in_tile,
                ct_bytes,
                comm_stream,
                "cudaMemcpyAsync(hier_ag_i32_own)",
            )?;
            cuda_memcpy_peer_async_checked(
                rk_pair.recv1_buf[slot].as_mut_void(),
                rk_pair.device_id,
                in_tile,
                rk.device_id,
                ct_bytes,
                comm_stream,
                self.is_real_cuda,
            )?;
            if let Some(rt) = rt_opt {
                cuda_check(
                    (rt.event_record)(rk.ev_step1_sent[slot], comm_stream),
                    "cudaEventRecord(hier_ag_i32_step1)",
                )?;
            }
            self.step1_gate[slot][rank].publish(ep);

            if tp >= 4 {
                if let Some(rt) = rt_opt {
                    cuda_check(
                        (rt.memcpy_async)(
                            self.host_in[slot][rank].as_mut_void(),
                            in_tile,
                            ct_bytes,
                            CUDA_MEMCPY_DEVICE_TO_HOST,
                            comm_stream,
                        ),
                        "cudaMemcpyAsync(hier_ag_i32_d2h)",
                    )?;
                    cuda_check(
                        (rt.event_record)(rk.ev_d2h[slot], comm_stream),
                        "cudaEventRecord(hier_ag_i32_d2h)",
                    )?;
                } else {
                    std::ptr::copy_nonoverlapping(
                        in_tile as *const u8,
                        self.host_in[slot][rank].as_mut_void() as *mut u8,
                        ct_bytes,
                    );
                }
            }

            self.step1_gate[slot][pair_peer].wait_abortable(
                ep,
                &self.faulted,
                "hier_ag_i32_step1",
            )?;
            if let Some(rt) = rt_opt {
                cuda_check(
                    (rt.stream_wait_event)(comm_stream, rk_pair.ev_step1_sent[slot], 0),
                    "cudaStreamWaitEvent(hier_ag_i32_step1_recv)",
                )?;
            }
            copy_d2d(
                dst_for(pair_peer),
                rk.recv1_buf[slot].as_const_void(),
                ct_bytes,
                comm_stream,
                "cudaMemcpyAsync(hier_ag_i32_pair)",
            )?;

            if tp >= 4 {
                // 2. Step 2: cross-pair rendezvous + H2D of all `num_other_same` same-parity peers
                //    packed contiguously into `rk.own_buf[slot][0 .. num_other_same * ct_bytes]`.
                if let Some(rt) = rt_opt {
                    fast_event_sync(rt, rk.ev_d2h[slot], "cudaEventSynchronize(hier_ag_i32_d2h)")?;
                }
                self.d2h_gate[slot][rank].publish(ep);
                for &p in &other_same {
                    self.d2h_gate[slot][p].wait_abortable(
                        ep,
                        &self.faulted,
                        "hier_ag_i32_d2h",
                    )?;
                }
                self.reduce_gate[slot][rank].publish(ep);

                let own_base = rk.own_buf[slot].as_mut_void() as *mut u8;
                for (idx, &peer_src) in other_same.iter().enumerate() {
                    let dst_slot = own_base.add(idx * ct_bytes) as *mut c_void;
                    if let Some(rt) = rt_opt {
                        cuda_check(
                            (rt.memcpy_async)(
                                dst_slot,
                                self.host_in[slot][peer_src].as_const_void(),
                                ct_bytes,
                                CUDA_MEMCPY_HOST_TO_DEVICE,
                                comm_stream,
                            ),
                            "cudaMemcpyAsync(hier_ag_i32_h2d)",
                        )?;
                    } else {
                        std::ptr::copy_nonoverlapping(
                            self.host_in[slot][peer_src].as_const_void() as *const u8,
                            dst_slot as *mut u8,
                            ct_bytes,
                        );
                    }
                }

                // 3. Step 3 (^1): 1-shot intra-pair CE-DMA forward of `num_other_same * ct_bytes`
                //    to `pair_peer`, unpacking both same-parity and opposite-parity remote peers.
                let fwd_bytes = num_other_same * ct_bytes;
                cuda_memcpy_peer_async_checked(
                    rk_pair.ag_recv_buf[slot].as_mut_void(),
                    rk_pair.device_id,
                    rk.own_buf[slot].as_const_void(),
                    rk.device_id,
                    fwd_bytes,
                    comm_stream,
                    self.is_real_cuda,
                )?;
                if let Some(rt) = rt_opt {
                    cuda_check(
                        (rt.event_record)(rk.ev_step3_sent[slot], comm_stream),
                        "cudaEventRecord(hier_ag_i32_step3)",
                    )?;
                }
                self.step3_gate[slot][rank].publish(ep);

                let own_ro = rk.own_buf[slot].as_const_void() as *const u8;
                for (idx, &peer_src) in other_same.iter().enumerate() {
                    copy_d2d(
                        dst_for(peer_src),
                        own_ro.add(idx * ct_bytes) as *const c_void,
                        ct_bytes,
                        comm_stream,
                        "cudaMemcpyAsync(hier_ag_i32_cross)",
                    )?;
                }

                self.step3_gate[slot][pair_peer].wait_abortable(
                    ep,
                    &self.faulted,
                    "hier_ag_i32_step3",
                )?;
                if let Some(rt) = rt_opt {
                    cuda_check(
                        (rt.stream_wait_event)(comm_stream, rk_pair.ev_step3_sent[slot], 0),
                        "cudaStreamWaitEvent(hier_ag_i32_step3_recv)",
                    )?;
                }
                let ag_ro = rk.ag_recv_buf[slot].as_const_void() as *const u8;
                for (idx, &peer_src) in other_same.iter().enumerate() {
                    copy_d2d(
                        dst_for(peer_src ^ 1),
                        ag_ro.add(idx * ct_bytes) as *const c_void,
                        ct_bytes,
                        comm_stream,
                        "cudaMemcpyAsync(hier_ag_i32_diag)",
                    )?;
                }
            }

            if let Some(rt) = rt_opt {
                cuda_check(
                    (rt.event_record)(rk.ev_slot_done[slot], comm_stream),
                    "cudaEventRecord(hier_ag_i32_done)",
                )?;
            }
            self.slot_done_gate[slot][rank].publish(ep);
            off += ct_i32;
            tile_idx += 1;
        }

        if let (Some(cs), Some(rt)) = (wait_stream, rt_opt) {
            cuda_check(
                (rt.stream_wait_event)(cs.raw(), rk.ev_slot_done[slot], 0),
                "cudaStreamWaitEvent(hier_ag_i32_done)",
            )?;
        }
        Ok(())
    }

    /// Slot-aware non-blocking 2-level Pair-P2P CE-DMA + Cross-Pair HostPinned `i32` AllGather
    /// supporting `world_size ∈ {2, 4, 8}` (Contract `C-402` / B9):
    /// - `world_size >= 4 && async_enabled`: records `ev_in_ready[slot]` on `producer_stream` and
    ///   delegates ALL Step 1/2/3 DMA + `fast_event_sync` + cross-pair rendezvous to
    ///   `sm75-hier-r{rank}` (`HierJobKind::AllGatherI32`) — **ZERO blocking `fast_event_sync` on
    ///   the caller thread!**
    /// - `world_size == 2`: pure GPU-fenced `cudaMemcpyPeerAsync` on `comm_streams[slot]` (0 host sync!).
    /// - `!async_enabled`: executes inline fenced on `producer_stream`.
    ///
    /// # Safety
    /// `in_shard_i32` (`shard_i32_elems` `i32`) and `out_full_i32`
    /// (`world_size * shard_i32_elems` `i32`) must remain valid on `rank`'s GPU until
    /// [`Self::wait_all_gather_i32`] (or [`Self::drain_ticket_on_error`]) and the consuming
    /// stream finish.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn begin_all_gather_i32_slot(
        self: &Arc<Self>,
        rank: usize,
        in_shard_i32: *const i32,
        out_full_i32: *mut i32,
        shard_i32_elems: usize,
        slot: usize,
        producer_stream: &CudaStream,
    ) -> Result<HierPairP2pTicket> {
        let res = self.begin_all_gather_i32_slot_inner(
            rank,
            in_shard_i32,
            out_full_i32,
            shard_i32_elems,
            slot,
            producer_stream,
        );
        if res.is_err() {
            self.abort();
            if self.is_real_cuda && rank < self.world_size {
                if let Some(rt) = standalone_cudart() {
                    let s = slot & (HIER_PAIR_P2P_SLOTS - 1);
                    let _ = (rt.stream_synchronize)(self.ranks[rank].comm_streams[s]);
                }
            }
        }
        res
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn begin_all_gather_i32_slot_inner(
        self: &Arc<Self>,
        rank: usize,
        in_shard_i32: *const i32,
        out_full_i32: *mut i32,
        shard_i32_elems: usize,
        slot: usize,
        producer_stream: &CudaStream,
    ) -> Result<HierPairP2pTicket> {
        let tp = self.world_size;
        if rank >= tp {
            return Err(Sm75Error::InvalidConfig(format!(
                "HierPairP2pHostPinnedState::all_gather_i32 rank={rank} >= world_size={tp}"
            )));
        }
        let s = slot & (HIER_PAIR_P2P_SLOTS - 1);
        if shard_i32_elems == 0 {
            return Ok(HierPairP2pTicket {
                rank,
                slot: s,
                epoch: 0,
                needs_wait: false,
                async_state: None,
            });
        }
        if in_shard_i32.is_null() || out_full_i32.is_null() {
            return Err(Sm75Error::InvalidConfig(
                "HierPairP2pHostPinnedState::all_gather_i32 null pointer".to_string(),
            ));
        }
        let total_shard_bytes = shard_i32_elems.checked_mul(4).ok_or_else(|| {
            Sm75Error::InvalidConfig(
                "HierPairP2pHostPinnedState::all_gather_i32 byte overflow".to_string(),
            )
        })?;
        let _ = total_shard_bytes.checked_mul(tp).ok_or_else(|| {
            Sm75Error::InvalidConfig(
                "HierPairP2pHostPinnedState::all_gather_i32 total byte overflow".to_string(),
            )
        })?;

        // Ensure any prior background job on slot `s` finished queuing before touching `ev_in_ready[s]`.
        self.wait_worker_slot_if_spawned(rank, s);

        let rk = &self.ranks[rank];
        if self.is_real_cuda {
            let rt = standalone_cudart().ok_or_else(|| Sm75Error::Cuda {
                code: -1,
                msg: "libcudart.so unavailable in HierPairP2pHostPinnedState::begin_all_gather_i32"
                    .to_string(),
            })?;
            ensure_current_device(rt, rk.device_id)?;
            cuda_check(
                (rt.event_record)(rk.ev_in_ready[s], producer_stream.raw()),
                "cudaEventRecord(hier_ag_i32_in_ready)",
            )?;
        }

        let pack_count = (tp / 2).saturating_sub(1).max(1);
        let tile_cap_i32 =
            (rk.recv1_buf[0].cap_bytes.min(self.host_in[0][0].cap_bytes) / (4 * pack_count)).max(1);
        let num_tiles = shard_i32_elems.div_ceil(tile_cap_i32) as u64;
        let first_ep = self.slot_epoch[s][rank].0.fetch_add(num_tiles, Ordering::Relaxed) + 1;
        let last_ep = first_ep + num_tiles - 1;

        if tp >= 4 && self.async_enabled() {
            let shared = self.get_or_spawn_worker(rank)?;
            let ticket = Arc::new(HierTicketState::new());
            {
                let mut guard = shared.mu.lock().unwrap_or_else(|e| e.into_inner());
                guard.jobs.push_back(HierJob {
                    kind: HierJobKind::AllGatherI32 {
                        in_ptr: in_shard_i32 as usize,
                        shard_i32_elems,
                        first_epoch: first_ep,
                    },
                    rank,
                    slot: s,
                    epoch: last_ep,
                    out_ptr: out_full_i32 as usize,
                    ticket: Arc::clone(&ticket),
                    owner: Arc::downgrade(self),
                });
                shared.slot_submitted_epoch[s].store(last_ep, Ordering::Release);
                shared.has_work.store(true, Ordering::Release);
                shared.cv.notify_all();
            }
            return Ok(HierPairP2pTicket {
                rank,
                slot: s,
                epoch: last_ep,
                needs_wait: true,
                async_state: Some((shared, ticket)),
            });
        }

        if tp == 2 {
            self.exec_all_gather_i32_tiles_impl(
                rank,
                s,
                first_ep,
                in_shard_i32,
                out_full_i32,
                shard_i32_elems,
                None,
            )?;
            return Ok(HierPairP2pTicket {
                rank,
                slot: s,
                epoch: last_ep,
                needs_wait: true,
                async_state: None,
            });
        }

        self.exec_all_gather_i32_tiles_impl(
            rank,
            s,
            first_ep,
            in_shard_i32,
            out_full_i32,
            shard_i32_elems,
            Some(producer_stream),
        )?;
        Ok(HierPairP2pTicket {
            rank,
            slot: s,
            epoch: last_ep,
            needs_wait: false,
            async_state: None,
        })
    }

    /// Lossless 2-level Pair-P2P CE-DMA + Cross-Pair HostPinned `i32` AllGather supporting
    /// `world_size ∈ {2, 4, 8}` (Contract `C-402` / v0.2.2-beta7): delegates to
    /// [`Self::begin_all_gather_i32_slot`] + [`Self::wait_all_gather_i32`] using an
    /// auto-alternating slot for 100% compatibility.
    ///
    /// # Safety
    /// `in_shard_i32` (`shard_i32_elems` `i32`) and `out_full_i32`
    /// (`world_size * shard_i32_elems` `i32`) must be valid device pointers on `rank`'s GPU.
    pub unsafe fn all_gather_i32(
        self: &Arc<Self>,
        rank: usize,
        in_shard_i32: *const i32,
        out_full_i32: *mut i32,
        shard_i32_elems: usize,
        compute_stream: &CudaStream,
    ) -> Result<()> {
        if rank >= self.world_size {
            return Err(Sm75Error::InvalidConfig(format!(
                "HierPairP2pHostPinnedState::all_gather_i32 rank={rank} >= world_size={}",
                self.world_size
            )));
        }
        let seq = self.auto_slot_seq[rank].0.fetch_add(1, Ordering::Relaxed);
        let slot = (seq as usize) & (HIER_PAIR_P2P_SLOTS - 1);
        let ticket = self.begin_all_gather_i32_slot(
            rank,
            in_shard_i32,
            out_full_i32,
            shard_i32_elems,
            slot,
            compute_stream,
        )?;
        self.wait_all_gather_i32(ticket, compute_stream)
    }
}

/* ------------------------------------------------------------------------- */
/* 4. Dcp2PeerCeStage (Peer CE-DMA DCP2 & DCP4, CHUNK_TOKENS=6144)           */
/* ------------------------------------------------------------------------- */

struct Dcp4MergeScratch {
    tmp_o_a: OwnedDeviceBytes,
    tmp_o_b: OwnedDeviceBytes,
    tmp_lse_a: OwnedDeviceBytes,
    tmp_lse_b: OwnedDeviceBytes,
    host_lse_in: [PortablePinnedBytes; 4],
    host_lse_ab: [PortablePinnedBytes; 2],
}

struct Dcp2PeerCeRankCuda {
    device_id: i32,
    comm_stream: *mut c_void,
    ev_in_ready: [*mut c_void; 2],
    ev_push_done: [*mut c_void; 2],
    ev_reduce_done: [*mut c_void; 2],
    peer_o_recv: [Vec<OwnedDeviceBytes>; 2],
    peer_lse_recv: [Vec<OwnedDeviceBytes>; 2],
    dcp4_scratch: Option<Dcp4MergeScratch>,
    is_real_cuda: bool,
}

unsafe impl Send for Dcp2PeerCeRankCuda {}
unsafe impl Sync for Dcp2PeerCeRankCuda {}

impl Dcp2PeerCeRankCuda {
    fn create(
        runtime: &CudaRuntime,
        device_id: i32,
        dcp_size: usize,
        o_bytes: usize,
        lse_bytes: usize,
        dcp4_q_o_bytes: usize,
        dcp4_q_lse_bytes: usize,
    ) -> Result<Self> {
        let num_peers = dcp_size - 1;
        let mut o_s0 = Vec::with_capacity(num_peers);
        let mut o_s1 = Vec::with_capacity(num_peers);
        let mut lse_s0 = Vec::with_capacity(num_peers);
        let mut lse_s1 = Vec::with_capacity(num_peers);
        for _ in 0..num_peers {
            o_s0.push(OwnedDeviceBytes::allocate(runtime, device_id, o_bytes)?);
            o_s1.push(OwnedDeviceBytes::allocate(runtime, device_id, o_bytes)?);
            lse_s0.push(OwnedDeviceBytes::allocate(runtime, device_id, lse_bytes)?);
            lse_s1.push(OwnedDeviceBytes::allocate(runtime, device_id, lse_bytes)?);
        }
        let peer_o_recv = [o_s0, o_s1];
        let peer_lse_recv = [lse_s0, lse_s1];
        let dcp4_scratch = if dcp_size == 4 {
            Some(Dcp4MergeScratch {
                tmp_o_a: OwnedDeviceBytes::allocate(runtime, device_id, dcp4_q_o_bytes)?,
                tmp_o_b: OwnedDeviceBytes::allocate(runtime, device_id, dcp4_q_o_bytes)?,
                tmp_lse_a: OwnedDeviceBytes::allocate(runtime, device_id, dcp4_q_lse_bytes)?,
                tmp_lse_b: OwnedDeviceBytes::allocate(runtime, device_id, dcp4_q_lse_bytes)?,
                host_lse_in: [
                    PortablePinnedBytes::allocate(runtime, dcp4_q_lse_bytes)?,
                    PortablePinnedBytes::allocate(runtime, dcp4_q_lse_bytes)?,
                    PortablePinnedBytes::allocate(runtime, dcp4_q_lse_bytes)?,
                    PortablePinnedBytes::allocate(runtime, dcp4_q_lse_bytes)?,
                ],
                host_lse_ab: [
                    PortablePinnedBytes::allocate(runtime, dcp4_q_lse_bytes)?,
                    PortablePinnedBytes::allocate(runtime, dcp4_q_lse_bytes)?,
                ],
            })
        } else {
            None
        };

        let Some(rt) = runtime.cudart.as_ref() else {
            return Ok(Self {
                device_id,
                comm_stream: std::ptr::null_mut(),
                ev_in_ready: [std::ptr::null_mut(); 2],
                ev_push_done: [std::ptr::null_mut(); 2],
                ev_reduce_done: [std::ptr::null_mut(); 2],
                peer_o_recv,
                peer_lse_recv,
                dcp4_scratch,
                is_real_cuda: false,
            });
        };

        let _ = standalone_cudart();
        let prev_dev = runtime.current_device().unwrap_or(device_id);
        let mut res = Self {
            device_id,
            comm_stream: std::ptr::null_mut(),
            ev_in_ready: [std::ptr::null_mut(); 2],
            ev_push_done: [std::ptr::null_mut(); 2],
            ev_reduce_done: [std::ptr::null_mut(); 2],
            peer_o_recv,
            peer_lse_recv,
            dcp4_scratch,
            is_real_cuda: true,
        };

        let init_res = (|| -> Result<()> {
            cuda_check(unsafe { (rt.set_device)(device_id) }, "cudaSetDevice(dcp2_ce)")?;
            unsafe {
                create_high_priority_comm_stream(
                    rt,
                    &mut res.comm_stream,
                    "cudaStreamCreateWithFlags(dcp2_ce_comm)",
                )?;
            }
            for s in 0..2 {
                for ev_slot in [
                    &mut res.ev_in_ready[s],
                    &mut res.ev_push_done[s],
                    &mut res.ev_reduce_done[s],
                ] {
                    cuda_check(
                        unsafe {
                            (rt.event_create_with_flags)(ev_slot, CUDA_EVENT_DISABLE_TIMING)
                        },
                        "cudaEventCreateWithFlags(dcp2_ce)",
                    )?;
                }
            }
            Ok(())
        })();
        let _ = unsafe { (rt.set_device)(prev_dev) };
        init_res?;
        Ok(res)
    }
}

impl Drop for Dcp2PeerCeRankCuda {
    fn drop(&mut self) {
        if !self.is_real_cuda {
            return;
        }
        let Some(rt) = standalone_cudart() else {
            return;
        };
        let mut prev_dev: c_int = self.device_id;
        let _ = unsafe { (rt.get_device)(&mut prev_dev) };
        let _ = unsafe { (rt.set_device)(self.device_id) };
        if !self.comm_stream.is_null() {
            let _ = unsafe { (rt.stream_synchronize)(self.comm_stream) };
        }
        for s in 0..2 {
            for ev_slot in [
                &mut self.ev_reduce_done[s],
                &mut self.ev_push_done[s],
                &mut self.ev_in_ready[s],
            ] {
                if !ev_slot.is_null() {
                    let _ = unsafe { (rt.event_destroy)(*ev_slot) };
                    *ev_slot = std::ptr::null_mut();
                }
            }
        }
        if !self.comm_stream.is_null() {
            let _ = unsafe { (rt.stream_destroy)(self.comm_stream) };
            self.comm_stream = std::ptr::null_mut();
        }
        let _ = unsafe { (rt.set_device)(prev_dev) };
    }
}

static DCP2_PEER_CE_REGISTRY: OnceLock<Mutex<HashMap<Vec<i32>, Arc<Dcp2PeerCeStage>>>> =
    OnceLock::new();

/// Owned `'static` async completion ticket returned by
/// [`Dcp2PeerCeStage::submit_reduce_fp16_headsplit_chunk`].
/// Pass to [`Dcp2PeerCeStage::finish_reduce_fp16_headsplit_chunk`] (or
/// [`Dcp2PeerCeStage::drain_headsplit_ticket_on_error`] on early-return errors).
#[derive(Debug)]
pub struct Dcp2PeerCeHeadSplitTicket {
    dcp_rank: usize,
    slot: usize,
    slot_ep: u64,
    row_offset: usize,
    chunk_rows: usize,
    own_o_chunk: *const c_void,
    own_lse_chunk: *const f32,
    is_noop: bool,
}

// SAFETY: Device slice pointers are read-only and valid until `finish_reduce_fp16_headsplit_chunk`
// or `drain_headsplit_ticket_on_error` completes.
unsafe impl Send for Dcp2PeerCeHeadSplitTicket {}

impl Dcp2PeerCeHeadSplitTicket {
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
}

/// Peer CE-DMA DCP stage supporting `dcp ∈ {2, 4}` (Contract `C-202` / v0.2.2-beta7):
/// - `dcp == 2`: 100% bit-identical pair-local (`rank ^ 1`) bidirectional `cudaMemcpyPeerAsync`
///   with ZERO DDR4 and ZERO CPU GPU-sync barriers (`CHUNK_TOKENS = 6144`, double-buffered `[2]`).
/// - `dcp == 4`: full 4-peer CE-DMA exchange + exact 2-stage binary-tree LSE combine reusing
///   `sm75_dcp2_pair_p2p_lse_fp16_gated` (`SM75_AOT_ABI_VERSION=1`, zero new AOT symbols).
pub struct Dcp2PeerCeStage {
    device_ids: Vec<i32>,
    dcp_size: usize,
    max_chunk_tokens: usize,
    total_dcp_heads: usize,
    head_dim: usize,
    is_real_cuda: bool,
    faulted: Arc<AtomicBool>,
    aot: Option<Arc<C202AotSymbols>>,
    ranks: Vec<Dcp2PeerCeRankCuda>,
    rank_epoch: [CacheAlignedAtomicU64; 4],
    push_gate: [[EventEpochGate; 4]; 2],
    reduce_gate: [[EventEpochGate; 4]; 2],
}

impl std::fmt::Debug for Dcp2PeerCeStage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Dcp2PeerCeStage")
            .field("device_ids", &self.device_ids)
            .field("dcp_size", &self.dcp_size)
            .field("max_chunk_tokens", &self.max_chunk_tokens)
            .field("total_dcp_heads", &self.total_dcp_heads)
            .field("head_dim", &self.head_dim)
            .field("is_aborted", &self.is_aborted())
            .field("is_real_cuda", &self.is_real_cuda)
            .finish()
    }
}

impl Dcp2PeerCeStage {
    /// Default token chunk size (`6144` tokens -> 1 chunk for 6K MB, 2 chunks for 12K prefill).
    pub const CHUNK_TOKENS: usize = 6144;
    /// Double-buffered receive staging slots (`slot = epoch & 1`).
    pub const SLOTS: usize = 2;

    /// Obtain or initialize the process-wide shared [`Dcp2PeerCeStage`] (`dcp ∈ {2, 4}`) with
    /// default `CHUNK_TOKENS = 6144`.
    pub fn get_or_init_for_group(
        runtime: &CudaRuntime,
        dcp_device_ids: &[i32],
        total_dcp_heads: usize,
        head_dim: usize,
    ) -> Result<Arc<Self>> {
        Self::get_or_init_with_chunk_tokens(
            runtime,
            dcp_device_ids,
            total_dcp_heads,
            head_dim,
            Self::CHUNK_TOKENS,
        )
    }

    /// Obtain or initialize [`Dcp2PeerCeStage`] (`dcp ∈ {2, 4}`) with an explicit
    /// `max_chunk_tokens` capacity.
    pub fn get_or_init_with_chunk_tokens(
        runtime: &CudaRuntime,
        dcp_device_ids: &[i32],
        total_dcp_heads: usize,
        head_dim: usize,
        max_chunk_tokens: usize,
    ) -> Result<Arc<Self>> {
        let dcp = dcp_device_ids.len();
        if !matches!(dcp, 2 | 4) {
            return Err(Sm75Error::InvalidConfig(format!(
                "Dcp2PeerCeStage requires dcp_size in {{2, 4}}, got {dcp}"
            )));
        }
        if total_dcp_heads == 0
            || (total_dcp_heads % dcp) != 0
            || head_dim == 0
            || max_chunk_tokens == 0
        {
            return Err(Sm75Error::InvalidConfig(format!(
                "Dcp2PeerCeStage invalid dims: dcp={dcp}, total_dcp_heads={total_dcp_heads}, head_dim={head_dim}, max_chunk_tokens={max_chunk_tokens}"
            )));
        }
        let is_real_cuda = !runtime.is_mock();
        let key = dcp_device_ids.to_vec();
        let registry = DCP2_PEER_CE_REGISTRY.get_or_init(|| Mutex::new(HashMap::new()));
        let mut guard = registry.lock();
        if let Some(existing) = guard.get(&key) {
            if existing.max_chunk_tokens >= max_chunk_tokens
                && existing.total_dcp_heads == total_dcp_heads
                && existing.head_dim == head_dim
                && existing.is_real_cuda == is_real_cuda
                && !existing.is_aborted()
            {
                return Ok(Arc::clone(existing));
            }
        }

        let aot = if is_real_cuda {
            if !has_cuda_memcpy_peer_async() {
                return Err(Sm75Error::Cuda {
                    code: -1,
                    msg: "Dcp2PeerCeStage requires cudaMemcpyPeerAsync".to_string(),
                });
            }
            let syms = get_or_load_c202_aot_symbols().ok_or_else(|| Sm75Error::Cuda {
                code: -2,
                msg: "Dcp2PeerCeStage requires C-202 AOT symbol sm75_dcp2_pair_p2p_lse_fp16_gated"
                    .to_string(),
            })?;
            let rt = runtime.cudart.as_ref().ok_or_else(|| Sm75Error::Cuda {
                code: -1,
                msg: "Dcp2PeerCeStage missing CudartApi".to_string(),
            })?;
            for i in 0..dcp {
                for j in 0..dcp {
                    if i != j {
                        unsafe {
                            enable_peer_access_pair(rt, dcp_device_ids[i], dcp_device_ids[j])?;
                        }
                    }
                }
            }
            Some(syms)
        } else {
            None
        };

        let o_bytes = max_chunk_tokens
            .checked_mul(total_dcp_heads)
            .and_then(|v| v.checked_mul(head_dim))
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(|| Sm75Error::InvalidConfig("Dcp2PeerCeStage o_bytes overflow".into()))?;
        let lse_bytes = max_chunk_tokens
            .checked_mul(total_dcp_heads)
            .and_then(|v| v.checked_mul(8))
            .ok_or_else(|| Sm75Error::InvalidConfig("Dcp2PeerCeStage lse_bytes overflow".into()))?;
        let q_h = total_dcp_heads / dcp;
        let dcp4_q_o_bytes = max_chunk_tokens
            .checked_mul(q_h)
            .and_then(|v| v.checked_mul(head_dim))
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(|| {
                Sm75Error::InvalidConfig("Dcp2PeerCeStage dcp4_q_o_bytes overflow".into())
            })?;
        let dcp4_q_lse_bytes = max_chunk_tokens
            .checked_mul(q_h)
            .and_then(|v| v.checked_mul(8))
            .ok_or_else(|| {
                Sm75Error::InvalidConfig("Dcp2PeerCeStage dcp4_q_lse_bytes overflow".into())
            })?;

        let mut ranks = Vec::with_capacity(dcp);
        for &dev in dcp_device_ids {
            ranks.push(Dcp2PeerCeRankCuda::create(
                runtime,
                dev,
                dcp,
                o_bytes,
                lse_bytes,
                dcp4_q_o_bytes,
                dcp4_q_lse_bytes,
            )?);
        }

        let state = Arc::new(Self {
            device_ids: key.clone(),
            dcp_size: dcp,
            max_chunk_tokens,
            total_dcp_heads,
            head_dim,
            is_real_cuda,
            faulted: Arc::new(AtomicBool::new(false)),
            aot,
            ranks,
            rank_epoch: std::array::from_fn(|_| CacheAlignedAtomicU64::new(0)),
            push_gate: std::array::from_fn(|_| std::array::from_fn(|_| EventEpochGate::new())),
            reduce_gate: std::array::from_fn(|_| std::array::from_fn(|_| EventEpochGate::new())),
        });
        guard.insert(key, Arc::clone(&state));
        Ok(state)
    }

    #[inline]
    pub fn dcp_size(&self) -> usize {
        self.dcp_size
    }

    #[inline]
    pub fn device_ids(&self) -> &[i32] {
        &self.device_ids
    }

    #[inline]
    pub fn max_chunk_tokens(&self) -> usize {
        self.max_chunk_tokens
    }

    #[inline]
    pub fn total_dcp_heads(&self) -> usize {
        self.total_dcp_heads
    }

    #[inline]
    pub fn head_dim(&self) -> usize {
        self.head_dim
    }

    pub fn abort(&self) {
        self.faulted.store(true, Ordering::Release);
        for s in 0..2 {
            for r in 0..self.dcp_size {
                self.push_gate[s][r].notify_all();
                self.reduce_gate[s][r].notify_all();
            }
        }
    }

    #[inline]
    pub fn fault_flag(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.faulted)
    }

    #[inline]
    pub fn is_aborted(&self) -> bool {
        self.faulted.load(Ordering::Acquire)
    }

    /// Execute lossless peer CE-DMA DCP (`dcp ∈ {2, 4}`) exchange + FP32 LSE merge + optional fused
    /// `sigmoid(gate)` (`sm75_dcp2_pair_p2p_lse_fp16_gated`).
    ///
    /// - `local_o_fp16`: FP16 `[num_queries, total_dcp_heads, head_dim]`
    /// - `local_lse_f32_2`: FP32 `[num_queries, total_dcp_heads, 2]` (`{max_log2, sum}`)
    /// - `gate_fp16`: optional FP16 `[num_queries, total_dcp_heads / dcp, head_dim]` (NULL -> ungated)
    /// - `out_fp16`: FP16 `[num_queries, total_dcp_heads / dcp, head_dim]`
    ///
    /// # Safety
    /// All non-null device pointers must be valid for `num_queries` rows on `dcp_rank`'s GPU.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn reduce_fp16_gated(
        &self,
        dcp_rank: usize,
        local_o_fp16: *const c_void,
        local_lse_f32_2: *const f32,
        gate_fp16: *const c_void,
        out_fp16: *mut c_void,
        num_queries: usize,
        compute_stream: &CudaStream,
    ) -> Result<()> {
        let dcp = self.dcp_size;
        if dcp_rank >= dcp {
            return Err(Sm75Error::InvalidConfig(format!(
                "Dcp2PeerCeStage::reduce_fp16_gated dcp_rank={dcp_rank} >= dcp_size={dcp}"
            )));
        }
        if num_queries == 0 {
            return Ok(());
        }
        let q_h = self.total_dcp_heads / dcp;
        let rk = &self.ranks[dcp_rank];
        let rt_opt = if self.is_real_cuda {
            let rt = standalone_cudart().ok_or_else(|| Sm75Error::Cuda {
                code: -1,
                msg: "libcudart.so unavailable in Dcp2PeerCeStage::reduce_fp16_gated".to_string(),
            })?;
            ensure_current_device(rt, rk.device_id)?;
            Some(rt)
        } else {
            None
        };

        let mut off = 0usize;
        let mut last_slot: Option<usize> = None;
        while off < num_queries {
            let ct = (num_queries - off).min(self.max_chunk_tokens);
            let ep = self.rank_epoch[dcp_rank].0.fetch_add(1, Ordering::Relaxed) + 1;
            let s = (ep as usize) & 1;
            let slot_ep = (ep + 1) / 2;

            let o_row_bytes = self.total_dcp_heads * self.head_dim * 2;
            let lse_row_elems = self.total_dcp_heads * 2;
            let out_row_bytes = q_h * self.head_dim * 2;
            let o_bytes = ct * o_row_bytes;
            let lse_bytes = ct * lse_row_elems * 4;

            let o_chunk = (local_o_fp16 as *const u8).add(off * o_row_bytes) as *const c_void;
            let lse_chunk = local_lse_f32_2.add(off * lse_row_elems);
            let gate_chunk = if gate_fp16.is_null() {
                std::ptr::null()
            } else {
                (gate_fp16 as *const u8).add(off * out_row_bytes) as *const c_void
            };
            let out_chunk = (out_fp16 as *mut u8).add(off * out_row_bytes) as *mut c_void;

            let step_res: Result<()> = (|| {
                // 1. Strict ordering: compute_stream -> ev_in_ready -> comm_stream.
                if let Some(rt) = rt_opt {
                    cuda_check(
                        (rt.event_record)(rk.ev_in_ready[s], compute_stream.raw()),
                        "cudaEventRecord(dcp2_ce_in_ready)",
                    )?;
                    cuda_check(
                        (rt.stream_wait_event)(rk.comm_stream, rk.ev_in_ready[s], 0),
                        "cudaStreamWaitEvent(dcp2_ce_in_ready)",
                    )?;
                }

                // 2. Slot reuse fence: wait on GPU for every peer's prior reduce on slot `s`.
                if slot_ep > 1 {
                    let prev_slot_ep = slot_ep - 1;
                    for peer in 0..dcp {
                        if peer == dcp_rank {
                            continue;
                        }
                        self.reduce_gate[s][peer].wait_abortable(
                            prev_slot_ep,
                            &self.faulted,
                            "dcp_ce_prev_reduce",
                        )?;
                        if let Some(rt) = rt_opt {
                            cuda_check(
                                (rt.stream_wait_event)(
                                    rk.comm_stream,
                                    self.ranks[peer].ev_reduce_done[s],
                                    0,
                                ),
                                "cudaStreamWaitEvent(dcp2_ce_prev_reduce)",
                            )?;
                        }
                    }
                }

                // 3. Peer CE-DMA push directly into every peer's local staging buffers (0 DDR4 for DCP2!).
                for peer in 0..dcp {
                    if peer == dcp_rank {
                        continue;
                    }
                    let rk_peer = &self.ranks[peer];
                    let r_slot = dcp_recv_slot(peer, dcp_rank);
                    cuda_memcpy_peer_async_checked(
                        rk_peer.peer_o_recv[s][r_slot].as_mut_void(),
                        rk_peer.device_id,
                        o_chunk,
                        rk.device_id,
                        o_bytes,
                        rk.comm_stream,
                        self.is_real_cuda,
                    )?;
                    cuda_memcpy_peer_async_checked(
                        rk_peer.peer_lse_recv[s][r_slot].as_mut_void(),
                        rk_peer.device_id,
                        lse_chunk as *const c_void,
                        rk.device_id,
                        lse_bytes,
                        rk.comm_stream,
                        self.is_real_cuda,
                    )?;
                }
                if let Some(rt) = rt_opt {
                    cuda_check(
                        (rt.event_record)(rk.ev_push_done[s], rk.comm_stream),
                        "cudaEventRecord(dcp2_ce_push_done)",
                    )?;
                }
                self.push_gate[s][dcp_rank].publish(slot_ep);

                // 4. Fence compute_stream on every peer's CE-DMA arrival.
                for peer in 0..dcp {
                    if peer == dcp_rank {
                        continue;
                    }
                    self.push_gate[s][peer].wait_abortable(
                        slot_ep,
                        &self.faulted,
                        "dcp_ce_peer_push",
                    )?;
                    if let Some(rt) = rt_opt {
                        cuda_check(
                            (rt.stream_wait_event)(
                                compute_stream.raw(),
                                self.ranks[peer].ev_push_done[s],
                                0,
                            ),
                            "cudaStreamWaitEvent(dcp2_ce_peer_push_done)",
                        )?;
                    }
                }

                // 5. Local LSE merge + optional fused sigmoid gate.
                if dcp == 2 {
                    call_dcp2_pair_p2p_lse_fp16_gated(
                        self.aot.as_deref(),
                        o_chunk,
                        lse_chunk,
                        rk.peer_o_recv[s][0].as_const_void(),
                        rk.peer_lse_recv[s][0].as_const_void() as *const f32,
                        gate_chunk,
                        out_chunk,
                        ct,
                        self.total_dcp_heads,
                        self.head_dim,
                        dcp_rank * q_h,
                        q_h,
                        compute_stream.raw(),
                        self.is_real_cuda,
                    )?;
                } else {
                    // dcp == 4: exact 2-stage binary-tree merge reusing sm75_dcp2_pair_p2p_lse_fp16_gated
                    // (merge(0,1) -> tmp_o_a/tmp_lse_a, merge(2,3) -> tmp_o_b/tmp_lse_b, merge(a,b) + gate -> out).
                    let scratch = rk.dcp4_scratch.as_ref().ok_or_else(|| Sm75Error::Cuda {
                        code: -1,
                        msg: "Dcp2PeerCeStage DCP4 missing dcp4_scratch".to_string(),
                    })?;
                    let mut o_src = [std::ptr::null::<c_void>(); 4];
                    let mut lse_src = [std::ptr::null::<f32>(); 4];
                    for r in 0..4usize {
                        if r == dcp_rank {
                            o_src[r] = o_chunk;
                            lse_src[r] = lse_chunk;
                        } else {
                            let r_slot = dcp_recv_slot(dcp_rank, r);
                            o_src[r] = rk.peer_o_recv[s][r_slot].as_const_void();
                            lse_src[r] = rk.peer_lse_recv[s][r_slot].as_const_void() as *const f32;
                        }
                    }

                    // Stage A: merge(0, 1) -> tmp_o_a [ct, q_h, head_dim]
                    call_dcp2_pair_p2p_lse_fp16_gated(
                        self.aot.as_deref(),
                        o_src[0],
                        lse_src[0],
                        o_src[1],
                        lse_src[1],
                        std::ptr::null(),
                        scratch.tmp_o_a.as_mut_void(),
                        ct,
                        self.total_dcp_heads,
                        self.head_dim,
                        dcp_rank * q_h,
                        q_h,
                        compute_stream.raw(),
                        self.is_real_cuda,
                    )?;
                    // Stage B: merge(2, 3) -> tmp_o_b [ct, q_h, head_dim]
                    call_dcp2_pair_p2p_lse_fp16_gated(
                        self.aot.as_deref(),
                        o_src[2],
                        lse_src[2],
                        o_src[3],
                        lse_src[3],
                        std::ptr::null(),
                        scratch.tmp_o_b.as_mut_void(),
                        ct,
                        self.total_dcp_heads,
                        self.head_dim,
                        dcp_rank * q_h,
                        q_h,
                        compute_stream.raw(),
                        self.is_real_cuda,
                    )?;

                    // Combine tiny float2 LSE slices `[ct, q_h, 2]` for pairs (0,1) and (2,3).
                    let q_lse_row_bytes = q_h * 8;
                    let total_lse_row_bytes = self.total_dcp_heads * 8;
                    let q_lse_total_bytes = ct * q_lse_row_bytes;
                    let head_byte_off = dcp_rank * q_lse_row_bytes;
                    if let Some(rt) = rt_opt {
                        for r in 0..4usize {
                            let src_lse =
                                (lse_src[r] as *const u8).add(head_byte_off) as *const c_void;
                            cuda_memcpy_2d_d2h_async_checked(
                                scratch.host_lse_in[r].as_mut_void(),
                                q_lse_row_bytes,
                                src_lse,
                                total_lse_row_bytes,
                                q_lse_row_bytes,
                                ct,
                                compute_stream.raw(),
                                true,
                            )?;
                        }
                        cuda_check(
                            (rt.stream_synchronize)(compute_stream.raw()),
                            "cudaStreamSynchronize(dcp4_lse_d2h)",
                        )?;
                        let p0 = scratch.host_lse_in[0].as_const_f32();
                        let p1 = scratch.host_lse_in[1].as_const_f32();
                        let p2 = scratch.host_lse_in[2].as_const_f32();
                        let p3 = scratch.host_lse_in[3].as_const_f32();
                        let dst_a = scratch.host_lse_ab[0].as_mut_f32();
                        let dst_b = scratch.host_lse_ab[1].as_mut_f32();
                        for idx in 0..(ct * q_h) {
                            let o2 = idx * 2;
                            let (ma, sa) = combine_lse_f32_pair(
                                *p0.add(o2),
                                *p0.add(o2 + 1),
                                *p1.add(o2),
                                *p1.add(o2 + 1),
                            );
                            *dst_a.add(o2) = ma;
                            *dst_a.add(o2 + 1) = sa;
                            let (mb, sb) = combine_lse_f32_pair(
                                *p2.add(o2),
                                *p2.add(o2 + 1),
                                *p3.add(o2),
                                *p3.add(o2 + 1),
                            );
                            *dst_b.add(o2) = mb;
                            *dst_b.add(o2 + 1) = sb;
                        }
                        cuda_check(
                            (rt.memcpy_async)(
                                scratch.tmp_lse_a.as_mut_void(),
                                scratch.host_lse_ab[0].as_const_void(),
                                q_lse_total_bytes,
                                CUDA_MEMCPY_HOST_TO_DEVICE,
                                compute_stream.raw(),
                            ),
                            "cudaMemcpyAsync(dcp4_lse_a_h2d)",
                        )?;
                        cuda_check(
                            (rt.memcpy_async)(
                                scratch.tmp_lse_b.as_mut_void(),
                                scratch.host_lse_ab[1].as_const_void(),
                                q_lse_total_bytes,
                                CUDA_MEMCPY_HOST_TO_DEVICE,
                                compute_stream.raw(),
                            ),
                            "cudaMemcpyAsync(dcp4_lse_b_h2d)",
                        )?;
                    } else {
                        let dst_a = scratch.tmp_lse_a.as_mut_void() as *mut f32;
                        let dst_b = scratch.tmp_lse_b.as_mut_void() as *mut f32;
                        for row in 0..ct {
                            for hl in 0..q_h {
                                let hg = dcp_rank * q_h + hl;
                                let src_off = (row * self.total_dcp_heads + hg) * 2;
                                let dst_off = (row * q_h + hl) * 2;
                                let (ma, sa) = combine_lse_f32_pair(
                                    *lse_src[0].add(src_off),
                                    *lse_src[0].add(src_off + 1),
                                    *lse_src[1].add(src_off),
                                    *lse_src[1].add(src_off + 1),
                                );
                                *dst_a.add(dst_off) = ma;
                                *dst_a.add(dst_off + 1) = sa;
                                let (mb, sb) = combine_lse_f32_pair(
                                    *lse_src[2].add(src_off),
                                    *lse_src[2].add(src_off + 1),
                                    *lse_src[3].add(src_off),
                                    *lse_src[3].add(src_off + 1),
                                );
                                *dst_b.add(dst_off) = mb;
                                *dst_b.add(dst_off + 1) = sb;
                            }
                        }
                    }

                    // Stage C: merge(a, b) with optional fused sigmoid(gate) -> out_chunk
                    call_dcp2_pair_p2p_lse_fp16_gated(
                        self.aot.as_deref(),
                        scratch.tmp_o_a.as_const_void(),
                        scratch.tmp_lse_a.as_const_void() as *const f32,
                        scratch.tmp_o_b.as_const_void(),
                        scratch.tmp_lse_b.as_const_void() as *const f32,
                        gate_chunk,
                        out_chunk,
                        ct,
                        q_h,
                        self.head_dim,
                        0,
                        q_h,
                        compute_stream.raw(),
                        self.is_real_cuda,
                    )?;
                }

                // 6. Record ev_reduce_done on compute_stream so peers can safely reuse slot `s`.
                if let Some(rt) = rt_opt {
                    cuda_check(
                        (rt.event_record)(rk.ev_reduce_done[s], compute_stream.raw()),
                        "cudaEventRecord(dcp2_ce_reduce_done)",
                    )?;
                }
                self.reduce_gate[s][dcp_rank].publish(slot_ep);
                Ok(())
            })();
            if let Err(err) = step_res {
                self.abort();
                return Err(err);
            }

            last_slot = Some(s);
            off += ct;
        }

        // Fence compute_stream on our own final outbound CE-DMA push so subsequent kernels / arena
        // restores cannot overwrite `local_o_fp16` / `local_lse_f32_2` while `comm_stream` reads them.
        if let (Some(ls), Some(rt)) = (last_slot, rt_opt) {
            cuda_check(
                (rt.stream_wait_event)(compute_stream.raw(), rk.ev_push_done[ls], 0),
                "cudaStreamWaitEvent(dcp2_ce_self_push_done)",
            )?;
        }
        Ok(())
    }

    /// Submit one head-split chunk `[row_offset .. row_offset + chunk_rows)` for asynchronous
    /// half-traffic peer CE-DMA exchange (`0.5x` PCIe bytes for `dcp == 2`, `0.25x` for `dcp == 4`).
    ///
    /// Head-split layout contract (`q_h = total_dcp_heads / dcp_size`):
    /// - `local_o_headsplit_fp16`: FP16 `[dcp_size, total_rows, q_h, head_dim]` where slice `r`
    ///   contains heads `r * q_h .. (r + 1) * q_h`.
    /// - `local_lse_headsplit_f32_2`: FP32 `[dcp_size, total_rows, q_h, 2]` (`{max_log2, sum}`).
    ///
    /// Each rank copies ONLY each peer `p`'s slice `p` (`q_h` heads) for rows
    /// `[row_offset .. row_offset + chunk_rows)` on high-priority `comm_stream` into `peer`'s
    /// 2-slot ping-pong staging buffer and returns immediately so `compute_stream` can launch
    /// `chunk k+1`'s `qsa_flash` concurrently with `chunk k`'s PCIe transfer!
    ///
    /// # Safety
    /// Device pointers must remain valid on `dcp_rank`'s GPU until
    /// [`Self::finish_reduce_fp16_headsplit_chunk`] (or [`Self::drain_headsplit_ticket_on_error`])
    /// and `compute_stream` finish. MUST NOT be called inside CUDA Graph capture.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn submit_reduce_fp16_headsplit_chunk(
        &self,
        dcp_rank: usize,
        local_o_headsplit_fp16: *const c_void,
        local_lse_headsplit_f32_2: *const f32,
        total_rows: usize,
        row_offset: usize,
        chunk_rows: usize,
        compute_stream: &CudaStream,
    ) -> Result<Dcp2PeerCeHeadSplitTicket> {
        if is_thread_local_capture_active() {
            return Err(Sm75Error::Cuda {
                code: -1,
                msg: "Dcp2PeerCeStage::submit_reduce_fp16_headsplit_chunk cannot run inside CUDA Graph capture".to_string(),
            });
        }
        let dcp = self.dcp_size;
        if dcp_rank >= dcp {
            return Err(Sm75Error::InvalidConfig(format!(
                "Dcp2PeerCeStage::submit_reduce_fp16_headsplit_chunk dcp_rank={dcp_rank} >= dcp_size={dcp}"
            )));
        }
        if chunk_rows == 0 {
            return Ok(Dcp2PeerCeHeadSplitTicket {
                dcp_rank,
                slot: 0,
                slot_ep: 0,
                row_offset,
                chunk_rows: 0,
                own_o_chunk: std::ptr::null(),
                own_lse_chunk: std::ptr::null(),
                is_noop: true,
            });
        }
        if chunk_rows > self.max_chunk_tokens {
            return Err(Sm75Error::InvalidConfig(format!(
                "Dcp2PeerCeStage::submit_reduce_fp16_headsplit_chunk chunk_rows={chunk_rows} > max_chunk_tokens={}",
                self.max_chunk_tokens
            )));
        }
        let end_row = row_offset.checked_add(chunk_rows).ok_or_else(|| {
            Sm75Error::InvalidConfig(
                "Dcp2PeerCeStage::submit_reduce_fp16_headsplit_chunk row_offset overflow".into(),
            )
        })?;
        if end_row > total_rows {
            return Err(Sm75Error::InvalidConfig(format!(
                "Dcp2PeerCeStage::submit_reduce_fp16_headsplit_chunk row range {row_offset}..{end_row} exceeds total_rows={total_rows}"
            )));
        }
        if local_o_headsplit_fp16.is_null() || local_lse_headsplit_f32_2.is_null() {
            return Err(Sm75Error::InvalidConfig(
                "Dcp2PeerCeStage::submit_reduce_fp16_headsplit_chunk null input pointer".into(),
            ));
        }

        let q_h = self.total_dcp_heads / dcp;
        let q_o_row_bytes = q_h * self.head_dim * 2;
        let q_lse_row_elems = q_h * 2;
        let q_o_bytes = chunk_rows * q_o_row_bytes;
        let q_lse_bytes = chunk_rows * q_lse_row_elems * 4;

        let rk = &self.ranks[dcp_rank];
        let rt_opt = if self.is_real_cuda {
            let rt = standalone_cudart().ok_or_else(|| Sm75Error::Cuda {
                code: -1,
                msg: "libcudart.so unavailable in Dcp2PeerCeStage::submit_reduce_fp16_headsplit_chunk".to_string(),
            })?;
            ensure_current_device(rt, rk.device_id)?;
            Some(rt)
        } else {
            None
        };

        let ep = self.rank_epoch[dcp_rank].0.fetch_add(1, Ordering::Relaxed) + 1;
        let s = (ep as usize) & 1;
        let slot_ep = (ep + 1) / 2;

        let own_o_chunk = (local_o_headsplit_fp16 as *const u8)
            .add((dcp_rank * total_rows + row_offset) * q_o_row_bytes)
            as *const c_void;
        let own_lse_chunk =
            local_lse_headsplit_f32_2.add((dcp_rank * total_rows + row_offset) * q_lse_row_elems);

        let step_res: Result<()> = (|| {
            // 1. Strict ordering: compute_stream -> ev_in_ready[s] -> comm_stream.
            if let Some(rt) = rt_opt {
                cuda_check(
                    (rt.event_record)(rk.ev_in_ready[s], compute_stream.raw()),
                    "cudaEventRecord(dcp2_ce_hs_in_ready)",
                )?;
                cuda_check(
                    (rt.stream_wait_event)(rk.comm_stream, rk.ev_in_ready[s], 0),
                    "cudaStreamWaitEvent(dcp2_ce_hs_in_ready)",
                )?;
            }

            // 2. Slot reuse fence: wait on GPU for every peer's prior reduce on slot `s`.
            if slot_ep > 1 {
                let prev_slot_ep = slot_ep - 1;
                for peer in 0..dcp {
                    if peer == dcp_rank {
                        continue;
                    }
                    self.reduce_gate[s][peer].wait_abortable(
                        prev_slot_ep,
                        &self.faulted,
                        "dcp_ce_hs_prev_reduce",
                    )?;
                    if let Some(rt) = rt_opt {
                        cuda_check(
                            (rt.stream_wait_event)(
                                rk.comm_stream,
                                self.ranks[peer].ev_reduce_done[s],
                                0,
                            ),
                            "cudaStreamWaitEvent(dcp2_ce_hs_prev_reduce)",
                        )?;
                    }
                }
            }

            // 3. Half-traffic (`q_h` heads) peer CE-DMA push: send ONLY slice `peer` to `peer`!
            for peer in 0..dcp {
                if peer == dcp_rank {
                    continue;
                }
                let rk_peer = &self.ranks[peer];
                let r_slot = dcp_recv_slot(peer, dcp_rank);
                let send_o = (local_o_headsplit_fp16 as *const u8)
                    .add((peer * total_rows + row_offset) * q_o_row_bytes)
                    as *const c_void;
                let send_lse = local_lse_headsplit_f32_2
                    .add((peer * total_rows + row_offset) * q_lse_row_elems)
                    as *const c_void;
                cuda_memcpy_peer_async_checked(
                    rk_peer.peer_o_recv[s][r_slot].as_mut_void(),
                    rk_peer.device_id,
                    send_o,
                    rk.device_id,
                    q_o_bytes,
                    rk.comm_stream,
                    self.is_real_cuda,
                )?;
                cuda_memcpy_peer_async_checked(
                    rk_peer.peer_lse_recv[s][r_slot].as_mut_void(),
                    rk_peer.device_id,
                    send_lse,
                    rk.device_id,
                    q_lse_bytes,
                    rk.comm_stream,
                    self.is_real_cuda,
                )?;
            }
            if let Some(rt) = rt_opt {
                cuda_check(
                    (rt.event_record)(rk.ev_push_done[s], rk.comm_stream),
                    "cudaEventRecord(dcp2_ce_hs_push_done)",
                )?;
            }
            self.push_gate[s][dcp_rank].publish(slot_ep);
            Ok(())
        })();
        if let Err(err) = step_res {
            self.abort();
            return Err(err);
        }

        Ok(Dcp2PeerCeHeadSplitTicket {
            dcp_rank,
            slot: s,
            slot_ep,
            row_offset,
            chunk_rows,
            own_o_chunk,
            own_lse_chunk,
            is_noop: false,
        })
    }

    /// Complete a chunk submitted by [`Self::submit_reduce_fp16_headsplit_chunk`]: fences
    /// `compute_stream` on peer CE-DMA arrival, runs lossless FP32 LSE merge + optional fused
    /// `sigmoid(gate)` (`sm75_dcp2_pair_p2p_lse_fp16_gated` on `q_h` contiguous heads,
    /// `group_offset = 0, group_count = q_h`) into `out_fp16[row_offset .. row_offset + chunk_rows]`,
    /// publishes `ev_reduce_done[slot]` to release the ping-pong slot, and fences `compute_stream`
    /// on this rank's outbound `ev_push_done[slot]` for race-free arena reclamation.
    ///
    /// - `gate_fp16`: optional FP16 `[total_rows, q_h, head_dim]` (base pointer for full tensor,
    ///   indexed by `ticket.row_offset()`) or NULL for ungated output.
    /// - `out_fp16`: FP16 `[total_rows, q_h, head_dim]` (base pointer for full tensor, indexed by
    ///   `ticket.row_offset()`).
    ///
    /// # Safety
    /// `gate_fp16` (if non-null) and `out_fp16` must be valid for `row_offset + chunk_rows` rows
    /// on `dcp_rank`'s GPU.
    pub unsafe fn finish_reduce_fp16_headsplit_chunk(
        &self,
        ticket: Dcp2PeerCeHeadSplitTicket,
        gate_fp16: *const c_void,
        out_fp16: *mut c_void,
        compute_stream: &CudaStream,
    ) -> Result<()> {
        if ticket.is_noop || ticket.chunk_rows == 0 {
            return Ok(());
        }
        let dcp = self.dcp_size;
        let dcp_rank = ticket.dcp_rank;
        let s = ticket.slot;
        let slot_ep = ticket.slot_ep;
        let ct = ticket.chunk_rows;
        let q_h = self.total_dcp_heads / dcp;
        let out_row_bytes = q_h * self.head_dim * 2;
        let gate_chunk = if gate_fp16.is_null() {
            std::ptr::null()
        } else {
            (gate_fp16 as *const u8).add(ticket.row_offset * out_row_bytes) as *const c_void
        };
        let out_chunk =
            (out_fp16 as *mut u8).add(ticket.row_offset * out_row_bytes) as *mut c_void;

        let rk = &self.ranks[dcp_rank];
        let rt_opt = if self.is_real_cuda {
            let rt = standalone_cudart().ok_or_else(|| Sm75Error::Cuda {
                code: -1,
                msg: "libcudart.so unavailable in Dcp2PeerCeStage::finish_reduce_fp16_headsplit_chunk".to_string(),
            })?;
            ensure_current_device(rt, rk.device_id)?;
            Some(rt)
        } else {
            None
        };

        let step_res: Result<()> = (|| {
            // 1. Fence compute_stream on every peer's half-traffic CE-DMA arrival.
            for peer in 0..dcp {
                if peer == dcp_rank {
                    continue;
                }
                self.push_gate[s][peer].wait_abortable(
                    slot_ep,
                    &self.faulted,
                    "dcp_ce_hs_peer_push",
                )?;
                if let Some(rt) = rt_opt {
                    cuda_check(
                        (rt.stream_wait_event)(
                            compute_stream.raw(),
                            self.ranks[peer].ev_push_done[s],
                            0,
                        ),
                        "cudaStreamWaitEvent(dcp2_ce_hs_peer_push_done)",
                    )?;
                }
            }

            // 2. Local FP32 LSE merge + optional fused sigmoid gate on contiguous `q_h` heads!
            if dcp == 2 {
                call_dcp2_pair_p2p_lse_fp16_gated(
                    self.aot.as_deref(),
                    ticket.own_o_chunk,
                    ticket.own_lse_chunk,
                    rk.peer_o_recv[s][0].as_const_void(),
                    rk.peer_lse_recv[s][0].as_const_void() as *const f32,
                    gate_chunk,
                    out_chunk,
                    ct,
                    q_h,
                    self.head_dim,
                    0,
                    q_h,
                    compute_stream.raw(),
                    self.is_real_cuda,
                )?;
            } else {
                // dcp == 4: exact 2-stage binary-tree merge over contiguous `[ct, q_h, head_dim]`
                // and `[ct, q_h, 2]` slices (0.25x PCIe traffic & contiguous 1D LSE combine!).
                let scratch = rk.dcp4_scratch.as_ref().ok_or_else(|| Sm75Error::Cuda {
                    code: -1,
                    msg: "Dcp2PeerCeStage DCP4 headsplit missing dcp4_scratch".to_string(),
                })?;
                let mut o_src = [std::ptr::null::<c_void>(); 4];
                let mut lse_src = [std::ptr::null::<f32>(); 4];
                for r in 0..4usize {
                    if r == dcp_rank {
                        o_src[r] = ticket.own_o_chunk;
                        lse_src[r] = ticket.own_lse_chunk;
                    } else {
                        let r_slot = dcp_recv_slot(dcp_rank, r);
                        o_src[r] = rk.peer_o_recv[s][r_slot].as_const_void();
                        lse_src[r] = rk.peer_lse_recv[s][r_slot].as_const_void() as *const f32;
                    }
                }
                call_dcp2_pair_p2p_lse_fp16_gated(
                    self.aot.as_deref(),
                    o_src[0],
                    lse_src[0],
                    o_src[1],
                    lse_src[1],
                    std::ptr::null(),
                    scratch.tmp_o_a.as_mut_void(),
                    ct,
                    q_h,
                    self.head_dim,
                    0,
                    q_h,
                    compute_stream.raw(),
                    self.is_real_cuda,
                )?;
                call_dcp2_pair_p2p_lse_fp16_gated(
                    self.aot.as_deref(),
                    o_src[2],
                    lse_src[2],
                    o_src[3],
                    lse_src[3],
                    std::ptr::null(),
                    scratch.tmp_o_b.as_mut_void(),
                    ct,
                    q_h,
                    self.head_dim,
                    0,
                    q_h,
                    compute_stream.raw(),
                    self.is_real_cuda,
                )?;
                let q_lse_total_bytes = ct * q_h * 8;
                if let Some(rt) = rt_opt {
                    for r in 0..4usize {
                        cuda_check(
                            (rt.memcpy_async)(
                                scratch.host_lse_in[r].as_mut_void(),
                                lse_src[r] as *const c_void,
                                q_lse_total_bytes,
                                CUDA_MEMCPY_DEVICE_TO_HOST,
                                compute_stream.raw(),
                            ),
                            "cudaMemcpyAsync(dcp4_hs_lse_d2h)",
                        )?;
                    }
                    cuda_check(
                        (rt.stream_synchronize)(compute_stream.raw()),
                        "cudaStreamSynchronize(dcp4_hs_lse_d2h)",
                    )?;
                    let p0 = scratch.host_lse_in[0].as_const_f32();
                    let p1 = scratch.host_lse_in[1].as_const_f32();
                    let p2 = scratch.host_lse_in[2].as_const_f32();
                    let p3 = scratch.host_lse_in[3].as_const_f32();
                    let dst_a = scratch.host_lse_ab[0].as_mut_f32();
                    let dst_b = scratch.host_lse_ab[1].as_mut_f32();
                    for idx in 0..(ct * q_h) {
                        let o2 = idx * 2;
                        let (ma, sa) = combine_lse_f32_pair(
                            *p0.add(o2),
                            *p0.add(o2 + 1),
                            *p1.add(o2),
                            *p1.add(o2 + 1),
                        );
                        *dst_a.add(o2) = ma;
                        *dst_a.add(o2 + 1) = sa;
                        let (mb, sb) = combine_lse_f32_pair(
                            *p2.add(o2),
                            *p2.add(o2 + 1),
                            *p3.add(o2),
                            *p3.add(o2 + 1),
                        );
                        *dst_b.add(o2) = mb;
                        *dst_b.add(o2 + 1) = sb;
                    }
                    cuda_check(
                        (rt.memcpy_async)(
                            scratch.tmp_lse_a.as_mut_void(),
                            scratch.host_lse_ab[0].as_const_void(),
                            q_lse_total_bytes,
                            CUDA_MEMCPY_HOST_TO_DEVICE,
                            compute_stream.raw(),
                        ),
                        "cudaMemcpyAsync(dcp4_hs_lse_a_h2d)",
                    )?;
                    cuda_check(
                        (rt.memcpy_async)(
                            scratch.tmp_lse_b.as_mut_void(),
                            scratch.host_lse_ab[1].as_const_void(),
                            q_lse_total_bytes,
                            CUDA_MEMCPY_HOST_TO_DEVICE,
                            compute_stream.raw(),
                        ),
                        "cudaMemcpyAsync(dcp4_hs_lse_b_h2d)",
                    )?;
                } else {
                    let dst_a = scratch.tmp_lse_a.as_mut_void() as *mut f32;
                    let dst_b = scratch.tmp_lse_b.as_mut_void() as *mut f32;
                    for idx in 0..(ct * q_h) {
                        let o2 = idx * 2;
                        let (ma, sa) = combine_lse_f32_pair(
                            *lse_src[0].add(o2),
                            *lse_src[0].add(o2 + 1),
                            *lse_src[1].add(o2),
                            *lse_src[1].add(o2 + 1),
                        );
                        *dst_a.add(o2) = ma;
                        *dst_a.add(o2 + 1) = sa;
                        let (mb, sb) = combine_lse_f32_pair(
                            *lse_src[2].add(o2),
                            *lse_src[2].add(o2 + 1),
                            *lse_src[3].add(o2),
                            *lse_src[3].add(o2 + 1),
                        );
                        *dst_b.add(o2) = mb;
                        *dst_b.add(o2 + 1) = sb;
                    }
                }
                call_dcp2_pair_p2p_lse_fp16_gated(
                    self.aot.as_deref(),
                    scratch.tmp_o_a.as_const_void(),
                    scratch.tmp_lse_a.as_const_void() as *const f32,
                    scratch.tmp_o_b.as_const_void(),
                    scratch.tmp_lse_b.as_const_void() as *const f32,
                    gate_chunk,
                    out_chunk,
                    ct,
                    q_h,
                    self.head_dim,
                    0,
                    q_h,
                    compute_stream.raw(),
                    self.is_real_cuda,
                )?;
            }

            // 3. Publish ev_reduce_done[s] so peers can safely reuse slot `s`.
            if let Some(rt) = rt_opt {
                cuda_check(
                    (rt.event_record)(rk.ev_reduce_done[s], compute_stream.raw()),
                    "cudaEventRecord(dcp2_ce_hs_reduce_done)",
                )?;
            }
            self.reduce_gate[s][dcp_rank].publish(slot_ep);

            // 4. Fence compute_stream on our own outbound push for slot `s` so subsequent arena
            //    reclamation cannot overwrite `local_o_headsplit_fp16` while `comm_stream` reads it.
            if let Some(rt) = rt_opt {
                cuda_check(
                    (rt.stream_wait_event)(compute_stream.raw(), rk.ev_push_done[s], 0),
                    "cudaStreamWaitEvent(dcp2_ce_hs_self_push_done)",
                )?;
            }
            Ok(())
        })();
        if let Err(err) = step_res {
            self.abort();
            return Err(err);
        }
        Ok(())
    }

    /// Best-effort error-path drain for an un-finished [`Dcp2PeerCeHeadSplitTicket`]: signals peer
    /// abort and synchronizes `comm_stream` so no dangling CE-DMA touches reclaimed arena memory.
    pub fn drain_headsplit_ticket_on_error(&self, ticket: Dcp2PeerCeHeadSplitTicket) {
        if ticket.is_noop {
            return;
        }
        self.abort();
        if self.is_real_cuda && ticket.dcp_rank < self.dcp_size {
            if let Some(rt) = standalone_cudart() {
                let rk = &self.ranks[ticket.dcp_rank];
                let _ = unsafe { ensure_current_device(rt, rk.device_id) };
                let _ = unsafe { (rt.stream_synchronize)(rk.comm_stream) };
            }
        }
    }

    /// Convenience full-tensor half-traffic head-split reduce auto-chunking `total_rows` by
    /// `max_chunk_tokens` using 2-slot ping-pong (`submit` + `finish`).
    ///
    /// # Safety
    /// All non-null device pointers must be valid for `total_rows` rows on `dcp_rank`'s GPU.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn reduce_fp16_headsplit_gated(
        &self,
        dcp_rank: usize,
        local_o_headsplit_fp16: *const c_void,
        local_lse_headsplit_f32_2: *const f32,
        gate_fp16: *const c_void,
        out_fp16: *mut c_void,
        total_rows: usize,
        compute_stream: &CudaStream,
    ) -> Result<()> {
        if total_rows == 0 {
            return Ok(());
        }
        let mut off = 0usize;
        let mut pending: Option<Dcp2PeerCeHeadSplitTicket> = None;
        while off < total_rows {
            let ct = (total_rows - off).min(self.max_chunk_tokens);
            let next_tk = match self.submit_reduce_fp16_headsplit_chunk(
                dcp_rank,
                local_o_headsplit_fp16,
                local_lse_headsplit_f32_2,
                total_rows,
                off,
                ct,
                compute_stream,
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
                    prev,
                    gate_fp16,
                    out_fp16,
                    compute_stream,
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
            self.finish_reduce_fp16_headsplit_chunk(last, gate_fp16, out_fp16, compute_stream)?;
        }
        Ok(())
    }

    /// Return `true` when peer CE-DMA [`Dcp2PeerCeStage`] (both `allgather_q_fp16` and
    /// `reduce_fp16_gated`) should be enabled for `dcp ∈ {2, 4}`.
    #[inline]
    pub fn should_enable(
        dcp: usize,
        intra_pix_p2p: bool,
        all_pairs_p2p: bool,
        is_mock: bool,
    ) -> bool {
        matches!(dcp, 2 | 4)
            && (intra_pix_p2p || all_pairs_p2p)
            && (is_mock
                || (has_cuda_memcpy_peer_async()
                    && has_cuda_memcpy_2d_async()
                    && has_c202_aot_symbols()))
    }

    /// Return `true` when this stage can execute [`Self::allgather_q_fp16`] without falling back.
    #[inline]
    pub fn can_allgather_q_fp16(&self) -> bool {
        !self.is_real_cuda || (has_cuda_memcpy_peer_async() && has_cuda_memcpy_2d_async())
    }

    /// Execute lossless peer CE-DMA DCP (`dcp ∈ {2, 4}`) Q-head AllGather (Contract `C-402`):
    /// exchanges FP16 Q tensors between all `dcp` peer ranks using `cudaMemcpyPeerAsync` on the
    /// dedicated `comm_stream`, then packs local + peer slices into `out_packed_q_dev` via local
    /// GPU `cudaMemcpy2DAsync` D2D (0 SM UVA, 0 host DDR4, zero blocking CPU GPU-sync).
    ///
    /// # Safety
    /// `local_q_fp16` and `out_packed_q_dev` must be valid non-overlapping device pointers for
    /// `num_tokens` rows on `dcp_rank`'s GPU.
    pub unsafe fn allgather_q_fp16(
        &self,
        dcp_rank: usize,
        local_q_fp16: *const c_void,
        out_packed_q_dev: *mut c_void,
        num_tokens: usize,
        compute_stream: &CudaStream,
    ) -> Result<()> {
        let dcp = self.dcp_size;
        if dcp_rank >= dcp {
            return Err(Sm75Error::InvalidConfig(format!(
                "Dcp2PeerCeStage::allgather_q_fp16 dcp_rank={dcp_rank} >= dcp_size={dcp}"
            )));
        }
        if num_tokens == 0 {
            return Ok(());
        }
        if local_q_fp16.is_null() || out_packed_q_dev.is_null() {
            return Err(Sm75Error::InvalidConfig(
                "Dcp2PeerCeStage::allgather_q_fp16 null pointer".to_string(),
            ));
        }
        if (local_q_fp16 as usize) == (out_packed_q_dev as usize) {
            return Err(Sm75Error::InvalidConfig(
                "Dcp2PeerCeStage::allgather_q_fp16 local_q_fp16 and out_packed_q_dev must not alias"
                    .to_string(),
            ));
        }

        let q_h = self.total_dcp_heads / dcp;
        let local_row_bytes = q_h * self.head_dim * 2;
        let all_row_bytes = self.total_dcp_heads * self.head_dim * 2;
        let rk = &self.ranks[dcp_rank];
        let rt_opt = if self.is_real_cuda {
            let rt = standalone_cudart().ok_or_else(|| Sm75Error::Cuda {
                code: -1,
                msg: "libcudart.so unavailable in Dcp2PeerCeStage::allgather_q_fp16".to_string(),
            })?;
            if !has_cuda_memcpy_2d_async() {
                return Err(Sm75Error::Cuda {
                    code: -1,
                    msg: "cudaMemcpy2DAsync unavailable in Dcp2PeerCeStage::allgather_q_fp16"
                        .to_string(),
                });
            }
            ensure_current_device(rt, rk.device_id)?;
            Some(rt)
        } else {
            None
        };

        let mut off = 0usize;
        let mut last_slot: Option<usize> = None;
        while off < num_tokens {
            let ct = (num_tokens - off).min(self.max_chunk_tokens);
            let ep = self.rank_epoch[dcp_rank].0.fetch_add(1, Ordering::Relaxed) + 1;
            let s = (ep as usize) & 1;
            let slot_ep = (ep + 1) / 2;
            let q_bytes = ct * local_row_bytes;

            let q_chunk = (local_q_fp16 as *const u8).add(off * local_row_bytes) as *const c_void;
            let out_chunk = (out_packed_q_dev as *mut u8).add(off * all_row_bytes);
            let out_local = out_chunk.add(dcp_rank * local_row_bytes) as *mut c_void;

            let step_res: Result<()> = (|| {
                // 1. Strict ordering: compute_stream -> ev_in_ready -> comm_stream.
                if let Some(rt) = rt_opt {
                    cuda_check(
                        (rt.event_record)(rk.ev_in_ready[s], compute_stream.raw()),
                        "cudaEventRecord(dcp2_ce_q_in_ready)",
                    )?;
                    cuda_check(
                        (rt.stream_wait_event)(rk.comm_stream, rk.ev_in_ready[s], 0),
                        "cudaStreamWaitEvent(dcp2_ce_q_in_ready)",
                    )?;
                }

                // 2. Slot reuse fence: wait on GPU for every peer's prior consume on slot `s`.
                if slot_ep > 1 {
                    let prev_slot_ep = slot_ep - 1;
                    for peer in 0..dcp {
                        if peer == dcp_rank {
                            continue;
                        }
                        self.reduce_gate[s][peer].wait_abortable(
                            prev_slot_ep,
                            &self.faulted,
                            "dcp_ce_q_prev_consume",
                        )?;
                        if let Some(rt) = rt_opt {
                            cuda_check(
                                (rt.stream_wait_event)(
                                    rk.comm_stream,
                                    self.ranks[peer].ev_reduce_done[s],
                                    0,
                                ),
                                "cudaStreamWaitEvent(dcp2_ce_q_prev_consume)",
                            )?;
                        }
                    }
                }

                // 3. Peer CE-DMA push directly into every peer's `peer_o_recv[s][slot]`.
                for peer in 0..dcp {
                    if peer == dcp_rank {
                        continue;
                    }
                    let rk_peer = &self.ranks[peer];
                    let r_slot = dcp_recv_slot(peer, dcp_rank);
                    cuda_memcpy_peer_async_checked(
                        rk_peer.peer_o_recv[s][r_slot].as_mut_void(),
                        rk_peer.device_id,
                        q_chunk,
                        rk.device_id,
                        q_bytes,
                        rk.comm_stream,
                        self.is_real_cuda,
                    )?;
                }
                if let Some(rt) = rt_opt {
                    cuda_check(
                        (rt.event_record)(rk.ev_push_done[s], rk.comm_stream),
                        "cudaEventRecord(dcp2_ce_q_push_done)",
                    )?;
                }
                self.push_gate[s][dcp_rank].publish(slot_ep);

                // 4. Overlapped with PCIe CE-DMA: pack local Q slice into `out_packed_q_dev`.
                cuda_memcpy_2d_d2d_async_checked(
                    out_local,
                    all_row_bytes,
                    q_chunk,
                    local_row_bytes,
                    local_row_bytes,
                    ct,
                    compute_stream.raw(),
                    self.is_real_cuda,
                )?;

                // 5-6. Wait on every peer's CE-DMA arrival and pack its slice into `out_packed_q_dev`.
                for peer in 0..dcp {
                    if peer == dcp_rank {
                        continue;
                    }
                    self.push_gate[s][peer].wait_abortable(
                        slot_ep,
                        &self.faulted,
                        "dcp_ce_q_peer_push",
                    )?;
                    if let Some(rt) = rt_opt {
                        cuda_check(
                            (rt.stream_wait_event)(
                                compute_stream.raw(),
                                self.ranks[peer].ev_push_done[s],
                                0,
                            ),
                            "cudaStreamWaitEvent(dcp2_ce_q_peer_push_done)",
                        )?;
                    }
                    let r_slot = dcp_recv_slot(dcp_rank, peer);
                    let out_peer = out_chunk.add(peer * local_row_bytes) as *mut c_void;
                    cuda_memcpy_2d_d2d_async_checked(
                        out_peer,
                        all_row_bytes,
                        rk.peer_o_recv[s][r_slot].as_const_void(),
                        local_row_bytes,
                        local_row_bytes,
                        ct,
                        compute_stream.raw(),
                        self.is_real_cuda,
                    )?;
                }

                // 7. Record ev_reduce_done on compute_stream so peers can safely reuse slot `s`.
                if let Some(rt) = rt_opt {
                    cuda_check(
                        (rt.event_record)(rk.ev_reduce_done[s], compute_stream.raw()),
                        "cudaEventRecord(dcp2_ce_q_consume_done)",
                    )?;
                }
                self.reduce_gate[s][dcp_rank].publish(slot_ep);
                Ok(())
            })();
            if let Err(err) = step_res {
                self.abort();
                return Err(err);
            }

            last_slot = Some(s);
            off += ct;
        }

        // Fence compute_stream on our own final outbound CE-DMA push so subsequent kernels / arena
        // restores cannot overwrite `local_q_fp16` while `comm_stream` is still reading it.
        if let (Some(ls), Some(rt)) = (last_slot, rt_opt) {
            cuda_check(
                (rt.stream_wait_event)(compute_stream.raw(), rk.ev_push_done[ls], 0),
                "cudaStreamWaitEvent(dcp2_ce_q_self_push_done)",
            )?;
        }
        Ok(())
    }
}

/* ------------------------------------------------------------------------- */
/* 5. Startup 10 ms Empirical Bandwidth Auto-Router (`probe_best_prefill_ar`)*/
/* ------------------------------------------------------------------------- */

const PREFILL_AR_PROBE_BUDGET_MS: f64 = 150.0;
const PREFILL_AR_PROBE_ELEMS: usize = 512 * 2048; // 2 MiB FP16 payload

/// Returns `true` when `device_ids` has an even length (`>= 2`) and every adjacent pair
/// `(2k, 2k + 1)` has bidirectional P2P connectivity (`0<->1`, `2<->3`, ...).
pub fn has_intra_pair_p2p(
    runtime: &CudaRuntime,
    device_ids: &[i32],
    topology: Option<&P2pTopologyMatrix>,
) -> bool {
    let n = device_ids.len();
    if n < 2 || (n & 1) != 0 {
        return false;
    }
    let link_ok = |a: usize, b: usize| -> bool {
        if let Some(topo) = topology {
            topo.can_access_peer(a, b) && topo.can_access_peer(b, a)
        } else {
            runtime
                .can_access_peer(device_ids[a], device_ids[b])
                .unwrap_or(false)
                && runtime
                    .can_access_peer(device_ids[b], device_ids[a])
                    .unwrap_or(false)
        }
    };
    (0..n).step_by(2).all(|base| link_ok(base, base + 1))
}

/// Returns `true` when [`HierPairP2pHostPinnedState`] (intra-pair CE-DMA + half-DDR4
/// cross-pair HostPinned AR & `all_gather_i32`) should be enabled for `world_size ∈ {4, 8}`
/// (or explicit `HierP2pHostPinned` request on `world_size ∈ {2, 4, 8}`).
#[inline]
pub fn should_enable_hier_pair_p2p(
    world_size: usize,
    p2p_dma_mode: P2pDmaMode,
    requested_route: PrefillArRoute,
    switch_full_mesh: bool,
    intra_pair_p2p: bool,
    has_ce_p2p: bool,
) -> bool {
    if !matches!(world_size, 2 | 4 | 8)
        || matches!(p2p_dma_mode, P2pDmaMode::Disabled)
        || !intra_pair_p2p
        || !has_ce_p2p
    {
        return false;
    }
    match requested_route {
        PrefillArRoute::HierP2pHostPinned => true,
        PrefillArRoute::Auto => {
            world_size >= 4
                && !switch_full_mesh
                && !matches!(p2p_dma_mode, P2pDmaMode::Pinned)
        }
        PrefillArRoute::DirectP2pButterfly | PrefillArRoute::HostPinnedAsyncCoarse => false,
    }
}

/// Contract `C-402` topology gate for enabling the C-202/C-402 2-MB Prefill collective backend
/// (preserved for backwards compatibility; prefer [`should_enable_c202_prefill_ar_v3`] for
/// half-mesh + dual-root-complex awareness).
#[inline]
pub fn should_enable_c202_prefill_ar_v2(
    world_size: usize,
    p2p_dma_mode: P2pDmaMode,
    requested_route: PrefillArRoute,
    switch_full_mesh: bool,
    intra_pair_p2p: bool,
    has_ce_p2p: bool,
) -> bool {
    matches!(world_size, 2 | 4 | 8)
        && !matches!(p2p_dma_mode, P2pDmaMode::Disabled)
        && (switch_full_mesh
            || requested_route != PrefillArRoute::Auto
            || should_enable_hier_pair_p2p(
                world_size,
                p2p_dma_mode,
                requested_route,
                switch_full_mesh,
                intra_pair_p2p,
                has_ce_p2p,
            ))
}

/// Issue #20 / v0.2.2-beta7 topology gate: enables the C-202/C-402 Prefill collective backend
/// whenever `switch_full_mesh` OR half-mesh single-RC (`all_pairs_p2p && !dual_root_complex`,
/// e.g. 4xSwitchtec `pix=2` pairs!) OR `should_enable_hier_pair_p2p` OR an explicit route is set.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn should_enable_c202_prefill_ar_v3(
    world_size: usize,
    p2p_dma_mode: P2pDmaMode,
    requested_route: PrefillArRoute,
    switch_full_mesh: bool,
    all_pairs_p2p: bool,
    dual_root_complex: bool,
    intra_pair_p2p: bool,
    has_ce_p2p: bool,
) -> bool {
    matches!(world_size, 2 | 4 | 8)
        && !matches!(p2p_dma_mode, P2pDmaMode::Disabled)
        && (switch_full_mesh
            || (all_pairs_p2p
                && !dual_root_complex
                && has_ce_p2p
                && !matches!(p2p_dma_mode, P2pDmaMode::Pinned))
            || requested_route != PrefillArRoute::Auto
            || should_enable_hier_pair_p2p(
                world_size,
                p2p_dma_mode,
                requested_route,
                switch_full_mesh,
                intra_pair_p2p,
                has_ce_p2p,
            ))
}

/// Unified v0.2.2-beta10 gate enabling the Prefill 2-MB collective backend (including
/// [`HostPinnedAsyncArEngine`] with L3-resident adaptive 1 MiB chunking on non-Switch TP2/TP4/TP8
/// hosts — removing the `!has_switch_pairs` bypass!) whenever `world_size in {2, 4, 8}`,
/// `p2p_dma_mode != Disabled`, and `policy` is neither `None` nor `NcclFp16`.
#[inline]
pub fn should_enable_unified_prefill_ar(
    world_size: usize,
    p2p_dma_mode: P2pDmaMode,
    policy: PrefillArRoutePolicy,
) -> bool {
    matches!(world_size, 2 | 4 | 8)
        && !matches!(p2p_dma_mode, P2pDmaMode::Disabled)
        && !policy.is_noop()
        && !policy.uses_nccl()
}

/// Unified v0.2.2-beta10 route resolver mapping `(policy, has_switch_pairs, ...)` to the optimal
/// lossless FP16+FP32 [`PrefillArRoute`] without bypassing [`HostPinnedAsyncArEngine`] on
/// non-Switch PHB/NODE (X299) hosts.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn select_unified_prefill_ar_route(
    world_size: usize,
    p2p_dma_mode: P2pDmaMode,
    policy: PrefillArRoutePolicy,
    has_switch_pairs: bool,
    switch_full_mesh: bool,
    all_pairs_p2p: bool,
    dual_root_complex: bool,
    intra_pair_p2p: bool,
    has_ce_p2p: bool,
) -> Option<PrefillArRoute> {
    if !should_enable_unified_prefill_ar(world_size, p2p_dma_mode, policy) {
        return None;
    }
    if matches!(p2p_dma_mode, P2pDmaMode::Pinned)
        || matches!(
            policy,
            PrefillArRoutePolicy::HostPinnedAsyncCoarse | PrefillArRoutePolicy::HostPinnedPipelined
        )
    {
        return Some(PrefillArRoute::HostPinnedAsyncCoarse);
    }
    match policy {
        PrefillArRoutePolicy::DirectP2pButterfly => {
            if has_ce_p2p && all_pairs_p2p {
                Some(PrefillArRoute::DirectP2pButterfly)
            } else if has_ce_p2p && intra_pair_p2p && world_size >= 4 {
                Some(PrefillArRoute::HierP2pHostPinned)
            } else {
                Some(PrefillArRoute::HostPinnedAsyncCoarse)
            }
        }
        PrefillArRoutePolicy::HierP2pHostPinned => {
            if has_ce_p2p && intra_pair_p2p {
                Some(PrefillArRoute::HierP2pHostPinned)
            } else {
                Some(PrefillArRoute::HostPinnedAsyncCoarse)
            }
        }
        PrefillArRoutePolicy::Auto => {
            if !has_switch_pairs || !has_ce_p2p {
                // Non-Switch PHB/NODE (e.g. X299 4-ch DDR4): unconditionally select unified
                // L3-resident `HostPinnedAsyncArEngine` (zero cross-RC P2P throttle).
                Some(PrefillArRoute::HostPinnedAsyncCoarse)
            } else if all_pairs_p2p && (switch_full_mesh || !dual_root_complex) {
                Some(PrefillArRoute::DirectP2pButterfly)
            } else if intra_pair_p2p && world_size >= 4 {
                Some(PrefillArRoute::HierP2pHostPinned)
            } else if all_pairs_p2p && world_size == 2 {
                Some(PrefillArRoute::DirectP2pButterfly)
            } else {
                Some(PrefillArRoute::HostPinnedAsyncCoarse)
            }
        }
        PrefillArRoutePolicy::None
        | PrefillArRoutePolicy::NcclFp16
        | PrefillArRoutePolicy::HostPinnedAsyncCoarse
        | PrefillArRoutePolicy::HostPinnedPipelined => None,
    }
}

fn check_p2p_links_for_world_size(
    runtime: &CudaRuntime,
    device_ids: &[i32],
    topology: Option<&P2pTopologyMatrix>,
) -> (bool, bool) {
    let n = device_ids.len();
    if !matches!(n, 2 | 4 | 8) {
        return (false, false);
    }
    let link_ok = |a: usize, b: usize| -> bool {
        if let Some(topo) = topology {
            topo.can_access_peer(a, b) && topo.can_access_peer(b, a)
        } else {
            runtime
                .can_access_peer(device_ids[a], device_ids[b])
                .unwrap_or(false)
                && runtime
                    .can_access_peer(device_ids[b], device_ids[a])
                    .unwrap_or(false)
        }
    };
    let pair_ok = (0..n).step_by(2).all(|r| link_ok(r, r + 1));
    if !pair_ok {
        return (false, false);
    }
    let butterfly_ok = match n {
        2 => true,
        4 => link_ok(0, 2) && link_ok(1, 3),
        8 => {
            [0usize, 1, 4, 5].iter().all(|&r| link_ok(r, r ^ 2))
                && (0..4usize).all(|r| link_ok(r, r ^ 4))
        }
        _ => false,
    };
    (pair_ok, butterfly_ok)
}

struct ProbeStreamsGuard<'a> {
    rt: &'a CudartApi,
    device_ids: Vec<i32>,
    orig_dev: c_int,
    has_orig_dev: bool,
    streams: Vec<*mut c_void>,
    ev1: Vec<*mut c_void>,
    ev2: Vec<*mut c_void>,
}

impl<'a> Drop for ProbeStreamsGuard<'a> {
    fn drop(&mut self) {
        for r in 0..self.device_ids.len() {
            if unsafe { (self.rt.set_device)(self.device_ids[r]) } == CUDA_SUCCESS {
                if !self.streams[r].is_null() {
                    let _ = unsafe { (self.rt.stream_synchronize)(self.streams[r]) };
                }
                if !self.ev2[r].is_null() {
                    let _ = unsafe { (self.rt.event_destroy)(self.ev2[r]) };
                    self.ev2[r] = std::ptr::null_mut();
                }
                if !self.ev1[r].is_null() {
                    let _ = unsafe { (self.rt.event_destroy)(self.ev1[r]) };
                    self.ev1[r] = std::ptr::null_mut();
                }
                if !self.streams[r].is_null() {
                    let _ = unsafe { (self.rt.stream_destroy)(self.streams[r]) };
                    self.streams[r] = std::ptr::null_mut();
                }
            }
        }
        if self.has_orig_dev {
            let _ = unsafe { (self.rt.set_device)(self.orig_dev) };
        }
        let _ = self.rt.clear_last_error();
    }
}

fn run_real_prefill_ar_probe(
    runtime: &CudaRuntime,
    device_ids: &[i32],
    pair_p2p_ok: bool,
    butterfly_p2p_ok: bool,
    t0: Instant,
) -> (Option<f64>, Option<f64>, Option<f64>) {
    let tp = device_ids.len();
    if !matches!(tp, 2 | 4 | 8) {
        return (None, None, None);
    }
    let Some(rt) = runtime.cudart.as_ref() else {
        return (None, None, None);
    };
    let aot_opt = get_or_load_c202_aot_symbols();
    let has_ce_p2p = has_cuda_memcpy_peer_async() && aot_opt.is_some();

    let devs = device_ids.to_vec();
    let mut orig_dev: c_int = 0;
    let has_orig_dev = unsafe { (rt.get_device)(&mut orig_dev) } == CUDA_SUCCESS;

    let full_bytes = PREFILL_AR_PROBE_ELEMS * 2;
    let half_elems = PREFILL_AR_PROBE_ELEMS / 2;
    let half_bytes = half_elems * 2;

    // Declare device/pinned buffers BEFORE `guard` so `guard` drops first (syncing and destroying
    // streams/events before any temporary VRAM or pinned buffers are freed).
    let mut dev_bufs: Vec<OwnedDeviceBytes> = Vec::with_capacity(tp);
    let mut dev_recvs: Vec<OwnedDeviceBytes> = Vec::with_capacity(tp);
    let mut h_in: Vec<PortablePinnedBytes> = Vec::with_capacity(tp);
    for &dev in &devs {
        let Ok(b) = OwnedDeviceBytes::allocate(runtime, dev, full_bytes) else {
            return (None, None, None);
        };
        let Ok(rv) = OwnedDeviceBytes::allocate(runtime, dev, half_bytes) else {
            return (None, None, None);
        };
        let Ok(hi) = PortablePinnedBytes::allocate(runtime, full_bytes) else {
            return (None, None, None);
        };
        dev_bufs.push(b);
        dev_recvs.push(rv);
        h_in.push(hi);
    }
    let Ok(h_out) = PortablePinnedBytes::allocate(runtime, full_bytes) else {
        return (None, None, None);
    };

    let mut guard = ProbeStreamsGuard {
        rt,
        device_ids: devs.clone(),
        orig_dev,
        has_orig_dev,
        streams: vec![std::ptr::null_mut(); tp],
        ev1: vec![std::ptr::null_mut(); tp],
        ev2: vec![std::ptr::null_mut(); tp],
    };

    for r in 0..tp {
        if unsafe { (rt.set_device)(devs[r]) } != CUDA_SUCCESS
            || unsafe {
                (rt.stream_create_with_flags)(&mut guard.streams[r], CUDA_STREAM_NON_BLOCKING)
            } != CUDA_SUCCESS
            || unsafe {
                (rt.event_create_with_flags)(&mut guard.ev1[r], CUDA_EVENT_DISABLE_TIMING)
            } != CUDA_SUCCESS
            || unsafe {
                (rt.event_create_with_flags)(&mut guard.ev2[r], CUDA_EVENT_DISABLE_TIMING)
            } != CUDA_SUCCESS
        {
            return (None, None, None);
        }
    }

    if has_ce_p2p && pair_p2p_ok {
        for r in 0..tp {
            let _ = unsafe { enable_peer_access_pair(rt, devs[r], devs[r ^ 1]) };
            if butterfly_p2p_ok && tp >= 4 {
                let _ = unsafe { enable_peer_access_pair(rt, devs[r], devs[r ^ 2]) };
            }
            if butterfly_p2p_ok && tp == 8 {
                let _ = unsafe { enable_peer_access_pair(rt, devs[r], devs[r ^ 4]) };
            }
        }
    }

    // Measure probe timing budget starting AFTER one-time CUDA malloc/stream/peer setup
    // (which takes ~35-50 ms on real multi-GPU hosts and must not starve the actual timing loop).
    let bench_t0 = Instant::now();
    let _ = t0;
    let elapsed_ms = || bench_t0.elapsed().as_secs_f64() * 1000.0;
    let sync_all = |streams: &[*mut c_void]| -> bool {
        for r in 0..tp {
            if unsafe { (rt.set_device)(devs[r]) } != CUDA_SUCCESS
                || unsafe { (rt.stream_synchronize)(streams[r]) } != CUDA_SUCCESS
            {
                return false;
            }
        }
        true
    };

    // Candidate A: DirectP2pButterfly (CE-DMA butterfly for tp ∈ {2, 4, 8})
    let mut direct_us: Option<f64> = None;
    if has_ce_p2p && butterfly_p2p_ok && elapsed_ms() < PREFILL_AR_PROBE_BUDGET_MS * 0.75 {
        let aot_ref = aot_opt.as_deref();
        let run_butterfly_once = || -> bool {
            unsafe {
                // Step 1: ^1 0.5x RS push + reduce
                for r in 0..tp {
                    let peer = r ^ 1;
                    let other_off = if (r & 1) == 0 { half_bytes } else { 0 };
                    if (rt.set_device)(devs[r]) != CUDA_SUCCESS {
                        return false;
                    }
                    let src =
                        (dev_bufs[r].as_const_void() as *const u8).add(other_off) as *const c_void;
                    if cuda_memcpy_peer_async_checked(
                        dev_recvs[peer].as_mut_void(),
                        devs[peer],
                        src,
                        devs[r],
                        half_bytes,
                        guard.streams[r],
                        true,
                    )
                    .is_err()
                        || (rt.event_record)(guard.ev1[r], guard.streams[r]) != CUDA_SUCCESS
                    {
                        return false;
                    }
                }
                for r in 0..tp {
                    let peer = r ^ 1;
                    let own_off = if (r & 1) == 0 { 0 } else { half_bytes };
                    if (rt.set_device)(devs[r]) != CUDA_SUCCESS
                        || (rt.stream_wait_event)(guard.streams[r], guard.ev1[peer], 0)
                            != CUDA_SUCCESS
                    {
                        return false;
                    }
                    let dst = (dev_bufs[r].as_mut_void() as *mut u8).add(own_off) as *mut c_void;
                    if call_pair_reduce_fp16(
                        aot_ref,
                        dst,
                        dev_recvs[r].as_const_void(),
                        half_elems,
                        guard.streams[r],
                        true,
                    )
                    .is_err()
                        || (rt.event_record)(guard.ev2[r], guard.streams[r]) != CUDA_SUCCESS
                    {
                        return false;
                    }
                }
                // Optional XOR swap stages (^2 for tp >= 4, ^4 for tp == 8)
                for &xor_mask in &[2usize, 4usize] {
                    if xor_mask >= tp {
                        break;
                    }
                    for r in 0..tp {
                        let peer = r ^ xor_mask;
                        let own_off = if (r & 1) == 0 { 0 } else { half_bytes };
                        if (rt.set_device)(devs[r]) != CUDA_SUCCESS
                            || (rt.stream_wait_event)(guard.streams[r], guard.ev2[peer], 0)
                                != CUDA_SUCCESS
                        {
                            return false;
                        }
                        let src =
                            (dev_bufs[r].as_const_void() as *const u8).add(own_off) as *const c_void;
                        if cuda_memcpy_peer_async_checked(
                            dev_recvs[peer].as_mut_void(),
                            devs[peer],
                            src,
                            devs[r],
                            half_bytes,
                            guard.streams[r],
                            true,
                        )
                        .is_err()
                            || (rt.event_record)(guard.ev1[r], guard.streams[r]) != CUDA_SUCCESS
                        {
                            return false;
                        }
                    }
                    for r in 0..tp {
                        let peer = r ^ xor_mask;
                        let own_off = if (r & 1) == 0 { 0 } else { half_bytes };
                        if (rt.set_device)(devs[r]) != CUDA_SUCCESS
                            || (rt.stream_wait_event)(guard.streams[r], guard.ev1[peer], 0)
                                != CUDA_SUCCESS
                        {
                            return false;
                        }
                        let dst =
                            (dev_bufs[r].as_mut_void() as *mut u8).add(own_off) as *mut c_void;
                        if call_pair_reduce_fp16(
                            aot_ref,
                            dst,
                            dev_recvs[r].as_const_void(),
                            half_elems,
                            guard.streams[r],
                            true,
                        )
                        .is_err()
                            || (rt.event_record)(guard.ev2[r], guard.streams[r]) != CUDA_SUCCESS
                        {
                            return false;
                        }
                    }
                }
                // Final AG: ^1 0.5x push
                for r in 0..tp {
                    let peer = r ^ 1;
                    let own_off = if (r & 1) == 0 { 0 } else { half_bytes };
                    if (rt.set_device)(devs[r]) != CUDA_SUCCESS
                        || (rt.stream_wait_event)(guard.streams[r], guard.ev2[peer], 0)
                            != CUDA_SUCCESS
                    {
                        return false;
                    }
                    let src =
                        (dev_bufs[r].as_const_void() as *const u8).add(own_off) as *const c_void;
                    let dst =
                        (dev_bufs[peer].as_mut_void() as *mut u8).add(own_off) as *mut c_void;
                    if cuda_memcpy_peer_async_checked(
                        dst,
                        devs[peer],
                        src,
                        devs[r],
                        half_bytes,
                        guard.streams[r],
                        true,
                    )
                    .is_err()
                    {
                        return false;
                    }
                }
            }
            sync_all(&guard.streams)
        };

        if run_butterfly_once() {
            for _ in 0..2 {
                if elapsed_ms() >= PREFILL_AR_PROBE_BUDGET_MS * 0.80 {
                    break;
                }
                let it0 = Instant::now();
                if run_butterfly_once() {
                    let us = it0.elapsed().as_secs_f64() * 1_000_000.0;
                    direct_us = Some(direct_us.map_or(us, |prev| prev.min(us)));
                } else {
                    break;
                }
            }
        }
    }

    // Candidate B: HierP2pHostPinned (tp ∈ {4, 8}: Step 1 pair CE 0.5x -> Step 2 HostPinned 0.5x -> Step 3 pair CE 0.5x)
    let mut hier_us: Option<f64> = None;
    if tp >= 4 && has_ce_p2p && pair_p2p_ok && elapsed_ms() < PREFILL_AR_PROBE_BUDGET_MS * 0.85 {
        let aot_ref = aot_opt.as_deref();
        let num_pairs = tp / 2;
        let run_hier_once = || -> bool {
            unsafe {
                // Step 1: ^1 0.5x RS
                for r in 0..tp {
                    let peer = r ^ 1;
                    let other_off = if (r & 1) == 0 { half_bytes } else { 0 };
                    if (rt.set_device)(devs[r]) != CUDA_SUCCESS {
                        return false;
                    }
                    let src =
                        (dev_bufs[r].as_const_void() as *const u8).add(other_off) as *const c_void;
                    if cuda_memcpy_peer_async_checked(
                        dev_recvs[peer].as_mut_void(),
                        devs[peer],
                        src,
                        devs[r],
                        half_bytes,
                        guard.streams[r],
                        true,
                    )
                    .is_err()
                        || (rt.event_record)(guard.ev1[r], guard.streams[r]) != CUDA_SUCCESS
                    {
                        return false;
                    }
                }
                for r in 0..tp {
                    let peer = r ^ 1;
                    let own_off = if (r & 1) == 0 { 0 } else { half_bytes };
                    if (rt.set_device)(devs[r]) != CUDA_SUCCESS
                        || (rt.stream_wait_event)(guard.streams[r], guard.ev1[peer], 0)
                            != CUDA_SUCCESS
                    {
                        return false;
                    }
                    let dst = (dev_bufs[r].as_mut_void() as *mut u8).add(own_off) as *mut c_void;
                    if call_pair_reduce_fp16(
                        aot_ref,
                        dst,
                        dev_recvs[r].as_const_void(),
                        half_elems,
                        guard.streams[r],
                        true,
                    )
                    .is_err()
                    {
                        return false;
                    }
                    // Step 2a: 0.5x D2H
                    if (rt.memcpy_async)(
                        h_in[r].as_mut_void(),
                        dst as *const c_void,
                        half_bytes,
                        CUDA_MEMCPY_DEVICE_TO_HOST,
                        guard.streams[r],
                    ) != CUDA_SUCCESS
                    {
                        return false;
                    }
                }
                if !sync_all(&guard.streams) {
                    return false;
                }
                // Step 2b: cross-pair SIMD reduce (even peers + odd peers)
                let mut even_ptrs = [std::ptr::null::<u16>(); MAX_P2P_PEERS];
                let mut odd_ptrs = [std::ptr::null::<u16>(); MAX_P2P_PEERS];
                for k in 0..num_pairs {
                    even_ptrs[k] = h_in[2 * k].as_const_u16();
                    odd_ptrs[k] = h_in[2 * k + 1].as_const_u16();
                }
                dispatch_reduce_f16_balanced(
                    &even_ptrs[..num_pairs],
                    h_out.as_mut_u16(),
                    0,
                    half_elems,
                );
                dispatch_reduce_f16_balanced(
                    &odd_ptrs[..num_pairs],
                    h_out.as_mut_u16().add(half_elems),
                    0,
                    half_elems,
                );
                // Step 2c: 0.5x H2D + Step 3: ^1 0.5x AG
                for r in 0..tp {
                    let own_off = if (r & 1) == 0 { 0 } else { half_bytes };
                    let h_src = (h_out.as_const_void() as *const u8).add(own_off) as *const c_void;
                    let d_own = (dev_bufs[r].as_mut_void() as *mut u8).add(own_off) as *mut c_void;
                    if (rt.set_device)(devs[r]) != CUDA_SUCCESS
                        || (rt.memcpy_async)(
                            d_own,
                            h_src,
                            half_bytes,
                            CUDA_MEMCPY_HOST_TO_DEVICE,
                            guard.streams[r],
                        ) != CUDA_SUCCESS
                    {
                        return false;
                    }
                    let peer = r ^ 1;
                    let dst_peer =
                        (dev_bufs[peer].as_mut_void() as *mut u8).add(own_off) as *mut c_void;
                    if cuda_memcpy_peer_async_checked(
                        dst_peer,
                        devs[peer],
                        d_own as *const c_void,
                        devs[r],
                        half_bytes,
                        guard.streams[r],
                        true,
                    )
                    .is_err()
                    {
                        return false;
                    }
                }
            }
            sync_all(&guard.streams)
        };

        if run_hier_once() {
            for _ in 0..2 {
                if elapsed_ms() >= PREFILL_AR_PROBE_BUDGET_MS * 0.90 {
                    break;
                }
                let it0 = Instant::now();
                if run_hier_once() {
                    let us = it0.elapsed().as_secs_f64() * 1_000_000.0;
                    hier_us = Some(hier_us.map_or(us, |prev| prev.min(us)));
                } else {
                    break;
                }
            }
        }
    }

    // Candidate C: HostPinnedAsyncCoarse (2 coarse chunks: 1.0x D2H -> tp-way SIMD FP32 -> 1.0x H2D)
    let mut hp_us: Option<f64> = None;
    if elapsed_ms() < PREFILL_AR_PROBE_BUDGET_MS * 0.95 {
        let run_hp_once = || -> bool {
            unsafe {
                let mut in_ptrs = [std::ptr::null::<u16>(); MAX_P2P_PEERS];
                for r in 0..tp {
                    in_ptrs[r] = h_in[r].as_const_u16();
                }
                for c in 0..2usize {
                    let off_elems = c * half_elems;
                    let off_bytes = off_elems * 2;
                    for r in 0..tp {
                        if (rt.set_device)(devs[r]) != CUDA_SUCCESS
                            || (rt.memcpy_async)(
                                (h_in[r].as_mut_void() as *mut u8).add(off_bytes) as *mut c_void,
                                (dev_bufs[r].as_const_void() as *const u8).add(off_bytes)
                                    as *const c_void,
                                half_bytes,
                                CUDA_MEMCPY_DEVICE_TO_HOST,
                                guard.streams[r],
                            ) != CUDA_SUCCESS
                        {
                            return false;
                        }
                    }
                    if !sync_all(&guard.streams) {
                        return false;
                    }
                    dispatch_reduce_f16_balanced(
                        &in_ptrs[..tp],
                        h_out.as_mut_u16(),
                        off_elems,
                        half_elems,
                    );
                    for r in 0..tp {
                        if (rt.set_device)(devs[r]) != CUDA_SUCCESS
                            || (rt.memcpy_async)(
                                (dev_bufs[r].as_mut_void() as *mut u8).add(off_bytes)
                                    as *mut c_void,
                                (h_out.as_const_void() as *const u8).add(off_bytes)
                                    as *const c_void,
                                half_bytes,
                                CUDA_MEMCPY_HOST_TO_DEVICE,
                                guard.streams[r],
                            ) != CUDA_SUCCESS
                        {
                            return false;
                        }
                    }
                }
            }
            sync_all(&guard.streams)
        };

        if run_hp_once() {
            for _ in 0..2 {
                if elapsed_ms() >= PREFILL_AR_PROBE_BUDGET_MS {
                    break;
                }
                let it0 = Instant::now();
                if run_hp_once() {
                    let us = it0.elapsed().as_secs_f64() * 1_000_000.0;
                    hp_us = Some(hp_us.map_or(us, |prev| prev.min(us)));
                } else {
                    break;
                }
            }
        }
    }

    (direct_us, hier_us, hp_us)
}

/// Startup 10 ms wall-clock micro-probe returning detailed timings and the empirically fastest
/// 100% lossless Prefill AllReduce route (`DirectP2pButterfly` vs `HierP2pHostPinned` vs
/// `HostPinnedAsyncCoarse`) for `world_size ∈ {2, 4, 8}`, with safe fallback when P2P is
/// unavailable or `world_size ∉ {2, 4, 8}`.
pub fn probe_best_prefill_ar_route_detailed(
    runtime: &Arc<CudaRuntime>,
    device_ids: &[i32],
    topology: Option<&P2pTopologyMatrix>,
    requested: PrefillArRoute,
) -> PrefillArProbeResult {
    let t0 = Instant::now();
    let tp = device_ids.len();
    // TP=1 zero-allocation fast path: no collective buffers or peer probes needed.
    if tp <= 1 {
        return PrefillArProbeResult {
            selected: PrefillArRoute::HostPinnedAsyncCoarse,
            direct_p2p_us: None,
            hier_p2p_us: None,
            host_pinned_async_us: None,
            elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
        };
    }
    if !matches!(tp, 2 | 4 | 8) {
        if !matches!(
            requested,
            PrefillArRoute::Auto | PrefillArRoute::HostPinnedAsyncCoarse
        ) {
            tracing::warn!(
                requested = requested.as_str(),
                world_size = tp,
                "PrefillArRoute P2P mode requires world_size in {{2, 4, 8}}; falling back to host_pinned_async"
            );
        }
        return PrefillArProbeResult {
            selected: PrefillArRoute::HostPinnedAsyncCoarse,
            direct_p2p_us: None,
            hier_p2p_us: None,
            host_pinned_async_us: None,
            elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
        };
    }

    let (pair_p2p_ok, butterfly_p2p_ok) =
        check_p2p_links_for_world_size(runtime, device_ids, topology);
    let ce_p2p_ready =
        runtime.is_mock() || (has_cuda_memcpy_peer_async() && has_c202_aot_symbols());

    match requested {
        PrefillArRoute::HostPinnedAsyncCoarse => {
            return PrefillArProbeResult {
                selected: PrefillArRoute::HostPinnedAsyncCoarse,
                direct_p2p_us: None,
                hier_p2p_us: None,
                host_pinned_async_us: None,
                elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
            };
        }
        PrefillArRoute::DirectP2pButterfly => {
            let selected = if ce_p2p_ready && butterfly_p2p_ok {
                PrefillArRoute::DirectP2pButterfly
            } else {
                tracing::warn!(
                    ce_p2p_ready,
                    butterfly_p2p_ok,
                    world_size = tp,
                    "DirectP2pButterfly requested but P2P/AOT unavailable; falling back to host_pinned_async"
                );
                PrefillArRoute::HostPinnedAsyncCoarse
            };
            return PrefillArProbeResult {
                selected,
                direct_p2p_us: None,
                hier_p2p_us: None,
                host_pinned_async_us: None,
                elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
            };
        }
        PrefillArRoute::HierP2pHostPinned => {
            let selected = if ce_p2p_ready && pair_p2p_ok {
                PrefillArRoute::HierP2pHostPinned
            } else {
                tracing::warn!(
                    ce_p2p_ready,
                    pair_p2p_ok,
                    world_size = tp,
                    "HierP2pHostPinned requested but intra-pair P2P/AOT unavailable; falling back to host_pinned_async"
                );
                PrefillArRoute::HostPinnedAsyncCoarse
            };
            return PrefillArProbeResult {
                selected,
                direct_p2p_us: None,
                hier_p2p_us: None,
                host_pinned_async_us: None,
                elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
            };
        }
        PrefillArRoute::Auto => {}
    }

    if !ce_p2p_ready || !pair_p2p_ok {
        return PrefillArProbeResult {
            selected: PrefillArRoute::HostPinnedAsyncCoarse,
            direct_p2p_us: None,
            hier_p2p_us: None,
            host_pinned_async_us: None,
            elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
        };
    }

    if runtime.is_mock() {
        let dual_rc = topology.is_some_and(|t| t.node_group_count() > 1);
        let selected = if butterfly_p2p_ok && !dual_rc {
            PrefillArRoute::DirectP2pButterfly
        } else if tp >= 4 {
            PrefillArRoute::HierP2pHostPinned
        } else {
            PrefillArRoute::DirectP2pButterfly
        };
        return PrefillArProbeResult {
            selected,
            direct_p2p_us: None,
            hier_p2p_us: None,
            host_pinned_async_us: None,
            elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
        };
    }

    let (direct_us, hier_us, hp_us) =
        run_real_prefill_ar_probe(runtime, device_ids, pair_p2p_ok, butterfly_p2p_ok, t0);
    let selected = if direct_us.is_none() && hier_us.is_none() && hp_us.is_none() {
        let dual_rc = topology.is_some_and(|t| t.node_group_count() > 1);
        if butterfly_p2p_ok && !dual_rc {
            PrefillArRoute::DirectP2pButterfly
        } else if pair_p2p_ok && tp >= 4 {
            PrefillArRoute::HierP2pHostPinned
        } else {
            PrefillArRoute::HostPinnedAsyncCoarse
        }
    } else {
        select_best_route_from_timings(direct_us, hier_us, hp_us)
    };
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    tracing::info!(
        world_size = tp,
        selected = selected.as_str(),
        direct_p2p_us = ?direct_us,
        hier_p2p_us = ?hier_us,
        host_pinned_async_us = ?hp_us,
        elapsed_ms,
        "startup empirical PrefillArRoute probe completed (Contract C-202)"
    );
    PrefillArProbeResult {
        selected,
        direct_p2p_us: direct_us,
        hier_p2p_us: hier_us,
        host_pinned_async_us: hp_us,
        elapsed_ms,
    }
}

/// Startup 10 ms empirical bandwidth auto-router selecting the fastest 100% lossless
/// [`PrefillArRoute`] for `device_ids` (safely falls back to [`PrefillArRoute::HostPinnedAsyncCoarse`]
/// when `world_size != 4` or P2P is unavailable).
pub fn probe_best_prefill_ar_route(
    runtime: &Arc<CudaRuntime>,
    device_ids: &[i32],
    topology: Option<&P2pTopologyMatrix>,
    requested: PrefillArRoute,
) -> PrefillArRoute {
    probe_best_prefill_ar_route_detailed(runtime, device_ids, topology, requested).selected
}

/// Policy-aware startup route resolver handling `TP=1` zero-alloc (`None`), explicit `"nccl"`
/// (`NcclFp16`), `"host_pinned_pipelined"`, and empirical 4-GPU C-202 P2P probing cleanly.
pub fn probe_best_prefill_ar_route_policy(
    runtime: &Arc<CudaRuntime>,
    device_ids: &[i32],
    topology: Option<&P2pTopologyMatrix>,
    requested: PrefillArRoutePolicy,
) -> PrefillArRoutePolicy {
    if device_ids.len() <= 1 {
        return PrefillArRoutePolicy::None;
    }
    match requested {
        PrefillArRoutePolicy::None => PrefillArRoutePolicy::None,
        PrefillArRoutePolicy::NcclFp16 => PrefillArRoutePolicy::NcclFp16,
        PrefillArRoutePolicy::HostPinnedPipelined => PrefillArRoutePolicy::HostPinnedPipelined,
        _ => {
            let Some(c202_req) = requested.to_c202_route() else {
                return requested;
            };
            match probe_best_prefill_ar_route(runtime, device_ids, topology, c202_req) {
                PrefillArRoute::DirectP2pButterfly => PrefillArRoutePolicy::DirectP2pButterfly,
                PrefillArRoute::HierP2pHostPinned => PrefillArRoutePolicy::HierP2pHostPinned,
                PrefillArRoute::HostPinnedAsyncCoarse | PrefillArRoute::Auto => {
                    PrefillArRoutePolicy::HostPinnedAsyncCoarse
                }
            }
        }
    }
}

// Standard CUDA runtime `cudaDeviceAttr` PCI identity constants (`driver_types.h`).
const CUDA_DEV_ATTR_PCI_BUS_ID: c_int = 33;
const CUDA_DEV_ATTR_PCI_DEVICE_ID: c_int = 34;
const CUDA_DEV_ATTR_PCI_DOMAIN_ID: c_int = 50;

const SILICON_PROBE_WORDS: usize = 32;
const SILICON_PROBE_BYTES: usize = SILICON_PROBE_WORDS * std::mem::size_of::<u64>();
const SILICON_PROBE_POISON_WORD: u64 = 0x5AA5_A55A_DEAD_BEEFu64;

static STANDALONE_CUDART: OnceLock<Option<CudartApi>> = OnceLock::new();

fn standalone_cudart() -> Option<&'static CudartApi> {
    STANDALONE_CUDART
        .get_or_init(|| {
            ensure_cuda_module_loading_eager();
            CudartApi::try_load()
        })
        .as_ref()
}

#[inline]
fn build_silicon_probe_pattern(src_dev: i32, dst_dev: i32) -> [u64; SILICON_PROBE_WORDS] {
    let mut words = [0u64; SILICON_PROBE_WORDS];
    let seed = 0xA55A_5AA5_0000_0000u64
        ^ (((src_dev as u64) & 0xFF) << 24)
        ^ (((dst_dev as u64) & 0xFF) << 16);
    for (i, slot) in words.iter_mut().enumerate() {
        *slot = seed ^ ((i as u64).wrapping_mul(0x0101_0101_0101_0101u64)) ^ 0x0000_0000_0000_C33Cu64;
    }
    words
}

struct SiliconProbeGuard<'a> {
    rt: &'a CudartApi,
    src_dev: c_int,
    dst_dev: c_int,
    orig_dev: c_int,
    has_orig_dev: bool,
    src_ptr: *mut c_void,
    dst_ptr: *mut c_void,
    disable_peer_on_drop: bool,
}

impl<'a> Drop for SiliconProbeGuard<'a> {
    fn drop(&mut self) {
        if !self.src_ptr.is_null() {
            if unsafe { (self.rt.set_device)(self.src_dev) } == CUDA_SUCCESS {
                let _ = unsafe { (self.rt.free)(self.src_ptr) };
            }
            self.src_ptr = std::ptr::null_mut();
        }
        if !self.dst_ptr.is_null() {
            if unsafe { (self.rt.set_device)(self.dst_dev) } == CUDA_SUCCESS {
                let _ = unsafe { (self.rt.free)(self.dst_ptr) };
            }
            self.dst_ptr = std::ptr::null_mut();
        }
        if self.disable_peer_on_drop {
            if let Some(disable) = self.rt.device_disable_peer_access {
                if unsafe { (self.rt.set_device)(self.src_dev) } == CUDA_SUCCESS {
                    let _ = unsafe { disable(self.dst_dev) };
                }
            }
        }
        if self.has_orig_dev {
            let _ = unsafe { (self.rt.set_device)(self.orig_dev) };
        }
        // #2018: ALWAYS scrub any sticky CUDA runtime error before returning from probe.
        let _ = self.rt.clear_last_error();
    }
}

fn probe_p2p_silicon_rw_with_cudart(
    rt: &CudartApi,
    src_dev: c_int,
    dst_dev: c_int,
) -> Result<bool> {
    if src_dev < 0 || dst_dev < 0 {
        return Err(Sm75Error::InvalidConfig(format!(
            "probe_p2p_silicon_rw invalid negative device id: src={src_dev}, dst={dst_dev}"
        )));
    }
    if src_dev == dst_dev {
        let _ = rt.clear_last_error();
        return Ok(true);
    }

    let mut orig_dev: c_int = 0;
    let has_orig_dev = unsafe { (rt.get_device)(&mut orig_dev) } == CUDA_SUCCESS;
    let _ = rt.clear_last_error();

    let mut guard = SiliconProbeGuard {
        rt,
        src_dev,
        dst_dev,
        orig_dev,
        has_orig_dev,
        src_ptr: std::ptr::null_mut(),
        dst_ptr: std::ptr::null_mut(),
        disable_peer_on_drop: false,
    };

    let mut dev_count: c_int = 0;
    if unsafe { (rt.get_device_count)(&mut dev_count) } != CUDA_SUCCESS || dev_count <= 0 {
        return Ok(false);
    }
    if src_dev >= dev_count || dst_dev >= dev_count {
        return Err(Sm75Error::InvalidConfig(format!(
            "probe_p2p_silicon_rw device out of range: src={src_dev}, dst={dst_dev}, count={dev_count}"
        )));
    }

    let mut can_access: c_int = 0;
    if unsafe { (rt.device_can_access_peer)(&mut can_access, src_dev, dst_dev) } != CUDA_SUCCESS
        || can_access == 0
    {
        return Ok(false);
    }

    if unsafe { (rt.set_device)(src_dev) } != CUDA_SUCCESS {
        return Ok(false);
    }
    let enable_rc = unsafe { (rt.device_enable_peer_access)(dst_dev, 0) };
    if enable_rc == CUDA_SUCCESS {
        guard.disable_peer_on_drop = true;
    } else if enable_rc == CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED {
        let _ = rt.clear_last_error();
    } else {
        tracing::warn!(
            src_dev,
            dst_dev,
            cuda_err = enable_rc,
            "P2P silicon probe: cudaDeviceEnablePeerAccess failed (#2018)"
        );
        return Ok(false);
    }

    if unsafe { (rt.malloc)(&mut guard.src_ptr, SILICON_PROBE_BYTES) } != CUDA_SUCCESS
        || guard.src_ptr.is_null()
    {
        return Ok(false);
    }
    if unsafe { (rt.set_device)(dst_dev) } != CUDA_SUCCESS {
        return Ok(false);
    }
    if unsafe { (rt.malloc)(&mut guard.dst_ptr, SILICON_PROBE_BYTES) } != CUDA_SUCCESS
        || guard.dst_ptr.is_null()
    {
        return Ok(false);
    }

    let tx_words = build_silicon_probe_pattern(src_dev, dst_dev);
    let poison_words = [SILICON_PROBE_POISON_WORD; SILICON_PROBE_WORDS];
    let mut rx_words = [0u64; SILICON_PROBE_WORDS];

    // Seed destination with poison pattern so silent PCIe drops are immediately detected.
    // Small pageable H2D (<= 64 KiB) returns to host asynchronously before DMA completes on
    // `dst_dev`; synchronize `dst_dev` before switching to `src_dev` for the cross-GPU write.
    if unsafe {
        (rt.memcpy)(
            guard.dst_ptr,
            poison_words.as_ptr() as *const c_void,
            SILICON_PROBE_BYTES,
            CUDA_MEMCPY_HOST_TO_DEVICE,
        )
    } != CUDA_SUCCESS
        || unsafe { (rt.device_synchronize)() } != CUDA_SUCCESS
    {
        return Ok(false);
    }

    // Phase 1: Real UVA peer write (`cudaMemcpyDefault` across distinct GPU virtual addresses).
    if unsafe { (rt.set_device)(src_dev) } != CUDA_SUCCESS {
        return Ok(false);
    }
    if unsafe {
        (rt.memcpy)(
            guard.src_ptr,
            tx_words.as_ptr() as *const c_void,
            SILICON_PROBE_BYTES,
            CUDA_MEMCPY_HOST_TO_DEVICE,
        )
    } != CUDA_SUCCESS
    {
        return Ok(false);
    }
    let uva_rc = unsafe {
        (rt.memcpy)(
            guard.dst_ptr,
            guard.src_ptr as *const c_void,
            SILICON_PROBE_BYTES,
            CUDA_MEMCPY_DEFAULT,
        )
    };
    if uva_rc != CUDA_SUCCESS {
        tracing::warn!(
            src_dev,
            dst_dev,
            cuda_err = uva_rc,
            "P2P silicon probe: UVA peer write failed (#2018)"
        );
        return Ok(false);
    }
    if unsafe { (rt.device_synchronize)() } != CUDA_SUCCESS {
        return Ok(false);
    }

    if unsafe { (rt.set_device)(dst_dev) } != CUDA_SUCCESS {
        return Ok(false);
    }
    if unsafe { (rt.device_synchronize)() } != CUDA_SUCCESS {
        return Ok(false);
    }
    if unsafe {
        (rt.memcpy)(
            rx_words.as_mut_ptr() as *mut c_void,
            guard.dst_ptr as *const c_void,
            SILICON_PROBE_BYTES,
            CUDA_MEMCPY_DEVICE_TO_HOST,
        )
    } != CUDA_SUCCESS
    {
        return Ok(false);
    }
    if rx_words != tx_words {
        let expected_hex = format!("{:#018x}", tx_words[0]);
        let actual_hex = format!("{:#018x}", rx_words[0]);
        tracing::warn!(
            src_dev,
            dst_dev,
            expected_word0 = %expected_hex,
            actual_word0 = %actual_hex,
            "P2P silicon probe: UVA readback data mismatch (ACS/IOMMU silent drop) (#2018)"
        );
        return Ok(false);
    }

    // Phase 2: Explicit `cudaMemcpyPeer` with bitwise-inverted payload (catches stuck bits).
    if let Some(memcpy_peer) = rt.memcpy_peer {
        let mut tx_inv = [0u64; SILICON_PROBE_WORDS];
        for (dst_w, &src_w) in tx_inv.iter_mut().zip(tx_words.iter()) {
            *dst_w = !src_w;
        }
        if unsafe { (rt.set_device)(src_dev) } != CUDA_SUCCESS {
            return Ok(false);
        }
        if unsafe {
            (rt.memcpy)(
                guard.src_ptr,
                tx_inv.as_ptr() as *const c_void,
                SILICON_PROBE_BYTES,
                CUDA_MEMCPY_HOST_TO_DEVICE,
            )
        } != CUDA_SUCCESS
        {
            return Ok(false);
        }
        let peer_rc = unsafe {
            memcpy_peer(
                guard.dst_ptr,
                dst_dev,
                guard.src_ptr as *const c_void,
                src_dev,
                SILICON_PROBE_BYTES,
            )
        };
        if peer_rc != CUDA_SUCCESS {
            tracing::warn!(
                src_dev,
                dst_dev,
                cuda_err = peer_rc,
                "P2P silicon probe: cudaMemcpyPeer failed (#2018)"
            );
            return Ok(false);
        }
        if unsafe { (rt.device_synchronize)() } != CUDA_SUCCESS {
            return Ok(false);
        }
        if unsafe { (rt.set_device)(dst_dev) } != CUDA_SUCCESS {
            return Ok(false);
        }
        if unsafe { (rt.device_synchronize)() } != CUDA_SUCCESS {
            return Ok(false);
        }
        rx_words.fill(0u64);
        if unsafe {
            (rt.memcpy)(
                rx_words.as_mut_ptr() as *mut c_void,
                guard.dst_ptr as *const c_void,
                SILICON_PROBE_BYTES,
                CUDA_MEMCPY_DEVICE_TO_HOST,
            )
        } != CUDA_SUCCESS
        {
            return Ok(false);
        }
        if rx_words != tx_inv {
            let expected_hex = format!("{:#018x}", tx_inv[0]);
            let actual_hex = format!("{:#018x}", rx_words[0]);
            tracing::warn!(
                src_dev,
                dst_dev,
                expected_word0 = %expected_hex,
                actual_word0 = %actual_hex,
                "P2P silicon probe: cudaMemcpyPeer readback data mismatch (#2018)"
            );
            return Ok(false);
        }
    }

    Ok(true)
}

/// Silicon-level UVA/Peer write + readback verification for GPU pair `(src_rank, dst_rank)` (#2018).
///
/// Allocates small 256-byte buffers on `src_rank` and `dst_rank`, verifies real UVA (`cudaMemcpyDefault`)
/// and `cudaMemcpyPeer` transfers with complementary bit-patterns against exact host readback,
/// restores the caller's device context, and ALWAYS clears `cudaGetLastError()` before returning.
pub fn probe_p2p_silicon_rw(src_rank: usize, dst_rank: usize) -> Result<bool> {
    let src_dev = c_int::try_from(src_rank).map_err(|_| {
        Sm75Error::InvalidConfig(format!("probe_p2p_silicon_rw src_rank={src_rank} overflows i32"))
    })?;
    let dst_dev = c_int::try_from(dst_rank).map_err(|_| {
        Sm75Error::InvalidConfig(format!("probe_p2p_silicon_rw dst_rank={dst_rank} overflows i32"))
    })?;
    if src_dev == dst_dev {
        if let Some(rt) = standalone_cudart() {
            let _ = rt.clear_last_error();
        }
        return Ok(true);
    }
    match standalone_cudart() {
        Some(rt) => probe_p2p_silicon_rw_with_cudart(rt, src_dev, dst_dev),
        None => Ok(false),
    }
}

pub(crate) fn probe_p2p_silicon_rw_with_runtime(
    runtime: &CudaRuntime,
    src_dev: i32,
    dst_dev: i32,
) -> Result<bool> {
    let _ = runtime.device_info(src_dev)?;
    let _ = runtime.device_info(dst_dev)?;
    if src_dev == dst_dev {
        let _ = runtime.clear_last_error();
        return Ok(true);
    }
    if runtime.is_mock() {
        return Ok(true);
    }
    match runtime.cudart.as_ref() {
        Some(rt) => probe_p2p_silicon_rw_with_cudart(rt, src_dev, dst_dev),
        None => Ok(false),
    }
}

/// Connectivity health report for full or partially degraded multi-GPU P2P topologies
/// (e.g. intra-PIX P2P enabled while cross-NODE links fall back to NCCL).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct P2pConnectivityReport {
    pub world_size: usize,
    pub pix_group_size: u32,
    pub node_group_size: u32,
    pub node_group_count: usize,
    /// True when every rank pair within each `pix_group` has bidirectional P2P access.
    pub intra_pix_ok: bool,
    /// True when every rank pair across distinct `node_group`s has bidirectional P2P access
    /// (always `true` when `node_group_count <= 1`).
    pub cross_node_ok: bool,
    /// True when every `(src, dst)` pair in `0..world_size` has P2P access.
    pub all_pairs_ok: bool,
    /// True when cross-NODE communication must fall back to NCCL because global P2P is partial.
    pub needs_nccl_cross_node_fallback: bool,
}

/// Fixed-capacity (up to `MAX_P2P_PEERS = 8`) Direct UVA P2P peer handle table for one rank.
/// Tracks per-peer staging/flag device pointers alongside hierarchical `PIX + NODE` reachability.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UvaPeerHandleTable {
    world_size: usize,
    rank: usize,
    pix_group_size: u32,
    node_group_size: u32,
    node_group_id: usize,
    node_group_count: usize,
    staging_addrs: [u64; MAX_P2P_PEERS],
    flag_addrs: [u64; MAX_P2P_PEERS],
    peer_reachable: [bool; MAX_P2P_PEERS],
}

impl UvaPeerHandleTable {
    /// Create a validated UVA peer handle table for `rank` derived from `topology`.
    pub fn new(topology: &P2pTopologyMatrix, rank: usize) -> Result<Self> {
        let ws = topology.world_size();
        if ws == 0 || ws > MAX_P2P_PEERS {
            return Err(Sm75Error::InvalidConfig(format!(
                "UvaPeerHandleTable world_size={ws} must be in 1..={MAX_P2P_PEERS}"
            )));
        }
        if rank >= ws {
            return Err(Sm75Error::InvalidConfig(format!(
                "UvaPeerHandleTable rank={rank} out of bounds for world_size={ws}"
            )));
        }
        let mut peer_reachable = [false; MAX_P2P_PEERS];
        for (p, slot) in peer_reachable.iter_mut().enumerate().take(ws) {
            *slot = p == rank
                || (topology.can_access_peer(rank, p) && topology.can_access_peer(p, rank));
        }
        Ok(Self {
            world_size: ws,
            rank,
            pix_group_size: topology.pix_group_size(),
            node_group_size: topology.node_group_size(),
            node_group_id: topology.node_group_id(rank),
            node_group_count: topology.node_group_count(),
            staging_addrs: [0u64; MAX_P2P_PEERS],
            flag_addrs: [0u64; MAX_P2P_PEERS],
            peer_reachable,
        })
    }

    /// Populate all `world_size` peer UVA `(staging_addr, flag_addr)` handles at once.
    /// Accepts `0` for unreachable peers in partially degraded topologies (e.g. intra-PIX-only).
    pub fn set_peer_handles(&mut self, staging_addrs: &[u64], flag_addrs: &[u64]) -> Result<()> {
        if staging_addrs.len() != self.world_size || flag_addrs.len() != self.world_size {
            return Err(Sm75Error::InvalidConfig(format!(
                "UvaPeerHandleTable::set_peer_handles length mismatch: expected {}, got ({}, {})",
                self.world_size,
                staging_addrs.len(),
                flag_addrs.len()
            )));
        }
        for i in 0..self.world_size {
            self.staging_addrs[i] = staging_addrs[i];
            self.flag_addrs[i] = flag_addrs[i];
        }
        Ok(())
    }

    /// Register a single peer's UVA `(staging_addr, flag_addr)` pair.
    pub fn set_rank_handle(
        &mut self,
        peer_rank: usize,
        staging_addr: u64,
        flag_addr: u64,
    ) -> Result<()> {
        if peer_rank >= self.world_size || peer_rank >= MAX_P2P_PEERS {
            return Err(Sm75Error::InvalidConfig(format!(
                "UvaPeerHandleTable peer_rank={peer_rank} out of bounds for world_size={}",
                self.world_size
            )));
        }
        self.staging_addrs[peer_rank] = staging_addr;
        self.flag_addrs[peer_rank] = flag_addr;
        Ok(())
    }

    #[inline]
    pub fn world_size(&self) -> usize {
        self.world_size
    }

    #[inline]
    pub fn rank(&self) -> usize {
        self.rank
    }

    #[inline]
    pub fn pix_group_size(&self) -> u32 {
        self.pix_group_size
    }

    #[inline]
    pub fn pix_group_id(&self) -> usize {
        self.rank / (self.pix_group_size.max(1) as usize)
    }

    #[inline]
    pub fn pix_local_rank(&self) -> usize {
        self.rank % (self.pix_group_size.max(1) as usize)
    }

    #[inline]
    pub fn node_group_size(&self) -> u32 {
        self.node_group_size
    }

    #[inline]
    pub fn node_group_id(&self) -> usize {
        self.node_group_id
    }

    #[inline]
    pub fn node_group_count(&self) -> usize {
        self.node_group_count
    }

    #[inline]
    pub fn staging_ptrs(&self) -> &[u64] {
        &self.staging_addrs[..self.world_size]
    }

    #[inline]
    pub fn flag_ptrs(&self) -> &[u64] {
        &self.flag_addrs[..self.world_size]
    }

    #[inline]
    pub fn is_peer_reachable(&self, peer_rank: usize) -> bool {
        peer_rank < self.world_size
            && self.peer_reachable.get(peer_rank).copied().unwrap_or(false)
    }

    #[inline]
    pub fn peer_staging_addr(&self, peer_rank: usize) -> Option<u64> {
        (peer_rank < self.world_size)
            .then(|| self.staging_addrs.get(peer_rank).copied())
            .flatten()
    }

    #[inline]
    pub fn peer_flag_addr(&self, peer_rank: usize) -> Option<u64> {
        (peer_rank < self.world_size)
            .then(|| self.flag_addrs.get(peer_rank).copied())
            .flatten()
    }

    /// True when every peer in this rank's `PIX` domain is reachable with valid non-zero UVA handles.
    pub fn intra_pix_ok(&self) -> bool {
        let g = self.pix_group_size.max(1) as usize;
        let start = (self.rank / g) * g;
        let end = (start + g).min(self.world_size);
        (start..end).all(|p| {
            self.peer_reachable[p] && self.staging_addrs[p] != 0 && self.flag_addrs[p] != 0
        })
    }

    /// True when all `world_size` peers are reachable with valid non-zero UVA handles.
    pub fn all_pairs_ok(&self) -> bool {
        (0..self.world_size).all(|p| {
            self.peer_reachable[p] && self.staging_addrs[p] != 0 && self.flag_addrs[p] != 0
        })
    }

    /// True when global Direct UVA P2P AllReduce can run without cross-NODE NCCL fallback.
    #[inline]
    pub fn can_run_direct_p2p_allreduce(&self) -> bool {
        self.all_pairs_ok()
    }

    /// True when Direct UVA DCP collectives (`dcp_size ∈ {1,2,4,8}`) are fully connected with
    /// valid non-zero UVA handles across this rank's DCP group.
    pub fn can_run_intra_pix_dcp(&self, dcp_size: usize) -> bool {
        if dcp_size == 0 || self.world_size % dcp_size != 0 {
            return false;
        }
        let g = self.pix_group_size.max(1) as usize;
        if dcp_size > g {
            return false;
        }
        let start = (self.rank / dcp_size) * dcp_size;
        let end = start + dcp_size;
        let my_pix = self.pix_group_id();
        (start..end).all(|p| {
            (p / g) == my_pix
                && self.peer_reachable[p]
                && self.staging_addrs[p] != 0
                && self.flag_addrs[p] != 0
        })
    }
}

#[derive(Debug, Clone)]
pub struct P2pTopologyMatrix {
    device_ids: Vec<i32>,
    can_access: Vec<Vec<bool>>,
    peer_enabled: Vec<Vec<bool>>,
    silicon_verified: Vec<Vec<bool>>,
    numa_nodes: Vec<i32>,
    pix_group_size: u32,
    node_group_size_cached: u32,
    downgraded: bool,
}

impl P2pTopologyMatrix {
    /// Probe the N×N GPU peer-access matrix on `runtime` for `device_ids` (`1..=MAX_P2P_PEERS`),
    /// verifying every reported peer link on `RealCuda` with a silicon UVA/Peer R/W probe (#2018)
    /// and deriving `node_group_size` from real Linux sysfs `numa_node` connected components when
    /// available (single-socket 8-GPU -> `8`, dual-socket 4+4 -> `4`, dual-socket 2+2 -> `2`).
    pub fn probe(runtime: &CudaRuntime, device_ids: &[i32]) -> Result<Self> {
        let n = device_ids.len();
        if n == 0 || n > MAX_P2P_PEERS {
            return Err(Sm75Error::InvalidConfig(format!(
                "P2pTopologyMatrix::probe requires 1..={MAX_P2P_PEERS} devices, got {n}"
            )));
        }
        let mut can_access = vec![vec![false; n]; n];
        let mut silicon_verified = vec![vec![false; n]; n];
        for (i, &src) in device_ids.iter().enumerate() {
            for (j, &dst) in device_ids.iter().enumerate() {
                if i == j {
                    can_access[i][j] = true;
                    silicon_verified[i][j] = true;
                } else {
                    let reported = runtime.can_access_peer(src, dst)?;
                    if reported {
                        let ok = probe_p2p_silicon_rw_with_runtime(runtime, src, dst)?;
                        if !ok {
                            tracing::warn!(
                                src_rank = i,
                                dst_rank = j,
                                src_device = src,
                                dst_device = dst,
                                "P2P silicon UVA R/W probe failed despite cudaDeviceCanAccessPeer=1; marking pair unreachable (#2018)"
                            );
                        }
                        can_access[i][j] = ok;
                        silicon_verified[i][j] = ok;
                    }
                }
            }
        }
        let pix_group_size =
            infer_pix_group_size_with_topology(Some(runtime), device_ids, &can_access);
        let numa_nodes = query_device_numa_nodes_raw(runtime, device_ids);
        let node_group_size_cached =
            infer_node_group_size_from_numa(n, &numa_nodes, pix_group_size);
        Ok(Self {
            device_ids: device_ids.to_vec(),
            can_access,
            peer_enabled: vec![vec![false; n]; n],
            silicon_verified,
            numa_nodes,
            pix_group_size,
            node_group_size_cached,
            downgraded: false,
        })
    }

    /// Override `pix_group_size` (e.g. `SM75_PIX_GROUP_SIZE`) while preserving
    /// `silicon_verified`, `can_access`, `numa_nodes`, and `peer_enabled` state.
    pub fn with_pix_group_size(mut self, pix: usize) -> Self {
        let n = self.device_ids.len();
        if pix >= 1 && pix <= n && n % pix == 0 {
            self.pix_group_size = pix as u32;
            self.node_group_size_cached =
                infer_node_group_size_from_numa(n, &self.numa_nodes, self.pix_group_size);
        } else {
            tracing::warn!(
                requested_pix = pix,
                world_size = n,
                current_pix = self.pix_group_size,
                "ignoring invalid with_pix_group_size override that does not divide world_size"
            );
        }
        self
    }

    /// Override per-rank NUMA node IDs (e.g. from sysfs or tests) and recompute
    /// `node_group_size` from the NUMA connected components.
    pub fn with_numa_nodes(mut self, numa_nodes: Vec<i32>) -> Self {
        let n = self.device_ids.len();
        if numa_nodes.len() == n {
            self.numa_nodes = numa_nodes;
            self.node_group_size_cached =
                infer_node_group_size_from_numa(n, &self.numa_nodes, self.pix_group_size);
        }
        self
    }

    /// Construct from an explicit adjacency matrix and `pix_group_size` (for tests or config overrides).
    pub fn from_adjacency(
        device_ids: Vec<i32>,
        can_access: Vec<Vec<bool>>,
        pix_group_size: u32,
    ) -> Result<Self> {
        let n = device_ids.len();
        Self::from_adjacency_with_numa(device_ids, can_access, pix_group_size, vec![-1; n])
    }

    /// Construct from an explicit adjacency matrix, `pix_group_size`, and per-rank `numa_nodes`
    /// (`-1` means unknown/fallback).
    pub fn from_adjacency_with_numa(
        device_ids: Vec<i32>,
        can_access: Vec<Vec<bool>>,
        pix_group_size: u32,
        numa_nodes: Vec<i32>,
    ) -> Result<Self> {
        let n = device_ids.len();
        if n == 0 || n > MAX_P2P_PEERS {
            return Err(Sm75Error::InvalidConfig(format!(
                "P2pTopologyMatrix requires 1..={MAX_P2P_PEERS} devices, got {n}"
            )));
        }
        if can_access.len() != n || can_access.iter().any(|row| row.len() != n) {
            return Err(Sm75Error::InvalidConfig(format!(
                "P2pTopologyMatrix adjacency dimensions must be {n}x{n}"
            )));
        }
        if pix_group_size == 0 || (n as u32) % pix_group_size != 0 {
            return Err(Sm75Error::InvalidConfig(format!(
                "pix_group_size={pix_group_size} must divide world_size={n}"
            )));
        }
        let eff_numa = if numa_nodes.len() == n {
            numa_nodes
        } else {
            vec![-1; n]
        };
        let node_group_size_cached =
            infer_node_group_size_from_numa(n, &eff_numa, pix_group_size);
        let mut silicon_verified = vec![vec![false; n]; n];
        for (i, row) in silicon_verified.iter_mut().enumerate() {
            row[i] = true;
        }
        Ok(Self {
            device_ids,
            can_access,
            peer_enabled: vec![vec![false; n]; n],
            silicon_verified,
            numa_nodes: eff_numa,
            pix_group_size,
            node_group_size_cached,
            downgraded: false,
        })
    }

    /// Synthetic Switchtec 4052 Tesla T10 topology: full UVA P2P connectivity with `pix_group_size = 2`
    /// on 4×/8× T10 (pairs `(0,1)`, `(2,3)`, `(4,5)`, `(6,7)`).
    pub fn switchtec_t10_mock(num_gpus: usize) -> Self {
        let n = num_gpus.clamp(1, MAX_P2P_PEERS);
        let device_ids: Vec<i32> = (0..n as i32).collect();
        let can_access = vec![vec![true; n]; n];
        let pix_group_size = if n >= 4 && n % 2 == 0 { 2 } else { n as u32 };
        let numa_nodes = vec![-1; n];
        let node_group_size_cached =
            infer_node_group_size_from_numa(n, &numa_nodes, pix_group_size);
        Self {
            device_ids,
            can_access,
            peer_enabled: vec![vec![false; n]; n],
            silicon_verified: vec![vec![true; n]; n],
            numa_nodes,
            pix_group_size,
            node_group_size_cached,
            downgraded: false,
        }
    }

    /// Synthetic 8-GPU dual-root-complex (`4+4`) topology with `pix_group_size = 4` and
    /// `node_group_count = 2` (`[0..4]` on NUMA 0 and `[4..8]` on NUMA 1). When
    /// `cross_node_p2p == false`, models an intra-PIX-only degraded host where cross-NODE
    /// collectives must fall back to NCCL.
    pub fn dual_rc_8gpu_mock(cross_node_p2p: bool) -> Self {
        let n = MAX_P2P_PEERS;
        let device_ids: Vec<i32> = (0..n as i32).collect();
        let mut can_access = vec![vec![false; n]; n];
        for i in 0..n {
            for j in 0..n {
                can_access[i][j] = cross_node_p2p || (i / 4 == j / 4);
            }
        }
        let silicon_verified = can_access.clone();
        let numa_nodes = vec![0, 0, 0, 0, 1, 1, 1, 1];
        Self {
            device_ids,
            can_access,
            peer_enabled: vec![vec![false; n]; n],
            silicon_verified,
            numa_nodes,
            pix_group_size: 4,
            node_group_size_cached: 4,
            downgraded: false,
        }
    }

    /// Enable peer access (`cudaDeviceEnablePeerAccess`) for all supported `(src, dst)` pairs,
    /// verifying unprobed links with the silicon UVA/Peer R/W probe (#2018) on `RealCuda`.
    /// Single-pair enable failures are non-fatal: the failing link is marked unreachable
    /// (`can_access[i][j] = false`) and startup continues cleanly with degraded/NCCL fallback.
    pub fn enable_all_peers(&mut self, runtime: &CudaRuntime) -> Result<usize> {
        let n = self.device_ids.len();
        let mut enabled_links = 0usize;
        let mut downgraded = false;
        for i in 0..n {
            for j in 0..n {
                if i != j && self.can_access[i][j] {
                    let src_dev = self.device_ids[i];
                    let dst_dev = self.device_ids[j];
                    if let Err(err) = runtime.enable_peer_access(src_dev, dst_dev) {
                        tracing::warn!(
                            src_rank = i,
                            dst_rank = j,
                            src_device = src_dev,
                            dst_device = dst_dev,
                            error = %err,
                            "cudaDeviceEnablePeerAccess failed for peer pair; marking pair unreachable and continuing"
                        );
                        self.can_access[i][j] = false;
                        self.peer_enabled[i][j] = false;
                        self.silicon_verified[i][j] = false;
                        downgraded = true;
                        continue;
                    }
                    let silicon_ok = if runtime.is_mock() || self.silicon_verified[i][j] {
                        true
                    } else {
                        match probe_p2p_silicon_rw_with_runtime(runtime, src_dev, dst_dev) {
                            Ok(ok) => ok,
                            Err(err) => {
                                tracing::warn!(
                                    src_rank = i,
                                    dst_rank = j,
                                    src_device = src_dev,
                                    dst_device = dst_dev,
                                    error = %err,
                                    "P2P silicon UVA R/W probe errored after enable_peer_access; marking pair unreachable (#2018)"
                                );
                                false
                            }
                        }
                    };
                    if silicon_ok {
                        self.silicon_verified[i][j] = true;
                        self.peer_enabled[i][j] = true;
                        enabled_links += 1;
                    } else {
                        tracing::warn!(
                            src_rank = i,
                            dst_rank = j,
                            src_device = src_dev,
                            dst_device = dst_dev,
                            "P2P silicon UVA R/W probe failed after enable_peer_access; disabling peer link (#2018)"
                        );
                        runtime.disable_peer_access(src_dev, dst_dev);
                        self.can_access[i][j] = false;
                        self.peer_enabled[i][j] = false;
                        self.silicon_verified[i][j] = false;
                        downgraded = true;
                    }
                }
            }
        }
        if downgraded {
            self.downgraded = true;
            self.pix_group_size =
                infer_pix_group_size_with_topology(Some(runtime), &self.device_ids, &self.can_access);
        }
        Ok(enabled_links)
    }

    /// Enable peer access strictly within each `PIX` domain (useful when cross-NODE P2P is
    /// unavailable or intentionally bypassed in favor of NCCL fallback while keeping intra-PIX DCP4),
    /// verifying unprobed links with the silicon UVA/Peer R/W probe (#2018) on `RealCuda`.
    pub fn enable_intra_pix_peers(&mut self, runtime: &CudaRuntime) -> Result<usize> {
        let n = self.device_ids.len();
        let mut enabled_links = 0usize;
        let mut downgraded = false;
        for i in 0..n {
            for j in 0..n {
                if i != j && self.pix_group_id(i) == self.pix_group_id(j) && self.can_access[i][j]
                {
                    let src_dev = self.device_ids[i];
                    let dst_dev = self.device_ids[j];
                    if let Err(err) = runtime.enable_peer_access(src_dev, dst_dev) {
                        tracing::warn!(
                            src_rank = i,
                            dst_rank = j,
                            src_device = src_dev,
                            dst_device = dst_dev,
                            error = %err,
                            "cudaDeviceEnablePeerAccess failed for intra-PIX pair; marking pair unreachable and continuing"
                        );
                        self.can_access[i][j] = false;
                        self.peer_enabled[i][j] = false;
                        self.silicon_verified[i][j] = false;
                        downgraded = true;
                        continue;
                    }
                    let silicon_ok = if runtime.is_mock() || self.silicon_verified[i][j] {
                        true
                    } else {
                        match probe_p2p_silicon_rw_with_runtime(runtime, src_dev, dst_dev) {
                            Ok(ok) => ok,
                            Err(err) => {
                                tracing::warn!(
                                    src_rank = i,
                                    dst_rank = j,
                                    src_device = src_dev,
                                    dst_device = dst_dev,
                                    error = %err,
                                    "P2P silicon UVA R/W probe errored for intra-PIX link; marking pair unreachable (#2018)"
                                );
                                false
                            }
                        }
                    };
                    if silicon_ok {
                        self.silicon_verified[i][j] = true;
                        self.peer_enabled[i][j] = true;
                        enabled_links += 1;
                    } else {
                        tracing::warn!(
                            src_rank = i,
                            dst_rank = j,
                            src_device = src_dev,
                            dst_device = dst_dev,
                            "P2P silicon UVA R/W probe failed for intra-PIX link; disabling peer link (#2018)"
                        );
                        runtime.disable_peer_access(src_dev, dst_dev);
                        self.can_access[i][j] = false;
                        self.peer_enabled[i][j] = false;
                        self.silicon_verified[i][j] = false;
                        downgraded = true;
                    }
                }
            }
        }
        if downgraded {
            self.downgraded = true;
            self.pix_group_size =
                infer_pix_group_size_with_topology(Some(runtime), &self.device_ids, &self.can_access);
        }
        Ok(enabled_links)
    }

    /// True if any P2P link was downgraded after probe / peer enable / SM UVA canary failure.
    pub fn is_downgraded(&self) -> bool {
        self.downgraded
    }

    /// Verify real SM-initiated UVA `st.global.wt.u64` peer writes across every currently reachable
    /// `(src, dst)` pair (`src != dst && self.can_access[src][dst]`), distinguishing real SM UVA
    /// P2P reachability from Copy-Engine `cudaMemcpyPeer`.
    ///
    /// Legacy bool wrapper over [`Self::verify_sm_uva_canary_checked`]: logs fatal sticky CUDA
    /// errors at `error!` level and returns `false`. Prefer [`Self::verify_sm_uva_canary_checked`]
    /// in startup paths so sticky `Xid`/719 faults abort immediately instead of entering NCCL.
    pub fn verify_sm_uva_canary_with<F>(
        &mut self,
        runtime: &Arc<CudaRuntime>,
        launch_canary: F,
    ) -> bool
    where
        F: FnMut(*mut u64, u64, &CudaStream) -> Result<()>,
    {
        match self.verify_sm_uva_canary_checked_inner(runtime, false, launch_canary) {
            Ok(all_ok) => all_ok,
            Err(err) => {
                tracing::error!(
                    error = %err,
                    "fatal sticky CUDA error during SM UVA canary probe"
                );
                false
            }
        }
    }

    /// Checked variant of [`Self::verify_sm_uva_canary_with`] that immediately aborts the probe
    /// loop and returns `Err` (identifying the exact failing GPU index and PCI BDF) when any pair
    /// hits a fatal sticky CUDA error (e.g. `cudaErrorLaunchFailure=719`, `Xid 62/45/79`, PF FLR).
    /// Non-fatal link downgrades or readback mismatches still return `Ok(false)` cleanly.
    pub fn verify_sm_uva_canary_checked<F>(
        &mut self,
        runtime: &Arc<CudaRuntime>,
        launch_canary: F,
    ) -> Result<bool>
    where
        F: FnMut(*mut u64, u64, &CudaStream) -> Result<()>,
    {
        self.verify_sm_uva_canary_checked_inner(runtime, false, launch_canary)
    }

    #[cfg(test)]
    fn verify_sm_uva_canary_inner<F>(
        &mut self,
        runtime: &Arc<CudaRuntime>,
        force_run_on_mock: bool,
        launch_canary: F,
    ) -> bool
    where
        F: FnMut(*mut u64, u64, &CudaStream) -> Result<()>,
    {
        self.verify_sm_uva_canary_checked_inner(runtime, force_run_on_mock, launch_canary)
            .unwrap_or(false)
    }

    fn verify_sm_uva_canary_checked_inner<F>(
        &mut self,
        runtime: &Arc<CudaRuntime>,
        force_run_on_mock: bool,
        mut launch_canary: F,
    ) -> Result<bool>
    where
        F: FnMut(*mut u64, u64, &CudaStream) -> Result<()>,
    {
        if runtime.is_mock() && !force_run_on_mock {
            return Ok(true);
        }

        struct DeviceRestoreGuard<'a> {
            runtime: &'a CudaRuntime,
            orig_dev: Option<i32>,
        }
        impl Drop for DeviceRestoreGuard<'_> {
            fn drop(&mut self) {
                if let Some(dev) = self.orig_dev {
                    let _ = self.runtime.set_device(dev);
                }
            }
        }

        let _restore_guard = DeviceRestoreGuard {
            runtime: runtime.as_ref(),
            orig_dev: runtime.current_device().ok(),
        };

        let n = self.device_ids.len();
        let mut all_ok = true;
        let mut any_downgraded = false;

        for src in 0..n {
            for dst in 0..n {
                if src == dst || !self.can_access[src][dst] {
                    continue;
                }
                let src_dev = self.device_ids[src];
                let dst_dev = self.device_ids[dst];
                let pattern = 0x5A3C_96A5_0000_C33Cu64
                    ^ (((src_dev as u64) & 0xFF) << 24)
                    ^ (((dst_dev as u64) & 0xFF) << 16);

                let pair_result: Result<u64> = (|| {
                    runtime.set_device(dst_dev)?;
                    let mut dst_buf = runtime.alloc_device(std::mem::size_of::<u64>())?;
                    dst_buf.copy_from_host(&0u64.to_ne_bytes())?;
                    // Ensure 8-byte pageable H2D zeroing finishes on `dst_dev` BEFORE `src_dev`
                    // writes `pattern` over UVA P2P (prevents cross-device stream ordering race).
                    runtime.device_synchronize()?;
                    let remote_dst_ptr = dst_buf.raw_mut_ptr() as *mut u64;

                    let launch_res: Result<()> = (|| {
                        runtime.set_device(src_dev)?;
                        let stream = runtime.create_stream()?;
                        launch_canary(remote_dst_ptr, pattern, &stream)?;
                        stream.synchronize()?;
                        Ok(())
                    })();

                    // Switch back to `dst_dev` before `dst_buf` drops or reads back D2H.
                    runtime.set_device(dst_dev)?;
                    launch_res?;
                    runtime.device_synchronize()?;
                    let mut rx_bytes = [0u8; std::mem::size_of::<u64>()];
                    dst_buf.copy_to_host(&mut rx_bytes)?;
                    Ok(u64::from_ne_bytes(rx_bytes))
                })();

                let pair_ok = match pair_result {
                    Ok(readback) if readback == pattern => true,
                    Ok(readback) => {
                        let expected_hex = format!("{pattern:#018x}");
                        let actual_hex = format!("{readback:#018x}");
                        tracing::warn!(
                            src_rank = src,
                            dst_rank = dst,
                            src_device = src_dev,
                            dst_device = dst_dev,
                            expected = %expected_hex,
                            actual = %actual_hex,
                            "P2P SM UVA canary readback mismatch (ACS/IOMMU/Switchtec silent drop); downgrading link"
                        );
                        false
                    }
                    Err(err) => {
                        // Extract numeric sticky CUDA error code directly or by probing `src_dev`
                        // when AOT returned opaque `SM75_ERR_CUDA (-3)`.
                        let mut sticky_code: Option<i32> = match &err {
                            Sm75Error::Cuda { code, .. }
                                if crate::runtime::is_fatal_sticky_cuda_error(*code) =>
                            {
                                Some(*code)
                            }
                            Sm75Error::AotKernel { status: -3, .. } => {
                                let _ = runtime.set_device(src_dev);
                                let peeked = runtime.peek_last_error();
                                if crate::runtime::is_fatal_sticky_cuda_error(peeked) {
                                    Some(peeked)
                                } else {
                                    match runtime.device_synchronize() {
                                        Err(Sm75Error::Cuda { code, .. })
                                            if crate::runtime::is_fatal_sticky_cuda_error(code) =>
                                        {
                                            Some(code)
                                        }
                                        _ => None,
                                    }
                                }
                            }
                            _ => None,
                        };
                        if sticky_code.is_none() {
                            let peeked = runtime.peek_last_error();
                            if crate::runtime::is_fatal_sticky_cuda_error(peeked) {
                                sticky_code = Some(peeked);
                            }
                        }
                        if let Some(code) = sticky_code {
                            self.can_access[src][dst] = false;
                            self.peer_enabled[src][dst] = false;
                            self.silicon_verified[src][dst] = false;
                            self.downgraded = true;
                            let (pci_bdf, gpu_name) = runtime
                                .query_device_props(src_dev)
                                .map(|p| (p.pci_bdf, p.name))
                                .unwrap_or_else(|_| {
                                    (format!("0000:{src_dev:02x}:00.0"), format!("GPU #{src_dev}"))
                                });
                            let diag = format!(
                                "GPU #{src_dev} (PCI {pci_bdf}, {gpu_name}) fatal CUDA error {code} \
                                 during SM UVA canary ({src_dev}->{dst_dev}; cause={err}) \
                                 (likely GPU Xid / PF FLR / fell off bus — check host dmesg)"
                            );
                            tracing::error!(
                                src_rank = src,
                                dst_rank = dst,
                                src_device = src_dev,
                                dst_device = dst_dev,
                                pci_bdf = %pci_bdf,
                                cuda_err = code,
                                "{diag}"
                            );
                            return Err(Sm75Error::Cuda { code, msg: diag });
                        }
                        tracing::warn!(
                            src_rank = src,
                            dst_rank = dst,
                            src_device = src_dev,
                            dst_device = dst_dev,
                            error = %err,
                            "P2P SM UVA canary launch/readback failed; downgrading link"
                        );
                        false
                    }
                };

                if !pair_ok {
                    if !runtime.is_mock() {
                        runtime.disable_peer_access(src_dev, dst_dev);
                    }
                    self.can_access[src][dst] = false;
                    self.peer_enabled[src][dst] = false;
                    self.silicon_verified[src][dst] = false;
                    self.downgraded = true;
                    any_downgraded = true;
                    all_ok = false;
                }
            }
        }

        if any_downgraded {
            self.pix_group_size = infer_pix_group_size_with_topology(
                Some(runtime.as_ref()),
                &self.device_ids,
                &self.can_access,
            );
        }
        Ok(all_ok)
    }

    pub fn world_size(&self) -> usize {
        self.device_ids.len()
    }

    pub fn device_ids(&self) -> &[i32] {
        &self.device_ids
    }

    pub fn can_access_peer(&self, src_rank: usize, dst_rank: usize) -> bool {
        self.can_access
            .get(src_rank)
            .and_then(|row| row.get(dst_rank))
            .copied()
            .unwrap_or(false)
    }

    pub fn is_peer_enabled(&self, src_rank: usize, dst_rank: usize) -> bool {
        self.peer_enabled
            .get(src_rank)
            .and_then(|row| row.get(dst_rank))
            .copied()
            .unwrap_or(false)
    }

    pub fn all_pairs_connected(&self) -> bool {
        self.can_access
            .iter()
            .all(|row| row.iter().all(|&ok| ok))
    }

    /// Alias matching `P2pConnectivityReport::all_pairs_ok`.
    #[inline]
    pub fn all_pairs_ok(&self) -> bool {
        self.all_pairs_connected()
    }

    /// True when every `(src, dst)` pair inside every `pix_group` has bidirectional P2P access.
    pub fn intra_pix_ok(&self) -> bool {
        all_groups_connected(&self.can_access, self.pix_group_size as usize)
    }

    /// True when every rank pair across distinct `node_group`s has bidirectional P2P access
    /// (always `true` for single-RC topologies where `node_group_count() <= 1`).
    pub fn cross_node_ok(&self) -> bool {
        let n = self.device_ids.len();
        let node_sz = self.node_group_size() as usize;
        if node_sz >= n {
            return true;
        }
        for i in 0..n {
            for j in 0..n {
                if (i / node_sz) != (j / node_sz)
                    && (!self.can_access[i][j] || !self.can_access[j][i])
                {
                    return false;
                }
            }
        }
        true
    }

    /// Structured connectivity summary distinguishing full mesh vs. intra-PIX-only degraded hosts.
    pub fn connectivity_report(&self) -> P2pConnectivityReport {
        let world_size = self.world_size();
        let node_group_size = self.node_group_size();
        let node_group_count = self.node_group_count();
        let intra_pix_ok = self.intra_pix_ok();
        let cross_node_ok = self.cross_node_ok();
        let all_pairs_ok = self.all_pairs_ok();
        let needs_nccl_cross_node_fallback = node_group_count > 1 && !all_pairs_ok;
        P2pConnectivityReport {
            world_size,
            pix_group_size: self.pix_group_size,
            node_group_size,
            node_group_count,
            intra_pix_ok,
            cross_node_ok,
            all_pairs_ok,
            needs_nccl_cross_node_fallback,
        }
    }

    pub fn pix_group_size(&self) -> u32 {
        self.pix_group_size
    }

    /// Switchtec / PCIe Switch `PIX` group index containing `rank`.
    pub fn pix_group_id(&self, rank: usize) -> usize {
        rank / (self.pix_group_size.max(1) as usize)
    }

    /// Local lane index (`0..pix_group_size`) of `rank` inside its `PIX` group.
    pub fn pix_local_rank(&self, rank: usize) -> usize {
        rank % (self.pix_group_size.max(1) as usize)
    }

    /// Number of GPUs per root-complex `NODE` domain derived from real Linux sysfs `numa_node`
    /// connected components when available (single-socket 8-GPU -> `8`, dual-socket 4+4 -> `4`,
    /// dual-socket 2+2 -> `2`), falling back to `4` on 8-GPU mock/unknown hosts.
    pub fn node_group_size(&self) -> u32 {
        self.node_group_size_cached.max(1)
    }

    /// Per-rank Linux sysfs NUMA node IDs (`-1` when unknown or mock).
    #[inline]
    pub fn numa_nodes(&self) -> &[i32] {
        &self.numa_nodes
    }

    /// True when the probed GPUs span multiple root-complex / NUMA `NODE` domains.
    #[inline]
    pub fn is_dual_root_complex(&self) -> bool {
        self.node_group_count() > 1
    }

    /// Compute a contiguous NUMA + PCIe-switch (`PIX`) optimal rank ordering of `self.device_ids`
    /// so adjacent `(2k, 2k+1)` pairs sit under the same Switchtec/PCIe switch and each
    /// contiguous half sits on the same NUMA socket.
    pub fn compute_optimal_rank_order(&self, runtime: Option<&CudaRuntime>) -> Vec<i32> {
        let pci_paths: Vec<Option<PathBuf>> = if let Some(rt) = runtime {
            if !rt.is_mock() && Path::new("/sys/bus/pci/devices").is_dir() {
                self.device_ids
                    .iter()
                    .map(|&dev| {
                        query_device_pci_bdf(rt, dev)
                            .and_then(|bdf| resolve_sysfs_pci_device_path(&bdf))
                    })
                    .collect()
            } else {
                vec![None; self.device_ids.len()]
            }
        } else {
            vec![None; self.device_ids.len()]
        };
        compute_optimal_rank_order_from_topology(
            &self.device_ids,
            &self.numa_nodes,
            &pci_paths,
            Some(&self.can_access),
        )
    }

    /// Number of root-complex `NODE` domains (`2` on 8-GPU dual-RC `4+4`, `1` on 1/2/4-GPU).
    pub fn node_group_count(&self) -> usize {
        let n = self.device_ids.len();
        let ng = self.node_group_size() as usize;
        (n / ng.max(1)).max(1)
    }

    /// Root-complex `NODE` domain index (`0` or `1` on 8-GPU dual-RC; `0` on <=4-GPU).
    pub fn node_group_id(&self, rank: usize) -> usize {
        rank / (self.node_group_size().max(1) as usize)
    }

    /// All ranks sharing the same `PIX` group as `rank` (in ascending rank order).
    pub fn pix_peers(&self, rank: usize) -> Vec<usize> {
        let g = self.pix_group_size.max(1) as usize;
        let start = (rank / g) * g;
        let end = (start + g).min(self.device_ids.len());
        (start..end).collect()
    }

    /// All ranks sharing the same root-complex `NODE` domain as `rank` (in ascending rank order).
    pub fn node_peers(&self, rank: usize) -> Vec<usize> {
        let ng = self.node_group_size().max(1) as usize;
        let start = (rank / ng) * ng;
        let end = (start + ng).min(self.device_ids.len());
        (start..end).collect()
    }

    /// Validate that `(rank, expected_pix_group_size, expected_node_group_id)` matches this matrix.
    pub fn validate_domain_mapping(
        &self,
        rank: usize,
        expected_pix_group_size: u32,
        expected_node_group_id: usize,
    ) -> Result<()> {
        let n = self.device_ids.len();
        if rank >= n {
            return Err(Sm75Error::InvalidConfig(format!(
                "rank={rank} out of bounds for world_size={n}"
            )));
        }
        if expected_pix_group_size != self.pix_group_size {
            return Err(Sm75Error::InvalidConfig(format!(
                "pix_group_size mismatch for rank={rank}: expected {expected_pix_group_size}, probed {}",
                self.pix_group_size
            )));
        }
        let actual_node = self.node_group_id(rank);
        if expected_node_group_id != actual_node {
            return Err(Sm75Error::InvalidConfig(format!(
                "node_group_id mismatch for rank={rank}: expected {expected_node_group_id}, probed {actual_node}"
            )));
        }
        Ok(())
    }

    /// Partition `world_size` ranks into DCP peer groups of size `dcp_size`, aligned to PIX groups.
    pub fn dcp_peer_groups(&self, dcp_size: usize) -> Result<Vec<Vec<usize>>> {
        let n = self.device_ids.len();
        if dcp_size == 0 || n % dcp_size != 0 {
            return Err(Sm75Error::InvalidConfig(format!(
                "dcp_size={dcp_size} must divide world_size={n}"
            )));
        }
        Ok((0..n)
            .step_by(dcp_size)
            .map(|start| (start..start + dcp_size).collect())
            .collect())
    }

    /// True when every DCP peer group of size `dcp_size` has full bidirectional P2P connectivity.
    pub fn dcp_group_connected(&self, dcp_size: usize) -> Result<bool> {
        let groups = self.dcp_peer_groups(dcp_size)?;
        Ok(groups.iter().all(|grp| {
            grp.iter().all(|&a| {
                grp.iter()
                    .all(|&b| a == b || (self.can_access[a][b] && self.can_access[b][a]))
            })
        }))
    }

    /// True when every DCP peer group of size `dcp_size` fits strictly inside a single `PIX`
    /// domain (`dcp_size <= pix_group_size`) AND has full bidirectional P2P connectivity.
    pub fn intra_pix_dcp_connected(&self, dcp_size: usize) -> bool {
        let n = self.device_ids.len();
        if dcp_size == 0 || n % dcp_size != 0 {
            return false;
        }
        if dcp_size == 1 {
            return true;
        }
        let pix = self.pix_group_size.max(1) as usize;
        if dcp_size > pix || pix % dcp_size != 0 {
            return false;
        }
        (0..n).step_by(dcp_size).all(|start| {
            let pix_id = start / pix;
            (start..start + dcp_size).all(|a| {
                (a / pix) == pix_id
                    && (start..start + dcp_size)
                        .all(|b| a == b || (self.can_access[a][b] && self.can_access[b][a]))
            })
        })
    }

    /// True when the `(src_rank, dst_rank)` peer link passed silicon UVA/Peer R/W verification.
    pub fn is_silicon_verified(&self, src_rank: usize, dst_rank: usize) -> bool {
        self.silicon_verified
            .get(src_rank)
            .and_then(|row| row.get(dst_rank))
            .copied()
            .unwrap_or(false)
    }

    /// Select the optimal lossless FP16 Prefill AllReduce route for this probed topology.
    pub fn select_prefill_ar_route(
        &self,
        mode: P2pDmaMode,
        num_elems: usize,
        has_tp4_direct_rs_push4: bool,
        has_hier_pix_node_ar: bool,
        has_copy_engine_dma: bool,
    ) -> PrefillCollectiveRoute {
        select_prefill_fp16_ar_route(
            mode,
            self.world_size(),
            num_elems,
            self.all_pairs_connected(),
            self.intra_pix_ok(),
            self.pix_group_size(),
            has_tp4_direct_rs_push4,
            has_hier_pix_node_ar,
            has_copy_engine_dma,
        )
    }

    /// Build a `UvaPeerHandleTable` pre-populated with this topology's reachability mask for `rank`.
    pub fn build_uva_peer_handles(&self, rank: usize) -> Result<UvaPeerHandleTable> {
        UvaPeerHandleTable::new(self, rank)
    }
}

fn group_fully_connected(can_access: &[Vec<bool>], start: usize, size: usize) -> bool {
    let end = start + size;
    if end > can_access.len() {
        return false;
    }
    for i in start..end {
        for j in start..end {
            if i != j && (!can_access[i][j] || !can_access[j][i]) {
                return false;
            }
        }
    }
    true
}

fn all_groups_connected(can_access: &[Vec<bool>], group_size: usize) -> bool {
    let n = can_access.len();
    if group_size == 0 || n % group_size != 0 {
        return false;
    }
    (0..n)
        .step_by(group_size)
        .all(|start| group_fully_connected(can_access, start, group_size))
}

fn query_device_pci_bdf(runtime: &CudaRuntime, dev: i32) -> Option<String> {
    if runtime.is_mock() {
        return None;
    }
    let rt = runtime.cudart.as_ref()?;
    let mut bus: c_int = -1;
    let mut device: c_int = -1;
    let mut domain: c_int = 0;
    if unsafe { (rt.device_get_attribute)(&mut bus, CUDA_DEV_ATTR_PCI_BUS_ID, dev) } != CUDA_SUCCESS
        || bus < 0
    {
        return None;
    }
    if unsafe { (rt.device_get_attribute)(&mut device, CUDA_DEV_ATTR_PCI_DEVICE_ID, dev) }
        != CUDA_SUCCESS
        || device < 0
    {
        return None;
    }
    let _ = unsafe { (rt.device_get_attribute)(&mut domain, CUDA_DEV_ATTR_PCI_DOMAIN_ID, dev) };
    if domain < 0 {
        domain = 0;
    }
    Some(format!("{domain:04x}:{bus:02x}:{device:02x}.0"))
}

fn resolve_sysfs_pci_device_path(bdf: &str) -> Option<PathBuf> {
    let dev_link = Path::new("/sys/bus/pci/devices").join(bdf);
    if let Ok(canon) = std::fs::canonicalize(&dev_link) {
        return Some(canon);
    }
    // Fallback: resolve `../` parent bridge if device link itself is inaccessible.
    let parent_link = dev_link.join("..");
    std::fs::canonicalize(&parent_link).ok().map(|p| p.join(bdf))
}

fn pci_ancestor_chain(canonical_path: &Path) -> Vec<String> {
    let mut comps: Vec<String> = Vec::new();
    for c in canonical_path.components() {
        if let Component::Normal(os) = c {
            let s = os.to_string_lossy();
            for part in s.split(['/', '\\']) {
                if !part.is_empty() {
                    comps.push(part.to_ascii_lowercase());
                }
            }
        }
    }
    // Trim leading `sys/devices` prefix so index 0 is the PCI host bridge (`pciXXXX:YY`).
    if let Some(pos) = comps.iter().position(|c| c.starts_with("pci")) {
        comps.drain(0..pos);
    }
    // Drop the leaf GPU BDF itself, retaining the root bridge -> switch -> port ancestor chain.
    if comps.len() > 1 {
        comps.pop();
    }
    comps
}

fn pci_lca_depth(a: &[String], b: &[String]) -> usize {
    a.iter().zip(b.iter()).take_while(|(x, y)| x == y).count()
}

/// Infer `pix_group_size` from canonical `/sys/bus/pci/devices/*/..` PCIe switch/bridge parent
/// topology paths, accurately distinguishing 8-GPU 4-Switchtec full-mesh (`pix = 2`) from
/// 8-GPU Dual-RC quads (`pix = 4`). Returns `None` if sysfs paths are unavailable or ambiguous.
fn infer_pix_group_size_from_pci_paths(
    n: usize,
    pci_paths: &[Option<PathBuf>],
    can_access: &[Vec<bool>],
) -> Option<u32> {
    if n < 2 || pci_paths.len() != n {
        return None;
    }
    let mut chains: Vec<Vec<String>> = Vec::with_capacity(n);
    for p in pci_paths {
        let chain = pci_ancestor_chain(p.as_deref()?);
        if chain.is_empty() {
            return None;
        }
        chains.push(chain);
    }

    if n == 8 {
        let mut min_pair_lca = usize::MAX;
        for k in 0..4 {
            min_pair_lca = min_pair_lca.min(pci_lca_depth(&chains[2 * k], &chains[2 * k + 1]));
        }
        let mut max_inter_pair_in_quad = 0usize;
        let mut min_quad_lca = usize::MAX;
        let mut max_cross_quad_lca = 0usize;
        for i in 0..8 {
            for j in (i + 1)..8 {
                let d = pci_lca_depth(&chains[i], &chains[j]);
                if i / 4 == j / 4 {
                    min_quad_lca = min_quad_lca.min(d);
                    if i / 2 != j / 2 {
                        max_inter_pair_in_quad = max_inter_pair_in_quad.max(d);
                    }
                } else {
                    max_cross_quad_lca = max_cross_quad_lca.max(d);
                }
            }
        }
        // 4× Switchtec pairs: each adjacent pair shares a strictly deeper PCIe switch parent
        // than cross-pair links (even when all 8 GPUs form a P2P full mesh!).
        if min_pair_lca > max_inter_pair_in_quad {
            return Some(if all_groups_connected(can_access, 2) { 2 } else { 1 });
        }
        // Dual-RC 4+4 quads: each quad shares a deeper switch or Root Complex than cross-quad.
        if min_quad_lca > max_cross_quad_lca {
            if all_groups_connected(can_access, 4) {
                return Some(4);
            }
            if all_groups_connected(can_access, 2) {
                return Some(2);
            }
            return Some(1);
        }
        return None;
    }

    if n == 4 {
        let min_pair_lca = pci_lca_depth(&chains[0], &chains[1])
            .min(pci_lca_depth(&chains[2], &chains[3]));
        let mut max_cross_pair = 0usize;
        for i in 0..2 {
            for j in 2..4 {
                max_cross_pair = max_cross_pair.max(pci_lca_depth(&chains[i], &chains[j]));
            }
        }
        if min_pair_lca > max_cross_pair {
            return Some(if all_groups_connected(can_access, 2) { 2 } else { 1 });
        }
        if min_pair_lca >= 2 && all_groups_connected(can_access, 4) {
            return Some(4);
        }
        return None;
    }

    if n == 2 {
        return Some(if all_groups_connected(can_access, 2) { 2 } else { 1 });
    }
    None
}

fn infer_pix_group_size_with_topology(
    runtime: Option<&CudaRuntime>,
    device_ids: &[i32],
    can_access: &[Vec<bool>],
) -> u32 {
    let n = device_ids.len();
    if let Some(rt) = runtime {
        if !rt.is_mock() && Path::new("/sys/bus/pci/devices").is_dir() {
            let paths: Vec<Option<PathBuf>> = device_ids
                .iter()
                .map(|&dev| {
                    query_device_pci_bdf(rt, dev).and_then(|bdf| resolve_sysfs_pci_device_path(&bdf))
                })
                .collect();
            if let Some(pix) = infer_pix_group_size_from_pci_paths(n, &paths, can_access) {
                tracing::info!(
                    world_size = n,
                    pix_group_size = pix,
                    "inferred PIX group size from /sys/bus/pci/devices switch/bridge parent topology"
                );
                return pix;
            }
        }
    }
    infer_pix_group_size(n, can_access)
}

fn query_device_numa_nodes_raw(runtime: &CudaRuntime, device_ids: &[i32]) -> Vec<i32> {
    if runtime.is_mock() || !Path::new("/sys/bus/pci/devices").is_dir() {
        return vec![-1; device_ids.len()];
    }
    device_ids
        .iter()
        .map(|&dev| {
            query_device_pci_bdf(runtime, dev)
                .and_then(|bdf| sm75_core::read_pci_bdf_numa_node(&bdf))
                .unwrap_or(-1)
        })
        .collect()
}

/// Derive `node_group_size` from real Linux sysfs `numa_node` connected components when known,
/// falling back to the legacy mock/unknown rule (`4` on 8-GPU, else `n`) only when all
/// `numa_nodes` entries are `< 0`.
pub(crate) fn infer_node_group_size_from_numa(
    n: usize,
    numa_nodes: &[i32],
    pix_group_size: u32,
) -> u32 {
    if n <= 1 {
        return 1;
    }
    if numa_nodes.len() == n && numa_nodes.iter().any(|&node| node >= 0) {
        let mut counts: BTreeMap<i32, usize> = BTreeMap::new();
        for &node in numa_nodes {
            let key = if node >= 0 { node } else { 0 };
            *counts.entry(key).or_insert(0) += 1;
        }
        if counts.len() == 1 {
            return n as u32;
        }
        let min_c = counts.values().copied().min().unwrap_or(1).max(1);
        let max_c = counts.values().copied().max().unwrap_or(1).max(1);
        if min_c == max_c && n % min_c == 0 {
            return min_c as u32;
        }
        // Asymmetric NUMA distribution: pick the largest divisor of `n` <= `min_c`.
        for cand in (1..=min_c).rev() {
            if n % cand == 0 {
                return cand as u32;
            }
        }
        return 1;
    }
    let nu = n as u32;
    if nu == 8 {
        if pix_group_size > 4 {
            pix_group_size
        } else {
            4
        }
    } else {
        nu.max(1)
    }
}

/// Compute a contiguous NUMA + PCIe-switch (`PIX`) rank ordering from device IDs, per-device
/// `numa_nodes` (`-1` if unknown), optional sysfs canonical PCIe device paths, and optional P2P
/// adjacency matrix `can_access`.
///
/// Guarantees:
/// - Returned `Vec<i32>` is an exact permutation of `device_ids`.
/// - GPUs on the same NUMA socket are placed contiguously (ascending NUMA ID).
/// - Within each NUMA socket, GPUs sharing a PCIe switch parent (via lexicographical DFS order of
///   the rooted PCIe ancestor tree) or bidirectional P2P clique (when PCIe sysfs is unavailable)
///   are placed contiguously in adjacent pairs/quads.
pub fn compute_optimal_rank_order_from_topology(
    device_ids: &[i32],
    numa_nodes: &[i32],
    pci_paths: &[Option<PathBuf>],
    can_access: Option<&[Vec<bool>]>,
) -> Vec<i32> {
    let n = device_ids.len();
    if n <= 1 {
        return device_ids.to_vec();
    }

    // Group original indices by ascending NUMA node (unknown `-1` grouped together at `i32::MAX`).
    let mut by_numa: BTreeMap<i32, Vec<usize>> = BTreeMap::new();
    for i in 0..n {
        let key = numa_nodes
            .get(i)
            .copied()
            .filter(|&x| x >= 0)
            .unwrap_or(i32::MAX);
        by_numa.entry(key).or_default().push(i);
    }

    let chains: Vec<Option<Vec<String>>> = (0..n)
        .map(|i| {
            pci_paths
                .get(i)
                .and_then(|opt| opt.as_deref())
                .map(pci_ancestor_chain)
                .filter(|c| !c.is_empty())
        })
        .collect();

    let mut out_indices = Vec::with_capacity(n);
    for (_numa, mut members) in by_numa {
        if members.len() <= 1 {
            out_indices.extend(members);
            continue;
        }
        // Check if every member has a PCIe ancestor chain and chains actually distinguish peers.
        let all_have_pci = members.iter().all(|&i| chains[i].is_some());
        let unique_chains: BTreeSet<&Vec<String>> = if all_have_pci {
            members
                .iter()
                .filter_map(|&i| chains[i].as_ref())
                .collect()
        } else {
            BTreeSet::new()
        };

        if all_have_pci && unique_chains.len() > 1 {
            // Rooted-tree DFS pre-order: sorting lexicographically by PCIe ancestor chain places
            // every PCIe switch / Switchtec pair / quad contiguously!
            members.sort_by(|&a, &b| {
                let ca = chains[a].as_ref().unwrap();
                let cb = chains[b].as_ref().unwrap();
                ca.cmp(cb).then_with(|| device_ids[a].cmp(&device_ids[b]))
            });
            out_indices.extend(members);
            continue;
        }

        // Fallback: sort by ascending device_id and greedily extract P2P cliques contiguously.
        members.sort_by_key(|&i| device_ids[i]);
        if let Some(adj) = can_access.filter(|m| m.len() == n && m.iter().all(|r| r.len() == n)) {
            let mut remaining = members;
            while !remaining.is_empty() {
                let seed = remaining.remove(0);
                let mut clique = vec![seed];
                loop {
                    // Pick lowest-device-id remaining peer bidirectionally connected to all
                    // current clique members, preferring smallest intra-group degree (tightest PIX).
                    let next_pos = remaining
                        .iter()
                        .enumerate()
                        .filter(|(_, &cand)| {
                            clique
                                .iter()
                                .all(|&m| adj[m][cand] && adj[cand][m])
                        })
                        .min_by_key(|(_, &cand)| {
                            let deg = remaining
                                .iter()
                                .filter(|&&other| other != cand && adj[cand][other] && adj[other][cand])
                                .count();
                            (deg, device_ids[cand])
                        })
                        .map(|(pos, _)| pos);
                    if let Some(pos) = next_pos {
                        let picked = remaining.remove(pos);
                        clique.push(picked);
                    } else {
                        break;
                    }
                }
                out_indices.extend(clique);
            }
        } else {
            out_indices.extend(members);
        }
    }

    out_indices.into_iter().map(|i| device_ids[i]).collect()
}

fn infer_pix_group_size(n: usize, can_access: &[Vec<bool>]) -> u32 {
    if n == 8 {
        if all_groups_connected(can_access, 4) {
            return 4;
        }
        if all_groups_connected(can_access, 2) {
            return 2;
        }
        return 1;
    }
    if n >= 4 && n % 2 == 0 {
        // Verify adjacent Switchtec 4052 pairs (0,1), (2,3), ... have bidirectional P2P.
        if all_groups_connected(can_access, 2) {
            return 2;
        }
    }
    if n >= 2 && all_groups_connected(can_access, n) {
        return n as u32;
    }
    1
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runtime::DEFAULT_MOCK_T10_MEM_BYTES;

    #[test]
    fn probe_8gpu_dual_rc_and_4gpu_compat() {
        let rt = CudaRuntime::new_mock(8, DEFAULT_MOCK_T10_MEM_BYTES);

        // 4-GPU stays pix_group_size=2, node_group_count=1 (100% backward compatible).
        let topo4 = P2pTopologyMatrix::probe(&rt, &[0, 1, 2, 3]).unwrap();
        assert_eq!(topo4.world_size(), 4);
        assert_eq!(topo4.pix_group_size(), 2);
        assert_eq!(topo4.node_group_size(), 4);
        assert_eq!(topo4.node_group_count(), 1);
        assert_eq!(topo4.node_group_id(3), 0);
        let r4 = topo4.connectivity_report();
        assert!(r4.intra_pix_ok && r4.cross_node_ok && r4.all_pairs_ok);
        assert!(!r4.needs_nccl_cross_node_fallback);

        // 8-GPU dual-RC auto-infers pix_group_size=4, node_group_count=2.
        let mut topo8 = P2pTopologyMatrix::probe(&rt, &[0, 1, 2, 3, 4, 5, 6, 7]).unwrap();
        assert_eq!(topo8.world_size(), 8);
        assert_eq!(topo8.pix_group_size(), 4);
        assert_eq!(topo8.node_group_size(), 4);
        assert_eq!(topo8.node_group_count(), 2);
        assert_eq!(topo8.node_group_id(0), 0);
        assert_eq!(topo8.node_group_id(3), 0);
        assert_eq!(topo8.node_group_id(4), 1);
        assert_eq!(topo8.node_group_id(7), 1);
        assert_eq!(topo8.pix_local_rank(5), 1);
        assert_eq!(topo8.pix_peers(5), vec![4, 5, 6, 7]);
        assert_eq!(topo8.node_peers(2), vec![0, 1, 2, 3]);
        assert!(topo8.dcp_group_connected(4).unwrap());
        topo8.validate_domain_mapping(5, 4, 1).unwrap();
        assert!(topo8.validate_domain_mapping(5, 2, 1).is_err());
        assert!(topo8.validate_domain_mapping(5, 4, 0).is_err());
        assert_eq!(topo8.enable_all_peers(&rt).unwrap(), 56);
    }

    #[test]
    fn degraded_8gpu_intra_pix_only_and_pairs_fallback_report_clearly() {
        let rt = CudaRuntime::new_mock(8, DEFAULT_MOCK_T10_MEM_BYTES);

        // Case 1: Dual-RC 4+4 with intra-PIX P2P OK, cross-NODE P2P disabled (NCCL fallback).
        let mut degraded = P2pTopologyMatrix::dual_rc_8gpu_mock(false);
        let rep = degraded.connectivity_report();
        assert_eq!(rep.pix_group_size, 4);
        assert_eq!(rep.node_group_count, 2);
        assert!(rep.intra_pix_ok);
        assert!(!rep.cross_node_ok);
        assert!(!rep.all_pairs_ok);
        assert!(rep.needs_nccl_cross_node_fallback);
        assert!(degraded.dcp_group_connected(4).unwrap());
        assert_eq!(degraded.enable_intra_pix_peers(&rt).unwrap(), 24);

        // UVA peer handle table reflects intra-PIX DCP4 ready while global AR needs fallback.
        let mut handles = degraded.build_uva_peer_handles(5).unwrap();
        let stg = [0u64, 0, 0, 0, 0x1000, 0x2000, 0x3000, 0x4000];
        let flg = [0u64, 0, 0, 0, 0x5000, 0x6000, 0x7000, 0x8000];
        handles.set_peer_handles(&stg, &flg).unwrap();
        assert!(handles.intra_pix_ok());
        assert!(!handles.all_pairs_ok());
        assert!(!handles.can_run_direct_p2p_allreduce());
        assert!(handles.can_run_intra_pix_dcp(4));
        assert_eq!(handles.node_group_id(), 1);
        assert_eq!(handles.pix_local_rank(), 1);

        // Case 2: Pairs-only 8-GPU matrix degrades pix_group_size to 2.
        let mut pairs = vec![vec![false; 8]; 8];
        for i in 0..8 {
            for j in 0..8 {
                if i / 2 == j / 2 {
                    pairs[i][j] = true;
                }
            }
        }
        assert_eq!(infer_pix_group_size(8, &pairs), 2);
        let t_pairs = P2pTopologyMatrix::from_adjacency((0..8).collect(), pairs, 2).unwrap();
        let rep2 = t_pairs.connectivity_report();
        assert!(rep2.intra_pix_ok);
        assert!(!rep2.all_pairs_ok);
        assert!(rep2.needs_nccl_cross_node_fallback);
        assert!(t_pairs.dcp_group_connected(2).unwrap());
        assert!(!t_pairs.dcp_group_connected(4).unwrap());
    }

    #[test]
    fn enforces_max_p2p_peers_8_and_full_8gpu_uva_handles() {
        let rt = CudaRuntime::new_mock(8, DEFAULT_MOCK_T10_MEM_BYTES);
        assert!(P2pTopologyMatrix::probe(&rt, &[0, 1, 2, 3, 4, 5, 6, 7, 8]).is_err());

        let full8 = P2pTopologyMatrix::dual_rc_8gpu_mock(true);
        let mut handles = full8.build_uva_peer_handles(2).unwrap();
        let stg = [0x100, 0x200, 0x300, 0x400, 0x500, 0x600, 0x700, 0x800];
        let flg = [0x900, 0xa00, 0xb00, 0xc00, 0xd00, 0xe00, 0xf00, 0x1000];
        handles.set_peer_handles(&stg, &flg).unwrap();
        assert!(handles.intra_pix_ok());
        assert!(handles.all_pairs_ok());
        assert!(handles.can_run_direct_p2p_allreduce());
        assert!(handles.can_run_intra_pix_dcp(4));
        assert_eq!(handles.staging_ptrs(), &stg);
        assert_eq!(handles.flag_ptrs(), &flg);
        assert_eq!(handles.peer_staging_addr(7), Some(0x800));
        assert_eq!(handles.peer_staging_addr(8), None);
        assert_eq!(handles.peer_flag_addr(8), None);
        assert!(handles.set_rank_handle(8, 0x1, 0x1).is_err());
    }

    #[test]
    fn silicon_probe_self_bounds_and_pattern_uniqueness() {
        assert!(probe_p2p_silicon_rw(0, 0).unwrap());
        assert!(probe_p2p_silicon_rw(usize::MAX, 0).is_err());
        assert!(probe_p2p_silicon_rw(0, usize::MAX).is_err());

        let rt = CudaRuntime::new_mock(4, DEFAULT_MOCK_T10_MEM_BYTES);
        assert!(probe_p2p_silicon_rw_with_runtime(&rt, 0, 1).unwrap());
        assert!(probe_p2p_silicon_rw_with_runtime(&rt, 0, 99).is_err());

        let p01 = build_silicon_probe_pattern(0, 1);
        let p10 = build_silicon_probe_pattern(1, 0);
        assert_ne!(p01, p10);
        assert!(p01.iter().all(|&w| w != 0 && w != u64::MAX && w != SILICON_PROBE_POISON_WORD));
    }

    #[test]
    fn sysfs_pcie_topology_8gpu_4switchtec_full_mesh_dual_rc_and_degraded_non_p2p() {
        // 1. 8-GPU 4-Switchtec full-mesh: all 8x8 pairs have P2P=true, yet each adjacent pair
        //    shares its own Switchtec 4052 upstream bridge -> MUST infer pix=2 (not 4!).
        let full_mesh = vec![vec![true; 8]; 8];
        let switchtec_paths: Vec<Option<PathBuf>> = vec![
            Some(PathBuf::from("/sys/devices/pci0000:17/0000:17:02.0/0000:18:00.0/0000:19:00.0/0000:1a:00.0")),
            Some(PathBuf::from("/sys/devices/pci0000:17/0000:17:02.0/0000:18:00.0/0000:19:01.0/0000:1b:00.0")),
            Some(PathBuf::from("/sys/devices/pci0000:17/0000:17:03.0/0000:1c:00.0/0000:1d:00.0/0000:1e:00.0")),
            Some(PathBuf::from("/sys/devices/pci0000:17/0000:17:03.0/0000:1c:00.0/0000:1d:01.0/0000:1f:00.0")),
            Some(PathBuf::from("/sys/devices/pci0000:85/0000:85:02.0/0000:86:00.0/0000:87:00.0/0000:88:00.0")),
            Some(PathBuf::from("/sys/devices/pci0000:85/0000:85:02.0/0000:86:00.0/0000:87:01.0/0000:89:00.0")),
            Some(PathBuf::from("/sys/devices/pci0000:85/0000:85:03.0/0000:8a:00.0/0000:8b:00.0/0000:8c:00.0")),
            Some(PathBuf::from("/sys/devices/pci0000:85/0000:85:03.0/0000:8a:00.0/0000:8b:01.0/0000:8d:00.0")),
        ];
        assert_eq!(
            infer_pix_group_size_from_pci_paths(8, &switchtec_paths, &full_mesh),
            Some(2)
        );
        let topo_sw = P2pTopologyMatrix::switchtec_t10_mock(8);
        assert_eq!(topo_sw.pix_group_size(), 2);
        assert!(topo_sw.all_pairs_connected());
        assert!(topo_sw.intra_pix_dcp_connected(2));
        assert!(!topo_sw.intra_pix_dcp_connected(4));

        // Verify `with_pix_group_size` preserves `silicon_verified`!
        let rt = CudaRuntime::new_mock(8, DEFAULT_MOCK_T10_MEM_BYTES);
        let probed8 = P2pTopologyMatrix::probe(&rt, &[0, 1, 2, 3, 4, 5, 6, 7]).unwrap();
        assert!(probed8.is_silicon_verified(0, 1));
        assert!(probed8.is_silicon_verified(0, 7));
        let overridden = probed8.with_pix_group_size(2);
        assert_eq!(overridden.pix_group_size(), 2);
        assert!(overridden.is_silicon_verified(0, 1));
        assert!(overridden.is_silicon_verified(0, 7));
        assert!(overridden.intra_pix_dcp_connected(2));
        assert!(!overridden.intra_pix_dcp_connected(4));

        // 2. 8-GPU Dual-RC ([0..4] | [4..8]) with intra-RC P2P OK, cross-RC blocked:
        let mut dual_rc_access = vec![vec![false; 8]; 8];
        for i in 0..8 {
            for j in 0..8 {
                dual_rc_access[i][j] = i / 4 == j / 4;
            }
        }
        let dual_rc_paths: Vec<Option<PathBuf>> = vec![
            Some(PathBuf::from("/sys/devices/pci0000:00/0000:00:01.0/0000:01:00.0/0000:02:00.0/0000:03:00.0")),
            Some(PathBuf::from("/sys/devices/pci0000:00/0000:00:01.0/0000:01:00.0/0000:02:01.0/0000:04:00.0")),
            Some(PathBuf::from("/sys/devices/pci0000:00/0000:00:01.0/0000:01:00.0/0000:02:02.0/0000:05:00.0")),
            Some(PathBuf::from("/sys/devices/pci0000:00/0000:00:01.0/0000:01:00.0/0000:02:03.0/0000:06:00.0")),
            Some(PathBuf::from("/sys/devices/pci0000:80/0000:80:01.0/0000:81:00.0/0000:82:00.0/0000:83:00.0")),
            Some(PathBuf::from("/sys/devices/pci0000:80/0000:80:01.0/0000:81:00.0/0000:82:01.0/0000:84:00.0")),
            Some(PathBuf::from("/sys/devices/pci0000:80/0000:80:01.0/0000:81:00.0/0000:82:02.0/0000:85:00.0")),
            Some(PathBuf::from("/sys/devices/pci0000:80/0000:80:01.0/0000:81:00.0/0000:82:03.0/0000:86:00.0")),
        ];
        assert_eq!(
            infer_pix_group_size_from_pci_paths(8, &dual_rc_paths, &dual_rc_access),
            Some(4)
        );
        let topo_drc = P2pTopologyMatrix::dual_rc_8gpu_mock(false);
        assert_eq!(topo_drc.pix_group_size(), 4);
        assert!(topo_drc.intra_pix_dcp_connected(4));
        assert!(topo_drc.intra_pix_dcp_connected(2));
        assert!(!topo_drc.all_pairs_connected());
        assert!(topo_drc.connectivity_report().needs_nccl_cross_node_fallback);

        // 3. Degraded non-P2P (diagonal-only connectivity):
        let mut non_p2p = vec![vec![false; 8]; 8];
        for (i, row) in non_p2p.iter_mut().enumerate() {
            row[i] = true;
        }
        assert_eq!(
            infer_pix_group_size_from_pci_paths(8, &dual_rc_paths, &non_p2p),
            Some(1)
        );
        assert_eq!(infer_pix_group_size(8, &non_p2p), 1);
        let topo_deg = P2pTopologyMatrix::from_adjacency((0..8).collect(), non_p2p, 1).unwrap();
        assert_eq!(topo_deg.pix_group_size(), 1);
        assert!(topo_deg.intra_pix_dcp_connected(1));
        assert!(!topo_deg.intra_pix_dcp_connected(2));
        assert!(!topo_deg.intra_pix_dcp_connected(4));
        assert!(!topo_deg.all_pairs_connected());
    }

    #[test]
    fn verify_sm_uva_canary_downgrades_on_mismatch_and_error() {
        let rt = CudaRuntime::new_mock(4, DEFAULT_MOCK_T10_MEM_BYTES);
        rt.set_device(2).unwrap();

        // 1. Under MockCpu, `verify_sm_uva_canary_with` returns `true` cleanly without calling closure.
        let mut topo_mock = P2pTopologyMatrix::probe(&rt, &[0, 1, 2, 3]).unwrap();
        let mut called = 0usize;
        assert!(topo_mock.verify_sm_uva_canary_with(&rt, |_ptr, _pat, _stream| {
            called += 1;
            Ok(())
        }));
        assert_eq!(called, 0);
        assert!(!topo_mock.is_downgraded());
        assert!(topo_mock.all_pairs_connected());

        // 2. Full path with valid SM UVA store passes and preserves all links + device context.
        let mut topo_pass = P2pTopologyMatrix::probe(&rt, &[0, 1, 2, 3]).unwrap();
        assert!(topo_pass.verify_sm_uva_canary_inner(&rt, true, |ptr, pat, _stream| {
            unsafe {
                std::ptr::write(ptr, pat);
            }
            Ok(())
        }));
        assert!(!topo_pass.is_downgraded());
        assert!(topo_pass.all_pairs_connected());
        assert_eq!(rt.current_device().unwrap(), 2);

        // 3. Simulated silent PCIe/ACS drop on pair (0, 1) (pattern mismatch) downgrades link!
        let mut topo_fail = P2pTopologyMatrix::probe(&rt, &[0, 1, 2, 3]).unwrap();
        assert!(topo_fail.can_access_peer(0, 1));
        assert!(topo_fail.is_silicon_verified(0, 1));
        let mut pair_idx = 0usize;
        let ok = topo_fail.verify_sm_uva_canary_inner(&rt, true, |ptr, pat, _stream| {
            let cur = pair_idx;
            pair_idx += 1;
            if cur == 0 {
                // First off-diagonal pair is (src=0, dst=1): leave destination zeroed (silent drop).
                Ok(())
            } else if cur == 1 {
                // Second off-diagonal pair is (src=0, dst=2): simulate launch error.
                Err(Sm75Error::Cuda {
                    code: 700,
                    msg: "simulated illegal address on SM UVA store".to_string(),
                })
            } else {
                unsafe {
                    std::ptr::write(ptr, pat);
                }
                Ok(())
            }
        });
        assert!(!ok);
        assert!(topo_fail.is_downgraded());
        assert!(!topo_fail.can_access_peer(0, 1));
        assert!(!topo_fail.is_silicon_verified(0, 1));
        assert!(!topo_fail.can_access_peer(0, 2));
        assert!(!topo_fail.is_silicon_verified(0, 2));
        assert!(topo_fail.can_access_peer(2, 3));
        assert!(topo_fail.is_silicon_verified(2, 3));
        assert!(!topo_fail.all_pairs_connected());
        // Original device context (2) must be restored on exit.
        assert_eq!(rt.current_device().unwrap(), 2);
    }

    #[test]
    fn prefill_p2p_dma_mode_defaults_auto_and_selects_lossless_routes() {
        assert_eq!(P2pDmaMode::parse_env_value(None), P2pDmaMode::Auto);
        assert_eq!(P2pDmaMode::parse_env_value(Some("")), P2pDmaMode::Auto);
        assert_eq!(P2pDmaMode::parse_env_value(Some("auto")), P2pDmaMode::Auto);
        assert_eq!(P2pDmaMode::parse_env_value(Some("AUTO")), P2pDmaMode::Auto);
        assert_eq!(P2pDmaMode::parse_env_value(Some("0")), P2pDmaMode::Disabled);
        assert_eq!(P2pDmaMode::parse_env_value(Some("false")), P2pDmaMode::Disabled);
        assert_eq!(P2pDmaMode::parse_env_value(Some("1")), P2pDmaMode::Enabled);
        assert_eq!(P2pDmaMode::parse_env_value(Some("true")), P2pDmaMode::Enabled);

        let rt = CudaRuntime::new_mock(8, DEFAULT_MOCK_T10_MEM_BYTES);
        let topo4_full = P2pTopologyMatrix::probe(&rt, &[0, 1, 2, 3]).unwrap();
        // Full-mesh TP4 Prefill (>= 4096 elems) -> lossless Direct RS+Push4.
        assert_eq!(
            topo4_full.select_prefill_ar_route(P2pDmaMode::Auto, 8192, true, true, true),
            PrefillCollectiveRoute::Tp4DirectRsPush4
        );
        // Small payloads (< 4096 elems) or explicit "0" -> NCCL FP16.
        assert_eq!(
            topo4_full.select_prefill_ar_route(P2pDmaMode::Auto, 2048, true, true, true),
            PrefillCollectiveRoute::NcclFp16
        );
        assert_eq!(
            topo4_full.select_prefill_ar_route(P2pDmaMode::Disabled, 65536, true, true, true),
            PrefillCollectiveRoute::NcclFp16
        );

        // Dual-RC 8-GPU (non-full-P2P, intra-PIX=4) -> 2-level PIX+NODE AR.
        let topo8_drc = P2pTopologyMatrix::dual_rc_8gpu_mock(false);
        assert_eq!(
            topo8_drc.select_prefill_ar_route(P2pDmaMode::Auto, 65536, true, true, true),
            PrefillCollectiveRoute::HierPixNodeAr {
                intra_group_size: 4
            }
        );
        // Dual-RC 4-GPU (2+2 non-full-P2P) -> 2-level PIX+NODE AR with intra=2.
        let dual_rc_4 = vec![
            vec![true, true, false, false],
            vec![true, true, false, false],
            vec![false, false, true, true],
            vec![false, false, true, true],
        ];
        let topo4_drc = P2pTopologyMatrix::from_adjacency(vec![0, 1, 2, 3], dual_rc_4, 2).unwrap();
        assert_eq!(
            topo4_drc.select_prefill_ar_route(P2pDmaMode::Auto, 65536, true, true, true),
            PrefillCollectiveRoute::HierPixNodeAr {
                intra_group_size: 2
            }
        );
        // When Hier kernel unavailable -> CopyEngineDma, then NcclFp16.
        assert_eq!(
            topo4_drc.select_prefill_ar_route(P2pDmaMode::Auto, 65536, true, false, true),
            PrefillCollectiveRoute::CopyEngineDma
        );
        assert_eq!(
            topo4_drc.select_prefill_ar_route(P2pDmaMode::Auto, 65536, true, false, false),
            PrefillCollectiveRoute::NcclFp16
        );
    }

    #[test]
    fn contract_c001b_route_v2_pcie_switch_detection_and_modes() {
        assert_eq!(P2pDmaMode::parse_env_value(Some("pinned")), P2pDmaMode::Pinned);
        assert_eq!(
            P2pDmaMode::parse_env_value(Some("host_pinned")),
            P2pDmaMode::Pinned
        );
        assert_eq!(P2pDmaMode::parse_env_value(Some("direct")), P2pDmaMode::Direct);
        assert_eq!(P2pDmaMode::Pinned.as_str(), "pinned");
        assert_eq!(P2pDmaMode::Direct.as_str(), "direct");
        assert!(P2pDmaMode::Pinned.is_enabled_or_auto());
        assert!(P2pDmaMode::Direct.is_enabled_or_auto());

        // Single PCIe Switch sharing all 4 GPUs -> `has_pcie_switch_full_mesh == true`.
        let single_switch_4: Vec<Option<PathBuf>> = vec![
            Some(PathBuf::from("/sys/devices/pci0000:00/0000:00:01.0/0000:01:00.0/0000:02:00.0/0000:03:00.0")),
            Some(PathBuf::from("/sys/devices/pci0000:00/0000:00:01.0/0000:01:00.0/0000:02:01.0/0000:04:00.0")),
            Some(PathBuf::from("/sys/devices/pci0000:00/0000:00:01.0/0000:01:00.0/0000:02:02.0/0000:05:00.0")),
            Some(PathBuf::from("/sys/devices/pci0000:00/0000:00:01.0/0000:01:00.0/0000:02:03.0/0000:06:00.0")),
        ];
        assert!(has_pcie_switch_full_mesh_from_paths(&single_switch_4));

        // Xeon i9-10940X 3-RC PHB/NODE topology (ZERO PCIe Switch) -> `false`!
        let xeon_phb_node_4: Vec<Option<PathBuf>> = vec![
            Some(PathBuf::from("/sys/devices/pci0000:16/0000:16:00.0/0000:17:00.0")),
            Some(PathBuf::from("/sys/devices/pci0000:16/0000:16:02.0/0000:18:00.0")),
            Some(PathBuf::from("/sys/devices/pci0000:64/0000:64:00.0/0000:65:00.0")),
            Some(PathBuf::from("/sys/devices/pci0000:b2/0000:b2:00.0/0000:b3:00.0")),
        ];
        assert!(!has_pcie_switch_full_mesh_from_paths(&xeon_phb_node_4));
        // Even same-RC PHB pair without PCIe Switch has `lca_depth == 1 < 2` -> `false`!
        assert!(!has_pcie_switch_full_mesh_from_paths(&xeon_phb_node_4[0..2]));

        // `select_prefill_fp16_ar_route_v2`:
        // 1. Switch full mesh + Auto -> Tp4DirectRsPush4
        assert_eq!(
            select_prefill_fp16_ar_route_v2(
                P2pDmaMode::Auto, 4, 65536, true, true, true, 2, true, true, true, true
            ),
            PrefillCollectiveRoute::Tp4DirectRsPush4
        );
        // 2. Non-switch Xeon PHB/NODE + Auto -> HostPinnedPipe (even when all_pairs_connected=true!)
        assert_eq!(
            select_prefill_fp16_ar_route_v2(
                P2pDmaMode::Auto, 4, 65536, false, true, true, 2, true, true, true, true
            ),
            PrefillCollectiveRoute::HostPinnedPipe
        );
        // 3. Explicit Direct overrides non-switch -> Tp4DirectRsPush4
        assert_eq!(
            select_prefill_fp16_ar_route_v2(
                P2pDmaMode::Direct, 4, 65536, false, true, true, 2, true, true, true, true
            ),
            PrefillCollectiveRoute::Tp4DirectRsPush4
        );
        // 4. Explicit Pinned overrides switch -> HostPinnedPipe
        assert_eq!(
            select_prefill_fp16_ar_route_v2(
                P2pDmaMode::Pinned, 4, 65536, true, true, true, 2, true, true, true, true
            ),
            PrefillCollectiveRoute::HostPinnedPipe
        );
        // 5. Explicit Disabled -> NcclFp16
        assert_eq!(
            select_prefill_fp16_ar_route_v2(
                P2pDmaMode::Disabled, 4, 65536, true, true, true, 2, true, true, true, true
            ),
            PrefillCollectiveRoute::NcclFp16
        );
    }

    #[test]
    fn host_pinned_allreduce_simd_balanced_fp32_accuracy_and_double_buffered_epochs() {
        let rt = CudaRuntime::new_mock(4, DEFAULT_MOCK_T10_MEM_BYTES);
        let elems = 4096 + 13; // includes non-16-aligned tail!
        let state = HostPinnedAllReduceState::get_or_init_for_group(&rt, &[0, 1, 2, 3], elems)
            .unwrap();
        // Verify process-wide cache reuses same Arc for same device_ids.
        let state2 =
            HostPinnedAllReduceState::get_or_init_for_group(&rt, &[0, 1, 2, 3], elems).unwrap();
        assert!(Arc::ptr_eq(&state, &state2));

        let inputs_per_rank: Vec<Vec<u16>> = (0..4)
            .map(|r| {
                (0..elems)
                    .map(|i| {
                        let base = (((i % 37) as f32) - 18.0) * 0.125 + (r as f32) * 0.375;
                        f32_to_f16_bits_rne(base)
                    })
                    .collect()
            })
            .collect();
        let expected: Vec<u16> = (0..elems)
            .map(|i| {
                let s01 = f16_bits_to_f32_exact(inputs_per_rank[0][i])
                    + f16_bits_to_f32_exact(inputs_per_rank[1][i]);
                let s23 = f16_bits_to_f32_exact(inputs_per_rank[2][i])
                    + f16_bits_to_f32_exact(inputs_per_rank[3][i]);
                f32_to_f16_bits_rne(s01 + s23)
            })
            .collect();

        // Run 6 consecutive ping-pong overlapping epochs across 4 threads!
        std::thread::scope(|s| {
            for r in 0..4usize {
                let st = Arc::clone(&state);
                let rt_r = Arc::clone(&rt);
                let in_r = &inputs_per_rank[r];
                let exp = &expected;
                s.spawn(move || {
                    let stream = rt_r.create_stream().unwrap();
                    let mut out_a = vec![0u16; elems];
                    let mut out_b = vec![0u16; elems];
                    unsafe {
                        // Interleave slot 1 & slot 0 back-to-back (2 epochs in flight at once).
                        for _round in 0..3 {
                            let ep_a = st
                                .begin_d2h(r, in_r.as_ptr() as *const c_void, elems, &stream)
                                .unwrap();
                            let ep_b = st
                                .begin_d2h(r, in_r.as_ptr() as *const c_void, elems, &stream)
                                .unwrap();
                            st.finish_reduce_and_h2d(
                                r,
                                out_a.as_mut_ptr() as *mut c_void,
                                elems,
                                ep_a,
                                &stream,
                            )
                            .unwrap();
                            st.finish_reduce_and_h2d(
                                r,
                                out_b.as_mut_ptr() as *mut c_void,
                                elems,
                                ep_b,
                                &stream,
                            )
                            .unwrap();
                            assert_eq!(&out_a, exp);
                            assert_eq!(&out_b, exp);
                        }
                    }
                });
            }
        });
    }

    #[test]
    fn host_pinned_dcp_allgather_and_lse_reduce_exact() {
        let rt = CudaRuntime::new_mock(2, DEFAULT_MOCK_T10_MEM_BYTES);
        let dcp_state =
            HostPinnedDcpState::get_or_init_for_group(&rt, &[2, 3], 256, 4, 256).unwrap();
        let num_tokens = 12usize;
        let q_h = 4usize;
        let head_dim = 256usize;
        let total_heads = 2 * q_h;

        let q0: Vec<u16> = (0..num_tokens * q_h * head_dim)
            .map(|i| ((i % 251) + 1) as u16)
            .collect();
        let q1: Vec<u16> = (0..num_tokens * q_h * head_dim)
            .map(|i| ((i % 251) + 1001) as u16)
            .collect();

        let po0: Vec<f32> = (0..num_tokens * total_heads * head_dim)
            .map(|i| ((i % 19) as f32) * 0.25)
            .collect();
        let po1: Vec<f32> = (0..num_tokens * total_heads * head_dim)
            .map(|i| ((i % 23) as f32) * -0.5)
            .collect();
        let lse0: Vec<f32> = (0..num_tokens * total_heads)
            .map(|i| if i % 5 == 0 { f32::NEG_INFINITY } else { 2.0 + (i % 4) as f32 })
            .collect();
        let lse1: Vec<f32> = (0..num_tokens * total_heads)
            .map(|i| 3.0 + (i % 3) as f32)
            .collect();

        std::thread::scope(|s| {
            for r in 0..2usize {
                let st = Arc::clone(&dcp_state);
                let rt_r = Arc::clone(&rt);
                let q_loc = if r == 0 { &q0 } else { &q1 };
                let q_other = if r == 0 { &q1 } else { &q0 };
                let po_loc = if r == 0 { &po0 } else { &po1 };
                let lse_loc = if r == 0 { &lse0 } else { &lse1 };
                let (po0_ref, po1_ref, lse0_ref, lse1_ref) = (&po0, &po1, &lse0, &lse1);
                s.spawn(move || {
                    let stream = rt_r.create_stream().unwrap();
                    let mut q_all = vec![0u16; num_tokens * total_heads * head_dim];
                    let mut merged = vec![0.0f32; num_tokens * q_h * head_dim];
                    unsafe {
                        st.allgather_q_fp16(
                            r,
                            q_loc.as_ptr() as *const c_void,
                            q_all.as_mut_ptr() as *mut c_void,
                            num_tokens,
                            q_h * head_dim,
                            &stream,
                        )
                        .unwrap();
                        for t in 0..num_tokens {
                            let row = q_h * head_dim;
                            let r0_slice = &q_all[t * 2 * row..t * 2 * row + row];
                            let r1_slice = &q_all[t * 2 * row + row..(t + 1) * 2 * row];
                            if r == 0 {
                                assert_eq!(r0_slice, &q_loc[t * row..(t + 1) * row]);
                                assert_eq!(r1_slice, &q_other[t * row..(t + 1) * row]);
                            } else {
                                assert_eq!(r0_slice, &q_other[t * row..(t + 1) * row]);
                                assert_eq!(r1_slice, &q_loc[t * row..(t + 1) * row]);
                            }
                        }

                        st.lse_reduce_f32(
                            r,
                            po_loc.as_ptr(),
                            lse_loc.as_ptr(),
                            merged.as_mut_ptr(),
                            num_tokens,
                            q_h,
                            head_dim,
                            false,
                            &stream,
                        )
                        .unwrap();
                    }
                    for t in 0..num_tokens {
                        for h_loc in 0..q_h {
                            let h_abs = r * q_h + h_loc;
                            let a = lse0_ref[t * total_heads + h_abs];
                            let b = lse1_ref[t * total_heads + h_abs];
                            let m = a.max(b);
                            let e0 = if a.is_finite() { (a - m).exp2() } else { 0.0 };
                            let e1 = if b.is_finite() { (b - m).exp2() } else { 0.0 };
                            let w0 = e0 / (e0 + e1);
                            let w1 = e1 / (e0 + e1);
                            for d in 0..head_dim {
                                let po_idx = (t * total_heads + h_abs) * head_dim + d;
                                let exp = po0_ref[po_idx] * w0 + po1_ref[po_idx] * w1;
                                let got = merged[(t * q_h + h_loc) * head_dim + d];
                                assert!((got - exp).abs() < 1e-4, "mismatch got={got} exp={exp}");
                            }
                        }
                    }
                });
            }
        });
    }

    #[test]
    fn host_pinned_reduce_scatter_and_allgather_exact_tp2_tp4_tp8() {
        for &tp in &[2usize, 4usize, 8usize] {
            let rt = CudaRuntime::new_mock(tp, DEFAULT_MOCK_T10_MEM_BYTES);
            // Distinct device_id keys per TP test so process-wide registry keeps clean entries.
            let dev_base = (tp as i32) * 10;
            let devs: Vec<i32> = (0..tp as i32).map(|r| dev_base + r).collect();
            let shard_elems = 2048usize; // e.g. 1 token x 2048 hidden or 1/tp shard
            let total_elems = shard_elems * tp;
            let state =
                HostPinnedAllReduceState::get_or_init_for_group(&rt, &devs, total_elems).unwrap();

            let inputs: Vec<Vec<u16>> = (0..tp)
                .map(|r| {
                    (0..total_elems)
                        .map(|i| {
                            let v = (((i % 29) as f32) - 14.0) * 0.125 + (r as f32) * 0.25;
                            f32_to_f16_bits_rne(v)
                        })
                        .collect()
                })
                .collect();

            // Exact balanced FP32 sum reference matching TP2/TP4/TP8 tree order.
            let expected_full: Vec<u16> = (0..total_elems)
                .map(|i| {
                    let v: Vec<f32> = (0..tp).map(|r| f16_bits_to_f32_exact(inputs[r][i])).collect();
                    let sum = match tp {
                        2 => v[0] + v[1],
                        4 => (v[0] + v[1]) + (v[2] + v[3]),
                        8 => ((v[0] + v[1]) + (v[2] + v[3])) + ((v[4] + v[5]) + (v[6] + v[7])),
                        _ => unreachable!(),
                    };
                    f32_to_f16_bits_rne(sum)
                })
                .collect();

            // Test 3 rounds of interleaved double-buffered RS(A/B) + AG(A/B) simultaneously!
            std::thread::scope(|s| {
                for r in 0..tp {
                    let st = Arc::clone(&state);
                    let rt_r = Arc::clone(&rt);
                    let in_r = &inputs[r];
                    let exp = &expected_full;
                    s.spawn(move || {
                        let stream = rt_r.create_stream().unwrap();
                        let mut rs_a = vec![0u16; shard_elems];
                        let mut rs_b = vec![0u16; shard_elems];
                        let mut ag_a = vec![0u16; total_elems];
                        let mut ag_b = vec![0u16; total_elems];
                        let exp_shard = &exp[r * shard_elems..(r + 1) * shard_elems];
                        unsafe {
                            for _round in 0..3 {
                                // 2 in-flight RS epochs (slots 1 and 0) + 2 in-flight AG epochs!
                                let ep_rs_a = st
                                    .begin_d2h(r, in_r.as_ptr() as *const c_void, total_elems, &stream)
                                    .unwrap();
                                let ep_rs_b = st
                                    .begin_d2h(r, in_r.as_ptr() as *const c_void, total_elems, &stream)
                                    .unwrap();
                                st.finish_reduce_scatter_h2d(
                                    r,
                                    rs_a.as_mut_ptr() as *mut c_void,
                                    shard_elems,
                                    ep_rs_a,
                                    &stream,
                                )
                                .unwrap();
                                assert_eq!(&rs_a[..], exp_shard);
                                let ep_ag_a = st
                                    .begin_allgather_d2h(
                                        r,
                                        rs_a.as_ptr() as *const c_void,
                                        shard_elems,
                                        &stream,
                                    )
                                    .unwrap();
                                st.finish_reduce_scatter_h2d(
                                    r,
                                    rs_b.as_mut_ptr() as *mut c_void,
                                    shard_elems,
                                    ep_rs_b,
                                    &stream,
                                )
                                .unwrap();
                                assert_eq!(&rs_b[..], exp_shard);
                                let ep_ag_b = st
                                    .begin_allgather_d2h(
                                        r,
                                        rs_b.as_ptr() as *const c_void,
                                        shard_elems,
                                        &stream,
                                    )
                                    .unwrap();
                                st.finish_allgather_h2d(
                                    r,
                                    ag_a.as_mut_ptr() as *mut c_void,
                                    shard_elems,
                                    ep_ag_a,
                                    &stream,
                                )
                                .unwrap();
                                st.finish_allgather_h2d(
                                    r,
                                    ag_b.as_mut_ptr() as *mut c_void,
                                    shard_elems,
                                    ep_ag_b,
                                    &stream,
                                )
                                .unwrap();
                                assert_eq!(&ag_a[..], &exp[..]);
                                assert_eq!(&ag_b[..], &exp[..]);
                            }
                        }
                    });
                }
            });
        }
    }

    #[test]
    fn host_pinned_coarse_rs_ag_4slot_wraparound_non_pow2_and_async_worker() {
        assert_eq!(HOST_PINNED_AR_SLOTS, 4);
        assert!(parse_host_comm_async_env(None));
        assert!(parse_host_comm_async_env(Some("1")));
        assert!(!parse_host_comm_async_env(Some("0")));
        assert!(!parse_host_comm_async_env(Some("false")));
        assert!(!parse_host_comm_async_env(Some("off")));

        let rt = CudaRuntime::new_mock(4, DEFAULT_MOCK_T10_MEM_BYTES);
        // Non-power-of-2 & odd/padded shard sizes verifying AVX-512F/AVX2+F16C + scalar tail parity.
        let shard_cases = [17usize, 1003usize, 2048 + 7];
        let max_total = shard_cases.iter().copied().max().unwrap() * 4;
        let devs = [100i32, 101, 102, 103];
        let state =
            HostPinnedAllReduceState::get_or_init_for_group(&rt, &devs, max_total).unwrap();
        assert_eq!(state.ring_slots(), 4);

        for &shard_elems in &shard_cases {
            let total_elems = shard_elems * 4;
            let inputs: Vec<Vec<u16>> = (0..4)
                .map(|r| {
                    (0..total_elems)
                        .map(|i| {
                            let v = (((i % 41) as f32) - 20.0) * 0.125 + (r as f32) * 0.375;
                            f32_to_f16_bits_rne(v)
                        })
                        .collect()
                })
                .collect();
            let expected_full: Vec<u16> = (0..total_elems)
                .map(|i| {
                    let s01 = f16_bits_to_f32_exact(inputs[0][i])
                        + f16_bits_to_f32_exact(inputs[1][i]);
                    let s23 = f16_bits_to_f32_exact(inputs[2][i])
                        + f16_bits_to_f32_exact(inputs[3][i]);
                    f32_to_f16_bits_rne(s01 + s23)
                })
                .collect();

            // 1) 4-slot simultaneous wraparound (5 rounds x 4 in-flight = 20 RS + 20 AG epochs!).
            state.set_coarse_async_enabled(true);
            std::thread::scope(|s| {
                for r in 0..4usize {
                    let st = Arc::clone(&state);
                    let rt_r = Arc::clone(&rt);
                    let in_r = &inputs[r];
                    let exp = &expected_full;
                    s.spawn(move || {
                        let stream = rt_r.create_stream().unwrap();
                        let exp_shard = &exp[r * shard_elems..(r + 1) * shard_elems];
                        let mut rs_bufs = vec![vec![0u16; shard_elems]; 4];
                        let mut ag_bufs = vec![vec![0u16; total_elems]; 4];
                        unsafe {
                            let mut prev_rs_ep: Option<u64> = None;
                            for _round in 0..5usize {
                                let mut rs_eps = [0u64; 4];
                                for k in 0..4usize {
                                    rs_eps[k] = st
                                        .begin_reduce_scatter_coarse_d2h(
                                            r,
                                            in_r.as_ptr() as *const c_void,
                                            shard_elems,
                                            &stream,
                                        )
                                        .unwrap();
                                    if let Some(prev) = prev_rs_ep {
                                        assert_eq!(rs_eps[k], prev + 1);
                                    }
                                    prev_rs_ep = Some(rs_eps[k]);
                                }
                                for k in 0..4usize {
                                    st.finish_reduce_scatter_coarse_h2d(
                                        r,
                                        rs_bufs[k].as_mut_ptr() as *mut c_void,
                                        shard_elems,
                                        rs_eps[k],
                                        &stream,
                                    )
                                    .unwrap();
                                    assert_eq!(&rs_bufs[k][..], exp_shard);
                                }
                                let mut ag_eps = [0u64; 4];
                                for k in 0..4usize {
                                    ag_eps[k] = st
                                        .begin_allgather_coarse_d2h(
                                            r,
                                            rs_bufs[k].as_ptr() as *const c_void,
                                            shard_elems,
                                            &stream,
                                        )
                                        .unwrap();
                                }
                                for k in 0..4usize {
                                    st.finish_allgather_coarse_h2d(
                                        r,
                                        ag_bufs[k].as_mut_ptr() as *mut c_void,
                                        shard_elems,
                                        ag_eps[k],
                                        &stream,
                                    )
                                    .unwrap();
                                    assert_eq!(&ag_bufs[k][..], &exp[..]);
                                }
                            }
                        }
                    });
                }
            });

            // 2) Async `CoarseSp4CommWorker` path with 4-slot wraparound (including concurrent RS+AG)!
            state.set_coarse_async_enabled(true);
            std::thread::scope(|s| {
                for r in 0..4usize {
                    let st = Arc::clone(&state);
                    let rt_r = Arc::clone(&rt);
                    let in_r = &inputs[r];
                    let exp = &expected_full;
                    s.spawn(move || {
                        let stream = rt_r.create_stream().unwrap();
                        let exp_shard = &exp[r * shard_elems..(r + 1) * shard_elems];
                        let mut rs_bufs = vec![vec![0u16; shard_elems]; 4];
                        let mut ag_bufs = vec![vec![0u16; total_elems]; 4];
                        unsafe {
                            for _round in 0..3usize {
                                let mut rs_tickets = Vec::with_capacity(4);
                                for k in 0..4usize {
                                    let t = st
                                        .submit_reduce_scatter_coarse(
                                            r,
                                            in_r.as_ptr() as *const c_void,
                                            rs_bufs[k].as_mut_ptr() as *mut c_void,
                                            shard_elems,
                                            &stream,
                                        )
                                        .unwrap();
                                    assert!(!t.is_sync_completed());
                                    rs_tickets.push(t);
                                }
                                // Wait for RS(0..4) then submit AG(0..4) back-to-back across slots 0..3.
                                for (k, t) in rs_tickets.into_iter().enumerate() {
                                    st.wait_coarse_ticket(t, &stream).unwrap();
                                    assert_eq!(&rs_bufs[k][..], exp_shard);
                                }
                                let mut ag_tickets = Vec::with_capacity(4);
                                for k in 0..4usize {
                                    let t = st
                                        .submit_allgather_coarse(
                                            r,
                                            rs_bufs[k].as_ptr() as *const c_void,
                                            ag_bufs[k].as_mut_ptr() as *mut c_void,
                                            shard_elems,
                                            &stream,
                                        )
                                        .unwrap();
                                    assert!(!t.is_sync_completed());
                                    ag_tickets.push(t);
                                }
                                for (k, t) in ag_tickets.into_iter().enumerate() {
                                    st.wait_coarse_ticket(t, &stream).unwrap();
                                    assert_eq!(&ag_bufs[k][..], &exp[..]);
                                }
                            }
                        }
                    });
                }
            });
        }

        // 3) Synchronous fallback (`SM75_HOST_COMM_ASYNC=0` equivalent).
        state.set_coarse_async_enabled(false);
        let shard_elems = 1003usize;
        let total_elems = shard_elems * 4;
        let inputs: Vec<Vec<u16>> = (0..4)
            .map(|r| {
                (0..total_elems)
                    .map(|i| f32_to_f16_bits_rne(((i % 17) as f32) * 0.25 + (r as f32)))
                    .collect()
            })
            .collect();
        let expected_full: Vec<u16> = (0..total_elems)
            .map(|i| {
                let s01 =
                    f16_bits_to_f32_exact(inputs[0][i]) + f16_bits_to_f32_exact(inputs[1][i]);
                let s23 =
                    f16_bits_to_f32_exact(inputs[2][i]) + f16_bits_to_f32_exact(inputs[3][i]);
                f32_to_f16_bits_rne(s01 + s23)
            })
            .collect();
        std::thread::scope(|s| {
            for r in 0..4usize {
                let st = Arc::clone(&state);
                let rt_r = Arc::clone(&rt);
                let in_r = &inputs[r];
                let exp = &expected_full;
                s.spawn(move || {
                    let stream = rt_r.create_stream().unwrap();
                    let mut rs_out = vec![0u16; shard_elems];
                    let mut ag_out = vec![0u16; total_elems];
                    unsafe {
                        let t_rs = st
                            .submit_reduce_scatter_coarse(
                                r,
                                in_r.as_ptr() as *const c_void,
                                rs_out.as_mut_ptr() as *mut c_void,
                                shard_elems,
                                &stream,
                            )
                            .unwrap();
                        assert!(t_rs.is_sync_completed());
                        st.wait_coarse_ticket(t_rs, &stream).unwrap();
                        assert_eq!(&rs_out[..], &exp[r * shard_elems..(r + 1) * shard_elems]);

                        let t_ag = st
                            .submit_allgather_coarse(
                                r,
                                rs_out.as_ptr() as *const c_void,
                                ag_out.as_mut_ptr() as *mut c_void,
                                shard_elems,
                                &stream,
                            )
                            .unwrap();
                        assert!(t_ag.is_sync_completed());
                        st.wait_coarse_ticket(t_ag, &stream).unwrap();
                        assert_eq!(&ag_out[..], &exp[..]);
                    }
                });
            }
        });
    }

    #[test]
    fn host_pinned_mixed_legacy_and_async_coarse_wraps_ring_safely() {
        let rt = CudaRuntime::new_mock(4, DEFAULT_MOCK_T10_MEM_BYTES);
        let shard_elems = 519usize; // non-power-of-2, non-16-aligned shard size
        let total_elems = shard_elems * 4;
        let devs = [120i32, 121, 122, 123];
        let state =
            HostPinnedAllReduceState::get_or_init_for_group(&rt, &devs, total_elems).unwrap();
        state.set_coarse_async_enabled(true);

        // 12 steps (> 8 epochs = 3 full wraps of the 4-slot ring). With gcd(3, 4) == 1, every
        // ring slot cycles through legacy AR/AG, async coarse RS/AG, and sync coarse RS + async AG.
        let steps = 12usize;
        let inputs_per_step: Vec<Vec<Vec<u16>>> = (0..steps)
            .map(|step| {
                (0..4)
                    .map(|r| {
                        (0..total_elems)
                            .map(|i| {
                                let v = (((i + step * 7) % 31) as f32 - 15.0) * 0.125
                                    + (r as f32) * 0.25;
                                f32_to_f16_bits_rne(v)
                            })
                            .collect()
                    })
                    .collect()
            })
            .collect();
        let expected_per_step: Vec<Vec<u16>> = (0..steps)
            .map(|step| {
                (0..total_elems)
                    .map(|i| {
                        let s01 = f16_bits_to_f32_exact(inputs_per_step[step][0][i])
                            + f16_bits_to_f32_exact(inputs_per_step[step][1][i]);
                        let s23 = f16_bits_to_f32_exact(inputs_per_step[step][2][i])
                            + f16_bits_to_f32_exact(inputs_per_step[step][3][i]);
                        f32_to_f16_bits_rne(s01 + s23)
                    })
                    .collect()
            })
            .collect();

        std::thread::scope(|s| {
            for r in 0..4usize {
                let st = Arc::clone(&state);
                let rt_r = Arc::clone(&rt);
                let all_in = &inputs_per_step;
                let all_exp = &expected_per_step;
                s.spawn(move || {
                    let stream = rt_r.create_stream().unwrap();
                    let mut ar_out = vec![0u16; total_elems];
                    let mut rs_out = vec![0u16; shard_elems];
                    let mut ag_out = vec![0u16; total_elems];
                    unsafe {
                        for step in 0..steps {
                            let in_r = &all_in[step][r];
                            let exp = &all_exp[step];
                            let exp_shard = &exp[r * shard_elems..(r + 1) * shard_elems];
                            match step % 3 {
                                0 => {
                                    // Legacy full-token AR + legacy AG on shared 4-slot ring.
                                    let ep_ar = st
                                        .begin_d2h(
                                            r,
                                            in_r.as_ptr() as *const c_void,
                                            total_elems,
                                            &stream,
                                        )
                                        .unwrap();
                                    st.finish_reduce_and_h2d(
                                        r,
                                        ar_out.as_mut_ptr() as *mut c_void,
                                        total_elems,
                                        ep_ar,
                                        &stream,
                                    )
                                    .unwrap();
                                    assert_eq!(&ar_out[..], &exp[..], "legacy AR step={step} r={r}");

                                    let ep_ag = st
                                        .begin_allgather_d2h(
                                            r,
                                            ar_out[r * shard_elems..(r + 1) * shard_elems].as_ptr()
                                                as *const c_void,
                                            shard_elems,
                                            &stream,
                                        )
                                        .unwrap();
                                    st.finish_allgather_h2d(
                                        r,
                                        ag_out.as_mut_ptr() as *mut c_void,
                                        shard_elems,
                                        ep_ag,
                                        &stream,
                                    )
                                    .unwrap();
                                    assert_eq!(&ag_out[..], &exp[..], "legacy AG step={step} r={r}");
                                }
                                1 => {
                                    // Async coarse RS + async coarse AG.
                                    let t_rs = st
                                        .submit_reduce_scatter_coarse(
                                            r,
                                            in_r.as_ptr() as *const c_void,
                                            rs_out.as_mut_ptr() as *mut c_void,
                                            shard_elems,
                                            &stream,
                                        )
                                        .unwrap();
                                    assert!(!t_rs.is_sync_completed());
                                    st.wait_coarse_ticket(t_rs, &stream).unwrap();
                                    assert_eq!(&rs_out[..], exp_shard, "async RS step={step} r={r}");

                                    let t_ag = st
                                        .submit_allgather_coarse(
                                            r,
                                            rs_out.as_ptr() as *const c_void,
                                            ag_out.as_mut_ptr() as *mut c_void,
                                            shard_elems,
                                            &stream,
                                        )
                                        .unwrap();
                                    assert!(!t_ag.is_sync_completed());
                                    st.wait_coarse_ticket(t_ag, &stream).unwrap();
                                    assert_eq!(&ag_out[..], &exp[..], "async AG step={step} r={r}");
                                }
                                _ => {
                                    // Sync coarse RS + async coarse AG (mixed sync/async on same wrap).
                                    let ep_rs = st
                                        .begin_reduce_scatter_coarse_d2h(
                                            r,
                                            in_r.as_ptr() as *const c_void,
                                            shard_elems,
                                            &stream,
                                        )
                                        .unwrap();
                                    st.finish_reduce_scatter_coarse_h2d(
                                        r,
                                        rs_out.as_mut_ptr() as *mut c_void,
                                        shard_elems,
                                        ep_rs,
                                        &stream,
                                    )
                                    .unwrap();
                                    assert_eq!(&rs_out[..], exp_shard, "sync RS step={step} r={r}");

                                    let t_ag = st
                                        .submit_allgather_coarse(
                                            r,
                                            rs_out.as_ptr() as *const c_void,
                                            ag_out.as_mut_ptr() as *mut c_void,
                                            shard_elems,
                                            &stream,
                                        )
                                        .unwrap();
                                    st.wait_coarse_ticket(t_ag, &stream).unwrap();
                                    assert_eq!(&ag_out[..], &exp[..], "mixed AG step={step} r={r}");
                                }
                            }
                        }
                    }
                });
            }
        });
    }

    #[test]
    fn fast_event_sync_event_handles_mock_cuda_cleanly() {
        assert_eq!(FAST_EVENT_SYNC_SPINS, 32_768);
        assert_eq!(FAST_WORKER_HANDOFF_SPINS, 16_384);
        let rt = CudaRuntime::new_mock(1, DEFAULT_MOCK_T10_MEM_BYTES);
        let stream = rt.create_stream().unwrap();
        let ev = rt.create_event().unwrap();
        ev.record(&stream).unwrap();
        fast_event_sync_event(&ev).unwrap();
    }

    #[test]
    fn c202_prefill_ar_route_env_parsing_and_timing_selection() {
        assert_eq!(PrefillArRoute::parse_env_value(None), PrefillArRoute::Auto);
        assert_eq!(PrefillArRoute::parse_env_value(Some("")), PrefillArRoute::Auto);
        assert_eq!(PrefillArRoute::parse_env_value(Some("auto")), PrefillArRoute::Auto);
        assert_eq!(
            PrefillArRoute::parse_env_value(Some("direct_p2p")),
            PrefillArRoute::DirectP2pButterfly
        );
        assert_eq!(
            PrefillArRoute::parse_env_value(Some("DIRECT_P2P")),
            PrefillArRoute::DirectP2pButterfly
        );
        assert_eq!(
            PrefillArRoute::parse_env_value(Some("hier_p2p")),
            PrefillArRoute::HierP2pHostPinned
        );
        assert_eq!(
            PrefillArRoute::parse_env_value(Some("host_pinned_async")),
            PrefillArRoute::HostPinnedAsyncCoarse
        );
        assert_eq!(PrefillArRoute::Auto.as_str(), "auto");
        assert_eq!(PrefillArRoute::DirectP2pButterfly.as_str(), "direct_p2p");
        assert_eq!(PrefillArRoute::HierP2pHostPinned.as_str(), "hier_p2p");
        assert_eq!(
            PrefillArRoute::HostPinnedAsyncCoarse.as_str(),
            "host_pinned_async"
        );

        assert_eq!(parse_async_coarse_ar_chunks_env(None), 2);
        assert_eq!(parse_async_coarse_ar_chunks_env(Some("0")), 1);
        assert_eq!(parse_async_coarse_ar_chunks_env(Some("2")), 2);
        assert_eq!(parse_async_coarse_ar_chunks_env(Some("3")), 3);
        assert_eq!(parse_async_coarse_ar_chunks_env(Some("4")), 4);
        assert_eq!(parse_async_coarse_ar_chunks_env(Some("16")), 4);

        // Empirical route selection tests:
        // 1. DirectP2pButterfly strictly fastest (e.g. 4xT10 20.64 GB/s CE-DMA).
        assert_eq!(
            select_best_route_from_timings(Some(580.0), Some(710.0), Some(670.0)),
            PrefillArRoute::DirectP2pButterfly
        );
        // 2. DirectP2pButterfly within 5% of HostPinned -> prefers zero-DDR4 Butterfly.
        assert_eq!(
            select_best_route_from_timings(Some(620.0), Some(690.0), Some(600.0)),
            PrefillArRoute::DirectP2pButterfly
        );
        // 3. PIX-pair + slow cross-RC -> HierP2pHostPinned wins.
        assert_eq!(
            select_best_route_from_timings(Some(840.0), Some(470.0), Some(650.0)),
            PrefillArRoute::HierP2pHostPinned
        );
        // 4. Slow/throttled P2P across all links -> HostPinnedAsyncCoarse wins.
        assert_eq!(
            select_best_route_from_timings(Some(1200.0), Some(950.0), Some(600.0)),
            PrefillArRoute::HostPinnedAsyncCoarse
        );
        // 5. All invalid / None -> safe fallback to HostPinnedAsyncCoarse.
        assert_eq!(
            select_best_route_from_timings(None, Some(f64::NAN), Some(-1.0)),
            PrefillArRoute::HostPinnedAsyncCoarse
        );
    }

    #[test]
    fn c202_probe_best_prefill_ar_route_fallbacks_and_mock_topology() {
        let rt = CudaRuntime::new_mock(8, DEFAULT_MOCK_T10_MEM_BYTES);

        // Unsupported non-power-of-2 world sizes (e.g. 3 GPUs) fall back cleanly to HostPinnedAsyncCoarse.
        assert_eq!(
            probe_best_prefill_ar_route(&rt, &[0, 1, 2], None, PrefillArRoute::Auto),
            PrefillArRoute::HostPinnedAsyncCoarse
        );
        assert_eq!(
            probe_best_prefill_ar_route(
                &rt,
                &[0, 1, 2],
                None,
                PrefillArRoute::DirectP2pButterfly
            ),
            PrefillArRoute::HostPinnedAsyncCoarse
        );
        assert_eq!(
            probe_best_prefill_ar_route(
                &rt,
                &[0, 1, 2],
                None,
                PrefillArRoute::HierP2pHostPinned
            ),
            PrefillArRoute::HostPinnedAsyncCoarse
        );
        // Supported TP=2 and TP=8 now probe/resolve natively!
        assert_eq!(
            probe_best_prefill_ar_route(&rt, &[0, 1], None, PrefillArRoute::Auto),
            PrefillArRoute::DirectP2pButterfly
        );
        assert_eq!(
            probe_best_prefill_ar_route(
                &rt,
                &[0, 1, 2, 3, 4, 5, 6, 7],
                None,
                PrefillArRoute::HierP2pHostPinned
            ),
            PrefillArRoute::HierP2pHostPinned
        );

        // 4-GPU full-mesh P2P mock -> Auto selects DirectP2pButterfly.
        let topo_full = P2pTopologyMatrix::probe(&rt, &[0, 1, 2, 3]).unwrap();
        let det = probe_best_prefill_ar_route_detailed(
            &rt,
            &[0, 1, 2, 3],
            Some(&topo_full),
            PrefillArRoute::Auto,
        );
        assert_eq!(det.selected, PrefillArRoute::DirectP2pButterfly);
        assert!(det.elapsed_ms < 10.0);

        // 4-GPU pair-only P2P mock (0<->1 & 2<->3 only) -> Auto selects HierP2pHostPinned,
        // explicit DirectP2pButterfly safely falls back to HostPinnedAsyncCoarse.
        let pair_only = vec![
            vec![true, true, false, false],
            vec![true, true, false, false],
            vec![false, false, true, true],
            vec![false, false, true, true],
        ];
        let topo_pair =
            P2pTopologyMatrix::from_adjacency(vec![0, 1, 2, 3], pair_only, 2).unwrap();
        assert_eq!(
            probe_best_prefill_ar_route(
                &rt,
                &[0, 1, 2, 3],
                Some(&topo_pair),
                PrefillArRoute::Auto
            ),
            PrefillArRoute::HierP2pHostPinned
        );
        assert_eq!(
            probe_best_prefill_ar_route(
                &rt,
                &[0, 1, 2, 3],
                Some(&topo_pair),
                PrefillArRoute::HierP2pHostPinned
            ),
            PrefillArRoute::HierP2pHostPinned
        );
        assert_eq!(
            probe_best_prefill_ar_route(
                &rt,
                &[0, 1, 2, 3],
                Some(&topo_pair),
                PrefillArRoute::DirectP2pButterfly
            ),
            PrefillArRoute::HostPinnedAsyncCoarse
        );

        // 4-GPU diagonal-only (no P2P) -> everything falls back to HostPinnedAsyncCoarse.
        let mut no_p2p = vec![vec![false; 4]; 4];
        for (i, row) in no_p2p.iter_mut().enumerate() {
            row[i] = true;
        }
        let topo_none = P2pTopologyMatrix::from_adjacency(vec![0, 1, 2, 3], no_p2p, 1).unwrap();
        for req in [
            PrefillArRoute::Auto,
            PrefillArRoute::DirectP2pButterfly,
            PrefillArRoute::HierP2pHostPinned,
            PrefillArRoute::HostPinnedAsyncCoarse,
        ] {
            assert_eq!(
                probe_best_prefill_ar_route(&rt, &[0, 1, 2, 3], Some(&topo_none), req),
                PrefillArRoute::HostPinnedAsyncCoarse
            );
        }
    }

    #[test]
    fn c202_direct_p2p_butterfly_ar_lossless_double_buffered_and_inplace() {
        let rt = CudaRuntime::new_mock(4, DEFAULT_MOCK_T10_MEM_BYTES);
        assert!(
            DirectP2pButterflyArState::get_or_init_for_group(&rt, &[0, 1, 2], 65_536).is_err()
        );

        let devs = [200i32, 201, 202, 203];
        let state =
            DirectP2pButterflyArState::get_or_init_for_group(&rt, &devs, 65_536).unwrap();
        let state2 =
            DirectP2pButterflyArState::get_or_init_for_group(&rt, &devs, 65_536).unwrap();
        assert!(Arc::ptr_eq(&state, &state2));
        assert_eq!(state.world_size(), 4);

        // Cover scalar edge (1), tiny odd (17), unaligned (4096 + 13), and multi-tile (> cap_elems).
        for &elems in &[1usize, 17usize, 4096 + 13, 65_536 + 73] {
            let inputs: Vec<Vec<u16>> = (0..4)
                .map(|r| {
                    (0..elems)
                        .map(|i| {
                            let v = (((i % 37) as f32) - 18.0) * 0.125 + (r as f32) * 0.375;
                            f32_to_f16_bits_rne(v)
                        })
                        .collect()
                })
                .collect();
            let expected: Vec<u16> = (0..elems)
                .map(|i| {
                    let s01 = f32_to_f16_bits_rne(
                        f16_bits_to_f32_exact(inputs[0][i]) + f16_bits_to_f32_exact(inputs[1][i]),
                    );
                    let s23 = f32_to_f16_bits_rne(
                        f16_bits_to_f32_exact(inputs[2][i]) + f16_bits_to_f32_exact(inputs[3][i]),
                    );
                    f32_to_f16_bits_rne(f16_bits_to_f32_exact(s01) + f16_bits_to_f32_exact(s23))
                })
                .collect();

            std::thread::scope(|s| {
                for r in 0..4usize {
                    let st = Arc::clone(&state);
                    let rt_r = Arc::clone(&rt);
                    let in_r = &inputs[r];
                    let exp = &expected;
                    s.spawn(move || {
                        let stream = rt_r.create_stream().unwrap();
                        let mut out_a = vec![0u16; elems];
                        let mut out_b = vec![0u16; elems];
                        let mut inplace = in_r.clone();
                        unsafe {
                            if elems <= st.cap_elems() {
                                // 3 rounds of interleaved double-buffered MB0 (slot 0) + MB1 (slot 1)!
                                for _ in 0..3 {
                                    let t0 = st
                                        .begin_allreduce_slot(
                                            r,
                                            in_r.as_ptr() as *const c_void,
                                            out_a.as_mut_ptr() as *mut c_void,
                                            elems,
                                            0,
                                            &stream,
                                        )
                                        .unwrap();
                                    let t1 = st
                                        .begin_allreduce_slot(
                                            r,
                                            in_r.as_ptr() as *const c_void,
                                            out_b.as_mut_ptr() as *mut c_void,
                                            elems,
                                            1,
                                            &stream,
                                        )
                                        .unwrap();
                                    st.wait_ticket(t0, &stream).unwrap();
                                    st.wait_ticket(t1, &stream).unwrap();
                                    assert_eq!(&out_a, exp);
                                    assert_eq!(&out_b, exp);
                                }
                            }
                            // In-place & tiled convenience wrapper verification.
                            let inplace_ptr = inplace.as_mut_ptr() as *mut c_void;
                            st.allreduce_fp16(
                                r,
                                inplace_ptr as *const c_void,
                                inplace_ptr,
                                elems,
                                &stream,
                            )
                            .unwrap();
                            assert_eq!(&inplace, exp);
                        }
                    });
                }
            });
        }
    }

    #[test]
    fn c202_async_coarse_ar_2mb_worker_chunks_2_to_4_wraparound_and_sync_fallback() {
        let rt = CudaRuntime::new_mock(4, DEFAULT_MOCK_T10_MEM_BYTES);
        let devs = [210i32, 211, 212, 213];
        let elems = 65_536 + 29; // exercises multi-chunk (2..4) path + scalar tail!
        let worker = AsyncCoarseAr2MbWorker::get_or_init_for_group(&rt, &devs, elems).unwrap();
        assert_eq!(worker.world_size(), 4);
        assert_eq!(worker.ring_slots(), ASYNC_COARSE_AR_2MB_SLOTS);

        let inputs: Vec<Vec<u16>> = (0..4)
            .map(|r| {
                (0..elems)
                    .map(|i| {
                        let v = (((i % 31) as f32) - 15.0) * 0.125 + (r as f32) * 0.25;
                        f32_to_f16_bits_rne(v)
                    })
                    .collect()
            })
            .collect();
        let expected: Vec<u16> = (0..elems)
            .map(|i| {
                let s01 = f16_bits_to_f32_exact(inputs[0][i])
                    + f16_bits_to_f32_exact(inputs[1][i]);
                let s23 = f16_bits_to_f32_exact(inputs[2][i])
                    + f16_bits_to_f32_exact(inputs[3][i]);
                f32_to_f16_bits_rne(s01 + s23)
            })
            .collect();

        for &chunks in &[2usize, 3usize, 4usize] {
            worker.set_num_chunks(chunks);
            assert_eq!(worker.num_chunks(), chunks);
            worker.set_async_enabled(true);

            std::thread::scope(|s| {
                for r in 0..4usize {
                    let w = Arc::clone(&worker);
                    let rt_r = Arc::clone(&rt);
                    let in_r = &inputs[r];
                    let exp = &expected;
                    s.spawn(move || {
                        let stream = rt_r.create_stream().unwrap();
                        let mut outs = vec![vec![0u16; elems]; 4];
                        unsafe {
                            // 2 rounds x 4 in-flight slots = 8 epochs (> 4-slot ring wraparound!).
                            for _round in 0..2 {
                                let mut tickets = Vec::with_capacity(4);
                                for k in 0..4 {
                                    let t = w
                                        .submit_allreduce_fp16(
                                            r,
                                            in_r.as_ptr() as *const c_void,
                                            outs[k].as_mut_ptr() as *mut c_void,
                                            elems,
                                            &stream,
                                        )
                                        .unwrap();
                                    assert!(!t.is_sync_completed());
                                    tickets.push(t);
                                }
                                for (k, t) in tickets.into_iter().enumerate() {
                                    w.wait_ticket(t, &stream).unwrap();
                                    assert_eq!(&outs[k], exp);
                                }
                            }
                        }
                    });
                }
            });
        }

        // Sync fallback (`async_enabled = false`).
        worker.set_async_enabled(false);
        std::thread::scope(|s| {
            for r in 0..4usize {
                let w = Arc::clone(&worker);
                let rt_r = Arc::clone(&rt);
                let in_r = &inputs[r];
                let exp = &expected;
                s.spawn(move || {
                    let stream = rt_r.create_stream().unwrap();
                    let mut out = vec![0u16; elems];
                    unsafe {
                        let t = w
                            .submit_allreduce_fp16(
                                r,
                                in_r.as_ptr() as *const c_void,
                                out.as_mut_ptr() as *mut c_void,
                                elems,
                                &stream,
                            )
                            .unwrap();
                        assert!(t.is_sync_completed());
                        w.wait_ticket(t, &stream).unwrap();
                        assert_eq!(&out, exp);
                    }
                });
            }
        });
    }

    #[test]
    fn c202_hier_pair_p2p_host_pinned_lossless_async_and_sync_double_buffered() {
        let rt = CudaRuntime::new_mock(4, DEFAULT_MOCK_T10_MEM_BYTES);
        assert!(
            HierPairP2pHostPinnedState::get_or_init_for_group(&rt, &[0, 1, 2], 65_536).is_err()
        );

        let devs = [220i32, 221, 222, 223];
        let state = HierPairP2pHostPinnedState::get_or_init_for_group(&rt, &devs, 65_536).unwrap();

        for &elems in &[1usize, 17usize, 4096 + 13] {
            let inputs: Vec<Vec<u16>> = (0..4)
                .map(|r| {
                    (0..elems)
                        .map(|i| {
                            let v = (((i % 29) as f32) - 14.0) * 0.125 + (r as f32) * 0.5;
                            f32_to_f16_bits_rne(v)
                        })
                        .collect()
                })
                .collect();
            let expected: Vec<u16> = (0..elems)
                .map(|i| {
                    let s01 = f32_to_f16_bits_rne(
                        f16_bits_to_f32_exact(inputs[0][i]) + f16_bits_to_f32_exact(inputs[1][i]),
                    );
                    let s23 = f32_to_f16_bits_rne(
                        f16_bits_to_f32_exact(inputs[2][i]) + f16_bits_to_f32_exact(inputs[3][i]),
                    );
                    f32_to_f16_bits_rne(f16_bits_to_f32_exact(s01) + f16_bits_to_f32_exact(s23))
                })
                .collect();

            for &async_on in &[true, false] {
                state.set_async_enabled(async_on);
                std::thread::scope(|s| {
                    for r in 0..4usize {
                        let st = Arc::clone(&state);
                        let rt_r = Arc::clone(&rt);
                        let in_r = &inputs[r];
                        let exp = &expected;
                        s.spawn(move || {
                            let stream = rt_r.create_stream().unwrap();
                            let mut out_a = vec![0u16; elems];
                            let mut out_b = vec![0u16; elems];
                            let mut inplace = in_r.clone();
                            unsafe {
                                for _ in 0..3 {
                                    let t0 = st
                                        .submit_allreduce_fp16_slot(
                                            r,
                                            in_r.as_ptr() as *const c_void,
                                            out_a.as_mut_ptr() as *mut c_void,
                                            elems,
                                            0,
                                            &stream,
                                        )
                                        .unwrap();
                                    let t1 = st
                                        .submit_allreduce_fp16_slot(
                                            r,
                                            in_r.as_ptr() as *const c_void,
                                            out_b.as_mut_ptr() as *mut c_void,
                                            elems,
                                            1,
                                            &stream,
                                        )
                                        .unwrap();
                                    assert_eq!(t0.is_sync_completed(), !async_on);
                                    assert_eq!(t1.is_sync_completed(), !async_on);
                                    st.wait_ticket(t0, &stream).unwrap();
                                    st.wait_ticket(t1, &stream).unwrap();
                                    assert_eq!(&out_a, exp);
                                    assert_eq!(&out_b, exp);
                                }
                                let inplace_ptr = inplace.as_mut_ptr() as *mut c_void;
                                st.allreduce_fp16(
                                    r,
                                    inplace_ptr as *const c_void,
                                    inplace_ptr,
                                    elems,
                                    &stream,
                                )
                                .unwrap();
                                assert_eq!(&inplace, exp);
                            }
                        });
                    }
                });
            }
        }
    }

    #[test]
    fn c202_dcp2_peer_ce_stage_chunk6144_gated_and_ungated_exact() {
        assert_eq!(Dcp2PeerCeStage::CHUNK_TOKENS, 6144);
        assert_eq!(Dcp2PeerCeStage::SLOTS, 2);

        let rt = CudaRuntime::new_mock(2, DEFAULT_MOCK_T10_MEM_BYTES);
        assert!(Dcp2PeerCeStage::get_or_init_for_group(&rt, &[0], 8, 256).is_err());

        let total_dcp_heads = 8usize;
        let q_h = 4usize;
        let head_dim = 32usize;
        let chunk_tokens = 32usize;
        let num_queries = 80usize; // 3 chunks (32 + 32 + 16) -> exercises double-buffer wraparound!
        let devs = [230i32, 231];
        let stage = Dcp2PeerCeStage::get_or_init_with_chunk_tokens(
            &rt,
            &devs,
            total_dcp_heads,
            head_dim,
            chunk_tokens,
        )
        .unwrap();

        let o0: Vec<u16> = (0..num_queries * total_dcp_heads * head_dim)
            .map(|i| f32_to_f16_bits_rne((((i % 23) as f32) - 11.0) * 0.125))
            .collect();
        let o1: Vec<u16> = (0..num_queries * total_dcp_heads * head_dim)
            .map(|i| f32_to_f16_bits_rne((((i % 19) as f32) - 9.0) * 0.25))
            .collect();
        let mut lse0 = vec![0.0f32; num_queries * total_dcp_heads * 2];
        let mut lse1 = vec![0.0f32; num_queries * total_dcp_heads * 2];
        for idx in 0..(num_queries * total_dcp_heads) {
            match idx % 7 {
                0 => {
                    // Rank 0 empty KV, rank 1 valid.
                    lse0[idx * 2] = f32::NEG_INFINITY;
                    lse0[idx * 2 + 1] = 0.0;
                    lse1[idx * 2] = 2.5;
                    lse1[idx * 2 + 1] = 1.75;
                }
                1 => {
                    // Rank 0 valid, rank 1 empty KV.
                    lse0[idx * 2] = 1.25;
                    lse0[idx * 2 + 1] = 3.0;
                    lse1[idx * 2] = -1.0e38;
                    lse1[idx * 2 + 1] = 0.0;
                }
                2 => {
                    // Both empty KV -> output must be 0.
                    lse0[idx * 2] = f32::NEG_INFINITY;
                    lse0[idx * 2 + 1] = 0.0;
                    lse1[idx * 2] = f32::NEG_INFINITY;
                    lse1[idx * 2 + 1] = 0.0;
                }
                _ => {
                    lse0[idx * 2] = 1.0 + ((idx % 5) as f32) * 0.5;
                    lse0[idx * 2 + 1] = 1.0 + ((idx % 3) as f32) * 0.5;
                    lse1[idx * 2] = 1.5 + ((idx % 4) as f32) * 0.5;
                    lse1[idx * 2 + 1] = 0.75 + ((idx % 6) as f32) * 0.25;
                }
            }
        }
        let gates: Vec<Vec<u16>> = (0..2)
            .map(|r| {
                (0..num_queries * q_h * head_dim)
                    .map(|i| f32_to_f16_bits_rne((((i + r * 7) % 17) as f32 - 8.0) * 0.25))
                    .collect()
            })
            .collect();

        for &use_gate in &[true, false] {
            std::thread::scope(|s| {
                for r in 0..2usize {
                    let st = Arc::clone(&stage);
                    let rt_r = Arc::clone(&rt);
                    let (o_loc, lse_loc) = if r == 0 { (&o0, &lse0) } else { (&o1, &lse1) };
                    let (o0_ref, o1_ref, lse0_ref, lse1_ref) = (&o0, &o1, &lse0, &lse1);
                    let gate_r = &gates[r];
                    s.spawn(move || {
                        let stream = rt_r.create_stream().unwrap();
                        let mut out = vec![0u16; num_queries * q_h * head_dim];
                        unsafe {
                            let gate_ptr = if use_gate {
                                gate_r.as_ptr() as *const c_void
                            } else {
                                std::ptr::null()
                            };
                            st.reduce_fp16_gated(
                                r,
                                o_loc.as_ptr() as *const c_void,
                                lse_loc.as_ptr(),
                                gate_ptr,
                                out.as_mut_ptr() as *mut c_void,
                                num_queries,
                                &stream,
                            )
                            .unwrap();
                        }

                        for row in 0..num_queries {
                            for h_loc in 0..q_h {
                                let h_glob = r * q_h + h_loc;
                                let lo = (row * total_dcp_heads + h_glob) * 2;
                                let (m_l, s_l, m_p, s_p) = if r == 0 {
                                    (lse0_ref[lo], lse0_ref[lo + 1], lse1_ref[lo], lse1_ref[lo + 1])
                                } else {
                                    (lse1_ref[lo], lse1_ref[lo + 1], lse0_ref[lo], lse0_ref[lo + 1])
                                };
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
                                    let ib = (row * total_dcp_heads + h_glob) * head_dim + d;
                                    let ob = (row * q_h + h_loc) * head_dim + d;
                                    let (ol_v, op_v) = if r == 0 {
                                        (
                                            f16_bits_to_f32_exact(o0_ref[ib]),
                                            f16_bits_to_f32_exact(o1_ref[ib]),
                                        )
                                    } else {
                                        (
                                            f16_bits_to_f32_exact(o1_ref[ib]),
                                            f16_bits_to_f32_exact(o0_ref[ib]),
                                        )
                                    };
                                    let mut exp = wl * ol_v + wp * op_v;
                                    if use_gate {
                                        let g = f16_bits_to_f32_exact(gate_r[ob]);
                                        exp /= 1.0 + (-g).exp();
                                    }
                                    let got = f16_bits_to_f32_exact(out[ob]);
                                    assert!(
                                        (got - exp).abs() <= 2e-3,
                                        "DCP2 mismatch r={r} row={row} h={h_loc} d={d} use_gate={use_gate}: got={got} exp={exp}"
                                    );
                                }
                            }
                        }
                    });
                }
            });
        }
    }

    #[test]
    fn c402_dcp2_peer_ce_allgather_q_fp16_layout_chunking_and_epoch_monotonicity() {
        // Gate checks for `Dcp2PeerCeStage::should_enable` (`dcp ∈ {2, 4}`).
        assert!(Dcp2PeerCeStage::should_enable(2, true, false, true));
        assert!(Dcp2PeerCeStage::should_enable(2, false, true, true));
        assert!(!Dcp2PeerCeStage::should_enable(2, false, false, true));
        assert!(!Dcp2PeerCeStage::should_enable(1, true, true, true));
        assert!(Dcp2PeerCeStage::should_enable(4, true, true, true));
        assert!(!Dcp2PeerCeStage::should_enable(3, true, true, true));
        assert!(!Dcp2PeerCeStage::should_enable(8, true, true, true));

        let rt = CudaRuntime::new_mock(2, DEFAULT_MOCK_T10_MEM_BYTES);
        let total_dcp_heads = 8usize;
        let q_h = total_dcp_heads / 2;
        let head_dim = 32usize;
        let chunk_tokens = 32usize;
        let stage = Dcp2PeerCeStage::get_or_init_with_chunk_tokens(
            &rt,
            &[240i32, 241],
            total_dcp_heads,
            head_dim,
            chunk_tokens,
        )
        .unwrap();
        assert!(stage.can_allgather_q_fp16());

        // Validation guards must fail cleanly BEFORE advancing rank_epoch.
        let s_chk = rt.create_stream().unwrap();
        let mut dummy = vec![0u16; q_h * head_dim * 2];
        unsafe {
            assert!(stage
                .allgather_q_fp16(
                    2,
                    dummy.as_ptr() as *const c_void,
                    dummy.as_mut_ptr() as *mut c_void,
                    1,
                    &s_chk,
                )
                .is_err());
            assert!(stage
                .allgather_q_fp16(0, std::ptr::null(), dummy.as_mut_ptr() as *mut c_void, 1, &s_chk)
                .is_err());
            assert!(stage
                .allgather_q_fp16(
                    0,
                    dummy.as_ptr() as *const c_void,
                    dummy.as_mut_ptr() as *mut c_void,
                    1,
                    &s_chk,
                )
                .is_err());
            assert!(stage
                .allgather_q_fp16(0, std::ptr::null(), std::ptr::null_mut(), 0, &s_chk)
                .is_ok());
        }
        assert_eq!(stage.rank_epoch[0].0.load(Ordering::Acquire), 0);
        assert_eq!(stage.rank_epoch[1].0.load(Ordering::Acquire), 0);

        // Exercise 1-shot (<= chunk_tokens), exact boundary (== chunk_tokens), and multi-chunk
        // (> chunk_tokens, 3 chunks wrapping double-buffered slots [0, 1, 0]).
        let mut expected_epoch = 0u64;
        for &num_tokens in &[17usize, 32usize, 80usize] {
            let row_elems = q_h * head_dim;
            let q0: Vec<u16> = (0..num_tokens * row_elems)
                .map(|i| ((i.wrapping_mul(13) + 7) & 0x7FFF) as u16)
                .collect();
            let q1: Vec<u16> = (0..num_tokens * row_elems)
                .map(|i| (((i.wrapping_mul(17) + 1009) & 0x7FFF) | 0x8000) as u16)
                .collect();

            // Cross-check layout bit-for-bit against HostPinnedDcpState::allgather_q_fp16.
            let hp_ref = HostPinnedDcpState::get_or_init_for_group(
                &rt,
                &[240i32, 241],
                128,
                q_h,
                head_dim,
            )
            .unwrap();
            let mut ref_out0 = vec![0u16; num_tokens * total_dcp_heads * head_dim];
            let mut ref_out1 = vec![0u16; num_tokens * total_dcp_heads * head_dim];
            std::thread::scope(|s| {
                let st0 = Arc::clone(&hp_ref);
                let rt0 = Arc::clone(&rt);
                let q0_r = &q0;
                let out0_r = &mut ref_out0;
                s.spawn(move || {
                    let strm = rt0.create_stream().unwrap();
                    unsafe {
                        st0.allgather_q_fp16(
                            0,
                            q0_r.as_ptr() as *const c_void,
                            out0_r.as_mut_ptr() as *mut c_void,
                            num_tokens,
                            row_elems,
                            &strm,
                        )
                        .unwrap();
                    }
                });
                let st1 = Arc::clone(&hp_ref);
                let rt1 = Arc::clone(&rt);
                let q1_r = &q1;
                let out1_r = &mut ref_out1;
                s.spawn(move || {
                    let strm = rt1.create_stream().unwrap();
                    unsafe {
                        st1.allgather_q_fp16(
                            1,
                            q1_r.as_ptr() as *const c_void,
                            out1_r.as_mut_ptr() as *mut c_void,
                            num_tokens,
                            row_elems,
                            &strm,
                        )
                        .unwrap();
                    }
                });
            });
            assert_eq!(ref_out0, ref_out1);

            let prev_push = [
                [
                    stage.push_gate[0][0].epoch.load(Ordering::Acquire),
                    stage.push_gate[0][1].epoch.load(Ordering::Acquire),
                ],
                [
                    stage.push_gate[1][0].epoch.load(Ordering::Acquire),
                    stage.push_gate[1][1].epoch.load(Ordering::Acquire),
                ],
            ];
            let prev_red = [
                [
                    stage.reduce_gate[0][0].epoch.load(Ordering::Acquire),
                    stage.reduce_gate[0][1].epoch.load(Ordering::Acquire),
                ],
                [
                    stage.reduce_gate[1][0].epoch.load(Ordering::Acquire),
                    stage.reduce_gate[1][1].epoch.load(Ordering::Acquire),
                ],
            ];

            std::thread::scope(|s| {
                for r in 0..2usize {
                    let st = Arc::clone(&stage);
                    let rt_r = Arc::clone(&rt);
                    let q_loc = if r == 0 { &q0 } else { &q1 };
                    let q0_ref = &q0;
                    let q1_ref = &q1;
                    let ref_packed = &ref_out0;
                    s.spawn(move || {
                        let stream = rt_r.create_stream().unwrap();
                        let mut packed = vec![0xDEADu16; num_tokens * total_dcp_heads * head_dim];
                        unsafe {
                            st.allgather_q_fp16(
                                r,
                                q_loc.as_ptr() as *const c_void,
                                packed.as_mut_ptr() as *mut c_void,
                                num_tokens,
                                &stream,
                            )
                            .unwrap();
                        }
                        assert_eq!(&packed, ref_packed);
                        for t in 0..num_tokens {
                            let base = t * 2 * row_elems;
                            assert_eq!(
                                &packed[base..base + row_elems],
                                &q0_ref[t * row_elems..(t + 1) * row_elems]
                            );
                            assert_eq!(
                                &packed[base + row_elems..base + 2 * row_elems],
                                &q1_ref[t * row_elems..(t + 1) * row_elems]
                            );
                        }
                    });
                }
            });

            let chunks = num_tokens.div_ceil(chunk_tokens) as u64;
            expected_epoch += chunks;
            for r in 0..2usize {
                assert_eq!(stage.rank_epoch[r].0.load(Ordering::Acquire), expected_epoch);
                for slot in 0..2usize {
                    let cur_push = stage.push_gate[slot][r].epoch.load(Ordering::Acquire);
                    let cur_red = stage.reduce_gate[slot][r].epoch.load(Ordering::Acquire);
                    assert!(cur_push >= prev_push[slot][r]);
                    assert!(cur_red >= prev_red[slot][r]);
                    assert_eq!(cur_push, cur_red);
                }
            }
            assert_eq!(
                stage.push_gate[0][0].epoch.load(Ordering::Acquire)
                    + stage.push_gate[1][0].epoch.load(Ordering::Acquire),
                expected_epoch
            );
        }

        // Verify interleaved `allgather_q_fp16` + `reduce_fp16_gated` shares slot gates cleanly
        // across default `CHUNK_TOKENS = 6144` (both <= 6144 1-shot and > 6144 chunked!).
        let default_stage =
            Dcp2PeerCeStage::get_or_init_for_group(&rt, &[242i32, 243], total_dcp_heads, head_dim)
                .unwrap();
        assert_eq!(default_stage.max_chunk_tokens(), 6144);
        let mut def_ep = 0u64;
        for &toks in &[64usize, 6200usize] {
            let row_elems = q_h * head_dim;
            let q0: Vec<u16> = (0..toks * row_elems)
                .map(|i| ((i % 997) + 1) as u16)
                .collect();
            let q1: Vec<u16> = (0..toks * row_elems)
                .map(|i| ((i % 991) + 2001) as u16)
                .collect();
            let o0 = vec![f32_to_f16_bits_rne(1.5); toks * total_dcp_heads * head_dim];
            let o1 = vec![f32_to_f16_bits_rne(3.5); toks * total_dcp_heads * head_dim];
            let mut lse0 = vec![0.0f32; toks * total_dcp_heads * 2];
            let mut lse1 = vec![0.0f32; toks * total_dcp_heads * 2];
            for idx in 0..(toks * total_dcp_heads) {
                lse0[idx * 2] = 1.0;
                lse0[idx * 2 + 1] = 1.0;
                lse1[idx * 2] = 1.0;
                lse1[idx * 2 + 1] = 1.0;
            }
            std::thread::scope(|s| {
                for r in 0..2usize {
                    let st = Arc::clone(&default_stage);
                    let rt_r = Arc::clone(&rt);
                    let q_loc = if r == 0 { &q0 } else { &q1 };
                    let o_loc = if r == 0 { &o0 } else { &o1 };
                    let lse_loc = if r == 0 { &lse0 } else { &lse1 };
                    let (q0_r, q1_r) = (&q0, &q1);
                    s.spawn(move || {
                        let stream = rt_r.create_stream().unwrap();
                        let mut packed = vec![0u16; toks * total_dcp_heads * head_dim];
                        let mut out_o = vec![0u16; toks * q_h * head_dim];
                        unsafe {
                            st.allgather_q_fp16(
                                r,
                                q_loc.as_ptr() as *const c_void,
                                packed.as_mut_ptr() as *mut c_void,
                                toks,
                                &stream,
                            )
                            .unwrap();
                            st.reduce_fp16_gated(
                                r,
                                o_loc.as_ptr() as *const c_void,
                                lse_loc.as_ptr(),
                                std::ptr::null(),
                                out_o.as_mut_ptr() as *mut c_void,
                                toks,
                                &stream,
                            )
                            .unwrap();
                        }
                        // Spot-check first, chunk-boundary, and last tokens for packed Q layout.
                        for &t in &[0usize, toks / 2, toks - 1] {
                            let base = t * 2 * row_elems;
                            assert_eq!(
                                &packed[base..base + row_elems],
                                &q0_r[t * row_elems..(t + 1) * row_elems]
                            );
                            assert_eq!(
                                &packed[base + row_elems..base + 2 * row_elems],
                                &q1_r[t * row_elems..(t + 1) * row_elems]
                            );
                        }
                        // Equal LSE weights (0.5, 0.5) -> (1.5 + 3.5) / 2 = 2.5.
                        assert!((f16_bits_to_f32_exact(out_o[0]) - 2.5).abs() <= 1e-3);
                        assert!(
                            (f16_bits_to_f32_exact(*out_o.last().unwrap()) - 2.5).abs() <= 1e-3
                        );
                    });
                }
            });
            def_ep += 2 * (toks.div_ceil(Dcp2PeerCeStage::CHUNK_TOKENS) as u64);
            assert_eq!(default_stage.rank_epoch[0].0.load(Ordering::Acquire), def_ep);
            assert_eq!(default_stage.rank_epoch[1].0.load(Ordering::Acquire), def_ep);
        }
    }

    #[test]
    fn c402_all_gather_i32_and_should_enable_helpers_exact() {
        // 1. Topology & should_enable helpers (switch-mesh vs pair-P2P non-switch vs no-P2P).
        let rt4 = CudaRuntime::new_mock(4, DEFAULT_MOCK_T10_MEM_BYTES);
        let pair_only_topo = P2pTopologyMatrix::from_adjacency(
            vec![0, 1, 2, 3],
            vec![
                vec![true, true, false, false],
                vec![true, true, false, false],
                vec![false, false, true, true],
                vec![false, false, true, true],
            ],
            2,
        )
        .unwrap();
        let no_p2p_topo = P2pTopologyMatrix::from_adjacency(
            vec![0, 1, 2, 3],
            vec![
                vec![true, false, false, false],
                vec![false, true, false, false],
                vec![false, false, true, false],
                vec![false, false, false, true],
            ],
            1,
        )
        .unwrap();
        assert!(has_intra_pair_p2p(&rt4, &[0, 1, 2, 3], Some(&pair_only_topo)));
        assert!(!has_intra_pair_p2p(&rt4, &[0, 1, 2, 3], Some(&no_p2p_topo)));
        assert!(!has_intra_pair_p2p(&rt4, &[0], None));

        assert!(HierPairP2pHostPinnedState::should_enable(
            4,
            P2pDmaMode::Auto,
            PrefillArRoute::Auto,
            false,
            true,
            true,
        ));
        assert!(!HierPairP2pHostPinnedState::should_enable(
            4,
            P2pDmaMode::Auto,
            PrefillArRoute::Auto,
            true,
            true,
            true,
        ));
        assert!(!HierPairP2pHostPinnedState::should_enable(
            4,
            P2pDmaMode::Pinned,
            PrefillArRoute::Auto,
            false,
            true,
            true,
        ));
        assert!(HierPairP2pHostPinnedState::should_enable(
            4,
            P2pDmaMode::Auto,
            PrefillArRoute::HierP2pHostPinned,
            true,
            true,
            true,
        ));
        assert!(!HierPairP2pHostPinnedState::should_enable(
            4,
            P2pDmaMode::Disabled,
            PrefillArRoute::HierP2pHostPinned,
            false,
            true,
            true,
        ));
        assert!(should_enable_c202_prefill_ar_v2(
            4,
            P2pDmaMode::Auto,
            PrefillArRoute::Auto,
            false,
            true,
            true,
        ));
        assert!(!should_enable_c202_prefill_ar_v2(
            4,
            P2pDmaMode::Auto,
            PrefillArRoute::Auto,
            false,
            false,
            true,
        ));
        assert!(should_enable_c202_prefill_ar_v2(
            4,
            P2pDmaMode::Auto,
            PrefillArRoute::Auto,
            true,
            true,
            true,
        ));

        let make_i32_shards = |tp: usize, n: usize| -> (Vec<Vec<i32>>, Vec<i32>) {
            let shards: Vec<Vec<i32>> = (0..tp)
                .map(|r| {
                    (0..n)
                        .map(|i| match i {
                            0 => i32::MIN.wrapping_add(r as i32),
                            1 => i32::MAX.wrapping_sub(r as i32),
                            2 => -1 - (r as i32),
                            _ => ((r as i32) * 1_000_003) ^ ((i as i32).wrapping_mul(31) - 17),
                        })
                        .collect()
                })
                .collect();
            let mut expected = Vec::with_capacity(tp * n);
            for sh in &shards {
                expected.extend_from_slice(sh);
            }
            (shards, expected)
        };

        // 2. HostPinnedAllReduceState::all_gather_i32 (1-shot AND multi-tile > 4x ag_cap_shard_elems).
        let hp_st =
            HostPinnedAllReduceState::get_or_init_for_group(&rt4, &[244, 245, 246, 247], 65_536)
                .unwrap();
        let hp_tile_i32 = hp_st.ag_cap_shard_elems() / 2;
        for &async_on in &[true, false] {
            hp_st.set_coarse_async_enabled(async_on);
            for &shard_n in &[513usize, hp_tile_i32 * 4 + 37] {
                let (shards, expected) = make_i32_shards(4, shard_n);
                std::thread::scope(|s| {
                    for r in 0..4usize {
                        let st = Arc::clone(&hp_st);
                        let rt_r = Arc::clone(&rt4);
                        let in_r = &shards[r];
                        let exp = &expected;
                        s.spawn(move || {
                            let stream = rt_r.create_stream().unwrap();
                            let mut out = vec![0i32; 4 * shard_n];
                            unsafe {
                                // Interleave a coarse FP16 AG ticket to verify zero worker race.
                                let fp16_in = vec![(r as u16) + 1; 64];
                                let mut fp16_out = vec![0u16; 256];
                                let tk = st
                                    .submit_allgather_coarse(
                                        r,
                                        fp16_in.as_ptr() as *const c_void,
                                        fp16_out.as_mut_ptr() as *mut c_void,
                                        64,
                                        &stream,
                                    )
                                    .unwrap();
                                st.wait_coarse_ticket(tk, &stream).unwrap();

                                st.all_gather_i32(
                                    r,
                                    in_r.as_ptr(),
                                    out.as_mut_ptr(),
                                    shard_n,
                                    &stream,
                                )
                                .unwrap();
                            }
                            assert_eq!(&out, exp);
                        });
                    }
                });
            }
        }

        // 3. DirectP2pButterflyArState::all_gather_i32 (0 DDR4, 1-shot & multi-tile + AR interleave).
        let bf_st =
            DirectP2pButterflyArState::get_or_init_for_group(&rt4, &[248, 249, 250, 251], 65_536)
                .unwrap();
        for &shard_n in &[513usize, 16_384 * 2 + 19] {
            let (shards, expected) = make_i32_shards(4, shard_n);
            std::thread::scope(|s| {
                for r in 0..4usize {
                    let st = Arc::clone(&bf_st);
                    let rt_r = Arc::clone(&rt4);
                    let in_r = &shards[r];
                    let exp = &expected;
                    s.spawn(move || {
                        let stream = rt_r.create_stream().unwrap();
                        let mut out = vec![0i32; 4 * shard_n];
                        let ar_in = vec![f32_to_f16_bits_rne(1.0); 128];
                        let mut ar_out = vec![0u16; 128];
                        unsafe {
                            st.allreduce_fp16(
                                r,
                                ar_in.as_ptr() as *const c_void,
                                ar_out.as_mut_ptr() as *mut c_void,
                                128,
                                &stream,
                            )
                            .unwrap();
                            st.all_gather_i32(
                                r,
                                in_r.as_ptr(),
                                out.as_mut_ptr(),
                                shard_n,
                                &stream,
                            )
                            .unwrap();
                            st.allreduce_fp16(
                                r,
                                ar_in.as_ptr() as *const c_void,
                                ar_out.as_mut_ptr() as *mut c_void,
                                128,
                                &stream,
                            )
                            .unwrap();
                        }
                        assert_eq!(&out, exp);
                        assert!((f16_bits_to_f32_exact(ar_out[0]) - 4.0).abs() <= 1e-3);
                    });
                }
            });
        }

        // 4. HierPairP2pHostPinnedState::all_gather_i32 (1-shot & multi-tile + async AR interleave).
        let hier_st =
            HierPairP2pHostPinnedState::get_or_init_for_group(&rt4, &[252, 253, 254, 255], 65_536)
                .unwrap();
        for &async_on in &[true, false] {
            hier_st.set_async_enabled(async_on);
            for &shard_n in &[513usize, 16_384 * 2 + 23] {
                let (shards, expected) = make_i32_shards(4, shard_n);
                std::thread::scope(|s| {
                    for r in 0..4usize {
                        let st = Arc::clone(&hier_st);
                        let rt_r = Arc::clone(&rt4);
                        let in_r = &shards[r];
                        let exp = &expected;
                        s.spawn(move || {
                            let stream = rt_r.create_stream().unwrap();
                            let mut out = vec![0i32; 4 * shard_n];
                            let ar_in = vec![f32_to_f16_bits_rne(0.5); 128];
                            let mut ar_out = vec![0u16; 128];
                            unsafe {
                                st.allreduce_fp16(
                                    r,
                                    ar_in.as_ptr() as *const c_void,
                                    ar_out.as_mut_ptr() as *mut c_void,
                                    128,
                                    &stream,
                                )
                                .unwrap();
                                st.all_gather_i32(
                                    r,
                                    in_r.as_ptr(),
                                    out.as_mut_ptr(),
                                    shard_n,
                                    &stream,
                                )
                                .unwrap();
                                st.allreduce_fp16(
                                    r,
                                    ar_in.as_ptr() as *const c_void,
                                    ar_out.as_mut_ptr() as *mut c_void,
                                    128,
                                    &stream,
                                )
                                .unwrap();
                            }
                            assert_eq!(&out, exp);
                            assert!((f16_bits_to_f32_exact(ar_out[0]) - 2.0).abs() <= 1e-3);
                        });
                    }
                });
            }
        }

        // 5. AsyncCoarseAr2MbWorker::all_gather_i32 (1-shot & multi-tile + async AR interleave).
        let ar2mb_st =
            AsyncCoarseAr2MbWorker::get_or_init_for_group(&rt4, &[256, 257, 258, 259], 65_536)
                .unwrap();
        for &shard_n in &[513usize, 32_768 * 2 + 17] {
            let (shards, expected) = make_i32_shards(4, shard_n);
            std::thread::scope(|s| {
                for r in 0..4usize {
                    let st = Arc::clone(&ar2mb_st);
                    let rt_r = Arc::clone(&rt4);
                    let in_r = &shards[r];
                    let exp = &expected;
                    s.spawn(move || {
                        let stream = rt_r.create_stream().unwrap();
                        let mut out = vec![0i32; 4 * shard_n];
                        let ar_in = vec![f32_to_f16_bits_rne(0.25); 128];
                        let mut ar_out = vec![0u16; 128];
                        unsafe {
                            st.allreduce_fp16(
                                r,
                                ar_in.as_ptr() as *const c_void,
                                ar_out.as_mut_ptr() as *mut c_void,
                                128,
                                &stream,
                            )
                            .unwrap();
                            st.all_gather_i32(
                                r,
                                in_r.as_ptr(),
                                out.as_mut_ptr(),
                                shard_n,
                                &stream,
                            )
                            .unwrap();
                            st.allreduce_fp16(
                                r,
                                ar_in.as_ptr() as *const c_void,
                                ar_out.as_mut_ptr() as *mut c_void,
                                128,
                                &stream,
                            )
                            .unwrap();
                        }
                        assert_eq!(&out, exp);
                        assert!((f16_bits_to_f32_exact(ar_out[0]) - 1.0).abs() <= 1e-3);
                    });
                }
            });
        }
    }

    #[test]
    fn c702_prefill_ar_route_policy_nccl_and_tp1_zero_alloc() {
        assert_eq!(
            PrefillArRoutePolicy::parse_env_value(Some("nccl")),
            PrefillArRoutePolicy::NcclFp16
        );
        assert_eq!(
            PrefillArRoutePolicy::from_tuning_str("host_pinned_pipelined"),
            PrefillArRoutePolicy::HostPinnedPipelined
        );
        assert_eq!(
            PrefillArRoutePolicy::from_tuning_str("p2p"),
            PrefillArRoutePolicy::DirectP2pButterfly
        );
        assert_eq!(
            PrefillArRoutePolicy::from_tuning_str("hier_p2p"),
            PrefillArRoutePolicy::HierP2pHostPinned
        );
        assert_eq!(
            PrefillArRoutePolicy::from_tuning_str("host"),
            PrefillArRoutePolicy::HostPinnedAsyncCoarse
        );
        assert_eq!(
            PrefillArRoutePolicy::from_tuning_str("nccl").for_world_size(1),
            PrefillArRoutePolicy::None
        );
        assert!(PrefillArRoute::is_nccl_requested(Some("nccl")));
        assert_eq!(PrefillArRoute::from_tuning_str("nccl"), None);
        assert_eq!(
            PrefillArRoute::from_tuning_str("direct_p2p"),
            Some(PrefillArRoute::DirectP2pButterfly)
        );
        assert_eq!(P2pDmaMode::from_tuning_str("pinned"), P2pDmaMode::Pinned);

        let rt = CudaRuntime::new_mock(4, DEFAULT_MOCK_T10_MEM_BYTES);
        // TP=1 returns zero-alloc None immediately.
        assert_eq!(
            probe_best_prefill_ar_route_policy(&rt, &[0], None, PrefillArRoutePolicy::Auto),
            PrefillArRoutePolicy::None
        );
        // Explicit NCCL never falls back to Auto or C-202 probe!
        assert_eq!(
            probe_best_prefill_ar_route_policy(
                &rt,
                &[0, 1, 2, 3],
                None,
                PrefillArRoutePolicy::NcclFp16
            ),
            PrefillArRoutePolicy::NcclFp16
        );
        assert_eq!(
            select_prefill_fp16_ar_route_with_policy(
                P2pDmaMode::Auto,
                PrefillArRoutePolicy::NcclFp16,
                4,
                65_536,
                true,
                true,
                true,
                4,
                true,
                true,
                true,
                true,
            ),
            PrefillCollectiveRoute::NcclFp16
        );
    }

    #[test]
    fn b7_half_mesh_auto_route_selects_direct_p2p_and_dual_rc_selects_hier() {
        // Issue #20: 4xSwitchtec half-mesh (switch_full_mesh=false, all_pairs_connected=true,
        // dual_root_complex=false) MUST resolve Auto -> DirectP2p (NOT HostPinnedPipe!).
        let half_mesh4 = P2pTopologyMatrix::from_adjacency_with_numa(
            vec![0, 1, 2, 3],
            vec![vec![true; 4]; 4],
            2,
            vec![0; 4],
        )
        .unwrap();
        let half_mesh8 = P2pTopologyMatrix::from_adjacency_with_numa(
            vec![0, 1, 2, 3, 4, 5, 6, 7],
            vec![vec![true; 8]; 8],
            2,
            vec![0; 8],
        )
        .unwrap();
        assert_eq!(
            select_prefill_ar_route_auto(&half_mesh4, false, true),
            PrefillArRoute::DirectP2pButterfly
        );
        assert_eq!(
            select_prefill_ar_route_auto(&half_mesh8, false, true),
            PrefillArRoute::DirectP2pButterfly
        );
        assert_eq!(
            select_prefill_fp16_ar_route_v3(
                P2pDmaMode::Auto,
                4,
                65_536,
                false, // switch_full_mesh
                true,  // all_pairs_connected
                false, // dual_root_complex
                true,  // intra_pix_ok
                2,     // pix_group_size
                true,
                true,
                true,
                true,
            ),
            PrefillCollectiveRoute::Tp4DirectRsPush4
        );
        assert!(should_enable_c202_prefill_ar_v3(
            4,
            P2pDmaMode::Auto,
            PrefillArRoute::Auto,
            false, // switch_full_mesh
            true,  // all_pairs_p2p
            false, // dual_root_complex
            true,  // intra_pair_p2p
            true,  // has_ce_p2p
        ));

        // Dual-root-complex 8-GPU: avoid cross-UPI butterfly P2P in Auto -> HierP2pHostPinned.
        let rt = CudaRuntime::new_mock(8, DEFAULT_MOCK_T10_MEM_BYTES);
        let dual_rc = P2pTopologyMatrix::dual_rc_8gpu_mock(true);
        assert!(dual_rc.is_dual_root_complex());
        assert_eq!(
            select_prefill_ar_route_auto(&dual_rc, false, true),
            PrefillArRoute::HierP2pHostPinned
        );
        assert_eq!(
            probe_best_prefill_ar_route(
                &rt,
                &[0, 1, 2, 3, 4, 5, 6, 7],
                Some(&dual_rc),
                PrefillArRoute::Auto
            ),
            PrefillArRoute::HierP2pHostPinned
        );
        // Single-socket 8-GPU half-mesh: all pairs connected, single NUMA node -> DirectP2pButterfly.
        let single_sock8 = half_mesh8;
        assert!(!single_sock8.is_dual_root_complex());
        assert_eq!(single_sock8.node_group_size(), 8);
        assert_eq!(
            probe_best_prefill_ar_route(
                &rt,
                &[0, 1, 2, 3, 4, 5, 6, 7],
                Some(&single_sock8),
                PrefillArRoute::Auto
            ),
            PrefillArRoute::DirectP2pButterfly
        );
    }

    #[test]
    fn b7_direct_p2p_butterfly_tp2_and_tp8_ar_and_allgather_i32() {
        let rt = CudaRuntime::new_mock(8, DEFAULT_MOCK_T10_MEM_BYTES);

        // TP2 Butterfly AR + all_gather_i32
        let devs2 = [300i32, 301];
        let st2 = DirectP2pButterflyArState::get_or_init_for_group(&rt, &devs2, 65_536).unwrap();
        assert_eq!(st2.world_size(), 2);
        let elems = 1024 + 13;
        let in2: Vec<Vec<u16>> = (0..2)
            .map(|r| {
                (0..elems)
                    .map(|i| f32_to_f16_bits_rne(((i % 19) as f32) * 0.25 + (r as f32) * 0.5))
                    .collect()
            })
            .collect();
        let exp2: Vec<u16> = (0..elems)
            .map(|i| {
                f32_to_f16_bits_rne(
                    f16_bits_to_f32_exact(in2[0][i]) + f16_bits_to_f32_exact(in2[1][i]),
                )
            })
            .collect();
        std::thread::scope(|s| {
            for r in 0..2usize {
                let st = Arc::clone(&st2);
                let rt_c = Arc::clone(&rt);
                let src = &in2[r];
                let exp = &exp2;
                s.spawn(move || {
                    let stream = rt_c.create_stream().unwrap();
                    let mut out = vec![0u16; elems];
                    unsafe {
                        st.allreduce_fp16(
                            r,
                            src.as_ptr() as *const c_void,
                            out.as_mut_ptr() as *mut c_void,
                            elems,
                            &stream,
                        )
                        .unwrap();
                    }
                    assert_eq!(&out, exp);
                });
            }
        });

        // TP8 Butterfly AR + all_gather_i32
        let devs8 = [302i32, 303, 304, 305, 306, 307, 308, 309];
        let st8 = DirectP2pButterflyArState::get_or_init_for_group(&rt, &devs8, 65_536).unwrap();
        assert_eq!(st8.world_size(), 8);
        let in8: Vec<Vec<u16>> = (0..8)
            .map(|r| {
                (0..elems)
                    .map(|i| f32_to_f16_bits_rne(((i % 17) as f32 - 8.0) * 0.125 + (r as f32) * 0.25))
                    .collect()
            })
            .collect();
        let exp8: Vec<u16> = (0..elems)
            .map(|i| {
                let p01 = f32_to_f16_bits_rne(
                    f16_bits_to_f32_exact(in8[0][i]) + f16_bits_to_f32_exact(in8[1][i]),
                );
                let p23 = f32_to_f16_bits_rne(
                    f16_bits_to_f32_exact(in8[2][i]) + f16_bits_to_f32_exact(in8[3][i]),
                );
                let p45 = f32_to_f16_bits_rne(
                    f16_bits_to_f32_exact(in8[4][i]) + f16_bits_to_f32_exact(in8[5][i]),
                );
                let p67 = f32_to_f16_bits_rne(
                    f16_bits_to_f32_exact(in8[6][i]) + f16_bits_to_f32_exact(in8[7][i]),
                );
                let q03 = f32_to_f16_bits_rne(
                    f16_bits_to_f32_exact(p01) + f16_bits_to_f32_exact(p23),
                );
                let q47 = f32_to_f16_bits_rne(
                    f16_bits_to_f32_exact(p45) + f16_bits_to_f32_exact(p67),
                );
                f32_to_f16_bits_rne(f16_bits_to_f32_exact(q03) + f16_bits_to_f32_exact(q47))
            })
            .collect();
        let ag_n = 131usize;
        let shards8: Vec<Vec<i32>> = (0..8)
            .map(|r| (0..ag_n).map(|i| ((r as i32) * 1000) + (i as i32) - 42).collect())
            .collect();
        let exp_ag8: Vec<i32> = shards8.iter().flatten().copied().collect();
        std::thread::scope(|s| {
            for r in 0..8usize {
                let st = Arc::clone(&st8);
                let rt_c = Arc::clone(&rt);
                let src = &in8[r];
                let exp = &exp8;
                let sh = &shards8[r];
                let exp_ag = &exp_ag8;
                s.spawn(move || {
                    let stream = rt_c.create_stream().unwrap();
                    let mut out = vec![0u16; elems];
                    unsafe {
                        st.allreduce_fp16(
                            r,
                            src.as_ptr() as *const c_void,
                            out.as_mut_ptr() as *mut c_void,
                            elems,
                            &stream,
                        )
                        .unwrap();
                    }
                    assert_eq!(&out, exp);

                    let mut ag_out = vec![0i32; 8 * ag_n];
                    unsafe {
                        st.all_gather_i32(r, sh.as_ptr(), ag_out.as_mut_ptr(), ag_n, &stream)
                            .unwrap();
                    }
                    assert_eq!(&ag_out, exp_ag);
                });
            }
        });
    }

    #[test]
    fn b7_hier_pair_p2p_tp2_and_tp8_ar_and_allgather_i32() {
        let rt = CudaRuntime::new_mock(8, DEFAULT_MOCK_T10_MEM_BYTES);
        let devs8 = [310i32, 311, 312, 313, 314, 315, 316, 317];
        let st8 = HierPairP2pHostPinnedState::get_or_init_for_group(&rt, &devs8, 65_536).unwrap();
        assert_eq!(st8.world_size(), 8);

        let elems = 512 + 19;
        let in8: Vec<Vec<u16>> = (0..8)
            .map(|r| {
                (0..elems)
                    .map(|i| f32_to_f16_bits_rne(((i % 13) as f32 - 6.0) * 0.25 + (r as f32) * 0.125))
                    .collect()
            })
            .collect();
        let exp8: Vec<u16> = (0..elems)
            .map(|i| {
                let p01 = f32_to_f16_bits_rne(
                    f16_bits_to_f32_exact(in8[0][i]) + f16_bits_to_f32_exact(in8[1][i]),
                );
                let p23 = f32_to_f16_bits_rne(
                    f16_bits_to_f32_exact(in8[2][i]) + f16_bits_to_f32_exact(in8[3][i]),
                );
                let p45 = f32_to_f16_bits_rne(
                    f16_bits_to_f32_exact(in8[4][i]) + f16_bits_to_f32_exact(in8[5][i]),
                );
                let p67 = f32_to_f16_bits_rne(
                    f16_bits_to_f32_exact(in8[6][i]) + f16_bits_to_f32_exact(in8[7][i]),
                );
                let sum = (f16_bits_to_f32_exact(p01) + f16_bits_to_f32_exact(p23))
                    + (f16_bits_to_f32_exact(p45) + f16_bits_to_f32_exact(p67));
                f32_to_f16_bits_rne(sum)
            })
            .collect();
        let ag_n = 97usize;
        let shards8: Vec<Vec<i32>> = (0..8)
            .map(|r| (0..ag_n).map(|i| ((r as i32) * 777) ^ (i as i32)).collect())
            .collect();
        let exp_ag8: Vec<i32> = shards8.iter().flatten().copied().collect();

        for &async_on in &[true, false] {
            st8.set_async_enabled(async_on);
            std::thread::scope(|s| {
                for r in 0..8usize {
                    let st = Arc::clone(&st8);
                    let rt_c = Arc::clone(&rt);
                    let src = &in8[r];
                    let exp = &exp8;
                    let sh = &shards8[r];
                    let exp_ag = &exp_ag8;
                    s.spawn(move || {
                        let stream = rt_c.create_stream().unwrap();
                        let mut out = vec![0u16; elems];
                        unsafe {
                            st.allreduce_fp16(
                                r,
                                src.as_ptr() as *const c_void,
                                out.as_mut_ptr() as *mut c_void,
                                elems,
                                &stream,
                            )
                            .unwrap();
                        }
                        assert_eq!(&out, exp);

                        let mut ag_out = vec![0i32; 8 * ag_n];
                        unsafe {
                            st.all_gather_i32(r, sh.as_ptr(), ag_out.as_mut_ptr(), ag_n, &stream)
                                .unwrap();
                        }
                        assert_eq!(&ag_out, exp_ag);
                    });
                }
            });
        }
    }

    #[test]
    fn b7_dcp4_peer_ce_stage_allgather_q_and_gated_lse_exact() {
        let rt = CudaRuntime::new_mock(4, DEFAULT_MOCK_T10_MEM_BYTES);
        let total_heads = 16usize;
        let q_h = total_heads / 4;
        let head_dim = 16usize;
        let num_queries = 40usize;
        let stage = Dcp2PeerCeStage::get_or_init_with_chunk_tokens(
            &rt,
            &[320i32, 321, 322, 323],
            total_heads,
            head_dim,
            16,
        )
        .unwrap();
        assert_eq!(stage.dcp_size(), 4);

        // 1. DCP4 Q-head AllGather exact layout.
        let q_locals: Vec<Vec<u16>> = (0..4)
            .map(|r| {
                (0..(num_queries * q_h * head_dim))
                    .map(|idx| ((r as u16) << 12) | ((idx as u16) & 0x0FFF))
                    .collect()
            })
            .collect();
        let mut expected_q = vec![0u16; num_queries * total_heads * head_dim];
        for t in 0..num_queries {
            for r in 0..4 {
                let src_off = t * q_h * head_dim;
                let dst_off = (t * total_heads + r * q_h) * head_dim;
                expected_q[dst_off..dst_off + q_h * head_dim]
                    .copy_from_slice(&q_locals[r][src_off..src_off + q_h * head_dim]);
            }
        }

        // 2. DCP4 gated LSE reduce exact verification against FP64 reference.
        let o_locals: Vec<Vec<u16>> = (0..4)
            .map(|r| {
                (0..(num_queries * total_heads * head_dim))
                    .map(|idx| {
                        let v = ((idx % 11) as f32 - 5.0) * 0.125 + (r as f32) * 0.375;
                        f32_to_f16_bits_rne(v)
                    })
                    .collect()
            })
            .collect();
        let lse_locals: Vec<Vec<f32>> = (0..4)
            .map(|r| {
                let mut v = vec![0.0f32; num_queries * total_heads * 2];
                for row in 0..num_queries {
                    for h in 0..total_heads {
                        let base = (row * total_heads + h) * 2;
                        v[base] = 1.5 + (r as f32) * 0.35 + ((row + h) % 3) as f32 * 0.25;
                        v[base + 1] = 0.8 + (r as f32) * 0.2;
                    }
                }
                v
            })
            .collect();
        let gates: Vec<Vec<u16>> = (0..4)
            .map(|r| {
                (0..(num_queries * q_h * head_dim))
                    .map(|idx| f32_to_f16_bits_rne(((idx + r) % 7) as f32 * 0.25 - 0.75))
                    .collect()
            })
            .collect();

        std::thread::scope(|s| {
            for r in 0..4usize {
                let st = Arc::clone(&stage);
                let rt_c = Arc::clone(&rt);
                let ql = &q_locals[r];
                let exp_q = &expected_q;
                let ol = &o_locals[r];
                let lsel = &lse_locals[r];
                let gl = &gates[r];
                let o_all = &o_locals;
                let lse_all = &lse_locals;
                s.spawn(move || {
                    let stream = rt_c.create_stream().unwrap();
                    let mut packed_q = vec![0u16; num_queries * total_heads * head_dim];
                    unsafe {
                        st.allgather_q_fp16(
                            r,
                            ql.as_ptr() as *const c_void,
                            packed_q.as_mut_ptr() as *mut c_void,
                            num_queries,
                            &stream,
                        )
                        .unwrap();
                    }
                    assert_eq!(&packed_q, exp_q);

                    let mut out_o = vec![0u16; num_queries * q_h * head_dim];
                    unsafe {
                        st.reduce_fp16_gated(
                            r,
                            ol.as_ptr() as *const c_void,
                            lsel.as_ptr(),
                            gl.as_ptr() as *const c_void,
                            out_o.as_mut_ptr() as *mut c_void,
                            num_queries,
                            &stream,
                        )
                        .unwrap();
                    }
                    for row in 0..num_queries {
                        for hl in 0..q_h {
                            let hg = r * q_h + hl;
                            let mut mx = f64::NEG_INFINITY;
                            for p in 0..4 {
                                let m = lse_all[p][(row * total_heads + hg) * 2] as f64;
                                mx = mx.max(m);
                            }
                            let mut w = [0.0f64; 4];
                            let mut dn = 0.0f64;
                            for p in 0..4 {
                                let lo = (row * total_heads + hg) * 2;
                                let m = lse_all[p][lo] as f64;
                                let sv = lse_all[p][lo + 1] as f64;
                                w[p] = sv * (m - mx).exp2();
                                dn += w[p];
                            }
                            for d in 0..head_dim {
                                let ib = (row * total_heads + hg) * head_dim + d;
                                let ob = (row * q_h + hl) * head_dim + d;
                                let mut acc = 0.0f64;
                                for p in 0..4 {
                                    acc += (w[p] / dn) * (f16_bits_to_f32_exact(o_all[p][ib]) as f64);
                                }
                                let gv = f16_bits_to_f32_exact(gl[ob]) as f64;
                                let ref_y = acc / (1.0 + (-gv).exp());
                                let got = f16_bits_to_f32_exact(out_o[ob]) as f64;
                                assert!(
                                    (got - ref_y).abs() < 3e-3,
                                    "dcp4 mismatch r={r} row={row} hl={hl} d={d}: got={got} ref={ref_y}"
                                );
                            }
                        }
                    }
                });
            }
        });
    }

    #[test]
    fn b7_abortable_barrier_and_host_pinned_single_rank_fault_wakeup() {
        // 1. AbortableBarrier wakes blocked peers cleanly without spinning forever.
        let barrier = Arc::new(AbortableBarrier::new(4));
        let b1 = Arc::clone(&barrier);
        let b2 = Arc::clone(&barrier);
        let h1 = thread::spawn(move || b1.wait());
        let h2 = thread::spawn(move || b2.wait());
        thread::sleep(Duration::from_millis(5));
        barrier.abort("rank 0 CUDA illegal memory access");
        assert!(barrier.is_aborted());
        assert!(h1.join().unwrap().is_err());
        assert!(h2.join().unwrap().is_err());
        assert!(barrier.wait().is_err());

        // 2. HostPinnedAllReduceState::abort wakes waiting rank out of finish_reduce_and_h2d.
        let rt = CudaRuntime::new_mock(2, DEFAULT_MOCK_T10_MEM_BYTES);
        let st = HostPinnedAllReduceState::get_or_init_for_group(&rt, &[330, 331], 65_536).unwrap();
        let st_bg = Arc::clone(&st);
        let rt_bg = Arc::clone(&rt);
        let worker = thread::spawn(move || {
            let stream = rt_bg.create_stream().unwrap();
            let inp = vec![0u16; 256];
            let mut out = vec![0u16; 256];
            unsafe {
                let ep = st_bg
                    .begin_d2h(0, inp.as_ptr() as *const c_void, 256, &stream)
                    .unwrap();
                st_bg.finish_reduce_and_h2d(0, out.as_mut_ptr() as *mut c_void, 256, ep, &stream)
            }
        });
        thread::sleep(Duration::from_millis(5));
        st.abort();
        let res = worker.join().unwrap();
        assert!(res.is_err());
        assert!(st.is_aborted());
    }

    #[test]
    fn b7_host_pinned_two_stage_numa_reduction_parity() {
        let rt = CudaRuntime::new_mock(8, DEFAULT_MOCK_T10_MEM_BYTES);
        let devs_dual = [340i32, 341, 342, 343, 344, 345, 346, 347];
        let numa_dual = [0, 0, 0, 0, 1, 1, 1, 1];
        let st_dual = HostPinnedAllReduceState::get_or_init_for_group_with_numa(
            &rt,
            &devs_dual,
            65_536,
            &numa_dual,
        )
        .unwrap();
        assert_eq!(st_dual.num_sockets(), 2);
        assert!(st_dual.uses_two_stage_numa_reduce());

        let elems = 4096 + 32;
        let in8: Vec<Vec<u16>> = (0..8)
            .map(|r| {
                (0..elems)
                    .map(|i| f32_to_f16_bits_rne(((i % 15) as f32 - 7.0) * 0.125 + (r as f32) * 0.25))
                    .collect()
            })
            .collect();
        let expected: Vec<u16> = (0..elems)
            .map(|i| {
                let s0 = f32_to_f16_bits_rne(
                    (f16_bits_to_f32_exact(in8[0][i]) + f16_bits_to_f32_exact(in8[1][i]))
                        + (f16_bits_to_f32_exact(in8[2][i]) + f16_bits_to_f32_exact(in8[3][i])),
                );
                let s1 = f32_to_f16_bits_rne(
                    (f16_bits_to_f32_exact(in8[4][i]) + f16_bits_to_f32_exact(in8[5][i]))
                        + (f16_bits_to_f32_exact(in8[6][i]) + f16_bits_to_f32_exact(in8[7][i])),
                );
                f32_to_f16_bits_rne(f16_bits_to_f32_exact(s0) + f16_bits_to_f32_exact(s1))
            })
            .collect();

        std::thread::scope(|s| {
            for r in 0..8usize {
                let st = Arc::clone(&st_dual);
                let rt_c = Arc::clone(&rt);
                let src = &in8[r];
                let exp = &expected;
                s.spawn(move || {
                    st.first_touch_rank_slice(r);
                    let stream = rt_c.create_stream().unwrap();
                    let mut out = vec![0u16; elems];
                    unsafe {
                        st.allreduce_fp16(
                            r,
                            src.as_ptr() as *const c_void,
                            out.as_mut_ptr() as *mut c_void,
                            elems,
                            &stream,
                        )
                        .unwrap();
                    }
                    assert_eq!(&out, exp);
                });
            }
        });
    }

    #[test]
    fn b7_topology_numa_node_group_size_and_optimal_rank_order_interleaved() {
        // 1. Real NUMA connected-component node_group_size (not hardcoded `if n == 8 { 4 }`).
        let single_sock_8 = P2pTopologyMatrix::from_adjacency_with_numa(
            vec![0, 1, 2, 3, 4, 5, 6, 7],
            vec![vec![true; 8]; 8],
            2,
            vec![0, 0, 0, 0, 0, 0, 0, 0],
        )
        .unwrap();
        assert_eq!(single_sock_8.node_group_size(), 8);
        assert_eq!(single_sock_8.node_group_count(), 1);
        assert!(!single_sock_8.is_dual_root_complex());

        let dual_sock_4 = P2pTopologyMatrix::from_adjacency_with_numa(
            vec![0, 1, 2, 3],
            vec![vec![true; 4]; 4],
            2,
            vec![0, 0, 1, 1],
        )
        .unwrap();
        assert_eq!(dual_sock_4.node_group_size(), 2);
        assert_eq!(dual_sock_4.node_group_count(), 2);
        assert!(dual_sock_4.is_dual_root_complex());

        // 2. Interleaved `[0, 2, 4, 6, 1, 3, 5, 7]` remapped into contiguous NUMA + PIX pairs.
        //    Suppose physical Switchtec pairs are (0,1), (2,3) on NUMA 0 and (4,5), (6,7) on NUMA 1,
        //    enumerated in scrambled order `[0, 2, 4, 6, 1, 3, 5, 7]`.
        let scrambled = vec![0, 2, 4, 6, 1, 3, 5, 7];
        let numa_for_scrambled = vec![0, 0, 1, 1, 0, 0, 1, 1];
        let mut adj_pair = vec![vec![false; 8]; 8];
        for i in 0..8 {
            adj_pair[i][i] = true;
            for j in 0..8 {
                if (scrambled[i] / 2) == (scrambled[j] / 2) {
                    adj_pair[i][j] = true;
                }
            }
        }
        let ordered_p2p = compute_optimal_rank_order_from_topology(
            &scrambled,
            &numa_for_scrambled,
            &vec![None; 8],
            Some(&adj_pair),
        );
        assert_eq!(ordered_p2p, vec![0, 1, 2, 3, 4, 5, 6, 7]);

        // 3. Interleaved PCIe switch tree on `[0, 1, 2, 3, 4, 5, 6, 7]` where even GPUs sit on
        //    NUMA 0 (`(0,4)` Switch A, `(2,6)` Switch B) and odd GPUs sit on NUMA 1 (`(1,5)` C, `(3,7)` D).
        let linear = vec![0, 1, 2, 3, 4, 5, 6, 7];
        let numa_interleaved = vec![0, 1, 0, 1, 0, 1, 0, 1];
        let pci_paths: Vec<Option<PathBuf>> = vec![
            Some(PathBuf::from("/sys/devices/pci0000:00/0000:00:01.0/0000:01:00.0/0000:02:00.0")),
            Some(PathBuf::from("/sys/devices/pci0000:80/0000:80:01.0/0000:81:00.0/0000:82:00.0")),
            Some(PathBuf::from("/sys/devices/pci0000:00/0000:00:02.0/0000:05:00.0/0000:06:00.0")),
            Some(PathBuf::from("/sys/devices/pci0000:80/0000:80:02.0/0000:85:00.0/0000:86:00.0")),
            Some(PathBuf::from("/sys/devices/pci0000:00/0000:00:01.0/0000:01:00.0/0000:02:01.0")),
            Some(PathBuf::from("/sys/devices/pci0000:80/0000:80:01.0/0000:81:00.0/0000:82:01.0")),
            Some(PathBuf::from("/sys/devices/pci0000:00/0000:00:02.0/0000:05:00.0/0000:06:01.0")),
            Some(PathBuf::from("/sys/devices/pci0000:80/0000:80:02.0/0000:85:00.0/0000:86:01.0")),
        ];
        let ordered_pci = compute_optimal_rank_order_from_topology(
            &linear,
            &numa_interleaved,
            &pci_paths,
            None,
        );
        assert_eq!(ordered_pci, vec![0, 4, 2, 6, 1, 5, 3, 7]);
    }

    #[test]
    fn b9_async_slot_all_gather_i32_all_four_backends_and_drain() {
        let rt4 = CudaRuntime::new_mock(4, 16 * 1024 * 1024 * 1024);
        let make_i32 = |ws: usize, shard_n: usize| -> (Vec<Vec<i32>>, Vec<i32>) {
            let mut shards = Vec::with_capacity(ws);
            let mut exp = Vec::with_capacity(ws * shard_n);
            for r in 0..ws {
                let mut v = Vec::with_capacity(shard_n);
                for i in 0..shard_n {
                    let x = ((r as i32) * 1_000_003) ^ ((i as i32) * 17 - 99);
                    v.push(x);
                    exp.push(x);
                }
                shards.push(v);
            }
            (shards, exp)
        };

        // 1. DirectP2pButterflyArState::begin_all_gather_i32_slot + wait_all_gather_i32 + drain.
        let bf =
            DirectP2pButterflyArState::get_or_init_for_group(&rt4, &[260, 261, 262, 263], 65_536)
                .unwrap();
        let (shards, exp) = make_i32(4, 1025);
        std::thread::scope(|s| {
            for r in 0..4usize {
                let st = Arc::clone(&bf);
                let rt_r = Arc::clone(&rt4);
                let in_r = &shards[r];
                let exp_r = &exp;
                s.spawn(move || {
                    let stream = rt_r.create_stream().unwrap();
                    let mut out0 = vec![0i32; 4 * 1025];
                    let mut out1 = vec![0i32; 4 * 1025];
                    unsafe {
                        let tk0 = st
                            .begin_all_gather_i32_slot(r, in_r.as_ptr(), out0.as_mut_ptr(), 1025, 0, &stream)
                            .unwrap();
                        st.wait_all_gather_i32(tk0, &stream).unwrap();
                        let tk1 = st
                            .begin_all_gather_i32_slot(r, in_r.as_ptr(), out1.as_mut_ptr(), 1025, 1, &stream)
                            .unwrap();
                        st.drain_ticket_on_error(tk1);
                    }
                    assert_eq!(&out0, exp_r);
                    assert_eq!(&out1, exp_r);
                });
            }
        });

        // 2. HostPinnedAllReduceState::submit_all_gather_i32_async + wait_all_gather_i32 + drain.
        let hp =
            HostPinnedAllReduceState::get_or_init_for_group(&rt4, &[264, 265, 266, 267], 65_536)
                .unwrap();
        hp.set_coarse_async_enabled(true);
        std::thread::scope(|s| {
            for r in 0..4usize {
                let st = Arc::clone(&hp);
                let rt_r = Arc::clone(&rt4);
                let in_r = &shards[r];
                let exp_r = &exp;
                s.spawn(move || {
                    let stream = rt_r.create_stream().unwrap();
                    let mut out = vec![0i32; 4 * 1025];
                    unsafe {
                        let tk = st
                            .submit_all_gather_i32_async(r, in_r.as_ptr(), out.as_mut_ptr(), 1025, &stream)
                            .unwrap()
                            .expect("small shard in async mode should return Some(ticket)");
                        st.wait_all_gather_i32(tk, &stream).unwrap();
                        let tk2 = st
                            .submit_all_gather_i32_async(r, in_r.as_ptr(), out.as_mut_ptr(), 1025, &stream)
                            .unwrap()
                            .expect("second submit should return Some(ticket)");
                        st.drain_coarse_ticket_on_error(tk2);
                    }
                    assert_eq!(&out, exp_r);
                });
            }
        });

        // 3. HierPairP2pHostPinnedState::begin_all_gather_i32_slot + wait_all_gather_i32 + drain.
        let hier =
            HierPairP2pHostPinnedState::get_or_init_for_group(&rt4, &[268, 269, 270, 271], 65_536)
                .unwrap();
        hier.set_async_enabled(true);
        std::thread::scope(|s| {
            for r in 0..4usize {
                let st = Arc::clone(&hier);
                let rt_r = Arc::clone(&rt4);
                let in_r = &shards[r];
                let exp_r = &exp;
                s.spawn(move || {
                    let stream = rt_r.create_stream().unwrap();
                    let mut out0 = vec![0i32; 4 * 1025];
                    let mut out1 = vec![0i32; 4 * 1025];
                    unsafe {
                        let tk0 = st
                            .begin_all_gather_i32_slot(r, in_r.as_ptr(), out0.as_mut_ptr(), 1025, 0, &stream)
                            .unwrap();
                        assert!(!tk0.is_sync_completed());
                        st.wait_all_gather_i32(tk0, &stream).unwrap();
                        let tk1 = st
                            .begin_all_gather_i32_slot(r, in_r.as_ptr(), out1.as_mut_ptr(), 1025, 1, &stream)
                            .unwrap();
                        st.drain_ticket_on_error(tk1);
                    }
                    assert_eq!(&out0, exp_r);
                    assert_eq!(&out1, exp_r);
                });
            }
        });

        // 4. AsyncCoarseAr2MbWorker::submit_all_gather_i32_async + wait_all_gather_i32 + drain.
        let ar2 =
            AsyncCoarseAr2MbWorker::get_or_init_for_group(&rt4, &[272, 273, 274, 275], 65_536)
                .unwrap();
        ar2.set_async_enabled(true);
        std::thread::scope(|s| {
            for r in 0..4usize {
                let st = Arc::clone(&ar2);
                let rt_r = Arc::clone(&rt4);
                let in_r = &shards[r];
                let exp_r = &exp;
                s.spawn(move || {
                    let stream = rt_r.create_stream().unwrap();
                    let mut out = vec![0i32; 4 * 1025];
                    unsafe {
                        let tk = st
                            .submit_all_gather_i32_async(r, in_r.as_ptr(), out.as_mut_ptr(), 1025, &stream)
                            .unwrap();
                        assert!(!tk.is_sync_completed());
                        st.wait_all_gather_i32(tk, &stream).unwrap();
                        let tk2 = st
                            .submit_all_gather_i32_async(r, in_r.as_ptr(), out.as_mut_ptr(), 1025, &stream)
                            .unwrap();
                        st.drain_ticket_on_error(tk2);
                    }
                    assert_eq!(&out, exp_r);
                });
            }
        });
    }

    #[test]
    fn b10_host_pinned_async_ar_engine_adaptive_l3_numa_and_wraparound() {
        assert_eq!(
            parse_host_pinned_ar_chunk_bytes_env(None),
            HOST_PINNED_ASYNC_AR_DEFAULT_CHUNK_BYTES
        );
        assert_eq!(parse_host_pinned_ar_chunk_bytes_env(Some("1024")), 64 * 1024);
        assert_eq!(
            parse_host_pinned_ar_chunk_bytes_env(Some("524288")),
            512 * 1024
        );
        assert_eq!(
            parse_host_pinned_ar_chunk_bytes_env(Some("999999999")),
            16 * 1024 * 1024
        );

        assert_eq!(compute_adaptive_l3_chunks(0, 1024 * 1024, 16), 0);
        assert_eq!(compute_adaptive_l3_chunks(32_768, 1024 * 1024, 16), 1);
        assert_eq!(compute_adaptive_l3_chunks(512 * 1024, 1024 * 1024, 16), 1);
        assert_eq!(compute_adaptive_l3_chunks(1024 * 1024, 1024 * 1024, 16), 2);
        assert_eq!(
            compute_adaptive_l3_chunks(4 * 1024 * 1024, 1024 * 1024, 16),
            8
        );
        assert_eq!(
            compute_adaptive_l3_chunks(8 * 1024 * 1024, 1024 * 1024, 16),
            16
        );
        assert_eq!(
            compute_adaptive_l3_chunks(12 * 1024 * 1024, 1024 * 1024, 16),
            16
        );

        // Unified route selector enables HostPinnedAsyncCoarse unconditionally on non-Switch hosts.
        assert!(should_enable_unified_prefill_ar(
            4,
            P2pDmaMode::Auto,
            PrefillArRoutePolicy::Auto
        ));
        assert!(!should_enable_unified_prefill_ar(
            1,
            P2pDmaMode::Auto,
            PrefillArRoutePolicy::Auto
        ));
        assert!(!should_enable_unified_prefill_ar(
            4,
            P2pDmaMode::Disabled,
            PrefillArRoutePolicy::Auto
        ));
        assert!(!should_enable_unified_prefill_ar(
            4,
            P2pDmaMode::Auto,
            PrefillArRoutePolicy::NcclFp16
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
        assert_eq!(
            select_unified_prefill_ar_route(
                4,
                P2pDmaMode::Auto,
                PrefillArRoutePolicy::Auto,
                true,
                true,
                true,
                false,
                true,
                true,
            ),
            Some(PrefillArRoute::DirectP2pButterfly)
        );
        assert_eq!(
            select_unified_prefill_ar_route(
                8,
                P2pDmaMode::Auto,
                PrefillArRoutePolicy::Auto,
                true,
                false,
                false,
                true,
                true,
                true,
            ),
            Some(PrefillArRoute::HierP2pHostPinned)
        );

        // Exercise 2-stage NUMA reduction (2 sockets x 2 GPUs) with AdaptiveL3 (8 chunks on 512 KiB
        // target over 4 MiB / 2M elems) + 4-slot wraparound + drain_ticket_on_error.
        let rt4 = CudaRuntime::new_mock(4, DEFAULT_MOCK_T10_MEM_BYTES);
        let elems = 262_144 + 19; // ~512 KiB -> 8 chunks at 64 KiB target
        let policy = HostPinnedChunkPolicy::AdaptiveL3 {
            target_chunk_bytes: 64 * 1024,
            max_chunks: 16,
        };
        let engine = HostPinnedAsyncArEngine::get_or_init_with_policy(
            &rt4,
            &[310, 311, 312, 313],
            elems,
            &[0, 0, 1, 1],
            policy,
        )
        .unwrap();
        assert!(engine.uses_two_stage_numa_reduce());
        assert_eq!(engine.num_sockets(), 2);
        assert_eq!(engine.effective_chunks(elems), 9);
        engine.set_async_enabled(true);

        let inputs: Vec<Vec<u16>> = (0..4)
            .map(|r| {
                (0..elems)
                    .map(|i| {
                        let v = (((i % 29) as f32) - 14.0) * 0.125 + (r as f32) * 0.25;
                        f32_to_f16_bits_rne(v)
                    })
                    .collect()
            })
            .collect();
        let expected: Vec<u16> = (0..elems)
            .map(|i| {
                let s0 = f32_to_f16_bits_rne(
                    f16_bits_to_f32_exact(inputs[0][i]) + f16_bits_to_f32_exact(inputs[1][i]),
                );
                let s1 = f32_to_f16_bits_rne(
                    f16_bits_to_f32_exact(inputs[2][i]) + f16_bits_to_f32_exact(inputs[3][i]),
                );
                f32_to_f16_bits_rne(f16_bits_to_f32_exact(s0) + f16_bits_to_f32_exact(s1))
            })
            .collect();

        std::thread::scope(|s| {
            for r in 0..4usize {
                let eng = Arc::clone(&engine);
                let rt_r = Arc::clone(&rt4);
                let in_r = &inputs[r];
                let exp = &expected;
                s.spawn(move || {
                    eng.first_touch_rank_slice(r);
                    let stream = rt_r.create_stream().unwrap();
                    let mut outs = vec![vec![0u16; elems]; 4];
                    unsafe {
                        // 2 rounds x 4 slots = 8 epochs (> 4-slot wraparound).
                        for _ in 0..2 {
                            let mut tks = Vec::with_capacity(4);
                            for k in 0..4 {
                                let tk = eng
                                    .submit_allreduce_fp16(
                                        r,
                                        in_r.as_ptr() as *const c_void,
                                        outs[k].as_mut_ptr() as *mut c_void,
                                        elems,
                                        &stream,
                                    )
                                    .unwrap();
                                assert!(!tk.is_sync_completed());
                                assert_eq!(tk.num_chunks(), 9);
                                tks.push(tk);
                            }
                            for (k, tk) in tks.into_iter().enumerate() {
                                eng.wait_ticket(tk, &stream).unwrap();
                                assert_eq!(&outs[k], exp);
                            }
                        }
                        // Verify drain_ticket_on_error completes cleanly.
                        let mut out_drain = vec![0u16; elems];
                        let tk_d = eng
                            .submit_allreduce_fp16(
                                r,
                                in_r.as_ptr() as *const c_void,
                                out_drain.as_mut_ptr() as *mut c_void,
                                elems,
                                &stream,
                            )
                            .unwrap();
                        eng.drain_ticket_on_error(tk_d);
                        assert_eq!(&out_drain, exp);
                    }
                });
            }
        });

        // Also test HostPinnedAllReduceState::submit_allreduce_fp16_async with 4-slot wraparound.
        let hp = HostPinnedAllReduceState::get_or_init_for_group(
            &rt4,
            &[314, 315, 316, 317],
            65_536 + 17,
        )
        .unwrap();
        hp.set_coarse_async_enabled(true);
        let hp_elems = 65_536 + 17;
        let hp_exp: Vec<u16> = (0..hp_elems)
            .map(|i| {
                let s01 = f16_bits_to_f32_exact(inputs[0][i])
                    + f16_bits_to_f32_exact(inputs[1][i]);
                let s23 = f16_bits_to_f32_exact(inputs[2][i])
                    + f16_bits_to_f32_exact(inputs[3][i]);
                f32_to_f16_bits_rne(s01 + s23)
            })
            .collect();
        std::thread::scope(|s| {
            for r in 0..4usize {
                let st = Arc::clone(&hp);
                let rt_r = Arc::clone(&rt4);
                let in_r = &inputs[r][..hp_elems];
                let exp = &hp_exp;
                s.spawn(move || {
                    let stream = rt_r.create_stream().unwrap();
                    let mut outs = vec![vec![0u16; hp_elems]; 4];
                    unsafe {
                        for _ in 0..2 {
                            let mut tks = Vec::with_capacity(4);
                            for k in 0..4 {
                                let tk = st
                                    .submit_allreduce_fp16_async(
                                        r,
                                        in_r.as_ptr() as *const c_void,
                                        outs[k].as_mut_ptr() as *mut c_void,
                                        hp_elems,
                                        &stream,
                                    )
                                    .unwrap();
                                assert_eq!(tk.channel(), CoarseCommChannel::FullAllReduce);
                                assert!(!tk.is_sync_completed());
                                tks.push(tk);
                            }
                            for (k, tk) in tks.into_iter().enumerate() {
                                st.wait_coarse_ticket(tk, &stream).unwrap();
                                assert_eq!(&outs[k], exp);
                            }
                        }
                    }
                });
            }
        });

        // P2-1 regression: sync -> async mode transition across the 4-slot wraparound boundary
        // MUST pre-mark `slot_in_ev_consumed` from `rank_epoch` (zero deadlock at epoch 5!) AND
        // `abort()` MUST promptly wake a waiter blocked inside `wait_for_in_ev_consumed`.
        let sync_to_async = HostPinnedAsyncArEngine::get_or_init_for_group(
            &rt4,
            &[318, 319, 326, 327],
            hp_elems,
        )
        .unwrap();
        sync_to_async.set_async_enabled(false);
        std::thread::scope(|s| {
            for r in 0..4usize {
                let eng = Arc::clone(&sync_to_async);
                let rt_r = Arc::clone(&rt4);
                let in_r = &inputs[r][..hp_elems];
                let exp = &hp_exp;
                s.spawn(move || {
                    let stream = rt_r.create_stream().unwrap();
                    let mut out = vec![0u16; hp_elems];
                    unsafe {
                        // Epochs 1..=4 in sync mode (no worker spawned yet).
                        for _ in 0..4 {
                            let tk = eng
                                .submit_allreduce_fp16(
                                    r,
                                    in_r.as_ptr() as *const c_void,
                                    out.as_mut_ptr() as *mut c_void,
                                    hp_elems,
                                    &stream,
                                )
                                .unwrap();
                            assert!(tk.is_sync_completed());
                            assert_eq!(&out, exp);
                        }
                    }
                });
            }
        });
        // Now switch to async mode at epoch 5 (wraps slot 1 -> requires prev_ep=1 consumed!).
        sync_to_async.set_async_enabled(true);
        std::thread::scope(|s| {
            for r in 0..4usize {
                let eng = Arc::clone(&sync_to_async);
                let rt_r = Arc::clone(&rt4);
                let in_r = &inputs[r][..hp_elems];
                let exp = &hp_exp;
                s.spawn(move || {
                    let stream = rt_r.create_stream().unwrap();
                    let mut outs = vec![vec![0u16; hp_elems]; 4];
                    unsafe {
                        let mut tks = Vec::with_capacity(4);
                        for k in 0..4 {
                            let tk = eng
                                .submit_allreduce_fp16(
                                    r,
                                    in_r.as_ptr() as *const c_void,
                                    outs[k].as_mut_ptr() as *mut c_void,
                                    hp_elems,
                                    &stream,
                                )
                                .unwrap();
                            assert!(!tk.is_sync_completed());
                            tks.push(tk);
                        }
                        for (k, tk) in tks.into_iter().enumerate() {
                            eng.wait_ticket(tk, &stream).unwrap();
                            assert_eq!(&outs[k], exp);
                        }
                    }
                });
            }
        });
        // Verify peer `abort()` wakes a thread parked in `wait_for_in_ev_consumed`.
        let shared0 = sync_to_async.get_or_spawn_worker(0).unwrap();
        let fault_flag = sync_to_async.fault_flag();
        let eng_abort = Arc::clone(&sync_to_async);
        let wake_handle = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(5));
            eng_abort.abort();
        });
        let wait_res = shared0.wait_for_in_ev_consumed(1, 999_999, &fault_flag);
        assert!(wait_res.is_err());
        wake_handle.join().unwrap();
    }

    #[test]
    fn b10_dcp2_peer_ce_headsplit_chunk_pipelined_dcp2_and_dcp4() {
        let eval_pair = |o_a: u16,
                         m_a: f32,
                         s_a: f32,
                         o_b: u16,
                         m_b: f32,
                         s_b: f32,
                         gate: Option<u16>|
         -> (u16, f32, f32) {
            let va = s_a > 0.0 && m_a.is_finite() && m_a > -1.0e30;
            let vb = s_b > 0.0 && m_b.is_finite() && m_b > -1.0e30;
            let (wa, wb) = if va && vb {
                let mx = m_a.max(m_b);
                let aa = s_a * (m_a - mx).exp2();
                let ab = s_b * (m_b - mx).exp2();
                (aa / (aa + ab), ab / (aa + ab))
            } else if va {
                (1.0, 0.0)
            } else if vb {
                (0.0, 1.0)
            } else {
                (0.0, 0.0)
            };
            let mut v = wa * f16_bits_to_f32_exact(o_a) + wb * f16_bits_to_f32_exact(o_b);
            if let Some(g_bits) = gate {
                let g = f16_bits_to_f32_exact(g_bits);
                v *= 1.0 / (1.0 + (-g).exp());
            }
            let (mc, sc) = combine_lse_f32_pair(m_a, s_a, m_b, s_b);
            (f32_to_f16_bits_rne(v), mc, sc)
        };

        // 1. DCP2 half-traffic (`0.5x` PCIe bytes) chunk-pipelined (3 chunks wrapping 2 slots).
        {
            let rt2 = CudaRuntime::new_mock(2, DEFAULT_MOCK_T10_MEM_BYTES);
            let total_dcp_heads = 8usize;
            let q_h = 4usize;
            let head_dim = 32usize;
            let chunk_tokens = 24usize;
            let total_rows = 60usize; // 24 + 24 + 12
            let stage = Dcp2PeerCeStage::get_or_init_with_chunk_tokens(
                &rt2,
                &[320, 321],
                total_dcp_heads,
                head_dim,
                chunk_tokens,
            )
            .unwrap();

            // Layout: `[2, total_rows, q_h, head_dim]` and `[2, total_rows, q_h, 2]`.
            let os: Vec<Vec<u16>> = (0..2)
                .map(|r| {
                    (0..2 * total_rows * q_h * head_dim)
                        .map(|i| {
                            f32_to_f16_bits_rne(
                                ((((i + r * 13) % 23) as f32) - 11.0) * 0.125,
                            )
                        })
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
                        .map(|i| f32_to_f16_bits_rne((((i + r * 5) % 17) as f32 - 8.0) * 0.25))
                        .collect()
                })
                .collect();

            for &use_gate in &[true, false] {
                std::thread::scope(|s| {
                    for r in 0..2usize {
                        let st = Arc::clone(&stage);
                        let rt_r = Arc::clone(&rt2);
                        let os_ref = &os;
                        let lses_ref = &lses;
                        let gate_r = &gates[r];
                        s.spawn(move || {
                            let stream = rt_r.create_stream().unwrap();
                            let mut out_pipe = vec![0u16; total_rows * q_h * head_dim];
                            let mut out_conv = vec![0u16; total_rows * q_h * head_dim];
                            let gate_ptr = if use_gate {
                                gate_r.as_ptr() as *const c_void
                            } else {
                                std::ptr::null()
                            };
                            unsafe {
                                // Manual 2-in-flight chunk pipeline: submit(0), submit(1), finish(0), submit(2), finish(1), finish(2).
                                let chunks = [(0usize, 24usize), (24, 24), (48, 12)];
                                let mut pending: Option<Dcp2PeerCeHeadSplitTicket> = None;
                                for &(off, ct) in &chunks {
                                    let tk = st
                                        .submit_reduce_fp16_headsplit_chunk(
                                            r,
                                            os_ref[r].as_ptr() as *const c_void,
                                            lses_ref[r].as_ptr(),
                                            total_rows,
                                            off,
                                            ct,
                                            &stream,
                                        )
                                        .unwrap();
                                    assert_eq!(tk.row_offset(), off);
                                    assert_eq!(tk.chunk_rows(), ct);
                                    if let Some(prev) = pending.replace(tk) {
                                        st.finish_reduce_fp16_headsplit_chunk(
                                            prev,
                                            gate_ptr,
                                            out_pipe.as_mut_ptr() as *mut c_void,
                                            &stream,
                                        )
                                        .unwrap();
                                    }
                                }
                                if let Some(last) = pending.take() {
                                    st.finish_reduce_fp16_headsplit_chunk(
                                        last,
                                        gate_ptr,
                                        out_pipe.as_mut_ptr() as *mut c_void,
                                        &stream,
                                    )
                                    .unwrap();
                                }
                                // Convenience wrapper must produce identical bits.
                                st.reduce_fp16_headsplit_gated(
                                    r,
                                    os_ref[r].as_ptr() as *const c_void,
                                    lses_ref[r].as_ptr(),
                                    gate_ptr,
                                    out_conv.as_mut_ptr() as *mut c_void,
                                    total_rows,
                                    &stream,
                                )
                                .unwrap();
                            }
                            assert_eq!(out_pipe, out_conv);

                            let peer = 1 - r;
                            for row in 0..total_rows {
                                for h in 0..q_h {
                                    let l_idx = ((r * total_rows + row) * q_h + h) * 2;
                                    let m_l = lses_ref[r][l_idx];
                                    let s_l = lses_ref[r][l_idx + 1];
                                    let m_p = lses_ref[peer][l_idx];
                                    let s_p = lses_ref[peer][l_idx + 1];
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
                                            wl * f16_bits_to_f32_exact(os_ref[r][i_idx])
                                                + wp * f16_bits_to_f32_exact(os_ref[peer][i_idx])
                                        } else if vl {
                                            f16_bits_to_f32_exact(os_ref[r][i_idx])
                                        } else if vp {
                                            f16_bits_to_f32_exact(os_ref[peer][i_idx])
                                        } else {
                                            0.0f32
                                        };
                                        if use_gate {
                                            let g = f16_bits_to_f32_exact(gate_r[o_idx]);
                                            v *= 1.0 / (1.0 + (-g).exp());
                                        }
                                        let got_f32 = f16_bits_to_f32_exact(out_pipe[o_idx]);
                                        let exp_f32 = f16_bits_to_f32_exact(f32_to_f16_bits_rne(v));
                                        let ulp_diff = out_pipe[o_idx].abs_diff(f32_to_f16_bits_rne(v));
                                        assert!(
                                            (got_f32 - exp_f32).abs() <= 2e-3 || ulp_diff <= 1,
                                            "mismatch at row={row} h={h} d={d}: got={got_f32} ({}) exp={exp_f32} ({})",
                                            out_pipe[o_idx],
                                            f32_to_f16_bits_rne(v)
                                        );
                                    }
                                }
                            }
                        });
                    }
                });
            }
        }

        // 2. DCP4 quarter-traffic (`0.25x` PCIe bytes) head-split binary-tree merge.
        {
            let rt4 = CudaRuntime::new_mock(4, DEFAULT_MOCK_T10_MEM_BYTES);
            let total_dcp_heads = 8usize;
            let q_h = 2usize;
            let head_dim = 32usize;
            let chunk_tokens = 24usize;
            let total_rows = 60usize;
            let stage = Dcp2PeerCeStage::get_or_init_with_chunk_tokens(
                &rt4,
                &[322, 323, 324, 325],
                total_dcp_heads,
                head_dim,
                chunk_tokens,
            )
            .unwrap();

            let os: Vec<Vec<u16>> = (0..4)
                .map(|r| {
                    (0..4 * total_rows * q_h * head_dim)
                        .map(|i| {
                            f32_to_f16_bits_rne(
                                ((((i + r * 11) % 21) as f32) - 10.0) * 0.125,
                            )
                        })
                        .collect()
                })
                .collect();
            let lses: Vec<Vec<f32>> = (0..4)
                .map(|r| {
                    let mut v = vec![0.0f32; 4 * total_rows * q_h * 2];
                    for idx in 0..(4 * total_rows * q_h) {
                        if (idx + r) % 9 == 0 {
                            v[idx * 2] = f32::NEG_INFINITY;
                            v[idx * 2 + 1] = 0.0;
                        } else {
                            v[idx * 2] = 0.5 + (((idx + r * 5) % 6) as f32) * 0.375;
                            v[idx * 2 + 1] = 0.5 + (((idx + r * 3) % 5) as f32) * 0.25;
                        }
                    }
                    v
                })
                .collect();
            let gates: Vec<Vec<u16>> = (0..4)
                .map(|r| {
                    (0..total_rows * q_h * head_dim)
                        .map(|i| f32_to_f16_bits_rne((((i + r * 7) % 15) as f32 - 7.0) * 0.25))
                        .collect()
                })
                .collect();

            std::thread::scope(|s| {
                for r in 0..4usize {
                    let st = Arc::clone(&stage);
                    let rt_r = Arc::clone(&rt4);
                    let os_ref = &os;
                    let lses_ref = &lses;
                    let gate_r = &gates[r];
                    s.spawn(move || {
                        let stream = rt_r.create_stream().unwrap();
                        let mut out = vec![0u16; total_rows * q_h * head_dim];
                        unsafe {
                            st.reduce_fp16_headsplit_gated(
                                r,
                                os_ref[r].as_ptr() as *const c_void,
                                lses_ref[r].as_ptr(),
                                gate_r.as_ptr() as *const c_void,
                                out.as_mut_ptr() as *mut c_void,
                                total_rows,
                                &stream,
                            )
                            .unwrap();
                        }
                        for row in 0..total_rows {
                            for h in 0..q_h {
                                let l_idx = ((r * total_rows + row) * q_h + h) * 2;
                                for d in 0..head_dim {
                                    let i_idx = ((r * total_rows + row) * q_h + h) * head_dim + d;
                                    let o_idx = (row * q_h + h) * head_dim + d;
                                    let (oa, ma, sa) = eval_pair(
                                        os_ref[0][i_idx],
                                        lses_ref[0][l_idx],
                                        lses_ref[0][l_idx + 1],
                                        os_ref[1][i_idx],
                                        lses_ref[1][l_idx],
                                        lses_ref[1][l_idx + 1],
                                        None,
                                    );
                                    let (ob, mb, sb) = eval_pair(
                                        os_ref[2][i_idx],
                                        lses_ref[2][l_idx],
                                        lses_ref[2][l_idx + 1],
                                        os_ref[3][i_idx],
                                        lses_ref[3][l_idx],
                                        lses_ref[3][l_idx + 1],
                                        None,
                                    );
                                    let (expected, _, _) =
                                        eval_pair(oa, ma, sa, ob, mb, sb, Some(gate_r[o_idx]));
                                    assert_eq!(out[o_idx], expected);
                                }
                            }
                        }
                    });
                }
            });
        }
    }

    #[test]
    fn sm_uva_canary_checked_aborts_immediately_on_fatal_sticky_cuda_error() {
        let rt = CudaRuntime::new_mock(4, DEFAULT_MOCK_T10_MEM_BYTES);
        let mut topo = P2pTopologyMatrix::probe(&rt, &[0, 1, 2, 3]).unwrap();
        let mut calls = 0usize;

        // Simulate `sm75_p2p_sm_uva_canary` returning AOT status -3 while GPU 0 has sticky 719.
        rt.inject_mock_device_error(0, 719);
        let err = topo
            .verify_sm_uva_canary_checked_inner(&rt, true, |_ptr, _pat, _stream| {
                calls += 1;
                Err(Sm75Error::AotKernel {
                    op: "sm75_p2p_sm_uva_canary",
                    status: -3,
                })
            })
            .unwrap_err();
        // Must abort on the very first failing pair (0->1) instead of running all 12 pairs!
        assert_eq!(calls, 1);
        let msg = err.to_string();
        assert!(msg.contains("GPU #0"), "msg={msg}");
        assert!(msg.contains("PCI 0000:01:00.0"), "msg={msg}");
        assert!(msg.contains("719"), "msg={msg}");
        assert!(msg.contains("Xid"), "msg={msg}");
        assert!(!topo.can_access_peer(0, 1));

        // Clear sticky error: non-fatal readback mismatch downgrades cleanly without Err.
        rt.inject_mock_device_error(0, 0);
        let mut topo_mismatch = P2pTopologyMatrix::probe(&rt, &[0, 1, 2, 3]).unwrap();
        let mut mismatch_calls = 0usize;
        let ok = topo_mismatch
            .verify_sm_uva_canary_checked_inner(&rt, true, |_ptr, _pat, _stream| {
                mismatch_calls += 1;
                Ok(()) // leaves 0 in dst_buf -> readback mismatch
            })
            .unwrap();
        assert!(!ok);
        assert_eq!(mismatch_calls, 12);
        assert!(topo_mismatch.is_downgraded());
        assert!(!topo_mismatch.all_pairs_connected());
    }
}
