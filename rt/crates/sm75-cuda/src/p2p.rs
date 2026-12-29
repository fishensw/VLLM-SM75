//! N×N GPU P2P peer-access topology matrix, hierarchical 2-level `PIX + NODE` domain
//! mapping (`pix_group_size = 2` on 4× Tesla T10 Switchtec 4052 pairs, `pix_group_size = 4`
//! + `node_group_id ∈ {0, 1}` on 8× Tesla T10 dual-root-complex hosts), and fixed-capacity
//! UVA Peer handle tables (up to `MAX_P2P_PEERS = 8`).

use crate::ffi::{
    CudartApi, CUDA_ERROR_NOT_READY, CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED,
    CUDA_EVENT_DISABLE_TIMING, CUDA_MEMCPY_DEFAULT, CUDA_MEMCPY_DEVICE_TO_DEVICE,
    CUDA_MEMCPY_DEVICE_TO_HOST, CUDA_MEMCPY_HOST_TO_DEVICE, CUDA_STREAM_NON_BLOCKING, CUDA_SUCCESS,
};
use crate::runtime::{
    cuda_check, ensure_cuda_module_loading_eager, AlignedHostAlloc, CudaEvent, CudaRuntime,
    CudaStream, HOST_BUFFER_ALIGNMENT,
};
use libc::{c_int, c_uint, c_void};
use parking_lot::Mutex;
use sm75_aot_sys::{Sm75AotLibrary, SM75_OK};
use sm75_core::{Result, Sm75Error};
use std::collections::{HashMap, VecDeque};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicU8, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex as StdMutex, OnceLock, Weak};
use std::thread::{self, JoinHandle};
use std::time::Instant;

/// Maximum GPUs supported by Direct UVA P2P collectives and peer handle tables.
pub const MAX_P2P_PEERS: usize = 8;

/// Minimum FP16 element count for routing Prefill collectives to lossless Direct/Hier P2P AR.
pub const PREFILL_FP16_P2P_MIN_ELEMS: usize = 4096;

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
    ev_ready: *mut c_void,
    ev_d2h: [[*mut c_void; N_CHUNKS]; N_SLOTS],
    ev_done: [*mut c_void; N_SLOTS],
    is_real_cuda: bool,
}

// SAFETY: Per-rank CUDA streams/events are only accessed by their owning rank thread (or its
// dedicated `CoarseSp4CommWorker` synchronized via happens-before queue/ticket handoff) and
// destroyed on Drop under that rank's device context.
unsafe impl<const N_CHUNKS: usize, const N_SLOTS: usize> Send for HostPinnedRankCuda<N_CHUNKS, N_SLOTS> {}
unsafe impl<const N_CHUNKS: usize, const N_SLOTS: usize> Sync for HostPinnedRankCuda<N_CHUNKS, N_SLOTS> {}

impl<const N_CHUNKS: usize, const N_SLOTS: usize> HostPinnedRankCuda<N_CHUNKS, N_SLOTS> {
    fn create(runtime: &CudaRuntime, device_id: i32) -> Result<Self> {
        let Some(rt) = runtime.cudart.as_ref() else {
            return Ok(Self {
                device_id,
                stream_d2h: std::ptr::null_mut(),
                stream_h2d: std::ptr::null_mut(),
                ev_ready: std::ptr::null_mut(),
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
            ev_ready: std::ptr::null_mut(),
            ev_d2h: [[std::ptr::null_mut(); N_CHUNKS]; N_SLOTS],
            ev_done: [std::ptr::null_mut(); N_SLOTS],
            is_real_cuda: true,
        };

        let init_result = (|| -> Result<()> {
            cuda_check(
                unsafe {
                    (rt.stream_create_with_flags)(&mut res.stream_d2h, CUDA_STREAM_NON_BLOCKING)
                },
                "cudaStreamCreateWithFlags(host_pinned_d2h)",
            )?;
            cuda_check(
                unsafe {
                    (rt.stream_create_with_flags)(&mut res.stream_h2d, CUDA_STREAM_NON_BLOCKING)
                },
                "cudaStreamCreateWithFlags(host_pinned_h2d)",
            )?;
            cuda_check(
                unsafe {
                    (rt.event_create_with_flags)(&mut res.ev_ready, CUDA_EVENT_DISABLE_TIMING)
                },
                "cudaEventCreateWithFlags(host_pinned_ready)",
            )?;
            for s in 0..N_SLOTS {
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
        }
        if !self.ev_ready.is_null() {
            let _ = unsafe { (rt.event_destroy)(self.ev_ready) };
            self.ev_ready = std::ptr::null_mut();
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
}

impl CoarseWorkerShared {
    fn new() -> Self {
        Self {
            mu: StdMutex::new(CoarseWorkerQueue {
                jobs: VecDeque::new(),
                shutdown: false,
            }),
            cv: Condvar::new(),
            has_work: AtomicBool::new(false),
            shutdown_flag: AtomicBool::new(false),
            queued_epoch: AtomicU64::new(0),
            slot_submitted_epoch: std::array::from_fn(|_| AtomicU64::new(0)),
        }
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
        is_real_cuda: bool,
    ) -> Result<Self> {
        let shared = Arc::new(CoarseWorkerShared::new());
        let shared_bg = Arc::clone(&shared);
        let ch_name = match channel {
            CoarseCommChannel::ReduceScatter => "rs",
            CoarseCommChannel::AllGather => "ag",
        };
        let handle = thread::Builder::new()
            .name(format!("sm75-sp4-{ch_name}-r{rank}"))
            .spawn(move || {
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
                    if let Some(ref msg) = init_err {
                        job.ticket.finish_err(&shared_bg, job.epoch, msg.clone());
                        continue;
                    }
                    let Some(state) = job.owner.upgrade() else {
                        job.ticket.finish_err(
                            &shared_bg,
                            job.epoch,
                            "HostPinnedAllReduceState dropped before coarse job executed"
                                .to_string(),
                        );
                        continue;
                    };
                    let res = unsafe {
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
                        }
                    };
                    match res {
                        Ok(()) => job.ticket.finish_ok(&shared_bg, job.epoch),
                        Err(err) => job
                            .ticket
                            .finish_err(&shared_bg, job.epoch, err.to_string()),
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
    host_in: [Vec<PortablePinnedBytes>; HOST_PINNED_AR_SLOTS],
    host_out: [PortablePinnedBytes; HOST_PINNED_AR_SLOTS],
    ranks: Vec<HostPinnedRankCuda<HOST_PINNED_AR_CHUNKS, HOST_PINNED_AR_SLOTS>>,
    rank_epoch: [CacheAlignedAtomicU64; MAX_P2P_PEERS],
    d2h_ready: Box<
        [[[CacheAlignedAtomicU64; MAX_P2P_PEERS]; HOST_PINNED_AR_CHUNKS]; HOST_PINNED_AR_SLOTS],
    >,
    reduce_ready: Box<
        [[[CacheAlignedAtomicU64; MAX_P2P_PEERS]; HOST_PINNED_AR_CHUNKS]; HOST_PINNED_AR_SLOTS],
    >,
    rs_coarse_done: Box<[[CacheAlignedAtomicU64; MAX_P2P_PEERS]; HOST_PINNED_AR_SLOTS]>,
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
            .field("coarse_async_enabled", &self.coarse_async_enabled())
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
        let tp = device_ids.len();
        if !matches!(tp, 2 | 4 | 8) {
            return Err(Sm75Error::InvalidConfig(format!(
                "HostPinnedAllReduceState requires world_size in {{2, 4, 8}}, got {tp}"
            )));
        }
        let aligned_cap = (cap_elems.max(65_536) + 255) & !255usize;
        let key = device_ids.to_vec();
        let registry = HOST_PINNED_AR_REGISTRY.get_or_init(|| Mutex::new(HashMap::new()));
        let mut guard = registry.lock();
        if let Some(existing) = guard.get(&key) {
            if existing.cap_elems >= aligned_cap && existing.is_real_cuda == !runtime.is_mock() {
                return Ok(Arc::clone(existing));
            }
        }

        let buf_bytes = aligned_cap
            .checked_mul(2)
            .ok_or_else(|| Sm75Error::InvalidConfig("HostPinnedAllReduceState cap_elems overflow".into()))?;
        let mut host_in_slots = Vec::with_capacity(HOST_PINNED_AR_SLOTS);
        for _ in 0..HOST_PINNED_AR_SLOTS {
            let mut slot_vec = Vec::with_capacity(tp);
            for _ in 0..tp {
                slot_vec.push(PortablePinnedBytes::allocate(runtime, buf_bytes)?);
            }
            host_in_slots.push(slot_vec);
        }
        let host_in: [Vec<PortablePinnedBytes>; HOST_PINNED_AR_SLOTS] = host_in_slots
            .try_into()
            .map_err(|_| Sm75Error::InvalidConfig("host_in slot init failed".into()))?;

        let mut host_out_slots = Vec::with_capacity(HOST_PINNED_AR_SLOTS);
        for _ in 0..HOST_PINNED_AR_SLOTS {
            host_out_slots.push(PortablePinnedBytes::allocate(runtime, buf_bytes)?);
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
        for _ in 0..HOST_PINNED_AR_SLOTS {
            ag_host_slots.push(PortablePinnedBytes::allocate(runtime, ag_buf_bytes)?);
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
        let reduce_ready: Box<
            [[[CacheAlignedAtomicU64; MAX_P2P_PEERS]; HOST_PINNED_AR_CHUNKS]; HOST_PINNED_AR_SLOTS],
        > = Box::new(std::array::from_fn(|_| {
            std::array::from_fn(|_| std::array::from_fn(|_| CacheAlignedAtomicU64::new(0)))
        }));
        let rs_coarse_done: Box<[[CacheAlignedAtomicU64; MAX_P2P_PEERS]; HOST_PINNED_AR_SLOTS]> =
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
            host_in,
            host_out,
            ranks,
            rank_epoch,
            d2h_ready,
            reduce_ready,
            rs_coarse_done,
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
            CoarseCommChannel::ReduceScatter => &self.rs_workers[rank],
            CoarseCommChannel::AllGather => &self.ag_workers[rank],
        };
        let mut guard = slot.lock();
        if let Some(worker) = guard.as_ref() {
            return Ok(Arc::clone(&worker.shared));
        }
        let worker =
            CoarseSp4CommWorker::spawn(channel, rank, self.device_ids[rank], self.is_real_cuda)?;
        let shared = Arc::clone(&worker.shared);
        *guard = Some(worker);
        Ok(shared)
    }

    fn wait_worker_slot_if_spawned(&self, channel: CoarseCommChannel, rank: usize, slot: usize) {
        let worker_slot = match channel {
            CoarseCommChannel::ReduceScatter => &self.rs_workers[rank],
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
            CoarseCommChannel::ReduceScatter => &self.rs_workers[rank],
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
            for peer in 0..tp {
                while self.rs_coarse_done[slot][peer].0.load(Ordering::Acquire) < prev_ep {
                    std::hint::spin_loop();
                }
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
                (rt.event_record)(rk.ev_ready, compute_stream.raw()),
                "cudaEventRecord(host_pinned_ready)",
            )?;
            cuda_check(
                (rt.stream_wait_event)(rk.stream_d2h, rk.ev_ready, 0),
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
            for peer in 0..tp {
                while self.d2h_ready[slot][c][peer].0.load(Ordering::Acquire) < epoch {
                    std::hint::spin_loop();
                }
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

            // Signal this rank's slice of `host_out[slot]` is reduced.
            self.reduce_ready[slot][c][rank]
                .0
                .store(epoch, Ordering::Release);
            for peer in 0..tp {
                while self.reduce_ready[slot][c][peer].0.load(Ordering::Acquire) < epoch {
                    std::hint::spin_loop();
                }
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
                while self.d2h_ready[slot][c][peer].0.load(Ordering::Acquire) < epoch {
                    std::hint::spin_loop();
                }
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
            while self.reduce_ready[slot][last_c][peer].0.load(Ordering::Acquire) < epoch {
                std::hint::spin_loop();
            }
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
                while self.ag_h2d_done[slot][peer].0.load(Ordering::Acquire) < prev_ep {
                    std::hint::spin_loop();
                }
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
                (rt.event_record)(rk.ev_ready, compute_stream.raw()),
                "cudaEventRecord(host_pinned_ag_ready)",
            )?;
            cuda_check(
                (rt.stream_wait_event)(rk.stream_d2h, rk.ev_ready, 0),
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
                while self.ag_d2h_ready[slot][c][peer].0.load(Ordering::Acquire) < epoch {
                    std::hint::spin_loop();
                }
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
            for peer in 0..tp {
                while self.rs_coarse_done[slot][peer].0.load(Ordering::Acquire) < prev_ep {
                    std::hint::spin_loop();
                }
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
                (rt.event_record)(rk.ev_ready, compute_stream.raw()),
                "cudaEventRecord(host_pinned_rs_coarse_ready)",
            )?;
            cuda_check(
                (rt.stream_wait_event)(rk.stream_d2h, rk.ev_ready, 0),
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
            while self.d2h_ready[slot][0][peer].0.load(Ordering::Acquire) < epoch {
                std::hint::spin_loop();
            }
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
        self.finish_reduce_scatter_coarse_h2d_impl(
            rank,
            out_shard_ptr,
            shard_elems,
            epoch,
            Some(compute_stream),
        )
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
                while self.ag_h2d_done[slot][peer].0.load(Ordering::Acquire) < prev_ep {
                    std::hint::spin_loop();
                }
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
                (rt.event_record)(rk.ev_ready, compute_stream.raw()),
                "cudaEventRecord(host_pinned_ag_coarse_ready)",
            )?;
            cuda_check(
                (rt.stream_wait_event)(rk.stream_d2h, rk.ev_ready, 0),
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
            while self.ag_d2h_ready[slot][0][peer].0.load(Ordering::Acquire) < epoch {
                std::hint::spin_loop();
            }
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
        self.finish_allgather_coarse_h2d_impl(
            rank,
            out_full_ptr,
            shard_elems,
            epoch,
            Some(compute_stream),
        )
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
        let ticket = Arc::new(CoarseTicketState::new());
        {
            let mut guard = shared.mu.lock().unwrap_or_else(|e| e.into_inner());
            guard.jobs.push_back(CoarseJob {
                channel: CoarseCommChannel::ReduceScatter,
                rank,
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
        let ticket = Arc::new(CoarseTicketState::new());
        {
            let mut guard = shared.mu.lock().unwrap_or_else(|e| e.into_inner());
            guard.jobs.push_back(CoarseJob {
                channel: CoarseCommChannel::AllGather,
                rank,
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
        state.wait_queued(&shared)?;
        if self.is_real_cuda {
            let rt = standalone_cudart().ok_or_else(|| Sm75Error::Cuda {
                code: -1,
                msg: "libcudart.so unavailable in wait_coarse_ticket".to_string(),
            })?;
            let ev_done = match ticket.channel {
                CoarseCommChannel::ReduceScatter => self.ranks[ticket.rank].ev_done[ticket.slot],
                CoarseCommChannel::AllGather => self.ag_ranks[ticket.rank].ev_done[ticket.slot],
            };
            cuda_check(
                unsafe { (rt.stream_wait_event)(consume_stream.raw(), ev_done, 0) },
                "cudaStreamWaitEvent(host_pinned_coarse_ticket)",
            )?;
        }
        Ok(())
    }

    /// Lossless bitwise-exact `i32` AllGather (Contract `C-402`): gathers `shard_i32_elems`
    /// `i32` values from every rank `0..world_size` into contiguous `[world_size, shard_i32_elems]`
    /// layout on `out_full_i32` (`N i32 == 2 * N u16`, zero arithmetic, zero NCCL fallback).
    ///
    /// - Fast 1-shot path (`shard_i32_elems * 2 <= ag_cap_shard_elems`): routes via
    ///   [`Self::submit_allgather_coarse`] + [`Self::wait_coarse_ticket`] to FIFO-serialize
    ///   cleanly behind any in-flight coarse AG ticket on `CoarseSp4CommWorker`.
    /// - Automatic tiled path (`shard_i32_elems * 2 > ag_cap_shard_elems`): drains any in-flight
    ///   `CoarseSp4CommWorker` AG jobs and chunks into tiles of `<= ag_cap_shard_elems / 2` `i32`s,
    ///   placing each rank `p`'s slice directly at `out_full_i32[p * shard_i32_elems + off ..]`.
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
        let tp = self.world_size;
        if rank >= tp {
            return Err(Sm75Error::InvalidConfig(format!(
                "HostPinnedAllReduceState::all_gather_i32 rank={rank} >= world_size={tp}"
            )));
        }
        if shard_i32_elems == 0 {
            return Ok(());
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
            return self.wait_coarse_ticket(tk, compute_stream);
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
                while self.ag_d2h_ready[slot][0][peer].0.load(Ordering::Acquire) < ep {
                    std::hint::spin_loop();
                }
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
                    (rt.event_record)(rk.ev_ready, compute_stream.raw()),
                    "cudaEventRecord(dcp_q_ready)",
                )?;
                cuda_check(
                    (rt.stream_wait_event)(rk.stream_d2h, rk.ev_ready, 0),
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
                    while self.d2h_ready[slot][c][peer].0.load(Ordering::Acquire) < epoch {
                        std::hint::spin_loop();
                    }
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
                    while self.stage_ready[slot][c][peer].0.load(Ordering::Acquire) < epoch {
                        std::hint::spin_loop();
                    }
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
                    (rt.event_record)(rk.ev_ready, compute_stream.raw()),
                    "cudaEventRecord(dcp_lse_ready)",
                )?;
                cuda_check(
                    (rt.stream_wait_event)(rk.stream_d2h, rk.ev_ready, 0),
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
                    while self.d2h_ready[slot][c][peer].0.load(Ordering::Acquire) < epoch {
                        std::hint::spin_loop();
                    }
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
                    while self.stage_ready[slot][c][peer].0.load(Ordering::Acquire) < epoch {
                        std::hint::spin_loop();
                    }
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

#[inline]
fn load_dyn_sym<T: Copy>(lib: &libloading::Library, sym: &[u8]) -> Option<T> {
    // SAFETY: Caller supplies matching C-ABI symbol signature and NUL-terminated name.
    unsafe { lib.get::<T>(sym).ok().map(|s| *s) }
}

struct PeerAsyncCudart {
    memcpy_peer_async: FnCudaMemcpyPeerAsync,
    memcpy_2d_async: Option<FnCudaMemcpy2DAsync>,
    _lib: libloading::Library,
}

// SAFETY: `cudaMemcpyPeerAsync` / `cudaMemcpy2DAsync` are thread-safe CUDART function pointers backed by `_lib`.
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
                        return Some(PeerAsyncCudart {
                            memcpy_peer_async: f,
                            memcpy_2d_async: f2d,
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

struct C202AotSymbols {
    pair_reduce_fp16: FnSm75P2pPairReduceFp16,
    #[allow(dead_code)]
    pair_copy_fp16: Option<FnSm75P2pPairCopyFp16>,
    dcp2_pair_p2p_lse_fp16_gated: FnSm75Dcp2PairP2pLseFp16Gated,
    _lib: libloading::Library,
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
    Some(Arc::new(C202AotSymbols {
        pair_reduce_fp16,
        pair_copy_fp16,
        dcp2_pair_p2p_lse_fp16_gated,
        _lib: lib,
    }))
}

/// Explicitly resolve and cache the Contract `C-202` AOT symbols (`sm75_p2p_pair_reduce_fp16`,
/// `sm75_p2p_pair_copy_fp16`, `sm75_dcp2_pair_p2p_lse_fp16_gated`) from `path`.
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

/// Lossless FP16+FP32 Prefill AllReduce route policy (Contract `C-202`), parsed from
/// `SM75_PREFILL_AR_ROUTE` (`auto` | `direct_p2p` | `hier_p2p` | `host_pinned_async`).
/// Strictly 100% lossless FP16+FP32 — zero INT8/FP8 compression.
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
    /// Parse an optional `SM75_PREFILL_AR_ROUTE` value (default: [`Self::Auto`]).
    pub fn parse_env_value(raw: Option<&str>) -> Self {
        match raw.map(str::trim).map(str::to_ascii_lowercase).as_deref() {
            Some("direct_p2p" | "direct-p2p" | "direct" | "butterfly" | "ce_butterfly") => {
                Self::DirectP2pButterfly
            }
            Some("hier_p2p" | "hier-p2p" | "hier" | "pair_p2p") => Self::HierP2pHostPinned,
            Some(
                "host_pinned_async"
                | "host-pinned-async"
                | "host_pinned"
                | "pinned_async"
                | "async_coarse",
            ) => Self::HostPinnedAsyncCoarse,
            _ => Self::Auto,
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
    ev_slot_done: [*mut c_void; DIRECT_P2P_BUTTERFLY_SLOTS],
    own_buf: [OwnedDeviceBytes; DIRECT_P2P_BUTTERFLY_SLOTS],
    recv1_buf: [OwnedDeviceBytes; DIRECT_P2P_BUTTERFLY_SLOTS],
    recv2_buf: [OwnedDeviceBytes; DIRECT_P2P_BUTTERFLY_SLOTS],
    ag_recv_buf: [OwnedDeviceBytes; DIRECT_P2P_BUTTERFLY_SLOTS],
    is_real_cuda: bool,
}

// SAFETY: Per-rank CUDA streams/events/staging buffers accessed strictly under per-slot event ordering.
unsafe impl Send for DirectP2pButterflyRankCuda {}
unsafe impl Sync for DirectP2pButterflyRankCuda {}

impl DirectP2pButterflyRankCuda {
    fn create(runtime: &CudaRuntime, device_id: i32, half_bytes: usize) -> Result<Self> {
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
                ev_slot_done: [std::ptr::null_mut(); DIRECT_P2P_BUTTERFLY_SLOTS],
                own_buf,
                recv1_buf,
                recv2_buf,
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
            ev_slot_done: [std::ptr::null_mut(); DIRECT_P2P_BUTTERFLY_SLOTS],
            own_buf,
            recv1_buf,
            recv2_buf,
            ag_recv_buf,
            is_real_cuda: true,
        };

        let init_res = (|| -> Result<()> {
            cuda_check(unsafe { (rt.set_device)(device_id) }, "cudaSetDevice(butterfly)")?;
            for s in 0..DIRECT_P2P_BUTTERFLY_SLOTS {
                cuda_check(
                    unsafe {
                        (rt.stream_create_with_flags)(
                            &mut res.comm_streams[s],
                            CUDA_STREAM_NON_BLOCKING,
                        )
                    },
                    "cudaStreamCreateWithFlags(butterfly_comm)",
                )?;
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

/// 100% Lossless FP16+FP32 4-GPU 3-Step CE-DMA Direct P2P Butterfly AllReduce (Contract `C-202`):
/// - Step 1 (`0<->1` & `2<->3`): `cudaMemcpyPeerAsync` 0.5× + local `sm75_p2p_pair_reduce_fp16`
/// - Step 2 (`0<->2` & `1<->3`): `cudaMemcpyPeerAsync` 0.5× + local `sm75_p2p_pair_reduce_fp16`
/// - Step 3 (`0<->1` & `2<->3`): `cudaMemcpyPeerAsync` 0.5× AllGather
///
/// Uses ZERO DDR4, ZERO GPU spin-wait kernels, ZERO `cudaEventSynchronize` in the hot path,
/// and 2 double-buffered slots (`slot = mb & 1`) with dedicated per-slot non-blocking comm streams
/// and `CUDA_EVENT_DISABLE_TIMING` cross-device events (`compute -> event -> comm -> peer_event -> compute`).
pub struct DirectP2pButterflyArState {
    device_ids: Vec<i32>,
    cap_elems: usize,
    is_real_cuda: bool,
    aot: Option<Arc<C202AotSymbols>>,
    ranks: Vec<DirectP2pButterflyRankCuda>,
    slot_epoch: [[CacheAlignedAtomicU64; 4]; DIRECT_P2P_BUTTERFLY_SLOTS],
    auto_slot_seq: [CacheAlignedAtomicU64; 4],
    step1_gate: [[EventEpochGate; 4]; DIRECT_P2P_BUTTERFLY_SLOTS],
    step2_gate: [[EventEpochGate; 4]; DIRECT_P2P_BUTTERFLY_SLOTS],
    step3_gate: [[EventEpochGate; 4]; DIRECT_P2P_BUTTERFLY_SLOTS],
    slot_done_gate: [[EventEpochGate; 4]; DIRECT_P2P_BUTTERFLY_SLOTS],
}

impl std::fmt::Debug for DirectP2pButterflyArState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DirectP2pButterflyArState")
            .field("device_ids", &self.device_ids)
            .field("cap_elems", &self.cap_elems)
            .field("slots", &DIRECT_P2P_BUTTERFLY_SLOTS)
            .field("is_real_cuda", &self.is_real_cuda)
            .finish()
    }
}

impl DirectP2pButterflyArState {
    /// Obtain or initialize the process-wide shared 4-GPU [`DirectP2pButterflyArState`].
    pub fn get_or_init_for_group(
        runtime: &CudaRuntime,
        device_ids: &[i32],
        cap_elems: usize,
    ) -> Result<Arc<Self>> {
        if device_ids.len() != 4 {
            return Err(Sm75Error::InvalidConfig(format!(
                "DirectP2pButterflyArState requires world_size == 4, got {}",
                device_ids.len()
            )));
        }
        let aligned_cap = (cap_elems.max(65_536) + 255) & !255usize;
        let is_real_cuda = !runtime.is_mock();
        let key = device_ids.to_vec();
        let registry = DIRECT_P2P_BUTTERFLY_REGISTRY.get_or_init(|| Mutex::new(HashMap::new()));
        let mut guard = registry.lock();
        if let Some(existing) = guard.get(&key) {
            if existing.cap_elems >= aligned_cap && existing.is_real_cuda == is_real_cuda {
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
            for r in 0..4usize {
                unsafe {
                    enable_peer_access_pair(rt, device_ids[r], device_ids[r ^ 1])?;
                    enable_peer_access_pair(rt, device_ids[r], device_ids[r ^ 2])?;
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
        let mut ranks = Vec::with_capacity(4);
        for &dev in device_ids {
            ranks.push(DirectP2pButterflyRankCuda::create(runtime, dev, half_bytes)?);
        }

        let state = Arc::new(Self {
            device_ids: key.clone(),
            cap_elems: aligned_cap,
            is_real_cuda,
            aot,
            ranks,
            slot_epoch: std::array::from_fn(|_| {
                std::array::from_fn(|_| CacheAlignedAtomicU64::new(0))
            }),
            auto_slot_seq: std::array::from_fn(|_| CacheAlignedAtomicU64::new(0)),
            step1_gate: std::array::from_fn(|_| std::array::from_fn(|_| EventEpochGate::new())),
            step2_gate: std::array::from_fn(|_| std::array::from_fn(|_| EventEpochGate::new())),
            step3_gate: std::array::from_fn(|_| std::array::from_fn(|_| EventEpochGate::new())),
            slot_done_gate: std::array::from_fn(|_| {
                std::array::from_fn(|_| EventEpochGate::new())
            }),
        });
        guard.insert(key, Arc::clone(&state));
        Ok(state)
    }

    #[inline]
    pub fn world_size(&self) -> usize {
        4
    }

    #[inline]
    pub fn cap_elems(&self) -> usize {
        self.cap_elems
    }

    #[inline]
    pub fn device_ids(&self) -> &[i32] {
        &self.device_ids
    }

    /// Non-blocking submission of a 3-step CE-DMA Butterfly AllReduce on `slot = mb & 1`.
    /// Fences `comm_stream[slot]` on `producer_stream`, enqueues all 3 P2P CE-DMA steps and
    /// local FP32 reductions, records `ev_slot_done[slot]`, and returns immediately so
    /// `producer_stream` can overlap the next microbatch's compute before calling [`Self::wait_ticket`].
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
        if rank >= 4 {
            return Err(Sm75Error::InvalidConfig(format!(
                "DirectP2pButterflyArState rank={rank} >= 4"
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
        let cross_peer = rank ^ 2;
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
        let rk_cross = &self.ranks[cross_peer];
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
            self.slot_done_gate[s][pair_peer].wait(prev_ep);
            self.slot_done_gate[s][cross_peer].wait(prev_ep);
            if let Some(rt) = rt_opt {
                cuda_check(
                    (rt.stream_wait_event)(comm_stream, rk_pair.ev_slot_done[s], 0),
                    "cudaStreamWaitEvent(butterfly_prev_pair_done)",
                )?;
                cuda_check(
                    (rt.stream_wait_event)(comm_stream, rk_cross.ev_slot_done[s], 0),
                    "cudaStreamWaitEvent(butterfly_prev_cross_done)",
                )?;
            }
        }

        // 1. Step 1 (0<->1 & 2<->3, 0.5x RS): local D2D own half + CE-DMA push other half -> pair_peer.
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
        self.step1_gate[s][pair_peer].wait(ep);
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

        // 2. Step 2 (0<->2 & 1<->3, 0.5x swap+reduce): CE-DMA push own_buf -> cross_peer's recv2_buf.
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

        // 2b. Wait for cross_peer's Step 2 push -> local lossless FP32 pair reduce.
        self.step2_gate[s][cross_peer].wait(ep);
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

        // 3. Step 3 (0<->1 & 2<->3, 0.5x AG): CE-DMA push reduced own_buf -> pair_peer's ag_recv_buf,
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

        self.step3_gate[s][pair_peer].wait(ep);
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
        cuda_check(
            unsafe { (rt.stream_wait_event)(consume_stream.raw(), ev, 0) },
            "cudaStreamWaitEvent(butterfly_done)",
        )
    }

    /// Execute lossless 3-step CE-DMA Butterfly AllReduce on an explicit slot (`slot = mb & 1`),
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
        if rank >= 4 {
            return Err(Sm75Error::InvalidConfig(format!(
                "DirectP2pButterflyArState rank={rank} >= 4"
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

    /// Lossless 4-GPU 2-step CE-DMA Butterfly `i32` AllGather (Contract `C-402`):
    /// - Step 1 (`0<->1` & `2<->3`): intra-pair `cudaMemcpyPeerAsync` + local own copy
    /// - Step 2 (`0<->2` & `1<->3`): cross-pair dual `cudaMemcpyPeerAsync` carrying both `rank`
    ///   and `rank ^ 1` shards -> local D2D unpack into `[4, shard_i32_elems]` on `out_full_i32`.
    ///
    /// Uses **ZERO DDR4**, **ZERO CPU GPU-sync**, and **ZERO NCCL** on PCIe-Switch full-mesh
    /// hosts; automatically tiles if `shard_i32_elems * 4` exceeds staging buffer capacity.
    ///
    /// # Safety
    /// `in_shard_i32` (`shard_i32_elems` `i32`) and `out_full_i32` (`4 * shard_i32_elems` `i32`)
    /// must be valid device pointers on `rank`'s GPU.
    pub unsafe fn all_gather_i32(
        &self,
        rank: usize,
        in_shard_i32: *const i32,
        out_full_i32: *mut i32,
        shard_i32_elems: usize,
        compute_stream: &CudaStream,
    ) -> Result<()> {
        if rank >= 4 {
            return Err(Sm75Error::InvalidConfig(format!(
                "DirectP2pButterflyArState::all_gather_i32 rank={rank} >= 4"
            )));
        }
        if shard_i32_elems == 0 {
            return Ok(());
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
        let _ = total_shard_bytes.checked_mul(4).ok_or_else(|| {
            Sm75Error::InvalidConfig(
                "DirectP2pButterflyArState::all_gather_i32 total byte overflow".to_string(),
            )
        })?;

        let pair_peer = rank ^ 1;
        let cross_peer = rank ^ 2;
        let diag_peer = rank ^ 3;
        let rk = &self.ranks[rank];
        let rk_pair = &self.ranks[pair_peer];
        let rk_cross = &self.ranks[cross_peer];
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

        let tile_cap_i32 = (rk.recv1_buf[0].cap_bytes / 4).max(1);
        let mut off = 0usize;
        while off < shard_i32_elems {
            let ct_i32 = (shard_i32_elems - off).min(tile_cap_i32);
            let ct_bytes = ct_i32 * 4;
            let seq = self.auto_slot_seq[rank].0.fetch_add(1, Ordering::Relaxed);
            let s = (seq as usize) & (DIRECT_P2P_BUTTERFLY_SLOTS - 1);
            let ep = self.slot_epoch[s][rank].0.fetch_add(1, Ordering::Relaxed) + 1;
            let comm_stream = rk.comm_streams[s];

            let in_tile = in_shard_i32.add(off) as *const c_void;
            let dst_own = (out_full_i32 as *mut u8).add(rank * total_shard_bytes + off * 4)
                as *mut c_void;
            let dst_pair = (out_full_i32 as *mut u8)
                .add(pair_peer * total_shard_bytes + off * 4) as *mut c_void;
            let dst_cross = (out_full_i32 as *mut u8)
                .add(cross_peer * total_shard_bytes + off * 4) as *mut c_void;
            let dst_diag = (out_full_i32 as *mut u8)
                .add(diag_peer * total_shard_bytes + off * 4) as *mut c_void;

            // 0. Fence comm_stream[s] on compute_stream (compute -> ev_in_ready -> comm).
            if let Some(rt) = rt_opt {
                cuda_check(
                    (rt.event_record)(rk.ev_in_ready[s], compute_stream.raw()),
                    "cudaEventRecord(butterfly_ag_i32_in_ready)",
                )?;
                cuda_check(
                    (rt.stream_wait_event)(comm_stream, rk.ev_in_ready[s], 0),
                    "cudaStreamWaitEvent(butterfly_ag_i32_in_ready)",
                )?;
            }

            // 0b. GPU-side slot reuse gate before overwriting peer staging buffers.
            if ep > 1 {
                let prev_ep = ep - 1;
                self.slot_done_gate[s][pair_peer].wait(prev_ep);
                self.slot_done_gate[s][cross_peer].wait(prev_ep);
                if let Some(rt) = rt_opt {
                    cuda_check(
                        (rt.stream_wait_event)(comm_stream, rk_pair.ev_slot_done[s], 0),
                        "cudaStreamWaitEvent(butterfly_ag_i32_prev_pair)",
                    )?;
                    cuda_check(
                        (rt.stream_wait_event)(comm_stream, rk_cross.ev_slot_done[s], 0),
                        "cudaStreamWaitEvent(butterfly_ag_i32_prev_cross)",
                    )?;
                }
            }

            // 1. Step 1 (0<->1 & 2<->3): local own D2D + pair CE-DMA push.
            if (dst_own as usize) != (in_tile as usize) {
                if let Some(rt) = rt_opt {
                    cuda_check(
                        (rt.memcpy_async)(
                            dst_own,
                            in_tile,
                            ct_bytes,
                            CUDA_MEMCPY_DEVICE_TO_DEVICE,
                            comm_stream,
                        ),
                        "cudaMemcpyAsync(butterfly_ag_i32_own)",
                    )?;
                } else {
                    std::ptr::copy(in_tile as *const u8, dst_own as *mut u8, ct_bytes);
                }
            }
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

            self.step1_gate[s][pair_peer].wait(ep);
            if let Some(rt) = rt_opt {
                cuda_check(
                    (rt.stream_wait_event)(comm_stream, rk_pair.ev_step1_sent[s], 0),
                    "cudaStreamWaitEvent(butterfly_ag_i32_step1_recv)",
                )?;
                cuda_check(
                    (rt.memcpy_async)(
                        dst_pair,
                        rk.recv1_buf[s].as_const_void(),
                        ct_bytes,
                        CUDA_MEMCPY_DEVICE_TO_DEVICE,
                        comm_stream,
                    ),
                    "cudaMemcpyAsync(butterfly_ag_i32_pair)",
                )?;
            } else {
                std::ptr::copy(
                    rk.recv1_buf[s].as_const_void() as *const u8,
                    dst_pair as *mut u8,
                    ct_bytes,
                );
            }

            // 2. Step 2 (0<->2 & 1<->3): push both `rank` and `pair_peer` shards to `cross_peer`.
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

            self.step2_gate[s][cross_peer].wait(ep);
            if let Some(rt) = rt_opt {
                cuda_check(
                    (rt.stream_wait_event)(comm_stream, rk_cross.ev_step2_sent[s], 0),
                    "cudaStreamWaitEvent(butterfly_ag_i32_step2_recv)",
                )?;
                cuda_check(
                    (rt.memcpy_async)(
                        dst_cross,
                        rk.recv2_buf[s].as_const_void(),
                        ct_bytes,
                        CUDA_MEMCPY_DEVICE_TO_DEVICE,
                        comm_stream,
                    ),
                    "cudaMemcpyAsync(butterfly_ag_i32_cross)",
                )?;
                cuda_check(
                    (rt.memcpy_async)(
                        dst_diag,
                        rk.ag_recv_buf[s].as_const_void(),
                        ct_bytes,
                        CUDA_MEMCPY_DEVICE_TO_DEVICE,
                        comm_stream,
                    ),
                    "cudaMemcpyAsync(butterfly_ag_i32_diag)",
                )?;
                cuda_check(
                    (rt.event_record)(rk.ev_slot_done[s], comm_stream),
                    "cudaEventRecord(butterfly_ag_i32_done)",
                )?;
                // Fence compute_stream on every tile's comm_stream[s] (slots use distinct streams).
                cuda_check(
                    (rt.stream_wait_event)(compute_stream.raw(), rk.ev_slot_done[s], 0),
                    "cudaStreamWaitEvent(butterfly_ag_i32_done)",
                )?;
            } else {
                std::ptr::copy(
                    rk.recv2_buf[s].as_const_void() as *const u8,
                    dst_cross as *mut u8,
                    ct_bytes,
                );
                std::ptr::copy(
                    rk.ag_recv_buf[s].as_const_void() as *const u8,
                    dst_diag as *mut u8,
                    ct_bytes,
                );
            }
            self.slot_done_gate[s][rank].publish(ep);

            off += ct_i32;
        }
        Ok(())
    }
}

/* ------------------------------------------------------------------------- */
/* 2. AsyncCoarseAr2MbWorker (2-4 Coarse Chunks, 4-Slot Ring, Non-Blocking)  */
/* ------------------------------------------------------------------------- */

/// 4-slot ring for [`AsyncCoarseAr2MbWorker`].
pub const ASYNC_COARSE_AR_2MB_SLOTS: usize = 4;
const ASYNC_COARSE_AR_2MB_SLOT_MASK: usize = ASYNC_COARSE_AR_2MB_SLOTS - 1;
/// Maximum coarse chunk count for [`AsyncCoarseAr2MbWorker`] (`2..=4` coarse chunks).
pub const ASYNC_COARSE_AR_2MB_MAX_CHUNKS: usize = 4;
/// Default coarse chunk count for [`AsyncCoarseAr2MbWorker`] (full-duplex D2H/H2D overlap, 8x fewer barriers).
pub const ASYNC_COARSE_AR_2MB_DEFAULT_CHUNKS: usize = 2;

/// Parse `SM75_ASYNC_COARSE_AR_CHUNKS` clamped to `1..=4` (default: `2`).
pub fn parse_async_coarse_ar_chunks_env(raw: Option<&str>) -> usize {
    match raw.and_then(|s| s.trim().parse::<usize>().ok()) {
        Some(v) => v.clamp(1, ASYNC_COARSE_AR_2MB_MAX_CHUNKS),
        None => ASYNC_COARSE_AR_2MB_DEFAULT_CHUNKS,
    }
}

fn async_coarse_ar_chunks_from_env() -> usize {
    let raw = std::env::var("SM75_ASYNC_COARSE_AR_CHUNKS").ok();
    parse_async_coarse_ar_chunks_env(raw.as_deref())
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
                .unwrap_or_else(|| "AsyncCoarseAr2MbWorker failed".to_string());
            return Err(Sm75Error::Cuda { code: -1, msg });
        }
        Ok(())
    }
}

struct Ar2MbJob {
    rank: usize,
    out_ptr: usize,
    num_elems: usize,
    num_chunks: usize,
    epoch: u64,
    ticket: Arc<Ar2MbTicketState>,
    owner: Weak<AsyncCoarseAr2MbWorker>,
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
    slot_submitted_epoch: [AtomicU64; ASYNC_COARSE_AR_2MB_SLOTS],
}

impl Ar2MbWorkerShared {
    fn new() -> Self {
        Self {
            mu: StdMutex::new(Ar2MbWorkerQueue {
                jobs: VecDeque::new(),
                shutdown: false,
            }),
            cv: Condvar::new(),
            has_work: AtomicBool::new(false),
            shutdown_flag: AtomicBool::new(false),
            queued_epoch: AtomicU64::new(0),
            slot_submitted_epoch: std::array::from_fn(|_| AtomicU64::new(0)),
        }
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
    fn spawn(rank: usize, device_id: i32, is_real_cuda: bool) -> Result<Self> {
        let shared = Arc::new(Ar2MbWorkerShared::new());
        let shared_bg = Arc::clone(&shared);
        let handle = thread::Builder::new()
            .name(format!("sm75-ar2mb-r{rank}"))
            .spawn(move || {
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
                    if let Some(ref msg) = init_err {
                        job.ticket.finish_err(&shared_bg, job.epoch, msg.clone());
                        continue;
                    }
                    let Some(state) = job.owner.upgrade() else {
                        job.ticket.finish_err(
                            &shared_bg,
                            job.epoch,
                            "AsyncCoarseAr2MbWorker dropped before job executed".to_string(),
                        );
                        continue;
                    };
                    let res = unsafe {
                        state.finish_reduce_h2d_impl(
                            job.rank,
                            job.out_ptr as *mut c_void,
                            job.num_elems,
                            job.num_chunks,
                            job.epoch,
                            None,
                        )
                    };
                    match res {
                        Ok(()) => job.ticket.finish_ok(&shared_bg, job.epoch),
                        Err(err) => job
                            .ticket
                            .finish_err(&shared_bg, job.epoch, err.to_string()),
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
            job.ticket.finish_err(
                &self.shared,
                job.epoch,
                "AsyncCoarseAr2MbWorker shut down before job executed".to_string(),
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

/// Async completion ticket returned by [`AsyncCoarseAr2MbWorker::submit_allreduce_fp16`].
pub struct AsyncCoarseAr2MbTicket {
    rank: usize,
    epoch: u64,
    slot: usize,
    async_state: Option<(Arc<Ar2MbWorkerShared>, Arc<Ar2MbTicketState>)>,
}

impl AsyncCoarseAr2MbTicket {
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

static ASYNC_COARSE_AR_2MB_REGISTRY: OnceLock<
    Mutex<HashMap<Vec<i32>, Arc<AsyncCoarseAr2MbWorker>>>,
> = OnceLock::new();

/// Non-blocking 2-MB Full AllReduce async worker using **2–4 coarse chunks** (Contract `C-202`),
/// replacing 16-chunk synchronous `HOST_PINNED_AR_CHUNKS=16` on `HostPinnedAllReduceState`
/// while preserving 100% lossless balanced FP32 SIMD `(a+b)+(c+d)` accuracy and cutting barrier
/// traffic by 4–16×.
pub struct AsyncCoarseAr2MbWorker {
    // Declared FIRST so worker threads shut down and join before pinned/CUDA resources drop.
    workers: [Mutex<Option<Ar2MbBgWorker>>; MAX_P2P_PEERS],
    device_ids: Vec<i32>,
    world_size: usize,
    cap_elems: usize,
    is_real_cuda: bool,
    async_enabled: AtomicBool,
    num_chunks: AtomicUsize,
    host_in: [Vec<PortablePinnedBytes>; ASYNC_COARSE_AR_2MB_SLOTS],
    host_out: [PortablePinnedBytes; ASYNC_COARSE_AR_2MB_SLOTS],
    ranks: Vec<HostPinnedRankCuda<ASYNC_COARSE_AR_2MB_MAX_CHUNKS, ASYNC_COARSE_AR_2MB_SLOTS>>,
    rank_epoch: [CacheAlignedAtomicU64; MAX_P2P_PEERS],
    d2h_ready: Box<
        [[[CacheAlignedAtomicU64; MAX_P2P_PEERS]; ASYNC_COARSE_AR_2MB_MAX_CHUNKS];
            ASYNC_COARSE_AR_2MB_SLOTS],
    >,
    reduce_ready: Box<
        [[[CacheAlignedAtomicU64; MAX_P2P_PEERS]; ASYNC_COARSE_AR_2MB_MAX_CHUNKS];
            ASYNC_COARSE_AR_2MB_SLOTS],
    >,
    slot_h2d_done: Box<[[CacheAlignedAtomicU64; MAX_P2P_PEERS]; ASYNC_COARSE_AR_2MB_SLOTS]>,
}

impl std::fmt::Debug for AsyncCoarseAr2MbWorker {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AsyncCoarseAr2MbWorker")
            .field("device_ids", &self.device_ids)
            .field("world_size", &self.world_size)
            .field("cap_elems", &self.cap_elems)
            .field("num_chunks", &self.num_chunks())
            .field("async_enabled", &self.async_enabled())
            .field("is_real_cuda", &self.is_real_cuda)
            .finish()
    }
}

impl AsyncCoarseAr2MbWorker {
    /// Obtain or initialize the process-wide shared [`AsyncCoarseAr2MbWorker`] for `device_ids`
    /// (`world_size in {2, 4, 8}`).
    pub fn get_or_init_for_group(
        runtime: &CudaRuntime,
        device_ids: &[i32],
        cap_elems: usize,
    ) -> Result<Arc<Self>> {
        let tp = device_ids.len();
        if !matches!(tp, 2 | 4 | 8) {
            return Err(Sm75Error::InvalidConfig(format!(
                "AsyncCoarseAr2MbWorker requires world_size in {{2, 4, 8}}, got {tp}"
            )));
        }
        let aligned_cap = (cap_elems.max(65_536) + 255) & !255usize;
        let is_real_cuda = !runtime.is_mock();
        let key = device_ids.to_vec();
        let registry = ASYNC_COARSE_AR_2MB_REGISTRY.get_or_init(|| Mutex::new(HashMap::new()));
        let mut guard = registry.lock();
        if let Some(existing) = guard.get(&key) {
            if existing.cap_elems >= aligned_cap && existing.is_real_cuda == is_real_cuda {
                return Ok(Arc::clone(existing));
            }
        }

        let buf_bytes = aligned_cap.checked_mul(2).ok_or_else(|| {
            Sm75Error::InvalidConfig("AsyncCoarseAr2MbWorker cap_elems overflow".to_string())
        })?;
        let mut host_in_slots = Vec::with_capacity(ASYNC_COARSE_AR_2MB_SLOTS);
        for _ in 0..ASYNC_COARSE_AR_2MB_SLOTS {
            let mut slot_vec = Vec::with_capacity(tp);
            for _ in 0..tp {
                slot_vec.push(PortablePinnedBytes::allocate(runtime, buf_bytes)?);
            }
            host_in_slots.push(slot_vec);
        }
        let host_in: [Vec<PortablePinnedBytes>; ASYNC_COARSE_AR_2MB_SLOTS] = host_in_slots
            .try_into()
            .map_err(|_| Sm75Error::InvalidConfig("ar2mb host_in slot init failed".into()))?;

        let mut host_out_slots = Vec::with_capacity(ASYNC_COARSE_AR_2MB_SLOTS);
        for _ in 0..ASYNC_COARSE_AR_2MB_SLOTS {
            host_out_slots.push(PortablePinnedBytes::allocate(runtime, buf_bytes)?);
        }
        let host_out: [PortablePinnedBytes; ASYNC_COARSE_AR_2MB_SLOTS] = host_out_slots
            .try_into()
            .map_err(|_| Sm75Error::InvalidConfig("ar2mb host_out slot init failed".into()))?;

        let mut ranks = Vec::with_capacity(tp);
        for &dev in device_ids {
            ranks.push(HostPinnedRankCuda::create(runtime, dev)?);
        }

        let d2h_ready = Box::new(std::array::from_fn(|_| {
            std::array::from_fn(|_| std::array::from_fn(|_| CacheAlignedAtomicU64::new(0)))
        }));
        let reduce_ready = Box::new(std::array::from_fn(|_| {
            std::array::from_fn(|_| std::array::from_fn(|_| CacheAlignedAtomicU64::new(0)))
        }));
        let slot_h2d_done = Box::new(std::array::from_fn(|_| {
            std::array::from_fn(|_| CacheAlignedAtomicU64::new(0))
        }));

        let state = Arc::new(Self {
            workers: std::array::from_fn(|_| Mutex::new(None)),
            device_ids: key.clone(),
            world_size: tp,
            cap_elems: aligned_cap,
            is_real_cuda,
            async_enabled: AtomicBool::new(host_comm_async_from_env()),
            num_chunks: AtomicUsize::new(async_coarse_ar_chunks_from_env()),
            host_in,
            host_out,
            ranks,
            rank_epoch: std::array::from_fn(|_| CacheAlignedAtomicU64::new(0)),
            d2h_ready,
            reduce_ready,
            slot_h2d_done,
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
    pub fn ring_slots(&self) -> usize {
        ASYNC_COARSE_AR_2MB_SLOTS
    }

    #[inline]
    pub fn device_ids(&self) -> &[i32] {
        &self.device_ids
    }

    #[inline]
    pub fn num_chunks(&self) -> usize {
        self.num_chunks.load(Ordering::Acquire)
    }

    pub fn set_num_chunks(&self, chunks: usize) {
        self.num_chunks.store(
            chunks.clamp(1, ASYNC_COARSE_AR_2MB_MAX_CHUNKS),
            Ordering::Release,
        );
    }

    #[inline]
    pub fn async_enabled(&self) -> bool {
        self.async_enabled.load(Ordering::Acquire)
    }

    pub fn set_async_enabled(&self, enabled: bool) {
        self.async_enabled.store(enabled, Ordering::Release);
    }

    #[inline]
    fn effective_chunks(&self, num_elems: usize) -> usize {
        if num_elems == 0 {
            0
        } else if num_elems < 65_536 {
            1
        } else {
            self.num_chunks
                .load(Ordering::Acquire)
                .clamp(1, ASYNC_COARSE_AR_2MB_MAX_CHUNKS)
        }
    }

    fn get_or_spawn_worker(&self, rank: usize) -> Result<Arc<Ar2MbWorkerShared>> {
        let mut guard = self.workers[rank].lock();
        if let Some(worker) = guard.as_ref() {
            return Ok(Arc::clone(&worker.shared));
        }
        let worker = Ar2MbBgWorker::spawn(rank, self.device_ids[rank], self.is_real_cuda)?;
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
            let prev_submitted = shared.slot_submitted_epoch[slot].load(Ordering::Acquire);
            if prev_submitted > 0 {
                shared.wait_for_queued_epoch(prev_submitted);
            }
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

    unsafe fn begin_d2h_impl(
        &self,
        rank: usize,
        in_ptr: *const c_void,
        num_elems: usize,
        num_chunks: usize,
        compute_stream: &CudaStream,
    ) -> Result<u64> {
        let tp = self.world_size;
        let epoch = self.rank_epoch[rank].0.fetch_add(1, Ordering::Relaxed) + 1;
        let slot = (epoch as usize) & ASYNC_COARSE_AR_2MB_SLOT_MASK;
        self.wait_worker_slot_if_spawned(rank, slot);

        // Ring wraparound safety: verify ALL peers finished `prev_ep` H2D before reusing `slot`.
        if epoch > ASYNC_COARSE_AR_2MB_SLOTS as u64 {
            let prev_ep = epoch - ASYNC_COARSE_AR_2MB_SLOTS as u64;
            if self.is_real_cuda {
                let rt = standalone_cudart().ok_or_else(|| Sm75Error::Cuda {
                    code: -1,
                    msg: "libcudart.so unavailable in AsyncCoarseAr2MbWorker::begin_d2h"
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
                while self.slot_h2d_done[slot][peer].0.load(Ordering::Acquire) < prev_ep {
                    std::hint::spin_loop();
                }
            }
        }

        let dst_base = self.host_in[slot][rank].as_mut_void();
        if self.is_real_cuda {
            let rt = standalone_cudart().ok_or_else(|| Sm75Error::Cuda {
                code: -1,
                msg: "libcudart.so unavailable in AsyncCoarseAr2MbWorker::begin_d2h".to_string(),
            })?;
            let rk = &self.ranks[rank];
            cuda_check(
                (rt.event_record)(rk.ev_ready, compute_stream.raw()),
                "cudaEventRecord(ar2mb_ready)",
            )?;
            cuda_check(
                (rt.stream_wait_event)(rk.stream_d2h, rk.ev_ready, 0),
                "cudaStreamWaitEvent(ar2mb_d2h)",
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
                        "cudaMemcpyAsync(ar2mb_d2h)",
                    )?;
                }
                cuda_check(
                    (rt.event_record)(rk.ev_d2h[slot][c], rk.stream_d2h),
                    "cudaEventRecord(ar2mb_d2h_chunk)",
                )?;
            }
        } else {
            std::ptr::copy_nonoverlapping(
                in_ptr as *const u8,
                dst_base as *mut u8,
                num_elems * 2,
            );
        }
        Ok(epoch)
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
        let slot = (epoch as usize) & ASYNC_COARSE_AR_2MB_SLOT_MASK;
        let mut in_ptrs = [std::ptr::null::<u16>(); MAX_P2P_PEERS];
        for r in 0..tp {
            in_ptrs[r] = self.host_in[slot][r].as_const_u16();
        }
        let host_out_u16 = self.host_out[slot].as_mut_u16();
        let host_out_void = self.host_out[slot].as_const_void();
        let rt_opt = if self.is_real_cuda {
            Some(standalone_cudart().ok_or_else(|| Sm75Error::Cuda {
                code: -1,
                msg: "libcudart.so unavailable in AsyncCoarseAr2MbWorker::finish".to_string(),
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
            for peer in 0..tp {
                while self.d2h_ready[slot][c][peer].0.load(Ordering::Acquire) < epoch {
                    std::hint::spin_loop();
                }
            }

            let (rel_s, rel_e) = compute_aligned_chunk_bounds(c_len, tp, rank, 16);
            let slice_start = c_start + rel_s;
            let slice_len = rel_e - rel_s;
            if slice_len > 0 {
                dispatch_reduce_f16_balanced(&in_ptrs[..tp], host_out_u16, slice_start, slice_len);
            }

            self.reduce_ready[slot][c][rank]
                .0
                .store(epoch, Ordering::Release);
            for peer in 0..tp {
                while self.reduce_ready[slot][c][peer].0.load(Ordering::Acquire) < epoch {
                    std::hint::spin_loop();
                }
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

    /// Submit a non-blocking 2–4 coarse-chunk Full AR to this rank's dedicated background worker
    /// thread (`sm75-ar2mb-r{rank}`). Returns immediately after queueing D2H so the GPU worker
    /// thread can launch the sibling microbatch's compute before calling [`Self::wait_ticket`].
    ///
    /// # Safety
    /// `in_ptr` and `out_ptr` must be valid for `num_elems` FP16 elements on rank's GPU.
    pub unsafe fn submit_allreduce_fp16(
        self: &Arc<Self>,
        rank: usize,
        in_ptr: *const c_void,
        out_ptr: *mut c_void,
        num_elems: usize,
        compute_stream: &CudaStream,
    ) -> Result<AsyncCoarseAr2MbTicket> {
        if rank >= self.world_size {
            return Err(Sm75Error::InvalidConfig(format!(
                "AsyncCoarseAr2MbWorker rank={rank} >= world_size={}",
                self.world_size
            )));
        }
        if num_elems == 0 {
            return Ok(AsyncCoarseAr2MbTicket {
                rank,
                epoch: 0,
                slot: 0,
                async_state: None,
            });
        }
        if num_elems > self.cap_elems {
            self.allreduce_fp16(rank, in_ptr, out_ptr, num_elems, compute_stream)?;
            return Ok(AsyncCoarseAr2MbTicket {
                rank,
                epoch: 0,
                slot: 0,
                async_state: None,
            });
        }

        let num_chunks = self.effective_chunks(num_elems);
        if !self.async_enabled() {
            let epoch =
                self.begin_d2h_impl(rank, in_ptr, num_elems, num_chunks, compute_stream)?;
            self.finish_reduce_h2d_impl(
                rank,
                out_ptr,
                num_elems,
                num_chunks,
                epoch,
                Some(compute_stream),
            )?;
            return Ok(AsyncCoarseAr2MbTicket {
                rank,
                epoch,
                slot: (epoch as usize) & ASYNC_COARSE_AR_2MB_SLOT_MASK,
                async_state: None,
            });
        }

        let shared = self.get_or_spawn_worker(rank)?;
        let epoch = self.begin_d2h_impl(rank, in_ptr, num_elems, num_chunks, compute_stream)?;
        let slot = (epoch as usize) & ASYNC_COARSE_AR_2MB_SLOT_MASK;
        let ticket = Arc::new(Ar2MbTicketState::new());
        {
            let mut guard = shared.mu.lock().unwrap_or_else(|e| e.into_inner());
            guard.jobs.push_back(Ar2MbJob {
                rank,
                out_ptr: out_ptr as usize,
                num_elems,
                num_chunks,
                epoch,
                ticket: Arc::clone(&ticket),
                owner: Arc::downgrade(self),
            });
            shared.slot_submitted_epoch[slot].store(epoch, Ordering::Release);
            shared.has_work.store(true, Ordering::Release);
            shared.cv.notify_all();
        }
        Ok(AsyncCoarseAr2MbTicket {
            rank,
            epoch,
            slot,
            async_state: Some((shared, ticket)),
        })
    }

    /// Wait until the background worker has queued H2D and recorded `ev_done[slot]`, then fence
    /// `consume_stream` on `ev_done[slot]` via `cudaStreamWaitEvent` (zero host stall on H2D).
    pub fn wait_ticket(
        &self,
        ticket: AsyncCoarseAr2MbTicket,
        consume_stream: &CudaStream,
    ) -> Result<()> {
        let Some((shared, state)) = ticket.async_state else {
            return Ok(());
        };
        state.wait_queued(&shared)?;
        if self.is_real_cuda {
            let rt = standalone_cudart().ok_or_else(|| Sm75Error::Cuda {
                code: -1,
                msg: "libcudart.so unavailable in AsyncCoarseAr2MbWorker::wait_ticket".to_string(),
            })?;
            cuda_check(
                unsafe {
                    (rt.stream_wait_event)(
                        consume_stream.raw(),
                        self.ranks[ticket.rank].ev_done[ticket.slot],
                        0,
                    )
                },
                "cudaStreamWaitEvent(ar2mb_ticket)",
            )?;
        }
        Ok(())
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

    /// Lossless bitwise-exact `i32` AllGather (Contract `C-402`) reusing `host_in` pinned ring
    /// buffers (`world_size in {2, 4, 8}`, zero extra RAM, zero NCCL fallback, auto-tiled for
    /// arbitrary `shard_i32_elems`).
    ///
    /// # Safety
    /// `in_shard_i32` (`shard_i32_elems` `i32`) and `out_full_i32`
    /// (`shard_i32_elems * world_size` `i32`) must be valid device pointers on `rank`'s GPU.
    pub unsafe fn all_gather_i32(
        &self,
        rank: usize,
        in_shard_i32: *const i32,
        out_full_i32: *mut i32,
        shard_i32_elems: usize,
        compute_stream: &CudaStream,
    ) -> Result<()> {
        let tp = self.world_size;
        if rank >= tp {
            return Err(Sm75Error::InvalidConfig(format!(
                "AsyncCoarseAr2MbWorker::all_gather_i32 rank={rank} >= world_size={tp}"
            )));
        }
        if shard_i32_elems == 0 {
            return Ok(());
        }
        if in_shard_i32.is_null() || out_full_i32.is_null() {
            return Err(Sm75Error::InvalidConfig(
                "AsyncCoarseAr2MbWorker::all_gather_i32 null pointer".to_string(),
            ));
        }
        let total_shard_bytes = shard_i32_elems.checked_mul(4).ok_or_else(|| {
            Sm75Error::InvalidConfig(
                "AsyncCoarseAr2MbWorker::all_gather_i32 byte overflow".to_string(),
            )
        })?;
        let _ = total_shard_bytes.checked_mul(tp).ok_or_else(|| {
            Sm75Error::InvalidConfig(
                "AsyncCoarseAr2MbWorker::all_gather_i32 total byte overflow".to_string(),
            )
        })?;

        self.wait_all_worker_slots_if_spawned(rank);
        let rt_opt = if self.is_real_cuda {
            let rt = standalone_cudart().ok_or_else(|| Sm75Error::Cuda {
                code: -1,
                msg: "libcudart.so unavailable in AsyncCoarseAr2MbWorker::all_gather_i32"
                    .to_string(),
            })?;
            ensure_current_device(rt, self.device_ids[rank])?;
            Some(rt)
        } else {
            None
        };

        let tile_cap_i32 = (self.cap_elems / 2).max(1);
        let rk = &self.ranks[rank];
        let mut off = 0usize;
        let mut last_slot: Option<usize> = None;
        while off < shard_i32_elems {
            let ct_i32 = (shard_i32_elems - off).min(tile_cap_i32);
            let ct_bytes = ct_i32 * 4;
            let in_tile = in_shard_i32.add(off) as *const c_void;

            let epoch = self.rank_epoch[rank].0.fetch_add(1, Ordering::Relaxed) + 1;
            let slot = (epoch as usize) & ASYNC_COARSE_AR_2MB_SLOT_MASK;

            if epoch > ASYNC_COARSE_AR_2MB_SLOTS as u64 {
                let prev_ep = epoch - ASYNC_COARSE_AR_2MB_SLOTS as u64;
                if let Some(rt) = rt_opt {
                    fast_event_sync(
                        rt,
                        rk.ev_done[slot],
                        "cudaEventSynchronize(ar2mb_ag_i32_prev_slot_done)",
                    )?;
                }
                self.slot_h2d_done[slot][rank]
                    .0
                    .store(prev_ep, Ordering::Release);
                for peer in 0..tp {
                    while self.slot_h2d_done[slot][peer].0.load(Ordering::Acquire) < prev_ep {
                        std::hint::spin_loop();
                    }
                }
            }

            let host_dst = self.host_in[slot][rank].as_mut_void();
            if let Some(rt) = rt_opt {
                cuda_check(
                    (rt.event_record)(rk.ev_ready, compute_stream.raw()),
                    "cudaEventRecord(ar2mb_ag_i32_ready)",
                )?;
                cuda_check(
                    (rt.stream_wait_event)(rk.stream_d2h, rk.ev_ready, 0),
                    "cudaStreamWaitEvent(ar2mb_ag_i32_d2h)",
                )?;
                cuda_check(
                    (rt.memcpy_async)(
                        host_dst,
                        in_tile,
                        ct_bytes,
                        CUDA_MEMCPY_DEVICE_TO_HOST,
                        rk.stream_d2h,
                    ),
                    "cudaMemcpyAsync(ar2mb_ag_i32_d2h)",
                )?;
                cuda_check(
                    (rt.event_record)(rk.ev_d2h[slot][0], rk.stream_d2h),
                    "cudaEventRecord(ar2mb_ag_i32_d2h_done)",
                )?;
                fast_event_sync(
                    rt,
                    rk.ev_d2h[slot][0],
                    "cudaEventSynchronize(ar2mb_ag_i32_d2h)",
                )?;
            } else {
                std::ptr::copy_nonoverlapping(in_tile as *const u8, host_dst as *mut u8, ct_bytes);
            }

            self.d2h_ready[slot][0][rank]
                .0
                .store(epoch, Ordering::Release);
            for peer in 0..tp {
                while self.d2h_ready[slot][0][peer].0.load(Ordering::Acquire) < epoch {
                    std::hint::spin_loop();
                }
            }

            for p in 0..tp {
                let src = self.host_in[slot][p].as_const_void();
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
                        "cudaMemcpyAsync(ar2mb_ag_i32_h2d)",
                    )?;
                } else {
                    std::ptr::copy_nonoverlapping(src as *const u8, dst as *mut u8, ct_bytes);
                }
            }

            if let Some(rt) = rt_opt {
                cuda_check(
                    (rt.event_record)(rk.ev_done[slot], rk.stream_h2d),
                    "cudaEventRecord(ar2mb_ag_i32_done)",
                )?;
            }
            last_slot = Some(slot);
            off += ct_i32;
        }

        if let (Some(ls), Some(rt)) = (last_slot, rt_opt) {
            cuda_check(
                (rt.stream_wait_event)(compute_stream.raw(), rk.ev_done[ls], 0),
                "cudaStreamWaitEvent(ar2mb_ag_i32_done)",
            )?;
        }
        Ok(())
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

struct HierJob {
    rank: usize,
    slot: usize,
    epoch: u64,
    out_ptr: usize,
    num_elems: usize,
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
    fn spawn(rank: usize, device_id: i32, is_real_cuda: bool) -> Result<Self> {
        let shared = Arc::new(HierWorkerShared::new());
        let shared_bg = Arc::clone(&shared);
        let handle = thread::Builder::new()
            .name(format!("sm75-hier-r{rank}"))
            .spawn(move || {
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
                    let res = unsafe {
                        state.finish_step2_step3_impl(
                            job.rank,
                            job.slot,
                            job.epoch,
                            job.out_ptr as *mut c_void,
                            job.num_elems,
                            None,
                        )
                    };
                    match res {
                        Ok(()) => job.ticket.finish_ok(&shared_bg, job.slot, job.epoch),
                        Err(err) => {
                            job.ticket
                                .finish_err(&shared_bg, job.slot, job.epoch, err.to_string())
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

/// Async completion ticket returned by [`HierPairP2pHostPinnedState::submit_allreduce_fp16_slot`].
pub struct HierPairP2pTicket {
    rank: usize,
    slot: usize,
    epoch: u64,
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
        self.async_state.is_none()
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
                cuda_check(
                    unsafe {
                        (rt.stream_create_with_flags)(
                            &mut res.comm_streams[s],
                            CUDA_STREAM_NON_BLOCKING,
                        )
                    },
                    "cudaStreamCreateWithFlags(hier_comm)",
                )?;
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

/// 2-Level Hierarchical Pair-P2P + HostPinned Lossless FP16+FP32 AllReduce (Contract `C-202`):
/// - Step 1 (`0<->1` & `2<->3`): intra-pair `cudaMemcpyPeerAsync` 0.5× + `sm75_p2p_pair_reduce_fp16`
/// - Step 2 (`0<->2` & `1<->3`): cross-pair 0.5× async HostPinned swap + SIMD FP32 sum (halves DDR4!)
/// - Step 3 (`0<->1` & `2<->3`): intra-pair `cudaMemcpyPeerAsync` 0.5× AllGather
///
/// Only requires intra-pair P2P (`0<->1`, `2<->3`); supports non-blocking submission via
/// dedicated per-rank async workers (`sm75-hier-r{rank}`) and 2 double-buffered slots (`mb & 1`).
pub struct HierPairP2pHostPinnedState {
    // Declared FIRST so worker threads shut down and join before pinned/CUDA resources drop.
    workers: [Mutex<Option<HierBgWorker>>; 4],
    device_ids: Vec<i32>,
    cap_elems: usize,
    is_real_cuda: bool,
    async_enabled: AtomicBool,
    aot: Option<Arc<C202AotSymbols>>,
    ranks: Vec<HierPairP2pRankCuda>,
    host_in: [[PortablePinnedBytes; 4]; HIER_PAIR_P2P_SLOTS],
    host_out: [[PortablePinnedBytes; 2]; HIER_PAIR_P2P_SLOTS],
    slot_epoch: [[CacheAlignedAtomicU64; 4]; HIER_PAIR_P2P_SLOTS],
    auto_slot_seq: [CacheAlignedAtomicU64; 4],
    step1_gate: [[EventEpochGate; 4]; HIER_PAIR_P2P_SLOTS],
    d2h_gate: [[EventEpochGate; 4]; HIER_PAIR_P2P_SLOTS],
    reduce_gate: [[EventEpochGate; 4]; HIER_PAIR_P2P_SLOTS],
    step3_gate: [[EventEpochGate; 4]; HIER_PAIR_P2P_SLOTS],
    slot_done_gate: [[EventEpochGate; 4]; HIER_PAIR_P2P_SLOTS],
    host_free_gate: [[EventEpochGate; 4]; HIER_PAIR_P2P_SLOTS],
}

impl std::fmt::Debug for HierPairP2pHostPinnedState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HierPairP2pHostPinnedState")
            .field("device_ids", &self.device_ids)
            .field("cap_elems", &self.cap_elems)
            .field("slots", &HIER_PAIR_P2P_SLOTS)
            .field("async_enabled", &self.async_enabled())
            .field("is_real_cuda", &self.is_real_cuda)
            .finish()
    }
}

impl HierPairP2pHostPinnedState {
    /// Obtain or initialize the process-wide shared 4-GPU [`HierPairP2pHostPinnedState`].
    pub fn get_or_init_for_group(
        runtime: &CudaRuntime,
        device_ids: &[i32],
        cap_elems: usize,
    ) -> Result<Arc<Self>> {
        if device_ids.len() != 4 {
            return Err(Sm75Error::InvalidConfig(format!(
                "HierPairP2pHostPinnedState requires world_size == 4, got {}",
                device_ids.len()
            )));
        }
        let aligned_cap = (cap_elems.max(65_536) + 255) & !255usize;
        let is_real_cuda = !runtime.is_mock();
        let key = device_ids.to_vec();
        let registry = HIER_PAIR_P2P_REGISTRY.get_or_init(|| Mutex::new(HashMap::new()));
        let mut guard = registry.lock();
        if let Some(existing) = guard.get(&key) {
            if existing.cap_elems >= aligned_cap && existing.is_real_cuda == is_real_cuda {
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
            // Only intra-pair P2P (0<->1 and 2<->3) is required!
            for r in 0..4usize {
                unsafe {
                    enable_peer_access_pair(rt, device_ids[r], device_ids[r ^ 1])?;
                }
            }
            Some(syms)
        } else {
            None
        };

        let half_cap = ((aligned_cap / 2) + 255) & !255usize;
        let half_bytes = half_cap.checked_mul(2).ok_or_else(|| {
            Sm75Error::InvalidConfig("HierPairP2pHostPinnedState cap_elems overflow".to_string())
        })?;
        let mut ranks = Vec::with_capacity(4);
        for &dev in device_ids {
            ranks.push(HierPairP2pRankCuda::create(runtime, dev, half_bytes)?);
        }

        let host_in = [
            [
                PortablePinnedBytes::allocate(runtime, half_bytes)?,
                PortablePinnedBytes::allocate(runtime, half_bytes)?,
                PortablePinnedBytes::allocate(runtime, half_bytes)?,
                PortablePinnedBytes::allocate(runtime, half_bytes)?,
            ],
            [
                PortablePinnedBytes::allocate(runtime, half_bytes)?,
                PortablePinnedBytes::allocate(runtime, half_bytes)?,
                PortablePinnedBytes::allocate(runtime, half_bytes)?,
                PortablePinnedBytes::allocate(runtime, half_bytes)?,
            ],
        ];
        let host_out = [
            [
                PortablePinnedBytes::allocate(runtime, half_bytes)?,
                PortablePinnedBytes::allocate(runtime, half_bytes)?,
            ],
            [
                PortablePinnedBytes::allocate(runtime, half_bytes)?,
                PortablePinnedBytes::allocate(runtime, half_bytes)?,
            ],
        ];

        let state = Arc::new(Self {
            workers: std::array::from_fn(|_| Mutex::new(None)),
            device_ids: key.clone(),
            cap_elems: aligned_cap,
            is_real_cuda,
            async_enabled: AtomicBool::new(host_comm_async_from_env()),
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
        4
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
        let worker = HierBgWorker::spawn(rank, self.device_ids[rank], self.is_real_cuda)?;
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
        let pair_peer = rank ^ 1;
        let cross_peer = rank ^ 2;
        let (half0_len, half1_len) = compute_butterfly_half_split(num_elems);
        let (own_off, own_len, other_off, other_len) = if (rank & 1) == 0 {
            (0usize, half0_len, half0_len, half1_len)
        } else {
            (half0_len, half1_len, 0usize, half0_len)
        };
        let own_bytes = own_len * 2;
        let other_bytes = other_len * 2;
        let half_id = rank & 1;
        let lo_rank = half_id;
        let hi_rank = half_id + 2;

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

        // Step 2b: Wait for 0.5x D2H -> cross-pair rendezvous -> parallel 2-way SIMD FP32 reduce -> 0.5x H2D.
        if let Some(rt) = rt_opt {
            fast_event_sync(rt, rk.ev_d2h[slot], "cudaEventSynchronize(hier_step2_d2h)")?;
        }
        self.d2h_gate[slot][rank].publish(ep);
        self.d2h_gate[slot][cross_peer].wait(ep);

        if own_len > 0 {
            let split = (((own_len / 2) + 15) & !15usize).min(own_len);
            let (s_off, s_len) = if rank == lo_rank {
                (0usize, split)
            } else {
                (split, own_len - split)
            };
            if s_len > 0 {
                let inputs = [
                    self.host_in[slot][lo_rank].as_const_u16(),
                    self.host_in[slot][hi_rank].as_const_u16(),
                ];
                dispatch_reduce_f16_balanced(
                    &inputs,
                    self.host_out[slot][half_id].as_mut_u16(),
                    s_off,
                    s_len,
                );
            }
        }
        self.reduce_gate[slot][rank].publish(ep);
        self.reduce_gate[slot][cross_peer].wait(ep);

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

        // Step 3 (0<->1 & 2<->3, 0.5x AG): push own_buf -> pair_peer's ag_recv_buf + unpack both halves.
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

        self.step3_gate[slot][pair_peer].wait(ep);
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

    /// Submit a non-blocking 2-level Hierarchical Pair-P2P + HostPinned AllReduce on `slot = mb & 1`.
    /// Enqueues Step 1 pair CE-DMA + local FP32 reduce + Step 2a 0.5× D2H non-blockingly, then
    /// delegates Step 2b + Step 3 to `sm75-hier-r{rank}` (when `async_enabled`).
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
        if rank >= 4 {
            return Err(Sm75Error::InvalidConfig(format!(
                "HierPairP2pHostPinnedState rank={rank} >= 4"
            )));
        }
        let s = slot & (HIER_PAIR_P2P_SLOTS - 1);
        if num_elems == 0 {
            return Ok(HierPairP2pTicket {
                rank,
                slot: s,
                epoch: 0,
                async_state: None,
            });
        }
        if num_elems > self.cap_elems {
            self.allreduce_fp16_slot(rank, in_ptr, out_ptr, num_elems, s, producer_stream)?;
            return Ok(HierPairP2pTicket {
                rank,
                slot: s,
                epoch: 0,
                async_state: None,
            });
        }

        // Ensure any prior background job on slot `s` finished queueing before touching `comm_streams[s]`.
        self.wait_worker_slot_if_spawned(rank, s);

        let ep = self.slot_epoch[s][rank].0.fetch_add(1, Ordering::Relaxed) + 1;
        let pair_peer = rank ^ 1;
        let cross_peer = rank ^ 2;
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
                msg: "libcudart.so unavailable in HierPairP2pHostPinnedState::submit".to_string(),
            })?;
            ensure_current_device(rt, rk.device_id)?;
            Some(rt)
        } else {
            None
        };

        // Slot reuse safety (`ep > 1`): GPU wait on pair_peer P2P buffers + host wait on cross_peer pinned RAM.
        if ep > 1 {
            let prev_ep = ep - 1;
            self.slot_done_gate[s][pair_peer].wait(prev_ep);
            if let Some(rt) = rt_opt {
                cuda_check(
                    (rt.stream_wait_event)(comm_stream, rk_pair.ev_slot_done[s], 0),
                    "cudaStreamWaitEvent(hier_prev_pair_done)",
                )?;
                fast_event_sync(rt, rk.ev_slot_done[s], "cudaEventSynchronize(hier_prev_done)")?;
            }
            self.host_free_gate[s][rank].publish(prev_ep);
            self.host_free_gate[s][cross_peer].wait(prev_ep);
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

        // Step 1 (0<->1 & 2<->3, 0.5x RS): local D2D own half + CE-DMA push other half -> pair_peer.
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

        self.step1_gate[s][pair_peer].wait(ep);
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

        // Step 2a: Enqueue 0.5x async D2H `own_buf -> host_in[s][rank]` + record `ev_d2h[s]`.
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

        if !self.async_enabled() {
            self.finish_step2_step3_impl(rank, s, ep, out_ptr, num_elems, Some(producer_stream))?;
            return Ok(HierPairP2pTicket {
                rank,
                slot: s,
                epoch: ep,
                async_state: None,
            });
        }

        let shared = self.get_or_spawn_worker(rank)?;
        let ticket = Arc::new(HierTicketState::new());
        {
            let mut guard = shared.mu.lock().unwrap_or_else(|e| e.into_inner());
            guard.jobs.push_back(HierJob {
                rank,
                slot: s,
                epoch: ep,
                out_ptr: out_ptr as usize,
                num_elems,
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
        let Some((shared, state)) = ticket.async_state else {
            return Ok(());
        };
        state.wait_queued(&shared)?;
        if self.is_real_cuda {
            let rt = standalone_cudart().ok_or_else(|| Sm75Error::Cuda {
                code: -1,
                msg: "libcudart.so unavailable in HierPairP2pHostPinnedState::wait_ticket"
                    .to_string(),
            })?;
            cuda_check(
                unsafe {
                    (rt.stream_wait_event)(
                        consume_stream.raw(),
                        self.ranks[ticket.rank].ev_slot_done[ticket.slot],
                        0,
                    )
                },
                "cudaStreamWaitEvent(hier_ticket)",
            )?;
        }
        Ok(())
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
        if rank >= 4 {
            return Err(Sm75Error::InvalidConfig(format!(
                "HierPairP2pHostPinnedState rank={rank} >= 4"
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

    /// Return `true` when 4-GPU [`HierPairP2pHostPinnedState`] should be enabled for this host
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

    /// Lossless 4-GPU 2-level Pair-P2P CE-DMA + Cross-Pair HostPinned `i32` AllGather
    /// (Contract `C-402`):
    /// - Step 1 (`0<->1` & `2<->3`): intra-pair `cudaMemcpyPeerAsync` + 1× D2H + local own copy
    /// - Step 2 (`0<->2` & `1<->3`): cross-pair 1× H2D from `host_in[s][rank ^ 2]`
    /// - Step 3 (`0<->1` & `2<->3`): intra-pair `cudaMemcpyPeerAsync` forward to `rank ^ 1`
    ///
    /// Cuts host DDR4 traffic by **2.5×** vs flat HostPinned AG (1× D2H + 1× H2D per rank),
    /// only requires intra-pair P2P (`0<->1` & `2<->3`), zero NCCL fallback, and automatically
    /// tiles when `shard_i32_elems * 4` exceeds staging buffer capacity.
    ///
    /// # Safety
    /// `in_shard_i32` (`shard_i32_elems` `i32`) and `out_full_i32` (`4 * shard_i32_elems` `i32`)
    /// must be valid device pointers on `rank`'s GPU.
    pub unsafe fn all_gather_i32(
        &self,
        rank: usize,
        in_shard_i32: *const i32,
        out_full_i32: *mut i32,
        shard_i32_elems: usize,
        compute_stream: &CudaStream,
    ) -> Result<()> {
        if rank >= 4 {
            return Err(Sm75Error::InvalidConfig(format!(
                "HierPairP2pHostPinnedState::all_gather_i32 rank={rank} >= 4"
            )));
        }
        if shard_i32_elems == 0 {
            return Ok(());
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
        let _ = total_shard_bytes.checked_mul(4).ok_or_else(|| {
            Sm75Error::InvalidConfig(
                "HierPairP2pHostPinnedState::all_gather_i32 total byte overflow".to_string(),
            )
        })?;

        let pair_peer = rank ^ 1;
        let cross_peer = rank ^ 2;
        let diag_peer = rank ^ 3;
        let rk = &self.ranks[rank];
        let rk_pair = &self.ranks[pair_peer];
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

        let tile_cap_i32 = (rk.recv1_buf[0].cap_bytes.min(self.host_in[0][0].cap_bytes) / 4).max(1);
        let mut off = 0usize;
        while off < shard_i32_elems {
            let ct_i32 = (shard_i32_elems - off).min(tile_cap_i32);
            let ct_bytes = ct_i32 * 4;
            let seq = self.auto_slot_seq[rank].0.fetch_add(1, Ordering::Relaxed);
            let s = (seq as usize) & (HIER_PAIR_P2P_SLOTS - 1);

            // Drain any prior background AR job on slot `s` before touching `comm_streams[s]`.
            self.wait_worker_slot_if_spawned(rank, s);

            let ep = self.slot_epoch[s][rank].0.fetch_add(1, Ordering::Relaxed) + 1;
            let comm_stream = rk.comm_streams[s];

            let in_tile = in_shard_i32.add(off) as *const c_void;
            let dst_own = (out_full_i32 as *mut u8).add(rank * total_shard_bytes + off * 4)
                as *mut c_void;
            let dst_pair = (out_full_i32 as *mut u8)
                .add(pair_peer * total_shard_bytes + off * 4) as *mut c_void;
            let dst_cross = (out_full_i32 as *mut u8)
                .add(cross_peer * total_shard_bytes + off * 4) as *mut c_void;
            let dst_diag = (out_full_i32 as *mut u8)
                .add(diag_peer * total_shard_bytes + off * 4) as *mut c_void;

            // Slot reuse safety (`ep > 1`): identical fence protocol to `submit_allreduce_fp16_slot`.
            if ep > 1 {
                let prev_ep = ep - 1;
                self.slot_done_gate[s][pair_peer].wait(prev_ep);
                if let Some(rt) = rt_opt {
                    cuda_check(
                        (rt.stream_wait_event)(comm_stream, rk_pair.ev_slot_done[s], 0),
                        "cudaStreamWaitEvent(hier_ag_i32_prev_pair_done)",
                    )?;
                    fast_event_sync(
                        rt,
                        rk.ev_slot_done[s],
                        "cudaEventSynchronize(hier_ag_i32_prev_done)",
                    )?;
                }
                self.host_free_gate[s][rank].publish(prev_ep);
                self.host_free_gate[s][cross_peer].wait(prev_ep);
            }

            // 0. Fence comm_stream[s] on compute_stream (compute -> ev_in_ready -> comm).
            if let Some(rt) = rt_opt {
                cuda_check(
                    (rt.event_record)(rk.ev_in_ready[s], compute_stream.raw()),
                    "cudaEventRecord(hier_ag_i32_in_ready)",
                )?;
                cuda_check(
                    (rt.stream_wait_event)(comm_stream, rk.ev_in_ready[s], 0),
                    "cudaStreamWaitEvent(hier_ag_i32_in_ready)",
                )?;
            }

            // 1. Step 1 (0<->1 & 2<->3): local own D2D + intra-pair CE-DMA + 1x D2H.
            if (dst_own as usize) != (in_tile as usize) {
                if let Some(rt) = rt_opt {
                    cuda_check(
                        (rt.memcpy_async)(
                            dst_own,
                            in_tile,
                            ct_bytes,
                            CUDA_MEMCPY_DEVICE_TO_DEVICE,
                            comm_stream,
                        ),
                        "cudaMemcpyAsync(hier_ag_i32_own)",
                    )?;
                } else {
                    std::ptr::copy(in_tile as *const u8, dst_own as *mut u8, ct_bytes);
                }
            }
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
                    "cudaEventRecord(hier_ag_i32_step1)",
                )?;
            }
            self.step1_gate[s][rank].publish(ep);

            // Enqueue 1x D2H before waiting on `pair_peer` so `ev_d2h[s]` is strictly local.
            if let Some(rt) = rt_opt {
                cuda_check(
                    (rt.memcpy_async)(
                        self.host_in[s][rank].as_mut_void(),
                        in_tile,
                        ct_bytes,
                        CUDA_MEMCPY_DEVICE_TO_HOST,
                        comm_stream,
                    ),
                    "cudaMemcpyAsync(hier_ag_i32_d2h)",
                )?;
                cuda_check(
                    (rt.event_record)(rk.ev_d2h[s], comm_stream),
                    "cudaEventRecord(hier_ag_i32_d2h)",
                )?;
            } else {
                std::ptr::copy_nonoverlapping(
                    in_tile as *const u8,
                    self.host_in[s][rank].as_mut_void() as *mut u8,
                    ct_bytes,
                );
            }

            self.step1_gate[s][pair_peer].wait(ep);
            if let Some(rt) = rt_opt {
                cuda_check(
                    (rt.stream_wait_event)(comm_stream, rk_pair.ev_step1_sent[s], 0),
                    "cudaStreamWaitEvent(hier_ag_i32_step1_recv)",
                )?;
                cuda_check(
                    (rt.memcpy_async)(
                        dst_pair,
                        rk.recv1_buf[s].as_const_void(),
                        ct_bytes,
                        CUDA_MEMCPY_DEVICE_TO_DEVICE,
                        comm_stream,
                    ),
                    "cudaMemcpyAsync(hier_ag_i32_pair)",
                )?;
            } else {
                std::ptr::copy(
                    rk.recv1_buf[s].as_const_void() as *const u8,
                    dst_pair as *mut u8,
                    ct_bytes,
                );
            }

            // 2. Step 2 (0<->2 & 1<->3): cross-pair rendezvous + 1x H2D of `cross_peer`'s shard.
            if let Some(rt) = rt_opt {
                fast_event_sync(rt, rk.ev_d2h[s], "cudaEventSynchronize(hier_ag_i32_d2h)")?;
            }
            self.d2h_gate[s][rank].publish(ep);
            self.d2h_gate[s][cross_peer].wait(ep);
            self.reduce_gate[s][rank].publish(ep);

            if let Some(rt) = rt_opt {
                cuda_check(
                    (rt.memcpy_async)(
                        rk.own_buf[s].as_mut_void(),
                        self.host_in[s][cross_peer].as_const_void(),
                        ct_bytes,
                        CUDA_MEMCPY_HOST_TO_DEVICE,
                        comm_stream,
                    ),
                    "cudaMemcpyAsync(hier_ag_i32_h2d)",
                )?;
            } else {
                std::ptr::copy_nonoverlapping(
                    self.host_in[s][cross_peer].as_const_void() as *const u8,
                    rk.own_buf[s].as_mut_void() as *mut u8,
                    ct_bytes,
                );
            }

            // 3. Step 3 (0<->1 & 2<->3): intra-pair CE-DMA forward of `cross_peer` -> `pair_peer`,
            //    unpacking both `cross_peer` and `diag_peer` (`pair_peer ^ 2`).
            cuda_memcpy_peer_async_checked(
                rk_pair.ag_recv_buf[s].as_mut_void(),
                rk_pair.device_id,
                rk.own_buf[s].as_const_void(),
                rk.device_id,
                ct_bytes,
                comm_stream,
                self.is_real_cuda,
            )?;
            if let Some(rt) = rt_opt {
                cuda_check(
                    (rt.event_record)(rk.ev_step3_sent[s], comm_stream),
                    "cudaEventRecord(hier_ag_i32_step3)",
                )?;
            }
            self.step3_gate[s][rank].publish(ep);

            if let Some(rt) = rt_opt {
                cuda_check(
                    (rt.memcpy_async)(
                        dst_cross,
                        rk.own_buf[s].as_const_void(),
                        ct_bytes,
                        CUDA_MEMCPY_DEVICE_TO_DEVICE,
                        comm_stream,
                    ),
                    "cudaMemcpyAsync(hier_ag_i32_cross)",
                )?;
            } else {
                std::ptr::copy(
                    rk.own_buf[s].as_const_void() as *const u8,
                    dst_cross as *mut u8,
                    ct_bytes,
                );
            }

            self.step3_gate[s][pair_peer].wait(ep);
            if let Some(rt) = rt_opt {
                cuda_check(
                    (rt.stream_wait_event)(comm_stream, rk_pair.ev_step3_sent[s], 0),
                    "cudaStreamWaitEvent(hier_ag_i32_step3_recv)",
                )?;
                cuda_check(
                    (rt.memcpy_async)(
                        dst_diag,
                        rk.ag_recv_buf[s].as_const_void(),
                        ct_bytes,
                        CUDA_MEMCPY_DEVICE_TO_DEVICE,
                        comm_stream,
                    ),
                    "cudaMemcpyAsync(hier_ag_i32_diag)",
                )?;
                cuda_check(
                    (rt.event_record)(rk.ev_slot_done[s], comm_stream),
                    "cudaEventRecord(hier_ag_i32_done)",
                )?;
                // Fence compute_stream on every tile's comm_stream[s] (slots use distinct streams).
                cuda_check(
                    (rt.stream_wait_event)(compute_stream.raw(), rk.ev_slot_done[s], 0),
                    "cudaStreamWaitEvent(hier_ag_i32_done)",
                )?;
            } else {
                std::ptr::copy(
                    rk.ag_recv_buf[s].as_const_void() as *const u8,
                    dst_diag as *mut u8,
                    ct_bytes,
                );
            }
            self.slot_done_gate[s][rank].publish(ep);

            off += ct_i32;
        }
        Ok(())
    }
}

/* ------------------------------------------------------------------------- */
/* 4. Dcp2PeerCeStage (Pair-Local CE-DMA DCP2, CHUNK_TOKENS=6144, 0 DDR4)    */
/* ------------------------------------------------------------------------- */

struct Dcp2PeerCeRankCuda {
    device_id: i32,
    comm_stream: *mut c_void,
    ev_in_ready: [*mut c_void; 2],
    ev_push_done: [*mut c_void; 2],
    ev_reduce_done: [*mut c_void; 2],
    peer_o_recv: [OwnedDeviceBytes; 2],
    peer_lse_recv: [OwnedDeviceBytes; 2],
    is_real_cuda: bool,
}

unsafe impl Send for Dcp2PeerCeRankCuda {}
unsafe impl Sync for Dcp2PeerCeRankCuda {}

impl Dcp2PeerCeRankCuda {
    fn create(
        runtime: &CudaRuntime,
        device_id: i32,
        o_bytes: usize,
        lse_bytes: usize,
    ) -> Result<Self> {
        let peer_o_recv = [
            OwnedDeviceBytes::allocate(runtime, device_id, o_bytes)?,
            OwnedDeviceBytes::allocate(runtime, device_id, o_bytes)?,
        ];
        let peer_lse_recv = [
            OwnedDeviceBytes::allocate(runtime, device_id, lse_bytes)?,
            OwnedDeviceBytes::allocate(runtime, device_id, lse_bytes)?,
        ];

        let Some(rt) = runtime.cudart.as_ref() else {
            return Ok(Self {
                device_id,
                comm_stream: std::ptr::null_mut(),
                ev_in_ready: [std::ptr::null_mut(); 2],
                ev_push_done: [std::ptr::null_mut(); 2],
                ev_reduce_done: [std::ptr::null_mut(); 2],
                peer_o_recv,
                peer_lse_recv,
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
            is_real_cuda: true,
        };

        let init_res = (|| -> Result<()> {
            cuda_check(unsafe { (rt.set_device)(device_id) }, "cudaSetDevice(dcp2_ce)")?;
            cuda_check(
                unsafe {
                    (rt.stream_create_with_flags)(&mut res.comm_stream, CUDA_STREAM_NON_BLOCKING)
                },
                "cudaStreamCreateWithFlags(dcp2_ce_comm)",
            )?;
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

/// Pair-local (`rank ^ 1`) bidirectional `cudaMemcpyPeerAsync` CE-DMA DCP2 stage (Contract `C-202`):
/// - Exchanges FP16 `local_o` + `float2` LSE (`CHUNK_TOKENS = 6144`, double-buffered `[2]`).
/// - **ZERO DDR4** traffic and **ZERO CPU GPU-sync barriers** (`cudaEventRecord` +
///   `cudaStreamWaitEvent` using `CUDA_EVENT_DISABLE_TIMING` strictly ordering
///   `compute_stream -> ev_in_ready -> comm_stream -> ev_push_done -> compute_stream`).
/// - Invokes `sm75_dcp2_pair_p2p_lse_fp16_gated` on 100% local GPU buffers.
pub struct Dcp2PeerCeStage {
    device_ids: Vec<i32>,
    max_chunk_tokens: usize,
    total_dcp_heads: usize,
    head_dim: usize,
    is_real_cuda: bool,
    aot: Option<Arc<C202AotSymbols>>,
    ranks: Vec<Dcp2PeerCeRankCuda>,
    rank_epoch: [CacheAlignedAtomicU64; 2],
    push_gate: [[EventEpochGate; 2]; 2],
    reduce_gate: [[EventEpochGate; 2]; 2],
}

impl std::fmt::Debug for Dcp2PeerCeStage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Dcp2PeerCeStage")
            .field("device_ids", &self.device_ids)
            .field("max_chunk_tokens", &self.max_chunk_tokens)
            .field("total_dcp_heads", &self.total_dcp_heads)
            .field("head_dim", &self.head_dim)
            .field("is_real_cuda", &self.is_real_cuda)
            .finish()
    }
}

impl Dcp2PeerCeStage {
    /// Default token chunk size (`6144` tokens -> 1 chunk for 6K MB, 2 chunks for 12K prefill).
    pub const CHUNK_TOKENS: usize = 6144;
    /// Double-buffered receive staging slots (`slot = epoch & 1`).
    pub const SLOTS: usize = 2;

    /// Obtain or initialize the process-wide shared 2-GPU [`Dcp2PeerCeStage`] with default
    /// `CHUNK_TOKENS = 6144`.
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

    /// Obtain or initialize [`Dcp2PeerCeStage`] with an explicit `max_chunk_tokens` capacity.
    pub fn get_or_init_with_chunk_tokens(
        runtime: &CudaRuntime,
        dcp_device_ids: &[i32],
        total_dcp_heads: usize,
        head_dim: usize,
        max_chunk_tokens: usize,
    ) -> Result<Arc<Self>> {
        if dcp_device_ids.len() != 2 {
            return Err(Sm75Error::InvalidConfig(format!(
                "Dcp2PeerCeStage requires dcp_size == 2, got {}",
                dcp_device_ids.len()
            )));
        }
        if total_dcp_heads == 0 || (total_dcp_heads & 1) != 0 || head_dim == 0 || max_chunk_tokens == 0
        {
            return Err(Sm75Error::InvalidConfig(format!(
                "Dcp2PeerCeStage invalid dims: total_dcp_heads={total_dcp_heads}, head_dim={head_dim}, max_chunk_tokens={max_chunk_tokens}"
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
            unsafe {
                enable_peer_access_pair(rt, dcp_device_ids[0], dcp_device_ids[1])?;
                enable_peer_access_pair(rt, dcp_device_ids[1], dcp_device_ids[0])?;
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

        let mut ranks = Vec::with_capacity(2);
        for &dev in dcp_device_ids {
            ranks.push(Dcp2PeerCeRankCuda::create(runtime, dev, o_bytes, lse_bytes)?);
        }

        let state = Arc::new(Self {
            device_ids: key.clone(),
            max_chunk_tokens,
            total_dcp_heads,
            head_dim,
            is_real_cuda,
            aot,
            ranks,
            rank_epoch: [CacheAlignedAtomicU64::new(0), CacheAlignedAtomicU64::new(0)],
            push_gate: std::array::from_fn(|_| std::array::from_fn(|_| EventEpochGate::new())),
            reduce_gate: std::array::from_fn(|_| std::array::from_fn(|_| EventEpochGate::new())),
        });
        guard.insert(key, Arc::clone(&state));
        Ok(state)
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

    /// Execute lossless pair-local CE-DMA DCP2 exchange + FP32 LSE merge + optional fused
    /// `sigmoid(gate)` (`sm75_dcp2_pair_p2p_lse_fp16_gated`).
    ///
    /// - `local_o_fp16`: FP16 `[num_queries, total_dcp_heads, head_dim]`
    /// - `local_lse_f32_2`: FP32 `[num_queries, total_dcp_heads, 2]` (`{max_log2, sum}`)
    /// - `gate_fp16`: optional FP16 `[num_queries, total_dcp_heads / 2, head_dim]` (NULL -> ungated)
    /// - `out_fp16`: FP16 `[num_queries, total_dcp_heads / 2, head_dim]`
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
        if dcp_rank >= 2 {
            return Err(Sm75Error::InvalidConfig(format!(
                "Dcp2PeerCeStage::reduce_fp16_gated dcp_rank={dcp_rank} >= 2"
            )));
        }
        if num_queries == 0 {
            return Ok(());
        }
        let peer = dcp_rank ^ 1;
        let q_h = self.total_dcp_heads / 2;
        let rk = &self.ranks[dcp_rank];
        let rk_peer = &self.ranks[peer];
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

            // 2. Slot reuse fence: wait on GPU for peer's prior reduce on slot `s` before overwriting peer's recv buffers.
            if slot_ep > 1 {
                let prev_slot_ep = slot_ep - 1;
                self.reduce_gate[s][peer].wait(prev_slot_ep);
                if let Some(rt) = rt_opt {
                    cuda_check(
                        (rt.stream_wait_event)(rk.comm_stream, rk_peer.ev_reduce_done[s], 0),
                        "cudaStreamWaitEvent(dcp2_ce_prev_reduce)",
                    )?;
                }
            }

            // 3. Bidirectional pair-local CE-DMA push directly into peer's local staging buffers (0 DDR4!).
            cuda_memcpy_peer_async_checked(
                rk_peer.peer_o_recv[s].as_mut_void(),
                rk_peer.device_id,
                o_chunk,
                rk.device_id,
                o_bytes,
                rk.comm_stream,
                self.is_real_cuda,
            )?;
            cuda_memcpy_peer_async_checked(
                rk_peer.peer_lse_recv[s].as_mut_void(),
                rk_peer.device_id,
                lse_chunk as *const c_void,
                rk.device_id,
                lse_bytes,
                rk.comm_stream,
                self.is_real_cuda,
            )?;
            if let Some(rt) = rt_opt {
                cuda_check(
                    (rt.event_record)(rk.ev_push_done[s], rk.comm_stream),
                    "cudaEventRecord(dcp2_ce_push_done)",
                )?;
            }
            self.push_gate[s][dcp_rank].publish(slot_ep);

            // 4. Fence compute_stream on peer's CE-DMA arrival (`peer comm -> ev_push_done -> compute`).
            self.push_gate[s][peer].wait(slot_ep);
            if let Some(rt) = rt_opt {
                cuda_check(
                    (rt.stream_wait_event)(compute_stream.raw(), rk_peer.ev_push_done[s], 0),
                    "cudaStreamWaitEvent(dcp2_ce_peer_push_done)",
                )?;
            }

            // 5. Launch sm75_dcp2_pair_p2p_lse_fp16_gated on 100% local GPU buffers.
            call_dcp2_pair_p2p_lse_fp16_gated(
                self.aot.as_deref(),
                o_chunk,
                lse_chunk,
                rk.peer_o_recv[s].as_const_void(),
                rk.peer_lse_recv[s].as_const_void() as *const f32,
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

            // 6. Record ev_reduce_done on compute_stream so peer can safely reuse slot `s`.
            if let Some(rt) = rt_opt {
                cuda_check(
                    (rt.event_record)(rk.ev_reduce_done[s], compute_stream.raw()),
                    "cudaEventRecord(dcp2_ce_reduce_done)",
                )?;
            }
            self.reduce_gate[s][dcp_rank].publish(slot_ep);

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

    /// Return `true` when pair-local CE-DMA [`Dcp2PeerCeStage`] (both `allgather_q_fp16` and
    /// `reduce_fp16_gated`) should be enabled for `dcp == 2`.
    #[inline]
    pub fn should_enable(
        dcp: usize,
        intra_pix_p2p: bool,
        all_pairs_p2p: bool,
        is_mock: bool,
    ) -> bool {
        dcp == 2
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

    /// Execute lossless pair-local CE-DMA DCP2 Q-head AllGather (Contract `C-402`):
    /// exchanges FP16 Q tensors between the 2 DCP peer ranks (`dcp_rank 0 <-> 1`) using
    /// **1-shot `cudaMemcpyPeerAsync`** on the dedicated `comm_stream` (safely looping/chunking
    /// across double-buffered slots when `num_tokens > self.max_chunk_tokens`), then packs
    /// local + peer slices into `out_packed_q_dev` via local GPU `cudaMemcpy2DAsync` D2D
    /// (0 SM UVA, 0 host DDR4, zero blocking CPU GPU-sync, zero extra VRAM).
    ///
    /// Exact byte layout (100% identical to `sm75_p2p_allgather_fp16` and
    /// `HostPinnedDcpState::allgather_q_fp16`, directly consumed by `qsa_flash_bq4` /
    /// `qsa_flash_bq2` / `fa2_d256_paged_prefill_lse_fp16`):
    /// - `local_q_fp16`: FP16 `[num_tokens, total_dcp_heads / 2, head_dim]`
    /// - `out_packed_q_dev`: FP16 `[num_tokens, total_dcp_heads, head_dim]` (row-interleaved per
    ///   token: for each token `t`, heads `0..q_h` hold `dcp_rank 0`'s Q and heads `q_h..2*q_h`
    ///   hold `dcp_rank 1`'s Q, where `q_h = self.total_dcp_heads / 2`).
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
        if dcp_rank >= 2 {
            return Err(Sm75Error::InvalidConfig(format!(
                "Dcp2PeerCeStage::allgather_q_fp16 dcp_rank={dcp_rank} >= 2"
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

        let peer = dcp_rank ^ 1;
        let q_h = self.total_dcp_heads / 2;
        let local_row_bytes = q_h * self.head_dim * 2;
        let all_row_bytes = self.total_dcp_heads * self.head_dim * 2;
        let rk = &self.ranks[dcp_rank];
        let rk_peer = &self.ranks[peer];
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
            let out_peer = out_chunk.add(peer * local_row_bytes) as *mut c_void;

            // 1. Strict ordering: compute_stream -> ev_in_ready -> comm_stream
            //    (guarantees producer finished Q projection on compute_stream before CE-DMA reads).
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

            // 2. Slot reuse fence: wait on GPU for peer's prior consumer (allgather_q or reduce)
            //    on slot `s` before overwriting peer's `peer_o_recv[s]` staging buffer.
            if slot_ep > 1 {
                let prev_slot_ep = slot_ep - 1;
                self.reduce_gate[s][peer].wait(prev_slot_ep);
                if let Some(rt) = rt_opt {
                    cuda_check(
                        (rt.stream_wait_event)(rk.comm_stream, rk_peer.ev_reduce_done[s], 0),
                        "cudaStreamWaitEvent(dcp2_ce_q_prev_consume)",
                    )?;
                }
            }

            // 3. 1-shot pair-local CE-DMA push directly into peer's local `peer_o_recv[s]`
            //    (capacity `max_chunk_tokens * total_dcp_heads * head_dim * 2` == 2x `q_bytes`,
            //    0 SM UVA, 0 DDR4, 0 extra VRAM).
            cuda_memcpy_peer_async_checked(
                rk_peer.peer_o_recv[s].as_mut_void(),
                rk_peer.device_id,
                q_chunk,
                rk.device_id,
                q_bytes,
                rk.comm_stream,
                self.is_real_cuda,
            )?;
            if let Some(rt) = rt_opt {
                cuda_check(
                    (rt.event_record)(rk.ev_push_done[s], rk.comm_stream),
                    "cudaEventRecord(dcp2_ce_q_push_done)",
                )?;
            }
            self.push_gate[s][dcp_rank].publish(slot_ep);

            // 4. Overlapped with PCIe CE-DMA: pack local Q slice into `out_packed_q_dev`
            //    at row-interleaved offset `dcp_rank * local_row_bytes` (local GDDR6 D2D only).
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

            // 5. Fence compute_stream on peer's CE-DMA arrival (`peer comm -> ev_push_done -> compute`).
            self.push_gate[s][peer].wait(slot_ep);
            if let Some(rt) = rt_opt {
                cuda_check(
                    (rt.stream_wait_event)(compute_stream.raw(), rk_peer.ev_push_done[s], 0),
                    "cudaStreamWaitEvent(dcp2_ce_q_peer_push_done)",
                )?;
            }

            // 6. Pack peer's arrived Q slice from local `peer_o_recv[s]` into `out_packed_q_dev`
            //    at row-interleaved offset `peer * local_row_bytes` (local GDDR6 D2D only).
            cuda_memcpy_2d_d2d_async_checked(
                out_peer,
                all_row_bytes,
                rk.peer_o_recv[s].as_const_void(),
                local_row_bytes,
                local_row_bytes,
                ct,
                compute_stream.raw(),
                self.is_real_cuda,
            )?;

            // 7. Record ev_reduce_done on compute_stream so peer can safely reuse slot `s`
            //    on a subsequent chunk or the following `reduce_fp16_gated` call.
            if let Some(rt) = rt_opt {
                cuda_check(
                    (rt.event_record)(rk.ev_reduce_done[s], compute_stream.raw()),
                    "cudaEventRecord(dcp2_ce_q_consume_done)",
                )?;
            }
            self.reduce_gate[s][dcp_rank].publish(slot_ep);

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

const PREFILL_AR_PROBE_BUDGET_MS: f64 = 10.0;
const PREFILL_AR_PROBE_ELEMS: usize = 512 * 2048; // 2 MiB FP16 payload

/// Returns `true` when post-setup probe elapsed time remains within `budget_ms * fraction`.
#[inline]
fn probe_stage_within_budget(probe_elapsed_ms: f64, budget_ms: f64, fraction: f64) -> bool {
    probe_elapsed_ms.is_finite()
        && probe_elapsed_ms >= 0.0
        && budget_ms.is_finite()
        && budget_ms > 0.0
        && fraction.is_finite()
        && fraction > 0.0
        && probe_elapsed_ms < budget_ms * fraction
}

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

/// Returns `true` when 4-GPU [`HierPairP2pHostPinnedState`] (intra-pair CE-DMA + half-DDR4
/// cross-pair HostPinned AR & `all_gather_i32`) should be enabled for this topology/policy.
#[inline]
pub fn should_enable_hier_pair_p2p(
    world_size: usize,
    p2p_dma_mode: P2pDmaMode,
    requested_route: PrefillArRoute,
    switch_full_mesh: bool,
    intra_pair_p2p: bool,
    has_ce_p2p: bool,
) -> bool {
    if world_size != 4
        || matches!(p2p_dma_mode, P2pDmaMode::Disabled)
        || !intra_pair_p2p
        || !has_ce_p2p
    {
        return false;
    }
    match requested_route {
        PrefillArRoute::HierP2pHostPinned => true,
        PrefillArRoute::Auto => {
            !switch_full_mesh && !matches!(p2p_dma_mode, P2pDmaMode::Pinned)
        }
        PrefillArRoute::DirectP2pButterfly | PrefillArRoute::HostPinnedAsyncCoarse => false,
    }
}

/// Contract `C-402` topology gate for enabling the C-202/C-402 2-MB Prefill collective backend
/// (`DirectP2pButterfly` on full-mesh PCIe switches, `HierPairP2pHostPinnedState` on 4-GPU
/// intra-pair P2P non-switch hosts, or any explicitly requested `PrefillArRoute`).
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

fn check_4gpu_p2p_links(
    runtime: &CudaRuntime,
    device_ids: &[i32],
    topology: Option<&P2pTopologyMatrix>,
) -> (bool, bool) {
    if device_ids.len() != 4 {
        return (false, false);
    }
    let link_ok = |a: usize, b: usize| -> bool {
        if let Some(topo) = topology {
            topo.can_access_peer(a, b) && topo.can_access_peer(b, a)
        } else {
            runtime.can_access_peer(device_ids[a], device_ids[b]).unwrap_or(false)
                && runtime.can_access_peer(device_ids[b], device_ids[a]).unwrap_or(false)
        }
    };
    let pair_ok = link_ok(0, 1) && link_ok(2, 3);
    let cross_ok = link_ok(0, 2) && link_ok(1, 3);
    (pair_ok, pair_ok && cross_ok)
}

struct ProbeStreamsGuard<'a> {
    rt: &'a CudartApi,
    device_ids: [i32; 4],
    orig_dev: c_int,
    has_orig_dev: bool,
    streams: [*mut c_void; 4],
    ev1: [*mut c_void; 4],
    ev2: [*mut c_void; 4],
}

impl<'a> Drop for ProbeStreamsGuard<'a> {
    fn drop(&mut self) {
        for r in 0..4 {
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
) -> (Option<f64>, Option<f64>, Option<f64>) {
    let Some(rt) = runtime.cudart.as_ref() else {
        return (None, None, None);
    };
    let aot_opt = get_or_load_c202_aot_symbols();
    let has_ce_p2p = has_cuda_memcpy_peer_async() && aot_opt.is_some();

    let devs = [device_ids[0], device_ids[1], device_ids[2], device_ids[3]];
    let mut orig_dev: c_int = 0;
    let has_orig_dev = unsafe { (rt.get_device)(&mut orig_dev) } == CUDA_SUCCESS;

    let full_bytes = PREFILL_AR_PROBE_ELEMS * 2;
    let half_elems = PREFILL_AR_PROBE_ELEMS / 2;
    let half_bytes = half_elems * 2;

    // Declare device/pinned buffers BEFORE `guard` so `guard` drops first (syncing and destroying
    // streams/events before any temporary VRAM or pinned buffers are freed).
    let mut dev_bufs: Vec<OwnedDeviceBytes> = Vec::with_capacity(4);
    let mut dev_recvs: Vec<OwnedDeviceBytes> = Vec::with_capacity(4);
    let mut h_in: Vec<PortablePinnedBytes> = Vec::with_capacity(4);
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
        device_ids: devs,
        orig_dev,
        has_orig_dev,
        streams: [std::ptr::null_mut(); 4],
        ev1: [std::ptr::null_mut(); 4],
        ev2: [std::ptr::null_mut(); 4],
    };

    for r in 0..4 {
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
        for r in 0..4usize {
            let _ = unsafe { enable_peer_access_pair(rt, devs[r], devs[r ^ 1]) };
            if butterfly_p2p_ok {
                let _ = unsafe { enable_peer_access_pair(rt, devs[r], devs[r ^ 2]) };
            }
        }
    }

    // Start the probe budget timer only after one-time buffer/stream/event allocation
    // and peer-access setup so initialization latency does not exhaust the budget.
    let probe_t0 = Instant::now();
    let probe_elapsed_ms = || probe_t0.elapsed().as_secs_f64() * 1000.0;
    let sync_all = |streams: &[*mut c_void; 4]| -> bool {
        for r in 0..4 {
            if unsafe { (rt.set_device)(devs[r]) } != CUDA_SUCCESS
                || unsafe { (rt.stream_synchronize)(streams[r]) } != CUDA_SUCCESS
            {
                return false;
            }
        }
        true
    };

    // Candidate A: DirectP2pButterfly (3-step CE-DMA 0.5x RS -> 0.5x swap+reduce -> 0.5x AG)
    let mut direct_us: Option<f64> = None;
    if has_ce_p2p
        && butterfly_p2p_ok
        && probe_stage_within_budget(probe_elapsed_ms(), PREFILL_AR_PROBE_BUDGET_MS, 0.75)
    {
        let aot_ref = aot_opt.as_deref();
        let run_butterfly_once = || -> bool {
            unsafe {
                // Step 1: 0<->1 & 2<->3 0.5x push
                for r in 0..4usize {
                    let peer = r ^ 1;
                    let other_off = if (r & 1) == 0 { half_bytes } else { 0 };
                    if (rt.set_device)(devs[r]) != CUDA_SUCCESS {
                        return false;
                    }
                    let src = (dev_bufs[r].as_const_void() as *const u8).add(other_off) as *const c_void;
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
                for r in 0..4usize {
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
                // Step 2: 0<->2 & 1<->3 0.5x cross push + reduce
                for r in 0..4usize {
                    let cross = r ^ 2;
                    let own_off = if (r & 1) == 0 { 0 } else { half_bytes };
                    if (rt.set_device)(devs[r]) != CUDA_SUCCESS
                        || (rt.stream_wait_event)(guard.streams[r], guard.ev2[cross], 0)
                            != CUDA_SUCCESS
                    {
                        return false;
                    }
                    let src = (dev_bufs[r].as_const_void() as *const u8).add(own_off) as *const c_void;
                    if cuda_memcpy_peer_async_checked(
                        dev_recvs[cross].as_mut_void(),
                        devs[cross],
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
                for r in 0..4usize {
                    let cross = r ^ 2;
                    let own_off = if (r & 1) == 0 { 0 } else { half_bytes };
                    if (rt.set_device)(devs[r]) != CUDA_SUCCESS
                        || (rt.stream_wait_event)(guard.streams[r], guard.ev1[cross], 0)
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
                // Step 3: 0<->1 & 2<->3 0.5x AG push
                for r in 0..4usize {
                    let peer = r ^ 1;
                    let own_off = if (r & 1) == 0 { 0 } else { half_bytes };
                    if (rt.set_device)(devs[r]) != CUDA_SUCCESS
                        || (rt.stream_wait_event)(guard.streams[r], guard.ev2[peer], 0)
                            != CUDA_SUCCESS
                    {
                        return false;
                    }
                    let src = (dev_bufs[r].as_const_void() as *const u8).add(own_off) as *const c_void;
                    let dst = (dev_bufs[peer].as_mut_void() as *mut u8).add(own_off) as *mut c_void;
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
                if !probe_stage_within_budget(probe_elapsed_ms(), PREFILL_AR_PROBE_BUDGET_MS, 0.80) {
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

    // Candidate B: HierP2pHostPinned (Step 1 pair CE 0.5x -> Step 2 cross-pair HostPinned 0.5x -> Step 3 pair CE 0.5x)
    let mut hier_us: Option<f64> = None;
    if has_ce_p2p
        && pair_p2p_ok
        && probe_stage_within_budget(probe_elapsed_ms(), PREFILL_AR_PROBE_BUDGET_MS, 0.85)
    {
        let aot_ref = aot_opt.as_deref();
        let run_hier_once = || -> bool {
            unsafe {
                // Step 1: pair 0<->1 & 2<->3 0.5x RS
                for r in 0..4usize {
                    let peer = r ^ 1;
                    let other_off = if (r & 1) == 0 { half_bytes } else { 0 };
                    if (rt.set_device)(devs[r]) != CUDA_SUCCESS {
                        return false;
                    }
                    let src = (dev_bufs[r].as_const_void() as *const u8).add(other_off) as *const c_void;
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
                for r in 0..4usize {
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
                // Step 2b: cross-pair SIMD reduce (0,2) and (1,3)
                let p02 = [h_in[0].as_const_u16(), h_in[2].as_const_u16()];
                let p13 = [h_in[1].as_const_u16(), h_in[3].as_const_u16()];
                dispatch_reduce_f16_balanced(&p02, h_out.as_mut_u16(), 0, half_elems);
                dispatch_reduce_f16_balanced(
                    &p13,
                    h_out.as_mut_u16().add(half_elems),
                    0,
                    half_elems,
                );
                // Step 2c: 0.5x H2D + Step 3: pair 0<->1 & 2<->3 0.5x AG
                for r in 0..4usize {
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
                if !probe_stage_within_budget(probe_elapsed_ms(), PREFILL_AR_PROBE_BUDGET_MS, 0.90) {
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

    // Candidate C: HostPinnedAsyncCoarse (2 coarse chunks: 1.0x D2H -> 4-way SIMD FP32 -> 1.0x H2D)
    let mut hp_us: Option<f64> = None;
    if probe_stage_within_budget(probe_elapsed_ms(), PREFILL_AR_PROBE_BUDGET_MS, 0.95) {
        let run_hp_once = || -> bool {
            unsafe {
                let in_ptrs = [
                    h_in[0].as_const_u16(),
                    h_in[1].as_const_u16(),
                    h_in[2].as_const_u16(),
                    h_in[3].as_const_u16(),
                ];
                for c in 0..2usize {
                    let off_elems = c * half_elems;
                    let off_bytes = off_elems * 2;
                    for r in 0..4usize {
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
                        &in_ptrs,
                        h_out.as_mut_u16(),
                        off_elems,
                        half_elems,
                    );
                    for r in 0..4usize {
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
                if !probe_stage_within_budget(probe_elapsed_ms(), PREFILL_AR_PROBE_BUDGET_MS, 1.00) {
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
/// `HostPinnedAsyncCoarse`), with safe fallback when `world_size != 4` or P2P is unavailable.
pub fn probe_best_prefill_ar_route_detailed(
    runtime: &Arc<CudaRuntime>,
    device_ids: &[i32],
    topology: Option<&P2pTopologyMatrix>,
    requested: PrefillArRoute,
) -> PrefillArProbeResult {
    let t0 = Instant::now();
    if device_ids.len() != 4 {
        if !matches!(
            requested,
            PrefillArRoute::Auto | PrefillArRoute::HostPinnedAsyncCoarse
        ) {
            tracing::warn!(
                requested = requested.as_str(),
                world_size = device_ids.len(),
                "PrefillArRoute P2P mode requires world_size == 4; falling back to host_pinned_async"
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

    let (pair_p2p_ok, butterfly_p2p_ok) = check_4gpu_p2p_links(runtime, device_ids, topology);
    let ce_p2p_ready = runtime.is_mock() || (has_cuda_memcpy_peer_async() && has_c202_aot_symbols());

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
        let selected = if butterfly_p2p_ok {
            PrefillArRoute::DirectP2pButterfly
        } else {
            PrefillArRoute::HierP2pHostPinned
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
        run_real_prefill_ar_probe(runtime, device_ids, pair_p2p_ok, butterfly_p2p_ok);
    let selected = select_best_route_from_timings(direct_us, hier_us, hp_us);
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    tracing::info!(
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
    if unsafe {
        (rt.memcpy)(
            guard.dst_ptr,
            poison_words.as_ptr() as *const c_void,
            SILICON_PROBE_BYTES,
            CUDA_MEMCPY_HOST_TO_DEVICE,
        )
    } != CUDA_SUCCESS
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
    pix_group_size: u32,
    downgraded: bool,
}

impl P2pTopologyMatrix {
    /// Probe the N×N GPU peer-access matrix on `runtime` for `device_ids` (`1..=MAX_P2P_PEERS`),
    /// verifying every reported peer link on `RealCuda` with a silicon UVA/Peer R/W probe (#2018).
    /// - 4× Tesla T10: defaults `pix_group_size = 2` (Switchtec 4052 pairs `(0,1)`, `(2,3)`).
    /// - 8× Tesla T10 dual-RC: defaults `pix_group_size = 4` (`[0..4]` + `[4..8]` quads,
    ///   `node_group_id ∈ {0, 1}`), automatically degrading to `2` (Switchtec pairs) or `1`
    ///   if quad-level intra-PIX P2P is unavailable.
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
        Ok(Self {
            device_ids: device_ids.to_vec(),
            can_access,
            peer_enabled: vec![vec![false; n]; n],
            silicon_verified,
            pix_group_size,
            downgraded: false,
        })
    }

    /// Override `pix_group_size` (e.g. `SM75_PIX_GROUP_SIZE`) while preserving
    /// `silicon_verified`, `can_access`, and `peer_enabled` state.
    pub fn with_pix_group_size(mut self, pix: usize) -> Self {
        let n = self.device_ids.len();
        if pix >= 1 && pix <= n && n % pix == 0 {
            self.pix_group_size = pix as u32;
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

    /// Construct from an explicit adjacency matrix and `pix_group_size` (for tests or config overrides).
    pub fn from_adjacency(
        device_ids: Vec<i32>,
        can_access: Vec<Vec<bool>>,
        pix_group_size: u32,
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
        let mut silicon_verified = vec![vec![false; n]; n];
        for (i, row) in silicon_verified.iter_mut().enumerate() {
            row[i] = true;
        }
        Ok(Self {
            device_ids,
            can_access,
            peer_enabled: vec![vec![false; n]; n],
            silicon_verified,
            pix_group_size,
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
        Self {
            device_ids,
            can_access,
            peer_enabled: vec![vec![false; n]; n],
            silicon_verified: vec![vec![true; n]; n],
            pix_group_size,
            downgraded: false,
        }
    }

    /// Synthetic 8-GPU dual-root-complex (`4+4`) topology with `pix_group_size = 4` and
    /// `node_group_count = 2` (`[0..4]` and `[4..8]`). When `cross_node_p2p == false`, models
    /// an intra-PIX-only degraded host where cross-NODE collectives must fall back to NCCL.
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
        Self {
            device_ids,
            can_access,
            peer_enabled: vec![vec![false; n]; n],
            silicon_verified,
            pix_group_size: 4,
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
    /// Keeps `sm75-cuda` decoupled from `sm75-aot-sys`: the caller injects the `sm75_p2p_sm_uva_canary`
    /// launcher via `launch_canary(remote_dst_ptr, pattern, stream)`. Under `MockCpu`, returns `true`
    /// cleanly without mutating topology.
    pub fn verify_sm_uva_canary_with<F>(
        &mut self,
        runtime: &Arc<CudaRuntime>,
        launch_canary: F,
    ) -> bool
    where
        F: FnMut(*mut u64, u64, &CudaStream) -> Result<()>,
    {
        self.verify_sm_uva_canary_inner(runtime, false, launch_canary)
    }

    fn verify_sm_uva_canary_inner<F>(
        &mut self,
        runtime: &Arc<CudaRuntime>,
        force_run_on_mock: bool,
        mut launch_canary: F,
    ) -> bool
    where
        F: FnMut(*mut u64, u64, &CudaStream) -> Result<()>,
    {
        if runtime.is_mock() && !force_run_on_mock {
            return true;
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
        all_ok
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

    /// Number of GPUs per root-complex `NODE` domain (`4` on 8-GPU dual-RC, else `world_size`).
    pub fn node_group_size(&self) -> u32 {
        let n = self.device_ids.len() as u32;
        if n == 8 {
            if self.pix_group_size > 4 {
                self.pix_group_size
            } else {
                4
            }
        } else {
            n.max(1)
        }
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
    fn c202_probe_stage_budget_starts_post_setup() {
        let budget = PREFILL_AR_PROBE_BUDGET_MS;
        assert!(probe_stage_within_budget(0.0, budget, 0.75));
        assert!(probe_stage_within_budget(7.49, budget, 0.75));
        assert!(!probe_stage_within_budget(7.50, budget, 0.75));
        assert!(probe_stage_within_budget(7.99, budget, 0.80));
        assert!(!probe_stage_within_budget(8.00, budget, 0.80));
        assert!(probe_stage_within_budget(8.49, budget, 0.85));
        assert!(!probe_stage_within_budget(8.50, budget, 0.85));
        assert!(probe_stage_within_budget(8.99, budget, 0.90));
        assert!(!probe_stage_within_budget(9.00, budget, 0.90));
        assert!(probe_stage_within_budget(9.49, budget, 0.95));
        assert!(!probe_stage_within_budget(9.50, budget, 0.95));
        assert!(probe_stage_within_budget(9.99, budget, 1.00));
        assert!(!probe_stage_within_budget(10.00, budget, 1.00));

        // Guard against invalid/negative elapsed or budget inputs.
        assert!(!probe_stage_within_budget(-0.1, budget, 0.75));
        assert!(!probe_stage_within_budget(f64::NAN, budget, 0.75));
        assert!(!probe_stage_within_budget(0.0, 0.0, 0.75));
        assert!(!probe_stage_within_budget(0.0, budget, 0.0));

        // Simulate post-setup probe timing where setup exceeded the 10 ms budget
        // (e.g. srv1 14.7 ms setup), ensuring candidate measurement still selects DirectP2p.
        let post_setup_elapsed_ms = 0.0;
        let direct_us = probe_stage_within_budget(post_setup_elapsed_ms, budget, 0.75)
            .then_some(580.0);
        let hier_us = probe_stage_within_budget(post_setup_elapsed_ms + 1.5, budget, 0.85)
            .then_some(710.0);
        let hp_us = probe_stage_within_budget(post_setup_elapsed_ms + 3.0, budget, 0.95)
            .then_some(670.0);
        assert_eq!(
            select_best_route_from_timings(direct_us, hier_us, hp_us),
            PrefillArRoute::DirectP2pButterfly
        );
    }

    #[test]
    fn c202_probe_best_prefill_ar_route_fallbacks_and_mock_topology() {
        let rt = CudaRuntime::new_mock(8, DEFAULT_MOCK_T10_MEM_BYTES);

        // Non-4 world sizes always fall back cleanly to HostPinnedAsyncCoarse.
        assert_eq!(
            probe_best_prefill_ar_route(&rt, &[0, 1], None, PrefillArRoute::Auto),
            PrefillArRoute::HostPinnedAsyncCoarse
        );
        assert_eq!(
            probe_best_prefill_ar_route(&rt, &[0, 1], None, PrefillArRoute::DirectP2pButterfly),
            PrefillArRoute::HostPinnedAsyncCoarse
        );
        assert_eq!(
            probe_best_prefill_ar_route(
                &rt,
                &[0, 1, 2, 3, 4, 5, 6, 7],
                None,
                PrefillArRoute::HierP2pHostPinned
            ),
            PrefillArRoute::HostPinnedAsyncCoarse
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
        assert!(DirectP2pButterflyArState::get_or_init_for_group(&rt, &[0, 1], 65_536).is_err());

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
        assert!(HierPairP2pHostPinnedState::get_or_init_for_group(&rt, &[0, 1], 65_536).is_err());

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
        // Gate checks for `Dcp2PeerCeStage::should_enable`.
        assert!(Dcp2PeerCeStage::should_enable(2, true, false, true));
        assert!(Dcp2PeerCeStage::should_enable(2, false, true, true));
        assert!(!Dcp2PeerCeStage::should_enable(2, false, false, true));
        assert!(!Dcp2PeerCeStage::should_enable(1, true, true, true));
        assert!(!Dcp2PeerCeStage::should_enable(4, true, true, true));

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
}
