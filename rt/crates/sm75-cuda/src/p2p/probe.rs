#[allow(unused_imports)]
use super::*;
#[allow(unused_imports)]
use crate::ffi::{
    CudartApi, CUDA_ERROR_NOT_READY, CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED,
    CUDA_EVENT_DISABLE_TIMING, CUDA_MEMCPY_DEFAULT, CUDA_MEMCPY_DEVICE_TO_DEVICE,
    CUDA_MEMCPY_DEVICE_TO_HOST, CUDA_MEMCPY_HOST_TO_DEVICE, CUDA_STREAM_NON_BLOCKING, CUDA_SUCCESS,
};
#[allow(unused_imports)]
use crate::runtime::{
    cuda_check, ensure_cuda_module_loading_eager, AlignedHostAlloc, CudaEvent, CudaRuntime,
    CudaStream, HOST_BUFFER_ALIGNMENT,
};
#[allow(unused_imports)]
use libc::{c_int, c_uint, c_void};
#[allow(unused_imports)]
use parking_lot::Mutex;
#[allow(unused_imports)]
use sm75_aot_sys::{Sm75AotLibrary, SM75_OK};
#[allow(unused_imports)]
use sm75_core::{Result, Sm75Error};
#[allow(unused_imports)]
use std::collections::{HashMap, VecDeque};
#[allow(unused_imports)]
use std::path::{Component, Path, PathBuf};
#[allow(unused_imports)]
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicU8, AtomicUsize, Ordering};
#[allow(unused_imports)]
use std::sync::{Arc, Condvar, Mutex as StdMutex, OnceLock, Weak};
#[allow(unused_imports)]
use std::thread::{self, JoinHandle};
#[allow(unused_imports)]
use std::time::Instant;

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

pub(super) const PREFILL_AR_PROBE_BUDGET_MS: f64 = 10.0;
pub(super) const PREFILL_AR_PROBE_ELEMS: usize = 512 * 2048; // 2 MiB FP16 payload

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
    t0: Instant,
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

    let elapsed_ms = || t0.elapsed().as_secs_f64() * 1000.0;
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
    if has_ce_p2p && butterfly_p2p_ok && elapsed_ms() < PREFILL_AR_PROBE_BUDGET_MS * 0.75 {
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

    // Candidate B: HierP2pHostPinned (Step 1 pair CE 0.5x -> Step 2 cross-pair HostPinned 0.5x -> Step 3 pair CE 0.5x)
    let mut hier_us: Option<f64> = None;
    if has_ce_p2p && pair_p2p_ok && elapsed_ms() < PREFILL_AR_PROBE_BUDGET_MS * 0.85 {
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

    // Candidate C: HostPinnedAsyncCoarse (2 coarse chunks: 1.0x D2H -> 4-way SIMD FP32 -> 1.0x H2D)
    let mut hp_us: Option<f64> = None;
    if elapsed_ms() < PREFILL_AR_PROBE_BUDGET_MS * 0.95 {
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
        run_real_prefill_ar_probe(runtime, device_ids, pair_p2p_ok, butterfly_p2p_ok, t0);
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
pub(super) const CUDA_DEV_ATTR_PCI_BUS_ID: c_int = 33;
pub(super) const CUDA_DEV_ATTR_PCI_DEVICE_ID: c_int = 34;
pub(super) const CUDA_DEV_ATTR_PCI_DOMAIN_ID: c_int = 50;

pub(super) const SILICON_PROBE_WORDS: usize = 32;
pub(super) const SILICON_PROBE_BYTES: usize = SILICON_PROBE_WORDS * std::mem::size_of::<u64>();
pub(super) const SILICON_PROBE_POISON_WORD: u64 = 0x5AA5_A55A_DEAD_BEEFu64;

static STANDALONE_CUDART: OnceLock<Option<CudartApi>> = OnceLock::new();

pub(super) fn standalone_cudart() -> Option<&'static CudartApi> {
    STANDALONE_CUDART
        .get_or_init(|| {
            ensure_cuda_module_loading_eager();
            CudartApi::try_load()
        })
        .as_ref()
}

#[inline]
pub(super) fn build_silicon_probe_pattern(src_dev: i32, dst_dev: i32) -> [u64; SILICON_PROBE_WORDS] {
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

pub(super) fn probe_p2p_silicon_rw_with_cudart(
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
