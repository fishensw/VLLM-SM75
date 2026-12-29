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

    pub(super) fn verify_sm_uva_canary_inner<F>(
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

pub(super) fn group_fully_connected(can_access: &[Vec<bool>], start: usize, size: usize) -> bool {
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

pub(super) fn all_groups_connected(can_access: &[Vec<bool>], group_size: usize) -> bool {
    let n = can_access.len();
    if group_size == 0 || n % group_size != 0 {
        return false;
    }
    (0..n)
        .step_by(group_size)
        .all(|start| group_fully_connected(can_access, start, group_size))
}

pub(super) fn query_device_pci_bdf(runtime: &CudaRuntime, dev: i32) -> Option<String> {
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

pub(super) fn resolve_sysfs_pci_device_path(bdf: &str) -> Option<PathBuf> {
    let dev_link = Path::new("/sys/bus/pci/devices").join(bdf);
    if let Ok(canon) = std::fs::canonicalize(&dev_link) {
        return Some(canon);
    }
    // Fallback: resolve `../` parent bridge if device link itself is inaccessible.
    let parent_link = dev_link.join("..");
    std::fs::canonicalize(&parent_link).ok().map(|p| p.join(bdf))
}

pub(super) fn pci_ancestor_chain(canonical_path: &Path) -> Vec<String> {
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

pub(super) fn pci_lca_depth(a: &[String], b: &[String]) -> usize {
    a.iter().zip(b.iter()).take_while(|(x, y)| x == y).count()
}

/// Infer `pix_group_size` from canonical `/sys/bus/pci/devices/*/..` PCIe switch/bridge parent
/// topology paths, accurately distinguishing 8-GPU 4-Switchtec full-mesh (`pix = 2`) from
/// 8-GPU Dual-RC quads (`pix = 4`). Returns `None` if sysfs paths are unavailable or ambiguous.
pub(super) fn infer_pix_group_size_from_pci_paths(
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

pub(super) fn infer_pix_group_size_with_topology(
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

pub(super) fn infer_pix_group_size(n: usize, can_access: &[Vec<bool>]) -> u32 {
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

