//! N×N GPU P2P peer-access topology matrix, hierarchical 2-level `PIX + NODE` domain
//! mapping (`pix_group_size = 2` on 4× Tesla T10 Switchtec 4052 pairs, `pix_group_size = 4`
//! + `node_group_id ∈ {0, 1}` on 8× Tesla T10 dual-root-complex hosts), and fixed-capacity
//! UVA Peer handle tables (up to `MAX_P2P_PEERS = 8`).

use crate::runtime::CudaRuntime;
use std::path::{Path, PathBuf};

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

pub(super) fn has_pcie_switch_full_mesh_from_paths(pci_paths: &[Option<PathBuf>]) -> bool {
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


mod async_coarse_ar;
mod butterfly;
mod dcp2_peer;
mod hier_pair;
mod host_pinned_ar;
mod host_pinned_core;
mod host_pinned_dcp;
mod probe;
mod topology;
mod transport;

#[allow(unused_imports)]
use self::async_coarse_ar::*;
#[allow(unused_imports)]
use self::butterfly::*;
#[allow(unused_imports)]
use self::dcp2_peer::*;
#[allow(unused_imports)]
use self::hier_pair::*;
#[allow(unused_imports)]
use self::host_pinned_ar::*;
#[allow(unused_imports)]
use self::host_pinned_core::*;
#[allow(unused_imports)]
use self::host_pinned_dcp::*;
#[allow(unused_imports)]
use self::probe::*;
#[allow(unused_imports)]
use self::topology::*;
#[allow(unused_imports)]
use self::transport::*;

#[cfg(test)]
mod tests;

pub use self::async_coarse_ar::{ASYNC_COARSE_AR_2MB_SLOTS, ASYNC_COARSE_AR_2MB_MAX_CHUNKS, ASYNC_COARSE_AR_2MB_DEFAULT_CHUNKS, parse_async_coarse_ar_chunks_env, AsyncCoarseAr2MbTicket, AsyncCoarseAr2MbWorker};
pub use self::butterfly::{DIRECT_P2P_BUTTERFLY_SLOTS, DirectP2pButterflyTicket, DirectP2pButterflyArState};
pub use self::dcp2_peer::{Dcp2PeerCeStage};
pub use self::hier_pair::{HIER_PAIR_P2P_SLOTS, HierPairP2pTicket, HierPairP2pHostPinnedState};
pub use self::host_pinned_ar::{HostPinnedAllReduceState};
pub use self::host_pinned_core::{HOST_PINNED_AR_SLOTS, fast_event_sync_event, parse_host_comm_async_env, CoarseCommChannel, CoarseSp4CommTicket};
pub use self::host_pinned_dcp::{HostPinnedDcpState};
pub use self::probe::{PrefillArRoute, PrefillArProbeResult, select_best_route_from_timings, has_intra_pair_p2p, should_enable_hier_pair_p2p, should_enable_c202_prefill_ar_v2, probe_best_prefill_ar_route_detailed, probe_best_prefill_ar_route, probe_p2p_silicon_rw};
pub(crate) use self::probe::{probe_p2p_silicon_rw_with_runtime};
pub use self::topology::{P2pConnectivityReport, UvaPeerHandleTable, P2pTopologyMatrix};
pub use self::transport::{has_cuda_memcpy_peer_async, has_cuda_memcpy_2d_async, init_c202_aot_symbols_from_path, has_c202_aot_symbols};
pub(crate) use self::transport::{cuda_memcpy_peer_async_checked};
