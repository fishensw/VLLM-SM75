//! P2P link tiers, per-rank topology metadata, and dual-root-complex domain detection.

use sm75_core::{Result, Sm75Error};
use sm75_cuda::{CudaRuntime, P2pTopologyMatrix};

/// Interconnect tier connecting two TP ranks within a `WorkerPool`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum P2pLinkTier {
    SelfLink,
    /// Same Switchtec 4052 dual-GPU riser pair (e.g. `(0,1)`, `(2,3)`, `(4,5)`, `(6,7)`).
    SwitchtecPair,
    /// Same PCIe Root Complex / PIX domain (e.g. 4-GPU quad `[0..4]` or `[4..8]` on 8×T10).
    IntraPix,
    /// Connected across PCIe Root Complexes (e.g. `[0..4] <-> [4..8]` on 8×T10).
    CrossNode,
    /// Direct bidirectional P2P unavailable between this rank pair.
    NoDirectP2p,
}

/// Per-rank hierarchical PCIe / DCP topology descriptor exposed to backend kernels (`R2-05B`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RankTopologyInfo {
    pub rank: u32,
    pub device_id: i32,
    pub world_size: u32,
    pub pix_group_size: u32,
    pub pix_group_id: u32,
    pub pix_local_rank: u32,
    pub pix_peer_ranks: Vec<u32>,
    pub node_group_size: u32,
    pub node_group_count: u32,
    pub node_group_id: u32,
    /// Physical host PCIe root-complex hint (`device_id / 4` on 4-GPU-per-RC hosts).
    pub physical_node_group_id: u32,
    pub switchtec_pair_size: u32,
    pub dcp_size: u32,
    pub dcp_group_id: u32,
    pub dcp_rank: u32,
    pub dcp_peer_ranks: Vec<u32>,
    pub dcp_intra_pix: bool,
    pub dual_root_complex: bool,
    pub p2p_all_pairs_connected: bool,
    pub intra_pix_all_connected: bool,
    pub cross_node_all_connected: bool,
}

/// Probed 2-level `PIX + NODE` P2P domain topology for a `WorkerPool` (`4×T10` & `8×T10`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct P2pDomainTopology {
    pub device_ids: Vec<i32>,
    pub world_size: u32,
    pub pix_group_size: u32,
    pub node_group_size: u32,
    pub node_group_count: u32,
    pub switchtec_pair_size: u32,
    pub dcp_size: u32,
    pub dual_root_complex: bool,
    pub all_pairs_connected: bool,
    pub intra_pix_all_connected: bool,
    pub cross_node_all_connected: bool,
    pub dcp_intra_pix: bool,
    pub pix_groups: Vec<Vec<u32>>,
    pub node_groups: Vec<Vec<u32>>,
    pub dcp_groups: Vec<Vec<u32>>,
    pub ranks: Vec<RankTopologyInfo>,
    pub can_access_matrix: Vec<Vec<bool>>,
}

#[inline]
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

#[inline]
pub(super) fn all_groups_connected(can_access: &[Vec<bool>], group_size: usize) -> bool {
    let n = can_access.len();
    if group_size == 0 || n % group_size != 0 {
        return false;
    }
    (0..n)
        .step_by(group_size)
        .all(|start| group_fully_connected(can_access, start, group_size))
}

pub(super) fn parse_pix_group_size_override(raw: Option<&str>) -> Option<u32> {
    raw.and_then(|s| s.trim().parse::<u32>().ok())
        .filter(|&v| v > 0 && v.is_power_of_two())
}

impl P2pDomainTopology {
    /// Derive `P2pDomainTopology` directly from an already-probed (and post-`enable_all_peers`)
    /// `P2pTopologyMatrix` so `p2p_all_pairs_connected` and `pix_group_size` are never stale (G03).
    pub fn from_topology_matrix(
        matrix: &P2pTopologyMatrix,
        dcp_size: u32,
        pix_group_override: Option<u32>,
    ) -> Result<Self> {
        let device_ids = matrix.device_ids();
        let n = device_ids.len();
        let mut can_access = vec![vec![false; n]; n];
        for i in 0..n {
            for j in 0..n {
                can_access[i][j] = matrix.can_access_peer(i, j);
            }
        }
        Self::from_can_access(device_ids, can_access, dcp_size, pix_group_override)
    }

    /// Probe `runtime`'s peer-access matrix once and derive the 2-level `PIX + NODE` domain
    /// topology aligned with `dcp_size` and optional `pix_group_override` (`SM75_PIX_GROUP_SIZE`).
    pub fn probe_with_override(
        runtime: &CudaRuntime,
        device_ids: &[i32],
        dcp_size: u32,
        pix_group_override: Option<u32>,
    ) -> Result<(P2pTopologyMatrix, Self)> {
        let probed = P2pTopologyMatrix::probe(runtime, device_ids)?;
        let domain = Self::from_topology_matrix(&probed, dcp_size, pix_group_override)?;
        // G03: Preserve `silicon_verified` matrix via `with_pix_group_size` instead of rebuilding via `from_adjacency`.
        let matrix = if domain.pix_group_size != probed.pix_group_size() {
            probed.with_pix_group_size(domain.pix_group_size as usize)
        } else {
            probed
        };
        Ok((matrix, domain))
    }

    /// Derive the 2-level `PIX + NODE` topology from an explicit `can_access` matrix.
    ///
    /// Rules:
    /// - `world_size == 8`: if both 4-GPU quads `[0..4]` and `[4..8]` are mutually P2P-connected,
    ///   defaults to `pix_group_size = 4`, `node_group_size = 4`, `node_group_count = 2`
    ///   (optimal 0.25x cross-RC `PIX4+NODE2` AllReduce and intra-RC Direct `DCP4`). Falls back
    ///   safely to `pix_group_size = 2` (4 Switchtec pairs) when quads lack intra-quad P2P, or `1`.
    /// - `world_size == 4`: preserves 4×T10 Switchtec `pix_group_size = 2` (`node_group_count = 1`),
    ///   keeping existing 4-GPU deployments and `DP=2 × TP4` islands 100% compatible.
    pub fn from_can_access(
        device_ids: &[i32],
        can_access: Vec<Vec<bool>>,
        dcp_size: u32,
        pix_group_override: Option<u32>,
    ) -> Result<Self> {
        let n = device_ids.len();
        if n == 0 {
            return Err(Sm75Error::InvalidConfig(
                "P2pDomainTopology requires at least 1 device".to_string(),
            ));
        }
        if can_access.len() != n || can_access.iter().any(|row| row.len() != n) {
            return Err(Sm75Error::InvalidConfig(format!(
                "P2pDomainTopology adjacency dimensions must be {n}x{n}"
            )));
        }
        let dcp = dcp_size.max(1);
        if (n as u32) % dcp != 0 {
            return Err(Sm75Error::InvalidConfig(format!(
                "topology.dcp={dcp} must divide worker world_size={n}"
            )));
        }

        let all_pairs_connected = (0..n).all(|i| (0..n).all(|j| can_access[i][j]));
        let pairs_ok = n >= 2 && n % 2 == 0 && all_groups_connected(&can_access, 2);
        let switchtec_pair_size = if pairs_ok { 2 } else { 1 };

        let (auto_pix, default_node_size, cross_node_all_connected, mut dual_root_complex) =
            match n {
                8 => {
                    let quads_ok = all_groups_connected(&can_access, 4);
                    let cross_quad_ok = (0..4)
                        .all(|i| (4..8).all(|j| can_access[i][j] && can_access[j][i]));
                    let pix = if quads_ok {
                        4u32
                    } else if pairs_ok {
                        2u32
                    } else {
                        1u32
                    };
                    let dual_rc = quads_ok || (pairs_ok && !cross_quad_ok);
                    (pix, 4u32, cross_quad_ok, dual_rc)
                }
                4 => {
                    let pix = if pairs_ok {
                        2u32
                    } else if all_pairs_connected {
                        4u32
                    } else {
                        1u32
                    };
                    (pix, 4u32, true, false)
                }
                2 => (if pairs_ok { 2u32 } else { 1u32 }, 2u32, true, false),
                1 => (1u32, 1u32, true, false),
                _ => {
                    let pix = if n >= 4 && n % 2 == 0 && pairs_ok {
                        2u32
                    } else if all_pairs_connected {
                        n as u32
                    } else {
                        1u32
                    };
                    (pix, n as u32, true, false)
                }
            };

        let pix_group_size = match pix_group_override {
            Some(ov)
                if ov > 0
                    && ov.is_power_of_two()
                    && (n as u32) % ov == 0
                    && all_groups_connected(&can_access, ov as usize) =>
            {
                ov
            }
            Some(ov) => {
                tracing::warn!(
                    world_size = n,
                    requested_pix_group_size = ov,
                    fallback_pix_group_size = auto_pix,
                    "ignoring SM75_PIX_GROUP_SIZE override unsupported by probed P2P matrix"
                );
                auto_pix
            }
            None => auto_pix,
        };

        let node_group_size = if pix_group_size > default_node_size {
            pix_group_size
        } else {
            default_node_size
        };
        let node_group_count = (n as u32) / node_group_size;
        if n == 8 && node_group_count != 2 {
            dual_root_complex = false;
        }
        let intra_pix_all_connected = all_groups_connected(&can_access, pix_group_size as usize);

        let pix_groups: Vec<Vec<u32>> = (0..n as u32)
            .step_by(pix_group_size as usize)
            .map(|start| (start..start + pix_group_size).collect())
            .collect();
        let node_groups: Vec<Vec<u32>> = (0..n as u32)
            .step_by(node_group_size as usize)
            .map(|start| (start..start + node_group_size).collect())
            .collect();
        let dcp_groups: Vec<Vec<u32>> = (0..n as u32)
            .step_by(dcp as usize)
            .map(|start| (start..start + dcp).collect())
            .collect();

        let dcp_intra_pix = dcp_groups.iter().all(|grp| {
            let first_pix = grp[0] / pix_group_size;
            grp.iter().all(|&r| r / pix_group_size == first_pix)
                && grp.iter().all(|&a| {
                    grp.iter().all(|&b| {
                        a == b
                            || (can_access[a as usize][b as usize]
                                && can_access[b as usize][a as usize])
                    })
                })
        });

        let mut ranks = Vec::with_capacity(n);
        for (rank_idx, &device_id) in device_ids.iter().enumerate() {
            let r = rank_idx as u32;
            let pix_group_id = r / pix_group_size;
            let pix_local_rank = r % pix_group_size;
            let node_group_id = r / node_group_size;
            let physical_node_group_id = if device_id >= 0 {
                (device_id as u32) / 4
            } else {
                0
            };
            let dcp_group_id = r / dcp;
            let dcp_rank = r % dcp;
            ranks.push(RankTopologyInfo {
                rank: r,
                device_id,
                world_size: n as u32,
                pix_group_size,
                pix_group_id,
                pix_local_rank,
                pix_peer_ranks: pix_groups[pix_group_id as usize].clone(),
                node_group_size,
                node_group_count,
                node_group_id,
                physical_node_group_id,
                switchtec_pair_size,
                dcp_size: dcp,
                dcp_group_id,
                dcp_rank,
                dcp_peer_ranks: dcp_groups[dcp_group_id as usize].clone(),
                dcp_intra_pix,
                dual_root_complex,
                p2p_all_pairs_connected: all_pairs_connected,
                intra_pix_all_connected,
                cross_node_all_connected,
            });
        }

        Ok(Self {
            device_ids: device_ids.to_vec(),
            world_size: n as u32,
            pix_group_size,
            node_group_size,
            node_group_count,
            switchtec_pair_size,
            dcp_size: dcp,
            dual_root_complex,
            all_pairs_connected,
            intra_pix_all_connected,
            cross_node_all_connected,
            dcp_intra_pix,
            pix_groups,
            node_groups,
            dcp_groups,
            ranks,
            can_access_matrix: can_access,
        })
    }

    pub fn rank_info(&self, rank: usize) -> Option<&RankTopologyInfo> {
        self.ranks.get(rank)
    }

    pub fn node_group_id(&self, rank: usize) -> Option<u32> {
        self.ranks.get(rank).map(|r| r.node_group_id)
    }

    pub fn pix_group_id(&self, rank: usize) -> Option<u32> {
        self.ranks.get(rank).map(|r| r.pix_group_id)
    }

    pub fn is_same_pix_group(&self, src_rank: usize, dst_rank: usize) -> bool {
        match (self.ranks.get(src_rank), self.ranks.get(dst_rank)) {
            (Some(a), Some(b)) => a.pix_group_id == b.pix_group_id,
            _ => false,
        }
    }

    pub fn is_same_node_group(&self, src_rank: usize, dst_rank: usize) -> bool {
        match (self.ranks.get(src_rank), self.ranks.get(dst_rank)) {
            (Some(a), Some(b)) => a.node_group_id == b.node_group_id,
            _ => false,
        }
    }

    pub fn peer_tier(&self, src_rank: usize, dst_rank: usize) -> P2pLinkTier {
        let n = self.world_size as usize;
        if src_rank >= n || dst_rank >= n {
            return P2pLinkTier::NoDirectP2p;
        }
        if src_rank == dst_rank {
            return P2pLinkTier::SelfLink;
        }
        if !self.can_access_matrix[src_rank][dst_rank]
            || !self.can_access_matrix[dst_rank][src_rank]
        {
            return P2pLinkTier::NoDirectP2p;
        }
        if self.switchtec_pair_size == 2 && src_rank / 2 == dst_rank / 2 {
            P2pLinkTier::SwitchtecPair
        } else if self.is_same_pix_group(src_rank, dst_rank) {
            P2pLinkTier::IntraPix
        } else {
            P2pLinkTier::CrossNode
        }
    }
}
