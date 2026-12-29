use super::*;
#[allow(unused_imports)]
use sm75_core::Sm75Error;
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
use std::collections::{HashMap, VecDeque};
#[allow(unused_imports)]
use std::path::{Component, Path, PathBuf};
#[allow(unused_imports)]
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicU8, AtomicUsize, Ordering};
#[allow(unused_imports)]
use std::sync::{Arc, Condvar, Mutex as StdMutex, OnceLock, Weak};
#[allow(unused_imports)]
use std::thread;
#[allow(unused_imports)]
use std::time::Instant;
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
