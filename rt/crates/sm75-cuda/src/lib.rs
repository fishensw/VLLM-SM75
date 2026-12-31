//! Dynamic CUDA Runtime/Driver/cuBLAS/NCCL bindings with `MockCpu` simulation fallback,
//! `BlockingSyncGuard` (Tesla T10 P8 idle power), `StaticArena`, `PinnedRing`,
//! `ThreadLocalCudaGraph`, and `P2pTopologyMatrix`.

pub mod arena;
pub mod ffi;
pub mod graph;
pub mod nvml;
pub mod p2p;
pub mod peer_kv;
pub mod pinned;
pub mod runtime;

pub use arena::{align_up, ArenaSlice, StaticArena, ARENA_ALIGNMENT};
pub use ffi::{
    nccl_status_fallback_str, CUDA_DEVICE_SCHEDULE_BLOCKING_SYNC, CUDA_HOST_ALLOC_PORTABLE,
    CUDA_STREAM_CAPTURE_MODE_THREAD_LOCAL,
};
pub use graph::{
    assert_nccl_forbidden_during_capture, is_thread_local_capture_active,
    nccl_capture_rejection_count, CaptureGuard, ThreadLocalCudaGraph, DEFAULT_DECODE_BUCKETS,
};
pub use nvml::{format_pcie_samples_json, sample_all_pcie_throughput, GpuPcieSample};
pub use p2p::{
    bind_current_thread_to_numa_node, compute_optimal_rank_order_from_topology,
    has_pcie_switch_pairs, parse_linux_cpulist, select_prefill_ar_route_auto,
    select_prefill_fp16_ar_route_v3, should_enable_c202_prefill_ar_v3, AbortableBarrier,
    P2pTopologyMatrix,
};
pub use peer_kv::{
    AsyncP2pPacer, AsyncPeerKvTransfer, P2pPacerSnapshot, P2pPacingConfig, P2pTransferStep,
    PeerKvCopySlice, PeerKvDomain, PeerKvPolicy, PeerKvTransferHeader, PeerTransferCredit,
};
pub use pinned::{PinnedBuffer, PinnedRing};
pub use runtime::{
    format_nccl_init_error_diagnostic, is_fatal_sticky_cuda_error, BlockingSyncGuard, CublasHandle,
    CudaBackend, CudaDeviceProps, CudaEvent, CudaRuntime, CudaStream, DeviceBuffer, DeviceInfo,
    NcclComm, DEFAULT_MOCK_T10_MEM_BYTES, PORTABLE_HOST_ALIGNMENT,
};

pub const SM75_REQUIRED_ARCH: (i32, i32) = (7, 5);

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    #[test]
    fn blocking_sync_guard_sets_0x04_flag() {
        let rt = CudaRuntime::new_mock(4, DEFAULT_MOCK_T10_MEM_BYTES);
        let guard = BlockingSyncGuard::init_device(&rt, 2).unwrap();
        assert_eq!(guard.device_id(), 2);
        assert!(guard.flags_applied());
        assert!(guard.is_blocking_sync());
        assert_eq!(guard.flags(), 0x04);
        assert_eq!(rt.mock_device_flags_for(2), Some(0x04));
        assert_eq!(rt.current_device().unwrap(), 2);
    }

    #[test]
    fn static_arena_alignment_reset_and_oom() {
        let rt = CudaRuntime::new_mock(1, DEFAULT_MOCK_T10_MEM_BYTES);
        let mut arena = StaticArena::new(&rt, 1024).unwrap();
        assert_eq!(arena.capacity_bytes(), 1024);

        let s1 = arena.alloc(17).unwrap();
        assert_eq!(s1.offset(), 0);
        assert_eq!(s1.len(), 17);
        assert_eq!(s1.aligned_len(), 256);
        assert_eq!(s1.device_addr() % 256, 0);

        let mark = arena.checkpoint();
        let s2 = arena.alloc_typed::<f32>(65).unwrap(); // 260 B -> aligned 512 B
        assert_eq!(s2.offset(), 256);
        assert_eq!(s2.aligned_len(), 512);
        assert_eq!(arena.used_bytes(), 768);

        // Requesting 512 B exceeds remaining 256 B -> error without dynamic cudaMalloc.
        assert!(arena.alloc(512).is_err());

        // Restore checkpoint back to 256 B.
        arena.restore(mark);
        assert_eq!(arena.used_bytes(), 256);
        assert_eq!(arena.peak_used_bytes(), 768);

        // O(1) reset clears used bytes while preserving peak watermark.
        arena.reset();
        assert_eq!(arena.used_bytes(), 0);
        assert_eq!(arena.remaining_bytes(), 1024);
        assert_eq!(arena.peak_used_bytes(), 768);
        assert_eq!(arena.reset_count(), 1);
    }

    #[test]
    fn pinned_ring_double_buffer_h2d_roundtrip() {
        let rt = CudaRuntime::new_mock(1, DEFAULT_MOCK_T10_MEM_BYTES);
        let stream = rt.create_stream().unwrap();
        let mut ring = PinnedRing::double_buffered(&rt, 512).unwrap();
        assert_eq!(ring.num_slots(), 2);
        assert_eq!(ring.total_bytes(), 1024);

        let dev = rt.alloc_device(1024).unwrap();
        let chunk0: Vec<u8> = (0..512).map(|i| (i & 0xFF) as u8).collect();
        let chunk1: Vec<u8> = (0..512).map(|i| ((i * 7) & 0xFF) as u8).collect();

        unsafe {
            let slot0 = ring
                .stage_and_copy_h2d_async(&rt, dev.raw_mut_ptr(), &chunk0, &stream)
                .unwrap();
            assert_eq!(slot0, 0);
            let dst1 = (dev.raw_mut_ptr() as *mut u8).add(512) as *mut libc::c_void;
            let slot1 = ring
                .stage_and_copy_h2d_async(&rt, dst1, &chunk1, &stream)
                .unwrap();
            assert_eq!(slot1, 1);
        }
        ring.wait_all().unwrap();
        assert_eq!(ring.submitted_transfers(), 2);

        let mut host_out = vec![0u8; 1024];
        dev.copy_to_host(&mut host_out).unwrap();
        assert_eq!(&host_out[..512], &chunk0[..]);
        assert_eq!(&host_out[512..], &chunk1[..]);
    }

    #[test]
    fn thread_local_cuda_graph_rejects_nccl_during_capture() {
        let rt = CudaRuntime::new_mock(4, DEFAULT_MOCK_T10_MEM_BYTES);
        let stream = rt.create_stream().unwrap();
        let comms = rt.init_nccl_comms(&[0, 1, 2, 3]).unwrap();
        let mut graph = ThreadLocalCudaGraph::with_default_buckets(Arc::clone(&rt));

        assert_eq!(graph.select_bucket(3), Some(4));
        assert_eq!(graph.select_bucket(1), Some(1));
        assert!(!is_thread_local_capture_active());

        let before_rejects = nccl_capture_rejection_count();
        let buf = rt.alloc_device(256).unwrap();
        let raw_ptr = buf.raw_mut_ptr();

        // Attempting NCCL inside ThreadLocal capture MUST fail and NOT cache the bucket.
        let err = graph.capture_bucket(4, &stream, |s| unsafe {
            comms[0].all_reduce_f16(raw_ptr as *const libc::c_void, raw_ptr, 128, s)
        });
        assert!(err.is_err());
        assert!(!graph.has_bucket(4));
        assert!(!is_thread_local_capture_active());
        assert!(nccl_capture_rejection_count() > before_rejects);

        // Clean P2P-only capture succeeds and replays.
        graph
            .capture_bucket(4, &stream, |_s| {
                assert!(is_thread_local_capture_active());
                Ok(())
            })
            .unwrap();
        assert!(!is_thread_local_capture_active());
        assert!(graph.has_bucket(4));
        assert_eq!(graph.capture_mode(), CUDA_STREAM_CAPTURE_MODE_THREAD_LOCAL);

        graph.replay_bucket(4, &stream).unwrap();
        assert_eq!(graph.bucket_replay_count(4), 1);
        assert_eq!(graph.total_replays(), 1);

        // Outside capture, NCCL collective is allowed again.
        unsafe {
            comms[0]
                .all_reduce_f16(raw_ptr as *const libc::c_void, raw_ptr, 128, &stream)
                .unwrap();
        }
    }

    #[test]
    fn p2p_topology_switchtec_pix_pairs_on_4x_and_8x_t10() {
        let rt = CudaRuntime::new_mock(8, DEFAULT_MOCK_T10_MEM_BYTES);
        let mut topo4 = P2pTopologyMatrix::probe(&rt, &[0, 1, 2, 3]).unwrap();
        assert_eq!(topo4.world_size(), 4);
        assert_eq!(topo4.pix_group_size(), 2);
        assert!(topo4.all_pairs_connected());
        assert_eq!(topo4.pix_peers(0), vec![0, 1]);
        assert_eq!(topo4.pix_peers(1), vec![0, 1]);
        assert_eq!(topo4.pix_peers(2), vec![2, 3]);
        assert_eq!(topo4.pix_group_id(3), 1);
        assert_eq!(topo4.dcp_peer_groups(2).unwrap(), vec![vec![0, 1], vec![2, 3]]);
        let links = topo4.enable_all_peers(&rt).unwrap();
        assert_eq!(links, 12); // 4 * 3 directed links
        assert!(topo4.is_peer_enabled(0, 1));

        let topo8 = P2pTopologyMatrix::switchtec_t10_mock(8);
        assert_eq!(topo8.pix_group_size(), 2);
        assert_eq!(topo8.pix_peers(6), vec![6, 7]);
        assert_eq!(
            topo8.dcp_peer_groups(4).unwrap(),
            vec![vec![0, 1, 2, 3], vec![4, 5, 6, 7]]
        );
    }

    #[test]
    fn nccl_reduce_scatter_all_gather_and_raw_stream_graph_keys() {
        let rt = CudaRuntime::new_mock(2, DEFAULT_MOCK_T10_MEM_BYTES);
        let stream = rt.create_stream().unwrap();
        let comms = rt.init_nccl_comms(&[0, 1]).unwrap();

        // Test all_gather_f16 (rank 1 writes into second half of recvbuf).
        let mut send_f16 = rt.alloc_device(8).unwrap(); // 4 f16
        let recv_f16 = rt.alloc_device(16).unwrap(); // 8 f16
        send_f16
            .copy_from_host(&[1, 2, 3, 4, 5, 6, 7, 8])
            .unwrap();
        unsafe {
            comms[1]
                .all_gather_f16(send_f16.as_ptr(), recv_f16.raw_mut_ptr(), 4, &stream)
                .unwrap();
        }
        let mut out_f16 = vec![0u8; 16];
        recv_f16.copy_to_host(&mut out_f16).unwrap();
        assert_eq!(&out_f16[8..16], &[1, 2, 3, 4, 5, 6, 7, 8]);

        // Test reduce_scatter_f16 (rank 1 reads second half of sendbuf).
        let scattered = rt.alloc_device(8).unwrap();
        unsafe {
            comms[1]
                .reduce_scatter_f16(recv_f16.as_ptr(), scattered.raw_mut_ptr(), 4, &stream)
                .unwrap();
        }
        let mut out_rs = vec![0u8; 8];
        scattered.copy_to_host(&mut out_rs).unwrap();
        assert_eq!(&out_rs[..], &[1, 2, 3, 4, 5, 6, 7, 8]);

        // Test all_gather_i32 (rank 1 writes 2 i32 = 8 bytes at offset 8).
        let mut send_i32 = rt.alloc_device(8).unwrap();
        let recv_i32 = rt.alloc_device(16).unwrap();
        let vals = [11i32, 22i32];
        let mut val_bytes = [0u8; 8];
        val_bytes[..4].copy_from_slice(&vals[0].to_le_bytes());
        val_bytes[4..8].copy_from_slice(&vals[1].to_le_bytes());
        send_i32.copy_from_host(&val_bytes).unwrap();
        unsafe {
            comms[1]
                .all_gather_i32(send_i32.as_ptr(), recv_i32.raw_mut_ptr(), 2, &stream)
                .unwrap();
        }
        let mut out_i32 = vec![0u8; 16];
        recv_i32.copy_to_host(&mut out_i32).unwrap();
        assert_eq!(&out_i32[8..16], &val_bytes);

        // Test composite usize key + raw stream graph capture/replay and NCCL rejection.
        let mut graph = ThreadLocalCudaGraph::with_default_buckets(Arc::clone(&rt));
        let composite_key: usize = (4 << 8) | 0x3;
        unsafe {
            assert!(graph
                .capture_key_on_raw_stream(composite_key, stream.raw(), || {
                    comms[0].all_gather_i32(send_i32.as_ptr(), recv_i32.raw_mut_ptr(), 2, &stream)
                })
                .is_err());
            assert!(!graph.has_key(composite_key));

            graph
                .capture_key_on_raw_stream(composite_key, stream.raw(), || Ok(()))
                .unwrap();
            assert!(graph.has_key(composite_key));
            graph
                .replay_key_on_raw_stream(composite_key, stream.raw())
                .unwrap();
            assert_eq!(graph.key_replay_count(composite_key), 1);
        }
    }
}
