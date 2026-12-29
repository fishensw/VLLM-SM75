use super::*;

#[test]
    fn tp_sync_wave1_to_3_collectives_exact_across_4_ranks() {
        let sync = TpSyncState::new(4);
        let mut handles = Vec::new();
        for rank in 0..4u32 {
            let s = Arc::clone(&sync);
            handles.push(std::thread::spawn(move || {
                // 1. exchange_dcp_peers (dcp_size=2 -> groups {0,1} and {2,3})
                let my_entry = DcpPeerEntry {
                    out_bufs: [0x1000 + rank as usize, 0],
                    lse_bufs: [0x2000 + rank as usize, 0],
                    q_bufs: [0x3000 + rank as usize, 0x4000 + rank as usize],
                    flag_ptr: 0x5000 + rank as usize,
                };
                let peers = s.exchange_dcp_peers(rank, 2, my_entry);
                assert_eq!(peers.len(), 2);
                let g0 = ((rank as usize) / 2) * 2;
                assert_eq!(peers[0].out_bufs[0], 0x1000 + g0);
                assert_eq!(peers[1].out_bufs[0], 0x1000 + g0 + 1);
                assert_eq!(peers[1].flag_ptr, 0x5000 + g0 + 1);

                // 2. reduce_vocab_argmax_batch (4 verify rows, including exact tie-break!)
                let local_ids = [
                    rank * 100 + 1,
                    rank * 100 + 2,
                    rank * 100 + 3,
                    rank * 100 + 4,
                ];
                let local_vals = [
                    if rank == 3 { 8.0 } else { 1.0 },
                    5.0, // exact tie across all ranks -> rank 0's smallest token id wins!
                    if rank == 1 { 12.5 } else { f32::NAN },
                    if rank == 2 { -0.5 } else { -3.0 },
                ];
                let winners = s.reduce_vocab_argmax_batch(rank, &local_ids, &local_vals);
                assert_eq!(winners, vec![301, 2, 103, 204]);

                // 3. merge_vocab_topk_batch (2 rows, top_k=3)
                let tk_ids = [
                    rank * 10 + 1,
                    rank * 10 + 2,
                    rank * 10 + 3,
                    rank * 10 + 4,
                    rank * 10 + 5,
                    rank * 10 + 6,
                ];
                let tk_vals = [
                    (rank as f32) * 2.0 + 1.0,
                    (rank as f32) * 2.0,
                    (rank as f32) * 2.0 - 1.0,
                    10.0 - (rank as f32),
                    5.0 - (rank as f32),
                    1.0,
                ];
                let (m_ids, m_vals) = s.merge_vocab_topk_batch(rank, &tk_ids, &tk_vals, 2, 3);
                assert_eq!(m_ids, vec![31, 32, 21, 4, 14, 24]);
                assert!((m_vals[0] - 7.0).abs() < 1e-6);
                assert!((m_vals[1] - 6.0).abs() < 1e-6);
                assert!((m_vals[2] - 5.0).abs() < 1e-6);
                assert!((m_vals[3] - 10.0).abs() < 1e-6);

                // 4. sum_f32_slice
                let partial = [rank as f32 + 1.0, (rank as f32) * 10.0, -0.5];
                let summed = s.sum_f32_slice(rank, &partial);
                assert!((summed[0] - 10.0).abs() < 1e-6);
                assert!((summed[1] - 60.0).abs() < 1e-6);
                assert!((summed[2] - (-2.0)).abs() < 1e-6);

                // 5. broadcast_ple_buffer
                let r0_data = [0x3C00u16, 0x4000, 0x4200, 0x4400];
                let mut out_ple = Vec::new();
                s.broadcast_ple_buffer(
                    rank,
                    if rank == 0 { Some(&r0_data) } else { None },
                    &mut out_ple,
                );
                assert_eq!(out_ple, r0_data);
            }));
        }
        for h in handles {
            h.join().unwrap();
        }
    }

    #[test]
    fn model_execution_context_domain_topology_defaults_and_builders() {
        let rt = CudaRuntime::new_mock(8, sm75_cuda::DEFAULT_MOCK_T10_MEM_BYTES);
        let mut cfg = Sm75Config::default();
        cfg.topology.tp = 8;
        cfg.topology.ep = 8;
        cfg.topology.dcp = 4;

        // Backward-compatible defaults: node_group_id=0, node_group_count=1, dcp_group_id=0, dcp_rank=0.
        let ctx = ModelExecutionContext::new(cfg.clone(), 5, 5, Arc::clone(&rt), None).unwrap();
        assert_eq!(ctx.pix_group_size, 4);
        assert_eq!(ctx.node_group_id, 0);
        assert_eq!(ctx.node_group_count, 1);
        assert_eq!(ctx.dcp_group_id, 0);
        assert_eq!(ctx.dcp_rank, 0);
        assert_eq!(ctx.p2p_buffers.as_ref().unwrap().pix_group_size, 4);

        // Individual with_* builders.
        let ctx = ctx
            .with_node_group_id(1)
            .with_node_group_count(2)
            .with_dcp_group_id(1)
            .with_dcp_rank(1);
        assert_eq!(ctx.node_group_id, 1);
        assert_eq!(ctx.node_group_count, 2);
        assert_eq!(ctx.dcp_group_id, 1);
        assert_eq!(ctx.dcp_rank, 1);

        // Zero node_group_count clamps safely to 1.
        let ctx = ctx.with_node_group_count(0);
        assert_eq!(ctx.node_group_count, 1);

        // One-line composite builder propagates pix_group_size to p2p_buffers and sets all 4 fields.
        let ctx2 = ModelExecutionContext::new(cfg, 6, 6, rt, None)
            .unwrap()
            .with_domain_topology(2, 1, 2, 1, 2);
        assert_eq!(ctx2.pix_group_size, 2);
        assert_eq!(ctx2.p2p_buffers.as_ref().unwrap().pix_group_size, 2);
        assert_eq!(ctx2.node_group_id, 1);
        assert_eq!(ctx2.node_group_count, 2);
        assert_eq!(ctx2.dcp_group_id, 1);
        assert_eq!(ctx2.dcp_rank, 2);
    }

    #[test]
    fn tp_sync_8gpu_p2p_and_dcp4_workspace_exact() {
        let rt = CudaRuntime::new_mock(8, sm75_cuda::DEFAULT_MOCK_T10_MEM_BYTES);
        let sync = TpSyncState::new(8);
        let mut handles = Vec::new();
        for rank in 0..8u32 {
            let rt_r = Arc::clone(&rt);
            let s = Arc::clone(&sync);
            handles.push(std::thread::spawn(move || {
                // 8-GPU global UVA P2P pointer exchange.
                let (bufs, flags) = s.register_and_exchange_p2p(
                    rank as usize,
                    0x10_0000 + (rank as u64) * 0x1000,
                    0x20_0000 + (rank as u64) * 0x1000,
                );
                assert_eq!(bufs.len(), 8);
                assert_eq!(flags.len(), 8);
                assert_eq!(bufs[7], 0x10_7000);
                assert_eq!(flags[4], 0x20_4000);

                // TP8+DCP4 quad peer groups: {0,1,2,3} and {4,5,6,7} with 2 Q heads/rank -> 8 total.
                let dcp_rank = (rank % 4) as usize;
                let mut dcp_ws = DcpDirectWorkspace::allocate(&rt_r, 4, dcp_rank, 16, 2, 256).unwrap();
                let ok = dcp_ws.exchange_peers(rank, &s).unwrap();
                assert!(ok);
                let args = dcp_ws.build_lse_reduce_args(
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null_mut(),
                    8,
                    8,
                );
                assert_eq!(args.world_size, 4);
                assert_eq!(args.rank, dcp_rank as i32);
                assert_eq!(args.total_heads, 8);
                assert_eq!(args.head_dim, 256);
                assert_eq!(args.output_token_stride, 8 * 256);
                assert_eq!(args.lse_token_stride, 8);
            }));
        }
        for h in handles {
            h.join().unwrap();
        }
    }

    #[test]
    fn dual_rc_intra_pix_dcp_decoupled_from_global_tp_p2p_and_lazy_prefill_staging() {
        let rt = CudaRuntime::new_mock(8, sm75_cuda::DEFAULT_MOCK_T10_MEM_BYTES);
        let sync = TpSyncState::new(8);
        let mut cfg = Sm75Config::default();
        cfg.topology.tp = 8;
        cfg.topology.ep = 8;
        cfg.topology.dcp = 4;

        // 1. When p2p_all_pairs_ok == false (8-GPU Dual-RC [0..4]|[4..8] without cross-RC P2P),
        //    ModelExecutionContext skips P2pScratchBuffers allocation completely, yet
        //    exchange_intra_pix_dcp_peers(4) enables DCP4 while global TP P2P stays disabled.
        let mut handles = Vec::new();
        for rank in 0..8u32 {
            let rt_r = Arc::clone(&rt);
            let s = Arc::clone(&sync);
            let cfg_r = cfg.clone();
            handles.push(std::thread::spawn(move || {
                let mut ctx =
                    ModelExecutionContext::new_with_p2p_options(cfg_r, rank, rank as i32, rt_r, None, false)
                        .unwrap()
                        .with_tp_sync(Arc::clone(&s))
                        .with_domain_topology(4, (rank / 4) as usize, 2, (rank / 4) as usize, (rank % 4) as usize);
                assert!(ctx.p2p_buffers.is_none());
                assert!(!ctx.dcp_peers_ready());

                let dcp_ok = ctx.exchange_intra_pix_dcp_peers(4).unwrap();
                assert!(dcp_ok);
                assert!(ctx.dcp_peers_ready());
                assert!(ctx.p2p_buffers.is_none());

                // Verify TpSyncState::barrier_all_ok lockstep semantics (#2032).
                assert!(s.barrier_all_ok(rank, true));
                assert!(!s.barrier_all_ok(rank, rank != 3));
            }));
        }
        for h in handles {
            h.join().unwrap();
        }

        // 2. When p2p_all_pairs_ok == true, prefill_staging aligns with `P2pDmaMode::from_env()`
        //    (`auto`/unset or `1` allocates staging on multi-GPU TP; explicit `0` keeps 16 B dummy),
        //    and P1-03 per-token arena sizes match `kPerTokMaxTokens = 64` (67 epochs, 132*ws flags).
        assert_eq!(P2P_PER_TOK_MAX_TOKENS, 64);
        assert_eq!(P2P_PER_TOK_ARENA_SLOT_ELEMS, 64 * 2048 + 64);
        assert_eq!(P2P_EPOCH_SLOTS, 67);
        {
            let ctx_p2p = ModelExecutionContext::new_with_p2p_options(cfg, 0, 0, rt.clone(), None, true).unwrap();
            let p2p = ctx_p2p.p2p_buffers.as_ref().unwrap();
            if env_enable_p2p_dma() {
                assert!(p2p.prefill_slot_elems > 0);
                assert!(p2p.prefill_staging.len() > 16);
            } else {
                assert_eq!(p2p.prefill_slot_elems, 0);
                assert_eq!(p2p.prefill_staging.len(), 16);
            }
            assert_eq!(p2p.epoch.len(), P2P_EPOCH_SLOTS * std::mem::size_of::<u64>());
            assert_eq!(
                p2p.local_flags.len(),
                (2 + 2 * (P2P_PER_TOK_MAX_TOKENS + 1)) * 8 * std::mem::size_of::<u32>()
            );
        }
        // Verify per-token arena enables cleanly when max_elems >= P2P_PER_TOK_ARENA_SLOT_ELEMS (131136).
        let p2p_64 = P2pScratchBuffers::allocate(&rt, 4, 0, 2, 128 * 2048).unwrap();
        assert!(p2p_64.max_elems >= P2P_PER_TOK_ARENA_SLOT_ELEMS);
        assert_eq!(
            p2p_64.local_staging.len(),
            2 * 4 * (128 * 2048 + P2P_PER_TOK_ARENA_SLOT_ELEMS) * 2
        );
    }
