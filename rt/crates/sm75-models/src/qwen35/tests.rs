//! Unit tests for `Qwen38FullGpuRunner`.
use super::*;
    use super::*;
    use sm75_cuda::DEFAULT_MOCK_T10_MEM_BYTES;
    use sm75_loader::f16_bits_to_f32;

    #[test]
    fn q38_dense_table_slice_requires_in_order_adjacent_slots() {
        assert_eq!(q38_dense_table_start(&[0, 1]), Some(0));
        assert_eq!(q38_dense_table_start(&[3]), Some(3));
        assert_eq!(q38_dense_table_start(&[2, 3]), Some(2));
        for slots in [&[1, 0][..], &[0, 2], &[1, 1], &[-1], &[]] {
            assert_eq!(q38_dense_table_start(slots), None);
        }
    }

    #[test]
    fn q38_profile_reuses_events_and_resets_phase_totals() {
        let rt = CudaRuntime::new_mock(1, DEFAULT_MOCK_T10_MEM_BYTES);
        let stream = rt.create_stream().unwrap();
        let mut profile = Q38PrefillProfile::new(&rt, 1).unwrap();
        profile.begin(&stream).unwrap();
        for phase in ["mlp", "tp_post_mlp", "mlp"] {
            profile.mark(&stream, phase).unwrap();
        }
        let totals = profile.finish().unwrap();
        assert_eq!(totals["mlp"], (2, 0.0));
        assert_eq!(totals["tp_post_mlp"].0, 1);
        profile.begin(&stream).unwrap();
        profile.mark(&stream, "fa2_dcp").unwrap();
        let totals = profile.finish().unwrap();
        assert_eq!(totals.len(), 1);
        assert_eq!(totals["fa2_dcp"].0, 1);
        profile.begin(&stream).unwrap();
        for phase in [
            "embedding",
            "attention_projection_kv",
            "dcp_gather",
            "fa2_dcp",
            "dcp_reduce",
            "attention_remaining",
            "attention_output",
            "tp_nccl",
            "tp_post_attention",
            "mlp",
            "tp_nccl",
            "tp_post_mlp",
        ] {
            profile.mark(&stream, phase).unwrap();
        }
        assert_eq!(profile.finish().unwrap()["tp_nccl"].0, 2);
    }

    fn assert_send_sync_model<T: ModelForward + Send + Sync>() {}

    #[test]
    fn qwen38_full_gpu_runner_satisfies_contract_c_r2_2_traits() {
        assert_send_sync_model::<Qwen38FullGpuRunner>();
    }

    #[test]
    fn qwen38_tp_shard_layout_matches_tp1_tp2_tp4_tp8_and_dcp1_dcp2_dcp4() {
        let tp1 = compute_qwen38_tp_shard_layout(0, 1, 1, QWEN38_VOCAB_SIZE).unwrap();
        assert_eq!(
            (tp1.dcp, tp1.dcp_rank, tp1.head_tp, tp1.q_local, tp1.kv_local, tp1.inter_local, tp1.vocab_local),
            (1, 0, 1, 24, 4, 17408, 248320)
        );

        let tp4 = compute_qwen38_tp_shard_layout(2, 4, 1, QWEN38_VOCAB_SIZE).unwrap();
        assert_eq!(
            (tp4.q_local, tp4.kv_local, tp4.kv_rank, tp4.inter_local, tp4.vocab_local),
            (6, 1, 2, 4352, 62080)
        );
        assert_eq!((tp4.gdn_q_local, tp4.gdn_v_local, tp4.gdn_conv_ch), (4, 12, 2560));

        // TP4 + DCP2: head_tp = 2, kv_local = 2, groups {0,1} -> kv_rank=0 and {2,3} -> kv_rank=1.
        for r in 0..4 {
            let s = compute_qwen38_tp_shard_layout(r, 4, 2, QWEN38_VOCAB_SIZE).unwrap();
            assert_eq!((s.dcp, s.dcp_rank, s.head_tp), (2, r % 2, 2));
            assert_eq!((s.q_local, s.kv_local, s.kv_rank), (6, 2, r / 2));
            assert_eq!((s.dcp * s.q_local) / s.kv_local, 6); // GQA ratio 6 <= QSA_BLOCK_M=8
        }

        // TP4 + DCP4: head_tp = 1, kv_local = 4, kv_rank = 0.
        let tp4_d4 = compute_qwen38_tp_shard_layout(3, 4, 4, QWEN38_VOCAB_SIZE).unwrap();
        assert_eq!((tp4_d4.dcp, tp4_d4.dcp_rank, tp4_d4.head_tp, tp4_d4.q_local, tp4_d4.kv_local, tp4_d4.kv_rank), (4, 3, 1, 6, 4, 0));

        // TP8 + DCP1 replicates KV across pairs (`kv_rank = (rank * 4) / 8`).
        let tp8_r0 = compute_qwen38_tp_shard_layout(0, 8, 1, QWEN38_VOCAB_SIZE).unwrap();
        let tp8_r1 = compute_qwen38_tp_shard_layout(1, 8, 1, QWEN38_VOCAB_SIZE).unwrap();
        let tp8_r7 = compute_qwen38_tp_shard_layout(7, 8, 1, QWEN38_VOCAB_SIZE).unwrap();
        assert_eq!((tp8_r0.q_local, tp8_r0.kv_local, tp8_r0.kv_rank, tp8_r0.inter_local), (3, 1, 0, 2176));
        assert_eq!(tp8_r1.kv_rank, 0);
        assert_eq!(tp8_r7.kv_rank, 3);
        assert_eq!(tp8_r7.vocab_local, 31040);

        // TP8 + DCP4: head_tp = 2, kv_local = 2, groups {0..3} -> kv_rank=0, {4..7} -> kv_rank=1.
        for r in 0..8 {
            let s = compute_qwen38_tp_shard_layout(r, 8, 4, QWEN38_VOCAB_SIZE).unwrap();
            assert_eq!((s.dcp, s.dcp_rank, s.head_tp), (4, r % 4, 2));
            assert_eq!((s.q_local, s.kv_local, s.kv_rank), (3, 2, r / 4));
            assert_eq!((s.dcp * s.q_local) / s.kv_local, 6);
        }

        // Invalid DCP > TP is rejected.
        assert!(compute_qwen38_tp_shard_layout(0, 2, 4, QWEN38_VOCAB_SIZE).is_err());

        // Verify DCP slot remapping and per-rank local visible length (`cp_interleave = 1`).
        let bt = [10i32, 20i32];
        assert_eq!(compute_q38_dcp_slot(2, 0, &bt, 0, 999), 10 * 16 + 0);
        assert_eq!(compute_q38_dcp_slot(2, 1, &bt, 0, 999), -1);
        assert_eq!(compute_q38_dcp_slot(2, 1, &bt, 1, 999), 10 * 16 + 0);
        assert_eq!(compute_q38_dcp_slot(2, 0, &bt, 31, 999), -1);
        assert_eq!(compute_q38_dcp_slot(2, 1, &bt, 31, 999), 10 * 16 + 15);
        assert_eq!(compute_q38_dcp_slot(2, 0, &bt, 32, 999), 20 * 16 + 0);
        assert_eq!(compute_q38_dcp_local_vis_len(0, 2, 0), 1);
        assert_eq!(compute_q38_dcp_local_vis_len(0, 2, 1), 0);
        assert_eq!(compute_q38_dcp_local_vis_len(31, 2, 0), 16);
        assert_eq!(compute_q38_dcp_local_vis_len(31, 2, 1), 16);
        assert_eq!(compute_q38_dcp_local_vis_len(32, 2, 0), 17);
        assert_eq!(compute_q38_dcp_local_vis_len(32, 2, 1), 16);
    }

    #[test]
    fn qwen38_rmsnorm_plus_one_pre_offset_helper_exact() {
        let raw = [-0.5f32, 0.0, 0.25, 1.5, -1.0];
        let encoded = f32_add_unit_offset_to_f16(&raw);
        let decoded: Vec<f32> = encoded.iter().map(|&bits| f16_bits_to_f32(bits)).collect();
        assert_eq!(decoded, vec![0.5, 1.0, 1.25, 2.5, 0.0]);
    }

    #[test]
    fn qwen38_runtime_meta_parses_3_to_1_gdn_full_attn_and_gate_type() {
        let cfg = r#"{
            "text_config": {
                "num_hidden_layers": 64,
                "hidden_size": 5120,
                "intermediate_size": 17408,
                "num_attention_heads": 24,
                "num_key_value_heads": 4,
                "head_dim": 256,
                "partial_rotary_factor": 0.25,
                "rope_theta": 10000000.0,
                "output_gate_type": "silu"
            }
        }"#;
        let meta = Qwen38RuntimeMeta::from_config_json(Some(cfg));
        assert_eq!(meta.num_layers, 64);
        assert_eq!(meta.rotary_dim, 64);
        assert!(!meta.gdn_gate_sigmoid);
        let full_attn_count = (0..meta.num_layers).filter(|&l| meta.is_full_attn(l)).count();
        assert_eq!(full_attn_count, 16);
        assert_eq!(meta.num_layers - full_attn_count, 48);
    }

    #[test]
    fn q38_pool3_eviction_skips_pinned_snapshots_and_rejects_full_batch() {
        let rt = CudaRuntime::new_mock(1, DEFAULT_MOCK_T10_MEM_BYTES);
        let stream = rt.create_stream().unwrap();
        let mut bank = Q38Pool3CheckpointBank::with_host_spill_cap(1, 1, 16, 1, 2);
        bank.ensure_slot(&rt, &stream, 0).unwrap();
        let spill = |bank: &mut Q38Pool3CheckpointBank, hash| {
            bank.mark_committed_with_hash(0, 384, Some(hash));
            bank.spill_slot_to_host(&rt, &stream, Some(hash), 0)
                .unwrap()
        };
        assert!(spill(&mut bank, 1));
        assert!(spill(&mut bank, 2));
        assert!(bank.restore_offset_matches(0, 1, 384, true));
        assert!(!bank.restore_offset_matches(0, 1, 320, true));
        assert!(!bank.restore_offset_matches(0, 7, 384, true));
        let (offset, first) = bank.host_snapshot(1).unwrap();
        assert_eq!(offset, 384);
        let second = bank.host_snapshot(2).unwrap().1;
        let pin = first.upgrade().unwrap();
        assert!(spill(&mut bank, 3));
        assert!(second.upgrade().is_none());
        let third = bank.host_snapshot(3).unwrap().1.upgrade().unwrap();
        assert!(!spill(&mut bank, 4));
        assert!(!spill(&mut bank, 1));
        assert_eq!(bank.host_spill.len(), 2);
        assert!(!bank.has_committed(0, -1));
        assert!(bank
            .restore_host_to_gpu_slot(&rt, &stream, Some(1), 0)
            .unwrap());
        assert!(bank.restore_offset_matches(0, 1, 384, false));
        assert!(!bank.restore_offset_matches(0, 1, 320, false));
        assert!(!bank.restore_offset_matches(0, 1, u32::MAX, false));
        drop(pin);
        assert!(spill(&mut bank, 4));
        assert!(first.upgrade().is_none());
        assert_eq!(Arc::strong_count(&third), 2);
        assert_eq!(bank.host_spill_lru, [3, 4]);
    }

    #[test]
    fn qwen38_pool3_gdn_checkpoint_bank_enforces_max_slots_single_alloc_and_budget() {
        let rt = CudaRuntime::new_mock(1, DEFAULT_MOCK_T10_MEM_BYTES);
        let stream = rt.create_stream().unwrap();
        let mut bank = Q38Pool3CheckpointBank::new(4, 12, 2560, 4);
        assert_eq!(bank.capacity_slots, 0);
        assert!(!bank.has_committed(1, 2048));
        bank.ensure_slot(&rt, &stream, 1).unwrap();
        assert_eq!(bank.capacity_slots, 4);
        // Hard upper-bound guard rejects `ckpt_slot >= max_slots`.
        assert!(bank.ensure_slot(&rt, &stream, 4).is_err());
        assert!(bank.ensure_slot(&rt, &stream, 9).is_err());

        bank.mark_committed(1, 2048);
        assert!(bank.has_committed(1, 2048));
        assert!(!bank.has_committed(1, 4096));
        bank.evict(1);
        assert!(!bank.has_committed(1, 2048));

        // Verify Qwen3.8 TP4 default Pool3 reservation (8 slots ~= 294 MiB).
        let bytes = Q38Pool3CheckpointBank::bytes_for_slots(
            48,
            12,
            2560,
            DEFAULT_QWEN38_POOL3_MAX_SLOTS,
        );
        assert!(bytes > 280 * 1024 * 1024 && bytes < 310 * 1024 * 1024);

        // Verify TP4/TP8 multi-rank KV DMA disjoint host offsets for Qwen3.8 FP8 KV blocks.
        let payload = 16 * 2 * QWEN38_PAGE_SIZE * 1 * 256; // 131,072 B/rank
        for r in 0..4 {
            assert_eq!(
                compute_rank_kv_dma_offset(r, 4, payload, payload * 4).unwrap(),
                r * payload
            );
        }
        assert!(compute_rank_kv_dma_offset(3, 4, payload, payload * 3).is_err());

        // Verify real D2H spill -> GPU zeroing -> H2D restore bit-exact roundtrip + LRU cap,
        // including PreForward `register_slot_hash` -> `ensure_slot` -> `mark_committed` preserving `block_hash`.
        let mut spill_bank = Q38Pool3CheckpointBank::with_host_spill_cap(2, 1, 16, 2, 2);
        spill_bank.register_slot_hash(0, 0xAA01);
        spill_bank.ensure_slot(&rt, &stream, 0).unwrap();
        let ssm_b = spill_bank.ssm_slot_bytes();
        let conv_b = spill_bank.conv_slot_bytes();
        let pat_ssm: Vec<u8> = (0..ssm_b).map(|i| ((i * 7 + 3) & 0xFF) as u8).collect();
        let pat_conv: Vec<u8> = (0..conv_b).map(|i| ((i * 13 + 5) & 0xFF) as u8).collect();
        unsafe {
            rt.memcpy_h2d_async(spill_bank.gdn_ssm[0].raw_mut_ptr(), &pat_ssm, &stream)
                .unwrap();
            rt.memcpy_h2d_async(spill_bank.gdn_conv[0].raw_mut_ptr(), &pat_conv, &stream)
                .unwrap();
        }
        spill_bank.mark_committed(0, 2048);
        assert!(spill_bank.gpu_slot_matches_hash(0, 0xAA01));
        // Empty slot 1 must NOT spill garbage.
        assert!(!spill_bank
            .spill_slot_to_host(&rt, &stream, Some(0xDEAD), 1)
            .unwrap());
        assert!(!spill_bank.host_spill.contains_key(&0xDEAD));
        // Delayed metadata for a different hash must not spill or evict the resident state.
        assert!(!spill_bank
            .spill_slot_to_host(&rt, &stream, Some(0xBAD), 0)
            .unwrap());
        assert!(spill_bank.gpu_slot_matches_hash(0, 0xAA01));
        assert!(!spill_bank.host_spill.contains_key(&0xBAD));
        let mut no_spill = Q38Pool3CheckpointBank::with_host_spill_cap(1, 1, 16, 1, 0);
        no_spill.ensure_slot(&rt, &stream, 0).unwrap();
        no_spill.mark_committed_with_hash(0, 2048, Some(0xBAD));
        assert!(!no_spill.spill_slot_to_host(&rt, &stream, Some(0xBAD), 0).unwrap());
        assert!(!no_spill.has_committed(0, -1));
        assert!(no_spill.host_spill.is_empty());
        // Occupied slot 0 spills to host RAM cleanly.
        assert!(spill_bank
            .spill_slot_to_host(&rt, &stream, Some(0xAA01), 0)
            .unwrap());
        assert!(!spill_bank.has_committed(0, -1));
        assert!(spill_bank.host_spill.contains_key(&0xAA01));

        // Restore host snapshot 0xAA01 into a DIFFERENT GPU slot (slot 1) and verify bit-exact!
        assert!(spill_bank
            .restore_host_to_gpu_slot(&rt, &stream, Some(0xAA01), 1)
            .unwrap());
        assert!(spill_bank.gpu_slot_matches_hash(1, 0xAA01));
        assert!(spill_bank.has_committed(1, 2048));
        let mut got_ssm = vec![0u8; ssm_b];
        let mut got_conv = vec![0u8; conv_b];
        unsafe {
            let s_src = (spill_bank.gdn_ssm[0].as_ptr() as *const u8).add(ssm_b) as *const c_void;
            let c_src = (spill_bank.gdn_conv[0].as_ptr() as *const u8).add(conv_b) as *const c_void;
            rt.memcpy_d2h_async(&mut got_ssm, s_src, &stream).unwrap();
            rt.memcpy_d2h_async(&mut got_conv, c_src, &stream).unwrap();
        }
        assert_eq!(got_ssm, pat_ssm);
        assert_eq!(got_conv, pat_conv);

        // LRU cap = 2 evicts oldest when 3rd hash spills.
        spill_bank.mark_committed_with_hash(0, 4096, Some(0xAA02));
        spill_bank
            .spill_slot_to_host(&rt, &stream, Some(0xAA02), 0)
            .unwrap();
        spill_bank.mark_committed_with_hash(0, 6144, Some(0xAA03));
        spill_bank
            .spill_slot_to_host(&rt, &stream, Some(0xAA03), 0)
            .unwrap();
        assert_eq!(spill_bank.host_spill.len(), 2);
        assert!(!spill_bank.host_spill.contains_key(&0xAA01));
        assert!(spill_bank.host_spill.contains_key(&0xAA02));
        assert!(spill_bank.host_spill.contains_key(&0xAA03));
    }

    #[test]
    fn qwen38_spec_verify_and_graph_bucket_keys_exact() {
        let (emitted, acc, bonus, commit_idx) =
            q38_verify_draft_rows(&[10, 20, 99, 40], &[10, 20, 30]);
        assert_eq!(emitted, vec![10, 20, 99]);
        assert_eq!((acc, bonus, commit_idx), (2, 99, 2));

        let k_greedy = q38_encode_graph_bucket_key(1, 1, false, false, 0);
        let k_tier1 = q38_encode_graph_bucket_key(1, 1, false, false, 1);
        let k_spec = q38_encode_graph_bucket_key(8, 1, true, false, 0);
        let k_topk = q38_encode_graph_bucket_key(1, 1, false, true, 0);
        assert_ne!(k_greedy, k_tier1);
        assert_ne!(k_greedy, k_spec);
        assert_ne!(k_greedy, k_topk);
        assert_eq!(q38_decode_graph_ctx_tier(17), (0, 256));
        assert_eq!(q38_decode_graph_ctx_tier(512), (1, 1024));
        assert_eq!(q38_decode_graph_ctx_tier(2048), (2, 4096));
    }

    #[test]
    fn qwen38_nvfp4_sk_policy_and_dspark_taps_exact() {
        assert_eq!(QWEN38_AUX_TARGET_LAYERS, [5, 19, 33, 47, 61]);
        // Every Qwen3.8-27B NVFP4 MLP (`gate_up`/`down`) and vocab-sharded `lm_head` shape across
        // TP1/2/4/8 must run deterministic `use_stream_k = 0` at `M = 1, 8, 31, 32, 64, 69`.
        let q38_nvfp4_ns = [2176usize, 4352, 5120, 8704, 17408, 31040, 62080, 124160, 248320];
        for &m in &[1usize, 8, 31, 32, 64, 69] {
            for &n in &q38_nvfp4_ns {
                assert_eq!(
                    q38_nvfp4_use_stream_k(m, n, true),
                    0,
                    "Qwen3.8 NVFP4 shape M={m}, N={n} must disable Stream-K"
                );
            }
        }
    }

    #[test]
    fn qwen38_delta_block_table_upload_span_and_grammar_mask() {
        // 1. Delta block_table upload span math: 0 B steady-state, 4 B page growth,
        //    full re-upload on mid-table block replacement or shrink.
        let mut cached = vec![-1i32; 64];
        assert_eq!(q38_compute_block_table_upload_span(&[], &cached, 0, 64), None);
        let bt5 = [10, 11, 12, 13, 14];
        assert_eq!(q38_compute_block_table_upload_span(&bt5, &cached, 0, 64), Some((0, 5)));
        cached[..5].copy_from_slice(&bt5);
        assert_eq!(q38_compute_block_table_upload_span(&bt5, &cached, 5, 64), None);
        let bt6 = [10, 11, 12, 13, 14, 15];
        assert_eq!(q38_compute_block_table_upload_span(&bt6, &cached, 5, 64), Some((5, 6)));
        cached[5] = 15;
        // Mid-table physical block replacement triggers full re-upload `(0, 6)`.
        let bt6_swapped = [10, 11, 99, 13, 14, 15];
        assert_eq!(
            q38_compute_block_table_upload_span(&bt6_swapped, &cached, 6, 64),
            Some((0, 6))
        );
        // Rollback/shrink triggers full re-upload `(0, 2)`.
        let bt2 = [10, 11];
        assert_eq!(q38_compute_block_table_upload_span(&bt2, &cached, 6, 64), Some((0, 2)));
        let bt90: Vec<i32> = (0..90).collect();
        cached.copy_from_slice(&bt90[..64]);
        assert_eq!(q38_compute_block_table_upload_span(&bt90, &cached, 64, 64), None);

        // 2. GrammarMaskHook FP16 shard masking across TP shard offsets.
        let mut hook = GrammarMaskHook::new(64, 2);
        let mask_words: Arc<[u32]> = Arc::from([0u32, (1u32 << 2) | (1u32 << 5)]); // global 34 & 37 allowed
        hook.set_slot_mask(0, Some(mask_words));
        let mut rank1_logits = vec![0x3C00u16; 32]; // vocab_offset = 32 -> global 32..64
        let masked = q38_apply_grammar_mask_f16_shard(&hook, 0, 32, &mut rank1_logits);
        assert_eq!(masked, 30);
        assert_eq!(rank1_logits[2], 0x3C00u16); // global 34 kept
        assert_eq!(rank1_logits[5], 0x3C00u16); // global 37 kept
        assert_eq!(rank1_logits[0], 0xFC00u16); // global 32 -> -inf
        assert_eq!(q38_enforce_grammar_token(&hook, 0, 3, 64), 34);
        assert_eq!(q38_enforce_grammar_token(&hook, 0, 37, 64), 37);

    }

    #[test]
    fn qwen38_dcp1_dcp2_dcp4_logical_block_mapping_and_vis_len_parity() {
        assert_eq!(q38_logical_page_size(1), 16);
        assert_eq!(q38_logical_page_size(2), 32);
        assert_eq!(q38_logical_page_size(4), 64);

        let bt: Vec<i32> = (0..16).map(|i| 200 + i * 5).collect();
        for dcp in [1usize, 2, 4] {
            let lps = q38_logical_page_size(dcp);
            let total_tokens = 4 * lps + 19;
            let req_blocks = total_tokens.div_ceil(lps);
            let active_bt = &bt[..req_blocks];

            for pos in 0..total_tokens {
                let expected_blk_idx = pos / lps;
                let expected_phys = active_bt[expected_blk_idx] as i64;
                let expected_off = ((pos / dcp) % QWEN38_PAGE_SIZE) as i64;

                let mut owners = 0usize;
                let mut total_local_vis = 0i32;
                let mut max_local_vis = 0i32;
                for rank in 0..dcp {
                    let g_slot = if dcp == 1 {
                        expected_phys * (QWEN38_PAGE_SIZE as i64) + expected_off
                    } else {
                        -999
                    };
                    let slot = compute_q38_dcp_slot(dcp, rank, active_bt, pos as i32, g_slot);
                    if pos % dcp == rank {
                        owners += 1;
                        assert_eq!(
                            slot,
                            expected_phys * (QWEN38_PAGE_SIZE as i64) + expected_off
                        );
                    } else {
                        assert_eq!(slot, -1);
                    }
                    let lv = compute_q38_dcp_local_vis_len(pos as i32, dcp, rank);
                    total_local_vis += lv;
                    max_local_vis = max_local_vis.max(lv);
                }
                assert_eq!(owners, 1);
                assert_eq!(total_local_vis, (pos + 1) as i32);
                assert_eq!(
                    (max_local_vis as usize).div_ceil(QWEN38_PAGE_SIZE),
                    (pos + 1).div_ceil(lps)
                );
            }

            // Negative pos, OOB pos, and negative physical block ID all safely yield -1.
            assert_eq!(compute_q38_dcp_slot(dcp, 0, active_bt, -1, 42), -1);
            assert_eq!(
                compute_q38_dcp_slot(dcp, 0, active_bt, (req_blocks * lps) as i32, -1),
                -1
            );
            if dcp > 1 {
                assert_eq!(compute_q38_dcp_slot(dcp, 0, &[-1, -1], 0, 42), -1);
            }
        }
    }

    #[test]
    fn qwen38_pool3_restore_slot_isolation_and_logprobs_greedy_parity() {
        // 1. Restore gate prevents multi-chunk prefill continuation or forward-export overwrite.
        assert!(q38_should_restore_pool3_in_forward_step(Some(1), 2, 384, 0, 384, true));
        assert!(!q38_should_restore_pool3_in_forward_step(Some(2), 2, 384, 0, 384, true));
        assert!(!q38_should_restore_pool3_in_forward_step(Some(1), 2, 384, 0, 1024, true));
        assert!(!q38_should_restore_pool3_in_forward_step(Some(1), 2, 0, 0, 0, true));
        assert!(!q38_should_restore_pool3_in_forward_step(Some(1), 2, 384, 0, 384, false));

        // 2. Host slot isolation wipes seen tokens, resets block_table upload cursor, and isolates sibling slots.
        let mut slot_owner = vec![Some(10u64), Some(20u64)];
        let mut slot_uploaded_bt_len = vec![12usize, 6usize];
        let mut seq_seen_tokens = vec![HashSet::from([7u32, 8, 9]), HashSet::from([50u32])];
        q38_clear_slot_host_tracking(
            &mut slot_owner,
            &mut slot_uploaded_bt_len,
            &mut seq_seen_tokens,
            0,
            11,
        );
        assert_eq!(slot_owner[0], Some(11));
        assert_eq!(slot_uploaded_bt_len[0], 0);
        assert!(seq_seen_tokens[0].is_empty());
        assert_eq!(slot_owner[1], Some(20));
        assert_eq!(slot_uploaded_bt_len[1], 6);
        assert!(seq_seen_tokens[1].contains(&50));
        // Resetting upload cursor forces full [0..4] upload on next decode graph step.
        let cached = [10i32, 11, 12, 13];
        assert_eq!(
            q38_compute_block_table_upload_span(&[10, 11, 12, 99], &cached, slot_uploaded_bt_len[0], 64),
            Some((0, 4))
        );

        // 3. Logprobs entry handles exact finite clamp <= 0.0, +inf overflow, -inf filtering, and empty slices.
        let e_clamp = q38_build_token_logprob_entry(5, &[5, 6], &[4.0, 2.0], 3.999_999, 2);
        assert_eq!(e_clamp.logprob, 0.0f32);
        assert!(e_clamp.top_logprobs.iter().all(|&(_, lp)| lp.is_finite() && lp <= 0.0));

        let e_inf = q38_build_token_logprob_entry(
            10,
            &[10, 20, 30, 40],
            &[f32::INFINITY, f32::INFINITY, 2.0, f32::NEG_INFINITY],
            f32::INFINITY,
            4,
        );
        let exp_tie = -(2.0f32).ln();
        assert!((e_inf.logprob - exp_tie).abs() < 1e-6);
        assert_eq!(e_inf.top_logprobs.len(), 3); // -inf entry excluded
        assert_eq!(e_inf.top_logprobs[2], (30, -100.0));

        let e_empty = q38_build_token_logprob_entry(9, &[], &[], f32::NAN, 4);
        assert_eq!(e_empty.logprob, -100.0f32);
        assert!(e_empty.top_logprobs.is_empty());

        // 4. TP4 greedy parity between logprobs=false (`reduce_vocab_argmax_batch`) and logprobs=true (`merge_vocab_topk_batch`).
        let sync = TpSyncState::new(4);
        let shards: [[f32; 4]; 4] = [
            [1.0, 4.25, f32::NAN, 0.0],
            [4.25, 2.0, -3.0, 1.5],
            [0.5, 4.25, 3.0, -1.0],
            [2.0, 1.0, 0.0, -2.0],
        ];
        let mut handles = Vec::new();
        for rank in 0..4usize {
            let s = Arc::clone(&sync);
            let row = shards[rank];
            handles.push(std::thread::spawn(move || {
                let mut best_id = 0u32;
                let mut best_v = f32::NEG_INFINITY;
                for (j, &v) in row.iter().enumerate() {
                    let gid = (rank * 4 + j) as u32;
                    if !v.is_nan() && (v > best_v || (v == best_v && gid < best_id)) {
                        best_v = v;
                        best_id = gid;
                    }
                }
                let greedy_no_lp = s.reduce_vocab_argmax_batch(rank as u32, &[best_id], &[best_v]);
                let mut pairs: Vec<(u32, f32)> = row
                    .iter()
                    .enumerate()
                    .map(|(j, &v)| {
                        (
                            (rank * 4 + j) as u32,
                            if v.is_nan() { f32::NEG_INFINITY } else { v },
                        )
                    })
                    .collect();
                pairs.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                let lids: Vec<u32> = pairs.iter().map(|p| p.0).collect();
                let lvals: Vec<f32> = pairs.iter().map(|p| p.1).collect();
                let lmax = lvals[0];
                let lsum: f32 = lvals
                    .iter()
                    .filter(|v| v.is_finite())
                    .map(|&v| (v - lmax).exp())
                    .sum();
                let (m_ids, m_vals) = s.merge_vocab_topk_batch(rank as u32, &lids, &lvals, 1, 4);
                let log_z = s.reduce_vocab_lse_batch(rank as u32, &[lmax], &[lsum]);
                assert_eq!(greedy_no_lp[0], 1);
                assert_eq!(m_ids[0], greedy_no_lp[0]);
                let entry = q38_build_token_logprob_entry(m_ids[0], &m_ids, &m_vals, log_z[0], 4);
                assert_eq!(entry.token_id, greedy_no_lp[0]);
                assert!(entry.logprob.is_finite() && entry.logprob <= 0.0);
            }));
        }
        for h in handles {
            h.join().unwrap();
        }
    }

    #[test]
    fn q38_int8_chunk_rows_64_alignment_and_25m_single_pass() {
        // 25 MiB cap (`26_214_400` elems) fits `M=4096` and `M=5120` at `K=5120` in 1 single pass!
        assert_eq!(q38_int8_chunk_rows(Q38_INT8_ACT_SCRATCH_MAX_ELEMS, 5120), 5120);
        assert_eq!(q38_int8_chunk_rows(Q38_INT8_ACT_SCRATCH_MAX_ELEMS, 5120) % 64, 0);

        // Non-multiple raw row counts (`26_214_400 / 4352 = 6023`) round down cleanly to a multiple of 64 (`6016`).
        let cm_inter = q38_int8_chunk_rows(Q38_INT8_ACT_SCRATCH_MAX_ELEMS, 4352);
        assert_eq!(cm_inter, 6016);
        assert_eq!(cm_inter % 64, 0);
        assert!(cm_inter * 4352 <= Q38_INT8_ACT_SCRATCH_MAX_ELEMS);

        // Small capacities yielding `< 64` rows preserve exact raw count without rounding to 0.
        assert_eq!(q38_int8_chunk_rows(32 * 5120, 5120), 32);
        assert_eq!(q38_int8_chunk_rows(17 * 5120, 5120), 17);
    }

    #[test]
    fn q38_c203_bounded_32mib_vision_scatter_and_tail_chunk_mrope() {
        use sm75_core::SequenceStep;

        // 1. Staging chunk math stays strictly `<= 32 MiB` (incl. 256 B StaticArena alignment)
        //    for both patch_embeds (`extra=0`) and DeepStack (`extra=4`), even for 64+ high-res images.
        let h = 5120usize;
        let row_bytes = h * 2; // 10_240 B
        let vis_rows = q38_vision_stage_chunk_rows(row_bytes, 0, 256 * 1024 * 1024);
        assert_eq!(vis_rows, 3276);
        assert!(vis_rows * row_bytes <= Q38_VISION_STAGE_MAX_BYTES);
        assert!(((vis_rows * row_bytes + 255) & !255) <= Q38_VISION_STAGE_MAX_BYTES);

        let ds_rows = q38_vision_stage_chunk_rows(row_bytes, 4, 256 * 1024 * 1024);
        assert_eq!(ds_rows, 3275);
        let ds_aligned = ((ds_rows * row_bytes + 255) & !255) + ((ds_rows * 4 + 255) & !255);
        assert!(ds_aligned <= Q38_VISION_STAGE_MAX_BYTES);

        // Tight arena remaining budget (`4 MiB`) automatically shrinks staging slice to fit.
        let tight_avail = 4 * 1024 * 1024;
        let tight_ds_rows = q38_vision_stage_chunk_rows(row_bytes, 4, tight_avail);
        let tight_ds_aligned =
            ((tight_ds_rows * row_bytes + 255) & !255) + ((tight_ds_rows * 4 + 255) & !255);
        assert!(tight_ds_aligned <= tight_avail);

        // 2. Text-only tail chunk after images: empty `patch_embeds_f16` & `vision_token_positions`,
        //    full chunk-length `mrope_pos_ids[0..3]` -> skips scatter while STILL preserving 3D MRoPE.
        let tail_len = 32usize;
        let tail_mrope: [Vec<i32>; 3] = [
            (100..100 + tail_len as i32).collect(),
            (100..100 + tail_len as i32).collect(),
            (100..100 + tail_len as i32).collect(),
        ];
        let tail_plan = StepPlan {
            step_id: 2,
            sequences: vec![SequenceStep {
                seq_id: 7,
                token_ids: vec![42; tail_len],
                context_len: 132,
                is_prefill: true,
                is_final_prefill_chunk: true,
                vision_token_positions: Vec::new(),
                ..Default::default()
            }],
            total_tokens: tail_len as u32,
            is_pure_decode: false,
            spec_k: 0,
            vision: Some(VisionBatch {
                num_images: 0,
                tokens_per_image: Vec::new(),
                grid_thw: Vec::new(),
                patch_embeds_f16: Vec::new(),
                deepstack_embeds: Vec::new(),
                mrope_pos_ids: tail_mrope.clone(),
                mrope_position_delta: 0,
                mm_block_hashes: Vec::new(),
            }),
        };
        let tail_ops = q38_collect_vision_scatter_ops(&tail_plan, &[0, tail_len as i32], tail_len);
        assert!(tail_ops.is_empty());
        let h_pos_tail: Vec<i32> = (100..100 + tail_len as i32).collect();
        let flat_tail = q38_build_step_mrope_3d_positions(&tail_plan, &h_pos_tail, &[0])
            .unwrap()
            .expect("text-only tail chunk must retain 3D MRoPE");
        assert_eq!(flat_tail, flatten_mrope_3d_positions(&tail_mrope).unwrap());

        // 3. Mixed batch (1 decode seq + 1 multimodal prefill tail chunk) merges 1D decode pos
        //    as `(pos, pos, pos)` alongside the prefill chunk's 3D MRoPE coordinates.
        let mixed_plan = StepPlan {
            step_id: 3,
            sequences: vec![
                SequenceStep {
                    seq_id: 1,
                    token_ids: vec![9],
                    context_len: 51,
                    is_prefill: false,
                    is_final_prefill_chunk: true,
                    vision_token_positions: Vec::new(),
                    ..Default::default()
                },
                tail_plan.sequences[0].clone(),
            ],
            total_tokens: (1 + tail_len) as u32,
            is_pure_decode: false,
            spec_k: 0,
            vision: tail_plan.vision.clone(),
        };
        let mut h_pos_mixed = vec![50i32];
        h_pos_mixed.extend_from_slice(&h_pos_tail);
        let flat_mixed = q38_build_step_mrope_3d_positions(&mixed_plan, &h_pos_mixed, &[0, 1])
            .unwrap()
            .expect("mixed decode + multimodal prefill chunk must apply 3D MRoPE");
        assert_eq!(flat_mixed.len(), 3 * (1 + tail_len));
        // Decode token 0 has identical (t, h, w) = (50, 50, 50).
        assert_eq!(flat_mixed[0], 50);
        assert_eq!(flat_mixed[1 + tail_len], 50);
        assert_eq!(flat_mixed[2 * (1 + tail_len)], 50);

        // 4. End-to-end MockCpu StaticArena bounded scatter: 4000 visual tokens (`40 MiB` > `32 MiB`)
        //    scattered across non-contiguous chunk-relative positions inside a tight `80 MiB` arena
        //    succeeds with `<= 32 MiB` staging peak and bit-exact destination rows!
        let rt = CudaRuntime::new_mock(1, DEFAULT_MOCK_T10_MEM_BYTES);
        let stream = rt.create_stream().unwrap();
        let total_toks = 4096usize;
        let mut arena = StaticArena::new(&rt, 80 * 1024 * 1024).unwrap();
        let d_residual = arena.alloc(total_toks * row_bytes).unwrap(); // 40 MiB
        unsafe {
            rt.memset_zero_async(d_residual.as_mut_ptr(), total_toks * row_bytes, &stream)
                .unwrap();
        }
        let n_vis = 4000usize; // 40 MiB > 32 MiB -> forces 2 bounded H2D slices!
        let mut vis_positions = Vec::with_capacity(n_vis);
        for i in 0..n_vis {
            // Insert a 16-token text gap halfway through to test multi-run D2D coalescing.
            let pos = if i < 2000 { 4 + i } else { 20 + i };
            vis_positions.push(pos as u32);
        }
        let mut patch_embeds_f16 = vec![0u16; n_vis * h];
        for r in 0..n_vis {
            let tag = ((r + 1) & 0xFFFF) as u16;
            patch_embeds_f16[r * h] = tag;
            patch_embeds_f16[r * h + h - 1] = tag ^ 0x5A5A;
        }
        let scatter_plan = StepPlan {
            step_id: 4,
            sequences: vec![SequenceStep {
                seq_id: 9,
                token_ids: vec![1; total_toks],
                context_len: total_toks as u32,
                is_prefill: true,
                is_final_prefill_chunk: false,
                vision_token_positions: vis_positions.clone(),
                ..Default::default()
            }],
            total_tokens: total_toks as u32,
            is_pure_decode: false,
            spec_k: 0,
            vision: None,
        };
        let ops = q38_collect_vision_scatter_ops(&scatter_plan, &[0, total_toks as i32], total_toks);
        assert_eq!(ops.len(), n_vis);
        let used_before = arena.used_bytes();
        unsafe {
            q38_scatter_vision_embeds_bounded(
                &rt,
                &stream,
                &mut arena,
                d_residual.as_mut_ptr(),
                &patch_embeds_f16,
                &ops,
                h,
            )
            .unwrap();
        }
        assert_eq!(arena.used_bytes(), used_before);
        assert!(arena.peak_used_bytes() - used_before <= Q38_VISION_STAGE_MAX_BYTES);

        let mut host_res = vec![0u16; total_toks * h];
        unsafe {
            rt.memcpy_d2h_async(
                bytemuck::cast_slice_mut(&mut host_res),
                d_residual.as_ptr(),
                &stream,
            )
            .unwrap();
        }
        // Verify text tokens stayed 0 and boundary/straddling visual tokens are bit-exact.
        assert_eq!(host_res[0], 0);
        assert_eq!(host_res[2008 * h], 0);
        for check_r in [0usize, 1999, 2000, 3275, 3276, 3999] {
            let dst = vis_positions[check_r] as usize;
            let tag = ((check_r + 1) & 0xFFFF) as u16;
            assert_eq!(host_res[dst * h], tag);
            assert_eq!(host_res[dst * h + h - 1], tag ^ 0x5A5A);
        }
        // Verify MAX_VISION_IMAGES clamp supports 64 & 128 without any legacy 8-image cap.
        assert_eq!(64u32.clamp(1, MAX_VISION_IMAGES), 64);
        assert_eq!(128u32.clamp(1, MAX_VISION_IMAGES), 128);
    }

    #[test]
    fn q38_c301_decode_mrope_delta_and_mixed_batch_continuity() {
        // Verify Qwen3.8 mixed batch preserves `(pos + delta).max(0)` on concurrent multimodal
        // decode tokens while keeping linear KV positions untouched and prefill 3D MRoPE intact.
        let tail_len = 8usize;
        let tail_mrope: [Vec<i32>; 3] = [
            (20..20 + tail_len as i32).collect(),
            (20..20 + tail_len as i32).collect(),
            (20..20 + tail_len as i32).collect(),
        ];
        let decode_linear_pos = 120i32;
        let decode_delta = -45i32;
        let decode_rope_pos = crate::rope_pos_with_delta(decode_linear_pos, decode_delta);
        assert_eq!(decode_rope_pos, 75);
        assert_eq!(crate::rope_pos_with_delta(10, -45), 0);
        assert_eq!(crate::rope_pos_with_delta(120, 0), 120);

        let mixed_plan = StepPlan {
            step_id: 9,
            sequences: vec![
                sm75_core::step::SequenceStep {
                    seq_id: 1,
                    token_ids: vec![77],
                    context_len: (decode_linear_pos + 1) as u32,
                    is_prefill: false,
                    is_final_prefill_chunk: true,
                    mrope_position_delta: decode_delta,
                    ..Default::default()
                },
                sm75_core::step::SequenceStep {
                    seq_id: 2,
                    token_ids: vec![88; tail_len],
                    context_len: 40,
                    is_prefill: true,
                    is_final_prefill_chunk: true,
                    ..Default::default()
                },
            ],
            total_tokens: (1 + tail_len) as u32,
            is_pure_decode: false,
            spec_k: 0,
            vision: Some(VisionBatch {
                num_images: 0,
                tokens_per_image: Vec::new(),
                grid_thw: Vec::new(),
                patch_embeds_f16: Vec::new(),
                deepstack_embeds: Vec::new(),
                mrope_pos_ids: tail_mrope,
                mrope_position_delta: -12,
                mm_block_hashes: Vec::new(),
            }),
        };
        let mut h_rope_mixed = vec![decode_rope_pos];
        h_rope_mixed.extend(32..32 + tail_len as i32);
        let flat = q38_build_step_mrope_3d_positions(&mixed_plan, &h_rope_mixed, &[0, 1])
            .unwrap()
            .expect("mixed decode-with-delta + multimodal prefill must build 3D MRoPE");
        let n = 1 + tail_len;
        assert_eq!(flat.len(), 3 * n);
        // Decode token 0 uses `(75, 75, 75)` = `(pos + delta)` across all 3 axes.
        assert_eq!(flat[0], 75);
        assert_eq!(flat[n], 75);
        assert_eq!(flat[2 * n], 75);
        // Prefill chunk tokens 1..=8 keep their exact 3D MRoPE coordinates (`20..28`).
        assert_eq!(flat[1], 20);
        assert_eq!(flat[n + 1], 20);
        assert_eq!(flat[2 * n + 1], 20);
    }
