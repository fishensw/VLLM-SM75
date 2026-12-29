//! Unit tests for `MuseGlimmerGpuRunner` and `MuseGlimmerModel`.
    use super::*;
    use crate::context::KvPoolAddrs;
    use sm75_core::{QuantScheme, SamplingParams};
    use sm75_cuda::DEFAULT_MOCK_T10_MEM_BYTES;

    fn assert_send_sync_model<T: ModelForward + Send + Sync>() {}

    #[test]
    fn muse_glimmer_runners_satisfy_model_forward_send_sync() {
        assert_send_sync_model::<MuseGlimmerGpuRunner>();
        assert_send_sync_model::<MuseGlimmerModel>();
    }

    #[test]
    fn muse_tp1_2_4_8_sharding_kv_replica_group_and_lm_head_64_align_exact() {
        // TP1
        let s1 = compute_muse_tp_shard_layout(0, 1, MUSE_VOCAB_SIZE).unwrap();
        assert_eq!(s1.q_local, 32);
        assert_eq!(s1.kv_local, 2);
        assert_eq!(s1.kv_replica_group, 1);
        assert_eq!(s1.kv_head_idx, 0);
        assert_eq!(s1.qkv_gate_dim_local, 8704);
        assert_eq!(s1.gate_offset, 4608);
        assert_eq!(s1.inter_local, 19968);
        assert_eq!(s1.gate_up_dim_local, 39936);
        assert_eq!((s1.vocab_offset, s1.vocab_local, s1.vocab_end), (0, 202_048, 202_048));

        // TP2
        let tp2_vocabs: Vec<usize> = (0..2)
            .map(|r| {
                let s = compute_muse_tp_shard_layout(r, 2, MUSE_VOCAB_SIZE).unwrap();
                assert_eq!((s.q_local, s.kv_local, s.kv_replica_group, s.kv_head_idx), (16, 1, 1, r));
                assert_eq!((s.qkv_gate_dim_local, s.gate_offset, s.inter_local, s.gate_up_dim_local), (4352, 2304, 9984, 19968));
                assert_eq!(s.vocab_local % 64, 0);
                s.vocab_local
            })
            .collect();
        assert_eq!(tp2_vocabs, vec![101_056, 100_992]);
        assert_eq!(tp2_vocabs.iter().sum::<usize>(), MUSE_VOCAB_SIZE);

        // TP4: Rank 0/1 -> KV0, Rank 2/3 -> KV1 (`kv_replica_group = 2`)
        let tp4_vocabs: Vec<usize> = (0..4)
            .map(|r| {
                let s = compute_muse_tp_shard_layout(r, 4, MUSE_VOCAB_SIZE).unwrap();
                let topo = ParallelTopology { tp: 4, ep: 1, dcp: 1, dp: 1 };
                assert_eq!(s.kv_replica_group, topo.kv_head_replica_group(2) as usize);
                assert_eq!(s.kv_local, topo.local_kv_heads(2) as usize);
                assert_eq!(s.kv_head_idx, r / 2);
                assert_eq!((s.q_local, s.kv_local, s.qkv_gate_dim_local, s.gate_offset), (8, 1, 2304, 1280));
                assert_eq!((s.inter_local, s.gate_up_dim_local), (4992, 9984));
                assert_eq!(s.vocab_local % 64, 0);
                s.vocab_local
            })
            .collect();
        assert_eq!(tp4_vocabs, vec![50_560, 50_496, 50_496, 50_496]);
        assert_eq!(tp4_vocabs.iter().sum::<usize>(), MUSE_VOCAB_SIZE);

        // TP8: Rank 0..3 -> KV0, Rank 4..7 -> KV1 (`kv_replica_group = 4`), `down_proj K=2496` exact `bk=64`!
        let tp8_vocabs: Vec<usize> = (0..8)
            .map(|r| {
                let s = compute_muse_tp_shard_layout(r, 8, MUSE_VOCAB_SIZE).unwrap();
                let topo = ParallelTopology { tp: 8, ep: 1, dcp: 1, dp: 1 };
                assert_eq!(s.kv_replica_group, topo.kv_head_replica_group(2) as usize);
                assert_eq!(s.kv_local, topo.local_kv_heads(2) as usize);
                assert_eq!(s.kv_head_idx, r / 4);
                assert_eq!((s.q_local, s.kv_local, s.qkv_gate_dim_local, s.gate_offset), (4, 1, 1280, 768));
                assert_eq!((s.inter_local, s.gate_up_dim_local), (2496, 4992));
                assert_eq!(s.inter_local % 64, 0);
                assert_eq!(s.inter_local % 128, 64); // Humming forced bk=64, zero K padding!
                assert_eq!(s.vocab_local % 64, 0);
                s.vocab_local
            })
            .collect();
        assert_eq!(
            tp8_vocabs,
            vec![25_280, 25_280, 25_280, 25_280, 25_280, 25_216, 25_216, 25_216]
        );
        assert_eq!(tp8_vocabs.iter().sum::<usize>(), MUSE_VOCAB_SIZE);

        // Invalid TP rejected.
        assert!(compute_muse_tp_shard_layout(0, 3, MUSE_VOCAB_SIZE).is_err());
        assert!(compute_muse_tp_shard_layout(4, 4, MUSE_VOCAB_SIZE).is_err());
    }

    #[test]
    fn muse_pack_meta_serde_roundtrip() {
        let meta = MuseRuntimeMeta::default();
        let shard = compute_muse_tp_shard_layout(1, 4, MUSE_VOCAB_SIZE).unwrap();
        let pack_meta = MuseGlimmerPackMeta::from_runtime(&meta, &shard, true, 0.015_625);
        let json = serde_json::to_vec(&pack_meta).unwrap();
        let decoded: MuseGlimmerPackMeta = serde_json::from_slice(&json).unwrap();
        assert_eq!(decoded, pack_meta);
        assert_eq!(decoded.num_layers, 52);
        assert_eq!(decoded.swa_layer_count, 39);
        assert_eq!(decoded.global_layer_count, 13);
        assert_eq!(decoded.qkv_gate_dim_local, 2304);
        assert_eq!(decoded.vocab_local, 50_496);
        assert!(decoded.embed_is_nvfp4);
        assert!((decoded.post_norm_eps - 1e-8).abs() < 1e-12);
    }

    #[test]
    fn muse_seven_hidden_mathematical_invariants_verified() {
        let meta = MuseRuntimeMeta::default();
        let geom = ModelGeometry::muse_glimmer_1_5_30b();

        // Invariant 1: Unit embed_norm (gamma=1.0, eps=1e-5)
        assert!(meta.has_embed_norm);
        assert!(geom.has_embed_norm);
        assert!((meta.rms_norm_eps - 1e-5).abs() < 1e-12);

        // Invariant 2: DFlash-2 residual tap layers [1, 13, 25, 37, 49]
        assert_eq!(MUSE_DFLASH2_TARGET_LAYERS, [1, 13, 25, 37, 49]);

        // Invariant 3: Gemma +1.0 intra-layer norm offset & post_norm_eps = 1e-8 vs pre_norm = 1e-5
        assert!(meta.use_gemma_layer_norm_offset);
        assert!(geom.use_gemma_layer_norm_offset);
        assert!((meta.post_norm_eps - 1e-8).abs() < 1e-12);
        assert!((geom.post_norm_eps - 1e-8).abs() < 1e-12);
        let raw_w = [-0.5f32, 0.0, 0.25];
        let gemma_f16: Vec<f32> = f32_add_unit_offset_to_f16(&raw_w)
            .into_iter()
            .map(f16_bits_to_f32)
            .collect();
        let plain_f16: Vec<f32> = f32_plain_to_f16(&raw_w)
            .into_iter()
            .map(f16_bits_to_f32)
            .collect();
        assert_eq!(gemma_f16, vec![0.5, 1.0, 1.25]);
        assert_eq!(plain_f16, vec![-0.5, 0.0, 0.25]); // Final norm MUST stay plain!

        // Invariant 4: 4-way [Q, K, V, Gate] multi-tensor NVFP4 scale fusion (zero overflow)
        let s_q = [muse_f32_to_fp8_e4m3fn(4.0)];
        let s_k = [muse_f32_to_fp8_e4m3fn(8.0)];
        let s_v = [muse_f32_to_fp8_e4m3fn(2.0)];
        let s_g = [muse_f32_to_fp8_e4m3fn(16.0)];
        let (fused, s2_f) =
            fuse_nvfp4_multi_scales(&[(&s_q, 0.25), (&s_k, 0.5), (&s_v, 1.0), (&s_g, 0.125)]);
        assert!((s2_f - 1.0).abs() < 1e-7);
        assert!((fp8_e4m3fn_to_f32(fused[0]) * s2_f - 1.0).abs() < 1e-4);
        assert!((fp8_e4m3fn_to_f32(fused[1]) * s2_f - 4.0).abs() < 1e-4);
        assert!((fp8_e4m3fn_to_f32(fused[2]) * s2_f - 2.0).abs() < 1e-4);
        assert!((fp8_e4m3fn_to_f32(fused[3]) * s2_f - 2.0).abs() < 1e-4);

        // Invariant 5: 39 SWA (RoPE 500K, window_left=2047) + 13 Global (strict NoPE, window_left=-1)
        assert_eq!(meta.num_layers, 52);
        assert_eq!(meta.swa_layer_count(), 39);
        assert_eq!(meta.global_layer_count(), 13);
        assert!((meta.qk_scale_factor - 3.87).abs() < 1e-6);
        assert!((meta.rope_theta - 500_000.0).abs() < 1e-3);
        for l in 0..52 {
            if l % 4 == 3 {
                assert!(meta.is_global_layer(l));
                assert!(!meta.layer_apply_rope(l), "Global layer {l} must be strict NoPE");
                assert_eq!(meta.layer_window_left(l), -1);
            } else {
                assert!(meta.is_swa_layer(l));
                assert!(meta.layer_apply_rope(l), "SWA layer {l} must apply RoPE");
                assert_eq!(meta.layer_window_left(l), 2047);
            }
        }

        // Invariant 6: Attention gate enabled & NVFP4 global KV row bytes = 72
        assert!(meta.has_attn_gate);
        assert_eq!(muse_global_kv_row_bytes(KvCacheDType::Fp16, 128), 256);
        assert_eq!(muse_global_kv_row_bytes(KvCacheDType::Fp8, 128), 128);
        assert_eq!(muse_global_kv_row_bytes(KvCacheDType::Nvfp4, 128), 72);

        // Invariant 7: Final logit multiplier + tanh soft-cap (monotonic + bounded by +/-20.0)
        assert!((meta.output_multiplier - 0.196_116_135_138_184_04).abs() < 1e-7);
        assert!((meta.final_logit_softcapping - 20.0).abs() < 1e-6);
        let y0 = muse_softcap_f32(0.0, meta.output_multiplier, meta.final_logit_softcapping);
        let y_small = muse_softcap_f32(10.0, meta.output_multiplier, meta.final_logit_softcapping);
        let y_big = muse_softcap_f32(1000.0, meta.output_multiplier, meta.final_logit_softcapping);
        let y_neg = muse_softcap_f32(-1000.0, meta.output_multiplier, meta.final_logit_softcapping);
        assert!(y0.abs() < 1e-7);
        assert!(y_small > y0 && y_big > y_small);
        assert!((y_big - 20.0).abs() < 1e-3);
        assert!((y_neg + 20.0).abs() < 1e-3);
    }

    #[test]
    fn muse_mock_model_runs_52_layers_with_swa_ring_and_dflash2_taps() {
        let rt = CudaRuntime::new_mock(4, DEFAULT_MOCK_T10_MEM_BYTES);
        let mut cfg = Sm75Config {
            arch: ModelArch::MuseGlimmer15_30B,
            quant: QuantScheme::Nvfp4Mixed,
            kv_dtype: KvCacheDType::Nvfp4,
            topology: ParallelTopology {
                tp: 4,
                ep: 1,
                dcp: 1,
                dp: 1,
            },
            ..Default::default()
        };
        cfg.normalize_and_validate().unwrap();
        let mut comms = rt.init_nccl_comms(&[0, 1, 2, 3]).unwrap();
        let pools = KvPoolAddrs {
            main_attention: 0x1000,
            swa_ring: 0x2000,
            ..Default::default()
        };
        assert_eq!(pools.ptr_for(KvPoolKind::SwaRing) as usize, 0x2000);

        let ctx = ModelExecutionContext::new(cfg, 0, 0, Arc::clone(&rt), None)
            .unwrap()
            .with_kv_pools(pools)
            .with_swa_ring_slots(vec![0, 1])
            .with_nccl_comm(comms.remove(0));
        let mut model = MuseGlimmerModel::new(ctx).unwrap();

        let decode_plan = StepPlan {
            step_id: 7,
            sequences: vec![SequenceStep {
                seq_id: 42,
                token_ids: vec![1234],
                context_len: 128,
                is_prefill: false,
                block_table: vec![0, 1, 2, 3, 4, 5, 6, 7],
                slot_mapping: vec![127],
                swa_ring_slot: 0,
                sampling: SamplingParams {
                    temperature: 0.0,
                    max_tokens: 16,
                    ..Default::default()
                },
                ..Default::default()
            }],
            total_tokens: 1,
            is_pure_decode: true,
            spec_k: 0,
            vision: None,
        };
        let out = model.forward_step(&decode_plan).unwrap();
        assert_eq!(out.next_token_ids.len(), 1);
        assert_eq!(out.aux_hidden_layer_ids, MUSE_DFLASH2_TARGET_LAYERS);

        let tr = model.last_trace();
        assert_eq!(tr.layer_records.len(), 52);
        assert_eq!(tr.attn_layers_executed, 52);
        assert_eq!(tr.aux_tapped_layers, MUSE_DFLASH2_TARGET_LAYERS);
        assert_eq!(tr.p2p_allreduce_calls, 52);
        assert_eq!(tr.nccl_allreduce_calls, 0);
        let global_cnt = tr
            .layer_records
            .iter()
            .filter(|r| r.ran_flash_attn_causal)
            .count();
        assert_eq!(global_cnt, 13);

        // P1-6: Out-of-bounds `swa_ring_slot` MUST return Err instead of silent modulo wrap.
        let mut oob_plan = decode_plan.clone();
        oob_plan.sequences[0].swa_ring_slot = MAX_MUSE_SWA_RING_SLOTS as i32;
        assert!(model.forward_step(&oob_plan).is_err());
    }

    #[test]
    fn muse_prefill_arena_dynamic_sizing_and_slab_reuse_prevent_oom() {
        let mib = 1024 * 1024usize;
        let min_kv_floor = 512 * mib;
        for tp in [1usize, 2, 4, 8] {
            let shard = compute_muse_tp_shard_layout(0, tp, MUSE_VOCAB_SIZE).unwrap();
            let auto_bytes = resolve_muse_prefill_arena_bytes(
                MUSE_DEFAULT_PREFILL_CHUNK_TOKENS,
                &shard,
                8 * 1024 * mib,
                min_kv_floor,
                Some("auto"),
            );
            assert!(
                auto_bytes >= MUSE_ARENA_AUTO_MIN_BYTES && auto_bytes <= MUSE_ARENA_AUTO_MAX_BYTES,
                "TP={tp} auto arena {auto_bytes} must lie in [256 MiB, 384 MiB]"
            );
            // Must cover full 2048-token non-overlapping slab workspace with headroom.
            let peak_2048 = compute_muse_layer_workspace_bytes(2048, &shard, MUSE_HIDDEN_SIZE);
            assert!(
                auto_bytes > peak_2048,
                "TP={tp} auto arena ({auto_bytes}) must exceed T=2048 peak slab workspace ({peak_2048})"
            );
            let max_chunk =
                compute_muse_max_prefill_chunk_tokens(auto_bytes, &shard, MUSE_HIDDEN_SIZE);
            assert_eq!(
                max_chunk, 2048,
                "TP={tp} auto arena ({auto_bytes}) must cover a full 2048-token prefill chunk"
            );
            // Explicit `SM75_PREFILL_WS_MB` override respected and clamped to KV floor.
            let explicit = resolve_muse_prefill_arena_bytes(
                2048,
                &shard,
                8 * 1024 * mib,
                min_kv_floor,
                Some("320"),
            );
            assert_eq!(explicit, 320 * mib);
            let tight = resolve_muse_prefill_arena_bytes(
                2048,
                &shard,
                700 * mib,
                min_kv_floor,
                Some("512"),
            );
            assert_eq!(tight, 188 * mib);
        }
    }

    #[test]
    fn muse_swa_ring_cap_2064_wrap_safety_and_prefill_subchunking() {
        let meta = MuseRuntimeMeta::default();
        assert_eq!(MUSE_SWA_RING_CAP, 2064);
        assert_eq!(MAX_MUSE_SWA_RING_SLOTS, 64);
        assert_eq!(meta.swa_ring_cap, 2064);
        assert_eq!(meta.layer_window_left(0), 2047);

        // Pool 1A per-slot bytes must match `sm75-kvcache/src/capacity.rs` bit-exact (`41_213_952 B`).
        let tp4 = compute_muse_tp_shard_layout(0, 4, MUSE_VOCAB_SIZE).unwrap();
        let slot_bytes =
            MUSE_NUM_SWA_LAYERS * 2 * meta.swa_ring_cap * tp4.kv_local * MUSE_HEAD_DIM * 2;
        assert_eq!(slot_bytes, 41_213_952);

        // P0-3: Max 16-token DFlash-2 verify at `context_len >= 2048` MUST be 100% wrap-safe!
        assert!(meta.is_swa_ring_write_wrap_safe(0, 2048));
        assert!(meta.is_swa_ring_write_wrap_safe(2048, 1));
        assert!(meta.is_swa_ring_write_wrap_safe(2048, 16));
        assert!(meta.is_swa_ring_write_wrap_safe(65_536, 16));
        // Continuation chunk of 2048 tokens at pos=2048 requires expanded temporary SWA ring.
        assert!(!meta.is_swa_ring_write_wrap_safe(2048, 2048));

        // P0-2: 5000-token prefill splits into <= 2048 sub-chunks with exact progressive context_len!
        let big_plan = StepPlan {
            step_id: 99,
            sequences: vec![SequenceStep {
                seq_id: 1,
                token_ids: (0..5000u32).collect(),
                context_len: 5000,
                is_prefill: true,
                is_final_prefill_chunk: true,
                swa_ring_slot: 0,
                ..Default::default()
            }],
            total_tokens: 5000,
            is_pure_decode: false,
            spec_k: 0,
            vision: None,
        };
        let chunks = build_muse_prefill_subchunks(&big_plan, 2048, 2048);
        assert_eq!(chunks.len(), 3);
        assert_eq!(chunks[0].0.sequences[0].token_ids.len(), 2048);
        assert_eq!(chunks[0].0.sequences[0].context_len, 2048);
        assert!(!chunks[0].0.sequences[0].is_final_prefill_chunk);
        assert_eq!(chunks[1].0.sequences[0].token_ids.len(), 2048);
        assert_eq!(chunks[1].0.sequences[0].context_len, 4096);
        assert!(!chunks[1].0.sequences[0].is_final_prefill_chunk);
        assert_eq!(chunks[2].0.sequences[0].token_ids.len(), 904);
        assert_eq!(chunks[2].0.sequences[0].context_len, 5000);
        assert!(chunks[2].0.sequences[0].is_final_prefill_chunk);
    }

    #[test]
    fn muse_p2p_dma_mode_alignment_and_copy_engine_route() {
        assert_eq!(
            crate::context::env_enable_p2p_dma(),
            P2pDmaMode::from_env().is_enabled_or_auto()
        );
        // Contract C-001b: Xeon PHB/NODE cross-RC (no PCIe Switch) selects HostPinnedPipe even
        // when `all_pairs_connected == true`; genuine PCIe Switch full-mesh selects Tp4DirectRsPush4.
        let non_switch = select_prefill_fp16_ar_route_v2(
            P2pDmaMode::Auto,
            4,
            6656 * 32,
            false,
            true,
            true,
            2,
            true,
            true,
            true,
            false,
        );
        assert_eq!(non_switch, PrefillCollectiveRoute::HostPinnedPipe);

        let switch_mesh = select_prefill_fp16_ar_route_v2(
            P2pDmaMode::Auto,
            4,
            6656 * 32,
            true,
            true,
            true,
            2,
            true,
            true,
            true,
            false,
        );
        assert_eq!(switch_mesh, PrefillCollectiveRoute::Tp4DirectRsPush4);

        // When Push4, HierPix, and HostPinnedPipe are unavailable but Copy-Engine DMA is ready,
        // router selects CopyEngineDma; Disabled always stays lossless NcclFp16.
        let copy_dma = select_prefill_fp16_ar_route_v2(
            P2pDmaMode::Auto,
            4,
            6656 * 32,
            false,
            false,
            false,
            2,
            false,
            false,
            false,
            true,
        );
        assert_eq!(copy_dma, PrefillCollectiveRoute::CopyEngineDma);

        let disabled = select_prefill_fp16_ar_route_v2(
            P2pDmaMode::Disabled,
            4,
            6656 * 32,
            true,
            true,
            true,
            2,
            true,
            true,
            true,
            true,
        );
        assert_eq!(disabled, PrefillCollectiveRoute::NcclFp16);
    }

    #[test]
    fn muse_humming_nvfp4_stream_k_decode_and_bm64_prefill_policy() {
        // `m <= 16`: default (`force_sk = false`) is 100% bit-deterministic `(sk = 0, bm = 16)`
        // for ALL shapes (including `qkv_gate` `N = 2304` on 56-SM T10) so Humming spinlock
        // atomic reduction order never causes 1-ULP greedy tie-break drift!
        for m in [1usize, 2, 4, 8, 16] {
            for n in [1280usize, 2048, 2304, 2560, 3072, 3584, 4352, 6656, 9984, 50560] {
                assert_eq!(muse_humming_nvfp4_launch_policy(m, n, 56, true, false), (0, 16));
                assert_eq!(muse_humming_nvfp4_launch_policy(m, n, 56, false, false), (0, 16));
                assert_eq!(muse_humming_nvfp4_launch_policy(m, n, 40, true, false), (0, 16));
            }
            // Explicit opt-in `force_sk = true` (`SM75_MUSE_HUMMING_SK=1`) enables Stream-K
            // when locks exist, and falls back to `(0, 16)` when locks are absent.
            assert_eq!(muse_humming_nvfp4_launch_policy(m, 2304, 56, true, true), (1, 0));
            assert_eq!(muse_humming_nvfp4_launch_policy(m, 6656, 56, true, true), (1, 0));
            assert_eq!(muse_humming_nvfp4_launch_policy(m, 6656, 56, false, true), (0, 16));
        }
        // `m > 16` (`C=3..4` DFlash-2 verify `m = 17..=32`, plus Prefill `m >= 33`) ALWAYS selects
        // deterministic `(sk = 0, bm = 64)` so 30B dense weights are read ONCE instead of twice!
        for m in [17usize, 24, 32, 33, 64, 128, 512, 2048] {
            assert_eq!(muse_humming_nvfp4_launch_policy(m, 2304, 56, true, false), (0, 64));
            assert_eq!(muse_humming_nvfp4_launch_policy(m, 6656, 56, true, false), (0, 64));
            assert_eq!(muse_humming_nvfp4_launch_policy(m, 6656, 56, true, true), (0, 64));
        }
    }

    #[test]
    fn muse_gate3_p2p_bit2_flags_verify_split_kv_and_pingpong_split_invariants() {
        // 1. Bit-2 `uint4` Posted Push + Single-Barrier Double-Buffer flag calculation (`3` vs `1`).
        let tp4_needed_bytes = 2 * 4 * MUSE_P2P_FUSED_MAX_ROWS * MUSE_HIDDEN_SIZE * 2; // 1.625 MiB
        assert_eq!(
            muse_p2p_postnorm_flags(true, 4, 1, MUSE_HIDDEN_SIZE, tp4_needed_bytes),
            3
        );
        assert_eq!(
            muse_p2p_postnorm_flags(true, 4, 16, MUSE_HIDDEN_SIZE, tp4_needed_bytes),
            3
        );
        // Insufficient staging or `rows > 16` or `tp == 1` falls back cleanly to `1` (no bit 1).
        assert_eq!(
            muse_p2p_postnorm_flags(true, 4, 1, MUSE_HIDDEN_SIZE, tp4_needed_bytes - 2),
            1
        );
        assert_eq!(
            muse_p2p_postnorm_flags(true, 4, 17, MUSE_HIDDEN_SIZE, tp4_needed_bytes * 4),
            1
        );
        assert_eq!(
            muse_p2p_postnorm_flags(true, 1, 1, MUSE_HIDDEN_SIZE, tp4_needed_bytes * 4),
            1
        );
        // Without Gemma +1.0 offset: bit 1 yields `2` when ready, `0` otherwise.
        assert_eq!(
            muse_p2p_postnorm_flags(false, 4, 1, MUSE_HIDDEN_SIZE, tp4_needed_bytes),
            2
        );
        assert_eq!(
            muse_p2p_postnorm_flags(false, 4, 17, MUSE_HIDDEN_SIZE, tp4_needed_bytes),
            0
        );

        // 2. 56-SM Batch-Scaled Wave-Snapped Split-KV `fa2_d128_decode_fp16` splits (`<= 128`)
        //    and fixed 1792 token-split scratch bound across ALL `t in 1..=64` and SM counts!
        assert_eq!(MUSE_FA2_DECODE_SCRATCH_TOKEN_SPLITS, 1792);
        assert_eq!(MUSE_DECODE_GRAPH_BUCKETS, [1, 2, 3, 4, 8, 16]);
        // 56-SM T10: exact 1-wave (`56 / t`) for short/SWA and 2-wave (`112 / t`) for long-ctx Global!
        assert_eq!(muse_fa2_verify_decode_splits(1, 56, false), 56);
        assert_eq!(muse_fa2_verify_decode_splits(1, 56, true), 112);
        assert_eq!(muse_fa2_verify_decode_splits(2, 56, false), 28);
        assert_eq!(muse_fa2_verify_decode_splits(2, 56, true), 56);
        assert_eq!(muse_fa2_verify_decode_splits(4, 56, false), 14);
        assert_eq!(muse_fa2_verify_decode_splits(4, 56, true), 28);
        assert_eq!(muse_fa2_verify_decode_splits(8, 56, false), 7);
        assert_eq!(muse_fa2_verify_decode_splits(8, 56, true), 14);
        assert_eq!(muse_fa2_verify_decode_splits(16, 56, false), 4);
        assert_eq!(muse_fa2_verify_decode_splits(16, 56, true), 7);
        assert_eq!(muse_fa2_verify_decode_splits(32, 56, false), 2);
        assert_eq!(muse_fa2_verify_decode_splits(32, 56, true), 4);
        assert_eq!(muse_fa2_verify_decode_splits(64, 56, false), 2);
        assert_eq!(muse_fa2_verify_decode_splits(64, 56, true), 2);
        // 40-SM T4 & 68-SM 2080 Ti wave-snapping.
        assert_eq!(muse_fa2_verify_decode_splits(1, 40, false), 40);
        assert_eq!(muse_fa2_verify_decode_splits(1, 40, true), 80);
        assert_eq!(muse_fa2_verify_decode_splits(4, 40, false), 10);
        assert_eq!(muse_fa2_verify_decode_splits(1, 68, false), 68);
        assert_eq!(muse_fa2_verify_decode_splits(1, 68, true), 128);
        assert_eq!(muse_fa2_verify_decode_splits(4, 68, false), 17);

        for num_sms in [40u32, 56, 68] {
            for q_local in [4usize, 8, 16, 32] {
                let graph_scratch_cap = sm75_fa2_d128_decode_scratch_bytes_56sm(
                    MUSE_MAX_DECODE_GRAPH_TOKENS,
                    q_local,
                    28,
                );
                for long_ctx in [false, true] {
                    for t in 1..=MUSE_MAX_DECODE_GRAPH_TOKENS {
                        let s = muse_fa2_verify_decode_splits(t, num_sms, long_ctx) as usize;
                        assert!(
                            t * s >= num_sms as usize,
                            "t={t} s={s} must launch >= {num_sms} CTAs to saturate all {num_sms} SMs"
                        );
                        assert!(
                            t * s <= MUSE_FA2_DECODE_SCRATCH_TOKEN_SPLITS,
                            "t={t} s={s} exceeds 1792 token-split scratch budget"
                        );
                        assert!(
                            sm75_fa2_d128_decode_scratch_bytes_56sm(t, q_local, s)
                                <= graph_scratch_cap,
                            "t={t} q={q_local} s={s} exceeds fixed graph scratch allocation"
                        );
                    }
                }
            }
        }
        // Bit-packing contract: `eff_splits | (verify_m << 8)` up to `SM75_FA2_D128_MAX_SPLITS_56SM=128`.
        assert_eq!(muse_pack_fa2_decode_splits(56, 0), 56);
        assert_eq!(muse_pack_fa2_decode_splits(112, 1), 112);
        assert_eq!(muse_pack_fa2_decode_splits(112, 2), 112 | (2 << 8));
        assert_eq!(muse_pack_fa2_decode_splits(112, 16), 112 | (16 << 8));
        assert_eq!(muse_pack_fa2_decode_splits(128, 16), 128 | (16 << 8));
        assert_eq!(muse_pack_fa2_decode_splits(200, 16), 128 | (16 << 8));
        assert_eq!(muse_pack_fa2_decode_splits(28, 17), 28);
        assert_eq!(muse_uniform_verify_m_from_lens(&[]), 0);
        assert_eq!(muse_uniform_verify_m_from_lens(&[1, 1, 1, 1]), 0);
        assert_eq!(muse_uniform_verify_m_from_lens(&[16]), 16);
        assert_eq!(muse_uniform_verify_m_from_lens(&[16, 16, 16, 16]), 16);
        assert_eq!(muse_uniform_verify_m_from_lens(&[8, 8, 4, 8]), 0);
        assert_eq!(muse_uniform_verify_m_from_lens(&[17, 17]), 0);
        assert_eq!(muse_verify_token_seq_len(0), 1);
        assert_eq!(muse_verify_token_seq_len(8191), 8192);
        assert_eq!(muse_verify_token_seq_len(131_071), 131_072);

        // 3. 2-Microbatch Ping-Pong Prefill split invariants (`C=1` token split + `C>=2` seq split).
        let hp_cap = 4096 * MUSE_HIDDEN_SIZE;
        assert_eq!(
            compute_muse_prefill_pingpong_split(511, MUSE_HIDDEN_SIZE, hp_cap),
            None
        );
        assert_eq!(
            compute_muse_prefill_pingpong_split(512, MUSE_HIDDEN_SIZE, hp_cap),
            Some((256, 256))
        );
        assert_eq!(
            compute_muse_prefill_pingpong_split(1024, MUSE_HIDDEN_SIZE, hp_cap),
            Some((512, 512))
        );
        assert_eq!(
            compute_muse_prefill_pingpong_split(2048, MUSE_HIDDEN_SIZE, hp_cap),
            Some((1024, 1024))
        );
        let (ta, tb) =
            compute_muse_prefill_pingpong_split(1500, MUSE_HIDDEN_SIZE, hp_cap).unwrap();
        assert_eq!(ta + tb, 1500);
        assert_eq!(ta % 64, 0);
        assert!(ta >= 128 && tb >= 128);
        // Exceeding `HostPinnedAllReduceState` capacity cleanly disables ping-pong.
        assert_eq!(
            compute_muse_prefill_pingpong_split(2048, MUSE_HIDDEN_SIZE, 1023 * MUSE_HIDDEN_SIZE),
            None
        );
        // `C >= 2` clean sequence-boundary ping-pong split (e.g., `C=4` equal prompts -> 2 + 2).
        assert_eq!(
            compute_muse_multiseq_pingpong_split(&[512, 512, 512, 512], MUSE_HIDDEN_SIZE, hp_cap),
            Some((2, 1024, 1024, 512, 512))
        );
        assert_eq!(
            compute_muse_multiseq_pingpong_split(&[256, 256], MUSE_HIDDEN_SIZE, hp_cap),
            Some((1, 256, 256, 256, 256))
        );
        assert_eq!(
            compute_muse_multiseq_pingpong_split(&[128, 384, 512], MUSE_HIDDEN_SIZE, hp_cap),
            Some((2, 512, 512, 384, 512))
        );
        assert_eq!(
            compute_muse_multiseq_pingpong_split(&[64, 64, 64, 64], MUSE_HIDDEN_SIZE, hp_cap),
            None
        );
        assert_eq!(
            compute_muse_multiseq_pingpong_split(&[512], MUSE_HIDDEN_SIZE, hp_cap),
            None
        );
        assert_eq!(
            compute_muse_multiseq_pingpong_split(
                &[1024, 1024, 1024, 1024],
                MUSE_HIDDEN_SIZE,
                2047 * MUSE_HIDDEN_SIZE
            ),
            None
        );
    }

    #[test]
    fn muse_dflash2_rollback_plan_adaptive_buckets_and_graph_key_disambiguation() {
        use crate::spec_dflash2::MuseAdaptiveDraftController;

        // 1. SWA-2048 ring with physical capacity 2064 is 100% wrap-safe for max 16-token verify
        //    rollback even past `context_len >= 2048`.
        let rb = MuseRollbackPlan::compute(
            MuseSeqRollbackSpec {
                seq_slot: 3,
                pre_verify_len: 4096,
                verify_width: 16,
                accepted_drafts: 5,
                remaining_output_budget: None,
                verify_row_offset: 0,
            },
            MUSE_PAGE_SIZE as u32,
            MUSE_SWA_WINDOW as u32,
            MUSE_SWA_RING_CAP,
        )
        .unwrap();
        assert_eq!(rb.keep, 6);
        assert_eq!(rb.discard, 10);
        assert_eq!(rb.committed_len, 4102);
        assert!(rb.swa_ring.wrap_safe);
        assert_eq!(rb.swa_ring.new_ring_cursor, 4102 % MUSE_SWA_RING_CAP);

        // 2. Adaptive controller selects legal CUDA Graph widths fitting `B * (k + 1) <= 64`:
        //    B=1..4 -> k=15 (v=16), B=8 -> k=7 (v=8), B=16 -> k=3 (v=4).
        let mut ctrl = MuseAdaptiveDraftController::new(true, 15, 16);
        let d1 = ctrl.select_decision(&[1], true, 15, |vw| vw <= 64);
        assert_eq!(d1.draft_width, 15);
        let d8 = ctrl.select_decision(&[1, 2, 3, 4, 5, 6, 7, 8], true, 15, |vw| 8 * vw <= 64);
        assert_eq!(d8.draft_width, 7);
        let d16 = ctrl.select_decision(
            &(1..=16u64).collect::<Vec<_>>(),
            true,
            15,
            |vw| 16 * vw <= 64,
        );
        assert_eq!(d16.draft_width, 3);

        // 3. CUDA Graph bucket key MUST disambiguate `max_q_len`, `extract_k`, AND `is_long_ctx`!
        let k_a = muse_encode_graph_bucket_key(6, 2, 3, 1, true, false, false);
        let k_b = muse_encode_graph_bucket_key(6, 2, 5, 1, true, false, false);
        let k_c = muse_encode_graph_bucket_key(6, 2, 3, 32, true, true, false);
        let k_d = muse_encode_graph_bucket_key(6, 2, 3, 64, true, true, false);
        let k_e = muse_encode_graph_bucket_key(6, 2, 3, 1, true, false, true);
        assert_ne!(k_a, k_b);
        assert_ne!(k_c, k_d);
        assert_ne!(k_a, k_c);
        assert_ne!(k_a, k_e);
    }

    #[test]
    fn muse_v5_ssd_leader_only_tp4_manifest_and_dual_pool_swa_ring_roundtrip() {
        use sm75_core::config::SsdPrefixCacheConfig;

        // 1. TP4 Muse replica groups: ranks {0, 1} -> group 0 leader 0; ranks {2, 3} -> group 1 leader 2.
        let g0_r0 = muse_v5_replica_group(0, 4, MUSE_NUM_KV_HEADS as u32);
        let g0_r1 = muse_v5_replica_group(1, 4, MUSE_NUM_KV_HEADS as u32);
        let g1_r2 = muse_v5_replica_group(2, 4, MUSE_NUM_KV_HEADS as u32);
        let g1_r3 = muse_v5_replica_group(3, 4, MUSE_NUM_KV_HEADS as u32);
        assert!(g0_r0.is_leader && g0_r0.dedup_active && g0_r0.group_id == 0);
        assert!(!g0_r1.is_leader && g0_r1.leader_rank == 0 && g0_r1.group_id == 0);
        assert!(g1_r2.is_leader && g1_r2.dedup_active && g1_r2.group_id == 1);
        assert!(!g1_r3.is_leader && g1_r3.leader_rank == 2 && g1_r3.group_id == 1);

        // Sibling ranks compute IDENTICAL group identity & key; distinct groups NEVER collide.
        let id_g0_r0 = muse_v5_group_identity("prompt_abc", g0_r0);
        let id_g0_r1 = muse_v5_group_identity("prompt_abc", g0_r1);
        let id_g1_r2 = muse_v5_group_identity("prompt_abc", g1_r2);
        assert_eq!(id_g0_r0, id_g0_r1);
        assert_ne!(id_g0_r0, id_g1_r2);
        assert_eq!(id_g0_r0.len(), 64);

        // 2. Pool 1A 39-layer SwaRing(2064) FP16 snapshot geometry on TP4 (`kv_local = 1`).
        let swa_meta = MuseV5SwaRingSnapshotMeta::new(
            MUSE_NUM_SWA_LAYERS,
            MUSE_SWA_RING_CAP as usize,
            1,
            MUSE_HEAD_DIM,
        );
        assert_eq!(swa_meta.row_bytes(), 256);
        assert_eq!(swa_meta.active_rows_for_context(512), 512);
        assert_eq!(swa_meta.active_rows_for_context(8192), 2064);
        assert_eq!(swa_meta.full_ring_snapshot_bytes(), 39 * 2 * 2064 * 256);

        // 2b. Contiguous block-run coalescing + 64-block super-blob partitioning.
        assert!(muse_v5_contiguous_block_runs(&[]).is_empty());
        let contig_64: Vec<i32> = (10..74).collect();
        assert_eq!(muse_v5_contiguous_block_runs(&contig_64), vec![(0, 10, 64)]);
        assert_eq!(
            muse_v5_contiguous_block_runs(&[5, 6, 7, 20, 21, 9, 10]),
            vec![(0, 5, 3), (3, 20, 2), (5, 9, 2)]
        );

        // 3. Real V5DiskPrefixStore + V5WriteCoordinator dual-pool super-blob (`67 = 64 + 3` blocks
        //    in `[layer][K_nblks][V_nblks]` order -> 2 blobs instead of 67!) + SWA ring roundtrip.
        let dir = std::env::temp_dir().join(format!(
            "sm75_muse_v5_ssd_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        let ssd_cfg = SsdPrefixCacheConfig {
            ssd_cache_dir: Some(dir.to_string_lossy().to_string()),
            ssd_cache_max_gb: 1,
            ssd_cache_direct_io: false,
            ..Default::default()
        };
        let store = V5DiskPrefixStore::open_shared(&dir, &ssd_cfg).unwrap();
        let coord = Arc::new(
            V5WriteCoordinator::new(Some(Arc::clone(&store)), &ssd_cfg, 64 << 20).unwrap(),
        );

        // Synthetic 67-block layer-major super-blobs (`2` global layers x K/V x `64 B/block`):
        // blob 0 holds `MUSE_V5_BLOCKS_PER_BLOB` (64) blocks, blob 1 holds the trailing `3` blocks!
        let syn_layers = 2usize;
        let syn_one_block = 64usize;
        let syn_block_bytes = syn_layers * 2 * syn_one_block;
        let pack_super_blob = |n_blks: usize, seed: u8| -> Vec<u8> {
            let mut out = vec![0u8; n_blks * syn_block_bytes];
            let half = n_blks * syn_one_block;
            let mut cur = 0usize;
            for l in 0..syn_layers {
                for kv in 0..2usize {
                    for b in 0..n_blks {
                        let off = cur + b * syn_one_block;
                        let val = seed
                            .wrapping_add((l as u8).wrapping_mul(31))
                            .wrapping_add((kv as u8).wrapping_mul(7))
                            .wrapping_add(b as u8);
                        out[off..off + syn_one_block].fill(val);
                    }
                    cur += half;
                }
            }
            out
        };
        let sb0 = pack_super_blob(MUSE_V5_BLOCKS_PER_BLOB, 0x11);
        let sb1 = pack_super_blob(3, 0x80);
        let swa_snap = vec![0x55u8; 8192];
        let r0 = BlobRef::from_payload(&sb0);
        let r1 = BlobRef::from_payload(&sb1);
        let r_swa = BlobRef::from_payload(&swa_snap);
        assert_eq!(sb0.len() / syn_block_bytes, 64);
        assert_eq!(sb1.len() / syn_block_bytes, 3);

        // Non-leader rank 1 manifest MUST mark `should_skip_non_leader() == true`.
        let m_non_leader = build_muse_v5_checkpoint_manifest(
            "prompt_abc",
            g0_r1,
            67 * MUSE_PAGE_SIZE as u32,
            KvCacheDType::Fp8,
            true,
            vec![r0.clone(), r1.clone()],
            Some(r_swa.clone()),
        );
        assert!(m_non_leader.should_skip_non_leader());
        let skip_out = store.commit_sync(0, m_non_leader, &[]).unwrap();
        assert!(skip_out.skipped_non_leader);
        assert_eq!(store.live_checkpoints(), 0);

        // Leader rank 0 commits Pool 1B super-blobs (append log) + Pool 1A SwaRing snapshot.
        let ctx_len_67 = 67 * MUSE_PAGE_SIZE as u32;
        let m_leader = build_muse_v5_checkpoint_manifest(
            "prompt_abc",
            g0_r0,
            ctx_len_67,
            KvCacheDType::Fp8,
            true,
            vec![r0.clone(), r1.clone()],
            Some(r_swa.clone()),
        );
        assert!(!m_leader.should_skip_non_leader());
        let ckpt_key = m_leader.key.clone();
        let ckpt_id = m_leader.identity.clone();
        let wid = store.begin_writer();
        let staged = vec![
            (r0.sha256.clone(), sb0.clone()),
            (r1.sha256.clone(), sb1.clone()),
            (r_swa.sha256.clone(), swa_snap.clone()),
        ];
        let commit_out = store.commit_sync(wid, m_leader, &staged).unwrap();
        assert!(!commit_out.skipped_non_leader);
        assert!(commit_out.used_slot.is_some());
        assert_eq!(store.live_checkpoints(), 1);
        store.release_writer(wid);

        // Restore via `read_muse_v5_payload_direct` works for BOTH leader (r0) and follower (r1)
        // using the shared replica-group `(ckpt_key, id_g0_r1)` and restores exact super-blob bytes!
        let restored = MuseGlimmerGpuRunner::read_muse_v5_payload_direct(
            &store,
            &coord,
            &ckpt_key,
            &id_g0_r1,
        )
        .unwrap()
        .expect("leader-written super-blob checkpoint must be restorable by sibling replica rank");
        assert_eq!(restored.pool1b_blobs.len(), 2);
        assert_eq!(restored.pool1b_blobs[0], sb0);
        assert_eq!(restored.pool1b_blobs[1], sb1);
        let restored_total_blocks: usize = restored
            .pool1b_blobs
            .iter()
            .map(|b| b.len() / syn_block_bytes)
            .sum();
        assert_eq!(restored_total_blocks, 67);
        assert_eq!(restored.pool1a_swa_blob.as_deref(), Some(swa_snap.as_slice()));
        assert_eq!(restored.swa_ring_pos, ctx_len_67 as u64);
        // `muse_glimmer.rs` MUST NOT increment `hit_tokens_total` (`island.rs` records it once
        // after all-rank consensus to guarantee zero double-counting!).
        assert_eq!(coord.metrics().snapshot().hit_tokens_total, 0);
        assert!(coord.metrics().snapshot().restore_bytes_total > 0);

        // Non-blocking capacity-unavailable check on a tiny budget ledger returns immediately.
        let tiny_coord = V5WriteCoordinator::new(None, &ssd_cfg, 1024).unwrap();
        let (admit, _) = tiny_coord.try_admit(
            TicketId {
                request_id: 9,
                sequence: 1,
            },
            &ckpt_id,
            4096,
            "oversized",
        );
        assert_eq!(admit, AdmitOutcome::CapacityUnavailable);

        // 4. Verify `resolve_muse_v5_identity_and_key` Group 0 (`island.rs` direct key parity)
        //    vs Group > 0 isolated key, rank-disjoint `TicketId::request_id` across leaders
        //    (rank 0 vs rank 2!), and `coord.hash_pack_ordered` serialized hashing.
        let raw_id = sha256_hex(b"island_identity_0");
        let raw_ck = sha256_hex(b"island_ckpt_42");
        let req_r0 = muse_v5_export_request_id(0, &raw_id, &raw_ck, 32_768);
        let req_r2 = muse_v5_export_request_id(2, &raw_id, &raw_ck, 32_768);
        assert_ne!(req_r0, req_r2);
        assert!(req_r0 >= 1 && req_r2 >= 1);
        assert_eq!(req_r0, muse_v5_export_request_id(0, &raw_id, &raw_ck, 32_768));
        assert_ne!(req_r0, muse_v5_export_request_id(0, &raw_id, &raw_ck, 65_536));
        assert_eq!(
            resolve_muse_v5_identity_and_key(&raw_id, Some(&raw_ck), g0_r0, 4096, KvCacheDType::Fp8, false),
            (raw_id.clone(), raw_ck.clone())
        );
        assert_eq!(
            resolve_muse_v5_identity_and_key(&raw_id, Some(&raw_ck), g0_r1, 4096, KvCacheDType::Fp8, true),
            (raw_id.clone(), raw_ck.clone())
        );
        let (g1_id_r2, g1_ck_r2) = resolve_muse_v5_identity_and_key(
            &raw_id,
            Some(&raw_ck),
            g1_r2,
            4096,
            KvCacheDType::Fp8,
            false,
        );
        let (g1_id_r3, g1_ck_r3) = resolve_muse_v5_identity_and_key(
            &raw_id,
            Some(&raw_ck),
            g1_r3,
            4096,
            KvCacheDType::Fp8,
            true,
        );
        assert_eq!((g1_id_r2.as_str(), g1_ck_r2.as_str()), (g1_id_r3.as_str(), g1_ck_r3.as_str()));
        assert_ne!(g1_id_r2, raw_id);
        assert_ne!(g1_ck_r2, raw_ck);
        assert_eq!(g1_ck_r2.len(), 64);

        let hashed = coord
            .hash_pack_ordered(
                TicketId {
                    request_id: 77,
                    sequence: 1,
                },
                vec![sb0.clone(), sb1.clone(), swa_snap.clone()],
            )
            .unwrap();
        assert_eq!(hashed.len(), 3);
        assert_eq!(hashed[0].digest(), r0.sha256);
        assert_eq!(hashed[1].digest(), r1.sha256);
        assert_eq!(hashed[2].digest(), r_swa.sha256);

        drop(coord);
        drop(store);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn muse_bounded_penalty_tracker_is_deterministic_past_1024_unique_tokens() {
        let mut tracker = MuseBoundedPenaltyTracker::new(MUSE_MAX_PENALTY_TOKENS);
        for tok in 0u32..1500u32 {
            tracker.insert(tok);
        }
        assert_eq!(tracker.len(), MUSE_MAX_PENALTY_TOKENS);
        assert!(!tracker.contains(&0));
        assert!(!tracker.contains(&475));
        assert!(tracker.contains(&476));
        // Re-inserting older token 42 promotes it to most-recent and evicts oldest (476).
        tracker.insert(42);
        assert_eq!(tracker.len(), MUSE_MAX_PENALTY_TOKENS);
        assert!(tracker.contains(&42));
        assert!(!tracker.contains(&476));
        let rec_a = tracker.recent_tokens_u32();
        let rec_b = tracker.recent_tokens_u32();
        assert_eq!(rec_a, rec_b);
        assert_eq!(rec_a.len(), MUSE_MAX_PENALTY_TOKENS);
        assert_eq!(rec_a[0], 42);
        assert_eq!(rec_a[1], 1499);
        tracker.clear();
        assert!(tracker.is_empty());
    }

    #[test]
    fn muse_c203_bounded_32mib_vision_scatter_max_images_and_chunked_prefill() {
        // 1. Bounded `<= 32 MiB` staging chunk math for `MUSE_HIDDEN_SIZE = 6656` (`13_312 B/row`):
        //    even 128_000 visual tokens (`1.63 GiB`) stream in 51 bounded `<= 32 MiB` slices!
        let h = MUSE_HIDDEN_SIZE;
        let row_bytes = h * 2;
        assert_eq!(row_bytes, 13_312);
        let chunk_rows = muse_vision_stage_chunk_rows(row_bytes, 256 * 1024 * 1024);
        assert_eq!(chunk_rows, 2520);
        let stage_bytes = chunk_rows * row_bytes;
        assert!(stage_bytes <= MUSE_VISION_STAGE_MAX_BYTES);
        assert!(((stage_bytes + 255) & !255) <= MUSE_VISION_STAGE_MAX_BYTES);
        let slices_for_128k = 128_000usize.div_ceil(chunk_rows);
        assert_eq!(slices_for_128k, 51);

        // Tight arena remaining budget (`4 MiB`) automatically shrinks staging slice to fit.
        let tight_avail = 4 * 1024 * 1024;
        let tight_rows = muse_vision_stage_chunk_rows(row_bytes, tight_avail);
        assert!(((tight_rows * row_bytes + 255) & !255) <= tight_avail);

        // 2. `max_images_per_prompt` clamp supports 1..=MAX_VISION_IMAGES (128), zero legacy 8 cap!
        let vit_64 = MuseVisionTransformer::new(
            MuseVisionConfig::muse_glimmer_1_5_default(),
            MuseVisionMode::Ephemeral,
        )
        .unwrap()
        .with_max_images(64u32.clamp(1, MAX_VISION_IMAGES))
        .unwrap();
        assert_eq!(vit_64.max_images_per_prompt(), 64);
        let vit_128 = MuseVisionTransformer::new(
            MuseVisionConfig::muse_glimmer_1_5_default(),
            MuseVisionMode::Ephemeral,
        )
        .unwrap()
        .with_max_images(256u32.clamp(1, MAX_VISION_IMAGES))
        .unwrap();
        assert_eq!(vit_128.max_images_per_prompt(), MAX_VISION_IMAGES);
        assert_eq!(0u32.clamp(1, MAX_VISION_IMAGES), 1);

        // 3. Multi-chunk prefill via `build_muse_prefill_subchunks`: image straddling chunk 0->1
        //    boundary keeps exact chunk-relative positions, and text-only tail chunk 2 skips scatter!
        let total_toks = 5000usize;
        let vis_pos: Vec<u32> = (10..110).chain(2040..2060).collect(); // 120 visual tokens
        let mut vis_embeds = vec![0u16; vis_pos.len() * h];
        for r in 0..vis_pos.len() {
            vis_embeds[r * h] = (r + 1) as u16;
        }
        let multi_chunk_plan = StepPlan {
            step_id: 101,
            sequences: vec![SequenceStep {
                seq_id: 3,
                token_ids: (0..total_toks as u32).collect(),
                context_len: total_toks as u32,
                is_prefill: true,
                is_final_prefill_chunk: true,
                swa_ring_slot: 0,
                vision_token_positions: vis_pos.clone(),
                ..Default::default()
            }],
            total_tokens: total_toks as u32,
            is_pure_decode: false,
            spec_k: 0,
            vision: Some(VisionBatch {
                num_images: 2,
                tokens_per_image: vec![100, 20],
                grid_thw: vec![[1, 10, 10], [1, 4, 5]],
                patch_embeds_f16: vis_embeds,
                deepstack_embeds: Vec::new(),
                mrope_pos_ids: [Vec::new(), Vec::new(), Vec::new()],
                mrope_position_delta: 0,
                mm_block_hashes: Vec::new(),
            }),
        };
        let chunks = build_muse_prefill_subchunks(&multi_chunk_plan, 2048, 2048);
        assert_eq!(chunks.len(), 3);
        // Chunk 0 (`0..2048`): 100 tokens `[10..110)` + 8 straddling tokens `[2040..2048)`.
        assert_eq!(chunks[0].0.sequences[0].vision_token_positions.len(), 108);
        assert_eq!(chunks[0].0.sequences[0].vision_token_positions[0], 10);
        assert_eq!(chunks[0].0.sequences[0].vision_token_positions[107], 2047);
        assert_eq!(
            chunks[0].0.vision.as_ref().unwrap().patch_embeds_f16.len(),
            108 * h
        );
        // Chunk 1 (`2048..4096`): remaining 12 straddling tokens -> chunk-relative `[0..12)`.
        assert_eq!(chunks[1].0.sequences[0].vision_token_positions.len(), 12);
        assert_eq!(chunks[1].0.sequences[0].vision_token_positions[0], 0);
        assert_eq!(chunks[1].0.sequences[0].vision_token_positions[11], 11);
        assert_eq!(
            chunks[1].0.vision.as_ref().unwrap().patch_embeds_f16[0],
            109u16
        );
        // Chunk 2 (`4096..5000`): text-only tail -> empty positions, `vision: None`, skips scatter!
        assert!(chunks[2].0.sequences[0].vision_token_positions.is_empty());
        assert!(chunks[2].0.vision.is_none());
        assert!(muse_collect_vision_scatter_ops(&chunks[2].0, &[0], 904, 0).is_empty());

        // 4. End-to-end MockCpu StaticArena bounded scatter: 3000 visual tokens (`38.09 MiB` > `32 MiB`)
        //    scattered inside a `96 MiB` StaticArena with zero `alloc_device`, peak staging `<= 32 MiB`,
        //    and bit-exact scattered rows!
        let rt = CudaRuntime::new_mock(1, DEFAULT_MOCK_T10_MEM_BYTES);
        let stream = rt.create_stream().unwrap();
        let scatter_toks = 3100usize;
        let mut arena = StaticArena::new(&rt, 96 * 1024 * 1024).unwrap();
        let d_residual = arena.alloc(scatter_toks * row_bytes).unwrap(); // 39.35 MiB
        unsafe {
            rt.memset_zero_async(d_residual.as_mut_ptr(), scatter_toks * row_bytes, &stream)
                .unwrap();
        }
        let n_vis = 3000usize; // 38.09 MiB > 32 MiB -> 2 bounded H2D slices (2520 + 480)!
        let mut positions = Vec::with_capacity(n_vis);
        for i in 0..n_vis {
            let p = if i < 1500 { 8 + i } else { 32 + i };
            positions.push(p as u32);
        }
        let mut patch_embeds_f16 = vec![0u16; n_vis * h];
        for r in 0..n_vis {
            let tag = ((r + 17) & 0xFFFF) as u16;
            patch_embeds_f16[r * h] = tag;
            patch_embeds_f16[r * h + h - 1] = tag ^ 0xA5A5;
        }
        let scatter_plan = StepPlan {
            step_id: 102,
            sequences: vec![SequenceStep {
                seq_id: 5,
                token_ids: vec![1; scatter_toks],
                context_len: scatter_toks as u32,
                is_prefill: true,
                is_final_prefill_chunk: false,
                swa_ring_slot: 0,
                vision_token_positions: positions.clone(),
                ..Default::default()
            }],
            total_tokens: scatter_toks as u32,
            is_pure_decode: false,
            spec_k: 0,
            vision: None,
        };
        let ops = muse_collect_vision_scatter_ops(&scatter_plan, &[0], scatter_toks, n_vis);
        assert_eq!(ops.len(), n_vis);
        let used_before = arena.used_bytes();
        unsafe {
            muse_scatter_vision_embeds_bounded(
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
        assert!(arena.peak_used_bytes() - used_before <= MUSE_VISION_STAGE_MAX_BYTES);

        let mut host_res = vec![0u16; scatter_toks * h];
        unsafe {
            rt.memcpy_d2h_async(
                bytemuck::cast_slice_mut(&mut host_res),
                d_residual.as_ptr(),
                &stream,
            )
            .unwrap();
        }
        assert_eq!(host_res[0], 0);
        assert_eq!(host_res[1515 * h], 0);
        for check_r in [0usize, 1499, 1500, 2519, 2520, 2999] {
            let dst = positions[check_r] as usize;
            let tag = ((check_r + 17) & 0xFFFF) as u16;
            assert_eq!(host_res[dst * h], tag);
            assert_eq!(host_res[dst * h + h - 1], tag ^ 0xA5A5);
        }
    }
