//! Continuous batching scheduler (`ContinuousBatchScheduler`) with chunked prefill,
//! 4-way fairness, preemption + CPU KV restore, speculative `StepPlan` builder, and
//! `DP=2` prefix-hash-aware island router (`DpIslandRouter`).

pub mod dp_router;
pub mod policy;
pub mod scheduler;

pub use dp_router::{
    parse_max_queued_token_imbalance_env, parse_max_queued_token_imbalance_env_value,
    CostModelParams, DpIslandRouter, DpRouteDecision, DpRouterSnapshot, IslandState,
    IslandTelemetrySnapshot, P2pLinkClass, PeerHint, RouteDecision, RouteReason,
    DEFAULT_MAX_QUEUED_TOKEN_IMBALANCE,
};
pub use policy::{
    AdmissionWatermark, PhaseSchedulerPolicy, PrefillCoalesceConfig, PrefillCoalesceDecision,
    PrefixTier, QueueSorter, StepPhase, WaitingCandidate, DEFAULT_AGING_STEP_INTERVAL,
    DEFAULT_PACKED_PREFILL_MAX_BATCH, DEFAULT_PACKED_PREFILL_MAX_TOKENS,
    DEFAULT_PACKED_PREFILL_MIN_DECODE, DEFAULT_PACKED_PREFILL_MIN_LEN,
    DEFAULT_PACKED_PREFILL_WAIT_MS, DEFAULT_PREFILL_SECONDS_PER_TOKEN, PREFILL_TILE_TOKENS,
    SJF_FAST_LANE_TOKENS,
};
pub use scheduler::{
    compute_mtp_offset_block_hashes, CompletedKvLoad, ContinuousBatchScheduler, ExecutionPlan,
    IncomingRequest, KvLoadTicketId, KvLoadTier, RequestKvLoadState, ScheduleOutput,
    SeqStepOutcome, MAX_BATCH_SEQS,
};

#[cfg(test)]
mod tests {
    use super::*;
    use sm75_core::{
        KvCacheDType, ModelArch, ParallelTopology, QuantScheme, SamplingParams, Sm75Config,
        SpecMode,
    };
    use sm75_kvcache::{
        compute_auto_capacity, estimate_available_kv_bytes_per_rank, CpuKvOffloadStore,
        KvCacheManager, KvPoolLayout, DEFAULT_PAGE_SIZE,
    };

    fn make_req(id: &str, tokens: Vec<u32>) -> IncomingRequest {
        IncomingRequest {
            request_id: id.to_string(),
            prompt_token_ids: tokens,
            sampling: SamplingParams {
                max_tokens: 16,
                ..Default::default()
            },
            mm_block_hashes: Vec::new(),
            vision: None,
            vision_token_positions: Vec::new(),
        }
    }

    #[test]
    fn chunked_prefill_splits_long_prompt_and_sets_spec_k_on_decode() {
        let mut cfg = Sm75Config {
            max_num_batched_tokens: 5376,
            long_prefill_token_threshold: 1280,
            spec_mode: SpecMode::DFlash2 {
                draft_model_path: "/models/dflash2".to_string(),
                num_spec_tokens: 7,
                block_size: 8,
            },
            ..Default::default()
        };
        cfg.normalize_and_validate().unwrap();
        let avail = estimate_available_kv_bytes_per_rank(&cfg, 16u64 * 1024 * 1024 * 1024);
        let plan = compute_auto_capacity(&cfg, avail, DEFAULT_PAGE_SIZE).unwrap();
        let mut kv = KvCacheManager::new(plan, None);
        let mut sched = ContinuousBatchScheduler::new(cfg);

        // 1. Pure C=1 4096-token prompt (<= max_num_batched_tokens=5376) MUST run unchunked in 1 step!
        let short_id = sched
            .add_request(make_req("req-4096", (1..=4096).collect()))
            .unwrap();
        let out_single = sched.schedule(&mut kv).unwrap();
        assert!(!out_single.plan.is_pure_decode);
        assert_eq!(out_single.plan.total_tokens, 4096);
        assert!(out_single.plan.sequences[0].is_final_prefill_chunk);
        assert_eq!(
            out_single.plan.sequences[0].ple_prev2_tokens,
            [sm75_core::DEFAULT_PLE_PAD_TOKEN_ID; 2]
        );
        sched.abort_request(&mut kv, "req-4096");
        let _ = short_id;

        // 2. Pure C=1 8192-token prompt (> max_num_batched_tokens=5376) chunks at 5376 + 2816!
        let seq_id = sched
            .add_request(make_req("req-long", (1..=8192).collect()))
            .unwrap();

        let expected_chunks = [5376u32, 2816];
        for (step_idx, &exp_len) in expected_chunks.iter().enumerate() {
            let out = sched.schedule(&mut kv).unwrap();
            assert!(!out.plan.is_pure_decode);
            assert_eq!(out.plan.spec_k, 0);
            assert_eq!(out.plan.total_tokens, exp_len);
            assert_eq!(out.plan.sequences[0].token_ids.len(), exp_len as usize);
            assert_eq!(
                out.plan.sequences[0].is_final_prefill_chunk,
                step_idx == expected_chunks.len() - 1
            );
            if step_idx == 1 {
                assert_eq!(out.plan.sequences[0].ple_prev2_tokens, [5375, 5376]);
            }

            let outcome = if step_idx == expected_chunks.len() - 1 {
                SeqStepOutcome {
                    seq_id,
                    new_token_ids: vec![9999],
                    new_token_logprobs: Vec::new(),
                    finish_reason_override: None,
                    committed_slot_idx: 0,
                    next_draft_tokens: Vec::new(),
                }
            } else {
                SeqStepOutcome {
                    seq_id,
                    new_token_ids: Vec::new(),
                    new_token_logprobs: Vec::new(),
                    finish_reason_override: None,
                    committed_slot_idx: 0,
                    next_draft_tokens: Vec::new(),
                }
            };
            let deltas = sched.commit_step_outputs(&mut kv, &[outcome]);
            if step_idx == 0 {
                assert!(deltas.is_empty());
            } else {
                assert_eq!(deltas.len(), 1);
                assert_eq!(deltas[0].token_ids, vec![9999]);
            }
        }

        // Next step is pure decode -> spec_k = 7 (1 target + 7 draft = 8 tokens)!
        let decode_out = sched.schedule(&mut kv).unwrap();
        assert!(decode_out.plan.is_pure_decode);
        assert_eq!(decode_out.plan.spec_k, 7);
        assert_eq!(decode_out.plan.sequences[0].draft_token_ids.len(), 7);
        assert_eq!(decode_out.plan.sequences[0].draft_tokens.len(), 7);
        assert_eq!(decode_out.plan.sequences[0].ple_prev2_tokens, [8191, 8192]);
        assert!(decode_out.plan.sequences[0].is_final_prefill_chunk);
        assert_eq!(decode_out.plan.total_tokens, 8);
    }

    #[test]
    fn four_way_concurrency_fairness_protects_decode_and_splits_prefill() {
        let mut cfg = Sm75Config {
            max_num_seqs: 4,
            max_num_batched_tokens: 5376,
            long_prefill_token_threshold: 1280,
            spec_mode: SpecMode::Off,
            ..Default::default()
        };
        cfg.normalize_and_validate().unwrap();
        let avail = estimate_available_kv_bytes_per_rank(&cfg, 16u64 * 1024 * 1024 * 1024);
        let plan = compute_auto_capacity(&cfg, avail, DEFAULT_PAGE_SIZE).unwrap();
        let mut kv = KvCacheManager::new(plan, None);
        let mut sched = ContinuousBatchScheduler::new(cfg);

        // Admit 4 concurrent 3000-token prefills (pure prefill -> equal water-fill across 5376 = 1344 each).
        let mut ids = Vec::new();
        for i in 0..4u32 {
            let toks: Vec<u32> = (0..3000).map(|t| i * 10_000 + t + 1).collect();
            ids.push(sched.add_request(make_req(&format!("r{i}"), toks)).unwrap());
        }

        // Step 1: all 4 requests receive exact equal fair chunk = 1344 tokens (total = 5376).
        let out1 = sched.schedule(&mut kv).unwrap();
        assert_eq!(out1.plan.sequences.len(), 4);
        assert_eq!(out1.plan.total_tokens, 5376);
        for s in &out1.plan.sequences {
            assert_eq!(s.token_ids.len(), 1344);
            assert!(!s.is_final_prefill_chunk);
        }

        // Now test decode protection on a clean KV manager (4 GDN slots available):
        // finish 1 short request into decode, then admit 3 long prefills.
        // Explicit legacy mixed-batch mode test (`pure_phase_interleave = false`).
        let mut cfg2 = Sm75Config {
            max_num_seqs: 4,
            max_num_batched_tokens: 5376,
            long_prefill_token_threshold: 1280,
            spec_mode: SpecMode::Off,
            pure_phase_interleave: false,
            ..Default::default()
        };
        cfg2.normalize_and_validate().unwrap();
        let avail2 = estimate_available_kv_bytes_per_rank(&cfg2, 16u64 * 1024 * 1024 * 1024);
        let plan2 = compute_auto_capacity(&cfg2, avail2, DEFAULT_PAGE_SIZE).unwrap();
        let mut kv2 = KvCacheManager::new(plan2, None);
        let mut sched2 = ContinuousBatchScheduler::new(cfg2);
        let dec_id = sched2
            .add_request(make_req("decode-seq", (1..=64).collect()))
            .unwrap();
        let p = sched2.schedule(&mut kv2).unwrap();
        assert_eq!(p.plan.total_tokens, 64);
        sched2.commit_step_outputs(
            &mut kv2,
            &[SeqStepOutcome {
                seq_id: dec_id,
                new_token_ids: vec![42],
                new_token_logprobs: Vec::new(),
                finish_reason_override: None,
                committed_slot_idx: 0,
                next_draft_tokens: Vec::new(),
            }],
        );

        // Add 3 huge prefills while `decode-seq` is decoding -> mixed batch enforces long_thresh=1280!
        for i in 0..3u32 {
            let toks: Vec<u32> = (0..4000).map(|t| 50_000 + i * 10_000 + t).collect();
            sched2
                .add_request(make_req(&format!("big-{i}"), toks))
                .unwrap();
        }
        let mixed = sched2.schedule(&mut kv2).unwrap();
        assert_eq!(mixed.plan.sequences.len(), 4);
        // Decode sequence MUST be scheduled (not starved!) alongside all 3 chunked prefills.
        let dec_step = mixed
            .plan
            .sequences
            .iter()
            .find(|s| s.seq_id == dec_id)
            .expect("decode sequence must never be starved by incoming prefills");
        assert!(!dec_step.is_prefill);
        assert_eq!(dec_step.token_ids.len(), 1);
        assert_eq!(mixed.plan.total_tokens, 1 + 3 * 1280);
    }

    #[test]
    fn preemption_offloads_to_cpu_kv_and_swaps_back_in() {
        let cfg = Sm75Config {
            arch: ModelArch::Qwen4Moe35BA3B,
            quant: QuantScheme::Nvfp4Mixed,
            kv_dtype: KvCacheDType::Nvfp4,
            max_num_seqs: 2,
            max_num_batched_tokens: 5376,
            long_prefill_token_threshold: 1280,
            spec_mode: SpecMode::Off,
            topology: ParallelTopology {
                tp: 4,
                ep: 4,
                dcp: 2,
                dp: 1,
            },
            ..Default::default()
        };
        let layout = KvPoolLayout::compute(&cfg, DEFAULT_PAGE_SIZE);
        let page_bytes = layout.decoupled_page_bytes;
        // Tight GPU pool with ONLY 4 KV blocks + 2 GDN seq slots.
        let tight_budget =
            (layout.gdn_slot_bytes_per_rank + layout.ple_slot_bytes_per_rank) * 2 + page_bytes * 4;
        let plan = compute_auto_capacity(&cfg, tight_budget, DEFAULT_PAGE_SIZE).unwrap();
        assert_eq!(plan.pool1_blocks, 4);

        let offload =
            CpuKvOffloadStore::new_mock_cpu((page_bytes as usize) * 16, page_bytes as usize)
                .unwrap();
        let mut kv = KvCacheManager::new(plan, Some(offload));
        let mut sched = ContinuousBatchScheduler::new(cfg);

        // Two sequences each taking 2 full logical blocks (64 tokens @ DCP=2) fill all 4 GPU KV blocks!
        let mut req1 = make_req("seq-1", (1..=64).collect());
        req1.sampling.max_tokens = 2;
        let req2 = make_req("seq-2", (100..=163).collect());
        let id1 = sched.add_request(req1).unwrap();
        let id2 = sched.add_request(req2).unwrap();

        let step1 = sched.schedule(&mut kv).unwrap();
        assert_eq!(step1.plan.sequences.len(), 2);
        assert_eq!(kv.allocator().free_kv_blocks(), 0);
        sched.commit_step_outputs(
            &mut kv,
            &[
                SeqStepOutcome {
                    seq_id: id1,
                    new_token_ids: vec![501],
                    ..Default::default()
                },
                SeqStepOutcome {
                    seq_id: id2,
                    new_token_ids: vec![601],
                    ..Default::default()
                },
            ],
        );

        // Step 2: seq-1 needs block #3 (token 65 + 1 = 66 > 64), forcing LIFO preemption of seq-2 to CPU KV!
        let step2 = sched.schedule(&mut kv).unwrap();
        assert_eq!(step2.preempted_seqs, vec![id2]);
        assert_eq!(sched.num_swapped(), 1);
        assert_eq!(kv.stats().preemptions, 1);
        assert!(kv.stats().gpu_to_cpu_bytes >= page_bytes * 2);

        // Finish seq-1 (max_tokens = 2 -> done after token #2!).
        let deltas = sched.commit_step_outputs(
            &mut kv,
            &[SeqStepOutcome {
                seq_id: id1,
                new_token_ids: vec![502],
                ..Default::default()
            }],
        );
        assert_eq!(deltas.len(), 1);
        assert!(deltas[0].finished);
        assert_eq!(sched.num_running(), 0);

        // Step 3: seq-2 automatically swaps back in from CpuKvOffloadStore -> increments cpu_to_gpu_bytes!
        let step3 = sched.schedule(&mut kv).unwrap();
        assert_eq!(step3.swapped_in_seqs, vec![id2]);
        assert_eq!(sched.num_swapped(), 0);
        assert_eq!(sched.num_running(), 1);
        assert!(step3.cpu_restored_blocks >= 2);
        assert!(kv.stats().cpu_to_gpu_bytes >= page_bytes * 2);
    }

    #[test]
    fn dp2_router_routes_shared_prefix_to_same_island_and_balances_load() {
        let mut router = DpIslandRouter::dp2_default();
        assert_eq!(router.num_islands(), 2);

        let sys_prompt: Vec<u32> = (1..=128).collect(); // 4 full 32-token logical blocks (@ DCP=2)
        let mut req_a = sys_prompt.clone();
        req_a.extend(1000..1032);
        let mut req_b = sys_prompt.clone();
        req_b.extend(2000..2032);

        let d1 = router.dispatch_request(&req_a, &[]);
        let home_island = d1.island_id;
        let other_island = 1 - home_island;

        // Second request with the SAME 4-block system prompt MUST hit prefix affinity on `home_island`!
        let d2 = router.dispatch_request(&req_b, &[]);
        assert_eq!(d2.island_id, home_island);
        assert_eq!(d2.matched_prefix_blocks, 4);
        assert!(!d2.load_balanced_override);

        // Third request with same prefix while `home_island` has 2 active vs 0 on `other_island`
        // triggers overload guard (`max_active_imbalance = 2`) and routes to `other_island`!
        let d3 = router.dispatch_request(&req_b, &[]);
        assert_eq!(d3.island_id, other_island);

        // Unrelated prompt when load is balanced (1 vs 1 after finishing one on home) spreads cleanly.
        router.on_request_finished(home_island, req_a.len() as u64);
        let unrelated: Vec<u32> = (9000..9064).collect();
        let d4 = router.route_request(&unrelated, &[]);
        assert_eq!(d4.matched_prefix_blocks, 0);
        assert!(d4.island_id < 2);
    }

    #[test]
    fn gdn_slots_allocate_ascending_and_spec_decode_rolls_back_tail_kv_blocks() {
        // Explicit legacy mixed-batch mode test (`pure_phase_interleave = false`).
        let mut cfg = Sm75Config {
            max_num_seqs: 4,
            max_num_batched_tokens: 5376,
            long_prefill_token_threshold: 1280,
            spec_mode: SpecMode::Mtp { num_spec_tokens: 4 },
            pure_phase_interleave: false,
            ..Default::default()
        };
        cfg.normalize_and_validate().unwrap();
        let avail = estimate_available_kv_bytes_per_rank(&cfg, 16u64 * 1024 * 1024 * 1024);
        let plan = compute_auto_capacity(&cfg, avail, DEFAULT_PAGE_SIZE).unwrap();
        let mut kv = KvCacheManager::new(plan, None);
        let mut sched = ContinuousBatchScheduler::new(cfg);

        // Admit 3 sequences -> slots 0, 1, 2 (g1 has 30 tokens so +2 gen = 32 fills 1 logical block @ DCP=2).
        let id0 = sched.add_request(make_req("g0", (10..24).collect())).unwrap(); // 14 tokens
        let id1 = sched.add_request(make_req("g1", (100..130).collect())).unwrap(); // 30 tokens
        let id2 = sched.add_request(make_req("g2", (200..214).collect())).unwrap();
        let s1 = sched.schedule(&mut kv).unwrap();
        let slots: Vec<i32> = s1.plan.sequences.iter().map(|s| s.gdn_state_slot).collect();
        assert_eq!(slots, vec![0, 1, 2]);

        // Abort g0 (slot 0) and g2 (slot 2) -> next admitted sequence MUST reuse lowest slot 0, NOT 3!
        assert!(sched.abort_request(&mut kv, "g0"));
        assert!(sched.abort_request(&mut kv, "g2"));
        let _ = id0;
        let _ = id2;

        // Finish prefill for g1 (30 prompt tokens) with 1st generated token 700 + 4 proposed drafts.
        sched.commit_step_outputs(
            &mut kv,
            &[SeqStepOutcome {
                seq_id: id1,
                new_token_ids: vec![700],
                new_token_logprobs: Vec::new(),
                finish_reason_override: None,
                committed_slot_idx: 0,
                next_draft_tokens: vec![701, 702, 703, 704],
            }],
        );

        // Admit a new request while g1 holds slot 1 -> MUST receive slot 0 (not 3)!
        let id3 = sched.add_request(make_req("g3", (300..310).collect())).unwrap();
        let mixed = sched.schedule(&mut kv).unwrap();
        let g3_step = mixed.plan.sequences.iter().find(|s| s.seq_id == id3).unwrap();
        assert_eq!(g3_step.gdn_state_slot, 0);
        // Commit g1's mixed decode step (total = 30 prompt + 2 gen = 32 tokens, still 1 logical block) and abort g3.
        assert!(sched.abort_request(&mut kv, "g3"));
        sched.commit_step_outputs(
            &mut kv,
            &[SeqStepOutcome {
                seq_id: id1,
                new_token_ids: vec![705],
                new_token_logprobs: Vec::new(),
                finish_reason_override: None,
                committed_slot_idx: 0,
                next_draft_tokens: vec![701, 702, 703, 704],
            }],
        );

        // g1 currently has 30 prompt (100..=129) + 2 gen (700, 705) = 32 tokens.
        // Spec verify with K=4 schedules tokens at pos 31, 32, 33, 34, 35 -> holds 2 logical KV blocks!
        let spec_step = sched.schedule(&mut kv).unwrap();
        assert!(spec_step.plan.is_pure_decode);
        let seq = &spec_step.plan.sequences[0];
        assert_eq!(seq.block_table.len(), 2);
        assert_eq!(kv.allocator().used_kv_blocks(), 2);
        assert_eq!(seq.draft_tokens, vec![701, 702, 703, 704]);
        assert_eq!(seq.ple_prev2_tokens, [129, 700]); // exact committed [tok[29], tok[30]]

        // All 4 drafts rejected -> only 1 bonus token (800) committed -> total=33, computed=32 (fits in 1 logical block!).
        // Trailing block #2 MUST be rolled back and returned to free list!
        sched.commit_step_outputs(
            &mut kv,
            &[SeqStepOutcome {
                seq_id: id1,
                new_token_ids: vec![800],
                new_token_logprobs: Vec::new(),
                finish_reason_override: None,
                committed_slot_idx: 0,
                next_draft_tokens: vec![801, 802, 803, 804],
            }],
        );
        assert_eq!(
            kv.allocator().used_kv_blocks(),
            1,
            "rejected draft tail KV block crossing page boundary must be rolled back"
        );

        // Next spec step MUST see clean committed ple_prev2_tokens = [700, 705] (no rejected 701..704!).
        let spec_step2 = sched.schedule(&mut kv).unwrap();
        let seq2 = &spec_step2.plan.sequences[0];
        assert_eq!(seq2.ple_prev2_tokens, [700, 705]);
        assert_eq!(seq2.prev_accepted_slot_idx, 0);

        // Accept 2 drafts + 1 bonus = 3 tokens emitted (`committed_slot_idx = 2`).
        sched.commit_step_outputs(
            &mut kv,
            &[SeqStepOutcome {
                seq_id: id1,
                new_token_ids: vec![801, 802, 850],
                new_token_logprobs: Vec::new(),
                finish_reason_override: None,
                committed_slot_idx: 2,
                next_draft_tokens: vec![851, 852, 853, 854],
            }],
        );
        let spec_step3 = sched.schedule(&mut kv).unwrap();
        let seq3 = &spec_step3.plan.sequences[0];
        assert_eq!(seq3.prev_accepted_slot_idx, 2);
        assert_eq!(seq3.ple_prev2_tokens, [801, 802]);
        assert_eq!(seq3.token_ids[0], 850);
    }

    #[test]
    fn shared_prefix_cross_request_hits_radix_pool3_and_respects_prefix_caching_toggle() {
        let mut cfg = Sm75Config {
            arch: ModelArch::Qwen4Moe35BA3B,
            max_num_seqs: 4,
            spec_mode: SpecMode::Off,
            ..Default::default()
        };
        cfg.normalize_and_validate().unwrap();
        let avail = estimate_available_kv_bytes_per_rank(&cfg, 16u64 * 1024 * 1024 * 1024);
        let plan = compute_auto_capacity(&cfg, avail, DEFAULT_PAGE_SIZE).unwrap();
        assert!(plan.pool3_ckpt_slots >= 4);

        let mut kv = KvCacheManager::new(plan.clone(), None);
        let mut sched = ContinuousBatchScheduler::new(cfg.clone())
            .with_require_pool3_checkpoint(true)
            .with_external_pool3_ready(true);
        assert!(sched.prefix_caching_enabled());
        assert!(sched.require_pool3_checkpoint());
        assert!(sched.external_pool3_ready());

        // Request A: 128-token shared system prompt + 16-token user turn = 144 tokens (9 full blocks).
        let shared_sys: Vec<u32> = (1..=128).collect();
        let mut prompt_a = shared_sys.clone();
        prompt_a.extend(1000..1016);
        let mut req_a = make_req("prefix-a", prompt_a);
        req_a.sampling.max_tokens = 1;
        let id_a = sched.add_request(req_a).unwrap();

        // Pre-forward scheduling MUST reserve ckpt_slot + exact BT=64-aligned ckpt_offset=128 BEFORE forward!
        let step_a = sched.schedule(&mut kv).unwrap();
        assert_eq!(step_a.prefix_hit_tokens, 0);
        assert_eq!(step_a.plan.sequences[0].token_ids.len(), 144);
        let planned_slot_a = step_a.plan.sequences[0].ckpt_slot;
        assert!(planned_slot_a >= 0, "pre-forward schedule must allocate export ckpt_slot");
        assert_eq!(
            step_a.plan.sequences[0].ckpt_offset, 128,
            "pre-forward schedule must align mid-chunk ckpt_offset to BT=64 boundary 128"
        );
        assert!(
            step_a
                .execution_plan
                .pool3_checkpoints
                .iter()
                .any(|op| matches!(
                    op,
                    sm75_kvcache::Pool3CheckpointOp::Save {
                        ckpt_slot,
                        token_offset: 128,
                        ..
                    } if *ckpt_slot == planned_slot_a
                )),
            "pre-forward ExecutionPlan must emit aligned Pool3CheckpointOp::Save before forward"
        );

        let (deltas_a, commit_plan_a) = sched.commit_step_outputs_with_plan(
            &mut kv,
            &[SeqStepOutcome {
                seq_id: id_a,
                new_token_ids: vec![42],
                ..Default::default()
            }],
        );
        assert_eq!(deltas_a.len(), 1);
        assert!(deltas_a[0].finished);
        assert_eq!(deltas_a[0].cached_tokens, 0);
        assert!(
            commit_plan_a
                .pool3_checkpoints
                .iter()
                .all(|op| !matches!(op, sm75_kvcache::Pool3CheckpointOp::Save { .. })),
            "post-forward commit must not emit out-of-phase duplicate Pool3CheckpointOp::Save"
        );
        assert_eq!(kv.pool3().block_count(), 1);

        // Request B: same 128-token shared prefix + different 16-token suffix -> MUST hit Radix + Pool3!
        let mut prompt_b = shared_sys.clone();
        prompt_b.extend(2000..2016);
        let mut req_b = make_req("prefix-b", prompt_b);
        req_b.sampling.max_tokens = 1;
        let id_b = sched.add_request(req_b).unwrap();

        let step_b = sched.schedule(&mut kv).unwrap();
        assert_eq!(step_b.prefix_hit_tokens, 128);
        assert_eq!(step_b.plan.sequences[0].token_ids.len(), 16);
        assert_eq!(step_b.plan.sequences[0].ckpt_slot, planned_slot_a);
        assert_eq!(step_b.plan.sequences[0].ckpt_offset, 128);
        assert!(
            step_b
                .execution_plan
                .pool3_checkpoints
                .iter()
                .any(|op| matches!(
                    op,
                    sm75_kvcache::Pool3CheckpointOp::Restore {
                        ckpt_slot,
                        token_offset: 128,
                        ..
                    } if *ckpt_slot == planned_slot_a
                )),
            "prefix hit must emit Pool3CheckpointOp::Restore in ExecutionPlan"
        );

        let deltas_b = sched.commit_step_outputs(
            &mut kv,
            &[SeqStepOutcome {
                seq_id: id_b,
                new_token_ids: vec![43],
                ..Default::default()
            }],
        );
        assert_eq!(deltas_b.len(), 1);
        assert_eq!(deltas_b[0].cached_tokens, 128);

        // Request C: completely different prompt (like bench_512_to_131k.py salted prompt) -> cold prefill (0 cached)!
        let mut req_c = make_req("cold-c", (5000..5144).collect());
        req_c.sampling.max_tokens = 1;
        let id_c = sched.add_request(req_c).unwrap();
        let step_c = sched.schedule(&mut kv).unwrap();
        assert_eq!(step_c.prefix_hit_tokens, 0);
        assert_eq!(step_c.plan.sequences[0].token_ids.len(), 144);
        assert!(step_c.plan.sequences[0].ckpt_slot >= 0);
        assert_eq!(step_c.plan.sequences[0].ckpt_offset, 128);
        assert!(step_c
            .execution_plan
            .pool3_checkpoints
            .iter()
            .all(|op| !matches!(op, sm75_kvcache::Pool3CheckpointOp::Restore { .. })));
        let deltas_c = sched.commit_step_outputs(
            &mut kv,
            &[SeqStepOutcome {
                seq_id: id_c,
                new_token_ids: vec![44],
                ..Default::default()
            }],
        );
        assert_eq!(deltas_c[0].cached_tokens, 0);

        // Request D with `prefix_caching_enabled == false`: skips prefix match AND export planning!
        sched.set_prefix_caching_enabled(false);
        let mut prompt_d = shared_sys;
        prompt_d.extend(3000..3016);
        let mut req_d = make_req("nocache-d", prompt_d);
        req_d.sampling.max_tokens = 1;
        let id_d = sched.add_request(req_d).unwrap();
        let step_d = sched.schedule(&mut kv).unwrap();
        assert_eq!(step_d.prefix_hit_tokens, 0);
        assert_eq!(step_d.plan.sequences[0].token_ids.len(), 144);
        assert_eq!(step_d.plan.sequences[0].ckpt_slot, -1);
        assert_eq!(step_d.plan.sequences[0].ckpt_offset, -1);
        let deltas_d = sched.commit_step_outputs(
            &mut kv,
            &[SeqStepOutcome {
                seq_id: id_d,
                new_token_ids: vec![45],
                ..Default::default()
            }],
        );
        assert_eq!(deltas_d[0].cached_tokens, 0);
    }

    #[test]
    fn require_pool3_without_external_ready_never_skips_unbacked_hybrid_prefix() {
        let mut cfg = Sm75Config {
            arch: ModelArch::Qwen4Moe35BA3B,
            max_num_seqs: 4,
            spec_mode: SpecMode::Off,
            ..Default::default()
        };
        cfg.normalize_and_validate().unwrap();
        let avail = estimate_available_kv_bytes_per_rank(&cfg, 16u64 * 1024 * 1024 * 1024);
        let plan = compute_auto_capacity(&cfg, avail, DEFAULT_PAGE_SIZE).unwrap();
        let ckpt_cap = plan.pool3_ckpt_slots as usize;

        let mut kv = KvCacheManager::new(plan, None);
        // Default `external_pool3_ready == false` + `require_pool3_checkpoint == true`!
        let mut sched = ContinuousBatchScheduler::new(cfg).with_require_pool3_checkpoint(true);
        assert!(!sched.external_pool3_ready());

        let shared_sys: Vec<u32> = (1..=128).collect();
        let mut prompt_a = shared_sys.clone();
        prompt_a.extend(1000..1016);
        let mut req_a = make_req("safe-a", prompt_a);
        req_a.sampling.max_tokens = 1;
        let id_a = sched.add_request(req_a).unwrap();

        let step_a = sched.schedule(&mut kv).unwrap();
        assert_eq!(step_a.plan.sequences[0].ckpt_slot, -1);
        assert_eq!(step_a.plan.sequences[0].ckpt_offset, -1);
        assert!(step_a.execution_plan.pool3_checkpoints.is_empty());
        let _ = sched.commit_step_outputs(
            &mut kv,
            &[SeqStepOutcome {
                seq_id: id_a,
                new_token_ids: vec![10],
                ..Default::default()
            }],
        );
        assert_eq!(kv.pool3().block_count(), 0);

        // Request B with identical 128-token prefix MUST NOT skip prefill without real Pool3 backup!
        let mut prompt_b = shared_sys.clone();
        prompt_b.extend(2000..2016);
        let mut req_b = make_req("safe-b", prompt_b);
        req_b.sampling.max_tokens = 1;
        let id_b = sched.add_request(req_b).unwrap();
        let step_b = sched.schedule(&mut kv).unwrap();
        assert_eq!(step_b.prefix_hit_tokens, 0);
        assert_eq!(step_b.plan.sequences[0].token_ids.len(), 144);
        let deltas_b = sched.commit_step_outputs(
            &mut kv,
            &[SeqStepOutcome {
                seq_id: id_b,
                new_token_ids: vec![11],
                ..Default::default()
            }],
        );
        assert_eq!(deltas_b[0].cached_tokens, 0);

        // Aborting a scheduled pre-forward export under `external_pool3_ready == true` leaks 0 ckpt slots!
        sched.set_external_pool3_ready(true);
        let mut prompt_c = shared_sys;
        prompt_c.extend(3000..3016);
        let _ = sched.add_request(make_req("abort-c", prompt_c)).unwrap();
        let step_c = sched.schedule(&mut kv).unwrap();
        assert!(step_c.plan.sequences[0].ckpt_slot >= 0);
        assert_eq!(kv.allocator().free_gdn_ckpt_slot_count(), ckpt_cap - 1);
        assert!(sched.abort_request(&mut kv, "abort-c"));
        assert_eq!(kv.allocator().free_gdn_ckpt_slot_count(), ckpt_cap);
    }

    #[test]
    fn pure_phase_interleave_preserves_spec_k_and_calibrates_256_tile_prefill() {
        let mut cfg = Sm75Config {
            max_num_seqs: 4,
            max_num_batched_tokens: 5376,
            long_prefill_token_threshold: 1280,
            prefill_stall_budget_ms: 150,
            pure_phase_interleave: true,
            spec_mode: SpecMode::DFlash2 {
                draft_model_path: "/models/dflash2".to_string(),
                num_spec_tokens: 7,
                block_size: 8,
            },
            ..Default::default()
        };
        cfg.normalize_and_validate().unwrap();
        let avail = estimate_available_kv_bytes_per_rank(&cfg, 16u64 * 1024 * 1024 * 1024);
        let plan = compute_auto_capacity(&cfg, avail, DEFAULT_PAGE_SIZE).unwrap();
        let mut kv = KvCacheManager::new(plan, None);
        let mut sched = ContinuousBatchScheduler::new(cfg);

        // First move one sequence into active decode.
        let dec_id = sched
            .add_request(make_req("dec", (1..=64).collect()))
            .unwrap();
        let p0 = sched.schedule(&mut kv).unwrap();
        assert_eq!(sched.last_step_phase(), StepPhase::PurePrefill);
        assert!(!p0.plan.is_pure_decode);
        sched.commit_step_outputs(
            &mut kv,
            &[SeqStepOutcome {
                seq_id: dec_id,
                new_token_ids: vec![500],
                next_draft_tokens: vec![501, 502, 503, 504, 505, 506, 507],
                ..Default::default()
            }],
        );

        // Admit an 8K prompt while `dec` is actively decoding.
        let _pref_id = sched
            .add_request(make_req("big-prefill", (10_000..18_192).collect()))
            .unwrap();

        // Step A (prior was PurePrefill): MUST run PureSpecDecode with full spec_k = 7!
        let s_dec = sched.schedule(&mut kv).unwrap();
        assert_eq!(sched.last_step_phase(), StepPhase::PureSpecDecode);
        assert!(s_dec.plan.is_pure_decode);
        assert_eq!(s_dec.plan.spec_k, 7);
        assert_eq!(s_dec.plan.sequences.len(), 1);
        assert_eq!(s_dec.plan.sequences[0].seq_id, dec_id);
        sched.commit_step_outputs(
            &mut kv,
            &[SeqStepOutcome {
                seq_id: dec_id,
                new_token_ids: vec![510],
                next_draft_tokens: vec![511, 512, 513, 514, 515, 516, 517],
                ..Default::default()
            }],
        );

        // Step B: MUST alternate strictly to PurePrefill with 256-aligned calibrated chunk (1280 cold-start).
        let s_pref = sched.schedule(&mut kv).unwrap();
        assert_eq!(sched.last_step_phase(), StepPhase::PurePrefill);
        assert!(!s_pref.plan.is_pure_decode);
        assert_eq!(s_pref.plan.spec_k, 0);
        assert_eq!(s_pref.plan.sequences.len(), 1);
        assert!(s_pref.plan.sequences[0].is_prefill);
        assert_eq!(s_pref.plan.total_tokens, 1280);
        assert_eq!(s_pref.plan.total_tokens as usize % PREFILL_TILE_TOKENS, 0);
        sched.commit_step_outputs(&mut kv, &[]);

        // Feed slow timing sample (1024 tok in 0.256s -> 2.5e-4 s/tok -> 150ms budget yields 512 tok).
        sched.record_prefill_step_timing(1024, 0.256);

        // Step C: alternates back to PureSpecDecode keeping spec_k = 7!
        let s_dec2 = sched.schedule(&mut kv).unwrap();
        assert_eq!(sched.last_step_phase(), StepPhase::PureSpecDecode);
        assert_eq!(s_dec2.plan.spec_k, 7);
        sched.commit_step_outputs(
            &mut kv,
            &[SeqStepOutcome {
                seq_id: dec_id,
                new_token_ids: vec![520],
                ..Default::default()
            }],
        );

        // Step D: next PurePrefill chunk shrinks cleanly to calibrated 512-token tile!
        let s_pref2 = sched.schedule(&mut kv).unwrap();
        assert_eq!(sched.last_step_phase(), StepPhase::PurePrefill);
        assert_eq!(s_pref2.plan.total_tokens, 512);
    }

    #[test]
    fn spec_disabled_does_not_reserve_spec_extra_kv_blocks() {
        let cfg = Sm75Config {
            arch: ModelArch::Qwen4Moe35BA3B,
            quant: QuantScheme::Nvfp4Mixed,
            kv_dtype: KvCacheDType::Nvfp4,
            max_num_seqs: 2,
            max_num_batched_tokens: 5376,
            long_prefill_token_threshold: 1280,
            spec_mode: SpecMode::Mtp { num_spec_tokens: 4 },
            topology: ParallelTopology {
                tp: 4,
                ep: 4,
                dcp: 2,
                dp: 1,
            },
            ..Default::default()
        };
        // Build a valid plan from a realistic budget, then pin Pool 1/2 to exactly 2 blocks
        // (independent of fixed Pool 3/4 overhead for MTP 5x SSM slots).
        let mut plan = compute_auto_capacity(&cfg, 1024 * 1024 * 1024, DEFAULT_PAGE_SIZE).unwrap();
        plan.pool1_blocks = 2;
        plan.pool1_bytes_per_rank = 2 * plan.layout.main_all_layers_page_bytes;
        plan.pool2_blocks = if plan.layout.has_qsa_indexer { 2 } else { 0 };
        plan.pool2_bytes_per_rank = plan.pool2_blocks * plan.layout.indexer_all_layers_page_bytes;
        plan.stats.total_blocks = 2;
        plan.stats.total_gpu_kv_tokens = 2 * (plan.page_size as u64) * (plan.dcp_size as u64);
        plan.stats.gpu_kv_bytes_per_rank = plan.pool1_bytes_per_rank
            + plan.pool2_bytes_per_rank
            + plan.pool3_bytes_per_rank
            + plan.pool4_bytes_per_rank;
        assert_eq!(plan.pool1_blocks, 2);

        let mut kv = KvCacheManager::new(plan, None);
        let mut sched = ContinuousBatchScheduler::new(cfg).with_spec_enabled(false);
        assert!(!sched.spec_enabled());

        // Each 30-token prompt + 1 generated token = 31 tokens.
        // Next normal decode needs 31 + 1 = 32 tokens (1 logical block @ DCP=2), whereas erroneous spec_extra=4
        // would demand 31 + 1 + 4 = 36 tokens (2 logical blocks) and falsely trigger LIFO preemption!
        let id1 = sched.add_request(make_req("s1", (1..=30).collect())).unwrap();
        let id2 = sched.add_request(make_req("s2", (100..=129).collect())).unwrap();
        let _ = sched.schedule(&mut kv).unwrap();
        sched.commit_step_outputs(
            &mut kv,
            &[
                SeqStepOutcome {
                    seq_id: id1,
                    new_token_ids: vec![501],
                    ..Default::default()
                },
                SeqStepOutcome {
                    seq_id: id2,
                    new_token_ids: vec![601],
                    ..Default::default()
                },
            ],
        );

        let step2 = sched.schedule(&mut kv).unwrap();
        assert!(step2.preempted_seqs.is_empty());
        assert_eq!(step2.plan.spec_k, 0);
        assert_eq!(step2.plan.sequences.len(), 2);
    }

    #[test]
    fn admission_watermark_holds_second_large_prefill_to_prevent_preemption_storm() {
        let cfg = Sm75Config {
            arch: ModelArch::Qwen4Moe35BA3B,
            quant: QuantScheme::Nvfp4Mixed,
            kv_dtype: KvCacheDType::Nvfp4,
            max_num_seqs: 4,
            max_num_batched_tokens: 5376,
            long_prefill_token_threshold: 1280,
            spec_mode: SpecMode::Off,
            topology: ParallelTopology {
                tp: 4,
                ep: 4,
                dcp: 2,
                dp: 1,
            },
            ..Default::default()
        };
        let layout = KvPoolLayout::compute(&cfg, DEFAULT_PAGE_SIZE);
        let page_bytes = layout.decoupled_page_bytes;
        // 32 GPU KV blocks total; reserve for 1 decoder = ceil(1*1*2).min(32/8) = 2 blocks.
        let budget =
            (layout.gdn_slot_bytes_per_rank + layout.ple_slot_bytes_per_rank) * 4 + page_bytes * 32;
        let plan = compute_auto_capacity(&cfg, budget, DEFAULT_PAGE_SIZE).unwrap();
        assert_eq!(plan.pool1_blocks, 32);

        let mut kv = KvCacheManager::new(plan, None);
        let mut sched = ContinuousBatchScheduler::new(cfg);

        let logical_ps = kv.logical_page_size() as usize;
        assert_eq!(logical_ps, 32);
        // One active decoder occupying 1 logical block (32 tokens @ DCP=2); next step reserves 2 blocks (33 tok).
        let dec_id = sched.add_request(make_req("d0", (1..=31).collect())).unwrap();
        let _ = sched.schedule(&mut kv).unwrap();
        sched.commit_step_outputs(
            &mut kv,
            &[SeqStepOutcome {
                seq_id: dec_id,
                new_token_ids: vec![99],
                ..Default::default()
            }],
        );

        // Submit two 20-block (640-token @ DCP=2) prefills. Headroom = 30 - 2 = 28 blocks:
        // first fits (20 <= 28), second must wait (28 - 20 = 8 < 20) instead of thrashing!
        let _p1 = sched
            .add_request(make_req("p1", (1000..1640).collect()))
            .unwrap();
        let _p2 = sched
            .add_request(make_req("p2", (2000..2640).collect()))
            .unwrap();

        // Step 2 alternates from Step 1's PurePrefill -> PureSpecDecode (p1 admitted, p2 held in waiting!).
        let step = sched.schedule(&mut kv).unwrap();
        assert!(step.preempted_seqs.is_empty());
        assert_eq!(sched.last_step_phase(), StepPhase::PureSpecDecode);
        assert_eq!(step.plan.sequences.len(), 1);
        assert_eq!(step.plan.sequences[0].seq_id, dec_id);
        assert_eq!(sched.num_running(), 2);
        assert_eq!(sched.num_waiting(), 1);
        assert_eq!(sched.pending_running_prefill_blocks(logical_ps), 20);
        sched.commit_step_outputs(
            &mut kv,
            &[SeqStepOutcome {
                seq_id: dec_id,
                new_token_ids: vec![100],
                ..Default::default()
            }],
        );

        // Step 3 alternates to PurePrefill for p1 while p2 remains held by AdmissionWatermark.
        let step3 = sched.schedule(&mut kv).unwrap();
        assert!(step3.preempted_seqs.is_empty());
        assert_eq!(sched.last_step_phase(), StepPhase::PurePrefill);
        assert_eq!(step3.plan.sequences.len(), 1);
        assert_eq!(sched.num_running(), 2);
        assert_eq!(sched.num_waiting(), 1);
        assert_eq!(sched.pending_running_prefill_blocks(logical_ps), 0);
    }

    #[test]
    fn native_mtp_offset_prefix_key_hides_tail_block_and_rejects_divergent_successor() {
        let mut cfg = Sm75Config {
            max_num_seqs: 4,
            max_num_batched_tokens: 5376,
            long_prefill_token_threshold: 1280,
            spec_mode: SpecMode::Mtp { num_spec_tokens: 4 },
            ..Default::default()
        };
        cfg.normalize_and_validate().unwrap();
        let avail = estimate_available_kv_bytes_per_rank(&cfg, 16u64 * 1024 * 1024 * 1024);
        let plan = compute_auto_capacity(&cfg, avail, DEFAULT_PAGE_SIZE).unwrap();
        let mut kv = KvCacheManager::new(plan, None);
        let mut sched = ContinuousBatchScheduler::new(cfg);
        assert!(sched.is_native_mtp());

        // Helper check on boundary block omission.
        let p32: Vec<u32> = (1..=32).collect();
        let (h32, s32, m32) = compute_mtp_offset_block_hashes(&p32, 16, &[]);
        assert_eq!(h32.len(), 1);
        assert_eq!(s32, vec![17]);
        assert!(!m32.mtp_ready);
        assert_eq!(m32.mtp_prefix_next, None);

        // Request A: exact 64-token prompt (2 full 32-token logical blocks @ DCP=2). After prefill before gen[0],
        // block 0 is ready (succ=33) while trailing boundary block 1 is hidden (`mtp_ready=false`).
        let p64: Vec<u32> = (1..=64).collect();
        let mut req_a = make_req("mtp-a", p64.clone());
        req_a.sampling.max_tokens = 2;
        let id_a = sched.add_request(req_a).unwrap();
        let _ = sched.schedule(&mut kv).unwrap();
        sched.commit_step_outputs(&mut kv, &[]);
        let meta_before = sched.seq_spec_meta(id_a).unwrap();
        assert!(!meta_before.mtp_ready);
        assert_eq!(meta_before.mtp_prefix_next, None);

        // Emit gen[0] = 777 -> block 1 now has successor 777 and becomes publicly ready!
        let _ = sched.schedule(&mut kv).unwrap();
        sched.commit_step_outputs(
            &mut kv,
            &[SeqStepOutcome {
                seq_id: id_a,
                new_token_ids: vec![777],
                ..Default::default()
            }],
        );
        let meta_after = sched.seq_spec_meta(id_a).unwrap();
        assert!(meta_after.mtp_ready);
        assert_eq!(meta_after.mtp_prefix_next, Some(777));

        // Finish Request A cleanly so blocks are unpinned and reusable.
        let _ = sched.schedule(&mut kv).unwrap();
        sched.commit_step_outputs(
            &mut kv,
            &[SeqStepOutcome {
                seq_id: id_a,
                new_token_ids: vec![778],
                ..Default::default()
            }],
        );

        // Request B: exact continuation [1..=64, 777] -> MUST hit all 64 cached tokens!
        let mut p_match = p64.clone();
        p_match.push(777);
        let mut req_b = make_req("mtp-match", p_match);
        req_b.sampling.max_tokens = 1;
        let _id_b = sched.add_request(req_b).unwrap();
        let step_b = sched.schedule(&mut kv).unwrap();
        assert_eq!(step_b.prefix_hit_tokens, 64);
        assert_eq!(step_b.plan.sequences[0].token_ids, vec![777]);
        assert!(sched.abort_request(&mut kv, "mtp-match"));

        // Request C: divergent continuation [1..=64, 888] -> MUST reject block 1 and hit ONLY 32 tokens!
        let mut p_fork = p64;
        p_fork.push(888);
        let mut req_c = make_req("mtp-fork", p_fork);
        req_c.sampling.max_tokens = 1;
        let _id_c = sched.add_request(req_c).unwrap();
        let step_c = sched.schedule(&mut kv).unwrap();
        assert_eq!(step_c.prefix_hit_tokens, 32);
        assert_eq!(step_c.plan.sequences[0].token_ids.len(), 33);
    }

    #[test]
    fn dcp2_and_dcp4_shared_prefix_isolation_prevents_cli20_cli08_cross_talk() {
        use std::collections::BTreeSet;

        fn gpu_dcp_block(block_table: &[i32], pos: usize, dcp: usize, phys_page: usize) -> i32 {
            let local_blk = (pos / dcp) / phys_page;
            block_table[local_blk]
        }

        // Shared 372-token system prompt matching real-world CLI-20 (415) & CLI-08 (432) collision!
        let sys_prefix: Vec<u32> = (1..=372).collect();
        let make_cli = |id: &str, total_len: usize, salt: u32| -> IncomingRequest {
            let mut toks = sys_prefix.clone();
            let tail_len = total_len - sys_prefix.len();
            toks.extend((0..tail_len).map(|i| salt + i as u32));
            let mut r = make_req(id, toks);
            r.sampling.max_tokens = 1;
            r
        };

        for (dcp, tp) in [(2u32, 4u32), (4u32, 8u32)] {
            let logical_ps = (DEFAULT_PAGE_SIZE * dcp) as usize;
            let phys_ps = DEFAULT_PAGE_SIZE as usize;
            for require_ckpt in [false, true] {
                let mut cfg = Sm75Config {
                    arch: ModelArch::Qwen4Moe35BA3B,
                    quant: QuantScheme::Nvfp4Mixed,
                    kv_dtype: KvCacheDType::Fp8,
                    max_num_seqs: 4,
                    max_num_batched_tokens: 5376,
                    long_prefill_token_threshold: 1280,
                    spec_mode: SpecMode::Off,
                    topology: ParallelTopology {
                        tp,
                        ep: tp,
                        dcp,
                        dp: 1,
                    },
                    ..Default::default()
                };
                cfg.normalize_and_validate().unwrap();
                let avail = estimate_available_kv_bytes_per_rank(&cfg, 16u64 * 1024 * 1024 * 1024);
                let plan = compute_auto_capacity(&cfg, avail, DEFAULT_PAGE_SIZE).unwrap();
                let mut kv = KvCacheManager::new(plan, None);
                assert_eq!(kv.physical_page_size(), DEFAULT_PAGE_SIZE);
                assert_eq!(kv.logical_page_size() as usize, logical_ps);
                assert_eq!(kv.page_size() as usize, logical_ps);

                let mut sched = ContinuousBatchScheduler::new(cfg)
                    .with_require_pool3_checkpoint(require_ckpt)
                    .with_external_pool3_ready(require_ckpt);

                // Under `require_ckpt = true`, first verify cold CLI-20 (415) -> CLI-08 (432) does NOT
                // collide when CLI-20's BT=64 checkpoint lands at 384 (> 372 shared prefix), then warm
                // the 372-token shared system prefix so its checkpoint lands at 320 (<= 372).
                let warmup_bt = if require_ckpt {
                    let id_c20 = sched.add_request(make_cli("COLD-CLI-20", 415, 1_000)).unwrap();
                    let sc20 = sched.schedule(&mut kv).unwrap();
                    let cold_bt20 = sc20.plan.sequences[0].block_table.clone();
                    assert_eq!(sc20.plan.sequences[0].ckpt_offset, 384);
                    sched.commit_step_outputs(
                        &mut kv,
                        &[SeqStepOutcome {
                            seq_id: id_c20,
                            new_token_ids: vec![6001],
                            ..Default::default()
                        }],
                    );
                    let id_c08 = sched.add_request(make_cli("COLD-CLI-08", 432, 2_000)).unwrap();
                    let sc08 = sched.schedule(&mut kv).unwrap();
                    assert_eq!(sc08.prefix_hit_tokens, 0);
                    let cold_blks20: BTreeSet<i32> = cold_bt20.iter().copied().collect();
                    let cold_blks08: BTreeSet<i32> =
                        sc08.plan.sequences[0].block_table.iter().copied().collect();
                    assert!(
                        cold_blks20.is_disjoint(&cold_blks08),
                        "cold CLI-08 must not alias any CLI-20 block (dcp={dcp})"
                    );
                    sched.commit_step_outputs(
                        &mut kv,
                        &[SeqStepOutcome {
                            seq_id: id_c08,
                            new_token_ids: vec![6002],
                            ..Default::default()
                        }],
                    );

                    // Warm the 372-token system prefix -> BT=64 checkpoint strictly at 320.
                    // Radix preserves `cold_bt20`'s canonical first-registered prefix blocks
                    // (zero overwrite/leak) while attaching the token-320 Pool 3 checkpoint.
                    let mut warm_req = make_req("SYS-WARM", sys_prefix.clone());
                    warm_req.sampling.max_tokens = 1;
                    let id_w = sched.add_request(warm_req).unwrap();
                    let sw = sched.schedule(&mut kv).unwrap();
                    assert_eq!(sw.plan.sequences[0].ckpt_offset, 320);
                    sched.commit_step_outputs(
                        &mut kv,
                        &[SeqStepOutcome {
                            seq_id: id_w,
                            new_token_ids: vec![6003],
                            ..Default::default()
                        }],
                    );
                    Some(cold_bt20)
                } else {
                    None
                };

                // --- Sequential phase: CLI-20 (415 tokens) then CLI-08 (432 tokens) ---
                let id20 = sched.add_request(make_cli("CLI-20", 415, 10_000)).unwrap();
                let s20 = sched.schedule(&mut kv).unwrap();
                let seq20 = &s20.plan.sequences[0];
                assert_eq!(seq20.context_len, 415);
                assert_eq!(seq20.block_table.len(), (415 + logical_ps - 1) / logical_ps);
                let bt20 = seq20.block_table.clone();
                let expected_cached_toks = if require_ckpt {
                    // BT=64 boundary strictly <= 372 (320 tokens for both DCP=2 and DCP=4).
                    320usize
                } else {
                    (372 / logical_ps) * logical_ps
                };
                assert_eq!(s20.prefix_hit_tokens as usize, if require_ckpt { 320 } else { 0 });
                let expected_cached_blks = expected_cached_toks / logical_ps;
                if let Some(ref wbt) = warmup_bt {
                    assert_eq!(&bt20[..expected_cached_blks], &wbt[..expected_cached_blks]);
                }
                let shared_blocks: BTreeSet<i32> = bt20[..expected_cached_blks].iter().copied().collect();
                let cli20_suffix_blocks: BTreeSet<i32> = bt20[expected_cached_blks..].iter().copied().collect();
                assert!(shared_blocks.is_disjoint(&cli20_suffix_blocks));

                let d20 = sched.commit_step_outputs(
                    &mut kv,
                    &[SeqStepOutcome {
                        seq_id: id20,
                        new_token_ids: vec![7001],
                        ..Default::default()
                    }],
                );
                assert_eq!(
                    d20[0].cached_tokens as usize,
                    if require_ckpt { 320 } else { 0 }
                );

                let id08 = sched.add_request(make_cli("CLI-08", 432, 20_000)).unwrap();
                let s08 = sched.schedule(&mut kv).unwrap();
                let seq08 = &s08.plan.sequences[0];
                let cached08 = s08.prefix_hit_tokens as usize;
                assert_eq!(cached08, expected_cached_toks);
                assert_eq!(cached08 % logical_ps, 0);
                let cached_blks08 = cached08 / logical_ps;
                // (a) Shared prefix physical blocks match CLI-20 verbatim and cover ONLY [0..cached_tokens).
                assert_eq!(&seq08.block_table[..cached_blks08], &bt20[..cached_blks08]);
                assert_eq!(seq08.token_ids.len(), 432 - cached08);
                // (b) Every newly written pos >= cached08 maps to an isolated physical block disjoint
                // from ALL shared prefix blocks AND disjoint from CLI-20's suffix blocks!
                for offset in 0..seq08.token_ids.len() {
                    let pos = cached08 + offset;
                    let blk_idx = pos / logical_ps;
                    assert!(blk_idx >= cached_blks08);
                    let phys_blk = seq08.block_table[blk_idx];
                    assert_eq!(
                        gpu_dcp_block(&seq08.block_table, pos, dcp as usize, phys_ps),
                        phys_blk
                    );
                    assert_eq!((seq08.slot_mapping[offset] / (logical_ps as i64)) as i32, phys_blk);
                    assert!(!shared_blocks.contains(&phys_blk));
                    assert!(!cli20_suffix_blocks.contains(&phys_blk));
                }
                let d08 = sched.commit_step_outputs(
                    &mut kv,
                    &[SeqStepOutcome {
                        seq_id: id08,
                        new_token_ids: vec![7002],
                        ..Default::default()
                    }],
                );
                assert_eq!(d08[0].cached_tokens as usize, expected_cached_toks);

                // --- Concurrent C=4 phase: CLI-20, CLI-08, CLI-21, CLI-22 sharing 372-token prefix ---
                let c_ids = [
                    sched.add_request(make_cli("C4-CLI-20", 415, 30_000)).unwrap(),
                    sched.add_request(make_cli("C4-CLI-08", 432, 40_000)).unwrap(),
                    sched.add_request(make_cli("C4-CLI-21", 420, 50_000)).unwrap(),
                    sched.add_request(make_cli("C4-CLI-22", 450, 60_000)).unwrap(),
                ];
                let sc = sched.schedule(&mut kv).unwrap();
                assert_eq!(sc.plan.sequences.len(), 4);
                let mut seen_suffix_blocks: BTreeSet<i32> = BTreeSet::new();
                for seq in &sc.plan.sequences {
                    let start_pos = (seq.context_len as usize) - seq.token_ids.len();
                    assert_eq!(start_pos, expected_cached_toks);
                    assert_eq!(start_pos % logical_ps, 0);
                    let seq_cached_blks = start_pos / logical_ps;
                    assert_eq!(
                        &seq.block_table[..seq_cached_blks],
                        &bt20[..seq_cached_blks]
                    );
                    let mut my_suffix: BTreeSet<i32> = BTreeSet::new();
                    for offset in 0..seq.token_ids.len() {
                        let pos = start_pos + offset;
                        let phys_blk = seq.block_table[pos / logical_ps];
                        assert_eq!(
                            gpu_dcp_block(&seq.block_table, pos, dcp as usize, phys_ps),
                            phys_blk
                        );
                        assert_eq!(
                            (seq.slot_mapping[offset] / (logical_ps as i64)) as i32,
                            phys_blk
                        );
                        assert!(!shared_blocks.contains(&phys_blk));
                        my_suffix.insert(phys_blk);
                    }
                    assert!(
                        seen_suffix_blocks.is_disjoint(&my_suffix),
                        "concurrent C=4 requests must never share suffix physical blocks (dcp={dcp}, require_ckpt={require_ckpt})"
                    );
                    seen_suffix_blocks.extend(my_suffix);
                }
                let outcomes: Vec<SeqStepOutcome> = c_ids
                    .into_iter()
                    .enumerate()
                    .map(|(i, seq_id)| SeqStepOutcome {
                        seq_id,
                        new_token_ids: vec![8000 + i as u32],
                        ..Default::default()
                    })
                    .collect();
                let dc = sched.commit_step_outputs(&mut kv, &outcomes);
                assert_eq!(dc.len(), 4);
                assert!(dc
                    .iter()
                    .all(|d| d.finished && d.cached_tokens as usize == expected_cached_toks));
            }
        }
    }

    #[test]
    fn muse_glimmer_standard_continuous_batching_supports_1m_and_skips_pool3() {
        let mut cfg = Sm75Config {
            arch: ModelArch::MuseGlimmer15_30B,
            quant: QuantScheme::Nvfp4Mixed,
            kv_dtype: KvCacheDType::Fp8,
            max_model_len: 1_048_576,
            max_num_seqs: 4,
            spec_mode: SpecMode::DFlash2 {
                draft_model_path: "/models/muse-draft".to_string(),
                num_spec_tokens: 7,
                block_size: 8,
            },
            topology: ParallelTopology::auto_for_gpus(4, ModelArch::MuseGlimmer15_30B, false),
            ..Default::default()
        };
        cfg.normalize_and_validate().unwrap();
        let avail = estimate_available_kv_bytes_per_rank(&cfg, 16u64 * 1024 * 1024 * 1024);
        let plan = compute_auto_capacity(&cfg, avail, DEFAULT_PAGE_SIZE).unwrap();
        assert_eq!(plan.pool3_seq_slots, 0);
        assert_eq!(plan.pool3_ckpt_slots, 0);
        assert_eq!(plan.pool4_ple_slots, 0);
        assert!(plan.pool1a_swa_seq_slots == 4 && plan.pool1a_swa_bytes_per_rank > 0);
        assert!(plan.stats.total_gpu_kv_tokens >= 1_048_576);

        let mut kv = KvCacheManager::new(plan, None);
        let mut sched = ContinuousBatchScheduler::new(cfg)
            .with_require_pool3_checkpoint(true)
            .with_external_pool3_ready(true);

        let seq_id = sched
            .add_request(make_req("muse-1", (1..=64).collect()))
            .unwrap();
        let out = sched.schedule(&mut kv).unwrap();
        assert_eq!(out.plan.sequences.len(), 1);
        assert_eq!(out.plan.sequences[0].gdn_state_slot, -1);
        assert_eq!(out.plan.sequences[0].ckpt_slot, -1);
        assert!(out.execution_plan.pool3_checkpoints.is_empty());

        sched.commit_step_outputs(
            &mut kv,
            &[SeqStepOutcome {
                seq_id,
                new_token_ids: vec![42],
                next_draft_tokens: vec![43, 44, 45, 46, 47, 48, 49],
                ..Default::default()
            }],
        );
        let dec = sched.schedule(&mut kv).unwrap();
        assert!(dec.plan.is_pure_decode);
        assert_eq!(dec.plan.spec_k, 7);
        assert_eq!(dec.plan.sequences[0].draft_tokens.len(), 7);
    }

    fn setup_active_decoders(
        num_decoders: usize,
        max_num_seqs: u32,
        coalesce: PrefillCoalesceConfig,
    ) -> (KvCacheManager, ContinuousBatchScheduler, Vec<u64>) {
        let mut cfg = Sm75Config {
            max_num_seqs,
            max_num_batched_tokens: 5376,
            long_prefill_token_threshold: 1280,
            prefill_stall_budget_ms: 150,
            pure_phase_interleave: true,
            spec_mode: SpecMode::Mtp { num_spec_tokens: 4 },
            ..Default::default()
        };
        cfg.normalize_and_validate().unwrap();
        let avail = estimate_available_kv_bytes_per_rank(&cfg, 16u64 * 1024 * 1024 * 1024);
        let plan = compute_auto_capacity(&cfg, avail, DEFAULT_PAGE_SIZE).unwrap();
        let mut kv = KvCacheManager::new(plan, None);
        let mut sched = ContinuousBatchScheduler::new(cfg).with_prefill_coalesce(coalesce);

        let mut dec_ids = Vec::with_capacity(num_decoders);
        for i in 0..num_decoders {
            let base = (i as u32 + 1) * 100;
            let mut req = make_req(&format!("dec-{i}"), (base..base + 32).collect());
            req.sampling.max_tokens = 64;
            dec_ids.push(sched.add_request(req).unwrap());
        }
        // Finish prefill for all decoders so they sit in active decode.
        let p = sched.schedule_at_ms(&mut kv, 0).unwrap();
        assert_eq!(p.plan.sequences.len(), num_decoders);
        let outs: Vec<SeqStepOutcome> = dec_ids
            .iter()
            .map(|&id| SeqStepOutcome {
                seq_id: id,
                new_token_ids: vec![900],
                next_draft_tokens: vec![901, 902, 903, 904],
                ..Default::default()
            })
            .collect();
        sched.commit_step_outputs(&mut kv, &outs);
        // Run one PureSpecDecode step so `last_phase == PureSpecDecode` (ready to alternate).
        let d = sched.schedule_at_ms(&mut kv, 0).unwrap();
        assert!(d.plan.is_pure_decode);
        let outs2: Vec<SeqStepOutcome> = dec_ids
            .iter()
            .map(|&id| SeqStepOutcome {
                seq_id: id,
                new_token_ids: vec![910],
                next_draft_tokens: vec![911, 912, 913, 914],
                ..Default::default()
            })
            .collect();
        sched.commit_step_outputs(&mut kv, &outs2);
        (kv, sched, dec_ids)
    }

    #[test]
    fn packed_prefill_coalesce_c1_has_zero_ms_holdoff() {
        let (mut kv, mut sched, dec_ids) =
            setup_active_decoders(1, 8, PrefillCoalesceConfig::default());
        let p_id = sched
            .add_request(make_req("single-p", (10_000..10_512).collect()))
            .unwrap();
        // With active_decode = 1 < 4, MUST fire immediately at t = 0 ms!
        let out = sched.schedule_at_ms(&mut kv, 0).unwrap();
        assert_eq!(sched.last_step_phase(), StepPhase::PurePrefill);
        assert!(!out.plan.is_pure_decode);
        assert_eq!(out.plan.sequences.len(), 1);
        assert_eq!(out.plan.sequences[0].seq_id, p_id);
        assert_eq!(dec_ids.len(), 1);
    }

    #[test]
    fn packed_prefill_coalesce_c4_staggered_arrivals_pack_and_lift_budget() {
        let (mut kv, mut sched, dec_ids) =
            setup_active_decoders(4, 8, PrefillCoalesceConfig::default());
        let commit_decode = |sched: &mut ContinuousBatchScheduler, kv: &mut KvCacheManager| {
            let outs: Vec<SeqStepOutcome> = dec_ids
                .iter()
                .map(|&id| SeqStepOutcome {
                    seq_id: id,
                    new_token_ids: vec![920],
                    next_draft_tokens: vec![921, 922, 923, 924],
                    ..Default::default()
                })
                .collect();
            sched.commit_step_outputs(kv, &outs);
        };

        // t = 0 ms: prompt 0 (1024 tok) arrives -> deferred, keeps running PureSpecDecode!
        let p0 = sched
            .add_request(make_req("p0", (10_000..11_024).collect()))
            .unwrap();
        let s0 = sched.schedule_at_ms(&mut kv, 0).unwrap();
        assert_eq!(sched.last_step_phase(), StepPhase::PureSpecDecode);
        assert!(s0.plan.is_pure_decode);
        assert_eq!(s0.plan.spec_k, 4);
        assert_eq!(sched.num_waiting(), 1);
        commit_decode(&mut sched, &mut kv);

        // t = 40 ms: prompt 1 (1024 tok) arrives -> still deferred (count=2 < 4, elapsed=40 < 120).
        let p1 = sched
            .add_request(make_req("p1", (20_000..21_024).collect()))
            .unwrap();
        let s1 = sched.schedule_at_ms(&mut kv, 40).unwrap();
        assert!(s1.plan.is_pure_decode);
        assert_eq!(sched.num_waiting(), 2);
        commit_decode(&mut sched, &mut kv);

        // t = 80 ms: prompt 2 (1024 tok) arrives -> still deferred (count=3 < 4, elapsed=80 < 120).
        let p2 = sched
            .add_request(make_req("p2", (30_000..31_024).collect()))
            .unwrap();
        let s2 = sched.schedule_at_ms(&mut kv, 80).unwrap();
        assert!(s2.plan.is_pure_decode);
        assert_eq!(sched.num_waiting(), 3);
        commit_decode(&mut sched, &mut kv);

        // t = 100 ms: prompt 3 (1024 tok) arrives -> count=4 == max_batch -> IMMEDIATELY fires 1 packed
        // PurePrefill of 4096 tokens (lifted past cold-start calibrated_prefill_budget = 1280!).
        let p3 = sched
            .add_request(make_req("p3", (40_000..41_024).collect()))
            .unwrap();
        let s3 = sched.schedule_at_ms(&mut kv, 100).unwrap();
        assert_eq!(sched.last_step_phase(), StepPhase::PurePrefill);
        assert!(!s3.plan.is_pure_decode);
        assert_eq!(s3.plan.sequences.len(), 4);
        assert_eq!(s3.plan.total_tokens, 4096);
        let ids: Vec<u64> = s3.plan.sequences.iter().map(|s| s.seq_id).collect();
        for exp in [p0, p1, p2, p3] {
            assert!(ids.contains(&exp));
        }
    }

    #[test]
    fn packed_prefill_coalesce_fires_at_hard_deadline_120ms() {
        let (mut kv, mut sched, dec_ids) =
            setup_active_decoders(4, 8, PrefillCoalesceConfig::default());
        let p0 = sched
            .add_request(make_req("deadline-p0", (50_000..50_512).collect()))
            .unwrap();

        for t in [0u64, 60, 119] {
            let s = sched.schedule_at_ms(&mut kv, t).unwrap();
            assert!(s.plan.is_pure_decode, "expected defer at t={t}ms");
            assert_eq!(sched.num_waiting(), 1);
            let outs: Vec<SeqStepOutcome> = dec_ids
                .iter()
                .map(|&id| SeqStepOutcome {
                    seq_id: id,
                    new_token_ids: vec![930],
                    ..Default::default()
                })
                .collect();
            sched.commit_step_outputs(&mut kv, &outs);
        }

        // At t = 120 ms (elapsed == wait_ms), MUST fire immediately (zero starvation!).
        let fired = sched.schedule_at_ms(&mut kv, 120).unwrap();
        assert_eq!(sched.last_step_phase(), StepPhase::PurePrefill);
        assert_eq!(fired.plan.sequences.len(), 1);
        assert_eq!(fired.plan.sequences[0].seq_id, p0);
        assert_eq!(fired.plan.total_tokens, 512);
    }

    #[test]
    fn packed_prefill_coalesce_wait_ms_zero_bypasses_holdoff() {
        let cfg = PrefillCoalesceConfig {
            wait_ms: 0,
            ..Default::default()
        };
        let (mut kv, mut sched, _dec_ids) = setup_active_decoders(4, 8, cfg);
        let p0 = sched
            .add_request(make_req("bypass-p0", (60_000..60_512).collect()))
            .unwrap();
        let out = sched.schedule_at_ms(&mut kv, 0).unwrap();
        assert_eq!(sched.last_step_phase(), StepPhase::PurePrefill);
        assert_eq!(out.plan.sequences.len(), 1);
        assert_eq!(out.plan.sequences[0].seq_id, p0);
    }

    #[test]
    fn packed_prefill_coalesce_watermark_block_does_not_restart_120ms_holdoff() {
        let (mut kv, mut sched, dec_ids) =
            setup_active_decoders(4, 8, PrefillCoalesceConfig::default());
        let p0 = sched
            .add_request(make_req("wm-blocked-p0", (70_000..70_512).collect()))
            .unwrap();

        // t = 0 ms: prompt arrives -> deferred, timer armed at Some(0).
        let s0 = sched.schedule_at_ms(&mut kv, 0).unwrap();
        assert!(s0.plan.is_pure_decode);
        assert_eq!(sched.policy().first_waiting_fresh_prefill_ms(), Some(0));
        let outs: Vec<SeqStepOutcome> = dec_ids
            .iter()
            .map(|&id| SeqStepOutcome {
                seq_id: id,
                new_token_ids: vec![940],
                ..Default::default()
            })
            .collect();
        sched.commit_step_outputs(&mut kv, &outs);

        // Temporarily exhaust free KV blocks so AdmissionWatermark blocks `p0` on deadline step.
        let mut held_blocks = Vec::new();
        while let Ok(bid) = kv.allocator_mut().alloc_kv_block() {
            held_blocks.push(bid);
        }
        assert_eq!(kv.allocator().free_kv_blocks(), 0);

        // t = 120 ms: FirePacked fires, AdmissionWatermark admits 0 -> timer MUST stay armed at Some(0)!
        let s_blocked = sched.schedule_at_ms(&mut kv, 120).unwrap();
        assert!(s_blocked.plan.is_pure_decode);
        assert_eq!(sched.num_waiting(), 1);
        assert_eq!(sched.policy().first_waiting_fresh_prefill_ms(), Some(0));
        let outs2: Vec<SeqStepOutcome> = dec_ids
            .iter()
            .map(|&id| SeqStepOutcome {
                seq_id: id,
                new_token_ids: vec![941],
                ..Default::default()
            })
            .collect();
        sched.commit_step_outputs(&mut kv, &outs2);

        // Release held KV blocks; at t = 121 ms (1 ms later), `p0` MUST admit & fire immediately
        // instead of stalling another 120 ms!
        for bid in held_blocks {
            kv.allocator_mut().free_kv_block(bid);
        }
        let s_fired = sched.schedule_at_ms(&mut kv, 121).unwrap();
        assert_eq!(sched.last_step_phase(), StepPhase::PurePrefill);
        assert_eq!(s_fired.plan.sequences.len(), 1);
        assert_eq!(s_fired.plan.sequences[0].seq_id, p0);
        assert_eq!(s_fired.plan.total_tokens, 512);
        assert_eq!(sched.policy().first_waiting_fresh_prefill_ms(), None);
    }
}
