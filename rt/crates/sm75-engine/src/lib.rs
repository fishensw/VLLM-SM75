//! Multi-GPU VLLM-SM75-RT inference engine:
//! - `worker`: True 1-process N-GPU `WorkerPool` (`BlockingSyncGuard` for Tesla T10 P8 idle,
//!   lock-free generation + `Condvar` broadcast, `ThreadLocalCudaGraph` with zero NCCL in decode,
//!   startup `P2pTopologyMatrix` probe).
//! - `island`: Single-TP-group `EngineIsland` coordinating `KvCacheManager` + `ContinuousBatchScheduler`
//!   + `WorkerPool` + `SpecDrafter` + `EngineMetrics`.
//! - `engine`: Top-level `Sm75Engine` managing `1..=dp` `EngineIsland`s with `DpIslandRouter`
//!   prefix affinity and `sm75_core::EngineHandle`.

pub mod engine;
pub mod island;
pub mod worker;

pub use engine::{
    BoxedTokenGrammar, EngineTopologyPlan, IslandStatus, IslandTopologyPlan, Sm75Engine,
    TokenGrammarController,
};
pub use island::{EngineIsland, STREAM_CHANNEL_CAPACITY};
pub use sm75_scheduler::dp_router::{
    DpRouteDecision, DpRouterSnapshot, IslandTelemetrySnapshot, PeerHint, RouteReason,
};
pub use sm75_scheduler::{
    CompletedKvLoad, KvLoadTicketId, KvLoadTier, RequestKvLoadState, RouteDecision,
};
pub use worker::{
    resolve_worker_spin_us, run_lockstep_cuda_alloc, GpuWorkerThread, InFlightStep,
    LockstepAllocBarrier, P2pDomainTopology, P2pLinkTier, RankTopologyInfo, WorkerCmdPacer,
    WorkerPool, DEFAULT_WORKER_SPIN_US,
};

pub const ENGINE_RUNTIME_NAME: &str = "sm75-rt";

#[cfg(test)]
mod tests {
    use super::*;
    use sm75_core::{
        EngineHandle, KvCacheDType, ModelArch, ParallelTopology, QuantScheme, SamplingParams,
        SequenceStep, Sm75Config, SpecMode, StepPlan,
    };
    use sm75_cuda::{
        nccl_capture_rejection_count, CudaRuntime, DEFAULT_MOCK_T10_MEM_BYTES,
    };
    use sm75_models::{KvPoolAddrs, QWEN4_DFLASH2_TARGET_LAYERS};
    use std::sync::atomic::Ordering;
    use std::sync::Arc;
    use std::time::Duration;

    #[test]
    fn worker_pool_4_threads_broadcasts_step_plan_and_sleeps_on_idle() {
        let rt = CudaRuntime::new_mock(4, DEFAULT_MOCK_T10_MEM_BYTES);
        let mut cfg = Sm75Config {
            arch: ModelArch::Qwen4Moe35BA3B,
            quant: QuantScheme::Nvfp4Mixed,
            kv_dtype: KvCacheDType::Nvfp4,
            topology: ParallelTopology::auto_for_gpus(4, ModelArch::Qwen4Moe35BA3B, false),
            enable_cuda_graph: true,
            pstate_blocking_sync: true,
            ..Default::default()
        };
        cfg.normalize_and_validate().unwrap();

        let mut pool = WorkerPool::spawn(
            cfg,
            vec![0, 1, 2, 3],
            Arc::clone(&rt),
            None,
            None,
            KvPoolAddrs::default(),
        )
        .unwrap();

        assert_eq!(pool.world_size(), 4);
        assert_eq!(pool.p2p_topology().pix_group_size(), 2);
        assert!(pool.p2p_topology().all_pairs_connected());
        for w in pool.workers() {
            assert!(
                w.blocking_sync_enabled(),
                "worker rank={} must enable BlockingSync (0x04) for Tesla T10 P8 idle",
                w.rank()
            );
            assert_eq!(rt.mock_device_flags_for(w.device_id()), Some(0x04));
        }

        // All 4 worker threads must be parked asleep immediately after startup.
        assert!(pool.wait_until_all_idle(Duration::from_secs(2)));
        assert_eq!(pool.sleeping_worker_count(), 4);

        // 1. Broadcast prefill StepPlan across all 4 worker threads.
        let prefill_plan = Arc::new(StepPlan {
            step_id: 1,
            sequences: vec![SequenceStep {
                seq_id: 1,
                token_ids: (10..26).collect(),
                context_len: 16,
                is_prefill: true,
                is_final_prefill_chunk: true,
                block_table: vec![0],
                slot_mapping: (0..16).collect(),
                gdn_state_slot: 0,
                sampling: SamplingParams::default(),
                ..Default::default()
            }],
            total_tokens: 16,
            is_pure_decode: false,
            spec_k: 0,
            vision: None,
        });
        let prefill_out = pool.execute_step(prefill_plan).unwrap();
        assert_eq!(prefill_out.next_token_ids.len(), 1);
        assert_eq!(prefill_out.aux_hidden_layer_ids, QWEN4_DFLASH2_TARGET_LAYERS);
        assert_eq!(pool.current_generation(), 1);

        // 2. Broadcast two decode steps -> 1st captures bucket B=1 (zero NCCL!), 2nd replays B=1!
        let rejects_before = nccl_capture_rejection_count();
        for step in 2..=3u64 {
            let dec_plan = Arc::new(StepPlan {
                step_id: step,
                sequences: vec![SequenceStep {
                    seq_id: 1,
                    token_ids: vec![prefill_out.next_token_ids[0]],
                    context_len: 15 + (step as u32),
                    is_prefill: false,
                    is_final_prefill_chunk: true,
                    block_table: vec![0, 1],
                    slot_mapping: vec![15 + (step as i64)],
                    gdn_state_slot: 0,
                    sampling: SamplingParams::default(),
                    ..Default::default()
                }],
                total_tokens: 1,
                is_pure_decode: true,
                spec_k: 0,
                vision: None,
            });
            let dec_out = pool.execute_step(dec_plan).unwrap();
            assert_eq!(dec_out.next_token_ids.len(), 1);
        }
        assert_eq!(nccl_capture_rejection_count(), rejects_before);
        assert_eq!(pool.total_steps_executed(), 3);
        assert_eq!(pool.total_graph_captures(), 4); // 4 ranks captured bucket B=1
        assert_eq!(pool.total_graph_replays(), 4); // 4 ranks replayed bucket B=1

        // All 4 worker threads return immediately to sleep on idle (0% CPU/GPU spin!).
        assert!(pool.wait_until_all_idle(Duration::from_secs(2)));
        assert_eq!(pool.sleeping_worker_count(), 4);

        pool.shutdown();
    }

    #[tokio::test]
    async fn engine_end_to_end_streaming_across_all_4_spec_modes() {
        let cases = [
            (ModelArch::Qwen4Moe35BA3B, SpecMode::Off, false),
            (
                ModelArch::Qwen4Moe35BA3B,
                SpecMode::Mtp { num_spec_tokens: 4 },
                true,
            ),
            (
                ModelArch::Qwen4Moe35BA3B,
                SpecMode::DFlash2 {
                    draft_model_path: "/models/dflash2-qwen4".to_string(),
                    num_spec_tokens: 7,
                    block_size: 8,
                },
                true,
            ),
            (
                ModelArch::Qwen38Dense27B,
                SpecMode::DSpark {
                    draft_model_path: "/models/dspark-qwen38".to_string(),
                    num_spec_tokens: 7,
                    block_size: 7,
                    confidence_alpha: 1.0,
                    markov_rank: 256,
                },
                true,
            ),
        ];

        for (arch, spec_mode, expect_spec_metrics) in cases {
            let rt = CudaRuntime::new_mock(4, DEFAULT_MOCK_T10_MEM_BYTES);
            let cfg = Sm75Config {
                arch,
                quant: QuantScheme::Nvfp4Mixed,
                kv_dtype: KvCacheDType::Nvfp4,
                max_model_len: -1,
                max_num_seqs: 4,
                spec_mode: spec_mode.clone(),
                topology: ParallelTopology::auto_for_gpus(4, arch, false),
                ..Default::default()
            };
            let engine = Sm75Engine::start(cfg, rt).unwrap();
            assert!(engine.is_ready());
            assert_eq!(engine.spec_enabled(), expect_spec_metrics);
            assert_eq!(engine.startup_capacity_lines().len(), 3);

            let prompt: Vec<u32> = (100..132).collect(); // 32 prompt tokens
            let sampling = SamplingParams {
                temperature: 0.0,
                max_tokens: 12,
                ..Default::default()
            };
            let mut rx = engine
                .submit_request(
                    format!("req-{}", spec_mode.method_name()),
                    prompt,
                    sampling,
                    None,
                )
                .unwrap();

            let mut total_tokens = Vec::new();
            let mut finished_seen = false;
            let mut finish_reason = None;
            while let Some(delta) = rx.recv().await {
                total_tokens.extend_from_slice(&delta.token_ids);
                if delta.finished {
                    finished_seen = true;
                    finish_reason = delta.finish_reason;
                    break;
                }
            }

            assert!(finished_seen, "stream must terminate with finished=true for {spec_mode:?}");
            assert_eq!(finish_reason.as_deref(), Some("length"));
            assert_eq!(total_tokens.len(), 12);

            let m = engine.metrics();
            assert_eq!(m.prompt_tokens_total.load(Ordering::Relaxed), 32);
            assert_eq!(m.generation_tokens_total.load(Ordering::Relaxed), 12);
            assert_eq!(m.request_success_length_total.load(Ordering::Relaxed), 1);

            if expect_spec_metrics {
                let snap = m.spec_snapshot(spec_mode.method_name());
                assert!(
                    snap.num_drafts >= 1,
                    "expected >= 1 spec draft step for {}",
                    spec_mode.method_name()
                );
                assert!(snap.num_draft_tokens >= 1);
                assert!(
                    snap.num_accepted_tokens >= 1,
                    "expected >= 1 accepted draft token for {}",
                    spec_mode.method_name()
                );
                assert!(snap.mean_acceptance_length > 1.0);
            } else {
                assert_eq!(m.spec_num_drafts_total.load(Ordering::Relaxed), 0);
            }

            engine.shutdown();
            assert!(!engine.is_ready());
        }
    }

    #[tokio::test]
    async fn engine_8_gpu_dp2_tp4_dual_island_prefix_affinity_and_clean_shutdown() {
        let rt = CudaRuntime::new_mock(8, DEFAULT_MOCK_T10_MEM_BYTES);
        let topo = ParallelTopology::auto_for_gpus(8, ModelArch::Qwen4Moe35BA3B, true);
        assert_eq!(topo.tp, 4);
        assert_eq!(topo.ep, 4);
        assert_eq!(topo.dcp, 2);
        assert_eq!(topo.dp, 2);

        let cfg = Sm75Config {
            arch: ModelArch::Qwen4Moe35BA3B,
            quant: QuantScheme::Nvfp4Mixed,
            kv_dtype: KvCacheDType::Nvfp4,
            max_model_len: -1,
            max_num_seqs: 4,
            spec_mode: SpecMode::Mtp { num_spec_tokens: 4 },
            topology: topo,
            ..Default::default()
        };

        let engine = Sm75Engine::start(cfg, rt).unwrap();
        assert!(engine.is_ready());
        assert_eq!(engine.num_islands(), 2);
        assert_eq!(engine.island_device_ids(0), Some(&[0, 1, 2, 3][..]));
        assert_eq!(engine.island_device_ids(1), Some(&[4, 5, 6, 7][..]));
        assert!(engine.kv_stats().total_blocks > 0);

        // Build two requests sharing a 4-logical-block (128-token @ DCP=2) system prompt prefix.
        let shared_sys: Vec<u32> = (1..=128).collect();
        let mut req_a = shared_sys.clone();
        req_a.extend(1000..1032);
        let mut req_b = shared_sys.clone();
        req_b.extend(2000..2032);

        let sampling = SamplingParams {
            temperature: 0.0,
            max_tokens: 6,
            ..Default::default()
        };

        // Submit Request A and drain it.
        let mut rx_a = engine
            .submit_request("dp-req-a".to_string(), req_a, sampling.clone(), None)
            .unwrap();
        let route_a = engine.last_route_decision().unwrap();
        let mut count_a = 0usize;
        while let Some(d) = rx_a.recv().await {
            count_a += d.token_ids.len();
            if d.finished {
                break;
            }
        }
        assert_eq!(count_a, 6);

        // Submit Request B with identical 4-logical-block prefix -> MUST route to same DP island via prefix affinity!
        let mut rx_b = engine
            .submit_generation_unbounded(
                "dp-req-b".to_string(),
                req_b,
                sampling.clone(),
                None,
                Vec::new(),
            )
            .unwrap();
        let route_b = engine.last_route_decision().unwrap();
        assert_eq!(route_b.island_id, route_a.island_id);
        assert_eq!(route_b.matched_prefix_blocks, 4);
        assert!(!route_b.load_balanced_override);

        let mut count_b = 0usize;
        while let Some(d) = rx_b.recv().await {
            count_b += d.token_ids.len();
            if d.finished {
                break;
            }
        }
        assert_eq!(count_b, 6);

        // Speculative decoding state is immutable after startup (`SpecMode::Mtp` => enabled).
        assert!(engine.spec_enabled());

        // Exercise abort_request cleanly and shut down both 4-GPU islands.
        assert!(engine.abort_request("nonexistent-req"));
        engine.shutdown();
        assert!(!engine.is_ready());
        // Calling shutdown twice must be safely idempotent.
        engine.shutdown();
    }

    #[test]
    fn real_weights_kv_plan_scales_capacity_by_dcp_size() {
        let mut cfg_dcp1 = Sm75Config {
            arch: ModelArch::Qwen4Moe35BA3B,
            topology: ParallelTopology {
                tp: 4,
                ep: 4,
                dcp: 1,
                dp: 1,
            },
            max_model_len: -1,
            ..Default::default()
        };
        cfg_dcp1.normalize_and_validate().unwrap();
        let plan1 = crate::island::build_real_weights_kv_plan(&cfg_dcp1, 1000, 0);
        assert_eq!(plan1.dcp_size, 1);
        assert_eq!(plan1.stats.total_gpu_kv_tokens, 1000 * 16);

        let mut cfg_dcp2 = Sm75Config {
            arch: ModelArch::Qwen4Moe35BA3B,
            topology: ParallelTopology {
                tp: 4,
                ep: 4,
                dcp: 2,
                dp: 1,
            },
            max_model_len: -1,
            ..Default::default()
        };
        cfg_dcp2.normalize_and_validate().unwrap();
        let plan2 = crate::island::build_real_weights_kv_plan(&cfg_dcp2, 1000, 0);
        assert_eq!(plan2.dcp_size, 2);
        assert_eq!(plan2.stats.total_gpu_kv_tokens, 1000 * 32);
        assert_eq!(
            plan2.stats.effective_max_model_len,
            plan1.stats.effective_max_model_len * 2
        );
    }

    #[test]
    fn worker_pool_8_gpu_tp8_dcp4_dual_root_complex_qwen4_and_qwen38() {
        // 1. Qwen4-35B-A3B: TP8+EP8+DCP4+DP1 -> q_heads/rank=2, dcp*q=8 (full QSA_BLOCK_M=8), 32 experts/GPU.
        let rt_q4 = CudaRuntime::new_mock(8, DEFAULT_MOCK_T10_MEM_BYTES);
        let mut cfg_q4 = Sm75Config {
            arch: ModelArch::Qwen4Moe35BA3B,
            quant: QuantScheme::Nvfp4Mixed,
            kv_dtype: KvCacheDType::Nvfp4,
            topology: ParallelTopology {
                tp: 8,
                ep: 8,
                dcp: 4,
                dp: 1,
            },
            enable_cuda_graph: true,
            pstate_blocking_sync: true,
            ..Default::default()
        };
        cfg_q4.normalize_and_validate().unwrap();
        let plan_q4 = EngineTopologyPlan::from_config(&cfg_q4).unwrap();
        assert_eq!(plan_q4.world_size, 8);
        assert_eq!(plan_q4.q_heads_per_rank, 2);
        assert_eq!(plan_q4.kv_heads_per_rank, 1);
        assert_eq!(plan_q4.kv_replication_factor, 1);
        assert_eq!(plan_q4.dcp_qsa_packed_m, 8);
        assert!(plan_q4.qsa_block_m_full);
        assert_eq!(plan_q4.local_experts_per_rank, 32);
        assert_eq!(plan_q4.expected_pix_group_size, 4);
        assert!(plan_q4.dual_root_complex);
        assert!(plan_q4.all_islands_disjoint());

        let mut pool_q4 = WorkerPool::spawn(
            cfg_q4,
            (0..8).collect(),
            Arc::clone(&rt_q4),
            None,
            None,
            KvPoolAddrs::default(),
        )
        .unwrap();
        assert_eq!(pool_q4.world_size(), 8);
        assert_eq!(pool_q4.p2p_topology().pix_group_size(), 4);
        assert_eq!(pool_q4.pix_group_size(), 4);
        assert_eq!(pool_q4.node_group_size(), 4);
        assert_eq!(pool_q4.node_group_count(), 2);
        assert!(pool_q4.is_dual_root_complex());
        let dom = pool_q4.p2p_domain_topology();
        assert!(dom.all_pairs_connected);
        assert!(dom.intra_pix_all_connected);
        assert!(dom.cross_node_all_connected);
        assert!(dom.dcp_intra_pix);
        assert_eq!(dom.pix_groups, vec![vec![0, 1, 2, 3], vec![4, 5, 6, 7]]);
        assert_eq!(dom.node_groups, vec![vec![0, 1, 2, 3], vec![4, 5, 6, 7]]);
        assert_eq!(dom.dcp_groups, vec![vec![0, 1, 2, 3], vec![4, 5, 6, 7]]);
        assert_eq!(dom.peer_tier(0, 0), P2pLinkTier::SelfLink);
        assert_eq!(dom.peer_tier(0, 1), P2pLinkTier::SwitchtecPair);
        assert_eq!(dom.peer_tier(0, 2), P2pLinkTier::IntraPix);
        assert_eq!(dom.peer_tier(0, 4), P2pLinkTier::CrossNode);
        for w in pool_q4.workers() {
            let expected_rc = w.rank() / 4;
            assert_eq!(w.pix_group_size(), 4);
            assert_eq!(w.pix_group_id(), expected_rc);
            assert_eq!(w.node_group_id(), expected_rc);
            assert_eq!(w.dcp_group_id(), expected_rc);
            assert_eq!(w.dcp_rank(), w.rank() % 4);
            assert_eq!(w.topology().physical_node_group_id, expected_rc);
            assert!(w.blocking_sync_enabled());
        }

        assert!(pool_q4.wait_until_all_idle(Duration::from_secs(2)));
        let prefill_plan = Arc::new(StepPlan {
            step_id: 1,
            sequences: vec![SequenceStep {
                seq_id: 1,
                token_ids: (10..26).collect(),
                context_len: 16,
                is_prefill: true,
                is_final_prefill_chunk: true,
                block_table: vec![0],
                slot_mapping: (0..16).collect(),
                gdn_state_slot: 0,
                sampling: SamplingParams::default(),
                ..Default::default()
            }],
            total_tokens: 16,
            is_pure_decode: false,
            spec_k: 0,
            vision: None,
        });
        let p_out = pool_q4.execute_step(prefill_plan).unwrap();
        assert_eq!(p_out.aux_hidden_layer_ids, QWEN4_DFLASH2_TARGET_LAYERS);
        let rejects_before = nccl_capture_rejection_count();
        for step in 2..=3u64 {
            let dec = Arc::new(StepPlan {
                step_id: step,
                sequences: vec![SequenceStep {
                    seq_id: 1,
                    token_ids: vec![p_out.next_token_ids[0]],
                    context_len: 15 + (step as u32),
                    is_prefill: false,
                    is_final_prefill_chunk: true,
                    block_table: vec![0, 1],
                    slot_mapping: vec![15 + (step as i64)],
                    gdn_state_slot: 0,
                    sampling: SamplingParams::default(),
                    ..Default::default()
                }],
                total_tokens: 1,
                is_pure_decode: true,
                spec_k: 0,
                vision: None,
            });
            let _ = pool_q4.execute_step(dec).unwrap();
        }
        assert_eq!(nccl_capture_rejection_count(), rejects_before);
        assert_eq!(pool_q4.total_graph_captures(), 8);
        assert_eq!(pool_q4.total_graph_replays(), 8);
        assert!(pool_q4.wait_until_all_idle(Duration::from_secs(2)));
        pool_q4.shutdown();

        // 2. Qwen3.8-27B: TP8+EP8+DCP4+DP1 -> q_heads/rank=3, KV=4/(8/4)=2, effective_ep=1.
        let rt_q38 = CudaRuntime::new_mock(8, DEFAULT_MOCK_T10_MEM_BYTES);
        let mut cfg_q38 = Sm75Config {
            arch: ModelArch::Qwen38Dense27B,
            quant: QuantScheme::Fp8,
            kv_dtype: KvCacheDType::Fp8,
            topology: ParallelTopology {
                tp: 8,
                ep: 8,
                dcp: 4,
                dp: 1,
            },
            enable_cuda_graph: true,
            pstate_blocking_sync: true,
            ..Default::default()
        };
        cfg_q38.normalize_and_validate().unwrap();
        let plan_q38 = EngineTopologyPlan::from_config(&cfg_q38).unwrap();
        assert_eq!(plan_q38.effective_ep, 1);
        assert_eq!(plan_q38.local_experts_per_rank, 0);
        assert_eq!(plan_q38.q_heads_per_rank, 3);
        assert_eq!(plan_q38.kv_heads_per_rank, 2);
        assert_eq!(plan_q38.kv_replication_factor, 1);
        assert!(!plan_q38.qsa_block_m_full);
        assert_eq!(plan_q38.expected_pix_group_size, 4);

        let mut pool_q38 = WorkerPool::spawn(
            cfg_q38,
            (0..8).collect(),
            rt_q38,
            None,
            None,
            KvPoolAddrs::default(),
        )
        .unwrap();
        assert_eq!(pool_q38.pix_group_size(), 4);
        assert_eq!(pool_q38.node_group_count(), 2);
        pool_q38.shutdown();
    }

    #[test]
    fn p2p_domain_topology_dual_rc_pairs_only_island_offset_and_override() {
        let devs8: Vec<i32> = (0..8).collect();

        // Block-diagonal dual-RC: full P2P inside [0..4] and [4..8], no cross-RC direct P2P.
        let mut block_diag = vec![vec![false; 8]; 8];
        for i in 0..8 {
            for j in 0..8 {
                if i / 4 == j / 4 {
                    block_diag[i][j] = true;
                }
            }
        }
        let d_block = P2pDomainTopology::from_can_access(&devs8, block_diag, 4, None).unwrap();
        assert_eq!(d_block.pix_group_size, 4);
        assert_eq!(d_block.node_group_count, 2);
        assert!(d_block.dual_root_complex);
        assert!(!d_block.all_pairs_connected);
        assert!(d_block.intra_pix_all_connected);
        assert!(!d_block.cross_node_all_connected);
        assert!(d_block.dcp_intra_pix);
        assert_eq!(d_block.peer_tier(0, 3), P2pLinkTier::IntraPix);
        assert_eq!(d_block.peer_tier(0, 4), P2pLinkTier::NoDirectP2p);

        // Switchtec pairs-only: (0,1),(2,3),(4,5),(6,7) connected, no quad cross-pair links.
        let mut pairs_only = vec![vec![false; 8]; 8];
        for i in 0..8 {
            for j in 0..8 {
                if i / 2 == j / 2 {
                    pairs_only[i][j] = true;
                }
            }
        }
        let d_pairs =
            P2pDomainTopology::from_can_access(&devs8, pairs_only.clone(), 4, None).unwrap();
        assert_eq!(d_pairs.pix_group_size, 2);
        assert_eq!(d_pairs.switchtec_pair_size, 2);
        assert_eq!(d_pairs.node_group_count, 2);
        assert!(d_pairs.dual_root_complex);
        assert!(d_pairs.intra_pix_all_connected);
        assert!(!d_pairs.dcp_intra_pix);

        // Unsupported override (4 on pairs-only matrix) safely falls back to 2.
        let d_bad_ov =
            P2pDomainTopology::from_can_access(&devs8, pairs_only, 4, Some(4)).unwrap();
        assert_eq!(d_bad_ov.pix_group_size, 2);

        // Full mesh with explicit override 2 keeps dual-RC node_group_id=rank/4.
        let full8 = vec![vec![true; 8]; 8];
        let d_ov2 = P2pDomainTopology::from_can_access(&devs8, full8, 4, Some(2)).unwrap();
        assert_eq!(d_ov2.pix_group_size, 2);
        assert_eq!(d_ov2.node_group_count, 2);
        assert_eq!(d_ov2.pix_group_id(2), Some(1));
        assert_eq!(d_ov2.node_group_id(2), Some(0));
        assert_eq!(d_ov2.pix_group_id(4), Some(2));
        assert_eq!(d_ov2.node_group_id(4), Some(1));

        // DP=2 island 1 ([4,5,6,7]) preserves 4-GPU pix_group_size=2 and physical RC hint=1.
        let full4 = vec![vec![true; 4]; 4];
        let d_isl1 =
            P2pDomainTopology::from_can_access(&[4, 5, 6, 7], full4, 2, None).unwrap();
        assert_eq!(d_isl1.pix_group_size, 2);
        assert_eq!(d_isl1.node_group_count, 1);
        assert!(!d_isl1.dual_root_complex);
        assert!(d_isl1.dcp_intra_pix);
        assert_eq!(d_isl1.ranks[0].node_group_id, 0);
        assert_eq!(d_isl1.ranks[0].physical_node_group_id, 1);
    }

    #[test]
    fn engine_topology_plan_validates_8gpu_without_physical_gpus_and_4gpu_compat() {
        // Zero-GPU validation for DP=2 x (TP4+EP4+DCP2).
        let cfg_dp2 = Sm75Config {
            arch: ModelArch::Qwen4Moe35BA3B,
            quant: QuantScheme::Nvfp4Mixed,
            kv_dtype: KvCacheDType::Nvfp4,
            topology: ParallelTopology::auto_for_gpus(8, ModelArch::Qwen4Moe35BA3B, true),
            ..Default::default()
        };
        let p_dp2 = EngineTopologyPlan::from_config(&cfg_dp2).unwrap();
        assert_eq!(p_dp2.world_size, 8);
        assert_eq!(p_dp2.num_islands, 2);
        assert_eq!(p_dp2.island_plans[0].device_ids, vec![0, 1, 2, 3]);
        assert_eq!(p_dp2.island_plans[0].root_complex_ids, vec![0]);
        assert_eq!(p_dp2.island_plans[1].device_ids, vec![4, 5, 6, 7]);
        assert_eq!(p_dp2.island_plans[1].root_complex_ids, vec![1]);
        assert_eq!(p_dp2.aggregate_gpu_kv_tokens, p_dp2.total_gpu_kv_tokens_per_island * 2);
        assert!(p_dp2.all_islands_disjoint());
        assert!(p_dp2.estimated_kv_bytes_per_rank > 0);
        assert!(p_dp2.qsa_block_m_full);
        assert_eq!(p_dp2.local_experts_per_rank, 64);

        // Zero-GPU validation for TP8+EP8+DCP4.
        let cfg_tp8 = Sm75Config {
            arch: ModelArch::Qwen4Moe35BA3B,
            quant: QuantScheme::Nvfp4Mixed,
            kv_dtype: KvCacheDType::Nvfp4,
            topology: ParallelTopology {
                tp: 8,
                ep: 8,
                dcp: 4,
                dp: 1,
            },
            ..Default::default()
        };
        let p_tp8 = EngineTopologyPlan::from_config(&cfg_tp8).unwrap();
        assert_eq!(p_tp8.world_size, 8);
        assert_eq!(p_tp8.num_islands, 1);
        assert_eq!(p_tp8.island_plans[0].device_ids, vec![0, 1, 2, 3, 4, 5, 6, 7]);
        assert_eq!(p_tp8.island_plans[0].root_complex_ids, vec![0, 1]);
        assert_eq!(p_tp8.local_experts_per_rank, 32);
        assert_eq!(p_tp8.dcp_qsa_packed_m, 8);
        assert!(p_tp8.qsa_block_m_full);

        // 4-GPU backward compatibility check.
        let cfg_4 = Sm75Config {
            arch: ModelArch::Qwen4Moe35BA3B,
            quant: QuantScheme::Nvfp4Mixed,
            kv_dtype: KvCacheDType::Fp8,
            topology: ParallelTopology::auto_for_gpus(4, ModelArch::Qwen4Moe35BA3B, false),
            ..Default::default()
        };
        let p_4 = EngineTopologyPlan::from_config(&cfg_4).unwrap();
        assert_eq!(p_4.world_size, 4);
        assert_eq!(p_4.expected_pix_group_size, 2);
        assert!(!p_4.dual_root_complex);

        // Invalid dp=0 rejected.
        let cfg_bad_dp = Sm75Config {
            topology: ParallelTopology {
                tp: 4,
                ep: 4,
                dcp: 2,
                dp: 0,
            },
            ..Default::default()
        };
        assert!(EngineTopologyPlan::from_config(&cfg_bad_dp).is_err());

        // Invalid ep=8 on tp=4 rejected for MoE.
        let cfg_bad_ep = Sm75Config {
            arch: ModelArch::Qwen4Moe35BA3B,
            topology: ParallelTopology {
                tp: 4,
                ep: 8,
                dcp: 2,
                dp: 2,
            },
            ..Default::default()
        };
        assert!(EngineTopologyPlan::from_config(&cfg_bad_ep).is_err());
    }

    #[tokio::test]
    async fn dp2_engine_overload_kv_watermark_unhealthy_failover_and_prefix_probe() {
        let rt = CudaRuntime::new_mock(8, DEFAULT_MOCK_T10_MEM_BYTES);
        let cfg = Sm75Config {
            arch: ModelArch::Qwen4Moe35BA3B,
            quant: QuantScheme::Nvfp4Mixed,
            kv_dtype: KvCacheDType::Nvfp4,
            max_model_len: -1,
            max_num_seqs: 4,
            topology: ParallelTopology::auto_for_gpus(8, ModelArch::Qwen4Moe35BA3B, true),
            ..Default::default()
        };
        let engine = Sm75Engine::start(cfg, rt).unwrap();
        assert_eq!(engine.healthy_island_count(), 2);
        assert_eq!(engine.island_topology(0).unwrap().pix_group_size, 2);
        assert_eq!(engine.island_topology(1).unwrap().pix_group_size, 2);
        assert_eq!(
            engine.island_topology(1).unwrap().ranks[0].physical_node_group_id,
            1
        );

        let sys: Vec<u32> = (1..=128).collect();
        let mut req1 = sys.clone();
        req1.extend(500..532);
        let mut req2 = sys.clone();
        req2.extend(600..632);

        let sampling = SamplingParams {
            temperature: 0.0,
            max_tokens: 2,
            ..Default::default()
        };

        let mut rx1 = engine
            .submit_request("ov-1".to_string(), req1.clone(), sampling.clone(), None)
            .unwrap();
        let home = engine.last_route_decision().unwrap().island_id;
        let peer = 1 - home;
        while let Some(d) = rx1.recv().await {
            if d.finished {
                break;
            }
        }

        // Probe reports 4 contiguous logical blocks (128 tokens @ DCP=2) cached on home island.
        let probe = engine.probe_prefix_hits(&req2, &[]);
        assert_eq!(probe[home], 4);
        assert_eq!(probe[peer], 0);

        // Simulate KV watermark saturation on home island -> next request overflows to peer!
        engine.update_island_telemetry(home, 0, 0, 0.96);
        engine.update_island_telemetry(peer, 0, 0, 0.15);
        let mut rx2 = engine
            .submit_request("ov-2".to_string(), req2.clone(), sampling.clone(), None)
            .unwrap();
        let d2 = engine.last_route_decision().unwrap();
        assert_eq!(d2.island_id, peer);
        assert_eq!(d2.reason, RouteReason::KvWatermarkOverflow);
        assert!(d2.load_balanced_override);
        assert!(d2.kv_overload_override);
        while let Some(d) = rx2.recv().await {
            if d.finished {
                break;
            }
        }

        // Mark home island unhealthy -> req1 (best prefix 9 on home vs 8 on peer) fails over to peer!
        engine.update_island_telemetry(home, 0, 0, 0.05);
        assert!(engine.set_island_healthy(home, false));
        let mut rx3 = engine
            .submit_request("ov-3".to_string(), req1, sampling.clone(), None)
            .unwrap();
        let d3 = engine.last_route_decision().unwrap();
        assert_eq!(d3.island_id, peer);
        assert_eq!(d3.reason, RouteReason::UnhealthyFailover);
        assert!(d3.load_balanced_override);
        assert_eq!(engine.healthy_island_count(), 1);
        while let Some(d) = rx3.recv().await {
            if d.finished {
                break;
            }
        }

        // Inspect R2-06 status snapshots.
        let statuses = engine.island_statuses();
        assert_eq!(statuses.len(), 2);
        assert_eq!(statuses[0].device_ids, vec![0, 1, 2, 3]);
        assert_eq!(statuses[0].root_complex_ids, vec![0]);
        assert_eq!(statuses[1].device_ids, vec![4, 5, 6, 7]);
        assert_eq!(statuses[1].root_complex_ids, vec![1]);
        assert!(!statuses[home].healthy);
        assert!(statuses[peer].healthy);
        assert_eq!(engine.router_snapshot().total_routed_requests, 3);

        // Marking ALL islands unhealthy causes clean rejection on submit.
        assert!(engine.set_island_healthy(peer, false));
        assert!(engine
            .submit_request("ov-fail".to_string(), req2, sampling, None)
            .is_err());

        engine.shutdown();
    }

    #[test]
    fn engine_topology_plan_muse_glimmer_tp1_tp2_tp4_tp8_and_dp2tp2() {
        // TP1 on 16 GiB T10 cannot fit Muse-Glimmer-1.5-30B-NVFP4 (~15.5 GB text + 1.15 GiB overhead).
        let cfg_tp1 = Sm75Config {
            arch: ModelArch::MuseGlimmer15_30B,
            quant: QuantScheme::Nvfp4Mixed,
            kv_dtype: KvCacheDType::Fp8,
            topology: ParallelTopology::auto_for_gpus(1, ModelArch::MuseGlimmer15_30B, false),
            ..Default::default()
        };
        assert!(EngineTopologyPlan::from_config(&cfg_tp1).is_err());

        for (tp, dp, exp_kv_local, exp_rep, exp_dual_rc) in [
            (2u32, 1u32, 1u32, 1u32, false),
            (4, 1, 1, 2, false),
            (8, 1, 1, 4, true),
            (2, 2, 1, 1, false),
        ] {
            let cfg = Sm75Config {
                arch: ModelArch::MuseGlimmer15_30B,
                quant: QuantScheme::Nvfp4Mixed,
                kv_dtype: KvCacheDType::Fp8,
                max_model_len: 1_048_576,
                topology: ParallelTopology {
                    tp,
                    ep: 1,
                    dcp: 1,
                    dp,
                },
                ..Default::default()
            };
            let plan = EngineTopologyPlan::from_config(&cfg).unwrap();
            assert_eq!(plan.tp, tp);
            assert_eq!(plan.dp, dp);
            assert_eq!(plan.effective_ep, 1);
            assert_eq!(plan.local_experts_per_rank, 0);
            assert_eq!(plan.kv_heads_per_rank, exp_kv_local);
            assert_eq!(plan.kv_replication_factor, exp_rep);
            assert_eq!(plan.dual_root_complex, exp_dual_rc);
            assert!(plan.all_islands_disjoint());
            assert!(
                plan.total_gpu_kv_tokens_per_island >= 1_048_576,
                "expected 1M+ KV tokens per island for TP={tp} DP={dp}, got {}",
                plan.total_gpu_kv_tokens_per_island
            );
        }
    }
}
