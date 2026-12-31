//! Decoupled 4-pool GPU KV cache allocator, exact `-1` auto-max capacity calculator,
//! unified Radix Prefix Tree (GDS + Leaf-Last + GDN checkpoints + DFlash window lookup),
//! and `/dev/shm`-free 16 GiB pinned CPU KV offload store.

pub mod admission;
pub mod capacity;
pub mod disk_v5;
pub mod disk_v5_coord;
pub mod l2_pool;
pub mod manager;
pub mod mm_key;
pub mod offload;
pub mod pools;
pub mod radix;
pub mod ssd_tier;
pub mod state_tier;

pub use admission::{
    AdmissionPolicy, AdmissionStats, TinyLfuAdmissionFilter, DEFAULT_TINYLFU_RESET_THRESHOLD,
    TINYLFU_COUNTERS_PER_ROW, TINYLFU_SKETCH_BYTES, TINYLFU_SKETCH_ROWS,
};

pub use capacity::{
    compute_auto_capacity, compute_muse_swa_ckpt_gpu_slots_for_budget,
    estimate_available_kv_bytes_per_rank, resolve_muse_swa_ckpt_max_slots,
    resolve_muse_swa_ckpt_max_slots_from_str, KvCapacityPlan, KvPoolLayout,
    DEFAULT_MUSE_SWA_CKPT_MAX_SLOTS, DEFAULT_PAGE_SIZE, MAX_MUSE_SWA_CKPT_SLOTS,
    VLLM_UNIFORM_QSA_INDEXER_PAGE_FP16, VLLM_UNIFORM_QSA_INDEXER_PAGE_NVFP4_FP8,
};
pub use disk_v5::{
    crc32c_hw, crc32c_soft, sha256_hex, AlignedBuf, BlobReadRequest, BlobRef, CommitOutcome,
    DiskCheckpointManifest, HybridTierPayloadManifest, ModelPayloadManifest,
    MuseGlimmerPayloadManifest, OwnedBlobRead, Qwen4PayloadManifest, StreamBatchTelemetry,
    V5CheckpointRow, V5DiskPrefixStore, V5Pin, V5StoreProfile, V5StreamSession, K_BLOCK,
    K_CHUNK_MAGIC, K_FORMAT_TEXT, K_FORMAT_VERSION, K_HEADER_BYTES, K_HEADER_MAGIC, K_SLOT_BASE,
};
pub use disk_v5_coord::{
    default_ssd_staging_budget_bytes, may_consume, AdmitOutcome, BudgetLedger, ChunkPayload,
    D2Stream, D2StreamStats, DedupRegistration, DedupRegistry, HashPackPool, HashedChunk,
    PinnedSlotPool, SsdKvMetrics, SsdKvMetricsSnapshot, Terminal, TicketId, TicketState,
    V5WriteCoordinator, DEFAULT_BASE_WINDOW_BYTES, DEFAULT_DEFER_WAIT_MS, DEFAULT_HASH_WORKERS,
    DEFAULT_LATENCY_HIGH_WATERMARK_US_PER_MIB, DEFAULT_MAX_SUBMIT_DEFERS,
    DEFAULT_MAX_TERMINAL_RECORDS, DEFAULT_PINNED_SLOTS, DEFAULT_SLOT_BYTES,
};
pub use l2_pool::{
    round_up_4k, ClassAReservation, HostL2Budget, L2HostPoolConfig, L2HostSlabPool, L2KvBlockKey,
    L2KvBlockLease, L2PoolStatsSnapshot, L2SlabClass, L2StagingLease, L2StateKey, L2StateKind,
    StateLeaseGuard, StateReservation, L2_POOL_CHUNK_BYTES,
};
pub use manager::{KvCacheManager, PrefixRestoreResult};
pub use mm_key::{
    build_mm_block_extra_keys_v2, compute_block_hashes_v2, mm_extra_keys_to_block_salts,
    spans_from_vision_positions, KvIdentityFingerprint, MediaKind, MmBlockExtraKey, MmMediaSpan,
    MEDIA_HASH_VERSION_V2,
};
pub use offload::{
    build_replica_group_offload_stores, BatchDmaResult, CpuKvOffloadStore, CpuOffloadSlotRef,
    CpuOffloadStats, KvBlockTransferOp, KvOffloadBatchEntry, KvOffloadBatchItem, KvReplicaGroup,
    KvRestoreBatchItem, KvTransferDirection, OFFLOAD_LAZY_CHUNK_BYTES, OFFLOAD_QOS_STREAMS,
};
pub use pools::{
    is_swa_ring_snapshot_exact_for_offset, periodic_reserve_quota, BlockId, DecoupledKvAllocator,
    KvBlockDeviceSlice, Pool3BlockCheckpoint, Pool3CheckpointKey, Pool3CheckpointOp,
    Pool3CheckpointStore, Pool3LayerCheckpoint, Pool3StateKind, Pool3WindowMatch,
    SwaCheckpointOp, SwaCheckpointPool, SwaCheckpointRecord, DEFAULT_SESSION_SOFT_PROTECT_TURNS,
    POOL3_PERIODIC_RESERVE_DENOMINATOR, POOL3_PERIODIC_RESERVE_MIN_CAPACITY,
    POOL3_PERIODIC_RESERVE_NUMERATOR,
};
pub use radix::{
    compute_block_hashes, compute_next_block_hash, BlockHash, DFlashWindowMatch, EvictedBlock,
    PrefillCostModel, PrefixMatch, PrefixNodeRole, RadixNode, RadixPrefixCache,
    DEFAULT_LEAF_IDLE_SECONDS, DEFAULT_PREFILL_COST_PER_TOKEN,
    DEFAULT_PREFILL_COST_PER_TOKEN_PER_100K,
};
pub use ssd_tier::{
    coalesce_contiguous_valid_block_runs, v5_rank_scoped_keys, validate_v5_manifest_for_layout,
    KvTierLayout, RestoredSsdCheckpoint, StagedV5ExportPayloads, V5SsdTierAdapter,
    V5_SUPER_BLOB_BLOCKS,
};
pub use state_tier::{
    compute_host_state_budget_bytes, default_host_state_budget_bytes, os_reserve_bytes,
    DemoteL1Result, HostStateSlab, PremixStateTierManager, StateBackingTier, StateL2DemoteOp,
    StateL2EvictOutcome, StateL2PromoteOp, StateTierEntry, StateTierIndex,
    HOST_STATE_SLAB_MAX_CHUNK_BYTES, OS_RAM_RESERVE_MAX_BYTES, OS_RAM_RESERVE_MIN_BYTES,
    PLE_RAM_RESERVE_BYTES,
};

#[cfg(test)]
mod tests {
    use super::*;
    use sm75_core::{
        KvCacheDType, ModelArch, ParallelTopology, QuantScheme, Sm75Config, SpecMode,
    };
    use sm75_cuda::{CudaRuntime, DEFAULT_MOCK_T10_MEM_BYTES};

    #[test]
    fn decoupled_4_pool_reclaims_at_least_1_4_gib_on_qwen4_4xt10_nvfp4_and_fp8() {
        let t10_mem = 16u64 * 1024 * 1024 * 1024;
        let gib = 1024.0 * 1024.0 * 1024.0;

        for (quant, kv_dtype) in [
            (QuantScheme::Nvfp4Mixed, KvCacheDType::Nvfp4),
            (QuantScheme::Fp8, KvCacheDType::Fp8),
        ] {
            let mut cfg = Sm75Config {
                arch: ModelArch::Qwen4Moe35BA3B,
                quant,
                kv_dtype,
                max_model_len: -1,
                topology: ParallelTopology::auto_for_gpus(4, ModelArch::Qwen4Moe35BA3B, false),
                ..Default::default()
            };
            cfg.normalize_and_validate().unwrap();

            let avail = estimate_available_kv_bytes_per_rank(&cfg, t10_mem);
            let plan = compute_auto_capacity(&cfg, avail, DEFAULT_PAGE_SIZE).unwrap();

            // Verify QSA Indexer compressed-4 page size at DCP2 is exact 2 KiB/layer (4 * 2 * 128 * 2 B).
            assert_eq!(plan.layout.indexer_layer_page_bytes, 2 * 1024);
            assert!(plan.pool2_blocks == plan.pool1_blocks && plan.pool2_blocks > 0);

            let reclaimed_gib = (plan.stats.padding_reclaimed_bytes_per_rank as f64) / gib;
            assert!(
                reclaimed_gib >= 1.4,
                "expected >= 1.4 GiB/GPU reclaimed on Qwen4 4xT10 ({quant:?}/{kv_dtype:?}), got {reclaimed_gib:.3} GiB"
            );

            let lines = plan.stats.vllm_compat_startup_lines();
            assert_eq!(lines.len(), 3);
            assert!(lines[0].starts_with("Available KV cache memory:"));
            assert!(lines[1].starts_with("GPU KV cache size:"));
            assert!(lines[2].starts_with("Maximum concurrency for"));
        }
    }

    #[test]
    fn auto_max_minus_one_works_uniformly_across_all_4_spec_modes() {
        let t10_mem = 16u64 * 1024 * 1024 * 1024;
        let modes = [
            SpecMode::Off,
            SpecMode::Mtp { num_spec_tokens: 4 },
            SpecMode::DFlash2 {
                draft_model_path: "/models/dflash2".to_string(),
                num_spec_tokens: 7,
                block_size: 8,
            },
            SpecMode::DSpark {
                draft_model_path: "/models/dspark".to_string(),
                num_spec_tokens: 7,
                block_size: 7,
                confidence_alpha: 1.0,
                markov_rank: 256,
            },
        ];

        let mut capacities = Vec::new();
        for mode in modes {
            let mut cfg = Sm75Config {
                max_model_len: -1,
                spec_mode: mode.clone(),
                ..Default::default()
            };
            cfg.normalize_and_validate().unwrap();
            let avail = estimate_available_kv_bytes_per_rank(&cfg, t10_mem);
            let plan = compute_auto_capacity(&cfg, avail, DEFAULT_PAGE_SIZE).unwrap();
            assert!(plan.pool1_blocks > 1000);
            assert!(plan.stats.effective_max_model_len >= 65_536);
            assert!(plan.stats.max_concurrency_ratio >= 1.0);
            if !matches!(mode, SpecMode::Off) {
                assert!(plan.pool4_draft_ring_bytes > 0);
            }
            capacities.push(plan.pool1_blocks);
        }
        // DFlash2/DSpark reserve draft KV ring in Pool 4, leaving slightly fewer main blocks than Off.
        assert!(capacities[0] >= capacities[2]);
        assert!(capacities[0] >= capacities[3]);
    }

    #[test]
    fn gds_leaf_last_evicts_leaves_before_shared_interior_nodes() {
        let mut radix = RadixPrefixCache::new();
        // Shared root (A) -> Shared interior (B) -> Branch 1 leaf (C1, cheap) & Branch 2 leaf (C2, expensive + ckpt).
        let h_a = compute_block_hashes(&[1; 16], 16, &[])[0];
        let chain1 = compute_block_hashes(&[[1u32; 16], [2u32; 16], [3u32; 16]].concat(), 16, &[]);
        let chain2 = compute_block_hashes(&[[1u32; 16], [2u32; 16], [4u32; 16]].concat(), 16, &[]);
        assert_eq!(chain1[0], h_a);
        assert_eq!(chain1[1], chain2[1]); // shared interior node B
        assert_ne!(chain1[2], chain2[2]); // distinct leaves C1, C2

        radix.insert_or_touch(None, chain1[0], 0, 1.0, None);
        radix.insert_or_touch(Some(chain1[0]), chain1[1], 1, 1.0, None);
        radix.insert_or_touch(Some(chain1[1]), chain1[2], 2, 1.0, None); // cheap leaf C1
        radix.insert_or_touch(Some(chain2[1]), chain2[2], 3, 10.0, Some(0)); // expensive leaf C2 w/ ckpt

        // Verify multimodal salt changes block hashes even for identical token IDs.
        let mm_hash = [0xABu8; 32];
        let mm_chain = compute_block_hashes(&[1; 16], 16, &[mm_hash]);
        assert_ne!(mm_chain[0], h_a);

        // Verify DFlash window lookup finds the GPU blocks of chain2.
        let win = radix.dflash_window_lookup(&chain2, 2);
        assert_eq!(win.hit_blocks, 2);
        assert_eq!(win.gpu_block_ids, vec![1, 3]);

        // Eviction 1: MUST evict cheap leaf C1 (block 2), NOT root A or interior B or expensive leaf C2!
        let ev1 = radix.evict_one_gpu_block().unwrap();
        assert_eq!(ev1.hash, chain1[2]);
        assert_eq!(ev1.block_id, 2);

        // Eviction 2: MUST evict remaining leaf C2 (block 3), still preserving shared interior B!
        let ev2 = radix.evict_one_gpu_block().unwrap();
        assert_eq!(ev2.hash, chain2[2]);
        assert_eq!(ev2.block_id, 3);
        assert_eq!(ev2.checkpoint_slot, Some(0));

        // Eviction 3: Now that ALL children of B are evicted, interior B becomes a leaf and evicts before root A!
        let ev3 = radix.evict_one_gpu_block().unwrap();
        assert_eq!(ev3.hash, chain1[1]);
        assert_eq!(ev3.block_id, 1);

        // Eviction 4: Finally root A evicts.
        let ev4 = radix.evict_one_gpu_block().unwrap();
        assert_eq!(ev4.hash, chain1[0]);
        assert_eq!(ev4.block_id, 0);
        assert!(radix.evict_one_gpu_block().is_none());
    }

    #[test]
    fn cpu_kv_offload_save_evict_restore_cycle_updates_metrics_and_payload() {
        let rt = CudaRuntime::new_mock(1, DEFAULT_MOCK_T10_MEM_BYTES);
        // Build a compact GPU KV plan with 4 blocks (Qwen4 layout, small synthetic budget so GPU fills fast).
        let cfg = Sm75Config {
            arch: ModelArch::Qwen4Moe35BA3B,
            quant: QuantScheme::Nvfp4Mixed,
            kv_dtype: KvCacheDType::Nvfp4,
            max_num_seqs: 1,
            max_model_len: -1,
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
        // Budget enough for 1 GDN seq slot + 4 KV blocks.
        let tiny_budget = layout.gdn_slot_bytes_per_rank + layout.ple_slot_bytes_per_rank + page_bytes * 4;
        let plan = compute_auto_capacity(&cfg, tiny_budget, DEFAULT_PAGE_SIZE).unwrap();
        assert_eq!(plan.pool1_blocks, 4);

        let offload = CpuKvOffloadStore::new(&rt, (page_bytes as usize) * 8, page_bytes as usize).unwrap();
        let mut mgr = KvCacheManager::new_with_gpu_backing(&rt, plan, Some(offload)).unwrap();

        // Populate 2 prefix blocks for Request A with unique payload bytes.
        let tokens_a: Vec<u32> = (1..=32).collect();
        let hashes_a = compute_block_hashes(&tokens_a, DEFAULT_PAGE_SIZE, &[]);
        assert_eq!(hashes_a.len(), 2);

        let b0 = mgr.allocate_block_with_eviction().unwrap();
        let b1 = mgr.allocate_block_with_eviction().unwrap();
        let payload0 = vec![0x5Au8; page_bytes as usize];
        let payload1 = vec![0xA5u8; page_bytes as usize];
        mgr.allocator_mut().write_kv_block_payload(b0, &payload0).unwrap();
        mgr.allocator_mut().write_kv_block_payload(b1, &payload1).unwrap();
        mgr.register_computed_blocks(&hashes_a, &[b0, b1], 0, 1.0, None);
        // Request A finishes -> unpin blocks so they can be evicted under pressure.
        mgr.release_sequence_blocks(&hashes_a, &[b0, b1]);

        // Request B allocates 4 new blocks, forcing BOTH blocks of Request A to evict -> CPU KV offload!
        let tokens_b: Vec<u32> = (100..164).collect();
        let hashes_b = compute_block_hashes(&tokens_b, DEFAULT_PAGE_SIZE, &[]);
        let mut b_ids = Vec::new();
        for _ in 0..4 {
            b_ids.push(mgr.allocate_block_with_eviction().unwrap());
        }
        mgr.register_computed_blocks(&hashes_b, &b_ids, 0, 1.0, None);

        let stats_after_save = mgr.stats();
        assert_eq!(stats_after_save.gpu_to_cpu_bytes, page_bytes * 2);
        assert_eq!(stats_after_save.cpu_to_gpu_bytes, 0);
        assert!(mgr.offload().unwrap().contains(hashes_a[0]));
        assert!(mgr.offload().unwrap().contains(hashes_a[1]));

        // Release Request B so Request C (same prefix as A!) can restore A's blocks from CPU -> GPU!
        mgr.release_sequence_blocks(&hashes_b, &b_ids);
        let restored = mgr.match_and_restore_prefix(&hashes_a).unwrap();
        assert_eq!(restored.gpu_hit_blocks, 0);
        assert_eq!(restored.cpu_restored_blocks, 2);
        assert_eq!(restored.block_ids.len(), 2);

        // Verify byte-exact restored KV payload in GPU memory!
        let mut check0 = vec![0u8; page_bytes as usize];
        let mut check1 = vec![0u8; page_bytes as usize];
        mgr.allocator()
            .read_kv_block_payload(restored.block_ids[0], &mut check0)
            .unwrap();
        mgr.allocator()
            .read_kv_block_payload(restored.block_ids[1], &mut check1)
            .unwrap();
        assert_eq!(check0, payload0);
        assert_eq!(check1, payload1);

        let stats_after_restore = mgr.stats();
        assert_eq!(stats_after_restore.cpu_to_gpu_bytes, page_bytes * 2);
        assert!(stats_after_restore.gpu_to_cpu_bytes >= page_bytes * 2);
    }

    #[test]
    fn incremental_block_hash_matches_full_compute_bit_for_bit() {
        let tokens: Vec<u32> = (0..1031).map(|i| (i * 131 + 17) as u32).collect();
        let mm_salts: [&[[u8; 32]]; 2] = [&[], &[[0x11u8; 32], [0x22u8; 32]]];

        for page_size in [16u32, 32u32] {
            let ps = page_size as usize;
            for mm in mm_salts {
                let full = compute_block_hashes(&tokens, page_size, mm);
                let mut inc = Vec::with_capacity(full.len());
                for blk in 0..(tokens.len() / ps) {
                    let parent = inc.last().copied();
                    let salt = if parent.is_none() { mm } else { &[] };
                    let h = compute_next_block_hash(parent, &tokens[blk * ps..(blk + 1) * ps], salt);
                    inc.push(h);
                }
                assert_eq!(inc, full);

                // Even if caller passes `mm` unconditionally on every block, `compute_next_block_hash`
                // only hashes the salt when `parent.is_none()`.
                let mut inc_uncond = Vec::with_capacity(full.len());
                for blk in 0..(tokens.len() / ps) {
                    let parent = inc_uncond.last().copied();
                    let h = compute_next_block_hash(parent, &tokens[blk * ps..(blk + 1) * ps], mm);
                    inc_uncond.push(h);
                }
                assert_eq!(inc_uncond, full);
            }
        }
    }

    #[test]
    fn pool3_atomic_gdn_ple_checkpoints_write_hit_window_lookup_and_cleanup() {
        let rt = CudaRuntime::new_mock(1, DEFAULT_MOCK_T10_MEM_BYTES);
        let mut cfg = Sm75Config {
            arch: ModelArch::Qwen4Moe35BA3B,
            quant: QuantScheme::Nvfp4Mixed,
            kv_dtype: KvCacheDType::Fp8,
            max_num_seqs: 2,
            max_model_len: -1,
            topology: ParallelTopology::auto_for_gpus(4, ModelArch::Qwen4Moe35BA3B, false),
            ..Default::default()
        };
        cfg.normalize_and_validate().unwrap();
        let layout = KvPoolLayout::compute(&cfg, DEFAULT_PAGE_SIZE);
        assert_eq!(layout.num_gdn_layers, 30);
        assert_eq!(layout.gdn_layer_indices.len(), 30);
        assert_eq!(layout.ple_layer_indices, vec![1]);

        let avail = estimate_available_kv_bytes_per_rank(&cfg, 16u64 * 1024 * 1024 * 1024);
        let plan = compute_auto_capacity(&cfg, avail, DEFAULT_PAGE_SIZE).unwrap();
        let ckpt_cap = plan.pool3_ckpt_slots as usize;
        assert!(ckpt_cap >= 4);

        let mut mgr = KvCacheManager::new(plan, None);
        let logical_ps = mgr.logical_page_size();
        assert_eq!(logical_ps, DEFAULT_PAGE_SIZE * 2);
        let tokens: Vec<u32> = (1..=(logical_ps * 4)).collect();
        let hashes = compute_block_hashes(&tokens, logical_ps, &[]);
        assert_eq!(hashes.len(), 4);
        let mut bids = Vec::new();
        for _ in 0..4 {
            bids.push(mgr.allocate_block_with_eviction().unwrap());
        }
        mgr.register_computed_blocks(&hashes, &bids, 0, 1.0, None);

        // 1. Atomic 2-phase write: staged layers MUST remain invisible until commit!
        let target_hash = hashes[3];
        let target_off = logical_ps * 4;
        mgr.pool3_mut()
            .begin_atomic_checkpoint(target_hash, 0, target_off, 3);
        mgr.pool3_mut()
            .stage_layer_state(
                target_hash,
                0,
                Pool3StateKind::GdnSsmAndConv,
                16,
                8,
                Some(vec![0x11u8; 16]),
                Some(vec![0x22u8; 8]),
            )
            .unwrap();
        assert!(!mgr.pool3().contains_block(target_hash));
        assert!(mgr.restore_pool3_layer_checkpoint(target_hash, 0).is_none());
        // Aborting cleans staged entries with zero visibility.
        assert_eq!(mgr.pool3_mut().abort_atomic_checkpoint(target_hash), Some(0));
        assert_eq!(mgr.pool3().staged_count(), 0);
        assert!(!mgr.pool3().contains_block(target_hash));

        // 2. Single-call atomic save of GDN layer 0 + GDN layer 2 + PLE layer 1 keyed by (block_hash, layer_idx).
        let gdn0_ssm = vec![0xA1u8; 32];
        let gdn0_conv = vec![0xB2u8; 16];
        let ple1_conv = vec![0xC3u8; 24];
        let layers = vec![
            Pool3LayerCheckpoint {
                block_hash: target_hash,
                layer_idx: 0,
                kind: Pool3StateKind::GdnSsmAndConv,
                ckpt_slot: -1,
                token_offset: target_off,
                ssm_bytes: gdn0_ssm.len(),
                conv_bytes: gdn0_conv.len(),
                ssm_payload: Some(gdn0_ssm.clone()),
                conv_payload: Some(gdn0_conv.clone()),
            },
            Pool3LayerCheckpoint {
                block_hash: target_hash,
                layer_idx: 2,
                kind: Pool3StateKind::GdnSsmAndConv,
                ckpt_slot: -1,
                token_offset: target_off,
                ssm_bytes: 32,
                conv_bytes: 16,
                ssm_payload: Some(vec![0xD4u8; 32]),
                conv_payload: Some(vec![0xE5u8; 16]),
            },
            Pool3LayerCheckpoint {
                block_hash: target_hash,
                layer_idx: 1,
                kind: Pool3StateKind::PleConv,
                ckpt_slot: -1,
                token_offset: target_off,
                ssm_bytes: 0,
                conv_bytes: ple1_conv.len(),
                ssm_payload: None,
                conv_payload: Some(ple1_conv.clone()),
            },
        ];
        let manifest = mgr
            .save_pool3_layer_checkpoints_atomic(target_hash, 3, layers)
            .unwrap()
            .expect("expected GPU Pool3 checkpoint slot");
        assert!(manifest.ckpt_slot >= 0);
        assert_eq!(manifest.gdn_layer_indices, vec![0, 2]);
        assert_eq!(manifest.ple_layer_indices, vec![1]);

        // Verify exact (block_hash, layer_idx) lookup for both GDN and PLE layers!
        let rec_gdn0 = mgr.restore_pool3_layer_checkpoint(target_hash, 0).unwrap();
        assert_eq!(rec_gdn0.kind, Pool3StateKind::GdnSsmAndConv);
        assert_eq!(rec_gdn0.ssm_payload.as_deref(), Some(gdn0_ssm.as_slice()));
        assert_eq!(rec_gdn0.conv_payload.as_deref(), Some(gdn0_conv.as_slice()));
        let rec_ple1 = mgr.restore_pool3_layer_checkpoint(target_hash, 1).unwrap();
        assert_eq!(rec_ple1.kind, Pool3StateKind::PleConv);
        assert_eq!(rec_ple1.conv_payload.as_deref(), Some(ple1_conv.as_slice()));

        // Verify window index + `_dflash_window_lookup` hits block 3's checkpoint!
        assert_eq!(mgr.pool3().blocks_at_window_index(3), &[target_hash]);
        let p3_win = mgr.dflash_pool3_window_lookup(&hashes, 2);
        assert_eq!(p3_win.window_start_block, 2);
        assert_eq!(p3_win.best_checkpoint_hash, Some(target_hash));
        assert_eq!(p3_win.best_checkpoint_slot, Some(manifest.ckpt_slot));
        assert_eq!(p3_win.best_token_offset, target_off);

        let radix_win = mgr.dflash_window_lookup(&hashes, 2);
        assert_eq!(radix_win.hit_blocks, 2);
        assert_eq!(radix_win.checkpoint_hash, Some(target_hash));
        assert_eq!(radix_win.checkpoint_slot, Some(manifest.ckpt_slot));

        // 3. Release sequence and evict all GPU blocks -> Pool3 entries & slots MUST be cleaned up!
        mgr.release_sequence_blocks(&hashes, &bids);
        let evicted_n = mgr.evict_all_unpinned_gpu_blocks_to_cpu().unwrap();
        assert_eq!(evicted_n, 4);
        assert_eq!(mgr.pool3().block_count(), 0);
        assert_eq!(mgr.pool3().layer_entry_count(), 0);
        assert_eq!(mgr.allocator().free_gdn_ckpt_slot_count(), ckpt_cap);
        assert!(mgr.restore_pool3_layer_checkpoint(target_hash, 0).is_none());
        let _ = rt;
    }

    #[test]
    fn gpu_pressure_evict_to_cpu_and_restore_preserves_data_and_transfer_ops() {
        let rt = CudaRuntime::new_mock(1, DEFAULT_MOCK_T10_MEM_BYTES);
        let cfg = Sm75Config {
            arch: ModelArch::Qwen4Moe35BA3B,
            quant: QuantScheme::Nvfp4Mixed,
            kv_dtype: KvCacheDType::Fp8,
            max_num_seqs: 1,
            max_model_len: -1,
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
        // Budget for 1 GDN seq slot + 1 PLE slot + 3 GPU KV blocks.
        let tiny_budget =
            layout.gdn_slot_bytes_per_rank + layout.ple_slot_bytes_per_rank + page_bytes * 3;
        let plan = compute_auto_capacity(&cfg, tiny_budget, DEFAULT_PAGE_SIZE).unwrap();
        assert_eq!(plan.pool1_blocks, 3);

        let offload =
            CpuKvOffloadStore::new(&rt, (page_bytes as usize) * 6, page_bytes as usize).unwrap();
        let mut mgr = KvCacheManager::new_with_gpu_backing(&rt, plan, Some(offload)).unwrap();

        // Populate 2 prefix blocks for Request A with distinct non-trivial byte patterns.
        let hashes_a = compute_block_hashes(&(10..42).collect::<Vec<u32>>(), DEFAULT_PAGE_SIZE, &[]);
        let a0 = mgr.allocate_block_with_eviction().unwrap();
        let a1 = mgr.allocate_block_with_eviction().unwrap();
        let pat0: Vec<u8> = (0..page_bytes as usize).map(|i| ((i * 7 + 13) & 0xFF) as u8).collect();
        let pat1: Vec<u8> = (0..page_bytes as usize).map(|i| ((i * 11 + 29) & 0xFF) as u8).collect();
        mgr.allocator_mut().write_kv_block_payload(a0, &pat0).unwrap();
        mgr.allocator_mut().write_kv_block_payload(a1, &pat1).unwrap();
        mgr.register_computed_blocks(&hashes_a, &[a0, a1], 0, 1.0, None);
        mgr.release_sequence_blocks(&hashes_a, &[a0, a1]);

        // Request B allocates all 3 GPU blocks -> forces BOTH blocks of A to evict via real D2H DMA!
        let hashes_b = compute_block_hashes(&(100..148).collect::<Vec<u32>>(), DEFAULT_PAGE_SIZE, &[]);
        let mut b_ids = Vec::new();
        for _ in 0..3 {
            b_ids.push(mgr.allocate_block_with_eviction().unwrap());
        }
        mgr.register_computed_blocks(&hashes_b, &b_ids, 0, 1.0, None);
        let evict_ops = mgr.drain_pending_kv_transfers();
        assert_eq!(evict_ops.len(), 2);
        assert!(evict_ops
            .iter()
            .all(|op| op.direction == KvTransferDirection::GpuToCpu && op.data_copied));
        assert_eq!(mgr.stats().gpu_to_cpu_bytes, page_bytes * 2);
        assert_eq!(mgr.stats().cpu_to_gpu_bytes, 0);

        // Request B finishes -> Request C hits A's prefix and restores BOTH blocks via real H2D DMA!
        mgr.release_sequence_blocks(&hashes_b, &b_ids);
        let restored = mgr.match_and_restore_prefix(&hashes_a).unwrap();
        assert_eq!(restored.gpu_hit_blocks, 0);
        assert_eq!(restored.cpu_restored_blocks, 2);
        assert_eq!(restored.restored_transfers.len(), 2);
        assert!(restored
            .restored_transfers
            .iter()
            .all(|op| op.direction == KvTransferDirection::CpuToGpu && op.data_copied));
        assert_eq!(mgr.stats().cpu_to_gpu_bytes, page_bytes * 2);

        let mut verify0 = vec![0u8; page_bytes as usize];
        let mut verify1 = vec![0u8; page_bytes as usize];
        mgr.allocator()
            .read_kv_block_payload(restored.block_ids[0], &mut verify0)
            .unwrap();
        mgr.allocator()
            .read_kv_block_payload(restored.block_ids[1], &mut verify1)
            .unwrap();
        assert_eq!(verify0, pat0);
        assert_eq!(verify1, pat1);
    }

    #[test]
    fn cpu_restore_then_cpu_lru_eviction_never_leaks_gpu_pool3_ckpt_slot() {
        let rt = CudaRuntime::new_mock(1, DEFAULT_MOCK_T10_MEM_BYTES);
        let cfg = Sm75Config {
            arch: ModelArch::Qwen4Moe35BA3B,
            quant: QuantScheme::Nvfp4Mixed,
            kv_dtype: KvCacheDType::Fp8,
            max_num_seqs: 1,
            max_model_len: -1,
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
        // Budget with 1 GDN seq slot + 4 Pool3 ckpt slots + 4 GPU KV blocks.
        let mut plan = compute_auto_capacity(
            &cfg,
            layout.gdn_slot_bytes_per_rank + layout.ple_slot_bytes_per_rank + page_bytes * 4,
            DEFAULT_PAGE_SIZE,
        )
        .unwrap();
        plan.pool3_ckpt_slots = 4;
        plan.pool3_bytes_per_rank =
            ((plan.pool3_seq_slots + plan.pool3_ckpt_slots) as u64) * layout.gdn_slot_bytes_per_rank;
        plan.pool4_ple_slots = plan.pool3_seq_slots + plan.pool3_ckpt_slots;
        plan.pool4_bytes_per_rank =
            (plan.pool4_ple_slots as u64) * layout.ple_slot_bytes_per_rank;
        let ckpt_cap = plan.pool3_ckpt_slots as usize;

        // Tiny 2-slot CPU offload store so subsequent evictions force LRU eviction of block A!
        let offload =
            CpuKvOffloadStore::new(&rt, (page_bytes as usize) * 2, page_bytes as usize).unwrap();
        let mut mgr = KvCacheManager::new_with_gpu_backing(&rt, plan, Some(offload)).unwrap();
        mgr.set_leaf_idle_seconds(None);

        let logical_ps = mgr.logical_page_size();
        // 1. Populate block A with host-backed Pool 3 GDN + PLE payloads (including dual-state layer 1!).
        let hash_a = compute_block_hashes(&(1..=logical_ps).collect::<Vec<u32>>(), logical_ps, &[])[0];
        let bid_a = mgr.allocate_block_with_eviction().unwrap();
        let pat_a = vec![0x3Cu8; page_bytes as usize];
        mgr.allocator_mut().write_kv_block_payload(bid_a, &pat_a).unwrap();
        mgr.register_computed_blocks(&[hash_a], &[bid_a], 0, 1.0, None);
        let layers_a = vec![
            Pool3LayerCheckpoint {
                block_hash: hash_a,
                layer_idx: 1,
                kind: Pool3StateKind::GdnSsmAndConv,
                ckpt_slot: -1,
                token_offset: logical_ps,
                ssm_bytes: 32,
                conv_bytes: 16,
                ssm_payload: Some(vec![0x11u8; 32]),
                conv_payload: Some(vec![0x22u8; 16]),
            },
            Pool3LayerCheckpoint {
                block_hash: hash_a,
                layer_idx: 1,
                kind: Pool3StateKind::PleConv,
                ckpt_slot: -1,
                token_offset: logical_ps,
                ssm_bytes: 0,
                conv_bytes: 24,
                ssm_payload: None,
                conv_payload: Some(vec![0x33u8; 24]),
            },
        ];
        let m_a = mgr
            .save_pool3_layer_checkpoints_atomic(hash_a, 0, layers_a)
            .unwrap()
            .unwrap();
        assert_eq!(mgr.pool3().layer_entry_count(), 2);
        assert!(mgr.pool3().has_host_payload(hash_a));
        assert_eq!(mgr.allocator().free_gdn_ckpt_slot_count(), ckpt_cap - 1);
        mgr.release_sequence_blocks(&[hash_a], &[bid_a]);

        // 2. Allocate 4 other blocks -> forces block A to evict to CPU offload (freeing its GPU ckpt_slot).
        let hashes_b = compute_block_hashes(&(100..164).collect::<Vec<u32>>(), DEFAULT_PAGE_SIZE, &[]);
        let mut b_ids = Vec::new();
        for _ in 0..4 {
            b_ids.push(mgr.allocate_block_with_eviction().unwrap());
        }
        mgr.register_computed_blocks(&hashes_b, &b_ids, 0, 1.0, None);
        assert_eq!(mgr.allocator().free_gdn_ckpt_slot_count(), ckpt_cap);
        assert!(!mgr.pool3().get_block(hash_a).unwrap().gpu_resident);
        assert!(mgr.pool3().get_block(hash_a).unwrap().cpu_offloaded);
        let _ = mgr.drain_pending_pool3_ops();

        // 3. Release B and restore A back to GPU with `require_checkpoint = true`.
        mgr.release_sequence_blocks(&hashes_b, &b_ids);
        let restored = mgr.match_and_restore_prefix_aligned(&[hash_a], true).unwrap();
        assert_eq!(restored.cpu_restored_blocks, 1);
        let restored_slot = restored.best_checkpoint.expect("host-backed Pool3 must restore").1;
        assert_eq!(mgr.allocator().free_gdn_ckpt_slot_count(), ckpt_cap - 1);
        assert!(mgr.pool3().get_block(hash_a).unwrap().gpu_resident);
        let p3_ops = mgr.drain_pending_pool3_ops();
        assert!(p3_ops.iter().any(|op| matches!(
            op,
            Pool3CheckpointOp::Restore {
                block_hash,
                ckpt_slot,
                from_host_payload: true,
                ..
            } if *block_hash == hash_a && *ckpt_slot == restored_slot
        )));

        // 4. While A is STILL pinned & resident on GPU, allocate 3 new blocks (evicting 3 of B's
        //    blocks into the 2-slot CPU store -> forces `old_cpu_hash == hash_a` LRU eviction!).
        let hashes_c = compute_block_hashes(&(300..348).collect::<Vec<u32>>(), DEFAULT_PAGE_SIZE, &[]);
        let mut c_ids = Vec::new();
        for _ in 0..3 {
            c_ids.push(mgr.allocate_block_with_eviction().unwrap());
        }
        mgr.register_computed_blocks(&hashes_c, &c_ids, 0, 1.0, None);

        // CRITICAL: CPU LRU eviction of `hash_a` MUST preserve A's active GPU Pool 3 entry & ckpt_slot!
        let p3_a = mgr
            .pool3()
            .get_block(hash_a)
            .expect("GPU-resident Pool3 manifest must survive CPU LRU eviction");
        assert!(p3_a.gpu_resident);
        assert!(!p3_a.cpu_offloaded);
        assert_eq!(p3_a.ckpt_slot, restored_slot);
        assert_eq!(mgr.radix().get(hash_a).unwrap().checkpoint_slot, Some(restored_slot));
        assert!(!mgr.radix().get(hash_a).unwrap().in_cpu_offload);

        // 5. Release A and C and evict all GPU blocks -> A's GPU ckpt_slot MUST be freed with ZERO leak!
        mgr.release_sequence_blocks(&restored.matched_hashes, &restored.block_ids);
        mgr.release_sequence_blocks(&hashes_c, &c_ids);
        let _ = mgr.evict_all_unpinned_gpu_blocks_to_cpu().unwrap();
        assert_eq!(
            mgr.allocator().free_gdn_ckpt_slot_count(),
            ckpt_cap,
            "all Pool 3 GPU ckpt slots must be reclaimed with zero leak"
        );
        let _ = m_a;
    }

    #[test]
    fn cpu_restore_without_host_pool3_payload_refuses_empty_gpu_ckpt_and_misses_safely() {
        let rt = CudaRuntime::new_mock(1, DEFAULT_MOCK_T10_MEM_BYTES);
        let cfg = Sm75Config {
            arch: ModelArch::Qwen4Moe35BA3B,
            quant: QuantScheme::Nvfp4Mixed,
            kv_dtype: KvCacheDType::Fp8,
            max_num_seqs: 1,
            max_model_len: -1,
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
        let mut plan = compute_auto_capacity(
            &cfg,
            layout.gdn_slot_bytes_per_rank + layout.ple_slot_bytes_per_rank + page_bytes * 3,
            DEFAULT_PAGE_SIZE,
        )
        .unwrap();
        plan.pool3_ckpt_slots = 4;
        let ckpt_cap = plan.pool3_ckpt_slots as usize;

        let offload =
            CpuKvOffloadStore::new(&rt, (page_bytes as usize) * 4, page_bytes as usize).unwrap();
        let mut mgr = KvCacheManager::new(plan, Some(offload));
        mgr.set_leaf_idle_seconds(None);

        // Populate block A with a metadata-only Pool 3 checkpoint (NO host payload!).
        let hash_a = compute_block_hashes(&(1..=16).collect::<Vec<u32>>(), DEFAULT_PAGE_SIZE, &[])[0];
        let bid_a = mgr.allocate_block_with_eviction().unwrap();
        mgr.register_computed_blocks(&[hash_a], &[bid_a], 0, 1.0, None);
        let ckpt = mgr.save_pool3_checkpoint_for_block(1, hash_a, 0, 0, 0).unwrap();
        assert!(ckpt >= 0);
        assert!(!mgr.pool3().has_host_payload(hash_a));
        // Qwen4 layer 1 carries BOTH GDN and PLE entries cleanly without overwriting!
        assert!(mgr
            .pool3()
            .contains_layer_kind(hash_a, 1, Pool3StateKind::GdnSsmAndConv));
        assert!(mgr
            .pool3()
            .contains_layer_kind(hash_a, 1, Pool3StateKind::PleConv));
        assert_eq!(mgr.pool3().layer_entry_count(), 31);
        mgr.release_sequence_blocks(&[hash_a], &[bid_a]);

        // Force A out of GPU -> CPU offload (its GPU ckpt_slot is freed; NO host Pool3 payload exists!).
        let hashes_b = compute_block_hashes(&(100..148).collect::<Vec<u32>>(), DEFAULT_PAGE_SIZE, &[]);
        let mut b_ids = Vec::new();
        for _ in 0..3 {
            b_ids.push(mgr.allocate_block_with_eviction().unwrap());
        }
        mgr.register_computed_blocks(&hashes_b, &b_ids, 0, 1.0, None);
        mgr.release_sequence_blocks(&hashes_b, &b_ids);
        assert_eq!(mgr.allocator().free_gdn_ckpt_slot_count(), ckpt_cap);
        assert!(!mgr.pool3().is_restorable_from_cpu(hash_a));

        // 1. Under `require_checkpoint = true`: MUST return safe miss (0 hits, 0 ckpt slots allocated)!
        let miss = mgr.match_and_restore_prefix_aligned(&[hash_a], true).unwrap();
        assert!(miss.block_ids.is_empty());
        assert!(miss.best_checkpoint.is_none());
        assert_eq!(mgr.allocator().free_gdn_ckpt_slot_count(), ckpt_cap);

        // 2. Under `require_checkpoint = false`: restores KV block WITHOUT fabricating `gpu_resident=true`!
        let kv_only = mgr.match_and_restore_prefix_aligned(&[hash_a], false).unwrap();
        assert_eq!(kv_only.cpu_restored_blocks, 1);
        assert!(kv_only.best_checkpoint.is_none());
        assert!(!mgr.pool3().get_block(hash_a).unwrap().gpu_resident);
        assert_eq!(mgr.allocator().free_gdn_ckpt_slot_count(), ckpt_cap);
    }

    #[test]
    fn offload_commit_validation_single_slot_cpu_and_radix_cpu_gds_priority() {
        let rt = CudaRuntime::new_mock(1, DEFAULT_MOCK_T10_MEM_BYTES);
        let offload = CpuKvOffloadStore::new(&rt, 1024 * 2, 1024).unwrap();
        let h1: BlockHash = 0xDEAD_BEEF_0001;

        // Reserved slot without `commit_saved_slot` is NOT committed and rejects `commit_restored_slot`.
        let (sref, _) = offload.reserve_slot(h1, 512).unwrap();
        assert_eq!(sref.byte_len, 512);
        assert!(!offload.is_committed(h1));
        assert!(offload.commit_restored_slot(h1, 512).is_err());

        // Commit 512 saved bytes -> `commit_restored_slot` enforces `copied_bytes <= rec.payload_len`!
        offload.commit_saved_slot(h1, 512).unwrap();
        assert!(offload.is_committed(h1));
        assert_eq!(offload.gpu_to_cpu_bytes(), 512);
        assert!(offload.commit_restored_slot(h1, 513).is_err());
        assert_eq!(offload.cpu_to_gpu_bytes(), 0);
        assert!(offload.commit_restored_slot(h1, 512).unwrap());
        assert_eq!(offload.cpu_to_gpu_bytes(), 512);

        // External GPU DMA mode NEVER restores uncommitted reserved CPU slots or fabricates bytes!
        let cfg = Sm75Config {
            arch: ModelArch::Qwen4Moe35BA3B,
            quant: QuantScheme::Nvfp4Mixed,
            kv_dtype: KvCacheDType::Fp8,
            max_num_seqs: 1,
            max_model_len: -1,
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
        let plan = compute_auto_capacity(
            &cfg,
            layout.gdn_slot_bytes_per_rank + layout.ple_slot_bytes_per_rank + page_bytes * 2,
            DEFAULT_PAGE_SIZE,
        )
        .unwrap();
        let ext_off =
            CpuKvOffloadStore::new(&rt, (page_bytes as usize) * 2, page_bytes as usize).unwrap();
        let mut ext_mgr = KvCacheManager::new(plan.clone(), Some(ext_off));
        ext_mgr.set_external_gpu_dma(true);
        ext_mgr.set_leaf_idle_seconds(None);
        let ha = compute_block_hashes(&(1..=16).collect::<Vec<u32>>(), DEFAULT_PAGE_SIZE, &[])[0];
        let ba = ext_mgr.allocate_block_with_eviction().unwrap();
        ext_mgr.register_computed_blocks(&[ha], &[ba], 0, 1.0, None);
        ext_mgr.release_sequence_blocks(&[ha], &[ba]);
        let _ = ext_mgr.evict_one_gpu_block_to_cpu().unwrap();
        assert_eq!(ext_mgr.stats().gpu_to_cpu_bytes, 0);
        // Uncommitted reserved CPU slot MUST NOT restore!
        let no_restore = ext_mgr.match_and_restore_prefix(&[ha]).unwrap();
        assert_eq!(no_restore.cpu_restored_blocks, 0);
        assert_eq!(ext_mgr.stats().cpu_to_gpu_bytes, 0);

        // Single-slot CPU store with GPU backing: stages bytes and commits `cpu_to_gpu_bytes` ONLY
        // after GPU allocation + H2D write succeed!
        let one_slot_off =
            CpuKvOffloadStore::new(&rt, page_bytes as usize, page_bytes as usize).unwrap();
        let mut s_mgr = KvCacheManager::new_with_gpu_backing(&rt, plan, Some(one_slot_off)).unwrap();
        s_mgr.set_leaf_idle_seconds(None);
        let b0 = s_mgr.allocate_block_with_eviction().unwrap();
        let pat = vec![0x77u8; page_bytes as usize];
        s_mgr.allocator_mut().write_kv_block_payload(b0, &pat).unwrap();
        s_mgr.register_computed_blocks(&[ha], &[b0], 0, 1.0, None);
        s_mgr.release_sequence_blocks(&[ha], &[b0]);
        let hb = compute_block_hashes(&(50..82).collect::<Vec<u32>>(), DEFAULT_PAGE_SIZE, &[]);
        let b1 = s_mgr.allocate_block_with_eviction().unwrap();
        let b2 = s_mgr.allocate_block_with_eviction().unwrap();
        s_mgr.register_computed_blocks(&hb, &[b1, b2], 0, 1.0, None);
        // All GPU blocks pinned -> restore fails cleanly with `cpu_to_gpu_bytes == 0`!
        let blocked = s_mgr.match_and_restore_prefix(&[ha]).unwrap();
        assert_eq!(blocked.cpu_restored_blocks, 0);
        assert_eq!(s_mgr.stats().cpu_to_gpu_bytes, 0);
        // Unpin B -> single-slot CPU restore succeeds with exact payload & exact byte count!
        s_mgr.release_sequence_blocks(&hb, &[b1, b2]);
        let ok_res = s_mgr.match_and_restore_prefix(&[ha]).unwrap();
        assert_eq!(ok_res.cpu_restored_blocks, 1);
        assert_eq!(s_mgr.stats().cpu_to_gpu_bytes, page_bytes);
        let mut verify = vec![0u8; page_bytes as usize];
        s_mgr
            .allocator()
            .read_kv_block_payload(ok_res.block_ids[0], &mut verify)
            .unwrap();
        assert_eq!(verify, pat);

        // Radix `match_prefix` `in_cpu_offload` branch must recompute `gds_priority`!
        let mut radix = RadixPrefixCache::new();
        radix.insert_or_touch(None, ha, 0, 2.0, None);
        let _ = radix.detach_gpu_block(ha);
        radix.mark_cpu_offloaded(ha, true);
        let before_prio = radix.get(ha).unwrap().gds_priority;
        let pm = radix.match_prefix(&[ha]);
        assert_eq!(pm.matched_cpu_blocks, 1);
        let after_prio = radix.get(ha).unwrap().gds_priority;
        assert!(
            after_prio > before_prio,
            "CPU-offloaded match_prefix hit must recompute gds_priority ({before_prio} -> {after_prio})"
        );
    }

    #[test]
    fn batch_dma_single_event_sync_and_kv_replica_group_dedup() {
        let rt = CudaRuntime::new_mock(1, DEFAULT_MOCK_T10_MEM_BYTES);
        let slot_bytes = 4096usize;
        let n_blocks = 8usize;
        let src_bufs: Vec<Vec<u8>> = (0..n_blocks)
            .map(|i| vec![(i as u8).wrapping_mul(29).wrapping_add(3); slot_bytes])
            .collect();
        let mut dst_bufs: Vec<Vec<u8>> = (0..n_blocks).map(|_| vec![0u8; slot_bytes]).collect();

        // DCP == 1 && kv_heads (2) < tp (4) -> 2 replica groups sharing 2 slabs!
        let stores = build_replica_group_offload_stores(
            &rt,
            4,
            1,
            2,
            slot_bytes * n_blocks,
            slot_bytes,
        )
        .unwrap();
        assert_eq!(stores.len(), 4);
        assert!(stores[0].0.dedup_active);
        assert!(stores[0].0.is_leader && !stores[1].0.is_leader);
        assert!(stores[2].0.is_leader && !stores[3].0.is_leader);
        assert!(std::sync::Arc::ptr_eq(&stores[0].1, &stores[1].1));
        assert!(std::sync::Arc::ptr_eq(&stores[2].1, &stores[3].1));
        assert!(!std::sync::Arc::ptr_eq(&stores[0].1, &stores[2].1));
        assert_eq!(stores[0].0.host_slab_reduction_factor(), 2.0);

        let offload_items: Vec<KvOffloadBatchItem> = (0..n_blocks)
            .map(|i| KvOffloadBatchItem {
                hash: (i as u64) + 100,
                main_gpu_ptr: src_bufs[i].as_ptr() as *const std::ffi::c_void,
                main_bytes: slot_bytes,
                indexer_gpu_ptr: None,
                indexer_bytes: 0,
            })
            .collect();
        // Follower rank 1 MUST skip D2H completely!
        let follower_res = unsafe { stores[1].1.offload_blocks_batch_for_rank(1, &offload_items).unwrap() };
        assert_eq!(follower_res.completed_ops, 0);
        assert_eq!(follower_res.event_syncs, 0);
        // Leader rank 0 executes ALL 8 blocks with EXACTLY 1 Event sync!
        let leader_res = unsafe { stores[0].1.offload_blocks_batch_for_rank(0, &offload_items).unwrap() };
        assert_eq!(leader_res.completed_ops, n_blocks);
        assert_eq!(leader_res.event_syncs, 1);

        // Follower rank 1 restores ALL 8 blocks from the shared slab with EXACTLY 1 Event sync!
        let restore_items: Vec<KvRestoreBatchItem> = (0..n_blocks)
            .map(|i| KvRestoreBatchItem {
                hash: (i as u64) + 100,
                main_gpu_ptr: dst_bufs[i].as_mut_ptr() as *mut std::ffi::c_void,
                main_bytes: slot_bytes,
                indexer_gpu_ptr: None,
                indexer_bytes: 0,
            })
            .collect();
        let rest_res = unsafe { stores[1].1.restore_blocks_batch(&restore_items).unwrap() };
        assert_eq!(rest_res.completed_ops, n_blocks);
        assert_eq!(rest_res.event_syncs, 1);
        assert_eq!(stores[0].1.batch_syncs_total(), 2);
        for i in 0..n_blocks {
            assert_eq!(dst_bufs[i], src_bufs[i]);
        }

        // DCP >= 2 automatically degrades to independent per-rank slabs (zero side effects!).
        let dcp2_stores = build_replica_group_offload_stores(
            &rt,
            4,
            2,
            2,
            slot_bytes * n_blocks,
            slot_bytes,
        )
        .unwrap();
        assert!(dcp2_stores.iter().all(|(g, _)| !g.dedup_active && g.is_leader && g.group_size == 1));
        assert!(!std::sync::Arc::ptr_eq(&dcp2_stores[0].1, &dcp2_stores[1].1));
    }

    #[test]
    fn premix_l2_integration_in_kv_manager_demotes_without_kv_eviction_and_zero_copy_demotes() {
        let rt = CudaRuntime::new_mock(1, DEFAULT_MOCK_T10_MEM_BYTES);
        let cfg = Sm75Config {
            arch: ModelArch::Qwen4Moe35BA3B,
            quant: QuantScheme::Nvfp4Mixed,
            kv_dtype: KvCacheDType::Fp8,
            max_num_seqs: 1,
            max_model_len: -1,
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
        let mut plan = compute_auto_capacity(
            &cfg,
            layout.gdn_slot_bytes_per_rank + layout.ple_slot_bytes_per_rank + page_bytes * 6,
            DEFAULT_PAGE_SIZE,
        )
        .unwrap();
        plan.pool3_ckpt_slots = 64;
        assert_eq!(periodic_reserve_quota(64), 8);
        assert_eq!(periodic_reserve_quota(63), 0);

        let mut mgr = KvCacheManager::new(plan, None);
        let slab = HostStateSlab::new(&rt, 1024, 16).unwrap();
        mgr.attach_state_tier(PremixStateTierManager::new(slab));
        mgr.set_session_soft_protect_turns(1);
        mgr.set_leaf_idle_seconds(None);
        assert_eq!(mgr.state_tier().unwrap().slab().allocated_pinned_bytes(), 0);

        let logical_ps = mgr.logical_page_size();
        let hashes = compute_block_hashes(&(1..=(logical_ps * 2)).collect::<Vec<u32>>(), logical_ps, &[]);
        let b0 = mgr.allocate_block_with_eviction().unwrap();
        let b1 = mgr.allocate_block_with_eviction().unwrap();
        mgr.register_computed_blocks(&hashes, &[b0, b1], 0, 1.0, None);
        let layers = vec![Pool3LayerCheckpoint {
            block_hash: hashes[0],
            layer_idx: 0,
            kind: Pool3StateKind::GdnSsmAndConv,
            ckpt_slot: -1,
            token_offset: logical_ps,
            ssm_bytes: 64,
            conv_bytes: 32,
            ssm_payload: Some(vec![0xAB; 64]),
            conv_payload: Some(vec![0xCD; 32]),
        }];
        let m0 = mgr.save_pool3_layer_checkpoints_atomic(hashes[0], 0, layers).unwrap().unwrap();
        mgr.mark_checkpoint_periodic(hashes[0]);
        assert_eq!(mgr.pool3().block_role(hashes[0]), PrefixNodeRole::Periodic);

        // Turn advance: hashes[0] from turn 0 is now eligible to demote to L2 when L1 evicts!
        let _ = mgr.advance_turn_epoch();
        mgr.release_sequence_blocks(&hashes, &[b0, b1]);
        assert_eq!(mgr.radix().get(hashes[0]).unwrap().state_count, 1);

        // Evict L1 Pool3 checkpoint -> MUST demote to L2 WITHOUT evicting GPU KV block b0!
        let evicted_p3 = mgr.evict_one_pool3_checkpoint().unwrap();
        assert_eq!(evicted_p3, (hashes[0], m0.ckpt_slot));
        assert_eq!(mgr.radix().get(hashes[0]).unwrap().block_id, Some(b0));
        assert_eq!(mgr.radix().get(hashes[0]).unwrap().state_count, 1);
        let demotes = mgr.drain_pending_l2_demotes();
        assert_eq!(demotes.len(), 1);
        assert!(!demotes[0].zero_copy);
        assert!(mgr.state_tier().unwrap().is_l2_ready(hashes[0]));

        // Restore hashes[0] -> promotes L2 -> L1HotMirrored (`state_count == 2`).
        let restored = mgr.match_and_restore_prefix_aligned(&[hashes[0]], true).unwrap();
        assert!(restored.best_checkpoint.is_some());
        assert_eq!(mgr.radix().get(hashes[0]).unwrap().state_count, 2);
        assert_eq!(mgr.drain_pending_l2_promotes().len(), 1);

        // Evict L1 again -> MUST execute ZERO-COPY demote (`zero_copy == true`, `zero_copy_demotes == 1`)!
        mgr.release_sequence_blocks(&[hashes[0]], &[b0]);
        let _ = mgr.evict_one_pool3_checkpoint().unwrap();
        let demotes2 = mgr.drain_pending_l2_demotes();
        assert_eq!(demotes2.len(), 1);
        assert!(demotes2[0].zero_copy);
        assert_eq!(mgr.l2_state_metrics().zero_copy_demotes, 1);
        assert_eq!(mgr.radix().get(hashes[0]).unwrap().state_count, 1);
    }
}
