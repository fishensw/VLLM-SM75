use super::*;
use crate::capacity::{compute_auto_capacity, KvPoolLayout, DEFAULT_PAGE_SIZE};
use sm75_core::{KvCacheDType, ModelArch, ParallelTopology, QuantScheme, Sm75Config};

#[test]
fn deferred_kv_block_fence_prevents_premature_reuse_and_reclaims_by_epoch() {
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
    let budget = layout.gdn_slot_bytes_per_rank
        + layout.ple_slot_bytes_per_rank
        + layout.decoupled_page_bytes * 3;
    let plan = compute_auto_capacity(&cfg, budget, DEFAULT_PAGE_SIZE).unwrap();
    assert_eq!(plan.pool1_blocks, 3);

    let mut alloc = DecoupledKvAllocator::new(plan);
    let b0 = alloc.alloc_kv_block().unwrap();
    let b1 = alloc.alloc_kv_block().unwrap();
    let b2 = alloc.alloc_kv_block().unwrap();
    assert!(alloc.alloc_kv_block().is_err());

    // Retire b0 at epoch 10 and b1 at epoch 20 (plus b2 out-of-order at epoch 5).
    alloc.free_kv_block_deferred(b0, 10);
    alloc.free_kv_block_deferred(b1, 20);
    alloc.free_kv_block_deferred(b2, 5);
    // Double-retire and immediate free on fenced blocks must be ignored!
    alloc.free_kv_block_deferred(b0, 1);
    alloc.free_kv_block(b0);
    assert_eq!(alloc.retired_kv_block_count(), 3);
    assert_eq!(alloc.free_kv_blocks(), 0);
    assert_eq!(alloc.used_kv_blocks(), 3);
    assert!(alloc.alloc_kv_block().is_err());

    // Epoch 4 reclaims nothing.
    assert_eq!(alloc.reclaim_retired_blocks(4), 0);
    assert_eq!(alloc.free_kv_blocks(), 0);

    // Epoch 10 reclaims b2 (epoch 5) and b0 (epoch 10), keeping b1 (epoch 20) fenced.
    assert_eq!(alloc.reclaim_retired_blocks(10), 2);
    assert_eq!(alloc.retired_kv_block_count(), 1);
    assert_eq!(alloc.free_kv_blocks(), 2);
    assert_eq!(alloc.used_kv_blocks(), 1);
    assert!(alloc.is_kv_block_retired(b1));
    assert!(!alloc.is_kv_block_retired(b0));

    // Epoch 20 reclaims b1.
    assert_eq!(alloc.reclaim_retired_blocks(20), 1);
    assert_eq!(alloc.retired_kv_block_count(), 0);
    assert_eq!(alloc.free_kv_blocks(), 3);
    assert_eq!(alloc.used_kv_blocks(), 0);
}

#[test]
fn take_ple_slot_prevents_concurrent_collision() {
    let cfg = Sm75Config {
        arch: ModelArch::Qwen4Moe35BA3B,
        quant: QuantScheme::Nvfp4Mixed,
        kv_dtype: KvCacheDType::Fp8,
        max_num_seqs: 4,
        max_model_len: -1,
        topology: ParallelTopology {
            tp: 4,
            ep: 4,
            dcp: 2,
            dp: 1,
        },
        ..Default::default()
    };
    let budget = 128 * 1024 * 1024;
    let mut plan = compute_auto_capacity(&cfg, budget, DEFAULT_PAGE_SIZE).unwrap();
    plan.pool4_ple_slots = 4;

    let mut alloc = DecoupledKvAllocator::new(plan);
    assert!(alloc.take_ple_slot(2));
    // Double-reserve of the same slot must fail cleanly.
    assert!(!alloc.take_ple_slot(2));
    assert!(!alloc.take_ple_slot(-1));
    assert!(!alloc.take_ple_slot(4));
    // Sequential allocation must skip already-taken slot 2.
    let s_a = alloc.alloc_ple_slot().unwrap();
    let s_b = alloc.alloc_ple_slot().unwrap();
    let s_c = alloc.alloc_ple_slot().unwrap();
    assert!(alloc.alloc_ple_slot().is_none());
    assert!([s_a, s_b, s_c].iter().all(|&s| s != 2));
    // Once freed, slot 2 can be reserved again.
    alloc.free_ple_slot(2);
    assert!(alloc.take_ple_slot(2));
}
