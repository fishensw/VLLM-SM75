use crate::disk_v5::{sha256_hex, DiskCheckpointManifest, V5DiskPrefixStore};
use sm75_core::config::SsdPrefixCacheConfig;
use sm75_core::Sm75Error;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::Duration;
use super::*;
use crate::disk_v5::{
    AlignedBuf, BlobRef, ModelPayloadManifest, OwnedBlobRead, Qwen4PayloadManifest,
};
use std::fs;
use std::time::{SystemTime, UNIX_EPOCH};

fn test_cfg(dir: Option<String>) -> SsdPrefixCacheConfig {
    SsdPrefixCacheConfig {
        ssd_cache_dir: dir,
        ssd_cache_max_gb: 1,
        ssd_cache_pinned_slots: DEFAULT_PINNED_SLOTS,
        ssd_cache_direct_io: false,
        ..Default::default()
    }
}

#[test]
fn coordinator_non_blocking_capacity_unavailable_and_state_guard() {
    let cfg = test_cfg(None);
    let coord = V5WriteCoordinator::new(None, &cfg, 1024).unwrap();
    assert_eq!(coord.pinned_slots().capacity(), 8);

    let key1 = DedupRegistry::make_key("id", "p1", "prov", "qwen4");
    let key2 = DedupRegistry::make_key("id", "p2", "prov", "qwen4");
    let t1 = TicketId { request_id: 1, sequence: 1 };
    let t2 = TicketId { request_id: 1, sequence: 2 };
    let t3 = TicketId { request_id: 2, sequence: 1 };

    assert_eq!(
        coord.try_admit(t1, &key1, 800, "desc-1"),
        (AdmitOutcome::Accepted, t1)
    );
    // Joining equivalent in-flight ticket shares owner without consuming extra budget.
    assert_eq!(
        coord.try_admit(t2, &key1, 800, "desc-1"),
        (AdmitOutcome::Joined, t1)
    );
    // Same key with conflicting descriptor is explicitly rejected as Conflict.
    assert_eq!(
        coord.try_admit(t3, &key1, 100, "desc-different"),
        (AdmitOutcome::Conflict, t1)
    );
    // Exhausted ledger returns CapacityUnavailable immediately without blocking.
    let err = coord.try_admit_or_err(t3, &key2, 500, "desc-2").unwrap_err();
    assert!(matches!(err, Sm75Error::CapacityUnavailable(_)));
    assert_eq!(coord.budget().denied(), 1);
    assert_eq!(coord.host_credits_in_use(), 800);

    // Guard prevents Durable ticket from regressing to a retryable append state.
    coord.transition_state(t1, TicketState::Durable).unwrap();
    assert!(!TicketState::Durable.is_retryable_as_new_append());
    assert!(TicketState::Durable.is_durable_but_not_indexed());
    assert!(coord.transition_state(t1, TicketState::Prepared).is_err());

    // Completing releases host credits and transitions to Committed.
    coord.complete_ticket(t1, Terminal::Committed);
    assert_eq!(coord.host_credits_in_use(), 0);
    assert_eq!(coord.ticket_state(t1), Some(TicketState::Committed));
    assert_eq!(
        coord.try_admit(t3, &key1, 800, "desc-1"),
        (AdmitOutcome::AlreadyDurable, t3)
    );
    assert!(coord.shutdown_drain(5_000));
}

#[test]
fn hash_pool_writer_pipeline_and_shutdown_drain() {
    let dir = std::env::temp_dir().join(format!(
        "sm75_v5_coord_{}_{}",
        std::process::id(),
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();

    let store = Arc::new(
        V5DiskPrefixStore::open_with_quota_bytes(&dir, 64 << 20, 4, 98_304, false).unwrap(),
    );
    let cfg = test_cfg(Some(dir.to_string_lossy().into_owned()));
    let coord = V5WriteCoordinator::new(Some(Arc::clone(&store)), &cfg, 16 << 20).unwrap();

    let t1 = TicketId { request_id: 7, sequence: 1 };
    let payload = vec![0x42u8; 4096];
    let br = BlobRef::from_payload(&payload);
    let identity = sha256_hex(b"coord-conv");
    let ckpt_key = sha256_hex(b"coord-ckpt");
    let manifest = DiskCheckpointManifest {
        key: ckpt_key.clone(),
        identity: identity.clone(),
        family: identity.clone(),
        kind: "prefix".to_string(),
        length: 4096,
        prefix: "p".to_string(),
        provenance: "pv".to_string(),
        kv_dtype: "fp8".to_string(),
        layout: "qwen4".to_string(),
        page_identity: vec![],
        kv_bundles: vec![br.to_json_value()],
        prompt_end: false,
        payload: Some(ModelPayloadManifest::Qwen4(Qwen4PayloadManifest {
            pool1_qsa_kv: vec![br],
            ..Default::default()
        })),
        created_ns: 0,
    };

    assert_eq!(
        coord.try_admit(t1, &ckpt_key, 4096, "desc").0,
        AdmitOutcome::Accepted
    );
    assert!(coord.hash_pool().submit(t1, payload));
    let (done_t, chunks) = coord.hash_pool().take_ordered(Duration::from_secs(5)).unwrap();
    assert_eq!(done_t, t1);
    let done_flag = Arc::new(AtomicBool::new(false));
    let done_flag_cb = Arc::clone(&done_flag);
    let wid = store.begin_writer();
    coord
        .enqueue_prepared(
            t1,
            wid,
            manifest,
            chunks,
            Some(Box::new(move |term| {
                if term == Terminal::Committed {
                    done_flag_cb.store(true, Ordering::Release);
                }
            })),
        )
        .unwrap();

    assert!(coord.shutdown_drain(10_000));
    assert!(done_flag.load(Ordering::Acquire));
    assert_eq!(coord.host_credits_in_use(), 0);
    assert_eq!(store.live_checkpoints(), 1);
    assert!(store.open_stream(&ckpt_key, &identity).is_ok());

    let snap = coord.metrics_snapshot();
    assert!(snap.used_bytes > 0);
    assert_eq!(snap.quota_bytes, 64 << 20);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn d2_stream_bounded_defer_and_8_slot_pool() {
    let slots = Arc::new(PinnedSlotPool::new(DEFAULT_PINNED_SLOTS, DEFAULT_SLOT_BYTES));
    assert_eq!(slots.capacity(), 8);
    let mut acquired = Vec::new();
    for _ in 0..8 {
        acquired.push(slots.try_acquire().unwrap());
    }
    assert!(slots.try_acquire().is_none());
    assert_eq!(slots.waits(), 1);
    for s in acquired {
        slots.release(s);
    }

    let hash_pool = Arc::new(HashPackPool::new(1 << 20, 4).unwrap());
    let metrics = Arc::new(SsdKvMetrics::new(1 << 20));
    let stream = D2Stream::new(
        Arc::new(|_| true),
        Arc::new(|_slot, _ticket, bytes| vec![0x7Au8; bytes]),
        1024,
        slots,
        hash_pool,
        Arc::clone(&metrics),
    );
    let t1 = TicketId { request_id: 9, sequence: 1 };
    let t2 = TicketId { request_id: 9, sequence: 2 };
    assert!(stream.submit(t1, 1, 600));
    // Over budget: exhausts 32 bounded defer rounds cleanly with zero partial enqueue.
    assert!(!stream.submit(t2, 2, 600));
    assert_eq!(stream.stats().submit_defer_timeouts, 1);
    assert_eq!(metrics.snapshot().d2_defer_timeouts_total, 1);

    stream.pump_copy();
    let (out_t, chunk) = stream.take_ordered(Duration::from_secs(5)).unwrap();
    assert_eq!(out_t, t1);
    assert_eq!(chunk.bytes(), 600);
    stream.stop();
}

#[test]
fn may_consume_enforces_sequence_order_per_request() {
    let a1 = TicketId { request_id: 1, sequence: 1 };
    let a2 = TicketId { request_id: 1, sequence: 2 };
    let a3 = TicketId { request_id: 1, sequence: 3 };
    let b1 = TicketId { request_id: 2, sequence: 1 };
    assert!(may_consume(a2, a1));
    assert!(!may_consume(a3, a1));
    assert!(may_consume(b1, a1));
}

#[test]
fn hash_pack_ordered_and_terminal_ticket_cap() {
    let cfg = test_cfg(None);
    let coord = Arc::new(V5WriteCoordinator::new(None, &cfg, 4 << 20).unwrap());

    // Multi-rank concurrent `hash_pack_ordered` never steals another rank's chunks.
    let mut handles = Vec::new();
    for rank in 0..4u64 {
        let c = Arc::clone(&coord);
        handles.push(thread::spawn(move || {
            let t = TicketId { request_id: 100 + rank, sequence: 1 };
            let p0 = vec![(rank as u8) + 1; 512];
            let p1 = vec![(rank as u8) + 10; 256];
            let expected0 = sha256_hex(&p0);
            let expected1 = sha256_hex(&p1);
            let chunks = c.hash_pack_ordered(t, vec![p0, p1]).unwrap();
            assert_eq!(chunks.len(), 2);
            assert_eq!(chunks[0].digest(), expected0);
            assert_eq!(chunks[1].digest(), expected1);
        }));
    }
    for h in handles {
        h.join().unwrap();
    }

    // Terminal ticket map stays bounded by `DEFAULT_MAX_TERMINAL_RECORDS`.
    for i in 0..(DEFAULT_MAX_TERMINAL_RECORDS as u64 + 16) {
        let t = TicketId { request_id: 500, sequence: i };
        let key = DedupRegistry::make_key("id", &format!("p{i}"), "pv", "qwen4");
        assert_eq!(coord.try_admit(t, &key, 1, "d").0, AdmitOutcome::Accepted);
        coord.complete_ticket(t, Terminal::Committed);
    }
    assert!(coord.tickets.lock().map.len() <= DEFAULT_MAX_TERMINAL_RECORDS);
    assert_eq!(coord.host_credits_in_use(), 0);
    assert!(coord.shutdown_drain(5_000));
}

#[test]
fn default_ssd_staging_budget_scales_and_admits_four_3_1_gib_ranks() {
    let cfg_64 = SsdPrefixCacheConfig {
        ssd_cache_max_gb: 64,
        ..Default::default()
    };
    let cfg_32 = SsdPrefixCacheConfig {
        ssd_cache_max_gb: 32,
        ..Default::default()
    };
    let cfg_1 = SsdPrefixCacheConfig {
        ssd_cache_max_gb: 1,
        ..Default::default()
    };
    assert_eq!(default_ssd_staging_budget_bytes(&cfg_64), 16u64 << 30);
    assert_eq!(default_ssd_staging_budget_bytes(&cfg_32), 16u64 << 30);
    assert_eq!(default_ssd_staging_budget_bytes(&cfg_1), 1u64 << 30);

    let budget = default_ssd_staging_budget_bytes(&cfg_64);
    let coord = V5WriteCoordinator::new(None, &cfg_64, budget).unwrap();
    assert_eq!(coord.budget().limit_bytes(), 16u64 << 30);

    let per_rank_bytes = (31u64 * (1u64 << 30)) / 10; // 3.1 GiB
    let mut tickets = Vec::with_capacity(4);
    for rank in 0..4u64 {
        let t = TicketId {
            request_id: 900 + rank,
            sequence: 1,
        };
        let key = DedupRegistry::make_key("id", &format!("rank-{rank}"), "pv", "qwen4");
        let (outcome, owner) = coord.try_admit(t, &key, per_rank_bytes, "desc-3.1g");
        assert_eq!(outcome, AdmitOutcome::Accepted, "rank {rank} must be admitted");
        assert_eq!(owner, t);
        tickets.push(t);
    }
    assert_eq!(coord.host_credits_in_use(), per_rank_bytes * 4);
    for t in tickets {
        coord.complete_ticket(t, Terminal::Committed);
    }
    assert_eq!(coord.host_credits_in_use(), 0);
    assert!(coord.shutdown_drain(5_000));
}

#[test]
fn submit_raw_rank_payload_matches_sync_hash_and_survives_restore() {
    let base = std::env::temp_dir().join(format!(
        "sm75_v5_async_raw_{}_{}",
        std::process::id(),
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let dir_sync = base.join("sync");
    let dir_async = base.join("async");
    let _ = fs::remove_dir_all(&base);
    fs::create_dir_all(&dir_sync).unwrap();
    fs::create_dir_all(&dir_async).unwrap();

    let store_sync = Arc::new(
        V5DiskPrefixStore::open_with_quota_bytes(&dir_sync, 64 << 20, 4, 98_304, false)
            .unwrap(),
    );
    let store_async = Arc::new(
        V5DiskPrefixStore::open_with_quota_bytes(&dir_async, 64 << 20, 4, 98_304, false)
            .unwrap(),
    );
    let coord_sync = V5WriteCoordinator::new(
        Some(Arc::clone(&store_sync)),
        &test_cfg(Some(dir_sync.to_string_lossy().into_owned())),
        16 << 20,
    )
    .unwrap();
    let coord_async = Arc::new(
        V5WriteCoordinator::new(
            Some(Arc::clone(&store_async)),
            &test_cfg(Some(dir_async.to_string_lossy().into_owned())),
            16 << 20,
        )
        .unwrap(),
    );

    let mut expected = Vec::new();
    for rank in 0..4u64 {
        let p0 = vec![(rank as u8).wrapping_mul(17).wrapping_add(1); 8192];
        let p1 = vec![(rank as u8).wrapping_mul(29).wrapping_add(3); 5120];
        let identity = sha256_hex(format!("async-id-{rank}").as_bytes());
        let ckpt_key = sha256_hex(format!("async-key-{rank}").as_bytes());
        let total_bytes = (p0.len() + p1.len()) as u64;

        // Sync reference path (`hash_pack_ordered` + `enqueue_prepared`).
        let ts = TicketId {
            request_id: 10 + rank,
            sequence: 1,
        };
        assert_eq!(
            coord_sync.try_admit(ts, &ckpt_key, total_bytes, "d").0,
            AdmitOutcome::Accepted
        );
        let chunks = coord_sync
            .hash_pack_ordered(ts, vec![p0.clone(), p1.clone()])
            .unwrap();
        let refs: Vec<BlobRef> = chunks
            .iter()
            .map(|c| BlobRef::new(c.digest().to_string(), c.bytes() as u64))
            .collect();
        let m_sync = DiskCheckpointManifest {
            key: ckpt_key.clone(),
            identity: identity.clone(),
            family: "qwen4_full".to_string(),
            kind: "prefix".to_string(),
            length: 4096,
            prefix: ckpt_key.clone(),
            provenance: format!("rank={rank}"),
            kv_dtype: "Fp8".to_string(),
            layout: "qwen4".to_string(),
            page_identity: vec![],
            kv_bundles: vec![],
            prompt_end: false,
            payload: Some(ModelPayloadManifest::Qwen4(Qwen4PayloadManifest {
                pool1_qsa_kv: vec![refs[0].clone()],
                pool2_indexer_k: vec![refs[1].clone()],
                ..Default::default()
            })),
            created_ns: 0,
        };
        coord_sync
            .enqueue_prepared(ts, rank, m_sync, chunks, None)
            .unwrap();

        // Async non-blocking raw-payload path (`submit_raw_rank_payload`).
        let ta = TicketId {
            request_id: 20 + rank,
            sequence: 1,
        };
        assert_eq!(
            coord_async.try_admit(ta, &ckpt_key, total_bytes, "d").0,
            AdmitOutcome::Accepted
        );
        let key_c = ckpt_key.clone();
        let id_c = identity.clone();
        coord_async
            .submit_raw_rank_payload(
                ta,
                rank,
                vec![p0.clone(), p1.clone()],
                move |r| {
                    Ok(DiskCheckpointManifest {
                        key: key_c.clone(),
                        identity: id_c,
                        family: "qwen4_full".to_string(),
                        kind: "prefix".to_string(),
                        length: 4096,
                        prefix: key_c,
                        provenance: format!("rank={rank}"),
                        kv_dtype: "Fp8".to_string(),
                        layout: "qwen4".to_string(),
                        page_identity: vec![],
                        kv_bundles: vec![],
                        prompt_end: false,
                        payload: Some(ModelPayloadManifest::Qwen4(Qwen4PayloadManifest {
                            pool1_qsa_kv: vec![r[0].clone()],
                            pool2_indexer_k: vec![r[1].clone()],
                            ..Default::default()
                        })),
                        created_ns: 0,
                    })
                },
                None,
            )
            .unwrap();
        expected.push((ckpt_key, identity, p0, p1, refs));
    }

    assert!(coord_sync.shutdown_drain(10_000));
    assert!(coord_async.shutdown_drain(10_000));
    assert_eq!(coord_async.host_credits_in_use(), 0);
    assert_eq!(coord_async.hash_pool().in_flight(), 0);
    assert_eq!(coord_async.hash_pool().in_flight_bytes(), 0);
    assert_eq!(store_sync.live_checkpoints(), 4);
    assert_eq!(store_async.live_checkpoints(), 4);

    for (ckpt_key, identity, p0, p1, exp_refs) in expected {
        let (ms, mut sess_s) = store_sync.open_stream(&ckpt_key, &identity).unwrap();
        let (ma, mut sess_a) = store_async.open_stream(&ckpt_key, &identity).unwrap();
        assert_eq!(ms.payload, ma.payload);
        let mut reads_s = vec![
            OwnedBlobRead {
                digest: exp_refs[0].sha256.clone(),
                expected_bytes: p0.len() as u64,
                buf: AlignedBuf::new(p0.len()).unwrap(),
            },
            OwnedBlobRead {
                digest: exp_refs[1].sha256.clone(),
                expected_bytes: p1.len() as u64,
                buf: AlignedBuf::new(p1.len()).unwrap(),
            },
        ];
        let mut reads_a = vec![
            OwnedBlobRead {
                digest: exp_refs[0].sha256.clone(),
                expected_bytes: p0.len() as u64,
                buf: AlignedBuf::new(p0.len()).unwrap(),
            },
            OwnedBlobRead {
                digest: exp_refs[1].sha256.clone(),
                expected_bytes: p1.len() as u64,
                buf: AlignedBuf::new(p1.len()).unwrap(),
            },
        ];
        sess_s.read_batch_into_aligned_bufs(&mut reads_s).unwrap();
        sess_a.read_batch_into_aligned_bufs(&mut reads_a).unwrap();
        sess_s.finish();
        sess_a.finish();
        assert_eq!(reads_s[0].buf.as_slice(), p0.as_slice());
        assert_eq!(reads_s[1].buf.as_slice(), p1.as_slice());
        assert_eq!(reads_a[0].buf.as_slice(), reads_s[0].buf.as_slice());
        assert_eq!(reads_a[1].buf.as_slice(), reads_s[1].buf.as_slice());
    }

    let _ = fs::remove_dir_all(&base);
}

#[test]
fn submit_raw_rank_payload_releases_budget_and_dedup_on_error_and_backpressure() {
    let cfg = test_cfg(None);
    let coord = V5WriteCoordinator::new(None, &cfg, 1024).unwrap();

    // 1. Empty chunk rejects immediately and releases budget & dedup.
    let k_empty = DedupRegistry::make_key("id", "empty", "pv", "qwen4");
    let t_empty = TicketId {
        request_id: 30,
        sequence: 1,
    };
    assert_eq!(
        coord.try_admit(t_empty, &k_empty, 256, "d").0,
        AdmitOutcome::Accepted
    );
    let err = coord
        .submit_raw_rank_payload(
            t_empty,
            0,
            vec![Vec::new()],
            |_| unreachable!(),
            None,
        )
        .unwrap_err();
    assert!(matches!(err, Sm75Error::InvalidConfig(_)));
    assert_eq!(coord.host_credits_in_use(), 0);
    assert_eq!(coord.ticket_state(t_empty), Some(TicketState::Failed));
    let t_empty_retry = TicketId {
        request_id: 30,
        sequence: 2,
    };
    assert_eq!(
        coord.try_admit(t_empty_retry, &k_empty, 256, "d").0,
        AdmitOutcome::Accepted
    );
    coord.complete_ticket(t_empty_retry, Terminal::Cancelled);

    // 2. Hash pool staging overflow cancels cleanly and releases budget & dedup.
    let k_full = DedupRegistry::make_key("id", "full", "pv", "qwen4");
    let t_full = TicketId {
        request_id: 31,
        sequence: 1,
    };
    assert_eq!(
        coord.try_admit(t_full, &k_full, 256, "d").0,
        AdmitOutcome::Accepted
    );
    let err = coord
        .submit_raw_rank_payload(
            t_full,
            0,
            vec![vec![0xAAu8; 2048]],
            |_| unreachable!(),
            None,
        )
        .unwrap_err();
    assert!(matches!(err, Sm75Error::CapacityUnavailable(_)));
    assert_eq!(coord.host_credits_in_use(), 0);
    assert_eq!(coord.hash_pool().in_flight(), 0);
    assert_eq!(coord.hash_pool().in_flight_bytes(), 0);
    assert_eq!(coord.ticket_state(t_full), Some(TicketState::Cancelled));
    let t_full_retry = TicketId {
        request_id: 31,
        sequence: 2,
    };
    assert_eq!(
        coord.try_admit(t_full_retry, &k_full, 256, "d").0,
        AdmitOutcome::Accepted
    );
    coord.complete_ticket(t_full_retry, Terminal::Cancelled);

    // 3. Manifest builder failure releases budget, dedup, hash pool, and notifies callback.
    let k_err = DedupRegistry::make_key("id", "manifest-err", "pv", "qwen4");
    let t_err = TicketId {
        request_id: 32,
        sequence: 1,
    };
    assert_eq!(
        coord.try_admit(t_err, &k_err, 512, "d").0,
        AdmitOutcome::Accepted
    );
    let failed_cb = Arc::new(AtomicBool::new(false));
    let failed_cb_c = Arc::clone(&failed_cb);
    coord
        .submit_raw_rank_payload(
            t_err,
            0,
            vec![vec![0x55u8; 512]],
            |_| Err(Sm75Error::Internal("boom".to_string())),
            Some(Box::new(move |term| {
                if term == Terminal::Failed {
                    failed_cb_c.store(true, Ordering::Release);
                }
            })),
        )
        .unwrap();
    assert!(!coord.shutdown_drain(5_000));
    assert!(failed_cb.load(Ordering::Acquire));
    assert_eq!(coord.host_credits_in_use(), 0);
    assert_eq!(coord.hash_pool().in_flight(), 0);
    assert_eq!(coord.hash_pool().in_flight_bytes(), 0);
    assert_eq!(coord.ticket_state(t_err), Some(TicketState::Failed));
    let t_err_retry = TicketId {
        request_id: 32,
        sequence: 2,
    };
    // After shutdown_drain, stopping is expected; confirm dedup has no leftover inflight/durable.
    assert_eq!(coord.dedup().lookup_durable(&k_err), None);
    let _ = t_err_retry;
}
