use super::*;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::mpsc as std_mpsc;
use std::thread;

#[test]
fn active_snapshot_export_requires_all_tp_ranks() {
    assert!(!checkpoint_export_admitted("gpu:0:1:1:digest", 0, 4));
    assert!(!checkpoint_export_admitted("gpu:0:1:1:digest", 3, 4));
    assert!(checkpoint_export_admitted("gpu:0:1:1:digest", 4, 4));
    assert!(!checkpoint_export_admitted("gpu:0:1:1:digest", 0, 0));
    assert!(!checkpoint_export_admitted("digest", 0, 4));
    assert!(checkpoint_export_admitted("digest", 1, 4));
}

#[test]
fn worker_cmd_pacer_env_defaults_and_fast_wakeup() {
    assert_eq!(resolve_worker_spin_us_from_str(None), 50);
    assert_eq!(resolve_worker_spin_us_from_str(Some("0")), 0);
    assert_eq!(resolve_worker_spin_us_from_str(Some(" 120 ")), 120);
    assert_eq!(resolve_worker_spin_us_from_str(Some("bad")), 50);

    let pacer = WorkerCmdPacer::new(5_000);
    assert_eq!(pacer.spin_us(), 5_000);
    let gen = Arc::new(AtomicU64::new(0));
    let shutdown = Arc::new(AtomicBool::new(false));
    let poisoned = Arc::new(AtomicBool::new(false));

    let g2 = Arc::clone(&gen);
    let t = thread::spawn(move || {
        thread::sleep(Duration::from_micros(200));
        g2.store(1, Ordering::Release);
    });
    assert!(pacer.spin_wait_for_change(&gen, 0, &shutdown, &poisoned));
    t.join().unwrap();

    // Zero budget returns false immediately when idle (no spin -> P8 safe).
    let zero_pacer = WorkerCmdPacer::new(0);
    assert!(!zero_pacer.spin_wait_for_change(&gen, 1, &shutdown, &poisoned));
}

#[test]
fn lockstep_cuda_alloc_dual_barrier_synchronizes_all_ranks() {
    let barrier = Arc::new(LockstepAllocBarrier::new(4));
    let poisoned = Arc::new(AtomicBool::new(false));
    let shutdown = Arc::new(AtomicBool::new(false));
    let in_alloc = Arc::new(AtomicUsize::new(0));
    let left_p2p = Arc::new(AtomicUsize::new(0));
    let finished_alloc = Arc::new(AtomicUsize::new(0));

    let mut handles = Vec::new();
    for _ in 0..4 {
        let b = Arc::clone(&barrier);
        let p = Arc::clone(&poisoned);
        let s = Arc::clone(&shutdown);
        let ia = Arc::clone(&in_alloc);
        let lp = Arc::clone(&left_p2p);
        let fa = Arc::clone(&finished_alloc);
        handles.push(thread::spawn(move || {
            lp.fetch_add(1, Ordering::AcqRel);
            let out = run_lockstep_cuda_alloc(&b, 1, &p, &s, || {
                assert_eq!(
                    lp.load(Ordering::Acquire),
                    4,
                    "all ranks must exit P2P before any alloc starts"
                );
                ia.fetch_add(1, Ordering::AcqRel);
                thread::sleep(Duration::from_millis(1));
                fa.fetch_add(1, Ordering::AcqRel);
                Ok(7usize)
            })
            .unwrap();
            assert_eq!(
                fa.load(Ordering::Acquire),
                4,
                "all ranks must finish alloc before any resumes P2P"
            );
            out
        }));
    }
    for h in handles {
        assert_eq!(h.join().unwrap(), 7);
    }
}

#[test]
fn worker_panic_poison_unblocks_done_cv_without_hanging() {
    let shared = Arc::new(BroadcastState::new(2));
    let shared_w = Arc::clone(&shared);

    // Simulate rank 0 panicking inside generation 1 while coordinator waits on done_cv.
    let (started_tx, started_rx) = std_mpsc::channel();
    let h = thread::spawn(move || {
        let res = catch_unwind(AssertUnwindSafe(|| {
            let mut pg = WorkerPanicGuard::new(&shared_w, 0, 0);
            pg.set_active_gen(1);
            let _ = started_tx.send(());
            thread::sleep(Duration::from_millis(5));
            panic!("simulated rank 0 CUDA OOM panic");
        }));
        if let Err(payload) = res {
            poison_broadcast_state(
                &shared_w,
                1,
                format!("rank=0 panic: {}", format_panic_payload(payload.as_ref())),
            );
        }
    });

    started_rx.recv().unwrap();
    let start = Instant::now();
    {
        let mut guard = shared.mu.lock();
        guard.generation = 1;
        while guard.completed_ranks < shared.world_size
            && !guard.shutdown
            && !guard.poisoned
            && !shared.poisoned.load(Ordering::Acquire)
            && shared.failed_gen.load(Ordering::Acquire) != 1
        {
            shared.done_cv.wait(&mut guard);
        }
        assert!(guard.poisoned);
        assert!(shared.poisoned.load(Ordering::Acquire));
        assert_eq!(shared.failed_gen.load(Ordering::Acquire), 1);
        assert!(guard
            .first_error
            .as_deref()
            .is_some_and(|s| s.contains("rank=0") && s.contains("panic")));
    }
    assert!(start.elapsed() < Duration::from_secs(2));
    h.join().unwrap();
}

#[test]
fn graph_consensus_barrier_agrees_or_falls_back_on_divergence() {
    let barrier = Arc::new(GraphConsensusBarrier::new(2));
    let poisoned = Arc::new(AtomicBool::new(false));
    let shutdown = Arc::new(AtomicBool::new(false));

    // Step 1: both ranks propose key 42, only rank 1 needs capture -> agree Some(42) + capture.
    let (b1, p1, s1) = (Arc::clone(&barrier), Arc::clone(&poisoned), Arc::clone(&shutdown));
    let h1 = thread::spawn(move || b1.agree(1, Some(42), false, false, true, &p1, &s1).unwrap());
    let r0 = barrier
        .agree(1, Some(42), false, false, false, &poisoned, &shutdown)
        .unwrap();
    let r1 = h1.join().unwrap();
    assert_eq!(r0, r1);
    assert_eq!(r0.agreed_key, Some(42));
    assert!(!r0.diverged);
    assert!(r0.any_needs_capture);

    // Step 2: rank 0 proposes Some(42), rank 1 proposes None -> both fall back to eager.
    let (b2, p2, s2) = (Arc::clone(&barrier), Arc::clone(&poisoned), Arc::clone(&shutdown));
    let h2 = thread::spawn(move || b2.agree(2, None, false, false, false, &p2, &s2).unwrap());
    let r0 = barrier
        .agree(2, Some(42), true, true, true, &poisoned, &shutdown)
        .unwrap();
    let r1 = h2.join().unwrap();
    assert_eq!(r0, r1);
    assert_eq!(r0.agreed_key, None);
    assert!(r0.diverged);
    assert!(!r0.any_needs_warmup);
    assert!(!r0.any_needs_bucket_warmup);
    assert!(!r0.any_needs_capture);

    // Step 3: rank 0 proposes Some(42), rank 1 proposes Some(64) -> both fall back to eager.
    let (b3, p3, s3) = (Arc::clone(&barrier), Arc::clone(&poisoned), Arc::clone(&shutdown));
    let h3 = thread::spawn(move || b3.agree(3, Some(64), false, false, true, &p3, &s3).unwrap());
    let r0 = barrier
        .agree(3, Some(42), false, false, true, &poisoned, &shutdown)
        .unwrap();
    let r1 = h3.join().unwrap();
    assert_eq!(r0, r1);
    assert_eq!(r0.agreed_key, None);
    assert!(r0.diverged);
}

#[test]
fn dual_rc_intra_pix_dcp_preserves_silicon_verified_and_recomputes_post_enable() {
    // 8-GPU Dual-RC ([0..4]|[4..8]): intra-quad P2P works, cross-RC P2P is absent.
    let topo = P2pTopologyMatrix::dual_rc_8gpu_mock(false);
    assert!(!topo.all_pairs_connected());
    assert!(topo.intra_pix_dcp_connected(4));
    assert!(topo.is_silicon_verified(0, 1));
    assert!(topo.is_silicon_verified(4, 7));
    assert!(!topo.is_silicon_verified(0, 4));

    // Overriding pix_group_size via `with_pix_group_size` MUST preserve `silicon_verified` (G03).
    let overridden = topo.clone().with_pix_group_size(2);
    assert_eq!(overridden.pix_group_size(), 2);
    assert!(overridden.is_silicon_verified(0, 1));
    assert!(overridden.is_silicon_verified(4, 5));
    assert!(overridden.intra_pix_dcp_connected(2));
    assert!(!overridden.intra_pix_dcp_connected(4));

    // `P2pDomainTopology::from_topology_matrix` derives exact dual-RC flags & intra-PIX DCP4.
    let domain = P2pDomainTopology::from_topology_matrix(&topo, 4, None).unwrap();
    assert!(!domain.all_pairs_connected);
    assert!(domain.intra_pix_all_connected);
    assert!(domain.dcp_intra_pix);
    assert!(domain.dual_root_complex);
    assert_eq!(domain.pix_group_size, 4);
    assert_eq!(domain.node_group_count, 2);
    assert_eq!(domain.ranks[5].dcp_group_id, 1);
    assert_eq!(domain.ranks[5].dcp_rank, 1);
}
