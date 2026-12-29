//! Dedicated per-rank GPU worker thread loop and step execution.

use super::sync::run_lockstep_cuda_alloc;
use super::topology::RankTopologyInfo;
use super::{
    encode_pool3_ckpt_state_slot, format_panic_payload, poison_broadcast_state, BroadcastState,
    RankCaches, WorkerCmdPacer, WorkerCommand, WorkerInitInfo, WorkerPanicGuard,
};
use sm75_core::{ForwardOutput, ModelArch, Pool3OpKind, Result, Sm75Config, Sm75Error};
use sm75_cuda::{BlockingSyncGuard, CudaRuntime, NcclComm, ThreadLocalCudaGraph};
use sm75_loader::PinnedEngramTable;
use sm75_models::{
    build_model, build_real_model, KvPoolAddrs, ModelExecutionContext, RealPleDiskTable,
    Sm75AotLibrary, TpSyncState,
};
use std::collections::HashSet;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{mpsc as std_mpsc, Arc};

#[allow(clippy::too_many_arguments)]
pub(super) fn worker_thread_main(
    rank: u32,
    device_id: i32,
    config: Sm75Config,
    runtime: Arc<CudaRuntime>,
    aot: Option<Arc<Sm75AotLibrary>>,
    engram_table: Option<Arc<PinnedEngramTable>>,
    real_ple_table: Option<Arc<RealPleDiskTable>>,
    rank_caches: Option<RankCaches>,
    kv_pools: KvPoolAddrs,
    rank_topo: RankTopologyInfo,
    intra_pix_dcp_ok: bool,
    nccl_comm: Option<NcclComm>,
    tp_sync: Arc<TpSyncState>,
    load_real_weights: bool,
    worker_spin_us: u64,
    shared: Arc<BroadcastState>,
    init_tx: std_mpsc::Sender<Result<WorkerInitInfo>>,
) {
    let mut init_tx_slot = Some(init_tx);
    let shared_for_panic = Arc::clone(&shared);
    let active_gen_cell = AtomicU64::new(0);
    let body_res = catch_unwind(AssertUnwindSafe(|| {
        worker_thread_inner(
            rank,
            device_id,
            config,
            runtime,
            aot,
            engram_table,
            real_ple_table,
            rank_caches,
            kv_pools,
            rank_topo,
            intra_pix_dcp_ok,
            nccl_comm,
            tp_sync,
            load_real_weights,
            worker_spin_us,
            Arc::clone(&shared),
            &mut init_tx_slot,
            &active_gen_cell,
        );
    }));
    if let Err(payload) = body_res {
        let msg = format!(
            "rank={rank} dev={device_id}: worker thread panicked: {}",
            format_panic_payload(payload.as_ref())
        );
        tracing::error!(rank, device_id, error = %msg, "GPU worker thread panicked; poisoning WorkerPool");
        if let Some(tx) = init_tx_slot.take() {
            let _ = tx.send(Err(Sm75Error::Internal(msg.clone())));
        }
        poison_broadcast_state(
            &shared_for_panic,
            active_gen_cell.load(Ordering::Acquire),
            msg,
        );
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn worker_thread_inner(
    rank: u32,
    device_id: i32,
    config: Sm75Config,
    runtime: Arc<CudaRuntime>,
    aot: Option<Arc<Sm75AotLibrary>>,
    engram_table: Option<Arc<PinnedEngramTable>>,
    real_ple_table: Option<Arc<RealPleDiskTable>>,
    rank_caches: Option<RankCaches>,
    kv_pools: KvPoolAddrs,
    rank_topo: RankTopologyInfo,
    intra_pix_dcp_ok: bool,
    nccl_comm: Option<NcclComm>,
    tp_sync: Arc<TpSyncState>,
    load_real_weights: bool,
    worker_spin_us: u64,
    shared: Arc<BroadcastState>,
    init_tx_slot: &mut Option<std_mpsc::Sender<Result<WorkerInitInfo>>>,
    active_gen_cell: &AtomicU64,
) {
    let send_init = |slot: &mut Option<std_mpsc::Sender<Result<WorkerInitInfo>>>,
                     val: Result<WorkerInitInfo>|
     -> bool {
        slot.take().is_some_and(|tx| tx.send(val).is_ok())
    };

    // 1. Configure `cudaDeviceScheduleBlockingSync` (0x04) FIRST so idle T10 GPUs drop to P8 (~10 W).
    let blocking_guard = if config.pstate_blocking_sync {
        match BlockingSyncGuard::init_device(&runtime, device_id) {
            Ok(g) => Some(g),
            Err(err) => {
                let _ = send_init(init_tx_slot, Err(err));
                return;
            }
        }
    } else {
        if let Err(err) = runtime.set_device(device_id) {
            let _ = send_init(init_tx_slot, Err(err));
            return;
        }
        None
    };

    let blocking_ok = blocking_guard
        .as_ref()
        .is_some_and(BlockingSyncGuard::is_blocking_sync);

    let stream = match runtime.create_stream() {
        Ok(s) => s,
        Err(err) => {
            let _ = send_init(init_tx_slot, Err(err));
            return;
        }
    };

    // G03: Only allocate `P2pScratchBuffers` (72-104 MiB/GPU) when full all-pairs P2P is connected!
    let mut ctx = match ModelExecutionContext::new_with_p2p_options(
        config.clone(),
        rank,
        device_id,
        Arc::clone(&runtime),
        aot,
        rank_topo.p2p_all_pairs_connected,
    ) {
        Ok(c) => c,
        Err(err) => {
            let _ = send_init(init_tx_slot, Err(err));
            return;
        }
    };
    ctx = ctx
        .with_kv_pools(kv_pools)
        .with_domain_topology(
            rank_topo.pix_group_size,
            rank_topo.node_group_id as usize,
            rank_topo.node_group_count as usize,
            rank_topo.dcp_group_id as usize,
            rank_topo.dcp_rank as usize,
        )
        .with_tp_sync(tp_sync);
    tracing::debug!(
        rank,
        device_id,
        pix_group_size = rank_topo.pix_group_size,
        pix_group_id = rank_topo.pix_group_id,
        pix_local_rank = rank_topo.pix_local_rank,
        node_group_id = rank_topo.node_group_id,
        node_group_count = rank_topo.node_group_count,
        physical_node_group_id = rank_topo.physical_node_group_id,
        dcp_size = rank_topo.dcp_size,
        dcp_group_id = rank_topo.dcp_group_id,
        dcp_rank = rank_topo.dcp_rank,
        dcp_intra_pix = rank_topo.dcp_intra_pix,
        dual_root_complex = rank_topo.dual_root_complex,
        "initialized worker rank topology context"
    );
    if let Some(caches) = rank_caches {
        ctx.shared_pool3 = Some(caches.pool3);
        ctx.active_tier = caches.active;
        ctx.peer_kv = caches.peer;
    }
    if let Some(engram) = engram_table {
        ctx = ctx.with_engram_table(engram);
    }
    if config.arch == ModelArch::Qwen4Moe35BA3B {
        if let Some(ple) = real_ple_table {
            ctx = ctx.with_real_ple_table(ple);
        }
    }
    if let Some(comm) = nccl_comm {
        ctx = ctx.with_nccl_comm(comm);
    }

    // Exchange Direct UVA P2P staging & flag pointers across all TP ranks when full P2P is connected,
    // OR exchange decoupled intra-PIX DCP peer readiness when `!p2p_all_pairs_connected` (e.g., 8-GPU
    // Dual-RC `[0..4]|[4..8]`) so TP AllReduce uses NCCL cleanly while DCP All2All runs direct UVA P2P (G03).
    if shared.world_size > 1 && rank_topo.p2p_all_pairs_connected {
        if let Err(err) = ctx.exchange_p2p_peers() {
            let _ = send_init(init_tx_slot, Err(err));
            return;
        }
    } else if shared.world_size > 1 && intra_pix_dcp_ok {
        if let Err(err) = ctx.exchange_intra_pix_dcp_peers(rank_topo.dcp_size as usize) {
            let _ = send_init(init_tx_slot, Err(err));
            return;
        }
        tracing::info!(
            rank,
            device_id,
            pix_group_size = rank_topo.pix_group_size,
            node_group_id = rank_topo.node_group_id,
            dcp_size = rank_topo.dcp_size,
            dcp_peers_initialized = ctx.dcp_peers_ready(),
            "full TP P2P unavailable; initialized decoupled intra-PIX DCP UVA P2P while TP AllReduce uses NCCL (G03)"
        );
    } else if shared.world_size > 1 && rank_topo.intra_pix_all_connected {
        tracing::info!(
            rank,
            device_id,
            pix_group_size = rank_topo.pix_group_size,
            node_group_id = rank_topo.node_group_id,
            dcp_intra_pix = rank_topo.dcp_intra_pix,
            "full TP P2P unavailable; skipping global UVA P2P exchange while keeping intra-PIX domain topology"
        );
    }

    let (mut model, allocated_kv_blocks, weights_vram_bytes, kv_vram_bytes): (
        Box<dyn sm75_core::ModelForward>,
        Option<u64>,
        u64,
        u64,
    ) = if load_real_weights {
        match build_real_model(ctx) {
            Ok(loaded) => (
                loaded.model,
                Some(loaded.allocated_kv_blocks),
                loaded.weights_vram_bytes,
                loaded.kv_vram_bytes,
            ),
            Err(err) => {
                let _ = send_init(init_tx_slot, Err(err));
                return;
            }
        }
    } else {
        match build_model(ctx) {
            Ok(m) => (m, None, 0, 0),
            Err(err) => {
                let _ = send_init(init_tx_slot, Err(err));
                return;
            }
        }
    };

    let use_split_decode_graph = config.enable_cuda_graph && model.supports_decode_cuda_graph();
    let use_mock_whole_step_graph = config.enable_cuda_graph
        && !use_split_decode_graph
        && !load_real_weights
        && runtime.is_mock();

    // Per-rank thread-local FULL_DECODE_ONLY bucketed CUDA Graph cache.
    let mut cuda_graph = ThreadLocalCudaGraph::with_default_buckets(Arc::clone(&runtime));
    let mut graph_warmed_up = false;
    let mut warmed_buckets: HashSet<usize> = HashSet::new();
    let mut last_step_had_grammar = false;
    let pacer = WorkerCmdPacer::new(worker_spin_us);

    let kv_block_payload_bytes_per_rank = model.kv_block_payload_bytes_per_rank();
    let pack_cache_status = if rank == 0 {
        model.pack_cache_status()
    } else {
        None
    };
    if !send_init(
        init_tx_slot,
        Ok(WorkerInitInfo {
            blocking_sync_enabled: blocking_ok,
            allocated_kv_blocks,
            weights_vram_bytes,
            kv_vram_bytes,
            kv_block_payload_bytes_per_rank,
            pack_cache_status,
        }),
    ) {
        return;
    }

    // Drop guard guarantees any unexpected unwind poisons `BroadcastState` and wakes `done_cv`.
    let mut panic_guard = WorkerPanicGuard::new(&shared, rank, device_id);

    // 2. Main lock-free generation + `WorkerCmdPacer` tail-spin + Condvar sleep loop (P8 idle safe!).
    let mut seen_gen = 0u64;
    let mut seen_invalidate_epoch = shared.graph_invalidate_epoch.load(Ordering::Acquire);
    loop {
        let cmd = {
            let _ = pacer.spin_wait_for_change(
                &shared.generation,
                seen_gen,
                &shared.shutdown_atomic,
                &shared.poisoned,
            );
            let mut guard = shared.mu.lock();
            while !guard.shutdown && !guard.poisoned && guard.generation == seen_gen {
                let now_sleeping = shared.sleeping_workers.fetch_add(1, Ordering::AcqRel) + 1;
                if now_sleeping == shared.world_size {
                    shared.idle_cv.notify_all();
                }
                shared.work_cv.wait(&mut guard);
                shared.sleeping_workers.fetch_sub(1, Ordering::AcqRel);
            }
            if guard.shutdown || guard.poisoned {
                break;
            }
            seen_gen = guard.generation;
            match guard.command.as_ref() {
                Some(c) => c.clone(),
                None => continue,
            }
        };
        active_gen_cell.store(seen_gen, Ordering::Release);
        panic_guard.set_active_gen(seen_gen);

        let (plan, grammar_hook) = match cmd {
            ref command @ (WorkerCommand::ExecutePool3Ops(_) | WorkerCommand::SwaBoundary { .. }) => {
                let (ops, res) = match command {
                    WorkerCommand::ExecutePool3Ops(ops) => (ops.as_slice(), model.execute_pool3_ops(ops)),
                    WorkerCommand::SwaBoundary { slot, tokens, payload, save } => (
                        &[][..],
                        model.transfer_swa_boundary(*slot, *tokens, &payload[rank as usize], *save)
                            .map(usize::from),
                    ),
                    _ => unreachable!(),
                };
                let is_cap_skip = matches!(res, Err(Sm75Error::CapacityUnavailable(_)));
                if res.is_err() && !is_cap_skip {
                    shared.alloc_barrier.abort_gen(seen_gen);
                }
                let mut guard = shared.mu.lock();
                match res {
                    Ok(done) => {
                        if let [Pool3OpKind::Evict { block_hash, .. }] = ops {
                            if let Some(snapshot) = model.pool3_host_snapshot(*block_hash) {
                                guard.pool3_snapshots.push(snapshot);
                            }
                        }
                        guard.pool3_completed = Some(match guard.pool3_completed {
                            Some(prev) => prev.min(done),
                            None => done,
                        });
                    }
                    Err(Sm75Error::CapacityUnavailable(msg)) => {
                        tracing::warn!(
                            rank,
                            device_id,
                            error = %msg,
                            "skipping Pool 3 cache op due to CapacityUnavailable"
                        );
                        guard.pool3_completed = Some(match guard.pool3_completed {
                            Some(prev) => prev.min(0),
                            None => 0,
                        });
                    }
                    Err(err) => {
                        if guard.first_error.is_none() {
                            guard.first_error =
                                Some(format!("rank={rank} dev={device_id}: {err}"));
                        }
                    }
                }
                guard.completed_ranks += 1;
                if guard.completed_ranks == shared.world_size {
                    shared.done_cv.notify_one();
                }
                active_gen_cell.store(0, Ordering::Release);
                panic_guard.set_active_gen(0);
                continue;
            }
            WorkerCommand::ExecuteKvBlockDma(ops) => {
                let res = model.execute_kv_block_dma(&ops);
                let is_cap_skip = matches!(res, Err(Sm75Error::CapacityUnavailable(_)));
                if res.is_err() && !is_cap_skip {
                    shared.alloc_barrier.abort_gen(seen_gen);
                }
                let mut guard = shared.mu.lock();
                match res {
                    Ok(bytes_vec) => {
                        if bytes_vec.len() != ops.len() {
                            if guard.first_error.is_none() {
                                guard.first_error = Some(format!(
                                    "rank={rank} dev={device_id}: execute_kv_block_dma returned {} entries for {} ops",
                                    bytes_vec.len(),
                                    ops.len()
                                ));
                            }
                        } else {
                            for (dst, &src) in
                                guard.kv_dma_bytes_per_op.iter_mut().zip(bytes_vec.iter())
                            {
                                *dst = dst.saturating_add(src);
                            }
                        }
                    }
                    Err(Sm75Error::CapacityUnavailable(msg)) => {
                        tracing::warn!(
                            rank,
                            device_id,
                            error = %msg,
                            "skipping KV block DMA cache write due to CapacityUnavailable"
                        );
                    }
                    Err(err) => {
                        if guard.first_error.is_none() {
                            guard.first_error =
                                Some(format!("rank={rank} dev={device_id}: {err}"));
                        }
                    }
                }
                guard.completed_ranks += 1;
                if guard.completed_ranks == shared.world_size {
                    shared.done_cv.notify_one();
                }
                active_gen_cell.store(0, Ordering::Release);
                panic_guard.set_active_gen(0);
                continue;
            }
            WorkerCommand::AttachSharedSsdV5 {
                shared: ssd_shared,
            } => {
                let res = model.attach_shared_ssd_v5(Arc::clone(&ssd_shared));
                let is_cap_skip = matches!(res, Err(Sm75Error::CapacityUnavailable(_)));
                if res.is_err() && !is_cap_skip {
                    shared.alloc_barrier.abort_gen(seen_gen);
                }
                let mut guard = shared.mu.lock();
                match res {
                    Ok(()) => {}
                    Err(Sm75Error::CapacityUnavailable(msg)) => {
                        tracing::warn!(
                            rank,
                            device_id,
                            error = %msg,
                            "skipping AttachSharedSsdV5 due to CapacityUnavailable"
                        );
                    }
                    Err(err) => {
                        if guard.first_error.is_none() {
                            guard.first_error =
                                Some(format!("rank={rank} dev={device_id}: {err}"));
                        }
                    }
                }
                guard.completed_ranks += 1;
                if guard.completed_ranks == shared.world_size {
                    shared.done_cv.notify_one();
                }
                active_gen_cell.store(0, Ordering::Release);
                panic_guard.set_active_gen(0);
                continue;
            }
            WorkerCommand::ExportSsdV5 {
                identity_key,
                checkpoint_key,
                token_len,
                is_on_grid,
                block_ids,
                state_slot,
                swa_ring_slot,
                is_pool3_ckpt_slot,
            } => {
                let res = if checkpoint_key.starts_with("gpu:") {
                    model.active_prefix(
                        &checkpoint_key,
                        token_len,
                        &block_ids,
                        state_slot,
                        swa_ring_slot,
                        is_pool3_ckpt_slot,
                        true,
                    )
                } else if is_pool3_ckpt_slot {
                    match encode_pool3_ckpt_state_slot(state_slot) {
                        Some(encoded_slot) => model.export_ssd_v5_checkpoint(
                            &identity_key,
                            &checkpoint_key,
                            token_len,
                            is_on_grid,
                            &block_ids,
                            encoded_slot,
                            swa_ring_slot,
                        ),
                        None => Ok(false),
                    }
                } else {
                    model.export_ssd_v5_checkpoint(
                        &identity_key,
                        &checkpoint_key,
                        token_len,
                        is_on_grid,
                        &block_ids,
                        state_slot,
                        swa_ring_slot,
                    )
                };
                let is_cap_skip = matches!(res, Err(Sm75Error::CapacityUnavailable(_)));
                if res.is_err() && !is_cap_skip {
                    shared.alloc_barrier.abort_gen(seen_gen);
                }
                let mut guard = shared.mu.lock();
                match res {
                    Ok(admitted) => {
                        guard.ssd_exported_ranks += usize::from(admitted);
                    }
                    Err(Sm75Error::CapacityUnavailable(msg)) => {
                        tracing::warn!(
                            rank,
                            device_id,
                            error = %msg,
                            "skipping ExportSsdV5 cache write due to CapacityUnavailable"
                        );
                    }
                    Err(err) => {
                        if guard.first_error.is_none() {
                            guard.first_error =
                                Some(format!("rank={rank} dev={device_id}: {err}"));
                        }
                    }
                }
                guard.completed_ranks += 1;
                if guard.completed_ranks == shared.world_size {
                    shared.done_cv.notify_one();
                }
                active_gen_cell.store(0, Ordering::Release);
                panic_guard.set_active_gen(0);
                continue;
            }
            WorkerCommand::RestoreSsdV5 {
                identity_key,
                checkpoint_key,
                token_len,
                block_ids,
                state_slot,
                swa_ring_slot,
            } => {
                let res = if checkpoint_key.starts_with("gpu:") {
                    model
                        .active_prefix(
                            &checkpoint_key,
                            token_len,
                            &block_ids,
                            state_slot,
                            swa_ring_slot,
                            false,
                            false,
                        )
                        .map(|hit| if hit { token_len } else { 0 })
                } else {
                    model.restore_ssd_v5_checkpoint(
                        &identity_key,
                        &checkpoint_key,
                        token_len,
                        &block_ids,
                        state_slot,
                        swa_ring_slot,
                    )
                };
                let is_cap_skip = matches!(res, Err(Sm75Error::CapacityUnavailable(_)));
                if res.is_err() && !is_cap_skip {
                    shared.alloc_barrier.abort_gen(seen_gen);
                }
                let mut guard = shared.mu.lock();
                match res {
                    Ok(toks) => {
                        guard.ssd_restored_tokens = Some(match guard.ssd_restored_tokens {
                            Some(prev) => prev.min(toks),
                            None => toks,
                        });
                    }
                    Err(Sm75Error::CapacityUnavailable(msg)) => {
                        tracing::warn!(
                            rank,
                            device_id,
                            error = %msg,
                            "skipping RestoreSsdV5 due to CapacityUnavailable"
                        );
                        guard.ssd_restored_tokens = Some(match guard.ssd_restored_tokens {
                            Some(prev) => prev.min(0),
                            None => 0,
                        });
                    }
                    Err(err) => {
                        if guard.first_error.is_none() {
                            guard.first_error =
                                Some(format!("rank={rank} dev={device_id}: {err}"));
                        }
                    }
                }
                guard.completed_ranks += 1;
                if guard.completed_ranks == shared.world_size {
                    shared.done_cv.notify_one();
                }
                active_gen_cell.store(0, Ordering::Release);
                panic_guard.set_active_gen(0);
                continue;
            }
            WorkerCommand::Step { plan, grammar_hook } => (plan, grammar_hook),
        };

        let hook_res = if grammar_hook.is_some() || last_step_had_grammar {
            let r = model.set_grammar_mask_hook(grammar_hook.as_deref());
            last_step_had_grammar = grammar_hook.is_some();
            r
        } else {
            Ok(())
        };

        let inv_ep = shared.graph_invalidate_epoch.load(Ordering::Acquire);
        if inv_ep != seen_invalidate_epoch {
            cuda_graph.clear();
            warmed_buckets.clear();
            seen_invalidate_epoch = inv_ep;
        }

        let is_precapture =
            !plan.sequences.is_empty() && plan.sequences.iter().all(|s| s.seq_id == 0);
        let step_result = hook_res.and_then(|()| {
            if use_split_decode_graph {
                let proposed_key = model.decode_graph_bucket_key(&plan);
                let needs_warmup = proposed_key.is_some() && !graph_warmed_up;
                let needs_bucket_warmup =
                    proposed_key.is_some_and(|k| !is_precapture && !warmed_buckets.contains(&k));
                let needs_capture = proposed_key.is_some_and(|k| !cuda_graph.has_key(k));
                let consensus = shared.graph_consensus.agree(
                    seen_gen,
                    proposed_key,
                    needs_warmup,
                    needs_bucket_warmup,
                    needs_capture,
                    &shared.poisoned,
                    &shared.shutdown_atomic,
                )?;
                if let Some(bucket_key) = consensus.agreed_key {
                    let stream_raw = model.execution_stream_raw().unwrap_or_else(|| stream.raw());
                    let warmup_ok = if consensus.any_needs_warmup {
                        let w_res = run_lockstep_cuda_alloc(
                            &shared.alloc_barrier,
                            seen_gen,
                            &shared.poisoned,
                            &shared.shutdown_atomic,
                            || {
                                if !graph_warmed_up {
                                    model.warmup_for_cuda_graph()
                                } else {
                                    Ok(())
                                }
                            },
                        );
                        match w_res {
                            Ok(()) => {
                                graph_warmed_up = true;
                                Ok(())
                            }
                            Err(err) => {
                                cuda_graph.clear();
                                warmed_buckets.clear();
                                shared
                                    .graph_invalidate_epoch
                                    .fetch_add(1, Ordering::Release);
                                Err(err)
                            }
                        }
                    } else {
                        Ok(())
                    };
                    warmup_ok.and_then(|()| {
                        if is_precapture {
                            if consensus.any_needs_capture {
                                model.prepare_decode_graph_inputs(&plan)?;
                                // First eager warmup wrapped in `#2032` dual barriers so lazy
                                // kernel attrs / cuBLAS allocs never deadlock peer P2P kernels.
                                let eager_res = run_lockstep_cuda_alloc(
                                    &shared.alloc_barrier,
                                    seen_gen,
                                    &shared.poisoned,
                                    &shared.shutdown_atomic,
                                    || {
                                        model.run_decode_graph_body(&plan)?;
                                        runtime.device_synchronize()
                                    },
                                );
                                if let Err(err) = eager_res {
                                    cuda_graph.clear();
                                    warmed_buckets.clear();
                                    shared
                                        .graph_invalidate_epoch
                                        .fetch_add(1, Ordering::Release);
                                    return Err(err);
                                }
                                let mut did_capture = false;
                                let cap_res = run_lockstep_cuda_alloc(
                                    &shared.alloc_barrier,
                                    seen_gen,
                                    &shared.poisoned,
                                    &shared.shutdown_atomic,
                                    || {
                                        if !cuda_graph.has_key(bucket_key) {
                                            did_capture = true;
                                            unsafe {
                                                cuda_graph.capture_key_on_raw_stream(
                                                    bucket_key,
                                                    stream_raw,
                                                    || model.run_decode_graph_body(&plan),
                                                )
                                            }
                                        } else {
                                            Ok(())
                                        }
                                    },
                                );
                                if let Err(err) = cap_res {
                                    cuda_graph.clear();
                                    warmed_buckets.clear();
                                    shared
                                        .graph_invalidate_epoch
                                        .fetch_add(1, Ordering::Release);
                                    return Err(err);
                                }
                                warmed_buckets.insert(bucket_key);
                                if did_capture {
                                    shared.total_graph_captures.fetch_add(1, Ordering::Relaxed);
                                }
                            }
                            Ok(ForwardOutput::default())
                        } else {
                            model.prepare_decode_graph_inputs(&plan)?;
                            if consensus.any_needs_bucket_warmup {
                                // First time any rank sees this bucket: run 1 eager warmup on ALL
                                // ranks inside `#2032` dual barriers so lazy `cudaFuncSetAttribute`
                                // / cuBLAS allocs never collide with peer P2P kernels and every rank
                                // populates fresh outputs for `finish_decode_graph_outputs`.
                                let eager_res = run_lockstep_cuda_alloc(
                                    &shared.alloc_barrier,
                                    seen_gen,
                                    &shared.poisoned,
                                    &shared.shutdown_atomic,
                                    || {
                                        model.run_decode_graph_body(&plan)?;
                                        runtime.device_synchronize()
                                    },
                                );
                                if let Err(err) = eager_res {
                                    cuda_graph.clear();
                                    warmed_buckets.clear();
                                    shared
                                        .graph_invalidate_epoch
                                        .fetch_add(1, Ordering::Release);
                                    return Err(err);
                                }
                                let out = model.finish_decode_graph_outputs(&plan)?;
                                warmed_buckets.insert(bucket_key);
                                Ok(out)
                            } else if consensus.any_needs_capture {
                                // Capture pure GPU kernel body on the model's REAL execution stream
                                // under `#2032` dual barriers; clear all ranks on any error.
                                let mut did_capture = false;
                                let cap_res = run_lockstep_cuda_alloc(
                                    &shared.alloc_barrier,
                                    seen_gen,
                                    &shared.poisoned,
                                    &shared.shutdown_atomic,
                                    || {
                                        if !cuda_graph.has_key(bucket_key) {
                                            did_capture = true;
                                            unsafe {
                                                cuda_graph.capture_key_on_raw_stream(
                                                    bucket_key,
                                                    stream_raw,
                                                    || model.run_decode_graph_body(&plan),
                                                )
                                            }
                                        } else {
                                            Ok(())
                                        }
                                    },
                                );
                                if let Err(err) = cap_res {
                                    cuda_graph.clear();
                                    warmed_buckets.clear();
                                    shared
                                        .graph_invalidate_epoch
                                        .fetch_add(1, Ordering::Release);
                                    return Err(err);
                                }
                                if did_capture {
                                    shared.total_graph_captures.fetch_add(1, Ordering::Relaxed);
                                }
                                unsafe {
                                    cuda_graph.replay_key_on_raw_stream(bucket_key, stream_raw)?;
                                }
                                shared.total_graph_replays.fetch_add(1, Ordering::Relaxed);
                                model.finish_decode_graph_outputs(&plan)
                            } else {
                                // Steady-state replay: ZERO alloc barrier, ZERO alloc, NEVER call forward_step!
                                unsafe {
                                    cuda_graph.replay_key_on_raw_stream(bucket_key, stream_raw)?;
                                }
                                shared.total_graph_replays.fetch_add(1, Ordering::Relaxed);
                                model.finish_decode_graph_outputs(&plan)
                            }
                        }
                    })
                } else {
                    if rank == 0 && consensus.diverged {
                        tracing::warn!(
                            step_gen = seen_gen,
                            rank0_key = ?proposed_key,
                            "decode_graph_bucket_key diverged across TP ranks; falling back to eager on all ranks"
                        );
                    }
                    if is_precapture {
                        let newly_captured = run_lockstep_cuda_alloc(
                            &shared.alloc_barrier,
                            seen_gen,
                            &shared.poisoned,
                            &shared.shutdown_atomic,
                            || model.precapture_internal_decode_graph(&plan),
                        )?;
                        if newly_captured > 0 {
                            shared
                                .total_graph_captures
                                .fetch_add(newly_captured, Ordering::Relaxed);
                        }
                        Ok(ForwardOutput::default())
                    } else {
                        model.forward_step(&plan)
                    }
                }
            } else if is_precapture {
                Ok(ForwardOutput::default())
            } else if use_mock_whole_step_graph && plan.is_pure_decode {
                let proposed_bucket = cuda_graph.select_bucket(plan.total_tokens.max(1));
                let proposed_key = proposed_bucket.map(|b| b as usize);
                let needs_capture = proposed_bucket.is_some_and(|b| !cuda_graph.has_bucket(b));
                let consensus = shared.graph_consensus.agree(
                    seen_gen,
                    proposed_key,
                    false,
                    false,
                    needs_capture,
                    &shared.poisoned,
                    &shared.shutdown_atomic,
                )?;
                if let (Some(bucket), Some(_agreed)) = (proposed_bucket, consensus.agreed_key) {
                    if consensus.any_needs_capture {
                        let mut captured: Option<ForwardOutput> = None;
                        let mut did_capture = false;
                        let cap_res = run_lockstep_cuda_alloc(
                            &shared.alloc_barrier,
                            seen_gen,
                            &shared.poisoned,
                            &shared.shutdown_atomic,
                            || {
                                if !cuda_graph.has_bucket(bucket) {
                                    did_capture = true;
                                    cuda_graph.capture_bucket(bucket, &stream, |_s| {
                                        captured = Some(model.forward_step(&plan)?);
                                        Ok(())
                                    })
                                } else {
                                    Ok(())
                                }
                            },
                        );
                        match cap_res {
                            Ok(()) => {
                                if did_capture {
                                    shared.total_graph_captures.fetch_add(1, Ordering::Relaxed);
                                    captured.ok_or_else(|| {
                                        Sm75Error::Internal(
                                            "CUDA graph capture did not produce ForwardOutput"
                                                .to_string(),
                                        )
                                    })
                                } else {
                                    cuda_graph.replay_bucket(bucket, &stream)?;
                                    shared.total_graph_replays.fetch_add(1, Ordering::Relaxed);
                                    model.forward_step(&plan)
                                }
                            }
                            Err(e) => {
                                cuda_graph.clear();
                                warmed_buckets.clear();
                                shared
                                    .graph_invalidate_epoch
                                    .fetch_add(1, Ordering::Release);
                                Err(e)
                            }
                        }
                    } else {
                        match cuda_graph.replay_bucket(bucket, &stream) {
                            Ok(()) => {
                                shared.total_graph_replays.fetch_add(1, Ordering::Relaxed);
                                // MockCpu-only whole-step graph test path (no split GPU hooks).
                                model.forward_step(&plan)
                            }
                            Err(e) => Err(e),
                        }
                    }
                } else {
                    if rank == 0 && consensus.diverged {
                        tracing::warn!(
                            step_gen = seen_gen,
                            rank0_bucket = ?proposed_bucket,
                            "mock CUDA graph bucket diverged across TP ranks; falling back to eager on all ranks"
                        );
                    }
                    model.forward_step(&plan)
                }
            } else {
                model.forward_step(&plan)
            }
        });

        if step_result.is_ok() && use_mock_whole_step_graph {
            let _ = stream.synchronize();
        }
        if step_result.is_err() {
            shared.alloc_barrier.abort_gen(seen_gen);
            shared.graph_consensus.abort_gen(seen_gen);
        }

        let mut guard = shared.mu.lock();
        match step_result {
            Ok(out) => {
                if rank == 0 {
                    guard.rank0_output = Some(out);
                }
            }
            Err(err) => {
                if guard.first_error.is_none() {
                    guard.first_error = Some(format!("rank={rank} dev={device_id}: {err}"));
                }
            }
        }
        guard.completed_ranks += 1;
        if guard.completed_ranks == shared.world_size {
            shared.done_cv.notify_one();
        }
        drop(guard);
        active_gen_cell.store(0, Ordering::Release);
        panic_guard.set_active_gen(0);
    }

    panic_guard.disarm();
    // Keep `_blocking_guard` alive until thread exit.
    drop(blocking_guard);
}
