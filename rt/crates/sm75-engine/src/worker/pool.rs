//! `WorkerPool` lifecycle, step dispatch/wait, checkpointing, DMA, and queries.

use super::thread::worker_thread_main;
use super::topology::{parse_pix_group_size_override, P2pDomainTopology, RankTopologyInfo};
use super::{
    checkpoint_export_admitted, encode_pool3_ckpt_state_slot, resolve_worker_spin_us,
    BroadcastState, GpuWorkerThread, InFlightStep, RankCaches, WorkerCommand, WorkerInitInfo,
    WorkerPool,
};
use parking_lot::RwLock;
use sm75_core::{
    DecodedImage, ForwardOutput, GrammarMaskHook, KvBlockDmaOp, ModelArch, PackCacheStatus,
    Pool3OpKind, Result, SamplingParams, SequenceStep, Sm75Config, Sm75Error, StepPlan,
    DEFAULT_PLE_PAD_TOKEN_ID,
};
use sm75_cuda::{CudaRuntime, NcclComm, P2pTopologyMatrix};
use sm75_loader::PinnedEngramTable;
use sm75_models::{KvPoolAddrs, RealPleDiskTable, Sm75AotLibrary, TpSyncState};
use sm75_vision::{
    spawn_preencode_vision, Qwen3VisionTransformer, VisionEmbedCache, VisionPreencodeHandle,
};
use std::any::Any;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc as std_mpsc, Arc};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

impl WorkerPool {
    /// Probe P2P topology, enable GPU peer links, and spawn `device_ids.len()` dedicated GPU
    /// worker threads (each with its own `BlockingSyncGuard` and `ThreadLocalCudaGraph`).
    pub fn spawn(
        config: Sm75Config,
        device_ids: Vec<i32>,
        runtime: Arc<CudaRuntime>,
        aot: Option<Arc<Sm75AotLibrary>>,
        engram_table: Option<Arc<PinnedEngramTable>>,
        kv_pools: KvPoolAddrs,
    ) -> Result<Self> {
        Self::spawn_with_options(
            config,
            device_ids,
            runtime,
            aot,
            engram_table,
            kv_pools,
            None,
            false,
        )
    }

    /// Spawn `device_ids.len()` dedicated GPU worker threads concurrently with optional shared
    /// `Arc<RealPleDiskTable>` and parallel 40-layer real Safetensors weight loading.
    #[allow(clippy::too_many_arguments)]
    pub fn spawn_with_options(
        config: Sm75Config,
        device_ids: Vec<i32>,
        runtime: Arc<CudaRuntime>,
        aot: Option<Arc<Sm75AotLibrary>>,
        engram_table: Option<Arc<PinnedEngramTable>>,
        kv_pools: KvPoolAddrs,
        real_ple_table: Option<Arc<RealPleDiskTable>>,
        load_real_weights: bool,
    ) -> Result<Self> {
        Self::spawn_with_caches(
            config,
            device_ids,
            runtime,
            aot,
            engram_table,
            kv_pools,
            real_ple_table,
            load_real_weights,
            &[],
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn spawn_with_caches(
        config: Sm75Config,
        device_ids: Vec<i32>,
        runtime: Arc<CudaRuntime>,
        aot: Option<Arc<Sm75AotLibrary>>,
        engram_table: Option<Arc<PinnedEngramTable>>,
        kv_pools: KvPoolAddrs,
        real_ple_table: Option<Arc<RealPleDiskTable>>,
        load_real_weights: bool,
        caches: &[RankCaches],
    ) -> Result<Self> {
        if device_ids.is_empty() {
            return Err(Sm75Error::InvalidConfig(
                "WorkerPool requires at least 1 GPU device_id".to_string(),
            ));
        }
        for &dev in &device_ids {
            let _ = runtime.device_info(dev)?;
        }

        // Probe N×N GPU P2P peer-access matrix + 2-level PIX/NODE domains (4×T10 pairs / 8×T10 dual-RC quads).
        let pix_override =
            parse_pix_group_size_override(std::env::var("SM75_PIX_GROUP_SIZE").ok().as_deref());
        let (mut p2p_topology, _) = P2pDomainTopology::probe_with_override(
            &runtime,
            &device_ids,
            config.topology.dcp,
            pix_override,
        )?;
        let enabled_links = p2p_topology.enable_all_peers(&runtime)?;
        // Contract 2.1.3: Verify real SM UVA remote-store reachability via `sm75_p2p_sm_uva_canary`
        // BEFORE recomputing `domain_topology`, so Copy-Engine-only boards fail over cleanly to NCCL.
        let sm_uva_canary_ok = if let Some(ref aot_lib) = aot {
            if aot_lib.has_p2p_sm_uva_canary() {
                p2p_topology.verify_sm_uva_canary_with(&runtime, |ptr, pat, stream| unsafe {
                    aot_lib.p2p_sm_uva_canary(ptr, pat, stream.raw())
                })
            } else {
                true
            }
        } else {
            true
        };
        // G03: Recompute `domain_topology` AFTER `enable_all_peers` + SM UVA canary completes so any
        // silicon-probe downgrades are reflected in `all_pairs_connected` / `pix_group_size` (never stale!).
        let domain_topology = P2pDomainTopology::from_topology_matrix(
            &p2p_topology,
            config.topology.dcp,
            pix_override,
        )?;
        if domain_topology.pix_group_size != p2p_topology.pix_group_size() {
            p2p_topology = p2p_topology.with_pix_group_size(domain_topology.pix_group_size as usize);
        }
        let pix_group_size = domain_topology.pix_group_size;
        let p2p_all_pairs_ok = domain_topology.all_pairs_connected;
        let intra_pix_dcp_ok = config.topology.dcp > 1
            && p2p_topology.intra_pix_dcp_connected(config.topology.dcp as usize);

        tracing::info!(
            world_size = device_ids.len(),
            devices = ?device_ids,
            pix_group_size,
            node_group_size = domain_topology.node_group_size,
            node_group_count = domain_topology.node_group_count,
            switchtec_pair_size = domain_topology.switchtec_pair_size,
            dual_root_complex = domain_topology.dual_root_complex,
            dcp_size = domain_topology.dcp_size,
            dcp_intra_pix = domain_topology.dcp_intra_pix,
            intra_pix_dcp_ok,
            intra_pix_all_connected = domain_topology.intra_pix_all_connected,
            cross_node_all_connected = domain_topology.cross_node_all_connected,
            enabled_p2p_links = enabled_links,
            sm_uva_canary_ok,
            p2p_all_pairs_ok,
            has_nccl = runtime.has_nccl(),
            load_real_weights,
            "probed GPU P2P topology matrix and 2-level PIX+NODE domains for WorkerPool"
        );

        // Initialize per-rank NCCL communicators (used strictly on eager prefill > 128 tokens, NEVER inside decode graphs).
        // CRITICAL: On RealCuda, NEVER attach a mock/null NcclComm when libnccl.so.2 is absent (calling it on real
        // GPU device pointers would invoke host memcpy and segfault!). Fall back cleanly to chunked Direct UVA P2P.
        let mut nccl_comms: Vec<Option<NcclComm>> = if device_ids.len() > 1 {
            if runtime.is_mock() {
                runtime
                    .init_nccl_comms(&device_ids)?
                    .into_iter()
                    .map(Some)
                    .collect()
            } else if runtime.has_nccl() {
                match runtime.init_nccl_comms(&device_ids) {
                    Ok(comms) => comms.into_iter().map(Some).collect(),
                    Err(err) if p2p_all_pairs_ok => {
                        tracing::warn!(
                            error = %err,
                            "NCCL init failed; falling back to chunked Direct UVA P2P AllReduce for all batch sizes"
                        );
                        (0..device_ids.len()).map(|_| None).collect()
                    }
                    Err(err) => return Err(err),
                }
            } else if p2p_all_pairs_ok {
                tracing::info!(
                    "libnccl.so.2 not loaded; using Direct UVA P2P AllReduce (chunked for large prefill)"
                );
                (0..device_ids.len()).map(|_| None).collect()
            } else {
                return Err(Sm75Error::Cuda {
                    code: -1,
                    msg: format!(
                        "TP={} requires either full GPU P2P connectivity or libnccl.so.2",
                        device_ids.len()
                    ),
                });
            }
        } else {
            vec![None]
        };

        let world_size = device_ids.len();
        let worker_spin_us = resolve_worker_spin_us();
        let shared = Arc::new(BroadcastState::new(world_size));
        let tp_sync = TpSyncState::new(world_size);

        // CRITICAL: Spawn ALL `world_size` threads FIRST before waiting on `init_rx`, so:
        // 1. All ranks participate in `TpSyncState::register_and_exchange_p2p` without deadlock!
        // 2. All 4 GPUs load their 40-layer real weights IN PARALLEL!
        let mut pending: Vec<(u32, i32, JoinHandle<()>, std_mpsc::Receiver<Result<WorkerInitInfo>>)> =
            Vec::with_capacity(world_size);
        for (rank_idx, &device_id) in device_ids.iter().enumerate() {
            let rank = rank_idx as u32;
            let rank_topo = domain_topology.ranks[rank_idx].clone();
            let cfg_clone = config.clone();
            let rt_clone = Arc::clone(&runtime);
            let aot_clone = aot.clone();
            let engram_clone = engram_table.clone();
            let rank_caches = caches.get(rank_idx).cloned();
            let ple_clone = if config.arch == ModelArch::Qwen4Moe35BA3B {
                real_ple_table.clone()
            } else {
                None
            };
            let tp_sync_clone = Arc::clone(&tp_sync);
            let shared_clone = Arc::clone(&shared);
            let nccl_comm = nccl_comms[rank_idx].take();
            let (init_tx, init_rx) = std_mpsc::channel::<Result<WorkerInitInfo>>();

            let thread_name = format!("sm75-gpu-r{rank}-d{device_id}");
            let handle = match thread::Builder::new().name(thread_name).spawn(move || {
                worker_thread_main(
                    rank,
                    device_id,
                    cfg_clone,
                    rt_clone,
                    aot_clone,
                    engram_clone,
                    ple_clone,
                    rank_caches,
                    kv_pools,
                    rank_topo,
                    intra_pix_dcp_ok,
                    nccl_comm,
                    tp_sync_clone,
                    load_real_weights,
                    worker_spin_us,
                    shared_clone,
                    init_tx,
                );
            }) {
                Ok(h) => h,
                Err(e) => {
                    shared.shutdown_atomic.store(true, Ordering::Release);
                    shared.alloc_barrier.abort_all();
                    shared.graph_consensus.abort_all();
                    {
                        let mut g = shared.mu.lock();
                        g.shutdown = true;
                        shared.work_cv.notify_all();
                    }
                    for (_, _, h, _) in pending {
                        let _ = h.join();
                    }
                    return Err(Sm75Error::Internal(format!(
                        "failed to spawn GPU worker thread rank={rank} dev={device_id}: {e}"
                    )));
                }
            };
            pending.push((rank, device_id, handle, init_rx));
        }

        let mut workers = Vec::with_capacity(world_size);
        let mut pack_cache_status: Option<PackCacheStatus> = None;
        let mut first_err: Option<Sm75Error> = None;
        let mut failed_handles: Vec<JoinHandle<()>> = Vec::new();
        for (rank, device_id, handle, init_rx) in pending {
            match init_rx.recv() {
                Ok(Ok(info)) => {
                    if rank == 0 {
                        pack_cache_status = info.pack_cache_status;
                    }
                    let rank_topo = domain_topology.ranks[rank as usize].clone();
                    workers.push(GpuWorkerThread {
                        rank,
                        device_id,
                        topology: rank_topo,
                        blocking_sync_enabled: info.blocking_sync_enabled,
                        allocated_kv_blocks: info.allocated_kv_blocks,
                        weights_vram_bytes: info.weights_vram_bytes,
                        kv_vram_bytes: info.kv_vram_bytes,
                        kv_block_payload_bytes_per_rank: info.kv_block_payload_bytes_per_rank,
                        join_handle: Some(handle),
                    });
                }
                Ok(Err(err)) => {
                    if first_err.is_none() {
                        first_err = Some(err);
                    }
                    failed_handles.push(handle);
                }
                Err(_) => {
                    if first_err.is_none() {
                        first_err = Some(Sm75Error::Internal(format!(
                            "GPU worker rank={rank} exited unexpectedly during initialization"
                        )));
                    }
                    failed_handles.push(handle);
                }
            }
        }

        if let Some(err) = first_err {
            shared.shutdown_atomic.store(true, Ordering::Release);
            shared.alloc_barrier.abort_all();
            shared.graph_consensus.abort_all();
            {
                let mut g = shared.mu.lock();
                g.shutdown = true;
                shared.work_cv.notify_all();
                shared.done_cv.notify_all();
                shared.idle_cv.notify_all();
            }
            for h in failed_handles {
                let _ = h.join();
            }
            for mut w in workers {
                w.join();
            }
            return Err(err);
        }

        let min_allocated_kv_blocks = workers
            .iter()
            .filter_map(|w| w.allocated_kv_blocks)
            .min();
        let kv_block_payload_bytes_per_rank = workers
            .iter()
            .map(|w| w.kv_block_payload_bytes_per_rank)
            .min()
            .unwrap_or(0);

        let pool = Self {
            device_ids,
            p2p_topology,
            domain_topology,
            shared,
            workers,
            min_allocated_kv_blocks,
            kv_block_payload_bytes_per_rank,
            pack_cache_status,
            vision_embed_cache: RwLock::new(None),
            worker_spin_us,
            shut_down: AtomicBool::new(false),
        };
        let _ = pool.wait_until_all_idle(Duration::from_secs(2));

        let disable_graph_for_profile =
            std::env::var("SM75_PROFILE_DISABLE_GRAPH").as_deref() == Ok("1");
        if load_real_weights
            && config.enable_cuda_graph
            && !runtime.is_mock()
            && !disable_graph_for_profile
        {
            pool.precapture_decode_graphs(&config)?;
            let _ = pool.wait_until_all_idle(Duration::from_secs(2));
        }

        Ok(pool)
    }

    /// Startup decode CUDA Graph pre-capture across all TP ranks in lockstep, eliminating first-request
    /// cold-capture latency spikes for C=1/C=2/C=4 greedy/stochastic decode & speculative verify.
    fn precapture_decode_graphs(&self, config: &Sm75Config) -> Result<()> {
        let t0 = Instant::now();
        let max_s = (config.max_num_seqs as usize).clamp(1, 64);
        let spec_k = config.spec_mode.num_draft_tokens() as usize;

        let mut shapes: Vec<(usize, usize, bool)> = Vec::new();
        for bs in [1usize, 2, 4] {
            if bs <= max_s {
                shapes.push((bs, 1, true));
            }
        }
        shapes.push((1, 1, false));
        if spec_k > 0 {
            let vlen = spec_k + 1;
            if vlen <= 64 {
                shapes.push((1, vlen, true));
                shapes.push((1, vlen, false));
            }
            if max_s >= 4 && 4 * vlen <= 64 {
                shapes.push((4, vlen, true));
            }
        }

        let before = self.total_graph_captures();
        let has_gdn = config.geometry().num_gdn_layers > 0;
        for (num_seqs, toks_per_seq, greedy) in shapes {
            let sampling = if greedy {
                SamplingParams {
                    temperature: 0.0,
                    top_p: 1.0,
                    top_k: 1,
                    repetition_penalty: 1.0,
                    ..Default::default()
                }
            } else {
                SamplingParams {
                    temperature: 0.6,
                    top_p: 0.95,
                    top_k: 20,
                    repetition_penalty: 1.0,
                    ..Default::default()
                }
            };
            let mut sequences = Vec::with_capacity(num_seqs);
            for s in 0..num_seqs {
                sequences.push(SequenceStep {
                    seq_id: 0, // Sentinel ID (real requests start at seq_id=1); auto-resets slot on first real req
                    token_ids: vec![1u32; toks_per_seq],
                    context_len: (4 + toks_per_seq) as u32,
                    is_prefill: false,
                    is_final_prefill_chunk: true,
                    block_table: vec![0i32],
                    slot_mapping: (4i64..(4 + toks_per_seq) as i64).collect(),
                    gdn_state_slot: if has_gdn { s as i32 } else { -1 },
                    swa_ring_slot: if has_gdn { -1 } else { s as i32 },
                    penalty_prefix: Vec::new(),
                    ckpt_offset: -1,
                    ckpt_slot: -1,
                    prev_accepted_slot_idx: 0,
                    ple_prev2_tokens: [DEFAULT_PLE_PAD_TOKEN_ID; 2],
                    draft_token_ids: Vec::new(),
                    draft_tokens: if toks_per_seq > 1 {
                        vec![1u32; toks_per_seq - 1]
                    } else {
                        Vec::new()
                    },
                    sampling: sampling.clone(),
                    vision_token_positions: Vec::new(),
                    mrope_position_delta: 0,
                });
            }
            let plan = StepPlan {
                step_id: 0,
                sequences,
                total_tokens: (num_seqs * toks_per_seq) as u32,
                is_pure_decode: true,
                spec_k: if toks_per_seq > 1 {
                    (toks_per_seq - 1) as u32
                } else {
                    0
                },
                vision: None,
            };
            self.execute_step(Arc::new(plan))?;
        }

        let captured = self.total_graph_captures().saturating_sub(before);
        tracing::info!(
            world_size = self.shared.world_size,
            captured_graphs = captured,
            elapsed_ms = format_args!("{:.1}", t0.elapsed().as_secs_f64() * 1000.0),
            "startup decode CUDA Graph pre-capture completed"
        );
        Ok(())
    }

    /// Broadcast `Arc<StepPlan>` to all TP ranks concurrently and return rank-0 `ForwardOutput`.
    pub fn execute_step(&self, plan: Arc<StepPlan>) -> Result<ForwardOutput> {
        let inflight = self.dispatch_step_with_grammar(plan, None)?;
        self.wait_step(inflight)
    }

    /// Broadcast `Arc<StepPlan>` together with an optional per-slot `GrammarMaskHook` and wait
    /// for rank-0 `ForwardOutput`.
    pub fn execute_step_with_grammar(
        &self,
        plan: Arc<StepPlan>,
        grammar_hook: Option<Arc<GrammarMaskHook>>,
    ) -> Result<ForwardOutput> {
        let inflight = self.dispatch_step_with_grammar(plan, grammar_hook)?;
        self.wait_step(inflight)
    }

    /// Non-blocking Phase-B dispatch returning an `InFlightStep` handle so the island coordinator
    /// can overlap deferred SSE sends, metrics updates, and inbox polling with GPU execution.
    pub fn dispatch_step(&self, plan: Arc<StepPlan>) -> Result<InFlightStep> {
        self.dispatch_step_with_grammar(plan, None)
    }

    /// Non-blocking Phase-B dispatch attaching an optional `GrammarMaskHook` in the same wakeup.
    pub fn dispatch_step_with_grammar(
        &self,
        plan: Arc<StepPlan>,
        grammar_hook: Option<Arc<GrammarMaskHook>>,
    ) -> Result<InFlightStep> {
        if self.shut_down.load(Ordering::Acquire) {
            return Err(Sm75Error::Internal(
                "WorkerPool::execute_step called after shutdown".to_string(),
            ));
        }
        if self.shared.poisoned.load(Ordering::Acquire) {
            let msg = self
                .shared
                .mu
                .lock()
                .first_error
                .clone()
                .unwrap_or_else(|| "WorkerPool is poisoned by a worker panic".to_string());
            return Err(Sm75Error::Internal(msg));
        }

        let mut guard = self.shared.mu.lock();
        if guard.shutdown {
            return Err(Sm75Error::Internal(
                "WorkerPool is shutting down".to_string(),
            ));
        }
        if guard.poisoned || self.shared.poisoned.load(Ordering::Acquire) {
            let msg = guard
                .first_error
                .clone()
                .unwrap_or_else(|| "WorkerPool is poisoned by a worker panic".to_string());
            return Err(Sm75Error::Internal(msg));
        }

        let is_precapture =
            !plan.sequences.is_empty() && plan.sequences.iter().all(|s| s.seq_id == 0);
        let next_gen = guard.generation + 1;
        guard.generation = next_gen;
        guard.command = Some(WorkerCommand::Step { plan, grammar_hook });
        guard.completed_ranks = 0;
        guard.rank0_output = None;
        guard.pool3_completed = None;
        guard.kv_dma_bytes_per_op.clear();
        guard.ssd_exported_ranks = 0;
        guard.ssd_restored_tokens = None;
        guard.first_error = None;
        self.shared.generation.store(next_gen, Ordering::Release);
        self.shared.work_cv.notify_all();
        Ok(InFlightStep {
            generation: next_gen,
            is_precapture,
        })
    }

    /// Wait for a previously dispatched `InFlightStep`, returning immediately with `Err` if any
    /// worker panics (`poisoned` / `failed_gen`) or shuts down.
    pub fn wait_step(&self, inflight: InFlightStep) -> Result<ForwardOutput> {
        let mut guard = self.shared.mu.lock();
        while guard.completed_ranks < self.shared.world_size
            && !guard.shutdown
            && !guard.poisoned
            && !self.shared.poisoned.load(Ordering::Acquire)
            && self.shared.failed_gen.load(Ordering::Acquire) != inflight.generation
        {
            self.shared.done_cv.wait(&mut guard);
        }

        let is_poisoned = guard.poisoned
            || self.shared.poisoned.load(Ordering::Acquire)
            || self.shared.failed_gen.load(Ordering::Acquire) == inflight.generation;
        let aborted = guard.shutdown && guard.completed_ranks < self.shared.world_size;
        let err = guard.first_error.take();
        let output = guard.rank0_output.take();
        guard.command = None;
        drop(guard);

        if let Some(msg) = err {
            return Err(Sm75Error::Internal(msg));
        }
        if is_poisoned {
            return Err(Sm75Error::Internal(format!(
                "WorkerPool poisoned during step generation {}",
                inflight.generation
            )));
        }
        if aborted {
            return Err(Sm75Error::Internal(
                "WorkerPool shut down during execute_step".to_string(),
            ));
        }
        if !inflight.is_precapture {
            self.shared
                .total_steps_executed
                .fetch_add(1, Ordering::Relaxed);
        }
        output.ok_or_else(|| {
            Sm75Error::Internal("WorkerPool step completed without rank-0 ForwardOutput".to_string())
        })
    }

    /// Broadcast Pool3 recurrent checkpoint operations (`Save`/`Restore`/`Evict`) to all TP
    /// worker ranks in lockstep outside CUDA Graph capture.
    pub fn execute_pool3_ops(&self, ops: &[Pool3OpKind]) -> Result<usize> {
        self.execute_pool3_ops_with_snapshots(ops).map(|r| r.0)
    }

    pub(crate) fn execute_pool3_ops_with_snapshots(
        &self,
        ops: &[Pool3OpKind],
    ) -> Result<(usize, Vec<(u32, std::sync::Weak<()>)>)> {
        if ops.is_empty() {
            return Ok((0, Vec::new()));
        }
        self.checkpoint_command(WorkerCommand::ExecutePool3Ops(Arc::new(ops.to_vec())))
    }

    pub(crate) fn swa_boundary(
        &self,
        slot: i32,
        tokens: usize,
        payload: Arc<[std::sync::OnceLock<Vec<u8>>]>,
        save: bool,
    ) -> Result<bool> {
        if payload.len() != self.shared.world_size || slot < 0 || tokens == 0 {
            return Ok(false);
        }
        self.checkpoint_command(WorkerCommand::SwaBoundary { slot, tokens, payload, save })
            .map(|(min_completed, _)| min_completed == 1)
    }

    fn checkpoint_command(
        &self,
        command: WorkerCommand,
    ) -> Result<(usize, Vec<(u32, std::sync::Weak<()>)>)> {
        if self.shut_down.load(Ordering::Acquire) {
            return Err(Sm75Error::Internal(
                "WorkerPool::execute_pool3_ops called after shutdown".to_string(),
            ));
        }
        if self.shared.poisoned.load(Ordering::Acquire) {
            let msg = self
                .shared
                .mu
                .lock()
                .first_error
                .clone()
                .unwrap_or_else(|| "WorkerPool is poisoned by a worker panic".to_string());
            return Err(Sm75Error::Internal(msg));
        }

        let mut guard = self.shared.mu.lock();
        if guard.shutdown {
            return Err(Sm75Error::Internal(
                "WorkerPool is shutting down".to_string(),
            ));
        }
        if guard.poisoned || self.shared.poisoned.load(Ordering::Acquire) {
            let msg = guard
                .first_error
                .clone()
                .unwrap_or_else(|| "WorkerPool is poisoned by a worker panic".to_string());
            return Err(Sm75Error::Internal(msg));
        }

        let next_gen = guard.generation + 1;
        guard.generation = next_gen;
        guard.pool3_snapshots.clear();
        guard.command = Some(command);
        guard.completed_ranks = 0;
        guard.rank0_output = None;
        guard.pool3_completed = None;
        guard.kv_dma_bytes_per_op.clear();
        guard.ssd_exported_ranks = 0;
        guard.ssd_restored_tokens = None;
        guard.first_error = None;
        self.shared.generation.store(next_gen, Ordering::Release);
        self.shared.work_cv.notify_all();

        while guard.completed_ranks < self.shared.world_size
            && !guard.shutdown
            && !guard.poisoned
            && !self.shared.poisoned.load(Ordering::Acquire)
            && self.shared.failed_gen.load(Ordering::Acquire) != next_gen
        {
            self.shared.done_cv.wait(&mut guard);
        }

        let is_poisoned = guard.poisoned
            || self.shared.poisoned.load(Ordering::Acquire)
            || self.shared.failed_gen.load(Ordering::Acquire) == next_gen;
        let aborted = guard.shutdown && guard.completed_ranks < self.shared.world_size;
        let err = guard.first_error.take();
        let snapshots = std::mem::take(&mut guard.pool3_snapshots);
        let completed = guard.pool3_completed.take();
        guard.command = None;
        drop(guard);

        if let Some(msg) = err {
            return Err(Sm75Error::Internal(msg));
        }
        if is_poisoned {
            return Err(Sm75Error::Internal(format!(
                "WorkerPool poisoned during execute_pool3_ops generation {next_gen}"
            )));
        }
        if aborted {
            return Err(Sm75Error::Internal(
                "WorkerPool shut down during execute_pool3_ops".to_string(),
            ));
        }
        Ok((completed.unwrap_or(0), snapshots))
    }

    /// Broadcast physical KV block pinned-DMA transfers (`GpuToCpu`/`CpuToGpu`) to all TP ranks
    /// in lockstep, summing actual transferred bytes per op across all ranks and returning the
    /// first rank error atomically if any rank fails.
    pub fn execute_kv_block_dma(&self, ops: &[KvBlockDmaOp]) -> Result<Vec<usize>> {
        if ops.is_empty() {
            return Ok(Vec::new());
        }
        if self.shut_down.load(Ordering::Acquire) {
            return Err(Sm75Error::Internal(
                "WorkerPool::execute_kv_block_dma called after shutdown".to_string(),
            ));
        }
        if self.shared.poisoned.load(Ordering::Acquire) {
            let msg = self
                .shared
                .mu
                .lock()
                .first_error
                .clone()
                .unwrap_or_else(|| "WorkerPool is poisoned by a worker panic".to_string());
            return Err(Sm75Error::Internal(msg));
        }

        let mut guard = self.shared.mu.lock();
        if guard.shutdown {
            return Err(Sm75Error::Internal(
                "WorkerPool is shutting down".to_string(),
            ));
        }
        if guard.poisoned || self.shared.poisoned.load(Ordering::Acquire) {
            let msg = guard
                .first_error
                .clone()
                .unwrap_or_else(|| "WorkerPool is poisoned by a worker panic".to_string());
            return Err(Sm75Error::Internal(msg));
        }

        let next_gen = guard.generation + 1;
        guard.generation = next_gen;
        guard.command = Some(WorkerCommand::ExecuteKvBlockDma(Arc::new(ops.to_vec())));
        guard.completed_ranks = 0;
        guard.rank0_output = None;
        guard.pool3_completed = None;
        guard.kv_dma_bytes_per_op = vec![0usize; ops.len()];
        guard.ssd_exported_ranks = 0;
        guard.ssd_restored_tokens = None;
        guard.first_error = None;
        self.shared.generation.store(next_gen, Ordering::Release);
        self.shared.work_cv.notify_all();

        while guard.completed_ranks < self.shared.world_size
            && !guard.shutdown
            && !guard.poisoned
            && !self.shared.poisoned.load(Ordering::Acquire)
            && self.shared.failed_gen.load(Ordering::Acquire) != next_gen
        {
            self.shared.done_cv.wait(&mut guard);
        }

        let is_poisoned = guard.poisoned
            || self.shared.poisoned.load(Ordering::Acquire)
            || self.shared.failed_gen.load(Ordering::Acquire) == next_gen;
        let aborted = guard.shutdown && guard.completed_ranks < self.shared.world_size;
        let err = guard.first_error.take();
        let bytes_per_op = std::mem::take(&mut guard.kv_dma_bytes_per_op);
        guard.command = None;
        drop(guard);

        if let Some(msg) = err {
            return Err(Sm75Error::Internal(msg));
        }
        if is_poisoned {
            return Err(Sm75Error::Internal(format!(
                "WorkerPool poisoned during execute_kv_block_dma generation {next_gen}"
            )));
        }
        if aborted {
            return Err(Sm75Error::Internal(
                "WorkerPool shut down during execute_kv_block_dma".to_string(),
            ));
        }
        Ok(bytes_per_op)
    }

    /// Broadcast shared L3 V5 SSD store + coordinator handle to every TP rank.
    pub fn attach_shared_ssd_v5(&self, shared: Arc<dyn Any + Send + Sync>) -> Result<()> {
        if self.shut_down.load(Ordering::Acquire) {
            return Err(Sm75Error::Internal(
                "WorkerPool::attach_shared_ssd_v5 called after shutdown".to_string(),
            ));
        }
        if self.shared.poisoned.load(Ordering::Acquire) {
            let msg = self
                .shared
                .mu
                .lock()
                .first_error
                .clone()
                .unwrap_or_else(|| "WorkerPool is poisoned by a worker panic".to_string());
            return Err(Sm75Error::Internal(msg));
        }

        let mut guard = self.shared.mu.lock();
        if guard.shutdown {
            return Err(Sm75Error::Internal(
                "WorkerPool is shutting down".to_string(),
            ));
        }
        if guard.poisoned || self.shared.poisoned.load(Ordering::Acquire) {
            let msg = guard
                .first_error
                .clone()
                .unwrap_or_else(|| "WorkerPool is poisoned by a worker panic".to_string());
            return Err(Sm75Error::Internal(msg));
        }

        let next_gen = guard.generation + 1;
        guard.generation = next_gen;
        guard.command = Some(WorkerCommand::AttachSharedSsdV5 { shared });
        guard.completed_ranks = 0;
        guard.rank0_output = None;
        guard.pool3_completed = None;
        guard.kv_dma_bytes_per_op.clear();
        guard.ssd_exported_ranks = 0;
        guard.ssd_restored_tokens = None;
        guard.first_error = None;
        self.shared.generation.store(next_gen, Ordering::Release);
        self.shared.work_cv.notify_all();

        while guard.completed_ranks < self.shared.world_size
            && !guard.shutdown
            && !guard.poisoned
            && !self.shared.poisoned.load(Ordering::Acquire)
            && self.shared.failed_gen.load(Ordering::Acquire) != next_gen
        {
            self.shared.done_cv.wait(&mut guard);
        }

        let is_poisoned = guard.poisoned
            || self.shared.poisoned.load(Ordering::Acquire)
            || self.shared.failed_gen.load(Ordering::Acquire) == next_gen;
        let aborted = guard.shutdown && guard.completed_ranks < self.shared.world_size;
        let err = guard.first_error.take();
        guard.command = None;
        drop(guard);

        if let Some(msg) = err {
            return Err(Sm75Error::Internal(msg));
        }
        if is_poisoned {
            return Err(Sm75Error::Internal(format!(
                "WorkerPool poisoned during attach_shared_ssd_v5 generation {next_gen}"
            )));
        }
        if aborted {
            return Err(Sm75Error::Internal(
                "WorkerPool shut down during attach_shared_ssd_v5".to_string(),
            ));
        }
        Ok(())
    }

    /// Broadcast non-blocking L3 V5 SSD checkpoint export across all TP ranks using a live
    /// sequence `state_slot` (and/or `swa_ring_slot`).
    /// Returns `Ok(true)` if any rank admitted an SSD export, or every rank admitted
    /// an active GPU snapshot generation; `Ok(false)` on skip / backpressure.
    #[allow(clippy::too_many_arguments)]
    pub fn export_ssd_v5_checkpoint(
        &self,
        identity_key: &str,
        checkpoint_key: &str,
        token_len: u32,
        is_on_grid: bool,
        block_ids: &[i32],
        state_slot: i32,
        swa_ring_slot: i32,
    ) -> Result<bool> {
        self.export_ssd_v5_checkpoint_with_slot_kind(
            identity_key,
            checkpoint_key,
            token_len,
            is_on_grid,
            block_ids,
            state_slot,
            swa_ring_slot,
            false,
        )
    }

    /// Broadcast non-blocking L3 V5 SSD checkpoint export across all TP ranks, distinguishing
    /// a Pool 3 checkpoint bank slot (`is_pool3_ckpt_slot = true`, encoded via
    /// [`encode_pool3_ckpt_state_slot`] so un-updated runners fail closed with `Ok(false)` instead
    /// of reading the wrong live slot) from a live sequence `gdn_state_slot` (`false`).
    /// Returns `Ok(true)` if any rank admitted an SSD export, or every rank admitted
    /// an active GPU snapshot generation; `Ok(false)` on skip / backpressure.
    #[allow(clippy::too_many_arguments)]
    pub fn export_ssd_v5_checkpoint_with_slot_kind(
        &self,
        identity_key: &str,
        checkpoint_key: &str,
        token_len: u32,
        is_on_grid: bool,
        block_ids: &[i32],
        state_slot: i32,
        swa_ring_slot: i32,
        is_pool3_ckpt_slot: bool,
    ) -> Result<bool> {
        if is_pool3_ckpt_slot && encode_pool3_ckpt_state_slot(state_slot).is_none() {
            return Ok(false);
        }
        if self.shut_down.load(Ordering::Acquire) {
            return Err(Sm75Error::Internal(
                "WorkerPool::export_ssd_v5_checkpoint called after shutdown".to_string(),
            ));
        }
        if self.shared.poisoned.load(Ordering::Acquire) {
            let msg = self
                .shared
                .mu
                .lock()
                .first_error
                .clone()
                .unwrap_or_else(|| "WorkerPool is poisoned by a worker panic".to_string());
            return Err(Sm75Error::Internal(msg));
        }

        let mut guard = self.shared.mu.lock();
        if guard.shutdown {
            return Err(Sm75Error::Internal(
                "WorkerPool is shutting down".to_string(),
            ));
        }
        if guard.poisoned || self.shared.poisoned.load(Ordering::Acquire) {
            let msg = guard
                .first_error
                .clone()
                .unwrap_or_else(|| "WorkerPool is poisoned by a worker panic".to_string());
            return Err(Sm75Error::Internal(msg));
        }

        let next_gen = guard.generation + 1;
        guard.generation = next_gen;
        guard.command = Some(WorkerCommand::ExportSsdV5 {
            identity_key: identity_key.to_string(),
            checkpoint_key: checkpoint_key.to_string(),
            token_len,
            is_on_grid,
            block_ids: block_ids.to_vec(),
            state_slot,
            swa_ring_slot,
            is_pool3_ckpt_slot,
        });
        guard.completed_ranks = 0;
        guard.rank0_output = None;
        guard.pool3_completed = None;
        guard.kv_dma_bytes_per_op.clear();
        guard.ssd_exported_ranks = 0;
        guard.ssd_restored_tokens = None;
        guard.first_error = None;
        self.shared.generation.store(next_gen, Ordering::Release);
        self.shared.work_cv.notify_all();

        while guard.completed_ranks < self.shared.world_size
            && !guard.shutdown
            && !guard.poisoned
            && !self.shared.poisoned.load(Ordering::Acquire)
            && self.shared.failed_gen.load(Ordering::Acquire) != next_gen
        {
            self.shared.done_cv.wait(&mut guard);
        }

        let is_poisoned = guard.poisoned
            || self.shared.poisoned.load(Ordering::Acquire)
            || self.shared.failed_gen.load(Ordering::Acquire) == next_gen;
        let aborted = guard.shutdown && guard.completed_ranks < self.shared.world_size;
        let err = guard.first_error.take();
        let exported = checkpoint_export_admitted(
            checkpoint_key,
            guard.ssd_exported_ranks,
            self.shared.world_size,
        );
        guard.command = None;
        drop(guard);

        if let Some(msg) = err {
            return Err(Sm75Error::Internal(msg));
        }
        if is_poisoned {
            return Err(Sm75Error::Internal(format!(
                "WorkerPool poisoned during export_ssd_v5_checkpoint generation {next_gen}"
            )));
        }
        if aborted {
            return Err(Sm75Error::Internal(
                "WorkerPool shut down during export_ssd_v5_checkpoint".to_string(),
            ));
        }
        Ok(exported)
    }

    /// Broadcast L3 V5 SSD checkpoint restore across all TP ranks.
    /// Returns the minimum restored token count across all ranks (`0` on miss / skip).
    #[allow(clippy::too_many_arguments)]
    pub fn restore_ssd_v5_checkpoint(
        &self,
        identity_key: &str,
        checkpoint_key: &str,
        token_len: u32,
        block_ids: &[i32],
        state_slot: i32,
        swa_ring_slot: i32,
    ) -> Result<u32> {
        if self.shut_down.load(Ordering::Acquire) {
            return Err(Sm75Error::Internal(
                "WorkerPool::restore_ssd_v5_checkpoint called after shutdown".to_string(),
            ));
        }
        if self.shared.poisoned.load(Ordering::Acquire) {
            let msg = self
                .shared
                .mu
                .lock()
                .first_error
                .clone()
                .unwrap_or_else(|| "WorkerPool is poisoned by a worker panic".to_string());
            return Err(Sm75Error::Internal(msg));
        }

        let mut guard = self.shared.mu.lock();
        if guard.shutdown {
            return Err(Sm75Error::Internal(
                "WorkerPool is shutting down".to_string(),
            ));
        }
        if guard.poisoned || self.shared.poisoned.load(Ordering::Acquire) {
            let msg = guard
                .first_error
                .clone()
                .unwrap_or_else(|| "WorkerPool is poisoned by a worker panic".to_string());
            return Err(Sm75Error::Internal(msg));
        }

        let next_gen = guard.generation + 1;
        guard.generation = next_gen;
        guard.command = Some(WorkerCommand::RestoreSsdV5 {
            identity_key: identity_key.to_string(),
            checkpoint_key: checkpoint_key.to_string(),
            token_len,
            block_ids: block_ids.to_vec(),
            state_slot,
            swa_ring_slot,
        });
        guard.completed_ranks = 0;
        guard.rank0_output = None;
        guard.pool3_completed = None;
        guard.kv_dma_bytes_per_op.clear();
        guard.ssd_exported_ranks = 0;
        guard.ssd_restored_tokens = None;
        guard.first_error = None;
        self.shared.generation.store(next_gen, Ordering::Release);
        self.shared.work_cv.notify_all();

        while guard.completed_ranks < self.shared.world_size
            && !guard.shutdown
            && !guard.poisoned
            && !self.shared.poisoned.load(Ordering::Acquire)
            && self.shared.failed_gen.load(Ordering::Acquire) != next_gen
        {
            self.shared.done_cv.wait(&mut guard);
        }

        let is_poisoned = guard.poisoned
            || self.shared.poisoned.load(Ordering::Acquire)
            || self.shared.failed_gen.load(Ordering::Acquire) == next_gen;
        let aborted = guard.shutdown && guard.completed_ranks < self.shared.world_size;
        let err = guard.first_error.take();
        let restored = guard.ssd_restored_tokens.unwrap_or(0);
        guard.command = None;
        drop(guard);

        if let Some(msg) = err {
            return Err(Sm75Error::Internal(msg));
        }
        if is_poisoned {
            return Err(Sm75Error::Internal(format!(
                "WorkerPool poisoned during restore_ssd_v5_checkpoint generation {next_gen}"
            )));
        }
        if aborted {
            return Err(Sm75Error::Internal(
                "WorkerPool shut down during restore_ssd_v5_checkpoint".to_string(),
            ));
        }
        Ok(restored)
    }

    /// Wait until every GPU worker thread has parked on the idle condvar (0% spin -> P8 idle).
    pub fn wait_until_all_idle(&self, timeout: Duration) -> bool {
        let deadline = Instant::now() + timeout;
        let mut guard = self.shared.mu.lock();
        while !guard.shutdown
            && !guard.poisoned
            && !self.shared.poisoned.load(Ordering::Acquire)
            && self.shared.sleeping_workers.load(Ordering::Acquire) < self.shared.world_size
        {
            if self.shared.idle_cv.wait_until(&mut guard, deadline).timed_out() {
                break;
            }
        }
        !guard.poisoned
            && !self.shared.poisoned.load(Ordering::Acquire)
            && self.shared.sleeping_workers.load(Ordering::Acquire) == self.shared.world_size
    }

    pub fn is_poisoned(&self) -> bool {
        self.shared.poisoned.load(Ordering::Acquire)
    }

    pub fn failed_gen(&self) -> u64 {
        self.shared.failed_gen.load(Ordering::Acquire)
    }

    pub fn worker_spin_us(&self) -> u64 {
        self.worker_spin_us
    }

    pub fn world_size(&self) -> usize {
        self.workers.len()
    }

    pub fn device_ids(&self) -> &[i32] {
        &self.device_ids
    }

    pub fn workers(&self) -> &[GpuWorkerThread] {
        &self.workers
    }

    pub fn p2p_topology(&self) -> &P2pTopologyMatrix {
        &self.p2p_topology
    }

    pub fn p2p_domain_topology(&self) -> &P2pDomainTopology {
        &self.domain_topology
    }

    pub fn rank_topology(&self, rank: usize) -> Option<&RankTopologyInfo> {
        self.domain_topology.rank_info(rank)
    }

    pub fn pix_group_size(&self) -> u32 {
        self.domain_topology.pix_group_size
    }

    pub fn node_group_size(&self) -> u32 {
        self.domain_topology.node_group_size
    }

    pub fn node_group_count(&self) -> u32 {
        self.domain_topology.node_group_count
    }

    pub fn is_dual_root_complex(&self) -> bool {
        self.domain_topology.dual_root_complex
    }

    pub fn current_generation(&self) -> u64 {
        self.shared.generation.load(Ordering::Acquire)
    }

    pub fn sleeping_worker_count(&self) -> usize {
        self.shared.sleeping_workers.load(Ordering::Acquire)
    }

    pub fn allocated_kv_blocks(&self) -> Option<u64> {
        self.min_allocated_kv_blocks
    }

    /// Serialized byte payload of one physical KV block on a single TP rank.
    pub fn kv_block_payload_bytes_per_rank(&self) -> usize {
        self.kv_block_payload_bytes_per_rank
    }

    /// Total serialized byte payload of one logical KV block across all TP ranks
    /// (`kv_block_payload_bytes_per_rank * world_size`), aligned for `CpuKvOffloadStore`.
    pub fn total_kv_block_payload_bytes(&self) -> usize {
        self.kv_block_payload_bytes_per_rank
            .saturating_mul(self.workers.len())
    }

    pub fn worker_vram_reports(&self) -> Vec<(i32, u64, u64)> {
        self.workers
            .iter()
            .map(|w| (w.device_id, w.weights_vram_bytes, w.kv_vram_bytes))
            .collect()
    }

    /// Rank-0 `.sm75pack` v2 warm-cache status recorded during model load for `/metrics`.
    pub fn pack_cache_status(&self) -> Option<&PackCacheStatus> {
        self.pack_cache_status.as_ref()
    }

    /// Attach or replace the shared Rank-0 `VisionEmbedCache` used for async ViT pre-encoding.
    pub fn set_vision_embed_cache(&self, cache: Option<Arc<VisionEmbedCache>>) {
        *self.vision_embed_cache.write() = cache;
    }

    /// Retrieve the shared Rank-0 `VisionEmbedCache` attached to this worker pool.
    pub fn vision_embed_cache(&self) -> Option<Arc<VisionEmbedCache>> {
        self.vision_embed_cache.read().clone()
    }

    /// Launch non-blocking Rank-0 ViT pre-encoding backed by this pool's `VisionEmbedCache`.
    /// Runs strictly once on Rank-0's shared cache instead of duplicating across all TP ranks.
    pub fn spawn_rank0_preencode_vision(
        &self,
        encoder: Arc<Qwen3VisionTransformer>,
        images: Vec<DecodedImage>,
    ) -> VisionPreencodeHandle {
        let cache = self.vision_embed_cache();
        spawn_preencode_vision(encoder, images, cache)
    }

    pub fn total_steps_executed(&self) -> u64 {
        self.shared.total_steps_executed.load(Ordering::Relaxed)
    }

    pub fn total_graph_captures(&self) -> u64 {
        self.shared.total_graph_captures.load(Ordering::Relaxed)
    }

    pub fn total_graph_replays(&self) -> u64 {
        self.shared.total_graph_replays.load(Ordering::Relaxed)
    }

    /// Signal all GPU worker threads to exit and join them cleanly.
    pub fn shutdown(&mut self) {
        if self.shut_down.swap(true, Ordering::AcqRel) {
            return;
        }
        self.shared.shutdown_atomic.store(true, Ordering::Release);
        self.shared.alloc_barrier.abort_all();
        self.shared.graph_consensus.abort_all();
        {
            let mut guard = self.shared.mu.lock();
            guard.shutdown = true;
            guard.command = None;
            guard.kv_dma_bytes_per_op.clear();
            self.shared.work_cv.notify_all();
            self.shared.done_cv.notify_all();
            self.shared.idle_cv.notify_all();
        }
        for worker in &mut self.workers {
            worker.join();
        }
    }
}
