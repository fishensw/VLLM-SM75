//! Single-TP-group execution island (`EngineIsland`) coordinating:
//! - Decoupled 4-pool `KvCacheManager` + Radix Prefix Tree + CPU KV offload
//! - `ContinuousBatchScheduler` (chunked prefill + 4-way fairness + preemption)
//! - 1-process N-GPU `WorkerPool` (`BlockingSyncGuard` + `ThreadLocalCudaGraph`)
//! - Optional `SpecDrafter` (`MTP3/4`, `DFlash2-7`, `DSpark-7`) with rollback
//! - Live `EngineMetrics` and async `TokenDelta` streaming channels.

use crate::engine::BoxedTokenGrammar;
use crate::worker::{
    emit_stage_timing, BlockingSyncLatch, DeferredPleLoad, P2pDomainTopology, WorkerPool,
};
use parking_lot::{Condvar, Mutex, RwLock};
use sm75_core::metrics::SsdKvMetricsSnapshot as CoreSsdKvMetricsSnapshot;
use sm75_core::{
    CgroupMemoryInfo, DraftProposal, EngineMetrics, GrammarMaskHook, KvBlockDmaOp, KvDmaDirection,
    KvPoolKind, KvPoolStats, ModelArch, Pool3OpKind, RequestId, Result, SamplingParams, SeqId,
    SequenceStep, Sm75Config, Sm75Error, SpecAccounting, SpecDrafter, SpecMode, StepPlan,
    TokenDelta, MAX_MUSE_RADIX_SLOTS, MAX_MUSE_SWA_RING_SLOTS,
};
use sm75_cuda::{CudaBackend, CudaRuntime, PeerKvDomain};
use sm75_kvcache::disk_v5_coord::default_ssd_staging_budget_bytes;
use sm75_kvcache::mm_key::{
    build_mm_block_extra_keys_v2, spans_from_vision_positions, KvIdentityFingerprint, MediaKind,
};
use sm75_kvcache::radix::{build_mm_block_salts, compute_block_hashes_with_mm_salts};
use sm75_kvcache::{
    build_replica_group_offload_stores, compute_auto_capacity,
    estimate_available_kv_bytes_per_rank, os_reserve_bytes, resolve_muse_swa_ckpt_max_slots,
    sha256_hex, CpuKvOffloadStore, KvBlockTransferOp, KvCacheManager, KvCapacityPlan,
    KvOffloadBatchItem, KvPoolLayout, KvReplicaGroup, KvRestoreBatchItem, KvTransferDirection,
    L2HostSlabPool, Pool3CheckpointOp, SsdKvMetricsSnapshot, StateTierIndex, SwaCheckpointOp,
    TinyLfuAdmissionFilter, V5DiskPrefixStore, V5WriteCoordinator, DEFAULT_LEAF_IDLE_SECONDS,
    DEFAULT_PAGE_SIZE,
};
use sm75_loader::PinnedEngramTable;
use sm75_models::common::kv_tier::{
    prefetch_v5_checkpoint_into_l2_pool, register_ssd_l2_pool_for_coord,
    resolve_ssd_l2_pool_for_coord, unregister_ssd_l2_pool_for_coord, PrefetchedV5Guard,
};
use sm75_models::{
    build_drafter, is_real_safetensors_dir, is_supported_real_model, KvPoolAddrs,
    RealPleDiskTable, Sm75AotLibrary,
};
use sm75_scheduler::dp_router::PeerHint;
use sm75_scheduler::scheduler::compute_mtp_offset_block_hashes_with_salts;
use sm75_scheduler::{
    CompletedKvLoad, ContinuousBatchScheduler, DpIslandRouter, ExecutionPlan, IncomingRequest,
    KvLoadTicketId, KvLoadTier, PrefillCoalesceConfig, SeqStepOutcome, StepPhase,
};
use sm75_vision::VisionEmbedCache;
use std::collections::{HashMap, HashSet, VecDeque};
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{mpsc as std_mpsc, Arc};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};
use tokio::sync::mpsc;

/// Default bounded channel buffer size for streamed `TokenDelta` responses.
pub const STREAM_CHANNEL_CAPACITY: usize = 1024;

/// Maximum buffered `ExecutionPlan` snapshots retained in `EngineIsland`'s pending queue.
const MAX_PENDING_EXECUTION_PLANS: usize = 64;

/// Stage at which an `ExecutionPlan` (`kv_transfers` & `pool3_checkpoints`) is emitted by
/// `EngineIsland` for external GPU worker mounting (`R2-03`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExecutionPlanStage {
    /// Emitted immediately after `scheduler.schedule()` and BEFORE `workers.execute_step()`.
    PreForward,
    /// Emitted immediately after `scheduler.commit_step_outputs_with_plan()`.
    PostCommit,
}

/// Callback hook invoked by `EngineIsland` whenever a non-empty `ExecutionPlan` is emitted
/// in `PreForward` or `PostCommit` so external GPU runners can mount real KV DMA & Pool 3 ops.
pub type ExecutionPlanHook =
    Arc<dyn Fn(ExecutionPlanStage, &ExecutionPlan) -> Result<()> + Send + Sync>;

#[derive(Clone)]
pub(crate) enum DeltaSender {
    Bounded(mpsc::Sender<TokenDelta>),
    Unbounded(mpsc::UnboundedSender<TokenDelta>),
}

enum TrySendDeltaError {
    Full(TokenDelta),
    Closed,
}

impl DeltaSender {
    fn try_send(&self, delta: TokenDelta) -> std::result::Result<(), TrySendDeltaError> {
        match self {
            DeltaSender::Bounded(tx) => match tx.try_send(delta) {
                Ok(()) => Ok(()),
                Err(mpsc::error::TrySendError::Full(d)) => Err(TrySendDeltaError::Full(d)),
                Err(mpsc::error::TrySendError::Closed(_)) => Err(TrySendDeltaError::Closed),
            },
            DeltaSender::Unbounded(tx) => tx.send(delta).map_err(|_| TrySendDeltaError::Closed),
        }
    }

    fn send(&self, delta: TokenDelta) -> bool {
        match self {
            DeltaSender::Bounded(tx) => tx.blocking_send(delta).is_ok(),
            DeltaSender::Unbounded(tx) => tx.send(delta).is_ok(),
        }
    }
}

enum IslandCommand {
    Submit {
        incoming: IncomingRequest,
        grammar: Option<BoxedTokenGrammar>,
        peer_hint: Option<PeerHint>,
        tx: DeltaSender,
        submitted_at: Instant,
    },
    Abort {
        request_id: RequestId,
    },
}

/// Non-blocking in-flight async KV load parked in `scheduler.loading_kv` while active decode runs.
struct PendingIslandKvLoad {
    ticket: KvLoadTicketId,
    seq_id: SeqId,
    request_id: RequestId,
    prompt_len: u32,
    last_token: u32,
    sampling: SamplingParams,
    grammar: Option<BoxedTokenGrammar>,
    tx: DeltaSender,
    submitted_at: Instant,
    prompt_tokens: Vec<u32>,
    mm_block_hashes: Vec<[u8; 32]>,
    vision_token_positions: Vec<u32>,
    tokens_per_image: Vec<u32>,
    row_key: String,
    row_len: u32,
    reserved_blocks: Vec<i32>,
    reserved_gdn_slot: i32,
    reserved_swa_slot: i32,
    existing_hit_tokens: u32,
    aborted: Arc<AtomicBool>,
}

struct AsyncKvLoadSignal {
    ticket: KvLoadTicketId,
    ready: bool,
    _prefetched: Option<PrefetchedV5Guard>,
}

struct InboxState {
    commands: VecDeque<IslandCommand>,
    shutdown: bool,
}

struct IslandInbox {
    mu: Mutex<InboxState>,
    cv: Condvar,
}

impl IslandInbox {
    fn new() -> Self {
        Self {
            mu: Mutex::new(InboxState {
                commands: VecDeque::new(),
                shutdown: false,
            }),
            cv: Condvar::new(),
        }
    }

    fn push(&self, cmd: IslandCommand) -> Result<()> {
        let mut guard = self.mu.lock();
        if guard.shutdown {
            return Err(Sm75Error::Internal(
                "EngineIsland is shutting down and cannot accept new requests".to_string(),
            ));
        }
        guard.commands.push_back(cmd);
        self.cv.notify_one();
        Ok(())
    }

    fn signal_shutdown(&self) {
        let mut guard = self.mu.lock();
        guard.shutdown = true;
        self.cv.notify_all();
    }

    /// After waking from idle with at least one `Submit`, wait briefly (up to `window`)
    /// so concurrent burst arrivals coalesce into the first prefill batch. Returns immediately
    /// on shutdown, full batch (`commands.len() >= max_batch`), or any non-`Submit` command (`Abort`).
    fn coalesce_after_idle(
        &self,
        guard: &mut parking_lot::MutexGuard<'_, InboxState>,
        max_batch: usize,
        window: Duration,
    ) {
        if guard.shutdown
            || window.is_zero()
            || max_batch <= 1
            || guard.commands.len() >= max_batch
            || has_non_submit(&guard.commands)
        {
            return;
        }
        let deadline = Instant::now() + window;
        while !guard.shutdown
            && guard.commands.len() < max_batch
            && !has_non_submit(&guard.commands)
        {
            if self.cv.wait_until(guard, deadline).timed_out() {
                break;
            }
        }
    }
}

#[inline]
fn has_non_submit(commands: &VecDeque<IslandCommand>) -> bool {
    commands
        .iter()
        .any(|cmd| !matches!(cmd, IslandCommand::Submit { .. }))
}

/// Default idle coalesce window (ms) when `max_num_seqs > 1` so concurrent bursts (e.g. `C=4`)
/// coalesce into a single lockstep batch instead of splitting into `1 + 3` mixed-fallback steps.
const DEFAULT_IDLE_COALESCE_MS: u64 = 10;

fn resolve_idle_coalesce_ms_from_str(env_val: Option<&str>, max_num_seqs: u32) -> u64 {
    if let Some(raw) = env_val {
        if let Ok(ms) = raw.trim().parse::<u64>() {
            return ms;
        }
    }
    if max_num_seqs > 1 {
        DEFAULT_IDLE_COALESCE_MS
    } else {
        0
    }
}

/// Resolve the effective idle coalesce window given live scheduler occupancy:
/// - Explicit `SM75_IDLE_COALESCE_MS` always overrides (`> 0` enables coalescing; `0` disables).
/// - When `max_num_seqs > 1`, defaults to `DEFAULT_IDLE_COALESCE_MS` (`10 ms`) so concurrent
///   `C=4`/`C=8` bursts coalesce into a lockstep batch instead of splitting into `1 + 3`
///   mixed-fallback batches.
/// - When `max_num_seqs <= 1`, always returns `0 ms`.
fn resolve_effective_idle_coalesce_ms(
    env_val: Option<&str>,
    max_num_seqs: u32,
    _running: usize,
    _waiting: usize,
) -> u64 {
    resolve_idle_coalesce_ms_from_str(env_val, max_num_seqs)
}

fn resolve_premix_l2_enabled() -> bool {
    resolve_premix_l2_enabled_from_str(std::env::var("SM75_ENABLE_PREMIX_L2").ok().as_deref())
}

fn resolve_premix_l2_enabled_from_str(env_val: Option<&str>) -> bool {
    match env_val.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
        Some("0") | Some("false") | Some("off") | Some("no") => false,
        _ => true,
    }
}

fn resolve_l2_max_slots(is_mock: bool, arch: ModelArch) -> Option<usize> {
    if arch == ModelArch::MuseGlimmer15_30B {
        return None;
    }
    if let Ok(raw) = std::env::var("SM75_L2_STATE_MAX_SLOTS") {
        if let Ok(n) = raw.trim().parse::<usize>() {
            if n > 0 {
                return Some(n);
            }
        }
    }
    if is_mock {
        Some(16)
    } else {
        match arch {
            ModelArch::Qwen4Moe35BA3B => Some(64),
            ModelArch::Qwen38Dense27B => Some(32),
            ModelArch::MuseGlimmer15_30B => None,
        }
    }
}

fn detect_host_total_ram_bytes() -> u64 {
    if let Ok(raw) = std::env::var("SM75_HOST_RAM_BYTES") {
        if let Ok(bytes) = raw.trim().parse::<u64>() {
            if bytes > 0 {
                return bytes;
            }
        }
    }
    // Use cgroup-aware host RAM detection (`min(/proc/meminfo MemTotal, cgroup memory limit)`)
    // so containerized deployments (`docker run --memory=...`) never OOM-kill the container.
    let mem = CgroupMemoryInfo::detect();
    if mem.cgroup_version > 0 {
        tracing::debug!(
            cgroup_version = mem.cgroup_version,
            host_mem_gib = format_args!(
                "{:.1}",
                (mem.host_mem_total_bytes as f64) / (1024.0 * 1024.0 * 1024.0)
            ),
            effective_ram_gib = format_args!("{:.1}", mem.effective_ram_gib()),
            "detected cgroup-capped host RAM limit"
        );
    }
    mem.effective_ram_bytes
}

/// Cap per-island pinned CPU KV offload allocation against cgroup-aware host RAM minus OS
/// reserve so Docker `--memory` containers never OOM-kill during `cudaHostAlloc`.
fn cap_offload_bytes_for_cgroup_ram(
    island_id: usize,
    requested_per_island_bytes: usize,
    dp: u32,
    is_real_cuda: bool,
) -> usize {
    if !is_real_cuda || requested_per_island_bytes == 0 {
        return requested_per_island_bytes;
    }
    let total_ram_bytes = detect_host_total_ram_bytes();
    let reserve = os_reserve_bytes(total_ram_bytes);
    let safe_total = total_ram_bytes.saturating_sub(reserve);
    let safe_per_island = (safe_total / u64::from(dp.max(1))).min(usize::MAX as u64) as usize;
    if requested_per_island_bytes > safe_per_island {
        tracing::warn!(
            island_id,
            requested_mib = requested_per_island_bytes / (1024 * 1024),
            capped_mib = safe_per_island / (1024 * 1024),
            effective_ram_mib = total_ram_bytes / (1024 * 1024),
            "clamping CpuKvOffloadStore allocation to cgroup-aware safe host RAM budget"
        );
        safe_per_island
    } else {
        requested_per_island_bytes
    }
}

/// Resolve opt-in Muse-Glimmer same-island Radix SWA snapshot slot count (`0..=16`, default `0`).
/// Typed `config.muse_radix_slots` / `effective_tuning.muse_radix_slots` / `tuning.muse_radix_slots`
/// take precedence; falls back to `SM75_MUSE_RADIX_SLOTS` ONLY when typed slots == `0` (PR #23).
fn resolve_muse_radix_slots_with_env(config: &Sm75Config, env_val: Option<&str>) -> usize {
    let typed = if config.muse_radix_slots > 0 {
        config.muse_radix_slots
    } else if let Some(eff_slots) = config
        .effective_tuning
        .as_ref()
        .map(|e| e.muse_radix_slots)
        .filter(|&s| s > 0)
    {
        eff_slots
    } else {
        config.tuning.muse_radix_slots
    };
    let resolved = if typed > 0 {
        typed
    } else {
        env_val
            .and_then(|s| s.trim().parse::<u32>().ok())
            .unwrap_or(0)
    };
    resolved.min(MAX_MUSE_RADIX_SLOTS) as usize
}

fn resolve_muse_radix_slots(config: &Sm75Config) -> usize {
    let env_val = std::env::var("SM75_MUSE_RADIX_SLOTS").ok();
    resolve_muse_radix_slots_with_env(config, env_val.as_deref())
}

fn resolve_prefix_caching_enabled() -> bool {
    let raw = std::env::var("SM75_ENABLE_PREFIX_CACHING")
        .ok()
        .or_else(|| std::env::var("SM75_PREFIX_CACHING").ok());
    resolve_prefix_caching_enabled_from_str(raw.as_deref())
}

fn resolve_prefix_caching_enabled_from_str(env_val: Option<&str>) -> bool {
    match env_val.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
        Some("0") | Some("false") | Some("off") | Some("no") => false,
        _ => true,
    }
}

fn resolve_leaf_idle_seconds() -> Option<f64> {
    resolve_leaf_idle_seconds_from_str(
        std::env::var("SM75_PREFIX_CACHE_LEAF_IDLE_SECONDS")
            .ok()
            .as_deref(),
    )
}

fn resolve_leaf_idle_seconds_from_str(env_val: Option<&str>) -> Option<f64> {
    match env_val.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
        Some("") | Some("none") | Some("off") => None,
        Some(raw) => match raw.parse::<f64>() {
            Ok(v) if v.is_finite() && v >= 0.0 => Some(v),
            _ => Some(DEFAULT_LEAF_IDLE_SECONDS),
        },
        None => Some(DEFAULT_LEAF_IDLE_SECONDS),
    }
}

fn resolve_require_pool3_checkpoint(use_real_weights: bool) -> bool {
    resolve_require_pool3_checkpoint_from_str(
        std::env::var("SM75_REQUIRE_POOL3_CHECKPOINT")
            .ok()
            .as_deref(),
        use_real_weights,
    )
}

fn resolve_require_pool3_checkpoint_from_str(
    env_val: Option<&str>,
    use_real_weights: bool,
) -> bool {
    match env_val.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
        Some("1") | Some("true") | Some("on") | Some("yes") => true,
        Some("0") | Some("false") | Some("off") | Some("no") => false,
        _ => use_real_weights,
    }
}

fn resolve_external_pool3_ready(use_real_weights: bool) -> bool {
    resolve_external_pool3_ready_from_str(
        std::env::var("SM75_EXTERNAL_POOL3_READY").ok().as_deref(),
        use_real_weights,
    )
}

fn resolve_external_pool3_ready_from_str(
    env_val: Option<&str>,
    _use_real_weights: bool,
) -> bool {
    match env_val.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
        Some("0") | Some("false") | Some("off") | Some("no") => false,
        Some("1") | Some("true") | Some("on") | Some("yes") => true,
        // Contract C-R2.3: WorkerPool + Qwen4FullGpuRunner / Qwen38FullGpuRunner now execute
        // real Pool 3 Save/Restore/Evict & multi-rank KV DMA end-to-end, so default to `true`
        // unless explicitly disabled via `SM75_EXTERNAL_POOL3_READY=0/false/off/no`.
        _ => true,
    }
}

fn init_cpu_kv_offload_store(
    island_id: usize,
    config: &Sm75Config,
    runtime: &Arc<CudaRuntime>,
    page_bytes: usize,
) -> Option<CpuKvOffloadStore> {
    if config.cpu_kv_offload_gib <= 0.0 || page_bytes == 0 {
        return None;
    }
    // Bug A fix: for Muse-Glimmer, skip pinned CPU KV offload completely when prefix caching
    // is disabled (zero dead RAM!), and when enabled dedicate 75% to Pool 1B Global KV while
    // leaving 25% for Pool 1A SWA-2048 L2 `HostStateSlab` in `MuseSwaCheckpointBank`.
    let muse_pool1b_fraction = if config.arch == ModelArch::MuseGlimmer15_30B {
        let prefix_on = config
            .effective_tuning
            .as_ref()
            .map(|e| e.enable_prefix_caching)
            .unwrap_or(config.enable_prefix_caching);
        if !prefix_on {
            return None;
        }
        0.75
    } else {
        1.0
    };
    let dp = config.topology.dp.max(1) as f64;
    let raw_per_island_bytes = ((config.cpu_kv_offload_gib as f64)
        * muse_pool1b_fraction
        * 1024.0
        * 1024.0
        * 1024.0
        / dp) as usize;
    let per_island_bytes = cap_offload_bytes_for_cgroup_ram(
        island_id,
        raw_per_island_bytes,
        config.topology.dp,
        runtime.backend() == CudaBackend::RealCuda,
    );
    if per_island_bytes < page_bytes && runtime.backend() == CudaBackend::RealCuda {
        tracing::warn!(
            island_id,
            available_bytes = per_island_bytes,
            page_bytes,
            "cgroup-aware host RAM budget too small for CpuKvOffloadStore; continuing with GPU-only KV cache"
        );
        return None;
    }
    let alloc_bytes = if runtime.backend() == CudaBackend::RealCuda {
        per_island_bytes.max(page_bytes)
    } else {
        // Keep MockCpu test footprint compact (<= 4 MiB per island) while exercising real CPU offload.
        per_island_bytes
            .min(4 * 1024 * 1024)
            .max(page_bytes.saturating_mul(2))
    };
    match CpuKvOffloadStore::new(runtime, alloc_bytes, page_bytes) {
        Ok(store) => Some(store),
        Err(err) => {
            tracing::warn!(
                island_id,
                requested_mib = alloc_bytes / (1024 * 1024),
                error = %err,
                "CpuKvOffloadStore unavailable; continuing with GPU-only KV cache"
            );
            None
        }
    }
}

/// Initialize deduplicated replica-group pinned offload stores when `DCP == 1 && kv_heads < tp`
/// (returns `None` when dedup is inactive or offload is disabled so no duplicate host RAM is pinned).
#[allow(dead_code)]
pub(crate) fn init_replica_group_offload_stores(
    config: &Sm75Config,
    runtime: &Arc<CudaRuntime>,
    slot_bytes: usize,
) -> Option<Vec<(KvReplicaGroup, Arc<CpuKvOffloadStore>)>> {
    let tp = config.topology.tp.max(1);
    let dcp = config.topology.dcp.max(1);
    let total_kv_heads = config.geometry().num_key_value_heads;
    if config.cpu_kv_offload_gib <= 0.0
        || slot_bytes == 0
        || dcp != 1
        || tp <= 1
        || total_kv_heads == 0
        || total_kv_heads >= tp
        || tp % total_kv_heads != 0
    {
        return None;
    }
    let muse_pool1b_fraction = if config.arch == ModelArch::MuseGlimmer15_30B {
        let prefix_on = config
            .effective_tuning
            .as_ref()
            .map(|e| e.enable_prefix_caching)
            .unwrap_or(config.enable_prefix_caching);
        if !prefix_on {
            return None;
        }
        0.75
    } else {
        1.0
    };
    let num_groups = total_kv_heads as usize;
    let dp = config.topology.dp.max(1) as f64;
    let raw_per_island_bytes = ((config.cpu_kv_offload_gib as f64)
        * muse_pool1b_fraction
        * 1024.0
        * 1024.0
        * 1024.0
        / dp) as usize;
    let per_island_bytes = cap_offload_bytes_for_cgroup_ram(
        0,
        raw_per_island_bytes,
        config.topology.dp,
        runtime.backend() == CudaBackend::RealCuda,
    );
    if per_island_bytes < slot_bytes.saturating_mul(num_groups)
        && runtime.backend() == CudaBackend::RealCuda
    {
        return None;
    }
    let per_group_raw = (per_island_bytes / num_groups.max(1)).max(slot_bytes);
    let per_group_bytes = if runtime.backend() == CudaBackend::RealCuda {
        per_group_raw
    } else {
        per_group_raw
            .min(4 * 1024 * 1024)
            .max(slot_bytes.saturating_mul(2))
    };
    match build_replica_group_offload_stores(
        runtime,
        tp,
        dcp,
        total_kv_heads,
        per_group_bytes,
        slot_bytes,
    ) {
        Ok(stores) => Some(stores),
        Err(err) => {
            tracing::warn!(
                tp,
                dcp,
                total_kv_heads,
                error = %err,
                "build_replica_group_offload_stores unavailable; continuing without replica dedup"
            );
            None
        }
    }
}

struct ActiveReqMeta {
    request_id: RequestId,
    prompt_len: u32,
    num_computed_tokens: u32,
    prompt_counted: bool,
    prefill_done: bool,
    last_token: u32,
    total_tokens_est: u32,
    committed_slot_idx: u8,
    pending_drafts: Vec<u32>,
    swa_ring_slot: Option<i32>,
    sampling: SamplingParams,
    grammar: Option<BoxedTokenGrammar>,
    ssd_prompt_tokens: Option<Vec<u32>>,
    ssd_mm_block_hashes: Vec<[u8; 32]>,
    ssd_vision_token_positions: Vec<u32>,
    ssd_tokens_per_image: Vec<u32>,
    ssd_last_exported_len: u32,
    deferred_ssd_export: Option<PendingSsdV5Export>,
    tx: DeltaSender,
    submitted_at: Instant,
    first_token_at: Option<Instant>,
    last_token_at: Option<Instant>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct SsdV5ExportCandidate {
    seq_id: SeqId,
    export_len: u32,
    is_on_grid: bool,
    take_blocks: usize,
    state_slot: i32,
    swa_ring_slot: i32,
    is_pool3_ckpt_slot: bool,
}

struct PendingSsdV5Export {
    seq_id: SeqId,
    export_len: u32,
    prompt_len: u32,
    is_on_grid: bool,
    block_ids: Vec<i32>,
    state_slot: i32,
    swa_ring_slot: i32,
    is_pool3_ckpt_slot: bool,
    prefix_tokens: Vec<u32>,
    mm_block_hashes: Vec<[u8; 32]>,
    vision_token_positions: Vec<u32>,
    tokens_per_image: Vec<u32>,
}

/// Take a sequence's deferred Case 1 post-finish L3 V5 SSD export on normal completion,
/// or drop it without exporting when the sequence finishes with `"abort"`.
#[inline]
fn take_deferred_ssd_export_for_finish(
    meta: &mut ActiveReqMeta,
    finish_reason: Option<&str>,
) -> Option<PendingSsdV5Export> {
    let exp = meta.deferred_ssd_export.take();
    if finish_reason == Some("abort") {
        None
    } else {
        exp
    }
}

/// Choose the exact L3 V5 SSD export point for a prefill `SequenceStep` (strictly `O(N)`,
/// once per prompt — Contract `C-401`):
/// - **Case 1 (Qwen4/Qwen3.8 single-shot final prefill chunk with mid-chunk Pool 3 capture)**:
///   `seq.is_final_prefill_chunk` AND `seq.ckpt_slot >= 0` AND `start_pos < seq.ckpt_offset < context_len`
///   with `prompt_len >= ssd_min_ctx`, `off = seq.ckpt_offset as u32` satisfying `logical_ps <= off < prompt_len`,
///   `off % logical_ps == 0`, `off > last_exported_len`, and `seq.block_table.len() >= off / logical_ps`
///   -> exports `export_len = off` using `state_slot = seq.ckpt_slot` (`is_pool3_ckpt_slot = true`,
///      deferred until `delta.finished == true` so Decode ITL suffers zero D2H stall).
/// - **Case 2 (Muse SWA-only `aligned_end` snap OR non-final chunk whose remaining final chunk
///   is `<= 64.max(logical_ps)` tokens — NO `export_on_grid` mid-prefill dumps)**:
///   `computed_len >= ssd_min_ctx`, `computed_len < prompt_len`, `computed_len % logical_ps == 0`,
///   `computed_len > last_exported_len`, `seq.block_table.len() >= computed_len / logical_ps`, AND
///   (`at_aligned_end || before_short_final_chunk`)
///   -> exports `export_len = computed_len` using `state_slot = seq.gdn_state_slot` (`is_pool3_ckpt_slot = false`).
fn select_ssd_v5_export_candidate(
    seq: &SequenceStep,
    prompt_len: u32,
    last_exported_len: u32,
    logical_ps: u32,
    ssd_min_ctx: u32,
    ssd_interval_tokens: u32,
) -> Option<SsdV5ExportCandidate> {
    if !seq.is_prefill || logical_ps == 0 || prompt_len <= 1 {
        return None;
    }
    let start_pos = seq.context_len.saturating_sub(seq.token_ids.len() as u32);
    let computed_len = seq.context_len;
    let export_on_grid_for = |len: u32| {
        ssd_interval_tokens > 0 && len >= ssd_interval_tokens && len % ssd_interval_tokens == 0
    };

    // Case 1: Mid-chunk Pool 3 capture on final prefill chunk (e.g. 2048 -> 1984, 4096 -> 4032, 8192 -> 8128).
    // Strictly requires `start_pos < ckpt_offset < computed_len` so a restore-source `ckpt_slot`
    // (`ckpt_offset == start_pos`) is never mistaken for an export capture, and `off < prompt_len`
    // so identical prompt replays always leave >= 1 token to compute. Gates on `prompt_len >= ssd_min_ctx`
    // (not `off >= ssd_min_ctx`) so exact minimum prompts like `L=2048` still export `1984`.
    if seq.is_final_prefill_chunk && seq.ckpt_slot >= 0 && seq.ckpt_offset > 0 {
        let off = seq.ckpt_offset as u32;
        if off > start_pos
            && off < computed_len
            && off < prompt_len
            && prompt_len >= ssd_min_ctx
            && off >= logical_ps
            && off % logical_ps == 0
            && off > last_exported_len
        {
            let take_blocks = (off as usize) / (logical_ps as usize);
            if seq.block_table.len() >= take_blocks {
                return Some(SsdV5ExportCandidate {
                    seq_id: seq.seq_id,
                    export_len: off,
                    is_on_grid: export_on_grid_for(off),
                    take_blocks,
                    state_slot: seq.ckpt_slot,
                    swa_ring_slot: seq.swa_ring_slot,
                    is_pool3_ckpt_slot: true,
                });
            }
        }
    }

    // Case 2: Strictly once-per-prompt O(N) export — Muse SWA-only `aligned_end` snap OR
    // non-final chunk immediately preceding a final chunk of <= `64.max(logical_ps)` tokens
    // (closes the dead zone where the short final chunk cannot emit a mid-chunk `ckpt_offset < prompt_len`).
    // Bug C fix: gate on `prompt_len >= ssd_min_ctx` with `aligned_end >= ssd_min_ctx - logical_ps`
    // so exact minimum-boundary prompts (e.g. `prompt_len == 2048` -> `aligned_end == 2032`) export cleanly!
    let aligned_end = (prompt_len.saturating_sub(1) / logical_ps) * logical_ps;
    let min_aligned_export = ssd_min_ctx.saturating_sub(logical_ps).max(logical_ps);
    let export_on_grid = export_on_grid_for(computed_len);
    let at_aligned_end = prompt_len >= ssd_min_ctx
        && aligned_end >= min_aligned_export
        && computed_len == aligned_end;
    let before_short_final_chunk = !seq.is_final_prefill_chunk
        && prompt_len >= ssd_min_ctx
        && prompt_len > computed_len
        && prompt_len.saturating_sub(computed_len) <= 64.max(logical_ps);
    let take_blocks = (computed_len as usize) / (logical_ps as usize);
    if prompt_len >= ssd_min_ctx
        && computed_len >= min_aligned_export
        && computed_len < prompt_len
        && computed_len % logical_ps == 0
        && (at_aligned_end || before_short_final_chunk)
        && computed_len > last_exported_len
        && seq.block_table.len() >= take_blocks
    {
        return Some(SsdV5ExportCandidate {
            seq_id: seq.seq_id,
            export_len: computed_len,
            is_on_grid: export_on_grid,
            take_blocks,
            state_slot: seq.gdn_state_slot,
            swa_ring_slot: seq.swa_ring_slot,
            is_pool3_ckpt_slot: false,
        });
    }
    None
}

#[derive(Debug, Clone, Copy, Default)]
struct PendingSpecStat {
    proposed: u64,
    raw_accepted: u64,
    raw_emitted: u64,
}

/// Compute exact post-trim `#2005` speculative decoding token accounting after
/// EOS / `stop_token_ids` / `max_tokens` / `max_model_len` trimming in `commit_step_outputs_with_plan`.
/// Output order is `[draft_0..draft_{a-1}, bonus]` (bonus sits at the tail), so all surviving
/// delivered tokens up to `raw_accepted.min(proposed)` are accepted drafts.
pub(crate) fn compute_post_trim_spec_accounting(
    proposed: u64,
    raw_accepted: u64,
    _raw_emitted: u64,
    delivered: u64,
) -> SpecAccounting {
    let capped_accepted = raw_accepted.min(proposed);
    let accepted = capped_accepted.min(delivered);
    SpecAccounting {
        proposed,
        accepted,
        delivered,
        verified: proposed,
    }
}

/// Assemble a compact per-slot `GrammarMaskHook` only when at least one active sequence in
/// `plan` carries a `TokenGrammarController` (zero heap allocation on unconstrained steps).
fn build_step_grammar_hook(
    plan: &StepPlan,
    active_reqs: &mut HashMap<SeqId, ActiveReqMeta>,
) -> (Option<Arc<GrammarMaskHook>>, Vec<(SeqId, String)>) {
    let any_grammar = plan.sequences.iter().any(|seq| {
        active_reqs
            .get(&seq.seq_id)
            .is_some_and(|meta| meta.grammar.is_some())
    });
    if !any_grammar {
        return (None, Vec::new());
    }

    let mut max_vocab = 0usize;
    let mut errors = Vec::new();
    let mut masks: Vec<Option<Arc<[u32]>>> = vec![None; plan.sequences.len()];
    for (slot_idx, seq) in plan.sequences.iter().enumerate() {
        if seq.is_prefill && !seq.is_final_prefill_chunk {
            continue;
        }
        let Some(grammar) = active_reqs
            .get_mut(&seq.seq_id)
            .and_then(|meta| meta.grammar.as_mut())
        else {
            continue;
        };
        max_vocab = max_vocab.max(grammar.vocab_size());
        match grammar.next_token_mask() {
            Ok(Some(mask)) => masks[slot_idx] = Some(mask),
            Ok(None) => {}
            Err(err) => errors.push((seq.seq_id, err.to_string())),
        }
    }

    if masks.iter().any(Option::is_some) {
        (
            Some(Arc::new(GrammarMaskHook::from_slot_bitmasks(
                max_vocab, masks,
            ))),
            errors,
        )
    } else {
        (None, errors)
    }
}

struct IslandInitReport {
    device_ids: Vec<i32>,
    domain_topology: P2pDomainTopology,
    kv_stats: KvPoolStats,
    startup_lines: Vec<String>,
    pix_group_size: u32,
    uses_real_weights: bool,
    prefix_caching_enabled: bool,
    swa_ring_pool_ptr: usize,
    worker_vram_reports: Vec<(i32, u64, u64)>,
    kv_alloc_ms: f64,
    cpu_offload_init_ms: f64,
    cudagraph_warmup_ms: f64,
    island_ready_ms: f64,
}

/// Shared routing bookkeeping hooks passed by `Sm75Engine` so completed/aborted requests
/// decrement load on `DpIslandRouter`.
#[derive(Clone)]
pub(crate) struct IslandRouterHooks {
    pub router: Arc<Mutex<DpIslandRouter>>,
    pub request_routing: Arc<Mutex<HashMap<RequestId, (usize, u64)>>>,
}

/// Coordinates one TP group (`TP2`, `TP4+EP4+DCP2`, or `TP8+DCP4`) on its own OS thread.
pub struct EngineIsland {
    island_id: usize,
    device_ids: Vec<i32>,
    domain_topology: P2pDomainTopology,
    pix_group_size: u32,
    uses_real_weights: bool,
    prefix_caching_enabled: bool,
    swa_ring_pool_ptr: usize,
    worker_vram_reports: Vec<(i32, u64, u64)>,
    kv_alloc_ms: f64,
    cpu_offload_init_ms: f64,
    cudagraph_warmup_ms: f64,
    island_ready_ms: f64,
    startup_lines: Vec<String>,
    kv_stats_cache: Arc<RwLock<KvPoolStats>>,
    last_execution_plan: Arc<RwLock<ExecutionPlan>>,
    pending_execution_plans: Arc<Mutex<VecDeque<(ExecutionPlanStage, ExecutionPlan)>>>,
    execution_plan_hook: Arc<RwLock<Option<ExecutionPlanHook>>>,
    external_pool3_ready: Arc<AtomicBool>,
    cuda_graph_captures: Arc<AtomicU64>,
    cuda_graph_replays: Arc<AtomicU64>,
    idle: Arc<AtomicBool>,
    ssd_drained: Arc<AtomicBool>,
    inbox: Arc<IslandInbox>,
    thread_handle: Mutex<Option<JoinHandle<()>>>,
    shut_down: AtomicBool,
}

impl std::fmt::Debug for EngineIsland {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EngineIsland")
            .field("island_id", &self.island_id)
            .field("device_ids", &self.device_ids)
            .field("pix_group_size", &self.pix_group_size)
            .field("shut_down", &self.shut_down.load(Ordering::Relaxed))
            .finish()
    }
}

impl EngineIsland {
    /// Start an `EngineIsland` owning `device_ids` (initializing decoupled 4-pool KV cache,
    /// spawning N-GPU `WorkerPool`, building optional `SpecDrafter`, and entering idle sleep).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn start(
        island_id: usize,
        config: Sm75Config,
        device_ids: Vec<i32>,
        runtime: Arc<CudaRuntime>,
        aot: Option<Arc<Sm75AotLibrary>>,
        engram_table: Option<Arc<PinnedEngramTable>>,
        real_ple_table: Option<Arc<RealPleDiskTable>>,
        metrics: Arc<EngineMetrics>,
        spec_enabled: bool,
        router_hooks: Option<IslandRouterHooks>,
    ) -> Result<Self> {
        Self::start_with_resources(
            island_id,
            config,
            device_ids,
            runtime,
            aot,
            engram_table,
            real_ple_table,
            metrics,
            spec_enabled,
            router_hooks,
            None,
            None,
        )
    }

    /// Start an `EngineIsland` with optional shared L3 V5 SSD store/coordinator and shared
    /// Rank-0 `VisionEmbedCache`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn start_with_resources(
        island_id: usize,
        config: Sm75Config,
        device_ids: Vec<i32>,
        runtime: Arc<CudaRuntime>,
        aot: Option<Arc<Sm75AotLibrary>>,
        engram_table: Option<Arc<PinnedEngramTable>>,
        real_ple_table: Option<Arc<RealPleDiskTable>>,
        metrics: Arc<EngineMetrics>,
        spec_enabled: bool,
        router_hooks: Option<IslandRouterHooks>,
        shared_ssd: Option<(Arc<V5DiskPrefixStore>, Arc<V5WriteCoordinator>)>,
        vision_embed_cache: Option<Arc<VisionEmbedCache>>,
    ) -> Result<Self> {
        let deferred_ple = DeferredPleLoad::ready(real_ple_table, 0.0);
        Self::start_with_deferred_ple(
            island_id,
            config,
            device_ids,
            runtime,
            aot,
            engram_table,
            deferred_ple,
            metrics,
            spec_enabled,
            router_hooks,
            shared_ssd,
            vision_embed_cache,
        )
    }

    /// Start an `EngineIsland` overlapping deferred `RealPleDiskTable::open` and background
    /// `init_cpu_kv_offload_store` with `WorkerPool` startup.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn start_with_deferred_ple(
        island_id: usize,
        config: Sm75Config,
        device_ids: Vec<i32>,
        runtime: Arc<CudaRuntime>,
        aot: Option<Arc<Sm75AotLibrary>>,
        engram_table: Option<Arc<PinnedEngramTable>>,
        deferred_ple: Arc<DeferredPleLoad>,
        metrics: Arc<EngineMetrics>,
        spec_enabled: bool,
        router_hooks: Option<IslandRouterHooks>,
        shared_ssd: Option<(Arc<V5DiskPrefixStore>, Arc<V5WriteCoordinator>)>,
        vision_embed_cache: Option<Arc<VisionEmbedCache>>,
    ) -> Result<Self> {
        Self::start_with_shared_tiers(
            island_id,
            config,
            device_ids,
            runtime,
            aot,
            engram_table,
            deferred_ple,
            metrics,
            spec_enabled,
            router_hooks,
            shared_ssd,
            vision_embed_cache,
            None,
            None,
            None,
        )
    }

    /// Unified v0.2.2-beta12 startup entrypoint sharing ONE global Manager-owned
    /// `Arc<L2HostSlabPool>`, ONE `Arc<TinyLfuAdmissionFilter>`, and optional Phase-3 PIX
    /// `Arc<PeerKvDomain>` across all DP islands.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn start_with_shared_tiers(
        island_id: usize,
        config: Sm75Config,
        device_ids: Vec<i32>,
        runtime: Arc<CudaRuntime>,
        aot: Option<Arc<Sm75AotLibrary>>,
        engram_table: Option<Arc<PinnedEngramTable>>,
        deferred_ple: Arc<DeferredPleLoad>,
        metrics: Arc<EngineMetrics>,
        spec_enabled: bool,
        router_hooks: Option<IslandRouterHooks>,
        shared_ssd: Option<(Arc<V5DiskPrefixStore>, Arc<V5WriteCoordinator>)>,
        vision_embed_cache: Option<Arc<VisionEmbedCache>>,
        shared_l2_pool: Option<Arc<L2HostSlabPool>>,
        shared_admission: Option<Arc<TinyLfuAdmissionFilter>>,
        peer_kv_domain: Option<Arc<PeerKvDomain>>,
    ) -> Result<Self> {
        if device_ids.is_empty() {
            return Err(Sm75Error::InvalidConfig(format!(
                "EngineIsland {island_id} requires at least 1 GPU device"
            )));
        }

        let inbox = Arc::new(IslandInbox::new());
        let kv_stats_cache = Arc::new(RwLock::new(KvPoolStats::default()));
        let last_execution_plan = Arc::new(RwLock::new(ExecutionPlan::default()));
        let pending_execution_plans = Arc::new(Mutex::new(VecDeque::new()));
        let execution_plan_hook: Arc<RwLock<Option<ExecutionPlanHook>>> =
            Arc::new(RwLock::new(None));
        let external_pool3_ready = Arc::new(AtomicBool::new(false));
        let cuda_graph_captures = Arc::new(AtomicU64::new(0));
        let cuda_graph_replays = Arc::new(AtomicU64::new(0));
        let idle = Arc::new(AtomicBool::new(false));
        let ssd_drained = Arc::new(AtomicBool::new(true));
        let (init_tx, init_rx) = std_mpsc::channel::<Result<IslandInitReport>>();

        let inbox_clone = Arc::clone(&inbox);
        let kv_cache_clone = Arc::clone(&kv_stats_cache);
        let exec_plan_clone = Arc::clone(&last_execution_plan);
        let pending_plans_clone = Arc::clone(&pending_execution_plans);
        let exec_hook_clone = Arc::clone(&execution_plan_hook);
        let ext_pool3_clone = Arc::clone(&external_pool3_ready);
        let graph_captures_clone = Arc::clone(&cuda_graph_captures);
        let graph_replays_clone = Arc::clone(&cuda_graph_replays);
        let idle_clone = Arc::clone(&idle);
        let ssd_drained_clone = Arc::clone(&ssd_drained);
        let dev_ids_clone = device_ids.clone();

        let thread_name = format!("sm75-island-{island_id}");
        let handle = thread::Builder::new()
            .name(thread_name)
            .spawn(move || {
                island_coordinator_main(
                    island_id,
                    config,
                    dev_ids_clone,
                    runtime,
                    aot,
                    engram_table,
                    deferred_ple,
                    metrics,
                    spec_enabled,
                    router_hooks,
                    shared_ssd,
                    vision_embed_cache,
                    shared_l2_pool,
                    shared_admission,
                    peer_kv_domain,
                    inbox_clone,
                    kv_cache_clone,
                    exec_plan_clone,
                    pending_plans_clone,
                    exec_hook_clone,
                    ext_pool3_clone,
                    graph_captures_clone,
                    graph_replays_clone,
                    idle_clone,
                    ssd_drained_clone,
                    init_tx,
                );
            })
            .map_err(|e| {
                Sm75Error::Internal(format!(
                    "failed to spawn EngineIsland {island_id} coordinator thread: {e}"
                ))
            })?;

        let report = match init_rx.recv() {
            Ok(Ok(rep)) => rep,
            Ok(Err(err)) => {
                inbox.signal_shutdown();
                let _ = handle.join();
                return Err(err);
            }
            Err(_) => {
                inbox.signal_shutdown();
                let _ = handle.join();
                return Err(Sm75Error::Internal(format!(
                    "EngineIsland {island_id} coordinator exited during startup"
                )));
            }
        };

        *kv_stats_cache.write() = report.kv_stats;

        Ok(Self {
            island_id,
            device_ids: report.device_ids,
            domain_topology: report.domain_topology,
            pix_group_size: report.pix_group_size,
            uses_real_weights: report.uses_real_weights,
            prefix_caching_enabled: report.prefix_caching_enabled,
            swa_ring_pool_ptr: report.swa_ring_pool_ptr,
            worker_vram_reports: report.worker_vram_reports,
            kv_alloc_ms: report.kv_alloc_ms,
            cpu_offload_init_ms: report.cpu_offload_init_ms,
            cudagraph_warmup_ms: report.cudagraph_warmup_ms,
            island_ready_ms: report.island_ready_ms,
            startup_lines: report.startup_lines,
            kv_stats_cache,
            last_execution_plan,
            pending_execution_plans,
            execution_plan_hook,
            external_pool3_ready,
            cuda_graph_captures,
            cuda_graph_replays,
            idle,
            ssd_drained,
            inbox,
            thread_handle: Mutex::new(Some(handle)),
            shut_down: AtomicBool::new(false),
        })
    }

    pub fn island_id(&self) -> usize {
        self.island_id
    }

    pub fn device_ids(&self) -> &[i32] {
        &self.device_ids
    }

    pub fn p2p_domain_topology(&self) -> &P2pDomainTopology {
        &self.domain_topology
    }

    pub fn pix_group_size(&self) -> u32 {
        self.pix_group_size
    }

    pub fn uses_real_weights(&self) -> bool {
        self.uses_real_weights
    }

    pub fn prefix_caching_enabled(&self) -> bool {
        self.prefix_caching_enabled
    }

    /// Raw GPU base address for Pool 1A (`KvPoolKind::SwaRing`), or `0` when absent/CPU-only.
    pub fn swa_ring_pool_ptr(&self) -> usize {
        self.swa_ring_pool_ptr
    }

    pub fn kv_alloc_ms(&self) -> f64 {
        self.kv_alloc_ms
    }

    pub fn cpu_offload_init_ms(&self) -> f64 {
        self.cpu_offload_init_ms
    }

    pub fn cudagraph_warmup_ms(&self) -> f64 {
        self.cudagraph_warmup_ms
    }

    pub fn island_ready_ms(&self) -> f64 {
        self.island_ready_ms
    }

    /// Snapshot the most recent non-empty `ExecutionPlan` (GPU <-> CPU KV block transfers and
    /// Pool 3 GDN/PLE checkpoint operations) emitted by this island's coordinator.
    pub fn last_execution_plan(&self) -> ExecutionPlan {
        self.last_execution_plan.read().clone()
    }

    /// Drain all buffered `(ExecutionPlanStage, ExecutionPlan)` entries emitted since the last
    /// drain (exposing `kv_transfers` and `pool3_checkpoints` to external callers / telemetry).
    pub fn drain_execution_plans(&self) -> Vec<(ExecutionPlanStage, ExecutionPlan)> {
        let mut q = self.pending_execution_plans.lock();
        q.drain(..).collect()
    }

    /// Register or clear an external `ExecutionPlanHook` invoked synchronously on every
    /// non-empty `PreForward` / `PostCommit` `ExecutionPlan` (`kv_transfers` & `pool3_checkpoints`).
    pub fn set_execution_plan_hook(&self, hook: Option<ExecutionPlanHook>) {
        *self.execution_plan_hook.write() = hook;
    }

    /// Whether external real-kernel Pool 3 checkpoint planning & auto-commit is active on this island.
    pub fn external_pool3_ready(&self) -> bool {
        self.external_pool3_ready.load(Ordering::Acquire)
    }

    /// Explicitly enable/disable external real-kernel Pool 3 checkpoint planning & auto-commit
    /// once a real GPU Pool 3 `Save`/`Restore`/`Evict` execution path is mounted.
    pub fn set_external_pool3_ready(&self, ready: bool) {
        self.external_pool3_ready.store(ready, Ordering::Release);
    }

    pub fn worker_vram_reports(&self) -> &[(i32, u64, u64)] {
        &self.worker_vram_reports
    }

    pub fn is_idle(&self) -> bool {
        self.idle.load(Ordering::Acquire)
    }

    pub fn startup_capacity_lines(&self) -> &[String] {
        &self.startup_lines
    }

    pub fn kv_stats(&self) -> KvPoolStats {
        self.kv_stats_cache.read().clone()
    }

    pub fn cuda_graph_captures(&self) -> u64 {
        self.cuda_graph_captures.load(Ordering::Relaxed)
    }

    pub fn cuda_graph_replays(&self) -> u64 {
        self.cuda_graph_replays.load(Ordering::Relaxed)
    }

    /// Submit a request returning a bounded `tokio::sync::mpsc::Receiver<TokenDelta>`.
    pub fn submit_bounded(&self, incoming: IncomingRequest) -> Result<mpsc::Receiver<TokenDelta>> {
        self.submit_bounded_with_grammar(incoming, None)
    }

    /// Submit a request with an optional `TokenGrammarController` returning a bounded receiver.
    pub fn submit_bounded_with_grammar(
        &self,
        incoming: IncomingRequest,
        grammar: Option<BoxedTokenGrammar>,
    ) -> Result<mpsc::Receiver<TokenDelta>> {
        self.submit_bounded_with_grammar_and_hint(incoming, grammar, None)
    }

    /// Submit a request with optional grammar & cross-DP [`PeerHint`] returning a bounded receiver.
    pub fn submit_bounded_with_grammar_and_hint(
        &self,
        incoming: IncomingRequest,
        grammar: Option<BoxedTokenGrammar>,
        peer_hint: Option<PeerHint>,
    ) -> Result<mpsc::Receiver<TokenDelta>> {
        if incoming.prompt_token_ids.is_empty() {
            return Err(Sm75Error::InvalidConfig(format!(
                "request '{}' has empty prompt_token_ids",
                incoming.request_id
            )));
        }
        let (tx, rx) = mpsc::channel(STREAM_CHANNEL_CAPACITY);
        self.inbox.push(IslandCommand::Submit {
            incoming,
            grammar,
            peer_hint,
            tx: DeltaSender::Bounded(tx),
            submitted_at: Instant::now(),
        })?;
        Ok(rx)
    }

    /// Submit a request returning an unbounded `tokio::sync::mpsc::UnboundedReceiver<TokenDelta>`
    /// (zero-copy adapter compatibility with `sm75_server::RequestExecutor`).
    pub fn submit_unbounded(
        &self,
        incoming: IncomingRequest,
    ) -> Result<mpsc::UnboundedReceiver<TokenDelta>> {
        self.submit_unbounded_with_grammar(incoming, None)
    }

    /// Submit a request with an optional `TokenGrammarController` returning an unbounded receiver.
    pub fn submit_unbounded_with_grammar(
        &self,
        incoming: IncomingRequest,
        grammar: Option<BoxedTokenGrammar>,
    ) -> Result<mpsc::UnboundedReceiver<TokenDelta>> {
        self.submit_unbounded_with_grammar_and_hint(incoming, grammar, None)
    }

    /// Submit a request with optional grammar & cross-DP [`PeerHint`] returning an unbounded receiver.
    pub fn submit_unbounded_with_grammar_and_hint(
        &self,
        incoming: IncomingRequest,
        grammar: Option<BoxedTokenGrammar>,
        peer_hint: Option<PeerHint>,
    ) -> Result<mpsc::UnboundedReceiver<TokenDelta>> {
        if incoming.prompt_token_ids.is_empty() {
            return Err(Sm75Error::InvalidConfig(format!(
                "request '{}' has empty prompt_token_ids",
                incoming.request_id
            )));
        }
        let (tx, rx) = mpsc::unbounded_channel();
        self.inbox.push(IslandCommand::Submit {
            incoming,
            grammar,
            peer_hint,
            tx: DeltaSender::Unbounded(tx),
            submitted_at: Instant::now(),
        })?;
        Ok(rx)
    }

    /// Queue an abort for `request_id` on this island.
    pub fn abort_request(&self, request_id: RequestId) -> bool {
        self.inbox
            .push(IslandCommand::Abort { request_id })
            .is_ok()
    }

    /// Gracefully shut down the island coordinator, join its N-GPU `WorkerPool`, and drain
    /// an island-owned L3 V5 SSD write coordinator (when not shared across `Sm75Engine`).
    pub fn shutdown_drain(&self) -> bool {
        if self.shut_down.swap(true, Ordering::AcqRel) {
            return self.ssd_drained.load(Ordering::Acquire);
        }
        self.inbox.signal_shutdown();
        if let Some(handle) = self.thread_handle.lock().take() {
            let _ = handle.join();
        }
        self.ssd_drained.load(Ordering::Acquire)
    }

    /// Gracefully shut down the island coordinator and its underlying N-GPU `WorkerPool`.
    pub fn shutdown(&self) {
        let _ = self.shutdown_drain();
    }
}

impl Drop for EngineIsland {
    fn drop(&mut self) {
        self.shutdown();
    }
}

pub(crate) fn build_real_weights_kv_plan(
    config: &Sm75Config,
    min_kv_blocks: u64,
    actual_kv_bytes_per_rank: u64,
) -> KvCapacityPlan {
    build_real_weights_kv_plan_with_swa_ckpt(config, min_kv_blocks, actual_kv_bytes_per_rank, None)
}

pub(crate) fn build_real_weights_kv_plan_with_swa_ckpt(
    config: &Sm75Config,
    min_kv_blocks: u64,
    actual_kv_bytes_per_rank: u64,
    explicit_swa_ckpt_slots: Option<u32>,
) -> KvCapacityPlan {
    let page_size = DEFAULT_PAGE_SIZE;
    let dcp_size = config.topology.dcp.max(1);
    let g = config.geometry();
    let layout = KvPoolLayout::compute(config, page_size);
    let pool1a_swa_seq_slots = if layout.swa_ring_slot_bytes_per_rank > 0 {
        config.max_num_seqs.clamp(1, MAX_MUSE_SWA_RING_SLOTS)
    } else {
        0
    };
    let pool1a_swa_bytes_per_rank = layout.swa_ring_bytes_per_rank;
    let muse_prefix_on = config
        .effective_tuning
        .as_ref()
        .map(|e| e.enable_prefix_caching)
        .unwrap_or(config.enable_prefix_caching);
    let pool1a_swa_ckpt_slots = if layout.swa_ring_slot_bytes_per_rank > 0 && muse_prefix_on {
        explicit_swa_ckpt_slots.unwrap_or_else(|| resolve_muse_swa_ckpt_max_slots(config))
    } else {
        0
    };
    let pool1a_swa_ckpt_bytes_per_rank =
        (pool1a_swa_ckpt_slots as u64).saturating_mul(layout.swa_ring_slot_bytes_per_rank);
    let total_blocks = min_kv_blocks.max(1);
    let pool1_blocks = total_blocks;
    let pool1_bytes_per_rank = pool1_blocks * layout.main_all_layers_page_bytes;
    let pool2_blocks = if layout.has_qsa_indexer { total_blocks } else { 0 };
    let pool2_bytes_per_rank = pool2_blocks * layout.indexer_all_layers_page_bytes;
    let pool3_seq_slots = if layout.num_gdn_layers > 0 || layout.num_ple_layers > 0 {
        config.max_num_seqs.max(1)
    } else {
        0
    };
    let pool3_ckpt_slots = sm75_kvcache::capacity::resolve_pool3_ckpt_slots(config, pool3_seq_slots);
    let pool3_bytes_per_rank =
        ((pool3_seq_slots + pool3_ckpt_slots) as u64) * layout.gdn_slot_bytes_per_rank;
    let pool4_ple_slots = if layout.ple_slot_bytes_per_rank > 0 {
        pool3_seq_slots + pool3_ckpt_slots
    } else {
        0
    };
    let pool4_bytes_per_rank = (pool4_ple_slots as u64) * layout.ple_slot_bytes_per_rank;

    let paged_bytes = pool1_bytes_per_rank.saturating_add(pool2_bytes_per_rank);
    let vllm_uniform_blocks = if layout.vllm_uniform_page_bytes > 0 {
        paged_bytes / layout.vllm_uniform_page_bytes
    } else {
        total_blocks
    };
    let extra_blocks = total_blocks.saturating_sub(vllm_uniform_blocks);
    let padding_reclaimed_bytes_per_rank = extra_blocks * layout.decoupled_page_bytes;

    let logical_page_size = page_size.saturating_mul(dcp_size);
    let tokens_per_logical_block = logical_page_size as u64;
    let total_gpu_kv_tokens = total_blocks * tokens_per_logical_block;
    let effective_max_model_len = if config.max_model_len <= 0 {
        let cap = (total_gpu_kv_tokens.min(g.max_position_embeddings as u64)) as u32;
        let align = logical_page_size.max(1);
        ((cap / align) * align).max(logical_page_size)
    } else {
        (config.max_model_len as u32)
            .min(g.max_position_embeddings)
            .min(total_gpu_kv_tokens.min(u32::MAX as u64) as u32)
            .max(logical_page_size)
    };
    let max_concurrency_ratio = if effective_max_model_len > 0 {
        (total_gpu_kv_tokens as f64) / (effective_max_model_len as f64)
    } else {
        0.0
    };
    let gpu_kv_bytes_per_rank = if actual_kv_bytes_per_rank > 0 {
        actual_kv_bytes_per_rank
    } else {
        pool1a_swa_bytes_per_rank
            .saturating_add(pool1a_swa_ckpt_bytes_per_rank)
            .saturating_add(paged_bytes)
            .saturating_add(pool3_bytes_per_rank)
            .saturating_add(pool4_bytes_per_rank)
    };

    let cpu_kv_bytes = if config.cpu_kv_offload_gib > 0.0 {
        let dp = config.topology.dp.max(1) as f64;
        ((config.cpu_kv_offload_gib as f64) * 1024.0 * 1024.0 * 1024.0 / dp) as u64
    } else {
        0
    };

    let stats = KvPoolStats {
        total_blocks,
        used_blocks: 0,
        page_size: logical_page_size,
        gpu_kv_bytes_per_rank,
        cpu_kv_bytes,
        effective_max_model_len,
        total_gpu_kv_tokens,
        max_concurrency_ratio,
        padding_reclaimed_bytes_per_rank,
        prefix_hit_tokens: 0,
        prefix_query_tokens: 0,
        cpu_to_gpu_bytes: 0,
        gpu_to_cpu_bytes: 0,
        preemptions: 0,
    };

    KvCapacityPlan {
        page_size,
        dcp_size,
        layout,
        pool1a_swa_seq_slots,
        pool1a_swa_bytes_per_rank,
        pool1a_swa_ckpt_slots,
        pool1a_swa_ckpt_bytes_per_rank,
        pool1_blocks,
        pool1_bytes_per_rank,
        pool2_blocks,
        pool2_bytes_per_rank,
        pool3_seq_slots,
        pool3_ckpt_slots,
        pool3_bytes_per_rank,
        pool4_ple_slots,
        pool4_draft_ring_bytes: 0,
        pool4_bytes_per_rank,
        vllm_uniform_blocks,
        stats,
    }
}

#[allow(clippy::too_many_arguments)]
fn island_coordinator_main(
    island_id: usize,
    config: Sm75Config,
    device_ids: Vec<i32>,
    runtime: Arc<CudaRuntime>,
    aot: Option<Arc<Sm75AotLibrary>>,
    engram_table: Option<Arc<PinnedEngramTable>>,
    deferred_ple: Arc<DeferredPleLoad>,
    metrics: Arc<EngineMetrics>,
    spec_enabled: bool,
    router_hooks: Option<IslandRouterHooks>,
    shared_ssd: Option<(Arc<V5DiskPrefixStore>, Arc<V5WriteCoordinator>)>,
    vision_embed_cache: Option<Arc<VisionEmbedCache>>,
    shared_l2_pool: Option<Arc<L2HostSlabPool>>,
    shared_admission: Option<Arc<TinyLfuAdmissionFilter>>,
    peer_kv_domain: Option<Arc<PeerKvDomain>>,
    inbox: Arc<IslandInbox>,
    kv_stats_cache: Arc<RwLock<KvPoolStats>>,
    last_execution_plan: Arc<RwLock<ExecutionPlan>>,
    pending_execution_plans: Arc<Mutex<VecDeque<(ExecutionPlanStage, ExecutionPlan)>>>,
    execution_plan_hook: Arc<RwLock<Option<ExecutionPlanHook>>>,
    external_pool3_ready: Arc<AtomicBool>,
    cuda_graph_captures: Arc<AtomicU64>,
    cuda_graph_replays: Arc<AtomicU64>,
    idle_flag: Arc<AtomicBool>,
    ssd_drained_flag: Arc<AtomicBool>,
    init_tx: std_mpsc::Sender<Result<IslandInitReport>>,
) {
    let t_island_start = Instant::now();
    let use_real_weights = !runtime.is_mock()
        && aot.is_some()
        && is_supported_real_model(config.arch, config.quant)
        && is_real_safetensors_dir(&config.model_path);
    let _legacy_muse_radix_slots = resolve_muse_radix_slots(&config);
    let mut prefix_caching_enabled = if let Some(eff) = config.effective_tuning.as_ref() {
        eff.enable_prefix_caching
    } else if !config.enable_prefix_caching {
        false
    } else {
        resolve_prefix_caching_enabled()
    };
    let leaf_idle_seconds = resolve_leaf_idle_seconds();
    let require_pool3_ckpt = resolve_require_pool3_checkpoint(use_real_weights);
    let external_pool3_ready_init = resolve_external_pool3_ready(use_real_weights);
    external_pool3_ready.store(external_pool3_ready_init, Ordering::Release);

    let (
        mut kv,
        mut workers,
        replica_offload_stores,
        startup_lines,
        kv_alloc_ms,
        cpu_offload_init_ms,
    ) = if use_real_weights {
        // Real-weight path: overlap pinned `init_cpu_kv_offload_store` on a background
        // thread concurrently with `WorkerPool::spawn_with_deferred_ple`, gated on
        // `BlockingSyncLatch` so `cudaSetDeviceFlags(0x04)` always runs before `cudaHostAlloc`!
        let predicted_page_bytes =
            KvPoolLayout::compute(&config, DEFAULT_PAGE_SIZE).decoupled_page_bytes as usize;
        let predicted_slot_bytes = predicted_page_bytes
            .saturating_mul(device_ids.len())
            .max(predicted_page_bytes);
        let blocking_latch = BlockingSyncLatch::new(device_ids.len());
        let want_bg_offload = config.cpu_kv_offload_gib > 0.0
            && predicted_slot_bytes > 0
            && !(config.arch == ModelArch::MuseGlimmer15_30B && !prefix_caching_enabled);
        let offload_bg_handle = if want_bg_offload {
            let cfg_off = config.clone();
            let rt_off = Arc::clone(&runtime);
            let latch_off = Arc::clone(&blocking_latch);
            thread::Builder::new()
                .name(format!("sm75-offload-init-{island_id}"))
                .spawn(move || -> (Option<CpuKvOffloadStore>, f64) {
                    if !latch_off.wait() {
                        return (None, 0.0);
                    }
                    let t_off = Instant::now();
                    let store =
                        init_cpu_kv_offload_store(island_id, &cfg_off, &rt_off, predicted_slot_bytes);
                    let off_ms = t_off.elapsed().as_secs_f64() * 1000.0;
                    emit_stage_timing("cpu_offload_init", off_ms, Some(island_id));
                    (store, off_ms)
                })
                .ok()
        } else {
            None
        };

        let workers = match WorkerPool::spawn_with_deferred_ple(
            config.clone(),
            device_ids,
            Arc::clone(&runtime),
            aot.clone(),
            engram_table,
            KvPoolAddrs::default(),
            deferred_ple,
            true,
            Some(Arc::clone(&blocking_latch)),
            Some(island_id),
        ) {
            Ok(w) => w,
            Err(err) => {
                blocking_latch.abort();
                if let Some(handle) = offload_bg_handle {
                    let _ = handle.join();
                }
                let _ = init_tx.send(Err(err));
                return;
            }
        };

        let bg_offload_attempted = offload_bg_handle.is_some();
        let (prealloc_offload, prealloc_offload_ms) = match offload_bg_handle {
            Some(handle) => handle.join().unwrap_or((None, 0.0)),
            None => (None, 0.0),
        };

        let t_kv_alloc = Instant::now();
        let min_blocks = workers.allocated_kv_blocks().unwrap_or(64);
        let actual_kv_bytes = workers
            .worker_vram_reports()
            .first()
            .map(|&(_, _, kv_b)| kv_b)
            .unwrap_or(0);
        let plan = build_real_weights_kv_plan_with_swa_ckpt(
            &config,
            min_blocks,
            actual_kv_bytes,
            workers.allocated_swa_ckpt_slots(),
        );
        let page_bytes = plan.layout.decoupled_page_bytes as usize;
        let worker_total_block_bytes = workers.total_kv_block_payload_bytes();
        // Align `CpuKvOffloadStore` physical slot size with `workers.total_kv_block_payload_bytes()`
        // (`world_size * payload_per_rank`) so each TP rank reads/writes its disjoint slice
        // `[rank * payload_per_rank .. (rank + 1) * payload_per_rank]` with 100% byte alignment!
        let offload_slot_bytes = if worker_total_block_bytes > 0 {
            worker_total_block_bytes.max(page_bytes)
        } else {
            page_bytes
        };
        let startup_lines = plan.stats.vllm_compat_startup_lines();
        // Reuse background-pinned `CpuKvOffloadStore` when slot size matches; safely re-init on mismatch.
        let (offload, cpu_offload_init_ms) = if config.cpu_kv_offload_gib <= 0.0
            || (config.arch == ModelArch::MuseGlimmer15_30B && !prefix_caching_enabled)
            || (bg_offload_attempted && offload_slot_bytes == predicted_slot_bytes)
        {
            (prealloc_offload, prealloc_offload_ms)
        } else {
            drop(prealloc_offload);
            let t_off = Instant::now();
            let store =
                init_cpu_kv_offload_store(island_id, &config, &runtime, offload_slot_bytes);
            let off_ms = t_off.elapsed().as_secs_f64() * 1000.0;
            emit_stage_timing("cpu_offload_init", off_ms, Some(island_id));
            (store, off_ms)
        };
        // Logical KvCacheManager managing physical block IDs in `0..min_blocks`, Pool 3 GDN/PLE
        // atomic checkpoints, GDS/Leaf-Last Radix prefix reuse, and pinned CPU KV offload.
        // CRITICAL: Enable external GPU DMA immediately on real-weight path because real KV pools
        // live on per-rank GPU workers; this prevents falling back to synthetic metadata-only
        // `block_id.to_le_bytes()` tags or inflating `gpu_to_cpu_bytes` / `cpu_to_gpu_bytes`!
        let mut kv = KvCacheManager::new(plan, offload);
        kv.set_external_gpu_dma(true);
        kv.set_leaf_idle_seconds(leaf_idle_seconds);
        kv.attach_metrics(Arc::clone(&metrics));
        let kv_alloc_ms = t_kv_alloc.elapsed().as_secs_f64() * 1000.0;
        emit_stage_timing("kv_alloc", kv_alloc_ms, Some(island_id));
        (
            kv,
            workers,
            None,
            startup_lines,
            kv_alloc_ms,
            cpu_offload_init_ms,
        )
    } else {
        // 1. Initialize decoupled 4-pool GPU KV cache + optional `/dev/shm`-free CPU KV offload.
        let t_kv_alloc = Instant::now();
        let mut gpu_mem_bytes_opt: Option<u64> = None;
        for &dev in &device_ids {
            match runtime.device_info(dev) {
                Ok(info) => {
                    let b = info.total_global_mem_bytes as u64;
                    gpu_mem_bytes_opt = Some(gpu_mem_bytes_opt.map_or(b, |cur| cur.min(b)));
                }
                Err(err) => {
                    let _ = init_tx.send(Err(err));
                    return;
                }
            }
        }
        let gpu_mem_bytes = gpu_mem_bytes_opt.unwrap_or(0);
        let avail_kv_bytes = estimate_available_kv_bytes_per_rank(&config, gpu_mem_bytes);
        let plan = match compute_auto_capacity(&config, avail_kv_bytes, DEFAULT_PAGE_SIZE) {
            Ok(p) => p,
            Err(err) => {
                let _ = init_tx.send(Err(err));
                return;
            }
        };
        let page_bytes = plan.layout.decoupled_page_bytes as usize;
        let startup_lines = plan.stats.vllm_compat_startup_lines();

        let t_off = Instant::now();
        let (offload_arc, replica_stores) = if config.arch == ModelArch::MuseGlimmer15_30B
            && !prefix_caching_enabled
        {
            (None, None)
        } else {
            // On the `!use_real_weights` single-backing GPU path, only one `CpuKvOffloadStore`
            // is ever mounted in `KvCacheManager` (group-0 leader). Allocate only that single
            // leader slab so `(num_groups - 1) / num_groups` host pinned RAM is never wasted.
            let single =
                init_cpu_kv_offload_store(island_id, &config, &runtime, page_bytes).map(Arc::new);
            let group0_replica = single.as_ref().and_then(|store| {
                let grp0 = KvReplicaGroup::from_config(0, &config);
                grp0.dedup_active.then(|| {
                    tracing::info!(
                        island_id,
                        tp = config.topology.tp,
                        kv_heads = config.geometry().num_key_value_heads.max(1),
                        dedup_factor = grp0.group_size,
                        "enabled single-slab leader CpuKvOffloadStore for DCP==1 (zero unused sibling slabs)"
                    );
                    vec![(grp0, Arc::clone(store))]
                })
            });
            (single, group0_replica)
        };
        let cpu_offload_init_ms = t_off.elapsed().as_secs_f64() * 1000.0;
        emit_stage_timing("cpu_offload_init", cpu_offload_init_ms, Some(island_id));

        let mut kv = if runtime.backend() == CudaBackend::RealCuda {
            match KvCacheManager::new_with_gpu_backing_and_shared_offload(
                &runtime,
                plan,
                offload_arc,
            ) {
                Ok(m) => m,
                Err(err) => {
                    let _ = init_tx.send(Err(err));
                    return;
                }
            }
        } else {
            KvCacheManager::new_with_shared_offload(plan, offload_arc)
        };
        kv.set_leaf_idle_seconds(leaf_idle_seconds);
        kv.attach_metrics(Arc::clone(&metrics));
        let kv_alloc_ms = (t_kv_alloc.elapsed().as_secs_f64() * 1000.0 - cpu_offload_init_ms)
            .max(0.0);
        emit_stage_timing("kv_alloc", kv_alloc_ms, Some(island_id));

        let kv_pools = KvPoolAddrs {
            main_attention: kv
                .allocator()
                .pool_device_ptr(KvPoolKind::MainAttention)
                .map_or(0, |p| p as usize),
            qsa_indexer: kv
                .allocator()
                .pool_device_ptr(KvPoolKind::QsaIndexer)
                .map_or(0, |p| p as usize),
            gdn_recurrent: kv
                .allocator()
                .pool_device_ptr(KvPoolKind::GdnRecurrent)
                .map_or(0, |p| p as usize),
            aux_state_and_draft: kv
                .allocator()
                .pool_device_ptr(KvPoolKind::AuxStateAndDraft)
                .map_or(0, |p| p as usize),
            swa_ring: kv
                .allocator()
                .pool_device_ptr(KvPoolKind::SwaRing)
                .map_or(0, |p| p as usize),
        };

        // 2. Spawn 1-process N-GPU `WorkerPool` for this TP island.
        let workers = match WorkerPool::spawn_with_deferred_ple(
            config.clone(),
            device_ids,
            Arc::clone(&runtime),
            aot.clone(),
            engram_table,
            kv_pools,
            deferred_ple,
            false,
            None,
            Some(island_id),
        ) {
            Ok(w) => w,
            Err(err) => {
                let _ = init_tx.send(Err(err));
                return;
            }
        };
        (
            kv,
            workers,
            replica_stores,
            startup_lines,
            kv_alloc_ms,
            cpu_offload_init_ms,
        )
    };

    // Enable Premix L2 state tiering (0 B pinned at startup; lazy slabs capped by
    // (safe_ram - cpu_kv_offload_bytes) / 6 / dp). Skipped for stateless-attention architectures
    // without GDN/PLE recurrent layers (e.g. Muse-Glimmer).
    let swa_ring_pool_ptr = kv
        .allocator()
        .pool_device_ptr(KvPoolKind::SwaRing)
        .map_or(0, |p| p as usize);
    if swa_ring_pool_ptr != 0 {
        tracing::debug!(
            island_id,
            swa_ring_pool_ptr,
            swa_ring_slots = kv.capacity_plan().pool1a_swa_seq_slots,
            swa_ring_bytes_per_rank = kv.capacity_plan().pool1a_swa_bytes_per_rank,
            "acquired Pool 1A SwaRing GPU base pointer for island lifecycle"
        );
    }
    let premix_l2_enabled = if let Some(eff) = config.effective_tuning.as_ref() {
        eff.enable_premix_l2
    } else if !config.tuning.enable_premix_l2 {
        false
    } else {
        resolve_premix_l2_enabled()
    };
    if config.arch == ModelArch::MuseGlimmer15_30B
        && premix_l2_enabled
        && prefix_caching_enabled
        && kv.has_swa_checkpoints_enabled()
        && config.cpu_kv_offload_gib > 0.0
    {
        // Attach a lightweight metadata/telemetry Premix L2 tier tracking Muse Pool 1A SWA-2048
        // L1 <-> L2 transitions while per-rank `MuseSwaCheckpointBank` owns the real lazy-pinned
        // `HostStateSlab` (25% of `cpu_kv_offload_gib`), avoiding duplicate host RAM allocation.
        let swa_snap_bytes = kv.capacity_plan().layout.swa_ring_slot_bytes_per_rank.max(1) as f64;
        let dp = config.topology.dp.max(1) as f64;
        let tp = config.topology.tp.max(1) as f64;
        let max_swa_l2_slots = if runtime.is_mock() {
            16usize
        } else {
            let swa_budget = (config.cpu_kv_offload_gib as f64)
                * 0.25
                * 1024.0
                * 1024.0
                * 1024.0
                / (dp * tp);
            ((swa_budget / swa_snap_bytes).floor() as usize).clamp(1, 64)
        };
        if let Ok(tier) = StateTierIndex::new_metadata_only(1, max_swa_l2_slots) {
            kv.attach_state_tier(tier);
        }
    } else if config.arch != ModelArch::MuseGlimmer15_30B && premix_l2_enabled {
        let max_l2_slots = if runtime.is_mock() {
            16
        } else if let Some(eff) = config.effective_tuning.as_ref() {
            eff.l2_state_max_slots
                .filter(|&n| n > 0)
                .or_else(|| resolve_l2_max_slots(false, config.arch))
                .unwrap_or(64)
        } else if let Some(n) = config.tuning.l2_state_max_slots.filter(|&n| n > 0) {
            n
        } else {
            resolve_l2_max_slots(false, config.arch).unwrap_or(64)
        };
        let layout = &kv.capacity_plan().layout;
        let slot_bytes = layout
            .gdn_slot_bytes_per_rank
            .saturating_add(layout.ple_slot_bytes_per_rank)
            .max(1) as usize;
        // PR #57 zero-split-brain: attach zero-allocation metadata-only `StateTierIndex`
        // (`0 B` ghost pinned RAM!) while real L2 state bytes live in `L2HostSlabPool::ClassC`.
        match StateTierIndex::new_metadata_only(slot_bytes, max_l2_slots.max(1)) {
            Ok(tier) => {
                kv.attach_state_tier(tier);
            }
            Err(err) => {
                tracing::warn!(
                    island_id,
                    arch = ?config.arch,
                    error = %err,
                    "metadata-only StateTierIndex unavailable; continuing with L1-only Pool 3"
                );
            }
        }
    }
    if let Some(ref pool) = shared_l2_pool {
        kv.attach_l2_pool(Arc::clone(pool));
    }
    if let Some(ref dom) = peer_kv_domain {
        workers.set_peer_kv_domain(Some(Arc::clone(dom)));
    }
    let _shared_admission = shared_admission;
    // Attach shared L3 V5 SSD prefix store/coordinator when provided by `Sm75Engine`, or
    // initialize an island-owned store/coordinator when `EngineIsland::start` is used directly.
    let island_owns_ssd = if let Some((store, coord)) = shared_ssd {
        if let Some(ref pool) = shared_l2_pool {
            register_ssd_l2_pool_for_coord(&coord, pool);
        }
        kv.attach_ssd_v5(store, coord);
        false
    } else if config.ssd_cache.is_enabled() {
        let staging_budget_bytes = default_ssd_staging_budget_bytes(&config.ssd_cache);
        match kv.enable_ssd_v5(&config.ssd_cache, staging_budget_bytes) {
            Ok(()) => {
                if let (Some(coord), Some(pool)) = (kv.ssd_coord(), shared_l2_pool.as_ref()) {
                    register_ssd_l2_pool_for_coord(coord, pool);
                }
                tracing::info!(
                    island_id,
                    dir = %config.ssd_cache.ssd_cache_dir.as_deref().unwrap_or(""),
                    max_gb = config.ssd_cache.ssd_cache_max_gb,
                    staging_budget_bytes,
                    direct_io = config.ssd_cache.ssd_cache_direct_io,
                    read_threads = config.ssd_cache.ssd_cache_read_threads,
                    pinned_slots = config.ssd_cache.ssd_cache_pinned_slots,
                    "enabled island-local L3 V5 SSD prefix cache"
                );
                true
            }
            Err(Sm75Error::CapacityUnavailable(msg)) => {
                tracing::warn!(
                    island_id,
                    error = %msg,
                    "L3 V5 SSD prefix cache skipped due to CapacityUnavailable"
                );
                false
            }
            Err(err) => {
                tracing::warn!(
                    island_id,
                    error = %err,
                    "failed to enable L3 V5 SSD prefix cache; continuing without SSD cache"
                );
                false
            }
        }
    } else {
        false
    };
    workers.set_vision_embed_cache(vision_embed_cache);
    if let (Some(store), Some(coord)) = (kv.ssd_store(), kv.ssd_coord()) {
        let shared_any: Arc<dyn std::any::Any + Send + Sync> =
            Arc::new((Arc::clone(store), Arc::clone(coord)));
        if let Err(err) = workers.attach_shared_ssd_v5(shared_any) {
            tracing::warn!(
                island_id,
                error = %err,
                "failed to attach shared L3 V5 SSD store/coordinator to workers; continuing"
            );
        }
    }
    sync_ssd_kv_metrics(&kv, &metrics);

    let init_kv_stats = kv.stats();
    metrics.set_island_gauges(
        island_id,
        0,
        0,
        init_kv_stats.used_blocks,
        init_kv_stats.total_blocks,
    );
    metrics.set_island_l2_gauges(island_id, &kv.l2_state_metrics());
    sync_swa_ring_metrics(&kv, &metrics, island_id);

    if use_real_weights
        && config.topology.dcp == 1
        && config.topology.tp > 1
        && config.geometry().num_key_value_heads < config.topology.tp
        && config.topology.tp % config.geometry().num_key_value_heads == 0
    {
        let kv_heads = config.geometry().num_key_value_heads.max(1);
        tracing::info!(
            island_id,
            tp = config.topology.tp,
            kv_heads,
            d2h_dedup_factor = config.topology.tp / kv_heads,
            "DCP==1 replicated KV heads active on real-weight path: leader-only GPU->CPU D2H deduplication enabled"
        );
    }

    // 3. Build optional host speculative drafter (mock/CPU path; real weights use
    //    worker-colocated GPU speculative decoding inside `Qwen4FullGpuRunner`).
    let has_worker_spec = use_real_weights && !matches!(config.spec_mode, SpecMode::Off);
    let mut drafter: Option<Box<dyn SpecDrafter>> = if use_real_weights {
        None
    } else {
        match build_drafter(&config, Arc::clone(&runtime), aot) {
            Ok(d) => d,
            Err(err) => {
                workers.shutdown();
                let _ = init_tx.send(Err(err));
                return;
            }
        }
    };

    let worker_vram_reports = workers.worker_vram_reports();
    if let Some(pack_status) = workers.pack_cache_status() {
        metrics.record_pack_cache_status(pack_status);
    }
    if prefix_caching_enabled
        && kv.capacity_plan().pool1a_swa_seq_slots > 0
        && kv.capacity_plan().pool1a_swa_ckpt_slots == 0
    {
        tracing::info!(
            island_id,
            swa_ring_slots = kv.capacity_plan().pool1a_swa_seq_slots,
            "disabling Radix prefix caching for Muse-Glimmer because 0 Pool 1A SWA checkpoint slots fit in VRAM"
        );
        prefix_caching_enabled = false;
    }
    let (async_kv_tx, async_kv_rx) = std_mpsc::channel::<AsyncKvLoadSignal>();
    let mut staged_async_signals: VecDeque<AsyncKvLoadSignal> = VecDeque::new();
    let mut pending_async_kv_loads: HashMap<KvLoadTicketId, PendingIslandKvLoad> = HashMap::new();
    let max_num_seqs = config.max_num_seqs.max(1) as usize;
    let idle_coalesce_override_ms: Option<u64> = config
        .effective_tuning
        .as_ref()
        .map(|e| e.idle_coalesce_ms)
        .or(config.tuning.idle_coalesce_ms);
    let idle_coalesce_env = std::env::var("SM75_IDLE_COALESCE_MS").ok();
    let ssd_drain_timeout_ms = config.ssd_cache.ssd_cache_drain_timeout_ms;
    let ssd_identity_key = ssd_v5_identity_key(&config);
    let ssd_min_ctx = config.ssd_cache.ssd_cache_min_context_tokens;
    let ssd_interval_tokens = config.ssd_cache.ssd_cache_interval_tokens;
    let prefill_coalesce = config
        .effective_tuning
        .as_ref()
        .map(PrefillCoalesceConfig::from_effective)
        .unwrap_or_else(PrefillCoalesceConfig::from_env);
    let mut scheduler = ContinuousBatchScheduler::new(config.clone())
        .with_prefix_caching_enabled(prefix_caching_enabled)
        .with_require_pool3_checkpoint(require_pool3_ckpt)
        .with_require_swa_checkpoint(true)
        .with_external_pool3_ready(external_pool3_ready_init)
        .with_prefill_coalesce(prefill_coalesce);
    let coord_start = Instant::now();
    let mut step_epoch: u64 = 0;
    let cudagraph_warmup_ms = workers.cudagraph_warmup_ms();
    let island_ready_ms = t_island_start.elapsed().as_secs_f64() * 1000.0;
    emit_stage_timing("island_ready", island_ready_ms, Some(island_id));
    let init_report = IslandInitReport {
        device_ids: workers.device_ids().to_vec(),
        domain_topology: workers.p2p_domain_topology().clone(),
        kv_stats: kv.stats(),
        startup_lines,
        pix_group_size: workers.p2p_topology().pix_group_size(),
        uses_real_weights: use_real_weights,
        prefix_caching_enabled,
        swa_ring_pool_ptr,
        worker_vram_reports,
        kv_alloc_ms,
        cpu_offload_init_ms,
        cudagraph_warmup_ms,
        island_ready_ms,
    };
    if init_tx.send(Ok(init_report)).is_err() {
        workers.shutdown();
        return;
    }

    let max_num_seqs_u32 = max_num_seqs as u32;
    // 4. Coordinator event + continuous-batching step loop with Phase-B CPU/GPU overlap
    //    and reusable scratch allocations across steps.
    let mut active_reqs: HashMap<SeqId, ActiveReqMeta> = HashMap::new();
    let mut req_id_to_seq: HashMap<RequestId, SeqId> = HashMap::new();
    let mut pending_proposals: HashMap<SeqId, DraftProposal> = HashMap::new();
    let mut staged_commands: VecDeque<IslandCommand> = VecDeque::new();
    let mut staged_shutdown = false;
    let mut deferred_sends: Vec<(SeqId, RequestId, u64, DeltaSender, TokenDelta)> = Vec::new();
    let mut deferred_aborts: Vec<(SeqId, RequestId, u64)> = Vec::new();
    let mut deferred_metrics_dirty = false;
    let mut probe_seqs: Vec<SequenceStep> = Vec::new();
    let mut last_tokens: Vec<u32> = Vec::new();
    let mut draft_pairs: Vec<(SeqId, Vec<u32>)> = Vec::new();
    let mut slot_pairs: Vec<(SeqId, u8)> = Vec::new();
    let mut outcomes: Vec<SeqStepOutcome> = Vec::new();
    let mut rb_seqs: Vec<u64> = Vec::new();
    let mut rb_steps: Vec<u32> = Vec::new();
    let mut pending_spec_stats: HashMap<SeqId, PendingSpecStat> = HashMap::new();
    let mut pending_ssd_exports: Vec<PendingSsdV5Export> = Vec::new();
    let mut block_table_pool: Vec<Vec<i32>> = Vec::new();
    let mut prev_plan: Option<Arc<StepPlan>> = None;

    let flush_deferred_post_step =
        |scheduler: &ContinuousBatchScheduler,
         kv: &KvCacheManager,
         metrics: &Arc<EngineMetrics>,
         router_hooks: &Option<IslandRouterHooks>,
         kv_stats_cache: &Arc<RwLock<KvPoolStats>>,
         active_reqs: &HashMap<SeqId, ActiveReqMeta>,
         req_id_to_seq: &HashMap<RequestId, SeqId>,
         dirty: &mut bool,
         sends: &mut Vec<(SeqId, RequestId, u64, DeltaSender, TokenDelta)>,
         aborts: &mut Vec<(SeqId, RequestId, u64)>| {
            // Strictly sync per-island gauges (DP-safe, zero atomic flapping), L2 telemetry,
            // KV stats, and accurate remaining-token router load BEFORE delivering terminal deltas.
            if *dirty {
                let live_stats = kv.stats();
                let snap = scheduler.metrics_snapshot(kv);
                metrics.set_island_gauges(
                    island_id,
                    snap.running as u64,
                    snap.waiting as u64,
                    snap.kv_used_blocks as u64,
                    snap.kv_total_blocks as u64,
                );
                kv.sync_l2_metrics();
                metrics.set_island_l2_gauges(island_id, &kv.l2_state_metrics());
                sync_ssd_kv_metrics(kv, metrics);
                sync_swa_ring_metrics(kv, metrics, island_id);
                sync_router_telemetry_with_active(
                    router_hooks,
                    island_id,
                    &live_stats,
                    active_reqs,
                    req_id_to_seq,
                );
                *kv_stats_cache.write() = live_stats;
                *dirty = false;
            }
            for (seq_id, req_id, prompt_len, tx, delta) in sends.drain(..) {
                let is_finished = delta.finished;
                match tx.try_send(delta) {
                    Ok(()) => {}
                    Err(TrySendDeltaError::Closed) => {
                        if !is_finished {
                            aborts.push((seq_id, req_id, prompt_len));
                        }
                    }
                    Err(TrySendDeltaError::Full(d)) => {
                        if !tx.send(d) && !is_finished {
                            aborts.push((seq_id, req_id, prompt_len));
                        }
                    }
                }
            }
        };

    let drain_rejected_oversized =
        |scheduler: &mut ContinuousBatchScheduler,
         kv: &mut KvCacheManager,
         active_reqs: &mut HashMap<SeqId, ActiveReqMeta>,
         req_id_to_seq: &mut HashMap<RequestId, SeqId>,
         pending_proposals: &mut HashMap<SeqId, DraftProposal>,
         router_hooks: &Option<IslandRouterHooks>| -> bool {
            let rejected = scheduler.take_rejected_oversized();
            if rejected.is_empty() {
                return false;
            }
            for (seq_id, req_id, err_msg) in rejected {
                pending_proposals.remove(&seq_id);
                req_id_to_seq.remove(&req_id);
                if let Some(mut meta) = active_reqs.remove(&seq_id) {
                    free_swa_ring_slot_for_meta(kv, &mut meta);
                    let _ = meta.tx.try_send(TokenDelta {
                        seq_id,
                        request_id: meta.request_id.clone(),
                        token_ids: Vec::new(),
                        finished: true,
                        finish_reason: Some(format!("error: {err_msg}")),
                        prompt_tokens: meta.prompt_len,
                        completion_tokens: meta
                            .total_tokens_est
                            .saturating_sub(meta.prompt_len),
                        cached_tokens: 0,
                        token_logprobs: Vec::new(),
                    });
                    notify_router_finished(
                        router_hooks,
                        island_id,
                        &meta.request_id,
                        meta.prompt_len as u64,
                    );
                } else {
                    notify_router_finished(router_hooks, island_id, &req_id, 0);
                }
            }
            true
        };

    loop {
        // Park cleanly on Condvar whenever there is no active/waiting work (0% CPU/GPU spin -> P8 idle!).
        if !scheduler.has_pending_work() && staged_commands.is_empty() && !staged_shutdown {
            // Deliver any deferred Step N-1 sends & finalized metrics BEFORE parking idle.
            flush_deferred_post_step(
                &scheduler,
                &kv,
                &metrics,
                &router_hooks,
                &kv_stats_cache,
                &active_reqs,
                &req_id_to_seq,
                &mut deferred_metrics_dirty,
                &mut deferred_sends,
                &mut deferred_aborts,
            );
            let _ = workers.wait_until_all_idle(Duration::from_millis(200));
            let mut guard = inbox.mu.lock();
            idle_flag.store(true, Ordering::Release);
            while guard.commands.is_empty() && !guard.shutdown {
                inbox.cv.wait(&mut guard);
            }
            idle_flag.store(false, Ordering::Release);
            let effective_window = Duration::from_millis(
                idle_coalesce_override_ms.unwrap_or_else(|| {
                    resolve_effective_idle_coalesce_ms(
                        idle_coalesce_env.as_deref(),
                        max_num_seqs_u32,
                        scheduler.num_running(),
                        scheduler.num_waiting().saturating_add(guard.commands.len()),
                    )
                }),
            );
            inbox.coalesce_after_idle(&mut guard, max_num_seqs, effective_window);
            if guard.shutdown {
                staged_shutdown = true;
            }
            while let Some(cmd) = guard.commands.pop_front() {
                staged_commands.push_back(cmd);
            }
        } else if let Some(mut guard) = inbox.mu.try_lock() {
            if guard.shutdown {
                staged_shutdown = true;
            }
            while let Some(cmd) = guard.commands.pop_front() {
                staged_commands.push_back(cmd);
            }
        }

        if staged_shutdown {
            for (_, p) in pending_async_kv_loads.drain() {
                p.aborted.store(true, Ordering::Release);
            }
            staged_async_signals.clear();
            flush_deferred_post_step(
                &scheduler,
                &kv,
                &metrics,
                &router_hooks,
                &kv_stats_cache,
                &active_reqs,
                &req_id_to_seq,
                &mut deferred_metrics_dirty,
                &mut deferred_sends,
                &mut deferred_aborts,
            );
            break;
        }

        // Non-blocking poll for completed background async KV loads (`RequestKvLoadState`):
        // background thread already completed NVMe `O_DIRECT` `pread` into `ClassB` pinned leases
        // so `workers.restore_ssd_v5_checkpoint` consumes them in O(1) without stalling decode ITL!
        while let Ok(sig) = async_kv_rx.try_recv() {
            staged_async_signals.push_back(sig);
        }
        while let Some(sig) = staged_async_signals.pop_front() {
            if let Some(pending_load) = pending_async_kv_loads.remove(&sig.ticket) {
                let _prefetched_guard = sig._prefetched;
                let logical_ps_u32 = kv.logical_page_size().max(1);
                let logical_ps = logical_ps_u32 as usize;
                let restored_tokens = if sig.ready {
                    match workers.restore_ssd_v5_checkpoint(
                        &ssd_identity_key,
                        &pending_load.row_key,
                        pending_load.row_len,
                        &pending_load.reserved_blocks,
                        pending_load.reserved_gdn_slot,
                        pending_load.reserved_swa_slot,
                    ) {
                        Ok(toks) => toks,
                        Err(err) => {
                            tracing::warn!(
                                island_id,
                                request_id = %pending_load.request_id,
                                error = %err,
                                "async L3 V5 SSD restore failed; falling back to cold prefill"
                            );
                            0
                        }
                    }
                } else {
                    0
                };
                let aligned_restored =
                    ((restored_tokens / logical_ps_u32) * logical_ps_u32).min(pending_load.row_len);
                let full_blocks = ((aligned_restored as usize) / logical_ps)
                    .min(pending_load.reserved_blocks.len());
                let swa_ok = if aligned_restored > pending_load.existing_hit_tokens
                    && full_blocks > 0
                    && pending_load.reserved_swa_slot >= 0
                {
                    kv.advance_swa_ring_pos(
                        pending_load.reserved_swa_slot,
                        aligned_restored as u64,
                    )
                    .is_ok()
                } else {
                    true
                };
                if aligned_restored > pending_load.existing_hit_tokens && full_blocks > 0 && swa_ok {
                    let kept_ids = pending_load.reserved_blocks[..full_blocks].to_vec();
                    let restored_hashes = compute_restored_prefix_hashes(
                        &kv,
                        &pending_load.prompt_tokens[..aligned_restored as usize],
                        &pending_load.vision_token_positions,
                        &pending_load.tokens_per_image,
                        &pending_load.mm_block_hashes,
                        scheduler.is_native_mtp(),
                    );
                    let valid_hashes = if restored_hashes.len() >= full_blocks {
                        restored_hashes[..full_blocks].to_vec()
                    } else {
                        Vec::new()
                    };
                    if valid_hashes.len() == kept_ids.len() {
                        if let Some(coord) = kv.ssd_coord() {
                            coord.metrics().record_hit_tokens(aligned_restored as u64);
                        }
                        metrics.record_external_prefix_query(pending_load.prompt_len as u64);
                        metrics.record_external_prefix_hit(aligned_restored as u64);
                        sync_ssd_kv_metrics(&kv, &metrics);
                        let has_ple = kv.capacity_plan().pool4_ple_slots > 0;
                        let completed_res = scheduler.complete_async_kv_load(
                            &mut kv,
                            CompletedKvLoad {
                                ticket: pending_load.ticket,
                                restored_block_hashes: valid_hashes.clone(),
                                restored_block_ids: kept_ids,
                                restored_tokens: aligned_restored,
                                preloaded_gdn_slot: pending_load.reserved_gdn_slot,
                                preloaded_ple_slot: if has_ple {
                                    pending_load.reserved_gdn_slot
                                } else {
                                    -1
                                },
                                restored_ckpt_slot: None,
                                mirrored_in_l2: false,
                            },
                        );
                        match completed_res {
                            Ok(Some((seq_id, _gens))) => {
                                record_router_active_prefix_snapshot(
                                    &router_hooks,
                                    island_id,
                                    seq_id,
                                    &valid_hashes,
                                );
                                req_id_to_seq.insert(pending_load.request_id.clone(), seq_id);
                                active_reqs.insert(
                                    seq_id,
                                    ActiveReqMeta {
                                        request_id: pending_load.request_id,
                                        prompt_len: pending_load.prompt_len,
                                        num_computed_tokens: 0,
                                        prompt_counted: false,
                                        prefill_done: false,
                                        last_token: pending_load.last_token,
                                        total_tokens_est: pending_load.prompt_len,
                                        committed_slot_idx: 0,
                                        pending_drafts: Vec::new(),
                                        swa_ring_slot: (pending_load.reserved_swa_slot >= 0)
                                            .then_some(pending_load.reserved_swa_slot),
                                        sampling: pending_load.sampling,
                                        grammar: pending_load.grammar,
                                        ssd_prompt_tokens: Some(pending_load.prompt_tokens),
                                        ssd_mm_block_hashes: pending_load.mm_block_hashes,
                                        ssd_vision_token_positions: pending_load
                                            .vision_token_positions,
                                        ssd_tokens_per_image: pending_load.tokens_per_image,
                                        ssd_last_exported_len: aligned_restored,
                                        deferred_ssd_export: None,
                                        tx: pending_load.tx,
                                        submitted_at: pending_load.submitted_at,
                                        first_token_at: None,
                                        last_token_at: None,
                                    },
                                );
                                continue;
                            }
                            Ok(None) => continue,
                            Err(err) => {
                                tracing::warn!(
                                    island_id,
                                    error = %err,
                                    "complete_async_kv_load rejected; ticket resources released"
                                );
                                notify_router_finished(
                                    &router_hooks,
                                    island_id,
                                    &pending_load.request_id,
                                    pending_load.prompt_len as u64,
                                );
                                continue;
                            }
                        }
                    }
                }
                // Fail-closed fallback: free all reserved GPU blocks/slots and fall back cold.
                if let Some(seq_id) =
                    scheduler.fail_or_cancel_async_kv_load(&mut kv, pending_load.ticket, true)
                {
                    req_id_to_seq.insert(pending_load.request_id.clone(), seq_id);
                    active_reqs.insert(
                        seq_id,
                        ActiveReqMeta {
                            request_id: pending_load.request_id,
                            prompt_len: pending_load.prompt_len,
                            num_computed_tokens: 0,
                            prompt_counted: false,
                            prefill_done: false,
                            last_token: pending_load.last_token,
                            total_tokens_est: pending_load.prompt_len,
                            committed_slot_idx: 0,
                            pending_drafts: Vec::new(),
                            swa_ring_slot: None,
                            sampling: pending_load.sampling,
                            grammar: pending_load.grammar,
                            ssd_prompt_tokens: Some(pending_load.prompt_tokens),
                            ssd_mm_block_hashes: pending_load.mm_block_hashes,
                            ssd_vision_token_positions: pending_load.vision_token_positions,
                            ssd_tokens_per_image: pending_load.tokens_per_image,
                            ssd_last_exported_len: 0,
                            deferred_ssd_export: None,
                            tx: pending_load.tx,
                            submitted_at: pending_load.submitted_at,
                            first_token_at: None,
                            last_token_at: None,
                        },
                    );
                }
            }
        }

        while let Some(cmd) = staged_commands.pop_front() {
            match cmd {
                IslandCommand::Submit {
                    incoming,
                    grammar,
                    peer_hint,
                    tx,
                    submitted_at,
                } => {
                    let req_id = incoming.request_id.clone();
                    let prompt_len = incoming.prompt_token_ids.len() as u32;
                    let last_token = *incoming.prompt_token_ids.last().unwrap_or(&0);
                    let sampling = incoming.sampling.clone();
                    if let Some(hint) = peer_hint {
                        let est_toks = (hint.matched_blocks as u64)
                            .saturating_mul(kv.logical_page_size() as u64)
                            .min(prompt_len as u64);
                        if hint.allow_pix_p2p
                            && workers
                                .peer_kv_domain()
                                .is_some_and(|d| d.is_enabled())
                        {
                            metrics.record_external_prefix_query(est_toks);
                        } else if hint.prefer_shared_l2 && kv.l2_pool().is_some() {
                            metrics.record_external_prefix_query(est_toks);
                        }
                    }
                    let ssd_active = kv.ssd_store().is_some() && prompt_len >= ssd_min_ctx;
                    let ssd_prompt_tokens = ssd_active.then(|| incoming.prompt_token_ids.clone());
                    let ssd_mm_block_hashes = if ssd_active {
                        incoming.mm_block_hashes.clone()
                    } else {
                        Vec::new()
                    };
                    let ssd_vision_token_positions = if ssd_active {
                        incoming.vision_token_positions.clone()
                    } else {
                        Vec::new()
                    };
                    let ssd_tokens_per_image: Vec<u32> = if ssd_active {
                        incoming
                            .vision
                            .as_ref()
                            .map(|v| v.tokens_per_image.clone())
                            .unwrap_or_default()
                    } else {
                        Vec::new()
                    };
                    // Non-blocking async L3 SSD restore path when active `running` batches exist
                    // so active decode steps NEVER stall waiting on NVMe I/O!
                    if ssd_active && prompt_len > 1 && scheduler.num_running() > 0 {
                        let tokens_per_image: &[u32] = incoming
                            .vision
                            .as_ref()
                            .map(|v| v.tokens_per_image.as_slice())
                            .unwrap_or(&[]);
                        let existing_hit_tokens = if prefix_caching_enabled {
                            probe_radix_hit_tokens(
                                &kv,
                                &incoming.prompt_token_ids,
                                &incoming.vision_token_positions,
                                tokens_per_image,
                                &incoming.mm_block_hashes,
                                scheduler.is_native_mtp(),
                                require_pool3_ckpt,
                            )
                        } else {
                            0
                        };
                        if let Some((row_key, row_len)) = find_matching_ssd_v5_checkpoint(
                            &kv,
                            &ssd_identity_key,
                            &incoming.prompt_token_ids,
                            &incoming.mm_block_hashes,
                            &incoming.vision_token_positions,
                            tokens_per_image,
                            existing_hit_tokens,
                        ) {
                            if let Some((res_blocks, res_gdn, res_ple, res_swa)) =
                                reserve_gpu_resources_for_ssd_restore(
                                    &mut kv,
                                    row_len,
                                    step_epoch,
                                    island_id,
                                )
                            {
                                let prompt_clone = incoming.prompt_token_ids.clone();
                                let mm_clone = incoming.mm_block_hashes.clone();
                                let vis_clone = incoming.vision_token_positions.clone();
                                let tpi_clone = tokens_per_image.to_vec();
                                match scheduler.enqueue_async_kv_load(
                                    incoming,
                                    KvLoadTier::L3Ssd,
                                    row_len,
                                    None,
                                    res_blocks.clone(),
                                    res_gdn,
                                    res_ple,
                                    res_swa,
                                ) {
                                    Ok((seq_id, ticket)) => {
                                        let aborted = Arc::new(AtomicBool::new(false));
                                        let row_key_bg = row_key.clone();
                                        pending_async_kv_loads.insert(
                                            ticket,
                                            PendingIslandKvLoad {
                                                ticket,
                                                seq_id,
                                                request_id: req_id.clone(),
                                                prompt_len,
                                                last_token,
                                                sampling,
                                                grammar,
                                                tx,
                                                submitted_at,
                                                prompt_tokens: prompt_clone,
                                                mm_block_hashes: mm_clone,
                                                vision_token_positions: vis_clone,
                                                tokens_per_image: tpi_clone,
                                                row_key,
                                                row_len,
                                                reserved_blocks: res_blocks,
                                                reserved_gdn_slot: res_gdn,
                                                reserved_swa_slot: res_swa,
                                                existing_hit_tokens,
                                                aborted: Arc::clone(&aborted),
                                            },
                                        );
                                        // Spawn true off-thread NVMe `O_DIRECT` `pread` into `ClassB`
                                        // pinned leases so active decode batches NEVER stall on disk I/O!
                                        let store_opt = kv.ssd_store().cloned();
                                        let pool_opt = kv.l2_pool().cloned().or_else(|| {
                                            kv.ssd_coord().map(|c| {
                                                resolve_ssd_l2_pool_for_coord(c, &runtime)
                                            })
                                        });
                                        if let (Some(store_bg), Some(pool_bg)) =
                                            (store_opt, pool_opt)
                                        {
                                            let cfg_bg = config.clone();
                                            let id_bg = ssd_identity_key.clone();
                                            let tx_bg = async_kv_tx.clone();
                                            let spawn_res = thread::Builder::new()
                                                .name(format!("sm75-l3-pread-{island_id}"))
                                                .spawn(move || {
                                                    if aborted.load(Ordering::Acquire) {
                                                        return;
                                                    }
                                                    match prefetch_v5_checkpoint_into_l2_pool(
                                                        &store_bg,
                                                        &pool_bg,
                                                        &cfg_bg,
                                                        &id_bg,
                                                        &row_key_bg,
                                                        row_len,
                                                        &aborted,
                                                    ) {
                                                        Ok(guard) => {
                                                            let ready = !aborted
                                                                .load(Ordering::Acquire);
                                                            let _ = tx_bg.send(AsyncKvLoadSignal {
                                                                ticket,
                                                                ready,
                                                                _prefetched: ready.then_some(guard),
                                                            });
                                                        }
                                                        Err(err) => {
                                                            tracing::warn!(
                                                                island_id,
                                                                error = %err,
                                                                "off-thread async L3 NVMe prefetch failed; falling back to cold prefill"
                                                            );
                                                            let _ = tx_bg.send(AsyncKvLoadSignal {
                                                                ticket,
                                                                ready: false,
                                                                _prefetched: None,
                                                            });
                                                        }
                                                    }
                                                });
                                            if let Err(err) = spawn_res {
                                                tracing::warn!(
                                                    island_id,
                                                    error = %err,
                                                    "failed to spawn async L3 prefetch thread; falling back to cold prefill"
                                                );
                                                let _ = async_kv_tx.send(AsyncKvLoadSignal {
                                                    ticket,
                                                    ready: false,
                                                    _prefetched: None,
                                                });
                                            }
                                        } else {
                                            let _ = async_kv_tx.send(AsyncKvLoadSignal {
                                                ticket,
                                                ready: true,
                                                _prefetched: None,
                                            });
                                        }
                                        continue;
                                    }
                                    Err(err) => {
                                        release_ssd_restore_reservations(
                                            &mut kv,
                                            res_blocks,
                                            res_gdn,
                                            res_swa,
                                            step_epoch,
                                        );
                                        tracing::warn!(
                                            island_id,
                                            error = %err,
                                            "rejected invalid async KV load request"
                                        );
                                        notify_router_finished(
                                            &router_hooks,
                                            island_id,
                                            &req_id,
                                            prompt_len as u64,
                                        );
                                        continue;
                                    }
                                }
                            }
                        }
                    }

                    let (
                        ssd_restored_len,
                        restored_swa_slot,
                        preloaded_blocks,
                        preloaded_hashes,
                        preloaded_gdn_slot,
                    ) = if ssd_active && prompt_len > 1 {
                        let tokens_per_image: &[u32] = incoming
                            .vision
                            .as_ref()
                            .map(|v| v.tokens_per_image.as_slice())
                            .unwrap_or(&[]);
                        let existing_hit_tokens = if prefix_caching_enabled {
                            probe_radix_hit_tokens(
                                &kv,
                                &incoming.prompt_token_ids,
                                &incoming.vision_token_positions,
                                tokens_per_image,
                                &incoming.mm_block_hashes,
                                scheduler.is_native_mtp(),
                                require_pool3_ckpt,
                            )
                        } else {
                            0
                        };
                        try_restore_ssd_v5_for_request(
                            &workers,
                            &mut kv,
                            &metrics,
                            &ssd_identity_key,
                            &incoming.prompt_token_ids,
                            &incoming.mm_block_hashes,
                            &incoming.vision_token_positions,
                            tokens_per_image,
                            existing_hit_tokens,
                            scheduler.is_native_mtp(),
                            step_epoch,
                            island_id,
                        )
                    } else {
                        (0, None, Vec::new(), Vec::new(), -1)
                    };
                    let pre_snapshot_hashes = if router_hooks.is_some()
                        && incoming.prompt_token_ids.len() >= (kv.logical_page_size() as usize)
                    {
                        let tpi: &[u32] = incoming
                            .vision
                            .as_ref()
                            .map(|v| v.tokens_per_image.as_slice())
                            .unwrap_or(&[]);
                        compute_restored_prefix_hashes(
                            &kv,
                            &incoming.prompt_token_ids,
                            &incoming.vision_token_positions,
                            tpi,
                            &incoming.mm_block_hashes,
                            scheduler.is_native_mtp(),
                        )
                    } else {
                        Vec::new()
                    };
                    let add_res = if ssd_restored_len > 0 && !preloaded_blocks.is_empty() {
                        let preloaded_for_err = preloaded_blocks.clone();
                        let hashes_for_err = preloaded_hashes.clone();
                        scheduler
                            .add_request_with_preloaded_kv_with_hashes(
                                incoming,
                                preloaded_blocks,
                                preloaded_hashes,
                                ssd_restored_len,
                                preloaded_gdn_slot,
                            )
                            .map_err(|err| (err, preloaded_for_err, hashes_for_err))
                    } else {
                        scheduler
                            .add_request(incoming)
                            .map_err(|err| (err, Vec::new(), Vec::new()))
                    };
                    match add_res {
                        Ok(seq_id) => {
                            if !pre_snapshot_hashes.is_empty() {
                                record_router_active_prefix_snapshot(
                                    &router_hooks,
                                    island_id,
                                    seq_id,
                                    &pre_snapshot_hashes,
                                );
                            }
                            req_id_to_seq.insert(req_id.clone(), seq_id);
                            active_reqs.insert(
                                seq_id,
                                ActiveReqMeta {
                                    request_id: req_id,
                                    prompt_len,
                                    num_computed_tokens: 0,
                                    prompt_counted: false,
                                    prefill_done: false,
                                    last_token,
                                    total_tokens_est: prompt_len,
                                    committed_slot_idx: 0,
                                    pending_drafts: Vec::new(),
                                    swa_ring_slot: restored_swa_slot,
                                    sampling,
                                    grammar,
                                    ssd_prompt_tokens,
                                    ssd_mm_block_hashes,
                                    ssd_vision_token_positions,
                                    ssd_tokens_per_image,
                                    ssd_last_exported_len: ssd_restored_len,
                                    deferred_ssd_export: None,
                                    tx,
                                    submitted_at,
                                    first_token_at: None,
                                    last_token_at: None,
                                },
                            );
                        }
                        Err((err, preloaded_for_err, hashes_for_err)) => {
                            if let Some(slot) = restored_swa_slot {
                                kv.free_swa_ring_slot(slot);
                            }
                            if preloaded_gdn_slot >= 0 {
                                kv.allocator_mut().free_gdn_seq_slot(preloaded_gdn_slot);
                                if kv.capacity_plan().pool4_ple_slots > 0 {
                                    kv.allocator_mut().free_ple_slot(preloaded_gdn_slot);
                                }
                            }
                            if !hashes_for_err.is_empty() {
                                // Unpin Radix-indexed restored blocks cleanly with ZERO double-free!
                                kv.release_sequence_blocks(&hashes_for_err, &preloaded_for_err);
                            } else {
                                for bid in preloaded_for_err {
                                    kv.free_kv_block_deferred(bid, step_epoch);
                                }
                            }
                            tracing::warn!(island_id, error = %err, "rejected invalid request");
                            notify_router_finished(
                                &router_hooks,
                                island_id,
                                &req_id,
                                prompt_len as u64,
                            );
                        }
                    }
                }
                IslandCommand::Abort { request_id } => {
                    if !deferred_sends.is_empty() || deferred_metrics_dirty {
                        flush_deferred_post_step(
                            &scheduler,
                            &kv,
                            &metrics,
                            &router_hooks,
                            &kv_stats_cache,
                            &active_reqs,
                            &req_id_to_seq,
                            &mut deferred_metrics_dirty,
                            &mut deferred_sends,
                            &mut deferred_aborts,
                        );
                    }
                    let _ = scheduler.abort_request(&mut kv, &request_id);
                    if let Some(aborted_ticket) = pending_async_kv_loads
                        .iter()
                        .find(|(_, p)| p.request_id == request_id)
                        .map(|(&t, _)| t)
                    {
                        if let Some(aborted_load) = pending_async_kv_loads.remove(&aborted_ticket) {
                            aborted_load.aborted.store(true, Ordering::Release);
                            let _ = aborted_load.tx.try_send(TokenDelta {
                                seq_id: aborted_load.seq_id,
                                request_id: aborted_load.request_id.clone(),
                                token_ids: Vec::new(),
                                finished: true,
                                finish_reason: Some("abort".to_string()),
                                prompt_tokens: aborted_load.prompt_len,
                                completion_tokens: 0,
                                cached_tokens: 0,
                                token_logprobs: Vec::new(),
                            });
                            metrics
                                .request_success_abort_total
                                .fetch_add(1, Ordering::Relaxed);
                            notify_router_finished(
                                &router_hooks,
                                island_id,
                                &aborted_load.request_id,
                                aborted_load.prompt_len as u64,
                            );
                        }
                    }
                    if let Some(seq_id) = req_id_to_seq.remove(&request_id) {
                        clear_router_active_prefix_snapshot(&router_hooks, island_id, seq_id);
                        pending_proposals.remove(&seq_id);
                        if let Some(mut meta) = active_reqs.remove(&seq_id) {
                            free_swa_ring_slot_for_meta(&mut kv, &mut meta);
                            let _ = meta.tx.try_send(TokenDelta {
                                seq_id,
                                request_id: meta.request_id.clone(),
                                token_ids: Vec::new(),
                                finished: true,
                                finish_reason: Some("abort".to_string()),
                                prompt_tokens: meta.prompt_len,
                                completion_tokens: meta
                                    .total_tokens_est
                                    .saturating_sub(meta.prompt_len),
                                cached_tokens: 0,
                                token_logprobs: Vec::new(),
                            });
                            metrics
                                .request_success_abort_total
                                .fetch_add(1, Ordering::Relaxed);
                            notify_router_finished(
                                &router_hooks,
                                island_id,
                                &meta.request_id,
                                meta.prompt_len as u64,
                            );
                        }
                    }
                }
            }
        }

        for (seq_id, req_id, prompt_len) in deferred_aborts.drain(..) {
            if let Some(mut meta) = active_reqs.remove(&seq_id) {
                free_swa_ring_slot_for_meta(&mut kv, &mut meta);
                req_id_to_seq.remove(&req_id);
                pending_proposals.remove(&seq_id);
                scheduler.abort_request(&mut kv, &req_id);
                metrics
                    .request_success_abort_total
                    .fetch_add(1, Ordering::Relaxed);
                notify_router_finished(&router_hooks, island_id, &req_id, prompt_len);
            }
        }

        if !scheduler.has_pending_work() {
            deferred_metrics_dirty = true;
            flush_deferred_post_step(
                &scheduler,
                &kv,
                &metrics,
                &router_hooks,
                &kv_stats_cache,
                &active_reqs,
                &req_id_to_seq,
                &mut deferred_metrics_dirty,
                &mut deferred_sends,
                &mut deferred_aborts,
            );
            continue;
        }
        // If only background async NVMe KV loads are pending (no active decode/waiting batches),
        // park briefly on `async_kv_rx` so we wake immediately on I/O finish without busy-spinning.
        if scheduler.num_running() == 0
            && scheduler.num_waiting() == 0
            && scheduler.num_loading_kv() > 0
        {
            if let Ok(sig) = async_kv_rx.recv_timeout(Duration::from_millis(2)) {
                staged_async_signals.push_back(sig);
            }
            continue;
        }

        // Speculative Propose phase before scheduling decode steps (reusing scratch Vecs).
        let live_spec_on = spec_enabled;
        let host_spec_active = live_spec_on && drafter.is_some();
        let worker_spec_active = live_spec_on && has_worker_spec;
        let any_spec_active = host_spec_active || worker_spec_active;
        pending_proposals.clear();
        if host_spec_active {
            if let Some(ref mut d) = drafter {
                probe_seqs.clear();
                last_tokens.clear();
                for (&seq_id, meta) in &active_reqs {
                    if meta.prefill_done && meta.grammar.is_none() {
                        let bt = block_table_pool.pop().unwrap_or_default();
                        probe_seqs.push(SequenceStep {
                            seq_id,
                            token_ids: vec![meta.last_token],
                            context_len: meta.total_tokens_est,
                            is_prefill: false,
                            is_final_prefill_chunk: true,
                            prev_accepted_slot_idx: meta.committed_slot_idx,
                            block_table: bt,
                            sampling: meta.sampling.clone(),
                            ..Default::default()
                        });
                        last_tokens.push(meta.last_token);
                    }
                }
                if !probe_seqs.is_empty() {
                    let probe_plan = StepPlan {
                        step_id: 0,
                        total_tokens: probe_seqs.len() as u32,
                        sequences: std::mem::take(&mut probe_seqs),
                        is_pure_decode: true,
                        spec_k: 0,
                        vision: None,
                    };
                    match d.propose(&probe_plan, &last_tokens) {
                        Ok(proposals) => {
                            draft_pairs.clear();
                            for p in &proposals {
                                draft_pairs.push((p.seq_id, p.draft_tokens.clone()));
                            }
                            scheduler.set_draft_proposals(&draft_pairs);
                            for prop in proposals {
                                pending_proposals.insert(prop.seq_id, prop);
                            }
                        }
                        Err(err) => {
                            tracing::warn!(island_id, error = %err, "speculative propose failed; falling back to target-only step");
                        }
                    }
                    // Recycle `probe_plan`'s sequences & block_table allocations for the next step.
                    probe_seqs = probe_plan.sequences;
                    for mut seq in probe_seqs.drain(..) {
                        seq.block_table.clear();
                        block_table_pool.push(seq.block_table);
                    }
                }
            }
        } else if worker_spec_active {
            draft_pairs.clear();
            slot_pairs.clear();
            for (&seq_id, meta) in &active_reqs {
                if meta.prefill_done {
                    slot_pairs.push((seq_id, meta.committed_slot_idx));
                    if meta.grammar.is_none() && !meta.pending_drafts.is_empty() {
                        draft_pairs.push((seq_id, meta.pending_drafts.clone()));
                    }
                }
            }
            if !slot_pairs.is_empty() {
                scheduler.set_committed_slot_indices(&slot_pairs);
            }
            if !draft_pairs.is_empty() {
                scheduler.set_draft_proposals(&draft_pairs);
            }
        }

        // Sync live runtime `external_pool3_ready` toggle before scheduling next step.
        scheduler.set_external_pool3_ready(external_pool3_ready.load(Ordering::Acquire));

        // Schedule next continuous-batching step with monotonic clock (`pr/08` packed prefill coalesce).
        let now_ms = coord_start.elapsed().as_millis().min(u64::MAX as u128) as u64;
        let scheduled = scheduler.schedule_at_ms(&mut kv, now_ms);
        let mut sched_out = match scheduled {
            Ok(out) => {
                for &preempted_id in &out.preempted_seqs {
                    if let Some(meta) = active_reqs.get_mut(&preempted_id) {
                        meta.deferred_ssd_export = None;
                        free_swa_ring_slot_for_meta(&mut kv, meta);
                    }
                }
                if drain_rejected_oversized(
                    &mut scheduler,
                    &mut kv,
                    &mut active_reqs,
                    &mut req_id_to_seq,
                    &mut pending_proposals,
                    &router_hooks,
                ) {
                    deferred_metrics_dirty = true;
                }
                out
            }
            Err(Sm75Error::CapacityUnavailable(msg)) => {
                tracing::warn!(
                    island_id,
                    error = %msg,
                    "scheduler.schedule_at_ms skipped L2/L3 cache write due to CapacityUnavailable"
                );
                sync_ssd_kv_metrics(&kv, &metrics);
                thread::sleep(Duration::from_millis(1));
                continue;
            }
            Err(err) => {
                tracing::error!(island_id, error = %err, "scheduler.schedule_at_ms failed");
                if drain_rejected_oversized(
                    &mut scheduler,
                    &mut kv,
                    &mut active_reqs,
                    &mut req_id_to_seq,
                    &mut pending_proposals,
                    &router_hooks,
                ) {
                    deferred_metrics_dirty = true;
                }
                flush_deferred_post_step(
                    &scheduler,
                    &kv,
                    &metrics,
                    &router_hooks,
                    &kv_stats_cache,
                    &active_reqs,
                    &req_id_to_seq,
                    &mut deferred_metrics_dirty,
                    &mut deferred_sends,
                    &mut deferred_aborts,
                );
                thread::sleep(Duration::from_millis(1));
                continue;
            }
        };
        let step_phase = scheduler.last_step_phase();
        drain_and_sync_l2_events(&mut kv, &metrics, island_id);

        if sched_out.plan.sequences.is_empty() {
            deferred_metrics_dirty = true;
            flush_deferred_post_step(
                &scheduler,
                &kv,
                &metrics,
                &router_hooks,
                &kv_stats_cache,
                &active_reqs,
                &req_id_to_seq,
                &mut deferred_metrics_dirty,
                &mut deferred_sends,
                &mut deferred_aborts,
            );
            thread::sleep(Duration::from_millis(1));
            continue;
        }

        // Force `spec_k = 0` when any active sequence in this plan carries a grammar controller
        // so unmasked draft tokens `t1..tK` cannot advance/abort grammar state (keeping uniform batch shape).
        let any_grammar_in_plan = sched_out.plan.sequences.iter().any(|seq| {
            active_reqs
                .get(&seq.seq_id)
                .is_some_and(|meta| meta.grammar.is_some())
        });
        let force_no_spec = !any_spec_active || any_grammar_in_plan;
        // Reconcile StepPlan draft tokens with configured immutable `spec_enabled` state,
        // grammar safety, DSpark early stopping, and worker-colocated GPU draft availability.
        let host_spec_step_active = host_spec_active
            && !any_grammar_in_plan
            && sched_out.plan.is_pure_decode
            && sched_out.plan.spec_k > 0;
        let worker_spec_step_active = worker_spec_active
            && !any_grammar_in_plan
            && sched_out.plan.is_pure_decode
            && sched_out.plan.spec_k > 0;
        if force_no_spec && sched_out.plan.spec_k > 0 {
            sched_out.plan.spec_k = 0;
            for seq in &mut sched_out.plan.sequences {
                pending_proposals.remove(&seq.seq_id);
                let drop_k = seq.draft_token_ids.len() as u32;
                seq.draft_token_ids.clear();
                seq.draft_tokens.clear();
                if !seq.is_prefill {
                    seq.token_ids.truncate(1);
                    seq.slot_mapping.truncate(1);
                    seq.context_len = seq.context_len.saturating_sub(drop_k);
                }
            }
            sched_out.plan.total_tokens = sched_out
                .plan
                .sequences
                .iter()
                .map(|s| s.token_ids.len() as u32)
                .sum();
        } else if host_spec_step_active {
            for seq in &mut sched_out.plan.sequences {
                if let Some(prop) = pending_proposals.get(&seq.seq_id) {
                    let actual_k = prop.draft_tokens.len();
                    if actual_k < seq.draft_token_ids.len() {
                        let diff = (seq.draft_token_ids.len() - actual_k) as u32;
                        seq.draft_token_ids.truncate(actual_k);
                        seq.draft_tokens.truncate(actual_k);
                        seq.token_ids.truncate(1 + actual_k);
                        seq.slot_mapping.truncate(1 + actual_k);
                        seq.context_len = seq.context_len.saturating_sub(diff);
                    }
                }
            }
            sched_out.plan.total_tokens = sched_out
                .plan
                .sequences
                .iter()
                .map(|s| s.token_ids.len() as u32)
                .sum();
        } else if worker_spec_step_active {
            let mut max_k = 0u32;
            for seq in &mut sched_out.plan.sequences {
                let (actual_k, committed_slot) = active_reqs
                    .get(&seq.seq_id)
                    .map(|m| (m.pending_drafts.len(), m.committed_slot_idx))
                    .unwrap_or((0, 0));
                let actual_k = actual_k.min(seq.draft_token_ids.len());
                seq.prev_accepted_slot_idx = committed_slot;
                if actual_k < seq.draft_token_ids.len() {
                    let diff = (seq.draft_token_ids.len() - actual_k) as u32;
                    seq.draft_token_ids.truncate(actual_k);
                    seq.draft_tokens.truncate(actual_k);
                    seq.token_ids.truncate(1 + actual_k);
                    seq.slot_mapping.truncate(1 + actual_k);
                    seq.context_len = seq.context_len.saturating_sub(diff);
                }
                max_k = max_k.max(seq.draft_tokens.len() as u32);
            }
            sched_out.plan.spec_k = max_k;
            sched_out.plan.total_tokens = sched_out
                .plan
                .sequences
                .iter()
                .map(|s| s.token_ids.len() as u32)
                .sum();
        }

        // Dispatch pre-forward ExecutionPlan (`kv_transfers` & pre-planned Pool 3 `Restore`/`Evict`)
        // BEFORE dispatching `workers.dispatch_step_with_grammar()`.
        let mut step_exec_plan = sched_out.execution_plan;
        let mut step_plan = sched_out.plan;

        // Assemble optional per-slot `GrammarMaskHook` (zero-overhead `None` when unconstrained).
        let (grammar_hook, grammar_errors) = build_step_grammar_hook(&step_plan, &mut active_reqs);
        if !grammar_errors.is_empty() {
            flush_deferred_post_step(
                &scheduler,
                &kv,
                &metrics,
                &router_hooks,
                &kv_stats_cache,
                &active_reqs,
                &req_id_to_seq,
                &mut deferred_metrics_dirty,
                &mut deferred_sends,
                &mut deferred_aborts,
            );
            let mut aborted_grammar_seqs: HashSet<SeqId> = HashSet::new();
            for (seq_id, err_msg) in grammar_errors {
                aborted_grammar_seqs.insert(seq_id);
                if let Some(mut meta) = active_reqs.remove(&seq_id) {
                    free_swa_ring_slot_for_meta(&mut kv, &mut meta);
                    req_id_to_seq.remove(&meta.request_id);
                    pending_proposals.remove(&seq_id);
                    let _ = scheduler.abort_request(&mut kv, &meta.request_id);
                    let _ = meta.tx.try_send(TokenDelta {
                        seq_id,
                        request_id: meta.request_id.clone(),
                        token_ids: Vec::new(),
                        finished: true,
                        finish_reason: Some(format!("error: grammar mask failed: {err_msg}")),
                        prompt_tokens: meta.prompt_len,
                        completion_tokens: meta
                            .total_tokens_est
                            .saturating_sub(meta.prompt_len),
                        cached_tokens: 0,
                        token_logprobs: Vec::new(),
                    });
                    clear_router_active_prefix_snapshot(&router_hooks, island_id, seq_id);
                    notify_router_finished(
                        &router_hooks,
                        island_id,
                        &meta.request_id,
                        meta.prompt_len as u64,
                    );
                }
            }
            if !step_exec_plan.kv_transfers.is_empty() {
                let _ = execute_worker_kv_dma(
                    &workers,
                    &mut kv,
                    &metrics,
                    &step_exec_plan.kv_transfers,
                    replica_offload_stores.as_deref(),
                    island_id,
                );
            }
            if !step_exec_plan.pool3_checkpoints.is_empty() {
                if let Err(err) = execute_pool3_evict_and_commit_spills(
                    &workers,
                    &mut kv,
                    &step_exec_plan.pool3_checkpoints,
                ) {
                    tracing::warn!(
                        island_id,
                        error = %err,
                        "grammar error cleanup Pool 3 Evict failed"
                    );
                }
                let restore_ops: Vec<Pool3OpKind> =
                    collect_pre_forward_pool3_restore_ops(&step_exec_plan.pool3_checkpoints)
                        .into_iter()
                        .filter(|op| match op {
                            Pool3OpKind::Restore { seq_id, .. } => {
                                *seq_id == 0 || !aborted_grammar_seqs.contains(seq_id)
                            }
                            _ => true,
                        })
                        .collect();
                if !restore_ops.is_empty() {
                    let _ = workers.execute_pool3_ops(&restore_ops);
                }
            }
            if !step_exec_plan.swa_checkpoints.is_empty() {
                if let Err(err) = execute_swa_evict_and_commit_spills(
                    &workers,
                    &mut kv,
                    &step_exec_plan.swa_checkpoints,
                ) {
                    tracing::warn!(
                        island_id,
                        error = %err,
                        "grammar error cleanup Muse SWA Evict failed"
                    );
                }
            }
            drain_and_sync_l2_events(&mut kv, &metrics, island_id);
            deferred_metrics_dirty = true;
            continue;
        }

        // Allocate Pool 1A SWA ring slots, write `SequenceStep::swa_ring_slot`, and advance
        // cursors BEFORE executing PreForward worker ops so `SwaCheckpointOp::Restore` has the
        // exact live destination `swa_ring_slot` to D2D-copy into!
        if let Err(err) = alloc_and_advance_swa_ring_for_plan(&mut kv, &mut step_plan, &mut active_reqs) {
            tracing::error!(island_id, error = %err, "Pool 1A SWA ring alloc/advance failed");
            flush_deferred_post_step(
                &scheduler,
                &kv,
                &metrics,
                &router_hooks,
                &kv_stats_cache,
                &active_reqs,
                &req_id_to_seq,
                &mut deferred_metrics_dirty,
                &mut deferred_sends,
                &mut deferred_aborts,
            );
            for seq in &step_plan.sequences {
                if let Some(mut meta) = active_reqs.remove(&seq.seq_id) {
                    free_swa_ring_slot_for_meta(&mut kv, &mut meta);
                    req_id_to_seq.remove(&meta.request_id);
                    pending_proposals.remove(&seq.seq_id);
                    let _ = scheduler.abort_request(&mut kv, &meta.request_id);
                    let _ = meta.tx.try_send(TokenDelta {
                        seq_id: seq.seq_id,
                        request_id: meta.request_id.clone(),
                        token_ids: Vec::new(),
                        finished: true,
                        finish_reason: Some(format!("error: {err}")),
                        prompt_tokens: meta.prompt_len,
                        completion_tokens: meta
                            .total_tokens_est
                            .saturating_sub(meta.prompt_len),
                        cached_tokens: 0,
                        token_logprobs: Vec::new(),
                    });
                    clear_router_active_prefix_snapshot(&router_hooks, island_id, seq.seq_id);
                    notify_router_finished(
                        &router_hooks,
                        island_id,
                        &meta.request_id,
                        meta.prompt_len as u64,
                    );
                }
            }
            continue;
        }
        // Patch live destination `swa_ring_slot` into PreForward `SwaCheckpointOp::Restore` ops.
        for op in &mut step_exec_plan.swa_checkpoints {
            if let SwaCheckpointOp::Restore {
                seq_id,
                swa_ring_slot,
                ..
            } = op
            {
                if *seq_id != 0 && *swa_ring_slot < 0 {
                    if let Some(slot) = active_reqs.get(seq_id).and_then(|m| m.swa_ring_slot) {
                        *swa_ring_slot = slot;
                    }
                }
            }
        }

        if !step_exec_plan.is_empty() {
            tracing::debug!(
                island_id,
                kv_transfers = step_exec_plan.kv_transfers.len(),
                pool3_ops = step_exec_plan.pool3_checkpoints.len(),
                swa_ops = step_exec_plan.swa_checkpoints.len(),
                restored_gpu_blocks = step_exec_plan.cpu_restored_gpu_blocks.len(),
                evicted_gpu_blocks = step_exec_plan.cpu_evicted_gpu_blocks.len(),
                "prepared pre-forward ExecutionPlan (KV offload DMA, Pool 3 & Pool 1A SWA checkpoints)"
            );
            dispatch_execution_plan(
                &execution_plan_hook,
                &pending_execution_plans,
                ExecutionPlanStage::PreForward,
                &step_exec_plan,
                island_id,
            );
            *last_execution_plan.write() = step_exec_plan.clone();
            match execute_pre_forward_worker_ops(
                &workers,
                &mut kv,
                &metrics,
                &step_exec_plan,
                replica_offload_stores.as_deref(),
                &router_hooks,
                island_id,
            ) {
                Ok(()) => {}
                Err(Sm75Error::CapacityUnavailable(msg))
                    if !execution_plan_has_mandatory_restore(&step_exec_plan) =>
                {
                    tracing::warn!(
                        island_id,
                        error = %msg,
                        "skipping optional PreForward L2/L3 cache write due to CapacityUnavailable"
                    );
                }
                Err(err) => {
                    tracing::error!(
                        island_id,
                        error = %err,
                        "PreForward WorkerPool KV DMA / Pool 3 / SWA Restore-Evict failed (fail-closed)"
                    );
                    flush_deferred_post_step(
                        &scheduler,
                        &kv,
                        &metrics,
                        &router_hooks,
                        &kv_stats_cache,
                        &active_reqs,
                        &req_id_to_seq,
                        &mut deferred_metrics_dirty,
                        &mut deferred_sends,
                        &mut deferred_aborts,
                    );
                    for seq in &step_plan.sequences {
                        if let Some(mut meta) = active_reqs.remove(&seq.seq_id) {
                            free_swa_ring_slot_for_meta(&mut kv, &mut meta);
                            req_id_to_seq.remove(&meta.request_id);
                            pending_proposals.remove(&seq.seq_id);
                            let _ = scheduler.abort_request(&mut kv, &meta.request_id);
                            let _ = meta.tx.try_send(TokenDelta {
                                seq_id: seq.seq_id,
                                request_id: meta.request_id.clone(),
                                token_ids: Vec::new(),
                                finished: true,
                                finish_reason: Some(format!("error: {err}")),
                                prompt_tokens: meta.prompt_len,
                                completion_tokens: meta
                                    .total_tokens_est
                                    .saturating_sub(meta.prompt_len),
                                cached_tokens: 0,
                                token_logprobs: Vec::new(),
                            });
                            notify_router_finished(
                                &router_hooks,
                                island_id,
                                &meta.request_id,
                                meta.prompt_len as u64,
                            );
                        }
                    }
                    continue;
                }
            }
        }

        let plan = Arc::new(step_plan);

        // Phase-B CPU/GPU overlap: launch Step N asynchronously, then overlap Step N-1's
        // deferred SSE emissions, metrics/KV-stats sync, and non-blocking inbox ingestion
        // with GPU execution before waiting for Step N's output!
        let step_start = Instant::now();
        let inflight = match workers.dispatch_step_with_grammar(Arc::clone(&plan), grammar_hook) {
            Ok(h) => h,
            Err(err) => {
                tracing::error!(island_id, error = %err, "WorkerPool::dispatch_step failed");
                flush_deferred_post_step(
                    &scheduler,
                    &kv,
                    &metrics,
                    &router_hooks,
                    &kv_stats_cache,
                    &active_reqs,
                    &req_id_to_seq,
                    &mut deferred_metrics_dirty,
                    &mut deferred_sends,
                    &mut deferred_aborts,
                );
                for seq in &plan.sequences {
                    if let Some(mut meta) = active_reqs.remove(&seq.seq_id) {
                        free_swa_ring_slot_for_meta(&mut kv, &mut meta);
                        req_id_to_seq.remove(&meta.request_id);
                        pending_proposals.remove(&seq.seq_id);
                        let _ = scheduler.abort_request(&mut kv, &meta.request_id);
                        let _ = meta.tx.try_send(TokenDelta {
                            seq_id: seq.seq_id,
                            request_id: meta.request_id.clone(),
                            token_ids: Vec::new(),
                            finished: true,
                            finish_reason: Some(format!("error: {err}")),
                            prompt_tokens: meta.prompt_len,
                            completion_tokens: meta
                                .total_tokens_est
                                .saturating_sub(meta.prompt_len),
                            cached_tokens: 0,
                            token_logprobs: Vec::new(),
                        });
                        notify_router_finished(
                            &router_hooks,
                            island_id,
                            &meta.request_id,
                            meta.prompt_len as u64,
                        );
                    }
                }
                continue;
            }
        };

        // Overlap window: GPU executes Step N while CPU flushes Step N-1 & drains inbox.
        flush_deferred_post_step(
            &scheduler,
            &kv,
            &metrics,
            &router_hooks,
            &kv_stats_cache,
            &active_reqs,
            &req_id_to_seq,
            &mut deferred_metrics_dirty,
            &mut deferred_sends,
            &mut deferred_aborts,
        );
        if let Some(mut guard) = inbox.mu.try_lock() {
            if guard.shutdown {
                staged_shutdown = true;
            }
            while let Some(cmd) = guard.commands.pop_front() {
                staged_commands.push_back(cmd);
            }
        }

        let forward_out = match workers.wait_step(inflight) {
            Ok(out) => {
                let ws = workers.world_size().max(1) as u64;
                cuda_graph_captures.store(workers.total_graph_captures() / ws, Ordering::Relaxed);
                cuda_graph_replays.store(workers.total_graph_replays() / ws, Ordering::Relaxed);
                out
            }
            Err(err) => {
                tracing::error!(island_id, error = %err, "WorkerPool::wait_step failed");
                for seq in &plan.sequences {
                    if let Some(mut meta) = active_reqs.remove(&seq.seq_id) {
                        free_swa_ring_slot_for_meta(&mut kv, &mut meta);
                        req_id_to_seq.remove(&meta.request_id);
                        pending_proposals.remove(&seq.seq_id);
                        let _ = scheduler.abort_request(&mut kv, &meta.request_id);
                        let _ = meta.tx.try_send(TokenDelta {
                            seq_id: seq.seq_id,
                            request_id: meta.request_id.clone(),
                            token_ids: Vec::new(),
                            finished: true,
                            finish_reason: Some(format!("error: {err}")),
                            prompt_tokens: meta.prompt_len,
                            completion_tokens: meta
                                .total_tokens_est
                                .saturating_sub(meta.prompt_len),
                            cached_tokens: 0,
                            token_logprobs: Vec::new(),
                        });
                        notify_router_finished(
                            &router_hooks,
                            island_id,
                            &meta.request_id,
                            meta.prompt_len as u64,
                        );
                    }
                }
                continue;
            }
        };
        let step_elapsed = step_start.elapsed();
        let step_us = step_elapsed.as_micros() as u64;

        // Feed observed PurePrefill step latency into scheduler stall-budget EMA calibrator.
        if step_phase == StepPhase::PurePrefill {
            scheduler.record_prefill_step_timing(
                plan.total_tokens as usize,
                step_elapsed.as_secs_f64(),
            );
        }
        let is_pure_decode_step = plan.is_pure_decode;
        if is_pure_decode_step {
            metrics.decode_sum_us.fetch_add(step_us, Ordering::Relaxed);
            metrics.decode_count.fetch_add(1, Ordering::Relaxed);
        } else {
            metrics.prefill_sum_us.fetch_add(step_us, Ordering::Relaxed);
            metrics.prefill_count.fetch_add(1, Ordering::Relaxed);
            for snap in sm75_core::metrics::drain_published_prefill_stage_snapshots() {
                metrics.record_prefill_stage_snapshot(snap);
            }
        }

        // Apply any receiver-drop aborts detected during Step N-1 deferred send overlap.
        for (seq_id, req_id, prompt_len) in deferred_aborts.drain(..) {
            if let Some(mut meta) = active_reqs.remove(&seq_id) {
                free_swa_ring_slot_for_meta(&mut kv, &mut meta);
                req_id_to_seq.remove(&req_id);
                pending_proposals.remove(&seq_id);
                scheduler.abort_request(&mut kv, &req_id);
                metrics
                    .request_success_abort_total
                    .fetch_add(1, Ordering::Relaxed);
                notify_router_finished(&router_hooks, island_id, &req_id, prompt_len);
            }
        }

        // Reclaim completed `StepPlan` `block_table` allocations when no worker retains an `Arc`.
        if let Some(old_plan) = prev_plan.take() {
            if let Ok(unwrapped) = Arc::try_unwrap(old_plan) {
                for mut seq in unwrapped.sequences {
                    seq.block_table.clear();
                    if block_table_pool.len() < max_num_seqs.saturating_mul(2) {
                        block_table_pool.push(seq.block_table);
                    }
                }
            }
        }

        // Build per-sequence outcomes; speculative stats are deferred until AFTER
        // `commit_step_outputs_with_plan` trims EOS / stop / `max_tokens` (`#2005`).
        outcomes.clear();
        pending_spec_stats.clear();
        if host_spec_step_active {
            if let Some(ref mut d) = drafter {
                let step_proposals: Vec<DraftProposal> = plan
                    .sequences
                    .iter()
                    .map(|seq| {
                        pending_proposals.remove(&seq.seq_id).unwrap_or_else(|| {
                            let k = seq.draft_token_ids.len();
                            DraftProposal {
                                seq_id: seq.seq_id,
                                draft_tokens: seq.draft_token_ids.clone(),
                                draft_probs: vec![0.8; k],
                                confidence_scores: vec![0.8; k],
                            }
                        })
                    })
                    .collect();

                match d.verify_and_accept(&step_proposals, &forward_out) {
                    Ok(verify_results) => {
                        rb_seqs.clear();
                        rb_steps.clear();
                        for (seq, vr) in plan.sequences.iter().zip(verify_results) {
                            let draft_cnt =
                                seq.draft_tokens.len().max(seq.draft_token_ids.len()) as u64;
                            let acc_cnt = (vr.accepted_tokens.len() as u64).min(draft_cnt);
                            if vr.rejected_count > 0 {
                                rb_seqs.push(seq.seq_id);
                                rb_steps.push(vr.rejected_count);
                            }
                            let mut new_tokens = vr.accepted_tokens;
                            if let Some(bonus) = vr.bonus_token {
                                new_tokens.push(bonus);
                            }
                            if draft_cnt > 0 {
                                pending_spec_stats.insert(
                                    seq.seq_id,
                                    PendingSpecStat {
                                        proposed: draft_cnt,
                                        raw_accepted: acc_cnt,
                                        raw_emitted: new_tokens.len() as u64,
                                    },
                                );
                            }
                            outcomes.push(SeqStepOutcome {
                                seq_id: seq.seq_id,
                                new_token_ids: new_tokens,
                                new_token_logprobs: Vec::new(),
                                finish_reason_override: None,
                                committed_slot_idx: 0,
                                next_draft_tokens: Vec::new(),
                            });
                        }
                        if !rb_seqs.is_empty() {
                            if let Err(err) = d.rollback_recurrent_state(&rb_seqs, &rb_steps) {
                                tracing::warn!(
                                    island_id,
                                    error = %err,
                                    "speculative recurrent state rollback returned error"
                                );
                            }
                        }
                    }
                    Err(err) => {
                        tracing::warn!(island_id, error = %err, "spec verify failed; committing target token");
                        for (idx, seq) in plan.sequences.iter().enumerate() {
                            let draft_cnt =
                                seq.draft_tokens.len().max(seq.draft_token_ids.len()) as u64;
                            if draft_cnt > 0 {
                                if let Some(meta) = active_reqs.get(&seq.seq_id) {
                                    rollback_swa_ring_for_rejected_drafts(
                                        &mut kv,
                                        &metrics,
                                        island_id,
                                        meta,
                                        draft_cnt,
                                        0,
                                    );
                                }
                            }
                            let tok = forward_out.next_token_ids.get(idx).copied();
                            outcomes.push(SeqStepOutcome {
                                seq_id: seq.seq_id,
                                new_token_ids: tok.into_iter().collect(),
                                new_token_logprobs: Vec::new(),
                                finish_reason_override: None,
                                committed_slot_idx: 0,
                                next_draft_tokens: Vec::new(),
                            });
                        }
                    }
                }
            }
        } else {
            for (idx, seq) in plan.sequences.iter().enumerate() {
                let emitted_opt = forward_out
                    .emitted_tokens
                    .get(idx)
                    .filter(|toks| !toks.is_empty());

                let (new_token_ids, step_can_propose) = if seq.is_prefill {
                    if let Some(meta) = active_reqs.get_mut(&seq.seq_id) {
                        meta.num_computed_tokens = seq.context_len.min(meta.prompt_len);
                        if seq.is_final_prefill_chunk || seq.context_len >= meta.prompt_len {
                            meta.prefill_done = true;
                            meta.num_computed_tokens = meta.prompt_len;
                            if !meta.prompt_counted {
                                metrics
                                    .prompt_tokens_total
                                    .fetch_add(meta.prompt_len as u64, Ordering::Relaxed);
                                meta.prompt_counted = true;
                            }
                            let toks = if let Some(emitted) = emitted_opt {
                                emitted.clone()
                            } else {
                                forward_out
                                    .next_token_ids
                                    .get(idx)
                                    .copied()
                                    .into_iter()
                                    .collect()
                            };
                            (toks, true)
                        } else {
                            meta.prefill_done = false;
                            (Vec::new(), false)
                        }
                    } else {
                        (Vec::new(), false)
                    }
                } else {
                    let toks = if let Some(emitted) = emitted_opt {
                        emitted.clone()
                    } else {
                        forward_out
                            .next_token_ids
                            .get(idx)
                            .copied()
                            .into_iter()
                            .collect()
                    };
                    let draft_cnt = seq.draft_tokens.len().max(seq.draft_token_ids.len()) as u64;
                    if draft_cnt > 0 {
                        let acc_cnt = forward_out
                            .accepted_drafts
                            .get(idx)
                            .copied()
                            .map(|v| v as u64)
                            .unwrap_or_else(|| toks.len().saturating_sub(1) as u64)
                            .min(draft_cnt);
                        pending_spec_stats.insert(
                            seq.seq_id,
                            PendingSpecStat {
                                proposed: draft_cnt,
                                raw_accepted: acc_cnt,
                                raw_emitted: toks.len() as u64,
                            },
                        );
                    }
                    (toks, true)
                };

                let committed_slot = if step_can_propose {
                    forward_out.committed_slot_idx.get(idx).copied().unwrap_or(0)
                } else {
                    0
                };
                let next_drafts = if step_can_propose && live_spec_on {
                    forward_out
                        .next_drafts
                        .get(idx)
                        .cloned()
                        .unwrap_or_default()
                } else {
                    Vec::new()
                };

                if let Some(meta) = active_reqs.get_mut(&seq.seq_id) {
                    meta.committed_slot_idx = committed_slot;
                    meta.pending_drafts = next_drafts.clone();
                }

                let new_token_logprobs = if step_can_propose && !new_token_ids.is_empty() {
                    forward_out
                        .emitted_logprobs
                        .get(idx)
                        .cloned()
                        .unwrap_or_default()
                } else {
                    Vec::new()
                };

                outcomes.push(SeqStepOutcome {
                    seq_id: seq.seq_id,
                    new_token_ids,
                    new_token_logprobs,
                    finish_reason_override: None,
                    committed_slot_idx: committed_slot,
                    next_draft_tokens: next_drafts,
                });
            }
        }

        // Roll back Pool 1A SWA ring write cursors for any rejected speculative drafts (e.g. DFlash-2)
        // before commit removes finished sequences.
        if kv.capacity_plan().pool1a_swa_seq_slots > 0 {
            for (&seq_id, ps) in &pending_spec_stats {
                if let Some(meta) = active_reqs.get(&seq_id) {
                    rollback_swa_ring_for_rejected_drafts(
                        &mut kv,
                        &metrics,
                        island_id,
                        meta,
                        ps.proposed,
                        ps.raw_accepted,
                    );
                }
            }
        }

        // Advance active grammar controllers on accepted tokens BEFORE commit so grammar-triggered
        // stops truncate outputs consistently for both streaming and post-trim `#2005` spec metrics.
        for outcome in &mut outcomes {
            let Some(grammar) = active_reqs
                .get_mut(&outcome.seq_id)
                .and_then(|m| m.grammar.as_mut())
            else {
                continue;
            };
            let mut kept = 0usize;
            let mut stop_override: Option<String> = None;
            for &tok in &outcome.new_token_ids {
                kept += 1;
                match grammar.accept_token(tok) {
                    Ok(true) => {
                        stop_override = Some("stop".to_string());
                        break;
                    }
                    Ok(false) => {}
                    Err(err) => {
                        tracing::warn!(
                            island_id,
                            seq_id = outcome.seq_id,
                            token_id = tok,
                            error = %err,
                            "TokenGrammarController::accept_token failed; terminating sequence"
                        );
                        stop_override = Some(format!("error: {err}"));
                        break;
                    }
                }
            }
            if stop_override.is_some() {
                outcome.new_token_ids.truncate(kept);
                if outcome.new_token_logprobs.len() > kept {
                    outcome.new_token_logprobs.truncate(kept);
                }
                outcome.finish_reason_override = stop_override;
            }
        }

        // Advance monotonic completed-step epoch and reclaim deferred GPU KV blocks
        // (zero `cudaEventQuery` overhead).
        step_epoch = step_epoch.wrapping_add(1);
        let _ = kv.reclaim_retired_blocks(step_epoch);

        // Capture lightweight L3 V5 SSD export descriptors BEFORE commit (O(1) host metadata
        // only — zero GPU D2H, zero SHA-256, zero locks before first-token emission!).
        // Actual `workers.export_ssd_v5_checkpoint_with_slot_kind(...)` runs strictly POST-TTFT
        // (after `commit_step_outputs_with_plan` and flushing `TokenDelta`s to HTTP SSE) and
        // strictly BEFORE `execute_post_commit_worker_ops` evicts any released `pool3_ckpt_slot`.
        pending_ssd_exports.clear();
        if kv.ssd_store().is_some() && !plan.is_pure_decode {
            let logical_ps = kv.logical_page_size().max(1);
            for seq in &plan.sequences {
                if !seq.is_prefill {
                    continue;
                }
                let Some(meta) = active_reqs.get_mut(&seq.seq_id) else {
                    continue;
                };
                if let Some(cand) = select_ssd_v5_export_candidate(
                    seq,
                    meta.prompt_len,
                    meta.ssd_last_exported_len,
                    logical_ps,
                    ssd_min_ctx,
                    ssd_interval_tokens,
                ) {
                    let take_len = cand.export_len as usize;
                    let prefix_opt = if seq.is_final_prefill_chunk {
                        meta.ssd_prompt_tokens.take().and_then(|mut ptoks| {
                            if take_len <= ptoks.len() {
                                ptoks.truncate(take_len);
                                Some(ptoks)
                            } else {
                                None
                            }
                        })
                    } else {
                        meta.ssd_prompt_tokens
                            .as_deref()
                            .and_then(|ptoks| ptoks.get(..take_len).map(|s| s.to_vec()))
                    };
                    if let Some(prefix_tokens) = prefix_opt {
                        let pending = PendingSsdV5Export {
                            seq_id: cand.seq_id,
                            export_len: cand.export_len,
                            prompt_len: meta.prompt_len,
                            is_on_grid: cand.is_on_grid,
                            block_ids: seq.block_table[..cand.take_blocks].to_vec(),
                            state_slot: cand.state_slot,
                            swa_ring_slot: cand.swa_ring_slot,
                            is_pool3_ckpt_slot: cand.is_pool3_ckpt_slot,
                            prefix_tokens,
                            mm_block_hashes: meta.ssd_mm_block_hashes.clone(),
                            vision_token_positions: meta.ssd_vision_token_positions.clone(),
                            tokens_per_image: meta.ssd_tokens_per_image.clone(),
                        };
                        if pending.is_pool3_ckpt_slot {
                            // Case 1 uses a dedicated `pool3_ckpt_slot` (guarded fail-closed by
                            // `pool3_bank.has_committed(cs, off)`). Defer until `delta.finished`
                            // so Decode ITL suffers zero D2H stall while prompt KV blocks stay pinned.
                            meta.deferred_ssd_export = Some(pending);
                        } else {
                            // Case 2 reads live `gdn_state_slot` / `swa_ring_slot`, which mutates
                            // on the next step; keep exporting immediately post-TTFT on this step.
                            pending_ssd_exports.push(pending);
                        }
                    }
                } else if seq.is_final_prefill_chunk {
                    meta.ssd_prompt_tokens = None;
                }
            }
        }

        // Save `plan` so its `block_table` allocations can be recycled on the next iteration.
        prev_plan = Some(plan);

        // Commit outputs into scheduler + Radix KV cache + Pool 3 / Pool 1A SWA checkpoints FIRST.
        let (deltas, mut commit_exec_plan) =
            scheduler.commit_step_outputs_with_plan(&mut kv, &outcomes);
        // Patch live source `swa_ring_slot` into PostCommit `SwaCheckpointOp::Save` ops BEFORE
        // finished sequences are removed from `active_reqs` (their GPU SWA ring data remains
        // untouched until Step N+1, after `execute_post_commit_worker_ops` completes).
        for op in &mut commit_exec_plan.swa_checkpoints {
            if let SwaCheckpointOp::Save {
                seq_id,
                swa_ring_slot,
                ..
            } = op
            {
                if *swa_ring_slot < 0 {
                    if let Some(slot) = active_reqs.get(seq_id).and_then(|m| m.swa_ring_slot) {
                        *swa_ring_slot = slot;
                    }
                }
            }
        }
        drain_and_sync_l2_events(&mut kv, &metrics, island_id);
        let now = Instant::now();
        let mut step_emitted_gen_tokens: u64 = 0;
        for delta in deltas {
            let gen_n = delta.token_ids.len() as u64;
            if gen_n > 0 {
                metrics
                    .generation_tokens_total
                    .fetch_add(gen_n, Ordering::Relaxed);
                step_emitted_gen_tokens = step_emitted_gen_tokens.saturating_add(gen_n);
            }

            // `#2005` post-trim exact speculative decoding accounting (strictly AFTER EOS / stop / max_tokens trim).
            if let Some(ps) = pending_spec_stats.remove(&delta.seq_id) {
                let acc = compute_post_trim_spec_accounting(
                    ps.proposed,
                    ps.raw_accepted,
                    ps.raw_emitted,
                    gen_n,
                );
                metrics.record_spec_step(acc.proposed, acc.accepted);
                metrics.record_spec_accounting(
                    acc.proposed,
                    acc.accepted,
                    acc.delivered,
                    acc.verified,
                );
            }

            if delta.finished {
                if let Some(mut meta) = active_reqs.remove(&delta.seq_id) {
                    if let Some(deferred_exp) = take_deferred_ssd_export_for_finish(
                        &mut meta,
                        delta.finish_reason.as_deref(),
                    ) {
                        pending_ssd_exports.push(deferred_exp);
                    }
                    free_swa_ring_slot_for_meta(&mut kv, &mut meta);
                    req_id_to_seq.remove(&delta.request_id);
                    if meta.first_token_at.is_none() {
                        let ttft_us = now.duration_since(meta.submitted_at).as_micros() as u64;
                        metrics.ttft_sum_us.fetch_add(ttft_us, Ordering::Relaxed);
                        metrics.ttft_count.fetch_add(1, Ordering::Relaxed);
                    } else if let Some(prev) = meta.last_token_at {
                        let tpot_us = now.duration_since(prev).as_micros() as u64;
                        metrics.tpot_sum_us.fetch_add(tpot_us, Ordering::Relaxed);
                        metrics
                            .tpot_count
                            .fetch_add(gen_n.max(1), Ordering::Relaxed);
                    }
                    let e2e_us = now.duration_since(meta.submitted_at).as_micros() as u64;
                    metrics.e2e_sum_us.fetch_add(e2e_us, Ordering::Relaxed);
                    metrics.e2e_count.fetch_add(1, Ordering::Relaxed);
                    match delta.finish_reason.as_deref() {
                        Some("length") => {
                            metrics
                                .request_success_length_total
                                .fetch_add(1, Ordering::Relaxed);
                        }
                        Some("abort") => {
                            metrics
                                .request_success_abort_total
                                .fetch_add(1, Ordering::Relaxed);
                        }
                        _ => {
                            metrics
                                .request_success_stop_total
                                .fetch_add(1, Ordering::Relaxed);
                        }
                    }
                    clear_router_active_prefix_snapshot(&router_hooks, island_id, delta.seq_id);
                    notify_router_finished(
                        &router_hooks,
                        island_id,
                        &meta.request_id,
                        meta.prompt_len as u64,
                    );
                    deferred_sends.push((
                        delta.seq_id,
                        meta.request_id,
                        meta.prompt_len as u64,
                        meta.tx,
                        delta,
                    ));
                }
            } else if let Some(meta) = active_reqs.get_mut(&delta.seq_id) {
                if let Some(&last_tok) = delta.token_ids.last() {
                    meta.last_token = last_tok;
                }
                meta.total_tokens_est = meta.prompt_len + delta.completion_tokens;

                if meta.first_token_at.is_none() {
                    let ttft_us = now.duration_since(meta.submitted_at).as_micros() as u64;
                    metrics.ttft_sum_us.fetch_add(ttft_us, Ordering::Relaxed);
                    metrics.ttft_count.fetch_add(1, Ordering::Relaxed);
                    meta.first_token_at = Some(now);
                } else if let Some(prev) = meta.last_token_at {
                    let tpot_us = now.duration_since(prev).as_micros() as u64;
                    metrics.tpot_sum_us.fetch_add(tpot_us, Ordering::Relaxed);
                    metrics
                        .tpot_count
                        .fetch_add(gen_n.max(1), Ordering::Relaxed);
                }
                meta.last_token_at = Some(now);

                let tx_clone = meta.tx.clone();
                let req_id_clone = meta.request_id.clone();
                let prompt_len = meta.prompt_len as u64;
                deferred_sends.push((delta.seq_id, req_id_clone, prompt_len, tx_clone, delta));
            }
        }
        if is_pure_decode_step && step_emitted_gen_tokens > 0 {
            metrics.record_decode_step_rate(step_emitted_gen_tokens, step_us.max(1));
        }
        pending_spec_stats.clear();
        deferred_metrics_dirty = true;

        // Contract C-401: Flush first-token `TokenDelta`s to HTTP SSE BEFORE running any V5 SSD
        // export so TTFT is 0% polluted. All freed KV blocks, `gdn_state_slot`, `swa_ring_slot`,
        // and any cancelled `pool3_ckpt_slot` remain intact on GPU until
        // `execute_post_commit_worker_ops` runs immediately AFTER export below (single-threaded
        // coordinator has not scheduled Step N+1).
        if !pending_ssd_exports.is_empty() {
            if !deferred_sends.is_empty() {
                flush_deferred_post_step(
                    &scheduler,
                    &kv,
                    &metrics,
                    &router_hooks,
                    &kv_stats_cache,
                    &active_reqs,
                    &req_id_to_seq,
                    &mut deferred_metrics_dirty,
                    &mut deferred_sends,
                    &mut deferred_aborts,
                );
            }
            let aborted_seqs: HashSet<SeqId> =
                deferred_aborts.iter().map(|(sid, _, _)| *sid).collect();
            let mut exported_any = false;
            for export in pending_ssd_exports.drain(..) {
                if aborted_seqs.contains(&export.seq_id) {
                    tracing::debug!(
                        island_id,
                        seq_id = export.seq_id,
                        export_len = export.export_len,
                        "skipping post-TTFT L3 V5 SSD export for cancelled sequence"
                    );
                    continue;
                }
                let ckpt_key = ssd_v5_checkpoint_key_with_mm(
                    &ssd_identity_key,
                    &export.prefix_tokens,
                    &export.mm_block_hashes,
                    &export.vision_token_positions,
                    &export.tokens_per_image,
                );
                match workers.export_ssd_v5_checkpoint_with_slot_kind(
                    &ssd_identity_key,
                    &ckpt_key,
                    export.export_len,
                    export.is_on_grid,
                    &export.block_ids,
                    export.state_slot,
                    export.swa_ring_slot,
                    export.is_pool3_ckpt_slot,
                ) {
                    Ok(admitted) => {
                        if let Some(meta) = active_reqs.get_mut(&export.seq_id) {
                            meta.ssd_last_exported_len =
                                meta.ssd_last_exported_len.max(export.export_len);
                        }
                        exported_any = true;
                        if admitted {
                            tracing::info!(
                                island_id,
                                seq_id = export.seq_id,
                                export_len = export.export_len,
                                prompt_len = export.prompt_len,
                                is_on_grid = export.is_on_grid,
                                is_pool3_ckpt_slot = export.is_pool3_ckpt_slot,
                                "admitted post-TTFT L3 V5 SSD prefix export"
                            );
                        } else {
                            tracing::info!(
                                island_id,
                                seq_id = export.seq_id,
                                export_len = export.export_len,
                                prompt_len = export.prompt_len,
                                is_on_grid = export.is_on_grid,
                                is_pool3_ckpt_slot = export.is_pool3_ckpt_slot,
                                "skipped post-TTFT L3 V5 SSD prefix export (dedup/quota/not-exported)"
                            );
                        }
                    }
                    Err(Sm75Error::CapacityUnavailable(msg)) => {
                        tracing::warn!(
                            island_id,
                            seq_id = export.seq_id,
                            export_len = export.export_len,
                            error = %msg,
                            "skipping post-TTFT L3 V5 SSD export due to CapacityUnavailable"
                        );
                    }
                    Err(err) => {
                        tracing::warn!(
                            island_id,
                            seq_id = export.seq_id,
                            export_len = export.export_len,
                            error = %err,
                            "post-TTFT L3 V5 SSD export failed non-destructively; continuing request"
                        );
                    }
                }
            }
            if exported_any {
                sync_ssd_kv_metrics(&kv, &metrics);
            }
        }

        // Dispatch PostCommit `ExecutionPlan` (incl. `Pool3CheckpointOp::Evict` for any cancelled
        // `pool3_ckpt_slot` or evicted Radix block) STRICTLY AFTER post-TTFT SSD export completes.
        if !commit_exec_plan.is_empty() {
            dispatch_execution_plan(
                &execution_plan_hook,
                &pending_execution_plans,
                ExecutionPlanStage::PostCommit,
                &commit_exec_plan,
                island_id,
            );
            if let Err(err) = execute_post_commit_worker_ops(
                &workers,
                &mut kv,
                &metrics,
                &commit_exec_plan,
                replica_offload_stores.as_deref(),
                island_id,
            ) {
                tracing::warn!(
                    island_id,
                    error = %err,
                    "PostCommit WorkerPool KV DMA / Pool 3 Evict returned error"
                );
            }
            step_exec_plan.merge(commit_exec_plan);
        }
        if !step_exec_plan.is_empty() {
            *last_execution_plan.write() = step_exec_plan;
        }
    }

    // Flush any pending deltas before shutting down N-GPU worker threads.
    flush_deferred_post_step(
        &scheduler,
        &kv,
        &metrics,
        &router_hooks,
        &kv_stats_cache,
        &active_reqs,
        &req_id_to_seq,
        &mut deferred_metrics_dirty,
        &mut deferred_sends,
        &mut deferred_aborts,
    );
    // Clean shutdown of N-GPU worker threads before draining an island-owned SSD coordinator.
    for (_, mut meta) in active_reqs.drain() {
        free_swa_ring_slot_for_meta(&mut kv, &mut meta);
    }
    step_epoch = step_epoch.wrapping_add(1);
    let _ = kv.reclaim_retired_blocks(step_epoch);
    workers.shutdown();
    if island_owns_ssd {
        if let Some(coord) = kv.ssd_coord() {
            let drained = coord.shutdown_drain(ssd_drain_timeout_ms);
            unregister_ssd_l2_pool_for_coord(coord);
            ssd_drained_flag.store(drained, Ordering::Release);
        }
    }
    sync_ssd_kv_metrics(&kv, &metrics);
}

fn checkpoint_rev_sha256_for_config(cfg: &Sm75Config) -> String {
    let mp = cfg.model_path.trim();
    if !mp.is_empty() {
        let dir = std::path::Path::new(mp);
        let cfg_bytes = std::fs::read(dir.join("config.json")).unwrap_or_default();
        let idx_bytes =
            std::fs::read(dir.join("model.safetensors.index.json")).unwrap_or_default();
        if !cfg_bytes.is_empty() || !idx_bytes.is_empty() {
            let mut buf = Vec::with_capacity(cfg_bytes.len() + idx_bytes.len() + 32);
            buf.extend_from_slice(format!("{:?}:{:?}:", cfg.arch, cfg.quant).as_bytes());
            buf.extend_from_slice(&cfg_bytes);
            buf.push(0);
            buf.extend_from_slice(&idx_bytes);
            return sha256_hex(&buf);
        }
    }
    sha256_hex(format!("{:?}:{:?}:{}", cfg.arch, cfg.quant, mp).as_bytes())
}

fn draft_rev_sha256_for_config(cfg: &Sm75Config) -> String {
    let draft_path = match &cfg.spec_mode {
        SpecMode::DFlash2 {
            draft_model_path, ..
        }
        | SpecMode::DSpark {
            draft_model_path, ..
        } => draft_model_path.trim(),
        _ => return String::new(),
    };
    if draft_path.is_empty() {
        return String::new();
    }
    let cfg_bytes =
        std::fs::read(std::path::Path::new(draft_path).join("config.json")).unwrap_or_default();
    if !cfg_bytes.is_empty() {
        return sha256_hex(&cfg_bytes);
    }
    sha256_hex(draft_path.as_bytes())
}

/// PR #48 canonical KV cache identity fingerprint (explicitly EXCLUDES `dp` so DP1 <-> DP2 share
/// L2 Host RAM & L3 V5 SSD while isolating checkpoint revision, quant, precision, spec, & Pool-2!).
fn ssd_v5_identity_key(cfg: &Sm75Config) -> String {
    let rev = checkpoint_rev_sha256_for_config(cfg);
    let draft_rev = draft_rev_sha256_for_config(cfg);
    KvIdentityFingerprint::from_config(cfg, rev, draft_rev).to_sha256_hex()
}

fn ssd_v5_checkpoint_key(identity_key: &str, prefix_tokens: &[u32]) -> String {
    ssd_v5_checkpoint_key_with_mm(identity_key, prefix_tokens, &[], &[], &[])
}

/// Multimodal-safe L3 V5 SSD checkpoint key using universal `MmBlockExtraKey` v2 overlapping keys
/// (`sm75_kvcache::mm_key`) while preserving exact bit-for-bit text-only key parity whenever no
/// visual tokens fall inside `[0..prefix_tokens.len())`.
fn ssd_v5_checkpoint_key_with_mm(
    identity_key: &str,
    prefix_tokens: &[u32],
    mm_block_hashes: &[[u8; 32]],
    vision_token_positions: &[u32],
    tokens_per_image: &[u32],
) -> String {
    let prefix_len = prefix_tokens.len();
    let vis_in_prefix: Vec<u32> = vision_token_positions
        .iter()
        .copied()
        .filter(|&p| (p as usize) < prefix_len)
        .collect();
    let include_mm = !mm_block_hashes.is_empty()
        && (vision_token_positions.is_empty() || !vis_in_prefix.is_empty());

    let extra_cap = if include_mm {
        64 + mm_block_hashes.len() * 32 + vis_in_prefix.len() * 4 + tokens_per_image.len() * 4
    } else {
        0
    };
    let mut bytes = Vec::with_capacity(identity_key.len() + 1 + 8 + prefix_len * 4 + extra_cap);
    bytes.extend_from_slice(identity_key.as_bytes());
    bytes.push(0u8);
    bytes.extend_from_slice(&(prefix_len as u64).to_le_bytes());
    for &tok in prefix_tokens {
        bytes.extend_from_slice(&tok.to_le_bytes());
    }
    if include_mm {
        let spans = spans_from_vision_positions(
            vision_token_positions,
            tokens_per_image,
            mm_block_hashes,
            MediaKind::Image,
        );
        let extra_keys = build_mm_block_extra_keys_v2(&spans, DEFAULT_PAGE_SIZE);
        bytes.extend_from_slice(b"\0sm75:v5:mm:v2\0");
        bytes.extend_from_slice(&(extra_keys.len() as u64).to_le_bytes());
        for ek in &extra_keys {
            if ek.block_idx * (DEFAULT_PAGE_SIZE as usize) < prefix_len {
                bytes.extend_from_slice(&ek.digest());
            }
        }
        bytes.extend_from_slice(&(vis_in_prefix.len() as u64).to_le_bytes());
        for &pos in &vis_in_prefix {
            bytes.extend_from_slice(&pos.to_le_bytes());
        }
    }
    sha256_hex(&bytes)
}

fn compute_restored_prefix_hashes(
    kv: &KvCacheManager,
    tokens: &[u32],
    vision_token_positions: &[u32],
    tokens_per_image: &[u32],
    mm_block_hashes: &[[u8; 32]],
    is_native_mtp: bool,
) -> Vec<u64> {
    let logical_ps_u32 = kv.logical_page_size().max(1);
    let logical_ps = logical_ps_u32 as usize;
    let mm_block_salts = build_mm_block_salts(
        vision_token_positions,
        tokens_per_image,
        mm_block_hashes,
        logical_ps_u32,
    );
    if is_native_mtp {
        let (h, _, _) =
            compute_mtp_offset_block_hashes_with_salts(tokens, logical_ps, &mm_block_salts);
        h
    } else {
        compute_block_hashes_with_mm_salts(tokens, logical_ps_u32, &mm_block_salts)
    }
}

fn find_matching_ssd_v5_checkpoint(
    kv: &KvCacheManager,
    identity_key: &str,
    prompt_tokens: &[u32],
    mm_block_hashes: &[[u8; 32]],
    vision_token_positions: &[u32],
    tokens_per_image: &[u32],
    existing_hit_tokens: u32,
) -> Option<(String, u32)> {
    if prompt_tokens.len() <= 1 {
        return None;
    }
    let logical_ps_u32 = kv.logical_page_size().max(1);
    let max_len = (prompt_tokens.len() - 1).min(u32::MAX as usize) as u32;
    if existing_hit_tokens >= max_len {
        return None;
    }
    let store = kv.ssd_store()?;
    let rows = store.list_checkpoints(Some(identity_key), None, max_len, "prefix");
    rows.into_iter()
        .find(|row| {
            row.length > existing_hit_tokens
                && row.length <= max_len
                && row.length % logical_ps_u32 == 0
                && row.key
                    == ssd_v5_checkpoint_key_with_mm(
                        identity_key,
                        &prompt_tokens[..row.length as usize],
                        mm_block_hashes,
                        vision_token_positions,
                        tokens_per_image,
                    )
        })
        .map(|row| (row.key, row.length))
}

fn reserve_gpu_resources_for_ssd_restore(
    kv: &mut KvCacheManager,
    row_len: u32,
    step_epoch: u64,
    island_id: usize,
) -> Option<(Vec<i32>, i32, i32, i32)> {
    let logical_ps = kv.logical_page_size().max(1) as usize;
    let num_blocks = (row_len as usize) / logical_ps;
    let mut restored_blocks: Vec<i32> = Vec::with_capacity(num_blocks);
    for _ in 0..num_blocks {
        match kv.allocate_block_with_eviction() {
            Ok(bid) => restored_blocks.push(bid),
            Err(err) => {
                tracing::warn!(
                    island_id,
                    error = %err,
                    "skipping async L3 V5 SSD restore due to GPU KV block allocation pressure"
                );
                for bid in restored_blocks {
                    kv.free_kv_block_deferred(bid, step_epoch);
                }
                return None;
            }
        }
    }
    let state_slot = if kv.capacity_plan().pool3_seq_slots > 0 {
        match kv.allocator_mut().alloc_gdn_seq_slot() {
            Ok(s) => s,
            Err(_) => {
                for bid in restored_blocks {
                    kv.free_kv_block_deferred(bid, step_epoch);
                }
                return None;
            }
        }
    } else {
        -1
    };
    let ple_slot = if state_slot >= 0 && kv.capacity_plan().pool4_ple_slots > 0 {
        if kv.allocator_mut().take_ple_slot(state_slot) {
            state_slot
        } else {
            kv.allocator_mut().free_gdn_seq_slot(state_slot);
            for bid in restored_blocks {
                kv.free_kv_block_deferred(bid, step_epoch);
            }
            return None;
        }
    } else {
        -1
    };
    let swa_slot = if kv.capacity_plan().pool1a_swa_seq_slots > 0 {
        match kv.alloc_swa_ring_slot() {
            Ok(s) => s,
            Err(_) => {
                if state_slot >= 0 {
                    kv.allocator_mut().free_gdn_seq_slot(state_slot);
                }
                if ple_slot >= 0 {
                    kv.allocator_mut().free_ple_slot(ple_slot);
                }
                for bid in restored_blocks {
                    kv.free_kv_block_deferred(bid, step_epoch);
                }
                return None;
            }
        }
    } else {
        -1
    };
    Some((restored_blocks, state_slot, ple_slot, swa_slot))
}

fn release_ssd_restore_reservations(
    kv: &mut KvCacheManager,
    blocks: Vec<i32>,
    state_slot: i32,
    swa_slot: i32,
    step_epoch: u64,
) {
    if state_slot >= 0 {
        kv.allocator_mut().free_gdn_seq_slot(state_slot);
        if kv.capacity_plan().pool4_ple_slots > 0 {
            kv.allocator_mut().free_ple_slot(state_slot);
        }
    }
    if swa_slot >= 0 {
        kv.free_swa_ring_slot(swa_slot);
    }
    for bid in blocks {
        kv.free_kv_block_deferred(bid, step_epoch);
    }
}

/// Read-only probe of existing L1/L2 Radix prefix hit tokens (without mutating LRU ticks).
fn probe_radix_hit_tokens(
    kv: &KvCacheManager,
    prompt_tokens: &[u32],
    vision_token_positions: &[u32],
    tokens_per_image: &[u32],
    mm_block_hashes: &[[u8; 32]],
    is_native_mtp: bool,
    require_pool3_ckpt: bool,
) -> u32 {
    let logical_ps_u32 = kv.logical_page_size().max(1);
    let logical_ps = logical_ps_u32 as usize;
    let is_swa_arch = kv.capacity_plan().pool1a_swa_seq_slots > 0;
    if is_swa_arch && kv.capacity_plan().pool1a_swa_ckpt_slots == 0 {
        return 0;
    }
    let mm_block_salts = build_mm_block_salts(
        vision_token_positions,
        tokens_per_image,
        mm_block_hashes,
        logical_ps_u32,
    );
    let hashes = if is_native_mtp {
        let (h, _, _) =
            compute_mtp_offset_block_hashes_with_salts(prompt_tokens, logical_ps, &mm_block_salts);
        h
    } else {
        compute_block_hashes_with_mm_salts(prompt_tokens, logical_ps_u32, &mm_block_salts)
    };
    let enforce_pool3 = require_pool3_ckpt && kv.capacity_plan().pool3_ckpt_slots > 0;
    let enforce_swa = is_swa_arch && kv.capacity_plan().pool1a_swa_ckpt_slots > 0;
    let enforce_ckpt = enforce_pool3 || enforce_swa;
    let mut contiguous_blocks = 0usize;
    let mut deepest_ckpt_blocks = 0usize;
    for (idx, &h) in hashes.iter().enumerate() {
        let Some(node) = kv.radix().get(h) else {
            break;
        };
        if node.block_id.is_none() && !node.in_cpu_offload {
            break;
        }
        contiguous_blocks = idx + 1;
        if enforce_swa {
            let expected_off = ((idx + 1) * logical_ps) as u32;
            let exact_rec = kv
                .swa_ckpt_pool()
                .get(h)
                .is_some_and(|r| r.token_offset == expected_off);
            let l2_ready = exact_rec && kv.state_tier().is_some_and(|t| t.is_l2_ready(h));
            if kv.swa_ckpt_pool().is_restorable_at_offset(h, expected_off) || l2_ready {
                deepest_ckpt_blocks = idx + 1;
            }
        } else if enforce_pool3
            && (node.checkpoint_slot.is_some()
                || kv.pool3().is_restorable_from_cpu(h)
                || kv.state_tier().is_some_and(|t| t.is_l2_ready(h)))
        {
            deepest_ckpt_blocks = idx + 1;
        }
    }
    let matched_blocks = if enforce_ckpt {
        deepest_ckpt_blocks
    } else {
        contiguous_blocks
    };
    (matched_blocks * logical_ps).min(u32::MAX as usize) as u32
}

/// Probe the shared L3 V5 SSD store for the longest block-aligned checkpoint strictly extending
/// past `existing_hit_tokens` (`existing_hit_tokens < row.length <= prompt_len - 1`), restore
/// GPU KV pages + Pool 3 `state_slot` (Qwen4) and/or Pool 1A `swa_ring_slot` (Muse), and return
/// `(aligned_restored, kept_swa_slot, kept_ids, kept_state_slot)` for unified admission into
/// `scheduler.add_request_with_preloaded_kv(...)` without touching Radix or issuing duplicate
/// Pool 3 `Save` ops.
#[allow(clippy::too_many_arguments)]
fn try_restore_ssd_v5_for_request(
    workers: &WorkerPool,
    kv: &mut KvCacheManager,
    metrics: &EngineMetrics,
    identity_key: &str,
    prompt_tokens: &[u32],
    mm_block_hashes: &[[u8; 32]],
    vision_token_positions: &[u32],
    tokens_per_image: &[u32],
    existing_hit_tokens: u32,
    is_native_mtp: bool,
    step_epoch: u64,
    island_id: usize,
) -> (u32, Option<i32>, Vec<i32>, Vec<u64>, i32) {
    if prompt_tokens.len() <= 1 {
        return (0, None, Vec::new(), Vec::new(), -1);
    }
    let logical_ps_u32 = kv.logical_page_size().max(1);
    let logical_ps = logical_ps_u32 as usize;
    let max_len = (prompt_tokens.len() - 1).min(u32::MAX as usize) as u32;
    if existing_hit_tokens >= max_len {
        return (0, None, Vec::new(), Vec::new(), -1);
    }
    let matched = {
        let Some(store) = kv.ssd_store() else {
            return (0, None, Vec::new(), Vec::new(), -1);
        };
        let rows = store.list_checkpoints(Some(identity_key), None, max_len, "prefix");
        rows.into_iter().find(|row| {
            row.length > existing_hit_tokens
                && row.length <= max_len
                && row.length % logical_ps_u32 == 0
                && row.key
                    == ssd_v5_checkpoint_key_with_mm(
                        identity_key,
                        &prompt_tokens[..row.length as usize],
                        mm_block_hashes,
                        vision_token_positions,
                        tokens_per_image,
                    )
        })
    };
    let Some(row) = matched else {
        return (0, None, Vec::new(), Vec::new(), -1);
    };

    let num_blocks = (row.length as usize) / logical_ps;
    let mut restored_blocks: Vec<i32> = Vec::with_capacity(num_blocks);
    for _ in 0..num_blocks {
        match kv.allocate_block_with_eviction() {
            Ok(bid) => restored_blocks.push(bid),
            Err(err) => {
                tracing::warn!(
                    island_id,
                    error = %err,
                    "skipping L3 V5 SSD restore due to GPU KV block allocation pressure"
                );
                for bid in restored_blocks {
                    kv.free_kv_block_deferred(bid, step_epoch);
                }
                return (0, None, Vec::new(), Vec::new(), -1);
            }
        }
    }

    let state_slot = if kv.capacity_plan().pool3_seq_slots > 0 {
        match kv.allocator_mut().alloc_gdn_seq_slot() {
            Ok(s) => s,
            Err(err) => {
                tracing::warn!(
                    island_id,
                    error = %err,
                    "skipping L3 V5 SSD restore: Pool 3 state slot unavailable"
                );
                for bid in restored_blocks {
                    kv.free_kv_block_deferred(bid, step_epoch);
                }
                return (0, None, Vec::new(), Vec::new(), -1);
            }
        }
    } else {
        -1
    };

    if state_slot >= 0 && kv.capacity_plan().pool4_ple_slots > 0 {
        if !kv.allocator_mut().take_ple_slot(state_slot) {
            tracing::warn!(
                island_id,
                state_slot,
                "skipping L3 V5 SSD restore: Pool 4 PLE slot unavailable for state_slot"
            );
            kv.allocator_mut().free_gdn_seq_slot(state_slot);
            for bid in restored_blocks {
                kv.free_kv_block_deferred(bid, step_epoch);
            }
            return (0, None, Vec::new(), Vec::new(), -1);
        }
    }

    let swa_ring_slot = if kv.capacity_plan().pool1a_swa_seq_slots > 0 {
        match kv.alloc_swa_ring_slot() {
            Ok(s) => s,
            Err(err) => {
                tracing::warn!(
                    island_id,
                    error = %err,
                    "skipping L3 V5 SSD restore: Pool 1A SWA ring slot unavailable"
                );
                if state_slot >= 0 {
                    kv.allocator_mut().free_gdn_seq_slot(state_slot);
                    if kv.capacity_plan().pool4_ple_slots > 0 {
                        kv.allocator_mut().free_ple_slot(state_slot);
                    }
                }
                for bid in restored_blocks {
                    kv.free_kv_block_deferred(bid, step_epoch);
                }
                return (0, None, Vec::new(), Vec::new(), -1);
            }
        }
    } else {
        -1
    };

    let restored_tokens = match workers.restore_ssd_v5_checkpoint(
        identity_key,
        &row.key,
        row.length,
        &restored_blocks,
        state_slot,
        swa_ring_slot,
    ) {
        Ok(toks) => toks,
        Err(Sm75Error::CapacityUnavailable(msg)) => {
            tracing::warn!(
                island_id,
                error = %msg,
                "skipping L3 V5 SSD restore due to CapacityUnavailable"
            );
            0
        }
        Err(err) => {
            tracing::warn!(
                island_id,
                error = %err,
                "L3 V5 SSD restore failed non-destructively; falling back to cold prefill"
            );
            0
        }
    };

    let aligned_restored = ((restored_tokens / logical_ps_u32) * logical_ps_u32).min(row.length);
    let full_blocks = ((aligned_restored as usize) / logical_ps).min(restored_blocks.len());
    if aligned_restored > existing_hit_tokens && full_blocks > 0 {
        let kept_swa_slot = if swa_ring_slot >= 0 {
            match kv.advance_swa_ring_pos(swa_ring_slot, aligned_restored as u64) {
                Ok(_) => Some(swa_ring_slot),
                Err(err) => {
                    tracing::warn!(
                        island_id,
                        swa_ring_slot,
                        aligned_restored,
                        error = %err,
                        "failed to advance restored SWA ring cursor; falling back to cold prefill"
                    );
                    if state_slot >= 0 {
                        kv.allocator_mut().free_gdn_seq_slot(state_slot);
                        if kv.capacity_plan().pool4_ple_slots > 0 {
                            kv.allocator_mut().free_ple_slot(state_slot);
                        }
                    }
                    kv.free_swa_ring_slot(swa_ring_slot);
                    for bid in restored_blocks {
                        kv.free_kv_block_deferred(bid, step_epoch);
                    }
                    return (0, None, Vec::new(), Vec::new(), -1);
                }
            }
        } else {
            None
        };

        let kept_vec = restored_blocks[..full_blocks].to_vec();
        for &extra_bid in &restored_blocks[full_blocks..] {
            kv.free_kv_block_deferred(extra_bid, step_epoch);
        }
        // PR #54 Radix back-injection: register L3 V5 SSD restored blocks into `RadixPrefixCache`
        // AND keep them pinned (`ref_count == 1`) with matching `injected_hashes` passed into
        // `add_request_with_preloaded_kv_with_hashes` so blocks can NEVER be evicted while live
        // and finish/abort calls `release_sequence_blocks` with ZERO double-free!
        let restored_hashes = compute_restored_prefix_hashes(
            kv,
            &prompt_tokens[..aligned_restored as usize],
            vision_token_positions,
            tokens_per_image,
            mm_block_hashes,
            is_native_mtp,
        );
        let injected_hashes = if restored_hashes.len() >= full_blocks {
            let slice = &restored_hashes[..full_blocks];
            let _gens = kv.inject_restored_prefix_blocks(slice, &kept_vec, false, None);
            slice.to_vec()
        } else {
            Vec::new()
        };
        metrics.record_external_prefix_query(prompt_tokens.len() as u64);
        metrics.record_external_prefix_hit(aligned_restored as u64);
        if let Some(coord) = kv.ssd_coord() {
            coord.metrics().record_hit_tokens(aligned_restored as u64);
        }
        tracing::info!(
            island_id,
            aligned_restored,
            row_len = row.length,
            existing_hit_tokens,
            full_blocks,
            "restored prefix from L3 V5 SSD cache"
        );
        sync_ssd_kv_metrics(kv, metrics);
        (
            aligned_restored,
            kept_swa_slot,
            kept_vec,
            injected_hashes,
            state_slot,
        )
    } else {
        if state_slot >= 0 {
            kv.allocator_mut().free_gdn_seq_slot(state_slot);
            if kv.capacity_plan().pool4_ple_slots > 0 {
                kv.allocator_mut().free_ple_slot(state_slot);
            }
        }
        if swa_ring_slot >= 0 {
            kv.free_swa_ring_slot(swa_ring_slot);
        }
        for bid in restored_blocks {
            kv.free_kv_block_deferred(bid, step_epoch);
        }
        (0, None, Vec::new(), Vec::new(), -1)
    }
}

fn convert_ssd_kv_snapshot(snap: SsdKvMetricsSnapshot) -> CoreSsdKvMetricsSnapshot {
    CoreSsdKvMetricsSnapshot {
        used_bytes: snap.used_bytes,
        quota_bytes: snap.quota_bytes,
        restore_bytes_total: snap.restore_bytes_total,
        last_restore_mib_per_s: snap.last_restore_mib_per_s,
        hit_tokens_total: snap.hit_tokens_total,
        skipped_quota_total: snap.skipped_quota_total,
        d2_defer_timeouts_total: snap.d2_defer_timeouts_total,
    }
}

fn sync_ssd_kv_metrics(kv: &KvCacheManager, metrics: &EngineMetrics) {
    if kv.ssd_coord().is_some() || kv.ssd_store().is_some() {
        metrics.record_ssd_kv_metrics(&convert_ssd_kv_snapshot(kv.ssd_kv_metrics()));
    }
}

fn sync_swa_ring_metrics(kv: &KvCacheManager, metrics: &EngineMetrics, island_id: usize) {
    let cap = kv.capacity_plan().pool1a_swa_seq_slots as u64;
    if cap == 0 {
        return;
    }
    let used = cap.saturating_sub(kv.allocator().free_swa_ring_slot_count() as u64);
    let swa_b = kv.capacity_plan().pool1a_swa_bytes_per_rank;
    let glob_b = kv
        .capacity_plan()
        .pool1_bytes_per_rank
        .saturating_add(kv.capacity_plan().pool2_bytes_per_rank);
    metrics.set_island_swa_gauges(island_id, cap, used, swa_b, glob_b);
}

fn free_swa_ring_slot_for_meta(kv: &mut KvCacheManager, meta: &mut ActiveReqMeta) {
    if let Some(slot) = meta.swa_ring_slot.take() {
        kv.free_swa_ring_slot(slot);
    }
}

fn alloc_and_advance_swa_ring_for_plan(
    kv: &mut KvCacheManager,
    plan: &mut StepPlan,
    active_reqs: &mut HashMap<SeqId, ActiveReqMeta>,
) -> Result<()> {
    if kv.capacity_plan().pool1a_swa_seq_slots == 0 {
        for seq in &mut plan.sequences {
            seq.swa_ring_slot = -1;
        }
        return Ok(());
    }
    let mut newly_allocated: Vec<SeqId> = Vec::new();
    let mut advanced_entries: Vec<(i32, u64)> = Vec::new();
    for seq in &mut plan.sequences {
        let Some(meta) = active_reqs.get_mut(&seq.seq_id) else {
            seq.swa_ring_slot = -1;
            continue;
        };
        let (slot, freshly_allocated) = match meta.swa_ring_slot {
            Some(s) => (s, false),
            None => match kv.alloc_swa_ring_slot() {
                Ok(s) => {
                    meta.swa_ring_slot = Some(s);
                    newly_allocated.push(seq.seq_id);
                    (s, true)
                }
                Err(err) => {
                    for (adv_slot, adv_n) in advanced_entries.into_iter().rev() {
                        let _ = kv.rollback_swa_ring_by(adv_slot, adv_n);
                    }
                    for sid in newly_allocated {
                        if let Some(m) = active_reqs.get_mut(&sid) {
                            free_swa_ring_slot_for_meta(kv, m);
                        }
                    }
                    return Err(err);
                }
            },
        };
        seq.swa_ring_slot = slot;
        // When a sequence hits an L1/L2 Muse SWA checkpoint on admission, its freshly allocated
        // SWA ring receives `[0..start_pos)` via PreForward Restore and `[start_pos..context_len)`
        // via forward_step, so advance the cursor by the full `context_len`!
        let n = if freshly_allocated
            && seq.is_prefill
            && (seq.context_len as usize) > seq.token_ids.len()
        {
            seq.context_len as u64
        } else {
            seq.token_ids.len() as u64
        };
        if n > 0 {
            if let Err(err) = kv.advance_swa_ring_pos(slot, n) {
                for (adv_slot, adv_n) in advanced_entries.into_iter().rev() {
                    let _ = kv.rollback_swa_ring_by(adv_slot, adv_n);
                }
                for sid in newly_allocated {
                    if let Some(m) = active_reqs.get_mut(&sid) {
                        free_swa_ring_slot_for_meta(kv, m);
                    }
                }
                return Err(err);
            }
            advanced_entries.push((slot, n));
        }
    }
    Ok(())
}

fn rollback_swa_ring_for_rejected_drafts(
    kv: &mut KvCacheManager,
    metrics: &EngineMetrics,
    island_id: usize,
    meta: &ActiveReqMeta,
    proposed_drafts: u64,
    accepted_drafts: u64,
) {
    if kv.capacity_plan().pool1a_swa_seq_slots == 0 {
        return;
    }
    let rejected = proposed_drafts.saturating_sub(accepted_drafts);
    if rejected == 0 {
        return;
    }
    if let Some(slot) = meta.swa_ring_slot {
        match kv.rollback_swa_ring_by(slot, rejected) {
            Ok(_) => metrics.record_island_swa_ring_rollback(island_id, rejected),
            Err(err) => tracing::warn!(
                island_id,
                slot,
                rejected,
                error = %err,
                "SWA ring rollback_swa_ring_by failed on rejected draft tokens"
            ),
        }
    }
}

/// Translate uncopied `KvBlockTransferOp` descriptors into Contract `C-R2.3` `KvBlockDmaOp`
/// payloads sized to `worker_total_block_bytes` (`world_size * payload_per_rank`) for lockstep
/// multi-rank pinned DMA across `WorkerPool`.
fn collect_external_kv_dma_ops(
    transfers: &[KvBlockTransferOp],
    worker_total_block_bytes: usize,
) -> Vec<KvBlockDmaOp> {
    transfers
        .iter()
        .filter(|op| !op.data_copied && op.gpu_block_id >= 0 && op.host_ptr_addr != 0)
        .map(|op| {
            let direction = match op.direction {
                KvTransferDirection::GpuToCpu => KvDmaDirection::GpuToCpu,
                KvTransferDirection::CpuToGpu => KvDmaDirection::CpuToGpu,
            };
            let byte_len = if worker_total_block_bytes > 0 {
                worker_total_block_bytes
            } else {
                op.byte_len
            };
            KvBlockDmaOp {
                direction,
                gpu_block_id: op.gpu_block_id,
                cpu_slot_idx: op.cpu_slot_idx,
                host_ptr_addr: op.host_ptr_addr,
                byte_len,
                block_hash: op.block_hash,
            }
        })
        .collect()
}

/// Extract Pool 3 `Evict` ops paired 1-to-1 with their `block_hash`es so `PreForward` and
/// `PostCommit` execute each D2H `Evict` spill BEFORE any `Restore` H2D or `forward_step` `Save`
/// and commit `kv.commit_external_pool3_host_spill(block_hash)` ONLY when that exact op returned
/// `done == 1` across all TP ranks (zero false commits on partial batch completion!).
fn collect_pool3_evict_ops(ops: &[Pool3CheckpointOp]) -> Vec<(Pool3OpKind, u64)> {
    ops.iter()
        .filter_map(|op| match op {
            Pool3CheckpointOp::Evict {
                block_hash,
                ckpt_slot,
            } if *ckpt_slot >= 0 => Some((
                Pool3OpKind::Evict {
                    ckpt_slot: *ckpt_slot,
                    block_hash: *block_hash,
                },
                *block_hash,
            )),
            _ => None,
        })
        .collect()
}

/// Extract `PreForward` Pool 3 `Restore` ops as Contract `C-R2.3.1` `Pool3OpKind::Restore`s,
/// forwarding both Host -> GPU `ckpt_slot` restores (`gdn_state_slot < 0, from_host_payload == true`)
/// and live-sequence GPU `ckpt_slot` -> `(gdn_state_slot, ple_state_slot)` restores in emitted order.
fn collect_pre_forward_pool3_restore_ops(ops: &[Pool3CheckpointOp]) -> Vec<Pool3OpKind> {
    ops.iter()
        .filter_map(|op| match op {
            Pool3CheckpointOp::Restore {
                seq_id,
                block_hash,
                gdn_state_slot,
                ple_state_slot,
                ckpt_slot,
                token_offset,
                from_host_payload,
                ..
            } if (*gdn_state_slot >= 0 || *from_host_payload) && *ckpt_slot >= 0 => {
                Some(Pool3OpKind::Restore {
                    seq_id: *seq_id,
                    gdn_state_slot: *gdn_state_slot,
                    ple_state_slot: *ple_state_slot,
                    ckpt_slot: *ckpt_slot,
                    token_offset: *token_offset,
                    block_hash: *block_hash,
                    from_host_payload: *from_host_payload,
                })
            }
            Pool3CheckpointOp::Save { .. }
            | Pool3CheckpointOp::Restore { .. }
            | Pool3CheckpointOp::Evict { .. } => None,
        })
        .collect()
}

/// Extract `PreForward` Pool 3 `Save` metadata ops so `R2-03` GPU runners bind exact
/// `block_hash` to each pre-planned `ckpt_slot` before `forward_step` captures into it.
fn collect_pre_forward_pool3_save_ops(ops: &[Pool3CheckpointOp]) -> Vec<Pool3OpKind> {
    ops.iter()
        .filter_map(|op| match op {
            Pool3CheckpointOp::Save {
                seq_id,
                block_hash,
                gdn_state_slot,
                ple_state_slot,
                ckpt_slot,
                token_offset,
                ..
            } if *gdn_state_slot >= 0 && *ckpt_slot >= 0 => Some(Pool3OpKind::Save {
                seq_id: *seq_id,
                gdn_state_slot: *gdn_state_slot,
                ple_state_slot: *ple_state_slot,
                ckpt_slot: *ckpt_slot,
                token_offset: *token_offset,
                block_hash: *block_hash,
            }),
            _ => None,
        })
        .collect()
}

/// Extract `PreForward` Pool 3 ops strictly ordered as **ALL `Evict` (D2H) -> ALL `Restore` (H2D)
/// -> ALL `Save` (bind planned `block_hash` for `forward_step` capture)**.
#[cfg(test)]
fn collect_pre_forward_pool3_ops(ops: &[Pool3CheckpointOp]) -> Vec<Pool3OpKind> {
    let mut ordered: Vec<Pool3OpKind> = collect_pool3_evict_ops(ops)
        .into_iter()
        .map(|(op, _)| op)
        .collect();
    ordered.extend(collect_pre_forward_pool3_restore_ops(ops));
    ordered.extend(collect_pre_forward_pool3_save_ops(ops));
    ordered
}

/// Extract `PostCommit` Pool 3 cleanup `Evict` ops as Contract `C-R2.3.1` `Pool3OpKind`s.
#[cfg(test)]
fn collect_post_commit_pool3_evict_ops(ops: &[Pool3CheckpointOp]) -> Vec<Pool3OpKind> {
    collect_pool3_evict_ops(ops)
        .into_iter()
        .map(|(op, _)| op)
        .collect()
}

/// Drain pending L2 state tier demote/promote queues to prevent unbounded growth and
/// publish live `L2StateMetrics` to `EngineMetrics`.
fn drain_and_sync_l2_events(kv: &mut KvCacheManager, metrics: &EngineMetrics, island_id: usize) {
    let demotes = kv.drain_pending_l2_demotes();
    let promotes = kv.drain_pending_l2_promotes();
    if !demotes.is_empty() || !promotes.is_empty() {
        let zero_copy = demotes.iter().filter(|d| d.zero_copy).count();
        tracing::debug!(
            island_id,
            demotes = demotes.len(),
            zero_copy_demotes = zero_copy,
            promotes = promotes.len(),
            "drained Premix L2 state tier transition ops"
        );
    }
    kv.sync_l2_metrics();
    metrics.set_island_l2_gauges(island_id, &kv.l2_state_metrics());
}

/// Reconcile Radix, Pool 3, Pool 1A SWA, and Premix L2 metadata when a CPU offload slot is
/// LRU-evicted during `offload_blocks_batch_for_rank`, mirroring `KvCacheManager::handle_cpu_lru_evicted`.
fn reconcile_cpu_lru_evicted(kv: &mut KvCacheManager, old_cpu_hash: u64) {
    kv.radix_mut().mark_cpu_offloaded(old_cpu_hash, false);
    let _ = kv.radix_mut().set_swa_l2_host_slot(old_cpu_hash, None);
    let removed_l2 = kv
        .state_tier_mut()
        .and_then(|tier| tier.remove_entry(old_cpu_hash))
        .is_some_and(|removed| removed.l2_slot.is_some());
    if removed_l2 {
        let _ = kv.radix_mut().decrement_state_count(old_cpu_hash);
    }
    if kv
        .radix()
        .get(old_cpu_hash)
        .is_none_or(|n| n.block_id.is_none())
    {
        kv.pool3_mut().remove_block(old_cpu_hash);
        kv.swa_ckpt_pool_mut().remove_block(old_cpu_hash);
        kv.radix_mut().prune_if_dead(old_cpu_hash);
    } else {
        kv.pool3_mut().clear_cpu_offloaded(old_cpu_hash);
        kv.swa_ckpt_pool_mut().clear_cpu_offloaded(old_cpu_hash);
    }
}

/// Execute contiguous Event-gated D2H (`offload_blocks_batch_for_rank`) and H2D
/// (`restore_blocks_batch`) DMA batches directly against `store` when `kv.allocator()` owns
/// GPU-backed Pool 1/2 slices, preserving exact transfer direction ordering, skipping
/// duplicate hashes inside a single offload batch, and returning any LRU-evicted CPU hashes.
pub(crate) fn execute_kv_transfers_batched_for_store(
    store: &CpuKvOffloadStore,
    rank: u32,
    kv: &KvCacheManager,
    transfers: &[KvBlockTransferOp],
    metrics: &EngineMetrics,
) -> Result<(usize, Vec<u64>)> {
    let mut committed = 0usize;
    let mut evicted_hashes: Vec<u64> = Vec::new();
    let mut offload_items: Vec<KvOffloadBatchItem> = Vec::new();
    let mut offload_hashes: HashSet<u64> = HashSet::new();
    let mut restore_items: Vec<KvRestoreBatchItem> = Vec::new();

    let flush_offload = |items: &mut Vec<KvOffloadBatchItem>,
                         seen: &mut HashSet<u64>,
                         committed: &mut usize,
                         evicted: &mut Vec<u64>|
     -> Result<()> {
        if items.is_empty() {
            return Ok(());
        }
        // SAFETY: All device pointers come from bounds-checked `kv_block_device_ptrs` and stay
        // valid for the duration of this synchronous Event-gated batch DMA.
        let res = unsafe { store.offload_blocks_batch_for_rank(rank, items)? };
        if res.total_bytes > 0 {
            metrics
                .cpu_kv_saved_bytes_total
                .fetch_add(res.total_bytes, Ordering::Relaxed);
        }
        for entry in &res.offloaded {
            if let Some(old_hash) = entry.evicted_hash {
                evicted.push(old_hash);
            }
        }
        *committed += res.completed_ops;
        items.clear();
        seen.clear();
        Ok(())
    };

    let flush_restore = |items: &mut Vec<KvRestoreBatchItem>, committed: &mut usize| -> Result<()> {
        if items.is_empty() {
            return Ok(());
        }
        // SAFETY: All device pointers come from bounds-checked `kv_block_device_ptrs` and stay
        // valid for the duration of this synchronous Event-gated batch DMA.
        let res = unsafe { store.restore_blocks_batch(items)? };
        if res.total_bytes > 0 {
            metrics
                .cpu_kv_restored_bytes_total
                .fetch_add(res.total_bytes, Ordering::Relaxed);
        }
        *committed += res.completed_ops;
        items.clear();
        Ok(())
    };

    for op in transfers {
        if op.data_copied || op.gpu_block_id < 0 {
            continue;
        }
        let Some(slice) = kv.allocator().kv_block_device_ptrs(op.gpu_block_id)? else {
            continue;
        };
        match op.direction {
            KvTransferDirection::GpuToCpu => {
                flush_restore(&mut restore_items, &mut committed)?;
                if offload_hashes.contains(&op.block_hash) {
                    flush_offload(
                        &mut offload_items,
                        &mut offload_hashes,
                        &mut committed,
                        &mut evicted_hashes,
                    )?;
                }
                offload_hashes.insert(op.block_hash);
                offload_items.push(KvOffloadBatchItem {
                    hash: op.block_hash,
                    main_gpu_ptr: slice.main_ptr as *const c_void,
                    main_bytes: slice.main_bytes,
                    indexer_gpu_ptr: slice.indexer_ptr.map(|p| p as *const c_void),
                    indexer_bytes: slice.indexer_bytes,
                });
            }
            KvTransferDirection::CpuToGpu => {
                flush_offload(
                    &mut offload_items,
                    &mut offload_hashes,
                    &mut committed,
                    &mut evicted_hashes,
                )?;
                restore_items.push(KvRestoreBatchItem {
                    hash: op.block_hash,
                    main_gpu_ptr: slice.main_ptr,
                    main_bytes: slice.main_bytes,
                    indexer_gpu_ptr: slice.indexer_ptr,
                    indexer_bytes: slice.indexer_bytes,
                });
            }
        }
    }
    flush_offload(
        &mut offload_items,
        &mut offload_hashes,
        &mut committed,
        &mut evicted_hashes,
    )?;
    flush_restore(&mut restore_items, &mut committed)?;
    Ok((committed, evicted_hashes))
}

/// Execute multi-rank pinned KV DMA:
/// - When `!kv.external_gpu_dma() && kv.allocator().has_gpu_backing()`, routes contiguous runs
///   through Event-gated `offload_blocks_batch_for_rank` / `restore_blocks_batch` (1 Event sync/batch)
///   and reconciles any LRU-evicted CPU hashes against Radix / Pool 3 / Premix L2.
/// - On real-weight `external_gpu_dma`, dispatches contiguous same-direction batches via
///   `WorkerPool::execute_kv_block_dma`, strictly preserving `GpuToCpu`-before-`CpuToGpu` ordering
///   and committing exact transferred bytes to `CpuKvOffloadStore` & `EngineMetrics`.
fn execute_worker_kv_dma(
    workers: &WorkerPool,
    kv: &mut KvCacheManager,
    metrics: &EngineMetrics,
    transfers: &[KvBlockTransferOp],
    replica_offload_stores: Option<&[(KvReplicaGroup, Arc<CpuKvOffloadStore>)]>,
    island_id: usize,
) -> Result<usize> {
    if !kv.external_gpu_dma() && kv.allocator().has_gpu_backing() {
        // When replica-group offload stores are active on the single-backing GPU path, dispatch
        // strictly through group-0's leader store (which shares the exact `Arc` mounted in `kv`)
        // so sibling ranks skip redundant D2H and metrics are never double-counted.
        let local_batch_res = if let Some((group0, store0)) = replica_offload_stores.and_then(|s| s.first()) {
            Some(execute_kv_transfers_batched_for_store(
                store0,
                group0.rank,
                kv,
                transfers,
                metrics,
            ))
        } else {
            kv.offload()
                .map(|store| execute_kv_transfers_batched_for_store(store, 0, kv, transfers, metrics))
        };
        if let Some(res) = local_batch_res {
            let (committed, evicted_hashes) = res?;
            if !evicted_hashes.is_empty() {
                for old_cpu_hash in evicted_hashes {
                    reconcile_cpu_lru_evicted(kv, old_cpu_hash);
                }
                kv.sync_l2_metrics();
                metrics.set_island_l2_gauges(island_id, &kv.l2_state_metrics());
            }
            return Ok(committed);
        }
    }
    let worker_total_bytes = workers.total_kv_block_payload_bytes();
    let dma_ops = collect_external_kv_dma_ops(transfers, worker_total_bytes);
    if dma_ops.is_empty() {
        return Ok(0);
    }
    let mut committed = 0usize;
    let mut run_start = 0usize;
    while run_start < dma_ops.len() {
        let dir = dma_ops[run_start].direction;
        let mut run_end = run_start + 1;
        while run_end < dma_ops.len() && dma_ops[run_end].direction == dir {
            run_end += 1;
        }
        let batch = &dma_ops[run_start..run_end];
        let t_dma = Instant::now();
        let copied = match workers.execute_kv_block_dma(batch) {
            Ok(v) => v,
            Err(Sm75Error::CapacityUnavailable(msg)) => {
                tracing::warn!(
                    island_id,
                    error = %msg,
                    "skipping KV block DMA cache write due to CapacityUnavailable (cancelling reserved slots)"
                );
                // PR #57 fail-closed: cancel uncommitted reservations so no corrupt entry remains!
                let failed_hashes: Vec<u64> = batch
                    .iter()
                    .filter(|op| op.direction == KvDmaDirection::GpuToCpu)
                    .map(|op| op.block_hash)
                    .collect();
                if let Some(store) = kv.offload() {
                    for &h in &failed_hashes {
                        let _ = store.remove(h);
                    }
                }
                if !failed_hashes.is_empty() {
                    let _ = kv.cancel_reserved_external_slots(&failed_hashes);
                }
                if dir == KvDmaDirection::CpuToGpu {
                    return Err(Sm75Error::CapacityUnavailable(msg));
                }
                run_start = run_end;
                continue;
            }
            Err(err) => {
                let failed_hashes: Vec<u64> = batch
                    .iter()
                    .filter(|op| op.direction == KvDmaDirection::GpuToCpu)
                    .map(|op| op.block_hash)
                    .collect();
                if let Some(store) = kv.offload() {
                    for &h in &failed_hashes {
                        let _ = store.remove(h);
                    }
                }
                if !failed_hashes.is_empty() {
                    let _ = kv.cancel_reserved_external_slots(&failed_hashes);
                }
                return Err(err);
            }
        };
        let dma_us = t_dma.elapsed().as_micros().max(1).min(u64::MAX as u128) as u64;
        let logical_ps = kv.logical_page_size() as u64;
        let mut batch_saved_bytes = 0u64;
        let mut batch_restored_bytes = 0u64;
        let mut batch_restored_blocks = 0u64;
        let mut zero_copy_cancel_hashes = Vec::new();
        {
            let offload = kv.offload();
            for (op, &bytes) in batch.iter().zip(copied.iter()) {
                if bytes == 0 {
                    if op.direction == KvDmaDirection::GpuToCpu {
                        zero_copy_cancel_hashes.push(op.block_hash);
                    }
                    continue;
                }
                match op.direction {
                    KvDmaDirection::GpuToCpu => {
                        if let Some(store) = offload {
                            store.commit_saved_slot(op.block_hash, bytes)?;
                        }
                        batch_saved_bytes = batch_saved_bytes.saturating_add(bytes as u64);
                        committed += 1;
                    }
                    KvDmaDirection::CpuToGpu => {
                        if let Some(store) = offload {
                            if !store.commit_restored_slot(op.block_hash, bytes)? {
                                tracing::warn!(
                                    island_id,
                                    block_hash = op.block_hash,
                                    bytes,
                                    "CpuKvOffloadStore::commit_restored_slot missed evicted CPU slot"
                                );
                                continue;
                            }
                        }
                        batch_restored_bytes = batch_restored_bytes.saturating_add(bytes as u64);
                        batch_restored_blocks = batch_restored_blocks.saturating_add(1);
                        committed += 1;
                    }
                }
            }
        }
        if !zero_copy_cancel_hashes.is_empty() {
            if let Some(store) = kv.offload() {
                for &h in &zero_copy_cancel_hashes {
                    let _ = store.remove(h);
                }
            }
            let _ = kv.cancel_reserved_external_slots(&zero_copy_cancel_hashes);
        }
        if batch_saved_bytes > 0 {
            metrics.record_cpu_kv_store(batch_saved_bytes, dma_us);
        }
        if batch_restored_bytes > 0 {
            metrics.record_cpu_kv_load(
                batch_restored_bytes,
                dma_us,
                batch_restored_blocks.saturating_mul(logical_ps),
            );
            metrics.record_l2_kv_hit(batch_restored_blocks);
        }
        if let Some(store) = kv.offload() {
            metrics.set_cpu_kv_resident_bytes(store.stats().used_bytes);
        }
        kv.sync_l2_pool_metrics();
        run_start = run_end;
    }
    Ok(committed)
}

/// Execute Pool 3 `Evict` ops per-op across all TP workers so `commit_external_pool3_host_spill`
/// is invoked ONLY for the exact `block_hash` whose GPU -> Host D2H spill returned `done == 1`
/// across every rank (eliminating false host-spill commits on partial batch completion!).
fn execute_pool3_evict_and_commit_spills(
    workers: &WorkerPool,
    kv: &mut KvCacheManager,
    ops: &[Pool3CheckpointOp],
) -> Result<()> {
    for (op, block_hash) in collect_pool3_evict_ops(ops) {
        let done = match workers.execute_pool3_ops(&[op]) {
            Ok(n) => n,
            Err(Sm75Error::CapacityUnavailable(msg)) => {
                tracing::warn!(
                    block_hash,
                    error = %msg,
                    "skipping Pool 3 evict cache write due to CapacityUnavailable"
                );
                continue;
            }
            Err(err) => return Err(err),
        };
        if done == 1 && block_hash != 0 && kv.external_gpu_dma() {
            let _ = kv.commit_external_pool3_host_spill(block_hash);
        }
    }
    Ok(())
}

fn collect_swa_evict_ops(ops: &[SwaCheckpointOp]) -> Vec<(Pool3OpKind, u64)> {
    ops.iter()
        .filter_map(|op| match op {
            SwaCheckpointOp::Evict {
                block_hash,
                swa_ckpt_slot,
            } => Some((
                Pool3OpKind::Evict {
                    ckpt_slot: *swa_ckpt_slot as i32,
                    block_hash: *block_hash,
                },
                *block_hash,
            )),
            _ => None,
        })
        .collect()
}

fn collect_pre_forward_swa_restore_ops(ops: &[SwaCheckpointOp]) -> Vec<Pool3OpKind> {
    ops.iter()
        .filter_map(|op| match op {
            SwaCheckpointOp::Restore {
                seq_id,
                block_hash,
                swa_ring_slot,
                swa_ckpt_slot,
                token_offset,
                from_host_payload,
            } if *swa_ring_slot >= 0 || *from_host_payload => Some(Pool3OpKind::Restore {
                seq_id: *seq_id,
                gdn_state_slot: *swa_ring_slot,
                ple_state_slot: (*token_offset).min(i32::MAX as u32) as i32,
                ckpt_slot: *swa_ckpt_slot as i32,
                token_offset: *token_offset,
                block_hash: *block_hash,
                from_host_payload: *from_host_payload,
            }),
            _ => None,
        })
        .collect()
}

fn execute_swa_evict_and_commit_spills(
    workers: &WorkerPool,
    kv: &mut KvCacheManager,
    ops: &[SwaCheckpointOp],
) -> Result<()> {
    for (op, block_hash) in collect_swa_evict_ops(ops) {
        let done = match workers.execute_swa_ckpt_ops(&[op]) {
            Ok(n) => n,
            Err(Sm75Error::CapacityUnavailable(msg)) => {
                tracing::warn!(
                    block_hash,
                    error = %msg,
                    "skipping Muse SWA evict L2 host spill due to CapacityUnavailable"
                );
                continue;
            }
            Err(err) => return Err(err),
        };
        if done == 1 && block_hash != 0 {
            let _ = kv.commit_external_swa_host_spill(block_hash);
        }
    }
    Ok(())
}

fn execute_post_commit_swa_saves(
    workers: &WorkerPool,
    kv: &mut KvCacheManager,
    ops: &[SwaCheckpointOp],
    island_id: usize,
) -> Result<()> {
    for op in ops {
        let SwaCheckpointOp::Save {
            seq_id,
            block_hash,
            swa_ring_slot,
            swa_ckpt_slot,
            token_offset,
        } = *op
        else {
            continue;
        };
        if swa_ring_slot < 0 {
            kv.rollback_uncommitted_swa_checkpoint(block_hash, swa_ckpt_slot);
            continue;
        }
        let wire = Pool3OpKind::Save {
            seq_id,
            gdn_state_slot: swa_ring_slot,
            ple_state_slot: -1,
            ckpt_slot: swa_ckpt_slot as i32,
            token_offset,
            block_hash,
        };
        match workers.execute_swa_ckpt_ops(&[wire]) {
            Ok(1) => {}
            Ok(_) => {
                tracing::warn!(
                    island_id,
                    seq_id,
                    block_hash,
                    swa_ckpt_slot,
                    "Muse SWA checkpoint Save did not complete on all ranks; rolling back metadata"
                );
                kv.rollback_uncommitted_swa_checkpoint(block_hash, swa_ckpt_slot);
            }
            Err(Sm75Error::CapacityUnavailable(msg)) => {
                tracing::warn!(
                    island_id,
                    seq_id,
                    block_hash,
                    swa_ckpt_slot,
                    error = %msg,
                    "Muse SWA checkpoint Save skipped due to CapacityUnavailable; rolling back metadata"
                );
                kv.rollback_uncommitted_swa_checkpoint(block_hash, swa_ckpt_slot);
            }
            Err(err) => {
                kv.rollback_uncommitted_swa_checkpoint(block_hash, swa_ckpt_slot);
                return Err(err);
            }
        }
    }
    Ok(())
}

/// Returns `true` if `plan` contains any mandatory Restore op (Pool 3, SWA, or KV H2D)
/// whose failure MUST fail closed rather than being swallowed on `CapacityUnavailable` (PR #53).
fn execution_plan_has_mandatory_restore(plan: &ExecutionPlan) -> bool {
    plan.pool3_checkpoints
        .iter()
        .any(|op| matches!(op, Pool3CheckpointOp::Restore { .. }))
        || plan
            .swa_checkpoints
            .iter()
            .any(|op| matches!(op, SwaCheckpointOp::Restore { .. }))
        || plan
            .kv_transfers
            .iter()
            .any(|op| op.direction == KvTransferDirection::CpuToGpu && !op.data_copied)
}

/// Execute `PreForward` KV block DMA + two-phase Pool 3 & Muse Pool 1A SWA ops across all TP
/// workers strictly BEFORE `workers.execute_step()`:
/// 1. KV DMA executes strictly in emitted slice order (`GpuToCpu` before `CpuToGpu` on reused `gpu_block_id`).
/// 2. Pool 3 & Pool 1A SWA `Evict` (D2H spill) execute per-op first and commit host spill ONLY when `done == 1`.
/// 3. Pool 3 `Restore` (fail-closed if `done < restore_ops.len()` per PR #53!) -> `Save` and
///    Muse Pool 1A SWA `Restore` execute BEFORE `forward_step`.
fn execute_pre_forward_worker_ops(
    workers: &WorkerPool,
    kv: &mut KvCacheManager,
    metrics: &EngineMetrics,
    plan: &ExecutionPlan,
    replica_offload_stores: Option<&[(KvReplicaGroup, Arc<CpuKvOffloadStore>)]>,
    router_hooks: &Option<IslandRouterHooks>,
    island_id: usize,
) -> Result<()> {
    if !plan.kv_transfers.is_empty() {
        let _ = execute_worker_kv_dma(
            workers,
            kv,
            metrics,
            &plan.kv_transfers,
            replica_offload_stores,
            island_id,
        )?;
        // Broadcast newly saved L2 KV block hashes to the DP router's Shared-L2 index!
        if let Some(ref hooks) = router_hooks {
            let saved_hashes: Vec<u64> = plan
                .kv_transfers
                .iter()
                .filter(|op| op.direction == KvTransferDirection::GpuToCpu)
                .map(|op| op.block_hash)
                .collect();
            if !saved_hashes.is_empty() {
                hooks.router.lock().record_l2_shared_prefixes(&saved_hashes);
            }
        }
    }
    execute_pool3_evict_and_commit_spills(workers, kv, &plan.pool3_checkpoints)?;
    let restore_ops = collect_pre_forward_pool3_restore_ops(&plan.pool3_checkpoints);
    if !restore_ops.is_empty() {
        let done = workers.execute_pool3_ops(&restore_ops)?;
        if done < restore_ops.len() {
            return Err(Sm75Error::Internal(format!(
                "Pool 3 checkpoint Restore incomplete ({done}/{}) — refusing forward with stale state (PR #53)",
                restore_ops.len()
            )));
        }
    }
    let save_ops = collect_pre_forward_pool3_save_ops(&plan.pool3_checkpoints);
    if !save_ops.is_empty() {
        let _ = workers.execute_pool3_ops(&save_ops)?;
    }
    if !plan.swa_checkpoints.is_empty() {
        execute_swa_evict_and_commit_spills(workers, kv, &plan.swa_checkpoints)?;
        let swa_restore_ops = collect_pre_forward_swa_restore_ops(&plan.swa_checkpoints);
        if !swa_restore_ops.is_empty() {
            let done = workers.execute_swa_ckpt_ops(&swa_restore_ops)?;
            if done < swa_restore_ops.len() {
                return Err(Sm75Error::Internal(format!(
                    "Muse SWA checkpoint Restore incomplete ({done}/{})",
                    swa_restore_ops.len()
                )));
            }
        }
    }
    Ok(())
}

/// Execute `PostCommit` cleanup KV block DMA + per-op Pool 3 `Evict` + Muse Pool 1A SWA
/// `Evict` -> `Save` across all TP workers.
fn execute_post_commit_worker_ops(
    workers: &WorkerPool,
    kv: &mut KvCacheManager,
    metrics: &EngineMetrics,
    plan: &ExecutionPlan,
    replica_offload_stores: Option<&[(KvReplicaGroup, Arc<CpuKvOffloadStore>)]>,
    island_id: usize,
) -> Result<()> {
    if !plan.kv_transfers.is_empty() {
        let _ = execute_worker_kv_dma(
            workers,
            kv,
            metrics,
            &plan.kv_transfers,
            replica_offload_stores,
            island_id,
        )?;
    }
    execute_pool3_evict_and_commit_spills(workers, kv, &plan.pool3_checkpoints)?;
    if !plan.swa_checkpoints.is_empty() {
        execute_swa_evict_and_commit_spills(workers, kv, &plan.swa_checkpoints)?;
        execute_post_commit_swa_saves(workers, kv, &plan.swa_checkpoints, island_id)?;
    }
    Ok(())
}

fn dispatch_execution_plan(
    hook_slot: &RwLock<Option<ExecutionPlanHook>>,
    pending_queue: &Mutex<VecDeque<(ExecutionPlanStage, ExecutionPlan)>>,
    stage: ExecutionPlanStage,
    plan: &ExecutionPlan,
    island_id: usize,
) {
    {
        let mut q = pending_queue.lock();
        if q.len() >= MAX_PENDING_EXECUTION_PLANS {
            q.pop_front();
        }
        q.push_back((stage, plan.clone()));
    }
    let hook = hook_slot.read().clone();
    if let Some(cb) = hook {
        if let Err(err) = cb(stage, plan) {
            tracing::warn!(
                island_id,
                ?stage,
                error = %err,
                "EngineIsland ExecutionPlanHook returned error"
            );
        }
    }
}

#[inline]
fn remaining_unprefilled_tokens(meta: &ActiveReqMeta) -> u64 {
    if meta.prefill_done {
        0
    } else {
        meta.prompt_len.saturating_sub(meta.num_computed_tokens) as u64
    }
}

fn sync_router_telemetry_with_active(
    hooks: &Option<IslandRouterHooks>,
    island_id: usize,
    live_stats: &KvPoolStats,
    active_reqs: &HashMap<SeqId, ActiveReqMeta>,
    req_id_to_seq: &HashMap<RequestId, SeqId>,
) {
    if let Some(ref hooks) = hooks {
        let kv_ratio = if live_stats.total_blocks > 0 {
            (live_stats.used_blocks as f64) / (live_stats.total_blocks as f64)
        } else {
            0.0
        };
        // Fixed lock order `request_routing -> router` (matching `engine.rs`) eliminates
        // stale telemetry sampling windows while preventing lock-order inversion deadlocks!
        let routing = hooks.request_routing.lock();
        let mut active_for_island = 0u32;
        let mut queued_tokens_for_island = 0u64;
        for (req_id, &(isl, prompt_toks)) in routing.iter() {
            if isl == island_id {
                active_for_island += 1;
                let remaining = req_id_to_seq
                    .get(req_id)
                    .and_then(|sid| active_reqs.get(sid))
                    .map_or(prompt_toks, remaining_unprefilled_tokens);
                queued_tokens_for_island = queued_tokens_for_island.saturating_add(remaining);
            }
        }
        hooks.router.lock().update_island_telemetry(
            island_id,
            active_for_island,
            queued_tokens_for_island,
            kv_ratio,
        );
        drop(routing);
    }
}

#[cfg(test)]
fn sync_router_telemetry(
    hooks: &Option<IslandRouterHooks>,
    island_id: usize,
    live_stats: &KvPoolStats,
) {
    let empty_active = HashMap::new();
    let empty_map = HashMap::new();
    sync_router_telemetry_with_active(hooks, island_id, live_stats, &empty_active, &empty_map);
}

fn record_router_active_prefix_snapshot(
    hooks: &Option<IslandRouterHooks>,
    island_id: usize,
    seq_id: SeqId,
    hashes: &[u64],
) {
    if let Some(ref h) = hooks {
        h.router
            .lock()
            .record_active_prefix_snapshot(island_id, seq_id, hashes);
    }
}

fn clear_router_active_prefix_snapshot(
    hooks: &Option<IslandRouterHooks>,
    island_id: usize,
    seq_id: SeqId,
) {
    if let Some(ref h) = hooks {
        h.router
            .lock()
            .clear_active_prefix_snapshot(island_id, seq_id);
    }
}

fn notify_router_finished(
    hooks: &Option<IslandRouterHooks>,
    island_id: usize,
    request_id: &str,
    prompt_tokens: u64,
) {
    if let Some(ref h) = hooks {
        // Same fixed lock order `request_routing -> router` matching `engine.rs`!
        let mut routing = h.request_routing.lock();
        routing.remove(request_id);
        h.router
            .lock()
            .on_request_finished(island_id, prompt_tokens);
        drop(routing);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use sm75_core::{ModelArch, QuantScheme};

    fn make_submit(id: &str) -> IslandCommand {
        let (tx, _rx) = mpsc::unbounded_channel();
        IslandCommand::Submit {
            incoming: IncomingRequest {
                request_id: id.to_string(),
                prompt_token_ids: vec![1, 2, 3, 4],
                sampling: SamplingParams::default(),
                mm_block_hashes: Vec::new(),
                vision: None,
                vision_token_positions: Vec::new(),
            },
            grammar: None,
            peer_hint: None,
            tx: DeltaSender::Unbounded(tx),
            submitted_at: Instant::now(),
        }
    }

    #[test]
    fn resolve_idle_coalesce_ms_defaults_and_overrides() {
        assert_eq!(resolve_idle_coalesce_ms_from_str(None, 1), 0);
        assert_eq!(resolve_idle_coalesce_ms_from_str(None, 0), 0);
        assert_eq!(resolve_idle_coalesce_ms_from_str(None, 4), 10);
        assert_eq!(resolve_idle_coalesce_ms_from_str(Some("0"), 4), 0);
        assert_eq!(resolve_idle_coalesce_ms_from_str(Some("7"), 1), 7);
        assert_eq!(resolve_idle_coalesce_ms_from_str(Some(" 12 "), 4), 12);
        assert_eq!(resolve_idle_coalesce_ms_from_str(Some("invalid"), 4), 10);

        // Multi-seq defaults to 10 ms to keep C=4 bursts lockstep; single-seq and explicit env overrides preserved.
        assert_eq!(resolve_effective_idle_coalesce_ms(None, 4, 0, 1), 10);
        assert_eq!(resolve_effective_idle_coalesce_ms(None, 4, 0, 2), 10);
        assert_eq!(resolve_effective_idle_coalesce_ms(None, 1, 0, 1), 0);
        assert_eq!(resolve_effective_idle_coalesce_ms(Some("0"), 4, 0, 1), 0);
        assert_eq!(resolve_effective_idle_coalesce_ms(Some("15"), 4, 0, 1), 15);
    }

    #[test]
    fn select_ssd_v5_export_candidate_handles_case1_pool3_and_case2_grid_or_muse() {
        // Case 1: Qwen4 single-shot 4096 final prefill chunk with mid-chunk Pool 3 capture at 4032.
        let seq_q4_4k = SequenceStep {
            seq_id: 11,
            token_ids: vec![1u32; 4096],
            context_len: 4096,
            is_prefill: true,
            is_final_prefill_chunk: true,
            block_table: vec![0i32; 128],
            gdn_state_slot: 0,
            swa_ring_slot: -1,
            ckpt_offset: 4032,
            ckpt_slot: 3,
            ..Default::default()
        };
        let c1 = select_ssd_v5_export_candidate(&seq_q4_4k, 4096, 0, 32, 2048, 98_304)
            .expect("Qwen4 4096 single-shot should select mid-chunk 4032 via Pool 3 ckpt_slot");
        assert_eq!(
            c1,
            SsdV5ExportCandidate {
                seq_id: 11,
                export_len: 4032,
                is_on_grid: false,
                take_blocks: 126,
                state_slot: 3,
                swa_ring_slot: -1,
                is_pool3_ckpt_slot: true,
            }
        );
        assert_eq!(
            crate::worker::encode_pool3_ckpt_state_slot(c1.state_slot),
            Some(-5)
        );
        assert_eq!(crate::worker::encode_pool3_ckpt_state_slot(0), Some(-2));
        assert_eq!(crate::worker::encode_pool3_ckpt_state_slot(-1), None);
        assert_eq!(
            crate::worker::encode_pool3_ckpt_state_slot(i32::MAX),
            None
        );

        // Case 1: Qwen4 single-shot 8192 -> 8128 via Pool 3 ckpt_slot 5.
        let seq_q4_8k = SequenceStep {
            seq_id: 12,
            token_ids: vec![1u32; 8192],
            context_len: 8192,
            is_prefill: true,
            is_final_prefill_chunk: true,
            block_table: vec![0i32; 256],
            gdn_state_slot: 1,
            swa_ring_slot: -1,
            ckpt_offset: 8128,
            ckpt_slot: 5,
            ..Default::default()
        };
        let c1_8k = select_ssd_v5_export_candidate(&seq_q4_8k, 8192, 0, 32, 2048, 98_304)
            .expect("Qwen4 8192 single-shot should select mid-chunk 8128 via Pool 3 ckpt_slot");
        assert_eq!(c1_8k.export_len, 8128);
        assert_eq!(c1_8k.take_blocks, 254);
        assert_eq!(c1_8k.state_slot, 5);
        assert!(c1_8k.is_pool3_ckpt_slot);

        // Guards: restore-source ckpt_slot (ckpt_offset == start_pos), already exported, below min_ctx, short block_table.
        let seq_restore = SequenceStep {
            seq_id: 13,
            token_ids: vec![1u32; 64],
            context_len: 4096,
            is_prefill: true,
            is_final_prefill_chunk: true,
            block_table: vec![0i32; 128],
            gdn_state_slot: 0,
            ckpt_offset: 4032,
            ckpt_slot: 2,
            ..Default::default()
        };
        assert_eq!(
            select_ssd_v5_export_candidate(&seq_restore, 4096, 0, 32, 2048, 98_304),
            None
        );
        assert_eq!(
            select_ssd_v5_export_candidate(&seq_q4_4k, 4096, 4032, 32, 2048, 98_304),
            None
        );
        assert_eq!(
            select_ssd_v5_export_candidate(&seq_q4_4k, 4096, 0, 32, 4097, 98_304),
            None
        );
        // Case 1 at exact default minimum L=2048 (ssd_min_ctx=2048) must still export ckpt_offset=1984.
        let seq_q4_2k = SequenceStep {
            seq_id: 14,
            token_ids: vec![1u32; 2048],
            context_len: 2048,
            is_prefill: true,
            is_final_prefill_chunk: true,
            block_table: vec![0i32; 64],
            gdn_state_slot: 0,
            swa_ring_slot: -1,
            ckpt_offset: 1984,
            ckpt_slot: 2,
            ..Default::default()
        };
        assert_eq!(
            select_ssd_v5_export_candidate(&seq_q4_2k, 2048, 0, 32, 2048, 98_304),
            Some(SsdV5ExportCandidate {
                seq_id: 14,
                export_len: 1984,
                is_on_grid: false,
                take_blocks: 62,
                state_slot: 2,
                swa_ring_slot: -1,
                is_pool3_ckpt_slot: true,
            })
        );
        // Case 2 closes the short-final-chunk dead zone: L=12352 Chunk 1 (12288) exports via live slot.
        let seq_q4_12352_c1 = SequenceStep {
            seq_id: 15,
            token_ids: vec![1u32; 12_288],
            context_len: 12_288,
            is_prefill: true,
            is_final_prefill_chunk: false,
            block_table: vec![0i32; 384],
            gdn_state_slot: 1,
            swa_ring_slot: -1,
            ckpt_offset: 12_288,
            ckpt_slot: 4,
            ..Default::default()
        };
        assert_eq!(
            select_ssd_v5_export_candidate(&seq_q4_12352_c1, 12_352, 0, 32, 2048, 98_304),
            Some(SsdV5ExportCandidate {
                seq_id: 15,
                export_len: 12_288,
                is_on_grid: false,
                take_blocks: 384,
                state_slot: 1,
                swa_ring_slot: -1,
                is_pool3_ckpt_slot: false,
            })
        );
        // L=12353 leaves 65 > 64 tokens for the final chunk, so Chunk 1 does not trigger early export.
        assert_eq!(
            select_ssd_v5_export_candidate(&seq_q4_12352_c1, 12_353, 0, 32, 2048, 98_304),
            None
        );
        let mut seq_short_bt = seq_q4_4k;
        seq_short_bt.block_table.truncate(125);
        assert_eq!(
            select_ssd_v5_export_candidate(&seq_short_bt, 4096, 0, 32, 2048, 98_304),
            None
        );

        // Case 2: Muse SWA-only 32768 -> aligned_end 32736 without Pool 3 ckpt_slot.
        let seq_muse = SequenceStep {
            seq_id: 21,
            token_ids: vec![2u32; 8160],
            context_len: 32_736,
            is_prefill: true,
            is_final_prefill_chunk: false,
            block_table: vec![0i32; 1023],
            gdn_state_slot: -1,
            swa_ring_slot: 1,
            ckpt_offset: -1,
            ckpt_slot: -1,
            ..Default::default()
        };
        let c2_muse = select_ssd_v5_export_candidate(&seq_muse, 32_768, 0, 32, 2048, 98_304)
            .expect("Muse 32768 snapped chunk should export aligned_end 32736 via swa_ring_slot");
        assert_eq!(
            c2_muse,
            SsdV5ExportCandidate {
                seq_id: 21,
                export_len: 32_736,
                is_on_grid: false,
                take_blocks: 1023,
                state_slot: -1,
                swa_ring_slot: 1,
                is_pool3_ckpt_slot: false,
            }
        );

        // Strict O(N) once-per-prompt guard: mid-prefill grid interval (98304 on 131072) must NOT export.
        let seq_grid = SequenceStep {
            seq_id: 22,
            token_ids: vec![3u32; 12_288],
            context_len: 98_304,
            is_prefill: true,
            is_final_prefill_chunk: false,
            block_table: vec![0i32; 3072],
            gdn_state_slot: 2,
            swa_ring_slot: -1,
            ckpt_offset: 98_304,
            ckpt_slot: 4,
            ..Default::default()
        };
        assert_eq!(
            select_ssd_v5_export_candidate(&seq_grid, 131_072, 0, 32, 2048, 98_304),
            None
        );

        // Case 2 still fires at aligned_end == 98304 when prompt_len == 98336 (is_on_grid = true metadata).
        let c2_aligned_grid =
            select_ssd_v5_export_candidate(&seq_grid, 98_336, 0, 32, 2048, 98_304)
                .expect("aligned_end at 98304 for prompt_len=98336 should export once");
        assert_eq!(
            c2_aligned_grid,
            SsdV5ExportCandidate {
                seq_id: 22,
                export_len: 98_304,
                is_on_grid: true,
                take_blocks: 3072,
                state_slot: 2,
                swa_ring_slot: -1,
                is_pool3_ckpt_slot: false,
            }
        );

        // Guard: final chunk with computed_len == prompt_len and no mid-chunk ckpt must never export.
        let seq_exact_end = SequenceStep {
            seq_id: 23,
            token_ids: vec![3u32; 12_288],
            context_len: 98_304,
            is_prefill: true,
            is_final_prefill_chunk: true,
            block_table: vec![0i32; 3072],
            gdn_state_slot: 2,
            swa_ring_slot: -1,
            ckpt_offset: -1,
            ckpt_slot: -1,
            ..Default::default()
        };
        assert_eq!(
            select_ssd_v5_export_candidate(&seq_exact_end, 98_304, 0, 32, 2048, 98_304),
            None
        );
    }

    #[test]
    fn deferred_case1_ssd_export_fires_on_finish_and_skips_on_abort() {
        let (tx, _rx) = mpsc::unbounded_channel();
        let make_pending = |seq_id: SeqId| PendingSsdV5Export {
            seq_id,
            export_len: 4032,
            prompt_len: 4096,
            is_on_grid: false,
            block_ids: vec![0i32; 126],
            state_slot: 3,
            swa_ring_slot: -1,
            is_pool3_ckpt_slot: true,
            prefix_tokens: vec![7u32; 4032],
            mm_block_hashes: Vec::new(),
            vision_token_positions: Vec::new(),
            tokens_per_image: Vec::new(),
        };
        let mut meta = ActiveReqMeta {
            request_id: "case1-finish".to_string(),
            prompt_len: 4096,
            num_computed_tokens: 4096,
            prompt_counted: true,
            prefill_done: true,
            last_token: 9,
            total_tokens_est: 4100,
            committed_slot_idx: 0,
            pending_drafts: Vec::new(),
            swa_ring_slot: None,
            sampling: SamplingParams::default(),
            grammar: None,
            ssd_prompt_tokens: None,
            ssd_mm_block_hashes: Vec::new(),
            ssd_vision_token_positions: Vec::new(),
            ssd_tokens_per_image: Vec::new(),
            ssd_last_exported_len: 0,
            deferred_ssd_export: Some(make_pending(41)),
            tx: DeltaSender::Unbounded(tx.clone()),
            submitted_at: Instant::now(),
            first_token_at: Some(Instant::now()),
            last_token_at: Some(Instant::now()),
        };

        let taken_stop = take_deferred_ssd_export_for_finish(&mut meta, Some("stop"))
            .expect("normal finish must emit deferred Case 1 SSD export");
        assert_eq!(taken_stop.seq_id, 41);
        assert_eq!(taken_stop.export_len, 4032);
        assert_eq!(taken_stop.state_slot, 3);
        assert!(taken_stop.is_pool3_ckpt_slot);
        assert!(meta.deferred_ssd_export.is_none());

        meta.deferred_ssd_export = Some(make_pending(42));
        assert!(take_deferred_ssd_export_for_finish(&mut meta, Some("length")).is_some());
        assert!(meta.deferred_ssd_export.is_none());

        meta.deferred_ssd_export = Some(make_pending(43));
        assert!(take_deferred_ssd_export_for_finish(&mut meta, Some("abort")).is_none());
        assert!(meta.deferred_ssd_export.is_none());
        drop(tx);
    }

    #[test]
    fn idle_coalesce_batches_c4_submits_and_exits_early_on_full_or_abort() {
        // 1. Coalesces C=4 staggered submits arriving within the window and wakes immediately at len == 4.
        let inbox = Arc::new(IslandInbox::new());
        inbox.push(make_submit("s0")).unwrap();
        let producer_inbox = Arc::clone(&inbox);
        let producer = thread::spawn(move || {
            for i in 1..4 {
                thread::sleep(Duration::from_millis(1));
                producer_inbox.push(make_submit(&format!("s{i}"))).unwrap();
            }
        });
        let start = Instant::now();
        {
            let mut guard = inbox.mu.lock();
            inbox.coalesce_after_idle(&mut guard, 4, Duration::from_millis(200));
            assert_eq!(guard.commands.len(), 4);
        }
        let elapsed = start.elapsed();
        producer.join().unwrap();
        assert!(
            elapsed < Duration::from_millis(150),
            "coalesce should wake on full batch instead of waiting full 200 ms (got {elapsed:?})"
        );

        // 2. Wakes immediately when an urgent Abort arrives during the coalesce window.
        let inbox_abort = Arc::new(IslandInbox::new());
        inbox_abort.push(make_submit("a0")).unwrap();
        let p_abort = Arc::clone(&inbox_abort);
        let abort_thread = thread::spawn(move || {
            thread::sleep(Duration::from_millis(2));
            p_abort
                .push(IslandCommand::Abort {
                    request_id: "a0".to_string(),
                })
                .unwrap();
        });
        let abort_start = Instant::now();
        {
            let mut guard = inbox_abort.mu.lock();
            inbox_abort.coalesce_after_idle(&mut guard, 4, Duration::from_millis(200));
            assert_eq!(guard.commands.len(), 2);
        }
        let abort_elapsed = abort_start.elapsed();
        abort_thread.join().unwrap();
        assert!(
            abort_elapsed < Duration::from_millis(150),
            "coalesce should wake immediately on Abort (got {abort_elapsed:?})"
        );

        // 3. Zero window or leading Abort skips waiting immediately.
        let inbox_imm = IslandInbox::new();
        inbox_imm.push(make_submit("z0")).unwrap();
        {
            let mut guard = inbox_imm.mu.lock();
            inbox_imm.coalesce_after_idle(&mut guard, 4, Duration::ZERO);
            assert_eq!(guard.commands.len(), 1);
            guard.commands.clear();
            guard.commands.push_back(IslandCommand::Abort {
                request_id: "z1".to_string(),
            });
            inbox_imm.coalesce_after_idle(&mut guard, 4, Duration::from_millis(200));
            assert_eq!(guard.commands.len(), 1);
        }

        // 4. Single arrival waits for deadline and returns cleanly with len == 1.
        let inbox_single = IslandInbox::new();
        inbox_single.push(make_submit("solo")).unwrap();
        let solo_start = Instant::now();
        {
            let mut guard = inbox_single.mu.lock();
            inbox_single.coalesce_after_idle(&mut guard, 4, Duration::from_millis(5));
            assert_eq!(guard.commands.len(), 1);
        }
        assert!(solo_start.elapsed() >= Duration::from_millis(4));
    }

    #[test]
    fn resolve_prefix_caching_and_leaf_idle_defaults_and_overrides() {
        // Default prefix caching is ON; only explicit 0/false/off/no disables it.
        assert!(resolve_prefix_caching_enabled_from_str(None));
        assert!(resolve_prefix_caching_enabled_from_str(Some("1")));
        assert!(resolve_prefix_caching_enabled_from_str(Some("true")));
        assert!(!resolve_prefix_caching_enabled_from_str(Some("0")));
        assert!(!resolve_prefix_caching_enabled_from_str(Some("false")));
        assert!(!resolve_prefix_caching_enabled_from_str(Some("OFF")));
        assert!(!resolve_prefix_caching_enabled_from_str(Some(" no ")));

        // Leaf idle protection defaults to DEFAULT_LEAF_IDLE_SECONDS (60.0s).
        assert_eq!(
            resolve_leaf_idle_seconds_from_str(None),
            Some(DEFAULT_LEAF_IDLE_SECONDS)
        );
        assert_eq!(resolve_leaf_idle_seconds_from_str(Some("120")), Some(120.0));
        assert_eq!(resolve_leaf_idle_seconds_from_str(Some("0")), Some(0.0));
        assert_eq!(resolve_leaf_idle_seconds_from_str(Some("none")), None);
        assert_eq!(resolve_leaf_idle_seconds_from_str(Some("off")), None);
        assert_eq!(
            resolve_leaf_idle_seconds_from_str(Some("bad")),
            Some(DEFAULT_LEAF_IDLE_SECONDS)
        );

        // Pool 3 checkpoint gating defaults to `use_real_weights`.
        assert!(resolve_require_pool3_checkpoint_from_str(None, true));
        assert!(!resolve_require_pool3_checkpoint_from_str(None, false));
        assert!(resolve_require_pool3_checkpoint_from_str(Some("1"), false));
        assert!(!resolve_require_pool3_checkpoint_from_str(Some("0"), true));

        // External Pool 3 readiness defaults to `true` on real weights & mock (Contract C-R2.3),
        // and only disables on explicit `0/false/off/no`.
        assert!(resolve_external_pool3_ready_from_str(None, true));
        assert!(resolve_external_pool3_ready_from_str(None, false));
        assert!(resolve_external_pool3_ready_from_str(Some("1"), true));
        assert!(!resolve_external_pool3_ready_from_str(Some("0"), true));
        assert!(!resolve_external_pool3_ready_from_str(Some("false"), true));
        assert!(!resolve_external_pool3_ready_from_str(Some("off"), false));

        // Real-weight dispatch gate must accept ALL 4 production `(ModelArch, QuantScheme)` pairs!
        assert!(is_supported_real_model(
            ModelArch::Qwen4Moe35BA3B,
            QuantScheme::Nvfp4Mixed
        ));
        assert!(is_supported_real_model(
            ModelArch::Qwen4Moe35BA3B,
            QuantScheme::Fp8
        ));
        assert!(is_supported_real_model(
            ModelArch::Qwen38Dense27B,
            QuantScheme::Fp8
        ));
        assert!(is_supported_real_model(
            ModelArch::Qwen38Dense27B,
            QuantScheme::Nvfp4Mixed
        ));
    }

    #[test]
    fn real_weights_kv_plan_enables_pool3_ckpt_slots_and_cpu_offload_bytes() {
        let mut cfg = Sm75Config {
            arch: ModelArch::Qwen4Moe35BA3B,
            max_num_seqs: 4,
            cpu_kv_offload_gib: 16.0,
            ..Default::default()
        };
        cfg.normalize_and_validate().unwrap();
        let plan = build_real_weights_kv_plan(&cfg, 2048, 0);
        assert_eq!(plan.page_size, DEFAULT_PAGE_SIZE);
        assert_eq!(plan.stats.page_size, DEFAULT_PAGE_SIZE * plan.dcp_size);
        assert_eq!(
            plan.stats.total_gpu_kv_tokens,
            plan.stats.total_blocks * (plan.stats.page_size as u64)
        );
        assert_eq!(plan.pool3_seq_slots, 4);
        assert_eq!(plan.pool3_ckpt_slots, 16);
        assert_eq!(plan.pool4_ple_slots, 20);
        assert_eq!(
            plan.stats.cpu_kv_bytes,
            16u64 * 1024 * 1024 * 1024
        );

        // Qwen3.8-27B caps Pool 3 ckpt slots to 8 (matching DEFAULT_QWEN38_POOL3_MAX_SLOTS = 8),
        // and Qwen4 caps at 16 even when max_num_seqs = 8!
        let mut cfg_q38 = Sm75Config {
            arch: ModelArch::Qwen38Dense27B,
            quant: QuantScheme::Fp8,
            max_num_seqs: 8,
            ..Default::default()
        };
        cfg_q38.normalize_and_validate().unwrap();
        let plan_q38 = build_real_weights_kv_plan(&cfg_q38, 2048, 0);
        assert_eq!(plan_q38.pool3_ckpt_slots, 8);

        let mut cfg_q4_8 = Sm75Config {
            arch: ModelArch::Qwen4Moe35BA3B,
            max_num_seqs: 8,
            ..Default::default()
        };
        cfg_q4_8.normalize_and_validate().unwrap();
        let plan_q4_8 = build_real_weights_kv_plan(&cfg_q4_8, 2048, 0);
        assert_eq!(plan_q4_8.pool3_ckpt_slots, 16);
    }

    #[tokio::test]
    async fn engine_island_cross_request_prefix_reuse_hits_cached_tokens_without_salt() {
        let rt = CudaRuntime::new_mock(4, sm75_cuda::DEFAULT_MOCK_T10_MEM_BYTES);
        let mut cfg = Sm75Config {
            arch: ModelArch::Qwen4Moe35BA3B,
            quant: QuantScheme::Nvfp4Mixed,
            max_num_seqs: 4,
            spec_mode: SpecMode::Off,
            topology: sm75_core::ParallelTopology::auto_for_gpus(
                4,
                ModelArch::Qwen4Moe35BA3B,
                false,
            ),
            ..Default::default()
        };
        cfg.normalize_and_validate().unwrap();
        let metrics = Arc::new(EngineMetrics::default());
        let island = EngineIsland::start(
            0,
            cfg,
            vec![0, 1, 2, 3],
            rt,
            None,
            None,
            None,
            Arc::clone(&metrics),
            false,
            None,
        )
        .unwrap();
        assert!(island.prefix_caching_enabled());
        assert!(island.external_pool3_ready());
        let hook_hits = Arc::new(AtomicU64::new(0));
        let hook_hits_cb = Arc::clone(&hook_hits);
        island.set_execution_plan_hook(Some(Arc::new(move |stage, plan| {
            if stage == ExecutionPlanStage::PreForward && !plan.pool3_checkpoints.is_empty() {
                hook_hits_cb.fetch_add(1, Ordering::Relaxed);
            }
            Ok(())
        })));

        let shared_prefix: Vec<u32> = (1..=128).collect();
        let mut prompt_1 = shared_prefix.clone();
        prompt_1.extend(1000..1016);
        let mut prompt_2 = shared_prefix;
        prompt_2.extend(2000..2016);
        let prompt_cold: Vec<u32> = (9000..9144).collect();

        let sampling = SamplingParams {
            temperature: 0.0,
            max_tokens: 4,
            ..Default::default()
        };

        // Request 1: cold prefill -> cached_tokens == 0, populates Radix + Pool 3 checkpoints.
        let mut rx1 = island
            .submit_bounded(IncomingRequest {
                request_id: "island-p1".to_string(),
                prompt_token_ids: prompt_1,
                sampling: sampling.clone(),
                mm_block_hashes: Vec::new(),
                vision: None,
                vision_token_positions: Vec::new(),
            })
            .unwrap();
        let mut cached_1 = 0u32;
        while let Some(d) = rx1.recv().await {
            cached_1 = cached_1.max(d.cached_tokens);
            if d.finished {
                break;
            }
        }
        assert_eq!(cached_1, 0);

        // Request 2: shares exact 128-token prefix -> MUST hit Radix (`cached_tokens == 128 > 0`)!
        let mut rx2 = island
            .submit_bounded(IncomingRequest {
                request_id: "island-p2".to_string(),
                prompt_token_ids: prompt_2,
                sampling: sampling.clone(),
                mm_block_hashes: Vec::new(),
                vision: None,
                vision_token_positions: Vec::new(),
            })
            .unwrap();
        let mut cached_2 = 0u32;
        while let Some(d) = rx2.recv().await {
            cached_2 = cached_2.max(d.cached_tokens);
            if d.finished {
                break;
            }
        }
        assert_eq!(cached_2, 128, "same-prefix request must report cached_tokens > 0");
        let island_kv = island.kv_stats();
        assert_eq!(island_kv.page_size, DEFAULT_PAGE_SIZE * 2);
        assert_eq!(
            island_kv.total_gpu_kv_tokens,
            island_kv.total_blocks * (island_kv.page_size as u64)
        );
        assert!(island_kv.prefix_hit_tokens >= 128);
        assert!(!island.last_execution_plan().is_empty());

        // Request 3: distinct prompt (cold prefill, like bench_512_to_131k.py) -> cached_tokens == 0!
        let mut rx3 = island
            .submit_bounded(IncomingRequest {
                request_id: "island-cold".to_string(),
                prompt_token_ids: prompt_cold,
                sampling,
                mm_block_hashes: Vec::new(),
                vision: None,
                vision_token_positions: Vec::new(),
            })
            .unwrap();
        let mut cached_3 = 0u32;
        while let Some(d) = rx3.recv().await {
            cached_3 = cached_3.max(d.cached_tokens);
            if d.finished {
                break;
            }
        }
        assert_eq!(cached_3, 0, "unrelated cold prompt must not spuriously hit prefix cache");

        let drained_plans = island.drain_execution_plans();
        assert!(
            drained_plans
                .iter()
                .any(|(stage, p)| *stage == ExecutionPlanStage::PreForward
                    && p.pool3_checkpoints
                        .iter()
                        .any(|op| matches!(op, sm75_kvcache::Pool3CheckpointOp::Save { .. }))),
            "PreForward ExecutionPlan queue must expose pre-planned Pool3CheckpointOp::Save"
        );
        assert!(
            drained_plans
                .iter()
                .any(|(stage, p)| *stage == ExecutionPlanStage::PreForward
                    && p.pool3_checkpoints
                        .iter()
                        .any(|op| matches!(op, sm75_kvcache::Pool3CheckpointOp::Restore { .. }))),
            "PreForward ExecutionPlan queue must expose Pool3CheckpointOp::Restore on prefix hit"
        );

        assert!(
            hook_hits.load(Ordering::Relaxed) >= 2,
            "ExecutionPlanHook must receive PreForward Pool 3 Save & Restore callbacks"
        );
        island.shutdown();
    }

    #[test]
    fn sync_router_telemetry_and_notify_finished_use_fixed_lock_order() {
        let router = Arc::new(Mutex::new(DpIslandRouter::dp2_default()));
        let request_routing = Arc::new(Mutex::new(HashMap::new()));
        let hooks = Some(IslandRouterHooks {
            router: Arc::clone(&router),
            request_routing: Arc::clone(&request_routing),
        });
        {
            let mut rr = request_routing.lock();
            rr.insert("req-1".to_string(), (0, 256));
            rr.insert("req-2".to_string(), (0, 128));
            rr.insert("req-3".to_string(), (1, 512));
        }
        let stats = KvPoolStats {
            total_blocks: 100,
            used_blocks: 25,
            ..Default::default()
        };
        sync_router_telemetry(&hooks, 0, &stats);
        let snap1 = router.lock().snapshot();
        assert_eq!(snap1.islands[0].active_requests, 2);
        assert_eq!(snap1.islands[0].queued_tokens, 384);
        assert!((snap1.islands[0].kv_usage_ratio - 0.25).abs() < 1e-6);

        notify_router_finished(&hooks, 0, "req-1", 256);
        sync_router_telemetry(&hooks, 0, &stats);
        let snap2 = router.lock().snapshot();
        assert_eq!(snap2.islands[0].active_requests, 1);
        assert_eq!(snap2.islands[0].queued_tokens, 128);
        assert!(!request_routing.lock().contains_key("req-1"));
    }

    #[test]
    fn contract_c_r2_3_translators_filter_save_and_align_dma_bytes() {
        let worker_total_bytes = 4 * 102_400; // TP4 * 100 KiB/rank
        let transfers = vec![
            KvBlockTransferOp {
                direction: KvTransferDirection::GpuToCpu,
                block_hash: 0xAA,
                gpu_block_id: 3,
                cpu_slot_idx: 0,
                host_ptr_addr: 0x1000,
                byte_len: 245_760,
                stream_idx: 0,
                data_copied: false,
            },
            KvBlockTransferOp {
                direction: KvTransferDirection::CpuToGpu,
                block_hash: 0xBB,
                gpu_block_id: 4,
                cpu_slot_idx: 1,
                host_ptr_addr: 0x2000,
                byte_len: worker_total_bytes,
                stream_idx: 1,
                data_copied: false,
            },
            // Already copied by manager (must be skipped!)
            KvBlockTransferOp {
                direction: KvTransferDirection::CpuToGpu,
                block_hash: 0xCC,
                gpu_block_id: 5,
                cpu_slot_idx: 2,
                host_ptr_addr: 0x3000,
                byte_len: worker_total_bytes,
                stream_idx: 2,
                data_copied: true,
            },
            // Null host pointer (must be skipped!)
            KvBlockTransferOp {
                direction: KvTransferDirection::GpuToCpu,
                block_hash: 0xDD,
                gpu_block_id: 6,
                cpu_slot_idx: 3,
                host_ptr_addr: 0,
                byte_len: worker_total_bytes,
                stream_idx: 0,
                data_copied: false,
            },
        ];
        let dma_ops = collect_external_kv_dma_ops(&transfers, worker_total_bytes);
        assert_eq!(dma_ops.len(), 2);
        assert_eq!(dma_ops[0].direction, KvDmaDirection::GpuToCpu);
        assert_eq!(dma_ops[0].gpu_block_id, 3);
        assert_eq!(dma_ops[0].byte_len, worker_total_bytes);
        assert_eq!(dma_ops[1].direction, KvDmaDirection::CpuToGpu);
        assert_eq!(dma_ops[1].gpu_block_id, 4);
        assert_eq!(dma_ops[1].byte_len, worker_total_bytes);

        let pool3_ops = vec![
            Pool3CheckpointOp::Evict {
                block_hash: 1,
                ckpt_slot: 0,
            },
            Pool3CheckpointOp::Restore {
                seq_id: 0,
                block_hash: 2,
                gdn_state_slot: -1, // Host -> GPU ckpt_slot restore (`from_host_payload == true`)
                ple_state_slot: -1,
                ckpt_slot: 1,
                token_offset: 128,
                gdn_layer_indices: vec![0],
                ple_layer_indices: vec![1],
                from_host_payload: true,
            },
            Pool3CheckpointOp::Restore {
                seq_id: 7,
                block_hash: 2,
                gdn_state_slot: 2,
                ple_state_slot: 2,
                ckpt_slot: 1,
                token_offset: 128,
                gdn_layer_indices: vec![0],
                ple_layer_indices: vec![1],
                from_host_payload: false,
            },
            // Save binds `block_hash` for `forward_step` capture AFTER Evict & Restore!
            Pool3CheckpointOp::Save {
                seq_id: 8,
                block_hash: 3,
                gdn_state_slot: 1,
                ple_state_slot: 1,
                ckpt_slot: 2,
                token_offset: 128,
                gdn_layer_indices: vec![0],
                ple_layer_indices: vec![1],
            },
        ];
        let expected_pre = vec![
            Pool3OpKind::Evict {
                ckpt_slot: 0,
                block_hash: 1,
            },
            Pool3OpKind::Restore {
                seq_id: 0,
                gdn_state_slot: -1,
                ple_state_slot: -1,
                ckpt_slot: 1,
                token_offset: 128,
                block_hash: 2,
                from_host_payload: true,
            },
            Pool3OpKind::Restore {
                seq_id: 7,
                gdn_state_slot: 2,
                ple_state_slot: 2,
                ckpt_slot: 1,
                token_offset: 128,
                block_hash: 2,
                from_host_payload: false,
            },
            Pool3OpKind::Save {
                seq_id: 8,
                gdn_state_slot: 1,
                ple_state_slot: 1,
                ckpt_slot: 2,
                token_offset: 128,
                block_hash: 3,
            },
        ];
        let pre = collect_pre_forward_pool3_ops(&pool3_ops);
        assert_eq!(pre, expected_pre);
        let post = collect_post_commit_pool3_evict_ops(&pool3_ops);
        assert_eq!(
            post,
            vec![Pool3OpKind::Evict {
                ckpt_slot: 0,
                block_hash: 1,
            }]
        );

        // Even when input slice is reversed [Save, Restore, HostRestore, Evict], PreForward MUST
        // strictly order Evict -> Restore -> Save!
        let reversed = vec![
            pool3_ops[3].clone(),
            pool3_ops[1].clone(),
            pool3_ops[2].clone(),
            pool3_ops[0].clone(),
        ];
        let pre_rev = collect_pre_forward_pool3_ops(&reversed);
        assert_eq!(pre_rev, expected_pre);
    }

    #[test]
    fn post_trim_spec_accounting_trims_accepted_on_eos_and_max_tokens() {
        // Untruncated spec step: K=4, 4 accepted + 1 bonus = 5 delivered.
        let full = compute_post_trim_spec_accounting(4, 4, 5, 5);
        assert_eq!(full.proposed, 4);
        assert_eq!(full.accepted, 4);
        assert_eq!(full.delivered, 5);
        assert_eq!(full.verified, 4);

        // Partial accept: K=4, 2 accepted + 1 bonus = 3 delivered.
        let partial = compute_post_trim_spec_accounting(4, 2, 3, 3);
        assert_eq!(partial.accepted, 2);
        assert_eq!(partial.delivered, 3);

        // Trimmed at 2nd token by EOS/max_tokens: output order is [draft_0, draft_1, ..., bonus].
        let trim2 = compute_post_trim_spec_accounting(4, 4, 5, 2);
        assert_eq!(trim2.proposed, 4);
        assert_eq!(trim2.accepted, 2);
        assert_eq!(trim2.delivered, 2);
        assert_eq!(trim2.verified, 4);

        // Trimmed at 1st token: 1 accepted draft survived trim (bonus is at the tail).
        let trim1 = compute_post_trim_spec_accounting(4, 4, 5, 1);
        assert_eq!(trim1.accepted, 1);
        assert_eq!(trim1.delivered, 1);

        // Zero drafts accepted: delivered bonus token yields 0 accepted drafts.
        let zero_acc = compute_post_trim_spec_accounting(4, 0, 1, 1);
        assert_eq!(zero_acc.accepted, 0);
        assert_eq!(zero_acc.delivered, 1);

        // No-bonus case (raw_emitted == raw_accepted == 4, delivered == 3).
        let no_bonus = compute_post_trim_spec_accounting(4, 4, 4, 3);
        assert_eq!(no_bonus.accepted, 3);
        assert_eq!(no_bonus.delivered, 3);
    }

    #[test]
    fn step_grammar_hook_zero_overhead_and_applies_controller_bitmask() {
        struct FixedMaskGrammar {
            vocab: usize,
            mask: Option<Arc<[u32]>>,
            accepted: Vec<u32>,
            stop_on: Option<u32>,
            finished: bool,
        }
        impl crate::engine::TokenGrammarController for FixedMaskGrammar {
            fn vocab_size(&self) -> usize {
                self.vocab
            }
            fn next_token_mask(&mut self) -> Result<Option<Arc<[u32]>>> {
                Ok(self.mask.clone())
            }
            fn accept_token(&mut self, token_id: u32) -> Result<bool> {
                self.accepted.push(token_id);
                if self.stop_on == Some(token_id) {
                    self.finished = true;
                    return Ok(true);
                }
                Ok(false)
            }
            fn is_finished(&self) -> bool {
                self.finished
            }
        }

        let (tx, _rx) = mpsc::unbounded_channel();
        let mut active: HashMap<SeqId, ActiveReqMeta> = HashMap::new();
        active.insert(
            1,
            ActiveReqMeta {
                request_id: "r1".to_string(),
                prompt_len: 4,
                num_computed_tokens: 4,
                prompt_counted: true,
                prefill_done: true,
                last_token: 1,
                total_tokens_est: 5,
                committed_slot_idx: 0,
                pending_drafts: Vec::new(),
                swa_ring_slot: None,
                sampling: SamplingParams::default(),
                grammar: None,
                ssd_prompt_tokens: None,
                ssd_mm_block_hashes: Vec::new(),
                ssd_vision_token_positions: Vec::new(),
                ssd_tokens_per_image: Vec::new(),
                ssd_last_exported_len: 0,
                deferred_ssd_export: None,
                tx: DeltaSender::Unbounded(tx.clone()),
                submitted_at: Instant::now(),
                first_token_at: None,
                last_token_at: None,
            },
        );
        let plan = StepPlan {
            step_id: 1,
            sequences: vec![SequenceStep {
                seq_id: 1,
                token_ids: vec![1],
                context_len: 5,
                is_prefill: false,
                is_final_prefill_chunk: true,
                ..Default::default()
            }],
            total_tokens: 1,
            is_pure_decode: true,
            spec_k: 0,
            vision: None,
        };
        let (none_hook, errs0) = build_step_grammar_hook(&plan, &mut active);
        assert!(none_hook.is_none());
        assert!(errs0.is_empty());

        // Attach grammar allowing only token IDs 2 and 5 -> logits[0..8] masked cleanly.
        let allow: Arc<[u32]> = Arc::from(vec![(1u32 << 2) | (1u32 << 5)]);
        if let Some(meta) = active.get_mut(&1) {
            meta.grammar = Some(Box::new(FixedMaskGrammar {
                vocab: 8,
                mask: Some(allow),
                accepted: Vec::new(),
                stop_on: Some(5),
                finished: false,
            }));
        }
        let (some_hook, errs1) = build_step_grammar_hook(&plan, &mut active);
        assert!(errs1.is_empty());
        let hook = some_hook.expect("expected active GrammarMaskHook");
        let mut logits = vec![1.5f32; 8];
        assert_eq!(hook.apply_to_logits(0, &mut logits), 6);
        assert_eq!(logits[2], 1.5);
        assert_eq!(logits[5], 1.5);
        assert_eq!(logits[0], f32::NEG_INFINITY);
        drop(tx);
    }

    #[test]
    fn replica_group_offload_stores_init_and_batched_dma_for_dcp1() {
        let rt = CudaRuntime::new_mock(4, sm75_cuda::DEFAULT_MOCK_T10_MEM_BYTES);
        let mut cfg = Sm75Config {
            arch: ModelArch::Qwen4Moe35BA3B,
            quant: QuantScheme::Nvfp4Mixed,
            kv_dtype: sm75_core::KvCacheDType::Fp8,
            cpu_kv_offload_gib: 1.0,
            topology: sm75_core::ParallelTopology {
                tp: 4,
                ep: 4,
                dcp: 1,
                dp: 1,
            },
            ..Default::default()
        };
        cfg.normalize_and_validate().unwrap();
        let layout = KvPoolLayout::compute(&cfg, DEFAULT_PAGE_SIZE);
        let slot_bytes = (layout.decoupled_page_bytes as usize).max(1024);
        let stores = init_replica_group_offload_stores(&cfg, &rt, slot_bytes)
            .expect("DCP==1 with kv_heads < tp must construct replica-group offload stores");
        assert_eq!(stores.len(), 4);
        assert!(stores[0].0.dedup_active);
        assert!(stores[0].0.is_leader && !stores[1].0.is_leader);
        assert!(Arc::ptr_eq(&stores[0].1, &stores[1].1));
        assert!(resolve_premix_l2_enabled_from_str(None));
        assert!(!resolve_premix_l2_enabled_from_str(Some("0")));
    }

    #[test]
    fn sync_router_telemetry_counts_only_remaining_unprefilled_tokens() {
        let router = Arc::new(Mutex::new(DpIslandRouter::dp2_default()));
        let request_routing = Arc::new(Mutex::new(HashMap::new()));
        let hooks = Some(IslandRouterHooks {
            router: Arc::clone(&router),
            request_routing: Arc::clone(&request_routing),
        });
        let (tx, _rx) = mpsc::unbounded_channel();
        let mut active: HashMap<SeqId, ActiveReqMeta> = HashMap::new();
        let mut req_to_seq: HashMap<RequestId, SeqId> = HashMap::new();
        let make_meta = |id: &str, prompt_len: u32, computed: u32, prefill_done: bool| ActiveReqMeta {
            request_id: id.to_string(),
            prompt_len,
            num_computed_tokens: computed,
            prompt_counted: prefill_done,
            prefill_done,
            last_token: 1,
            total_tokens_est: prompt_len,
            committed_slot_idx: 0,
            pending_drafts: Vec::new(),
            swa_ring_slot: None,
            sampling: SamplingParams::default(),
            grammar: None,
            ssd_prompt_tokens: None,
            ssd_mm_block_hashes: Vec::new(),
            ssd_vision_token_positions: Vec::new(),
            ssd_tokens_per_image: Vec::new(),
            ssd_last_exported_len: 0,
            deferred_ssd_export: None,
            tx: DeltaSender::Unbounded(tx.clone()),
            submitted_at: Instant::now(),
            first_token_at: None,
            last_token_at: None,
        };

        // r-decode: finished 64K prefill -> MUST contribute 0 queued_tokens!
        active.insert(1, make_meta("r-decode", 65_536, 65_536, true));
        req_to_seq.insert("r-decode".to_string(), 1);
        // r-chunk: 1000 / 4096 prefilled -> MUST contribute 3096 queued_tokens!
        active.insert(2, make_meta("r-chunk", 4_096, 1_000, false));
        req_to_seq.insert("r-chunk".to_string(), 2);
        // r-inbox: still pending in request_routing -> MUST contribute full 512 prompt_toks!
        {
            let mut rr = request_routing.lock();
            rr.insert("r-decode".to_string(), (0, 65_536));
            rr.insert("r-chunk".to_string(), (0, 4_096));
            rr.insert("r-inbox".to_string(), (0, 512));
        }

        let stats = KvPoolStats {
            total_blocks: 100,
            used_blocks: 20,
            ..Default::default()
        };
        sync_router_telemetry_with_active(&hooks, 0, &stats, &active, &req_to_seq);
        let snap = router.lock().snapshot();
        assert_eq!(snap.islands[0].active_requests, 3);
        assert_eq!(snap.islands[0].queued_tokens, 3_096 + 512);
    }

    #[test]
    fn muse_glimmer_island_swa_ring_lifecycle_and_l2_disabled() {
        assert_eq!(resolve_l2_max_slots(false, ModelArch::MuseGlimmer15_30B), None);
        assert_eq!(resolve_l2_max_slots(true, ModelArch::MuseGlimmer15_30B), None);

        let mut cfg = Sm75Config {
            arch: ModelArch::MuseGlimmer15_30B,
            quant: QuantScheme::Nvfp4Mixed,
            kv_dtype: sm75_core::KvCacheDType::Fp8,
            max_num_seqs: 2,
            max_model_len: 1_048_576,
            topology: sm75_core::ParallelTopology::auto_for_gpus(
                4,
                ModelArch::MuseGlimmer15_30B,
                false,
            ),
            ..Default::default()
        };
        cfg.normalize_and_validate().unwrap();
        let plan = build_real_weights_kv_plan(&cfg, 65_536, 0);
        assert_eq!(plan.pool1a_swa_seq_slots, 2);
        assert_eq!(
            plan.pool1a_swa_bytes_per_rank,
            2 * 39 * (sm75_core::MUSE_SWA_RING_CAP as u64) * 2 * 128 * 2
        );
        assert_eq!(plan.pool3_seq_slots, 0);
        assert_eq!(plan.pool3_ckpt_slots, 0);
        assert_eq!(plan.pool4_ple_slots, 0);

        let mut kv = KvCacheManager::new(plan, None);
        let metrics = EngineMetrics::default();
        let (tx, _rx) = mpsc::unbounded_channel();
        let mut active: HashMap<SeqId, ActiveReqMeta> = HashMap::new();
        active.insert(
            7,
            ActiveReqMeta {
                request_id: "muse-swa".to_string(),
                prompt_len: 64,
                num_computed_tokens: 0,
                prompt_counted: false,
                prefill_done: false,
                last_token: 1,
                total_tokens_est: 64,
                committed_slot_idx: 0,
                pending_drafts: Vec::new(),
                swa_ring_slot: None,
                sampling: SamplingParams::default(),
                grammar: None,
                ssd_prompt_tokens: None,
                ssd_mm_block_hashes: Vec::new(),
                ssd_vision_token_positions: Vec::new(),
                ssd_tokens_per_image: Vec::new(),
                ssd_last_exported_len: 0,
                deferred_ssd_export: None,
                tx: DeltaSender::Unbounded(tx),
                submitted_at: Instant::now(),
                first_token_at: None,
                last_token_at: None,
            },
        );

        let mut prefill_step = StepPlan {
            step_id: 1,
            sequences: vec![SequenceStep {
                seq_id: 7,
                token_ids: vec![1u32; 64],
                context_len: 64,
                is_prefill: true,
                is_final_prefill_chunk: true,
                ..Default::default()
            }],
            total_tokens: 64,
            is_pure_decode: false,
            spec_k: 0,
            vision: None,
        };
        alloc_and_advance_swa_ring_for_plan(&mut kv, &mut prefill_step, &mut active).unwrap();
        let slot = active[&7].swa_ring_slot.unwrap();
        assert_eq!(prefill_step.sequences[0].swa_ring_slot, slot);
        assert_eq!(kv.swa_ring_pos(slot), Some(64));

        // DFlash-2 verify step: 1 anchor + 7 drafts = 8 advanced, 3 accepted -> rollback 4!
        let mut spec_step = StepPlan {
            step_id: 2,
            sequences: vec![SequenceStep {
                seq_id: 7,
                token_ids: vec![2u32; 8],
                context_len: 72,
                is_prefill: false,
                is_final_prefill_chunk: true,
                draft_tokens: vec![3u32; 7],
                ..Default::default()
            }],
            total_tokens: 8,
            is_pure_decode: true,
            spec_k: 7,
            vision: None,
        };
        alloc_and_advance_swa_ring_for_plan(&mut kv, &mut spec_step, &mut active).unwrap();
        assert_eq!(spec_step.sequences[0].swa_ring_slot, slot);
        assert_eq!(kv.swa_ring_pos(slot), Some(72));
        rollback_swa_ring_for_rejected_drafts(&mut kv, &metrics, 0, &active[&7], 7, 3);
        assert_eq!(kv.swa_ring_pos(slot), Some(68));
        assert_eq!(metrics.swa_ring_metrics().4, 4);

        sync_swa_ring_metrics(&kv, &metrics, 0);
        assert_eq!(metrics.swa_ring_metrics().0, 2);
        assert_eq!(metrics.swa_ring_metrics().1, 1);

        if let Some(mut meta) = active.remove(&7) {
            free_swa_ring_slot_for_meta(&mut kv, &mut meta);
        }
        assert_eq!(kv.allocator().free_swa_ring_slot_count(), 2);
    }

    #[test]
    fn ssd_v5_keys_are_64_char_lowercase_hex_sha256() {
        let cfg = Sm75Config::default();
        let id = ssd_v5_identity_key(&cfg);
        assert_eq!(id.len(), 64);
        assert!(id.chars().all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase()));

        let k_short = ssd_v5_checkpoint_key(&id, &[1, 2, 3, 4]);
        let k_long = ssd_v5_checkpoint_key(&id, &[1, 2, 3, 4, 5]);
        assert_eq!(k_short.len(), 64);
        assert_eq!(k_long.len(), 64);
        assert!(k_short.chars().all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase()));
        assert!(k_long.chars().all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase()));
        assert_ne!(k_short, k_long);
        assert_eq!(k_short, ssd_v5_checkpoint_key(&id, &[1, 2, 3, 4]));

        // Pool-2 INT8 coexistence: FP16 keeps legacy identity key, Qwen4 INT8 gets disjoint key,
        // non-Qwen4 architectures ignore qsa_indexer_dtype.
        let mut cfg_i8 = cfg.clone();
        cfg_i8.qsa_indexer_dtype = sm75_core::config::QsaIndexerDType::Int8;
        let id_i8 = ssd_v5_identity_key(&cfg_i8);
        assert_eq!(id_i8.len(), 64);
        assert_ne!(id, id_i8);

        let q38_fp16 = Sm75Config {
            arch: ModelArch::Qwen38Dense27B,
            ..Default::default()
        };
        let mut q38_i8 = q38_fp16.clone();
        q38_i8.qsa_indexer_dtype = sm75_core::config::QsaIndexerDType::Int8;
        assert_eq!(ssd_v5_identity_key(&q38_fp16), ssd_v5_identity_key(&q38_i8));

        // PR #48: DP=1 and DP=2 MUST produce the exact same identity key (cross-DP L2/L3 sharing)!
        let mut cfg_dp2 = cfg.clone();
        cfg_dp2.topology.dp = 2;
        assert_eq!(ssd_v5_identity_key(&cfg), ssd_v5_identity_key(&cfg_dp2));

        // PR #53: mandatory restore detection refuses swallowing CapacityUnavailable.
        let mut plan_restore = ExecutionPlan::default();
        assert!(!execution_plan_has_mandatory_restore(&plan_restore));
        plan_restore.pool3_checkpoints.push(Pool3CheckpointOp::Restore {
            seq_id: 1,
            block_hash: 77,
            gdn_state_slot: 0,
            ple_state_slot: 0,
            ckpt_slot: 0,
            token_offset: 64,
            gdn_layer_indices: vec![0],
            ple_layer_indices: vec![],
            from_host_payload: false,
        });
        assert!(execution_plan_has_mandatory_restore(&plan_restore));
    }

    #[test]
    fn ssd_v5_checkpoint_key_with_mm_prevents_cross_image_poisoning_and_keeps_text_compat() {
        let cfg = Sm75Config {
            arch: ModelArch::MuseGlimmer15_30B,
            ..Default::default()
        };
        let id = ssd_v5_identity_key(&cfg);
        let prefix: Vec<u32> = (1..=64).collect();
        let img_a = [0xAAu8; 32];
        let img_b = [0xBBu8; 32];
        let vis_pos: Vec<u32> = (16..32).collect();
        let tpi = [16u32];

        // Text-only requests MUST remain bit-for-bit identical to `ssd_v5_checkpoint_key`.
        let k_text = ssd_v5_checkpoint_key(&id, &prefix);
        let k_text_mm_empty = ssd_v5_checkpoint_key_with_mm(&id, &prefix, &[], &[], &[]);
        assert_eq!(k_text, k_text_mm_empty);

        // Bug B: Identical text tokens with DIFFERENT images MUST produce distinct keys!
        let k_img_a = ssd_v5_checkpoint_key_with_mm(&id, &prefix, &[img_a], &vis_pos, &tpi);
        let k_img_b = ssd_v5_checkpoint_key_with_mm(&id, &prefix, &[img_b], &vis_pos, &tpi);
        assert_ne!(k_img_a, k_img_b);
        assert_ne!(k_img_a, k_text);
        assert_ne!(k_img_b, k_text);
        assert_eq!(k_img_a.len(), 64);
        assert_eq!(k_img_b.len(), 64);

        // Same image at different vision_token_positions MUST also produce distinct keys.
        let vis_pos_shifted: Vec<u32> = (32..48).collect();
        let k_img_a_shifted =
            ssd_v5_checkpoint_key_with_mm(&id, &prefix, &[img_a], &vis_pos_shifted, &tpi);
        assert_ne!(k_img_a, k_img_a_shifted);

        // Pure-text prefix strictly BEFORE the image (`vis_pos >= prefix_len`) shares text key!
        let k_pre_image = ssd_v5_checkpoint_key_with_mm(&id, &prefix[..16], &[img_a], &vis_pos, &tpi);
        assert_eq!(k_pre_image, ssd_v5_checkpoint_key(&id, &prefix[..16]));
    }

    #[test]
    fn select_ssd_v5_export_candidate_bug_c_exports_exact_2048_prompt() {
        // Bug C: exact `prompt_len == 2048` with `ssd_min_ctx == 2048` MUST export `aligned_end`:
        // `2032` at `logical_ps == 16` (127 blocks) and `2016` at `logical_ps == 32` (63 blocks).
        let seq_ps16 = SequenceStep {
            seq_id: 30,
            token_ids: vec![1u32; 2032],
            context_len: 2032,
            is_prefill: true,
            is_final_prefill_chunk: false,
            block_table: vec![0i32; 127],
            gdn_state_slot: -1,
            swa_ring_slot: 0,
            ckpt_offset: -1,
            ckpt_slot: -1,
            ..Default::default()
        };
        let cand_16 = select_ssd_v5_export_candidate(&seq_ps16, 2048, 0, 16, 2048, 0)
            .expect("exact prompt_len == 2048 must export aligned_end 2032 at ps=16");
        assert_eq!(cand_16.export_len, 2032);
        assert_eq!(cand_16.take_blocks, 127);
        assert_eq!(cand_16.swa_ring_slot, 0);

        let seq_ps32 = SequenceStep {
            seq_id: 31,
            token_ids: vec![1u32; 2016],
            context_len: 2016,
            is_prefill: true,
            is_final_prefill_chunk: false,
            block_table: vec![0i32; 63],
            gdn_state_slot: -1,
            swa_ring_slot: 0,
            ckpt_offset: -1,
            ckpt_slot: -1,
            ..Default::default()
        };
        let cand_32 = select_ssd_v5_export_candidate(&seq_ps32, 2048, 0, 32, 2048, 0)
            .expect("exact prompt_len == 2048 must export aligned_end 2016 at ps=32");
        assert_eq!(cand_32.export_len, 2016);
        assert_eq!(cand_32.take_blocks, 63);

        // Prompt strictly below `ssd_min_ctx` (2047 < 2048) MUST NOT export.
        assert_eq!(
            select_ssd_v5_export_candidate(&seq_ps16, 2047, 0, 16, 2048, 0),
            None
        );
    }

    #[tokio::test]
    async fn muse_mock_island_two_turn_shared_prefix_hits_l1_without_ssd() {
        let rt = CudaRuntime::new_mock(4, sm75_cuda::DEFAULT_MOCK_T10_MEM_BYTES);
        let mut cfg = Sm75Config {
            arch: ModelArch::MuseGlimmer15_30B,
            quant: QuantScheme::Nvfp4Mixed,
            kv_dtype: sm75_core::KvCacheDType::Fp8,
            max_num_seqs: 4,
            spec_mode: SpecMode::Off,
            enable_prefix_caching: true,
            cpu_kv_offload_gib: 0.0,
            topology: sm75_core::ParallelTopology::auto_for_gpus(
                4,
                ModelArch::MuseGlimmer15_30B,
                false,
            ),
            ..Default::default()
        };
        cfg.ssd_cache.ssd_cache_dir = None; // Explicitly disable L3 SSD!
        cfg.normalize_and_validate().unwrap();
        let metrics = Arc::new(EngineMetrics::default());
        let island = EngineIsland::start(
            0,
            cfg,
            vec![0, 1, 2, 3],
            rt,
            None,
            None,
            None,
            Arc::clone(&metrics),
            false,
            None,
        )
        .unwrap();
        assert!(
            island.prefix_caching_enabled(),
            "Muse-Glimmer must enable native L1 Pool 1A SWA prefix caching by default"
        );

        let swa_restore_hits = Arc::new(AtomicU64::new(0));
        let swa_restore_cb = Arc::clone(&swa_restore_hits);
        island.set_execution_plan_hook(Some(Arc::new(move |stage, plan| {
            if stage == ExecutionPlanStage::PreForward
                && plan
                    .swa_checkpoints
                    .iter()
                    .any(|op| matches!(op, SwaCheckpointOp::Restore { .. }))
            {
                swa_restore_cb.fetch_add(1, Ordering::Relaxed);
            }
            Ok(())
        })));

        let shared_prefix: Vec<u32> = (10..138).collect(); // 128 tokens = 8 blocks @ ps=16
        let mut prompt_1 = shared_prefix.clone();
        prompt_1.extend(1000..1016); // 144 tokens -> Trigger A saves SWA ckpt at align_down(143, 16) = 128!
        let mut prompt_2 = shared_prefix;
        prompt_2.extend(2000..2016); // Shares exact 128-token prefix!

        let sampling = SamplingParams {
            temperature: 0.0,
            max_tokens: 4,
            ..Default::default()
        };

        // Turn 1: cold prefill populates Pool 1B Global KV + Pool 1A SWA checkpoint at offset 128.
        let mut rx1 = island
            .submit_bounded(IncomingRequest {
                request_id: "muse-l1-t1".to_string(),
                prompt_token_ids: prompt_1,
                sampling: sampling.clone(),
                mm_block_hashes: Vec::new(),
                vision: None,
                vision_token_positions: Vec::new(),
            })
            .unwrap();
        let mut cached_1 = 0u32;
        while let Some(d) = rx1.recv().await {
            cached_1 = cached_1.max(d.cached_tokens);
            if d.finished {
                break;
            }
        }
        assert_eq!(cached_1, 0);

        // Turn 2: shared 128-token prefix MUST hit L1 GPU SWA + Pool 1B with L3 SSD disabled!
        let mut rx2 = island
            .submit_bounded(IncomingRequest {
                request_id: "muse-l1-t2".to_string(),
                prompt_token_ids: prompt_2,
                sampling,
                mm_block_hashes: Vec::new(),
                vision: None,
                vision_token_positions: Vec::new(),
            })
            .unwrap();
        let mut cached_2 = 0u32;
        while let Some(d) = rx2.recv().await {
            cached_2 = cached_2.max(d.cached_tokens);
            if d.finished {
                break;
            }
        }
        assert_eq!(
            cached_2, 128,
            "Muse Turn 2 must hit exact 128-token L1 SWA+Pool1B prefix cache without L3 SSD"
        );
        assert!(island.kv_stats().prefix_hit_tokens >= 128);
        assert!(
            metrics
                .prompt_tokens_cached_device_total
                .load(Ordering::Relaxed)
                >= 128
        );
        assert!(metrics.prefix_cache_hits_total.load(Ordering::Relaxed) >= 128);
        assert!(
            swa_restore_hits.load(Ordering::Relaxed) >= 1,
            "PreForward must emit SwaCheckpointOp::Restore for Muse Turn 2"
        );
        island.shutdown();
    }

    #[test]
    fn resolve_muse_radix_slots_prefers_typed_config_over_env_and_clamps_to_16() {
        let mut cfg = Sm75Config {
            arch: ModelArch::MuseGlimmer15_30B,
            ..Default::default()
        };
        // Default off when both typed config and env are unset/0.
        assert_eq!(resolve_muse_radix_slots_with_env(&cfg, None), 0);
        assert_eq!(resolve_muse_radix_slots_with_env(&cfg, Some("0")), 0);
        // Env fallback applies ONLY when typed config == 0 (clamped to MAX_MUSE_RADIX_SLOTS=16).
        assert_eq!(resolve_muse_radix_slots_with_env(&cfg, Some("4")), 4);
        assert_eq!(resolve_muse_radix_slots_with_env(&cfg, Some("64")), 16);
        // Typed `config.muse_radix_slots` overrides env!
        cfg.muse_radix_slots = 6;
        assert_eq!(resolve_muse_radix_slots_with_env(&cfg, Some("2")), 6);
        assert_eq!(resolve_muse_radix_slots_with_env(&cfg, None), 6);
    }

    #[test]
    fn detect_host_total_ram_bytes_uses_cgroup_aware_core_hw() {
        let ram = detect_host_total_ram_bytes();
        assert!(ram > 0);
        // Mock/non-real-cuda offload sizing is unaffected by real-CUDA cgroup clamp.
        let capped_mock = cap_offload_bytes_for_cgroup_ram(0, 128 * 1024 * 1024, 1, false);
        assert_eq!(capped_mock, 128 * 1024 * 1024);
    }
}
