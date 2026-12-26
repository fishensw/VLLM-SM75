//! Single-TP-group execution island (`EngineIsland`) coordinating:
//! - Decoupled 4-pool `KvCacheManager` + Radix Prefix Tree + CPU KV offload
//! - `ContinuousBatchScheduler` (chunked prefill + 4-way fairness + preemption)
//! - 1-process N-GPU `WorkerPool` (`BlockingSyncGuard` + `ThreadLocalCudaGraph`)
//! - Optional `SpecDrafter` (`MTP3/4`, `DFlash2-7`, `DSpark-7`) with rollback
//! - Live `EngineMetrics` and async `TokenDelta` streaming channels.

use crate::engine::BoxedTokenGrammar;
use crate::worker::WorkerPool;
use parking_lot::{Condvar, Mutex, RwLock};
use sm75_core::{
    DraftProposal, EngineMetrics, GrammarMaskHook, KvBlockDmaOp, KvDmaDirection, KvPoolKind,
    KvPoolStats, ModelArch, Pool3OpKind, RequestId, Result, SamplingParams, SeqId, SequenceStep,
    Sm75Config, Sm75Error, SpecAccounting, SpecDrafter, SpecMode, StepPlan, TokenDelta,
};
use sm75_cuda::{CudaBackend, CudaRuntime};
use sm75_kvcache::{
    build_replica_group_offload_stores, compute_auto_capacity,
    estimate_available_kv_bytes_per_rank, CpuKvOffloadStore, DiskKvOffloadStore,
    KvBlockTransferOp, KvCacheManager,
    KvCapacityPlan, KvOffloadBatchItem, KvPoolLayout, KvReplicaGroup, KvRestoreBatchItem,
    KvTransferDirection, Pool3CheckpointOp, DEFAULT_LEAF_IDLE_SECONDS, DEFAULT_PAGE_SIZE,
    PLE_RAM_RESERVE_BYTES,
};
use sm75_loader::PinnedEngramTable;
use sm75_models::{
    build_drafter, is_real_safetensors_dir, is_supported_real_model, KvPoolAddrs,
    RealPleDiskTable, Sm75AotLibrary,
};
use sm75_scheduler::{
    ContinuousBatchScheduler, DpIslandRouter, ExecutionPlan, IncomingRequest, SeqStepOutcome,
    StepPhase,
};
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
        tx: DeltaSender,
        submitted_at: Instant,
    },
    Abort {
        request_id: RequestId,
    },
    ExportPrefixToSharedCpu {
        block_hashes: Vec<sm75_kvcache::BlockHash>,
        deadline: Instant,
        done: std_mpsc::Sender<usize>,
    },
    CollectGpuPrefixBlocks {
        block_hashes: Vec<sm75_kvcache::BlockHash>,
        deadline: Instant,
        done: std_mpsc::Sender<(
            Vec<(sm75_kvcache::BlockHash, i32)>,
            Option<(usize, sm75_kvcache::BlockHash, i32, u32)>,
        )>,
    },
    ReserveP2pResources {
        count: usize,
        reserve_pool3: bool,
        deadline: Instant,
        done: std_mpsc::Sender<(Vec<i32>, Option<i32>)>,
    },
    ExecuteP2pCopy {
        peer_layouts: Arc<Vec<Option<sm75_core::KvPoolP2pLayout>>>,
        pairs: Arc<Vec<(i32, i32)>>,
        src_ckpt_slot: Option<i32>,
        dst_ckpt_slot: Option<i32>,
        deadline: Instant,
        done: std_mpsc::Sender<Result<(usize, usize)>>,
    },
    CommitP2pBlocks {
        entries: Vec<(sm75_kvcache::BlockHash, i32)>,
        pool3_ckpt: Option<(usize, sm75_kvcache::BlockHash, i32, u32)>,
        state: Arc<std::sync::atomic::AtomicU8>,
        done: std_mpsc::Sender<()>,
    },
    ReleaseReservedP2pBlocks {
        bids: Vec<i32>,
        pool3_slot: Option<i32>,
    },
    ReleaseP2pSrcPins {
        hashes: Vec<sm75_kvcache::BlockHash>,
        pool3_slot: Option<i32>,
    },
    DrainHotKvToOffload {
        max_blocks: usize,
        deadline: Instant,
        done: std_mpsc::Sender<Result<(usize, usize)>>,
    },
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

fn resolve_idle_coalesce_ms_from_str(env_val: Option<&str>, max_num_seqs: u32) -> u64 {
    if let Some(raw) = env_val {
        if let Ok(ms) = raw.trim().parse::<u64>() {
            return ms;
        }
    }
    if max_num_seqs > 1 {
        10
    } else {
        0
    }
}

/// Resolve the effective idle coalesce window given live scheduler occupancy:
/// - Explicit `SM75_IDLE_COALESCE_MS` always overrides (`0` disables coalescing).
/// - When `max_num_seqs > 1`, defaults to `10 ms` so concurrent `C=4`/`C=8` bursts arriving a few
///   milliseconds apart coalesce into a single lockstep batch instead of staggering Req 0 ahead
///   into interleaved prefill/decode (and `coalesce_after_idle` wakes immediately once full).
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
    #[cfg(target_os = "linux")]
    {
        if let Ok(content) = std::fs::read_to_string("/proc/meminfo") {
            for line in content.lines() {
                if let Some(rest) = line.strip_prefix("MemTotal:") {
                    if let Some(kb_str) = rest.split_whitespace().next() {
                        if let Ok(kb) = kb_str.parse::<u64>() {
                            return kb.saturating_mul(1024);
                        }
                    }
                }
            }
        }
    }
    // Conservative fallback on non-Linux hosts (HostStateSlab stays 0 B pinned at startup).
    64u64 * 1024 * 1024 * 1024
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

pub(crate) type SharedDiskStore = Arc<Mutex<Option<Arc<DiskKvOffloadStore>>>>;
pub(crate) type SharedCpuStore = Arc<Mutex<Option<Arc<CpuKvOffloadStore>>>>;
pub(crate) type SharedPool3Hashes = Arc<Mutex<HashSet<sm75_kvcache::BlockHash>>>;

fn init_cpu_kv_offload_store(
    island_id: usize,
    config: &Sm75Config,
    runtime: &Arc<CudaRuntime>,
    page_bytes: usize,
    shared_disk: Option<&SharedDiskStore>,
    shared_cpu: Option<&SharedCpuStore>,
) -> Option<Arc<CpuKvOffloadStore>> {
    // Fast path: reuse the process-wide shared CPU Tier-2 store across DP islands when layout matches.
    let mut cpu_slot_mismatched = false;
    if let Some(cpu_slot) = shared_cpu {
        let guard = cpu_slot.lock();
        if let Some(ref existing) = *guard {
            if existing.slot_bytes() == page_bytes {
                tracing::info!(
                    island_id,
                    slot_bytes = page_bytes,
                    max_slots = existing.max_slots(),
                    "reusing shared process-wide CpuKvOffloadStore across DP island"
                );
                return Some(Arc::clone(existing));
            }
            cpu_slot_mismatched = true;
            tracing::warn!(
                island_id,
                existing_slot_bytes = existing.slot_bytes(),
                requested_slot_bytes = page_bytes,
                "shared CpuKvOffloadStore slot_bytes mismatch; allocating island-local store"
            );
        }
    }
    let disk_enabled = config
        .disk_kv_offload_dir
        .as_deref()
        .is_some_and(|d| !d.trim().is_empty())
        && config.disk_kv_offload_gib > 0.0
        && config.disk_kv_offload_gib.is_finite();
    if (config.cpu_kv_offload_gib <= 0.0 && !disk_enabled) || page_bytes == 0 {
        return None;
    }
    let dp = config.topology.dp.max(1) as f64;
    let effective_cpu_gib = if config.cpu_kv_offload_gib > 0.0 {
        config.cpu_kv_offload_gib as f64
    } else {
        // When only Tier-3 disk KV offload is requested (`--cpu-kv-offload-gib 0`),
        // keep a compact 256 MiB pinned staging tier so eviction/restore DMA stays unified.
        0.25
    };
    let cpu_bytes = if shared_cpu.is_some() && !cpu_slot_mismatched {
        (effective_cpu_gib * 1024.0 * 1024.0 * 1024.0) as usize
    } else {
        (effective_cpu_gib * 1024.0 * 1024.0 * 1024.0 / dp) as usize
    };
    let alloc_bytes = if runtime.backend() == CudaBackend::RealCuda {
        cpu_bytes.max(page_bytes)
    } else {
        // Keep MockCpu test footprint compact (<= 4 MiB per island) while exercising real CPU offload.
        cpu_bytes
            .min(4 * 1024 * 1024)
            .max(page_bytes.saturating_mul(2))
    };
    let store = match CpuKvOffloadStore::new(runtime, alloc_bytes, page_bytes) {
        Ok(store) => store,
        Err(err) => {
            tracing::warn!(
                island_id,
                requested_mib = alloc_bytes / (1024 * 1024),
                error = %err,
                "CpuKvOffloadStore unavailable; continuing with GPU-only KV cache"
            );
            return None;
        }
    };
    if disk_enabled {
        let base_dir = config.disk_kv_offload_dir.as_deref().unwrap_or_default().trim();
        let disk_dir = if shared_disk.is_some() {
            std::path::PathBuf::from(base_dir).join("shared")
        } else {
            std::path::PathBuf::from(base_dir).join(format!("island-{island_id}"))
        };
        let disk_bytes = if shared_disk.is_some() {
            ((config.disk_kv_offload_gib as f64) * 1024.0 * 1024.0 * 1024.0) as u64
        } else {
            ((config.disk_kv_offload_gib as f64) * 1024.0 * 1024.0 * 1024.0 / dp) as u64
        };
        // Reuse existing shared DiskKvOffloadStore across all DP islands in this process.
        if let Some(slot) = shared_disk {
            let mut guard = slot.lock();
            if let Some(ref existing) = *guard {
                if existing.slot_bytes() == page_bytes {
                    store.set_disk_tier(Arc::clone(existing));
                } else {
                    tracing::warn!(
                        island_id,
                        existing_slot_bytes = existing.slot_bytes(),
                        requested_slot_bytes = page_bytes,
                        "shared DiskKvOffloadStore slot_bytes mismatch; skipping reuse"
                    );
                }
                drop(guard);
                let arc = Arc::new(store);
                if let Some(cpu_slot) = shared_cpu {
                    let mut cpu_guard = cpu_slot.lock();
                    if cpu_guard.is_none() {
                        *cpu_guard = Some(Arc::clone(&arc));
                    }
                }
                return Some(arc);
            }
            let ns_key = format!(
                "model={}|arch={:?}|kv={:?}|tp={}|ep={}|dcp={}|page={}|slot={}",
                config.model_path,
                config.arch,
                config.kv_dtype,
                config.topology.tp,
                config.topology.ep,
                config.topology.dcp,
                DEFAULT_PAGE_SIZE,
                page_bytes,
            );
            let mut namespace_hash: u64 = 0xcbf2_9ce4_8422_2325;
            for &b in ns_key.as_bytes() {
                namespace_hash ^= b as u64;
                namespace_hash = namespace_hash.wrapping_mul(0x0000_0100_0000_01b3);
            }
            match DiskKvOffloadStore::open_persistent(&disk_dir, disk_bytes, page_bytes, namespace_hash) {
                Ok(disk) => {
                    let arc = Arc::new(disk);
                    store.set_disk_tier(Arc::clone(&arc));
                    *guard = Some(arc);
                }
                Err(err) => {
                    tracing::warn!(
                        island_id,
                        dir = %disk_dir.display(),
                        disk_mib = disk_bytes / (1024 * 1024),
                        error = %err,
                        "shared DiskKvOffloadStore unavailable; continuing with CPU-only KV offload"
                    );
                }
            }
            drop(guard);
            let arc = Arc::new(store);
            if let Some(cpu_slot) = shared_cpu {
                let mut cpu_guard = cpu_slot.lock();
                if cpu_guard.is_none() {
                    *cpu_guard = Some(Arc::clone(&arc));
                }
            }
            return Some(arc);
        }
        // Deterministic FNV-1a namespace hash so restarts reuse only compatible KV layouts.
        let ns_key = format!(
            "model={}|arch={:?}|kv={:?}|tp={}|ep={}|dcp={}|dp={}|page={}|slot={}",
            config.model_path,
            config.arch,
            config.kv_dtype,
            config.topology.tp,
            config.topology.ep,
            config.topology.dcp,
            config.topology.dp,
            DEFAULT_PAGE_SIZE,
            page_bytes,
        );
        let mut namespace_hash: u64 = 0xcbf2_9ce4_8422_2325;
        for &b in ns_key.as_bytes() {
            namespace_hash ^= b as u64;
            namespace_hash = namespace_hash.wrapping_mul(0x0000_0100_0000_01b3);
        }
        match DiskKvOffloadStore::open_persistent(&disk_dir, disk_bytes, page_bytes, namespace_hash) {
            Ok(disk) => {
                store.set_disk_tier(Arc::new(disk));
            }
            Err(err) => {
                tracing::warn!(
                    island_id,
                    dir = %disk_dir.display(),
                    disk_mib = disk_bytes / (1024 * 1024),
                    error = %err,
                    "DiskKvOffloadStore unavailable; continuing with CPU-only KV offload"
                );
            }
        }
    }
    let arc = Arc::new(store);
    if let Some(cpu_slot) = shared_cpu {
        let mut cpu_guard = cpu_slot.lock();
        if cpu_guard.is_none() {
            *cpu_guard = Some(Arc::clone(&arc));
        }
    }
    Some(arc)
}

/// Initialize deduplicated replica-group pinned offload stores when `DCP == 1 && kv_heads < tp`
/// (returns `None` when dedup is inactive or offload is disabled so no duplicate host RAM is pinned).
#[cfg_attr(not(test), allow(dead_code))]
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
    let num_groups = total_kv_heads as usize;
    let dp = config.topology.dp.max(1) as f64;
    let per_island_bytes =
        ((config.cpu_kv_offload_gib as f64) * 1024.0 * 1024.0 * 1024.0 / dp) as usize;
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
    sampling: SamplingParams,
    grammar: Option<BoxedTokenGrammar>,
    tx: DeltaSender,
    submitted_at: Instant,
    first_token_at: Option<Instant>,
    last_token_at: Option<Instant>,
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
    kv_stats: KvPoolStats,
    startup_lines: Vec<String>,
    pix_group_size: u32,
    uses_real_weights: bool,
    prefix_caching_enabled: bool,
    worker_vram_reports: Vec<(i32, u64, u64)>,
    p2p_layouts: Arc<Vec<Option<sm75_core::KvPoolP2pLayout>>>,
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
    pix_group_size: u32,
    uses_real_weights: bool,
    prefix_caching_enabled: bool,
    worker_vram_reports: Vec<(i32, u64, u64)>,
    p2p_layouts: Arc<Vec<Option<sm75_core::KvPoolP2pLayout>>>,
    startup_lines: Vec<String>,
    kv_stats_cache: Arc<RwLock<KvPoolStats>>,
    last_execution_plan: Arc<RwLock<ExecutionPlan>>,
    pending_execution_plans: Arc<Mutex<VecDeque<(ExecutionPlanStage, ExecutionPlan)>>>,
    execution_plan_hook: Arc<RwLock<Option<ExecutionPlanHook>>>,
    external_pool3_ready: Arc<AtomicBool>,
    cuda_graph_captures: Arc<AtomicU64>,
    cuda_graph_replays: Arc<AtomicU64>,
    idle: Arc<AtomicBool>,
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
        spec_enabled: Arc<AtomicBool>,
        router_hooks: Option<IslandRouterHooks>,
        shared_disk: Option<SharedDiskStore>,
        shared_cpu: Option<SharedCpuStore>,
        shared_pool3_hashes: Option<SharedPool3Hashes>,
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
                    real_ple_table,
                    metrics,
                    spec_enabled,
                    router_hooks,
                    shared_disk,
                    shared_cpu,
                    shared_pool3_hashes,
                    inbox_clone,
                    kv_cache_clone,
                    exec_plan_clone,
                    pending_plans_clone,
                    exec_hook_clone,
                    ext_pool3_clone,
                    graph_captures_clone,
                    graph_replays_clone,
                    idle_clone,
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
            device_ids,
            pix_group_size: report.pix_group_size,
            uses_real_weights: report.uses_real_weights,
            prefix_caching_enabled: report.prefix_caching_enabled,
            worker_vram_reports: report.worker_vram_reports,
            p2p_layouts: report.p2p_layouts,
            startup_lines: report.startup_lines,
            kv_stats_cache,
            last_execution_plan,
            pending_execution_plans,
            execution_plan_hook,
            external_pool3_ready,
            cuda_graph_captures,
            cuda_graph_replays,
            idle,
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

    pub fn pix_group_size(&self) -> u32 {
        self.pix_group_size
    }

    pub fn uses_real_weights(&self) -> bool {
        self.uses_real_weights
    }

    pub fn prefix_caching_enabled(&self) -> bool {
        self.prefix_caching_enabled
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

    /// Non-blockingly enqueue a request to copy already-computed hot GPU prefix blocks
    /// into the shared Tier-2 CPU offload pool. Callers wait on the returned receiver
    /// *outside* any island `RwLock` read guard to avoid delaying shutdown/reloads.
    pub fn try_enqueue_export_prefix(
        &self,
        block_hashes: Vec<sm75_kvcache::BlockHash>,
        timeout: Duration,
    ) -> Option<std_mpsc::Receiver<usize>> {
        if block_hashes.is_empty() {
            return None;
        }
        let (tx, rx) = std_mpsc::channel();
        self.inbox
            .push(IslandCommand::ExportPrefixToSharedCpu {
                block_hashes,
                deadline: Instant::now() + timeout,
                done: tx,
            })
            .ok()?;
        Some(rx)
    }

    pub fn p2p_layouts(&self) -> Arc<Vec<Option<sm75_core::KvPoolP2pLayout>>> {
        Arc::clone(&self.p2p_layouts)
    }

    pub fn has_full_p2p_layout(&self) -> bool {
        !self.p2p_layouts.is_empty() && self.p2p_layouts.iter().all(|o| o.is_some())
    }

    pub fn try_enqueue_collect_gpu_prefix(
        &self,
        block_hashes: Vec<sm75_kvcache::BlockHash>,
        timeout: Duration,
    ) -> Option<
        std_mpsc::Receiver<(
            Vec<(sm75_kvcache::BlockHash, i32)>,
            Option<(usize, sm75_kvcache::BlockHash, i32, u32)>,
        )>,
    > {
        if block_hashes.is_empty() {
            return None;
        }
        let (tx, rx) = std_mpsc::channel();
        self.inbox
            .push(IslandCommand::CollectGpuPrefixBlocks {
                block_hashes,
                deadline: Instant::now() + timeout,
                done: tx,
            })
            .ok()?;
        Some(rx)
    }

    /// Reserve free KV blocks and (optionally) one Pool 3 checkpoint slot in a single
    /// coordinator round-trip for incoming P2P migration.
    pub fn try_enqueue_reserve_p2p_resources(
        &self,
        count: usize,
        reserve_pool3: bool,
        timeout: Duration,
    ) -> Option<std_mpsc::Receiver<(Vec<i32>, Option<i32>)>> {
        if count == 0 {
            return None;
        }
        let (tx, rx) = std_mpsc::channel();
        self.inbox
            .push(IslandCommand::ReserveP2pResources {
                count,
                reserve_pool3,
                deadline: Instant::now() + timeout,
                done: tx,
            })
            .ok()?;
        Some(rx)
    }

    pub fn try_enqueue_p2p_copy(
        &self,
        peer_layouts: Arc<Vec<Option<sm75_core::KvPoolP2pLayout>>>,
        pairs: Arc<Vec<(i32, i32)>>,
        src_ckpt_slot: Option<i32>,
        dst_ckpt_slot: Option<i32>,
        timeout: Duration,
    ) -> Option<std_mpsc::Receiver<Result<(usize, usize)>>> {
        if pairs.is_empty() {
            return None;
        }
        let (tx, rx) = std_mpsc::channel();
        self.inbox
            .push(IslandCommand::ExecuteP2pCopy {
                peer_layouts,
                pairs,
                src_ckpt_slot,
                dst_ckpt_slot,
                deadline: Instant::now() + timeout,
                done: tx,
            })
            .ok()?;
        Some(rx)
    }

    pub fn try_enqueue_commit_p2p_blocks(
        &self,
        entries: Vec<(sm75_kvcache::BlockHash, i32)>,
        pool3_ckpt: Option<(usize, sm75_kvcache::BlockHash, i32, u32)>,
        state: Arc<std::sync::atomic::AtomicU8>,
    ) -> Option<std_mpsc::Receiver<()>> {
        if entries.is_empty() && pool3_ckpt.is_none() {
            return None;
        }
        let (tx, rx) = std_mpsc::channel();
        self.inbox
            .push(IslandCommand::CommitP2pBlocks {
                entries,
                pool3_ckpt,
                state,
                done: tx,
            })
            .ok()?;
        Some(rx)
    }

    pub fn release_reserved_p2p_blocks(&self, bids: Vec<i32>, pool3_slot: Option<i32>) {
        if bids.is_empty() && pool3_slot.is_none() {
            return;
        }
        let _ = self
            .inbox
            .push(IslandCommand::ReleaseReservedP2pBlocks { bids, pool3_slot });
    }

    pub fn release_p2p_src_pins(
        &self,
        hashes: Vec<sm75_kvcache::BlockHash>,
        pool3_slot: Option<i32>,
    ) {
        if hashes.is_empty() && pool3_slot.is_none() {
            return;
        }
        let _ = self
            .inbox
            .push(IslandCommand::ReleaseP2pSrcPins { hashes, pool3_slot });
    }

    /// Export hot GPU-resident KV blocks and active Pool 3 checkpoints into shared CPU/disk offload
    /// before tearing down this island. Returns `(kv_blocks_exported, pool3_ckpts_spilled)`.
    pub fn drain_hot_kv_to_offload(
        &self,
        max_blocks: usize,
        timeout: Duration,
    ) -> Result<(usize, usize)> {
        if self.shut_down.load(Ordering::Acquire) {
            return Ok((0, 0));
        }
        let (tx, rx) = std_mpsc::channel();
        if self
            .inbox
            .push(IslandCommand::DrainHotKvToOffload {
                max_blocks,
                deadline: Instant::now() + timeout,
                done: tx,
            })
            .is_err()
        {
            return Err(Sm75Error::Internal(
                "island inbox closed during hot KV drain".into(),
            ));
        }
        match rx.recv_timeout(timeout) {
            Ok(res) => res,
            Err(err) => Err(Sm75Error::Internal(format!(
                "drain_hot_kv_to_offload failed: {err}"
            ))),
        }
    }

    /// Gracefully shut down the island coordinator and its underlying N-GPU `WorkerPool`.
    pub fn shutdown(&self) {
        if self.shut_down.swap(true, Ordering::AcqRel) {
            return;
        }
        self.inbox.signal_shutdown();
        if let Some(handle) = self.thread_handle.lock().take() {
            let _ = handle.join();
        }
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
    let page_size = DEFAULT_PAGE_SIZE;
    let dcp_size = config.topology.dcp.max(1);
    let g = config.geometry();
    let layout = KvPoolLayout::compute(config, page_size);
    let total_blocks = min_kv_blocks.max(1);
    let pool1_blocks = total_blocks;
    let pool1_bytes_per_rank = pool1_blocks * layout.main_all_layers_page_bytes;
    let pool2_blocks = if layout.has_qsa_indexer { total_blocks } else { 0 };
    let pool2_bytes_per_rank = pool2_blocks * layout.indexer_all_layers_page_bytes;
    let pool3_seq_slots = config.max_num_seqs.max(1);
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
        paged_bytes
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
    real_ple_table: Option<Arc<RealPleDiskTable>>,
    metrics: Arc<EngineMetrics>,
    spec_enabled: Arc<AtomicBool>,
    router_hooks: Option<IslandRouterHooks>,
    shared_disk: Option<SharedDiskStore>,
    shared_cpu: Option<SharedCpuStore>,
    shared_pool3_hashes: Option<SharedPool3Hashes>,
    inbox: Arc<IslandInbox>,
    kv_stats_cache: Arc<RwLock<KvPoolStats>>,
    last_execution_plan: Arc<RwLock<ExecutionPlan>>,
    pending_execution_plans: Arc<Mutex<VecDeque<(ExecutionPlanStage, ExecutionPlan)>>>,
    execution_plan_hook: Arc<RwLock<Option<ExecutionPlanHook>>>,
    external_pool3_ready: Arc<AtomicBool>,
    cuda_graph_captures: Arc<AtomicU64>,
    cuda_graph_replays: Arc<AtomicU64>,
    idle_flag: Arc<AtomicBool>,
    init_tx: std_mpsc::Sender<Result<IslandInitReport>>,
) {
    let use_real_weights = !runtime.is_mock()
        && aot.is_some()
        && is_supported_real_model(config.arch, config.quant)
        && is_real_safetensors_dir(&config.model_path);
    let prefix_caching_enabled = resolve_prefix_caching_enabled();
    let leaf_idle_seconds = resolve_leaf_idle_seconds();
    let require_pool3_ckpt = resolve_require_pool3_checkpoint(use_real_weights);
    let external_pool3_ready_init = resolve_external_pool3_ready(use_real_weights);
    external_pool3_ready.store(external_pool3_ready_init, Ordering::Release);

    let (mut kv, mut workers, startup_lines) = if use_real_weights {
        // Real-weight path: spawn WorkerPool FIRST so all N GPUs load all real layers in parallel
        // and allocate per-rank KV pools from actual remaining `cudaMemGetInfo` free VRAM
        // (prevents OOM from pre-allocating 10 GiB on GPU 0 before weight load!).
        let workers = match WorkerPool::spawn_with_options(
            config.clone(),
            device_ids,
            Arc::clone(&runtime),
            aot.clone(),
            engram_table,
            KvPoolAddrs::default(),
            real_ple_table,
            true,
        ) {
            Ok(w) => w,
            Err(err) => {
                let _ = init_tx.send(Err(err));
                return;
            }
        };
        let min_blocks = workers.allocated_kv_blocks().unwrap_or(64);
        let actual_kv_bytes = workers
            .worker_vram_reports()
            .first()
            .map(|&(_, _, kv_b)| kv_b)
            .unwrap_or(0);
        let plan = build_real_weights_kv_plan(&config, min_blocks, actual_kv_bytes);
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
        // Attach real `/dev/shm`-free 16 GiB pinned `CpuKvOffloadStore` for GPU eviction & restore!
        let offload = init_cpu_kv_offload_store(
            island_id,
            &config,
            &runtime,
            offload_slot_bytes,
            shared_disk.as_ref(),
            shared_cpu.as_ref(),
        );
        // Logical KvCacheManager managing physical block IDs in `0..min_blocks`, Pool 3 GDN/PLE
        // atomic checkpoints, GDS/Leaf-Last Radix prefix reuse, and pinned CPU KV offload.
        // CRITICAL: Enable external GPU DMA immediately on real-weight path because real KV pools
        // live on per-rank GPU workers; this prevents falling back to synthetic metadata-only
        // `block_id.to_le_bytes()` tags or inflating `gpu_to_cpu_bytes` / `cpu_to_gpu_bytes`!
        let mut kv = KvCacheManager::new_with_shared_offload(plan, offload);
        if let Some(ref set) = shared_pool3_hashes {
            kv.attach_shared_pool3_hashes(Arc::clone(set));
        }
        kv.set_external_gpu_dma(true);
        kv.set_leaf_idle_seconds(leaf_idle_seconds);
        kv.attach_metrics(Arc::clone(&metrics));
        (kv, workers, startup_lines)
    } else {
        // 1. Initialize decoupled 4-pool GPU KV cache + optional `/dev/shm`-free CPU KV offload.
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

        let offload_arc = if let Some(stores) =
            init_replica_group_offload_stores(&config, &runtime, page_bytes)
        {
            let kv_heads = config.geometry().num_key_value_heads.max(1);
            tracing::info!(
                island_id,
                tp = config.topology.tp,
                kv_heads,
                dedup_factor = config.topology.tp / kv_heads,
                "enabled deduplicated replica-group pinned CpuKvOffloadStore for DCP==1"
            );
            Some(Arc::clone(&stores[0].1))
        } else {
            init_cpu_kv_offload_store(
                island_id,
                &config,
                &runtime,
                page_bytes,
                shared_disk.as_ref(),
                shared_cpu.as_ref(),
            )
        };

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
        };

        // 2. Spawn 1-process N-GPU `WorkerPool` for this TP island.
        let workers = match WorkerPool::spawn(
            config.clone(),
            device_ids,
            Arc::clone(&runtime),
            aot.clone(),
            engram_table,
            kv_pools,
        ) {
            Ok(w) => w,
            Err(err) => {
                let _ = init_tx.send(Err(err));
                return;
            }
        };
        (kv, workers, startup_lines)
    };

    // Enable Premix L2 state tiering (0 B pinned at startup; lazy slabs capped by
    // (safe_ram - cpu_kv_offload_bytes) / 6 / dp).
    if resolve_premix_l2_enabled() {
        let total_ram_bytes = detect_host_total_ram_bytes();
        let ple_reserve = if config.arch == ModelArch::Qwen4Moe35BA3B && !runtime.is_mock() {
            PLE_RAM_RESERVE_BYTES
        } else {
            0
        };
        let cpu_kv_offload_bytes =
            if config.cpu_kv_offload_gib > 0.0 && config.cpu_kv_offload_gib.is_finite() {
                ((config.cpu_kv_offload_gib as f64) * 1024.0 * 1024.0 * 1024.0) as u64
            } else {
                0
            };
        let max_l2_slots = resolve_l2_max_slots(runtime.is_mock(), config.arch);
        if let Err(err) = kv.enable_premix_l2_tier_for_dp(
            &runtime,
            total_ram_bytes,
            ple_reserve,
            cpu_kv_offload_bytes,
            config.topology.dp,
            max_l2_slots,
        ) {
            tracing::warn!(
                island_id,
                total_ram_bytes,
                dp = config.topology.dp,
                error = %err,
                "Premix L2 state tier unavailable; continuing with L1-only Pool 3"
            );
        }
    }
    let init_kv_stats = kv.stats();
    metrics.set_island_gauges(
        island_id,
        0,
        0,
        init_kv_stats.used_blocks,
        init_kv_stats.total_blocks,
    );
    metrics.set_island_l2_gauges(island_id, &kv.l2_state_metrics());

    if use_real_weights
        && config.topology.dcp == 1
        && config.topology.tp > 1
        && config.geometry().num_key_value_heads < config.topology.tp
        && config.topology.tp % config.geometry().num_key_value_heads == 0
    {
        tracing::info!(
            island_id,
            tp = config.topology.tp,
            kv_heads = config.geometry().num_key_value_heads,
            "DCP==1 replicated KV heads on real-weight path keep contiguous island offload buffer until KvBlockDmaOp supports per-group host pointers"
        );
    }

    // 3. Build optional host speculative drafter (mock/CPU path; real weights use
    //    worker-colocated GPU speculative decoding inside `Qwen4FullGpuRunner`).
    let has_worker_spec = use_real_weights && !matches!(config.spec_mode, SpecMode::Off);
    let mut drafter: Option<Box<dyn SpecDrafter>> = if use_real_weights {
        None
    } else {
        match build_drafter(&config, runtime, aot) {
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
    let max_num_seqs = config.max_num_seqs.max(1) as usize;
    let idle_coalesce_env = std::env::var("SM75_IDLE_COALESCE_MS").ok();
    let mut scheduler = ContinuousBatchScheduler::new(config)
        .with_prefix_caching_enabled(prefix_caching_enabled)
        .with_require_pool3_checkpoint(require_pool3_ckpt)
        .with_external_pool3_ready(external_pool3_ready_init);
    let p2p_layouts = Arc::new(
        workers
            .query_kv_p2p_layouts()
            .unwrap_or_else(|_| Vec::new()),
    );
    let init_report = IslandInitReport {
        kv_stats: kv.stats(),
        startup_lines,
        pix_group_size: workers.p2p_topology().pix_group_size(),
        uses_real_weights: use_real_weights,
        prefix_caching_enabled,
        worker_vram_reports,
        p2p_layouts,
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
                if let Some(meta) = active_reqs.remove(&seq_id) {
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
            let effective_window = Duration::from_millis(resolve_effective_idle_coalesce_ms(
                idle_coalesce_env.as_deref(),
                max_num_seqs_u32,
                scheduler.num_running(),
                scheduler.num_waiting().saturating_add(guard.commands.len()),
            ));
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

        while let Some(cmd) = staged_commands.pop_front() {
            match cmd {
                IslandCommand::Submit {
                    incoming,
                    grammar,
                    tx,
                    submitted_at,
                } => {
                    let req_id = incoming.request_id.clone();
                    let prompt_len = incoming.prompt_token_ids.len() as u32;
                    let last_token = *incoming.prompt_token_ids.last().unwrap_or(&0);
                    let sampling = incoming.sampling.clone();
                    match scheduler.add_request(incoming) {
                        Ok(seq_id) => {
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
                                    sampling,
                                    grammar,
                                    tx,
                                    submitted_at,
                                    first_token_at: None,
                                    last_token_at: None,
                                },
                            );
                        }
                        Err(err) => {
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
                    if let Some(seq_id) = req_id_to_seq.remove(&request_id) {
                        pending_proposals.remove(&seq_id);
                        if let Some(meta) = active_reqs.remove(&seq_id) {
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
                IslandCommand::ExportPrefixToSharedCpu {
                    block_hashes,
                    deadline,
                    done,
                } => {
                    if Instant::now() >= deadline {
                        let _ = done.send(0);
                        continue;
                    }
                    let exported = match kv.export_hot_prefix_to_offload(&block_hashes) {
                        Ok(ops) if !ops.is_empty() => {
                            let pre_copied = ops.iter().filter(|op| op.data_copied).count();
                            let res =
                                execute_worker_kv_dma(&workers, &mut kv, &metrics, &ops, island_id);
                            kv.sync_l2_metrics();
                            metrics.set_island_l2_gauges(island_id, &kv.l2_state_metrics());
                            match res {
                                Ok(dma_committed) => dma_committed + pre_copied,
                                Err(err) => {
                                    tracing::warn!(
                                        island_id,
                                        ops = ops.len(),
                                        error = %err,
                                        "on-demand hot KV export DMA failed"
                                    );
                                    0
                                }
                            }
                        }
                        Ok(_) => 0,
                        Err(err) => {
                            tracing::warn!(
                                island_id,
                                error = %err,
                                "on-demand hot KV export planning failed"
                            );
                            0
                        }
                    };
                    let _ = done.send(exported);
                }
                IslandCommand::DrainHotKvToOffload {
                    max_blocks,
                    deadline,
                    done,
                } => {
                    if Instant::now() >= deadline {
                        let _ = done.send(Err(Sm75Error::Internal(format!(
                            "island {island_id} drain hot KV timed out before start"
                        ))));
                        continue;
                    }
                    let mut errs: Vec<String> = Vec::new();
                    let kv_exported = match kv.export_all_gpu_blocks_to_offload(max_blocks) {
                        Ok(report) => {
                            if report.failed_blocks > 0 {
                                errs.push(format!(
                                    "kv export failed for {} block(s): {}",
                                    report.failed_blocks,
                                    report.first_error.as_deref().unwrap_or("unknown")
                                ));
                            }
                            if !report.ops.is_empty() {
                                let pre_copied =
                                    report.ops.iter().filter(|op| op.data_copied).count();
                                let res = execute_worker_kv_dma(
                                    &workers,
                                    &mut kv,
                                    &metrics,
                                    &report.ops,
                                    island_id,
                                );
                                kv.sync_l2_metrics();
                                metrics.set_island_l2_gauges(island_id, &kv.l2_state_metrics());
                                match res {
                                    Ok(dma_committed) => dma_committed + pre_copied,
                                    Err(err) => {
                                        tracing::error!(
                                            island_id,
                                            ops = report.ops.len(),
                                            error = %err,
                                            "drain hot KV export DMA failed"
                                        );
                                        errs.push(format!("kv dma failed: {err}"));
                                        0
                                    }
                                }
                            } else {
                                0
                            }
                        }
                        Err(err) => {
                            tracing::error!(
                                island_id,
                                error = %err,
                                "drain hot KV export planning failed"
                            );
                            errs.push(format!("kv export planning failed: {err}"));
                            0
                        }
                    };
                    let pool3_spilled = match workers.drain_pool3_checkpoints() {
                        Ok(spilled) => spilled,
                        Err(err) => {
                            tracing::error!(
                                island_id,
                                error = %err,
                                "drain Pool 3 checkpoints failed"
                            );
                            errs.push(format!("pool3 drain failed: {err}"));
                            0
                        }
                    };
                    if errs.is_empty() {
                        let _ = done.send(Ok((kv_exported, pool3_spilled)));
                    } else {
                        let _ = done.send(Err(Sm75Error::Internal(format!(
                            "island {island_id} drain failed: {}",
                            errs.join("; ")
                        ))));
                    }
                }
                IslandCommand::CollectGpuPrefixBlocks {
                    block_hashes,
                    deadline,
                    done,
                } => {
                    if Instant::now() >= deadline {
                        let _ = done.send((Vec::new(), None));
                        continue;
                    }
                    let found = kv.collect_gpu_prefix_blocks(&block_hashes);
                    if let Err(err) = done.send(found) {
                        let (blocks, ckpt) = err.0;
                        let pin_hashes: Vec<sm75_kvcache::BlockHash> =
                            blocks.into_iter().map(|(h, _)| h).collect();
                        kv.release_p2p_src_pins(&pin_hashes);
                        kv.release_p2p_src_pool3_pin(ckpt.map(|(_, _, s, _)| s));
                    }
                }
                IslandCommand::ReserveP2pResources {
                    count,
                    reserve_pool3,
                    deadline,
                    done,
                } => {
                    if Instant::now() >= deadline {
                        let _ = done.send((Vec::new(), None));
                        continue;
                    }
                    let bids = kv.reserve_free_blocks_for_p2p(count);
                    let slot = if reserve_pool3 && !bids.is_empty() {
                        kv.reserve_pool3_ckpt_slot()
                    } else {
                        None
                    };
                    if let Err(err) = done.send((bids, slot)) {
                        let (ret_bids, ret_slot) = err.0;
                        kv.release_reserved_p2p_blocks(&ret_bids);
                        if let Some(s) = ret_slot {
                            kv.allocator_mut().free_gdn_ckpt_slot(s);
                        }
                    }
                }
                IslandCommand::ExecuteP2pCopy {
                    peer_layouts,
                    pairs,
                    src_ckpt_slot,
                    dst_ckpt_slot,
                    deadline,
                    done,
                } => {
                    if Instant::now() >= deadline {
                        let _ = done.send(Ok((0, 0)));
                        continue;
                    }
                    let combined =
                        workers.execute_p2p_copy(peer_layouts, pairs, src_ckpt_slot, dst_ckpt_slot);
                    let _ = done.send(combined);
                }
                IslandCommand::CommitP2pBlocks {
                    entries,
                    pool3_ckpt,
                    state,
                    done,
                } => {
                    // Atomically transition 0 (pending) -> 1 (committed); if engine already
                    // transitioned 0 -> 2 (aborted on timeout), release locally without committing.
                    if state
                        .compare_exchange(0, 1, Ordering::AcqRel, Ordering::Acquire)
                        .is_err()
                    {
                        let bids: Vec<i32> = entries.into_iter().map(|(_, b)| b).collect();
                        kv.release_reserved_p2p_blocks(&bids);
                        if let Some((_, _, dst_slot, _)) = pool3_ckpt {
                            kv.allocator_mut().free_gdn_ckpt_slot(dst_slot);
                        }
                        continue;
                    }
                    let p3_hash = pool3_ckpt.map(|(_, h, _, _)| h);
                    let commit_p3 = kv.commit_p2p_imported_blocks(&entries, p3_hash);
                    if let Some((ckpt_idx, ckpt_hash, dst_slot, tok_off)) = pool3_ckpt {
                        if commit_p3 {
                            kv.commit_planned_pool3_checkpoint(
                                ckpt_hash, dst_slot, tok_off, ckpt_idx,
                            );
                            if let Err(err) =
                                workers.commit_pool3_p2p_slot(dst_slot, ckpt_hash, tok_off as i32)
                            {
                                tracing::warn!(
                                    island_id,
                                    dst_slot,
                                    error = %err,
                                    "commit_pool3_p2p_slot failed after P2P commit"
                                );
                            }
                        } else {
                            kv.allocator_mut().free_gdn_ckpt_slot(dst_slot);
                        }
                    }
                    let _ = done.send(());
                }
                IslandCommand::ReleaseReservedP2pBlocks { bids, pool3_slot } => {
                    kv.release_reserved_p2p_blocks(&bids);
                    if let Some(slot) = pool3_slot {
                        kv.allocator_mut().free_gdn_ckpt_slot(slot);
                    }
                }
                IslandCommand::ReleaseP2pSrcPins { hashes, pool3_slot } => {
                    kv.release_p2p_src_pins(&hashes);
                    kv.release_p2p_src_pool3_pin(pool3_slot);
                }
            }
        }

        for (seq_id, req_id, prompt_len) in deferred_aborts.drain(..) {
            if active_reqs.remove(&seq_id).is_some() {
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

        // Speculative Propose phase before scheduling decode steps (reusing scratch Vecs).
        let live_spec_on = spec_enabled.load(Ordering::Relaxed);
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

        // Schedule next continuous-batching step.
        let mut sched_out = match scheduler.schedule(&mut kv) {
            Ok(out) => {
                if drain_rejected_oversized(
                    &mut scheduler,
                    &mut active_reqs,
                    &mut req_id_to_seq,
                    &mut pending_proposals,
                    &router_hooks,
                ) {
                    deferred_metrics_dirty = true;
                }
                out
            }
            Err(err) => {
                tracing::error!(island_id, error = %err, "scheduler.schedule failed");
                if drain_rejected_oversized(
                    &mut scheduler,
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
        // Reconcile StepPlan draft tokens with live runtime `spec_enabled` toggle, grammar safety,
        // DSpark early stopping, and worker-colocated GPU draft availability.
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
        let plan = Arc::new(sched_out.plan);

        // Assemble optional per-slot `GrammarMaskHook` (zero-overhead `None` when unconstrained).
        let (grammar_hook, grammar_errors) = build_step_grammar_hook(&plan, &mut active_reqs);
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
                if let Some(meta) = active_reqs.remove(&seq_id) {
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
            drain_and_sync_l2_events(&mut kv, &metrics, island_id);
            deferred_metrics_dirty = true;
            continue;
        }

        if !step_exec_plan.is_empty() {
            tracing::debug!(
                island_id,
                kv_transfers = step_exec_plan.kv_transfers.len(),
                pool3_ops = step_exec_plan.pool3_checkpoints.len(),
                restored_gpu_blocks = step_exec_plan.cpu_restored_gpu_blocks.len(),
                evicted_gpu_blocks = step_exec_plan.cpu_evicted_gpu_blocks.len(),
                "prepared pre-forward ExecutionPlan (KV offload DMA & Pool 3 checkpoints)"
            );
            dispatch_execution_plan(
                &execution_plan_hook,
                &pending_execution_plans,
                ExecutionPlanStage::PreForward,
                &step_exec_plan,
                island_id,
            );
            *last_execution_plan.write() = step_exec_plan.clone();
            if let Err(err) = execute_pre_forward_worker_ops(
                &workers,
                &mut kv,
                &metrics,
                &step_exec_plan,
                island_id,
            ) {
                tracing::error!(
                    island_id,
                    error = %err,
                    "PreForward WorkerPool KV DMA / Pool 3 Restore-Evict failed"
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
                for seq in &plan.sequences {
                    if let Some(meta) = active_reqs.remove(&seq.seq_id) {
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
                    if let Some(meta) = active_reqs.remove(&seq.seq_id) {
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
                    if let Some(meta) = active_reqs.remove(&seq.seq_id) {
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
        if plan.is_pure_decode {
            metrics.decode_sum_us.fetch_add(step_us, Ordering::Relaxed);
            metrics.decode_count.fetch_add(1, Ordering::Relaxed);
        } else {
            metrics.prefill_sum_us.fetch_add(step_us, Ordering::Relaxed);
            metrics.prefill_count.fetch_add(1, Ordering::Relaxed);
        }

        // Apply any receiver-drop aborts detected during Step N-1 deferred send overlap.
        for (seq_id, req_id, prompt_len) in deferred_aborts.drain(..) {
            if active_reqs.remove(&seq_id).is_some() {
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

        // Save `plan` so its `block_table` allocations can be recycled on the next iteration.
        prev_plan = Some(plan);

        // Commit outputs into scheduler + Radix KV cache + Pool 3 checkpoints.
        let (deltas, commit_exec_plan) = scheduler.commit_step_outputs_with_plan(&mut kv, &outcomes);
        drain_and_sync_l2_events(&mut kv, &metrics, island_id);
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
        let now = Instant::now();
        for delta in deltas {
            let gen_n = delta.token_ids.len() as u64;
            if gen_n > 0 {
                metrics
                    .generation_tokens_total
                    .fetch_add(gen_n, Ordering::Relaxed);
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
                if let Some(meta) = active_reqs.remove(&delta.seq_id) {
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
        pending_spec_stats.clear();
        deferred_metrics_dirty = true;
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
    // Clean shutdown of N-GPU worker threads before exiting island coordinator.
    workers.shutdown();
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
                from_host_payload,
                ..
            } if (*gdn_state_slot >= 0 || *from_host_payload) && *ckpt_slot >= 0 => {
                Some(Pool3OpKind::Restore {
                    seq_id: *seq_id,
                    gdn_state_slot: *gdn_state_slot,
                    ple_state_slot: *ple_state_slot,
                    ckpt_slot: *ckpt_slot,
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

/// Reconcile Radix, Pool 3, and Premix L2 metadata when a CPU offload slot is LRU-evicted
/// during `offload_blocks_batch_for_rank`, mirroring `KvCacheManager::handle_cpu_lru_evicted`.
fn reconcile_cpu_lru_evicted(kv: &mut KvCacheManager, old_cpu_hash: u64) {
    kv.radix_mut().mark_cpu_offloaded(old_cpu_hash, false);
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
        kv.radix_mut().prune_if_dead(old_cpu_hash);
    } else {
        kv.pool3_mut().clear_cpu_offloaded(old_cpu_hash);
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
    island_id: usize,
) -> Result<usize> {
    if !kv.external_gpu_dma() && kv.allocator().has_gpu_backing() {
        let local_batch_res = kv
            .offload()
            .map(|store| execute_kv_transfers_batched_for_store(store, 0, kv, transfers, metrics));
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
    let offload = kv.offload();
    let mut committed = 0usize;
    let mut run_start = 0usize;
    while run_start < dma_ops.len() {
        let dir = dma_ops[run_start].direction;
        let mut run_end = run_start + 1;
        while run_end < dma_ops.len() && dma_ops[run_end].direction == dir {
            run_end += 1;
        }
        let batch = &dma_ops[run_start..run_end];
        let copied = match workers.execute_kv_block_dma(batch) {
            Ok(v) => v,
            Err(err) => {
                if let Some(store) = offload {
                    if dir == KvDmaDirection::GpuToCpu {
                        for op in batch {
                            store.cancel_reserved_slot(op.block_hash);
                        }
                    }
                }
                return Err(err);
            }
        };
        for (op, &bytes) in batch.iter().zip(copied.iter()) {
            if bytes == 0 {
                if op.direction == KvDmaDirection::GpuToCpu {
                    if let Some(store) = offload {
                        store.cancel_reserved_slot(op.block_hash);
                    }
                }
                continue;
            }
            match op.direction {
                KvDmaDirection::GpuToCpu => {
                    if let Some(store) = offload {
                        store.commit_saved_slot(op.block_hash, bytes)?;
                    }
                    metrics
                        .cpu_kv_saved_bytes_total
                        .fetch_add(bytes as u64, Ordering::Relaxed);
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
                    metrics
                        .cpu_kv_restored_bytes_total
                        .fetch_add(bytes as u64, Ordering::Relaxed);
                    committed += 1;
                }
            }
        }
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
        let done = workers.execute_pool3_ops(&[op])?;
        if done == 1 && block_hash != 0 && kv.external_gpu_dma() {
            let _ = kv.commit_external_pool3_host_spill(block_hash);
        }
    }
    Ok(())
}

/// Execute `PreForward` KV block DMA + two-phase Pool 3 ops across all TP workers
/// strictly BEFORE `workers.execute_step()`:
/// 1. KV DMA executes strictly in emitted slice order (`GpuToCpu` before `CpuToGpu` on reused `gpu_block_id`).
/// 2. Pool 3 `Evict` (D2H spill) executes per-op first and commits `kv.commit_external_pool3_host_spill(hash)`
///    only for each op that returned `done == 1` across all ranks.
/// 3. Pool 3 `Restore` (H2D) + `Save` (bind `block_hash`) execute after `Evict` completes and BEFORE `forward_step`.
fn execute_pre_forward_worker_ops(
    workers: &WorkerPool,
    kv: &mut KvCacheManager,
    metrics: &EngineMetrics,
    plan: &ExecutionPlan,
    island_id: usize,
) -> Result<()> {
    if !plan.kv_transfers.is_empty() {
        let _ = execute_worker_kv_dma(workers, kv, metrics, &plan.kv_transfers, island_id)?;
    }
    execute_pool3_evict_and_commit_spills(workers, kv, &plan.pool3_checkpoints)?;
    let mut restore_and_save_ops =
        collect_pre_forward_pool3_restore_ops(&plan.pool3_checkpoints);
    restore_and_save_ops.extend(collect_pre_forward_pool3_save_ops(&plan.pool3_checkpoints));
    if !restore_and_save_ops.is_empty() {
        let _ = workers.execute_pool3_ops(&restore_and_save_ops)?;
    }
    Ok(())
}

/// Execute `PostCommit` cleanup KV block DMA + per-op Pool 3 `Evict` across all TP workers,
/// committing `kv.commit_external_pool3_host_spill(hash)` only for exact `done == 1` evictions.
fn execute_post_commit_worker_ops(
    workers: &WorkerPool,
    kv: &mut KvCacheManager,
    metrics: &EngineMetrics,
    plan: &ExecutionPlan,
    island_id: usize,
) -> Result<()> {
    if !plan.kv_transfers.is_empty() {
        let _ = execute_worker_kv_dma(workers, kv, metrics, &plan.kv_transfers, island_id)?;
    }
    execute_pool3_evict_and_commit_spills(workers, kv, &plan.pool3_checkpoints)?;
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

        // Multi-seq default coalesces concurrent bursts (10 ms) while single-seq and explicit 0 wake immediately.
        assert_eq!(resolve_effective_idle_coalesce_ms(None, 4, 0, 1), 10);
        assert_eq!(resolve_effective_idle_coalesce_ms(None, 4, 0, 2), 10);
        assert_eq!(resolve_effective_idle_coalesce_ms(None, 1, 0, 1), 0);
        assert_eq!(resolve_effective_idle_coalesce_ms(Some("0"), 4, 0, 1), 0);
        assert_eq!(resolve_effective_idle_coalesce_ms(Some("15"), 4, 0, 1), 15);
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
        let spec_enabled = Arc::new(AtomicBool::new(false));
        let island = EngineIsland::start(
            0,
            cfg,
            vec![0, 1, 2, 3],
            rt,
            None,
            None,
            None,
            Arc::clone(&metrics),
            spec_enabled,
            None,
            None,
            None,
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
                block_hash: 2,
                from_host_payload: true,
            },
            Pool3OpKind::Restore {
                seq_id: 7,
                gdn_state_slot: 2,
                ple_state_slot: 2,
                ckpt_slot: 1,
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
                sampling: SamplingParams::default(),
                grammar: None,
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
            sampling: SamplingParams::default(),
            grammar: None,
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
}
