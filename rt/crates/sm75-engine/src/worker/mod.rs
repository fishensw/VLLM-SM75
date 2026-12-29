//! True 1-process N-GPU worker thread pool (`GpuWorkerThread`, `WorkerPool`).
//!
//! Architecture invariants enforced here:
//! - One OS `std::thread` per TP rank, initializing `BlockingSyncGuard` (`0x04`) BEFORE
//!   GPU context allocation so idle Tesla T10 cards drop to **P8 (~10 W)**.
//! - `Arc<StepPlan>` broadcast via lock-free generation counter + `parking_lot::Condvar`:
//!   workers park immediately when idle (0% CPU/GPU spin -> P8 idle).
//! - Per-rank `ThreadLocalCudaGraph` (`FULL_DECODE_ONLY` bucketed capture/replay) strictly
//!   enforcing ZERO NCCL calls inside decode CUDA graphs (Direct UVA P2P AllReduce only).
//! - Startup `P2pTopologyMatrix` + dual-root-complex `P2pDomainTopology` probe (`pix_group_size=4`
//!   and 2-level `node_group_id` on 8×T10 `TP8+DCP4`, `pix_group_size=2` Switchtec pairs on 4×T10
//!   and `DP=2 × TP4` islands) with peer-access enablement.

mod pool;
mod sync;
mod thread;
mod topology;

pub use sync::{run_lockstep_cuda_alloc, LockstepAllocBarrier};
pub use topology::{P2pDomainTopology, P2pLinkTier, RankTopologyInfo};

use self::sync::{GraphConsensusBarrier};
use parking_lot::{Condvar, Mutex, RwLock};
use sm75_core::{ForwardOutput, GrammarMaskHook, KvBlockDmaOp, PackCacheStatus, Pool3OpKind, StepPlan};
use sm75_cuda::P2pTopologyMatrix;
use sm75_vision::VisionEmbedCache;
use std::any::Any;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

/// Default short tail-spin budget before GPU worker threads park on `Condvar` (Tesla T10 P8 safe).
pub const DEFAULT_WORKER_SPIN_US: u64 = 50;

/// Resolve `SM75_WORKER_SPIN_US` (defaults to `50` us; `"0"` disables spinning).
pub fn resolve_worker_spin_us() -> u64 {
    resolve_worker_spin_us_from_str(std::env::var("SM75_WORKER_SPIN_US").ok().as_deref())
}

fn resolve_worker_spin_us_from_str(env_val: Option<&str>) -> u64 {
    if let Some(raw) = env_val {
        if let Ok(us) = raw.trim().parse::<u64>() {
            return us;
        }
    }
    DEFAULT_WORKER_SPIN_US
}

/// Short tail-spin pacer smoothing dual-socket futex / C-state wakeup spikes between steps
/// while parking immediately on `Condvar` once idle past `spin_budget` (preserving P8 idle power).
#[derive(Debug, Clone, Copy)]
pub struct WorkerCmdPacer {
    spin_budget: Duration,
}

impl Default for WorkerCmdPacer {
    fn default() -> Self {
        Self::new(DEFAULT_WORKER_SPIN_US)
    }
}

impl WorkerCmdPacer {
    pub fn from_env() -> Self {
        Self::new(resolve_worker_spin_us())
    }

    pub fn new(spin_us: u64) -> Self {
        Self {
            spin_budget: Duration::from_micros(spin_us),
        }
    }

    #[inline]
    pub fn spin_us(&self) -> u64 {
        self.spin_budget.as_micros().min(u64::MAX as u128) as u64
    }

    #[inline]
    pub fn spin_budget(&self) -> Duration {
        self.spin_budget
    }

    /// Spin briefly (up to `spin_budget`) waiting for `generation` to advance past `seen_gen`,
    /// or for `shutdown` / `poisoned` to flip. Returns `true` if a wakeup condition was observed
    /// during the spin window, or `false` when the budget expired and the caller should sleep.
    #[inline]
    pub fn spin_wait_for_change(
        &self,
        generation: &AtomicU64,
        seen_gen: u64,
        shutdown: &AtomicBool,
        poisoned: &AtomicBool,
    ) -> bool {
        if generation.load(Ordering::Acquire) != seen_gen
            || shutdown.load(Ordering::Acquire)
            || poisoned.load(Ordering::Acquire)
        {
            return true;
        }
        if self.spin_budget.is_zero() {
            return false;
        }
        let deadline = Instant::now() + self.spin_budget;
        let mut iter = 0u32;
        loop {
            if generation.load(Ordering::Acquire) != seen_gen
                || shutdown.load(Ordering::Acquire)
                || poisoned.load(Ordering::Acquire)
            {
                return true;
            }
            std::hint::spin_loop();
            iter = iter.wrapping_add(1);
            if (iter & 0x0F) == 0 && Instant::now() >= deadline {
                return false;
            }
        }
    }
}

/// Handle representing a dispatched step executing asynchronously across GPU worker threads
/// (enables Phase-B CPU/GPU overlap in `EngineIsland`).
#[derive(Debug, Clone, Copy)]
pub struct InFlightStep {
    generation: u64,
    is_precapture: bool,
}

/// Bias applied to `state_slot` when forwarding a Pool 3 checkpoint bank slot
/// (`ckpt_slot >= 0` -> `-2 - ckpt_slot <= -2`) through `ModelForward::export_ssd_v5_checkpoint`
/// without altering `sm75-core`'s trait signature. Runners that reject `state_slot < 0` fail
/// closed with `Ok(false)` rather than reading a mismatched live sequence slot.
pub const POOL3_CKPT_STATE_SLOT_BIAS: i32 = -2;

/// Encode a non-negative Pool 3 checkpoint bank slot into a negative `state_slot` sentinel
/// (`0 -> -2`, `1 -> -3`, ...). Returns `None` for negative inputs or `i32` underflow.
#[inline]
pub fn encode_pool3_ckpt_state_slot(ckpt_slot: i32) -> Option<i32> {
    if ckpt_slot < 0 {
        return None;
    }
    POOL3_CKPT_STATE_SLOT_BIAS.checked_sub(ckpt_slot)
}

#[derive(Clone)]
enum WorkerCommand {
    Step {
        plan: Arc<StepPlan>,
        grammar_hook: Option<Arc<GrammarMaskHook>>,
    },
    ExecutePool3Ops(Arc<Vec<Pool3OpKind>>),
    SwaBoundary {
        slot: i32,
        tokens: usize,
        payload: Arc<[std::sync::OnceLock<Vec<u8>>]>,
        save: bool,
    },
    ExecuteKvBlockDma(Arc<Vec<KvBlockDmaOp>>),
    AttachSharedSsdV5 {
        shared: Arc<dyn Any + Send + Sync>,
    },
    ExportSsdV5 {
        identity_key: String,
        checkpoint_key: String,
        token_len: u32,
        is_on_grid: bool,
        block_ids: Vec<i32>,
        state_slot: i32,
        swa_ring_slot: i32,
        is_pool3_ckpt_slot: bool,
    },
    RestoreSsdV5 {
        identity_key: String,
        checkpoint_key: String,
        token_len: u32,
        block_ids: Vec<i32>,
        state_slot: i32,
        swa_ring_slot: i32,
    },
}

struct BroadcastPayload {
    generation: u64,
    shutdown: bool,
    poisoned: bool,
    command: Option<WorkerCommand>,
    completed_ranks: usize,
    rank0_output: Option<ForwardOutput>,
    pool3_snapshots: Vec<(u32, std::sync::Weak<()>)>,
    pool3_completed: Option<usize>,
    kv_dma_bytes_per_op: Vec<usize>,
    ssd_exported_ranks: usize,
    ssd_restored_tokens: Option<u32>,
    first_error: Option<String>,
}

struct BroadcastState {
    /// Lock-free monotonic generation counter observed by workers and telemetry.
    generation: AtomicU64,
    /// Lock-free shutdown mirror enabling `WorkerCmdPacer` wakeup without locking.
    shutdown_atomic: AtomicBool,
    /// Set atomically if any worker thread panics or exits abnormally so `done_cv.wait` never hangs.
    poisoned: AtomicBool,
    /// Generation index on which a fatal worker panic occurred (`0` if none).
    failed_gen: AtomicU64,
    /// Number of worker threads currently parked on `work_cv` (P8 idle verification).
    sleeping_workers: AtomicUsize,
    total_steps_executed: AtomicU64,
    total_graph_captures: AtomicU64,
    total_graph_replays: AtomicU64,
    world_size: usize,
    alloc_barrier: LockstepAllocBarrier,
    graph_consensus: GraphConsensusBarrier,
    graph_invalidate_epoch: AtomicU64,
    mu: Mutex<BroadcastPayload>,
    work_cv: Condvar,
    done_cv: Condvar,
    idle_cv: Condvar,
}

impl BroadcastState {
    fn new(world_size: usize) -> Self {
        Self {
            generation: AtomicU64::new(0),
            shutdown_atomic: AtomicBool::new(false),
            poisoned: AtomicBool::new(false),
            failed_gen: AtomicU64::new(0),
            sleeping_workers: AtomicUsize::new(0),
            total_steps_executed: AtomicU64::new(0),
            total_graph_captures: AtomicU64::new(0),
            total_graph_replays: AtomicU64::new(0),
            world_size,
            alloc_barrier: LockstepAllocBarrier::new(world_size),
            graph_consensus: GraphConsensusBarrier::new(world_size),
            graph_invalidate_epoch: AtomicU64::new(0),
            mu: Mutex::new(BroadcastPayload {
                generation: 0,
                shutdown: false,
                poisoned: false,
                command: None,
                completed_ranks: 0,
                rank0_output: None,
                pool3_snapshots: Vec::new(),
                pool3_completed: None,
                kv_dma_bytes_per_op: Vec::new(),
                ssd_exported_ranks: 0,
                ssd_restored_tokens: None,
                first_error: None,
            }),
            work_cv: Condvar::new(),
            done_cv: Condvar::new(),
            idle_cv: Condvar::new(),
        }
    }
}

fn format_panic_payload(payload: &(dyn Any + Send)) -> String {
    if let Some(s) = payload.downcast_ref::<&str>() {
        (*s).to_string()
    } else if let Some(s) = payload.downcast_ref::<String>() {
        s.clone()
    } else {
        "non-string panic payload".to_string()
    }
}

fn poison_broadcast_state(shared: &BroadcastState, active_gen: u64, msg: String) {
    shared.poisoned.store(true, Ordering::Release);
    if active_gen > 0 {
        shared.failed_gen.store(active_gen, Ordering::Release);
    }
    shared.alloc_barrier.abort_all();
    shared.graph_consensus.abort_all();
    {
        let mut guard = shared.mu.lock();
        guard.poisoned = true;
        if guard.first_error.is_none() {
            guard.first_error = Some(msg);
        }
    }
    shared.done_cv.notify_all();
    shared.idle_cv.notify_all();
    shared.work_cv.notify_all();
}

struct WorkerPanicGuard<'a> {
    shared: &'a BroadcastState,
    rank: u32,
    device_id: i32,
    active_gen: u64,
    disarmed: bool,
}

impl<'a> WorkerPanicGuard<'a> {
    fn new(shared: &'a BroadcastState, rank: u32, device_id: i32) -> Self {
        Self {
            shared,
            rank,
            device_id,
            active_gen: 0,
            disarmed: false,
        }
    }

    fn set_active_gen(&mut self, step_gen: u64) {
        self.active_gen = step_gen;
    }

    fn disarm(&mut self) {
        self.disarmed = true;
    }
}

impl Drop for WorkerPanicGuard<'_> {
    fn drop(&mut self) {
        if !self.disarmed {
            poison_broadcast_state(
                self.shared,
                self.active_gen,
                format!(
                    "rank={} dev={}: worker thread panicked or exited unexpectedly",
                    self.rank, self.device_id
                ),
            );
        }
    }
}

struct WorkerInitInfo {
    blocking_sync_enabled: bool,
    allocated_kv_blocks: Option<u64>,
    weights_vram_bytes: u64,
    kv_vram_bytes: u64,
    kv_block_payload_bytes_per_rank: usize,
    pack_cache_status: Option<PackCacheStatus>,
}

/// Handle representing one dedicated GPU worker thread within a `WorkerPool`.
pub struct GpuWorkerThread {
    rank: u32,
    device_id: i32,
    topology: RankTopologyInfo,
    blocking_sync_enabled: bool,
    allocated_kv_blocks: Option<u64>,
    weights_vram_bytes: u64,
    kv_vram_bytes: u64,
    kv_block_payload_bytes_per_rank: usize,
    join_handle: Option<JoinHandle<()>>,
}

impl std::fmt::Debug for GpuWorkerThread {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GpuWorkerThread")
            .field("rank", &self.rank)
            .field("device_id", &self.device_id)
            .field("pix_group_size", &self.topology.pix_group_size)
            .field("pix_group_id", &self.topology.pix_group_id)
            .field("node_group_id", &self.topology.node_group_id)
            .field("dcp_group_id", &self.topology.dcp_group_id)
            .field("blocking_sync_enabled", &self.blocking_sync_enabled)
            .field("allocated_kv_blocks", &self.allocated_kv_blocks)
            .field("weights_vram_mib", &(self.weights_vram_bytes / (1024 * 1024)))
            .field("kv_vram_mib", &(self.kv_vram_bytes / (1024 * 1024)))
            .field("alive", &self.join_handle.is_some())
            .finish()
    }
}

impl GpuWorkerThread {
    pub fn rank(&self) -> u32 {
        self.rank
    }

    pub fn device_id(&self) -> i32 {
        self.device_id
    }

    pub fn topology(&self) -> &RankTopologyInfo {
        &self.topology
    }

    pub fn pix_group_size(&self) -> u32 {
        self.topology.pix_group_size
    }

    pub fn pix_group_id(&self) -> u32 {
        self.topology.pix_group_id
    }

    pub fn node_group_id(&self) -> u32 {
        self.topology.node_group_id
    }

    pub fn dcp_group_id(&self) -> u32 {
        self.topology.dcp_group_id
    }

    pub fn dcp_rank(&self) -> u32 {
        self.topology.dcp_rank
    }

    pub fn blocking_sync_enabled(&self) -> bool {
        self.blocking_sync_enabled
    }

    pub fn allocated_kv_blocks(&self) -> Option<u64> {
        self.allocated_kv_blocks
    }

    pub fn weights_vram_bytes(&self) -> u64 {
        self.weights_vram_bytes
    }

    pub fn kv_vram_bytes(&self) -> u64 {
        self.kv_vram_bytes
    }

    pub fn kv_block_payload_bytes_per_rank(&self) -> usize {
        self.kv_block_payload_bytes_per_rank
    }

    pub(crate) fn join(&mut self) {
        if let Some(handle) = self.join_handle.take() {
            let _ = handle.join();
        }
    }
}

/// Single-process N-GPU TP worker pool broadcasting `Arc<StepPlan>` across `N` GPU threads.
pub struct WorkerPool {
    device_ids: Vec<i32>,
    p2p_topology: P2pTopologyMatrix,
    domain_topology: P2pDomainTopology,
    shared: Arc<BroadcastState>,
    workers: Vec<GpuWorkerThread>,
    min_allocated_kv_blocks: Option<u64>,
    kv_block_payload_bytes_per_rank: usize,
    pack_cache_status: Option<PackCacheStatus>,
    vision_embed_cache: RwLock<Option<Arc<VisionEmbedCache>>>,
    worker_spin_us: u64,
    shut_down: AtomicBool,
}

impl std::fmt::Debug for WorkerPool {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WorkerPool")
            .field("device_ids", &self.device_ids)
            .field("pix_group_size", &self.domain_topology.pix_group_size)
            .field("node_group_count", &self.domain_topology.node_group_count)
            .field("dual_root_complex", &self.domain_topology.dual_root_complex)
            .field("generation", &self.current_generation())
            .field("sleeping_workers", &self.sleeping_worker_count())
            .finish()
    }
}

impl Drop for WorkerPool {
    fn drop(&mut self) {
        self.shutdown();
    }
}

/// A GPU snapshot is exposed to routing only when every rank publishes the generation.
/// SSD exports keep their asynchronous any-rank acknowledgement contract.
fn checkpoint_export_admitted(key: &str, admitted: usize, world_size: usize) -> bool {
    if key.starts_with("gpu:") {
        world_size > 0 && admitted == world_size
    } else {
        admitted > 0
    }
}

#[derive(Clone, Default)]
pub(crate) struct RankCaches {
    pub pool3: Arc<std::sync::Mutex<sm75_models::qwen4_full::Pool3HostCache>>,
    pub active: Option<Arc<sm75_models::peer_kv::ActiveTier>>,
    pub peer: Option<Arc<sm75_models::peer_kv::PeerKv>>,
}

#[cfg(test)]
mod tests;
