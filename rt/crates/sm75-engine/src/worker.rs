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

use parking_lot::{Condvar, Mutex, RwLock};
use sm75_core::{
    DecodedImage, ForwardOutput, GrammarMaskHook, KvBlockDmaOp, ModelArch, PackCacheStatus,
    Pool3OpKind, Result, SamplingParams, SequenceStep, Sm75Config, Sm75Error, StepPlan,
    DEFAULT_PLE_PAD_TOKEN_ID,
};
use sm75_cuda::{
    BlockingSyncGuard, CudaRuntime, NcclComm, P2pTopologyMatrix, ThreadLocalCudaGraph,
};
use sm75_loader::PinnedEngramTable;
use sm75_models::{
    build_model, build_real_model, KvPoolAddrs, ModelExecutionContext, RealPleDiskTable,
    Sm75AotLibrary, TpSyncState,
};
use sm75_vision::{
    spawn_preencode_vision, Qwen3VisionTransformer, VisionEmbedCache, VisionPreencodeHandle,
};
use std::any::Any;
use std::collections::HashSet;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{mpsc as std_mpsc, Arc};
use std::thread::{self, JoinHandle};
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

struct LockstepBarrierInner {
    phase_gen: u64,
    arrived: usize,
    arrived_step_gen: u64,
    aborted: bool,
    aborted_gen: u64,
}

/// Poison-aware reusable cross-rank dual barrier for `#2032` lockstep CUDA allocation,
/// workspace warmup, and CUDA Graph capture (prevents 4/8-GPU `libcuda` global write-lock
/// deadlocks against peer P2P kernels and never hangs on rank error or panic).
pub struct LockstepAllocBarrier {
    world_size: usize,
    mu: Mutex<LockstepBarrierInner>,
    cv: Condvar,
}

impl LockstepAllocBarrier {
    pub fn new(world_size: usize) -> Self {
        Self {
            world_size: world_size.max(1),
            mu: Mutex::new(LockstepBarrierInner {
                phase_gen: 0,
                arrived: 0,
                arrived_step_gen: 0,
                aborted: false,
                aborted_gen: 0,
            }),
            cv: Condvar::new(),
        }
    }

    pub fn world_size(&self) -> usize {
        self.world_size
    }

    /// Wake all waiters for `step_gen` with an error (used on recoverable per-rank failure).
    pub fn abort_gen(&self, step_gen: u64) {
        let mut inner = self.mu.lock();
        if step_gen > 0 {
            inner.aborted_gen = step_gen;
        }
        self.cv.notify_all();
    }

    /// Permanently abort the barrier and wake all waiters (used on worker panic or shutdown).
    pub fn abort_all(&self) {
        let mut inner = self.mu.lock();
        inner.aborted = true;
        self.cv.notify_all();
    }

    /// Wait until all `world_size` ranks reach this barrier phase, or return `Err` immediately
    /// if the barrier was aborted, poisoned, or shut down.
    pub fn wait_phase(
        &self,
        step_gen: u64,
        poisoned: &AtomicBool,
        shutdown: &AtomicBool,
    ) -> Result<()> {
        if poisoned.load(Ordering::Acquire) || shutdown.load(Ordering::Acquire) {
            return Err(Sm75Error::Internal(
                "lockstep CUDA alloc barrier aborted (poisoned or shutting down)".to_string(),
            ));
        }
        if self.world_size <= 1 {
            let inner = self.mu.lock();
            if inner.aborted || (step_gen > 0 && inner.aborted_gen == step_gen) {
                return Err(Sm75Error::Internal(format!(
                    "lockstep CUDA alloc barrier aborted for step_gen={step_gen}"
                )));
            }
            return Ok(());
        }

        let mut inner = self.mu.lock();
        if inner.aborted
            || (step_gen > 0 && inner.aborted_gen == step_gen)
            || poisoned.load(Ordering::Acquire)
            || shutdown.load(Ordering::Acquire)
        {
            return Err(Sm75Error::Internal(format!(
                "lockstep CUDA alloc barrier aborted for step_gen={step_gen}"
            )));
        }
        if step_gen > inner.arrived_step_gen {
            inner.arrived = 0;
            inner.arrived_step_gen = step_gen;
        }
        let my_phase = inner.phase_gen;
        inner.arrived += 1;
        if inner.arrived == self.world_size {
            inner.arrived = 0;
            inner.phase_gen = inner.phase_gen.wrapping_add(1);
            self.cv.notify_all();
            return Ok(());
        }
        while inner.phase_gen == my_phase {
            if inner.aborted
                || (step_gen > 0 && inner.aborted_gen == step_gen)
                || poisoned.load(Ordering::Acquire)
                || shutdown.load(Ordering::Acquire)
            {
                if inner.arrived_step_gen == step_gen {
                    inner.arrived = inner.arrived.saturating_sub(1);
                }
                return Err(Sm75Error::Internal(format!(
                    "lockstep CUDA alloc barrier aborted for step_gen={step_gen}"
                )));
            }
            self.cv.wait(&mut inner);
        }
        Ok(())
    }
}

/// `#2032` lockstep CUDA allocation / warmup / graph-capture wrapper with dual barriers:
/// 1. Pre-barrier: wait for every TP rank to leave P2P kernels.
/// 2. Execute `op()` under panic unwinding protection (aborting peers on error or panic).
/// 3. Post-barrier: wait for every TP rank to finish before any rank resumes P2P kernels.
pub fn run_lockstep_cuda_alloc<T, F>(
    barrier: &LockstepAllocBarrier,
    step_gen: u64,
    poisoned: &AtomicBool,
    shutdown: &AtomicBool,
    op: F,
) -> Result<T>
where
    F: FnOnce() -> Result<T>,
{
    barrier.wait_phase(step_gen, poisoned, shutdown)?;
    let res = catch_unwind(AssertUnwindSafe(op));
    match res {
        Ok(inner_res) => {
            if inner_res.is_err() {
                barrier.abort_gen(step_gen);
            }
            let post_res = barrier.wait_phase(step_gen, poisoned, shutdown);
            match inner_res {
                Ok(val) => {
                    post_res?;
                    Ok(val)
                }
                Err(err) => Err(err),
            }
        }
        Err(panic_payload) => {
            poisoned.store(true, Ordering::Release);
            barrier.abort_all();
            std::panic::resume_unwind(panic_payload);
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct GraphConsensus {
    agreed_key: Option<usize>,
    diverged: bool,
    any_needs_warmup: bool,
    any_needs_bucket_warmup: bool,
    any_needs_capture: bool,
}

impl GraphConsensus {
    const fn empty(diverged: bool) -> Self {
        Self {
            agreed_key: None,
            diverged,
            any_needs_warmup: false,
            any_needs_bucket_warmup: false,
            any_needs_capture: false,
        }
    }
}

struct GraphConsensusInner {
    phase_gen: u64,
    step_gen: u64,
    arrived: usize,
    proposed_key: Option<usize>,
    diverged: bool,
    any_needs_warmup: bool,
    any_needs_bucket_warmup: bool,
    any_needs_capture: bool,
    last_result: GraphConsensus,
    aborted: bool,
    aborted_gen: u64,
}

/// Poison-aware cross-rank consensus barrier ensuring all TP ranks agree on the exact same
/// `Some(bucket_key)` before entering CUDA Graph warmup/capture/replay (otherwise all ranks
/// fall back to eager together so no rank can ever deadlock in `alloc_barrier`).
struct GraphConsensusBarrier {
    world_size: usize,
    mu: Mutex<GraphConsensusInner>,
    cv: Condvar,
}

impl GraphConsensusBarrier {
    fn new(world_size: usize) -> Self {
        Self {
            world_size: world_size.max(1),
            mu: Mutex::new(GraphConsensusInner {
                phase_gen: 0,
                step_gen: 0,
                arrived: 0,
                proposed_key: None,
                diverged: false,
                any_needs_warmup: false,
                any_needs_bucket_warmup: false,
                any_needs_capture: false,
                last_result: GraphConsensus::empty(false),
                aborted: false,
                aborted_gen: 0,
            }),
            cv: Condvar::new(),
        }
    }

    fn abort_gen(&self, step_gen: u64) {
        let mut inner = self.mu.lock();
        if step_gen > 0 {
            inner.aborted_gen = step_gen;
        }
        self.cv.notify_all();
    }

    fn abort_all(&self) {
        let mut inner = self.mu.lock();
        inner.aborted = true;
        self.cv.notify_all();
    }

    #[allow(clippy::too_many_arguments)]
    fn agree(
        &self,
        step_gen: u64,
        proposed_key: Option<usize>,
        needs_warmup: bool,
        needs_bucket_warmup: bool,
        needs_capture: bool,
        poisoned: &AtomicBool,
        shutdown: &AtomicBool,
    ) -> Result<GraphConsensus> {
        if poisoned.load(Ordering::Acquire) || shutdown.load(Ordering::Acquire) {
            return Err(Sm75Error::Internal(
                "graph consensus barrier aborted (poisoned or shutting down)".to_string(),
            ));
        }
        if self.world_size <= 1 {
            let inner = self.mu.lock();
            if inner.aborted || (step_gen > 0 && inner.aborted_gen == step_gen) {
                return Err(Sm75Error::Internal(format!(
                    "graph consensus barrier aborted for step_gen={step_gen}"
                )));
            }
            return Ok(if proposed_key.is_some() {
                GraphConsensus {
                    agreed_key: proposed_key,
                    diverged: false,
                    any_needs_warmup: needs_warmup,
                    any_needs_bucket_warmup: needs_bucket_warmup,
                    any_needs_capture: needs_capture,
                }
            } else {
                GraphConsensus::empty(false)
            });
        }

        let mut inner = self.mu.lock();
        if inner.aborted
            || (step_gen > 0 && inner.aborted_gen == step_gen)
            || poisoned.load(Ordering::Acquire)
            || shutdown.load(Ordering::Acquire)
        {
            return Err(Sm75Error::Internal(format!(
                "graph consensus barrier aborted for step_gen={step_gen}"
            )));
        }
        if step_gen > inner.step_gen {
            inner.step_gen = step_gen;
            inner.arrived = 0;
            inner.proposed_key = None;
            inner.diverged = false;
            inner.any_needs_warmup = false;
            inner.any_needs_bucket_warmup = false;
            inner.any_needs_capture = false;
        }
        if inner.arrived == 0 {
            inner.proposed_key = proposed_key;
            inner.diverged = false;
            inner.any_needs_warmup = needs_warmup;
            inner.any_needs_bucket_warmup = needs_bucket_warmup;
            inner.any_needs_capture = needs_capture;
        } else {
            if inner.proposed_key != proposed_key {
                inner.diverged = true;
            }
            inner.any_needs_warmup |= needs_warmup;
            inner.any_needs_bucket_warmup |= needs_bucket_warmup;
            inner.any_needs_capture |= needs_capture;
        }
        let my_phase = inner.phase_gen;
        inner.arrived += 1;
        if inner.arrived == self.world_size {
            let agreed_key = if inner.diverged {
                None
            } else {
                inner.proposed_key
            };
            let result = if agreed_key.is_some() {
                GraphConsensus {
                    agreed_key,
                    diverged: false,
                    any_needs_warmup: inner.any_needs_warmup,
                    any_needs_bucket_warmup: inner.any_needs_bucket_warmup,
                    any_needs_capture: inner.any_needs_capture,
                }
            } else {
                GraphConsensus::empty(inner.diverged)
            };
            inner.last_result = result;
            inner.arrived = 0;
            inner.phase_gen = inner.phase_gen.wrapping_add(1);
            self.cv.notify_all();
            return Ok(result);
        }
        while inner.phase_gen == my_phase {
            if inner.aborted
                || (step_gen > 0 && inner.aborted_gen == step_gen)
                || poisoned.load(Ordering::Acquire)
                || shutdown.load(Ordering::Acquire)
            {
                if inner.step_gen == step_gen {
                    inner.arrived = inner.arrived.saturating_sub(1);
                }
                return Err(Sm75Error::Internal(format!(
                    "graph consensus barrier aborted for step_gen={step_gen}"
                )));
            }
            self.cv.wait(&mut inner);
        }
        Ok(inner.last_result)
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
    ssd_exported_any: bool,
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
                ssd_exported_any: false,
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

/// Interconnect tier connecting two TP ranks within a `WorkerPool`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum P2pLinkTier {
    SelfLink,
    /// Same Switchtec 4052 dual-GPU riser pair (e.g. `(0,1)`, `(2,3)`, `(4,5)`, `(6,7)`).
    SwitchtecPair,
    /// Same PCIe Root Complex / PIX domain (e.g. 4-GPU quad `[0..4]` or `[4..8]` on 8×T10).
    IntraPix,
    /// Connected across PCIe Root Complexes (e.g. `[0..4] <-> [4..8]` on 8×T10).
    CrossNode,
    /// Direct bidirectional P2P unavailable between this rank pair.
    NoDirectP2p,
}

/// Per-rank hierarchical PCIe / DCP topology descriptor exposed to backend kernels (`R2-05B`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RankTopologyInfo {
    pub rank: u32,
    pub device_id: i32,
    pub world_size: u32,
    pub pix_group_size: u32,
    pub pix_group_id: u32,
    pub pix_local_rank: u32,
    pub pix_peer_ranks: Vec<u32>,
    pub node_group_size: u32,
    pub node_group_count: u32,
    pub node_group_id: u32,
    /// Physical host PCIe root-complex hint (`device_id / 4` on 4-GPU-per-RC hosts).
    pub physical_node_group_id: u32,
    pub switchtec_pair_size: u32,
    pub dcp_size: u32,
    pub dcp_group_id: u32,
    pub dcp_rank: u32,
    pub dcp_peer_ranks: Vec<u32>,
    pub dcp_intra_pix: bool,
    pub dual_root_complex: bool,
    pub p2p_all_pairs_connected: bool,
    pub intra_pix_all_connected: bool,
    pub cross_node_all_connected: bool,
}

/// Probed 2-level `PIX + NODE` P2P domain topology for a `WorkerPool` (`4×T10` & `8×T10`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct P2pDomainTopology {
    pub device_ids: Vec<i32>,
    pub world_size: u32,
    pub pix_group_size: u32,
    pub node_group_size: u32,
    pub node_group_count: u32,
    pub switchtec_pair_size: u32,
    pub dcp_size: u32,
    pub dual_root_complex: bool,
    pub all_pairs_connected: bool,
    pub intra_pix_all_connected: bool,
    pub cross_node_all_connected: bool,
    pub dcp_intra_pix: bool,
    pub pix_groups: Vec<Vec<u32>>,
    pub node_groups: Vec<Vec<u32>>,
    pub dcp_groups: Vec<Vec<u32>>,
    pub ranks: Vec<RankTopologyInfo>,
    pub can_access_matrix: Vec<Vec<bool>>,
}

#[inline]
fn group_fully_connected(can_access: &[Vec<bool>], start: usize, size: usize) -> bool {
    let end = start + size;
    if end > can_access.len() {
        return false;
    }
    for i in start..end {
        for j in start..end {
            if i != j && (!can_access[i][j] || !can_access[j][i]) {
                return false;
            }
        }
    }
    true
}

#[inline]
fn all_groups_connected(can_access: &[Vec<bool>], group_size: usize) -> bool {
    let n = can_access.len();
    if group_size == 0 || n % group_size != 0 {
        return false;
    }
    (0..n)
        .step_by(group_size)
        .all(|start| group_fully_connected(can_access, start, group_size))
}

fn parse_pix_group_size_override(raw: Option<&str>) -> Option<u32> {
    raw.and_then(|s| s.trim().parse::<u32>().ok())
        .filter(|&v| v > 0 && v.is_power_of_two())
}

impl P2pDomainTopology {
    /// Derive `P2pDomainTopology` directly from an already-probed (and post-`enable_all_peers`)
    /// `P2pTopologyMatrix` so `p2p_all_pairs_connected` and `pix_group_size` are never stale (G03).
    pub fn from_topology_matrix(
        matrix: &P2pTopologyMatrix,
        dcp_size: u32,
        pix_group_override: Option<u32>,
    ) -> Result<Self> {
        let device_ids = matrix.device_ids();
        let n = device_ids.len();
        let mut can_access = vec![vec![false; n]; n];
        for i in 0..n {
            for j in 0..n {
                can_access[i][j] = matrix.can_access_peer(i, j);
            }
        }
        Self::from_can_access(device_ids, can_access, dcp_size, pix_group_override)
    }

    /// Probe `runtime`'s peer-access matrix once and derive the 2-level `PIX + NODE` domain
    /// topology aligned with `dcp_size` and optional `pix_group_override` (`SM75_PIX_GROUP_SIZE`).
    pub fn probe_with_override(
        runtime: &CudaRuntime,
        device_ids: &[i32],
        dcp_size: u32,
        pix_group_override: Option<u32>,
    ) -> Result<(P2pTopologyMatrix, Self)> {
        let probed = P2pTopologyMatrix::probe(runtime, device_ids)?;
        let domain = Self::from_topology_matrix(&probed, dcp_size, pix_group_override)?;
        // G03: Preserve `silicon_verified` matrix via `with_pix_group_size` instead of rebuilding via `from_adjacency`.
        let matrix = if domain.pix_group_size != probed.pix_group_size() {
            probed.with_pix_group_size(domain.pix_group_size as usize)
        } else {
            probed
        };
        Ok((matrix, domain))
    }

    /// Derive the 2-level `PIX + NODE` topology from an explicit `can_access` matrix.
    ///
    /// Rules:
    /// - `world_size == 8`: if both 4-GPU quads `[0..4]` and `[4..8]` are mutually P2P-connected,
    ///   defaults to `pix_group_size = 4`, `node_group_size = 4`, `node_group_count = 2`
    ///   (optimal 0.25x cross-RC `PIX4+NODE2` AllReduce and intra-RC Direct `DCP4`). Falls back
    ///   safely to `pix_group_size = 2` (4 Switchtec pairs) when quads lack intra-quad P2P, or `1`.
    /// - `world_size == 4`: preserves 4×T10 Switchtec `pix_group_size = 2` (`node_group_count = 1`),
    ///   keeping existing 4-GPU deployments and `DP=2 × TP4` islands 100% compatible.
    pub fn from_can_access(
        device_ids: &[i32],
        can_access: Vec<Vec<bool>>,
        dcp_size: u32,
        pix_group_override: Option<u32>,
    ) -> Result<Self> {
        let n = device_ids.len();
        if n == 0 {
            return Err(Sm75Error::InvalidConfig(
                "P2pDomainTopology requires at least 1 device".to_string(),
            ));
        }
        if can_access.len() != n || can_access.iter().any(|row| row.len() != n) {
            return Err(Sm75Error::InvalidConfig(format!(
                "P2pDomainTopology adjacency dimensions must be {n}x{n}"
            )));
        }
        let dcp = dcp_size.max(1);
        if (n as u32) % dcp != 0 {
            return Err(Sm75Error::InvalidConfig(format!(
                "topology.dcp={dcp} must divide worker world_size={n}"
            )));
        }

        let all_pairs_connected = (0..n).all(|i| (0..n).all(|j| can_access[i][j]));
        let pairs_ok = n >= 2 && n % 2 == 0 && all_groups_connected(&can_access, 2);
        let switchtec_pair_size = if pairs_ok { 2 } else { 1 };

        let (auto_pix, default_node_size, cross_node_all_connected, mut dual_root_complex) =
            match n {
                8 => {
                    let quads_ok = all_groups_connected(&can_access, 4);
                    let cross_quad_ok = (0..4)
                        .all(|i| (4..8).all(|j| can_access[i][j] && can_access[j][i]));
                    let pix = if quads_ok {
                        4u32
                    } else if pairs_ok {
                        2u32
                    } else {
                        1u32
                    };
                    let dual_rc = quads_ok || (pairs_ok && !cross_quad_ok);
                    (pix, 4u32, cross_quad_ok, dual_rc)
                }
                4 => {
                    let pix = if pairs_ok {
                        2u32
                    } else if all_pairs_connected {
                        4u32
                    } else {
                        1u32
                    };
                    (pix, 4u32, true, false)
                }
                2 => (if pairs_ok { 2u32 } else { 1u32 }, 2u32, true, false),
                1 => (1u32, 1u32, true, false),
                _ => {
                    let pix = if n >= 4 && n % 2 == 0 && pairs_ok {
                        2u32
                    } else if all_pairs_connected {
                        n as u32
                    } else {
                        1u32
                    };
                    (pix, n as u32, true, false)
                }
            };

        let pix_group_size = match pix_group_override {
            Some(ov)
                if ov > 0
                    && ov.is_power_of_two()
                    && (n as u32) % ov == 0
                    && all_groups_connected(&can_access, ov as usize) =>
            {
                ov
            }
            Some(ov) => {
                tracing::warn!(
                    world_size = n,
                    requested_pix_group_size = ov,
                    fallback_pix_group_size = auto_pix,
                    "ignoring SM75_PIX_GROUP_SIZE override unsupported by probed P2P matrix"
                );
                auto_pix
            }
            None => auto_pix,
        };

        let node_group_size = if pix_group_size > default_node_size {
            pix_group_size
        } else {
            default_node_size
        };
        let node_group_count = (n as u32) / node_group_size;
        if n == 8 && node_group_count != 2 {
            dual_root_complex = false;
        }
        let intra_pix_all_connected = all_groups_connected(&can_access, pix_group_size as usize);

        let pix_groups: Vec<Vec<u32>> = (0..n as u32)
            .step_by(pix_group_size as usize)
            .map(|start| (start..start + pix_group_size).collect())
            .collect();
        let node_groups: Vec<Vec<u32>> = (0..n as u32)
            .step_by(node_group_size as usize)
            .map(|start| (start..start + node_group_size).collect())
            .collect();
        let dcp_groups: Vec<Vec<u32>> = (0..n as u32)
            .step_by(dcp as usize)
            .map(|start| (start..start + dcp).collect())
            .collect();

        let dcp_intra_pix = dcp_groups.iter().all(|grp| {
            let first_pix = grp[0] / pix_group_size;
            grp.iter().all(|&r| r / pix_group_size == first_pix)
                && grp.iter().all(|&a| {
                    grp.iter().all(|&b| {
                        a == b
                            || (can_access[a as usize][b as usize]
                                && can_access[b as usize][a as usize])
                    })
                })
        });

        let mut ranks = Vec::with_capacity(n);
        for (rank_idx, &device_id) in device_ids.iter().enumerate() {
            let r = rank_idx as u32;
            let pix_group_id = r / pix_group_size;
            let pix_local_rank = r % pix_group_size;
            let node_group_id = r / node_group_size;
            let physical_node_group_id = if device_id >= 0 {
                (device_id as u32) / 4
            } else {
                0
            };
            let dcp_group_id = r / dcp;
            let dcp_rank = r % dcp;
            ranks.push(RankTopologyInfo {
                rank: r,
                device_id,
                world_size: n as u32,
                pix_group_size,
                pix_group_id,
                pix_local_rank,
                pix_peer_ranks: pix_groups[pix_group_id as usize].clone(),
                node_group_size,
                node_group_count,
                node_group_id,
                physical_node_group_id,
                switchtec_pair_size,
                dcp_size: dcp,
                dcp_group_id,
                dcp_rank,
                dcp_peer_ranks: dcp_groups[dcp_group_id as usize].clone(),
                dcp_intra_pix,
                dual_root_complex,
                p2p_all_pairs_connected: all_pairs_connected,
                intra_pix_all_connected,
                cross_node_all_connected,
            });
        }

        Ok(Self {
            device_ids: device_ids.to_vec(),
            world_size: n as u32,
            pix_group_size,
            node_group_size,
            node_group_count,
            switchtec_pair_size,
            dcp_size: dcp,
            dual_root_complex,
            all_pairs_connected,
            intra_pix_all_connected,
            cross_node_all_connected,
            dcp_intra_pix,
            pix_groups,
            node_groups,
            dcp_groups,
            ranks,
            can_access_matrix: can_access,
        })
    }

    pub fn rank_info(&self, rank: usize) -> Option<&RankTopologyInfo> {
        self.ranks.get(rank)
    }

    pub fn node_group_id(&self, rank: usize) -> Option<u32> {
        self.ranks.get(rank).map(|r| r.node_group_id)
    }

    pub fn pix_group_id(&self, rank: usize) -> Option<u32> {
        self.ranks.get(rank).map(|r| r.pix_group_id)
    }

    pub fn is_same_pix_group(&self, src_rank: usize, dst_rank: usize) -> bool {
        match (self.ranks.get(src_rank), self.ranks.get(dst_rank)) {
            (Some(a), Some(b)) => a.pix_group_id == b.pix_group_id,
            _ => false,
        }
    }

    pub fn is_same_node_group(&self, src_rank: usize, dst_rank: usize) -> bool {
        match (self.ranks.get(src_rank), self.ranks.get(dst_rank)) {
            (Some(a), Some(b)) => a.node_group_id == b.node_group_id,
            _ => false,
        }
    }

    pub fn peer_tier(&self, src_rank: usize, dst_rank: usize) -> P2pLinkTier {
        let n = self.world_size as usize;
        if src_rank >= n || dst_rank >= n {
            return P2pLinkTier::NoDirectP2p;
        }
        if src_rank == dst_rank {
            return P2pLinkTier::SelfLink;
        }
        if !self.can_access_matrix[src_rank][dst_rank]
            || !self.can_access_matrix[dst_rank][src_rank]
        {
            return P2pLinkTier::NoDirectP2p;
        }
        if self.switchtec_pair_size == 2 && src_rank / 2 == dst_rank / 2 {
            P2pLinkTier::SwitchtecPair
        } else if self.is_same_pix_group(src_rank, dst_rank) {
            P2pLinkTier::IntraPix
        } else {
            P2pLinkTier::CrossNode
        }
    }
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
        guard.ssd_exported_any = false;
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
        guard.command = Some(WorkerCommand::ExecutePool3Ops(Arc::new(ops.to_vec())));
        guard.completed_ranks = 0;
        guard.rank0_output = None;
        guard.pool3_completed = None;
        guard.kv_dma_bytes_per_op.clear();
        guard.ssd_exported_any = false;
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
        guard.ssd_exported_any = false;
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
        guard.ssd_exported_any = false;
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
    /// Returns `Ok(true)` if any rank admitted the export, `Ok(false)` on skip / backpressure.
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
    /// Returns `Ok(true)` if any rank admitted the export, `Ok(false)` on skip / backpressure.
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
        guard.ssd_exported_any = false;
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
        let exported = guard.ssd_exported_any;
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
        guard.ssd_exported_any = false;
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

impl Drop for WorkerPool {
    fn drop(&mut self) {
        self.shutdown();
    }
}

#[allow(clippy::too_many_arguments)]
fn worker_thread_main(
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
fn worker_thread_inner(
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
            WorkerCommand::ExecutePool3Ops(ops) => {
                let res = model.execute_pool3_ops(&ops);
                let is_cap_skip = matches!(res, Err(Sm75Error::CapacityUnavailable(_)));
                if res.is_err() && !is_cap_skip {
                    shared.alloc_barrier.abort_gen(seen_gen);
                }
                let mut guard = shared.mu.lock();
                match res {
                    Ok(done) => {
                        if let [Pool3OpKind::Evict { block_hash, .. }] = ops.as_slice() {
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
                let res = if is_pool3_ckpt_slot {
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
                        guard.ssd_exported_any |= admitted;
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
                let res = model.restore_ssd_v5_checkpoint(
                    &identity_key,
                    &checkpoint_key,
                    token_len,
                    &block_ids,
                    state_slot,
                    swa_ring_slot,
                );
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

#[cfg(test)]
mod tests {
    use super::*;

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
}

#[derive(Clone, Default)]
pub(crate) struct RankCaches {
    pub pool3: Arc<std::sync::Mutex<sm75_models::qwen4_full::Pool3HostCache>>,
    pub peer: Option<Arc<sm75_models::peer_kv::PeerKv>>,
}
