//! Lockstep CUDA allocation barriers and decode graph capture consensus.

use parking_lot::{Condvar, Mutex};
use sm75_core::{Result, Sm75Error};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, Ordering};

pub(super) struct LockstepBarrierInner {
    pub(super) phase_gen: u64,
    pub(super) arrived: usize,
    pub(super) arrived_step_gen: u64,
    pub(super) aborted: bool,
    pub(super) aborted_gen: u64,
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
pub(super) struct GraphConsensus {
    pub(super) agreed_key: Option<usize>,
    pub(super) diverged: bool,
    pub(super) any_needs_warmup: bool,
    pub(super) any_needs_bucket_warmup: bool,
    pub(super) any_needs_capture: bool,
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

pub(super) struct GraphConsensusInner {
    pub(super) phase_gen: u64,
    pub(super) step_gen: u64,
    pub(super) arrived: usize,
    pub(super) proposed_key: Option<usize>,
    pub(super) diverged: bool,
    pub(super) any_needs_warmup: bool,
    pub(super) any_needs_bucket_warmup: bool,
    pub(super) any_needs_capture: bool,
    pub(super) last_result: GraphConsensus,
    pub(super) aborted: bool,
    pub(super) aborted_gen: u64,
}

/// Poison-aware cross-rank consensus barrier ensuring all TP ranks agree on the exact same
/// `Some(bucket_key)` before entering CUDA Graph warmup/capture/replay (otherwise all ranks
/// fall back to eager together so no rank can ever deadlock in `alloc_barrier`).
pub(super) struct GraphConsensusBarrier {
    pub(super) world_size: usize,
    pub(super) mu: Mutex<GraphConsensusInner>,
    pub(super) cv: Condvar,
}

impl GraphConsensusBarrier {
    pub(super) fn new(world_size: usize) -> Self {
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

    pub(super) fn abort_gen(&self, step_gen: u64) {
        let mut inner = self.mu.lock();
        if step_gen > 0 {
            inner.aborted_gen = step_gen;
        }
        self.cv.notify_all();
    }

    pub(super) fn abort_all(&self) {
        let mut inner = self.mu.lock();
        inner.aborted = true;
        self.cv.notify_all();
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn agree(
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
