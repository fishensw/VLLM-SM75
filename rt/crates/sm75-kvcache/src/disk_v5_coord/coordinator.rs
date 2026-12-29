use super::{
    AdmitOutcome, BudgetLedger, DedupRegistration, DedupRegistry, HashPackPool, HashedChunk,
    PinnedSlotPool, SsdKvMetrics, SsdKvMetricsSnapshot, Terminal, TicketId, TicketState,
    DEFAULT_HASH_WORKERS, DEFAULT_MAX_TERMINAL_RECORDS, DEFAULT_SLOT_BYTES,
};
use crate::disk_v5::{sha256_hex, BlobRef, DiskCheckpointManifest, V5DiskPrefixStore};
use ahash::AHashMap;
use parking_lot::{Condvar, Mutex};
use sm75_core::config::SsdPrefixCacheConfig;
use sm75_core::{Result, Sm75Error};
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

/* ========================================================================= */
/* V5WriteCoordinator (single durable writer + 4-worker hash pool)           */
/* ========================================================================= */

type CompletionFn = Box<dyn FnOnce(Terminal) + Send>;

pub(super) struct TicketRecord {
    state: TicketState,
    dedup_key: String,
    reserved_bytes: u64,
    released: bool,
}

pub(super) struct TicketTable {
    pub(super) map: AHashMap<TicketId, TicketRecord>,
    terminal_order: VecDeque<TicketId>,
    max_terminal: usize,
}

impl TicketTable {
    fn new(max_terminal: usize) -> Self {
        Self {
            map: AHashMap::new(),
            terminal_order: VecDeque::new(),
            max_terminal: max_terminal.max(1),
        }
    }

    fn record_terminal(&mut self, ticket: TicketId) {
        self.terminal_order.push_back(ticket);
        while self.terminal_order.len() > self.max_terminal {
            if let Some(old) = self.terminal_order.pop_front() {
                if self
                    .map
                    .get(&old)
                    .is_some_and(|r| r.state.is_terminal())
                {
                    self.map.remove(&old);
                }
            }
        }
    }
}

struct WriteJob {
    ticket: TicketId,
    writer_id: u64,
    manifest: DiskCheckpointManifest,
    chunks: Vec<HashedChunk>,
    on_done: Option<CompletionFn>,
}

struct WriterQueueState {
    stopping: bool,
    drain_aborted: bool,
    queue: VecDeque<WriteJob>,
    active: bool,
    pending_hash: usize,
    drain_failures: u64,
}

/// Non-blocking inference-yielding write coordinator owning budget, semantic dedup,
/// 8-slot pinned pool, 4-worker `rayon` hash pool, and a single background durable writer.
pub struct V5WriteCoordinator {
    store: Option<Arc<V5DiskPrefixStore>>,
    budget: Arc<BudgetLedger>,
    pinned_slots: Arc<PinnedSlotPool>,
    dedup: Arc<DedupRegistry>,
    hash_pool: Arc<HashPackPool>,
    metrics: Arc<SsdKvMetrics>,
    hash_pack_mu: Mutex<()>,
    pub(super) tickets: Arc<Mutex<TicketTable>>,
    writer_state: Arc<Mutex<WriterQueueState>>,
    writer_cv: Arc<Condvar>,
    idle_cv: Arc<Condvar>,
    drained: AtomicBool,
    writer_handle: Mutex<Option<JoinHandle<()>>>,
}

impl std::fmt::Debug for V5WriteCoordinator {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("V5WriteCoordinator")
            .field("has_store", &self.store.is_some())
            .field("pinned_slots", &self.pinned_slots.capacity())
            .field("budget_limit", &self.budget.limit_bytes())
            .field("budget_in_use", &self.budget.in_use())
            .finish()
    }
}

impl V5WriteCoordinator {
    pub fn new(
        store: Option<Arc<V5DiskPrefixStore>>,
        config: &SsdPrefixCacheConfig,
        host_limit_bytes: u64,
    ) -> Result<Self> {
        let limit = host_limit_bytes.max(1);
        let quota = store
            .as_ref()
            .map_or_else(|| config.quota_bytes(), |s| s.quota_bytes());
        let budget = Arc::new(BudgetLedger::new(limit));
        let pinned_slots = Arc::new(PinnedSlotPool::new(
            config.ssd_cache_pinned_slots,
            DEFAULT_SLOT_BYTES,
        ));
        let dedup = Arc::new(DedupRegistry::new(1, 65_536));
        let hash_pool = Arc::new(HashPackPool::new(limit, DEFAULT_HASH_WORKERS)?);
        let metrics = Arc::new(SsdKvMetrics::new(quota));
        let tickets = Arc::new(Mutex::new(TicketTable::new(DEFAULT_MAX_TERMINAL_RECORDS)));
        let writer_state = Arc::new(Mutex::new(WriterQueueState {
            stopping: false,
            drain_aborted: false,
            queue: VecDeque::new(),
            active: false,
            pending_hash: 0,
            drain_failures: 0,
        }));
        let writer_cv = Arc::new(Condvar::new());
        let idle_cv = Arc::new(Condvar::new());

        let handle = {
            let store_c = store.clone();
            let budget_c = Arc::clone(&budget);
            let dedup_c = Arc::clone(&dedup);
            let metrics_c = Arc::clone(&metrics);
            let tickets_c = Arc::clone(&tickets);
            let ws_c = Arc::clone(&writer_state);
            let wcv_c = Arc::clone(&writer_cv);
            let icv_c = Arc::clone(&idle_cv);
            thread::Builder::new()
                .name("sm75-v5-writer".to_string())
                .spawn(move || {
                    writer_loop(
                        store_c, budget_c, dedup_c, metrics_c, tickets_c, ws_c, wcv_c, icv_c,
                    )
                })
                .map_err(|e| Sm75Error::Internal(format!("failed to spawn V5 writer thread: {e}")))?
        };

        Ok(Self {
            store,
            budget,
            pinned_slots,
            dedup,
            hash_pool,
            metrics,
            hash_pack_mu: Mutex::new(()),
            tickets,
            writer_state,
            writer_cv,
            idle_cv,
            drained: AtomicBool::new(false),
            writer_handle: Mutex::new(Some(handle)),
        })
    }

    /// Non-blocking admission check. NEVER waits for I/O, queue, fsync, or pinned slots.
    pub fn try_admit(
        &self,
        ticket: TicketId,
        key: &str,
        estimated_bytes: u64,
        descriptor: &str,
    ) -> (AdmitOutcome, TicketId) {
        if self.writer_state.lock().stopping {
            return (AdmitOutcome::Stopping, ticket);
        }
        let (reg, owner) = self.dedup.register(key, descriptor, ticket);
        match reg {
            DedupRegistration::Durable => return (AdmitOutcome::AlreadyDurable, ticket),
            DedupRegistration::Conflict => return (AdmitOutcome::Conflict, owner),
            DedupRegistration::Joined => return (AdmitOutcome::Joined, owner),
            DedupRegistration::Owner => {}
        }
        if !self.budget.try_acquire(estimated_bytes) {
            let _ = self.dedup.complete(key, false, ticket);
            self.metrics.record_quota_skip();
            return (AdmitOutcome::CapacityUnavailable, ticket);
        }
        self.tickets.lock().map.insert(
            ticket,
            TicketRecord {
                state: TicketState::Admitted,
                dedup_key: key.to_string(),
                reserved_bytes: estimated_bytes,
                released: false,
            },
        );
        (AdmitOutcome::Accepted, ticket)
    }

    /// Convenience wrapper returning `Sm75Error::CapacityUnavailable` on non-destructive denial.
    pub fn try_admit_or_err(
        &self,
        ticket: TicketId,
        key: &str,
        estimated_bytes: u64,
        descriptor: &str,
    ) -> Result<AdmitOutcome> {
        let (outcome, _) = self.try_admit(ticket, key, estimated_bytes, descriptor);
        match outcome {
            AdmitOutcome::CapacityUnavailable => Err(Sm75Error::CapacityUnavailable(format!(
                "SSD V5 write admission denied (key={key}, est_bytes={estimated_bytes})"
            ))),
            AdmitOutcome::Stopping => Err(Sm75Error::CapacityUnavailable(
                "SSD V5 write coordinator stopping".to_string(),
            )),
            AdmitOutcome::Conflict => Err(Sm75Error::InvalidConfig(format!(
                "SSD V5 semantic dedup conflict for key={key}"
            ))),
            other => Ok(other),
        }
    }

    /// Advance a ticket's lifecycle state, rejecting illegal regressions after `Durable`/`Recovering`.
    pub fn transition_state(&self, ticket: TicketId, next: TicketState) -> Result<()> {
        transition_ticket_state(&self.tickets, ticket, next)
    }

    /// Serialized multi-rank helper that hashes `payloads` on the 4-worker `HashPackPool`
    /// and returns ordered `HashedChunk`s exclusively for `ticket` without cross-rank stealing.
    pub fn hash_pack_ordered(
        &self,
        ticket: TicketId,
        payloads: Vec<Vec<u8>>,
    ) -> Result<Vec<HashedChunk>> {
        let _guard = self.hash_pack_mu.lock();
        self.hash_pool.hash_pack_ordered(ticket, payloads)
    }

    /// Truly non-blocking async entry point (Contract `C-401`): hands raw D2H `payloads`
    /// to the background `HashPackPool` and returns immediately without acquiring `hash_pack_mu`
    /// or stalling GPU worker threads on SHA-256.
    ///
    /// Once all chunks are hashed in exact input order, `build_manifest` constructs the
    /// `DiskCheckpointManifest` from the ordered `&[BlobRef]` slice and enqueues the durable
    /// `WriteJob` onto `sm75-v5-writer`. Staging backpressure is enforced against `hash_pool`
    /// (in addition to `try_admit`'s `BudgetLedger` reservation), `shutdown_drain` waits for all
    /// pending raw hashes to finish and flush, and any error/cancellation/panic deterministically
    /// releases `hash_pool`, `BudgetLedger`, and `DedupRegistry`.
    pub fn submit_raw_rank_payload<F>(
        &self,
        ticket: TicketId,
        writer_id: u64,
        payloads: Vec<Vec<u8>>,
        build_manifest: F,
        on_done: Option<Box<dyn FnOnce(Terminal) + Send>>,
    ) -> Result<()>
    where
        F: FnOnce(&[BlobRef]) -> Result<DiskCheckpointManifest> + Send + 'static,
    {
        transition_ticket_state(&self.tickets, ticket, TicketState::Hashing)?;
        if payloads.iter().any(|p| p.is_empty()) {
            complete_ticket_if_non_terminal(
                &self.tickets,
                &self.budget,
                &self.dedup,
                ticket,
                Terminal::Failed,
            );
            return Err(Sm75Error::InvalidConfig(
                "submit_raw_rank_payload received empty chunk".to_string(),
            ));
        }
        let batch_bytes: u64 = match payloads
            .iter()
            .try_fold(0u64, |acc, p| acc.checked_add(p.len() as u64))
        {
            Some(total) => total,
            None => {
                complete_ticket_if_non_terminal(
                    &self.tickets,
                    &self.budget,
                    &self.dedup,
                    ticket,
                    Terminal::Failed,
                );
                return Err(Sm75Error::InvalidConfig(
                    "submit_raw_rank_payload batch size overflow".to_string(),
                ));
            }
        };

        {
            let mut ws = self.writer_state.lock();
            if ws.stopping {
                drop(ws);
                complete_ticket_if_non_terminal(
                    &self.tickets,
                    &self.budget,
                    &self.dedup,
                    ticket,
                    Terminal::Cancelled,
                );
                return Err(Sm75Error::CapacityUnavailable(
                    "v5_writer_stopping".to_string(),
                ));
            }
            ws.pending_hash = ws.pending_hash.saturating_add(1);
        }

        if let Err(err) = self.hash_pool.try_reserve_raw(batch_bytes) {
            {
                let mut ws = self.writer_state.lock();
                ws.pending_hash = ws.pending_hash.saturating_sub(1);
                self.writer_cv.notify_all();
                self.idle_cv.notify_all();
            }
            complete_ticket_if_non_terminal(
                &self.tickets,
                &self.budget,
                &self.dedup,
                ticket,
                Terminal::Cancelled,
            );
            return Err(err);
        }

        let hash_pool_c = Arc::clone(&self.hash_pool);
        let budget_c = Arc::clone(&self.budget);
        let dedup_c = Arc::clone(&self.dedup);
        let tickets_c = Arc::clone(&self.tickets);
        let ws_c = Arc::clone(&self.writer_state);
        let wcv_c = Arc::clone(&self.writer_cv);
        let icv_c = Arc::clone(&self.idle_cv);

        self.hash_pool.pool.spawn(move || {
            let mut guard = RawHashGuard {
                active: true,
                hash_reserved: true,
                ticket,
                batch_bytes,
                hash_pool: hash_pool_c,
                budget: budget_c,
                dedup: dedup_c,
                tickets: tickets_c,
                writer_state: ws_c,
                writer_cv: wcv_c,
                idle_cv: icv_c,
                on_done,
                terminal: Terminal::Failed,
                count_failure: true,
            };

            let chunks: Vec<HashedChunk> = if payloads.is_empty() {
                Vec::new()
            } else {
                use rayon::prelude::*;
                payloads
                    .into_par_iter()
                    .map(|p| {
                        let digest = sha256_hex(&p);
                        HashedChunk::new_hashed(digest, p)
                    })
                    .collect()
            };
            let refs: Vec<BlobRef> = chunks
                .iter()
                .map(|c| BlobRef::new(c.digest().to_string(), c.bytes() as u64))
                .collect();
            let manifest = match build_manifest(&refs) {
                Ok(m) => m,
                Err(err) => {
                    tracing::warn!(ticket = ?ticket, error = %err, "V5 async manifest build failed");
                    return;
                }
            };
            if transition_ticket_state(&guard.tickets, ticket, TicketState::Prepared).is_err() {
                guard.terminal = Terminal::Cancelled;
                guard.count_failure = false;
                return;
            }

            guard.release_hash_once();
            let mut ws = guard.writer_state.lock();
            if ws.drain_aborted {
                drop(ws);
                guard.terminal = Terminal::Cancelled;
                guard.count_failure = false;
                return;
            }
            ws.pending_hash = ws.pending_hash.saturating_sub(1);
            ws.queue.push_back(WriteJob {
                ticket,
                writer_id,
                manifest,
                chunks,
                on_done: guard.on_done.take(),
            });
            guard.active = false;
            guard.writer_cv.notify_one();
            guard.idle_cv.notify_all();
        });

        Ok(())
    }

    /// Non-blocking enqueue of prepared `HashedChunk`s to the single background durable writer.
    pub fn enqueue_prepared(
        &self,
        ticket: TicketId,
        writer_id: u64,
        manifest: DiskCheckpointManifest,
        chunks: Vec<HashedChunk>,
        on_done: Option<CompletionFn>,
    ) -> Result<()> {
        if chunks.iter().any(|c| !c.is_valid()) {
            return Err(Sm75Error::InvalidConfig(
                "enqueue_prepared received invalid or already-consumed HashedChunk".to_string(),
            ));
        }
        self.transition_state(ticket, TicketState::Prepared)?;
        let mut ws = self.writer_state.lock();
        if ws.stopping {
            drop(ws);
            self.complete_ticket(ticket, Terminal::Cancelled);
            return Err(Sm75Error::CapacityUnavailable(
                "v5_writer_stopping".to_string(),
            ));
        }
        ws.queue.push_back(WriteJob {
            ticket,
            writer_id,
            manifest,
            chunks,
            on_done,
        });
        self.writer_cv.notify_one();
        Ok(())
    }

    /// Finalize a ticket in `terminal` state, always releasing host budget credits and dedup waiters.
    pub fn complete_ticket(&self, ticket: TicketId, terminal: Terminal) {
        complete_ticket_inner(&self.tickets, &self.budget, &self.dedup, ticket, terminal);
    }

    /// Stop accepting new work and drain queued/in-flight commits within `timeout_ms`.
    /// Returns `false` if queued jobs had to be abandoned on timeout (never partial commits!).
    pub fn shutdown_drain(&self, timeout_ms: u64) -> bool {
        let (abandoned, had_failures, hash_timed_out) = {
            let mut ws = self.writer_state.lock();
            ws.stopping = true;
            self.writer_cv.notify_all();
            let deadline = Instant::now() + Duration::from_millis(timeout_ms);
            while (!ws.queue.is_empty() || ws.active || ws.pending_hash > 0)
                && Instant::now() < deadline
            {
                let rem = deadline.saturating_duration_since(Instant::now());
                let _ = self.idle_cv.wait_for(&mut ws, rem);
            }
            let hash_timed_out = ws.pending_hash > 0;
            if hash_timed_out {
                ws.drain_aborted = true;
                self.writer_cv.notify_all();
            }
            let abandoned: Vec<WriteJob> = ws.queue.drain(..).collect();
            while ws.active {
                self.idle_cv.wait(&mut ws);
            }
            let had_failures = ws.drain_failures > 0;
            ws.drain_failures = 0;
            (abandoned, had_failures, hash_timed_out)
        };
        self.hash_pool.stop();

        let timed_out = !abandoned.is_empty() || hash_timed_out;
        for job in abandoned {
            complete_ticket_inner(
                &self.tickets,
                &self.budget,
                &self.dedup,
                job.ticket,
                Terminal::Cancelled,
            );
            if let Some(cb) = job.on_done {
                cb(Terminal::Cancelled);
            }
        }
        if let Some(handle) = self.writer_handle.lock().take() {
            let _ = handle.join();
        }
        self.drained.store(true, Ordering::Release);
        !timed_out && !had_failures
    }

    pub fn ticket_state(&self, ticket: TicketId) -> Option<TicketState> {
        self.tickets.lock().map.get(&ticket).map(|r| r.state)
    }

    pub fn host_credits_in_use(&self) -> u64 {
        self.budget.in_use()
    }

    pub fn budget(&self) -> &Arc<BudgetLedger> {
        &self.budget
    }

    pub fn pinned_slots(&self) -> &Arc<PinnedSlotPool> {
        &self.pinned_slots
    }

    pub fn dedup(&self) -> &Arc<DedupRegistry> {
        &self.dedup
    }

    pub fn hash_pool(&self) -> &Arc<HashPackPool> {
        &self.hash_pool
    }

    pub fn metrics(&self) -> &Arc<SsdKvMetrics> {
        &self.metrics
    }

    pub fn metrics_snapshot(&self) -> SsdKvMetricsSnapshot {
        if let Some(ref store) = self.store {
            let prof = store.profile();
            self.metrics.set_usage(prof.used_bytes, prof.quota_bytes);
        }
        self.metrics.snapshot()
    }
}

impl Drop for V5WriteCoordinator {
    fn drop(&mut self) {
        if !self.drained.load(Ordering::Acquire) {
            let _ = self.shutdown_drain(5_000);
        }
    }
}

fn transition_ticket_state(
    tickets: &Mutex<TicketTable>,
    ticket: TicketId,
    next: TicketState,
) -> Result<()> {
    let mut table = tickets.lock();
    let Some(rec) = table.map.get_mut(&ticket) else {
        return Err(Sm75Error::InvalidConfig(format!(
            "unknown ticket {ticket:?}"
        )));
    };
    if rec.state.is_terminal() {
        return Err(Sm75Error::InvalidConfig(format!(
            "ticket {ticket:?} already in terminal state {:?}",
            rec.state
        )));
    }
    if !rec.state.is_retryable_as_new_append() && next.is_retryable_as_new_append() {
        return Err(Sm75Error::Internal(format!(
            "refusing illegal regression {:?} -> {:?} for durable ticket {ticket:?}",
            rec.state, next
        )));
    }
    rec.state = next;
    Ok(())
}

fn complete_ticket_if_non_terminal(
    tickets: &Mutex<TicketTable>,
    budget: &BudgetLedger,
    dedup: &DedupRegistry,
    ticket: TicketId,
    terminal: Terminal,
) {
    let info = {
        let mut table = tickets.lock();
        let Some(rec) = table.map.get_mut(&ticket) else {
            return;
        };
        let was_terminal = rec.state.is_terminal();
        if !was_terminal {
            rec.state = match terminal {
                Terminal::Committed => TicketState::Committed,
                Terminal::Failed => TicketState::Failed,
                Terminal::Cancelled => TicketState::Cancelled,
            };
        }
        let committed = rec.state == TicketState::Committed;
        let release_info = if rec.released {
            None
        } else {
            rec.released = true;
            Some((rec.dedup_key.clone(), rec.reserved_bytes, committed))
        };
        if !was_terminal {
            table.record_terminal(ticket);
        }
        release_info
    };
    if let Some((dedup_key, reserved_bytes, committed)) = info {
        let _waiters = dedup.complete(&dedup_key, committed, ticket);
        budget.release(reserved_bytes);
    }
}

struct PendingHashDrop<'a> {
    writer_state: &'a Mutex<WriterQueueState>,
    writer_cv: &'a Condvar,
    idle_cv: &'a Condvar,
    count_failure: bool,
}

impl Drop for PendingHashDrop<'_> {
    fn drop(&mut self) {
        let mut ws = self.writer_state.lock();
        ws.pending_hash = ws.pending_hash.saturating_sub(1);
        if self.count_failure {
            ws.drain_failures = ws.drain_failures.saturating_add(1);
        }
        self.writer_cv.notify_all();
        self.idle_cv.notify_all();
    }
}

struct RawHashGuard {
    active: bool,
    hash_reserved: bool,
    ticket: TicketId,
    batch_bytes: u64,
    hash_pool: Arc<HashPackPool>,
    budget: Arc<BudgetLedger>,
    dedup: Arc<DedupRegistry>,
    tickets: Arc<Mutex<TicketTable>>,
    writer_state: Arc<Mutex<WriterQueueState>>,
    writer_cv: Arc<Condvar>,
    idle_cv: Arc<Condvar>,
    on_done: Option<CompletionFn>,
    terminal: Terminal,
    count_failure: bool,
}

impl RawHashGuard {
    fn release_hash_once(&mut self) {
        if self.hash_reserved {
            self.hash_reserved = false;
            self.hash_pool.release_raw(self.batch_bytes);
        }
    }
}

impl Drop for RawHashGuard {
    fn drop(&mut self) {
        if !self.active {
            return;
        }
        self.active = false;
        self.release_hash_once();
        let _pending_drop = PendingHashDrop {
            writer_state: &self.writer_state,
            writer_cv: &self.writer_cv,
            idle_cv: &self.idle_cv,
            count_failure: self.count_failure,
        };
        complete_ticket_if_non_terminal(
            &self.tickets,
            &self.budget,
            &self.dedup,
            self.ticket,
            self.terminal,
        );
        if let Some(cb) = self.on_done.take() {
            cb(self.terminal);
        }
    }
}

fn complete_ticket_inner(
    tickets: &Mutex<TicketTable>,
    budget: &BudgetLedger,
    dedup: &DedupRegistry,
    ticket: TicketId,
    terminal: Terminal,
) {
    let info = {
        let mut table = tickets.lock();
        let Some(rec) = table.map.get_mut(&ticket) else {
            return;
        };
        let was_terminal = rec.state.is_terminal();
        rec.state = match terminal {
            Terminal::Committed => TicketState::Committed,
            Terminal::Failed => TicketState::Failed,
            Terminal::Cancelled => TicketState::Cancelled,
        };
        let release_info = if rec.released {
            None
        } else {
            rec.released = true;
            Some((rec.dedup_key.clone(), rec.reserved_bytes))
        };
        if !was_terminal {
            table.record_terminal(ticket);
        }
        release_info
    };
    if let Some((dedup_key, reserved_bytes)) = info {
        let _waiters = dedup.complete(&dedup_key, terminal == Terminal::Committed, ticket);
        budget.release(reserved_bytes);
    }
}

#[allow(clippy::too_many_arguments)]
fn writer_loop(
    store: Option<Arc<V5DiskPrefixStore>>,
    budget: Arc<BudgetLedger>,
    dedup: Arc<DedupRegistry>,
    metrics: Arc<SsdKvMetrics>,
    tickets: Arc<Mutex<TicketTable>>,
    writer_state: Arc<Mutex<WriterQueueState>>,
    writer_cv: Arc<Condvar>,
    idle_cv: Arc<Condvar>,
) {
    loop {
        let job = {
            let mut ws = writer_state.lock();
            while (!ws.stopping || (ws.pending_hash > 0 && !ws.drain_aborted))
                && ws.queue.is_empty()
            {
                writer_cv.wait(&mut ws);
            }
            if ws.queue.is_empty() {
                if ws.stopping && (ws.pending_hash == 0 || ws.drain_aborted) {
                    break;
                }
                continue;
            }
            ws.active = true;
            ws.queue.pop_front().unwrap()
        };

        let mut staged: Vec<(String, Vec<u8>)> = Vec::with_capacity(job.chunks.len());
        let mut valid_all = true;
        for chunk in job.chunks {
            if let Some(pair) = chunk.take() {
                staged.push(pair);
            } else {
                valid_all = false;
                break;
            }
        }

        let terminal = if !valid_all {
            Terminal::Failed
        } else if let Some(ref s) = store {
            match s.commit_sync(job.writer_id, job.manifest, &staged) {
                Ok(_out) => {
                    if let Some(rec) = tickets.lock().map.get_mut(&job.ticket) {
                        rec.state = TicketState::Durable;
                        rec.state = TicketState::Indexed;
                    }
                    let prof = s.profile();
                    metrics.set_usage(prof.used_bytes, prof.quota_bytes);
                    Terminal::Committed
                }
                Err(Sm75Error::CapacityUnavailable(reason)) => {
                    tracing::warn!(ticket = ?job.ticket, reason = %reason, "V5 SSD write skipped for capacity");
                    metrics.record_quota_skip();
                    Terminal::Failed
                }
                Err(err) => {
                    tracing::warn!(ticket = ?job.ticket, error = %err, "V5 SSD durable write failed");
                    writer_state.lock().drain_failures += 1;
                    Terminal::Failed
                }
            }
        } else {
            // Pure-CPU coordinator mode (no backing disk store).
            if let Some(rec) = tickets.lock().map.get_mut(&job.ticket) {
                rec.state = TicketState::Durable;
                rec.state = TicketState::Indexed;
            }
            Terminal::Committed
        };

        drop(staged);
        complete_ticket_inner(&tickets, &budget, &dedup, job.ticket, terminal);
        if let Some(cb) = job.on_done {
            cb(terminal);
        }

        let mut ws = writer_state.lock();
        ws.active = false;
        idle_cv.notify_all();
    }
}

