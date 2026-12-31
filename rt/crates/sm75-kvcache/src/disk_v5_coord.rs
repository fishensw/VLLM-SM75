//! Inference-yielding write coordinator for the L3 V5 SSD Prefix Cache (Contract C-103).
//!
//! Features:
//! - Non-blocking `try_admit(...) -> (AdmitOutcome, TicketId)` — NEVER blocks active inference.
//! - Ticket state machine with `is_retryable_as_new_append()` crash-recovery guard.
//! - `BudgetLedger` + configurable `PinnedSlotPool` (default **8** slots, fixing FastLLM's
//!   4-slot 94.8% wait bottleneck).
//! - `DedupRegistry` keyed by semantic tuple `(identity, prefix, provenance, layout)`.
//! - Bounded `D2Stream` defer (`max_submit_defers = 32`, latency EMA high-watermark soft defer).
//! - 4-worker `rayon` `HashPackPool` + single background durable writer thread + `shutdown_drain`.
//! - Lock-free `AtomicU64` `SsdKvMetrics` / `SsdKvMetricsSnapshot`.

use crate::disk_v5::{sha256_hex, BlobRef, DiskCheckpointManifest, V5DiskPrefixStore};
use crate::l2_pool::L2StagingLease;
use ahash::AHashMap;
use parking_lot::{Condvar, Mutex};
use rayon::{ThreadPool, ThreadPoolBuilder};
use serde::{Deserialize, Serialize};
use sm75_core::config::{SsdPrefixCacheConfig, DEFAULT_SSD_CACHE_PINNED_SLOTS};
use sm75_core::{Result, Sm75Error};
use std::collections::{BTreeMap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

/// Default hashing worker thread count.
pub const DEFAULT_HASH_WORKERS: usize = 4;
/// Default D2 pinned staging slot count (`8`, doubled from FastLLM's 4-slot bottleneck).
pub const DEFAULT_PINNED_SLOTS: usize = DEFAULT_SSD_CACHE_PINNED_SLOTS;
/// Default pinned staging slot size (`8 MiB`).
pub const DEFAULT_SLOT_BYTES: u64 = 8 << 20;
/// Default base host staging window (`112 MiB`).
pub const DEFAULT_BASE_WINDOW_BYTES: u64 = 112 << 20;

/// Default host staging budget for `V5WriteCoordinator` / `HashPackPool`,
/// sized to accommodate multi-rank 1M-context prefix checkpoints (~10-12 GiB peak on TP4)
/// while staying bounded for small test quotas.
pub fn default_ssd_staging_budget_bytes(config: &SsdPrefixCacheConfig) -> u64 {
    let quota = config.quota_bytes();
    if quota >= (8u64 << 30) {
        (quota / 2).clamp(4u64 << 30, 16u64 << 30)
    } else {
        quota.clamp(DEFAULT_BASE_WINDOW_BYTES, 4u64 << 30)
    }
}
/// Default bounded D2 submit defer round cap (SGLang HiCache parity).
pub const DEFAULT_MAX_SUBMIT_DEFERS: usize = 32;
/// Default bounded D2 submit defer slice duration (`1 ms`).
pub const DEFAULT_DEFER_WAIT_MS: u64 = 1;
/// Default latency EMA high watermark (`20_000 us/MiB` ≈ 50 MiB/s).
pub const DEFAULT_LATENCY_HIGH_WATERMARK_US_PER_MIB: u64 = 20_000;
/// Maximum number of terminal ticket records retained in coordinator memory.
pub const DEFAULT_MAX_TERMINAL_RECORDS: usize = 4096;

/* ========================================================================= */
/* Ticket identifiers & lifecycle state machine                              */
/* ========================================================================= */

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct TicketId {
    pub request_id: u64,
    pub sequence: u64,
}

/// Strictly ordered ticket delivery guard per request stream.
#[inline]
pub fn may_consume(next: TicketId, last_consumed: TicketId) -> bool {
    if next.request_id != last_consumed.request_id {
        return true;
    }
    next.sequence == last_consumed.sequence.saturating_add(1)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TicketState {
    Admitted,
    Copying,
    HostReady,
    Hashing,
    Prepared,
    Durable,
    Indexed,
    Committed,
    Recovering,
    Failed,
    Cancelled,
}

impl TicketState {
    #[inline]
    pub fn is_terminal(self) -> bool {
        matches!(self, Self::Committed | Self::Failed | Self::Cancelled)
    }

    /// A ticket that already reached `Durable` or `Recovering` must NEVER be silently retried
    /// as a fresh append.
    #[inline]
    pub fn is_retryable_as_new_append(self) -> bool {
        matches!(
            self,
            Self::Admitted | Self::Copying | Self::HostReady | Self::Hashing | Self::Prepared
        )
    }

    #[inline]
    pub fn is_durable_but_not_indexed(self) -> bool {
        matches!(self, Self::Durable | Self::Recovering)
    }
}

/// Result of non-blocking `try_admit`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AdmitOutcome {
    Accepted,
    Joined,
    AlreadyDurable,
    CapacityUnavailable,
    Stopping,
    Conflict,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Terminal {
    Committed,
    Failed,
    Cancelled,
}

/* ========================================================================= */
/* HashedChunk (produced solely by `HashPackPool`)                           */
/* ========================================================================= */

/// Backing storage for a content-addressed chunk: either legacy heap `Vec<u8>` or a zero-copy
/// `ClassB` 4 KiB-aligned pinned [`L2StagingLease`] returned to `L2HostSlabPool` on Drop.
pub enum ChunkPayload {
    Heap(Vec<u8>),
    Pinned(L2StagingLease),
}

impl ChunkPayload {
    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        match self {
            Self::Heap(v) => v.as_slice(),
            Self::Pinned(l) => l.as_slice(),
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.as_slice().len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    fn into_vec(self) -> Vec<u8> {
        match self {
            Self::Heap(v) => v,
            Self::Pinned(l) => l.as_slice().to_vec(),
        }
    }
}

/// Content-addressed chunk whose SHA-256 digest was produced by `HashPackPool`.
pub struct HashedChunk {
    digest: String,
    payload: ChunkPayload,
    valid: bool,
}

impl HashedChunk {
    fn new_hashed(digest: String, payload: Vec<u8>) -> Self {
        Self {
            digest,
            payload: ChunkPayload::Heap(payload),
            valid: true,
        }
    }

    fn new_hashed_pinned(digest: String, payload: L2StagingLease) -> Self {
        Self {
            digest,
            payload: ChunkPayload::Pinned(payload),
            valid: true,
        }
    }

    pub fn is_valid(&self) -> bool {
        self.valid && self.digest.len() == 64 && !self.payload.is_empty()
    }

    pub fn digest(&self) -> &str {
        &self.digest
    }

    pub fn bytes(&self) -> usize {
        self.payload.len()
    }

    /// Consume digest + owned heap payload exactly once (legacy compat).
    pub fn take(mut self) -> Option<(String, Vec<u8>)> {
        if !self.is_valid() {
            return None;
        }
        self.valid = false;
        let payload = std::mem::replace(&mut self.payload, ChunkPayload::Heap(Vec::new()));
        Some((std::mem::take(&mut self.digest), payload.into_vec()))
    }

    /// Zero-copy consumption retaining `ChunkPayload::Pinned` all the way through `commit_sync_slices`.
    pub(crate) fn take_payload(mut self) -> Option<(String, ChunkPayload)> {
        if !self.is_valid() {
            return None;
        }
        self.valid = false;
        let payload = std::mem::replace(&mut self.payload, ChunkPayload::Heap(Vec::new()));
        Some((std::mem::take(&mut self.digest), payload))
    }
}

/* ========================================================================= */
/* Host Budget Ledger                                                        */
/* ========================================================================= */

struct LedgerInner {
    in_use: u64,
    peak: u64,
    acquires: u64,
    releases: u64,
    denied: u64,
}

/// Shared host-memory credit ledger guarding capture, hash, and durable commit staging.
pub struct BudgetLedger {
    limit_bytes: u64,
    reserved_completion_bytes: u64,
    inner: Mutex<LedgerInner>,
}

impl BudgetLedger {
    pub fn new(limit_bytes: u64) -> Self {
        let reserved = (limit_bytes / 16).min(16 << 20);
        Self {
            limit_bytes,
            reserved_completion_bytes: reserved,
            inner: Mutex::new(LedgerInner {
                in_use: 0,
                peak: 0,
                acquires: 0,
                releases: 0,
                denied: 0,
            }),
        }
    }

    /// Non-blocking credit reservation. Returns `false` immediately if exhausted.
    pub fn try_acquire(&self, bytes: u64) -> bool {
        let mut st = self.inner.lock();
        match st.in_use.checked_add(bytes) {
            Some(next) if next <= self.limit_bytes => {
                st.in_use = next;
                st.peak = st.peak.max(next);
                st.acquires = st.acquires.saturating_add(1);
                true
            }
            _ => {
                st.denied = st.denied.saturating_add(1);
                false
            }
        }
    }

    /// Release previously acquired credits.
    pub fn release(&self, bytes: u64) {
        let mut st = self.inner.lock();
        debug_assert!(
            st.in_use >= bytes,
            "BudgetLedger double release: in_use={} < bytes={bytes}",
            st.in_use
        );
        st.in_use = st.in_use.saturating_sub(bytes);
        st.releases = st.releases.saturating_add(1);
    }

    pub fn limit_bytes(&self) -> u64 {
        self.limit_bytes
    }

    pub fn reserved_completion_bytes(&self) -> u64 {
        self.reserved_completion_bytes
    }

    pub fn in_use(&self) -> u64 {
        self.inner.lock().in_use
    }

    pub fn peak(&self) -> u64 {
        self.inner.lock().peak
    }

    pub fn acquires(&self) -> u64 {
        self.inner.lock().acquires
    }

    pub fn releases(&self) -> u64 {
        self.inner.lock().releases
    }

    pub fn denied(&self) -> u64 {
        self.inner.lock().denied
    }
}

/* ========================================================================= */
/* Pinned Staging Slot Pool (default 8 slots)                                */
/* ========================================================================= */

struct SlotPoolInner {
    free: VecDeque<usize>,
    in_use: usize,
    peak: usize,
    ever_used: Vec<bool>,
    acquires: u64,
    waits: u64,
    reuses: u64,
    releases: u64,
}

/// Non-blocking pinned staging slot pool (default capacity `8`, clamped `[1, 64]`).
pub struct PinnedSlotPool {
    capacity: usize,
    slot_bytes: u64,
    inner: Mutex<SlotPoolInner>,
}

impl PinnedSlotPool {
    pub fn new(capacity: usize, slot_bytes: u64) -> Self {
        let cap = capacity.clamp(1, 64);
        Self {
            capacity: cap,
            slot_bytes,
            inner: Mutex::new(SlotPoolInner {
                free: (0..cap).collect(),
                in_use: 0,
                peak: 0,
                ever_used: vec![false; cap],
                acquires: 0,
                waits: 0,
                reuses: 0,
                releases: 0,
            }),
        }
    }

    /// Non-blocking slot acquire; increments `waits` and returns `None` when full.
    pub fn try_acquire(&self) -> Option<usize> {
        let mut st = self.inner.lock();
        let Some(slot) = st.free.pop_front() else {
            st.waits = st.waits.saturating_add(1);
            return None;
        };
        if st.ever_used[slot] {
            st.reuses = st.reuses.saturating_add(1);
        } else {
            st.ever_used[slot] = true;
        }
        st.in_use += 1;
        st.peak = st.peak.max(st.in_use);
        st.acquires = st.acquires.saturating_add(1);
        Some(slot)
    }

    pub fn release(&self, slot: usize) {
        if slot >= self.capacity {
            return;
        }
        let mut st = self.inner.lock();
        if !st.free.contains(&slot) {
            st.free.push_back(slot);
            st.in_use = st.in_use.saturating_sub(1);
            st.releases = st.releases.saturating_add(1);
        }
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    pub fn slot_bytes(&self) -> u64 {
        self.slot_bytes
    }

    pub fn in_use(&self) -> usize {
        self.inner.lock().in_use
    }

    pub fn peak(&self) -> usize {
        self.inner.lock().peak
    }

    pub fn acquires(&self) -> u64 {
        self.inner.lock().acquires
    }

    pub fn waits(&self) -> u64 {
        self.inner.lock().waits
    }

    pub fn reuses(&self) -> u64 {
        self.inner.lock().reuses
    }

    pub fn releases(&self) -> u64 {
        self.inner.lock().releases
    }
}

/* ========================================================================= */
/* Semantic DedupRegistry                                                    */
/* ========================================================================= */

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DedupRegistration {
    Owner,
    Joined,
    Durable,
    Conflict,
}

struct InflightEntry {
    descriptor: String,
    owner: TicketId,
    waiters: Vec<TicketId>,
}

struct DedupInner {
    generation: u64,
    max_durable_entries: usize,
    inflight: AHashMap<String, InflightEntry>,
    durable: AHashMap<String, String>,
    durable_order: VecDeque<String>,
    owners: u64,
    joins: u64,
    conflicts: u64,
    durable_reuse: u64,
}

/// Semantic deduplication registry keyed by `(identity, prefix, provenance, layout)`.
pub struct DedupRegistry {
    inner: Mutex<DedupInner>,
}

impl DedupRegistry {
    pub fn new(generation: u64, max_durable_entries: usize) -> Self {
        Self {
            inner: Mutex::new(DedupInner {
                generation,
                max_durable_entries: max_durable_entries.max(1),
                inflight: AHashMap::new(),
                durable: AHashMap::new(),
                durable_order: VecDeque::new(),
                owners: 0,
                joins: 0,
                conflicts: 0,
                durable_reuse: 0,
            }),
        }
    }

    /// Derive collision-free semantic dedup key using length-prefixed canonical SHA-256.
    pub fn make_key(identity: &str, prefix: &str, provenance: &str, layout: &str) -> String {
        let mut buf = Vec::with_capacity(
            identity.len() + prefix.len() + provenance.len() + layout.len() + 32,
        );
        for part in [identity, prefix, provenance, layout] {
            buf.extend_from_slice(&(part.len() as u64).to_le_bytes());
            buf.extend_from_slice(part.as_bytes());
        }
        sha256_hex(&buf)
    }

    pub fn register(
        &self,
        key: &str,
        descriptor: &str,
        ticket: TicketId,
    ) -> (DedupRegistration, TicketId) {
        let mut st = self.inner.lock();
        if !descriptor.is_empty() {
            if let Some(existing_desc) = st.durable.get(key) {
                if existing_desc == descriptor {
                    st.durable_reuse = st.durable_reuse.saturating_add(1);
                    return (DedupRegistration::Durable, ticket);
                }
                st.conflicts = st.conflicts.saturating_add(1);
                return (DedupRegistration::Conflict, ticket);
            }
        }
        let inflight_res = if let Some(entry) = st.inflight.get_mut(key) {
            if !descriptor.is_empty() && !entry.descriptor.is_empty() && entry.descriptor != descriptor {
                Some((DedupRegistration::Conflict, entry.owner))
            } else {
                let owner = entry.owner;
                entry.waiters.push(ticket);
                Some((DedupRegistration::Joined, owner))
            }
        } else {
            None
        };
        if let Some((reg, owner)) = inflight_res {
            match reg {
                DedupRegistration::Conflict => st.conflicts = st.conflicts.saturating_add(1),
                DedupRegistration::Joined => st.joins = st.joins.saturating_add(1),
                _ => {}
            }
            return (reg, owner);
        }
        st.inflight.insert(
            key.to_string(),
            InflightEntry {
                descriptor: descriptor.to_string(),
                owner: ticket,
                waiters: Vec::new(),
            },
        );
        st.owners = st.owners.saturating_add(1);
        (DedupRegistration::Owner, ticket)
    }

    /// Finalize ownership; on `committed == true`, promotes descriptor into bounded durable cache.
    pub fn complete(&self, key: &str, committed: bool, ticket: TicketId) -> Vec<TicketId> {
        let mut st = self.inner.lock();
        let Some(entry) = st.inflight.get(key) else {
            return Vec::new();
        };
        if entry.owner != ticket {
            return Vec::new();
        }
        let removed = st.inflight.remove(key).unwrap();
        if committed && !removed.descriptor.is_empty() {
            if !st.durable.contains_key(key) {
                while st.durable.len() >= st.max_durable_entries {
                    if let Some(evict_key) = st.durable_order.pop_front() {
                        st.durable.remove(&evict_key);
                    } else {
                        break;
                    }
                }
                st.durable_order.push_back(key.to_string());
            }
            st.durable.insert(key.to_string(), removed.descriptor);
        }
        removed.waiters
    }

    pub fn set_generation(&self, generation: u64) {
        let mut st = self.inner.lock();
        if st.generation != generation {
            st.generation = generation;
            st.durable.clear();
            st.durable_order.clear();
        }
    }

    pub fn lookup_durable(&self, key: &str) -> Option<String> {
        self.inner.lock().durable.get(key).cloned()
    }

    pub fn join_count(&self) -> u64 {
        self.inner.lock().joins
    }

    pub fn durable_count(&self) -> usize {
        self.inner.lock().durable.len()
    }

    pub fn conflict_count(&self) -> u64 {
        self.inner.lock().conflicts
    }

    pub fn durable_reuse_count(&self) -> u64 {
        self.inner.lock().durable_reuse
    }
}

/* ========================================================================= */
/* 4-Worker Rayon HashPackPool (ordered delivery)                            */
/* ========================================================================= */

struct HashInner {
    stopping: bool,
    next_seq: u64,
    next_take_seq: u64,
    in_flight: u64,
    in_flight_bytes: u64,
    in_flight_peak: u64,
    pending_order: VecDeque<(u64, TicketId)>,
    completed: BTreeMap<u64, (TicketId, Vec<HashedChunk>)>,
}

/// Fixed 4-worker `rayon` SHA-256 hashing pool with strictly ordered segment delivery.
pub struct HashPackPool {
    pool: ThreadPool,
    staging_budget_bytes: u64,
    inner: Arc<Mutex<HashInner>>,
    cv: Arc<Condvar>,
}

impl HashPackPool {
    pub fn new(staging_budget_bytes: u64, workers: usize) -> Result<Self> {
        let n = workers.clamp(1, 32);
        let pool = ThreadPoolBuilder::new()
            .num_threads(n)
            .thread_name(|i| format!("sm75-v5-hash-{i}"))
            .build()
            .map_err(|e| Sm75Error::Internal(format!("failed to build HashPackPool: {e}")))?;
        Ok(Self {
            pool,
            staging_budget_bytes,
            inner: Arc::new(Mutex::new(HashInner {
                stopping: false,
                next_seq: 0,
                next_take_seq: 0,
                in_flight: 0,
                in_flight_bytes: 0,
                in_flight_peak: 0,
                pending_order: VecDeque::new(),
                completed: BTreeMap::new(),
            })),
            cv: Arc::new(Condvar::new()),
        })
    }

    /// Non-blocking single-payload submission.
    pub fn submit(&self, ticket: TicketId, payload: Vec<u8>) -> bool {
        self.submit_batch(ticket, vec![payload])
    }

    /// Non-blocking segment batch submission: hashes all chunks in one `rayon` task.
    pub fn submit_batch(&self, ticket: TicketId, payloads: Vec<Vec<u8>>) -> bool {
        if payloads.is_empty() {
            return false;
        }
        let batch_bytes: u64 = payloads.iter().map(|p| p.len() as u64).sum();
        let seq = {
            let mut st = self.inner.lock();
            if st.stopping || st.in_flight_bytes.saturating_add(batch_bytes) > self.staging_budget_bytes {
                return false;
            }
            let seq = st.next_seq;
            st.next_seq = st.next_seq.saturating_add(1);
            st.in_flight += 1;
            st.in_flight_bytes = st.in_flight_bytes.saturating_add(batch_bytes);
            st.in_flight_peak = st.in_flight_peak.max(st.in_flight_bytes);
            st.pending_order.push_back((seq, ticket));
            seq
        };

        let inner = Arc::clone(&self.inner);
        let cv = Arc::clone(&self.cv);
        self.pool.spawn(move || {
            let chunks: Vec<HashedChunk> = payloads
                .into_iter()
                .map(|p| {
                    let digest = sha256_hex(&p);
                    HashedChunk::new_hashed(digest, p)
                })
                .collect();
            let mut st = inner.lock();
            st.in_flight_bytes = st.in_flight_bytes.saturating_sub(batch_bytes);
            st.completed.insert(seq, (ticket, chunks));
            cv.notify_all();
        });
        true
    }

    /// Retrieve the next completed batch strictly in submission order.
    pub fn take_ordered(&self, timeout: Duration) -> Option<(TicketId, Vec<HashedChunk>)> {
        let deadline = Instant::now() + timeout;
        let mut st = self.inner.lock();
        loop {
            let next_seq = st.next_take_seq;
            if let Some(item) = st.completed.remove(&next_seq) {
                st.next_take_seq = st.next_take_seq.saturating_add(1);
                if st.pending_order.front().is_some_and(|(s, _)| *s == next_seq) {
                    st.pending_order.pop_front();
                }
                st.in_flight = st.in_flight.saturating_sub(1);
                self.cv.notify_all();
                return Some(item);
            }
            if st.stopping && st.in_flight == 0 {
                return None;
            }
            let now = Instant::now();
            if now >= deadline {
                return None;
            }
            let _ = self.cv.wait_for(&mut st, deadline - now);
        }
    }

    /// Hash `payloads` on the 4-worker `rayon` pool and return `HashedChunk`s directly to the
    /// caller in exact input order, completely isolated from `pending_order` / `take_ordered`
    /// so concurrent multi-rank callers never steal each other's tickets.
    pub fn hash_pack_ordered(
        &self,
        _ticket: TicketId,
        payloads: Vec<Vec<u8>>,
    ) -> Result<Vec<HashedChunk>> {
        if payloads.is_empty() {
            return Ok(Vec::new());
        }
        let batch_bytes: u64 = payloads
            .iter()
            .try_fold(0u64, |acc, p| acc.checked_add(p.len() as u64))
            .ok_or_else(|| Sm75Error::InvalidConfig("hash batch size overflow".to_string()))?;
        {
            let mut st = self.inner.lock();
            if st.stopping {
                return Err(Sm75Error::CapacityUnavailable(
                    "hash_pool_stopping".to_string(),
                ));
            }
            if st.in_flight_bytes.saturating_add(batch_bytes) > self.staging_budget_bytes {
                return Err(Sm75Error::CapacityUnavailable(format!(
                    "hash_pool_staging_full (in_flight={}+{} > {})",
                    st.in_flight_bytes, batch_bytes, self.staging_budget_bytes
                )));
            }
            st.in_flight = st.in_flight.saturating_add(1);
            st.in_flight_bytes = st.in_flight_bytes.saturating_add(batch_bytes);
            st.in_flight_peak = st.in_flight_peak.max(st.in_flight_bytes);
        }
        struct InFlightGuard<'a> {
            inner: &'a Mutex<HashInner>,
            cv: &'a Condvar,
            bytes: u64,
        }
        impl Drop for InFlightGuard<'_> {
            fn drop(&mut self) {
                let mut st = self.inner.lock();
                st.in_flight = st.in_flight.saturating_sub(1);
                st.in_flight_bytes = st.in_flight_bytes.saturating_sub(self.bytes);
                self.cv.notify_all();
            }
        }
        let _guard = InFlightGuard {
            inner: &self.inner,
            cv: &self.cv,
            bytes: batch_bytes,
        };
        let chunks = self.pool.install(|| {
            use rayon::prelude::*;
            payloads
                .into_par_iter()
                .map(|p| {
                    let digest = sha256_hex(&p);
                    HashedChunk::new_hashed(digest, p)
                })
                .collect()
        });
        Ok(chunks)
    }

    fn try_reserve_raw(&self, batch_bytes: u64) -> Result<()> {
        let mut st = self.inner.lock();
        if st.stopping {
            return Err(Sm75Error::CapacityUnavailable(
                "hash_pool_stopping".to_string(),
            ));
        }
        if st.in_flight_bytes.saturating_add(batch_bytes) > self.staging_budget_bytes {
            return Err(Sm75Error::CapacityUnavailable(format!(
                "hash_pool_staging_full (in_flight={}+{} > {})",
                st.in_flight_bytes, batch_bytes, self.staging_budget_bytes
            )));
        }
        st.in_flight = st.in_flight.saturating_add(1);
        st.in_flight_bytes = st.in_flight_bytes.saturating_add(batch_bytes);
        st.in_flight_peak = st.in_flight_peak.max(st.in_flight_bytes);
        Ok(())
    }

    fn release_raw(&self, batch_bytes: u64) {
        let mut st = self.inner.lock();
        st.in_flight = st.in_flight.saturating_sub(1);
        st.in_flight_bytes = st.in_flight_bytes.saturating_sub(batch_bytes);
        self.cv.notify_all();
    }

    pub fn stop(&self) {
        let mut st = self.inner.lock();
        st.stopping = true;
        self.cv.notify_all();
    }

    pub fn in_flight(&self) -> u64 {
        self.inner.lock().in_flight
    }

    pub fn in_flight_bytes(&self) -> u64 {
        self.inner.lock().in_flight_bytes
    }

    pub fn in_flight_peak(&self) -> u64 {
        self.inner.lock().in_flight_peak
    }
}

/* ========================================================================= */
/* Bounded D2Stream Defer Pipeline (max_submit_defers = 32, latency EMA)     */
/* ========================================================================= */

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct D2StreamStats {
    pub submit_defers: u64,
    pub submit_defer_timeouts: u64,
    pub defer_wait_ms_total: u64,
    pub max_submit_defers: usize,
    pub latency_high_entries: u64,
    pub latency_ema_us_per_mib: u64,
    pub watermark_defers: u64,
}

struct QueuedD2Item {
    ticket: TicketId,
    event_id: u64,
    bytes: usize,
}

struct InFlightD2Slot {
    ticket: TicketId,
    slot: usize,
    bytes: usize,
}

struct D2Inner {
    stopping: bool,
    pending: VecDeque<QueuedD2Item>,
    inflight_slots: VecDeque<InFlightD2Slot>,
    failed: Vec<TicketId>,
    staged_bytes: u64,
    submit_defers: u64,
    submit_defer_timeouts: u64,
    defer_wait_ms_total: u64,
    latency_high_entries: u64,
    latency_ema_us_per_mib: u64,
    watermark_defers: u64,
}

/// Pipelined D2 relay combining non-blocking `PinnedSlotPool`, bounded submit defer
/// (`max_submit_defers = 32`), latency EMA soft backpressure, and ordered `HashPackPool` takeoff.
pub struct D2Stream {
    event_ready: Arc<dyn Fn(u64) -> bool + Send + Sync>,
    copy_into_slot: Arc<dyn Fn(usize, TicketId, usize) -> Vec<u8> + Send + Sync>,
    staging_budget_bytes: u64,
    max_submit_defers: usize,
    defer_wait: Duration,
    high_watermark_us_per_mib: u64,
    slots: Arc<PinnedSlotPool>,
    hash_pool: Arc<HashPackPool>,
    metrics: Arc<SsdKvMetrics>,
    inner: Mutex<D2Inner>,
    cv: Condvar,
}

impl D2Stream {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        event_ready: Arc<dyn Fn(u64) -> bool + Send + Sync>,
        copy_into_slot: Arc<dyn Fn(usize, TicketId, usize) -> Vec<u8> + Send + Sync>,
        staging_budget_bytes: u64,
        slots: Arc<PinnedSlotPool>,
        hash_pool: Arc<HashPackPool>,
        metrics: Arc<SsdKvMetrics>,
    ) -> Self {
        Self {
            event_ready,
            copy_into_slot,
            staging_budget_bytes,
            max_submit_defers: DEFAULT_MAX_SUBMIT_DEFERS,
            defer_wait: Duration::from_millis(DEFAULT_DEFER_WAIT_MS),
            high_watermark_us_per_mib: DEFAULT_LATENCY_HIGH_WATERMARK_US_PER_MIB,
            slots,
            hash_pool,
            metrics,
            inner: Mutex::new(D2Inner {
                stopping: false,
                pending: VecDeque::new(),
                inflight_slots: VecDeque::new(),
                failed: Vec::new(),
                staged_bytes: 0,
                submit_defers: 0,
                submit_defer_timeouts: 0,
                defer_wait_ms_total: 0,
                latency_high_entries: 0,
                latency_ema_us_per_mib: 0,
                watermark_defers: 0,
            }),
            cv: Condvar::new(),
        }
    }

    /// Submit a copy ticket with bounded defer (up to `max_submit_defers = 32` slices).
    /// Returns `false` cleanly without partial enqueue if defers are exhausted or stopping.
    pub fn submit(&self, ticket: TicketId, event_id: u64, bytes: usize) -> bool {
        let mut defers = 0usize;
        let mut did_watermark_defer = false;
        let mut st = self.inner.lock();
        loop {
            if st.stopping {
                return false;
            }
            let fits = st.staged_bytes.saturating_add(bytes as u64) <= self.staging_budget_bytes;
            let high_lat = st.latency_ema_us_per_mib >= self.high_watermark_us_per_mib
                && self.high_watermark_us_per_mib > 0;
            if fits && (!high_lat || did_watermark_defer) {
                st.staged_bytes = st.staged_bytes.saturating_add(bytes as u64);
                st.pending.push_back(QueuedD2Item {
                    ticket,
                    event_id,
                    bytes,
                });
                return true;
            }
            if defers >= self.max_submit_defers {
                st.submit_defer_timeouts = st.submit_defer_timeouts.saturating_add(1);
                self.metrics.record_defer_timeout();
                return false;
            }
            if fits && high_lat {
                did_watermark_defer = true;
                st.watermark_defers = st.watermark_defers.saturating_add(1);
                st.latency_high_entries = st.latency_high_entries.saturating_add(1);
            }
            defers += 1;
            st.submit_defers = st.submit_defers.saturating_add(1);
            let t0 = Instant::now();
            let _ = self.cv.wait_for(&mut st, self.defer_wait);
            st.defer_wait_ms_total = st
                .defer_wait_ms_total
                .saturating_add(t0.elapsed().as_millis() as u64);
        }
    }

    /// Record observed copy throughput latency into the EMA (`alpha = 0.25`).
    pub fn record_copy_latency(&self, bytes: usize, elapsed_us: u64) {
        if bytes == 0 {
            return;
        }
        let sample = ((elapsed_us as u128) * (1024 * 1024) / (bytes as u128)) as u64;
        let mut st = self.inner.lock();
        st.latency_ema_us_per_mib = if st.latency_ema_us_per_mib == 0 {
            sample
        } else {
            (st.latency_ema_us_per_mib * 3 + sample) / 4
        };
    }

    /// Advance completed events in FIFO order without leapfrogging unfinished events.
    pub fn pump_copy(&self) {
        loop {
            let item = {
                let st = self.inner.lock();
                if st.stopping {
                    return;
                }
                let Some(front) = st.pending.front() else {
                    return;
                };
                if !(self.event_ready)(front.event_id) {
                    return;
                }
                QueuedD2Item {
                    ticket: front.ticket,
                    event_id: front.event_id,
                    bytes: front.bytes,
                }
            };
            let Some(slot) = self.slots.try_acquire() else {
                return;
            };
            {
                let mut st = self.inner.lock();
                if st.stopping || !st.pending.front().is_some_and(|f| f.ticket == item.ticket) {
                    drop(st);
                    self.slots.release(slot);
                    continue;
                }
                st.pending.pop_front();
            }
            let t0 = Instant::now();
            let payload = (self.copy_into_slot)(slot, item.ticket, item.bytes);
            self.record_copy_latency(payload.len(), t0.elapsed().as_micros() as u64);
            if !self.hash_pool.submit(item.ticket, payload) {
                self.slots.release(slot);
                let mut st = self.inner.lock();
                st.staged_bytes = st.staged_bytes.saturating_sub(item.bytes as u64);
                st.failed.push(item.ticket);
                self.cv.notify_all();
                continue;
            }
            let mut st = self.inner.lock();
            st.inflight_slots.push_back(InFlightD2Slot {
                ticket: item.ticket,
                slot,
                bytes: item.bytes,
            });
        }
    }

    /// Retrieve next ordered hashed chunk and release its pinned staging slot.
    pub fn take_ordered(&self, timeout: Duration) -> Option<(TicketId, HashedChunk)> {
        let (ticket, mut chunks) = self.hash_pool.take_ordered(timeout)?;
        let mut released_bytes = 0u64;
        let mut slot_to_release = None;
        {
            let mut st = self.inner.lock();
            if let Some(pos) = st.inflight_slots.iter().position(|x| x.ticket == ticket) {
                if let Some(entry) = st.inflight_slots.remove(pos) {
                    released_bytes = entry.bytes as u64;
                    slot_to_release = Some(entry.slot);
                }
            }
            st.staged_bytes = st.staged_bytes.saturating_sub(released_bytes);
            self.cv.notify_all();
        }
        if let Some(slot) = slot_to_release {
            self.slots.release(slot);
        }
        chunks.pop().map(|c| (ticket, c))
    }

    pub fn is_failed(&self, ticket: TicketId) -> bool {
        self.inner.lock().failed.contains(&ticket)
    }

    pub fn stats(&self) -> D2StreamStats {
        let st = self.inner.lock();
        D2StreamStats {
            submit_defers: st.submit_defers,
            submit_defer_timeouts: st.submit_defer_timeouts,
            defer_wait_ms_total: st.defer_wait_ms_total,
            max_submit_defers: self.max_submit_defers,
            latency_high_entries: st.latency_high_entries,
            latency_ema_us_per_mib: st.latency_ema_us_per_mib,
            watermark_defers: st.watermark_defers,
        }
    }

    /// Deterministically discard all queued items, return pinned slots & budget, and record failures.
    pub fn reset(&self) {
        let to_release: Vec<usize> = {
            let mut st = self.inner.lock();
            while let Some(item) = st.pending.pop_front() {
                st.failed.push(item.ticket);
            }
            let drained: Vec<InFlightD2Slot> = st.inflight_slots.drain(..).collect();
            let slots: Vec<usize> = drained
                .into_iter()
                .map(|e| {
                    st.failed.push(e.ticket);
                    e.slot
                })
                .collect();
            st.staged_bytes = 0;
            self.cv.notify_all();
            slots
        };
        for slot in to_release {
            self.slots.release(slot);
        }
    }

    pub fn stop(&self) {
        let mut st = self.inner.lock();
        st.stopping = true;
        self.cv.notify_all();
    }
}

/* ========================================================================= */
/* Lock-free atomic telemetry snapshot (`SsdKvMetricsSnapshot`)              */
/* ========================================================================= */

#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct SsdKvMetricsSnapshot {
    pub used_bytes: u64,
    pub quota_bytes: u64,
    pub restore_bytes_total: u64,
    pub last_restore_mib_per_s: f64,
    pub hit_tokens_total: u64,
    pub skipped_quota_total: u64,
    pub d2_defer_timeouts_total: u64,
}

#[derive(Default)]
pub struct SsdKvMetrics {
    used_bytes: AtomicU64,
    quota_bytes: AtomicU64,
    restore_bytes_total: AtomicU64,
    last_restore_mib_per_s_bits: AtomicU64,
    hit_tokens_total: AtomicU64,
    skipped_quota_total: AtomicU64,
    d2_defer_timeouts_total: AtomicU64,
}

impl SsdKvMetrics {
    pub fn new(quota_bytes: u64) -> Self {
        let m = Self::default();
        m.quota_bytes.store(quota_bytes, Ordering::Relaxed);
        m
    }

    pub fn set_usage(&self, used_bytes: u64, quota_bytes: u64) {
        self.used_bytes.store(used_bytes, Ordering::Relaxed);
        self.quota_bytes.store(quota_bytes, Ordering::Relaxed);
    }

    pub fn record_restore(&self, bytes: u64, mib_per_s: f64) {
        self.restore_bytes_total.fetch_add(bytes, Ordering::Relaxed);
        self.last_restore_mib_per_s_bits
            .store(mib_per_s.to_bits(), Ordering::Relaxed);
    }

    pub fn record_hit_tokens(&self, tokens: u64) {
        self.hit_tokens_total.fetch_add(tokens, Ordering::Relaxed);
    }

    pub fn record_quota_skip(&self) {
        self.skipped_quota_total.fetch_add(1, Ordering::Relaxed);
    }

    pub fn record_defer_timeout(&self) {
        self.d2_defer_timeouts_total.fetch_add(1, Ordering::Relaxed);
    }

    pub fn snapshot(&self) -> SsdKvMetricsSnapshot {
        SsdKvMetricsSnapshot {
            used_bytes: self.used_bytes.load(Ordering::Relaxed),
            quota_bytes: self.quota_bytes.load(Ordering::Relaxed),
            restore_bytes_total: self.restore_bytes_total.load(Ordering::Relaxed),
            last_restore_mib_per_s: f64::from_bits(
                self.last_restore_mib_per_s_bits.load(Ordering::Relaxed),
            ),
            hit_tokens_total: self.hit_tokens_total.load(Ordering::Relaxed),
            skipped_quota_total: self.skipped_quota_total.load(Ordering::Relaxed),
            d2_defer_timeouts_total: self.d2_defer_timeouts_total.load(Ordering::Relaxed),
        }
    }
}

/* ========================================================================= */
/* V5WriteCoordinator (single durable writer + 4-worker hash pool)           */
/* ========================================================================= */

type CompletionFn = Box<dyn FnOnce(Terminal) + Send>;

struct TicketRecord {
    state: TicketState,
    dedup_key: String,
    reserved_bytes: u64,
    released: bool,
}

struct TicketTable {
    map: AHashMap<TicketId, TicketRecord>,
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
    tickets: Arc<Mutex<TicketTable>>,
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

    /// Zero-copy non-blocking V5 export over `ClassB` `4 KiB`-aligned pinned [`L2StagingLease`]s:
    /// runs `rayon` SHA-256 **in-place** directly on pinned slices (`0 B` `.to_vec()` heap copy!),
    /// commits via `commit_sync_slices`, and returns every lease to `L2HostSlabPool` on Drop!
    pub fn submit_pinned_rank_payload<F>(
        &self,
        ticket: TicketId,
        writer_id: u64,
        payloads: Vec<L2StagingLease>,
        build_manifest: F,
        on_done: Option<Box<dyn FnOnce(Terminal) + Send>>,
    ) -> Result<()>
    where
        F: FnOnce(&[BlobRef]) -> Result<DiskCheckpointManifest> + Send + 'static,
    {
        transition_ticket_state(&self.tickets, ticket, TicketState::Hashing)?;
        if payloads.iter().any(|p| p.logical_len() == 0) {
            complete_ticket_if_non_terminal(
                &self.tickets,
                &self.budget,
                &self.dedup,
                ticket,
                Terminal::Failed,
            );
            return Err(Sm75Error::InvalidConfig(
                "submit_pinned_rank_payload received empty chunk".to_string(),
            ));
        }
        let batch_bytes: u64 = match payloads
            .iter()
            .try_fold(0u64, |acc, p| acc.checked_add(p.logical_len() as u64))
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
                    "submit_pinned_rank_payload batch size overflow".to_string(),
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
                    .map(|lease| {
                        let digest = sha256_hex(lease.as_slice());
                        HashedChunk::new_hashed_pinned(digest, lease)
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
                    tracing::warn!(ticket = ?ticket, error = %err, "V5 pinned async manifest build failed");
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

        let mut staged_owned: Vec<(String, ChunkPayload)> = Vec::with_capacity(job.chunks.len());
        let mut valid_all = true;
        for chunk in job.chunks {
            if let Some(pair) = chunk.take_payload() {
                staged_owned.push(pair);
            } else {
                valid_all = false;
                break;
            }
        }

        let terminal = if !valid_all {
            Terminal::Failed
        } else if let Some(ref s) = store {
            let staged_slices: Vec<(String, &[u8])> = staged_owned
                .iter()
                .map(|(d, p)| (d.clone(), p.as_slice()))
                .collect();
            match s.commit_sync_slices(job.writer_id, job.manifest, &staged_slices) {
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

        drop(staged_owned);
        complete_ticket_inner(&tickets, &budget, &dedup, job.ticket, terminal);
        if let Some(cb) = job.on_done {
            cb(terminal);
        }

        let mut ws = writer_state.lock();
        ws.active = false;
        idle_cv.notify_all();
    }
}

/* ========================================================================= */
/* Pure-CPU unit tests                                                       */
/* ========================================================================= */

#[cfg(test)]
mod tests {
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
}
