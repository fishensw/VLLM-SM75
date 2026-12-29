use super::{
    HashedChunk, PinnedSlotPool, TicketId, DEFAULT_DEFER_WAIT_MS,
    DEFAULT_LATENCY_HIGH_WATERMARK_US_PER_MIB, DEFAULT_MAX_SUBMIT_DEFERS,
};
use crate::disk_v5::sha256_hex;
use parking_lot::{Condvar, Mutex};
use rayon::{ThreadPool, ThreadPoolBuilder};
use serde::{Deserialize, Serialize};
use sm75_core::{Result, Sm75Error};
use std::collections::{BTreeMap, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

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
    pub(super) pool: ThreadPool,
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

    pub(super) fn try_reserve_raw(&self, batch_bytes: u64) -> Result<()> {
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

    pub(super) fn release_raw(&self, batch_bytes: u64) {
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

