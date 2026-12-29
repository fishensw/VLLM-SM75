use super::TicketId;
use crate::disk_v5::sha256_hex;
use ahash::AHashMap;
use parking_lot::Mutex;
use std::collections::VecDeque;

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

