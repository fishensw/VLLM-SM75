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

use sm75_core::config::{SsdPrefixCacheConfig, DEFAULT_SSD_CACHE_PINNED_SLOTS};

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

/// Content-addressed chunk whose SHA-256 digest was produced by `HashPackPool`.
pub struct HashedChunk {
    digest: String,
    payload: Vec<u8>,
    valid: bool,
}

impl HashedChunk {
    fn new_hashed(digest: String, payload: Vec<u8>) -> Self {
        Self {
            digest,
            payload,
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

    /// Consume digest + payload exactly once.
    pub fn take(mut self) -> Option<(String, Vec<u8>)> {
        if !self.is_valid() {
            return None;
        }
        self.valid = false;
        Some((
            std::mem::take(&mut self.digest),
            std::mem::take(&mut self.payload),
        ))
    }
}

mod coordinator;
mod pipeline;
mod resources;

pub use coordinator::V5WriteCoordinator;
pub use pipeline::{D2Stream, D2StreamStats, HashPackPool, SsdKvMetrics, SsdKvMetricsSnapshot};
pub use resources::{BudgetLedger, DedupRegistration, DedupRegistry, PinnedSlotPool};

#[cfg(test)]
mod tests;
