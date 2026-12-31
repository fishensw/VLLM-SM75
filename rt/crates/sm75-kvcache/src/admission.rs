//! Lightweight 16 KiB TinyLFU admission filter (4-bit Count-Min Sketch + Doorkeeper)
//! preventing one-shot short prompts from thrashing L2 Host RAM and L3 V5 SSD while
//! immediately admitting multi-turn repeats (`freq >= 2`) and long prefixes (`>= 2048` tok).

use crate::radix::BlockHash;
use parking_lot::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

/// Number of rows in the 4-bit Count-Min Sketch (`4` independent hashes).
pub const TINYLFU_SKETCH_ROWS: usize = 4;
/// Number of 4-bit counters per row (`8192` counters = `4096 B` per row -> exact `16,384 B` total).
pub const TINYLFU_COUNTERS_PER_ROW: usize = 8_192;
/// Exact byte footprint of the 4-bit Count-Min Sketch (`4 * 4096 = 16,384 B` = 16 KiB).
pub const TINYLFU_SKETCH_BYTES: usize = (TINYLFU_SKETCH_ROWS * TINYLFU_COUNTERS_PER_ROW) / 2;
/// Compact Doorkeeper bitset size (`16,384` bits = `2,048 B`).
const DOORKEEPER_WORDS: usize = 256;
/// Default aging interval (total increments before halving all 4-bit counters & clearing doorkeeper).
pub const DEFAULT_TINYLFU_RESET_THRESHOLD: u64 = 65_536;

/// Admission policy thresholds controlling L2 Host, L1HotMirrored write-through, and L3 SSD.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AdmissionPolicy {
    /// Minimum prefix length (tokens) admitted to L2 Host immediately even on first occurrence.
    pub min_direct_admit_tokens: u32,
    /// Minimum estimated frequency required to admit shorter prefixes (`< min_direct_admit_tokens`).
    pub min_frequency: u8,
    /// Minimum prefix length (tokens) eligible for background `L1 -> L1HotMirrored` write-through.
    pub min_mirror_tokens: u32,
    /// Minimum prefix length (tokens) admitted to L3 V5 SSD on first occurrence.
    pub min_ssd_direct_tokens: u32,
    /// Number of sketch updates before periodic counter halving (recency adaptation).
    pub reset_threshold: u64,
}

impl Default for AdmissionPolicy {
    fn default() -> Self {
        Self {
            min_direct_admit_tokens: 2_048,
            min_frequency: 2,
            min_mirror_tokens: 16_384,
            min_ssd_direct_tokens: 8_192,
            reset_threshold: DEFAULT_TINYLFU_RESET_THRESHOLD,
        }
    }
}

/// Snapshot of TinyLFU admission filter counters for telemetry and tests.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct AdmissionStats {
    pub total_observations: u64,
    pub l2_admitted: u64,
    pub l2_rejected: u64,
    pub l3_admitted: u64,
    pub l3_rejected: u64,
    pub mirror_admitted: u64,
    pub mirror_rejected: u64,
    pub halvings: u64,
    pub sketch_bytes: usize,
}

struct SketchInner {
    /// Packed 4-bit counters: `[TINYLFU_SKETCH_ROWS][TINYLFU_COUNTERS_PER_ROW / 2]` = 16 KiB exact.
    rows: Box<[[u8; TINYLFU_COUNTERS_PER_ROW / 2]; TINYLFU_SKETCH_ROWS]>,
    /// 16,384-bit bloom doorkeeper filtering 1-hit wonders out of the main sketch.
    doorkeeper: Box<[u64; DOORKEEPER_WORDS]>,
    updates_since_reset: u64,
    halvings: u64,
}

impl SketchInner {
    fn new() -> Self {
        Self {
            rows: Box::new([[0u8; TINYLFU_COUNTERS_PER_ROW / 2]; TINYLFU_SKETCH_ROWS]),
            doorkeeper: Box::new([0u64; DOORKEEPER_WORDS]),
            updates_since_reset: 0,
            halvings: 0,
        }
    }

    #[inline(always)]
    fn mix(mut x: u64, seed: u64) -> u64 {
        x = x.wrapping_add(seed);
        x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        x ^ (x >> 31)
    }

    #[inline(always)]
    fn dk_bit(hash: BlockHash, salt: u64) -> (usize, u64) {
        let h = Self::mix(hash, salt);
        let bit_idx = (h as usize) & ((DOORKEEPER_WORDS * 64) - 1);
        (bit_idx >> 6, 1u64 << (bit_idx & 63))
    }

    #[inline]
    fn doorkeeper_check_and_set(&mut self, hash: BlockHash) -> bool {
        let (w0, m0) = Self::dk_bit(hash, 0x9E37_79B9_7F4A_7C15);
        let (w1, m1) = Self::dk_bit(hash, 0x517C_C1B7_2722_0A95);
        let seen = (self.doorkeeper[w0] & m0) != 0 && (self.doorkeeper[w1] & m1) != 0;
        self.doorkeeper[w0] |= m0;
        self.doorkeeper[w1] |= m1;
        seen
    }

    #[inline]
    fn doorkeeper_contains(&self, hash: BlockHash) -> bool {
        let (w0, m0) = Self::dk_bit(hash, 0x9E37_79B9_7F4A_7C15);
        let (w1, m1) = Self::dk_bit(hash, 0x517C_C1B7_2722_0A95);
        (self.doorkeeper[w0] & m0) != 0 && (self.doorkeeper[w1] & m1) != 0
    }

    #[inline(always)]
    fn counter_idx(hash: BlockHash, row: usize) -> (usize, bool) {
        const SEEDS: [u64; TINYLFU_SKETCH_ROWS] = [
            0x243F_6A88_85A3_08D3,
            0x1319_8A2E_0370_7344,
            0xA409_3822_299F_31D0,
            0x082E_FA98_EC4E_6C89,
        ];
        let h = Self::mix(hash, SEEDS[row]);
        let col = (h as usize) & (TINYLFU_COUNTERS_PER_ROW - 1);
        (col >> 1, (col & 1) != 0)
    }

    #[inline]
    fn get_nibble(&self, row: usize, byte_idx: usize, hi: bool) -> u8 {
        let b = self.rows[row][byte_idx];
        if hi {
            (b >> 4) & 0x0F
        } else {
            b & 0x0F
        }
    }

    #[inline]
    fn inc_nibble(&mut self, row: usize, byte_idx: usize, hi: bool) -> u8 {
        let b = self.rows[row][byte_idx];
        if hi {
            let v = ((b >> 4) & 0x0F).saturating_add(1).min(15);
            self.rows[row][byte_idx] = (b & 0x0F) | (v << 4);
            v
        } else {
            let v = (b & 0x0F).saturating_add(1).min(15);
            self.rows[row][byte_idx] = (b & 0xF0) | v;
            v
        }
    }

    fn halve_all(&mut self) {
        for row in self.rows.iter_mut() {
            for byte in row.iter_mut() {
                let lo = (*byte & 0x0F) >> 1;
                let hi = ((*byte >> 4) & 0x0F) >> 1;
                *byte = (hi << 4) | lo;
            }
        }
        self.doorkeeper.fill(0);
        self.updates_since_reset = 0;
        self.halvings = self.halvings.saturating_add(1);
    }

    fn record(&mut self, hash: BlockHash, reset_threshold: u64) -> u8 {
        let in_dk = self.doorkeeper_check_and_set(hash);
        let est = if !in_dk {
            // First sight: recorded in doorkeeper only -> effective frequency = 1.
            1u8
        } else {
            let mut min_val = 15u8;
            for row in 0..TINYLFU_SKETCH_ROWS {
                let (b_idx, hi) = Self::counter_idx(hash, row);
                let v = self.inc_nibble(row, b_idx, hi);
                if v < min_val {
                    min_val = v;
                }
            }
            // Effective frequency is 1 (doorkeeper) + sketch count, saturating at 15.
            min_val.saturating_add(1).min(15)
        };
        self.updates_since_reset = self.updates_since_reset.saturating_add(1);
        if reset_threshold > 0 && self.updates_since_reset >= reset_threshold {
            self.halve_all();
        }
        est
    }

    fn estimate(&self, hash: BlockHash) -> u8 {
        let dk = u8::from(self.doorkeeper_contains(hash));
        let mut min_val = 15u8;
        for row in 0..TINYLFU_SKETCH_ROWS {
            let (b_idx, hi) = Self::counter_idx(hash, row);
            let v = self.get_nibble(row, b_idx, hi);
            if v < min_val {
                min_val = v;
            }
        }
        min_val.saturating_add(dk).min(15)
    }
}

/// Thread-safe 16 KiB TinyLFU admission filter governing L2 Host & L3 V5 SSD admission.
pub struct TinyLfuAdmissionFilter {
    policy: AdmissionPolicy,
    inner: Mutex<SketchInner>,
    total_observations: AtomicU64,
    l2_admitted: AtomicU64,
    l2_rejected: AtomicU64,
    l3_admitted: AtomicU64,
    l3_rejected: AtomicU64,
    mirror_admitted: AtomicU64,
    mirror_rejected: AtomicU64,
}

impl std::fmt::Debug for TinyLfuAdmissionFilter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TinyLfuAdmissionFilter")
            .field("policy", &self.policy)
            .field("stats", &self.stats())
            .finish()
    }
}

impl Default for TinyLfuAdmissionFilter {
    fn default() -> Self {
        Self::new(AdmissionPolicy::default())
    }
}

impl TinyLfuAdmissionFilter {
    pub fn new(policy: AdmissionPolicy) -> Self {
        Self {
            policy,
            inner: Mutex::new(SketchInner::new()),
            total_observations: AtomicU64::new(0),
            l2_admitted: AtomicU64::new(0),
            l2_rejected: AtomicU64::new(0),
            l3_admitted: AtomicU64::new(0),
            l3_rejected: AtomicU64::new(0),
            mirror_admitted: AtomicU64::new(0),
            mirror_rejected: AtomicU64::new(0),
        }
    }

    #[inline]
    pub fn policy(&self) -> AdmissionPolicy {
        self.policy
    }

    /// Record one observation of `hash` and return its updated estimated frequency (`1..=15`).
    pub fn observe(&self, hash: BlockHash) -> u8 {
        self.total_observations.fetch_add(1, Ordering::Relaxed);
        let mut st = self.inner.lock();
        st.record(hash, self.policy.reset_threshold)
    }

    /// Read-only frequency estimate (`0..=15`) without mutating sketch state.
    pub fn estimate_freq(&self, hash: BlockHash) -> u8 {
        self.inner.lock().estimate(hash)
    }

    /// Observe `hash` and decide whether to admit a block/prefix of `prefix_tokens` into L2 Host RAM.
    /// Long prefixes (`>= min_direct_admit_tokens`, default `2048`) or repeats (`freq >= min_frequency`)
    /// are admitted; one-shot short prompts are rejected to prevent thrashing.
    pub fn record_and_should_admit_l2(&self, hash: BlockHash, prefix_tokens: u32) -> bool {
        let freq = self.observe(hash);
        let admit =
            prefix_tokens >= self.policy.min_direct_admit_tokens || freq >= self.policy.min_frequency;
        if admit {
            self.l2_admitted.fetch_add(1, Ordering::Relaxed);
        } else {
            self.l2_rejected.fetch_add(1, Ordering::Relaxed);
        }
        admit
    }

    /// Decide whether a hot GPU-resident prefix should be asynchronously mirrored to L2 (`L1HotMirrored`)
    /// for O(1) zero-D2H GPU eviction and zero-stall cross-DP sharing.
    pub fn should_mirror_l1_hot(&self, hash: BlockHash, prefix_tokens: u32) -> bool {
        let freq = self.estimate_freq(hash);
        let admit =
            prefix_tokens >= self.policy.min_mirror_tokens || freq >= self.policy.min_frequency;
        if admit {
            self.mirror_admitted.fetch_add(1, Ordering::Relaxed);
        } else {
            self.mirror_rejected.fetch_add(1, Ordering::Relaxed);
        }
        admit
    }

    /// Decide whether a prefix should be exported to L3 V5 SSD (cuts SSD write amplification 3-10x).
    /// Admits immediately for long prefixes (`>= min_ssd_direct_tokens`), repeated prompts
    /// (`freq >= min_frequency`), or explicit L2 cold-eviction spill (`from_l2_eviction == true`).
    pub fn should_admit_l3_ssd(
        &self,
        hash: BlockHash,
        prefix_tokens: u32,
        from_l2_eviction: bool,
    ) -> bool {
        let freq = self.estimate_freq(hash);
        let admit = from_l2_eviction
            || prefix_tokens >= self.policy.min_ssd_direct_tokens
            || freq >= self.policy.min_frequency;
        if admit {
            self.l3_admitted.fetch_add(1, Ordering::Relaxed);
        } else {
            self.l3_rejected.fetch_add(1, Ordering::Relaxed);
        }
        admit
    }

    /// Compare candidate frequency against victim frequency (classic TinyLFU replacement rule).
    pub fn should_replace_victim(
        &self,
        candidate_hash: BlockHash,
        candidate_tokens: u32,
        victim_hash: BlockHash,
    ) -> bool {
        if candidate_tokens >= self.policy.min_direct_admit_tokens {
            return true;
        }
        self.estimate_freq(candidate_hash) >= self.estimate_freq(victim_hash)
    }

    pub fn stats(&self) -> AdmissionStats {
        let halvings = self.inner.lock().halvings;
        AdmissionStats {
            total_observations: self.total_observations.load(Ordering::Relaxed),
            l2_admitted: self.l2_admitted.load(Ordering::Relaxed),
            l2_rejected: self.l2_rejected.load(Ordering::Relaxed),
            l3_admitted: self.l3_admitted.load(Ordering::Relaxed),
            l3_rejected: self.l3_rejected.load(Ordering::Relaxed),
            mirror_admitted: self.mirror_admitted.load(Ordering::Relaxed),
            mirror_rejected: self.mirror_rejected.load(Ordering::Relaxed),
            halvings,
            sketch_bytes: TINYLFU_SKETCH_BYTES,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tinylfu_sketch_is_exact_16kib_and_filters_short_one_shots() {
        assert_eq!(TINYLFU_SKETCH_BYTES, 16 * 1024);
        let filter = TinyLfuAdmissionFilter::default();

        // 1. Short one-shot prompt (512 tok): rejected on 1st sight, admitted on 2nd sight!
        let h_short = 0x1122_3344_5566_7788u64;
        assert!(!filter.record_and_should_admit_l2(h_short, 512));
        assert_eq!(filter.estimate_freq(h_short), 1);
        assert!(filter.record_and_should_admit_l2(h_short, 512));
        assert!(filter.estimate_freq(h_short) >= 2);
        assert!(filter.should_mirror_l1_hot(h_short, 512));
        assert!(filter.should_admit_l3_ssd(h_short, 512, false));

        // 2. Long prefix (>= 2048 tok): admitted to L2 immediately on 1st sight!
        let h_long = 0xAABB_CCDD_EEFF_0011u64;
        assert!(filter.record_and_should_admit_l2(h_long, 2048));
        assert!(!filter.should_mirror_l1_hot(h_long, 2048));
        assert!(!filter.should_admit_l3_ssd(h_long, 2048, false));

        // 3. Very long prefix (>= 16384 tok): immediately eligible for L1HotMirrored & L3 SSD!
        let h_vlong = 0x9988_7766_5544_3322u64;
        assert!(filter.record_and_should_admit_l2(h_vlong, 16_384));
        assert!(filter.should_mirror_l1_hot(h_vlong, 16_384));
        assert!(filter.should_admit_l3_ssd(h_vlong, 16_384, false));

        // 4. L2 eviction spillover always eligible for L3 SSD.
        assert!(filter.should_admit_l3_ssd(0xDEAD_BEEFu64, 512, true));

        let st = filter.stats();
        assert_eq!(st.sketch_bytes, 16 * 1024);
        assert_eq!(st.l2_admitted, 3);
        assert_eq!(st.l2_rejected, 1);
    }

    #[test]
    fn tinylfu_periodic_halving_ages_stale_hot_keys() {
        let filter = TinyLfuAdmissionFilter::new(AdmissionPolicy {
            reset_threshold: 16,
            ..Default::default()
        });
        let h_hot = 0xCAFE_BABE_0001u64;
        for _ in 0..10 {
            filter.observe(h_hot);
        }
        let before = filter.estimate_freq(h_hot);
        assert!(before >= 8);

        // Trigger halving via 8 more unrelated observations.
        for i in 0..8u64 {
            filter.observe(0xF000_0000u64 + i);
        }
        let after = filter.estimate_freq(h_hot);
        assert!(after < before, "expected aged freq < {before}, got {after}");
        assert!(filter.stats().halvings >= 1);
    }
}
