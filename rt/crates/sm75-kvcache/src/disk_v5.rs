//! Native Rust L3 V5 `O_DIRECT` SSD Prefix Store (Contract C-103, FastLLM PR #802 layout).
//!
//! Layout under `<root>/v5/`:
//! - `LOCK` — exclusive non-blocking `flock(LOCK_EX | LOCK_NB)` (Unix)
//! - `FORMAT` — `"sm75-prefix-v5 1\n"`
//! - `meta/<sha256>.m` — atomic metadata blobs (`.tmp` + `fdatasync` + `rename` + `fsync(dir)`)
//! - `mm/<sha256>.mm` — atomic optional multimodal feature blobs
//! - `<identity_sha256>/<incarnation_hex16>.v5f` — append-only conversation file:
//!   - Dual 4 KiB ping-pong headers (`FLV5HDR1`, offset `0` and `4096`)
//!   - Dual ping-pong off-grid prompt-end slots (`slot_writing[2]` race guard)
//!   - Append-only 4 KiB-aligned uncompressed `FLV5CHK1` chunk logs (zero zstd on hot read path)
//!
//! Branching creates a child `.v5f` referencing `(parent_inc, parent_kv, parent_kv_digest)`
//! with zero prefix copy. D8 tail truncation (`trim_lru_tail`) respects `trim_floor` and
//! active `pin_extents`, writes the shrunk durable header first, then `ftruncate` + `fdatasync`
//! while preserving `mtime` via `futimens`.

use crate::offload::KvReplicaGroup;
use ahash::{AHashMap, AHashSet};
use parking_lot::{Condvar, Mutex, RwLock};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};
use sm75_core::config::{SsdPrefixCacheConfig, MUSE_SWA_RING_CAP};
use sm75_core::{Result, Sm75Error};
use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File, OpenOptions};
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock, Weak};
use std::thread::{self, JoinHandle};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

/// 4 KiB NVMe / `O_DIRECT` alignment unit.
pub const K_BLOCK: u64 = 4096;
/// Single ping-pong header size (4 KiB).
pub const K_HEADER_BYTES: u64 = 4096;
/// Offset where ping-pong slot 0 begins (`2 * K_HEADER_BYTES`).
pub const K_SLOT_BASE: u64 = 2 * K_HEADER_BYTES;
/// Header magic bytes.
pub const K_HEADER_MAGIC: [u8; 8] = *b"FLV5HDR1";
/// Chunk magic bytes.
pub const K_CHUNK_MAGIC: [u8; 8] = *b"FLV5CHK1";
/// On-disk format version.
pub const K_FORMAT_VERSION: u32 = 1;
/// Contents of `<root>/v5/FORMAT`.
pub const K_FORMAT_TEXT: &str = "sm75-prefix-v5 1\n";

const K_CHUNK_FIXED: usize = 64;
const K_ENTRY_BYTES: usize = 56;
const K_HEADER_CRC_OFF: usize = 240;
const K_TRIM_LEASE: u64 = u64::MAX;

/* ========================================================================= */
/* Hardware SSE4.2 Castagnoli CRC32C (zero external crates)                  */
/* ========================================================================= */

const CRC32C_TABLE: [u32; 256] = {
    let mut table = [0u32; 256];
    let mut i = 0u32;
    while i < 256 {
        let mut c = i;
        let mut k = 0u32;
        while k < 8 {
            c = if (c & 1) != 0 {
                (c >> 1) ^ 0x82F6_3B78
            } else {
                c >> 1
            };
            k += 1;
        }
        table[i as usize] = c;
        i += 1;
    }
    table
};

/// Exact software Castagnoli (`0x82F63B78`) CRC32C fallback.
#[inline]
pub fn crc32c_soft(seed: u32, data: &[u8]) -> u32 {
    let mut crc = !seed;
    for &b in data {
        crc = CRC32C_TABLE[((crc ^ u32::from(b)) & 0xFF) as usize] ^ (crc >> 8);
    }
    !crc
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.2")]
unsafe fn crc32c_sse42(seed: u32, data: &[u8]) -> u32 {
    use std::arch::x86_64::{_mm_crc32_u64, _mm_crc32_u8};
    let mut c = u64::from(!seed);
    let mut chunks = data.chunks_exact(8);
    for chunk in &mut chunks {
        let v = u64::from_le_bytes([
            chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
        ]);
        c = _mm_crc32_u64(c, v);
    }
    let mut c32 = c as u32;
    for &b in chunks.remainder() {
        c32 = _mm_crc32_u8(c32, b);
    }
    !c32
}

/// Hardware SSE4.2 Castagnoli CRC32C with runtime dispatch and exact software fallback.
#[inline]
pub fn crc32c_hw(seed: u32, data: &[u8]) -> u32 {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("sse4.2") {
            // SAFETY: runtime feature check guarantees SSE4.2 availability.
            return unsafe { crc32c_sse42(seed, data) };
        }
    }
    crc32c_soft(seed, data)
}

/* ========================================================================= */
/* 4 KiB-aligned buffer (`posix_memalign(4096)` on Unix)                     */
/* ========================================================================= */

/// Heap buffer guaranteed to be aligned to `K_BLOCK` (4096 bytes) for `O_DIRECT`.
pub struct AlignedBuf {
    ptr: *mut u8,
    len: usize,
    cap: usize,
}

// SAFETY: `AlignedBuf` uniquely owns its allocation and exposes no interior mutability.
unsafe impl Send for AlignedBuf {}
unsafe impl Sync for AlignedBuf {}

fn alloc_aligned_4k(cap: usize) -> Result<*mut u8> {
    let align = K_BLOCK as usize;
    #[cfg(unix)]
    {
        let mut raw: *mut libc::c_void = std::ptr::null_mut();
        // SAFETY: `align` is 4096 (power of two >= sizeof(void*)) and `cap > 0`.
        let rc = unsafe { libc::posix_memalign(&mut raw, align, cap) };
        if rc != 0 || raw.is_null() {
            return Err(Sm75Error::CapacityUnavailable(format!(
                "posix_memalign({align}, {cap}) failed (rc={rc})"
            )));
        }
        // Zero so newly exposed slices are always initialized valid bytes.
        // SAFETY: `raw` is a valid non-overlapping allocation of `cap` bytes.
        unsafe {
            std::ptr::write_bytes(raw as *mut u8, 0, cap);
        }
        Ok(raw as *mut u8)
    }
    #[cfg(not(unix))]
    {
        let layout = std::alloc::Layout::from_size_align(cap, align)
            .map_err(|e| Sm75Error::Internal(format!("aligned layout error: {e}")))?;
        // SAFETY: `cap > 0` and `align` is 4096.
        let raw = unsafe { std::alloc::alloc_zeroed(layout) };
        if raw.is_null() {
            return Err(Sm75Error::CapacityUnavailable(format!(
                "aligned allocation ({cap} bytes) failed"
            )));
        }
        Ok(raw)
    }
}

fn free_aligned_4k(ptr: *mut u8, cap: usize) {
    if ptr.is_null() || cap == 0 {
        return;
    }
    #[cfg(unix)]
    unsafe {
        libc::free(ptr as *mut libc::c_void);
    }
    #[cfg(not(unix))]
    unsafe {
        if let Ok(layout) = std::alloc::Layout::from_size_align(cap, K_BLOCK as usize) {
            std::alloc::dealloc(ptr, layout);
        }
    }
}

impl AlignedBuf {
    /// Allocate a zeroed 4 KiB-aligned buffer with logical length `len` and capacity rounded up to 4 KiB.
    pub fn new(len: usize) -> Result<Self> {
        let cap = round_up_4k_usize(len.max(K_BLOCK as usize))?;
        let ptr = alloc_aligned_4k(cap)?;
        Ok(Self { ptr, len, cap })
    }

    /// Ensure capacity is at least `min_bytes` rounded up to 4 KiB (reallocating only if needed).
    pub fn ensure(&mut self, min_bytes: usize) -> Result<()> {
        let want = round_up_4k_usize(min_bytes.max(K_BLOCK as usize))?;
        if want <= self.cap {
            return Ok(());
        }
        let next = alloc_aligned_4k(want)?;
        free_aligned_4k(self.ptr, self.cap);
        self.ptr = next;
        self.cap = want;
        self.len = self.len.min(self.cap);
        Ok(())
    }

    /// Allocate and copy `src` into a fresh 4 KiB-aligned buffer.
    pub fn from_slice(src: &[u8]) -> Result<Self> {
        let mut buf = Self::new(src.len())?;
        if !src.is_empty() {
            buf.as_mut_slice().copy_from_slice(src);
        }
        Ok(buf)
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn capacity(&self) -> usize {
        self.cap
    }

    pub fn set_len(&mut self, len: usize) -> Result<()> {
        if len > self.cap {
            return Err(Sm75Error::InvalidConfig(format!(
                "AlignedBuf::set_len({len}) exceeds capacity {}",
                self.cap
            )));
        }
        self.len = len;
        Ok(())
    }

    pub fn is_aligned_4k(&self) -> bool {
        (self.ptr as usize) % (K_BLOCK as usize) == 0
    }

    pub fn as_ptr(&self) -> *const u8 {
        self.ptr
    }

    pub fn as_mut_ptr(&mut self) -> *mut u8 {
        self.ptr
    }

    pub fn as_slice(&self) -> &[u8] {
        // SAFETY: `ptr` is valid and zero-initialized up to `cap >= len`.
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }

    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: `ptr` is uniquely owned and valid up to `cap >= len`.
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }

    pub fn as_full_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: `ptr` is uniquely owned and valid up to `cap`.
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.cap) }
    }
}

impl Drop for AlignedBuf {
    fn drop(&mut self) {
        free_aligned_4k(self.ptr, self.cap);
        self.ptr = std::ptr::null_mut();
        self.cap = 0;
        self.len = 0;
    }
}

/* ========================================================================= */
/* Hashing & small helpers                                                   */
/* ========================================================================= */

#[inline]
fn round_up_4k(value: u64) -> u64 {
    value
        .checked_add(K_BLOCK - 1)
        .map_or(u64::MAX & !(K_BLOCK - 1), |v| v & !(K_BLOCK - 1))
}

#[inline]
fn round_up_4k_usize(value: usize) -> Result<usize> {
    let mask = (K_BLOCK as usize) - 1;
    value
        .checked_add(mask)
        .map(|v| v & !mask)
        .ok_or_else(|| Sm75Error::InvalidConfig(format!("4 KiB alignment overflow for {value}")))
}

#[inline]
fn wall_ns() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos() as u64)
}

/// Compute lowercase 64-hex SHA-256 digest of `data`.
pub fn sha256_hex(data: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(data);
    hex::encode(hasher.finalize())
}

#[inline]
fn is_digest(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

fn hex_to_raw(s: &str) -> Option<[u8; 32]> {
    if !is_digest(s) {
        return None;
    }
    let mut raw = [0u8; 32];
    hex::decode_to_slice(s, &mut raw).ok()?;
    Some(raw)
}

fn inc_filename(inc: u64) -> String {
    format!("{inc:016x}.v5f")
}

fn next_nonzero_inc(rng: &mut u64) -> u64 {
    // SplitMix64 seeded from wall clock + address entropy.
    let mut z = *rng;
    z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
    *rng = z;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    let out = z ^ (z >> 31);
    if out == 0 { 1 } else { out }
}

fn initial_rng_seed() -> u64 {
    let t = wall_ns();
    let p = std::process::id() as u64;
    let mut seed = t ^ p.rotate_left(17) ^ 0xA5A5_5A5A_1234_5678;
    let _ = next_nonzero_inc(&mut seed);
    seed
}

fn put_u32(buf: &mut [u8], off: usize, v: u32) {
    buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
}

fn put_u64(buf: &mut [u8], off: usize, v: u64) {
    buf[off..off + 8].copy_from_slice(&v.to_le_bytes());
}

fn get_u32(buf: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
}

fn get_u64(buf: &[u8], off: usize) -> u64 {
    u64::from_le_bytes([
        buf[off],
        buf[off + 1],
        buf[off + 2],
        buf[off + 3],
        buf[off + 4],
        buf[off + 5],
        buf[off + 6],
        buf[off + 7],
    ])
}

/* ========================================================================= */
/* Dual-model typed checkpoint manifests (Qwen4 + Muse-Glimmer)              */
/* ========================================================================= */

/// Content-addressed blob reference (`{"sha256": <64-hex>, "bytes": <u64>}`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BlobRef {
    pub sha256: String,
    pub bytes: u64,
}

impl BlobRef {
    pub fn new(sha256: String, bytes: u64) -> Self {
        Self { sha256, bytes }
    }

    pub fn from_payload(payload: &[u8]) -> Self {
        Self {
            sha256: sha256_hex(payload),
            bytes: payload.len() as u64,
        }
    }

    pub fn to_json_value(&self) -> Value {
        serde_json::json!({
            "sha256": self.sha256,
            "bytes": self.bytes,
        })
    }
}

/// Default self-describing Pool-2 QSA Indexer dtype tag for legacy & FP16 manifests.
pub const DEFAULT_QWEN4_POOL2_DTYPE: &str = "fp16";

fn default_qwen4_pool2_dtype() -> String {
    DEFAULT_QWEN4_POOL2_DTYPE.to_string()
}

/// Qwen4 4-pool checkpoint payload descriptor.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Qwen4PayloadManifest {
    /// Pool 1: QSA K/V pages.
    #[serde(default)]
    pub pool1_qsa_kv: Vec<BlobRef>,
    /// Pool 2: QSA MQA Indexer `compressed_k_cache` pages.
    #[serde(default)]
    pub pool2_indexer_k: Vec<BlobRef>,
    /// Pool 3: GDN FP32 recurrent SSM state snapshots.
    #[serde(default)]
    pub pool3_gdn_ssm: Vec<BlobRef>,
    /// Pool 3: GDN FP16 causal conv1d state snapshots.
    #[serde(default)]
    pub pool3_gdn_conv: Vec<BlobRef>,
    /// Pool 4: PLE dilated conv1d state snapshots.
    #[serde(default)]
    pub pool4_ple_conv: Vec<BlobRef>,
    /// Self-describing Pool-2 format tag (`"fp16"` for legacy/FP16, `"int8_soa132"` for INT8 SoA).
    #[serde(default = "default_qwen4_pool2_dtype")]
    pub pool2_dtype: String,
}

impl Default for Qwen4PayloadManifest {
    fn default() -> Self {
        Self {
            pool1_qsa_kv: Vec::new(),
            pool2_indexer_k: Vec::new(),
            pool3_gdn_ssm: Vec::new(),
            pool3_gdn_conv: Vec::new(),
            pool4_ple_conv: Vec::new(),
            pool2_dtype: default_qwen4_pool2_dtype(),
        }
    }
}

impl Qwen4PayloadManifest {
    pub fn collect_refs(&self, out: &mut Vec<BlobRef>) {
        out.extend(self.pool1_qsa_kv.iter().cloned());
        out.extend(self.pool2_indexer_k.iter().cloned());
        out.extend(self.pool3_gdn_ssm.iter().cloned());
        out.extend(self.pool3_gdn_conv.iter().cloned());
        out.extend(self.pool4_ple_conv.iter().cloned());
    }
}

fn default_muse_swa_ring_cap() -> u32 {
    MUSE_SWA_RING_CAP
}

/// Muse-Glimmer hybrid SWA/Global checkpoint payload descriptor honoring `KvReplicaGroup`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MuseGlimmerPayloadManifest {
    /// Pool 1B: Global NoPE K/V pages (written only by replica-group leader rank).
    #[serde(default)]
    pub pool1b_global_nope_kv: Vec<BlobRef>,
    /// Pool 1A: `SwaRing` 2064 FP16 snapshot stored in checkpoint / ping-pong slot.
    #[serde(default)]
    pub pool1a_swa_ring_snapshot: Option<BlobRef>,
    /// Physical SWA ring buffer capacity (default `2064`).
    #[serde(default = "default_muse_swa_ring_cap")]
    pub swa_ring_cap: u32,
    /// Sequence write position inside `SwaRing` at capture time.
    #[serde(default)]
    pub swa_ring_pos: u64,
    /// `KvReplicaGroup` identifier.
    #[serde(default)]
    pub replica_group_id: u32,
    /// Rank designated as SSD writer for this replica group.
    #[serde(default)]
    pub replica_leader_rank: u32,
    /// True iff this rank is the replica-group leader (`KvReplicaGroup::is_leader`).
    #[serde(default = "default_true")]
    pub is_replica_leader: bool,
    /// Explicit marker set when a non-leader rank skips redundant SSD writes.
    #[serde(default)]
    pub skipped_non_leader: bool,
}

fn default_true() -> bool {
    true
}

impl Default for MuseGlimmerPayloadManifest {
    fn default() -> Self {
        Self {
            pool1b_global_nope_kv: Vec::new(),
            pool1a_swa_ring_snapshot: None,
            swa_ring_cap: MUSE_SWA_RING_CAP,
            swa_ring_pos: 0,
            replica_group_id: 0,
            replica_leader_rank: 0,
            is_replica_leader: true,
            skipped_non_leader: false,
        }
    }
}

impl MuseGlimmerPayloadManifest {
    /// Build a manifest bound to `KvReplicaGroup`, marking non-leaders so redundant writes are skipped.
    pub fn from_replica_group(
        group: KvReplicaGroup,
        pool1b_global_nope_kv: Vec<BlobRef>,
        pool1a_swa_ring_snapshot: Option<BlobRef>,
        swa_ring_pos: u64,
    ) -> Self {
        Self {
            pool1b_global_nope_kv,
            pool1a_swa_ring_snapshot,
            swa_ring_cap: MUSE_SWA_RING_CAP,
            swa_ring_pos,
            replica_group_id: group.group_id,
            replica_leader_rank: group.leader_rank,
            is_replica_leader: group.is_leader,
            skipped_non_leader: !group.is_leader,
        }
    }

    /// Returns `true` only for replica-group leader ranks allowed to write to SSD.
    #[inline]
    pub fn should_write_to_ssd(&self) -> bool {
        self.is_replica_leader && !self.skipped_non_leader
    }

    pub fn collect_refs(&self, out: &mut Vec<BlobRef>) {
        out.extend(self.pool1b_global_nope_kv.iter().cloned());
        if let Some(ref swa) = self.pool1a_swa_ring_snapshot {
            out.push(swa.clone());
        }
    }
}

/// Architecture-agnostic unified V5 SSD payload manifest (Qwen4, Qwen3.8, Muse-Glimmer, and
/// optional DFlash2 draft ring) while keeping `K_FORMAT_VERSION == 1` 100% backward compatible.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HybridTierPayloadManifest {
    #[serde(default)]
    pub arch_tag: String,
    #[serde(default)]
    pub pool1_kv: Vec<BlobRef>,
    #[serde(default)]
    pub pool2_indexer_k: Vec<BlobRef>,
    #[serde(default = "default_qwen4_pool2_dtype")]
    pub pool2_dtype: String,
    #[serde(default)]
    pub state_primary: Vec<BlobRef>,
    #[serde(default)]
    pub state_secondary: Vec<BlobRef>,
    #[serde(default)]
    pub state_aux: Vec<BlobRef>,
    #[serde(default)]
    pub draft_ring: Vec<BlobRef>,
    #[serde(default)]
    pub swa_ring_pos: u64,
    #[serde(default)]
    pub replica_group_id: u32,
    #[serde(default = "default_true_bool")]
    pub replica_is_leader: bool,
}

fn default_true_bool() -> bool {
    true
}

impl Default for HybridTierPayloadManifest {
    fn default() -> Self {
        Self {
            arch_tag: String::new(),
            pool1_kv: Vec::new(),
            pool2_indexer_k: Vec::new(),
            pool2_dtype: default_qwen4_pool2_dtype(),
            state_primary: Vec::new(),
            state_secondary: Vec::new(),
            state_aux: Vec::new(),
            draft_ring: Vec::new(),
            swa_ring_pos: 0,
            replica_group_id: 0,
            replica_is_leader: true,
        }
    }
}

impl HybridTierPayloadManifest {
    pub fn collect_refs(&self, out: &mut Vec<BlobRef>) {
        out.extend(self.pool1_kv.iter().cloned());
        out.extend(self.pool2_indexer_k.iter().cloned());
        out.extend(self.state_primary.iter().cloned());
        out.extend(self.state_secondary.iter().cloned());
        out.extend(self.state_aux.iter().cloned());
        out.extend(self.draft_ring.iter().cloned());
    }

    #[inline]
    pub fn should_write_to_ssd(&self) -> bool {
        self.replica_is_leader
    }
}

/// Model-typed checkpoint payload descriptor covering Qwen4, Muse-Glimmer, and unified Hybrid tiers.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "arch", rename_all = "snake_case")]
pub enum ModelPayloadManifest {
    Qwen4(Qwen4PayloadManifest),
    MuseGlimmer(MuseGlimmerPayloadManifest),
    Hybrid(HybridTierPayloadManifest),
}

impl ModelPayloadManifest {
    pub fn collect_refs(&self, out: &mut Vec<BlobRef>) {
        match self {
            Self::Qwen4(q) => q.collect_refs(out),
            Self::MuseGlimmer(m) => m.collect_refs(out),
            Self::Hybrid(h) => h.collect_refs(out),
        }
    }

    /// Returns `true` when this payload represents a non-leader replica rank.
    pub fn should_skip_non_leader(&self) -> bool {
        match self {
            Self::MuseGlimmer(m) => !m.should_write_to_ssd(),
            Self::Hybrid(h) => !h.should_write_to_ssd(),
            Self::Qwen4(_) => false,
        }
    }
}

fn default_prefix_kind() -> String {
    "prefix".to_string()
}

/// Top-level checkpoint manifest persisted inside V5 chunk logs / ping-pong slots.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DiskCheckpointManifest {
    pub key: String,
    pub identity: String,
    #[serde(default)]
    pub family: String,
    #[serde(default = "default_prefix_kind")]
    pub kind: String,
    #[serde(default)]
    pub length: u32,
    #[serde(default)]
    pub prefix: String,
    #[serde(default)]
    pub provenance: String,
    #[serde(default)]
    pub kv_dtype: String,
    #[serde(default)]
    pub layout: String,
    #[serde(default)]
    pub page_identity: Vec<String>,
    /// Ordered KV bundles; branching references parent prefix indices `0..m` without copying.
    #[serde(default)]
    pub kv_bundles: Vec<Value>,
    /// Off-grid prompt-end checkpoints use dual ping-pong slots instead of permanent chunk logs.
    #[serde(default)]
    pub prompt_end: bool,
    /// Optional model-typed payload descriptor (Qwen4 4-pool or Muse-Glimmer Pool 1B + 1A SWA ring).
    #[serde(default)]
    pub payload: Option<ModelPayloadManifest>,
    #[serde(default)]
    pub created_ns: u64,
}

impl DiskCheckpointManifest {
    /// Collect all `BlobRef`s referenced by `kv_bundles` and typed `payload`.
    pub fn collect_refs(&self) -> Vec<BlobRef> {
        let mut out = Vec::new();
        for b in &self.kv_bundles {
            collect_refs_from_value(b, &mut out);
        }
        if let Some(ref p) = self.payload {
            p.collect_refs(&mut out);
        }
        out
    }

    /// Returns `true` when non-leader Muse replica ranks must skip redundant SSD writes.
    pub fn should_skip_non_leader(&self) -> bool {
        self.payload
            .as_ref()
            .is_some_and(ModelPayloadManifest::should_skip_non_leader)
    }

    /// Return the state-only manifest (with `kv_bundles` stripped for separate chain storage).
    fn as_record(&self, kv_count: u64, created_ns: u64) -> StoredCkptRecord {
        StoredCkptRecord {
            key: self.key.clone(),
            identity: self.identity.clone(),
            family: if self.family.is_empty() {
                self.identity.clone()
            } else {
                self.family.clone()
            },
            kind: if self.kind.is_empty() {
                default_prefix_kind()
            } else {
                self.kind.clone()
            },
            length: self.length,
            prefix: self.prefix.clone(),
            provenance: self.provenance.clone(),
            kv_dtype: self.kv_dtype.clone(),
            layout: self.layout.clone(),
            page_identity: self.page_identity.clone(),
            prompt_end: self.prompt_end,
            payload: self.payload.clone(),
            created_ns,
            kv_count,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct StoredCkptRecord {
    key: String,
    identity: String,
    family: String,
    kind: String,
    length: u32,
    prefix: String,
    provenance: String,
    kv_dtype: String,
    layout: String,
    #[serde(default)]
    page_identity: Vec<String>,
    #[serde(default)]
    prompt_end: bool,
    #[serde(default)]
    payload: Option<ModelPayloadManifest>,
    created_ns: u64,
    kv_count: u64,
}

impl StoredCkptRecord {
    fn collect_state_refs(&self) -> Vec<BlobRef> {
        let mut out = Vec::new();
        if let Some(ref p) = self.payload {
            p.collect_refs(&mut out);
        }
        out
    }

    fn to_manifest(&self, kv_bundles: Vec<Value>) -> DiskCheckpointManifest {
        DiskCheckpointManifest {
            key: self.key.clone(),
            identity: self.identity.clone(),
            family: self.family.clone(),
            kind: self.kind.clone(),
            length: self.length,
            prefix: self.prefix.clone(),
            provenance: self.provenance.clone(),
            kv_dtype: self.kv_dtype.clone(),
            layout: self.layout.clone(),
            page_identity: self.page_identity.clone(),
            kv_bundles,
            prompt_end: self.prompt_end,
            payload: self.payload.clone(),
            created_ns: self.created_ns,
        }
    }
}

fn collect_refs_from_value(value: &Value, out: &mut Vec<BlobRef>) {
    match value {
        Value::Array(items) => {
            for item in items {
                collect_refs_from_value(item, out);
            }
        }
        Value::Object(map) => {
            if let (Some(Value::String(hash)), Some(bytes_val)) =
                (map.get("sha256"), map.get("bytes"))
            {
                if let Some(bytes) = bytes_val.as_u64() {
                    if is_digest(hash) {
                        out.push(BlobRef {
                            sha256: hash.clone(),
                            bytes,
                        });
                        return;
                    }
                }
            }
            for item in map.values() {
                collect_refs_from_value(item, out);
            }
        }
        _ => {}
    }
}

/* ========================================================================= */
/* Binary V5 Header & Chunk codecs                                           */
/* ========================================================================= */

#[derive(Debug, Clone)]
struct V5Header {
    generation: u64,
    incarnation: u64,
    identity: String,
    parent_inc: u64,
    parent_kv: u64,
    parent_kv_digest: String,
    data_start: u64,
    committed: u64,
    slot_cap: u64,
    slot_gen: [u64; 2],
    slot_bytes: [u64; 2],
    created_ns: u64,
}

impl Default for V5Header {
    fn default() -> Self {
        Self {
            generation: 0,
            incarnation: 0,
            identity: String::new(),
            parent_inc: 0,
            parent_kv: 0,
            parent_kv_digest: String::new(),
            data_start: K_SLOT_BASE,
            committed: K_SLOT_BASE,
            slot_cap: 0,
            slot_gen: [0, 0],
            slot_bytes: [0, 0],
            created_ns: 0,
        }
    }
}

fn encode_header(h: &V5Header) -> Vec<u8> {
    let mut buf = vec![0u8; K_HEADER_BYTES as usize];
    buf[0..8].copy_from_slice(&K_HEADER_MAGIC);
    put_u32(&mut buf, 8, K_FORMAT_VERSION);
    put_u64(&mut buf, 16, h.generation);
    put_u64(&mut buf, 24, h.incarnation);
    let id_b = h.identity.as_bytes();
    let id_n = id_b.len().min(64);
    buf[32..32 + id_n].copy_from_slice(&id_b[..id_n]);
    put_u64(&mut buf, 96, h.parent_inc);
    put_u64(&mut buf, 104, h.parent_kv);
    let dig_b = h.parent_kv_digest.as_bytes();
    let dig_n = dig_b.len().min(64);
    buf[112..112 + dig_n].copy_from_slice(&dig_b[..dig_n]);
    put_u64(&mut buf, 176, h.data_start);
    put_u64(&mut buf, 184, h.committed);
    put_u64(&mut buf, 192, h.slot_cap);
    put_u64(&mut buf, 200, h.slot_gen[0]);
    put_u64(&mut buf, 208, h.slot_bytes[0]);
    put_u64(&mut buf, 216, h.slot_gen[1]);
    put_u64(&mut buf, 224, h.slot_bytes[1]);
    put_u64(&mut buf, 232, h.created_ns);
    let crc = crc32c_hw(0, &buf[..K_HEADER_CRC_OFF]);
    put_u32(&mut buf, K_HEADER_CRC_OFF, crc);
    buf
}

enum HeaderDecode {
    Valid(V5Header),
    UnknownVersion,
    Invalid,
}

fn decode_header(buf: &[u8]) -> HeaderDecode {
    if buf.len() < K_HEADER_CRC_OFF + 4 {
        return HeaderDecode::Invalid;
    }
    if buf[0..7] == K_HEADER_MAGIC[0..7] && get_u32(buf, 8) != K_FORMAT_VERSION {
        return HeaderDecode::UnknownVersion;
    }
    if buf[0..8] != K_HEADER_MAGIC || get_u32(buf, 8) != K_FORMAT_VERSION {
        return HeaderDecode::Invalid;
    }
    if crc32c_hw(0, &buf[..K_HEADER_CRC_OFF]) != get_u32(buf, K_HEADER_CRC_OFF) {
        return HeaderDecode::Invalid;
    }
    let Ok(identity) = std::str::from_utf8(&buf[32..96]) else {
        return HeaderDecode::Invalid;
    };
    let identity = identity.to_string();
    let parent_kv_digest = if buf[112] == 0 {
        String::new()
    } else {
        match std::str::from_utf8(&buf[112..176]) {
            Ok(s) if is_digest(s) => s.to_string(),
            _ => return HeaderDecode::Invalid,
        }
    };
    let h = V5Header {
        generation: get_u64(buf, 16),
        incarnation: get_u64(buf, 24),
        identity,
        parent_inc: get_u64(buf, 96),
        parent_kv: get_u64(buf, 104),
        parent_kv_digest,
        data_start: get_u64(buf, 176),
        committed: get_u64(buf, 184),
        slot_cap: get_u64(buf, 192),
        slot_gen: [get_u64(buf, 200), get_u64(buf, 216)],
        slot_bytes: [get_u64(buf, 208), get_u64(buf, 224)],
        created_ns: get_u64(buf, 232),
    };
    let expected_data_start = K_SLOT_BASE.saturating_add(h.slot_cap.saturating_mul(2));
    if h.generation > 0
        && h.data_start >= K_SLOT_BASE
        && h.data_start % K_BLOCK == 0
        && h.committed >= h.data_start
        && h.committed % K_BLOCK == 0
        && h.data_start == expected_data_start
        && is_digest(&h.identity)
    {
        HeaderDecode::Valid(h)
    } else {
        HeaderDecode::Invalid
    }
}

struct ChunkEntry {
    digest: String,
    rel: u64,
    bytes: u64,
    crc: u32,
}

struct ParsedChunk {
    total: u64,
    sequence: u64,
    incarnation: u64,
    entries: Vec<ChunkEntry>,
    kv_json: String,
    ckpt_json: String,
}

struct ChunkImage<'a> {
    header: Vec<u8>,
    blobs: Vec<(&'a str, &'a [u8], u32)>,
    rel: Vec<u64>,
    total: u64,
}

fn build_chunk<'a>(
    incarnation: u64,
    sequence: u64,
    blobs: Vec<(&'a str, &'a [u8])>,
    kv_json: &str,
    ckpt_json: &str,
) -> Result<ChunkImage<'a>> {
    let used = K_CHUNK_FIXED + blobs.len() * K_ENTRY_BYTES + kv_json.len() + ckpt_json.len();
    let header_bytes = round_up_4k(used as u64);
    let mut header = vec![0u8; header_bytes as usize];
    let mut rel = Vec::with_capacity(blobs.len());
    let mut hashed_blobs = Vec::with_capacity(blobs.len());
    let mut at = header_bytes;
    for (digest, payload) in blobs {
        let crc = crc32c_hw(0, payload);
        rel.push(at);
        at = at.saturating_add(round_up_4k(payload.len() as u64));
        hashed_blobs.push((digest, payload, crc));
    }
    let total = at;
    header[0..8].copy_from_slice(&K_CHUNK_MAGIC);
    put_u32(&mut header, 8, K_FORMAT_VERSION);
    put_u32(&mut header, 12, hashed_blobs.len() as u32);
    put_u64(&mut header, 16, total);
    put_u64(&mut header, 24, header_bytes);
    put_u64(&mut header, 32, sequence);
    put_u64(&mut header, 40, incarnation);
    put_u32(&mut header, 48, kv_json.len() as u32);
    put_u32(&mut header, 52, ckpt_json.len() as u32);
    put_u32(&mut header, 56, used as u32);

    let mut off = K_CHUNK_FIXED;
    for (i, (digest, payload, crc)) in hashed_blobs.iter().enumerate() {
        let raw = hex_to_raw(digest).ok_or_else(|| {
            Sm75Error::InvalidConfig(format!("invalid sha256 digest in chunk: {digest}"))
        })?;
        header[off..off + 32].copy_from_slice(&raw);
        put_u64(&mut header, off + 32, rel[i]);
        put_u64(&mut header, off + 40, payload.len() as u64);
        put_u32(&mut header, off + 48, *crc);
        off += K_ENTRY_BYTES;
    }
    header[off..off + kv_json.len()].copy_from_slice(kv_json.as_bytes());
    off += kv_json.len();
    header[off..off + ckpt_json.len()].copy_from_slice(ckpt_json.as_bytes());
    // Field [60..64] is zero while computing header CRC32C.
    let hcrc = crc32c_hw(0, &header[..used]);
    put_u32(&mut header, 60, hcrc);

    Ok(ChunkImage {
        header,
        blobs: hashed_blobs,
        rel,
        total,
    })
}

fn read_chunk(file: &File, offset: u64, limit: u64) -> std::result::Result<ParsedChunk, &'static str> {
    if offset.saturating_add(K_BLOCK) > limit {
        return Err("cache_short_read");
    }
    let mut h = vec![0u8; K_BLOCK as usize];
    if pread_exact(file, &mut h, offset).is_err() {
        return Err("cache_short_read");
    }
    if h[0..8] != K_CHUNK_MAGIC || get_u32(&h, 8) != K_FORMAT_VERSION {
        return Err("cache_record_header");
    }
    let num_blobs = get_u32(&h, 12);
    let total = get_u64(&h, 16);
    let header_bytes = get_u64(&h, 24);
    let sequence = get_u64(&h, 32);
    let incarnation = get_u64(&h, 40);
    let kv_bytes = get_u32(&h, 48);
    let ckpt_bytes = get_u32(&h, 52);
    let used = get_u32(&h, 56);
    let expected_used = (K_CHUNK_FIXED as u64)
        .saturating_add((num_blobs as u64).saturating_mul(K_ENTRY_BYTES as u64))
        .saturating_add(kv_bytes as u64)
        .saturating_add(ckpt_bytes as u64);
    if header_bytes < K_BLOCK
        || header_bytes % K_BLOCK != 0
        || total < header_bytes
        || total % K_BLOCK != 0
        || offset.saturating_add(total) > limit
        || (used as u64) > header_bytes
        || expected_used != (used as u64)
    {
        return Err("cache_record_bounds");
    }
    if header_bytes > K_BLOCK {
        h.resize(header_bytes as usize, 0);
        if pread_exact(file, &mut h[K_BLOCK as usize..], offset + K_BLOCK).is_err() {
            return Err("cache_short_read");
        }
    }
    let stored_crc = get_u32(&h, 60);
    put_u32(&mut h, 60, 0);
    if crc32c_hw(0, &h[..used as usize]) != stored_crc {
        return Err("cache_record_header_crc");
    }
    let mut off = K_CHUNK_FIXED;
    let mut entries = Vec::with_capacity(num_blobs as usize);
    for _ in 0..num_blobs {
        let digest = hex::encode(&h[off..off + 32]);
        let rel = get_u64(&h, off + 32);
        let bytes = get_u64(&h, off + 40);
        let crc = get_u32(&h, off + 48);
        if rel < header_bytes || rel % K_BLOCK != 0 || rel.saturating_add(bytes) > total {
            return Err("cache_object_bounds");
        }
        entries.push(ChunkEntry {
            digest,
            rel,
            bytes,
            crc,
        });
        off += K_ENTRY_BYTES;
    }
    let kv_json = std::str::from_utf8(&h[off..off + kv_bytes as usize])
        .map_err(|_| "cache_kv_utf8")?
        .to_string();
    off += kv_bytes as usize;
    let ckpt_json = std::str::from_utf8(&h[off..off + ckpt_bytes as usize])
        .map_err(|_| "cache_ckpt_utf8")?
        .to_string();
    Ok(ParsedChunk {
        total,
        sequence,
        incarnation,
        entries,
        kv_json,
        ckpt_json,
    })
}

/* ========================================================================= */
/* Cross-platform OS file primitives (`O_DIRECT`, `flock`, `futimens`)       */
/* ========================================================================= */

fn pread_exact(file: &File, mut buf: &mut [u8], mut offset: u64) -> io::Result<()> {
    while !buf.is_empty() {
        let n = read_at_once(file, buf, offset)?;
        if n == 0 {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "short pread",
            ));
        }
        buf = &mut buf[n..];
        offset = offset.saturating_add(n as u64);
    }
    Ok(())
}

fn pread_at_least(file: &File, buf: &mut [u8], min_bytes: usize, mut offset: u64) -> io::Result<usize> {
    let mut got = 0usize;
    while got < buf.len() {
        let n = read_at_once(file, &mut buf[got..], offset)?;
        if n == 0 {
            break;
        }
        got += n;
        offset = offset.saturating_add(n as u64);
    }
    if got >= min_bytes {
        Ok(got)
    } else {
        Err(io::Error::new(
            io::ErrorKind::UnexpectedEof,
            "short O_DIRECT pread",
        ))
    }
}

fn read_at_once(file: &File, buf: &mut [u8], offset: u64) -> io::Result<usize> {
    loop {
        #[cfg(unix)]
        let res = {
            use std::os::unix::fs::FileExt;
            file.read_at(buf, offset)
        };
        #[cfg(windows)]
        let res = {
            use std::os::windows::fs::FileExt;
            file.seek_read(buf, offset)
        };
        #[cfg(not(any(unix, windows)))]
        let res: io::Result<usize> = Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "positional read unsupported",
        ));
        match res {
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            other => return other,
        }
    }
}

fn pwrite_all(file: &File, mut buf: &[u8], mut offset: u64) -> io::Result<()> {
    while !buf.is_empty() {
        #[cfg(unix)]
        let res = {
            use std::os::unix::fs::FileExt;
            file.write_at(buf, offset)
        };
        #[cfg(windows)]
        let res = {
            use std::os::windows::fs::FileExt;
            file.seek_write(buf, offset)
        };
        #[cfg(not(any(unix, windows)))]
        let res: io::Result<usize> = Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "positional write unsupported",
        ));
        match res {
            Ok(0) => {
                return Err(io::Error::new(
                    io::ErrorKind::WriteZero,
                    "pwrite returned 0",
                ));
            }
            Ok(n) => {
                buf = &buf[n..];
                offset = offset.saturating_add(n as u64);
            }
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

fn write_chunk_at(file: &File, image: &ChunkImage<'_>, offset: u64) -> io::Result<()> {
    static ZEROS: [u8; K_BLOCK as usize] = [0u8; K_BLOCK as usize];
    pwrite_all(file, &image.header, offset)?;
    let mut cur = offset.saturating_add(image.header.len() as u64);
    for (_, payload, _) in &image.blobs {
        pwrite_all(file, payload, cur)?;
        let padded = round_up_4k(payload.len() as u64);
        let pad = (padded - payload.len() as u64) as usize;
        if pad > 0 {
            pwrite_all(file, &ZEROS[..pad], cur.saturating_add(payload.len() as u64))?;
        }
        cur = cur.saturating_add(padded);
    }
    Ok(())
}

fn fdatasync_file(file: &File) -> io::Result<()> {
    #[cfg(target_os = "linux")]
    {
        use std::os::unix::io::AsRawFd;
        // SAFETY: valid open file descriptor.
        let rc = unsafe { libc::fdatasync(file.as_raw_fd()) };
        if rc != 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(())
    }
    #[cfg(not(target_os = "linux"))]
    {
        file.sync_data()
    }
}

fn sync_dir(dir: &Path) -> io::Result<()> {
    #[cfg(unix)]
    {
        use std::ffi::CString;
        use std::os::unix::ffi::OsStrExt;
        let c_dir = CString::new(dir.as_os_str().as_bytes())
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "invalid dir path"))?;
        // SAFETY: valid NUL-terminated path; O_RDONLY | O_DIRECTORY | O_CLOEXEC.
        let fd = unsafe {
            libc::open(
                c_dir.as_ptr(),
                libc::O_RDONLY | libc::O_DIRECTORY | libc::O_CLOEXEC,
            )
        };
        if fd < 0 {
            return Err(io::Error::last_os_error());
        }
        // SAFETY: fd is valid; always closed before returning.
        let rc = unsafe { libc::fsync(fd) };
        let err = io::Error::last_os_error();
        unsafe {
            libc::close(fd);
        }
        if rc != 0 {
            return Err(err);
        }
        Ok(())
    }
    #[cfg(not(unix))]
    {
        let _ = dir;
        Ok(())
    }
}

fn open_exclusive_lock(path: &Path) -> Result<File> {
    let mut opts = OpenOptions::new();
    opts.read(true).write(true).create(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    let file = opts.open(path)?;
    #[cfg(unix)]
    {
        use std::os::unix::io::AsRawFd;
        // SAFETY: valid open fd for exclusive non-blocking flock.
        let rc = unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) };
        if rc != 0 {
            return Err(Sm75Error::Internal(format!(
                "v5_lock_held: another process holds {}",
                path.display()
            )));
        }
    }
    Ok(file)
}

fn open_data_file(path: &Path, create_new: bool) -> io::Result<File> {
    let mut opts = OpenOptions::new();
    opts.read(true).write(true);
    if create_new {
        opts.create_new(true);
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    opts.open(path)
}

fn open_read_file_direct(path: &Path, want_direct: bool) -> io::Result<(File, bool)> {
    static WARNED_DIRECT_FALLBACK: AtomicBool = AtomicBool::new(false);

    #[cfg(target_os = "linux")]
    {
        use std::ffi::CString;
        use std::os::unix::ffi::OsStrExt;
        use std::os::unix::io::{AsRawFd, FromRawFd};
        if want_direct {
            if let Ok(c_path) = CString::new(path.as_os_str().as_bytes()) {
                // SAFETY: NUL-terminated path with read-only flags.
                let fd = unsafe {
                    libc::open(
                        c_path.as_ptr(),
                        libc::O_RDONLY | libc::O_CLOEXEC | libc::O_DIRECT,
                    )
                };
                if fd >= 0 {
                    // SAFETY: newly acquired fd owned solely by returned File.
                    return Ok((unsafe { File::from_raw_fd(fd) }, true));
                }
                let err = io::Error::last_os_error();
                if !WARNED_DIRECT_FALLBACK.swap(true, Ordering::Relaxed) {
                    tracing::warn!(
                        path = %path.display(),
                        error = %err,
                        "O_DIRECT unavailable; falling back to buffered pread"
                    );
                }
            }
        }
        let file = File::open(path)?;
        // SAFETY: valid open fd; advisory sequential hint only.
        unsafe {
            libc::posix_fadvise(file.as_raw_fd(), 0, 0, libc::POSIX_FADV_SEQUENTIAL);
        }
        return Ok((file, false));
    }

    #[cfg(not(target_os = "linux"))]
    {
        if want_direct && !WARNED_DIRECT_FALLBACK.swap(true, Ordering::Relaxed) {
            tracing::warn!(
                path = %path.display(),
                "O_DIRECT unsupported on this OS; falling back to buffered pread"
            );
        }
        Ok((File::open(path)?, false))
    }
}

fn physical_bytes_of_file(file: &File) -> u64 {
    let Ok(meta) = file.metadata() else {
        return 0;
    };
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        meta.blocks().saturating_mul(512)
    }
    #[cfg(not(unix))]
    {
        meta.len()
    }
}

fn physical_bytes_of_path(path: &Path) -> u64 {
    let Ok(meta) = fs::symlink_metadata(path) else {
        return 0;
    };
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        meta.blocks().saturating_mul(512)
    }
    #[cfg(not(unix))]
    {
        meta.len()
    }
}

#[cfg(unix)]
fn capture_mtime(file: &File) -> Option<(i64, i64)> {
    use std::os::unix::fs::MetadataExt;
    let meta = file.metadata().ok()?;
    Some((meta.mtime(), meta.mtime_nsec()))
}

#[cfg(not(unix))]
fn capture_mtime(_file: &File) -> Option<(i64, i64)> {
    None
}

#[cfg(target_os = "linux")]
fn restore_mtime(file: &File, mtime: Option<(i64, i64)>) {
    use std::os::unix::io::AsRawFd;
    let Some((sec, nsec)) = mtime else { return };
    let times = [
        libc::timespec {
            tv_sec: 0,
            tv_nsec: libc::UTIME_OMIT,
        },
        libc::timespec {
            tv_sec: sec as libc::time_t,
            tv_nsec: nsec as libc::c_long,
        },
    ];
    // SAFETY: valid open fd and 2-element timespec array.
    unsafe {
        let _ = libc::futimens(file.as_raw_fd(), times.as_ptr());
    }
}

#[cfg(not(target_os = "linux"))]
fn restore_mtime(_file: &File, _mtime: Option<(i64, i64)>) {}

fn remove_file_and_sync(path: &Path) {
    let _ = match fs::remove_file(path) {
        Ok(()) => Ok(()),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(e),
    };
    if let Some(parent) = path.parent() {
        let _ = sync_dir(parent);
    }
}

/* ========================================================================= */
/* In-memory index structures (100% safe, zero raw pointers)                 */
/* ========================================================================= */

#[derive(Debug, Clone, Copy)]
struct BlobLoc {
    offset: u64,
    bytes: u64,
    crc: u32,
    /// `-1` for append-only data chunk, `0` or `1` for dual ping-pong prompt-end slots.
    slot: i32,
}

#[derive(Debug, Clone, Copy)]
struct ChunkRec {
    offset: u64,
    total: u64,
    kv_end: usize,
}

struct CkptRec {
    key: String,
    identity: String,
    family: String,
    kind: String,
    prefix: String,
    provenance: String,
    kv_dtype: String,
    length: u32,
    created_ns: u64,
    kv_count: u64,
    record: StoredCkptRecord,
    state_digest: String,
    file_inc: u64,
    slot: i32,
    chunk_offset: u64,
    retired: bool,
}

struct FileRec {
    inc: u64,
    identity: String,
    path: PathBuf,
    header: V5Header,
    active_header: usize,
    parent_inc: Option<u64>,
    own_kv: Vec<Value>,
    blobs: AHashMap<String, Vec<BlobLoc>>,
    slot_digests: [Vec<String>; 2],
    slot_ckpt: [Option<Arc<CkptRec>>; 2],
    chunk_seq: u64,
    physical: u64,
    last_touch: u64,
    own_touch: u64,
    mtime: SystemTime,
    chunks: Vec<ChunkRec>,
    /// Multiset of byte-end offsets protected by active read pins in this file (D8).
    pin_extents: BTreeMap<u64, usize>,
    pins: usize,
    slot_pins: [usize; 2],
    children: usize,
    /// Writer race guard: reader refuses to pin a slot currently selected for overwrite.
    slot_writing: [bool; 2],
    lease: u64,
    ckpts: Vec<Arc<CkptRec>>,
}

impl FileRec {
    fn kv_len(&self) -> u64 {
        self.header.parent_kv + self.own_kv.len() as u64
    }

    fn max_pin_extent(&self) -> Option<u64> {
        self.pin_extents.keys().next_back().copied()
    }

    fn add_pin_extent(&mut self, end: u64) {
        *self.pin_extents.entry(end).or_insert(0) += 1;
    }

    fn remove_pin_extent(&mut self, end: u64) {
        if let Some(cnt) = self.pin_extents.get_mut(&end) {
            if *cnt <= 1 {
                self.pin_extents.remove(&end);
            } else {
                *cnt -= 1;
            }
        }
    }

    fn drop_slot_locs(&mut self, digest: &str, slot: i32) {
        let remove_entry = if let Some(locs) = self.blobs.get_mut(digest) {
            locs.retain(|l| l.slot != slot);
            locs.is_empty()
        } else {
            false
        };
        if remove_entry {
            self.blobs.remove(digest);
        }
    }
}

/// Public checkpoint row returned by listing/prefix-matching queries.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct V5CheckpointRow {
    pub key: String,
    pub identity: String,
    pub family_identity: String,
    pub kind: String,
    pub kv_dtype: String,
    pub provenance: String,
    pub state_digest: String,
    pub length: u32,
    pub created_ns: u64,
    pub file_inc: u64,
    pub slot: i32,
}

/// Result of a durable `commit_sync` call.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CommitOutcome {
    pub file_inc: u64,
    pub used_slot: Option<usize>,
    pub branched: bool,
    pub dedup_hit: bool,
    pub skipped_non_leader: bool,
    pub bytes_committed: u64,
}

/// Snapshot of V5 store counters and usage.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct V5StoreProfile {
    pub files: usize,
    pub checkpoints: usize,
    pub used_bytes: u64,
    pub other_bytes: u64,
    pub quota_bytes: u64,
    pub commits: u64,
    pub commit_bytes: u64,
    pub dedup: u64,
    pub branches: u64,
    pub new_files: u64,
    pub appends: u64,
    pub slot_writes: u64,
    pub slot_fallbacks: u64,
    pub skipped_quota: u64,
    pub skipped_too_large: u64,
    pub skipped_non_leader: u64,
    pub deletes: u64,
    pub trims: u64,
    pub trim_bytes: u64,
    pub trim_failures: u64,
    pub loads: u64,
    pub load_bytes: u64,
    pub startup_files: u64,
    pub startup_dropped: u64,
    pub startup_truncated: u64,
}

#[derive(Default)]
struct StoreCounters {
    commits: u64,
    commit_bytes: u64,
    dedup: u64,
    branches: u64,
    new_files: u64,
    appends: u64,
    slot_writes: u64,
    slot_fallbacks: u64,
    skipped_quota: u64,
    skipped_too_large: u64,
    skipped_non_leader: u64,
    deletes: u64,
    trims: u64,
    trim_bytes: u64,
    trim_failures: u64,
    loads: u64,
    load_bytes: u64,
    startup_files: u64,
    startup_dropped: u64,
    startup_truncated: u64,
}

type EraseObserver = Arc<dyn Fn(&str, &str) + Send + Sync>;
type ReclaimPredicate = Arc<dyn Fn(&str, &str) -> bool + Send + Sync>;

struct StoreState {
    files: AHashMap<u64, FileRec>,
    ckpts: AHashMap<(String, String), Arc<CkptRec>>,
    index_gen: u64,
    page_refs: AHashMap<String, AHashMap<String, u32>>,
    /// Refcounted chain pin map protecting active append/branch parents from eviction.
    busy: AHashMap<u64, usize>,
    /// Files currently being appended or having a slot written by an active `commit_sync`.
    writing_files: AHashSet<u64>,
    used_bytes: u64,
    other_bytes: u64,
    touch_clock: u64,
    next_writer: u64,
    rng: u64,
    counters: StoreCounters,
    erase_observer: Option<EraseObserver>,
    reclaim_predicate: Option<ReclaimPredicate>,
}

impl StoreState {
    fn touch_chain(&mut self, inc: u64) {
        self.touch_clock = self.touch_clock.saturating_add(1);
        let now = self.touch_clock;
        if let Some(f) = self.files.get_mut(&inc) {
            f.own_touch = now;
        }
        let mut cur = Some(inc);
        let mut guard = 0usize;
        while let Some(id) = cur {
            if guard > 4096 {
                break;
            }
            guard += 1;
            let parent = if let Some(f) = self.files.get_mut(&id) {
                f.last_touch = now;
                f.parent_inc
            } else {
                None
            };
            cur = parent;
        }
    }

    fn is_in_chain(&self, start_inc: u64, target_inc: u64) -> bool {
        let mut cur = Some(start_inc);
        let mut guard = 0usize;
        while let Some(id) = cur {
            if id == target_inc {
                return true;
            }
            if guard > 4096 {
                break;
            }
            guard += 1;
            cur = self.files.get(&id).and_then(|f| f.parent_inc);
        }
        false
    }

    fn collect_chain_incs(&self, start_inc: u64) -> Vec<u64> {
        let mut out = Vec::new();
        let mut cur = Some(start_inc);
        let mut guard = 0usize;
        while let Some(id) = cur {
            if guard > 4096 {
                break;
            }
            guard += 1;
            out.push(id);
            cur = self.files.get(&id).and_then(|f| f.parent_inc);
        }
        out
    }

    fn kv_at(&self, start_inc: u64, index: u64) -> Option<&Value> {
        let mut cur = Some(start_inc);
        let mut guard = 0usize;
        while let Some(id) = cur {
            if guard > 4096 {
                break;
            }
            guard += 1;
            let f = self.files.get(&id)?;
            if index < f.header.parent_kv {
                cur = f.parent_inc;
            } else {
                return f.own_kv.get((index - f.header.parent_kv) as usize);
            }
        }
        None
    }

    fn assemble_kv(&self, start_inc: u64, count: u64) -> Vec<Value> {
        assemble_kv_from_map(&self.files, start_inc, count)
    }

    fn kv_digest(&self, start_inc: u64, count: u64) -> String {
        kv_digest_from_map(&self.files, start_inc, count)
    }

    fn find_blob(&self, start_inc: u64, digest: &str) -> Option<(u64, BlobLoc)> {
        let mut cur = Some(start_inc);
        let mut guard = 0usize;
        while let Some(id) = cur {
            if guard > 4096 {
                break;
            }
            guard += 1;
            let f = self.files.get(&id)?;
            if let Some(locs) = f.blobs.get(digest) {
                if let Some(first) = locs.first() {
                    return Some((id, *first));
                }
            }
            cur = f.parent_inc;
        }
        None
    }

    /// Restore lookup: in the checkpoint's own file, only data chunks or its own (pinned) slot;
    /// in ancestors, only data chunks (never unpinned slots a writer could overwrite).
    fn find_blob_for(
        &self,
        start_inc: u64,
        home_slot: i32,
        digest: &str,
        bytes: u64,
    ) -> Option<(u64, BlobLoc)> {
        let mut cur = Some(start_inc);
        let mut guard = 0usize;
        while let Some(id) = cur {
            if guard > 4096 {
                break;
            }
            guard += 1;
            let f = self.files.get(&id)?;
            if let Some(locs) = f.blobs.get(digest) {
                for loc in locs {
                    if loc.bytes == bytes
                        && (loc.slot < 0 || (id == start_inc && loc.slot == home_slot))
                    {
                        return Some((id, *loc));
                    }
                }
            }
            cur = f.parent_inc;
        }
        None
    }

    fn find_ckpt(&self, identity: &str, key: &str) -> Option<Arc<CkptRec>> {
        let c = self.ckpts.get(&(identity.to_string(), key.to_string()))?;
        if c.retired {
            None
        } else {
            Some(Arc::clone(c))
        }
    }

    fn update_page_refs(&mut self, c: &CkptRec, add: bool) {
        let refs = self.page_refs.entry(c.identity.clone()).or_default();
        for page in &c.record.page_identity {
            if add {
                *refs.entry(page.clone()).or_insert(0) += 1;
            } else if let Some(cnt) = refs.get_mut(page) {
                if *cnt <= 1 {
                    refs.remove(page);
                } else {
                    *cnt -= 1;
                }
            }
        }
        if refs.is_empty() {
            self.page_refs.remove(&c.identity);
        }
    }

    fn index_ckpt(&mut self, c: Arc<CkptRec>) {
        let map_key = (c.identity.clone(), c.key.clone());
        if let Some(prev) = self.ckpts.insert(map_key, Arc::clone(&c)) {
            self.update_page_refs(&prev, false);
        }
        self.update_page_refs(&c, true);
        if let Some(f) = self.files.get_mut(&c.file_inc) {
            f.ckpts.push(c);
        }
    }

    fn unindex_ckpt(&mut self, c: &Arc<CkptRec>) {
        let map_key = (c.identity.clone(), c.key.clone());
        let matches = self
            .ckpts
            .get(&map_key)
            .is_some_and(|existing| Arc::ptr_eq(existing, c));
        if matches {
            self.ckpts.remove(&map_key);
            self.update_page_refs(c, false);
        }
        if let Some(f) = self.files.get_mut(&c.file_inc) {
            f.ckpts.retain(|item| !Arc::ptr_eq(item, c));
        }
    }

    fn capture_index_snapshot(&mut self) -> (u64, Vec<Arc<CkptRec>>) {
        self.index_gen = self.index_gen.saturating_add(1);
        let ckpts = self.ckpts.values().cloned().collect();
        (self.index_gen, ckpts)
    }

    /// Lowest byte offset of `file_inc` required by any live descendant branch point or blob ref.
    fn trim_floor(&self, file_inc: u64) -> u64 {
        let Some(f) = self.files.get(&file_inc) else {
            return K_SLOT_BASE;
        };
        let mut floor = f.header.data_start;
        for d in self.files.values() {
            if d.inc == file_inc {
                continue;
            }
            let Some(pinc) = d.parent_inc else {
                continue;
            };
            if !self.is_in_chain(pinc, file_inc) {
                continue;
            }
            if pinc == file_inc && d.header.parent_kv > f.header.parent_kv {
                let own = (d.header.parent_kv - f.header.parent_kv) as usize;
                for rec in &f.chunks {
                    if rec.kv_end >= own {
                        floor = floor.max(rec.offset.saturating_add(rec.total));
                        break;
                    }
                }
            }
            for c in &d.ckpts {
                for r in c.record.collect_state_refs() {
                    if let Some((owner, loc)) = self.find_blob_for(d.inc, c.slot, &r.sha256, r.bytes)
                    {
                        if owner == file_inc && loc.slot < 0 {
                            floor = floor.max(loc.offset.saturating_add(loc.bytes));
                        }
                    }
                }
            }
        }
        floor
    }

    /// Per-chain-file byte end offsets needed by checkpoint `c` (including assembled KV refs).
    fn pin_extents_for(&self, c: &CkptRec, kv_bundles: &[Value]) -> Vec<(u64, u64)> {
        let mut refs = c.record.collect_state_refs();
        for bundle in kv_bundles {
            collect_refs_from_value(bundle, &mut refs);
        }
        let mut out = Vec::new();
        let mut kv_needed = c.kv_count;
        let mut cur = Some(c.file_inc);
        let mut guard = 0usize;
        while let Some(fid) = cur {
            if guard > 4096 {
                break;
            }
            guard += 1;
            let Some(f) = self.files.get(&fid) else {
                break;
            };
            let mut end = f.header.data_start;
            let own = kv_needed.saturating_sub(f.header.parent_kv) as usize;
            if own > 0 {
                for rec in &f.chunks {
                    if rec.kv_end >= own {
                        end = end.max(rec.offset.saturating_add(rec.total));
                        break;
                    }
                }
            }
            if fid == c.file_inc && c.slot < 0 {
                for rec in &f.chunks {
                    if rec.offset == c.chunk_offset {
                        end = end.max(rec.offset.saturating_add(rec.total));
                        break;
                    }
                }
            }
            for r in &refs {
                if let Some((owner, loc)) =
                    self.find_blob_for(c.file_inc, c.slot, &r.sha256, r.bytes)
                {
                    if owner == fid && loc.slot < 0 {
                        end = end.max(loc.offset.saturating_add(loc.bytes));
                    }
                }
            }
            out.push((fid, end));
            kv_needed = kv_needed.min(f.header.parent_kv);
            cur = f.parent_inc;
        }
        out
    }

    fn alloc_inc(&mut self) -> u64 {
        loop {
            let cand = next_nonzero_inc(&mut self.rng);
            if !self.files.contains_key(&cand) {
                return cand;
            }
        }
    }
}

fn assemble_kv_from_map(
    files: &AHashMap<u64, FileRec>,
    start_inc: u64,
    count: u64,
) -> Vec<Value> {
    let mut segments: Vec<(u64, u64, u64)> = Vec::new();
    let mut remaining = count;
    let mut cur = Some(start_inc);
    let mut guard = 0usize;
    while let Some(id) = cur {
        if guard > 4096 || remaining == 0 {
            break;
        }
        guard += 1;
        let Some(f) = files.get(&id) else {
            break;
        };
        let parent_kv = f.header.parent_kv;
        if remaining > parent_kv {
            segments.push((id, parent_kv, remaining));
            remaining = parent_kv;
        }
        cur = f.parent_inc;
    }
    let mut out = Vec::with_capacity(count as usize);
    for (id, start_k, end_k) in segments.into_iter().rev() {
        if let Some(f) = files.get(&id) {
            let hi = (end_k - start_k) as usize;
            let hi = hi.min(f.own_kv.len());
            out.extend(f.own_kv[..hi].iter().cloned());
        }
    }
    out
}

fn kv_digest_from_map(files: &AHashMap<u64, FileRec>, start_inc: u64, count: u64) -> String {
    let kv = assemble_kv_from_map(files, start_inc, count);
    let mut hasher = Sha256::new();
    for item in &kv {
        if let Ok(compact) = serde_json::to_string(item) {
            hasher.update(compact.as_bytes());
            hasher.update(b"\n");
        }
    }
    hex::encode(hasher.finalize())
}

fn parse_ckpt_record(text: &str, file_inc: u64, slot: i32) -> Option<Arc<CkptRec>> {
    let rec: StoredCkptRecord = serde_json::from_str(text).ok()?;
    if !is_digest(&rec.key) || !is_digest(&rec.identity) {
        return None;
    }
    Some(Arc::new(CkptRec {
        key: rec.key.clone(),
        identity: rec.identity.clone(),
        family: rec.family.clone(),
        kind: rec.kind.clone(),
        prefix: rec.prefix.clone(),
        provenance: rec.provenance.clone(),
        kv_dtype: rec.kv_dtype.clone(),
        length: rec.length,
        created_ns: rec.created_ns,
        kv_count: rec.kv_count,
        state_digest: sha256_hex(text.as_bytes()),
        record: rec,
        file_inc,
        slot,
        chunk_offset: 0,
        retired: false,
    }))
}

/* ========================================================================= */
/* RAII Guards                                                               */
/* ========================================================================= */

/// Active read pin preventing eviction or tail truncation below needed byte extents.
pub struct V5Pin {
    state: Weak<Mutex<StoreState>>,
    chain: Vec<u64>,
    extents: Vec<(u64, u64)>,
    slot: Option<(u64, usize)>,
}

impl Drop for V5Pin {
    fn drop(&mut self) {
        let Some(state_arc) = self.state.upgrade() else {
            return;
        };
        let mut st = state_arc.lock();
        for inc in &self.chain {
            if let Some(f) = st.files.get_mut(inc) {
                f.pins = f.pins.saturating_sub(1);
            }
        }
        for (inc, end) in &self.extents {
            if let Some(f) = st.files.get_mut(inc) {
                f.remove_pin_extent(*end);
            }
        }
        if let Some((inc, s)) = self.slot {
            if let Some(f) = st.files.get_mut(&inc) {
                f.slot_pins[s] = f.slot_pins[s].saturating_sub(1);
            }
        }
    }
}

struct BusyGuard {
    state: Arc<Mutex<StoreState>>,
    incs: Vec<u64>,
}

impl Drop for BusyGuard {
    fn drop(&mut self) {
        let mut st = self.state.lock();
        for inc in &self.incs {
            if let Some(cnt) = st.busy.get_mut(inc) {
                if *cnt <= 1 {
                    st.busy.remove(inc);
                } else {
                    *cnt -= 1;
                }
            }
        }
    }
}

struct WritingFileGuard {
    state: Arc<Mutex<StoreState>>,
    target: Option<u64>,
}

impl Drop for WritingFileGuard {
    fn drop(&mut self) {
        if let Some(inc) = self.target.take() {
            let mut st = self.state.lock();
            st.writing_files.remove(&inc);
        }
    }
}

struct TrimLeaseGuard {
    state: Arc<Mutex<StoreState>>,
    inc: u64,
    active: bool,
}

impl Drop for TrimLeaseGuard {
    fn drop(&mut self) {
        if self.active {
            let mut st = self.state.lock();
            if let Some(f) = st.files.get_mut(&self.inc) {
                if f.lease == K_TRIM_LEASE {
                    f.lease = 0;
                }
            }
        }
    }
}

struct SlotWritingGuard {
    state: Arc<Mutex<StoreState>>,
    target: Option<(u64, usize)>,
}

impl Drop for SlotWritingGuard {
    fn drop(&mut self) {
        if let Some((inc, slot)) = self.target.take() {
            let mut st = self.state.lock();
            if let Some(f) = st.files.get_mut(&inc) {
                f.slot_writing[slot] = false;
            }
        }
    }
}

/* ========================================================================= */
/* 8-thread LBA-sorted O_DIRECT Zero-Copy Streaming Restore (`V5StreamSession`) */
/* ========================================================================= */

/// Caller-owned destination descriptor for zero-copy `O_DIRECT` streaming restore.
pub struct BlobReadRequest {
    pub digest: String,
    pub expected_bytes: u64,
    pub dst: *mut u8,
    pub dst_capacity: usize,
}

// SAFETY: caller guarantees disjoint valid buffers for the duration of `read_batch_into_aligned`.
unsafe impl Send for BlobReadRequest {}
unsafe impl Sync for BlobReadRequest {}

/// Safe owned-buffer alternative to `BlobReadRequest` backed by 4 KiB-aligned `AlignedBuf`.
pub struct OwnedBlobRead {
    pub digest: String,
    pub expected_bytes: u64,
    pub buf: AlignedBuf,
}

/// Telemetry returned by every `V5StreamSession::read_batch_into_aligned*` invocation.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct StreamBatchTelemetry {
    pub bytes_read: u64,
    pub elapsed_ms: f64,
    pub mib_per_s: f64,
    pub direct_io_files: usize,
    pub verified_blobs: usize,
}

#[derive(Clone, Copy)]
struct StreamBlobEntry {
    file_idx: usize,
    offset: u64,
    bytes: u64,
    crc: u32,
}

struct ReqPtr(*const BlobReadRequest);
// SAFETY: `ReqPtr` is only dereferenced while `read_batch_into_aligned` blocks waiting for completion.
unsafe impl Send for ReqPtr {}
unsafe impl Sync for ReqPtr {}

struct StreamBatchShared {
    stopping: bool,
    batch_gen: u64,
    workers_done: usize,
    cur_reqs: ReqPtr,
    cur_reqs_len: usize,
    cur_plan: Vec<(usize, StreamBlobEntry)>,
    batch_err: Option<String>,
}

struct StreamPoolInner {
    worker_count: usize,
    fds: Vec<Arc<File>>,
    fd_direct: Vec<bool>,
    blobs: AHashMap<String, StreamBlobEntry>,
    sync: Mutex<StreamBatchShared>,
    cv: Condvar,
    done_cv: Condvar,
    next_idx: AtomicUsize,
    batch_failed: AtomicBool,
    read_bytes: AtomicU64,
    verified_blobs: AtomicU64,
    read_ns: AtomicU64,
}

struct StreamPool {
    inner: Arc<StreamPoolInner>,
    workers: Vec<JoinHandle<()>>,
}

impl StreamPool {
    fn start(
        read_threads: usize,
        fds: Vec<Arc<File>>,
        fd_direct: Vec<bool>,
        blobs: AHashMap<String, StreamBlobEntry>,
    ) -> Self {
        let n = read_threads.clamp(1, 64);
        let inner = Arc::new(StreamPoolInner {
            worker_count: n,
            fds,
            fd_direct,
            blobs,
            sync: Mutex::new(StreamBatchShared {
                stopping: false,
                batch_gen: 0,
                workers_done: 0,
                cur_reqs: ReqPtr(std::ptr::null()),
                cur_reqs_len: 0,
                cur_plan: Vec::new(),
                batch_err: None,
            }),
            cv: Condvar::new(),
            done_cv: Condvar::new(),
            next_idx: AtomicUsize::new(0),
            batch_failed: AtomicBool::new(false),
            read_bytes: AtomicU64::new(0),
            verified_blobs: AtomicU64::new(0),
            read_ns: AtomicU64::new(0),
        });
        let mut workers = Vec::with_capacity(n);
        for tid in 0..n {
            let shared = Arc::clone(&inner);
            let handle = thread::Builder::new()
                .name(format!("sm75-v5-rd-{tid}"))
                .spawn(move || stream_worker_loop(shared))
                .expect("failed to spawn V5 stream reader thread");
            workers.push(handle);
        }
        Self { inner, workers }
    }

    fn stop(&mut self) {
        if self.workers.is_empty() {
            return;
        }
        {
            let mut st = self.inner.sync.lock();
            st.stopping = true;
            self.inner.cv.notify_all();
        }
        for w in self.workers.drain(..) {
            let _ = w.join();
        }
    }
}

impl Drop for StreamPool {
    fn drop(&mut self) {
        self.stop();
    }
}

fn stream_worker_loop(shared: Arc<StreamPoolInner>) {
    let mut scratch: Option<AlignedBuf> = None;
    let mut seen_gen = 0u64;
    loop {
        let (plan_len, req_ptr, req_len) = {
            let mut st = shared.sync.lock();
            while !st.stopping && st.batch_gen == seen_gen {
                shared.cv.wait(&mut st);
            }
            if st.stopping {
                break;
            }
            seen_gen = st.batch_gen;
            (st.cur_plan.len(), st.cur_reqs.0, st.cur_reqs_len)
        };

        while !shared.batch_failed.load(Ordering::Acquire) {
            let pos = shared.next_idx.fetch_add(1, Ordering::Relaxed);
            if pos >= plan_len {
                break;
            }
            let (req_idx, entry) = {
                let st = shared.sync.lock();
                st.cur_plan[pos]
            };
            if req_idx >= req_len || req_ptr.is_null() {
                set_stream_error(&shared, "cache_invalid_req_index");
                break;
            }
            // SAFETY: caller blocks until all workers finish this batch; `req_idx < req_len`.
            let req = unsafe { &*req_ptr.add(req_idx) };
            let file = &shared.fds[entry.file_idx];
            let is_direct = shared.fd_direct[entry.file_idx];
            let bytes = entry.bytes as usize;
            let aligned_len = match round_up_4k_usize(bytes) {
                Ok(v) => v,
                Err(e) => {
                    set_stream_error(&shared, &e.to_string());
                    break;
                }
            };
            let zero_copy_direct = is_direct
                && entry.offset % K_BLOCK == 0
                && (req.dst as usize) % (K_BLOCK as usize) == 0
                && req.dst_capacity >= aligned_len
                && !req.dst.is_null();

            let io_ok = if bytes == 0 {
                Ok(())
            } else if zero_copy_direct {
                // SAFETY: caller owns `req.dst` with capacity >= `aligned_len` (4 KiB-aligned).
                let dst_full = unsafe { std::slice::from_raw_parts_mut(req.dst, aligned_len) };
                pread_at_least(file, dst_full, bytes, entry.offset).map(|_| ())
            } else if is_direct {
                let aligned_off = entry.offset & !(K_BLOCK - 1);
                let head_pad = (entry.offset - aligned_off) as usize;
                let need = match head_pad.checked_add(bytes).ok_or_else(|| {
                    Sm75Error::InvalidConfig(format!("4 KiB alignment overflow for {bytes}"))
                }).and_then(round_up_4k_usize) {
                    Ok(v) => v,
                    Err(e) => {
                        set_stream_error(&shared, &e.to_string());
                        break;
                    }
                };
                let buf = match scratch.as_mut() {
                    Some(b) => match b.ensure(need) {
                        Ok(()) => b,
                        Err(e) => {
                            set_stream_error(&shared, &e.to_string());
                            break;
                        }
                    },
                    None => match AlignedBuf::new(need) {
                        Ok(b) => scratch.insert(b),
                        Err(e) => {
                            set_stream_error(&shared, &e.to_string());
                            break;
                        }
                    },
                };
                match pread_at_least(
                    file,
                    &mut buf.as_full_mut_slice()[..need],
                    head_pad + bytes,
                    aligned_off,
                ) {
                    Ok(_) => {
                        // SAFETY: caller guarantees `req.dst` holds at least `bytes` valid bytes.
                        let dst = unsafe { std::slice::from_raw_parts_mut(req.dst, bytes) };
                        dst.copy_from_slice(&buf.as_full_mut_slice()[head_pad..head_pad + bytes]);
                        Ok(())
                    }
                    Err(e) => Err(e),
                }
            } else {
                // SAFETY: caller guarantees `req.dst` holds at least `bytes` valid bytes.
                let dst = unsafe { std::slice::from_raw_parts_mut(req.dst, bytes) };
                pread_exact(file, dst, entry.offset)
            };

            if io_ok.is_err() {
                set_stream_error(&shared, "cache_short_read");
                break;
            }
            if bytes > 0 {
                // SAFETY: `bytes` bytes were just populated cleanly into `req.dst`.
                let slice = unsafe { std::slice::from_raw_parts(req.dst, bytes) };
                if crc32c_hw(0, slice) != entry.crc {
                    set_stream_error(&shared, "cache_object_checksum");
                    break;
                }
            }
            shared.read_bytes.fetch_add(entry.bytes, Ordering::Relaxed);
            shared.verified_blobs.fetch_add(1, Ordering::Relaxed);
        }

        let mut st = shared.sync.lock();
        st.workers_done += 1;
        if st.workers_done >= shared.worker_count {
            shared.done_cv.notify_one();
        }
    }
}

fn set_stream_error(shared: &StreamPoolInner, msg: &str) {
    let mut st = shared.sync.lock();
    if st.batch_err.is_none() {
        st.batch_err = Some(msg.to_string());
    }
    shared.batch_failed.store(true, Ordering::Release);
}

/// Persistent 8-thread LBA-sorted `O_DIRECT` streaming reader session.
///
/// Field declaration order guarantees `pool` joins all worker threads BEFORE `_pin` releases.
pub struct V5StreamSession {
    store_state: Arc<Mutex<StoreState>>,
    total_bytes: u64,
    direct_io_files: usize,
    read_threads: usize,
    batch_mu: Mutex<()>,
    pool: StreamPool,
    finished: bool,
    _pin: V5Pin,
}

impl V5StreamSession {
    pub fn total_bytes(&self) -> u64 {
        self.total_bytes
    }

    pub fn read_bytes(&self) -> u64 {
        self.pool.inner.read_bytes.load(Ordering::Relaxed)
    }

    pub fn direct_io_files(&self) -> usize {
        self.direct_io_files
    }

    pub fn read_threads(&self) -> usize {
        self.read_threads
    }

    /// Sort requested blobs by `(file_idx, offset)`, read directly into caller-owned
    /// 4 KiB-aligned buffers across the persistent worker pool, verify SSE4.2 CRC32C per blob,
    /// and return exact throughput telemetry.
    ///
    /// # Safety
    /// Every `BlobReadRequest` in `reqs` must provide a valid, writable, non-overlapping buffer
    /// `dst` of at least `dst_capacity >= expected_bytes` bytes (or `round_up_4k(expected_bytes)`
    /// for zero-copy `O_DIRECT`) that remains valid for the duration of this call.
    pub unsafe fn read_batch_into_aligned(
        &self,
        reqs: &[BlobReadRequest],
    ) -> Result<StreamBatchTelemetry> {
        let _batch_guard = self.batch_mu.lock();
        if self.finished {
            return Err(Sm75Error::Internal("v5_stream_finished".to_string()));
        }
        if reqs.is_empty() {
            return Ok(StreamBatchTelemetry {
                direct_io_files: self.direct_io_files,
                ..Default::default()
            });
        }
        let mut plan = Vec::with_capacity(reqs.len());
        let mut batch_bytes = 0u64;
        for (i, req) in reqs.iter().enumerate() {
            let entry = self
                .pool
                .inner
                .blobs
                .get(&req.digest)
                .copied()
                .ok_or_else(|| {
                    Sm75Error::Internal(format!("invalid_chunk_reference: {}", req.digest))
                })?;
            if entry.bytes != req.expected_bytes {
                return Err(Sm75Error::Internal(format!(
                    "cache_object_checksum: size mismatch for {}",
                    req.digest
                )));
            }
            if req.expected_bytes > 0 && (req.dst.is_null() || req.dst_capacity < req.expected_bytes as usize) {
                return Err(Sm75Error::InvalidConfig(format!(
                    "destination buffer invalid/too small for blob {} ({} bytes)",
                    req.digest, req.expected_bytes
                )));
            }
            batch_bytes = batch_bytes.saturating_add(entry.bytes);
            plan.push((i, entry));
        }
        // Sort by (file_idx, offset) so NVMe sees sequential LBA order.
        plan.sort_by_key(|(_, e)| (e.file_idx, e.offset));

        let worker_count = self.pool.workers.len();
        let t0 = Instant::now();
        {
            let mut st = self.pool.inner.sync.lock();
            st.cur_reqs = ReqPtr(reqs.as_ptr());
            st.cur_reqs_len = reqs.len();
            st.cur_plan = plan;
            st.batch_err = None;
            st.workers_done = 0;
            self.pool.inner.next_idx.store(0, Ordering::Relaxed);
            self.pool.inner.batch_failed.store(false, Ordering::Release);
            st.batch_gen = st.batch_gen.wrapping_add(1);
            self.pool.inner.cv.notify_all();
        }
        {
            let mut st = self.pool.inner.sync.lock();
            while st.workers_done < worker_count {
                self.pool.inner.done_cv.wait(&mut st);
            }
            st.cur_reqs = ReqPtr(std::ptr::null());
            st.cur_reqs_len = 0;
            st.cur_plan.clear();
        }
        let elapsed = t0.elapsed();
        let elapsed_ns = elapsed.as_nanos() as u64;
        self.pool
            .inner
            .read_ns
            .fetch_add(elapsed_ns, Ordering::Relaxed);

        if self.pool.inner.batch_failed.load(Ordering::Acquire) {
            let err_msg = self
                .pool
                .inner
                .sync
                .lock()
                .batch_err
                .clone()
                .unwrap_or_else(|| "cache_short_read".to_string());
            return Err(Sm75Error::Internal(err_msg));
        }

        let elapsed_ms = elapsed.as_secs_f64() * 1000.0;
        let secs = elapsed.as_secs_f64();
        let mib_per_s = if secs > 0.0 {
            (batch_bytes as f64) / (1024.0 * 1024.0) / secs
        } else {
            0.0
        };
        Ok(StreamBatchTelemetry {
            bytes_read: batch_bytes,
            elapsed_ms,
            mib_per_s,
            direct_io_files: self.direct_io_files,
            verified_blobs: reqs.len(),
        })
    }

    /// Safe wrapper reading directly into caller-owned `AlignedBuf` instances (zero `unsafe`).
    pub fn read_batch_into_aligned_bufs(
        &self,
        reqs: &mut [OwnedBlobRead],
    ) -> Result<StreamBatchTelemetry> {
        let mut raw_reqs = Vec::with_capacity(reqs.len());
        for r in reqs.iter_mut() {
            r.buf.ensure(r.expected_bytes as usize)?;
            r.buf.set_len(r.expected_bytes as usize)?;
            raw_reqs.push(BlobReadRequest {
                digest: r.digest.clone(),
                expected_bytes: r.expected_bytes,
                dst: r.buf.as_mut_ptr(),
                dst_capacity: r.buf.capacity(),
            });
        }
        // SAFETY: `raw_reqs` points into distinct, uniquely borrowed `AlignedBuf` allocations
        // whose capacities are rounded up to 4 KiB and remain pinned for the call duration.
        unsafe { self.read_batch_into_aligned(&raw_reqs) }
    }

    /// Close worker threads and record session load totals in store profile.
    pub fn finish(&mut self) {
        if self.finished {
            return;
        }
        self.finished = true;
        self.pool.stop();
        let bytes = self.pool.inner.read_bytes.load(Ordering::Relaxed);
        if bytes > 0 {
            let mut st = self.store_state.lock();
            st.counters.loads += 1;
            st.counters.load_bytes = st.counters.load_bytes.saturating_add(bytes);
        }
    }
}

impl Drop for V5StreamSession {
    fn drop(&mut self) {
        self.finish();
    }
}

/* ========================================================================= */
/* V5DiskPrefixStore                                                         */
/* ========================================================================= */

struct IndexSnapshot {
    snapshot_gen: u64,
    rows: Arc<Vec<V5CheckpointRow>>,
}

fn ckpt_rec_to_row(c: &CkptRec) -> V5CheckpointRow {
    V5CheckpointRow {
        key: c.key.clone(),
        identity: c.identity.clone(),
        family_identity: c.family.clone(),
        kind: c.kind.clone(),
        kv_dtype: c.kv_dtype.clone(),
        provenance: c.provenance.clone(),
        state_digest: c.state_digest.clone(),
        length: c.length,
        created_ns: c.created_ns,
        file_inc: c.file_inc,
        slot: c.slot,
    }
}

fn build_index_rows(ckpts: Vec<Arc<CkptRec>>) -> Arc<Vec<V5CheckpointRow>> {
    let mut rows: Vec<V5CheckpointRow> = ckpts
        .iter()
        .filter(|c| !c.retired)
        .map(|c| ckpt_rec_to_row(c))
        .collect();
    rows.sort_by(|a, b| {
        b.length
            .cmp(&a.length)
            .then_with(|| a.created_ns.cmp(&b.created_ns))
    });
    Arc::new(rows)
}

/// Crash-safe pure-Rust V5 `O_DIRECT` SSD prefix store.
pub struct V5DiskPrefixStore {
    root: PathBuf,
    quota_bytes: u64,
    read_threads: usize,
    interval_tokens: u32,
    direct_io: bool,
    trim_enabled: bool,
    _lock_file: File,
    state: Arc<Mutex<StoreState>>,
    /// Disjoint read-mostly snapshot of live checkpoints for lock-free `list_checkpoints()` /
    /// `has_checkpoint()`. NEVER hold `state` and `index_snapshot` simultaneously, and NEVER
    /// hold `index_snapshot` across disk I/O.
    index_snapshot: RwLock<IndexSnapshot>,
}

impl std::fmt::Debug for V5DiskPrefixStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("V5DiskPrefixStore")
            .field("root", &self.root)
            .field("quota_bytes", &self.quota_bytes)
            .field("read_threads", &self.read_threads)
            .field("direct_io", &self.direct_io)
            .finish()
    }
}

fn shared_store_registry() -> &'static Mutex<AHashMap<PathBuf, Weak<V5DiskPrefixStore>>> {
    static REGISTRY: OnceLock<Mutex<AHashMap<PathBuf, Weak<V5DiskPrefixStore>>>> = OnceLock::new();
    REGISTRY.get_or_init(|| Mutex::new(AHashMap::new()))
}

impl V5DiskPrefixStore {
    /// Open or reuse the process-wide shared V5 store for canonical `<dir>/v5`.
    pub fn open_shared(dir: impl AsRef<Path>, config: &SsdPrefixCacheConfig) -> Result<Arc<Self>> {
        fs::create_dir_all(dir.as_ref())?;
        let canonical = fs::canonicalize(dir.as_ref())?;
        let v5_root = canonical.join("v5");
        let reg = shared_store_registry();
        let mut guard = reg.lock();
        if let Some(weak) = guard.get(&v5_root) {
            if let Some(live) = weak.upgrade() {
                return Ok(live);
            }
        }
        let store = Arc::new(Self::open(dir.as_ref(), config)?);
        guard.insert(v5_root, Arc::downgrade(&store));
        Ok(store)
    }

    /// Open a standalone V5 store under `<dir>/v5`, acquiring exclusive `flock` and
    /// running startup recovery + `mtime` LRU seeding.
    pub fn open(dir: impl AsRef<Path>, config: &SsdPrefixCacheConfig) -> Result<Self> {
        let quota_bytes = config.quota_bytes();
        if quota_bytes == 0 {
            return Err(Sm75Error::InvalidConfig(
                "v5_invalid_quota: ssd_cache_max_gb must be > 0".to_string(),
            ));
        }
        Self::open_with_quota_bytes(
            dir,
            quota_bytes,
            config.ssd_cache_read_threads,
            config.ssd_cache_interval_tokens,
            config.ssd_cache_direct_io,
        )
    }

    /// Open a standalone V5 store with an explicit byte quota (ideal for deterministic tests).
    pub fn open_with_quota_bytes(
        dir: impl AsRef<Path>,
        quota_bytes: u64,
        read_threads: usize,
        interval_tokens: u32,
        direct_io: bool,
    ) -> Result<Self> {
        if quota_bytes == 0 {
            return Err(Sm75Error::InvalidConfig(
                "v5_invalid_quota: quota_bytes must be > 0".to_string(),
            ));
        }
        let root = dir.as_ref().join("v5");
        fs::create_dir_all(&root)?;
        let lock_file = open_exclusive_lock(&root.join("LOCK"))?;

        let format_path = root.join("FORMAT");
        if !format_path.exists() {
            let mut opts = OpenOptions::new();
            opts.write(true).create_new(true);
            #[cfg(unix)]
            {
                use std::os::unix::fs::OpenOptionsExt;
                opts.mode(0o600);
            }
            if let Ok(mut f) = opts.open(&format_path) {
                use std::io::Write;
                f.write_all(K_FORMAT_TEXT.as_bytes())?;
                fdatasync_file(&f)?;
                let _ = sync_dir(&root);
            }
        }
        fs::create_dir_all(root.join("meta"))?;
        fs::create_dir_all(root.join("mm"))?;

        let mut counters = StoreCounters::default();
        let mut other_bytes = 0u64;
        let mut candidates = Vec::new();
        collect_v5_candidates(&root, &root, &mut candidates, &mut other_bytes);

        let mut loaded: AHashMap<u64, FileRec> = AHashMap::new();
        for path in candidates {
            match load_v5_file(&path, &mut counters) {
                Ok(file_rec) => {
                    counters.startup_files += 1;
                    loaded.insert(file_rec.inc, file_rec);
                }
                Err("open" | "unknown_version") => {
                    other_bytes = other_bytes.saturating_add(physical_bytes_of_path(&path));
                    tracing::warn!(path = %path.display(), "V5 startup skipping unrecognized file");
                }
                Err(why) => {
                    counters.startup_dropped += 1;
                    tracing::warn!(path = %path.display(), reason = why, "V5 startup dropping corrupt file");
                    remove_file_and_sync(&path);
                }
            }
        }

        // Fixed-point orphan pruning: drop any child whose parent is missing, short, or changed digest.
        let mut changed = true;
        while changed {
            changed = false;
            let incs: Vec<u64> = loaded.keys().copied().collect();
            for inc in incs {
                let Some(f) = loaded.get(&inc) else {
                    continue;
                };
                if f.header.parent_inc == 0 {
                    continue;
                }
                let pinc = f.header.parent_inc;
                let parent_ok = if let Some(p) = loaded.get(&pinc) {
                    p.identity == f.identity
                        && p.kv_len() >= f.header.parent_kv
                        && kv_digest_from_map(&loaded, pinc, f.header.parent_kv)
                            == f.header.parent_kv_digest
                } else {
                    false
                };
                if !parent_ok {
                    if let Some(dropped) = loaded.remove(&inc) {
                        counters.startup_dropped += 1;
                        tracing::warn!(
                            path = %dropped.path.display(),
                            parent_inc = format_args!("{pinc:016x}"),
                            "V5 startup dropping orphan child"
                        );
                        remove_file_and_sync(&dropped.path);
                        changed = true;
                    }
                }
            }
        }

        // Wire parent child counts and tally physical bytes.
        let parent_links: Vec<u64> = loaded
            .values()
            .filter_map(|f| (f.header.parent_inc != 0).then_some(f.header.parent_inc))
            .collect();
        for pinc in parent_links {
            if let Some(p) = loaded.get_mut(&pinc) {
                p.children += 1;
            }
        }
        let mut used_bytes = other_bytes;
        for f in loaded.values() {
            used_bytes = used_bytes.saturating_add(f.physical);
        }

        // Seed LRU order from `mtime` ascending (oldest first) + propagate chain touch to parents.
        let mut order: Vec<(SystemTime, u64)> =
            loaded.values().map(|f| (f.mtime, f.inc)).collect();
        order.sort_by_key(|(m, inc)| (*m, *inc));
        let mut touch_clock = 0u64;
        for (_, inc) in &order {
            touch_clock += 1;
            if let Some(f) = loaded.get_mut(inc) {
                f.own_touch = touch_clock;
                f.last_touch = touch_clock;
            }
        }
        for (_, inc) in &order {
            let child_touch = loaded.get(inc).map_or(0, |f| f.last_touch);
            let mut cur = loaded.get(inc).and_then(|f| f.parent_inc);
            let mut guard = 0usize;
            while let Some(pid) = cur {
                if guard > 4096 {
                    break;
                }
                guard += 1;
                cur = if let Some(p) = loaded.get_mut(&pid) {
                    p.last_touch = p.last_touch.max(child_touch);
                    p.parent_inc
                } else {
                    None
                };
            }
        }

        let mut state = StoreState {
            files: loaded,
            ckpts: AHashMap::new(),
            index_gen: 0,
            page_refs: AHashMap::new(),
            busy: AHashMap::new(),
            writing_files: AHashSet::new(),
            used_bytes,
            other_bytes,
            touch_clock,
            next_writer: 1,
            rng: initial_rng_seed(),
            counters,
            erase_observer: None,
            reclaim_predicate: None,
        };
        let all_ckpts: Vec<Arc<CkptRec>> = state
            .files
            .values()
            .flat_map(|f| f.ckpts.iter().cloned())
            .collect();
        for c in all_ckpts {
            let key = (c.identity.clone(), c.key.clone());
            if !state.ckpts.contains_key(&key) {
                state.update_page_refs(&c, true);
                state.ckpts.insert(key, c);
            }
        }
        let (init_gen, init_ckpts) = state.capture_index_snapshot();
        let init_rows = build_index_rows(init_ckpts);

        tracing::info!(
            root = %root.display(),
            files = state.files.len(),
            checkpoints = state.ckpts.len(),
            used_bytes = state.used_bytes,
            quota_bytes,
            dropped = state.counters.startup_dropped,
            truncated = state.counters.startup_truncated,
            "V5 SSD prefix store opened"
        );

        Ok(Self {
            root,
            quota_bytes,
            read_threads: read_threads.clamp(1, 64),
            interval_tokens: interval_tokens.max(1),
            direct_io,
            trim_enabled: true,
            _lock_file: lock_file,
            state: Arc::new(Mutex::new(state)),
            index_snapshot: RwLock::new(IndexSnapshot {
                snapshot_gen: init_gen,
                rows: init_rows,
            }),
        })
    }

    fn publish_index_snapshot(&self, captured: (u64, Vec<Arc<CkptRec>>)) {
        let (snapshot_gen, ckpts) = captured;
        let rows = build_index_rows(ckpts);
        let mut snap = self.index_snapshot.write();
        if snapshot_gen > snap.snapshot_gen {
            snap.snapshot_gen = snapshot_gen;
            snap.rows = rows;
        }
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    pub fn quota_bytes(&self) -> u64 {
        self.quota_bytes
    }

    pub fn used_bytes(&self) -> u64 {
        self.state.lock().used_bytes
    }

    pub fn live_checkpoints(&self) -> usize {
        self.index_snapshot.read().rows.len()
    }

    /// Lock-free check whether a live checkpoint matching `(key, identity)` exists in the
    /// published `index_snapshot` (never acquires `self.state`).
    pub fn has_checkpoint(&self, key: &str, identity: &str) -> bool {
        let rows = Arc::clone(&self.index_snapshot.read().rows);
        rows.iter().any(|c| c.key == key && c.identity == identity)
    }

    pub fn file_count(&self) -> usize {
        self.state.lock().files.len()
    }

    pub fn profile(&self) -> V5StoreProfile {
        let st = self.state.lock();
        let k = &st.counters;
        V5StoreProfile {
            files: st.files.len(),
            checkpoints: st.ckpts.len(),
            used_bytes: st.used_bytes,
            other_bytes: st.other_bytes,
            quota_bytes: self.quota_bytes,
            commits: k.commits,
            commit_bytes: k.commit_bytes,
            dedup: k.dedup,
            branches: k.branches,
            new_files: k.new_files,
            appends: k.appends,
            slot_writes: k.slot_writes,
            slot_fallbacks: k.slot_fallbacks,
            skipped_quota: k.skipped_quota,
            skipped_too_large: k.skipped_too_large,
            skipped_non_leader: k.skipped_non_leader,
            deletes: k.deletes,
            trims: k.trims,
            trim_bytes: k.trim_bytes,
            trim_failures: k.trim_failures,
            loads: k.loads,
            load_bytes: k.load_bytes,
            startup_files: k.startup_files,
            startup_dropped: k.startup_dropped,
            startup_truncated: k.startup_truncated,
        }
    }

    /// Allocate a monotonically increasing writer lease ID for a request session.
    pub fn begin_writer(&self) -> u64 {
        let mut st = self.state.lock();
        let id = st.next_writer;
        st.next_writer = st.next_writer.saturating_add(1);
        id
    }

    /// Release all file leases held by `writer_id`.
    pub fn release_writer(&self, writer_id: u64) {
        if writer_id == 0 {
            return;
        }
        let mut st = self.state.lock();
        for f in st.files.values_mut() {
            if f.lease == writer_id {
                f.lease = 0;
            }
        }
    }

    pub fn set_erase_observer(&self, observer: EraseObserver) {
        self.state.lock().erase_observer = Some(observer);
    }

    pub fn set_reclaim_predicate(&self, pred: ReclaimPredicate) {
        self.state.lock().reclaim_predicate = Some(pred);
    }

    /// Synchronously commit a checkpoint durably to disk using V5 crash-safe ordering:
    /// data chunk + `fdatasync` -> ping-pong header + `fdatasync` -> parent dir `fsync` (if fresh).
    /// Non-leader replica ranks return `skipped_non_leader = true` without touching SSD.
    pub fn commit_sync(
        &self,
        writer_id: u64,
        manifest: DiskCheckpointManifest,
        staged: &[(String, Vec<u8>)],
    ) -> Result<CommitOutcome> {
        let slices: Vec<(String, &[u8])> = staged
            .iter()
            .map(|(d, b)| (d.clone(), b.as_slice()))
            .collect();
        self.commit_sync_slices(writer_id, manifest, &slices)
    }

    /// Zero-copy slice variant of [`commit_sync`] reading directly from caller-pinned `ClassB`
    /// `L2StagingLease` slices with ZERO `.to_vec()` heap copies while preserving `K_FORMAT_VERSION == 1`.
    pub fn commit_sync_slices(
        &self,
        writer_id: u64,
        manifest: DiskCheckpointManifest,
        staged: &[(String, &[u8])],
    ) -> Result<CommitOutcome> {
        if manifest.should_skip_non_leader() {
            self.state.lock().counters.skipped_non_leader += 1;
            return Ok(CommitOutcome {
                file_inc: 0,
                used_slot: None,
                branched: false,
                dedup_hit: false,
                skipped_non_leader: true,
                bytes_committed: 0,
            });
        }
        if !is_digest(&manifest.key) || !is_digest(&manifest.identity) {
            return Err(Sm75Error::InvalidConfig(
                "invalid_checkpoint_commit: key and identity must be 64-hex sha256".to_string(),
            ));
        }
        {
            let mut st = self.state.lock();
            if let Some(existing) = st.find_ckpt(&manifest.identity, &manifest.key) {
                st.counters.dedup += 1;
                return Ok(CommitOutcome {
                    file_inc: existing.file_inc,
                    used_slot: (existing.slot >= 0).then_some(existing.slot as usize),
                    branched: false,
                    dedup_hit: true,
                    skipped_non_leader: false,
                    bytes_committed: 0,
                });
            }
        }

        let mut staged_map: AHashMap<&str, &[u8]> = AHashMap::with_capacity(staged.len());
        for (digest, bytes) in staged {
            staged_map.insert(digest.as_str(), *bytes);
        }

        // `m` = first KV bundle carrying any staged ref; every bundle in `m..` must be fully staged.
        let kv = &manifest.kv_bundles;
        let mut m = kv.len();
        for (i, bundle) in kv.iter().enumerate() {
            let mut refs = Vec::new();
            collect_refs_from_value(bundle, &mut refs);
            if refs.iter().any(|r| staged_map.contains_key(r.sha256.as_str())) {
                m = i;
                break;
            }
        }
        for bundle in kv.iter().skip(m) {
            let mut refs = Vec::new();
            collect_refs_from_value(bundle, &mut refs);
            for r in refs {
                match staged_map.get(r.sha256.as_str()) {
                    Some(data) if data.len() as u64 == r.bytes => {}
                    _ => {
                        return Err(Sm75Error::InvalidConfig(format!(
                            "v5_tail_not_staged: missing or mismatched blob {}",
                            r.sha256
                        )));
                    }
                }
            }
        }

        let created_ns = if manifest.created_ns == 0 {
            wall_ns()
        } else {
            manifest.created_ns
        };
        let record = manifest.as_record(kv.len() as u64, created_ns);
        let state_refs = record.collect_state_refs();
        let prompt_end = manifest.prompt_end && (manifest.length % self.interval_tokens != 0);

        // Select append target or branch parent under one lock; pin chain in `busy`.
        let (target_inc, parent_inc, busy_incs) = {
            let mut st = self.state.lock();
            let mut target = None;
            let mut parent = None;
            if m > 0 {
                let mut owner = None;
                for f in st.files.values() {
                    if f.identity != manifest.identity
                        || f.kv_len() < m as u64
                        || ((m - 1) as u64) < f.header.parent_kv
                    {
                        continue;
                    }
                    let own_idx = (m - 1) - f.header.parent_kv as usize;
                    if f.own_kv.get(own_idx) != Some(&kv[m - 1]) {
                        continue;
                    }
                    let all_match = (0..m).all(|i| st.kv_at(f.inc, i as u64) == Some(&kv[i]));
                    if all_match {
                        owner = Some(f.inc);
                        break;
                    }
                }
                let Some(owner_inc) = owner else {
                    return Err(Sm75Error::Internal("v5_parent_missing".to_string()));
                };
                let (owner_kv_len, leased_by_other, being_written) = {
                    let f = &st.files[&owner_inc];
                    (
                        f.kv_len(),
                        f.lease != 0 && f.lease != writer_id,
                        st.writing_files.contains(&owner_inc),
                    )
                };
                if owner_kv_len == m as u64 && !leased_by_other && !being_written {
                    target = Some(owner_inc);
                } else {
                    parent = Some(owner_inc);
                }
            }
            let busy_incs = match target.or(parent) {
                Some(inc) => {
                    let chain = st.collect_chain_incs(inc);
                    for id in &chain {
                        *st.busy.entry(*id).or_insert(0) += 1;
                    }
                    chain
                }
                None => Vec::new(),
            };
            if let Some(tinc) = target {
                st.writing_files.insert(tinc);
            }
            (target, parent, busy_incs)
        };
        let _busy_guard = BusyGuard {
            state: Arc::clone(&self.state),
            incs: busy_incs.clone(),
        };
        let mut _writing_guard = WritingFileGuard {
            state: Arc::clone(&self.state),
            target: target_inc,
        };

        let fresh = target_inc.is_none();

        // Gather unique KV blobs and state blobs.
        let mut seen: BTreeSet<String> = BTreeSet::new();
        let mut kv_blobs: Vec<(&str, &[u8])> = Vec::new();
        let tail: &[Value] = &kv[m..];
        for bundle in tail {
            let mut refs = Vec::new();
            collect_refs_from_value(bundle, &mut refs);
            for r in refs {
                if seen.insert(r.sha256.clone()) {
                    if let Some((&k, &data)) = staged_map.get_key_value(r.sha256.as_str()) {
                        kv_blobs.push((k, data));
                    }
                }
            }
        }
        let mut state_blobs: Vec<(&str, &[u8])> = Vec::new();
        for r in &state_refs {
            if let Some((&k, &data)) = staged_map.get_key_value(r.sha256.as_str()) {
                if data.len() as u64 != r.bytes {
                    return Err(Sm75Error::InvalidConfig(format!(
                        "v5_state_size: mismatch for {}",
                        r.sha256
                    )));
                }
                if seen.insert(r.sha256.clone()) {
                    state_blobs.push((k, data));
                }
            }
        }
        let state_bytes: u64 = state_blobs
            .iter()
            .map(|(_, p)| round_up_4k(p.len() as u64))
            .sum();

        let tail_json = serde_json::to_string(tail)?;
        let ckpt_json = serde_json::to_string(&record)?;
        let empty_kv = "[]";

        // Ping-pong slot sizing & selection (with `slot_writing[2]` race guard).
        let slot_cap = if fresh {
            if record.kind == "prefix" && state_bytes > 0 {
                let hdr_est = round_up_4k(
                    (K_CHUNK_FIXED + state_blobs.len() * K_ENTRY_BYTES + ckpt_json.len()) as u64,
                );
                round_up_4k((hdr_est + state_bytes) * 5 / 4 + (64 * 1024))
            } else {
                0
            }
        } else {
            let st = self.state.lock();
            st.files[&target_inc.unwrap()].header.slot_cap
        };
        let slot_need = round_up_4k(
            (K_CHUNK_FIXED
                + state_blobs.len() * K_ENTRY_BYTES
                + empty_kv.len()
                + ckpt_json.len()) as u64,
        )
        .saturating_add(state_bytes);

        let mut use_slot: Option<usize> = None;
        let mut displaced: Option<Arc<CkptRec>> = None;
        let mut slot_writing_guard = SlotWritingGuard {
            state: Arc::clone(&self.state),
            target: None,
        };
        if prompt_end && slot_cap > 0 && slot_need <= slot_cap {
            if fresh {
                use_slot = Some(0);
            } else {
                let tinc = target_inc.unwrap();
                let mut st = self.state.lock();
                let pred = st.reclaim_predicate.clone();
                let f = &st.files[&tinc];
                let inactive = if f.header.slot_gen[0] <= f.header.slot_gen[1] {
                    0
                } else {
                    1
                };
                let cand_disp = f.slot_ckpt[inactive].clone();
                let mut held = f.slot_pins[inactive] > 0 || f.slot_writing[inactive];
                if !held {
                    if let (Some(ref p), Some(ref d)) = (&pred, &cand_disp) {
                        if !p(&d.key, &d.identity) {
                            held = true;
                        }
                    }
                }
                if !held {
                    let f_mut = st.files.get_mut(&tinc).unwrap();
                    f_mut.slot_writing[inactive] = true;
                    slot_writing_guard.target = Some((tinc, inactive));
                    use_slot = Some(inactive);
                    displaced = cand_disp;
                } else {
                    st.counters.slot_fallbacks += 1;
                }
            }
        }

        let data_has_ckpt = use_slot.is_none();
        let need_data = !tail.is_empty() || data_has_ckpt;

        // Quota calculation & LRU eviction before writing bytes.
        let mut needed = if fresh { K_SLOT_BASE } else { K_BLOCK };
        if need_data {
            let n_blobs = kv_blobs.len() + if data_has_ckpt { state_blobs.len() } else { 0 };
            let ckpt_len = if data_has_ckpt { ckpt_json.len() } else { 0 };
            let mut data = round_up_4k(
                (K_CHUNK_FIXED + n_blobs * K_ENTRY_BYTES + tail_json.len() + ckpt_len) as u64,
            );
            for (_, p) in &kv_blobs {
                data = data.saturating_add(round_up_4k(p.len() as u64));
            }
            if data_has_ckpt {
                data = data.saturating_add(state_bytes);
            }
            needed = needed.saturating_add(data);
        }
        if use_slot.is_some() {
            needed = needed.saturating_add(slot_need);
        }
        if needed > self.quota_bytes {
            self.state.lock().counters.skipped_too_large += 1;
            return Err(Sm75Error::CapacityUnavailable(
                "v5_save_larger_than_quota".to_string(),
            ));
        }

        let keep: AHashSet<u64> = busy_incs.iter().copied().collect();
        loop {
            {
                let st = self.state.lock();
                if st.used_bytes.saturating_add(needed) <= self.quota_bytes {
                    break;
                }
            }
            if self.evict_one(&keep, true).is_none() {
                let mut st = self.state.lock();
                st.counters.skipped_quota += 1;
                return Err(Sm75Error::CapacityUnavailable("v5_quota_skip".to_string()));
            }
        }

        // Verify every non-staged state ref resolves in the parent/target chain.
        {
            let st = self.state.lock();
            let chain_inc = target_inc.or(parent_inc);
            for r in &state_refs {
                if !staged_map.contains_key(r.sha256.as_str()) {
                    let exists = chain_inc
                        .and_then(|inc| st.find_blob(inc, &r.sha256))
                        .is_some();
                    if !exists {
                        return Err(Sm75Error::Internal(format!(
                            "v5_state_ref_missing: {}",
                            r.sha256
                        )));
                    }
                }
            }
        }

        // Prepare fresh or existing file metadata.
        let (file_inc, file_path, mut base_header, mut active_header, old_chunk_seq, parent_inc_opt) =
            if fresh {
                let mut st = self.state.lock();
                let inc = st.alloc_inc();
                let mut hdr = V5Header {
                    generation: 0,
                    incarnation: inc,
                    identity: manifest.identity.clone(),
                    parent_inc: parent_inc.unwrap_or(0),
                    parent_kv: if parent_inc.is_some() { m as u64 } else { 0 },
                    parent_kv_digest: if let Some(pinc) = parent_inc {
                        st.kv_digest(pinc, m as u64)
                    } else {
                        String::new()
                    },
                    data_start: K_SLOT_BASE.saturating_add(slot_cap.saturating_mul(2)),
                    committed: K_SLOT_BASE.saturating_add(slot_cap.saturating_mul(2)),
                    slot_cap,
                    slot_gen: [0, 0],
                    slot_bytes: [0, 0],
                    created_ns,
                };
                let dir = self.root.join(&manifest.identity);
                drop(st);
                fs::create_dir_all(&dir)?;
                let path = dir.join(inc_filename(inc));
                hdr.committed = hdr.data_start;
                (inc, path, hdr, 0usize, 0u64, parent_inc)
            } else {
                let tinc = target_inc.unwrap();
                let st = self.state.lock();
                let f = &st.files[&tinc];
                (
                    f.inc,
                    f.path.clone(),
                    f.header.clone(),
                    f.active_header,
                    f.chunk_seq,
                    f.parent_inc,
                )
            };

        let file = open_data_file(&file_path, fresh)?;
        let old_committed = base_header.committed;
        let mut dir_synced = false;
        let mut data_published = false;
        let mut data_blob_entries: Vec<(String, BlobLoc)> = Vec::new();

        let cleanup_on_err = |f: &File, published: bool| {
            if fresh && !published {
                remove_file_and_sync(&file_path);
            } else if !fresh {
                let phys = physical_bytes_of_file(f);
                let mut st = self.state.lock();
                let old_phys = if let Some(rec) = st.files.get_mut(&file_inc) {
                    let prev = rec.physical;
                    rec.physical = phys;
                    Some(prev)
                } else {
                    None
                };
                if let Some(prev) = old_phys {
                    st.used_bytes = st.used_bytes.saturating_sub(prev).saturating_add(phys);
                }
            }
        };

        // Step 1: append data chunk (if needed).
        if need_data {
            let mut data_blobs = kv_blobs;
            if data_has_ckpt {
                data_blobs.extend(state_blobs.iter().copied());
            }
            let image = build_chunk(
                file_inc,
                old_chunk_seq + 1,
                data_blobs,
                &tail_json,
                if data_has_ckpt { &ckpt_json } else { "" },
            )?;
            let data_total = image.total;
            for (i, (digest, payload, crc)) in image.blobs.iter().enumerate() {
                data_blob_entries.push((
                    (*digest).to_string(),
                    BlobLoc {
                        offset: old_committed.saturating_add(image.rel[i]),
                        bytes: payload.len() as u64,
                        crc: *crc,
                        slot: -1,
                    },
                ));
            }
            if let Err(e) = write_chunk_at(&file, &image, old_committed)
                .and_then(|()| fdatasync_file(&file))
            {
                if fresh {
                    drop(file);
                    remove_file_and_sync(&file_path);
                } else {
                    let _ = file.set_len(old_committed);
                    let _ = fdatasync_file(&file);
                    cleanup_on_err(&file, data_published);
                }
                return Err(e.into());
            }

            let mut next_hdr = base_header.clone();
            next_hdr.committed = old_committed.saturating_add(data_total);
            match write_ping_pong_header(&file, &mut next_hdr, base_header.generation, active_header)
            {
                Ok(slot_idx) => {
                    base_header = next_hdr;
                    active_header = slot_idx;
                }
                Err(e) => {
                    cleanup_on_err(&file, data_published);
                    return Err(e.into());
                }
            }
            if fresh {
                if let Some(parent_dir) = file_path.parent() {
                    if let Err(e) = sync_dir(parent_dir) {
                        cleanup_on_err(&file, data_published);
                        return Err(e.into());
                    }
                    dir_synced = true;
                }
            }

            let phys = physical_bytes_of_file(&file);
            let mut st = self.state.lock();
            if fresh {
                if let Some(pinc) = parent_inc_opt {
                    if let Some(p) = st.files.get_mut(&pinc) {
                        p.children += 1;
                    }
                    st.counters.branches += 1;
                }
                st.counters.new_files += 1;
                st.writing_files.insert(file_inc);
                _writing_guard.target = Some(file_inc);
                st.files.insert(
                    file_inc,
                    FileRec {
                        inc: file_inc,
                        identity: manifest.identity.clone(),
                        path: file_path.clone(),
                        header: base_header.clone(),
                        active_header,
                        parent_inc: parent_inc_opt,
                        own_kv: Vec::new(),
                        blobs: AHashMap::new(),
                        slot_digests: [Vec::new(), Vec::new()],
                        slot_ckpt: [None, None],
                        chunk_seq: 0,
                        physical: 0,
                        last_touch: 0,
                        own_touch: 0,
                        mtime: SystemTime::now(),
                        chunks: Vec::new(),
                        pin_extents: BTreeMap::new(),
                        pins: 0,
                        slot_pins: [0, 0],
                        children: 0,
                        slot_writing: [false, false],
                        lease: 0,
                        ckpts: Vec::new(),
                    },
                );
            } else {
                st.counters.appends += 1;
            }
            let old_phys = {
                let f = st.files.get_mut(&file_inc).unwrap();
                f.header = base_header.clone();
                f.active_header = active_header;
                f.chunk_seq += 1;
                f.own_kv.extend(tail.iter().cloned());
                f.chunks.push(ChunkRec {
                    offset: old_committed,
                    total: data_total,
                    kv_end: f.own_kv.len(),
                });
                for (digest, loc) in data_blob_entries {
                    f.blobs.entry(digest).or_default().push(loc);
                }
                f.lease = writer_id;
                f.mtime = SystemTime::now();
                let prev = f.physical;
                f.physical = phys;
                prev
            };
            st.used_bytes = st.used_bytes.saturating_sub(old_phys).saturating_add(phys);
            let mut data_snap = None;
            if data_has_ckpt {
                if let Some(mut ckpt_arc) = parse_ckpt_record(&ckpt_json, file_inc, -1) {
                    if let Some(c) = Arc::get_mut(&mut ckpt_arc) {
                        c.chunk_offset = old_committed;
                    }
                    st.index_ckpt(ckpt_arc);
                    data_snap = Some(st.capture_index_snapshot());
                }
            }
            st.touch_chain(file_inc);
            drop(st);
            if let Some(snap) = data_snap {
                self.publish_index_snapshot(snap);
            }
            data_published = true;
        }

        // Step 2: write off-grid prompt-end ping-pong slot (payload FIRST, slot header LAST).
        if let Some(s) = use_slot {
            let (erase_obs, disp_snap) = if let Some(ref disp) = displaced {
                let mut st = self.state.lock();
                st.unindex_ckpt(disp);
                if let Some(f) = st.files.get_mut(&file_inc) {
                    f.slot_ckpt[s] = None;
                    let old_digests = std::mem::take(&mut f.slot_digests[s]);
                    for d in old_digests {
                        f.drop_slot_locs(&d, s as i32);
                    }
                }
                let obs = if !disp.retired {
                    st.erase_observer.clone()
                } else {
                    None
                };
                let snap = st.capture_index_snapshot();
                (obs, Some(snap))
            } else {
                (None, None)
            };
            if let Some(snap) = disp_snap {
                self.publish_index_snapshot(snap);
            }
            if let (Some(obs), Some(disp)) = (erase_obs, displaced.as_ref()) {
                obs(&disp.key, &disp.identity);
            }

            let slot_gen = base_header.slot_gen[0].max(base_header.slot_gen[1]) + 1;
            let slot_image = build_chunk(file_inc, slot_gen, state_blobs, empty_kv, &ckpt_json)?;
            let slot_offset = K_SLOT_BASE.saturating_add((s as u64).saturating_mul(base_header.slot_cap));

            // Write payloads before slot header block so a torn slot never advertises a new gen.
            static ZEROS: [u8; K_BLOCK as usize] = [0u8; K_BLOCK as usize];
            let mut cur = slot_offset.saturating_add(slot_image.header.len() as u64);
            let mut slot_write_res: io::Result<()> = Ok(());
            for (_, payload, _) in &slot_image.blobs {
                slot_write_res = slot_write_res.and_then(|()| pwrite_all(&file, payload, cur));
                let padded = round_up_4k(payload.len() as u64);
                let pad = (padded - payload.len() as u64) as usize;
                if pad > 0 {
                    slot_write_res = slot_write_res.and_then(|()| {
                        pwrite_all(&file, &ZEROS[..pad], cur.saturating_add(payload.len() as u64))
                    });
                }
                cur = cur.saturating_add(padded);
            }
            slot_write_res = slot_write_res
                .and_then(|()| pwrite_all(&file, &slot_image.header, slot_offset))
                .and_then(|()| fdatasync_file(&file));

            if let Err(e) = slot_write_res {
                cleanup_on_err(&file, data_published);
                return Err(e.into());
            }

            let mut slot_hdr = base_header.clone();
            slot_hdr.slot_gen[s] = slot_gen;
            slot_hdr.slot_bytes[s] = slot_image.total;
            match write_ping_pong_header(&file, &mut slot_hdr, base_header.generation, active_header)
            {
                Ok(slot_idx) => {
                    base_header = slot_hdr;
                    active_header = slot_idx;
                }
                Err(e) => {
                    cleanup_on_err(&file, data_published);
                    return Err(e.into());
                }
            }
            if fresh && !dir_synced {
                if let Some(parent_dir) = file_path.parent() {
                    if let Err(e) = sync_dir(parent_dir) {
                        cleanup_on_err(&file, data_published);
                        return Err(e.into());
                    }
                }
            }

            let phys = physical_bytes_of_file(&file);
            let mut st = self.state.lock();
            if fresh && !data_published {
                if let Some(pinc) = parent_inc_opt {
                    if let Some(p) = st.files.get_mut(&pinc) {
                        p.children += 1;
                    }
                    st.counters.branches += 1;
                }
                st.counters.new_files += 1;
                st.files.insert(
                    file_inc,
                    FileRec {
                        inc: file_inc,
                        identity: manifest.identity.clone(),
                        path: file_path.clone(),
                        header: base_header.clone(),
                        active_header,
                        parent_inc: parent_inc_opt,
                        own_kv: Vec::new(),
                        blobs: AHashMap::new(),
                        slot_digests: [Vec::new(), Vec::new()],
                        slot_ckpt: [None, None],
                        chunk_seq: 0,
                        physical: 0,
                        last_touch: 0,
                        own_touch: 0,
                        mtime: SystemTime::now(),
                        chunks: Vec::new(),
                        pin_extents: BTreeMap::new(),
                        pins: 0,
                        slot_pins: [0, 0],
                        children: 0,
                        slot_writing: [false, false],
                        lease: 0,
                        ckpts: Vec::new(),
                    },
                );
            }
            let slot_entries: Vec<(String, BlobLoc)> = slot_image
                .blobs
                .iter()
                .enumerate()
                .map(|(i, (digest, payload, crc))| {
                    (
                        (*digest).to_string(),
                        BlobLoc {
                            offset: slot_offset.saturating_add(slot_image.rel[i]),
                            bytes: payload.len() as u64,
                            crc: *crc,
                            slot: s as i32,
                        },
                    )
                })
                .collect();
            let ckpt_arc = parse_ckpt_record(&ckpt_json, file_inc, s as i32);
            let old_phys = {
                let f = st.files.get_mut(&file_inc).unwrap();
                f.header = base_header.clone();
                f.active_header = active_header;
                for (digest, loc) in slot_entries {
                    f.slot_digests[s].push(digest.clone());
                    f.blobs.entry(digest).or_default().push(loc);
                }
                f.slot_ckpt[s] = ckpt_arc.clone();
                f.lease = writer_id;
                f.mtime = SystemTime::now();
                let prev = f.physical;
                f.physical = phys;
                prev
            };
            st.used_bytes = st.used_bytes.saturating_sub(old_phys).saturating_add(phys);
            let slot_snap = if let Some(c) = ckpt_arc {
                st.index_ckpt(c);
                Some(st.capture_index_snapshot())
            } else {
                None
            };
            st.counters.slot_writes += 1;
            st.touch_chain(file_inc);
            drop(st);
            if let Some(snap) = slot_snap {
                self.publish_index_snapshot(snap);
            }
        }

        // Recheck measured filesystem bytes against quota and trim LRU tails if needed.
        // Always protect the newly committed `file_inc` even when `writer_id == 0`.
        let mut post_keep = keep;
        post_keep.insert(file_inc);
        loop {
            {
                let st = self.state.lock();
                if st.used_bytes <= self.quota_bytes {
                    break;
                }
            }
            if self.evict_one(&post_keep, true).is_none() {
                break;
            }
        }

        let mut st = self.state.lock();
        st.counters.commits += 1;
        st.counters.commit_bytes = st.counters.commit_bytes.saturating_add(needed);

        Ok(CommitOutcome {
            file_inc,
            used_slot: use_slot,
            branched: fresh && parent_inc_opt.is_some(),
            dedup_hit: false,
            skipped_non_leader: false,
            bytes_committed: needed,
        })
    }

    /// Open a streaming 8-thread LBA-sorted `O_DIRECT` restore session pinned to the checkpoint chain.
    pub fn open_stream(
        &self,
        key: &str,
        identity: &str,
    ) -> Result<(DiskCheckpointManifest, V5StreamSession)> {
        let (manifest, paths, blobs, total_bytes, pin) = {
            let mut st = self.state.lock();
            let c = st
                .find_ckpt(identity, key)
                .ok_or_else(|| Sm75Error::Internal(format!("v5_root_missing: {key}")))?;
            if c.slot >= 0 {
                let s = c.slot as usize;
                if st.files[&c.file_inc].slot_writing[s] {
                    return Err(Sm75Error::CapacityUnavailable(
                        "v5_slot_being_overwritten".to_string(),
                    ));
                }
            }
            let kv_bundles = st.assemble_kv(c.file_inc, c.kv_count);
            let manifest = c.record.to_manifest(kv_bundles.clone());
            let mut refs = manifest.collect_refs();
            // Deduplicate refs preserving first occurrence.
            let mut seen = AHashSet::new();
            refs.retain(|r| seen.insert(r.sha256.clone()));

            let mut file_index: AHashMap<u64, usize> = AHashMap::new();
            let mut paths = Vec::new();
            let mut blob_map: AHashMap<String, StreamBlobEntry> = AHashMap::new();
            let mut total_bytes = 0u64;
            for r in refs {
                let Some((owner_inc, loc)) =
                    st.find_blob_for(c.file_inc, c.slot, &r.sha256, r.bytes)
                else {
                    return Err(Sm75Error::Internal(format!(
                        "missing_cache_record: {}",
                        r.sha256
                    )));
                };
                let fidx = if let Some(&idx) = file_index.get(&owner_inc) {
                    idx
                } else {
                    let idx = paths.len();
                    file_index.insert(owner_inc, idx);
                    paths.push(st.files[&owner_inc].path.clone());
                    idx
                };
                blob_map.insert(
                    r.sha256,
                    StreamBlobEntry {
                        file_idx: fidx,
                        offset: loc.offset,
                        bytes: loc.bytes,
                        crc: loc.crc,
                    },
                );
                total_bytes = total_bytes.saturating_add(loc.bytes);
            }

            // Pin chain and byte extents (D8 safe!).
            let chain = st.collect_chain_incs(c.file_inc);
            if chain.iter().any(|inc| {
                st.files
                    .get(inc)
                    .is_some_and(|f| f.lease == K_TRIM_LEASE)
            }) {
                return Err(Sm75Error::CapacityUnavailable(
                    "v5_file_trimming".to_string(),
                ));
            }
            let extents = st.pin_extents_for(&c, &kv_bundles);
            for inc in &chain {
                if let Some(f) = st.files.get_mut(inc) {
                    f.pins += 1;
                }
            }
            for (inc, end) in &extents {
                if let Some(f) = st.files.get_mut(inc) {
                    f.add_pin_extent(*end);
                }
            }
            let slot_pin = if c.slot >= 0 {
                let s = c.slot as usize;
                if let Some(f) = st.files.get_mut(&c.file_inc) {
                    f.slot_pins[s] += 1;
                }
                Some((c.file_inc, s))
            } else {
                None
            };
            st.touch_chain(c.file_inc);
            let pin = V5Pin {
                state: Arc::downgrade(&self.state),
                chain,
                extents,
                slot: slot_pin,
            };
            (manifest, paths, blob_map, total_bytes, pin)
        };

        let mut fds = Vec::with_capacity(paths.len());
        let mut fd_direct = Vec::with_capacity(paths.len());
        let mut direct_io_files = 0usize;
        for p in &paths {
            let (file, is_direct) = open_read_file_direct(p, self.direct_io)?;
            if is_direct {
                direct_io_files += 1;
            }
            fds.push(Arc::new(file));
            fd_direct.push(is_direct);
        }
        let pool = StreamPool::start(self.read_threads, fds, fd_direct, blobs);
        Ok((
            manifest,
            V5StreamSession {
                store_state: Arc::clone(&self.state),
                total_bytes,
                direct_io_files,
                read_threads: self.read_threads,
                batch_mu: Mutex::new(()),
                pool,
                finished: false,
                _pin: pin,
            },
        ))
    }

    /// Return the number of leading page chain hashes in `pages` already indexed for `identity`.
    pub fn junction_pages(&self, identity: &str, pages: &[String]) -> usize {
        let st = self.state.lock();
        let Some(refs) = st.page_refs.get(identity) else {
            return 0;
        };
        let mut lo = 0usize;
        let mut hi = pages.len();
        while lo < hi {
            let mid = (lo + hi + 1) / 2;
            if refs.contains_key(&pages[mid - 1]) {
                lo = mid;
            } else {
                hi = mid - 1;
            }
        }
        lo
    }

    /// List live checkpoints matching optional filters (`exact_identity`, `family`, `kind`, `max_length`).
    /// Reads ONLY `index_snapshot` so active `commit_sync()` / `evict_one()` disk I/O never stalls TTFT.
    pub fn list_checkpoints(
        &self,
        exact_identity: Option<&str>,
        family: Option<&str>,
        max_length: u32,
        kind: &str,
    ) -> Vec<V5CheckpointRow> {
        let rows = Arc::clone(&self.index_snapshot.read().rows);
        rows.iter()
            .filter(|c| {
                c.kind == kind
                    && c.length <= max_length
                    && exact_identity.map_or(true, |id| c.identity == id)
                    && family.map_or(true, |fam| c.family_identity == fam)
            })
            .cloned()
            .collect()
    }

    /// D8 tail truncation loop: repeatedly trims the LRU tail chunk (or unlinks whole 1-chunk
    /// unpinned leaf files when `allow_whole_delete` is `true`) until `bytes_to_free` are freed
    /// or no evictable region remains above `trim_floor` and `pin_extents`.
    pub fn trim_lru_tail(&self, bytes_to_free: u64, allow_whole_delete: bool) -> u64 {
        let mut total_freed = 0u64;
        let keep = AHashSet::new();
        while total_freed < bytes_to_free {
            match self.evict_one(&keep, allow_whole_delete) {
                Some(freed) => total_freed = total_freed.saturating_add(freed.max(1)),
                None => break,
            }
        }
        total_freed
    }

    fn evict_one(&self, keep: &AHashSet<u64>, allow_whole_delete: bool) -> Option<u64> {
        enum Action {
            Trim {
                inc: u64,
                path: PathBuf,
                cut: u64,
                header_snapshot: V5Header,
                active_header: usize,
                erase_obs: Option<EraseObserver>,
            },
            Delete {
                path: PathBuf,
                physical: u64,
                dropped: Vec<Arc<CkptRec>>,
                erase_obs: Option<EraseObserver>,
                snap: Option<(u64, Vec<Arc<CkptRec>>)>,
            },
        }

        let action = {
            let mut st = self.state.lock();
            let pred = st.reclaim_predicate.clone();
            let mut victim: Option<(u64, u64, bool, u64)> = None; // (inc, pri, trim, cut)
            for f in st.files.values() {
                if keep.contains(&f.inc)
                    || st.busy.contains_key(&f.inc)
                    || st.writing_files.contains(&f.inc)
                    || f.slot_pins[0] > 0
                    || f.slot_pins[1] > 0
                    || f.lease != 0
                {
                    continue;
                }
                if f.pins > 0 && !self.trim_enabled {
                    continue;
                }
                let whole = allow_whole_delete
                    && f.children == 0
                    && f.pins == 0
                    && (!self.trim_enabled || f.chunks.len() <= 1);
                if !whole && (!self.trim_enabled || f.chunks.is_empty()) {
                    continue;
                }
                if !whole && f.chunks.len() <= 1 && !allow_whole_delete {
                    continue;
                }
                let pri = if f.children > 0 {
                    f.own_touch
                } else {
                    f.last_touch
                };
                if victim.is_some_and(|(_, best_pri, _, _)| pri >= best_pri) {
                    continue;
                }
                let from = if whole { 0 } else { f.chunks.last().unwrap().offset };
                if !whole {
                    if from < st.trim_floor(f.inc) {
                        continue;
                    }
                    if let Some(pin_end) = f.max_pin_extent() {
                        if from < pin_end {
                            continue;
                        }
                    }
                }
                if let Some(ref p) = pred {
                    let allowed = f.ckpts.iter().all(|c| {
                        let affected = whole || c.slot >= 0 || c.chunk_offset >= from;
                        !affected || p(&c.key, &c.identity)
                    });
                    if !allowed {
                        continue;
                    }
                }
                victim = Some((f.inc, pri, !whole, from));
            }
            let (vinc, _, trim, cut) = victim?;
            let erase_obs = st.erase_observer.clone();
            if trim {
                // Hold only the trim lease while performing disk I/O; mutate in-memory metadata
                // solely after the durable shrunk header flip succeeds.
                let f = st.files.get_mut(&vinc).unwrap();
                f.lease = K_TRIM_LEASE;
                Action::Trim {
                    inc: vinc,
                    path: f.path.clone(),
                    cut,
                    header_snapshot: f.header.clone(),
                    active_header: f.active_header,
                    erase_obs,
                }
            } else {
                let owned = st.files.remove(&vinc).unwrap();
                let mut removed_any = false;
                for c in &owned.ckpts {
                    let map_key = (c.identity.clone(), c.key.clone());
                    if st
                        .ckpts
                        .get(&map_key)
                        .is_some_and(|cur| Arc::ptr_eq(cur, c))
                    {
                        st.ckpts.remove(&map_key);
                        st.update_page_refs(c, false);
                        removed_any = true;
                    }
                }
                let snap = removed_any.then(|| st.capture_index_snapshot());
                if let Some(pinc) = owned.parent_inc {
                    if let Some(p) = st.files.get_mut(&pinc) {
                        p.children = p.children.saturating_sub(1);
                    }
                }
                Action::Delete {
                    path: owned.path,
                    physical: owned.physical,
                    dropped: owned.ckpts,
                    erase_obs,
                    snap,
                }
            }
        };

        match action {
            Action::Trim {
                inc,
                path,
                cut,
                mut header_snapshot,
                active_header,
                erase_obs,
            } => {
                // RAII guard guarantees `K_TRIM_LEASE` is never leaked on error or panic.
                let mut trim_guard = TrimLeaseGuard {
                    state: Arc::clone(&self.state),
                    inc,
                    active: true,
                };
                // Crash-safe order: durable shrunk header FIRST, then `ftruncate` + `fdatasync`,
                // preserving `mtime` via `futimens`. In-memory metadata changes ONLY after the
                // durable header flip succeeds.
                let mut new_slot_opt = None;
                let mut truncate_ok = false;
                let mut new_phys = None;
                match open_data_file(&path, false) {
                    Ok(file) => {
                        let saved_mtime = capture_mtime(&file);
                        let prev_gen = header_snapshot.generation;
                        header_snapshot.committed = cut;
                        header_snapshot.slot_gen = [0, 0];
                        header_snapshot.slot_bytes = [0, 0];
                        match write_ping_pong_header(
                            &file,
                            &mut header_snapshot,
                            prev_gen,
                            active_header,
                        ) {
                            Ok(new_slot) => {
                                new_slot_opt = Some(new_slot);
                                match file.set_len(cut) {
                                    Ok(()) => {
                                        if let Err(e) = fdatasync_file(&file) {
                                            tracing::warn!(
                                                path = %path.display(),
                                                cut,
                                                error = %e,
                                                "V5 trim fdatasync after set_len failed"
                                            );
                                        } else {
                                            truncate_ok = true;
                                        }
                                    }
                                    Err(e) => {
                                        tracing::warn!(
                                            path = %path.display(),
                                            cut,
                                            error = %e,
                                            "V5 trim set_len failed after durable header flip"
                                        );
                                    }
                                }
                                restore_mtime(&file, saved_mtime);
                                new_phys = Some(physical_bytes_of_file(&file));
                            }
                            Err(e) => {
                                tracing::warn!(
                                    path = %path.display(),
                                    cut,
                                    error = %e,
                                    "V5 trim header write failed; preserving in-memory metadata"
                                );
                            }
                        }
                    }
                    Err(e) => {
                        tracing::warn!(
                            path = %path.display(),
                            error = %e,
                            "V5 trim open failed; preserving in-memory metadata"
                        );
                    }
                }

                let Some(new_slot) = new_slot_opt else {
                    self.state.lock().counters.trim_failures += 1;
                    // `trim_guard` clears `f.lease = 0` cleanly on drop.
                    return None;
                };

                let (freed, dropped, trim_snap) = {
                    let mut st = self.state.lock();
                    let dropped: Vec<Arc<CkptRec>> = st
                        .files
                        .get(&inc)
                        .map(|f| {
                            f.ckpts
                                .iter()
                                .filter(|c| c.slot >= 0 || c.chunk_offset >= cut)
                                .cloned()
                                .collect()
                        })
                        .unwrap_or_default();
                    for c in &dropped {
                        st.unindex_ckpt(c);
                    }
                    let trim_update = if let Some(f) = st.files.get_mut(&inc) {
                        f.header = header_snapshot;
                        f.active_header = new_slot;
                        for s in 0..2 {
                            let ds = std::mem::take(&mut f.slot_digests[s]);
                            for d in ds {
                                f.drop_slot_locs(&d, s as i32);
                            }
                            f.slot_ckpt[s] = None;
                        }
                        let mut empty_digests = Vec::new();
                        for (digest, locs) in &mut f.blobs {
                            locs.retain(|l| !(l.slot < 0 && l.offset >= cut));
                            if locs.is_empty() {
                                empty_digests.push(digest.clone());
                            }
                        }
                        for d in empty_digests {
                            f.blobs.remove(&d);
                        }
                        if f.chunks.last().is_some_and(|r| r.offset == cut) {
                            f.chunks.pop();
                        }
                        let cut_kv = f.chunks.last().map_or(0, |r| r.kv_end);
                        f.own_kv.truncate(cut_kv);
                        f.chunk_seq = f.chunk_seq.saturating_sub(1);
                        let old_phys = f.physical;
                        let phys = new_phys.unwrap_or(old_phys);
                        let delta = old_phys.saturating_sub(phys);
                        f.physical = phys;
                        f.lease = 0;
                        Some((old_phys, phys, delta))
                    } else {
                        None
                    };
                    let freed = if let Some((old_phys, phys, delta)) = trim_update {
                        st.used_bytes = st.used_bytes.saturating_sub(old_phys).saturating_add(phys);
                        delta
                    } else {
                        0
                    };
                    trim_guard.active = false;
                    if !truncate_ok {
                        st.counters.trim_failures += 1;
                    }
                    st.counters.trims += 1;
                    st.counters.trim_bytes = st.counters.trim_bytes.saturating_add(freed);
                    let trim_snap = (!dropped.is_empty()).then(|| st.capture_index_snapshot());
                    (freed, dropped, trim_snap)
                };
                if let Some(snap) = trim_snap {
                    self.publish_index_snapshot(snap);
                }
                if let Some(obs) = erase_obs {
                    for c in &dropped {
                        obs(&c.key, &c.identity);
                    }
                }
                if truncate_ok || freed > 0 {
                    Some(freed)
                } else {
                    None
                }
            }
            Action::Delete {
                path,
                physical,
                dropped,
                erase_obs,
                snap,
            } => {
                if let Some(snap) = snap {
                    self.publish_index_snapshot(snap);
                }
                remove_file_and_sync(&path);
                {
                    let mut st = self.state.lock();
                    st.used_bytes = st.used_bytes.saturating_sub(physical);
                    st.counters.deletes += 1;
                }
                if let Some(obs) = erase_obs {
                    for c in &dropped {
                        obs(&c.key, &c.identity);
                    }
                }
                Some(physical)
            }
        }
    }

    /* ---- Atomic metadata (`<root>/v5/meta/<sha256>.m`) & MM blobs (`<root>/v5/mm/`) ---- */

    pub fn put_metadata(&self, key: &str, value: &str) -> Result<()> {
        let dir = self.root.join("meta");
        let digest = sha256_hex(key.as_bytes());
        let path = dir.join(format!("{digest}.m"));
        let temp = dir.join(format!("{digest}.tmp"));
        let text = format!("{key}\n{value}");
        self.write_atomic_under_quota(&dir, &path, &temp, text.as_bytes())
    }

    pub fn get_metadata(&self, key: &str) -> Result<String> {
        let path = self
            .root
            .join("meta")
            .join(format!("{}.m", sha256_hex(key.as_bytes())));
        let text = fs::read_to_string(&path)?;
        let Some((hdr, body)) = text.split_once('\n') else {
            return Err(Sm75Error::Internal("cache_metadata_descriptor".to_string()));
        };
        if hdr != key {
            return Err(Sm75Error::Internal("cache_metadata_descriptor".to_string()));
        }
        Ok(body.to_string())
    }

    /// Store optional multimodal feature blob under `<root>/v5/mm/<sha256>.mm` atomically.
    pub fn put_mm_blob(&self, key: &str, payload: &[u8]) -> Result<String> {
        let dir = self.root.join("mm");
        let digest = sha256_hex(key.as_bytes());
        let path = dir.join(format!("{digest}.mm"));
        let temp = dir.join(format!("{digest}.tmp"));
        self.write_atomic_under_quota(&dir, &path, &temp, payload)?;
        Ok(digest)
    }

    pub fn get_mm_blob(&self, key: &str) -> Result<Vec<u8>> {
        let path = self
            .root
            .join("mm")
            .join(format!("{}.mm", sha256_hex(key.as_bytes())));
        Ok(fs::read(path)?)
    }

    fn write_atomic_under_quota(
        &self,
        dir: &Path,
        path: &Path,
        temp: &Path,
        bytes: &[u8],
    ) -> Result<()> {
        let replaced = physical_bytes_of_path(path);
        let need = round_up_4k(bytes.len() as u64).saturating_mul(2);
        let keep = AHashSet::new();
        loop {
            {
                let mut st = self.state.lock();
                if st.used_bytes.saturating_add(need) <= self.quota_bytes {
                    st.used_bytes = st.used_bytes.saturating_add(need);
                    break;
                }
            }
            if self.evict_one(&keep, true).is_none() {
                return Err(Sm75Error::CapacityUnavailable(
                    "v5_metadata_quota".to_string(),
                ));
            }
        }
        let res = (|| -> io::Result<()> {
            let mut opts = OpenOptions::new();
            opts.write(true).create(true).truncate(true);
            #[cfg(unix)]
            {
                use std::os::unix::fs::OpenOptionsExt;
                opts.mode(0o600);
            }
            use std::io::Write;
            let mut f = opts.open(temp)?;
            f.write_all(bytes)?;
            fdatasync_file(&f)?;
            drop(f);
            fs::rename(temp, path)?;
            sync_dir(dir)?;
            Ok(())
        })();
        if let Err(e) = res {
            let _ = fs::remove_file(temp);
            let mut st = self.state.lock();
            st.used_bytes = st.used_bytes.saturating_sub(need);
            return Err(e.into());
        }
        let after = physical_bytes_of_path(path);
        let mut st = self.state.lock();
        st.used_bytes = st
            .used_bytes
            .saturating_sub(need.saturating_add(replaced))
            .saturating_add(after);
        st.other_bytes = st
            .other_bytes
            .saturating_sub(replaced)
            .saturating_add(after);
        Ok(())
    }
}

fn write_ping_pong_header(
    file: &File,
    next: &mut V5Header,
    prev_gen: u64,
    active_header: usize,
) -> io::Result<usize> {
    next.generation = prev_gen.saturating_add(1);
    let encoded = encode_header(next);
    let target = if prev_gen == 0 { 0 } else { 1 - active_header };
    pwrite_all(file, &encoded, (target as u64).saturating_mul(K_HEADER_BYTES))?;
    fdatasync_file(file)?;
    Ok(target)
}

fn collect_v5_candidates(
    v5_root: &Path,
    dir: &Path,
    candidates: &mut Vec<PathBuf>,
    other_bytes: &mut u64,
) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        let Ok(ft) = entry.file_type() else {
            continue;
        };
        if ft.is_dir() {
            collect_v5_candidates(v5_root, &path, candidates, other_bytes);
        } else if ft.is_file() {
            let is_v5f = path.extension().and_then(|s| s.to_str()) == Some("v5f")
                && path
                    .parent()
                    .and_then(|p| p.parent())
                    .is_some_and(|pp| pp == v5_root);
            if is_v5f {
                candidates.push(path);
            } else {
                *other_bytes = other_bytes.saturating_add(physical_bytes_of_path(&path));
            }
        }
    }
}

fn load_v5_file(path: &Path, counters: &mut StoreCounters) -> std::result::Result<FileRec, &'static str> {
    let file = open_data_file(path, false).map_err(|_| "open")?;
    let mut headers: [Option<V5Header>; 2] = [None, None];
    let mut other_version = false;
    let mut buf = vec![0u8; K_HEADER_BYTES as usize];
    for (i, slot) in headers.iter_mut().enumerate() {
        if pread_exact(&file, &mut buf, (i as u64) * K_HEADER_BYTES).is_ok() {
            match decode_header(&buf) {
                HeaderDecode::Valid(h) => *slot = Some(h),
                HeaderDecode::UnknownVersion => other_version = true,
                HeaderDecode::Invalid => {}
            }
        }
    }
    let pick = match (&headers[0], &headers[1]) {
        (Some(h0), Some(h1)) => if h0.generation >= h1.generation { 0 } else { 1 },
        (Some(_), None) => 0,
        (None, Some(_)) => 1,
        (None, None) => {
            return Err(if other_version {
                "unknown_version"
            } else {
                "no_valid_header"
            });
        }
    };
    let mut header = headers[pick].take().unwrap();
    let inc = header.incarnation;
    let identity = header.identity.clone();
    let file_name_ok = path.file_name().and_then(|s| s.to_str()) == Some(inc_filename(inc).as_str());
    let dir_name_ok = path
        .parent()
        .and_then(|p| p.file_name())
        .and_then(|s| s.to_str())
        == Some(identity.as_str());
    if !file_name_ok || !dir_name_ok {
        return Err("name_mismatch");
    }

    let meta = file.metadata().map_err(|_| "open")?;
    let mtime = meta.modified().unwrap_or(UNIX_EPOCH);
    if meta.len() > header.committed {
        // Crash recovery: truncate uncommitted tail bytes past `committed`.
        file.set_len(header.committed).map_err(|_| "truncate")?;
        fdatasync_file(&file).map_err(|_| "truncate")?;
        counters.startup_truncated += 1;
    }

    let mut own_kv = Vec::new();
    let mut blobs: AHashMap<String, Vec<BlobLoc>> = AHashMap::new();
    let mut chunk_seq = 0u64;
    let mut chunks = Vec::new();
    let mut ckpts = Vec::new();
    let mut offset = header.data_start;
    while offset < header.committed {
        let Ok(chunk) = read_chunk(&file, offset, header.committed) else {
            header.committed = offset;
            break;
        };
        if chunk.incarnation != inc || chunk.sequence != chunk_seq + 1 {
            header.committed = offset;
            break;
        }
        let Ok(kv_arr) = serde_json::from_str::<Vec<Value>>(&chunk.kv_json) else {
            header.committed = offset;
            break;
        };
        let ckpt_opt = if chunk.ckpt_json.is_empty() {
            None
        } else {
            let Some(parsed) = parse_ckpt_record(&chunk.ckpt_json, inc, -1) else {
                header.committed = offset;
                break;
            };
            Some(parsed)
        };
        own_kv.extend(kv_arr);
        for e in chunk.entries {
            blobs.entry(e.digest).or_default().push(BlobLoc {
                offset: offset.saturating_add(e.rel),
                bytes: e.bytes,
                crc: e.crc,
                slot: -1,
            });
        }
        chunk_seq = chunk.sequence;
        chunks.push(ChunkRec {
            offset,
            total: chunk.total,
            kv_end: own_kv.len(),
        });
        if let Some(mut c_arc) = ckpt_opt {
            if let Some(c) = Arc::get_mut(&mut c_arc) {
                c.chunk_offset = offset;
            }
            ckpts.push(c_arc);
        }
        offset = offset.saturating_add(chunk.total);
    }

    let mut slot_digests = [Vec::new(), Vec::new()];
    let mut slot_ckpt: [Option<Arc<CkptRec>>; 2] = [None, None];
    for s in 0..2 {
        if header.slot_gen[s] == 0 {
            continue;
        }
        let slot_offset = K_SLOT_BASE.saturating_add((s as u64).saturating_mul(header.slot_cap));
        let limit = slot_offset.saturating_add(header.slot_cap);
        if let Ok(chunk) = read_chunk(&file, slot_offset, limit) {
            if chunk.incarnation == inc
                && chunk.sequence == header.slot_gen[s]
                && chunk.total == header.slot_bytes[s]
            {
                if let Some(c_arc) = parse_ckpt_record(&chunk.ckpt_json, inc, s as i32) {
                    for e in chunk.entries {
                        slot_digests[s].push(e.digest.clone());
                        blobs.entry(e.digest).or_default().push(BlobLoc {
                            offset: slot_offset.saturating_add(e.rel),
                            bytes: e.bytes,
                            crc: e.crc,
                            slot: s as i32,
                        });
                    }
                    slot_ckpt[s] = Some(Arc::clone(&c_arc));
                    ckpts.push(c_arc);
                }
            }
        }
    }

    let physical = physical_bytes_of_file(&file);
    let parent_inc = (header.parent_inc != 0).then_some(header.parent_inc);
    Ok(FileRec {
        inc,
        identity,
        path: path.to_path_buf(),
        header,
        active_header: pick,
        parent_inc,
        own_kv,
        blobs,
        slot_digests,
        slot_ckpt,
        chunk_seq,
        physical,
        last_touch: 0,
        own_touch: 0,
        mtime,
        chunks,
        pin_extents: BTreeMap::new(),
        pins: 0,
        slot_pins: [0, 0],
        children: 0,
        slot_writing: [false, false],
        lease: 0,
        ckpts,
    })
}

/* ========================================================================= */
/* Pure-CPU unit tests                                                       */
/* ========================================================================= */

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "sm75_v5_{tag}_{}_{}",
            std::process::id(),
            wall_ns()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn pattern_bytes(len: usize, seed: u8) -> Vec<u8> {
        (0..len)
            .map(|i| seed.wrapping_add((i.wrapping_mul(37) ^ (i >> 5)) as u8))
            .collect()
    }

    #[test]
    fn crc32c_hw_matches_soft_and_castagnoli_vector() {
        assert_eq!(crc32c_soft(0, b"123456789"), 0xE306_9283);
        assert_eq!(crc32c_hw(0, b"123456789"), 0xE306_9283);
        assert_eq!(crc32c_hw(0, b""), 0);

        for len in [1, 2, 3, 7, 8, 9, 15, 16, 17, 63, 4096, 12_345] {
            let data = pattern_bytes(len, (len & 0xFF) as u8);
            assert_eq!(crc32c_hw(0, &data), crc32c_soft(0, &data), "len={len}");
            assert_eq!(
                crc32c_hw(0xDEAD_BEEF, &data),
                crc32c_soft(0xDEAD_BEEF, &data),
                "seeded len={len}"
            );
            // Unaligned tail slice.
            if len > 3 {
                assert_eq!(
                    crc32c_hw(0, &data[1..len - 1]),
                    crc32c_soft(0, &data[1..len - 1])
                );
            }
        }
        // Incremental chaining.
        let full = pattern_bytes(1000, 11);
        let c1 = crc32c_hw(0, &full[..333]);
        let c2 = crc32c_hw(c1, &full[333..]);
        assert_eq!(c2, crc32c_hw(0, &full));
    }

    #[test]
    fn write_and_stream_restore_roundtrip_4k_aligned() {
        let dir = temp_dir("roundtrip");
        let store = V5DiskPrefixStore::open_with_quota_bytes(&dir, 64 << 20, 8, 98_304, true).unwrap();
        let writer = store.begin_writer();

        let identity = sha256_hex(b"conv-roundtrip");
        let b0 = pattern_bytes(17, 0x11);
        let b1 = pattern_bytes(4096, 0x22);
        let b2 = pattern_bytes(12_345, 0x33);
        let r0 = BlobRef::from_payload(&b0);
        let r1 = BlobRef::from_payload(&b1);
        let r2 = BlobRef::from_payload(&b2);

        let manifest = DiskCheckpointManifest {
            key: sha256_hex(b"ckpt-0"),
            identity: identity.clone(),
            family: identity.clone(),
            kind: "prefix".to_string(),
            length: 4096,
            prefix: "p0".to_string(),
            provenance: "prov".to_string(),
            kv_dtype: "fp8".to_string(),
            layout: "qwen4".to_string(),
            page_identity: vec![sha256_hex(b"pg0"), sha256_hex(b"pg1")],
            kv_bundles: vec![r0.to_json_value(), r1.to_json_value()],
            prompt_end: false,
            payload: Some(ModelPayloadManifest::Qwen4(Qwen4PayloadManifest {
                pool1_qsa_kv: vec![r0.clone()],
                pool2_indexer_k: vec![r1.clone()],
                pool3_gdn_ssm: vec![r2.clone()],
                pool3_gdn_conv: Vec::new(),
                pool4_ple_conv: Vec::new(),
                ..Default::default()
            })),
            created_ns: 0,
        };
        let staged = vec![
            (r0.sha256.clone(), b0.clone()),
            (r1.sha256.clone(), b1.clone()),
            (r2.sha256.clone(), b2.clone()),
        ];
        let out = store.commit_sync(writer, manifest.clone(), &staged).unwrap();
        assert!(!out.dedup_hit);
        assert!(!out.branched);
        assert_eq!(out.used_slot, None);

        // Open 8-thread LBA-sorted streaming session and read straight into 4 KiB-aligned buffers.
        let (loaded, mut session) = store.open_stream(&manifest.key, &identity).unwrap();
        assert_eq!(loaded.kv_bundles.len(), 2);
        let mut reqs = vec![
            OwnedBlobRead {
                digest: r2.sha256.clone(),
                expected_bytes: r2.bytes,
                buf: AlignedBuf::new(r2.bytes as usize).unwrap(),
            },
            OwnedBlobRead {
                digest: r0.sha256.clone(),
                expected_bytes: r0.bytes,
                buf: AlignedBuf::new(r0.bytes as usize).unwrap(),
            },
            OwnedBlobRead {
                digest: r1.sha256.clone(),
                expected_bytes: r1.bytes,
                buf: AlignedBuf::new(r1.bytes as usize).unwrap(),
            },
        ];
        assert!(reqs.iter().all(|r| r.buf.is_aligned_4k()));
        let tel = session.read_batch_into_aligned_bufs(&mut reqs).unwrap();
        assert_eq!(tel.bytes_read, r0.bytes + r1.bytes + r2.bytes);
        assert_eq!(tel.verified_blobs, 3);
        assert_eq!(reqs[0].buf.as_slice(), b2.as_slice());
        assert_eq!(reqs[1].buf.as_slice(), b0.as_slice());
        assert_eq!(reqs[2].buf.as_slice(), b1.as_slice());
        session.finish();

        // Metadata + MM namespace roundtrip + junction_pages.
        store.put_metadata("cfg_key", "cfg_val").unwrap();
        assert_eq!(store.get_metadata("cfg_key").unwrap(), "cfg_val");
        store.put_mm_blob("img:1", b"embed-bytes").unwrap();
        assert_eq!(store.get_mm_blob("img:1").unwrap(), b"embed-bytes");
        assert_eq!(
            store.junction_pages(&identity, &[sha256_hex(b"pg0"), sha256_hex(b"pg1"), sha256_hex(b"pgX")]),
            2
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn branching_zero_prefix_copy_and_ping_pong_slots() {
        let dir = temp_dir("branch");
        let store = V5DiskPrefixStore::open_with_quota_bytes(&dir, 64 << 20, 4, 98_304, false).unwrap();
        let w1 = store.begin_writer();
        let identity = sha256_hex(b"conv-branch");

        let kv0 = pattern_bytes(4096, 0x01);
        let r_kv0 = BlobRef::from_payload(&kv0);
        let s0 = pattern_bytes(512, 0xA0);
        let r_s0 = BlobRef::from_payload(&s0);

        // Off-grid prompt end writes into ping-pong slot 0.
        let m1 = DiskCheckpointManifest {
            key: sha256_hex(b"m1"),
            identity: identity.clone(),
            family: identity.clone(),
            kind: "prefix".to_string(),
            length: 2048,
            prefix: "p".to_string(),
            provenance: "pv".to_string(),
            kv_dtype: "fp8".to_string(),
            layout: "qwen4".to_string(),
            page_identity: vec![],
            kv_bundles: vec![r_kv0.to_json_value()],
            prompt_end: true,
            payload: Some(ModelPayloadManifest::Qwen4(Qwen4PayloadManifest {
                pool3_gdn_ssm: vec![r_s0.clone()],
                ..Default::default()
            })),
            created_ns: 0,
        };
        let o1 = store
            .commit_sync(w1, m1, &[(r_kv0.sha256.clone(), kv0.clone()), (r_s0.sha256.clone(), s0)])
            .unwrap();
        assert_eq!(o1.used_slot, Some(0));
        assert!(!o1.branched);

        // Second off-grid prompt end flips to ping-pong slot 1.
        let s1 = pattern_bytes(512, 0xB0);
        let r_s1 = BlobRef::from_payload(&s1);
        let m2 = DiskCheckpointManifest {
            key: sha256_hex(b"m2"),
            identity: identity.clone(),
            family: identity.clone(),
            kind: "prefix".to_string(),
            length: 2048,
            prefix: "p".to_string(),
            provenance: "pv".to_string(),
            kv_dtype: "fp8".to_string(),
            layout: "qwen4".to_string(),
            page_identity: vec![],
            kv_bundles: vec![r_kv0.to_json_value()],
            prompt_end: true,
            payload: Some(ModelPayloadManifest::Qwen4(Qwen4PayloadManifest {
                pool3_gdn_ssm: vec![r_s1.clone()],
                ..Default::default()
            })),
            created_ns: 0,
        };
        let o2 = store
            .commit_sync(w1, m2, &[(r_s1.sha256.clone(), s1)])
            .unwrap();
        assert_eq!(o2.file_inc, o1.file_inc);
        assert_eq!(o2.used_slot, Some(1));

        // Branching from another writer sharing kv0 creates a child file with zero prefix copy!
        let w2 = store.begin_writer();
        let kv1_branch = pattern_bytes(4096, 0x55);
        let r_kv1 = BlobRef::from_payload(&kv1_branch);
        let mb = DiskCheckpointManifest {
            key: sha256_hex(b"mb"),
            identity: identity.clone(),
            family: identity.clone(),
            kind: "prefix".to_string(),
            length: 98_304,
            prefix: "pb".to_string(),
            provenance: "pv".to_string(),
            kv_dtype: "fp8".to_string(),
            layout: "qwen4".to_string(),
            page_identity: vec![],
            kv_bundles: vec![r_kv0.to_json_value(), r_kv1.to_json_value()],
            prompt_end: false,
            payload: None,
            created_ns: 0,
        };
        let ob = store
            .commit_sync(w2, mb.clone(), &[(r_kv1.sha256.clone(), kv1_branch.clone())])
            .unwrap();
        assert!(ob.branched);
        assert_ne!(ob.file_inc, o1.file_inc);

        let (loaded, session) = store.open_stream(&mb.key, &identity).unwrap();
        assert_eq!(loaded.kv_bundles.len(), 2);
        let mut reqs = vec![
            OwnedBlobRead {
                digest: r_kv0.sha256.clone(),
                expected_bytes: r_kv0.bytes,
                buf: AlignedBuf::new(r_kv0.bytes as usize).unwrap(),
            },
            OwnedBlobRead {
                digest: r_kv1.sha256.clone(),
                expected_bytes: r_kv1.bytes,
                buf: AlignedBuf::new(r_kv1.bytes as usize).unwrap(),
            },
        ];
        session.read_batch_into_aligned_bufs(&mut reqs).unwrap();
        assert_eq!(reqs[0].buf.as_slice(), kv0.as_slice());
        assert_eq!(reqs[1].buf.as_slice(), kv1_branch.as_slice());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn torn_tail_crash_recovery_and_orphan_drop() {
        let dir = temp_dir("recovery");
        let identity = sha256_hex(b"conv-recover");
        let kv0 = pattern_bytes(4096, 0x10);
        let kv1 = pattern_bytes(4096, 0x20);
        let r0 = BlobRef::from_payload(&kv0);
        let r1 = BlobRef::from_payload(&kv1);
        let parent_key = sha256_hex(b"parent");
        let child_key = sha256_hex(b"child");

        let (parent_inc, child_inc) = {
            let store =
                V5DiskPrefixStore::open_with_quota_bytes(&dir, 64 << 20, 4, 98_304, false).unwrap();
            let w1 = store.begin_writer();
            let w2 = store.begin_writer();
            let mp = DiskCheckpointManifest {
                key: parent_key.clone(),
                identity: identity.clone(),
                family: identity.clone(),
                kind: "prefix".to_string(),
                length: 98_304,
                prefix: "p".to_string(),
                provenance: "pv".to_string(),
                kv_dtype: "fp8".to_string(),
                layout: "qwen4".to_string(),
                page_identity: vec![],
                kv_bundles: vec![r0.to_json_value()],
                prompt_end: false,
                payload: None,
                created_ns: 0,
            };
            let op = store
                .commit_sync(w1, mp, &[(r0.sha256.clone(), kv0.clone())])
                .unwrap();

            let mc = DiskCheckpointManifest {
                key: child_key.clone(),
                identity: identity.clone(),
                family: identity.clone(),
                kind: "prefix".to_string(),
                length: 196_608,
                prefix: "pc".to_string(),
                provenance: "pv".to_string(),
                kv_dtype: "fp8".to_string(),
                layout: "qwen4".to_string(),
                page_identity: vec![],
                kv_bundles: vec![r0.to_json_value(), r1.to_json_value()],
                prompt_end: false,
                payload: None,
                created_ns: 0,
            };
            let oc = store
                .commit_sync(w2, mc, &[(r1.sha256.clone(), kv1.clone())])
                .unwrap();
            assert!(oc.branched);
            (op.file_inc, oc.file_inc)
        };

        // 1. Append uncommitted garbage tail bytes to parent file.
        let p_path = dir.join("v5").join(&identity).join(inc_filename(parent_inc));
        let clean_len = fs::metadata(&p_path).unwrap().len();
        {
            use std::io::Write;
            let mut f = OpenOptions::new().append(true).open(&p_path).unwrap();
            f.write_all(&vec![0xFFu8; 7777]).unwrap();
        }
        // 2. Corrupt child's `parent_kv_digest` (re-CRCing header) so startup must drop it as orphan.
        let c_path = dir.join("v5").join(&identity).join(inc_filename(child_inc));
        {
            let f = open_data_file(&c_path, false).unwrap();
            let mut hdr_buf = vec![0u8; K_HEADER_BYTES as usize];
            pread_exact(&f, &mut hdr_buf, 0).unwrap();
            let mut hdr = match decode_header(&hdr_buf) {
                HeaderDecode::Valid(h) => h,
                _ => panic!("expected valid child header"),
            };
            hdr.parent_kv_digest = sha256_hex(b"corrupted-parent-digest");
            let reencoded = encode_header(&hdr);
            pwrite_all(&f, &reencoded, 0).unwrap();
            // Clear backup header copy if present so corrupted primary wins.
            pwrite_all(&f, &vec![0u8; K_HEADER_BYTES as usize], K_HEADER_BYTES).unwrap();
        }

        // Reopen store and verify recovery!
        let reopened =
            V5DiskPrefixStore::open_with_quota_bytes(&dir, 64 << 20, 4, 98_304, false).unwrap();
        let prof = reopened.profile();
        assert_eq!(prof.startup_truncated, 1);
        assert_eq!(prof.startup_dropped, 1);
        assert_eq!(fs::metadata(&p_path).unwrap().len(), clean_len);
        assert!(reopened.open_stream(&parent_key, &identity).is_ok());
        assert!(reopened.open_stream(&child_key, &identity).is_err());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn d8_trim_floor_and_pin_extents() {
        let dir = temp_dir("trim");
        let store = V5DiskPrefixStore::open_with_quota_bytes(&dir, 64 << 20, 2, 98_304, false).unwrap();
        let w1 = store.begin_writer();
        let identity = sha256_hex(b"conv-trim");

        let b0 = pattern_bytes(8192, 0x01);
        let b1 = pattern_bytes(8192, 0x02);
        let b2 = pattern_bytes(8192, 0x03);
        let r0 = BlobRef::from_payload(&b0);
        let r1 = BlobRef::from_payload(&b1);
        let r2 = BlobRef::from_payload(&b2);

        let mk = |k: &[u8], len: u32, bundles: Vec<Value>| DiskCheckpointManifest {
            key: sha256_hex(k),
            identity: identity.clone(),
            family: identity.clone(),
            kind: "prefix".to_string(),
            length: len,
            prefix: String::new(),
            provenance: "pv".to_string(),
            kv_dtype: "fp8".to_string(),
            layout: "qwen4".to_string(),
            page_identity: vec![],
            kv_bundles: bundles,
            prompt_end: false,
            payload: None,
            created_ns: 0,
        };

        let m0 = mk(b"k0", 98_304, vec![r0.to_json_value()]);
        store
            .commit_sync(w1, m0.clone(), &[(r0.sha256.clone(), b0)])
            .unwrap();
        let m1 = mk(b"k1", 196_608, vec![r0.to_json_value(), r1.to_json_value()]);
        store
            .commit_sync(w1, m1.clone(), &[(r1.sha256.clone(), b1)])
            .unwrap();
        let m2 = mk(
            b"k2",
            294_912,
            vec![r0.to_json_value(), r1.to_json_value(), r2.to_json_value()],
        );
        store
            .commit_sync(w1, m2.clone(), &[(r2.sha256.clone(), b2)])
            .unwrap();
        // Release writer lease so D8 trim is permitted.
        store.release_writer(w1);

        // Pin tail checkpoint m2 -> trim MUST NOT cut any chunk!
        let (_, pin_session) = store.open_stream(&m2.key, &identity).unwrap();
        assert_eq!(store.trim_lru_tail(1 << 20, false), 0);
        drop(pin_session);

        // Branch child at m0 (kv_count == 1), release child writer lease, then pin m0 ->
        // trim can cut m2 and m1 tails, but MUST preserve chunk 0 (trim_floor!).
        let w2 = store.begin_writer();
        let bc = pattern_bytes(8192, 0x09);
        let rc = BlobRef::from_payload(&bc);
        let mb = mk(b"kb", 196_608, vec![r0.to_json_value(), rc.to_json_value()]);
        let ob = store
            .commit_sync(w2, mb, &[(rc.sha256.clone(), bc)])
            .unwrap();
        assert!(ob.branched);
        store.release_writer(w2);

        let freed = store.trim_lru_tail(1 << 20, false);
        assert!(freed > 0);
        // m0 must still be readable (protected by trim_floor from child branch!).
        assert!(store.open_stream(&m0.key, &identity).is_ok());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn muse_leader_only_and_swa_ring_manifest() {
        let dir = temp_dir("muse");
        let store = V5DiskPrefixStore::open_with_quota_bytes(&dir, 64 << 20, 4, 98_304, false).unwrap();
        let writer = store.begin_writer();
        let identity = sha256_hex(b"muse-conv");

        let kv_global = pattern_bytes(4096, 0x71);
        let swa_snap = pattern_bytes(2064, 0x82);
        let r_kv = BlobRef::from_payload(&kv_global);
        let r_swa = BlobRef::from_payload(&swa_snap);

        // Non-leader rank (TP=4, kv_heads=2 -> group 0 has ranks 0 & 1; rank 1 is non-leader).
        let follower = KvReplicaGroup::compute(1, 4, 1, 2);
        assert!(!follower.is_leader);
        let m_follow = DiskCheckpointManifest {
            key: sha256_hex(b"muse-k"),
            identity: identity.clone(),
            family: identity.clone(),
            kind: "prefix".to_string(),
            length: 4096,
            prefix: "mp".to_string(),
            provenance: "pv".to_string(),
            kv_dtype: "fp8".to_string(),
            layout: "muse_glimmer".to_string(),
            page_identity: vec![],
            kv_bundles: vec![r_kv.to_json_value()],
            prompt_end: true,
            payload: Some(ModelPayloadManifest::MuseGlimmer(
                MuseGlimmerPayloadManifest::from_replica_group(
                    follower,
                    vec![r_kv.clone()],
                    Some(r_swa.clone()),
                    4096,
                ),
            )),
            created_ns: 0,
        };
        let skip_out = store
            .commit_sync(
                writer,
                m_follow,
                &[(r_kv.sha256.clone(), kv_global.clone()), (r_swa.sha256.clone(), swa_snap.clone())],
            )
            .unwrap();
        assert!(skip_out.skipped_non_leader);
        assert_eq!(store.live_checkpoints(), 0);

        // Leader rank (rank 0) writes Pool 1B + Pool 1A SwaRing 2064 snapshot into ping-pong slot 0.
        let leader = KvReplicaGroup::compute(0, 4, 1, 2);
        assert!(leader.is_leader);
        let m_lead = DiskCheckpointManifest {
            key: sha256_hex(b"muse-k"),
            identity: identity.clone(),
            family: identity.clone(),
            kind: "prefix".to_string(),
            length: 4096,
            prefix: "mp".to_string(),
            provenance: "pv".to_string(),
            kv_dtype: "fp8".to_string(),
            layout: "muse_glimmer".to_string(),
            page_identity: vec![],
            kv_bundles: vec![r_kv.to_json_value()],
            prompt_end: true,
            payload: Some(ModelPayloadManifest::MuseGlimmer(
                MuseGlimmerPayloadManifest::from_replica_group(
                    leader,
                    vec![r_kv.clone()],
                    Some(r_swa.clone()),
                    4096,
                ),
            )),
            created_ns: 0,
        };
        let lead_out = store
            .commit_sync(
                writer,
                m_lead,
                &[(r_kv.sha256.clone(), kv_global.clone()), (r_swa.sha256.clone(), swa_snap.clone())],
            )
            .unwrap();
        assert!(!lead_out.skipped_non_leader);
        assert_eq!(lead_out.used_slot, Some(0));

        let (loaded, session) = store.open_stream(&sha256_hex(b"muse-k"), &identity).unwrap();
        match loaded.payload.unwrap() {
            ModelPayloadManifest::MuseGlimmer(m) => {
                assert_eq!(m.swa_ring_cap, MUSE_SWA_RING_CAP);
                assert_eq!(m.swa_ring_pos, 4096);
                assert!(m.should_write_to_ssd());
                assert_eq!(m.pool1a_swa_ring_snapshot, Some(r_swa.clone()));
            }
            _ => panic!("expected MuseGlimmer manifest"),
        }
        let mut reqs = vec![OwnedBlobRead {
            digest: r_swa.sha256.clone(),
            expected_bytes: r_swa.bytes,
            buf: AlignedBuf::new(r_swa.bytes as usize).unwrap(),
        }];
        session.read_batch_into_aligned_bufs(&mut reqs).unwrap();
        assert_eq!(reqs[0].buf.as_slice(), swa_snap.as_slice());

        let _ = fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[test]
    fn lock_exclusivity_rejects_second_instance() {
        let dir = temp_dir("flock");
        let s1 = V5DiskPrefixStore::open_with_quota_bytes(&dir, 16 << 20, 2, 98_304, false).unwrap();
        let err = V5DiskPrefixStore::open_with_quota_bytes(&dir, 16 << 20, 2, 98_304, false)
            .expect_err("second exclusive flock must fail");
        assert!(err.to_string().contains("v5_lock_held"));
        drop(s1);
        let _s2 = V5DiskPrefixStore::open_with_quota_bytes(&dir, 16 << 20, 2, 98_304, false).unwrap();
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn concurrent_read_batch_into_aligned_bufs_is_serialized_and_exact() {
        let dir = temp_dir("concurrent_read");
        let store = V5DiskPrefixStore::open_with_quota_bytes(&dir, 64 << 20, 4, 98_304, true).unwrap();
        let w = store.begin_writer();
        let identity = sha256_hex(b"conc-rd");
        let b0 = pattern_bytes(8192, 0x31);
        let b1 = pattern_bytes(4096, 0x42);
        let r0 = BlobRef::from_payload(&b0);
        let r1 = BlobRef::from_payload(&b1);
        let m = DiskCheckpointManifest {
            key: sha256_hex(b"conc-k"),
            identity: identity.clone(),
            family: identity.clone(),
            kind: "prefix".to_string(),
            length: 4096,
            prefix: String::new(),
            provenance: "pv".to_string(),
            kv_dtype: "fp8".to_string(),
            layout: "qwen4".to_string(),
            page_identity: vec![],
            kv_bundles: vec![r0.to_json_value(), r1.to_json_value()],
            prompt_end: false,
            payload: None,
            created_ns: 0,
        };
        store
            .commit_sync(w, m.clone(), &[(r0.sha256.clone(), b0.clone()), (r1.sha256.clone(), b1.clone())])
            .unwrap();
        let (_, session) = store.open_stream(&m.key, &identity).unwrap();
        let session = Arc::new(session);
        let mut handles = Vec::new();
        for _ in 0..4 {
            let s = Arc::clone(&session);
            let r0c = r0.clone();
            let r1c = r1.clone();
            let b0c = b0.clone();
            let b1c = b1.clone();
            handles.push(thread::spawn(move || {
                for _ in 0..3 {
                    let mut reqs = vec![
                        OwnedBlobRead {
                            digest: r0c.sha256.clone(),
                            expected_bytes: r0c.bytes,
                            buf: AlignedBuf::new(r0c.bytes as usize).unwrap(),
                        },
                        OwnedBlobRead {
                            digest: r1c.sha256.clone(),
                            expected_bytes: r1c.bytes,
                            buf: AlignedBuf::new(r1c.bytes as usize).unwrap(),
                        },
                    ];
                    let tel = s.read_batch_into_aligned_bufs(&mut reqs).unwrap();
                    assert_eq!(tel.verified_blobs, 2);
                    assert_eq!(reqs[0].buf.as_slice(), b0c.as_slice());
                    assert_eq!(reqs[1].buf.as_slice(), b1c.as_slice());
                }
            }));
        }
        for h in handles {
            h.join().unwrap();
        }
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn refcounted_busy_and_writer_zero_quota_survival() {
        // 1. Refcounted busy map keeps entry pinned until all overlapping guards drop.
        let dir = temp_dir("busy_quota");
        let store = V5DiskPrefixStore::open_with_quota_bytes(&dir, 64 << 20, 2, 98_304, false).unwrap();
        let identity = sha256_hex(b"busy-id");
        let b0 = pattern_bytes(4096, 0x11);
        let r0 = BlobRef::from_payload(&b0);
        let m0 = DiskCheckpointManifest {
            key: sha256_hex(b"busy-k0"),
            identity: identity.clone(),
            family: identity.clone(),
            kind: "prefix".to_string(),
            length: 98_304,
            prefix: String::new(),
            provenance: "pv".to_string(),
            kv_dtype: "fp8".to_string(),
            layout: "qwen4".to_string(),
            page_identity: vec![],
            kv_bundles: vec![r0.to_json_value()],
            prompt_end: false,
            payload: None,
            created_ns: 0,
        };
        let o0 = store.commit_sync(0, m0.clone(), &[(r0.sha256.clone(), b0.clone())]).unwrap();
        {
            let mut st = store.state.lock();
            *st.busy.entry(o0.file_inc).or_insert(0) += 1;
            *st.busy.entry(o0.file_inc).or_insert(0) += 1;
        }
        let g1 = BusyGuard {
            state: Arc::clone(&store.state),
            incs: vec![o0.file_inc],
        };
        let g2 = BusyGuard {
            state: Arc::clone(&store.state),
            incs: vec![o0.file_inc],
        };
        drop(g1);
        assert_eq!(store.state.lock().busy.get(&o0.file_inc).copied(), Some(1));
        assert_eq!(store.trim_lru_tail(1 << 20, true), 0);
        drop(g2);
        assert!(!store.state.lock().busy.contains_key(&o0.file_inc));
        drop(store);

        // 2. Fresh commit with `writer_id == 0` survives post-commit quota recheck.
        let tiny_dir = temp_dir("writer0_tiny");
        let tiny_store = V5DiskPrefixStore::open_with_quota_bytes(&tiny_dir, 20_480, 2, 98_304, false).unwrap();
        let tiny_m = DiskCheckpointManifest {
            key: sha256_hex(b"w0-survive"),
            identity: identity.clone(),
            family: identity.clone(),
            kind: "prefix".to_string(),
            length: 98_304,
            prefix: String::new(),
            provenance: "pv".to_string(),
            kv_dtype: "fp8".to_string(),
            layout: "qwen4".to_string(),
            page_identity: vec![],
            kv_bundles: vec![r0.to_json_value()],
            prompt_end: false,
            payload: None,
            created_ns: 0,
        };
        let ow = tiny_store
            .commit_sync(0, tiny_m.clone(), &[(r0.sha256.clone(), b0)])
            .unwrap();
        assert_eq!(tiny_store.live_checkpoints(), 1);
        assert!(tiny_store.open_stream(&tiny_m.key, &identity).is_ok());
        assert_eq!(ow.file_inc > 0, true);
        let _ = fs::remove_dir_all(&dir);
        let _ = fs::remove_dir_all(&tiny_dir);
    }

    #[test]
    fn round_up_4k_usize_rejects_overflow() {
        assert_eq!(round_up_4k_usize(0).unwrap(), 0);
        assert_eq!(round_up_4k_usize(1).unwrap(), 4096);
        assert_eq!(round_up_4k_usize(4096).unwrap(), 4096);
        assert!(round_up_4k_usize(usize::MAX).is_err());
        assert!(round_up_4k_usize(usize::MAX - 10).is_err());
    }

    #[test]
    fn list_checkpoints_reads_snapshot_while_state_mutex_held() {
        let dir = temp_dir("snapshot_lockfree");
        let store = Arc::new(
            V5DiskPrefixStore::open_with_quota_bytes(&dir, 64 << 20, 2, 98_304, false).unwrap(),
        );
        let identity = sha256_hex(b"snap-id");
        let b0 = pattern_bytes(4096, 0x31);
        let b1 = pattern_bytes(4096, 0x42);
        let r0 = BlobRef::from_payload(&b0);
        let r1 = BlobRef::from_payload(&b1);
        let m0 = DiskCheckpointManifest {
            key: sha256_hex(b"snap-k0"),
            identity: identity.clone(),
            family: identity.clone(),
            kind: "prefix".to_string(),
            length: 98_304,
            prefix: String::new(),
            provenance: "pv".to_string(),
            kv_dtype: "fp8".to_string(),
            layout: "qwen4".to_string(),
            page_identity: vec![],
            kv_bundles: vec![r0.to_json_value()],
            prompt_end: false,
            payload: None,
            created_ns: 0,
        };
        let m1 = DiskCheckpointManifest {
            key: sha256_hex(b"snap-k1"),
            identity: identity.clone(),
            family: identity.clone(),
            kind: "prefix".to_string(),
            length: 196_608,
            prefix: String::new(),
            provenance: "pv".to_string(),
            kv_dtype: "fp8".to_string(),
            layout: "qwen4".to_string(),
            page_identity: vec![],
            kv_bundles: vec![r0.to_json_value(), r1.to_json_value()],
            prompt_end: false,
            payload: None,
            created_ns: 0,
        };
        store
            .commit_sync(0, m0.clone(), &[(r0.sha256.clone(), b0)])
            .unwrap();
        store
            .commit_sync(0, m1.clone(), &[(r1.sha256.clone(), b1)])
            .unwrap();

        // Hold `store.state` exclusively and prove snapshot queries complete immediately.
        let held = store.state.lock();
        let (tx, rx) = std::sync::mpsc::channel();
        let store_c = Arc::clone(&store);
        let id_c = identity.clone();
        let k0_c = m0.key.clone();
        let k1_c = m1.key.clone();
        let reader = thread::spawn(move || {
            let rows = store_c.list_checkpoints(Some(&id_c), None, 200_000, "prefix");
            let has0 = store_c.has_checkpoint(&k0_c, &id_c);
            let has1 = store_c.has_checkpoint(&k1_c, &id_c);
            let has_missing = store_c.has_checkpoint("missing", &id_c);
            let live = store_c.live_checkpoints();
            tx.send((rows, has0, has1, has_missing, live)).unwrap();
        });
        let (rows, has0, has1, has_missing, live) = rx
            .recv_timeout(std::time::Duration::from_secs(2))
            .expect("list_checkpoints must not block while store.state mutex is held");
        drop(held);
        reader.join().unwrap();

        assert_eq!(live, 2);
        assert!(has0 && has1 && !has_missing);
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0].key, m1.key);
        assert_eq!(rows[1].key, m0.key);

        // Eviction refreshes `index_snapshot` synchronously after dropping `state`.
        assert!(store.trim_lru_tail(1 << 20, true) > 0);
        assert_eq!(store.live_checkpoints(), 0);
        assert!(!store.has_checkpoint(&m0.key, &identity));
        assert!(!store.has_checkpoint(&m1.key, &identity));
        assert!(store
            .list_checkpoints(Some(&identity), None, 200_000, "prefix")
            .is_empty());
        drop(store);
        let _ = fs::remove_dir_all(&dir);
    }
}
