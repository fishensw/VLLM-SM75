//! Global Unified Manager-Owned L2 Host Pinned Slab Pool (`Arc<L2HostSlabPool>`).
//!
//! Replaces 4 fractured host-RAM allocators with ONE lazy `128 MiB`-chunked portable-pinned pool
//! (`0 B` pinned at boot!) governed by ONE atomic [`HostL2Budget`] across 3 allocation classes:
//! - **ClassA**: 1-block KV payload slabs (`(identity_u64, BlockHash)`-keyed, cross-DP shareable,
//!   supporting `L1HotMirrored` 0-D2H eviction & fail-closed `cancel_reserved_slot` per PR #57).
//! - **ClassB**: `4 KiB`-aligned, `round_up_4k(logical_bytes)` O_DIRECT-ready L3 V5 SSD staging
//!   leases ([`L2StagingLease`]) eliminating `.to_vec()` heap copies and per-restore `cudaHostAlloc`
//!   across all 45 non-4K 1-block configs and all 12 non-4K DCP1 INT8-P2 configs (`#103` P0 Catch A).
//! - **ClassC**: L2 recurrent/checkpoint state slabs (`GDN` / `PLE` / `SWA` / `DFlash2` draft ring),
//!   replacing worker-private `host_slab` to eliminate PR #57 split-brain and enable cross-DP
//!   state sharing with RAII [`StateLeaseGuard`] pins.

use crate::admission::{AdmissionPolicy, TinyLfuAdmissionFilter};
use crate::disk_v5::K_BLOCK;
use crate::radix::BlockHash;
use ahash::AHashMap;
use parking_lot::Mutex;
use sm75_core::{Result, Sm75Error};
use sm75_cuda::{CudaBackend, CudaRuntime};
use std::collections::{BTreeSet, VecDeque};
use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;

/// Default lazy pinned chunk size (`128 MiB`, 4 KiB-aligned by construction).
pub const L2_POOL_CHUNK_BYTES: usize = 128 * 1024 * 1024;

/// 4 KiB `O_DIRECT` alignment constant as `usize`.
const K_BLOCK_USIZE: usize = K_BLOCK as usize;

/// Round `bytes` up to a 4 KiB (`K_BLOCK`) boundary for `O_DIRECT` DMA compatibility.
#[inline(always)]
pub const fn round_up_4k(bytes: usize) -> usize {
    if bytes == 0 {
        return K_BLOCK_USIZE;
    }
    let rem = bytes % K_BLOCK_USIZE;
    if rem == 0 {
        bytes
    } else {
        bytes + (K_BLOCK_USIZE - rem)
    }
}

/// Logical allocation class inside [`L2HostSlabPool`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum L2SlabClass {
    /// 1-block KV payload slabs (Pool-1 + optional Pool-2), cross-DP shareable.
    ClassA,
    /// `4 KiB`-aligned, `round_up_4k` O_DIRECT L3 V5 SSD export/restore staging buffers.
    ClassB,
    /// Recurrent/SWA/Draft checkpoint state slabs (GDN SSM+Conv, PLE Conv, Muse SWA, DFlash2 ring).
    ClassC,
}

/// Architecture-agnostic kind tag for `ClassC` state entries.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum L2StateKind {
    GdnPle = 1,
    GdnOnly = 2,
    SwaRing = 3,
    DFlash2Ring = 4,
}

/// Content-addressed cross-DP lookup key for `ClassA` KV blocks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct L2KvBlockKey {
    pub identity_u64: u64,
    pub block_hash: BlockHash,
}

/// Content-addressed cross-DP lookup key for `ClassC` checkpoint states.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct L2StateKey {
    pub identity_u64: u64,
    pub block_hash: BlockHash,
    pub kind: L2StateKind,
    pub token_offset: u32,
}

/// Backing chunk guaranteed `4 KiB`-aligned and multi-GPU / multi-DP portable via
/// `CudaRuntime::alloc_pinned_portable` (`CUDA_HOST_ALLOC_PORTABLE = 0x01` on RealCuda,
/// 4096-byte-aligned tracked allocation on MockCpu).
struct AlignedChunkBacking {
    runtime: Arc<CudaRuntime>,
    ptr: *mut c_void,
    len: usize,
    cuda_pinned: bool,
}

// SAFETY: `AlignedChunkBacking` uniquely owns the portable host allocation freed via `free_pinned_host`.
unsafe impl Send for AlignedChunkBacking {}
unsafe impl Sync for AlignedChunkBacking {}

impl AlignedChunkBacking {
    fn alloc(runtime: &Arc<CudaRuntime>, bytes: usize) -> Result<Self> {
        let aligned_bytes = round_up_4k(bytes);
        let ptr = runtime.alloc_pinned_portable(aligned_bytes)?;
        if ptr.is_null() {
            return Err(Sm75Error::Internal(
                "alloc_pinned_portable returned null for non-zero chunk".to_string(),
            ));
        }
        debug_assert_eq!(
            (ptr as usize) % K_BLOCK_USIZE,
            0,
            "portable pinned chunk must be 4 KiB-aligned for O_DIRECT"
        );
        Ok(Self {
            runtime: Arc::clone(runtime),
            ptr,
            len: aligned_bytes,
            cuda_pinned: runtime.backend() == CudaBackend::RealCuda,
        })
    }

    #[inline]
    fn as_ptr(&self) -> *const u8 {
        self.ptr as *const u8
    }

    #[inline]
    fn as_mut_ptr(&mut self) -> *mut u8 {
        self.ptr as *mut u8
    }

    #[inline]
    fn len(&self) -> usize {
        self.len
    }

    #[inline]
    fn is_cuda_pinned(&self) -> bool {
        self.cuda_pinned
    }
}

impl Drop for AlignedChunkBacking {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            let ptr = std::mem::replace(&mut self.ptr, std::ptr::null_mut());
            let _ = self.runtime.free_pinned_host(ptr);
        }
    }
}

/// Single unified atomic host-RAM budget ledger governing `ClassA + ClassB + ClassC`.
#[derive(Debug)]
pub struct HostL2Budget {
    limit_bytes: AtomicU64,
    allocated_bytes: AtomicU64,
    class_a_bytes: AtomicU64,
    class_b_bytes: AtomicU64,
    class_c_bytes: AtomicU64,
    alloc_failures: AtomicU64,
}

impl HostL2Budget {
    pub fn new(limit_bytes: u64) -> Self {
        Self {
            limit_bytes: AtomicU64::new(limit_bytes),
            allocated_bytes: AtomicU64::new(0),
            class_a_bytes: AtomicU64::new(0),
            class_b_bytes: AtomicU64::new(0),
            class_c_bytes: AtomicU64::new(0),
            alloc_failures: AtomicU64::new(0),
        }
    }

    #[inline]
    pub fn limit_bytes(&self) -> u64 {
        self.limit_bytes.load(Ordering::Relaxed)
    }

    #[inline]
    pub fn allocated_bytes(&self) -> u64 {
        self.allocated_bytes.load(Ordering::Relaxed)
    }

    #[inline]
    pub fn class_bytes(&self, class: L2SlabClass) -> u64 {
        match class {
            L2SlabClass::ClassA => self.class_a_bytes.load(Ordering::Relaxed),
            L2SlabClass::ClassB => self.class_b_bytes.load(Ordering::Relaxed),
            L2SlabClass::ClassC => self.class_c_bytes.load(Ordering::Relaxed),
        }
    }

    #[inline]
    pub fn alloc_failures(&self) -> u64 {
        self.alloc_failures.load(Ordering::Relaxed)
    }

    fn try_reserve(&self, class: L2SlabClass, bytes: u64) -> bool {
        let limit = self.limit_bytes.load(Ordering::Relaxed);
        let mut cur = self.allocated_bytes.load(Ordering::Relaxed);
        loop {
            let next = match cur.checked_add(bytes) {
                Some(n) if n <= limit => n,
                _ => {
                    self.alloc_failures.fetch_add(1, Ordering::Relaxed);
                    return false;
                }
            };
            match self.allocated_bytes.compare_exchange_weak(
                cur,
                next,
                Ordering::AcqRel,
                Ordering::Relaxed,
            ) {
                Ok(_) => {
                    self.add_class_bytes(class, bytes);
                    return true;
                }
                Err(actual) => cur = actual,
            }
        }
    }

    fn release(&self, class: L2SlabClass, bytes: u64) {
        self.allocated_bytes.fetch_sub(bytes, Ordering::AcqRel);
        match class {
            L2SlabClass::ClassA => {
                self.class_a_bytes.fetch_sub(bytes, Ordering::Relaxed);
            }
            L2SlabClass::ClassB => {
                self.class_b_bytes.fetch_sub(bytes, Ordering::Relaxed);
            }
            L2SlabClass::ClassC => {
                self.class_c_bytes.fetch_sub(bytes, Ordering::Relaxed);
            }
        }
    }

    fn add_class_bytes(&self, class: L2SlabClass, bytes: u64) {
        match class {
            L2SlabClass::ClassA => {
                self.class_a_bytes.fetch_add(bytes, Ordering::Relaxed);
            }
            L2SlabClass::ClassB => {
                self.class_b_bytes.fetch_add(bytes, Ordering::Relaxed);
            }
            L2SlabClass::ClassC => {
                self.class_c_bytes.fetch_add(bytes, Ordering::Relaxed);
            }
        }
    }
}

/// Honest live telemetry snapshot exported by [`L2HostSlabPool`].
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct L2PoolStatsSnapshot {
    pub budget_limit_bytes: u64,
    pub allocated_pinned_bytes: u64,
    pub class_a_used_bytes: u64,
    pub class_b_used_bytes: u64,
    pub class_c_used_bytes: u64,
    pub class_a_slots_used: usize,
    pub class_c_slots_used: usize,
    pub class_b_leases_active: usize,
    pub l1_mirrored_blocks: usize,
    pub zero_copy_demotes: u64,
    pub kv_hits: u64,
    pub kv_cross_dp_hits: u64,
    pub kv_misses: u64,
    pub state_hits: u64,
    pub state_cross_dp_hits: u64,
    pub evictions: u64,
    pub cancelled_reservations: u64,
    pub alloc_failures: u64,
    pub load_bytes: u64,
    pub store_bytes: u64,
    pub load_ns: u64,
    pub store_ns: u64,
}

impl L2PoolStatsSnapshot {
    pub fn load_bps(&self) -> f64 {
        if self.load_ns == 0 {
            0.0
        } else {
            (self.load_bytes as f64) / ((self.load_ns as f64) * 1e-9)
        }
    }

    pub fn store_bps(&self) -> f64 {
        if self.store_ns == 0 {
            0.0
        } else {
            (self.store_bytes as f64) / ((self.store_ns as f64) * 1e-9)
        }
    }
}

/* ========================================================================= */
/* Class A: 1-Block KV Payload Slab Arena (Cross-DP Shareable + L1HotMirrored) */
/* ========================================================================= */

#[derive(Debug, Clone, Copy)]
struct ClassAEntry {
    slot_idx: usize,
    payload_len: usize,
    owner_island: usize,
    mirrored_in_l1: bool,
    data_ready: bool,
    pin_count: u32,
    last_tick: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct ClassAEvictKey {
    /// `0` = `mirrored_in_l1` (reclaim first -> 0 loss!), `1` = cold L2-only entry.
    cold_tier: u8,
    last_tick: u64,
    identity_u64: u64,
    block_hash: BlockHash,
}

struct ClassAInner {
    slot_bytes: usize,
    max_slots: usize,
    slots_per_chunk: usize,
    chunks: Vec<AlignedChunkBacking>,
    free_slots: VecDeque<usize>,
    entries: AHashMap<L2KvBlockKey, ClassAEntry>,
    evictable: BTreeSet<ClassAEvictKey>,
    l1_mirrored_count: usize,
    tick: u64,
}

impl ClassAInner {
    fn new(slot_bytes: usize, max_slots: usize, chunk_cap: usize) -> Self {
        let eff_slot = slot_bytes.max(1);
        let eff_chunk = chunk_cap.max(eff_slot);
        let slots_per_chunk = (eff_chunk / eff_slot).max(1).min(max_slots.max(1));
        Self {
            slot_bytes: eff_slot,
            max_slots,
            slots_per_chunk,
            chunks: Vec::new(),
            free_slots: VecDeque::new(),
            entries: AHashMap::new(),
            evictable: BTreeSet::new(),
            l1_mirrored_count: 0,
            tick: 0,
        }
    }

    fn slot_ptr_addr(&self, slot_idx: usize) -> Option<usize> {
        let c_idx = slot_idx / self.slots_per_chunk;
        let local = slot_idx % self.slots_per_chunk;
        let chunk = self.chunks.get(c_idx)?;
        let off = local * self.slot_bytes;
        if off + self.slot_bytes > chunk.len() {
            return None;
        }
        Some((chunk.as_ptr() as usize) + off)
    }

    fn try_grow_chunk(&mut self, runtime: &Arc<CudaRuntime>, budget: &HostL2Budget) -> Result<bool> {
        let allocated_slots = self.chunks.len().saturating_mul(self.slots_per_chunk);
        if allocated_slots >= self.max_slots {
            return Ok(false);
        }
        let rem = self.max_slots - allocated_slots;
        let n_slots = rem.min(self.slots_per_chunk);
        let raw_bytes = n_slots.saturating_mul(self.slot_bytes);
        let chunk_bytes = round_up_4k(raw_bytes);
        if !budget.try_reserve(L2SlabClass::ClassA, chunk_bytes as u64) {
            return Ok(false);
        }
        match AlignedChunkBacking::alloc(runtime, chunk_bytes) {
            Ok(backing) => {
                let start = allocated_slots;
                self.chunks.push(backing);
                for s in start..start + n_slots {
                    self.free_slots.push_back(s);
                }
                Ok(true)
            }
            Err(err) => {
                budget.release(L2SlabClass::ClassA, chunk_bytes as u64);
                Err(err)
            }
        }
    }

    fn evict_key(key: L2KvBlockKey, e: &ClassAEntry) -> ClassAEvictKey {
        ClassAEvictKey {
            cold_tier: u8::from(!e.mirrored_in_l1),
            last_tick: e.last_tick,
            identity_u64: key.identity_u64,
            block_hash: key.block_hash,
        }
    }
}

/// Reservation returned when acquiring a `ClassA` KV write slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ClassAReservation {
    pub key: L2KvBlockKey,
    pub slot_idx: usize,
    pub host_ptr_addr: usize,
    pub byte_len: usize,
    pub evicted_key: Option<L2KvBlockKey>,
}

/// RAII read pin for a `ClassA` KV block in [`L2HostSlabPool`] (blocks eviction until Drop).
pub struct L2KvBlockLease {
    pool: Arc<L2HostSlabPool>,
    pub key: L2KvBlockKey,
    pub slot_idx: usize,
    pub host_ptr_addr: usize,
    pub payload_len: usize,
    pub cross_dp: bool,
}

impl L2KvBlockLease {
    /// Safe read-only view over the committed KV payload bytes.
    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        // SAFETY: `pin_count > 0` guarantees the underlying chunk & slot cannot be evicted or
        // mutated for the lifetime of `L2KvBlockLease`.
        unsafe { std::slice::from_raw_parts(self.host_ptr_addr as *const u8, self.payload_len) }
    }
}

impl Drop for L2KvBlockLease {
    fn drop(&mut self) {
        self.pool.release_class_a_pin(self.key);
    }
}

/* ========================================================================= */
/* Class B: 4 KiB-Aligned `round_up_4k` O_DIRECT L3 Staging Leases           */
/* ========================================================================= */

struct ClassBFreeBuf {
    backing: AlignedChunkBacking,
    cap_bytes: usize,
}

struct ClassBInner {
    /// Reusable pool of `4 KiB`-aligned pinned staging buffers (zero per-restore `cudaHostAlloc`!).
    free_bufs: Vec<ClassBFreeBuf>,
    max_cached_bufs: usize,
    active_leases: usize,
}

/// RAII `4 KiB`-aligned, `round_up_4k(logical_bytes)` pinned staging lease for zero-copy L3 V5 SSD
/// `O_DIRECT` export & restore (`#103` P0 Catch A). Automatically returns buffer to pool on Drop!
pub struct L2StagingLease {
    pool: Arc<L2HostSlabPool>,
    backing: Option<AlignedChunkBacking>,
    logical_len: usize,
    aligned_cap: usize,
}

// SAFETY: `L2StagingLease` uniquely owns its `AlignedChunkBacking` for the duration of the lease.
unsafe impl Send for L2StagingLease {}
unsafe impl Sync for L2StagingLease {}

impl std::fmt::Debug for L2StagingLease {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("L2StagingLease")
            .field("logical_len", &self.logical_len)
            .field("aligned_cap", &self.aligned_cap)
            .field(
                "ptr_4k_aligned",
                &((self.as_ptr() as usize) % K_BLOCK_USIZE == 0),
            )
            .finish()
    }
}

impl L2StagingLease {
    #[inline]
    pub fn logical_len(&self) -> usize {
        self.logical_len
    }

    #[inline]
    pub fn aligned_capacity(&self) -> usize {
        self.aligned_cap
    }

    #[inline]
    pub fn set_logical_len(&mut self, len: usize) -> Result<()> {
        if len > self.aligned_cap {
            return Err(Sm75Error::InvalidConfig(format!(
                "L2StagingLease logical_len {len} > aligned_cap {}",
                self.aligned_cap
            )));
        }
        self.logical_len = len;
        Ok(())
    }

    #[inline]
    pub fn as_ptr(&self) -> *const u8 {
        self.backing
            .as_ref()
            .map_or(std::ptr::null(), AlignedChunkBacking::as_ptr)
    }

    #[inline]
    pub fn as_mut_ptr(&mut self) -> *mut u8 {
        self.backing
            .as_mut()
            .map_or(std::ptr::null_mut(), AlignedChunkBacking::as_mut_ptr)
    }

    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        if self.logical_len == 0 {
            return &[];
        }
        unsafe { std::slice::from_raw_parts(self.as_ptr(), self.logical_len) }
    }

    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        let len = self.logical_len;
        if len == 0 {
            return &mut [];
        }
        unsafe { std::slice::from_raw_parts_mut(self.as_mut_ptr(), len) }
    }

    #[inline]
    pub fn is_cuda_pinned(&self) -> bool {
        self.backing
            .as_ref()
            .is_some_and(AlignedChunkBacking::is_cuda_pinned)
    }
}

impl Drop for L2StagingLease {
    fn drop(&mut self) {
        if let Some(backing) = self.backing.take() {
            self.pool.return_class_b_buf(backing, self.aligned_cap);
        }
    }
}

/* ========================================================================= */
/* Class C: Unified L2 Recurrent / SWA / Draft State Slabs + StateLeaseGuard */
/* ========================================================================= */

#[derive(Debug, Clone, Copy)]
struct ClassCEntry {
    slot_idx: usize,
    payload_len: usize,
    snapshot_gen: u64,
    owner_island: usize,
    mirrored_in_l1: bool,
    data_ready: bool,
    pin_count: u32,
    last_tick: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct ClassCEvictKey {
    cold_tier: u8,
    last_tick: u64,
    identity_u64: u64,
    block_hash: BlockHash,
    kind_u8: u8,
    token_offset: u32,
}

struct ClassCInner {
    slot_bytes: usize,
    max_slots: usize,
    slots_per_chunk: usize,
    chunks: Vec<AlignedChunkBacking>,
    free_slots: VecDeque<usize>,
    entries: AHashMap<L2StateKey, ClassCEntry>,
    evictable: BTreeSet<ClassCEvictKey>,
    next_snapshot_gen: u64,
    tick: u64,
}

impl ClassCInner {
    fn new(slot_bytes: usize, max_slots: usize, chunk_cap: usize) -> Self {
        let eff_slot = round_up_4k(slot_bytes.max(1));
        let eff_chunk = chunk_cap.max(eff_slot);
        let slots_per_chunk = (eff_chunk / eff_slot).max(1).min(max_slots.max(1));
        Self {
            slot_bytes: eff_slot,
            max_slots,
            slots_per_chunk,
            chunks: Vec::new(),
            free_slots: VecDeque::new(),
            entries: AHashMap::new(),
            evictable: BTreeSet::new(),
            next_snapshot_gen: 1,
            tick: 0,
        }
    }

    fn slot_ptr_addr(&self, slot_idx: usize) -> Option<usize> {
        let c_idx = slot_idx / self.slots_per_chunk;
        let local = slot_idx % self.slots_per_chunk;
        let chunk = self.chunks.get(c_idx)?;
        let off = local * self.slot_bytes;
        if off + self.slot_bytes > chunk.len() {
            return None;
        }
        Some((chunk.as_ptr() as usize) + off)
    }

    fn try_grow_chunk(&mut self, runtime: &Arc<CudaRuntime>, budget: &HostL2Budget) -> Result<bool> {
        let allocated_slots = self.chunks.len().saturating_mul(self.slots_per_chunk);
        if allocated_slots >= self.max_slots {
            return Ok(false);
        }
        let rem = self.max_slots - allocated_slots;
        let n_slots = rem.min(self.slots_per_chunk);
        let chunk_bytes = round_up_4k(n_slots.saturating_mul(self.slot_bytes));
        if !budget.try_reserve(L2SlabClass::ClassC, chunk_bytes as u64) {
            return Ok(false);
        }
        match AlignedChunkBacking::alloc(runtime, chunk_bytes) {
            Ok(backing) => {
                let start = allocated_slots;
                self.chunks.push(backing);
                for s in start..start + n_slots {
                    self.free_slots.push_back(s);
                }
                Ok(true)
            }
            Err(err) => {
                budget.release(L2SlabClass::ClassC, chunk_bytes as u64);
                Err(err)
            }
        }
    }

    fn evict_key(key: L2StateKey, e: &ClassCEntry) -> ClassCEvictKey {
        ClassCEvictKey {
            cold_tier: u8::from(!e.mirrored_in_l1),
            last_tick: e.last_tick,
            identity_u64: key.identity_u64,
            block_hash: key.block_hash,
            kind_u8: key.kind as u8,
            token_offset: key.token_offset,
        }
    }
}

/// Write reservation handle for `ClassC` state checkpoints.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StateReservation {
    pub key: L2StateKey,
    pub slot_idx: usize,
    pub host_ptr_addr: usize,
    pub byte_len: usize,
    pub snapshot_gen: u64,
    pub evicted_key: Option<L2StateKey>,
}

/// RAII lease guard pinning a `ClassC` state checkpoint in [`L2HostSlabPool`] so concurrent
/// eviction CANNOT reclaim or overwrite it while H2D restore or Cross-DP/L3 copy is in flight!
pub struct StateLeaseGuard {
    pool: Arc<L2HostSlabPool>,
    pub key: L2StateKey,
    pub slot_idx: usize,
    pub host_ptr_addr: usize,
    pub payload_len: usize,
    pub snapshot_gen: u64,
    pub cross_dp: bool,
}

impl std::fmt::Debug for StateLeaseGuard {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StateLeaseGuard")
            .field("key", &self.key)
            .field("slot_idx", &self.slot_idx)
            .field("payload_len", &self.payload_len)
            .field("snapshot_gen", &self.snapshot_gen)
            .field("cross_dp", &self.cross_dp)
            .finish()
    }
}

impl StateLeaseGuard {
    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        // SAFETY: `pin_count > 0` protects this committed slot until Drop.
        unsafe { std::slice::from_raw_parts(self.host_ptr_addr as *const u8, self.payload_len) }
    }
}

impl Drop for StateLeaseGuard {
    fn drop(&mut self) {
        self.pool.release_class_c_pin(self.key);
    }
}

/* ========================================================================= */
/* Unified Global `L2HostSlabPool`                                           */
/* ========================================================================= */

/// Configuration for constructing a unified [`L2HostSlabPool`].
#[derive(Debug, Clone, Copy)]
pub struct L2HostPoolConfig {
    /// Total unified pinned host RAM budget across `ClassA + ClassB + ClassC`.
    pub total_budget_bytes: u64,
    /// Serialized bytes of one `ClassA` KV block (`total_kv_block_payload_bytes`).
    pub kv_block_bytes: usize,
    /// Maximum `ClassA` KV block slots (`0` disables `ClassA`).
    pub max_kv_slots: usize,
    /// Serialized bytes of one `ClassC` state checkpoint (`GDN+PLE` or `SWA-2048` ring).
    pub state_slot_bytes: usize,
    /// Maximum `ClassC` state slots (`0` disables `ClassC`).
    pub max_state_slots: usize,
    /// Maximum lazy chunk allocation size (`L2_POOL_CHUNK_BYTES` = `128 MiB` default).
    pub chunk_bytes: usize,
    /// Maximum idle `ClassB` buffers retained in the staging reuse list.
    pub max_cached_staging_bufs: usize,
    /// TinyLFU admission policy.
    pub admission: AdmissionPolicy,
}

impl Default for L2HostPoolConfig {
    fn default() -> Self {
        Self {
            total_budget_bytes: 1024 * 1024 * 1024,
            kv_block_bytes: 65_536,
            max_kv_slots: 0,
            state_slot_bytes: 65_536,
            max_state_slots: 0,
            chunk_bytes: L2_POOL_CHUNK_BYTES,
            max_cached_staging_bufs: 8,
            admission: AdmissionPolicy::default(),
        }
    }
}

/// Manager-owned Single-Authority Unified L2 Host Pinned Slab Pool (`Arc<L2HostSlabPool>`).
///
/// Allocates **0 B** at startup; grows lazily in `<= 128 MiB` `4 KiB`-aligned chunks under ONE
/// atomic [`HostL2Budget`] shared cleanly across all DP islands.
pub struct L2HostSlabPool {
    runtime: Arc<CudaRuntime>,
    budget: HostL2Budget,
    admission: TinyLfuAdmissionFilter,
    class_a: Mutex<ClassAInner>,
    class_b: Mutex<ClassBInner>,
    class_c: Mutex<ClassCInner>,
    zero_copy_demotes: AtomicU64,
    kv_hits: AtomicU64,
    kv_cross_dp_hits: AtomicU64,
    kv_misses: AtomicU64,
    state_hits: AtomicU64,
    state_cross_dp_hits: AtomicU64,
    evictions: AtomicU64,
    cancelled_reservations: AtomicU64,
    load_bytes: AtomicU64,
    store_bytes: AtomicU64,
    load_ns: AtomicU64,
    store_ns: AtomicU64,
    active_class_b: AtomicUsize,
}

impl std::fmt::Debug for L2HostSlabPool {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("L2HostSlabPool")
            .field("stats", &self.stats())
            .finish()
    }
}

impl L2HostSlabPool {
    pub fn new(runtime: &Arc<CudaRuntime>, cfg: L2HostPoolConfig) -> Arc<Self> {
        let chunk_bytes = cfg.chunk_bytes.max(K_BLOCK_USIZE);
        Arc::new(Self {
            runtime: Arc::clone(runtime),
            budget: HostL2Budget::new(cfg.total_budget_bytes),
            admission: TinyLfuAdmissionFilter::new(cfg.admission),
            class_a: Mutex::new(ClassAInner::new(
                cfg.kv_block_bytes,
                cfg.max_kv_slots,
                chunk_bytes,
            )),
            class_b: Mutex::new(ClassBInner {
                free_bufs: Vec::new(),
                max_cached_bufs: cfg.max_cached_staging_bufs.clamp(2, 32),
                active_leases: 0,
            }),
            class_c: Mutex::new(ClassCInner::new(
                cfg.state_slot_bytes,
                cfg.max_state_slots,
                chunk_bytes,
            )),
            zero_copy_demotes: AtomicU64::new(0),
            kv_hits: AtomicU64::new(0),
            kv_cross_dp_hits: AtomicU64::new(0),
            kv_misses: AtomicU64::new(0),
            state_hits: AtomicU64::new(0),
            state_cross_dp_hits: AtomicU64::new(0),
            evictions: AtomicU64::new(0),
            cancelled_reservations: AtomicU64::new(0),
            load_bytes: AtomicU64::new(0),
            store_bytes: AtomicU64::new(0),
            load_ns: AtomicU64::new(0),
            store_ns: AtomicU64::new(0),
            active_class_b: AtomicUsize::new(0),
        })
    }

    #[inline]
    pub fn budget(&self) -> &HostL2Budget {
        &self.budget
    }

    #[inline]
    pub fn allocated_pinned_bytes(&self) -> u64 {
        self.budget.allocated_bytes()
    }

    #[inline]
    pub fn admission(&self) -> &TinyLfuAdmissionFilter {
        &self.admission
    }

    /* ---------------- Class A (1-Block KV) ---------------- */

    /// Fast O(1) presence check for a committed `ClassA` KV block (used by DP router & lookup).
    pub fn contains_kv_block(&self, key: L2KvBlockKey) -> bool {
        self.class_a
            .lock()
            .entries
            .get(&key)
            .is_some_and(|e| e.data_ready)
    }

    /// Reserve a pinned `ClassA` KV block slot for D2H write (`data_ready = false` until
    /// [`commit_kv_block`] is called; on any failure call [`cancel_reserved_kv_slot`]!).
    pub fn reserve_kv_block(
        &self,
        key: L2KvBlockKey,
        payload_len: usize,
        owner_island: usize,
        mirrored_in_l1: bool,
    ) -> Result<Option<ClassAReservation>> {
        let mut st_guard = self.class_a.lock();
        let st = &mut *st_guard;
        if st.max_slots == 0 || payload_len == 0 || payload_len > st.slot_bytes {
            return Ok(None);
        }
        st.tick = st.tick.saturating_add(1);
        let now = st.tick;

        if let Some(existing) = st.entries.get_mut(&key) {
            if existing.pin_count > 0 {
                return Ok(None);
            }
            let old_ek = ClassAInner::evict_key(key, existing);
            st.evictable.remove(&old_ek);
            if existing.mirrored_in_l1 != mirrored_in_l1 {
                if mirrored_in_l1 {
                    st.l1_mirrored_count += 1;
                } else {
                    st.l1_mirrored_count = st.l1_mirrored_count.saturating_sub(1);
                }
            }
            existing.payload_len = payload_len;
            existing.owner_island = owner_island;
            existing.mirrored_in_l1 = mirrored_in_l1;
            existing.data_ready = false;
            existing.pin_count = 1; // Pinned while DMA writes into this slot!
            existing.last_tick = now;
            let slot_idx = existing.slot_idx;
            let addr = st.slot_ptr_addr(slot_idx).ok_or_else(|| {
                Sm75Error::Internal("L2HostSlabPool ClassA missing chunk ptr".into())
            })?;
            return Ok(Some(ClassAReservation {
                key,
                slot_idx,
                host_ptr_addr: addr,
                byte_len: payload_len,
                evicted_key: None,
            }));
        }

        if st.free_slots.is_empty() {
            let _ = st.try_grow_chunk(&self.runtime, &self.budget)?;
        }

        let (slot_idx, evicted_key) = if let Some(s) = st.free_slots.pop_front() {
            (s, None)
        } else if let Some(victim_ek) = st.evictable.pop_first() {
            let vkey = L2KvBlockKey {
                identity_u64: victim_ek.identity_u64,
                block_hash: victim_ek.block_hash,
            };
            let removed = st.entries.remove(&vkey).ok_or_else(|| {
                Sm75Error::Internal("L2HostSlabPool ClassA evict index desync".into())
            })?;
            if removed.mirrored_in_l1 {
                st.l1_mirrored_count = st.l1_mirrored_count.saturating_sub(1);
            }
            self.evictions.fetch_add(1, Ordering::Relaxed);
            (removed.slot_idx, Some(vkey))
        } else {
            return Ok(None);
        };

        if mirrored_in_l1 {
            st.l1_mirrored_count += 1;
        }
        st.entries.insert(
            key,
            ClassAEntry {
                slot_idx,
                payload_len,
                owner_island,
                mirrored_in_l1,
                data_ready: false,
                pin_count: 1,
                last_tick: now,
            },
        );
        let addr = st.slot_ptr_addr(slot_idx).ok_or_else(|| {
            Sm75Error::Internal("L2HostSlabPool ClassA missing chunk ptr".into())
        })?;
        Ok(Some(ClassAReservation {
            key,
            slot_idx,
            host_ptr_addr: addr,
            byte_len: payload_len,
            evicted_key,
        }))
    }

    /// Commit a reserved `ClassA` KV block after D2H DMA completes, unpinning it into the LRU.
    pub fn commit_kv_block(&self, key: L2KvBlockKey, copied_bytes: usize, elapsed_ns: u64) -> bool {
        let mut st_guard = self.class_a.lock();
        let st = &mut *st_guard;
        let slot_bytes = st.slot_bytes;
        let Some(entry) = st.entries.get_mut(&key) else {
            return false;
        };
        entry.payload_len = copied_bytes.min(slot_bytes);
        entry.data_ready = true;
        entry.pin_count = entry.pin_count.saturating_sub(1);
        if entry.pin_count == 0 {
            let ek = ClassAInner::evict_key(key, entry);
            st.evictable.insert(ek);
        }
        self.store_bytes
            .fetch_add(copied_bytes as u64, Ordering::Relaxed);
        self.store_ns.fetch_add(elapsed_ns, Ordering::Relaxed);
        true
    }

    /// Fail-closed cancellation (PR #57): release a reserved/uncommitted `ClassA` slot cleanly
    /// on partial/failed DMA so no corrupted or unready entry remains addressable.
    pub fn cancel_reserved_kv_slot(&self, key: L2KvBlockKey) -> bool {
        let mut st_guard = self.class_a.lock();
        let st = &mut *st_guard;
        let Some(entry) = st.entries.remove(&key) else {
            return false;
        };
        let ek = ClassAInner::evict_key(key, &entry);
        st.evictable.remove(&ek);
        if entry.mirrored_in_l1 {
            st.l1_mirrored_count = st.l1_mirrored_count.saturating_sub(1);
        }
        st.free_slots.push_back(entry.slot_idx);
        self.cancelled_reservations.fetch_add(1, Ordering::Relaxed);
        true
    }

    /// `L1HotMirrored` O(1) zero-D2H demotion: when GPU L1 evicts a block already mirrored in L2,
    /// simply clear `mirrored_in_l1` with **0 B GPU D2H**! Returns `true` iff 0-D2H demote succeeded.
    pub fn demote_kv_l1_zero_copy(&self, key: L2KvBlockKey) -> bool {
        let mut st_guard = self.class_a.lock();
        let st = &mut *st_guard;
        let Some(entry) = st.entries.get_mut(&key) else {
            return false;
        };
        if !entry.data_ready || !entry.mirrored_in_l1 {
            return false;
        }
        if entry.pin_count == 0 {
            let old_ek = ClassAInner::evict_key(key, entry);
            st.evictable.remove(&old_ek);
        }
        entry.mirrored_in_l1 = false;
        st.l1_mirrored_count = st.l1_mirrored_count.saturating_sub(1);
        if entry.pin_count == 0 {
            let new_ek = ClassAInner::evict_key(key, entry);
            st.evictable.insert(new_ek);
        }
        self.zero_copy_demotes.fetch_add(1, Ordering::Relaxed);
        true
    }

    /// Acquire a pinned RAII read lease on a committed `ClassA` KV block (supports cross-DP reads!).
    pub fn acquire_kv_lease(
        self: &Arc<Self>,
        key: L2KvBlockKey,
        reader_island: usize,
    ) -> Option<L2KvBlockLease> {
        let mut st_guard = self.class_a.lock();
        let st = &mut *st_guard;
        st.tick = st.tick.saturating_add(1);
        let now = st.tick;
        let (slot_idx, payload_len, cross_dp) = {
            let Some(entry) = st.entries.get_mut(&key) else {
                self.kv_misses.fetch_add(1, Ordering::Relaxed);
                return None;
            };
            if !entry.data_ready {
                self.kv_misses.fetch_add(1, Ordering::Relaxed);
                return None;
            }
            if entry.pin_count == 0 {
                let old_ek = ClassAInner::evict_key(key, entry);
                st.evictable.remove(&old_ek);
            }
            entry.pin_count = entry.pin_count.saturating_add(1);
            entry.last_tick = now;
            (
                entry.slot_idx,
                entry.payload_len,
                entry.owner_island != reader_island,
            )
        };
        let host_ptr_addr = st.slot_ptr_addr(slot_idx)?;
        self.kv_hits.fetch_add(1, Ordering::Relaxed);
        if cross_dp {
            self.kv_cross_dp_hits.fetch_add(1, Ordering::Relaxed);
        }
        Some(L2KvBlockLease {
            pool: Arc::clone(self),
            key,
            slot_idx,
            host_ptr_addr,
            payload_len,
            cross_dp,
        })
    }

    /// Record completed H2D restore telemetry for a `ClassA` or `ClassC` read.
    pub fn record_load_telemetry(&self, bytes: u64, elapsed_ns: u64) {
        self.load_bytes.fetch_add(bytes, Ordering::Relaxed);
        self.load_ns.fetch_add(elapsed_ns, Ordering::Relaxed);
    }

    fn release_class_a_pin(&self, key: L2KvBlockKey) {
        let mut st_guard = self.class_a.lock();
        let st = &mut *st_guard;
        if let Some(entry) = st.entries.get_mut(&key) {
            let was_pinned = entry.pin_count > 0;
            entry.pin_count = entry.pin_count.saturating_sub(1);
            if was_pinned && entry.pin_count == 0 {
                let ek = ClassAInner::evict_key(key, entry);
                st.evictable.insert(ek);
            }
        }
    }

    /* ---------------- Class B (4 KiB-Aligned L3 Staging) ---------------- */

    /// Acquire a `4 KiB`-aligned, `round_up_4k(logical_bytes)` pinned staging lease for zero-copy
    /// L3 V5 SSD export or restore. Reuses cached buffers whenever possible (ZERO per-restore
    /// `cudaHostAlloc`!).
    pub fn acquire_staging_lease(
        self: &Arc<Self>,
        logical_bytes: usize,
    ) -> Result<L2StagingLease> {
        let aligned_cap = round_up_4k(logical_bytes);
        {
            let mut st = self.class_b.lock();
            if let Some(pos) = st
                .free_bufs
                .iter()
                .position(|b| b.cap_bytes >= aligned_cap && b.cap_bytes <= aligned_cap.saturating_mul(2))
            {
                let item = st.free_bufs.swap_remove(pos);
                st.active_leases += 1;
                self.active_class_b.fetch_add(1, Ordering::Relaxed);
                return Ok(L2StagingLease {
                    pool: Arc::clone(self),
                    backing: Some(item.backing),
                    logical_len: logical_bytes,
                    aligned_cap: item.cap_bytes,
                });
            }
        }

        if !self
            .budget
            .try_reserve(L2SlabClass::ClassB, aligned_cap as u64)
        {
            // Reclaim cached idle ClassB buffers before failing closed.
            let freed_bytes = {
                let mut st = self.class_b.lock();
                let mut reclaimed = 0u64;
                for item in st.free_bufs.drain(..) {
                    reclaimed = reclaimed.saturating_add(item.cap_bytes as u64);
                }
                reclaimed
            };
            if freed_bytes > 0 {
                self.budget.release(L2SlabClass::ClassB, freed_bytes);
            }
            if !self
                .budget
                .try_reserve(L2SlabClass::ClassB, aligned_cap as u64)
            {
                return Err(Sm75Error::CapacityUnavailable(format!(
                    "L2HostSlabPool ClassB budget exhausted (requested {aligned_cap} B, limit {} B)",
                    self.budget.limit_bytes()
                )));
            }
        }

        let backing = match AlignedChunkBacking::alloc(&self.runtime, aligned_cap) {
            Ok(b) => b,
            Err(err) => {
                self.budget.release(L2SlabClass::ClassB, aligned_cap as u64);
                return Err(err);
            }
        };
        {
            let mut st = self.class_b.lock();
            st.active_leases += 1;
        }
        self.active_class_b.fetch_add(1, Ordering::Relaxed);
        Ok(L2StagingLease {
            pool: Arc::clone(self),
            backing: Some(backing),
            logical_len: logical_bytes,
            aligned_cap,
        })
    }

    fn return_class_b_buf(&self, backing: AlignedChunkBacking, cap_bytes: usize) {
        self.active_class_b.fetch_sub(1, Ordering::Relaxed);
        let release_to_budget = {
            let mut st = self.class_b.lock();
            st.active_leases = st.active_leases.saturating_sub(1);
            if st.free_bufs.len() < st.max_cached_bufs {
                st.free_bufs.push(ClassBFreeBuf { backing, cap_bytes });
                false
            } else {
                drop(backing);
                true
            }
        };
        if release_to_budget {
            self.budget.release(L2SlabClass::ClassB, cap_bytes as u64);
        }
    }

    /* ---------------- Class C (L2 Recurrent / SWA / Draft State) ---------------- */

    /// Reserve a `ClassC` pinned state slot (pinned until [`commit_state_slot`] or
    /// [`cancel_reserved_state_slot`] is called).
    pub fn reserve_state_slot(
        &self,
        key: L2StateKey,
        payload_len: usize,
        owner_island: usize,
        mirrored_in_l1: bool,
    ) -> Result<Option<StateReservation>> {
        let mut st_guard = self.class_c.lock();
        let st = &mut *st_guard;
        if st.max_slots == 0 || payload_len == 0 || payload_len > st.slot_bytes {
            return Ok(None);
        }
        st.tick = st.tick.saturating_add(1);
        let now = st.tick;
        let gen = st.next_snapshot_gen;
        st.next_snapshot_gen = st.next_snapshot_gen.saturating_add(1);

        if let Some(existing) = st.entries.get_mut(&key) {
            if existing.pin_count > 0 {
                return Ok(None);
            }
            let old_ek = ClassCInner::evict_key(key, existing);
            st.evictable.remove(&old_ek);
            existing.payload_len = payload_len;
            existing.snapshot_gen = gen;
            existing.owner_island = owner_island;
            existing.mirrored_in_l1 = mirrored_in_l1;
            existing.data_ready = false;
            existing.pin_count = 1;
            existing.last_tick = now;
            let slot_idx = existing.slot_idx;
            let addr = st.slot_ptr_addr(slot_idx).ok_or_else(|| {
                Sm75Error::Internal("L2HostSlabPool ClassC missing chunk ptr".into())
            })?;
            return Ok(Some(StateReservation {
                key,
                slot_idx,
                host_ptr_addr: addr,
                byte_len: payload_len,
                snapshot_gen: gen,
                evicted_key: None,
            }));
        }

        if st.free_slots.is_empty() {
            let _ = st.try_grow_chunk(&self.runtime, &self.budget)?;
        }

        let (slot_idx, evicted_key) = if let Some(s) = st.free_slots.pop_front() {
            (s, None)
        } else if let Some(victim_ek) = st.evictable.pop_first() {
            let kind = match victim_ek.kind_u8 {
                1 => L2StateKind::GdnPle,
                2 => L2StateKind::GdnOnly,
                3 => L2StateKind::SwaRing,
                _ => L2StateKind::DFlash2Ring,
            };
            let vkey = L2StateKey {
                identity_u64: victim_ek.identity_u64,
                block_hash: victim_ek.block_hash,
                kind,
                token_offset: victim_ek.token_offset,
            };
            let removed = st.entries.remove(&vkey).ok_or_else(|| {
                Sm75Error::Internal("L2HostSlabPool ClassC evict index desync".into())
            })?;
            self.evictions.fetch_add(1, Ordering::Relaxed);
            (removed.slot_idx, Some(vkey))
        } else {
            return Ok(None);
        };

        st.entries.insert(
            key,
            ClassCEntry {
                slot_idx,
                payload_len,
                snapshot_gen: gen,
                owner_island,
                mirrored_in_l1,
                data_ready: false,
                pin_count: 1,
                last_tick: now,
            },
        );
        let addr = st.slot_ptr_addr(slot_idx).ok_or_else(|| {
            Sm75Error::Internal("L2HostSlabPool ClassC missing chunk ptr".into())
        })?;
        Ok(Some(StateReservation {
            key,
            slot_idx,
            host_ptr_addr: addr,
            byte_len: payload_len,
            snapshot_gen: gen,
            evicted_key,
        }))
    }

    /// Commit a reserved `ClassC` state checkpoint after D2H DMA succeeds (verifies `snapshot_gen`).
    pub fn commit_state_slot(
        &self,
        key: L2StateKey,
        expected_gen: u64,
        copied_bytes: usize,
        elapsed_ns: u64,
    ) -> bool {
        let mut st_guard = self.class_c.lock();
        let st = &mut *st_guard;
        let slot_bytes = st.slot_bytes;
        let Some(entry) = st.entries.get_mut(&key) else {
            return false;
        };
        if entry.snapshot_gen != expected_gen {
            return false;
        }
        entry.payload_len = copied_bytes.min(slot_bytes);
        entry.data_ready = true;
        entry.pin_count = entry.pin_count.saturating_sub(1);
        if entry.pin_count == 0 {
            let ek = ClassCInner::evict_key(key, entry);
            st.evictable.insert(ek);
        }
        self.store_bytes
            .fetch_add(copied_bytes as u64, Ordering::Relaxed);
        self.store_ns.fetch_add(elapsed_ns, Ordering::Relaxed);
        true
    }

    /// Fail-closed cancellation (PR #57): release a reserved/uncommitted `ClassC` state slot on error.
    pub fn cancel_reserved_state_slot(&self, key: L2StateKey, expected_gen: u64) -> bool {
        let mut st_guard = self.class_c.lock();
        let st = &mut *st_guard;
        let matches = st
            .entries
            .get(&key)
            .is_some_and(|e| e.snapshot_gen == expected_gen);
        if !matches {
            return false;
        }
        if let Some(entry) = st.entries.remove(&key) {
            let ek = ClassCInner::evict_key(key, &entry);
            st.evictable.remove(&ek);
            st.free_slots.push_back(entry.slot_idx);
            self.cancelled_reservations.fetch_add(1, Ordering::Relaxed);
            return true;
        }
        false
    }

    /// Acquire a pinned RAII [`StateLeaseGuard`] for reading/restoring a committed `ClassC` state.
    pub fn acquire_state_lease(
        self: &Arc<Self>,
        key: L2StateKey,
        reader_island: usize,
    ) -> Option<StateLeaseGuard> {
        let mut st_guard = self.class_c.lock();
        let st = &mut *st_guard;
        st.tick = st.tick.saturating_add(1);
        let now = st.tick;
        let (slot_idx, payload_len, snapshot_gen, cross_dp) = {
            let entry = st.entries.get_mut(&key)?;
            if !entry.data_ready {
                return None;
            }
            if entry.pin_count == 0 {
                let old_ek = ClassCInner::evict_key(key, entry);
                st.evictable.remove(&old_ek);
            }
            entry.pin_count = entry.pin_count.saturating_add(1);
            entry.last_tick = now;
            (
                entry.slot_idx,
                entry.payload_len,
                entry.snapshot_gen,
                entry.owner_island != reader_island,
            )
        };
        let host_ptr_addr = st.slot_ptr_addr(slot_idx)?;
        self.state_hits.fetch_add(1, Ordering::Relaxed);
        if cross_dp {
            self.state_cross_dp_hits.fetch_add(1, Ordering::Relaxed);
        }
        Some(StateLeaseGuard {
            pool: Arc::clone(self),
            key,
            slot_idx,
            host_ptr_addr,
            payload_len,
            snapshot_gen,
            cross_dp,
        })
    }

    fn release_class_c_pin(&self, key: L2StateKey) {
        let mut st_guard = self.class_c.lock();
        let st = &mut *st_guard;
        if let Some(entry) = st.entries.get_mut(&key) {
            let was_pinned = entry.pin_count > 0;
            entry.pin_count = entry.pin_count.saturating_sub(1);
            if was_pinned && entry.pin_count == 0 {
                let ek = ClassCInner::evict_key(key, entry);
                st.evictable.insert(ek);
            }
        }
    }

    /// Snapshot live memory usage and hit/eviction/bandwidth statistics.
    pub fn stats(&self) -> L2PoolStatsSnapshot {
        let (a_slots, mirrored) = {
            let st = self.class_a.lock();
            (st.entries.len(), st.l1_mirrored_count)
        };
        let c_slots = self.class_c.lock().entries.len();
        L2PoolStatsSnapshot {
            budget_limit_bytes: self.budget.limit_bytes(),
            allocated_pinned_bytes: self.budget.allocated_bytes(),
            class_a_used_bytes: self.budget.class_bytes(L2SlabClass::ClassA),
            class_b_used_bytes: self.budget.class_bytes(L2SlabClass::ClassB),
            class_c_used_bytes: self.budget.class_bytes(L2SlabClass::ClassC),
            class_a_slots_used: a_slots,
            class_c_slots_used: c_slots,
            class_b_leases_active: self.active_class_b.load(Ordering::Relaxed),
            l1_mirrored_blocks: mirrored,
            zero_copy_demotes: self.zero_copy_demotes.load(Ordering::Relaxed),
            kv_hits: self.kv_hits.load(Ordering::Relaxed),
            kv_cross_dp_hits: self.kv_cross_dp_hits.load(Ordering::Relaxed),
            kv_misses: self.kv_misses.load(Ordering::Relaxed),
            state_hits: self.state_hits.load(Ordering::Relaxed),
            state_cross_dp_hits: self.state_cross_dp_hits.load(Ordering::Relaxed),
            evictions: self.evictions.load(Ordering::Relaxed),
            cancelled_reservations: self.cancelled_reservations.load(Ordering::Relaxed),
            alloc_failures: self.budget.alloc_failures(),
            load_bytes: self.load_bytes.load(Ordering::Relaxed),
            store_bytes: self.store_bytes.load(Ordering::Relaxed),
            load_ns: self.load_ns.load(Ordering::Relaxed),
            store_ns: self.store_ns.load(Ordering::Relaxed),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use sm75_cuda::DEFAULT_MOCK_T10_MEM_BYTES;

    #[test]
    fn l2_pool_starts_at_zero_bytes_and_handles_non_4k_class_b_alignment() {
        let rt = CudaRuntime::new_mock(1, DEFAULT_MOCK_T10_MEM_BYTES);
        let pool = L2HostSlabPool::new(
            &rt,
            L2HostPoolConfig {
                total_budget_bytes: 16 * 1024 * 1024,
                kv_block_bytes: 56_640, // Qwen4 TP4/DCP2 NVFP4+INT8-P2 (non-4K!)
                max_kv_slots: 8,
                state_slot_bytes: 64 * 1024,
                max_state_slots: 4,
                chunk_bytes: 512 * 1024,
                max_cached_staging_bufs: 4,
                admission: AdmissionPolicy::default(),
            },
        );
        // 0 B pinned at boot!
        assert_eq!(pool.stats().allocated_pinned_bytes, 0);

        // ClassB handles all non-4K sizes (56,640 B, 29,952 B, 337,920 B) with strict 4 KiB alignment
        // and reuses cached buffers (e.g. 57,344 B satisfies 29,952 B with zero extra cudaHostAlloc)!
        for logical in [56_640usize, 29_952, 337_920] {
            let mut lease = pool.acquire_staging_lease(logical).unwrap();
            assert_eq!(lease.logical_len(), logical);
            assert!(lease.aligned_capacity() >= round_up_4k(logical));
            assert_eq!((lease.as_ptr() as usize) % K_BLOCK_USIZE, 0);
            assert_eq!(lease.aligned_capacity() % K_BLOCK_USIZE, 0);
            lease.as_mut_slice().fill(0x5A);
            assert_eq!(lease.as_slice()[0], 0x5A);
            assert_eq!(lease.as_slice()[logical - 1], 0x5A);
        }
        assert_eq!(pool.stats().class_b_leases_active, 0);
    }

    #[test]
    fn l2_pool_l1_hot_mirrored_zero_copy_demote_cross_dp_and_cancel() {
        let rt = CudaRuntime::new_mock(1, DEFAULT_MOCK_T10_MEM_BYTES);
        let pool = L2HostSlabPool::new(
            &rt,
            L2HostPoolConfig {
                total_budget_bytes: 8 * 1024 * 1024,
                kv_block_bytes: 1024,
                max_kv_slots: 2,
                state_slot_bytes: 4096,
                max_state_slots: 2,
                chunk_bytes: 4096,
                max_cached_staging_bufs: 2,
                admission: AdmissionPolicy::default(),
            },
        );

        let k1 = L2KvBlockKey {
            identity_u64: 0xAA,
            block_hash: 101,
        };
        let res1 = pool.reserve_kv_block(k1, 1024, 0, true).unwrap().unwrap();
        // Uncommitted slot is NOT readable yet!
        assert!(!pool.contains_kv_block(k1));
        assert!(pool.acquire_kv_lease(k1, 1).is_none());

        unsafe {
            std::slice::from_raw_parts_mut(res1.host_ptr_addr as *mut u8, 1024).fill(0xCC);
        }
        assert!(pool.commit_kv_block(k1, 1024, 1_000));
        assert!(pool.contains_kv_block(k1));

        // Cross-DP read from island 1 hits with cross_dp == true and blocks eviction while leased!
        let lease1 = pool.acquire_kv_lease(k1, 1).unwrap();
        assert!(lease1.cross_dp);
        assert_eq!(lease1.as_slice()[0], 0xCC);
        assert_eq!(pool.stats().kv_cross_dp_hits, 1);

        // O(1) zero-D2H demote of L1HotMirrored entry!
        assert!(pool.demote_kv_l1_zero_copy(k1));
        assert_eq!(pool.stats().zero_copy_demotes, 1);
        drop(lease1);

        // Fail-closed cancel_reserved_kv_slot leaves 0 residue.
        let k2 = L2KvBlockKey {
            identity_u64: 0xAA,
            block_hash: 202,
        };
        let _res2 = pool.reserve_kv_block(k2, 1024, 0, false).unwrap().unwrap();
        assert!(pool.cancel_reserved_kv_slot(k2));
        assert!(!pool.contains_kv_block(k2));
        assert_eq!(pool.stats().cancelled_reservations, 1);
    }

    #[test]
    fn l2_pool_class_c_state_lease_guard_blocks_eviction_until_drop() {
        let rt = CudaRuntime::new_mock(1, DEFAULT_MOCK_T10_MEM_BYTES);
        let pool = L2HostSlabPool::new(
            &rt,
            L2HostPoolConfig {
                total_budget_bytes: 4 * 1024 * 1024,
                kv_block_bytes: 1024,
                max_kv_slots: 2,
                state_slot_bytes: 4096,
                max_state_slots: 1,
                chunk_bytes: 4096,
                max_cached_staging_bufs: 2,
                admission: AdmissionPolicy::default(),
            },
        );
        let s1 = L2StateKey {
            identity_u64: 7,
            block_hash: 1,
            kind: L2StateKind::GdnPle,
            token_offset: 2048,
        };
        let r1 = pool.reserve_state_slot(s1, 4096, 0, false).unwrap().unwrap();
        unsafe {
            std::slice::from_raw_parts_mut(r1.host_ptr_addr as *mut u8, 4096).fill(0x77);
        }
        assert!(pool.commit_state_slot(s1, r1.snapshot_gen, 4096, 500));

        // Pin s1 with RAII StateLeaseGuard -> 2nd reservation CANNOT evict s1!
        let guard = pool.acquire_state_lease(s1, 1).unwrap();
        assert!(guard.cross_dp);
        assert_eq!(guard.as_slice()[0], 0x77);
        let s2 = L2StateKey {
            identity_u64: 7,
            block_hash: 2,
            kind: L2StateKind::GdnPle,
            token_offset: 4096,
        };
        assert!(pool.reserve_state_slot(s2, 4096, 0, false).unwrap().is_none());

        // Drop guard -> s2 can now evict s1 cleanly!
        drop(guard);
        let r2 = pool.reserve_state_slot(s2, 4096, 0, false).unwrap().unwrap();
        assert_eq!(r2.evicted_key, Some(s1));
        assert!(pool.cancel_reserved_state_slot(s2, r2.snapshot_gen));
    }
}
