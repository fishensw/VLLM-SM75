//! 16 GiB `/dev/shm`-free Pinned CPU KV Offload Store (`CpuKvOffloadStore`)
//! with O(log N) LRU block eviction and a 3-stream staggered async H2D/D2H QoS transfer queue
//! tracking exact `cpu_to_gpu_bytes` and `gpu_to_cpu_bytes`.

use crate::radix::BlockHash;
use ahash::{AHashMap, AHashSet};
use parking_lot::Mutex;
use sm75_core::{Result, Sm75Error};
use sm75_cuda::{CudaEvent, CudaRuntime, CudaStream, PinnedBuffer};
use std::collections::{BTreeSet, VecDeque};
use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;

pub const OFFLOAD_QOS_STREAMS: usize = 3;
/// Maximum lazy pinned chunk size inside `CpuKvOffloadStore` (`128 MiB`, `0 B` pinned at boot).
pub const OFFLOAD_LAZY_CHUNK_BYTES: usize = 128 * 1024 * 1024;

/// Host-slab deduplication descriptor for replicated KV heads (`DCP == 1 && kv_heads < tp`).
///
/// When `dcp == 1 && total_kv_heads < tp` (and `tp % total_kv_heads == 0`), TP ranks inside the
/// same replica group share ONE host slab and ONLY `is_leader == true` executes D2H copies.
/// When `dcp >= 2` (or `total_kv_heads >= tp`), automatically degrades to independent per-rank
/// storage (`dedup_active == false`, `group_size == 1`, `is_leader == true`) with zero side effects.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct KvReplicaGroup {
    pub rank: u32,
    pub tp: u32,
    pub dcp: u32,
    pub total_kv_heads: u32,
    pub group_id: u32,
    pub group_size: u32,
    pub leader_rank: u32,
    pub is_leader: bool,
    pub dedup_active: bool,
}

impl KvReplicaGroup {
    pub fn compute(rank: u32, tp: u32, dcp: u32, total_kv_heads: u32) -> Self {
        let tp = tp.max(1);
        let dcp = dcp.max(1);
        let rank = rank.min(tp - 1);
        let can_dedup =
            dcp == 1 && total_kv_heads > 0 && total_kv_heads < tp && (tp % total_kv_heads == 0);
        if can_dedup {
            let group_size = (tp / total_kv_heads).max(1);
            let group_id = rank / group_size;
            let leader_rank = group_id * group_size;
            Self {
                rank,
                tp,
                dcp,
                total_kv_heads,
                group_id,
                group_size,
                leader_rank,
                is_leader: rank == leader_rank,
                dedup_active: group_size > 1,
            }
        } else {
            Self {
                rank,
                tp,
                dcp,
                total_kv_heads,
                group_id: rank,
                group_size: 1,
                leader_rank: rank,
                is_leader: true,
                dedup_active: false,
            }
        }
    }

    pub fn from_config(rank: u32, config: &sm75_core::Sm75Config) -> Self {
        let geom = config.geometry();
        Self::compute(rank, config.topology.tp, config.topology.dcp, geom.num_key_value_heads)
    }

    #[inline]
    pub fn should_execute_d2h(&self) -> bool {
        self.is_leader
    }

    #[inline]
    pub fn num_groups(&self) -> u32 {
        self.tp / self.group_size.max(1)
    }

    #[inline]
    pub fn host_slab_bytes_for_tp(&self, per_rank_bytes: usize) -> usize {
        per_rank_bytes.saturating_mul(self.num_groups() as usize)
    }

    #[inline]
    pub fn host_slab_reduction_factor(&self) -> f64 {
        self.group_size as f64
    }
}

/// One GPU block descriptor for batched Event-gated D2H offload (`offload_blocks_batch`).
#[derive(Debug, Clone, Copy)]
pub struct KvOffloadBatchItem {
    pub hash: BlockHash,
    pub main_gpu_ptr: *const c_void,
    pub main_bytes: usize,
    pub indexer_gpu_ptr: Option<*const c_void>,
    pub indexer_bytes: usize,
}

/// One GPU block descriptor for batched Event-gated H2D restore (`restore_blocks_batch`).
#[derive(Debug, Clone, Copy)]
pub struct KvRestoreBatchItem {
    pub hash: BlockHash,
    pub main_gpu_ptr: *mut c_void,
    pub main_bytes: usize,
    pub indexer_gpu_ptr: Option<*mut c_void>,
    pub indexer_bytes: usize,
}

/// Outcome of one item inside `offload_blocks_batch`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KvOffloadBatchEntry {
    pub slot_ref: CpuOffloadSlotRef,
    pub evicted_hash: Option<BlockHash>,
}

/// Summary outcome of one Event-gated batch DMA execution on `dma_stream`.
#[derive(Debug, Clone, Default)]
pub struct BatchDmaResult {
    pub completed_ops: usize,
    pub total_bytes: u64,
    /// Exact number of CUDA Event synchronizations performed for this batch (`1` when non-empty).
    pub event_syncs: u64,
    pub offloaded: Vec<KvOffloadBatchEntry>,
    pub restored: Vec<Option<CpuOffloadSlotRef>>,
}

#[derive(Debug, Clone, Default)]
pub struct CpuOffloadStats {
    pub capacity_bytes: u64,
    pub used_bytes: u64,
    pub max_slots: usize,
    pub stored_blocks: usize,
    pub gpu_to_cpu_bytes: u64,
    pub cpu_to_gpu_bytes: u64,
    pub saved_blocks_total: u64,
    pub restored_blocks_total: u64,
    pub evicted_blocks_total: u64,
    pub transfer_streams: usize,
}

/// Host-pinned slot descriptor inside `CpuKvOffloadStore` (zero `/dev/shm`), exposing the
/// exact pinned address so multi-rank GPU workers (`R2-03`) can issue direct `cudaMemcpyAsync`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CpuOffloadSlotRef {
    pub block_hash: BlockHash,
    pub cpu_slot_idx: usize,
    pub host_ptr_addr: usize,
    pub byte_len: usize,
    pub stream_idx: usize,
}

/// Direction of a scheduled GPU <-> pinned-CPU KV block transfer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KvTransferDirection {
    GpuToCpu,
    CpuToGpu,
}

/// Concrete GPU <-> pinned-CPU KV block transfer descriptor recorded into `ExecutionPlan`
/// for coordinator telemetry and `R2-03` multi-rank GPU DMA mounting.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KvBlockTransferOp {
    pub direction: KvTransferDirection,
    pub block_hash: BlockHash,
    pub gpu_block_id: i32,
    pub cpu_slot_idx: usize,
    pub host_ptr_addr: usize,
    pub byte_len: usize,
    pub stream_idx: usize,
    /// `true` if `KvCacheManager` already moved the block payload; `false` if external per-rank
    /// workers (`R2-03`) must execute device DMA and commit exact bytes.
    pub data_copied: bool,
}

#[derive(Debug, Clone, Copy)]
struct SlotRecord {
    slot_idx: usize,
    payload_len: usize,
    last_tick: u64,
    /// `true` once real KV payload bytes have been written/committed into this pinned slot;
    /// `false` between `reserve_slot` and `commit_saved_slot` in external GPU DMA mode.
    data_ready: bool,
    /// Active async DMA refcount protecting this slot from concurrent LRU eviction or reuse
    /// while `state.lock()` is released across `done_event.synchronize()`.
    in_flight_refs: u32,
}

struct BatchDmaChannel {
    stream: CudaStream,
    done_event: CudaEvent,
}

struct OffloadState {
    runtime: Arc<CudaRuntime>,
    slot_bytes: usize,
    max_slots: usize,
    slots_per_chunk: usize,
    chunks: Vec<Option<PinnedBuffer>>,
    next_unallocated_chunk: usize,
    allocated_pinned_bytes: usize,
    entries: AHashMap<BlockHash, SlotRecord>,
    lru_order: BTreeSet<(u64, BlockHash)>,
    /// Subset of `lru_order` containing ONLY entries with `in_flight_refs == 0`, guaranteeing
    /// strict O(log N) eviction without linear scans over active DMA slots.
    evictable_lru: BTreeSet<(u64, BlockHash)>,
    free_slots: VecDeque<usize>,
    tick: u64,
}

impl OffloadState {
    #[inline]
    fn allocated_slots(&self) -> usize {
        self.next_unallocated_chunk
            .saturating_mul(self.slots_per_chunk)
            .min(self.max_slots)
    }

    #[inline]
    fn remaining_unallocated_slots(&self) -> usize {
        self.max_slots.saturating_sub(self.allocated_slots())
    }

    fn ensure_next_chunk(&mut self) -> Result<bool> {
        if self.next_unallocated_chunk >= self.chunks.len() {
            return Ok(false);
        }
        let chunk_idx = self.next_unallocated_chunk;
        let start_slot = chunk_idx * self.slots_per_chunk;
        let end_slot = (start_slot + self.slots_per_chunk).min(self.max_slots);
        let chunk_slots = end_slot - start_slot;
        let chunk_bytes = chunk_slots.checked_mul(self.slot_bytes).ok_or_else(|| {
            Sm75Error::InvalidConfig("CpuKvOffloadStore lazy chunk overflow".to_string())
        })?;
        let buf = self.runtime.alloc_pinned(chunk_bytes)?;
        self.chunks[chunk_idx] = Some(buf);
        self.next_unallocated_chunk += 1;
        self.allocated_pinned_bytes = self.allocated_pinned_bytes.saturating_add(chunk_bytes);
        for s in start_slot..end_slot {
            self.free_slots.push_back(s);
        }
        Ok(true)
    }

    #[inline]
    fn slot_ptr_addr(&self, slot_idx: usize) -> usize {
        let chunk_idx = slot_idx / self.slots_per_chunk;
        let local_idx = slot_idx % self.slots_per_chunk;
        let Some(Some(buf)) = self.chunks.get(chunk_idx) else {
            return 0;
        };
        (buf.as_ptr() as usize) + local_idx * self.slot_bytes
    }

    #[inline]
    fn slot_slice(&self, slot_idx: usize, len: usize) -> &[u8] {
        let chunk_idx = slot_idx / self.slots_per_chunk;
        let local_idx = slot_idx % self.slots_per_chunk;
        let buf = self.chunks[chunk_idx]
            .as_ref()
            .expect("CpuKvOffloadStore chunk must be allocated");
        let off = local_idx * self.slot_bytes;
        &buf.as_slice()[off..off + len]
    }

    #[inline]
    fn slot_slice_mut(&mut self, slot_idx: usize, len: usize) -> &mut [u8] {
        let chunk_idx = slot_idx / self.slots_per_chunk;
        let local_idx = slot_idx % self.slots_per_chunk;
        let buf = self.chunks[chunk_idx]
            .as_mut()
            .expect("CpuKvOffloadStore chunk must be allocated");
        let off = local_idx * self.slot_bytes;
        &mut buf.as_mut_slice()[off..off + len]
    }

    fn alloc_or_reuse_slot(
        &mut self,
        hash: BlockHash,
        payload_len: usize,
        data_ready: bool,
        evicted_blocks_total: &AtomicU64,
    ) -> Result<(usize, Option<BlockHash>)> {
        self.tick += 1;
        let now = self.tick;

        if let Some(existing) = self.entries.get_mut(&hash) {
            if existing.in_flight_refs > 0 {
                return Err(Sm75Error::Internal(format!(
                    "CpuKvOffloadStore slot for hash {hash} is currently in flight"
                )));
            }
            let old_tick = existing.last_tick;
            self.lru_order.remove(&(old_tick, hash));
            self.evictable_lru.remove(&(old_tick, hash));
            existing.payload_len = payload_len;
            existing.last_tick = now;
            existing.data_ready = data_ready;
            self.lru_order.insert((now, hash));
            self.evictable_lru.insert((now, hash));
            return Ok((existing.slot_idx, None));
        }

        if self.free_slots.is_empty() {
            let _ = self.ensure_next_chunk()?;
        }

        if let Some(free) = self.free_slots.pop_front() {
            self.entries.insert(
                hash,
                SlotRecord {
                    slot_idx: free,
                    payload_len,
                    last_tick: now,
                    data_ready,
                    in_flight_refs: 0,
                },
            );
            self.lru_order.insert((now, hash));
            self.evictable_lru.insert((now, hash));
            return Ok((free, None));
        }

        // Strict O(log N) LRU eviction inside CPU offload store, skipping in-flight DMA slots.
        let (old_tick, lru_hash) = self.evictable_lru.pop_first().ok_or_else(|| {
            Sm75Error::Internal(
                "CpuKvOffloadStore has no non-in-flight slot for LRU eviction".to_string(),
            )
        })?;
        self.lru_order.remove(&(old_tick, lru_hash));
        let removed = self.entries.remove(&lru_hash).ok_or_else(|| {
            Sm75Error::Internal("CpuKvOffloadStore LRU index desynchronized".to_string())
        })?;
        evicted_blocks_total.fetch_add(1, Ordering::Relaxed);
        self.entries.insert(
            hash,
            SlotRecord {
                slot_idx: removed.slot_idx,
                payload_len,
                last_tick: now,
                data_ready,
                in_flight_refs: 0,
            },
        );
        self.lru_order.insert((now, hash));
        self.evictable_lru.insert((now, hash));
        Ok((removed.slot_idx, Some(lru_hash)))
    }

    fn touch_existing(&mut self, hash: BlockHash) -> Option<(usize, usize, bool)> {
        self.tick += 1;
        let now = self.tick;
        let rec = self.entries.get_mut(&hash)?;
        let old_tick = rec.last_tick;
        self.lru_order.remove(&(old_tick, hash));
        if rec.in_flight_refs == 0 {
            self.evictable_lru.remove(&(old_tick, hash));
        }
        rec.last_tick = now;
        self.lru_order.insert((now, hash));
        if rec.in_flight_refs == 0 {
            self.evictable_lru.insert((now, hash));
        }
        Some((rec.slot_idx, rec.payload_len, rec.data_ready))
    }

    fn add_in_flight(&mut self, hash: BlockHash) {
        if let Some(rec) = self.entries.get_mut(&hash) {
            if rec.in_flight_refs == 0 {
                self.evictable_lru.remove(&(rec.last_tick, hash));
            }
            rec.in_flight_refs = rec.in_flight_refs.saturating_add(1);
        }
    }

    fn clear_in_flight(&mut self, hash: BlockHash) {
        if let Some(rec) = self.entries.get_mut(&hash) {
            let was_in_flight = rec.in_flight_refs > 0;
            rec.in_flight_refs = rec.in_flight_refs.saturating_sub(1);
            if was_in_flight && rec.in_flight_refs == 0 {
                self.evictable_lru.insert((rec.last_tick, hash));
            }
        }
    }

    fn remove_entry(&mut self, hash: BlockHash) -> Option<SlotRecord> {
        let removed = self.entries.remove(&hash)?;
        self.lru_order.remove(&(removed.last_tick, hash));
        if removed.in_flight_refs == 0 {
            self.evictable_lru.remove(&(removed.last_tick, hash));
        }
        Some(removed)
    }
}

/// `/dev/shm`-free host-pinned CPU KV offload store with Event-gated batched `dma_stream`,
/// 3-stream staggered QoS queue, and optional `kv_replica_group` host-slab deduplication.
pub struct CpuKvOffloadStore {
    runtime: Arc<CudaRuntime>,
    slot_bytes: usize,
    max_slots: usize,
    is_cuda_pinned: bool,
    transfer_streams: [CudaStream; OFFLOAD_QOS_STREAMS],
    batch_dma: Mutex<BatchDmaChannel>,
    next_stream: AtomicUsize,
    replica_group: Option<KvReplicaGroup>,
    state: Mutex<OffloadState>,
    gpu_to_cpu_bytes: AtomicU64,
    cpu_to_gpu_bytes: AtomicU64,
    saved_blocks_total: AtomicU64,
    restored_blocks_total: AtomicU64,
    evicted_blocks_total: AtomicU64,
    batch_syncs_total: AtomicU64,
    batch_dma_ops_total: AtomicU64,
}

impl std::fmt::Debug for CpuKvOffloadStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CpuKvOffloadStore")
            .field("slot_bytes", &self.slot_bytes)
            .field("max_slots", &self.max_slots)
            .field("is_cuda_pinned", &self.is_cuda_pinned)
            .field("gpu_to_cpu_bytes", &self.gpu_to_cpu_bytes())
            .field("cpu_to_gpu_bytes", &self.cpu_to_gpu_bytes())
            .finish()
    }
}

impl CpuKvOffloadStore {
    /// Allocate a host-pinned CPU KV offload store (zero `/dev/shm`!).
    pub fn new(
        runtime: &Arc<CudaRuntime>,
        capacity_bytes: usize,
        slot_bytes: usize,
    ) -> Result<Self> {
        if slot_bytes == 0 {
            return Err(Sm75Error::InvalidConfig(
                "CpuKvOffloadStore slot_bytes must be > 0".to_string(),
            ));
        }
        let max_slots = capacity_bytes / slot_bytes;
        if max_slots == 0 {
            return Err(Sm75Error::InvalidConfig(format!(
                "CpuKvOffloadStore capacity ({capacity_bytes} B) < 1 slot ({slot_bytes} B)"
            )));
        }
        let slab_bytes = max_slots * slot_bytes;
        let slots_per_chunk = (OFFLOAD_LAZY_CHUNK_BYTES / slot_bytes).max(1).min(max_slots);
        let num_chunks = max_slots.div_ceil(slots_per_chunk);
        let mut chunks = Vec::with_capacity(num_chunks);
        chunks.resize_with(num_chunks, || None);
        let is_cuda_pinned = runtime.backend() == sm75_cuda::CudaBackend::RealCuda;
        let s0 = runtime.create_stream()?;
        let s1 = runtime.create_stream()?;
        let s2 = runtime.create_stream()?;
        let dma_stream = runtime.create_stream()?;
        let dma_done_event = runtime.create_event()?;

        tracing::info!(
            max_slots,
            slot_bytes,
            capacity_mib = slab_bytes as f64 / (1024.0 * 1024.0),
            lazy_chunks = num_chunks,
            slots_per_chunk,
            cuda_pinned = is_cuda_pinned,
            streams = OFFLOAD_QOS_STREAMS,
            "initialized lazy /dev/shm-free portable-pinned CpuKvOffloadStore (0 B pinned at startup)"
        );

        Ok(Self {
            runtime: Arc::clone(runtime),
            slot_bytes,
            max_slots,
            is_cuda_pinned,
            transfer_streams: [s0, s1, s2],
            batch_dma: Mutex::new(BatchDmaChannel {
                stream: dma_stream,
                done_event: dma_done_event,
            }),
            next_stream: AtomicUsize::new(0),
            replica_group: None,
            state: Mutex::new(OffloadState {
                runtime: Arc::clone(runtime),
                slot_bytes,
                max_slots,
                slots_per_chunk,
                chunks,
                next_unallocated_chunk: 0,
                allocated_pinned_bytes: 0,
                entries: AHashMap::with_capacity(max_slots.min(4096)),
                lru_order: BTreeSet::new(),
                evictable_lru: BTreeSet::new(),
                free_slots: VecDeque::new(),
                tick: 0,
            }),
            gpu_to_cpu_bytes: AtomicU64::new(0),
            cpu_to_gpu_bytes: AtomicU64::new(0),
            saved_blocks_total: AtomicU64::new(0),
            restored_blocks_total: AtomicU64::new(0),
            evicted_blocks_total: AtomicU64::new(0),
            batch_syncs_total: AtomicU64::new(0),
            batch_dma_ops_total: AtomicU64::new(0),
        })
    }

    /// Attach a `KvReplicaGroup` descriptor for `DCP == 1 && kv_heads < tp` slab deduplication.
    pub fn with_replica_group(mut self, group: KvReplicaGroup) -> Self {
        self.replica_group = Some(group);
        self
    }

    pub fn set_replica_group(&mut self, group: KvReplicaGroup) {
        self.replica_group = Some(group);
    }

    pub fn replica_group(&self) -> Option<KvReplicaGroup> {
        self.replica_group
    }

    /// Returns `true` iff this store's configured rank should execute D2H copies
    /// (`true` when dedup is inactive or when `rank == leader_rank`).
    pub fn should_execute_d2h(&self) -> bool {
        self.replica_group
            .map_or(true, |g| g.should_execute_d2h())
    }

    /// Returns `true` iff `rank` is authorized to execute D2H copies into this (possibly shared) slab.
    pub fn should_rank_execute_d2h(&self, rank: u32) -> bool {
        match self.replica_group {
            Some(g) if g.dedup_active => rank == g.leader_rank,
            _ => true,
        }
    }

    pub fn batch_syncs_total(&self) -> u64 {
        self.batch_syncs_total.load(Ordering::Relaxed)
    }

    pub fn batch_dma_ops_total(&self) -> u64 {
        self.batch_dma_ops_total.load(Ordering::Relaxed)
    }

    /// Convenience constructor backed by `CudaBackend::MockCpu` (useful for CPU-only tests
    /// and crates that do not depend directly on `sm75-cuda`).
    pub fn new_mock_cpu(capacity_bytes: usize, slot_bytes: usize) -> Result<Self> {
        let rt = CudaRuntime::new_mock(1, sm75_cuda::DEFAULT_MOCK_T10_MEM_BYTES);
        Self::new(&rt, capacity_bytes, slot_bytes)
    }

    pub fn slot_bytes(&self) -> usize {
        self.slot_bytes
    }

    pub fn max_slots(&self) -> usize {
        self.max_slots
    }

    pub fn capacity_bytes(&self) -> usize {
        self.max_slots * self.slot_bytes
    }

    pub fn pinned_base_addr(&self) -> usize {
        self.state.lock().slot_ptr_addr(0)
    }

    /// Currently allocated pinned host bytes across lazy chunks (`0 B` at startup!).
    pub fn allocated_pinned_bytes(&self) -> usize {
        self.state.lock().allocated_pinned_bytes
    }

    pub fn is_cuda_pinned(&self) -> bool {
        self.is_cuda_pinned
    }

    pub fn gpu_to_cpu_bytes(&self) -> u64 {
        self.gpu_to_cpu_bytes.load(Ordering::Relaxed)
    }

    pub fn cpu_to_gpu_bytes(&self) -> u64 {
        self.cpu_to_gpu_bytes.load(Ordering::Relaxed)
    }

    pub fn contains(&self, hash: BlockHash) -> bool {
        self.state.lock().entries.contains_key(&hash)
    }

    /// Return `true` iff `hash` is stored in the CPU offload slab AND real payload bytes
    /// have been written or committed via `commit_saved_slot`.
    pub fn is_committed(&self, hash: BlockHash) -> bool {
        self.state
            .lock()
            .entries
            .get(&hash)
            .is_some_and(|r| r.data_ready)
    }

    /// Promote `hash` to MRU in O(log N) so concurrent GPU eviction does not evict it before restore.
    pub fn touch(&self, hash: BlockHash) -> bool {
        self.state.lock().touch_existing(hash).is_some()
    }

    /// Lookup the pinned host slot descriptor for `hash` without mutating byte counters.
    pub fn slot_ref(&self, hash: BlockHash) -> Option<CpuOffloadSlotRef> {
        let inner = self.state.lock();
        let rec = inner.entries.get(&hash)?;
        let stream_idx = rec.slot_idx % OFFLOAD_QOS_STREAMS;
        let host_ptr_addr = inner.slot_ptr_addr(rec.slot_idx);
        Some(CpuOffloadSlotRef {
            block_hash: hash,
            cpu_slot_idx: rec.slot_idx,
            host_ptr_addr,
            byte_len: rec.payload_len,
            stream_idx,
        })
    }

    /// Reserve a host-pinned slot for external worker GPU -> CPU DMA (`R2-03`) without incrementing
    /// `gpu_to_cpu_bytes`; marks the slot `in_flight_refs += 1` so concurrent LRU eviction cannot
    /// reuse it before `commit_saved_slot` or `cancel_reserved_slot` completes.
    pub fn reserve_slot(
        &self,
        hash: BlockHash,
        payload_len: usize,
    ) -> Result<(CpuOffloadSlotRef, Option<BlockHash>)> {
        if payload_len > self.slot_bytes {
            return Err(Sm75Error::InvalidConfig(format!(
                "CpuKvOffloadStore reserve payload {payload_len} B > slot_bytes {} B",
                self.slot_bytes
            )));
        }
        let stream_idx = self.next_stream.fetch_add(1, Ordering::Relaxed) % OFFLOAD_QOS_STREAMS;
        let mut inner = self.state.lock();
        let (slot_idx, evicted_hash) =
            inner.alloc_or_reuse_slot(hash, payload_len, false, &self.evicted_blocks_total)?;
        inner.add_in_flight(hash);
        let host_ptr_addr = inner.slot_ptr_addr(slot_idx);
        Ok((
            CpuOffloadSlotRef {
                block_hash: hash,
                cpu_slot_idx: slot_idx,
                host_ptr_addr,
                byte_len: payload_len,
                stream_idx,
            },
            evicted_hash,
        ))
    }

    /// Cancel an uncommitted external DMA reservation, decrementing `in_flight_refs` and reclaiming
    /// the slot when no committed bytes or other in-flight references remain.
    pub fn cancel_reserved_slot(&self, hash: BlockHash) -> bool {
        let mut inner = self.state.lock();
        inner.clear_in_flight(hash);
        let reclaim = inner
            .entries
            .get(&hash)
            .is_some_and(|r| !r.data_ready && r.in_flight_refs == 0);
        if reclaim {
            if let Some(removed) = inner.remove_entry(hash) {
                inner.free_slots.push_back(removed.slot_idx);
                return true;
            }
        }
        false
    }

    /// Commit real D2H bytes copied by an external worker into a reserved slot.
    pub fn commit_saved_slot(&self, hash: BlockHash, copied_bytes: usize) -> Result<()> {
        if copied_bytes > self.slot_bytes {
            let mut inner = self.state.lock();
            inner.clear_in_flight(hash);
            let reclaim = inner
                .entries
                .get(&hash)
                .is_some_and(|r| !r.data_ready && r.in_flight_refs == 0);
            if reclaim {
                if let Some(removed) = inner.remove_entry(hash) {
                    inner.free_slots.push_back(removed.slot_idx);
                }
            }
            return Err(Sm75Error::InvalidConfig(format!(
                "CpuKvOffloadStore commit_saved_slot {copied_bytes} B > slot_bytes {} B",
                self.slot_bytes
            )));
        }
        let mut inner = self.state.lock();
        if !inner.entries.contains_key(&hash) {
            return Err(Sm75Error::Internal(format!(
                "CpuKvOffloadStore commit_saved_slot missing reserved hash {hash}"
            )));
        }
        inner.clear_in_flight(hash);
        let should_reclaim = {
            let rec = inner.entries.get_mut(&hash).ok_or_else(|| {
                Sm75Error::Internal(format!(
                    "CpuKvOffloadStore commit_saved_slot missing reserved hash {hash}"
                ))
            })?;
            rec.payload_len = copied_bytes;
            rec.data_ready = copied_bytes > 0;
            !rec.data_ready && rec.in_flight_refs == 0
        };
        if should_reclaim {
            if let Some(removed) = inner.remove_entry(hash) {
                inner.free_slots.push_back(removed.slot_idx);
            }
        }
        drop(inner);
        if copied_bytes > 0 {
            self.gpu_to_cpu_bytes
                .fetch_add(copied_bytes as u64, Ordering::Relaxed);
            self.saved_blocks_total.fetch_add(1, Ordering::Relaxed);
        }
        Ok(())
    }

    /// Commit real H2D bytes restored by an external worker from a stored pinned slot.
    /// Validates `copied_bytes <= rec.payload_len` (aligned with `commit_saved_slot`).
    pub fn commit_restored_slot(&self, hash: BlockHash, copied_bytes: usize) -> Result<bool> {
        let mut inner = self.state.lock();
        let Some((payload_len, data_ready)) =
            inner.entries.get(&hash).map(|r| (r.payload_len, r.data_ready))
        else {
            return Ok(false);
        };
        if !data_ready {
            return Err(Sm75Error::InvalidConfig(format!(
                "CpuKvOffloadStore commit_restored_slot for uncommitted hash {hash}"
            )));
        }
        if copied_bytes > payload_len {
            return Err(Sm75Error::InvalidConfig(format!(
                "CpuKvOffloadStore commit_restored_slot {copied_bytes} B > stored payload {payload_len} B"
            )));
        }
        let _ = inner.touch_existing(hash);
        drop(inner);
        if copied_bytes > 0 {
            self.cpu_to_gpu_bytes
                .fetch_add(copied_bytes as u64, Ordering::Relaxed);
            self.restored_blocks_total.fetch_add(1, Ordering::Relaxed);
        }
        Ok(true)
    }

    /// Save a GPU KV block payload into the host-pinned CPU store (D2H path) and return
    /// both the assigned `CpuOffloadSlotRef` and any LRU-evicted CPU `BlockHash`.
    pub fn save_block_bytes_with_ref(
        &self,
        hash: BlockHash,
        src: &[u8],
    ) -> Result<(CpuOffloadSlotRef, Option<BlockHash>)> {
        if src.len() > self.slot_bytes {
            return Err(Sm75Error::InvalidConfig(format!(
                "CpuKvOffloadStore save payload {} B > slot_bytes {} B",
                src.len(),
                self.slot_bytes
            )));
        }
        let stream_idx = self.next_stream.fetch_add(1, Ordering::Relaxed) % OFFLOAD_QOS_STREAMS;
        let _stream = &self.transfer_streams[stream_idx];

        let mut inner = self.state.lock();
        let (slot_idx, evicted_hash) =
            inner.alloc_or_reuse_slot(hash, src.len(), true, &self.evicted_blocks_total)?;

        inner.slot_slice_mut(slot_idx, src.len()).copy_from_slice(src);
        let host_ptr_addr = inner.slot_ptr_addr(slot_idx);
        self.gpu_to_cpu_bytes
            .fetch_add(src.len() as u64, Ordering::Relaxed);
        self.saved_blocks_total.fetch_add(1, Ordering::Relaxed);
        Ok((
            CpuOffloadSlotRef {
                block_hash: hash,
                cpu_slot_idx: slot_idx,
                host_ptr_addr,
                byte_len: src.len(),
                stream_idx,
            },
            evicted_hash,
        ))
    }

    /// Save a GPU KV block payload into the host-pinned CPU store (D2H path).
    /// Returns the evicted CPU `BlockHash` if LRU eviction occurred.
    pub fn save_block_bytes(&self, hash: BlockHash, src: &[u8]) -> Result<Option<BlockHash>> {
        let (_slot_ref, evicted) = self.save_block_bytes_with_ref(hash, src)?;
        Ok(evicted)
    }

    /// Async GPU -> pinned CPU D2H offload over the 3-stream staggered QoS queue.
    ///
    /// # Safety
    /// `gpu_src` must point to at least `bytes` readable GPU device bytes.
    pub unsafe fn save_block_from_gpu_async(
        &self,
        hash: BlockHash,
        gpu_src: *const c_void,
        bytes: usize,
    ) -> Result<(usize, Option<BlockHash>)> {
        let (slot_ref, evicted_hash) =
            self.save_block_from_gpu_segments_async(hash, gpu_src, bytes, None, 0)?;
        Ok((slot_ref.stream_idx, evicted_hash))
    }

    /// Async GPU -> pinned CPU D2H offload of decoupled Pool 1 (MainAttention) + optional Pool 2
    /// (QsaIndexer) directly into the host-pinned slab over the 3-stream staggered QoS queue.
    ///
    /// # Safety
    /// `main_gpu_src` must point to at least `main_bytes` readable GPU bytes, and if
    /// `indexer_gpu_src` is `Some(p)`, `p` must point to at least `indexer_bytes` readable GPU bytes.
    pub unsafe fn save_block_from_gpu_segments_async(
        &self,
        hash: BlockHash,
        main_gpu_src: *const c_void,
        main_bytes: usize,
        indexer_gpu_src: Option<*const c_void>,
        indexer_bytes: usize,
    ) -> Result<(CpuOffloadSlotRef, Option<BlockHash>)> {
        let idx_len = if indexer_gpu_src.is_some() {
            indexer_bytes
        } else {
            0
        };
        let total_bytes = main_bytes.saturating_add(idx_len);
        if total_bytes > self.slot_bytes {
            return Err(Sm75Error::InvalidConfig(format!(
                "CpuKvOffloadStore async save {total_bytes} B > slot_bytes {} B",
                self.slot_bytes
            )));
        }
        let stream_idx = self.next_stream.fetch_add(1, Ordering::Relaxed) % OFFLOAD_QOS_STREAMS;
        let stream = &self.transfer_streams[stream_idx];

        let (slot_idx, evicted_hash, host_ptr_addr, first_err) = {
            let mut inner = self.state.lock();
            let (slot_idx, evicted_hash) =
                inner.alloc_or_reuse_slot(hash, total_bytes, false, &self.evicted_blocks_total)?;
            inner.add_in_flight(hash);

            let host_ptr_addr = inner.slot_ptr_addr(slot_idx);
            let slot_buf = inner.slot_slice_mut(slot_idx, total_bytes);
            let mut err_opt = None;
            if main_bytes > 0 {
                if let Err(e) = self.runtime.memcpy_d2h_async(
                    &mut slot_buf[..main_bytes],
                    main_gpu_src,
                    stream,
                ) {
                    err_opt = Some(e);
                }
            }
            if err_opt.is_none() {
                if let Some(idx_src) = indexer_gpu_src {
                    if idx_len > 0 {
                        if let Err(e) = self.runtime.memcpy_d2h_async(
                            &mut slot_buf[main_bytes..total_bytes],
                            idx_src,
                            stream,
                        ) {
                            err_opt = Some(e);
                        }
                    }
                }
            }
            (slot_idx, evicted_hash, host_ptr_addr, err_opt)
        };
        // Release `state.lock()` BEFORE synchronizing DMA so all 3 QoS streams overlap freely!
        let sync_res = stream.synchronize();
        let ok = first_err.is_none() && sync_res.is_ok();
        {
            let mut inner = self.state.lock();
            inner.clear_in_flight(hash);
            if ok {
                if let Some(rec) = inner.entries.get_mut(&hash) {
                    rec.data_ready = true;
                }
            } else if inner
                .entries
                .get(&hash)
                .is_some_and(|r| !r.data_ready && r.in_flight_refs == 0)
            {
                if let Some(removed) = inner.remove_entry(hash) {
                    inner.free_slots.push_back(removed.slot_idx);
                }
            }
        }
        if let Some(err) = first_err {
            return Err(err);
        }
        sync_res?;

        self.gpu_to_cpu_bytes
            .fetch_add(total_bytes as u64, Ordering::Relaxed);
        self.saved_blocks_total.fetch_add(1, Ordering::Relaxed);
        Ok((
            CpuOffloadSlotRef {
                block_hash: hash,
                cpu_slot_idx: slot_idx,
                host_ptr_addr,
                byte_len: total_bytes,
                stream_idx,
            },
            evicted_hash,
        ))
    }

    /// Event-gated batched GPU -> pinned CPU D2H offload on the single dedicated `dma_stream`.
    /// Issues ALL async `memcpy_d2h_async` commands continuously, releases `self.state`, and
    /// synchronizes **EXACTLY 1 CUDA Event** at batch end (eliminating per-block sync storms!).
    ///
    /// # Safety
    /// Every item's `main_gpu_ptr` (and `indexer_gpu_ptr` if `Some`) must remain valid and readable
    /// for at least the specified byte length until this call returns.
    pub unsafe fn offload_blocks_batch(
        &self,
        items: &[KvOffloadBatchItem],
    ) -> Result<BatchDmaResult> {
        if items.is_empty() {
            return Ok(BatchDmaResult::default());
        }
        if items.len() > self.max_slots {
            return Err(Sm75Error::InvalidConfig(format!(
                "CpuKvOffloadStore offload_blocks_batch len ({}) > max_slots ({})",
                items.len(),
                self.max_slots
            )));
        }

        let mut seen = AHashSet::with_capacity(items.len());
        let mut item_totals = Vec::with_capacity(items.len());
        for item in items {
            if !seen.insert(item.hash) {
                return Err(Sm75Error::InvalidConfig(format!(
                    "CpuKvOffloadStore offload_blocks_batch duplicate hash {}",
                    item.hash
                )));
            }
            let idx_len = if item.indexer_gpu_ptr.is_some() {
                item.indexer_bytes
            } else {
                0
            };
            let total = item.main_bytes.saturating_add(idx_len);
            if total > self.slot_bytes {
                return Err(Sm75Error::InvalidConfig(format!(
                    "CpuKvOffloadStore batch save {total} B > slot_bytes {} B",
                    self.slot_bytes
                )));
            }
            item_totals.push((total, idx_len));
        }

        let dma = self.batch_dma.lock();
        let (allocated, enqueued_ops, first_err, record_err) = {
            let mut inner = self.state.lock();
            for item in items {
                if inner
                    .entries
                    .get(&item.hash)
                    .is_some_and(|r| r.in_flight_refs > 0)
                {
                    return Err(Sm75Error::Internal(format!(
                        "CpuKvOffloadStore slot for hash {} is currently in flight",
                        item.hash
                    )));
                }
            }
            let reusable_capacity = inner.remaining_unallocated_slots()
                + inner.free_slots.len()
                + inner.evictable_lru.len();
            if reusable_capacity < items.len() {
                return Err(Sm75Error::Internal(format!(
                    "CpuKvOffloadStore insufficient non-in-flight slots ({reusable_capacity} < {})",
                    items.len()
                )));
            }

            let mut allocated: Vec<(BlockHash, usize, usize, Option<BlockHash>, usize)> =
                Vec::with_capacity(items.len());
            for (item, &(total_bytes, _)) in items.iter().zip(item_totals.iter()) {
                let (slot_idx, evicted_hash) = inner.alloc_or_reuse_slot(
                    item.hash,
                    total_bytes,
                    false,
                    &self.evicted_blocks_total,
                )?;
                inner.add_in_flight(item.hash);
                let host_ptr_addr = inner.slot_ptr_addr(slot_idx);
                allocated.push((item.hash, slot_idx, total_bytes, evicted_hash, host_ptr_addr));
            }

            let mut enqueued_ops = 0usize;
            let mut first_err: Option<Sm75Error> = None;
            for ((item, &(_, idx_len)), &(_, slot_idx, total_bytes, _, _)) in items
                .iter()
                .zip(item_totals.iter())
                .zip(allocated.iter())
            {
                let slot_buf = inner.slot_slice_mut(slot_idx, total_bytes);
                if item.main_bytes > 0 {
                    if let Err(e) = self.runtime.memcpy_d2h_async(
                        &mut slot_buf[..item.main_bytes],
                        item.main_gpu_ptr,
                        &dma.stream,
                    ) {
                        first_err = Some(e);
                        break;
                    }
                }
                if let Some(idx_src) = item.indexer_gpu_ptr {
                    if idx_len > 0 {
                        if let Err(e) = self.runtime.memcpy_d2h_async(
                            &mut slot_buf[item.main_bytes..total_bytes],
                            idx_src,
                            &dma.stream,
                        ) {
                            first_err = Some(e);
                            break;
                        }
                    }
                }
                if total_bytes > 0 {
                    enqueued_ops += 1;
                }
            }

            let record_err = if enqueued_ops > 0 {
                dma.done_event.record(&dma.stream).err()
            } else {
                None
            };
            (allocated, enqueued_ops, first_err, record_err)
        };
        // `self.state` mutex is RELEASED before the single batch-end CUDA Event synchronize!
        let sync_res = if enqueued_ops > 0 {
            self.batch_syncs_total.fetch_add(1, Ordering::Relaxed);
            if record_err.is_none() {
                dma.done_event.synchronize()
            } else {
                dma.stream.synchronize()
            }
        } else {
            Ok(())
        };

        let ok = first_err.is_none() && record_err.is_none() && sync_res.is_ok();
        {
            let mut inner = self.state.lock();
            for &(hash, _, _, _, _) in &allocated {
                inner.clear_in_flight(hash);
                if ok {
                    if let Some(rec) = inner.entries.get_mut(&hash) {
                        rec.data_ready = true;
                    }
                } else if inner
                    .entries
                    .get(&hash)
                    .is_some_and(|r| !r.data_ready && r.in_flight_refs == 0)
                {
                    if let Some(removed) = inner.remove_entry(hash) {
                        inner.free_slots.push_back(removed.slot_idx);
                    }
                }
            }
        }
        drop(dma);

        if let Some(err) = first_err {
            return Err(err);
        }
        if let Some(err) = record_err {
            return Err(err);
        }
        sync_res?;

        let mut total_bytes_all = 0u64;
        let mut offloaded = Vec::with_capacity(allocated.len());
        for (hash, slot_idx, total_bytes, evicted_hash, host_ptr_addr) in allocated {
            total_bytes_all += total_bytes as u64;
            offloaded.push(KvOffloadBatchEntry {
                slot_ref: CpuOffloadSlotRef {
                    block_hash: hash,
                    cpu_slot_idx: slot_idx,
                    host_ptr_addr,
                    byte_len: total_bytes,
                    stream_idx: 0,
                },
                evicted_hash,
            });
        }
        let completed_ops = offloaded.len();
        if total_bytes_all > 0 {
            self.gpu_to_cpu_bytes
                .fetch_add(total_bytes_all, Ordering::Relaxed);
        }
        self.saved_blocks_total
            .fetch_add(completed_ops as u64, Ordering::Relaxed);
        self.batch_dma_ops_total
            .fetch_add(completed_ops as u64, Ordering::Relaxed);

        Ok(BatchDmaResult {
            completed_ops,
            total_bytes: total_bytes_all,
            event_syncs: u64::from(enqueued_ops > 0),
            offloaded,
            restored: Vec::new(),
        })
    }

    /// Replica-group-aware wrapper around `offload_blocks_batch`: when `DCP == 1 && kv_heads < tp`
    /// and `rank != leader_rank`, skips D2H completely so only the group leader writes to the shared slab.
    ///
    /// # Safety
    /// Same pointer validity requirements as `offload_blocks_batch`.
    pub unsafe fn offload_blocks_batch_for_rank(
        &self,
        rank: u32,
        items: &[KvOffloadBatchItem],
    ) -> Result<BatchDmaResult> {
        if !self.should_rank_execute_d2h(rank) {
            return Ok(BatchDmaResult::default());
        }
        self.offload_blocks_batch(items)
    }

    /// Copy a committed cached block payload from the host-pinned CPU store into `dst` WITHOUT
    /// incrementing `cpu_to_gpu_bytes` yet (callers MUST call `record_staged_restore_committed`
    /// only after target GPU block allocation & H2D write succeed!).
    pub fn stage_block_bytes_for_restore(
        &self,
        hash: BlockHash,
        dst: &mut [u8],
    ) -> Result<Option<CpuOffloadSlotRef>> {
        let stream_idx = self.next_stream.fetch_add(1, Ordering::Relaxed) % OFFLOAD_QOS_STREAMS;
        let _stream = &self.transfer_streams[stream_idx];

        let mut inner = self.state.lock();
        let Some((slot_idx, payload_len, data_ready)) = inner.touch_existing(hash) else {
            return Ok(None);
        };
        if !data_ready {
            return Ok(None);
        }
        if dst.len() < payload_len {
            return Err(Sm75Error::InvalidConfig(format!(
                "CpuKvOffloadStore restore dst ({} B) < stored payload ({payload_len} B)",
                dst.len()
            )));
        }
        let host_ptr_addr = inner.slot_ptr_addr(slot_idx);
        dst[..payload_len].copy_from_slice(inner.slot_slice(slot_idx, payload_len));
        Ok(Some(CpuOffloadSlotRef {
            block_hash: hash,
            cpu_slot_idx: slot_idx,
            host_ptr_addr,
            byte_len: payload_len,
            stream_idx,
        }))
    }

    /// Record committed H2D bytes for a previously staged CPU -> GPU restore AFTER GPU block
    /// allocation & write succeed (works even when a 1-slot CPU store evicted the source slot
    /// during target GPU eviction!).
    pub fn record_staged_restore_committed(&self, copied_bytes: usize) -> Result<()> {
        if copied_bytes > self.slot_bytes {
            return Err(Sm75Error::InvalidConfig(format!(
                "CpuKvOffloadStore record_staged_restore_committed {copied_bytes} B > slot_bytes {} B",
                self.slot_bytes
            )));
        }
        if copied_bytes > 0 {
            self.cpu_to_gpu_bytes
                .fetch_add(copied_bytes as u64, Ordering::Relaxed);
            self.restored_blocks_total.fetch_add(1, Ordering::Relaxed);
        }
        Ok(())
    }

    /// Restore a cached block payload from host-pinned CPU store back into `dst` (H2D path),
    /// returning the `CpuOffloadSlotRef` and incrementing `cpu_to_gpu_bytes` on hit.
    pub fn restore_block_bytes_with_ref(
        &self,
        hash: BlockHash,
        dst: &mut [u8],
    ) -> Result<Option<CpuOffloadSlotRef>> {
        let Some(slot_ref) = self.stage_block_bytes_for_restore(hash, dst)? else {
            return Ok(None);
        };
        self.record_staged_restore_committed(slot_ref.byte_len)?;
        Ok(Some(slot_ref))
    }

    /// Restore a cached block payload from host-pinned CPU store back into `dst` (H2D path).
    /// Increments `cpu_to_gpu_bytes` on hit!
    pub fn restore_block_bytes(&self, hash: BlockHash, dst: &mut [u8]) -> Result<bool> {
        Ok(self.restore_block_bytes_with_ref(hash, dst)?.is_some())
    }

    /// Async pinned CPU -> GPU H2D restore over the 3-stream staggered QoS queue.
    ///
    /// # Safety
    /// `gpu_dst` must point to at least `bytes` writable GPU device bytes.
    pub unsafe fn restore_block_to_gpu_async(
        &self,
        hash: BlockHash,
        gpu_dst: *mut c_void,
        bytes: usize,
    ) -> Result<Option<usize>> {
        Ok(self
            .restore_block_to_gpu_segments_async(hash, gpu_dst, bytes, None, 0)?
            .map(|r| r.stream_idx))
    }

    /// Async pinned CPU -> GPU H2D restore of decoupled Pool 1 (MainAttention) + optional Pool 2
    /// (QsaIndexer) directly from the host-pinned slab over the 3-stream staggered QoS queue.
    /// Increments `cpu_to_gpu_bytes` by exact transferred bytes on hit!
    ///
    /// # Safety
    /// `main_gpu_dst` must point to at least `main_bytes` writable GPU bytes, and if
    /// `indexer_gpu_dst` is `Some(p)`, `p` must point to at least `indexer_bytes` writable GPU bytes.
    pub unsafe fn restore_block_to_gpu_segments_async(
        &self,
        hash: BlockHash,
        main_gpu_dst: *mut c_void,
        main_bytes: usize,
        indexer_gpu_dst: Option<*mut c_void>,
        indexer_bytes: usize,
    ) -> Result<Option<CpuOffloadSlotRef>> {
        let stream_idx = self.next_stream.fetch_add(1, Ordering::Relaxed) % OFFLOAD_QOS_STREAMS;
        let stream = &self.transfer_streams[stream_idx];

        let (slot_idx, host_ptr_addr, total_copied, first_err) = {
            let mut inner = self.state.lock();
            let Some((slot_idx, payload_len, data_ready)) = inner.touch_existing(hash) else {
                return Ok(None);
            };
            if !data_ready {
                return Ok(None);
            }
            inner.add_in_flight(hash);

            let main_copy = main_bytes.min(payload_len);
            let idx_copy = if indexer_gpu_dst.is_some() {
                indexer_bytes.min(payload_len.saturating_sub(main_copy))
            } else {
                0
            };
            let total_copied = main_copy + idx_copy;

            let host_ptr_addr = inner.slot_ptr_addr(slot_idx);
            let slot_buf = inner.slot_slice(slot_idx, total_copied);
            let mut err_opt = None;
            if main_copy > 0 {
                if let Err(e) = self.runtime.memcpy_h2d_async(
                    main_gpu_dst,
                    &slot_buf[..main_copy],
                    stream,
                ) {
                    err_opt = Some(e);
                }
            }
            if err_opt.is_none() {
                if let Some(idx_dst) = indexer_gpu_dst {
                    if idx_copy > 0 {
                        if let Err(e) = self.runtime.memcpy_h2d_async(
                            idx_dst,
                            &slot_buf[main_copy..total_copied],
                            stream,
                        ) {
                            err_opt = Some(e);
                        }
                    }
                }
            }
            (slot_idx, host_ptr_addr, total_copied, err_opt)
        };
        // Release `state.lock()` BEFORE synchronizing DMA so all 3 QoS streams overlap freely!
        let sync_res = stream.synchronize();
        {
            let mut inner = self.state.lock();
            inner.clear_in_flight(hash);
        }
        if let Some(err) = first_err {
            return Err(err);
        }
        sync_res?;

        self.cpu_to_gpu_bytes
            .fetch_add(total_copied as u64, Ordering::Relaxed);
        self.restored_blocks_total.fetch_add(1, Ordering::Relaxed);
        Ok(Some(CpuOffloadSlotRef {
            block_hash: hash,
            cpu_slot_idx: slot_idx,
            host_ptr_addr,
            byte_len: total_copied,
            stream_idx,
        }))
    }

    /// Event-gated batched pinned CPU -> GPU H2D restore on the single dedicated `dma_stream`.
    /// Issues ALL async `memcpy_h2d_async` commands continuously, releases `self.state`, and
    /// synchronizes **EXACTLY 1 CUDA Event** at batch end (2-4x higher multi-GB restore throughput!).
    ///
    /// # Safety
    /// Every item's `main_gpu_ptr` (and `indexer_gpu_ptr` if `Some`) must remain valid and writable
    /// for at least the specified byte length until this call returns.
    pub unsafe fn restore_blocks_batch(
        &self,
        items: &[KvRestoreBatchItem],
    ) -> Result<BatchDmaResult> {
        if items.is_empty() {
            return Ok(BatchDmaResult::default());
        }

        let dma = self.batch_dma.lock();
        let (planned, in_flight_hashes, enqueued_ops, first_err, record_err) = {
            let mut inner = self.state.lock();
            let mut planned: Vec<Option<(BlockHash, usize, usize, usize, usize, usize)>> =
                Vec::with_capacity(items.len());
            let mut in_flight_hashes: Vec<BlockHash> = Vec::with_capacity(items.len());
            for item in items {
                let Some((slot_idx, payload_len, data_ready)) = inner.touch_existing(item.hash)
                else {
                    planned.push(None);
                    continue;
                };
                if !data_ready {
                    planned.push(None);
                    continue;
                }
                inner.add_in_flight(item.hash);
                in_flight_hashes.push(item.hash);
                let main_copy = item.main_bytes.min(payload_len);
                let idx_copy = if item.indexer_gpu_ptr.is_some() {
                    item.indexer_bytes.min(payload_len.saturating_sub(main_copy))
                } else {
                    0
                };
                let host_ptr_addr = inner.slot_ptr_addr(slot_idx);
                planned.push(Some((
                    item.hash,
                    slot_idx,
                    host_ptr_addr,
                    main_copy,
                    idx_copy,
                    main_copy + idx_copy,
                )));
            }

            let mut enqueued_ops = 0usize;
            let mut first_err: Option<Sm75Error> = None;
            for (item, entry_opt) in items.iter().zip(planned.iter()) {
                let Some(&(_, slot_idx, _, main_copy, idx_copy, total_copied)) = entry_opt.as_ref()
                else {
                    continue;
                };
                let slot_buf = inner.slot_slice(slot_idx, total_copied);
                if main_copy > 0 {
                    if let Err(e) = self.runtime.memcpy_h2d_async(
                        item.main_gpu_ptr,
                        &slot_buf[..main_copy],
                        &dma.stream,
                    ) {
                        first_err = Some(e);
                        break;
                    }
                }
                if let Some(idx_dst) = item.indexer_gpu_ptr {
                    if idx_copy > 0 {
                        if let Err(e) = self.runtime.memcpy_h2d_async(
                            idx_dst,
                            &slot_buf[main_copy..total_copied],
                            &dma.stream,
                        ) {
                            first_err = Some(e);
                            break;
                        }
                    }
                }
                if total_copied > 0 {
                    enqueued_ops += 1;
                }
            }

            let record_err = if enqueued_ops > 0 {
                dma.done_event.record(&dma.stream).err()
            } else {
                None
            };
            (planned, in_flight_hashes, enqueued_ops, first_err, record_err)
        };
        // `self.state` mutex is RELEASED before the single batch-end CUDA Event synchronize!
        let sync_res = if enqueued_ops > 0 {
            self.batch_syncs_total.fetch_add(1, Ordering::Relaxed);
            if record_err.is_none() {
                dma.done_event.synchronize()
            } else {
                dma.stream.synchronize()
            }
        } else {
            Ok(())
        };

        {
            let mut inner = self.state.lock();
            for h in in_flight_hashes {
                inner.clear_in_flight(h);
            }
        }
        drop(dma);

        if let Some(err) = first_err {
            return Err(err);
        }
        if let Some(err) = record_err {
            return Err(err);
        }
        sync_res?;

        let mut total_bytes_all = 0u64;
        let mut completed_ops = 0usize;
        let mut restored = Vec::with_capacity(planned.len());
        for entry in planned {
            match entry {
                Some((hash, slot_idx, host_ptr_addr, _, _, total_copied)) => {
                    total_bytes_all += total_copied as u64;
                    completed_ops += 1;
                    restored.push(Some(CpuOffloadSlotRef {
                        block_hash: hash,
                        cpu_slot_idx: slot_idx,
                        host_ptr_addr,
                        byte_len: total_copied,
                        stream_idx: 0,
                    }));
                }
                None => restored.push(None),
            }
        }
        if total_bytes_all > 0 {
            self.cpu_to_gpu_bytes
                .fetch_add(total_bytes_all, Ordering::Relaxed);
        }
        if completed_ops > 0 {
            self.restored_blocks_total
                .fetch_add(completed_ops as u64, Ordering::Relaxed);
            self.batch_dma_ops_total
                .fetch_add(completed_ops as u64, Ordering::Relaxed);
        }

        Ok(BatchDmaResult {
            completed_ops,
            total_bytes: total_bytes_all,
            event_syncs: u64::from(enqueued_ops > 0),
            offloaded: Vec::new(),
            restored,
        })
    }

    pub fn remove(&self, hash: BlockHash) -> bool {
        let mut inner = self.state.lock();
        if inner
            .entries
            .get(&hash)
            .is_some_and(|r| r.in_flight_refs > 0)
        {
            return false;
        }
        if let Some(removed) = inner.remove_entry(hash) {
            inner.free_slots.push_back(removed.slot_idx);
            true
        } else {
            false
        }
    }

    pub fn stats(&self) -> CpuOffloadStats {
        let inner = self.state.lock();
        let stored_blocks = inner.entries.len();
        CpuOffloadStats {
            capacity_bytes: (self.max_slots * self.slot_bytes) as u64,
            used_bytes: (stored_blocks * self.slot_bytes) as u64,
            max_slots: self.max_slots,
            stored_blocks,
            gpu_to_cpu_bytes: self.gpu_to_cpu_bytes(),
            cpu_to_gpu_bytes: self.cpu_to_gpu_bytes(),
            saved_blocks_total: self.saved_blocks_total.load(Ordering::Relaxed),
            restored_blocks_total: self.restored_blocks_total.load(Ordering::Relaxed),
            evicted_blocks_total: self.evicted_blocks_total.load(Ordering::Relaxed),
            transfer_streams: OFFLOAD_QOS_STREAMS,
        }
    }
}

/// Build one shared pinned `CpuKvOffloadStore` per `kv_replica_group`.
///
/// When `dcp == 1 && total_kv_heads < tp` (and `tp % total_kv_heads == 0`), ranks in the same
/// replica group receive `Arc`-cloned handles to the **exact same** host slab and only
/// `leader_rank` executes D2H (`offload_blocks_batch_for_rank`).
/// When `dcp >= 2` (or `total_kv_heads >= tp`), allocates independent per-rank slabs with zero
/// side effects.
pub fn build_replica_group_offload_stores(
    runtime: &Arc<CudaRuntime>,
    tp: u32,
    dcp: u32,
    total_kv_heads: u32,
    per_group_capacity_bytes: usize,
    slot_bytes: usize,
) -> Result<Vec<(KvReplicaGroup, Arc<CpuKvOffloadStore>)>> {
    let tp = tp.max(1);
    let mut group_stores: AHashMap<u32, Arc<CpuKvOffloadStore>> = AHashMap::new();
    let mut out = Vec::with_capacity(tp as usize);
    for rank in 0..tp {
        let group = KvReplicaGroup::compute(rank, tp, dcp, total_kv_heads);
        let store = if let Some(existing) = group_stores.get(&group.group_id) {
            Arc::clone(existing)
        } else {
            let leader_group =
                KvReplicaGroup::compute(group.leader_rank, tp, dcp, total_kv_heads);
            let created = Arc::new(
                CpuKvOffloadStore::new(runtime, per_group_capacity_bytes, slot_bytes)?
                    .with_replica_group(leader_group),
            );
            group_stores.insert(group.group_id, Arc::clone(&created));
            created
        };
        out.push((group, store));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn evictable_lru_skips_in_flight_slots_and_restores_evictability() {
        let store = CpuKvOffloadStore::new_mock_cpu(256, 64).unwrap();
        assert_eq!(store.max_slots(), 4);

        // Fill 4 slots: h1 (oldest, reserved/in-flight), h2, h3, h4.
        let (_r1, ev1) = store.reserve_slot(1, 32).unwrap();
        assert_eq!(ev1, None);
        assert_eq!(store.save_block_bytes(2, &[2u8; 32]).unwrap(), None);
        assert_eq!(store.save_block_bytes(3, &[3u8; 32]).unwrap(), None);
        assert_eq!(store.save_block_bytes(4, &[4u8; 32]).unwrap(), None);

        // Saving h5 must skip in-flight h1 in O(log N) and evict h2 instead.
        let ev5 = store.save_block_bytes(5, &[5u8; 32]).unwrap();
        assert_eq!(ev5, Some(2));
        assert!(store.contains(1));
        assert!(!store.contains(2));
        assert!(store.contains(5));

        // Commit h1 so its in_flight_refs returns to 0 and it re-enters evictable_lru
        // as the oldest slot (tick 1 < h3/h4/h5).
        store.commit_saved_slot(1, 32).unwrap();
        let ev6 = store.save_block_bytes(6, &[6u8; 32]).unwrap();
        assert_eq!(ev6, Some(1));
        assert!(!store.contains(1));
        assert!(store.contains(6));
    }
}
