//! 16 GiB `/dev/shm`-free Pinned CPU KV Offload Store (`CpuKvOffloadStore`)
//! with O(log N) LRU block eviction and a 3-stream staggered async H2D/D2H QoS transfer queue
//! tracking exact `cpu_to_gpu_bytes` and `gpu_to_cpu_bytes`.

use crate::disk_offload::DiskKvOffloadStore;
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

struct PendingDiskSpill {
    disk: Arc<DiskKvOffloadStore>,
    hash: BlockHash,
    payload: Vec<u8>,
}

struct OffloadState {
    pinned_slab: PinnedBuffer,
    slot_bytes: usize,
    disk_tier: Option<Arc<DiskKvOffloadStore>>,
    entries: AHashMap<BlockHash, SlotRecord>,
    lru_order: BTreeSet<(u64, BlockHash)>,
    /// Subset of `lru_order` containing ONLY entries with `in_flight_refs == 0` for strict O(log N) eviction.
    evictable_lru: BTreeSet<(u64, BlockHash)>,
    free_slots: VecDeque<usize>,
    /// Reusable payload buffers to avoid heap allocation while holding `OffloadState` mutex during disk spill.
    spill_buf_pool: Vec<Vec<u8>>,
    tick: u64,
}

impl OffloadState {
    fn alloc_or_reuse_slot(
        &mut self,
        hash: BlockHash,
        payload_len: usize,
        data_ready: bool,
        evicted_blocks_total: &AtomicU64,
    ) -> Result<(usize, Option<BlockHash>, Option<PendingDiskSpill>)> {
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
            return Ok((existing.slot_idx, None, None));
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
            return Ok((free, None, None));
        }

        // Strict O(log N) LRU eviction using the pre-filtered `evictable_lru` index (`in_flight_refs == 0`).
        let (old_tick, lru_hash) = self
            .evictable_lru
            .iter()
            .next()
            .copied()
            .ok_or_else(|| {
                Sm75Error::Internal(
                    "CpuKvOffloadStore has no non-in-flight slot for LRU eviction".to_string(),
                )
            })?;
        self.evictable_lru.remove(&(old_tick, lru_hash));
        self.lru_order.remove(&(old_tick, lru_hash));
        let removed = self.entries.remove(&lru_hash).ok_or_else(|| {
            Sm75Error::Internal("CpuKvOffloadStore LRU index desynchronized".to_string())
        })?;
        let pending_spill = if removed.data_ready && removed.payload_len > 0 {
            if let Some(ref disk) = self.disk_tier {
                // Skip redundant memcpy/CRC/pwrite when an immutable block is already persisted on disk.
                if disk.contains(lru_hash) {
                    None
                } else {
                    let off = removed.slot_idx * self.slot_bytes;
                    let end = off + removed.payload_len;
                    let slab = self.pinned_slab.as_slice();
                    if end <= slab.len() {
                        let mut buf = self
                            .spill_buf_pool
                            .pop()
                            .unwrap_or_else(|| Vec::with_capacity(removed.payload_len));
                        buf.clear();
                        buf.extend_from_slice(&slab[off..end]);
                        Some(PendingDiskSpill {
                            disk: Arc::clone(disk),
                            hash: lru_hash,
                            payload: buf,
                        })
                    } else {
                        None
                    }
                }
            } else {
                None
            }
        } else {
            None
        };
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
        Ok((removed.slot_idx, Some(lru_hash), pending_spill))
    }

    fn touch_existing(&mut self, hash: BlockHash) -> Option<(usize, usize, bool)> {
        self.tick += 1;
        let now = self.tick;
        let rec = self.entries.get_mut(&hash)?;
        let old_tick = rec.last_tick;
        self.lru_order.remove(&(old_tick, hash));
        rec.last_tick = now;
        self.lru_order.insert((now, hash));
        if rec.in_flight_refs == 0 {
            self.evictable_lru.remove(&(old_tick, hash));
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
            let prev = rec.in_flight_refs;
            rec.in_flight_refs = prev.saturating_sub(1);
            if prev == 1 && rec.in_flight_refs == 0 {
                self.evictable_lru.insert((rec.last_tick, hash));
            }
        }
    }

    fn remove_entry(&mut self, hash: BlockHash) -> Option<SlotRecord> {
        let removed = self.entries.remove(&hash)?;
        self.lru_order.remove(&(removed.last_tick, hash));
        self.evictable_lru.remove(&(removed.last_tick, hash));
        Some(removed)
    }

    fn restore_entry(&mut self, hash: BlockHash, rec: SlotRecord) {
        let key = (rec.last_tick, hash);
        self.lru_order.insert(key);
        if rec.in_flight_refs == 0 {
            self.evictable_lru.insert(key);
        }
        self.entries.insert(hash, rec);
    }
}

/// `/dev/shm`-free host-pinned CPU KV offload store with Event-gated batched `dma_stream`,
/// 3-stream staggered QoS queue, and optional `kv_replica_group` host-slab deduplication.
pub struct CpuKvOffloadStore {
    runtime: Arc<CudaRuntime>,
    slot_bytes: usize,
    max_slots: usize,
    pinned_base_addr: usize,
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
    dropped_disk_spills_total: AtomicU64,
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
        let pinned_slab = runtime.alloc_pinned(slab_bytes)?;
        let pinned_base_addr = pinned_slab.as_ptr() as usize;
        let is_cuda_pinned = pinned_slab.is_cuda_pinned();
        let s0 = runtime.create_stream()?;
        let s1 = runtime.create_stream()?;
        let s2 = runtime.create_stream()?;
        let dma_stream = runtime.create_stream()?;
        let dma_done_event = runtime.create_event()?;

        tracing::info!(
            max_slots,
            slot_bytes,
            capacity_mib = slab_bytes as f64 / (1024.0 * 1024.0),
            cuda_pinned = is_cuda_pinned,
            streams = OFFLOAD_QOS_STREAMS,
            "initialized /dev/shm-free pinned CpuKvOffloadStore"
        );

        Ok(Self {
            runtime: Arc::clone(runtime),
            slot_bytes,
            max_slots,
            pinned_base_addr,
            is_cuda_pinned,
            transfer_streams: [s0, s1, s2],
            batch_dma: Mutex::new(BatchDmaChannel {
                stream: dma_stream,
                done_event: dma_done_event,
            }),
            next_stream: AtomicUsize::new(0),
            replica_group: None,
            state: Mutex::new(OffloadState {
                pinned_slab,
                slot_bytes,
                disk_tier: None,
                entries: AHashMap::with_capacity(max_slots),
                lru_order: BTreeSet::new(),
                evictable_lru: BTreeSet::new(),
                free_slots: (0..max_slots).collect(),
                spill_buf_pool: Vec::new(),
                tick: 0,
            }),
            gpu_to_cpu_bytes: AtomicU64::new(0),
            cpu_to_gpu_bytes: AtomicU64::new(0),
            saved_blocks_total: AtomicU64::new(0),
            restored_blocks_total: AtomicU64::new(0),
            evicted_blocks_total: AtomicU64::new(0),
            dropped_disk_spills_total: AtomicU64::new(0),
            batch_syncs_total: AtomicU64::new(0),
            batch_dma_ops_total: AtomicU64::new(0),
        })
    }

    /// Attach a `KvReplicaGroup` descriptor for `DCP == 1 && kv_heads < tp` slab deduplication.
    pub fn with_replica_group(mut self, group: KvReplicaGroup) -> Self {
        self.replica_group = Some(group);
        self
    }

    /// Attach a Tier-3 `DiskKvOffloadStore` to spill LRU-evicted CPU blocks onto disk.
    pub fn with_disk_tier(self, disk: Arc<DiskKvOffloadStore>) -> Self {
        self.set_disk_tier(disk);
        self
    }

    /// Set or replace the Tier-3 `DiskKvOffloadStore` at runtime.
    pub fn set_disk_tier(&self, disk: Arc<DiskKvOffloadStore>) {
        self.state.lock().disk_tier = Some(disk);
    }

    /// Return the attached Tier-3 `DiskKvOffloadStore`, if enabled.
    pub fn disk_tier(&self) -> Option<Arc<DiskKvOffloadStore>> {
        self.state.lock().disk_tier.as_ref().map(Arc::clone)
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
        self.pinned_base_addr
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
        let inner = self.state.lock();
        if inner.entries.contains_key(&hash) {
            return true;
        }
        inner
            .disk_tier
            .as_ref()
            .is_some_and(|disk| disk.contains(hash))
    }

    /// Return `true` iff `hash` is stored in the CPU offload slab (with committed bytes)
    /// or spilled into the attached Tier-3 disk arena.
    pub fn is_committed(&self, hash: BlockHash) -> bool {
        let inner = self.state.lock();
        if inner.entries.get(&hash).is_some_and(|r| r.data_ready) {
            return true;
        }
        inner
            .disk_tier
            .as_ref()
            .is_some_and(|disk| disk.contains(hash))
    }

    /// Return the total number of evicted CPU blocks dropped because the Tier-3 disk queue was full.
    pub fn dropped_disk_spills_total(&self) -> u64 {
        self.dropped_disk_spills_total.load(Ordering::Relaxed)
    }

    #[inline]
    fn flush_pending_spill(&self, spill: Option<PendingDiskSpill>) -> bool {
        let Some(s) = spill else {
            return true;
        };
        if s.disk.enqueue_save(s.hash, s.payload) {
            true
        } else {
            self.dropped_disk_spills_total
                .fetch_add(1, Ordering::Relaxed);
            tracing::warn!(
                hash = s.hash,
                "Tier-3 disk spill dropped due to writer queue backpressure"
            );
            false
        }
    }

    /// Return `true` iff `hash` is currently stored (or queued for write) in Tier-3 disk.
    pub fn is_in_disk_tier(&self, hash: BlockHash) -> bool {
        self.state
            .lock()
            .disk_tier
            .as_ref()
            .is_some_and(|disk| disk.contains(hash))
    }

    /// Return `true` iff a persistent mid-prefix fork checkpoint exists in Tier-3 disk for `hash`.
    pub fn has_disk_checkpoint(&self, hash: BlockHash) -> bool {
        self.state
            .lock()
            .disk_tier
            .as_ref()
            .is_some_and(|disk| disk.contains_checkpoint(hash))
    }

    /// Record a mid-prefix fork checkpoint marker in Tier-3 disk when persistent offload is active.
    pub fn record_disk_checkpoint(&self, hash: BlockHash) {
        if let Some(disk) = self.disk_tier() {
            disk.record_checkpoint(hash);
        }
    }

    /// Drain all RAM-resident committed KV blocks not yet present in Tier-3 disk via blocking
    /// sends, wait for all background writes to complete, and atomically persist the Tier-3 index.
    /// Returns the number of blocks enqueued for Tier-3 persistence, or an error if any enqueue,
    /// disk write, or index persistence step failed.
    pub fn flush_all_to_disk(&self) -> Result<usize> {
        let Some(disk) = self.disk_tier() else {
            return Ok(0);
        };
        let errors_before = disk.write_errors_total();
        let hashes: Vec<BlockHash> = {
            let mut inner = self.state.lock();
            let candidates: Vec<BlockHash> = inner
                .entries
                .iter()
                .filter_map(|(&h, rec)| {
                    if rec.data_ready && rec.payload_len > 0 && !disk.contains(h) {
                        Some(h)
                    } else {
                        None
                    }
                })
                .collect();
            for &h in &candidates {
                inner.add_in_flight(h);
            }
            candidates
        };

        let mut flushed = 0usize;
        let mut failed_enqueues = 0usize;
        for hash in hashes {
            let payload = {
                let inner = self.state.lock();
                inner.entries.get(&hash).and_then(|rec| {
                    if !rec.data_ready || rec.payload_len == 0 {
                        return None;
                    }
                    let offset = rec.slot_idx * inner.slot_bytes;
                    let slice = &inner.pinned_slab.as_slice()[offset..offset + rec.payload_len];
                    Some(slice.to_vec())
                })
            };
            if let Some(bytes) = payload {
                if disk.enqueue_save_blocking(hash, bytes) {
                    flushed += 1;
                } else {
                    failed_enqueues += 1;
                }
            }
            self.state.lock().clear_in_flight(hash);
        }
        disk.flush()?;
        let new_write_errors = disk.write_errors_total().saturating_sub(errors_before);
        if failed_enqueues > 0 || new_write_errors > 0 {
            return Err(Sm75Error::Internal(format!(
                "disk KV flush incomplete: flushed={flushed}, failed_enqueues={failed_enqueues}, write_errors={new_write_errors}"
            )));
        }
        Ok(flushed)
    }

    /// Count how many contiguous hashes from the start of `hashes` are committed in RAM or Tier-3 disk.
    /// Uses at most one lock acquisition on `self.state` and one on `disk`.
    pub fn count_committed_prefix(&self, hashes: &[BlockHash]) -> usize {
        if hashes.is_empty() {
            return 0;
        }
        let (ram_prefix, disk_opt) = {
            let inner = self.state.lock();
            let mut count = 0usize;
            for &h in hashes {
                if inner.entries.get(&h).is_some_and(|r| r.data_ready) {
                    count += 1;
                } else {
                    break;
                }
            }
            (count, inner.disk_tier.as_ref().map(Arc::clone))
        };
        if ram_prefix == hashes.len() {
            return ram_prefix;
        }
        if let Some(disk) = disk_opt {
            ram_prefix + disk.count_present_prefix(&hashes[ram_prefix..])
        } else {
            ram_prefix
        }
    }

    /// Promote `hash` from Tier-3 disk directly into a pre-reserved pinned slab slot (`in_flight_refs = 1`)
    /// with zero extra `memcpy` and zero lock held during disk I/O.
    /// Returns `Ok(Some((slot_idx, payload_len, evicted_hash)))` on hit.
    /// When `keep_pinned` is `true`, leaves `in_flight_refs = 1` on the returned slot.
    fn promote_from_disk_direct(
        &self,
        hash: BlockHash,
        disk: &Arc<DiskKvOffloadStore>,
        keep_pinned: bool,
    ) -> Option<(usize, usize, Option<BlockHash>)> {
        let (slot_idx, evicted_hash, pending_spill) = {
            let mut inner = self.state.lock();
            if let Some((existing_slot, existing_len, existing_ready)) = inner.touch_existing(hash)
            {
                if !existing_ready {
                    return None;
                }
                if keep_pinned {
                    inner.add_in_flight(hash);
                }
                return Some((existing_slot, existing_len, None));
            }
            let (slot_idx, evicted_hash, pending_spill) =
                inner.alloc_or_reuse_slot(hash, 0, false, &self.evicted_blocks_total).ok()?;
            inner.add_in_flight(hash);
            (slot_idx, evicted_hash, pending_spill)
        };
        self.flush_pending_spill(pending_spill);

        // SAFETY: While `in_flight_refs == 1 && data_ready == false`, `alloc_or_reuse_slot` never
        // evicts or overwrites `slot_idx`, and readers ignore `!data_ready` entries.
        let off = slot_idx * self.slot_bytes;
        let slot_slice = unsafe {
            std::slice::from_raw_parts_mut(
                (self.pinned_base_addr + off) as *mut u8,
                self.slot_bytes,
            )
        };
        let read_res = disk.read_block_into(hash, slot_slice);

        let mut inner = self.state.lock();
        match read_res {
            Ok(Some(disk_len)) => {
                if let Some(rec) = inner.entries.get_mut(&hash) {
                    rec.payload_len = disk_len;
                    rec.data_ready = true;
                }
                if !keep_pinned {
                    inner.clear_in_flight(hash);
                }
                Some((slot_idx, disk_len, evicted_hash))
            }
            _ => {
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
                None
            }
        }
    }

    /// Release an `in_flight_refs` pin previously acquired via `touch_and_pin_with_evicted`.
    pub fn unpin_slot(&self, hash: BlockHash) {
        self.state.lock().clear_in_flight(hash);
    }

    /// Promote `hash` to MRU (from Tier-3 disk if needed) and pin its CPU slot with `in_flight_refs += 1`
    /// so concurrent GPU evictions cannot evict it before batch H2D restore begins.
    /// Returns `(pinned_ok, evicted_hash)`.
    pub fn touch_and_pin_with_evicted(&self, hash: BlockHash) -> (bool, Option<BlockHash>) {
        let disk = {
            let mut inner = self.state.lock();
            if let Some((_, _, data_ready)) = inner.touch_existing(hash) {
                if !data_ready {
                    return (false, None);
                }
                inner.add_in_flight(hash);
                return (true, None);
            }
            let Some(disk) = inner.disk_tier.as_ref().map(Arc::clone) else {
                return (false, None);
            };
            if !disk.contains(hash) {
                return (false, None);
            }
            disk
        };
        match self.promote_from_disk_direct(hash, &disk, true) {
            Some((_, _, evicted)) => (true, evicted),
            None => (false, None),
        }
    }

    /// Promote `hash` to MRU in O(log N) and return `(hit, evicted_hash)`.
    /// If `hash` was spilled to Tier-3 disk, promotes it directly into a pre-reserved pinned slot.
    pub fn touch_with_evicted(&self, hash: BlockHash) -> (bool, Option<BlockHash>) {
        let disk = {
            let mut inner = self.state.lock();
            if let Some((_, _, data_ready)) = inner.touch_existing(hash) {
                return (data_ready, None);
            }
            let Some(disk) = inner.disk_tier.as_ref().map(Arc::clone) else {
                return (false, None);
            };
            if !disk.contains(hash) {
                return (false, None);
            }
            disk
        };
        match self.promote_from_disk_direct(hash, &disk, false) {
            Some((_, _, evicted)) => (true, evicted),
            None => (false, None),
        }
    }

    /// Promote `hash` to MRU in O(log N) so concurrent GPU eviction does not evict it before restore.
    /// If `hash` was spilled to Tier-3 disk, read it back into a CPU pinned slot.
    pub fn touch(&self, hash: BlockHash) -> bool {
        self.touch_with_evicted(hash).0
    }

    /// Lookup the pinned host slot descriptor for `hash` without mutating byte counters,
    /// returning `(slot_ref, evicted_hash)` when a Tier-3 disk promotion evicts a CPU LRU block.
    pub fn slot_ref_with_evicted(
        &self,
        hash: BlockHash,
    ) -> (Option<CpuOffloadSlotRef>, Option<BlockHash>) {
        let disk = {
            let inner = self.state.lock();
            if let Some(rec) = inner.entries.get(&hash) {
                if !rec.data_ready {
                    return (None, None);
                }
                let stream_idx = rec.slot_idx % OFFLOAD_QOS_STREAMS;
                return (
                    Some(CpuOffloadSlotRef {
                        block_hash: hash,
                        cpu_slot_idx: rec.slot_idx,
                        host_ptr_addr: self.pinned_base_addr + rec.slot_idx * self.slot_bytes,
                        byte_len: rec.payload_len,
                        stream_idx,
                    }),
                    None,
                );
            }
            let Some(disk) = inner.disk_tier.as_ref().map(Arc::clone) else {
                return (None, None);
            };
            if !disk.contains(hash) {
                return (None, None);
            }
            disk
        };
        let Some((slot_idx, payload_len, evicted)) =
            self.promote_from_disk_direct(hash, &disk, false)
        else {
            return (None, None);
        };
        let stream_idx = slot_idx % OFFLOAD_QOS_STREAMS;
        (
            Some(CpuOffloadSlotRef {
                block_hash: hash,
                cpu_slot_idx: slot_idx,
                host_ptr_addr: self.pinned_base_addr + slot_idx * self.slot_bytes,
                byte_len: payload_len,
                stream_idx,
            }),
            evicted,
        )
    }

    /// Lookup the pinned host slot descriptor for `hash` without mutating byte counters.
    /// If `hash` is only in Tier-3 disk, promotes it into a CPU pinned slot first.
    pub fn slot_ref(&self, hash: BlockHash) -> Option<CpuOffloadSlotRef> {
        self.slot_ref_with_evicted(hash).0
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
        let (slot_idx, evicted_hash, pending_spill) = {
            let mut inner = self.state.lock();
            let (slot_idx, evicted_hash, pending_spill) =
                inner.alloc_or_reuse_slot(hash, payload_len, false, &self.evicted_blocks_total)?;
            inner.add_in_flight(hash);
            (slot_idx, evicted_hash, pending_spill)
        };
        self.flush_pending_spill(pending_spill);
        Ok((
            CpuOffloadSlotRef {
                block_hash: hash,
                cpu_slot_idx: slot_idx,
                host_ptr_addr: self.pinned_base_addr + slot_idx * self.slot_bytes,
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
        let should_reclaim = if let Some(rec) = inner.entries.get_mut(&hash) {
            rec.payload_len = copied_bytes;
            rec.data_ready = copied_bytes > 0;
            !rec.data_ready && rec.in_flight_refs == 0
        } else {
            false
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

        let (slot_idx, evicted_hash, pending_spill, off) = {
            let mut inner = self.state.lock();
            let (slot_idx, evicted_hash, pending_spill) =
                inner.alloc_or_reuse_slot(hash, src.len(), true, &self.evicted_blocks_total)?;

            let off = slot_idx * self.slot_bytes;
            inner.pinned_slab.as_mut_slice()[off..off + src.len()].copy_from_slice(src);
            (slot_idx, evicted_hash, pending_spill, off)
        };
        self.flush_pending_spill(pending_spill);
        self.gpu_to_cpu_bytes
            .fetch_add(src.len() as u64, Ordering::Relaxed);
        self.saved_blocks_total.fetch_add(1, Ordering::Relaxed);
        Ok((
            CpuOffloadSlotRef {
                block_hash: hash,
                cpu_slot_idx: slot_idx,
                host_ptr_addr: self.pinned_base_addr + off,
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

        let (slot_idx, evicted_hash, pending_spill, off, first_err) = {
            let mut inner = self.state.lock();
            let (slot_idx, evicted_hash, pending_spill) =
                inner.alloc_or_reuse_slot(hash, total_bytes, false, &self.evicted_blocks_total)?;
            inner.add_in_flight(hash);

            let off = slot_idx * self.slot_bytes;
            let slab = inner.pinned_slab.as_mut_slice();
            let mut err_opt = None;
            if main_bytes > 0 {
                if let Err(e) = self.runtime.memcpy_d2h_async(
                    &mut slab[off..off + main_bytes],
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
                            &mut slab[off + main_bytes..off + total_bytes],
                            idx_src,
                            stream,
                        ) {
                            err_opt = Some(e);
                        }
                    }
                }
            }
            (slot_idx, evicted_hash, pending_spill, off, err_opt)
        };
        self.flush_pending_spill(pending_spill);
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
            } else if let Some(removed) = inner.remove_entry(hash) {
                if !removed.data_ready && removed.in_flight_refs == 0 {
                    inner.free_slots.push_back(removed.slot_idx);
                } else {
                    inner.restore_entry(hash, removed);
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
                host_ptr_addr: self.pinned_base_addr + off,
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
        let (allocated, pending_spills, enqueued_ops, first_err, record_err) = {
            let mut inner = self.state.lock();
            let reusable_capacity = inner.free_slots.len()
                + inner
                    .entries
                    .iter()
                    .filter(|(h, r)| r.in_flight_refs == 0 && !seen.contains(h))
                    .count()
                + items
                    .iter()
                    .filter(|it| inner.entries.get(&it.hash).is_some_and(|r| r.in_flight_refs == 0))
                    .count();
            if reusable_capacity < items.len() {
                return Err(Sm75Error::Internal(format!(
                    "CpuKvOffloadStore insufficient non-in-flight slots ({reusable_capacity} < {})",
                    items.len()
                )));
            }

            let mut allocated: Vec<(BlockHash, usize, usize, Option<BlockHash>, usize)> =
                Vec::with_capacity(items.len());
            let mut pending_spills: Vec<PendingDiskSpill> = Vec::new();
            for (item, &(total_bytes, _)) in items.iter().zip(item_totals.iter()) {
                let (slot_idx, evicted_hash, spill_opt) = inner.alloc_or_reuse_slot(
                    item.hash,
                    total_bytes,
                    false,
                    &self.evicted_blocks_total,
                )?;
                if let Some(s) = spill_opt {
                    pending_spills.push(s);
                }
                inner.add_in_flight(item.hash);
                let off = slot_idx * self.slot_bytes;
                allocated.push((item.hash, slot_idx, total_bytes, evicted_hash, off));
            }

            let mut enqueued_ops = 0usize;
            let mut first_err: Option<Sm75Error> = None;
            {
                let slab = inner.pinned_slab.as_mut_slice();
                for ((item, &(_, idx_len)), &(_, _, total_bytes, _, off)) in items
                    .iter()
                    .zip(item_totals.iter())
                    .zip(allocated.iter())
                {
                    if item.main_bytes > 0 {
                        if let Err(e) = self.runtime.memcpy_d2h_async(
                            &mut slab[off..off + item.main_bytes],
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
                                &mut slab[off + item.main_bytes..off + total_bytes],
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
            }

            let record_err = if enqueued_ops > 0 {
                dma.done_event.record(&dma.stream).err()
            } else {
                None
            };
            (allocated, pending_spills, enqueued_ops, first_err, record_err)
        };
        for spill in pending_spills {
            self.flush_pending_spill(Some(spill));
        }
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
                } else if let Some(removed) = inner.remove_entry(hash) {
                    if !removed.data_ready && removed.in_flight_refs == 0 {
                        inner.free_slots.push_back(removed.slot_idx);
                    } else {
                        inner.restore_entry(hash, removed);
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
        for (hash, slot_idx, total_bytes, evicted_hash, off) in allocated {
            total_bytes_all += total_bytes as u64;
            offloaded.push(KvOffloadBatchEntry {
                slot_ref: CpuOffloadSlotRef {
                    block_hash: hash,
                    cpu_slot_idx: slot_idx,
                    host_ptr_addr: self.pinned_base_addr + off,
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
    /// incrementing `cpu_to_gpu_bytes` yet, returning `(slot_ref, evicted_hash)` when a Tier-3
    /// disk promotion evicts a CPU LRU block.
    pub fn stage_block_bytes_for_restore_with_evicted(
        &self,
        hash: BlockHash,
        dst: &mut [u8],
    ) -> Result<(Option<CpuOffloadSlotRef>, Option<BlockHash>)> {
        let stream_idx = self.next_stream.fetch_add(1, Ordering::Relaxed) % OFFLOAD_QOS_STREAMS;
        let _stream = &self.transfer_streams[stream_idx];

        let mut inner = self.state.lock();
        let Some((slot_idx, payload_len, data_ready)) = inner.touch_existing(hash) else {
            let Some(disk) = inner.disk_tier.as_ref().map(Arc::clone) else {
                return Ok((None, None));
            };
            drop(inner);
            let Some(disk_len) = disk.read_block_into(hash, dst)? else {
                return Ok((None, None));
            };
            let (slot_idx, payload_len, evicted, pending_spill) = {
                let mut inner = self.state.lock();
                if let Some((existing_slot, existing_len, existing_ready)) =
                    inner.touch_existing(hash)
                {
                    if !existing_ready {
                        return Ok((None, None));
                    }
                    (existing_slot, existing_len, None, None)
                } else {
                    let (promoted_slot, evicted, pending_spill) = inner.alloc_or_reuse_slot(
                        hash,
                        disk_len,
                        true,
                        &self.evicted_blocks_total,
                    )?;
                    let off = promoted_slot * self.slot_bytes;
                    inner.pinned_slab.as_mut_slice()[off..off + disk_len]
                        .copy_from_slice(&dst[..disk_len]);
                    (promoted_slot, disk_len, evicted, pending_spill)
                }
            };
            self.flush_pending_spill(pending_spill);
            let off = slot_idx * self.slot_bytes;
            return Ok((
                Some(CpuOffloadSlotRef {
                    block_hash: hash,
                    cpu_slot_idx: slot_idx,
                    host_ptr_addr: self.pinned_base_addr + off,
                    byte_len: payload_len,
                    stream_idx,
                }),
                evicted,
            ));
        };
        if !data_ready {
            return Ok((None, None));
        }
        if dst.len() < payload_len {
            return Err(Sm75Error::InvalidConfig(format!(
                "CpuKvOffloadStore restore dst ({} B) < stored payload ({payload_len} B)",
                dst.len()
            )));
        }
        let off = slot_idx * self.slot_bytes;
        dst[..payload_len].copy_from_slice(&inner.pinned_slab.as_slice()[off..off + payload_len]);
        Ok((
            Some(CpuOffloadSlotRef {
                block_hash: hash,
                cpu_slot_idx: slot_idx,
                host_ptr_addr: self.pinned_base_addr + off,
                byte_len: payload_len,
                stream_idx,
            }),
            None,
        ))
    }

    /// Copy a committed cached block payload from the host-pinned CPU store into `dst` WITHOUT
    /// incrementing `cpu_to_gpu_bytes` yet (callers MUST call `record_staged_restore_committed`
    /// only after target GPU block allocation & H2D write succeed!).
    pub fn stage_block_bytes_for_restore(
        &self,
        hash: BlockHash,
        dst: &mut [u8],
    ) -> Result<Option<CpuOffloadSlotRef>> {
        Ok(self.stage_block_bytes_for_restore_with_evicted(hash, dst)?.0)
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

    /// Async pinned CPU -> GPU H2D restore returning `(slot_ref, evicted_hash)` when a Tier-3
    /// disk promotion evicts a CPU LRU block. Blocking disk I/O runs outside `self.state.lock()`.
    ///
    /// # Safety
    /// `main_gpu_dst` must point to at least `main_bytes` writable GPU bytes, and if
    /// `indexer_gpu_dst` is `Some(p)`, `p` must point to at least `indexer_bytes` writable GPU bytes.
    pub unsafe fn restore_block_to_gpu_segments_async_with_evicted(
        &self,
        hash: BlockHash,
        main_gpu_dst: *mut c_void,
        main_bytes: usize,
        indexer_gpu_dst: Option<*mut c_void>,
        indexer_bytes: usize,
    ) -> Result<(Option<CpuOffloadSlotRef>, Option<BlockHash>)> {
        let stream_idx = self.next_stream.fetch_add(1, Ordering::Relaxed) % OFFLOAD_QOS_STREAMS;
        let stream = &self.transfer_streams[stream_idx];

        let mut evicted_from_disk_promotion: Option<BlockHash> = None;
        let disk_to_promote = {
            let mut inner = self.state.lock();
            if inner.touch_existing(hash).is_some() {
                None
            } else {
                match inner.disk_tier.as_ref().map(Arc::clone) {
                    Some(disk) if disk.contains(hash) => Some(disk),
                    _ => return Ok((None, None)),
                }
            }
        };
        if let Some(disk) = disk_to_promote {
            let Some((_, _, evicted)) = self.promote_from_disk_direct(hash, &disk, false) else {
                return Ok((None, None));
            };
            evicted_from_disk_promotion = evicted;
        }

        let (slot_idx, off, total_copied, first_err) = {
            let mut inner = self.state.lock();
            let Some((slot_idx, payload_len, data_ready)) = inner.touch_existing(hash) else {
                return Ok((None, evicted_from_disk_promotion));
            };
            if !data_ready {
                return Ok((None, evicted_from_disk_promotion));
            }
            inner.add_in_flight(hash);

            let main_copy = main_bytes.min(payload_len);
            let idx_copy = if indexer_gpu_dst.is_some() {
                indexer_bytes.min(payload_len.saturating_sub(main_copy))
            } else {
                0
            };
            let total_copied = main_copy + idx_copy;

            let off = slot_idx * self.slot_bytes;
            let slab = inner.pinned_slab.as_slice();
            let mut err_opt = None;
            if main_copy > 0 {
                if let Err(e) = self.runtime.memcpy_h2d_async(
                    main_gpu_dst,
                    &slab[off..off + main_copy],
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
                            &slab[off + main_copy..off + total_copied],
                            stream,
                        ) {
                            err_opt = Some(e);
                        }
                    }
                }
            }
            (slot_idx, off, total_copied, err_opt)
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
        Ok((
            Some(CpuOffloadSlotRef {
                block_hash: hash,
                cpu_slot_idx: slot_idx,
                host_ptr_addr: self.pinned_base_addr + off,
                byte_len: total_copied,
                stream_idx,
            }),
            evicted_from_disk_promotion,
        ))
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
        Ok(self
            .restore_block_to_gpu_segments_async_with_evicted(
                hash,
                main_gpu_dst,
                main_bytes,
                indexer_gpu_dst,
                indexer_bytes,
            )?
            .0)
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
        self.restore_blocks_batch_with_evicted(items)
            .map(|(res, _)| res)
    }

    /// Restore a batch of KV blocks and return any CPU hashes evicted during disk promotion.
    ///
    /// # Safety
    /// Callers must ensure all GPU pointers in `items` remain valid and exclusively owned
    /// for at least the specified byte length until this call returns.
    pub unsafe fn restore_blocks_batch_with_evicted(
        &self,
        items: &[KvRestoreBatchItem],
    ) -> Result<(BatchDmaResult, Vec<BlockHash>)> {
        if items.is_empty() {
            return Ok((BatchDmaResult::default(), Vec::new()));
        }

        // Pre-promote any RAM misses from Tier-3 disk outside `self.state.lock()` and pin them.
        let disk_opt = self.state.lock().disk_tier.as_ref().map(Arc::clone);
        let mut disk_pinned: Vec<BlockHash> = Vec::new();
        let mut disk_evicted: Vec<BlockHash> = Vec::new();
        if let Some(ref disk) = disk_opt {
            for item in items {
                let need_disk = {
                    let inner = self.state.lock();
                    !inner.entries.contains_key(&item.hash)
                };
                if need_disk && disk.contains(item.hash) {
                    if let Some((_, _, evicted)) =
                        self.promote_from_disk_direct(item.hash, disk, true)
                    {
                        disk_pinned.push(item.hash);
                        if let Some(ev) = evicted {
                            disk_evicted.push(ev);
                        }
                    }
                }
            }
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
                let off = slot_idx * self.slot_bytes;
                planned.push(Some((item.hash, slot_idx, off, main_copy, idx_copy, main_copy + idx_copy)));
            }

            let mut enqueued_ops = 0usize;
            let mut first_err: Option<Sm75Error> = None;
            {
                let slab = inner.pinned_slab.as_slice();
                for (item, entry_opt) in items.iter().zip(planned.iter()) {
                    let Some(&(_, _, off, main_copy, idx_copy, total_copied)) = entry_opt.as_ref()
                    else {
                        continue;
                    };
                    if main_copy > 0 {
                        if let Err(e) = self.runtime.memcpy_h2d_async(
                            item.main_gpu_ptr,
                            &slab[off..off + main_copy],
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
                                &slab[off + main_copy..off + total_copied],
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
            for h in disk_pinned {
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
                Some((hash, slot_idx, off, _, _, total_copied)) => {
                    total_bytes_all += total_copied as u64;
                    completed_ops += 1;
                    restored.push(Some(CpuOffloadSlotRef {
                        block_hash: hash,
                        cpu_slot_idx: slot_idx,
                        host_ptr_addr: self.pinned_base_addr + off,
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

        Ok((
            BatchDmaResult {
                completed_ops,
                total_bytes: total_bytes_all,
                event_syncs: u64::from(enqueued_ops > 0),
                offloaded: Vec::new(),
                restored,
            },
            disk_evicted,
        ))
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
