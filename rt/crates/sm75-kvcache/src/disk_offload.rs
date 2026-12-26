//! Tier-3 Disk KV Offload Store (`DiskKvOffloadStore`) backed by a fixed-quota
//! slot arena file with O(log N) LRU eviction and a bounded async writer thread.
//!
//! Cold blocks evicted from `CpuKvOffloadStore` are queued for background write
//! (`pwrite`), keeping the pending payload readable immediately so rapid
//! evict-then-restore transitions never race with disk I/O.

use crate::radix::BlockHash;
use ahash::AHashMap;
use parking_lot::Mutex;
use sm75_core::{Result, Sm75Error};
use std::collections::{BTreeSet, VecDeque};
use std::fs::{self, File, OpenOptions};
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{self, SyncSender, TrySendError};
use std::sync::Arc;
use std::thread::{self, JoinHandle};

const PAGE_ALIGN_BYTES: usize = 4096;
const DEFAULT_WRITER_QUEUE_CAP: usize = 64;
const ARENA_FILE_NAME: &str = "kv_tier3_arena.bin";

#[inline]
fn align_up(value: usize, align: usize) -> usize {
    if align == 0 {
        return value;
    }
    let rem = value % align;
    if rem == 0 {
        value
    } else {
        value + (align - rem)
    }
}

#[derive(Debug, Clone, Default)]
pub struct DiskOffloadStats {
    pub dir: PathBuf,
    pub capacity_bytes: u64,
    pub slot_bytes: usize,
    pub aligned_slot_bytes: usize,
    pub max_slots: usize,
    pub stored_blocks: usize,
    pub pending_blocks: usize,
    pub written_bytes: u64,
    pub read_bytes: u64,
    pub saved_blocks_total: u64,
    pub restored_blocks_total: u64,
    pub evicted_blocks_total: u64,
    pub dropped_blocks_total: u64,
}

#[derive(Debug, Clone, Copy)]
struct DiskSlotRecord {
    slot_idx: usize,
    payload_len: usize,
    last_tick: u64,
}

struct DiskIndexState {
    entries: AHashMap<BlockHash, DiskSlotRecord>,
    pending: AHashMap<BlockHash, Arc<Vec<u8>>>,
    lru_order: BTreeSet<(u64, BlockHash)>,
    free_slots: VecDeque<usize>,
    tick: u64,
}

impl DiskIndexState {
    fn new(max_slots: usize) -> Self {
        Self {
            entries: AHashMap::with_capacity(max_slots.min(4096)),
            pending: AHashMap::with_capacity(DEFAULT_WRITER_QUEUE_CAP),
            lru_order: BTreeSet::new(),
            free_slots: (0..max_slots).collect(),
            tick: 0,
        }
    }

    fn alloc_or_reuse_slot(
        &mut self,
        hash: BlockHash,
        payload_len: usize,
        evicted_total: &AtomicU64,
    ) -> Result<usize> {
        self.tick += 1;
        let now = self.tick;

        if let Some(existing) = self.entries.get_mut(&hash) {
            let old_tick = existing.last_tick;
            self.lru_order.remove(&(old_tick, hash));
            existing.payload_len = payload_len;
            existing.last_tick = now;
            self.lru_order.insert((now, hash));
            return Ok(existing.slot_idx);
        }

        if let Some(free) = self.free_slots.pop_front() {
            self.entries.insert(
                hash,
                DiskSlotRecord {
                    slot_idx: free,
                    payload_len,
                    last_tick: now,
                },
            );
            self.lru_order.insert((now, hash));
            return Ok(free);
        }

        let (old_tick, lru_hash) = self
            .lru_order
            .iter()
            .next()
            .copied()
            .ok_or_else(|| Sm75Error::Internal("DiskKvOffloadStore LRU empty".to_string()))?;
        self.lru_order.remove(&(old_tick, lru_hash));
        let removed = self
            .entries
            .remove(&lru_hash)
            .ok_or_else(|| Sm75Error::Internal("DiskKvOffloadStore LRU desync".to_string()))?;
        evicted_total.fetch_add(1, Ordering::Relaxed);
        self.entries.insert(
            hash,
            DiskSlotRecord {
                slot_idx: removed.slot_idx,
                payload_len,
                last_tick: now,
            },
        );
        self.lru_order.insert((now, hash));
        Ok(removed.slot_idx)
    }

    fn touch_existing(&mut self, hash: BlockHash) -> Option<(usize, usize)> {
        self.tick += 1;
        let now = self.tick;
        let rec = self.entries.get_mut(&hash)?;
        let old_tick = rec.last_tick;
        self.lru_order.remove(&(old_tick, hash));
        rec.last_tick = now;
        self.lru_order.insert((now, hash));
        Some((rec.slot_idx, rec.payload_len))
    }
}

struct WriteJob {
    hash: BlockHash,
    payload: Arc<Vec<u8>>,
}

struct DiskCounters {
    written_bytes: AtomicU64,
    read_bytes: AtomicU64,
    saved_blocks_total: AtomicU64,
    restored_blocks_total: AtomicU64,
    evicted_blocks_total: AtomicU64,
    dropped_blocks_total: AtomicU64,
}

impl DiskCounters {
    fn new() -> Self {
        Self {
            written_bytes: AtomicU64::new(0),
            read_bytes: AtomicU64::new(0),
            saved_blocks_total: AtomicU64::new(0),
            restored_blocks_total: AtomicU64::new(0),
            evicted_blocks_total: AtomicU64::new(0),
            dropped_blocks_total: AtomicU64::new(0),
        }
    }
}

/// Fixed-quota Tier-3 disk KV cache store backed by a single slot arena file.
pub struct DiskKvOffloadStore {
    dir: PathBuf,
    arena_path: PathBuf,
    arena_file: Arc<File>,
    slot_bytes: usize,
    aligned_slot_bytes: usize,
    max_slots: usize,
    state: Arc<Mutex<DiskIndexState>>,
    counters: Arc<DiskCounters>,
    writer_tx: Mutex<Option<SyncSender<WriteJob>>>,
    writer_handle: Mutex<Option<JoinHandle<()>>>,
}

impl std::fmt::Debug for DiskKvOffloadStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DiskKvOffloadStore")
            .field("dir", &self.dir)
            .field("slot_bytes", &self.slot_bytes)
            .field("aligned_slot_bytes", &self.aligned_slot_bytes)
            .field("max_slots", &self.max_slots)
            .field("written_bytes", &self.counters.written_bytes.load(Ordering::Relaxed))
            .field("read_bytes", &self.counters.read_bytes.load(Ordering::Relaxed))
            .finish()
    }
}

impl DiskKvOffloadStore {
    /// Open or create a fixed-quota Tier-3 disk KV arena inside `dir`.
    pub fn new(dir: impl Into<PathBuf>, capacity_bytes: u64, slot_bytes: usize) -> Result<Self> {
        if slot_bytes == 0 {
            return Err(Sm75Error::InvalidConfig(
                "DiskKvOffloadStore slot_bytes must be > 0".to_string(),
            ));
        }
        let dir = dir.into();
        fs::create_dir_all(&dir).map_err(|e| {
            Sm75Error::Io(std::io::Error::new(
                e.kind(),
                format!(
                    "DiskKvOffloadStore failed to create directory '{}': {e}",
                    dir.display()
                ),
            ))
        })?;

        let aligned_slot_bytes = align_up(slot_bytes, PAGE_ALIGN_BYTES);
        let max_slots = (capacity_bytes / aligned_slot_bytes as u64) as usize;
        if max_slots == 0 {
            return Err(Sm75Error::InvalidConfig(format!(
                "DiskKvOffloadStore capacity ({capacity_bytes} B) smaller than one aligned slot ({aligned_slot_bytes} B)"
            )));
        }

        let arena_path = dir.join(ARENA_FILE_NAME);
        let arena_file = OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .truncate(true)
            .open(&arena_path)
            .map_err(|e| {
                Sm75Error::Io(std::io::Error::new(
                    e.kind(),
                    format!(
                        "DiskKvOffloadStore failed to open arena '{}': {e}",
                        arena_path.display()
                    ),
                ))
            })?;
        let arena_file = Arc::new(arena_file);
        let state = Arc::new(Mutex::new(DiskIndexState::new(max_slots)));
        let counters = Arc::new(DiskCounters::new());

        let (tx, rx) = mpsc::sync_channel::<WriteJob>(DEFAULT_WRITER_QUEUE_CAP);
        let worker_file = Arc::clone(&arena_file);
        let worker_state = Arc::clone(&state);
        let worker_counters = Arc::clone(&counters);
        let handle = thread::Builder::new()
            .name("sm75-disk-kv".to_string())
            .spawn(move || {
                while let Ok(job) = rx.recv() {
                    let payload_len = job.payload.len();
                    let slot_idx = {
                        let mut st = worker_state.lock();
                        match st.alloc_or_reuse_slot(
                            job.hash,
                            payload_len,
                            &worker_counters.evicted_blocks_total,
                        ) {
                            Ok(idx) => idx,
                            Err(err) => {
                                tracing::warn!(hash = job.hash, error = %err, "disk KV slot alloc failed");
                                st.pending.remove(&job.hash);
                                continue;
                            }
                        }
                    };
                    let offset = (slot_idx as u64) * (aligned_slot_bytes as u64);
                    match worker_file.write_all_at(job.payload.as_slice(), offset) {
                        Ok(()) => {
                            worker_counters
                                .written_bytes
                                .fetch_add(payload_len as u64, Ordering::Relaxed);
                            worker_counters
                                .saved_blocks_total
                                .fetch_add(1, Ordering::Relaxed);
                        }
                        Err(err) => {
                            tracing::warn!(
                                hash = job.hash,
                                slot_idx,
                                offset,
                                payload_len,
                                error = %err,
                                "disk KV pwrite failed"
                            );
                            let mut st = worker_state.lock();
                            if let Some(removed) = st.entries.remove(&job.hash) {
                                st.lru_order.remove(&(removed.last_tick, job.hash));
                                st.free_slots.push_back(removed.slot_idx);
                            }
                        }
                    }
                    worker_state.lock().pending.remove(&job.hash);
                }
            })
            .map_err(|e| {
                Sm75Error::Io(std::io::Error::new(
                    e.kind(),
                    format!("DiskKvOffloadStore failed to spawn writer thread: {e}"),
                ))
            })?;

        tracing::info!(
            dir = %dir.display(),
            arena = %arena_path.display(),
            capacity_mib = (max_slots as u64 * aligned_slot_bytes as u64) / (1024 * 1024),
            slot_bytes,
            aligned_slot_bytes,
            max_slots,
            "initialized Tier-3 DiskKvOffloadStore (slot arena)"
        );

        Ok(Self {
            dir,
            arena_path,
            arena_file,
            slot_bytes,
            aligned_slot_bytes,
            max_slots,
            state,
            counters,
            writer_tx: Mutex::new(Some(tx)),
            writer_handle: Mutex::new(Some(handle)),
        })
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }

    pub fn slot_bytes(&self) -> usize {
        self.slot_bytes
    }

    pub fn max_slots(&self) -> usize {
        self.max_slots
    }

    pub fn contains(&self, hash: BlockHash) -> bool {
        let st = self.state.lock();
        st.pending.contains_key(&hash) || st.entries.contains_key(&hash)
    }

    /// Enqueue an evicted CPU KV block payload for background write to disk.
    /// Returns `true` when accepted into the queue, `false` when dropped due to backpressure.
    pub fn enqueue_save(&self, hash: BlockHash, bytes: Vec<u8>) -> bool {
        if bytes.is_empty() || bytes.len() > self.slot_bytes {
            return false;
        }
        let payload = Arc::new(bytes);
        {
            let mut st = self.state.lock();
            st.pending.insert(hash, Arc::clone(&payload));
        }
        let tx_guard = self.writer_tx.lock();
        let Some(ref tx) = *tx_guard else {
            self.state.lock().pending.remove(&hash);
            return false;
        };
        match tx.try_send(WriteJob { hash, payload }) {
            Ok(()) => true,
            Err(TrySendError::Full(_)) | Err(TrySendError::Disconnected(_)) => {
                self.state.lock().pending.remove(&hash);
                self.counters
                    .dropped_blocks_total
                    .fetch_add(1, Ordering::Relaxed);
                false
            }
        }
    }

    /// Read a block back from pending memory or the disk arena into `dst`.
    /// Returns `Some(byte_len)` on hit.
    pub fn read_block_into(&self, hash: BlockHash, dst: &mut [u8]) -> Result<Option<usize>> {
        let (pending_hit, disk_hit) = {
            let mut st = self.state.lock();
            if let Some(buf) = st.pending.get(&hash) {
                (Some(Arc::clone(buf)), None)
            } else {
                (None, st.touch_existing(hash))
            }
        };

        if let Some(buf) = pending_hit {
            if dst.len() < buf.len() {
                return Err(Sm75Error::InvalidConfig(format!(
                    "DiskKvOffloadStore dst ({}) < pending payload ({})",
                    dst.len(),
                    buf.len()
                )));
            }
            dst[..buf.len()].copy_from_slice(&buf);
            self.counters
                .read_bytes
                .fetch_add(buf.len() as u64, Ordering::Relaxed);
            self.counters
                .restored_blocks_total
                .fetch_add(1, Ordering::Relaxed);
            return Ok(Some(buf.len()));
        }

        let Some((slot_idx, payload_len)) = disk_hit else {
            return Ok(None);
        };
        if dst.len() < payload_len {
            return Err(Sm75Error::InvalidConfig(format!(
                "DiskKvOffloadStore dst ({}) < disk payload ({payload_len})",
                dst.len()
            )));
        }
        let offset = (slot_idx as u64) * (self.aligned_slot_bytes as u64);
        self.arena_file
            .read_exact_at(&mut dst[..payload_len], offset)
            .map_err(|e| {
                Sm75Error::Io(std::io::Error::new(
                    e.kind(),
                    format!(
                        "DiskKvOffloadStore pread failed for hash {hash} at slot {slot_idx}: {e}"
                    ),
                ))
            })?;
        self.counters
            .read_bytes
            .fetch_add(payload_len as u64, Ordering::Relaxed);
        self.counters
            .restored_blocks_total
            .fetch_add(1, Ordering::Relaxed);
        Ok(Some(payload_len))
    }

    /// Block until all currently queued background writes have finished.
    pub fn flush(&self) {
        while !self.state.lock().pending.is_empty() {
            thread::yield_now();
        }
    }

    pub fn stats(&self) -> DiskOffloadStats {
        let st = self.state.lock();
        DiskOffloadStats {
            dir: self.dir.clone(),
            capacity_bytes: (self.max_slots as u64) * (self.aligned_slot_bytes as u64),
            slot_bytes: self.slot_bytes,
            aligned_slot_bytes: self.aligned_slot_bytes,
            max_slots: self.max_slots,
            stored_blocks: st.entries.len(),
            pending_blocks: st.pending.len(),
            written_bytes: self.counters.written_bytes.load(Ordering::Relaxed),
            read_bytes: self.counters.read_bytes.load(Ordering::Relaxed),
            saved_blocks_total: self.counters.saved_blocks_total.load(Ordering::Relaxed),
            restored_blocks_total: self.counters.restored_blocks_total.load(Ordering::Relaxed),
            evicted_blocks_total: self.counters.evicted_blocks_total.load(Ordering::Relaxed),
            dropped_blocks_total: self.counters.dropped_blocks_total.load(Ordering::Relaxed),
        }
    }
}

impl Drop for DiskKvOffloadStore {
    fn drop(&mut self) {
        drop(self.writer_tx.lock().take());
        if let Some(handle) = self.writer_handle.lock().take() {
            let _ = handle.join();
        }
        let _ = fs::remove_file(&self.arena_path);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::offload::CpuKvOffloadStore;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn unique_temp_dir(label: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        std::env::temp_dir().join(format!("sm75-disk-kv-{label}-{nanos}"))
    }

    #[test]
    fn disk_arena_save_flush_read_and_lru_eviction() {
        let dir = unique_temp_dir("lru");
        // Slot size 512 aligns up to 4096 B; capacity 8192 B gives exactly 2 slots.
        let store = DiskKvOffloadStore::new(&dir, 8192, 512).unwrap();
        assert_eq!(store.max_slots(), 2);

        let b1 = vec![0x11u8; 512];
        let b2 = vec![0x22u8; 512];
        let b3 = vec![0x33u8; 512];
        assert!(store.enqueue_save(1, b1.clone()));
        assert!(store.enqueue_save(2, b2.clone()));
        store.flush();
        assert!(store.contains(1));
        assert!(store.contains(2));

        // Touch block 1 so block 2 becomes LRU.
        let mut out = vec![0u8; 512];
        assert_eq!(store.read_block_into(1, &mut out).unwrap(), Some(512));
        assert_eq!(out, b1);

        assert!(store.enqueue_save(3, b3.clone()));
        store.flush();

        assert!(store.contains(1));
        assert!(!store.contains(2));
        assert!(store.contains(3));
        assert_eq!(store.read_block_into(3, &mut out).unwrap(), Some(512));
        assert_eq!(out, b3);
        assert_eq!(store.stats().evicted_blocks_total, 1);

        drop(store);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn cpu_offload_spills_evicted_block_to_disk_and_restores() {
        let dir = unique_temp_dir("spill");
        let disk = Arc::new(DiskKvOffloadStore::new(&dir, 16384, 1024).unwrap());
        let cpu = CpuKvOffloadStore::new_mock_cpu(2048, 1024)
            .unwrap()
            .with_disk_tier(Arc::clone(&disk));

        let b1 = vec![0xAAu8; 1024];
        let b2 = vec![0xBBu8; 1024];
        let b3 = vec![0xCCu8; 1024];

        cpu.save_block_bytes(10, &b1).unwrap();
        cpu.save_block_bytes(20, &b2).unwrap();
        // Saving block 30 evicts block 10 from CPU RAM into Tier-3 disk arena.
        let evicted = cpu.save_block_bytes(30, &b3).unwrap();
        assert_eq!(evicted, Some(10));
        assert!(cpu.contains(10));
        assert!(cpu.is_committed(10));

        disk.flush();

        let mut restored = vec![0u8; 1024];
        let slot_ref = cpu
            .stage_block_bytes_for_restore(10, &mut restored)
            .unwrap()
            .expect("evicted block must restore from Tier-3 disk");
        assert_eq!(slot_ref.byte_len, 1024);
        assert_eq!(restored, b1);

        drop(cpu);
        drop(disk);
        let _ = fs::remove_dir_all(&dir);
    }
}
