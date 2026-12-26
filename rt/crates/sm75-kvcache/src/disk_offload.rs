//! Tier-3 Disk KV Offload Store (`DiskKvOffloadStore`) backed by a fixed-quota
//! slot arena file with O(log N) LRU eviction, optional cross-restart index
//! persistence (`kv_tier3_index.bin`) with CRC32 payload integrity checks,
//! namespace isolation, and persistent mid-prefix fork checkpoint storage.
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
use std::io::Write;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{self, SyncSender, TrySendError};
use std::sync::Arc;
use std::thread::{self, JoinHandle};

const PAGE_ALIGN_BYTES: usize = 4096;
const DEFAULT_WRITER_QUEUE_CAP: usize = 64;
const ARENA_FILE_NAME: &str = "kv_tier3_arena.bin";
const INDEX_FILE_NAME: &str = "kv_tier3_index.bin";
const INDEX_TMP_FILE_NAME: &str = "kv_tier3_index.bin.tmp";
const INDEX_MAGIC: &[u8; 8] = b"SM75KVI1";
const INDEX_VERSION: u32 = 1;
const INDEX_HEADER_BYTES: usize = 8 + 4 + 8 * 6;
const INDEX_ENTRY_BYTES: usize = 8 + 8 + 8 + 8 + 4;
const CHECKPOINT_DIR_NAME: &str = "checkpoints";
const CKPT_MAGIC: &[u8; 8] = b"SM75CKP1";
const CKPT_HEADER_BYTES: usize = 8 + 8 + 4 + 4;
const AUTO_INDEX_FLUSH_INTERVAL: u64 = 128;

/// Standard IEEE CRC32 (table-free compact loop? Use const table for speed).
const fn make_crc32_table() -> [u32; 256] {
    let mut table = [0u32; 256];
    let mut i = 0;
    while i < 256 {
        let mut c = i as u32;
        let mut j = 0;
        while j < 8 {
            if c & 1 != 0 {
                c = 0xEDB8_8320 ^ (c >> 1);
            } else {
                c >>= 1;
            }
            j += 1;
        }
        table[i] = c;
        i += 1;
    }
    table
}

const CRC32_TABLE: [u32; 256] = make_crc32_table();

#[inline]
pub fn crc32_ieee(data: &[u8]) -> u32 {
    let mut crc: u32 = 0xFFFF_FFFF;
    for &b in data {
        let idx = ((crc ^ (b as u32)) & 0xFF) as usize;
        crc = CRC32_TABLE[idx] ^ (crc >> 8);
    }
    !crc
}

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
    pub corrupt_blocks_total: u64,
    pub recovered_blocks_on_open: usize,
    pub persistent: bool,
    pub namespace_hash: u64,
}

#[derive(Debug, Clone, Copy)]
struct DiskSlotRecord {
    slot_idx: usize,
    payload_len: usize,
    last_tick: u64,
    crc32: u32,
}

struct DiskIndexState {
    entries: AHashMap<BlockHash, DiskSlotRecord>,
    pending: AHashMap<BlockHash, (u64, Arc<Vec<u8>>)>,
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
        crc32: u32,
        evicted_total: &AtomicU64,
    ) -> Result<usize> {
        self.tick += 1;
        let now = self.tick;

        if let Some(existing) = self.entries.get_mut(&hash) {
            let old_tick = existing.last_tick;
            self.lru_order.remove(&(old_tick, hash));
            existing.payload_len = payload_len;
            existing.last_tick = now;
            existing.crc32 = crc32;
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
                    crc32,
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
                crc32,
            },
        );
        self.lru_order.insert((now, hash));
        Ok(removed.slot_idx)
    }

    fn touch_existing(&mut self, hash: BlockHash) -> Option<(usize, usize, u32)> {
        self.tick += 1;
        let now = self.tick;
        let rec = self.entries.get_mut(&hash)?;
        let old_tick = rec.last_tick;
        self.lru_order.remove(&(old_tick, hash));
        rec.last_tick = now;
        self.lru_order.insert((now, hash));
        Some((rec.slot_idx, rec.payload_len, rec.crc32))
    }

    fn serialize_index(
        &self,
        namespace_hash: u64,
        slot_bytes: usize,
        aligned_slot_bytes: usize,
        max_slots: usize,
    ) -> Vec<u8> {
        let mut out = Vec::with_capacity(
            INDEX_HEADER_BYTES + self.entries.len().saturating_mul(INDEX_ENTRY_BYTES) + 4,
        );
        out.extend_from_slice(INDEX_MAGIC);
        out.extend_from_slice(&INDEX_VERSION.to_le_bytes());
        out.extend_from_slice(&namespace_hash.to_le_bytes());
        out.extend_from_slice(&(slot_bytes as u64).to_le_bytes());
        out.extend_from_slice(&(aligned_slot_bytes as u64).to_le_bytes());
        out.extend_from_slice(&(max_slots as u64).to_le_bytes());
        out.extend_from_slice(&self.tick.to_le_bytes());
        out.extend_from_slice(&(self.entries.len() as u64).to_le_bytes());
        for (&hash, rec) in &self.entries {
            out.extend_from_slice(&hash.to_le_bytes());
            out.extend_from_slice(&(rec.slot_idx as u64).to_le_bytes());
            out.extend_from_slice(&(rec.payload_len as u64).to_le_bytes());
            out.extend_from_slice(&rec.last_tick.to_le_bytes());
            out.extend_from_slice(&rec.crc32.to_le_bytes());
        }
        let trailer_crc = crc32_ieee(&out);
        out.extend_from_slice(&trailer_crc.to_le_bytes());
        out
    }

    fn load_from_index_bytes(
        bytes: &[u8],
        expected_namespace: u64,
        expected_slot_bytes: usize,
        expected_aligned_slot_bytes: usize,
        expected_max_slots: usize,
        arena_len: u64,
    ) -> Option<Self> {
        if bytes.len() < INDEX_HEADER_BYTES + 4 || &bytes[0..8] != INDEX_MAGIC {
            return None;
        }
        let body_len = bytes.len() - 4;
        let stored_crc = u32::from_le_bytes(bytes[body_len..].try_into().ok()?);
        let body = &bytes[..body_len];
        if crc32_ieee(body) != stored_crc {
            return None;
        }
        let version = u32::from_le_bytes(body[8..12].try_into().ok()?);
        let ns = u64::from_le_bytes(body[12..20].try_into().ok()?);
        let slot_b = u64::from_le_bytes(body[20..28].try_into().ok()?) as usize;
        let aligned_b = u64::from_le_bytes(body[28..36].try_into().ok()?) as usize;
        let max_slots = u64::from_le_bytes(body[36..44].try_into().ok()?) as usize;
        let tick = u64::from_le_bytes(body[44..52].try_into().ok()?);
        let entry_count = u64::from_le_bytes(body[52..60].try_into().ok()?) as usize;

        if version != INDEX_VERSION
            || ns != expected_namespace
            || slot_b != expected_slot_bytes
            || aligned_b != expected_aligned_slot_bytes
            || max_slots != expected_max_slots
        {
            return None;
        }
        let expected_len = INDEX_HEADER_BYTES.checked_add(entry_count.checked_mul(INDEX_ENTRY_BYTES)?)?;
        if body.len() != expected_len {
            return None;
        }

        let mut used = vec![false; max_slots];
        let mut entries = AHashMap::with_capacity(entry_count);
        let mut lru_order = BTreeSet::new();
        let mut cursor = INDEX_HEADER_BYTES;
        for _ in 0..entry_count {
            let hash = u64::from_le_bytes(body[cursor..cursor + 8].try_into().ok()?);
            let slot_idx = u64::from_le_bytes(body[cursor + 8..cursor + 16].try_into().ok()?) as usize;
            let payload_len = u64::from_le_bytes(body[cursor + 16..cursor + 24].try_into().ok()?) as usize;
            let last_tick = u64::from_le_bytes(body[cursor + 24..cursor + 32].try_into().ok()?);
            let crc32 = u32::from_le_bytes(body[cursor + 32..cursor + 36].try_into().ok()?);
            cursor += INDEX_ENTRY_BYTES;

            if slot_idx >= max_slots || used[slot_idx] || payload_len == 0 || payload_len > slot_b {
                continue;
            }
            let end = (slot_idx as u64)
                .checked_mul(aligned_b as u64)?
                .checked_add(payload_len as u64)?;
            if end > arena_len {
                continue;
            }
            used[slot_idx] = true;
            entries.insert(
                hash,
                DiskSlotRecord {
                    slot_idx,
                    payload_len,
                    last_tick,
                    crc32,
                },
            );
            lru_order.insert((last_tick, hash));
        }

        let mut free_slots = VecDeque::with_capacity(max_slots.saturating_sub(entries.len()));
        for (idx, is_used) in used.into_iter().enumerate() {
            if !is_used {
                free_slots.push_back(idx);
            }
        }
        Some(Self {
            entries,
            pending: AHashMap::with_capacity(DEFAULT_WRITER_QUEUE_CAP),
            lru_order,
            free_slots,
            tick,
        })
    }
}

struct WriteJob {
    hash: BlockHash,
    generation: u64,
    payload: Arc<Vec<u8>>,
}

struct DiskCounters {
    written_bytes: AtomicU64,
    read_bytes: AtomicU64,
    saved_blocks_total: AtomicU64,
    restored_blocks_total: AtomicU64,
    evicted_blocks_total: AtomicU64,
    dropped_blocks_total: AtomicU64,
    corrupt_blocks_total: AtomicU64,
    dirty_since_index_save: AtomicU64,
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
            corrupt_blocks_total: AtomicU64::new(0),
            dirty_since_index_save: AtomicU64::new(0),
        }
    }
}

fn write_index_atomic(
    index_path: &Path,
    tmp_path: &Path,
    bytes: &[u8],
) -> std::io::Result<()> {
    let mut f = File::create(tmp_path)?;
    f.write_all(bytes)?;
    f.sync_data()?;
    fs::rename(tmp_path, index_path)?;
    Ok(())
}

/// Fixed-quota Tier-3 disk KV cache store backed by a single slot arena file.
pub struct DiskKvOffloadStore {
    dir: PathBuf,
    arena_path: PathBuf,
    index_path: PathBuf,
    index_tmp_path: PathBuf,
    checkpoint_dir: PathBuf,
    arena_file: Arc<File>,
    slot_bytes: usize,
    aligned_slot_bytes: usize,
    max_slots: usize,
    persistent: bool,
    namespace_hash: u64,
    recovered_blocks_on_open: usize,
    index_dirty: Arc<AtomicBool>,
    next_gen: AtomicU64,
    flush_notify: Arc<(std::sync::Mutex<()>, std::sync::Condvar)>,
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
            .field("persistent", &self.persistent)
            .field("namespace_hash", &self.namespace_hash)
            .field("recovered_blocks_on_open", &self.recovered_blocks_on_open)
            .field("written_bytes", &self.counters.written_bytes.load(Ordering::Relaxed))
            .field("read_bytes", &self.counters.read_bytes.load(Ordering::Relaxed))
            .finish()
    }
}

impl DiskKvOffloadStore {
    /// Open or create a transient (non-persistent) Tier-3 disk KV arena inside `dir`.
    pub fn new(dir: impl Into<PathBuf>, capacity_bytes: u64, slot_bytes: usize) -> Result<Self> {
        Self::open_inner(dir.into(), capacity_bytes, slot_bytes, false, 0)
    }

    /// Open or create a persistent Tier-3 disk KV arena inside `dir`, scoped by `namespace_hash`.
    /// Existing valid slots are recovered across restarts; mismatched namespaces reset cleanly.
    pub fn open_persistent(
        dir: impl Into<PathBuf>,
        capacity_bytes: u64,
        slot_bytes: usize,
        namespace_hash: u64,
    ) -> Result<Self> {
        Self::open_inner(dir.into(), capacity_bytes, slot_bytes, true, namespace_hash)
    }

    fn open_inner(
        dir: PathBuf,
        capacity_bytes: u64,
        slot_bytes: usize,
        persistent: bool,
        namespace_hash: u64,
    ) -> Result<Self> {
        if slot_bytes == 0 {
            return Err(Sm75Error::InvalidConfig(
                "DiskKvOffloadStore slot_bytes must be > 0".to_string(),
            ));
        }
        fs::create_dir_all(&dir).map_err(|e| {
            Sm75Error::Io(std::io::Error::new(
                e.kind(),
                format!(
                    "DiskKvOffloadStore failed to create directory '{}': {e}",
                    dir.display()
                ),
            ))
        })?;
        let checkpoint_dir = dir.join(CHECKPOINT_DIR_NAME);
        if persistent {
            fs::create_dir_all(&checkpoint_dir).map_err(|e| {
                Sm75Error::Io(std::io::Error::new(
                    e.kind(),
                    format!(
                        "DiskKvOffloadStore failed to create checkpoint directory '{}': {e}",
                        checkpoint_dir.display()
                    ),
                ))
            })?;
        }

        let aligned_slot_bytes = align_up(slot_bytes, PAGE_ALIGN_BYTES);
        let max_slots = (capacity_bytes / aligned_slot_bytes as u64) as usize;
        if max_slots == 0 {
            return Err(Sm75Error::InvalidConfig(format!(
                "DiskKvOffloadStore capacity ({capacity_bytes} B) smaller than one aligned slot ({aligned_slot_bytes} B)"
            )));
        }

        let arena_path = dir.join(ARENA_FILE_NAME);
        let index_path = dir.join(INDEX_FILE_NAME);
        let index_tmp_path = dir.join(INDEX_TMP_FILE_NAME);

        let mut recovered_state: Option<DiskIndexState> = None;
        if persistent && arena_path.is_file() && index_path.is_file() {
            let meta = fs::metadata(&arena_path).map_err(|e| {
                Sm75Error::Io(std::io::Error::new(
                    e.kind(),
                    format!(
                        "DiskKvOffloadStore cannot stat arena '{}': {e}",
                        arena_path.display()
                    ),
                ))
            })?;
            let idx_bytes = fs::read(&index_path).map_err(|e| {
                Sm75Error::Io(std::io::Error::new(
                    e.kind(),
                    format!(
                        "DiskKvOffloadStore cannot read index '{}': {e}",
                        index_path.display()
                    ),
                ))
            })?;
            recovered_state = DiskIndexState::load_from_index_bytes(
                &idx_bytes,
                namespace_hash,
                slot_bytes,
                aligned_slot_bytes,
                max_slots,
                meta.len(),
            );
            if recovered_state.is_none() {
                tracing::warn!(
                    dir = %dir.display(),
                    namespace_hash,
                    "Tier-3 disk KV index mismatch or corruption; resetting arena"
                );
                let _ = fs::remove_dir_all(&checkpoint_dir);
                let _ = fs::create_dir_all(&checkpoint_dir);
            }
        } else if persistent {
            // Fresh or missing index: clear stale checkpoints so forks never pair with missing KV.
            let _ = fs::remove_dir_all(&checkpoint_dir);
            let _ = fs::create_dir_all(&checkpoint_dir);
        }

        let should_truncate = !persistent || recovered_state.is_none();
        let arena_file = OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .truncate(should_truncate)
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
        let initial_state = recovered_state.unwrap_or_else(|| DiskIndexState::new(max_slots));
        let recovered_blocks_on_open = initial_state.entries.len();
        let state = Arc::new(Mutex::new(initial_state));
        let counters = Arc::new(DiskCounters::new());
        let index_dirty = Arc::new(AtomicBool::new(false));
        let flush_notify = Arc::new((std::sync::Mutex::new(()), std::sync::Condvar::new()));

        let (tx, rx) = mpsc::sync_channel::<WriteJob>(DEFAULT_WRITER_QUEUE_CAP);
        let worker_file = Arc::clone(&arena_file);
        let worker_state = Arc::clone(&state);
        let worker_counters = Arc::clone(&counters);
        let worker_index_path = index_path.clone();
        let worker_index_tmp_path = index_tmp_path.clone();
        let worker_dirty = Arc::clone(&index_dirty);
        let worker_flush_notify = Arc::clone(&flush_notify);
        let handle = thread::Builder::new()
            .name("sm75-disk-kv".to_string())
            .spawn(move || {
                while let Ok(job) = rx.recv() {
                    let payload_len = job.payload.len();
                    // Compute CRC32 on the background writer thread, outside any mutex.
                    let crc32 = crc32_ieee(job.payload.as_slice());
                    let slot_idx = {
                        let mut st = worker_state.lock();
                        match st.alloc_or_reuse_slot(
                            job.hash,
                            payload_len,
                            crc32,
                            &worker_counters.evicted_blocks_total,
                        ) {
                            Ok(idx) => idx,
                            Err(err) => {
                                tracing::warn!(hash = job.hash, error = %err, "disk KV slot alloc failed");
                                if st
                                    .pending
                                    .get(&job.hash)
                                    .is_some_and(|(g, _)| *g == job.generation)
                                {
                                    st.pending.remove(&job.hash);
                                }
                                let notify_empty = st.pending.is_empty();
                                drop(st);
                                if notify_empty {
                                    let _g = worker_flush_notify
                                        .0
                                        .lock()
                                        .unwrap_or_else(|e| e.into_inner());
                                    worker_flush_notify.1.notify_all();
                                }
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
                            if persistent {
                                worker_dirty.store(true, Ordering::Release);
                                let dirty_count = worker_counters
                                    .dirty_since_index_save
                                    .fetch_add(1, Ordering::Relaxed)
                                    + 1;
                                if dirty_count >= AUTO_INDEX_FLUSH_INTERVAL {
                                    worker_counters
                                        .dirty_since_index_save
                                        .store(0, Ordering::Relaxed);
                                    let bytes = worker_state.lock().serialize_index(
                                        namespace_hash,
                                        slot_bytes,
                                        aligned_slot_bytes,
                                        max_slots,
                                    );
                                    if write_index_atomic(
                                        &worker_index_path,
                                        &worker_index_tmp_path,
                                        &bytes,
                                    )
                                    .is_ok()
                                    {
                                        worker_dirty.store(false, Ordering::Release);
                                    }
                                }
                            }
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
                    let notify_empty = {
                        let mut st = worker_state.lock();
                        if st
                            .pending
                            .get(&job.hash)
                            .is_some_and(|(g, _)| *g == job.generation)
                        {
                            st.pending.remove(&job.hash);
                        }
                        st.pending.is_empty()
                    };
                    if notify_empty {
                        let _g = worker_flush_notify
                            .0
                            .lock()
                            .unwrap_or_else(|e| e.into_inner());
                        worker_flush_notify.1.notify_all();
                    }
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
            persistent,
            namespace_hash,
            recovered_blocks_on_open,
            capacity_mib = (max_slots as u64 * aligned_slot_bytes as u64) / (1024 * 1024),
            slot_bytes,
            aligned_slot_bytes,
            max_slots,
            "initialized Tier-3 DiskKvOffloadStore (slot arena)"
        );

        Ok(Self {
            dir,
            arena_path,
            index_path,
            index_tmp_path,
            checkpoint_dir,
            arena_file,
            slot_bytes,
            aligned_slot_bytes,
            max_slots,
            persistent,
            namespace_hash,
            recovered_blocks_on_open,
            index_dirty,
            next_gen: AtomicU64::new(1),
            flush_notify,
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

    pub fn is_persistent(&self) -> bool {
        self.persistent
    }

    pub fn recovered_blocks_on_open(&self) -> usize {
        self.recovered_blocks_on_open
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
        let generation = self.next_gen.fetch_add(1, Ordering::Relaxed);
        let payload = Arc::new(bytes);
        {
            let mut st = self.state.lock();
            st.pending.insert(hash, (generation, Arc::clone(&payload)));
        }
        let tx_guard = self.writer_tx.lock();
        let Some(ref tx) = *tx_guard else {
            let notify_empty = {
                let mut st = self.state.lock();
                if st.pending.get(&hash).is_some_and(|(g, _)| *g == generation) {
                    st.pending.remove(&hash);
                }
                st.pending.is_empty()
            };
            if notify_empty {
                let _g = self.flush_notify.0.lock().unwrap_or_else(|e| e.into_inner());
                self.flush_notify.1.notify_all();
            }
            return false;
        };
        match tx.try_send(WriteJob {
            hash,
            generation,
            payload,
        }) {
            Ok(()) => true,
            Err(TrySendError::Full(_)) | Err(TrySendError::Disconnected(_)) => {
                let notify_empty = {
                    let mut st = self.state.lock();
                    if st.pending.get(&hash).is_some_and(|(g, _)| *g == generation) {
                        st.pending.remove(&hash);
                    }
                    st.pending.is_empty()
                };
                if notify_empty {
                    let _g = self.flush_notify.0.lock().unwrap_or_else(|e| e.into_inner());
                    self.flush_notify.1.notify_all();
                }
                self.counters
                    .dropped_blocks_total
                    .fetch_add(1, Ordering::Relaxed);
                false
            }
        }
    }

    /// Read a block back from pending memory or the disk arena into `dst`.
    /// Returns `Some(byte_len)` on hit; corrupt blocks are evicted and return `Ok(None)`.
    pub fn read_block_into(&self, hash: BlockHash, dst: &mut [u8]) -> Result<Option<usize>> {
        let (pending_hit, disk_hit) = {
            let mut st = self.state.lock();
            if let Some((_, buf)) = st.pending.get(&hash) {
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

        let Some((slot_idx, payload_len, expected_crc)) = disk_hit else {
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
        let actual_crc = crc32_ieee(&dst[..payload_len]);
        if actual_crc != expected_crc {
            tracing::warn!(
                hash,
                slot_idx,
                expected_crc,
                actual_crc,
                "DiskKvOffloadStore CRC32 mismatch; evicting corrupted block"
            );
            let mut st = self.state.lock();
            if let Some(removed) = st.entries.remove(&hash) {
                st.lru_order.remove(&(removed.last_tick, hash));
                st.free_slots.push_back(removed.slot_idx);
                self.index_dirty.store(true, Ordering::Release);
            }
            self.counters
                .corrupt_blocks_total
                .fetch_add(1, Ordering::Relaxed);
            return Ok(None);
        }
        self.counters
            .read_bytes
            .fetch_add(payload_len as u64, Ordering::Relaxed);
        self.counters
            .restored_blocks_total
            .fetch_add(1, Ordering::Relaxed);
        Ok(Some(payload_len))
    }

    fn checkpoint_path(&self, hash: BlockHash) -> PathBuf {
        self.checkpoint_dir.join(format!("{hash:016x}.ckpt"))
    }

    /// Persist a mid-prefix recurrent checkpoint (e.g., GDN/PLE fork state) bound to `hash`.
    pub fn save_checkpoint(&self, hash: BlockHash, payload: &[u8]) -> Result<()> {
        if !self.persistent {
            return Ok(());
        }
        let path = self.checkpoint_path(hash);
        let tmp_path = self.checkpoint_dir.join(format!("{hash:016x}.ckpt.tmp"));
        let crc = crc32_ieee(payload);
        let mut buf = Vec::with_capacity(CKPT_HEADER_BYTES + payload.len());
        buf.extend_from_slice(CKPT_MAGIC);
        buf.extend_from_slice(&self.namespace_hash.to_le_bytes());
        buf.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        buf.extend_from_slice(&crc.to_le_bytes());
        buf.extend_from_slice(payload);
        let mut f = File::create(&tmp_path).map_err(Sm75Error::Io)?;
        f.write_all(&buf).map_err(Sm75Error::Io)?;
        f.sync_data().map_err(Sm75Error::Io)?;
        fs::rename(&tmp_path, &path).map_err(Sm75Error::Io)?;
        Ok(())
    }

    /// Check whether a persisted mid-prefix fork checkpoint exists for `hash`.
    pub fn contains_checkpoint(&self, hash: BlockHash) -> bool {
        self.persistent && self.checkpoint_path(hash).is_file()
    }

    /// Load and CRC-verify a persisted mid-prefix fork checkpoint for `hash`.
    pub fn load_checkpoint(&self, hash: BlockHash) -> Result<Option<Vec<u8>>> {
        if !self.persistent {
            return Ok(None);
        }
        let path = self.checkpoint_path(hash);
        if !path.is_file() {
            return Ok(None);
        }
        let bytes = fs::read(&path).map_err(Sm75Error::Io)?;
        if bytes.len() < CKPT_HEADER_BYTES || &bytes[0..8] != CKPT_MAGIC {
            let _ = fs::remove_file(&path);
            return Ok(None);
        }
        let ns = u64::from_le_bytes(bytes[8..16].try_into().unwrap());
        let len = u32::from_le_bytes(bytes[16..20].try_into().unwrap()) as usize;
        let expected_crc = u32::from_le_bytes(bytes[20..24].try_into().unwrap());
        if ns != self.namespace_hash || bytes.len() != CKPT_HEADER_BYTES + len {
            let _ = fs::remove_file(&path);
            return Ok(None);
        }
        let payload = &bytes[CKPT_HEADER_BYTES..];
        if crc32_ieee(payload) != expected_crc {
            let _ = fs::remove_file(&path);
            self.counters
                .corrupt_blocks_total
                .fetch_add(1, Ordering::Relaxed);
            return Ok(None);
        }
        Ok(Some(payload.to_vec()))
    }

    /// Atomically flush the persistent index to disk when dirty.
    pub fn persist_index(&self) -> Result<()> {
        if !self.persistent {
            return Ok(());
        }
        let bytes = self.state.lock().serialize_index(
            self.namespace_hash,
            self.slot_bytes,
            self.aligned_slot_bytes,
            self.max_slots,
        );
        write_index_atomic(&self.index_path, &self.index_tmp_path, &bytes)
            .map_err(Sm75Error::Io)?;
        self.index_dirty.store(false, Ordering::Release);
        self.counters
            .dirty_since_index_save
            .store(0, Ordering::Relaxed);
        Ok(())
    }

    /// Block until all currently queued background writes have finished, then persist index.
    pub fn flush(&self) {
        let mut guard = self.flush_notify.0.lock().unwrap_or_else(|e| e.into_inner());
        while !self.state.lock().pending.is_empty() {
            guard = self
                .flush_notify
                .1
                .wait(guard)
                .unwrap_or_else(|e| e.into_inner());
        }
        drop(guard);
        if self.persistent && self.index_dirty.load(Ordering::Acquire) {
            if let Err(err) = self.persist_index() {
                tracing::warn!(error = %err, "DiskKvOffloadStore index flush failed");
            }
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
            corrupt_blocks_total: self.counters.corrupt_blocks_total.load(Ordering::Relaxed),
            recovered_blocks_on_open: self.recovered_blocks_on_open,
            persistent: self.persistent,
            namespace_hash: self.namespace_hash,
        }
    }
}

impl Drop for DiskKvOffloadStore {
    fn drop(&mut self) {
        drop(self.writer_tx.lock().take());
        if let Some(handle) = self.writer_handle.lock().take() {
            let _ = handle.join();
        }
        if self.persistent {
            if let Err(err) = self.persist_index() {
                tracing::warn!(error = %err, "DiskKvOffloadStore final index persist failed");
            }
        } else {
            let _ = fs::remove_file(&self.arena_path);
        }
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

    #[test]
    fn persistent_disk_arena_survives_restart_with_crc_and_namespace_guard() {
        let dir = unique_temp_dir("persist");
        let ns: u64 = 0xCAFE_BABE_1234_5678;
        let b1 = vec![0x42u8; 1024];
        let b2 = vec![0x77u8; 1024];

        {
            let store = DiskKvOffloadStore::open_persistent(&dir, 16384, 1024, ns).unwrap();
            assert!(store.is_persistent());
            assert_eq!(store.recovered_blocks_on_open(), 0);
            assert!(store.enqueue_save(101, b1.clone()));
            assert!(store.enqueue_save(202, b2.clone()));
            store.save_checkpoint(101, b"gdn-ple-fork-state-101").unwrap();
            store.flush();
        }

        // Reopen with same namespace: KV blocks and fork checkpoint must survive restart.
        {
            let reopened = DiskKvOffloadStore::open_persistent(&dir, 16384, 1024, ns).unwrap();
            assert_eq!(reopened.recovered_blocks_on_open(), 2);
            let mut out = vec![0u8; 1024];
            assert_eq!(reopened.read_block_into(101, &mut out).unwrap(), Some(1024));
            assert_eq!(out, b1);
            assert_eq!(reopened.read_block_into(202, &mut out).unwrap(), Some(1024));
            assert_eq!(out, b2);
            assert!(reopened.contains_checkpoint(101));
            assert_eq!(
                reopened.load_checkpoint(101).unwrap().as_deref(),
                Some(b"gdn-ple-fork-state-101".as_slice())
            );
        }

        // Reopen with a different namespace: must reset cleanly and not serve stale KV/ckpt.
        {
            let other = DiskKvOffloadStore::open_persistent(&dir, 16384, 1024, ns ^ 1).unwrap();
            assert_eq!(other.recovered_blocks_on_open(), 0);
            assert!(!other.contains(101));
            assert!(!other.contains_checkpoint(101));
        }

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn persistent_disk_arena_detects_corruption_and_drops_bad_block() {
        let dir = unique_temp_dir("corrupt");
        let ns: u64 = 0xDEAD_BEEF;
        let b1 = vec![0x55u8; 512];
        {
            let store = DiskKvOffloadStore::open_persistent(&dir, 8192, 512, ns).unwrap();
            assert!(store.enqueue_save(7, b1.clone()));
            store.flush();
        }
        // Flip a byte inside the arena payload.
        let arena_path = dir.join(ARENA_FILE_NAME);
        let mut raw = fs::read(&arena_path).unwrap();
        raw[0] ^= 0xFF;
        fs::write(&arena_path, &raw).unwrap();

        {
            let reopened = DiskKvOffloadStore::open_persistent(&dir, 8192, 512, ns).unwrap();
            let mut out = vec![0u8; 512];
            assert_eq!(reopened.read_block_into(7, &mut out).unwrap(), None);
            assert_eq!(reopened.stats().corrupt_blocks_total, 1);
            assert!(!reopened.contains(7));
        }

        let _ = fs::remove_dir_all(&dir);
    }
}
