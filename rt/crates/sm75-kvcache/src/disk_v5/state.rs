use super::format::V5Header;
use super::manifest::{collect_refs_from_value, StoredCkptRecord};
use super::{is_digest, next_nonzero_inc, sha256_hex, K_SLOT_BASE, K_TRIM_LEASE};
use ahash::{AHashMap, AHashSet};
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::{Arc, Weak};
use std::time::SystemTime;

/* ========================================================================= */
/* In-memory index structures (100% safe, zero raw pointers)                 */
/* ========================================================================= */

#[derive(Debug, Clone, Copy)]
pub(super) struct BlobLoc {
    pub(super) offset: u64,
    pub(super) bytes: u64,
    pub(super) crc: u32,
    /// `-1` for append-only data chunk, `0` or `1` for dual ping-pong prompt-end slots.
    pub(super) slot: i32,
}

#[derive(Debug, Clone, Copy)]
pub(super) struct ChunkRec {
    pub(super) offset: u64,
    pub(super) total: u64,
    pub(super) kv_end: usize,
}

pub(super) struct CkptRec {
    pub(super) key: String,
    pub(super) identity: String,
    pub(super) family: String,
    pub(super) kind: String,
    pub(super) prefix: String,
    pub(super) provenance: String,
    pub(super) kv_dtype: String,
    pub(super) length: u32,
    pub(super) created_ns: u64,
    pub(super) kv_count: u64,
    pub(super) record: StoredCkptRecord,
    pub(super) state_digest: String,
    pub(super) file_inc: u64,
    pub(super) slot: i32,
    pub(super) chunk_offset: u64,
    pub(super) retired: bool,
}

pub(super) struct FileRec {
    pub(super) inc: u64,
    pub(super) identity: String,
    pub(super) path: PathBuf,
    pub(super) header: V5Header,
    pub(super) active_header: usize,
    pub(super) parent_inc: Option<u64>,
    pub(super) own_kv: Vec<Value>,
    pub(super) blobs: AHashMap<String, Vec<BlobLoc>>,
    pub(super) slot_digests: [Vec<String>; 2],
    pub(super) slot_ckpt: [Option<Arc<CkptRec>>; 2],
    pub(super) chunk_seq: u64,
    pub(super) physical: u64,
    pub(super) last_touch: u64,
    pub(super) own_touch: u64,
    pub(super) mtime: SystemTime,
    pub(super) chunks: Vec<ChunkRec>,
    /// Multiset of byte-end offsets protected by active read pins in this file (D8).
    pub(super) pin_extents: BTreeMap<u64, usize>,
    pub(super) pins: usize,
    pub(super) slot_pins: [usize; 2],
    pub(super) children: usize,
    /// Writer race guard: reader refuses to pin a slot currently selected for overwrite.
    pub(super) slot_writing: [bool; 2],
    pub(super) lease: u64,
    pub(super) ckpts: Vec<Arc<CkptRec>>,
}

impl FileRec {
    pub(super) fn kv_len(&self) -> u64 {
        self.header.parent_kv + self.own_kv.len() as u64
    }

    pub(super) fn max_pin_extent(&self) -> Option<u64> {
        self.pin_extents.keys().next_back().copied()
    }

    pub(super) fn add_pin_extent(&mut self, end: u64) {
        *self.pin_extents.entry(end).or_insert(0) += 1;
    }

    pub(super) fn remove_pin_extent(&mut self, end: u64) {
        if let Some(cnt) = self.pin_extents.get_mut(&end) {
            if *cnt <= 1 {
                self.pin_extents.remove(&end);
            } else {
                *cnt -= 1;
            }
        }
    }

    pub(super) fn drop_slot_locs(&mut self, digest: &str, slot: i32) {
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
pub(super) struct StoreCounters {
    pub(super) commits: u64,
    pub(super) commit_bytes: u64,
    pub(super) dedup: u64,
    pub(super) branches: u64,
    pub(super) new_files: u64,
    pub(super) appends: u64,
    pub(super) slot_writes: u64,
    pub(super) slot_fallbacks: u64,
    pub(super) skipped_quota: u64,
    pub(super) skipped_too_large: u64,
    pub(super) skipped_non_leader: u64,
    pub(super) deletes: u64,
    pub(super) trims: u64,
    pub(super) trim_bytes: u64,
    pub(super) trim_failures: u64,
    pub(super) loads: u64,
    pub(super) load_bytes: u64,
    pub(super) startup_files: u64,
    pub(super) startup_dropped: u64,
    pub(super) startup_truncated: u64,
}

pub(super) type EraseObserver = Arc<dyn Fn(&str, &str) + Send + Sync>;
pub(super) type ReclaimPredicate = Arc<dyn Fn(&str, &str) -> bool + Send + Sync>;

pub(super) struct StoreState {
    pub(super) files: AHashMap<u64, FileRec>,
    pub(super) ckpts: AHashMap<(String, String), Arc<CkptRec>>,
    pub(super) index_gen: u64,
    pub(super) page_refs: AHashMap<String, AHashMap<String, u32>>,
    /// Refcounted chain pin map protecting active append/branch parents from eviction.
    pub(super) busy: AHashMap<u64, usize>,
    /// Files currently being appended or having a slot written by an active `commit_sync`.
    pub(super) writing_files: AHashSet<u64>,
    pub(super) used_bytes: u64,
    pub(super) other_bytes: u64,
    pub(super) touch_clock: u64,
    pub(super) next_writer: u64,
    pub(super) rng: u64,
    pub(super) counters: StoreCounters,
    pub(super) erase_observer: Option<EraseObserver>,
    pub(super) reclaim_predicate: Option<ReclaimPredicate>,
}

impl StoreState {
    pub(super) fn touch_chain(&mut self, inc: u64) {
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

    pub(super) fn is_in_chain(&self, start_inc: u64, target_inc: u64) -> bool {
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

    pub(super) fn collect_chain_incs(&self, start_inc: u64) -> Vec<u64> {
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

    pub(super) fn kv_at(&self, start_inc: u64, index: u64) -> Option<&Value> {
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

    pub(super) fn assemble_kv(&self, start_inc: u64, count: u64) -> Vec<Value> {
        assemble_kv_from_map(&self.files, start_inc, count)
    }

    pub(super) fn kv_digest(&self, start_inc: u64, count: u64) -> String {
        kv_digest_from_map(&self.files, start_inc, count)
    }

    pub(super) fn find_blob(&self, start_inc: u64, digest: &str) -> Option<(u64, BlobLoc)> {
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
    pub(super) fn find_blob_for(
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

    pub(super) fn find_ckpt(&self, identity: &str, key: &str) -> Option<Arc<CkptRec>> {
        let c = self.ckpts.get(&(identity.to_string(), key.to_string()))?;
        if c.retired {
            None
        } else {
            Some(Arc::clone(c))
        }
    }

    pub(super) fn update_page_refs(&mut self, c: &CkptRec, add: bool) {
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

    pub(super) fn index_ckpt(&mut self, c: Arc<CkptRec>) {
        let map_key = (c.identity.clone(), c.key.clone());
        if let Some(prev) = self.ckpts.insert(map_key, Arc::clone(&c)) {
            self.update_page_refs(&prev, false);
        }
        self.update_page_refs(&c, true);
        if let Some(f) = self.files.get_mut(&c.file_inc) {
            f.ckpts.push(c);
        }
    }

    pub(super) fn unindex_ckpt(&mut self, c: &Arc<CkptRec>) {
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

    pub(super) fn capture_index_snapshot(&mut self) -> (u64, Vec<Arc<CkptRec>>) {
        self.index_gen = self.index_gen.saturating_add(1);
        let ckpts = self.ckpts.values().cloned().collect();
        (self.index_gen, ckpts)
    }

    /// Lowest byte offset of `file_inc` required by any live descendant branch point or blob ref.
    pub(super) fn trim_floor(&self, file_inc: u64) -> u64 {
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
    pub(super) fn pin_extents_for(&self, c: &CkptRec, kv_bundles: &[Value]) -> Vec<(u64, u64)> {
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

    pub(super) fn alloc_inc(&mut self) -> u64 {
        loop {
            let cand = next_nonzero_inc(&mut self.rng);
            if !self.files.contains_key(&cand) {
                return cand;
            }
        }
    }
}

pub(super) fn assemble_kv_from_map(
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

pub(super) fn kv_digest_from_map(files: &AHashMap<u64, FileRec>, start_inc: u64, count: u64) -> String {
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

pub(super) fn parse_ckpt_record(text: &str, file_inc: u64, slot: i32) -> Option<Arc<CkptRec>> {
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
    pub(super) state: Weak<Mutex<StoreState>>,
    pub(super) chain: Vec<u64>,
    pub(super) extents: Vec<(u64, u64)>,
    pub(super) slot: Option<(u64, usize)>,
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

pub(super) struct BusyGuard {
    pub(super) state: Arc<Mutex<StoreState>>,
    pub(super) incs: Vec<u64>,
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

pub(super) struct WritingFileGuard {
    pub(super) state: Arc<Mutex<StoreState>>,
    pub(super) target: Option<u64>,
}

impl Drop for WritingFileGuard {
    fn drop(&mut self) {
        if let Some(inc) = self.target.take() {
            let mut st = self.state.lock();
            st.writing_files.remove(&inc);
        }
    }
}

pub(super) struct TrimLeaseGuard {
    pub(super) state: Arc<Mutex<StoreState>>,
    pub(super) inc: u64,
    pub(super) active: bool,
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

pub(super) struct SlotWritingGuard {
    pub(super) state: Arc<Mutex<StoreState>>,
    pub(super) target: Option<(u64, usize)>,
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

