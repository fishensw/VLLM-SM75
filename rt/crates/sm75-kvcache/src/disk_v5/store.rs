use super::format::{
    build_chunk, decode_header, encode_header, read_chunk, HeaderDecode, V5Header,
};
use super::io_ops::{
    capture_mtime, fdatasync_file, open_data_file, open_exclusive_lock, open_read_file_direct,
    physical_bytes_of_file, physical_bytes_of_path, pread_exact, pwrite_all, remove_file_and_sync,
    restore_mtime, sync_dir, write_chunk_at,
};
use super::manifest::{collect_refs_from_value, DiskCheckpointManifest};
use super::state::{
    kv_digest_from_map, parse_ckpt_record, BlobLoc, BusyGuard, ChunkRec, CkptRec, CommitOutcome,
    EraseObserver, FileRec, ReclaimPredicate, SlotWritingGuard, StoreCounters, StoreState,
    TrimLeaseGuard, V5CheckpointRow, V5Pin, V5StoreProfile, WritingFileGuard,
};
use super::stream::{StreamBlobEntry, StreamPool, V5StreamSession};
use super::{
    inc_filename, initial_rng_seed, is_digest, round_up_4k, sha256_hex, wall_ns, K_BLOCK,
    K_CHUNK_FIXED, K_ENTRY_BYTES, K_FORMAT_TEXT, K_HEADER_BYTES, K_SLOT_BASE, K_TRIM_LEASE,
};
use ahash::{AHashMap, AHashSet};
use parking_lot::{Mutex, RwLock};
use serde_json::Value;
use sm75_core::config::SsdPrefixCacheConfig;
use sm75_core::{Result, Sm75Error};
use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File, OpenOptions};
use std::io;
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock, Weak};
use std::time::{SystemTime, UNIX_EPOCH};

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
    pub(super) state: Arc<Mutex<StoreState>>,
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
    /// Non-leader Muse-Glimmer ranks return `skipped_non_leader = true` without touching SSD.
    pub fn commit_sync(
        &self,
        writer_id: u64,
        manifest: DiskCheckpointManifest,
        staged: &[(String, Vec<u8>)],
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
            staged_map.insert(digest.as_str(), bytes.as_slice());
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

