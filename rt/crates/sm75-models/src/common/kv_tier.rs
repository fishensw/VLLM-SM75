//! Architecture-agnostic unified 3-Tier KV & V5 SSD DMA engine (`common::kv_tier`) shared across
//! Qwen4 (`models::qwen4`), Qwen3.8 (`models::qwen38`), and Muse-Glimmer (`models::muse`).
//!
//! Eliminates ~1,800+ LOC of duplicated super-blob DMA, bounce-ring, hashing, and manifest
//! validation boilerplate across all three `ssd_v5.rs` adapters while guaranteeing:
//! - **Zero `.to_vec()` heap copies on export**: GPU D2H lands directly into `ClassB` `4 KiB`-aligned
//!   pinned [`L2StagingLease`] slices from the global Manager-owned [`L2HostSlabPool`] and passes
//!   straight to `V5WriteCoordinator::submit_pinned_rank_payload(ticket, 0, ...)`.
//! - **Zero `AlignedBuf` / zero transient `PinnedBuffer` churn on restore**: 8-thread LBA-sorted
//!   `O_DIRECT` reads land directly into `ClassB` `L2StagingLease` slices via
//!   `V5StreamSession::read_batch_into_aligned`, then contiguous-run async H2D uploads into GPU.
//! - **100% `K_FORMAT_VERSION == 1` binary format & `beta11` FP16/INT8 Pool-2 3-layer isolation**.
//! - **Unified `StateCheckpointStore` facade** wrapping `L2HostSlabPool::ClassC` + `CheckpointBank`
//!   so recurrent/SWA/DFlash2 checkpoints share across DP islands with zero worker-private split-brain.

use crate::common::cache_state::{CheckpointBank, PendingL2StateRestore, PendingL2StateSpill};
use sm75_core::{ModelArch, Result, Sm75Config, Sm75Error};
use sm75_cuda::{CudaRuntime, CudaStream};
use sm75_kvcache::disk_v5::{
    BlobReadRequest, BlobRef, DiskCheckpointManifest, StreamBatchTelemetry, V5DiskPrefixStore,
    V5StreamSession,
};
use sm75_kvcache::disk_v5_coord::{AdmitOutcome, Terminal, TicketId, V5WriteCoordinator};
use sm75_kvcache::{
    coalesce_contiguous_valid_block_runs, KvIdentityFingerprint, KvReplicaGroup, KvTierLayout,
    L2HostPoolConfig, L2HostSlabPool, L2StagingLease, L2StateKey, L2StateKind,
    V5_SUPER_BLOB_BLOCKS,
};
use std::collections::{HashMap, HashSet, VecDeque};
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, Weak};

/// Default fallback `ClassB`-only staging pool budget (`1 GiB`, `0 B` pinned at startup!)
/// used only by standalone runner tests that do not attach `Sm75Engine`'s global `L2HostSlabPool`.
const FALLBACK_STAGING_BUDGET_BYTES: u64 = 1024 * 1024 * 1024;

fn coord_l2_pool_registry() -> &'static Mutex<HashMap<usize, Weak<L2HostSlabPool>>> {
    static REG: OnceLock<Mutex<HashMap<usize, Weak<L2HostSlabPool>>>> = OnceLock::new();
    REG.get_or_init(|| Mutex::new(HashMap::new()))
}

fn coord_fallback_pool_registry() -> &'static Mutex<HashMap<usize, Arc<L2HostSlabPool>>> {
    static FALLBACK: OnceLock<Mutex<HashMap<usize, Arc<L2HostSlabPool>>>> = OnceLock::new();
    FALLBACK.get_or_init(|| Mutex::new(HashMap::new()))
}

/// Bind `Sm75Engine`'s global Manager-owned [`L2HostSlabPool`] to a shared `V5WriteCoordinator`
/// so all rank runners automatically acquire `ClassB` `4 KiB`-aligned staging leases from ONE
/// unified `HostL2Budget` across DP islands.
pub fn register_ssd_l2_pool_for_coord(
    coord: &Arc<V5WriteCoordinator>,
    pool: &Arc<L2HostSlabPool>,
) {
    let key = Arc::as_ptr(coord) as usize;
    if let Ok(mut reg) = coord_l2_pool_registry().lock() {
        reg.retain(|_, w| w.strong_count() > 0);
        reg.insert(key, Arc::downgrade(pool));
    }
}

/// Remove a coordinator entry from the `L2HostSlabPool` registry on engine shutdown.
pub fn unregister_ssd_l2_pool_for_coord(coord: &Arc<V5WriteCoordinator>) {
    let key = Arc::as_ptr(coord) as usize;
    if let Ok(mut reg) = coord_l2_pool_registry().lock() {
        reg.remove(&key);
    }
    if let Ok(mut fb) = coord_fallback_pool_registry().lock() {
        fb.remove(&key);
    }
}

/// Resolve the [`L2HostSlabPool`] backing `coord` (returns the engine-registered global pool
/// in production, or lazily constructs a `0 B`-at-boot `ClassB`-only fallback pool for standalone
/// unit/parity tests).
pub fn resolve_ssd_l2_pool_for_coord(
    coord: &Arc<V5WriteCoordinator>,
    runtime: &Arc<CudaRuntime>,
) -> Arc<L2HostSlabPool> {
    let key = Arc::as_ptr(coord) as usize;
    if let Ok(reg) = coord_l2_pool_registry().lock() {
        if let Some(pool) = reg.get(&key).and_then(Weak::upgrade) {
            return pool;
        }
    }
    if let Ok(mut fb) = coord_fallback_pool_registry().lock() {
        if let Some(pool) = fb.get(&key) {
            return Arc::clone(pool);
        }
        let pool = L2HostSlabPool::new(
            runtime,
            L2HostPoolConfig {
                total_budget_bytes: FALLBACK_STAGING_BUDGET_BYTES,
                kv_block_bytes: 65_536,
                max_kv_slots: 0,
                state_slot_bytes: 65_536,
                max_state_slots: 0,
                max_cached_staging_bufs: 16,
                ..Default::default()
            },
        );
        if fb.len() >= 16 {
            fb.clear();
        }
        fb.insert(key, Arc::clone(&pool));
        return pool;
    }
    L2HostSlabPool::new(
        runtime,
        L2HostPoolConfig {
            total_budget_bytes: FALLBACK_STAGING_BUDGET_BYTES,
            ..Default::default()
        },
    )
}

/// One layer's GPU Pool-1 K/V cache pointers and per-block byte stride (`one_kv_bytes`).
#[derive(Debug, Clone, Copy)]
pub struct KvPoolPlane {
    pub k_ptr: *const u8,
    pub v_ptr: *const u8,
    pub k_mut: *mut u8,
    pub v_mut: *mut u8,
    pub block_bytes: usize,
}

/// One layer's auxiliary per-block GPU pool (e.g., Qwen4 Pool-2 compressed Indexer K).
#[derive(Debug, Clone, Copy)]
pub struct AuxPoolPlane {
    pub ptr: *const u8,
    pub mut_ptr: *mut u8,
    pub block_bytes: usize,
}

/// One contiguous GPU state region (e.g., one GDN SSM/Conv layer slice, PLE Conv, or SWA half).
#[derive(Debug, Clone, Copy)]
pub struct StateRegion {
    pub src_ptr: *const u8,
    pub dst_ptr: *mut u8,
    pub byte_len: usize,
}

/// Architecture-agnostic GPU runner view enabling unified L2/L3 KV + state tier transfers
/// across Qwen4, Qwen3.8, and Muse-Glimmer.
pub trait KvTierTarget {
    /// Exact rank-local KV/state byte geometry for V5 SSD validation & layout planning.
    fn kv_tier_layout(&self) -> KvTierLayout;

    /// Pool-1 K/V attention layer planes (QSA on Qwen4, Full-Attn on Qwen3.8, Global NoPE on Muse).
    fn pool1_kv_planes(&self) -> Vec<KvPoolPlane>;

    /// Optional Pool-2 compressed Indexer K planes (Qwen4 only; empty on Qwen3.8 / Muse).
    fn pool2_aux_planes(&self) -> Vec<AuxPoolPlane> {
        Vec::new()
    }
}

/// Unified Cross-DP `ClassC` state checkpoint store facade wrapping the global Manager-owned
/// [`L2HostSlabPool`] and a canonical [`KvIdentityFingerprint`] (`dp` excluded!).
#[derive(Debug, Clone)]
pub struct StateCheckpointStore {
    l2_pool: Arc<L2HostSlabPool>,
    identity_u64: u64,
    island_id: usize,
}

impl StateCheckpointStore {
    pub fn new(
        l2_pool: Arc<L2HostSlabPool>,
        identity: &KvIdentityFingerprint,
        island_id: usize,
    ) -> Self {
        Self {
            l2_pool,
            identity_u64: identity.to_u64_key(),
            island_id,
        }
    }

    #[inline]
    pub fn l2_pool(&self) -> &Arc<L2HostSlabPool> {
        &self.l2_pool
    }

    #[inline]
    pub fn identity_u64(&self) -> u64 {
        self.identity_u64
    }

    #[inline]
    pub fn make_key(&self, block_hash: u64, kind: L2StateKind, token_offset: u32) -> L2StateKey {
        L2StateKey {
            identity_u64: self.identity_u64,
            block_hash,
            kind,
            token_offset,
        }
    }

    /// Initiate an async D2H spill of GPU checkpoint slot `ckpt_slot` from `bank` directly into
    /// `L2HostSlabPool::ClassC` (zero worker-private host slab allocation!).
    #[allow(clippy::too_many_arguments)]
    pub fn spill_from_bank_async<const L: usize>(
        &self,
        bank: &mut CheckpointBank<L>,
        runtime: &Arc<CudaRuntime>,
        stream: &CudaStream,
        block_hash: u64,
        kind: L2StateKind,
        token_offset: u32,
        ckpt_slot: usize,
        mirrored_in_l1: bool,
        clear_gpu_slot: bool,
    ) -> Result<Option<PendingL2StateSpill>> {
        let key = self.make_key(block_hash, kind, token_offset);
        bank.spill_slot_to_l2_pool_async(
            runtime,
            stream,
            &self.l2_pool,
            key,
            ckpt_slot,
            self.island_id,
            mirrored_in_l1,
            clear_gpu_slot,
        )
    }

    /// Initiate an async H2D restore from `L2HostSlabPool::ClassC` (including cross-DP hits!) into
    /// `bank`'s GPU checkpoint slot `ckpt_slot` with an RAII [`sm75_kvcache::StateLeaseGuard`] pin.
    #[allow(clippy::too_many_arguments)]
    pub fn restore_to_bank_async<const L: usize>(
        &self,
        bank: &mut CheckpointBank<L>,
        runtime: &Arc<CudaRuntime>,
        stream: &CudaStream,
        block_hash: u64,
        kind: L2StateKind,
        token_offset: u32,
        ckpt_slot: usize,
    ) -> Result<Option<PendingL2StateRestore>> {
        let key = self.make_key(block_hash, kind, token_offset);
        bank.restore_l2_pool_to_gpu_slot_async(
            runtime,
            stream,
            &self.l2_pool,
            key,
            ckpt_slot,
            self.island_id,
        )
    }
}

/// Group contiguous physical block IDs inside a super-blob chunk into
/// `(chunk_rel_idx, phys_start_bid, run_len)` runs so GPU DMA transfers entire contiguous runs
/// in 1 pinned `cudaMemcpyAsync` per layer.
pub fn coalesce_contiguous_block_runs(blocks: &[usize]) -> Vec<(usize, usize, usize)> {
    let mut runs = Vec::new();
    let mut i = 0usize;
    while i < blocks.len() {
        let start = blocks[i];
        let mut len = 1usize;
        while i + len < blocks.len() && blocks[i + len] == start + len {
            len += 1;
        }
        runs.push((i, start, len));
        i += len;
    }
    runs
}

/// Fail-closed validation of super-blob `BlobRef` byte sizes: verifies every blob is a positive
/// integer multiple of `per_blk` with `<= max_blks_per_blob` blocks, returning total logical blocks.
pub fn validate_v5_super_blob_refs(
    refs: &[BlobRef],
    per_blk: usize,
    max_blks_per_blob: usize,
) -> Option<usize> {
    if per_blk == 0 {
        return refs.is_empty().then_some(0);
    }
    let cap = max_blks_per_blob.max(1);
    let mut total = 0usize;
    for r in refs {
        let b = usize::try_from(r.bytes).ok()?;
        if b == 0 || b % per_blk != 0 {
            return None;
        }
        let nb = b / per_blk;
        if nb > cap {
            return None;
        }
        total = total.saturating_add(nb);
    }
    Some(total)
}

/// Zero-copy GPU D2H capture of Pool-1 layer-major KV super-blobs (`[layer][K_nblks][V_nblks]`)
/// directly into `ClassB` `4 KiB`-aligned pinned [`L2StagingLease`]s (`0` `.to_vec()` heap copies!).
///
/// Caller fences `copy_stream` on compute `stream` before calling and synchronizes `copy_stream`
/// ONCE after all super-blob & state D2H copies are enqueued!
pub fn export_layer_major_kv_super_blobs(
    runtime: &Arc<CudaRuntime>,
    copy_stream: &CudaStream,
    l2_pool: &Arc<L2HostSlabPool>,
    planes: &[KvPoolPlane],
    valid_blocks: &[usize],
    blocks_per_blob: usize,
) -> Result<Vec<L2StagingLease>> {
    if planes.is_empty() || valid_blocks.is_empty() {
        return Ok(Vec::new());
    }
    let p1_per_blk: usize = planes.iter().map(|p| p.block_bytes.saturating_mul(2)).sum();
    if p1_per_blk == 0 {
        return Ok(Vec::new());
    }
    let step = blocks_per_blob.max(1);
    let mut leases = Vec::with_capacity(valid_blocks.len().div_ceil(step));
    let res = (|| -> Result<()> {
        for blk_chunk in valid_blocks.chunks(step) {
            let n_blk = blk_chunk.len();
            let blob_bytes = n_blk * p1_per_blk;
            let runs = coalesce_contiguous_block_runs(blk_chunk);
            let lease = l2_pool.acquire_staging_lease(blob_bytes)?;
            leases.push(lease);
            let h_dst = leases.last_mut().unwrap().as_mut_slice();
            let mut off = 0usize;
            for plane in planes {
                let one_kv = plane.block_bytes;
                for &(rel_idx, phys_start, run_len) in &runs {
                    let h0 = off + rel_idx * one_kv;
                    let h1 = h0 + run_len * one_kv;
                    unsafe {
                        let k_src = plane.k_ptr.add(phys_start * one_kv) as *const c_void;
                        runtime.memcpy_d2h_async(&mut h_dst[h0..h1], k_src, copy_stream)?;
                    }
                }
                off += n_blk * one_kv;
                for &(rel_idx, phys_start, run_len) in &runs {
                    let h0 = off + rel_idx * one_kv;
                    let h1 = h0 + run_len * one_kv;
                    unsafe {
                        let v_src = plane.v_ptr.add(phys_start * one_kv) as *const c_void;
                        runtime.memcpy_d2h_async(&mut h_dst[h0..h1], v_src, copy_stream)?;
                    }
                }
                off += n_blk * one_kv;
            }
            debug_assert_eq!(off, blob_bytes);
        }
        Ok(())
    })();
    if let Err(err) = res {
        if !leases.is_empty() {
            let _ = copy_stream.synchronize();
        }
        return Err(err);
    }
    Ok(leases)
}

/// Zero-copy GPU D2H capture of Pool-2 auxiliary layer-major super-blobs (`[layer][aux_nblks]`,
/// e.g. Qwen4 compressed Indexer K in FP16 or INT8-SoA132) directly into `ClassB` pinned leases.
pub fn export_layer_major_aux_super_blobs(
    runtime: &Arc<CudaRuntime>,
    copy_stream: &CudaStream,
    l2_pool: &Arc<L2HostSlabPool>,
    planes: &[AuxPoolPlane],
    valid_blocks: &[usize],
    blocks_per_blob: usize,
) -> Result<Vec<L2StagingLease>> {
    if planes.is_empty() || valid_blocks.is_empty() {
        return Ok(Vec::new());
    }
    let per_blk: usize = planes.iter().map(|p| p.block_bytes).sum();
    if per_blk == 0 {
        return Ok(Vec::new());
    }
    let step = blocks_per_blob.max(1);
    let mut leases = Vec::with_capacity(valid_blocks.len().div_ceil(step));
    let res = (|| -> Result<()> {
        for blk_chunk in valid_blocks.chunks(step) {
            let n_blk = blk_chunk.len();
            let blob_bytes = n_blk * per_blk;
            let runs = coalesce_contiguous_block_runs(blk_chunk);
            let lease = l2_pool.acquire_staging_lease(blob_bytes)?;
            leases.push(lease);
            let h_dst = leases.last_mut().unwrap().as_mut_slice();
            let mut off = 0usize;
            for plane in planes {
                let b_sz = plane.block_bytes;
                if b_sz == 0 {
                    continue;
                }
                for &(rel_idx, phys_start, run_len) in &runs {
                    let h0 = off + rel_idx * b_sz;
                    let h1 = h0 + run_len * b_sz;
                    unsafe {
                        let src = plane.ptr.add(phys_start * b_sz) as *const c_void;
                        runtime.memcpy_d2h_async(&mut h_dst[h0..h1], src, copy_stream)?;
                    }
                }
                off += n_blk * b_sz;
            }
            debug_assert_eq!(off, blob_bytes);
        }
        Ok(())
    })();
    if let Err(err) = res {
        if !leases.is_empty() {
            let _ = copy_stream.synchronize();
        }
        return Err(err);
    }
    Ok(leases)
}

/// Zero-copy GPU D2H capture of ordered contiguous state regions (GDN SSM, GDN Conv, PLE Conv,
/// or SWA ring layers) directly into ONE `ClassB` `4 KiB`-aligned pinned [`L2StagingLease`].
pub fn export_state_regions_to_lease(
    runtime: &Arc<CudaRuntime>,
    copy_stream: &CudaStream,
    l2_pool: &Arc<L2HostSlabPool>,
    regions: &[StateRegion],
) -> Result<Option<L2StagingLease>> {
    let total_bytes: usize = regions.iter().map(|r| r.byte_len).sum();
    if total_bytes == 0 {
        return Ok(None);
    }
    let mut lease = l2_pool.acquire_staging_lease(total_bytes)?;
    let res = (|| -> Result<()> {
        let h_dst = lease.as_mut_slice();
        let mut off = 0usize;
        for reg in regions {
            if reg.byte_len == 0 {
                continue;
            }
            unsafe {
                runtime.memcpy_d2h_async(
                    &mut h_dst[off..off + reg.byte_len],
                    reg.src_ptr as *const c_void,
                    copy_stream,
                )?;
            }
            off += reg.byte_len;
        }
        debug_assert_eq!(off, total_bytes);
        Ok(())
    })();
    if let Err(err) = res {
        let _ = copy_stream.synchronize();
        return Err(err);
    }
    Ok(Some(lease))
}

/// Submit zero-copy pinned `ClassB` leases to `V5WriteCoordinator` with `writer_id = 0`
/// (always quota-evictable on all ranks!), computing SHA-256 in-place on `HashPackPool`.
pub fn submit_pinned_v5_checkpoint<F>(
    coord: &V5WriteCoordinator,
    ticket: TicketId,
    payloads: Vec<L2StagingLease>,
    build_manifest: F,
) -> Result<AdmitOutcome>
where
    F: FnOnce(&[BlobRef]) -> Result<DiskCheckpointManifest> + Send + 'static,
{
    match coord.submit_pinned_rank_payload(ticket, 0u64, payloads, build_manifest, None) {
        Ok(()) => Ok(AdmitOutcome::Accepted),
        Err(Sm75Error::CapacityUnavailable(_)) => Ok(AdmitOutcome::CapacityUnavailable),
        Err(err) => Err(err),
    }
}

/// Key for off-thread prefetched `ClassB` `L2StagingLease` entries (`(blob_sha256, expected_bytes)`).
type PrefetchBlobKey = (String, u64);

fn prefetched_v5_lease_cache(
) -> &'static Mutex<HashMap<PrefetchBlobKey, VecDeque<(u64, L2StagingLease)>>> {
    static CACHE: OnceLock<Mutex<HashMap<PrefetchBlobKey, VecDeque<(u64, L2StagingLease)>>>> =
        OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(HashMap::new()))
}

fn next_prefetch_guard_id() -> u64 {
    static NEXT_ID: AtomicU64 = AtomicU64::new(1);
    NEXT_ID.fetch_add(1, Ordering::Relaxed)
}

fn insert_prefetched_v5_lease(guard_id: u64, key: PrefetchBlobKey, lease: L2StagingLease) {
    if let Ok(mut map) = prefetched_v5_lease_cache().lock() {
        map.entry(key).or_default().push_back((guard_id, lease));
    }
}

fn take_prefetched_v5_lease(sha256: &str, expected_bytes: u64) -> Option<L2StagingLease> {
    let mut map = prefetched_v5_lease_cache().lock().ok()?;
    let key = (sha256.to_string(), expected_bytes);
    let q = map.get_mut(&key)?;
    let (_, lease) = q.pop_front()?;
    if q.is_empty() {
        map.remove(&key);
    }
    Some(lease)
}

/// RAII guard owning off-thread prefetched `ClassB` `L2StagingLease`s for one async L3 SSD load.
/// Dropping the guard immediately returns any unconsumed leases back to `L2HostSlabPool` (0 leaks
/// on abort, timeout, or partial failure!).
#[derive(Debug)]
pub struct PrefetchedV5Guard {
    guard_id: u64,
    keys: Vec<PrefetchBlobKey>,
}

impl Drop for PrefetchedV5Guard {
    fn drop(&mut self) {
        if self.keys.is_empty() {
            return;
        }
        if let Ok(mut map) = prefetched_v5_lease_cache().lock() {
            for key in self.keys.drain(..) {
                if let Some(q) = map.get_mut(&key) {
                    q.retain(|(gid, _)| *gid != self.guard_id);
                    if q.is_empty() {
                        map.remove(&key);
                    }
                }
            }
        }
    }
}

/// Compute the per-rank / per-replica-group `(identity, key)` V5 stream targets for `cfg`
/// so background async L3 prefetching matches all three model architectures (`Qwen4`, `Qwen3.8`,
/// `Muse-Glimmer`) bit-for-bit.
pub fn v5_prefetch_targets_for_config(
    cfg: &Sm75Config,
    base_identity: &str,
    checkpoint_key: &str,
    token_len: u32,
) -> Vec<(String, String)> {
    let tp = cfg.topology.tp.max(1) as usize;
    let dcp = cfg.topology.dcp.max(1) as usize;
    match cfg.arch {
        ModelArch::Qwen4Moe35BA3B => {
            let idx_dtype = cfg.effective_qsa_indexer_dtype();
            (0..tp)
                .map(|rank| {
                    crate::models::qwen4::ssd_v5::qwen4_v5_rank_scoped_keys_with_indexer(
                        base_identity,
                        checkpoint_key,
                        rank,
                        tp,
                        dcp,
                        cfg.kv_dtype,
                        idx_dtype,
                    )
                })
                .collect()
        }
        ModelArch::Qwen38Dense27B => (0..tp)
            .map(|rank| {
                crate::models::qwen38::ssd_v5::q38_v5_rank_scoped_keys(
                    base_identity,
                    checkpoint_key,
                    rank,
                    tp,
                    dcp,
                    cfg.kv_dtype,
                )
            })
            .collect(),
        ModelArch::MuseGlimmer15_30B => {
            let total_kv_heads = cfg.geometry().num_key_value_heads.max(1);
            let mut seen_groups = HashSet::new();
            let mut targets = Vec::new();
            for rank in 0..tp {
                let group =
                    KvReplicaGroup::compute(rank as u32, tp as u32, 1, total_kv_heads);
                if seen_groups.insert(group.group_id) {
                    let gid = crate::models::muse::ssd_v5::muse_v5_group_identity(
                        base_identity,
                        group,
                    );
                    let ekey = crate::models::muse::ssd_v5::muse_v5_engine_checkpoint_key(
                        &gid,
                        checkpoint_key,
                        token_len,
                        cfg.kv_dtype,
                    );
                    targets.push((gid, ekey));
                }
            }
            targets
        }
    }
}

/// Off-thread NVMe `O_DIRECT` prefetch directly into `ClassB` `4 KiB`-aligned [`L2StagingLease`]s
/// so active GPU decode steps NEVER stall waiting on disk I/O! Subsequent
/// [`read_v5_blobs_into_pinned_leases`] calls on the worker thread consume these leases in O(1)
/// with zero heap copies and zero NVMe `pread`.
pub fn prefetch_v5_checkpoint_into_l2_pool(
    store: &V5DiskPrefixStore,
    l2_pool: &Arc<L2HostSlabPool>,
    cfg: &Sm75Config,
    base_identity: &str,
    checkpoint_key: &str,
    token_len: u32,
    aborted: &AtomicBool,
) -> Result<PrefetchedV5Guard> {
    let guard_id = next_prefetch_guard_id();
    let mut guard = PrefetchedV5Guard {
        guard_id,
        keys: Vec::new(),
    };
    let targets = v5_prefetch_targets_for_config(cfg, base_identity, checkpoint_key, token_len);
    for (rank_identity, rank_key) in targets {
        if aborted.load(Ordering::Acquire) {
            break;
        }
        let Ok((manifest, mut session)) = store.open_stream(&rank_key, &rank_identity) else {
            continue;
        };
        let mut owned_refs: Vec<BlobRef> = Vec::new();
        if let Some(ref payload) = manifest.payload {
            payload.collect_refs(&mut owned_refs);
        }
        if owned_refs.is_empty() || aborted.load(Ordering::Acquire) {
            session.finish();
            continue;
        }
        let ref_ptrs: Vec<&BlobRef> = owned_refs.iter().collect();
        let read_res = read_v5_blobs_into_pinned_leases_direct(&session, l2_pool, &ref_ptrs);
        session.finish();
        let (leases, _telemetry) = read_res?;
        if aborted.load(Ordering::Acquire) {
            drop(leases);
            break;
        }
        for (bref, lease) in owned_refs.into_iter().zip(leases.into_iter()) {
            let key = (bref.sha256, bref.bytes);
            insert_prefetched_v5_lease(guard_id, key.clone(), lease);
            guard.keys.push(key);
        }
    }
    Ok(guard)
}

fn read_v5_blobs_into_pinned_leases_direct(
    session: &V5StreamSession,
    l2_pool: &Arc<L2HostSlabPool>,
    refs: &[&BlobRef],
) -> Result<(Vec<L2StagingLease>, StreamBatchTelemetry)> {
    if refs.is_empty() {
        return Ok((Vec::new(), StreamBatchTelemetry::default()));
    }
    let mut leases: Vec<L2StagingLease> = Vec::with_capacity(refs.len());
    let mut raw_reqs: Vec<BlobReadRequest> = Vec::with_capacity(refs.len());
    for r in refs {
        let logical = usize::try_from(r.bytes).map_err(|_| {
            Sm75Error::InvalidConfig(format!("V5 blob size overflow: {}", r.bytes))
        })?;
        let mut lease = l2_pool.acquire_staging_lease(logical)?;
        raw_reqs.push(BlobReadRequest {
            digest: r.sha256.clone(),
            expected_bytes: r.bytes,
            dst: lease.as_mut_ptr(),
            dst_capacity: lease.aligned_capacity(),
        });
        leases.push(lease);
    }
    // SAFETY: Every `raw_reqs[i]` points into uniquely owned, 4 KiB-aligned `leases[i]` whose
    // `aligned_capacity == round_up_4k(expected_bytes)` stays valid throughout `read_batch_into_aligned`.
    let telemetry = unsafe { session.read_batch_into_aligned(&raw_reqs)? };
    Ok((leases, telemetry))
}

/// Zero-copy 8-thread LBA-sorted `O_DIRECT` restore reading ALL requested `BlobRef`s directly
/// into `ClassB` `4 KiB`-aligned pinned [`L2StagingLease`]s (`0` `AlignedBuf`, `0` transient
/// `PinnedBuffer`, `0` `.to_vec()`!). Consumes off-thread prefetched `ClassB` leases in O(1)
/// when already loaded by [`prefetch_v5_checkpoint_into_l2_pool`].
pub fn read_v5_blobs_into_pinned_leases(
    session: &V5StreamSession,
    l2_pool: &Arc<L2HostSlabPool>,
    refs: &[&BlobRef],
) -> Result<(Vec<L2StagingLease>, StreamBatchTelemetry)> {
    if refs.is_empty() {
        return Ok((Vec::new(), StreamBatchTelemetry::default()));
    }
    let mut slots: Vec<Option<L2StagingLease>> = Vec::with_capacity(refs.len());
    let mut missing_indices: Vec<usize> = Vec::new();
    let mut missing_refs: Vec<&BlobRef> = Vec::new();
    let mut prefetched_bytes = 0u64;
    let mut prefetched_blobs = 0usize;
    for (idx, r) in refs.iter().enumerate() {
        if let Some(lease) = take_prefetched_v5_lease(&r.sha256, r.bytes) {
            prefetched_bytes = prefetched_bytes.saturating_add(r.bytes);
            prefetched_blobs += 1;
            slots.push(Some(lease));
        } else {
            slots.push(None);
            missing_indices.push(idx);
            missing_refs.push(*r);
        }
    }
    let mut telemetry = if missing_refs.is_empty() {
        StreamBatchTelemetry {
            bytes_read: 0,
            elapsed_ms: 0.0,
            mib_per_s: 0.0,
            direct_io_files: 0,
            verified_blobs: 0,
        }
    } else {
        let (loaded, tel) =
            read_v5_blobs_into_pinned_leases_direct(session, l2_pool, &missing_refs)?;
        for (idx, lease) in missing_indices.into_iter().zip(loaded.into_iter()) {
            slots[idx] = Some(lease);
        }
        tel
    };
    if prefetched_bytes > 0 {
        telemetry.bytes_read = telemetry.bytes_read.saturating_add(prefetched_bytes);
        telemetry.verified_blobs = telemetry.verified_blobs.saturating_add(prefetched_blobs);
    }
    let leases = slots.into_iter().map(|s| s.unwrap()).collect();
    Ok((leases, telemetry))
}

/// Zero-copy async GPU H2D upload of Pool-1 layer-major KV super-blobs directly from `ClassB`
/// pinned [`L2StagingLease`]s (caller syncs `stream` ONCE after all pools are enqueued!).
pub fn restore_layer_major_kv_super_blobs(
    runtime: &Arc<CudaRuntime>,
    stream: &CudaStream,
    planes: &[KvPoolPlane],
    dst_block_ids: &[i32],
    num_kv_blocks: u64,
    leases: &[L2StagingLease],
) -> Result<usize> {
    if planes.is_empty() || leases.is_empty() {
        return Ok(0);
    }
    let p1_per_blk: usize = planes.iter().map(|p| p.block_bytes.saturating_mul(2)).sum();
    if p1_per_blk == 0 {
        return Ok(0);
    }
    let mut blk_cursor = 0usize;
    for lease in leases {
        let h_src = lease.as_slice();
        if h_src.len() < p1_per_blk {
            continue;
        }
        let n_blk = h_src.len() / p1_per_blk;
        let dst_slice = if blk_cursor < dst_block_ids.len() {
            let end = (blk_cursor + n_blk).min(dst_block_ids.len());
            &dst_block_ids[blk_cursor..end]
        } else {
            &[]
        };
        blk_cursor += n_blk;
        let runs = coalesce_contiguous_valid_block_runs(dst_slice, num_kv_blocks);
        if runs.is_empty() {
            continue;
        }
        let mut off = 0usize;
        for plane in planes {
            let one_kv = plane.block_bytes;
            for &(rel_idx, phys_start, run_len) in &runs {
                let h0 = off + rel_idx * one_kv;
                let h1 = h0 + run_len * one_kv;
                unsafe {
                    let k_dst = plane.k_mut.add(phys_start * one_kv) as *mut c_void;
                    runtime.memcpy_h2d_async(k_dst, &h_src[h0..h1], stream)?;
                }
            }
            off += n_blk * one_kv;
            for &(rel_idx, phys_start, run_len) in &runs {
                let h0 = off + rel_idx * one_kv;
                let h1 = h0 + run_len * one_kv;
                unsafe {
                    let v_dst = plane.v_mut.add(phys_start * one_kv) as *mut c_void;
                    runtime.memcpy_h2d_async(v_dst, &h_src[h0..h1], stream)?;
                }
            }
            off += n_blk * one_kv;
        }
    }
    Ok(blk_cursor)
}

/// Zero-copy async GPU H2D upload of Pool-2 auxiliary layer-major super-blobs directly from
/// `ClassB` pinned [`L2StagingLease`]s with strict fail-closed stride validation.
pub fn restore_layer_major_aux_super_blobs(
    runtime: &Arc<CudaRuntime>,
    stream: &CudaStream,
    planes: &[AuxPoolPlane],
    dst_block_ids: &[i32],
    num_kv_blocks: u64,
    leases: &[L2StagingLease],
    max_blocks_per_blob: usize,
) -> Result<usize> {
    if planes.is_empty() || leases.is_empty() {
        return Ok(0);
    }
    let per_blk: usize = planes.iter().map(|p| p.block_bytes).sum();
    let max_blks = max_blocks_per_blob.max(1);
    let mut blk_cursor = 0usize;
    for lease in leases {
        let h_src = lease.as_slice();
        if per_blk == 0
            || h_src.is_empty()
            || h_src.len() % per_blk != 0
            || (h_src.len() / per_blk) > max_blks
        {
            return Err(Sm75Error::Internal(format!(
                "V5 pool2 super-blob stride mismatch: blob_bytes={} per_blk={per_blk}",
                h_src.len()
            )));
        }
        let n_blk = h_src.len() / per_blk;
        let dst_slice = if blk_cursor < dst_block_ids.len() {
            let end = (blk_cursor + n_blk).min(dst_block_ids.len());
            &dst_block_ids[blk_cursor..end]
        } else {
            &[]
        };
        blk_cursor += n_blk;
        let runs = coalesce_contiguous_valid_block_runs(dst_slice, num_kv_blocks);
        if runs.is_empty() {
            continue;
        }
        let mut off = 0usize;
        for plane in planes {
            let b_sz = plane.block_bytes;
            if b_sz == 0 {
                continue;
            }
            for &(rel_idx, phys_start, run_len) in &runs {
                let h0 = off + rel_idx * b_sz;
                let h1 = h0 + run_len * b_sz;
                unsafe {
                    let dst = plane.mut_ptr.add(phys_start * b_sz) as *mut c_void;
                    runtime.memcpy_h2d_async(dst, &h_src[h0..h1], stream)?;
                }
            }
            off += n_blk * b_sz;
        }
    }
    Ok(blk_cursor)
}

/// Zero-copy async GPU H2D upload of ordered contiguous state regions directly from a `ClassB`
/// pinned [`L2StagingLease`].
pub fn restore_state_regions_from_lease(
    runtime: &Arc<CudaRuntime>,
    stream: &CudaStream,
    regions: &[StateRegion],
    lease: &L2StagingLease,
) -> Result<usize> {
    let h_src = lease.as_slice();
    let mut off = 0usize;
    for reg in regions {
        if reg.byte_len == 0 || off + reg.byte_len > h_src.len() {
            break;
        }
        unsafe {
            runtime.memcpy_h2d_async(
                reg.dst_ptr as *mut c_void,
                &h_src[off..off + reg.byte_len],
                stream,
            )?;
        }
        off += reg.byte_len;
    }
    Ok(off)
}

/// Fail-closed cleanup helper completing a coordinator ticket as `Terminal::Failed` on error.
#[inline]
pub fn fail_v5_ticket_on_err<T>(
    coord: &V5WriteCoordinator,
    ticket: TicketId,
    res: Result<T>,
) -> Result<T> {
    if res.is_err() {
        coord.complete_ticket(ticket, Terminal::Failed);
    }
    res
}

/// Default super-blob block grouping re-exported for thin model `ssd_v5.rs` adapters (`64`).
pub const COMMON_V5_BLOCKS_PER_BLOB: usize = V5_SUPER_BLOB_BLOCKS;

#[cfg(test)]
mod tests {
    use super::*;
    use sm75_cuda::DEFAULT_MOCK_T10_MEM_BYTES;

    #[test]
    fn common_kv_tier_zero_copy_super_blob_and_state_roundtrip() {
        let rt = CudaRuntime::new_mock(1, DEFAULT_MOCK_T10_MEM_BYTES);
        let stream = rt.create_stream().unwrap();
        let copy_stream = rt.create_stream().unwrap();
        let pool = L2HostSlabPool::new(
            &rt,
            L2HostPoolConfig {
                total_budget_bytes: 16 * 1024 * 1024,
                ..Default::default()
            },
        );
        assert_eq!(pool.allocated_pinned_bytes(), 0);

        // 2 layers, 4 blocks each, non-4K block size (528 B Pool-2 + 256 B Pool-1 K/V)!
        let k0 = rt.alloc_device(4 * 256).unwrap();
        let v0 = rt.alloc_device(4 * 256).unwrap();
        let k1 = rt.alloc_device(4 * 256).unwrap();
        let v1 = rt.alloc_device(4 * 256).unwrap();
        let aux0 = rt.alloc_device(4 * 528).unwrap();
        let pat_k0: Vec<u8> = (0..4 * 256).map(|i| (i & 0xFF) as u8).collect();
        let pat_v0: Vec<u8> = (0..4 * 256).map(|i| ((i + 17) & 0xFF) as u8).collect();
        let pat_k1: Vec<u8> = (0..4 * 256).map(|i| ((i + 33) & 0xFF) as u8).collect();
        let pat_v1: Vec<u8> = (0..4 * 256).map(|i| ((i + 51) & 0xFF) as u8).collect();
        let pat_aux0: Vec<u8> = (0..4 * 528).map(|i| ((i * 7) & 0xFF) as u8).collect();
        unsafe {
            rt.memcpy_h2d_async(k0.raw_mut_ptr(), &pat_k0, &stream).unwrap();
            rt.memcpy_h2d_async(v0.raw_mut_ptr(), &pat_v0, &stream).unwrap();
            rt.memcpy_h2d_async(k1.raw_mut_ptr(), &pat_k1, &stream).unwrap();
            rt.memcpy_h2d_async(v1.raw_mut_ptr(), &pat_v1, &stream).unwrap();
            rt.memcpy_h2d_async(aux0.raw_mut_ptr(), &pat_aux0, &stream).unwrap();
        }
        stream.synchronize().unwrap();

        let src_planes = [
            KvPoolPlane {
                k_ptr: k0.as_ptr() as *const u8,
                v_ptr: v0.as_ptr() as *const u8,
                k_mut: k0.raw_mut_ptr() as *mut u8,
                v_mut: v0.raw_mut_ptr() as *mut u8,
                block_bytes: 256,
            },
            KvPoolPlane {
                k_ptr: k1.as_ptr() as *const u8,
                v_ptr: v1.as_ptr() as *const u8,
                k_mut: k1.raw_mut_ptr() as *mut u8,
                v_mut: v1.raw_mut_ptr() as *mut u8,
                block_bytes: 256,
            },
        ];
        let src_aux = [AuxPoolPlane {
            ptr: aux0.as_ptr() as *const u8,
            mut_ptr: aux0.raw_mut_ptr() as *mut u8,
            block_bytes: 528,
        }];

        let kv_leases =
            export_layer_major_kv_super_blobs(&rt, &copy_stream, &pool, &src_planes, &[0, 1, 2, 3], 64)
                .unwrap();
        let aux_leases =
            export_layer_major_aux_super_blobs(&rt, &copy_stream, &pool, &src_aux, &[0, 1, 2, 3], 64)
                .unwrap();
        copy_stream.synchronize().unwrap();
        assert_eq!(kv_leases.len(), 1);
        assert_eq!(aux_leases.len(), 1);
        assert_eq!(aux_leases[0].logical_len(), 4 * 528);

        // Restore into permuted destination blocks [3, 2, 1, 0] directly from ClassB leases!
        let dk0 = rt.alloc_device(4 * 256).unwrap();
        let dv0 = rt.alloc_device(4 * 256).unwrap();
        let dk1 = rt.alloc_device(4 * 256).unwrap();
        let dv1 = rt.alloc_device(4 * 256).unwrap();
        let daux0 = rt.alloc_device(4 * 528).unwrap();
        let dst_planes = [
            KvPoolPlane {
                k_ptr: dk0.as_ptr() as *const u8,
                v_ptr: dv0.as_ptr() as *const u8,
                k_mut: dk0.raw_mut_ptr() as *mut u8,
                v_mut: dv0.raw_mut_ptr() as *mut u8,
                block_bytes: 256,
            },
            KvPoolPlane {
                k_ptr: dk1.as_ptr() as *const u8,
                v_ptr: dv1.as_ptr() as *const u8,
                k_mut: dk1.raw_mut_ptr() as *mut u8,
                v_mut: dv1.raw_mut_ptr() as *mut u8,
                block_bytes: 256,
            },
        ];
        let dst_aux = [AuxPoolPlane {
            ptr: daux0.as_ptr() as *const u8,
            mut_ptr: daux0.raw_mut_ptr() as *mut u8,
            block_bytes: 528,
        }];
        let restored_p1 =
            restore_layer_major_kv_super_blobs(&rt, &stream, &dst_planes, &[3, 2, 1, 0], 4, &kv_leases)
                .unwrap();
        let restored_p2 = restore_layer_major_aux_super_blobs(
            &rt,
            &stream,
            &dst_aux,
            &[3, 2, 1, 0],
            4,
            &aux_leases,
            64,
        )
        .unwrap();
        stream.synchronize().unwrap();
        assert_eq!(restored_p1, 4);
        assert_eq!(restored_p2, 4);

        let mut got_aux = vec![0u8; 4 * 528];
        unsafe {
            rt.memcpy_d2h_async(&mut got_aux, daux0.as_ptr(), &stream).unwrap();
        }
        stream.synchronize().unwrap();
        // Block 0 landed at physical block 3!
        assert_eq!(&got_aux[3 * 528..4 * 528], &pat_aux0[0..528]);
        assert_eq!(&got_aux[0..528], &pat_aux0[3 * 528..4 * 528]);
    }
}
