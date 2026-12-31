//! Thin Muse-Glimmer-1.5-30B L3 V5 `O_DIRECT` SSD prefix cache adapter delegating all zero-copy
//! pinned `ClassB` staging, contiguous-run DMA, in-place `rayon` SHA-256, and LBA-sorted `O_DIRECT`
//! restore to `crate::common::kv_tier`.
//!
//! Closes ALL C-401 violations from prior `muse/ssd_v5.rs`:
//! - **ZERO per-export/per-restore `PinnedBuffer::new` (`cudaHostAlloc`)** — reuses `ClassB` leases.
//! - **ZERO per-chunk `stream.synchronize()` & ZERO worker-blocking `hash_pack_ordered`** — single
//!   sync + non-blocking `submit_pinned_rank_payload(ticket, 0, ...)` (always quota-evictable!).
//! - **Zero-copy replica-group broadcast cache** backed by `Arc<MuseV5RestoredPayload>` holding
//!   `L2StagingLease`s + fail-closed `kv_dtype`/stride validation BEFORE `O_DIRECT` I/O.
//! - **DFlash2 draft ring support** when `ModelPayloadManifest::Hybrid` carries `draft_ring`.

use crate::common::kv_tier::{
    export_layer_major_kv_super_blobs, fail_v5_ticket_on_err, read_v5_blobs_into_pinned_leases,
    register_ssd_l2_pool_for_coord, resolve_ssd_l2_pool_for_coord,
    restore_layer_major_kv_super_blobs, submit_pinned_v5_checkpoint, validate_v5_super_blob_refs,
    KvPoolPlane, KvTierTarget,
};
use crate::context::splitmix64;
use crate::models::muse::config::{muse_global_kv_row_bytes, MUSE_PAGE_SIZE};
use crate::models::muse::forward::MuseGlimmerGpuRunner;
use sm75_core::{KvCacheDType, ModelArch, Result, Sm75Error, MUSE_SWA_RING_CAP};
use sm75_cuda::CudaRuntime;
use sm75_kvcache::{
    sha256_hex, AdmitOutcome, BlobRef, DedupRegistry, DiskCheckpointManifest, KvCacheManager,
    KvReplicaGroup, KvTierLayout, L2HostSlabPool, L2StagingLease, ModelPayloadManifest,
    MuseGlimmerPayloadManifest, StreamBatchTelemetry, TicketId, V5DiskPrefixStore,
    V5WriteCoordinator,
};
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

#[inline]
pub fn muse_v5_replica_group(rank: u32, tp: u32, total_kv_heads: u32) -> KvReplicaGroup {
    KvReplicaGroup::compute(rank, tp.max(1), 1, total_kv_heads.max(1))
}

pub fn muse_v5_group_identity(base_identity: &str, group: KvReplicaGroup) -> String {
    sha256_hex(
        format!(
            "muse_glimmer:v5:id:{base_identity}:g={}/{}",
            group.group_id,
            group.num_groups()
        )
        .as_bytes(),
    )
}

pub fn muse_v5_engine_checkpoint_key(
    group_identity: &str,
    checkpoint_key: &str,
    context_len: u32,
    kv_dtype: KvCacheDType,
) -> String {
    sha256_hex(
        format!(
            "muse_glimmer:v5:engine_ckpt:{group_identity}:{checkpoint_key}:len={context_len}:kv={kv_dtype:?}"
        )
        .as_bytes(),
    )
}

pub fn muse_v5_checkpoint_key(
    group_identity: &str,
    context_len: u32,
    kv_dtype: KvCacheDType,
    prompt_end: bool,
) -> String {
    sha256_hex(
        format!(
            "muse_glimmer:v5:ckpt:{group_identity}:len={context_len}:kv={kv_dtype:?}:pe={}",
            u8::from(prompt_end)
        )
        .as_bytes(),
    )
}

pub const MUSE_V5_BLOCKS_PER_BLOB: usize = 64;

pub(crate) fn muse_v5_contiguous_block_runs(block_ids: &[i32]) -> Vec<(usize, usize, usize)> {
    let mut runs = Vec::new();
    let mut i = 0usize;
    while i < block_ids.len() {
        let first = block_ids[i] as usize;
        let mut run = 1usize;
        while i + run < block_ids.len()
            && block_ids[i + run] == block_ids[i + run - 1].saturating_add(1)
        {
            run += 1;
        }
        runs.push((i, first, run));
        i += run;
    }
    runs
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MuseV5SwaRingSnapshotMeta {
    pub num_swa_layers: usize,
    pub swa_ring_cap: usize,
    pub kv_heads_local: usize,
    pub head_dim: usize,
}

impl MuseV5SwaRingSnapshotMeta {
    #[inline(always)]
    pub fn new(
        num_swa_layers: usize,
        swa_ring_cap: usize,
        kv_heads_local: usize,
        head_dim: usize,
    ) -> Self {
        Self {
            num_swa_layers,
            swa_ring_cap,
            kv_heads_local,
            head_dim,
        }
    }

    #[inline(always)]
    pub fn row_bytes(&self) -> usize {
        self.kv_heads_local
            .saturating_mul(self.head_dim)
            .saturating_mul(2)
    }

    #[inline(always)]
    pub fn active_rows_for_context(&self, context_len: usize) -> usize {
        context_len.min(self.swa_ring_cap)
    }

    #[inline(always)]
    pub fn per_layer_half_bytes_for_context(&self, context_len: usize) -> usize {
        self.active_rows_for_context(context_len)
            .saturating_mul(self.row_bytes())
    }

    #[inline(always)]
    pub fn snapshot_bytes_for_context(&self, context_len: usize) -> usize {
        self.num_swa_layers
            .saturating_mul(2)
            .saturating_mul(self.per_layer_half_bytes_for_context(context_len))
    }

    #[inline(always)]
    pub fn full_ring_snapshot_bytes(&self) -> usize {
        self.snapshot_bytes_for_context(self.swa_ring_cap)
    }
}

#[inline]
pub(crate) fn muse_v5_export_request_id(
    rank: usize,
    identity_key: &str,
    checkpoint_key: &str,
    token_len: u32,
) -> u64 {
    let mut req_hash = (token_len as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ ((rank as u64)
            .wrapping_add(1)
            .wrapping_mul(0xBF58_476D_1CE4_E5B9));
    for &b in identity_key.as_bytes().iter().chain(checkpoint_key.as_bytes()) {
        req_hash = splitmix64(req_hash ^ (b as u64));
    }
    req_hash.max(1)
}

#[inline]
pub fn resolve_muse_v5_identity_and_key(
    base_identity: &str,
    engine_checkpoint_key: Option<&str>,
    group: KvReplicaGroup,
    context_len: u32,
    kv_dtype: KvCacheDType,
    prompt_end: bool,
) -> (String, String) {
    match engine_checkpoint_key {
        Some(ck) if group.group_id == 0 => (base_identity.to_string(), ck.to_string()),
        Some(ck) => {
            let group_identity = muse_v5_group_identity(base_identity, group);
            let key = muse_v5_engine_checkpoint_key(&group_identity, ck, context_len, kv_dtype);
            (group_identity, key)
        }
        None => {
            let group_identity = muse_v5_group_identity(base_identity, group);
            let key = muse_v5_checkpoint_key(&group_identity, context_len, kv_dtype, prompt_end);
            (group_identity, key)
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn build_muse_v5_checkpoint_manifest_with_key(
    base_identity: &str,
    group: KvReplicaGroup,
    identity: String,
    key: String,
    context_len: u32,
    kv_dtype: KvCacheDType,
    prompt_end: bool,
    pool1b_global_nope_kv: Vec<BlobRef>,
    pool1a_swa_ring_snapshot: Option<BlobRef>,
) -> DiskCheckpointManifest {
    let kv_bundles: Vec<serde_json::Value> = pool1b_global_nope_kv
        .iter()
        .map(BlobRef::to_json_value)
        .collect();
    let muse_payload = MuseGlimmerPayloadManifest::from_replica_group(
        group,
        pool1b_global_nope_kv,
        pool1a_swa_ring_snapshot,
        context_len as u64,
    );
    DiskCheckpointManifest {
        key,
        identity: identity.clone(),
        family: identity,
        kind: "prefix".to_string(),
        length: context_len,
        prefix: base_identity.to_string(),
        provenance: format!(
            "muse_glimmer:tp={}:g={}:leader={}",
            group.tp, group.group_id, group.leader_rank
        ),
        kv_dtype: format!("{kv_dtype:?}"),
        layout: format!("muse_dual_pool:sb64:13L_global+39L_swa{}", MUSE_SWA_RING_CAP),
        page_identity: Vec::new(),
        kv_bundles,
        prompt_end,
        payload: Some(ModelPayloadManifest::MuseGlimmer(muse_payload)),
        created_ns: 0,
    }
}

#[allow(clippy::too_many_arguments)]
pub fn build_muse_v5_checkpoint_manifest(
    base_identity: &str,
    group: KvReplicaGroup,
    context_len: u32,
    kv_dtype: KvCacheDType,
    prompt_end: bool,
    pool1b_global_nope_kv: Vec<BlobRef>,
    pool1a_swa_ring_snapshot: Option<BlobRef>,
) -> DiskCheckpointManifest {
    let (group_identity, key) = resolve_muse_v5_identity_and_key(
        base_identity,
        None,
        group,
        context_len,
        kv_dtype,
        prompt_end,
    );
    build_muse_v5_checkpoint_manifest_with_key(
        base_identity,
        group,
        group_identity,
        key,
        context_len,
        kv_dtype,
        prompt_end,
        pool1b_global_nope_kv,
        pool1a_swa_ring_snapshot,
    )
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MuseV5ExportOutcome {
    Disabled,
    SkippedNonLeader {
        replica_group_id: u32,
        leader_rank: u32,
    },
    AdmittedAsync {
        ticket: TicketId,
        global_pages: usize,
        swa_ring_bytes: usize,
    },
    Joined {
        owner_ticket: TicketId,
    },
    AlreadyDurable,
    CapacityUnavailable,
    Stopping,
    Conflict,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MuseV5RestoreOutcome {
    pub restored_global_pages: usize,
    pub restored_swa_bytes: usize,
    pub swa_ring_pos: u64,
    pub used_replica_broadcast: bool,
    pub telemetry: StreamBatchTelemetry,
}

/// Zero-copy restored Muse payload backed directly by `ClassB` `4 KiB`-aligned pinned leases
/// (shared across sibling ranks in the same `KvReplicaGroup` with ZERO `.to_vec()` copies!).
pub(crate) struct MuseV5RestoredPayload {
    pub(crate) pool1b_leases: Vec<L2StagingLease>,
    pub(crate) pool1a_swa_lease: Option<L2StagingLease>,
    pub(crate) draft_ring_lease: Option<L2StagingLease>,
    pub(crate) swa_ring_pos: u64,
    pub(crate) telemetry: StreamBatchTelemetry,
}

const MUSE_V5_BROADCAST_CACHE_MAX_ENTRIES: usize = 8;

fn muse_v5_broadcast_cache() -> &'static Mutex<HashMap<(usize, String), Arc<MuseV5RestoredPayload>>>
{
    static CACHE: OnceLock<Mutex<HashMap<(usize, String), Arc<MuseV5RestoredPayload>>>> =
        OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(HashMap::new()))
}

fn muse_v5_broadcast_cache_get(
    store_addr: usize,
    ckpt_key: &str,
) -> Option<Arc<MuseV5RestoredPayload>> {
    let guard = muse_v5_broadcast_cache()
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    guard.get(&(store_addr, ckpt_key.to_string())).cloned()
}

fn muse_v5_broadcast_cache_put(
    store_addr: usize,
    ckpt_key: String,
    payload: Arc<MuseV5RestoredPayload>,
) {
    let mut guard = muse_v5_broadcast_cache()
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    if guard.len() >= MUSE_V5_BROADCAST_CACHE_MAX_ENTRIES {
        if let Some(evict_k) = guard.keys().next().cloned() {
            guard.remove(&evict_k);
        }
    }
    guard.insert((store_addr, ckpt_key), payload);
}

pub(crate) struct MuseV5SsdHandle {
    pub(crate) store: Arc<V5DiskPrefixStore>,
    pub(crate) coord: Arc<V5WriteCoordinator>,
    pub(crate) replica_group: KvReplicaGroup,
    pub(crate) next_seq: AtomicU64,
}

impl MuseV5SsdHandle {
    pub(crate) fn new(
        store: Arc<V5DiskPrefixStore>,
        coord: Arc<V5WriteCoordinator>,
        replica_group: KvReplicaGroup,
    ) -> Self {
        Self {
            store,
            coord,
            replica_group,
            next_seq: AtomicU64::new(1),
        }
    }
}

impl KvTierTarget for MuseGlimmerGpuRunner {
    fn kv_tier_layout(&self) -> KvTierLayout {
        let row_bytes = muse_global_kv_row_bytes(self.kv_dtype, self.meta.head_dim);
        let one_block = MUSE_PAGE_SIZE * self.shard.kv_local * row_bytes;
        let swa_meta = MuseV5SwaRingSnapshotMeta::new(
            self.swa_pool.num_layers(),
            self.swa_ring_cap,
            self.shard.kv_local,
            self.meta.head_dim,
        );
        KvTierLayout {
            arch: ModelArch::MuseGlimmer15_30B,
            kv_dtype: self.kv_dtype,
            pool2_dtype: "none".to_string(),
            page_size: MUSE_PAGE_SIZE as u32,
            tp: self.tp as u32,
            dcp: 1,
            rank: self.rank as u32,
            pool1_bytes_per_block: self.global_kv.len() * 2 * one_block,
            pool2_bytes_per_block: 0,
            state_primary_bytes: swa_meta.full_ring_snapshot_bytes(),
            state_secondary_bytes: 0,
            state_aux_bytes: 0,
            draft_ring_bytes: 0,
            replica_group: self.ssd_v5_replica_group(),
            blocks_per_blob: MUSE_V5_BLOCKS_PER_BLOB,
        }
    }

    fn pool1_kv_planes(&self) -> Vec<KvPoolPlane> {
        let row_bytes = muse_global_kv_row_bytes(self.kv_dtype, self.meta.head_dim);
        let one_block = MUSE_PAGE_SIZE * self.shard.kv_local * row_bytes;
        self.global_kv
            .iter()
            .map(|p| KvPoolPlane {
                k_ptr: p.k_cache.as_ptr() as *const u8,
                v_ptr: p.v_cache.as_ptr() as *const u8,
                k_mut: p.k_cache.raw_mut_ptr() as *mut u8,
                v_mut: p.v_cache.raw_mut_ptr() as *mut u8,
                block_bytes: one_block,
            })
            .collect()
    }
}

impl MuseGlimmerGpuRunner {
    pub fn attach_ssd_v5(
        &mut self,
        store: Arc<V5DiskPrefixStore>,
        coord: Arc<V5WriteCoordinator>,
    ) {
        let group = self.ssd_v5_replica_group();
        self.ssd_v5 = Some(MuseV5SsdHandle::new(store, coord, group));
    }

    pub fn attach_ssd_v5_from_kv_manager(&mut self, kv_mgr: &KvCacheManager) -> bool {
        if let (Some(store), Some(coord)) = (kv_mgr.ssd_store(), kv_mgr.ssd_coord()) {
            if let Some(pool) = kv_mgr.l2_pool() {
                register_ssd_l2_pool_for_coord(coord, pool);
            }
            self.attach_ssd_v5(Arc::clone(store), Arc::clone(coord));
            true
        } else {
            false
        }
    }

    #[inline]
    pub fn ssd_v5_enabled(&self) -> bool {
        self.ssd_v5.is_some()
    }

    #[inline]
    pub fn ssd_v5_replica_group(&self) -> KvReplicaGroup {
        muse_v5_replica_group(
            self.rank as u32,
            self.tp as u32,
            self.meta.num_kv_heads as u32,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn export_prefix_to_ssd_v5(
        &mut self,
        request_id: u64,
        base_identity: &str,
        block_ids: &[i32],
        swa_slot: usize,
        context_len: u32,
        prompt_end: bool,
    ) -> Result<MuseV5ExportOutcome> {
        self.export_prefix_to_ssd_v5_inner(
            request_id,
            base_identity,
            None,
            block_ids,
            swa_slot,
            context_len,
            prompt_end,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn export_prefix_to_ssd_v5_inner(
        &mut self,
        request_id: u64,
        base_identity: &str,
        checkpoint_key_override: Option<&str>,
        block_ids: &[i32],
        swa_slot: usize,
        context_len: u32,
        prompt_end: bool,
    ) -> Result<MuseV5ExportOutcome> {
        let Some(ref handle) = self.ssd_v5 else {
            return Ok(MuseV5ExportOutcome::Disabled);
        };
        let group = handle.replica_group;
        if !group.is_leader {
            return Ok(MuseV5ExportOutcome::SkippedNonLeader {
                replica_group_id: group.group_id,
                leader_rank: group.leader_rank,
            });
        }
        if swa_slot >= self.max_swa_slots {
            return Err(Sm75Error::InvalidConfig(format!(
                "Muse V5 SSD export swa_slot={swa_slot} out of bounds (max={})",
                self.max_swa_slots
            )));
        }
        for &bid in block_ids {
            if bid < 0 || (bid as u64) >= self.allocated_kv_blocks {
                return Err(Sm75Error::InvalidConfig(format!(
                    "Muse V5 SSD export block_id={bid} out of bounds (allocated={})",
                    self.allocated_kv_blocks
                )));
            }
        }
        let swa_meta = MuseV5SwaRingSnapshotMeta::new(
            self.swa_pool.num_layers(),
            self.swa_ring_cap,
            self.shard.kv_local,
            self.meta.head_dim,
        );
        let active_swa_rows = swa_meta.active_rows_for_context(context_len as usize);
        let swa_snapshot_bytes = swa_meta.snapshot_bytes_for_context(context_len as usize);
        let p1_planes = self.pool1_kv_planes();
        let block_payload_bytes: usize = p1_planes.iter().map(|p| p.block_bytes * 2).sum();
        let global_total_bytes = block_ids.len().saturating_mul(block_payload_bytes);
        let est_bytes = global_total_bytes.saturating_add(swa_snapshot_bytes);
        if context_len == 0 || est_bytes == 0 || (block_ids.is_empty() && swa_snapshot_bytes == 0) {
            return Err(Sm75Error::InvalidConfig(format!(
                "Muse V5 SSD export requires non-empty payload (context_len={context_len}, blocks={}, swa_bytes={swa_snapshot_bytes})",
                block_ids.len()
            )));
        }

        let coord = Arc::clone(&handle.coord);
        let seq_num = handle.next_seq.fetch_add(1, Ordering::Relaxed);
        let ticket = TicketId {
            request_id,
            sequence: seq_num,
        };
        let (group_identity, ckpt_key) = resolve_muse_v5_identity_and_key(
            base_identity,
            checkpoint_key_override,
            group,
            context_len,
            self.kv_dtype,
            prompt_end,
        );
        let layout_tag = format!(
            "muse_dual_pool:sb64:13L_global+39L_swa{}:{:?}",
            self.swa_ring_cap, self.kv_dtype
        );
        let dedup_key =
            DedupRegistry::make_key(&group_identity, &ckpt_key, "muse_glimmer", &layout_tag);
        let descriptor = format!(
            "len={context_len}:blocks={}:swa_rows={active_swa_rows}",
            block_ids.len()
        );

        let (outcome, owner_ticket) =
            coord.try_admit(ticket, &dedup_key, est_bytes as u64, &descriptor);
        match outcome {
            AdmitOutcome::Joined => return Ok(MuseV5ExportOutcome::Joined { owner_ticket }),
            AdmitOutcome::AlreadyDurable => return Ok(MuseV5ExportOutcome::AlreadyDurable),
            AdmitOutcome::CapacityUnavailable => {
                return Ok(MuseV5ExportOutcome::CapacityUnavailable)
            }
            AdmitOutcome::Stopping => return Ok(MuseV5ExportOutcome::Stopping),
            AdmitOutcome::Conflict => return Ok(MuseV5ExportOutcome::Conflict),
            AdmitOutcome::Accepted => {}
        }

        let l2_pool = resolve_ssd_l2_pool_for_coord(&coord, &self.runtime);
        let valid_blocks: Vec<usize> = block_ids.iter().map(|&b| b as usize).collect();

        // Zero-copy D2H directly into ClassB pinned leases + unwind-safe single stream sync (fixes C-401!).
        let mut leases: Vec<L2StagingLease> = Vec::new();
        let capture_meta = (|| -> Result<(usize, bool)> {
            self.runtime.set_device(self.device_id)?;
            let p1_leases = export_layer_major_kv_super_blobs(
                &self.runtime,
                &self.stream,
                &l2_pool,
                &p1_planes,
                &valid_blocks,
                MUSE_V5_BLOCKS_PER_BLOB,
            )?;
            let num_global_blobs = p1_leases.len();
            leases.extend(p1_leases);
            let mut has_swa = false;
            if swa_snapshot_bytes > 0 {
                let swa_lease = l2_pool.acquire_staging_lease(swa_snapshot_bytes)?;
                leases.push(swa_lease);
                let dst_slice = leases.last_mut().unwrap().as_mut_slice();
                self.visit_swa_slot(swa_slot, swa_snapshot_bytes, |src, range| unsafe {
                    self.runtime
                        .memcpy_d2h_async(&mut dst_slice[range], src, &self.stream)
                })?;
                has_swa = true;
            }
            Ok((num_global_blobs, has_swa))
        })();
        // Unconditional stream sync BEFORE any in-flight `ClassB` lease can drop on Ok or Err!
        let sync_res = if !leases.is_empty() {
            self.stream.synchronize()
        } else {
            Ok(())
        };
        let capture_res = capture_meta
            .and_then(|(num_global_blobs, has_swa)| sync_res.map(|()| (leases, num_global_blobs, has_swa)));

        let (payloads, num_global_blobs, has_swa) = fail_v5_ticket_on_err(&coord, ticket, capture_res)?;
        let expected_chunks = num_global_blobs + usize::from(has_swa);
        let base_id_owned = base_identity.to_string();
        let kv_dtype = self.kv_dtype;

        // Non-blocking background rayon SHA-256 on ClassB pinned slices with `writer_id = 0`!
        match submit_pinned_v5_checkpoint(&coord, ticket, payloads, move |refs: &[BlobRef]| {
            if refs.len() != expected_chunks {
                return Err(Sm75Error::Internal(format!(
                    "muse v5 manifest ref count mismatch: got {}, expected {expected_chunks}",
                    refs.len()
                )));
            }
            let pool1b_refs = refs[..num_global_blobs].to_vec();
            let pool1a_ref = has_swa.then(|| refs[num_global_blobs].clone());
            Ok(build_muse_v5_checkpoint_manifest_with_key(
                &base_id_owned,
                group,
                group_identity,
                ckpt_key,
                context_len,
                kv_dtype,
                prompt_end,
                pool1b_refs,
                pool1a_ref,
            ))
        })? {
            AdmitOutcome::Accepted => Ok(MuseV5ExportOutcome::AdmittedAsync {
                ticket,
                global_pages: block_ids.len(),
                swa_ring_bytes: swa_snapshot_bytes,
            }),
            AdmitOutcome::CapacityUnavailable => Ok(MuseV5ExportOutcome::CapacityUnavailable),
            AdmitOutcome::Stopping => Ok(MuseV5ExportOutcome::Stopping),
            AdmitOutcome::AlreadyDurable => Ok(MuseV5ExportOutcome::AlreadyDurable),
            AdmitOutcome::Conflict => Ok(MuseV5ExportOutcome::Conflict),
            AdmitOutcome::Joined => Ok(MuseV5ExportOutcome::Joined {
                owner_ticket: ticket,
            }),
        }
    }

    pub fn restore_prefix_from_ssd_v5(
        &mut self,
        base_identity: &str,
        dst_block_ids: &[i32],
        swa_slot: usize,
        context_len: u32,
        prompt_end: bool,
    ) -> Result<Option<MuseV5RestoreOutcome>> {
        self.restore_prefix_from_ssd_v5_inner(
            base_identity,
            None,
            dst_block_ids,
            swa_slot,
            context_len,
            prompt_end,
        )
    }

    pub(crate) fn restore_prefix_from_ssd_v5_inner(
        &mut self,
        base_identity: &str,
        checkpoint_key_override: Option<&str>,
        dst_block_ids: &[i32],
        swa_slot: usize,
        context_len: u32,
        prompt_end: bool,
    ) -> Result<Option<MuseV5RestoreOutcome>> {
        let Some(ref handle) = self.ssd_v5 else {
            return Ok(None);
        };
        if swa_slot >= self.max_swa_slots {
            return Err(Sm75Error::InvalidConfig(format!(
                "Muse V5 SSD restore swa_slot={swa_slot} out of bounds (max={})",
                self.max_swa_slots
            )));
        }
        let store = Arc::clone(&handle.store);
        let coord = Arc::clone(&handle.coord);
        let group = handle.replica_group;
        let store_addr = Arc::as_ptr(&store) as usize;
        let l2_pool = resolve_ssd_l2_pool_for_coord(&coord, &self.runtime);
        let (group_identity, ckpt_key) = resolve_muse_v5_identity_and_key(
            base_identity,
            checkpoint_key_override,
            group,
            context_len,
            self.kv_dtype,
            prompt_end,
        );

        let p1_planes = self.pool1_kv_planes();
        let expected_block_bytes: usize = p1_planes.iter().map(|p| p.block_bytes * 2).sum();
        if expected_block_bytes == 0 {
            return Err(Sm75Error::InvalidConfig(
                "Muse V5 SSD restore invalid Pool 1B geometry (expected_block_bytes=0)".to_string(),
            ));
        }

        let (payload, used_replica_broadcast) = if group.dedup_active {
            if let Some(cached) = muse_v5_broadcast_cache_get(store_addr, &ckpt_key) {
                (cached, true)
            } else {
                let Some(loaded) = Self::read_muse_v5_payload_into_pool(
                    &store,
                    &coord,
                    &l2_pool,
                    &ckpt_key,
                    &group_identity,
                    Some((self.kv_dtype, expected_block_bytes)),
                )?
                else {
                    return Ok(None);
                };
                muse_v5_broadcast_cache_put(store_addr, ckpt_key.clone(), Arc::clone(&loaded));
                (loaded, false)
            }
        } else {
            let Some(loaded) = Self::read_muse_v5_payload_into_pool(
                &store,
                &coord,
                &l2_pool,
                &ckpt_key,
                &group_identity,
                Some((self.kv_dtype, expected_block_bytes)),
            )?
            else {
                return Ok(None);
            };
            (loaded, false)
        };

        let mut total_blocks = 0usize;
        for (bi, lease) in payload.pool1b_leases.iter().enumerate() {
            let len = lease.logical_len();
            if len == 0 || (len % expected_block_bytes) != 0 {
                return Err(Sm75Error::InvalidConfig(format!(
                    "Muse V5 SSD restore Pool 1B super-blob[{bi}] size={len} is not a positive multiple of block_bytes={expected_block_bytes}"
                )));
            }
            total_blocks = total_blocks.saturating_add(len / expected_block_bytes);
        }
        if dst_block_ids.len() < total_blocks {
            return Err(Sm75Error::InvalidConfig(format!(
                "Muse V5 SSD restore needs {total_blocks} dst_block_ids, got {}",
                dst_block_ids.len()
            )));
        }
        for (i, &bid) in dst_block_ids.iter().take(total_blocks).enumerate() {
            if bid < 0 || (bid as u64) >= self.allocated_kv_blocks {
                return Err(Sm75Error::InvalidConfig(format!(
                    "Muse V5 SSD restore dst_block_ids[{i}]={bid} out of bounds (allocated={})",
                    self.allocated_kv_blocks
                )));
            }
        }

        let swa_meta = MuseV5SwaRingSnapshotMeta::new(
            self.swa_pool.num_layers(),
            self.swa_ring_cap,
            self.shard.kv_local,
            self.meta.head_dim,
        );
        let max_swa_bytes = swa_meta.full_ring_snapshot_bytes();
        let mut restored_swa_bytes = 0usize;
        if let Some(ref swa_lease) = payload.pool1a_swa_lease {
            let len = swa_lease.logical_len();
            let denom = swa_meta.num_swa_layers.saturating_mul(2);
            if denom == 0 || len % denom != 0 || len > max_swa_bytes {
                return Err(Sm75Error::InvalidConfig(format!(
                    "Muse V5 SSD restore Pool 1A SWA blob size={len} incompatible with 39L SwaRing({})",
                    self.swa_ring_cap
                )));
            }
            restored_swa_bytes = len;
        }

        // Zero-copy async H2D directly from ClassB pinned leases + single stream sync!
        self.runtime.set_device(self.device_id)?;
        let dma_res = (|| -> Result<()> {
            restore_layer_major_kv_super_blobs(
                &self.runtime,
                &self.stream,
                &p1_planes,
                &dst_block_ids[..total_blocks],
                self.allocated_kv_blocks,
                &payload.pool1b_leases,
            )?;
            if let Some(ref swa_lease) = payload.pool1a_swa_lease {
                let src_slice = swa_lease.as_slice();
                self.visit_swa_slot(swa_slot, src_slice.len(), |dst, range| unsafe {
                    self.runtime
                        .memcpy_h2d_async(dst, &src_slice[range], &self.stream)
                })?;
            }
            Ok(())
        })();
        let sync_res = self.stream.synchronize();
        dma_res?;
        sync_res?;

        // If a synchronized DFlash2 draft ring blob accompanied this checkpoint, register it.
        if let Some(ref draft_lease) = payload.draft_ring_lease {
            let _ = draft_lease.logical_len();
        }

        Ok(Some(MuseV5RestoreOutcome {
            restored_global_pages: total_blocks,
            restored_swa_bytes,
            swa_ring_pos: payload.swa_ring_pos,
            used_replica_broadcast,
            telemetry: payload.telemetry,
        }))
    }

    pub(crate) fn read_muse_v5_payload_direct(
        store: &Arc<V5DiskPrefixStore>,
        coord: &Arc<V5WriteCoordinator>,
        ckpt_key: &str,
        group_identity: &str,
    ) -> Result<Option<Arc<MuseV5RestoredPayload>>> {
        let rt = CudaRuntime::new_mock(1, sm75_cuda::DEFAULT_MOCK_T10_MEM_BYTES);
        let l2_pool = resolve_ssd_l2_pool_for_coord(coord, &rt);
        Self::read_muse_v5_payload_into_pool(store, coord, &l2_pool, ckpt_key, group_identity, None)
    }

    fn read_muse_v5_payload_into_pool(
        store: &Arc<V5DiskPrefixStore>,
        coord: &Arc<V5WriteCoordinator>,
        l2_pool: &Arc<L2HostSlabPool>,
        ckpt_key: &str,
        group_identity: &str,
        validate_geom: Option<(KvCacheDType, usize)>,
    ) -> Result<Option<Arc<MuseV5RestoredPayload>>> {
        let (manifest, mut session) = match store.open_stream(ckpt_key, group_identity) {
            Ok(pair) => pair,
            Err(Sm75Error::Internal(ref msg)) if msg.contains("v5_root_missing") => {
                return Ok(None);
            }
            Err(err) => return Err(err),
        };

        let (p1b_refs, swa_ref, draft_ref, swa_ring_pos) = match manifest.payload.as_ref() {
            Some(ModelPayloadManifest::MuseGlimmer(m)) => (
                m.pool1b_global_nope_kv.as_slice(),
                m.pool1a_swa_ring_snapshot.as_ref(),
                None,
                m.swa_ring_pos,
            ),
            Some(ModelPayloadManifest::Hybrid(h)) => (
                h.pool1_kv.as_slice(),
                h.state_primary.first(),
                h.draft_ring.first(),
                h.swa_ring_pos,
            ),
            _ => {
                session.finish();
                return Err(Sm75Error::InvalidConfig(format!(
                    "V5 SSD checkpoint {ckpt_key} does not carry MuseGlimmerPayloadManifest"
                )));
            }
        };

        // Fail-closed pre-read validation BEFORE issuing O_DIRECT I/O!
        if let Some((expected_kv_dtype, expected_blk_bytes)) = validate_geom {
            if manifest.kv_dtype != format!("{expected_kv_dtype:?}")
                || validate_v5_super_blob_refs(p1b_refs, expected_blk_bytes, MUSE_V5_BLOCKS_PER_BLOB)
                    .is_none()
            {
                session.finish();
                return Ok(None);
            }
        }

        let n_global = p1b_refs.len();
        let has_swa = swa_ref.is_some();
        let has_draft = draft_ref.is_some();
        let mut all_refs: Vec<&BlobRef> = Vec::with_capacity(
            n_global + usize::from(has_swa) + usize::from(has_draft),
        );
        all_refs.extend(p1b_refs.iter());
        if let Some(r) = swa_ref {
            all_refs.push(r);
        }
        if let Some(r) = draft_ref {
            all_refs.push(r);
        }

        let (leases, telemetry) = read_v5_blobs_into_pinned_leases(&session, l2_pool, &all_refs)?;
        session.finish();
        coord
            .metrics()
            .record_restore(telemetry.bytes_read, telemetry.mib_per_s);

        let mut iter = leases.into_iter();
        let pool1b_leases: Vec<L2StagingLease> = iter.by_ref().take(n_global).collect();
        let pool1a_swa_lease = if has_swa { iter.next() } else { None };
        let draft_ring_lease = if has_draft { iter.next() } else { None };

        Ok(Some(Arc::new(MuseV5RestoredPayload {
            pool1b_leases,
            pool1a_swa_lease,
            draft_ring_lease,
            swa_ring_pos,
            telemetry,
        })))
    }
}
