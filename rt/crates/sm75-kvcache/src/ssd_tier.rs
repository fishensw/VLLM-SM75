//! Architecture-agnostic L3 V5 `O_DIRECT` SSD Tier Adapter ([`V5SsdTierAdapter`]).
//!
//! Unifies Qwen4, Qwen3.8, Muse-Glimmer, and optional DFlash2 draft ring V5 SSD export/restore
//! over `ClassB` `4 KiB`-aligned pinned [`L2StagingLease`]s from [`L2HostSlabPool`]:
//! - **Zero `.to_vec()` heap copies** on export (in-place `rayon` SHA-256 + `commit_sync_slices`)
//! - **Zero `AlignedBuf` / transient `PinnedBuffer` churn** on restore (`V5StreamSession::read_batch_into_aligned`
//!   reads directly into `ClassB` `round_up_4k` pinned slices!)
//! - **100% `K_FORMAT_VERSION == 1` binary format preserved** & `beta11` FP16/INT8 Pool-2 3-layer isolation
//! - **Mandatory fail-closed pre-read validation** across ALL 3 architectures before any `O_DIRECT` I/O
//! - **`DP1 <-> DP2` identity sharing** via [`KvIdentityFingerprint`] (explicitly excluding `dp`)

use crate::disk_v5::{
    sha256_hex, BlobReadRequest, BlobRef, DiskCheckpointManifest, HybridTierPayloadManifest,
    ModelPayloadManifest, StreamBatchTelemetry, V5DiskPrefixStore,
};
use crate::disk_v5_coord::{AdmitOutcome, Terminal, TicketId, V5WriteCoordinator};
use crate::l2_pool::{L2HostSlabPool, L2StagingLease};
use crate::mm_key::KvIdentityFingerprint;
use crate::offload::KvReplicaGroup;
use sm75_core::{KvCacheDType, ModelArch, Result, Sm75Error};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

/// Default maximum KV blocks packed into one layer-major V5 SSD super-blob (`64` blocks).
pub const V5_SUPER_BLOB_BLOCKS: usize = 64;

/// Architecture-agnostic byte geometry for one rank's L3 V5 SSD checkpoint pools.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KvTierLayout {
    pub arch: ModelArch,
    pub kv_dtype: KvCacheDType,
    /// Pool-2 format tag (`"fp16"`, `"int8_soa132"`, or `"none"`).
    pub pool2_dtype: String,
    pub page_size: u32,
    pub tp: u32,
    pub dcp: u32,
    pub rank: u32,
    /// Serialized Pool-1 KV bytes for ONE physical block across all attention layers on this rank.
    pub pool1_bytes_per_block: usize,
    /// Serialized Pool-2 Indexer K bytes for ONE physical block across all QSA layers (`0` on Q38/Muse).
    pub pool2_bytes_per_block: usize,
    /// Primary recurrent/SWA state bytes (`GDN SSM` on Q4/Q38 or `SWA K+V` on Muse; `0` if none).
    pub state_primary_bytes: usize,
    /// Secondary recurrent state bytes (`GDN Conv1D` on Q4/Q38; `0` if none).
    pub state_secondary_bytes: usize,
    /// Auxiliary state bytes (`PLE Conv1D` on Qwen4; `0` if none).
    pub state_aux_bytes: usize,
    /// Optional DFlash2 draft ring snapshot bytes (`0` if inactive).
    pub draft_ring_bytes: usize,
    /// Replica-group descriptor (`is_leader == false` skips redundant SSD writes on TP4/TP8!).
    pub replica_group: KvReplicaGroup,
    /// Super-blob block grouping (`V5_SUPER_BLOB_BLOCKS` = `64`).
    pub blocks_per_blob: usize,
}

impl KvTierLayout {
    #[inline]
    pub fn arch_tag(&self) -> &'static str {
        match self.arch {
            ModelArch::Qwen4Moe35BA3B => "qwen4_full",
            ModelArch::Qwen38Dense27B => "qwen38_full",
            ModelArch::MuseGlimmer15_30B => "muse_glimmer",
        }
    }

    #[inline]
    pub fn estimate_checkpoint_bytes(&self, num_blocks: usize) -> u64 {
        let p1 = num_blocks.saturating_mul(self.pool1_bytes_per_block);
        let p2 = num_blocks.saturating_mul(self.pool2_bytes_per_block);
        let state = self
            .state_primary_bytes
            .saturating_add(self.state_secondary_bytes)
            .saturating_add(self.state_aux_bytes)
            .saturating_add(self.draft_ring_bytes);
        (p1.saturating_add(p2).saturating_add(state)) as u64
    }
}

/// Coalesce contiguous valid GPU block IDs into `(rel_idx, phys_start, run_len)` DMA runs
/// (replaces all 3 copy-pasted copies in `qwen4/qwen38/muse/ssd_v5.rs`!).
pub fn coalesce_contiguous_valid_block_runs(
    block_ids: &[i32],
    num_kv_blocks: u64,
) -> Vec<(usize, usize, usize)> {
    let mut runs = Vec::new();
    let mut i = 0usize;
    while i < block_ids.len() {
        let b0 = block_ids[i];
        if b0 < 0 || (b0 as u64) >= num_kv_blocks {
            i += 1;
            continue;
        }
        let start = b0 as usize;
        let mut len = 1usize;
        while i + len < block_ids.len() {
            let bn = block_ids[i + len];
            if bn >= 0 && (bn as u64) < num_kv_blocks && (bn as usize) == start + len {
                len += 1;
            } else {
                break;
            }
        }
        runs.push((i, start, len));
        i += len;
    }
    runs
}

/// Derive rank-scoped `(identity, checkpoint_key)` preserving rank-0 / group-0 key parity for
/// `store.list_checkpoints(Some(identity), ...)` and sharing across DP islands (`dp` excluded!).
pub fn v5_rank_scoped_keys(
    base_identity: &str,
    checkpoint_key: &str,
    layout: &KvTierLayout,
) -> (String, String) {
    let group_id = layout.replica_group.group_id;
    let use_base = if layout.replica_group.dedup_active {
        group_id == 0
    } else {
        layout.rank == 0
    };
    if use_base {
        return (base_identity.to_string(), checkpoint_key.to_string());
    }
    let scope = if layout.replica_group.dedup_active {
        format!(
            "g{}/{}",
            group_id,
            layout.replica_group.num_groups()
        )
    } else {
        format!("r{}", layout.rank)
    };
    let rank_id = sha256_hex(
        format!(
            "{}:v5:id:{base_identity}:{scope}:tp{}:dcp{}:kv={:?}:p2={}",
            layout.arch_tag(),
            layout.tp,
            layout.dcp,
            layout.kv_dtype,
            layout.pool2_dtype,
        )
        .as_bytes(),
    );
    let rank_key = sha256_hex(
        format!(
            "{}:v5:ckpt:{base_identity}:{checkpoint_key}:{scope}:tp{}:dcp{}:kv={:?}:p2={}",
            layout.arch_tag(),
            layout.tp,
            layout.dcp,
            layout.kv_dtype,
            layout.pool2_dtype,
        )
        .as_bytes(),
    );
    (rank_id, rank_key)
}

/// Categorized pinned `ClassB` payload slices ready for zero-copy V5 export.
pub struct StagedV5ExportPayloads {
    pub pool1_kv: Vec<L2StagingLease>,
    pub pool2_indexer_k: Vec<L2StagingLease>,
    pub state_primary: Vec<L2StagingLease>,
    pub state_secondary: Vec<L2StagingLease>,
    pub state_aux: Vec<L2StagingLease>,
    pub draft_ring: Vec<L2StagingLease>,
    pub swa_ring_pos: u64,
}

impl StagedV5ExportPayloads {
    pub fn total_logical_bytes(&self) -> u64 {
        self.pool1_kv
            .iter()
            .chain(self.pool2_indexer_k.iter())
            .chain(self.state_primary.iter())
            .chain(self.state_secondary.iter())
            .chain(self.state_aux.iter())
            .chain(self.draft_ring.iter())
            .map(|l| l.logical_len() as u64)
            .sum()
    }
}

/// Zero-copy restored V5 SSD checkpoint backed directly by `ClassB` `4 KiB`-aligned pinned leases
/// (ready for immediate `copy_stream` H2D without any `AlignedBuf` or transient `PinnedBuffer`!).
pub struct RestoredSsdCheckpoint {
    pub manifest: DiskCheckpointManifest,
    pub restored_tokens: u32,
    pub swa_ring_pos: u64,
    pub pool1_kv: Vec<L2StagingLease>,
    pub pool2_indexer_k: Vec<L2StagingLease>,
    pub state_primary: Vec<L2StagingLease>,
    pub state_secondary: Vec<L2StagingLease>,
    pub state_aux: Vec<L2StagingLease>,
    pub draft_ring: Vec<L2StagingLease>,
    pub telemetry: StreamBatchTelemetry,
}

/// Fail-closed pre-read validation BEFORE allocating `ClassB` buffers or issuing `O_DIRECT` I/O.
/// Enforces exact `kv_dtype`, `pool2_dtype` (`"fp16"` vs `"int8_soa132"`), architecture tag,
/// super-blob block stride divisibility, and Pool-1 vs Pool-2 block count parity.
pub fn validate_v5_manifest_for_layout(
    manifest: &DiskCheckpointManifest,
    layout: &KvTierLayout,
) -> bool {
    if manifest.kv_dtype != format!("{:?}", layout.kv_dtype) {
        return false;
    }
    let max_blks = layout.blocks_per_blob.max(1);
    let check_pool = |refs: &[BlobRef], per_blk: usize| -> Option<usize> {
        if per_blk == 0 {
            return refs.is_empty().then_some(0);
        }
        let mut total = 0usize;
        for r in refs {
            let b = usize::try_from(r.bytes).ok()?;
            if b == 0 || b % per_blk != 0 {
                return None;
            }
            let nb = b / per_blk;
            if nb > max_blks {
                return None;
            }
            total = total.saturating_add(nb);
        }
        Some(total)
    };

    match manifest.payload.as_ref() {
        Some(ModelPayloadManifest::Hybrid(h)) => {
            if !h.arch_tag.is_empty() && h.arch_tag != layout.arch_tag() {
                return false;
            }
            if layout.pool2_bytes_per_block > 0 && h.pool2_dtype != layout.pool2_dtype {
                return false;
            }
            let Some(p1_blks) = check_pool(&h.pool1_kv, layout.pool1_bytes_per_block) else {
                return false;
            };
            if layout.pool2_bytes_per_block > 0 {
                let Some(p2_blks) = check_pool(&h.pool2_indexer_k, layout.pool2_bytes_per_block)
                else {
                    return false;
                };
                p1_blks == p2_blks
            } else {
                h.pool2_indexer_k.is_empty()
            }
        }
        Some(ModelPayloadManifest::Qwen4(q4)) => {
            if layout.arch != ModelArch::Qwen4Moe35BA3B && layout.arch != ModelArch::Qwen38Dense27B {
                return false;
            }
            if layout.pool2_bytes_per_block > 0 && q4.pool2_dtype != layout.pool2_dtype {
                return false;
            }
            let Some(p1_blks) = check_pool(&q4.pool1_qsa_kv, layout.pool1_bytes_per_block) else {
                return false;
            };
            if layout.pool2_bytes_per_block > 0 {
                let Some(p2_blks) = check_pool(&q4.pool2_indexer_k, layout.pool2_bytes_per_block)
                else {
                    return false;
                };
                p1_blks == p2_blks
            } else {
                q4.pool2_indexer_k.is_empty()
            }
        }
        Some(ModelPayloadManifest::MuseGlimmer(m)) => {
            if layout.arch != ModelArch::MuseGlimmer15_30B {
                return false;
            }
            check_pool(&m.pool1b_global_nope_kv, layout.pool1_bytes_per_block).is_some()
        }
        None => false,
    }
}

/// Unified architecture-agnostic L3 V5 `O_DIRECT` SSD tier engine backed by `ClassB` pinned slabs.
pub struct V5SsdTierAdapter {
    store: Arc<V5DiskPrefixStore>,
    coord: Arc<V5WriteCoordinator>,
    l2_pool: Arc<L2HostSlabPool>,
    identity: KvIdentityFingerprint,
    identity_hex: String,
    layout: KvTierLayout,
    ticket_seq: AtomicU64,
}

impl std::fmt::Debug for V5SsdTierAdapter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("V5SsdTierAdapter")
            .field("arch", &self.layout.arch)
            .field("identity_hex", &&self.identity_hex[..16])
            .field("rank", &self.layout.rank)
            .field("replica_leader", &self.layout.replica_group.is_leader)
            .finish()
    }
}

impl V5SsdTierAdapter {
    pub fn new(
        store: Arc<V5DiskPrefixStore>,
        coord: Arc<V5WriteCoordinator>,
        l2_pool: Arc<L2HostSlabPool>,
        identity: KvIdentityFingerprint,
        layout: KvTierLayout,
    ) -> Self {
        let identity_hex = identity.to_sha256_hex();
        Self {
            store,
            coord,
            l2_pool,
            identity,
            identity_hex,
            layout,
            ticket_seq: AtomicU64::new(1),
        }
    }

    #[inline]
    pub fn identity(&self) -> &KvIdentityFingerprint {
        &self.identity
    }

    #[inline]
    pub fn identity_hex(&self) -> &str {
        &self.identity_hex
    }

    #[inline]
    pub fn layout(&self) -> &KvTierLayout {
        &self.layout
    }

    #[inline]
    pub fn l2_pool(&self) -> &Arc<L2HostSlabPool> {
        &self.l2_pool
    }

    /// Acquire a `ClassB` `4 KiB`-aligned pinned staging buffer for zero-copy GPU D2H capture.
    pub fn acquire_export_staging(&self, logical_bytes: usize) -> Result<L2StagingLease> {
        self.l2_pool.acquire_staging_lease(logical_bytes)
    }

    /// Non-blocking zero-copy V5 SSD export directly from `ClassB` pinned slices:
    /// - Non-leader replica ranks skip immediately (2x/4x less SSD write amplification).
    /// - Admits via `V5WriteCoordinator::try_admit`, hashes in-place via `submit_pinned_rank_payload`
    ///   with `writer_id = 0` (always quota-evictable!), and releases every `ClassB` lease on commit.
    pub fn export_staged_nonblocking(
        &self,
        request_id: u64,
        checkpoint_key: &str,
        prefix_len: u32,
        prompt_end: bool,
        staged: StagedV5ExportPayloads,
        on_done: Option<Box<dyn FnOnce(Terminal) + Send>>,
    ) -> Result<AdmitOutcome> {
        if !self.layout.replica_group.is_leader {
            return Ok(AdmitOutcome::AlreadyDurable);
        }
        let est_bytes = staged.total_logical_bytes();
        if est_bytes == 0 {
            return Ok(AdmitOutcome::CapacityUnavailable);
        }
        let (rank_identity, rank_key) =
            v5_rank_scoped_keys(&self.identity_hex, checkpoint_key, &self.layout);
        let seq = self.ticket_seq.fetch_add(1, Ordering::Relaxed);
        let ticket = TicketId {
            request_id: request_id.max(1),
            sequence: seq,
        };
        let descriptor = format!(
            "{}_r{}_tp{}_dcp{}_len{}",
            self.layout.arch_tag(),
            self.layout.rank,
            self.layout.tp,
            self.layout.dcp,
            prefix_len
        );
        let (outcome, _) = self
            .coord
            .try_admit(ticket, &rank_key, est_bytes, &descriptor);
        if outcome != AdmitOutcome::Accepted {
            return Ok(outcome);
        }

        let counts = [
            staged.pool1_kv.len(),
            staged.pool2_indexer_k.len(),
            staged.state_primary.len(),
            staged.state_secondary.len(),
            staged.state_aux.len(),
            staged.draft_ring.len(),
        ];
        let total_chunks: usize = counts.iter().sum();
        let mut flat: Vec<L2StagingLease> = Vec::with_capacity(total_chunks);
        flat.extend(staged.pool1_kv);
        flat.extend(staged.pool2_indexer_k);
        flat.extend(staged.state_primary);
        flat.extend(staged.state_secondary);
        flat.extend(staged.state_aux);
        flat.extend(staged.draft_ring);

        let arch_tag = self.layout.arch_tag().to_string();
        let kv_dtype_str = format!("{:?}", self.layout.kv_dtype);
        let pool2_dtype = self.layout.pool2_dtype.clone();
        let provenance = format!(
            "rank={}:tp={}:dcp={}:g={}",
            self.layout.rank,
            self.layout.tp,
            self.layout.dcp,
            self.layout.replica_group.group_id
        );
        let layout_str = format!(
            "{}_p{}_dcp{}_sb{}_{}",
            arch_tag,
            self.layout.page_size,
            self.layout.dcp,
            self.layout.blocks_per_blob,
            pool2_dtype
        );
        let swa_ring_pos = staged.swa_ring_pos;
        let group_id = self.layout.replica_group.group_id;
        let is_leader = self.layout.replica_group.is_leader;

        match self.coord.submit_pinned_rank_payload(
            ticket,
            0u64, // writer_id = 0 keeps blobs quota-evictable on all ranks!
            flat,
            move |refs: &[BlobRef]| -> Result<DiskCheckpointManifest> {
                if refs.len() != total_chunks {
                    return Err(Sm75Error::Internal(format!(
                        "V5SsdTierAdapter manifest ref mismatch: got {}, expected {total_chunks}",
                        refs.len()
                    )));
                }
                let mut cur = 0usize;
                let mut take = |n: usize| -> Vec<BlobRef> {
                    let out = refs[cur..cur + n].to_vec();
                    cur += n;
                    out
                };
                let payload = HybridTierPayloadManifest {
                    arch_tag: arch_tag.clone(),
                    pool1_kv: take(counts[0]),
                    pool2_indexer_k: take(counts[1]),
                    pool2_dtype,
                    state_primary: take(counts[2]),
                    state_secondary: take(counts[3]),
                    state_aux: take(counts[4]),
                    draft_ring: take(counts[5]),
                    swa_ring_pos,
                    replica_group_id: group_id,
                    replica_is_leader: is_leader,
                };
                Ok(DiskCheckpointManifest {
                    key: rank_key.clone(),
                    identity: rank_identity,
                    family: arch_tag,
                    kind: "prefix".to_string(),
                    length: prefix_len,
                    prefix: rank_key,
                    provenance,
                    kv_dtype: kv_dtype_str,
                    layout: layout_str,
                    page_identity: Vec::new(),
                    kv_bundles: Vec::new(),
                    prompt_end,
                    payload: Some(ModelPayloadManifest::Hybrid(payload)),
                    created_ns: 0,
                })
            },
            on_done,
        ) {
            Ok(()) => Ok(AdmitOutcome::Accepted),
            Err(Sm75Error::CapacityUnavailable(_)) => Ok(AdmitOutcome::CapacityUnavailable),
            Err(err) => Err(err),
        }
    }

    /// Zero-copy 8-thread LBA-sorted `O_DIRECT` restore reading DIRECTLY into `ClassB` `4 KiB`-aligned
    /// pinned [`L2StagingLease`] slices (0 `AlignedBuf`, 0 transient `PinnedBuffer`, 0 `.to_vec()`!).
    /// Fails closed before any `O_DIRECT` I/O if manifest `kv_dtype`/`pool2_dtype`/stride mismatches!
    pub fn restore_into_pinned_leases(
        &self,
        checkpoint_key: &str,
    ) -> Result<Option<RestoredSsdCheckpoint>> {
        let (rank_identity, rank_key) =
            v5_rank_scoped_keys(&self.identity_hex, checkpoint_key, &self.layout);
        let (manifest, mut session) = match self.store.open_stream(&rank_key, &rank_identity) {
            Ok(v) => v,
            Err(_) => return Ok(None),
        };
        if !validate_v5_manifest_for_layout(&manifest, &self.layout) {
            session.finish();
            return Ok(None);
        }

        let (p1_refs, p2_refs, sp_refs, ss_refs, sa_refs, dr_refs, swa_ring_pos) =
            match manifest.payload.as_ref() {
                Some(ModelPayloadManifest::Hybrid(h)) => (
                    h.pool1_kv.as_slice(),
                    h.pool2_indexer_k.as_slice(),
                    h.state_primary.as_slice(),
                    h.state_secondary.as_slice(),
                    h.state_aux.as_slice(),
                    h.draft_ring.as_slice(),
                    h.swa_ring_pos,
                ),
                Some(ModelPayloadManifest::Qwen4(q4)) => (
                    q4.pool1_qsa_kv.as_slice(),
                    q4.pool2_indexer_k.as_slice(),
                    q4.pool3_gdn_ssm.as_slice(),
                    q4.pool3_gdn_conv.as_slice(),
                    q4.pool4_ple_conv.as_slice(),
                    &[][..],
                    0u64,
                ),
                Some(ModelPayloadManifest::MuseGlimmer(m)) => (
                    m.pool1b_global_nope_kv.as_slice(),
                    &[][..],
                    m.pool1a_swa_ring_snapshot
                        .as_ref()
                        .map(std::slice::from_ref)
                        .unwrap_or(&[]),
                    &[][..],
                    &[][..],
                    &[][..],
                    m.swa_ring_pos,
                ),
                None => {
                    session.finish();
                    return Ok(None);
                }
            };

        let counts = [
            p1_refs.len(),
            p2_refs.len(),
            sp_refs.len(),
            ss_refs.len(),
            sa_refs.len(),
            dr_refs.len(),
        ];
        let total_blobs: usize = counts.iter().sum();
        let mut leases: Vec<L2StagingLease> = Vec::with_capacity(total_blobs);
        let mut raw_reqs: Vec<BlobReadRequest> = Vec::with_capacity(total_blobs);

        for r in p1_refs
            .iter()
            .chain(p2_refs.iter())
            .chain(sp_refs.iter())
            .chain(ss_refs.iter())
            .chain(sa_refs.iter())
            .chain(dr_refs.iter())
        {
            let logical = usize::try_from(r.bytes).map_err(|_| {
                Sm75Error::InvalidConfig(format!("V5 blob size overflow: {}", r.bytes))
            })?;
            let mut lease = self.l2_pool.acquire_staging_lease(logical)?;
            raw_reqs.push(BlobReadRequest {
                digest: r.sha256.clone(),
                expected_bytes: r.bytes,
                dst: lease.as_mut_ptr(),
                dst_capacity: lease.aligned_capacity(),
            });
            leases.push(lease);
        }

        // SAFETY: Every `raw_reqs[i]` points into uniquely owned, 4 KiB-aligned `leases[i]`
        // whose `aligned_capacity == round_up_4k(expected_bytes)` stays valid throughout the call.
        let telemetry = if raw_reqs.is_empty() {
            StreamBatchTelemetry::default()
        } else {
            unsafe { session.read_batch_into_aligned(&raw_reqs)? }
        };
        session.finish();
        self.coord
            .metrics()
            .record_restore(telemetry.bytes_read, telemetry.mib_per_s);

        let mut iter = leases.into_iter();
        let mut take_n = |n: usize| -> Vec<L2StagingLease> { iter.by_ref().take(n).collect() };
        let restored_tokens = manifest.length;
        Ok(Some(RestoredSsdCheckpoint {
            manifest,
            restored_tokens,
            swa_ring_pos,
            pool1_kv: take_n(counts[0]),
            pool2_indexer_k: take_n(counts[1]),
            state_primary: take_n(counts[2]),
            state_secondary: take_n(counts[3]),
            state_aux: take_n(counts[4]),
            draft_ring: take_n(counts[5]),
            telemetry,
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::admission::AdmissionPolicy;
    use crate::disk_v5::K_FORMAT_VERSION;
    use crate::l2_pool::L2HostPoolConfig;
    use sm75_core::config::{PrecisionMode, SsdPrefixCacheConfig};
    use sm75_core::{ParallelTopology, QuantScheme, Sm75Config};
    use sm75_cuda::{CudaRuntime, DEFAULT_MOCK_T10_MEM_BYTES};
    use std::time::{SystemTime, UNIX_EPOCH};

    #[test]
    fn v5_ssd_tier_adapter_zero_copy_pinned_roundtrip_and_pool2_isolation() {
        assert_eq!(K_FORMAT_VERSION, 1);
        let ts = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("sm75_v5_ssd_tier_test_{ts}"));
        std::fs::create_dir_all(&dir).unwrap();

        let ssd_cfg = SsdPrefixCacheConfig {
            ssd_cache_dir: Some(dir.to_string_lossy().into_owned()),
            ssd_cache_max_gb: 1,
            ssd_cache_direct_io: false,
            ..Default::default()
        };
        let store = Arc::new(V5DiskPrefixStore::open(&dir, &ssd_cfg).unwrap());
        let coord = Arc::new(V5WriteCoordinator::new(Some(Arc::clone(&store)), &ssd_cfg, 16 << 20).unwrap());

        let rt = CudaRuntime::new_mock(1, DEFAULT_MOCK_T10_MEM_BYTES);
        let l2_pool = L2HostSlabPool::new(
            &rt,
            L2HostPoolConfig {
                total_budget_bytes: 16 * 1024 * 1024,
                kv_block_bytes: 56_640,
                max_kv_slots: 16,
                state_slot_bytes: 32 * 1024,
                max_state_slots: 4,
                chunk_bytes: 2 * 1024 * 1024,
                max_cached_staging_bufs: 8,
                admission: AdmissionPolicy::default(),
            },
        );

        let mut cfg = Sm75Config {
            arch: ModelArch::Qwen4Moe35BA3B,
            quant: QuantScheme::Nvfp4Mixed,
            kv_dtype: KvCacheDType::Fp8,
            precision_mode: PrecisionMode::Int8Speed,
            topology: ParallelTopology {
                tp: 4,
                dp: 1,
                ep: 4,
                dcp: 2,
            },
            ..Default::default()
        };
        cfg.normalize_and_validate().unwrap();
        let identity = KvIdentityFingerprint::from_config(&cfg, "rev_test_1", "");

        // Non-4K sizes matching real Qwen4 INT8-P2 (56,640 B / 528 B)!
        let layout_int8 = KvTierLayout {
            arch: ModelArch::Qwen4Moe35BA3B,
            kv_dtype: KvCacheDType::Fp8,
            pool2_dtype: "int8_soa132".to_string(),
            page_size: 16,
            tp: 4,
            dcp: 2,
            rank: 0,
            pool1_bytes_per_block: 5_120,
            pool2_bytes_per_block: 528, // Non-4K!
            state_primary_bytes: 6_144,
            state_secondary_bytes: 1_536,
            state_aux_bytes: 2_048,
            draft_ring_bytes: 0,
            replica_group: KvReplicaGroup::compute(0, 4, 2, 2),
            blocks_per_blob: V5_SUPER_BLOB_BLOCKS,
        };

        let adapter = V5SsdTierAdapter::new(
            Arc::clone(&store),
            Arc::clone(&coord),
            Arc::clone(&l2_pool),
            identity.clone(),
            layout_int8.clone(),
        );

        // Stage 2 blocks of Pool-1 (10,240 B) + 2 blocks of Pool-2 (1,056 B, non-4K!) + states
        let mut p1 = adapter.acquire_export_staging(2 * 5_120).unwrap();
        p1.as_mut_slice().fill(0xA1);
        let mut p2 = adapter.acquire_export_staging(2 * 528).unwrap();
        p2.as_mut_slice().fill(0xB2);
        let mut s1 = adapter.acquire_export_staging(6_144).unwrap();
        s1.as_mut_slice().fill(0xC3);
        let mut s2 = adapter.acquire_export_staging(1_536).unwrap();
        s2.as_mut_slice().fill(0xD4);
        let mut sa = adapter.acquire_export_staging(2_048).unwrap();
        sa.as_mut_slice().fill(0xE5);

        let ckpt_key = sha256_hex(b"test_prefix_tokens_v5_zero_copy");
        let admit = adapter
            .export_staged_nonblocking(
                1,
                &ckpt_key,
                64,
                true,
                StagedV5ExportPayloads {
                    pool1_kv: vec![p1],
                    pool2_indexer_k: vec![p2],
                    state_primary: vec![s1],
                    state_secondary: vec![s2],
                    state_aux: vec![sa],
                    draft_ring: Vec::new(),
                    swa_ring_pos: 0,
                },
                None,
            )
            .unwrap();
        assert_eq!(admit, AdmitOutcome::Accepted);
        assert!(coord.shutdown_drain(10_000));

        // 1. Restore with matching INT8-P2 layout directly into ClassB pinned slices!
        let restored = adapter
            .restore_into_pinned_leases(&ckpt_key)
            .unwrap()
            .expect("must restore exact INT8-P2 checkpoint");
        assert_eq!(restored.restored_tokens, 64);
        assert_eq!(restored.pool1_kv[0].logical_len(), 2 * 5_120);
        assert!(restored.pool1_kv[0].as_slice().iter().all(|&b| b == 0xA1));
        assert_eq!(restored.pool2_indexer_k[0].logical_len(), 2 * 528);
        assert!(restored.pool2_indexer_k[0].as_slice().iter().all(|&b| b == 0xB2));
        assert!(restored.state_primary[0].as_slice().iter().all(|&b| b == 0xC3));
        assert!(restored.state_secondary[0].as_slice().iter().all(|&b| b == 0xD4));
        assert!(restored.state_aux[0].as_slice().iter().all(|&b| b == 0xE5));

        // 2. Fail-closed isolation: FP16 Pool-2 layout MUST reject INT8-P2 checkpoint BEFORE I/O!
        let mut layout_fp16 = layout_int8;
        layout_fp16.pool2_dtype = "fp16".to_string();
        layout_fp16.pool2_bytes_per_block = 1_024;
        let adapter_fp16 = V5SsdTierAdapter::new(
            Arc::clone(&store),
            Arc::clone(&coord),
            Arc::clone(&l2_pool),
            identity,
            layout_fp16,
        );
        assert!(adapter_fp16
            .restore_into_pinned_leases(&ckpt_key)
            .unwrap()
            .is_none());

        let _ = std::fs::remove_dir_all(&dir);
    }
}
