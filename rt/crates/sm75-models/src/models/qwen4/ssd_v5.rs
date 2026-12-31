//! Thin Qwen4 L3 V5 `O_DIRECT` SSD prefix cache adapter delegating all zero-copy pinned `ClassB`
//! staging, contiguous-run DMA, in-place `rayon` SHA-256, and LBA-sorted `O_DIRECT` restore to
//! `crate::common::kv_tier` (ZERO `.to_vec()` heap copies, ZERO per-restore `cudaHostAlloc`).

use super::config::{
    QWEN4_HC_HIDDEN, QWEN4_PLE_STATE_LEN, QWEN4_QSA_COMPRESS_RATIO, QWEN4_QSA_PAGE_SIZE,
    QWEN4_V5_BLOCKS_PER_BLOB,
};
use super::forward::Qwen4FullGpuRunner;
use crate::common::kv_tier::{
    coalesce_contiguous_block_runs, export_layer_major_aux_super_blobs,
    export_layer_major_kv_super_blobs, export_state_regions_to_lease, fail_v5_ticket_on_err,
    read_v5_blobs_into_pinned_leases, resolve_ssd_l2_pool_for_coord,
    restore_layer_major_aux_super_blobs, restore_layer_major_kv_super_blobs,
    restore_state_regions_from_lease, submit_pinned_v5_checkpoint, validate_v5_super_blob_refs,
    AuxPoolPlane, KvPoolPlane, KvTierTarget, StateRegion,
};
use sm75_core::config::QsaIndexerDType;
use sm75_core::{KvCacheDType, ModelArch, Result, Sm75Error};
use sm75_cuda::{CudaEvent, PinnedBuffer};
use sm75_kvcache::{
    coalesce_contiguous_valid_block_runs, sha256_hex, AdmitOutcome, BlobRef,
    DiskCheckpointManifest, KvCacheManager, KvReplicaGroup, KvTierLayout, L2StagingLease,
    ModelPayloadManifest, Qwen4PayloadManifest, StreamBatchTelemetry, TicketId, V5DiskPrefixStore,
    V5WriteCoordinator,
};
use std::sync::atomic::Ordering;
use std::sync::Arc;

/// Retained for field-layout compatibility with `qwen4/forward.rs`; zero-copy `ClassB` pinned
/// `L2StagingLease`s from `L2HostSlabPool` supersede per-runner bounce rings.
#[allow(dead_code)]
pub(super) struct SsdExportBounceRing {
    pub(super) bufs: [PinnedBuffer; 2],
    pub(super) events: [CudaEvent; 2],
    pub(super) cap_bytes: usize,
}

pub fn qwen4_v5_rank_scoped_keys(
    identity_key: &str,
    checkpoint_key: &str,
    rank: usize,
    tp: usize,
    dcp: usize,
    kv_dtype: KvCacheDType,
) -> (String, String) {
    qwen4_v5_rank_scoped_keys_with_indexer(
        identity_key,
        checkpoint_key,
        rank,
        tp,
        dcp,
        kv_dtype,
        QsaIndexerDType::Fp16,
    )
}

pub fn qwen4_v5_rank_scoped_keys_with_indexer(
    identity_key: &str,
    checkpoint_key: &str,
    rank: usize,
    tp: usize,
    dcp: usize,
    kv_dtype: KvCacheDType,
    idx_dtype: QsaIndexerDType,
) -> (String, String) {
    if rank == 0 {
        return (identity_key.to_string(), checkpoint_key.to_string());
    }
    let idx_suffix = if idx_dtype == QsaIndexerDType::Int8 {
        ":idx=Int8"
    } else {
        ""
    };
    let rank_identity = sha256_hex(
        format!(
            "qwen4_full:v5:id:{identity_key}:r{rank}:tp{tp}:dcp{dcp}:kv={kv_dtype:?}{idx_suffix}"
        )
        .as_bytes(),
    );
    let rank_key = sha256_hex(
        format!(
            "qwen4_full:v5:ckpt:{identity_key}:{checkpoint_key}:r{rank}:tp{tp}:dcp{dcp}:kv={kv_dtype:?}{idx_suffix}"
        )
        .as_bytes(),
    );
    (rank_identity, rank_key)
}

/// Fail-closed pre-read validation for Qwen4 V5 SSD checkpoints (runs BEFORE any `O_DIRECT` I/O).
pub fn validate_qwen4_v5_restore_manifest(
    manifest: &DiskCheckpointManifest,
    q4: &Qwen4PayloadManifest,
    expected_kv_dtype: KvCacheDType,
    expected_idx_dtype: QsaIndexerDType,
    p1_per_blk: usize,
    p2_per_blk: usize,
) -> bool {
    if q4.pool2_dtype != expected_idx_dtype.manifest_tag() {
        return false;
    }
    if manifest.kv_dtype != format!("{expected_kv_dtype:?}") {
        return false;
    }
    let Some(p1_total) =
        validate_v5_super_blob_refs(&q4.pool1_qsa_kv, p1_per_blk, QWEN4_V5_BLOCKS_PER_BLOB)
    else {
        return false;
    };
    if p2_per_blk == 0 {
        return q4.pool2_indexer_k.is_empty();
    }
    let Some(p2_total) =
        validate_v5_super_blob_refs(&q4.pool2_indexer_k, p2_per_blk, QWEN4_V5_BLOCKS_PER_BLOB)
    else {
        return false;
    };
    p2_total == p1_total
}

pub(super) fn qwen4_v5_contiguous_block_runs(blocks: &[usize]) -> Vec<(usize, usize, usize)> {
    coalesce_contiguous_block_runs(blocks)
}

pub(super) fn qwen4_v5_contiguous_valid_block_runs(
    block_ids: &[i32],
    num_kv_blocks: u64,
) -> Vec<(usize, usize, usize)> {
    coalesce_contiguous_valid_block_runs(block_ids, num_kv_blocks)
}

impl KvTierTarget for Qwen4FullGpuRunner {
    fn kv_tier_layout(&self) -> KvTierLayout {
        let kv_row_bytes = self.kv_dtype.bytes_per_kv_head_token(256);
        let one_kv_bytes = QWEN4_QSA_PAGE_SIZE * self.qsa_kv_heads * kv_row_bytes;
        let comp_page_size = (QWEN4_QSA_PAGE_SIZE * self.dcp) / QWEN4_QSA_COMPRESS_RATIO;
        let p2_per_blk: usize = self
            .qsa_pools
            .iter()
            .map(|p| {
                if p.compressed_k_cache.is_some() {
                    self.qsa_indexer_dtype
                        .bytes_per_compressed_page(comp_page_size as u64, p.idx_dim as u64)
                        as usize
                } else {
                    0
                }
            })
            .sum();
        let gdn_ssm_slot = self.gdn_v_heads * 128 * 128 * 4;
        let gdn_conv_slot = 3 * self.gdn_conv_ch * 2;
        KvTierLayout {
            arch: ModelArch::Qwen4Moe35BA3B,
            kv_dtype: self.kv_dtype,
            pool2_dtype: self.qsa_indexer_dtype.manifest_tag().to_string(),
            page_size: QWEN4_QSA_PAGE_SIZE as u32,
            tp: self.tp as u32,
            dcp: self.dcp as u32,
            rank: self.rank as u32,
            pool1_bytes_per_block: self.qsa_pools.len() * one_kv_bytes * 2,
            pool2_bytes_per_block: p2_per_blk,
            state_primary_bytes: self.gdn_pools.len() * gdn_ssm_slot,
            state_secondary_bytes: self.gdn_pools.len() * gdn_conv_slot,
            state_aux_bytes: if self.ple_conv_state.is_some() {
                QWEN4_PLE_STATE_LEN * QWEN4_HC_HIDDEN * 2
            } else {
                0
            },
            draft_ring_bytes: 0,
            replica_group: KvReplicaGroup::compute(self.rank as u32, self.tp as u32, self.dcp as u32, 2),
            blocks_per_blob: QWEN4_V5_BLOCKS_PER_BLOB,
        }
    }

    fn pool1_kv_planes(&self) -> Vec<KvPoolPlane> {
        let kv_row_bytes = self.kv_dtype.bytes_per_kv_head_token(256);
        let one_kv_bytes = QWEN4_QSA_PAGE_SIZE * self.qsa_kv_heads * kv_row_bytes;
        self.qsa_pools
            .iter()
            .map(|p| KvPoolPlane {
                k_ptr: p.k_cache.as_ptr() as *const u8,
                v_ptr: p.v_cache.as_ptr() as *const u8,
                k_mut: p.k_cache.raw_mut_ptr() as *mut u8,
                v_mut: p.v_cache.raw_mut_ptr() as *mut u8,
                block_bytes: one_kv_bytes,
            })
            .collect()
    }

    fn pool2_aux_planes(&self) -> Vec<AuxPoolPlane> {
        self.qwen4_aux_planes_for_indexer(self.qsa_indexer_dtype)
    }
}

impl Qwen4FullGpuRunner {
    fn qwen4_aux_planes_for_indexer(&self, idx_dtype: QsaIndexerDType) -> Vec<AuxPoolPlane> {
        let comp_page_size = (QWEN4_QSA_PAGE_SIZE * self.dcp) / QWEN4_QSA_COMPRESS_RATIO;
        self.qsa_pools
            .iter()
            .filter_map(|p| {
                p.compressed_k_cache.as_ref().map(|ck| AuxPoolPlane {
                    ptr: ck.as_ptr() as *const u8,
                    mut_ptr: ck.raw_mut_ptr() as *mut u8,
                    block_bytes: idx_dtype
                        .bytes_per_compressed_page(comp_page_size as u64, p.idx_dim as u64)
                        as usize,
                })
            })
            .collect()
    }

    pub fn attach_ssd_prefix_cache(
        &mut self,
        store: Arc<V5DiskPrefixStore>,
        coord: Arc<V5WriteCoordinator>,
    ) {
        self.ssd_store = Some(store);
        self.ssd_coord = Some(coord);
    }

    pub fn attach_ssd_from_kv_manager(&mut self, kv_mgr: &KvCacheManager) -> bool {
        if let (Some(store), Some(coord)) = (kv_mgr.ssd_store(), kv_mgr.ssd_coord()) {
            if let Some(pool) = kv_mgr.l2_pool() {
                crate::common::kv_tier::register_ssd_l2_pool_for_coord(coord, pool);
            }
            self.ssd_store = Some(Arc::clone(store));
            self.ssd_coord = Some(Arc::clone(coord));
            true
        } else {
            false
        }
    }

    pub fn ssd_store(&self) -> Option<&Arc<V5DiskPrefixStore>> {
        self.ssd_store.as_ref()
    }

    pub fn ssd_coord(&self) -> Option<&Arc<V5WriteCoordinator>> {
        self.ssd_coord.as_ref()
    }

    pub fn retire_kv_blocks_deferred(
        &self,
        kv_mgr: &mut KvCacheManager,
        block_ids: &[u32],
        retire_epoch: u64,
        completed_epoch: u64,
    ) -> usize {
        for &bid in block_ids {
            if let Ok(b) = i32::try_from(bid) {
                kv_mgr.free_kv_block_deferred(b, retire_epoch);
            }
        }
        kv_mgr.reclaim_retired_blocks(completed_epoch)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn export_qwen4_checkpoint_to_ssd_nonblocking(
        &self,
        request_id: u64,
        key: &str,
        identity: &str,
        prefix_len: u32,
        kv_block_ids: &[i32],
        pool3_ckpt_slot: Option<usize>,
        live_slot: usize,
        prompt_end: bool,
        require_pool3_ckpt: bool,
    ) -> Result<AdmitOutcome> {
        self.export_qwen4_checkpoint_to_ssd_nonblocking_with_indexer(
            request_id,
            key,
            identity,
            prefix_len,
            kv_block_ids,
            pool3_ckpt_slot,
            live_slot,
            prompt_end,
            require_pool3_ckpt,
            QsaIndexerDType::Fp16,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn export_qwen4_checkpoint_to_ssd_nonblocking_with_indexer(
        &self,
        request_id: u64,
        key: &str,
        identity: &str,
        prefix_len: u32,
        kv_block_ids: &[i32],
        pool3_ckpt_slot: Option<usize>,
        live_slot: usize,
        prompt_end: bool,
        require_pool3_ckpt: bool,
        idx_dtype: QsaIndexerDType,
    ) -> Result<AdmitOutcome> {
        let Some(ref coord) = self.ssd_coord else {
            return Ok(AdmitOutcome::CapacityUnavailable);
        };
        let p1_planes = self.pool1_kv_planes();
        let p2_planes = self.qwen4_aux_planes_for_indexer(idx_dtype);
        let gdn_layers = self.gdn_pools.len();
        let valid_blocks: Vec<usize> = kv_block_ids
            .iter()
            .copied()
            .filter(|&b| b >= 0 && (b as u64) < self.num_kv_blocks)
            .map(|b| b as usize)
            .collect();

        let p1_per_blk: usize = p1_planes.iter().map(|p| p.block_bytes * 2).sum();
        let p2_per_blk: usize = p2_planes.iter().map(|p| p.block_bytes).sum();
        let gdn_ssm_slot_bytes = self.gdn_v_heads * 128 * 128 * 4;
        let gdn_conv_slot_bytes = 3 * self.gdn_conv_ch * 2;
        let p3_ssm_bytes = gdn_layers * gdn_ssm_slot_bytes;
        let p3_conv_bytes = gdn_layers * gdn_conv_slot_bytes;
        let p4_ple_bytes = if self.ple_conv_state.is_some() {
            QWEN4_PLE_STATE_LEN * QWEN4_HC_HIDDEN * 2
        } else {
            0
        };
        let est_bytes = (valid_blocks.len() * (p1_per_blk + p2_per_blk)
            + p3_ssm_bytes
            + p3_conv_bytes
            + p4_ple_bytes) as u64;
        if est_bytes == 0 {
            return Ok(AdmitOutcome::CapacityUnavailable);
        }

        // Fail-closed Pool 3 checkpoint check BEFORE reserving coordinator budget!
        let expected_ckpt_offset = i32::try_from(prefix_len).ok();
        let resolved_pool3_ckpt = pool3_ckpt_slot.filter(|&cs| {
            cs < self.pool3_bank.capacity_slots()
                && self.pool3_bank.gdn_ssm().len() == gdn_layers
                && self.pool3_bank.gdn_conv().len() == gdn_layers
                && (p4_ple_bytes == 0 || self.pool3_bank.ple_conv().is_some())
                && if require_pool3_ckpt {
                    expected_ckpt_offset.is_some_and(|off| self.pool3_bank.has_committed(cs, off))
                } else {
                    self.pool3_bank.has_committed(cs, -1)
                }
        });
        if require_pool3_ckpt && resolved_pool3_ckpt.is_none() {
            return Ok(AdmitOutcome::CapacityUnavailable);
        }

        let seq_no = self.ssd_ticket_seq.fetch_add(1, Ordering::Relaxed);
        let ticket = TicketId {
            request_id,
            sequence: seq_no,
        };
        let descriptor = format!(
            "qwen4_r{}_tp{}_dcp{}_len{}_blks{}",
            self.rank,
            self.tp,
            self.dcp,
            prefix_len,
            valid_blocks.len()
        );
        let (outcome, _) = coord.try_admit(ticket, key, est_bytes, &descriptor);
        if outcome != AdmitOutcome::Accepted {
            return Ok(outcome);
        }

        let l2_pool = resolve_ssd_l2_pool_for_coord(coord, &self.runtime);
        // Hold acquired `ClassB` leases outside the fallible closure so `copy_stream.synchronize()`
        // ALWAYS finishes before any in-flight pinned lease drops on `Err`!
        let mut payloads: Vec<L2StagingLease> = Vec::new();
        let capture_counts = (|| -> Result<[usize; 5]> {
            self.runtime.set_device(self.device_id)?;
            let fence_ev = self.runtime.create_event()?;
            fence_ev.record(&self.stream)?;
            self.copy_stream.wait_event(&fence_ev)?;

            let p1_leases = export_layer_major_kv_super_blobs(
                &self.runtime,
                &self.copy_stream,
                &l2_pool,
                &p1_planes,
                &valid_blocks,
                QWEN4_V5_BLOCKS_PER_BLOB,
            )?;
            let p1_count = p1_leases.len();
            payloads.extend(p1_leases);

            let p2_leases = export_layer_major_aux_super_blobs(
                &self.runtime,
                &self.copy_stream,
                &l2_pool,
                &p2_planes,
                &valid_blocks,
                QWEN4_V5_BLOCKS_PER_BLOB,
            )?;
            let p2_count = p2_leases.len();
            payloads.extend(p2_leases);

            let slot = live_slot % self.max_seq_slots;
            let live_ssm_stride = self.max_spec_slots * gdn_ssm_slot_bytes;
            let live_conv_stride = self.gdn_conv_state_len * self.gdn_conv_ch * 2;
            let ssm_regions: Vec<StateRegion> = self
                .gdn_pools
                .iter()
                .enumerate()
                .map(|(i, pool)| unsafe {
                    let src = if let Some(cs) = resolved_pool3_ckpt {
                        (self.pool3_bank.gdn_ssm()[i].as_ptr() as *const u8)
                            .add(cs * gdn_ssm_slot_bytes)
                    } else {
                        (pool.ssm_state.as_ptr() as *const u8).add(slot * live_ssm_stride)
                    };
                    StateRegion {
                        src_ptr: src,
                        dst_ptr: std::ptr::null_mut(),
                        byte_len: gdn_ssm_slot_bytes,
                    }
                })
                .collect();
            let conv_regions: Vec<StateRegion> = self
                .gdn_pools
                .iter()
                .enumerate()
                .map(|(i, pool)| unsafe {
                    let src = if let Some(cs) = resolved_pool3_ckpt {
                        (self.pool3_bank.gdn_conv()[i].as_ptr() as *const u8)
                            .add(cs * gdn_conv_slot_bytes)
                    } else {
                        (pool.conv_state.as_ptr() as *const u8).add(slot * live_conv_stride)
                    };
                    StateRegion {
                        src_ptr: src,
                        dst_ptr: std::ptr::null_mut(),
                        byte_len: gdn_conv_slot_bytes,
                    }
                })
                .collect();
            let ple_regions: Vec<StateRegion> = if p4_ple_bytes > 0 {
                let live_ple_stride = self.ple_state_buf_len * QWEN4_HC_HIDDEN * 2;
                let src = unsafe {
                    match (resolved_pool3_ckpt, self.pool3_bank.ple_conv(), &self.ple_conv_state) {
                        (Some(cs), Some(ref pckpt), _) => {
                            (pckpt.as_ptr() as *const u8).add(cs * p4_ple_bytes)
                        }
                        (_, _, Some(ref plive)) if !require_pool3_ckpt => {
                            (plive.as_ptr() as *const u8).add(slot * live_ple_stride)
                        }
                        _ => std::ptr::null(),
                    }
                };
                if src.is_null() {
                    Vec::new()
                } else {
                    vec![StateRegion {
                        src_ptr: src,
                        dst_ptr: std::ptr::null_mut(),
                        byte_len: p4_ple_bytes,
                    }]
                }
            } else {
                Vec::new()
            };

            let ssm_lease = export_state_regions_to_lease(
                &self.runtime,
                &self.copy_stream,
                &l2_pool,
                &ssm_regions,
            )?;
            let ssm_count = usize::from(ssm_lease.is_some());
            if let Some(l) = ssm_lease {
                payloads.push(l);
            }
            let conv_lease = export_state_regions_to_lease(
                &self.runtime,
                &self.copy_stream,
                &l2_pool,
                &conv_regions,
            )?;
            let conv_count = usize::from(conv_lease.is_some());
            if let Some(l) = conv_lease {
                payloads.push(l);
            }
            let ple_lease = export_state_regions_to_lease(
                &self.runtime,
                &self.copy_stream,
                &l2_pool,
                &ple_regions,
            )?;
            let ple_count = usize::from(ple_lease.is_some());
            if let Some(l) = ple_lease {
                payloads.push(l);
            }

            Ok([p1_count, p2_count, ssm_count, conv_count, ple_count])
        })();

        // Unconditional single stream sync BEFORE any `ClassB` lease can drop on Ok or Err!
        let sync_res = if !payloads.is_empty() {
            self.copy_stream.synchronize()
        } else {
            Ok(())
        };
        let capture_res = capture_counts.and_then(|counts| sync_res.map(|()| (payloads, counts)));

        let (payloads, counts) = fail_v5_ticket_on_err(coord, ticket, capture_res)?;
        let manifest_key = key.to_string();
        let manifest_identity = identity.to_string();
        let manifest_provenance = format!("rank={}:tp={}:dcp={}", self.rank, self.tp, self.dcp);
        let manifest_kv_dtype = format!("{:?}", self.kv_dtype);
        let manifest_pool2_dtype = idx_dtype.manifest_tag().to_string();
        let layout_idx_suffix = if idx_dtype == QsaIndexerDType::Int8 {
            "_idxint8"
        } else {
            ""
        };
        let manifest_layout = format!(
            "qsa_p{}_dcp{}_sb{}{}",
            QWEN4_QSA_PAGE_SIZE, self.dcp, QWEN4_V5_BLOCKS_PER_BLOB, layout_idx_suffix
        );
        let expected_refs: usize = counts.iter().sum();

        submit_pinned_v5_checkpoint(coord, ticket, payloads, move |refs: &[BlobRef]| {
            if refs.len() != expected_refs {
                return Err(Sm75Error::Internal(format!(
                    "qwen4 v5 manifest ref count mismatch: got {}, expected {expected_refs}",
                    refs.len()
                )));
            }
            let mut c = 0usize;
            let mut take = |n: usize| -> Vec<BlobRef> {
                let out = refs[c..c + n].to_vec();
                c += n;
                out
            };
            Ok(DiskCheckpointManifest {
                key: manifest_key.clone(),
                identity: manifest_identity,
                family: "qwen4_full".to_string(),
                kind: "prefix".to_string(),
                length: prefix_len,
                prefix: manifest_key,
                provenance: manifest_provenance,
                kv_dtype: manifest_kv_dtype,
                layout: manifest_layout,
                page_identity: Vec::new(),
                kv_bundles: Vec::new(),
                prompt_end,
                payload: Some(ModelPayloadManifest::Qwen4(Qwen4PayloadManifest {
                    pool1_qsa_kv: take(counts[0]),
                    pool2_indexer_k: take(counts[1]),
                    pool3_gdn_ssm: take(counts[2]),
                    pool3_gdn_conv: take(counts[3]),
                    pool4_ple_conv: take(counts[4]),
                    pool2_dtype: manifest_pool2_dtype,
                })),
                created_ns: 0,
            })
        })
    }

    pub fn restore_qwen4_checkpoint_from_ssd(
        &mut self,
        key: &str,
        identity: &str,
        dst_kv_block_ids: &[i32],
        dst_live_slot: usize,
    ) -> Result<Option<StreamBatchTelemetry>> {
        self.restore_qwen4_checkpoint_from_ssd_with_indexer(
            key,
            identity,
            dst_kv_block_ids,
            dst_live_slot,
            QsaIndexerDType::Fp16,
        )
    }

    pub fn restore_qwen4_checkpoint_from_ssd_with_indexer(
        &mut self,
        key: &str,
        identity: &str,
        dst_kv_block_ids: &[i32],
        dst_live_slot: usize,
        idx_dtype: QsaIndexerDType,
    ) -> Result<Option<StreamBatchTelemetry>> {
        Ok(self
            .restore_qwen4_checkpoint_from_ssd_inner_with_indexer(
                key,
                identity,
                dst_kv_block_ids,
                dst_live_slot,
                idx_dtype,
            )?
            .map(|(_, telemetry)| telemetry))
    }

    pub(super) fn restore_qwen4_checkpoint_from_ssd_inner(
        &mut self,
        key: &str,
        identity: &str,
        dst_kv_block_ids: &[i32],
        dst_live_slot: usize,
    ) -> Result<Option<(u32, StreamBatchTelemetry)>> {
        self.restore_qwen4_checkpoint_from_ssd_inner_with_indexer(
            key,
            identity,
            dst_kv_block_ids,
            dst_live_slot,
            QsaIndexerDType::Fp16,
        )
    }

    pub(super) fn restore_qwen4_checkpoint_from_ssd_inner_with_indexer(
        &mut self,
        key: &str,
        identity: &str,
        dst_kv_block_ids: &[i32],
        dst_live_slot: usize,
        idx_dtype: QsaIndexerDType,
    ) -> Result<Option<(u32, StreamBatchTelemetry)>> {
        let Some(ref store) = self.ssd_store else {
            return Ok(None);
        };
        let (manifest, mut session) = match store.open_stream(key, identity) {
            Ok(v) => v,
            Err(_) => return Ok(None),
        };

        let p1_planes = self.pool1_kv_planes();
        let p2_planes = self.qwen4_aux_planes_for_indexer(idx_dtype);
        let p1_per_blk: usize = p1_planes.iter().map(|p| p.block_bytes * 2).sum();
        let p2_per_blk: usize = p2_planes.iter().map(|p| p.block_bytes).sum();

        let (p1_refs, p2_refs, ssm_refs, conv_refs, ple_refs) = match manifest.payload.as_ref() {
            Some(ModelPayloadManifest::Qwen4(q4)) => {
                if !validate_qwen4_v5_restore_manifest(
                    &manifest,
                    q4,
                    self.kv_dtype,
                    idx_dtype,
                    p1_per_blk,
                    p2_per_blk,
                ) {
                    tracing::warn!(
                        rank = self.rank,
                        manifest_pool2_dtype = %q4.pool2_dtype,
                        expected_pool2_dtype = idx_dtype.manifest_tag(),
                        manifest_kv_dtype = %manifest.kv_dtype,
                        expected_kv_dtype = ?self.kv_dtype,
                        "rejecting mismatched Qwen4 V5 SSD checkpoint before O_DIRECT read"
                    );
                    session.finish();
                    return Ok(None);
                }
                (
                    &q4.pool1_qsa_kv,
                    &q4.pool2_indexer_k,
                    &q4.pool3_gdn_ssm,
                    &q4.pool3_gdn_conv,
                    &q4.pool4_ple_conv,
                )
            }
            Some(ModelPayloadManifest::Hybrid(h)) => {
                let valid = h.pool2_dtype == idx_dtype.manifest_tag()
                    && manifest.kv_dtype == format!("{:?}", self.kv_dtype)
                    && validate_v5_super_blob_refs(&h.pool1_kv, p1_per_blk, QWEN4_V5_BLOCKS_PER_BLOB)
                        .zip(validate_v5_super_blob_refs(
                            &h.pool2_indexer_k,
                            p2_per_blk,
                            QWEN4_V5_BLOCKS_PER_BLOB,
                        ))
                        .is_some_and(|(a, b)| p2_per_blk == 0 || a == b);
                if !valid {
                    session.finish();
                    return Ok(None);
                }
                (
                    &h.pool1_kv,
                    &h.pool2_indexer_k,
                    &h.state_primary,
                    &h.state_secondary,
                    &h.state_aux,
                )
            }
            _ => {
                session.finish();
                return Ok(None);
            }
        };

        let l2_pool = match self.ssd_coord.as_ref() {
            Some(c) => resolve_ssd_l2_pool_for_coord(c, &self.runtime),
            None => sm75_kvcache::L2HostSlabPool::new(&self.runtime, Default::default()),
        };

        let all_refs: Vec<&BlobRef> = p1_refs
            .iter()
            .chain(p2_refs.iter())
            .chain(ssm_refs.iter())
            .chain(conv_refs.iter())
            .chain(ple_refs.iter())
            .collect();
        let (leases, telemetry) = read_v5_blobs_into_pinned_leases(&session, &l2_pool, &all_refs)?;
        session.finish();

        self.runtime.set_device(self.device_id)?;
        let slot = dst_live_slot % self.max_seq_slots;
        let gdn_ssm_slot_bytes = self.gdn_v_heads * 128 * 128 * 4;
        let gdn_conv_slot_bytes = 3 * self.gdn_conv_ch * 2;
        let live_ssm_stride = self.max_spec_slots * gdn_ssm_slot_bytes;
        let live_conv_stride = self.gdn_conv_state_len * self.gdn_conv_ch * 2;

        let n1 = p1_refs.len();
        let n2 = p2_refs.len();
        let n3 = ssm_refs.len();
        let n4 = conv_refs.len();
        let n5 = ple_refs.len();
        let (p1_leases, rest) = leases.split_at(n1);
        let (p2_leases, rest) = rest.split_at(n2);
        let (ssm_leases, rest) = rest.split_at(n3);
        let (conv_leases, ple_leases) = rest.split_at(n4);

        let restore_res = (|| -> Result<()> {
            restore_layer_major_kv_super_blobs(
                &self.runtime,
                &self.stream,
                &p1_planes,
                dst_kv_block_ids,
                self.num_kv_blocks,
                p1_leases,
            )?;
            restore_layer_major_aux_super_blobs(
                &self.runtime,
                &self.stream,
                &p2_planes,
                dst_kv_block_ids,
                self.num_kv_blocks,
                p2_leases,
                QWEN4_V5_BLOCKS_PER_BLOB,
            )?;
            if let Some(ssm_l) = ssm_leases.first() {
                let regs: Vec<StateRegion> = self
                    .gdn_pools
                    .iter()
                    .map(|pool| unsafe {
                        StateRegion {
                            src_ptr: std::ptr::null(),
                            dst_ptr: (pool.ssm_state.raw_mut_ptr() as *mut u8)
                                .add(slot * live_ssm_stride),
                            byte_len: gdn_ssm_slot_bytes,
                        }
                    })
                    .collect();
                restore_state_regions_from_lease(&self.runtime, &self.stream, &regs, ssm_l)?;
            }
            if let Some(conv_l) = conv_leases.first() {
                let regs: Vec<StateRegion> = self
                    .gdn_pools
                    .iter()
                    .map(|pool| unsafe {
                        StateRegion {
                            src_ptr: std::ptr::null(),
                            dst_ptr: (pool.conv_state.raw_mut_ptr() as *mut u8)
                                .add(slot * live_conv_stride),
                            byte_len: gdn_conv_slot_bytes,
                        }
                    })
                    .collect();
                restore_state_regions_from_lease(&self.runtime, &self.stream, &regs, conv_l)?;
            }
            if n5 > 0 {
                if let (Some(ple_l), Some(ref ple_live)) = (ple_leases.first(), &self.ple_conv_state)
                {
                    let p4_bytes = (QWEN4_PLE_STATE_LEN * QWEN4_HC_HIDDEN * 2).min(ple_l.logical_len());
                    let live_ple_stride = self.ple_state_buf_len * QWEN4_HC_HIDDEN * 2;
                    let regs = vec![StateRegion {
                        src_ptr: std::ptr::null(),
                        dst_ptr: unsafe {
                            (ple_live.raw_mut_ptr() as *mut u8).add(slot * live_ple_stride)
                        },
                        byte_len: p4_bytes,
                    }];
                    restore_state_regions_from_lease(&self.runtime, &self.stream, &regs, ple_l)?;
                }
            }
            Ok(())
        })();

        let sync_res = self.stream.synchronize();
        drop(leases);
        restore_res?;
        sync_res?;
        self.slot_uploaded_bt_len[slot] = 0;
        self.ssd_restored_slots[slot] = true;
        if let Some(ref coord) = self.ssd_coord {
            coord
                .metrics()
                .record_restore(telemetry.bytes_read, telemetry.mib_per_s);
        }
        Ok(Some((manifest.length, telemetry)))
    }
}
