//! Thin Qwen3.8-27B L3 V5 `O_DIRECT` SSD prefix cache adapter delegating all zero-copy pinned
//! `ClassB` staging, contiguous-run DMA, in-place `rayon` SHA-256, and LBA-sorted `O_DIRECT`
//! restore to `crate::common::kv_tier`.
//!
//! Writes native `ModelPayloadManifest::Hybrid` (retiring the legacy `Qwen4PayloadManifest` hack!)
//! while still reading legacy `Qwen4PayloadManifest` checkpoints transparently for zero-churn compat.

use super::config::{decode_pool3_ckpt_state_slot, QWEN38_PAGE_SIZE, QWEN38_V5_BLOCKS_PER_BLOB};
use super::forward::Qwen38FullGpuRunner;
use crate::common::kv_tier::{
    coalesce_contiguous_block_runs, export_layer_major_kv_super_blobs,
    export_state_regions_to_lease, fail_v5_ticket_on_err, read_v5_blobs_into_pinned_leases,
    register_ssd_l2_pool_for_coord, resolve_ssd_l2_pool_for_coord,
    restore_layer_major_kv_super_blobs, restore_state_regions_from_lease,
    submit_pinned_v5_checkpoint, validate_v5_super_blob_refs, KvPoolPlane, KvTierTarget,
    StateRegion,
};
use crate::context::splitmix64;
use sm75_core::{KvCacheDType, ModelArch, Result, Sm75Error};
use sm75_cuda::{CudaEvent, PinnedBuffer};
use sm75_kvcache::disk_v5::{
    sha256_hex, BlobRef, DiskCheckpointManifest, HybridTierPayloadManifest, ModelPayloadManifest,
    StreamBatchTelemetry, V5DiskPrefixStore,
};
use sm75_kvcache::disk_v5_coord::{AdmitOutcome, TicketId, V5WriteCoordinator};
use sm75_kvcache::{
    coalesce_contiguous_valid_block_runs, KvCacheManager, KvReplicaGroup, KvTierLayout,
    L2StagingLease,
};
use std::sync::atomic::Ordering;
use std::sync::Arc;

/// Retained for field-layout compatibility with `qwen38/forward.rs`; zero-copy `ClassB` pinned
/// `L2StagingLease`s from `L2HostSlabPool` supersede per-runner bounce rings.
#[allow(dead_code)]
pub(crate) struct Q38SsdExportBounceRing {
    pub(crate) bufs: [PinnedBuffer; 2],
    pub(crate) events: [CudaEvent; 2],
    pub(crate) cap_bytes: usize,
}

#[inline]
pub(crate) fn q38_v5_rank_scoped_keys(
    identity_key: &str,
    checkpoint_key: &str,
    rank: usize,
    tp: usize,
    dcp: usize,
    kv_dtype: KvCacheDType,
) -> (String, String) {
    if rank == 0 {
        return (identity_key.to_string(), checkpoint_key.to_string());
    }
    let rank_identity = sha256_hex(
        format!("qwen38_full:v5:id:{identity_key}:r{rank}:tp{tp}:dcp{dcp}:kv={kv_dtype:?}")
            .as_bytes(),
    );
    let rank_key = sha256_hex(
        format!(
            "qwen38_full:v5:ckpt:{identity_key}:{checkpoint_key}:r{rank}:tp{tp}:dcp{dcp}:kv={kv_dtype:?}"
        )
        .as_bytes(),
    );
    (rank_identity, rank_key)
}

pub(crate) fn q38_v5_contiguous_block_runs(blocks: &[usize]) -> Vec<(usize, usize, usize)> {
    coalesce_contiguous_block_runs(blocks)
}

pub(crate) fn q38_v5_contiguous_valid_block_runs(
    block_ids: &[i32],
    num_kv_blocks: u64,
) -> Vec<(usize, usize, usize)> {
    coalesce_contiguous_valid_block_runs(block_ids, num_kv_blocks)
}

impl KvTierTarget for Qwen38FullGpuRunner {
    fn kv_tier_layout(&self) -> KvTierLayout {
        let kv_row_bytes = self
            .kv_dtype
            .bytes_per_kv_head_token(self.meta.head_dim as u32);
        let one_kv_bytes = QWEN38_PAGE_SIZE * self.attn_kv_heads * kv_row_bytes;
        let gdn_ssm_slot = self.gdn_v_heads * 128 * 128 * 4;
        let gdn_conv_slot = 3 * self.gdn_conv_ch * 2;
        KvTierLayout {
            arch: ModelArch::Qwen38Dense27B,
            kv_dtype: self.kv_dtype,
            pool2_dtype: "none".to_string(),
            page_size: QWEN38_PAGE_SIZE as u32,
            tp: self.tp as u32,
            dcp: self.dcp as u32,
            rank: self.rank as u32,
            pool1_bytes_per_block: self.kv_pools.len() * one_kv_bytes * 2,
            pool2_bytes_per_block: 0,
            state_primary_bytes: self.gdn_pools.len() * gdn_ssm_slot,
            state_secondary_bytes: self.gdn_pools.len() * gdn_conv_slot,
            state_aux_bytes: 0,
            draft_ring_bytes: 0,
            replica_group: KvReplicaGroup::compute(
                self.rank as u32,
                self.tp as u32,
                self.dcp as u32,
                self.meta.num_kv_heads as u32,
            ),
            blocks_per_blob: QWEN38_V5_BLOCKS_PER_BLOB,
        }
    }

    fn pool1_kv_planes(&self) -> Vec<KvPoolPlane> {
        let kv_row_bytes = self
            .kv_dtype
            .bytes_per_kv_head_token(self.meta.head_dim as u32);
        let one_kv_bytes = QWEN38_PAGE_SIZE * self.attn_kv_heads * kv_row_bytes;
        self.kv_pools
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
}

impl Qwen38FullGpuRunner {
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
                register_ssd_l2_pool_for_coord(coord, pool);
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
    pub fn export_qwen38_checkpoint_to_ssd_nonblocking(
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
        let Some(ref coord) = self.ssd_coord else {
            return Ok(AdmitOutcome::CapacityUnavailable);
        };
        let p1_planes = self.pool1_kv_planes();
        let gdn_layers = self.gdn_pools.len();
        let valid_blocks: Vec<usize> = kv_block_ids
            .iter()
            .copied()
            .filter(|&b| b >= 0 && (b as u64) < self.num_kv_blocks)
            .map(|b| b as usize)
            .collect();

        let p1_per_blk: usize = p1_planes.iter().map(|p| p.block_bytes * 2).sum();
        let gdn_ssm_slot_bytes = self.gdn_v_heads * 128 * 128 * 4;
        let gdn_conv_slot_bytes = 3 * self.gdn_conv_ch * 2;
        let p3_ssm_bytes = gdn_layers * gdn_ssm_slot_bytes;
        let p3_conv_bytes = gdn_layers * gdn_conv_slot_bytes;
        let est_bytes = (valid_blocks.len() * p1_per_blk + p3_ssm_bytes + p3_conv_bytes) as u64;
        if est_bytes == 0 {
            return Ok(AdmitOutcome::CapacityUnavailable);
        }

        let expected_ckpt_offset = i32::try_from(prefix_len).ok();
        let resolved_pool3_ckpt = pool3_ckpt_slot.filter(|&cs| {
            cs < self.pool3_bank.capacity_slots()
                && self.pool3_bank.primary.len() == gdn_layers
                && self.pool3_bank.secondary.len() == gdn_layers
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
            "qwen38_r{}_tp{}_dcp{}_len{}_blks{}",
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
        let capture_counts = (|| -> Result<[usize; 3]> {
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
                QWEN38_V5_BLOCKS_PER_BLOB,
            )?;
            let p1_count = p1_leases.len();
            payloads.extend(p1_leases);

            let slot = live_slot % self.max_seq_slots;
            let live_ssm_stride = self.max_spec_slots * gdn_ssm_slot_bytes;
            let live_conv_stride = self.gdn_conv_state_len * self.gdn_conv_ch * 2;
            let ssm_regions: Vec<StateRegion> = self
                .gdn_pools
                .iter()
                .enumerate()
                .map(|(i, pool)| unsafe {
                    let src = if let Some(cs) = resolved_pool3_ckpt {
                        (self.pool3_bank.primary[i].as_ptr() as *const u8)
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
                        (self.pool3_bank.secondary[i].as_ptr() as *const u8)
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
            Ok([p1_count, ssm_count, conv_count])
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
        let manifest_layout = format!(
            "q38_p{}_dcp{}_sb{}",
            QWEN38_PAGE_SIZE, self.dcp, QWEN38_V5_BLOCKS_PER_BLOB
        );
        let expected_refs: usize = counts.iter().sum();

        // Native `ModelPayloadManifest::Hybrid` (retiring legacy `Qwen4PayloadManifest` hack!).
        submit_pinned_v5_checkpoint(coord, ticket, payloads, move |refs: &[BlobRef]| {
            if refs.len() != expected_refs {
                return Err(Sm75Error::Internal(format!(
                    "qwen38 v5 manifest ref count mismatch: got {}, expected {expected_refs}",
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
                family: "qwen38_full".to_string(),
                kind: "prefix".to_string(),
                length: prefix_len,
                prefix: manifest_key,
                provenance: manifest_provenance,
                kv_dtype: manifest_kv_dtype,
                layout: manifest_layout,
                page_identity: Vec::new(),
                kv_bundles: Vec::new(),
                prompt_end,
                payload: Some(ModelPayloadManifest::Hybrid(HybridTierPayloadManifest {
                    arch_tag: "qwen38_full".to_string(),
                    pool1_kv: take(counts[0]),
                    pool2_indexer_k: Vec::new(),
                    pool2_dtype: "none".to_string(),
                    state_primary: take(counts[1]),
                    state_secondary: take(counts[2]),
                    state_aux: Vec::new(),
                    draft_ring: Vec::new(),
                    swa_ring_pos: 0,
                    replica_group_id: 0,
                    replica_is_leader: true,
                })),
                created_ns: 0,
            })
        })
    }

    pub fn restore_qwen38_checkpoint_from_ssd(
        &mut self,
        key: &str,
        identity: &str,
        dst_kv_block_ids: &[i32],
        dst_live_slot: usize,
    ) -> Result<Option<StreamBatchTelemetry>> {
        Ok(self
            .restore_qwen38_checkpoint_from_ssd_inner(
                key,
                identity,
                dst_kv_block_ids,
                dst_live_slot,
            )?
            .map(|(_, telemetry)| telemetry))
    }

    pub(crate) fn restore_qwen38_checkpoint_from_ssd_inner(
        &mut self,
        key: &str,
        identity: &str,
        dst_kv_block_ids: &[i32],
        dst_live_slot: usize,
    ) -> Result<Option<(u32, StreamBatchTelemetry)>> {
        let Some(ref store) = self.ssd_store else {
            return Ok(None);
        };
        let (manifest, mut session) = match store.open_stream(key, identity) {
            Ok(v) => v,
            Err(_) => return Ok(None),
        };
        if manifest.family != "qwen38_full" || manifest.kv_dtype != format!("{:?}", self.kv_dtype) {
            session.finish();
            return Ok(None);
        }
        let p1_planes = self.pool1_kv_planes();
        let p1_per_blk: usize = p1_planes.iter().map(|p| p.block_bytes * 2).sum();

        // Accept native `Hybrid` AND legacy `Qwen4` manifests (fail-closed stride check before I/O!).
        let (p1_refs, ssm_refs, conv_refs) = match manifest.payload.as_ref() {
            Some(ModelPayloadManifest::Hybrid(h)) => {
                if (!h.arch_tag.is_empty() && h.arch_tag != "qwen38_full")
                    || validate_v5_super_blob_refs(&h.pool1_kv, p1_per_blk, QWEN38_V5_BLOCKS_PER_BLOB)
                        .is_none()
                {
                    session.finish();
                    return Ok(None);
                }
                (&h.pool1_kv, &h.state_primary, &h.state_secondary)
            }
            Some(ModelPayloadManifest::Qwen4(q38)) => {
                if validate_v5_super_blob_refs(&q38.pool1_qsa_kv, p1_per_blk, QWEN38_V5_BLOCKS_PER_BLOB)
                    .is_none()
                {
                    session.finish();
                    return Ok(None);
                }
                (&q38.pool1_qsa_kv, &q38.pool3_gdn_ssm, &q38.pool3_gdn_conv)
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
            .chain(ssm_refs.iter())
            .chain(conv_refs.iter())
            .collect();
        let (leases, telemetry) = read_v5_blobs_into_pinned_leases(&session, &l2_pool, &all_refs)?;
        session.finish();

        self.runtime.set_device(self.device_id)?;
        let slot = dst_live_slot % self.max_seq_slots;
        let gdn_ssm_slot_bytes = self.gdn_v_heads * 128 * 128 * 4;
        let gdn_conv_slot_bytes = 3 * self.gdn_conv_ch * 2;
        let live_ssm_stride = self.max_spec_slots * gdn_ssm_slot_bytes;
        let live_conv_stride = self.gdn_conv_state_len * self.gdn_conv_ch * 2;

        let (p1_leases, rest) = leases.split_at(p1_refs.len());
        let (ssm_leases, conv_leases) = rest.split_at(ssm_refs.len());

        let restore_res = (|| -> Result<()> {
            restore_layer_major_kv_super_blobs(
                &self.runtime,
                &self.stream,
                &p1_planes,
                dst_kv_block_ids,
                self.num_kv_blocks,
                p1_leases,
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

    pub(crate) fn attach_shared_ssd_v5_impl(
        &mut self,
        shared: Arc<dyn std::any::Any + Send + Sync>,
    ) -> Result<()> {
        let pair = shared
            .downcast_ref::<(Arc<V5DiskPrefixStore>, Arc<V5WriteCoordinator>)>()
            .ok_or_else(|| {
                Sm75Error::InvalidConfig(
                    "Qwen38FullGpuRunner::attach_shared_ssd_v5 expected (Arc<V5DiskPrefixStore>, Arc<V5WriteCoordinator>)"
                        .to_string(),
                )
            })?;
        self.attach_ssd_prefix_cache(Arc::clone(&pair.0), Arc::clone(&pair.1));
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn export_ssd_v5_checkpoint_impl(
        &mut self,
        identity_key: &str,
        checkpoint_key: &str,
        token_len: u32,
        is_on_grid: bool,
        block_ids: &[i32],
        state_slot: i32,
        _swa_ring_slot: i32,
    ) -> Result<bool> {
        if self.ssd_coord.is_none() || state_slot == -1 {
            return Ok(false);
        }
        let (pool3_ckpt_slot, live_slot, require_pool3_ckpt) =
            if let Some(cs) = decode_pool3_ckpt_state_slot(state_slot) {
                (Some(cs), 0usize, true)
            } else if state_slot >= 0 {
                (None, state_slot as usize, false)
            } else {
                return Ok(false);
            };
        let (rank_identity, rank_key) = q38_v5_rank_scoped_keys(
            identity_key,
            checkpoint_key,
            self.rank,
            self.tp,
            self.dcp,
            self.kv_dtype,
        );
        let mut req_hash = (token_len as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ ((self.rank as u64)
                .wrapping_add(1)
                .wrapping_mul(0xBF58_476D_1CE4_E5B9));
        for &b in identity_key.as_bytes().iter().chain(checkpoint_key.as_bytes()) {
            req_hash = splitmix64(req_hash ^ (b as u64));
        }
        let outcome = self.export_qwen38_checkpoint_to_ssd_nonblocking(
            req_hash.max(1),
            &rank_key,
            &rank_identity,
            token_len,
            block_ids,
            pool3_ckpt_slot,
            live_slot,
            !is_on_grid,
            require_pool3_ckpt,
        )?;
        Ok(matches!(outcome, AdmitOutcome::Accepted))
    }

    pub(crate) fn restore_ssd_v5_checkpoint_impl(
        &mut self,
        identity_key: &str,
        checkpoint_key: &str,
        token_len: u32,
        block_ids: &[i32],
        state_slot: i32,
        _swa_ring_slot: i32,
    ) -> Result<u32> {
        if self.ssd_store.is_none() || state_slot < 0 {
            return Ok(0);
        }
        let (rank_identity, rank_key) = q38_v5_rank_scoped_keys(
            identity_key,
            checkpoint_key,
            self.rank,
            self.tp,
            self.dcp,
            self.kv_dtype,
        );
        match self.restore_qwen38_checkpoint_from_ssd_inner(
            &rank_key,
            &rank_identity,
            block_ids,
            state_slot as usize,
        )? {
            Some((restored_len, _)) => Ok(if restored_len > 0 {
                restored_len
            } else {
                token_len
            }),
            None => Ok(0),
        }
    }
}
