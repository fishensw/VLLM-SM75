//! L3 V5 O_DIRECT SSD prefix checkpointing and SWA-ring snapshot helpers for `MuseGlimmerGpuRunner`.
use super::*;

/// Derive a V5-compliant 64-hex SHA-256 checkpoint key from an engine-supplied
/// `(identity_key, checkpoint_key)` scoped to a `KvReplicaGroup` (independent of `is_on_grid`,
/// so `export_ssd_v5_checkpoint` and `restore_ssd_v5_checkpoint` always address the exact same key).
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

/// Derive a V5-compliant 64-hex SHA-256 checkpoint key for `(group_identity, context_len, kv_dtype, prompt_end)`.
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

/// Maximum Pool 1B Global NoPE KV blocks packed per V5 SSD super-blob in layer-major order
/// `[layer][K_nblks][V_nblks]` (`64` blocks = 1,024 tokens -> only `128` blobs at 131K context
/// instead of `8,192` per-block blobs!).
pub const MUSE_V5_BLOCKS_PER_BLOB: usize = 64;

/// Coalesce a slice of non-negative GPU block IDs into maximal contiguous runs
/// `(start_idx, first_block_id, run_len)` where `block_ids[start_idx + j] == first_block_id + j`,
/// turning contiguous KV pages into a single pinned DMA transfer per layer K/V half.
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

/// Exact byte geometry of a Pool 1A 39-layer `SwaRing(2064)` FP16 snapshot per sequence slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MuseV5SwaRingSnapshotMeta {
    pub num_swa_layers: usize,
    pub swa_ring_cap: usize,
    pub kv_heads_local: usize,
    pub head_dim: usize,
}

impl MuseV5SwaRingSnapshotMeta {
    #[inline]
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

    #[inline]
    pub fn row_bytes(&self) -> usize {
        self.kv_heads_local
            .saturating_mul(self.head_dim)
            .saturating_mul(2)
    }

    #[inline]
    pub fn active_rows_for_context(&self, context_len: usize) -> usize {
        context_len.min(self.swa_ring_cap)
    }

    #[inline]
    pub fn per_layer_half_bytes_for_context(&self, context_len: usize) -> usize {
        self.active_rows_for_context(context_len)
            .saturating_mul(self.row_bytes())
    }

    #[inline]
    pub fn snapshot_bytes_for_context(&self, context_len: usize) -> usize {
        self.num_swa_layers
            .saturating_mul(2)
            .saturating_mul(self.per_layer_half_bytes_for_context(context_len))
    }

    #[inline]
    pub fn full_ring_snapshot_bytes(&self) -> usize {
        self.snapshot_bytes_for_context(self.swa_ring_cap)
    }
}

/// Derive a rank-disjoint V5 `TicketId::request_id` from `(rank, identity_key, checkpoint_key, token_len)`
/// so sibling replica-group leaders sharing a process-wide `V5WriteCoordinator` (e.g. TP4 rank 0 & rank 2)
/// NEVER collide on the same `TicketId`.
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

/// Resolve `(identity, checkpoint_key)` for Muse V5 SSD store/lookup:
/// - Engine hook (`engine_checkpoint_key = Some(ck)`) with `group.group_id == 0`: uses
///   `(base_identity, ck)` directly so `island.rs::try_restore_ssd_v5_for_request`'s
///   `list_checkpoints(Some(identity_key), ...)` matches Group 0 with 100% key parity.
/// - Engine hook with `group.group_id > 0`: uses `(group_identity, muse_v5_engine_checkpoint_key(...))`
///   with zero collision against Group 0.
/// - Standalone API (`engine_checkpoint_key = None`): uses `(group_identity, muse_v5_checkpoint_key(...))`.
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
fn build_muse_v5_checkpoint_manifest_with_key(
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

/// Construct a dual-pool Muse-Glimmer `DiskCheckpointManifest` honoring `KvReplicaGroup`:
/// - Pool 1B (`pool1b_global_nope_kv`): indexed into both `kv_bundles` (branch-shared append log)
///   and `MuseGlimmerPayloadManifest` — written ONLY on `group.is_leader == true`.
/// - Pool 1A (`pool1a_swa_ring_snapshot`): trailing `SwaRing(2064)` FP16 snapshot persisted in
///   the checkpoint / ping-pong slot so SSD restore avoids recomputing the trailing 2048 tokens.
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

/// Non-blocking outcome of [`MuseGlimmerGpuRunner::export_prefix_to_ssd_v5`].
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

/// Outcome of [`MuseGlimmerGpuRunner::restore_prefix_from_ssd_v5`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MuseV5RestoreOutcome {
    pub restored_global_pages: usize,
    pub restored_swa_bytes: usize,
    pub swa_ring_pos: u64,
    pub used_replica_broadcast: bool,
    pub telemetry: StreamBatchTelemetry,
}

pub(super) struct MuseV5RestoredPayload {
    pub(super) pool1b_blobs: Vec<Vec<u8>>,
    pub(super) pool1a_swa_blob: Option<Vec<u8>>,
    pub(super) swa_ring_pos: u64,
    telemetry: StreamBatchTelemetry,
}

const MUSE_V5_BROADCAST_CACHE_MAX_ENTRIES: usize = 16;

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

/// Optional L3 V5 SSD prefix cache handle attached to [`MuseGlimmerGpuRunner`].
pub(super) struct MuseV5SsdHandle {
    store: Arc<V5DiskPrefixStore>,
    coord: Arc<V5WriteCoordinator>,
    replica_group: KvReplicaGroup,
    writer_id: u64,
    next_seq: AtomicU64,
}

impl MuseV5SsdHandle {
    fn new(
        store: Arc<V5DiskPrefixStore>,
        coord: Arc<V5WriteCoordinator>,
        replica_group: KvReplicaGroup,
    ) -> Self {
        let writer_id = if replica_group.is_leader {
            store.begin_writer()
        } else {
            0
        };
        Self {
            store,
            coord,
            replica_group,
            writer_id,
            next_seq: AtomicU64::new(1),
        }
    }
}

impl Drop for MuseV5SsdHandle {
    fn drop(&mut self) {
        if self.writer_id != 0 {
            self.store.release_writer(self.writer_id);
        }
    }
}

impl MuseGlimmerGpuRunner {
    /// Attach a shared L3 V5 `O_DIRECT` SSD prefix store and write coordinator to this runner.
    pub fn attach_ssd_v5(
        &mut self,
        store: Arc<V5DiskPrefixStore>,
        coord: Arc<V5WriteCoordinator>,
    ) {
        let group = self.ssd_v5_replica_group();
        self.ssd_v5 = Some(MuseV5SsdHandle::new(store, coord, group));
    }

    /// Attach V5 SSD store + coordinator directly from a `KvCacheManager` when enabled.
    pub fn attach_ssd_v5_from_kv_manager(&mut self, kv_mgr: &KvCacheManager) -> bool {
        if let (Some(store), Some(coord)) = (kv_mgr.ssd_store(), kv_mgr.ssd_coord()) {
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

    /// Non-blocking dual-pool Muse prefix export to L3 V5 SSD:
    /// - Non-leader ranks in a `KvReplicaGroup` immediately return `SkippedNonLeader`
    ///   (2x less SSD space/IO on TP4, 4x on TP8!).
    /// - Leader rank calls non-blocking `V5WriteCoordinator::try_admit(...)`, stages Pool 1B
    ///   (13L Global NoPE K/V pages) + Pool 1A (39L `SwaRing(2064)` FP16 trailing window),
    ///   hashes via 4-worker `HashPackPool`, and enqueues async durable commit without blocking.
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
    pub(super) fn export_prefix_to_ssd_v5_inner(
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
        let row_bytes = muse_global_kv_row_bytes(self.kv_dtype, self.meta.head_dim);
        let one_block = MUSE_PAGE_SIZE * self.shard.kv_local * row_bytes;
        let block_payload_bytes = self.global_kv.len() * 2 * one_block;
        let global_total_bytes = block_ids.len().saturating_mul(block_payload_bytes);
        let est_bytes = global_total_bytes.saturating_add(swa_snapshot_bytes);
        if context_len == 0 || est_bytes == 0 || (block_ids.is_empty() && swa_snapshot_bytes == 0) {
            return Err(Sm75Error::InvalidConfig(format!(
                "Muse V5 SSD export requires non-empty payload (context_len={context_len}, blocks={}, swa_bytes={swa_snapshot_bytes})",
                block_ids.len()
            )));
        }

        let coord = Arc::clone(&handle.coord);
        let writer_id = handle.writer_id;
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

        let stage_res: Result<(usize, usize)> = (|| -> Result<(usize, usize)> {
            self.runtime.set_device(self.device_id)?;
            coord.transition_state(ticket, TicketState::Copying)?;

            let num_global_blobs = block_ids.len().div_ceil(MUSE_V5_BLOCKS_PER_BLOB);
            let expected_chunks = num_global_blobs + usize::from(swa_snapshot_bytes > 0);
            let mut payloads: Vec<Vec<u8>> = Vec::with_capacity(expected_chunks);

            // Temporary page-locked bounce buffer for full-bandwidth PCIe D2H DMA across
            // 64-block Global KV super-blobs (`[layer][K_nblks][V_nblks]`) & SWA ring snapshot.
            let max_chunk_blocks = block_ids.len().min(MUSE_V5_BLOCKS_PER_BLOB);
            let max_super_blob_bytes = max_chunk_blocks.saturating_mul(block_payload_bytes);
            let bounce_bytes = max_super_blob_bytes.max(swa_snapshot_bytes).max(16);
            let mut pinned_bounce = PinnedBuffer::new(Arc::clone(&self.runtime), bounce_bytes)?;

            let dma_res: Result<()> = (|| -> Result<()> {
                // 1. Copy Pool 1B (13L Global NoPE K/V pages) in super-blobs of up to
                //    `MUSE_V5_BLOCKS_PER_BLOB` (64) blocks in layer-major order `[layer][K_nblks][V_nblks]`
                //    using contiguous block-run coalescing + pinned bounce DMA!
                for chunk in block_ids.chunks(MUSE_V5_BLOCKS_PER_BLOB) {
                    let n_blks = chunk.len();
                    let chunk_bytes = n_blks * block_payload_bytes;
                    let half_bytes = n_blks * one_block;
                    let runs = muse_v5_contiguous_block_runs(chunk);
                    {
                        let bounce = &mut pinned_bounce.as_mut_slice()[..chunk_bytes];
                        let mut layer_cursor = 0usize;
                        for pool in &self.global_kv {
                            for dev_buf in [&pool.k_cache, &pool.v_cache] {
                                for &(start_idx, first_bid, run_len) in &runs {
                                    let dst_off = layer_cursor + start_idx * one_block;
                                    let copy_len = run_len * one_block;
                                    let dev_off = first_bid * one_block;
                                    unsafe {
                                        let dev_ptr = (dev_buf.as_ptr() as *const u8).add(dev_off)
                                            as *const c_void;
                                        self.runtime.memcpy_d2h_async(
                                            &mut bounce[dst_off..dst_off + copy_len],
                                            dev_ptr,
                                            &self.stream,
                                        )?;
                                    }
                                }
                                layer_cursor += half_bytes;
                            }
                        }
                        debug_assert_eq!(layer_cursor, chunk_bytes);
                    }
                    self.stream.synchronize()?;
                    payloads.push(pinned_bounce.as_slice()[..chunk_bytes].to_vec());
                }

                // 2. Copy Pool 1A (39L SwaRing(2064) FP16 trailing window snapshot) via pinned bounce D2H.
                if swa_snapshot_bytes > 0 {
                    let bounce = &mut pinned_bounce.as_mut_slice()[..swa_snapshot_bytes];
                    self.visit_swa_slot(swa_slot, swa_snapshot_bytes, |src, range| unsafe {
                        self.runtime.memcpy_d2h_async(&mut bounce[range], src, &self.stream)
                    })?;
                    self.stream.synchronize()?;
                    payloads.push(pinned_bounce.as_slice()[..swa_snapshot_bytes].to_vec());
                }
                Ok(())
            })();
            if dma_res.is_err() {
                let _ = self.stream.synchronize();
            }
            drop(pinned_bounce);
            dma_res?;

            coord.transition_state(ticket, TicketState::HostReady)?;
            coord.transition_state(ticket, TicketState::Hashing)?;

            // Use T1A-H1 serialized `coord.hash_pack_ordered(...)` so multi-rank calls on the
            // shared coordinator never collide or cross-wire tickets.
            let chunks = coord.hash_pack_ordered(ticket, payloads)?;
            if chunks.len() != expected_chunks {
                return Err(Sm75Error::Internal(format!(
                    "V5 hash_pack_ordered chunk count mismatch: got {} (want {expected_chunks})",
                    chunks.len()
                )));
            }

            let pool1b_refs: Vec<BlobRef> = chunks[..num_global_blobs]
                .iter()
                .map(|c| BlobRef::new(c.digest().to_string(), c.bytes() as u64))
                .collect();
            let pool1a_ref = if swa_snapshot_bytes > 0 {
                chunks
                    .get(num_global_blobs)
                    .map(|c| BlobRef::new(c.digest().to_string(), c.bytes() as u64))
            } else {
                None
            };

            let manifest = build_muse_v5_checkpoint_manifest_with_key(
                base_identity,
                group,
                group_identity.clone(),
                ckpt_key,
                context_len,
                self.kv_dtype,
                prompt_end,
                pool1b_refs,
                pool1a_ref,
            );
            coord.enqueue_prepared(ticket, writer_id, manifest, chunks, None)?;
            Ok((block_ids.len(), swa_snapshot_bytes))
        })();

        match stage_res {
            Ok((global_pages, swa_ring_bytes)) => Ok(MuseV5ExportOutcome::AdmittedAsync {
                ticket,
                global_pages,
                swa_ring_bytes,
            }),
            Err(err) => {
                let _ = self.stream.synchronize();
                coord.complete_ticket(ticket, Terminal::Failed);
                Err(err)
            }
        }
    }

    /// Restore Pool 1B (13L Global NoPE K/V pages) + Pool 1A (39L `SwaRing(2064)` FP16 snapshot)
    /// from L3 V5 SSD via 8-thread LBA-sorted `O_DIRECT` + SSE4.2 CRC32C verification, sharing the
    /// restored payload across sibling ranks in the same `KvReplicaGroup` via process-local broadcast.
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

    pub(super) fn restore_prefix_from_ssd_v5_inner(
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
        let (group_identity, ckpt_key) = resolve_muse_v5_identity_and_key(
            base_identity,
            checkpoint_key_override,
            group,
            context_len,
            self.kv_dtype,
            prompt_end,
        );

        let (payload, used_replica_broadcast) = if group.dedup_active {
            if let Some(cached) = muse_v5_broadcast_cache_get(store_addr, &ckpt_key) {
                (cached, true)
            } else {
                let Some(loaded) = Self::read_muse_v5_payload_direct(
                    &store,
                    &coord,
                    &ckpt_key,
                    &group_identity,
                )?
                else {
                    return Ok(None);
                };
                muse_v5_broadcast_cache_put(store_addr, ckpt_key.clone(), Arc::clone(&loaded));
                (loaded, false)
            }
        } else {
            let Some(loaded) = Self::read_muse_v5_payload_direct(
                &store,
                &coord,
                &ckpt_key,
                &group_identity,
            )?
            else {
                return Ok(None);
            };
            (loaded, false)
        };

        let row_bytes = muse_global_kv_row_bytes(self.kv_dtype, self.meta.head_dim);
        let one_block = MUSE_PAGE_SIZE * self.shard.kv_local * row_bytes;
        let expected_block_bytes = self.global_kv.len() * 2 * one_block;
        if expected_block_bytes == 0 {
            return Err(Sm75Error::InvalidConfig(
                "Muse V5 SSD restore invalid Pool 1B geometry (expected_block_bytes=0)".to_string(),
            ));
        }
        let mut blob_block_counts = Vec::with_capacity(payload.pool1b_blobs.len());
        let mut total_blocks = 0usize;
        let mut max_blob_bytes = 0usize;
        for (bi, blob) in payload.pool1b_blobs.iter().enumerate() {
            if blob.is_empty() || (blob.len() % expected_block_bytes) != 0 {
                return Err(Sm75Error::InvalidConfig(format!(
                    "Muse V5 SSD restore Pool 1B super-blob[{bi}] size={} is not a positive multiple of block_bytes={expected_block_bytes}",
                    blob.len()
                )));
            }
            let n_blks = blob.len() / expected_block_bytes;
            blob_block_counts.push(n_blks);
            total_blocks = total_blocks.saturating_add(n_blks);
            max_blob_bytes = max_blob_bytes.max(blob.len());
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
        if let Some(ref swa_blob) = payload.pool1a_swa_blob {
            let denom = swa_meta.num_swa_layers.saturating_mul(2);
            if denom == 0 || swa_blob.len() % denom != 0 || swa_blob.len() > max_swa_bytes {
                return Err(Sm75Error::InvalidConfig(format!(
                    "Muse V5 SSD restore Pool 1A SWA blob size={} incompatible with 39L SwaRing({})",
                    swa_blob.len(),
                    self.swa_ring_cap
                )));
            }
            restored_swa_bytes = swa_blob.len();
        }

        self.runtime.set_device(self.device_id)?;
        let bounce_bytes = max_blob_bytes.max(restored_swa_bytes).max(16);
        let mut pinned_bounce = PinnedBuffer::new(Arc::clone(&self.runtime), bounce_bytes)?;

        let dma_res: Result<()> = (|| -> Result<()> {
            // 1. Upload Pool 1B (13L Global NoPE K/V super-blobs in layer-major order
            //    `[layer][K_nblks][V_nblks]`) via pinned bounce + contiguous block-run async H2D!
            let mut block_cursor = 0usize;
            for (blob, &n_blks) in payload.pool1b_blobs.iter().zip(blob_block_counts.iter()) {
                let chunk_ids = &dst_block_ids[block_cursor..block_cursor + n_blks];
                block_cursor += n_blks;
                let chunk_bytes = blob.len();
                let half_bytes = n_blks * one_block;
                let runs = muse_v5_contiguous_block_runs(chunk_ids);
                pinned_bounce.as_mut_slice()[..chunk_bytes].copy_from_slice(blob);
                {
                    let bounce = &pinned_bounce.as_slice()[..chunk_bytes];
                    let mut layer_cursor = 0usize;
                    for pool in &self.global_kv {
                        for dev_buf in [&pool.k_cache, &pool.v_cache] {
                            for &(start_idx, first_bid, run_len) in &runs {
                                let src_off = layer_cursor + start_idx * one_block;
                                let copy_len = run_len * one_block;
                                let dev_off = first_bid * one_block;
                                unsafe {
                                    let dst_ptr = (dev_buf.raw_mut_ptr() as *mut u8).add(dev_off)
                                        as *mut c_void;
                                    self.runtime.memcpy_h2d_async(
                                        dst_ptr,
                                        &bounce[src_off..src_off + copy_len],
                                        &self.stream,
                                    )?;
                                }
                            }
                            layer_cursor += half_bytes;
                        }
                    }
                    debug_assert_eq!(layer_cursor, chunk_bytes);
                }
                self.stream.synchronize()?;
            }

            // 2. Upload Pool 1A (39L SwaRing(2064) FP16 trailing window snapshot) via pinned bounce H2D.
            if let Some(ref swa_blob) = payload.pool1a_swa_blob {
                let bounce = &mut pinned_bounce.as_mut_slice()[..swa_blob.len()];
                bounce.copy_from_slice(swa_blob);
                self.visit_swa_slot(swa_slot, swa_blob.len(), |dst, range| unsafe {
                    self.runtime.memcpy_h2d_async(dst, &bounce[range], &self.stream)
                })?;
                self.stream.synchronize()?;
            }
            Ok(())
        })();
        if dma_res.is_err() {
            let _ = self.stream.synchronize();
        }
        drop(pinned_bounce);
        dma_res?;

        Ok(Some(MuseV5RestoreOutcome {
            restored_global_pages: total_blocks,
            restored_swa_bytes,
            swa_ring_pos: payload.swa_ring_pos,
            used_replica_broadcast,
            telemetry: payload.telemetry,
        }))
    }

    pub(super) fn read_muse_v5_payload_direct(
        store: &Arc<V5DiskPrefixStore>,
        coord: &Arc<V5WriteCoordinator>,
        ckpt_key: &str,
        group_identity: &str,
    ) -> Result<Option<Arc<MuseV5RestoredPayload>>> {
        let (manifest, mut session) = match store.open_stream(ckpt_key, group_identity) {
            Ok(pair) => pair,
            Err(Sm75Error::Internal(ref msg)) if msg.contains("v5_root_missing") => {
                return Ok(None);
            }
            Err(err) => return Err(err),
        };
        let Some(ModelPayloadManifest::MuseGlimmer(muse_payload)) = manifest.payload else {
            session.finish();
            return Err(Sm75Error::InvalidConfig(format!(
                "V5 SSD checkpoint {ckpt_key} does not carry MuseGlimmerPayloadManifest"
            )));
        };

        let n_global = muse_payload.pool1b_global_nope_kv.len();
        let has_swa = muse_payload.pool1a_swa_ring_snapshot.is_some();
        let mut reqs: Vec<OwnedBlobRead> = Vec::with_capacity(n_global + usize::from(has_swa));
        for r in &muse_payload.pool1b_global_nope_kv {
            reqs.push(OwnedBlobRead {
                digest: r.sha256.clone(),
                expected_bytes: r.bytes,
                buf: AlignedBuf::new(r.bytes as usize)?,
            });
        }
        if let Some(ref swa_ref) = muse_payload.pool1a_swa_ring_snapshot {
            reqs.push(OwnedBlobRead {
                digest: swa_ref.sha256.clone(),
                expected_bytes: swa_ref.bytes,
                buf: AlignedBuf::new(swa_ref.bytes as usize)?,
            });
        }

        let telemetry = if reqs.is_empty() {
            StreamBatchTelemetry::default()
        } else {
            session.read_batch_into_aligned_bufs(&mut reqs)?
        };
        session.finish();

        // Record restore throughput telemetry here; `island.rs` records `hit_tokens_total`
        // once after all-rank consensus so multi-rank restores never double-count!
        coord
            .metrics()
            .record_restore(telemetry.bytes_read, telemetry.mib_per_s);

        let mut pool1b_blobs = Vec::with_capacity(n_global);
        for req in reqs.iter().take(n_global) {
            pool1b_blobs.push(req.buf.as_slice().to_vec());
        }
        let pool1a_swa_blob = if has_swa {
            reqs.get(n_global).map(|r| r.buf.as_slice().to_vec())
        } else {
            None
        };

        Ok(Some(Arc::new(MuseV5RestoredPayload {
            pool1b_blobs,
            pool1a_swa_blob,
            swa_ring_pos: muse_payload.swa_ring_pos,
            telemetry,
        })))
    }

}
