//! Unified `KvCacheManager` coordinating `DecoupledKvAllocator`, `RadixPrefixCache`,
//! `Pool3CheckpointStore` (atomic `(block_hash, layer_idx)` GDN/PLE checkpoints), and
//! `/dev/shm`-free 16 GiB pinned `CpuKvOffloadStore` (save + evict + restore lifecycle + metrics).

use crate::admission::TinyLfuAdmissionFilter;
use crate::capacity::KvCapacityPlan;
use crate::disk_v5::V5DiskPrefixStore;
use crate::disk_v5_coord::{SsdKvMetricsSnapshot, V5WriteCoordinator};
use crate::l2_pool::L2HostSlabPool;
use crate::offload::{
    CpuKvOffloadStore, KvBlockTransferOp, KvOffloadBatchItem, KvRestoreBatchItem,
    KvTransferDirection,
};
use crate::pools::{
    BlockId, DecoupledKvAllocator, Pool3BlockCheckpoint, Pool3CheckpointOp, Pool3CheckpointStore,
    Pool3LayerCheckpoint, Pool3WindowMatch, SwaCheckpointOp, SwaCheckpointPool,
};
use crate::radix::{BlockHash, DFlashWindowMatch, EvictedBlock, PrefixNodeRole, RadixPrefixCache};
use crate::state_tier::{PremixStateTierManager, StateL2DemoteOp, StateL2PromoteOp};
use sm75_core::config::SsdPrefixCacheConfig;
use sm75_core::{EngineMetrics, KvPoolStats, L2StateMetrics, Result, Sm75Error};
use sm75_cuda::CudaRuntime;
use std::ffi::c_void;
use std::sync::atomic::Ordering;
use std::sync::Arc;

#[derive(Debug, Clone, Default)]
pub struct PrefixRestoreResult {
    pub block_ids: Vec<i32>,
    pub matched_hashes: Vec<BlockHash>,
    pub gpu_hit_blocks: usize,
    pub cpu_restored_blocks: usize,
    pub best_checkpoint: Option<(usize, i32)>,
    pub best_checkpoint_hash: Option<BlockHash>,
    pub best_swa_checkpoint: Option<(usize, u32)>,
    pub best_swa_checkpoint_hash: Option<BlockHash>,
    pub swa_restored_from_l2: bool,
    pub restored_transfers: Vec<KvBlockTransferOp>,
}

/// Top-level KV cache manager integrating decoupled 4-pool GPU storage, Radix prefix tree
/// (GDS + Leaf-Last + `leaf_idle_seconds`), Pool 3 atomic GDN/PLE checkpoints, Pool 1A SWA-2048
/// checkpoints (Muse native L1 GPU + L2 Host), and `/dev/shm`-free host-pinned CPU KV offload.
pub struct KvCacheManager {
    allocator: DecoupledKvAllocator,
    radix: RadixPrefixCache,
    pool3: Pool3CheckpointStore,
    swa_ckpt_pool: SwaCheckpointPool,
    offload: Option<Arc<CpuKvOffloadStore>>,
    l2_pool: Option<Arc<L2HostSlabPool>>,
    admission: TinyLfuAdmissionFilter,
    state_tier: Option<PremixStateTierManager>,
    ssd_store: Option<Arc<V5DiskPrefixStore>>,
    ssd_coord: Option<Arc<V5WriteCoordinator>>,
    metrics: Option<Arc<EngineMetrics>>,
    prefix_hit_tokens: u64,
    l1_prefix_hit_tokens: u64,
    l2_prefix_hit_tokens: u64,
    prefix_query_tokens: u64,
    preemptions: u64,
    external_gpu_dma: bool,
    evict_staging_buf: Vec<u8>,
    restore_staging_buf: Vec<u8>,
    pending_kv_transfers: Vec<KvBlockTransferOp>,
    pending_pool3_ops: Vec<Pool3CheckpointOp>,
    pending_swa_ops: Vec<SwaCheckpointOp>,
    pending_l2_demotes: Vec<StateL2DemoteOp>,
    pending_l2_promotes: Vec<StateL2PromoteOp>,
}

impl std::fmt::Debug for KvCacheManager {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("KvCacheManager")
            .field("allocator", &self.allocator)
            .field("gpu_radix_nodes", &self.radix.gpu_resident_count())
            .field("pool3_blocks", &self.pool3.block_count())
            .field("swa_ckpt_blocks", &self.swa_ckpt_pool.block_count())
            .field("has_offload", &self.offload.is_some())
            .field("has_l2_pool", &self.l2_pool.is_some())
            .field("has_ssd_v5", &self.ssd_store.is_some())
            .field("external_gpu_dma", &self.external_gpu_dma)
            .finish()
    }
}

impl KvCacheManager {
    pub fn record_prefix_queries(&mut self, pages: usize) {
        let query_tokens = (pages as u64) * (self.logical_page_size() as u64);
        self.prefix_query_tokens += query_tokens;
        if let Some(ref m) = self.metrics {
            m.prefix_cache_queries_total
                .fetch_add(query_tokens, Ordering::Relaxed);
        }
    }

    /// Record genuinely queried external-tier (L2 Host / L3 SSD / Cross-DP P2P) prefix tokens
    /// without inflating `external_prefix_cache_queries_total` on pure GPU L1 queries.
    pub fn record_external_prefix_query(&self, queried_tokens: u64) {
        if let Some(ref m) = self.metrics {
            m.record_external_prefix_query(queried_tokens);
        }
    }

    /// Record external-tier (L2 Host / L3 SSD / Cross-DP P2P) prefix hit tokens.
    pub fn record_external_prefix_hit(&self, hit_tokens: u64) {
        if let Some(ref m) = self.metrics {
            m.record_external_prefix_hit(hit_tokens);
        }
    }

    pub fn new(plan: KvCapacityPlan, offload: Option<CpuKvOffloadStore>) -> Self {
        Self::new_with_shared_offload(plan, offload.map(Arc::new))
    }

    pub fn new_with_shared_offload(
        plan: KvCapacityPlan,
        offload: Option<Arc<CpuKvOffloadStore>>,
    ) -> Self {
        let staging_len = if offload.is_some() {
            plan.layout.decoupled_page_bytes as usize
        } else {
            0
        };
        let mut pool3 = Pool3CheckpointStore::from_layout(&plan.layout);
        pool3.set_pool3_capacity(plan.pool3_ckpt_slots as usize);
        Self {
            allocator: DecoupledKvAllocator::new(plan),
            radix: RadixPrefixCache::new(),
            pool3,
            swa_ckpt_pool: SwaCheckpointPool::new(),
            offload,
            l2_pool: None,
            admission: TinyLfuAdmissionFilter::default(),
            state_tier: None,
            ssd_store: None,
            ssd_coord: None,
            metrics: None,
            prefix_hit_tokens: 0,
            l1_prefix_hit_tokens: 0,
            l2_prefix_hit_tokens: 0,
            prefix_query_tokens: 0,
            preemptions: 0,
            external_gpu_dma: false,
            evict_staging_buf: vec![0u8; staging_len],
            restore_staging_buf: vec![0u8; staging_len],
            pending_kv_transfers: Vec::new(),
            pending_pool3_ops: Vec::new(),
            pending_swa_ops: Vec::new(),
            pending_l2_demotes: Vec::new(),
            pending_l2_promotes: Vec::new(),
        }
    }

    pub fn new_with_gpu_backing(
        runtime: &Arc<CudaRuntime>,
        plan: KvCapacityPlan,
        offload: Option<CpuKvOffloadStore>,
    ) -> Result<Self> {
        Self::new_with_gpu_backing_and_shared_offload(runtime, plan, offload.map(Arc::new))
    }

    pub fn new_with_gpu_backing_and_shared_offload(
        runtime: &Arc<CudaRuntime>,
        plan: KvCapacityPlan,
        offload: Option<Arc<CpuKvOffloadStore>>,
    ) -> Result<Self> {
        let staging_len = if offload.is_some() {
            plan.layout.decoupled_page_bytes as usize
        } else {
            0
        };
        let mut pool3 = Pool3CheckpointStore::from_layout(&plan.layout);
        pool3.set_pool3_capacity(plan.pool3_ckpt_slots as usize);
        let allocator = DecoupledKvAllocator::new_with_gpu_backing(runtime, plan)?;
        Ok(Self {
            allocator,
            radix: RadixPrefixCache::new(),
            pool3,
            swa_ckpt_pool: SwaCheckpointPool::new(),
            offload,
            l2_pool: None,
            admission: TinyLfuAdmissionFilter::default(),
            state_tier: None,
            ssd_store: None,
            ssd_coord: None,
            metrics: None,
            prefix_hit_tokens: 0,
            l1_prefix_hit_tokens: 0,
            l2_prefix_hit_tokens: 0,
            prefix_query_tokens: 0,
            preemptions: 0,
            external_gpu_dma: false,
            evict_staging_buf: vec![0u8; staging_len],
            restore_staging_buf: vec![0u8; staging_len],
            pending_kv_transfers: Vec::new(),
            pending_pool3_ops: Vec::new(),
            pending_swa_ops: Vec::new(),
            pending_l2_demotes: Vec::new(),
            pending_l2_promotes: Vec::new(),
        })
    }

    pub fn attach_metrics(&mut self, metrics: Arc<EngineMetrics>) {
        if let Some(ref tier) = self.state_tier {
            tier.sync_metrics(&metrics);
        }
        self.metrics = Some(metrics);
        self.sync_l2_pool_metrics();
    }

    /// Attach the manager-owned global [`L2HostSlabPool`] (128 MiB lazy portable chunks,
    /// unified ClassA KV / ClassB L3 staging / ClassC state budget across all DP islands).
    pub fn attach_l2_pool(&mut self, pool: Arc<L2HostSlabPool>) {
        self.l2_pool = Some(pool);
        self.sync_l2_pool_metrics();
    }

    pub fn l2_pool(&self) -> Option<&Arc<L2HostSlabPool>> {
        self.l2_pool.as_ref()
    }

    /// Access the manager's 16 KiB TinyLFU admission filter.
    pub fn admission(&self) -> &TinyLfuAdmissionFilter {
        &self.admission
    }

    pub fn admission_mut(&mut self) -> &mut TinyLfuAdmissionFilter {
        &mut self.admission
    }

    /// Sync unified [`L2HostSlabPool`] capacity & resident bytes to [`EngineMetrics`].
    pub fn sync_l2_pool_metrics(&self) {
        let (Some(ref pool), Some(ref m)) = (&self.l2_pool, &self.metrics) else {
            return;
        };
        let snap = pool.stats();
        let page_bytes = self.allocator.plan().layout.decoupled_page_bytes.max(1);
        let logical_ps = self.logical_page_size() as u64;
        let cap_tokens = (snap.budget_limit_bytes / page_bytes).saturating_mul(logical_ps);
        let resident_slots = (snap.class_a_slots_used + snap.class_c_slots_used) as u64;
        m.set_cpu_kv_capacity(snap.budget_limit_bytes, cap_tokens, resident_slots);
        m.set_cpu_kv_resident_bytes(snap.allocated_pinned_bytes);
    }

    /// Atomically inject externally restored prefix KV blocks (L2 Host, L3 V5 SSD, or PIX L1.5
    /// P2P) into `RadixPrefixCache` and pin them so concurrent eviction cannot reclaim them.
    /// Returns per-block monotonic `page_generation` tokens for PR #54/#57 verification.
    pub fn inject_restored_prefix_blocks(
        &mut self,
        block_hashes: &[BlockHash],
        block_ids: &[i32],
        mark_in_cpu_offload: bool,
        final_checkpoint_slot: Option<i32>,
    ) -> Vec<u64> {
        let page_size = self.logical_page_size() as usize;
        let turn_epoch = self.pool3.current_turn_epoch();
        let gens = self.radix.inject_restored_blocks(
            block_hashes,
            block_ids,
            page_size,
            mark_in_cpu_offload,
            final_checkpoint_slot,
        );
        let count = gens.len();
        for &h in &block_hashes[..count] {
            let _ = self.radix.set_node_turn_epoch(h, turn_epoch);
        }
        self.radix.pin_chain(&block_hashes[..count]);
        gens
    }

    /// Verify every injected `(block_hash, gpu_block_id, page_generation)` tuple is still resident
    /// in GPU L1 with the exact matching monotonic generation.
    pub fn verify_prefix_block_generations(&self, checks: &[(BlockHash, i32, u64)]) -> bool {
        self.radix.verify_block_generations(checks)
    }

    /// Fail-closed cancellation (PR #57): cancel any uncommitted external L2 state/KV reservations
    /// across both `state_tier` and `l2_pool` when an async DMA/restore fails or aborts.
    pub fn cancel_reserved_external_slots(&mut self, block_hashes: &[BlockHash]) -> usize {
        let mut cancelled = 0usize;
        if let Some(ref mut tier) = self.state_tier {
            for &h in block_hashes {
                if tier.cancel_reserved_slot(h) {
                    cancelled += 1;
                }
            }
        }
        cancelled
    }

    /// PR #57 lease-guarded Pool 3 eviction: skips `protected_slots`, `protected_hashes`, and any
    /// hash currently pinned in `state_tier` before demoting & freeing the chosen GPU slot.
    pub fn evict_pool3_slot_guarded(
        &mut self,
        protected_slots: &[i32],
        protected_hashes: &[BlockHash],
    ) -> Option<(BlockHash, i32)> {
        let candidates: Vec<BlockHash> = self
            .pool3
            .gpu_resident_block_hashes_excluding(protected_slots)
            .into_iter()
            .filter(|h| {
                !protected_hashes.contains(h)
                    && !self.state_tier.as_ref().is_some_and(|t| t.is_pinned(*h))
            })
            .collect();
        let periodic_quota = self.pool3.periodic_reserve_quota();
        let soft_min_turn = self.pool3.soft_protect_min_turn_epoch();
        let (victim_hash, ckpt_slot) = self
            .radix
            .select_checkpoint_eviction_victim_with_policy(
                candidates,
                periodic_quota,
                soft_min_turn,
            )?;
        self.detach_and_free_pool3_gpu_slot(victim_hash, ckpt_slot);
        Some((victim_hash, ckpt_slot))
    }

    /// Attach a `PremixStateTierManager` for L1 -> L2 non-cascading demotion, zero-copy
    /// `L1HotMirrored` releases, and lazy-pinned `HostStateSlab` telemetry.
    pub fn attach_state_tier(&mut self, tier: PremixStateTierManager) {
        self.pool3.set_l2_enabled(true);
        self.pool3
            .set_pool3_capacity(self.allocator.plan().pool3_ckpt_slots as usize);
        if let Some(ref m) = self.metrics {
            tier.sync_metrics(m);
        }
        self.state_tier = Some(tier);
    }

    /// Lazily enable Premix L2 state tiering bounded by `safe_ram / 6` (0 B pinned at startup!).
    pub fn enable_premix_l2_tier(
        &mut self,
        runtime: &Arc<CudaRuntime>,
        total_ram_bytes: u64,
        ple_reserve_bytes: u64,
        max_l2_slots: Option<usize>,
    ) -> Result<()> {
        self.enable_premix_l2_tier_for_dp(
            runtime,
            total_ram_bytes,
            ple_reserve_bytes,
            0,
            1,
            max_l2_slots,
        )
    }

    /// Multi-DP variant subtracting total `cpu_kv_offload_bytes` from `safe_ram` before dividing
    /// by `6` and `dp.max(1)`.
    pub fn enable_premix_l2_tier_for_dp(
        &mut self,
        runtime: &Arc<CudaRuntime>,
        total_ram_bytes: u64,
        ple_reserve_bytes: u64,
        cpu_kv_offload_bytes: u64,
        dp: u32,
        max_l2_slots: Option<usize>,
    ) -> Result<()> {
        let layout = &self.allocator.plan().layout;
        let raw_p3 = layout
            .gdn_slot_bytes_per_rank
            .saturating_add(layout.ple_slot_bytes_per_rank);
        let slot_bytes = if raw_p3 > 0 {
            raw_p3
        } else {
            layout.swa_ring_slot_bytes_per_rank
        }
        .max(1) as usize;
        let tier = PremixStateTierManager::from_ram_budget_for_dp(
            runtime,
            slot_bytes,
            total_ram_bytes,
            ple_reserve_bytes,
            cpu_kv_offload_bytes,
            dp,
            max_l2_slots,
        )?;
        self.attach_state_tier(tier);
        Ok(())
    }

    pub fn state_tier(&self) -> Option<&PremixStateTierManager> {
        self.state_tier.as_ref()
    }

    pub fn state_tier_mut(&mut self) -> Option<&mut PremixStateTierManager> {
        self.state_tier.as_mut()
    }

    /// Attach a pre-opened L3 V5 `O_DIRECT` SSD prefix store and its write coordinator.
    pub fn attach_ssd_v5(
        &mut self,
        store: Arc<V5DiskPrefixStore>,
        coord: Arc<V5WriteCoordinator>,
    ) {
        self.ssd_store = Some(store);
        self.ssd_coord = Some(coord);
    }

    /// Open shared L3 V5 SSD store + coordinator when `config.is_enabled()` is true.
    pub fn enable_ssd_v5(
        &mut self,
        config: &SsdPrefixCacheConfig,
        host_limit_bytes: u64,
    ) -> Result<()> {
        let Some(ref dir) = config.ssd_cache_dir else {
            return Ok(());
        };
        if dir.trim().is_empty() {
            return Ok(());
        }
        let store = V5DiskPrefixStore::open_shared(dir.trim(), config)?;
        let coord = Arc::new(V5WriteCoordinator::new(
            Some(Arc::clone(&store)),
            config,
            host_limit_bytes,
        )?);
        self.attach_ssd_v5(store, coord);
        Ok(())
    }

    pub fn ssd_store(&self) -> Option<&Arc<V5DiskPrefixStore>> {
        self.ssd_store.as_ref()
    }

    pub fn ssd_coord(&self) -> Option<&Arc<V5WriteCoordinator>> {
        self.ssd_coord.as_ref()
    }

    pub fn ssd_kv_metrics(&self) -> SsdKvMetricsSnapshot {
        self.ssd_coord
            .as_ref()
            .map(|c| c.metrics_snapshot())
            .unwrap_or_default()
    }

    /// Defer recycling of `block_id` until async compute/DMA passes `retire_epoch`.
    pub fn free_kv_block_deferred(&mut self, block_id: BlockId, retire_epoch: u64) {
        self.allocator.free_kv_block_deferred(block_id, retire_epoch);
    }

    /// Reclaim deferred GPU KV blocks whose `retire_epoch <= completed_epoch`.
    pub fn reclaim_retired_blocks(&mut self, completed_epoch: u64) -> usize {
        self.allocator.reclaim_retired_blocks(completed_epoch)
    }

    pub fn l2_state_metrics(&self) -> L2StateMetrics {
        self.state_tier
            .as_ref()
            .map(PremixStateTierManager::metrics)
            .unwrap_or_default()
    }

    pub fn sync_l2_metrics(&self) {
        if let (Some(ref tier), Some(ref metrics)) = (&self.state_tier, &self.metrics) {
            tier.sync_metrics(metrics);
        }
    }

    /// Drain L1 -> L2 demotion descriptors emitted since the previous drain.
    pub fn drain_pending_l2_demotes(&mut self) -> Vec<StateL2DemoteOp> {
        std::mem::take(&mut self.pending_l2_demotes)
    }

    /// Drain L2 -> L1 promotion descriptors emitted since the previous drain.
    pub fn drain_pending_l2_promotes(&mut self) -> Vec<StateL2PromoteOp> {
        std::mem::take(&mut self.pending_l2_promotes)
    }

    /// Configure `session_soft_protect_turns` (default `1`: keeps latest turn hot in L1 while
    /// gracefully demoting the previous turn to L2 when L2 tiering is enabled).
    pub fn set_session_soft_protect_turns(&mut self, turns: u64) {
        self.pool3.set_session_soft_protect_turns(turns);
    }

    /// Advance the logical turn epoch for `session_soft_protect_turns`.
    pub fn advance_turn_epoch(&mut self) -> u64 {
        self.pool3.advance_turn_epoch()
    }

    /// Mark a checkpointed block as `Periodic` (protected by the 12.5% reserve quota when cap >= 64).
    pub fn mark_checkpoint_periodic(&mut self, block_hash: BlockHash) {
        self.pool3.set_block_role(block_hash, PrefixNodeRole::Periodic);
        let _ = self.radix.mark_node_periodic(block_hash);
    }

    /// Enable external worker-managed GPU <-> pinned-CPU DMA mode (`R2-03`):
    /// reserves pinned host slots and emits `KvBlockTransferOp { data_copied: false }`
    /// into `ExecutionPlan` so only real worker CUDA copies increment byte counters.
    pub fn set_external_gpu_dma(&mut self, enabled: bool) {
        self.external_gpu_dma = enabled;
    }

    pub fn external_gpu_dma(&self) -> bool {
        self.external_gpu_dma
    }

    /// Configure `leaf_idle_seconds` active suffix leaf protection on the shared Radix / Pool3 policy.
    pub fn set_leaf_idle_seconds(&mut self, leaf_idle_seconds: Option<f64>) {
        self.radix.set_leaf_idle_seconds(leaf_idle_seconds);
    }

    /// Physical per-rank KV page size (e.g. `16` tokens/rank-page).
    pub fn physical_page_size(&self) -> u32 {
        self.allocator.physical_page_size()
    }

    /// Logical KV block span in sequence tokens (`page_size * dcp_size.max(1)`):
    /// `16` (DCP=1), `32` (DCP=2), `64` (DCP=4), matching `capacity.rs` and GPU `compute_dcp_slot`.
    pub fn logical_page_size(&self) -> u32 {
        self.allocator.logical_page_size()
    }

    /// Logical KV block size in sequence tokens (returns `logical_page_size()`),
    /// ensuring all logical block/token conversions stay aligned with `page_size * dcp`.
    pub fn page_size(&self) -> u32 {
        self.logical_page_size()
    }

    pub fn capacity_plan(&self) -> &KvCapacityPlan {
        self.allocator.plan()
    }

    pub fn allocator(&self) -> &DecoupledKvAllocator {
        &self.allocator
    }

    pub fn allocator_mut(&mut self) -> &mut DecoupledKvAllocator {
        &mut self.allocator
    }

    pub fn radix(&self) -> &RadixPrefixCache {
        &self.radix
    }

    pub fn radix_mut(&mut self) -> &mut RadixPrefixCache {
        &mut self.radix
    }

    pub fn pool3(&self) -> &Pool3CheckpointStore {
        &self.pool3
    }

    pub fn pool3_mut(&mut self) -> &mut Pool3CheckpointStore {
        &mut self.pool3
    }

    pub fn swa_ckpt_pool(&self) -> &SwaCheckpointPool {
        &self.swa_ckpt_pool
    }

    pub fn swa_ckpt_pool_mut(&mut self) -> &mut SwaCheckpointPool {
        &mut self.swa_ckpt_pool
    }

    pub fn has_swa_checkpoints_enabled(&self) -> bool {
        self.allocator.plan().pool1a_swa_ckpt_slots > 0
    }

    pub fn l1_prefix_hit_tokens(&self) -> u64 {
        self.l1_prefix_hit_tokens
    }

    pub fn l2_prefix_hit_tokens(&self) -> u64 {
        self.l2_prefix_hit_tokens
    }

    pub fn prefix_cache_queries(&self) -> u64 {
        self.prefix_query_tokens
    }

    pub fn offload(&self) -> Option<&CpuKvOffloadStore> {
        self.offload.as_deref()
    }

    pub fn offload_arc(&self) -> Option<Arc<CpuKvOffloadStore>> {
        self.offload.as_ref().map(Arc::clone)
    }

    /// Drain all GPU <-> CPU KV transfer descriptors recorded since the previous drain.
    pub fn drain_pending_kv_transfers(&mut self) -> Vec<KvBlockTransferOp> {
        std::mem::take(&mut self.pending_kv_transfers)
    }

    /// Drain all Pool 3 GDN/PLE checkpoint operations recorded since the previous drain.
    pub fn drain_pending_pool3_ops(&mut self) -> Vec<Pool3CheckpointOp> {
        std::mem::take(&mut self.pending_pool3_ops)
    }

    /// Drain all Muse Pool 1A SWA-2048 checkpoint operations recorded since the previous drain.
    pub fn drain_pending_swa_ops(&mut self) -> Vec<SwaCheckpointOp> {
        std::mem::take(&mut self.pending_swa_ops)
    }

    /// Allocate a fixed FP16 Pool 1A SWA ring slot for an active sequence.
    pub fn alloc_swa_ring_slot(&mut self) -> Result<i32> {
        self.allocator.alloc_swa_ring_slot()
    }

    /// Release a Pool 1A SWA ring slot and reset its write cursor.
    pub fn free_swa_ring_slot(&mut self, slot: i32) {
        self.allocator.free_swa_ring_slot(slot);
    }

    pub fn swa_ring_pos(&self, slot: i32) -> Option<u64> {
        self.allocator.swa_ring_pos(slot)
    }

    pub fn swa_ring_head(&self, slot: i32) -> Option<u32> {
        self.allocator.swa_ring_head(slot)
    }

    pub fn advance_swa_ring_pos(&mut self, slot: i32, num_tokens: u64) -> Result<u64> {
        self.allocator.advance_swa_ring_pos(slot, num_tokens)
    }

    /// Roll back an active sequence's SWA ring write cursor to `target_pos` (e.g. DFlash-2 rejection).
    pub fn rollback_swa_ring_pos(&mut self, slot: i32, target_pos: u64) -> Result<u64> {
        self.allocator.rollback_swa_ring_pos(slot, target_pos)
    }

    pub fn rollback_swa_ring_by(&mut self, slot: i32, rejected_tokens: u64) -> Result<u64> {
        self.allocator.rollback_swa_ring_by(slot, rejected_tokens)
    }

    pub fn record_preemption(&mut self) {
        self.preemptions += 1;
        if let Some(ref m) = self.metrics {
            m.num_preemptions_total.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// Sliding-window DFlash2/DSpark lookup over the trailing `window_blocks` blocks.
    pub fn dflash_window_lookup(
        &self,
        block_hashes: &[BlockHash],
        window_blocks: usize,
    ) -> DFlashWindowMatch {
        self.radix.dflash_window_lookup(block_hashes, window_blocks)
    }

    /// Sliding-window DFlash2/DSpark lookup matching v0.1.8 `_dflash_window_lookup`.
    pub fn dflash_window_lookup_from(
        &self,
        block_hashes: &[BlockHash],
        start_block_idx: usize,
        first_required_block: usize,
    ) -> DFlashWindowMatch {
        self.radix
            .dflash_window_lookup_from(block_hashes, start_block_idx, first_required_block)
    }

    /// Window-indexed Pool 3 GDN/PLE checkpoint lookup supporting `_dflash_window_lookup`.
    pub fn dflash_pool3_window_lookup(
        &self,
        block_hashes: &[BlockHash],
        window_blocks: usize,
    ) -> Pool3WindowMatch {
        self.pool3.dflash_window_lookup(block_hashes, window_blocks)
    }

    /// Evict one unpinned Pool 3 GPU checkpoint slot using the shared GDS / Leaf-Last
    /// (with `leaf_idle_seconds`, `Periodic` 12.5% quota, and `session_soft_protect_turns`) policy,
    /// skipping any slots in `protected_slots`. When L2 tiering is attached, demotes to L2
    /// without cascading into warm GPU KV!
    pub fn evict_one_pool3_checkpoint_excluding(
        &mut self,
        protected_slots: &[i32],
    ) -> Option<(BlockHash, i32)> {
        let candidates = self
            .pool3
            .gpu_resident_block_hashes_excluding(protected_slots);
        let periodic_quota = self.pool3.periodic_reserve_quota();
        let soft_min_turn = self.pool3.soft_protect_min_turn_epoch();
        let (victim_hash, ckpt_slot) = self
            .radix
            .select_checkpoint_eviction_victim_with_policy(
                candidates,
                periodic_quota,
                soft_min_turn,
            )?;
        self.detach_and_free_pool3_gpu_slot(victim_hash, ckpt_slot);
        Some((victim_hash, ckpt_slot))
    }

    /// Evict one unpinned Pool 3 GPU checkpoint slot using the shared GDS / Leaf-Last
    /// (with `leaf_idle_seconds`) policy, freeing the GPU slot cleanly.
    pub fn evict_one_pool3_checkpoint(&mut self) -> Option<(BlockHash, i32)> {
        self.evict_one_pool3_checkpoint_excluding(&[])
    }

    /// Recycle the oldest committed GPU-resident Pool 3 checkpoint slot (even if its Radix block
    /// is currently pinned by an active long prefill sequence!) while skipping `protected_slots`.
    /// Safe because active prefills maintain live recurrent state in `(gdn_state_slot, ple_state_slot)`
    /// and never read back earlier intermediate checkpoints during prefill; when external offload is
    /// active, emits `Pool3CheckpointOp::Evict` so the GPU runner D2H-spills it to Host RAM first.
    fn recycle_oldest_pool3_checkpoint(
        &mut self,
        protected_slots: &[i32],
    ) -> Option<(BlockHash, i32)> {
        let (victim_hash, ckpt_slot) = self
            .pool3
            .oldest_gpu_resident_checkpoint_excluding(protected_slots)?;
        self.detach_and_free_pool3_gpu_slot(victim_hash, ckpt_slot);
        Some((victim_hash, ckpt_slot))
    }

    /// Demote an evicted Pool 3 L1 checkpoint to L2 (when `PremixStateTierManager` is attached)
    /// without cascading into warm GPU KV; otherwise follow the legacy `detach_gpu_slot` path.
    fn demote_pool3_to_l2_or_detach(
        &mut self,
        victim_hash: BlockHash,
        ckpt_slot: i32,
        force_preserve_cpu: bool,
    ) {
        if self.state_tier.is_some() {
            let token_offset = self
                .pool3
                .get_block(victim_hash)
                .map_or(0, |b| b.token_offset);
            let is_periodic = self.pool3.block_role(victim_hash) == PrefixNodeRole::Periodic;
            let turn_epoch = self.pool3.block_turn_epoch(victim_hash);
            let (cost, is_fork) = self
                .radix
                .get(victim_hash)
                .map_or((1.0, false), |n| (n.recompute_cost, n.is_fork));
            let already_mirrored = self
                .state_tier
                .as_ref()
                .and_then(|t| t.get(victim_hash))
                .is_some_and(|e| e.mirrored_in_l1 && (!self.external_gpu_dma || e.l2_data_ready));
            let had_l2_slot = self
                .state_tier
                .as_ref()
                .is_some_and(|t| t.is_in_l2(victim_hash));
            let payload_buf = if !self.external_gpu_dma && !already_mirrored {
                let mut buf = Vec::new();
                if let Some(layers) = self.pool3.restore_block_layers(victim_hash) {
                    for layer in layers {
                        if let Some(ref ssm) = layer.ssm_payload {
                            buf.extend_from_slice(ssm);
                        }
                        if let Some(ref conv) = layer.conv_payload {
                            buf.extend_from_slice(conv);
                        }
                    }
                }
                buf
            } else {
                Vec::new()
            };
            let layout = &self.allocator.plan().layout;
            let default_bytes = layout
                .gdn_slot_bytes_per_rank
                .saturating_add(layout.ple_slot_bytes_per_rank) as usize;
            let payload_len = if payload_buf.is_empty() {
                default_bytes
            } else {
                payload_buf.len()
            };

            let demote_outcome = if let Some(ref mut tier) = self.state_tier {
                match tier.demote_or_spill_l1_checked(
                    victim_hash,
                    ckpt_slot,
                    token_offset,
                    payload_len,
                    cost,
                    turn_epoch,
                    is_periodic,
                    is_fork,
                    self.external_gpu_dma,
                ) {
                    Ok(Some(res)) => {
                        if !res.demote_op.zero_copy && !payload_buf.is_empty() {
                            let max_b = tier.slab().slot_bytes();
                            let write_len = payload_buf.len().min(max_b);
                            let _ = tier.write_l2_payload(victim_hash, &payload_buf[..write_len]);
                        }
                        Some(res)
                    }
                    Ok(None) => None,
                    Err(err) => {
                        tracing::warn!(
                            block_hash = victim_hash,
                            error = %err,
                            "Premix L2 demote failed; falling back to legacy Pool3 detach"
                        );
                        None
                    }
                }
            } else {
                None
            };

            if let Some(res) = demote_outcome {
                self.pending_l2_demotes.push(res.demote_op);
                // Exact state_count conservation (`L1_present + L2_present`):
                // - Adding a brand-new L2 anchor increments `state_count` (`+1`).
                // - Zero-copy demote or reusing an uncommitted L2 slot keeps existing anchor (`+0`).
                if !had_l2_slot && !res.demote_op.zero_copy {
                    let _ = self.radix.increment_state_count(victim_hash);
                }
                if let Some(ev) = res.l2_evicted {
                    // Both mirrored L2 slot reclaim (2 -> 1) and cold L2 eviction (1 -> 0) remove
                    // one L2 anchor; only `triggers_unit_eviction == true` removes the last anchor.
                    let _ = self.radix.decrement_state_count(ev.block_hash);
                    let _ = self.pool3.clear_cpu_offloaded(ev.block_hash);
                    if ev.triggers_unit_eviction {
                        self.radix.prune_if_dead(ev.block_hash);
                    }
                }
                self.pool3.detach_gpu_slot(victim_hash, true);
                self.sync_l2_metrics();
                return;
            }
        }

        let preserve_cpu = force_preserve_cpu
            || (self.external_gpu_dma && self.offload.is_some())
            || (self
                .radix
                .get(victim_hash)
                .is_some_and(|n| n.in_cpu_offload)
                && self.pool3.has_host_payload(victim_hash));
        self.pool3.detach_gpu_slot(victim_hash, preserve_cpu);
    }

    fn detach_and_free_pool3_gpu_slot(&mut self, victim_hash: BlockHash, ckpt_slot: i32) {
        self.radix.clear_checkpoint(victim_hash);
        self.demote_pool3_to_l2_or_detach(victim_hash, ckpt_slot, false);
        self.allocator.free_gdn_ckpt_slot(ckpt_slot);
        self.pending_pool3_ops.push(Pool3CheckpointOp::Evict {
            block_hash: victim_hash,
            ckpt_slot,
        });
    }

    fn alloc_or_evict_pool3_ckpt_slot_excluding(&mut self, protected_slots: &[i32]) -> Option<i32> {
        if self.allocator.plan().pool3_ckpt_slots == 0 {
            return None;
        }
        if let Some(slot) = self.allocator.alloc_gdn_ckpt_slot() {
            return Some(slot);
        }
        if self
            .evict_one_pool3_checkpoint_excluding(protected_slots)
            .is_some()
        {
            return self.allocator.alloc_gdn_ckpt_slot();
        }
        if self
            .recycle_oldest_pool3_checkpoint(protected_slots)
            .is_some()
        {
            return self.allocator.alloc_gdn_ckpt_slot();
        }
        None
    }

    fn alloc_or_evict_pool3_ckpt_slot(&mut self) -> Option<i32> {
        self.alloc_or_evict_pool3_ckpt_slot_excluding(&[])
    }

    /// Reserve a GPU Pool 3 checkpoint slot BEFORE prefill forward while protecting
    /// `protected_slots` (slots scheduled for Restore or already reserved in the same batch).
    pub fn reserve_pool3_ckpt_slot_excluding(&mut self, protected_slots: &[i32]) -> Option<i32> {
        self.alloc_or_evict_pool3_ckpt_slot_excluding(protected_slots)
    }

    /// Reserve a GPU Pool 3 checkpoint slot BEFORE prefill forward so `SequenceStep.{ckpt_slot, ckpt_offset}`
    /// and `Pool3CheckpointOp::Save` are aligned with the chunk's exact capture boundary.
    pub fn reserve_pool3_ckpt_slot(&mut self) -> Option<i32> {
        self.alloc_or_evict_pool3_ckpt_slot_excluding(&[])
    }

    /// Confirm that an external GPU worker (`R2-03` `Pool3GpuCheckpointBank`) completed a real
    /// GPU -> Host-RAM D2H spill of `block_hash`'s Pool 3 GDN/PLE checkpoint during `Evict`.
    /// Only after this commit does `pool3().is_restorable_from_cpu(block_hash)` return `true`!
    pub fn commit_external_pool3_host_spill(&mut self, block_hash: BlockHash) -> bool {
        if block_hash == 0 {
            return false;
        }
        self.pool3.mark_external_host_payload(block_hash, true)
    }

    /// Commit a pre-forward planned Pool 3 checkpoint AFTER forward succeeds, binding
    /// `ckpt_slot` in both `Pool3CheckpointStore` and `RadixPrefixCache` without emitting a
    /// duplicate post-forward `Pool3CheckpointOp::Save`.
    pub fn commit_planned_pool3_checkpoint(
        &mut self,
        block_hash: BlockHash,
        ckpt_slot: i32,
        token_offset: u32,
        block_index: usize,
    ) -> Pool3BlockCheckpoint {
        if let Some(existing) = self.pool3.get_block(block_hash) {
            if existing.gpu_resident && existing.ckpt_slot >= 0 && existing.ckpt_slot != ckpt_slot {
                let prev_slot = existing.ckpt_slot;
                self.allocator.free_gdn_ckpt_slot(prev_slot);
                self.pending_pool3_ops.push(Pool3CheckpointOp::Evict {
                    block_hash,
                    ckpt_slot: prev_slot,
                });
            }
        }
        let (gdn_ssm_b, gdn_conv_b, ple_conv_b) = {
            let layout = &self.allocator.plan().layout;
            (
                layout.gdn_ssm_layer_bytes_per_rank as usize,
                layout.gdn_conv_layer_bytes_per_rank as usize,
                layout.ple_conv_layer_bytes_per_rank as usize,
            )
        };
        let manifest = self.pool3.save_metadata_checkpoint(
            block_hash,
            ckpt_slot,
            token_offset,
            block_index,
            gdn_ssm_b,
            gdn_conv_b,
            ple_conv_b,
        );
        if ckpt_slot >= 0 {
            self.radix.bind_checkpoint(block_hash, ckpt_slot);
            self.register_l1_state_tier_entry(block_hash, ckpt_slot, token_offset, 0);
        }
        manifest
    }

    fn register_l1_state_tier_entry(
        &mut self,
        block_hash: BlockHash,
        ckpt_slot: i32,
        token_offset: u32,
        explicit_payload_bytes: usize,
    ) {
        if self.state_tier.is_none() || ckpt_slot < 0 {
            return;
        }
        let layout = &self.allocator.plan().layout;
        let raw_p3 = layout
            .gdn_slot_bytes_per_rank
            .saturating_add(layout.ple_slot_bytes_per_rank);
        let default_bytes = if raw_p3 > 0 {
            raw_p3
        } else {
            layout.swa_ring_slot_bytes_per_rank
        } as usize;
        let payload_bytes = if explicit_payload_bytes > 0 {
            explicit_payload_bytes
        } else {
            default_bytes
        };
        let (cost, is_fork) = self
            .radix
            .get(block_hash)
            .map_or((1.0, false), |n| (n.recompute_cost, n.is_fork));
        let is_periodic = self.pool3.block_role(block_hash) == PrefixNodeRole::Periodic;
        let turn_epoch = self.pool3.block_turn_epoch(block_hash);
        if let Some(ref mut tier) = self.state_tier {
            tier.register_l1_resident(
                block_hash,
                ckpt_slot,
                token_offset,
                payload_bytes,
                cost,
                turn_epoch,
                is_periodic,
                is_fork,
            );
        }
        self.sync_l2_metrics();
    }

    /// Cancel an uncommitted pre-forward reserved Pool 3 checkpoint slot (e.g. on abort,
    /// preemption, or incomplete chunk), returning the slot cleanly with zero leak.
    pub fn cancel_planned_pool3_checkpoint(&mut self, ckpt_slot: i32) {
        if ckpt_slot >= 0 {
            self.allocator.free_gdn_ckpt_slot(ckpt_slot);
            self.pending_pool3_ops.push(Pool3CheckpointOp::Evict {
                block_hash: 0,
                ckpt_slot,
            });
        }
    }

    fn restore_pool3_host_payload_to_gpu(
        &mut self,
        block_hash: BlockHash,
        ckpt_slot: i32,
    ) -> Result<()> {
        if !self.allocator.has_gpu_backing() {
            return Ok(());
        }
        let mut gdn_buf = Vec::new();
        let mut ple_buf = Vec::new();
        if let Some(layers) = self.pool3.restore_block_layers(block_hash) {
            for layer in layers {
                match layer.kind {
                    crate::pools::Pool3StateKind::GdnSsmAndConv => {
                        if let Some(ref ssm) = layer.ssm_payload {
                            gdn_buf.extend_from_slice(ssm);
                        }
                        if let Some(ref conv) = layer.conv_payload {
                            gdn_buf.extend_from_slice(conv);
                        }
                    }
                    crate::pools::Pool3StateKind::PleConv => {
                        if let Some(ref conv) = layer.conv_payload {
                            ple_buf.extend_from_slice(conv);
                        }
                    }
                }
            }
        }
        if !gdn_buf.is_empty() {
            let _ = self.allocator.write_gdn_ckpt_slot_bytes(ckpt_slot, &gdn_buf)?;
        }
        if !ple_buf.is_empty() {
            let _ = self.allocator.write_ple_ckpt_slot_bytes(ckpt_slot, &ple_buf)?;
        }
        if gdn_buf.is_empty() && ple_buf.is_empty() {
            let l2_buf = if let Some(ref tier) = self.state_tier {
                if let Some(entry) = tier.get(block_hash) {
                    if entry.l2_data_ready && entry.payload_bytes > 0 {
                        let mut tmp = vec![0u8; entry.payload_bytes];
                        if tier.read_l2_payload(block_hash, &mut tmp)?.is_some() {
                            Some(tmp)
                        } else {
                            None
                        }
                    } else {
                        None
                    }
                } else {
                    None
                }
            } else {
                None
            };
            if let Some(tmp) = l2_buf {
                let gdn_cap = self.allocator.plan().layout.gdn_slot_bytes_per_rank as usize;
                let gdn_end = gdn_cap.min(tmp.len());
                if gdn_end > 0 {
                    let _ = self
                        .allocator
                        .write_gdn_ckpt_slot_bytes(ckpt_slot, &tmp[..gdn_end])?;
                }
                if gdn_end < tmp.len() {
                    let _ = self
                        .allocator
                        .write_ple_ckpt_slot_bytes(ckpt_slot, &tmp[gdn_end..])?;
                }
            }
        }
        Ok(())
    }

    fn remove_state_tier_entry_and_sync(&mut self, hash: BlockHash) {
        let removed_l2 = self
            .state_tier
            .as_mut()
            .and_then(|tier| tier.remove_entry(hash))
            .is_some_and(|removed| removed.l2_slot.is_some());
        if removed_l2 {
            let _ = self.radix.decrement_state_count(hash);
        }
        if self.state_tier.is_some() {
            self.sync_l2_metrics();
        }
    }

    fn handle_cpu_lru_evicted(&mut self, old_cpu_hash: BlockHash) {
        self.radix.mark_cpu_offloaded(old_cpu_hash, false);
        let _ = self.radix.set_swa_l2_host_slot(old_cpu_hash, None);
        // Always release any L2 slab slot bound to `old_cpu_hash` and keep `state_count == L1 + L2`.
        self.remove_state_tier_entry_and_sync(old_cpu_hash);
        // Only remove Pool 3 / Pool 1A SWA metadata when `old_cpu_hash` is NO LONGER GPU-resident;
        // if it was previously restored back to GPU, preserve its GPU `ckpt_slot` and only
        // clear `cpu_offloaded = false` so GPU checkpoint slots can NEVER leak!
        if self
            .radix
            .get(old_cpu_hash)
            .is_none_or(|n| n.block_id.is_none())
        {
            self.pool3.remove_block(old_cpu_hash);
            self.swa_ckpt_pool.remove_block(old_cpu_hash);
            self.radix.prune_if_dead(old_cpu_hash);
        } else {
            self.pool3.clear_cpu_offloaded(old_cpu_hash);
            self.swa_ckpt_pool.clear_cpu_offloaded(old_cpu_hash);
        }
    }

    /// Confirm that an external GPU worker (`MuseSwaCheckpointBank`) completed a real
    /// GPU -> Host-RAM D2H spill of `block_hash`'s Pool 1A SWA-2048 checkpoint during `Evict`.
    /// Only after this commit is the SWA checkpoint restorable from L2 Host RAM!
    pub fn commit_external_swa_host_spill(&mut self, block_hash: BlockHash) -> bool {
        if block_hash == 0 {
            return false;
        }
        let ok = self.swa_ckpt_pool.mark_external_host_payload(block_hash, true);
        if ok {
            if let Some(ref mut tier) = self.state_tier {
                let slot_bytes = tier.slab().slot_bytes();
                let _ = tier.commit_l2_write(block_hash, slot_bytes);
                let l2_slot = tier.get(block_hash).and_then(|e| e.l2_slot);
                self.swa_ckpt_pool.set_l2_host_slot(block_hash, l2_slot);
                let _ = self.radix.set_swa_l2_host_slot(block_hash, l2_slot);
            }
            self.sync_l2_metrics();
        }
        ok
    }

    /// Roll back a Pool 1A SWA checkpoint whose external GPU `Save` failed (e.g. VRAM OOM on
    /// lazy slot allocation), clearing Radix/pool metadata and returning `swa_ckpt_slot` cleanly.
    pub fn rollback_uncommitted_swa_checkpoint(
        &mut self,
        block_hash: BlockHash,
        swa_ckpt_slot: u32,
    ) {
        let matches_radix = self
            .radix
            .get(block_hash)
            .and_then(|n| n.swa_ckpt_slot)
            == Some(swa_ckpt_slot);
        if matches_radix {
            let _ = self.radix.clear_swa_checkpoint(block_hash);
        }
        let matches_pool = self
            .swa_ckpt_pool
            .get(block_hash)
            .is_some_and(|r| r.gpu_resident && r.swa_ckpt_slot == Some(swa_ckpt_slot));
        if matches_pool {
            let keep_cpu = self.swa_ckpt_pool.has_host_payload(block_hash);
            let _ = self.swa_ckpt_pool.detach_gpu_slot(block_hash, keep_cpu);
            if !keep_cpu {
                self.remove_state_tier_entry_and_sync(block_hash);
            }
        }
        self.allocator.free_swa_ckpt_slot(swa_ckpt_slot);
    }

    fn demote_swa_to_l2_or_detach(
        &mut self,
        victim_hash: BlockHash,
        swa_slot: u32,
        force_preserve_cpu: bool,
    ) {
        if self.state_tier.is_some() {
            let token_offset = self
                .swa_ckpt_pool
                .get(victim_hash)
                .map_or(0, |r| r.token_offset);
            let turn_epoch = self.pool3.current_turn_epoch();
            let (cost, is_fork) = self
                .radix
                .get(victim_hash)
                .map_or((1.0, false), |n| (n.recompute_cost, n.is_fork));
            let already_mirrored = self
                .state_tier
                .as_ref()
                .and_then(|t| t.get(victim_hash))
                .is_some_and(|e| e.mirrored_in_l1 && (!self.external_gpu_dma || e.l2_data_ready));
            let had_l2_slot = self
                .state_tier
                .as_ref()
                .is_some_and(|t| t.is_in_l2(victim_hash));
            let payload_buf = if !self.external_gpu_dma && !already_mirrored {
                if let Some(p) = self
                    .swa_ckpt_pool
                    .get(victim_hash)
                    .and_then(|r| r.host_payload.clone())
                    .filter(|v| !v.is_empty())
                {
                    p
                } else if self.allocator.has_gpu_backing() {
                    let slot_bytes = self.allocator.plan().layout.swa_ring_slot_bytes_per_rank
                        as usize;
                    let max_b = self
                        .state_tier
                        .as_ref()
                        .map_or(slot_bytes, |t| t.slab().slot_bytes())
                        .min(slot_bytes);
                    let mut tmp = vec![0u8; max_b];
                    if max_b > 0
                        && self
                            .allocator
                            .read_swa_ckpt_slot_payload(swa_slot, &mut tmp)
                            .is_ok()
                    {
                        tmp
                    } else {
                        Vec::new()
                    }
                } else {
                    Vec::new()
                }
            } else {
                Vec::new()
            };
            let default_bytes =
                self.allocator.plan().layout.swa_ring_slot_bytes_per_rank as usize;
            let payload_len = if payload_buf.is_empty() {
                default_bytes
            } else {
                payload_buf.len()
            };

            let demote_outcome = if let Some(ref mut tier) = self.state_tier {
                match tier.demote_or_spill_l1_checked(
                    victim_hash,
                    swa_slot as i32,
                    token_offset,
                    payload_len,
                    cost,
                    turn_epoch,
                    false,
                    is_fork,
                    self.external_gpu_dma,
                ) {
                    Ok(Some(res)) => {
                        if !res.demote_op.zero_copy && !payload_buf.is_empty() {
                            let max_b = tier.slab().slot_bytes();
                            let write_len = payload_buf.len().min(max_b);
                            let _ = tier.write_l2_payload(victim_hash, &payload_buf[..write_len]);
                        }
                        Some(res)
                    }
                    Ok(None) => None,
                    Err(err) => {
                        tracing::warn!(
                            block_hash = victim_hash,
                            error = %err,
                            "Muse SWA L2 demote failed; falling back to legacy SWA detach"
                        );
                        None
                    }
                }
            } else {
                None
            };

            if let Some(res) = demote_outcome {
                let l2_slot = res.demote_op.l2_slot;
                self.pending_l2_demotes.push(res.demote_op);
                self.swa_ckpt_pool
                    .set_l2_host_slot(victim_hash, Some(l2_slot));
                let _ = self.radix.set_swa_l2_host_slot(victim_hash, Some(l2_slot));
                if !had_l2_slot && !res.demote_op.zero_copy {
                    let _ = self.radix.increment_state_count(victim_hash);
                }
                if let Some(ev) = res.l2_evicted {
                    let _ = self.radix.decrement_state_count(ev.block_hash);
                    let _ = self.swa_ckpt_pool.clear_cpu_offloaded(ev.block_hash);
                    let _ = self.radix.set_swa_l2_host_slot(ev.block_hash, None);
                    if ev.triggers_unit_eviction {
                        self.radix.prune_if_dead(ev.block_hash);
                    }
                }
                self.swa_ckpt_pool.detach_gpu_slot(victim_hash, true);
                self.sync_l2_metrics();
                return;
            }
        }

        let preserve_cpu = force_preserve_cpu
            || (self.external_gpu_dma && self.offload.is_some())
            || (self
                .radix
                .get(victim_hash)
                .is_some_and(|n| n.in_cpu_offload)
                && self.swa_ckpt_pool.has_host_payload(victim_hash));
        self.swa_ckpt_pool.detach_gpu_slot(victim_hash, preserve_cpu);
    }

    fn detach_and_free_swa_gpu_slot(&mut self, victim_hash: BlockHash, swa_slot: u32) {
        self.radix.clear_swa_checkpoint(victim_hash);
        self.demote_swa_to_l2_or_detach(victim_hash, swa_slot, false);
        self.allocator.free_swa_ckpt_slot(swa_slot);
        self.pending_swa_ops.push(SwaCheckpointOp::Evict {
            block_hash: victim_hash,
            swa_ckpt_slot: swa_slot,
        });
    }

    /// Evict one Muse Pool 1A SWA GPU checkpoint slot using GDS Leaf-Last (falling back to
    /// oldest committed SWA slot if all checkpointed blocks are pinned), skipping `protected_slots`.
    pub fn evict_one_swa_checkpoint_excluding(
        &mut self,
        protected_slots: &[u32],
    ) -> Option<(BlockHash, u32)> {
        let candidates = self
            .swa_ckpt_pool
            .gpu_resident_block_hashes_excluding(protected_slots);
        let (victim_hash, swa_slot) = self
            .radix
            .select_swa_checkpoint_eviction_victim(candidates)
            .or_else(|| {
                self.swa_ckpt_pool
                    .oldest_gpu_resident_checkpoint_excluding(protected_slots)
            })?;
        self.detach_and_free_swa_gpu_slot(victim_hash, swa_slot);
        Some((victim_hash, swa_slot))
    }

    fn alloc_or_evict_swa_ckpt_slot_excluding(&mut self, protected_slots: &[u32]) -> Option<u32> {
        if self.allocator.plan().pool1a_swa_ckpt_slots == 0 {
            return None;
        }
        if let Some(slot) = self.allocator.alloc_swa_ckpt_slot() {
            return Some(slot);
        }
        if self
            .evict_one_swa_checkpoint_excluding(protected_slots)
            .is_some()
        {
            return self.allocator.alloc_swa_ckpt_slot();
        }
        None
    }

    /// Allocate/bind a Pool 1A SWA-2048 GPU checkpoint slot for `block_hash` at exact logical
    /// boundary `token_offset = (block_index + 1) * logical_page_size` and queue a
    /// `SwaCheckpointOp::Save` for the Muse GPU runner (or copy in-process when GPU-backed).
    pub fn save_swa_checkpoint_for_block(
        &mut self,
        seq_id: u64,
        block_hash: BlockHash,
        block_index: usize,
        swa_ring_slot: i32,
        swa_ring_pos: u64,
    ) -> Option<u32> {
        self.save_swa_checkpoint_for_block_excluding(
            seq_id,
            block_hash,
            block_index,
            swa_ring_slot,
            swa_ring_pos,
            &[],
        )
    }

    /// Variant of `save_swa_checkpoint_for_block` protecting `protected_slots` from eviction.
    pub fn save_swa_checkpoint_for_block_excluding(
        &mut self,
        seq_id: u64,
        block_hash: BlockHash,
        block_index: usize,
        swa_ring_slot: i32,
        swa_ring_pos: u64,
        protected_slots: &[u32],
    ) -> Option<u32> {
        if self.allocator.plan().pool1a_swa_ckpt_slots == 0 {
            return None;
        }
        let token_offset = ((block_index + 1) * (self.logical_page_size() as usize)) as u32;
        if let Some(existing) = self.swa_ckpt_pool.get(block_hash) {
            if existing.gpu_resident && existing.token_offset == token_offset {
                if let Some(slot) = existing.swa_ckpt_slot {
                    self.swa_ckpt_pool.touch(block_hash);
                    self.radix.bind_swa_checkpoint(block_hash, slot);
                    return Some(slot);
                }
            }
        }
        let swa_ckpt_slot = self.alloc_or_evict_swa_ckpt_slot_excluding(protected_slots)?;
        if !self.external_gpu_dma && self.allocator.has_gpu_backing() && swa_ring_slot >= 0 {
            let _ = self
                .allocator
                .copy_swa_ring_to_ckpt_slot(swa_ring_slot, swa_ckpt_slot);
        }
        self.swa_ckpt_pool.save_checkpoint(
            block_hash,
            swa_ckpt_slot,
            token_offset,
            block_index,
            swa_ring_pos,
            None,
        );
        self.radix.bind_swa_checkpoint(block_hash, swa_ckpt_slot);
        self.register_l1_state_tier_entry(block_hash, swa_ckpt_slot as i32, token_offset, 0);
        self.pending_swa_ops.push(SwaCheckpointOp::Save {
            seq_id,
            block_hash,
            swa_ring_slot,
            swa_ckpt_slot,
            token_offset,
        });
        Some(swa_ckpt_slot)
    }

    /// Store an explicit in-memory SWA snapshot payload (for GPU-backed / MockCpu tests)
    /// bound to `block_hash` at exact boundary `(block_index + 1) * logical_page_size`.
    pub fn save_swa_checkpoint_with_payload(
        &mut self,
        block_hash: BlockHash,
        block_index: usize,
        swa_ring_pos: u64,
        payload: Vec<u8>,
    ) -> Result<Option<u32>> {
        if self.allocator.plan().pool1a_swa_ckpt_slots == 0 {
            return Ok(None);
        }
        let token_offset = ((block_index + 1) * (self.logical_page_size() as usize)) as u32;
        let existing_slot = self.swa_ckpt_pool.get(block_hash).and_then(|r| {
            (r.gpu_resident && r.token_offset == token_offset)
                .then_some(r.swa_ckpt_slot)
                .flatten()
        });
        let swa_ckpt_slot = match existing_slot {
            Some(slot) => slot,
            None => match self.alloc_or_evict_swa_ckpt_slot_excluding(&[]) {
                Some(slot) => slot,
                None => return Ok(None),
            },
        };
        let payload_len = payload.len();
        if !self.external_gpu_dma && self.allocator.has_gpu_backing() && !payload.is_empty() {
            let _ = self
                .allocator
                .write_swa_ckpt_slot_bytes(swa_ckpt_slot, &payload)?;
        }
        self.swa_ckpt_pool.save_checkpoint(
            block_hash,
            swa_ckpt_slot,
            token_offset,
            block_index,
            swa_ring_pos,
            Some(payload),
        );
        self.radix.bind_swa_checkpoint(block_hash, swa_ckpt_slot);
        self.register_l1_state_tier_entry(
            block_hash,
            swa_ckpt_slot as i32,
            token_offset,
            payload_len,
        );
        Ok(Some(swa_ckpt_slot))
    }

    fn restore_swa_host_payload_to_gpu(
        &mut self,
        block_hash: BlockHash,
        swa_ckpt_slot: u32,
    ) -> Result<()> {
        if !self.allocator.has_gpu_backing() {
            return Ok(());
        }
        if let Some(payload) = self
            .swa_ckpt_pool
            .get(block_hash)
            .and_then(|r| r.host_payload.as_deref())
        {
            if !payload.is_empty() {
                let _ = self
                    .allocator
                    .write_swa_ckpt_slot_bytes(swa_ckpt_slot, payload)?;
                return Ok(());
            }
        }
        let l2_buf = if let Some(ref tier) = self.state_tier {
            if let Some(entry) = tier.get(block_hash) {
                if entry.l2_data_ready && entry.payload_bytes > 0 {
                    let mut tmp = vec![0u8; entry.payload_bytes];
                    if tier.read_l2_payload(block_hash, &mut tmp)?.is_some() {
                        Some(tmp)
                    } else {
                        None
                    }
                } else {
                    None
                }
            } else {
                None
            }
        } else {
            None
        };
        if let Some(tmp) = l2_buf {
            let _ = self
                .allocator
                .write_swa_ckpt_slot_bytes(swa_ckpt_slot, &tmp)?;
        }
        Ok(())
    }

    /// Atomically allocate/bind a Pool 3 checkpoint slot for `block_hash` (indexing all configured
    /// GDN + PLE layers by `(block_hash, layer_idx)` + window index) and record a
    /// `Pool3CheckpointOp::Save` for `R2-03` GPU runners.
    pub fn save_pool3_checkpoint_for_block(
        &mut self,
        seq_id: u64,
        block_hash: BlockHash,
        block_index: usize,
        gdn_state_slot: i32,
        ple_state_slot: i32,
    ) -> Option<i32> {
        if self.allocator.plan().pool3_ckpt_slots == 0 {
            return None;
        }
        if let Some(existing) = self.pool3.get_block(block_hash) {
            if existing.gpu_resident && existing.ckpt_slot >= 0 {
                let slot = existing.ckpt_slot;
                self.radix.bind_checkpoint(block_hash, slot);
                return Some(slot);
            }
        }
        let ckpt_slot = self.alloc_or_evict_pool3_ckpt_slot()?;
        let token_offset = ((block_index + 1) * (self.logical_page_size() as usize)) as u32;
        let (gdn_ssm_b, gdn_conv_b, ple_conv_b) = {
            let layout = &self.allocator.plan().layout;
            (
                layout.gdn_ssm_layer_bytes_per_rank as usize,
                layout.gdn_conv_layer_bytes_per_rank as usize,
                layout.ple_conv_layer_bytes_per_rank as usize,
            )
        };
        let manifest = self.pool3.save_metadata_checkpoint(
            block_hash,
            ckpt_slot,
            token_offset,
            block_index,
            gdn_ssm_b,
            gdn_conv_b,
            ple_conv_b,
        );
        self.radix.bind_checkpoint(block_hash, ckpt_slot);
        self.register_l1_state_tier_entry(block_hash, ckpt_slot, token_offset, 0);
        self.pending_pool3_ops.push(Pool3CheckpointOp::Save {
            seq_id,
            block_hash,
            gdn_state_slot,
            ple_state_slot,
            ckpt_slot,
            token_offset,
            gdn_layer_indices: manifest.gdn_layer_indices,
            ple_layer_indices: manifest.ple_layer_indices,
        });
        Some(ckpt_slot)
    }

    /// Atomically store concrete per-layer `(block_hash, layer_idx)` GDN SSM/Conv + PLE Conv
    /// payloads in `Pool3CheckpointStore` and bind a Pool 3 GPU slot in `RadixPrefixCache`.
    pub fn save_pool3_layer_checkpoints_atomic(
        &mut self,
        block_hash: BlockHash,
        block_index: usize,
        layers: Vec<Pool3LayerCheckpoint>,
    ) -> Result<Option<Pool3BlockCheckpoint>> {
        let existing_info = self
            .pool3
            .get_block(block_hash)
            .map(|b| (b.gpu_resident, b.ckpt_slot));
        let (ckpt_slot, newly_allocated) = match existing_info {
            Some((true, slot)) if slot >= 0 => (slot, false),
            Some(_) => match self.alloc_or_evict_pool3_ckpt_slot() {
                Some(slot) => (slot, true),
                None => (-1, false),
            },
            None if self.allocator.plan().pool3_ckpt_slots > 0 => {
                let Some(slot) = self.alloc_or_evict_pool3_ckpt_slot() else {
                    return Ok(None);
                };
                (slot, true)
            }
            None => (-1, false),
        };
        let token_offset = ((block_index + 1) * (self.logical_page_size() as usize)) as u32;
        let explicit_bytes: usize = layers
            .iter()
            .map(|l| {
                let ssm = l.ssm_payload.as_ref().map_or(l.ssm_bytes, Vec::len);
                let conv = l.conv_payload.as_ref().map_or(l.conv_bytes, Vec::len);
                ssm.saturating_add(conv)
            })
            .sum();
        let manifest = match self.pool3.save_checkpoint_atomic(
            block_hash,
            ckpt_slot,
            token_offset,
            block_index,
            layers,
        ) {
            Ok(m) => m,
            Err(err) => {
                if newly_allocated && ckpt_slot >= 0 {
                    self.allocator.free_gdn_ckpt_slot(ckpt_slot);
                }
                return Err(err);
            }
        };
        if ckpt_slot >= 0 {
            self.radix.bind_checkpoint(block_hash, ckpt_slot);
            self.register_l1_state_tier_entry(block_hash, ckpt_slot, token_offset, explicit_bytes);
        }
        Ok(Some(manifest))
    }

    /// Lookup a single committed Pool 3 layer checkpoint by `(block_hash, layer_idx)`.
    pub fn restore_pool3_layer_checkpoint(
        &self,
        block_hash: BlockHash,
        layer_idx: u32,
    ) -> Option<&Pool3LayerCheckpoint> {
        self.pool3.get_layer(block_hash, layer_idx)
    }

    fn save_gpu_block_to_offload(
        &mut self,
        hash: BlockHash,
        block_id: i32,
    ) -> Result<Option<BlockHash>> {
        if self.offload.is_none() {
            return Ok(None);
        }
        let page_bytes = self.allocator.decoupled_page_bytes();
        let (slot_ref, evicted_from_cpu, data_copied) = if self.external_gpu_dma {
            let Some(ref offload) = self.offload else {
                return Ok(None);
            };
            let (sref, evicted) = offload.reserve_slot(hash, page_bytes)?;
            (sref, evicted, false)
        } else if let Some(slice) = self.allocator.kv_block_device_ptrs(block_id)? {
            let Some(ref offload) = self.offload else {
                return Ok(None);
            };
            // SAFETY: `slice` pointers and byte lengths are bounds-checked in `kv_block_device_ptrs`.
            let (sref, evicted) = unsafe {
                offload.save_block_from_gpu_segments_async(
                    hash,
                    slice.main_ptr as *const c_void,
                    slice.main_bytes,
                    slice.indexer_ptr.map(|p| p as *const c_void),
                    slice.indexer_bytes,
                )?
            };
            (sref, evicted, true)
        } else {
            if self.evict_staging_buf.len() < page_bytes {
                self.evict_staging_buf.resize(page_bytes, 0);
            }
            self.allocator
                .read_kv_block_payload(block_id, &mut self.evict_staging_buf[..page_bytes])?;
            let Some(ref offload) = self.offload else {
                return Ok(None);
            };
            let (sref, evicted) =
                offload.save_block_bytes_with_ref(hash, &self.evict_staging_buf[..page_bytes])?;
            (sref, evicted, true)
        };

        self.pending_kv_transfers.push(KvBlockTransferOp {
            direction: KvTransferDirection::GpuToCpu,
            block_hash: hash,
            gpu_block_id: block_id,
            cpu_slot_idx: slot_ref.cpu_slot_idx,
            host_ptr_addr: slot_ref.host_ptr_addr,
            byte_len: slot_ref.byte_len,
            stream_idx: slot_ref.stream_idx,
            data_copied,
        });

        if data_copied {
            if let Some(ref m) = self.metrics {
                m.cpu_kv_saved_bytes_total
                    .fetch_add(slot_ref.byte_len as u64, Ordering::Relaxed);
            }
        }
        Ok(evicted_from_cpu)
    }

    /// Evict one unpinned GDS Leaf-Last GPU block and spill it into `CpuKvOffloadStore` if enabled.
    pub fn evict_one_gpu_block_to_cpu(&mut self) -> Result<Option<EvictedBlock>> {
        let Some(evicted) = self.radix.evict_one_gpu_block() else {
            return Ok(None);
        };
        let has_offload = self.offload.is_some();
        if let Some(ckpt) = evicted.checkpoint_slot {
            self.demote_pool3_to_l2_or_detach(evicted.hash, ckpt, has_offload);
            self.allocator.free_gdn_ckpt_slot(ckpt);
            self.pending_pool3_ops.push(Pool3CheckpointOp::Evict {
                block_hash: evicted.hash,
                ckpt_slot: ckpt,
            });
        } else if let Some(swa_slot) = evicted.swa_ckpt_slot {
            self.demote_swa_to_l2_or_detach(evicted.hash, swa_slot, has_offload);
            self.allocator.free_swa_ckpt_slot(swa_slot);
            self.pending_swa_ops.push(SwaCheckpointOp::Evict {
                block_hash: evicted.hash,
                swa_ckpt_slot: swa_slot,
            });
        } else if !has_offload {
            self.remove_state_tier_entry_and_sync(evicted.hash);
            self.pool3.remove_block(evicted.hash);
            self.swa_ckpt_pool.remove_block(evicted.hash);
        }

        if has_offload {
            let evicted_from_cpu = self.save_gpu_block_to_offload(evicted.hash, evicted.block_id)?;
            self.radix.mark_cpu_offloaded(evicted.hash, true);
            if let Some(old_cpu_hash) = evicted_from_cpu {
                self.handle_cpu_lru_evicted(old_cpu_hash);
            }
        } else {
            self.radix.prune_if_dead(evicted.hash);
        }
        self.allocator.free_kv_block(evicted.block_id);
        Ok(Some(evicted))
    }

    /// Bulk-evict all currently unpinned GPU-resident Radix blocks (spilling to `CpuKvOffloadStore`
    /// when configured) in exact Orphan-First GDS Leaf-Last order.
    ///
    /// When GPU backing and `CpuKvOffloadStore` are active (internal DMA mode), uses Event-gated
    /// `offload_blocks_batch` (1 CUDA Event sync per chunk instead of per-block sync storms!).
    pub fn evict_all_unpinned_gpu_blocks_to_cpu(&mut self) -> Result<usize> {
        if self.offload.is_none() {
            let mut count = 0usize;
            while let Some(item) = self.radix.evict_one_gpu_block() {
                if let Some(ckpt) = item.checkpoint_slot {
                    // Demote L1 -> L2 BEFORE `prune_if_dead` so `state_count == L1 + L2` keeps
                    // L2-anchored Radix nodes alive with zero orphan L2 slot!
                    self.demote_pool3_to_l2_or_detach(item.hash, ckpt, false);
                    self.allocator.free_gdn_ckpt_slot(ckpt);
                    self.pending_pool3_ops.push(Pool3CheckpointOp::Evict {
                        block_hash: item.hash,
                        ckpt_slot: ckpt,
                    });
                } else if let Some(swa_slot) = item.swa_ckpt_slot {
                    self.demote_swa_to_l2_or_detach(item.hash, swa_slot, false);
                    self.allocator.free_swa_ckpt_slot(swa_slot);
                    self.pending_swa_ops.push(SwaCheckpointOp::Evict {
                        block_hash: item.hash,
                        swa_ckpt_slot: swa_slot,
                    });
                } else {
                    self.remove_state_tier_entry_and_sync(item.hash);
                    self.pool3.remove_block(item.hash);
                    self.swa_ckpt_pool.remove_block(item.hash);
                }
                self.radix.prune_if_dead(item.hash);
                self.allocator.free_kv_block(item.block_id);
                count += 1;
            }
            return Ok(count);
        }
        if !self.external_gpu_dma && self.allocator.has_gpu_backing() {
            let mut evicted_list = Vec::new();
            while let Some(ev) = self.radix.evict_one_gpu_block() {
                if let Some(ckpt) = ev.checkpoint_slot {
                    self.demote_pool3_to_l2_or_detach(ev.hash, ckpt, true);
                    self.allocator.free_gdn_ckpt_slot(ckpt);
                    self.pending_pool3_ops.push(Pool3CheckpointOp::Evict {
                        block_hash: ev.hash,
                        ckpt_slot: ckpt,
                    });
                } else if let Some(swa_slot) = ev.swa_ckpt_slot {
                    self.demote_swa_to_l2_or_detach(ev.hash, swa_slot, true);
                    self.allocator.free_swa_ckpt_slot(swa_slot);
                    self.pending_swa_ops.push(SwaCheckpointOp::Evict {
                        block_hash: ev.hash,
                        swa_ckpt_slot: swa_slot,
                    });
                }
                evicted_list.push(ev);
            }
            let total = evicted_list.len();
            if total == 0 {
                return Ok(0);
            }
            let chunk_cap = self
                .offload
                .as_deref()
                .map_or(1, CpuKvOffloadStore::max_slots)
                .max(1);
            for chunk in evicted_list.chunks(chunk_cap) {
                let mut batch_items = Vec::with_capacity(chunk.len());
                for ev in chunk {
                    let Some(slice) = self.allocator.kv_block_device_ptrs(ev.block_id)? else {
                        continue;
                    };
                    batch_items.push(KvOffloadBatchItem {
                        hash: ev.hash,
                        main_gpu_ptr: slice.main_ptr as *const c_void,
                        main_bytes: slice.main_bytes,
                        indexer_gpu_ptr: slice.indexer_ptr.map(|p| p as *const c_void),
                        indexer_bytes: slice.indexer_bytes,
                    });
                }
                let batch_res = {
                    let Some(ref offload) = self.offload else {
                        break;
                    };
                    // SAFETY: All `slice` pointers are bounds-checked in `kv_block_device_ptrs`
                    // and GPU blocks are NOT freed until after `offload_blocks_batch` returns.
                    unsafe { offload.offload_blocks_batch(&batch_items)? }
                };
                for (ev, entry) in chunk.iter().zip(batch_res.offloaded.iter()) {
                    self.pending_kv_transfers.push(KvBlockTransferOp {
                        direction: KvTransferDirection::GpuToCpu,
                        block_hash: ev.hash,
                        gpu_block_id: ev.block_id,
                        cpu_slot_idx: entry.slot_ref.cpu_slot_idx,
                        host_ptr_addr: entry.slot_ref.host_ptr_addr,
                        byte_len: entry.slot_ref.byte_len,
                        stream_idx: entry.slot_ref.stream_idx,
                        data_copied: true,
                    });
                    if let Some(ref m) = self.metrics {
                        m.cpu_kv_saved_bytes_total
                            .fetch_add(entry.slot_ref.byte_len as u64, Ordering::Relaxed);
                    }
                    self.radix.mark_cpu_offloaded(ev.hash, true);
                    if let Some(old_cpu_hash) = entry.evicted_hash {
                        self.handle_cpu_lru_evicted(old_cpu_hash);
                    }
                    self.allocator.free_kv_block(ev.block_id);
                }
            }
            return Ok(total);
        }
        let mut count = 0usize;
        while self.evict_one_gpu_block_to_cpu()?.is_some() {
            count += 1;
        }
        Ok(count)
    }

    /// Allocate one GPU KV block, automatically evicting an unpinned Radix leaf (spilling to CPU
    /// KV offload when configured) if the GPU free list is empty.
    pub fn allocate_block_with_eviction(&mut self) -> Result<i32> {
        if let Ok(bid) = self.allocator.alloc_kv_block() {
            return Ok(bid);
        }
        if self.evict_one_gpu_block_to_cpu()?.is_some() {
            return self.allocator.alloc_kv_block();
        }
        Err(Sm75Error::OutOfKvBlocks(format!(
            "all {} GPU KV blocks are pinned by active sequences",
            self.allocator.total_kv_blocks()
        )))
    }

    /// Query `RadixPrefixCache` for `block_hashes`, pin GPU hits, and automatically restore
    /// any contiguous CPU-offloaded suffix from `CpuKvOffloadStore` back into GPU blocks!
    pub fn match_and_restore_prefix(
        &mut self,
        block_hashes: &[BlockHash],
    ) -> Result<PrefixRestoreResult> {
        self.match_and_restore_prefix_aligned(block_hashes, false)
    }

    /// Query `RadixPrefixCache` for `block_hashes` with optional Pool 3 checkpoint alignment:
    /// when `require_checkpoint` is `true` and `pool3_ckpt_slots > 0`, restricts prefix reuse
    /// (and CPU -> GPU restores) strictly up to the deepest committed GDN/PLE checkpoint so
    /// hybrid recurrent models never skip prefill tokens with zeroed GDN/PLE state.
    pub fn match_and_restore_prefix_aligned(
        &mut self,
        block_hashes: &[BlockHash],
        require_checkpoint: bool,
    ) -> Result<PrefixRestoreResult> {
        self.match_and_restore_prefix_aligned_with_protected(block_hashes, require_checkpoint, &[])
    }

    /// Same as `match_and_restore_prefix_aligned`, while protecting `protected_ckpt_slots`
    /// (e.g. GPU Pool 3 slots already scheduled for Restore by earlier sequences in the same
    /// batch) from being evicted/recycled during host-backed Pool 3 checkpoint restoration.
    pub fn match_and_restore_prefix_aligned_with_protected(
        &mut self,
        block_hashes: &[BlockHash],
        require_checkpoint: bool,
        protected_ckpt_slots: &[i32],
    ) -> Result<PrefixRestoreResult> {
        self.match_and_restore_prefix_aligned_with_protected_slots(
            block_hashes,
            require_checkpoint,
            protected_ckpt_slots,
            &[],
        )
    }

    /// Full checkpoint-aligned prefix lookup & L1/L2 restore supporting BOTH Qwen Pool 3
    /// GDN/PLE checkpoints (`protected_ckpt_slots`) and Muse Pool 1A SWA-2048 checkpoints
    /// (`protected_swa_slots`), enforcing exact `token_offset == hit_len` lossless matching.
    pub fn match_and_restore_prefix_aligned_with_protected_slots(
        &mut self,
        block_hashes: &[BlockHash],
        require_checkpoint: bool,
        protected_ckpt_slots: &[i32],
        protected_swa_slots: &[u32],
    ) -> Result<PrefixRestoreResult> {
        self.record_prefix_queries(block_hashes.len());
        let logical_ps = self.logical_page_size() as usize;

        let m = self.radix.match_prefix(block_hashes);
        let enforce_pool3 = require_checkpoint && self.allocator.plan().pool3_ckpt_slots > 0;
        let enforce_swa = require_checkpoint && self.allocator.plan().pool1a_swa_ckpt_slots > 0;

        let keep_limit = if enforce_pool3 {
            let mut deepest_ckpt: Option<usize> = m.best_checkpoint.map(|(i, _)| i);
            for (idx, &h) in m.gpu_hashes.iter().enumerate() {
                let l2_ready = self
                    .state_tier
                    .as_ref()
                    .is_some_and(|t| t.is_l2_ready(h));
                if self.pool3.is_restorable_from_cpu(h) || l2_ready {
                    deepest_ckpt = Some(deepest_ckpt.map_or(idx, |prev| prev.max(idx)));
                }
            }
            for (offset, &h) in m.cpu_offload_hashes.iter().enumerate() {
                let l2_ready = self
                    .state_tier
                    .as_ref()
                    .is_some_and(|t| t.is_l2_ready(h));
                if self.pool3.is_restorable_from_cpu(h) || l2_ready {
                    deepest_ckpt = Some(m.matched_gpu_blocks + offset);
                }
            }
            let Some(ckpt_idx) = deepest_ckpt else {
                return Ok(PrefixRestoreResult::default());
            };
            ckpt_idx + 1
        } else if enforce_swa {
            let mut deepest_swa: Option<usize> = None;
            for (idx, &h) in m.gpu_hashes.iter().enumerate() {
                let expected_off = ((idx + 1) * logical_ps) as u32;
                let exact_rec = self
                    .swa_ckpt_pool
                    .get(h)
                    .is_some_and(|r| r.token_offset == expected_off);
                let l2_ready = exact_rec
                    && self
                        .state_tier
                        .as_ref()
                        .is_some_and(|t| t.is_l2_ready(h));
                if self.swa_ckpt_pool.is_restorable_at_offset(h, expected_off) || l2_ready {
                    deepest_swa = Some(idx);
                }
            }
            for (offset, &h) in m.cpu_offload_hashes.iter().enumerate() {
                let idx = m.matched_gpu_blocks + offset;
                let expected_off = ((idx + 1) * logical_ps) as u32;
                let exact_rec = self
                    .swa_ckpt_pool
                    .get(h)
                    .is_some_and(|r| r.token_offset == expected_off);
                let l2_ready = exact_rec
                    && self
                        .state_tier
                        .as_ref()
                        .is_some_and(|t| t.is_l2_ready(h));
                if self.swa_ckpt_pool.is_restorable_at_offset(h, expected_off) || l2_ready {
                    deepest_swa = Some(idx);
                }
            }
            let Some(swa_idx) = deepest_swa else {
                return Ok(PrefixRestoreResult::default());
            };
            swa_idx + 1
        } else {
            m.matched_gpu_blocks + m.matched_cpu_blocks
        };

        let gpu_keep = m.matched_gpu_blocks.min(keep_limit);
        let mut block_ids = m.gpu_block_ids[..gpu_keep].to_vec();
        let mut matched_hashes = m.gpu_hashes[..gpu_keep].to_vec();
        let gpu_hit_blocks = gpu_keep;
        let mut cpu_restored_blocks = 0usize;
        let mut restored_transfers = Vec::new();
        let mut best_checkpoint = m.best_checkpoint.filter(|&(idx, _)| idx < gpu_keep);
        let mut best_checkpoint_hash = best_checkpoint.map(|(idx, _)| matched_hashes[idx]);
        let mut best_swa_checkpoint = m.best_swa_checkpoint.filter(|&(idx, _)| {
            idx < gpu_keep
                && self.swa_ckpt_pool.get(matched_hashes[idx]).is_some_and(|r| {
                    r.gpu_resident && r.token_offset == ((idx + 1) * logical_ps) as u32
                })
        });
        if best_swa_checkpoint.is_none() && self.allocator.plan().pool1a_swa_ckpt_slots > 0 {
            for idx in (0..gpu_keep).rev() {
                let h = matched_hashes[idx];
                let expected_off = ((idx + 1) * logical_ps) as u32;
                if let Some(rec) = self.swa_ckpt_pool.get(h) {
                    if rec.gpu_resident && rec.token_offset == expected_off {
                        if let Some(slot) = rec.swa_ckpt_slot {
                            best_swa_checkpoint = Some((idx, slot));
                            break;
                        }
                    }
                }
            }
        }
        let mut best_swa_checkpoint_hash = best_swa_checkpoint.map(|(idx, _)| matched_hashes[idx]);
        let mut swa_restored_from_l2 = false;

        // Pin GPU-resident hits immediately so restoring CPU suffix cannot evict our own prefix!
        self.radix.pin_chain(&matched_hashes);

        let cpu_keep = keep_limit
            .saturating_sub(gpu_keep)
            .min(m.cpu_offload_hashes.len());
        if cpu_keep > 0 && self.offload.is_some() {
            let page_bytes = self.allocator.decoupled_page_bytes();
            let cpu_candidates = &m.cpu_offload_hashes[..cpu_keep];
            let use_batch_restore = !self.external_gpu_dma
                && self.allocator.has_gpu_backing()
                && cpu_candidates.len() > 1
                && self
                    .offload
                    .as_ref()
                    .is_some_and(|o| o.max_slots() > 1);
            if use_batch_restore {
                let mut staged_targets: Vec<(BlockHash, i32)> =
                    Vec::with_capacity(cpu_candidates.len());
                let mut restore_items: Vec<KvRestoreBatchItem> =
                    Vec::with_capacity(cpu_candidates.len());
                for &cpu_hash in cpu_candidates {
                    if self.allocator.free_kv_blocks() == 0
                        && self.radix.evictable_gpu_block_count() == 0
                    {
                        break;
                    }
                    let present = self
                        .offload
                        .as_ref()
                        .is_some_and(|o| o.is_committed(cpu_hash) && o.touch(cpu_hash));
                    if !present {
                        self.radix.mark_cpu_offloaded(cpu_hash, false);
                        self.pool3.clear_cpu_offloaded(cpu_hash);
                        self.swa_ckpt_pool.clear_cpu_offloaded(cpu_hash);
                        break;
                    }
                    let Ok(bid) = self.allocate_block_with_eviction() else {
                        break;
                    };
                    let still_committed = self
                        .offload
                        .as_ref()
                        .is_some_and(|o| o.is_committed(cpu_hash));
                    if !still_committed {
                        self.allocator.free_kv_block(bid);
                        self.radix.mark_cpu_offloaded(cpu_hash, false);
                        self.pool3.clear_cpu_offloaded(cpu_hash);
                        self.swa_ckpt_pool.clear_cpu_offloaded(cpu_hash);
                        break;
                    }
                    let Some(slice) = self.allocator.kv_block_device_ptrs(bid)? else {
                        self.allocator.free_kv_block(bid);
                        break;
                    };
                    staged_targets.push((cpu_hash, bid));
                    restore_items.push(KvRestoreBatchItem {
                        hash: cpu_hash,
                        main_gpu_ptr: slice.main_ptr,
                        main_bytes: slice.main_bytes,
                        indexer_gpu_ptr: slice.indexer_ptr,
                        indexer_bytes: slice.indexer_bytes,
                    });
                }

                if !restore_items.is_empty() {
                    // Single Event-gated H2D restore on `dma_stream` for the entire batch!
                    let batch_res = {
                        let Some(ref offload) = self.offload else {
                            return Ok(PrefixRestoreResult::default());
                        };
                        // SAFETY: All `slice` pointers are bounds-checked in `kv_block_device_ptrs`
                        // and owned exclusively by `staged_targets`.
                        unsafe { offload.restore_blocks_batch(&restore_items)? }
                    };
                    let mut stopped = false;
                    for ((cpu_hash, new_bid), sref_opt) in
                        staged_targets.into_iter().zip(batch_res.restored.into_iter())
                    {
                        let Some(slot_ref) = sref_opt else {
                            self.allocator.free_kv_block(new_bid);
                            if !stopped {
                                self.radix.mark_cpu_offloaded(cpu_hash, false);
                                self.pool3.clear_cpu_offloaded(cpu_hash);
                                self.swa_ckpt_pool.clear_cpu_offloaded(cpu_hash);
                                stopped = true;
                            }
                            continue;
                        };
                        if stopped {
                            self.allocator.free_kv_block(new_bid);
                            continue;
                        }
                        let existing_gpu_ckpt_slot = self.pool3.get_block(cpu_hash).and_then(|b| {
                            (b.gpu_resident && b.ckpt_slot >= 0).then_some(b.ckpt_slot)
                        });
                        let parent = matched_hashes.last().copied();
                        let blk_idx = matched_hashes.len();
                        let expected_off = ((blk_idx + 1) * logical_ps) as u32;
                        let existing_gpu_swa_slot = self.swa_ckpt_pool.get(cpu_hash).and_then(|r| {
                            (r.gpu_resident && r.token_offset == expected_off)
                                .then_some(r.swa_ckpt_slot)
                                .flatten()
                        });
                        let cost = self
                            .radix
                            .compute_block_recompute_cost(blk_idx, logical_ps);
                        self.radix.insert_or_touch(
                            parent,
                            cpu_hash,
                            new_bid,
                            cost,
                            existing_gpu_ckpt_slot,
                        );
                        if let Some(swa_slot) = existing_gpu_swa_slot {
                            self.radix.bind_swa_checkpoint(cpu_hash, swa_slot);
                            best_swa_checkpoint = Some((blk_idx, swa_slot));
                            best_swa_checkpoint_hash = Some(cpu_hash);
                        }
                        self.radix.pin_chain(&[cpu_hash]);

                        if let Some(ckpt_slot) = existing_gpu_ckpt_slot {
                            best_checkpoint = Some((blk_idx, ckpt_slot));
                            best_checkpoint_hash = Some(cpu_hash);
                        }

                        let op = KvBlockTransferOp {
                            direction: KvTransferDirection::CpuToGpu,
                            block_hash: cpu_hash,
                            gpu_block_id: new_bid,
                            cpu_slot_idx: slot_ref.cpu_slot_idx,
                            host_ptr_addr: slot_ref.host_ptr_addr,
                            byte_len: slot_ref.byte_len,
                            stream_idx: slot_ref.stream_idx,
                            data_copied: true,
                        };
                        restored_transfers.push(op);
                        self.pending_kv_transfers.push(op);
                        block_ids.push(new_bid);
                        matched_hashes.push(cpu_hash);
                        cpu_restored_blocks += 1;
                        if let Some(ref metrics) = self.metrics {
                            metrics
                                .cpu_kv_restored_bytes_total
                                .fetch_add(slot_ref.byte_len as u64, Ordering::Relaxed);
                        }
                    }
                }
            } else {
            for &cpu_hash in cpu_candidates {
                // Guarantee GPU block availability BEFORE copying so failed allocation never
                // inflates `cpu_to_gpu_bytes`.
                if self.allocator.free_kv_blocks() == 0
                    && self.radix.evictable_gpu_block_count() == 0
                {
                    break;
                }
                let present = self.offload.as_ref().is_some_and(|o| o.touch(cpu_hash));
                if !present {
                    self.radix.mark_cpu_offloaded(cpu_hash, false);
                    self.pool3.clear_cpu_offloaded(cpu_hash);
                    self.swa_ckpt_pool.clear_cpu_offloaded(cpu_hash);
                    break;
                }

                let (new_bid, slot_ref, data_copied) = if self.external_gpu_dma {
                    // Never restore an uncommitted reserved CPU slot whose D2H DMA never ran!
                    if !self
                        .offload
                        .as_ref()
                        .is_some_and(|o| o.is_committed(cpu_hash))
                    {
                        break;
                    }
                    let Ok(bid) = self.allocate_block_with_eviction() else {
                        break;
                    };
                    let Some(sref) = self.offload.as_ref().and_then(|o| o.slot_ref(cpu_hash))
                    else {
                        self.allocator.free_kv_block(bid);
                        self.radix.mark_cpu_offloaded(cpu_hash, false);
                        self.pool3.clear_cpu_offloaded(cpu_hash);
                        self.swa_ckpt_pool.clear_cpu_offloaded(cpu_hash);
                        break;
                    };
                    (bid, sref, false)
                } else if self.allocator.has_gpu_backing() {
                    let single_slot_cpu = self.allocator.free_kv_blocks() == 0
                        && self.offload.as_ref().is_some_and(|o| o.max_slots() <= 1);
                    if single_slot_cpu {
                        if self.restore_staging_buf.len() < page_bytes {
                            self.restore_staging_buf.resize(page_bytes, 0);
                        }
                        // Stage bytes WITHOUT incrementing `cpu_to_gpu_bytes` until GPU block
                        // allocation + H2D write actually succeed!
                        let sref_opt = {
                            let Some(ref offload) = self.offload else {
                                break;
                            };
                            offload.stage_block_bytes_for_restore(
                                cpu_hash,
                                &mut self.restore_staging_buf[..page_bytes],
                            )?
                        };
                        let Some(sref) = sref_opt else {
                            self.radix.mark_cpu_offloaded(cpu_hash, false);
                            self.pool3.clear_cpu_offloaded(cpu_hash);
                            self.swa_ckpt_pool.clear_cpu_offloaded(cpu_hash);
                            break;
                        };
                        let Ok(bid) = self.allocate_block_with_eviction() else {
                            break;
                        };
                        self.allocator
                            .write_kv_block_payload(bid, &self.restore_staging_buf[..page_bytes])?;
                        if let Some(ref offload) = self.offload {
                            offload.record_staged_restore_committed(sref.byte_len)?;
                        }
                        (bid, sref, true)
                    } else {
                        // Zero-copy direct pinned-CPU -> GPU H2D DMA over the 3-stream QoS queue!
                        let Ok(bid) = self.allocate_block_with_eviction() else {
                            break;
                        };
                        let Some(slice) = self.allocator.kv_block_device_ptrs(bid)? else {
                            self.allocator.free_kv_block(bid);
                            break;
                        };
                        let Some(ref offload) = self.offload else {
                            self.allocator.free_kv_block(bid);
                            break;
                        };
                        // SAFETY: `slice` pointers and byte lengths are bounds-checked in `kv_block_device_ptrs`.
                        let sref_opt = unsafe {
                            offload.restore_block_to_gpu_segments_async(
                                cpu_hash,
                                slice.main_ptr,
                                slice.main_bytes,
                                slice.indexer_ptr,
                                slice.indexer_bytes,
                            )?
                        };
                        let Some(sref) = sref_opt else {
                            self.allocator.free_kv_block(bid);
                            self.radix.mark_cpu_offloaded(cpu_hash, false);
                            self.pool3.clear_cpu_offloaded(cpu_hash);
                            self.swa_ckpt_pool.clear_cpu_offloaded(cpu_hash);
                            break;
                        };
                        (bid, sref, true)
                    }
                } else {
                    if self.restore_staging_buf.len() < page_bytes {
                        self.restore_staging_buf.resize(page_bytes, 0);
                    }
                    let sref_opt = {
                        let Some(ref offload) = self.offload else {
                            break;
                        };
                        offload.stage_block_bytes_for_restore(
                            cpu_hash,
                            &mut self.restore_staging_buf[..page_bytes],
                        )?
                    };
                    let Some(sref) = sref_opt else {
                        self.radix.mark_cpu_offloaded(cpu_hash, false);
                        self.pool3.clear_cpu_offloaded(cpu_hash);
                        self.swa_ckpt_pool.clear_cpu_offloaded(cpu_hash);
                        break;
                    };
                    let Ok(bid) = self.allocate_block_with_eviction() else {
                        break;
                    };
                    self.allocator
                        .write_kv_block_payload(bid, &self.restore_staging_buf[..page_bytes])?;
                    if let Some(ref offload) = self.offload {
                        offload.record_staged_restore_committed(sref.byte_len)?;
                    }
                    (bid, sref, true)
                };

                let existing_gpu_ckpt_slot = self.pool3.get_block(cpu_hash).and_then(|b| {
                    (b.gpu_resident && b.ckpt_slot >= 0).then_some(b.ckpt_slot)
                });

                let parent = matched_hashes.last().copied();
                let blk_idx = matched_hashes.len();
                let expected_off = ((blk_idx + 1) * logical_ps) as u32;
                let existing_gpu_swa_slot = self.swa_ckpt_pool.get(cpu_hash).and_then(|r| {
                    (r.gpu_resident && r.token_offset == expected_off)
                        .then_some(r.swa_ckpt_slot)
                        .flatten()
                });
                let cost = self
                    .radix
                    .compute_block_recompute_cost(blk_idx, logical_ps);
                self.radix
                    .insert_or_touch(parent, cpu_hash, new_bid, cost, existing_gpu_ckpt_slot);
                if let Some(swa_slot) = existing_gpu_swa_slot {
                    self.radix.bind_swa_checkpoint(cpu_hash, swa_slot);
                    best_swa_checkpoint = Some((blk_idx, swa_slot));
                    best_swa_checkpoint_hash = Some(cpu_hash);
                }
                self.radix.pin_chain(&[cpu_hash]);

                if let Some(ckpt_slot) = existing_gpu_ckpt_slot {
                    best_checkpoint = Some((blk_idx, ckpt_slot));
                    best_checkpoint_hash = Some(cpu_hash);
                }

                let op = KvBlockTransferOp {
                    direction: KvTransferDirection::CpuToGpu,
                    block_hash: cpu_hash,
                    gpu_block_id: new_bid,
                    cpu_slot_idx: slot_ref.cpu_slot_idx,
                    host_ptr_addr: slot_ref.host_ptr_addr,
                    byte_len: slot_ref.byte_len,
                    stream_idx: slot_ref.stream_idx,
                    data_copied,
                };
                restored_transfers.push(op);
                self.pending_kv_transfers.push(op);

                block_ids.push(new_bid);
                matched_hashes.push(cpu_hash);
                cpu_restored_blocks += 1;
                if data_copied {
                    if let Some(ref metrics) = self.metrics {
                        metrics
                            .cpu_kv_restored_bytes_total
                            .fetch_add(slot_ref.byte_len as u64, Ordering::Relaxed);
                    }
                }
            }
            }
        }

        // Restore ONLY the single deepest host-backed Pool 3 checkpoint deeper than any already
        // GPU-resident checkpoint! This avoids redundant H2D copies & GPU slot churn across
        // multi-chunk (64K/80K+) CPU restores while guaranteeing strict Evict-before-Restore order.
        let min_host_ckpt_idx = best_checkpoint.map_or(0, |(idx, _)| idx + 1);
        if self.allocator.plan().pool3_ckpt_slots > 0 && matched_hashes.len() > min_host_ckpt_idx {
            let mut target_host_ckpt = None;
            for idx in (min_host_ckpt_idx..matched_hashes.len()).rev() {
                let h = matched_hashes[idx];
                if let Some(b) = self.pool3.get_block(h) {
                    let l2_ready = self
                        .state_tier
                        .as_ref()
                        .is_some_and(|t| t.is_l2_ready(h));
                    if (!b.gpu_resident || b.ckpt_slot < 0)
                        && (self.pool3.has_host_payload(h) || l2_ready)
                    {
                        target_host_ckpt = Some((
                            idx,
                            h,
                            b.token_offset,
                            b.gdn_layer_indices.clone(),
                            b.ple_layer_indices.clone(),
                        ));
                        break;
                    }
                }
            }
            if let Some((idx, h, token_offset, gdn_layers, ple_layers)) = target_host_ckpt {
                if let Some(slot) =
                    self.alloc_or_evict_pool3_ckpt_slot_excluding(protected_ckpt_slots)
                {
                    if let Some(ref mut tier) = self.state_tier {
                        if let Some(promote_op) = tier.promote_to_l1(h, slot) {
                            self.pending_l2_promotes.push(promote_op);
                        }
                    }
                    if !self.external_gpu_dma {
                        self.restore_pool3_host_payload_to_gpu(h, slot)?;
                    }
                    self.pool3.reattach_gpu_slot(h, slot);
                    self.radix.bind_checkpoint(h, slot);
                    self.pending_pool3_ops.push(Pool3CheckpointOp::Restore {
                        seq_id: 0,
                        block_hash: h,
                        gdn_state_slot: -1,
                        ple_state_slot: -1,
                        ckpt_slot: slot,
                        token_offset,
                        gdn_layer_indices: gdn_layers,
                        ple_layer_indices: ple_layers,
                        from_host_payload: true,
                    });
                    best_checkpoint = Some((idx, slot));
                    best_checkpoint_hash = Some(h);
                    self.sync_l2_metrics();
                }
            }
        } else if let (Some(h), Some(ref mut tier)) = (best_checkpoint_hash, &mut self.state_tier) {
            let _ = tier.record_hit(h);
        }

        // Restore ONLY the single deepest host-backed Muse Pool 1A SWA-2048 checkpoint deeper
        // than any already GPU-resident SWA checkpoint, strictly verifying exact `token_offset`.
        if self.allocator.plan().pool1a_swa_ckpt_slots > 0 {
            let min_host_swa_idx = best_swa_checkpoint.map_or(0, |(idx, _)| idx + 1);
            if matched_hashes.len() > min_host_swa_idx {
                let mut target_host_swa = None;
                for idx in (min_host_swa_idx..matched_hashes.len()).rev() {
                    let h = matched_hashes[idx];
                    let expected_off = ((idx + 1) * logical_ps) as u32;
                    if let Some(rec) = self.swa_ckpt_pool.get(h) {
                        let l2_ready = self
                            .state_tier
                            .as_ref()
                            .is_some_and(|t| t.is_l2_ready(h));
                        if rec.token_offset == expected_off
                            && (!rec.gpu_resident || rec.swa_ckpt_slot.is_none())
                            && (self.swa_ckpt_pool.has_host_payload(h) || l2_ready)
                        {
                            target_host_swa = Some((idx, h, rec.token_offset));
                            break;
                        }
                    }
                }
                if let Some((idx, h, token_offset)) = target_host_swa {
                    if let Some(slot) =
                        self.alloc_or_evict_swa_ckpt_slot_excluding(protected_swa_slots)
                    {
                        if let Some(ref mut tier) = self.state_tier {
                            if let Some(promote_op) = tier.promote_to_l1(h, slot as i32) {
                                self.pending_l2_promotes.push(promote_op);
                            }
                        }
                        if !self.external_gpu_dma {
                            self.restore_swa_host_payload_to_gpu(h, slot)?;
                        }
                        self.swa_ckpt_pool.reattach_gpu_slot(h, slot);
                        self.radix.bind_swa_checkpoint(h, slot);
                        self.pending_swa_ops.push(SwaCheckpointOp::Restore {
                            seq_id: 0,
                            block_hash: h,
                            swa_ring_slot: -1,
                            swa_ckpt_slot: slot,
                            token_offset,
                            from_host_payload: true,
                        });
                        best_swa_checkpoint = Some((idx, slot));
                        best_swa_checkpoint_hash = Some(h);
                        swa_restored_from_l2 = true;
                        self.sync_l2_metrics();
                    }
                }
            } else if let Some(h) = best_swa_checkpoint_hash {
                self.swa_ckpt_pool.touch(h);
                if let Some(ref mut tier) = self.state_tier {
                    let _ = tier.record_hit(h);
                }
            }
        }

        // If strict checkpoint alignment is enabled and CPU restore stopped short of the checkpoint,
        // trim back to the deepest restored checkpoint and unpin any unused trailing blocks.
        if enforce_pool3 {
            let valid_len = best_checkpoint.map_or(0, |(idx, _)| idx + 1);
            if valid_len < matched_hashes.len() {
                self.radix.unpin_chain(&matched_hashes[valid_len..]);
                matched_hashes.truncate(valid_len);
                block_ids.truncate(valid_len);
                cpu_restored_blocks = valid_len.saturating_sub(gpu_hit_blocks);
            }
        } else if enforce_swa {
            let valid_len = best_swa_checkpoint.map_or(0, |(idx, _)| idx + 1);
            if valid_len < matched_hashes.len() {
                self.radix.unpin_chain(&matched_hashes[valid_len..]);
                matched_hashes.truncate(valid_len);
                block_ids.truncate(valid_len);
                cpu_restored_blocks = valid_len.saturating_sub(gpu_hit_blocks);
            }
        }

        let effective_gpu_hits = gpu_hit_blocks.min(block_ids.len());
        let effective_cpu_hits = block_ids.len().saturating_sub(effective_gpu_hits);
        let hit_tokens = (block_ids.len() as u64) * (logical_ps as u64);
        let l2_hit_tokens = if effective_cpu_hits > 0 {
            (effective_cpu_hits as u64) * (logical_ps as u64)
        } else if swa_restored_from_l2 {
            hit_tokens
        } else {
            0
        };
        let l1_hit_tokens = hit_tokens.saturating_sub(l2_hit_tokens);
        self.prefix_hit_tokens += hit_tokens;
        self.l1_prefix_hit_tokens += l1_hit_tokens;
        self.l2_prefix_hit_tokens += l2_hit_tokens;
        if let Some(ref metrics) = self.metrics {
            metrics
                .prefix_cache_hits_total
                .fetch_add(hit_tokens, Ordering::Relaxed);
            // Note: `prompt_tokens_cached_total` is recorded once per request at first-token
            // arrival in `EngineMetrics::observe_request_first_token_at` (and `derive_telemetry`
            // falls back to `.max(prefix_cache_hits_total)` for headless/engine-only runs),
            // preventing 2x double-counting on live HTTP/SSE prefix cache hits.
            if l1_hit_tokens > 0 {
                metrics
                    .prompt_tokens_cached_device_total
                    .fetch_add(l1_hit_tokens, Ordering::Relaxed);
            }
            if l2_hit_tokens > 0 {
                metrics
                    .prompt_tokens_cached_host_total
                    .fetch_add(l2_hit_tokens, Ordering::Relaxed);
                metrics.record_external_prefix_hit(l2_hit_tokens);
            }
            if self.offload.is_some() || self.l2_pool.is_some() || self.state_tier.is_some() {
                let l1_missed_tokens = ((block_hashes.len().saturating_sub(effective_gpu_hits))
                    as u64)
                    .saturating_mul(logical_ps as u64);
                let ext_queried_tokens = l1_missed_tokens.max(l2_hit_tokens);
                if ext_queried_tokens > 0 {
                    metrics.record_external_prefix_query(ext_queried_tokens);
                }
            }
        }
        self.sync_l2_metrics();
        self.sync_l2_pool_metrics();

        Ok(PrefixRestoreResult {
            block_ids,
            matched_hashes,
            gpu_hit_blocks: effective_gpu_hits,
            cpu_restored_blocks,
            best_checkpoint,
            best_checkpoint_hash,
            best_swa_checkpoint,
            best_swa_checkpoint_hash,
            swa_restored_from_l2,
            restored_transfers,
        })
    }

    /// Commit newly computed full blocks of a sequence into `RadixPrefixCache` and pin them.
    pub fn register_computed_blocks(
        &mut self,
        all_block_hashes: &[BlockHash],
        all_block_ids: &[i32],
        already_registered: usize,
        recompute_cost_base: f64,
        checkpoint: Option<(usize, i32)>,
    ) {
        let count = all_block_hashes.len().min(all_block_ids.len());
        let page_size = self.logical_page_size() as usize;
        let turn_epoch = self.pool3.current_turn_epoch();
        for i in already_registered..count {
            let parent = if i > 0 {
                Some(all_block_hashes[i - 1])
            } else {
                None
            };
            let hash = all_block_hashes[i];
            let existing_bid = self.radix.get(hash).and_then(|n| n.block_id);
            let existing_ckpt = self.radix.get(hash).and_then(|n| n.checkpoint_slot);
            let effective_bid = match existing_bid {
                Some(eb) if eb != all_block_ids[i] => eb,
                _ => all_block_ids[i],
            };
            let raw_ckpt = checkpoint.and_then(|(idx, slot)| if idx == i { Some(slot) } else { None });
            let ckpt = if existing_ckpt.is_some() {
                if let Some(dup_slot) = raw_ckpt {
                    if Some(dup_slot) != existing_ckpt {
                        self.allocator.free_gdn_ckpt_slot(dup_slot);
                    }
                }
                None
            } else {
                raw_ckpt
            };
            let cost = recompute_cost_base * self.radix.compute_block_recompute_cost(i, page_size);
            self.radix
                .insert_or_touch(parent, hash, effective_bid, cost, ckpt);
            let _ = self.radix.set_node_turn_epoch(hash, turn_epoch);
            self.radix.pin_chain(&[hash]);
        }
    }

    /// Unpin a sequence's full blocks (leaving them cached in the Radix trie for future reuse)
    /// and free any duplicate private blocks or trailing partial uncached GPU blocks.
    pub fn release_sequence_blocks(
        &mut self,
        cached_hashes: &[BlockHash],
        all_block_ids: &[i32],
    ) {
        self.radix.unpin_chain(cached_hashes);
        for (i, &bid) in all_block_ids.iter().enumerate() {
            if i < cached_hashes.len() {
                if self.radix.get(cached_hashes[i]).and_then(|n| n.block_id) != Some(bid) {
                    self.allocator.free_kv_block(bid);
                }
            } else {
                // Partial tail block not in the Radix trie.
                self.allocator.free_kv_block(bid);
            }
        }
    }

    /// Preemption offload: spill a sequence's cached full blocks to `CpuKvOffloadStore`,
    /// unpin/detach them from GPU, and free ALL of the sequence's GPU blocks!
    pub fn offload_and_free_sequence(
        &mut self,
        cached_hashes: &[BlockHash],
        all_block_ids: &[i32],
    ) -> Result<usize> {
        let mut saved_count = 0usize;
        let has_offload = self.offload.is_some();

        // First unpin all cached hashes owned by this sequence.
        self.radix.unpin_chain(cached_hashes);

        // Save each cached block that now has ref_count == 0 to CPU offload and free its GPU block.
        for (i, &h) in cached_hashes.iter().enumerate() {
            let Some(&bid) = all_block_ids.get(i) else {
                break;
            };
            let can_detach = self
                .radix
                .get(h)
                .is_some_and(|n| n.ref_count == 0 && n.block_id == Some(bid));
            if can_detach {
                if let Some(ckpt_slot) = self.radix.get(h).and_then(|n| n.checkpoint_slot) {
                    self.detach_and_free_pool3_gpu_slot(h, ckpt_slot);
                } else if let Some(swa_slot) = self.radix.get(h).and_then(|n| n.swa_ckpt_slot) {
                    self.detach_and_free_swa_gpu_slot(h, swa_slot);
                } else if !has_offload {
                    self.pool3.remove_block(h);
                    self.swa_ckpt_pool.remove_block(h);
                }

                if has_offload {
                    let evicted_cpu = self.save_gpu_block_to_offload(h, bid)?;
                    self.radix.detach_gpu_block(h);
                    self.radix.mark_cpu_offloaded(h, true);
                    if let Some(old) = evicted_cpu {
                        self.handle_cpu_lru_evicted(old);
                    }
                    saved_count += 1;
                } else {
                    self.radix.detach_gpu_block(h);
                    self.radix.prune_if_dead(h);
                }
                self.allocator.free_kv_block(bid);
            } else if self.radix.get(h).is_some_and(|n| n.block_id != Some(bid)) {
                // Sequence held a private duplicate block for an already-indexed hash; free it cleanly.
                self.allocator.free_kv_block(bid);
            }
        }

        // Free any uncached partial tail blocks.
        for &bid in all_block_ids.iter().skip(cached_hashes.len()) {
            self.allocator.free_kv_block(bid);
        }
        Ok(saved_count)
    }

    /// Snapshot live `KvPoolStats` (suitable for `/metrics` and startup capacity logging).
    pub fn stats(&self) -> KvPoolStats {
        let mut s = self.allocator.plan().stats.clone();
        s.page_size = self.logical_page_size();
        s.used_blocks = self.allocator.used_kv_blocks();
        s.prefix_hit_tokens = self.prefix_hit_tokens;
        s.prefix_query_tokens = self.prefix_query_tokens;
        s.preemptions = self.preemptions;
        if let Some(ref off) = self.offload {
            let os = off.stats();
            s.cpu_kv_bytes = os.capacity_bytes;
            s.cpu_to_gpu_bytes = os.cpu_to_gpu_bytes;
            s.gpu_to_cpu_bytes = os.gpu_to_cpu_bytes;
        }
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::capacity::{
        compute_auto_capacity, estimate_available_kv_bytes_per_rank, KvPoolLayout,
        DEFAULT_PAGE_SIZE,
    };
    use crate::radix::compute_block_hashes;
    use sm75_core::{KvCacheDType, ModelArch, ParallelTopology, QuantScheme, Sm75Config};

    #[test]
    fn external_dma_cpu_offload_and_pool3_host_spill_roundtrip_restores_kv_and_pool3() {
        let cfg = Sm75Config {
            arch: ModelArch::Qwen4Moe35BA3B,
            quant: QuantScheme::Nvfp4Mixed,
            kv_dtype: KvCacheDType::Fp8,
            max_num_seqs: 1,
            max_model_len: -1,
            topology: ParallelTopology {
                tp: 4,
                ep: 4,
                dcp: 2,
                dp: 1,
            },
            ..Default::default()
        };
        let layout = KvPoolLayout::compute(&cfg, DEFAULT_PAGE_SIZE);
        let page_bytes = layout.decoupled_page_bytes;
        let mut plan = compute_auto_capacity(
            &cfg,
            layout.gdn_slot_bytes_per_rank + layout.ple_slot_bytes_per_rank + page_bytes * 6,
            DEFAULT_PAGE_SIZE,
        )
        .unwrap();
        plan.pool3_ckpt_slots = 4;

        let offload =
            CpuKvOffloadStore::new_mock_cpu((page_bytes as usize) * 8, page_bytes as usize)
                .unwrap();
        let mut mgr = KvCacheManager::new(plan, Some(offload));
        mgr.set_external_gpu_dma(true);
        mgr.set_leaf_idle_seconds(None);

        // 1. Populate Request A (2 logical blocks = 64 tokens @ DCP=2) + planned GPU Pool 3 checkpoint at block 1.
        let logical_ps = mgr.logical_page_size();
        assert_eq!(mgr.physical_page_size(), DEFAULT_PAGE_SIZE);
        assert_eq!(logical_ps, DEFAULT_PAGE_SIZE * 2);
        assert_eq!(mgr.page_size(), logical_ps);
        assert_eq!(mgr.stats().page_size, logical_ps);
        let hashes_a =
            compute_block_hashes(&(1..=64).collect::<Vec<u32>>(), logical_ps, &[]);
        assert_eq!(hashes_a.len(), 2);
        let a0 = mgr.allocate_block_with_eviction().unwrap();
        let a1 = mgr.allocate_block_with_eviction().unwrap();
        mgr.register_computed_blocks(&hashes_a, &[a0, a1], 0, 1.0, None);
        let ckpt_a = mgr.reserve_pool3_ckpt_slot().unwrap();
        mgr.commit_planned_pool3_checkpoint(hashes_a[1], ckpt_a, logical_ps * 2, 1);
        mgr.release_sequence_blocks(&hashes_a, &[a0, a1]);

        // 2. Request B fills all 6 GPU KV blocks (192 tokens @ DCP=2) -> evicts A's 2 blocks & Pool 3 checkpoint!
        let hashes_b =
            compute_block_hashes(&(100..292).collect::<Vec<u32>>(), logical_ps, &[]);
        assert_eq!(hashes_b.len(), 6);
        let mut b_ids = Vec::new();
        for _ in 0..6 {
            b_ids.push(mgr.allocate_block_with_eviction().unwrap());
        }
        mgr.register_computed_blocks(&hashes_b, &b_ids, 0, 1.0, None);

        let evict_dma = mgr.drain_pending_kv_transfers();
        let evict_p3 = mgr.drain_pending_pool3_ops();
        assert_eq!(evict_dma.len(), 2);
        assert!(evict_dma
            .iter()
            .all(|op| op.direction == KvTransferDirection::GpuToCpu && !op.data_copied));
        assert!(evict_p3.iter().any(|op| matches!(
            op,
            Pool3CheckpointOp::Evict {
                block_hash,
                ckpt_slot
            } if *block_hash == hashes_a[1] && *ckpt_slot == ckpt_a
        )));

        // Before external worker commits D2H DMA + Pool 3 host spill, restore MUST safely miss!
        mgr.release_sequence_blocks(&hashes_b, &b_ids);
        assert!(!mgr.pool3().is_restorable_from_cpu(hashes_a[1]));
        let pre_commit_miss = mgr
            .match_and_restore_prefix_aligned(&hashes_a, true)
            .unwrap();
        assert!(pre_commit_miss.block_ids.is_empty());

        // 3. External workers complete real D2H KV DMA + Pool 3 Host-RAM spill commit.
        for op in &evict_dma {
            mgr.offload()
                .unwrap()
                .commit_saved_slot(op.block_hash, page_bytes as usize)
                .unwrap();
        }
        for op in &evict_p3 {
            if let Pool3CheckpointOp::Evict { block_hash, .. } = op {
                assert!(mgr.commit_external_pool3_host_spill(*block_hash));
            }
        }
        assert_eq!(mgr.stats().gpu_to_cpu_bytes, page_bytes * 2);
        assert!(mgr.pool3().is_restorable_from_cpu(hashes_a[1]));

        // 4. Re-hit Request A -> restores BOTH CPU KV blocks AND emits Pool 3 host-payload Restore!
        let restored = mgr
            .match_and_restore_prefix_aligned(&hashes_a, true)
            .unwrap();
        assert_eq!(restored.gpu_hit_blocks, 0);
        assert_eq!(restored.cpu_restored_blocks, 2);
        assert_eq!(restored.block_ids.len(), 2);
        let (ckpt_idx, restored_slot) = restored
            .best_checkpoint
            .expect("host-spilled Pool 3 checkpoint must restore");
        assert_eq!(ckpt_idx, 1);

        let restore_p3 = mgr.drain_pending_pool3_ops();
        assert!(restore_p3.iter().any(|op| matches!(
            op,
            Pool3CheckpointOp::Restore {
                block_hash,
                ckpt_slot,
                from_host_payload: true,
                ..
            } if *block_hash == hashes_a[1] && *ckpt_slot == restored_slot
        )));

        let restore_dma = mgr.drain_pending_kv_transfers();
        assert!(restore_dma
            .iter()
            .filter(|op| op.direction == KvTransferDirection::CpuToGpu)
            .count()
            == 2);
        for op in restore_dma
            .iter()
            .filter(|op| op.direction == KvTransferDirection::CpuToGpu)
        {
            assert!(mgr
                .offload()
                .unwrap()
                .commit_restored_slot(op.block_hash, page_bytes as usize)
                .unwrap());
        }
        assert_eq!(mgr.stats().cpu_to_gpu_bytes, page_bytes * 2);

        // 5. Verify `protected_ckpt_slots` prevents recycling a sibling sequence's pending restore slot!
        let protected_slot = restored_slot;
        let p_res = mgr
            .match_and_restore_prefix_aligned_with_protected(&hashes_a, true, &[protected_slot])
            .unwrap();
        assert_eq!(p_res.best_checkpoint, Some((1, protected_slot)));
        // When `pool3_ckpt_slots` is saturated and `protected_slot` is protected, recycling MUST
        // pick a different slot instead of `protected_slot`!
        let mut extra_hashes = Vec::new();
        for s in 0..3u32 {
            let h = compute_block_hashes(
                &(500 + s * logical_ps * 2..500 + s * logical_ps * 2 + logical_ps)
                    .collect::<Vec<u32>>(),
                logical_ps,
                &[],
            )[0];
            let bid = mgr.allocate_block_with_eviction().unwrap();
            mgr.register_computed_blocks(&[h], &[bid], 0, 1.0, None);
            let slot = mgr.reserve_pool3_ckpt_slot_excluding(&[protected_slot]).unwrap();
            assert_ne!(slot, protected_slot);
            mgr.commit_planned_pool3_checkpoint(h, slot, logical_ps, 0);
            extra_hashes.push(h);
        }
        // Now all 4 Pool3 slots are occupied; reserving again with `[protected_slot]` MUST NOT evict it!
        let recycled = mgr
            .reserve_pool3_ckpt_slot_excluding(&[protected_slot])
            .unwrap();
        assert_ne!(recycled, protected_slot);
        assert_eq!(
            mgr.pool3().get_block(hashes_a[1]).unwrap().ckpt_slot,
            protected_slot
        );
        let _ = extra_hashes;
    }

    #[test]
    fn logical_and_physical_page_size_scale_with_dcp_across_1_2_4() {
        for dcp in [1u32, 2, 4] {
            let tp = if dcp == 4 { 8 } else { 4 };
            let cfg = Sm75Config {
                arch: ModelArch::Qwen4Moe35BA3B,
                quant: QuantScheme::Nvfp4Mixed,
                kv_dtype: KvCacheDType::Fp8,
                max_num_seqs: 2,
                max_model_len: -1,
                topology: ParallelTopology {
                    tp,
                    ep: tp,
                    dcp,
                    dp: 1,
                },
                ..Default::default()
            };
            let avail = estimate_available_kv_bytes_per_rank(&cfg, 16u64 * 1024 * 1024 * 1024);
            let plan = compute_auto_capacity(&cfg, avail, DEFAULT_PAGE_SIZE).unwrap();
            assert!(plan.pool3_ckpt_slots >= 1);
            let mut mgr = KvCacheManager::new(plan, None);
            let expected_logical = DEFAULT_PAGE_SIZE * dcp;
            assert_eq!(mgr.allocator().page_size(), DEFAULT_PAGE_SIZE);
            assert_eq!(mgr.allocator().physical_page_size(), DEFAULT_PAGE_SIZE);
            assert_eq!(mgr.allocator().logical_page_size(), expected_logical);
            assert_eq!(mgr.physical_page_size(), DEFAULT_PAGE_SIZE);
            assert_eq!(mgr.logical_page_size(), expected_logical);
            assert_eq!(mgr.page_size(), expected_logical);
            let s0 = mgr.stats();
            assert_eq!(s0.page_size, expected_logical);
            assert_eq!(
                s0.total_gpu_kv_tokens,
                s0.total_blocks * (expected_logical as u64)
            );

            let toks: Vec<u32> = (1..=(expected_logical * 2)).collect();
            let hashes = compute_block_hashes(&toks, expected_logical, &[]);
            assert_eq!(hashes.len(), 2);
            let b0 = mgr.allocate_block_with_eviction().unwrap();
            let b1 = mgr.allocate_block_with_eviction().unwrap();
            mgr.register_computed_blocks(&hashes, &[b0, b1], 0, 1.0, None);
            let _ = mgr
                .save_pool3_checkpoint_for_block(1, hashes[1], 1, 0, 0)
                .unwrap();
            assert_eq!(
                mgr.pool3().get_block(hashes[1]).unwrap().token_offset,
                expected_logical * 2
            );
            mgr.release_sequence_blocks(&hashes, &[b0, b1]);
            let hit = mgr.match_and_restore_prefix(&hashes).unwrap();
            assert_eq!(hit.gpu_hit_blocks, 2);
            let s1 = mgr.stats();
            assert_eq!(s1.prefix_query_tokens, (expected_logical * 2) as u64);
            assert_eq!(s1.prefix_hit_tokens, (expected_logical * 2) as u64);
        }
    }

    #[test]
    fn premix_l2_cold_eviction_prunes_dead_radix_and_blocks_unready_zero_copy() {
        use crate::state_tier::{HostStateSlab, PremixStateTierManager};

        let cfg = Sm75Config {
            arch: ModelArch::Qwen4Moe35BA3B,
            quant: QuantScheme::Nvfp4Mixed,
            kv_dtype: KvCacheDType::Fp8,
            max_num_seqs: 1,
            topology: ParallelTopology {
                tp: 4,
                ep: 4,
                dcp: 2,
                dp: 1,
            },
            ..Default::default()
        };
        let layout = KvPoolLayout::compute(&cfg, DEFAULT_PAGE_SIZE);
        let mut plan = compute_auto_capacity(
            &cfg,
            layout.gdn_slot_bytes_per_rank + layout.ple_slot_bytes_per_rank + layout.decoupled_page_bytes * 4,
            DEFAULT_PAGE_SIZE,
        )
        .unwrap();
        plan.pool3_ckpt_slots = 4;

        let mut mgr = KvCacheManager::new(plan, None);
        mgr.set_external_gpu_dma(true);
        mgr.set_leaf_idle_seconds(None);
        let slab = HostStateSlab::new_mock_cpu(1024, 1).unwrap();
        mgr.attach_state_tier(PremixStateTierManager::new(slab));

        let ps = mgr.logical_page_size();
        let h1 = compute_block_hashes(&(1..=ps).collect::<Vec<u32>>(), ps, &[])[0];
        let h2 = compute_block_hashes(&(100..100 + ps).collect::<Vec<u32>>(), ps, &[])[0];
        let b1 = mgr.allocate_block_with_eviction().unwrap();
        mgr.register_computed_blocks(&[h1], &[b1], 0, 1.0, None);
        let c1 = mgr.reserve_pool3_ckpt_slot().unwrap();
        mgr.commit_planned_pool3_checkpoint(h1, c1, ps, 0);
        mgr.release_sequence_blocks(&[h1], &[b1]);

        // Evict h1's GPU block & demote Pool 3 to L2 (keeps Radix node alive while state_count == 1).
        let _ = mgr.evict_one_gpu_block_to_cpu().unwrap();
        assert!(mgr.radix().get(h1).is_some());
        assert_eq!(mgr.radix().get(h1).unwrap().state_count, 1);

        // Simulate mirrored entry in external_gpu_dma mode with `l2_data_ready == false`:
        // demoting MUST refuse zero-copy!
        let _ = mgr.state_tier_mut().unwrap().promote_to_l1(h1, c1);
        let _ = mgr.drain_pending_l2_demotes();
        mgr.demote_pool3_to_l2_or_detach(h1, c1, false);
        let demotes = mgr.drain_pending_l2_demotes();
        assert_eq!(demotes.len(), 1);
        assert!(!demotes[0].zero_copy);
        assert_eq!(mgr.l2_state_metrics().zero_copy_demotes, 0);

        // Now allocate h2 and demote h2 -> cold L2 eviction of h1 triggers `prune_if_dead(h1)`!
        let b2 = mgr.allocate_block_with_eviction().unwrap();
        mgr.register_computed_blocks(&[h2], &[b2], 0, 2.0, None);
        let c2 = mgr.reserve_pool3_ckpt_slot().unwrap();
        mgr.commit_planned_pool3_checkpoint(h2, c2, ps, 0);
        mgr.release_sequence_blocks(&[h2], &[b2]);
        let _ = mgr.evict_one_gpu_block_to_cpu().unwrap();
        assert!(
            mgr.radix().get(h1).is_none(),
            "dead cold L2-evicted radix node must be pruned immediately"
        );
    }

    #[test]
    fn muse_swa_ring_alloc_free_and_dflash2_rollback() {
        let mut cfg = Sm75Config {
            arch: ModelArch::MuseGlimmer15_30B,
            quant: QuantScheme::Nvfp4Mixed,
            kv_dtype: KvCacheDType::Fp8,
            max_num_seqs: 2,
            max_model_len: -1,
            topology: ParallelTopology::auto_for_gpus(4, ModelArch::MuseGlimmer15_30B, false),
            ..Default::default()
        };
        cfg.normalize_and_validate().unwrap();
        let avail = estimate_available_kv_bytes_per_rank(&cfg, 16u64 * 1024 * 1024 * 1024);
        let plan = compute_auto_capacity(&cfg, avail, DEFAULT_PAGE_SIZE).unwrap();
        let mut mgr = KvCacheManager::new(plan, None);

        assert_eq!(mgr.allocator().total_swa_ring_slots(), 2);
        assert_eq!(mgr.allocator().swa_ring_window(), 2064);
        assert_eq!(mgr.allocator().swa_ring_cap(), 2064);
        assert_eq!(mgr.capacity_plan().layout.sliding_window, 2048);
        assert_eq!(mgr.allocator().free_swa_ring_slot_count(), 2);

        let s0 = mgr.alloc_swa_ring_slot().unwrap();
        let s1 = mgr.alloc_swa_ring_slot().unwrap();
        assert_ne!(s0, s1);
        assert!(mgr.alloc_swa_ring_slot().is_err());

        // Advance past physical ring cap (2064 = 2048 + 16) and roll back rejected DFlash2-15 tokens.
        // At context_len=2048, writing 16 verify tokens occupies [2048..2064) without overwriting live
        // window_left=2047 token at pos=1 (slot 1).
        assert_eq!(mgr.advance_swa_ring_pos(s0, 2048).unwrap(), 2048);
        assert_eq!(mgr.swa_ring_head(s0), Some(2048));
        assert_eq!(mgr.advance_swa_ring_pos(s0, 16).unwrap(), 2064);
        assert_eq!(mgr.swa_ring_head(s0), Some(0));
        assert_eq!(mgr.advance_swa_ring_pos(s0, 5).unwrap(), 2069);
        assert_eq!(mgr.swa_ring_head(s0), Some(5));
        assert_eq!(mgr.rollback_swa_ring_by(s0, 5).unwrap(), 2064);
        assert_eq!(mgr.swa_ring_pos(s0), Some(2064));
        assert_eq!(mgr.swa_ring_head(s0), Some(0));

        // Reject rolling forward or beyond swa_ring_cap (2064).
        assert!(mgr.rollback_swa_ring_pos(s0, 2066).is_err());
        assert!(mgr.rollback_swa_ring_pos(s0, 0).is_ok()); // delta == 2064 is exact boundary
        assert_eq!(mgr.advance_swa_ring_pos(s0, 2066).unwrap(), 2066);
        assert!(mgr.rollback_swa_ring_pos(s0, 1).is_err()); // delta == 2065 > 2064

        // Free resets cursor and makes slot reusable.
        mgr.free_swa_ring_slot(s0);
        assert_eq!(mgr.swa_ring_pos(s0), None);
        assert_eq!(mgr.allocator().free_swa_ring_slot_count(), 1);
        let s0_again = mgr.alloc_swa_ring_slot().unwrap();
        assert_eq!(s0_again, s0);
        assert_eq!(mgr.swa_ring_pos(s0_again), Some(0));
    }

    #[test]
    fn register_and_release_preserves_existing_radix_block_and_frees_duplicate() {
        let cfg = Sm75Config {
            arch: ModelArch::Qwen4Moe35BA3B,
            quant: QuantScheme::Nvfp4Mixed,
            kv_dtype: KvCacheDType::Fp8,
            max_num_seqs: 2,
            max_model_len: -1,
            topology: ParallelTopology {
                tp: 4,
                ep: 4,
                dcp: 2,
                dp: 1,
            },
            ..Default::default()
        };
        let mut plan = compute_auto_capacity(
            &cfg,
            128 * 1024 * 1024,
            DEFAULT_PAGE_SIZE,
        )
        .unwrap();
        plan.pool3_ckpt_slots = 4;

        let mut mgr = KvCacheManager::new(plan, None);
        let ps = mgr.logical_page_size();
        let h0 = compute_block_hashes(&(1..=ps).collect::<Vec<u32>>(), ps, &[])[0];

        let b_owner = mgr.allocate_block_with_eviction().unwrap();
        let c_owner = mgr.allocator_mut().alloc_gdn_ckpt_slot().unwrap();
        mgr.register_computed_blocks(&[h0], &[b_owner], 0, 1.0, Some((0, c_owner)));
        assert_eq!(mgr.radix().get(h0).and_then(|n| n.block_id), Some(b_owner));
        assert_eq!(mgr.radix().get(h0).and_then(|n| n.checkpoint_slot), Some(c_owner));

        // Second sequence computes the same hash with a private duplicate block + ckpt slot.
        let b_dup = mgr.allocate_block_with_eviction().unwrap();
        let c_dup = mgr.allocator_mut().alloc_gdn_ckpt_slot().unwrap();
        let free_ckpt_before = mgr.allocator().free_gdn_ckpt_slot_count();
        mgr.register_computed_blocks(&[h0], &[b_dup], 0, 1.0, Some((0, c_dup)));

        // Radix MUST retain the owner's GPU block and checkpoint slot; duplicate ckpt is freed.
        assert_eq!(mgr.radix().get(h0).and_then(|n| n.block_id), Some(b_owner));
        assert_eq!(mgr.radix().get(h0).and_then(|n| n.checkpoint_slot), Some(c_owner));
        assert_eq!(mgr.allocator().free_gdn_ckpt_slot_count(), free_ckpt_before + 1);

        // Releasing the duplicate sequence frees `b_dup` while preserving `b_owner` in Radix.
        mgr.release_sequence_blocks(&[h0], &[b_dup]);
        assert!(!mgr.allocator().is_kv_block_in_use(b_dup));
        assert!(mgr.allocator().is_kv_block_in_use(b_owner));
        assert_eq!(mgr.radix().get(h0).and_then(|n| n.block_id), Some(b_owner));

        // `offload_and_free_sequence` with another private duplicate also frees `b_dup2` cleanly.
        let b_dup2 = mgr.allocate_block_with_eviction().unwrap();
        assert_ne!(b_dup2, b_owner);
        mgr.register_computed_blocks(&[h0], &[b_dup2], 0, 1.0, None);
        let _ = mgr.offload_and_free_sequence(&[h0], &[b_dup2]).unwrap();
        assert!(!mgr.allocator().is_kv_block_in_use(b_dup2));
        assert!(mgr.allocator().is_kv_block_in_use(b_owner));
    }

    #[test]
    fn muse_swa_checkpoint_alloc_lru_evict_l1_to_l2_spill_and_exact_offset_restore() {
        use crate::pools::is_swa_ring_snapshot_exact_for_offset;
        use crate::state_tier::{HostStateSlab, PremixStateTierManager};

        // 1. Verify exact SWA-2048 ring wraparound lossless boundary (`swa_ring_cap = 2064`):
        //    delta = written_end - snap_offset <= 17 is 100% lossless; >= 18 is overwritten!
        assert!(is_swa_ring_snapshot_exact_for_offset(2048, 2032, 2048, 2064));
        assert!(is_swa_ring_snapshot_exact_for_offset(2048, 16, 2048, 2064));
        assert!(is_swa_ring_snapshot_exact_for_offset(4096, 4080, 2048, 2064)); // delta 16 -> exact
        assert!(is_swa_ring_snapshot_exact_for_offset(4096, 4079, 2048, 2064)); // delta 17 -> exact
        assert!(!is_swa_ring_snapshot_exact_for_offset(4096, 4078, 2048, 2064)); // delta 18 -> stale!
        assert!(!is_swa_ring_snapshot_exact_for_offset(4096, 2048, 2048, 2064)); // wrapped!
        assert!(!is_swa_ring_snapshot_exact_for_offset(2048, 0, 2048, 2064));
        assert!(!is_swa_ring_snapshot_exact_for_offset(2048, 2064, 2048, 2064));

        // 2. Build a compact Muse-Glimmer plan with 2 L1 GPU SWA checkpoint slots + 6 GPU Pool 1B
        //    blocks + CPU offload + Premix L2 state tier.
        let mut cfg = Sm75Config {
            arch: ModelArch::MuseGlimmer15_30B,
            quant: QuantScheme::Nvfp4Mixed,
            kv_dtype: KvCacheDType::Fp8,
            max_num_seqs: 2,
            max_model_len: -1,
            topology: ParallelTopology::auto_for_gpus(4, ModelArch::MuseGlimmer15_30B, false),
            ..Default::default()
        };
        cfg.normalize_and_validate().unwrap();
        let avail = estimate_available_kv_bytes_per_rank(&cfg, 16u64 * 1024 * 1024 * 1024);
        let mut plan = compute_auto_capacity(&cfg, avail, DEFAULT_PAGE_SIZE).unwrap();
        assert!(plan.pool1a_swa_ckpt_slots >= 2);
        plan.pool1_blocks = 6;
        plan.pool1a_swa_ckpt_slots = 2;
        plan.pool1a_swa_ckpt_bytes_per_rank = 2 * plan.layout.swa_ring_slot_bytes_per_rank;
        let page_bytes = plan.layout.decoupled_page_bytes as usize;

        let offload = CpuKvOffloadStore::new_mock_cpu(page_bytes * 8, page_bytes).unwrap();
        let mut mgr = KvCacheManager::new(plan, Some(offload));
        mgr.set_external_gpu_dma(true);
        mgr.set_leaf_idle_seconds(None);
        let metrics = Arc::new(EngineMetrics::default());
        mgr.attach_metrics(Arc::clone(&metrics));
        let slab = HostStateSlab::new_mock_cpu(64, 4).unwrap();
        mgr.attach_state_tier(PremixStateTierManager::new(slab));

        let ps = mgr.logical_page_size();
        assert_eq!(ps, 16);

        // 3. Populate Request A (2 blocks = 32 tokens) and checkpoint SWA ONLY at block 1 (offset 32).
        let hashes_a = compute_block_hashes(&(1..=32).collect::<Vec<u32>>(), ps, &[]);
        let a0 = mgr.allocate_block_with_eviction().unwrap();
        let a1 = mgr.allocate_block_with_eviction().unwrap();
        mgr.register_computed_blocks(&hashes_a, &[a0, a1], 0, 1.0, None);
        let slot_a = mgr
            .save_swa_checkpoint_for_block(1, hashes_a[1], 1, 0, 32)
            .expect("must allocate L1 SWA slot");
        assert_eq!(mgr.allocator().free_swa_ckpt_slot_count(), 1);
        mgr.release_sequence_blocks(&hashes_a, &[a0, a1]);
        let _ = mgr.drain_pending_swa_ops();

        // Matching ONLY block 0 (offset 16, NO SWA checkpoint!) under `require_checkpoint = true`
        // MUST safely miss instead of restoring stale/mismatched SWA ring!
        let miss_short = mgr
            .match_and_restore_prefix_aligned_with_protected_slots(&hashes_a[..1], true, &[], &[])
            .unwrap();
        assert!(miss_short.block_ids.is_empty());
        assert!(miss_short.best_swa_checkpoint.is_none());

        // Matching exact 2-block prefix (offset 32) hits L1 GPU SWA + Pool 1B!
        let l1_hit = mgr
            .match_and_restore_prefix_aligned_with_protected_slots(&hashes_a, true, &[], &[])
            .unwrap();
        assert_eq!(l1_hit.gpu_hit_blocks, 2);
        assert_eq!(l1_hit.cpu_restored_blocks, 0);
        assert_eq!(l1_hit.best_swa_checkpoint, Some((1, slot_a)));
        assert!(!l1_hit.swa_restored_from_l2);
        assert_eq!(mgr.l1_prefix_hit_tokens(), 32);
        assert_eq!(mgr.l2_prefix_hit_tokens(), 0);
        assert_eq!(
            metrics
                .prompt_tokens_cached_device_total
                .load(Ordering::Relaxed),
            32
        );
        mgr.release_sequence_blocks(&l1_hit.matched_hashes, &l1_hit.block_ids);

        // 4. Populate Requests B & C (higher recompute cost so GDS strictly evicts A's SWA
        //    checkpoint from L1 GPU -> L2 Host when the 2-slot L1 SWA bank fills!).
        let hashes_b = compute_block_hashes(&(100..132).collect::<Vec<u32>>(), ps, &[]);
        let b0 = mgr.allocate_block_with_eviction().unwrap();
        let b1 = mgr.allocate_block_with_eviction().unwrap();
        mgr.register_computed_blocks(&hashes_b, &[b0, b1], 0, 10.0, None);
        let slot_b = mgr
            .save_swa_checkpoint_for_block(2, hashes_b[1], 1, 1, 32)
            .unwrap();
        assert_ne!(slot_b, slot_a);
        mgr.release_sequence_blocks(&hashes_b, &[b0, b1]);
        let _ = mgr.drain_pending_swa_ops();

        let hashes_c = compute_block_hashes(&(200..232).collect::<Vec<u32>>(), ps, &[]);
        let c0 = mgr.allocate_block_with_eviction().unwrap();
        let c1 = mgr.allocate_block_with_eviction().unwrap();
        mgr.register_computed_blocks(&hashes_c, &[c0, c1], 0, 10.0, None);
        let _slot_c = mgr
            .save_swa_checkpoint_for_block(3, hashes_c[1], 1, 0, 32)
            .unwrap();
        let evict_swa = mgr.drain_pending_swa_ops();
        assert!(evict_swa.iter().any(|op| matches!(
            op,
            SwaCheckpointOp::Evict {
                block_hash,
                swa_ckpt_slot
            } if *block_hash == hashes_a[1] && *swa_ckpt_slot == slot_a
        )));
        mgr.release_sequence_blocks(&hashes_c, &[c0, c1]);

        // Before worker commits external L2 host spill, A MUST fail closed (safe miss)!
        assert!(!mgr.swa_ckpt_pool().is_restorable_at_offset(hashes_a[1], 32));
        let pre_commit_miss = mgr
            .match_and_restore_prefix_aligned_with_protected_slots(&hashes_a, true, &[], &[])
            .unwrap();
        assert!(pre_commit_miss.block_ids.is_empty());

        // Commit external L2 host spill -> now A promotes from L2 Host -> L1 GPU!
        assert!(mgr.commit_external_swa_host_spill(hashes_a[1]));
        assert!(mgr.swa_ckpt_pool().is_restorable_at_offset(hashes_a[1], 32));
        let l2_hit = mgr
            .match_and_restore_prefix_aligned_with_protected_slots(&hashes_a, true, &[], &[])
            .unwrap();
        assert_eq!(l2_hit.block_ids.len(), 2);
        assert!(l2_hit.swa_restored_from_l2);
        let (_, promoted_slot) = l2_hit
            .best_swa_checkpoint
            .expect("L2 SWA checkpoint must promote to L1");
        assert_eq!(mgr.l2_prefix_hit_tokens(), 32);
        assert_eq!(
            metrics
                .prompt_tokens_cached_host_total
                .load(Ordering::Relaxed),
            32
        );
        let promote_ops = mgr.drain_pending_swa_ops();
        assert!(promote_ops.iter().any(|op| matches!(
            op,
            SwaCheckpointOp::Restore {
                block_hash,
                swa_ckpt_slot,
                token_offset: 32,
                from_host_payload: true,
                ..
            } if *block_hash == hashes_a[1] && *swa_ckpt_slot == promoted_slot
        )));

        // Protected SWA slot MUST NOT be evicted when saving another checkpoint.
        let hashes_d = compute_block_hashes(&(300..316).collect::<Vec<u32>>(), ps, &[]);
        let d0 = mgr.allocate_block_with_eviction().unwrap();
        mgr.register_computed_blocks(&hashes_d, &[d0], 0, 1.0, None);
        let slot_d = mgr
            .save_swa_checkpoint_for_block_excluding(4, hashes_d[0], 0, 1, 16, &[promoted_slot])
            .unwrap();
        assert_ne!(slot_d, promoted_slot);

        // Full cleanup frees all GPU SWA checkpoint slots cleanly with zero leak.
        mgr.release_sequence_blocks(&l2_hit.matched_hashes, &l2_hit.block_ids);
        mgr.release_sequence_blocks(&hashes_d, &[d0]);
        let _ = mgr.evict_all_unpinned_gpu_blocks_to_cpu().unwrap();
        assert_eq!(mgr.allocator().free_swa_ckpt_slot_count(), 2);
    }

    #[test]
    fn beta12_l1_query_never_inflates_external_metrics_and_guarded_inject_evict_work() {
        use crate::l2_pool::{L2HostPoolConfig, L2HostSlabPool};
        use crate::state_tier::StateTierIndex;

        let mut cfg = Sm75Config {
            arch: ModelArch::Qwen4Moe35BA3B,
            quant: QuantScheme::Nvfp4Mixed,
            kv_dtype: KvCacheDType::Fp8,
            max_num_seqs: 2,
            max_model_len: 4096,
            topology: ParallelTopology::auto_for_gpus(4, ModelArch::Qwen4Moe35BA3B, false),
            ..Default::default()
        };
        cfg.normalize_and_validate().unwrap();
        let avail = estimate_available_kv_bytes_per_rank(&cfg, 16u64 * 1024 * 1024 * 1024);
        let plan = compute_auto_capacity(&cfg, avail, DEFAULT_PAGE_SIZE).unwrap();
        let mut mgr = KvCacheManager::new(plan, None);
        let metrics = Arc::new(EngineMetrics::default());
        mgr.attach_metrics(Arc::clone(&metrics));

        let rt = CudaRuntime::new_mock(1, sm75_cuda::DEFAULT_MOCK_T10_MEM_BYTES);
        let l2 = L2HostSlabPool::new(
            &rt,
            L2HostPoolConfig {
                total_budget_bytes: 8 * 1024 * 1024,
                kv_block_bytes: 4096,
                max_kv_slots: 64,
                state_slot_bytes: 4096,
                max_state_slots: 8,
                chunk_bytes: 2 * 1024 * 1024,
                ..Default::default()
            },
        );
        mgr.attach_l2_pool(Arc::clone(&l2));
        mgr.attach_state_tier(StateTierIndex::new_metadata_only(4096, 8).unwrap());
        assert_eq!(l2.allocated_pinned_bytes(), 0);

        // 1. Pure L1 query + hit MUST keep `external_prefix_cache_queries_total == 0`!
        let b0 = mgr.allocate_block_with_eviction().unwrap();
        let b1 = mgr.allocate_block_with_eviction().unwrap();
        let gens = mgr.inject_restored_prefix_blocks(&[101, 102], &[b0, b1], false, None);
        assert_eq!(gens.len(), 2);
        assert!(mgr.verify_prefix_block_generations(&[(101, b0, gens[0]), (102, b1, gens[1])]));
        mgr.release_sequence_blocks(&[101, 102], &[b0, b1]);

        let hit = mgr
            .match_and_restore_prefix_aligned_with_protected_slots(&[101, 102], false, &[], &[])
            .unwrap();
        assert_eq!(hit.gpu_hit_blocks, 2);
        assert_eq!(
            metrics
                .external_prefix_cache_queries_total
                .load(Ordering::Relaxed),
            0
        );
        mgr.release_sequence_blocks(&hit.matched_hashes, &hit.block_ids);

        // 2. Explicit external query/hit helpers record cleanly.
        mgr.record_external_prefix_query(64);
        mgr.record_external_prefix_hit(32);
        assert_eq!(
            metrics
                .external_prefix_cache_queries_total
                .load(Ordering::Relaxed),
            64
        );
        assert_eq!(
            metrics
                .external_prefix_cache_hits_total
                .load(Ordering::Relaxed),
            32
        );

        // 3. Lease-guarded Pool 3 eviction skips `protected_hashes`.
        let c0 = mgr.allocator_mut().alloc_gdn_ckpt_slot().unwrap();
        let c1 = mgr.allocator_mut().alloc_gdn_ckpt_slot().unwrap();
        let _ = mgr.commit_planned_pool3_checkpoint(101, c0, 32, 0);
        let _ = mgr.commit_planned_pool3_checkpoint(102, c1, 64, 1);
        mgr.set_leaf_idle_seconds(None);
        let evicted = mgr.evict_pool3_slot_guarded(&[], &[101]).unwrap();
        assert_eq!(evicted.0, 102);
    }
}
