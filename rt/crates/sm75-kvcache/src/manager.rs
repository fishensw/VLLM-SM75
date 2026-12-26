//! Unified `KvCacheManager` coordinating `DecoupledKvAllocator`, `RadixPrefixCache`,
//! `Pool3CheckpointStore` (atomic `(block_hash, layer_idx)` GDN/PLE checkpoints), and
//! `/dev/shm`-free 16 GiB pinned `CpuKvOffloadStore` (save + evict + restore lifecycle + metrics).

use crate::capacity::KvCapacityPlan;
use crate::offload::{
    CpuKvOffloadStore, KvBlockTransferOp, KvOffloadBatchItem, KvRestoreBatchItem,
    KvTransferDirection,
};
use crate::pools::{
    DecoupledKvAllocator, Pool3BlockCheckpoint, Pool3CheckpointOp, Pool3CheckpointStore,
    Pool3LayerCheckpoint, Pool3WindowMatch,
};
use crate::radix::{BlockHash, DFlashWindowMatch, EvictedBlock, PrefixNodeRole, RadixPrefixCache};
use crate::state_tier::{PremixStateTierManager, StateL2DemoteOp, StateL2PromoteOp};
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
    pub restored_transfers: Vec<KvBlockTransferOp>,
}

const DEFAULT_SHARED_POOL3_MAX_ENTRIES: usize = 65_536;

/// Top-level KV cache manager integrating decoupled 4-pool GPU storage, Radix prefix tree
/// (GDS + Leaf-Last + `leaf_idle_seconds`), Pool 3 atomic GDN/PLE checkpoints, and
/// `/dev/shm`-free host-pinned CPU KV offload.
pub struct KvCacheManager {
    allocator: DecoupledKvAllocator,
    radix: RadixPrefixCache,
    pool3: Pool3CheckpointStore,
    offload: Option<Arc<CpuKvOffloadStore>>,
    state_tier: Option<PremixStateTierManager>,
    shared_pool3_hashes: Option<Arc<parking_lot::Mutex<std::collections::HashSet<BlockHash>>>>,
    shared_pool3_lru: std::collections::VecDeque<BlockHash>,
    shared_pool3_max_entries: usize,
    p2p_pinned_pool3_slots: std::collections::HashMap<i32, usize>,
    metrics: Option<Arc<EngineMetrics>>,
    prefix_hit_tokens: u64,
    prefix_query_tokens: u64,
    preemptions: u64,
    external_gpu_dma: bool,
    evict_staging_buf: Vec<u8>,
    restore_staging_buf: Vec<u8>,
    pending_kv_transfers: Vec<KvBlockTransferOp>,
    pending_pool3_ops: Vec<Pool3CheckpointOp>,
    pending_l2_demotes: Vec<StateL2DemoteOp>,
    pending_l2_promotes: Vec<StateL2PromoteOp>,
}

impl std::fmt::Debug for KvCacheManager {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("KvCacheManager")
            .field("allocator", &self.allocator)
            .field("gpu_radix_nodes", &self.radix.gpu_resident_count())
            .field("pool3_blocks", &self.pool3.block_count())
            .field("has_offload", &self.offload.is_some())
            .field("external_gpu_dma", &self.external_gpu_dma)
            .finish()
    }
}

/// Outcome of exporting GPU-resident KV blocks into Tier-2/Tier-3 offload.
#[derive(Debug, Default)]
pub struct ExportGpuBlocksReport {
    pub ops: Vec<KvBlockTransferOp>,
    pub failed_blocks: usize,
    pub first_error: Option<String>,
}

impl KvCacheManager {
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
            offload,
            state_tier: None,
            shared_pool3_hashes: None,
            shared_pool3_lru: std::collections::VecDeque::new(),
            shared_pool3_max_entries: DEFAULT_SHARED_POOL3_MAX_ENTRIES,
            p2p_pinned_pool3_slots: std::collections::HashMap::new(),
            metrics: None,
            prefix_hit_tokens: 0,
            prefix_query_tokens: 0,
            preemptions: 0,
            external_gpu_dma: false,
            evict_staging_buf: vec![0u8; staging_len],
            restore_staging_buf: vec![0u8; staging_len],
            pending_kv_transfers: Vec::new(),
            pending_pool3_ops: Vec::new(),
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
            offload,
            state_tier: None,
            shared_pool3_hashes: None,
            shared_pool3_lru: std::collections::VecDeque::new(),
            shared_pool3_max_entries: DEFAULT_SHARED_POOL3_MAX_ENTRIES,
            p2p_pinned_pool3_slots: std::collections::HashMap::new(),
            metrics: None,
            prefix_hit_tokens: 0,
            prefix_query_tokens: 0,
            preemptions: 0,
            external_gpu_dma: false,
            evict_staging_buf: vec![0u8; staging_len],
            restore_staging_buf: vec![0u8; staging_len],
            pending_kv_transfers: Vec::new(),
            pending_pool3_ops: Vec::new(),
            pending_l2_demotes: Vec::new(),
            pending_l2_promotes: Vec::new(),
        })
    }

    pub fn attach_metrics(&mut self, metrics: Arc<EngineMetrics>) {
        if let Some(ref tier) = self.state_tier {
            tier.sync_metrics(&metrics);
        }
        self.metrics = Some(metrics);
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
        let slot_bytes = layout
            .gdn_slot_bytes_per_rank
            .saturating_add(layout.ple_slot_bytes_per_rank)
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

    pub fn attach_shared_pool3_hashes(
        &mut self,
        hashes: Arc<parking_lot::Mutex<std::collections::HashSet<BlockHash>>>,
    ) {
        self.shared_pool3_hashes = Some(hashes);
    }

    /// Set the bounded capacity for `shared_pool3_hashes` LRU tracking.
    pub fn set_shared_pool3_max_entries(&mut self, max_entries: usize) {
        self.shared_pool3_max_entries = max_entries.max(1);
        if let Some(ref set) = self.shared_pool3_hashes {
            let mut guard = set.lock();
            while self.shared_pool3_lru.len() > self.shared_pool3_max_entries {
                if let Some(evicted) = self.shared_pool3_lru.pop_front() {
                    guard.remove(&evicted);
                }
            }
        }
    }

    /// Remove a stale or evicted hash from the shared Pool 3 ready set.
    pub fn invalidate_shared_pool3_hash(&mut self, hash: BlockHash) {
        if let Some(ref set) = self.shared_pool3_hashes {
            set.lock().remove(&hash);
        }
        self.shared_pool3_lru.retain(|&h| h != hash);
    }

    pub fn shared_pool3_ready(&self, hash: BlockHash) -> bool {
        self.shared_pool3_hashes
            .as_ref()
            .is_some_and(|set| set.lock().contains(&hash))
    }

    pub fn state_tier(&self) -> Option<&PremixStateTierManager> {
        self.state_tier.as_ref()
    }

    pub fn state_tier_mut(&mut self) -> Option<&mut PremixStateTierManager> {
        self.state_tier.as_mut()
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
        let mut combined_buf: Vec<i32>;
        let effective_protected: &[i32] = if self.p2p_pinned_pool3_slots.is_empty() {
            protected_slots
        } else {
            combined_buf = Vec::with_capacity(
                protected_slots.len() + self.p2p_pinned_pool3_slots.len(),
            );
            combined_buf.extend_from_slice(protected_slots);
            combined_buf.extend(self.p2p_pinned_pool3_slots.keys().copied());
            &combined_buf
        };
        if self
            .evict_one_pool3_checkpoint_excluding(effective_protected)
            .is_some()
        {
            return self.allocator.alloc_gdn_ckpt_slot();
        }
        if self
            .recycle_oldest_pool3_checkpoint(effective_protected)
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
        if let Some(ref set) = self.shared_pool3_hashes {
            let mut guard = set.lock();
            if guard.insert(block_hash) {
                self.shared_pool3_lru.push_back(block_hash);
                while self.shared_pool3_lru.len() > self.shared_pool3_max_entries {
                    if let Some(evicted) = self.shared_pool3_lru.pop_front() {
                        guard.remove(&evicted);
                    }
                }
            }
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
        let payload_bytes = if explicit_payload_bytes > 0 {
            explicit_payload_bytes
        } else {
            layout
                .gdn_slot_bytes_per_rank
                .saturating_add(layout.ple_slot_bytes_per_rank) as usize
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
        let spilled_to_disk = self
            .offload
            .as_ref()
            .is_some_and(|o| o.is_in_disk_tier(old_cpu_hash));
        if spilled_to_disk {
            // Keep Radix node marked offloaded so future revisits can promote it back from Tier-3 disk.
            self.radix.mark_cpu_offloaded(old_cpu_hash, true);
            self.remove_state_tier_entry_and_sync(old_cpu_hash);
            return;
        }
        self.radix.mark_cpu_offloaded(old_cpu_hash, false);
        // Always release any L2 slab slot bound to `old_cpu_hash` and keep `state_count == L1 + L2`.
        self.remove_state_tier_entry_and_sync(old_cpu_hash);
        // Only remove Pool 3 metadata when `old_cpu_hash` is NO LONGER GPU-resident;
        // if it was previously restored back to GPU, preserve its GPU `ckpt_slot` and only
        // clear `cpu_offloaded = false` so GPU `ckpt_slot` can NEVER leak!
        if self
            .radix
            .get(old_cpu_hash)
            .is_none_or(|n| n.block_id.is_none())
        {
            self.pool3.remove_block(old_cpu_hash);
            self.radix.prune_if_dead(old_cpu_hash);
        } else {
            self.pool3.clear_cpu_offloaded(old_cpu_hash);
        }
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

    /// Return contiguous GPU-resident `(block_hash, physical_block_id)` pairs plus the deepest
    /// bound Pool 3 checkpoint `(block_index, block_hash, ckpt_slot, token_offset)` along the
    /// matched prefix for direct GPU-to-GPU P2P transfer to a peer island.
    /// Pins returned KV blocks AND the returned Pool 3 checkpoint slot so neither can be
    /// evicted before `release_p2p_src_pins` runs.
    pub fn collect_gpu_prefix_blocks(
        &mut self,
        block_hashes: &[BlockHash],
    ) -> (Vec<(BlockHash, i32)>, Option<(usize, BlockHash, i32, u32)>) {
        if block_hashes.is_empty() {
            return (Vec::new(), None);
        }
        let m = self.radix.match_prefix(block_hashes);
        if !m.gpu_hashes.is_empty() {
            self.radix.pin_chain(&m.gpu_hashes);
        }
        let best_ckpt = match (m.best_checkpoint, m.best_checkpoint_hash) {
            (Some((idx, slot)), Some(h)) if slot >= 0 && idx < m.gpu_hashes.len() => {
                *self.p2p_pinned_pool3_slots.entry(slot).or_insert(0) += 1;
                let tok_off = self
                    .pool3
                    .get_block(h)
                    .map(|b| b.token_offset)
                    .unwrap_or(0);
                Some((idx, h, slot, tok_off))
            }
            _ => None,
        };
        let blocks = m.gpu_hashes.into_iter().zip(m.gpu_block_ids).collect();
        (blocks, best_ckpt)
    }

    /// Release KV block pins and optional Pool 3 checkpoint slot pin acquired by
    /// `collect_gpu_prefix_blocks` after P2P copy completes or aborts.
    pub fn release_p2p_src_pins(&mut self, hashes: &[BlockHash]) {
        if !hashes.is_empty() {
            self.radix.unpin_chain(hashes);
        }
    }

    /// Release a Pool 3 checkpoint slot pin acquired by `collect_gpu_prefix_blocks`.
    pub fn release_p2p_src_pool3_pin(&mut self, slot: Option<i32>) {
        if let Some(s) = slot {
            if let Some(cnt) = self.p2p_pinned_pool3_slots.get_mut(&s) {
                if *cnt <= 1 {
                    self.p2p_pinned_pool3_slots.remove(&s);
                } else {
                    *cnt -= 1;
                }
            }
        }
    }

    /// Reserve up to `count` already-free GPU KV blocks on this destination island for an
    /// incoming P2P prefix copy without evicting any live or cached blocks.
    pub fn reserve_free_blocks_for_p2p(&mut self, count: usize) -> Vec<i32> {
        let mut bids = Vec::with_capacity(count);
        for _ in 0..count {
            if self.allocator.free_kv_blocks() == 0 {
                break;
            }
            match self.allocator.alloc_kv_block() {
                Ok(bid) => bids.push(bid),
                Err(_) => break,
            }
        }
        bids
    }

    /// Release GPU KV blocks previously reserved for an aborted/failed P2P import.
    pub fn release_reserved_p2p_blocks(&mut self, bids: &[i32]) {
        for &bid in bids {
            if bid >= 0 {
                self.allocator.free_kv_block(bid);
            }
        }
    }

    /// Commit completed P2P-copied blocks into this island's Radix prefix cache so
    /// subsequent requests hit them directly in GPU VRAM.
    ///
    /// - Skips any hash already GPU-resident on this island (freeing the duplicate `new_bid`)
    ///   to prevent overwriting/leaking live blocks.
    /// - Immediately unpins newly registered blocks so they remain evictable under LRU.
    /// - Returns `true` if `pool3_ckpt_hash` is present and eligible to bind (i.e. newly
    ///   imported or its GPU-resident node does not yet carry a Pool 3 checkpoint slot).
    pub fn commit_p2p_imported_blocks(
        &mut self,
        entries: &[(BlockHash, i32)],
        pool3_ckpt_hash: Option<BlockHash>,
    ) -> bool {
        if entries.is_empty() {
            return false;
        }
        let mut new_hashes = Vec::with_capacity(entries.len());
        let mut new_bids = Vec::with_capacity(entries.len());
        for &(h, bid) in entries {
            if self
                .radix
                .get(h)
                .is_some_and(|node| node.block_id.is_some())
            {
                if bid >= 0 {
                    self.allocator.free_kv_block(bid);
                }
                continue;
            }
            new_hashes.push(h);
            new_bids.push(bid);
        }
        if !new_hashes.is_empty() {
            self.register_computed_blocks(&new_hashes, &new_bids, 0, 0.0, None);
            self.radix.unpin_chain(&new_hashes);
        }
        match pool3_ckpt_hash {
            None => false,
            Some(ch) => self
                .radix
                .get(ch)
                .is_some_and(|n| n.block_id.is_some() && n.checkpoint_slot.is_none()),
        }
    }

    /// Export already-computed GPU prefix blocks matching `block_hashes` into the shared
    /// Tier-2 CPU offload store without evicting or mutating GPU residency on this island.
    pub fn export_hot_prefix_to_offload(
        &mut self,
        block_hashes: &[BlockHash],
    ) -> Result<Vec<KvBlockTransferOp>> {
        if self.offload.is_none() || block_hashes.is_empty() {
            return Ok(Vec::new());
        }
        let m = self.radix.match_prefix(block_hashes);
        let mut ops = Vec::new();
        for (&hash, &gpu_block_id) in m.gpu_hashes.iter().zip(m.gpu_block_ids.iter()) {
            let already_committed = self
                .offload
                .as_ref()
                .is_some_and(|o| o.is_committed(hash));
            if already_committed {
                continue;
            }
            match self.save_gpu_block_to_offload(hash, gpu_block_id) {
                Ok(Some(evicted)) => self.handle_cpu_lru_evicted(evicted),
                Ok(None) => {}
                Err(err) => {
                    tracing::warn!(
                        hash,
                        gpu_block_id,
                        error = %err,
                        "export_hot_prefix_to_offload failed to save block; skipping"
                    );
                    continue;
                }
            }
            self.radix.mark_cpu_offloaded(hash, true);
            if let Some(op) = self.pending_kv_transfers.pop() {
                ops.push(op);
            }
        }
        Ok(ops)
    }

    /// Record a mid-prefix fork checkpoint marker in Tier-3 disk offload if configured.
    pub fn record_disk_checkpoint(&self, hash: BlockHash) {
        if let Some(ref offload) = self.offload {
            offload.record_disk_checkpoint(hash);
        }
    }

    /// Export all unspilled committed GPU-resident KV blocks (up to `max_blocks` when non-zero)
    /// into Tier-2 CPU offload without evicting them from GPU, and record active GPU-resident
    /// Pool 3 checkpoint hashes in Tier-3 disk so restart recovery recognizes them.
    pub fn export_all_gpu_blocks_to_offload(
        &mut self,
        max_blocks: usize,
    ) -> Result<ExportGpuBlocksReport> {
        let Some(ref offload) = self.offload else {
            return Ok(ExportGpuBlocksReport::default());
        };
        let ckpt_hashes = self.pool3.gpu_resident_block_hashes();
        for hash in ckpt_hashes {
            offload.record_disk_checkpoint(hash);
        }

        let mut hashes = self.radix.collect_gpu_resident_hashes();
        if max_blocks > 0 && hashes.len() > max_blocks {
            hashes.truncate(max_blocks);
        }
        if hashes.is_empty() {
            return Ok(ExportGpuBlocksReport::default());
        }

        let mut report = ExportGpuBlocksReport::default();
        for hash in hashes {
            let Some(gpu_block_id) = self.radix.get(hash).and_then(|n| n.block_id) else {
                continue;
            };
            if gpu_block_id < 0 {
                continue;
            }
            let already_committed = self
                .offload
                .as_ref()
                .is_some_and(|o| o.is_committed(hash));
            if already_committed {
                continue;
            }
            match self.save_gpu_block_to_offload(hash, gpu_block_id) {
                Ok(Some(evicted)) => self.handle_cpu_lru_evicted(evicted),
                Ok(None) => {}
                Err(err) => {
                    tracing::error!(
                        hash,
                        gpu_block_id,
                        error = %err,
                        "export_all_gpu_blocks_to_offload failed to save block"
                    );
                    report.failed_blocks += 1;
                    if report.first_error.is_none() {
                        report.first_error = Some(err.to_string());
                    }
                    continue;
                }
            }
            self.radix.mark_cpu_offloaded(hash, true);
            if let Some(op) = self.pending_kv_transfers.pop() {
                report.ops.push(op);
            }
        }
        Ok(report)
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
        } else if !has_offload {
            self.remove_state_tier_entry_and_sync(evicted.hash);
            self.pool3.remove_block(evicted.hash);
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
                } else {
                    self.remove_state_tier_entry_and_sync(item.hash);
                    self.pool3.remove_block(item.hash);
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
        let query_tokens = (block_hashes.len() as u64) * (self.logical_page_size() as u64);
        self.prefix_query_tokens += query_tokens;
        if let Some(ref m) = self.metrics {
            m.prefix_cache_queries_total
                .fetch_add(query_tokens, Ordering::Relaxed);
        }

        let m = self.radix.match_prefix(block_hashes);
        let enforce_ckpt = require_checkpoint && self.allocator.plan().pool3_ckpt_slots > 0;

        // Restart recovery fallback: when the in-memory Radix tree misses before the end of the
        // prompt, probe CPU+Tier-3 disk in a single batched prefix scan per tier.
        let mut disk_fallback_hashes: Vec<BlockHash> = Vec::new();
        if let Some(ref offload) = self.offload {
            let start = m.matched_gpu_blocks + m.matched_cpu_blocks;
            if start < block_hashes.len() {
                let n = offload.count_committed_prefix(&block_hashes[start..]);
                if n > 0 {
                    disk_fallback_hashes.extend_from_slice(&block_hashes[start..start + n]);
                }
            }
        }
        let mut effective_cpu_hashes = m.cpu_offload_hashes.clone();
        if !disk_fallback_hashes.is_empty() {
            effective_cpu_hashes.extend_from_slice(&disk_fallback_hashes);
        }

        let keep_limit = if enforce_ckpt {
            let mut deepest_ckpt: Option<usize> = m.best_checkpoint.map(|(i, _)| i);
            for (idx, &h) in m.gpu_hashes.iter().enumerate() {
                let l2_ready = self
                    .state_tier
                    .as_ref()
                    .is_some_and(|t| t.is_l2_ready(h));
                let disk_ckpt = self
                    .offload
                    .as_ref()
                    .is_some_and(|o| o.has_disk_checkpoint(h));
                if self.pool3.is_restorable_from_cpu(h)
                    || self.shared_pool3_ready(h)
                    || l2_ready
                    || disk_ckpt
                {
                    deepest_ckpt = Some(deepest_ckpt.map_or(idx, |prev| prev.max(idx)));
                }
            }
            for (offset, &h) in effective_cpu_hashes.iter().enumerate() {
                let l2_ready = self
                    .state_tier
                    .as_ref()
                    .is_some_and(|t| t.is_l2_ready(h));
                let disk_ckpt = self
                    .offload
                    .as_ref()
                    .is_some_and(|o| o.has_disk_checkpoint(h));
                if self.pool3.is_restorable_from_cpu(h)
                    || self.shared_pool3_ready(h)
                    || l2_ready
                    || disk_ckpt
                {
                    deepest_ckpt = Some(m.matched_gpu_blocks + offset);
                }
            }
            let Some(ckpt_idx) = deepest_ckpt else {
                return Ok(PrefixRestoreResult::default());
            };
            ckpt_idx + 1
        } else {
            m.matched_gpu_blocks + effective_cpu_hashes.len()
        };

        let gpu_keep = m.matched_gpu_blocks.min(keep_limit);
        let mut block_ids = m.gpu_block_ids[..gpu_keep].to_vec();
        let mut matched_hashes = m.gpu_hashes[..gpu_keep].to_vec();
        let gpu_hit_blocks = gpu_keep;
        let mut cpu_restored_blocks = 0usize;
        let mut restored_transfers = Vec::new();
        let mut best_checkpoint = m.best_checkpoint.filter(|&(idx, _)| idx < gpu_keep);
        let mut best_checkpoint_hash = best_checkpoint.map(|(idx, _)| matched_hashes[idx]);

        // Pin GPU-resident hits immediately so restoring CPU suffix cannot evict our own prefix!
        self.radix.pin_chain(&matched_hashes);

        let cpu_keep = keep_limit
            .saturating_sub(gpu_keep)
            .min(effective_cpu_hashes.len());
        if cpu_keep > 0 && self.offload.is_some() {
            let page_bytes = self.allocator.decoupled_page_bytes();
            let cpu_candidates = &effective_cpu_hashes[..cpu_keep];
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
                let mut pinned_cpu_hashes: Vec<BlockHash> =
                    Vec::with_capacity(cpu_candidates.len());
                for &cpu_hash in cpu_candidates {
                    if self.allocator.free_kv_blocks() == 0
                        && self.radix.evictable_gpu_block_count() == 0
                    {
                        break;
                    }
                    let (pinned_ok, evicted_opt) = self
                        .offload
                        .as_ref()
                        .map(|o| {
                            if o.is_committed(cpu_hash) {
                                o.touch_and_pin_with_evicted(cpu_hash)
                            } else {
                                (false, None)
                            }
                        })
                        .unwrap_or((false, None));
                    if let Some(evicted) = evicted_opt {
                        self.handle_cpu_lru_evicted(evicted);
                    }
                    if !pinned_ok {
                        self.radix.mark_cpu_offloaded(cpu_hash, false);
                        self.pool3.clear_cpu_offloaded(cpu_hash);
                        break;
                    }
                    pinned_cpu_hashes.push(cpu_hash);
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

                let (batch_res, disk_evicted) = if !restore_items.is_empty() {
                    // Single Event-gated H2D restore on `dma_stream` for the entire batch!
                    let res = {
                        let Some(ref offload) = self.offload else {
                            for &(_, bid) in &staged_targets {
                                self.allocator.free_kv_block(bid);
                            }
                            return Ok(PrefixRestoreResult::default());
                        };
                        // SAFETY: All `slice` pointers are bounds-checked in `kv_block_device_ptrs`
                        // and owned exclusively by `staged_targets`.
                        unsafe { offload.restore_blocks_batch_with_evicted(&restore_items) }
                    };
                    if let Some(ref offload) = self.offload {
                        for h in pinned_cpu_hashes {
                            offload.unpin_slot(h);
                        }
                    }
                    match res {
                        Ok((b, evicted)) => (Some(b), evicted),
                        Err(e) => {
                            for &(_, bid) in &staged_targets {
                                self.allocator.free_kv_block(bid);
                            }
                            return Err(e);
                        }
                    }
                } else {
                    if let Some(ref offload) = self.offload {
                        for h in pinned_cpu_hashes {
                            offload.unpin_slot(h);
                        }
                    }
                    (None, Vec::new())
                };
                for ev in disk_evicted {
                    self.handle_cpu_lru_evicted(ev);
                }

                if let Some(batch_res) = batch_res {
                    let mut stopped = false;
                    for ((cpu_hash, new_bid), sref_opt) in
                        staged_targets.into_iter().zip(batch_res.restored.into_iter())
                    {
                        let Some(slot_ref) = sref_opt else {
                            self.allocator.free_kv_block(new_bid);
                            if !stopped {
                                self.radix.mark_cpu_offloaded(cpu_hash, false);
                                self.pool3.clear_cpu_offloaded(cpu_hash);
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
                        let cost = self
                            .radix
                            .compute_block_recompute_cost(blk_idx, self.logical_page_size() as usize);
                        self.radix.insert_or_touch(
                            parent,
                            cpu_hash,
                            new_bid,
                            cost,
                            existing_gpu_ckpt_slot,
                        );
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
                let (present, evicted_opt) = self
                    .offload
                    .as_ref()
                    .map(|o| o.touch_with_evicted(cpu_hash))
                    .unwrap_or((false, None));
                if let Some(evicted) = evicted_opt {
                    self.handle_cpu_lru_evicted(evicted);
                }
                if !present {
                    self.radix.mark_cpu_offloaded(cpu_hash, false);
                    self.pool3.clear_cpu_offloaded(cpu_hash);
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
                    let (sref_opt, evicted_opt) = self
                        .offload
                        .as_ref()
                        .map(|o| o.slot_ref_with_evicted(cpu_hash))
                        .unwrap_or((None, None));
                    if let Some(evicted) = evicted_opt {
                        self.handle_cpu_lru_evicted(evicted);
                    }
                    let Some(sref) = sref_opt else {
                        self.allocator.free_kv_block(bid);
                        self.radix.mark_cpu_offloaded(cpu_hash, false);
                        self.pool3.clear_cpu_offloaded(cpu_hash);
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
                        let (sref_opt, evicted_opt) = {
                            let Some(ref offload) = self.offload else {
                                break;
                            };
                            offload.stage_block_bytes_for_restore_with_evicted(
                                cpu_hash,
                                &mut self.restore_staging_buf[..page_bytes],
                            )?
                        };
                        if let Some(evicted) = evicted_opt {
                            self.handle_cpu_lru_evicted(evicted);
                        }
                        let Some(sref) = sref_opt else {
                            self.radix.mark_cpu_offloaded(cpu_hash, false);
                            self.pool3.clear_cpu_offloaded(cpu_hash);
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
                        let (sref_opt, evicted_opt) = {
                            let Some(ref offload) = self.offload else {
                                self.allocator.free_kv_block(bid);
                                break;
                            };
                            // SAFETY: `slice` pointers and byte lengths are bounds-checked in `kv_block_device_ptrs`.
                            unsafe {
                                offload.restore_block_to_gpu_segments_async_with_evicted(
                                    cpu_hash,
                                    slice.main_ptr,
                                    slice.main_bytes,
                                    slice.indexer_ptr,
                                    slice.indexer_bytes,
                                )?
                            }
                        };
                        if let Some(evicted) = evicted_opt {
                            self.handle_cpu_lru_evicted(evicted);
                        }
                        let Some(sref) = sref_opt else {
                            self.allocator.free_kv_block(bid);
                            self.radix.mark_cpu_offloaded(cpu_hash, false);
                            self.pool3.clear_cpu_offloaded(cpu_hash);
                            break;
                        };
                        (bid, sref, true)
                    }
                } else {
                    if self.restore_staging_buf.len() < page_bytes {
                        self.restore_staging_buf.resize(page_bytes, 0);
                    }
                    let (sref_opt, evicted_opt) = {
                        let Some(ref offload) = self.offload else {
                            break;
                        };
                        offload.stage_block_bytes_for_restore_with_evicted(
                            cpu_hash,
                            &mut self.restore_staging_buf[..page_bytes],
                        )?
                    };
                    if let Some(evicted) = evicted_opt {
                        self.handle_cpu_lru_evicted(evicted);
                    }
                    let Some(sref) = sref_opt else {
                        self.radix.mark_cpu_offloaded(cpu_hash, false);
                        self.pool3.clear_cpu_offloaded(cpu_hash);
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
                let cost = self
                    .radix
                    .compute_block_recompute_cost(blk_idx, self.logical_page_size() as usize);
                self.radix
                    .insert_or_touch(parent, cpu_hash, new_bid, cost, existing_gpu_ckpt_slot);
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
        if matched_hashes.len() > min_host_ckpt_idx {
            let mut target_host_ckpt = None;
            for idx in (min_host_ckpt_idx..matched_hashes.len()).rev() {
                let h = matched_hashes[idx];
                let disk_ckpt = self
                    .offload
                    .as_ref()
                    .is_some_and(|o| o.has_disk_checkpoint(h));
                if let Some(b) = self.pool3.get_block(h) {
                    let l2_ready = self
                        .state_tier
                        .as_ref()
                        .is_some_and(|t| t.is_l2_ready(h));
                    if (!b.gpu_resident || b.ckpt_slot < 0)
                        && (self.pool3.has_host_payload(h) || l2_ready || disk_ckpt)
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
                } else if disk_ckpt {
                    let tok_off = ((idx + 1) as u32).saturating_mul(self.logical_page_size());
                    let gdn_layers = (0..self.allocator.plan().layout.num_gdn_layers).collect();
                    let ple_layers = (0..self.allocator.plan().layout.num_ple_layers).collect();
                    target_host_ckpt = Some((idx, h, tok_off, gdn_layers, ple_layers));
                    break;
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

        // If strict checkpoint alignment is enabled and CPU restore stopped short of the checkpoint,
        // trim back to the deepest restored checkpoint and unpin any unused trailing blocks.
        if enforce_ckpt {
            let valid_len = best_checkpoint.map_or(0, |(idx, _)| idx + 1);
            if valid_len < matched_hashes.len() {
                self.radix.unpin_chain(&matched_hashes[valid_len..]);
                matched_hashes.truncate(valid_len);
                block_ids.truncate(valid_len);
                cpu_restored_blocks = valid_len.saturating_sub(gpu_hit_blocks);
            }
        }

        let effective_gpu_hits = gpu_hit_blocks.min(block_ids.len());
        let hit_tokens = (block_ids.len() as u64) * (self.logical_page_size() as u64);
        self.prefix_hit_tokens += hit_tokens;
        if let Some(ref metrics) = self.metrics {
            metrics
                .prefix_cache_hits_total
                .fetch_add(hit_tokens, Ordering::Relaxed);
        }
        self.sync_l2_metrics();

        Ok(PrefixRestoreResult {
            block_ids,
            matched_hashes,
            gpu_hit_blocks: effective_gpu_hits,
            cpu_restored_blocks,
            best_checkpoint,
            best_checkpoint_hash,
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
            let ckpt = checkpoint.and_then(|(idx, slot)| if idx == i { Some(slot) } else { None });
            let cost = recompute_cost_base * self.radix.compute_block_recompute_cost(i, page_size);
            self.radix
                .insert_or_touch(parent, all_block_hashes[i], all_block_ids[i], cost, ckpt);
            let _ = self.radix.set_node_turn_epoch(all_block_hashes[i], turn_epoch);
            self.radix.pin_chain(&[all_block_hashes[i]]);
        }
    }

    /// Unpin a sequence's full blocks (leaving them cached in the Radix trie for future reuse)
    /// and free any trailing partial uncached GPU blocks.
    pub fn release_sequence_blocks(
        &mut self,
        cached_hashes: &[BlockHash],
        all_block_ids: &[i32],
    ) {
        self.radix.unpin_chain(cached_hashes);
        // Any block beyond `cached_hashes.len()` is a partial tail block not in the Radix trie.
        for &bid in all_block_ids.iter().skip(cached_hashes.len()) {
            self.allocator.free_kv_block(bid);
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
                } else if !has_offload {
                    self.pool3.remove_block(h);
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

    fn make_test_manager(kv_blocks: u64, pool3_slots: u32) -> KvCacheManager {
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
            layout.gdn_slot_bytes_per_rank
                + layout.ple_slot_bytes_per_rank
                + layout.decoupled_page_bytes * kv_blocks,
            DEFAULT_PAGE_SIZE,
        )
        .unwrap();
        plan.pool1_blocks = kv_blocks;
        plan.pool3_ckpt_slots = pool3_slots;
        let mut mgr = KvCacheManager::new(plan, None);
        mgr.set_leaf_idle_seconds(None);
        mgr
    }

    #[test]
    fn collect_gpu_prefix_blocks_ignores_cpu_only_checkpoint() {
        let mut mgr = make_test_manager(2, 2);
        let ps = mgr.logical_page_size();
        let h1 = compute_block_hashes(&(1..=ps).collect::<Vec<u32>>(), ps, &[])[0];
        let h2 = compute_block_hashes(&(100..100 + ps).collect::<Vec<u32>>(), ps, &[])[0];
        let b1 = mgr.allocate_block_with_eviction().unwrap();
        let b2 = mgr.allocate_block_with_eviction().unwrap();
        mgr.register_computed_blocks(&[h1, h2], &[b1, b2], 0, 1.0, None);
        let c2 = mgr.reserve_pool3_ckpt_slot().unwrap();
        mgr.commit_planned_pool3_checkpoint(h2, c2, ps * 2, 1);
        mgr.release_sequence_blocks(&[h1, h2], &[b1, b2]);

        // Evict h2 (the leaf) to CPU so h1 remains on GPU while h2's checkpoint is CPU-only.
        let _ = mgr.evict_one_gpu_block_to_cpu().unwrap();
        let (gpu_blocks, best_ckpt) = mgr.collect_gpu_prefix_blocks(&[h1, h2]);
        assert_eq!(gpu_blocks.len(), 1);
        assert_eq!(gpu_blocks[0].0, h1);
        assert!(
            best_ckpt.is_none(),
            "collect_gpu_prefix_blocks must ignore checkpoints beyond gpu_hashes.len()"
        );
        mgr.release_p2p_src_pins(&[h1]);
    }

    #[test]
    fn export_hot_prefix_to_offload_skips_errors_without_wrong_pop() {
        let mut mgr = make_test_manager(2, 2);
        let ps = mgr.logical_page_size();
        let h1 = compute_block_hashes(&(1..=ps).collect::<Vec<u32>>(), ps, &[])[0];
        let h2 = compute_block_hashes(&(100..100 + ps).collect::<Vec<u32>>(), ps, &[])[0];
        let b1 = mgr.allocate_block_with_eviction().unwrap();
        let b2 = mgr.allocate_block_with_eviction().unwrap();
        mgr.register_computed_blocks(&[h1, h2], &[b1, b2], 0, 1.0, None);

        // Attach a CPU offload store whose slot_bytes is too small to hold a page so saving fails.
        let tiny_offload = Arc::new(CpuKvOffloadStore::new_mock_cpu(16, 16).unwrap());
        mgr.offload = Some(tiny_offload);
        // Push a sentinel transfer op that MUST NOT be popped when save fails.
        mgr.pending_kv_transfers.push(KvBlockTransferOp {
            direction: KvTransferDirection::GpuToCpu,
            block_hash: 999,
            gpu_block_id: 0,
            cpu_slot_idx: 0,
            host_ptr_addr: 0,
            byte_len: 0,
            stream_idx: 0,
            data_copied: false,
        });

        let ops = mgr.export_hot_prefix_to_offload(&[h1, h2]).unwrap();
        assert!(ops.is_empty(), "failed exports must not return sentinel ops");
        assert_eq!(
            mgr.pending_kv_transfers.len(),
            1,
            "sentinel pending_kv_transfers entry must remain untouched"
        );
        assert_eq!(mgr.pending_kv_transfers[0].block_hash, 999);
        assert!(!mgr.radix().get(h1).unwrap().in_cpu_offload);
        assert!(!mgr.radix().get(h2).unwrap().in_cpu_offload);
    }

    #[test]
    fn restart_recovery_recognizes_disk_checkpoint_and_prefix() {
        use crate::disk_offload::DiskKvOffloadStore;
        use std::time::{SystemTime, UNIX_EPOCH};

        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("sm75-kv-restart-ckpt-{nanos}"));

        let mut cfg_mgr = make_test_manager(4, 2);
        let ps = cfg_mgr.logical_page_size();
        let page_bytes = cfg_mgr.allocator().decoupled_page_bytes();
        let h1 = compute_block_hashes(&(1..=ps).collect::<Vec<u32>>(), ps, &[])[0];
        let h2 = compute_block_hashes(&(100..100 + ps).collect::<Vec<u32>>(), ps, &[])[0];

        let aligned_slot = (page_bytes + 4095) & !4095;
        let disk = Arc::new(
            DiskKvOffloadStore::open_persistent(&dir, (aligned_slot * 4) as u64, page_bytes, 0xABCD)
                .unwrap(),
        );
        let payload1 = vec![0xA1u8; page_bytes];
        let payload2 = vec![0xB2u8; page_bytes];
        assert!(disk.enqueue_save(h1, payload1));
        assert!(disk.enqueue_save(h2, payload2));
        disk.save_checkpoint(h2, b"persisted-gdn-ckpt-h2").unwrap();
        disk.flush().unwrap();
        assert!(disk.contains(h1));
        assert!(disk.contains(h2));
        assert!(disk.contains_checkpoint(h2));

        let offload = CpuKvOffloadStore::new_mock_cpu(page_bytes * 2, page_bytes)
            .unwrap()
            .with_disk_tier(Arc::clone(&disk));
        cfg_mgr.offload = Some(Arc::new(offload));
        assert_eq!(
            cfg_mgr
                .offload
                .as_ref()
                .unwrap()
                .count_committed_prefix(&[h1, h2]),
            2
        );
        assert!(cfg_mgr.offload.as_ref().unwrap().has_disk_checkpoint(h2));

        // Fresh Radix tree misses completely, so recovery must probe `count_committed_prefix`
        // and include `has_disk_checkpoint(h2)` in `deepest_ckpt`.
        let restored = cfg_mgr
            .match_and_restore_prefix_aligned(&[h1, h2], true)
            .unwrap();
        assert_eq!(restored.matched_hashes, vec![h1, h2]);
        assert_eq!(restored.cpu_restored_blocks, 2);

        drop(cfg_mgr);
        drop(disk);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn batch_restore_pins_cpu_slots_under_gpu_eviction_pressure() {
        let mut mgr = make_test_manager(2, 2);
        let ps = mgr.logical_page_size();
        let page_bytes = mgr.allocator().decoupled_page_bytes();
        let h1 = compute_block_hashes(&(1..=ps).collect::<Vec<u32>>(), ps, &[])[0];
        let h2 = compute_block_hashes(&(100..100 + ps).collect::<Vec<u32>>(), ps, &[])[0];

        let offload = Arc::new(CpuKvOffloadStore::new_mock_cpu(page_bytes * 2, page_bytes).unwrap());
        offload.save_block_bytes(h1, &vec![0x11u8; page_bytes]).unwrap();
        offload.save_block_bytes(h2, &vec![0x22u8; page_bytes]).unwrap();

        // Acquire pin on h1 & h2 as batch restore does, then verify `evict_one_gpu_block_to_cpu`
        // cannot evict pinned slots from the 2-slot CPU store.
        let (ok1, _) = offload.touch_and_pin_with_evicted(h1);
        let (ok2, _) = offload.touch_and_pin_with_evicted(h2);
        assert!(ok1 && ok2);
        let err = offload.save_block_bytes(9999, &vec![0x33u8; page_bytes]);
        assert!(
            err.is_err(),
            "pinned CPU slots must not be evicted while batch restore allocates GPU blocks"
        );
        offload.unpin_slot(h1);
        offload.unpin_slot(h2);
        // Once unpinned, eviction succeeds cleanly.
        assert_eq!(
            offload.save_block_bytes(9999, &vec![0x33u8; page_bytes]).unwrap(),
            Some(h1)
        );
        mgr.offload = Some(offload);
    }

    #[test]
    fn export_all_gpu_blocks_to_offload_exports_branching_tree_and_records_pool3_ckpt() {
        let mut mgr = make_test_manager(8, 2);
        let ps = mgr.logical_page_size();
        let page_bytes = mgr.allocator().decoupled_page_bytes();
        let dir = std::env::temp_dir().join(format!(
            "sm75-export-all-gpu-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        let aligned_slot = ((page_bytes + 4095) / 4096) * 4096;
        let disk = Arc::new(
            crate::disk_offload::DiskKvOffloadStore::open_persistent(
                &dir,
                (aligned_slot * 8) as u64,
                page_bytes,
                0xCAFE,
            )
            .unwrap(),
        );
        let offload = Arc::new(
            CpuKvOffloadStore::new_mock_cpu(page_bytes * 8, page_bytes)
                .unwrap()
                .with_disk_tier(Arc::clone(&disk)),
        );
        mgr.offload = Some(Arc::clone(&offload));

        // Build a branching radix tree: h_root -> {h_a, h_b}.
        let h_root = compute_block_hashes(&(1..=ps).collect::<Vec<u32>>(), ps, &[])[0];
        let h_a = compute_block_hashes(&(100..100 + ps).collect::<Vec<u32>>(), ps, &[])[0];
        let h_b = compute_block_hashes(&(200..200 + ps).collect::<Vec<u32>>(), ps, &[])[0];
        let bid_root = mgr.allocator_mut().alloc_kv_block().unwrap();
        let bid_a = mgr.allocator_mut().alloc_kv_block().unwrap();
        let bid_b = mgr.allocator_mut().alloc_kv_block().unwrap();
        mgr.radix_mut()
            .insert_or_touch(None, h_root, bid_root, 1.0, None);
        mgr.radix_mut()
            .insert_or_touch(Some(h_root), h_a, bid_a, 1.0, None);
        mgr.radix_mut()
            .insert_or_touch(Some(h_root), h_b, bid_b, 1.0, None);

        // Attach a GPU-resident Pool 3 checkpoint on h_a.
        let ckpt_slot = mgr.reserve_pool3_ckpt_slot().unwrap();
        mgr.commit_planned_pool3_checkpoint(h_a, ckpt_slot, ps * 2, 1);

        // Collect order must keep h_root before both children.
        let collected = mgr.radix().collect_gpu_resident_hashes();
        assert_eq!(collected.len(), 3);
        assert_eq!(collected[0], h_root);
        assert!(collected[1..].contains(&h_a));
        assert!(collected[1..].contains(&h_b));

        let report = mgr.export_all_gpu_blocks_to_offload(0).unwrap();
        assert_eq!(report.failed_blocks, 0);
        assert!(report.first_error.is_none());
        assert_eq!(report.ops.len(), 3);
        for h in [h_root, h_a, h_b] {
            let node = mgr.radix().get(h).unwrap();
            assert!(node.in_cpu_offload, "block {h} must be marked cpu-offloaded");
            assert!(offload.is_committed(h), "block {h} must be committed in offload");
        }
        assert!(disk.contains_checkpoint(h_a));
        assert!(!disk.contains_checkpoint(h_b));

        // Second export with all blocks already offloaded is a no-op.
        let report_again = mgr.export_all_gpu_blocks_to_offload(0).unwrap();
        assert_eq!(report_again.failed_blocks, 0);
        assert!(report_again.ops.is_empty());

        drop(mgr);
        drop(offload);
        drop(disk);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn export_all_gpu_blocks_to_offload_reports_block_failures() {
        let mut mgr = make_test_manager(4, 2);
        let ps = mgr.logical_page_size();
        let page_bytes = mgr.allocator().decoupled_page_bytes();
        // Zero-capacity offload store forces reserve_slot / save errors.
        let offload = Arc::new(CpuKvOffloadStore::new_mock_cpu(page_bytes, page_bytes).unwrap());
        mgr.offload = Some(Arc::clone(&offload));

        let h1 = compute_block_hashes(&(1..=ps).collect::<Vec<u32>>(), ps, &[])[0];
        let bid1 = mgr.allocator_mut().alloc_kv_block().unwrap();
        mgr.radix_mut().insert_or_touch(None, h1, bid1, 1.0, None);
        // Pin an entry in the single offload slot so exporting h1 fails with capacity error.
        let h_pin = 0xDEAD_BEEFu64;
        offload.reserve_slot(h_pin, page_bytes).unwrap();

        let report = mgr.export_all_gpu_blocks_to_offload(0).unwrap();
        assert_eq!(report.failed_blocks, 1);
        assert!(report.first_error.is_some());
        assert!(report.ops.is_empty());
    }
}
