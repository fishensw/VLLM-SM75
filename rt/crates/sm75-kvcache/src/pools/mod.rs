//! Four decoupled typed GPU KV pools (`DecoupledKvAllocator`) and Pool 3 Atomic Hybrid State
//! Checkpoint Store (`Pool3CheckpointStore`):
//! - Pool 1 (`MainAttention`): QSA 10L or Full 16L pages (FP16 / FP8 / NVFP4 144B)
//! - Pool 2 (`QsaIndexer`): QSA MQA Indexer K pages (`16 KiB/page` unpadded!)
//! - Pool 3 (`GdnRecurrent`): fixed per-seq + atomic `(block_hash, layer_idx)` checkpoint slots
//!   (30L or 48L GDN FP16 conv + FP32 SSM + PLE dilated conv)
//! - Pool 4 (`AuxStateAndDraft`): PLE dilated conv slots + DFlash2/DSpark draft KV ring

use crate::capacity::KvCapacityPlan;
use sm75_core::{KvPoolKind, Result, Sm75Error};
use sm75_cuda::{CudaRuntime, CudaStream, DeviceBuffer};
use std::collections::VecDeque;
use std::ffi::c_void;
use std::sync::Arc;

/// Logical KV block identifier inside `DecoupledKvAllocator`.
pub type BlockId = i32;

/// Device pointers for one logical KV block across Pool 1 (`MainAttention`) and optional Pool 2 (`QsaIndexer`).
#[derive(Debug, Clone, Copy)]
pub struct KvBlockDeviceSlice {
    pub block_id: BlockId,
    pub main_ptr: *mut c_void,
    pub main_bytes: usize,
    pub indexer_ptr: Option<*mut c_void>,
    pub indexer_bytes: usize,
}

struct PoolGpuBacking {
    runtime: Arc<CudaRuntime>,
    transfer_stream: CudaStream,
    pool1a_swa_ring: Option<DeviceBuffer>,
    pool1_main: DeviceBuffer,
    pool2_indexer: Option<DeviceBuffer>,
    pool3_gdn: Option<DeviceBuffer>,
    pool4_aux: Option<DeviceBuffer>,
}

/// Manages allocation and raw GPU backing for all 4 decoupled typed KV pools (+ optional Pool 1A SWA ring).
pub struct DecoupledKvAllocator {
    plan: KvCapacityPlan,
    free_kv_blocks: VecDeque<BlockId>,
    in_use_kv: Vec<bool>,
    retired_kv_blocks: VecDeque<(u64, BlockId)>,
    retired_kv_flags: Vec<bool>,
    free_swa_ring_slots: VecDeque<i32>,
    swa_ring_pos: Vec<u64>,
    swa_ring_in_use: Vec<bool>,
    free_gdn_seq_slots: VecDeque<i32>,
    free_gdn_ckpt_slots: VecDeque<i32>,
    free_ple_slots: VecDeque<i32>,
    used_kv_blocks: u64,
    backing: Option<PoolGpuBacking>,
}

impl std::fmt::Debug for DecoupledKvAllocator {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DecoupledKvAllocator")
            .field("total_kv_blocks", &self.plan.pool1_blocks)
            .field("used_kv_blocks", &self.used_kv_blocks)
            .field("free_swa_ring_slots", &self.free_swa_ring_slots.len())
            .field("free_gdn_seq_slots", &self.free_gdn_seq_slots.len())
            .field("free_gdn_ckpt_slots", &self.free_gdn_ckpt_slots.len())
            .field("has_gpu_backing", &self.backing.is_some())
            .finish()
    }
}

impl DecoupledKvAllocator {
    /// Construct a metadata-only decoupled 4-pool allocator (instantaneous; suitable for
    /// capacity verification, scheduler unit tests, or before GPU tensor allocation).
    pub fn new(plan: KvCapacityPlan) -> Self {
        let total_blocks = plan.pool1_blocks as usize;
        let swa_slots = plan.pool1a_swa_seq_slots as usize;
        let free_kv_blocks: VecDeque<i32> = (0..total_blocks as i32).collect();
        let free_swa_ring_slots: VecDeque<i32> = (0..swa_slots as i32).collect();
        let free_gdn_seq_slots: VecDeque<i32> = (0..plan.pool3_seq_slots as i32).collect();
        let free_gdn_ckpt_slots: VecDeque<i32> = (0..plan.pool3_ckpt_slots as i32).collect();
        let free_ple_slots: VecDeque<i32> = (0..plan.pool4_ple_slots as i32).collect();

        Self {
            plan,
            free_kv_blocks,
            in_use_kv: vec![false; total_blocks],
            retired_kv_blocks: VecDeque::new(),
            retired_kv_flags: vec![false; total_blocks],
            free_swa_ring_slots,
            swa_ring_pos: vec![0u64; swa_slots],
            swa_ring_in_use: vec![false; swa_slots],
            free_gdn_seq_slots,
            free_gdn_ckpt_slots,
            free_ple_slots,
            used_kv_blocks: 0,
            backing: None,
        }
    }

    /// Construct the decoupled 4-pool allocator AND allocate contiguous per-pool GPU `DeviceBuffer`s.
    pub fn new_with_gpu_backing(
        runtime: &Arc<CudaRuntime>,
        plan: KvCapacityPlan,
    ) -> Result<Self> {
        let transfer_stream = runtime.create_stream()?;
        let pool1a_swa_ring = if plan.pool1a_swa_bytes_per_rank > 0 {
            Some(runtime.alloc_device(plan.pool1a_swa_bytes_per_rank as usize)?)
        } else {
            None
        };
        let pool1_main = runtime.alloc_device(plan.pool1_bytes_per_rank as usize)?;
        let pool2_indexer = if plan.pool2_bytes_per_rank > 0 {
            Some(runtime.alloc_device(plan.pool2_bytes_per_rank as usize)?)
        } else {
            None
        };
        let pool3_gdn = if plan.pool3_bytes_per_rank > 0 {
            Some(runtime.alloc_device(plan.pool3_bytes_per_rank as usize)?)
        } else {
            None
        };
        let pool4_aux = if plan.pool4_bytes_per_rank > 0 {
            Some(runtime.alloc_device(plan.pool4_bytes_per_rank as usize)?)
        } else {
            None
        };

        let mut alloc = Self::new(plan);
        alloc.backing = Some(PoolGpuBacking {
            runtime: Arc::clone(runtime),
            transfer_stream,
            pool1a_swa_ring,
            pool1_main,
            pool2_indexer,
            pool3_gdn,
            pool4_aux,
        });
        Ok(alloc)
    }

    pub fn plan(&self) -> &KvCapacityPlan {
        &self.plan
    }

    pub fn page_size(&self) -> u32 {
        self.plan.page_size
    }

    /// Physical per-rank KV page size (e.g. `16` tokens/rank-page).
    pub fn physical_page_size(&self) -> u32 {
        self.plan.page_size
    }

    /// Logical KV block span in sequence tokens (`page_size * dcp_size.max(1)`):
    /// `16` (DCP=1), `32` (DCP=2), `64` (DCP=4), matching `capacity.rs` and GPU `compute_dcp_slot`.
    pub fn logical_page_size(&self) -> u32 {
        self.plan.page_size.saturating_mul(self.plan.dcp_size.max(1))
    }

    pub fn total_kv_blocks(&self) -> u64 {
        self.plan.pool1_blocks
    }

    pub fn used_kv_blocks(&self) -> u64 {
        self.used_kv_blocks
    }

    pub fn free_kv_blocks(&self) -> u64 {
        self.free_kv_blocks.len() as u64
    }

    pub fn decoupled_page_bytes(&self) -> usize {
        self.plan.layout.decoupled_page_bytes as usize
    }

    pub fn has_gpu_backing(&self) -> bool {
        self.backing.is_some()
    }

    /// Raw GPU base pointer for one of the decoupled typed pools (including Pool 1A `SwaRing`).
    pub fn pool_device_ptr(&self, kind: KvPoolKind) -> Option<*mut c_void> {
        let b = self.backing.as_ref()?;
        match kind {
            KvPoolKind::MainAttention => Some(b.pool1_main.raw_mut_ptr()),
            KvPoolKind::QsaIndexer => b.pool2_indexer.as_ref().map(|buf| buf.raw_mut_ptr()),
            KvPoolKind::GdnRecurrent => b.pool3_gdn.as_ref().map(|buf| buf.raw_mut_ptr()),
            KvPoolKind::AuxStateAndDraft => b.pool4_aux.as_ref().map(|buf| buf.raw_mut_ptr()),
            KvPoolKind::SwaRing => b.pool1a_swa_ring.as_ref().map(|buf| buf.raw_mut_ptr()),
        }
    }

    /// Return exact per-block GPU device pointers for Pool 1 + optional Pool 2 (zero-copy DMA).
    pub fn kv_block_device_ptrs(&self, block_id: i32) -> Result<Option<KvBlockDeviceSlice>> {
        if block_id < 0 || (block_id as usize) >= self.in_use_kv.len() {
            return Err(Sm75Error::InvalidConfig(format!(
                "invalid block_id={block_id}"
            )));
        }
        let Some(ref backing) = self.backing else {
            return Ok(None);
        };
        let b_idx = block_id as usize;
        let main_len = self.plan.layout.main_all_layers_page_bytes as usize;
        let idx_len = self.plan.layout.indexer_all_layers_page_bytes as usize;
        let m_off = b_idx * main_len;
        if m_off + main_len > backing.pool1_main.len() {
            return Err(Sm75Error::InvalidConfig(format!(
                "block_id={block_id} main offset overflow ({} > {})",
                m_off + main_len,
                backing.pool1_main.len()
            )));
        }
        // SAFETY: Bounds checked above against `pool1_main.len()`.
        let main_ptr = unsafe { (backing.pool1_main.raw_mut_ptr() as *mut u8).add(m_off) as *mut c_void };
        let indexer_ptr = if let Some(ref p2) = backing.pool2_indexer {
            if idx_len > 0 {
                let i_off = b_idx * idx_len;
                if i_off + idx_len > p2.len() {
                    return Err(Sm75Error::InvalidConfig(format!(
                        "block_id={block_id} indexer offset overflow ({} > {})",
                        i_off + idx_len,
                        p2.len()
                    )));
                }
                // SAFETY: Bounds checked above against `p2.len()`.
                Some(unsafe { (p2.raw_mut_ptr() as *mut u8).add(i_off) as *mut c_void })
            } else {
                None
            }
        } else {
            None
        };
        Ok(Some(KvBlockDeviceSlice {
            block_id,
            main_ptr,
            main_bytes: main_len,
            indexer_ptr,
            indexer_bytes: if indexer_ptr.is_some() { idx_len } else { 0 },
        }))
    }

    /// Allocate one synchronized logical block index (owning 1 page in Pool 1 and, if QSA, 1 page in Pool 2).
    pub fn alloc_kv_block(&mut self) -> Result<i32> {
        let block_id = self.free_kv_blocks.pop_front().ok_or_else(|| {
            Sm75Error::OutOfKvBlocks(format!(
                "Pool1/Pool2 exhausted ({}/{} blocks in use)",
                self.used_kv_blocks, self.plan.pool1_blocks
            ))
        })?;
        self.in_use_kv[block_id as usize] = true;
        self.used_kv_blocks += 1;
        Ok(block_id)
    }

    /// Free a logical KV block back to Pool 1 + Pool 2.
    /// Blocks currently waiting in the deferred retire queue cannot be double-freed.
    pub fn free_kv_block(&mut self, block_id: BlockId) {
        if block_id < 0 {
            return;
        }
        let idx = block_id as usize;
        if idx < self.in_use_kv.len() && self.in_use_kv[idx] && !self.retired_kv_flags[idx] {
            self.in_use_kv[idx] = false;
            self.used_kv_blocks = self.used_kv_blocks.saturating_sub(1);
            self.free_kv_blocks.push_back(block_id);
        }
    }

    /// Defer recycling of `block_id` until async compute/DMA reaches `retire_epoch`.
    /// Prevents reallocating GPU blocks while DMA/CUDA Graph work is still in flight
    /// without issuing `cudaEventQuery` during graph capture.
    pub fn free_kv_block_deferred(&mut self, block_id: BlockId, retire_epoch: u64) {
        if block_id < 0 {
            return;
        }
        let idx = block_id as usize;
        if idx < self.in_use_kv.len() && self.in_use_kv[idx] && !self.retired_kv_flags[idx] {
            self.retired_kv_flags[idx] = true;
            self.retired_kv_blocks.push_back((retire_epoch, block_id));
        }
    }

    /// Reclaim all deferred GPU blocks with `retire_epoch <= completed_epoch` back into the free list.
    /// Returns the number of reclaimed blocks.
    pub fn reclaim_retired_blocks(&mut self, completed_epoch: u64) -> usize {
        if self.retired_kv_blocks.is_empty() {
            return 0;
        }
        let mut reclaimed = 0usize;
        let mut pending = VecDeque::new();
        while let Some((epoch, block_id)) = self.retired_kv_blocks.pop_front() {
            if epoch <= completed_epoch {
                let idx = block_id as usize;
                if idx < self.in_use_kv.len() && self.retired_kv_flags[idx] {
                    self.retired_kv_flags[idx] = false;
                    if self.in_use_kv[idx] {
                        self.in_use_kv[idx] = false;
                        self.used_kv_blocks = self.used_kv_blocks.saturating_sub(1);
                        self.free_kv_blocks.push_back(block_id);
                        reclaimed += 1;
                    }
                }
            } else {
                pending.push_back((epoch, block_id));
            }
        }
        self.retired_kv_blocks = pending;
        reclaimed
    }

    /// Number of GPU KV blocks currently fenced awaiting epoch completion.
    pub fn retired_kv_block_count(&self) -> usize {
        self.retired_kv_blocks.len()
    }

    /// Returns `true` iff `block_id` is fenced in the deferred retire queue.
    pub fn is_kv_block_retired(&self, block_id: BlockId) -> bool {
        if block_id < 0 {
            return false;
        }
        self.retired_kv_flags
            .get(block_id as usize)
            .copied()
            .unwrap_or(false)
    }

    pub fn is_kv_block_in_use(&self, block_id: i32) -> bool {
        if block_id < 0 {
            return false;
        }
        self.in_use_kv.get(block_id as usize).copied().unwrap_or(false)
    }

    /// Serialize the Pool 1 + Pool 2 GPU bytes of `block_id` into `dst` in O(1) single-block DMA.
    pub fn read_kv_block_payload(&self, block_id: i32, dst: &mut [u8]) -> Result<usize> {
        let main_len = self.plan.layout.main_all_layers_page_bytes as usize;
        let idx_len = self.plan.layout.indexer_all_layers_page_bytes as usize;
        let total = main_len + idx_len;
        if dst.len() < total {
            return Err(Sm75Error::InvalidConfig(format!(
                "read_kv_block_payload dst too small ({} < {total})",
                dst.len()
            )));
        }
        if let Some(slice) = self.kv_block_device_ptrs(block_id)? {
            let Some(backing) = self.backing.as_ref() else {
                return Err(Sm75Error::Internal(
                    "PoolGpuBacking unexpectedly missing after kv_block_device_ptrs".to_string(),
                ));
            };
            // SAFETY: `slice` pointers and byte lengths were bounds-checked in `kv_block_device_ptrs`.
            unsafe {
                if slice.main_bytes > 0 {
                    backing.runtime.memcpy_d2h_async(
                        &mut dst[..slice.main_bytes],
                        slice.main_ptr as *const c_void,
                        &backing.transfer_stream,
                    )?;
                }
                if let Some(idx_ptr) = slice.indexer_ptr {
                    if slice.indexer_bytes > 0 {
                        backing.runtime.memcpy_d2h_async(
                            &mut dst[slice.main_bytes..slice.main_bytes + slice.indexer_bytes],
                            idx_ptr as *const c_void,
                            &backing.transfer_stream,
                        )?;
                    }
                }
            }
            backing.transfer_stream.synchronize()?;
        } else {
            // Metadata-only mode: write deterministic tag bytes for verification.
            let tag = block_id.to_le_bytes();
            for (i, byte) in dst[..total].iter_mut().enumerate() {
                *byte = tag[i & 3];
            }
        }
        Ok(total)
    }

    /// Restore Pool 1 + Pool 2 GPU bytes of `block_id` from `src` in O(1) single-block DMA.
    pub fn write_kv_block_payload(&mut self, block_id: i32, src: &[u8]) -> Result<usize> {
        let main_len = self.plan.layout.main_all_layers_page_bytes as usize;
        let idx_len = self.plan.layout.indexer_all_layers_page_bytes as usize;
        let total = main_len + idx_len;
        if src.len() < total {
            return Err(Sm75Error::InvalidConfig(format!(
                "write_kv_block_payload src too small ({} < {total})",
                src.len()
            )));
        }
        if let Some(slice) = self.kv_block_device_ptrs(block_id)? {
            let Some(backing) = self.backing.as_ref() else {
                return Err(Sm75Error::Internal(
                    "PoolGpuBacking unexpectedly missing after kv_block_device_ptrs".to_string(),
                ));
            };
            // SAFETY: `slice` pointers and byte lengths were bounds-checked in `kv_block_device_ptrs`.
            unsafe {
                if slice.main_bytes > 0 {
                    backing.runtime.memcpy_h2d_async(
                        slice.main_ptr,
                        &src[..slice.main_bytes],
                        &backing.transfer_stream,
                    )?;
                }
                if let Some(idx_ptr) = slice.indexer_ptr {
                    if slice.indexer_bytes > 0 {
                        backing.runtime.memcpy_h2d_async(
                            idx_ptr,
                            &src[slice.main_bytes..slice.main_bytes + slice.indexer_bytes],
                            &backing.transfer_stream,
                        )?;
                    }
                }
            }
            backing.transfer_stream.synchronize()?;
        }
        Ok(total)
    }

    /* ---- Pool 1A: Fixed FP16 SWA Ring Slots & Write Cursor Rollback ---- */

    pub fn alloc_swa_ring_slot(&mut self) -> Result<i32> {
        let slot = self.free_swa_ring_slots.pop_front().ok_or_else(|| {
            Sm75Error::OutOfKvBlocks(format!(
                "Pool1A (SwaRing) slots exhausted (0/{} free)",
                self.plan.pool1a_swa_seq_slots
            ))
        })?;
        let idx = slot as usize;
        self.swa_ring_in_use[idx] = true;
        self.swa_ring_pos[idx] = 0;
        Ok(slot)
    }

    pub fn free_swa_ring_slot(&mut self, slot: i32) {
        if slot < 0 {
            return;
        }
        let idx = slot as usize;
        if idx < self.swa_ring_in_use.len() && self.swa_ring_in_use[idx] {
            self.swa_ring_in_use[idx] = false;
            self.swa_ring_pos[idx] = 0;
            self.free_swa_ring_slots.push_back(slot);
        }
    }

    pub fn total_swa_ring_slots(&self) -> usize {
        self.plan.pool1a_swa_seq_slots as usize
    }

    pub fn free_swa_ring_slot_count(&self) -> usize {
        self.free_swa_ring_slots.len()
    }

    /// Physical SWA ring buffer capacity per sequence (e.g. `2064 = 2048 + 16` for Muse).
    pub fn swa_ring_cap(&self) -> u32 {
        self.plan.layout.swa_ring_cap
    }

    /// Physical SWA ring wrap-around span used for allocation/modulo indexing (`swa_ring_cap`, e.g. `2064`).
    /// Attention `sliding_window` (`window_left = 2047`) stays `2048` on `ModelGeometry` / `KvPoolLayout`.
    pub fn swa_ring_window(&self) -> u32 {
        self.plan.layout.swa_ring_cap
    }

    pub fn swa_ring_pos(&self, slot: i32) -> Option<u64> {
        if slot < 0 {
            return None;
        }
        let idx = slot as usize;
        if *self.swa_ring_in_use.get(idx)? {
            self.swa_ring_pos.get(idx).copied()
        } else {
            None
        }
    }

    pub fn swa_ring_head(&self, slot: i32) -> Option<u32> {
        let pos = self.swa_ring_pos(slot)?;
        let cap = self
            .plan
            .layout
            .swa_ring_cap
            .max(self.plan.layout.sliding_window) as u64;
        Some(if cap > 0 { (pos % cap) as u32 } else { 0 })
    }

    pub fn advance_swa_ring_pos(&mut self, slot: i32, num_tokens: u64) -> Result<u64> {
        if slot < 0 {
            return Err(Sm75Error::InvalidConfig(format!(
                "invalid SWA ring slot={slot}"
            )));
        }
        let idx = slot as usize;
        if !self.swa_ring_in_use.get(idx).copied().unwrap_or(false) {
            return Err(Sm75Error::InvalidConfig(format!(
                "SWA ring slot={slot} is not allocated"
            )));
        }
        let next = self.swa_ring_pos[idx].saturating_add(num_tokens);
        self.swa_ring_pos[idx] = next;
        Ok(next)
    }

    /// Roll back an active sequence's SWA ring write pointer (e.g. DFlash-2 rejected draft tokens).
    /// Rejects rolling forward or rolling back farther than `swa_ring_cap` overwritten slots.
    pub fn rollback_swa_ring_pos(&mut self, slot: i32, target_pos: u64) -> Result<u64> {
        if slot < 0 {
            return Err(Sm75Error::InvalidConfig(format!(
                "invalid SWA ring slot={slot}"
            )));
        }
        let idx = slot as usize;
        if !self.swa_ring_in_use.get(idx).copied().unwrap_or(false) {
            return Err(Sm75Error::InvalidConfig(format!(
                "SWA ring slot={slot} is not allocated"
            )));
        }
        let cur = self.swa_ring_pos[idx];
        if target_pos > cur {
            return Err(Sm75Error::InvalidConfig(format!(
                "SWA ring rollback target_pos={target_pos} exceeds current pos={cur} for slot={slot}"
            )));
        }
        let delta = cur - target_pos;
        let cap = self
            .plan
            .layout
            .swa_ring_cap
            .max(self.plan.layout.sliding_window) as u64;
        if cap > 0 && delta > cap {
            return Err(Sm75Error::InvalidConfig(format!(
                "SWA ring rollback delta={delta} exceeds swa_ring_cap={cap} for slot={slot}"
            )));
        }
        self.swa_ring_pos[idx] = target_pos;
        Ok(target_pos)
    }

    pub fn rollback_swa_ring_by(&mut self, slot: i32, rejected_tokens: u64) -> Result<u64> {
        let cur = self.swa_ring_pos(slot).ok_or_else(|| {
            Sm75Error::InvalidConfig(format!("SWA ring slot={slot} is not allocated"))
        })?;
        let target = cur.checked_sub(rejected_tokens).ok_or_else(|| {
            Sm75Error::InvalidConfig(format!(
                "SWA ring rollback by {rejected_tokens} underflows current pos={cur} for slot={slot}"
            ))
        })?;
        self.rollback_swa_ring_pos(slot, target)
    }

    /// Raw GPU base pointer & byte size for Pool 1A SWA ring `slot` (`0..pool1a_swa_seq_slots`).
    pub fn swa_ring_slot_device_ptr(&self, slot: i32) -> Option<(*mut c_void, usize)> {
        if slot < 0 || (slot as u32) >= self.plan.pool1a_swa_seq_slots {
            return None;
        }
        let backing = self.backing.as_ref()?;
        let buf = backing.pool1a_swa_ring.as_ref()?;
        let slot_bytes = self.plan.layout.swa_ring_slot_bytes_per_rank as usize;
        if slot_bytes == 0 {
            return None;
        }
        let off = (slot as usize) * slot_bytes;
        if off + slot_bytes > buf.len() {
            return None;
        }
        // SAFETY: Bounds checked against `buf.len()`.
        Some((
            unsafe { (buf.raw_mut_ptr() as *mut u8).add(off) as *mut c_void },
            slot_bytes,
        ))
    }

    /* ---- Pool 3: GDN Recurrent State & Mid-Prefill Checkpoints ---- */

    pub fn alloc_gdn_seq_slot(&mut self) -> Result<i32> {
        self.free_gdn_seq_slots.pop_front().ok_or_else(|| {
            Sm75Error::OutOfKvBlocks("Pool3 (GdnRecurrent) sequence slots exhausted".to_string())
        })
    }

    pub fn free_gdn_seq_slot(&mut self, slot: i32) {
        if slot >= 0 && (slot as u32) < self.plan.pool3_seq_slots {
            if !self.free_gdn_seq_slots.contains(&slot) {
                self.free_gdn_seq_slots.push_back(slot);
            }
        }
    }

    pub fn alloc_gdn_ckpt_slot(&mut self) -> Option<i32> {
        self.free_gdn_ckpt_slots.pop_front()
    }

    pub fn free_gdn_ckpt_slot(&mut self, slot: i32) {
        if slot >= 0 && (slot as u32) < self.plan.pool3_ckpt_slots {
            if !self.free_gdn_ckpt_slots.contains(&slot) {
                self.free_gdn_ckpt_slots.push_back(slot);
            }
        }
    }

    pub fn free_gdn_seq_slot_count(&self) -> usize {
        self.free_gdn_seq_slots.len()
    }

    pub fn free_gdn_ckpt_slot_count(&self) -> usize {
        self.free_gdn_ckpt_slots.len()
    }

    pub fn total_gdn_ckpt_slots(&self) -> usize {
        self.plan.pool3_ckpt_slots as usize
    }

    pub fn used_gdn_ckpt_slots(&self) -> usize {
        (self.plan.pool3_ckpt_slots as usize).saturating_sub(self.free_gdn_ckpt_slots.len())
    }

    /// Raw GPU base pointer & byte size for Pool 3 GDN checkpoint `ckpt_slot` (`0..pool3_ckpt_slots`).
    pub fn gdn_ckpt_slot_device_ptr(&self, ckpt_slot: i32) -> Option<(*mut c_void, usize)> {
        if ckpt_slot < 0 || (ckpt_slot as u32) >= self.plan.pool3_ckpt_slots {
            return None;
        }
        let backing = self.backing.as_ref()?;
        let buf = backing.pool3_gdn.as_ref()?;
        let slot_bytes = self.plan.layout.gdn_slot_bytes_per_rank as usize;
        if slot_bytes == 0 {
            return None;
        }
        let abs_slot = (self.plan.pool3_seq_slots as usize) + (ckpt_slot as usize);
        let off = abs_slot * slot_bytes;
        if off + slot_bytes > buf.len() {
            return None;
        }
        // SAFETY: Bounds checked against `buf.len()`.
        Some((unsafe { (buf.raw_mut_ptr() as *mut u8).add(off) as *mut c_void }, slot_bytes))
    }

    /// Raw GPU base pointer & byte size for Pool 4 PLE checkpoint `ckpt_slot` (`0..pool3_ckpt_slots`).
    pub fn ple_ckpt_slot_device_ptr(&self, ckpt_slot: i32) -> Option<(*mut c_void, usize)> {
        if ckpt_slot < 0 || (ckpt_slot as u32) >= self.plan.pool3_ckpt_slots {
            return None;
        }
        let backing = self.backing.as_ref()?;
        let buf = backing.pool4_aux.as_ref()?;
        let slot_bytes = self.plan.layout.ple_slot_bytes_per_rank as usize;
        if slot_bytes == 0 {
            return None;
        }
        let abs_slot = (self.plan.pool3_seq_slots as usize) + (ckpt_slot as usize);
        if abs_slot >= (self.plan.pool4_ple_slots as usize) {
            return None;
        }
        let off = abs_slot * slot_bytes;
        if off + slot_bytes > buf.len() {
            return None;
        }
        // SAFETY: Bounds checked against `buf.len()`.
        Some((unsafe { (buf.raw_mut_ptr() as *mut u8).add(off) as *mut c_void }, slot_bytes))
    }

    pub fn read_gdn_ckpt_slot_payload(&self, ckpt_slot: i32, dst: &mut [u8]) -> Result<usize> {
        let Some((ptr, slot_bytes)) = self.gdn_ckpt_slot_device_ptr(ckpt_slot) else {
            return Ok(0);
        };
        if dst.len() < slot_bytes {
            return Err(Sm75Error::InvalidConfig(format!(
                "read_gdn_ckpt_slot_payload dst ({}) < slot_bytes ({slot_bytes})",
                dst.len()
            )));
        }
        let Some(backing) = self.backing.as_ref() else {
            return Ok(0);
        };
        // SAFETY: Bounds checked in `gdn_ckpt_slot_device_ptr`.
        unsafe {
            backing.runtime.memcpy_d2h_async(
                &mut dst[..slot_bytes],
                ptr as *const c_void,
                &backing.transfer_stream,
            )?;
        }
        backing.transfer_stream.synchronize()?;
        Ok(slot_bytes)
    }

    pub fn write_gdn_ckpt_slot_payload(&mut self, ckpt_slot: i32, src: &[u8]) -> Result<usize> {
        let Some((ptr, slot_bytes)) = self.gdn_ckpt_slot_device_ptr(ckpt_slot) else {
            return Ok(0);
        };
        if src.len() < slot_bytes {
            return Err(Sm75Error::InvalidConfig(format!(
                "write_gdn_ckpt_slot_payload src ({}) < slot_bytes ({slot_bytes})",
                src.len()
            )));
        }
        let Some(backing) = self.backing.as_ref() else {
            return Ok(0);
        };
        // SAFETY: Bounds checked in `gdn_ckpt_slot_device_ptr`.
        unsafe {
            backing.runtime.memcpy_h2d_async(
                ptr,
                &src[..slot_bytes],
                &backing.transfer_stream,
            )?;
        }
        backing.transfer_stream.synchronize()?;
        Ok(slot_bytes)
    }

    /// Upload up to `slot_bytes` of serialized GDN checkpoint payload into GPU `ckpt_slot`
    /// when GPU backing is present (used for real host-backed Pool 3 CPU -> GPU restoration).
    pub fn write_gdn_ckpt_slot_bytes(&mut self, ckpt_slot: i32, src: &[u8]) -> Result<usize> {
        let Some((ptr, slot_bytes)) = self.gdn_ckpt_slot_device_ptr(ckpt_slot) else {
            return Ok(0);
        };
        let copy_len = src.len().min(slot_bytes);
        if copy_len == 0 {
            return Ok(0);
        }
        let Some(backing) = self.backing.as_ref() else {
            return Ok(0);
        };
        // SAFETY: `copy_len <= slot_bytes` and `ptr` is bounds-checked in `gdn_ckpt_slot_device_ptr`.
        unsafe {
            backing.runtime.memcpy_h2d_async(
                ptr,
                &src[..copy_len],
                &backing.transfer_stream,
            )?;
        }
        backing.transfer_stream.synchronize()?;
        Ok(copy_len)
    }

    pub fn read_ple_ckpt_slot_payload(&self, ckpt_slot: i32, dst: &mut [u8]) -> Result<usize> {
        let Some((ptr, slot_bytes)) = self.ple_ckpt_slot_device_ptr(ckpt_slot) else {
            return Ok(0);
        };
        if dst.len() < slot_bytes {
            return Err(Sm75Error::InvalidConfig(format!(
                "read_ple_ckpt_slot_payload dst ({}) < slot_bytes ({slot_bytes})",
                dst.len()
            )));
        }
        let Some(backing) = self.backing.as_ref() else {
            return Ok(0);
        };
        // SAFETY: Bounds checked in `ple_ckpt_slot_device_ptr`.
        unsafe {
            backing.runtime.memcpy_d2h_async(
                &mut dst[..slot_bytes],
                ptr as *const c_void,
                &backing.transfer_stream,
            )?;
        }
        backing.transfer_stream.synchronize()?;
        Ok(slot_bytes)
    }

    pub fn write_ple_ckpt_slot_payload(&mut self, ckpt_slot: i32, src: &[u8]) -> Result<usize> {
        let Some((ptr, slot_bytes)) = self.ple_ckpt_slot_device_ptr(ckpt_slot) else {
            return Ok(0);
        };
        if src.len() < slot_bytes {
            return Err(Sm75Error::InvalidConfig(format!(
                "write_ple_ckpt_slot_payload src ({}) < slot_bytes ({slot_bytes})",
                src.len()
            )));
        }
        let Some(backing) = self.backing.as_ref() else {
            return Ok(0);
        };
        // SAFETY: Bounds checked in `ple_ckpt_slot_device_ptr`.
        unsafe {
            backing.runtime.memcpy_h2d_async(
                ptr,
                &src[..slot_bytes],
                &backing.transfer_stream,
            )?;
        }
        backing.transfer_stream.synchronize()?;
        Ok(slot_bytes)
    }

    /// Upload up to `slot_bytes` of serialized PLE conv checkpoint payload into GPU `ckpt_slot`
    /// when GPU backing is present (used for real host-backed Pool 3 CPU -> GPU restoration).
    pub fn write_ple_ckpt_slot_bytes(&mut self, ckpt_slot: i32, src: &[u8]) -> Result<usize> {
        let Some((ptr, slot_bytes)) = self.ple_ckpt_slot_device_ptr(ckpt_slot) else {
            return Ok(0);
        };
        let copy_len = src.len().min(slot_bytes);
        if copy_len == 0 {
            return Ok(0);
        }
        let Some(backing) = self.backing.as_ref() else {
            return Ok(0);
        };
        // SAFETY: `copy_len <= slot_bytes` and `ptr` is bounds-checked in `ple_ckpt_slot_device_ptr`.
        unsafe {
            backing.runtime.memcpy_h2d_async(
                ptr,
                &src[..copy_len],
                &backing.transfer_stream,
            )?;
        }
        backing.transfer_stream.synchronize()?;
        Ok(copy_len)
    }

    /* ---- Pool 4: PLE Dilated Conv & Draft KV Ring ---- */

    pub fn alloc_ple_slot(&mut self) -> Option<i32> {
        self.free_ple_slots.pop_front()
    }

    /// Reserve a specific free Pool 4 PLE slot (matching `gdn_state_slot` during Qwen4 V5 restore).
    /// Returns `false` if `slot` is out of range or already allocated.
    pub fn take_ple_slot(&mut self, slot: i32) -> bool {
        if slot < 0 || (slot as u32) >= self.plan.pool4_ple_slots {
            return false;
        }
        if let Some(pos) = self.free_ple_slots.iter().position(|&s| s == slot) {
            self.free_ple_slots.remove(pos);
            true
        } else {
            false
        }
    }

    pub fn free_ple_slot(&mut self, slot: i32) {
        if slot >= 0 && (slot as u32) < self.plan.pool4_ple_slots {
            if !self.free_ple_slots.contains(&slot) {
                self.free_ple_slots.push_back(slot);
            }
        }
    }

    pub fn draft_ring_bytes(&self) -> u64 {
        self.plan.pool4_draft_ring_bytes
    }
}

/* ========================================================================= */
/* Pool 3 Atomic Hybrid Checkpoint Store: (block_hash, layer_idx)            */
/* ========================================================================= */

/// Recurrent state type indexed inside `Pool3CheckpointStore`.

mod pool3;
pub use pool3::{
    periodic_reserve_quota, Pool3BlockCheckpoint, Pool3CheckpointKey, Pool3CheckpointOp,
    Pool3CheckpointStore, Pool3LayerCheckpoint, Pool3StateKind, Pool3WindowMatch,
    DEFAULT_SESSION_SOFT_PROTECT_TURNS, POOL3_PERIODIC_RESERVE_DENOMINATOR,
    POOL3_PERIODIC_RESERVE_MIN_CAPACITY, POOL3_PERIODIC_RESERVE_NUMERATOR,
};

#[cfg(test)]
mod tests;
