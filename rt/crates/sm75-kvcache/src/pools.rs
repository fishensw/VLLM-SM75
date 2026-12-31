//! Four decoupled typed GPU KV pools (`DecoupledKvAllocator`) and Pool 3 Atomic Hybrid State
//! Checkpoint Store (`Pool3CheckpointStore`):
//! - Pool 1 (`MainAttention`): QSA 10L or Full 16L pages (FP16 / FP8 / NVFP4 144B)
//! - Pool 2 (`QsaIndexer`): QSA MQA Indexer K pages (`16 KiB/page` unpadded!)
//! - Pool 3 (`GdnRecurrent`): fixed per-seq + atomic `(block_hash, layer_idx)` checkpoint slots
//!   (30L or 48L GDN FP16 conv + FP32 SSM + PLE dilated conv)
//! - Pool 4 (`AuxStateAndDraft`): PLE dilated conv slots + DFlash2/DSpark draft KV ring

use crate::capacity::{KvCapacityPlan, KvPoolLayout};
use crate::radix::{BlockHash, PrefixNodeRole};
use ahash::AHashMap;
use sm75_core::{KvPoolKind, ModelGeometry, Result, Sm75Error};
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
    pool1a_swa_ckpt: Option<DeviceBuffer>,
    pool1_main: DeviceBuffer,
    pool2_indexer: Option<DeviceBuffer>,
    pool3_gdn: Option<DeviceBuffer>,
    pool4_aux: Option<DeviceBuffer>,
}

/// Manages allocation and raw GPU backing for all 4 decoupled typed KV pools (+ optional Pool 1A SWA ring & SWA checkpoints).
pub struct DecoupledKvAllocator {
    plan: KvCapacityPlan,
    free_kv_blocks: VecDeque<BlockId>,
    in_use_kv: Vec<bool>,
    retired_kv_blocks: VecDeque<(u64, BlockId)>,
    retired_kv_flags: Vec<bool>,
    free_swa_ring_slots: VecDeque<i32>,
    swa_ring_pos: Vec<u64>,
    swa_ring_in_use: Vec<bool>,
    free_swa_ckpt_slots: VecDeque<u32>,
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
            .field("free_swa_ckpt_slots", &self.free_swa_ckpt_slots.len())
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
        let free_swa_ckpt_slots: VecDeque<u32> = (0..plan.pool1a_swa_ckpt_slots).collect();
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
            free_swa_ckpt_slots,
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
        let pool1a_swa_ckpt = if plan.pool1a_swa_ckpt_bytes_per_rank > 0 {
            Some(runtime.alloc_device(plan.pool1a_swa_ckpt_bytes_per_rank as usize)?)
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
            pool1a_swa_ckpt,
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

    /* ---- Pool 1A SWA-2048 L1 GPU Checkpoint Slots (Muse Prefix Cache) ---- */

    pub fn alloc_swa_ckpt_slot(&mut self) -> Option<u32> {
        self.free_swa_ckpt_slots.pop_front()
    }

    pub fn free_swa_ckpt_slot(&mut self, slot: u32) {
        if slot < self.plan.pool1a_swa_ckpt_slots && !self.free_swa_ckpt_slots.contains(&slot) {
            self.free_swa_ckpt_slots.push_back(slot);
        }
    }

    pub fn free_swa_ckpt_slot_count(&self) -> usize {
        self.free_swa_ckpt_slots.len()
    }

    pub fn total_swa_ckpt_slots(&self) -> usize {
        self.plan.pool1a_swa_ckpt_slots as usize
    }

    pub fn used_swa_ckpt_slots(&self) -> usize {
        (self.plan.pool1a_swa_ckpt_slots as usize).saturating_sub(self.free_swa_ckpt_slots.len())
    }

    /// Raw GPU base pointer & byte size for Pool 1A SWA checkpoint `ckpt_slot` (`0..pool1a_swa_ckpt_slots`).
    pub fn swa_ckpt_slot_device_ptr(&self, ckpt_slot: u32) -> Option<(*mut c_void, usize)> {
        if ckpt_slot >= self.plan.pool1a_swa_ckpt_slots {
            return None;
        }
        let backing = self.backing.as_ref()?;
        let buf = backing.pool1a_swa_ckpt.as_ref()?;
        let slot_bytes = self.plan.layout.swa_ring_slot_bytes_per_rank as usize;
        if slot_bytes == 0 {
            return None;
        }
        let off = (ckpt_slot as usize) * slot_bytes;
        if off + slot_bytes > buf.len() {
            return None;
        }
        // SAFETY: Bounds checked against `buf.len()`.
        Some((
            unsafe { (buf.raw_mut_ptr() as *mut u8).add(off) as *mut c_void },
            slot_bytes,
        ))
    }

    /// D2D copy from live Pool 1A SWA ring `swa_ring_slot` into GPU `ckpt_slot`.
    pub fn copy_swa_ring_to_ckpt_slot(
        &mut self,
        swa_ring_slot: i32,
        ckpt_slot: u32,
    ) -> Result<usize> {
        let Some((src_ptr, src_bytes)) = self.swa_ring_slot_device_ptr(swa_ring_slot) else {
            return Ok(0);
        };
        let Some((dst_ptr, dst_bytes)) = self.swa_ckpt_slot_device_ptr(ckpt_slot) else {
            return Ok(0);
        };
        let copy_len = src_bytes.min(dst_bytes);
        let Some(backing) = self.backing.as_ref() else {
            return Ok(0);
        };
        // SAFETY: Both pointers and `copy_len` were bounds-checked above.
        unsafe {
            backing.runtime.memcpy_d2d_async(
                dst_ptr,
                src_ptr as *const c_void,
                copy_len,
                &backing.transfer_stream,
            )?;
        }
        backing.transfer_stream.synchronize()?;
        Ok(copy_len)
    }

    /// D2D copy from GPU Pool 1A SWA `ckpt_slot` into live `swa_ring_slot`.
    pub fn copy_ckpt_slot_to_swa_ring(
        &mut self,
        ckpt_slot: u32,
        swa_ring_slot: i32,
    ) -> Result<usize> {
        let Some((src_ptr, src_bytes)) = self.swa_ckpt_slot_device_ptr(ckpt_slot) else {
            return Ok(0);
        };
        let Some((dst_ptr, dst_bytes)) = self.swa_ring_slot_device_ptr(swa_ring_slot) else {
            return Ok(0);
        };
        let copy_len = src_bytes.min(dst_bytes);
        let Some(backing) = self.backing.as_ref() else {
            return Ok(0);
        };
        // SAFETY: Both pointers and `copy_len` were bounds-checked above.
        unsafe {
            backing.runtime.memcpy_d2d_async(
                dst_ptr,
                src_ptr as *const c_void,
                copy_len,
                &backing.transfer_stream,
            )?;
        }
        backing.transfer_stream.synchronize()?;
        Ok(copy_len)
    }

    pub fn read_swa_ckpt_slot_payload(&self, ckpt_slot: u32, dst: &mut [u8]) -> Result<usize> {
        let Some((ptr, slot_bytes)) = self.swa_ckpt_slot_device_ptr(ckpt_slot) else {
            return Ok(0);
        };
        let copy_len = dst.len().min(slot_bytes);
        if copy_len == 0 {
            return Ok(0);
        }
        let Some(backing) = self.backing.as_ref() else {
            return Ok(0);
        };
        // SAFETY: `ptr` and `copy_len <= slot_bytes` are bounds-checked above.
        unsafe {
            backing.runtime.memcpy_d2h_async(
                &mut dst[..copy_len],
                ptr as *const c_void,
                &backing.transfer_stream,
            )?;
        }
        backing.transfer_stream.synchronize()?;
        Ok(copy_len)
    }

    pub fn write_swa_ckpt_slot_bytes(&mut self, ckpt_slot: u32, src: &[u8]) -> Result<usize> {
        let Some((ptr, slot_bytes)) = self.swa_ckpt_slot_device_ptr(ckpt_slot) else {
            return Ok(0);
        };
        let copy_len = src.len().min(slot_bytes);
        if copy_len == 0 {
            return Ok(0);
        }
        let Some(backing) = self.backing.as_ref() else {
            return Ok(0);
        };
        // SAFETY: `ptr` and `copy_len <= slot_bytes` are bounds-checked above.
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
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Pool3StateKind {
    /// GDN recurrent layer: FP32 SSM state `[Hv/tp, 128, 128]` + FP16 causal conv1d state.
    GdnSsmAndConv,
    /// PLE layer: FP16 dilated causal conv1d state `[ple_state_len, hc_hidden]`.
    PleConv,
}

/// Primary lookup key `(block_hash, layer_idx)` for Pool 3 atomic checkpoints.
pub type Pool3CheckpointKey = (BlockHash, u32);

/// Per-layer GDN SSM/Conv or PLE Conv checkpoint record indexed by `(block_hash, layer_idx)`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Pool3LayerCheckpoint {
    pub block_hash: BlockHash,
    pub layer_idx: u32,
    pub kind: Pool3StateKind,
    /// GPU Pool 3 checkpoint slot (`0..pool3_ckpt_slots`), or `-1` when offloaded to CPU only.
    pub ckpt_slot: i32,
    /// Exact logical token boundary (`(block_index + 1) * logical_page_size`) where state was captured.
    pub token_offset: u32,
    /// FP32 GDN SSM state byte size (`0` for `PleConv`).
    pub ssm_bytes: usize,
    /// FP16 GDN Conv or PLE Dilated Conv byte size.
    pub conv_bytes: usize,
    /// Optional host-side snapshot of FP32 SSM bytes (CPU offload / verification).
    pub ssm_payload: Option<Vec<u8>>,
    /// Optional host-side snapshot of FP16 Conv bytes (CPU offload / verification).
    pub conv_payload: Option<Vec<u8>>,
}

/// Committed block-level atomic checkpoint manifest binding `block_hash` and `ckpt_slot`
/// to all `(block_hash, layer_idx)` GDN + PLE layer entries.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Pool3BlockCheckpoint {
    pub block_hash: BlockHash,
    pub ckpt_slot: i32,
    pub token_offset: u32,
    /// Logical block index (`token_offset / logical_page_size - 1`) for sliding-window indexing.
    pub block_index: usize,
    pub gdn_layer_indices: Vec<u32>,
    pub ple_layer_indices: Vec<u32>,
    pub gpu_resident: bool,
    pub cpu_offloaded: bool,
}

/// Sliding-window Pool 3 checkpoint match result supporting `_dflash_window_lookup`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Pool3WindowMatch {
    pub window_start_block: usize,
    pub window_blocks: usize,
    pub hit_blocks: usize,
    pub matched_hashes: Vec<BlockHash>,
    pub best_checkpoint_hash: Option<BlockHash>,
    pub best_checkpoint_slot: Option<i32>,
    pub best_token_offset: u32,
    pub layer_indices: Vec<u32>,
}

/// Pool 3 checkpoint operation emitted into `ExecutionPlan` for `R2-03` GPU runners.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Pool3CheckpointOp {
    /// Export live GDN SSM/Conv + PLE Conv from `(gdn_state_slot, ple_state_slot)` into `ckpt_slot`
    /// at exact `token_offset` for `block_hash`.
    Save {
        seq_id: u64,
        block_hash: BlockHash,
        gdn_state_slot: i32,
        ple_state_slot: i32,
        ckpt_slot: i32,
        token_offset: u32,
        gdn_layer_indices: Vec<u32>,
        ple_layer_indices: Vec<u32>,
    },
    /// Restore committed GDN SSM/Conv + PLE Conv from `ckpt_slot` (keyed by `block_hash`)
    /// into `(gdn_state_slot, ple_state_slot)` prior to computing tokens starting at `token_offset`.
    /// When `from_host_payload` is `true`, the checkpoint originated from host-backed CPU Pool 3
    /// payloads in `Pool3CheckpointStore` and must be uploaded into GPU `ckpt_slot`.
    Restore {
        seq_id: u64,
        block_hash: BlockHash,
        gdn_state_slot: i32,
        ple_state_slot: i32,
        ckpt_slot: i32,
        token_offset: u32,
        gdn_layer_indices: Vec<u32>,
        ple_layer_indices: Vec<u32>,
        from_host_payload: bool,
    },
    /// Evict/release GPU `ckpt_slot` previously bound to `block_hash`.
    Evict {
        block_hash: BlockHash,
        ckpt_slot: i32,
    },
}

#[derive(Debug, Clone)]
struct PendingPool3Checkpoint {
    block_hash: BlockHash,
    ckpt_slot: i32,
    token_offset: u32,
    block_index: usize,
    layers: Vec<Pool3LayerCheckpoint>,
}

/// Minimum Pool 3 L1 checkpoint slot capacity enabling the `12.5%` `Periodic` reserve quota.
pub const POOL3_PERIODIC_RESERVE_MIN_CAPACITY: usize = 64;
/// Numerator/denominator for the `12.5%` (`1/8`) `Periodic` reserve quota.
pub const POOL3_PERIODIC_RESERVE_NUMERATOR: usize = 1;
pub const POOL3_PERIODIC_RESERVE_DENOMINATOR: usize = 8;
/// Default soft turn protection window when L2 state tiering is enabled (`1` keeps latest turn
/// hot in L1 while gracefully demoting the previous turn to L2).
pub const DEFAULT_SESSION_SOFT_PROTECT_TURNS: u64 = 1;

/// Compute the `Periodic` anchor reserve quota for a Pool 3 bank of `capacity` slots.
/// Returns `capacity / 8` (`12.5%`) when `capacity >= 64`, otherwise `0`.
#[inline]
pub fn periodic_reserve_quota(capacity: usize) -> usize {
    if capacity >= POOL3_PERIODIC_RESERVE_MIN_CAPACITY {
        (capacity * POOL3_PERIODIC_RESERVE_NUMERATOR) / POOL3_PERIODIC_RESERVE_DENOMINATOR
    } else {
        0
    }
}

/// Atomic Pool 3 hybrid checkpoint store indexed by `(block_hash, layer_idx)` per state kind
/// (`GdnSsmAndConv` vs `PleConv`, so layers carrying BOTH GDN and PLE state such as Qwen4 layer 1
/// never overwrite each other) + sliding window index (`block_index -> Vec<BlockHash>`).
#[derive(Debug, Default)]
pub struct Pool3CheckpointStore {
    gdn_layer_indices: Vec<u32>,
    ple_layer_indices: Vec<u32>,
    gdn_layers: AHashMap<Pool3CheckpointKey, Pool3LayerCheckpoint>,
    ple_layers: AHashMap<Pool3CheckpointKey, Pool3LayerCheckpoint>,
    blocks: AHashMap<BlockHash, Pool3BlockCheckpoint>,
    window_index: AHashMap<usize, Vec<BlockHash>>,
    staged: AHashMap<BlockHash, PendingPool3Checkpoint>,
    /// Tracks blocks whose Pool 3 GDN/PLE checkpoint has been truly D2H-spilled into an external
    /// GPU runner's bounded Host-RAM spill store (`R2-03` `Pool3GpuCheckpointBank`).
    external_host_payloads: AHashMap<BlockHash, bool>,
    /// Monotonic commit sequence number per block for oldest-first GPU checkpoint slot recycling.
    commit_order: AHashMap<BlockHash, u64>,
    commit_clock: u64,
    /// Multi-agent checkpoint role, fork flag, turn epoch, and hit counters.
    roles: AHashMap<BlockHash, PrefixNodeRole>,
    is_fork: AHashMap<BlockHash, bool>,
    turn_epochs: AHashMap<BlockHash, u64>,
    hit_counts: AHashMap<BlockHash, u64>,
    pool3_capacity: usize,
    l2_enabled: bool,
    session_soft_protect_turns: u64,
    current_turn_epoch: u64,
}

impl Pool3CheckpointStore {
    pub fn new(gdn_layer_indices: Vec<u32>, ple_layer_indices: Vec<u32>) -> Self {
        Self {
            gdn_layer_indices,
            ple_layer_indices,
            gdn_layers: AHashMap::new(),
            ple_layers: AHashMap::new(),
            blocks: AHashMap::new(),
            window_index: AHashMap::new(),
            staged: AHashMap::new(),
            external_host_payloads: AHashMap::new(),
            commit_order: AHashMap::new(),
            commit_clock: 0,
            roles: AHashMap::new(),
            is_fork: AHashMap::new(),
            turn_epochs: AHashMap::new(),
            hit_counts: AHashMap::new(),
            pool3_capacity: 0,
            l2_enabled: false,
            session_soft_protect_turns: DEFAULT_SESSION_SOFT_PROTECT_TURNS,
            current_turn_epoch: 0,
        }
    }

    pub fn set_pool3_capacity(&mut self, capacity: usize) {
        self.pool3_capacity = capacity;
    }

    pub fn pool3_capacity(&self) -> usize {
        self.pool3_capacity
    }

    /// Reserved `Periodic` anchor slot count (`12.5%` when `pool3_capacity >= 64`, else `0`).
    pub fn periodic_reserve_quota(&self) -> usize {
        periodic_reserve_quota(self.pool3_capacity)
    }

    pub fn set_l2_enabled(&mut self, enabled: bool) {
        self.l2_enabled = enabled;
    }

    pub fn l2_enabled(&self) -> bool {
        self.l2_enabled
    }

    pub fn set_session_soft_protect_turns(&mut self, turns: u64) {
        self.session_soft_protect_turns = turns;
    }

    pub fn session_soft_protect_turns(&self) -> u64 {
        self.session_soft_protect_turns
    }

    pub fn advance_turn_epoch(&mut self) -> u64 {
        self.current_turn_epoch = self.current_turn_epoch.saturating_add(1);
        self.current_turn_epoch
    }

    pub fn current_turn_epoch(&self) -> u64 {
        self.current_turn_epoch
    }

    pub fn set_block_role(&mut self, block_hash: BlockHash, role: PrefixNodeRole) {
        if self.blocks.contains_key(&block_hash) {
            self.roles.insert(block_hash, role);
        }
    }

    pub fn block_role(&self, block_hash: BlockHash) -> PrefixNodeRole {
        self.roles.get(&block_hash).copied().unwrap_or_default()
    }

    pub fn set_block_fork(&mut self, block_hash: BlockHash, is_fork: bool) {
        if self.blocks.contains_key(&block_hash) {
            self.is_fork.insert(block_hash, is_fork);
            if is_fork {
                self.roles.insert(block_hash, PrefixNodeRole::Endpoint);
            }
        }
    }

    pub fn is_block_fork(&self, block_hash: BlockHash) -> bool {
        self.is_fork.get(&block_hash).copied().unwrap_or(false)
    }

    pub fn set_block_turn_epoch(&mut self, block_hash: BlockHash, turn_epoch: u64) {
        if self.blocks.contains_key(&block_hash) {
            self.turn_epochs.insert(block_hash, turn_epoch);
        }
    }

    pub fn block_turn_epoch(&self, block_hash: BlockHash) -> u64 {
        self.turn_epochs.get(&block_hash).copied().unwrap_or(0)
    }

    pub fn record_block_hit(&mut self, block_hash: BlockHash) -> u64 {
        let entry = self.hit_counts.entry(block_hash).or_insert(1);
        *entry = entry.saturating_add(1);
        *entry
    }

    pub fn block_hits(&self, block_hash: BlockHash) -> u64 {
        self.hit_counts.get(&block_hash).copied().unwrap_or(1)
    }

    pub fn gpu_resident_periodic_count(&self) -> usize {
        self.blocks
            .iter()
            .filter(|(h, b)| b.gpu_resident && self.block_role(**h) == PrefixNodeRole::Periodic)
            .count()
    }

    /// Returns `true` iff `block_hash` is a `Periodic` anchor whose eviction would dip below
    /// the `12.5%` reserve floor (active when `pool3_capacity >= 64`).
    pub fn is_periodic_protected(&self, block_hash: BlockHash) -> bool {
        let quota = self.periodic_reserve_quota();
        quota > 0
            && self.block_role(block_hash) == PrefixNodeRole::Periodic
            && self.gpu_resident_periodic_count() <= quota
    }

    /// Minimum `turn_epoch` protected by `session_soft_protect_turns` when L2 tiering is enabled.
    pub fn soft_protect_min_turn_epoch(&self) -> Option<u64> {
        if !self.l2_enabled || self.session_soft_protect_turns == 0 {
            return None;
        }
        Some(
            self.current_turn_epoch
                .saturating_sub(self.session_soft_protect_turns.saturating_sub(1)),
        )
    }

    /// Returns `true` iff `block_hash` belongs to the active soft-protected turn window
    /// (with default `session_soft_protect_turns = 1`, keeps latest turn hot in L1 while letting
    /// the previous turn demote cleanly to L2).
    pub fn is_turn_soft_protected(&self, block_hash: BlockHash) -> bool {
        let Some(min_turn) = self.soft_protect_min_turn_epoch() else {
            return false;
        };
        self.block_turn_epoch(block_hash) >= min_turn
    }

    pub fn from_layout(layout: &KvPoolLayout) -> Self {
        Self::new(
            layout.gdn_layer_indices.clone(),
            layout.ple_layer_indices.clone(),
        )
    }

    pub fn for_geometry(geom: &ModelGeometry) -> Self {
        let gdn_layers: Vec<u32> = if geom.num_gdn_layers > 0 {
            (0..geom.num_hidden_layers)
                .filter(|&l| !geom.is_attention_layer(l))
                .take(geom.num_gdn_layers as usize)
                .collect()
        } else {
            Vec::new()
        };
        let ple_layers: Vec<u32> = if geom.ple_conv_kernel_size > 1 {
            geom.ple_layer_ids
                .iter()
                .map(|&id| id.saturating_sub(1))
                .collect()
        } else {
            Vec::new()
        };
        Self::new(gdn_layers, ple_layers)
    }

    pub fn gdn_layer_indices(&self) -> &[u32] {
        &self.gdn_layer_indices
    }

    pub fn ple_layer_indices(&self) -> &[u32] {
        &self.ple_layer_indices
    }

    pub fn block_count(&self) -> usize {
        self.blocks.len()
    }

    pub fn layer_entry_count(&self) -> usize {
        self.gdn_layers.len() + self.ple_layers.len()
    }

    pub fn staged_count(&self) -> usize {
        self.staged.len()
    }

    pub fn gpu_resident_block_count(&self) -> usize {
        self.blocks.values().filter(|b| b.gpu_resident).count()
    }

    pub fn cpu_offloaded_block_count(&self) -> usize {
        self.blocks.values().filter(|b| b.cpu_offloaded).count()
    }

    pub fn gpu_resident_block_hashes(&self) -> Vec<BlockHash> {
        self.blocks
            .iter()
            .filter_map(|(&h, b)| b.gpu_resident.then_some(h))
            .collect()
    }

    pub fn gpu_resident_block_hashes_excluding(&self, protected_slots: &[i32]) -> Vec<BlockHash> {
        self.blocks
            .iter()
            .filter_map(|(&h, b)| {
                (b.gpu_resident && b.ckpt_slot >= 0 && !protected_slots.contains(&b.ckpt_slot))
                    .then_some(h)
            })
            .collect()
    }

    /// Return the best eviction candidate `(block_hash, ckpt_slot)` among GPU-resident Pool 3
    /// checkpoints excluding `protected_slots`, honoring:
    /// 1. `Periodic` `12.5%` reserve quota (when `pool3_capacity >= 64`)
    /// 2. `Superseded` recycled first -> non-protected `Endpoint`/excess `Periodic` ->
    ///    fork junctions / turn-soft-protected latest turn -> reserved `Periodic`
    /// 3. Logarithmic fork protection weight `1.0 + (hits as f64).ln()` and oldest `commit_order`.
    pub fn oldest_gpu_resident_checkpoint_excluding(
        &self,
        protected_slots: &[i32],
    ) -> Option<(BlockHash, i32)> {
        let quota = self.periodic_reserve_quota();
        let preserve_periodic = quota > 0 && self.gpu_resident_periodic_count() <= quota;
        let soft_min_turn = self.soft_protect_min_turn_epoch();
        self.blocks
            .iter()
            .filter(|(_, b)| {
                b.gpu_resident && b.ckpt_slot >= 0 && !protected_slots.contains(&b.ckpt_slot)
            })
            .min_by(|(&ha, ba), (&hb, bb)| {
                let key = |h: BlockHash, b: &Pool3BlockCheckpoint| {
                    let role = self.block_role(h);
                    let periodic_res = u8::from(preserve_periodic && role == PrefixNodeRole::Periodic);
                    let is_fork = self.is_block_fork(h);
                    let soft = soft_min_turn.is_some_and(|m| self.block_turn_epoch(h) >= m);
                    let bucket = if role == PrefixNodeRole::Superseded {
                        0u8
                    } else if is_fork || soft {
                        2u8
                    } else {
                        1u8
                    };
                    let weight = if is_fork {
                        1.0 + (self.block_hits(h).max(1) as f64).ln()
                    } else {
                        1.0
                    };
                    let order = self.commit_order.get(&h).copied().unwrap_or(0);
                    (periodic_res, bucket, weight.to_bits(), order, b.token_offset, h)
                };
                key(ha, ba).cmp(&key(hb, bb))
            })
            .map(|(&h, b)| (h, b.ckpt_slot))
    }

    pub fn oldest_gpu_resident_checkpoint(&self) -> Option<(BlockHash, i32)> {
        self.oldest_gpu_resident_checkpoint_excluding(&[])
    }

    pub fn contains_block(&self, block_hash: BlockHash) -> bool {
        self.blocks.contains_key(&block_hash)
    }

    pub fn contains_layer(&self, block_hash: BlockHash, layer_idx: u32) -> bool {
        self.gdn_layers.contains_key(&(block_hash, layer_idx))
            || self.ple_layers.contains_key(&(block_hash, layer_idx))
    }

    pub fn contains_layer_kind(
        &self,
        block_hash: BlockHash,
        layer_idx: u32,
        kind: Pool3StateKind,
    ) -> bool {
        match kind {
            Pool3StateKind::GdnSsmAndConv => self.gdn_layers.contains_key(&(block_hash, layer_idx)),
            Pool3StateKind::PleConv => self.ple_layers.contains_key(&(block_hash, layer_idx)),
        }
    }

    /// Lookup a single committed layer checkpoint by exact `(block_hash, layer_idx, kind)`.
    pub fn get_layer_by_kind(
        &self,
        block_hash: BlockHash,
        layer_idx: u32,
        kind: Pool3StateKind,
    ) -> Option<&Pool3LayerCheckpoint> {
        match kind {
            Pool3StateKind::GdnSsmAndConv => self.gdn_layers.get(&(block_hash, layer_idx)),
            Pool3StateKind::PleConv => self.ple_layers.get(&(block_hash, layer_idx)),
        }
    }

    /// Lookup a single committed layer checkpoint by `(block_hash, layer_idx)`
    /// (preferring `GdnSsmAndConv` when a layer carries both GDN and PLE state; use
    /// `get_layer_by_kind` to disambiguate dual-state layers such as Qwen4 layer 1).
    pub fn get_layer(
        &self,
        block_hash: BlockHash,
        layer_idx: u32,
    ) -> Option<&Pool3LayerCheckpoint> {
        self.gdn_layers
            .get(&(block_hash, layer_idx))
            .or_else(|| self.ple_layers.get(&(block_hash, layer_idx)))
    }

    /// Lookup the committed block-level checkpoint manifest for `block_hash`.
    pub fn get_block(&self, block_hash: BlockHash) -> Option<&Pool3BlockCheckpoint> {
        self.blocks.get(&block_hash)
    }

    /// Record whether an external GPU runner (`R2-03` `Pool3GpuCheckpointBank`) currently holds
    /// a real D2H-spilled host-RAM copy of `hash`'s Pool 3 GDN/PLE state.
    pub fn mark_external_host_payload(&mut self, hash: BlockHash, present: bool) -> bool {
        if !self.blocks.contains_key(&hash) {
            self.external_host_payloads.remove(&hash);
            return false;
        }
        if present {
            self.external_host_payloads.insert(hash, true);
            if let Some(manifest) = self.blocks.get_mut(&hash) {
                manifest.cpu_offloaded = true;
            }
        } else {
            self.external_host_payloads.remove(&hash);
        }
        true
    }

    /// Return `true` iff `block_hash` has a committed manifest with >= 1 layer AND either:
    /// - an external GPU runner committed a real D2H host-RAM spill (`mark_external_host_payload`), OR
    /// - every committed GDN/PLE layer carries non-empty in-memory host payload bytes.
    pub fn has_host_payload(&self, block_hash: BlockHash) -> bool {
        let Some(manifest) = self.blocks.get(&block_hash) else {
            return false;
        };
        if self
            .external_host_payloads
            .get(&block_hash)
            .copied()
            .unwrap_or(false)
        {
            return true;
        }
        if manifest.gdn_layer_indices.is_empty() && manifest.ple_layer_indices.is_empty() {
            return false;
        }
        for &l in &manifest.gdn_layer_indices {
            let Some(entry) = self.gdn_layers.get(&(block_hash, l)) else {
                return false;
            };
            let ssm_ok = entry.ssm_bytes == 0
                || entry
                    .ssm_payload
                    .as_ref()
                    .is_some_and(|v| !v.is_empty() && v.len() >= entry.ssm_bytes);
            let conv_ok = entry.conv_bytes == 0
                || entry
                    .conv_payload
                    .as_ref()
                    .is_some_and(|v| !v.is_empty() && v.len() >= entry.conv_bytes);
            if !ssm_ok || !conv_ok || (entry.ssm_payload.is_none() && entry.conv_payload.is_none())
            {
                return false;
            }
        }
        for &l in &manifest.ple_layer_indices {
            let Some(entry) = self.ple_layers.get(&(block_hash, l)) else {
                return false;
            };
            let conv_ok = entry.conv_bytes > 0
                && entry
                    .conv_payload
                    .as_ref()
                    .is_some_and(|v| v.len() >= entry.conv_bytes);
            if !conv_ok {
                return false;
            }
        }
        true
    }

    /// Return `true` iff `block_hash` can safely supply a real Pool 3 checkpoint on restore:
    /// either already live in a GPU `ckpt_slot` (`gpu_resident && ckpt_slot >= 0`) OR backed
    /// by verified non-empty host payload bytes (`has_host_payload`).
    pub fn is_restorable_from_cpu(&self, block_hash: BlockHash) -> bool {
        let Some(manifest) = self.blocks.get(&block_hash) else {
            return false;
        };
        (manifest.gpu_resident && manifest.ckpt_slot >= 0) || self.has_host_payload(block_hash)
    }

    /// Retrieve all committed GDN + PLE per-layer checkpoints for `block_hash` in layer order.
    pub fn restore_block_layers(&self, block_hash: BlockHash) -> Option<Vec<&Pool3LayerCheckpoint>> {
        let manifest = self.blocks.get(&block_hash)?;
        let mut out = Vec::with_capacity(
            manifest.gdn_layer_indices.len() + manifest.ple_layer_indices.len(),
        );
        for &l in &manifest.gdn_layer_indices {
            if let Some(entry) = self.gdn_layers.get(&(block_hash, l)) {
                out.push(entry);
            }
        }
        for &l in &manifest.ple_layer_indices {
            if let Some(entry) = self.ple_layers.get(&(block_hash, l)) {
                out.push(entry);
            }
        }
        Some(out)
    }

    /// Return all committed checkpoint `BlockHash`es indexed at sliding-window `block_index`.
    pub fn blocks_at_window_index(&self, block_index: usize) -> &[BlockHash] {
        self.window_index
            .get(&block_index)
            .map(Vec::as_slice)
            .unwrap_or(&[])
    }

    /// Begin an atomic multi-layer Pool 3 checkpoint transaction for `block_hash`.
    /// Staged layers remain invisible to readers until `commit_atomic_checkpoint` succeeds.
    pub fn begin_atomic_checkpoint(
        &mut self,
        block_hash: BlockHash,
        ckpt_slot: i32,
        token_offset: u32,
        block_index: usize,
    ) {
        self.staged.insert(
            block_hash,
            PendingPool3Checkpoint {
                block_hash,
                ckpt_slot,
                token_offset,
                block_index,
                layers: Vec::with_capacity(
                    self.gdn_layer_indices.len() + self.ple_layer_indices.len(),
                ),
            },
        );
    }

    /// Stage one layer's GDN SSM/Conv or PLE Conv state inside an open atomic transaction.
    #[allow(clippy::too_many_arguments)]
    pub fn stage_layer_state(
        &mut self,
        block_hash: BlockHash,
        layer_idx: u32,
        kind: Pool3StateKind,
        ssm_bytes: usize,
        conv_bytes: usize,
        ssm_payload: Option<Vec<u8>>,
        conv_payload: Option<Vec<u8>>,
    ) -> Result<()> {
        let pending = self.staged.get_mut(&block_hash).ok_or_else(|| {
            Sm75Error::Internal(format!(
                "Pool3 stage_layer_state called without active transaction for hash {block_hash}"
            ))
        })?;
        let ckpt_slot = pending.ckpt_slot;
        let token_offset = pending.token_offset;
        if let Some(existing) = pending
            .layers
            .iter_mut()
            .find(|l| l.layer_idx == layer_idx && l.kind == kind)
        {
            existing.ssm_bytes = ssm_bytes;
            existing.conv_bytes = conv_bytes;
            existing.ssm_payload = ssm_payload;
            existing.conv_payload = conv_payload;
        } else {
            pending.layers.push(Pool3LayerCheckpoint {
                block_hash,
                layer_idx,
                kind,
                ckpt_slot,
                token_offset,
                ssm_bytes,
                conv_bytes,
                ssm_payload,
                conv_payload,
            });
        }
        Ok(())
    }

    /// Abort an uncommitted atomic Pool 3 checkpoint transaction, returning its reserved `ckpt_slot`.
    pub fn abort_atomic_checkpoint(&mut self, block_hash: BlockHash) -> Option<i32> {
        self.staged.remove(&block_hash).map(|p| p.ckpt_slot)
    }

    /// Atomically publish all staged `(block_hash, layer_idx)` entries into the committed index
    /// and sliding-window index. Fails cleanly without partial visibility if empty.
    pub fn commit_atomic_checkpoint(
        &mut self,
        block_hash: BlockHash,
    ) -> Result<Pool3BlockCheckpoint> {
        let pending = self.staged.remove(&block_hash).ok_or_else(|| {
            Sm75Error::Internal(format!(
                "Pool3 commit_atomic_checkpoint missing transaction for hash {block_hash}"
            ))
        })?;
        if pending.layers.is_empty() {
            return Err(Sm75Error::InvalidConfig(format!(
                "Pool3 commit_atomic_checkpoint for hash {block_hash} has 0 staged layers"
            )));
        }
        self.publish_committed(pending)
    }

    /// Single-call atomic save of all per-layer `(block_hash, layer_idx)` entries for `block_hash`.
    pub fn save_checkpoint_atomic(
        &mut self,
        block_hash: BlockHash,
        ckpt_slot: i32,
        token_offset: u32,
        block_index: usize,
        mut layers: Vec<Pool3LayerCheckpoint>,
    ) -> Result<Pool3BlockCheckpoint> {
        if layers.is_empty() {
            return Err(Sm75Error::InvalidConfig(format!(
                "Pool3 save_checkpoint_atomic for hash {block_hash} requires >= 1 layer"
            )));
        }
        for l in &mut layers {
            l.block_hash = block_hash;
            l.ckpt_slot = ckpt_slot;
            l.token_offset = token_offset;
        }
        self.publish_committed(PendingPool3Checkpoint {
            block_hash,
            ckpt_slot,
            token_offset,
            block_index,
            layers,
        })
    }

    /// Fast atomic metadata checkpoint binding all configured GDN + PLE layers to GPU `ckpt_slot`.
    #[allow(clippy::too_many_arguments)]
    pub fn save_metadata_checkpoint(
        &mut self,
        block_hash: BlockHash,
        ckpt_slot: i32,
        token_offset: u32,
        block_index: usize,
        gdn_ssm_bytes_per_layer: usize,
        gdn_conv_bytes_per_layer: usize,
        ple_conv_bytes_per_layer: usize,
    ) -> Pool3BlockCheckpoint {
        let mut layers = Vec::with_capacity(
            self.gdn_layer_indices.len() + self.ple_layer_indices.len(),
        );
        for &l in &self.gdn_layer_indices {
            layers.push(Pool3LayerCheckpoint {
                block_hash,
                layer_idx: l,
                kind: Pool3StateKind::GdnSsmAndConv,
                ckpt_slot,
                token_offset,
                ssm_bytes: gdn_ssm_bytes_per_layer,
                conv_bytes: gdn_conv_bytes_per_layer,
                ssm_payload: None,
                conv_payload: None,
            });
        }
        for &l in &self.ple_layer_indices {
            layers.push(Pool3LayerCheckpoint {
                block_hash,
                layer_idx: l,
                kind: Pool3StateKind::PleConv,
                ckpt_slot,
                token_offset,
                ssm_bytes: 0,
                conv_bytes: ple_conv_bytes_per_layer,
                ssm_payload: None,
                conv_payload: None,
            });
        }
        self.publish_committed(PendingPool3Checkpoint {
            block_hash,
            ckpt_slot,
            token_offset,
            block_index,
            layers,
        })
        .expect("publish_committed cannot fail with valid metadata")
    }

    fn publish_committed(
        &mut self,
        pending: PendingPool3Checkpoint,
    ) -> Result<Pool3BlockCheckpoint> {
        let block_hash = pending.block_hash;
        // Replace any prior committed checkpoint cleanly so no stale layer/window keys remain.
        if self.blocks.contains_key(&block_hash) {
            self.remove_block(block_hash);
        }

        let mut gdn_layer_indices = Vec::new();
        let mut ple_layer_indices = Vec::new();
        for entry in pending.layers {
            let layer_idx = entry.layer_idx;
            match entry.kind {
                Pool3StateKind::GdnSsmAndConv => {
                    if !self.gdn_layers.contains_key(&(block_hash, layer_idx)) {
                        gdn_layer_indices.push(layer_idx);
                    }
                    self.gdn_layers.insert((block_hash, layer_idx), entry);
                }
                Pool3StateKind::PleConv => {
                    if !self.ple_layers.contains_key(&(block_hash, layer_idx)) {
                        ple_layer_indices.push(layer_idx);
                    }
                    self.ple_layers.insert((block_hash, layer_idx), entry);
                }
            }
        }
        gdn_layer_indices.sort_unstable();
        ple_layer_indices.sort_unstable();

        let manifest = Pool3BlockCheckpoint {
            block_hash,
            ckpt_slot: pending.ckpt_slot,
            token_offset: pending.token_offset,
            block_index: pending.block_index,
            gdn_layer_indices,
            ple_layer_indices,
            gpu_resident: pending.ckpt_slot >= 0,
            cpu_offloaded: false,
        };
        self.commit_clock += 1;
        self.commit_order.insert(block_hash, self.commit_clock);
        self.roles.entry(block_hash).or_insert(PrefixNodeRole::Endpoint);
        self.turn_epochs.insert(block_hash, self.current_turn_epoch);
        self.hit_counts.entry(block_hash).or_insert(1);
        self.blocks.insert(block_hash, manifest.clone());
        let win_list = self.window_index.entry(pending.block_index).or_default();
        if !win_list.contains(&block_hash) {
            win_list.push(block_hash);
        }
        Ok(manifest)
    }

    /// Detach the GPU `ckpt_slot` for `block_hash`. If `preserve_cpu_offload` is `true`, retains
    /// the `(block_hash, layer_idx)` metadata/payloads marked `cpu_offloaded = true`; otherwise
    /// deletes all layer entries and window index links immediately.
    pub fn detach_gpu_slot(
        &mut self,
        block_hash: BlockHash,
        preserve_cpu_offload: bool,
    ) -> Option<i32> {
        if !preserve_cpu_offload {
            return self
                .remove_block(block_hash)
                .and_then(|b| (b.ckpt_slot >= 0).then_some(b.ckpt_slot));
        }
        let manifest = self.blocks.get_mut(&block_hash)?;
        let prev_slot = (manifest.ckpt_slot >= 0).then_some(manifest.ckpt_slot);
        manifest.ckpt_slot = -1;
        manifest.gpu_resident = false;
        manifest.cpu_offloaded = true;
        for &l in &manifest.gdn_layer_indices {
            if let Some(entry) = self.gdn_layers.get_mut(&(block_hash, l)) {
                entry.ckpt_slot = -1;
            }
        }
        for &l in &manifest.ple_layer_indices {
            if let Some(entry) = self.ple_layers.get_mut(&(block_hash, l)) {
                entry.ckpt_slot = -1;
            }
        }
        prev_slot
    }

    /// Re-bind a newly allocated GPU `ckpt_slot` to a CPU-offloaded Pool 3 checkpoint on restore.
    pub fn reattach_gpu_slot(&mut self, block_hash: BlockHash, ckpt_slot: i32) -> bool {
        let Some(manifest) = self.blocks.get_mut(&block_hash) else {
            return false;
        };
        manifest.ckpt_slot = ckpt_slot;
        manifest.gpu_resident = ckpt_slot >= 0;
        if ckpt_slot >= 0 {
            self.commit_clock += 1;
            self.commit_order.insert(block_hash, self.commit_clock);
        }
        for &l in &manifest.gdn_layer_indices {
            if let Some(entry) = self.gdn_layers.get_mut(&(block_hash, l)) {
                entry.ckpt_slot = ckpt_slot;
            }
        }
        for &l in &manifest.ple_layer_indices {
            if let Some(entry) = self.ple_layers.get_mut(&(block_hash, l)) {
                entry.ckpt_slot = ckpt_slot;
            }
        }
        true
    }

    /// Clear CPU-offload residency for `block_hash`. If the checkpoint is still GPU-resident,
    /// preserves its manifest, layer entries, and GPU `ckpt_slot` (only setting
    /// `cpu_offloaded = false`) so CPU LRU eviction never leaks an active GPU `ckpt_slot`;
    /// otherwise removes the block completely and returns `true`.
    pub fn clear_cpu_offloaded(&mut self, block_hash: BlockHash) -> bool {
        self.external_host_payloads.remove(&block_hash);
        if let Some(manifest) = self.blocks.get_mut(&block_hash) {
            if manifest.gpu_resident {
                manifest.cpu_offloaded = false;
                return false;
            }
        }
        self.remove_block(block_hash).is_some()
    }

    /// Remove `block_hash` and ALL of its `(block_hash, layer_idx)` entries + window index link.
    pub fn remove_block(&mut self, block_hash: BlockHash) -> Option<Pool3BlockCheckpoint> {
        self.staged.remove(&block_hash);
        self.external_host_payloads.remove(&block_hash);
        self.commit_order.remove(&block_hash);
        self.roles.remove(&block_hash);
        self.is_fork.remove(&block_hash);
        self.turn_epochs.remove(&block_hash);
        self.hit_counts.remove(&block_hash);
        let manifest = self.blocks.remove(&block_hash)?;
        for &l in &manifest.gdn_layer_indices {
            self.gdn_layers.remove(&(block_hash, l));
        }
        for &l in &manifest.ple_layer_indices {
            self.ple_layers.remove(&(block_hash, l));
        }
        if let Some(win_list) = self.window_index.get_mut(&manifest.block_index) {
            if let Some(pos) = win_list.iter().position(|&h| h == block_hash) {
                win_list.swap_remove(pos);
            }
            if win_list.is_empty() {
                self.window_index.remove(&manifest.block_index);
            }
        }
        Some(manifest)
    }

    /// Window-indexed Pool 3 checkpoint lookup supporting `_dflash_window_lookup`:
    /// skips unbacked blocks before `first_required_block` and finds the deepest committed
    /// GDN/PLE checkpoint inside `block_hashes[rel_start..]`.
    pub fn dflash_window_lookup_from(
        &self,
        block_hashes: &[BlockHash],
        start_block_idx: usize,
        first_required_block: usize,
    ) -> Pool3WindowMatch {
        if block_hashes.is_empty() {
            return Pool3WindowMatch::default();
        }
        let rel_start = first_required_block.saturating_sub(start_block_idx);
        if rel_start >= block_hashes.len() {
            return Pool3WindowMatch {
                window_start_block: start_block_idx + block_hashes.len(),
                window_blocks: 0,
                ..Default::default()
            };
        }
        let slice = &block_hashes[rel_start..];
        let mut matched_hashes = Vec::new();
        let mut best_hash = None;
        let mut best_slot = None;
        let mut best_token_offset = 0u32;
        let mut best_layers = Vec::new();

        for &h in slice {
            if let Some(manifest) = self.blocks.get(&h) {
                matched_hashes.push(h);
                best_hash = Some(h);
                best_slot = (manifest.ckpt_slot >= 0).then_some(manifest.ckpt_slot);
                best_token_offset = manifest.token_offset;
                best_layers.clear();
                best_layers.extend_from_slice(&manifest.gdn_layer_indices);
                best_layers.extend_from_slice(&manifest.ple_layer_indices);
            }
        }
        Pool3WindowMatch {
            window_start_block: start_block_idx + rel_start,
            window_blocks: slice.len(),
            hit_blocks: matched_hashes.len(),
            matched_hashes,
            best_checkpoint_hash: best_hash,
            best_checkpoint_slot: best_slot,
            best_token_offset,
            layer_indices: best_layers,
        }
    }

    /// Sliding-window Pool 3 checkpoint lookup over the trailing `window_blocks` blocks.
    pub fn dflash_window_lookup(
        &self,
        block_hashes: &[BlockHash],
        window_blocks: usize,
    ) -> Pool3WindowMatch {
        if block_hashes.is_empty() || window_blocks == 0 {
            return Pool3WindowMatch::default();
        }
        let first_required = block_hashes.len().saturating_sub(window_blocks);
        self.dflash_window_lookup_from(block_hashes, 0, first_required)
    }
}

/* ========================================================================= */
/* Pool 1A SWA-2048 Checkpoint Pool (Muse Native L1 GPU + L2 Host Prefix)    */
/* ========================================================================= */

/// Exact 100% lossless SWA ring wraparound validity condition for Muse Pool 1A:
/// after writing positions `[0 .. written_end)` into a physical ring of capacity
/// `swa_ring_cap` (`2064`), positions `[written_end.saturating_sub(swa_ring_cap) .. written_end)`
/// remain intact at `pos % swa_ring_cap`. Resuming attention at `snap_offset <= written_end`
/// reads historical positions `[snap_offset.saturating_sub(sliding_window - 1) .. snap_offset)`.
/// Therefore the SWA ring snapshot is 100% lossless for resuming at `snap_offset` iff:
/// `snap_offset <= written_end` AND `written_end - swa_ring_cap <= snap_offset - (sliding_window - 1)`.
#[inline]
pub fn is_swa_ring_snapshot_exact_for_offset(
    written_end: usize,
    snap_offset: usize,
    sliding_window: usize,
    swa_ring_cap: usize,
) -> bool {
    if snap_offset == 0 || snap_offset > written_end || swa_ring_cap == 0 {
        return false;
    }
    let window_left = sliding_window.saturating_sub(1);
    let intact_from = written_end.saturating_sub(swa_ring_cap);
    let needed_from = snap_offset.saturating_sub(window_left);
    intact_from <= needed_from
}

/// Committed Pool 1A SWA-2048 checkpoint record bound to a Radix `BlockHash`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SwaCheckpointRecord {
    pub block_hash: BlockHash,
    /// GPU Pool 1A SWA checkpoint slot (`Some(0..pool1a_swa_ckpt_slots)` when L1 GPU resident).
    pub swa_ckpt_slot: Option<u32>,
    /// L2 Host RAM slab slot handle when spilled to pinned Host RAM.
    pub l2_host_slot: Option<usize>,
    /// Exact logical token offset (`(block_index + 1) * logical_page_size`) where this snapshot is lossless.
    pub token_offset: u32,
    /// Logical block index (`token_offset / logical_page_size - 1`).
    pub block_index: usize,
    /// SWA ring logical cursor (`swa_ring_pos`) captured in this snapshot.
    pub swa_ring_pos: u64,
    pub gpu_resident: bool,
    pub cpu_offloaded: bool,
    /// Optional in-memory host payload snapshot (for MockCpu / in-process GPU-backed verification).
    pub host_payload: Option<Vec<u8>>,
}

/// Pool 1A SWA-2048 checkpoint operation emitted into `ExecutionPlan` for Muse GPU runners.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SwaCheckpointOp {
    /// D2D copy live 39-layer `SwaRing(2064)` from `swa_ring_slot` into GPU `swa_ckpt_slot`.
    Save {
        seq_id: u64,
        block_hash: BlockHash,
        swa_ring_slot: i32,
        swa_ckpt_slot: u32,
        token_offset: u32,
    },
    /// Restore committed 39-layer `SwaRing(2064)` from `swa_ckpt_slot` (uploading H2D from L2 Host
    /// RAM first when `from_host_payload == true`) into live `swa_ring_slot` via D2D copy.
    Restore {
        seq_id: u64,
        block_hash: BlockHash,
        swa_ring_slot: i32,
        swa_ckpt_slot: u32,
        token_offset: u32,
        from_host_payload: bool,
    },
    /// Evict GPU `swa_ckpt_slot` previously bound to `block_hash` (spilling D2H to L2 Host RAM
    /// when host spill is enabled).
    Evict {
        block_hash: BlockHash,
        swa_ckpt_slot: u32,
    },
}

/// Pool 1A SWA-2048 Checkpoint Pool tracking L1 GPU slots and L2 Host spill handles keyed by
/// exact `BlockHash` + `token_offset` for 100% lossless Muse-Glimmer prefix caching.
#[derive(Debug, Default)]
pub struct SwaCheckpointPool {
    blocks: AHashMap<BlockHash, SwaCheckpointRecord>,
    /// Tracks blocks whose SWA checkpoint was verified D2H-spilled into an external GPU runner's
    /// bounded L2 Host slab (`MuseSwaCheckpointBank`).
    external_host_payloads: AHashMap<BlockHash, bool>,
    /// Monotonic commit/touch sequence for deterministic LRU slot recycling.
    commit_order: AHashMap<BlockHash, u64>,
    commit_clock: u64,
}

impl SwaCheckpointPool {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn block_count(&self) -> usize {
        self.blocks.len()
    }

    pub fn gpu_resident_count(&self) -> usize {
        self.blocks.values().filter(|b| b.gpu_resident).count()
    }

    pub fn cpu_offloaded_count(&self) -> usize {
        self.blocks.values().filter(|b| b.cpu_offloaded).count()
    }

    pub fn get(&self, block_hash: BlockHash) -> Option<&SwaCheckpointRecord> {
        self.blocks.get(&block_hash)
    }

    pub fn contains_block(&self, block_hash: BlockHash) -> bool {
        self.blocks.contains_key(&block_hash)
    }

    pub fn save_checkpoint(
        &mut self,
        block_hash: BlockHash,
        swa_ckpt_slot: u32,
        token_offset: u32,
        block_index: usize,
        swa_ring_pos: u64,
        host_payload: Option<Vec<u8>>,
    ) -> SwaCheckpointRecord {
        self.commit_clock += 1;
        self.commit_order.insert(block_hash, self.commit_clock);
        let prev_l2 = self.blocks.get(&block_hash).and_then(|b| b.l2_host_slot);
        let prev_cpu = self.blocks.get(&block_hash).is_some_and(|b| b.cpu_offloaded);
        let rec = SwaCheckpointRecord {
            block_hash,
            swa_ckpt_slot: Some(swa_ckpt_slot),
            l2_host_slot: prev_l2,
            token_offset,
            block_index,
            swa_ring_pos,
            gpu_resident: true,
            cpu_offloaded: prev_cpu,
            host_payload,
        };
        self.blocks.insert(block_hash, rec.clone());
        rec
    }

    pub fn touch(&mut self, block_hash: BlockHash) {
        if self.blocks.contains_key(&block_hash) {
            self.commit_clock += 1;
            self.commit_order.insert(block_hash, self.commit_clock);
        }
    }

    pub fn set_l2_host_slot(&mut self, block_hash: BlockHash, l2_host_slot: Option<usize>) {
        if let Some(rec) = self.blocks.get_mut(&block_hash) {
            rec.l2_host_slot = l2_host_slot;
        }
    }

    pub fn mark_external_host_payload(&mut self, hash: BlockHash, present: bool) -> bool {
        if !self.blocks.contains_key(&hash) {
            self.external_host_payloads.remove(&hash);
            return false;
        }
        if present {
            self.external_host_payloads.insert(hash, true);
            if let Some(rec) = self.blocks.get_mut(&hash) {
                rec.cpu_offloaded = true;
            }
        } else {
            self.external_host_payloads.remove(&hash);
        }
        true
    }

    /// True iff `block_hash` has a verified host-side SWA snapshot (either externally committed
    /// D2H spill or non-empty in-memory `host_payload`).
    pub fn has_host_payload(&self, block_hash: BlockHash) -> bool {
        let Some(rec) = self.blocks.get(&block_hash) else {
            return false;
        };
        if self
            .external_host_payloads
            .get(&block_hash)
            .copied()
            .unwrap_or(false)
        {
            return true;
        }
        rec.host_payload.as_ref().is_some_and(|v| !v.is_empty())
    }

    /// True iff `block_hash` can supply an exact lossless SWA snapshot at `expected_token_offset`
    /// from either L1 GPU or verified L2 Host RAM.
    pub fn is_restorable_at_offset(&self, block_hash: BlockHash, expected_token_offset: u32) -> bool {
        let Some(rec) = self.blocks.get(&block_hash) else {
            return false;
        };
        if rec.token_offset != expected_token_offset {
            return false;
        }
        (rec.gpu_resident && rec.swa_ckpt_slot.is_some()) || self.has_host_payload(block_hash)
    }

    /// True iff `block_hash` can supply an exact lossless SWA snapshot from L1 GPU or L2 Host RAM.
    pub fn is_restorable_from_cpu(&self, block_hash: BlockHash) -> bool {
        let Some(rec) = self.blocks.get(&block_hash) else {
            return false;
        };
        (rec.gpu_resident && rec.swa_ckpt_slot.is_some()) || self.has_host_payload(block_hash)
    }

    pub fn gpu_resident_block_hashes_excluding(&self, protected_slots: &[u32]) -> Vec<BlockHash> {
        self.blocks
            .iter()
            .filter_map(|(&h, b)| {
                (b.gpu_resident
                    && b.swa_ckpt_slot
                        .is_some_and(|s| !protected_slots.contains(&s)))
                .then_some(h)
            })
            .collect()
    }

    pub fn oldest_gpu_resident_checkpoint_excluding(
        &self,
        protected_slots: &[u32],
    ) -> Option<(BlockHash, u32)> {
        self.blocks
            .iter()
            .filter_map(|(&h, b)| {
                let slot = b.swa_ckpt_slot.filter(|s| b.gpu_resident && !protected_slots.contains(s))?;
                let order = self.commit_order.get(&h).copied().unwrap_or(0);
                Some(((order, b.token_offset, h), slot))
            })
            .min_by_key(|&(k, _)| k)
            .map(|(k, slot)| (k.2, slot))
    }

    pub fn detach_gpu_slot(
        &mut self,
        block_hash: BlockHash,
        preserve_cpu_offload: bool,
    ) -> Option<u32> {
        if !preserve_cpu_offload {
            return self
                .remove_block(block_hash)
                .and_then(|b| b.swa_ckpt_slot);
        }
        let rec = self.blocks.get_mut(&block_hash)?;
        let prev = rec.swa_ckpt_slot.take();
        rec.gpu_resident = false;
        rec.cpu_offloaded = true;
        prev
    }

    pub fn reattach_gpu_slot(&mut self, block_hash: BlockHash, swa_ckpt_slot: u32) -> bool {
        let Some(rec) = self.blocks.get_mut(&block_hash) else {
            return false;
        };
        rec.swa_ckpt_slot = Some(swa_ckpt_slot);
        rec.gpu_resident = true;
        self.commit_clock += 1;
        self.commit_order.insert(block_hash, self.commit_clock);
        true
    }

    pub fn clear_cpu_offloaded(&mut self, block_hash: BlockHash) -> bool {
        self.external_host_payloads.remove(&block_hash);
        if let Some(rec) = self.blocks.get_mut(&block_hash) {
            rec.l2_host_slot = None;
            if rec.gpu_resident {
                rec.cpu_offloaded = false;
                return false;
            }
        }
        self.remove_block(block_hash).is_some()
    }

    pub fn remove_block(&mut self, block_hash: BlockHash) -> Option<SwaCheckpointRecord> {
        self.external_host_payloads.remove(&block_hash);
        self.commit_order.remove(&block_hash);
        self.blocks.remove(&block_hash)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::capacity::{compute_auto_capacity, KvPoolLayout, DEFAULT_PAGE_SIZE};
    use sm75_core::{KvCacheDType, ModelArch, ParallelTopology, QuantScheme, Sm75Config};

    #[test]
    fn deferred_kv_block_fence_prevents_premature_reuse_and_reclaims_by_epoch() {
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
        let budget = layout.gdn_slot_bytes_per_rank
            + layout.ple_slot_bytes_per_rank
            + layout.decoupled_page_bytes * 3;
        let plan = compute_auto_capacity(&cfg, budget, DEFAULT_PAGE_SIZE).unwrap();
        assert_eq!(plan.pool1_blocks, 3);

        let mut alloc = DecoupledKvAllocator::new(plan);
        let b0 = alloc.alloc_kv_block().unwrap();
        let b1 = alloc.alloc_kv_block().unwrap();
        let b2 = alloc.alloc_kv_block().unwrap();
        assert!(alloc.alloc_kv_block().is_err());

        // Retire b0 at epoch 10 and b1 at epoch 20 (plus b2 out-of-order at epoch 5).
        alloc.free_kv_block_deferred(b0, 10);
        alloc.free_kv_block_deferred(b1, 20);
        alloc.free_kv_block_deferred(b2, 5);
        // Double-retire and immediate free on fenced blocks must be ignored!
        alloc.free_kv_block_deferred(b0, 1);
        alloc.free_kv_block(b0);
        assert_eq!(alloc.retired_kv_block_count(), 3);
        assert_eq!(alloc.free_kv_blocks(), 0);
        assert_eq!(alloc.used_kv_blocks(), 3);
        assert!(alloc.alloc_kv_block().is_err());

        // Epoch 4 reclaims nothing.
        assert_eq!(alloc.reclaim_retired_blocks(4), 0);
        assert_eq!(alloc.free_kv_blocks(), 0);

        // Epoch 10 reclaims b2 (epoch 5) and b0 (epoch 10), keeping b1 (epoch 20) fenced.
        assert_eq!(alloc.reclaim_retired_blocks(10), 2);
        assert_eq!(alloc.retired_kv_block_count(), 1);
        assert_eq!(alloc.free_kv_blocks(), 2);
        assert_eq!(alloc.used_kv_blocks(), 1);
        assert!(alloc.is_kv_block_retired(b1));
        assert!(!alloc.is_kv_block_retired(b0));

        // Epoch 20 reclaims b1.
        assert_eq!(alloc.reclaim_retired_blocks(20), 1);
        assert_eq!(alloc.retired_kv_block_count(), 0);
        assert_eq!(alloc.free_kv_blocks(), 3);
        assert_eq!(alloc.used_kv_blocks(), 0);
    }

    #[test]
    fn take_ple_slot_prevents_concurrent_collision() {
        let cfg = Sm75Config {
            arch: ModelArch::Qwen4Moe35BA3B,
            quant: QuantScheme::Nvfp4Mixed,
            kv_dtype: KvCacheDType::Fp8,
            max_num_seqs: 4,
            max_model_len: -1,
            topology: ParallelTopology {
                tp: 4,
                ep: 4,
                dcp: 2,
                dp: 1,
            },
            ..Default::default()
        };
        let budget = 128 * 1024 * 1024;
        let mut plan = compute_auto_capacity(&cfg, budget, DEFAULT_PAGE_SIZE).unwrap();
        plan.pool4_ple_slots = 4;

        let mut alloc = DecoupledKvAllocator::new(plan);
        assert!(alloc.take_ple_slot(2));
        // Double-reserve of the same slot must fail cleanly.
        assert!(!alloc.take_ple_slot(2));
        assert!(!alloc.take_ple_slot(-1));
        assert!(!alloc.take_ple_slot(4));
        // Sequential allocation must skip already-taken slot 2.
        let s_a = alloc.alloc_ple_slot().unwrap();
        let s_b = alloc.alloc_ple_slot().unwrap();
        let s_c = alloc.alloc_ple_slot().unwrap();
        assert!(alloc.alloc_ple_slot().is_none());
        assert!([s_a, s_b, s_c].iter().all(|&s| s != 2));
        // Once freed, slot 2 can be reserved again.
        alloc.free_ple_slot(2);
        assert!(alloc.take_ple_slot(2));
    }
}
