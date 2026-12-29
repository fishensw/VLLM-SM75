//! Restore global pages before the island installs a matching SWA ring.
//! Only the scheduler mutates Radix. CPU slots may be shared across islands.
use super::*;
use sm75_core::{KvBlockDmaOp, KvDmaDirection};

impl KvCacheManager {
    pub fn swa_page_generation(&self, hash: BlockHash) -> Option<u64> {
        let node = self.radix.get(hash)?;
        if node.block_id.is_none() {
            let tag = node.cpu_generation?;
            if !node.in_cpu_offload || self.offload.as_ref()?.ready_generation(hash)? != tag {
                return None;
            }
        }
        Some(node.page_generation)
    }

    /// Reserve without eviction: pending D2H sources and published GPU pages
    /// must remain untouched until all ranks have finished the entire batch.
    pub fn promote_swa_pages(
        &mut self,
        hashes: &[BlockHash],
        bytes: usize,
        dma: impl FnOnce(&[KvBlockDmaOp]) -> Result<Vec<usize>>,
    ) -> bool {
        let missing: Vec<_> = hashes
            .iter()
            .copied()
            .filter(|&h| self.radix.get(h).and_then(|n| n.block_id).is_none())
            .collect();
        if missing.is_empty() {
            return true;
        }
        let Some(store) = self.offload_arc() else {
            return false;
        };
        if !self.external_gpu_dma
            || bytes == 0
            || !self.pending_kv_transfers.is_empty()
            || self.allocator.free_kv_blocks() <= missing.len() as u64
        {
            return false;
        }
        let mut ops = Vec::with_capacity(missing.len());
        for &hash in &missing {
            let Some(slot) = store.pin_restore(hash) else {
                break;
            };
            // Recheck the allocation epoch under a pin, including same-hash ABA.
            if slot.byte_len != bytes
                || slot.host_ptr_addr == 0
                || self.swa_page_generation(hash).is_none()
            {
                store.cancel_reserved_slot(hash);
                break;
            }
            let Ok(bid) = self.allocator.alloc_kv_block() else {
                store.cancel_reserved_slot(hash);
                break;
            };
            ops.push(KvBlockDmaOp {
                direction: KvDmaDirection::CpuToGpu,
                gpu_block_id: bid,
                cpu_slot_idx: slot.cpu_slot_idx,
                host_ptr_addr: slot.host_ptr_addr,
                byte_len: bytes,
                block_hash: hash,
            });
        }
        let ok = ops.len() == missing.len()
            && matches!(dma(&ops), Ok(done) if done.len()==ops.len() && done.iter().all(|&n| n==bytes));
        let mut committed = 0;
        if ok {
            for op in &ops {
                if !matches!(store.commit_restored_slot(op.block_hash, bytes), Ok(true)) {
                    break;
                }
                committed += 1;
            }
        }
        if committed != missing.len() {
            for (i, op) in ops.iter().enumerate() {
                if i >= committed {
                    store.cancel_reserved_slot(op.block_hash);
                }
                self.allocator.free_kv_block(op.gpu_block_id);
            }
            return false;
        }
        for op in &ops {
            self.radix.promote_swa_page(op.block_hash, op.gpu_block_id);
        }
        if let Some(ref m) = self.metrics {
            m.cpu_kv_restored_bytes_total
                .fetch_add((bytes * committed) as u64, Ordering::Relaxed);
        }
        tracing::info!(
            pages = committed,
            bytes,
            "Muse global pages promoted from CPU"
        );
        true
    }
}
