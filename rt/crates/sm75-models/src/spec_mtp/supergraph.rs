//! Persistent fixed-address GPU/pinned state for the 2-Graph Zero-Sync MTP4 Super-Graph.

use super::{env_mtp_graph_disabled, MTP_SUPERGRAPH_MAX_BATCH};
use crate::spec_gpu::{
    DeviceChainVerifyState, TargetWorkspaceGraphRecord, SPEC_DEVICE_CHAIN_MAX_BATCH,
};
use sm75_core::Result;
use sm75_cuda::{CudaRuntime, DeviceBuffer, PinnedBuffer, ThreadLocalCudaGraph};
use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

/// Persistent fixed-address GPU/pinned state for the 2-Graph Zero-Sync MTP4 Super-Graph
/// (`SyncCompact` + `MTP_DRAFT_GRAPH`) with `pr/07` shared scratch/record tracking and
/// `B=1..4` multi-GPU device-chained verification state.
#[allow(dead_code)]
pub(super) struct Mtp4SuperGraphState {
    // Declared FIRST so CUDA Graph handles / records drop before fixed-address `DeviceBuffer`s.
    pub(super) draft_graph: Mutex<ThreadLocalCudaGraph>,
    pub(super) shared_records: BTreeMap<(usize, usize), TargetWorkspaceGraphRecord>,
    pub(super) enabled: bool,
    pub(super) max_batch: usize,
    pub(super) num_spec_tokens: usize,
    pub(super) d_slot_kv_lens: DeviceBuffer,
    pub(super) d_slot_ring_pos: DeviceBuffer,
    pub(super) d_cur_toks: DeviceBuffer,
    pub(super) d_cur_pos: DeviceBuffer,
    pub(super) d_cur_kv_lens: DeviceBuffer,
    pub(super) d_cur_ring_pos: DeviceBuffer,
    pub(super) d_cur_kv_slots: DeviceBuffer,
    pub(super) d_seq_slots: DeviceBuffer,
    pub(super) d_draft_tokens_out: DeviceBuffer,
    pub(super) d_global_ids: DeviceBuffer,
    pub(super) d_peer_gather: DeviceBuffer,
    pub(super) peer_gather_cap_elems: usize,
    pub(super) d_cur_multi_hidden: DeviceBuffer,
    pub(super) d_next_multi_hidden: DeviceBuffer,
    pub(super) h_draft_tokens_pin: PinnedBuffer,
    pub(super) device_chain: DeviceChainVerifyState,
}

impl Mtp4SuperGraphState {
    pub(super) fn new(
        runtime: &Arc<CudaRuntime>,
        max_seq_slots: usize,
        num_spec_tokens: usize,
        hc_hidden: usize,
        hidden_size: usize,
        world_size: usize,
    ) -> Result<Self> {
        let max_batch = max_seq_slots.clamp(1, MTP_SUPERGRAPH_MAX_BATCH);
        let k_steps = num_spec_tokens.max(1);
        let ws = world_size.max(1);
        let d_slot_kv_lens = runtime.alloc_device(max_seq_slots.max(1) * 4)?;
        let d_slot_ring_pos = runtime.alloc_device(max_seq_slots.max(1) * 4)?;
        let d_cur_toks = runtime.alloc_device(max_batch * 4)?;
        let d_cur_pos = runtime.alloc_device(max_batch * 4)?;
        let d_cur_kv_lens = runtime.alloc_device(max_batch * 4)?;
        let d_cur_ring_pos = runtime.alloc_device(max_batch * 4)?;
        let d_cur_kv_slots = runtime.alloc_device(max_batch * 8)?;
        let d_seq_slots = runtime.alloc_device(max_batch * 4)?;
        let d_draft_tokens_out = runtime.alloc_device(max_batch * k_steps * 4)?;
        let d_global_ids = runtime.alloc_device(max_batch * 4)?;
        let desired_peer_elems = if ws > 1 && ws <= 8 {
            ws.saturating_mul(max_batch).saturating_mul(hidden_size.max(1))
        } else {
            0
        };
        let (d_peer_gather, peer_gather_cap_elems) =
            if desired_peer_elems > 0 && desired_peer_elems.saturating_mul(2) <= (8 << 20) {
                (
                    runtime.alloc_device(desired_peer_elems * 2)?,
                    desired_peer_elems,
                )
            } else {
                (runtime.alloc_device(16)?, 0)
            };
        let d_cur_multi_hidden = runtime.alloc_device(max_batch * hc_hidden * 2)?;
        let d_next_multi_hidden = runtime.alloc_device(max_batch * hc_hidden * 2)?;
        let h_draft_tokens_pin = PinnedBuffer::new(Arc::clone(runtime), max_batch * k_steps * 4)?;
        let draft_graph = Mutex::new(ThreadLocalCudaGraph::new(
            Arc::clone(runtime),
            vec![1, 2, 3, 4, 8],
        ));
        Ok(Self {
            draft_graph,
            shared_records: BTreeMap::new(),
            enabled: !env_mtp_graph_disabled(),
            max_batch,
            num_spec_tokens: k_steps,
            d_slot_kv_lens,
            d_slot_ring_pos,
            d_cur_toks,
            d_cur_pos,
            d_cur_kv_lens,
            d_cur_ring_pos,
            d_cur_kv_slots,
            d_seq_slots,
            d_draft_tokens_out,
            d_global_ids,
            d_peer_gather,
            peer_gather_cap_elems,
            d_cur_multi_hidden,
            d_next_multi_hidden,
            h_draft_tokens_pin,
            device_chain: DeviceChainVerifyState::new(max_batch.min(SPEC_DEVICE_CHAIN_MAX_BATCH)),
        })
    }

    #[inline]
    pub(super) fn record_shared_width(&mut self, batch_size: usize, verify_width: usize, hidden_size: usize) {
        let span = batch_size
            .saturating_mul(verify_width)
            .saturating_mul(hidden_size)
            .saturating_mul(2);
        let rec = self
            .shared_records
            .entry((batch_size, verify_width))
            .or_insert_with(|| TargetWorkspaceGraphRecord::new(batch_size, verify_width, 1, span));
        rec.warmed_up = true;
        rec.replay_count = rec.replay_count.saturating_add(1);
    }

    #[inline]
    pub(super) fn vram_bytes(&self) -> u64 {
        (self.d_slot_kv_lens.len()
            + self.d_slot_ring_pos.len()
            + self.d_cur_toks.len()
            + self.d_cur_pos.len()
            + self.d_cur_kv_lens.len()
            + self.d_cur_ring_pos.len()
            + self.d_cur_kv_slots.len()
            + self.d_seq_slots.len()
            + self.d_draft_tokens_out.len()
            + self.d_global_ids.len()
            + self.d_peer_gather.len()
            + self.d_cur_multi_hidden.len()
            + self.d_next_multi_hidden.len()) as u64
    }
}
