//! Shared zero-copy GPU L1 + lazy-pinned `HostStateSlab` L2 checkpoint banks & KV DMA offset
//! helpers across Qwen4 (30L GDN + optional PLE), Qwen3.8 (48L GDN, closing Drift D3 by retiring
//! 96 paged `Vec<Vec<u8>>` heap allocations + synchronous `stream.synchronize()`), and Muse-Glimmer
//! (39L SWA-2048 K+V ring checkpoints).
//!
//! All L2 host staging uses lazy-pinned `sm75_kvcache::HostStateSlab` (`0 B` pinned at startup,
//! async pinned D2H/H2D DMA with per-slot `CudaEvent` ordering, ZERO per-slot `stream.synchronize()`).

use sm75_core::{Result, Sm75Error};
use sm75_cuda::{CudaEvent, CudaRuntime, CudaStream, DeviceBuffer};
use sm75_kvcache::{HostStateSlab, L2HostSlabPool, L2StateKey, StateLeaseGuard, StateReservation};
use std::collections::{HashMap, VecDeque};
use std::ffi::c_void;
use std::sync::Arc;
use std::time::Instant;

/// Default Pool3 GPU checkpoint spill cap (matches Qwen4's `1024` / TP-scaled default).
pub const DEFAULT_POOL3_MAX_HOST_SPILL_SLOTS: usize = 1024;

/// Resolve Pool3 L1 GPU checkpoint slot cap from `SM75_POOL3_MAX_SLOTS` (`0..=64`).
#[inline]
pub fn resolve_pool3_max_slots(default_slots: usize) -> usize {
    match std::env::var("SM75_POOL3_MAX_SLOTS") {
        Ok(v) => v
            .trim()
            .parse::<usize>()
            .map(|n| n.min(64))
            .unwrap_or(default_slots.min(64)),
        Err(_) => default_slots.min(64),
    }
}

/// Resolve Pool3 L2 lazy-pinned `HostStateSlab` spill slot cap from
/// `SM75_POOL3_MAX_HOST_SPILL_SLOTS` (defaults to TP-scaled `DEFAULT_POOL3_MAX_HOST_SPILL_SLOTS`).
#[inline]
pub fn resolve_pool3_max_host_spill_slots(tp: usize, default_slots: usize) -> usize {
    match std::env::var("SM75_POOL3_MAX_HOST_SPILL_SLOTS") {
        Ok(v) => v.trim().parse::<usize>().unwrap_or(default_slots),
        Err(_) => (default_slots / (tp / 4).max(1)).max(16),
    }
}

/// Compute disjoint host byte offset for rank `rank` inside a KV block CPU-offload DMA buffer
/// (`[rank * payload_per_rank .. (rank + 1) * payload_per_rank)`), validating bounds.
#[inline]
pub fn compute_rank_kv_dma_offset(
    rank: usize,
    payload_per_rank: usize,
    total_host_bytes: usize,
) -> Result<usize> {
    let off = rank.checked_mul(payload_per_rank).ok_or_else(|| {
        Sm75Error::InvalidConfig(format!(
            "KV DMA host offset overflow: rank={rank} * payload={payload_per_rank}"
        ))
    })?;
    let end = off.checked_add(payload_per_rank).ok_or_else(|| {
        Sm75Error::InvalidConfig(format!(
            "KV DMA host end overflow: off={off} + payload={payload_per_rank}"
        ))
    })?;
    if end > total_host_bytes {
        return Err(Sm75Error::InvalidConfig(format!(
            "KV DMA host buffer too small for rank={rank}: need {end} B, got {total_host_bytes} B"
        )));
    }
    Ok(off)
}

/// Lazy-pinned `HostStateSlab` metadata handle for one L2-evicted GPU checkpoint slot.
/// Zero heap `Vec<u8>` allocations; async DMA completion is tracked per slot via `CudaEvent`.
#[derive(Debug)]
pub struct HostSlotSnapshot {
    pub token_offset: i32,
    pub slab_slot: usize,
    pub page_generation: u64,
    pub dma_done_ev: Option<CudaEvent>,
}

/// Lease token pinning an active L1 GPU checkpoint slot or L2 host spill entry against eviction
/// while async DMA or speculative verification is in flight (PR #57).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum StateLeaseToken {
    GpuSlot(usize),
    HostSpill(u64),
}

/// Two-phase atomic staging handle for publishing a checkpoint slot with a monotonic
/// `page_generation` (PR #54). Any failure before [`CheckpointBank::commit_staged`] leaves the
/// slot uncommitted (or explicitly rolled back via [`CheckpointBank::abort_staged`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StagedCheckpointCommit {
    pub ckpt_slot: usize,
    pub token_offset: i32,
    pub block_hash: u64,
    pub page_generation: u64,
}

/// In-flight async D2H spill into the global Manager-owned [`L2HostSlabPool`] (`ClassC`).
///
/// Caller MUST invoke [`Self::finish_commit`] (synchronizing `dma_done_ev` before marking
/// `data_ready = true`) or [`Self::cancel`] on error so uncommitted reservations are never leaked
/// or exposed to readers (PR #57 fail-closed).
#[derive(Debug)]
pub struct PendingL2StateSpill {
    pub reservation: StateReservation,
    pub dma_done_ev: CudaEvent,
    pub copied_bytes: usize,
    pub token_offset: i32,
    pub page_generation: u64,
    started_at: Instant,
}

impl PendingL2StateSpill {
    /// Wait for the D2H DMA event to complete and atomically commit the `ClassC` L2 state slot.
    pub fn finish_commit(self, l2_pool: &L2HostSlabPool) -> Result<bool> {
        if let Err(err) = self.dma_done_ev.synchronize() {
            l2_pool.cancel_reserved_state_slot(self.reservation.key, self.reservation.snapshot_gen);
            return Err(err);
        }
        let elapsed_ns = self.started_at.elapsed().as_nanos().min(u64::MAX as u128) as u64;
        Ok(l2_pool.commit_state_slot(
            self.reservation.key,
            self.reservation.snapshot_gen,
            self.copied_bytes,
            elapsed_ns,
        ))
    }

    /// Fail-closed cancellation of the reserved `ClassC` L2 state slot.
    pub fn cancel(self, l2_pool: &L2HostSlabPool) -> bool {
        l2_pool.cancel_reserved_state_slot(self.reservation.key, self.reservation.snapshot_gen)
    }
}

/// In-flight async H2D restore from the global Manager-owned [`L2HostSlabPool`] (`ClassC`).
///
/// Holds the pinned RAII [`StateLeaseGuard`] until [`Self::finish_and_release`] confirms
/// `dma_done_ev` completion so LRU eviction cannot reclaim or overwrite the host slab mid-DMA.
/// If dropped early on unwind/error, [`Drop`] synchronizes `dma_done_ev` before unpinning `lease`.
#[derive(Debug)]
pub struct PendingL2StateRestore {
    pub lease: StateLeaseGuard,
    pub dma_done_ev: CudaEvent,
    pub ckpt_slot: usize,
    pub page_generation: u64,
    completed: bool,
}

impl PendingL2StateRestore {
    /// Wait for the H2D DMA event to finish and release the RAII [`StateLeaseGuard`].
    pub fn finish_and_release(mut self) -> Result<()> {
        let res = self.dma_done_ev.synchronize();
        self.completed = true;
        res
    }
}

impl Drop for PendingL2StateRestore {
    fn drop(&mut self) {
        if !self.completed {
            let _ = self.dma_done_ev.synchronize();
            self.completed = true;
        }
    }
}

/// Generic bounded single-allocation GPU L1 checkpoint bank + lazy-pinned `HostStateSlab` L2
/// spill cache (`0 B` pinned at startup, async pinned D2H/H2D DMA with per-slot `CudaEvent`
/// synchronization — ZERO heap `Vec<Vec<u8>>` buffers and ZERO per-slot `stream.synchronize()`).
///
/// Const generic `L` specifies the compile-time maximum number of recurrent/SWA layers
/// (e.g. `CheckpointBank<30>` for Qwen4 GDN, `CheckpointBank<48>` for Qwen3.8 GDN,
/// `CheckpointBank<39>` for Muse SWA-2048, or default `CheckpointBank<64>`).
///
/// Each active layer holds up to two per-layer GPU state buffers (`primary[l]` of
/// `primary_slot_bytes` and optional `secondary[l]` of `secondary_slot_bytes` when `> 0`), plus
/// an optional shared auxiliary buffer (`aux_buf` of `aux_slot_bytes`, e.g. Qwen4 Layer-1 PLE
/// Conv1D state):
/// - **Qwen4 GDN + PLE**: `primary` = GDN SSM (`v_h * 128 * 128 * 4`), `secondary` = GDN Conv
///   (`3 * conv_ch * 2`), `aux` = PLE Conv (`9 * 8192 * 2`).
/// - **Qwen3.8 GDN** (fixes Drift D3!): `primary` = GDN SSM, `secondary` = GDN Conv, `aux` = 0.
/// - **Muse SWA-2048**: `primary` = SWA K ring, `secondary` = SWA V ring, `aux` = 0.
pub struct CheckpointBank<const L: usize = 64> {
    num_layers: usize,
    primary_slot_bytes: usize,
    secondary_slot_bytes: usize,
    aux_slot_bytes: usize,
    fallback_key_tag: u64,
    max_slots: usize,
    capacity_slots: usize,
    /// Per-layer primary GPU state bank (`[capacity_slots * primary_slot_bytes]`).
    pub primary: Vec<DeviceBuffer>,
    /// Per-layer secondary GPU state bank (`[capacity_slots * secondary_slot_bytes]`, empty if 0).
    pub secondary: Vec<DeviceBuffer>,
    /// Optional auxiliary GPU state bank (`[capacity_slots * aux_slot_bytes]`, e.g. PLE Conv).
    pub aux: Option<DeviceBuffer>,
    /// Committed `token_offset` for each GPU `ckpt_slot` (`None` = empty / evicted).
    committed_offset: Vec<Option<i32>>,
    /// Block hash (or synthetic slot key) resident in each GPU `ckpt_slot`.
    gpu_slot_hashes: Vec<Option<u64>>,
    /// Monotonic `page_generation` counter (`>= 1` for committed slots, `0` = uncommitted/evicted, PR #54).
    next_generation: u64,
    /// Per-GPU-slot committed `page_generation` (PR #54).
    gpu_slot_generations: Vec<u64>,
    /// Per-GPU-slot active lease pin counts (PR #57).
    gpu_slot_pins: Vec<u32>,
    /// Lazily initialized pinned Host L2 slab (`None` / `0 B` pinned until first spill!).
    host_slab: Option<HostStateSlab>,
    /// Bounded Host-RAM spill index mapping `block_hash` -> `HostStateSlab` slot + DMA event.
    host_spill: HashMap<u64, HostSlotSnapshot>,
    host_spill_lru: VecDeque<u64>,
    /// Active lease pin counts for host-spilled hashes preventing LRU eviction mid-DMA (PR #57).
    host_spill_pins: HashMap<u64, u32>,
    /// Evicted host-spill `block_hash` queue drained by scheduler/manager to prevent split-brain (PR #57).
    pending_evicted_host_hashes: Vec<u64>,
    max_host_spill_slots: usize,
}

impl<const L: usize> std::fmt::Debug for CheckpointBank<L> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CheckpointBank")
            .field("max_compile_layers", &L)
            .field("num_layers", &self.num_layers)
            .field("primary_slot_bytes", &self.primary_slot_bytes)
            .field("secondary_slot_bytes", &self.secondary_slot_bytes)
            .field("aux_slot_bytes", &self.aux_slot_bytes)
            .field("max_slots", &self.max_slots)
            .field("capacity_slots", &self.capacity_slots)
            .field("host_spill_entries", &self.host_spill.len())
            .field("max_host_spill_slots", &self.max_host_spill_slots)
            .finish()
    }
}

impl<const L: usize> CheckpointBank<L> {
    /// Construct a new lazily-allocated GPU + lazy-pinned Host L2 checkpoint bank.
    ///
    /// - `num_layers`: actual layer count (`<= L`).
    /// - `primary_slot_bytes`: per-layer primary GPU buffer bytes per slot (e.g. GDN SSM or SWA K).
    /// - `secondary_slot_bytes`: per-layer secondary GPU buffer bytes per slot (e.g. GDN Conv or SWA V; `0` if unused).
    /// - `aux_slot_bytes`: optional global auxiliary buffer bytes per slot (e.g. Qwen4 PLE Conv; `0` if unused).
    /// - `max_slots`: maximum GPU L1 checkpoint slots (allocated once on first use).
    /// - `max_host_spill_slots`: maximum lazy-pinned `HostStateSlab` L2 spill slots (`0` disables L2 spill).
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        num_layers: usize,
        primary_slot_bytes: usize,
        secondary_slot_bytes: usize,
        aux_slot_bytes: usize,
        max_slots: usize,
        max_host_spill_slots: usize,
    ) -> Self {
        debug_assert!(
            num_layers <= L,
            "CheckpointBank<{L}> num_layers={num_layers} exceeds compile-time bound L={L}"
        );
        Self {
            num_layers: num_layers.min(L),
            primary_slot_bytes,
            secondary_slot_bytes,
            aux_slot_bytes,
            fallback_key_tag: 0x8000_0000_0000_0000u64,
            max_slots,
            capacity_slots: 0,
            primary: Vec::new(),
            secondary: Vec::new(),
            aux: None,
            committed_offset: Vec::new(),
            gpu_slot_hashes: vec![None; max_slots],
            next_generation: 1,
            gpu_slot_generations: vec![0; max_slots],
            gpu_slot_pins: vec![0; max_slots],
            host_slab: None,
            host_spill: HashMap::new(),
            host_spill_lru: VecDeque::new(),
            host_spill_pins: HashMap::new(),
            pending_evicted_host_hashes: Vec::new(),
            max_host_spill_slots,
        }
    }

    /// Customize the synthetic fallback key high-bit tag (e.g. `0x9000_0000_0000_0000` for Muse SWA).
    #[inline]
    pub fn with_fallback_key_tag(mut self, tag: u64) -> Self {
        self.fallback_key_tag = tag;
        self
    }

    /// Convenience constructor for GDN Pool3 checkpoint banks (Qwen4 with PLE or Qwen3.8 without PLE).
    #[allow(clippy::too_many_arguments)]
    pub fn new_gdn(
        num_gdn_layers: usize,
        gdn_v_heads: usize,
        gdn_conv_ch: usize,
        ple_slot_bytes: usize,
        max_slots: usize,
        max_host_spill_slots: usize,
    ) -> Self {
        let ssm_bytes = gdn_v_heads * 128 * 128 * std::mem::size_of::<f32>();
        let conv_bytes = 3 * gdn_conv_ch * std::mem::size_of::<u16>();
        Self::new(
            num_gdn_layers,
            ssm_bytes,
            conv_bytes,
            ple_slot_bytes,
            max_slots,
            max_host_spill_slots,
        )
    }

    /// Convenience constructor for Muse Pool 1A SWA-2048 K+V checkpoint banks.
    pub fn new_swa(
        num_swa_layers: usize,
        swa_ring_cap: usize,
        swa_row_bytes: usize,
        max_slots: usize,
        max_host_spill_slots: usize,
    ) -> Self {
        let seq_ring_bytes = swa_ring_cap.saturating_mul(swa_row_bytes);
        Self::new(
            num_swa_layers,
            seq_ring_bytes,
            seq_ring_bytes,
            0,
            max_slots,
            max_host_spill_slots,
        )
        .with_fallback_key_tag(0x9000_0000_0000_0000u64)
    }

    #[inline(always)]
    pub fn fallback_slot_key(&self, ckpt_slot: usize) -> u64 {
        self.fallback_key_tag | (ckpt_slot as u64)
    }

    #[inline(always)]
    pub fn num_layers(&self) -> usize {
        self.num_layers
    }

    #[inline(always)]
    pub fn max_slots(&self) -> usize {
        self.max_slots
    }

    #[inline(always)]
    pub fn capacity_slots(&self) -> usize {
        self.capacity_slots
    }

    #[inline(always)]
    pub fn primary_slot_bytes(&self) -> usize {
        self.primary_slot_bytes
    }

    #[inline(always)]
    pub fn secondary_slot_bytes(&self) -> usize {
        self.secondary_slot_bytes
    }

    #[inline(always)]
    pub fn aux_slot_bytes(&self) -> usize {
        self.aux_slot_bytes
    }

    /// Exact total bytes of ONE checkpoint slot across all layers + optional auxiliary buffer.
    #[inline(always)]
    pub fn slot_total_bytes(&self) -> usize {
        let per_layer = self
            .primary_slot_bytes
            .saturating_add(self.secondary_slot_bytes);
        self.num_layers
            .saturating_mul(per_layer)
            .saturating_add(self.aux_slot_bytes)
    }

    /// Exact total GPU VRAM bytes required for `slots` L1 checkpoint slots.
    #[inline(always)]
    pub fn bytes_for_slots(&self, slots: usize) -> usize {
        slots.saturating_mul(self.slot_total_bytes())
    }

    /// Number of currently resident L2 host-spilled checkpoints.
    #[inline(always)]
    pub fn host_spill_len(&self) -> usize {
        self.host_spill.len()
    }

    /// Currently allocated pinned host bytes in the lazy `HostStateSlab` (`0` until first spill).
    #[inline]
    pub fn host_pinned_bytes(&self) -> usize {
        self.host_slab
            .as_ref()
            .map_or(0, |s| s.allocated_pinned_bytes())
    }

    #[inline(always)]
    pub fn has_committed(&self, ckpt_slot: usize, expected_offset: i32) -> bool {
        self.committed_offset
            .get(ckpt_slot)
            .copied()
            .flatten()
            .is_some_and(|off| expected_offset < 0 || off == expected_offset)
    }

    #[inline(always)]
    pub fn committed_token_offset(&self, ckpt_slot: usize) -> Option<i32> {
        self.committed_offset.get(ckpt_slot).copied().flatten()
    }

    #[inline(always)]
    pub fn gpu_slot_generation(&self, ckpt_slot: usize) -> u64 {
        self.gpu_slot_generations.get(ckpt_slot).copied().unwrap_or(0)
    }

    #[inline(always)]
    pub fn gpu_slot_matches_generation(&self, ckpt_slot: usize, expected_gen: u64) -> bool {
        expected_gen > 0
            && self.has_committed(ckpt_slot, -1)
            && self.gpu_slot_generation(ckpt_slot) == expected_gen
    }

    #[inline(always)]
    pub fn gpu_slot_matches_hash(&self, ckpt_slot: usize, block_hash: u64) -> bool {
        block_hash != 0
            && self.has_committed(ckpt_slot, -1)
            && self.gpu_slot_hashes.get(ckpt_slot).copied().flatten() == Some(block_hash)
    }

    #[inline(always)]
    pub fn gpu_slot_matches_hash_and_offset(
        &self,
        ckpt_slot: usize,
        block_hash: u64,
        expected_offset: i32,
    ) -> bool {
        block_hash != 0
            && self.has_committed(ckpt_slot, expected_offset)
            && self.gpu_slot_hashes.get(ckpt_slot).copied().flatten() == Some(block_hash)
    }

    #[inline]
    pub fn has_host_spill(&self, block_hash: u64) -> bool {
        block_hash != 0 && self.host_spill.contains_key(&block_hash)
    }

    #[inline]
    pub fn host_spill_token_offset(&self, block_hash: u64) -> Option<i32> {
        (block_hash != 0)
            .then(|| self.host_spill.get(&block_hash).map(|s| s.token_offset))
            .flatten()
    }

    #[inline]
    pub fn host_spill_generation(&self, block_hash: u64) -> Option<u64> {
        (block_hash != 0)
            .then(|| self.host_spill.get(&block_hash).map(|s| s.page_generation))
            .flatten()
    }

    #[inline]
    pub fn is_gpu_slot_pinned(&self, ckpt_slot: usize) -> bool {
        self.gpu_slot_pins.get(ckpt_slot).copied().unwrap_or(0) > 0
    }

    #[inline]
    pub fn is_host_spill_pinned(&self, block_hash: u64) -> bool {
        self.host_spill_pins.get(&block_hash).copied().unwrap_or(0) > 0
    }

    /// Pin an active GPU checkpoint slot against eviction/overwrite until [`Self::unpin_gpu_slot`]
    /// or [`Self::release_lease`] is called (PR #57).
    pub fn pin_gpu_slot(&mut self, ckpt_slot: usize) -> Result<StateLeaseToken> {
        if ckpt_slot >= self.gpu_slot_pins.len() {
            return Err(Sm75Error::InvalidConfig(format!(
                "CheckpointBank::pin_gpu_slot slot={ckpt_slot} out of bounds (max={})",
                self.gpu_slot_pins.len()
            )));
        }
        self.gpu_slot_pins[ckpt_slot] = self.gpu_slot_pins[ckpt_slot].saturating_add(1);
        Ok(StateLeaseToken::GpuSlot(ckpt_slot))
    }

    #[inline]
    pub fn unpin_gpu_slot(&mut self, ckpt_slot: usize) {
        if let Some(cnt) = self.gpu_slot_pins.get_mut(ckpt_slot) {
            *cnt = cnt.saturating_sub(1);
        }
    }

    /// Pin a resident host-spilled checkpoint hash against LRU eviction until
    /// [`Self::unpin_host_spill`] or [`Self::release_lease`] is called (PR #57).
    pub fn pin_host_spill(&mut self, block_hash: u64) -> Result<StateLeaseToken> {
        if block_hash == 0 || !self.host_spill.contains_key(&block_hash) {
            return Err(Sm75Error::InvalidConfig(format!(
                "CheckpointBank::pin_host_spill missing host spill hash=0x{block_hash:016x}"
            )));
        }
        let cnt = self.host_spill_pins.entry(block_hash).or_insert(0);
        *cnt = cnt.saturating_add(1);
        Ok(StateLeaseToken::HostSpill(block_hash))
    }

    #[inline]
    pub fn unpin_host_spill(&mut self, block_hash: u64) {
        if let Some(cnt) = self.host_spill_pins.get_mut(&block_hash) {
            *cnt = cnt.saturating_sub(1);
            if *cnt == 0 {
                self.host_spill_pins.remove(&block_hash);
            }
        }
    }

    #[inline]
    pub fn release_lease(&mut self, token: StateLeaseToken) {
        match token {
            StateLeaseToken::GpuSlot(slot) => self.unpin_gpu_slot(slot),
            StateLeaseToken::HostSpill(hash) => self.unpin_host_spill(hash),
        }
    }

    /// Drain all host-spill `block_hash` keys evicted by LRU since the previous drain (PR #57
    /// scheduler/manager split-brain sync callback).
    #[inline]
    pub fn drain_evicted_host_hashes(&mut self) -> Vec<u64> {
        std::mem::take(&mut self.pending_evicted_host_hashes)
    }

    #[inline]
    pub fn pending_evicted_host_hashes_len(&self) -> usize {
        self.pending_evicted_host_hashes.len()
    }

    /// Allocate the next monotonic non-zero `page_generation` (PR #54).
    #[inline]
    pub fn next_page_generation(&mut self) -> u64 {
        let gen = self.next_generation.max(1);
        self.next_generation = gen.saturating_add(1).max(1);
        gen
    }

    fn touch_host_lru(&mut self, key: u64) {
        if let Some(pos) = self.host_spill_lru.iter().position(|&k| k == key) {
            self.host_spill_lru.remove(pos);
        }
        self.host_spill_lru.push_back(key);
    }

    fn ensure_host_slab(&mut self, runtime: &Arc<CudaRuntime>) -> Result<Option<()>> {
        if self.max_host_spill_slots == 0 {
            return Ok(None);
        }
        let slot_bytes = self.slot_total_bytes();
        if slot_bytes == 0 {
            return Ok(None);
        }
        if self.host_slab.is_none() {
            let slab = HostStateSlab::new(runtime, slot_bytes, self.max_host_spill_slots)?;
            self.host_slab = Some(slab);
        }
        Ok(Some(()))
    }

    fn acquire_slab_slot_for_key(
        &mut self,
        runtime: &Arc<CudaRuntime>,
        key: u64,
    ) -> Result<Option<usize>> {
        if self.ensure_host_slab(runtime)?.is_none() {
            return Ok(None);
        }
        if self.is_host_spill_pinned(key) {
            return Ok(None);
        }
        if let Some(existing) = self.host_spill.remove(&key) {
            if let Some(ev) = existing.dma_done_ev {
                ev.synchronize()?;
            }
            return Ok(Some(existing.slab_slot));
        }
        while self.host_spill.len() >= self.max_host_spill_slots {
            let scan_limit = self.host_spill_lru.len();
            let mut evicted_one = false;
            for _ in 0..scan_limit {
                let Some(cand_key) = self.host_spill_lru.pop_front() else {
                    break;
                };
                if self.is_host_spill_pinned(cand_key) {
                    self.host_spill_lru.push_back(cand_key);
                    continue;
                }
                if let Some(old_entry) = self.host_spill.remove(&cand_key) {
                    if let Some(ev) = old_entry.dma_done_ev {
                        ev.synchronize()?;
                    }
                    if let Some(ref mut slab) = self.host_slab {
                        slab.free_slot(old_entry.slab_slot);
                    }
                    self.pending_evicted_host_hashes.push(cand_key);
                    evicted_one = true;
                    break;
                }
            }
            if !evicted_one {
                // Every resident host spill slot is currently lease-pinned: refuse spill cleanly.
                return Ok(None);
            }
        }
        if let Some(ref mut slab) = self.host_slab {
            return slab.alloc_slot();
        }
        Ok(None)
    }

    /// Lazily allocate the fixed `max_slots` GPU checkpoint bank ONCE (strictly bounded by
    /// `ckpt_slot < max_slots`, zero runtime reallocation / double-buffering OOM).
    pub fn ensure_slot(
        &mut self,
        runtime: &Arc<CudaRuntime>,
        stream: &CudaStream,
        ckpt_slot: usize,
    ) -> Result<()> {
        if self.max_slots == 0 || ckpt_slot >= self.max_slots {
            return Err(Sm75Error::InvalidConfig(format!(
                "CheckpointBank ckpt_slot={ckpt_slot} exceeds max_slots={} (override via SM75_POOL3_MAX_SLOTS)",
                self.max_slots
            )));
        }
        if ckpt_slot < self.capacity_slots {
            return Ok(());
        }
        let cap = self.max_slots;
        let mut new_primary = Vec::with_capacity(self.num_layers);
        let mut new_secondary = if self.secondary_slot_bytes > 0 {
            Vec::with_capacity(self.num_layers)
        } else {
            Vec::new()
        };
        for _ in 0..self.num_layers {
            if self.primary_slot_bytes > 0 {
                let mut p_buf = runtime.alloc_device(cap * self.primary_slot_bytes)?;
                p_buf.zero_async(stream)?;
                new_primary.push(p_buf);
            }
            if self.secondary_slot_bytes > 0 {
                let mut s_buf = runtime.alloc_device(cap * self.secondary_slot_bytes)?;
                s_buf.zero_async(stream)?;
                new_secondary.push(s_buf);
            }
        }
        let new_aux = if self.aux_slot_bytes > 0 {
            let mut a_buf = runtime.alloc_device(cap * self.aux_slot_bytes)?;
            a_buf.zero_async(stream)?;
            Some(a_buf)
        } else {
            None
        };

        self.primary = new_primary;
        self.secondary = new_secondary;
        self.aux = new_aux;
        self.committed_offset = vec![None; cap];
        if self.gpu_slot_hashes.len() < cap {
            self.gpu_slot_hashes.resize(cap, None);
        }
        if self.gpu_slot_generations.len() < cap {
            self.gpu_slot_generations.resize(cap, 0);
        }
        if self.gpu_slot_pins.len() < cap {
            self.gpu_slot_pins.resize(cap, 0);
        }
        self.capacity_slots = cap;
        Ok(())
    }

    /// Pre-register the `block_hash` about to be captured into `ckpt_slot`, immediately clearing
    /// any stale `committed_offset` and `gpu_slot_generations` so a failed or skipped capture
    /// NEVER aliases an older committed checkpoint in that physical GPU slot (PR #53 fail-closed).
    #[inline]
    pub fn register_slot_hash(&mut self, ckpt_slot: usize, block_hash: u64) {
        if ckpt_slot < self.committed_offset.len() {
            self.committed_offset[ckpt_slot] = None;
        }
        if ckpt_slot < self.gpu_slot_generations.len() {
            self.gpu_slot_generations[ckpt_slot] = 0;
        }
        if ckpt_slot < self.gpu_slot_hashes.len() {
            self.gpu_slot_hashes[ckpt_slot] = (block_hash != 0).then_some(block_hash);
        }
    }

    /// Phase-1 of two-phase atomic checkpoint staging (PR #54): clears any stale slot metadata,
    /// reserves a fresh monotonic `page_generation`, and returns a [`StagedCheckpointCommit`]
    /// token that must be passed to [`Self::commit_staged`] once GPU DMA completes.
    pub fn begin_staged_commit(
        &mut self,
        ckpt_slot: usize,
        token_offset: i32,
        block_hash: u64,
    ) -> StagedCheckpointCommit {
        self.register_slot_hash(ckpt_slot, block_hash);
        let page_generation = self.next_page_generation();
        StagedCheckpointCommit {
            ckpt_slot,
            token_offset,
            block_hash,
            page_generation,
        }
    }

    /// Phase-2 of two-phase atomic checkpoint staging (PR #54): publishes `(token_offset,
    /// block_hash, page_generation)` together.
    #[inline]
    pub fn commit_staged(&mut self, staged: StagedCheckpointCommit) {
        self.mark_committed_with_hash_and_generation(
            staged.ckpt_slot,
            staged.token_offset,
            (staged.block_hash != 0).then_some(staged.block_hash),
            Some(staged.page_generation),
        );
    }

    /// Fail-closed rollback of an uncommitted staged checkpoint (PR #54).
    #[inline]
    pub fn abort_staged(&mut self, staged: StagedCheckpointCommit) {
        self.evict(staged.ckpt_slot);
    }

    pub fn mark_committed_with_hash_and_generation(
        &mut self,
        ckpt_slot: usize,
        token_offset: i32,
        block_hash: Option<u64>,
        page_generation: Option<u64>,
    ) {
        let gen = page_generation
            .filter(|&g| g > 0)
            .unwrap_or_else(|| self.next_page_generation());
        if gen >= self.next_generation {
            self.next_generation = gen.saturating_add(1).max(1);
        }
        if ckpt_slot < self.committed_offset.len() {
            self.committed_offset[ckpt_slot] = Some(token_offset);
        }
        if ckpt_slot < self.gpu_slot_generations.len() {
            self.gpu_slot_generations[ckpt_slot] = gen;
        }
        if ckpt_slot < self.gpu_slot_hashes.len() {
            if let Some(h) = block_hash.filter(|&h| h != 0) {
                self.gpu_slot_hashes[ckpt_slot] = Some(h);
            } else if self.gpu_slot_hashes[ckpt_slot].is_none() {
                self.gpu_slot_hashes[ckpt_slot] = Some(self.fallback_slot_key(ckpt_slot));
            }
        }
    }

    #[inline]
    pub fn mark_committed_with_hash(
        &mut self,
        ckpt_slot: usize,
        token_offset: i32,
        block_hash: Option<u64>,
    ) {
        self.mark_committed_with_hash_and_generation(ckpt_slot, token_offset, block_hash, None);
    }

    #[inline]
    pub fn mark_committed(&mut self, ckpt_slot: usize, token_offset: i32) {
        self.mark_committed_with_hash(ckpt_slot, token_offset, None);
    }

    #[inline]
    pub fn evict(&mut self, ckpt_slot: usize) {
        if ckpt_slot < self.committed_offset.len() {
            self.committed_offset[ckpt_slot] = None;
        }
        if ckpt_slot < self.gpu_slot_hashes.len() {
            self.gpu_slot_hashes[ckpt_slot] = None;
        }
        if ckpt_slot < self.gpu_slot_generations.len() {
            self.gpu_slot_generations[ckpt_slot] = 0;
        }
    }

    /// Lease-aware GPU slot eviction: returns `false` without clearing if `ckpt_slot` is pinned.
    #[inline]
    pub fn try_evict(&mut self, ckpt_slot: usize) -> bool {
        if self.is_gpu_slot_pinned(ckpt_slot) {
            return false;
        }
        self.evict(ckpt_slot);
        true
    }

    /// Explicitly evict a single host-spilled entry (refuses if lease-pinned).
    pub fn evict_host_spill(&mut self, block_hash: u64) -> Result<bool> {
        if block_hash == 0 || self.is_host_spill_pinned(block_hash) {
            return Ok(false);
        }
        let Some(entry) = self.host_spill.remove(&block_hash) else {
            return Ok(false);
        };
        if let Some(pos) = self.host_spill_lru.iter().position(|&k| k == block_hash) {
            self.host_spill_lru.remove(pos);
        }
        if let Some(ev) = entry.dma_done_ev {
            ev.synchronize()?;
        }
        if let Some(ref mut slab) = self.host_slab {
            slab.free_slot(entry.slab_slot);
        }
        self.pending_evicted_host_hashes.push(block_hash);
        Ok(true)
    }

    /// Spill an occupied GPU `ckpt_slot` into a lazy-pinned `HostStateSlab` L2 slot via async
    /// pinned D2H DMA + `CudaEvent` (ZERO heap `Vec<u8>` allocations, ZERO `stream.synchronize()`).
    pub fn spill_slot_to_host(
        &mut self,
        runtime: &Arc<CudaRuntime>,
        stream: &CudaStream,
        block_hash: Option<u64>,
        ckpt_slot: usize,
    ) -> Result<bool> {
        let Some(token_offset) = self.committed_offset.get(ckpt_slot).copied().flatten() else {
            self.evict(ckpt_slot);
            return Ok(false);
        };
        if ckpt_slot >= self.capacity_slots {
            self.evict(ckpt_slot);
            return Ok(false);
        }
        let page_generation = {
            let g = self.gpu_slot_generation(ckpt_slot);
            if g > 0 { g } else { self.next_page_generation() }
        };
        let spill_key = block_hash
            .filter(|&h| h != 0)
            .or_else(|| self.gpu_slot_hashes.get(ckpt_slot).copied().flatten())
            .unwrap_or_else(|| self.fallback_slot_key(ckpt_slot));

        if self.max_host_spill_slots > 0 && self.slot_total_bytes() > 0 {
            if let Some(slab_slot) = self.acquire_slab_slot_for_key(runtime, spill_key)? {
                let base_addr = self
                    .host_slab
                    .as_ref()
                    .and_then(|s| s.slot_host_ptr_addr(slab_slot))
                    .ok_or_else(|| {
                        Sm75Error::Internal(format!(
                            "HostStateSlab missing pinned pointer for slot {slab_slot}"
                        ))
                    })?;
                let p_b = self.primary_slot_bytes;
                let s_b = self.secondary_slot_bytes;
                let mut off = 0usize;
                let dma_res: Result<()> = (|| unsafe {
                    for l in 0..self.num_layers {
                        if p_b > 0 {
                            let src = (self.primary[l].as_ptr() as *const u8)
                                .add(ckpt_slot * p_b)
                                as *const c_void;
                            let dst =
                                std::slice::from_raw_parts_mut((base_addr + off) as *mut u8, p_b);
                            runtime.memcpy_d2h_async(dst, src, stream)?;
                            off += p_b;
                        }
                        if s_b > 0 {
                            let src = (self.secondary[l].as_ptr() as *const u8)
                                .add(ckpt_slot * s_b)
                                as *const c_void;
                            let dst =
                                std::slice::from_raw_parts_mut((base_addr + off) as *mut u8, s_b);
                            runtime.memcpy_d2h_async(dst, src, stream)?;
                            off += s_b;
                        }
                    }
                    if let Some(ref aux_buf) = self.aux {
                        let a_b = self.aux_slot_bytes;
                        let src = (aux_buf.as_ptr() as *const u8).add(ckpt_slot * a_b)
                            as *const c_void;
                        let dst =
                            std::slice::from_raw_parts_mut((base_addr + off) as *mut u8, a_b);
                        runtime.memcpy_d2h_async(dst, src, stream)?;
                    }
                    Ok(())
                })();
                if let Err(err) = dma_res {
                    if let Some(ref mut slab) = self.host_slab {
                        slab.free_slot(slab_slot);
                    }
                    return Err(err);
                }
                let ev = runtime.create_event()?;
                ev.record(stream)?;
                self.host_spill.insert(
                    spill_key,
                    HostSlotSnapshot {
                        token_offset,
                        slab_slot,
                        page_generation,
                        dma_done_ev: Some(ev),
                    },
                );
                self.touch_host_lru(spill_key);
            }
        }
        self.evict(ckpt_slot);
        Ok(true)
    }

    /// Spill `ckpt_slot` to host L2 and immediately return `(spilled, newly_evicted_host_hashes)`
    /// so the caller/manager can clear evicted entries from its state index (PR #57).
    pub fn spill_slot_to_host_tracking_evictions(
        &mut self,
        runtime: &Arc<CudaRuntime>,
        stream: &CudaStream,
        block_hash: Option<u64>,
        ckpt_slot: usize,
    ) -> Result<(bool, Vec<u64>)> {
        let spilled = self.spill_slot_to_host(runtime, stream, block_hash, ckpt_slot)?;
        let evicted = self.drain_evicted_host_hashes();
        Ok((spilled, evicted))
    }

    /// Restore a lazy-pinned `HostStateSlab` L2 checkpoint (`block_hash` or slot fallback key)
    /// into GPU `ckpt_slot` with fail-closed `expected_offset` verification (PR #53).
    ///
    /// When `expected_offset` is `Some(exp)` with `exp >= 0` and the host snapshot's recorded
    /// `token_offset != exp`, returns `Ok(false)` BEFORE issuing any H2D DMA or mutating GPU state.
    pub fn restore_host_to_gpu_slot_checked(
        &mut self,
        runtime: &Arc<CudaRuntime>,
        stream: &CudaStream,
        block_hash: Option<u64>,
        ckpt_slot: usize,
        expected_offset: Option<i32>,
    ) -> Result<bool> {
        let key = block_hash
            .filter(|&h| h != 0)
            .unwrap_or_else(|| self.fallback_slot_key(ckpt_slot));
        let Some((token_offset, slab_slot, page_generation)) = self
            .host_spill
            .get(&key)
            .map(|s| (s.token_offset, s.slab_slot, s.page_generation))
        else {
            return Ok(false);
        };
        if let Some(exp) = expected_offset {
            if exp >= 0 && token_offset != exp {
                return Ok(false);
            }
        }
        if self.is_gpu_slot_pinned(ckpt_slot) {
            return Err(Sm75Error::Internal(format!(
                "CheckpointBank restore refused: GPU ckpt_slot={ckpt_slot} is lease-pinned"
            )));
        }
        self.ensure_slot(runtime, stream, ckpt_slot)?;
        if let Some(entry) = self.host_spill.get(&key) {
            if let Some(ref ev) = entry.dma_done_ev {
                stream.wait_event(ev)?;
            }
        }
        let base_addr = self
            .host_slab
            .as_ref()
            .and_then(|s| s.slot_host_ptr_addr(slab_slot))
            .ok_or_else(|| {
                Sm75Error::Internal(format!(
                    "HostStateSlab missing pinned pointer for restore slot {slab_slot}"
                ))
            })?;
        // Invalidate previous GPU slot metadata before issuing H2D DMA so any mid-copy failure
        // leaves the slot fail-closed uncommitted.
        self.register_slot_hash(ckpt_slot, key);
        let p_b = self.primary_slot_bytes;
        let s_b = self.secondary_slot_bytes;
        let mut off = 0usize;
        unsafe {
            for l in 0..self.num_layers {
                if p_b > 0 {
                    let dst = (self.primary[l].raw_mut_ptr() as *mut u8).add(ckpt_slot * p_b)
                        as *mut c_void;
                    let src = std::slice::from_raw_parts((base_addr + off) as *const u8, p_b);
                    runtime.memcpy_h2d_async(dst, src, stream)?;
                    off += p_b;
                }
                if s_b > 0 {
                    let dst = (self.secondary[l].raw_mut_ptr() as *mut u8).add(ckpt_slot * s_b)
                        as *mut c_void;
                    let src = std::slice::from_raw_parts((base_addr + off) as *const u8, s_b);
                    runtime.memcpy_h2d_async(dst, src, stream)?;
                    off += s_b;
                }
            }
            if let Some(ref aux_buf) = self.aux {
                let a_b = self.aux_slot_bytes;
                let dst =
                    (aux_buf.raw_mut_ptr() as *mut u8).add(ckpt_slot * a_b) as *mut c_void;
                let src = std::slice::from_raw_parts((base_addr + off) as *const u8, a_b);
                runtime.memcpy_h2d_async(dst, src, stream)?;
            }
        }
        let ev = runtime.create_event()?;
        ev.record(stream)?;
        if let Some(entry) = self.host_spill.get_mut(&key) {
            entry.dma_done_ev = Some(ev);
        }
        self.mark_committed_with_hash_and_generation(
            ckpt_slot,
            token_offset,
            Some(key),
            Some(page_generation),
        );
        self.touch_host_lru(key);
        Ok(true)
    }

    /// Restore a lazy-pinned `HostStateSlab` L2 checkpoint (`block_hash` or slot fallback key)
    /// into GPU `ckpt_slot` via async pinned H2D DMA + `CudaEvent` ordering (ZERO `stream.synchronize()`).
    #[inline]
    pub fn restore_host_to_gpu_slot(
        &mut self,
        runtime: &Arc<CudaRuntime>,
        stream: &CudaStream,
        block_hash: Option<u64>,
        ckpt_slot: usize,
    ) -> Result<bool> {
        self.restore_host_to_gpu_slot_checked(runtime, stream, block_hash, ckpt_slot, None)
    }

    /// Zero-split-brain Manager-owned L2 DMA hook (PR #57): copy committed GPU `ckpt_slot` into
    /// an externally managed pinned host buffer (`host_ptr_addr`, `byte_len >= slot_total_bytes`)
    /// without allocating any worker-private `HostStateSlab`.
    ///
    /// Returns `Ok(Some((token_offset, copied_bytes, page_generation, dma_done_ev)))` when the
    /// slot was committed and DMA was enqueued, or `Ok(None)` if `ckpt_slot` had no committed data.
    #[allow(clippy::too_many_arguments)]
    pub fn spill_slot_to_external_host_ptr(
        &mut self,
        runtime: &Arc<CudaRuntime>,
        stream: &CudaStream,
        ckpt_slot: usize,
        host_ptr_addr: usize,
        byte_len: usize,
        evict_gpu_slot: bool,
    ) -> Result<Option<(i32, usize, u64, CudaEvent)>> {
        let Some(token_offset) = self.committed_offset.get(ckpt_slot).copied().flatten() else {
            if evict_gpu_slot {
                self.evict(ckpt_slot);
            }
            return Ok(None);
        };
        if ckpt_slot >= self.capacity_slots {
            return Ok(None);
        }
        let required = self.slot_total_bytes();
        if required == 0 || host_ptr_addr == 0 || byte_len < required {
            return Err(Sm75Error::InvalidConfig(format!(
                "CheckpointBank external spill buffer invalid: ptr=0x{host_ptr_addr:x} len={byte_len} need={required}"
            )));
        }
        let page_generation = {
            let g = self.gpu_slot_generation(ckpt_slot);
            if g > 0 { g } else { self.next_page_generation() }
        };
        let p_b = self.primary_slot_bytes;
        let s_b = self.secondary_slot_bytes;
        let mut off = 0usize;
        unsafe {
            for l in 0..self.num_layers {
                if p_b > 0 {
                    let src = (self.primary[l].as_ptr() as *const u8).add(ckpt_slot * p_b)
                        as *const c_void;
                    let dst =
                        std::slice::from_raw_parts_mut((host_ptr_addr + off) as *mut u8, p_b);
                    runtime.memcpy_d2h_async(dst, src, stream)?;
                    off += p_b;
                }
                if s_b > 0 {
                    let src = (self.secondary[l].as_ptr() as *const u8).add(ckpt_slot * s_b)
                        as *const c_void;
                    let dst =
                        std::slice::from_raw_parts_mut((host_ptr_addr + off) as *mut u8, s_b);
                    runtime.memcpy_d2h_async(dst, src, stream)?;
                    off += s_b;
                }
            }
            if let Some(ref aux_buf) = self.aux {
                let a_b = self.aux_slot_bytes;
                let src =
                    (aux_buf.as_ptr() as *const u8).add(ckpt_slot * a_b) as *const c_void;
                let dst =
                    std::slice::from_raw_parts_mut((host_ptr_addr + off) as *mut u8, a_b);
                runtime.memcpy_d2h_async(dst, src, stream)?;
                off += a_b;
            }
        }
        let ev = runtime.create_event()?;
        ev.record(stream)?;
        if evict_gpu_slot {
            self.evict(ckpt_slot);
        }
        Ok(Some((token_offset, off, page_generation, ev)))
    }

    /// Zero-split-brain Manager-owned L2 DMA hook (PR #57): restore an externally managed pinned
    /// host buffer (`host_ptr_addr`, `byte_len >= slot_total_bytes`) directly into GPU `ckpt_slot`.
    #[allow(clippy::too_many_arguments)]
    pub fn restore_external_host_ptr_to_gpu_slot(
        &mut self,
        runtime: &Arc<CudaRuntime>,
        stream: &CudaStream,
        ckpt_slot: usize,
        host_ptr_addr: usize,
        byte_len: usize,
        token_offset: i32,
        block_hash: Option<u64>,
        page_generation: Option<u64>,
    ) -> Result<CudaEvent> {
        let required = self.slot_total_bytes();
        if required == 0 || host_ptr_addr == 0 || byte_len < required {
            return Err(Sm75Error::InvalidConfig(format!(
                "CheckpointBank external restore buffer invalid: ptr=0x{host_ptr_addr:x} len={byte_len} need={required}"
            )));
        }
        if self.is_gpu_slot_pinned(ckpt_slot) {
            return Err(Sm75Error::Internal(format!(
                "CheckpointBank external restore refused: GPU ckpt_slot={ckpt_slot} is lease-pinned"
            )));
        }
        self.ensure_slot(runtime, stream, ckpt_slot)?;
        self.register_slot_hash(ckpt_slot, block_hash.unwrap_or(0));
        let p_b = self.primary_slot_bytes;
        let s_b = self.secondary_slot_bytes;
        let mut off = 0usize;
        unsafe {
            for l in 0..self.num_layers {
                if p_b > 0 {
                    let dst = (self.primary[l].raw_mut_ptr() as *mut u8).add(ckpt_slot * p_b)
                        as *mut c_void;
                    let src =
                        std::slice::from_raw_parts((host_ptr_addr + off) as *const u8, p_b);
                    runtime.memcpy_h2d_async(dst, src, stream)?;
                    off += p_b;
                }
                if s_b > 0 {
                    let dst = (self.secondary[l].raw_mut_ptr() as *mut u8).add(ckpt_slot * s_b)
                        as *mut c_void;
                    let src =
                        std::slice::from_raw_parts((host_ptr_addr + off) as *const u8, s_b);
                    runtime.memcpy_h2d_async(dst, src, stream)?;
                    off += s_b;
                }
            }
            if let Some(ref aux_buf) = self.aux {
                let a_b = self.aux_slot_bytes;
                let dst =
                    (aux_buf.raw_mut_ptr() as *mut u8).add(ckpt_slot * a_b) as *mut c_void;
                let src =
                    std::slice::from_raw_parts((host_ptr_addr + off) as *const u8, a_b);
                runtime.memcpy_h2d_async(dst, src, stream)?;
            }
        }
        let ev = runtime.create_event()?;
        ev.record(stream)?;
        self.mark_committed_with_hash_and_generation(
            ckpt_slot,
            token_offset,
            block_hash,
            page_generation,
        );
        Ok(ev)
    }

    /// Direct `ClassC` async spill into the global [`L2HostSlabPool`] (PR #57 zero-split-brain).
    ///
    /// Cancels the reservation fail-closed on any DMA failure so uncommitted slots never leak.
    #[allow(clippy::too_many_arguments)]
    pub fn spill_slot_to_l2_pool_async(
        &mut self,
        runtime: &Arc<CudaRuntime>,
        stream: &CudaStream,
        l2_pool: &L2HostSlabPool,
        key: L2StateKey,
        ckpt_slot: usize,
        owner_island: usize,
        mirrored_in_l1: bool,
        evict_gpu_slot: bool,
    ) -> Result<Option<PendingL2StateSpill>> {
        if !self.has_committed(ckpt_slot, -1) || ckpt_slot >= self.capacity_slots {
            if evict_gpu_slot {
                self.evict(ckpt_slot);
            }
            return Ok(None);
        }
        let required = self.slot_total_bytes();
        let Some(reservation) =
            l2_pool.reserve_state_slot(key, required, owner_island, mirrored_in_l1)?
        else {
            return Ok(None);
        };
        let started_at = Instant::now();
        match self.spill_slot_to_external_host_ptr(
            runtime,
            stream,
            ckpt_slot,
            reservation.host_ptr_addr,
            reservation.byte_len,
            evict_gpu_slot,
        ) {
            Ok(Some((token_offset, copied_bytes, page_generation, dma_done_ev))) => {
                Ok(Some(PendingL2StateSpill {
                    reservation,
                    dma_done_ev,
                    copied_bytes,
                    token_offset,
                    page_generation,
                    started_at,
                }))
            }
            Ok(None) => {
                l2_pool.cancel_reserved_state_slot(reservation.key, reservation.snapshot_gen);
                Ok(None)
            }
            Err(err) => {
                l2_pool.cancel_reserved_state_slot(reservation.key, reservation.snapshot_gen);
                Err(err)
            }
        }
    }

    /// Direct `ClassC` async restore from the global [`L2HostSlabPool`] (PR #57 zero-split-brain).
    ///
    /// Acquires a pinned [`StateLeaseGuard`] and returns [`PendingL2StateRestore`] which keeps
    /// the host slab pinned until `finish_and_release()` waits on the H2D `CudaEvent`.
    #[allow(clippy::too_many_arguments)]
    pub fn restore_l2_pool_to_gpu_slot_async(
        &mut self,
        runtime: &Arc<CudaRuntime>,
        stream: &CudaStream,
        l2_pool: &Arc<L2HostSlabPool>,
        key: L2StateKey,
        ckpt_slot: usize,
        reader_island: usize,
    ) -> Result<Option<PendingL2StateRestore>> {
        let Some(lease) = l2_pool.acquire_state_lease(key, reader_island) else {
            return Ok(None);
        };
        let dma_done_ev = self.restore_external_host_ptr_to_gpu_slot(
            runtime,
            stream,
            ckpt_slot,
            lease.host_ptr_addr,
            lease.payload_len,
            key.token_offset as i32,
            Some(key.block_hash),
            Some(lease.snapshot_gen),
        )?;
        let page_generation = self.gpu_slot_generation(ckpt_slot);
        Ok(Some(PendingL2StateRestore {
            lease,
            dma_done_ev,
            ckpt_slot,
            page_generation,
            completed: false,
        }))
    }
}

/// Synchronized DFlash2 draft ring checkpoint entry paired with a Muse SWA checkpoint slot via
/// matching `(block_hash, token_offset, page_generation)` (PR #54).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DFlash2DraftRingSnapshot {
    pub block_hash: u64,
    pub token_offset: u32,
    pub ctx_len: u32,
    pub page_generation: u64,
    pub swa_ckpt_slot: i32,
    /// Optional serialized draft-ring KV payload (populated when raw ring DMA bridge is attached).
    pub ring_payload: Vec<u8>,
}

/// Bounded LRU + lease-pinned checkpoint store for Muse DFlash2 draft rings synchronized
/// atomically with `MuseSwaCheckpointBank` via `page_generation` (PR #54 / PR #57).
#[derive(Debug)]
pub struct DFlash2DraftRingCheckpointStore {
    max_entries: usize,
    entries: HashMap<u64, DFlash2DraftRingSnapshot>,
    lru: VecDeque<u64>,
    pins: HashMap<u64, u32>,
    pending_evicted_hashes: Vec<u64>,
}

impl DFlash2DraftRingCheckpointStore {
    pub fn new(max_entries: usize) -> Self {
        Self {
            max_entries,
            entries: HashMap::new(),
            lru: VecDeque::new(),
            pins: HashMap::new(),
            pending_evicted_hashes: Vec::new(),
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    #[inline]
    pub fn max_entries(&self) -> usize {
        self.max_entries
    }

    #[inline]
    pub fn is_pinned(&self, block_hash: u64) -> bool {
        self.pins.get(&block_hash).copied().unwrap_or(0) > 0
    }

    pub fn pin(&mut self, block_hash: u64) -> bool {
        if block_hash == 0 || !self.entries.contains_key(&block_hash) {
            return false;
        }
        let cnt = self.pins.entry(block_hash).or_insert(0);
        *cnt = cnt.saturating_add(1);
        true
    }

    pub fn unpin(&mut self, block_hash: u64) {
        if let Some(cnt) = self.pins.get_mut(&block_hash) {
            *cnt = cnt.saturating_sub(1);
            if *cnt == 0 {
                self.pins.remove(&block_hash);
            }
        }
    }

    #[inline]
    pub fn drain_evicted_hashes(&mut self) -> Vec<u64> {
        std::mem::take(&mut self.pending_evicted_hashes)
    }

    fn touch_lru(&mut self, hash: u64) {
        if let Some(pos) = self.lru.iter().position(|&h| h == hash) {
            self.lru.remove(pos);
        }
        self.lru.push_back(hash);
    }

    /// Capture/replace a DFlash2 draft ring snapshot paired with `page_generation`.
    /// Returns `false` if `max_entries == 0`, `block_hash == 0`, or all slots are lease-pinned.
    pub fn capture(&mut self, snap: DFlash2DraftRingSnapshot) -> bool {
        if self.max_entries == 0 || snap.block_hash == 0 {
            return false;
        }
        let hash = snap.block_hash;
        if self.is_pinned(hash) {
            return false;
        }
        if !self.entries.contains_key(&hash) {
            while self.entries.len() >= self.max_entries {
                let scan = self.lru.len();
                let mut evicted = false;
                for _ in 0..scan {
                    let Some(cand) = self.lru.pop_front() else {
                        break;
                    };
                    if self.is_pinned(cand) {
                        self.lru.push_back(cand);
                        continue;
                    }
                    if self.entries.remove(&cand).is_some() {
                        self.pending_evicted_hashes.push(cand);
                        evicted = true;
                        break;
                    }
                }
                if !evicted {
                    return false;
                }
            }
        }
        self.entries.insert(hash, snap);
        self.touch_lru(hash);
        true
    }

    /// Fail-closed restore lookup checking `token_offset` and optional `expected_generation`.
    pub fn restore_checked(
        &mut self,
        block_hash: u64,
        expected_offset: u32,
        expected_generation: Option<u64>,
    ) -> Option<&DFlash2DraftRingSnapshot> {
        let valid = self.entries.get(&block_hash).is_some_and(|s| {
            s.token_offset == expected_offset
                && expected_generation.map_or(true, |g| g == 0 || s.page_generation == g)
        });
        if !valid {
            return None;
        }
        self.touch_lru(block_hash);
        self.entries.get(&block_hash)
    }

    /// Evict by `block_hash` (refuses if lease-pinned).
    pub fn evict(&mut self, block_hash: u64) -> bool {
        if block_hash == 0 || self.is_pinned(block_hash) {
            return false;
        }
        if self.entries.remove(&block_hash).is_some() {
            if let Some(pos) = self.lru.iter().position(|&h| h == block_hash) {
                self.lru.remove(pos);
            }
            self.pending_evicted_hashes.push(block_hash);
            return true;
        }
        false
    }

    /// Evict any entry bound to `swa_ckpt_slot` (unless lease-pinned).
    pub fn evict_by_swa_slot(&mut self, swa_ckpt_slot: i32) -> usize {
        let victim_hashes: Vec<u64> = self
            .entries
            .iter()
            .filter_map(|(&h, s)| {
                (s.swa_ckpt_slot == swa_ckpt_slot && !self.is_pinned(h)).then_some(h)
            })
            .collect();
        let mut count = 0usize;
        for h in victim_hashes {
            if self.evict(h) {
                count += 1;
            }
        }
        count
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use sm75_cuda::DEFAULT_MOCK_T10_MEM_BYTES;

    #[test]
    fn checkpoint_bank_pinned_host_slab_spill_and_restore_roundtrip() {
        let rt = CudaRuntime::new_mock(1, DEFAULT_MOCK_T10_MEM_BYTES);
        let stream = rt.create_stream().unwrap();
        // 4-layer bank simulating Qwen3.8 GDN with lazy-pinned HostStateSlab L2 spill.
        let mut bank: CheckpointBank<48> = CheckpointBank::new(4, 128, 64, 0, 2, 4);
        assert_eq!(bank.host_pinned_bytes(), 0); // 0 B pinned at startup!

        bank.ensure_slot(&rt, &stream, 0).unwrap();
        let pat_p = vec![0xA5u8; 128];
        let pat_s = vec![0x5Au8; 64];
        unsafe {
            rt.memcpy_h2d_async(bank.primary[0].raw_mut_ptr(), &pat_p, &stream)
                .unwrap();
            rt.memcpy_h2d_async(bank.secondary[0].raw_mut_ptr(), &pat_s, &stream)
                .unwrap();
        }
        bank.mark_committed_with_hash(0, 64, Some(0xDEAD_BEEF));

        assert!(bank.spill_slot_to_host(&rt, &stream, Some(0xDEAD_BEEF), 0).unwrap());
        assert!(bank.host_pinned_bytes() > 0);
        assert!(!bank.has_committed(0, -1));

        // Restore into GPU slot 1 and verify exact bit roundtrip.
        assert!(bank
            .restore_host_to_gpu_slot(&rt, &stream, Some(0xDEAD_BEEF), 1)
            .unwrap());
        assert!(bank.gpu_slot_matches_hash_and_offset(1, 0xDEAD_BEEF, 64));

        let mut got_p = vec![0u8; 128];
        let mut got_s = vec![0u8; 64];
        unsafe {
            let p_src = (bank.primary[0].as_ptr() as *const u8).add(128) as *const c_void;
            let s_src = (bank.secondary[0].as_ptr() as *const u8).add(64) as *const c_void;
            rt.memcpy_d2h_async(&mut got_p, p_src, &stream).unwrap();
            rt.memcpy_d2h_async(&mut got_s, s_src, &stream).unwrap();
        }
        stream.synchronize().unwrap();
        assert_eq!(got_p, pat_p);
        assert_eq!(got_s, pat_s);
    }

    #[test]
    fn register_slot_hash_clears_stale_committed_offset_and_checked_restore_rejects_mismatch() {
        let rt = CudaRuntime::new_mock(1, DEFAULT_MOCK_T10_MEM_BYTES);
        let stream = rt.create_stream().unwrap();
        let mut bank: CheckpointBank<48> = CheckpointBank::new(2, 64, 32, 0, 2, 2);
        bank.ensure_slot(&rt, &stream, 0).unwrap();
        bank.mark_committed_with_hash(0, 128, Some(0x1111));
        assert!(bank.has_committed(0, 128));
        assert!(bank.gpu_slot_generation(0) >= 1);

        // PR #53: registering a new block_hash for an existing slot MUST clear stale committed_offset.
        bank.register_slot_hash(0, 0x2222);
        assert!(!bank.has_committed(0, -1));
        assert_eq!(bank.gpu_slot_generation(0), 0);
        assert!(!bank.gpu_slot_matches_hash(0, 0x2222));

        // Commit 0x2222 at offset 256, spill to host, and verify expected_offset fail-closed check.
        bank.mark_committed_with_hash(0, 256, Some(0x2222));
        let gen_before_spill = bank.gpu_slot_generation(0);
        assert!(bank.spill_slot_to_host(&rt, &stream, Some(0x2222), 0).unwrap());
        assert_eq!(bank.host_spill_token_offset(0x2222), Some(256));
        assert_eq!(bank.host_spill_generation(0x2222), Some(gen_before_spill));

        // Wrong expected_offset (512 != 256) MUST fail-closed without mutating slot 1.
        assert!(!bank
            .restore_host_to_gpu_slot_checked(&rt, &stream, Some(0x2222), 1, Some(512))
            .unwrap());
        assert!(!bank.has_committed(1, -1));

        // Matching expected_offset (256) restores cleanly and preserves page_generation.
        assert!(bank
            .restore_host_to_gpu_slot_checked(&rt, &stream, Some(0x2222), 1, Some(256))
            .unwrap());
        assert!(bank.gpu_slot_matches_hash_and_offset(1, 0x2222, 256));
        assert!(bank.gpu_slot_matches_generation(1, gen_before_spill));
    }

    #[test]
    fn staged_commit_lease_pins_eviction_queue_and_dflash2_ring_store() {
        let rt = CudaRuntime::new_mock(1, DEFAULT_MOCK_T10_MEM_BYTES);
        let stream = rt.create_stream().unwrap();
        let mut bank: CheckpointBank<39> = CheckpointBank::new(1, 64, 64, 0, 2, 2);
        bank.ensure_slot(&rt, &stream, 0).unwrap();

        // PR #54 two-phase staged commit + abort.
        let staged = bank.begin_staged_commit(0, 64, 0xAA01);
        assert!(!bank.has_committed(0, -1));
        bank.commit_staged(staged);
        assert!(bank.gpu_slot_matches_generation(0, staged.page_generation));
        let staged_abort = bank.begin_staged_commit(1, 128, 0xAA02);
        bank.abort_staged(staged_abort);
        assert!(!bank.has_committed(1, -1));

        // PR #57 host spill lease pin prevents LRU eviction of 0xAA01 while spilling 0xAA02 & 0xAA03.
        assert!(bank.spill_slot_to_host(&rt, &stream, Some(0xAA01), 0).unwrap());
        let lease = bank.pin_host_spill(0xAA01).unwrap();
        bank.mark_committed_with_hash(0, 128, Some(0xAA02));
        assert!(bank.spill_slot_to_host(&rt, &stream, Some(0xAA02), 0).unwrap());
        bank.mark_committed_with_hash(0, 192, Some(0xAA03));
        let (spilled, evicted) = bank
            .spill_slot_to_host_tracking_evictions(&rt, &stream, Some(0xAA03), 0)
            .unwrap();
        assert!(spilled);
        assert_eq!(evicted, vec![0xAA02]);
        assert!(bank.has_host_spill(0xAA01));
        assert!(bank.has_host_spill(0xAA03));
        bank.release_lease(lease);

        // PR #54 DFlash2 draft ring checkpoint store synchronized with page_generation.
        let mut ring_store = DFlash2DraftRingCheckpointStore::new(2);
        assert!(ring_store.capture(DFlash2DraftRingSnapshot {
            block_hash: 0xBB01,
            token_offset: 64,
            ctx_len: 64,
            page_generation: staged.page_generation,
            swa_ckpt_slot: 0,
            ring_payload: vec![1, 2, 3, 4],
        }));
        assert!(ring_store
            .restore_checked(0xBB01, 64, Some(staged.page_generation + 99))
            .is_none());
        let hit = ring_store
            .restore_checked(0xBB01, 64, Some(staged.page_generation))
            .unwrap();
        assert_eq!(hit.ctx_len, 64);
        assert_eq!(hit.ring_payload, vec![1, 2, 3, 4]);
        assert_eq!(ring_store.evict_by_swa_slot(0), 1);
        assert_eq!(ring_store.drain_evicted_hashes(), vec![0xBB01]);
    }

    #[test]
    fn checkpoint_bank_zero_split_brain_l2_host_slab_pool_roundtrip() {
        use sm75_kvcache::{L2HostPoolConfig, L2StateKind};

        let rt = CudaRuntime::new_mock(1, DEFAULT_MOCK_T10_MEM_BYTES);
        let stream = rt.create_stream().unwrap();
        let mut bank: CheckpointBank<30> = CheckpointBank::new(2, 64, 32, 16, 2, 0);
        let slot_bytes = bank.slot_total_bytes();
        assert_eq!(slot_bytes, 2 * (64 + 32) + 16);
        // Zero worker-private host slab allocation when backed by Manager-owned L2HostSlabPool!
        assert_eq!(bank.host_pinned_bytes(), 0);

        let l2_pool = L2HostSlabPool::new(
            &rt,
            L2HostPoolConfig {
                total_budget_bytes: 16 * 1024 * 1024,
                kv_block_bytes: 4096,
                max_kv_slots: 0,
                state_slot_bytes: slot_bytes,
                max_state_slots: 4,
                ..Default::default()
            },
        );

        bank.ensure_slot(&rt, &stream, 0).unwrap();
        let pat_p = vec![0x3Cu8; 64];
        let pat_s = vec![0xC3u8; 32];
        let pat_a = vec![0x7Eu8; 16];
        unsafe {
            rt.memcpy_h2d_async(bank.primary[0].raw_mut_ptr(), &pat_p, &stream)
                .unwrap();
            rt.memcpy_h2d_async(bank.secondary[0].raw_mut_ptr(), &pat_s, &stream)
                .unwrap();
            rt.memcpy_h2d_async(
                bank.aux.as_mut().unwrap().raw_mut_ptr(),
                &pat_a,
                &stream,
            )
            .unwrap();
        }
        bank.mark_committed_with_hash(0, 128, Some(0xCAFE_1234));

        let key = L2StateKey {
            identity_u64: 1,
            block_hash: 0xCAFE_1234,
            kind: L2StateKind::GdnPle,
            token_offset: 128,
        };
        let pending_spill = bank
            .spill_slot_to_l2_pool_async(&rt, &stream, &l2_pool, key, 0, 0, false, true)
            .unwrap()
            .expect("ClassC reservation should succeed");
        assert!(pending_spill.finish_commit(&l2_pool).unwrap());
        assert!(!bank.has_committed(0, -1));
        assert_eq!(bank.host_pinned_bytes(), 0); // Still 0 B in worker-private slab!

        // Restore cross-DP from Manager-owned L2HostSlabPool into GPU slot 1.
        let pending_restore = bank
            .restore_l2_pool_to_gpu_slot_async(&rt, &stream, &l2_pool, key, 1, 1)
            .unwrap()
            .expect("ClassC state lease should hit");
        assert!(pending_restore.lease.cross_dp);
        pending_restore.finish_and_release().unwrap();
        assert!(bank.gpu_slot_matches_hash_and_offset(1, 0xCAFE_1234, 128));

        let mut got_p = vec![0u8; 64];
        let mut got_s = vec![0u8; 32];
        let mut got_a = vec![0u8; 16];
        unsafe {
            let p_src = (bank.primary[0].as_ptr() as *const u8).add(64) as *const c_void;
            let s_src = (bank.secondary[0].as_ptr() as *const u8).add(32) as *const c_void;
            let a_src = (bank.aux.as_ref().unwrap().as_ptr() as *const u8).add(16) as *const c_void;
            rt.memcpy_d2h_async(&mut got_p, p_src, &stream).unwrap();
            rt.memcpy_d2h_async(&mut got_s, s_src, &stream).unwrap();
            rt.memcpy_d2h_async(&mut got_a, a_src, &stream).unwrap();
        }
        stream.synchronize().unwrap();
        assert_eq!(got_p, pat_p);
        assert_eq!(got_s, pat_s);
        assert_eq!(got_a, pat_a);
    }
}
