//! Premix L2 State Tier (`PremixStateTierManager`) and chunked lazy-pinned `HostStateSlab`:
//! - Three-state backing machine: `L1Resident`, `L1HotMirrored`, `L2HostOnly`
//! - `mirrored_in_l1` zero-copy demotion (O(1) metadata release, zero D2H copy, tracked via
//!   `zero_copy_demotes` in `sm75_core::L2StateMetrics`)
//! - L1 eviction demotes to L2 (emitting `StateL2DemoteOp`) without cascading into warm
//!   30K-100K GPU KV; only L2 eviction of an unmirrored cold entry signals Unit Eviction
//! - L2 eviction reclaims `mirrored_in_l1 == true` slots first, then smallest `prefill_cost_units`
//! - Chunked lazy-pinned `HostStateSlab`: 0 B pinned at startup, grows in `<= 128 MiB`
//!   `PinnedBuffer` chunks capped by `safe_ram / 6` after reserving `19.1 GiB` PLE RAM and
//!   `clamp(RAM / 4, 8 GiB, 16 GiB)` OS protection.

use crate::radix::BlockHash;
use ahash::AHashMap;
use sm75_core::{EngineMetrics, L2StateMetrics, ModelArch, Result, Sm75Error};
use sm75_cuda::{CudaRuntime, CudaStream, PinnedBuffer};
use std::cmp::Ordering;
use std::collections::{BTreeSet, VecDeque};
use std::ffi::c_void;
use std::sync::Arc;

const GIB: u64 = 1024 * 1024 * 1024;

/// Maximum default size of a single lazily allocated `PinnedBuffer` chunk inside `HostStateSlab` (`128 MiB`).
pub const HOST_STATE_SLAB_MAX_CHUNK_BYTES: usize = 128 * 1024 * 1024;

/// Minimum dynamic chunk ceiling when `slot_bytes` exceeds `128 MiB` (e.g. `TP=1` Qwen3.8 `>= 144..160 MiB`).
pub const HOST_STATE_SLAB_LARGE_SLOT_MIN_CHUNK_BYTES: usize = 160 * 1024 * 1024;

/// Reserved host RAM for Qwen4 PLE/Engram pinned table (`19.1 GiB` exact integer math).
pub const PLE_RAM_RESERVE_BYTES: u64 = (191u64 * GIB) / 10;

/// Lower bound of OS host RAM protection reserve (`8 GiB`).
pub const OS_RAM_RESERVE_MIN_BYTES: u64 = 8 * GIB;

/// Upper bound of OS host RAM protection reserve (`16 GiB`).
pub const OS_RAM_RESERVE_MAX_BYTES: u64 = 16 * GIB;

/// Return model-architecture-aware PLE/Engram host RAM reserve (`19.1 GiB` on Qwen4, `0` on Qwen3.8/Muse).
#[inline]
pub fn ple_ram_reserve_bytes_for_arch(arch: ModelArch) -> u64 {
    match arch {
        ModelArch::Qwen4Moe35BA3B => PLE_RAM_RESERVE_BYTES,
        ModelArch::Qwen38Dense27B | ModelArch::MuseGlimmer15_30B => 0,
    }
}

/// Compute safe dynamic `HostStateSlab` chunk cap for `slot_bytes`: keeps `128 MiB` for normal slots
/// and smoothly scales to `>= 160 MiB` (rounded up to power of two, e.g. `256 MiB`) for `TP=1` Qwen3.8.
#[inline]
pub fn recommended_host_state_chunk_cap_bytes(slot_bytes: usize) -> usize {
    if slot_bytes <= HOST_STATE_SLAB_MAX_CHUNK_BYTES {
        HOST_STATE_SLAB_MAX_CHUNK_BYTES
    } else {
        let floor = slot_bytes.max(HOST_STATE_SLAB_LARGE_SLOT_MIN_CHUNK_BYTES);
        floor.checked_next_power_of_two().unwrap_or(floor)
    }
}

/// Compute OS host RAM protection reserve: `clamp(total_ram / 4, 8 GiB, 16 GiB)`.
#[inline]
pub fn os_reserve_bytes(total_ram_bytes: u64) -> u64 {
    (total_ram_bytes / 4).clamp(OS_RAM_RESERVE_MIN_BYTES, OS_RAM_RESERVE_MAX_BYTES)
}

/// Compute safe L2 `HostStateSlab` host RAM budget:
/// `safe_ram = total_ram - ple_reserve - clamp(total_ram / 4, 8 GiB, 16 GiB)`,
/// returning `safe_ram / 6`.
#[inline]
pub fn compute_host_state_budget_bytes(total_ram_bytes: u64, ple_reserve_bytes: u64) -> u64 {
    let os_res = os_reserve_bytes(total_ram_bytes);
    let safe_ram = total_ram_bytes
        .saturating_sub(ple_reserve_bytes)
        .saturating_sub(os_res);
    safe_ram / 6
}

/// Default L2 `HostStateSlab` budget reserving `19.1 GiB` PLE RAM plus OS protection.
#[inline]
pub fn default_host_state_budget_bytes(total_ram_bytes: u64) -> u64 {
    compute_host_state_budget_bytes(total_ram_bytes, PLE_RAM_RESERVE_BYTES)
}

/// Architecture-aware per-island safe L2 `HostStateSlab` budget across `dp` islands:
/// reserves `19.1 GiB` PLE RAM ONLY for Qwen4 (`0 B` for Qwen3.8 / Muse).
#[inline]
pub fn compute_host_state_budget_bytes_for_arch(
    arch: ModelArch,
    total_ram_bytes: u64,
    cpu_kv_offload_bytes: u64,
    dp: u32,
) -> u64 {
    compute_host_state_budget_bytes_for_dp(
        total_ram_bytes,
        ple_ram_reserve_bytes_for_arch(arch),
        cpu_kv_offload_bytes,
        dp,
    )
}

/// Compute per-island safe L2 `HostStateSlab` RAM budget across `dp` islands after subtracting
/// `ple_reserve_bytes`, OS protection, and total `cpu_kv_offload_bytes`:
/// `per_island_budget = (safe_ram.saturating_sub(cpu_kv_offload_bytes) / 6) / dp.max(1)`.
#[inline]
pub fn compute_host_state_budget_bytes_for_dp(
    total_ram_bytes: u64,
    ple_reserve_bytes: u64,
    cpu_kv_offload_bytes: u64,
    dp: u32,
) -> u64 {
    let os_res = os_reserve_bytes(total_ram_bytes);
    let safe_ram = total_ram_bytes
        .saturating_sub(ple_reserve_bytes)
        .saturating_sub(os_res);
    (safe_ram.saturating_sub(cpu_kv_offload_bytes) / 6) / (dp.max(1) as u64)
}

/// Three-state backing machine for Pool 3 recurrent state checkpoints.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum StateBackingTier {
    /// Resident only in GPU Pool 3 L1 checkpoint bank (not yet copied to L2 slab).
    L1Resident,
    /// Hot in GPU Pool 3 L1 AND mirrored in a pinned L2 `HostStateSlab` slot (promoted from L2
    /// or dual-backed). Demotion back to L2 is O(1) zero-copy metadata release!
    L1HotMirrored,
    /// Resident only in pinned L2 `HostStateSlab` (evicted/demoted from L1, ready for promotion).
    L2HostOnly,
}

#[derive(Debug, Clone, Copy)]
struct OrderedCost(f64);

impl PartialEq for OrderedCost {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl Eq for OrderedCost {}

impl PartialOrd for OrderedCost {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for OrderedCost {
    #[inline]
    fn cmp(&self, other: &Self) -> Ordering {
        let a = if self.0 == 0.0 || !self.0.is_finite() {
            0.0
        } else {
            self.0
        };
        let b = if other.0 == 0.0 || !other.0.is_finite() {
            0.0
        } else {
            other.0
        };
        a.total_cmp(&b)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct L2EvictKey {
    /// `0` = `mirrored_in_l1 == true` (reclaimed first, zero Unit Eviction!),
    /// `1` = cold unmirrored `L2HostOnly` entry (triggers Unit Eviction when dropped).
    cold_tier: u8,
    prefill_cost_units: OrderedCost,
    last_access_tick: u64,
    hash: BlockHash,
}

/// Chunked lazy-pinned host memory slab backing L2 Pool 3 recurrent states.
///
/// Allocates **0 B** of pinned memory at startup and lazily grows in `<= 128 MiB`
/// `PinnedBuffer` chunks as slots are demanded, supporting both `MockCpu` and `RealCuda`.
pub struct HostStateSlab {
    runtime: Arc<CudaRuntime>,
    slot_bytes: usize,
    max_slots: usize,
    max_chunk_bytes: usize,
    slots_per_chunk: usize,
    metadata_only: bool,
    chunks: Vec<Option<PinnedBuffer>>,
    next_unallocated_chunk: usize,
    free_slots: VecDeque<usize>,
    in_use: Vec<bool>,
    used_slots: usize,
    allocated_pinned_bytes: usize,
}

impl std::fmt::Debug for HostStateSlab {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HostStateSlab")
            .field("slot_bytes", &self.slot_bytes)
            .field("max_slots", &self.max_slots)
            .field("slots_per_chunk", &self.slots_per_chunk)
            .field("allocated_chunks", &self.next_unallocated_chunk)
            .field("total_chunks", &self.chunks.len())
            .field("allocated_pinned_bytes", &self.allocated_pinned_bytes)
            .field("used_slots", &self.used_slots)
            .finish()
    }
}

impl HostStateSlab {
    /// Construct a lazy-pinned `HostStateSlab` holding up to `max_slots` slots of `slot_bytes`,
    /// allocating `<= max_chunk_bytes.min(128 MiB)` per chunk strictly on demand (0 B at startup).
    pub fn new_with_chunk_limit(
        runtime: &Arc<CudaRuntime>,
        slot_bytes: usize,
        max_slots: usize,
        max_chunk_bytes: usize,
    ) -> Result<Self> {
        if slot_bytes == 0 {
            return Err(Sm75Error::InvalidConfig(
                "HostStateSlab slot_bytes must be > 0".to_string(),
            ));
        }
        if max_slots == 0 {
            return Err(Sm75Error::InvalidConfig(
                "HostStateSlab max_slots must be > 0".to_string(),
            ));
        }
        let effective_max_chunk = recommended_host_state_chunk_cap_bytes(slot_bytes);
        let chunk_cap = max_chunk_bytes.clamp(1, effective_max_chunk);
        if slot_bytes > chunk_cap {
            return Err(Sm75Error::InvalidConfig(format!(
                "HostStateSlab slot_bytes ({slot_bytes} B) exceeds chunk limit ({chunk_cap} B)"
            )));
        }
        let slots_per_chunk = (chunk_cap / slot_bytes).max(1).min(max_slots);
        let num_chunks = max_slots.div_ceil(slots_per_chunk);
        let mut chunks = Vec::with_capacity(num_chunks);
        chunks.resize_with(num_chunks, || None);

        Ok(Self {
            runtime: Arc::clone(runtime),
            slot_bytes,
            max_slots,
            max_chunk_bytes: chunk_cap,
            slots_per_chunk,
            metadata_only: false,
            chunks,
            next_unallocated_chunk: 0,
            free_slots: VecDeque::new(),
            in_use: vec![false; max_slots],
            used_slots: 0,
            allocated_pinned_bytes: 0,
        })
    }

    /// Construct a zero-allocation metadata-only index slab (`0 B` pinned host RAM EVER!).
    /// Eliminates the Ghost `PremixStateTierManager::HostStateSlab` double-allocation leak
    /// (`1–10.3 GiB`) when real bytes live in `L2HostSlabPool::ClassC` or worker `CheckpointBank`.
    pub fn new_metadata_only(slot_bytes: usize, max_slots: usize) -> Result<Self> {
        if slot_bytes == 0 {
            return Err(Sm75Error::InvalidConfig(
                "HostStateSlab metadata_only slot_bytes must be > 0".to_string(),
            ));
        }
        if max_slots == 0 {
            return Err(Sm75Error::InvalidConfig(
                "HostStateSlab metadata_only max_slots must be > 0".to_string(),
            ));
        }
        let rt = CudaRuntime::new_mock(1, sm75_cuda::DEFAULT_MOCK_T10_MEM_BYTES);
        Ok(Self {
            runtime: rt,
            slot_bytes,
            max_slots,
            max_chunk_bytes: recommended_host_state_chunk_cap_bytes(slot_bytes),
            slots_per_chunk: max_slots,
            metadata_only: true,
            chunks: Vec::new(),
            next_unallocated_chunk: 0,
            free_slots: (0..max_slots).collect(),
            in_use: vec![false; max_slots],
            used_slots: 0,
            allocated_pinned_bytes: 0,
        })
    }

    #[inline]
    pub fn is_metadata_only(&self) -> bool {
        self.metadata_only
    }

    /// Construct a lazy-pinned `HostStateSlab` with dynamic chunk cap (`128 MiB` default,
    /// scaling safely to `>= 160 MiB` power-of-two cap for large `TP=1` Qwen3.8 slots).
    pub fn new(runtime: &Arc<CudaRuntime>, slot_bytes: usize, max_slots: usize) -> Result<Self> {
        let chunk_cap = recommended_host_state_chunk_cap_bytes(slot_bytes);
        Self::new_with_chunk_limit(runtime, slot_bytes, max_slots, chunk_cap)
    }

    /// Architecture-aware RAM-budget constructor reserving PLE RAM only for Qwen4 (`0 B` on Qwen3.8/Muse).
    #[allow(clippy::too_many_arguments)]
    pub fn with_ram_budget_for_arch(
        runtime: &Arc<CudaRuntime>,
        arch: ModelArch,
        slot_bytes: usize,
        total_ram_bytes: u64,
        cpu_kv_offload_bytes: u64,
        dp: u32,
        max_slots_cap: Option<usize>,
    ) -> Result<Self> {
        Self::with_ram_budget_for_dp(
            runtime,
            slot_bytes,
            total_ram_bytes,
            ple_ram_reserve_bytes_for_arch(arch),
            cpu_kv_offload_bytes,
            dp,
            max_slots_cap,
        )
    }

    /// Construct a lazy-pinned `HostStateSlab` strictly bounded by `safe_ram / 6` after reserving
    /// `ple_reserve_bytes` (e.g. `PLE_RAM_RESERVE_BYTES` = `19.1 GiB`) and
    /// `clamp(total_ram / 4, 8 GiB, 16 GiB)` OS protection.
    pub fn with_ram_budget(
        runtime: &Arc<CudaRuntime>,
        slot_bytes: usize,
        total_ram_bytes: u64,
        ple_reserve_bytes: u64,
        max_slots_cap: Option<usize>,
    ) -> Result<Self> {
        Self::with_ram_budget_for_dp(
            runtime,
            slot_bytes,
            total_ram_bytes,
            ple_reserve_bytes,
            0,
            1,
            max_slots_cap,
        )
    }

    /// Multi-DP variant subtracting `cpu_kv_offload_bytes` from `safe_ram` before dividing
    /// by `6` and `dp.max(1)`.
    #[allow(clippy::too_many_arguments)]
    pub fn with_ram_budget_for_dp(
        runtime: &Arc<CudaRuntime>,
        slot_bytes: usize,
        total_ram_bytes: u64,
        ple_reserve_bytes: u64,
        cpu_kv_offload_bytes: u64,
        dp: u32,
        max_slots_cap: Option<usize>,
    ) -> Result<Self> {
        if slot_bytes == 0 {
            return Err(Sm75Error::InvalidConfig(
                "HostStateSlab slot_bytes must be > 0".to_string(),
            ));
        }
        let budget_bytes = compute_host_state_budget_bytes_for_dp(
            total_ram_bytes,
            ple_reserve_bytes,
            cpu_kv_offload_bytes,
            dp,
        );
        let by_ram = (budget_bytes / (slot_bytes as u64)).min(usize::MAX as u64) as usize;
        let max_slots = match max_slots_cap {
            Some(cap) => by_ram.min(cap),
            None => by_ram,
        };
        if max_slots == 0 {
            return Err(Sm75Error::InvalidConfig(format!(
                "HostStateSlab safe RAM budget ({budget_bytes} B) insufficient for 1 slot ({slot_bytes} B)"
            )));
        }
        Self::new(runtime, slot_bytes, max_slots)
    }

    /// Convenience constructor backed by `CudaBackend::MockCpu`.
    pub fn new_mock_cpu(slot_bytes: usize, max_slots: usize) -> Result<Self> {
        let rt = CudaRuntime::new_mock(1, sm75_cuda::DEFAULT_MOCK_T10_MEM_BYTES);
        Self::new(&rt, slot_bytes, max_slots)
    }

    #[inline]
    pub fn slot_bytes(&self) -> usize {
        self.slot_bytes
    }

    #[inline]
    pub fn total_slots_capacity(&self) -> usize {
        self.max_slots
    }

    #[inline]
    pub fn slots_per_chunk(&self) -> usize {
        self.slots_per_chunk
    }

    #[inline]
    pub fn total_chunks(&self) -> usize {
        self.chunks.len()
    }

    #[inline]
    pub fn allocated_chunks(&self) -> usize {
        self.next_unallocated_chunk
    }

    #[inline]
    pub fn allocated_slots_capacity(&self) -> usize {
        (self.next_unallocated_chunk.saturating_mul(self.slots_per_chunk)).min(self.max_slots)
    }

    /// Total bytes of host memory currently pinned across allocated chunks (`0` at startup!).
    #[inline]
    pub fn allocated_pinned_bytes(&self) -> usize {
        self.allocated_pinned_bytes
    }

    #[inline]
    pub fn used_slots(&self) -> usize {
        self.used_slots
    }

    #[inline]
    pub fn free_allocated_slots(&self) -> usize {
        self.free_slots.len()
    }

    #[inline]
    pub fn max_capacity_bytes(&self) -> usize {
        self.max_slots.saturating_mul(self.slot_bytes)
    }

    pub fn is_cuda_pinned(&self) -> bool {
        self.chunks
            .iter()
            .filter_map(|c| c.as_ref())
            .next()
            .is_some_and(PinnedBuffer::is_cuda_pinned)
    }

    fn slot_location(&self, slot_idx: usize) -> Result<(usize, usize)> {
        if slot_idx >= self.max_slots {
            return Err(Sm75Error::InvalidConfig(format!(
                "HostStateSlab invalid slot_idx={slot_idx} (max_slots={})",
                self.max_slots
            )));
        }
        let chunk_idx = slot_idx / self.slots_per_chunk;
        let local_idx = slot_idx % self.slots_per_chunk;
        Ok((chunk_idx, local_idx * self.slot_bytes))
    }

    fn ensure_next_chunk(&mut self) -> Result<bool> {
        if self.metadata_only || self.next_unallocated_chunk >= self.chunks.len() {
            return Ok(false);
        }
        let chunk_idx = self.next_unallocated_chunk;
        let start_slot = chunk_idx * self.slots_per_chunk;
        let end_slot = (start_slot + self.slots_per_chunk).min(self.max_slots);
        let chunk_slots = end_slot - start_slot;
        let chunk_bytes = chunk_slots.checked_mul(self.slot_bytes).ok_or_else(|| {
            Sm75Error::InvalidConfig("HostStateSlab chunk byte size overflow".to_string())
        })?;
        if chunk_bytes > self.max_chunk_bytes {
            return Err(Sm75Error::InvalidConfig(format!(
                "HostStateSlab chunk {chunk_bytes} B exceeds {} B cap",
                self.max_chunk_bytes
            )));
        }
        let buf = self.runtime.alloc_pinned(chunk_bytes)?;
        self.chunks[chunk_idx] = Some(buf);
        self.next_unallocated_chunk += 1;
        self.allocated_pinned_bytes = self.allocated_pinned_bytes.saturating_add(chunk_bytes);
        for s in start_slot..end_slot {
            self.free_slots.push_back(s);
        }
        Ok(true)
    }

    /// Allocate one slot, lazily allocating a new `<= 128 MiB` pinned chunk only when all
    /// previously allocated chunks are full. Returns `Ok(None)` when at `max_slots` capacity.
    pub fn alloc_slot(&mut self) -> Result<Option<usize>> {
        if self.free_slots.is_empty() && !self.ensure_next_chunk()? {
            return Ok(None);
        }
        let Some(slot_idx) = self.free_slots.pop_front() else {
            return Ok(None);
        };
        if let Some(flag) = self.in_use.get_mut(slot_idx) {
            *flag = true;
        }
        self.used_slots += 1;
        Ok(Some(slot_idx))
    }

    /// Return a previously allocated slot to the slab free list (double-free safe).
    pub fn free_slot(&mut self, slot_idx: usize) {
        if let Some(flag) = self.in_use.get_mut(slot_idx) {
            if *flag {
                *flag = false;
                self.used_slots = self.used_slots.saturating_sub(1);
                self.free_slots.push_back(slot_idx);
            }
        }
    }

    /// Return the pinned host address of an allocated slot for direct CUDA DMA.
    pub fn slot_host_ptr_addr(&self, slot_idx: usize) -> Option<usize> {
        if self.metadata_only {
            return None;
        }
        let (chunk_idx, byte_off) = self.slot_location(slot_idx).ok()?;
        let buf = self.chunks.get(chunk_idx)?.as_ref()?;
        if byte_off + self.slot_bytes > buf.len() {
            return None;
        }
        Some((buf.as_ptr() as usize) + byte_off)
    }

    /// Copy host bytes into `slot_idx`.
    pub fn write_slot(&mut self, slot_idx: usize, src: &[u8]) -> Result<usize> {
        if src.len() > self.slot_bytes {
            return Err(Sm75Error::InvalidConfig(format!(
                "HostStateSlab write ({} B) > slot_bytes ({} B)",
                src.len(),
                self.slot_bytes
            )));
        }
        let (chunk_idx, byte_off) = self.slot_location(slot_idx)?;
        let buf = self
            .chunks
            .get_mut(chunk_idx)
            .and_then(Option::as_mut)
            .ok_or_else(|| {
                Sm75Error::Internal(format!(
                    "HostStateSlab chunk {chunk_idx} not allocated for slot {slot_idx}"
                ))
            })?;
        let slice = buf.as_mut_slice();
        if byte_off + src.len() > slice.len() {
            return Err(Sm75Error::InvalidConfig(format!(
                "HostStateSlab write overflow ({} > {})",
                byte_off + src.len(),
                slice.len()
            )));
        }
        slice[byte_off..byte_off + src.len()].copy_from_slice(src);
        Ok(src.len())
    }

    /// Copy `dst.len().min(slot_bytes)` bytes from `slot_idx` into `dst`.
    pub fn read_slot(&self, slot_idx: usize, dst: &mut [u8]) -> Result<usize> {
        let (chunk_idx, byte_off) = self.slot_location(slot_idx)?;
        let buf = self
            .chunks
            .get(chunk_idx)
            .and_then(Option::as_ref)
            .ok_or_else(|| {
                Sm75Error::Internal(format!(
                    "HostStateSlab chunk {chunk_idx} not allocated for slot {slot_idx}"
                ))
            })?;
        let copy_len = dst.len().min(self.slot_bytes);
        let slice = buf.as_slice();
        if byte_off + copy_len > slice.len() {
            return Err(Sm75Error::InvalidConfig(format!(
                "HostStateSlab read overflow ({} > {})",
                byte_off + copy_len,
                slice.len()
            )));
        }
        dst[..copy_len].copy_from_slice(&slice[byte_off..byte_off + copy_len]);
        Ok(copy_len)
    }

    /// Async D2H copy directly from GPU device pointer into pinned `slot_idx` (`MockCpu` + `RealCuda`).
    ///
    /// # Safety
    /// `gpu_src` must point to at least `bytes` readable GPU bytes.
    pub unsafe fn copy_from_gpu_async(
        &mut self,
        slot_idx: usize,
        gpu_src: *const c_void,
        bytes: usize,
        stream: &CudaStream,
    ) -> Result<usize> {
        if bytes == 0 {
            return Ok(0);
        }
        if bytes > self.slot_bytes {
            return Err(Sm75Error::InvalidConfig(format!(
                "HostStateSlab D2H ({bytes} B) > slot_bytes ({} B)",
                self.slot_bytes
            )));
        }
        let (chunk_idx, byte_off) = self.slot_location(slot_idx)?;
        let buf = self
            .chunks
            .get_mut(chunk_idx)
            .and_then(Option::as_mut)
            .ok_or_else(|| {
                Sm75Error::Internal(format!(
                    "HostStateSlab chunk {chunk_idx} not allocated for slot {slot_idx}"
                ))
            })?;
        let slice = buf.as_mut_slice();
        if byte_off + bytes > slice.len() {
            return Err(Sm75Error::InvalidConfig(format!(
                "HostStateSlab D2H overflow ({} > {})",
                byte_off + bytes,
                slice.len()
            )));
        }
        self.runtime
            .memcpy_d2h_async(&mut slice[byte_off..byte_off + bytes], gpu_src, stream)?;
        Ok(bytes)
    }

    /// Async H2D copy directly from pinned `slot_idx` into GPU device pointer (`MockCpu` + `RealCuda`).
    ///
    /// # Safety
    /// `gpu_dst` must point to at least `bytes` writable GPU bytes.
    pub unsafe fn copy_to_gpu_async(
        &self,
        slot_idx: usize,
        gpu_dst: *mut c_void,
        bytes: usize,
        stream: &CudaStream,
    ) -> Result<usize> {
        if bytes == 0 {
            return Ok(0);
        }
        if bytes > self.slot_bytes {
            return Err(Sm75Error::InvalidConfig(format!(
                "HostStateSlab H2D ({bytes} B) > slot_bytes ({} B)",
                self.slot_bytes
            )));
        }
        let (chunk_idx, byte_off) = self.slot_location(slot_idx)?;
        let buf = self
            .chunks
            .get(chunk_idx)
            .and_then(Option::as_ref)
            .ok_or_else(|| {
                Sm75Error::Internal(format!(
                    "HostStateSlab chunk {chunk_idx} not allocated for slot {slot_idx}"
                ))
            })?;
        let slice = buf.as_slice();
        if byte_off + bytes > slice.len() {
            return Err(Sm75Error::InvalidConfig(format!(
                "HostStateSlab H2D overflow ({} > {})",
                byte_off + bytes,
                slice.len()
            )));
        }
        self.runtime
            .memcpy_h2d_async(gpu_dst, &slice[byte_off..byte_off + bytes], stream)?;
        Ok(bytes)
    }
}

/// Metadata record for one Pool 3 state entry managed by `PremixStateTierManager`.
#[derive(Debug, Clone, PartialEq)]
pub struct StateTierEntry {
    pub block_hash: BlockHash,
    pub tier: StateBackingTier,
    pub l1_slot: Option<i32>,
    pub l2_slot: Option<usize>,
    /// `true` iff this entry currently resides in L1 AND retains a pinned mirror copy in L2.
    pub mirrored_in_l1: bool,
    pub payload_bytes: usize,
    pub prefill_cost_units: f64,
    pub token_offset: u32,
    pub turn_epoch: u64,
    pub is_periodic: bool,
    pub is_fork: bool,
    pub access_count: u64,
    pub last_access_tick: u64,
    /// `true` once real host payload bytes have been written or committed into `l2_slot`.
    pub l2_data_ready: bool,
}

/// Descriptor emitted when an L1 Pool 3 checkpoint is demoted into the L2 `HostStateSlab`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StateL2DemoteOp {
    pub block_hash: BlockHash,
    pub l1_slot: i32,
    pub l2_slot: usize,
    pub host_ptr_addr: usize,
    pub byte_len: usize,
    /// `true` when the entry was `L1HotMirrored` (`mirrored_in_l1 == true`), making L1 eviction
    /// an O(1) metadata release requiring ZERO D2H copy!
    pub zero_copy: bool,
}

/// Descriptor emitted when an `L2HostOnly` checkpoint is promoted back into GPU Pool 3 L1.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StateL2PromoteOp {
    pub block_hash: BlockHash,
    pub l1_slot: i32,
    pub l2_slot: usize,
    pub host_ptr_addr: usize,
    pub byte_len: usize,
}

/// Outcome of evicting one slot from the L2 `HostStateSlab`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StateL2EvictOutcome {
    pub block_hash: BlockHash,
    pub l2_slot: usize,
    pub was_mirrored_in_l1: bool,
    pub prefill_cost_units: f64,
    /// `true` ONLY when an unmirrored cold `L2HostOnly` entry was evicted, authorizing
    /// Unit Eviction of its associated GPU KV blocks; `false` when reclaiming a mirrored slot
    /// whose state remains hot in L1!
    pub triggers_unit_eviction: bool,
}

/// Result of demoting one L1 Pool 3 checkpoint to L2.
#[derive(Debug, Clone, PartialEq)]
pub struct DemoteL1Result {
    pub demote_op: StateL2DemoteOp,
    pub l2_evicted: Option<StateL2EvictOutcome>,
    /// Always `false`: L1 eviction demotes to L2 and NEVER cascades into evicting warm GPU KV!
    pub cascades_kv_eviction: bool,
}

#[inline]
fn make_l2_evict_key(entry: &StateTierEntry) -> L2EvictKey {
    L2EvictKey {
        cold_tier: u8::from(!entry.mirrored_in_l1),
        prefill_cost_units: OrderedCost(entry.prefill_cost_units),
        last_access_tick: entry.last_access_tick,
        hash: entry.block_hash,
    }
}

/// Zero-allocation metadata-only state tier index alias (`0 B` ghost pinned RAM!).
pub type StateTierIndex = PremixStateTierManager;

/// Premix L2 State Tier Manager coordinating `L1Resident <-> L1HotMirrored <-> L2HostOnly`
/// transitions over a chunked lazy-pinned `HostStateSlab` (or zero-allocation `metadata_only`
/// [`StateTierIndex`] when backed by `L2HostSlabPool::ClassC`) and exporting `L2StateMetrics`.
#[derive(Debug)]
pub struct PremixStateTierManager {
    slab: HostStateSlab,
    entries: AHashMap<BlockHash, StateTierEntry>,
    l2_evict_order: BTreeSet<L2EvictKey>,
    pinned_hashes: AHashMap<BlockHash, u32>,
    tick: u64,
    demotes: u64,
    zero_copy_demotes: u64,
    promotes: u64,
    hits: u64,
    evictions: u64,
}

impl PremixStateTierManager {
    pub fn new(slab: HostStateSlab) -> Self {
        Self {
            slab,
            entries: AHashMap::new(),
            l2_evict_order: BTreeSet::new(),
            pinned_hashes: AHashMap::new(),
            tick: 0,
            demotes: 0,
            zero_copy_demotes: 0,
            promotes: 0,
            hits: 0,
            evictions: 0,
        }
    }

    /// Construct a zero-allocation metadata-only [`StateTierIndex`] (`0 B` pinned host RAM!).
    /// Eliminates the `1–10.3 GiB` ghost `HostStateSlab` pinned allocation leak on Qwen4/Qwen3.8.
    pub fn new_metadata_only(slot_bytes: usize, max_slots: usize) -> Result<Self> {
        let slab = HostStateSlab::new_metadata_only(slot_bytes, max_slots)?;
        Ok(Self::new(slab))
    }

    /// Returns `true` if `block_hash` is currently pinned against L2 eviction.
    #[inline]
    pub fn is_pinned(&self, block_hash: BlockHash) -> bool {
        self.pinned_hashes.get(&block_hash).is_some_and(|&c| c > 0)
    }

    /// Pin an L2 state entry so concurrent eviction cannot reclaim it while restore/P2P is in flight.
    pub fn pin_l2_entry(&mut self, block_hash: BlockHash) -> bool {
        let Some(entry) = self.entries.get(&block_hash) else {
            return false;
        };
        if entry.l2_slot.is_none() {
            return false;
        }
        let cnt = self.pinned_hashes.entry(block_hash).or_insert(0);
        if *cnt == 0 {
            self.l2_evict_order.remove(&make_l2_evict_key(entry));
        }
        *cnt = cnt.saturating_add(1);
        true
    }

    /// Unpin a previously pinned L2 state entry, returning it to `l2_evict_order` when count hits 0.
    pub fn unpin_l2_entry(&mut self, block_hash: BlockHash) {
        let remove = if let Some(cnt) = self.pinned_hashes.get_mut(&block_hash) {
            *cnt = cnt.saturating_sub(1);
            *cnt == 0
        } else {
            false
        };
        if remove {
            self.pinned_hashes.remove(&block_hash);
            if let Some(entry) = self.entries.get(&block_hash) {
                if entry.l2_slot.is_some() {
                    self.l2_evict_order.insert(make_l2_evict_key(entry));
                }
            }
        }
    }

    /// Fail-closed cancellation (PR #57): release an uncommitted L2 reservation cleanly on DMA failure.
    pub fn cancel_reserved_slot(&mut self, block_hash: BlockHash) -> bool {
        let can_cancel = self
            .entries
            .get(&block_hash)
            .is_some_and(|e| e.l2_slot.is_some() && !e.l2_data_ready);
        if !can_cancel {
            return false;
        }
        self.pinned_hashes.remove(&block_hash);
        if let Some(entry) = self.entries.get_mut(&block_hash) {
            self.l2_evict_order.remove(&make_l2_evict_key(entry));
            if let Some(l2_slot) = entry.l2_slot.take() {
                self.slab.free_slot(l2_slot);
            }
            entry.mirrored_in_l1 = false;
            entry.l2_data_ready = false;
            if entry.l1_slot.is_some() {
                entry.tier = StateBackingTier::L1Resident;
            } else {
                self.entries.remove(&block_hash);
            }
            return true;
        }
        false
    }

    pub fn from_ram_budget(
        runtime: &Arc<CudaRuntime>,
        slot_bytes: usize,
        total_ram_bytes: u64,
        ple_reserve_bytes: u64,
        max_slots_cap: Option<usize>,
    ) -> Result<Self> {
        Self::from_ram_budget_for_dp(
            runtime,
            slot_bytes,
            total_ram_bytes,
            ple_reserve_bytes,
            0,
            1,
            max_slots_cap,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn from_ram_budget_for_dp(
        runtime: &Arc<CudaRuntime>,
        slot_bytes: usize,
        total_ram_bytes: u64,
        ple_reserve_bytes: u64,
        cpu_kv_offload_bytes: u64,
        dp: u32,
        max_slots_cap: Option<usize>,
    ) -> Result<Self> {
        let slab = HostStateSlab::with_ram_budget_for_dp(
            runtime,
            slot_bytes,
            total_ram_bytes,
            ple_reserve_bytes,
            cpu_kv_offload_bytes,
            dp,
            max_slots_cap,
        )?;
        Ok(Self::new(slab))
    }

    /// Architecture-aware constructor reserving PLE RAM only for Qwen4 (`0 B` on Qwen3.8 / Muse).
    #[allow(clippy::too_many_arguments)]
    pub fn from_ram_budget_for_arch(
        runtime: &Arc<CudaRuntime>,
        arch: ModelArch,
        slot_bytes: usize,
        total_ram_bytes: u64,
        cpu_kv_offload_bytes: u64,
        dp: u32,
        max_slots_cap: Option<usize>,
    ) -> Result<Self> {
        let slab = HostStateSlab::with_ram_budget_for_arch(
            runtime,
            arch,
            slot_bytes,
            total_ram_bytes,
            cpu_kv_offload_bytes,
            dp,
            max_slots_cap,
        )?;
        Ok(Self::new(slab))
    }

    pub fn slab(&self) -> &HostStateSlab {
        &self.slab
    }

    pub fn slab_mut(&mut self) -> &mut HostStateSlab {
        &mut self.slab
    }

    pub fn get(&self, block_hash: BlockHash) -> Option<&StateTierEntry> {
        self.entries.get(&block_hash)
    }

    pub fn tier_of(&self, block_hash: BlockHash) -> Option<StateBackingTier> {
        self.entries.get(&block_hash).map(|e| e.tier)
    }

    pub fn is_in_l2(&self, block_hash: BlockHash) -> bool {
        self.entries
            .get(&block_hash)
            .is_some_and(|e| e.l2_slot.is_some())
    }

    pub fn is_l2_ready(&self, block_hash: BlockHash) -> bool {
        self.entries
            .get(&block_hash)
            .is_some_and(|e| e.l2_slot.is_some() && e.l2_data_ready)
    }

    pub fn l2_used_slots(&self) -> usize {
        self.slab.used_slots()
    }

    pub fn l2_capacity_slots(&self) -> usize {
        self.slab.total_slots_capacity()
    }

    /// Snapshot live `sm75_core::L2StateMetrics`.
    pub fn metrics(&self) -> L2StateMetrics {
        L2StateMetrics {
            capacity: self.slab.total_slots_capacity() as u64,
            used: self.slab.used_slots() as u64,
            demotes: self.demotes,
            zero_copy_demotes: self.zero_copy_demotes,
            promotes: self.promotes,
            hits: self.hits,
            evictions: self.evictions,
        }
    }

    /// Publish live `L2StateMetrics` to `EngineMetrics`.
    pub fn sync_metrics(&self, target: &EngineMetrics) {
        target.record_l2_state_metrics(&self.metrics());
    }

    /// Register a checkpoint as resident in L1 (`L1Resident`, or `L1HotMirrored` if an L2 mirror
    /// already exists for `block_hash`).
    #[allow(clippy::too_many_arguments)]
    pub fn register_l1_resident(
        &mut self,
        block_hash: BlockHash,
        l1_slot: i32,
        token_offset: u32,
        payload_bytes: usize,
        prefill_cost_units: f64,
        turn_epoch: u64,
        is_periodic: bool,
        is_fork: bool,
    ) {
        self.tick += 1;
        let now = self.tick;
        let cost = prefill_cost_units.max(0.0);

        if let Some(entry) = self.entries.get_mut(&block_hash) {
            if entry.l2_slot.is_some() {
                self.l2_evict_order.remove(&make_l2_evict_key(entry));
            }
            entry.l1_slot = Some(l1_slot);
            entry.token_offset = token_offset;
            if payload_bytes > 0 {
                entry.payload_bytes = payload_bytes;
            }
            entry.prefill_cost_units = entry.prefill_cost_units.max(cost);
            entry.turn_epoch = turn_epoch;
            entry.is_periodic = is_periodic;
            entry.is_fork = is_fork;
            entry.last_access_tick = now;
            entry.access_count = entry.access_count.saturating_add(1);
            if entry.l2_slot.is_some() {
                entry.tier = StateBackingTier::L1HotMirrored;
                entry.mirrored_in_l1 = true;
                if !self.pinned_hashes.contains_key(&block_hash) {
                    self.l2_evict_order.insert(make_l2_evict_key(entry));
                }
            } else {
                entry.tier = StateBackingTier::L1Resident;
                entry.mirrored_in_l1 = false;
            }
            return;
        }

        self.entries.insert(
            block_hash,
            StateTierEntry {
                block_hash,
                tier: StateBackingTier::L1Resident,
                l1_slot: Some(l1_slot),
                l2_slot: None,
                mirrored_in_l1: false,
                payload_bytes,
                prefill_cost_units: cost,
                token_offset,
                turn_epoch,
                is_periodic,
                is_fork,
                access_count: 1,
                last_access_tick: now,
                l2_data_ready: false,
            },
        );
    }

    /// Evict one L2 slot strictly prioritizing `mirrored_in_l1 == true` entries first (zero
    /// Unit Eviction; entry stays hot as `L1Resident`), and otherwise evicting the cold entry
    /// with the smallest `prefill_cost_units` (triggering Unit Eviction!).
    pub fn evict_one_l2(&mut self) -> Option<StateL2EvictOutcome> {
        let key = self.l2_evict_order.pop_first()?;
        self.evictions += 1;
        let (l2_slot, was_mirrored, cost) = {
            let entry = self.entries.get_mut(&key.hash)?;
            let l2_slot = entry.l2_slot.take()?;
            let was_mirrored = entry.mirrored_in_l1;
            let cost = entry.prefill_cost_units;
            self.slab.free_slot(l2_slot);
            if was_mirrored {
                // Entry remains live in GPU L1 -> downgrade metadata only, ZERO Unit Eviction!
                entry.tier = StateBackingTier::L1Resident;
                entry.mirrored_in_l1 = false;
                entry.l2_data_ready = false;
            }
            (l2_slot, was_mirrored, cost)
        };
        if was_mirrored {
            return Some(StateL2EvictOutcome {
                block_hash: key.hash,
                l2_slot,
                was_mirrored_in_l1: true,
                prefill_cost_units: cost,
                triggers_unit_eviction: false,
            });
        }
        // Unmirrored cold L2 entry -> remove completely and signal Unit Eviction!
        let _ = self.entries.remove(&key.hash);
        Some(StateL2EvictOutcome {
            block_hash: key.hash,
            l2_slot,
            was_mirrored_in_l1: false,
            prefill_cost_units: cost,
            triggers_unit_eviction: true,
        })
    }

    fn alloc_l2_slot_with_eviction(&mut self) -> Result<(usize, Option<StateL2EvictOutcome>)> {
        if let Some(slot) = self.slab.alloc_slot()? {
            return Ok((slot, None));
        }
        let evicted = self.evict_one_l2();
        let slot = self.slab.alloc_slot()?.ok_or_else(|| {
            Sm75Error::OutOfKvBlocks("HostStateSlab exhausted with no evictable L2 slot".to_string())
        })?;
        Ok((slot, evicted))
    }

    /// Demote an L1 Pool 3 checkpoint to L2 without cascading into GPU KV eviction:
    /// - If `tier == L1HotMirrored` (`mirrored_in_l1 == true`), performs O(1) zero-copy metadata
    ///   release (`zero_copy = true`, increments `zero_copy_demotes`, ZERO D2H copy!).
    /// - If `tier == L1Resident`, allocates an L2 slab slot (evicting mirrored first, then lowest
    ///   `prefill_cost_units` cold L2 entry if full) and emits `StateL2DemoteOp { zero_copy: false }`.
    pub fn demote_from_l1(&mut self, block_hash: BlockHash) -> Result<Option<DemoteL1Result>> {
        self.demote_from_l1_checked(block_hash, false)
    }

    /// Demote an L1 Pool 3 checkpoint to L2; when `require_l2_data_ready` is `true`
    /// (used in `external_gpu_dma` mode), refuses zero-copy demotion unless the mirrored
    /// L2 slot has committed real DMA bytes (`l2_data_ready == true`).
    pub fn demote_from_l1_checked(
        &mut self,
        block_hash: BlockHash,
        require_l2_data_ready: bool,
    ) -> Result<Option<DemoteL1Result>> {
        self.tick += 1;
        let now = self.tick;

        let Some((tier, mirrored, l1_slot_opt, l2_slot_opt, payload_bytes, l2_data_ready)) = self
            .entries
            .get(&block_hash)
            .map(|e| {
                (
                    e.tier,
                    e.mirrored_in_l1,
                    e.l1_slot,
                    e.l2_slot,
                    e.payload_bytes,
                    e.l2_data_ready,
                )
            })
        else {
            return Ok(None);
        };
        let l1_slot = l1_slot_opt.unwrap_or(-1);
        if tier == StateBackingTier::L2HostOnly {
            return Ok(None);
        }

        // Fast zero-copy path: entry holds a valid pinned mirror in L2!
        if mirrored {
            if let Some(l2_slot) = l2_slot_opt {
                let allow_zero_copy = !require_l2_data_ready || l2_data_ready;
                if let Some(entry) = self.entries.get_mut(&block_hash) {
                    self.l2_evict_order.remove(&make_l2_evict_key(entry));
                    entry.tier = StateBackingTier::L2HostOnly;
                    entry.mirrored_in_l1 = false;
                    entry.l1_slot = None;
                    entry.last_access_tick = now;
                    if !allow_zero_copy {
                        entry.l2_data_ready = false;
                    }
                    if !self.pinned_hashes.contains_key(&block_hash) {
                        self.l2_evict_order.insert(make_l2_evict_key(entry));
                    }
                }
                self.demotes += 1;
                if allow_zero_copy {
                    self.zero_copy_demotes += 1;
                }
                let host_ptr_addr = self.slab.slot_host_ptr_addr(l2_slot).unwrap_or(0);
                return Ok(Some(DemoteL1Result {
                    demote_op: StateL2DemoteOp {
                        block_hash,
                        l1_slot,
                        l2_slot,
                        host_ptr_addr,
                        byte_len: payload_bytes,
                        zero_copy: allow_zero_copy,
                    },
                    l2_evicted: None,
                    cascades_kv_eviction: false,
                }));
            }
        }

        // Non-mirrored L1Resident -> allocate an L2 slot and transition to L2HostOnly.
        let (l2_slot, l2_evicted) = self.alloc_l2_slot_with_eviction()?;
        let host_ptr_addr = self.slab.slot_host_ptr_addr(l2_slot).unwrap_or(0);
        if let Some(entry) = self.entries.get_mut(&block_hash) {
            entry.tier = StateBackingTier::L2HostOnly;
            entry.mirrored_in_l1 = false;
            entry.l1_slot = None;
            entry.l2_slot = Some(l2_slot);
            entry.last_access_tick = now;
            entry.l2_data_ready = false;
            if !self.pinned_hashes.contains_key(&block_hash) {
                self.l2_evict_order.insert(make_l2_evict_key(entry));
            }
        }
        self.demotes += 1;
        Ok(Some(DemoteL1Result {
            demote_op: StateL2DemoteOp {
                block_hash,
                l1_slot,
                l2_slot,
                host_ptr_addr,
                byte_len: payload_bytes,
                zero_copy: false,
            },
            l2_evicted,
            cascades_kv_eviction: false,
        }))
    }

    /// Convenience helper combining `register_l1_resident` (if untracked) and `demote_from_l1`.
    #[allow(clippy::too_many_arguments)]
    pub fn demote_or_spill_l1(
        &mut self,
        block_hash: BlockHash,
        l1_slot: i32,
        token_offset: u32,
        payload_bytes: usize,
        prefill_cost_units: f64,
        turn_epoch: u64,
        is_periodic: bool,
        is_fork: bool,
    ) -> Result<Option<DemoteL1Result>> {
        self.demote_or_spill_l1_checked(
            block_hash,
            l1_slot,
            token_offset,
            payload_bytes,
            prefill_cost_units,
            turn_epoch,
            is_periodic,
            is_fork,
            false,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn demote_or_spill_l1_checked(
        &mut self,
        block_hash: BlockHash,
        l1_slot: i32,
        token_offset: u32,
        payload_bytes: usize,
        prefill_cost_units: f64,
        turn_epoch: u64,
        is_periodic: bool,
        is_fork: bool,
        require_l2_data_ready: bool,
    ) -> Result<Option<DemoteL1Result>> {
        if !self.entries.contains_key(&block_hash) {
            self.register_l1_resident(
                block_hash,
                l1_slot,
                token_offset,
                payload_bytes,
                prefill_cost_units,
                turn_epoch,
                is_periodic,
                is_fork,
            );
        } else if let Some(entry) = self.entries.get_mut(&block_hash) {
            if entry.tier != StateBackingTier::L2HostOnly {
                if entry.l2_slot.is_some() {
                    self.l2_evict_order.remove(&make_l2_evict_key(entry));
                }
                entry.l1_slot = Some(l1_slot);
                entry.prefill_cost_units = entry.prefill_cost_units.max(prefill_cost_units.max(0.0));
                entry.turn_epoch = turn_epoch;
                entry.is_periodic = is_periodic;
                entry.is_fork = is_fork;
                if entry.l2_slot.is_some() && !self.pinned_hashes.contains_key(&block_hash) {
                    self.l2_evict_order.insert(make_l2_evict_key(entry));
                }
            }
        }
        self.demote_from_l1_checked(block_hash, require_l2_data_ready)
    }

    /// Write host bytes for a demoted L2 entry and mark `l2_data_ready = true`.
    pub fn write_l2_payload(&mut self, block_hash: BlockHash, src: &[u8]) -> Result<usize> {
        let l2_slot = self
            .entries
            .get(&block_hash)
            .and_then(|e| e.l2_slot)
            .ok_or_else(|| {
                Sm75Error::Internal(format!(
                    "PremixStateTierManager write_l2_payload missing L2 slot for hash {block_hash}"
                ))
            })?;
        let written = self.slab.write_slot(l2_slot, src)?;
        if let Some(entry) = self.entries.get_mut(&block_hash) {
            entry.payload_bytes = written;
            entry.l2_data_ready = written > 0;
        }
        Ok(written)
    }

    /// Mark an externally DMA'd L2 slot as committed and readable.
    pub fn commit_l2_write(&mut self, block_hash: BlockHash, copied_bytes: usize) -> bool {
        let Some(entry) = self.entries.get_mut(&block_hash) else {
            return false;
        };
        if entry.l2_slot.is_none() || copied_bytes > self.slab.slot_bytes() {
            return false;
        }
        entry.payload_bytes = copied_bytes;
        entry.l2_data_ready = copied_bytes > 0;
        true
    }

    /// Read committed L2 payload bytes into `dst`.
    pub fn read_l2_payload(&self, block_hash: BlockHash, dst: &mut [u8]) -> Result<Option<usize>> {
        let Some(entry) = self.entries.get(&block_hash) else {
            return Ok(None);
        };
        let Some(l2_slot) = entry.l2_slot else {
            return Ok(None);
        };
        if !entry.l2_data_ready {
            return Ok(None);
        }
        let len = dst.len().min(entry.payload_bytes);
        let read = self.slab.read_slot(l2_slot, &mut dst[..len])?;
        Ok(Some(read))
    }

    /// Promote an `L2HostOnly` entry back into GPU Pool 3 L1 slot `new_l1_slot`, keeping its
    /// pinned L2 copy alive as `L1HotMirrored` (`mirrored_in_l1 = true`) so subsequent L1 eviction
    /// becomes a zero-copy metadata release!
    pub fn promote_to_l1(
        &mut self,
        block_hash: BlockHash,
        new_l1_slot: i32,
    ) -> Option<StateL2PromoteOp> {
        self.tick += 1;
        let now = self.tick;
        let (l2_slot, byte_len, needs_promote) = {
            let entry = self.entries.get_mut(&block_hash)?;
            match entry.tier {
                StateBackingTier::L1Resident | StateBackingTier::L1HotMirrored => {
                    if entry.l2_slot.is_some() {
                        self.l2_evict_order.remove(&make_l2_evict_key(entry));
                    }
                    entry.access_count = entry.access_count.saturating_add(1);
                    entry.last_access_tick = now;
                    if entry.l2_slot.is_some() && !self.pinned_hashes.contains_key(&block_hash) {
                        self.l2_evict_order.insert(make_l2_evict_key(entry));
                    }
                    self.hits += 1;
                    return None;
                }
                StateBackingTier::L2HostOnly => {
                    let l2_slot = entry.l2_slot?;
                    self.l2_evict_order.remove(&make_l2_evict_key(entry));
                    entry.tier = StateBackingTier::L1HotMirrored;
                    entry.mirrored_in_l1 = true;
                    entry.l1_slot = Some(new_l1_slot);
                    entry.access_count = entry.access_count.saturating_add(1);
                    entry.last_access_tick = now;
                    if !self.pinned_hashes.contains_key(&block_hash) {
                        self.l2_evict_order.insert(make_l2_evict_key(entry));
                    }
                    (l2_slot, entry.payload_bytes, true)
                }
            }
        };
        if needs_promote {
            self.hits += 1;
            self.promotes += 1;
            let host_ptr_addr = self.slab.slot_host_ptr_addr(l2_slot).unwrap_or(0);
            Some(StateL2PromoteOp {
                block_hash,
                l1_slot: new_l1_slot,
                l2_slot,
                host_ptr_addr,
                byte_len,
            })
        } else {
            None
        }
    }

    /// Record a read hit on a tracked entry without changing its tier.
    pub fn record_hit(&mut self, block_hash: BlockHash) -> bool {
        self.tick += 1;
        let now = self.tick;
        let Some(entry) = self.entries.get_mut(&block_hash) else {
            return false;
        };
        if entry.l2_slot.is_some() {
            self.l2_evict_order.remove(&make_l2_evict_key(entry));
        }
        entry.access_count = entry.access_count.saturating_add(1);
        entry.last_access_tick = now;
        if entry.l2_slot.is_some() && !self.pinned_hashes.contains_key(&block_hash) {
            self.l2_evict_order.insert(make_l2_evict_key(entry));
        }
        self.hits += 1;
        true
    }

    /// Completely remove `block_hash` and free its L2 slab slot (if any).
    pub fn remove_entry(&mut self, block_hash: BlockHash) -> Option<StateTierEntry> {
        self.pinned_hashes.remove(&block_hash);
        let removed = self.entries.remove(&block_hash)?;
        if removed.l2_slot.is_some() {
            self.l2_evict_order.remove(&make_l2_evict_key(&removed));
        }
        if let Some(l2_slot) = removed.l2_slot {
            self.slab.free_slot(l2_slot);
        }
        Some(removed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn host_state_slab_is_zero_pinned_at_startup_and_respects_ram_formula() {
        let total_ram_128g = 128 * GIB;
        assert_eq!(os_reserve_bytes(16 * GIB), 8 * GIB);
        assert_eq!(os_reserve_bytes(48 * GIB), 12 * GIB);
        assert_eq!(os_reserve_bytes(128 * GIB), 16 * GIB);
        let budget = default_host_state_budget_bytes(total_ram_128g);
        let expected_safe = total_ram_128g - PLE_RAM_RESERVE_BYTES - 16 * GIB;
        assert_eq!(budget, expected_safe / 6);

        let rt = CudaRuntime::new_mock(1, sm75_cuda::DEFAULT_MOCK_T10_MEM_BYTES);
        // 16 KiB slots, 1024 slots total, chunk cap 2 MiB (128 slots/chunk <= 128 MiB).
        let mut slab = HostStateSlab::new_with_chunk_limit(&rt, 16 * 1024, 1024, 2 * 1024 * 1024).unwrap();
        assert_eq!(slab.allocated_chunks(), 0);
        assert_eq!(slab.allocated_pinned_bytes(), 0);
        assert_eq!(slab.total_slots_capacity(), 1024);

        let s0 = slab.alloc_slot().unwrap().unwrap();
        assert_eq!(s0, 0);
        assert_eq!(slab.allocated_chunks(), 1);
        assert_eq!(slab.allocated_pinned_bytes(), 2 * 1024 * 1024);
        assert!(slab.allocated_pinned_bytes() <= HOST_STATE_SLAB_MAX_CHUNK_BYTES);

        for _ in 1..128 {
            assert!(slab.alloc_slot().unwrap().is_some());
        }
        assert_eq!(slab.allocated_chunks(), 1);
        // Slot 128 triggers lazy allocation of chunk #2.
        let s128 = slab.alloc_slot().unwrap().unwrap();
        assert_eq!(s128, 128);
        assert_eq!(slab.allocated_chunks(), 2);

        slab.write_slot(s128, &[0xAB; 64]).unwrap();
        let mut check = [0u8; 64];
        slab.read_slot(s128, &mut check).unwrap();
        assert_eq!(check, [0xAB; 64]);

        // Double-free guard.
        slab.free_slot(s0);
        slab.free_slot(s0);
        assert_eq!(slab.used_slots(), 128);
    }

    #[test]
    fn premix_three_state_zero_copy_demote_and_mirrored_first_l2_eviction() {
        let slab = HostStateSlab::new_mock_cpu(1024, 2).unwrap();
        let mut mgr = PremixStateTierManager::new(slab);
        assert_eq!(mgr.slab().allocated_pinned_bytes(), 0);

        // 1. Register H1 (cheap, cost=1.0) and H2 (expensive, cost=50.0) in L1.
        mgr.register_l1_resident(1, 0, 16, 128, 1.0, 1, false, false);
        mgr.register_l1_resident(2, 1, 32, 128, 50.0, 1, false, false);
        assert_eq!(mgr.tier_of(1), Some(StateBackingTier::L1Resident));

        // 2. Demote H1 & H2 -> L2HostOnly (fills both L2 slots; NEVER cascades KV eviction!).
        let d1 = mgr.demote_from_l1(1).unwrap().unwrap();
        assert!(!d1.demote_op.zero_copy);
        assert!(!d1.cascades_kv_eviction);
        mgr.write_l2_payload(1, &[0x11; 128]).unwrap();

        let d2 = mgr.demote_from_l1(2).unwrap().unwrap();
        assert!(!d2.demote_op.zero_copy);
        assert!(!d2.cascades_kv_eviction);
        mgr.write_l2_payload(2, &[0x22; 128]).unwrap();
        assert_eq!(mgr.l2_used_slots(), 2);

        // 3. Promote H2 -> L1HotMirrored (retains L2 mirror!).
        let p2 = mgr.promote_to_l1(2, 5).unwrap();
        assert_eq!(p2.l2_slot, d2.demote_op.l2_slot);
        assert_eq!(mgr.tier_of(2), Some(StateBackingTier::L1HotMirrored));

        // 4. Demote H2 again -> ZERO-COPY metadata release (`zero_copy_demotes == 1`)!
        let d2_zc = mgr.demote_from_l1(2).unwrap().unwrap();
        assert!(d2_zc.demote_op.zero_copy);
        assert_eq!(d2_zc.demote_op.l2_slot, d2.demote_op.l2_slot);
        assert_eq!(mgr.metrics().zero_copy_demotes, 1);
        assert_eq!(mgr.tier_of(2), Some(StateBackingTier::L2HostOnly));

        // 5. Promote H2 back so it's `mirrored_in_l1 == true` again, then demote brand-new H3!
        //    L2 eviction MUST reclaim mirrored H2 (no Unit Eviction!) instead of cold H1!
        let _ = mgr.promote_to_l1(2, 6).unwrap();
        mgr.register_l1_resident(3, 7, 48, 128, 2.0, 2, false, false);
        let d3 = mgr.demote_from_l1(3).unwrap().unwrap();
        let ev = d3.l2_evicted.expect("expected mirrored L2 reclaim");
        assert_eq!(ev.block_hash, 2);
        assert!(ev.was_mirrored_in_l1);
        assert!(!ev.triggers_unit_eviction);
        assert_eq!(mgr.tier_of(2), Some(StateBackingTier::L1Resident));
        assert!(mgr.is_in_l2(1));

        // 6. Now L2 holds cold H1 (cost=1.0) and cold H3 (cost=2.0). Demoting H4 MUST evict
        //    lowest-cost cold H1 and signal `triggers_unit_eviction == true`!
        mgr.register_l1_resident(4, 8, 64, 128, 10.0, 2, false, false);
        let d4 = mgr.demote_from_l1(4).unwrap().unwrap();
        let ev2 = d4.l2_evicted.expect("expected cold L2 eviction");
        assert_eq!(ev2.block_hash, 1);
        assert!(!ev2.was_mirrored_in_l1);
        assert!(ev2.triggers_unit_eviction);
        assert_eq!(mgr.tier_of(1), None);

        let m = mgr.metrics();
        assert_eq!(m.capacity, 2);
        assert_eq!(m.used, 2);
        assert_eq!(m.demotes, 5);
        assert_eq!(m.zero_copy_demotes, 1);
        assert_eq!(m.promotes, 2);
        assert_eq!(m.hits, 2);
        assert_eq!(m.evictions, 2);
    }

    #[test]
    fn btreeset_index_stays_consistent_across_cost_and_tick_updates() {
        let slab = HostStateSlab::new_mock_cpu(1024, 2).unwrap();
        let mut mgr = PremixStateTierManager::new(slab);

        // Fill L2 with H1 (cost=1.0) and H2 (cost=2.0).
        mgr.register_l1_resident(1, 0, 16, 64, 1.0, 1, false, false);
        mgr.register_l1_resident(2, 1, 32, 64, 2.0, 1, false, false);
        let _ = mgr.demote_from_l1(1).unwrap().unwrap();
        let _ = mgr.demote_from_l1(2).unwrap().unwrap();

        // Promote H1 -> L1HotMirrored, bump its cost via `demote_or_spill_l1` (1.0 -> 99.0),
        // verifying no ghost key remains in `l2_evict_order`!
        let _ = mgr.promote_to_l1(1, 5).unwrap();
        let _ = mgr
            .demote_or_spill_l1(1, 5, 16, 64, 99.0, 1, false, false)
            .unwrap()
            .unwrap();
        assert_eq!(mgr.l2_evict_order.len(), 2);

        // Now H2 (cost=2.0) MUST evict before H1 (updated cost=99.0)!
        mgr.register_l1_resident(3, 6, 48, 64, 5.0, 1, false, false);
        let d3 = mgr.demote_from_l1(3).unwrap().unwrap();
        assert_eq!(d3.l2_evicted.unwrap().block_hash, 2);
        assert_eq!(mgr.l2_evict_order.len(), 2);

        // Promote H1 and touch it again while already `L1HotMirrored` -> tick updates cleanly
        // with zero ghost key; promote H3 and touch H3 -> H1 has older tick than H3 so H1
        // (lower tick, equal cost after bumping H3 to 99.0) is reclaimed first!
        let _ = mgr.promote_to_l1(1, 7).unwrap();
        let _ = mgr.promote_to_l1(3, 8).unwrap();
        let _ = mgr.promote_to_l1(3, 8);
        assert_eq!(mgr.l2_evict_order.len(), 2);
        let _ = mgr.promote_to_l1(1, 7); // now H1 is newer than H3!
        // Match H3's cost to H1 (99.0) so tick breaks the tie cleanly!
        let _ = mgr
            .demote_or_spill_l1(3, 8, 48, 64, 99.0, 1, false, false)
            .unwrap()
            .unwrap();
        let _ = mgr.promote_to_l1(3, 8).unwrap();
        let _ = mgr.promote_to_l1(1, 7); // H1 tick > H3 tick -> mirrored H3 MUST evict first!
        assert_eq!(mgr.l2_evict_order.len(), 2);

        let ev = mgr.evict_one_l2().unwrap();
        assert_eq!(ev.block_hash, 3);
        assert!(ev.was_mirrored_in_l1);
        assert_eq!(mgr.l2_evict_order.len(), 1);
    }

    #[test]
    fn host_state_slab_supports_qwen38_tp1_144mib_slot_and_dp_budget() {
        let total_ram = 128 * GIB;
        let cpu_offload = 16 * GIB;
        let safe_ram = total_ram - PLE_RAM_RESERVE_BYTES - 16 * GIB;
        let expected_dp1 = safe_ram.saturating_sub(cpu_offload) / 6;
        assert_eq!(
            compute_host_state_budget_bytes_for_dp(total_ram, PLE_RAM_RESERVE_BYTES, cpu_offload, 1),
            expected_dp1
        );
        assert_eq!(
            compute_host_state_budget_bytes_for_dp(total_ram, PLE_RAM_RESERVE_BYTES, cpu_offload, 2),
            expected_dp1 / 2
        );
        assert_eq!(
            compute_host_state_budget_bytes_for_dp(total_ram, PLE_RAM_RESERVE_BYTES, cpu_offload, 4),
            expected_dp1 / 4
        );

        let rt = CudaRuntime::new_mock(1, sm75_cuda::DEFAULT_MOCK_T10_MEM_BYTES);
        let slot_144mib = 144 * 1024 * 1024;
        let mut slab = HostStateSlab::new(&rt, slot_144mib, 2).unwrap();
        assert_eq!(slab.allocated_pinned_bytes(), 0);
        assert_eq!(slab.slots_per_chunk(), 1);
        let s0 = slab.alloc_slot().unwrap().unwrap();
        assert_eq!(s0, 0);
        assert_eq!(slab.allocated_pinned_bytes(), slot_144mib);

        // TP=1 Qwen3.8 >= 160 MiB slot + zero PLE reserve for non-Qwen4 architectures.
        let slot_160mib = 160 * 1024 * 1024;
        assert!(recommended_host_state_chunk_cap_bytes(slot_160mib) >= slot_160mib);
        let mut slab_160 = HostStateSlab::new(&rt, slot_160mib, 2).unwrap();
        assert_eq!(slab_160.alloc_slot().unwrap(), Some(0));
        assert_eq!(ple_ram_reserve_bytes_for_arch(ModelArch::Qwen4Moe35BA3B), PLE_RAM_RESERVE_BYTES);
        assert_eq!(ple_ram_reserve_bytes_for_arch(ModelArch::Qwen38Dense27B), 0);
        assert_eq!(ple_ram_reserve_bytes_for_arch(ModelArch::MuseGlimmer15_30B), 0);
        assert!(
            compute_host_state_budget_bytes_for_arch(ModelArch::Qwen38Dense27B, total_ram, cpu_offload, 1)
                > compute_host_state_budget_bytes_for_arch(ModelArch::Qwen4Moe35BA3B, total_ram, cpu_offload, 1)
        );
    }

    #[test]
    fn metadata_only_state_tier_uses_zero_pinned_ram_and_respects_pin_and_cancel() {
        let mut idx = StateTierIndex::new_metadata_only(16 * 1024 * 1024, 3).unwrap();
        assert!(idx.slab().is_metadata_only());
        assert_eq!(idx.slab().allocated_pinned_bytes(), 0);

        idx.register_l1_resident(10, 0, 32, 16 * 1024 * 1024, 1.0, 1, false, false);
        idx.register_l1_resident(20, 1, 64, 16 * 1024 * 1024, 50.0, 1, false, false);
        let _ = idx.demote_from_l1(10).unwrap().unwrap();
        let _ = idx.demote_from_l1(20).unwrap().unwrap();
        assert!(idx.commit_l2_write(10, 1024));
        assert!(idx.commit_l2_write(20, 1024));
        // Metadata-only index NEVER pins host RAM!
        assert_eq!(idx.slab().allocated_pinned_bytes(), 0);
        assert_eq!(idx.l2_used_slots(), 2);

        // Pin lower-cost hash 10; even after record_hit, eviction MUST pick hash 20!
        assert!(idx.pin_l2_entry(10));
        assert!(idx.is_pinned(10));
        assert!(idx.record_hit(10));
        let ev = idx.evict_one_l2().unwrap();
        assert_eq!(ev.block_hash, 20);
        assert!(idx.is_in_l2(10));

        // Unpin hash 10 -> becomes evictable again.
        idx.unpin_l2_entry(10);
        assert!(!idx.is_pinned(10));
        // Committed hash 10 refuses cancel_reserved_slot.
        assert!(!idx.cancel_reserved_slot(10));

        // Uncommitted reservation hash 30 cancels cleanly and frees slot.
        idx.register_l1_resident(30, 2, 96, 16 * 1024 * 1024, 5.0, 1, false, false);
        let _ = idx.demote_from_l1(30).unwrap().unwrap();
        assert!(!idx.is_l2_ready(30));
        assert_eq!(idx.l2_used_slots(), 2);
        assert!(idx.cancel_reserved_slot(30));
        assert!(!idx.is_in_l2(30));
        assert_eq!(idx.l2_used_slots(), 1);
    }
}
