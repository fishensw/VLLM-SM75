#[allow(unused_imports)]
use super::*;
#[allow(unused_imports)]
use crate::ffi::{
    CudartApi, CUDA_ERROR_NOT_READY, CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED,
    CUDA_EVENT_DISABLE_TIMING, CUDA_MEMCPY_DEFAULT, CUDA_MEMCPY_DEVICE_TO_DEVICE,
    CUDA_MEMCPY_DEVICE_TO_HOST, CUDA_MEMCPY_HOST_TO_DEVICE, CUDA_STREAM_NON_BLOCKING, CUDA_SUCCESS,
};
#[allow(unused_imports)]
use crate::runtime::{
    cuda_check, ensure_cuda_module_loading_eager, AlignedHostAlloc, CudaEvent, CudaRuntime,
    CudaStream, HOST_BUFFER_ALIGNMENT,
};
#[allow(unused_imports)]
use libc::{c_int, c_uint, c_void};
#[allow(unused_imports)]
use parking_lot::Mutex;
#[allow(unused_imports)]
use sm75_aot_sys::{Sm75AotLibrary, SM75_OK};
#[allow(unused_imports)]
use sm75_core::{Result, Sm75Error};
#[allow(unused_imports)]
use std::collections::{HashMap, VecDeque};
#[allow(unused_imports)]
use std::path::{Component, Path, PathBuf};
#[allow(unused_imports)]
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicU8, AtomicUsize, Ordering};
#[allow(unused_imports)]
use std::sync::{Arc, Condvar, Mutex as StdMutex, OnceLock, Weak};
#[allow(unused_imports)]
use std::thread::{self, JoinHandle};
#[allow(unused_imports)]
use std::time::Instant;

static HOST_PINNED_AR_REGISTRY: OnceLock<Mutex<HashMap<Vec<i32>, Arc<HostPinnedAllReduceState>>>> =
    OnceLock::new();

/// 4-slot ring Pipelined Pinned-RAM Full-Duplex D2H + Balanced FP32 Sum `(a+b)+(c+d)` + H2D
/// AllReduce / ReduceScatter / AllGather (Contracts `C-001b` & `C-104`).
///
/// Supports `tp in {2, 4, 8}`, 100% lossless FP16 (zero compression), 0% SM occupancy, and:
/// - Legacy 16-chunk full-token AR & RS/AG methods (`slot = epoch & 3`, 100% backwards-compatible).
/// - Coarse-shard `tp`-chunk rotated RS (`1` event sync + `1` barrier + SIMD FP32 reduce + `1` H2D).
/// - Contiguous `[tp, shard_elems]` AG (`1` event sync + `1` barrier + `1` contiguous H2D).
/// - Optional per-rank async `CoarseSp4CommWorker` helper threads (`SM75_HOST_COMM_ASYNC`, default `1`).
pub struct HostPinnedAllReduceState {
    // Declared FIRST so worker threads are cleanly shut down and joined before freeing CUDA/pinned buffers.
    rs_workers: [Mutex<Option<CoarseSp4CommWorker>>; MAX_P2P_PEERS],
    ag_workers: [Mutex<Option<CoarseSp4CommWorker>>; MAX_P2P_PEERS],
    device_ids: Vec<i32>,
    world_size: usize,
    cap_elems: usize,
    ag_cap_shard_elems: usize,
    is_real_cuda: bool,
    coarse_async_enabled: AtomicBool,
    host_in: [Vec<PortablePinnedBytes>; HOST_PINNED_AR_SLOTS],
    host_out: [PortablePinnedBytes; HOST_PINNED_AR_SLOTS],
    ranks: Vec<HostPinnedRankCuda<HOST_PINNED_AR_CHUNKS, HOST_PINNED_AR_SLOTS>>,
    rank_epoch: [CacheAlignedAtomicU64; MAX_P2P_PEERS],
    d2h_ready: Box<
        [[[CacheAlignedAtomicU64; MAX_P2P_PEERS]; HOST_PINNED_AR_CHUNKS]; HOST_PINNED_AR_SLOTS],
    >,
    reduce_ready: Box<
        [[[CacheAlignedAtomicU64; MAX_P2P_PEERS]; HOST_PINNED_AR_CHUNKS]; HOST_PINNED_AR_SLOTS],
    >,
    rs_coarse_done: Box<[[CacheAlignedAtomicU64; MAX_P2P_PEERS]; HOST_PINNED_AR_SLOTS]>,
    // Dedicated 4-slot contiguous `[tp, ag_cap_shard_elems]` AllGather buffer shared safely across
    // legacy (`p * ag_cap_shard_elems`) and coarse (`p * shard_elems`) epochs with zero extra RAM.
    ag_host_buf: [PortablePinnedBytes; HOST_PINNED_AR_SLOTS],
    ag_ranks: Vec<HostPinnedRankCuda<HOST_PINNED_AG_CHUNKS, HOST_PINNED_AR_SLOTS>>,
    ag_rank_epoch: [CacheAlignedAtomicU64; MAX_P2P_PEERS],
    ag_d2h_ready: Box<
        [[[CacheAlignedAtomicU64; MAX_P2P_PEERS]; HOST_PINNED_AG_CHUNKS]; HOST_PINNED_AR_SLOTS],
    >,
    ag_h2d_done: Box<[[CacheAlignedAtomicU64; MAX_P2P_PEERS]; HOST_PINNED_AR_SLOTS]>,
}

impl std::fmt::Debug for HostPinnedAllReduceState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HostPinnedAllReduceState")
            .field("device_ids", &self.device_ids)
            .field("world_size", &self.world_size)
            .field("cap_elems", &self.cap_elems)
            .field("slots", &HOST_PINNED_AR_SLOTS)
            .field("coarse_async_enabled", &self.coarse_async_enabled())
            .field("is_real_cuda", &self.is_real_cuda)
            .finish()
    }
}

impl HostPinnedAllReduceState {
    /// Obtain or initialize the process-wide shared [`HostPinnedAllReduceState`] for `device_ids`
    /// with capacity `>= cap_elems` FP16 elements per rank per ring slot.
    pub fn get_or_init_for_group(
        runtime: &CudaRuntime,
        device_ids: &[i32],
        cap_elems: usize,
    ) -> Result<Arc<Self>> {
        let tp = device_ids.len();
        if !matches!(tp, 2 | 4 | 8) {
            return Err(Sm75Error::InvalidConfig(format!(
                "HostPinnedAllReduceState requires world_size in {{2, 4, 8}}, got {tp}"
            )));
        }
        let aligned_cap = (cap_elems.max(65_536) + 255) & !255usize;
        let key = device_ids.to_vec();
        let registry = HOST_PINNED_AR_REGISTRY.get_or_init(|| Mutex::new(HashMap::new()));
        let mut guard = registry.lock();
        if let Some(existing) = guard.get(&key) {
            if existing.cap_elems >= aligned_cap && existing.is_real_cuda == !runtime.is_mock() {
                return Ok(Arc::clone(existing));
            }
        }

        let buf_bytes = aligned_cap
            .checked_mul(2)
            .ok_or_else(|| Sm75Error::InvalidConfig("HostPinnedAllReduceState cap_elems overflow".into()))?;
        let mut host_in_slots = Vec::with_capacity(HOST_PINNED_AR_SLOTS);
        for _ in 0..HOST_PINNED_AR_SLOTS {
            let mut slot_vec = Vec::with_capacity(tp);
            for _ in 0..tp {
                slot_vec.push(PortablePinnedBytes::allocate(runtime, buf_bytes)?);
            }
            host_in_slots.push(slot_vec);
        }
        let host_in: [Vec<PortablePinnedBytes>; HOST_PINNED_AR_SLOTS] = host_in_slots
            .try_into()
            .map_err(|_| Sm75Error::InvalidConfig("host_in slot init failed".into()))?;

        let mut host_out_slots = Vec::with_capacity(HOST_PINNED_AR_SLOTS);
        for _ in 0..HOST_PINNED_AR_SLOTS {
            host_out_slots.push(PortablePinnedBytes::allocate(runtime, buf_bytes)?);
        }
        let host_out: [PortablePinnedBytes; HOST_PINNED_AR_SLOTS] = host_out_slots
            .try_into()
            .map_err(|_| Sm75Error::InvalidConfig("host_out slot init failed".into()))?;

        let ag_cap_shard_elems = ((aligned_cap.div_ceil(tp) + 255) & !255usize).max(16_384);
        let ag_buf_bytes = ag_cap_shard_elems
            .checked_mul(tp)
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(|| Sm75Error::InvalidConfig("HostPinnedAllReduceState ag_cap overflow".into()))?;
        let mut ag_host_slots = Vec::with_capacity(HOST_PINNED_AR_SLOTS);
        for _ in 0..HOST_PINNED_AR_SLOTS {
            ag_host_slots.push(PortablePinnedBytes::allocate(runtime, ag_buf_bytes)?);
        }
        let ag_host_buf: [PortablePinnedBytes; HOST_PINNED_AR_SLOTS] = ag_host_slots
            .try_into()
            .map_err(|_| Sm75Error::InvalidConfig("ag_host_buf slot init failed".into()))?;

        let mut ranks = Vec::with_capacity(tp);
        let mut ag_ranks = Vec::with_capacity(tp);
        for &dev in device_ids {
            ranks.push(HostPinnedRankCuda::create(runtime, dev)?);
            ag_ranks.push(HostPinnedRankCuda::create(runtime, dev)?);
        }

        let d2h_ready: Box<
            [[[CacheAlignedAtomicU64; MAX_P2P_PEERS]; HOST_PINNED_AR_CHUNKS]; HOST_PINNED_AR_SLOTS],
        > = Box::new(std::array::from_fn(|_| {
            std::array::from_fn(|_| std::array::from_fn(|_| CacheAlignedAtomicU64::new(0)))
        }));
        let reduce_ready: Box<
            [[[CacheAlignedAtomicU64; MAX_P2P_PEERS]; HOST_PINNED_AR_CHUNKS]; HOST_PINNED_AR_SLOTS],
        > = Box::new(std::array::from_fn(|_| {
            std::array::from_fn(|_| std::array::from_fn(|_| CacheAlignedAtomicU64::new(0)))
        }));
        let rs_coarse_done: Box<[[CacheAlignedAtomicU64; MAX_P2P_PEERS]; HOST_PINNED_AR_SLOTS]> =
            Box::new(std::array::from_fn(|_| {
                std::array::from_fn(|_| CacheAlignedAtomicU64::new(0))
            }));
        let rank_epoch: [CacheAlignedAtomicU64; MAX_P2P_PEERS] =
            std::array::from_fn(|_| CacheAlignedAtomicU64::new(0));
        let ag_d2h_ready: Box<
            [[[CacheAlignedAtomicU64; MAX_P2P_PEERS]; HOST_PINNED_AG_CHUNKS]; HOST_PINNED_AR_SLOTS],
        > = Box::new(std::array::from_fn(|_| {
            std::array::from_fn(|_| std::array::from_fn(|_| CacheAlignedAtomicU64::new(0)))
        }));
        let ag_h2d_done: Box<[[CacheAlignedAtomicU64; MAX_P2P_PEERS]; HOST_PINNED_AR_SLOTS]> =
            Box::new(std::array::from_fn(|_| {
                std::array::from_fn(|_| CacheAlignedAtomicU64::new(0))
            }));
        let ag_rank_epoch: [CacheAlignedAtomicU64; MAX_P2P_PEERS] =
            std::array::from_fn(|_| CacheAlignedAtomicU64::new(0));

        let state = Arc::new(Self {
            rs_workers: std::array::from_fn(|_| Mutex::new(None)),
            ag_workers: std::array::from_fn(|_| Mutex::new(None)),
            device_ids: key.clone(),
            world_size: tp,
            cap_elems: aligned_cap,
            ag_cap_shard_elems,
            is_real_cuda: !runtime.is_mock(),
            coarse_async_enabled: AtomicBool::new(host_comm_async_from_env()),
            host_in,
            host_out,
            ranks,
            rank_epoch,
            d2h_ready,
            reduce_ready,
            rs_coarse_done,
            ag_host_buf,
            ag_ranks,
            ag_rank_epoch,
            ag_d2h_ready,
            ag_h2d_done,
        });
        guard.insert(key, Arc::clone(&state));
        Ok(state)
    }

    #[inline]
    pub fn world_size(&self) -> usize {
        self.world_size
    }

    #[inline]
    pub fn cap_elems(&self) -> usize {
        self.cap_elems
    }

    #[inline]
    pub fn ag_cap_shard_elems(&self) -> usize {
        self.ag_cap_shard_elems
    }

    #[inline]
    pub fn ring_slots(&self) -> usize {
        HOST_PINNED_AR_SLOTS
    }

    #[inline]
    pub fn device_ids(&self) -> &[i32] {
        &self.device_ids
    }

    #[inline]
    pub fn coarse_async_enabled(&self) -> bool {
        self.coarse_async_enabled.load(Ordering::Acquire)
    }

    pub fn set_coarse_async_enabled(&self, enabled: bool) {
        self.coarse_async_enabled.store(enabled, Ordering::Release);
    }

    fn get_or_spawn_coarse_worker(
        &self,
        channel: CoarseCommChannel,
        rank: usize,
    ) -> Result<Arc<CoarseWorkerShared>> {
        let slot = match channel {
            CoarseCommChannel::ReduceScatter => &self.rs_workers[rank],
            CoarseCommChannel::AllGather => &self.ag_workers[rank],
        };
        let mut guard = slot.lock();
        if let Some(worker) = guard.as_ref() {
            return Ok(Arc::clone(&worker.shared));
        }
        let worker =
            CoarseSp4CommWorker::spawn(channel, rank, self.device_ids[rank], self.is_real_cuda)?;
        let shared = Arc::clone(&worker.shared);
        *guard = Some(worker);
        Ok(shared)
    }

    fn wait_worker_slot_if_spawned(&self, channel: CoarseCommChannel, rank: usize, slot: usize) {
        let worker_slot = match channel {
            CoarseCommChannel::ReduceScatter => &self.rs_workers[rank],
            CoarseCommChannel::AllGather => &self.ag_workers[rank],
        };
        let shared = {
            let guard = worker_slot.lock();
            guard.as_ref().map(|w| Arc::clone(&w.shared))
        };
        if let Some(shared) = shared {
            let prev_submitted = shared.slot_submitted_epoch[slot].load(Ordering::Acquire);
            if prev_submitted > 0 {
                shared.wait_for_queued_epoch(prev_submitted);
            }
        }
    }

    fn wait_all_worker_slots_if_spawned(&self, channel: CoarseCommChannel, rank: usize) {
        let worker_slot = match channel {
            CoarseCommChannel::ReduceScatter => &self.rs_workers[rank],
            CoarseCommChannel::AllGather => &self.ag_workers[rank],
        };
        let shared = {
            let guard = worker_slot.lock();
            guard.as_ref().map(|w| Arc::clone(&w.shared))
        };
        if let Some(shared) = shared {
            let max_submitted = shared
                .slot_submitted_epoch
                .iter()
                .map(|a| a.load(Ordering::Acquire))
                .max()
                .unwrap_or(0);
            if max_submitted > 0 {
                shared.wait_for_queued_epoch(max_submitted);
            }
        }
    }

    #[inline]
    fn validate_coarse_rs_args(&self, rank: usize, shard_elems: usize) -> Result<usize> {
        let tp = self.world_size;
        if rank >= tp {
            return Err(Sm75Error::InvalidConfig(format!(
                "HostPinnedAllReduceState coarse RS rank={rank} >= world_size={tp}"
            )));
        }
        let total_elems = shard_elems.checked_mul(tp).ok_or_else(|| {
            Sm75Error::InvalidConfig("coarse RS total_elems overflow".to_string())
        })?;
        if total_elems > self.cap_elems {
            return Err(Sm75Error::InvalidConfig(format!(
                "HostPinnedAllReduceState coarse RS total_elems={total_elems} > cap_elems={}",
                self.cap_elems
            )));
        }
        Ok(total_elems)
    }

    #[inline]
    fn validate_coarse_ag_args(&self, rank: usize, shard_elems: usize) -> Result<usize> {
        let tp = self.world_size;
        if rank >= tp {
            return Err(Sm75Error::InvalidConfig(format!(
                "HostPinnedAllReduceState coarse AG rank={rank} >= world_size={tp}"
            )));
        }
        if shard_elems > self.ag_cap_shard_elems {
            return Err(Sm75Error::InvalidConfig(format!(
                "HostPinnedAllReduceState coarse AG shard_elems={shard_elems} > ag_cap_shard_elems={}",
                self.ag_cap_shard_elems
            )));
        }
        shard_elems.checked_mul(tp).ok_or_else(|| {
            Sm75Error::InvalidConfig("coarse AG total_elems overflow".to_string())
        })
    }

    #[inline]
    fn chunk_count_for_elems(num_elems: usize) -> usize {
        if num_elems == 0 {
            0
        } else if num_elems < 65_536 {
            num_elems.div_ceil(4096).clamp(1, HOST_PINNED_AR_CHUNKS)
        } else {
            HOST_PINNED_AR_CHUNKS
        }
    }

    /// Stage 1 (non-blocking): fence `stream_d2h` on `compute_stream`, enqueue 16-chunk async D2H
    /// into this rank's double-buffered portable pinned input slot, and return monotonic `epoch`.
    ///
    /// # Safety
    /// `in_ptr` must be valid for `num_elems` FP16 elements (`num_elems * 2` bytes) on rank's GPU.
    pub unsafe fn begin_d2h(
        &self,
        rank: usize,
        in_ptr: *const c_void,
        num_elems: usize,
        compute_stream: &CudaStream,
    ) -> Result<u64> {
        if rank >= self.world_size {
            return Err(Sm75Error::InvalidConfig(format!(
                "HostPinnedAllReduceState::begin_d2h rank={rank} >= world_size={}",
                self.world_size
            )));
        }
        if num_elems > self.cap_elems {
            return Err(Sm75Error::InvalidConfig(format!(
                "HostPinnedAllReduceState::begin_d2h num_elems={num_elems} > cap_elems={}",
                self.cap_elems
            )));
        }
        let epoch = self.rank_epoch[rank].0.fetch_add(1, Ordering::Relaxed) + 1;
        let slot = (epoch as usize) & HOST_PINNED_AR_SLOT_MASK;
        // Wait for any prior async coarse RS job on `slot` to finish queueing H2D and recording
        // `ev_done[slot]` BEFORE calling `cudaEventSynchronize(ev_done[slot])` or bumping `rs_coarse_done`.
        self.wait_worker_slot_if_spawned(CoarseCommChannel::ReduceScatter, rank, slot);
        if num_elems == 0 {
            self.rs_coarse_done[slot][rank]
                .0
                .store(epoch, Ordering::Release);
            return Ok(epoch);
        }
        let tp = self.world_size;
        if epoch > HOST_PINNED_AR_SLOTS as u64 {
            let prev_ep = epoch - HOST_PINNED_AR_SLOTS as u64;
            if self.is_real_cuda {
                let rt = standalone_cudart().ok_or_else(|| Sm75Error::Cuda {
                    code: -1,
                    msg: "libcudart.so unavailable in HostPinnedAllReduceState::begin_d2h"
                        .to_string(),
                })?;
                fast_event_sync(
                    rt,
                    self.ranks[rank].ev_done[slot],
                    "cudaEventSynchronize(host_pinned_prev_slot_done)",
                )?;
            }
            for peer in 0..tp {
                while self.rs_coarse_done[slot][peer].0.load(Ordering::Acquire) < prev_ep {
                    std::hint::spin_loop();
                }
            }
        }
        let num_chunks = Self::chunk_count_for_elems(num_elems);
        let dst_base = self.host_in[slot][rank].as_mut_void();

        if self.is_real_cuda {
            let rt = standalone_cudart().ok_or_else(|| Sm75Error::Cuda {
                code: -1,
                msg: "libcudart.so unavailable in HostPinnedAllReduceState::begin_d2h".to_string(),
            })?;
            let rk = &self.ranks[rank];
            cuda_check(
                (rt.event_record)(rk.ev_ready, compute_stream.raw()),
                "cudaEventRecord(host_pinned_ready)",
            )?;
            cuda_check(
                (rt.stream_wait_event)(rk.stream_d2h, rk.ev_ready, 0),
                "cudaStreamWaitEvent(host_pinned_d2h)",
            )?;
            for c in 0..num_chunks {
                let (c_start, c_end) =
                    compute_aligned_chunk_bounds(num_elems, num_chunks, c, 16);
                let c_bytes = (c_end - c_start) * 2;
                if c_bytes > 0 {
                    let src = (in_ptr as *const u8).add(c_start * 2) as *const c_void;
                    let dst = (dst_base as *mut u8).add(c_start * 2) as *mut c_void;
                    cuda_check(
                        (rt.memcpy_async)(
                            dst,
                            src,
                            c_bytes,
                            CUDA_MEMCPY_DEVICE_TO_HOST,
                            rk.stream_d2h,
                        ),
                        "cudaMemcpyAsync(host_pinned_d2h)",
                    )?;
                }
                cuda_check(
                    (rt.event_record)(rk.ev_d2h[slot][c], rk.stream_d2h),
                    "cudaEventRecord(host_pinned_d2h_chunk)",
                )?;
            }
        } else {
            std::ptr::copy_nonoverlapping(
                in_ptr as *const u8,
                dst_base as *mut u8,
                num_elems * 2,
            );
        }
        Ok(epoch)
    }

    /// Stage 2: per-chunk D2H sync -> all-rank atomic gate -> parallel `1/tp` SIMD balanced FP32
    /// reduction `(a+b)+(c+d)` -> all-rank atomic gate -> immediate async H2D on `stream_h2d`;
    /// finishes with GPU-side `compute_stream.wait_event(ev_done)` (ZERO host stall on final H2D).
    ///
    /// # Safety
    /// `out_ptr` must be valid for `num_elems` FP16 elements (`num_elems * 2` bytes) on rank's GPU,
    /// and `epoch` must match the value returned by the corresponding [`Self::begin_d2h`] call.
    pub unsafe fn finish_reduce_and_h2d(
        &self,
        rank: usize,
        out_ptr: *mut c_void,
        num_elems: usize,
        epoch: u64,
        compute_stream: &CudaStream,
    ) -> Result<()> {
        if rank >= self.world_size {
            return Err(Sm75Error::InvalidConfig(format!(
                "HostPinnedAllReduceState::finish_reduce_and_h2d rank={rank} >= world_size={}",
                self.world_size
            )));
        }
        if num_elems > self.cap_elems {
            return Err(Sm75Error::InvalidConfig(format!(
                "HostPinnedAllReduceState::finish_reduce_and_h2d num_elems={num_elems} > cap_elems={}",
                self.cap_elems
            )));
        }
        if num_elems == 0 {
            return Ok(());
        }

        let slot = (epoch as usize) & HOST_PINNED_AR_SLOT_MASK;
        let tp = self.world_size;
        let num_chunks = Self::chunk_count_for_elems(num_elems);
        let mut in_ptrs = [std::ptr::null::<u16>(); MAX_P2P_PEERS];
        for r in 0..tp {
            in_ptrs[r] = self.host_in[slot][r].as_const_u16();
        }
        let host_out_u16 = self.host_out[slot].as_mut_u16();
        let host_out_void = self.host_out[slot].as_const_void();
        let rt_opt = if self.is_real_cuda {
            Some(standalone_cudart().ok_or_else(|| Sm75Error::Cuda {
                code: -1,
                msg: "libcudart.so unavailable in HostPinnedAllReduceState::finish_reduce_and_h2d"
                    .to_string(),
            })?)
        } else {
            None
        };
        let rk = &self.ranks[rank];

        for c in 0..num_chunks {
            let (c_start, c_end) = compute_aligned_chunk_bounds(num_elems, num_chunks, c, 16);
            let c_len = c_end - c_start;

            if let Some(rt) = rt_opt {
                fast_event_sync(
                    rt,
                    rk.ev_d2h[slot][c],
                    "cudaEventSynchronize(host_pinned_d2h_chunk)",
                )?;
            }

            // Signal this rank's chunk `c` D2H is visible in `host_in[slot][rank]`.
            self.d2h_ready[slot][c][rank]
                .0
                .store(epoch, Ordering::Release);
            for peer in 0..tp {
                while self.d2h_ready[slot][c][peer].0.load(Ordering::Acquire) < epoch {
                    std::hint::spin_loop();
                }
            }

            // Reduce this rank's disjoint 1/tp slice of chunk `c` with runtime SIMD dispatch.
            let (rel_s, rel_e) = compute_aligned_chunk_bounds(c_len, tp, rank, 16);
            let slice_start = c_start + rel_s;
            let slice_len = rel_e - rel_s;
            if slice_len > 0 {
                dispatch_reduce_f16_balanced(
                    &in_ptrs[..tp],
                    host_out_u16,
                    slice_start,
                    slice_len,
                );
            }

            // Signal this rank's slice of `host_out[slot]` is reduced.
            self.reduce_ready[slot][c][rank]
                .0
                .store(epoch, Ordering::Release);
            for peer in 0..tp {
                while self.reduce_ready[slot][c][peer].0.load(Ordering::Acquire) < epoch {
                    std::hint::spin_loop();
                }
            }

            // Immediately enqueue async H2D of fully reduced chunk `c` onto `stream_h2d`.
            let c_bytes = c_len * 2;
            if c_bytes > 0 {
                let src = (host_out_void as *const u8).add(c_start * 2) as *const c_void;
                let dst = (out_ptr as *mut u8).add(c_start * 2) as *mut c_void;
                if let Some(rt) = rt_opt {
                    cuda_check(
                        (rt.memcpy_async)(
                            dst,
                            src,
                            c_bytes,
                            CUDA_MEMCPY_HOST_TO_DEVICE,
                            rk.stream_h2d,
                        ),
                        "cudaMemcpyAsync(host_pinned_h2d)",
                    )?;
                } else {
                    std::ptr::copy_nonoverlapping(src as *const u8, dst as *mut u8, c_bytes);
                }
            }
        }

        if let Some(rt) = rt_opt {
            cuda_check(
                (rt.event_record)(rk.ev_done[slot], rk.stream_h2d),
                "cudaEventRecord(host_pinned_done)",
            )?;
            cuda_check(
                (rt.stream_wait_event)(compute_stream.raw(), rk.ev_done[slot], 0),
                "cudaStreamWaitEvent(host_pinned_done)",
            )?;
        }
        self.rs_coarse_done[slot][rank]
            .0
            .store(epoch, Ordering::Release);
        Ok(())
    }

    /// Blocking-free-tail lossless FP16 AllReduce Sum (`begin_d2h` + `finish_reduce_and_h2d`).
    /// Automatically tiles if `num_elems > self.cap_elems`.
    ///
    /// # Safety
    /// `in_ptr` and `out_ptr` must be valid for `num_elems` FP16 elements on rank's GPU.
    pub unsafe fn allreduce_fp16(
        &self,
        rank: usize,
        in_ptr: *const c_void,
        out_ptr: *mut c_void,
        num_elems: usize,
        compute_stream: &CudaStream,
    ) -> Result<()> {
        if num_elems == 0 {
            return Ok(());
        }
        let mut off = 0usize;
        while off < num_elems {
            let c_elems = (num_elems - off).min(self.cap_elems);
            let in_tile = (in_ptr as *const u8).add(off * 2) as *const c_void;
            let out_tile = (out_ptr as *mut u8).add(off * 2) as *mut c_void;
            let ep = self.begin_d2h(rank, in_tile, c_elems, compute_stream)?;
            self.finish_reduce_and_h2d(rank, out_tile, c_elems, ep, compute_stream)?;
            off += c_elems;
        }
        Ok(())
    }

    /// Stage 2 (ReduceScatter variant for Sequence-Parallel HyperConnection): pairs with
    /// [`Self::begin_d2h`] (`num_elems == shard_elems * world_size`), reduces ONLY this rank's
    /// contiguous shard `[rank * shard_elems .. (rank + 1) * shard_elems)` with balanced FP32
    /// SIMD `(a+b)+(c+d)` and immediately H2Ds `1/tp` bytes (`4x` less H2D DMA, zero mid-loop
    /// second barrier!). Finishes with GPU-side `compute_stream.wait_event(ev_done)` plus a
    /// lightweight trailing `reduce_ready` fence ensuring peers finish reading `host_in[slot]`.
    ///
    /// # Safety
    /// `out_shard_ptr` must be valid for `shard_elems` FP16 elements on rank's GPU, and `epoch`
    /// must match the value returned by [`Self::begin_d2h`] for `shard_elems * world_size` elems.
    pub unsafe fn finish_reduce_scatter_h2d(
        &self,
        rank: usize,
        out_shard_ptr: *mut c_void,
        shard_elems: usize,
        epoch: u64,
        compute_stream: &CudaStream,
    ) -> Result<()> {
        let tp = self.world_size;
        if rank >= tp {
            return Err(Sm75Error::InvalidConfig(format!(
                "HostPinnedAllReduceState::finish_reduce_scatter_h2d rank={rank} >= world_size={tp}"
            )));
        }
        let total_elems = shard_elems.checked_mul(tp).ok_or_else(|| {
            Sm75Error::InvalidConfig("finish_reduce_scatter_h2d total_elems overflow".to_string())
        })?;
        if total_elems > self.cap_elems {
            return Err(Sm75Error::InvalidConfig(format!(
                "HostPinnedAllReduceState::finish_reduce_scatter_h2d total_elems={total_elems} > cap_elems={}",
                self.cap_elems
            )));
        }
        if total_elems == 0 {
            return Ok(());
        }

        let slot = (epoch as usize) & HOST_PINNED_AR_SLOT_MASK;
        let num_chunks = Self::chunk_count_for_elems(total_elems);
        let my_start = rank * shard_elems;
        let my_end = my_start + shard_elems;
        let mut in_ptrs = [std::ptr::null::<u16>(); MAX_P2P_PEERS];
        for r in 0..tp {
            in_ptrs[r] = self.host_in[slot][r].as_const_u16();
        }
        let host_out_u16 = self.host_out[slot].as_mut_u16();
        let host_out_void = self.host_out[slot].as_const_void();
        let rt_opt = if self.is_real_cuda {
            Some(standalone_cudart().ok_or_else(|| Sm75Error::Cuda {
                code: -1,
                msg: "libcudart.so unavailable in HostPinnedAllReduceState::finish_reduce_scatter_h2d"
                    .to_string(),
            })?)
        } else {
            None
        };
        let rk = &self.ranks[rank];

        for c in 0..num_chunks {
            let (c_start, c_end) = compute_aligned_chunk_bounds(total_elems, num_chunks, c, 16);

            if let Some(rt) = rt_opt {
                fast_event_sync(
                    rt,
                    rk.ev_d2h[slot][c],
                    "cudaEventSynchronize(host_pinned_rs_d2h_chunk)",
                )?;
            }

            self.d2h_ready[slot][c][rank]
                .0
                .store(epoch, Ordering::Release);
            for peer in 0..tp {
                while self.d2h_ready[slot][c][peer].0.load(Ordering::Acquire) < epoch {
                    std::hint::spin_loop();
                }
            }

            // Intersect chunk `[c_start, c_end)` with THIS rank's disjoint shard `[my_start, my_end)`:
            // zero second barrier needed before H2D because every rank writes a disjoint range!
            let ov_s = c_start.max(my_start);
            let ov_e = c_end.min(my_end);
            if ov_e > ov_s {
                let ov_len = ov_e - ov_s;
                dispatch_reduce_f16_balanced(&in_ptrs[..tp], host_out_u16, ov_s, ov_len);
                let src = (host_out_void as *const u8).add(ov_s * 2) as *const c_void;
                let dst =
                    (out_shard_ptr as *mut u8).add((ov_s - my_start) * 2) as *mut c_void;
                let ov_bytes = ov_len * 2;
                if let Some(rt) = rt_opt {
                    cuda_check(
                        (rt.memcpy_async)(
                            dst,
                            src,
                            ov_bytes,
                            CUDA_MEMCPY_HOST_TO_DEVICE,
                            rk.stream_h2d,
                        ),
                        "cudaMemcpyAsync(host_pinned_rs_h2d)",
                    )?;
                } else {
                    std::ptr::copy_nonoverlapping(src as *const u8, dst as *mut u8, ov_bytes);
                }
            }
        }

        if let Some(rt) = rt_opt {
            cuda_check(
                (rt.event_record)(rk.ev_done[slot], rk.stream_h2d),
                "cudaEventRecord(host_pinned_rs_done)",
            )?;
            cuda_check(
                (rt.stream_wait_event)(compute_stream.raw(), rk.ev_done[slot], 0),
                "cudaStreamWaitEvent(host_pinned_rs_done)",
            )?;
        }

        // Single trailing barrier (after H2D is already queued) guaranteeing all peers have finished
        // reading `host_in[slot][0..tp]` before any rank can reuse `slot` in `epoch + HOST_PINNED_AR_SLOTS`.
        self.rs_coarse_done[slot][rank]
            .0
            .store(epoch, Ordering::Release);
        let last_c = num_chunks - 1;
        self.reduce_ready[slot][last_c][rank]
            .0
            .store(epoch, Ordering::Release);
        for peer in 0..tp {
            while self.reduce_ready[slot][last_c][peer].0.load(Ordering::Acquire) < epoch {
                std::hint::spin_loop();
            }
        }
        Ok(())
    }

    /// Lossless FP16 ReduceScatter Sum (`begin_d2h` + `finish_reduce_scatter_h2d`).
    ///
    /// # Safety
    /// `in_full_ptr` must be valid for `shard_elems * world_size` FP16 elems and `out_shard_ptr`
    /// for `shard_elems` FP16 elems on rank's GPU.
    pub unsafe fn reduce_scatter_fp16(
        &self,
        rank: usize,
        in_full_ptr: *const c_void,
        out_shard_ptr: *mut c_void,
        shard_elems: usize,
        compute_stream: &CudaStream,
    ) -> Result<()> {
        let total_elems = shard_elems * self.world_size;
        if total_elems == 0 {
            return Ok(());
        }
        let ep = self.begin_d2h(rank, in_full_ptr, total_elems, compute_stream)?;
        self.finish_reduce_scatter_h2d(rank, out_shard_ptr, shard_elems, ep, compute_stream)
    }

    #[inline]
    fn ag_chunk_count_for_shard(shard_elems: usize) -> usize {
        if shard_elems == 0 {
            0
        } else if shard_elems < 16_384 {
            1
        } else {
            HOST_PINNED_AG_CHUNKS
        }
    }

    /// Stage 1 of lossless FP16 AllGather (non-blocking, dedicated 4-slot channel with
    /// zero slot collision against in-flight RS/AR): enqueues 4-chunk async D2H of `shard_elems`
    /// (`1/tp`) from `in_shard_ptr` into `ag_host_buf[slot]` and returns monotonic `epoch`.
    ///
    /// # Safety
    /// `in_shard_ptr` must be valid for `shard_elems` FP16 elements on rank's GPU.
    pub unsafe fn begin_allgather_d2h(
        &self,
        rank: usize,
        in_shard_ptr: *const c_void,
        shard_elems: usize,
        compute_stream: &CudaStream,
    ) -> Result<u64> {
        let tp = self.world_size;
        if rank >= tp {
            return Err(Sm75Error::InvalidConfig(format!(
                "HostPinnedAllReduceState::begin_allgather_d2h rank={rank} >= world_size={tp}"
            )));
        }
        if shard_elems > self.ag_cap_shard_elems {
            return Err(Sm75Error::InvalidConfig(format!(
                "HostPinnedAllReduceState::begin_allgather_d2h shard_elems={shard_elems} > ag_cap_shard_elems={}",
                self.ag_cap_shard_elems
            )));
        }
        let epoch = self.ag_rank_epoch[rank].0.fetch_add(1, Ordering::Relaxed) + 1;
        if shard_elems == 0 {
            return Ok(epoch);
        }
        let slot = (epoch as usize) & HOST_PINNED_AR_SLOT_MASK;
        // Wait for any prior async coarse AG job on `slot` before syncing `ev_done[slot]`.
        self.wait_worker_slot_if_spawned(CoarseCommChannel::AllGather, rank, slot);
        let num_chunks = Self::ag_chunk_count_for_shard(shard_elems);
        let dst_base = (self.ag_host_buf[slot].as_mut_void() as *mut u8)
            .add(rank * self.ag_cap_shard_elems * 2) as *mut c_void;

        // When reusing `slot` (`epoch > HOST_PINNED_AR_SLOTS`), ensure EVERY peer finished its
        // `epoch - HOST_PINNED_AR_SLOTS` H2D reads from `ag_host_buf[slot]` before overwriting.
        if epoch > HOST_PINNED_AR_SLOTS as u64 {
            let prev_ep = epoch - HOST_PINNED_AR_SLOTS as u64;
            if self.is_real_cuda {
                let rt = standalone_cudart().ok_or_else(|| Sm75Error::Cuda {
                    code: -1,
                    msg: "libcudart.so unavailable in begin_allgather_d2h".to_string(),
                })?;
                fast_event_sync(
                    rt,
                    self.ag_ranks[rank].ev_done[slot],
                    "cudaEventSynchronize(host_pinned_ag_prev_slot_done)",
                )?;
            }
            self.ag_h2d_done[slot][rank]
                .0
                .store(prev_ep, Ordering::Release);
            for peer in 0..tp {
                while self.ag_h2d_done[slot][peer].0.load(Ordering::Acquire) < prev_ep {
                    std::hint::spin_loop();
                }
            }
        }

        if self.is_real_cuda {
            let rt = standalone_cudart().ok_or_else(|| Sm75Error::Cuda {
                code: -1,
                msg: "libcudart.so unavailable in HostPinnedAllReduceState::begin_allgather_d2h"
                    .to_string(),
            })?;
            let rk = &self.ag_ranks[rank];
            cuda_check(
                (rt.event_record)(rk.ev_ready, compute_stream.raw()),
                "cudaEventRecord(host_pinned_ag_ready)",
            )?;
            cuda_check(
                (rt.stream_wait_event)(rk.stream_d2h, rk.ev_ready, 0),
                "cudaStreamWaitEvent(host_pinned_ag_d2h)",
            )?;
            for c in 0..num_chunks {
                let (c_start, c_end) =
                    compute_aligned_chunk_bounds(shard_elems, num_chunks, c, 16);
                let c_bytes = (c_end - c_start) * 2;
                if c_bytes > 0 {
                    let src = (in_shard_ptr as *const u8).add(c_start * 2) as *const c_void;
                    let dst = (dst_base as *mut u8).add(c_start * 2) as *mut c_void;
                    cuda_check(
                        (rt.memcpy_async)(
                            dst,
                            src,
                            c_bytes,
                            CUDA_MEMCPY_DEVICE_TO_HOST,
                            rk.stream_d2h,
                        ),
                        "cudaMemcpyAsync(host_pinned_ag_d2h)",
                    )?;
                }
                cuda_check(
                    (rt.event_record)(rk.ev_d2h[slot][c], rk.stream_d2h),
                    "cudaEventRecord(host_pinned_ag_d2h_chunk)",
                )?;
            }
        } else {
            std::ptr::copy_nonoverlapping(
                in_shard_ptr as *const u8,
                dst_base as *mut u8,
                shard_elems * 2,
            );
        }
        Ok(epoch)
    }

    /// Stage 2 of lossless FP16 AllGather: waits per chunk on `ag_d2h_ready`, immediately enqueues
    /// async H2D from all `p in 0..tp` slices of `ag_host_buf[slot]` into `out_full_ptr + p * shard_elems * 2`
    /// (zero CPU math, 0% SM occupancy!), and fences `compute_stream` on `ev_done[slot]`.
    ///
    /// # Safety
    /// `out_full_ptr` must be valid for `shard_elems * world_size` FP16 elements on rank's GPU.
    pub unsafe fn finish_allgather_h2d(
        &self,
        rank: usize,
        out_full_ptr: *mut c_void,
        shard_elems: usize,
        epoch: u64,
        compute_stream: &CudaStream,
    ) -> Result<()> {
        let tp = self.world_size;
        if rank >= tp {
            return Err(Sm75Error::InvalidConfig(format!(
                "HostPinnedAllReduceState::finish_allgather_h2d rank={rank} >= world_size={tp}"
            )));
        }
        if shard_elems > self.ag_cap_shard_elems {
            return Err(Sm75Error::InvalidConfig(format!(
                "HostPinnedAllReduceState::finish_allgather_h2d shard_elems={shard_elems} > ag_cap_shard_elems={}",
                self.ag_cap_shard_elems
            )));
        }
        if shard_elems == 0 {
            return Ok(());
        }

        let slot = (epoch as usize) & HOST_PINNED_AR_SLOT_MASK;
        let num_chunks = Self::ag_chunk_count_for_shard(shard_elems);
        let shard_bytes = shard_elems * 2;
        let rt_opt = if self.is_real_cuda {
            Some(standalone_cudart().ok_or_else(|| Sm75Error::Cuda {
                code: -1,
                msg: "libcudart.so unavailable in HostPinnedAllReduceState::finish_allgather_h2d"
                    .to_string(),
            })?)
        } else {
            None
        };
        let rk = &self.ag_ranks[rank];

        for c in 0..num_chunks {
            let (c_start, c_end) = compute_aligned_chunk_bounds(shard_elems, num_chunks, c, 16);
            let c_bytes = (c_end - c_start) * 2;

            if let Some(rt) = rt_opt {
                fast_event_sync(
                    rt,
                    rk.ev_d2h[slot][c],
                    "cudaEventSynchronize(host_pinned_ag_d2h_chunk)",
                )?;
            }

            self.ag_d2h_ready[slot][c][rank]
                .0
                .store(epoch, Ordering::Release);
            for peer in 0..tp {
                while self.ag_d2h_ready[slot][c][peer].0.load(Ordering::Acquire) < epoch {
                    std::hint::spin_loop();
                }
            }

            if c_bytes > 0 {
                for p in 0..tp {
                    let src = (self.ag_host_buf[slot].as_const_void() as *const u8)
                        .add(p * self.ag_cap_shard_elems * 2 + c_start * 2)
                        as *const c_void;
                    let dst = (out_full_ptr as *mut u8)
                        .add(p * shard_bytes + c_start * 2) as *mut c_void;
                    if let Some(rt) = rt_opt {
                        cuda_check(
                            (rt.memcpy_async)(
                                dst,
                                src,
                                c_bytes,
                                CUDA_MEMCPY_HOST_TO_DEVICE,
                                rk.stream_h2d,
                            ),
                            "cudaMemcpyAsync(host_pinned_ag_h2d)",
                        )?;
                    } else {
                        std::ptr::copy_nonoverlapping(src as *const u8, dst as *mut u8, c_bytes);
                    }
                }
            }
        }

        if let Some(rt) = rt_opt {
            cuda_check(
                (rt.event_record)(rk.ev_done[slot], rk.stream_h2d),
                "cudaEventRecord(host_pinned_ag_done)",
            )?;
            cuda_check(
                (rt.stream_wait_event)(compute_stream.raw(), rk.ev_done[slot], 0),
                "cudaStreamWaitEvent(host_pinned_ag_done)",
            )?;
        }
        Ok(())
    }

    /// Blocking-free-tail lossless FP16 AllGather (`begin_allgather_d2h` + `finish_allgather_h2d`).
    ///
    /// # Safety
    /// `in_shard_ptr` must be valid for `shard_elems` FP16 elements and `out_full_ptr` for
    /// `shard_elems * world_size` FP16 elements on rank's GPU.
    pub unsafe fn allgather_fp16(
        &self,
        rank: usize,
        in_shard_ptr: *const c_void,
        out_full_ptr: *mut c_void,
        shard_elems: usize,
        compute_stream: &CudaStream,
    ) -> Result<()> {
        if shard_elems == 0 {
            return Ok(());
        }
        let ep = self.begin_allgather_d2h(rank, in_shard_ptr, shard_elems, compute_stream)?;
        self.finish_allgather_h2d(rank, out_full_ptr, shard_elems, ep, compute_stream)
    }

    /* ===================================================================== */
    /* Contract C-104: Lossless Coarse-Shard `tp`-Chunk RS + 1-Copy AG       */
    /* 1 event sync + 1 cross-rank barrier + AVX-512F/AVX2+F16C FP32 reduce  */
    /* + 1 contiguous H2D copy (zero lossy compression, 4-slot ring).        */
    /* ===================================================================== */

    /// Stage 1 of lossless coarse-shard FP16 ReduceScatter: splits `[0 .. tp * shard_elems)`
    /// into `tp` shard-aligned chunks `[p * shard_elems .. (p + 1) * shard_elems)` copied in
    /// rotated order `p = (rank + k) % tp` onto `stream_d2h`, recording **1** event `ev_d2h[slot][0]`.
    ///
    /// Pairs with [`Self::finish_reduce_scatter_coarse_h2d`]. Up to `HOST_PINNED_AR_SLOTS` (`4`)
    /// epochs may be in flight simultaneously on this channel.
    ///
    /// # Safety
    /// `in_full_ptr` must be valid for `shard_elems * world_size` FP16 elements on rank's GPU.
    pub unsafe fn begin_reduce_scatter_coarse_d2h(
        &self,
        rank: usize,
        in_full_ptr: *const c_void,
        shard_elems: usize,
        compute_stream: &CudaStream,
    ) -> Result<u64> {
        let total_elems = self.validate_coarse_rs_args(rank, shard_elems)?;
        let tp = self.world_size;
        let epoch = self.rank_epoch[rank].0.fetch_add(1, Ordering::Relaxed) + 1;
        let slot = (epoch as usize) & HOST_PINNED_AR_SLOT_MASK;
        // Wait for any prior async coarse RS job on `slot` before syncing `ev_done[slot]` or bumping `rs_coarse_done`.
        self.wait_worker_slot_if_spawned(CoarseCommChannel::ReduceScatter, rank, slot);
        if total_elems == 0 {
            self.rs_coarse_done[slot][rank]
                .0
                .store(epoch, Ordering::Release);
            return Ok(epoch);
        }

        // Wait for slot reuse safety (`epoch - HOST_PINNED_AR_SLOTS`) only when wrapping the 4-slot ring.
        if epoch > HOST_PINNED_AR_SLOTS as u64 {
            let prev_ep = epoch - HOST_PINNED_AR_SLOTS as u64;
            if self.is_real_cuda {
                let rt = standalone_cudart().ok_or_else(|| Sm75Error::Cuda {
                    code: -1,
                    msg: "libcudart.so unavailable in begin_reduce_scatter_coarse_d2h".to_string(),
                })?;
                fast_event_sync(
                    rt,
                    self.ranks[rank].ev_done[slot],
                    "cudaEventSynchronize(host_pinned_rs_coarse_prev_slot_done)",
                )?;
            }
            for peer in 0..tp {
                while self.rs_coarse_done[slot][peer].0.load(Ordering::Acquire) < prev_ep {
                    std::hint::spin_loop();
                }
            }
        }

        let dst_base = self.host_in[slot][rank].as_mut_void();
        let shard_bytes = shard_elems * 2;
        if self.is_real_cuda {
            let rt = standalone_cudart().ok_or_else(|| Sm75Error::Cuda {
                code: -1,
                msg: "libcudart.so unavailable in begin_reduce_scatter_coarse_d2h".to_string(),
            })?;
            let rk = &self.ranks[rank];
            cuda_check(
                (rt.event_record)(rk.ev_ready, compute_stream.raw()),
                "cudaEventRecord(host_pinned_rs_coarse_ready)",
            )?;
            cuda_check(
                (rt.stream_wait_event)(rk.stream_d2h, rk.ev_ready, 0),
                "cudaStreamWaitEvent(host_pinned_rs_coarse_d2h)",
            )?;
            for k in 0..tp {
                let target_shard = (rank + k) % tp;
                let byte_off = target_shard * shard_bytes;
                let src = (in_full_ptr as *const u8).add(byte_off) as *const c_void;
                let dst = (dst_base as *mut u8).add(byte_off) as *mut c_void;
                cuda_check(
                    (rt.memcpy_async)(
                        dst,
                        src,
                        shard_bytes,
                        CUDA_MEMCPY_DEVICE_TO_HOST,
                        rk.stream_d2h,
                    ),
                    "cudaMemcpyAsync(host_pinned_rs_coarse_d2h)",
                )?;
            }
            cuda_check(
                (rt.event_record)(rk.ev_d2h[slot][0], rk.stream_d2h),
                "cudaEventRecord(host_pinned_rs_coarse_d2h_done)",
            )?;
        } else {
            for k in 0..tp {
                let target_shard = (rank + k) % tp;
                let byte_off = target_shard * shard_bytes;
                let src = (in_full_ptr as *const u8).add(byte_off);
                let dst = (dst_base as *mut u8).add(byte_off);
                std::ptr::copy_nonoverlapping(src, dst, shard_bytes);
            }
        }
        Ok(epoch)
    }

    pub(super) unsafe fn finish_reduce_scatter_coarse_h2d_impl(
        &self,
        rank: usize,
        out_shard_ptr: *mut c_void,
        shard_elems: usize,
        epoch: u64,
        wait_stream: Option<&CudaStream>,
    ) -> Result<()> {
        let total_elems = self.validate_coarse_rs_args(rank, shard_elems)?;
        if total_elems == 0 {
            return Ok(());
        }
        let tp = self.world_size;
        let slot = (epoch as usize) & HOST_PINNED_AR_SLOT_MASK;
        let my_start = rank * shard_elems;
        let shard_bytes = shard_elems * 2;
        let rk = &self.ranks[rank];
        let rt_opt = if self.is_real_cuda {
            Some(standalone_cudart().ok_or_else(|| Sm75Error::Cuda {
                code: -1,
                msg: "libcudart.so unavailable in finish_reduce_scatter_coarse_h2d".to_string(),
            })?)
        } else {
            None
        };

        // Exactly 1 CUDA event sync + 1 cross-rank barrier per ReduceScatter.
        if let Some(rt) = rt_opt {
            fast_event_sync(
                rt,
                rk.ev_d2h[slot][0],
                "cudaEventSynchronize(host_pinned_rs_coarse_d2h)",
            )?;
        }
        self.d2h_ready[slot][0][rank]
            .0
            .store(epoch, Ordering::Release);
        for peer in 0..tp {
            while self.d2h_ready[slot][0][peer].0.load(Ordering::Acquire) < epoch {
                std::hint::spin_loop();
            }
        }

        // Lossless AVX-512F / AVX2+F16C balanced FP32 sum over this rank's contiguous shard.
        let mut in_ptrs = [std::ptr::null::<u16>(); MAX_P2P_PEERS];
        for r in 0..tp {
            in_ptrs[r] = self.host_in[slot][r].as_const_u16();
        }
        let host_out_u16 = self.host_out[slot].as_mut_u16();
        dispatch_reduce_f16_balanced(&in_ptrs[..tp], host_out_u16, my_start, shard_elems);

        // Signal peers we finished reading `host_in[slot][0..tp]` (zero spin wait here!).
        self.rs_coarse_done[slot][rank]
            .0
            .store(epoch, Ordering::Release);

        // Exactly 1 single contiguous H2D copy of this rank's reduced shard.
        let src = (self.host_out[slot].as_const_void() as *const u8).add(my_start * 2)
            as *const c_void;
        if let Some(rt) = rt_opt {
            cuda_check(
                (rt.memcpy_async)(
                    out_shard_ptr,
                    src,
                    shard_bytes,
                    CUDA_MEMCPY_HOST_TO_DEVICE,
                    rk.stream_h2d,
                ),
                "cudaMemcpyAsync(host_pinned_rs_coarse_h2d)",
            )?;
            cuda_check(
                (rt.event_record)(rk.ev_done[slot], rk.stream_h2d),
                "cudaEventRecord(host_pinned_rs_coarse_done)",
            )?;
            if let Some(cs) = wait_stream {
                cuda_check(
                    (rt.stream_wait_event)(cs.raw(), rk.ev_done[slot], 0),
                    "cudaStreamWaitEvent(host_pinned_rs_coarse_done)",
                )?;
            }
        } else {
            std::ptr::copy_nonoverlapping(src as *const u8, out_shard_ptr as *mut u8, shard_bytes);
        }
        Ok(())
    }

    /// Stage 2 of lossless coarse-shard FP16 ReduceScatter: performs **1** `cudaEventSynchronize`,
    /// **1** cross-rank barrier, balanced FP32 SIMD reduction over `[rank * shard .. (rank+1) * shard)`,
    /// and **1** single contiguous H2D copy, fencing `compute_stream` via `ev_done[slot]`.
    ///
    /// # Safety
    /// `out_shard_ptr` must be valid for `shard_elems` FP16 elements on rank's GPU, and `epoch`
    /// must match the value returned by [`Self::begin_reduce_scatter_coarse_d2h`].
    pub unsafe fn finish_reduce_scatter_coarse_h2d(
        &self,
        rank: usize,
        out_shard_ptr: *mut c_void,
        shard_elems: usize,
        epoch: u64,
        compute_stream: &CudaStream,
    ) -> Result<()> {
        self.finish_reduce_scatter_coarse_h2d_impl(
            rank,
            out_shard_ptr,
            shard_elems,
            epoch,
            Some(compute_stream),
        )
    }

    /// Convenience synchronous wrapper for lossless coarse-shard FP16 ReduceScatter.
    ///
    /// # Safety
    /// `in_full_ptr` must be valid for `shard_elems * world_size` FP16 elems and `out_shard_ptr`
    /// for `shard_elems` FP16 elems on rank's GPU.
    pub unsafe fn reduce_scatter_coarse_fp16(
        &self,
        rank: usize,
        in_full_ptr: *const c_void,
        out_shard_ptr: *mut c_void,
        shard_elems: usize,
        compute_stream: &CudaStream,
    ) -> Result<()> {
        if shard_elems == 0 {
            return Ok(());
        }
        let ep = self.begin_reduce_scatter_coarse_d2h(
            rank,
            in_full_ptr,
            shard_elems,
            compute_stream,
        )?;
        self.finish_reduce_scatter_coarse_h2d(
            rank,
            out_shard_ptr,
            shard_elems,
            ep,
            compute_stream,
        )
    }

    /// Stage 1 of lossless contiguous 1-copy FP16 AllGather: rank `p` D2Hs directly into
    /// `&ag_host_buf[slot][p * shard_elems]` (contiguous `[tp, shard_elems]` layout) and records
    /// **1** event `ev_d2h[slot][0]`.
    ///
    /// Pairs with [`Self::finish_allgather_coarse_h2d`]. Up to `HOST_PINNED_AR_SLOTS` (`4`) epochs
    /// may be in flight simultaneously on this channel.
    ///
    /// # Safety
    /// `in_shard_ptr` must be valid for `shard_elems` FP16 elements on rank's GPU.
    pub unsafe fn begin_allgather_coarse_d2h(
        &self,
        rank: usize,
        in_shard_ptr: *const c_void,
        shard_elems: usize,
        compute_stream: &CudaStream,
    ) -> Result<u64> {
        let total_elems = self.validate_coarse_ag_args(rank, shard_elems)?;
        let tp = self.world_size;
        let epoch = self.ag_rank_epoch[rank].0.fetch_add(1, Ordering::Relaxed) + 1;
        if total_elems == 0 {
            return Ok(epoch);
        }
        let slot = (epoch as usize) & HOST_PINNED_AR_SLOT_MASK;
        // Wait for any prior async coarse AG job on `slot` before syncing `ev_done[slot]`.
        self.wait_worker_slot_if_spawned(CoarseCommChannel::AllGather, rank, slot);
        let shard_bytes = shard_elems * 2;

        if epoch > HOST_PINNED_AR_SLOTS as u64 {
            let prev_ep = epoch - HOST_PINNED_AR_SLOTS as u64;
            if self.is_real_cuda {
                let rt = standalone_cudart().ok_or_else(|| Sm75Error::Cuda {
                    code: -1,
                    msg: "libcudart.so unavailable in begin_allgather_coarse_d2h".to_string(),
                })?;
                fast_event_sync(
                    rt,
                    self.ag_ranks[rank].ev_done[slot],
                    "cudaEventSynchronize(host_pinned_ag_coarse_prev_slot_done)",
                )?;
            }
            self.ag_h2d_done[slot][rank]
                .0
                .store(prev_ep, Ordering::Release);
            for peer in 0..tp {
                while self.ag_h2d_done[slot][peer].0.load(Ordering::Acquire) < prev_ep {
                    std::hint::spin_loop();
                }
            }
        }

        let dst = (self.ag_host_buf[slot].as_mut_void() as *mut u8).add(rank * shard_bytes)
            as *mut c_void;
        if self.is_real_cuda {
            let rt = standalone_cudart().ok_or_else(|| Sm75Error::Cuda {
                code: -1,
                msg: "libcudart.so unavailable in begin_allgather_coarse_d2h".to_string(),
            })?;
            let rk = &self.ag_ranks[rank];
            cuda_check(
                (rt.event_record)(rk.ev_ready, compute_stream.raw()),
                "cudaEventRecord(host_pinned_ag_coarse_ready)",
            )?;
            cuda_check(
                (rt.stream_wait_event)(rk.stream_d2h, rk.ev_ready, 0),
                "cudaStreamWaitEvent(host_pinned_ag_coarse_d2h)",
            )?;
            cuda_check(
                (rt.memcpy_async)(
                    dst,
                    in_shard_ptr,
                    shard_bytes,
                    CUDA_MEMCPY_DEVICE_TO_HOST,
                    rk.stream_d2h,
                ),
                "cudaMemcpyAsync(host_pinned_ag_coarse_d2h)",
            )?;
            cuda_check(
                (rt.event_record)(rk.ev_d2h[slot][0], rk.stream_d2h),
                "cudaEventRecord(host_pinned_ag_coarse_d2h_done)",
            )?;
        } else {
            std::ptr::copy_nonoverlapping(in_shard_ptr as *const u8, dst as *mut u8, shard_bytes);
        }
        Ok(epoch)
    }

    pub(super) unsafe fn finish_allgather_coarse_h2d_impl(
        &self,
        rank: usize,
        out_full_ptr: *mut c_void,
        shard_elems: usize,
        epoch: u64,
        wait_stream: Option<&CudaStream>,
    ) -> Result<()> {
        let total_elems = self.validate_coarse_ag_args(rank, shard_elems)?;
        if total_elems == 0 {
            return Ok(());
        }
        let tp = self.world_size;
        let slot = (epoch as usize) & HOST_PINNED_AR_SLOT_MASK;
        let total_bytes = total_elems * 2;
        let rk = &self.ag_ranks[rank];
        let rt_opt = if self.is_real_cuda {
            Some(standalone_cudart().ok_or_else(|| Sm75Error::Cuda {
                code: -1,
                msg: "libcudart.so unavailable in finish_allgather_coarse_h2d".to_string(),
            })?)
        } else {
            None
        };

        // Exactly 1 CUDA event sync + 1 cross-rank barrier + 1 single contiguous H2D copy.
        if let Some(rt) = rt_opt {
            fast_event_sync(
                rt,
                rk.ev_d2h[slot][0],
                "cudaEventSynchronize(host_pinned_ag_coarse_d2h)",
            )?;
        }
        self.ag_d2h_ready[slot][0][rank]
            .0
            .store(epoch, Ordering::Release);
        for peer in 0..tp {
            while self.ag_d2h_ready[slot][0][peer].0.load(Ordering::Acquire) < epoch {
                std::hint::spin_loop();
            }
        }

        let src = self.ag_host_buf[slot].as_const_void();
        if let Some(rt) = rt_opt {
            cuda_check(
                (rt.memcpy_async)(
                    out_full_ptr,
                    src,
                    total_bytes,
                    CUDA_MEMCPY_HOST_TO_DEVICE,
                    rk.stream_h2d,
                ),
                "cudaMemcpyAsync(host_pinned_ag_coarse_h2d)",
            )?;
            cuda_check(
                (rt.event_record)(rk.ev_done[slot], rk.stream_h2d),
                "cudaEventRecord(host_pinned_ag_coarse_done)",
            )?;
            if let Some(cs) = wait_stream {
                cuda_check(
                    (rt.stream_wait_event)(cs.raw(), rk.ev_done[slot], 0),
                    "cudaStreamWaitEvent(host_pinned_ag_coarse_done)",
                )?;
            }
        } else {
            std::ptr::copy_nonoverlapping(src as *const u8, out_full_ptr as *mut u8, total_bytes);
        }
        Ok(())
    }

    /// Stage 2 of lossless contiguous 1-copy FP16 AllGather: performs **1** `cudaEventSynchronize`,
    /// **1** cross-rank barrier, and **1** single contiguous `total_elems * 2` B `cudaMemcpyAsync`
    /// H2D, fencing `compute_stream` via `ev_done[slot]`.
    ///
    /// # Safety
    /// `out_full_ptr` must be valid for `shard_elems * world_size` FP16 elements on rank's GPU.
    pub unsafe fn finish_allgather_coarse_h2d(
        &self,
        rank: usize,
        out_full_ptr: *mut c_void,
        shard_elems: usize,
        epoch: u64,
        compute_stream: &CudaStream,
    ) -> Result<()> {
        self.finish_allgather_coarse_h2d_impl(
            rank,
            out_full_ptr,
            shard_elems,
            epoch,
            Some(compute_stream),
        )
    }

    /// Convenience synchronous wrapper for lossless contiguous 1-copy FP16 AllGather.
    ///
    /// # Safety
    /// `in_shard_ptr` must be valid for `shard_elems` FP16 elements and `out_full_ptr` for
    /// `shard_elems * world_size` FP16 elements on rank's GPU.
    pub unsafe fn allgather_coarse_fp16(
        &self,
        rank: usize,
        in_shard_ptr: *const c_void,
        out_full_ptr: *mut c_void,
        shard_elems: usize,
        compute_stream: &CudaStream,
    ) -> Result<()> {
        if shard_elems == 0 {
            return Ok(());
        }
        let ep = self.begin_allgather_coarse_d2h(rank, in_shard_ptr, shard_elems, compute_stream)?;
        self.finish_allgather_coarse_h2d(rank, out_full_ptr, shard_elems, ep, compute_stream)
    }

    /// Submit a non-blocking coarse-shard FP16 ReduceScatter to this rank's dedicated
    /// `CoarseSp4CommWorker` helper thread (or run synchronously when `SM75_HOST_COMM_ASYNC=0`).
    ///
    /// The GPU worker thread returns immediately after enqueueing D2H so it can continue launching
    /// compute (`HC/4` or next microbatch), synchronizing via [`Self::wait_coarse_ticket`] only
    /// when `out_shard_ptr` is actually consumed.
    ///
    /// # Safety
    /// `in_full_ptr` (`shard_elems * world_size` FP16) and `out_shard_ptr` (`shard_elems` FP16)
    /// must remain valid on rank's GPU until [`Self::wait_coarse_ticket`] and the consuming stream
    /// finish.
    pub unsafe fn submit_reduce_scatter_coarse(
        self: &Arc<Self>,
        rank: usize,
        in_full_ptr: *const c_void,
        out_shard_ptr: *mut c_void,
        shard_elems: usize,
        compute_stream: &CudaStream,
    ) -> Result<CoarseSp4CommTicket> {
        let total_elems = self.validate_coarse_rs_args(rank, shard_elems)?;
        if total_elems == 0 {
            return Ok(CoarseSp4CommTicket {
                channel: CoarseCommChannel::ReduceScatter,
                rank,
                epoch: 0,
                slot: 0,
                async_state: None,
            });
        }
        if !self.coarse_async_enabled() {
            let ep = self.begin_reduce_scatter_coarse_d2h(
                rank,
                in_full_ptr,
                shard_elems,
                compute_stream,
            )?;
            self.finish_reduce_scatter_coarse_h2d(
                rank,
                out_shard_ptr,
                shard_elems,
                ep,
                compute_stream,
            )?;
            return Ok(CoarseSp4CommTicket {
                channel: CoarseCommChannel::ReduceScatter,
                rank,
                epoch: ep,
                slot: (ep as usize) & HOST_PINNED_AR_SLOT_MASK,
                async_state: None,
            });
        }

        let shared = self.get_or_spawn_coarse_worker(CoarseCommChannel::ReduceScatter, rank)?;
        // `begin_reduce_scatter_coarse_d2h` waits on `slot_submitted_epoch[slot]` before touching `ev_done[slot]`.
        let epoch = self.begin_reduce_scatter_coarse_d2h(
            rank,
            in_full_ptr,
            shard_elems,
            compute_stream,
        )?;
        let slot = (epoch as usize) & HOST_PINNED_AR_SLOT_MASK;
        let ticket = Arc::new(CoarseTicketState::new());
        {
            let mut guard = shared.mu.lock().unwrap_or_else(|e| e.into_inner());
            guard.jobs.push_back(CoarseJob {
                channel: CoarseCommChannel::ReduceScatter,
                rank,
                out_ptr: out_shard_ptr as usize,
                shard_elems,
                epoch,
                ticket: Arc::clone(&ticket),
                owner: Arc::downgrade(self),
            });
            shared.slot_submitted_epoch[slot].store(epoch, Ordering::Release);
            shared.has_work.store(true, Ordering::Release);
            shared.cv.notify_all();
        }
        Ok(CoarseSp4CommTicket {
            channel: CoarseCommChannel::ReduceScatter,
            rank,
            epoch,
            slot,
            async_state: Some((shared, ticket)),
        })
    }

    /// Submit a non-blocking contiguous 1-copy FP16 AllGather to this rank's dedicated
    /// `CoarseSp4CommWorker` helper thread (or run synchronously when `SM75_HOST_COMM_ASYNC=0`).
    ///
    /// # Safety
    /// `in_shard_ptr` (`shard_elems` FP16) and `out_full_ptr` (`shard_elems * world_size` FP16)
    /// must remain valid on rank's GPU until [`Self::wait_coarse_ticket`] and the consuming stream
    /// finish.
    pub unsafe fn submit_allgather_coarse(
        self: &Arc<Self>,
        rank: usize,
        in_shard_ptr: *const c_void,
        out_full_ptr: *mut c_void,
        shard_elems: usize,
        compute_stream: &CudaStream,
    ) -> Result<CoarseSp4CommTicket> {
        let total_elems = self.validate_coarse_ag_args(rank, shard_elems)?;
        if total_elems == 0 {
            return Ok(CoarseSp4CommTicket {
                channel: CoarseCommChannel::AllGather,
                rank,
                epoch: 0,
                slot: 0,
                async_state: None,
            });
        }
        if !self.coarse_async_enabled() {
            let ep = self.begin_allgather_coarse_d2h(
                rank,
                in_shard_ptr,
                shard_elems,
                compute_stream,
            )?;
            self.finish_allgather_coarse_h2d(
                rank,
                out_full_ptr,
                shard_elems,
                ep,
                compute_stream,
            )?;
            return Ok(CoarseSp4CommTicket {
                channel: CoarseCommChannel::AllGather,
                rank,
                epoch: ep,
                slot: (ep as usize) & HOST_PINNED_AR_SLOT_MASK,
                async_state: None,
            });
        }

        let shared = self.get_or_spawn_coarse_worker(CoarseCommChannel::AllGather, rank)?;
        // `begin_allgather_coarse_d2h` waits on `slot_submitted_epoch[slot]` before touching `ev_done[slot]`.
        let epoch = self.begin_allgather_coarse_d2h(
            rank,
            in_shard_ptr,
            shard_elems,
            compute_stream,
        )?;
        let slot = (epoch as usize) & HOST_PINNED_AR_SLOT_MASK;
        let ticket = Arc::new(CoarseTicketState::new());
        {
            let mut guard = shared.mu.lock().unwrap_or_else(|e| e.into_inner());
            guard.jobs.push_back(CoarseJob {
                channel: CoarseCommChannel::AllGather,
                rank,
                out_ptr: out_full_ptr as usize,
                shard_elems,
                epoch,
                ticket: Arc::clone(&ticket),
                owner: Arc::downgrade(self),
            });
            shared.slot_submitted_epoch[slot].store(epoch, Ordering::Release);
            shared.has_work.store(true, Ordering::Release);
            shared.cv.notify_all();
        }
        Ok(CoarseSp4CommTicket {
            channel: CoarseCommChannel::AllGather,
            rank,
            epoch,
            slot,
            async_state: Some((shared, ticket)),
        })
    }

    /// Wait until the async helper thread has queued H2D and recorded `ev_done[slot]` for
    /// `ticket`, then fence `consume_stream` on `ev_done[slot]` via `cudaStreamWaitEvent`
    /// (zero host stall on the H2D DMA itself!). No-op when `ticket.is_sync_completed()`.
    pub fn wait_coarse_ticket(
        &self,
        ticket: CoarseSp4CommTicket,
        consume_stream: &CudaStream,
    ) -> Result<()> {
        let Some((shared, state)) = ticket.async_state else {
            return Ok(());
        };
        state.wait_queued(&shared)?;
        if self.is_real_cuda {
            let rt = standalone_cudart().ok_or_else(|| Sm75Error::Cuda {
                code: -1,
                msg: "libcudart.so unavailable in wait_coarse_ticket".to_string(),
            })?;
            let ev_done = match ticket.channel {
                CoarseCommChannel::ReduceScatter => self.ranks[ticket.rank].ev_done[ticket.slot],
                CoarseCommChannel::AllGather => self.ag_ranks[ticket.rank].ev_done[ticket.slot],
            };
            cuda_check(
                unsafe { (rt.stream_wait_event)(consume_stream.raw(), ev_done, 0) },
                "cudaStreamWaitEvent(host_pinned_coarse_ticket)",
            )?;
        }
        Ok(())
    }

    /// Lossless bitwise-exact `i32` AllGather (Contract `C-402`): gathers `shard_i32_elems`
    /// `i32` values from every rank `0..world_size` into contiguous `[world_size, shard_i32_elems]`
    /// layout on `out_full_i32` (`N i32 == 2 * N u16`, zero arithmetic, zero NCCL fallback).
    ///
    /// - Fast 1-shot path (`shard_i32_elems * 2 <= ag_cap_shard_elems`): routes via
    ///   [`Self::submit_allgather_coarse`] + [`Self::wait_coarse_ticket`] to FIFO-serialize
    ///   cleanly behind any in-flight coarse AG ticket on `CoarseSp4CommWorker`.
    /// - Automatic tiled path (`shard_i32_elems * 2 > ag_cap_shard_elems`): drains any in-flight
    ///   `CoarseSp4CommWorker` AG jobs and chunks into tiles of `<= ag_cap_shard_elems / 2` `i32`s,
    ///   placing each rank `p`'s slice directly at `out_full_i32[p * shard_i32_elems + off ..]`.
    ///
    /// # Safety
    /// `in_shard_i32` (`shard_i32_elems` `i32`) and `out_full_i32`
    /// (`shard_i32_elems * world_size` `i32`) must be valid device pointers on `rank`'s GPU.
    pub unsafe fn all_gather_i32(
        self: &Arc<Self>,
        rank: usize,
        in_shard_i32: *const i32,
        out_full_i32: *mut i32,
        shard_i32_elems: usize,
        compute_stream: &CudaStream,
    ) -> Result<()> {
        let tp = self.world_size;
        if rank >= tp {
            return Err(Sm75Error::InvalidConfig(format!(
                "HostPinnedAllReduceState::all_gather_i32 rank={rank} >= world_size={tp}"
            )));
        }
        if shard_i32_elems == 0 {
            return Ok(());
        }
        if in_shard_i32.is_null() || out_full_i32.is_null() {
            return Err(Sm75Error::InvalidConfig(
                "HostPinnedAllReduceState::all_gather_i32 null pointer".to_string(),
            ));
        }
        let shard_fp16_elems = shard_i32_elems.checked_mul(2).ok_or_else(|| {
            Sm75Error::InvalidConfig(
                "HostPinnedAllReduceState::all_gather_i32 element overflow".to_string(),
            )
        })?;
        let total_shard_bytes = shard_i32_elems.checked_mul(4).ok_or_else(|| {
            Sm75Error::InvalidConfig(
                "HostPinnedAllReduceState::all_gather_i32 byte overflow".to_string(),
            )
        })?;
        let _ = total_shard_bytes.checked_mul(tp).ok_or_else(|| {
            Sm75Error::InvalidConfig(
                "HostPinnedAllReduceState::all_gather_i32 total byte overflow".to_string(),
            )
        })?;

        if shard_fp16_elems <= self.ag_cap_shard_elems {
            let tk = self.submit_allgather_coarse(
                rank,
                in_shard_i32 as *const c_void,
                out_full_i32 as *mut c_void,
                shard_fp16_elems,
                compute_stream,
            )?;
            return self.wait_coarse_ticket(tk, compute_stream);
        }

        // Tiled path: drain all in-flight AG worker jobs before touching `ag_ranks[rank].stream_h2d`.
        self.wait_all_worker_slots_if_spawned(CoarseCommChannel::AllGather, rank);
        let rt_opt = if self.is_real_cuda {
            let rt = standalone_cudart().ok_or_else(|| Sm75Error::Cuda {
                code: -1,
                msg: "libcudart.so unavailable in HostPinnedAllReduceState::all_gather_i32"
                    .to_string(),
            })?;
            ensure_current_device(rt, self.device_ids[rank])?;
            Some(rt)
        } else {
            None
        };

        let tile_cap_i32 = (self.ag_cap_shard_elems / 2).max(1);
        let rk = &self.ag_ranks[rank];
        let mut off = 0usize;
        let mut last_slot: Option<usize> = None;
        while off < shard_i32_elems {
            let ct_i32 = (shard_i32_elems - off).min(tile_cap_i32);
            let ct_fp16 = ct_i32 * 2;
            let ct_bytes = ct_i32 * 4;
            let in_tile = in_shard_i32.add(off) as *const c_void;

            let ep = self.begin_allgather_coarse_d2h(rank, in_tile, ct_fp16, compute_stream)?;
            let slot = (ep as usize) & HOST_PINNED_AR_SLOT_MASK;

            if let Some(rt) = rt_opt {
                fast_event_sync(
                    rt,
                    rk.ev_d2h[slot][0],
                    "cudaEventSynchronize(host_pinned_ag_i32_d2h)",
                )?;
            }
            self.ag_d2h_ready[slot][0][rank]
                .0
                .store(ep, Ordering::Release);
            for peer in 0..tp {
                while self.ag_d2h_ready[slot][0][peer].0.load(Ordering::Acquire) < ep {
                    std::hint::spin_loop();
                }
            }

            for p in 0..tp {
                let src = (self.ag_host_buf[slot].as_const_void() as *const u8)
                    .add(p * ct_bytes) as *const c_void;
                let dst = (out_full_i32 as *mut u8).add(p * total_shard_bytes + off * 4)
                    as *mut c_void;
                if let Some(rt) = rt_opt {
                    cuda_check(
                        (rt.memcpy_async)(
                            dst,
                            src,
                            ct_bytes,
                            CUDA_MEMCPY_HOST_TO_DEVICE,
                            rk.stream_h2d,
                        ),
                        "cudaMemcpyAsync(host_pinned_ag_i32_h2d)",
                    )?;
                } else {
                    std::ptr::copy_nonoverlapping(src as *const u8, dst as *mut u8, ct_bytes);
                }
            }

            if let Some(rt) = rt_opt {
                cuda_check(
                    (rt.event_record)(rk.ev_done[slot], rk.stream_h2d),
                    "cudaEventRecord(host_pinned_ag_i32_done)",
                )?;
            }
            last_slot = Some(slot);
            off += ct_i32;
        }

        if let (Some(ls), Some(rt)) = (last_slot, rt_opt) {
            cuda_check(
                (rt.stream_wait_event)(compute_stream.raw(), rk.ev_done[ls], 0),
                "cudaStreamWaitEvent(host_pinned_ag_i32_done)",
            )?;
        }
        Ok(())
    }
}

