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

/// 4-slot ring for [`AsyncCoarseAr2MbWorker`].

pub const ASYNC_COARSE_AR_2MB_SLOTS: usize = 4;
const ASYNC_COARSE_AR_2MB_SLOT_MASK: usize = ASYNC_COARSE_AR_2MB_SLOTS - 1;
/// Maximum coarse chunk count for [`AsyncCoarseAr2MbWorker`] (`2..=4` coarse chunks).
pub const ASYNC_COARSE_AR_2MB_MAX_CHUNKS: usize = 4;
/// Default coarse chunk count for [`AsyncCoarseAr2MbWorker`] (full-duplex D2H/H2D overlap, 8x fewer barriers).
pub const ASYNC_COARSE_AR_2MB_DEFAULT_CHUNKS: usize = 2;

/// Parse `SM75_ASYNC_COARSE_AR_CHUNKS` clamped to `1..=4` (default: `2`).
pub fn parse_async_coarse_ar_chunks_env(raw: Option<&str>) -> usize {
    match raw.and_then(|s| s.trim().parse::<usize>().ok()) {
        Some(v) => v.clamp(1, ASYNC_COARSE_AR_2MB_MAX_CHUNKS),
        None => ASYNC_COARSE_AR_2MB_DEFAULT_CHUNKS,
    }
}

fn async_coarse_ar_chunks_from_env() -> usize {
    let raw = std::env::var("SM75_ASYNC_COARSE_AR_CHUNKS").ok();
    parse_async_coarse_ar_chunks_env(raw.as_deref())
}

struct Ar2MbTicketState {
    done: AtomicU8,
    err: Mutex<Option<String>>,
}

impl Ar2MbTicketState {
    fn new() -> Self {
        Self {
            done: AtomicU8::new(0),
            err: Mutex::new(None),
        }
    }

    #[inline]
    fn is_done(&self) -> bool {
        self.done.load(Ordering::Acquire) != 0
    }

    fn finish_ok(&self, shared: &Ar2MbWorkerShared, epoch: u64) {
        let guard = shared.mu.lock().unwrap_or_else(|e| e.into_inner());
        self.done.store(1, Ordering::Release);
        let prev = shared.queued_epoch.load(Ordering::Relaxed);
        if epoch > prev {
            shared.queued_epoch.store(epoch, Ordering::Release);
        }
        shared.cv.notify_all();
        drop(guard);
    }

    fn finish_err(&self, shared: &Ar2MbWorkerShared, epoch: u64, msg: String) {
        *self.err.lock() = Some(msg);
        let guard = shared.mu.lock().unwrap_or_else(|e| e.into_inner());
        self.done.store(2, Ordering::Release);
        let prev = shared.queued_epoch.load(Ordering::Relaxed);
        if epoch > prev {
            shared.queued_epoch.store(epoch, Ordering::Release);
        }
        shared.cv.notify_all();
        drop(guard);
    }

    fn wait_queued(&self, shared: &Ar2MbWorkerShared) -> Result<()> {
        let mut status = self.done.load(Ordering::Acquire);
        if status == 0 {
            for _ in 0..FAST_WORKER_HANDOFF_SPINS {
                std::hint::spin_loop();
                status = self.done.load(Ordering::Acquire);
                if status != 0 {
                    break;
                }
            }
        }
        if status == 0 {
            let mut guard = shared.mu.lock().unwrap_or_else(|e| e.into_inner());
            loop {
                status = self.done.load(Ordering::Acquire);
                if status != 0 {
                    break;
                }
                guard = shared.cv.wait(guard).unwrap_or_else(|e| e.into_inner());
            }
        }
        if status == 2 {
            let msg = self
                .err
                .lock()
                .clone()
                .unwrap_or_else(|| "AsyncCoarseAr2MbWorker failed".to_string());
            return Err(Sm75Error::Cuda { code: -1, msg });
        }
        Ok(())
    }
}

struct Ar2MbJob {
    rank: usize,
    out_ptr: usize,
    num_elems: usize,
    num_chunks: usize,
    epoch: u64,
    ticket: Arc<Ar2MbTicketState>,
    owner: Weak<AsyncCoarseAr2MbWorker>,
}

struct Ar2MbWorkerQueue {
    jobs: VecDeque<Ar2MbJob>,
    shutdown: bool,
}

struct Ar2MbWorkerShared {
    mu: StdMutex<Ar2MbWorkerQueue>,
    cv: Condvar,
    has_work: AtomicBool,
    shutdown_flag: AtomicBool,
    queued_epoch: AtomicU64,
    slot_submitted_epoch: [AtomicU64; ASYNC_COARSE_AR_2MB_SLOTS],
}

impl Ar2MbWorkerShared {
    fn new() -> Self {
        Self {
            mu: StdMutex::new(Ar2MbWorkerQueue {
                jobs: VecDeque::new(),
                shutdown: false,
            }),
            cv: Condvar::new(),
            has_work: AtomicBool::new(false),
            shutdown_flag: AtomicBool::new(false),
            queued_epoch: AtomicU64::new(0),
            slot_submitted_epoch: std::array::from_fn(|_| AtomicU64::new(0)),
        }
    }

    fn wait_for_queued_epoch(&self, target_epoch: u64) {
        if target_epoch == 0 || self.queued_epoch.load(Ordering::Acquire) >= target_epoch {
            return;
        }
        for _ in 0..FAST_WORKER_HANDOFF_SPINS {
            std::hint::spin_loop();
            if self.queued_epoch.load(Ordering::Acquire) >= target_epoch {
                return;
            }
        }
        let mut guard = self.mu.lock().unwrap_or_else(|e| e.into_inner());
        while self.queued_epoch.load(Ordering::Acquire) < target_epoch && !guard.shutdown {
            guard = self.cv.wait(guard).unwrap_or_else(|e| e.into_inner());
        }
    }
}

struct Ar2MbBgWorker {
    shared: Arc<Ar2MbWorkerShared>,
    handle: Option<JoinHandle<()>>,
}

impl Ar2MbBgWorker {
    fn spawn(rank: usize, device_id: i32, is_real_cuda: bool) -> Result<Self> {
        let shared = Arc::new(Ar2MbWorkerShared::new());
        let shared_bg = Arc::clone(&shared);
        let handle = thread::Builder::new()
            .name(format!("sm75-ar2mb-r{rank}"))
            .spawn(move || {
                let init_err = if is_real_cuda {
                    match standalone_cudart() {
                        Some(rt) => {
                            let rc = unsafe { (rt.set_device)(device_id) };
                            if rc != CUDA_SUCCESS {
                                Some(format!(
                                    "cudaSetDevice({device_id}) failed in ar2mb worker r{rank}: rc={rc}"
                                ))
                            } else {
                                None
                            }
                        }
                        None => Some(format!("libcudart.so unavailable in ar2mb worker r{rank}")),
                    }
                } else {
                    None
                };

                loop {
                    let job = {
                        if !shared_bg.has_work.load(Ordering::Acquire)
                            && !shared_bg.shutdown_flag.load(Ordering::Acquire)
                        {
                            for _ in 0..FAST_WORKER_HANDOFF_SPINS {
                                if shared_bg.has_work.load(Ordering::Acquire)
                                    || shared_bg.shutdown_flag.load(Ordering::Acquire)
                                {
                                    break;
                                }
                                std::hint::spin_loop();
                            }
                        }
                        let mut guard = shared_bg.mu.lock().unwrap_or_else(|e| e.into_inner());
                        loop {
                            if let Some(j) = guard.jobs.pop_front() {
                                if guard.jobs.is_empty() && !guard.shutdown {
                                    shared_bg.has_work.store(false, Ordering::Release);
                                }
                                break Some(j);
                            }
                            if guard.shutdown {
                                break None;
                            }
                            shared_bg.has_work.store(false, Ordering::Release);
                            guard = shared_bg.cv.wait(guard).unwrap_or_else(|e| e.into_inner());
                        }
                    };
                    let Some(job) = job else {
                        break;
                    };
                    if let Some(ref msg) = init_err {
                        job.ticket.finish_err(&shared_bg, job.epoch, msg.clone());
                        continue;
                    }
                    let Some(state) = job.owner.upgrade() else {
                        job.ticket.finish_err(
                            &shared_bg,
                            job.epoch,
                            "AsyncCoarseAr2MbWorker dropped before job executed".to_string(),
                        );
                        continue;
                    };
                    let res = unsafe {
                        state.finish_reduce_h2d_impl(
                            job.rank,
                            job.out_ptr as *mut c_void,
                            job.num_elems,
                            job.num_chunks,
                            job.epoch,
                            None,
                        )
                    };
                    match res {
                        Ok(()) => job.ticket.finish_ok(&shared_bg, job.epoch),
                        Err(err) => job
                            .ticket
                            .finish_err(&shared_bg, job.epoch, err.to_string()),
                    }
                }
            })
            .map_err(|e| Sm75Error::Cuda {
                code: -1,
                msg: format!("failed to spawn Ar2MbBgWorker(r{rank}): {e}"),
            })?;
        Ok(Self {
            shared,
            handle: Some(handle),
        })
    }

    fn shutdown(&mut self) {
        let pending = {
            let mut guard = self.shared.mu.lock().unwrap_or_else(|e| e.into_inner());
            guard.shutdown = true;
            self.shared.shutdown_flag.store(true, Ordering::Release);
            self.shared.has_work.store(true, Ordering::Release);
            let drained: Vec<Ar2MbJob> = guard.jobs.drain(..).collect();
            self.shared.cv.notify_all();
            drained
        };
        for job in pending {
            job.ticket.finish_err(
                &self.shared,
                job.epoch,
                "AsyncCoarseAr2MbWorker shut down before job executed".to_string(),
            );
        }
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

impl Drop for Ar2MbBgWorker {
    fn drop(&mut self) {
        self.shutdown();
    }
}

/// Async completion ticket returned by [`AsyncCoarseAr2MbWorker::submit_allreduce_fp16`].
pub struct AsyncCoarseAr2MbTicket {
    rank: usize,
    epoch: u64,
    slot: usize,
    async_state: Option<(Arc<Ar2MbWorkerShared>, Arc<Ar2MbTicketState>)>,
}

impl AsyncCoarseAr2MbTicket {
    #[inline]
    pub fn rank(&self) -> usize {
        self.rank
    }

    #[inline]
    pub fn epoch(&self) -> u64 {
        self.epoch
    }

    #[inline]
    pub fn slot(&self) -> usize {
        self.slot
    }

    #[inline]
    pub fn is_sync_completed(&self) -> bool {
        self.async_state.is_none()
    }

    #[inline]
    pub fn is_ready(&self) -> bool {
        match &self.async_state {
            None => true,
            Some((_, ticket)) => ticket.is_done(),
        }
    }
}

static ASYNC_COARSE_AR_2MB_REGISTRY: OnceLock<
    Mutex<HashMap<Vec<i32>, Arc<AsyncCoarseAr2MbWorker>>>,
> = OnceLock::new();

/// Non-blocking 2-MB Full AllReduce async worker using **2–4 coarse chunks** (Contract `C-202`),
/// replacing 16-chunk synchronous `HOST_PINNED_AR_CHUNKS=16` on `HostPinnedAllReduceState`
/// while preserving 100% lossless balanced FP32 SIMD `(a+b)+(c+d)` accuracy and cutting barrier
/// traffic by 4–16×.
pub struct AsyncCoarseAr2MbWorker {
    // Declared FIRST so worker threads shut down and join before pinned/CUDA resources drop.
    workers: [Mutex<Option<Ar2MbBgWorker>>; MAX_P2P_PEERS],
    device_ids: Vec<i32>,
    world_size: usize,
    cap_elems: usize,
    is_real_cuda: bool,
    async_enabled: AtomicBool,
    num_chunks: AtomicUsize,
    host_in: [Vec<PortablePinnedBytes>; ASYNC_COARSE_AR_2MB_SLOTS],
    host_out: [PortablePinnedBytes; ASYNC_COARSE_AR_2MB_SLOTS],
    ranks: Vec<HostPinnedRankCuda<ASYNC_COARSE_AR_2MB_MAX_CHUNKS, ASYNC_COARSE_AR_2MB_SLOTS>>,
    rank_epoch: [CacheAlignedAtomicU64; MAX_P2P_PEERS],
    d2h_ready: Box<
        [[[CacheAlignedAtomicU64; MAX_P2P_PEERS]; ASYNC_COARSE_AR_2MB_MAX_CHUNKS];
            ASYNC_COARSE_AR_2MB_SLOTS],
    >,
    reduce_ready: Box<
        [[[CacheAlignedAtomicU64; MAX_P2P_PEERS]; ASYNC_COARSE_AR_2MB_MAX_CHUNKS];
            ASYNC_COARSE_AR_2MB_SLOTS],
    >,
    slot_h2d_done: Box<[[CacheAlignedAtomicU64; MAX_P2P_PEERS]; ASYNC_COARSE_AR_2MB_SLOTS]>,
}

impl std::fmt::Debug for AsyncCoarseAr2MbWorker {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AsyncCoarseAr2MbWorker")
            .field("device_ids", &self.device_ids)
            .field("world_size", &self.world_size)
            .field("cap_elems", &self.cap_elems)
            .field("num_chunks", &self.num_chunks())
            .field("async_enabled", &self.async_enabled())
            .field("is_real_cuda", &self.is_real_cuda)
            .finish()
    }
}

impl AsyncCoarseAr2MbWorker {
    /// Obtain or initialize the process-wide shared [`AsyncCoarseAr2MbWorker`] for `device_ids`
    /// (`world_size in {2, 4, 8}`).
    pub fn get_or_init_for_group(
        runtime: &CudaRuntime,
        device_ids: &[i32],
        cap_elems: usize,
    ) -> Result<Arc<Self>> {
        let tp = device_ids.len();
        if !matches!(tp, 2 | 4 | 8) {
            return Err(Sm75Error::InvalidConfig(format!(
                "AsyncCoarseAr2MbWorker requires world_size in {{2, 4, 8}}, got {tp}"
            )));
        }
        let aligned_cap = (cap_elems.max(65_536) + 255) & !255usize;
        let is_real_cuda = !runtime.is_mock();
        let key = device_ids.to_vec();
        let registry = ASYNC_COARSE_AR_2MB_REGISTRY.get_or_init(|| Mutex::new(HashMap::new()));
        let mut guard = registry.lock();
        if let Some(existing) = guard.get(&key) {
            if existing.cap_elems >= aligned_cap && existing.is_real_cuda == is_real_cuda {
                return Ok(Arc::clone(existing));
            }
        }

        let buf_bytes = aligned_cap.checked_mul(2).ok_or_else(|| {
            Sm75Error::InvalidConfig("AsyncCoarseAr2MbWorker cap_elems overflow".to_string())
        })?;
        let mut host_in_slots = Vec::with_capacity(ASYNC_COARSE_AR_2MB_SLOTS);
        for _ in 0..ASYNC_COARSE_AR_2MB_SLOTS {
            let mut slot_vec = Vec::with_capacity(tp);
            for _ in 0..tp {
                slot_vec.push(PortablePinnedBytes::allocate(runtime, buf_bytes)?);
            }
            host_in_slots.push(slot_vec);
        }
        let host_in: [Vec<PortablePinnedBytes>; ASYNC_COARSE_AR_2MB_SLOTS] = host_in_slots
            .try_into()
            .map_err(|_| Sm75Error::InvalidConfig("ar2mb host_in slot init failed".into()))?;

        let mut host_out_slots = Vec::with_capacity(ASYNC_COARSE_AR_2MB_SLOTS);
        for _ in 0..ASYNC_COARSE_AR_2MB_SLOTS {
            host_out_slots.push(PortablePinnedBytes::allocate(runtime, buf_bytes)?);
        }
        let host_out: [PortablePinnedBytes; ASYNC_COARSE_AR_2MB_SLOTS] = host_out_slots
            .try_into()
            .map_err(|_| Sm75Error::InvalidConfig("ar2mb host_out slot init failed".into()))?;

        let mut ranks = Vec::with_capacity(tp);
        for &dev in device_ids {
            ranks.push(HostPinnedRankCuda::create(runtime, dev)?);
        }

        let d2h_ready = Box::new(std::array::from_fn(|_| {
            std::array::from_fn(|_| std::array::from_fn(|_| CacheAlignedAtomicU64::new(0)))
        }));
        let reduce_ready = Box::new(std::array::from_fn(|_| {
            std::array::from_fn(|_| std::array::from_fn(|_| CacheAlignedAtomicU64::new(0)))
        }));
        let slot_h2d_done = Box::new(std::array::from_fn(|_| {
            std::array::from_fn(|_| CacheAlignedAtomicU64::new(0))
        }));

        let state = Arc::new(Self {
            workers: std::array::from_fn(|_| Mutex::new(None)),
            device_ids: key.clone(),
            world_size: tp,
            cap_elems: aligned_cap,
            is_real_cuda,
            async_enabled: AtomicBool::new(host_comm_async_from_env()),
            num_chunks: AtomicUsize::new(async_coarse_ar_chunks_from_env()),
            host_in,
            host_out,
            ranks,
            rank_epoch: std::array::from_fn(|_| CacheAlignedAtomicU64::new(0)),
            d2h_ready,
            reduce_ready,
            slot_h2d_done,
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
    pub fn ring_slots(&self) -> usize {
        ASYNC_COARSE_AR_2MB_SLOTS
    }

    #[inline]
    pub fn device_ids(&self) -> &[i32] {
        &self.device_ids
    }

    #[inline]
    pub fn num_chunks(&self) -> usize {
        self.num_chunks.load(Ordering::Acquire)
    }

    pub fn set_num_chunks(&self, chunks: usize) {
        self.num_chunks.store(
            chunks.clamp(1, ASYNC_COARSE_AR_2MB_MAX_CHUNKS),
            Ordering::Release,
        );
    }

    #[inline]
    pub fn async_enabled(&self) -> bool {
        self.async_enabled.load(Ordering::Acquire)
    }

    pub fn set_async_enabled(&self, enabled: bool) {
        self.async_enabled.store(enabled, Ordering::Release);
    }

    #[inline]
    fn effective_chunks(&self, num_elems: usize) -> usize {
        if num_elems == 0 {
            0
        } else if num_elems < 65_536 {
            1
        } else {
            self.num_chunks
                .load(Ordering::Acquire)
                .clamp(1, ASYNC_COARSE_AR_2MB_MAX_CHUNKS)
        }
    }

    fn get_or_spawn_worker(&self, rank: usize) -> Result<Arc<Ar2MbWorkerShared>> {
        let mut guard = self.workers[rank].lock();
        if let Some(worker) = guard.as_ref() {
            return Ok(Arc::clone(&worker.shared));
        }
        let worker = Ar2MbBgWorker::spawn(rank, self.device_ids[rank], self.is_real_cuda)?;
        let shared = Arc::clone(&worker.shared);
        *guard = Some(worker);
        Ok(shared)
    }

    fn wait_worker_slot_if_spawned(&self, rank: usize, slot: usize) {
        let shared = {
            let guard = self.workers[rank].lock();
            guard.as_ref().map(|w| Arc::clone(&w.shared))
        };
        if let Some(shared) = shared {
            let prev_submitted = shared.slot_submitted_epoch[slot].load(Ordering::Acquire);
            if prev_submitted > 0 {
                shared.wait_for_queued_epoch(prev_submitted);
            }
        }
    }

    fn wait_all_worker_slots_if_spawned(&self, rank: usize) {
        let shared = {
            let guard = self.workers[rank].lock();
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

    unsafe fn begin_d2h_impl(
        &self,
        rank: usize,
        in_ptr: *const c_void,
        num_elems: usize,
        num_chunks: usize,
        compute_stream: &CudaStream,
    ) -> Result<u64> {
        let tp = self.world_size;
        let epoch = self.rank_epoch[rank].0.fetch_add(1, Ordering::Relaxed) + 1;
        let slot = (epoch as usize) & ASYNC_COARSE_AR_2MB_SLOT_MASK;
        self.wait_worker_slot_if_spawned(rank, slot);

        // Ring wraparound safety: verify ALL peers finished `prev_ep` H2D before reusing `slot`.
        if epoch > ASYNC_COARSE_AR_2MB_SLOTS as u64 {
            let prev_ep = epoch - ASYNC_COARSE_AR_2MB_SLOTS as u64;
            if self.is_real_cuda {
                let rt = standalone_cudart().ok_or_else(|| Sm75Error::Cuda {
                    code: -1,
                    msg: "libcudart.so unavailable in AsyncCoarseAr2MbWorker::begin_d2h"
                        .to_string(),
                })?;
                fast_event_sync(
                    rt,
                    self.ranks[rank].ev_done[slot],
                    "cudaEventSynchronize(ar2mb_prev_slot_done)",
                )?;
            }
            self.slot_h2d_done[slot][rank]
                .0
                .store(prev_ep, Ordering::Release);
            for peer in 0..tp {
                while self.slot_h2d_done[slot][peer].0.load(Ordering::Acquire) < prev_ep {
                    std::hint::spin_loop();
                }
            }
        }

        let dst_base = self.host_in[slot][rank].as_mut_void();
        if self.is_real_cuda {
            let rt = standalone_cudart().ok_or_else(|| Sm75Error::Cuda {
                code: -1,
                msg: "libcudart.so unavailable in AsyncCoarseAr2MbWorker::begin_d2h".to_string(),
            })?;
            let rk = &self.ranks[rank];
            cuda_check(
                (rt.event_record)(rk.ev_ready, compute_stream.raw()),
                "cudaEventRecord(ar2mb_ready)",
            )?;
            cuda_check(
                (rt.stream_wait_event)(rk.stream_d2h, rk.ev_ready, 0),
                "cudaStreamWaitEvent(ar2mb_d2h)",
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
                        "cudaMemcpyAsync(ar2mb_d2h)",
                    )?;
                }
                cuda_check(
                    (rt.event_record)(rk.ev_d2h[slot][c], rk.stream_d2h),
                    "cudaEventRecord(ar2mb_d2h_chunk)",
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

    unsafe fn finish_reduce_h2d_impl(
        &self,
        rank: usize,
        out_ptr: *mut c_void,
        num_elems: usize,
        num_chunks: usize,
        epoch: u64,
        wait_stream: Option<&CudaStream>,
    ) -> Result<()> {
        let tp = self.world_size;
        let slot = (epoch as usize) & ASYNC_COARSE_AR_2MB_SLOT_MASK;
        let mut in_ptrs = [std::ptr::null::<u16>(); MAX_P2P_PEERS];
        for r in 0..tp {
            in_ptrs[r] = self.host_in[slot][r].as_const_u16();
        }
        let host_out_u16 = self.host_out[slot].as_mut_u16();
        let host_out_void = self.host_out[slot].as_const_void();
        let rt_opt = if self.is_real_cuda {
            Some(standalone_cudart().ok_or_else(|| Sm75Error::Cuda {
                code: -1,
                msg: "libcudart.so unavailable in AsyncCoarseAr2MbWorker::finish".to_string(),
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
                    "cudaEventSynchronize(ar2mb_d2h_chunk)",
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

            let (rel_s, rel_e) = compute_aligned_chunk_bounds(c_len, tp, rank, 16);
            let slice_start = c_start + rel_s;
            let slice_len = rel_e - rel_s;
            if slice_len > 0 {
                dispatch_reduce_f16_balanced(&in_ptrs[..tp], host_out_u16, slice_start, slice_len);
            }

            self.reduce_ready[slot][c][rank]
                .0
                .store(epoch, Ordering::Release);
            for peer in 0..tp {
                while self.reduce_ready[slot][c][peer].0.load(Ordering::Acquire) < epoch {
                    std::hint::spin_loop();
                }
            }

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
                        "cudaMemcpyAsync(ar2mb_h2d)",
                    )?;
                } else {
                    std::ptr::copy_nonoverlapping(src as *const u8, dst as *mut u8, c_bytes);
                }
            }
        }

        if let Some(rt) = rt_opt {
            cuda_check(
                (rt.event_record)(rk.ev_done[slot], rk.stream_h2d),
                "cudaEventRecord(ar2mb_done)",
            )?;
            if let Some(cs) = wait_stream {
                cuda_check(
                    (rt.stream_wait_event)(cs.raw(), rk.ev_done[slot], 0),
                    "cudaStreamWaitEvent(ar2mb_done)",
                )?;
            }
        }
        Ok(())
    }

    /// Submit a non-blocking 2–4 coarse-chunk Full AR to this rank's dedicated background worker
    /// thread (`sm75-ar2mb-r{rank}`). Returns immediately after queueing D2H so the GPU worker
    /// thread can launch the sibling microbatch's compute before calling [`Self::wait_ticket`].
    ///
    /// # Safety
    /// `in_ptr` and `out_ptr` must be valid for `num_elems` FP16 elements on rank's GPU.
    pub unsafe fn submit_allreduce_fp16(
        self: &Arc<Self>,
        rank: usize,
        in_ptr: *const c_void,
        out_ptr: *mut c_void,
        num_elems: usize,
        compute_stream: &CudaStream,
    ) -> Result<AsyncCoarseAr2MbTicket> {
        if rank >= self.world_size {
            return Err(Sm75Error::InvalidConfig(format!(
                "AsyncCoarseAr2MbWorker rank={rank} >= world_size={}",
                self.world_size
            )));
        }
        if num_elems == 0 {
            return Ok(AsyncCoarseAr2MbTicket {
                rank,
                epoch: 0,
                slot: 0,
                async_state: None,
            });
        }
        if num_elems > self.cap_elems {
            self.allreduce_fp16(rank, in_ptr, out_ptr, num_elems, compute_stream)?;
            return Ok(AsyncCoarseAr2MbTicket {
                rank,
                epoch: 0,
                slot: 0,
                async_state: None,
            });
        }

        let num_chunks = self.effective_chunks(num_elems);
        if !self.async_enabled() {
            let epoch =
                self.begin_d2h_impl(rank, in_ptr, num_elems, num_chunks, compute_stream)?;
            self.finish_reduce_h2d_impl(
                rank,
                out_ptr,
                num_elems,
                num_chunks,
                epoch,
                Some(compute_stream),
            )?;
            return Ok(AsyncCoarseAr2MbTicket {
                rank,
                epoch,
                slot: (epoch as usize) & ASYNC_COARSE_AR_2MB_SLOT_MASK,
                async_state: None,
            });
        }

        let shared = self.get_or_spawn_worker(rank)?;
        let epoch = self.begin_d2h_impl(rank, in_ptr, num_elems, num_chunks, compute_stream)?;
        let slot = (epoch as usize) & ASYNC_COARSE_AR_2MB_SLOT_MASK;
        let ticket = Arc::new(Ar2MbTicketState::new());
        {
            let mut guard = shared.mu.lock().unwrap_or_else(|e| e.into_inner());
            guard.jobs.push_back(Ar2MbJob {
                rank,
                out_ptr: out_ptr as usize,
                num_elems,
                num_chunks,
                epoch,
                ticket: Arc::clone(&ticket),
                owner: Arc::downgrade(self),
            });
            shared.slot_submitted_epoch[slot].store(epoch, Ordering::Release);
            shared.has_work.store(true, Ordering::Release);
            shared.cv.notify_all();
        }
        Ok(AsyncCoarseAr2MbTicket {
            rank,
            epoch,
            slot,
            async_state: Some((shared, ticket)),
        })
    }

    /// Wait until the background worker has queued H2D and recorded `ev_done[slot]`, then fence
    /// `consume_stream` on `ev_done[slot]` via `cudaStreamWaitEvent` (zero host stall on H2D).
    pub fn wait_ticket(
        &self,
        ticket: AsyncCoarseAr2MbTicket,
        consume_stream: &CudaStream,
    ) -> Result<()> {
        let Some((shared, state)) = ticket.async_state else {
            return Ok(());
        };
        state.wait_queued(&shared)?;
        if self.is_real_cuda {
            let rt = standalone_cudart().ok_or_else(|| Sm75Error::Cuda {
                code: -1,
                msg: "libcudart.so unavailable in AsyncCoarseAr2MbWorker::wait_ticket".to_string(),
            })?;
            cuda_check(
                unsafe {
                    (rt.stream_wait_event)(
                        consume_stream.raw(),
                        self.ranks[ticket.rank].ev_done[ticket.slot],
                        0,
                    )
                },
                "cudaStreamWaitEvent(ar2mb_ticket)",
            )?;
        }
        Ok(())
    }

    /// Convenience wrapper tiling automatically when `num_elems > self.cap_elems`.
    ///
    /// # Safety
    /// `in_ptr` and `out_ptr` must be valid for `num_elems` FP16 elements on rank's GPU.
    pub unsafe fn allreduce_fp16(
        self: &Arc<Self>,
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
            let ticket =
                self.submit_allreduce_fp16(rank, in_tile, out_tile, c_elems, compute_stream)?;
            self.wait_ticket(ticket, compute_stream)?;
            off += c_elems;
        }
        Ok(())
    }

    /// Lossless bitwise-exact `i32` AllGather (Contract `C-402`) reusing `host_in` pinned ring
    /// buffers (`world_size in {2, 4, 8}`, zero extra RAM, zero NCCL fallback, auto-tiled for
    /// arbitrary `shard_i32_elems`).
    ///
    /// # Safety
    /// `in_shard_i32` (`shard_i32_elems` `i32`) and `out_full_i32`
    /// (`shard_i32_elems * world_size` `i32`) must be valid device pointers on `rank`'s GPU.
    pub unsafe fn all_gather_i32(
        &self,
        rank: usize,
        in_shard_i32: *const i32,
        out_full_i32: *mut i32,
        shard_i32_elems: usize,
        compute_stream: &CudaStream,
    ) -> Result<()> {
        let tp = self.world_size;
        if rank >= tp {
            return Err(Sm75Error::InvalidConfig(format!(
                "AsyncCoarseAr2MbWorker::all_gather_i32 rank={rank} >= world_size={tp}"
            )));
        }
        if shard_i32_elems == 0 {
            return Ok(());
        }
        if in_shard_i32.is_null() || out_full_i32.is_null() {
            return Err(Sm75Error::InvalidConfig(
                "AsyncCoarseAr2MbWorker::all_gather_i32 null pointer".to_string(),
            ));
        }
        let total_shard_bytes = shard_i32_elems.checked_mul(4).ok_or_else(|| {
            Sm75Error::InvalidConfig(
                "AsyncCoarseAr2MbWorker::all_gather_i32 byte overflow".to_string(),
            )
        })?;
        let _ = total_shard_bytes.checked_mul(tp).ok_or_else(|| {
            Sm75Error::InvalidConfig(
                "AsyncCoarseAr2MbWorker::all_gather_i32 total byte overflow".to_string(),
            )
        })?;

        self.wait_all_worker_slots_if_spawned(rank);
        let rt_opt = if self.is_real_cuda {
            let rt = standalone_cudart().ok_or_else(|| Sm75Error::Cuda {
                code: -1,
                msg: "libcudart.so unavailable in AsyncCoarseAr2MbWorker::all_gather_i32"
                    .to_string(),
            })?;
            ensure_current_device(rt, self.device_ids[rank])?;
            Some(rt)
        } else {
            None
        };

        let tile_cap_i32 = (self.cap_elems / 2).max(1);
        let rk = &self.ranks[rank];
        let mut off = 0usize;
        let mut last_slot: Option<usize> = None;
        while off < shard_i32_elems {
            let ct_i32 = (shard_i32_elems - off).min(tile_cap_i32);
            let ct_bytes = ct_i32 * 4;
            let in_tile = in_shard_i32.add(off) as *const c_void;

            let epoch = self.rank_epoch[rank].0.fetch_add(1, Ordering::Relaxed) + 1;
            let slot = (epoch as usize) & ASYNC_COARSE_AR_2MB_SLOT_MASK;

            if epoch > ASYNC_COARSE_AR_2MB_SLOTS as u64 {
                let prev_ep = epoch - ASYNC_COARSE_AR_2MB_SLOTS as u64;
                if let Some(rt) = rt_opt {
                    fast_event_sync(
                        rt,
                        rk.ev_done[slot],
                        "cudaEventSynchronize(ar2mb_ag_i32_prev_slot_done)",
                    )?;
                }
                self.slot_h2d_done[slot][rank]
                    .0
                    .store(prev_ep, Ordering::Release);
                for peer in 0..tp {
                    while self.slot_h2d_done[slot][peer].0.load(Ordering::Acquire) < prev_ep {
                        std::hint::spin_loop();
                    }
                }
            }

            let host_dst = self.host_in[slot][rank].as_mut_void();
            if let Some(rt) = rt_opt {
                cuda_check(
                    (rt.event_record)(rk.ev_ready, compute_stream.raw()),
                    "cudaEventRecord(ar2mb_ag_i32_ready)",
                )?;
                cuda_check(
                    (rt.stream_wait_event)(rk.stream_d2h, rk.ev_ready, 0),
                    "cudaStreamWaitEvent(ar2mb_ag_i32_d2h)",
                )?;
                cuda_check(
                    (rt.memcpy_async)(
                        host_dst,
                        in_tile,
                        ct_bytes,
                        CUDA_MEMCPY_DEVICE_TO_HOST,
                        rk.stream_d2h,
                    ),
                    "cudaMemcpyAsync(ar2mb_ag_i32_d2h)",
                )?;
                cuda_check(
                    (rt.event_record)(rk.ev_d2h[slot][0], rk.stream_d2h),
                    "cudaEventRecord(ar2mb_ag_i32_d2h_done)",
                )?;
                fast_event_sync(
                    rt,
                    rk.ev_d2h[slot][0],
                    "cudaEventSynchronize(ar2mb_ag_i32_d2h)",
                )?;
            } else {
                std::ptr::copy_nonoverlapping(in_tile as *const u8, host_dst as *mut u8, ct_bytes);
            }

            self.d2h_ready[slot][0][rank]
                .0
                .store(epoch, Ordering::Release);
            for peer in 0..tp {
                while self.d2h_ready[slot][0][peer].0.load(Ordering::Acquire) < epoch {
                    std::hint::spin_loop();
                }
            }

            for p in 0..tp {
                let src = self.host_in[slot][p].as_const_void();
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
                        "cudaMemcpyAsync(ar2mb_ag_i32_h2d)",
                    )?;
                } else {
                    std::ptr::copy_nonoverlapping(src as *const u8, dst as *mut u8, ct_bytes);
                }
            }

            if let Some(rt) = rt_opt {
                cuda_check(
                    (rt.event_record)(rk.ev_done[slot], rk.stream_h2d),
                    "cudaEventRecord(ar2mb_ag_i32_done)",
                )?;
            }
            last_slot = Some(slot);
            off += ct_i32;
        }

        if let (Some(ls), Some(rt)) = (last_slot, rt_opt) {
            cuda_check(
                (rt.stream_wait_event)(compute_stream.raw(), rk.ev_done[ls], 0),
                "cudaStreamWaitEvent(ar2mb_ag_i32_done)",
            )?;
        }
        Ok(())
    }
}

/* ------------------------------------------------------------------------- */
/* 3. HierPairP2pHostPinnedState (Pair P2P CE 0.5x + Cross-Pair HostPinned)  */
/* ------------------------------------------------------------------------- */
