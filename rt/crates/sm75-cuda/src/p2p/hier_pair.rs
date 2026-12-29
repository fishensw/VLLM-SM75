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

/// Number of double-buffered microbatch slots in [`HierPairP2pHostPinnedState`].

pub const HIER_PAIR_P2P_SLOTS: usize = 2;

struct HierTicketState {
    done: AtomicU8,
    err: Mutex<Option<String>>,
}

impl HierTicketState {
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

    fn finish_ok(&self, shared: &HierWorkerShared, slot: usize, epoch: u64) {
        let guard = shared.mu.lock().unwrap_or_else(|e| e.into_inner());
        self.done.store(1, Ordering::Release);
        let prev = shared.slot_queued_epoch[slot].load(Ordering::Relaxed);
        if epoch > prev {
            shared.slot_queued_epoch[slot].store(epoch, Ordering::Release);
        }
        shared.cv.notify_all();
        drop(guard);
    }

    fn finish_err(&self, shared: &HierWorkerShared, slot: usize, epoch: u64, msg: String) {
        *self.err.lock() = Some(msg);
        let guard = shared.mu.lock().unwrap_or_else(|e| e.into_inner());
        self.done.store(2, Ordering::Release);
        let prev = shared.slot_queued_epoch[slot].load(Ordering::Relaxed);
        if epoch > prev {
            shared.slot_queued_epoch[slot].store(epoch, Ordering::Release);
        }
        shared.cv.notify_all();
        drop(guard);
    }

    fn wait_queued(&self, shared: &HierWorkerShared) -> Result<()> {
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
                .unwrap_or_else(|| "HierPairP2pHostPinnedState worker failed".to_string());
            return Err(Sm75Error::Cuda { code: -1, msg });
        }
        Ok(())
    }
}

struct HierJob {
    rank: usize,
    slot: usize,
    epoch: u64,
    out_ptr: usize,
    num_elems: usize,
    ticket: Arc<HierTicketState>,
    owner: Weak<HierPairP2pHostPinnedState>,
}

struct HierWorkerQueue {
    jobs: VecDeque<HierJob>,
    shutdown: bool,
}

struct HierWorkerShared {
    mu: StdMutex<HierWorkerQueue>,
    cv: Condvar,
    has_work: AtomicBool,
    shutdown_flag: AtomicBool,
    slot_submitted_epoch: [AtomicU64; HIER_PAIR_P2P_SLOTS],
    slot_queued_epoch: [AtomicU64; HIER_PAIR_P2P_SLOTS],
}

impl HierWorkerShared {
    fn new() -> Self {
        Self {
            mu: StdMutex::new(HierWorkerQueue {
                jobs: VecDeque::new(),
                shutdown: false,
            }),
            cv: Condvar::new(),
            has_work: AtomicBool::new(false),
            shutdown_flag: AtomicBool::new(false),
            slot_submitted_epoch: std::array::from_fn(|_| AtomicU64::new(0)),
            slot_queued_epoch: std::array::from_fn(|_| AtomicU64::new(0)),
        }
    }

    fn wait_for_slot_queued(&self, slot: usize, target_epoch: u64) {
        if target_epoch == 0 || self.slot_queued_epoch[slot].load(Ordering::Acquire) >= target_epoch
        {
            return;
        }
        for _ in 0..FAST_WORKER_HANDOFF_SPINS {
            std::hint::spin_loop();
            if self.slot_queued_epoch[slot].load(Ordering::Acquire) >= target_epoch {
                return;
            }
        }
        let mut guard = self.mu.lock().unwrap_or_else(|e| e.into_inner());
        while self.slot_queued_epoch[slot].load(Ordering::Acquire) < target_epoch && !guard.shutdown
        {
            guard = self.cv.wait(guard).unwrap_or_else(|e| e.into_inner());
        }
    }
}

struct HierBgWorker {
    shared: Arc<HierWorkerShared>,
    handle: Option<JoinHandle<()>>,
}

impl HierBgWorker {
    fn spawn(rank: usize, device_id: i32, is_real_cuda: bool) -> Result<Self> {
        let shared = Arc::new(HierWorkerShared::new());
        let shared_bg = Arc::clone(&shared);
        let handle = thread::Builder::new()
            .name(format!("sm75-hier-r{rank}"))
            .spawn(move || {
                let init_err = if is_real_cuda {
                    match standalone_cudart() {
                        Some(rt) => {
                            let rc = unsafe { (rt.set_device)(device_id) };
                            if rc != CUDA_SUCCESS {
                                Some(format!(
                                    "cudaSetDevice({device_id}) failed in hier worker r{rank}: rc={rc}"
                                ))
                            } else {
                                None
                            }
                        }
                        None => Some(format!("libcudart.so unavailable in hier worker r{rank}")),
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
                        job.ticket
                            .finish_err(&shared_bg, job.slot, job.epoch, msg.clone());
                        continue;
                    }
                    let Some(state) = job.owner.upgrade() else {
                        job.ticket.finish_err(
                            &shared_bg,
                            job.slot,
                            job.epoch,
                            "HierPairP2pHostPinnedState dropped before job executed".to_string(),
                        );
                        continue;
                    };
                    let res = unsafe {
                        state.finish_step2_step3_impl(
                            job.rank,
                            job.slot,
                            job.epoch,
                            job.out_ptr as *mut c_void,
                            job.num_elems,
                            None,
                        )
                    };
                    match res {
                        Ok(()) => job.ticket.finish_ok(&shared_bg, job.slot, job.epoch),
                        Err(err) => {
                            job.ticket
                                .finish_err(&shared_bg, job.slot, job.epoch, err.to_string())
                        }
                    }
                }
            })
            .map_err(|e| Sm75Error::Cuda {
                code: -1,
                msg: format!("failed to spawn HierBgWorker(r{rank}): {e}"),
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
            let drained: Vec<HierJob> = guard.jobs.drain(..).collect();
            self.shared.cv.notify_all();
            drained
        };
        for job in pending {
            job.ticket.finish_err(
                &self.shared,
                job.slot,
                job.epoch,
                "HierPairP2pHostPinnedState shut down before job executed".to_string(),
            );
        }
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

impl Drop for HierBgWorker {
    fn drop(&mut self) {
        self.shutdown();
    }
}

/// Async completion ticket returned by [`HierPairP2pHostPinnedState::submit_allreduce_fp16_slot`].
pub struct HierPairP2pTicket {
    rank: usize,
    slot: usize,
    epoch: u64,
    async_state: Option<(Arc<HierWorkerShared>, Arc<HierTicketState>)>,
}

impl HierPairP2pTicket {
    #[inline]
    pub fn rank(&self) -> usize {
        self.rank
    }

    #[inline]
    pub fn slot(&self) -> usize {
        self.slot
    }

    #[inline]
    pub fn epoch(&self) -> u64 {
        self.epoch
    }

    #[inline]
    pub fn is_sync_completed(&self) -> bool {
        self.async_state.is_none()
    }

    #[inline]
    pub fn is_ready(&self) -> bool {
        match &self.async_state {
            None => true,
            Some((_, t)) => t.is_done(),
        }
    }
}

struct HierPairP2pRankCuda {
    device_id: i32,
    comm_streams: [*mut c_void; HIER_PAIR_P2P_SLOTS],
    ev_in_ready: [*mut c_void; HIER_PAIR_P2P_SLOTS],
    ev_step1_sent: [*mut c_void; HIER_PAIR_P2P_SLOTS],
    ev_d2h: [*mut c_void; HIER_PAIR_P2P_SLOTS],
    ev_step3_sent: [*mut c_void; HIER_PAIR_P2P_SLOTS],
    ev_slot_done: [*mut c_void; HIER_PAIR_P2P_SLOTS],
    own_buf: [OwnedDeviceBytes; HIER_PAIR_P2P_SLOTS],
    recv1_buf: [OwnedDeviceBytes; HIER_PAIR_P2P_SLOTS],
    ag_recv_buf: [OwnedDeviceBytes; HIER_PAIR_P2P_SLOTS],
    is_real_cuda: bool,
}

unsafe impl Send for HierPairP2pRankCuda {}
unsafe impl Sync for HierPairP2pRankCuda {}

impl HierPairP2pRankCuda {
    fn create(runtime: &CudaRuntime, device_id: i32, half_bytes: usize) -> Result<Self> {
        let own_buf = [
            OwnedDeviceBytes::allocate(runtime, device_id, half_bytes)?,
            OwnedDeviceBytes::allocate(runtime, device_id, half_bytes)?,
        ];
        let recv1_buf = [
            OwnedDeviceBytes::allocate(runtime, device_id, half_bytes)?,
            OwnedDeviceBytes::allocate(runtime, device_id, half_bytes)?,
        ];
        let ag_recv_buf = [
            OwnedDeviceBytes::allocate(runtime, device_id, half_bytes)?,
            OwnedDeviceBytes::allocate(runtime, device_id, half_bytes)?,
        ];

        let Some(rt) = runtime.cudart.as_ref() else {
            return Ok(Self {
                device_id,
                comm_streams: [std::ptr::null_mut(); HIER_PAIR_P2P_SLOTS],
                ev_in_ready: [std::ptr::null_mut(); HIER_PAIR_P2P_SLOTS],
                ev_step1_sent: [std::ptr::null_mut(); HIER_PAIR_P2P_SLOTS],
                ev_d2h: [std::ptr::null_mut(); HIER_PAIR_P2P_SLOTS],
                ev_step3_sent: [std::ptr::null_mut(); HIER_PAIR_P2P_SLOTS],
                ev_slot_done: [std::ptr::null_mut(); HIER_PAIR_P2P_SLOTS],
                own_buf,
                recv1_buf,
                ag_recv_buf,
                is_real_cuda: false,
            });
        };

        let _ = standalone_cudart();
        let prev_dev = runtime.current_device().unwrap_or(device_id);
        let mut res = Self {
            device_id,
            comm_streams: [std::ptr::null_mut(); HIER_PAIR_P2P_SLOTS],
            ev_in_ready: [std::ptr::null_mut(); HIER_PAIR_P2P_SLOTS],
            ev_step1_sent: [std::ptr::null_mut(); HIER_PAIR_P2P_SLOTS],
            ev_d2h: [std::ptr::null_mut(); HIER_PAIR_P2P_SLOTS],
            ev_step3_sent: [std::ptr::null_mut(); HIER_PAIR_P2P_SLOTS],
            ev_slot_done: [std::ptr::null_mut(); HIER_PAIR_P2P_SLOTS],
            own_buf,
            recv1_buf,
            ag_recv_buf,
            is_real_cuda: true,
        };

        let init_res = (|| -> Result<()> {
            cuda_check(unsafe { (rt.set_device)(device_id) }, "cudaSetDevice(hier_p2p)")?;
            for s in 0..HIER_PAIR_P2P_SLOTS {
                cuda_check(
                    unsafe {
                        (rt.stream_create_with_flags)(
                            &mut res.comm_streams[s],
                            CUDA_STREAM_NON_BLOCKING,
                        )
                    },
                    "cudaStreamCreateWithFlags(hier_comm)",
                )?;
                for ev_slot in [
                    &mut res.ev_in_ready[s],
                    &mut res.ev_step1_sent[s],
                    &mut res.ev_d2h[s],
                    &mut res.ev_step3_sent[s],
                    &mut res.ev_slot_done[s],
                ] {
                    cuda_check(
                        unsafe {
                            (rt.event_create_with_flags)(ev_slot, CUDA_EVENT_DISABLE_TIMING)
                        },
                        "cudaEventCreateWithFlags(hier)",
                    )?;
                }
            }
            Ok(())
        })();
        let _ = unsafe { (rt.set_device)(prev_dev) };
        init_res?;
        Ok(res)
    }
}

impl Drop for HierPairP2pRankCuda {
    fn drop(&mut self) {
        if !self.is_real_cuda {
            return;
        }
        let Some(rt) = standalone_cudart() else {
            return;
        };
        let mut prev_dev: c_int = self.device_id;
        let _ = unsafe { (rt.get_device)(&mut prev_dev) };
        let _ = unsafe { (rt.set_device)(self.device_id) };
        for s in 0..HIER_PAIR_P2P_SLOTS {
            if !self.comm_streams[s].is_null() {
                let _ = unsafe { (rt.stream_synchronize)(self.comm_streams[s]) };
            }
            for ev_slot in [
                &mut self.ev_slot_done[s],
                &mut self.ev_step3_sent[s],
                &mut self.ev_d2h[s],
                &mut self.ev_step1_sent[s],
                &mut self.ev_in_ready[s],
            ] {
                if !ev_slot.is_null() {
                    let _ = unsafe { (rt.event_destroy)(*ev_slot) };
                    *ev_slot = std::ptr::null_mut();
                }
            }
            if !self.comm_streams[s].is_null() {
                let _ = unsafe { (rt.stream_destroy)(self.comm_streams[s]) };
                self.comm_streams[s] = std::ptr::null_mut();
            }
        }
        let _ = unsafe { (rt.set_device)(prev_dev) };
    }
}

static HIER_PAIR_P2P_REGISTRY: OnceLock<
    Mutex<HashMap<Vec<i32>, Arc<HierPairP2pHostPinnedState>>>,
> = OnceLock::new();

/// 2-Level Hierarchical Pair-P2P + HostPinned Lossless FP16+FP32 AllReduce (Contract `C-202`):
/// - Step 1 (`0<->1` & `2<->3`): intra-pair `cudaMemcpyPeerAsync` 0.5× + `sm75_p2p_pair_reduce_fp16`
/// - Step 2 (`0<->2` & `1<->3`): cross-pair 0.5× async HostPinned swap + SIMD FP32 sum (halves DDR4!)
/// - Step 3 (`0<->1` & `2<->3`): intra-pair `cudaMemcpyPeerAsync` 0.5× AllGather
///
/// Only requires intra-pair P2P (`0<->1`, `2<->3`); supports non-blocking submission via
/// dedicated per-rank async workers (`sm75-hier-r{rank}`) and 2 double-buffered slots (`mb & 1`).
pub struct HierPairP2pHostPinnedState {
    // Declared FIRST so worker threads shut down and join before pinned/CUDA resources drop.
    workers: [Mutex<Option<HierBgWorker>>; 4],
    device_ids: Vec<i32>,
    cap_elems: usize,
    is_real_cuda: bool,
    async_enabled: AtomicBool,
    aot: Option<Arc<C202AotSymbols>>,
    ranks: Vec<HierPairP2pRankCuda>,
    host_in: [[PortablePinnedBytes; 4]; HIER_PAIR_P2P_SLOTS],
    host_out: [[PortablePinnedBytes; 2]; HIER_PAIR_P2P_SLOTS],
    slot_epoch: [[CacheAlignedAtomicU64; 4]; HIER_PAIR_P2P_SLOTS],
    auto_slot_seq: [CacheAlignedAtomicU64; 4],
    step1_gate: [[EventEpochGate; 4]; HIER_PAIR_P2P_SLOTS],
    d2h_gate: [[EventEpochGate; 4]; HIER_PAIR_P2P_SLOTS],
    reduce_gate: [[EventEpochGate; 4]; HIER_PAIR_P2P_SLOTS],
    step3_gate: [[EventEpochGate; 4]; HIER_PAIR_P2P_SLOTS],
    slot_done_gate: [[EventEpochGate; 4]; HIER_PAIR_P2P_SLOTS],
    host_free_gate: [[EventEpochGate; 4]; HIER_PAIR_P2P_SLOTS],
}

impl std::fmt::Debug for HierPairP2pHostPinnedState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HierPairP2pHostPinnedState")
            .field("device_ids", &self.device_ids)
            .field("cap_elems", &self.cap_elems)
            .field("slots", &HIER_PAIR_P2P_SLOTS)
            .field("async_enabled", &self.async_enabled())
            .field("is_real_cuda", &self.is_real_cuda)
            .finish()
    }
}

impl HierPairP2pHostPinnedState {
    /// Obtain or initialize the process-wide shared 4-GPU [`HierPairP2pHostPinnedState`].
    pub fn get_or_init_for_group(
        runtime: &CudaRuntime,
        device_ids: &[i32],
        cap_elems: usize,
    ) -> Result<Arc<Self>> {
        if device_ids.len() != 4 {
            return Err(Sm75Error::InvalidConfig(format!(
                "HierPairP2pHostPinnedState requires world_size == 4, got {}",
                device_ids.len()
            )));
        }
        let aligned_cap = (cap_elems.max(65_536) + 255) & !255usize;
        let is_real_cuda = !runtime.is_mock();
        let key = device_ids.to_vec();
        let registry = HIER_PAIR_P2P_REGISTRY.get_or_init(|| Mutex::new(HashMap::new()));
        let mut guard = registry.lock();
        if let Some(existing) = guard.get(&key) {
            if existing.cap_elems >= aligned_cap && existing.is_real_cuda == is_real_cuda {
                return Ok(Arc::clone(existing));
            }
        }

        let aot = if is_real_cuda {
            if !has_cuda_memcpy_peer_async() {
                return Err(Sm75Error::Cuda {
                    code: -1,
                    msg: "HierPairP2pHostPinnedState requires cudaMemcpyPeerAsync".to_string(),
                });
            }
            let syms = get_or_load_c202_aot_symbols().ok_or_else(|| Sm75Error::Cuda {
                code: -2,
                msg: "HierPairP2pHostPinnedState requires C-202 AOT symbol sm75_p2p_pair_reduce_fp16"
                    .to_string(),
            })?;
            let rt = runtime.cudart.as_ref().ok_or_else(|| Sm75Error::Cuda {
                code: -1,
                msg: "HierPairP2pHostPinnedState missing CudartApi".to_string(),
            })?;
            // Only intra-pair P2P (0<->1 and 2<->3) is required!
            for r in 0..4usize {
                unsafe {
                    enable_peer_access_pair(rt, device_ids[r], device_ids[r ^ 1])?;
                }
            }
            Some(syms)
        } else {
            None
        };

        let half_cap = ((aligned_cap / 2) + 255) & !255usize;
        let half_bytes = half_cap.checked_mul(2).ok_or_else(|| {
            Sm75Error::InvalidConfig("HierPairP2pHostPinnedState cap_elems overflow".to_string())
        })?;
        let mut ranks = Vec::with_capacity(4);
        for &dev in device_ids {
            ranks.push(HierPairP2pRankCuda::create(runtime, dev, half_bytes)?);
        }

        let host_in = [
            [
                PortablePinnedBytes::allocate(runtime, half_bytes)?,
                PortablePinnedBytes::allocate(runtime, half_bytes)?,
                PortablePinnedBytes::allocate(runtime, half_bytes)?,
                PortablePinnedBytes::allocate(runtime, half_bytes)?,
            ],
            [
                PortablePinnedBytes::allocate(runtime, half_bytes)?,
                PortablePinnedBytes::allocate(runtime, half_bytes)?,
                PortablePinnedBytes::allocate(runtime, half_bytes)?,
                PortablePinnedBytes::allocate(runtime, half_bytes)?,
            ],
        ];
        let host_out = [
            [
                PortablePinnedBytes::allocate(runtime, half_bytes)?,
                PortablePinnedBytes::allocate(runtime, half_bytes)?,
            ],
            [
                PortablePinnedBytes::allocate(runtime, half_bytes)?,
                PortablePinnedBytes::allocate(runtime, half_bytes)?,
            ],
        ];

        let state = Arc::new(Self {
            workers: std::array::from_fn(|_| Mutex::new(None)),
            device_ids: key.clone(),
            cap_elems: aligned_cap,
            is_real_cuda,
            async_enabled: AtomicBool::new(host_comm_async_from_env()),
            aot,
            ranks,
            host_in,
            host_out,
            slot_epoch: std::array::from_fn(|_| {
                std::array::from_fn(|_| CacheAlignedAtomicU64::new(0))
            }),
            auto_slot_seq: std::array::from_fn(|_| CacheAlignedAtomicU64::new(0)),
            step1_gate: std::array::from_fn(|_| std::array::from_fn(|_| EventEpochGate::new())),
            d2h_gate: std::array::from_fn(|_| std::array::from_fn(|_| EventEpochGate::new())),
            reduce_gate: std::array::from_fn(|_| std::array::from_fn(|_| EventEpochGate::new())),
            step3_gate: std::array::from_fn(|_| std::array::from_fn(|_| EventEpochGate::new())),
            slot_done_gate: std::array::from_fn(|_| {
                std::array::from_fn(|_| EventEpochGate::new())
            }),
            host_free_gate: std::array::from_fn(|_| {
                std::array::from_fn(|_| EventEpochGate::new())
            }),
        });
        guard.insert(key, Arc::clone(&state));
        Ok(state)
    }

    #[inline]
    pub fn world_size(&self) -> usize {
        4
    }

    #[inline]
    pub fn cap_elems(&self) -> usize {
        self.cap_elems
    }

    #[inline]
    pub fn device_ids(&self) -> &[i32] {
        &self.device_ids
    }

    #[inline]
    pub fn async_enabled(&self) -> bool {
        self.async_enabled.load(Ordering::Acquire)
    }

    pub fn set_async_enabled(&self, enabled: bool) {
        self.async_enabled.store(enabled, Ordering::Release);
    }

    fn get_or_spawn_worker(&self, rank: usize) -> Result<Arc<HierWorkerShared>> {
        let mut guard = self.workers[rank].lock();
        if let Some(worker) = guard.as_ref() {
            return Ok(Arc::clone(&worker.shared));
        }
        let worker = HierBgWorker::spawn(rank, self.device_ids[rank], self.is_real_cuda)?;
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
            let prev = shared.slot_submitted_epoch[slot].load(Ordering::Acquire);
            if prev > 0 {
                shared.wait_for_slot_queued(slot, prev);
            }
        }
    }

    unsafe fn finish_step2_step3_impl(
        &self,
        rank: usize,
        slot: usize,
        ep: u64,
        out_ptr: *mut c_void,
        num_elems: usize,
        wait_stream: Option<&CudaStream>,
    ) -> Result<()> {
        let pair_peer = rank ^ 1;
        let cross_peer = rank ^ 2;
        let (half0_len, half1_len) = compute_butterfly_half_split(num_elems);
        let (own_off, own_len, other_off, other_len) = if (rank & 1) == 0 {
            (0usize, half0_len, half0_len, half1_len)
        } else {
            (half0_len, half1_len, 0usize, half0_len)
        };
        let own_bytes = own_len * 2;
        let other_bytes = other_len * 2;
        let half_id = rank & 1;
        let lo_rank = half_id;
        let hi_rank = half_id + 2;

        let rk = &self.ranks[rank];
        let rk_pair = &self.ranks[pair_peer];
        let comm_stream = rk.comm_streams[slot];
        let rt_opt = if self.is_real_cuda {
            let rt = standalone_cudart().ok_or_else(|| Sm75Error::Cuda {
                code: -1,
                msg: "libcudart.so unavailable in HierPairP2pHostPinnedState".to_string(),
            })?;
            ensure_current_device(rt, rk.device_id)?;
            Some(rt)
        } else {
            None
        };

        // Step 2b: Wait for 0.5x D2H -> cross-pair rendezvous -> parallel 2-way SIMD FP32 reduce -> 0.5x H2D.
        if let Some(rt) = rt_opt {
            fast_event_sync(rt, rk.ev_d2h[slot], "cudaEventSynchronize(hier_step2_d2h)")?;
        }
        self.d2h_gate[slot][rank].publish(ep);
        self.d2h_gate[slot][cross_peer].wait(ep);

        if own_len > 0 {
            let split = (((own_len / 2) + 15) & !15usize).min(own_len);
            let (s_off, s_len) = if rank == lo_rank {
                (0usize, split)
            } else {
                (split, own_len - split)
            };
            if s_len > 0 {
                let inputs = [
                    self.host_in[slot][lo_rank].as_const_u16(),
                    self.host_in[slot][hi_rank].as_const_u16(),
                ];
                dispatch_reduce_f16_balanced(
                    &inputs,
                    self.host_out[slot][half_id].as_mut_u16(),
                    s_off,
                    s_len,
                );
            }
        }
        self.reduce_gate[slot][rank].publish(ep);
        self.reduce_gate[slot][cross_peer].wait(ep);

        if own_bytes > 0 {
            if let Some(rt) = rt_opt {
                cuda_check(
                    (rt.memcpy_async)(
                        rk.own_buf[slot].as_mut_void(),
                        self.host_out[slot][half_id].as_const_void(),
                        own_bytes,
                        CUDA_MEMCPY_HOST_TO_DEVICE,
                        comm_stream,
                    ),
                    "cudaMemcpyAsync(hier_step2_h2d)",
                )?;
            } else {
                std::ptr::copy_nonoverlapping(
                    self.host_out[slot][half_id].as_const_void() as *const u8,
                    rk.own_buf[slot].as_mut_void() as *mut u8,
                    own_bytes,
                );
            }
        }

        // Step 3 (0<->1 & 2<->3, 0.5x AG): push own_buf -> pair_peer's ag_recv_buf + unpack both halves.
        if own_bytes > 0 {
            cuda_memcpy_peer_async_checked(
                rk_pair.ag_recv_buf[slot].as_mut_void(),
                rk_pair.device_id,
                rk.own_buf[slot].as_const_void(),
                rk.device_id,
                own_bytes,
                comm_stream,
                self.is_real_cuda,
            )?;
        }
        if let Some(rt) = rt_opt {
            cuda_check(
                (rt.event_record)(rk.ev_step3_sent[slot], comm_stream),
                "cudaEventRecord(hier_step3_sent)",
            )?;
        }
        self.step3_gate[slot][rank].publish(ep);

        if own_bytes > 0 {
            let dst_own = (out_ptr as *mut u8).add(own_off * 2) as *mut c_void;
            if let Some(rt) = rt_opt {
                cuda_check(
                    (rt.memcpy_async)(
                        dst_own,
                        rk.own_buf[slot].as_const_void(),
                        own_bytes,
                        CUDA_MEMCPY_DEVICE_TO_DEVICE,
                        comm_stream,
                    ),
                    "cudaMemcpyAsync(hier_out_own)",
                )?;
            } else {
                std::ptr::copy(
                    rk.own_buf[slot].as_const_void() as *const u8,
                    dst_own as *mut u8,
                    own_bytes,
                );
            }
        }

        self.step3_gate[slot][pair_peer].wait(ep);
        if let Some(rt) = rt_opt {
            cuda_check(
                (rt.stream_wait_event)(comm_stream, rk_pair.ev_step3_sent[slot], 0),
                "cudaStreamWaitEvent(hier_step3_recv)",
            )?;
        }
        if other_bytes > 0 {
            let dst_other = (out_ptr as *mut u8).add(other_off * 2) as *mut c_void;
            if let Some(rt) = rt_opt {
                cuda_check(
                    (rt.memcpy_async)(
                        dst_other,
                        rk.ag_recv_buf[slot].as_const_void(),
                        other_bytes,
                        CUDA_MEMCPY_DEVICE_TO_DEVICE,
                        comm_stream,
                    ),
                    "cudaMemcpyAsync(hier_out_other)",
                )?;
            } else {
                std::ptr::copy(
                    rk.ag_recv_buf[slot].as_const_void() as *const u8,
                    dst_other as *mut u8,
                    other_bytes,
                );
            }
        }

        if let Some(rt) = rt_opt {
            cuda_check(
                (rt.event_record)(rk.ev_slot_done[slot], comm_stream),
                "cudaEventRecord(hier_slot_done)",
            )?;
            if let Some(cs) = wait_stream {
                cuda_check(
                    (rt.stream_wait_event)(cs.raw(), rk.ev_slot_done[slot], 0),
                    "cudaStreamWaitEvent(hier_slot_done)",
                )?;
            }
        }
        self.slot_done_gate[slot][rank].publish(ep);
        Ok(())
    }

    /// Submit a non-blocking 2-level Hierarchical Pair-P2P + HostPinned AllReduce on `slot = mb & 1`.
    /// Enqueues Step 1 pair CE-DMA + local FP32 reduce + Step 2a 0.5× D2H non-blockingly, then
    /// delegates Step 2b + Step 3 to `sm75-hier-r{rank}` (when `async_enabled`).
    ///
    /// # Safety
    /// `in_ptr` and `out_ptr` (may alias) must be valid for `num_elems` FP16 elements on rank's GPU.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn submit_allreduce_fp16_slot(
        self: &Arc<Self>,
        rank: usize,
        in_ptr: *const c_void,
        out_ptr: *mut c_void,
        num_elems: usize,
        slot: usize,
        producer_stream: &CudaStream,
    ) -> Result<HierPairP2pTicket> {
        if rank >= 4 {
            return Err(Sm75Error::InvalidConfig(format!(
                "HierPairP2pHostPinnedState rank={rank} >= 4"
            )));
        }
        let s = slot & (HIER_PAIR_P2P_SLOTS - 1);
        if num_elems == 0 {
            return Ok(HierPairP2pTicket {
                rank,
                slot: s,
                epoch: 0,
                async_state: None,
            });
        }
        if num_elems > self.cap_elems {
            self.allreduce_fp16_slot(rank, in_ptr, out_ptr, num_elems, s, producer_stream)?;
            return Ok(HierPairP2pTicket {
                rank,
                slot: s,
                epoch: 0,
                async_state: None,
            });
        }

        // Ensure any prior background job on slot `s` finished queueing before touching `comm_streams[s]`.
        self.wait_worker_slot_if_spawned(rank, s);

        let ep = self.slot_epoch[s][rank].0.fetch_add(1, Ordering::Relaxed) + 1;
        let pair_peer = rank ^ 1;
        let cross_peer = rank ^ 2;
        let (half0_len, half1_len) = compute_butterfly_half_split(num_elems);
        let (own_off, own_len, other_off, other_len) = if (rank & 1) == 0 {
            (0usize, half0_len, half0_len, half1_len)
        } else {
            (half0_len, half1_len, 0usize, half0_len)
        };
        let own_bytes = own_len * 2;
        let other_bytes = other_len * 2;

        let rk = &self.ranks[rank];
        let rk_pair = &self.ranks[pair_peer];
        let comm_stream = rk.comm_streams[s];
        let rt_opt = if self.is_real_cuda {
            let rt = standalone_cudart().ok_or_else(|| Sm75Error::Cuda {
                code: -1,
                msg: "libcudart.so unavailable in HierPairP2pHostPinnedState::submit".to_string(),
            })?;
            ensure_current_device(rt, rk.device_id)?;
            Some(rt)
        } else {
            None
        };

        // Slot reuse safety (`ep > 1`): GPU wait on pair_peer P2P buffers + host wait on cross_peer pinned RAM.
        if ep > 1 {
            let prev_ep = ep - 1;
            self.slot_done_gate[s][pair_peer].wait(prev_ep);
            if let Some(rt) = rt_opt {
                cuda_check(
                    (rt.stream_wait_event)(comm_stream, rk_pair.ev_slot_done[s], 0),
                    "cudaStreamWaitEvent(hier_prev_pair_done)",
                )?;
                fast_event_sync(rt, rk.ev_slot_done[s], "cudaEventSynchronize(hier_prev_done)")?;
            }
            self.host_free_gate[s][rank].publish(prev_ep);
            self.host_free_gate[s][cross_peer].wait(prev_ep);
        }

        // Fence comm_stream[s] on producer_stream (`compute -> ev_in_ready -> comm`).
        if let Some(rt) = rt_opt {
            cuda_check(
                (rt.event_record)(rk.ev_in_ready[s], producer_stream.raw()),
                "cudaEventRecord(hier_in_ready)",
            )?;
            cuda_check(
                (rt.stream_wait_event)(comm_stream, rk.ev_in_ready[s], 0),
                "cudaStreamWaitEvent(hier_in_ready)",
            )?;
        }

        // Step 1 (0<->1 & 2<->3, 0.5x RS): local D2D own half + CE-DMA push other half -> pair_peer.
        if own_bytes > 0 {
            let src_own = (in_ptr as *const u8).add(own_off * 2) as *const c_void;
            if let Some(rt) = rt_opt {
                cuda_check(
                    (rt.memcpy_async)(
                        rk.own_buf[s].as_mut_void(),
                        src_own,
                        own_bytes,
                        CUDA_MEMCPY_DEVICE_TO_DEVICE,
                        comm_stream,
                    ),
                    "cudaMemcpyAsync(hier_own_stage)",
                )?;
            } else {
                std::ptr::copy(
                    src_own as *const u8,
                    rk.own_buf[s].as_mut_void() as *mut u8,
                    own_bytes,
                );
            }
        }
        if other_bytes > 0 {
            let src_other = (in_ptr as *const u8).add(other_off * 2) as *const c_void;
            cuda_memcpy_peer_async_checked(
                rk_pair.recv1_buf[s].as_mut_void(),
                rk_pair.device_id,
                src_other,
                rk.device_id,
                other_bytes,
                comm_stream,
                self.is_real_cuda,
            )?;
        }
        if let Some(rt) = rt_opt {
            cuda_check(
                (rt.event_record)(rk.ev_step1_sent[s], comm_stream),
                "cudaEventRecord(hier_step1_sent)",
            )?;
        }
        self.step1_gate[s][rank].publish(ep);

        self.step1_gate[s][pair_peer].wait(ep);
        if let Some(rt) = rt_opt {
            cuda_check(
                (rt.stream_wait_event)(comm_stream, rk_pair.ev_step1_sent[s], 0),
                "cudaStreamWaitEvent(hier_step1_recv)",
            )?;
        }
        call_pair_reduce_fp16(
            self.aot.as_deref(),
            rk.own_buf[s].as_mut_void(),
            rk.recv1_buf[s].as_const_void(),
            own_len,
            comm_stream,
            self.is_real_cuda,
        )?;

        // Step 2a: Enqueue 0.5x async D2H `own_buf -> host_in[s][rank]` + record `ev_d2h[s]`.
        if own_bytes > 0 {
            if let Some(rt) = rt_opt {
                cuda_check(
                    (rt.memcpy_async)(
                        self.host_in[s][rank].as_mut_void(),
                        rk.own_buf[s].as_const_void(),
                        own_bytes,
                        CUDA_MEMCPY_DEVICE_TO_HOST,
                        comm_stream,
                    ),
                    "cudaMemcpyAsync(hier_step2_d2h)",
                )?;
            } else {
                std::ptr::copy_nonoverlapping(
                    rk.own_buf[s].as_const_void() as *const u8,
                    self.host_in[s][rank].as_mut_void() as *mut u8,
                    own_bytes,
                );
            }
        }
        if let Some(rt) = rt_opt {
            cuda_check(
                (rt.event_record)(rk.ev_d2h[s], comm_stream),
                "cudaEventRecord(hier_step2_d2h)",
            )?;
        }

        if !self.async_enabled() {
            self.finish_step2_step3_impl(rank, s, ep, out_ptr, num_elems, Some(producer_stream))?;
            return Ok(HierPairP2pTicket {
                rank,
                slot: s,
                epoch: ep,
                async_state: None,
            });
        }

        let shared = self.get_or_spawn_worker(rank)?;
        let ticket = Arc::new(HierTicketState::new());
        {
            let mut guard = shared.mu.lock().unwrap_or_else(|e| e.into_inner());
            guard.jobs.push_back(HierJob {
                rank,
                slot: s,
                epoch: ep,
                out_ptr: out_ptr as usize,
                num_elems,
                ticket: Arc::clone(&ticket),
                owner: Arc::downgrade(self),
            });
            shared.slot_submitted_epoch[s].store(ep, Ordering::Release);
            shared.has_work.store(true, Ordering::Release);
            shared.cv.notify_all();
        }
        Ok(HierPairP2pTicket {
            rank,
            slot: s,
            epoch: ep,
            async_state: Some((shared, ticket)),
        })
    }

    /// Wait until the background worker has queued Step 3 AG and recorded `ev_slot_done[slot]`,
    /// then fence `consume_stream` on `ev_slot_done[slot]` via `cudaStreamWaitEvent`.
    pub fn wait_ticket(
        &self,
        ticket: HierPairP2pTicket,
        consume_stream: &CudaStream,
    ) -> Result<()> {
        let Some((shared, state)) = ticket.async_state else {
            return Ok(());
        };
        state.wait_queued(&shared)?;
        if self.is_real_cuda {
            let rt = standalone_cudart().ok_or_else(|| Sm75Error::Cuda {
                code: -1,
                msg: "libcudart.so unavailable in HierPairP2pHostPinnedState::wait_ticket"
                    .to_string(),
            })?;
            cuda_check(
                unsafe {
                    (rt.stream_wait_event)(
                        consume_stream.raw(),
                        self.ranks[ticket.rank].ev_slot_done[ticket.slot],
                        0,
                    )
                },
                "cudaStreamWaitEvent(hier_ticket)",
            )?;
        }
        Ok(())
    }

    /// Execute lossless 2-level Pair-P2P + HostPinned AR on `slot`, tiling if `num_elems > cap_elems`.
    ///
    /// # Safety
    /// `in_ptr` and `out_ptr` must be valid for `num_elems` FP16 elements on rank's GPU.
    pub unsafe fn allreduce_fp16_slot(
        self: &Arc<Self>,
        rank: usize,
        in_ptr: *const c_void,
        out_ptr: *mut c_void,
        num_elems: usize,
        slot: usize,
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
            let ticket = self.submit_allreduce_fp16_slot(
                rank,
                in_tile,
                out_tile,
                c_elems,
                slot,
                compute_stream,
            )?;
            self.wait_ticket(ticket, compute_stream)?;
            off += c_elems;
        }
        Ok(())
    }

    /// Convenience wrapper auto-alternating double-buffered slots (`0, 1, 0, 1, ...`).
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
        if rank >= 4 {
            return Err(Sm75Error::InvalidConfig(format!(
                "HierPairP2pHostPinnedState rank={rank} >= 4"
            )));
        }
        if num_elems == 0 {
            return Ok(());
        }
        let mut off = 0usize;
        while off < num_elems {
            let c_elems = (num_elems - off).min(self.cap_elems);
            let seq = self.auto_slot_seq[rank].0.fetch_add(1, Ordering::Relaxed);
            let slot = (seq as usize) & (HIER_PAIR_P2P_SLOTS - 1);
            let in_tile = (in_ptr as *const u8).add(off * 2) as *const c_void;
            let out_tile = (out_ptr as *mut u8).add(off * 2) as *mut c_void;
            let ticket = self.submit_allreduce_fp16_slot(
                rank,
                in_tile,
                out_tile,
                c_elems,
                slot,
                compute_stream,
            )?;
            self.wait_ticket(ticket, compute_stream)?;
            off += c_elems;
        }
        Ok(())
    }

    /// Return `true` when 4-GPU [`HierPairP2pHostPinnedState`] should be enabled for this host
    /// topology and policy (delegates to [`should_enable_hier_pair_p2p`]).
    #[inline]
    pub fn should_enable(
        world_size: usize,
        p2p_dma_mode: P2pDmaMode,
        requested_route: PrefillArRoute,
        switch_full_mesh: bool,
        intra_pair_p2p: bool,
        has_ce_p2p: bool,
    ) -> bool {
        should_enable_hier_pair_p2p(
            world_size,
            p2p_dma_mode,
            requested_route,
            switch_full_mesh,
            intra_pair_p2p,
            has_ce_p2p,
        )
    }

    /// Lossless 4-GPU 2-level Pair-P2P CE-DMA + Cross-Pair HostPinned `i32` AllGather
    /// (Contract `C-402`):
    /// - Step 1 (`0<->1` & `2<->3`): intra-pair `cudaMemcpyPeerAsync` + 1× D2H + local own copy
    /// - Step 2 (`0<->2` & `1<->3`): cross-pair 1× H2D from `host_in[s][rank ^ 2]`
    /// - Step 3 (`0<->1` & `2<->3`): intra-pair `cudaMemcpyPeerAsync` forward to `rank ^ 1`
    ///
    /// Cuts host DDR4 traffic by **2.5×** vs flat HostPinned AG (1× D2H + 1× H2D per rank),
    /// only requires intra-pair P2P (`0<->1` & `2<->3`), zero NCCL fallback, and automatically
    /// tiles when `shard_i32_elems * 4` exceeds staging buffer capacity.
    ///
    /// # Safety
    /// `in_shard_i32` (`shard_i32_elems` `i32`) and `out_full_i32` (`4 * shard_i32_elems` `i32`)
    /// must be valid device pointers on `rank`'s GPU.
    pub unsafe fn all_gather_i32(
        &self,
        rank: usize,
        in_shard_i32: *const i32,
        out_full_i32: *mut i32,
        shard_i32_elems: usize,
        compute_stream: &CudaStream,
    ) -> Result<()> {
        if rank >= 4 {
            return Err(Sm75Error::InvalidConfig(format!(
                "HierPairP2pHostPinnedState::all_gather_i32 rank={rank} >= 4"
            )));
        }
        if shard_i32_elems == 0 {
            return Ok(());
        }
        if in_shard_i32.is_null() || out_full_i32.is_null() {
            return Err(Sm75Error::InvalidConfig(
                "HierPairP2pHostPinnedState::all_gather_i32 null pointer".to_string(),
            ));
        }
        let total_shard_bytes = shard_i32_elems.checked_mul(4).ok_or_else(|| {
            Sm75Error::InvalidConfig(
                "HierPairP2pHostPinnedState::all_gather_i32 byte overflow".to_string(),
            )
        })?;
        let _ = total_shard_bytes.checked_mul(4).ok_or_else(|| {
            Sm75Error::InvalidConfig(
                "HierPairP2pHostPinnedState::all_gather_i32 total byte overflow".to_string(),
            )
        })?;

        let pair_peer = rank ^ 1;
        let cross_peer = rank ^ 2;
        let diag_peer = rank ^ 3;
        let rk = &self.ranks[rank];
        let rk_pair = &self.ranks[pair_peer];
        let rt_opt = if self.is_real_cuda {
            let rt = standalone_cudart().ok_or_else(|| Sm75Error::Cuda {
                code: -1,
                msg: "libcudart.so unavailable in HierPairP2pHostPinnedState::all_gather_i32"
                    .to_string(),
            })?;
            ensure_current_device(rt, rk.device_id)?;
            Some(rt)
        } else {
            None
        };

        let tile_cap_i32 = (rk.recv1_buf[0].cap_bytes.min(self.host_in[0][0].cap_bytes) / 4).max(1);
        let mut off = 0usize;
        while off < shard_i32_elems {
            let ct_i32 = (shard_i32_elems - off).min(tile_cap_i32);
            let ct_bytes = ct_i32 * 4;
            let seq = self.auto_slot_seq[rank].0.fetch_add(1, Ordering::Relaxed);
            let s = (seq as usize) & (HIER_PAIR_P2P_SLOTS - 1);

            // Drain any prior background AR job on slot `s` before touching `comm_streams[s]`.
            self.wait_worker_slot_if_spawned(rank, s);

            let ep = self.slot_epoch[s][rank].0.fetch_add(1, Ordering::Relaxed) + 1;
            let comm_stream = rk.comm_streams[s];

            let in_tile = in_shard_i32.add(off) as *const c_void;
            let dst_own = (out_full_i32 as *mut u8).add(rank * total_shard_bytes + off * 4)
                as *mut c_void;
            let dst_pair = (out_full_i32 as *mut u8)
                .add(pair_peer * total_shard_bytes + off * 4) as *mut c_void;
            let dst_cross = (out_full_i32 as *mut u8)
                .add(cross_peer * total_shard_bytes + off * 4) as *mut c_void;
            let dst_diag = (out_full_i32 as *mut u8)
                .add(diag_peer * total_shard_bytes + off * 4) as *mut c_void;

            // Slot reuse safety (`ep > 1`): identical fence protocol to `submit_allreduce_fp16_slot`.
            if ep > 1 {
                let prev_ep = ep - 1;
                self.slot_done_gate[s][pair_peer].wait(prev_ep);
                if let Some(rt) = rt_opt {
                    cuda_check(
                        (rt.stream_wait_event)(comm_stream, rk_pair.ev_slot_done[s], 0),
                        "cudaStreamWaitEvent(hier_ag_i32_prev_pair_done)",
                    )?;
                    fast_event_sync(
                        rt,
                        rk.ev_slot_done[s],
                        "cudaEventSynchronize(hier_ag_i32_prev_done)",
                    )?;
                }
                self.host_free_gate[s][rank].publish(prev_ep);
                self.host_free_gate[s][cross_peer].wait(prev_ep);
            }

            // 0. Fence comm_stream[s] on compute_stream (compute -> ev_in_ready -> comm).
            if let Some(rt) = rt_opt {
                cuda_check(
                    (rt.event_record)(rk.ev_in_ready[s], compute_stream.raw()),
                    "cudaEventRecord(hier_ag_i32_in_ready)",
                )?;
                cuda_check(
                    (rt.stream_wait_event)(comm_stream, rk.ev_in_ready[s], 0),
                    "cudaStreamWaitEvent(hier_ag_i32_in_ready)",
                )?;
            }

            // 1. Step 1 (0<->1 & 2<->3): local own D2D + intra-pair CE-DMA + 1x D2H.
            if (dst_own as usize) != (in_tile as usize) {
                if let Some(rt) = rt_opt {
                    cuda_check(
                        (rt.memcpy_async)(
                            dst_own,
                            in_tile,
                            ct_bytes,
                            CUDA_MEMCPY_DEVICE_TO_DEVICE,
                            comm_stream,
                        ),
                        "cudaMemcpyAsync(hier_ag_i32_own)",
                    )?;
                } else {
                    std::ptr::copy(in_tile as *const u8, dst_own as *mut u8, ct_bytes);
                }
            }
            cuda_memcpy_peer_async_checked(
                rk_pair.recv1_buf[s].as_mut_void(),
                rk_pair.device_id,
                in_tile,
                rk.device_id,
                ct_bytes,
                comm_stream,
                self.is_real_cuda,
            )?;
            if let Some(rt) = rt_opt {
                cuda_check(
                    (rt.event_record)(rk.ev_step1_sent[s], comm_stream),
                    "cudaEventRecord(hier_ag_i32_step1)",
                )?;
            }
            self.step1_gate[s][rank].publish(ep);

            // Enqueue 1x D2H before waiting on `pair_peer` so `ev_d2h[s]` is strictly local.
            if let Some(rt) = rt_opt {
                cuda_check(
                    (rt.memcpy_async)(
                        self.host_in[s][rank].as_mut_void(),
                        in_tile,
                        ct_bytes,
                        CUDA_MEMCPY_DEVICE_TO_HOST,
                        comm_stream,
                    ),
                    "cudaMemcpyAsync(hier_ag_i32_d2h)",
                )?;
                cuda_check(
                    (rt.event_record)(rk.ev_d2h[s], comm_stream),
                    "cudaEventRecord(hier_ag_i32_d2h)",
                )?;
            } else {
                std::ptr::copy_nonoverlapping(
                    in_tile as *const u8,
                    self.host_in[s][rank].as_mut_void() as *mut u8,
                    ct_bytes,
                );
            }

            self.step1_gate[s][pair_peer].wait(ep);
            if let Some(rt) = rt_opt {
                cuda_check(
                    (rt.stream_wait_event)(comm_stream, rk_pair.ev_step1_sent[s], 0),
                    "cudaStreamWaitEvent(hier_ag_i32_step1_recv)",
                )?;
                cuda_check(
                    (rt.memcpy_async)(
                        dst_pair,
                        rk.recv1_buf[s].as_const_void(),
                        ct_bytes,
                        CUDA_MEMCPY_DEVICE_TO_DEVICE,
                        comm_stream,
                    ),
                    "cudaMemcpyAsync(hier_ag_i32_pair)",
                )?;
            } else {
                std::ptr::copy(
                    rk.recv1_buf[s].as_const_void() as *const u8,
                    dst_pair as *mut u8,
                    ct_bytes,
                );
            }

            // 2. Step 2 (0<->2 & 1<->3): cross-pair rendezvous + 1x H2D of `cross_peer`'s shard.
            if let Some(rt) = rt_opt {
                fast_event_sync(rt, rk.ev_d2h[s], "cudaEventSynchronize(hier_ag_i32_d2h)")?;
            }
            self.d2h_gate[s][rank].publish(ep);
            self.d2h_gate[s][cross_peer].wait(ep);
            self.reduce_gate[s][rank].publish(ep);

            if let Some(rt) = rt_opt {
                cuda_check(
                    (rt.memcpy_async)(
                        rk.own_buf[s].as_mut_void(),
                        self.host_in[s][cross_peer].as_const_void(),
                        ct_bytes,
                        CUDA_MEMCPY_HOST_TO_DEVICE,
                        comm_stream,
                    ),
                    "cudaMemcpyAsync(hier_ag_i32_h2d)",
                )?;
            } else {
                std::ptr::copy_nonoverlapping(
                    self.host_in[s][cross_peer].as_const_void() as *const u8,
                    rk.own_buf[s].as_mut_void() as *mut u8,
                    ct_bytes,
                );
            }

            // 3. Step 3 (0<->1 & 2<->3): intra-pair CE-DMA forward of `cross_peer` -> `pair_peer`,
            //    unpacking both `cross_peer` and `diag_peer` (`pair_peer ^ 2`).
            cuda_memcpy_peer_async_checked(
                rk_pair.ag_recv_buf[s].as_mut_void(),
                rk_pair.device_id,
                rk.own_buf[s].as_const_void(),
                rk.device_id,
                ct_bytes,
                comm_stream,
                self.is_real_cuda,
            )?;
            if let Some(rt) = rt_opt {
                cuda_check(
                    (rt.event_record)(rk.ev_step3_sent[s], comm_stream),
                    "cudaEventRecord(hier_ag_i32_step3)",
                )?;
            }
            self.step3_gate[s][rank].publish(ep);

            if let Some(rt) = rt_opt {
                cuda_check(
                    (rt.memcpy_async)(
                        dst_cross,
                        rk.own_buf[s].as_const_void(),
                        ct_bytes,
                        CUDA_MEMCPY_DEVICE_TO_DEVICE,
                        comm_stream,
                    ),
                    "cudaMemcpyAsync(hier_ag_i32_cross)",
                )?;
            } else {
                std::ptr::copy(
                    rk.own_buf[s].as_const_void() as *const u8,
                    dst_cross as *mut u8,
                    ct_bytes,
                );
            }

            self.step3_gate[s][pair_peer].wait(ep);
            if let Some(rt) = rt_opt {
                cuda_check(
                    (rt.stream_wait_event)(comm_stream, rk_pair.ev_step3_sent[s], 0),
                    "cudaStreamWaitEvent(hier_ag_i32_step3_recv)",
                )?;
                cuda_check(
                    (rt.memcpy_async)(
                        dst_diag,
                        rk.ag_recv_buf[s].as_const_void(),
                        ct_bytes,
                        CUDA_MEMCPY_DEVICE_TO_DEVICE,
                        comm_stream,
                    ),
                    "cudaMemcpyAsync(hier_ag_i32_diag)",
                )?;
                cuda_check(
                    (rt.event_record)(rk.ev_slot_done[s], comm_stream),
                    "cudaEventRecord(hier_ag_i32_done)",
                )?;
                // Fence compute_stream on every tile's comm_stream[s] (slots use distinct streams).
                cuda_check(
                    (rt.stream_wait_event)(compute_stream.raw(), rk.ev_slot_done[s], 0),
                    "cudaStreamWaitEvent(hier_ag_i32_done)",
                )?;
            } else {
                std::ptr::copy(
                    rk.ag_recv_buf[s].as_const_void() as *const u8,
                    dst_diag as *mut u8,
                    ct_bytes,
                );
            }
            self.slot_done_gate[s][rank].publish(ep);

            off += ct_i32;
        }
        Ok(())
    }
}

/* ------------------------------------------------------------------------- */
/* 4. Dcp2PeerCeStage (Pair-Local CE-DMA DCP2, CHUNK_TOKENS=6144, 0 DDR4)    */
/* ------------------------------------------------------------------------- */

