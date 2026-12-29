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

pub const DIRECT_P2P_BUTTERFLY_SLOTS: usize = 2;

/// Non-blocking completion ticket returned by [`DirectP2pButterflyArState::begin_allreduce_slot`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DirectP2pButterflyTicket {
    rank: usize,
    slot: usize,
    epoch: u64,
    needs_wait: bool,
}

impl DirectP2pButterflyTicket {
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
}

struct DirectP2pButterflyRankCuda {
    device_id: i32,
    comm_streams: [*mut c_void; DIRECT_P2P_BUTTERFLY_SLOTS],
    ev_in_ready: [*mut c_void; DIRECT_P2P_BUTTERFLY_SLOTS],
    ev_step1_sent: [*mut c_void; DIRECT_P2P_BUTTERFLY_SLOTS],
    ev_step2_sent: [*mut c_void; DIRECT_P2P_BUTTERFLY_SLOTS],
    ev_step3_sent: [*mut c_void; DIRECT_P2P_BUTTERFLY_SLOTS],
    ev_slot_done: [*mut c_void; DIRECT_P2P_BUTTERFLY_SLOTS],
    own_buf: [OwnedDeviceBytes; DIRECT_P2P_BUTTERFLY_SLOTS],
    recv1_buf: [OwnedDeviceBytes; DIRECT_P2P_BUTTERFLY_SLOTS],
    recv2_buf: [OwnedDeviceBytes; DIRECT_P2P_BUTTERFLY_SLOTS],
    ag_recv_buf: [OwnedDeviceBytes; DIRECT_P2P_BUTTERFLY_SLOTS],
    is_real_cuda: bool,
}

// SAFETY: Per-rank CUDA streams/events/staging buffers accessed strictly under per-slot event ordering.
unsafe impl Send for DirectP2pButterflyRankCuda {}
unsafe impl Sync for DirectP2pButterflyRankCuda {}

impl DirectP2pButterflyRankCuda {
    fn create(runtime: &CudaRuntime, device_id: i32, half_bytes: usize) -> Result<Self> {
        let own_buf = [
            OwnedDeviceBytes::allocate(runtime, device_id, half_bytes)?,
            OwnedDeviceBytes::allocate(runtime, device_id, half_bytes)?,
        ];
        let recv1_buf = [
            OwnedDeviceBytes::allocate(runtime, device_id, half_bytes)?,
            OwnedDeviceBytes::allocate(runtime, device_id, half_bytes)?,
        ];
        let recv2_buf = [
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
                comm_streams: [std::ptr::null_mut(); DIRECT_P2P_BUTTERFLY_SLOTS],
                ev_in_ready: [std::ptr::null_mut(); DIRECT_P2P_BUTTERFLY_SLOTS],
                ev_step1_sent: [std::ptr::null_mut(); DIRECT_P2P_BUTTERFLY_SLOTS],
                ev_step2_sent: [std::ptr::null_mut(); DIRECT_P2P_BUTTERFLY_SLOTS],
                ev_step3_sent: [std::ptr::null_mut(); DIRECT_P2P_BUTTERFLY_SLOTS],
                ev_slot_done: [std::ptr::null_mut(); DIRECT_P2P_BUTTERFLY_SLOTS],
                own_buf,
                recv1_buf,
                recv2_buf,
                ag_recv_buf,
                is_real_cuda: false,
            });
        };

        let _ = standalone_cudart();
        let prev_dev = runtime.current_device().unwrap_or(device_id);
        let mut res = Self {
            device_id,
            comm_streams: [std::ptr::null_mut(); DIRECT_P2P_BUTTERFLY_SLOTS],
            ev_in_ready: [std::ptr::null_mut(); DIRECT_P2P_BUTTERFLY_SLOTS],
            ev_step1_sent: [std::ptr::null_mut(); DIRECT_P2P_BUTTERFLY_SLOTS],
            ev_step2_sent: [std::ptr::null_mut(); DIRECT_P2P_BUTTERFLY_SLOTS],
            ev_step3_sent: [std::ptr::null_mut(); DIRECT_P2P_BUTTERFLY_SLOTS],
            ev_slot_done: [std::ptr::null_mut(); DIRECT_P2P_BUTTERFLY_SLOTS],
            own_buf,
            recv1_buf,
            recv2_buf,
            ag_recv_buf,
            is_real_cuda: true,
        };

        let init_res = (|| -> Result<()> {
            cuda_check(unsafe { (rt.set_device)(device_id) }, "cudaSetDevice(butterfly)")?;
            for s in 0..DIRECT_P2P_BUTTERFLY_SLOTS {
                cuda_check(
                    unsafe {
                        (rt.stream_create_with_flags)(
                            &mut res.comm_streams[s],
                            CUDA_STREAM_NON_BLOCKING,
                        )
                    },
                    "cudaStreamCreateWithFlags(butterfly_comm)",
                )?;
                for ev_slot in [
                    &mut res.ev_in_ready[s],
                    &mut res.ev_step1_sent[s],
                    &mut res.ev_step2_sent[s],
                    &mut res.ev_step3_sent[s],
                    &mut res.ev_slot_done[s],
                ] {
                    cuda_check(
                        unsafe {
                            (rt.event_create_with_flags)(ev_slot, CUDA_EVENT_DISABLE_TIMING)
                        },
                        "cudaEventCreateWithFlags(butterfly)",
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

impl Drop for DirectP2pButterflyRankCuda {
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
        for s in 0..DIRECT_P2P_BUTTERFLY_SLOTS {
            if !self.comm_streams[s].is_null() {
                let _ = unsafe { (rt.stream_synchronize)(self.comm_streams[s]) };
            }
            for ev_slot in [
                &mut self.ev_slot_done[s],
                &mut self.ev_step3_sent[s],
                &mut self.ev_step2_sent[s],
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

static DIRECT_P2P_BUTTERFLY_REGISTRY: OnceLock<
    Mutex<HashMap<Vec<i32>, Arc<DirectP2pButterflyArState>>>,
> = OnceLock::new();

/// 100% Lossless FP16+FP32 4-GPU 3-Step CE-DMA Direct P2P Butterfly AllReduce (Contract `C-202`):
/// - Step 1 (`0<->1` & `2<->3`): `cudaMemcpyPeerAsync` 0.5× + local `sm75_p2p_pair_reduce_fp16`
/// - Step 2 (`0<->2` & `1<->3`): `cudaMemcpyPeerAsync` 0.5× + local `sm75_p2p_pair_reduce_fp16`
/// - Step 3 (`0<->1` & `2<->3`): `cudaMemcpyPeerAsync` 0.5× AllGather
///
/// Uses ZERO DDR4, ZERO GPU spin-wait kernels, ZERO `cudaEventSynchronize` in the hot path,
/// and 2 double-buffered slots (`slot = mb & 1`) with dedicated per-slot non-blocking comm streams
/// and `CUDA_EVENT_DISABLE_TIMING` cross-device events (`compute -> event -> comm -> peer_event -> compute`).
pub struct DirectP2pButterflyArState {
    device_ids: Vec<i32>,
    cap_elems: usize,
    is_real_cuda: bool,
    aot: Option<Arc<C202AotSymbols>>,
    ranks: Vec<DirectP2pButterflyRankCuda>,
    slot_epoch: [[CacheAlignedAtomicU64; 4]; DIRECT_P2P_BUTTERFLY_SLOTS],
    auto_slot_seq: [CacheAlignedAtomicU64; 4],
    step1_gate: [[EventEpochGate; 4]; DIRECT_P2P_BUTTERFLY_SLOTS],
    step2_gate: [[EventEpochGate; 4]; DIRECT_P2P_BUTTERFLY_SLOTS],
    step3_gate: [[EventEpochGate; 4]; DIRECT_P2P_BUTTERFLY_SLOTS],
    slot_done_gate: [[EventEpochGate; 4]; DIRECT_P2P_BUTTERFLY_SLOTS],
}

impl std::fmt::Debug for DirectP2pButterflyArState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DirectP2pButterflyArState")
            .field("device_ids", &self.device_ids)
            .field("cap_elems", &self.cap_elems)
            .field("slots", &DIRECT_P2P_BUTTERFLY_SLOTS)
            .field("is_real_cuda", &self.is_real_cuda)
            .finish()
    }
}

impl DirectP2pButterflyArState {
    /// Obtain or initialize the process-wide shared 4-GPU [`DirectP2pButterflyArState`].
    pub fn get_or_init_for_group(
        runtime: &CudaRuntime,
        device_ids: &[i32],
        cap_elems: usize,
    ) -> Result<Arc<Self>> {
        if device_ids.len() != 4 {
            return Err(Sm75Error::InvalidConfig(format!(
                "DirectP2pButterflyArState requires world_size == 4, got {}",
                device_ids.len()
            )));
        }
        let aligned_cap = (cap_elems.max(65_536) + 255) & !255usize;
        let is_real_cuda = !runtime.is_mock();
        let key = device_ids.to_vec();
        let registry = DIRECT_P2P_BUTTERFLY_REGISTRY.get_or_init(|| Mutex::new(HashMap::new()));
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
                    msg: "DirectP2pButterflyArState requires cudaMemcpyPeerAsync".to_string(),
                });
            }
            let syms = get_or_load_c202_aot_symbols().ok_or_else(|| Sm75Error::Cuda {
                code: -2,
                msg: "DirectP2pButterflyArState requires C-202 AOT symbol sm75_p2p_pair_reduce_fp16"
                    .to_string(),
            })?;
            let rt = runtime.cudart.as_ref().ok_or_else(|| Sm75Error::Cuda {
                code: -1,
                msg: "DirectP2pButterflyArState missing CudartApi".to_string(),
            })?;
            for r in 0..4usize {
                unsafe {
                    enable_peer_access_pair(rt, device_ids[r], device_ids[r ^ 1])?;
                    enable_peer_access_pair(rt, device_ids[r], device_ids[r ^ 2])?;
                }
            }
            Some(syms)
        } else {
            None
        };

        let half_cap = ((aligned_cap / 2) + 255) & !255usize;
        let half_bytes = half_cap.checked_mul(2).ok_or_else(|| {
            Sm75Error::InvalidConfig("DirectP2pButterflyArState cap_elems overflow".to_string())
        })?;
        let mut ranks = Vec::with_capacity(4);
        for &dev in device_ids {
            ranks.push(DirectP2pButterflyRankCuda::create(runtime, dev, half_bytes)?);
        }

        let state = Arc::new(Self {
            device_ids: key.clone(),
            cap_elems: aligned_cap,
            is_real_cuda,
            aot,
            ranks,
            slot_epoch: std::array::from_fn(|_| {
                std::array::from_fn(|_| CacheAlignedAtomicU64::new(0))
            }),
            auto_slot_seq: std::array::from_fn(|_| CacheAlignedAtomicU64::new(0)),
            step1_gate: std::array::from_fn(|_| std::array::from_fn(|_| EventEpochGate::new())),
            step2_gate: std::array::from_fn(|_| std::array::from_fn(|_| EventEpochGate::new())),
            step3_gate: std::array::from_fn(|_| std::array::from_fn(|_| EventEpochGate::new())),
            slot_done_gate: std::array::from_fn(|_| {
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

    /// Non-blocking submission of a 3-step CE-DMA Butterfly AllReduce on `slot = mb & 1`.
    /// Fences `comm_stream[slot]` on `producer_stream`, enqueues all 3 P2P CE-DMA steps and
    /// local FP32 reductions, records `ev_slot_done[slot]`, and returns immediately so
    /// `producer_stream` can overlap the next microbatch's compute before calling [`Self::wait_ticket`].
    ///
    /// # Safety
    /// `in_ptr` and `out_ptr` (may alias) must be valid for `num_elems` FP16 elements on rank's GPU.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn begin_allreduce_slot(
        &self,
        rank: usize,
        in_ptr: *const c_void,
        out_ptr: *mut c_void,
        num_elems: usize,
        slot: usize,
        producer_stream: &CudaStream,
    ) -> Result<DirectP2pButterflyTicket> {
        if rank >= 4 {
            return Err(Sm75Error::InvalidConfig(format!(
                "DirectP2pButterflyArState rank={rank} >= 4"
            )));
        }
        let s = slot & (DIRECT_P2P_BUTTERFLY_SLOTS - 1);
        if num_elems == 0 {
            return Ok(DirectP2pButterflyTicket {
                rank,
                slot: s,
                epoch: 0,
                needs_wait: false,
            });
        }
        if num_elems > self.cap_elems {
            return Err(Sm75Error::InvalidConfig(format!(
                "DirectP2pButterflyArState::begin_allreduce_slot num_elems={num_elems} > cap_elems={}",
                self.cap_elems
            )));
        }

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
        let rk_cross = &self.ranks[cross_peer];
        let comm_stream = rk.comm_streams[s];

        let rt_opt = if self.is_real_cuda {
            let rt = standalone_cudart().ok_or_else(|| Sm75Error::Cuda {
                code: -1,
                msg: "libcudart.so unavailable in DirectP2pButterflyArState".to_string(),
            })?;
            ensure_current_device(rt, rk.device_id)?;
            Some(rt)
        } else {
            None
        };

        // 0. Fence comm_stream[s] on producer_stream (compute -> ev_in_ready -> comm).
        if let Some(rt) = rt_opt {
            cuda_check(
                (rt.event_record)(rk.ev_in_ready[s], producer_stream.raw()),
                "cudaEventRecord(butterfly_in_ready)",
            )?;
            cuda_check(
                (rt.stream_wait_event)(comm_stream, rk.ev_in_ready[s], 0),
                "cudaStreamWaitEvent(butterfly_in_ready)",
            )?;
        }

        // 0b. GPU-side slot reuse gate: ensure peers finished reading their `ep - 1` recv buffers.
        if ep > 1 {
            let prev_ep = ep - 1;
            self.slot_done_gate[s][pair_peer].wait(prev_ep);
            self.slot_done_gate[s][cross_peer].wait(prev_ep);
            if let Some(rt) = rt_opt {
                cuda_check(
                    (rt.stream_wait_event)(comm_stream, rk_pair.ev_slot_done[s], 0),
                    "cudaStreamWaitEvent(butterfly_prev_pair_done)",
                )?;
                cuda_check(
                    (rt.stream_wait_event)(comm_stream, rk_cross.ev_slot_done[s], 0),
                    "cudaStreamWaitEvent(butterfly_prev_cross_done)",
                )?;
            }
        }

        // 1. Step 1 (0<->1 & 2<->3, 0.5x RS): local D2D own half + CE-DMA push other half -> pair_peer.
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
                    "cudaMemcpyAsync(butterfly_own_stage)",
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
                "cudaEventRecord(butterfly_step1_sent)",
            )?;
        }
        self.step1_gate[s][rank].publish(ep);

        // 1b. Wait for pair_peer's Step 1 push -> local lossless FP32 pair reduce.
        self.step1_gate[s][pair_peer].wait(ep);
        if let Some(rt) = rt_opt {
            cuda_check(
                (rt.stream_wait_event)(comm_stream, rk_pair.ev_step1_sent[s], 0),
                "cudaStreamWaitEvent(butterfly_step1_recv)",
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

        // 2. Step 2 (0<->2 & 1<->3, 0.5x swap+reduce): CE-DMA push own_buf -> cross_peer's recv2_buf.
        if own_bytes > 0 {
            cuda_memcpy_peer_async_checked(
                rk_cross.recv2_buf[s].as_mut_void(),
                rk_cross.device_id,
                rk.own_buf[s].as_const_void(),
                rk.device_id,
                own_bytes,
                comm_stream,
                self.is_real_cuda,
            )?;
        }
        if let Some(rt) = rt_opt {
            cuda_check(
                (rt.event_record)(rk.ev_step2_sent[s], comm_stream),
                "cudaEventRecord(butterfly_step2_sent)",
            )?;
        }
        self.step2_gate[s][rank].publish(ep);

        // 2b. Wait for cross_peer's Step 2 push -> local lossless FP32 pair reduce.
        self.step2_gate[s][cross_peer].wait(ep);
        if let Some(rt) = rt_opt {
            cuda_check(
                (rt.stream_wait_event)(comm_stream, rk_cross.ev_step2_sent[s], 0),
                "cudaStreamWaitEvent(butterfly_step2_recv)",
            )?;
        }
        call_pair_reduce_fp16(
            self.aot.as_deref(),
            rk.own_buf[s].as_mut_void(),
            rk.recv2_buf[s].as_const_void(),
            own_len,
            comm_stream,
            self.is_real_cuda,
        )?;

        // 3. Step 3 (0<->1 & 2<->3, 0.5x AG): CE-DMA push reduced own_buf -> pair_peer's ag_recv_buf,
        //    and unpack both halves into out_ptr.
        if own_bytes > 0 {
            cuda_memcpy_peer_async_checked(
                rk_pair.ag_recv_buf[s].as_mut_void(),
                rk_pair.device_id,
                rk.own_buf[s].as_const_void(),
                rk.device_id,
                own_bytes,
                comm_stream,
                self.is_real_cuda,
            )?;
        }
        if let Some(rt) = rt_opt {
            cuda_check(
                (rt.event_record)(rk.ev_step3_sent[s], comm_stream),
                "cudaEventRecord(butterfly_step3_sent)",
            )?;
        }
        self.step3_gate[s][rank].publish(ep);

        if own_bytes > 0 {
            let dst_own = (out_ptr as *mut u8).add(own_off * 2) as *mut c_void;
            if let Some(rt) = rt_opt {
                cuda_check(
                    (rt.memcpy_async)(
                        dst_own,
                        rk.own_buf[s].as_const_void(),
                        own_bytes,
                        CUDA_MEMCPY_DEVICE_TO_DEVICE,
                        comm_stream,
                    ),
                    "cudaMemcpyAsync(butterfly_out_own)",
                )?;
            } else {
                std::ptr::copy(
                    rk.own_buf[s].as_const_void() as *const u8,
                    dst_own as *mut u8,
                    own_bytes,
                );
            }
        }

        self.step3_gate[s][pair_peer].wait(ep);
        if let Some(rt) = rt_opt {
            cuda_check(
                (rt.stream_wait_event)(comm_stream, rk_pair.ev_step3_sent[s], 0),
                "cudaStreamWaitEvent(butterfly_step3_recv)",
            )?;
        }
        if other_bytes > 0 {
            let dst_other = (out_ptr as *mut u8).add(other_off * 2) as *mut c_void;
            if let Some(rt) = rt_opt {
                cuda_check(
                    (rt.memcpy_async)(
                        dst_other,
                        rk.ag_recv_buf[s].as_const_void(),
                        other_bytes,
                        CUDA_MEMCPY_DEVICE_TO_DEVICE,
                        comm_stream,
                    ),
                    "cudaMemcpyAsync(butterfly_out_other)",
                )?;
            } else {
                std::ptr::copy(
                    rk.ag_recv_buf[s].as_const_void() as *const u8,
                    dst_other as *mut u8,
                    other_bytes,
                );
            }
        }

        if let Some(rt) = rt_opt {
            cuda_check(
                (rt.event_record)(rk.ev_slot_done[s], comm_stream),
                "cudaEventRecord(butterfly_slot_done)",
            )?;
        }
        self.slot_done_gate[s][rank].publish(ep);

        Ok(DirectP2pButterflyTicket {
            rank,
            slot: s,
            epoch: ep,
            needs_wait: true,
        })
    }

    /// Fence `consume_stream` on the GPU completion event of `ticket` (zero CPU stall).
    pub fn wait_ticket(
        &self,
        ticket: DirectP2pButterflyTicket,
        consume_stream: &CudaStream,
    ) -> Result<()> {
        if !ticket.needs_wait || !self.is_real_cuda {
            return Ok(());
        }
        let rt = standalone_cudart().ok_or_else(|| Sm75Error::Cuda {
            code: -1,
            msg: "libcudart.so unavailable in DirectP2pButterflyArState::wait_ticket".to_string(),
        })?;
        let ev = self.ranks[ticket.rank].ev_slot_done[ticket.slot];
        cuda_check(
            unsafe { (rt.stream_wait_event)(consume_stream.raw(), ev, 0) },
            "cudaStreamWaitEvent(butterfly_done)",
        )
    }

    /// Execute lossless 3-step CE-DMA Butterfly AllReduce on an explicit slot (`slot = mb & 1`),
    /// tiling automatically if `num_elems > self.cap_elems`, and fence `compute_stream`.
    ///
    /// # Safety
    /// `in_ptr` and `out_ptr` must be valid for `num_elems` FP16 elements on rank's GPU.
    pub unsafe fn allreduce_fp16_slot(
        &self,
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
            let ticket =
                self.begin_allreduce_slot(rank, in_tile, out_tile, c_elems, slot, compute_stream)?;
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
        &self,
        rank: usize,
        in_ptr: *const c_void,
        out_ptr: *mut c_void,
        num_elems: usize,
        compute_stream: &CudaStream,
    ) -> Result<()> {
        if rank >= 4 {
            return Err(Sm75Error::InvalidConfig(format!(
                "DirectP2pButterflyArState rank={rank} >= 4"
            )));
        }
        if num_elems == 0 {
            return Ok(());
        }
        let mut off = 0usize;
        while off < num_elems {
            let c_elems = (num_elems - off).min(self.cap_elems);
            let seq = self.auto_slot_seq[rank].0.fetch_add(1, Ordering::Relaxed);
            let slot = (seq as usize) & (DIRECT_P2P_BUTTERFLY_SLOTS - 1);
            let in_tile = (in_ptr as *const u8).add(off * 2) as *const c_void;
            let out_tile = (out_ptr as *mut u8).add(off * 2) as *mut c_void;
            let ticket =
                self.begin_allreduce_slot(rank, in_tile, out_tile, c_elems, slot, compute_stream)?;
            self.wait_ticket(ticket, compute_stream)?;
            off += c_elems;
        }
        Ok(())
    }

    /// Lossless 4-GPU 2-step CE-DMA Butterfly `i32` AllGather (Contract `C-402`):
    /// - Step 1 (`0<->1` & `2<->3`): intra-pair `cudaMemcpyPeerAsync` + local own copy
    /// - Step 2 (`0<->2` & `1<->3`): cross-pair dual `cudaMemcpyPeerAsync` carrying both `rank`
    ///   and `rank ^ 1` shards -> local D2D unpack into `[4, shard_i32_elems]` on `out_full_i32`.
    ///
    /// Uses **ZERO DDR4**, **ZERO CPU GPU-sync**, and **ZERO NCCL** on PCIe-Switch full-mesh
    /// hosts; automatically tiles if `shard_i32_elems * 4` exceeds staging buffer capacity.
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
                "DirectP2pButterflyArState::all_gather_i32 rank={rank} >= 4"
            )));
        }
        if shard_i32_elems == 0 {
            return Ok(());
        }
        if in_shard_i32.is_null() || out_full_i32.is_null() {
            return Err(Sm75Error::InvalidConfig(
                "DirectP2pButterflyArState::all_gather_i32 null pointer".to_string(),
            ));
        }
        let total_shard_bytes = shard_i32_elems.checked_mul(4).ok_or_else(|| {
            Sm75Error::InvalidConfig(
                "DirectP2pButterflyArState::all_gather_i32 byte overflow".to_string(),
            )
        })?;
        let _ = total_shard_bytes.checked_mul(4).ok_or_else(|| {
            Sm75Error::InvalidConfig(
                "DirectP2pButterflyArState::all_gather_i32 total byte overflow".to_string(),
            )
        })?;

        let pair_peer = rank ^ 1;
        let cross_peer = rank ^ 2;
        let diag_peer = rank ^ 3;
        let rk = &self.ranks[rank];
        let rk_pair = &self.ranks[pair_peer];
        let rk_cross = &self.ranks[cross_peer];
        let rt_opt = if self.is_real_cuda {
            let rt = standalone_cudart().ok_or_else(|| Sm75Error::Cuda {
                code: -1,
                msg: "libcudart.so unavailable in DirectP2pButterflyArState::all_gather_i32"
                    .to_string(),
            })?;
            ensure_current_device(rt, rk.device_id)?;
            Some(rt)
        } else {
            None
        };

        let tile_cap_i32 = (rk.recv1_buf[0].cap_bytes / 4).max(1);
        let mut off = 0usize;
        while off < shard_i32_elems {
            let ct_i32 = (shard_i32_elems - off).min(tile_cap_i32);
            let ct_bytes = ct_i32 * 4;
            let seq = self.auto_slot_seq[rank].0.fetch_add(1, Ordering::Relaxed);
            let s = (seq as usize) & (DIRECT_P2P_BUTTERFLY_SLOTS - 1);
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

            // 0. Fence comm_stream[s] on compute_stream (compute -> ev_in_ready -> comm).
            if let Some(rt) = rt_opt {
                cuda_check(
                    (rt.event_record)(rk.ev_in_ready[s], compute_stream.raw()),
                    "cudaEventRecord(butterfly_ag_i32_in_ready)",
                )?;
                cuda_check(
                    (rt.stream_wait_event)(comm_stream, rk.ev_in_ready[s], 0),
                    "cudaStreamWaitEvent(butterfly_ag_i32_in_ready)",
                )?;
            }

            // 0b. GPU-side slot reuse gate before overwriting peer staging buffers.
            if ep > 1 {
                let prev_ep = ep - 1;
                self.slot_done_gate[s][pair_peer].wait(prev_ep);
                self.slot_done_gate[s][cross_peer].wait(prev_ep);
                if let Some(rt) = rt_opt {
                    cuda_check(
                        (rt.stream_wait_event)(comm_stream, rk_pair.ev_slot_done[s], 0),
                        "cudaStreamWaitEvent(butterfly_ag_i32_prev_pair)",
                    )?;
                    cuda_check(
                        (rt.stream_wait_event)(comm_stream, rk_cross.ev_slot_done[s], 0),
                        "cudaStreamWaitEvent(butterfly_ag_i32_prev_cross)",
                    )?;
                }
            }

            // 1. Step 1 (0<->1 & 2<->3): local own D2D + pair CE-DMA push.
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
                        "cudaMemcpyAsync(butterfly_ag_i32_own)",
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
                    "cudaEventRecord(butterfly_ag_i32_step1)",
                )?;
            }
            self.step1_gate[s][rank].publish(ep);

            self.step1_gate[s][pair_peer].wait(ep);
            if let Some(rt) = rt_opt {
                cuda_check(
                    (rt.stream_wait_event)(comm_stream, rk_pair.ev_step1_sent[s], 0),
                    "cudaStreamWaitEvent(butterfly_ag_i32_step1_recv)",
                )?;
                cuda_check(
                    (rt.memcpy_async)(
                        dst_pair,
                        rk.recv1_buf[s].as_const_void(),
                        ct_bytes,
                        CUDA_MEMCPY_DEVICE_TO_DEVICE,
                        comm_stream,
                    ),
                    "cudaMemcpyAsync(butterfly_ag_i32_pair)",
                )?;
            } else {
                std::ptr::copy(
                    rk.recv1_buf[s].as_const_void() as *const u8,
                    dst_pair as *mut u8,
                    ct_bytes,
                );
            }

            // 2. Step 2 (0<->2 & 1<->3): push both `rank` and `pair_peer` shards to `cross_peer`.
            cuda_memcpy_peer_async_checked(
                rk_cross.recv2_buf[s].as_mut_void(),
                rk_cross.device_id,
                in_tile,
                rk.device_id,
                ct_bytes,
                comm_stream,
                self.is_real_cuda,
            )?;
            cuda_memcpy_peer_async_checked(
                rk_cross.ag_recv_buf[s].as_mut_void(),
                rk_cross.device_id,
                rk.recv1_buf[s].as_const_void(),
                rk.device_id,
                ct_bytes,
                comm_stream,
                self.is_real_cuda,
            )?;
            if let Some(rt) = rt_opt {
                cuda_check(
                    (rt.event_record)(rk.ev_step2_sent[s], comm_stream),
                    "cudaEventRecord(butterfly_ag_i32_step2)",
                )?;
            }
            self.step2_gate[s][rank].publish(ep);
            self.step3_gate[s][rank].publish(ep);

            self.step2_gate[s][cross_peer].wait(ep);
            if let Some(rt) = rt_opt {
                cuda_check(
                    (rt.stream_wait_event)(comm_stream, rk_cross.ev_step2_sent[s], 0),
                    "cudaStreamWaitEvent(butterfly_ag_i32_step2_recv)",
                )?;
                cuda_check(
                    (rt.memcpy_async)(
                        dst_cross,
                        rk.recv2_buf[s].as_const_void(),
                        ct_bytes,
                        CUDA_MEMCPY_DEVICE_TO_DEVICE,
                        comm_stream,
                    ),
                    "cudaMemcpyAsync(butterfly_ag_i32_cross)",
                )?;
                cuda_check(
                    (rt.memcpy_async)(
                        dst_diag,
                        rk.ag_recv_buf[s].as_const_void(),
                        ct_bytes,
                        CUDA_MEMCPY_DEVICE_TO_DEVICE,
                        comm_stream,
                    ),
                    "cudaMemcpyAsync(butterfly_ag_i32_diag)",
                )?;
                cuda_check(
                    (rt.event_record)(rk.ev_slot_done[s], comm_stream),
                    "cudaEventRecord(butterfly_ag_i32_done)",
                )?;
                // Fence compute_stream on every tile's comm_stream[s] (slots use distinct streams).
                cuda_check(
                    (rt.stream_wait_event)(compute_stream.raw(), rk.ev_slot_done[s], 0),
                    "cudaStreamWaitEvent(butterfly_ag_i32_done)",
                )?;
            } else {
                std::ptr::copy(
                    rk.recv2_buf[s].as_const_void() as *const u8,
                    dst_cross as *mut u8,
                    ct_bytes,
                );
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
/* 2. AsyncCoarseAr2MbWorker (2-4 Coarse Chunks, 4-Slot Ring, Non-Blocking)  */
/* ------------------------------------------------------------------------- */
