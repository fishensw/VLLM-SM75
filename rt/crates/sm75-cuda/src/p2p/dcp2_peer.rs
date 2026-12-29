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

struct Dcp2PeerCeRankCuda {
    device_id: i32,
    comm_stream: *mut c_void,
    ev_in_ready: [*mut c_void; 2],
    ev_push_done: [*mut c_void; 2],
    ev_reduce_done: [*mut c_void; 2],
    peer_o_recv: [OwnedDeviceBytes; 2],
    peer_lse_recv: [OwnedDeviceBytes; 2],
    is_real_cuda: bool,
}

unsafe impl Send for Dcp2PeerCeRankCuda {}
unsafe impl Sync for Dcp2PeerCeRankCuda {}

impl Dcp2PeerCeRankCuda {
    fn create(
        runtime: &CudaRuntime,
        device_id: i32,
        o_bytes: usize,
        lse_bytes: usize,
    ) -> Result<Self> {
        let peer_o_recv = [
            OwnedDeviceBytes::allocate(runtime, device_id, o_bytes)?,
            OwnedDeviceBytes::allocate(runtime, device_id, o_bytes)?,
        ];
        let peer_lse_recv = [
            OwnedDeviceBytes::allocate(runtime, device_id, lse_bytes)?,
            OwnedDeviceBytes::allocate(runtime, device_id, lse_bytes)?,
        ];

        let Some(rt) = runtime.cudart.as_ref() else {
            return Ok(Self {
                device_id,
                comm_stream: std::ptr::null_mut(),
                ev_in_ready: [std::ptr::null_mut(); 2],
                ev_push_done: [std::ptr::null_mut(); 2],
                ev_reduce_done: [std::ptr::null_mut(); 2],
                peer_o_recv,
                peer_lse_recv,
                is_real_cuda: false,
            });
        };

        let _ = standalone_cudart();
        let prev_dev = runtime.current_device().unwrap_or(device_id);
        let mut res = Self {
            device_id,
            comm_stream: std::ptr::null_mut(),
            ev_in_ready: [std::ptr::null_mut(); 2],
            ev_push_done: [std::ptr::null_mut(); 2],
            ev_reduce_done: [std::ptr::null_mut(); 2],
            peer_o_recv,
            peer_lse_recv,
            is_real_cuda: true,
        };

        let init_res = (|| -> Result<()> {
            cuda_check(unsafe { (rt.set_device)(device_id) }, "cudaSetDevice(dcp2_ce)")?;
            cuda_check(
                unsafe {
                    (rt.stream_create_with_flags)(&mut res.comm_stream, CUDA_STREAM_NON_BLOCKING)
                },
                "cudaStreamCreateWithFlags(dcp2_ce_comm)",
            )?;
            for s in 0..2 {
                for ev_slot in [
                    &mut res.ev_in_ready[s],
                    &mut res.ev_push_done[s],
                    &mut res.ev_reduce_done[s],
                ] {
                    cuda_check(
                        unsafe {
                            (rt.event_create_with_flags)(ev_slot, CUDA_EVENT_DISABLE_TIMING)
                        },
                        "cudaEventCreateWithFlags(dcp2_ce)",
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

impl Drop for Dcp2PeerCeRankCuda {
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
        if !self.comm_stream.is_null() {
            let _ = unsafe { (rt.stream_synchronize)(self.comm_stream) };
        }
        for s in 0..2 {
            for ev_slot in [
                &mut self.ev_reduce_done[s],
                &mut self.ev_push_done[s],
                &mut self.ev_in_ready[s],
            ] {
                if !ev_slot.is_null() {
                    let _ = unsafe { (rt.event_destroy)(*ev_slot) };
                    *ev_slot = std::ptr::null_mut();
                }
            }
        }
        if !self.comm_stream.is_null() {
            let _ = unsafe { (rt.stream_destroy)(self.comm_stream) };
            self.comm_stream = std::ptr::null_mut();
        }
        let _ = unsafe { (rt.set_device)(prev_dev) };
    }
}

static DCP2_PEER_CE_REGISTRY: OnceLock<Mutex<HashMap<Vec<i32>, Arc<Dcp2PeerCeStage>>>> =
    OnceLock::new();

/// Pair-local (`rank ^ 1`) bidirectional `cudaMemcpyPeerAsync` CE-DMA DCP2 stage (Contract `C-202`):
/// - Exchanges FP16 `local_o` + `float2` LSE (`CHUNK_TOKENS = 6144`, double-buffered `[2]`).
/// - **ZERO DDR4** traffic and **ZERO CPU GPU-sync barriers** (`cudaEventRecord` +
///   `cudaStreamWaitEvent` using `CUDA_EVENT_DISABLE_TIMING` strictly ordering
///   `compute_stream -> ev_in_ready -> comm_stream -> ev_push_done -> compute_stream`).
/// - Invokes `sm75_dcp2_pair_p2p_lse_fp16_gated` on 100% local GPU buffers.
pub struct Dcp2PeerCeStage {
    device_ids: Vec<i32>,
    max_chunk_tokens: usize,
    total_dcp_heads: usize,
    head_dim: usize,
    is_real_cuda: bool,
    aot: Option<Arc<C202AotSymbols>>,
    ranks: Vec<Dcp2PeerCeRankCuda>,
    pub(super) rank_epoch: [CacheAlignedAtomicU64; 2],
    pub(super) push_gate: [[EventEpochGate; 2]; 2],
    pub(super) reduce_gate: [[EventEpochGate; 2]; 2],
}

impl std::fmt::Debug for Dcp2PeerCeStage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Dcp2PeerCeStage")
            .field("device_ids", &self.device_ids)
            .field("max_chunk_tokens", &self.max_chunk_tokens)
            .field("total_dcp_heads", &self.total_dcp_heads)
            .field("head_dim", &self.head_dim)
            .field("is_real_cuda", &self.is_real_cuda)
            .finish()
    }
}

impl Dcp2PeerCeStage {
    /// Default token chunk size (`6144` tokens -> 1 chunk for 6K MB, 2 chunks for 12K prefill).
    pub const CHUNK_TOKENS: usize = 6144;
    /// Double-buffered receive staging slots (`slot = epoch & 1`).
    pub const SLOTS: usize = 2;

    /// Obtain or initialize the process-wide shared 2-GPU [`Dcp2PeerCeStage`] with default
    /// `CHUNK_TOKENS = 6144`.
    pub fn get_or_init_for_group(
        runtime: &CudaRuntime,
        dcp_device_ids: &[i32],
        total_dcp_heads: usize,
        head_dim: usize,
    ) -> Result<Arc<Self>> {
        Self::get_or_init_with_chunk_tokens(
            runtime,
            dcp_device_ids,
            total_dcp_heads,
            head_dim,
            Self::CHUNK_TOKENS,
        )
    }

    /// Obtain or initialize [`Dcp2PeerCeStage`] with an explicit `max_chunk_tokens` capacity.
    pub fn get_or_init_with_chunk_tokens(
        runtime: &CudaRuntime,
        dcp_device_ids: &[i32],
        total_dcp_heads: usize,
        head_dim: usize,
        max_chunk_tokens: usize,
    ) -> Result<Arc<Self>> {
        if dcp_device_ids.len() != 2 {
            return Err(Sm75Error::InvalidConfig(format!(
                "Dcp2PeerCeStage requires dcp_size == 2, got {}",
                dcp_device_ids.len()
            )));
        }
        if total_dcp_heads == 0 || (total_dcp_heads & 1) != 0 || head_dim == 0 || max_chunk_tokens == 0
        {
            return Err(Sm75Error::InvalidConfig(format!(
                "Dcp2PeerCeStage invalid dims: total_dcp_heads={total_dcp_heads}, head_dim={head_dim}, max_chunk_tokens={max_chunk_tokens}"
            )));
        }
        let is_real_cuda = !runtime.is_mock();
        let key = dcp_device_ids.to_vec();
        let registry = DCP2_PEER_CE_REGISTRY.get_or_init(|| Mutex::new(HashMap::new()));
        let mut guard = registry.lock();
        if let Some(existing) = guard.get(&key) {
            if existing.max_chunk_tokens >= max_chunk_tokens
                && existing.total_dcp_heads == total_dcp_heads
                && existing.head_dim == head_dim
                && existing.is_real_cuda == is_real_cuda
            {
                return Ok(Arc::clone(existing));
            }
        }

        let aot = if is_real_cuda {
            if !has_cuda_memcpy_peer_async() {
                return Err(Sm75Error::Cuda {
                    code: -1,
                    msg: "Dcp2PeerCeStage requires cudaMemcpyPeerAsync".to_string(),
                });
            }
            let syms = get_or_load_c202_aot_symbols().ok_or_else(|| Sm75Error::Cuda {
                code: -2,
                msg: "Dcp2PeerCeStage requires C-202 AOT symbol sm75_dcp2_pair_p2p_lse_fp16_gated"
                    .to_string(),
            })?;
            let rt = runtime.cudart.as_ref().ok_or_else(|| Sm75Error::Cuda {
                code: -1,
                msg: "Dcp2PeerCeStage missing CudartApi".to_string(),
            })?;
            unsafe {
                enable_peer_access_pair(rt, dcp_device_ids[0], dcp_device_ids[1])?;
                enable_peer_access_pair(rt, dcp_device_ids[1], dcp_device_ids[0])?;
            }
            Some(syms)
        } else {
            None
        };

        let o_bytes = max_chunk_tokens
            .checked_mul(total_dcp_heads)
            .and_then(|v| v.checked_mul(head_dim))
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(|| Sm75Error::InvalidConfig("Dcp2PeerCeStage o_bytes overflow".into()))?;
        let lse_bytes = max_chunk_tokens
            .checked_mul(total_dcp_heads)
            .and_then(|v| v.checked_mul(8))
            .ok_or_else(|| Sm75Error::InvalidConfig("Dcp2PeerCeStage lse_bytes overflow".into()))?;

        let mut ranks = Vec::with_capacity(2);
        for &dev in dcp_device_ids {
            ranks.push(Dcp2PeerCeRankCuda::create(runtime, dev, o_bytes, lse_bytes)?);
        }

        let state = Arc::new(Self {
            device_ids: key.clone(),
            max_chunk_tokens,
            total_dcp_heads,
            head_dim,
            is_real_cuda,
            aot,
            ranks,
            rank_epoch: [CacheAlignedAtomicU64::new(0), CacheAlignedAtomicU64::new(0)],
            push_gate: std::array::from_fn(|_| std::array::from_fn(|_| EventEpochGate::new())),
            reduce_gate: std::array::from_fn(|_| std::array::from_fn(|_| EventEpochGate::new())),
        });
        guard.insert(key, Arc::clone(&state));
        Ok(state)
    }

    #[inline]
    pub fn device_ids(&self) -> &[i32] {
        &self.device_ids
    }

    #[inline]
    pub fn max_chunk_tokens(&self) -> usize {
        self.max_chunk_tokens
    }

    #[inline]
    pub fn total_dcp_heads(&self) -> usize {
        self.total_dcp_heads
    }

    #[inline]
    pub fn head_dim(&self) -> usize {
        self.head_dim
    }

    /// Execute lossless pair-local CE-DMA DCP2 exchange + FP32 LSE merge + optional fused
    /// `sigmoid(gate)` (`sm75_dcp2_pair_p2p_lse_fp16_gated`).
    ///
    /// - `local_o_fp16`: FP16 `[num_queries, total_dcp_heads, head_dim]`
    /// - `local_lse_f32_2`: FP32 `[num_queries, total_dcp_heads, 2]` (`{max_log2, sum}`)
    /// - `gate_fp16`: optional FP16 `[num_queries, total_dcp_heads / 2, head_dim]` (NULL -> ungated)
    /// - `out_fp16`: FP16 `[num_queries, total_dcp_heads / 2, head_dim]`
    ///
    /// # Safety
    /// All non-null device pointers must be valid for `num_queries` rows on `dcp_rank`'s GPU.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn reduce_fp16_gated(
        &self,
        dcp_rank: usize,
        local_o_fp16: *const c_void,
        local_lse_f32_2: *const f32,
        gate_fp16: *const c_void,
        out_fp16: *mut c_void,
        num_queries: usize,
        compute_stream: &CudaStream,
    ) -> Result<()> {
        if dcp_rank >= 2 {
            return Err(Sm75Error::InvalidConfig(format!(
                "Dcp2PeerCeStage::reduce_fp16_gated dcp_rank={dcp_rank} >= 2"
            )));
        }
        if num_queries == 0 {
            return Ok(());
        }
        let peer = dcp_rank ^ 1;
        let q_h = self.total_dcp_heads / 2;
        let rk = &self.ranks[dcp_rank];
        let rk_peer = &self.ranks[peer];
        let rt_opt = if self.is_real_cuda {
            let rt = standalone_cudart().ok_or_else(|| Sm75Error::Cuda {
                code: -1,
                msg: "libcudart.so unavailable in Dcp2PeerCeStage::reduce_fp16_gated".to_string(),
            })?;
            ensure_current_device(rt, rk.device_id)?;
            Some(rt)
        } else {
            None
        };

        let mut off = 0usize;
        let mut last_slot: Option<usize> = None;
        while off < num_queries {
            let ct = (num_queries - off).min(self.max_chunk_tokens);
            let ep = self.rank_epoch[dcp_rank].0.fetch_add(1, Ordering::Relaxed) + 1;
            let s = (ep as usize) & 1;
            let slot_ep = (ep + 1) / 2;

            let o_row_bytes = self.total_dcp_heads * self.head_dim * 2;
            let lse_row_elems = self.total_dcp_heads * 2;
            let out_row_bytes = q_h * self.head_dim * 2;
            let o_bytes = ct * o_row_bytes;
            let lse_bytes = ct * lse_row_elems * 4;

            let o_chunk = (local_o_fp16 as *const u8).add(off * o_row_bytes) as *const c_void;
            let lse_chunk = local_lse_f32_2.add(off * lse_row_elems);
            let gate_chunk = if gate_fp16.is_null() {
                std::ptr::null()
            } else {
                (gate_fp16 as *const u8).add(off * out_row_bytes) as *const c_void
            };
            let out_chunk = (out_fp16 as *mut u8).add(off * out_row_bytes) as *mut c_void;

            // 1. Strict ordering: compute_stream -> ev_in_ready -> comm_stream.
            if let Some(rt) = rt_opt {
                cuda_check(
                    (rt.event_record)(rk.ev_in_ready[s], compute_stream.raw()),
                    "cudaEventRecord(dcp2_ce_in_ready)",
                )?;
                cuda_check(
                    (rt.stream_wait_event)(rk.comm_stream, rk.ev_in_ready[s], 0),
                    "cudaStreamWaitEvent(dcp2_ce_in_ready)",
                )?;
            }

            // 2. Slot reuse fence: wait on GPU for peer's prior reduce on slot `s` before overwriting peer's recv buffers.
            if slot_ep > 1 {
                let prev_slot_ep = slot_ep - 1;
                self.reduce_gate[s][peer].wait(prev_slot_ep);
                if let Some(rt) = rt_opt {
                    cuda_check(
                        (rt.stream_wait_event)(rk.comm_stream, rk_peer.ev_reduce_done[s], 0),
                        "cudaStreamWaitEvent(dcp2_ce_prev_reduce)",
                    )?;
                }
            }

            // 3. Bidirectional pair-local CE-DMA push directly into peer's local staging buffers (0 DDR4!).
            cuda_memcpy_peer_async_checked(
                rk_peer.peer_o_recv[s].as_mut_void(),
                rk_peer.device_id,
                o_chunk,
                rk.device_id,
                o_bytes,
                rk.comm_stream,
                self.is_real_cuda,
            )?;
            cuda_memcpy_peer_async_checked(
                rk_peer.peer_lse_recv[s].as_mut_void(),
                rk_peer.device_id,
                lse_chunk as *const c_void,
                rk.device_id,
                lse_bytes,
                rk.comm_stream,
                self.is_real_cuda,
            )?;
            if let Some(rt) = rt_opt {
                cuda_check(
                    (rt.event_record)(rk.ev_push_done[s], rk.comm_stream),
                    "cudaEventRecord(dcp2_ce_push_done)",
                )?;
            }
            self.push_gate[s][dcp_rank].publish(slot_ep);

            // 4. Fence compute_stream on peer's CE-DMA arrival (`peer comm -> ev_push_done -> compute`).
            self.push_gate[s][peer].wait(slot_ep);
            if let Some(rt) = rt_opt {
                cuda_check(
                    (rt.stream_wait_event)(compute_stream.raw(), rk_peer.ev_push_done[s], 0),
                    "cudaStreamWaitEvent(dcp2_ce_peer_push_done)",
                )?;
            }

            // 5. Launch sm75_dcp2_pair_p2p_lse_fp16_gated on 100% local GPU buffers.
            call_dcp2_pair_p2p_lse_fp16_gated(
                self.aot.as_deref(),
                o_chunk,
                lse_chunk,
                rk.peer_o_recv[s].as_const_void(),
                rk.peer_lse_recv[s].as_const_void() as *const f32,
                gate_chunk,
                out_chunk,
                ct,
                self.total_dcp_heads,
                self.head_dim,
                dcp_rank * q_h,
                q_h,
                compute_stream.raw(),
                self.is_real_cuda,
            )?;

            // 6. Record ev_reduce_done on compute_stream so peer can safely reuse slot `s`.
            if let Some(rt) = rt_opt {
                cuda_check(
                    (rt.event_record)(rk.ev_reduce_done[s], compute_stream.raw()),
                    "cudaEventRecord(dcp2_ce_reduce_done)",
                )?;
            }
            self.reduce_gate[s][dcp_rank].publish(slot_ep);

            last_slot = Some(s);
            off += ct;
        }

        // Fence compute_stream on our own final outbound CE-DMA push so subsequent kernels / arena
        // restores cannot overwrite `local_o_fp16` / `local_lse_f32_2` while `comm_stream` reads them.
        if let (Some(ls), Some(rt)) = (last_slot, rt_opt) {
            cuda_check(
                (rt.stream_wait_event)(compute_stream.raw(), rk.ev_push_done[ls], 0),
                "cudaStreamWaitEvent(dcp2_ce_self_push_done)",
            )?;
        }
        Ok(())
    }

    /// Return `true` when pair-local CE-DMA [`Dcp2PeerCeStage`] (both `allgather_q_fp16` and
    /// `reduce_fp16_gated`) should be enabled for `dcp == 2`.
    #[inline]
    pub fn should_enable(
        dcp: usize,
        intra_pix_p2p: bool,
        all_pairs_p2p: bool,
        is_mock: bool,
    ) -> bool {
        dcp == 2
            && (intra_pix_p2p || all_pairs_p2p)
            && (is_mock
                || (has_cuda_memcpy_peer_async()
                    && has_cuda_memcpy_2d_async()
                    && has_c202_aot_symbols()))
    }

    /// Return `true` when this stage can execute [`Self::allgather_q_fp16`] without falling back.
    #[inline]
    pub fn can_allgather_q_fp16(&self) -> bool {
        !self.is_real_cuda || (has_cuda_memcpy_peer_async() && has_cuda_memcpy_2d_async())
    }

    /// Execute lossless pair-local CE-DMA DCP2 Q-head AllGather (Contract `C-402`):
    /// exchanges FP16 Q tensors between the 2 DCP peer ranks (`dcp_rank 0 <-> 1`) using
    /// **1-shot `cudaMemcpyPeerAsync`** on the dedicated `comm_stream` (safely looping/chunking
    /// across double-buffered slots when `num_tokens > self.max_chunk_tokens`), then packs
    /// local + peer slices into `out_packed_q_dev` via local GPU `cudaMemcpy2DAsync` D2D
    /// (0 SM UVA, 0 host DDR4, zero blocking CPU GPU-sync, zero extra VRAM).
    ///
    /// Exact byte layout (100% identical to `sm75_p2p_allgather_fp16` and
    /// `HostPinnedDcpState::allgather_q_fp16`, directly consumed by `qsa_flash_bq4` /
    /// `qsa_flash_bq2` / `fa2_d256_paged_prefill_lse_fp16`):
    /// - `local_q_fp16`: FP16 `[num_tokens, total_dcp_heads / 2, head_dim]`
    /// - `out_packed_q_dev`: FP16 `[num_tokens, total_dcp_heads, head_dim]` (row-interleaved per
    ///   token: for each token `t`, heads `0..q_h` hold `dcp_rank 0`'s Q and heads `q_h..2*q_h`
    ///   hold `dcp_rank 1`'s Q, where `q_h = self.total_dcp_heads / 2`).
    ///
    /// # Safety
    /// `local_q_fp16` and `out_packed_q_dev` must be valid non-overlapping device pointers for
    /// `num_tokens` rows on `dcp_rank`'s GPU.
    pub unsafe fn allgather_q_fp16(
        &self,
        dcp_rank: usize,
        local_q_fp16: *const c_void,
        out_packed_q_dev: *mut c_void,
        num_tokens: usize,
        compute_stream: &CudaStream,
    ) -> Result<()> {
        if dcp_rank >= 2 {
            return Err(Sm75Error::InvalidConfig(format!(
                "Dcp2PeerCeStage::allgather_q_fp16 dcp_rank={dcp_rank} >= 2"
            )));
        }
        if num_tokens == 0 {
            return Ok(());
        }
        if local_q_fp16.is_null() || out_packed_q_dev.is_null() {
            return Err(Sm75Error::InvalidConfig(
                "Dcp2PeerCeStage::allgather_q_fp16 null pointer".to_string(),
            ));
        }
        if (local_q_fp16 as usize) == (out_packed_q_dev as usize) {
            return Err(Sm75Error::InvalidConfig(
                "Dcp2PeerCeStage::allgather_q_fp16 local_q_fp16 and out_packed_q_dev must not alias"
                    .to_string(),
            ));
        }

        let peer = dcp_rank ^ 1;
        let q_h = self.total_dcp_heads / 2;
        let local_row_bytes = q_h * self.head_dim * 2;
        let all_row_bytes = self.total_dcp_heads * self.head_dim * 2;
        let rk = &self.ranks[dcp_rank];
        let rk_peer = &self.ranks[peer];
        let rt_opt = if self.is_real_cuda {
            let rt = standalone_cudart().ok_or_else(|| Sm75Error::Cuda {
                code: -1,
                msg: "libcudart.so unavailable in Dcp2PeerCeStage::allgather_q_fp16".to_string(),
            })?;
            if !has_cuda_memcpy_2d_async() {
                return Err(Sm75Error::Cuda {
                    code: -1,
                    msg: "cudaMemcpy2DAsync unavailable in Dcp2PeerCeStage::allgather_q_fp16"
                        .to_string(),
                });
            }
            ensure_current_device(rt, rk.device_id)?;
            Some(rt)
        } else {
            None
        };

        let mut off = 0usize;
        let mut last_slot: Option<usize> = None;
        while off < num_tokens {
            let ct = (num_tokens - off).min(self.max_chunk_tokens);
            let ep = self.rank_epoch[dcp_rank].0.fetch_add(1, Ordering::Relaxed) + 1;
            let s = (ep as usize) & 1;
            let slot_ep = (ep + 1) / 2;
            let q_bytes = ct * local_row_bytes;

            let q_chunk = (local_q_fp16 as *const u8).add(off * local_row_bytes) as *const c_void;
            let out_chunk = (out_packed_q_dev as *mut u8).add(off * all_row_bytes);
            let out_local = out_chunk.add(dcp_rank * local_row_bytes) as *mut c_void;
            let out_peer = out_chunk.add(peer * local_row_bytes) as *mut c_void;

            // 1. Strict ordering: compute_stream -> ev_in_ready -> comm_stream
            //    (guarantees producer finished Q projection on compute_stream before CE-DMA reads).
            if let Some(rt) = rt_opt {
                cuda_check(
                    (rt.event_record)(rk.ev_in_ready[s], compute_stream.raw()),
                    "cudaEventRecord(dcp2_ce_q_in_ready)",
                )?;
                cuda_check(
                    (rt.stream_wait_event)(rk.comm_stream, rk.ev_in_ready[s], 0),
                    "cudaStreamWaitEvent(dcp2_ce_q_in_ready)",
                )?;
            }

            // 2. Slot reuse fence: wait on GPU for peer's prior consumer (allgather_q or reduce)
            //    on slot `s` before overwriting peer's `peer_o_recv[s]` staging buffer.
            if slot_ep > 1 {
                let prev_slot_ep = slot_ep - 1;
                self.reduce_gate[s][peer].wait(prev_slot_ep);
                if let Some(rt) = rt_opt {
                    cuda_check(
                        (rt.stream_wait_event)(rk.comm_stream, rk_peer.ev_reduce_done[s], 0),
                        "cudaStreamWaitEvent(dcp2_ce_q_prev_consume)",
                    )?;
                }
            }

            // 3. 1-shot pair-local CE-DMA push directly into peer's local `peer_o_recv[s]`
            //    (capacity `max_chunk_tokens * total_dcp_heads * head_dim * 2` == 2x `q_bytes`,
            //    0 SM UVA, 0 DDR4, 0 extra VRAM).
            cuda_memcpy_peer_async_checked(
                rk_peer.peer_o_recv[s].as_mut_void(),
                rk_peer.device_id,
                q_chunk,
                rk.device_id,
                q_bytes,
                rk.comm_stream,
                self.is_real_cuda,
            )?;
            if let Some(rt) = rt_opt {
                cuda_check(
                    (rt.event_record)(rk.ev_push_done[s], rk.comm_stream),
                    "cudaEventRecord(dcp2_ce_q_push_done)",
                )?;
            }
            self.push_gate[s][dcp_rank].publish(slot_ep);

            // 4. Overlapped with PCIe CE-DMA: pack local Q slice into `out_packed_q_dev`
            //    at row-interleaved offset `dcp_rank * local_row_bytes` (local GDDR6 D2D only).
            cuda_memcpy_2d_d2d_async_checked(
                out_local,
                all_row_bytes,
                q_chunk,
                local_row_bytes,
                local_row_bytes,
                ct,
                compute_stream.raw(),
                self.is_real_cuda,
            )?;

            // 5. Fence compute_stream on peer's CE-DMA arrival (`peer comm -> ev_push_done -> compute`).
            self.push_gate[s][peer].wait(slot_ep);
            if let Some(rt) = rt_opt {
                cuda_check(
                    (rt.stream_wait_event)(compute_stream.raw(), rk_peer.ev_push_done[s], 0),
                    "cudaStreamWaitEvent(dcp2_ce_q_peer_push_done)",
                )?;
            }

            // 6. Pack peer's arrived Q slice from local `peer_o_recv[s]` into `out_packed_q_dev`
            //    at row-interleaved offset `peer * local_row_bytes` (local GDDR6 D2D only).
            cuda_memcpy_2d_d2d_async_checked(
                out_peer,
                all_row_bytes,
                rk.peer_o_recv[s].as_const_void(),
                local_row_bytes,
                local_row_bytes,
                ct,
                compute_stream.raw(),
                self.is_real_cuda,
            )?;

            // 7. Record ev_reduce_done on compute_stream so peer can safely reuse slot `s`
            //    on a subsequent chunk or the following `reduce_fp16_gated` call.
            if let Some(rt) = rt_opt {
                cuda_check(
                    (rt.event_record)(rk.ev_reduce_done[s], compute_stream.raw()),
                    "cudaEventRecord(dcp2_ce_q_consume_done)",
                )?;
            }
            self.reduce_gate[s][dcp_rank].publish(slot_ep);

            last_slot = Some(s);
            off += ct;
        }

        // Fence compute_stream on our own final outbound CE-DMA push so subsequent kernels / arena
        // restores cannot overwrite `local_q_fp16` while `comm_stream` is still reading it.
        if let (Some(ls), Some(rt)) = (last_slot, rt_opt) {
            cuda_check(
                (rt.stream_wait_event)(compute_stream.raw(), rk.ev_push_done[ls], 0),
                "cudaStreamWaitEvent(dcp2_ce_q_self_push_done)",
            )?;
        }
        Ok(())
    }
}

/* ------------------------------------------------------------------------- */
/* 5. Startup 10 ms Empirical Bandwidth Auto-Router (`probe_best_prefill_ar`)*/
/* ------------------------------------------------------------------------- */

