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

static HOST_PINNED_DCP_REGISTRY: OnceLock<Mutex<HashMap<Vec<i32>, Arc<HostPinnedDcpState>>>> =
    OnceLock::new();

/// Pipelined Pinned-RAM Copy-Engine DCP Q-AllGather & FP32 LSE-Reduce for Prefill on non-PCIe-Switch
/// hosts (eliminates 1.2 GB/s cross-RC SM UVA `__ldcg` stalls on GPU 2<->3 `NODE` pairs while
/// keeping Decode CUDA Graphs 100% untouched on existing in-graph UVA kernels).
pub struct HostPinnedDcpState {
    device_ids: Vec<i32>,
    dcp_size: usize,
    cap_tokens: usize,
    heads_per_rank: usize,
    head_dim: usize,
    is_real_cuda: bool,
    host_q_in: [Vec<PortablePinnedBytes>; HOST_PINNED_DCP_SLOTS],
    host_q_out: [PortablePinnedBytes; HOST_PINNED_DCP_SLOTS],
    host_po_in: [Vec<PortablePinnedBytes>; HOST_PINNED_DCP_SLOTS],
    host_lse_in: [Vec<PortablePinnedBytes>; HOST_PINNED_DCP_SLOTS],
    host_merged_out: [Vec<PortablePinnedBytes>; HOST_PINNED_DCP_SLOTS],
    ranks: Vec<HostPinnedRankCuda<HOST_PINNED_DCP_CHUNKS, HOST_PINNED_DCP_SLOTS>>,
    rank_epoch: [CacheAlignedAtomicU64; MAX_P2P_PEERS],
    d2h_ready: Box<
        [[[CacheAlignedAtomicU64; MAX_P2P_PEERS]; HOST_PINNED_DCP_CHUNKS]; HOST_PINNED_DCP_SLOTS],
    >,
    stage_ready: Box<
        [[[CacheAlignedAtomicU64; MAX_P2P_PEERS]; HOST_PINNED_DCP_CHUNKS]; HOST_PINNED_DCP_SLOTS],
    >,
}

impl HostPinnedDcpState {
    pub fn get_or_init_for_group(
        runtime: &CudaRuntime,
        device_ids: &[i32],
        cap_tokens: usize,
        heads_per_rank: usize,
        head_dim: usize,
    ) -> Result<Arc<Self>> {
        let dcp = device_ids.len();
        if !matches!(dcp, 2 | 4) {
            return Err(Sm75Error::InvalidConfig(format!(
                "HostPinnedDcpState requires dcp_size in {{2, 4}}, got {dcp}"
            )));
        }
        let tile_toks = cap_tokens.clamp(256, 1024);
        let key = device_ids.to_vec();
        let registry = HOST_PINNED_DCP_REGISTRY.get_or_init(|| Mutex::new(HashMap::new()));
        let mut guard = registry.lock();
        if let Some(existing) = guard.get(&key) {
            if existing.cap_tokens >= tile_toks
                && existing.heads_per_rank == heads_per_rank
                && existing.head_dim == head_dim
                && existing.is_real_cuda == !runtime.is_mock()
            {
                return Ok(Arc::clone(existing));
            }
        }

        let total_heads = dcp * heads_per_rank;
        let q_in_bytes = tile_toks * heads_per_rank * head_dim * 2;
        let q_out_bytes = tile_toks * total_heads * head_dim * 2;
        let po_in_bytes = tile_toks * total_heads * head_dim * 4;
        let lse_in_bytes = tile_toks * total_heads * 4;
        let merged_out_bytes = tile_toks * heads_per_rank * head_dim * 4;

        let mut q_in_0 = Vec::with_capacity(dcp);
        let mut q_in_1 = Vec::with_capacity(dcp);
        let mut po_in_0 = Vec::with_capacity(dcp);
        let mut po_in_1 = Vec::with_capacity(dcp);
        let mut lse_in_0 = Vec::with_capacity(dcp);
        let mut lse_in_1 = Vec::with_capacity(dcp);
        let mut m_out_0 = Vec::with_capacity(dcp);
        let mut m_out_1 = Vec::with_capacity(dcp);
        for _ in 0..dcp {
            q_in_0.push(PortablePinnedBytes::allocate(runtime, q_in_bytes)?);
            q_in_1.push(PortablePinnedBytes::allocate(runtime, q_in_bytes)?);
            po_in_0.push(PortablePinnedBytes::allocate(runtime, po_in_bytes)?);
            po_in_1.push(PortablePinnedBytes::allocate(runtime, po_in_bytes)?);
            lse_in_0.push(PortablePinnedBytes::allocate(runtime, lse_in_bytes)?);
            lse_in_1.push(PortablePinnedBytes::allocate(runtime, lse_in_bytes)?);
            m_out_0.push(PortablePinnedBytes::allocate(runtime, merged_out_bytes)?);
            m_out_1.push(PortablePinnedBytes::allocate(runtime, merged_out_bytes)?);
        }
        let host_q_out = [
            PortablePinnedBytes::allocate(runtime, q_out_bytes)?,
            PortablePinnedBytes::allocate(runtime, q_out_bytes)?,
        ];
        let mut ranks = Vec::with_capacity(dcp);
        for &dev in device_ids {
            ranks.push(HostPinnedRankCuda::create(runtime, dev)?);
        }

        let d2h_ready: Box<
            [[[CacheAlignedAtomicU64; MAX_P2P_PEERS]; HOST_PINNED_DCP_CHUNKS]; HOST_PINNED_DCP_SLOTS],
        > = Box::new(std::array::from_fn(|_| {
            std::array::from_fn(|_| std::array::from_fn(|_| CacheAlignedAtomicU64::new(0)))
        }));
        let stage_ready: Box<
            [[[CacheAlignedAtomicU64; MAX_P2P_PEERS]; HOST_PINNED_DCP_CHUNKS]; HOST_PINNED_DCP_SLOTS],
        > = Box::new(std::array::from_fn(|_| {
            std::array::from_fn(|_| std::array::from_fn(|_| CacheAlignedAtomicU64::new(0)))
        }));
        let rank_epoch: [CacheAlignedAtomicU64; MAX_P2P_PEERS] =
            std::array::from_fn(|_| CacheAlignedAtomicU64::new(0));

        let state = Arc::new(Self {
            device_ids: key.clone(),
            dcp_size: dcp,
            cap_tokens: tile_toks,
            heads_per_rank,
            head_dim,
            is_real_cuda: !runtime.is_mock(),
            host_q_in: [q_in_0, q_in_1],
            host_q_out,
            host_po_in: [po_in_0, po_in_1],
            host_lse_in: [lse_in_0, lse_in_1],
            host_merged_out: [m_out_0, m_out_1],
            ranks,
            rank_epoch,
            d2h_ready,
            stage_ready,
        });
        guard.insert(key, Arc::clone(&state));
        Ok(state)
    }

    #[inline]
    pub fn dcp_size(&self) -> usize {
        self.dcp_size
    }

    #[inline]
    pub fn device_ids(&self) -> &[i32] {
        &self.device_ids
    }

    /// Pipelined Host-Pinned Q-head AllGather: `[T, q_h * head_dim]` -> `[T, dcp * q_h * head_dim]`
    /// (row-interleaved per token, 100% layout-identical to `sm75_p2p_allgather_fp16`).
    ///
    /// # Safety
    /// `q_local` and `q_all_out` must be valid GPU pointers for `num_tokens` rows.
    pub unsafe fn allgather_q_fp16(
        &self,
        dcp_rank: usize,
        q_local: *const c_void,
        q_all_out: *mut c_void,
        num_tokens: usize,
        local_row_elems: usize,
        compute_stream: &CudaStream,
    ) -> Result<()> {
        if num_tokens == 0 {
            return Ok(());
        }
        if dcp_rank >= self.dcp_size || local_row_elems != self.heads_per_rank * self.head_dim {
            return Err(Sm75Error::InvalidConfig(format!(
                "HostPinnedDcpState::allgather_q_fp16 invalid args (dcp_rank={dcp_rank}, local_row_elems={local_row_elems})"
            )));
        }
        let dcp = self.dcp_size;
        let local_row_bytes = local_row_elems * 2;
        let all_row_bytes = dcp * local_row_bytes;
        let rt_opt = if self.is_real_cuda {
            Some(standalone_cudart().ok_or_else(|| Sm75Error::Cuda {
                code: -1,
                msg: "libcudart.so unavailable in HostPinnedDcpState::allgather_q_fp16".to_string(),
            })?)
        } else {
            None
        };
        let rk = &self.ranks[dcp_rank];

        let mut tok_off = 0usize;
        while tok_off < num_tokens {
            let ct = (num_tokens - tok_off).min(self.cap_tokens);
            let epoch = self.rank_epoch[dcp_rank].0.fetch_add(1, Ordering::Relaxed) + 1;
            let slot = (epoch as usize) & 1;
            let num_chunks = if ct < 64 {
                1
            } else {
                (ct.div_ceil(64)).clamp(1, HOST_PINNED_DCP_CHUNKS)
            };

            let q_in_base = self.host_q_in[slot][dcp_rank].as_mut_void();
            let q_out_base = self.host_q_out[slot].as_mut_void();
            let tile_in_gpu = (q_local as *const u8).add(tok_off * local_row_bytes) as *const c_void;
            let tile_out_gpu = (q_all_out as *mut u8).add(tok_off * all_row_bytes) as *mut c_void;

            if let Some(rt) = rt_opt {
                if epoch > HOST_PINNED_DCP_SLOTS as u64 {
                    fast_event_sync(
                        rt,
                        rk.ev_done[slot],
                        "cudaEventSynchronize(dcp_q_prev_done)",
                    )?;
                }
                cuda_check(
                    (rt.event_record)(rk.ev_ready, compute_stream.raw()),
                    "cudaEventRecord(dcp_q_ready)",
                )?;
                cuda_check(
                    (rt.stream_wait_event)(rk.stream_d2h, rk.ev_ready, 0),
                    "cudaStreamWaitEvent(dcp_q_d2h)",
                )?;
                for c in 0..num_chunks {
                    let (ts, te) = compute_aligned_chunk_bounds(ct, num_chunks, c, 1);
                    let bytes = (te - ts) * local_row_bytes;
                    if bytes > 0 {
                        cuda_check(
                            (rt.memcpy_async)(
                                (q_in_base as *mut u8).add(ts * local_row_bytes) as *mut c_void,
                                (tile_in_gpu as *const u8).add(ts * local_row_bytes) as *const c_void,
                                bytes,
                                CUDA_MEMCPY_DEVICE_TO_HOST,
                                rk.stream_d2h,
                            ),
                            "cudaMemcpyAsync(dcp_q_d2h)",
                        )?;
                    }
                    cuda_check(
                        (rt.event_record)(rk.ev_d2h[slot][c], rk.stream_d2h),
                        "cudaEventRecord(dcp_q_d2h_chunk)",
                    )?;
                }
            } else {
                std::ptr::copy_nonoverlapping(
                    tile_in_gpu as *const u8,
                    q_in_base as *mut u8,
                    ct * local_row_bytes,
                );
            }

            for c in 0..num_chunks {
                let (ts, te) = compute_aligned_chunk_bounds(ct, num_chunks, c, 1);
                let clen = te - ts;
                if let Some(rt) = rt_opt {
                    fast_event_sync(
                        rt,
                        rk.ev_d2h[slot][c],
                        "cudaEventSynchronize(dcp_q_d2h_chunk)",
                    )?;
                }
                self.d2h_ready[slot][c][dcp_rank]
                    .0
                    .store(epoch, Ordering::Release);
                for peer in 0..dcp {
                    while self.d2h_ready[slot][c][peer].0.load(Ordering::Acquire) < epoch {
                        std::hint::spin_loop();
                    }
                }

                // Parallel interleave: each DCP rank packs its own 1/dcp tokens into `host_q_out`.
                let (rel_s, rel_e) = compute_aligned_chunk_bounds(clen, dcp, dcp_rank, 1);
                for t in (ts + rel_s)..(ts + rel_e) {
                    let dst_tok = (q_out_base as *mut u8).add(t * all_row_bytes);
                    for r in 0..dcp {
                        let src_tok =
                            (self.host_q_in[slot][r].as_const_void() as *const u8)
                                .add(t * local_row_bytes);
                        std::ptr::copy_nonoverlapping(
                            src_tok,
                            dst_tok.add(r * local_row_bytes),
                            local_row_bytes,
                        );
                    }
                }

                self.stage_ready[slot][c][dcp_rank]
                    .0
                    .store(epoch, Ordering::Release);
                for peer in 0..dcp {
                    while self.stage_ready[slot][c][peer].0.load(Ordering::Acquire) < epoch {
                        std::hint::spin_loop();
                    }
                }

                let out_bytes = clen * all_row_bytes;
                if out_bytes > 0 {
                    let src = (q_out_base as *const u8).add(ts * all_row_bytes) as *const c_void;
                    let dst = (tile_out_gpu as *mut u8).add(ts * all_row_bytes) as *mut c_void;
                    if let Some(rt) = rt_opt {
                        cuda_check(
                            (rt.memcpy_async)(
                                dst,
                                src,
                                out_bytes,
                                CUDA_MEMCPY_HOST_TO_DEVICE,
                                rk.stream_h2d,
                            ),
                            "cudaMemcpyAsync(dcp_q_h2d)",
                        )?;
                    } else {
                        std::ptr::copy_nonoverlapping(src as *const u8, dst as *mut u8, out_bytes);
                    }
                }
            }

            if let Some(rt) = rt_opt {
                cuda_check(
                    (rt.event_record)(rk.ev_done[slot], rk.stream_h2d),
                    "cudaEventRecord(dcp_q_done)",
                )?;
                cuda_check(
                    (rt.stream_wait_event)(compute_stream.raw(), rk.ev_done[slot], 0),
                    "cudaStreamWaitEvent(dcp_q_done)",
                )?;
            }
            tok_off += ct;
        }
        Ok(())
    }

    /// Pipelined Host-Pinned FP32 LSE-Reduce across `dcp` ranks (exact bit-compatible LSE math
    /// with `sm75_dcp_direct_a2a_lse_reduce_gated_fp16`, supporting both log2 and natural-log LSE).
    ///
    /// - `partial_out`: GPU FP32 `[num_tokens, dcp * heads_per_rank, head_dim]`
    /// - `partial_lse`: GPU FP32 `[num_tokens, dcp * heads_per_rank]`
    /// - `merged_out`: GPU FP32 `[num_tokens, heads_per_rank, head_dim]` (owned by `dcp_rank`)
    ///
    /// # Safety
    /// All GPU pointers must be valid for `num_tokens` rows on `dcp_rank`'s GPU.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn lse_reduce_f32(
        &self,
        dcp_rank: usize,
        partial_out: *const f32,
        partial_lse: *const f32,
        merged_out: *mut f32,
        num_tokens: usize,
        heads_per_rank: usize,
        head_dim: usize,
        is_lse_base_on_e: bool,
        compute_stream: &CudaStream,
    ) -> Result<()> {
        if num_tokens == 0 {
            return Ok(());
        }
        if dcp_rank >= self.dcp_size
            || heads_per_rank != self.heads_per_rank
            || head_dim != self.head_dim
        {
            return Err(Sm75Error::InvalidConfig(format!(
                "HostPinnedDcpState::lse_reduce_f32 invalid args (dcp_rank={dcp_rank}, heads_per_rank={heads_per_rank}, head_dim={head_dim})"
            )));
        }
        let dcp = self.dcp_size;
        let total_heads = dcp * heads_per_rank;
        let po_tok_elems = total_heads * head_dim;
        let merged_tok_elems = heads_per_rank * head_dim;
        let lse_scale = if is_lse_base_on_e {
            std::f32::consts::LOG2_E
        } else {
            1.0f32
        };
        let rt_opt = if self.is_real_cuda {
            Some(standalone_cudart().ok_or_else(|| Sm75Error::Cuda {
                code: -1,
                msg: "libcudart.so unavailable in HostPinnedDcpState::lse_reduce_f32".to_string(),
            })?)
        } else {
            None
        };
        let rk = &self.ranks[dcp_rank];

        let mut tok_off = 0usize;
        while tok_off < num_tokens {
            let ct = (num_tokens - tok_off).min(self.cap_tokens);
            let epoch = self.rank_epoch[dcp_rank].0.fetch_add(1, Ordering::Relaxed) + 1;
            let slot = (epoch as usize) & 1;
            let num_chunks = if ct < 64 {
                1
            } else {
                (ct.div_ceil(64)).clamp(1, HOST_PINNED_DCP_CHUNKS)
            };

            let po_in_base = self.host_po_in[slot][dcp_rank].as_mut_void();
            let lse_in_base = self.host_lse_in[slot][dcp_rank].as_mut_void();
            let merged_base = self.host_merged_out[slot][dcp_rank].as_mut_f32();
            let tile_po_gpu = partial_out.add(tok_off * po_tok_elems) as *const c_void;
            let tile_lse_gpu = partial_lse.add(tok_off * total_heads) as *const c_void;
            let tile_merged_gpu = merged_out.add(tok_off * merged_tok_elems) as *mut c_void;

            if let Some(rt) = rt_opt {
                if epoch > HOST_PINNED_DCP_SLOTS as u64 {
                    fast_event_sync(
                        rt,
                        rk.ev_done[slot],
                        "cudaEventSynchronize(dcp_lse_prev_done)",
                    )?;
                }
                cuda_check(
                    (rt.event_record)(rk.ev_ready, compute_stream.raw()),
                    "cudaEventRecord(dcp_lse_ready)",
                )?;
                cuda_check(
                    (rt.stream_wait_event)(rk.stream_d2h, rk.ev_ready, 0),
                    "cudaStreamWaitEvent(dcp_lse_d2h)",
                )?;
                for c in 0..num_chunks {
                    let (ts, te) = compute_aligned_chunk_bounds(ct, num_chunks, c, 1);
                    let clen = te - ts;
                    if clen > 0 {
                        cuda_check(
                            (rt.memcpy_async)(
                                (po_in_base as *mut u8).add(ts * po_tok_elems * 4) as *mut c_void,
                                (tile_po_gpu as *const u8).add(ts * po_tok_elems * 4)
                                    as *const c_void,
                                clen * po_tok_elems * 4,
                                CUDA_MEMCPY_DEVICE_TO_HOST,
                                rk.stream_d2h,
                            ),
                            "cudaMemcpyAsync(dcp_po_d2h)",
                        )?;
                        cuda_check(
                            (rt.memcpy_async)(
                                (lse_in_base as *mut u8).add(ts * total_heads * 4) as *mut c_void,
                                (tile_lse_gpu as *const u8).add(ts * total_heads * 4)
                                    as *const c_void,
                                clen * total_heads * 4,
                                CUDA_MEMCPY_DEVICE_TO_HOST,
                                rk.stream_d2h,
                            ),
                            "cudaMemcpyAsync(dcp_lse_d2h)",
                        )?;
                    }
                    cuda_check(
                        (rt.event_record)(rk.ev_d2h[slot][c], rk.stream_d2h),
                        "cudaEventRecord(dcp_lse_d2h_chunk)",
                    )?;
                }
            } else {
                std::ptr::copy_nonoverlapping(
                    tile_po_gpu as *const u8,
                    po_in_base as *mut u8,
                    ct * po_tok_elems * 4,
                );
                std::ptr::copy_nonoverlapping(
                    tile_lse_gpu as *const u8,
                    lse_in_base as *mut u8,
                    ct * total_heads * 4,
                );
            }

            let mut po_ptrs = [std::ptr::null::<f32>(); MAX_P2P_PEERS];
            let mut lse_ptrs = [std::ptr::null::<f32>(); MAX_P2P_PEERS];
            for r in 0..dcp {
                po_ptrs[r] = self.host_po_in[slot][r].as_const_f32();
                lse_ptrs[r] = self.host_lse_in[slot][r].as_const_f32();
            }
            let head_base = dcp_rank * heads_per_rank;

            for c in 0..num_chunks {
                let (ts, te) = compute_aligned_chunk_bounds(ct, num_chunks, c, 1);
                let clen = te - ts;
                if let Some(rt) = rt_opt {
                    fast_event_sync(
                        rt,
                        rk.ev_d2h[slot][c],
                        "cudaEventSynchronize(dcp_lse_d2h_chunk)",
                    )?;
                }
                self.d2h_ready[slot][c][dcp_rank]
                    .0
                    .store(epoch, Ordering::Release);
                for peer in 0..dcp {
                    while self.d2h_ready[slot][c][peer].0.load(Ordering::Acquire) < epoch {
                        std::hint::spin_loop();
                    }
                }

                // Each rank merges ONLY its own `heads_per_rank` heads into its private `host_merged_out`.
                let mut head_srcs = [std::ptr::null::<f32>(); MAX_P2P_PEERS];
                let mut lse_vals = [f32::NEG_INFINITY; MAX_P2P_PEERS];
                let mut weights = [0.0f32; MAX_P2P_PEERS];
                for t in ts..te {
                    for h_loc in 0..heads_per_rank {
                        let h_abs = head_base + h_loc;
                        let lse_idx = t * total_heads + h_abs;
                        let mut lse_max = f32::NEG_INFINITY;
                        for r in 0..dcp {
                            let v = *lse_ptrs[r].add(lse_idx);
                            lse_vals[r] = v;
                            if v.is_finite() && v > lse_max {
                                lse_max = v;
                            }
                        }
                        let dst = merged_base.add(t * merged_tok_elems + h_loc * head_dim);
                        if !lse_max.is_finite() {
                            std::ptr::write_bytes(dst as *mut u8, 0, head_dim * 4);
                            continue;
                        }
                        let mut denom = 0.0f32;
                        for r in 0..dcp {
                            let v = lse_vals[r];
                            let e = if v.is_finite() {
                                ((v - lse_max) * lse_scale).exp2()
                            } else {
                                0.0f32
                            };
                            weights[r] = e;
                            denom += e;
                        }
                        if denom <= 0.0 || !denom.is_finite() {
                            std::ptr::write_bytes(dst as *mut u8, 0, head_dim * 4);
                            continue;
                        }
                        let inv_denom = 1.0f32 / denom;
                        let po_off = (t * total_heads + h_abs) * head_dim;
                        for r in 0..dcp {
                            weights[r] *= inv_denom;
                            head_srcs[r] = po_ptrs[r].add(po_off);
                        }
                        dispatch_weighted_sum_f32(&head_srcs[..dcp], &weights[..dcp], dst, head_dim);
                    }
                }

                // Immediately enqueue H2D of this rank's private merged chunk onto `stream_h2d`!
                let out_bytes = clen * merged_tok_elems * 4;
                if out_bytes > 0 {
                    let src = merged_base.add(ts * merged_tok_elems) as *const c_void;
                    let dst = (tile_merged_gpu as *mut u8).add(ts * merged_tok_elems * 4) as *mut c_void;
                    if let Some(rt) = rt_opt {
                        cuda_check(
                            (rt.memcpy_async)(
                                dst,
                                src,
                                out_bytes,
                                CUDA_MEMCPY_HOST_TO_DEVICE,
                                rk.stream_h2d,
                            ),
                            "cudaMemcpyAsync(dcp_merged_h2d)",
                        )?;
                    } else {
                        std::ptr::copy_nonoverlapping(src as *const u8, dst as *mut u8, out_bytes);
                    }
                }

                // Ensure peers finished reading `host_po_in[slot]` before slot reuse on next tile.
                self.stage_ready[slot][c][dcp_rank]
                    .0
                    .store(epoch, Ordering::Release);
                for peer in 0..dcp {
                    while self.stage_ready[slot][c][peer].0.load(Ordering::Acquire) < epoch {
                        std::hint::spin_loop();
                    }
                }
            }

            if let Some(rt) = rt_opt {
                cuda_check(
                    (rt.event_record)(rk.ev_done[slot], rk.stream_h2d),
                    "cudaEventRecord(dcp_lse_done)",
                )?;
                cuda_check(
                    (rt.stream_wait_event)(compute_stream.raw(), rk.ev_done[slot], 0),
                    "cudaStreamWaitEvent(dcp_lse_done)",
                )?;
            }
            tok_off += ct;
        }
        Ok(())
    }
}

/* ========================================================================= */
/* Contract C-202: 100% Lossless FP16+FP32 CE-DMA Direct P2P Butterfly AR,   */
/* 2-Level Hierarchical Pair-P2P + HostPinned AR, Async Coarse 2-MB Full AR, */
/* Direct Pair-P2P CE-DMA DCP2, and 10 ms Startup Empirical Route Auto-Probe */
/* ========================================================================= */

