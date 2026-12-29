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

type FnCudaMemcpyPeerAsync = unsafe extern "C" fn(
    *mut c_void,
    c_int,
    *const c_void,
    c_int,
    usize,
    *mut c_void,
) -> c_int;

type FnCudaMemcpy2DAsync = unsafe extern "C" fn(
    *mut c_void,
    usize,
    *const c_void,
    usize,
    usize,
    usize,
    c_int,
    *mut c_void,
) -> c_int;

type FnSm75P2pPairReduceFp16 =
    unsafe extern "C" fn(*mut c_void, *const c_void, i64, *mut c_void) -> i32;
type FnSm75P2pPairCopyFp16 =
    unsafe extern "C" fn(*mut c_void, *const c_void, i64, *mut c_void) -> i32;
type FnSm75Dcp2PairP2pLseFp16Gated = unsafe extern "C" fn(
    *const c_void,
    *const f32,
    *const c_void,
    *const f32,
    *const c_void,
    *mut c_void,
    i32,
    i32,
    i32,
    i32,
    i32,
    *mut c_void,
) -> i32;

#[inline]
fn load_dyn_sym<T: Copy>(lib: &libloading::Library, sym: &[u8]) -> Option<T> {
    // SAFETY: Caller supplies matching C-ABI symbol signature and NUL-terminated name.
    unsafe { lib.get::<T>(sym).ok().map(|s| *s) }
}

pub(super) struct PeerAsyncCudart {
    pub(super) memcpy_peer_async: FnCudaMemcpyPeerAsync,
    pub(super) memcpy_2d_async: Option<FnCudaMemcpy2DAsync>,
    pub(super) _lib: libloading::Library,
}

// SAFETY: `cudaMemcpyPeerAsync` / `cudaMemcpy2DAsync` are thread-safe CUDART function pointers backed by `_lib`.
unsafe impl Send for PeerAsyncCudart {}
unsafe impl Sync for PeerAsyncCudart {}

static STANDALONE_PEER_ASYNC_CUDART: OnceLock<Option<PeerAsyncCudart>> = OnceLock::new();

pub(super) fn standalone_peer_async_cudart() -> Option<&'static PeerAsyncCudart> {
    STANDALONE_PEER_ASYNC_CUDART
        .get_or_init(|| {
            ensure_cuda_module_loading_eager();
            for name in [
                "libcudart.so",
                "libcudart.so.13",
                "libcudart.so.12",
                "libcudart.so.11.0",
                "/usr/local/cuda/lib64/libcudart.so",
            ] {
                // SAFETY: Standard dynamic library loading for `libcudart.so`.
                if let Ok(lib) = unsafe { libloading::Library::new(name) } {
                    if let Some(f) =
                        load_dyn_sym::<FnCudaMemcpyPeerAsync>(&lib, b"cudaMemcpyPeerAsync\0")
                    {
                        let f2d =
                            load_dyn_sym::<FnCudaMemcpy2DAsync>(&lib, b"cudaMemcpy2DAsync\0");
                        return Some(PeerAsyncCudart {
                            memcpy_peer_async: f,
                            memcpy_2d_async: f2d,
                            _lib: lib,
                        });
                    }
                }
            }
            None
        })
        .as_ref()
}

/// Returns `true` when `cudaMemcpyPeerAsync` is dynamically available from `libcudart.so`.
pub fn has_cuda_memcpy_peer_async() -> bool {
    standalone_peer_async_cudart().is_some()
}

/// Returns `true` when `cudaMemcpy2DAsync` is dynamically available from `libcudart.so`.
pub fn has_cuda_memcpy_2d_async() -> bool {
    standalone_peer_async_cudart().is_some_and(|api| api.memcpy_2d_async.is_some())
}

pub(super) struct C202AotSymbols {
    pub(super) pair_reduce_fp16: FnSm75P2pPairReduceFp16,
    #[allow(dead_code)]
    pub(super) pair_copy_fp16: Option<FnSm75P2pPairCopyFp16>,
    pub(super) dcp2_pair_p2p_lse_fp16_gated: FnSm75Dcp2PairP2pLseFp16Gated,
    pub(super) _lib: libloading::Library,
}

// SAFETY: Stateless C-ABI CUDA kernel launcher function pointers backed by `_lib`.
unsafe impl Send for C202AotSymbols {}
unsafe impl Sync for C202AotSymbols {}

static C202_AOT_SYMBOLS: OnceLock<Mutex<Option<Arc<C202AotSymbols>>>> = OnceLock::new();

pub(super) fn try_load_c202_aot_symbols_from_path(path: &Path) -> Option<Arc<C202AotSymbols>> {
    ensure_cuda_module_loading_eager();
    // SAFETY: Standard dynamic library loading for `libvllm_sm75_aot.so`.
    let lib = unsafe { libloading::Library::new(path) }.ok()?;
    let pair_reduce_fp16 =
        load_dyn_sym::<FnSm75P2pPairReduceFp16>(&lib, b"sm75_p2p_pair_reduce_fp16\0")?;
    let pair_copy_fp16 =
        load_dyn_sym::<FnSm75P2pPairCopyFp16>(&lib, b"sm75_p2p_pair_copy_fp16\0");
    let dcp2_pair_p2p_lse_fp16_gated = load_dyn_sym::<FnSm75Dcp2PairP2pLseFp16Gated>(
        &lib,
        b"sm75_dcp2_pair_p2p_lse_fp16_gated\0",
    )?;
    Some(Arc::new(C202AotSymbols {
        pair_reduce_fp16,
        pair_copy_fp16,
        dcp2_pair_p2p_lse_fp16_gated,
        _lib: lib,
    }))
}

/// Explicitly resolve and cache the Contract `C-202` AOT symbols (`sm75_p2p_pair_reduce_fp16`,
/// `sm75_p2p_pair_copy_fp16`, `sm75_dcp2_pair_p2p_lse_fp16_gated`) from `path`.
pub fn init_c202_aot_symbols_from_path(path: &Path) -> bool {
    let cell = C202_AOT_SYMBOLS.get_or_init(|| Mutex::new(None));
    let mut guard = cell.lock();
    if guard.is_some() {
        return true;
    }
    if let Some(syms) = try_load_c202_aot_symbols_from_path(path) {
        *guard = Some(syms);
        return true;
    }
    false
}

pub(super) fn get_or_load_c202_aot_symbols() -> Option<Arc<C202AotSymbols>> {
    let cell = C202_AOT_SYMBOLS.get_or_init(|| Mutex::new(None));
    let mut guard = cell.lock();
    if let Some(ref existing) = *guard {
        return Some(Arc::clone(existing));
    }
    for cand in Sm75AotLibrary::search_candidates() {
        if let Some(syms) = try_load_c202_aot_symbols_from_path(&cand) {
            *guard = Some(Arc::clone(&syms));
            return Some(syms);
        }
    }
    None
}

/// Returns `true` when the Contract `C-202` AOT kernels are resolvable from `libvllm_sm75_aot.so`.
pub fn has_c202_aot_symbols() -> bool {
    get_or_load_c202_aot_symbols().is_some()
}

/// Lock-free fast-path + Condvar slow-path epoch gate for CPU-side `cudaEventRecord` ->
/// `cudaStreamWaitEvent` happens-before ordering (NEVER waits on GPU completion; zero busy burn
/// when descheduled).
#[repr(align(64))]
pub(super) struct EventEpochGate {
    pub(super) epoch: AtomicU64,
    pub(super) waiters: AtomicU32,
    pub(super) mu: StdMutex<()>,
    pub(super) cv: Condvar,
}

impl EventEpochGate {
    pub(super) fn new() -> Self {
        Self {
            epoch: AtomicU64::new(0),
            waiters: AtomicU32::new(0),
            mu: StdMutex::new(()),
            cv: Condvar::new(),
        }
    }

    #[inline]
    pub(super) fn publish(&self, ep: u64) {
        self.epoch.store(ep, Ordering::SeqCst);
        if self.waiters.load(Ordering::SeqCst) > 0 {
            let _guard = self.mu.lock().unwrap_or_else(|e| e.into_inner());
            self.cv.notify_all();
        }
    }

    #[inline]
    pub(super) fn wait(&self, target: u64) {
        if target == 0 || self.epoch.load(Ordering::Acquire) >= target {
            return;
        }
        for _ in 0..256 {
            std::hint::spin_loop();
            if self.epoch.load(Ordering::Acquire) >= target {
                return;
            }
        }
        let mut guard = self.mu.lock().unwrap_or_else(|e| e.into_inner());
        self.waiters.fetch_add(1, Ordering::SeqCst);
        while self.epoch.load(Ordering::SeqCst) < target {
            guard = self.cv.wait(guard).unwrap_or_else(|e| e.into_inner());
        }
        self.waiters.fetch_sub(1, Ordering::SeqCst);
    }
}

pub(super) struct OwnedDeviceBytes {
    pub(super) device_id: i32,
    pub(super) ptr: *mut c_void,
    #[allow(dead_code)]
    pub(super) cap_bytes: usize,
    pub(super) _mock_backing: Option<AlignedHostAlloc>,
    pub(super) is_real_cuda: bool,
}

// SAFETY: Owned GPU allocation (or aligned host buffer in MockCpu) accessed across streams/threads
// strictly under event/epoch synchronization.
unsafe impl Send for OwnedDeviceBytes {}
unsafe impl Sync for OwnedDeviceBytes {}

impl OwnedDeviceBytes {
    pub(super) fn allocate(runtime: &CudaRuntime, device_id: i32, bytes: usize) -> Result<Self> {
        let cap_bytes = bytes.max(256);
        if let Some(rt) = runtime.cudart.as_ref() {
            let _ = standalone_cudart();
            let prev_dev = runtime.current_device().unwrap_or(device_id);
            let mut ptr: *mut c_void = std::ptr::null_mut();
            let alloc_res = (|| -> Result<()> {
                cuda_check(unsafe { (rt.set_device)(device_id) }, "cudaSetDevice(OwnedDeviceBytes)")?;
                cuda_check(unsafe { (rt.malloc)(&mut ptr, cap_bytes) }, "cudaMalloc(OwnedDeviceBytes)")?;
                if ptr.is_null() {
                    return Err(Sm75Error::Cuda {
                        code: 2,
                        msg: format!("cudaMalloc returned null for {cap_bytes} B on GPU {device_id}"),
                    });
                }
                Ok(())
            })();
            let _ = unsafe { (rt.set_device)(prev_dev) };
            alloc_res?;
            Ok(Self {
                device_id,
                ptr,
                cap_bytes,
                _mock_backing: None,
                is_real_cuda: true,
            })
        } else {
            let backing = AlignedHostAlloc::new_zeroed(cap_bytes, HOST_BUFFER_ALIGNMENT)?;
            let ptr = backing.as_mut_ptr() as *mut c_void;
            Ok(Self {
                device_id,
                ptr,
                cap_bytes,
                _mock_backing: Some(backing),
                is_real_cuda: false,
            })
        }
    }

    #[inline]
    pub(super) fn as_mut_void(&self) -> *mut c_void {
        self.ptr
    }

    #[inline]
    pub(super) fn as_const_void(&self) -> *const c_void {
        self.ptr as *const c_void
    }
}

impl Drop for OwnedDeviceBytes {
    fn drop(&mut self) {
        if self.is_real_cuda && !self.ptr.is_null() {
            if let Some(rt) = standalone_cudart() {
                let mut prev_dev: c_int = self.device_id;
                let _ = unsafe { (rt.get_device)(&mut prev_dev) };
                let _ = unsafe { (rt.set_device)(self.device_id) };
                let _ = unsafe { (rt.free)(self.ptr) };
                let _ = unsafe { (rt.set_device)(prev_dev) };
            }
            self.ptr = std::ptr::null_mut();
        }
    }
}

#[inline]
pub(super) unsafe fn ensure_current_device(rt: &CudartApi, device_id: i32) -> Result<()> {
    let mut cur: c_int = -1;
    if (rt.get_device)(&mut cur) == CUDA_SUCCESS && cur == device_id {
        return Ok(());
    }
    cuda_check((rt.set_device)(device_id), "cudaSetDevice")
}

pub(super) unsafe fn enable_peer_access_pair(rt: &CudartApi, src_dev: i32, dst_dev: i32) -> Result<()> {
    if src_dev == dst_dev {
        return Ok(());
    }
    let mut can: c_int = 0;
    cuda_check(
        (rt.device_can_access_peer)(&mut can, src_dev, dst_dev),
        "cudaDeviceCanAccessPeer",
    )?;
    if can == 0 {
        return Err(Sm75Error::Cuda {
            code: -1,
            msg: format!("P2P peer access unavailable between GPU {src_dev} and GPU {dst_dev}"),
        });
    }
    let mut prev_dev: c_int = src_dev;
    let _ = (rt.get_device)(&mut prev_dev);
    let res = (|| -> Result<()> {
        cuda_check((rt.set_device)(src_dev), "cudaSetDevice(enable_peer)")?;
        let rc = (rt.device_enable_peer_access)(dst_dev, 0);
        if rc == CUDA_SUCCESS {
            Ok(())
        } else if rc == CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED {
            let _ = rt.clear_last_error();
            Ok(())
        } else {
            let _ = rt.clear_last_error();
            Err(Sm75Error::Cuda {
                code: rc,
                msg: format!(
                    "cudaDeviceEnablePeerAccess(src={src_dev}, dst={dst_dev}) failed: {rc}"
                ),
            })
        }
    })();
    let _ = (rt.set_device)(prev_dev);
    res
}

#[inline]
pub(crate) unsafe fn cuda_memcpy_peer_async_checked(
    dst: *mut c_void,
    dst_dev: i32,
    src: *const c_void,
    src_dev: i32,
    bytes: usize,
    stream: *mut c_void,
    is_real_cuda: bool,
) -> Result<()> {
    if bytes == 0 {
        return Ok(());
    }
    if is_real_cuda {
        let peer_api = standalone_peer_async_cudart().ok_or_else(|| Sm75Error::Cuda {
            code: -1,
            msg: "cudaMemcpyPeerAsync unavailable in libcudart.so".to_string(),
        })?;
        cuda_check(
            (peer_api.memcpy_peer_async)(dst, dst_dev, src, src_dev, bytes, stream),
            "cudaMemcpyPeerAsync",
        )
    } else {
        std::ptr::copy_nonoverlapping(src as *const u8, dst as *mut u8, bytes);
        Ok(())
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn cuda_memcpy_2d_d2d_async_checked(
    dst: *mut c_void,
    dpitch: usize,
    src: *const c_void,
    spitch: usize,
    width_bytes: usize,
    height_rows: usize,
    stream: *mut c_void,
    is_real_cuda: bool,
) -> Result<()> {
    if width_bytes == 0 || height_rows == 0 {
        return Ok(());
    }
    if width_bytes > spitch || width_bytes > dpitch {
        return Err(Sm75Error::InvalidConfig(format!(
            "cudaMemcpy2DAsync invalid pitch: width={width_bytes}, spitch={spitch}, dpitch={dpitch}"
        )));
    }
    if is_real_cuda {
        let f2d = standalone_peer_async_cudart()
            .and_then(|api| api.memcpy_2d_async)
            .ok_or_else(|| Sm75Error::Cuda {
                code: -1,
                msg: "cudaMemcpy2DAsync unavailable in libcudart.so".to_string(),
            })?;
        cuda_check(
            f2d(
                dst,
                dpitch,
                src,
                spitch,
                width_bytes,
                height_rows,
                CUDA_MEMCPY_DEVICE_TO_DEVICE,
                stream,
            ),
            "cudaMemcpy2DAsync(D2D)",
        )
    } else {
        for row in 0..height_rows {
            std::ptr::copy_nonoverlapping(
                (src as *const u8).add(row * spitch),
                (dst as *mut u8).add(row * dpitch),
                width_bytes,
            );
        }
        Ok(())
    }
}

#[inline]
pub(super) unsafe fn call_pair_reduce_fp16(
    aot_opt: Option<&C202AotSymbols>,
    dst_fp16: *mut c_void,
    src_fp16: *const c_void,
    count: usize,
    stream: *mut c_void,
    is_real_cuda: bool,
) -> Result<()> {
    if count == 0 {
        return Ok(());
    }
    if is_real_cuda {
        let aot = aot_opt.ok_or_else(|| Sm75Error::Cuda {
            code: -2,
            msg: "C-202 AOT symbol sm75_p2p_pair_reduce_fp16 unavailable".to_string(),
        })?;
        let st = (aot.pair_reduce_fp16)(dst_fp16, src_fp16, count as i64, stream);
        if st != SM75_OK {
            return Err(Sm75Error::AotKernel {
                status: st,
                op: "sm75_p2p_pair_reduce_fp16",
            });
        }
        Ok(())
    } else {
        let inputs = [dst_fp16 as *const u16, src_fp16 as *const u16];
        dispatch_reduce_f16_balanced(&inputs, dst_fp16 as *mut u16, 0, count);
        Ok(())
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn cpu_dcp2_pair_lse_fp16_gated(
    local_o_fp16: *const u16,
    local_lse_f32_2: *const f32,
    peer_o_fp16: *const u16,
    peer_lse_f32_2: *const f32,
    gate_fp16: *const u16,
    out_fp16: *mut u16,
    num_queries: usize,
    num_q_heads: usize,
    head_dim: usize,
    group_offset: usize,
    out_heads: usize,
) {
    let has_gate = !gate_fp16.is_null();
    for row in 0..num_queries {
        for h_local in 0..out_heads {
            let h_global = group_offset + h_local;
            let lo = (row * num_q_heads + h_global) * 2;
            let m0 = *local_lse_f32_2.add(lo);
            let s0 = *local_lse_f32_2.add(lo + 1);
            let m1 = *peer_lse_f32_2.add(lo);
            let s1 = *peer_lse_f32_2.add(lo + 1);
            let v0 = s0 > 0.0 && m0.is_finite() && m0 > -1.0e30;
            let v1 = s1 > 0.0 && m1.is_finite() && m1 > -1.0e30;
            let (wl, wr) = if v0 && v1 {
                let mx = m0.max(m1);
                let a0 = s0 * (m0 - mx).exp2();
                let a1 = s1 * (m1 - mx).exp2();
                let dn = a0 + a1;
                if dn > 0.0 {
                    (a0 / dn, a1 / dn)
                } else {
                    (0.0, 0.0)
                }
            } else if v0 {
                (1.0, 0.0)
            } else if v1 {
                (0.0, 1.0)
            } else {
                (0.0, 0.0)
            };
            let ib = (row * num_q_heads + h_global) * head_dim;
            let ob = (row * out_heads + h_local) * head_dim;
            for d in 0..head_dim {
                let a = if wl > 0.0 {
                    f16_bits_to_f32_exact(*local_o_fp16.add(ib + d))
                } else {
                    0.0
                };
                let b = if wr > 0.0 {
                    f16_bits_to_f32_exact(*peer_o_fp16.add(ib + d))
                } else {
                    0.0
                };
                let mut y = wl.mul_add(a, wr * b);
                if has_gate {
                    let g = f16_bits_to_f32_exact(*gate_fp16.add(ob + d));
                    y /= 1.0 + (-g * std::f32::consts::LOG2_E).exp2();
                }
                *out_fp16.add(ob + d) = f32_to_f16_bits_rne(y);
            }
        }
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn call_dcp2_pair_p2p_lse_fp16_gated(
    aot_opt: Option<&C202AotSymbols>,
    local_o_fp16: *const c_void,
    local_lse_f32_2: *const f32,
    peer_o_fp16: *const c_void,
    peer_lse_f32_2: *const f32,
    gate_fp16: *const c_void,
    out_fp16: *mut c_void,
    num_queries: usize,
    num_q_heads: usize,
    head_dim: usize,
    group_offset: usize,
    group_count: usize,
    stream: *mut c_void,
    is_real_cuda: bool,
) -> Result<()> {
    if num_queries == 0 {
        return Ok(());
    }
    if is_real_cuda {
        let aot = aot_opt.ok_or_else(|| Sm75Error::Cuda {
            code: -2,
            msg: "C-202 AOT symbol sm75_dcp2_pair_p2p_lse_fp16_gated unavailable".to_string(),
        })?;
        let st = (aot.dcp2_pair_p2p_lse_fp16_gated)(
            local_o_fp16,
            local_lse_f32_2,
            peer_o_fp16,
            peer_lse_f32_2,
            gate_fp16,
            out_fp16,
            num_queries as i32,
            num_q_heads as i32,
            head_dim as i32,
            group_offset as i32,
            group_count as i32,
            stream,
        );
        if st != SM75_OK {
            return Err(Sm75Error::AotKernel {
                status: st,
                op: "sm75_dcp2_pair_p2p_lse_fp16_gated",
            });
        }
        Ok(())
    } else {
        cpu_dcp2_pair_lse_fp16_gated(
            local_o_fp16 as *const u16,
            local_lse_f32_2,
            peer_o_fp16 as *const u16,
            peer_lse_f32_2,
            gate_fp16 as *const u16,
            out_fp16 as *mut u16,
            num_queries,
            num_q_heads,
            head_dim,
            group_offset,
            group_count,
        );
        Ok(())
    }
}

#[inline]
pub(super) fn compute_butterfly_half_split(total_elems: usize) -> (usize, usize) {
    if total_elems == 0 {
        return (0, 0);
    }
    let half0 = if total_elems >= 16 {
        (((total_elems / 2) + 7) & !7usize).min(total_elems)
    } else {
        total_elems / 2
    };
    (half0, total_elems - half0)
}
