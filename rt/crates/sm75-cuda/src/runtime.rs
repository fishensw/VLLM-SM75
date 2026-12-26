//! CUDA runtime, driver, cuBLAS, NCCL abstractions with `MockCpu` fallback
//! and `BlockingSyncGuard` for Tesla T10 P8 (~10 W) idle power drop.

use crate::ffi::{
    CublasApi, CublasLtApi, CublasLtMatmulAlgo, CublasLtMatmulHeuristicResult, CudaDriverApi,
    CudartApi, NcclApi, CUBLASLT_MATMUL_DESC_TRANSA, CUBLASLT_MATMUL_DESC_TRANSB,
    CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_A_BYTES,
    CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_B_BYTES, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_C_BYTES,
    CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_D_BYTES, CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK,
    CUBLASLT_REDUCTION_SCHEME_MASK, CUBLASLT_SAFE_REDUCTION_SCHEME_MASK, CUBLAS_COMPUTE_32F,
    CUBLAS_GEMM_DEFAULT_TENSOR_OP,
    CUBLAS_OP_N, CUBLAS_OP_T, CUBLAS_STATUS_SUCCESS, CUBLAS_TENSOR_OP_MATH,
    CUDA_DEV_ATTR_COMPUTE_CAPABILITY_MAJOR, CUDA_DEV_ATTR_COMPUTE_CAPABILITY_MINOR,
    CUDA_DEV_ATTR_MULTIPROCESSOR_COUNT, CUDA_DEVICE_SCHEDULE_BLOCKING_SYNC, CUDA_ERROR_NOT_READY,
    CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED, CUDA_ERROR_SET_ON_ACTIVE_PROCESS, CUDA_EVENT_DEFAULT,
    CUDA_EVENT_DISABLE_TIMING, CUDA_HOST_ALLOC_DEFAULT, CUDA_MEMCPY_DEVICE_TO_DEVICE,
    CUDA_MEMCPY_DEVICE_TO_HOST, CUDA_MEMCPY_HOST_TO_DEVICE, CUDA_R_16F, CUDA_R_32F,
    CUDA_STREAM_NON_BLOCKING, CUDA_SUCCESS, NCCL_FLOAT16, NCCL_FLOAT32, NCCL_INT32, NCCL_SUCCESS,
    NCCL_SUM,
};
use crate::graph::assert_nccl_forbidden_during_capture;
use libc::{c_char, c_int, c_uint, c_void};
use parking_lot::Mutex;
use sm75_core::{Result, Sm75Error};
use std::alloc::{alloc_zeroed, dealloc, Layout};
use std::collections::HashMap;
use std::ffi::{CStr, OsString};
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicUsize, Ordering};
use std::sync::{Arc, Once};

pub const DEFAULT_MOCK_T10_MEM_BYTES: usize = 16 * 1024 * 1024 * 1024;
pub const HOST_BUFFER_ALIGNMENT: usize = 256;

const DEFAULT_CUBLASLT_WORKSPACE_BYTES: usize = 4 * 1024 * 1024;
const MAX_CUBLASLT_WORKSPACE_BYTES: usize = 64 * 1024 * 1024;
const MAX_CUBLASLT_CACHE_ENTRIES: usize = 1024;
const CUBLASLT_HEURISTIC_CANDIDATES: usize = 8;

// Standard CUDA / cuBLAS INT8 Tensor Core ABI constants (`library_types.h`, `cublas_api.h`).
const CUDA_R_8I: c_int = 3;
const CUDA_R_32I: c_int = 10;
const CUBLAS_COMPUTE_32I: c_int = 72;

static CUDA_MODULE_LOADING_INIT: Once = Once::new();
static CUBLASLT_FALLBACK_WARNED: AtomicBool = AtomicBool::new(false);

fn apply_cuda_module_loading_eager_with<G, S>(mut get: G, mut set: S) -> bool
where
    G: FnMut(&str) -> Option<OsString>,
    S: FnMut(&str, &str),
{
    match get("CUDA_MODULE_LOADING") {
        Some(v) if !v.is_empty() => false,
        _ => {
            set("CUDA_MODULE_LOADING", "EAGER");
            true
        }
    }
}

/// Configure `CUDA_MODULE_LOADING=EAGER` before ANY CUDA `dlopen`/driver/runtime API call (#2032)
/// unless explicitly overridden by the user via environment variable.
pub(crate) fn ensure_cuda_module_loading_eager() {
    CUDA_MODULE_LOADING_INIT.call_once(|| {
        let applied = apply_cuda_module_loading_eager_with(
            |k| std::env::var_os(k),
            |k, v| std::env::set_var(k, v),
        );
        if applied {
            tracing::info!(
                env_var = "CUDA_MODULE_LOADING",
                value = "EAGER",
                "configured eager CUDA module loading prior to dlopen/driver init (#2032)"
            );
        } else {
            let existing = std::env::var("CUDA_MODULE_LOADING").unwrap_or_default();
            tracing::debug!(
                env_var = "CUDA_MODULE_LOADING",
                value = %existing,
                "preserving user-specified CUDA_MODULE_LOADING"
            );
        }
    });
}

#[inline]
fn warn_cublaslt_fallback_once(reason: &'static str, m: i32, n: i32, k: i32) {
    if !CUBLASLT_FALLBACK_WARNED.swap(true, Ordering::Relaxed) {
        tracing::warn!(
            reason,
            m,
            n,
            k,
            "falling back from cuBLASLt safe FP32-reduction GEMM to cublasGemmEx (#2010)"
        );
    }
}

#[inline]
fn ptr_align_bucket(ptr: *const c_void) -> u32 {
    let addr = ptr as usize;
    if addr == 0 {
        256
    } else {
        1u32 << addr.trailing_zeros().min(8)
    }
}

fn configured_cublaslt_workspace_bytes() -> usize {
    match std::env::var("SM75_CUBLASLT_WORKSPACE_BYTES") {
        Ok(raw) => match raw.trim().parse::<usize>() {
            Ok(bytes) => bytes.min(MAX_CUBLASLT_WORKSPACE_BYTES),
            Err(_) => DEFAULT_CUBLASLT_WORKSPACE_BYTES,
        },
        Err(_) => DEFAULT_CUBLASLT_WORKSPACE_BYTES,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CudaBackend {
    RealCuda,
    MockCpu,
}

#[derive(Debug, Clone)]
pub struct DeviceInfo {
    pub device_id: i32,
    pub name: String,
    pub major: i32,
    pub minor: i32,
    pub total_global_mem_bytes: usize,
    pub multi_processor_count: i32,
}

/// 256-byte aligned zero-initialized host buffer used for `MockCpu` device/pinned backing.
pub(crate) struct AlignedHostAlloc {
    ptr: *mut u8,
    len: usize,
    align: usize,
}

// SAFETY: Exclusively owned heap allocation; safe to move/share under Rust borrow rules.
unsafe impl Send for AlignedHostAlloc {}
unsafe impl Sync for AlignedHostAlloc {}

impl AlignedHostAlloc {
    pub(crate) fn new_zeroed(len: usize, align: usize) -> Result<Self> {
        let align = align.max(16).next_power_of_two();
        if len == 0 {
            return Ok(Self {
                ptr: align as *mut u8,
                len: 0,
                align,
            });
        }
        let layout = Layout::from_size_align(len, align).map_err(|e| Sm75Error::Cuda {
            code: -1,
            msg: format!("invalid host allocation layout (len={len}, align={align}): {e}"),
        })?;
        // SAFETY: `len > 0` and `layout` is valid.
        let ptr = unsafe { alloc_zeroed(layout) };
        if ptr.is_null() {
            return Err(Sm75Error::Cuda {
                code: 2,
                msg: format!("host aligned allocation OOM ({len} bytes)"),
            });
        }
        Ok(Self { ptr, len, align })
    }

    #[inline]
    pub(crate) fn as_ptr(&self) -> *const u8 {
        self.ptr
    }

    #[inline]
    pub(crate) fn as_mut_ptr(&self) -> *mut u8 {
        self.ptr
    }

    #[allow(dead_code)]
    #[inline]
    pub(crate) fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub(crate) fn as_slice(&self) -> &[u8] {
        if self.len == 0 {
            &[]
        } else {
            // SAFETY: Valid allocation of `self.len` initialized bytes.
            unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
        }
    }

    #[inline]
    pub(crate) fn as_mut_slice(&mut self) -> &mut [u8] {
        if self.len == 0 {
            &mut []
        } else {
            // SAFETY: Exclusively owned allocation of `self.len` initialized bytes.
            unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
        }
    }
}

impl Drop for AlignedHostAlloc {
    fn drop(&mut self) {
        if self.len > 0 {
            if let Ok(layout) = Layout::from_size_align(self.len, self.align) {
                // SAFETY: Matches allocation layout in `new_zeroed`.
                unsafe { dealloc(self.ptr, layout) };
            }
        }
    }
}

#[inline]
pub(crate) fn cuda_check(code: c_int, op: &str) -> Result<()> {
    if code == CUDA_SUCCESS {
        Ok(())
    } else {
        Err(Sm75Error::Cuda {
            code,
            msg: format!("{op} failed with cudaError={code}"),
        })
    }
}

/// Shared CUDA runtime handle supporting real Tesla T10 execution and CPU simulation fallback.
pub struct CudaRuntime {
    backend: CudaBackend,
    pub(crate) cudart: Option<CudartApi>,
    driver: Option<CudaDriverApi>,
    cublas: Option<CublasApi>,
    cublas_lt: Option<CublasLtApi>,
    nccl: Option<NcclApi>,
    devices: Vec<DeviceInfo>,
    mock_current_device: Mutex<i32>,
    mock_device_flags: Mutex<Vec<u32>>,
    enabled_peers: Mutex<std::collections::HashSet<(i32, i32)>>,
    mock_allocated_bytes: AtomicUsize,
}

impl std::fmt::Debug for CudaRuntime {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CudaRuntime")
            .field("backend", &self.backend)
            .field("device_count", &self.devices.len())
            .field("has_cublas", &self.cublas.is_some())
            .field("has_cublas_lt", &self.cublas_lt.is_some())
            .field("has_nccl", &self.nccl.is_some())
            .finish()
    }
}

impl CudaRuntime {
    /// Attempt to bind real `libcudart.so` / `libcuda.so.1` / `libcublas.so` / `libcublasLt.so` / `libnccl.so.2`.
    pub fn new_real() -> Result<Arc<Self>> {
        // #2032: MUST execute BEFORE any dlopen / cuInit / cuda* runtime API call.
        ensure_cuda_module_loading_eager();

        let cudart = CudartApi::try_load().ok_or_else(|| Sm75Error::Cuda {
            code: -1,
            msg: "libcudart.so not available on this host".to_string(),
        })?;
        let driver = CudaDriverApi::try_load();
        if let Some(ref drv) = driver {
            let _ = unsafe { (drv.cu_init)(0) };
        }
        let cublas = CublasApi::try_load();
        let cublas_lt = CublasLtApi::try_load();
        let nccl = NcclApi::try_load();

        let mut count: c_int = 0;
        cuda_check(unsafe { (cudart.get_device_count)(&mut count) }, "cudaGetDeviceCount")?;
        if count <= 0 {
            return Err(Sm75Error::Cuda {
                code: 100,
                msg: "cudaGetDeviceCount reported 0 devices".to_string(),
            });
        }

        let mut devices = Vec::with_capacity(count as usize);
        for dev in 0..count {
            let mut major: c_int = 0;
            let mut minor: c_int = 0;
            let mut sm_count: c_int = 0;
            let _ = unsafe {
                (cudart.device_get_attribute)(
                    &mut major,
                    CUDA_DEV_ATTR_COMPUTE_CAPABILITY_MAJOR,
                    dev,
                )
            };
            let _ = unsafe {
                (cudart.device_get_attribute)(
                    &mut minor,
                    CUDA_DEV_ATTR_COMPUTE_CAPABILITY_MINOR,
                    dev,
                )
            };
            let _ = unsafe {
                (cudart.device_get_attribute)(
                    &mut sm_count,
                    CUDA_DEV_ATTR_MULTIPROCESSOR_COUNT,
                    dev,
                )
            };

            let name = driver
                .as_ref()
                .and_then(|d| d.cu_device_get_name)
                .and_then(|f| {
                    let mut buf = [0u8; 128];
                    let rc = unsafe { f(buf.as_mut_ptr() as *mut c_char, buf.len() as c_int, dev) };
                    if rc == 0 {
                        CStr::from_bytes_until_nul(&buf)
                            .ok()
                            .map(|s| s.to_string_lossy().into_owned())
                    } else {
                        None
                    }
                })
                .unwrap_or_else(|| format!("CUDA GPU #{dev}"));

            let mut free_b: usize = 0;
            let mut total_b: usize = DEFAULT_MOCK_T10_MEM_BYTES;
            if unsafe { (cudart.set_device)(dev) } == CUDA_SUCCESS {
                // Apply BlockingSync (0x04) BEFORE cudaMemGetInfo creates the primary CUDA context,
                // guaranteeing Tesla T10 cards drop cleanly to P8 (~10 W) under nvidia-pstated!
                let _ = unsafe { (cudart.set_device_flags)(CUDA_DEVICE_SCHEDULE_BLOCKING_SYNC) };
                let _ = unsafe { (cudart.mem_get_info)(&mut free_b, &mut total_b) };
            }

            devices.push(DeviceInfo {
                device_id: dev,
                name,
                major,
                minor,
                total_global_mem_bytes: total_b,
                multi_processor_count: sm_count,
            });
        }

        tracing::info!(
            device_count = devices.len(),
            has_cublas = cublas.is_some(),
            has_cublas_lt = cublas_lt.is_some(),
            has_nccl = nccl.is_some(),
            "initialized RealCuda runtime"
        );

        Ok(Arc::new(Self {
            backend: CudaBackend::RealCuda,
            cudart: Some(cudart),
            driver,
            cublas,
            cublas_lt,
            nccl,
            devices,
            mock_current_device: Mutex::new(0),
            mock_device_flags: Mutex::new(Vec::new()),
            enabled_peers: Mutex::new(std::collections::HashSet::new()),
            mock_allocated_bytes: AtomicUsize::new(0),
        }))
    }

    /// Create a CPU-backed mock runtime simulating `num_devices` Tesla T10 (SM75) GPUs.
    pub fn new_mock(num_devices: usize, mem_per_gpu_bytes: usize) -> Arc<Self> {
        let count = num_devices.max(1);
        let devices = (0..count)
            .map(|i| DeviceInfo {
                device_id: i as i32,
                name: format!("Mock NVIDIA Tesla T10 #{i}"),
                major: crate::SM75_REQUIRED_ARCH.0,
                minor: crate::SM75_REQUIRED_ARCH.1,
                total_global_mem_bytes: mem_per_gpu_bytes,
                multi_processor_count: 56,
            })
            .collect();
        Arc::new(Self {
            backend: CudaBackend::MockCpu,
            cudart: None,
            driver: None,
            cublas: None,
            cublas_lt: None,
            nccl: None,
            devices,
            mock_current_device: Mutex::new(0),
            mock_device_flags: Mutex::new(vec![0u32; count]),
            enabled_peers: Mutex::new(std::collections::HashSet::new()),
            mock_allocated_bytes: AtomicUsize::new(0),
        })
    }

    /// Prefer real CUDA if present with >= 1 GPU, otherwise fall back cleanly to `MockCpu`.
    pub fn try_real_or_mock(mock_device_count: usize) -> Arc<Self> {
        match Self::new_real() {
            Ok(rt) => rt,
            Err(err) => {
                tracing::info!(
                    reason = %err,
                    mock_devices = mock_device_count,
                    "CUDA unavailable; falling back to CudaBackend::MockCpu"
                );
                Self::new_mock(mock_device_count, DEFAULT_MOCK_T10_MEM_BYTES)
            }
        }
    }

    pub fn backend(&self) -> CudaBackend {
        self.backend
    }

    pub fn is_mock(&self) -> bool {
        self.backend == CudaBackend::MockCpu
    }

    pub fn device_count(&self) -> usize {
        self.devices.len()
    }

    pub fn devices(&self) -> &[DeviceInfo] {
        &self.devices
    }

    pub fn device_info(&self, device_id: i32) -> Result<&DeviceInfo> {
        self.devices
            .get(device_id as usize)
            .ok_or_else(|| Sm75Error::Cuda {
                code: 101,
                msg: format!("invalid device_id={device_id} (count={})", self.devices.len()),
            })
    }

    pub fn has_cublas(&self) -> bool {
        self.cublas.is_some()
    }

    pub fn has_cublas_lt(&self) -> bool {
        self.cublas_lt.is_some()
    }

    pub fn has_nccl(&self) -> bool {
        self.nccl.is_some()
    }

    pub fn driver_version(&self) -> Option<i32> {
        let f = self.driver.as_ref()?.cu_driver_get_version?;
        let mut ver: c_int = 0;
        if unsafe { f(&mut ver) } == 0 {
            Some(ver)
        } else {
            None
        }
    }

    pub fn set_device(&self, device_id: i32) -> Result<()> {
        let _ = self.device_info(device_id)?;
        match self.cudart.as_ref() {
            Some(rt) => cuda_check(unsafe { (rt.set_device)(device_id) }, "cudaSetDevice"),
            None => {
                *self.mock_current_device.lock() = device_id;
                Ok(())
            }
        }
    }

    pub fn current_device(&self) -> Result<i32> {
        match self.cudart.as_ref() {
            Some(rt) => {
                let mut dev: c_int = 0;
                cuda_check(unsafe { (rt.get_device)(&mut dev) }, "cudaGetDevice")?;
                Ok(dev)
            }
            None => Ok(*self.mock_current_device.lock()),
        }
    }

    pub fn set_device_flags(&self, flags: u32) -> Result<bool> {
        match self.cudart.as_ref() {
            Some(rt) => {
                let rc = unsafe { (rt.set_device_flags)(flags as c_uint) };
                if rc == CUDA_SUCCESS {
                    Ok(true)
                } else if rc == CUDA_ERROR_SET_ON_ACTIVE_PROCESS {
                    tracing::warn!(
                        flags,
                        "cudaSetDeviceFlags returned SetOnActiveProcess; device context was already initialized"
                    );
                    Ok(false)
                } else {
                    Err(Sm75Error::Cuda {
                        code: rc,
                        msg: format!("cudaSetDeviceFlags({flags:#x}) failed with code {rc}"),
                    })
                }
            }
            None => {
                let dev = *self.mock_current_device.lock() as usize;
                let mut f = self.mock_device_flags.lock();
                if let Some(slot) = f.get_mut(dev) {
                    *slot = flags;
                }
                Ok(true)
            }
        }
    }

    pub fn mock_device_flags_for(&self, device_id: i32) -> Option<u32> {
        if self.backend != CudaBackend::MockCpu {
            return None;
        }
        self.mock_device_flags.lock().get(device_id as usize).copied()
    }

    pub fn device_synchronize(&self) -> Result<()> {
        match self.cudart.as_ref() {
            Some(rt) => cuda_check(
                unsafe { (rt.device_synchronize)() },
                "cudaDeviceSynchronize",
            ),
            None => Ok(()),
        }
    }

    /// Synchronize an arbitrary raw CUDA stream handle (`cudaStream_t`) without taking ownership.
    ///
    /// # Safety
    /// `stream_raw` must be a valid `cudaStream_t` (or null in `MockCpu` mode).
    pub unsafe fn synchronize_raw_stream(&self, stream_raw: *mut c_void) -> Result<()> {
        match self.cudart.as_ref() {
            Some(rt) => cuda_check(
                (rt.stream_synchronize)(stream_raw),
                "cudaStreamSynchronize",
            ),
            None => Ok(()),
        }
    }

    /// Returns `(free_bytes, total_bytes)` on the requested device.
    pub fn mem_get_info(&self, device_id: i32) -> Result<(usize, usize)> {
        let info = self.device_info(device_id)?;
        match self.cudart.as_ref() {
            Some(rt) => {
                self.set_device(device_id)?;
                let mut free_b: usize = 0;
                let mut total_b: usize = 0;
                cuda_check(
                    unsafe { (rt.mem_get_info)(&mut free_b, &mut total_b) },
                    "cudaMemGetInfo",
                )?;
                Ok((free_b, total_b))
            }
            None => {
                let used = self.mock_allocated_bytes.load(Ordering::Relaxed);
                let total = info.total_global_mem_bytes;
                Ok((total.saturating_sub(used), total))
            }
        }
    }

    pub fn alloc_device(self: &Arc<Self>, bytes: usize) -> Result<DeviceBuffer> {
        match self.cudart.as_ref() {
            Some(rt) => {
                let mut ptr: *mut c_void = std::ptr::null_mut();
                if bytes > 0 {
                    cuda_check(unsafe { (rt.malloc)(&mut ptr, bytes) }, "cudaMalloc")?;
                }
                Ok(DeviceBuffer {
                    runtime: Arc::clone(self),
                    real_ptr: ptr,
                    mock_buf: None,
                    len: bytes,
                })
            }
            None => {
                let buf = AlignedHostAlloc::new_zeroed(bytes, HOST_BUFFER_ALIGNMENT)?;
                self.mock_allocated_bytes.fetch_add(bytes, Ordering::Relaxed);
                Ok(DeviceBuffer {
                    runtime: Arc::clone(self),
                    real_ptr: std::ptr::null_mut(),
                    mock_buf: Some(buf),
                    len: bytes,
                })
            }
        }
    }

    pub fn alloc_pinned(self: &Arc<Self>, bytes: usize) -> Result<crate::pinned::PinnedBuffer> {
        crate::pinned::PinnedBuffer::new(Arc::clone(self), bytes)
    }

    pub fn create_stream(self: &Arc<Self>) -> Result<CudaStream> {
        match self.cudart.as_ref() {
            Some(rt) => {
                let mut stream: *mut c_void = std::ptr::null_mut();
                cuda_check(
                    unsafe { (rt.stream_create_with_flags)(&mut stream, CUDA_STREAM_NON_BLOCKING) },
                    "cudaStreamCreateWithFlags",
                )?;
                Ok(CudaStream {
                    runtime: Arc::clone(self),
                    raw: stream,
                })
            }
            None => Ok(CudaStream {
                runtime: Arc::clone(self),
                raw: std::ptr::null_mut(),
            }),
        }
    }

    pub fn create_event(self: &Arc<Self>) -> Result<CudaEvent> {
        match self.cudart.as_ref() {
            Some(rt) => {
                let mut event: *mut c_void = std::ptr::null_mut();
                cuda_check(
                    unsafe { (rt.event_create_with_flags)(&mut event, CUDA_EVENT_DISABLE_TIMING) },
                    "cudaEventCreateWithFlags",
                )?;
                Ok(CudaEvent {
                    runtime: Arc::clone(self),
                    raw: event,
                })
            }
            None => Ok(CudaEvent {
                runtime: Arc::clone(self),
                raw: std::ptr::null_mut(),
            }),
        }
    }

    /// Create a timing-enabled CUDA event (`cudaEventDefault`) usable with `CudaEvent::elapsed_ms_since`.
    pub fn create_timing_event(self: &Arc<Self>) -> Result<CudaEvent> {
        match self.cudart.as_ref() {
            Some(rt) => {
                let mut event: *mut c_void = std::ptr::null_mut();
                cuda_check(
                    unsafe { (rt.event_create_with_flags)(&mut event, CUDA_EVENT_DEFAULT) },
                    "cudaEventCreateWithFlags(timing)",
                )?;
                Ok(CudaEvent {
                    runtime: Arc::clone(self),
                    raw: event,
                })
            }
            None => Ok(CudaEvent {
                runtime: Arc::clone(self),
                raw: std::ptr::null_mut(),
            }),
        }
    }

    /// # Safety
    /// `dst_dev` must point to at least `src.len()` writable bytes of device memory (or MockCpu backing).
    pub unsafe fn memcpy_h2d_async(
        &self,
        dst_dev: *mut c_void,
        src: &[u8],
        stream: &CudaStream,
    ) -> Result<()> {
        if src.is_empty() {
            return Ok(());
        }
        match self.cudart.as_ref() {
            Some(rt) => cuda_check(
                (rt.memcpy_async)(
                    dst_dev,
                    src.as_ptr() as *const c_void,
                    src.len(),
                    CUDA_MEMCPY_HOST_TO_DEVICE,
                    stream.raw(),
                ),
                "cudaMemcpyAsync(H2D)",
            ),
            None => {
                std::ptr::copy_nonoverlapping(src.as_ptr(), dst_dev as *mut u8, src.len());
                Ok(())
            }
        }
    }

    /// # Safety
    /// `src_dev` must point to at least `dst.len()` readable bytes of device memory (or MockCpu backing).
    pub unsafe fn memcpy_d2h_async(
        &self,
        dst: &mut [u8],
        src_dev: *const c_void,
        stream: &CudaStream,
    ) -> Result<()> {
        if dst.is_empty() {
            return Ok(());
        }
        match self.cudart.as_ref() {
            Some(rt) => cuda_check(
                (rt.memcpy_async)(
                    dst.as_mut_ptr() as *mut c_void,
                    src_dev,
                    dst.len(),
                    CUDA_MEMCPY_DEVICE_TO_HOST,
                    stream.raw(),
                ),
                "cudaMemcpyAsync(D2H)",
            ),
            None => {
                std::ptr::copy_nonoverlapping(src_dev as *const u8, dst.as_mut_ptr(), dst.len());
                Ok(())
            }
        }
    }

    /// # Safety
    /// `dst_dev` and `src_dev` must each point to at least `bytes` valid device bytes.
    pub unsafe fn memcpy_d2d_async(
        &self,
        dst_dev: *mut c_void,
        src_dev: *const c_void,
        bytes: usize,
        stream: &CudaStream,
    ) -> Result<()> {
        if bytes == 0 {
            return Ok(());
        }
        match self.cudart.as_ref() {
            Some(rt) => cuda_check(
                (rt.memcpy_async)(
                    dst_dev,
                    src_dev,
                    bytes,
                    CUDA_MEMCPY_DEVICE_TO_DEVICE,
                    stream.raw(),
                ),
                "cudaMemcpyAsync(D2D)",
            ),
            None => {
                std::ptr::copy(src_dev as *const u8, dst_dev as *mut u8, bytes);
                Ok(())
            }
        }
    }

    /// # Safety
    /// `dst_dev` must point to at least `bytes` writable device bytes.
    pub unsafe fn memset_zero_async(
        &self,
        dst_dev: *mut c_void,
        bytes: usize,
        stream: &CudaStream,
    ) -> Result<()> {
        if bytes == 0 {
            return Ok(());
        }
        match self.cudart.as_ref() {
            Some(rt) => cuda_check(
                (rt.memset_async)(dst_dev, 0, bytes, stream.raw()),
                "cudaMemsetAsync",
            ),
            None => {
                std::ptr::write_bytes(dst_dev as *mut u8, 0, bytes);
                Ok(())
            }
        }
    }

    pub fn can_access_peer(&self, device: i32, peer_device: i32) -> Result<bool> {
        let _ = self.device_info(device)?;
        let _ = self.device_info(peer_device)?;
        if device == peer_device {
            return Ok(true);
        }
        match self.cudart.as_ref() {
            Some(rt) => {
                let mut can: c_int = 0;
                cuda_check(
                    unsafe { (rt.device_can_access_peer)(&mut can, device, peer_device) },
                    "cudaDeviceCanAccessPeer",
                )?;
                Ok(can != 0)
            }
            None => Ok(true),
        }
    }

    /// Return `true` if `cudaMemcpyPeerAsync` is dynamically loaded and available.
    pub fn has_memcpy_peer_async(&self) -> bool {
        self.cudart
            .as_ref()
            .is_some_and(|rt| rt.memcpy_peer_async.is_some())
    }

    /// Asynchronously copy `bytes` directly from `src_dev:src` to `dst_dev:dst` over PCIe/NVLink P2P
    /// without traversing host RAM. Callers must ensure peer access is enabled and synchronize via
    /// stream/event ordering before reading `dst` or freeing `src`.
    ///
    /// # Safety
    /// `src` and `dst` must be valid device allocations on `src_dev` and `dst_dev` covering at least
    /// `bytes` bytes, and must remain valid until `stream` completes this copy.
    pub unsafe fn memcpy_peer_async(
        &self,
        dst: *mut c_void,
        dst_dev: i32,
        src: *const c_void,
        src_dev: i32,
        bytes: usize,
        stream: &CudaStream,
    ) -> Result<()> {
        if bytes == 0 {
            return Ok(());
        }
        let Some(rt) = self.cudart.as_ref() else {
            return Err(Sm75Error::Cuda {
                code: -1,
                msg: "cudaMemcpyPeerAsync unavailable on mock runtime".to_string(),
            });
        };
        let Some(f) = rt.memcpy_peer_async else {
            return Err(Sm75Error::Cuda {
                code: -1,
                msg: "cudaMemcpyPeerAsync symbol not found in libcudart".to_string(),
            });
        };
        let rc = f(dst, dst_dev, src, src_dev, bytes, stream.raw());
        if rc == CUDA_SUCCESS {
            Ok(())
        } else {
            let _ = rt.clear_last_error();
            Err(Sm75Error::Cuda {
                code: rc,
                msg: format!(
                    "cudaMemcpyPeerAsync(src_dev={src_dev}, dst_dev={dst_dev}, bytes={bytes}) failed: {rc}"
                ),
            })
        }
    }

    pub fn enable_peer_access(&self, device: i32, peer_device: i32) -> Result<()> {
        if device == peer_device {
            return Ok(());
        }
        if self.enabled_peers.lock().contains(&(device, peer_device)) {
            return Ok(());
        }
        match self.cudart.as_ref() {
            Some(rt) => {
                let mut orig_dev: c_int = 0;
                let has_orig = unsafe { (rt.get_device)(&mut orig_dev) } == CUDA_SUCCESS;
                self.set_device(device)?;
                let rc = unsafe { (rt.device_enable_peer_access)(peer_device, 0) };
                let res = if rc == CUDA_SUCCESS {
                    self.enabled_peers.lock().insert((device, peer_device));
                    Ok(())
                } else if rc == CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED {
                    // Scrub sticky cudaErrorPeerAccessAlreadyEnabled so subsequent CUDA calls stay clean.
                    let _ = rt.clear_last_error();
                    self.enabled_peers.lock().insert((device, peer_device));
                    Ok(())
                } else {
                    let _ = rt.clear_last_error();
                    Err(Sm75Error::Cuda {
                        code: rc,
                        msg: format!(
                            "cudaDeviceEnablePeerAccess(dev={device}, peer={peer_device}) failed: {rc}"
                        ),
                    })
                };
                if has_orig {
                    let _ = unsafe { (rt.set_device)(orig_dev) };
                }
                res
            }
            None => {
                self.set_device(device)?;
                self.enabled_peers.lock().insert((device, peer_device));
                Ok(())
            }
        }
    }

    /// Best-effort peer-access teardown for broken P2P links, restoring active device and
    /// clearing any sticky CUDA error slot.
    pub fn disable_peer_access(&self, device: i32, peer_device: i32) {
        if device == peer_device {
            return;
        }
        self.enabled_peers.lock().remove(&(device, peer_device));
        if let Some(rt) = self.cudart.as_ref() {
            if let Some(disable) = rt.device_disable_peer_access {
                let mut orig_dev: c_int = 0;
                let has_orig = unsafe { (rt.get_device)(&mut orig_dev) } == CUDA_SUCCESS;
                if unsafe { (rt.set_device)(device) } == CUDA_SUCCESS {
                    let _ = unsafe { disable(peer_device) };
                }
                if has_orig {
                    let _ = unsafe { (rt.set_device)(orig_dev) };
                }
            }
            let _ = rt.clear_last_error();
        }
    }

    /// Read and clear the thread-local sticky CUDA error slot (`cudaGetLastError()`).
    pub fn clear_last_error(&self) -> i32 {
        match self.cudart.as_ref() {
            Some(rt) => rt.clear_last_error(),
            None => CUDA_SUCCESS,
        }
    }

    pub(crate) fn host_alloc_raw(&self, bytes: usize) -> Result<*mut c_void> {
        let rt = self.cudart.as_ref().ok_or_else(|| Sm75Error::Cuda {
            code: -1,
            msg: "host_alloc_raw called without RealCuda backend".to_string(),
        })?;
        let mut ptr: *mut c_void = std::ptr::null_mut();
        if bytes > 0 {
            cuda_check(
                unsafe { (rt.host_alloc)(&mut ptr, bytes, CUDA_HOST_ALLOC_DEFAULT) },
                "cudaHostAlloc",
            )?;
        }
        Ok(ptr)
    }

    pub(crate) fn free_host_raw(&self, ptr: *mut c_void) {
        if !ptr.is_null() {
            if let Some(rt) = self.cudart.as_ref() {
                let _ = unsafe { (rt.free_host)(ptr) };
            }
        }
    }

    pub fn create_cublas(self: &Arc<Self>) -> Result<CublasHandle> {
        match self.cublas.as_ref() {
            Some(api) => {
                let mut handle: *mut c_void = std::ptr::null_mut();
                let rc = unsafe { (api.create)(&mut handle) };
                if rc != CUBLAS_STATUS_SUCCESS {
                    return Err(Sm75Error::Cuda {
                        code: rc,
                        msg: format!("cublasCreate_v2 failed: {rc}"),
                    });
                }
                if let Some(set_math) = api.set_math_mode {
                    let _ = unsafe { set_math(handle, CUBLAS_TENSOR_OP_MATH) };
                }
                let lt_state = if self.backend == CudaBackend::RealCuda {
                    self.cublas_lt.as_ref().and_then(|lt_api| {
                        let mut lt_handle: *mut c_void = std::ptr::null_mut();
                        let lt_rc = unsafe { (lt_api.create)(&mut lt_handle) };
                        if lt_rc == CUBLAS_STATUS_SUCCESS && !lt_handle.is_null() {
                            let ws_bytes = configured_cublaslt_workspace_bytes();
                            let workspace = if ws_bytes > 0 {
                                match self.alloc_device(ws_bytes) {
                                    Ok(buf) => Some(buf),
                                    Err(_) => {
                                        let _ = self.clear_last_error();
                                        None
                                    }
                                }
                            } else {
                                None
                            };
                            Some(Mutex::new(CublasLtState {
                                runtime: Arc::clone(self),
                                handle: lt_handle,
                                workspace,
                                cache: HashMap::new(),
                            }))
                        } else {
                            warn_cublaslt_fallback_once("cublasLtCreate failed", 0, 0, 0);
                            None
                        }
                    })
                } else {
                    None
                };
                Ok(CublasHandle {
                    runtime: Arc::clone(self),
                    raw: handle,
                    current_stream: AtomicPtr::new(std::ptr::null_mut()),
                    lt_state,
                })
            }
            None => Ok(CublasHandle {
                runtime: Arc::clone(self),
                raw: std::ptr::null_mut(),
                current_stream: AtomicPtr::new(std::ptr::null_mut()),
                lt_state: None,
            }),
        }
    }

    /// Initialize NCCL communicators for `device_ids` (or mock communicators on CPU).
    pub fn init_nccl_comms(self: &Arc<Self>, device_ids: &[i32]) -> Result<Vec<NcclComm>> {
        if device_ids.is_empty() {
            return Err(Sm75Error::InvalidConfig(
                "init_nccl_comms requires at least 1 device".to_string(),
            ));
        }
        match self.nccl.as_ref() {
            Some(api) if self.backend == CudaBackend::RealCuda => {
                let n = device_ids.len();
                let mut comms = vec![std::ptr::null_mut(); n];
                let rc = unsafe { (api.comm_init_all)(comms.as_mut_ptr(), n as c_int, device_ids.as_ptr()) };
                if rc != NCCL_SUCCESS {
                    return Err(Sm75Error::Cuda {
                        code: rc,
                        msg: format!("ncclCommInitAll failed with status {rc}"),
                    });
                }
                Ok(comms
                    .into_iter()
                    .enumerate()
                    .map(|(rank, raw)| NcclComm {
                        runtime: Arc::clone(self),
                        raw,
                        rank,
                        world_size: n,
                        device_id: device_ids[rank],
                    })
                    .collect())
            }
            _ => Ok(device_ids
                .iter()
                .enumerate()
                .map(|(rank, &dev)| NcclComm {
                    runtime: Arc::clone(self),
                    raw: std::ptr::null_mut(),
                    rank,
                    world_size: device_ids.len(),
                    device_id: dev,
                })
                .collect()),
        }
    }
}

/// Sets `cudaDeviceScheduleBlockingSync` (`0x04`) BEFORE device context initialization
/// so idle Tesla T10 cards drop to **P8 (~10 W)** with `nvidia-pstated`.
#[derive(Debug, Clone)]
pub struct BlockingSyncGuard {
    device_id: i32,
    flags_applied: bool,
    flags: u32,
}

impl BlockingSyncGuard {
    pub fn init_device(runtime: &CudaRuntime, device_id: i32) -> Result<Self> {
        runtime.set_device(device_id)?;
        let flags_applied = runtime.set_device_flags(CUDA_DEVICE_SCHEDULE_BLOCKING_SYNC)?;
        tracing::info!(
            device_id,
            flags_applied,
            flags = CUDA_DEVICE_SCHEDULE_BLOCKING_SYNC,
            "configured cudaDeviceScheduleBlockingSync for Tesla T10 P8 idle power drop"
        );
        Ok(Self {
            device_id,
            flags_applied,
            flags: CUDA_DEVICE_SCHEDULE_BLOCKING_SYNC,
        })
    }

    pub fn device_id(&self) -> i32 {
        self.device_id
    }

    pub fn flags_applied(&self) -> bool {
        self.flags_applied
    }

    pub fn flags(&self) -> u32 {
        self.flags
    }

    pub fn is_blocking_sync(&self) -> bool {
        (self.flags & CUDA_DEVICE_SCHEDULE_BLOCKING_SYNC) != 0
    }
}

/// RAII GPU device memory buffer (`cudaMalloc` in RealCuda, 256-byte aligned host buffer in MockCpu).
pub struct DeviceBuffer {
    runtime: Arc<CudaRuntime>,
    real_ptr: *mut c_void,
    mock_buf: Option<AlignedHostAlloc>,
    len: usize,
}

// SAFETY: GPU pointers and owned aligned host allocations may be sent across worker threads.
unsafe impl Send for DeviceBuffer {}
unsafe impl Sync for DeviceBuffer {}

impl std::fmt::Debug for DeviceBuffer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DeviceBuffer")
            .field("addr", &format_args!("{:#x}", self.device_addr()))
            .field("len", &self.len)
            .field("backend", &self.runtime.backend())
            .finish()
    }
}

impl DeviceBuffer {
    #[inline]
    pub fn as_ptr(&self) -> *const c_void {
        match self.mock_buf.as_ref() {
            Some(buf) => buf.as_ptr() as *const c_void,
            None => self.real_ptr as *const c_void,
        }
    }

    #[inline]
    pub fn as_mut_ptr(&mut self) -> *mut c_void {
        match self.mock_buf.as_mut() {
            Some(buf) => buf.as_mut_ptr() as *mut c_void,
            None => self.real_ptr,
        }
    }

    /// Raw pointer usable by CUDA kernels without requiring `&mut self` (interior GPU mutation).
    #[inline]
    pub fn raw_mut_ptr(&self) -> *mut c_void {
        match self.mock_buf.as_ref() {
            Some(buf) => buf.as_mut_ptr() as *mut c_void,
            None => self.real_ptr,
        }
    }

    #[inline]
    pub fn device_addr(&self) -> u64 {
        self.as_ptr() as usize as u64
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn copy_from_host(&mut self, src: &[u8]) -> Result<()> {
        if src.len() > self.len {
            return Err(Sm75Error::Cuda {
                code: -1,
                msg: format!(
                    "copy_from_host overflow: src={} bytes > dst={} bytes",
                    src.len(),
                    self.len
                ),
            });
        }
        if src.is_empty() {
            return Ok(());
        }
        match self.runtime.cudart.as_ref() {
            Some(rt) => cuda_check(
                unsafe {
                    (rt.memcpy)(
                        self.real_ptr,
                        src.as_ptr() as *const c_void,
                        src.len(),
                        CUDA_MEMCPY_HOST_TO_DEVICE,
                    )
                },
                "cudaMemcpy(H2D)",
            ),
            None => {
                if let Some(buf) = self.mock_buf.as_mut() {
                    buf.as_mut_slice()[..src.len()].copy_from_slice(src);
                }
                Ok(())
            }
        }
    }

    pub fn copy_to_host(&self, dst: &mut [u8]) -> Result<()> {
        if dst.len() > self.len {
            return Err(Sm75Error::Cuda {
                code: -1,
                msg: format!(
                    "copy_to_host overflow: dst={} bytes > src={} bytes",
                    dst.len(),
                    self.len
                ),
            });
        }
        if dst.is_empty() {
            return Ok(());
        }
        match self.runtime.cudart.as_ref() {
            Some(rt) => cuda_check(
                unsafe {
                    (rt.memcpy)(
                        dst.as_mut_ptr() as *mut c_void,
                        self.real_ptr as *const c_void,
                        dst.len(),
                        CUDA_MEMCPY_DEVICE_TO_HOST,
                    )
                },
                "cudaMemcpy(D2H)",
            ),
            None => {
                if let Some(buf) = self.mock_buf.as_ref() {
                    dst.copy_from_slice(&buf.as_slice()[..dst.len()]);
                }
                Ok(())
            }
        }
    }

    pub fn zero_async(&mut self, stream: &CudaStream) -> Result<()> {
        let ptr = self.raw_mut_ptr();
        unsafe { self.runtime.memset_zero_async(ptr, self.len, stream) }
    }
}

impl Drop for DeviceBuffer {
    fn drop(&mut self) {
        if let Some(rt) = self.runtime.cudart.as_ref() {
            if !self.real_ptr.is_null() {
                let _ = unsafe { (rt.free)(self.real_ptr) };
            }
        } else {
            self.runtime
                .mock_allocated_bytes
                .fetch_sub(self.len, Ordering::Relaxed);
        }
    }
}

/// Non-blocking CUDA stream wrapper (`cudaStreamNonBlocking`).
pub struct CudaStream {
    runtime: Arc<CudaRuntime>,
    raw: *mut c_void,
}

unsafe impl Send for CudaStream {}
unsafe impl Sync for CudaStream {}

impl std::fmt::Debug for CudaStream {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CudaStream")
            .field("raw", &self.raw)
            .field("backend", &self.runtime.backend())
            .finish()
    }
}

impl CudaStream {
    #[inline]
    pub fn raw(&self) -> *mut c_void {
        self.raw
    }

    pub fn runtime(&self) -> &Arc<CudaRuntime> {
        &self.runtime
    }

    pub fn synchronize(&self) -> Result<()> {
        match self.runtime.cudart.as_ref() {
            Some(rt) => cuda_check(
                unsafe { (rt.stream_synchronize)(self.raw) },
                "cudaStreamSynchronize",
            ),
            None => Ok(()),
        }
    }

    pub fn wait_event(&self, event: &CudaEvent) -> Result<()> {
        match self.runtime.cudart.as_ref() {
            Some(rt) => cuda_check(
                unsafe { (rt.stream_wait_event)(self.raw, event.raw(), 0) },
                "cudaStreamWaitEvent",
            ),
            None => Ok(()),
        }
    }
}

impl Drop for CudaStream {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            if let Some(rt) = self.runtime.cudart.as_ref() {
                let _ = unsafe { (rt.stream_destroy)(self.raw) };
            }
        }
    }
}

/// Lightweight CUDA event (`cudaEventDisableTiming`).
pub struct CudaEvent {
    runtime: Arc<CudaRuntime>,
    raw: *mut c_void,
}

unsafe impl Send for CudaEvent {}
unsafe impl Sync for CudaEvent {}

impl std::fmt::Debug for CudaEvent {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CudaEvent").field("raw", &self.raw).finish()
    }
}

impl CudaEvent {
    #[inline]
    pub fn raw(&self) -> *mut c_void {
        self.raw
    }

    pub fn record(&self, stream: &CudaStream) -> Result<()> {
        match self.runtime.cudart.as_ref() {
            Some(rt) => cuda_check(
                unsafe { (rt.event_record)(self.raw, stream.raw()) },
                "cudaEventRecord",
            ),
            None => Ok(()),
        }
    }

    pub fn synchronize(&self) -> Result<()> {
        match self.runtime.cudart.as_ref() {
            Some(rt) => cuda_check(
                unsafe { (rt.event_synchronize)(self.raw) },
                "cudaEventSynchronize",
            ),
            None => Ok(()),
        }
    }

    pub fn query_ready(&self) -> Result<bool> {
        match self.runtime.cudart.as_ref() {
            Some(rt) => {
                let rc = unsafe { (rt.event_query)(self.raw) };
                if rc == CUDA_SUCCESS {
                    Ok(true)
                } else if rc == CUDA_ERROR_NOT_READY {
                    Ok(false)
                } else {
                    Err(Sm75Error::Cuda {
                        code: rc,
                        msg: format!("cudaEventQuery failed: {rc}"),
                    })
                }
            }
            None => Ok(true),
        }
    }

    /// Elapsed GPU time in milliseconds between `start` and `self` (`cudaEventElapsedTime`).
    /// Both events must have been created via `CudaRuntime::create_timing_event` and completed.
    pub fn elapsed_ms_since(&self, start: &CudaEvent) -> Result<f32> {
        match self.runtime.cudart.as_ref() {
            Some(rt) => {
                let f = rt.event_elapsed_time.ok_or_else(|| Sm75Error::Cuda {
                    code: -1,
                    msg: "cudaEventElapsedTime symbol missing".to_string(),
                })?;
                let mut ms: f32 = 0.0;
                cuda_check(
                    unsafe { f(&mut ms, start.raw, self.raw) },
                    "cudaEventElapsedTime",
                )?;
                Ok(ms)
            }
            None => Ok(0.0),
        }
    }
}

impl Drop for CudaEvent {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            if let Some(rt) = self.runtime.cudart.as_ref() {
                let _ = unsafe { (rt.event_destroy)(self.raw) };
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct CublasLtGemmKey {
    m: i32,
    n: i32,
    k: i32,
    lda: i64,
    ldb: i64,
    ldc: i64,
    alpha_bits: u32,
    beta_bits: u32,
    align_a: u32,
    align_b: u32,
    align_c: u32,
    is_i8_i32: bool,
}

impl CublasLtGemmKey {
    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn row_major_nt(
        m: i32,
        n: i32,
        k: i32,
        alpha: f32,
        beta: f32,
        b_as_a_cm: *const c_void,
        a_as_b_cm: *const c_void,
        c_cm: *const c_void,
    ) -> Self {
        Self {
            m,
            n,
            k,
            lda: k as i64,
            ldb: k as i64,
            ldc: n as i64,
            alpha_bits: alpha.to_bits(),
            beta_bits: beta.to_bits(),
            align_a: ptr_align_bucket(b_as_a_cm),
            align_b: ptr_align_bucket(a_as_b_cm),
            align_c: ptr_align_bucket(c_cm),
            is_i8_i32: false,
        }
    }

    #[inline]
    fn row_major_nt_i8(
        m: i32,
        n: i32,
        k: i32,
        b_as_a_cm: *const c_void,
        a_as_b_cm: *const c_void,
        c_cm: *const c_void,
    ) -> Self {
        Self {
            m,
            n,
            k,
            lda: k as i64,
            ldb: k as i64,
            ldc: n as i64,
            alpha_bits: 1u32,
            beta_bits: 0u32,
            align_a: ptr_align_bucket(b_as_a_cm),
            align_b: ptr_align_bucket(a_as_b_cm),
            align_c: ptr_align_bucket(c_cm),
            is_i8_i32: true,
        }
    }
}

struct CachedCublasLtPlan {
    matmul_desc: *mut c_void,
    a_desc: *mut c_void,
    b_desc: *mut c_void,
    c_desc: *mut c_void,
    algo: CublasLtMatmulAlgo,
    workspace_size: usize,
}

struct CublasLtState {
    runtime: Arc<CudaRuntime>,
    handle: *mut c_void,
    workspace: Option<DeviceBuffer>,
    cache: HashMap<CublasLtGemmKey, Option<CachedCublasLtPlan>>,
}

unsafe impl Send for CublasLtState {}

impl CublasLtState {
    fn destroy_descriptors(
        lt_api: &CublasLtApi,
        matmul_desc: *mut c_void,
        a_desc: *mut c_void,
        b_desc: *mut c_void,
        c_desc: *mut c_void,
        pref: *mut c_void,
    ) {
        if !pref.is_null() {
            let _ = unsafe { (lt_api.matmul_preference_destroy)(pref) };
        }
        if !c_desc.is_null() {
            let _ = unsafe { (lt_api.matrix_layout_destroy)(c_desc) };
        }
        if !b_desc.is_null() {
            let _ = unsafe { (lt_api.matrix_layout_destroy)(b_desc) };
        }
        if !a_desc.is_null() {
            let _ = unsafe { (lt_api.matrix_layout_destroy)(a_desc) };
        }
        if !matmul_desc.is_null() {
            let _ = unsafe { (lt_api.matmul_desc_destroy)(matmul_desc) };
        }
    }

    fn clear_cache_entries(
        cache: &mut HashMap<CublasLtGemmKey, Option<CachedCublasLtPlan>>,
        lt_api: &CublasLtApi,
    ) {
        for (_, entry) in cache.drain() {
            if let Some(plan) = entry {
                Self::destroy_descriptors(
                    lt_api,
                    plan.matmul_desc,
                    plan.a_desc,
                    plan.b_desc,
                    plan.c_desc,
                    std::ptr::null_mut(),
                );
            }
        }
    }

    fn build_plan(&self, lt_api: &CublasLtApi, key: CublasLtGemmKey) -> Option<CachedCublasLtPlan> {
        let mut matmul_desc: *mut c_void = std::ptr::null_mut();
        let mut a_desc: *mut c_void = std::ptr::null_mut();
        let mut b_desc: *mut c_void = std::ptr::null_mut();
        let mut c_desc: *mut c_void = std::ptr::null_mut();
        let mut pref: *mut c_void = std::ptr::null_mut();

        let cleanup = |md, ad, bd, cd, pr| {
            Self::destroy_descriptors(lt_api, md, ad, bd, cd, pr);
        };

        // 1. Operation descriptor: FP32 (for FP16 GEMM) or INT32 (for INT8 IMMA GEMM),
        //    col-major op(A)=T, op(B)=N.
        let (compute_type, scale_type, ab_dtype, cd_dtype) = if key.is_i8_i32 {
            (CUBLAS_COMPUTE_32I, CUDA_R_32I, CUDA_R_8I, CUDA_R_32I)
        } else {
            (CUBLAS_COMPUTE_32F, CUDA_R_32F, CUDA_R_16F, CUDA_R_16F)
        };
        if unsafe { (lt_api.matmul_desc_create)(&mut matmul_desc, compute_type, scale_type) }
            != CUBLAS_STATUS_SUCCESS
        {
            cleanup(matmul_desc, a_desc, b_desc, c_desc, pref);
            return None;
        }
        let trans_a: c_int = CUBLAS_OP_T;
        let trans_b: c_int = CUBLAS_OP_N;
        if unsafe {
            (lt_api.matmul_desc_set_attribute)(
                matmul_desc,
                CUBLASLT_MATMUL_DESC_TRANSA,
                (&trans_a as *const c_int) as *const c_void,
                std::mem::size_of::<c_int>(),
            )
        } != CUBLAS_STATUS_SUCCESS
            || unsafe {
                (lt_api.matmul_desc_set_attribute)(
                    matmul_desc,
                    CUBLASLT_MATMUL_DESC_TRANSB,
                    (&trans_b as *const c_int) as *const c_void,
                    std::mem::size_of::<c_int>(),
                )
            } != CUBLAS_STATUS_SUCCESS
        {
            cleanup(matmul_desc, a_desc, b_desc, c_desc, pref);
            return None;
        }

        // 2. Column-major matrix storage layouts matching row-major C[M, N] = A[M, K] @ B[N, K]^T:
        //    A_cm (= B) is [K, N] ld=K; B_cm (= A) is [K, M] ld=K; C_cm (= C) is [N, M] ld=N.
        if unsafe {
            (lt_api.matrix_layout_create)(
                &mut a_desc,
                ab_dtype,
                key.k as u64,
                key.n as u64,
                key.lda,
            )
        } != CUBLAS_STATUS_SUCCESS
            || unsafe {
                (lt_api.matrix_layout_create)(
                    &mut b_desc,
                    ab_dtype,
                    key.k as u64,
                    key.m as u64,
                    key.ldb,
                )
            } != CUBLAS_STATUS_SUCCESS
            || unsafe {
                (lt_api.matrix_layout_create)(
                    &mut c_desc,
                    cd_dtype,
                    key.n as u64,
                    key.m as u64,
                    key.ldc,
                )
            } != CUBLAS_STATUS_SUCCESS
        {
            cleanup(matmul_desc, a_desc, b_desc, c_desc, pref);
            return None;
        }

        // 3. Heuristic preference (#2010): strictly forbid REDUCTION_SCHEME_INPLACE on FP16.
        //    For INT32 outputs (`CUBLAS_COMPUTE_32I`), all reduction schemes are exact.
        if unsafe { (lt_api.matmul_preference_create)(&mut pref) } != CUBLAS_STATUS_SUCCESS {
            cleanup(matmul_desc, a_desc, b_desc, c_desc, pref);
            return None;
        }
        let max_ws_bytes = self.workspace.as_ref().map_or(0u64, |w| w.len() as u64);
        let red_mask: u32 = if key.is_i8_i32 {
            CUBLASLT_REDUCTION_SCHEME_MASK
        } else {
            CUBLASLT_SAFE_REDUCTION_SCHEME_MASK
        };
        let align_a: u32 = key.align_a;
        let align_b: u32 = key.align_b;
        let align_c: u32 = key.align_c;
        if unsafe {
            (lt_api.matmul_preference_set_attribute)(
                pref,
                CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK,
                (&red_mask as *const u32) as *const c_void,
                std::mem::size_of::<u32>(),
            )
        } != CUBLAS_STATUS_SUCCESS
            || unsafe {
                (lt_api.matmul_preference_set_attribute)(
                    pref,
                    CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                    (&max_ws_bytes as *const u64) as *const c_void,
                    std::mem::size_of::<u64>(),
                )
            } != CUBLAS_STATUS_SUCCESS
            || unsafe {
                (lt_api.matmul_preference_set_attribute)(
                    pref,
                    CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_A_BYTES,
                    (&align_a as *const u32) as *const c_void,
                    std::mem::size_of::<u32>(),
                )
            } != CUBLAS_STATUS_SUCCESS
            || unsafe {
                (lt_api.matmul_preference_set_attribute)(
                    pref,
                    CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_B_BYTES,
                    (&align_b as *const u32) as *const c_void,
                    std::mem::size_of::<u32>(),
                )
            } != CUBLAS_STATUS_SUCCESS
            || unsafe {
                (lt_api.matmul_preference_set_attribute)(
                    pref,
                    CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_C_BYTES,
                    (&align_c as *const u32) as *const c_void,
                    std::mem::size_of::<u32>(),
                )
            } != CUBLAS_STATUS_SUCCESS
            || unsafe {
                (lt_api.matmul_preference_set_attribute)(
                    pref,
                    CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_D_BYTES,
                    (&align_c as *const u32) as *const c_void,
                    std::mem::size_of::<u32>(),
                )
            } != CUBLAS_STATUS_SUCCESS
        {
            cleanup(matmul_desc, a_desc, b_desc, c_desc, pref);
            return None;
        }

        // 4. Query SM75-native heuristic candidates (never hardcode SM70-only algo_id=21).
        let mut results = [CublasLtMatmulHeuristicResult::default(); CUBLASLT_HEURISTIC_CANDIDATES];
        let mut returned_count: c_int = 0;
        let rc = unsafe {
            (lt_api.matmul_algo_get_heuristic)(
                self.handle,
                matmul_desc,
                a_desc,
                b_desc,
                c_desc,
                c_desc,
                pref,
                CUBLASLT_HEURISTIC_CANDIDATES as c_int,
                results.as_mut_ptr(),
                &mut returned_count,
            )
        };
        let _ = unsafe { (lt_api.matmul_preference_destroy)(pref) };
        pref = std::ptr::null_mut();

        if rc != CUBLAS_STATUS_SUCCESS || returned_count <= 0 {
            cleanup(matmul_desc, a_desc, b_desc, c_desc, pref);
            return None;
        }

        let n_algos = (returned_count.max(0) as usize).min(results.len());
        let chosen = results[..n_algos].iter().find(|r| {
            r.state == CUBLAS_STATUS_SUCCESS && (r.workspace_size as u64) <= max_ws_bytes
        });

        match chosen {
            Some(best) => Some(CachedCublasLtPlan {
                matmul_desc,
                a_desc,
                b_desc,
                c_desc,
                algo: best.algo,
                workspace_size: best.workspace_size,
            }),
            None => {
                cleanup(matmul_desc, a_desc, b_desc, c_desc, pref);
                None
            }
        }
    }
}

impl Drop for CublasLtState {
    fn drop(&mut self) {
        if let Some(lt_api) = self.runtime.cublas_lt.as_ref() {
            Self::clear_cache_entries(&mut self.cache, lt_api);
            if !self.handle.is_null() {
                let _ = unsafe { (lt_api.destroy)(self.handle) };
                self.handle = std::ptr::null_mut();
            }
        }
    }
}

/// Dynamic cuBLAS handle with SM75 Tensor Core math and cached cuBLASLt Split-K safe GEMM (#2010).
pub struct CublasHandle {
    runtime: Arc<CudaRuntime>,
    raw: *mut c_void,
    current_stream: AtomicPtr<c_void>,
    lt_state: Option<Mutex<CublasLtState>>,
}

unsafe impl Send for CublasHandle {}

impl CublasHandle {
    pub fn set_stream(&self, stream: &CudaStream) -> Result<()> {
        self.current_stream.store(stream.raw(), Ordering::Release);
        if let (Some(api), false) = (self.runtime.cublas.as_ref(), self.raw.is_null()) {
            let rc = unsafe { (api.set_stream)(self.raw, stream.raw()) };
            if rc != CUBLAS_STATUS_SUCCESS {
                return Err(Sm75Error::Cuda {
                    code: rc,
                    msg: format!("cublasSetStream_v2 failed: {rc}"),
                });
            }
        }
        Ok(())
    }

    /// Row-major `C[M, N] = alpha * A[M, K] @ B[N, K]^T + beta * C[M, N]` in FP16 with FP32 accumulate.
    ///
    /// Uses cached `cublasLtMatmul` with `CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK = NONE | COMPUTE_TYPE`
    /// (#2010) to prevent SM75 FP16 in-place Split-K corruption, falling back to `cublasGemmEx`
    /// with a one-time structured warning only when `libcublasLt.so` is absent or no heuristic matches.
    ///
    /// # Safety
    /// `a`, `b`, `c` must point to valid device FP16 tensors of matching shapes.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gemm_f16_row_major_nt(
        &self,
        m: i32,
        n: i32,
        k: i32,
        alpha: f32,
        a: *const c_void,
        b: *const c_void,
        beta: f32,
        c: *mut c_void,
    ) -> Result<()> {
        if self.raw.is_null() {
            return Ok(());
        }

        if m > 0 && n > 0 && k > 0 {
            if let (Some(lt_api), Some(lt_mutex)) =
                (self.runtime.cublas_lt.as_ref(), self.lt_state.as_ref())
            {
                let key = CublasLtGemmKey::row_major_nt(
                    m,
                    n,
                    k,
                    alpha,
                    beta,
                    b,
                    a,
                    c as *const c_void,
                );
                let mut state = lt_mutex.lock();
                if !state.cache.contains_key(&key) {
                    if state.cache.len() >= MAX_CUBLASLT_CACHE_ENTRIES {
                        CublasLtState::clear_cache_entries(&mut state.cache, lt_api);
                    }
                    let built = state.build_plan(lt_api, key);
                    if built.is_none() {
                        warn_cublaslt_fallback_once(
                            "cublasLtMatmulAlgoGetHeuristic returned no safe candidate",
                            m,
                            n,
                            k,
                        );
                    }
                    state.cache.insert(key, built);
                }
                let state_ref: &CublasLtState = &state;
                if let Some(Some(plan)) = state_ref.cache.get(&key) {
                    let stream_raw = self.current_stream.load(Ordering::Acquire);
                    let (ws_ptr, ws_bytes) = if plan.workspace_size == 0 {
                        (std::ptr::null_mut(), 0usize)
                    } else if let Some(ref ws) = state_ref.workspace {
                        (ws.raw_mut_ptr(), ws.len())
                    } else {
                        (std::ptr::null_mut(), 0usize)
                    };
                    let rc = (lt_api.matmul)(
                        state_ref.handle,
                        plan.matmul_desc,
                        (&alpha as *const f32) as *const c_void,
                        b,
                        plan.a_desc,
                        a,
                        plan.b_desc,
                        (&beta as *const f32) as *const c_void,
                        c as *const c_void,
                        plan.c_desc,
                        c,
                        plan.c_desc,
                        &plan.algo as *const CublasLtMatmulAlgo,
                        ws_ptr,
                        ws_bytes,
                        stream_raw,
                    );
                    if rc != CUBLAS_STATUS_SUCCESS {
                        return Err(Sm75Error::Cuda {
                            code: rc,
                            msg: format!(
                                "cublasLtMatmul(m={m}, n={n}, k={k}) failed with status {rc}"
                            ),
                        });
                    }
                    return Ok(());
                }
            } else {
                warn_cublaslt_fallback_once("libcublasLt.so unavailable on host", m, n, k);
            }
        }

        if let Some(api) = self.runtime.cublas.as_ref() {
            let gemm_ex = api.gemm_ex.ok_or_else(|| Sm75Error::Cuda {
                code: -1,
                msg: "cublasGemmEx symbol missing".to_string(),
            })?;
            // Column-major C^T[N, M] = B^T[N, K]^T @ A^T[K, M] => transa=T, transb=N.
            // Never use SM70-only algo_id=21; default Tensor Core path is safe fallback.
            let rc = gemm_ex(
                self.raw,
                CUBLAS_OP_T,
                CUBLAS_OP_N,
                n,
                m,
                k,
                (&alpha as *const f32) as *const c_void,
                b,
                CUDA_R_16F,
                k,
                a,
                CUDA_R_16F,
                k,
                (&beta as *const f32) as *const c_void,
                c,
                CUDA_R_16F,
                n,
                CUBLAS_COMPUTE_32F,
                CUBLAS_GEMM_DEFAULT_TENSOR_OP,
            );
            if rc != CUBLAS_STATUS_SUCCESS {
                return Err(Sm75Error::Cuda {
                    code: rc,
                    msg: format!("cublasGemmEx failed with status {rc}"),
                });
            }
        }
        Ok(())
    }

    /// Row-major INT8 Tensor-Core GEMM `C_i32[M, N] = A_i8[M, K] @ B_i8[N, K]^T` using
    /// cached `cublasLtMatmul` (`CUDA_R_8I`, `CUBLAS_COMPUTE_32I`, `CUDA_R_32I`), falling back
    /// cleanly to `cublasGemmEx` (`CUBLAS_COMPUTE_32I`) when `libcublasLt.so` is absent or no
    /// heuristic matches.
    ///
    /// # Safety
    /// `d_a_i8`, `d_b_i8`, and `d_c_i32` must be valid device addresses for row-major
    /// `A[M, K]` (`i8`), `B[N, K]` (`i8`), and `C[M, N]` (`i32`) on the active CUDA device.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gemm_i8_row_major_nt(
        &self,
        m: i32,
        n: i32,
        k: i32,
        d_a_i8: u64,
        d_b_i8: u64,
        d_c_i32: u64,
        stream: &CudaStream,
    ) -> Result<()> {
        if m < 0 || n < 0 || k < 0 {
            return Err(Sm75Error::InvalidConfig(format!(
                "gemm_i8_row_major_nt negative dims: m={m}, n={n}, k={k}"
            )));
        }
        if m == 0 || n == 0 || k == 0 {
            return Ok(());
        }
        let a_ptr = d_a_i8 as usize as *const c_void;
        let b_ptr = d_b_i8 as usize as *const c_void;
        let c_ptr = d_c_i32 as usize as *mut c_void;

        if self.raw.is_null() {
            if self.runtime.is_mock() && d_a_i8 != 0 && d_b_i8 != 0 && d_c_i32 != 0 {
                let a_slice = std::slice::from_raw_parts(a_ptr as *const i8, (m as usize) * (k as usize));
                let b_slice = std::slice::from_raw_parts(b_ptr as *const i8, (n as usize) * (k as usize));
                let c_slice = std::slice::from_raw_parts_mut(c_ptr as *mut i32, (m as usize) * (n as usize));
                for row in 0..(m as usize) {
                    let a_row = &a_slice[row * (k as usize)..(row + 1) * (k as usize)];
                    for col in 0..(n as usize) {
                        let b_row = &b_slice[col * (k as usize)..(col + 1) * (k as usize)];
                        let mut acc: i32 = 0;
                        for kk in 0..(k as usize) {
                            acc = acc.wrapping_add((a_row[kk] as i32) * (b_row[kk] as i32));
                        }
                        c_slice[row * (n as usize) + col] = acc;
                    }
                }
            }
            return Ok(());
        }

        let alpha_i32: i32 = 1;
        let beta_i32: i32 = 0;

        if let (Some(lt_api), Some(lt_mutex)) =
            (self.runtime.cublas_lt.as_ref(), self.lt_state.as_ref())
        {
            let key = CublasLtGemmKey::row_major_nt_i8(m, n, k, b_ptr, a_ptr, c_ptr as *const c_void);
            let mut state = lt_mutex.lock();
            if !state.cache.contains_key(&key) {
                if state.cache.len() >= MAX_CUBLASLT_CACHE_ENTRIES {
                    CublasLtState::clear_cache_entries(&mut state.cache, lt_api);
                }
                let built = state.build_plan(lt_api, key);
                state.cache.insert(key, built);
            }
            let state_ref: &CublasLtState = &state;
            if let Some(Some(plan)) = state_ref.cache.get(&key) {
                let (ws_ptr, ws_bytes) = if plan.workspace_size == 0 {
                    (std::ptr::null_mut(), 0usize)
                } else if let Some(ref ws) = state_ref.workspace {
                    (ws.raw_mut_ptr(), ws.len())
                } else {
                    (std::ptr::null_mut(), 0usize)
                };
                let rc = (lt_api.matmul)(
                    state_ref.handle,
                    plan.matmul_desc,
                    (&alpha_i32 as *const i32) as *const c_void,
                    b_ptr,
                    plan.a_desc,
                    a_ptr,
                    plan.b_desc,
                    (&beta_i32 as *const i32) as *const c_void,
                    c_ptr as *const c_void,
                    plan.c_desc,
                    c_ptr,
                    plan.c_desc,
                    &plan.algo as *const CublasLtMatmulAlgo,
                    ws_ptr,
                    ws_bytes,
                    stream.raw(),
                );
                if rc != CUBLAS_STATUS_SUCCESS {
                    return Err(Sm75Error::Cuda {
                        code: rc,
                        msg: format!(
                            "cublasLtMatmul(INT8, m={m}, n={n}, k={k}) failed with status {rc}"
                        ),
                    });
                }
                return Ok(());
            }
        }

        self.set_stream(stream)?;
        if let Some(api) = self.runtime.cublas.as_ref() {
            let gemm_ex = api.gemm_ex.ok_or_else(|| Sm75Error::Cuda {
                code: -1,
                msg: "cublasGemmEx symbol missing for INT8 fallback".to_string(),
            })?;
            let rc = gemm_ex(
                self.raw,
                CUBLAS_OP_T,
                CUBLAS_OP_N,
                n,
                m,
                k,
                (&alpha_i32 as *const i32) as *const c_void,
                b_ptr,
                CUDA_R_8I,
                k,
                a_ptr,
                CUDA_R_8I,
                k,
                (&beta_i32 as *const i32) as *const c_void,
                c_ptr,
                CUDA_R_32I,
                n,
                CUBLAS_COMPUTE_32I,
                CUBLAS_GEMM_DEFAULT_TENSOR_OP,
            );
            if rc != CUBLAS_STATUS_SUCCESS {
                return Err(Sm75Error::Cuda {
                    code: rc,
                    msg: format!(
                        "cublasGemmEx(INT8, m={m}, n={n}, k={k}) failed with status {rc}"
                    ),
                });
            }
        }
        Ok(())
    }
}

impl Drop for CublasHandle {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            if let Some(api) = self.runtime.cublas.as_ref() {
                let _ = unsafe { (api.destroy)(self.raw) };
            }
        }
    }
}

/// Dynamic NCCL communicator enforcing ZERO NCCL calls inside `ThreadLocalCudaGraph` captures!
pub struct NcclComm {
    runtime: Arc<CudaRuntime>,
    raw: *mut c_void,
    rank: usize,
    world_size: usize,
    device_id: i32,
}

unsafe impl Send for NcclComm {}

impl std::fmt::Debug for NcclComm {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("NcclComm")
            .field("rank", &self.rank)
            .field("world_size", &self.world_size)
            .field("device_id", &self.device_id)
            .finish()
    }
}

impl NcclComm {
    pub fn rank(&self) -> usize {
        self.rank
    }

    pub fn world_size(&self) -> usize {
        self.world_size
    }

    pub fn device_id(&self) -> i32 {
        self.device_id
    }

    pub fn is_real(&self) -> bool {
        !self.raw.is_null() && self.runtime.has_nccl()
    }

    /// FP16 AllReduce Sum. Strictly rejected if called while a thread-local CUDA Graph capture is active!
    ///
    /// # Safety
    /// `sendbuf` and `recvbuf` must point to at least `count` FP16 elements on `self.device_id`.
    pub unsafe fn all_reduce_f16(
        &self,
        sendbuf: *const c_void,
        recvbuf: *mut c_void,
        count: usize,
        stream: &CudaStream,
    ) -> Result<()> {
        assert_nccl_forbidden_during_capture("ncclAllReduce(FP16)")?;
        if let (Some(api), false) = (self.runtime.nccl.as_ref(), self.raw.is_null()) {
            let rc = (api.all_reduce)(
                sendbuf,
                recvbuf,
                count,
                NCCL_FLOAT16,
                NCCL_SUM,
                self.raw,
                stream.raw(),
            );
            if rc != NCCL_SUCCESS {
                return Err(Sm75Error::Cuda {
                    code: rc,
                    msg: format!("ncclAllReduce(FP16) failed with code {rc}"),
                });
            }
        } else if self.runtime.is_mock()
            && !sendbuf.is_null()
            && !recvbuf.is_null()
            && sendbuf != recvbuf as *const c_void
            && count > 0
        {
            std::ptr::copy_nonoverlapping(
                sendbuf as *const u8,
                recvbuf as *mut u8,
                count * 2,
            );
        }
        Ok(())
    }

    /// FP32 AllReduce Sum. Strictly rejected during thread-local CUDA Graph capture!
    ///
    /// # Safety
    /// `sendbuf` and `recvbuf` must point to at least `count` FP32 elements on `self.device_id`.
    pub unsafe fn all_reduce_f32(
        &self,
        sendbuf: *const c_void,
        recvbuf: *mut c_void,
        count: usize,
        stream: &CudaStream,
    ) -> Result<()> {
        assert_nccl_forbidden_during_capture("ncclAllReduce(FP32)")?;
        if let (Some(api), false) = (self.runtime.nccl.as_ref(), self.raw.is_null()) {
            let rc = (api.all_reduce)(
                sendbuf,
                recvbuf,
                count,
                NCCL_FLOAT32,
                NCCL_SUM,
                self.raw,
                stream.raw(),
            );
            if rc != NCCL_SUCCESS {
                return Err(Sm75Error::Cuda {
                    code: rc,
                    msg: format!("ncclAllReduce(FP32) failed with code {rc}"),
                });
            }
        } else if self.runtime.is_mock()
            && !sendbuf.is_null()
            && !recvbuf.is_null()
            && sendbuf != recvbuf as *const c_void
            && count > 0
        {
            std::ptr::copy_nonoverlapping(
                sendbuf as *const u8,
                recvbuf as *mut u8,
                count * 4,
            );
        }
        Ok(())
    }

    /// FP16 AllGather. Strictly rejected during thread-local CUDA Graph capture!
    ///
    /// # Safety
    /// `sendbuf` must have `send_count` FP16 elements and `recvbuf` `send_count * world_size` FP16 elements.
    pub unsafe fn all_gather_f16(
        &self,
        sendbuf: *const c_void,
        recvbuf: *mut c_void,
        send_count: usize,
        stream: &CudaStream,
    ) -> Result<()> {
        assert_nccl_forbidden_during_capture("ncclAllGather(FP16)")?;
        if let (Some(api), false) = (self.runtime.nccl.as_ref(), self.raw.is_null()) {
            let rc = (api.all_gather)(
                sendbuf,
                recvbuf,
                send_count,
                NCCL_FLOAT16,
                self.raw,
                stream.raw(),
            );
            if rc != NCCL_SUCCESS {
                return Err(Sm75Error::Cuda {
                    code: rc,
                    msg: format!("ncclAllGather(FP16) failed with code {rc}"),
                });
            }
        } else if self.runtime.is_mock()
            && !sendbuf.is_null()
            && !recvbuf.is_null()
            && send_count > 0
        {
            let chunk_bytes = send_count * 2;
            let dst = (recvbuf as *mut u8).add(self.rank * chunk_bytes);
            if sendbuf as *const u8 != dst as *const u8 {
                std::ptr::copy(sendbuf as *const u8, dst, chunk_bytes);
            }
        }
        Ok(())
    }

    /// INT32 AllGather. Strictly rejected during thread-local CUDA Graph capture!
    ///
    /// # Safety
    /// `sendbuf` must have `send_count` `i32` elements and `recvbuf` `send_count * world_size` `i32` elements.
    pub unsafe fn all_gather_i32(
        &self,
        sendbuf: *const c_void,
        recvbuf: *mut c_void,
        send_count: usize,
        stream: &CudaStream,
    ) -> Result<()> {
        assert_nccl_forbidden_during_capture("ncclAllGather(INT32)")?;
        if let (Some(api), false) = (self.runtime.nccl.as_ref(), self.raw.is_null()) {
            let rc = (api.all_gather)(
                sendbuf,
                recvbuf,
                send_count,
                NCCL_INT32,
                self.raw,
                stream.raw(),
            );
            if rc != NCCL_SUCCESS {
                return Err(Sm75Error::Cuda {
                    code: rc,
                    msg: format!("ncclAllGather(INT32) failed with code {rc}"),
                });
            }
        } else if self.runtime.is_mock()
            && !sendbuf.is_null()
            && !recvbuf.is_null()
            && send_count > 0
        {
            let chunk_bytes = send_count * 4;
            let dst = (recvbuf as *mut u8).add(self.rank * chunk_bytes);
            if sendbuf as *const u8 != dst as *const u8 {
                std::ptr::copy(sendbuf as *const u8, dst, chunk_bytes);
            }
        }
        Ok(())
    }

    /// FP16 ReduceScatter Sum. Strictly rejected during thread-local CUDA Graph capture!
    ///
    /// # Safety
    /// `sendbuf` must have `recv_count * world_size` FP16 elements and `recvbuf` `recv_count` FP16 elements.
    pub unsafe fn reduce_scatter_f16(
        &self,
        sendbuf: *const c_void,
        recvbuf: *mut c_void,
        recv_count: usize,
        stream: &CudaStream,
    ) -> Result<()> {
        assert_nccl_forbidden_during_capture("ncclReduceScatter(FP16)")?;
        if let (Some(api), false) = (self.runtime.nccl.as_ref(), self.raw.is_null()) {
            let rc = (api.reduce_scatter)(
                sendbuf,
                recvbuf,
                recv_count,
                NCCL_FLOAT16,
                NCCL_SUM,
                self.raw,
                stream.raw(),
            );
            if rc != NCCL_SUCCESS {
                return Err(Sm75Error::Cuda {
                    code: rc,
                    msg: format!("ncclReduceScatter(FP16) failed with code {rc}"),
                });
            }
        } else if self.runtime.is_mock()
            && !sendbuf.is_null()
            && !recvbuf.is_null()
            && recv_count > 0
        {
            let chunk_bytes = recv_count * 2;
            let src = (sendbuf as *const u8).add(self.rank * chunk_bytes);
            if src != recvbuf as *const u8 {
                std::ptr::copy(src, recvbuf as *mut u8, chunk_bytes);
            }
        }
        Ok(())
    }
}

impl Drop for NcclComm {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            if let Some(api) = self.runtime.nccl.as_ref() {
                let _ = unsafe { (api.comm_destroy)(self.raw) };
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cuda_module_loading_defaults_eager_and_respects_user_override() {
        let mut captured: Option<(String, String)> = None;
        let applied = apply_cuda_module_loading_eager_with(
            |_| None,
            |k, v| captured = Some((k.to_string(), v.to_string())),
        );
        assert!(applied);
        assert_eq!(
            captured,
            Some(("CUDA_MODULE_LOADING".to_string(), "EAGER".to_string()))
        );

        let mut empty_captured: Option<(String, String)> = None;
        let applied_empty = apply_cuda_module_loading_eager_with(
            |_| Some(OsString::new()),
            |k, v| empty_captured = Some((k.to_string(), v.to_string())),
        );
        assert!(applied_empty);
        assert_eq!(
            empty_captured,
            Some(("CUDA_MODULE_LOADING".to_string(), "EAGER".to_string()))
        );

        let mut override_captured: Option<(String, String)> = None;
        let applied_override = apply_cuda_module_loading_eager_with(
            |_| Some(OsString::from("LAZY")),
            |k, v| override_captured = Some((k.to_string(), v.to_string())),
        );
        assert!(!applied_override);
        assert!(override_captured.is_none());
    }

    #[test]
    fn cublaslt_cache_key_and_alignment_bucketing() {
        assert_eq!(ptr_align_bucket(std::ptr::null()), 256);
        assert_eq!(ptr_align_bucket(0x1000 as *const c_void), 256);
        assert_eq!(ptr_align_bucket(0x1010 as *const c_void), 16);
        assert_eq!(ptr_align_bucket(0x1002 as *const c_void), 2);

        let k1 = CublasLtGemmKey::row_major_nt(
            4,
            2048,
            5120,
            1.0,
            0.0,
            0x1000 as *const c_void,
            0x2000 as *const c_void,
            0x3000 as *const c_void,
        );
        let k2 = CublasLtGemmKey::row_major_nt(
            4,
            2048,
            5120,
            1.0,
            1.0,
            0x1000 as *const c_void,
            0x2000 as *const c_void,
            0x3000 as *const c_void,
        );
        let k3 = CublasLtGemmKey::row_major_nt(
            4,
            2048,
            5120,
            1.0,
            0.0,
            0x1010 as *const c_void,
            0x2000 as *const c_void,
            0x3000 as *const c_void,
        );
        assert_ne!(k1, k2);
        assert_ne!(k1, k3);
        assert_eq!(k1.align_a, 256);
        assert_eq!(k3.align_a, 16);

        let k_i8 = CublasLtGemmKey::row_major_nt_i8(
            4,
            2048,
            5120,
            0x1000 as *const c_void,
            0x2000 as *const c_void,
            0x3000 as *const c_void,
        );
        assert_ne!(k1, k_i8);
        assert!(k_i8.is_i8_i32);
    }

    #[test]
    fn mock_gemm_i8_row_major_nt_matches_exact_i32_reference() {
        let rt = CudaRuntime::new_mock(1, DEFAULT_MOCK_T10_MEM_BYTES);
        let stream = rt.create_stream().unwrap();
        let cublas = rt.create_cublas().unwrap();

        // A[2, 4], B[3, 4] -> C[2, 3] = A @ B^T in i32
        let a_host: [i8; 8] = [1, -2, 3, -4, 5, 6, -7, 8];
        let b_host: [i8; 12] = [2, 0, -1, 3, -1, 4, 2, 1, 3, -3, 1, -2];
        let mut a_dev = rt.alloc_device(a_host.len()).unwrap();
        let mut b_dev = rt.alloc_device(b_host.len()).unwrap();
        let c_dev = rt.alloc_device(6 * std::mem::size_of::<i32>()).unwrap();
        a_dev
            .copy_from_host(unsafe {
                std::slice::from_raw_parts(a_host.as_ptr() as *const u8, a_host.len())
            })
            .unwrap();
        b_dev
            .copy_from_host(unsafe {
                std::slice::from_raw_parts(b_host.as_ptr() as *const u8, b_host.len())
            })
            .unwrap();

        unsafe {
            cublas
                .gemm_i8_row_major_nt(
                    2,
                    3,
                    4,
                    a_dev.device_addr(),
                    b_dev.device_addr(),
                    c_dev.device_addr(),
                    &stream,
                )
                .unwrap();
        }
        let mut c_bytes = [0u8; 24];
        c_dev.copy_to_host(&mut c_bytes).unwrap();
        let c_out: Vec<i32> = c_bytes
            .chunks_exact(4)
            .map(|ch| i32::from_ne_bytes([ch[0], ch[1], ch[2], ch[3]]))
            .collect();
        // Row 0: [1*2 + (-2)*0 + 3*(-1) + (-4)*3 = -13, 1*(-1)+(-2)*4+3*2+(-4)*1 = -7, 1*3+(-2)*(-3)+3*1+(-4)*(-2) = 20]
        // Row 1: [5*2 + 6*0 + (-7)*(-1) + 8*3 = 41, 5*(-1)+6*4+(-7)*2+8*1 = 13, 5*3+6*(-3)+(-7)*1+8*(-2) = -26]
        assert_eq!(c_out, vec![-13, -7, 20, 41, 13, -26]);
    }
}
