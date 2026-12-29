//! CUDA runtime, driver, cuBLAS, NCCL abstractions with `MockCpu` fallback
//! and `BlockingSyncGuard` for Tesla T10 P8 (~10 W) idle power drop.

use crate::ffi::{
    CublasApi, CublasLtApi, CudaDriverApi, CudartApi, NcclApi, CUBLAS_STATUS_SUCCESS,
    CUBLAS_TENSOR_OP_MATH, CUDA_DEV_ATTR_COMPUTE_CAPABILITY_MAJOR,
    CUDA_DEV_ATTR_COMPUTE_CAPABILITY_MINOR, CUDA_DEV_ATTR_MULTIPROCESSOR_COUNT,
    CUDA_DEVICE_SCHEDULE_BLOCKING_SYNC, CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED,
    CUDA_ERROR_SET_ON_ACTIVE_PROCESS, CUDA_EVENT_DEFAULT, CUDA_EVENT_DISABLE_TIMING,
    CUDA_HOST_ALLOC_DEFAULT, CUDA_MEMCPY_DEVICE_TO_DEVICE, CUDA_MEMCPY_DEVICE_TO_HOST,
    CUDA_MEMCPY_HOST_TO_DEVICE, CUDA_STREAM_NON_BLOCKING, CUDA_SUCCESS, NCCL_SUCCESS,
};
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

pub(super) const DEFAULT_CUBLASLT_WORKSPACE_BYTES: usize = 8 * 1024 * 1024;
pub(super) const MAX_CUBLASLT_WORKSPACE_BYTES: usize = 64 * 1024 * 1024;
pub(super) const MAX_CUBLASLT_CACHE_ENTRIES: usize = 1024;
pub(super) const CUBLASLT_HEURISTIC_CANDIDATES: usize = 8;

// Standard CUDA / cuBLAS INT8 Tensor Core ABI constants (`library_types.h`, `cublas_api.h`).
pub(super) const CUDA_R_8I: c_int = 3;
pub(super) const CUDA_R_32I: c_int = 10;
pub(super) const CUBLAS_COMPUTE_32I: c_int = 72;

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
pub(super) fn warn_cublaslt_fallback_once(reason: &'static str, m: i32, n: i32, k: i32) {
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
pub(super) fn ptr_align_bucket(ptr: *const c_void) -> u32 {
    let addr = ptr as usize;
    if addr == 0 {
        256
    } else {
        1u32 << addr.trailing_zeros().min(8)
    }
}

pub(super) fn configured_cublaslt_workspace_bytes() -> usize {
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

    pub fn enable_peer_access(&self, device: i32, peer_device: i32) -> Result<()> {
        if device == peer_device {
            return Ok(());
        }
        self.set_device(device)?;
        match self.cudart.as_ref() {
            Some(rt) => {
                let rc = unsafe { (rt.device_enable_peer_access)(peer_device, 0) };
                if rc == CUDA_SUCCESS {
                    Ok(())
                } else if rc == CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED {
                    // Scrub sticky cudaErrorPeerAccessAlreadyEnabled so subsequent CUDA calls stay clean.
                    let _ = rt.clear_last_error();
                    Ok(())
                } else {
                    let _ = rt.clear_last_error();
                    Err(Sm75Error::Cuda {
                        code: rc,
                        msg: format!(
                            "cudaDeviceEnablePeerAccess(dev={device}, peer={peer_device}) failed: {rc}"
                        ),
                    })
                }
            }
            None => Ok(()),
        }
    }

    /// Best-effort peer-access teardown for broken P2P links, restoring active device and
    /// clearing any sticky CUDA error slot.
    pub fn disable_peer_access(&self, device: i32, peer_device: i32) {
        if device == peer_device {
            return;
        }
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

impl CudaRuntime {
    pub fn create_copy_stream(self: &Arc<Self>) -> Result<CudaStream> {
        let Some(rt) = &self.cudart else {
            return self.create_stream();
        };
        let (Some(range), Some(create)) =
            (rt.stream_priority_range, rt.stream_create_with_priority)
        else {
            return self.create_stream();
        };
        let (mut least, mut greatest) = (0, 0);
        let mut raw = std::ptr::null_mut();
        // SAFETY: CUDA initializes both priorities and returns an owned stream handle.
        unsafe {
            cuda_check(
                range(&mut least, &mut greatest),
                "cudaDeviceGetStreamPriorityRange",
            )?;
            cuda_check(
                create(&mut raw, CUDA_STREAM_NON_BLOCKING, least),
                "cudaStreamCreateWithPriority",
            )?;
        }
        Ok(CudaStream {
            runtime: self.clone(),
            raw,
        })
    }

    /// Copy between peer-enabled devices without host staging.
    ///
    /// # Safety
    /// Both pointers must belong to the indicated devices, cover `bytes`, and
    /// remain valid and free of conflicting accesses until the stream completes.
    pub unsafe fn memcpy_peer_async(
        &self,
        dst: (*mut c_void, i32),
        src: (*const c_void, i32),
        bytes: usize,
        stream: &CudaStream,
    ) -> Result<()> {
        crate::p2p::cuda_memcpy_peer_async_checked(
            dst.0,
            dst.1,
            src.0,
            src.1,
            bytes,
            stream.raw(),
            !self.is_mock(),
        )
    }
}


mod cublas;
mod nccl;
mod primitives;

use cublas::CublasLtState;
pub use cublas::CublasHandle;
pub use nccl::NcclComm;
pub use primitives::{CudaEvent, CudaStream, DeviceBuffer};

#[cfg(test)]
mod tests;
