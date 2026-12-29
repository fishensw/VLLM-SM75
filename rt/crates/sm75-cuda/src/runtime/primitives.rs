use super::{cuda_check, AlignedHostAlloc, CudaRuntime};
use crate::ffi::{
    CUDA_ERROR_NOT_READY, CUDA_MEMCPY_DEVICE_TO_HOST, CUDA_MEMCPY_HOST_TO_DEVICE, CUDA_SUCCESS,
};
use libc::c_void;
use sm75_core::{Result, Sm75Error};
use std::sync::atomic::Ordering;
use std::sync::Arc;

/// RAII GPU device memory buffer (`cudaMalloc` in RealCuda, 256-byte aligned host buffer in MockCpu).
pub struct DeviceBuffer {
    pub(super) runtime: Arc<CudaRuntime>,
    pub(super) real_ptr: *mut c_void,
    pub(super) mock_buf: Option<AlignedHostAlloc>,
    pub(super) len: usize,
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
    pub(super) runtime: Arc<CudaRuntime>,
    pub(super) raw: *mut c_void,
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
    pub(super) runtime: Arc<CudaRuntime>,
    pub(super) raw: *mut c_void,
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

