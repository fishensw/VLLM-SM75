//! Dynamic `libloading` bindings for `libcudart.so`, `libcuda.so.1`, `libcublas.so`,
//! `libcublasLt.so`, and `libnccl.so.2`.

use libc::{c_char, c_int, c_uint, c_void};
use libloading::Library;
use std::mem::ManuallyDrop;

pub const CUDA_SUCCESS: c_int = 0;
pub const CUDA_ERROR_DEVICES_UNAVAILABLE: c_int = 46;
pub const CUDA_ERROR_NO_DEVICE: c_int = 100;
pub const CUDA_ERROR_NOT_READY: c_int = 600;
pub const CUDA_ERROR_ILLEGAL_ADDRESS: c_int = 700;
pub const CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED: c_int = 704;
pub const CUDA_ERROR_MISALIGNED_ADDRESS: c_int = 716;
pub const CUDA_ERROR_LAUNCH_FAILURE: c_int = 719;
pub const CUDA_ERROR_COMPAT_NOT_SUPPORTED: c_int = 804;
pub const CUDA_ERROR_UNKNOWN: c_int = 999;
pub const CUDA_ERROR_SET_ON_ACTIVE_PROCESS: c_int = 36;

/// `cudaDeviceScheduleBlockingSync` (0x04) — allows idle Tesla T10 GPUs to drop to P8 (~10 W).
pub const CUDA_DEVICE_SCHEDULE_BLOCKING_SYNC: c_uint = 0x04;
pub const CUDA_STREAM_NON_BLOCKING: c_uint = 0x01;
pub const CUDA_EVENT_DEFAULT: c_uint = 0x00;
pub const CUDA_EVENT_DISABLE_TIMING: c_uint = 0x02;
pub const CUDA_HOST_ALLOC_DEFAULT: c_uint = 0x00;
/// `cudaHostAllocPortable` (0x01) — pinned host memory visible across ALL CUDA device contexts & DP islands.
pub const CUDA_HOST_ALLOC_PORTABLE: c_uint = 0x01;

/// `cudaStreamCaptureModeThreadLocal` (2) — mandatory to prevent multi-thread capture lockups.
pub const CUDA_STREAM_CAPTURE_MODE_THREAD_LOCAL: c_int = 2;

pub const CUDA_MEMCPY_HOST_TO_DEVICE: c_int = 1;
pub const CUDA_MEMCPY_DEVICE_TO_HOST: c_int = 2;
pub const CUDA_MEMCPY_DEVICE_TO_DEVICE: c_int = 3;
pub const CUDA_MEMCPY_DEFAULT: c_int = 4;

pub const CUDA_DEV_ATTR_MULTIPROCESSOR_COUNT: c_int = 16;
pub const CUDA_DEV_ATTR_PCI_BUS_ID: c_int = 33;
pub const CUDA_DEV_ATTR_PCI_DEVICE_ID: c_int = 34;
pub const CUDA_DEV_ATTR_PCI_DOMAIN_ID: c_int = 50;
pub const CUDA_DEV_ATTR_COMPUTE_CAPABILITY_MAJOR: c_int = 75;
pub const CUDA_DEV_ATTR_COMPUTE_CAPABILITY_MINOR: c_int = 76;

pub const CUBLAS_STATUS_SUCCESS: c_int = 0;
pub const CUBLAS_OP_N: c_int = 0;
pub const CUBLAS_OP_T: c_int = 1;
pub const CUBLAS_TENSOR_OP_MATH: c_int = 1;
pub const CUDA_R_16F: c_int = 2;
pub const CUDA_R_32F: c_int = 0;
pub const CUBLAS_COMPUTE_16F: c_int = 64;
pub const CUBLAS_COMPUTE_32F: c_int = 68;
pub const CUBLAS_GEMM_DEFAULT_TENSOR_OP: c_int = 99;

// cuBLASLt descriptor & heuristic preference constants (`cublasLt.h`, CUDA 11/12/13 ABI).
pub const CUBLASLT_MATMUL_DESC_COMPUTE_TYPE: c_int = 0;
pub const CUBLASLT_MATMUL_DESC_SCALE_TYPE: c_int = 1;
pub const CUBLASLT_MATMUL_DESC_POINTER_MODE: c_int = 2;
pub const CUBLASLT_MATMUL_DESC_TRANSA: c_int = 3;
pub const CUBLASLT_MATMUL_DESC_TRANSB: c_int = 4;

pub const CUBLASLT_MATMUL_PREF_SEARCH_MODE: c_int = 0;
pub const CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES: c_int = 1;
pub const CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK: c_int = 3;
pub const CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_A_BYTES: c_int = 5;
pub const CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_B_BYTES: c_int = 6;
pub const CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_C_BYTES: c_int = 7;
pub const CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_D_BYTES: c_int = 8;

pub const CUBLASLT_REDUCTION_SCHEME_NONE: u32 = 0;
pub const CUBLASLT_REDUCTION_SCHEME_INPLACE: u32 = 1;
pub const CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE: u32 = 2;
pub const CUBLASLT_REDUCTION_SCHEME_OUTPUT_TYPE: u32 = 4;
pub const CUBLASLT_REDUCTION_SCHEME_MASK: u32 = 0x7;

/// Safe SM75 reduction mask (#2010): allows non-Split-K (`NONE`) and FP32 workspace Split-K
/// (`COMPUTE_TYPE`), strictly forbidding `REDUCTION_SCHEME_INPLACE` FP16 Split-K corruption.
pub const CUBLASLT_SAFE_REDUCTION_SCHEME_MASK: u32 =
    CUBLASLT_REDUCTION_SCHEME_NONE | CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE;

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CublasLtMatmulAlgo {
    pub data: [u64; 8],
}

impl Default for CublasLtMatmulAlgo {
    fn default() -> Self {
        Self { data: [0u64; 8] }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct CublasLtMatmulHeuristicResult {
    pub algo: CublasLtMatmulAlgo,
    pub workspace_size: usize,
    pub state: c_int,
    pub waves_count: f32,
    pub reserved: [c_int; 4],
}

impl Default for CublasLtMatmulHeuristicResult {
    fn default() -> Self {
        Self {
            algo: CublasLtMatmulAlgo::default(),
            workspace_size: 0,
            state: CUBLAS_STATUS_SUCCESS,
            waves_count: 0.0,
            reserved: [0; 4],
        }
    }
}

pub const NCCL_SUCCESS: c_int = 0;
pub const NCCL_INT32: c_int = 2;
pub const NCCL_UINT32: c_int = 3;
pub const NCCL_FLOAT16: c_int = 6;
pub const NCCL_FLOAT32: c_int = 7;
pub const NCCL_SUM: c_int = 0;

#[inline]
fn load_lib_any(names: &[&str]) -> Option<Library> {
    for name in names {
        // SAFETY: Standard dynamic library loading.
        if let Ok(lib) = unsafe { Library::new(name) } {
            return Some(lib);
        }
    }
    None
}

#[inline]
fn get_sym<T: Copy>(lib: &Library, sym: &[u8]) -> Option<T> {
    // SAFETY: Symbol types match the official CUDA / cuBLAS / NCCL C headers.
    unsafe { lib.get::<T>(sym).ok().map(|s| *s) }
}

pub struct CudartApi {
    pub get_device_count: unsafe extern "C" fn(*mut c_int) -> c_int,
    pub set_device: unsafe extern "C" fn(c_int) -> c_int,
    pub get_device: unsafe extern "C" fn(*mut c_int) -> c_int,
    pub set_device_flags: unsafe extern "C" fn(c_uint) -> c_int,
    pub device_synchronize: unsafe extern "C" fn() -> c_int,
    pub get_last_error: Option<unsafe extern "C" fn() -> c_int>,
    pub peek_at_last_error: Option<unsafe extern "C" fn() -> c_int>,
    pub mem_get_info: unsafe extern "C" fn(*mut usize, *mut usize) -> c_int,
    pub device_get_attribute: unsafe extern "C" fn(*mut c_int, c_int, c_int) -> c_int,
    pub get_device_properties: Option<unsafe extern "C" fn(*mut c_void, c_int) -> c_int>,
    pub device_get_pci_bus_id: Option<unsafe extern "C" fn(*mut c_char, c_int, c_int) -> c_int>,
    pub malloc: unsafe extern "C" fn(*mut *mut c_void, usize) -> c_int,
    pub free: unsafe extern "C" fn(*mut c_void) -> c_int,
    pub host_alloc: unsafe extern "C" fn(*mut *mut c_void, usize, c_uint) -> c_int,
    pub free_host: unsafe extern "C" fn(*mut c_void) -> c_int,
    pub memcpy: unsafe extern "C" fn(*mut c_void, *const c_void, usize, c_int) -> c_int,
    pub memcpy_peer:
        Option<unsafe extern "C" fn(*mut c_void, c_int, *const c_void, c_int, usize) -> c_int>,
    pub memcpy_peer_async: Option<
        unsafe extern "C" fn(*mut c_void, c_int, *const c_void, c_int, usize, *mut c_void) -> c_int,
    >,
    pub memcpy_async:
        unsafe extern "C" fn(*mut c_void, *const c_void, usize, c_int, *mut c_void) -> c_int,
    pub memset_async: unsafe extern "C" fn(*mut c_void, c_int, usize, *mut c_void) -> c_int,
    pub stream_create_with_flags: unsafe extern "C" fn(*mut *mut c_void, c_uint) -> c_int,
    pub device_get_stream_priority_range: Option<unsafe extern "C" fn(*mut c_int, *mut c_int) -> c_int>,
    pub stream_create_with_priority:
        Option<unsafe extern "C" fn(*mut *mut c_void, c_uint, c_int) -> c_int>,
    pub stream_destroy: unsafe extern "C" fn(*mut c_void) -> c_int,
    pub stream_synchronize: unsafe extern "C" fn(*mut c_void) -> c_int,
    pub stream_wait_event: unsafe extern "C" fn(*mut c_void, *mut c_void, c_uint) -> c_int,
    pub event_create_with_flags: unsafe extern "C" fn(*mut *mut c_void, c_uint) -> c_int,
    pub event_destroy: unsafe extern "C" fn(*mut c_void) -> c_int,
    pub event_record: unsafe extern "C" fn(*mut c_void, *mut c_void) -> c_int,
    pub event_synchronize: unsafe extern "C" fn(*mut c_void) -> c_int,
    pub event_query: unsafe extern "C" fn(*mut c_void) -> c_int,
    pub event_elapsed_time: Option<unsafe extern "C" fn(*mut f32, *mut c_void, *mut c_void) -> c_int>,
    pub device_can_access_peer: unsafe extern "C" fn(*mut c_int, c_int, c_int) -> c_int,
    pub device_enable_peer_access: unsafe extern "C" fn(c_int, c_uint) -> c_int,
    pub device_disable_peer_access: Option<unsafe extern "C" fn(c_int) -> c_int>,
    pub stream_begin_capture: Option<unsafe extern "C" fn(*mut c_void, c_int) -> c_int>,
    pub stream_end_capture: Option<unsafe extern "C" fn(*mut c_void, *mut *mut c_void) -> c_int>,
    pub graph_instantiate_with_flags:
        Option<unsafe extern "C" fn(*mut *mut c_void, *mut c_void, u64) -> c_int>,
    pub graph_instantiate: Option<
        unsafe extern "C" fn(*mut *mut c_void, *mut c_void, *mut *mut c_void, *mut c_char, usize) -> c_int,
    >,
    pub graph_launch: Option<unsafe extern "C" fn(*mut c_void, *mut c_void) -> c_int>,
    pub graph_exec_destroy: Option<unsafe extern "C" fn(*mut c_void) -> c_int>,
    pub graph_destroy: Option<unsafe extern "C" fn(*mut c_void) -> c_int>,
    // Intentionally never dlclose()d: unloading CUDA/cuBLAS/NCCL DSOs while worker threads
    // or CUDA atexit handlers are winding down triggers SIGSEGV (exit=139) on shutdown.
    _lib: ManuallyDrop<Library>,
}

unsafe impl Send for CudartApi {}
unsafe impl Sync for CudartApi {}

impl CudartApi {
    pub fn try_load() -> Option<Self> {
        let lib = load_lib_any(&[
            "libcudart.so",
            "libcudart.so.13",
            "libcudart.so.12",
            "libcudart.so.11.0",
            "/usr/local/cuda/lib64/libcudart.so",
        ])?;
        Some(Self {
            get_device_count: get_sym(&lib, b"cudaGetDeviceCount\0")?,
            set_device: get_sym(&lib, b"cudaSetDevice\0")?,
            get_device: get_sym(&lib, b"cudaGetDevice\0")?,
            set_device_flags: get_sym(&lib, b"cudaSetDeviceFlags\0")?,
            device_synchronize: get_sym(&lib, b"cudaDeviceSynchronize\0")?,
            get_last_error: get_sym(&lib, b"cudaGetLastError\0"),
            peek_at_last_error: get_sym(&lib, b"cudaPeekAtLastError\0"),
            mem_get_info: get_sym(&lib, b"cudaMemGetInfo\0")?,
            device_get_attribute: get_sym(&lib, b"cudaDeviceGetAttribute\0")?,
            get_device_properties: get_sym(&lib, b"cudaGetDeviceProperties_v2\0")
                .or_else(|| get_sym(&lib, b"cudaGetDeviceProperties\0")),
            device_get_pci_bus_id: get_sym(&lib, b"cudaDeviceGetPCIBusId\0"),
            malloc: get_sym(&lib, b"cudaMalloc\0")?,
            free: get_sym(&lib, b"cudaFree\0")?,
            host_alloc: get_sym(&lib, b"cudaHostAlloc\0")?,
            free_host: get_sym(&lib, b"cudaFreeHost\0")?,
            memcpy: get_sym(&lib, b"cudaMemcpy\0")?,
            memcpy_peer: get_sym(&lib, b"cudaMemcpyPeer\0"),
            memcpy_peer_async: get_sym(&lib, b"cudaMemcpyPeerAsync\0"),
            memcpy_async: get_sym(&lib, b"cudaMemcpyAsync\0")?,
            memset_async: get_sym(&lib, b"cudaMemsetAsync\0")?,
            stream_create_with_flags: get_sym(&lib, b"cudaStreamCreateWithFlags\0")?,
            device_get_stream_priority_range: get_sym(
                &lib,
                b"cudaDeviceGetStreamPriorityRange\0",
            ),
            stream_create_with_priority: get_sym(&lib, b"cudaStreamCreateWithPriority\0"),
            stream_destroy: get_sym(&lib, b"cudaStreamDestroy\0")?,
            stream_synchronize: get_sym(&lib, b"cudaStreamSynchronize\0")?,
            stream_wait_event: get_sym(&lib, b"cudaStreamWaitEvent\0")?,
            event_create_with_flags: get_sym(&lib, b"cudaEventCreateWithFlags\0")?,
            event_destroy: get_sym(&lib, b"cudaEventDestroy\0")?,
            event_record: get_sym(&lib, b"cudaEventRecord\0")?,
            event_synchronize: get_sym(&lib, b"cudaEventSynchronize\0")?,
            event_query: get_sym(&lib, b"cudaEventQuery\0")?,
            event_elapsed_time: get_sym(&lib, b"cudaEventElapsedTime\0"),
            device_can_access_peer: get_sym(&lib, b"cudaDeviceCanAccessPeer\0")?,
            device_enable_peer_access: get_sym(&lib, b"cudaDeviceEnablePeerAccess\0")?,
            device_disable_peer_access: get_sym(&lib, b"cudaDeviceDisablePeerAccess\0"),
            stream_begin_capture: get_sym(&lib, b"cudaStreamBeginCapture\0"),
            stream_end_capture: get_sym(&lib, b"cudaStreamEndCapture\0"),
            graph_instantiate_with_flags: get_sym(&lib, b"cudaGraphInstantiateWithFlags\0"),
            graph_instantiate: get_sym(&lib, b"cudaGraphInstantiate\0"),
            graph_launch: get_sym(&lib, b"cudaGraphLaunch\0"),
            graph_exec_destroy: get_sym(&lib, b"cudaGraphExecDestroy\0"),
            graph_destroy: get_sym(&lib, b"cudaGraphDestroy\0"),
            _lib: ManuallyDrop::new(lib),
        })
    }

    /// Read and clear the thread-local sticky CUDA runtime error slot (`cudaGetLastError()`).
    #[inline]
    pub fn clear_last_error(&self) -> c_int {
        match self.get_last_error {
            Some(f) => unsafe { f() },
            None => CUDA_SUCCESS,
        }
    }

    /// Read the thread-local CUDA runtime error slot WITHOUT clearing it (`cudaPeekAtLastError()`).
    #[inline]
    pub fn peek_last_error(&self) -> c_int {
        match self.peek_at_last_error {
            Some(f) => unsafe { f() },
            None => CUDA_SUCCESS,
        }
    }
}

pub struct CudaDriverApi {
    pub cu_init: unsafe extern "C" fn(c_uint) -> c_int,
    pub cu_driver_get_version: Option<unsafe extern "C" fn(*mut c_int) -> c_int>,
    pub cu_device_get_name: Option<unsafe extern "C" fn(*mut c_char, c_int, c_int) -> c_int>,
    pub cu_device_total_mem: Option<unsafe extern "C" fn(*mut usize, c_int) -> c_int>,
    _lib: ManuallyDrop<Library>,
}

unsafe impl Send for CudaDriverApi {}
unsafe impl Sync for CudaDriverApi {}

impl CudaDriverApi {
    pub fn try_load() -> Option<Self> {
        let lib = load_lib_any(&["libcuda.so.1", "libcuda.so"])?;
        Some(Self {
            cu_init: get_sym(&lib, b"cuInit\0")?,
            cu_driver_get_version: get_sym(&lib, b"cuDriverGetVersion\0"),
            cu_device_get_name: get_sym(&lib, b"cuDeviceGetName\0"),
            cu_device_total_mem: get_sym(&lib, b"cuDeviceTotalMem_v2\0")
                .or_else(|| get_sym(&lib, b"cuDeviceTotalMem\0")),
            _lib: ManuallyDrop::new(lib),
        })
    }
}

pub struct CublasApi {
    pub create: unsafe extern "C" fn(*mut *mut c_void) -> c_int,
    pub destroy: unsafe extern "C" fn(*mut c_void) -> c_int,
    pub set_stream: unsafe extern "C" fn(*mut c_void, *mut c_void) -> c_int,
    pub set_math_mode: Option<unsafe extern "C" fn(*mut c_void, c_int) -> c_int>,
    pub gemm_ex: Option<
        unsafe extern "C" fn(
            *mut c_void,
            c_int,
            c_int,
            c_int,
            c_int,
            c_int,
            *const c_void,
            *const c_void,
            c_int,
            c_int,
            *const c_void,
            c_int,
            c_int,
            *const c_void,
            *mut c_void,
            c_int,
            c_int,
            c_int,
            c_int,
        ) -> c_int,
    >,
    _lib: ManuallyDrop<Library>,
}

unsafe impl Send for CublasApi {}
unsafe impl Sync for CublasApi {}

impl CublasApi {
    pub fn try_load() -> Option<Self> {
        let lib = load_lib_any(&[
            "libcublas.so",
            "libcublas.so.13",
            "libcublas.so.12",
            "libcublas.so.11",
            "/usr/local/cuda/lib64/libcublas.so",
        ])?;
        Some(Self {
            create: get_sym(&lib, b"cublasCreate_v2\0")?,
            destroy: get_sym(&lib, b"cublasDestroy_v2\0")?,
            set_stream: get_sym(&lib, b"cublasSetStream_v2\0")?,
            set_math_mode: get_sym(&lib, b"cublasSetMathMode\0"),
            gemm_ex: get_sym(&lib, b"cublasGemmEx\0"),
            _lib: ManuallyDrop::new(lib),
        })
    }
}

pub struct CublasLtApi {
    pub create: unsafe extern "C" fn(*mut *mut c_void) -> c_int,
    pub destroy: unsafe extern "C" fn(*mut c_void) -> c_int,
    pub matmul_desc_create: unsafe extern "C" fn(*mut *mut c_void, c_int, c_int) -> c_int,
    pub matmul_desc_destroy: unsafe extern "C" fn(*mut c_void) -> c_int,
    pub matmul_desc_set_attribute:
        unsafe extern "C" fn(*mut c_void, c_int, *const c_void, usize) -> c_int,
    pub matrix_layout_create: unsafe extern "C" fn(*mut *mut c_void, c_int, u64, u64, i64) -> c_int,
    pub matrix_layout_destroy: unsafe extern "C" fn(*mut c_void) -> c_int,
    pub matmul_preference_create: unsafe extern "C" fn(*mut *mut c_void) -> c_int,
    pub matmul_preference_destroy: unsafe extern "C" fn(*mut c_void) -> c_int,
    pub matmul_preference_set_attribute:
        unsafe extern "C" fn(*mut c_void, c_int, *const c_void, usize) -> c_int,
    pub matmul_algo_get_heuristic: unsafe extern "C" fn(
        *mut c_void,
        *mut c_void,
        *mut c_void,
        *mut c_void,
        *mut c_void,
        *mut c_void,
        *mut c_void,
        c_int,
        *mut CublasLtMatmulHeuristicResult,
        *mut c_int,
    ) -> c_int,
    pub matmul: unsafe extern "C" fn(
        *mut c_void,
        *mut c_void,
        *const c_void,
        *const c_void,
        *mut c_void,
        *const c_void,
        *mut c_void,
        *const c_void,
        *const c_void,
        *mut c_void,
        *mut c_void,
        *mut c_void,
        *const CublasLtMatmulAlgo,
        *mut c_void,
        usize,
        *mut c_void,
    ) -> c_int,
    _lib: ManuallyDrop<Library>,
}

unsafe impl Send for CublasLtApi {}
unsafe impl Sync for CublasLtApi {}

impl CublasLtApi {
    pub fn try_load() -> Option<Self> {
        let lib = load_lib_any(&[
            "libcublasLt.so",
            "libcublasLt.so.13",
            "libcublasLt.so.12",
            "libcublasLt.so.11",
            "/usr/local/cuda/lib64/libcublasLt.so",
            "/usr/local/cuda/lib64/libcublasLt.so.13",
            "/usr/local/cuda/lib64/libcublasLt.so.12",
        ])?;
        Some(Self {
            create: get_sym(&lib, b"cublasLtCreate\0")?,
            destroy: get_sym(&lib, b"cublasLtDestroy\0")?,
            matmul_desc_create: get_sym(&lib, b"cublasLtMatmulDescCreate\0")?,
            matmul_desc_destroy: get_sym(&lib, b"cublasLtMatmulDescDestroy\0")?,
            matmul_desc_set_attribute: get_sym(&lib, b"cublasLtMatmulDescSetAttribute\0")?,
            matrix_layout_create: get_sym(&lib, b"cublasLtMatrixLayoutCreate\0")?,
            matrix_layout_destroy: get_sym(&lib, b"cublasLtMatrixLayoutDestroy\0")?,
            matmul_preference_create: get_sym(&lib, b"cublasLtMatmulPreferenceCreate\0")?,
            matmul_preference_destroy: get_sym(&lib, b"cublasLtMatmulPreferenceDestroy\0")?,
            matmul_preference_set_attribute: get_sym(
                &lib,
                b"cublasLtMatmulPreferenceSetAttribute\0",
            )?,
            matmul_algo_get_heuristic: get_sym(&lib, b"cublasLtMatmulAlgoGetHeuristic\0")?,
            matmul: get_sym(&lib, b"cublasLtMatmul\0")?,
            _lib: ManuallyDrop::new(lib),
        })
    }
}

pub struct NcclApi {
    pub get_version: Option<unsafe extern "C" fn(*mut c_int) -> c_int>,
    pub get_error_string: Option<unsafe extern "C" fn(c_int) -> *const c_char>,
    pub get_last_error: Option<unsafe extern "C" fn(*mut c_void) -> *const c_char>,
    pub comm_init_all: unsafe extern "C" fn(*mut *mut c_void, c_int, *const c_int) -> c_int,
    pub comm_destroy: unsafe extern "C" fn(*mut c_void) -> c_int,
    pub all_reduce: unsafe extern "C" fn(
        *const c_void,
        *mut c_void,
        usize,
        c_int,
        c_int,
        *mut c_void,
        *mut c_void,
    ) -> c_int,
    pub all_gather: unsafe extern "C" fn(
        *const c_void,
        *mut c_void,
        usize,
        c_int,
        *mut c_void,
        *mut c_void,
    ) -> c_int,
    pub reduce_scatter: unsafe extern "C" fn(
        *const c_void,
        *mut c_void,
        usize,
        c_int,
        c_int,
        *mut c_void,
        *mut c_void,
    ) -> c_int,
    pub group_start: Option<unsafe extern "C" fn() -> c_int>,
    pub group_end: Option<unsafe extern "C" fn() -> c_int>,
    _lib: ManuallyDrop<Library>,
}

unsafe impl Send for NcclApi {}
unsafe impl Sync for NcclApi {}

/// Canonical fallback description for NCCL result status codes when `ncclGetErrorString` is absent.
pub fn nccl_status_fallback_str(code: c_int) -> &'static str {
    match code {
        0 => "ncclSuccess",
        1 => "ncclUnhandledCudaError",
        2 => "ncclSystemError (OS/syscall error: inspect /dev/shm size, NCCL_P2P_LEVEL, NCCL_SOCKET_IFNAME, RLIMIT_MEMLOCK)",
        3 => "ncclInternalError",
        4 => "ncclInvalidArgument",
        5 => "ncclInvalidUsage",
        6 => "ncclRemoteError",
        7 => "ncclInProgress",
        _ => "ncclUnknownError",
    }
}

impl NcclApi {
    pub fn try_load() -> Option<Self> {
        let lib = load_lib_any(&[
            "libnccl.so.2",
            "libnccl.so",
            "/usr/local/lib/python3.14/dist-packages/nvidia/nccl/lib/libnccl.so.2",
            "/usr/local/lib/python3.13/dist-packages/nvidia/nccl/lib/libnccl.so.2",
            "/usr/local/lib/python3.12/dist-packages/nvidia/nccl/lib/libnccl.so.2",
            "/usr/local/lib/python3.11/dist-packages/nvidia/nccl/lib/libnccl.so.2",
            "/usr/lib/x86_64-linux-gnu/libnccl.so.2",
            "/usr/local/cuda/lib64/libnccl.so.2",
        ])?;
        Some(Self {
            get_version: get_sym(&lib, b"ncclGetVersion\0"),
            get_error_string: get_sym(&lib, b"ncclGetErrorString\0"),
            get_last_error: get_sym(&lib, b"ncclGetLastError\0"),
            comm_init_all: get_sym(&lib, b"ncclCommInitAll\0")?,
            comm_destroy: get_sym(&lib, b"ncclCommDestroy\0")?,
            all_reduce: get_sym(&lib, b"ncclAllReduce\0")?,
            all_gather: get_sym(&lib, b"ncclAllGather\0")?,
            reduce_scatter: get_sym(&lib, b"ncclReduceScatter\0")?,
            group_start: get_sym(&lib, b"ncclGroupStart\0"),
            group_end: get_sym(&lib, b"ncclGroupEnd\0"),
            _lib: ManuallyDrop::new(lib),
        })
    }

    /// Resolve a human-readable NCCL error message via `ncclGetErrorString` (with fallback table).
    pub fn error_string(&self, code: c_int) -> String {
        if let Some(f) = self.get_error_string {
            let ptr = unsafe { f(code) };
            if !ptr.is_null() {
                if let Ok(s) = unsafe { std::ffi::CStr::from_ptr(ptr) }.to_str() {
                    if !s.is_empty() {
                        return s.to_string();
                    }
                }
            }
        }
        nccl_status_fallback_str(code).to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::{align_of, size_of};

    #[test]
    fn cublaslt_abi_layout_and_safe_reduction_mask() {
        assert_eq!(size_of::<CublasLtMatmulAlgo>(), 64);
        assert_eq!(align_of::<CublasLtMatmulAlgo>(), 8);
        assert_eq!(
            size_of::<CublasLtMatmulHeuristicResult>(),
            64 + size_of::<usize>() + 4 + 4 + 16
        );
        assert_eq!(CUBLASLT_SAFE_REDUCTION_SCHEME_MASK & CUBLASLT_REDUCTION_SCHEME_INPLACE, 0);
        assert_eq!(
            CUBLASLT_SAFE_REDUCTION_SCHEME_MASK & CUBLASLT_REDUCTION_SCHEME_OUTPUT_TYPE,
            0
        );
        assert_ne!(
            CUBLASLT_SAFE_REDUCTION_SCHEME_MASK & CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE,
            0
        );
        assert_eq!(CUBLASLT_REDUCTION_SCHEME_NONE & !CUBLASLT_SAFE_REDUCTION_SCHEME_MASK, 0);
    }
}
