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
    CUDA_DEV_ATTR_MULTIPROCESSOR_COUNT, CUDA_DEV_ATTR_PCI_BUS_ID, CUDA_DEV_ATTR_PCI_DEVICE_ID,
    CUDA_DEV_ATTR_PCI_DOMAIN_ID, CUDA_DEVICE_SCHEDULE_BLOCKING_SYNC, CUDA_ERROR_NOT_READY,
    CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED, CUDA_ERROR_SET_ON_ACTIVE_PROCESS, CUDA_EVENT_DEFAULT,
    CUDA_EVENT_DISABLE_TIMING, CUDA_HOST_ALLOC_PORTABLE, CUDA_MEMCPY_DEVICE_TO_DEVICE,
    CUDA_MEMCPY_DEVICE_TO_HOST, CUDA_MEMCPY_HOST_TO_DEVICE, CUDA_R_16F, CUDA_R_32F,
    CUDA_STREAM_NON_BLOCKING, CUDA_SUCCESS, NCCL_FLOAT16, NCCL_FLOAT32, NCCL_INT32, NCCL_SUCCESS,
    NCCL_SUM,
};
use crate::graph::assert_nccl_forbidden_during_capture;
use libc::{c_char, c_int, c_uint, c_void};
use parking_lot::Mutex;
use sm75_core::{Result, Sm75Error};
use std::alloc::{alloc_zeroed, dealloc, Layout};
use std::collections::{HashMap, HashSet};
use std::ffi::{CStr, OsString};
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicUsize, Ordering};
use std::sync::{Arc, Once};

pub const DEFAULT_MOCK_T10_MEM_BYTES: usize = 16 * 1024 * 1024 * 1024;
pub const HOST_BUFFER_ALIGNMENT: usize = 256;
/// 4 KiB page alignment for `O_DIRECT`-compatible portable host slabs in `MockCpu` mode.
pub const PORTABLE_HOST_ALIGNMENT: usize = 4096;

/// Returns `true` when `code` is an unrecoverable / sticky CUDA device or context fault
/// (e.g. `cudaErrorDevicesUnavailable=46`, `cudaErrorNoDevice=100`, `cudaErrorIllegalAddress=700`,
/// `cudaErrorMisalignedAddress=716`, `cudaErrorLaunchFailure=719`,
/// `cudaErrorCompatNotSupportedOnDevice=804`, `cudaErrorUnknown=999`) that poisons the CUDA
/// context and cannot be cleared by `cudaGetLastError()`.
#[inline]
pub const fn is_fatal_sticky_cuda_error(code: i32) -> bool {
    matches!(code, 46 | 100 | 700 | 716 | 719 | 804 | 999)
}

#[inline]
fn format_fatal_gpu_error(device_id: i32, pci_bdf: &str, name: &str, code: i32) -> String {
    format!(
        "GPU #{device_id} (PCI {pci_bdf}, {name}) fatal CUDA error {code} \
         (likely GPU Xid / PF FLR / fell off bus — check host dmesg)"
    )
}

const DEFAULT_CUBLASLT_WORKSPACE_BYTES: usize = 8 * 1024 * 1024;
const MAX_CUBLASLT_WORKSPACE_BYTES: usize = 64 * 1024 * 1024;
const MAX_CUBLASLT_CACHE_ENTRIES: usize = 1024;
const CUBLASLT_HEURISTIC_CANDIDATES: usize = 16;

// Serialize eager `libcublasLt.so` cubin pre-warming across TP ranks during startup so
// `cuLibraryLoadData()` never contends across threads or runs concurrently with any GPU collective.
static CUBLASLT_WARMUP_LOCK: Mutex<()> = Mutex::new(());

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

/// Resolve cuBLASLt workspace bytes honoring an optional typed override first, then
/// `SM75_CUBLASLT_WORKSPACE_BYTES` environment variable, clamped to `MAX_CUBLASLT_WORKSPACE_BYTES`.
pub fn configured_cublaslt_workspace_bytes_with_override(override_bytes: Option<usize>) -> usize {
    if let Some(bytes) = override_bytes {
        return bytes.min(MAX_CUBLASLT_WORKSPACE_BYTES);
    }
    match std::env::var("SM75_CUBLASLT_WORKSPACE_BYTES") {
        Ok(raw) => match raw.trim().parse::<usize>() {
            Ok(bytes) => bytes.min(MAX_CUBLASLT_WORKSPACE_BYTES),
            Err(_) => DEFAULT_CUBLASLT_WORKSPACE_BYTES,
        },
        Err(_) => DEFAULT_CUBLASLT_WORKSPACE_BYTES,
    }
}

fn configured_cublaslt_workspace_bytes() -> usize {
    configured_cublaslt_workspace_bytes_with_override(None)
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

/// Complete, ABI-safe CUDA device hardware properties returned by
/// [`CudaRuntime::query_device_props`] (retiring all VRAM->SM heuristics and hardcoded 56-SM counts).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CudaDeviceProps {
    pub device_id: i32,
    pub name: String,
    pub major: i32,
    pub minor: i32,
    pub total_global_mem_bytes: u64,
    pub multi_processor_count: u32,
    pub pci_domain_id: u32,
    pub pci_bus_id: u32,
    pub pci_device_id: u32,
    pub pci_bdf: String,
}

/// Format an actionable NCCL initialization failure diagnostic message covering
/// `ncclGetErrorString`, `/dev/shm` available MiB, `NCCL_P2P_LEVEL`, and `NCCL_SOCKET_IFNAME`.
pub fn format_nccl_init_error_diagnostic(
    rc: c_int,
    err_str: &str,
    device_ids: &[i32],
    dev_shm_avail_bytes: Option<u64>,
    nccl_p2p_level: Option<&str>,
    nccl_socket_ifname: Option<&str>,
) -> String {
    let shm_desc = match dev_shm_avail_bytes {
        Some(bytes) => format!("{} MiB", bytes / (1024 * 1024)),
        None => "unknown".to_string(),
    };
    let p2p_lvl = nccl_p2p_level.unwrap_or("<unset>");
    let ifname = nccl_socket_ifname.unwrap_or("<unset>");
    let mut hints = Vec::new();
    if rc == 1 {
        hints.push(
            "ncclUnhandledCudaError(status=1) indicates a prior fatal sticky CUDA error \
             (e.g. cudaErrorLaunchFailure=719 / GPU Xid 62/45/79 / PF FLR); inspect host dmesg \
             and per-GPU PCI BDF health before retrying"
                .to_string(),
        );
    }
    if rc == 2 {
        hints.push(
            "ncclSystemError(status=2) typically indicates /dev/shm exhaustion (pass --shm-size=4g), \
             cross-NUMA NCCL_P2P_LEVEL=SYS hang (use PXB/PIX/LOC + NCCL_IGNORE_CPU_AFFINITY=0), \
             or invalid NCCL_SOCKET_IFNAME / RLIMIT_MEMLOCK"
                .to_string(),
        );
    }
    if let Some(bytes) = dev_shm_avail_bytes {
        if bytes < 512 * 1024 * 1024 {
            hints.push(format!(
                "/dev/shm available is only {} MiB (< 512 MiB); restart container with --shm-size=4g or set NCCL_BUFFSIZE=2097152",
                bytes / (1024 * 1024)
            ));
        }
    }
    if p2p_lvl.eq_ignore_ascii_case("sys") && device_ids.len() >= 4 {
        hints.push(
            "NCCL_P2P_LEVEL=SYS can hang or fail on dual-socket/multi-NUMA hosts; switch to PXB, PIX, or LOC"
                .to_string(),
        );
    }
    let hint_suffix = if hints.is_empty() {
        String::new()
    } else {
        format!("; hints: {}", hints.join(" | "))
    };
    format!(
        "ncclCommInitAll(devices={device_ids:?}) failed with status {rc} ({err_str}) \
         [dev_shm_avail={shm_desc}, NCCL_P2P_LEVEL={p2p_lvl}, NCCL_SOCKET_IFNAME={ifname}]{hint_suffix}"
    )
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
    mock_current_device: Mutex<HashMap<std::thread::ThreadId, i32>>,
    mock_device_flags: Mutex<Vec<u32>>,
    mock_allocated_bytes: AtomicUsize,
    mock_pinned_allocs: Mutex<HashMap<usize, AlignedHostAlloc>>,
    mock_device_errors: Mutex<HashMap<i32, i32>>,
    mock_last_error: Mutex<i32>,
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

            let pci_bdf = cudart
                .device_get_pci_bus_id
                .and_then(|f| {
                    let mut buf = [0u8; 64];
                    let rc = unsafe { f(buf.as_mut_ptr() as *mut c_char, buf.len() as c_int, dev) };
                    if rc == CUDA_SUCCESS {
                        CStr::from_bytes_until_nul(&buf)
                            .ok()
                            .map(|s| s.to_string_lossy().trim().to_ascii_lowercase())
                            .filter(|s| !s.is_empty())
                    } else {
                        let _ = cudart.clear_last_error();
                        None
                    }
                })
                .unwrap_or_else(|| format!("0000:{dev:02x}:00.0"));

            let mut free_b: usize = 0;
            let mut total_b: usize = DEFAULT_MOCK_T10_MEM_BYTES;
            let set_rc = unsafe { (cudart.set_device)(dev) };
            if set_rc != CUDA_SUCCESS {
                if is_fatal_sticky_cuda_error(set_rc) {
                    return Err(Sm75Error::Cuda {
                        code: set_rc,
                        msg: format_fatal_gpu_error(dev, &pci_bdf, &name, set_rc),
                    });
                }
                tracing::warn!(
                    device_id = dev,
                    pci_bdf = %pci_bdf,
                    cuda_err = set_rc,
                    "cudaSetDevice failed during CudaRuntime::new_real"
                );
            } else {
                // Apply BlockingSync (0x04) BEFORE cudaMemGetInfo creates the primary CUDA context,
                // guaranteeing Tesla T10 cards drop cleanly to P8 (~10 W) under nvidia-pstated!
                let _ = unsafe { (cudart.set_device_flags)(CUDA_DEVICE_SCHEDULE_BLOCKING_SYNC) };
                let mem_rc = unsafe { (cudart.mem_get_info)(&mut free_b, &mut total_b) };
                if mem_rc != CUDA_SUCCESS {
                    if is_fatal_sticky_cuda_error(mem_rc) {
                        return Err(Sm75Error::Cuda {
                            code: mem_rc,
                            msg: format_fatal_gpu_error(dev, &pci_bdf, &name, mem_rc),
                        });
                    }
                    tracing::warn!(
                        device_id = dev,
                        pci_bdf = %pci_bdf,
                        cuda_err = mem_rc,
                        "cudaMemGetInfo failed during CudaRuntime::new_real"
                    );
                }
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
            mock_current_device: Mutex::new(HashMap::new()),
            mock_device_flags: Mutex::new(Vec::new()),
            mock_allocated_bytes: AtomicUsize::new(0),
            mock_pinned_allocs: Mutex::new(HashMap::new()),
            mock_device_errors: Mutex::new(HashMap::new()),
            mock_last_error: Mutex::new(CUDA_SUCCESS),
        }))
    }

    /// Create a CPU-backed mock runtime simulating `num_devices` Tesla T10 (SM75) GPUs.
    pub fn new_mock(num_devices: usize, mem_per_gpu_bytes: usize) -> Arc<Self> {
        Self::new_mock_with_sm_count(num_devices, mem_per_gpu_bytes, 56, "Mock NVIDIA Tesla T10")
    }

    /// Create a CPU-backed mock runtime simulating heterogeneous SM75 GPUs (e.g. 40-SM T4,
    /// 56-SM T10, 68-SM RTX 2080 Ti, 72-SM Titan RTX) for unit tests.
    pub fn new_mock_with_sm_count(
        num_devices: usize,
        mem_per_gpu_bytes: usize,
        multi_processor_count: i32,
        gpu_name: &str,
    ) -> Arc<Self> {
        let count = num_devices.max(1);
        let devices = (0..count)
            .map(|i| DeviceInfo {
                device_id: i as i32,
                name: format!("{gpu_name} #{i}"),
                major: crate::SM75_REQUIRED_ARCH.0,
                minor: crate::SM75_REQUIRED_ARCH.1,
                total_global_mem_bytes: mem_per_gpu_bytes,
                multi_processor_count: multi_processor_count.max(1),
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
            mock_current_device: Mutex::new(HashMap::new()),
            mock_device_flags: Mutex::new(vec![0u32; count]),
            mock_allocated_bytes: AtomicUsize::new(0),
            mock_pinned_allocs: Mutex::new(HashMap::new()),
            mock_device_errors: Mutex::new(HashMap::new()),
            mock_last_error: Mutex::new(CUDA_SUCCESS),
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

    /// Query authoritative real CUDA device hardware properties (`multiProcessorCount`,
    /// `totalGlobalMem`, PCI domain/bus/device, GPU name, compute capability) using ABI-safe
    /// CUDA Runtime/Driver APIs across CUDA 11/12/13 (with `cudaGetDeviceProperties` name fallback).
    pub fn query_device_props(&self, device_id: i32) -> Result<CudaDeviceProps> {
        let cached = self.device_info(device_id)?;
        let Some(rt) = self.cudart.as_ref() else {
            let bus = (device_id.max(0) as u32) + 1;
            return Ok(CudaDeviceProps {
                device_id,
                name: cached.name.clone(),
                major: cached.major,
                minor: cached.minor,
                total_global_mem_bytes: cached.total_global_mem_bytes as u64,
                multi_processor_count: cached.multi_processor_count.max(1) as u32,
                pci_domain_id: 0,
                pci_bus_id: bus,
                pci_device_id: 0,
                pci_bdf: format!("0000:{bus:02x}:00.0"),
            });
        };

        let mut major: c_int = cached.major;
        let mut minor: c_int = cached.minor;
        let mut sm_count: c_int = cached.multi_processor_count;
        let mut pci_domain: c_int = 0;
        let mut pci_bus: c_int = 0;
        let mut pci_dev: c_int = 0;

        let _ = unsafe {
            (rt.device_get_attribute)(&mut major, CUDA_DEV_ATTR_COMPUTE_CAPABILITY_MAJOR, device_id)
        };
        let _ = unsafe {
            (rt.device_get_attribute)(&mut minor, CUDA_DEV_ATTR_COMPUTE_CAPABILITY_MINOR, device_id)
        };
        let _ = unsafe {
            (rt.device_get_attribute)(&mut sm_count, CUDA_DEV_ATTR_MULTIPROCESSOR_COUNT, device_id)
        };
        let _ = unsafe {
            (rt.device_get_attribute)(&mut pci_domain, CUDA_DEV_ATTR_PCI_DOMAIN_ID, device_id)
        };
        let _ = unsafe {
            (rt.device_get_attribute)(&mut pci_bus, CUDA_DEV_ATTR_PCI_BUS_ID, device_id)
        };
        let _ = unsafe {
            (rt.device_get_attribute)(&mut pci_dev, CUDA_DEV_ATTR_PCI_DEVICE_ID, device_id)
        };
        let _ = rt.clear_last_error();

        let pci_domain_id = pci_domain.max(0) as u32;
        let pci_bus_id = pci_bus.max(0) as u32;
        let pci_device_id = pci_dev.max(0) as u32;

        let pci_bdf = rt
            .device_get_pci_bus_id
            .and_then(|f| {
                let mut buf = [0u8; 64];
                let rc = unsafe { f(buf.as_mut_ptr() as *mut c_char, buf.len() as c_int, device_id) };
                if rc == CUDA_SUCCESS {
                    CStr::from_bytes_until_nul(&buf)
                        .ok()
                        .map(|s| s.to_string_lossy().trim().to_ascii_lowercase())
                        .filter(|s| !s.is_empty())
                } else {
                    let _ = rt.clear_last_error();
                    None
                }
            })
            .unwrap_or_else(|| format!("{pci_domain_id:04x}:{pci_bus_id:02x}:{pci_device_id:02x}.0"));

        // Prefer `cudaGetDeviceProperties` offset-0 `char name[256]` (oversized 4096B stack buffer
        // is 100% ABI-safe across CUDA 11/12/13/14), falling back to `cuDeviceGetName` / cached name.
        let mut name = cached.name.clone();
        if let Some(get_props) = rt.get_device_properties {
            let mut prop_buf = [0u8; 4096];
            if unsafe { get_props(prop_buf.as_mut_ptr() as *mut c_void, device_id) } == CUDA_SUCCESS
            {
                if let Ok(cs) = CStr::from_bytes_until_nul(&prop_buf[..256]) {
                    let s = cs.to_string_lossy().trim().to_string();
                    if !s.is_empty() {
                        name = s;
                    }
                }
            } else {
                let _ = rt.clear_last_error();
            }
        }

        let total_global_mem_bytes = self
            .driver
            .as_ref()
            .and_then(|d| d.cu_device_total_mem)
            .and_then(|f| {
                let mut bytes: usize = 0;
                if unsafe { f(&mut bytes, device_id) } == 0 && bytes > 0 {
                    Some(bytes as u64)
                } else {
                    None
                }
            })
            .unwrap_or(cached.total_global_mem_bytes as u64);

        Ok(CudaDeviceProps {
            device_id,
            name,
            major,
            minor,
            total_global_mem_bytes,
            multi_processor_count: sm_count.max(1) as u32,
            pci_domain_id,
            pci_bus_id,
            pci_device_id,
            pci_bdf,
        })
    }

    /// Build a live authoritative `sm75_core::HostTopology` from `query_device_props`,
    /// sysfs PCIe/NUMA topology, cgroup memory caps, and probed P2P connectivity.
    pub fn probe_host_topology(
        &self,
        device_ids: &[i32],
        p2p_matrix: Option<&crate::p2p::P2pTopologyMatrix>,
    ) -> Result<sm75_core::HostTopology> {
        let mut gpus = Vec::with_capacity(device_ids.len());
        for &dev in device_ids {
            let props = self.query_device_props(dev)?;
            let numa_node = if self.is_mock() {
                p2p_matrix
                    .and_then(|m| {
                        m.device_ids()
                            .iter()
                            .position(|&id| id == dev)
                            .and_then(|idx| m.numa_nodes().get(idx).copied())
                            .filter(|&n| n >= 0)
                    })
                    .or(Some(0))
            } else {
                sm75_core::read_pci_bdf_numa_node(&props.pci_bdf)
            };
            gpus.push(sm75_core::GpuDeviceTopology {
                device_id: props.device_id,
                name: props.name,
                compute_major: props.major,
                compute_minor: props.minor,
                multi_processor_count: props.multi_processor_count,
                total_vram_bytes: props.total_global_mem_bytes,
                pci_bdf: Some(props.pci_bdf),
                numa_node,
                switch_parent: None,
            });
        }
        let switch_full_mesh =
            device_ids.len() > 1 && crate::p2p::has_pcie_switch_full_mesh(self, device_ids);
        let has_pcie_switch_pairs = switch_full_mesh
            || (device_ids.len() > 1 && crate::p2p::has_pcie_switch_pairs(self, device_ids));
        let (all_pairs_p2p, intra_pair_p2p, pix_group_size, node_group_size, p2p_verified) =
            if let Some(m) = p2p_matrix {
                (
                    m.all_pairs_connected(),
                    m.intra_pix_ok() && m.pix_group_size() >= 2,
                    m.pix_group_size(),
                    m.node_group_size(),
                    true,
                )
            } else {
                let n = device_ids.len().max(1) as u32;
                (false, false, 1, n, false)
            };
        Ok(sm75_core::HostTopology::from_probed(
            gpus,
            all_pairs_p2p,
            intra_pair_p2p,
            switch_full_mesh,
            pix_group_size,
            node_group_size,
            p2p_verified,
            self.has_nccl() || self.is_mock(),
        )
        .with_pcie_switch_pairs(has_pcie_switch_pairs))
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
                self.mock_current_device
                    .lock()
                    .insert(std::thread::current().id(), device_id);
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
            None => Ok(*self
                .mock_current_device
                .lock()
                .get(&std::thread::current().id())
                .unwrap_or(&0)),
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
                let dev = *self
                    .mock_current_device
                    .lock()
                    .get(&std::thread::current().id())
                    .unwrap_or(&0) as usize;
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

    /// Create a non-blocking low-priority CUDA copy stream (`cudaStreamCreateWithPriority` at
    /// `leastPriority`) so background KV/P2P DMA yields SM/CE scheduling to foreground compute.
    pub fn create_low_priority_stream(self: &Arc<Self>) -> Result<CudaStream> {
        if let Some(rt) = self.cudart.as_ref() {
            if let (Some(get_range), Some(create_prio)) = (
                rt.device_get_stream_priority_range,
                rt.stream_create_with_priority,
            ) {
                let mut least_prio: c_int = 0;
                let mut greatest_prio: c_int = 0;
                if unsafe { get_range(&mut least_prio, &mut greatest_prio) } == CUDA_SUCCESS {
                    let mut stream: *mut c_void = std::ptr::null_mut();
                    let rc =
                        unsafe { create_prio(&mut stream, CUDA_STREAM_NON_BLOCKING, least_prio) };
                    if rc == CUDA_SUCCESS && !stream.is_null() {
                        return Ok(CudaStream {
                            runtime: Arc::clone(self),
                            raw: stream,
                        });
                    }
                    let _ = rt.clear_last_error();
                } else {
                    let _ = rt.clear_last_error();
                }
            }
        }
        self.create_stream()
    }

    /// Alias for [`Self::create_low_priority_stream`].
    #[inline]
    pub fn create_copy_stream(self: &Arc<Self>) -> Result<CudaStream> {
        self.create_low_priority_stream()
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
    /// `dst_dev` (on `dst_device`) and `src_dev` (on `src_device`) must each point to at least
    /// `bytes` valid device bytes, with peer access enabled when `dst_device != src_device`.
    pub unsafe fn memcpy_peer_async(
        &self,
        dst_dev: *mut c_void,
        dst_device: i32,
        src_dev: *const c_void,
        src_device: i32,
        bytes: usize,
        stream: &CudaStream,
    ) -> Result<()> {
        if bytes == 0 {
            return Ok(());
        }
        if dst_device == src_device {
            return self.memcpy_d2d_async(dst_dev, src_dev, bytes, stream);
        }
        match self.cudart.as_ref() {
            Some(rt) => {
                let f = rt.memcpy_peer_async.ok_or_else(|| Sm75Error::Cuda {
                    code: -1,
                    msg: "cudaMemcpyPeerAsync symbol unavailable in libcudart.so".to_string(),
                })?;
                cuda_check(
                    f(dst_dev, dst_device, src_dev, src_device, bytes, stream.raw()),
                    "cudaMemcpyPeerAsync",
                )
            }
            None => {
                std::ptr::copy_nonoverlapping(src_dev as *const u8, dst_dev as *mut u8, bytes);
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
            None => {
                let mut g = self.mock_last_error.lock();
                let prev = *g;
                if !is_fatal_sticky_cuda_error(prev) {
                    *g = CUDA_SUCCESS;
                }
                prev
            }
        }
    }

    /// Read the thread-local CUDA error slot WITHOUT clearing it (`cudaPeekAtLastError()`).
    pub fn peek_last_error(&self) -> i32 {
        match self.cudart.as_ref() {
            Some(rt) => rt.peek_last_error(),
            None => *self.mock_last_error.lock(),
        }
    }

    /// Inject a simulated device/sticky CUDA error in `MockCpu` mode for unit tests.
    pub fn inject_mock_device_error(&self, device_id: i32, code: i32) {
        if self.backend == CudaBackend::MockCpu {
            if code == CUDA_SUCCESS {
                self.mock_device_errors.lock().remove(&device_id);
                *self.mock_last_error.lock() = CUDA_SUCCESS;
            } else {
                self.mock_device_errors.lock().insert(device_id, code);
                *self.mock_last_error.lock() = code;
            }
        }
    }

    /// Per-GPU pre-flight health probe run BEFORE P2P probing and `ncclCommInitAll`.
    /// Verifies `cudaSetDevice`, `cudaMemGetInfo`, a tiny 8-byte `cudaMemsetAsync` +
    /// `cudaDeviceSynchronize`, and sticky error state on each device in `device_ids`.
    /// Fails fast with the exact GPU index, PCI BDF, device name, and CUDA error code.
    pub fn preflight_gpu_health(&self, device_ids: &[i32]) -> Result<()> {
        struct DeviceRestoreGuard<'a> {
            runtime: &'a CudaRuntime,
            orig_dev: Option<i32>,
        }
        impl Drop for DeviceRestoreGuard<'_> {
            fn drop(&mut self) {
                if let Some(dev) = self.orig_dev {
                    let _ = self.runtime.set_device(dev);
                }
            }
        }

        let _restore = DeviceRestoreGuard {
            runtime: self,
            orig_dev: self.current_device().ok(),
        };

        for &dev in device_ids {
            let props = self.query_device_props(dev)?;
            if self.backend == CudaBackend::MockCpu {
                if let Some(&code) = self.mock_device_errors.lock().get(&dev) {
                    if code != CUDA_SUCCESS {
                        return Err(Sm75Error::Cuda {
                            code,
                            msg: format_fatal_gpu_error(dev, &props.pci_bdf, &props.name, code),
                        });
                    }
                }
                let sticky = self.peek_last_error();
                if is_fatal_sticky_cuda_error(sticky) {
                    return Err(Sm75Error::Cuda {
                        code: sticky,
                        msg: format_fatal_gpu_error(dev, &props.pci_bdf, &props.name, sticky),
                    });
                }
                continue;
            }

            let Some(rt) = self.cudart.as_ref() else {
                continue;
            };
            let check_rc = |rc: c_int, op: &str| -> Result<()> {
                if rc == CUDA_SUCCESS {
                    Ok(())
                } else if is_fatal_sticky_cuda_error(rc) {
                    Err(Sm75Error::Cuda {
                        code: rc,
                        msg: format_fatal_gpu_error(dev, &props.pci_bdf, &props.name, rc),
                    })
                } else {
                    Err(Sm75Error::Cuda {
                        code: rc,
                        msg: format!(
                            "GPU #{dev} (PCI {}, {}) preflight {op} failed with cudaError={rc}",
                            props.pci_bdf, props.name
                        ),
                    })
                }
            };

            check_rc(unsafe { (rt.set_device)(dev) }, "cudaSetDevice")?;
            let mut free_b: usize = 0;
            let mut total_b: usize = 0;
            check_rc(
                unsafe { (rt.mem_get_info)(&mut free_b, &mut total_b) },
                "cudaMemGetInfo",
            )?;

            struct ProbeCleanup<'a> {
                rt: &'a CudartApi,
                ptr: *mut c_void,
                stream: *mut c_void,
            }
            impl Drop for ProbeCleanup<'_> {
                fn drop(&mut self) {
                    if !self.stream.is_null() {
                        let _ = unsafe { (self.rt.stream_destroy)(self.stream) };
                    }
                    if !self.ptr.is_null() {
                        let _ = unsafe { (self.rt.free)(self.ptr) };
                    }
                }
            }
            let mut cleanup = ProbeCleanup {
                rt,
                ptr: std::ptr::null_mut(),
                stream: std::ptr::null_mut(),
            };
            check_rc(unsafe { (rt.malloc)(&mut cleanup.ptr, 8) }, "cudaMalloc(8B)")?;
            check_rc(
                unsafe {
                    (rt.stream_create_with_flags)(&mut cleanup.stream, CUDA_STREAM_NON_BLOCKING)
                },
                "cudaStreamCreateWithFlags",
            )?;
            check_rc(
                unsafe { (rt.memset_async)(cleanup.ptr, 0, 8, cleanup.stream) },
                "cudaMemsetAsync(8B)",
            )?;
            check_rc(unsafe { (rt.device_synchronize)() }, "cudaDeviceSynchronize")?;
            drop(cleanup);
            let sticky = rt.clear_last_error();
            check_rc(sticky, "cudaGetLastError")?;
        }
        Ok(())
    }

    /// Allocate portable page-locked host memory (`cudaHostAlloc(..., CUDA_HOST_ALLOC_PORTABLE)`)
    /// visible across ALL CUDA device contexts and DP islands (4 KiB aligned in `MockCpu` mode).
    /// Returns a null pointer when `bytes == 0`.
    pub fn alloc_pinned_portable(&self, bytes: usize) -> Result<*mut c_void> {
        if bytes == 0 {
            return Ok(std::ptr::null_mut());
        }
        match self.cudart.as_ref() {
            Some(rt) => {
                let mut ptr: *mut c_void = std::ptr::null_mut();
                cuda_check(
                    unsafe { (rt.host_alloc)(&mut ptr, bytes, CUDA_HOST_ALLOC_PORTABLE) },
                    "cudaHostAlloc(PORTABLE)",
                )?;
                Ok(ptr)
            }
            None => {
                let buf = AlignedHostAlloc::new_zeroed(bytes, PORTABLE_HOST_ALIGNMENT)?;
                let ptr = buf.as_ptr() as *mut c_void;
                self.mock_pinned_allocs.lock().insert(ptr as usize, buf);
                Ok(ptr)
            }
        }
    }

    /// Alias for [`Self::alloc_pinned_portable`].
    #[inline]
    pub fn host_alloc_portable(&self, bytes: usize) -> Result<*mut c_void> {
        self.alloc_pinned_portable(bytes)
    }

    /// Release a host pointer previously allocated by [`Self::alloc_pinned_portable`].
    ///
    /// # Safety
    /// `ptr` must be null or a live pointer returned by [`Self::alloc_pinned_portable`] on this
    /// runtime with no remaining in-flight DMA references.
    pub fn free_pinned_host(&self, ptr: *mut c_void) -> Result<()> {
        if ptr.is_null() {
            return Ok(());
        }
        match self.cudart.as_ref() {
            Some(rt) => cuda_check(unsafe { (rt.free_host)(ptr) }, "cudaFreeHost"),
            None => {
                self.mock_pinned_allocs.lock().remove(&(ptr as usize));
                Ok(())
            }
        }
    }

    /// Number of active `MockCpu` portable pinned allocations (0 on `RealCuda`; used by tests).
    pub fn mock_pinned_allocation_count(&self) -> usize {
        self.mock_pinned_allocs.lock().len()
    }

    pub(crate) fn host_alloc_raw(&self, bytes: usize) -> Result<*mut c_void> {
        let rt = self.cudart.as_ref().ok_or_else(|| Sm75Error::Cuda {
            code: -1,
            msg: "host_alloc_raw called without RealCuda backend".to_string(),
        })?;
        let mut ptr: *mut c_void = std::ptr::null_mut();
        if bytes > 0 {
            cuda_check(
                unsafe { (rt.host_alloc)(&mut ptr, bytes, CUDA_HOST_ALLOC_PORTABLE) },
                "cudaHostAlloc(PORTABLE)",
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
        self.create_cublas_with_workspace(None)
    }

    /// Create a `CublasHandle` with an optional explicit cuBLASLt workspace size override in bytes
    /// (falling back to `SM75_CUBLASLT_WORKSPACE_BYTES` and `DEFAULT_CUBLASLT_WORKSPACE_BYTES`).
    pub fn create_cublas_with_workspace(
        self: &Arc<Self>,
        workspace_bytes_override: Option<usize>,
    ) -> Result<CublasHandle> {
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
                            let ws_bytes = configured_cublaslt_workspace_bytes_with_override(
                                workspace_bytes_override,
                            );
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
                                warmed_algos: HashSet::new(),
                                strict_warmed_i8: false,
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
                    let err_str = api.error_string(rc);
                    let dev_shm_avail = sm75_core::probe_dev_shm_available_bytes();
                    let nccl_p2p_level = std::env::var("NCCL_P2P_LEVEL").ok();
                    let nccl_socket_ifname = std::env::var("NCCL_SOCKET_IFNAME").ok();
                    let mut diag = format_nccl_init_error_diagnostic(
                        rc,
                        &err_str,
                        device_ids,
                        dev_shm_avail,
                        nccl_p2p_level.as_deref(),
                        nccl_socket_ifname.as_deref(),
                    );
                    if rc == 1 {
                        let sticky = self.peek_last_error();
                        let bdfs: Vec<String> = device_ids
                            .iter()
                            .map(|&d| {
                                self.query_device_props(d)
                                    .map(|p| format!("GPU#{d}={}", p.pci_bdf))
                                    .unwrap_or_else(|_| format!("GPU#{d}=<unknown>"))
                            })
                            .collect();
                        diag.push_str(&format!(
                            " [cudaPeekAtLastError={sticky}, devices_bdf=[{}]]",
                            bdfs.join(", ")
                        ));
                    }
                    tracing::error!(
                        rc,
                        nccl_error = %err_str,
                        device_ids = ?device_ids,
                        dev_shm_avail_bytes = ?dev_shm_avail,
                        nccl_p2p_level = ?nccl_p2p_level,
                        nccl_socket_ifname = ?nccl_socket_ifname,
                        "{diag}"
                    );
                    return Err(Sm75Error::Cuda { code: rc, msg: diag });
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

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct WarmedCublasLtAlgo {
    is_i8_i32: bool,
    align_a: u32,
    align_b: u32,
    align_c: u32,
    algo_data: [u64; 8],
}

impl WarmedCublasLtAlgo {
    #[inline]
    fn from_key_and_algo(key: CublasLtGemmKey, algo: &CublasLtMatmulAlgo) -> Self {
        Self {
            is_i8_i32: key.is_i8_i32,
            align_a: key.align_a,
            align_b: key.align_b,
            align_c: key.align_c,
            algo_data: algo.data,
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
    warmed_algos: HashSet<WarmedCublasLtAlgo>,
    strict_warmed_i8: bool,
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
        let is_valid = |r: &CublasLtMatmulHeuristicResult| {
            r.state == CUBLAS_STATUS_SUCCESS && (r.workspace_size as u64) <= max_ws_bytes
        };
        let is_warmed = |r: &CublasLtMatmulHeuristicResult| {
            self.warmed_algos
                .contains(&WarmedCublasLtAlgo::from_key_and_algo(key, &r.algo))
        };
        let chosen = if key.is_i8_i32 && self.strict_warmed_i8 {
            // Multi-GPU safety invariant: NEVER select an un-warmed INT8 cubin mid-inference,
            // because CUDA 12 `libcublasLt.so` bypasses `CUDA_MODULE_LOADING=EAGER` and invokes
            // `cuLibraryLoadData()` lazily on first kernel launch, deadlocking against active
            // peer GPU spin-wait collectives (`p2p_dma` / `p2p_allreduce` / `nccl`).
            results[..n_algos].iter().find(|r| is_valid(r) && is_warmed(r))
        } else if !self.warmed_algos.is_empty() {
            results[..n_algos]
                .iter()
                .find(|r| is_valid(r) && is_warmed(r))
                .or_else(|| results[..n_algos].iter().find(|r| is_valid(r)))
        } else {
            results[..n_algos].iter().find(|r| is_valid(r))
        };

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

    fn query_top_candidates(
        &self,
        lt_api: &CublasLtApi,
        key: CublasLtGemmKey,
    ) -> Option<(
        *mut c_void,
        *mut c_void,
        *mut c_void,
        *mut c_void,
        Vec<CublasLtMatmulHeuristicResult>,
    )> {
        let mut matmul_desc: *mut c_void = std::ptr::null_mut();
        let mut a_desc: *mut c_void = std::ptr::null_mut();
        let mut b_desc: *mut c_void = std::ptr::null_mut();
        let mut c_desc: *mut c_void = std::ptr::null_mut();
        let mut pref: *mut c_void = std::ptr::null_mut();
        let cleanup = |md, ad, bd, cd, pr| {
            Self::destroy_descriptors(lt_api, md, ad, bd, cd, pr);
        };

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
            || unsafe {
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
            || unsafe { (lt_api.matmul_preference_create)(&mut pref) } != CUBLAS_STATUS_SUCCESS
        {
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
        let valid: Vec<CublasLtMatmulHeuristicResult> = results[..n_algos]
            .iter()
            .copied()
            .filter(|r| {
                r.state == CUBLAS_STATUS_SUCCESS && (r.workspace_size as u64) <= max_ws_bytes
            })
            .collect();
        if valid.is_empty() {
            cleanup(matmul_desc, a_desc, b_desc, c_desc, pref);
            return None;
        }
        Some((matmul_desc, a_desc, b_desc, c_desc, valid))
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

    /// True when cuBLASLt or `cublasGemmEx` INT8 Tensor Core execution is available on this handle.
    #[inline]
    pub fn is_int8_tensor_core_available(&self) -> bool {
        self.raw.is_null()
            || self.runtime.cublas_lt.is_some()
            || self
                .runtime
                .cublas
                .as_ref()
                .and_then(|api| api.gemm_ex)
                .is_some()
    }

    /// Row-major `C[M, N] = alpha * A[M, K] @ B[N, K]^T + beta * C[M, N]` in FP16 with FP32 accumulate
    /// on the currently bound cuBLAS stream.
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
        let stream_raw = self.current_stream.load(Ordering::Acquire);
        self.gemm_f16_row_major_nt_raw_stream(m, n, k, alpha, a, b, beta, c, stream_raw, None)
    }

    /// Explicit-stream variant of [`Self::gemm_f16_row_major_nt`] (`CUBLAS_COMPUTE_32F`) for
    /// 2-stream Prefill overlap without mutating the handle stream when cuBLASLt is active.
    ///
    /// # Safety
    /// `a`, `b`, `c` must point to valid device FP16 tensors of matching shapes on `stream`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gemm_f16_row_major_nt_on_stream(
        &self,
        m: i32,
        n: i32,
        k: i32,
        alpha: f32,
        a: *const c_void,
        b: *const c_void,
        beta: f32,
        c: *mut c_void,
        stream: &CudaStream,
    ) -> Result<()> {
        self.gemm_f16_row_major_nt_raw_stream(
            m,
            n,
            k,
            alpha,
            a,
            b,
            beta,
            c,
            stream.raw(),
            Some(stream),
        )
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn gemm_f16_row_major_nt_raw_stream(
        &self,
        m: i32,
        n: i32,
        k: i32,
        alpha: f32,
        a: *const c_void,
        b: *const c_void,
        beta: f32,
        c: *mut c_void,
        stream_raw: *mut c_void,
        explicit_stream: Option<&CudaStream>,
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

        if let Some(stream) = explicit_stream {
            self.set_stream(stream)?;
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

    /// Eagerly trigger `libcublasLt.so` cubin loading (`cuLibraryLoadData`) for every distinct
    /// SM75 FP16 and INT8 heuristic algorithm across representative `M` buckets and model `(N, K)`
    /// shapes during startup (strictly BEFORE any multi-GPU spin-wait collective runs).
    ///
    /// Uses transient `StaticArena` scratch (`0 B` persistent VRAM) and executes each unique
    /// `algo.data` at most once (~30–80 ms total). When `lock_i8_strict` is `true` (`TP > 1`),
    /// subsequent runtime INT8 `build_plan` queries strictly pick only pre-warmed algorithms so
    /// an inference step can never stall on `cuLibraryLoadData()` while a peer GPU spins in a
    /// collective (`p2p_dma` / `p2p_allreduce` / `nccl`).
    pub fn warmup_cublaslt_prefill_algos(
        &self,
        stream: &CudaStream,
        arena: &mut crate::StaticArena,
        fp16_nk: &[(i32, i32)],
        i8_nk: &[(i32, i32)],
        lock_i8_strict: bool,
    ) -> Result<usize> {
        const FP16_M_BUCKETS: &[i32] = &[1, 8, 32, 64, 128, 256, 512, 1024, 2048, 4096];
        const I8_M_BUCKETS: &[i32] = &[
            32, 48, 64, 96, 128, 192, 256, 384, 512, 540, 768, 1024, 1536, 2048, 3072, 4096,
            4160, 6144,
        ];
        #[inline]
        fn align256(n: usize) -> usize {
            (n + 255) & !255
        }

        if self.raw.is_null() {
            return Ok(0);
        }
        let (Some(lt_api), Some(lt_mutex)) =
            (self.runtime.cublas_lt.as_ref(), self.lt_state.as_ref())
        else {
            return Ok(0);
        };
        if fp16_nk.is_empty() && i8_nk.is_empty() {
            return Ok(0);
        }

        let avail = arena.remaining_bytes().saturating_sub(4 * 1024 * 1024);
        if avail < 64 * 1024 {
            return Ok(0);
        }

        let mut max_needed = 0usize;
        for &(n, k) in fp16_nk {
            if n <= 0 || k <= 0 {
                continue;
            }
            for &m in FP16_M_BUCKETS {
                let need = align256((m as usize) * (k as usize) * 2)
                    + align256((n as usize) * (k as usize) * 2)
                    + align256((m as usize) * (n as usize) * 2);
                if need <= avail {
                    max_needed = max_needed.max(need);
                }
            }
        }
        for &(n, k) in i8_nk {
            if n <= 0 || k <= 0 || (n % 4) != 0 || (k % 4) != 0 {
                continue;
            }
            for &m in I8_M_BUCKETS {
                let need = align256((m as usize) * (k as usize))
                    + align256((n as usize) * (k as usize))
                    + align256((m as usize) * (n as usize) * 4);
                if need <= avail {
                    max_needed = max_needed.max(need);
                }
            }
        }
        if max_needed == 0 {
            return Ok(0);
        }

        let mark = arena.checkpoint();
        let res = (|| -> Result<usize> {
            let scratch = arena.alloc(max_needed)?;
            unsafe {
                self.runtime
                    .memset_zero_async(scratch.as_mut_ptr(), max_needed, stream)?;
            }
            let base = scratch.as_mut_ptr() as usize;

            let _warmup_guard = CUBLASLT_WARMUP_LOCK.lock();
            let mut state = lt_mutex.lock();
            state.strict_warmed_i8 = false;
            CublasLtState::clear_cache_entries(&mut state.cache, lt_api);

            let (ws_ptr, ws_bytes) = if let Some(ref ws) = state.workspace {
                (ws.raw_mut_ptr(), ws.len())
            } else {
                (std::ptr::null_mut(), 0usize)
            };

            let mut loaded = 0usize;
            let alpha_f32: f32 = 1.0;
            let beta_f32: f32 = 0.0;
            let alpha_i32: i32 = 1;
            let beta_i32: i32 = 0;

            for &(n, k) in fp16_nk {
                if n <= 0 || k <= 0 {
                    continue;
                }
                for &m in FP16_M_BUCKETS {
                    let a_sz = align256((m as usize) * (k as usize) * 2);
                    let b_sz = align256((n as usize) * (k as usize) * 2);
                    let c_sz = align256((m as usize) * (n as usize) * 2);
                    if a_sz + b_sz + c_sz > max_needed {
                        continue;
                    }
                    let a_ptr = base as *const c_void;
                    let b_ptr = (base + a_sz) as *const c_void;
                    let c_ptr = (base + a_sz + b_sz) as *mut c_void;
                    let key = CublasLtGemmKey::row_major_nt(
                        m,
                        n,
                        k,
                        alpha_f32,
                        beta_f32,
                        b_ptr,
                        a_ptr,
                        c_ptr as *const c_void,
                    );
                    if let Some((md, ad, bd, cd, cands)) = state.query_top_candidates(lt_api, key) {
                        if let Some(best) = cands.first() {
                            let wk = WarmedCublasLtAlgo::from_key_and_algo(key, &best.algo);
                            if !state.warmed_algos.contains(&wk) {
                                let (wp, wb) = if best.workspace_size == 0 {
                                    (std::ptr::null_mut(), 0usize)
                                } else {
                                    (ws_ptr, ws_bytes)
                                };
                                let rc = unsafe {
                                    (lt_api.matmul)(
                                        state.handle,
                                        md,
                                        (&alpha_f32 as *const f32) as *const c_void,
                                        b_ptr,
                                        ad,
                                        a_ptr,
                                        bd,
                                        (&beta_f32 as *const f32) as *const c_void,
                                        c_ptr as *const c_void,
                                        cd,
                                        c_ptr,
                                        cd,
                                        &best.algo as *const CublasLtMatmulAlgo,
                                        wp,
                                        wb,
                                        stream.raw(),
                                    )
                                };
                                if rc == CUBLAS_STATUS_SUCCESS {
                                    state.warmed_algos.insert(wk);
                                    loaded += 1;
                                }
                            }
                        }
                        CublasLtState::destroy_descriptors(
                            lt_api,
                            md,
                            ad,
                            bd,
                            cd,
                            std::ptr::null_mut(),
                        );
                    }
                }
            }

            let mut warmed_any_i8 = false;
            for &(n, k) in i8_nk {
                if n <= 0 || k <= 0 || (n % 4) != 0 || (k % 4) != 0 {
                    continue;
                }
                for &m in I8_M_BUCKETS {
                    let a_sz = align256((m as usize) * (k as usize));
                    let b_sz = align256((n as usize) * (k as usize));
                    let c_sz = align256((m as usize) * (n as usize) * 4);
                    if a_sz + b_sz + c_sz > max_needed {
                        continue;
                    }
                    let a_ptr = base as *const c_void;
                    let b_ptr = (base + a_sz) as *const c_void;
                    let c_ptr = (base + a_sz + b_sz) as *mut c_void;
                    let key = CublasLtGemmKey::row_major_nt_i8(
                        m,
                        n,
                        k,
                        b_ptr,
                        a_ptr,
                        c_ptr as *const c_void,
                    );
                    if let Some((md, ad, bd, cd, cands)) = state.query_top_candidates(lt_api, key) {
                        for cand in cands.iter().take(2) {
                            let wk = WarmedCublasLtAlgo::from_key_and_algo(key, &cand.algo);
                            if !state.warmed_algos.contains(&wk) {
                                let (wp, wb) = if cand.workspace_size == 0 {
                                    (std::ptr::null_mut(), 0usize)
                                } else {
                                    (ws_ptr, ws_bytes)
                                };
                                let rc = unsafe {
                                    (lt_api.matmul)(
                                        state.handle,
                                        md,
                                        (&alpha_i32 as *const i32) as *const c_void,
                                        b_ptr,
                                        ad,
                                        a_ptr,
                                        bd,
                                        (&beta_i32 as *const i32) as *const c_void,
                                        c_ptr as *const c_void,
                                        cd,
                                        c_ptr,
                                        cd,
                                        &cand.algo as *const CublasLtMatmulAlgo,
                                        wp,
                                        wb,
                                        stream.raw(),
                                    )
                                };
                                if rc == CUBLAS_STATUS_SUCCESS {
                                    state.warmed_algos.insert(wk);
                                    warmed_any_i8 = true;
                                    loaded += 1;
                                }
                            } else {
                                warmed_any_i8 = true;
                            }
                        }
                        CublasLtState::destroy_descriptors(
                            lt_api,
                            md,
                            ad,
                            bd,
                            cd,
                            std::ptr::null_mut(),
                        );
                    }
                }
            }

            stream.synchronize()?;
            state.strict_warmed_i8 = lock_i8_strict && !i8_nk.is_empty() && warmed_any_i8;
            Ok(loaded)
        })();
        arena.restore(mark);
        res
    }

    /// Return `true` when `try_gemm_i8_row_major_nt` has a safe (pre-warmed under multi-GPU strict
    /// mode) cuBLASLt INT8 plan for `(m, n, k)` and pointer alignments, performing ONLY host-side
    /// heuristic lookup (zero kernel launches / zero `cuLibraryLoadData`).
    pub fn can_run_i8_row_major_nt(
        &self,
        m: i32,
        n: i32,
        k: i32,
        d_a_i8: u64,
        d_b_i8: u64,
        d_c_i32: u64,
    ) -> bool {
        if m <= 0 || n <= 0 || k <= 0 || self.raw.is_null() {
            return true;
        }
        let (Some(lt_api), Some(lt_mutex)) =
            (self.runtime.cublas_lt.as_ref(), self.lt_state.as_ref())
        else {
            return true;
        };
        let a_ptr = d_a_i8 as usize as *const c_void;
        let b_ptr = d_b_i8 as usize as *const c_void;
        let c_ptr = d_c_i32 as usize as *const c_void;
        let key = CublasLtGemmKey::row_major_nt_i8(m, n, k, b_ptr, a_ptr, c_ptr);
        let mut state = lt_mutex.lock();
        if !state.cache.contains_key(&key) {
            if state.cache.len() >= MAX_CUBLASLT_CACHE_ENTRIES {
                CublasLtState::clear_cache_entries(&mut state.cache, lt_api);
            }
            let built = state.build_plan(lt_api, key);
            state.cache.insert(key, built);
        }
        state
            .cache
            .get(&key)
            .is_some_and(Option::is_some)
            || !state.strict_warmed_i8
    }

    /// Non-blocking multi-GPU-safe variant of [`Self::gemm_i8_row_major_nt`]: returns `Ok(false)`
    /// without invoking `cublasGemmEx` when multi-GPU strict warmed-algo mode is active and no
    /// pre-warmed `cublasLt` cubin matches `(m, n, k)`, allowing callers to fall back cleanly to
    /// pre-loaded SM75 AOT Humming IMMA kernels without risking a `cuLibraryLoadData()` deadlock.
    ///
    /// # Safety
    /// `d_a_i8`, `d_b_i8`, and `d_c_i32` must be valid device addresses for row-major
    /// `A[M, K]` (`i8`), `B[N, K]` (`i8`), and `C[M, N]` (`i32`) on the active CUDA device.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn try_gemm_i8_row_major_nt(
        &self,
        m: i32,
        n: i32,
        k: i32,
        d_a_i8: u64,
        d_b_i8: u64,
        d_c_i32: u64,
        stream: &CudaStream,
    ) -> Result<bool> {
        if m < 0 || n < 0 || k < 0 {
            return Err(Sm75Error::InvalidConfig(format!(
                "gemm_i8_row_major_nt negative dims: m={m}, n={n}, k={k}"
            )));
        }
        if m == 0 || n == 0 || k == 0 {
            return Ok(true);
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
            return Ok(true);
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
                return Ok(true);
            }
            if state_ref.strict_warmed_i8 {
                return Ok(false);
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
        Ok(true)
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
        if self.try_gemm_i8_row_major_nt(m, n, k, d_a_i8, d_b_i8, d_c_i32, stream)? {
            Ok(())
        } else {
            Err(Sm75Error::Cuda {
                code: -2,
                msg: format!(
                    "cublasLtMatmul(INT8, m={m}, n={n}, k={k}) skipped: no pre-warmed cubin under multi-GPU strict mode"
                ),
            })
        }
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
                let err_str = api.error_string(rc);
                return Err(Sm75Error::Cuda {
                    code: rc,
                    msg: format!("ncclAllReduce(FP16) failed with status {rc} ({err_str})"),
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
                let err_str = api.error_string(rc);
                return Err(Sm75Error::Cuda {
                    code: rc,
                    msg: format!("ncclAllReduce(FP32) failed with status {rc} ({err_str})"),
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
                let err_str = api.error_string(rc);
                return Err(Sm75Error::Cuda {
                    code: rc,
                    msg: format!("ncclAllGather(FP16) failed with status {rc} ({err_str})"),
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
                let err_str = api.error_string(rc);
                return Err(Sm75Error::Cuda {
                    code: rc,
                    msg: format!("ncclAllGather(INT32) failed with status {rc} ({err_str})"),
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
                let err_str = api.error_string(rc);
                return Err(Sm75Error::Cuda {
                    code: rc,
                    msg: format!("ncclReduceScatter(FP16) failed with status {rc} ({err_str})"),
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

    #[test]
    fn cublaslt_workspace_override_clamps_cleanly() {
        assert_eq!(
            configured_cublaslt_workspace_bytes_with_override(Some(0)),
            0
        );
        assert_eq!(
            configured_cublaslt_workspace_bytes_with_override(Some(16 * 1024 * 1024)),
            16 * 1024 * 1024
        );
        assert_eq!(
            configured_cublaslt_workspace_bytes_with_override(Some(512 * 1024 * 1024)),
            MAX_CUBLASLT_WORKSPACE_BYTES
        );
        let rt = CudaRuntime::new_mock(1, DEFAULT_MOCK_T10_MEM_BYTES);
        assert!(rt.create_cublas_with_workspace(Some(16 * 1024 * 1024)).is_ok());
    }

    #[test]
    fn query_device_props_reports_real_sm_count_and_nccl_status2_diagnostics() {
        let rt_t4 = CudaRuntime::new_mock_with_sm_count(
            2,
            16 * 1024 * 1024 * 1024,
            40,
            "Tesla T4",
        );
        let p0 = rt_t4.query_device_props(0).unwrap();
        assert_eq!(p0.multi_processor_count, 40);
        assert_eq!(p0.major, 7);
        assert_eq!(p0.minor, 5);
        assert_eq!(p0.total_global_mem_bytes, 16u64 << 30);
        assert!(p0.name.contains("Tesla T4"));
        assert_eq!(p0.pci_bdf, "0000:01:00.0");
        assert!(rt_t4.query_device_props(5).is_err());

        let diag = format_nccl_init_error_diagnostic(
            2,
            "unhandled system error",
            &[0, 1, 2, 3, 4, 5, 6, 7],
            Some(64 * 1024 * 1024),
            Some("SYS"),
            Some("lo"),
        );
        assert!(diag.contains("unhandled system error"));
        assert!(diag.contains("--shm-size=4g"));
        assert!(diag.contains("NCCL_P2P_LEVEL=SYS"));
        assert!(diag.contains("64 MiB"));
    }

    #[test]
    fn cublaslt_prefill_warmup_and_try_i8_gemm_contract() {
        let rt = CudaRuntime::new_mock(2, DEFAULT_MOCK_T10_MEM_BYTES);
        let stream = rt.create_stream().unwrap();
        let cublas = rt.create_cublas().unwrap();
        let mut arena = crate::StaticArena::new(&rt, 16 * 1024 * 1024).unwrap();
        let loaded = cublas
            .warmup_cublaslt_prefill_algos(
                &stream,
                &mut arena,
                &[(2048, 1024)],
                &[(2048, 1024)],
                true,
            )
            .unwrap();
        assert_eq!(loaded, 0);
        assert_eq!(arena.used_bytes(), 0);
        assert!(cublas.can_run_i8_row_major_nt(540, 2048, 1024, 256, 512, 768));

        let mut a_dev = rt.alloc_device(8).unwrap();
        let mut b_dev = rt.alloc_device(12).unwrap();
        let c_dev = rt.alloc_device(24).unwrap();
        a_dev
            .copy_from_host(&[1u8, 254, 3, 252, 5, 6, 249, 8])
            .unwrap();
        b_dev
            .copy_from_host(&[2u8, 0, 255, 3, 255, 4, 2, 1, 3, 253, 1, 254])
            .unwrap();
        let ran = unsafe {
            cublas
                .try_gemm_i8_row_major_nt(
                    2,
                    3,
                    4,
                    a_dev.device_addr(),
                    b_dev.device_addr(),
                    c_dev.device_addr(),
                    &stream,
                )
                .unwrap()
        };
        assert!(ran);
        let mut c_bytes = [0u8; 24];
        c_dev.copy_to_host(&mut c_bytes).unwrap();
        let c_out: Vec<i32> = c_bytes
            .chunks_exact(4)
            .map(|ch| i32::from_ne_bytes([ch[0], ch[1], ch[2], ch[3]]))
            .collect();
        assert_eq!(c_out, vec![-13, -7, 20, 41, 13, -26]);
    }

    #[test]
    fn portable_pinned_alloc_free_sticky_error_and_preflight_health() {
        // 1. Sticky fatal CUDA error classification.
        for code in [46, 100, 700, 716, 719, 804, 999] {
            assert!(is_fatal_sticky_cuda_error(code));
        }
        for code in [0, 2, 36, 600, 704] {
            assert!(!is_fatal_sticky_cuda_error(code));
        }

        // 2. Portable pinned alloc/free lifecycle (4 KiB aligned in mock mode).
        let rt = CudaRuntime::new_mock(4, DEFAULT_MOCK_T10_MEM_BYTES);
        assert!(rt.alloc_pinned_portable(0).unwrap().is_null());
        let ptr = rt.alloc_pinned_portable(128 * 1024).unwrap();
        assert!(!ptr.is_null());
        assert_eq!((ptr as usize) % PORTABLE_HOST_ALIGNMENT, 0);
        assert_eq!(rt.mock_pinned_allocation_count(), 1);
        rt.free_pinned_host(ptr).unwrap();
        assert_eq!(rt.mock_pinned_allocation_count(), 0);
        rt.free_pinned_host(std::ptr::null_mut()).unwrap();

        // 3. Pre-flight GPU health check passes when healthy and fails fast with PCI BDF on Xid/719.
        rt.preflight_gpu_health(&[0, 1, 2, 3]).unwrap();
        rt.inject_mock_device_error(0, 719);
        let err = rt.preflight_gpu_health(&[0, 1, 2, 3]).unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("GPU #0"), "msg={msg}");
        assert!(msg.contains("PCI 0000:01:00.0"), "msg={msg}");
        assert!(msg.contains("719"), "msg={msg}");
        assert!(msg.contains("Xid"), "msg={msg}");
        rt.inject_mock_device_error(0, 0);
        rt.preflight_gpu_health(&[0, 1, 2, 3]).unwrap();

        // 4. NCCL rc == 1 diagnostic hint includes sticky CUDA / Xid guidance.
        let diag1 = format_nccl_init_error_diagnostic(
            1,
            "unhandled cuda error",
            &[0, 1, 2, 3],
            Some(4096 * 1024 * 1024),
            None,
            None,
        );
        assert!(diag1.contains("ncclUnhandledCudaError"));
        assert!(diag1.contains("719"));
        assert!(diag1.contains("dmesg"));
    }
}
