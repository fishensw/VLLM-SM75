//! P8-safe dynamic NVML PCIe RX/TX throughput probe via `libloading`.
//!
//! Loads `libnvidia-ml.so.1` (falling back to `libnvidia-ml.so`) directly without
//! initializing any CUDA driver or runtime context (`cuInit`/`cudaSetDevice`),
//! preserving idle P8 GPU power states.

use libc::c_void;
use libloading::Library;
use sm75_core::{Result, Sm75Error};
use std::fmt::Write as _;

const NVML_SUCCESS: i32 = 0;
const NVML_PCIE_UTIL_TX_BYTES: u32 = 0;
const NVML_PCIE_UTIL_RX_BYTES: u32 = 1;

type NvmlInitFn = unsafe extern "C" fn() -> i32;
type NvmlShutdownFn = unsafe extern "C" fn() -> i32;
type NvmlDeviceGetCountFn = unsafe extern "C" fn(*mut u32) -> i32;
type NvmlDeviceGetHandleByIndexFn = unsafe extern "C" fn(u32, *mut *mut c_void) -> i32;
type NvmlDeviceGetPcieThroughputFn = unsafe extern "C" fn(*mut c_void, u32, *mut u32) -> i32;

/// Per-GPU NVML PCIe throughput sample (in KB/s, matching NVML's 20 ms counter window).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GpuPcieSample {
    pub index: u32,
    pub rx_kbps: u32,
    pub tx_kbps: u32,
}

/// Format PCIe throughput samples into compact JSON:
/// `[{"index":0,"rxKBps":488,"txKBps":2734},...]`.
pub fn format_pcie_samples_json(samples: &[GpuPcieSample]) -> String {
    let mut out = String::with_capacity(2 + samples.len() * 44);
    out.push('[');
    for (i, sample) in samples.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let _ = write!(
            out,
            "{{\"index\":{},\"rxKBps\":{},\"txKBps\":{}}}",
            sample.index, sample.rx_kbps, sample.tx_kbps
        );
    }
    out.push(']');
    out
}

/// Alias for [`format_pcie_samples_json`].
pub fn to_json_array(samples: &[GpuPcieSample]) -> String {
    format_pcie_samples_json(samples)
}

#[inline]
fn load_nvml_library() -> Option<Library> {
    for name in ["libnvidia-ml.so.1", "libnvidia-ml.so"] {
        // SAFETY: Standard dynamic library loading for NVML; never initializes CUDA.
        if let Ok(lib) = unsafe { Library::new(name) } {
            return Some(lib);
        }
    }
    None
}

#[inline]
fn get_sym<T: Copy>(lib: &Library, sym: &[u8]) -> Option<T> {
    // SAFETY: Symbol types match NVIDIA's official `nvml.h` C ABI.
    unsafe { lib.get::<T>(sym).ok().map(|s| *s) }
}

/// RAII session owning an initialized NVML library handle and guaranteeing `nvmlShutdown()`
/// runs before the shared library is unloaded, even on early return or panic.
struct NvmlSession {
    shutdown: NvmlShutdownFn,
    get_count: NvmlDeviceGetCountFn,
    get_handle: NvmlDeviceGetHandleByIndexFn,
    get_pcie_throughput: NvmlDeviceGetPcieThroughputFn,
    _lib: Library,
}

impl Drop for NvmlSession {
    fn drop(&mut self) {
        // SAFETY: `nvmlInit_v2` succeeded before constructing `Self`, and `Drop::drop`
        // executes before `_lib` is dropped and unloaded.
        unsafe {
            let _ = (self.shutdown)();
        }
    }
}

/// Sample PCIe RX/TX throughput (KB/s) across all NVML-visible GPUs without initializing CUDA.
pub fn sample_all_pcie_throughput() -> Result<Vec<GpuPcieSample>> {
    let lib = load_nvml_library().ok_or_else(|| Sm75Error::Cuda {
        code: -1,
        msg: "failed to dynamically load libnvidia-ml.so.1 or libnvidia-ml.so".to_string(),
    })?;

    let init: NvmlInitFn = get_sym(&lib, b"nvmlInit_v2\0").ok_or_else(|| Sm75Error::Cuda {
        code: -1,
        msg: "missing NVML symbol nvmlInit_v2".to_string(),
    })?;
    let shutdown: NvmlShutdownFn =
        get_sym(&lib, b"nvmlShutdown\0").ok_or_else(|| Sm75Error::Cuda {
            code: -1,
            msg: "missing NVML symbol nvmlShutdown".to_string(),
        })?;
    let get_count: NvmlDeviceGetCountFn =
        get_sym(&lib, b"nvmlDeviceGetCount_v2\0").ok_or_else(|| Sm75Error::Cuda {
            code: -1,
            msg: "missing NVML symbol nvmlDeviceGetCount_v2".to_string(),
        })?;
    let get_handle: NvmlDeviceGetHandleByIndexFn =
        get_sym(&lib, b"nvmlDeviceGetHandleByIndex_v2\0").ok_or_else(|| Sm75Error::Cuda {
            code: -1,
            msg: "missing NVML symbol nvmlDeviceGetHandleByIndex_v2".to_string(),
        })?;
    let get_pcie_throughput: NvmlDeviceGetPcieThroughputFn =
        get_sym(&lib, b"nvmlDeviceGetPcieThroughput\0").ok_or_else(|| Sm75Error::Cuda {
            code: -1,
            msg: "missing NVML symbol nvmlDeviceGetPcieThroughput".to_string(),
        })?;

    // SAFETY: Standard NVML initialization call with no arguments.
    let init_rc = unsafe { init() };
    if init_rc != NVML_SUCCESS {
        return Err(Sm75Error::Cuda {
            code: init_rc,
            msg: format!("nvmlInit_v2 failed with status {init_rc}"),
        });
    }

    let session = NvmlSession {
        shutdown,
        get_count,
        get_handle,
        get_pcie_throughput,
        _lib: lib,
    };

    let mut count: u32 = 0;
    // SAFETY: `count` is a valid aligned `u32` out-pointer and NVML is initialized.
    let count_rc = unsafe { (session.get_count)(&mut count) };
    if count_rc != NVML_SUCCESS {
        return Err(Sm75Error::Cuda {
            code: count_rc,
            msg: format!("nvmlDeviceGetCount_v2 failed with status {count_rc}"),
        });
    }

    let mut samples = Vec::with_capacity(count as usize);
    for index in 0..count {
        let mut handle: *mut c_void = std::ptr::null_mut();
        // SAFETY: Valid initialized NVML session and out-pointer.
        let handle_rc = unsafe { (session.get_handle)(index, &mut handle) };
        if handle_rc != NVML_SUCCESS || handle.is_null() {
            continue;
        }

        let mut tx_kbps: u32 = 0;
        let mut rx_kbps: u32 = 0;
        // SAFETY: `handle` is valid for this NVML session and out-pointers are aligned `u32`s.
        let tx_rc = unsafe {
            (session.get_pcie_throughput)(handle, NVML_PCIE_UTIL_TX_BYTES, &mut tx_kbps)
        };
        let rx_rc = unsafe {
            (session.get_pcie_throughput)(handle, NVML_PCIE_UTIL_RX_BYTES, &mut rx_kbps)
        };
        if tx_rc != NVML_SUCCESS || rx_rc != NVML_SUCCESS {
            continue;
        }

        samples.push(GpuPcieSample {
            index,
            rx_kbps,
            tx_kbps,
        });
    }

    if samples.is_empty() {
        return Err(Sm75Error::Cuda {
            code: -1,
            msg: format!("NVML returned 0 valid PCIe throughput samples (device_count={count})"),
        });
    }

    Ok(samples)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn format_pcie_samples_json_emits_exact_schema() {
        assert_eq!(format_pcie_samples_json(&[]), "[]");

        let single = [GpuPcieSample {
            index: 0,
            rx_kbps: 488,
            tx_kbps: 2734,
        }];
        assert_eq!(
            format_pcie_samples_json(&single),
            r#"[{"index":0,"rxKBps":488,"txKBps":2734}]"#
        );
        assert_eq!(to_json_array(&single), format_pcie_samples_json(&single));

        let multi = [
            GpuPcieSample {
                index: 0,
                rx_kbps: 488,
                tx_kbps: 2734,
            },
            GpuPcieSample {
                index: 1,
                rx_kbps: 0,
                tx_kbps: 1024,
            },
            GpuPcieSample {
                index: 3,
                rx_kbps: 987654,
                tx_kbps: 123456,
            },
        ];
        assert_eq!(
            format_pcie_samples_json(&multi),
            r#"[{"index":0,"rxKBps":488,"txKBps":2734},{"index":1,"rxKBps":0,"txKBps":1024},{"index":3,"rxKBps":987654,"txKBps":123456}]"#
        );

        assert_eq!(NVML_SUCCESS, 0);
        assert_eq!(NVML_PCIE_UTIL_TX_BYTES, 0);
        assert_eq!(NVML_PCIE_UTIL_RX_BYTES, 1);
    }
}
