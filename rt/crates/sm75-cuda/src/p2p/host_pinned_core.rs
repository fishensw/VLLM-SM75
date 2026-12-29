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

pub(super) const CUDA_HOST_ALLOC_PORTABLE: c_uint = 0x01;
pub(super) const HOST_PINNED_AR_CHUNKS: usize = 16;
/// 4-slot ring for `HostPinnedAllReduceState` (eliminates `begin_allgather_d2h` `epoch > 2` reuse stalls).
pub const HOST_PINNED_AR_SLOTS: usize = 4;
pub(super) const HOST_PINNED_AR_SLOT_MASK: usize = HOST_PINNED_AR_SLOTS - 1;
pub(super) const HOST_PINNED_DCP_SLOTS: usize = 2;
pub(super) const HOST_PINNED_AG_CHUNKS: usize = 4;
pub(super) const HOST_PINNED_DCP_CHUNKS: usize = 8;

/// Short `cudaEventQuery` spin budget before falling back to `cudaEventSynchronize`
/// (preserves `cudaDeviceScheduleBlockingSync` P8 idle power drop on Tesla T10 while
/// avoiding ~0.7 ms OS IRQ/futex sleep during active prefill collectives).
pub(super) const FAST_EVENT_SYNC_SPINS: usize = 32_768;

/// Short atomic spin budget for cross-thread `CoarseSp4CommWorker` / ticket handoff
/// before parking on `Condvar::wait` (0% CPU when idle, <1 us wake when active).
pub(super) const FAST_WORKER_HANDOFF_SPINS: usize = 16_384;

/// Low-latency event wait using `cudaEventQuery` spin-then-sleep fallback.
#[inline]
pub(super) unsafe fn fast_event_sync(rt: &CudartApi, ev: *mut c_void, ctx: &str) -> Result<()> {
    if ev.is_null() {
        return Ok(());
    }
    for _ in 0..FAST_EVENT_SYNC_SPINS {
        let rc = (rt.event_query)(ev);
        if rc == CUDA_SUCCESS {
            return Ok(());
        }
        if rc != CUDA_ERROR_NOT_READY {
            return cuda_check(rc, ctx);
        }
        std::hint::spin_loop();
    }
    cuda_check((rt.event_synchronize)(ev), ctx)
}

/// Public low-latency [`CudaEvent`] wait helper using `cudaEventQuery` spin-then-sleep.
///
/// Spins up to `32_768` iterations on `cudaEventQuery` (~1 us latency under
/// `cudaDeviceScheduleBlockingSync`), then falls back to `cudaEventSynchronize` so idle
/// GPUs still drop to P8. Returns `Ok(())` immediately for mock CUDA events.
pub fn fast_event_sync_event(ev: &CudaEvent) -> Result<()> {
    if ev.raw().is_null() {
        return Ok(());
    }
    if let Some(rt) = standalone_cudart() {
        unsafe { fast_event_sync(rt, ev.raw(), "cudaEventSynchronize(fast_event_sync_event)") }
    } else {
        ev.synchronize()
    }
}

/// Parse an optional `SM75_HOST_COMM_ASYNC` value (default: `true`; `"0"|"false"|"no"|"off"|"disabled"` disables).
pub fn parse_host_comm_async_env(raw: Option<&str>) -> bool {
    !matches!(
        raw.map(str::trim).map(str::to_ascii_lowercase).as_deref(),
        Some("0" | "false" | "no" | "off" | "disabled")
    )
}

pub(super) fn host_comm_async_from_env() -> bool {
    let raw = std::env::var("SM75_HOST_COMM_ASYNC").ok();
    parse_host_comm_async_env(raw.as_deref())
}

#[repr(align(64))]
pub(super) struct CacheAlignedAtomicU64(pub(super) AtomicU64);

impl CacheAlignedAtomicU64 {
    #[inline]
    pub(super) fn new(v: u64) -> Self {
        Self(AtomicU64::new(v))
    }
}

pub(super) struct PortablePinnedBytes {
    pub(super) ptr: *mut u8,
    #[allow(dead_code)]
    pub(super) cap_bytes: usize,
    pub(super) _mock_backing: Option<AlignedHostAlloc>,
    pub(super) is_real_cuda: bool,
}

// SAFETY: Exclusively owned portable CUDA pinned host memory (or aligned heap memory in MockCpu),
// accessed across worker threads only at disjoint slices/epochs guarded by acquire/release gates.
unsafe impl Send for PortablePinnedBytes {}
unsafe impl Sync for PortablePinnedBytes {}

impl PortablePinnedBytes {
    pub(super) fn allocate(runtime: &CudaRuntime, bytes: usize) -> Result<Self> {
        let cap_bytes = bytes.max(256);
        if let Some(rt) = runtime.cudart.as_ref() {
            // Ensure standalone CUDART is warmed while creating pinned state.
            let _ = standalone_cudart();
            let mut ptr: *mut c_void = std::ptr::null_mut();
            cuda_check(
                unsafe { (rt.host_alloc)(&mut ptr, cap_bytes, CUDA_HOST_ALLOC_PORTABLE) },
                "cudaHostAlloc(Portable)",
            )?;
            if ptr.is_null() {
                return Err(Sm75Error::Cuda {
                    code: 2,
                    msg: format!("cudaHostAlloc(Portable) returned null for {cap_bytes} bytes"),
                });
            }
            unsafe {
                std::ptr::write_bytes(ptr as *mut u8, 0, cap_bytes);
            }
            Ok(Self {
                ptr: ptr as *mut u8,
                cap_bytes,
                _mock_backing: None,
                is_real_cuda: true,
            })
        } else {
            let backing = AlignedHostAlloc::new_zeroed(cap_bytes, HOST_BUFFER_ALIGNMENT)?;
            let ptr = backing.as_ptr() as *mut u8;
            Ok(Self {
                ptr,
                cap_bytes,
                _mock_backing: Some(backing),
                is_real_cuda: false,
            })
        }
    }

    #[inline]
    pub(super) fn as_mut_u16(&self) -> *mut u16 {
        self.ptr as *mut u16
    }

    #[inline]
    pub(super) fn as_const_u16(&self) -> *const u16 {
        self.ptr as *const u16
    }

    #[inline]
    pub(super) fn as_mut_f32(&self) -> *mut f32 {
        self.ptr as *mut f32
    }

    #[inline]
    pub(super) fn as_const_f32(&self) -> *const f32 {
        self.ptr as *const f32
    }

    #[inline]
    pub(super) fn as_mut_void(&self) -> *mut c_void {
        self.ptr as *mut c_void
    }

    #[inline]
    pub(super) fn as_const_void(&self) -> *const c_void {
        self.ptr as *const c_void
    }
}

impl Drop for PortablePinnedBytes {
    fn drop(&mut self) {
        if self.is_real_cuda && !self.ptr.is_null() {
            if let Some(rt) = standalone_cudart() {
                let _ = unsafe { (rt.free_host)(self.ptr as *mut c_void) };
            }
            self.ptr = std::ptr::null_mut();
        }
    }
}

pub(super) struct HostPinnedRankCuda<const N_CHUNKS: usize, const N_SLOTS: usize = HOST_PINNED_AR_SLOTS> {
    pub(super) device_id: i32,
    pub(super) stream_d2h: *mut c_void,
    pub(super) stream_h2d: *mut c_void,
    pub(super) ev_ready: *mut c_void,
    pub(super) ev_d2h: [[*mut c_void; N_CHUNKS]; N_SLOTS],
    pub(super) ev_done: [*mut c_void; N_SLOTS],
    pub(super) is_real_cuda: bool,
}

// SAFETY: Per-rank CUDA streams/events are only accessed by their owning rank thread (or its
// dedicated `CoarseSp4CommWorker` synchronized via happens-before queue/ticket handoff) and
// destroyed on Drop under that rank's device context.
unsafe impl<const N_CHUNKS: usize, const N_SLOTS: usize> Send for HostPinnedRankCuda<N_CHUNKS, N_SLOTS> {}
unsafe impl<const N_CHUNKS: usize, const N_SLOTS: usize> Sync for HostPinnedRankCuda<N_CHUNKS, N_SLOTS> {}

impl<const N_CHUNKS: usize, const N_SLOTS: usize> HostPinnedRankCuda<N_CHUNKS, N_SLOTS> {
    pub(super) fn create(runtime: &CudaRuntime, device_id: i32) -> Result<Self> {
        let Some(rt) = runtime.cudart.as_ref() else {
            return Ok(Self {
                device_id,
                stream_d2h: std::ptr::null_mut(),
                stream_h2d: std::ptr::null_mut(),
                ev_ready: std::ptr::null_mut(),
                ev_d2h: [[std::ptr::null_mut(); N_CHUNKS]; N_SLOTS],
                ev_done: [std::ptr::null_mut(); N_SLOTS],
                is_real_cuda: false,
            });
        };
        let _ = standalone_cudart();
        let prev_dev = runtime.current_device().unwrap_or(device_id);
        cuda_check(unsafe { (rt.set_device)(device_id) }, "cudaSetDevice")?;

        let mut res = Self {
            device_id,
            stream_d2h: std::ptr::null_mut(),
            stream_h2d: std::ptr::null_mut(),
            ev_ready: std::ptr::null_mut(),
            ev_d2h: [[std::ptr::null_mut(); N_CHUNKS]; N_SLOTS],
            ev_done: [std::ptr::null_mut(); N_SLOTS],
            is_real_cuda: true,
        };

        let init_result = (|| -> Result<()> {
            cuda_check(
                unsafe {
                    (rt.stream_create_with_flags)(&mut res.stream_d2h, CUDA_STREAM_NON_BLOCKING)
                },
                "cudaStreamCreateWithFlags(host_pinned_d2h)",
            )?;
            cuda_check(
                unsafe {
                    (rt.stream_create_with_flags)(&mut res.stream_h2d, CUDA_STREAM_NON_BLOCKING)
                },
                "cudaStreamCreateWithFlags(host_pinned_h2d)",
            )?;
            cuda_check(
                unsafe {
                    (rt.event_create_with_flags)(&mut res.ev_ready, CUDA_EVENT_DISABLE_TIMING)
                },
                "cudaEventCreateWithFlags(host_pinned_ready)",
            )?;
            for s in 0..N_SLOTS {
                cuda_check(
                    unsafe {
                        (rt.event_create_with_flags)(
                            &mut res.ev_done[s],
                            CUDA_EVENT_DISABLE_TIMING,
                        )
                    },
                    "cudaEventCreateWithFlags(host_pinned_done)",
                )?;
                for c in 0..N_CHUNKS {
                    cuda_check(
                        unsafe {
                            (rt.event_create_with_flags)(
                                &mut res.ev_d2h[s][c],
                                CUDA_EVENT_DISABLE_TIMING,
                            )
                        },
                        "cudaEventCreateWithFlags(host_pinned_d2h_chunk)",
                    )?;
                }
            }
            Ok(())
        })();

        let _ = unsafe { (rt.set_device)(prev_dev) };
        init_result?;
        Ok(res)
    }
}

impl<const N_CHUNKS: usize, const N_SLOTS: usize> Drop for HostPinnedRankCuda<N_CHUNKS, N_SLOTS> {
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
        for s in 0..N_SLOTS {
            for c in 0..N_CHUNKS {
                if !self.ev_d2h[s][c].is_null() {
                    let _ = unsafe { (rt.event_destroy)(self.ev_d2h[s][c]) };
                    self.ev_d2h[s][c] = std::ptr::null_mut();
                }
            }
            if !self.ev_done[s].is_null() {
                let _ = unsafe { (rt.event_destroy)(self.ev_done[s]) };
                self.ev_done[s] = std::ptr::null_mut();
            }
        }
        if !self.ev_ready.is_null() {
            let _ = unsafe { (rt.event_destroy)(self.ev_ready) };
            self.ev_ready = std::ptr::null_mut();
        }
        if !self.stream_h2d.is_null() {
            let _ = unsafe { (rt.stream_destroy)(self.stream_h2d) };
            self.stream_h2d = std::ptr::null_mut();
        }
        if !self.stream_d2h.is_null() {
            let _ = unsafe { (rt.stream_destroy)(self.stream_d2h) };
            self.stream_d2h = std::ptr::null_mut();
        }
        let _ = unsafe { (rt.set_device)(prev_dev) };
    }
}

#[inline]
pub(super) fn compute_aligned_chunk_bounds(total: usize, num_chunks: usize, idx: usize, align: usize) -> (usize, usize) {
    if total == 0 || num_chunks == 0 {
        return (0, 0);
    }
    let mask = !(align.saturating_sub(1));
    let start = if idx == 0 {
        0
    } else {
        (((idx * total) / num_chunks) & mask).min(total)
    };
    let end = if idx + 1 >= num_chunks {
        total
    } else {
        ((((idx + 1) * total) / num_chunks) & mask).min(total)
    };
    (start, end.max(start))
}

#[inline]
pub(super) fn f16_bits_to_f32_exact(bits: u16) -> f32 {
    let sign = ((bits & 0x8000) as u32) << 16;
    let exp = ((bits >> 10) & 0x1F) as u32;
    let mant = (bits & 0x03FF) as u32;
    if exp == 0 {
        if mant == 0 {
            f32::from_bits(sign)
        } else {
            let v = (mant as f32) * f32::from_bits(0x3380_0000);
            if sign != 0 {
                -v
            } else {
                v
            }
        }
    } else if exp == 31 {
        if mant == 0 {
            f32::from_bits(sign | 0x7F80_0000)
        } else {
            f32::from_bits(sign | 0x7FC0_0000 | (mant << 13))
        }
    } else {
        f32::from_bits(sign | ((exp + 112) << 23) | (mant << 13))
    }
}

#[inline]
pub(super) fn f32_to_f16_bits_rne(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;

    if exp == 255 {
        return if mant == 0 {
            sign | 0x7C00
        } else {
            sign | 0x7E00 | ((mant >> 13) as u16)
        };
    }

    let unbiased = exp - 127;
    if unbiased > 15 {
        return sign | 0x7C00;
    }
    if unbiased < -24 {
        return sign;
    }
    if unbiased < -14 {
        let full_mant = mant | 0x0080_0000;
        let shift = (-14 - unbiased) as u32;
        let sub_shift = shift + 13;
        let half_bit = 1u32 << (sub_shift - 1);
        let low_mask = (1u32 << sub_shift) - 1;
        let mut h_mant = full_mant >> sub_shift;
        let rem = full_mant & low_mask;
        if rem > half_bit || (rem == half_bit && (h_mant & 1) != 0) {
            h_mant += 1;
        }
        return sign | (h_mant as u16);
    }

    let h_exp = ((unbiased + 15) as u32) << 10;
    let mut h_mant = mant >> 13;
    let rem = mant & 0x1FFF;
    if rem > 0x1000 || (rem == 0x1000 && (h_mant & 1) != 0) {
        h_mant += 1;
        if h_mant == 0x0400 {
            let next_exp = ((unbiased + 16) as u32) << 10;
            return if unbiased + 16 >= 31 {
                sign | 0x7C00
            } else {
                sign | (next_exp as u16)
            };
        }
    }
    sign | (h_exp as u16) | (h_mant as u16)
}

#[inline]
pub(super) unsafe fn reduce_f16_balanced_scalar(
    inputs: &[*const u16],
    out: *mut u16,
    offset: usize,
    len: usize,
) {
    let tp = inputs.len();
    match tp {
        2 => {
            let p0 = inputs[0].add(offset);
            let p1 = inputs[1].add(offset);
            let dst = out.add(offset);
            for i in 0..len {
                let s = f16_bits_to_f32_exact(*p0.add(i)) + f16_bits_to_f32_exact(*p1.add(i));
                *dst.add(i) = f32_to_f16_bits_rne(s);
            }
        }
        4 => {
            let p0 = inputs[0].add(offset);
            let p1 = inputs[1].add(offset);
            let p2 = inputs[2].add(offset);
            let p3 = inputs[3].add(offset);
            let dst = out.add(offset);
            for i in 0..len {
                let s01 = f16_bits_to_f32_exact(*p0.add(i)) + f16_bits_to_f32_exact(*p1.add(i));
                let s23 = f16_bits_to_f32_exact(*p2.add(i)) + f16_bits_to_f32_exact(*p3.add(i));
                *dst.add(i) = f32_to_f16_bits_rne(s01 + s23);
            }
        }
        8 => {
            let p0 = inputs[0].add(offset);
            let p1 = inputs[1].add(offset);
            let p2 = inputs[2].add(offset);
            let p3 = inputs[3].add(offset);
            let p4 = inputs[4].add(offset);
            let p5 = inputs[5].add(offset);
            let p6 = inputs[6].add(offset);
            let p7 = inputs[7].add(offset);
            let dst = out.add(offset);
            for i in 0..len {
                let s01 = f16_bits_to_f32_exact(*p0.add(i)) + f16_bits_to_f32_exact(*p1.add(i));
                let s23 = f16_bits_to_f32_exact(*p2.add(i)) + f16_bits_to_f32_exact(*p3.add(i));
                let s45 = f16_bits_to_f32_exact(*p4.add(i)) + f16_bits_to_f32_exact(*p5.add(i));
                let s67 = f16_bits_to_f32_exact(*p6.add(i)) + f16_bits_to_f32_exact(*p7.add(i));
                *dst.add(i) = f32_to_f16_bits_rne((s01 + s23) + (s45 + s67));
            }
        }
        _ => {
            let dst = out.add(offset);
            for i in 0..len {
                let mut acc = 0.0f32;
                for &p in inputs {
                    acc += f16_bits_to_f32_exact(*p.add(offset + i));
                }
                *dst.add(i) = f32_to_f16_bits_rne(acc);
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[allow(unused_unsafe)]
pub(super) unsafe fn reduce_f16_balanced_avx512f(
    inputs: &[*const u16],
    out: *mut u16,
    offset: usize,
    len: usize,
) {
    use std::arch::x86_64::{
        __m256i, _mm256_loadu_si256, _mm256_storeu_si256, _mm512_add_ps, _mm512_cvtph_ps,
        _mm512_cvtps_ph, _MM_FROUND_TO_NEAREST_INT,
    };
    let vec_len = len & !15usize;
    let tp = inputs.len();
    unsafe {
        match tp {
            2 => {
                let p0 = inputs[0].add(offset);
                let p1 = inputs[1].add(offset);
                let dst = out.add(offset);
                let mut i = 0usize;
                while i < vec_len {
                    let v0 = _mm512_cvtph_ps(_mm256_loadu_si256(p0.add(i) as *const __m256i));
                    let v1 = _mm512_cvtph_ps(_mm256_loadu_si256(p1.add(i) as *const __m256i));
                    let sum = _mm512_add_ps(v0, v1);
                    let res = _mm512_cvtps_ph(sum, _MM_FROUND_TO_NEAREST_INT);
                    _mm256_storeu_si256(dst.add(i) as *mut __m256i, res);
                    i += 16;
                }
            }
            4 => {
                let p0 = inputs[0].add(offset);
                let p1 = inputs[1].add(offset);
                let p2 = inputs[2].add(offset);
                let p3 = inputs[3].add(offset);
                let dst = out.add(offset);
                let mut i = 0usize;
                while i < vec_len {
                    let v0 = _mm512_cvtph_ps(_mm256_loadu_si256(p0.add(i) as *const __m256i));
                    let v1 = _mm512_cvtph_ps(_mm256_loadu_si256(p1.add(i) as *const __m256i));
                    let v2 = _mm512_cvtph_ps(_mm256_loadu_si256(p2.add(i) as *const __m256i));
                    let v3 = _mm512_cvtph_ps(_mm256_loadu_si256(p3.add(i) as *const __m256i));
                    let sum = _mm512_add_ps(_mm512_add_ps(v0, v1), _mm512_add_ps(v2, v3));
                    let res = _mm512_cvtps_ph(sum, _MM_FROUND_TO_NEAREST_INT);
                    _mm256_storeu_si256(dst.add(i) as *mut __m256i, res);
                    i += 16;
                }
            }
            8 => {
                let p0 = inputs[0].add(offset);
                let p1 = inputs[1].add(offset);
                let p2 = inputs[2].add(offset);
                let p3 = inputs[3].add(offset);
                let p4 = inputs[4].add(offset);
                let p5 = inputs[5].add(offset);
                let p6 = inputs[6].add(offset);
                let p7 = inputs[7].add(offset);
                let dst = out.add(offset);
                let mut i = 0usize;
                while i < vec_len {
                    let v0 = _mm512_cvtph_ps(_mm256_loadu_si256(p0.add(i) as *const __m256i));
                    let v1 = _mm512_cvtph_ps(_mm256_loadu_si256(p1.add(i) as *const __m256i));
                    let v2 = _mm512_cvtph_ps(_mm256_loadu_si256(p2.add(i) as *const __m256i));
                    let v3 = _mm512_cvtph_ps(_mm256_loadu_si256(p3.add(i) as *const __m256i));
                    let v4 = _mm512_cvtph_ps(_mm256_loadu_si256(p4.add(i) as *const __m256i));
                    let v5 = _mm512_cvtph_ps(_mm256_loadu_si256(p5.add(i) as *const __m256i));
                    let v6 = _mm512_cvtph_ps(_mm256_loadu_si256(p6.add(i) as *const __m256i));
                    let v7 = _mm512_cvtph_ps(_mm256_loadu_si256(p7.add(i) as *const __m256i));
                    let s03 = _mm512_add_ps(_mm512_add_ps(v0, v1), _mm512_add_ps(v2, v3));
                    let s47 = _mm512_add_ps(_mm512_add_ps(v4, v5), _mm512_add_ps(v6, v7));
                    let sum = _mm512_add_ps(s03, s47);
                    let res = _mm512_cvtps_ph(sum, _MM_FROUND_TO_NEAREST_INT);
                    _mm256_storeu_si256(dst.add(i) as *mut __m256i, res);
                    i += 16;
                }
            }
            _ => {
                reduce_f16_balanced_scalar(inputs, out, offset, len);
                return;
            }
        }
        if vec_len < len {
            reduce_f16_balanced_scalar(inputs, out, offset + vec_len, len - vec_len);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c")]
#[allow(unused_unsafe)]
pub(super) unsafe fn reduce_f16_balanced_avx2_f16c(
    inputs: &[*const u16],
    out: *mut u16,
    offset: usize,
    len: usize,
) {
    use std::arch::x86_64::{
        __m128i, _mm256_add_ps, _mm256_cvtph_ps, _mm256_cvtps_ph, _mm_loadu_si128,
        _mm_storeu_si128, _MM_FROUND_TO_NEAREST_INT,
    };
    let vec_len = len & !7usize;
    let tp = inputs.len();
    unsafe {
        match tp {
            2 => {
                let p0 = inputs[0].add(offset);
                let p1 = inputs[1].add(offset);
                let dst = out.add(offset);
                let mut i = 0usize;
                while i < vec_len {
                    let v0 = _mm256_cvtph_ps(_mm_loadu_si128(p0.add(i) as *const __m128i));
                    let v1 = _mm256_cvtph_ps(_mm_loadu_si128(p1.add(i) as *const __m128i));
                    let sum = _mm256_add_ps(v0, v1);
                    let res = _mm256_cvtps_ph(sum, _MM_FROUND_TO_NEAREST_INT);
                    _mm_storeu_si128(dst.add(i) as *mut __m128i, res);
                    i += 8;
                }
            }
            4 => {
                let p0 = inputs[0].add(offset);
                let p1 = inputs[1].add(offset);
                let p2 = inputs[2].add(offset);
                let p3 = inputs[3].add(offset);
                let dst = out.add(offset);
                let mut i = 0usize;
                while i < vec_len {
                    let v0 = _mm256_cvtph_ps(_mm_loadu_si128(p0.add(i) as *const __m128i));
                    let v1 = _mm256_cvtph_ps(_mm_loadu_si128(p1.add(i) as *const __m128i));
                    let v2 = _mm256_cvtph_ps(_mm_loadu_si128(p2.add(i) as *const __m128i));
                    let v3 = _mm256_cvtph_ps(_mm_loadu_si128(p3.add(i) as *const __m128i));
                    let sum = _mm256_add_ps(_mm256_add_ps(v0, v1), _mm256_add_ps(v2, v3));
                    let res = _mm256_cvtps_ph(sum, _MM_FROUND_TO_NEAREST_INT);
                    _mm_storeu_si128(dst.add(i) as *mut __m128i, res);
                    i += 8;
                }
            }
            8 => {
                let p0 = inputs[0].add(offset);
                let p1 = inputs[1].add(offset);
                let p2 = inputs[2].add(offset);
                let p3 = inputs[3].add(offset);
                let p4 = inputs[4].add(offset);
                let p5 = inputs[5].add(offset);
                let p6 = inputs[6].add(offset);
                let p7 = inputs[7].add(offset);
                let dst = out.add(offset);
                let mut i = 0usize;
                while i < vec_len {
                    let v0 = _mm256_cvtph_ps(_mm_loadu_si128(p0.add(i) as *const __m128i));
                    let v1 = _mm256_cvtph_ps(_mm_loadu_si128(p1.add(i) as *const __m128i));
                    let v2 = _mm256_cvtph_ps(_mm_loadu_si128(p2.add(i) as *const __m128i));
                    let v3 = _mm256_cvtph_ps(_mm_loadu_si128(p3.add(i) as *const __m128i));
                    let v4 = _mm256_cvtph_ps(_mm_loadu_si128(p4.add(i) as *const __m128i));
                    let v5 = _mm256_cvtph_ps(_mm_loadu_si128(p5.add(i) as *const __m128i));
                    let v6 = _mm256_cvtph_ps(_mm_loadu_si128(p6.add(i) as *const __m128i));
                    let v7 = _mm256_cvtph_ps(_mm_loadu_si128(p7.add(i) as *const __m128i));
                    let s03 = _mm256_add_ps(_mm256_add_ps(v0, v1), _mm256_add_ps(v2, v3));
                    let s47 = _mm256_add_ps(_mm256_add_ps(v4, v5), _mm256_add_ps(v6, v7));
                    let sum = _mm256_add_ps(s03, s47);
                    let res = _mm256_cvtps_ph(sum, _MM_FROUND_TO_NEAREST_INT);
                    _mm_storeu_si128(dst.add(i) as *mut __m128i, res);
                    i += 8;
                }
            }
            _ => {
                reduce_f16_balanced_scalar(inputs, out, offset, len);
                return;
            }
        }
        if vec_len < len {
            reduce_f16_balanced_scalar(inputs, out, offset + vec_len, len - vec_len);
        }
    }
}

#[inline]
pub(super) unsafe fn dispatch_reduce_f16_balanced(
    inputs: &[*const u16],
    out: *mut u16,
    offset: usize,
    len: usize,
) {
    if len == 0 {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx512f") {
            reduce_f16_balanced_avx512f(inputs, out, offset, len);
            return;
        }
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("f16c") {
            reduce_f16_balanced_avx2_f16c(inputs, out, offset, len);
            return;
        }
    }
    reduce_f16_balanced_scalar(inputs, out, offset, len);
}

#[inline]
pub(super) unsafe fn weighted_sum_f32_scalar(
    srcs: &[*const f32],
    weights: &[f32],
    dst: *mut f32,
    len: usize,
) {
    let n = srcs.len();
    match n {
        2 => {
            let p0 = srcs[0];
            let p1 = srcs[1];
            let w0 = weights[0];
            let w1 = weights[1];
            for i in 0..len {
                *dst.add(i) = (*p0.add(i)) * w0 + (*p1.add(i)) * w1;
            }
        }
        4 => {
            let p0 = srcs[0];
            let p1 = srcs[1];
            let p2 = srcs[2];
            let p3 = srcs[3];
            let (w0, w1, w2, w3) = (weights[0], weights[1], weights[2], weights[3]);
            for i in 0..len {
                let s01 = (*p0.add(i)) * w0 + (*p1.add(i)) * w1;
                let s23 = (*p2.add(i)) * w2 + (*p3.add(i)) * w3;
                *dst.add(i) = s01 + s23;
            }
        }
        _ => {
            for i in 0..len {
                let mut acc = 0.0f32;
                for r in 0..n {
                    acc += (*srcs[r].add(i)) * weights[r];
                }
                *dst.add(i) = acc;
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[allow(unused_unsafe)]
pub(super) unsafe fn weighted_sum_f32_avx512f(
    srcs: &[*const f32],
    weights: &[f32],
    dst: *mut f32,
    len: usize,
) {
    use std::arch::x86_64::{
        _mm512_add_ps, _mm512_fmadd_ps, _mm512_loadu_ps, _mm512_mul_ps, _mm512_set1_ps,
        _mm512_storeu_ps,
    };
    let vec_len = len & !15usize;
    unsafe {
        match srcs.len() {
            2 => {
                let p0 = srcs[0];
                let p1 = srcs[1];
                let vw0 = _mm512_set1_ps(weights[0]);
                let vw1 = _mm512_set1_ps(weights[1]);
                let mut i = 0usize;
                while i < vec_len {
                    let a0 = _mm512_mul_ps(_mm512_loadu_ps(p0.add(i)), vw0);
                    let res = _mm512_fmadd_ps(_mm512_loadu_ps(p1.add(i)), vw1, a0);
                    _mm512_storeu_ps(dst.add(i), res);
                    i += 16;
                }
            }
            4 => {
                let (p0, p1, p2, p3) = (srcs[0], srcs[1], srcs[2], srcs[3]);
                let vw0 = _mm512_set1_ps(weights[0]);
                let vw1 = _mm512_set1_ps(weights[1]);
                let vw2 = _mm512_set1_ps(weights[2]);
                let vw3 = _mm512_set1_ps(weights[3]);
                let mut i = 0usize;
                while i < vec_len {
                    let s01 = _mm512_fmadd_ps(
                        _mm512_loadu_ps(p1.add(i)),
                        vw1,
                        _mm512_mul_ps(_mm512_loadu_ps(p0.add(i)), vw0),
                    );
                    let s23 = _mm512_fmadd_ps(
                        _mm512_loadu_ps(p3.add(i)),
                        vw3,
                        _mm512_mul_ps(_mm512_loadu_ps(p2.add(i)), vw2),
                    );
                    _mm512_storeu_ps(dst.add(i), _mm512_add_ps(s01, s23));
                    i += 16;
                }
            }
            _ => {
                weighted_sum_f32_scalar(srcs, weights, dst, len);
                return;
            }
        }
        if vec_len < len {
            let mut tail_srcs = [std::ptr::null::<f32>(); MAX_P2P_PEERS];
            for (r, &p) in srcs.iter().enumerate() {
                tail_srcs[r] = p.add(vec_len);
            }
            weighted_sum_f32_scalar(&tail_srcs[..srcs.len()], weights, dst.add(vec_len), len - vec_len);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(unused_unsafe)]
pub(super) unsafe fn weighted_sum_f32_avx2_fma(
    srcs: &[*const f32],
    weights: &[f32],
    dst: *mut f32,
    len: usize,
) {
    use std::arch::x86_64::{
        _mm256_add_ps, _mm256_fmadd_ps, _mm256_loadu_ps, _mm256_mul_ps, _mm256_set1_ps,
        _mm256_storeu_ps,
    };
    let vec_len = len & !7usize;
    unsafe {
        match srcs.len() {
            2 => {
                let p0 = srcs[0];
                let p1 = srcs[1];
                let vw0 = _mm256_set1_ps(weights[0]);
                let vw1 = _mm256_set1_ps(weights[1]);
                let mut i = 0usize;
                while i < vec_len {
                    let a0 = _mm256_mul_ps(_mm256_loadu_ps(p0.add(i)), vw0);
                    let res = _mm256_fmadd_ps(_mm256_loadu_ps(p1.add(i)), vw1, a0);
                    _mm256_storeu_ps(dst.add(i), res);
                    i += 8;
                }
            }
            4 => {
                let (p0, p1, p2, p3) = (srcs[0], srcs[1], srcs[2], srcs[3]);
                let vw0 = _mm256_set1_ps(weights[0]);
                let vw1 = _mm256_set1_ps(weights[1]);
                let vw2 = _mm256_set1_ps(weights[2]);
                let vw3 = _mm256_set1_ps(weights[3]);
                let mut i = 0usize;
                while i < vec_len {
                    let s01 = _mm256_fmadd_ps(
                        _mm256_loadu_ps(p1.add(i)),
                        vw1,
                        _mm256_mul_ps(_mm256_loadu_ps(p0.add(i)), vw0),
                    );
                    let s23 = _mm256_fmadd_ps(
                        _mm256_loadu_ps(p3.add(i)),
                        vw3,
                        _mm256_mul_ps(_mm256_loadu_ps(p2.add(i)), vw2),
                    );
                    _mm256_storeu_ps(dst.add(i), _mm256_add_ps(s01, s23));
                    i += 8;
                }
            }
            _ => {
                weighted_sum_f32_scalar(srcs, weights, dst, len);
                return;
            }
        }
        if vec_len < len {
            let mut tail_srcs = [std::ptr::null::<f32>(); MAX_P2P_PEERS];
            for (r, &p) in srcs.iter().enumerate() {
                tail_srcs[r] = p.add(vec_len);
            }
            weighted_sum_f32_scalar(&tail_srcs[..srcs.len()], weights, dst.add(vec_len), len - vec_len);
        }
    }
}

#[inline]
pub(super) unsafe fn dispatch_weighted_sum_f32(
    srcs: &[*const f32],
    weights: &[f32],
    dst: *mut f32,
    len: usize,
) {
    if len == 0 {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx512f") {
            weighted_sum_f32_avx512f(srcs, weights, dst, len);
            return;
        }
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            weighted_sum_f32_avx2_fma(srcs, weights, dst, len);
            return;
        }
    }
    weighted_sum_f32_scalar(srcs, weights, dst, len);
}

/// Channel identifier for [`CoarseSp4CommTicket`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CoarseCommChannel {
    ReduceScatter,
    AllGather,
}

pub(super) struct CoarseTicketState {
    /// 0 = pending, 1 = H2D queued & `ev_done[slot]` recorded, 2 = failed (error in `err`).
    pub(super) done: AtomicU8,
    pub(super) err: Mutex<Option<String>>,
}

impl CoarseTicketState {
    pub(super) fn new() -> Self {
        Self {
            done: AtomicU8::new(0),
            err: Mutex::new(None),
        }
    }

    #[inline]
    pub(super) fn is_done(&self) -> bool {
        self.done.load(Ordering::Acquire) != 0
    }

    pub(super) fn finish_ok(&self, shared: &CoarseWorkerShared, epoch: u64) {
        let guard = shared.mu.lock().unwrap_or_else(|e| e.into_inner());
        self.done.store(1, Ordering::Release);
        let prev = shared.queued_epoch.load(Ordering::Relaxed);
        if epoch > prev {
            shared.queued_epoch.store(epoch, Ordering::Release);
        }
        shared.cv.notify_all();
        drop(guard);
    }

    pub(super) fn finish_err(&self, shared: &CoarseWorkerShared, epoch: u64, msg: String) {
        *self.err.lock() = Some(msg);
        let guard = shared.mu.lock().unwrap_or_else(|e| e.into_inner());
        self.done.store(2, Ordering::Release);
        let prev = shared.queued_epoch.load(Ordering::Relaxed);
        if epoch > prev {
            shared.queued_epoch.store(epoch, Ordering::Release);
        }
        shared.cv.notify_all();
        drop(guard);
    }

    pub(super) fn wait_queued(&self, shared: &CoarseWorkerShared) -> Result<()> {
        let mut status = self.done.load(Ordering::Acquire);
        if status == 0 {
            for _ in 0..FAST_WORKER_HANDOFF_SPINS {
                std::hint::spin_loop();
                status = self.done.load(Ordering::Acquire);
                if status != 0 {
                    break;
                }
            }
        }
        if status == 0 {
            let mut guard = shared.mu.lock().unwrap_or_else(|e| e.into_inner());
            loop {
                status = self.done.load(Ordering::Acquire);
                if status != 0 {
                    break;
                }
                guard = shared.cv.wait(guard).unwrap_or_else(|e| e.into_inner());
            }
        }
        if status == 2 {
            let msg = self
                .err
                .lock()
                .clone()
                .unwrap_or_else(|| "CoarseSp4CommWorker failed".to_string());
            return Err(Sm75Error::Cuda { code: -1, msg });
        }
        Ok(())
    }
}

pub(super) struct CoarseJob {
    pub(super) channel: CoarseCommChannel,
    pub(super) rank: usize,
    pub(super) out_ptr: usize,
    pub(super) shard_elems: usize,
    pub(super) epoch: u64,
    pub(super) ticket: Arc<CoarseTicketState>,
    pub(super) owner: Weak<HostPinnedAllReduceState>,
}

pub(super) struct CoarseWorkerQueue {
    pub(super) jobs: VecDeque<CoarseJob>,
    pub(super) shutdown: bool,
}

pub(super) struct CoarseWorkerShared {
    pub(super) mu: StdMutex<CoarseWorkerQueue>,
    pub(super) cv: Condvar,
    pub(super) has_work: AtomicBool,
    pub(super) shutdown_flag: AtomicBool,
    pub(super) queued_epoch: AtomicU64,
    pub(super) slot_submitted_epoch: [AtomicU64; HOST_PINNED_AR_SLOTS],
}

impl CoarseWorkerShared {
    pub(super) fn new() -> Self {
        Self {
            mu: StdMutex::new(CoarseWorkerQueue {
                jobs: VecDeque::new(),
                shutdown: false,
            }),
            cv: Condvar::new(),
            has_work: AtomicBool::new(false),
            shutdown_flag: AtomicBool::new(false),
            queued_epoch: AtomicU64::new(0),
            slot_submitted_epoch: std::array::from_fn(|_| AtomicU64::new(0)),
        }
    }

    pub(super) fn wait_for_queued_epoch(&self, target_epoch: u64) {
        if target_epoch == 0 || self.queued_epoch.load(Ordering::Acquire) >= target_epoch {
            return;
        }
        for _ in 0..FAST_WORKER_HANDOFF_SPINS {
            std::hint::spin_loop();
            if self.queued_epoch.load(Ordering::Acquire) >= target_epoch {
                return;
            }
        }
        let mut guard = self.mu.lock().unwrap_or_else(|e| e.into_inner());
        while self.queued_epoch.load(Ordering::Acquire) < target_epoch && !guard.shutdown {
            guard = self.cv.wait(guard).unwrap_or_else(|e| e.into_inner());
        }
    }
}

/// Per-rank non-blocking host comm helper thread executing coarse-shard RS or AG barrier +
/// SIMD FP32 reduction + single contiguous H2D off the GPU worker thread.
///
/// Separate workers for RS and AG eliminate cross-channel barrier deadlocks and allow
/// full-duplex D2H(RS) + H2D(AG) overlap on PCIe Gen3 x8 non-switch hosts.
pub(super) struct CoarseSp4CommWorker {
    pub(super) shared: Arc<CoarseWorkerShared>,
    pub(super) handle: Option<JoinHandle<()>>,
}

impl CoarseSp4CommWorker {
    pub(super) fn spawn(
        channel: CoarseCommChannel,
        rank: usize,
        device_id: i32,
        is_real_cuda: bool,
    ) -> Result<Self> {
        let shared = Arc::new(CoarseWorkerShared::new());
        let shared_bg = Arc::clone(&shared);
        let ch_name = match channel {
            CoarseCommChannel::ReduceScatter => "rs",
            CoarseCommChannel::AllGather => "ag",
        };
        let handle = thread::Builder::new()
            .name(format!("sm75-sp4-{ch_name}-r{rank}"))
            .spawn(move || {
                let init_err = if is_real_cuda {
                    match standalone_cudart() {
                        Some(rt) => {
                            let rc = unsafe { (rt.set_device)(device_id) };
                            if rc != CUDA_SUCCESS {
                                Some(format!(
                                    "cudaSetDevice({device_id}) failed in {ch_name} worker r{rank}: rc={rc}"
                                ))
                            } else {
                                None
                            }
                        }
                        None => Some(format!(
                            "libcudart.so unavailable in {ch_name} worker r{rank}"
                        )),
                    }
                } else {
                    None
                };

                loop {
                    let job = {
                        // Active prefill fast path: spin briefly (<1 us handoff) before sleeping on Condvar (0% idle CPU).
                        if !shared_bg.has_work.load(Ordering::Acquire)
                            && !shared_bg.shutdown_flag.load(Ordering::Acquire)
                        {
                            for _ in 0..FAST_WORKER_HANDOFF_SPINS {
                                if shared_bg.has_work.load(Ordering::Acquire)
                                    || shared_bg.shutdown_flag.load(Ordering::Acquire)
                                {
                                    break;
                                }
                                std::hint::spin_loop();
                            }
                        }
                        let mut guard = shared_bg.mu.lock().unwrap_or_else(|e| e.into_inner());
                        loop {
                            if let Some(j) = guard.jobs.pop_front() {
                                if guard.jobs.is_empty() && !guard.shutdown {
                                    shared_bg.has_work.store(false, Ordering::Release);
                                }
                                break Some(j);
                            }
                            if guard.shutdown {
                                break None;
                            }
                            shared_bg.has_work.store(false, Ordering::Release);
                            guard = shared_bg.cv.wait(guard).unwrap_or_else(|e| e.into_inner());
                        }
                    };
                    let Some(job) = job else {
                        break;
                    };
                    if let Some(ref msg) = init_err {
                        job.ticket.finish_err(&shared_bg, job.epoch, msg.clone());
                        continue;
                    }
                    let Some(state) = job.owner.upgrade() else {
                        job.ticket.finish_err(
                            &shared_bg,
                            job.epoch,
                            "HostPinnedAllReduceState dropped before coarse job executed"
                                .to_string(),
                        );
                        continue;
                    };
                    let res = unsafe {
                        match job.channel {
                            CoarseCommChannel::ReduceScatter => state
                                .finish_reduce_scatter_coarse_h2d_impl(
                                    job.rank,
                                    job.out_ptr as *mut c_void,
                                    job.shard_elems,
                                    job.epoch,
                                    None,
                                ),
                            CoarseCommChannel::AllGather => state
                                .finish_allgather_coarse_h2d_impl(
                                    job.rank,
                                    job.out_ptr as *mut c_void,
                                    job.shard_elems,
                                    job.epoch,
                                    None,
                                ),
                        }
                    };
                    match res {
                        Ok(()) => job.ticket.finish_ok(&shared_bg, job.epoch),
                        Err(err) => job
                            .ticket
                            .finish_err(&shared_bg, job.epoch, err.to_string()),
                    }
                }
            })
            .map_err(|e| Sm75Error::Cuda {
                code: -1,
                msg: format!("failed to spawn CoarseSp4CommWorker({ch_name}, r{rank}): {e}"),
            })?;
        Ok(Self {
            shared,
            handle: Some(handle),
        })
    }

    pub(super) fn shutdown(&mut self) {
        let pending = {
            let mut guard = self.shared.mu.lock().unwrap_or_else(|e| e.into_inner());
            guard.shutdown = true;
            self.shared.shutdown_flag.store(true, Ordering::Release);
            self.shared.has_work.store(true, Ordering::Release);
            let drained: Vec<CoarseJob> = guard.jobs.drain(..).collect();
            self.shared.cv.notify_all();
            drained
        };
        for job in pending {
            job.ticket.finish_err(
                &self.shared,
                job.epoch,
                "CoarseSp4CommWorker shut down before job executed".to_string(),
            );
        }
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

impl Drop for CoarseSp4CommWorker {
    fn drop(&mut self) {
        self.shutdown();
    }
}

/// Async ticket returned by [`HostPinnedAllReduceState::submit_reduce_scatter_coarse`] and
/// [`HostPinnedAllReduceState::submit_allgather_coarse`]. Pass to
/// [`HostPinnedAllReduceState::wait_coarse_ticket`] on the consuming stream before reading
/// the output tensor so the GPU synchronizes solely via `cudaStreamWaitEvent(ev_done[slot])`.
pub struct CoarseSp4CommTicket {
    pub(super) channel: CoarseCommChannel,
    pub(super) rank: usize,
    pub(super) epoch: u64,
    pub(super) slot: usize,
    pub(super) async_state: Option<(Arc<CoarseWorkerShared>, Arc<CoarseTicketState>)>,
}

impl CoarseSp4CommTicket {
    #[inline]
    pub fn channel(&self) -> CoarseCommChannel {
        self.channel
    }

    #[inline]
    pub fn rank(&self) -> usize {
        self.rank
    }

    #[inline]
    pub fn epoch(&self) -> u64 {
        self.epoch
    }

    #[inline]
    pub fn slot(&self) -> usize {
        self.slot
    }

    /// Returns `true` if the operation already executed and fenced synchronously on submission
    /// (e.g. `SM75_HOST_COMM_ASYNC=0` or zero-length tensor).
    #[inline]
    pub fn is_sync_completed(&self) -> bool {
        self.async_state.is_none()
    }

    /// Returns `true` once the helper thread has queued H2D and recorded `ev_done[slot]`.
    #[inline]
    pub fn is_ready(&self) -> bool {
        match &self.async_state {
            None => true,
            Some((_, ticket)) => ticket.is_done(),
        }
    }
}

