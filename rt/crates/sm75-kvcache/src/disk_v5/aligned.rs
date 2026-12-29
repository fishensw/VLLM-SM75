use super::{round_up_4k_usize, K_BLOCK};
use sm75_core::{Result, Sm75Error};

/* ========================================================================= */
/* 4 KiB-aligned buffer (`posix_memalign(4096)` on Unix)                     */
/* ========================================================================= */

/// Heap buffer guaranteed to be aligned to `K_BLOCK` (4096 bytes) for `O_DIRECT`.
pub struct AlignedBuf {
    ptr: *mut u8,
    len: usize,
    cap: usize,
}

// SAFETY: `AlignedBuf` uniquely owns its allocation and exposes no interior mutability.
unsafe impl Send for AlignedBuf {}
unsafe impl Sync for AlignedBuf {}

fn alloc_aligned_4k(cap: usize) -> Result<*mut u8> {
    let align = K_BLOCK as usize;
    #[cfg(unix)]
    {
        let mut raw: *mut libc::c_void = std::ptr::null_mut();
        // SAFETY: `align` is 4096 (power of two >= sizeof(void*)) and `cap > 0`.
        let rc = unsafe { libc::posix_memalign(&mut raw, align, cap) };
        if rc != 0 || raw.is_null() {
            return Err(Sm75Error::CapacityUnavailable(format!(
                "posix_memalign({align}, {cap}) failed (rc={rc})"
            )));
        }
        // Zero so newly exposed slices are always initialized valid bytes.
        // SAFETY: `raw` is a valid non-overlapping allocation of `cap` bytes.
        unsafe {
            std::ptr::write_bytes(raw as *mut u8, 0, cap);
        }
        Ok(raw as *mut u8)
    }
    #[cfg(not(unix))]
    {
        let layout = std::alloc::Layout::from_size_align(cap, align)
            .map_err(|e| Sm75Error::Internal(format!("aligned layout error: {e}")))?;
        // SAFETY: `cap > 0` and `align` is 4096.
        let raw = unsafe { std::alloc::alloc_zeroed(layout) };
        if raw.is_null() {
            return Err(Sm75Error::CapacityUnavailable(format!(
                "aligned allocation ({cap} bytes) failed"
            )));
        }
        Ok(raw)
    }
}

fn free_aligned_4k(ptr: *mut u8, cap: usize) {
    if ptr.is_null() || cap == 0 {
        return;
    }
    #[cfg(unix)]
    unsafe {
        libc::free(ptr as *mut libc::c_void);
    }
    #[cfg(not(unix))]
    unsafe {
        if let Ok(layout) = std::alloc::Layout::from_size_align(cap, K_BLOCK as usize) {
            std::alloc::dealloc(ptr, layout);
        }
    }
}

impl AlignedBuf {
    /// Allocate a zeroed 4 KiB-aligned buffer with logical length `len` and capacity rounded up to 4 KiB.
    pub fn new(len: usize) -> Result<Self> {
        let cap = round_up_4k_usize(len.max(K_BLOCK as usize))?;
        let ptr = alloc_aligned_4k(cap)?;
        Ok(Self { ptr, len, cap })
    }

    /// Ensure capacity is at least `min_bytes` rounded up to 4 KiB (reallocating only if needed).
    pub fn ensure(&mut self, min_bytes: usize) -> Result<()> {
        let want = round_up_4k_usize(min_bytes.max(K_BLOCK as usize))?;
        if want <= self.cap {
            return Ok(());
        }
        let next = alloc_aligned_4k(want)?;
        free_aligned_4k(self.ptr, self.cap);
        self.ptr = next;
        self.cap = want;
        self.len = self.len.min(self.cap);
        Ok(())
    }

    /// Allocate and copy `src` into a fresh 4 KiB-aligned buffer.
    pub fn from_slice(src: &[u8]) -> Result<Self> {
        let mut buf = Self::new(src.len())?;
        if !src.is_empty() {
            buf.as_mut_slice().copy_from_slice(src);
        }
        Ok(buf)
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn capacity(&self) -> usize {
        self.cap
    }

    pub fn set_len(&mut self, len: usize) -> Result<()> {
        if len > self.cap {
            return Err(Sm75Error::InvalidConfig(format!(
                "AlignedBuf::set_len({len}) exceeds capacity {}",
                self.cap
            )));
        }
        self.len = len;
        Ok(())
    }

    pub fn is_aligned_4k(&self) -> bool {
        (self.ptr as usize) % (K_BLOCK as usize) == 0
    }

    pub fn as_ptr(&self) -> *const u8 {
        self.ptr
    }

    pub fn as_mut_ptr(&mut self) -> *mut u8 {
        self.ptr
    }

    pub fn as_slice(&self) -> &[u8] {
        // SAFETY: `ptr` is valid and zero-initialized up to `cap >= len`.
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }

    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: `ptr` is uniquely owned and valid up to `cap >= len`.
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }

    pub fn as_full_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: `ptr` is uniquely owned and valid up to `cap`.
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.cap) }
    }
}

impl Drop for AlignedBuf {
    fn drop(&mut self) {
        free_aligned_4k(self.ptr, self.cap);
        self.ptr = std::ptr::null_mut();
        self.cap = 0;
        self.len = 0;
    }
}

