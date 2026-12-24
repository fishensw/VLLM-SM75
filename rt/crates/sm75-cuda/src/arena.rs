//! Pre-allocated single-block GPU workspace bump allocator (`StaticArena`).
//! Zero `cudaMalloc` on the inference hot path; 256-byte aligned slices; O(1) `reset()`.

use crate::runtime::{CudaRuntime, DeviceBuffer};
use libc::c_void;
use sm75_core::{Result, Sm75Error};
use std::sync::Arc;

pub const ARENA_ALIGNMENT: usize = 256;

#[inline]
pub const fn align_up(value: usize, align: usize) -> usize {
    let mask = align - 1;
    (value + mask) & !mask
}

/// Non-owning slice handle inside a `StaticArena`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ArenaSlice {
    ptr: *mut c_void,
    offset: usize,
    requested_bytes: usize,
    aligned_bytes: usize,
}

// SAFETY: GPU device pointers carry no Rust host aliasing obligations when managed per-stream.
unsafe impl Send for ArenaSlice {}
unsafe impl Sync for ArenaSlice {}

impl ArenaSlice {
    #[inline]
    pub fn as_ptr(&self) -> *const c_void {
        self.ptr as *const c_void
    }

    #[inline]
    pub fn as_mut_ptr(&self) -> *mut c_void {
        self.ptr
    }

    #[inline]
    pub fn device_addr(&self) -> u64 {
        self.ptr as usize as u64
    }

    #[inline]
    pub fn offset(&self) -> usize {
        self.offset
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.requested_bytes
    }

    #[inline]
    pub fn aligned_len(&self) -> usize {
        self.aligned_bytes
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.requested_bytes == 0
    }
}

/// Single-block pre-allocated GPU scratch arena with 256-byte alignment and O(1) reset.
pub struct StaticArena {
    backing: DeviceBuffer,
    capacity: usize,
    offset: usize,
    peak_used: usize,
    alloc_count: u64,
    reset_count: u64,
}

impl std::fmt::Debug for StaticArena {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StaticArena")
            .field("capacity", &self.capacity)
            .field("offset", &self.offset)
            .field("peak_used", &self.peak_used)
            .field("alloc_count", &self.alloc_count)
            .field("reset_count", &self.reset_count)
            .finish()
    }
}

impl StaticArena {
    /// Pre-allocate a single contiguous GPU block of `capacity_bytes` (rounded up to 256 B).
    pub fn new(runtime: &Arc<CudaRuntime>, capacity_bytes: usize) -> Result<Self> {
        let capacity = align_up(capacity_bytes.max(ARENA_ALIGNMENT), ARENA_ALIGNMENT);
        let backing = runtime.alloc_device(capacity)?;
        Ok(Self {
            backing,
            capacity,
            offset: 0,
            peak_used: 0,
            alloc_count: 0,
            reset_count: 0,
        })
    }

    /// Bump-allocate a 256-byte aligned slice from the pre-allocated arena. Never calls `cudaMalloc`.
    pub fn alloc(&mut self, bytes: usize) -> Result<ArenaSlice> {
        let aligned_bytes = if bytes == 0 {
            0
        } else {
            align_up(bytes, ARENA_ALIGNMENT)
        };
        let aligned_offset = align_up(self.offset, ARENA_ALIGNMENT);
        let new_offset = aligned_offset
            .checked_add(aligned_bytes)
            .ok_or_else(|| Sm75Error::Cuda {
                code: 2,
                msg: format!("StaticArena arithmetic overflow requesting {bytes} bytes"),
            })?;
        if new_offset > self.capacity {
            return Err(Sm75Error::Cuda {
                code: 2,
                msg: format!(
                    "StaticArena OOM: requested {bytes} B (aligned {aligned_bytes} B) at offset {aligned_offset}, capacity {} B",
                    self.capacity
                ),
            });
        }
        let base = self.backing.raw_mut_ptr() as *mut u8;
        // SAFETY: `aligned_offset <= self.capacity` within single contiguous backing buffer.
        let ptr = unsafe { base.add(aligned_offset) } as *mut c_void;
        self.offset = new_offset;
        if self.offset > self.peak_used {
            self.peak_used = self.offset;
        }
        self.alloc_count += 1;
        Ok(ArenaSlice {
            ptr,
            offset: aligned_offset,
            requested_bytes: bytes,
            aligned_bytes,
        })
    }

    /// Allocate space for `count` elements of type `T`, 256-byte aligned.
    pub fn alloc_typed<T>(&mut self, count: usize) -> Result<ArenaSlice> {
        let bytes = count
            .checked_mul(std::mem::size_of::<T>())
            .ok_or_else(|| Sm75Error::Cuda {
                code: 2,
                msg: format!("StaticArena typed size overflow for count={count}"),
            })?;
        self.alloc(bytes)
    }

    /// O(1) reset of the arena bump pointer for the next forward step.
    #[inline]
    pub fn reset(&mut self) {
        self.offset = 0;
        self.reset_count += 1;
    }

    /// Save current bump offset for scoped temporary allocations.
    #[inline]
    pub fn checkpoint(&self) -> usize {
        self.offset
    }

    /// Rewind bump offset back to an earlier checkpoint.
    #[inline]
    pub fn restore(&mut self, mark: usize) {
        if mark <= self.offset {
            self.offset = mark;
        }
    }

    #[inline]
    pub fn base_ptr(&self) -> *mut c_void {
        self.backing.raw_mut_ptr()
    }

    #[inline]
    pub fn capacity_bytes(&self) -> usize {
        self.capacity
    }

    #[inline]
    pub fn used_bytes(&self) -> usize {
        self.offset
    }

    #[inline]
    pub fn remaining_bytes(&self) -> usize {
        self.capacity.saturating_sub(self.offset)
    }

    #[inline]
    pub fn peak_used_bytes(&self) -> usize {
        self.peak_used
    }

    #[inline]
    pub fn alloc_count(&self) -> u64 {
        self.alloc_count
    }

    #[inline]
    pub fn reset_count(&self) -> u64 {
        self.reset_count
    }
}
