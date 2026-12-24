//! Host page-locked (`cudaHostAlloc`) staging buffers and double-buffered `PinnedRing`
//! for async H2D weight DMA and CPU KV offload.

use crate::runtime::{AlignedHostAlloc, CudaBackend, CudaEvent, CudaRuntime, CudaStream, HOST_BUFFER_ALIGNMENT};
use libc::c_void;
use sm75_core::{Result, Sm75Error};
use std::sync::Arc;

/// Single RAII host pinned buffer (`cudaHostAlloc` on RealCuda, 256 B aligned host buffer on MockCpu).
pub struct PinnedBuffer {
    runtime: Arc<CudaRuntime>,
    real_ptr: *mut c_void,
    mock_buf: Option<AlignedHostAlloc>,
    len: usize,
}

// SAFETY: Host pinned allocation owned exclusively by this struct.
unsafe impl Send for PinnedBuffer {}
unsafe impl Sync for PinnedBuffer {}

impl std::fmt::Debug for PinnedBuffer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PinnedBuffer")
            .field("len", &self.len)
            .field("is_cuda_pinned", &self.is_cuda_pinned())
            .finish()
    }
}

impl PinnedBuffer {
    pub fn new(runtime: Arc<CudaRuntime>, len: usize) -> Result<Self> {
        if runtime.backend() == CudaBackend::RealCuda {
            let real_ptr = runtime.host_alloc_raw(len)?;
            if len > 0 && !real_ptr.is_null() {
                // SAFETY: Newly allocated `len` bytes of pinned host memory.
                unsafe { std::ptr::write_bytes(real_ptr as *mut u8, 0, len) };
            }
            Ok(Self {
                runtime,
                real_ptr,
                mock_buf: None,
                len,
            })
        } else {
            let buf = AlignedHostAlloc::new_zeroed(len, HOST_BUFFER_ALIGNMENT)?;
            Ok(Self {
                runtime,
                real_ptr: std::ptr::null_mut(),
                mock_buf: Some(buf),
                len,
            })
        }
    }

    #[inline]
    pub fn is_cuda_pinned(&self) -> bool {
        self.mock_buf.is_none() && (self.len == 0 || !self.real_ptr.is_null())
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub fn as_ptr(&self) -> *const c_void {
        match self.mock_buf.as_ref() {
            Some(b) => b.as_ptr() as *const c_void,
            None => self.real_ptr as *const c_void,
        }
    }

    #[inline]
    pub fn as_mut_ptr(&mut self) -> *mut c_void {
        match self.mock_buf.as_mut() {
            Some(b) => b.as_mut_ptr() as *mut c_void,
            None => self.real_ptr,
        }
    }

    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        if self.len == 0 {
            &[]
        } else {
            match self.mock_buf.as_ref() {
                Some(b) => b.as_slice(),
                // SAFETY: Valid host pinned memory of `self.len` bytes.
                None => unsafe { std::slice::from_raw_parts(self.real_ptr as *const u8, self.len) },
            }
        }
    }

    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        if self.len == 0 {
            &mut []
        } else {
            match self.mock_buf.as_mut() {
                Some(b) => b.as_mut_slice(),
                // SAFETY: Exclusively borrowed valid host pinned memory of `self.len` bytes.
                None => unsafe {
                    std::slice::from_raw_parts_mut(self.real_ptr as *mut u8, self.len)
                },
            }
        }
    }
}

impl Drop for PinnedBuffer {
    fn drop(&mut self) {
        if !self.real_ptr.is_null() {
            self.runtime.free_host_raw(self.real_ptr);
        }
    }
}

struct RingSlot {
    buf: PinnedBuffer,
    done_event: CudaEvent,
    in_flight: bool,
}

/// Multi-slot (default double-buffered) pinned host staging ring with per-slot CUDA events.
pub struct PinnedRing {
    slots: Vec<RingSlot>,
    slot_bytes: usize,
    cursor: usize,
    submitted_transfers: u64,
}

impl std::fmt::Debug for PinnedRing {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PinnedRing")
            .field("num_slots", &self.slots.len())
            .field("slot_bytes", &self.slot_bytes)
            .field("cursor", &self.cursor)
            .field("submitted_transfers", &self.submitted_transfers)
            .finish()
    }
}

impl PinnedRing {
    /// Allocate a pinned ring with `num_slots` (typically 2 for double-buffering) of `slot_bytes` each.
    pub fn new(runtime: &Arc<CudaRuntime>, num_slots: usize, slot_bytes: usize) -> Result<Self> {
        if num_slots == 0 {
            return Err(Sm75Error::InvalidConfig(
                "PinnedRing requires num_slots >= 1".to_string(),
            ));
        }
        if slot_bytes == 0 {
            return Err(Sm75Error::InvalidConfig(
                "PinnedRing requires slot_bytes > 0".to_string(),
            ));
        }
        let mut slots = Vec::with_capacity(num_slots);
        for _ in 0..num_slots {
            slots.push(RingSlot {
                buf: PinnedBuffer::new(Arc::clone(runtime), slot_bytes)?,
                done_event: runtime.create_event()?,
                in_flight: false,
            });
        }
        Ok(Self {
            slots,
            slot_bytes,
            cursor: 0,
            submitted_transfers: 0,
        })
    }

    /// Convenience constructor for standard double-buffered staging ring (`num_slots = 2`).
    pub fn double_buffered(runtime: &Arc<CudaRuntime>, slot_bytes: usize) -> Result<Self> {
        Self::new(runtime, 2, slot_bytes)
    }

    pub fn num_slots(&self) -> usize {
        self.slots.len()
    }

    pub fn slot_bytes(&self) -> usize {
        self.slot_bytes
    }

    pub fn total_bytes(&self) -> usize {
        self.slots.len() * self.slot_bytes
    }

    pub fn submitted_transfers(&self) -> u64 {
        self.submitted_transfers
    }

    /// Acquire the next ring slot index, synchronizing ONLY that slot's prior DMA event if in-flight.
    pub fn acquire_next_slot(&mut self) -> Result<usize> {
        let idx = self.cursor;
        self.cursor = (self.cursor + 1) % self.slots.len();
        self.wait_slot(idx)?;
        Ok(idx)
    }

    /// Wait for a specific slot's outstanding DMA transfer to finish before reusing it.
    pub fn wait_slot(&mut self, slot_idx: usize) -> Result<()> {
        let slot = self.slots.get_mut(slot_idx).ok_or_else(|| {
            Sm75Error::InvalidConfig(format!("PinnedRing invalid slot index {slot_idx}"))
        })?;
        if slot.in_flight {
            slot.done_event.synchronize()?;
            slot.in_flight = false;
        }
        Ok(())
    }

    /// Wait for ALL in-flight slots to finish.
    pub fn wait_all(&mut self) -> Result<()> {
        for slot in &mut self.slots {
            if slot.in_flight {
                slot.done_event.synchronize()?;
                slot.in_flight = false;
            }
        }
        Ok(())
    }

    pub fn slot_slice(&self, slot_idx: usize) -> Result<&[u8]> {
        self.slots
            .get(slot_idx)
            .map(|s| s.buf.as_slice())
            .ok_or_else(|| {
                Sm75Error::InvalidConfig(format!("PinnedRing invalid slot index {slot_idx}"))
            })
    }

    pub fn slot_mut_slice(&mut self, slot_idx: usize) -> Result<&mut [u8]> {
        self.slots
            .get_mut(slot_idx)
            .map(|s| s.buf.as_mut_slice())
            .ok_or_else(|| {
                Sm75Error::InvalidConfig(format!("PinnedRing invalid slot index {slot_idx}"))
            })
    }

    /// Stage `src` into the next free slot, issue async H2D DMA to `dst_dev`, and record slot event.
    ///
    /// # Safety
    /// `dst_dev` must point to at least `src.len()` writable device bytes.
    pub unsafe fn stage_and_copy_h2d_async(
        &mut self,
        runtime: &CudaRuntime,
        dst_dev: *mut c_void,
        src: &[u8],
        stream: &CudaStream,
    ) -> Result<usize> {
        if src.len() > self.slot_bytes {
            return Err(Sm75Error::InvalidConfig(format!(
                "PinnedRing chunk {} B exceeds slot_bytes {} B",
                src.len(),
                self.slot_bytes
            )));
        }
        let idx = self.acquire_next_slot()?;
        let slot = &mut self.slots[idx];
        slot.buf.as_mut_slice()[..src.len()].copy_from_slice(src);
        runtime.memcpy_h2d_async(dst_dev, &slot.buf.as_slice()[..src.len()], stream)?;
        slot.done_event.record(stream)?;
        slot.in_flight = true;
        self.submitted_transfers += 1;
        Ok(idx)
    }

    /// Mark a manually filled/transferred slot as in-flight on `stream`.
    pub fn mark_submitted(&mut self, slot_idx: usize, stream: &CudaStream) -> Result<()> {
        let slot = self.slots.get_mut(slot_idx).ok_or_else(|| {
            Sm75Error::InvalidConfig(format!("PinnedRing invalid slot index {slot_idx}"))
        })?;
        slot.done_event.record(stream)?;
        slot.in_flight = true;
        self.submitted_transfers += 1;
        Ok(())
    }
}
