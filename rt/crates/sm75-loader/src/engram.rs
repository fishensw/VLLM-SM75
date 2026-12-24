//! Single-copy host-shared `Arc<PinnedEngramTable>` for Qwen4's 19.1 GiB PLE/Engram
//! embedding table (shared across all N GPU worker threads in 1 process; zero duplicate RAM,
//! zero `/dev/shm`!).

use crate::safetensors::{SafeDType, SafetensorsRepo};
use sm75_core::{Result, Sm75Error};
use sm75_cuda::{CudaRuntime, PinnedBuffer};
use std::ffi::c_void;
use std::sync::Arc;

/// Immutable host-pinned embedding table shared across all GPU worker threads via `Arc`.
pub struct PinnedEngramTable {
    buffer: PinnedBuffer,
    num_rows: usize,
    embed_dim: usize,
    dtype: SafeDType,
    row_stride_bytes: usize,
}

impl std::fmt::Debug for PinnedEngramTable {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PinnedEngramTable")
            .field("num_rows", &self.num_rows)
            .field("embed_dim", &self.embed_dim)
            .field("dtype", &self.dtype)
            .field("total_bytes", &self.total_bytes())
            .field("is_cuda_pinned", &self.is_cuda_pinned())
            .finish()
    }
}

impl PinnedEngramTable {
    /// Allocate a zero-initialized single-copy host-pinned Engram/PLE table.
    pub fn allocate(
        runtime: &Arc<CudaRuntime>,
        num_rows: usize,
        embed_dim: usize,
        dtype: SafeDType,
    ) -> Result<Arc<Self>> {
        let row_stride_bytes = embed_dim
            .checked_mul(dtype.element_bytes())
            .ok_or_else(|| Sm75Error::Loader("PinnedEngramTable row stride overflow".to_string()))?;
        let total_bytes = num_rows
            .checked_mul(row_stride_bytes)
            .ok_or_else(|| Sm75Error::Loader("PinnedEngramTable total size overflow".to_string()))?;
        let buffer = runtime.alloc_pinned(total_bytes)?;
        Ok(Arc::new(Self {
            buffer,
            num_rows,
            embed_dim,
            dtype,
            row_stride_bytes,
        }))
    }

    /// Create a single-copy host-pinned table initialized from raw contiguous row-major bytes.
    pub fn from_bytes(
        runtime: &Arc<CudaRuntime>,
        num_rows: usize,
        embed_dim: usize,
        dtype: SafeDType,
        data: &[u8],
    ) -> Result<Arc<Self>> {
        let row_stride_bytes = embed_dim
            .checked_mul(dtype.element_bytes())
            .ok_or_else(|| Sm75Error::Loader("PinnedEngramTable row stride overflow".to_string()))?;
        let expected_bytes = num_rows
            .checked_mul(row_stride_bytes)
            .ok_or_else(|| Sm75Error::Loader("PinnedEngramTable total size overflow".to_string()))?;
        if data.len() != expected_bytes {
            return Err(Sm75Error::Loader(format!(
                "PinnedEngramTable data size mismatch: got {} B, expected {} B ({num_rows}x{embed_dim} {:?})",
                data.len(),
                expected_bytes,
                dtype
            )));
        }
        let mut buffer = runtime.alloc_pinned(expected_bytes)?;
        buffer.as_mut_slice().copy_from_slice(data);
        tracing::info!(
            num_rows,
            embed_dim,
            total_mib = expected_bytes as f64 / (1024.0 * 1024.0),
            cuda_pinned = buffer.is_cuda_pinned(),
            "loaded single-copy PinnedEngramTable (zero /dev/shm)"
        );
        Ok(Arc::new(Self {
            buffer,
            num_rows,
            embed_dim,
            dtype,
            row_stride_bytes,
        }))
    }

    /// Load a 2D PLE/Engram tensor directly from a `SafetensorsRepo` into a single host-pinned copy.
    pub fn load_from_repo(
        runtime: &Arc<CudaRuntime>,
        repo: &SafetensorsRepo,
        tensor_name: &str,
    ) -> Result<Arc<Self>> {
        let view = repo.tensor_view(tensor_name)?;
        if view.shape().len() != 2 {
            return Err(Sm75Error::Loader(format!(
                "PinnedEngramTable tensor '{tensor_name}' must be 2D, got shape {:?}",
                view.shape()
            )));
        }
        Self::from_bytes(
            runtime,
            view.shape()[0],
            view.shape()[1],
            view.dtype(),
            view.as_bytes(),
        )
    }

    #[inline]
    pub fn raw_ptr(&self) -> *const c_void {
        self.buffer.as_ptr()
    }

    #[inline]
    pub fn raw_addr(&self) -> usize {
        self.buffer.as_ptr() as usize
    }

    #[inline]
    pub fn total_bytes(&self) -> usize {
        self.buffer.len()
    }

    #[inline]
    pub fn num_rows(&self) -> usize {
        self.num_rows
    }

    #[inline]
    pub fn embed_dim(&self) -> usize {
        self.embed_dim
    }

    #[inline]
    pub fn row_stride_bytes(&self) -> usize {
        self.row_stride_bytes
    }

    #[inline]
    pub fn dtype(&self) -> SafeDType {
        self.dtype
    }

    #[inline]
    pub fn is_cuda_pinned(&self) -> bool {
        self.buffer.is_cuda_pinned()
    }

    /// Zero-copy slice for a single token embedding row.
    #[inline]
    pub fn row_bytes(&self, token_id: u32) -> Option<&[u8]> {
        let row = token_id as usize;
        if row >= self.num_rows {
            return None;
        }
        let start = row * self.row_stride_bytes;
        Some(&self.buffer.as_slice()[start..start + self.row_stride_bytes])
    }

    /// Gather rows for `token_ids` into `dst` staging buffer (ready for async PCIe H2D DMA).
    pub fn gather_rows_into(&self, token_ids: &[u32], dst: &mut [u8]) -> Result<usize> {
        let required = token_ids.len() * self.row_stride_bytes;
        if dst.len() < required {
            return Err(Sm75Error::Loader(format!(
                "PinnedEngramTable gather dst too small ({} B < {required} B)",
                dst.len()
            )));
        }
        let src = self.buffer.as_slice();
        for (i, &tok) in token_ids.iter().enumerate() {
            let row = tok as usize;
            if row >= self.num_rows {
                return Err(Sm75Error::Loader(format!(
                    "PinnedEngramTable token_id={tok} out of range [0, {})",
                    self.num_rows
                )));
            }
            let s_off = row * self.row_stride_bytes;
            let d_off = i * self.row_stride_bytes;
            dst[d_off..d_off + self.row_stride_bytes]
                .copy_from_slice(&src[s_off..s_off + self.row_stride_bytes]);
        }
        Ok(required)
    }

    /// Convenience gather allocating a host staging `Vec<u8>`.
    pub fn gather_rows_to_vec(&self, token_ids: &[u32]) -> Result<Vec<u8>> {
        let mut out = vec![0u8; token_ids.len() * self.row_stride_bytes];
        self.gather_rows_into(token_ids, &mut out)?;
        Ok(out)
    }
}
