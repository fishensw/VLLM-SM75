use super::{CudaRuntime, CudaStream};
use crate::ffi::{NCCL_FLOAT16, NCCL_FLOAT32, NCCL_INT32, NCCL_SUCCESS, NCCL_SUM};
use crate::graph::assert_nccl_forbidden_during_capture;
use libc::c_void;
use sm75_core::{Result, Sm75Error};
use std::sync::Arc;

/// Dynamic NCCL communicator enforcing ZERO NCCL calls inside `ThreadLocalCudaGraph` captures!
pub struct NcclComm {
    pub(super) runtime: Arc<CudaRuntime>,
    pub(super) raw: *mut c_void,
    pub(super) rank: usize,
    pub(super) world_size: usize,
    pub(super) device_id: i32,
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
                return Err(Sm75Error::Cuda {
                    code: rc,
                    msg: format!("ncclAllReduce(FP16) failed with code {rc}"),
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
                return Err(Sm75Error::Cuda {
                    code: rc,
                    msg: format!("ncclAllReduce(FP32) failed with code {rc}"),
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
                return Err(Sm75Error::Cuda {
                    code: rc,
                    msg: format!("ncclAllGather(FP16) failed with code {rc}"),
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
                return Err(Sm75Error::Cuda {
                    code: rc,
                    msg: format!("ncclAllGather(INT32) failed with code {rc}"),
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
                return Err(Sm75Error::Cuda {
                    code: rc,
                    msg: format!("ncclReduceScatter(FP16) failed with code {rc}"),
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

