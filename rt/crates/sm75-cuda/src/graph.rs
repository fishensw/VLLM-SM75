//! Thread-local CUDA Graph capture & bucketed decode graph cache.
//!
//! Enforces two critical SM75 multi-GPU safety invariants:
//! 1. Always captures with `cudaStreamCaptureModeThreadLocal` (`2`), preventing multi-thread
//!    worker capture serialization deadlocks.
//! 2. Tracks active thread-local captures via a TLS counter and strictly REJECTS any NCCL
//!    collective invoked during capture (direct UVA P2P collectives must be used instead).

use crate::ffi::{CUDA_STREAM_CAPTURE_MODE_THREAD_LOCAL, CUDA_SUCCESS};
use crate::runtime::{cuda_check, CudaBackend, CudaRuntime, CudaStream};
use libc::c_void;
use sm75_core::{Result, Sm75Error};
use std::cell::Cell;
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

pub const DEFAULT_DECODE_BUCKETS: &[u32] = &[1, 2, 4, 8, 16, 32, 64];

thread_local! {
    static ACTIVE_THREAD_LOCAL_CAPTURES: Cell<u32> = const { Cell::new(0) };
}

static NCCL_CAPTURE_REJECTIONS: AtomicU64 = AtomicU64::new(0);

/// Returns `true` if the current thread is currently inside a `ThreadLocalCudaGraph` capture.
#[inline]
pub fn is_thread_local_capture_active() -> bool {
    ACTIVE_THREAD_LOCAL_CAPTURES.with(|c| c.get() > 0)
}

/// Guard invoked at the entry of every NCCL collective to guarantee ZERO NCCL calls
/// occur inside a thread-local CUDA Graph capture.
pub fn assert_nccl_forbidden_during_capture(op: &str) -> Result<()> {
    if is_thread_local_capture_active() {
        NCCL_CAPTURE_REJECTIONS.fetch_add(1, Ordering::Relaxed);
        tracing::error!(
            op,
            "blocked NCCL collective inside active ThreadLocal CUDA Graph capture"
        );
        return Err(Sm75Error::Cuda {
            code: -100,
            msg: format!(
                "{op} is strictly forbidden during cudaStreamCaptureModeThreadLocal graph capture; use direct UVA P2P collectives instead"
            ),
        });
    }
    Ok(())
}

/// Total number of NCCL calls rejected because a thread-local graph capture was active.
pub fn nccl_capture_rejection_count() -> u64 {
    NCCL_CAPTURE_REJECTIONS.load(Ordering::Relaxed)
}

/// RAII scope guard maintaining the thread-local capture depth even on early return or panic.
pub struct CaptureGuard {
    _private: (),
}

impl CaptureGuard {
    pub fn enter() -> Self {
        ACTIVE_THREAD_LOCAL_CAPTURES.with(|c| c.set(c.get().saturating_add(1)));
        Self { _private: () }
    }
}

impl Drop for CaptureGuard {
    fn drop(&mut self) {
        ACTIVE_THREAD_LOCAL_CAPTURES.with(|c| c.set(c.get().saturating_sub(1)));
    }
}

struct CachedGraph {
    graph: *mut c_void,
    graph_exec: *mut c_void,
    replay_count: u64,
    capture_mode: i32,
}

unsafe impl Send for CachedGraph {}

/// Bucketed decode CUDA Graph cache enforcing `cudaStreamCaptureModeThreadLocal` (2)
/// and zero-NCCL capture hygiene.
pub struct ThreadLocalCudaGraph {
    runtime: Arc<CudaRuntime>,
    buckets: Vec<u32>,
    cache: BTreeMap<u64, CachedGraph>,
    last_capture_mode: i32,
    total_replays: u64,
}

impl std::fmt::Debug for ThreadLocalCudaGraph {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ThreadLocalCudaGraph")
            .field("buckets", &self.buckets)
            .field("cached_count", &self.cache.len())
            .field("last_capture_mode", &self.last_capture_mode)
            .field("total_replays", &self.total_replays)
            .finish()
    }
}

impl ThreadLocalCudaGraph {
    pub fn new(runtime: Arc<CudaRuntime>, mut buckets: Vec<u32>) -> Self {
        if buckets.is_empty() {
            buckets = DEFAULT_DECODE_BUCKETS.to_vec();
        }
        buckets.sort_unstable();
        buckets.dedup();
        Self {
            runtime,
            buckets,
            cache: BTreeMap::new(),
            last_capture_mode: CUDA_STREAM_CAPTURE_MODE_THREAD_LOCAL,
            total_replays: 0,
        }
    }

    pub fn with_default_buckets(runtime: Arc<CudaRuntime>) -> Self {
        Self::new(runtime, DEFAULT_DECODE_BUCKETS.to_vec())
    }

    /// Select the smallest configured bucket `>= batch_size`, or `None` if `batch_size` exceeds max bucket.
    pub fn select_bucket(&self, batch_size: u32) -> Option<u32> {
        if batch_size == 0 {
            return None;
        }
        self.buckets.iter().copied().find(|&b| b >= batch_size)
    }

    pub fn has_bucket(&self, bucket_size: u32) -> bool {
        self.cache.contains_key(&(bucket_size as u64))
    }

    pub fn has_key(&self, key: usize) -> bool {
        self.cache.contains_key(&(key as u64))
    }

    pub fn cached_buckets(&self) -> Vec<u32> {
        self.cache
            .keys()
            .filter_map(|&k| u32::try_from(k).ok())
            .collect()
    }

    pub fn capture_mode(&self) -> i32 {
        self.last_capture_mode
    }

    pub fn total_replays(&self) -> u64 {
        self.total_replays
    }

    pub fn bucket_replay_count(&self, bucket_size: u32) -> u64 {
        self.cache
            .get(&(bucket_size as u64))
            .map_or(0, |g| g.replay_count)
    }

    pub fn key_replay_count(&self, key: usize) -> u64 {
        self.cache.get(&(key as u64)).map_or(0, |g| g.replay_count)
    }

    /// Capture a decode graph for `bucket_size` on `stream` using `cudaStreamCaptureModeThreadLocal` (2).
    /// Any NCCL collective attempted inside `capture_fn` is immediately rejected with an error.
    pub fn capture_bucket<F>(
        &mut self,
        bucket_size: u32,
        stream: &CudaStream,
        capture_fn: F,
    ) -> Result<()>
    where
        F: FnOnce(&CudaStream) -> Result<()>,
    {
        if bucket_size == 0 {
            return Err(Sm75Error::InvalidConfig(
                "CUDA graph bucket_size must be > 0".to_string(),
            ));
        }
        // SAFETY: `stream.raw()` is owned and valid for the duration of this call.
        unsafe {
            self.capture_key_on_raw_stream(bucket_size as usize, stream.raw(), || {
                capture_fn(stream)
            })
        }
    }

    /// Capture a decode graph under an arbitrary composite `key` on a borrowed raw CUDA stream
    /// (`cudaStream_t`, e.g. from `ModelForward::execution_stream_raw()`) using
    /// `cudaStreamCaptureModeThreadLocal` (2).
    ///
    /// # Safety
    /// In `RealCuda` mode, `stream_raw` must be a valid non-null non-blocking `cudaStream_t`
    /// alive for the duration of capture.
    pub unsafe fn capture_key_on_raw_stream<F>(
        &mut self,
        key: usize,
        stream_raw: *mut c_void,
        capture_fn: F,
    ) -> Result<()>
    where
        F: FnOnce() -> Result<()>,
    {
        let key_u64 = key as u64;

        // Destroy any previous graph for this key first.
        if let Some(old) = self.cache.remove(&key_u64) {
            self.destroy_entry(old);
        }

        let _guard = CaptureGuard::enter();
        self.last_capture_mode = CUDA_STREAM_CAPTURE_MODE_THREAD_LOCAL;

        if self.runtime.backend() == CudaBackend::RealCuda {
            if stream_raw.is_null() {
                return Err(Sm75Error::Cuda {
                    code: -1,
                    msg: "cannot capture thread-local CUDA graph on null/default stream"
                        .to_string(),
                });
            }
            let rt = self.runtime.cudart.as_ref().ok_or_else(|| Sm75Error::Cuda {
                code: -1,
                msg: "RealCuda runtime missing cudart API".to_string(),
            })?;
            let begin_capture = rt.stream_begin_capture.ok_or_else(|| Sm75Error::Cuda {
                code: -1,
                msg: "cudaStreamBeginCapture unavailable".to_string(),
            })?;
            let end_capture = rt.stream_end_capture.ok_or_else(|| Sm75Error::Cuda {
                code: -1,
                msg: "cudaStreamEndCapture unavailable".to_string(),
            })?;

            cuda_check(
                begin_capture(stream_raw, CUDA_STREAM_CAPTURE_MODE_THREAD_LOCAL),
                "cudaStreamBeginCapture(ThreadLocal)",
            )?;

            let body_result = capture_fn();

            let mut graph: *mut c_void = std::ptr::null_mut();
            let end_rc = end_capture(stream_raw, &mut graph);

            if let Err(err) = body_result {
                if !graph.is_null() {
                    if let Some(destroy) = rt.graph_destroy {
                        let _ = destroy(graph);
                    }
                }
                return Err(err);
            }
            cuda_check(end_rc, "cudaStreamEndCapture")?;

            let mut graph_exec: *mut c_void = std::ptr::null_mut();
            let inst_rc = if let Some(inst_flags) = rt.graph_instantiate_with_flags {
                inst_flags(&mut graph_exec, graph, 0)
            } else if let Some(inst_legacy) = rt.graph_instantiate {
                inst_legacy(
                    &mut graph_exec,
                    graph,
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    0,
                )
            } else {
                -1
            };

            if inst_rc != CUDA_SUCCESS {
                if !graph.is_null() {
                    if let Some(destroy) = rt.graph_destroy {
                        let _ = destroy(graph);
                    }
                }
                return Err(Sm75Error::Cuda {
                    code: inst_rc,
                    msg: format!("cudaGraphInstantiate failed with code {inst_rc}"),
                });
            }

            self.cache.insert(
                key_u64,
                CachedGraph {
                    graph,
                    graph_exec,
                    replay_count: 0,
                    capture_mode: CUDA_STREAM_CAPTURE_MODE_THREAD_LOCAL,
                },
            );
        } else {
            // MockCpu still executes `capture_fn` under `CaptureGuard` so NCCL rejection is enforced!
            capture_fn()?;
            self.cache.insert(
                key_u64,
                CachedGraph {
                    graph: std::ptr::null_mut(),
                    graph_exec: std::ptr::null_mut(),
                    replay_count: 0,
                    capture_mode: CUDA_STREAM_CAPTURE_MODE_THREAD_LOCAL,
                },
            );
        }

        tracing::debug!(
            graph_key = key,
            mode = CUDA_STREAM_CAPTURE_MODE_THREAD_LOCAL,
            "captured thread-local decode CUDA graph"
        );
        Ok(())
    }

    /// Replay a previously captured decode graph bucket on `stream`.
    pub fn replay_bucket(&mut self, bucket_size: u32, stream: &CudaStream) -> Result<()> {
        // SAFETY: `stream.raw()` is owned and valid for the duration of this call.
        unsafe { self.replay_key_on_raw_stream(bucket_size as usize, stream.raw()) }
    }

    /// Replay a previously captured decode graph `key` on a borrowed raw CUDA stream (`cudaStream_t`).
    ///
    /// # Safety
    /// In `RealCuda` mode, `stream_raw` must be a valid `cudaStream_t`.
    pub unsafe fn replay_key_on_raw_stream(
        &mut self,
        key: usize,
        stream_raw: *mut c_void,
    ) -> Result<()> {
        let key_u64 = key as u64;
        let entry = self.cache.get_mut(&key_u64).ok_or_else(|| Sm75Error::Cuda {
            code: -2,
            msg: format!("decode CUDA graph key={key} not captured"),
        })?;
        debug_assert_eq!(entry.capture_mode, CUDA_STREAM_CAPTURE_MODE_THREAD_LOCAL);

        if self.runtime.backend() == CudaBackend::RealCuda && !entry.graph_exec.is_null() {
            let rt = self.runtime.cudart.as_ref().ok_or_else(|| Sm75Error::Cuda {
                code: -1,
                msg: "RealCuda runtime missing cudart API".to_string(),
            })?;
            let launch = rt.graph_launch.ok_or_else(|| Sm75Error::Cuda {
                code: -1,
                msg: "cudaGraphLaunch unavailable".to_string(),
            })?;
            cuda_check(launch(entry.graph_exec, stream_raw), "cudaGraphLaunch")?;
        }

        entry.replay_count += 1;
        self.total_replays += 1;
        Ok(())
    }

    /// Destroy all cached graphs.
    pub fn clear(&mut self) {
        let entries: Vec<CachedGraph> = std::mem::take(&mut self.cache).into_values().collect();
        for entry in entries {
            self.destroy_entry(entry);
        }
    }

    fn destroy_entry(&self, entry: CachedGraph) {
        if let Some(rt) = self.runtime.cudart.as_ref() {
            if !entry.graph_exec.is_null() {
                if let Some(destroy_exec) = rt.graph_exec_destroy {
                    let _ = unsafe { destroy_exec(entry.graph_exec) };
                }
            }
            if !entry.graph.is_null() {
                if let Some(destroy_graph) = rt.graph_destroy {
                    let _ = unsafe { destroy_graph(entry.graph) };
                }
            }
        }
    }
}

impl Drop for ThreadLocalCudaGraph {
    fn drop(&mut self) {
        self.clear();
    }
}
