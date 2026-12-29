use super::aligned::AlignedBuf;
use super::crc::crc32c_hw;
use super::io_ops::{pread_at_least, pread_exact};
use super::state::{StoreState, V5Pin};
use super::{round_up_4k_usize, K_BLOCK};
use ahash::AHashMap;
use parking_lot::{Condvar, Mutex};
use serde::{Deserialize, Serialize};
use sm75_core::{Result, Sm75Error};
use std::fs::File;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;
use std::thread::{self, JoinHandle};
use std::time::Instant;

/* ========================================================================= */
/* 8-thread LBA-sorted O_DIRECT Zero-Copy Streaming Restore (`V5StreamSession`) */
/* ========================================================================= */

/// Caller-owned destination descriptor for zero-copy `O_DIRECT` streaming restore.
pub struct BlobReadRequest {
    pub digest: String,
    pub expected_bytes: u64,
    pub dst: *mut u8,
    pub dst_capacity: usize,
}

// SAFETY: caller guarantees disjoint valid buffers for the duration of `read_batch_into_aligned`.
unsafe impl Send for BlobReadRequest {}
unsafe impl Sync for BlobReadRequest {}

/// Safe owned-buffer alternative to `BlobReadRequest` backed by 4 KiB-aligned `AlignedBuf`.
pub struct OwnedBlobRead {
    pub digest: String,
    pub expected_bytes: u64,
    pub buf: AlignedBuf,
}

/// Telemetry returned by every `V5StreamSession::read_batch_into_aligned*` invocation.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct StreamBatchTelemetry {
    pub bytes_read: u64,
    pub elapsed_ms: f64,
    pub mib_per_s: f64,
    pub direct_io_files: usize,
    pub verified_blobs: usize,
}

#[derive(Clone, Copy)]
pub(super) struct StreamBlobEntry {
    pub(super) file_idx: usize,
    pub(super) offset: u64,
    pub(super) bytes: u64,
    pub(super) crc: u32,
}

struct ReqPtr(*const BlobReadRequest);
// SAFETY: `ReqPtr` is only dereferenced while `read_batch_into_aligned` blocks waiting for completion.
unsafe impl Send for ReqPtr {}
unsafe impl Sync for ReqPtr {}

struct StreamBatchShared {
    stopping: bool,
    batch_gen: u64,
    workers_done: usize,
    cur_reqs: ReqPtr,
    cur_reqs_len: usize,
    cur_plan: Vec<(usize, StreamBlobEntry)>,
    batch_err: Option<String>,
}

pub(super) struct StreamPoolInner {
    worker_count: usize,
    fds: Vec<Arc<File>>,
    fd_direct: Vec<bool>,
    blobs: AHashMap<String, StreamBlobEntry>,
    sync: Mutex<StreamBatchShared>,
    cv: Condvar,
    done_cv: Condvar,
    next_idx: AtomicUsize,
    batch_failed: AtomicBool,
    read_bytes: AtomicU64,
    verified_blobs: AtomicU64,
    read_ns: AtomicU64,
}

pub(super) struct StreamPool {
    pub(super) inner: Arc<StreamPoolInner>,
    pub(super) workers: Vec<JoinHandle<()>>,
}

impl StreamPool {
    pub(super) fn start(
        read_threads: usize,
        fds: Vec<Arc<File>>,
        fd_direct: Vec<bool>,
        blobs: AHashMap<String, StreamBlobEntry>,
    ) -> Self {
        let n = read_threads.clamp(1, 64);
        let inner = Arc::new(StreamPoolInner {
            worker_count: n,
            fds,
            fd_direct,
            blobs,
            sync: Mutex::new(StreamBatchShared {
                stopping: false,
                batch_gen: 0,
                workers_done: 0,
                cur_reqs: ReqPtr(std::ptr::null()),
                cur_reqs_len: 0,
                cur_plan: Vec::new(),
                batch_err: None,
            }),
            cv: Condvar::new(),
            done_cv: Condvar::new(),
            next_idx: AtomicUsize::new(0),
            batch_failed: AtomicBool::new(false),
            read_bytes: AtomicU64::new(0),
            verified_blobs: AtomicU64::new(0),
            read_ns: AtomicU64::new(0),
        });
        let mut workers = Vec::with_capacity(n);
        for tid in 0..n {
            let shared = Arc::clone(&inner);
            let handle = thread::Builder::new()
                .name(format!("sm75-v5-rd-{tid}"))
                .spawn(move || stream_worker_loop(shared))
                .expect("failed to spawn V5 stream reader thread");
            workers.push(handle);
        }
        Self { inner, workers }
    }

    pub(super) fn stop(&mut self) {
        if self.workers.is_empty() {
            return;
        }
        {
            let mut st = self.inner.sync.lock();
            st.stopping = true;
            self.inner.cv.notify_all();
        }
        for w in self.workers.drain(..) {
            let _ = w.join();
        }
    }
}

impl Drop for StreamPool {
    fn drop(&mut self) {
        self.stop();
    }
}

fn stream_worker_loop(shared: Arc<StreamPoolInner>) {
    let mut scratch: Option<AlignedBuf> = None;
    let mut seen_gen = 0u64;
    loop {
        let (plan_len, req_ptr, req_len) = {
            let mut st = shared.sync.lock();
            while !st.stopping && st.batch_gen == seen_gen {
                shared.cv.wait(&mut st);
            }
            if st.stopping {
                break;
            }
            seen_gen = st.batch_gen;
            (st.cur_plan.len(), st.cur_reqs.0, st.cur_reqs_len)
        };

        while !shared.batch_failed.load(Ordering::Acquire) {
            let pos = shared.next_idx.fetch_add(1, Ordering::Relaxed);
            if pos >= plan_len {
                break;
            }
            let (req_idx, entry) = {
                let st = shared.sync.lock();
                st.cur_plan[pos]
            };
            if req_idx >= req_len || req_ptr.is_null() {
                set_stream_error(&shared, "cache_invalid_req_index");
                break;
            }
            // SAFETY: caller blocks until all workers finish this batch; `req_idx < req_len`.
            let req = unsafe { &*req_ptr.add(req_idx) };
            let file = &shared.fds[entry.file_idx];
            let is_direct = shared.fd_direct[entry.file_idx];
            let bytes = entry.bytes as usize;
            let aligned_len = match round_up_4k_usize(bytes) {
                Ok(v) => v,
                Err(e) => {
                    set_stream_error(&shared, &e.to_string());
                    break;
                }
            };
            let zero_copy_direct = is_direct
                && entry.offset % K_BLOCK == 0
                && (req.dst as usize) % (K_BLOCK as usize) == 0
                && req.dst_capacity >= aligned_len
                && !req.dst.is_null();

            let io_ok = if bytes == 0 {
                Ok(())
            } else if zero_copy_direct {
                // SAFETY: caller owns `req.dst` with capacity >= `aligned_len` (4 KiB-aligned).
                let dst_full = unsafe { std::slice::from_raw_parts_mut(req.dst, aligned_len) };
                pread_at_least(file, dst_full, bytes, entry.offset).map(|_| ())
            } else if is_direct {
                let aligned_off = entry.offset & !(K_BLOCK - 1);
                let head_pad = (entry.offset - aligned_off) as usize;
                let need = match head_pad.checked_add(bytes).ok_or_else(|| {
                    Sm75Error::InvalidConfig(format!("4 KiB alignment overflow for {bytes}"))
                }).and_then(round_up_4k_usize) {
                    Ok(v) => v,
                    Err(e) => {
                        set_stream_error(&shared, &e.to_string());
                        break;
                    }
                };
                let buf = match scratch.as_mut() {
                    Some(b) => match b.ensure(need) {
                        Ok(()) => b,
                        Err(e) => {
                            set_stream_error(&shared, &e.to_string());
                            break;
                        }
                    },
                    None => match AlignedBuf::new(need) {
                        Ok(b) => scratch.insert(b),
                        Err(e) => {
                            set_stream_error(&shared, &e.to_string());
                            break;
                        }
                    },
                };
                match pread_at_least(
                    file,
                    &mut buf.as_full_mut_slice()[..need],
                    head_pad + bytes,
                    aligned_off,
                ) {
                    Ok(_) => {
                        // SAFETY: caller guarantees `req.dst` holds at least `bytes` valid bytes.
                        let dst = unsafe { std::slice::from_raw_parts_mut(req.dst, bytes) };
                        dst.copy_from_slice(&buf.as_full_mut_slice()[head_pad..head_pad + bytes]);
                        Ok(())
                    }
                    Err(e) => Err(e),
                }
            } else {
                // SAFETY: caller guarantees `req.dst` holds at least `bytes` valid bytes.
                let dst = unsafe { std::slice::from_raw_parts_mut(req.dst, bytes) };
                pread_exact(file, dst, entry.offset)
            };

            if io_ok.is_err() {
                set_stream_error(&shared, "cache_short_read");
                break;
            }
            if bytes > 0 {
                // SAFETY: `bytes` bytes were just populated cleanly into `req.dst`.
                let slice = unsafe { std::slice::from_raw_parts(req.dst, bytes) };
                if crc32c_hw(0, slice) != entry.crc {
                    set_stream_error(&shared, "cache_object_checksum");
                    break;
                }
            }
            shared.read_bytes.fetch_add(entry.bytes, Ordering::Relaxed);
            shared.verified_blobs.fetch_add(1, Ordering::Relaxed);
        }

        let mut st = shared.sync.lock();
        st.workers_done += 1;
        if st.workers_done >= shared.worker_count {
            shared.done_cv.notify_one();
        }
    }
}

fn set_stream_error(shared: &StreamPoolInner, msg: &str) {
    let mut st = shared.sync.lock();
    if st.batch_err.is_none() {
        st.batch_err = Some(msg.to_string());
    }
    shared.batch_failed.store(true, Ordering::Release);
}

/// Persistent 8-thread LBA-sorted `O_DIRECT` streaming reader session.
///
/// Field declaration order guarantees `pool` joins all worker threads BEFORE `_pin` releases.
pub struct V5StreamSession {
    pub(super) store_state: Arc<Mutex<StoreState>>,
    pub(super) total_bytes: u64,
    pub(super) direct_io_files: usize,
    pub(super) read_threads: usize,
    pub(super) batch_mu: Mutex<()>,
    pub(super) pool: StreamPool,
    pub(super) finished: bool,
    pub(super) _pin: V5Pin,
}

impl V5StreamSession {
    pub fn total_bytes(&self) -> u64 {
        self.total_bytes
    }

    pub fn read_bytes(&self) -> u64 {
        self.pool.inner.read_bytes.load(Ordering::Relaxed)
    }

    pub fn direct_io_files(&self) -> usize {
        self.direct_io_files
    }

    pub fn read_threads(&self) -> usize {
        self.read_threads
    }

    /// Sort requested blobs by `(file_idx, offset)`, read directly into caller-owned
    /// 4 KiB-aligned buffers across the persistent worker pool, verify SSE4.2 CRC32C per blob,
    /// and return exact throughput telemetry.
    ///
    /// # Safety
    /// Every `BlobReadRequest` in `reqs` must provide a valid, writable, non-overlapping buffer
    /// `dst` of at least `dst_capacity >= expected_bytes` bytes (or `round_up_4k(expected_bytes)`
    /// for zero-copy `O_DIRECT`) that remains valid for the duration of this call.
    pub unsafe fn read_batch_into_aligned(
        &self,
        reqs: &[BlobReadRequest],
    ) -> Result<StreamBatchTelemetry> {
        let _batch_guard = self.batch_mu.lock();
        if self.finished {
            return Err(Sm75Error::Internal("v5_stream_finished".to_string()));
        }
        if reqs.is_empty() {
            return Ok(StreamBatchTelemetry {
                direct_io_files: self.direct_io_files,
                ..Default::default()
            });
        }
        let mut plan = Vec::with_capacity(reqs.len());
        let mut batch_bytes = 0u64;
        for (i, req) in reqs.iter().enumerate() {
            let entry = self
                .pool
                .inner
                .blobs
                .get(&req.digest)
                .copied()
                .ok_or_else(|| {
                    Sm75Error::Internal(format!("invalid_chunk_reference: {}", req.digest))
                })?;
            if entry.bytes != req.expected_bytes {
                return Err(Sm75Error::Internal(format!(
                    "cache_object_checksum: size mismatch for {}",
                    req.digest
                )));
            }
            if req.expected_bytes > 0 && (req.dst.is_null() || req.dst_capacity < req.expected_bytes as usize) {
                return Err(Sm75Error::InvalidConfig(format!(
                    "destination buffer invalid/too small for blob {} ({} bytes)",
                    req.digest, req.expected_bytes
                )));
            }
            batch_bytes = batch_bytes.saturating_add(entry.bytes);
            plan.push((i, entry));
        }
        // Sort by (file_idx, offset) so NVMe sees sequential LBA order.
        plan.sort_by_key(|(_, e)| (e.file_idx, e.offset));

        let worker_count = self.pool.workers.len();
        let t0 = Instant::now();
        {
            let mut st = self.pool.inner.sync.lock();
            st.cur_reqs = ReqPtr(reqs.as_ptr());
            st.cur_reqs_len = reqs.len();
            st.cur_plan = plan;
            st.batch_err = None;
            st.workers_done = 0;
            self.pool.inner.next_idx.store(0, Ordering::Relaxed);
            self.pool.inner.batch_failed.store(false, Ordering::Release);
            st.batch_gen = st.batch_gen.wrapping_add(1);
            self.pool.inner.cv.notify_all();
        }
        {
            let mut st = self.pool.inner.sync.lock();
            while st.workers_done < worker_count {
                self.pool.inner.done_cv.wait(&mut st);
            }
            st.cur_reqs = ReqPtr(std::ptr::null());
            st.cur_reqs_len = 0;
            st.cur_plan.clear();
        }
        let elapsed = t0.elapsed();
        let elapsed_ns = elapsed.as_nanos() as u64;
        self.pool
            .inner
            .read_ns
            .fetch_add(elapsed_ns, Ordering::Relaxed);

        if self.pool.inner.batch_failed.load(Ordering::Acquire) {
            let err_msg = self
                .pool
                .inner
                .sync
                .lock()
                .batch_err
                .clone()
                .unwrap_or_else(|| "cache_short_read".to_string());
            return Err(Sm75Error::Internal(err_msg));
        }

        let elapsed_ms = elapsed.as_secs_f64() * 1000.0;
        let secs = elapsed.as_secs_f64();
        let mib_per_s = if secs > 0.0 {
            (batch_bytes as f64) / (1024.0 * 1024.0) / secs
        } else {
            0.0
        };
        Ok(StreamBatchTelemetry {
            bytes_read: batch_bytes,
            elapsed_ms,
            mib_per_s,
            direct_io_files: self.direct_io_files,
            verified_blobs: reqs.len(),
        })
    }

    /// Safe wrapper reading directly into caller-owned `AlignedBuf` instances (zero `unsafe`).
    pub fn read_batch_into_aligned_bufs(
        &self,
        reqs: &mut [OwnedBlobRead],
    ) -> Result<StreamBatchTelemetry> {
        let mut raw_reqs = Vec::with_capacity(reqs.len());
        for r in reqs.iter_mut() {
            r.buf.ensure(r.expected_bytes as usize)?;
            r.buf.set_len(r.expected_bytes as usize)?;
            raw_reqs.push(BlobReadRequest {
                digest: r.digest.clone(),
                expected_bytes: r.expected_bytes,
                dst: r.buf.as_mut_ptr(),
                dst_capacity: r.buf.capacity(),
            });
        }
        // SAFETY: `raw_reqs` points into distinct, uniquely borrowed `AlignedBuf` allocations
        // whose capacities are rounded up to 4 KiB and remain pinned for the call duration.
        unsafe { self.read_batch_into_aligned(&raw_reqs) }
    }

    /// Close worker threads and record session load totals in store profile.
    pub fn finish(&mut self) {
        if self.finished {
            return;
        }
        self.finished = true;
        self.pool.stop();
        let bytes = self.pool.inner.read_bytes.load(Ordering::Relaxed);
        if bytes > 0 {
            let mut st = self.store_state.lock();
            st.counters.loads += 1;
            st.counters.load_bytes = st.counters.load_bytes.saturating_add(bytes);
        }
    }
}

impl Drop for V5StreamSession {
    fn drop(&mut self) {
        self.finish();
    }
}

