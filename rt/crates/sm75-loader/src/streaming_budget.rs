//! `fastllm#797`-inspired cold-load streaming primitives for VLLM-SM75-RT (Contract C-502):
//! - [`StreamingLoadBudget`] + RAII [`Lease`] / [`OwnedLease`] capping concurrent raw-layer
//!   prefetch RAM (default `4 GiB`, configurable via `SM75_LOAD_PREFETCH_BUDGET_GB`).
//! - [`BoundedLayerRawPrefetch`] background multi-threaded `pread` / range prefetch of layer
//!   `L+1` raw bytes overlapped with layer `L` CPU quantization + GPU H2D/repack, using
//!   non-blocking admission with automatic synchronous fallback.
//! - [`host_malloc_trim`] calling glibc `malloc_trim(0)` on Linux GNU targets (no-op elsewhere).

use crate::safetensors::SafeDType;
use sm75_core::{Result, Sm75Error};
use std::collections::HashMap;
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{mpsc, Arc, Mutex, OnceLock};
use std::thread::{self, JoinHandle};

/// Default process-wide raw-layer prefetch memory budget (`4 GiB`).
pub const DEFAULT_LOAD_PREFETCH_BUDGET_BYTES: u64 = 4 * 1024 * 1024 * 1024;

/// Environment variable overriding the raw-layer prefetch RAM cap in GiB (e.g. `4`, `2.5`, `0`).
pub const ENV_SM75_LOAD_PREFETCH_BUDGET_GB: &str = "SM75_LOAD_PREFETCH_BUDGET_GB";

/// Minimum single-tensor byte size before parallelizing a single `pread` across IO chunks.
const PREFETCH_CHUNK_BYTES: usize = 4 * 1024 * 1024;

static PROCESS_LOAD_BUDGET: OnceLock<Arc<StreamingLoadBudget>> = OnceLock::new();

/// Convert GiB (finite, non-negative) into exact bytes (`0.0` -> `0`).
#[inline]
pub fn prefetch_budget_gb_to_bytes(gb: f32) -> u64 {
    if !gb.is_finite() || gb <= 0.0 {
        return 0;
    }
    let clamped = gb.min(64.0) as f64;
    (clamped * 1024.0 * 1024.0 * 1024.0).round() as u64
}

/// Parse `SM75_LOAD_PREFETCH_BUDGET_GB` value (`None` -> `4 GiB`, `0` -> disabled).
pub fn parse_prefetch_budget_gb_value(raw: Option<&str>) -> u64 {
    match raw.map(str::trim).filter(|s| !s.is_empty()) {
        Some(s) => match s.parse::<f32>() {
            Ok(gb) if gb.is_finite() && gb >= 0.0 => prefetch_budget_gb_to_bytes(gb),
            _ => DEFAULT_LOAD_PREFETCH_BUDGET_BYTES,
        },
        None => DEFAULT_LOAD_PREFETCH_BUDGET_BYTES,
    }
}

/// Lock-free atomic host RAM budget bounding in-flight raw-layer prefetch allocations.
#[derive(Debug)]
pub struct StreamingLoadBudget {
    limit_bytes: AtomicU64,
    in_flight_bytes: AtomicU64,
    peak_bytes: AtomicU64,
    acquired_count: AtomicU64,
    denied_count: AtomicU64,
}

impl StreamingLoadBudget {
    /// Construct an isolated budget capped at `limit_bytes` (`0` disables prefetch admission).
    pub fn new(limit_bytes: u64) -> Self {
        Self {
            limit_bytes: AtomicU64::new(limit_bytes),
            in_flight_bytes: AtomicU64::new(0),
            peak_bytes: AtomicU64::new(0),
            acquired_count: AtomicU64::new(0),
            denied_count: AtomicU64::new(0),
        }
    }

    /// Construct an isolated budget from a GiB value.
    pub fn from_gb(gb: f32) -> Self {
        Self::new(prefetch_budget_gb_to_bytes(gb))
    }

    /// Construct an isolated budget honoring `SM75_LOAD_PREFETCH_BUDGET_GB` (default `4 GiB`).
    pub fn from_env() -> Self {
        let raw = std::env::var(ENV_SM75_LOAD_PREFETCH_BUDGET_GB).ok();
        Self::new(parse_prefetch_budget_gb_value(raw.as_deref()))
    }

    /// Return the shared process-wide budget so concurrent TP/DP worker threads obey one total
    /// host RAM cap (protecting the resident `19.1 GiB` PLE table on 64 GiB hosts).
    pub fn shared_for_process(limit_bytes: u64) -> Arc<Self> {
        let budget = PROCESS_LOAD_BUDGET
            .get_or_init(|| Arc::new(Self::new(limit_bytes)))
            .clone();
        budget.set_limit_bytes(limit_bytes);
        budget
    }

    /// Update the dynamic byte cap atomically (existing leases remain accounted accurately).
    #[inline]
    pub fn set_limit_bytes(&self, limit_bytes: u64) {
        self.limit_bytes.store(limit_bytes, Ordering::Release);
    }

    #[inline]
    pub fn limit_bytes(&self) -> u64 {
        self.limit_bytes.load(Ordering::Acquire)
    }

    #[inline]
    pub fn in_flight_bytes(&self) -> u64 {
        self.in_flight_bytes.load(Ordering::Acquire)
    }

    #[inline]
    pub fn available_bytes(&self) -> u64 {
        self.limit_bytes().saturating_sub(self.in_flight_bytes())
    }

    #[inline]
    pub fn peak_bytes(&self) -> u64 {
        self.peak_bytes.load(Ordering::Relaxed)
    }

    #[inline]
    pub fn acquired_count(&self) -> u64 {
        self.acquired_count.load(Ordering::Relaxed)
    }

    #[inline]
    pub fn denied_count(&self) -> u64 {
        self.denied_count.load(Ordering::Relaxed)
    }

    fn try_reserve_raw(&self, bytes: u64) -> bool {
        if bytes == 0 {
            self.acquired_count.fetch_add(1, Ordering::Relaxed);
            return true;
        }
        let limit = self.limit_bytes.load(Ordering::Acquire);
        if limit == 0 || bytes > limit {
            self.denied_count.fetch_add(1, Ordering::Relaxed);
            return false;
        }
        let mut cur = self.in_flight_bytes.load(Ordering::Acquire);
        loop {
            let Some(next) = cur.checked_add(bytes) else {
                self.denied_count.fetch_add(1, Ordering::Relaxed);
                return false;
            };
            if next > limit {
                self.denied_count.fetch_add(1, Ordering::Relaxed);
                return false;
            }
            match self.in_flight_bytes.compare_exchange_weak(
                cur,
                next,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => {
                    self.peak_bytes.fetch_max(next, Ordering::Relaxed);
                    self.acquired_count.fetch_add(1, Ordering::Relaxed);
                    return true;
                }
                Err(actual) => cur = actual,
            }
        }
    }

    #[inline]
    fn release_raw(&self, bytes: u64) {
        if bytes > 0 {
            self.in_flight_bytes.fetch_sub(bytes, Ordering::Release);
        }
    }

    /// Non-blocking borrowed RAII reservation. Returns `None` immediately when the budget
    /// cannot admit `bytes` (caller falls back to synchronous on-demand load).
    pub fn try_acquire(&self, bytes: u64) -> Option<Lease<'_>> {
        if self.try_reserve_raw(bytes) {
            Some(Lease {
                budget: self,
                bytes,
            })
        } else {
            None
        }
    }

    /// Non-blocking owned RAII reservation backed by `Arc<StreamingLoadBudget>` for background
    /// prefetch threads.
    pub fn try_acquire_arc(self: &Arc<Self>, bytes: u64) -> Option<OwnedLease> {
        if self.try_reserve_raw(bytes) {
            Some(OwnedLease {
                budget: Arc::clone(self),
                bytes,
            })
        } else {
            None
        }
    }
}

/// Borrowed RAII lease releasing reserved bytes back to [`StreamingLoadBudget`] on drop.
#[derive(Debug)]
pub struct Lease<'a> {
    budget: &'a StreamingLoadBudget,
    bytes: u64,
}

impl Lease<'_> {
    #[inline]
    pub fn bytes(&self) -> u64 {
        self.bytes
    }

    /// Explicitly release this lease early.
    #[inline]
    pub fn release(self) {
        drop(self);
    }
}

impl Drop for Lease<'_> {
    fn drop(&mut self) {
        self.budget.release_raw(self.bytes);
        self.bytes = 0;
    }
}

/// Owned RAII lease safe to transfer across threads into prefetched layer payloads.
#[derive(Debug)]
pub struct OwnedLease {
    budget: Arc<StreamingLoadBudget>,
    bytes: u64,
}

impl OwnedLease {
    #[inline]
    pub fn bytes(&self) -> u64 {
        self.bytes
    }

    /// Explicitly release this lease early.
    #[inline]
    pub fn release(self) {
        drop(self);
    }
}

impl Drop for OwnedLease {
    fn drop(&mut self) {
        self.budget.release_raw(self.bytes);
        self.bytes = 0;
    }
}

/// Positional file-range specification for one raw tensor to prefetch for layer `L+1`.
#[derive(Debug, Clone)]
pub struct PrefetchTensorRequest {
    pub name: String,
    pub path: PathBuf,
    pub file_offset: u64,
    pub byte_len: usize,
    pub dtype: SafeDType,
    pub shape: Vec<usize>,
}

/// Raw bytes prefetched from disk for a single tensor.
#[derive(Debug)]
pub struct PrefetchedTensor {
    pub bytes: Vec<u8>,
    pub dtype: SafeDType,
    pub shape: Vec<usize>,
}

/// Completed raw-byte prefetch payload for one layer; dropping it immediately frees all host
/// buffers and releases its [`OwnedLease`] back to [`StreamingLoadBudget`].
#[derive(Debug)]
pub struct PrefetchedLayerRaw {
    tensors: HashMap<String, PrefetchedTensor>,
    total_bytes: u64,
    _lease: OwnedLease,
}

impl PrefetchedLayerRaw {
    #[inline]
    pub fn get(&self, name: &str) -> Option<&PrefetchedTensor> {
        self.tensors.get(name)
    }

    #[inline]
    pub fn get_bytes(&self, name: &str) -> Option<&[u8]> {
        self.tensors.get(name).map(|t| t.bytes.as_slice())
    }

    #[inline]
    pub fn contains(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.tensors.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.tensors.is_empty()
    }

    #[inline]
    pub fn total_bytes(&self) -> u64 {
        self.total_bytes
    }
}

/// Non-blocking handle returned by [`BoundedLayerRawPrefetch::submit_layer`].
#[derive(Debug)]
pub struct LayerPrefetchHandle {
    admitted: bool,
    rx: Option<mpsc::Receiver<Result<PrefetchedLayerRaw>>>,
}

impl LayerPrefetchHandle {
    fn denied() -> Self {
        Self {
            admitted: false,
            rx: None,
        }
    }

    /// Returns `true` when the layer was admitted under `StreamingLoadBudget`.
    #[inline]
    pub fn was_admitted(&self) -> bool {
        self.admitted
    }

    /// Consume this handle and wait for the background prefetch result.
    /// Returns `None` immediately if admission was denied (signaling automatic sync fallback).
    pub fn take(self) -> Option<Result<PrefetchedLayerRaw>> {
        let rx = self.rx?;
        match rx.recv() {
            Ok(res) => Some(res),
            Err(_) => Some(Err(Sm75Error::Loader(
                "background layer raw prefetch worker exited unexpectedly".to_string(),
            ))),
        }
    }
}

struct CachedShardFile {
    file: File,
    #[cfg(windows)]
    io_lock: Mutex<()>,
}

impl CachedShardFile {
    fn open(path: &Path) -> Result<Self> {
        let file = File::open(path).map_err(|e| {
            Sm75Error::Loader(format!(
                "prefetch failed to open shard {}: {e}",
                path.display()
            ))
        })?;
        Ok(Self {
            file,
            #[cfg(windows)]
            io_lock: Mutex::new(()),
        })
    }

    fn read_exact_at(&self, mut buf: &mut [u8], mut offset: u64) -> Result<()> {
        if buf.is_empty() {
            return Ok(());
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::FileExt;
            while !buf.is_empty() {
                match self.file.read_at(buf, offset) {
                    Ok(0) => {
                        return Err(Sm75Error::Loader(
                            "prefetch pread hit unexpected EOF".to_string(),
                        ));
                    }
                    Ok(n) => {
                        let tmp = buf;
                        buf = &mut tmp[n..];
                        offset = offset.checked_add(n as u64).ok_or_else(|| {
                            Sm75Error::Loader("prefetch pread offset overflow".to_string())
                        })?;
                    }
                    Err(ref e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                    Err(e) => {
                        return Err(Sm75Error::Loader(format!("prefetch pread failed: {e}")));
                    }
                }
            }
            Ok(())
        }
        #[cfg(windows)]
        {
            use std::os::windows::fs::FileExt;
            let _guard = self.io_lock.lock().map_err(|_| {
                Sm75Error::Loader("prefetch file io lock poisoned".to_string())
            })?;
            while !buf.is_empty() {
                match self.file.seek_read(buf, offset) {
                    Ok(0) => {
                        return Err(Sm75Error::Loader(
                            "prefetch seek_read hit unexpected EOF".to_string(),
                        ));
                    }
                    Ok(n) => {
                        let tmp = buf;
                        buf = &mut tmp[n..];
                        offset = offset.checked_add(n as u64).ok_or_else(|| {
                            Sm75Error::Loader("prefetch seek_read offset overflow".to_string())
                        })?;
                    }
                    Err(ref e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                    Err(e) => {
                        return Err(Sm75Error::Loader(format!("prefetch seek_read failed: {e}")));
                    }
                }
            }
            Ok(())
        }
        #[cfg(not(any(unix, windows)))]
        {
            let _ = (buf, offset);
            Err(Sm75Error::Loader(
                "positional pread unsupported on this platform".to_string(),
            ))
        }
    }
}

struct PrefetchJob {
    requests: Vec<PrefetchTensorRequest>,
    total_bytes: u64,
    lease: OwnedLease,
    reply_tx: mpsc::Sender<Result<PrefetchedLayerRaw>>,
}

/// Background multi-threaded `pread` / range prefetcher overlapping layer `L+1` disk reads
/// with layer `L` CPU quantization + GPU H2D/repack under [`StreamingLoadBudget`].
pub struct BoundedLayerRawPrefetch {
    budget: Arc<StreamingLoadBudget>,
    tx: Option<mpsc::Sender<PrefetchJob>>,
    workers: Vec<JoinHandle<()>>,
}

impl std::fmt::Debug for BoundedLayerRawPrefetch {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BoundedLayerRawPrefetch")
            .field("budget_limit_bytes", &self.budget.limit_bytes())
            .field("budget_in_flight_bytes", &self.budget.in_flight_bytes())
            .field("workers", &self.workers.len())
            .finish()
    }
}

impl BoundedLayerRawPrefetch {
    /// Spawn a background prefetch engine with `io_threads` concurrent `pread` workers
    /// (clamped to `[1, 8]`) governed by `budget`.
    pub fn new(budget: Arc<StreamingLoadBudget>, io_threads: usize) -> Self {
        let num_io = io_threads.clamp(1, 8);
        let (tx, rx) = mpsc::channel::<PrefetchJob>();
        let rx = Arc::new(Mutex::new(rx));
        let file_cache: Arc<Mutex<HashMap<PathBuf, Arc<CachedShardFile>>>> =
            Arc::new(Mutex::new(HashMap::new()));

        let mut workers = Vec::with_capacity(num_io);
        for wid in 0..num_io {
            let rx_c = Arc::clone(&rx);
            let cache_c = Arc::clone(&file_cache);
            let handle = thread::Builder::new()
                .name(format!("sm75-raw-prefetch-{wid}"))
                .spawn(move || loop {
                    let job = {
                        let Ok(guard) = rx_c.lock() else {
                            break;
                        };
                        match guard.recv() {
                            Ok(j) => j,
                            Err(_) => break,
                        }
                    };
                    let res = execute_prefetch_job(job, &cache_c, num_io);
                    let (reply_tx, payload) = res;
                    let _ = reply_tx.send(payload);
                })
                .ok();
            if let Some(h) = handle {
                workers.push(h);
            }
        }

        Self {
            budget,
            tx: Some(tx),
            workers,
        }
    }

    #[inline]
    pub fn budget(&self) -> &Arc<StreamingLoadBudget> {
        &self.budget
    }

    /// Non-blocking submission of layer `L+1`'s raw tensor ranges.
    /// If `requests` is empty, workers failed to spawn, or `StreamingLoadBudget` rejects
    /// admission, returns a denied [`LayerPrefetchHandle`] immediately (triggering automatic
    /// synchronous fallback without blocking or OOM).
    pub fn submit_layer(&self, requests: Vec<PrefetchTensorRequest>) -> LayerPrefetchHandle {
        if requests.is_empty() || self.workers.is_empty() {
            return LayerPrefetchHandle::denied();
        }
        let Some(ref tx) = self.tx else {
            return LayerPrefetchHandle::denied();
        };
        let total_bytes: u64 = requests
            .iter()
            .fold(0u64, |acc, r| acc.saturating_add(r.byte_len as u64));
        if total_bytes == 0 {
            return LayerPrefetchHandle::denied();
        }
        let Some(lease) = self.budget.try_acquire_arc(total_bytes) else {
            return LayerPrefetchHandle::denied();
        };
        let (reply_tx, reply_rx) = mpsc::channel();
        let job = PrefetchJob {
            requests,
            total_bytes,
            lease,
            reply_tx,
        };
        if tx.send(job).is_err() {
            return LayerPrefetchHandle::denied();
        }
        LayerPrefetchHandle {
            admitted: true,
            rx: Some(reply_rx),
        }
    }
}

impl Drop for BoundedLayerRawPrefetch {
    fn drop(&mut self) {
        self.tx.take();
        for handle in self.workers.drain(..) {
            let _ = handle.join();
        }
    }
}

fn open_or_get_cached_file(
    cache: &Mutex<HashMap<PathBuf, Arc<CachedShardFile>>>,
    path: &Path,
) -> Result<Arc<CachedShardFile>> {
    {
        if let Ok(guard) = cache.lock() {
            if let Some(f) = guard.get(path) {
                return Ok(Arc::clone(f));
            }
        }
    }
    let opened = Arc::new(CachedShardFile::open(path)?);
    if let Ok(mut guard) = cache.lock() {
        guard
            .entry(path.to_path_buf())
            .or_insert_with(|| Arc::clone(&opened));
    }
    Ok(opened)
}

fn read_single_request(
    req: &PrefetchTensorRequest,
    cache: &Mutex<HashMap<PathBuf, Arc<CachedShardFile>>>,
) -> Result<PrefetchedTensor> {
    let f = open_or_get_cached_file(cache, &req.path)?;
    let mut bytes = vec![0u8; req.byte_len];
    let mut pos = 0usize;
    while pos < bytes.len() {
        let take = (bytes.len() - pos).min(PREFETCH_CHUNK_BYTES);
        let off = req
            .file_offset
            .checked_add(pos as u64)
            .ok_or_else(|| Sm75Error::Loader("prefetch tensor offset overflow".to_string()))?;
        f.read_exact_at(&mut bytes[pos..pos + take], off)?;
        pos += take;
    }
    Ok(PrefetchedTensor {
        bytes,
        dtype: req.dtype,
        shape: req.shape.clone(),
    })
}

fn execute_prefetch_job(
    mut job: PrefetchJob,
    cache: &Arc<Mutex<HashMap<PathBuf, Arc<CachedShardFile>>>>,
    io_threads: usize,
) -> (mpsc::Sender<Result<PrefetchedLayerRaw>>, Result<PrefetchedLayerRaw>) {
    let reply_tx = job.reply_tx;
    // Sort by (path, file_offset) so NVMe / OS readahead sees sequential ascending offsets.
    job.requests
        .sort_unstable_by(|a, b| a.path.cmp(&b.path).then_with(|| a.file_offset.cmp(&b.file_offset)));

    let res: Result<HashMap<String, PrefetchedTensor>> =
        if io_threads > 1 && job.requests.len() >= 4 {
            // Bounded scoped sub-fanout (<= 4 threads) dedicated to I/O without touching global Rayon pool.
            let n_sub = io_threads.min(4).min(job.requests.len());
            let chunk_len = job.requests.len().div_ceil(n_sub);
            let mut merged = HashMap::with_capacity(job.requests.len());
            let scoped_res: Result<Vec<Vec<(String, PrefetchedTensor)>>> =
                thread::scope(|scope| {
                    let mut handles = Vec::with_capacity(n_sub);
                    for slice in job.requests.chunks(chunk_len) {
                        let c = Arc::clone(cache);
                        handles.push(scope.spawn(move || -> Result<Vec<(String, PrefetchedTensor)>> {
                            let mut part = Vec::with_capacity(slice.len());
                            for req in slice {
                                let t = read_single_request(req, &c)?;
                                part.push((req.name.clone(), t));
                            }
                            Ok(part)
                        }));
                    }
                    let mut all = Vec::with_capacity(handles.len());
                    for h in handles {
                        let part = h.join().map_err(|_| {
                            Sm75Error::Loader("prefetch scoped IO thread panicked".to_string())
                        })??;
                        all.push(part);
                    }
                    Ok(all)
                });
            match scoped_res {
                Ok(parts) => {
                    for part in parts {
                        for (k, v) in part {
                            merged.insert(k, v);
                        }
                    }
                    Ok(merged)
                }
                Err(err) => Err(err),
            }
        } else {
            let mut map = HashMap::with_capacity(job.requests.len());
            let mut err_opt: Option<Sm75Error> = None;
            for req in &job.requests {
                match read_single_request(req, cache) {
                    Ok(t) => {
                        map.insert(req.name.clone(), t);
                    }
                    Err(e) => {
                        err_opt = Some(e);
                        break;
                    }
                }
            }
            match err_opt {
                Some(e) => Err(e),
                None => Ok(map),
            }
        };

    match res {
        Ok(tensors) => (
            reply_tx,
            Ok(PrefetchedLayerRaw {
                tensors,
                total_bytes: job.total_bytes,
                _lease: job.lease,
            }),
        ),
        Err(e) => {
            // `job.lease` drops here, releasing reserved bytes immediately.
            drop(job.lease);
            (reply_tx, Err(e))
        }
    }
}

/// Hint glibc to return free heap pages back to the OS (`malloc_trim(0)` on Linux GNU;
/// safe no-op returning `false` on musl / Windows / macOS).
pub fn host_malloc_trim() -> bool {
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    {
        extern "C" {
            fn malloc_trim(pad: usize) -> std::ffi::c_int;
        }
        // SAFETY: `malloc_trim(0)` is a thread-safe glibc heap-trimming hint.
        unsafe { malloc_trim(0) != 0 }
    }
    #[cfg(not(all(target_os = "linux", target_env = "gnu")))]
    {
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn streaming_load_budget_raii_leases_and_non_blocking_denial() {
        let budget = Arc::new(StreamingLoadBudget::new(1024));
        assert_eq!(budget.limit_bytes(), 1024);
        assert_eq!(budget.available_bytes(), 1024);

        let l1 = budget.try_acquire(600).expect("600 <= 1024");
        assert_eq!(budget.in_flight_bytes(), 600);
        assert_eq!(budget.peak_bytes(), 600);
        assert!(budget.try_acquire(500).is_none(), "600+500 > 1024 must deny non-blocking");
        assert_eq!(budget.denied_count(), 1);

        let l2 = budget.try_acquire_arc(424).expect("600+424 == 1024");
        assert_eq!(budget.in_flight_bytes(), 1024);
        assert_eq!(budget.available_bytes(), 0);
        assert_eq!(budget.peak_bytes(), 1024);

        drop(l1);
        assert_eq!(budget.in_flight_bytes(), 424);
        assert_eq!(budget.available_bytes(), 600);

        l2.release();
        assert_eq!(budget.in_flight_bytes(), 0);
        assert_eq!(budget.available_bytes(), 1024);
        assert_eq!(budget.acquired_count(), 2);

        // Zero budget disables prefetch cleanly.
        let zero = Arc::new(StreamingLoadBudget::new(0));
        assert!(zero.try_acquire(1).is_none());
        assert_eq!(parse_prefetch_budget_gb_value(None), DEFAULT_LOAD_PREFETCH_BUDGET_BYTES);
        assert_eq!(parse_prefetch_budget_gb_value(Some("0")), 0);
        assert_eq!(parse_prefetch_budget_gb_value(Some("2")), 2 * 1024 * 1024 * 1024);
    }

    #[test]
    fn bounded_layer_raw_prefetch_roundtrip_and_sync_fallback() {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let dir = std::env::temp_dir().join(format!(
            "sm75_prefetch_test_{}_{nanos}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let file_path = dir.join("shard0.bin");
        let payload: Vec<u8> = (0..4096usize).map(|i| ((i * 17 + 3) & 0xFF) as u8).collect();
        std::fs::write(&file_path, &payload).unwrap();

        let budget = Arc::new(StreamingLoadBudget::new(4096));
        let prefetcher = BoundedLayerRawPrefetch::new(Arc::clone(&budget), 2);

        let reqs = vec![
            PrefetchTensorRequest {
                name: "t0".to_string(),
                path: file_path.clone(),
                file_offset: 0,
                byte_len: 1024,
                dtype: SafeDType::U8,
                shape: vec![1024],
            },
            PrefetchTensorRequest {
                name: "t1".to_string(),
                path: file_path.clone(),
                file_offset: 1024,
                byte_len: 2048,
                dtype: SafeDType::U8,
                shape: vec![2048],
            },
        ];
        let handle = prefetcher.submit_layer(reqs.clone());
        assert!(handle.was_admitted());

        // Second concurrent 3072 B layer exceeds 4096 B cap -> non-blocking denied (sync fallback).
        let denied = prefetcher.submit_layer(reqs);
        assert!(!denied.was_admitted());
        assert!(denied.take().is_none());

        let layer = handle.take().expect("admitted").expect("prefetch ok");
        assert_eq!(layer.len(), 2);
        assert_eq!(layer.total_bytes(), 3072);
        assert_eq!(layer.get_bytes("t0").unwrap(), &payload[0..1024]);
        assert_eq!(layer.get_bytes("t1").unwrap(), &payload[1024..3072]);
        assert_eq!(budget.in_flight_bytes(), 3072);

        drop(layer);
        assert_eq!(budget.in_flight_bytes(), 0);
        let _ = host_malloc_trim();
        let _ = std::fs::remove_dir_all(&dir);
    }
}
