//! GPU-resident backing for the first slots of the shared external DMA directory.
//! Each rank owns disjoint storage. Slot reservations protect writes until all
//! ranks finish, and restore pins prevent reuse while any island is reading.
use sm75_core::{KvBlockDmaOp, KvDmaDirection, Result, Sm75Error};
use sm75_cuda::{CudaEvent, CudaRuntime, CudaStream, DeviceBuffer};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;

/// Default chunk size (MiB) when chunked P2P pacing is enabled.
pub const DEFAULT_P2P_CHUNK_MIB: usize = 4;
/// Maximum allowed chunk size (MiB) from environment configuration.
pub const MAX_P2P_CHUNK_MIB: usize = 64;
/// Default byte alignment for chunk boundaries on CUDA DMA copies.
pub const DEFAULT_P2P_ALIGN_BYTES: usize = 256;
/// Default decode ITL slowdown threshold as a percentage of baseline (125% = 1.25x).
pub const DEFAULT_DECODE_ITL_RATIO_PCT: u64 = 125;

/// A single contiguous sub-range within a chunked P2P transfer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct P2pChunk {
    pub offset: usize,
    pub len: usize,
}

/// Configuration for opt-in chunked cross-island P2P pacing and decode-ITL protection.
///
/// Defaults preserve existing behavior (`chunk_bytes = 0`, unlimited bandwidth and credits).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct P2pPacingConfig {
    /// Maximum bytes per `cudaMemcpyPeerAsync` chunk. `0` disables chunking.
    pub chunk_bytes: usize,
    /// Power-of-two byte alignment for interior chunk boundaries.
    pub align_bytes: usize,
    /// Optional target bandwidth ceiling in MiB/s. `0` disables pacing delay.
    pub max_bandwidth_mib_per_sec: u64,
    /// Maximum concurrent in-flight P2P transfers holding a credit. `0` disables limit.
    pub max_inflight_transfers: usize,
    /// Trigger decode backpressure when observed ITL exceeds `baseline * ratio_pct / 100`.
    pub decode_itl_ratio_pct: u64,
}

impl Default for P2pPacingConfig {
    fn default() -> Self {
        Self {
            chunk_bytes: 0,
            align_bytes: DEFAULT_P2P_ALIGN_BYTES,
            max_bandwidth_mib_per_sec: 0,
            max_inflight_transfers: 0,
            decode_itl_ratio_pct: DEFAULT_DECODE_ITL_RATIO_PCT,
        }
    }
}

impl P2pPacingConfig {
    /// Load opt-in pacing settings from environment variables.
    ///
    /// - `SM75_P2P_CHUNK_MIB`: `0` (default, disabled) or `1..=64` (2-4 MiB recommended).
    /// - `SM75_DP_ACTIVE_MAX_MBPS`: `0` (default, unlimited) or target MiB/s cap.
    /// - `SM75_P2P_MAX_INFLIGHT`: `0` (default, unlimited) or max concurrent transfers.
    /// - `SM75_P2P_DECODE_ITL_RATIO_PCT`: ITL slowdown threshold percent (default `125`).
    pub fn from_env() -> Self {
        Self::from_lookup(|k| std::env::var(k).ok())
    }

    pub fn from_lookup(mut lookup: impl FnMut(&str) -> Option<String>) -> Self {
        let chunk_mib = lookup("SM75_P2P_CHUNK_MIB")
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(0)
            .min(MAX_P2P_CHUNK_MIB);
        let max_bandwidth_mib_per_sec = lookup("SM75_DP_ACTIVE_MAX_MBPS")
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(0);
        let max_inflight_transfers = lookup("SM75_P2P_MAX_INFLIGHT")
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(0);
        let decode_itl_ratio_pct = lookup("SM75_P2P_DECODE_ITL_RATIO_PCT")
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(DEFAULT_DECODE_ITL_RATIO_PCT)
            .max(100);
        Self {
            chunk_bytes: chunk_mib.saturating_mul(1024 * 1024),
            align_bytes: DEFAULT_P2P_ALIGN_BYTES,
            max_bandwidth_mib_per_sec,
            max_inflight_transfers,
            decode_itl_ratio_pct,
        }
    }

    /// Return a zero-allocation iterator splitting `total_bytes` starting at `base_offset`.
    pub fn iter_chunks(&self, base_offset: usize, total_bytes: usize) -> Result<P2pChunkIter> {
        P2pChunkIter::new(base_offset, total_bytes, self.chunk_bytes, self.align_bytes)
    }

    /// Materialize the chunk plan into a `Vec` (useful for tests and diagnostics).
    pub fn plan_chunks(&self, base_offset: usize, total_bytes: usize) -> Result<Vec<P2pChunk>> {
        Ok(self.iter_chunks(base_offset, total_bytes)?.collect())
    }
}

/// Zero-allocation stack iterator that splits a byte range into aligned P2P chunks.
#[derive(Debug, Clone, Copy)]
pub struct P2pChunkIter {
    base_offset: usize,
    total_bytes: usize,
    cursor: usize,
    step: usize,
    align: usize,
    single_shot: bool,
}

impl P2pChunkIter {
    pub fn new(
        base_offset: usize,
        total_bytes: usize,
        chunk_bytes: usize,
        align_bytes: usize,
    ) -> Result<Self> {
        if align_bytes == 0 || !align_bytes.is_power_of_two() {
            return Err(Sm75Error::InvalidConfig(
                "P2P chunk alignment must be a non-zero power of two".into(),
            ));
        }
        let single_shot = chunk_bytes == 0 || total_bytes <= chunk_bytes;
        let step = if single_shot {
            total_bytes
        } else {
            let aligned_down = chunk_bytes & !(align_bytes - 1);
            if aligned_down == 0 {
                align_bytes
            } else {
                aligned_down
            }
        };
        Ok(Self {
            base_offset,
            total_bytes,
            cursor: 0,
            step,
            align: align_bytes,
            single_shot,
        })
    }
}

impl Iterator for P2pChunkIter {
    type Item = P2pChunk;

    fn next(&mut self) -> Option<Self::Item> {
        if self.cursor >= self.total_bytes {
            return None;
        }
        let remaining = self.total_bytes - self.cursor;
        if self.single_shot {
            let chunk = P2pChunk {
                offset: self.cursor,
                len: remaining,
            };
            self.cursor = self.total_bytes;
            return Some(chunk);
        }
        // If starting on an unaligned base offset, emit a short prologue chunk
        // so all subsequent chunks begin at aligned addresses.
        let len = if self.cursor == 0 {
            let misalign = self.base_offset & (self.align - 1);
            if misalign != 0 {
                let to_align = self.align - misalign;
                remaining.min(to_align.min(self.step))
            } else {
                remaining.min(self.step)
            }
        } else {
            remaining.min(self.step)
        };
        let chunk = P2pChunk {
            offset: self.cursor,
            len,
        };
        self.cursor += len;
        Some(chunk)
    }
}

/// Snapshot of pacing controller counters for diagnostics and verification.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct P2pPacingSnapshot {
    pub active_decode_seqs: usize,
    pub inflight_transfers: usize,
    pub baseline_itl_us: u64,
    pub observed_itl_us: u64,
    pub total_bytes_planned: u64,
    pub total_chunks_planned: u64,
    pub total_deferred: u64,
    pub decode_backpressure_active: bool,
}

/// Lock-free, zero-allocation credit and decode-ITL backpressure controller
/// inspired by Mooncake TENT `qos_contract` and `receiver_credit`.
pub struct P2pPacingController {
    config: P2pPacingConfig,
    active_decode_seqs: AtomicUsize,
    inflight_transfers: AtomicUsize,
    baseline_itl_us: AtomicU64,
    observed_itl_us: AtomicU64,
    total_bytes_planned: AtomicU64,
    total_chunks_planned: AtomicU64,
    total_deferred: AtomicU64,
}

impl P2pPacingController {
    pub fn new(config: P2pPacingConfig) -> Self {
        Self {
            config,
            active_decode_seqs: AtomicUsize::new(0),
            inflight_transfers: AtomicUsize::new(0),
            baseline_itl_us: AtomicU64::new(0),
            observed_itl_us: AtomicU64::new(0),
            total_bytes_planned: AtomicU64::new(0),
            total_chunks_planned: AtomicU64::new(0),
            total_deferred: AtomicU64::new(0),
        }
    }

    pub fn config(&self) -> P2pPacingConfig {
        self.config
    }

    pub fn set_active_decode_seqs(&self, count: usize) {
        self.active_decode_seqs.store(count, Ordering::Release);
    }

    pub fn set_baseline_decode_itl_us(&self, baseline_us: u64) {
        self.baseline_itl_us.store(baseline_us, Ordering::Release);
    }

    pub fn record_decode_itl_us(&self, observed_us: u64) {
        self.observed_itl_us.store(observed_us, Ordering::Release);
    }

    /// Return `true` when active decodes exist and observed ITL exceeds the configured threshold.
    pub fn decode_backpressure_active(&self) -> bool {
        if self.active_decode_seqs.load(Ordering::Acquire) == 0 {
            return false;
        }
        let baseline = self.baseline_itl_us.load(Ordering::Acquire);
        if baseline == 0 {
            return false;
        }
        let observed = self.observed_itl_us.load(Ordering::Acquire);
        let threshold = (baseline as u128)
            .saturating_mul(self.config.decode_itl_ratio_pct as u128)
            / 100;
        (observed as u128) > threshold
    }

    /// Attempt to acquire an in-flight transfer credit without blocking.
    ///
    /// Returns `None` if source-island decode backpressure is active or the
    /// concurrent credit limit is exhausted.
    pub fn try_acquire_credit(&self) -> Option<P2pTransferCredit<'_>> {
        if self.decode_backpressure_active() {
            self.total_deferred.fetch_add(1, Ordering::Relaxed);
            return None;
        }
        let limit = self.config.max_inflight_transfers;
        if limit == 0 {
            self.inflight_transfers.fetch_add(1, Ordering::AcqRel);
            return Some(P2pTransferCredit { controller: self });
        }
        let mut current = self.inflight_transfers.load(Ordering::Acquire);
        loop {
            if current >= limit {
                self.total_deferred.fetch_add(1, Ordering::Relaxed);
                return None;
            }
            match self.inflight_transfers.compare_exchange_weak(
                current,
                current + 1,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => return Some(P2pTransferCredit { controller: self }),
                Err(next) => current = next,
            }
        }
    }

    /// Compute an optional inter-chunk pacing interval from the configured bandwidth cap.
    ///
    /// Doubles the interval while active decode backpressure is engaged.
    pub fn pacing_delay_for_chunk(&self, chunk_bytes: usize) -> Option<Duration> {
        let cap_mib_s = self.config.max_bandwidth_mib_per_sec;
        if cap_mib_s == 0 || chunk_bytes == 0 {
            return None;
        }
        let bytes_per_sec = (cap_mib_s as u128).saturating_mul(1024 * 1024);
        let mut nanos = (chunk_bytes as u128)
            .saturating_mul(1_000_000_000)
            .div_ceil(bytes_per_sec);
        if self.decode_backpressure_active() {
            nanos = nanos.saturating_mul(2);
        }
        let capped = nanos.min(u64::MAX as u128) as u64;
        Some(Duration::from_nanos(capped))
    }

    pub fn record_transfer(&self, bytes: usize, chunks: usize) {
        self.total_bytes_planned
            .fetch_add(bytes as u64, Ordering::Relaxed);
        self.total_chunks_planned
            .fetch_add(chunks as u64, Ordering::Relaxed);
    }

    pub fn snapshot(&self) -> P2pPacingSnapshot {
        P2pPacingSnapshot {
            active_decode_seqs: self.active_decode_seqs.load(Ordering::Acquire),
            inflight_transfers: self.inflight_transfers.load(Ordering::Acquire),
            baseline_itl_us: self.baseline_itl_us.load(Ordering::Acquire),
            observed_itl_us: self.observed_itl_us.load(Ordering::Acquire),
            total_bytes_planned: self.total_bytes_planned.load(Ordering::Relaxed),
            total_chunks_planned: self.total_chunks_planned.load(Ordering::Relaxed),
            total_deferred: self.total_deferred.load(Ordering::Relaxed),
            decode_backpressure_active: self.decode_backpressure_active(),
        }
    }
}

/// RAII guard releasing an acquired P2P transfer credit on drop.
pub struct P2pTransferCredit<'a> {
    controller: &'a P2pPacingController,
}

impl Drop for P2pTransferCredit<'_> {
    fn drop(&mut self) {
        self.controller
            .inflight_transfers
            .fetch_sub(1, Ordering::AcqRel);
    }
}

pub struct PeerKv {
    buffers: Vec<(i32, DeviceBuffer)>,
}

impl PeerKv {
    pub fn allocate(rt: &Arc<CudaRuntime>, devices: &[i32], bytes: usize) -> Result<Arc<Self>> {
        if devices.len() < 2
            || bytes == 0
            || (!rt.is_mock() && !sm75_cuda::p2p::has_cuda_memcpy_peer_async())
        {
            return Err(Sm75Error::CapacityUnavailable("peer KV unavailable".into()));
        }
        let original = rt.current_device()?;
        let result = (|| {
            let mut buffers = Vec::new();
            for &dev in devices {
                for &other in devices {
                    if dev != other {
                        if !rt.can_access_peer(dev, other)? {
                            return Err(Sm75Error::CapacityUnavailable(
                                "missing peer KV link".into(),
                            ));
                        }
                        rt.enable_peer_access(dev, other)?;
                    }
                }
                rt.set_device(dev)?;
                buffers.push((dev, rt.alloc_device(bytes)?));
            }
            Ok(Arc::new(Self { buffers }))
        })();
        rt.set_device(original)?;
        result
    }
}

pub(crate) struct RankCopy {
    tier: Arc<PeerKv>,
    device: i32,
    stream: CudaStream,
    ready: CudaEvent,
    done: CudaEvent,
    pacing: P2pPacingConfig,
}

impl RankCopy {
    pub(crate) fn new(tier: Arc<PeerKv>, rt: &Arc<CudaRuntime>, device: i32) -> Result<Self> {
        Self::with_pacing(tier, rt, device, P2pPacingConfig::from_env())
    }

    pub(crate) fn with_pacing(
        tier: Arc<PeerKv>,
        rt: &Arc<CudaRuntime>,
        device: i32,
        pacing: P2pPacingConfig,
    ) -> Result<Self> {
        rt.set_device(device)?;
        Ok(Self {
            tier,
            device,
            stream: rt.create_copy_stream()?,
            ready: rt.create_event()?,
            done: rt.create_event()?,
            pacing,
        })
    }

    pub(crate) fn begin(&self, compute: &CudaStream) -> Result<()> {
        self.ready.record(compute)?;
        self.stream.wait_event(&self.ready)
    }

    pub(crate) fn finish(&self, compute: &CudaStream) -> Result<()> {
        self.done.record(&self.stream)?;
        compute.wait_event(&self.done)
    }

    // SAFETY: the caller holds a directory reservation or a restore pin and
    // supplies only validated live device ranges for this rank's KV page.
    pub(crate) unsafe fn transfer(
        &self,
        ops: &[KvBlockDmaOp],
        payload: usize,
        blocks: u64,
        segments: impl Iterator<Item = (*mut u8, usize)>,
    ) -> Result<usize> {
        let first = &ops[0];
        let capacity = self.tier.buffers[0]
            .1
            .len()
            .checked_div(payload)
            .unwrap_or(0);
        if capacity == 0 {
            return Ok(0);
        }
        let Some((owner, buf)) = self.tier.buffers.get(first.cpu_slot_idx / capacity) else {
            return Ok(0);
        };
        let local = first.cpu_slot_idx % capacity;
        let direction = first.direction;
        // Use a layer-major slab so a contiguous run needs one DMA per tensor.
        let count = ops
            .iter()
            .take(capacity - local)
            .enumerate()
            .take_while(|(i, op)| {
                op.direction == direction
                    && op.byte_len == first.byte_len
                    && op.host_ptr_addr != 0
                    && op.gpu_block_id >= 0
                    && (op.gpu_block_id as u64) < blocks
                    && first.gpu_block_id as usize + i == op.gpu_block_id as usize
                    && first.cpu_slot_idx.checked_add(*i) == Some(op.cpu_slot_idx)
            })
            .count();
        if count == 0 {
            return Err(Sm75Error::InvalidConfig("invalid peer KV range".into()));
        }
        let base = buf.raw_mut_ptr().cast::<u8>();
        let rt = self.stream.runtime();
        let mut off = 0;
        for (ptr, len) in segments {
            if len > payload - off {
                return Err(Sm75Error::Internal("peer KV segment overflow".into()));
            }
            let cache = (base.add(off * capacity + local * len).cast(), *owner);
            let live = (ptr.cast(), self.device);
            let (dst, src) = match direction {
                KvDmaDirection::GpuToCpu => (cache, live),
                KvDmaDirection::CpuToGpu => (live, cache),
            };
            if owner == &self.device {
                rt.memcpy_d2d_async(dst.0, src.0, len * count, &self.stream)?;
            } else {
                let total = len * count;
                for chunk in self.pacing.iter_chunks(src.0 as usize, total)? {
                    let dst_ptr = dst.0.cast::<u8>().add(chunk.offset).cast();
                    let src_ptr = src.0.cast::<u8>().add(chunk.offset).cast();
                    rt.memcpy_peer_async(
                        (dst_ptr, dst.1),
                        (src_ptr, src.1),
                        chunk.len,
                        &self.stream,
                    )?;
                }
            }
            off += len;
        }
        if off != payload {
            return Err(Sm75Error::Internal("incomplete peer KV page".into()));
        }
        Ok(count)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn roundtrip(rt: Arc<CudaRuntime>) -> Result<()> {
        let tier = PeerKv::allocate(&rt, &[0, 1], 4096)?;
        let input = (0..4096).map(|i| (i * 13) as u8).collect::<Vec<_>>();
        for dev in [0, 1] {
            let rank = RankCopy::new(tier.clone(), &rt, dev)?;
            let compute = rt.create_stream()?;
            let mut page = rt.alloc_device(4096)?;
            if dev == 0 {
                page.copy_from_host(&input)?;
            }
            let dir = if dev == 0 {
                KvDmaDirection::GpuToCpu
            } else {
                KvDmaDirection::CpuToGpu
            };
            rank.begin(&compute)?;
            unsafe {
                let p = page.as_mut_ptr().cast::<u8>();
                let ops: Vec<_> = (0..5)
                    .map(|i| KvBlockDmaOp {
                        direction: dir,
                        gpu_block_id: i,
                        cpu_slot_idx: i as usize,
                        byte_len: 2048,
                        host_ptr_addr: 1,
                        block_hash: i as u64,
                    })
                    .collect();
                let segments = [(p, 512), (p.add(1024), 1536)];
                assert_eq!(rank.transfer(&ops, 2048, 5, segments.into_iter())?, 2);
                assert_eq!(rank.transfer(&ops[4..], 2048, 5, std::iter::empty())?, 0);
            }
            rank.finish(&compute)?;
            compute.synchronize()?;
            if dev == 1 {
                let mut out = vec![0; 4096];
                page.copy_to_host(&mut out)?;
                assert_eq!(out, input);
            }
        }
        Ok(())
    }

    #[test]
    fn mock_peer_slots() -> Result<()> {
        roundtrip(CudaRuntime::new_mock(2, 1 << 20))
    }

    #[test]
    #[ignore = "requires two peer-connected CUDA devices"]
    fn real_peer_slots() -> Result<()> {
        roundtrip(CudaRuntime::new_real()?)
    }
}

// An immutable, device-local prefix per island and TP rank. The source only
// publishes at prefill boundaries. A busy snapshot is skipped, never waited on
// by a publisher. Reads use the destination's own low-priority stream.
use std::sync::Mutex;

struct Published {
    key: String,
    tokens: u32,
    bytes: usize,
    ready: CudaEvent,
}

/// Active GPU cache keys bind a prefix digest to one source island and publication generation.
/// The source island is the index in the topology's ordered device list for each TP rank.
pub fn active_snapshot_key_parts(key: &str) -> Option<(usize, &str)> {
    let mut parts = key.strip_prefix("gpu:")?.splitn(4, ':');
    let source = parts.next()?.parse::<usize>().ok()?;
    let _epoch = parts.next()?.parse::<u64>().ok()?;
    let _seq_id = parts.next()?.parse::<u64>().ok()?;
    let digest = parts.next()?;
    (!digest.is_empty() && !digest.contains(':')).then_some((source, digest))
}

pub struct ActiveTier {
    storage: Arc<PeerKv>,
    slots: Vec<Mutex<Option<Published>>>,
    // The coordinator commits this directory entry only after every TP rank
    // accepts the same publication generation. Only its rank-0 tier is queried.
    committed: Vec<Mutex<Option<String>>>,
}

impl ActiveTier {
    pub fn allocate(rt: &Arc<CudaRuntime>, devices: &[i32], bytes: usize) -> Result<Arc<Self>> {
        Ok(Arc::new(Self {
            storage: PeerKv::allocate(rt, devices, bytes)?,
            slots: devices.iter().map(|_| Mutex::new(None)).collect(),
            committed: devices.iter().map(|_| Mutex::new(None)).collect(),
        }))
    }

    /// Expose rank-0 routing metadata only after all TP workers acknowledge.
    /// Readers wait on each rank's CUDA event and revalidate the exact key.
    pub fn commit(&self, key: &str) -> bool {
        let Some((source, _)) = active_snapshot_key_parts(key) else {
            return false;
        };
        let Some(slot) = self.slots.get(source) else {
            return false;
        };
        let Ok(guard) = slot.try_lock() else {
            return false;
        };
        if !guard.as_ref().is_some_and(|entry| entry.key == key) {
            return false;
        }
        let Ok(mut committed) = self.committed[source].try_lock() else {
            return false;
        };
        *committed = Some(key.to_owned());
        true
    }

    pub fn candidates(&self) -> Vec<(String, u32)> {
        self.slots
            .iter()
            .zip(&self.committed)
            .filter_map(|(slot, committed)| {
                let guard = slot.try_lock().ok()?;
                let entry = guard.as_ref()?;
                let published = committed.try_lock().ok()?;
                (published.as_ref() == Some(&entry.key))
                    .then(|| (entry.key.clone(), entry.tokens))
            })
            .collect()
    }
}

pub(crate) struct ActiveCopy {
    tier: Arc<ActiveTier>,
    device: i32,
    stream: CudaStream,
    prior: CudaEvent,
    pacing: P2pPacingConfig,
}

// Only model runners construct layouts, after validating block and state IDs.
#[derive(Default)]
pub(crate) struct Layout {
    segments: Vec<(*mut std::ffi::c_void, usize)>,
    bytes: usize,
}

impl Layout {
    pub(crate) fn slice(&mut self, buf: &DeviceBuffer, off: usize, bytes: usize) -> Result<()> {
        if off > buf.len() || bytes > buf.len() - off {
            return Err(Sm75Error::InvalidConfig(
                "prefix tensor exceeds allocation".into(),
            ));
        }
        self.raw(
            buf.raw_mut_ptr().cast::<u8>().wrapping_add(off).cast(),
            bytes,
        )
    }

    pub(crate) fn raw(&mut self, ptr: *mut std::ffi::c_void, bytes: usize) -> Result<()> {
        if ptr.is_null() || bytes == 0 {
            return Err(Sm75Error::InvalidConfig("invalid prefix tensor".into()));
        }
        self.bytes = self
            .bytes
            .checked_add(bytes)
            .ok_or_else(|| Sm75Error::InvalidConfig("prefix too large".into()))?;
        self.segments.push((ptr, bytes));
        Ok(())
    }

    pub(crate) fn pages(&mut self, buf: &DeviceBuffer, ids: &[i32], page: usize) -> Result<()> {
        let mut rest = ids;
        while let Some(&first) = rest.first() {
            if first < 0 || page == 0 || first as usize >= buf.len() / page {
                return Err(Sm75Error::InvalidConfig("invalid active KV page".into()));
            }
            let count = rest
                .iter()
                .enumerate()
                .take_while(|(i, id)| **id as usize == first as usize + i)
                .count();
            self.slice(
                buf,
                first as usize * page,
                count
                    .checked_mul(page)
                    .ok_or_else(|| Sm75Error::InvalidConfig("KV run overflow".into()))?,
            )?;
            rest = &rest[count..];
        }
        Ok(())
    }
}

impl ActiveCopy {
    pub(crate) fn new(tier: Arc<ActiveTier>, rt: &Arc<CudaRuntime>, device: i32) -> Result<Self> {
        Self::with_pacing(tier, rt, device, P2pPacingConfig::from_env())
    }

    pub(crate) fn with_pacing(
        tier: Arc<ActiveTier>,
        rt: &Arc<CudaRuntime>,
        device: i32,
        pacing: P2pPacingConfig,
    ) -> Result<Self> {
        rt.set_device(device)?;
        Ok(Self {
            tier,
            device,
            stream: rt.create_copy_stream()?,
            prior: rt.create_event()?,
            pacing,
        })
    }

    // SAFETY: all layout ranges must be valid on this device and remain live
    // through the next compute stream fence. A read layout must be writable.
    // The owning rank serializes transfers, including reuse of the prior event.
    pub(crate) unsafe fn transfer(
        &self,
        compute: &CudaStream,
        key: &str,
        tokens: u32,
        layout: Layout,
        publish: bool,
    ) -> Result<bool> {
        let rt = compute.runtime();
        rt.set_device(self.device)?;
        let Some((source, _)) = active_snapshot_key_parts(key) else {
            return Ok(false);
        };
        for (index, ((owner, slab), state)) in self
            .tier
            .storage
            .buffers
            .iter()
            .zip(&self.tier.slots)
            .enumerate()
        {
            // Never select another source independently on this rank, even when it
            // holds the same digest. A missing generation yields an all-rank miss.
            if index != source
                || (publish && *owner != self.device)
                || layout.bytes > slab.len()
                || layout.bytes == 0
            {
                continue;
            }
            let Ok(mut guard) = state.try_lock() else {
                continue;
            };
            if publish {
                if let Some(prev) = guard.as_ref() {
                    if prev.key == key {
                        return Ok(true);
                    }
                    if !prev.ready.query_ready()? {
                        return Ok(false);
                    }
                }
                // The previous publication has completed and all readers released
                // their leases. Its event can now describe the next generation.
                let ready = match guard.take() {
                    Some(prev) => prev.ready,
                    None => rt.create_event()?,
                };
                let mut off = 0;
                // Stream order seals a consistent snapshot before mutable
                // recurrent state or a SWA ring can be reused by decode.
                for &(src, len) in &layout.segments {
                    let dst = slab.raw_mut_ptr().cast::<u8>().add(off).cast();
                    rt.memcpy_d2d_async(dst, src, len, compute)?;
                    off += len;
                }
                ready.record(compute)?;
                *guard = Some(Published {
                    key: key.into(),
                    tokens,
                    bytes: layout.bytes,
                    ready,
                });
                return Ok(true);
            }
            let Some(entry) = guard.as_ref() else {
                continue;
            };
            if entry.key != key || entry.tokens != tokens || entry.bytes != layout.bytes {
                continue;
            }
            self.prior.record(compute)?;
            self.stream.wait_event(&self.prior)?;
            self.stream.wait_event(&entry.ready)?;
            let mut off = 0;
            let result: Result<()> = (|| {
                for &(dst, len) in &layout.segments {
                    let src = slab.as_ptr().cast::<u8>().add(off).cast();
                    if *owner == self.device {
                        rt.memcpy_d2d_async(dst, src, len, &self.stream)?;
                    } else {
                        for chunk in self.pacing.iter_chunks(src as usize, len)? {
                            let dst_ptr = dst.cast::<u8>().add(chunk.offset).cast();
                            let src_ptr = src.cast::<u8>().add(chunk.offset).cast();
                            rt.memcpy_peer_async(
                                (dst_ptr, self.device),
                                (src_ptr, *owner),
                                chunk.len,
                                &self.stream,
                            )?;
                        }
                    }
                    off += len;
                }
                Ok(())
            })();
            // Drain partial submissions too, before releasing the read lease.
            self.stream.synchronize()?;
            result?;
            // Diagnostic only: compare the complete immutable source snapshot
            // with every restored target segment while holding the read lease.
            // D2H validation is deliberately disabled in normal inference.
            if std::env::var("SM75_VERIFY_ACTIVE_SNAPSHOT").ok().as_deref() == Some("1") {
                let mut expected = vec![0u8; off];
                let mut actual = vec![0u8; off];
                rt.set_device(*owner)?;
                let source_read = slab.copy_to_host(&mut expected);
                let reset_device = rt.set_device(self.device);
                source_read?;
                reset_device?;
                let check: Result<()> = (|| {
                    let mut offset = 0;
                    for &(dst, len) in &layout.segments {
                        rt.memcpy_d2h_async(
                            &mut actual[offset..offset + len],
                            dst.cast_const(),
                            &self.stream,
                        )?;
                        offset += len;
                    }
                    Ok(())
                })();
                // Always drain the enqueued host writes before dropping actual.
                let drained = self.stream.synchronize();
                check?;
                drained?;
                if expected != actual {
                    let first_difference = expected.iter().zip(&actual).position(|(a, b)| a != b);
                    tracing::error!(source = *owner, target = self.device, tokens, bytes = off,
                        ?first_difference, "active GPU snapshot byte verification failed");
                    return Ok(false);
                }
                tracing::info!(source = *owner, target = self.device, tokens, bytes = off,
                    "verified active GPU snapshot bytes");
            }
            tracing::info!(
                source = *owner,
                target = self.device,
                tokens,
                bytes = off,
                "restored active GPU prefix"
            );
            return Ok(true);
        }
        Ok(false)
    }
}

#[cfg(test)]
mod active_tests {
    use super::*;

    fn roundtrip(rt: Arc<CudaRuntime>) -> Result<()> {
        let tier = ActiveTier::allocate(&rt, &[0, 1], 512)?;
        let source = ActiveCopy::new(tier.clone(), &rt, 0)?;
        let stream = rt.create_stream()?;
        let mut kv = rt.alloc_device(512)?;
        let mut state = rt.alloc_device(128)?;
        kv.copy_from_host(&[vec![3; 128], vec![5; 128], vec![7; 128], vec![9; 128]].concat())?;
        state.copy_from_host(&[11; 128])?;
        let source_layout = |kv: &DeviceBuffer, state: &DeviceBuffer| -> Result<Layout> {
            let mut layout = Layout::default();
            layout.pages(kv, &[2, 0, 1], 128)?;
            layout.slice(state, 0, 128)?;
            Ok(layout)
        };
        {
            let _reader = tier.slots[0].lock().unwrap();
            assert!(!unsafe { source.transfer(&stream, "gpu:0:1:1:first", 32, source_layout(&kv, &state)?, true)? });
        }
        assert!(unsafe { source.transfer(&stream, "gpu:0:1:1:first", 32, source_layout(&kv, &state)?, true)? });
        assert!(tier.candidates().is_empty(), "uncommitted rank metadata must stay hidden");
        assert!(tier.commit("gpu:0:1:1:first"));
        assert_eq!(tier.candidates(), vec![("gpu:0:1:1:first".to_string(), 32)]);
        // A later decode may overwrite the source state immediately.
        state.zero_async(&stream)?;
        kv.zero_async(&stream)?;
        let dest = ActiveCopy::new(tier.clone(), &rt, 1)?;
        let compute = rt.create_stream()?;
        let out = rt.alloc_device(512)?;
        let destination = || -> Result<Layout> {
            let mut layout = Layout::default();
            layout.pages(&out, &[0, 1, 2, 3], 128)?;
            Ok(layout)
        };
        assert!(!unsafe { dest.transfer(&compute, "gpu:0:1:1:other", 32, destination()?, false)? });
        assert!(!unsafe { dest.transfer(&compute, "gpu:0:1:1:first", 64, destination()?, false)? });
        assert!(unsafe { dest.transfer(&compute, "gpu:0:1:1:first", 32, destination()?, false)? });
        let mut bytes = vec![0; 512];
        out.copy_to_host(&mut bytes)?;
        assert_eq!(
            bytes,
            [vec![7; 128], vec![3; 128], vec![5; 128], vec![11; 128]].concat()
        );
        // A second island with the same digest cannot substitute for the chosen source.
        assert!(!unsafe { dest.transfer(&compute, "gpu:0:2:2:first", 32, destination()?, true)? });
        assert!(unsafe { dest.transfer(&compute, "gpu:1:1:1:first", 32, destination()?, true)? });
        assert!(tier.commit("gpu:1:1:1:first"));
        {
            let _reader = tier.slots[0].lock().unwrap();
            assert!(!unsafe { dest.transfer(&compute, "gpu:0:1:1:first", 32, destination()?, false)? });
            assert!(unsafe { dest.transfer(&compute, "gpu:1:1:1:first", 32, destination()?, false)? });
        }
        // A replacement hides the old generation until the new all-rank commit.
        assert!(unsafe { source.transfer(&stream, "gpu:0:2:2:first", 32, source_layout(&kv, &state)?, true)? });
        assert!(!tier.commit("gpu:0:1:1:first"));
        assert!(!unsafe { dest.transfer(&compute, "gpu:0:1:1:first", 32, destination()?, false)? });
        assert_eq!(tier.candidates(), vec![("gpu:1:1:1:first".to_string(), 32)]);
        assert!(tier.commit("gpu:0:2:2:first"));
        assert_eq!(tier.candidates().len(), 2);
        // A reused event must order the new generation, not the previous payload.
        assert!(unsafe { dest.transfer(&compute, "gpu:0:2:2:first", 32, destination()?, false)? });
        out.copy_to_host(&mut bytes)?;
        assert_eq!(bytes, vec![0; 512]);
        assert!(active_snapshot_key_parts("gpu:first").is_none());
        assert_eq!(active_snapshot_key_parts("gpu:1:2:3:first"), Some((1, "first")));
        assert!(Layout::default().pages(&out, &[-1], 128).is_err());
        assert!(Layout::default().pages(&out, &[3, 4], 128).is_err());
        rt.set_device(0)?;
        stream.synchronize()
    }

    #[test]
    fn active_snapshot_is_immutable_and_nonblocking() -> Result<()> {
        roundtrip(CudaRuntime::new_mock(2, 1 << 20))
    }

    #[test]
    #[ignore = "requires two peer-connected CUDA devices"]
    fn real_active_snapshot() -> Result<()> {
        roundtrip(CudaRuntime::new_real()?)
    }
}

#[cfg(test)]
mod pacing_tests {
    use super::*;

    fn assert_exact_coverage(chunks: &[P2pChunk], total: usize) {
        if total == 0 {
            assert!(chunks.is_empty());
            return;
        }
        assert!(!chunks.is_empty());
        let mut expected_off = 0usize;
        for chunk in chunks {
            assert!(chunk.len > 0, "chunk length must be positive");
            assert_eq!(chunk.offset, expected_off, "chunks must be contiguous");
            expected_off = expected_off.checked_add(chunk.len).unwrap();
        }
        assert_eq!(expected_off, total, "chunks must cover exact byte range");
    }

    #[test]
    fn zero_and_small_transfers() -> Result<()> {
        let cfg = P2pPacingConfig {
            chunk_bytes: 4 * 1024 * 1024,
            align_bytes: DEFAULT_P2P_ALIGN_BYTES,
            ..Default::default()
        };
        assert_exact_coverage(&cfg.plan_chunks(0, 0)?, 0);
        assert_exact_coverage(&cfg.plan_chunks(17, 0)?, 0);

        let small = cfg.plan_chunks(0, 1024)?;
        assert_eq!(small, vec![P2pChunk { offset: 0, len: 1024 }]);
        assert_exact_coverage(&small, 1024);

        let exact = cfg.plan_chunks(0, 4 * 1024 * 1024)?;
        assert_eq!(
            exact,
            vec![P2pChunk {
                offset: 0,
                len: 4 * 1024 * 1024
            }]
        );
        assert_exact_coverage(&exact, 4 * 1024 * 1024);

        let disabled = P2pPacingConfig::default();
        let big = 70 * 1024 * 1024;
        assert_eq!(
            disabled.plan_chunks(0, big)?,
            vec![P2pChunk { offset: 0, len: big }]
        );
        Ok(())
    }

    #[test]
    fn splits_70_mib_transfer_into_aligned_chunks() -> Result<()> {
        let total_70_mib = 70 * 1024 * 1024;
        for chunk_mib in [2usize, 3, 4] {
            let chunk_bytes = chunk_mib * 1024 * 1024;
            let cfg = P2pPacingConfig {
                chunk_bytes,
                align_bytes: 4096,
                ..Default::default()
            };
            let chunks = cfg.plan_chunks(0, total_70_mib)?;
            assert_exact_coverage(&chunks, total_70_mib);
            let expected_count = total_70_mib.div_ceil(chunk_bytes);
            assert_eq!(chunks.len(), expected_count);
            for (i, c) in chunks.iter().enumerate() {
                assert_eq!(c.offset % 4096, 0);
                assert!(c.len <= chunk_bytes);
                if i + 1 < chunks.len() {
                    assert_eq!(c.len, chunk_bytes);
                }
            }
        }

        // Unaligned total matching Qwen3.8 cross-island ~69.94 MiB per rank transfer.
        let q38_bytes = 73_337_500usize;
        let cfg = P2pPacingConfig {
            chunk_bytes: 4 * 1024 * 1024,
            align_bytes: 256,
            ..Default::default()
        };
        let chunks = cfg.plan_chunks(0, q38_bytes)?;
        assert_exact_coverage(&chunks, q38_bytes);
        assert_eq!(chunks.len(), 18);
        assert_eq!(chunks.last().unwrap().len, q38_bytes - 17 * 4 * 1024 * 1024);
        Ok(())
    }

    #[test]
    fn unaligned_base_emits_prologue_and_aligns_interior_chunks() -> Result<()> {
        let base = 13usize;
        let total = 10_000usize;
        let cfg = P2pPacingConfig {
            chunk_bytes: 2048,
            align_bytes: 256,
            ..Default::default()
        };
        let chunks = cfg.plan_chunks(base, total)?;
        assert_exact_coverage(&chunks, total);
        assert_eq!((base + chunks[0].offset + chunks[0].len) % 256, 0);
        for c in &chunks[1..chunks.len() - 1] {
            assert_eq!((base + c.offset) % 256, 0);
            assert_eq!(c.len, 2048);
        }
        assert_eq!((base + chunks.last().unwrap().offset) % 256, 0);
        Ok(())
    }

    #[test]
    fn rejects_invalid_alignment_and_rounds_chunk_down() -> Result<()> {
        for bad in [0usize, 3, 100, 255] {
            let err = P2pChunkIter::new(0, 4096, 1024, bad).unwrap_err();
            assert!(err.to_string().contains("power of two"));
        }
        // Non-multiple chunk_bytes rounds down to align_bytes.
        let cfg = P2pPacingConfig {
            chunk_bytes: 1000,
            align_bytes: 256,
            ..Default::default()
        };
        let chunks = cfg.plan_chunks(0, 2048)?;
        assert_exact_coverage(&chunks, 2048);
        assert_eq!(chunks[0].len, 768);
        assert_eq!(chunks[1].len, 768);
        assert_eq!(chunks[2].len, 512);
        Ok(())
    }

    #[test]
    fn env_lookup_defaults_and_clamping() {
        let default_cfg = P2pPacingConfig::from_lookup(|_| None);
        assert_eq!(default_cfg, P2pPacingConfig::default());

        let custom = P2pPacingConfig::from_lookup(|k| match k {
            "SM75_P2P_CHUNK_MIB" => Some("4".into()),
            "SM75_DP_ACTIVE_MAX_MBPS" => Some("1024".into()),
            "SM75_P2P_MAX_INFLIGHT" => Some("1".into()),
            "SM75_P2P_DECODE_ITL_RATIO_PCT" => Some("130".into()),
            _ => None,
        });
        assert_eq!(custom.chunk_bytes, 4 * 1024 * 1024);
        assert_eq!(custom.max_bandwidth_mib_per_sec, 1024);
        assert_eq!(custom.max_inflight_transfers, 1);
        assert_eq!(custom.decode_itl_ratio_pct, 130);

        let clamped = P2pPacingConfig::from_lookup(|k| match k {
            "SM75_P2P_CHUNK_MIB" => Some("999".into()),
            "SM75_P2P_DECODE_ITL_RATIO_PCT" => Some("50".into()),
            _ => None,
        });
        assert_eq!(clamped.chunk_bytes, MAX_P2P_CHUNK_MIB * 1024 * 1024);
        assert_eq!(clamped.decode_itl_ratio_pct, 100);
    }

    #[test]
    fn credit_gating_and_decode_backpressure() {
        let cfg = P2pPacingConfig {
            chunk_bytes: 4 * 1024 * 1024,
            align_bytes: DEFAULT_P2P_ALIGN_BYTES,
            max_bandwidth_mib_per_sec: 1024,
            max_inflight_transfers: 2,
            decode_itl_ratio_pct: 125,
        };
        let ctrl = P2pPacingController::new(cfg);

        // Credit limit enforces at most 2 concurrent transfers and releases on drop.
        let c1 = ctrl.try_acquire_credit().expect("first credit");
        let c2 = ctrl.try_acquire_credit().expect("second credit");
        assert!(ctrl.try_acquire_credit().is_none(), "third credit blocked");
        assert_eq!(ctrl.snapshot().total_deferred, 1);
        drop(c1);
        let c3 = ctrl.try_acquire_credit().expect("credit released on drop");
        assert_eq!(ctrl.snapshot().inflight_transfers, 2);
        drop(c2);
        drop(c3);
        assert_eq!(ctrl.snapshot().inflight_transfers, 0);

        // Without active decodes or baseline, high ITL does not engage backpressure.
        ctrl.set_baseline_decode_itl_us(10_000);
        ctrl.record_decode_itl_us(20_000);
        assert!(!ctrl.decode_backpressure_active());

        // Active decode at threshold (125% = 12_500 us) is allowed; strictly above triggers.
        ctrl.set_active_decode_seqs(1);
        ctrl.record_decode_itl_us(12_500);
        assert!(!ctrl.decode_backpressure_active());
        assert!(ctrl.try_acquire_credit().is_some());

        ctrl.record_decode_itl_us(12_501);
        assert!(ctrl.decode_backpressure_active());
        assert!(ctrl.try_acquire_credit().is_none());
        assert_eq!(ctrl.snapshot().total_deferred, 2);

        // Bandwidth pacing delay doubles under decode backpressure.
        let normal_delay = {
            ctrl.record_decode_itl_us(10_000);
            ctrl.pacing_delay_for_chunk(4 * 1024 * 1024).unwrap()
        };
        let pressured_delay = {
            ctrl.record_decode_itl_us(15_000);
            ctrl.pacing_delay_for_chunk(4 * 1024 * 1024).unwrap()
        };
        assert_eq!(pressured_delay, normal_delay * 2);

        ctrl.record_transfer(70 * 1024 * 1024, 18);
        let snap = ctrl.snapshot();
        assert_eq!(snap.total_bytes_planned, 70 * 1024 * 1024);
        assert_eq!(snap.total_chunks_planned, 18);
    }

    #[test]
    fn mock_chunked_rank_and_active_copy_roundtrip() -> Result<()> {
        let rt = CudaRuntime::new_mock(2, 1 << 20);
        let pacing = P2pPacingConfig {
            chunk_bytes: 512,
            align_bytes: 256,
            ..Default::default()
        };

        // RankCopy chunked peer roundtrip
        let tier = PeerKv::allocate(&rt, &[0, 1], 4096)?;
        let input = (0..4096).map(|i| (i * 29 + 7) as u8).collect::<Vec<_>>();
        for dev in [0, 1] {
            let rank = RankCopy::with_pacing(tier.clone(), &rt, dev, pacing)?;
            let compute = rt.create_stream()?;
            let mut page = rt.alloc_device(4096)?;
            if dev == 0 {
                page.copy_from_host(&input)?;
            }
            let dir = if dev == 0 {
                KvDmaDirection::GpuToCpu
            } else {
                KvDmaDirection::CpuToGpu
            };
            rank.begin(&compute)?;
            unsafe {
                let p = page.as_mut_ptr().cast::<u8>();
                let ops: Vec<_> = (0..2)
                    .map(|i| KvBlockDmaOp {
                        direction: dir,
                        gpu_block_id: i,
                        cpu_slot_idx: i as usize,
                        byte_len: 2048,
                        host_ptr_addr: 1,
                        block_hash: i as u64,
                    })
                    .collect();
                let segments = [(p, 2048)];
                assert_eq!(rank.transfer(&ops, 2048, 2, segments.into_iter())?, 2);
            }
            rank.finish(&compute)?;
            compute.synchronize()?;
            if dev == 1 {
                let mut out = vec![0; 4096];
                page.copy_to_host(&mut out)?;
                assert_eq!(out, input);
            }
        }

        // ActiveCopy chunked peer roundtrip
        let active_tier = ActiveTier::allocate(&rt, &[0, 1], 2048)?;
        let source = ActiveCopy::with_pacing(active_tier.clone(), &rt, 0, pacing)?;
        let dest = ActiveCopy::with_pacing(active_tier.clone(), &rt, 1, pacing)?;
        let stream = rt.create_stream()?;
        let compute = rt.create_stream()?;
        let mut src_buf = rt.alloc_device(2048)?;
        let dst_buf = rt.alloc_device(2048)?;
        let pattern: Vec<u8> = (0..2048).map(|i| (i * 17 + 3) as u8).collect();
        src_buf.copy_from_host(&pattern)?;
        let mut src_layout = Layout::default();
        src_layout.slice(&src_buf, 0, 2048)?;
        assert!(unsafe { source.transfer(&stream, "gpu:0:1:1:chunked", 64, src_layout, true)? });
        assert!(active_tier.commit("gpu:0:1:1:chunked"));
        let mut dst_layout = Layout::default();
        dst_layout.slice(&dst_buf, 0, 2048)?;
        assert!(unsafe { dest.transfer(&compute, "gpu:0:1:1:chunked", 64, dst_layout, false)? });
        let mut out = vec![0u8; 2048];
        dst_buf.copy_to_host(&mut out)?;
        assert_eq!(out, pattern);
        Ok(())
    }
}
