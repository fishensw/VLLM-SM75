//! GPU-resident backing for the first slots of the shared external DMA directory.
//! Each rank owns disjoint storage. Slot reservations protect writes until all
//! ranks finish, and restore pins prevent reuse while any island is reading.
use sm75_core::{KvBlockDmaOp, KvDmaDirection, Result, Sm75Error};
use sm75_cuda::{CudaEvent, CudaRuntime, CudaStream, DeviceBuffer};
use std::sync::Arc;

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
}

impl RankCopy {
    pub(crate) fn new(tier: Arc<PeerKv>, rt: &Arc<CudaRuntime>, device: i32) -> Result<Self> {
        rt.set_device(device)?;
        Ok(Self {
            tier,
            device,
            stream: rt.create_copy_stream()?,
            ready: rt.create_event()?,
            done: rt.create_event()?,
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
                rt.memcpy_peer_async(dst, (src.0, src.1), len * count, &self.stream)?;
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
        rt.set_device(device)?;
        Ok(Self {
            tier,
            device,
            stream: rt.create_copy_stream()?,
            prior: rt.create_event()?,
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
                        rt.memcpy_peer_async((dst, self.device), (src, *owner), len, &self.stream)?;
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
