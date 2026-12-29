//! Pool3 GDN checkpoint bank, host spill, and slot state management for `Qwen38FullGpuRunner`.
use super::*;

/// Default bounded Pool3 GDN checkpoint slot cap on Qwen3.8 (`8` slots ~= `294 MiB` on TP4,
/// pre-deducted from `kv_budget` before KV allocation to eliminate runtime OOM).
pub const DEFAULT_QWEN38_POOL3_MAX_SLOTS: usize = 8;

/// Default bounded Host-RAM spill cap per GPU rank for evicted Pool3 GDN checkpoints
/// (`32` snapshots ~= `4.6 GiB` total across TP4; override via `SM75_POOL3_MAX_HOST_SPILL_SLOTS`).
pub const DEFAULT_QWEN38_POOL3_MAX_HOST_SPILL_SLOTS: usize = 32;

pub(super) fn resolve_q38_pool3_max_host_spill_slots() -> usize {
    match std::env::var("SM75_POOL3_MAX_HOST_SPILL_SLOTS") {
        Ok(v) => v
            .trim()
            .parse::<usize>()
            .unwrap_or(DEFAULT_QWEN38_POOL3_MAX_HOST_SPILL_SLOTS),
        Err(_) => DEFAULT_QWEN38_POOL3_MAX_HOST_SPILL_SLOTS,
    }
}

/// Host-RAM backup snapshot of one evicted Qwen3.8 GPU Pool3 checkpoint slot.
pub(super) struct Q38HostPool3Snapshot {
    lifetime: Arc<()>,
    token_offset: i32,
    gdn_ssm: Vec<Vec<u8>>,
    gdn_conv: Vec<Vec<u8>>,
}

/// Bounded single-allocation GPU Pool3 GDN checkpoint bank + bounded Host-RAM spill cache
/// for `Qwen38FullGpuRunner`.
///
/// Worst-case VRAM (`bytes_for_slots(max_slots)`) is pre-deducted before KV pool allocation,
/// and `ensure_slot` allocates the fixed `max_slots` bank ONCE with strict `ckpt_slot < max_slots`
/// enforcement (ZERO runtime reallocation / double-buffering OOM). Evicted occupied GPU slots are
/// spilled via real `memcpy_d2h_async` + stream sync into `host_spill` and restored via real
/// `memcpy_h2d_async` on prefix reuse.
pub(super) struct Q38Pool3CheckpointBank {
    num_gdn_layers: usize,
    gdn_v_heads: usize,
    gdn_conv_ch: usize,
    max_slots: usize,
    pub(super) capacity_slots: usize,
    pub(super) gdn_ssm: Vec<DeviceBuffer>,
    pub(super) gdn_conv: Vec<DeviceBuffer>,
    pub(super) committed_offset: Vec<Option<i32>>,
    pub(super) gpu_slot_hashes: Vec<Option<u64>>,
    pub(super) host_spill: HashMap<u64, Q38HostPool3Snapshot>,
    pub(super) host_spill_lru: VecDeque<u64>,
    pub(super) max_host_spill_slots: usize,
}

impl Q38Pool3CheckpointBank {
    pub(super) fn new(
        num_gdn_layers: usize,
        gdn_v_heads: usize,
        gdn_conv_ch: usize,
        max_slots: usize,
    ) -> Self {
        Self::with_host_spill_cap(
            num_gdn_layers,
            gdn_v_heads,
            gdn_conv_ch,
            max_slots,
            resolve_q38_pool3_max_host_spill_slots(),
        )
    }

    pub(super) fn with_host_spill_cap(
        num_gdn_layers: usize,
        gdn_v_heads: usize,
        gdn_conv_ch: usize,
        max_slots: usize,
        max_host_spill_slots: usize,
    ) -> Self {
        Self {
            num_gdn_layers,
            gdn_v_heads,
            gdn_conv_ch,
            max_slots,
            capacity_slots: 0,
            gdn_ssm: Vec::new(),
            gdn_conv: Vec::new(),
            committed_offset: Vec::new(),
            gpu_slot_hashes: vec![None; max_slots],
            host_spill: HashMap::new(),
            host_spill_lru: VecDeque::new(),
            max_host_spill_slots,
        }
    }

    #[inline]
    fn fallback_slot_key(ckpt_slot: usize) -> u64 {
        0x8000_0000_0000_0000u64 | (ckpt_slot as u64)
    }

    #[inline]
    pub(super) fn bytes_for_slots(
        num_gdn_layers: usize,
        gdn_v_heads: usize,
        gdn_conv_ch: usize,
        slots: usize,
    ) -> usize {
        if slots == 0 {
            return 0;
        }
        let ssm = num_gdn_layers * gdn_v_heads * 128 * 128 * std::mem::size_of::<f32>();
        let conv = num_gdn_layers * 3 * gdn_conv_ch * std::mem::size_of::<u16>();
        slots.saturating_mul(ssm + conv)
    }

    #[inline]
    pub(super) fn ssm_slot_bytes(&self) -> usize {
        self.gdn_v_heads * 128 * 128 * std::mem::size_of::<f32>()
    }

    #[inline]
    pub(super) fn conv_slot_bytes(&self) -> usize {
        3 * self.gdn_conv_ch * std::mem::size_of::<u16>()
    }

    #[inline]
    pub(super) fn has_committed(&self, ckpt_slot: usize, expected_offset: i32) -> bool {
        self.committed_offset
            .get(ckpt_slot)
            .copied()
            .flatten()
            .is_some_and(|off| expected_offset < 0 || off == expected_offset)
    }

    #[inline]
    pub(super) fn gpu_slot_matches_hash(&self, ckpt_slot: usize, block_hash: u64) -> bool {
        self.has_committed(ckpt_slot, -1)
            && self.gpu_slot_hashes.get(ckpt_slot).copied().flatten() == Some(block_hash)
    }

    fn touch_host_lru(&mut self, key: u64) {
        if let Some(pos) = self.host_spill_lru.iter().position(|&k| k == key) {
            self.host_spill_lru.remove(pos);
        }
        self.host_spill_lru.push_back(key);
    }

    // Validate the selected source before any H2D or copy into a live sequence.
    pub(super) fn restore_offset_matches(&self, slot: usize, hash: u64, offset: u32, from_host: bool) -> bool {
        let Ok(expected) = i32::try_from(offset) else {
            return false;
        };
        if hash != 0 && self.gpu_slot_matches_hash(slot, hash)
            || hash == 0 && !from_host && self.has_committed(slot, -1)
        {
            return self.has_committed(slot, expected);
        }
        let key = if hash == 0 {
            Self::fallback_slot_key(slot)
        } else {
            hash
        };
        self.host_spill
            .get(&key)
            .is_some_and(|snap| snap.token_offset == expected)
    }

    pub(super) fn host_snapshot(&self, key: u64) -> Option<(u32, std::sync::Weak<()>)> {
        let snap = self.host_spill.get(&key)?;
        Some((
            snap.token_offset.try_into().ok()?,
            Arc::downgrade(&snap.lifetime),
        ))
    }

    // Worker commands are serialized with scheduling. A second strong reference
    // means a later Restore in this batch already depends on this generation.
    fn spill_victim(&self, key: u64) -> Option<u64> {
        if let Some(existing) = self.host_spill.get(&key) {
            return (Arc::strong_count(&existing.lifetime) == 1).then_some(key);
        }
        self.host_spill_lru
            .iter()
            .copied()
            .find(|h| Arc::strong_count(&self.host_spill[h].lifetime) == 1)
    }

    pub(super) fn ensure_slot(
        &mut self,
        runtime: &Arc<CudaRuntime>,
        stream: &CudaStream,
        ckpt_slot: usize,
    ) -> Result<()> {
        if self.max_slots == 0 || ckpt_slot >= self.max_slots {
            return Err(Sm75Error::InvalidConfig(format!(
                "Q38Pool3CheckpointBank ckpt_slot={ckpt_slot} exceeds max_pool3_slots={} (override via SM75_POOL3_MAX_SLOTS)",
                self.max_slots
            )));
        }
        if ckpt_slot < self.capacity_slots {
            return Ok(());
        }
        // Single-shot fixed allocation for all `max_slots` (budget pre-deducted before KV pool,
        // NEVER holds old + new buffers simultaneously!).
        let cap = self.max_slots;
        let ssm_b = self.ssm_slot_bytes();
        let conv_b = self.conv_slot_bytes();

        let mut new_ssm = Vec::with_capacity(self.num_gdn_layers);
        let mut new_conv = Vec::with_capacity(self.num_gdn_layers);
        for _ in 0..self.num_gdn_layers {
            let mut sb = runtime.alloc_device(cap * ssm_b)?;
            let mut cb = runtime.alloc_device(cap * conv_b)?;
            sb.zero_async(stream)?;
            cb.zero_async(stream)?;
            new_ssm.push(sb);
            new_conv.push(cb);
        }
        self.gdn_ssm = new_ssm;
        self.gdn_conv = new_conv;
        self.committed_offset = vec![None; cap];
        if self.gpu_slot_hashes.len() < cap {
            self.gpu_slot_hashes.resize(cap, None);
        }
        self.capacity_slots = cap;
        Ok(())
    }

    /// Pre-register the `block_hash` that `forward_step` is about to capture into `ckpt_slot`
    /// without marking the slot committed yet (prevents spilling uninitialized data if cancelled).
    pub(super) fn register_slot_hash(&mut self, ckpt_slot: usize, block_hash: u64) {
        if block_hash != 0 && ckpt_slot < self.gpu_slot_hashes.len() {
            // A reservation must not expose a recycled slot under its new hash.
            if let Some(offset) = self.committed_offset.get_mut(ckpt_slot) {
                *offset = None;
            }
            self.gpu_slot_hashes[ckpt_slot] = Some(block_hash);
        }
    }

    pub(super) fn mark_committed_with_hash(
        &mut self,
        ckpt_slot: usize,
        token_offset: i32,
        block_hash: Option<u64>,
    ) {
        if ckpt_slot < self.committed_offset.len() {
            self.committed_offset[ckpt_slot] = Some(token_offset);
        }
        if ckpt_slot < self.gpu_slot_hashes.len() {
            if let Some(h) = block_hash.filter(|&h| h != 0) {
                self.gpu_slot_hashes[ckpt_slot] = Some(h);
            } else if self.gpu_slot_hashes[ckpt_slot].is_none() {
                self.gpu_slot_hashes[ckpt_slot] = Some(Self::fallback_slot_key(ckpt_slot));
            }
        }
    }

    pub(super) fn mark_committed(&mut self, ckpt_slot: usize, token_offset: i32) {
        self.mark_committed_with_hash(ckpt_slot, token_offset, None);
    }

    pub(super) fn evict(&mut self, ckpt_slot: usize) {
        if ckpt_slot < self.committed_offset.len() {
            self.committed_offset[ckpt_slot] = None;
        }
        if ckpt_slot < self.gpu_slot_hashes.len() {
            self.gpu_slot_hashes[ckpt_slot] = None;
        }
    }

    /// Spill an occupied GPU `ckpt_slot` to Host RAM via real `memcpy_d2h_async` + stream sync
    /// BEFORE releasing `ckpt_slot`. Returns `Ok(true)` if the slot was occupied (and spilled).
    pub(super) fn spill_slot_to_host(
        &mut self,
        runtime: &Arc<CudaRuntime>,
        stream: &CudaStream,
        block_hash: Option<u64>,
        ckpt_slot: usize,
    ) -> Result<bool> {
        let Some(token_offset) = self.committed_offset.get(ckpt_slot).copied().flatten() else {
            self.evict(ckpt_slot);
            return Ok(false);
        };
        if ckpt_slot >= self.capacity_slots {
            self.evict(ckpt_slot);
            return Ok(false);
        }
        let requested_hash = block_hash.filter(|&h| h != 0);
        let resident_hash = self.gpu_slot_hashes.get(ckpt_slot).copied().flatten();
        // A delayed eviction must not label a different checkpoint's GPU
        // payload with the old hash (nor discard the new resident slot).
        if requested_hash.is_some() && requested_hash != resident_hash {
            tracing::warn!(ckpt_slot, requested_hash = ?requested_hash, resident_hash = ?resident_hash,
                token_offset, "Q38 Pool3 spill skipped: stale slot identity");
            return Ok(false);
        }
        let spill_key = requested_hash.or(resident_hash)
            .unwrap_or_else(|| Self::fallback_slot_key(ckpt_slot));
        // Returning true is the engine's all-rank proof of an actual host
        // snapshot, not merely proof that a GPU slot was evicted.
        if self.max_host_spill_slots == 0 || self.num_gdn_layers == 0 {
            self.evict(ckpt_slot);
            return Ok(false);
        }

        {
            let ssm_b = self.ssm_slot_bytes();
            let conv_b = self.conv_slot_bytes();
            let victim = if self.host_spill.contains_key(&spill_key)
                || self.host_spill.len() >= self.max_host_spill_slots
            {
                let Some(victim) = self.spill_victim(spill_key) else {
                    // Never evict a pending restore or grow the bounded cache.
                    self.evict(ckpt_slot);
                    return Ok(false);
                };
                Some(victim)
            } else {
                None
            };

            let mut gdn_ssm = Vec::with_capacity(self.num_gdn_layers);
            let mut gdn_conv = Vec::with_capacity(self.num_gdn_layers);
            unsafe {
                for l in 0..self.num_gdn_layers {
                    let mut sb = vec![0u8; ssm_b];
                    let s_src = (self.gdn_ssm[l].as_ptr() as *const u8).add(ckpt_slot * ssm_b)
                        as *const c_void;
                    runtime.memcpy_d2h_async(&mut sb, s_src, stream)?;
                    gdn_ssm.push(sb);

                    let mut cb = vec![0u8; conv_b];
                    let c_src = (self.gdn_conv[l].as_ptr() as *const u8).add(ckpt_slot * conv_b)
                        as *const c_void;
                    runtime.memcpy_d2h_async(&mut cb, c_src, stream)?;
                    gdn_conv.push(cb);
                }
            }
            stream.synchronize()?;
            if let Some(old) = victim {
                self.host_spill.remove(&old);
                self.host_spill_lru.retain(|&h| h != old);
            }
            self.host_spill_lru.push_back(spill_key);
            self.host_spill.insert(
                spill_key,
                Q38HostPool3Snapshot {
                    lifetime: Arc::new(()),
                    token_offset,
                    gdn_ssm,
                    gdn_conv,
                },
            );
        }
        self.evict(ckpt_slot);
        Ok(true)
    }

    /// Restore a host-spilled checkpoint (`block_hash` or slot fallback key) into GPU `ckpt_slot`
    /// via real `memcpy_h2d_async` + stream sync.
    pub(super) fn restore_host_to_gpu_slot(
        &mut self,
        runtime: &Arc<CudaRuntime>,
        stream: &CudaStream,
        block_hash: Option<u64>,
        ckpt_slot: usize,
    ) -> Result<bool> {
        let key = block_hash
            .filter(|&h| h != 0)
            .unwrap_or_else(|| Self::fallback_slot_key(ckpt_slot));
        let Some(token_offset) = self.host_spill.get(&key).map(|s| s.token_offset) else {
            tracing::warn!(block_hash = key, ckpt_slot, host_slots = self.host_spill.len(),
                host_cap = self.max_host_spill_slots, "Q38 Pool3 host checkpoint unavailable");
            return Ok(false);
        };
        self.ensure_slot(runtime, stream, ckpt_slot)?;
        let ssm_b = self.ssm_slot_bytes();
        let conv_b = self.conv_slot_bytes();
        if let Some(snap) = self.host_spill.get(&key) {
            unsafe {
                for l in 0..self.num_gdn_layers {
                    let s_dst = (self.gdn_ssm[l].raw_mut_ptr() as *mut u8).add(ckpt_slot * ssm_b)
                        as *mut c_void;
                    runtime.memcpy_h2d_async(s_dst, &snap.gdn_ssm[l], stream)?;

                    let c_dst = (self.gdn_conv[l].raw_mut_ptr() as *mut u8).add(ckpt_slot * conv_b)
                        as *mut c_void;
                    runtime.memcpy_h2d_async(c_dst, &snap.gdn_conv[l], stream)?;
                }
            }
            stream.synchronize()?;
        }
        self.mark_committed_with_hash(ckpt_slot, token_offset, Some(key));
        self.touch_host_lru(key);
        Ok(true)
    }
}

/// Decide whether `forward_step` should restore a committed Pool3 checkpoint into `slot`
/// (fallback path when `execute_pool3_ops(Restore)` has not already switched `slot_owner`).
#[inline]
pub(super) fn q38_should_restore_pool3_in_forward_step(
    slot_owner: Option<SeqId>,
    seq_id: SeqId,
    start_pos: u32,
    ckpt_slot: i32,
    ckpt_offset: i32,
    has_committed_at_start: bool,
) -> bool {
    start_pos > 0
        && ckpt_slot >= 0
        && slot_owner != Some(seq_id)
        && (ckpt_offset <= 0 || ckpt_offset == start_pos as i32)
        && has_committed_at_start
}

/// Clear host-side per-slot tracking state when transitioning `slot` to `seq_id` on Pool3 restore
/// or full reset: clears `seq_seen_tokens[slot]` (prevents cross-request repetition penalty leakage),
/// resets `slot_uploaded_bt_len[slot] = 0` (forces full delta `block_table` re-upload), and assigns
/// `slot_owner[slot] = Some(seq_id)`.
#[inline]
pub(super) fn q38_clear_slot_host_tracking(
    slot_owner: &mut [Option<SeqId>],
    slot_uploaded_bt_len: &mut [usize],
    seq_seen_tokens: &mut [HashSet<u32>],
    slot: usize,
    seq_id: SeqId,
) {
    seq_seen_tokens[slot].clear();
    slot_owner[slot] = Some(seq_id);
    slot_uploaded_bt_len[slot] = 0;
}

impl Qwen38FullGpuRunner {
    /// Save live GDN SSM + Conv recurrent state from `live_slot` into Pool3 GPU `ckpt_slot`.
    pub fn save_pool3_checkpoint_with_hash(
        &mut self,
        live_slot: usize,
        ckpt_slot: usize,
        token_offset: i32,
        block_hash: Option<u64>,
    ) -> Result<()> {
        self.runtime.set_device(self.device_id)?;
        let slot = live_slot % self.max_seq_slots;
        self.pool3_bank
            .ensure_slot(&self.runtime, &self.stream, ckpt_slot)?;
        let ssm_b = self.pool3_bank.ssm_slot_bytes();
        let live_ssm_stride = self.max_spec_slots * ssm_b;
        let conv_b = self.pool3_bank.conv_slot_bytes();
        let live_conv_stride = self.gdn_conv_state_len * self.gdn_conv_ch * 2;
        unsafe {
            for (gdn_idx, pool) in self.gdn_pools.iter().enumerate() {
                let s_src =
                    (pool.ssm_state.as_ptr() as *const u8).add(slot * live_ssm_stride) as *const c_void;
                let s_dst = (self.pool3_bank.gdn_ssm[gdn_idx].raw_mut_ptr() as *mut u8)
                    .add(ckpt_slot * ssm_b) as *mut c_void;
                self.runtime
                    .memcpy_d2d_async(s_dst, s_src, ssm_b, &self.stream)?;
                let c_src =
                    (pool.conv_state.as_ptr() as *const u8).add(slot * live_conv_stride) as *const c_void;
                let c_dst = (self.pool3_bank.gdn_conv[gdn_idx].raw_mut_ptr() as *mut u8)
                    .add(ckpt_slot * conv_b) as *mut c_void;
                self.runtime
                    .memcpy_d2d_async(c_dst, c_src, conv_b, &self.stream)?;
            }
        }
        self.pool3_bank
            .mark_committed_with_hash(ckpt_slot, token_offset, block_hash);
        Ok(())
    }

    /// Save live GDN SSM + Conv recurrent state from `live_slot` into Pool3 GPU `ckpt_slot`.
    pub fn save_pool3_checkpoint(
        &mut self,
        live_slot: usize,
        ckpt_slot: usize,
        token_offset: i32,
    ) -> Result<()> {
        self.save_pool3_checkpoint_with_hash(live_slot, ckpt_slot, token_offset, None)
    }

    /// Restore a Pool3 GDN checkpoint (spilling from Host RAM -> GPU `ckpt_slot` via H2D when
    /// `from_host_payload` or GPU slot misses `block_hash`, then copying GPU `ckpt_slot` -> live
    /// `gdn_state_slot` when `gdn_state_slot >= 0`).
    pub fn restore_pool3_checkpoint_with_hash(
        &mut self,
        block_hash: Option<u64>,
        ckpt_slot: usize,
        gdn_state_slot: i32,
        from_host_payload: bool,
    ) -> Result<bool> {
        self.runtime.set_device(self.device_id)?;
        let req_hash = block_hash.filter(|&h| h != 0);
        let gpu_matches = match req_hash {
            Some(h) => self.pool3_bank.gpu_slot_matches_hash(ckpt_slot, h),
            None => self.pool3_bank.has_committed(ckpt_slot, -1),
        };
        let need_host = !gpu_matches || (from_host_payload && req_hash.is_none());
        if need_host {
            let ok = self.pool3_bank.restore_host_to_gpu_slot(
                &self.runtime,
                &self.stream,
                block_hash,
                ckpt_slot,
            )?;
            if !ok {
                return Ok(false);
            }
        }
        if let Some(h) = req_hash {
            if !self.pool3_bank.gpu_slot_matches_hash(ckpt_slot, h) {
                return Ok(false);
            }
        } else if !self.pool3_bank.has_committed(ckpt_slot, -1) {
            return Ok(false);
        }
        if gdn_state_slot < 0 {
            return Ok(true);
        }
        let slot = (gdn_state_slot as usize) % self.max_seq_slots;
        let ssm_b = self.pool3_bank.ssm_slot_bytes();
        let live_ssm_stride = self.max_spec_slots * ssm_b;
        let conv_b = self.pool3_bank.conv_slot_bytes();
        let live_conv_stride = self.gdn_conv_state_len * self.gdn_conv_ch * 2;
        unsafe {
            for (gdn_idx, pool) in self.gdn_pools.iter().enumerate() {
                let s_src = (self.pool3_bank.gdn_ssm[gdn_idx].as_ptr() as *const u8)
                    .add(ckpt_slot * ssm_b) as *const c_void;
                let s_dst = (pool.ssm_state.raw_mut_ptr() as *mut u8).add(slot * live_ssm_stride)
                    as *mut c_void;
                self.runtime
                    .memcpy_d2d_async(s_dst, s_src, ssm_b, &self.stream)?;
                let c_src = (self.pool3_bank.gdn_conv[gdn_idx].as_ptr() as *const u8)
                    .add(ckpt_slot * conv_b) as *const c_void;
                let c_dst = (pool.conv_state.raw_mut_ptr() as *mut u8).add(slot * live_conv_stride)
                    as *mut c_void;
                self.runtime
                    .memcpy_d2d_async(c_dst, c_src, conv_b, &self.stream)?;
            }
        }
        Ok(true)
    }

    /// Restore committed Pool3 GDN SSM + Conv checkpoint `ckpt_slot` into live `live_slot`.
    pub fn restore_pool3_checkpoint(
        &mut self,
        live_slot: usize,
        ckpt_slot: usize,
    ) -> Result<bool> {
        self.restore_pool3_checkpoint_with_hash(None, ckpt_slot, live_slot as i32, false)
    }

    /// Spill an occupied GPU Pool3 `ckpt_slot` to Host RAM via D2H before releasing `ckpt_slot`.
    pub fn evict_pool3_checkpoint_with_hash(
        &mut self,
        block_hash: Option<u64>,
        ckpt_slot: usize,
    ) -> Result<bool> {
        self.runtime.set_device(self.device_id)?;
        self.pool3_bank
            .spill_slot_to_host(&self.runtime, &self.stream, block_hash, ckpt_slot)
    }

    pub fn evict_pool3_checkpoint(&mut self, ckpt_slot: usize) {
        let _ = self.evict_pool3_checkpoint_with_hash(None, ckpt_slot);
    }

    pub fn execute_pool3_ops(&mut self, ops: &[Pool3CheckpointOp]) -> Result<usize> {
        let mut count = 0usize;
        for op in ops {
            match op {
                Pool3CheckpointOp::Save {
                    block_hash,
                    gdn_state_slot,
                    ckpt_slot,
                    token_offset,
                    ..
                } => {
                    if *gdn_state_slot >= 0 && *ckpt_slot >= 0 {
                        self.save_pool3_checkpoint_with_hash(
                            *gdn_state_slot as usize,
                            *ckpt_slot as usize,
                            *token_offset as i32,
                            Some(*block_hash),
                        )?;
                        count += 1;
                    }
                }
                Pool3CheckpointOp::Restore {
                    seq_id,
                    block_hash,
                    gdn_state_slot,
                    ckpt_slot,
                    from_host_payload,
                    token_offset,
                    ..
                } => {
                    if *ckpt_slot >= 0
                        && self.pool3_bank.restore_offset_matches(
                            *ckpt_slot as usize,
                            *block_hash,
                            *token_offset,
                            *from_host_payload,
                        )
                    {
                        if self.restore_pool3_checkpoint_with_hash(
                            Some(*block_hash),
                            *ckpt_slot as usize,
                            *gdn_state_slot,
                            *from_host_payload,
                        )? {
                            if *gdn_state_slot >= 0 {
                                let slot = (*gdn_state_slot as usize) % self.max_seq_slots;
                                self.clear_non_ckpt_slot_state(slot, *seq_id);
                            }
                            count += 1;
                        }
                    }
                }
                Pool3CheckpointOp::Evict {
                    block_hash,
                    ckpt_slot,
                } => {
                    if *ckpt_slot >= 0 {
                        if self.evict_pool3_checkpoint_with_hash(
                            Some(*block_hash),
                            *ckpt_slot as usize,
                        )? {
                            count += 1;
                        }
                    }
                }
            }
        }
        Ok(count)
    }

    pub fn kv_block_payload_bytes_per_rank(&self) -> usize {
        let kv_row_bytes: usize = match self.kv_dtype {
            KvCacheDType::Fp16 => self.meta.head_dim * 2,
            KvCacheDType::Fp8 => self.meta.head_dim,
            KvCacheDType::Nvfp4 => 144,
        };
        let one_kv_block = QWEN38_PAGE_SIZE * self.attn_kv_heads * kv_row_bytes;
        self.kv_pools.len() * 2 * one_kv_block
    }

    /// Execute real async pinned-DMA KV block transfers (`GpuToCpu` / `CpuToGpu`) across all 16
    /// full-attention KV pools and commit transferred bytes to `CpuKvOffloadStore`.
    pub fn execute_kv_block_transfers(
        &mut self,
        ops: &[KvBlockTransferOp],
        cpu_offload: Option<&CpuKvOffloadStore>,
    ) -> Result<usize> {
        if ops.is_empty() {
            return Ok(0);
        }
        self.runtime.set_device(self.device_id)?;
        let kv_row_bytes: usize = match self.kv_dtype {
            KvCacheDType::Fp16 => self.meta.head_dim * 2,
            KvCacheDType::Fp8 => self.meta.head_dim,
            KvCacheDType::Nvfp4 => 144,
        };
        let one_kv_block = QWEN38_PAGE_SIZE * self.attn_kv_heads * kv_row_bytes;
        let needed = self.kv_block_payload_bytes_per_rank();
        let mut completed = Vec::with_capacity(ops.len());

        for op in ops {
            if op.data_copied || op.gpu_block_id < 0 || op.host_ptr_addr == 0 {
                continue;
            }
            let bid = op.gpu_block_id as usize;
            if (bid as u64) >= self.num_kv_blocks {
                return Err(Sm75Error::InvalidConfig(format!(
                    "Qwen38 KvBlockTransferOp gpu_block_id={bid} >= num_kv_blocks={}",
                    self.num_kv_blocks
                )));
            }
            let rank_base = compute_rank_kv_dma_offset(self.rank, self.tp, needed, op.byte_len)?;
            let mut host_off = 0usize;
            unsafe {
                for pool in &self.kv_pools {
                    let k_dev = (pool.k_cache.as_ptr() as *const u8).add(bid * one_kv_block);
                    let v_dev = (pool.v_cache.as_ptr() as *const u8).add(bid * one_kv_block);
                    match op.direction {
                        KvTransferDirection::GpuToCpu => {
                            let h_k = std::slice::from_raw_parts_mut(
                                (op.host_ptr_addr + rank_base + host_off) as *mut u8,
                                one_kv_block,
                            );
                            self.runtime
                                .memcpy_d2h_async(h_k, k_dev as *const c_void, &self.stream)?;
                            host_off += one_kv_block;
                            let h_v = std::slice::from_raw_parts_mut(
                                (op.host_ptr_addr + rank_base + host_off) as *mut u8,
                                one_kv_block,
                            );
                            self.runtime
                                .memcpy_d2h_async(h_v, v_dev as *const c_void, &self.stream)?;
                            host_off += one_kv_block;
                        }
                        KvTransferDirection::CpuToGpu => {
                            let h_k = std::slice::from_raw_parts(
                                (op.host_ptr_addr + rank_base + host_off) as *const u8,
                                one_kv_block,
                            );
                            self.runtime
                                .memcpy_h2d_async(k_dev as *mut c_void, h_k, &self.stream)?;
                            host_off += one_kv_block;
                            let h_v = std::slice::from_raw_parts(
                                (op.host_ptr_addr + rank_base + host_off) as *const u8,
                                one_kv_block,
                            );
                            self.runtime
                                .memcpy_h2d_async(v_dev as *mut c_void, h_v, &self.stream)?;
                            host_off += one_kv_block;
                        }
                    }
                }
            }
            completed.push((op.direction, op.block_hash, host_off));
        }

        if !completed.is_empty() {
            self.stream.synchronize()?;
            if let Some(store) = cpu_offload {
                for &(dir, hash, copied) in &completed {
                    match dir {
                        KvTransferDirection::GpuToCpu => {
                            store.commit_saved_slot(hash, copied)?;
                        }
                        KvTransferDirection::CpuToGpu => {
                            let _ = store.commit_restored_slot(hash, copied)?;
                        }
                    }
                }
            }
        }
        Ok(completed.len())
    }

    /// Clean all non-checkpoint per-slot state when restoring a Pool3 prefix checkpoint into `slot`
    /// (preserves just-restored GDN SSM/Conv while eliminating stale `seq_seen_tokens`,
    /// `slot_uploaded_bt_len`, and speculative drafter KV ring state).
    pub(super) fn clear_non_ckpt_slot_state(&mut self, slot: usize, seq_id: SeqId) {
        self.spec_drafter.reset_seq_slot(slot as u32);
        q38_clear_slot_host_tracking(
            &mut self.slot_owner,
            &mut self.slot_uploaded_bt_len,
            &mut self.seq_seen_tokens,
            slot,
            seq_id,
        );
    }

    pub(super) fn reset_slot_state(&mut self, slot: usize, seq_id: SeqId) -> Result<()> {
        let ssm_slot_bytes = self.max_spec_slots * self.gdn_v_heads * 128 * 128 * 4;
        let conv_slot_bytes = self.gdn_conv_state_len * self.gdn_conv_ch * 2;
        unsafe {
            for pool in &self.gdn_pools {
                self.runtime.memset_zero_async(
                    (pool.ssm_state.raw_mut_ptr() as *mut u8).add(slot * ssm_slot_bytes)
                        as *mut c_void,
                    ssm_slot_bytes,
                    &self.stream,
                )?;
                self.runtime.memset_zero_async(
                    (pool.conv_state.raw_mut_ptr() as *mut u8).add(slot * conv_slot_bytes)
                        as *mut c_void,
                    conv_slot_bytes,
                    &self.stream,
                )?;
            }
        }
        self.clear_non_ckpt_slot_state(slot, seq_id);
        Ok(())
    }
}
