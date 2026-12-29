use super::*;

impl Qwen4FullGpuRunner {
    pub fn pack_cache_status(&self) -> Option<&PackCacheStatus> {
        self.pack_cache_status.as_ref()
    }

    pub fn checkpoint_kind(&self) -> CheckpointKind {
        self.checkpoint_kind
    }

    pub fn allocated_kv_blocks(&self) -> u64 {
        self.num_kv_blocks
    }

    pub fn weights_vram_bytes(&self) -> u64 {
        self.weights_vram_bytes
    }

    pub fn kv_vram_bytes(&self) -> u64 {
        self.kv_vram_bytes
    }

    /// Save live GDN SSM/Conv + PLE Conv recurrent state into GPU Pool3 `ckpt_slot`, recording
    /// optional `block_hash` for Host-RAM spill tracking.
    pub fn save_pool3_checkpoint_with_hash(
        &mut self,
        live_slot: usize,
        ple_live_slot: usize,
        ckpt_slot: usize,
        token_offset: i32,
        block_hash: Option<u64>,
    ) -> Result<()> {
        self.runtime.set_device(self.device_id)?;
        let slot = live_slot % self.max_seq_slots;
        let ple_slot = ple_live_slot % self.max_seq_slots;
        self.pool3_bank
            .ensure_slot(&self.runtime, &self.stream, ckpt_slot)?;
        let ssm_bytes = self.pool3_bank.gdn_ssm_slot_bytes();
        let live_ssm_stride = self.max_spec_slots * ssm_bytes;
        let conv_bytes = self.pool3_bank.gdn_conv_slot_bytes();
        let live_conv_stride = self.gdn_conv_state_len * self.gdn_conv_ch * 2;

        unsafe {
            for (gdn_idx, pool) in self.gdn_pools.iter().enumerate() {
                let s_src =
                    (pool.ssm_state.as_ptr() as *const u8).add(slot * live_ssm_stride) as *const c_void;
                let s_dst = (self.pool3_bank.gdn_ssm[gdn_idx].raw_mut_ptr() as *mut u8)
                    .add(ckpt_slot * ssm_bytes) as *mut c_void;
                self.runtime
                    .memcpy_d2d_async(s_dst, s_src, ssm_bytes, &self.stream)?;

                let c_src =
                    (pool.conv_state.as_ptr() as *const u8).add(slot * live_conv_stride) as *const c_void;
                let c_dst = (self.pool3_bank.gdn_conv[gdn_idx].raw_mut_ptr() as *mut u8)
                    .add(ckpt_slot * conv_bytes) as *mut c_void;
                self.runtime
                    .memcpy_d2d_async(c_dst, c_src, conv_bytes, &self.stream)?;
            }
            if let (Some(ref ple_live), Some(ref ple_ckpt)) =
                (&self.ple_conv_state, &self.pool3_bank.ple_conv)
            {
                let ple_bytes = self.pool3_bank.ple_conv_slot_bytes();
                let live_ple_stride = self.ple_state_buf_len * QWEN4_HC_HIDDEN * 2;
                let p_src =
                    (ple_live.as_ptr() as *const u8).add(ple_slot * live_ple_stride) as *const c_void;
                let p_dst = (ple_ckpt.raw_mut_ptr() as *mut u8).add(ckpt_slot * ple_bytes)
                    as *mut c_void;
                self.runtime
                    .memcpy_d2d_async(p_dst, p_src, ple_bytes, &self.stream)?;
            }
        }
        self.pool3_bank
            .mark_committed_with_hash(ckpt_slot, token_offset, block_hash);
        Ok(())
    }

    /// Save live GDN SSM/Conv + PLE Conv recurrent state from `live_slot` into GPU Pool3 `ckpt_slot`.
    pub fn save_pool3_checkpoint(
        &mut self,
        live_slot: usize,
        ckpt_slot: usize,
        token_offset: i32,
    ) -> Result<()> {
        self.save_pool3_checkpoint_with_hash(live_slot, live_slot, ckpt_slot, token_offset, None)
    }

    /// Restore a Pool3 GDN + PLE checkpoint: if `from_host_payload` or GPU `ckpt_slot` does not
    /// hold `block_hash`, uploads from `host_spill` via real `memcpy_h2d_async`; then when
    /// `gdn_state_slot >= 0`, copies GPU `ckpt_slot` -> live `(gdn_state_slot, ple_state_slot)`.
    pub fn restore_pool3_checkpoint_with_hash(
        &mut self,
        block_hash: Option<u64>,
        ckpt_slot: usize,
        gdn_state_slot: i32,
        ple_state_slot: i32,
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
        let ple_slot = if ple_state_slot >= 0 {
            (ple_state_slot as usize) % self.max_seq_slots
        } else {
            slot
        };
        let ssm_bytes = self.pool3_bank.gdn_ssm_slot_bytes();
        let live_ssm_stride = self.max_spec_slots * ssm_bytes;
        let conv_bytes = self.pool3_bank.gdn_conv_slot_bytes();
        let live_conv_stride = self.gdn_conv_state_len * self.gdn_conv_ch * 2;

        unsafe {
            for (gdn_idx, pool) in self.gdn_pools.iter().enumerate() {
                let s_src = (self.pool3_bank.gdn_ssm[gdn_idx].as_ptr() as *const u8)
                    .add(ckpt_slot * ssm_bytes) as *const c_void;
                let s_dst = (pool.ssm_state.raw_mut_ptr() as *mut u8).add(slot * live_ssm_stride)
                    as *mut c_void;
                self.runtime
                    .memcpy_d2d_async(s_dst, s_src, ssm_bytes, &self.stream)?;

                let c_src = (self.pool3_bank.gdn_conv[gdn_idx].as_ptr() as *const u8)
                    .add(ckpt_slot * conv_bytes) as *const c_void;
                let c_dst = (pool.conv_state.raw_mut_ptr() as *mut u8)
                    .add(slot * live_conv_stride) as *mut c_void;
                self.runtime
                    .memcpy_d2d_async(c_dst, c_src, conv_bytes, &self.stream)?;
            }
            if let (Some(ref ple_live), Some(ref ple_ckpt)) =
                (&self.ple_conv_state, &self.pool3_bank.ple_conv)
            {
                let ple_bytes = self.pool3_bank.ple_conv_slot_bytes();
                let live_ple_stride = self.ple_state_buf_len * QWEN4_HC_HIDDEN * 2;
                let p_src =
                    (ple_ckpt.as_ptr() as *const u8).add(ckpt_slot * ple_bytes) as *const c_void;
                let p_dst = (ple_live.raw_mut_ptr() as *mut u8).add(ple_slot * live_ple_stride)
                    as *mut c_void;
                self.runtime
                    .memcpy_d2d_async(p_dst, p_src, ple_bytes, &self.stream)?;
            }
        }
        Ok(true)
    }

    /// Restore committed GPU Pool3 `ckpt_slot` GDN SSM/Conv + PLE Conv into live `live_slot`.
    /// Returns `Ok(true)` if the slot was committed and restored, `Ok(false)` otherwise.
    pub fn restore_pool3_checkpoint(
        &mut self,
        live_slot: usize,
        ckpt_slot: usize,
    ) -> Result<bool> {
        self.restore_pool3_checkpoint_with_hash(
            None,
            ckpt_slot,
            live_slot as i32,
            live_slot as i32,
            false,
        )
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

    /// Evict a Pool3 GPU checkpoint slot (spilling to Host RAM first if occupied) so it can be
    /// reused for a new prefix hash.
    pub fn evict_pool3_checkpoint(&mut self, ckpt_slot: usize) {
        let _ = self.evict_pool3_checkpoint_with_hash(None, ckpt_slot);
    }

    /// Execute scheduler-planned `Pool3CheckpointOp` operations (`Save`, `Restore`, `Evict`)
    /// directly on this rank's live GDN + PLE recurrent pools with real Host-RAM D2H/H2D spill.
    pub fn execute_pool3_ops(&mut self, ops: &[Pool3CheckpointOp]) -> Result<usize> {
        let mut executed = 0usize;
        for op in ops {
            match op {
                Pool3CheckpointOp::Save {
                    block_hash,
                    gdn_state_slot,
                    ple_state_slot,
                    ckpt_slot,
                    token_offset,
                    ..
                } => {
                    if *gdn_state_slot >= 0 && *ckpt_slot >= 0 {
                        let ple_live = if *ple_state_slot >= 0 {
                            *ple_state_slot as usize
                        } else {
                            *gdn_state_slot as usize
                        };
                        self.save_pool3_checkpoint_with_hash(
                            *gdn_state_slot as usize,
                            ple_live,
                            *ckpt_slot as usize,
                            *token_offset as i32,
                            Some(*block_hash),
                        )?;
                        executed += 1;
                    }
                }
                Pool3CheckpointOp::Restore {
                    seq_id,
                    block_hash,
                    gdn_state_slot,
                    ple_state_slot,
                    ckpt_slot,
                    from_host_payload,
                    ..
                } => {
                    if *ckpt_slot >= 0 {
                        if self.restore_pool3_checkpoint_with_hash(
                            Some(*block_hash),
                            *ckpt_slot as usize,
                            *gdn_state_slot,
                            *ple_state_slot,
                            *from_host_payload,
                        )? {
                            if *gdn_state_slot >= 0 {
                                let slot = (*gdn_state_slot as usize) % self.max_seq_slots;
                                self.clear_non_ckpt_slot_state(slot, *seq_id)?;
                            }
                            executed += 1;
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
                            executed += 1;
                        }
                    }
                }
            }
        }
        Ok(executed)
    }

    /// Exact serialized byte payload of one physical KV block across all QSA layers on this rank
    /// (Pool1 K + Pool1 V + optional Pool2 `compressed_k_cache` block).
    pub fn kv_block_payload_bytes_per_rank(&self) -> usize {
        let kv_row_bytes: usize = match self.kv_dtype {
            KvCacheDType::Fp16 => 256 * 2,
            KvCacheDType::Fp8 => 256,
            KvCacheDType::Nvfp4 => 144,
        };
        let kv_one_block = QWEN4_QSA_PAGE_SIZE * self.qsa_kv_heads * kv_row_bytes;
        let comp_page_size = (QWEN4_QSA_PAGE_SIZE * self.dcp) / QWEN4_QSA_COMPRESS_RATIO;
        self.qsa_pools
            .iter()
            .map(|p| {
                let comp = if p.compressed_k_cache.is_some() {
                    comp_page_size * p.idx_dim * 2
                } else {
                    0
                };
                kv_one_block * 2 + comp
            })
            .sum()
    }

    /// Execute real async pinned-DMA KV block transfers (`GpuToCpu` / `CpuToGpu`) against the
    /// 16 GiB `CpuKvOffloadStore`, copying every QSA layer's K/V/compressed-K pages and committing
    /// exact transferred bytes via `commit_saved_slot` / `commit_restored_slot`.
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
            KvCacheDType::Fp16 => 256 * 2,
            KvCacheDType::Fp8 => 256,
            KvCacheDType::Nvfp4 => 144,
        };
        let kv_one_block = QWEN4_QSA_PAGE_SIZE * self.qsa_kv_heads * kv_row_bytes;
        let comp_page_size = (QWEN4_QSA_PAGE_SIZE * self.dcp) / QWEN4_QSA_COMPRESS_RATIO;
        let payload_per_rank = self.kv_block_payload_bytes_per_rank();
        let mut completed = Vec::with_capacity(ops.len());

        for op in ops {
            if op.data_copied || op.gpu_block_id < 0 || op.host_ptr_addr == 0 {
                continue;
            }
            let bid = op.gpu_block_id as usize;
            if (bid as u64) >= self.num_kv_blocks {
                return Err(Sm75Error::InvalidConfig(format!(
                    "KvBlockTransferOp gpu_block_id={bid} >= num_kv_blocks={}",
                    self.num_kv_blocks
                )));
            }
            let rank_base =
                compute_rank_kv_dma_offset(self.rank, self.tp, payload_per_rank, op.byte_len)?;

            let mut host_off = 0usize;
            unsafe {
                for pool in &self.qsa_pools {
                    let k_dev = (pool.k_cache.as_ptr() as *const u8).add(bid * kv_one_block);
                    let v_dev = (pool.v_cache.as_ptr() as *const u8).add(bid * kv_one_block);
                    match op.direction {
                        KvTransferDirection::GpuToCpu => {
                            let h_k = std::slice::from_raw_parts_mut(
                                (op.host_ptr_addr + rank_base + host_off) as *mut u8,
                                kv_one_block,
                            );
                            self.runtime.memcpy_d2h_async(
                                h_k,
                                k_dev as *const c_void,
                                &self.stream,
                            )?;
                            host_off += kv_one_block;

                            let h_v = std::slice::from_raw_parts_mut(
                                (op.host_ptr_addr + rank_base + host_off) as *mut u8,
                                kv_one_block,
                            );
                            self.runtime.memcpy_d2h_async(
                                h_v,
                                v_dev as *const c_void,
                                &self.stream,
                            )?;
                            host_off += kv_one_block;

                            if let Some(ref comp_k) = pool.compressed_k_cache {
                                let comp_bytes = comp_page_size * pool.idx_dim * 2;
                                let c_dev =
                                    (comp_k.as_ptr() as *const u8).add(bid * comp_bytes);
                                let h_c = std::slice::from_raw_parts_mut(
                                    (op.host_ptr_addr + rank_base + host_off) as *mut u8,
                                    comp_bytes,
                                );
                                self.runtime.memcpy_d2h_async(
                                    h_c,
                                    c_dev as *const c_void,
                                    &self.stream,
                                )?;
                                host_off += comp_bytes;
                            }
                        }
                        KvTransferDirection::CpuToGpu => {
                            let h_k = std::slice::from_raw_parts(
                                (op.host_ptr_addr + rank_base + host_off) as *const u8,
                                kv_one_block,
                            );
                            self.runtime.memcpy_h2d_async(
                                k_dev as *mut c_void,
                                h_k,
                                &self.stream,
                            )?;
                            host_off += kv_one_block;

                            let h_v = std::slice::from_raw_parts(
                                (op.host_ptr_addr + rank_base + host_off) as *const u8,
                                kv_one_block,
                            );
                            self.runtime.memcpy_h2d_async(
                                v_dev as *mut c_void,
                                h_v,
                                &self.stream,
                            )?;
                            host_off += kv_one_block;

                            if let Some(ref comp_k) = pool.compressed_k_cache {
                                let comp_bytes = comp_page_size * pool.idx_dim * 2;
                                let c_dev =
                                    (comp_k.as_ptr() as *const u8).add(bid * comp_bytes);
                                let h_c = std::slice::from_raw_parts(
                                    (op.host_ptr_addr + rank_base + host_off) as *const u8,
                                    comp_bytes,
                                );
                                self.runtime.memcpy_h2d_async(
                                    c_dev as *mut c_void,
                                    h_c,
                                    &self.stream,
                                )?;
                                host_off += comp_bytes;
                            }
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

    /// True when the checkpoint contains a vision encoder (`model.visual.*`).
    pub fn has_vision_encoder(&self) -> bool {
        self.vision_prefix.is_some() && self.vision_residency_mode.is_enabled()
    }

    /// Active Qwen4 ViT residency mode (`Ephemeral` default = 0 GiB idle VRAM -> +0.96 GiB/GPU).
    pub fn vision_residency_mode(&self) -> VisionResidencyMode {
        self.vision_residency_mode
    }

    /// Shared multimodal image embedding LRU + optional SSD disk cache.
    pub fn vision_embed_cache(&self) -> &Arc<VisionEmbedCache> {
        &self.vision_embed_cache
    }

    /// Build a lazy `QwenVisionHolder` bound to this runner's residency mode and `VisionEmbedCache`.
    pub fn build_vision_holder(&self) -> QwenVisionHolder {
        let model_path = self.config.model_path.clone();
        let runtime = Arc::clone(&self.runtime);
        let aot = Arc::clone(&self.aot);
        let device_id = self.device_id;
        let visual_prefix = self.vision_prefix.clone();
        let max_images = self.config.max_images_per_prompt.max(1);
        let cache = Arc::clone(&self.vision_embed_cache);
        let cache_for_loader = Arc::clone(&cache);
        QwenVisionHolder::with_lazy_loader(self.vision_residency_mode, cache, move |mode| {
            if !mode.is_enabled() {
                return Ok(None);
            }
            let inspector = RealCheckpointInspector::open(&model_path)?;
            let loaded = load_qwen_vision_transformer(
                &inspector,
                &runtime,
                &aot,
                device_id,
                visual_prefix.as_deref(),
                QWEN4_HIDDEN_SIZE,
                max_images,
            )?;
            Ok(loaded.map(|vit| vit.with_embed_cache(Arc::clone(&cache_for_loader))))
        })
    }

    pub(super) fn ensure_vision_encoder_loaded(&self) -> Result<()> {
        if !self.config.vision_enabled || !self.vision_residency_mode.is_enabled() {
            return Err(Sm75Error::Vision(
                "vision encoder is disabled by config.vision_enabled=false or SM75_VISION=0"
                    .to_string(),
            ));
        }
        let mut guard = self
            .vision_encoder
            .lock()
            .map_err(|_| Sm75Error::Internal("vision_encoder mutex poisoned".to_string()))?;
        if guard.is_some() {
            return Ok(());
        }
        if self.vision_prefix.is_none() {
            return Err(Sm75Error::Vision(
                "Qwen4 checkpoint has no vision encoder tensors".to_string(),
            ));
        }
        let inspector = RealCheckpointInspector::open(&self.config.model_path)?;
        let loaded = load_qwen_vision_transformer(
            &inspector,
            &self.runtime,
            &self.aot,
            self.device_id,
            self.vision_prefix.as_deref(),
            QWEN4_HIDDEN_SIZE,
            self.config.max_images_per_prompt.max(1),
        )?
        .map(|vit| vit.with_embed_cache(Arc::clone(&self.vision_embed_cache)));
        *guard = loaded;
        Ok(())
    }

    /// Encode 1..=8 decoded images using the real SM75 GPU `Qwen3VisionTransformer`
    /// (with `Ephemeral` 0-GiB idle VRAM residency and `VisionEmbedCache` reuse).
    pub fn encode_images(&self, images: &[DecodedImage]) -> Result<VisionBatch> {
        self.ensure_vision_encoder_loaded()?;
        let guard = self
            .vision_encoder
            .lock()
            .map_err(|_| Sm75Error::Internal("vision_encoder mutex poisoned".to_string()))?;
        let vit = guard
            .as_ref()
            .ok_or_else(|| Sm75Error::Vision("vision encoder unavailable".to_string()))?;
        vit.encode_images_with_cache(images, &self.vision_embed_cache)
    }

    /// Encode 1..=8 decoded images and build 3D Interleaved-MRoPE positions + decode delta,
    /// using `self.vision_embed_cache` for instant hit bypass.
    pub fn encode_images_with_prompt_and_delta(
        &self,
        images: &[DecodedImage],
        token_ids: &[u32],
    ) -> Result<(VisionBatch, i32)> {
        self.encode_images_with_prompt_and_delta_and_cache(images, token_ids, None)
    }

    /// Encode 1..=8 decoded images with an explicit optional `VisionEmbedCache` override
    /// (defaults to `self.vision_embed_cache` when `cache_override` is `None`).
    pub fn encode_images_with_prompt_and_delta_and_cache(
        &self,
        images: &[DecodedImage],
        token_ids: &[u32],
        cache_override: Option<&VisionEmbedCache>,
    ) -> Result<(VisionBatch, i32)> {
        self.ensure_vision_encoder_loaded()?;
        let guard = self
            .vision_encoder
            .lock()
            .map_err(|_| Sm75Error::Internal("vision_encoder mutex poisoned".to_string()))?;
        let vit = guard
            .as_ref()
            .ok_or_else(|| Sm75Error::Vision("vision encoder unavailable".to_string()))?;
        let cache = cache_override.unwrap_or(&self.vision_embed_cache);
        vit.encode_images_with_prompt_and_delta_and_cache(
            images,
            token_ids,
            DEFAULT_IMAGE_PAD_TOKEN_ID,
            DEFAULT_VISION_START_TOKEN_ID,
            cache,
        )
    }

    /// Attach a shared L3 V5 `O_DIRECT` SSD prefix store and non-blocking write coordinator.
    pub fn attach_ssd_prefix_cache(
        &mut self,
        store: Arc<V5DiskPrefixStore>,
        coord: Arc<V5WriteCoordinator>,
    ) {
        self.ssd_store = Some(store);
        self.ssd_coord = Some(coord);
    }

    /// Attach L3 V5 SSD persistence handles directly from `KvCacheManager` (`ssd_store` / `ssd_coord`).
    /// Returns `true` iff both store and coordinator were attached.
    pub fn attach_ssd_from_kv_manager(&mut self, kv_mgr: &KvCacheManager) -> bool {
        if let (Some(store), Some(coord)) = (kv_mgr.ssd_store(), kv_mgr.ssd_coord()) {
            self.ssd_store = Some(Arc::clone(store));
            self.ssd_coord = Some(Arc::clone(coord));
            true
        } else {
            false
        }
    }

    pub fn ssd_store(&self) -> Option<&Arc<V5DiskPrefixStore>> {
        self.ssd_store.as_ref()
    }

    pub fn ssd_coord(&self) -> Option<&Arc<V5WriteCoordinator>> {
        self.ssd_coord.as_ref()
    }

    /// Defer recycling of KV blocks tied to in-flight SSD / compute work and reclaim blocks
    /// whose `retire_epoch <= completed_epoch`.
    pub fn retire_kv_blocks_deferred(
        &self,
        kv_mgr: &mut KvCacheManager,
        block_ids: &[u32],
        retire_epoch: u64,
        completed_epoch: u64,
    ) -> usize {
        for &bid in block_ids {
            if let Ok(b) = i32::try_from(bid) {
                kv_mgr.free_kv_block_deferred(b, retire_epoch);
            }
        }
        kv_mgr.reclaim_retired_blocks(completed_epoch)
    }

    /// Contract C-401 / C-106: Non-blocking V5 SSD checkpoint export covering all 4 Qwen4 pools
    /// (Pool 1 QSA KV pages, Pool 2 Indexer compressed-K pages, Pool 3 GDN SSM+Conv, Pool 4 PLE Conv).
    /// Admits via `V5WriteCoordinator::try_admit` (yielding cleanly on budget pressure without
    /// blocking inference), copies via a lazily-initialized persistent 2-slot `PinnedBuffer` bounce
    /// ring (ZERO per-export `cudaHostAlloc`/`cudaFreeHost`), and hands raw payloads directly to
    /// `V5WriteCoordinator::submit_raw_rank_payload` so GPU workers return immediately without
    /// acquiring `hash_pack_mu` or stalling on SHA-256!
    ///
    /// When `require_pool3_ckpt == true` (decoded from `POOL3_CKPT_STATE_SLOT_BIAS = -2`),
    /// fails closed (`Ok(AdmitOutcome::CapacityUnavailable)`) BEFORE admitting if
    /// `!pool3_bank.has_committed(cs, prefix_len as i32)` rather than silently reading live slot.
    #[allow(clippy::too_many_arguments)]
    pub fn export_qwen4_checkpoint_to_ssd_nonblocking(
        &self,
        request_id: u64,
        key: &str,
        identity: &str,
        prefix_len: u32,
        kv_block_ids: &[i32],
        pool3_ckpt_slot: Option<usize>,
        live_slot: usize,
        prompt_end: bool,
        require_pool3_ckpt: bool,
    ) -> Result<AdmitOutcome> {
        let Some(ref coord) = self.ssd_coord else {
            return Ok(AdmitOutcome::CapacityUnavailable);
        };
        let qsa_layers = self.qsa_pools.len();
        let gdn_layers = self.gdn_pools.len();
        let kv_row_bytes = self.kv_dtype.bytes_per_kv_head_token(256);
        let one_kv_bytes = QWEN4_QSA_PAGE_SIZE * self.qsa_kv_heads * kv_row_bytes;
        let comp_page_size = (QWEN4_QSA_PAGE_SIZE * self.dcp) / QWEN4_QSA_COMPRESS_RATIO;
        let valid_blocks: Vec<usize> = kv_block_ids
            .iter()
            .copied()
            .filter(|&b| b >= 0 && (b as u64) < self.num_kv_blocks)
            .map(|b| b as usize)
            .collect();

        let p1_per_blk = qsa_layers * one_kv_bytes * 2;
        let p2_per_blk: usize = self
            .qsa_pools
            .iter()
            .map(|p| {
                if p.compressed_k_cache.is_some() {
                    comp_page_size * p.idx_dim * 2
                } else {
                    0
                }
            })
            .sum();
        let p1_bytes = valid_blocks.len() * p1_per_blk;
        let p2_bytes = valid_blocks.len() * p2_per_blk;
        let gdn_ssm_slot_bytes = self.gdn_v_heads * 128 * 128 * 4;
        let gdn_conv_slot_bytes = 3 * self.gdn_conv_ch * 2;
        let p3_ssm_bytes = gdn_layers * gdn_ssm_slot_bytes;
        let p3_conv_bytes = gdn_layers * gdn_conv_slot_bytes;
        let p4_ple_bytes = if self.ple_conv_state.is_some() {
            QWEN4_PLE_STATE_LEN * QWEN4_HC_HIDDEN * 2
        } else {
            0
        };
        let est_bytes = (p1_bytes + p2_bytes + p3_ssm_bytes + p3_conv_bytes + p4_ple_bytes) as u64;
        if est_bytes == 0 {
            return Ok(AdmitOutcome::CapacityUnavailable);
        }

        // Contract C-401 fail-closed Pool 3 checkpoint guard: verify exact committed `prefix_len`
        // BEFORE calling `coord.try_admit` so an uncommitted/evicted slot never reserves budget
        // or silently reads a live sequence slot!
        let expected_ckpt_offset = i32::try_from(prefix_len).ok();
        let resolved_pool3_ckpt = pool3_ckpt_slot.filter(|&cs| {
            cs < self.pool3_bank.capacity_slots
                && self.pool3_bank.gdn_ssm.len() == gdn_layers
                && self.pool3_bank.gdn_conv.len() == gdn_layers
                && (p4_ple_bytes == 0 || self.pool3_bank.ple_conv.is_some())
                && if require_pool3_ckpt {
                    expected_ckpt_offset
                        .is_some_and(|off| self.pool3_bank.has_committed(cs, off))
                } else {
                    self.pool3_bank.has_committed(cs, -1)
                }
        });
        if require_pool3_ckpt && resolved_pool3_ckpt.is_none() {
            return Ok(AdmitOutcome::CapacityUnavailable);
        }

        let seq_no = self.ssd_ticket_seq.fetch_add(1, Ordering::Relaxed);
        let ticket = TicketId {
            request_id,
            sequence: seq_no,
        };
        let descriptor = format!(
            "qwen4_r{}_tp{}_dcp{}_len{}_blks{}",
            self.rank,
            self.tp,
            self.dcp,
            prefix_len,
            valid_blocks.len()
        );
        let (outcome, _) = coord.try_admit(ticket, key, est_bytes, &descriptor);
        if outcome != AdmitOutcome::Accepted {
            return Ok(outcome);
        }

        let capture_res = (|| -> Result<(Vec<Vec<u8>>, [usize; 5])> {
            self.runtime.set_device(self.device_id)?;
            let mut payloads: Vec<Vec<u8>> = Vec::new();
            let mut counts = [0usize; 5];

            // Contract C-401: Reuse persistent lazily-initialized 2-slot `PinnedBuffer` bounce
            // ring sized for one 64-block super-blob (ZERO `cudaHostAlloc`/`cudaFreeHost` per
            // request; grown only if a future export ever exceeds tracked capacity).
            let max_chunk_blks = valid_blocks.len().min(QWEN4_V5_BLOCKS_PER_BLOB);
            let p1_max_blob = max_chunk_blks * p1_per_blk;
            let p2_max_blob = max_chunk_blks * p2_per_blk;
            let ssm_chunk_cap = p3_ssm_bytes
                .min(16 * 1024 * 1024)
                .max(gdn_ssm_slot_bytes);
            let bounce_cap = p1_max_blob
                .max(p2_max_blob)
                .max(ssm_chunk_cap)
                .max(p3_conv_bytes)
                .max(p4_ple_bytes)
                .max(4096);
            let mut bounce_guard = self.ssd_export_bounce.lock().map_err(|_| {
                Sm75Error::Internal("ssd_export_bounce mutex poisoned".to_string())
            })?;
            let need_alloc = match bounce_guard.as_ref() {
                Some(r) => r.cap_bytes < bounce_cap,
                None => true,
            };
            if need_alloc {
                *bounce_guard = Some(SsdExportBounceRing {
                    bufs: [
                        PinnedBuffer::new(Arc::clone(&self.runtime), bounce_cap)?,
                        PinnedBuffer::new(Arc::clone(&self.runtime), bounce_cap)?,
                    ],
                    events: [self.runtime.create_event()?, self.runtime.create_event()?],
                    cap_bytes: bounce_cap,
                });
            }
            let ring = bounce_guard.as_mut().unwrap();
            let SsdExportBounceRing {
                bufs: bounce,
                events: ev,
                ..
            } = ring;

            // Fence `copy_stream` on `self.stream` so all prior KV/Pool3 writes are visible to DMA.
            ev[0].record(&self.stream)?;
            self.copy_stream.wait_event(&ev[0])?;

            let inner_res = (|| -> Result<()> {
                let mut cur_slot = 0usize;
                let mut pending: Option<(usize, usize)> = None;

                // Pool 1: 64-block layer-major super-blobs (K[n_blk], V[n_blk] per QSA layer)
                // transferred via contiguous-run pinned D2H ping-pong on `copy_stream`.
                if p1_per_blk > 0 {
                    for blk_chunk in valid_blocks.chunks(QWEN4_V5_BLOCKS_PER_BLOB) {
                        let n_blk = blk_chunk.len();
                        let blob_bytes = n_blk * p1_per_blk;
                        let runs = qwen4_v5_contiguous_block_runs(blk_chunk);
                        let bslot = cur_slot;
                        cur_slot ^= 1;
                        let h_dst = &mut bounce[bslot].as_mut_slice()[..blob_bytes];
                        let mut off = 0usize;
                        for pool in &self.qsa_pools {
                            for &(rel_idx, phys_start, run_len) in &runs {
                                let h0 = off + rel_idx * one_kv_bytes;
                                let h1 = h0 + run_len * one_kv_bytes;
                                unsafe {
                                    let k_src = (pool.k_cache.as_ptr() as *const u8)
                                        .add(phys_start * one_kv_bytes)
                                        as *const c_void;
                                    self.runtime.memcpy_d2h_async(
                                        &mut h_dst[h0..h1],
                                        k_src,
                                        &self.copy_stream,
                                    )?;
                                }
                            }
                            off += n_blk * one_kv_bytes;
                            for &(rel_idx, phys_start, run_len) in &runs {
                                let h0 = off + rel_idx * one_kv_bytes;
                                let h1 = h0 + run_len * one_kv_bytes;
                                unsafe {
                                    let v_src = (pool.v_cache.as_ptr() as *const u8)
                                        .add(phys_start * one_kv_bytes)
                                        as *const c_void;
                                    self.runtime.memcpy_d2h_async(
                                        &mut h_dst[h0..h1],
                                        v_src,
                                        &self.copy_stream,
                                    )?;
                                }
                            }
                            off += n_blk * one_kv_bytes;
                        }
                        ev[bslot].record(&self.copy_stream)?;
                        if let Some((p_slot, p_len)) = pending.take() {
                            fast_event_sync_event(&ev[p_slot])?;
                            payloads.push(bounce[p_slot].as_slice()[..p_len].to_vec());
                        }
                        pending = Some((bslot, blob_bytes));
                        counts[0] += 1;
                    }
                }

                // Pool 2: 64-block layer-major super-blobs for QSA Indexer compressed-K pages.
                if p2_per_blk > 0 {
                    for blk_chunk in valid_blocks.chunks(QWEN4_V5_BLOCKS_PER_BLOB) {
                        let n_blk = blk_chunk.len();
                        let blob_bytes = n_blk * p2_per_blk;
                        let runs = qwen4_v5_contiguous_block_runs(blk_chunk);
                        let bslot = cur_slot;
                        cur_slot ^= 1;
                        let h_dst = &mut bounce[bslot].as_mut_slice()[..blob_bytes];
                        let mut off = 0usize;
                        for pool in &self.qsa_pools {
                            if let Some(ref ck) = pool.compressed_k_cache {
                                let comp_bytes = comp_page_size * pool.idx_dim * 2;
                                for &(rel_idx, phys_start, run_len) in &runs {
                                    let h0 = off + rel_idx * comp_bytes;
                                    let h1 = h0 + run_len * comp_bytes;
                                    unsafe {
                                        let src = (ck.as_ptr() as *const u8)
                                            .add(phys_start * comp_bytes)
                                            as *const c_void;
                                        self.runtime.memcpy_d2h_async(
                                            &mut h_dst[h0..h1],
                                            src,
                                            &self.copy_stream,
                                        )?;
                                    }
                                }
                                off += n_blk * comp_bytes;
                            }
                        }
                        ev[bslot].record(&self.copy_stream)?;
                        if let Some((p_slot, p_len)) = pending.take() {
                            fast_event_sync_event(&ev[p_slot])?;
                            payloads.push(bounce[p_slot].as_slice()[..p_len].to_vec());
                        }
                        pending = Some((bslot, blob_bytes));
                        counts[1] += 1;
                    }
                }

                // Drain final in-flight Pool 1/2 super-blob before capturing Pool 3/4.
                if let Some((p_slot, p_len)) = pending.take() {
                    fast_event_sync_event(&ev[p_slot])?;
                    payloads.push(bounce[p_slot].as_slice()[..p_len].to_vec());
                }

                // Pool 3: GDN FP32 SSM + FP16 Conv1D states via persistent pinned bounce buffer
                // (strictly reads GPU Pool3 checkpoint slot when `require_pool3_ckpt == true`).
                let use_ckpt = resolved_pool3_ckpt;
                let slot = live_slot % self.max_seq_slots;
                let live_ssm_stride = self.max_spec_slots * gdn_ssm_slot_bytes;
                let live_conv_stride = self.gdn_conv_state_len * self.gdn_conv_ch * 2;

                if p3_ssm_bytes > 0 {
                    let mut ssm_buf = vec![0u8; p3_ssm_bytes];
                    let layers_per_batch = (bounce_cap / gdn_ssm_slot_bytes.max(1)).max(1);
                    let mut l0 = 0usize;
                    while l0 < gdn_layers {
                        let l1 = (l0 + layers_per_batch).min(gdn_layers);
                        let batch_bytes = (l1 - l0) * gdn_ssm_slot_bytes;
                        let h_dst = &mut bounce[0].as_mut_slice()[..batch_bytes];
                        let mut off = 0usize;
                        for (gdn_idx, pool) in self.gdn_pools[l0..l1].iter().enumerate() {
                            let abs_idx = l0 + gdn_idx;
                            unsafe {
                                let src = if let Some(cs) = use_ckpt {
                                    (self.pool3_bank.gdn_ssm[abs_idx].as_ptr() as *const u8)
                                        .add(cs * gdn_ssm_slot_bytes)
                                        as *const c_void
                                } else {
                                    (pool.ssm_state.as_ptr() as *const u8)
                                        .add(slot * live_ssm_stride)
                                        as *const c_void
                                };
                                self.runtime.memcpy_d2h_async(
                                    &mut h_dst[off..off + gdn_ssm_slot_bytes],
                                    src,
                                    &self.copy_stream,
                                )?;
                            }
                            off += gdn_ssm_slot_bytes;
                        }
                        ev[0].record(&self.copy_stream)?;
                        fast_event_sync_event(&ev[0])?;
                        let dst_off = l0 * gdn_ssm_slot_bytes;
                        ssm_buf[dst_off..dst_off + batch_bytes]
                            .copy_from_slice(&bounce[0].as_slice()[..batch_bytes]);
                        l0 = l1;
                    }
                    payloads.push(ssm_buf);
                    counts[2] = 1;
                }
                if p3_conv_bytes > 0 {
                    let h_dst = &mut bounce[0].as_mut_slice()[..p3_conv_bytes];
                    let mut off = 0usize;
                    for (gdn_idx, pool) in self.gdn_pools.iter().enumerate() {
                        unsafe {
                            let src = if let Some(cs) = use_ckpt {
                                (self.pool3_bank.gdn_conv[gdn_idx].as_ptr() as *const u8)
                                    .add(cs * gdn_conv_slot_bytes)
                                    as *const c_void
                            } else {
                                (pool.conv_state.as_ptr() as *const u8).add(slot * live_conv_stride)
                                    as *const c_void
                            };
                            self.runtime.memcpy_d2h_async(
                                &mut h_dst[off..off + gdn_conv_slot_bytes],
                                src,
                                &self.copy_stream,
                            )?;
                        }
                        off += gdn_conv_slot_bytes;
                    }
                    ev[0].record(&self.copy_stream)?;
                    fast_event_sync_event(&ev[0])?;
                    payloads.push(bounce[0].as_slice()[..p3_conv_bytes].to_vec());
                    counts[3] = 1;
                }

                // Pool 4: PLE Dilated Conv1D state via persistent pinned bounce buffer.
                if p4_ple_bytes > 0 {
                    let live_ple_stride = self.ple_state_buf_len * QWEN4_HC_HIDDEN * 2;
                    unsafe {
                        let src =
                            match (use_ckpt, &self.pool3_bank.ple_conv, &self.ple_conv_state) {
                                (Some(cs), Some(ref pckpt), _) => (pckpt.as_ptr() as *const u8)
                                    .add(cs * p4_ple_bytes)
                                    as *const c_void,
                                (_, _, Some(ref plive)) if !require_pool3_ckpt => {
                                    (plive.as_ptr() as *const u8).add(slot * live_ple_stride)
                                        as *const c_void
                                }
                                _ => std::ptr::null(),
                            };
                        if !src.is_null() {
                            self.runtime.memcpy_d2h_async(
                                &mut bounce[1].as_mut_slice()[..p4_ple_bytes],
                                src,
                                &self.copy_stream,
                            )?;
                            ev[1].record(&self.copy_stream)?;
                            fast_event_sync_event(&ev[1])?;
                            payloads.push(bounce[1].as_slice()[..p4_ple_bytes].to_vec());
                            counts[4] = 1;
                        }
                    }
                }
                Ok(())
            })();

            // Always sync `copy_stream` BEFORE releasing `bounce_guard` so no DMA touches pinned RAM.
            let sync_res = self.copy_stream.synchronize();
            drop(bounce_guard);
            inner_res?;
            sync_res?;
            Ok((payloads, counts))
        })();

        let (payloads, counts) = match capture_res {
            Ok(v) => v,
            Err(err) => {
                coord.complete_ticket(ticket, Terminal::Failed);
                return Err(err);
            }
        };

        // Contract C-401: Hand raw payloads directly to background `HashPackPool` via
        // `submit_raw_rank_payload` so GPU worker threads return immediately without acquiring
        // `hash_pack_mu` or blocking on SHA-256!
        let manifest_key = key.to_string();
        let manifest_identity = identity.to_string();
        let manifest_provenance = format!("rank={}:tp={}:dcp={}", self.rank, self.tp, self.dcp);
        let manifest_kv_dtype = format!("{:?}", self.kv_dtype);
        let manifest_layout = format!(
            "qsa_p{}_dcp{}_sb{}",
            QWEN4_QSA_PAGE_SIZE, self.dcp, QWEN4_V5_BLOCKS_PER_BLOB
        );
        let expected_refs: usize = counts.iter().sum();

        // Pass `writer_id = 0` so committed blobs leave `f.lease == 0` and remain evictable under
        // quota (`disk_v5.rs:3551` protects `file_inc` via `post_keep` when `writer_id == 0`;
        // passing non-zero `rank` without `release_writer` would permanently pin ranks 1..3!).
        match coord.submit_raw_rank_payload(
            ticket,
            0u64,
            payloads,
            move |refs: &[BlobRef]| -> Result<DiskCheckpointManifest> {
                if refs.len() != expected_refs {
                    return Err(Sm75Error::Internal(format!(
                        "qwen4 v5 manifest ref count mismatch: got {}, expected {expected_refs}",
                        refs.len()
                    )));
                }
                let mut cursor = 0usize;
                let mut take_refs = |n: usize| -> Vec<BlobRef> {
                    let out = refs[cursor..cursor + n].to_vec();
                    cursor += n;
                    out
                };
                let q4_manifest = Qwen4PayloadManifest {
                    pool1_qsa_kv: take_refs(counts[0]),
                    pool2_indexer_k: take_refs(counts[1]),
                    pool3_gdn_ssm: take_refs(counts[2]),
                    pool3_gdn_conv: take_refs(counts[3]),
                    pool4_ple_conv: take_refs(counts[4]),
                };
                Ok(DiskCheckpointManifest {
                    key: manifest_key.clone(),
                    identity: manifest_identity,
                    family: "qwen4_full".to_string(),
                    kind: "prefix".to_string(),
                    length: prefix_len,
                    prefix: manifest_key,
                    provenance: manifest_provenance,
                    kv_dtype: manifest_kv_dtype,
                    layout: manifest_layout,
                    page_identity: Vec::new(),
                    kv_bundles: Vec::new(),
                    prompt_end,
                    payload: Some(ModelPayloadManifest::Qwen4(q4_manifest)),
                    created_ns: 0,
                })
            },
            None,
        ) {
            Ok(()) => Ok(AdmitOutcome::Accepted),
            Err(Sm75Error::CapacityUnavailable(_)) => Ok(AdmitOutcome::CapacityUnavailable),
            Err(err) => Err(err),
        }
    }

    /// Contract C-106: 8-thread LBA-sorted `O_DIRECT` V5 SSD checkpoint restore into GPU
    /// Qwen4 Pool 1 (QSA KV), Pool 2 (Indexer K), Pool 3 (GDN SSM+Conv), and Pool 4 (PLE Conv).
    pub fn restore_qwen4_checkpoint_from_ssd(
        &mut self,
        key: &str,
        identity: &str,
        dst_kv_block_ids: &[i32],
        dst_live_slot: usize,
    ) -> Result<Option<StreamBatchTelemetry>> {
        Ok(self
            .restore_qwen4_checkpoint_from_ssd_inner(key, identity, dst_kv_block_ids, dst_live_slot)?
            .map(|(_, telemetry)| telemetry))
    }

    pub(super) fn restore_qwen4_checkpoint_from_ssd_inner(
        &mut self,
        key: &str,
        identity: &str,
        dst_kv_block_ids: &[i32],
        dst_live_slot: usize,
    ) -> Result<Option<(u32, StreamBatchTelemetry)>> {
        let Some(ref store) = self.ssd_store else {
            return Ok(None);
        };
        let (manifest, mut session) = match store.open_stream(key, identity) {
            Ok(v) => v,
            Err(_) => return Ok(None),
        };
        let Some(ModelPayloadManifest::Qwen4(q4)) = manifest.payload else {
            session.finish();
            return Ok(None);
        };

        let mut reads: Vec<OwnedBlobRead> = Vec::new();
        let mut push_refs = |refs: &[BlobRef]| -> Result<()> {
            for r in refs {
                reads.push(OwnedBlobRead {
                    digest: r.sha256.clone(),
                    expected_bytes: r.bytes,
                    buf: AlignedBuf::new(r.bytes as usize)?,
                });
            }
            Ok(())
        };
        push_refs(&q4.pool1_qsa_kv)?;
        push_refs(&q4.pool2_indexer_k)?;
        push_refs(&q4.pool3_gdn_ssm)?;
        push_refs(&q4.pool3_gdn_conv)?;
        push_refs(&q4.pool4_ple_conv)?;

        let telemetry = session.read_batch_into_aligned_bufs(&mut reads)?;
        session.finish();

        self.runtime.set_device(self.device_id)?;
        let qsa_layers = self.qsa_pools.len();
        let gdn_layers = self.gdn_pools.len();
        let kv_row_bytes = self.kv_dtype.bytes_per_kv_head_token(256);
        let one_kv_bytes = QWEN4_QSA_PAGE_SIZE * self.qsa_kv_heads * kv_row_bytes;
        let comp_page_size = (QWEN4_QSA_PAGE_SIZE * self.dcp) / QWEN4_QSA_COMPRESS_RATIO;
        let p1_per_blk = qsa_layers * one_kv_bytes * 2;
        let p2_per_blk: usize = self
            .qsa_pools
            .iter()
            .map(|p| {
                if p.compressed_k_cache.is_some() {
                    comp_page_size * p.idx_dim * 2
                } else {
                    0
                }
            })
            .sum();
        let slot = dst_live_slot % self.max_seq_slots;
        let gdn_ssm_slot_bytes = self.gdn_v_heads * 128 * 128 * 4;
        let gdn_conv_slot_bytes = 3 * self.gdn_conv_ch * 2;
        let live_ssm_stride = self.max_spec_slots * gdn_ssm_slot_bytes;
        let live_conv_stride = self.gdn_conv_state_len * self.gdn_conv_ch * 2;

        // Transient 2-slot `PinnedBuffer` bounce ring overlaps CPU copy with GPU H2D DMA
        // (eliminating 1.29M unpinned host-blocking calls at 1M ctx; freed immediately on drop!).
        let max_p1_p2_blob = reads
            .iter()
            .take(q4.pool1_qsa_kv.len() + q4.pool2_indexer_k.len())
            .map(|r| r.buf.as_slice().len())
            .max()
            .unwrap_or(0);
        let ssm_chunk_cap = (gdn_layers * gdn_ssm_slot_bytes)
            .min(16 * 1024 * 1024)
            .max(gdn_ssm_slot_bytes);
        let p3_conv_max = gdn_layers * gdn_conv_slot_bytes;
        let p4_max = QWEN4_PLE_STATE_LEN * QWEN4_HC_HIDDEN * 2;
        let bounce_cap = max_p1_p2_blob
            .max(ssm_chunk_cap)
            .max(p3_conv_max)
            .max(p4_max)
            .max(4096);
        let mut bounce = [
            PinnedBuffer::new(Arc::clone(&self.runtime), bounce_cap)?,
            PinnedBuffer::new(Arc::clone(&self.runtime), bounce_cap)?,
        ];
        let ev = [self.runtime.create_event()?, self.runtime.create_event()?];

        let restore_res = (|| -> Result<()> {
            let mut in_flight = [false, false];
            let mut cur_slot = 0usize;
            let mut cursor = 0usize;

            // Restore Pool 1: layer-major super-blobs (`n_blk` inferred from blob byte length,
            // supporting 64-block full super-blobs, trailing partial super-blobs, AND legacy 1-block!).
            let mut blk_cursor = 0usize;
            for _ in 0..q4.pool1_qsa_kv.len() {
                let bytes = reads[cursor].buf.as_slice();
                cursor += 1;
                if p1_per_blk == 0 || bytes.len() < p1_per_blk {
                    continue;
                }
                let n_blk = bytes.len() / p1_per_blk;
                let used_bytes = n_blk * p1_per_blk;
                let dst_slice = if blk_cursor < dst_kv_block_ids.len() {
                    let end = (blk_cursor + n_blk).min(dst_kv_block_ids.len());
                    &dst_kv_block_ids[blk_cursor..end]
                } else {
                    &[]
                };
                blk_cursor += n_blk;
                let runs = qwen4_v5_contiguous_valid_block_runs(dst_slice, self.num_kv_blocks);
                if runs.is_empty() {
                    continue;
                }
                let bslot = cur_slot;
                cur_slot ^= 1;
                if in_flight[bslot] {
                    fast_event_sync_event(&ev[bslot])?;
                    in_flight[bslot] = false;
                }
                bounce[bslot].as_mut_slice()[..used_bytes].copy_from_slice(&bytes[..used_bytes]);
                let h_src = bounce[bslot].as_slice();
                let mut off = 0usize;
                for pool in &self.qsa_pools {
                    for &(rel_idx, phys_start, run_len) in &runs {
                        let h0 = off + rel_idx * one_kv_bytes;
                        let h1 = h0 + run_len * one_kv_bytes;
                        unsafe {
                            let k_dst = (pool.k_cache.raw_mut_ptr() as *mut u8)
                                .add(phys_start * one_kv_bytes)
                                as *mut c_void;
                            self.runtime
                                .memcpy_h2d_async(k_dst, &h_src[h0..h1], &self.stream)?;
                        }
                    }
                    off += n_blk * one_kv_bytes;
                    for &(rel_idx, phys_start, run_len) in &runs {
                        let h0 = off + rel_idx * one_kv_bytes;
                        let h1 = h0 + run_len * one_kv_bytes;
                        unsafe {
                            let v_dst = (pool.v_cache.raw_mut_ptr() as *mut u8)
                                .add(phys_start * one_kv_bytes)
                                as *mut c_void;
                            self.runtime
                                .memcpy_h2d_async(v_dst, &h_src[h0..h1], &self.stream)?;
                        }
                    }
                    off += n_blk * one_kv_bytes;
                }
                ev[bslot].record(&self.stream)?;
                in_flight[bslot] = true;
            }

            // Restore Pool 2: layer-major super-blobs for QSA Indexer compressed-K pages.
            let mut p2_blk_cursor = 0usize;
            for _ in 0..q4.pool2_indexer_k.len() {
                let bytes = reads[cursor].buf.as_slice();
                cursor += 1;
                if p2_per_blk == 0 || bytes.len() < p2_per_blk {
                    continue;
                }
                let n_blk = bytes.len() / p2_per_blk;
                let used_bytes = n_blk * p2_per_blk;
                let dst_slice = if p2_blk_cursor < dst_kv_block_ids.len() {
                    let end = (p2_blk_cursor + n_blk).min(dst_kv_block_ids.len());
                    &dst_kv_block_ids[p2_blk_cursor..end]
                } else {
                    &[]
                };
                p2_blk_cursor += n_blk;
                let runs = qwen4_v5_contiguous_valid_block_runs(dst_slice, self.num_kv_blocks);
                if runs.is_empty() {
                    continue;
                }
                let bslot = cur_slot;
                cur_slot ^= 1;
                if in_flight[bslot] {
                    fast_event_sync_event(&ev[bslot])?;
                    in_flight[bslot] = false;
                }
                bounce[bslot].as_mut_slice()[..used_bytes].copy_from_slice(&bytes[..used_bytes]);
                let h_src = bounce[bslot].as_slice();
                let mut off = 0usize;
                for pool in &self.qsa_pools {
                    if let Some(ref ck) = pool.compressed_k_cache {
                        let comp_bytes = comp_page_size * pool.idx_dim * 2;
                        for &(rel_idx, phys_start, run_len) in &runs {
                            let h0 = off + rel_idx * comp_bytes;
                            let h1 = h0 + run_len * comp_bytes;
                            unsafe {
                                let dst = (ck.raw_mut_ptr() as *mut u8)
                                    .add(phys_start * comp_bytes)
                                    as *mut c_void;
                                self.runtime
                                    .memcpy_h2d_async(dst, &h_src[h0..h1], &self.stream)?;
                            }
                        }
                        off += n_blk * comp_bytes;
                    }
                }
                ev[bslot].record(&self.stream)?;
                in_flight[bslot] = true;
            }

            // Restore Pool 3: GDN SSM + Conv1D via pinned bounce buffer.
            if !q4.pool3_gdn_ssm.is_empty() {
                let bytes = reads[cursor].buf.as_slice();
                cursor += q4.pool3_gdn_ssm.len();
                let avail_layers = (bytes.len() / gdn_ssm_slot_bytes.max(1)).min(gdn_layers);
                let layers_per_batch = (bounce_cap / gdn_ssm_slot_bytes.max(1)).max(1);
                let mut l0 = 0usize;
                while l0 < avail_layers {
                    let l1 = (l0 + layers_per_batch).min(avail_layers);
                    let batch_bytes = (l1 - l0) * gdn_ssm_slot_bytes;
                    let src_off = l0 * gdn_ssm_slot_bytes;
                    let bslot = cur_slot;
                    cur_slot ^= 1;
                    if in_flight[bslot] {
                        fast_event_sync_event(&ev[bslot])?;
                        in_flight[bslot] = false;
                    }
                    bounce[bslot].as_mut_slice()[..batch_bytes]
                        .copy_from_slice(&bytes[src_off..src_off + batch_bytes]);
                    let h_src = bounce[bslot].as_slice();
                    let mut off = 0usize;
                    for pool in &self.gdn_pools[l0..l1] {
                        unsafe {
                            let dst = (pool.ssm_state.raw_mut_ptr() as *mut u8)
                                .add(slot * live_ssm_stride)
                                as *mut c_void;
                            self.runtime.memcpy_h2d_async(
                                dst,
                                &h_src[off..off + gdn_ssm_slot_bytes],
                                &self.stream,
                            )?;
                        }
                        off += gdn_ssm_slot_bytes;
                    }
                    ev[bslot].record(&self.stream)?;
                    in_flight[bslot] = true;
                    l0 = l1;
                }
            }
            if !q4.pool3_gdn_conv.is_empty() {
                let bytes = reads[cursor].buf.as_slice();
                cursor += q4.pool3_gdn_conv.len();
                let avail_layers = (bytes.len() / gdn_conv_slot_bytes.max(1)).min(gdn_layers);
                let copy_bytes = avail_layers * gdn_conv_slot_bytes;
                if copy_bytes > 0 {
                    let bslot = cur_slot;
                    cur_slot ^= 1;
                    if in_flight[bslot] {
                        fast_event_sync_event(&ev[bslot])?;
                        in_flight[bslot] = false;
                    }
                    bounce[bslot].as_mut_slice()[..copy_bytes]
                        .copy_from_slice(&bytes[..copy_bytes]);
                    let h_src = bounce[bslot].as_slice();
                    let mut off = 0usize;
                    for pool in &self.gdn_pools[..avail_layers] {
                        unsafe {
                            let dst = (pool.conv_state.raw_mut_ptr() as *mut u8)
                                .add(slot * live_conv_stride)
                                as *mut c_void;
                            self.runtime.memcpy_h2d_async(
                                dst,
                                &h_src[off..off + gdn_conv_slot_bytes],
                                &self.stream,
                            )?;
                        }
                        off += gdn_conv_slot_bytes;
                    }
                    ev[bslot].record(&self.stream)?;
                    in_flight[bslot] = true;
                }
            }
            // Restore Pool 4: PLE Conv1D via pinned bounce buffer.
            if !q4.pool4_ple_conv.is_empty() {
                let bytes = reads[cursor].buf.as_slice();
                if let Some(ref ple_live) = self.ple_conv_state {
                    let p4_bytes = (QWEN4_PLE_STATE_LEN * QWEN4_HC_HIDDEN * 2).min(bytes.len());
                    if p4_bytes > 0 {
                        let live_ple_stride = self.ple_state_buf_len * QWEN4_HC_HIDDEN * 2;
                        let bslot = cur_slot;
                        if in_flight[bslot] {
                            fast_event_sync_event(&ev[bslot])?;
                        }
                        bounce[bslot].as_mut_slice()[..p4_bytes]
                            .copy_from_slice(&bytes[..p4_bytes]);
                        unsafe {
                            let dst = (ple_live.raw_mut_ptr() as *mut u8)
                                .add(slot * live_ple_stride)
                                as *mut c_void;
                            self.runtime.memcpy_h2d_async(
                                dst,
                                &bounce[bslot].as_slice()[..p4_bytes],
                                &self.stream,
                            )?;
                        }
                    }
                }
            }
            Ok(())
        })();

        // Always sync `self.stream` ONCE before `bounce` drops so all pinned H2D DMAs complete!
        let sync_res = self.stream.synchronize();
        restore_res?;
        sync_res?;
        self.slot_uploaded_bt_len[slot] = 0;
        self.ssd_restored_slots[slot] = true;
        if let Some(ref coord) = self.ssd_coord {
            coord
                .metrics()
                .record_restore(telemetry.bytes_read, telemetry.mib_per_s);
        }
        Ok(Some((manifest.length, telemetry)))
    }
}
