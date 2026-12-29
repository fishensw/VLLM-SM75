//! Encoding pipelines (cache, streaming, ephemeral GPU, resident GPU, and CPU reference) for `Qwen3VisionTransformer`.

use super::*;

impl Qwen3VisionTransformer {
    /// Encode images through an explicit `VisionEmbedCache`, avoiding preprocessing and GPU upload
    /// on cache hits and deduplicating repeated misses within the same batch.
    pub fn encode_images_with_cache(
        &self,
        images: &[DecodedImage],
        cache: &VisionEmbedCache,
    ) -> Result<VisionBatch> {
        validate_image_count(images.len(), self.max_images_per_prompt)?;
        if images.is_empty() {
            return Ok(VisionBatch::default());
        }
        if !self.residency_mode.is_enabled() {
            return Err(Sm75Error::Vision(
                "Qwen vision encoder is disabled (SM75_VISION=0)".to_string(),
            ));
        }
        if !cache.is_enabled() {
            return self.encode_images_uncached(images);
        }

        let geom_digest = compute_qwen_geom_digest(
            &self.geometry,
            &self.preprocess,
            self.pos_table_grid_h,
            self.pos_table_grid_w,
            self.rope_theta,
            self.norm_eps,
        );
        let model_tag = self.model_tag();
        let out_hidden = self.geometry.out_hidden_size as usize;
        let expected_taps = self.geometry.deepstack_visual_indexes.len();

        let mut slots: Vec<Option<Arc<CachedVisionOutput>>> = vec![None; images.len()];
        let mut hashes: Vec<[u8; 32]> = Vec::with_capacity(images.len());
        let mut keys: Vec<VisionEmbedKey> = Vec::with_capacity(images.len());
        let mut unique_miss_idx: Vec<usize> = Vec::new();
        let mut miss_key_to_unique: HashMap<[u8; 32], usize> = HashMap::new();
        let mut slot_to_unique: Vec<Option<usize>> = vec![None; images.len()];

        for (i, img) in images.iter().enumerate() {
            let content_hash = compute_decoded_image_hash(img)
                .map_err(|e| Sm75Error::Vision(format!("image[{i}] hash: {e}")))?;
            let key = VisionEmbedKey::new(content_hash, geom_digest, model_tag.clone());
            if let Some(hit) = cache.get(&key) {
                let valid_main =
                    hit.patch_embeds_f16.len() == (hit.num_merged_tokens as usize) * out_hidden;
                let valid_taps = hit.deepstack_embeds.len() == expected_taps
                    && hit
                        .deepstack_embeds
                        .iter()
                        .all(|t| t.len() == (hit.num_merged_tokens as usize) * out_hidden);
                if valid_main && valid_taps {
                    slots[i] = Some(hit);
                    hashes.push(content_hash);
                    keys.push(key);
                    continue;
                }
            }
            let u_pos = *miss_key_to_unique.entry(content_hash).or_insert_with(|| {
                let next = unique_miss_idx.len();
                unique_miss_idx.push(i);
                next
            });
            slot_to_unique[i] = Some(u_pos);
            hashes.push(content_hash);
            keys.push(key);
        }

        if !unique_miss_idx.is_empty() {
            let ds_layer_indexes = self.geometry.deepstack_visual_indexes.clone();
            let mut unique_cached: Vec<Arc<CachedVisionOutput>> =
                Vec::with_capacity(unique_miss_idx.len());
            let mut miss_cursor = 0usize;
            let mut store_chunk =
                |chunk: &[PreprocessedImage],
                 chunk_final: Vec<u16>,
                 chunk_ds: Vec<Vec<u16>>|
                 -> Result<()> {
                    let mut tok_cursor = 0usize;
                    for pre in chunk {
                        let orig_idx = unique_miss_idx[miss_cursor];
                        miss_cursor += 1;
                        let n_tok = pre.num_merged_tokens as usize;
                        let start = tok_cursor * out_hidden;
                        let end = (tok_cursor + n_tok) * out_hidden;
                        let main = chunk_final[start..end].to_vec();
                        let ds_taps: Vec<Vec<u16>> = chunk_ds
                            .iter()
                            .map(|data| data[start..end].to_vec())
                            .collect();
                        let cached = Arc::new(
                            CachedVisionOutput::new(main, pre.grid_thw, pre.num_merged_tokens)
                                .with_deepstack(ds_taps, ds_layer_indexes.clone()),
                        );
                        let _ = cache.insert_arc(keys[orig_idx].clone(), Arc::clone(&cached));
                        unique_cached.push(cached);
                        tok_cursor += n_tok;
                    }
                    Ok(())
                };

            let mut encoded_on_gpu = false;
            if self.gpu_resident_real_cuda.load(Ordering::Acquire) {
                let guard = self.gpu.lock().map_err(|_| {
                    Sm75Error::Internal(
                        "Qwen3VisionTransformer GPU backend mutex poisoned".to_string(),
                    )
                })?;
                if let Some(ref gpu) = *guard {
                    if gpu.runtime.backend() == CudaBackend::RealCuda {
                        gpu.runtime.set_device(gpu.device_id)?;
                        tracing::debug!(
                            num_images = unique_miss_idx.len(),
                            depth = self.geometry.depth,
                            backend = "sm75_gpu_resident",
                            "streaming multimodal vision cache misses"
                        );
                        self.encode_images_gpu_streaming_with_cb(
                            gpu,
                            images,
                            &unique_miss_idx,
                            &mut store_chunk,
                        )?;
                        encoded_on_gpu = true;
                    }
                }
            }
            if !encoded_on_gpu {
                if let Some(ref ctx) = self.ephemeral_ctx {
                    if ctx.runtime.backend() == CudaBackend::RealCuda {
                        if let Some(ref hw) = self.host_weights {
                            tracing::debug!(
                                num_images = unique_miss_idx.len(),
                                depth = self.geometry.depth,
                                backend = "sm75_gpu_ephemeral",
                                "streaming multimodal vision cache misses"
                            );
                            self.encode_images_ephemeral_gpu_streaming_with_cb(
                                ctx,
                                hw,
                                images,
                                &unique_miss_idx,
                                &mut store_chunk,
                            )?;
                            encoded_on_gpu = true;
                        }
                    }
                }
            }
            if !encoded_on_gpu {
                let backend_label = if self.host_weights.is_some() {
                    "cpu_real_weights"
                } else {
                    "cpu_mock"
                };
                tracing::debug!(
                    num_images = unique_miss_idx.len(),
                    depth = self.geometry.depth,
                    backend = backend_label,
                    "streaming multimodal vision cache misses"
                );
                for &orig_idx in &unique_miss_idx {
                    let pre = preprocess_image(&images[orig_idx], &self.preprocess).map_err(
                        |e| Sm75Error::Vision(format!("preprocess image[{orig_idx}]: {e}")),
                    )?;
                    let single_batch = if let Some(ref hw) = self.host_weights {
                        self.encode_images_real_cpu(hw, std::slice::from_ref(&pre))?
                    } else {
                        self.encode_images_cpu(std::slice::from_ref(&pre))?
                    };
                    let grid = pre.grid_thw;
                    let n_tok = pre.num_merged_tokens;
                    drop(pre);
                    let ds_taps: Vec<Vec<u16>> = single_batch
                        .deepstack_embeds
                        .into_iter()
                        .map(|(_, data)| data)
                        .collect();
                    let cached = Arc::new(
                        CachedVisionOutput::new(single_batch.patch_embeds_f16, grid, n_tok)
                            .with_deepstack(ds_taps, ds_layer_indexes.clone()),
                    );
                    let _ = cache.insert_arc(keys[orig_idx].clone(), Arc::clone(&cached));
                    unique_cached.push(cached);
                }
            }

            for (i, u_opt) in slot_to_unique.into_iter().enumerate() {
                if let Some(u_pos) = u_opt {
                    slots[i] = Some(Arc::clone(&unique_cached[u_pos]));
                }
            }
        }

        let mut grid_thw = Vec::with_capacity(images.len());
        let mut tokens_per_image = Vec::with_capacity(images.len());
        let mut total_tokens = 0usize;
        for s in &slots {
            let entry = s.as_ref().ok_or_else(|| {
                Sm75Error::Internal("vision embed cache assembly missing slot".to_string())
            })?;
            grid_thw.push(entry.grid_thw);
            tokens_per_image.push(entry.num_merged_tokens);
            total_tokens += entry.num_merged_tokens as usize;
        }

        let mut patch_embeds_f16 = Vec::with_capacity(total_tokens * out_hidden);
        let mut deepstack_embeds: Vec<(u32, Vec<u16>)> = self
            .geometry
            .deepstack_visual_indexes
            .iter()
            .map(|&layer_idx| (layer_idx, Vec::with_capacity(total_tokens * out_hidden)))
            .collect();

        for entry in slots.iter().flatten() {
            patch_embeds_f16.extend_from_slice(&entry.patch_embeds_f16);
            for (tap_pos, tap) in entry.deepstack_embeds.iter().enumerate() {
                deepstack_embeds[tap_pos].1.extend_from_slice(tap);
            }
        }

        let mrope_pos_ids =
            build_vision_only_mrope_3d_positions(&grid_thw, self.geometry.spatial_merge_size)?;

        Ok(VisionBatch {
            num_images: images.len() as u32,
            tokens_per_image,
            grid_thw,
            patch_embeds_f16,
            deepstack_embeds,
            mrope_pos_ids,
            mrope_position_delta: 0,
            mm_block_hashes: hashes,
        })
    }

    /// Encode images through an explicit cache and attach full mixed text + image 3D MRoPE IDs.
    pub fn encode_images_with_prompt_and_cache(
        &self,
        images: &[DecodedImage],
        token_ids: &[u32],
        image_token_id: u32,
        vision_start_token_id: u32,
        cache: &VisionEmbedCache,
    ) -> Result<VisionBatch> {
        let mut batch = self.encode_images_with_cache(images, cache)?;
        batch.mrope_pos_ids = build_mrope_3d_positions(
            token_ids,
            image_token_id,
            vision_start_token_id,
            &batch.grid_thw,
            self.geometry.spatial_merge_size,
        )?;
        batch.mrope_position_delta = compute_mrope_position_delta(&batch.mrope_pos_ids);
        Ok(batch)
    }

    /// Encode images through an explicit cache and return `(VisionBatch, mrope_position_delta)`.
    pub fn encode_images_with_prompt_and_delta_and_cache(
        &self,
        images: &[DecodedImage],
        token_ids: &[u32],
        image_token_id: u32,
        vision_start_token_id: u32,
        cache: &VisionEmbedCache,
    ) -> Result<(VisionBatch, i32)> {
        let mut batch = self.encode_images_with_cache(images, cache)?;
        let (pos_ids, delta) = build_mrope_3d_positions_with_delta(
            token_ids,
            image_token_id,
            vision_start_token_id,
            &batch.grid_thw,
            self.geometry.spatial_merge_size,
        )?;
        batch.mrope_pos_ids = pos_ids;
        batch.mrope_position_delta = delta;
        Ok((batch, delta))
    }

    /// Encode an ordered mixed slice of still images and decoded videos in exact reading order,
    /// using `self.embed_cache` when attached and streaming all misses through the O(1) GPU
    /// micro-batch arena.
    pub fn encode_media_slices(
        &self,
        media: &[MediaInput],
        video_cfg: &VideoPreprocessConfig,
    ) -> Result<VisionBatch> {
        self.encode_media_internal(
            MediaStorage::Borrowed(media),
            video_cfg,
            self.embed_cache.as_deref(),
        )
    }

    /// Encode an ordered mixed slice of still images and decoded videos through an explicit
    /// `VisionEmbedCache` (using `pair_hash` for frame-pair reuse).
    pub fn encode_media_slices_with_cache(
        &self,
        media: &[MediaInput],
        video_cfg: &VideoPreprocessConfig,
        cache: &VisionEmbedCache,
    ) -> Result<VisionBatch> {
        self.encode_media_internal(MediaStorage::Borrowed(media), video_cfg, Some(cache))
    }

    /// Encode owned `Vec<MediaInput>` through an optional `VisionEmbedCache`, releasing host RGB
    /// frame buffers immediately after each slice/chunk is consumed so 64-128 frame videos keep
    /// both host RAM and GPU VRAM bounded.
    pub fn encode_media_owned_with_cache(
        &self,
        media: Vec<MediaInput>,
        video_cfg: &VideoPreprocessConfig,
        cache: Option<&VisionEmbedCache>,
    ) -> Result<VisionBatch> {
        let effective_cache = cache.or(self.embed_cache.as_deref());
        self.encode_media_internal(MediaStorage::Owned(media), video_cfg, effective_cache)
    }

    /// Encode mixed media and attach full prompt 3D MRoPE positions matching any pad token in
    /// `pad_token_ids` (e.g. `&[sp.image_pad, sp.video_pad]`) together with `mrope_position_delta`.
    pub fn encode_media_with_prompt_and_delta(
        &self,
        media: &[MediaInput],
        video_cfg: &VideoPreprocessConfig,
        token_ids: &[u32],
        pad_token_ids: &[u32],
        vision_start_id: u32,
        cache: Option<&VisionEmbedCache>,
    ) -> Result<(VisionBatch, i32)> {
        let effective_cache = cache.or(self.embed_cache.as_deref());
        let mut batch =
            self.encode_media_internal(MediaStorage::Borrowed(media), video_cfg, effective_cache)?;
        let (pos_ids, delta) = build_mrope_3d_positions_with_delta_multi(
            token_ids,
            pad_token_ids,
            vision_start_id,
            &batch.grid_thw,
            self.geometry.spatial_merge_size,
        )?;
        batch.mrope_pos_ids = pos_ids;
        batch.mrope_position_delta = delta;
        Ok((batch, delta))
    }

    fn encode_media_internal(
        &self,
        mut storage: MediaStorage<'_>,
        video_cfg: &VideoPreprocessConfig,
        cache: Option<&VisionEmbedCache>,
    ) -> Result<VisionBatch> {
        if storage.as_slice().is_empty() {
            return Ok(VisionBatch::default());
        }
        if !self.residency_mode.is_enabled() {
            return Err(Sm75Error::Vision(
                "Qwen vision encoder is disabled (SM75_VISION=0)".to_string(),
            ));
        }

        let mut num_still_images = 0usize;
        let mut num_videos = 0usize;
        for item in storage.as_slice() {
            match item {
                MediaInput::Image(_) => num_still_images += 1,
                MediaInput::Video(_) => num_videos += 1,
            }
        }
        validate_image_count(num_still_images, self.max_images_per_prompt)?;
        validate_video_count(num_videos, MAX_CONFIG_VIDEOS_PER_PROMPT)?;
        if num_videos > 0
            && (video_cfg.patch_size != self.geometry.patch_size
                || video_cfg.merge_size != self.geometry.spatial_merge_size
                || video_cfg.temporal_patch_size != self.geometry.temporal_patch_size)
        {
            return Err(Sm75Error::Vision(format!(
                "VideoPreprocessConfig (patch={}, merge={}, temporal={}) does not match VisionGeometry (patch={}, merge={}, temporal={})",
                video_cfg.patch_size,
                video_cfg.merge_size,
                video_cfg.temporal_patch_size,
                self.geometry.patch_size,
                self.geometry.spatial_merge_size,
                self.geometry.temporal_patch_size
            )));
        }

        let img_geom_digest = compute_qwen_geom_digest(
            &self.geometry,
            &self.preprocess,
            self.pos_table_grid_h,
            self.pos_table_grid_w,
            self.rope_theta,
            self.norm_eps,
        );
        let vid_geom_digest = compute_qwen_video_geom_digest(
            &self.geometry,
            video_cfg,
            self.pos_table_grid_h,
            self.pos_table_grid_w,
            self.rope_theta,
            self.norm_eps,
        );
        let model_tag = self.model_tag();
        let out_hidden = self.geometry.out_hidden_size as usize;
        let expected_taps = self.geometry.deepstack_visual_indexes.len();

        let mut planned: Vec<PlannedMediaSlice> = Vec::new();
        for (media_idx, item) in storage.as_slice().iter().enumerate() {
            match item {
                MediaInput::Image(img) => {
                    let content_hash = compute_decoded_image_hash(img)
                        .map_err(|e| Sm75Error::Vision(format!("media[{media_idx}] image hash: {e}")))?;
                    let key = VisionEmbedKey::new(content_hash, img_geom_digest, model_tag.clone());
                    planned.push(PlannedMediaSlice::Image {
                        media_idx,
                        content_hash,
                        key,
                    });
                }
                MediaInput::Video(vid) => {
                    let plan = plan_video_frames(vid, video_cfg)
                        .map_err(|e| Sm75Error::Vision(format!("media[{media_idx}] video plan: {e}")))?;
                    for (pair_idx, (frame_indices, midpoint_ts_sec)) in
                        plan.pairs.into_iter().enumerate()
                    {
                        let pair_hash =
                            compute_video_pair_hash(vid, &frame_indices, plan.out_h, plan.out_w)
                                .map_err(|e| {
                                    Sm75Error::Vision(format!(
                                        "media[{media_idx}] video pair[{pair_idx}] hash: {e}"
                                    ))
                                })?;
                        let key =
                            VisionEmbedKey::new(pair_hash, vid_geom_digest, model_tag.clone());
                        planned.push(PlannedMediaSlice::VideoPair {
                            media_idx,
                            frame_indices,
                            out_h: plan.out_h,
                            out_w: plan.out_w,
                            expected_grid: plan.grid_thw,
                            expected_tokens: plan.num_merged_tokens as u32,
                            midpoint_ts_sec,
                            pair_hash,
                            key,
                        });
                    }
                }
            }
        }

        let total_slices = planned.len();
        if total_slices == 0 {
            return Ok(VisionBatch::default());
        }

        let active_cache = cache.filter(|c| c.is_enabled());
        let mut slots: Vec<Option<Arc<CachedVisionOutput>>> = vec![None; total_slices];
        let mut hashes: Vec<[u8; 32]> = Vec::with_capacity(total_slices);
        let mut unique_miss_plan_idx: Vec<usize> = Vec::new();
        let mut miss_key_to_unique: HashMap<VisionEmbedKey, usize> = HashMap::new();
        let mut slot_to_unique: Vec<Option<usize>> = vec![None; total_slices];

        for (slot_idx, item) in planned.iter().enumerate() {
            let (hash, key, expected_shape) = match item {
                PlannedMediaSlice::Image {
                    content_hash, key, ..
                } => (*content_hash, key, None),
                PlannedMediaSlice::VideoPair {
                    pair_hash,
                    key,
                    expected_grid,
                    expected_tokens,
                    ..
                } => (*pair_hash, key, Some((*expected_grid, *expected_tokens))),
            };

            if let Some(c) = active_cache {
                if let Some(hit) = c.get(key) {
                    let valid_main =
                        hit.patch_embeds_f16.len() == (hit.num_merged_tokens as usize) * out_hidden;
                    let valid_taps = hit.deepstack_embeds.len() == expected_taps
                        && hit
                            .deepstack_embeds
                            .iter()
                            .all(|t| t.len() == (hit.num_merged_tokens as usize) * out_hidden);
                    let valid_shape = match expected_shape {
                        Some((eg, et)) => hit.grid_thw == eg && hit.num_merged_tokens == et,
                        None => true,
                    };
                    if valid_main && valid_taps && valid_shape {
                        slots[slot_idx] = Some(hit);
                        hashes.push(hash);
                        continue;
                    }
                }
            }

            let u_pos = *miss_key_to_unique.entry(key.clone()).or_insert_with(|| {
                let next = unique_miss_plan_idx.len();
                unique_miss_plan_idx.push(slot_idx);
                next
            });
            slot_to_unique[slot_idx] = Some(u_pos);
            hashes.push(hash);
        }

        if !unique_miss_plan_idx.is_empty() {
            // Track remaining miss references per source image / video frame so Owned RGB buffers
            // are released immediately after their last miss slice is preprocessed.
            let mut img_refs: HashMap<usize, usize> = HashMap::new();
            let mut vid_frame_refs: HashMap<(usize, usize), usize> = HashMap::new();
            for &plan_idx in &unique_miss_plan_idx {
                match &planned[plan_idx] {
                    PlannedMediaSlice::Image { media_idx, .. } => {
                        *img_refs.entry(*media_idx).or_insert(0) += 1;
                    }
                    PlannedMediaSlice::VideoPair {
                        media_idx,
                        frame_indices,
                        ..
                    } => {
                        let mut seen = Vec::with_capacity(frame_indices.len());
                        for &fi in frame_indices {
                            if !seen.contains(&fi) {
                                seen.push(fi);
                                *vid_frame_refs.entry((*media_idx, fi)).or_insert(0) += 1;
                            }
                        }
                    }
                }
            }
            storage.release_unreferenced(&img_refs, &vid_frame_refs);

            let ds_layer_indexes = self.geometry.deepstack_visual_indexes.clone();
            let mut unique_cached: Vec<Arc<CachedVisionOutput>> =
                Vec::with_capacity(unique_miss_plan_idx.len());
            let mut miss_cursor = 0usize;

            let mut store_chunk =
                |chunk: &[PreprocessedImage],
                 chunk_final: Vec<u16>,
                 chunk_ds: Vec<Vec<u16>>|
                 -> Result<()> {
                    let mut tok_cursor = 0usize;
                    for pre in chunk {
                        let plan_idx = unique_miss_plan_idx[miss_cursor];
                        miss_cursor += 1;
                        let n_tok = pre.num_merged_tokens as usize;
                        let start = tok_cursor * out_hidden;
                        let end = (tok_cursor + n_tok) * out_hidden;
                        let main = chunk_final[start..end].to_vec();
                        let ds_taps: Vec<Vec<u16>> = chunk_ds
                            .iter()
                            .map(|data| data[start..end].to_vec())
                            .collect();
                        let cached = Arc::new(
                            CachedVisionOutput::new(main, pre.grid_thw, pre.num_merged_tokens)
                                .with_deepstack(ds_taps, ds_layer_indexes.clone()),
                        );
                        if let Some(c) = active_cache {
                            let key = match &planned[plan_idx] {
                                PlannedMediaSlice::Image { key, .. }
                                | PlannedMediaSlice::VideoPair { key, .. } => key.clone(),
                            };
                            let _ = c.insert_arc(key, Arc::clone(&cached));
                        }
                        unique_cached.push(cached);
                        tok_cursor += n_tok;
                    }
                    Ok(())
                };

            let mut preprocess_miss = |miss_i: usize| -> Result<PreprocessedImage> {
                let plan_idx = unique_miss_plan_idx[miss_i];
                match &planned[plan_idx] {
                    PlannedMediaSlice::Image { media_idx, .. } => {
                        let img = match &storage.as_slice()[*media_idx] {
                            MediaInput::Image(im) => im,
                            MediaInput::Video(_) => {
                                return Err(Sm75Error::Internal(
                                    "planned image slice pointed to video media".to_string(),
                                ));
                            }
                        };
                        let pre = preprocess_image(img, &self.preprocess).map_err(|e| {
                            Sm75Error::Vision(format!("preprocess media[{media_idx}] image: {e}"))
                        })?;
                        if let Some(rem) = img_refs.get_mut(media_idx) {
                            *rem = rem.saturating_sub(1);
                            if *rem == 0 {
                                storage.release_image_rgb(*media_idx);
                            }
                        }
                        Ok(pre)
                    }
                    PlannedMediaSlice::VideoPair {
                        media_idx,
                        frame_indices,
                        out_h,
                        out_w,
                        midpoint_ts_sec,
                        ..
                    } => {
                        let vid = match &storage.as_slice()[*media_idx] {
                            MediaInput::Video(v) => v,
                            MediaInput::Image(_) => {
                                return Err(Sm75Error::Internal(
                                    "planned video slice pointed to image media".to_string(),
                                ));
                            }
                        };
                        let pre_vid = preprocess_video_pair(
                            vid,
                            frame_indices,
                            *out_h,
                            *out_w,
                            *midpoint_ts_sec,
                            video_cfg,
                        )
                        .map_err(|e| {
                            Sm75Error::Vision(format!(
                                "preprocess media[{media_idx}] video pair: {e}"
                            ))
                        })?;
                        let mut seen = Vec::with_capacity(frame_indices.len());
                        for &fi in frame_indices {
                            if !seen.contains(&fi) {
                                seen.push(fi);
                                if let Some(rem) = vid_frame_refs.get_mut(&(*media_idx, fi)) {
                                    *rem = rem.saturating_sub(1);
                                    if *rem == 0 {
                                        storage.release_video_frame_rgb(*media_idx, fi);
                                    }
                                }
                            }
                        }
                        Ok(pre_vid.slice)
                    }
                }
            };

            let miss_count = unique_miss_plan_idx.len();
            let mut encoded_on_gpu = false;
            if self.gpu_resident_real_cuda.load(Ordering::Acquire) {
                let guard = self.gpu.lock().map_err(|_| {
                    Sm75Error::Internal(
                        "Qwen3VisionTransformer GPU backend mutex poisoned".to_string(),
                    )
                })?;
                if let Some(ref gpu) = *guard {
                    if gpu.runtime.backend() == CudaBackend::RealCuda {
                        gpu.runtime.set_device(gpu.device_id)?;
                        tracing::debug!(
                            miss_slices = miss_count,
                            total_slices,
                            depth = self.geometry.depth,
                            backend = "sm75_gpu_resident",
                            "streaming mixed media vision slices"
                        );
                        self.encode_preprocessed_gpu_streaming_with_cb(
                            gpu,
                            miss_count,
                            &mut preprocess_miss,
                            &mut store_chunk,
                        )?;
                        encoded_on_gpu = true;
                    }
                }
            }
            if !encoded_on_gpu {
                if let Some(ref ctx) = self.ephemeral_ctx {
                    if ctx.runtime.backend() == CudaBackend::RealCuda {
                        if let Some(ref hw) = self.host_weights {
                            tracing::debug!(
                                miss_slices = miss_count,
                                total_slices,
                                depth = self.geometry.depth,
                                backend = "sm75_gpu_ephemeral",
                                "streaming mixed media vision slices"
                            );
                            self.encode_preprocessed_ephemeral_gpu_streaming_with_cb(
                                ctx,
                                hw,
                                miss_count,
                                &mut preprocess_miss,
                                &mut store_chunk,
                            )?;
                            encoded_on_gpu = true;
                        }
                    }
                }
            }
            if !encoded_on_gpu {
                let backend_label = if self.host_weights.is_some() {
                    "cpu_real_weights"
                } else {
                    "cpu_mock"
                };
                tracing::debug!(
                    miss_slices = miss_count,
                    total_slices,
                    depth = self.geometry.depth,
                    backend = backend_label,
                    "streaming mixed media vision slices"
                );
                for miss_i in 0..miss_count {
                    let pre = preprocess_miss(miss_i)?;
                    let single_batch = if let Some(ref hw) = self.host_weights {
                        self.encode_images_real_cpu(hw, std::slice::from_ref(&pre))?
                    } else {
                        self.encode_images_cpu(std::slice::from_ref(&pre))?
                    };
                    let ds_taps: Vec<Vec<u16>> = single_batch
                        .deepstack_embeds
                        .into_iter()
                        .map(|(_, data)| data)
                        .collect();
                    store_chunk(
                        std::slice::from_ref(&pre),
                        single_batch.patch_embeds_f16,
                        ds_taps,
                    )?;
                    drop(pre);
                }
            }

            for (slot_idx, u_opt) in slot_to_unique.into_iter().enumerate() {
                if let Some(u_pos) = u_opt {
                    slots[slot_idx] = Some(Arc::clone(&unique_cached[u_pos]));
                }
            }
        } else {
            // Every slice hit cache; release all Owned RGB buffers immediately.
            storage.release_all();
        }

        let mut grid_thw = Vec::with_capacity(total_slices);
        let mut tokens_per_image = Vec::with_capacity(total_slices);
        let mut total_tokens = 0usize;
        for s in &slots {
            let entry = s.as_ref().ok_or_else(|| {
                Sm75Error::Internal("mixed media vision assembly missing slot".to_string())
            })?;
            grid_thw.push(entry.grid_thw);
            tokens_per_image.push(entry.num_merged_tokens);
            total_tokens += entry.num_merged_tokens as usize;
        }

        let mut patch_embeds_f16 = Vec::with_capacity(total_tokens * out_hidden);
        let mut deepstack_embeds: Vec<(u32, Vec<u16>)> = self
            .geometry
            .deepstack_visual_indexes
            .iter()
            .map(|&layer_idx| (layer_idx, Vec::with_capacity(total_tokens * out_hidden)))
            .collect();

        for entry in slots.iter().flatten() {
            patch_embeds_f16.extend_from_slice(&entry.patch_embeds_f16);
            for (tap_pos, tap) in entry.deepstack_embeds.iter().enumerate() {
                deepstack_embeds[tap_pos].1.extend_from_slice(tap);
            }
        }

        let mrope_pos_ids =
            build_vision_only_mrope_3d_positions(&grid_thw, self.geometry.spatial_merge_size)?;

        Ok(VisionBatch {
            num_images: total_slices as u32,
            tokens_per_image,
            grid_thw,
            patch_embeds_f16,
            deepstack_embeds,
            mrope_pos_ids,
            mrope_position_delta: 0,
            mm_block_hashes: hashes,
        })
    }

    pub(super) fn encode_images_uncached(&self, images: &[DecodedImage]) -> Result<VisionBatch> {
        validate_image_count(images.len(), self.max_images_per_prompt)?;
        if images.is_empty() {
            return Ok(VisionBatch::default());
        }
        if !self.residency_mode.is_enabled() {
            return Err(Sm75Error::Vision(
                "Qwen vision encoder is disabled (SM75_VISION=0)".to_string(),
            ));
        }
        let num_images = images.len();
        let indices: Vec<usize> = (0..num_images).collect();
        let mut grid_thw = Vec::with_capacity(num_images);
        let mut tokens_per_image = Vec::with_capacity(num_images);
        let mut mm_block_hashes = Vec::with_capacity(num_images);
        let mut patch_embeds_f16 = Vec::new();
        let mut deepstack_embeds: Vec<(u32, Vec<u16>)> = self
            .geometry
            .deepstack_visual_indexes
            .iter()
            .map(|&layer_idx| (layer_idx, Vec::new()))
            .collect();

        let mut accum_chunk =
            |chunk: &[PreprocessedImage],
             chunk_final: Vec<u16>,
             chunk_ds: Vec<Vec<u16>>|
             -> Result<()> {
                for p in chunk {
                    grid_thw.push(p.grid_thw);
                    tokens_per_image.push(p.num_merged_tokens);
                    mm_block_hashes.push(p.content_hash);
                }
                patch_embeds_f16.extend_from_slice(&chunk_final);
                for (tap_pos, tap_host) in chunk_ds.into_iter().enumerate() {
                    deepstack_embeds[tap_pos].1.extend_from_slice(&tap_host);
                }
                Ok(())
            };

        // 1. Resident GPU backend (SM75_VISION=resident or explicit with_gpu_backend_on_device).
        let mut encoded_on_gpu = false;
        if self.gpu_resident_real_cuda.load(Ordering::Acquire) {
            let guard = self.gpu.lock().map_err(|_| {
                Sm75Error::Internal("Qwen3VisionTransformer GPU backend mutex poisoned".to_string())
            })?;
            if let Some(ref gpu) = *guard {
                if gpu.runtime.backend() == CudaBackend::RealCuda {
                    gpu.runtime.set_device(gpu.device_id)?;
                    tracing::debug!(
                        num_images,
                        depth = self.geometry.depth,
                        backend = "sm75_gpu_resident",
                        "streaming multimodal vision batch"
                    );
                    self.encode_images_gpu_streaming_with_cb(
                        gpu,
                        images,
                        &indices,
                        &mut accum_chunk,
                    )?;
                    encoded_on_gpu = true;
                }
            }
        }

        // 2. Ephemeral GPU upload -> ViT + DeepStack -> immediate RAII drop (0 GiB idle VRAM).
        if !encoded_on_gpu {
            if let Some(ref ctx) = self.ephemeral_ctx {
                if ctx.runtime.backend() == CudaBackend::RealCuda {
                    if let Some(ref hw) = self.host_weights {
                        tracing::debug!(
                            num_images,
                            depth = self.geometry.depth,
                            backend = "sm75_gpu_ephemeral",
                            "streaming multimodal vision batch"
                        );
                        self.encode_images_ephemeral_gpu_streaming_with_cb(
                            ctx,
                            hw,
                            images,
                            &indices,
                            &mut accum_chunk,
                        )?;
                        encoded_on_gpu = true;
                    }
                }
            }
        }

        // 3 & 4. Per-image CPU real-weights or mock fallback (O(1) host-RAM preprocessed residency).
        if !encoded_on_gpu {
            let backend_label = if self.host_weights.is_some() {
                "cpu_real_weights"
            } else {
                "cpu_mock"
            };
            tracing::debug!(
                num_images,
                depth = self.geometry.depth,
                backend = backend_label,
                "streaming multimodal vision batch"
            );
            for (idx, img) in images.iter().enumerate() {
                let pre = preprocess_image(img, &self.preprocess)
                    .map_err(|e| Sm75Error::Vision(format!("preprocess image[{idx}]: {e}")))?;
                let single_batch = if let Some(ref hw) = self.host_weights {
                    self.encode_images_real_cpu(hw, std::slice::from_ref(&pre))?
                } else {
                    self.encode_images_cpu(std::slice::from_ref(&pre))?
                };
                grid_thw.push(pre.grid_thw);
                tokens_per_image.push(pre.num_merged_tokens);
                mm_block_hashes.push(pre.content_hash);
                drop(pre);
                patch_embeds_f16.extend_from_slice(&single_batch.patch_embeds_f16);
                for (tap_pos, (_, tap_host)) in single_batch.deepstack_embeds.into_iter().enumerate()
                {
                    deepstack_embeds[tap_pos].1.extend_from_slice(&tap_host);
                }
            }
        }

        let mrope_pos_ids =
            build_vision_only_mrope_3d_positions(&grid_thw, self.geometry.spatial_merge_size)?;

        Ok(VisionBatch {
            num_images: num_images as u32,
            tokens_per_image,
            grid_thw,
            patch_embeds_f16,
            deepstack_embeds,
            mrope_pos_ids,
            mrope_position_delta: 0,
            mm_block_hashes,
        })
    }

    fn encode_images_ephemeral_gpu_streaming_with_cb<F>(
        &self,
        ctx: &QwenEphemeralGpuCtx,
        host_weights: &VisionHostWeights,
        images: &[DecodedImage],
        indices: &[usize],
        on_chunk: &mut F,
    ) -> Result<()>
    where
        F: FnMut(&[PreprocessedImage], Vec<u16>, Vec<Vec<u16>>) -> Result<()>,
    {
        self.encode_preprocessed_ephemeral_gpu_streaming_with_cb(
            ctx,
            host_weights,
            indices.len(),
            &mut |i| {
                let idx = indices[i];
                preprocess_image(&images[idx], &self.preprocess)
                    .map_err(|e| Sm75Error::Vision(format!("preprocess image[{idx}]: {e}")))
            },
            on_chunk,
        )
    }

    fn encode_preprocessed_ephemeral_gpu_streaming_with_cb<P, F>(
        &self,
        ctx: &QwenEphemeralGpuCtx,
        host_weights: &VisionHostWeights,
        count: usize,
        next_preprocessed: &mut P,
        on_chunk: &mut F,
    ) -> Result<()>
    where
        P: FnMut(usize) -> Result<PreprocessedImage>,
        F: FnMut(&[PreprocessedImage], Vec<u16>, Vec<Vec<u16>>) -> Result<()>,
    {
        let _upload_lock = ctx.upload_lock.lock().map_err(|_| {
            Sm75Error::Internal("QwenEphemeralGpuCtx upload mutex poisoned".to_string())
        })?;
        let est_bytes = host_weights.byte_len().saturating_add(ctx.arena_bytes);
        // Declare `scope_guard` BEFORE `backend` so Rust drops `backend` (freeing GPU weights,
        // arena, cuBLAS handle, and stream) BEFORE `scope_guard` resets active_ephemeral_bytes to 0.
        let mut scope_guard = EphemeralScopeGuard::enter(
            &self.ephemeral_active_bytes,
            Some(&self.ephemeral_peak_bytes),
            est_bytes,
        );
        ctx.runtime.set_device(ctx.device_id)?;
        if let Ok((free_bytes, _total)) = ctx.runtime.mem_get_info(ctx.device_id) {
            let need = est_bytes.saturating_add(EPHEMERAL_VRAM_SAFETY_MARGIN_BYTES);
            if free_bytes < need {
                return Err(Sm75Error::Vision(format!(
                    "insufficient free VRAM on device {} for ephemeral Qwen ViT: \
                     free={} MiB, need~={} MiB",
                    ctx.device_id,
                    free_bytes / (1024 * 1024),
                    need / (1024 * 1024)
                )));
            }
        }
        let backend = {
            let gpu_weights = VisionGpuWeights::upload_from_host_on_device(
                &ctx.runtime,
                &self.geometry,
                host_weights,
                ctx.device_id,
            )?;
            let actual_w_bytes = gpu_weights.byte_len();
            let stream = ctx.runtime.create_stream()?;
            let cublas = ctx.runtime.create_cublas()?;
            cublas.set_stream(&stream)?;
            let arena = StaticArena::new(&ctx.runtime, ctx.arena_bytes)?;
            scope_guard.set_bytes(actual_w_bytes.saturating_add(arena.capacity_bytes()));
            VisionGpuBackend {
                device_id: ctx.device_id,
                runtime: Arc::clone(&ctx.runtime),
                aot: Arc::clone(&ctx.aot),
                stream,
                cublas: Mutex::new(cublas),
                arena: Mutex::new(arena),
                weights: gpu_weights,
            }
        };
        let result = self.encode_preprocessed_gpu_streaming_with_cb(
            &backend,
            count,
            next_preprocessed,
            on_chunk,
        );
        drop(backend);
        drop(scope_guard);
        result
    }

    /// Encode images and simultaneously compute full mixed text + image 3D Interleaved-MRoPE
    /// position IDs aligned with `token_ids`.
    pub fn encode_images_with_prompt(
        &self,
        images: &[DecodedImage],
        token_ids: &[u32],
        image_token_id: u32,
        vision_start_token_id: u32,
    ) -> Result<VisionBatch> {
        let mut batch = self.encode_images(images)?;
        batch.mrope_pos_ids = build_mrope_3d_positions(
            token_ids,
            image_token_id,
            vision_start_token_id,
            &batch.grid_thw,
            self.geometry.spatial_merge_size,
        )?;
        batch.mrope_position_delta = compute_mrope_position_delta(&batch.mrope_pos_ids);
        Ok(batch)
    }

    /// Encode images and return `(VisionBatch, mrope_position_delta)` so autoregressive decode
    /// steps can seamlessly continue 3D Interleaved-MRoPE positions via `mrope_decode_position`.
    pub fn encode_images_with_prompt_and_delta(
        &self,
        images: &[DecodedImage],
        token_ids: &[u32],
        image_token_id: u32,
        vision_start_token_id: u32,
    ) -> Result<(VisionBatch, i32)> {
        let mut batch = self.encode_images(images)?;
        let (pos_ids, delta) = build_mrope_3d_positions_with_delta(
            token_ids,
            image_token_id,
            vision_start_token_id,
            &batch.grid_thw,
            self.geometry.spatial_merge_size,
        )?;
        batch.mrope_pos_ids = pos_ids;
        batch.mrope_position_delta = delta;
        Ok((batch, delta))
    }

    /// Inject DeepStack visual residual embeddings into LLM hidden states on GPU via
    /// `sm75_vit_deepstack_inject_fp16` (skips negative / HC-SP masked indices cleanly).
    ///
    /// # Safety
    /// All device pointers must be valid for the attached `CudaRuntime` stream.
    pub unsafe fn inject_deepstack_gpu(
        &self,
        hidden_inout_dev: *mut c_void,
        visual_embeds_dev: *const c_void,
        visual_token_indices_dev: *const i32,
        num_visual_tokens: i32,
        hidden_size: i32,
    ) -> Result<()> {
        let guard = self.gpu.lock().map_err(|_| {
            Sm75Error::Internal("Qwen3VisionTransformer GPU backend mutex poisoned".to_string())
        })?;
        let gpu = guard.as_ref().ok_or_else(|| {
            Sm75Error::Vision(
                "inject_deepstack_gpu called without resident GPU backend attached".to_string(),
            )
        })?;
        gpu.runtime.set_device(gpu.device_id)?;
        gpu.aot.vit_deepstack_inject_fp16(
            hidden_inout_dev.cast(),
            visual_embeds_dev.cast(),
            visual_token_indices_dev,
            num_visual_tokens,
            hidden_size,
            gpu.stream.raw().cast(),
        )
    }

    /// Compute exact `StaticArena` byte requirement from aggregated micro-batch totals.
    pub(super) fn estimate_arena_bytes_for_totals(
        &self,
        num_images: usize,
        total_patches: usize,
        total_merged: usize,
        total_frames: usize,
    ) -> usize {
        let hidden = self.geometry.hidden_size as usize;
        let inter = self.geometry.intermediate_size as usize;
        let out_hidden = self.geometry.out_hidden_size as usize;
        let head_dim = self.geometry.head_dim() as usize;
        let merge = self.geometry.spatial_merge_size as usize;
        let merged_dim = merge * merge * hidden;
        let patch_dim = self.preprocess.patch_dim();
        let num_taps = self.geometry.deepstack_visual_indexes.len();

        let work_mid_elems = (total_patches * inter).max(total_merged * merged_dim);

        let a = |bytes: usize| -> usize {
            if bytes == 0 {
                0
            } else {
                align_up(bytes, ARENA_ALIGNMENT)
            }
        };

        a(total_patches * patch_dim * 2) // patches_dev
            + 6 * a(total_patches * hidden * 2) // hidden, norm, q, k, v, attn_out
            + a(work_mid_elems * 2) // work_mid_dev (reused for mlp_mid & merge_mid)
            + (1 + num_taps) * a(total_merged * out_hidden * 2) // merge_out + deepstack_out_devs
            + a(num_images * 3 * 4) // grid_dev
            + a((total_frames + 1) * 4) // cu_dev
            + a(total_patches * head_dim * 4) // cos_sin_dev
            + a(VIT_FLASH_ATTN_WS_BYTES) // fa_ws
    }

    /// Compute largest temporal bin count (`1..=grid_thw[0]`) that fits within `arena_cap`
    /// when a single `PreprocessedImage` with `grid_t > 1` exceeds `arena_cap`.
    pub(super) fn compute_temporal_split_bins(&self, grid_thw: [u32; 3], arena_cap: usize) -> Result<usize> {
        let [t_u, h_u, w_u] = grid_thw;
        let t = t_u as usize;
        let merge = self.geometry.spatial_merge_size as usize;
        let frame_patches = (h_u as usize) * (w_u as usize);
        let frame_merged = ((h_u as usize) / merge) * ((w_u as usize) / merge);
        let one_bin_need = self.estimate_arena_bytes_for_totals(1, frame_patches, frame_merged, 1);
        if one_bin_need > arena_cap {
            return Err(Sm75Error::Vision(format!(
                "single temporal bin [1, {h_u}, {w_u}] requires {one_bin_need} B of ViT StaticArena, \
                 exceeding capacity {arena_cap} B; increase arena_bytes or reduce max_pixels"
            )));
        }
        let mut bins = 1usize;
        while bins < t {
            let next = bins + 1;
            if self.estimate_arena_bytes_for_totals(
                1,
                next * frame_patches,
                next * frame_merged,
                next,
            ) <= arena_cap
            {
                bins = next;
            } else {
                break;
            }
        }
        Ok(bins)
    }

    /// Execute a single `grid_t > 1` `PreprocessedImage` on GPU by splitting along temporal bins
    /// so single-item arena overflow never occurs while preserving exact per-frame equivalence.
    fn encode_temporal_split_gpu(
        &self,
        gpu: &VisionGpuBackend,
        cublas: &CublasHandle,
        arena: &mut StaticArena,
        p: &PreprocessedImage,
        num_taps: usize,
        arena_cap: usize,
    ) -> Result<(Vec<u16>, Vec<Vec<u16>>)> {
        let [t_u, h_u, w_u] = p.grid_thw;
        let t = t_u as usize;
        let merge = self.geometry.spatial_merge_size as usize;
        let out_hidden = self.geometry.out_hidden_size as usize;
        let frame_patches = (h_u as usize) * (w_u as usize);
        let frame_merged = ((h_u as usize) / merge) * ((w_u as usize) / merge);
        let frame_floats = frame_patches * p.patch_dim;
        if p.patches_f32.len() != t * frame_floats {
            return Err(Sm75Error::Vision(format!(
                "temporal-split slice patches_f32 len {} != expected {} (grid={:?})",
                p.patches_f32.len(),
                t * frame_floats,
                p.grid_thw
            )));
        }

        let bins_per_sub = self.compute_temporal_split_bins(p.grid_thw, arena_cap)?;
        let total_merged = p.num_merged_tokens as usize;
        let mut combined_final = Vec::with_capacity(total_merged * out_hidden);
        let mut combined_ds: Vec<Vec<u16>> = (0..num_taps)
            .map(|_| Vec::with_capacity(total_merged * out_hidden))
            .collect();

        let mut tb_start = 0usize;
        while tb_start < t {
            let tb_count = bins_per_sub.min(t - tb_start);
            let f_start = tb_start * frame_floats;
            let f_end = (tb_start + tb_count) * frame_floats;
            let sub = PreprocessedImage {
                resized_height: p.resized_height,
                resized_width: p.resized_width,
                grid_thw: [tb_count as u32, h_u, w_u],
                num_merged_tokens: (tb_count * frame_merged) as u32,
                patches_f32: p.patches_f32[f_start..f_end].to_vec(),
                patch_dim: p.patch_dim,
                content_hash: p.content_hash,
            };
            let (sub_final, sub_ds) = self.encode_images_gpu_chunk_raw(
                gpu,
                cublas,
                arena,
                std::slice::from_ref(&sub),
                num_taps,
            )?;
            combined_final.extend_from_slice(&sub_final);
            for (tap_pos, tap_data) in sub_ds.into_iter().enumerate() {
                combined_ds[tap_pos].extend_from_slice(&tap_data);
            }
            drop(sub);
            tb_start += tb_count;
        }
        Ok((combined_final, combined_ds))
    }

    /// Real SM75 GPU execution path using `Sm75AotLibrary` Section 9 & Section 7 kernels
    /// (`sm75_vit_pos_embed_bilinear_fp16`, `sm75_vit_layernorm_fp16`, `sm75_vit_bias_act_fp16`,
    /// `sm75_vit_rope_2d_fp16`, `sm75_flash_attn_forward(SM75_ATTN_BIDIR_VARLEN_VIT)`)
    /// + cuBLAS FP16 GEMMs inside a pre-allocated `StaticArena` (ZERO dynamic `cudaMalloc`).
    ///
    /// Streams images/video slices in arena-fitting micro-batches, automatically splits any
    /// `grid_t > 1` slice by temporal bins if `single_need > arena_cap`, and clears each chunk's
    /// `PreprocessedImage` buffers immediately after completion so host RAM & VRAM stay O(1).
    fn encode_images_gpu_streaming_with_cb<F>(
        &self,
        gpu: &VisionGpuBackend,
        images: &[DecodedImage],
        indices: &[usize],
        on_chunk: &mut F,
    ) -> Result<()>
    where
        F: FnMut(&[PreprocessedImage], Vec<u16>, Vec<Vec<u16>>) -> Result<()>,
    {
        self.encode_preprocessed_gpu_streaming_with_cb(
            gpu,
            indices.len(),
            &mut |i| {
                let idx = indices[i];
                preprocess_image(&images[idx], &self.preprocess)
                    .map_err(|e| Sm75Error::Vision(format!("preprocess image[{idx}]: {e}")))
            },
            on_chunk,
        )
    }

    fn encode_preprocessed_gpu_streaming_with_cb<P, F>(
        &self,
        gpu: &VisionGpuBackend,
        count: usize,
        next_preprocessed: &mut P,
        on_chunk: &mut F,
    ) -> Result<()>
    where
        P: FnMut(usize) -> Result<PreprocessedImage>,
        F: FnMut(&[PreprocessedImage], Vec<u16>, Vec<Vec<u16>>) -> Result<()>,
    {
        let mut arena = gpu.arena.lock().map_err(|_| {
            Sm75Error::Internal("VisionGpuBackend StaticArena mutex poisoned".to_string())
        })?;
        let arena_cap = arena.capacity_bytes();
        let cublas = gpu.cublas.lock().map_err(|_| {
            Sm75Error::Internal("VisionGpuBackend CublasHandle mutex poisoned".to_string())
        })?;
        cublas.set_stream(&gpu.stream)?;

        let num_taps = self.geometry.deepstack_visual_indexes.len();
        let mut chunk: Vec<PreprocessedImage> = Vec::new();
        let mut chunk_patches = 0usize;
        let mut chunk_merged = 0usize;
        let mut chunk_frames = 0usize;

        for item_idx in 0..count {
            let p = next_preprocessed(item_idx)?;
            let p_patches = p.num_patches();
            let p_merged = p.num_merged_tokens as usize;
            let p_frames = p.grid_thw[0] as usize;
            let single_need =
                self.estimate_arena_bytes_for_totals(1, p_patches, p_merged, p_frames);
            if single_need > arena_cap {
                if p_frames > 1 {
                    if !chunk.is_empty() {
                        let (chunk_final, chunk_ds) = self.encode_images_gpu_chunk_raw(
                            gpu,
                            &cublas,
                            &mut arena,
                            &chunk,
                            num_taps,
                        )?;
                        on_chunk(&chunk, chunk_final, chunk_ds)?;
                        chunk.clear();
                        chunk_patches = 0;
                        chunk_merged = 0;
                        chunk_frames = 0;
                    }
                    let (split_final, split_ds) = self.encode_temporal_split_gpu(
                        gpu,
                        &cublas,
                        &mut arena,
                        &p,
                        num_taps,
                        arena_cap,
                    )?;
                    on_chunk(std::slice::from_ref(&p), split_final, split_ds)?;
                    drop(p);
                    continue;
                }
                return Err(Sm75Error::Vision(format!(
                    "single visual slice[{item_idx}] requires {single_need} B of ViT StaticArena, \
                     exceeding capacity {arena_cap} B; increase arena_bytes or reduce max_pixels"
                )));
            }
            if !chunk.is_empty()
                && self.estimate_arena_bytes_for_totals(
                    chunk.len() + 1,
                    chunk_patches + p_patches,
                    chunk_merged + p_merged,
                    chunk_frames + p_frames,
                ) > arena_cap
            {
                let (chunk_final, chunk_ds) =
                    self.encode_images_gpu_chunk_raw(gpu, &cublas, &mut arena, &chunk, num_taps)?;
                on_chunk(&chunk, chunk_final, chunk_ds)?;
                // Drop all per-slice preprocessed patch buffers before building the next chunk.
                chunk.clear();
                chunk_patches = 0;
                chunk_merged = 0;
                chunk_frames = 0;
            }
            chunk_patches += p_patches;
            chunk_merged += p_merged;
            chunk_frames += p_frames;
            chunk.push(p);
        }

        if !chunk.is_empty() {
            let (chunk_final, chunk_ds) =
                self.encode_images_gpu_chunk_raw(gpu, &cublas, &mut arena, &chunk, num_taps)?;
            on_chunk(&chunk, chunk_final, chunk_ds)?;
            chunk.clear();
        }
        Ok(())
    }

    /// Execute one arena-fitting chunk of images on GPU with ONE single stream sync at chunk end.
    fn encode_images_gpu_chunk_raw(
        &self,
        gpu: &VisionGpuBackend,
        cublas: &CublasHandle,
        arena: &mut StaticArena,
        chunk: &[PreprocessedImage],
        num_taps: usize,
    ) -> Result<(Vec<u16>, Vec<Vec<u16>>)> {
        let num_images = chunk.len();
        let hidden = self.geometry.hidden_size as usize;
        let inter = self.geometry.intermediate_size as usize;
        let out_hidden = self.geometry.out_hidden_size as usize;
        let num_heads = self.geometry.num_heads as usize;
        let head_dim = self.geometry.head_dim() as usize;
        let merge = self.geometry.spatial_merge_size as usize;
        let merged_dim = merge * merge * hidden;
        let patch_dim = self.preprocess.patch_dim();

        let mut grid_thw = Vec::with_capacity(num_images);
        let mut grid_thw_i32 = Vec::with_capacity(num_images * 3);
        let mut cu_seqlens = Vec::with_capacity(num_images + 1);
        cu_seqlens.push(0i32);

        let mut total_patches = 0usize;
        let mut total_merged_tokens = 0usize;
        for p in chunk {
            grid_thw.push(p.grid_thw);
            let [t, h, w] = p.grid_thw;
            grid_thw_i32.push(t as i32);
            grid_thw_i32.push(h as i32);
            grid_thw_i32.push(w as i32);
            let frame_patches = (h as usize) * (w as usize);
            for _ in 0..t {
                total_patches += frame_patches;
                cu_seqlens.push(total_patches as i32);
            }
            total_merged_tokens += p.num_merged_tokens as usize;
        }
        let num_attn_seqs = (cu_seqlens.len() - 1) as i32;

        let cos_sin_2d = build_vit_rope_2d_cos_sin(
            &grid_thw,
            self.geometry.spatial_merge_size,
            head_dim as u32,
            self.rope_theta,
        )?;

        let mut patches_f16 = Vec::with_capacity(total_patches * patch_dim);
        for p in chunk {
            for &val in &p.patches_f32 {
                patches_f16.push(f32_to_f16(val));
            }
        }

        arena.reset();
        let patches_dev = arena.alloc_typed::<u16>(total_patches * patch_dim)?;
        let hidden_dev = arena.alloc_typed::<u16>(total_patches * hidden)?;
        let norm_dev = arena.alloc_typed::<u16>(total_patches * hidden)?;
        let q_dev = arena.alloc_typed::<u16>(total_patches * hidden)?;
        let k_dev = arena.alloc_typed::<u16>(total_patches * hidden)?;
        let v_dev = arena.alloc_typed::<u16>(total_patches * hidden)?;
        let attn_out_dev = arena.alloc_typed::<u16>(total_patches * hidden)?;
        let work_mid_dev =
            arena.alloc_typed::<u16>((total_patches * inter).max(total_merged_tokens * merged_dim))?;
        let merge_out_dev = arena.alloc_typed::<u16>(total_merged_tokens * out_hidden)?;
        let mut deepstack_out_devs: Vec<ArenaSlice> = Vec::with_capacity(num_taps);
        for _ in 0..num_taps {
            deepstack_out_devs.push(arena.alloc_typed::<u16>(total_merged_tokens * out_hidden)?);
        }
        let grid_dev = arena.alloc_typed::<i32>(grid_thw_i32.len())?;
        let cu_dev = arena.alloc_typed::<i32>(cu_seqlens.len())?;
        let cos_sin_dev = arena.alloc_typed::<f32>(cos_sin_2d.len())?;
        let fa_ws = arena.alloc(VIT_FLASH_ATTN_WS_BYTES)?;

        let patches_bytes = u16_slice_as_bytes(&patches_f16);
        let grid_bytes = i32_slice_as_bytes(&grid_thw_i32);
        let cu_bytes = i32_slice_as_bytes(&cu_seqlens);
        let cs_bytes = f32_slice_as_bytes(&cos_sin_2d);
        let raw_stream: Sm75Stream = gpu.stream.raw().cast();

        let chunk_out_elems = total_merged_tokens * out_hidden;
        let mut chunk_final_host = vec![0u16; chunk_out_elems];
        let mut chunk_deepstack_hosts: Vec<Vec<u16>> = (0..num_taps)
            .map(|_| vec![0u16; chunk_out_elems])
            .collect();

        unsafe {
            gpu.runtime
                .memcpy_h2d_async(patches_dev.as_mut_ptr(), patches_bytes, &gpu.stream)?;
            gpu.runtime
                .memcpy_h2d_async(grid_dev.as_mut_ptr(), grid_bytes, &gpu.stream)?;
            gpu.runtime
                .memcpy_h2d_async(cu_dev.as_mut_ptr(), cu_bytes, &gpu.stream)?;
            gpu.runtime
                .memcpy_h2d_async(cos_sin_dev.as_mut_ptr(), cs_bytes, &gpu.stream)?;

            // 1. Conv3d patch embed: [total_patches, patch_dim] @ [hidden, patch_dim]^T + bias
            cublas.gemm_f16_row_major_nt(
                total_patches as i32,
                hidden as i32,
                patch_dim as i32,
                1.0,
                patches_dev.as_ptr(),
                gpu.weights.patch_embed_weight.as_ptr(),
                0.0,
                hidden_dev.as_mut_ptr(),
            )?;
            if let Some(ref b) = gpu.weights.patch_embed_bias {
                gpu.aot.vit_bias_act_fp16(
                    hidden_dev.as_mut_ptr().cast(),
                    b.as_ptr().cast(),
                    total_patches as i64,
                    hidden as i32,
                    VIT_ACT_IDENTITY,
                    raw_stream,
                )?;
            }

            // 2. Bilinear 2D positional embedding interpolation + residual add (in-place)
            gpu.aot.vit_pos_embed_bilinear_fp16(
                hidden_dev.as_ptr().cast(),
                gpu.weights.pos_table.as_ptr().cast(),
                grid_dev.as_ptr().cast::<i32>(),
                hidden_dev.as_mut_ptr().cast(),
                num_images as i32,
                total_patches as i32,
                hidden as i32,
                gpu.weights.table_grid_h as i32,
                gpu.weights.table_grid_w as i32,
                merge as i32,
                raw_stream,
            )?;

            let qkv_w_stride_bytes = hidden * hidden * 2;
            let qkv_b_stride_bytes = hidden * 2;
            let attn_args = Sm75FlashAttnArgs {
                q: q_dev.as_ptr().cast(),
                k: k_dev.as_ptr().cast(),
                v: v_dev.as_ptr().cast(),
                cu_seqlens_q: cu_dev.as_ptr().cast::<i32>(),
                cu_seqlens_kv: cu_dev.as_ptr().cast::<i32>(),
                block_table: std::ptr::null(),
                seq_lens_kv: std::ptr::null(),
                kv_lut: std::ptr::null(),
                output: attn_out_dev.as_mut_ptr().cast(),
                lse: std::ptr::null_mut(),
                workspace: fa_ws.as_mut_ptr().cast(),
                workspace_bytes: fa_ws.len(),
                batch_size: num_attn_seqs,
                num_qo_tokens: total_patches as i32,
                num_kv_tokens: total_patches as i32,
                num_qo_heads: num_heads as i32,
                num_kv_heads: num_heads as i32,
                head_dim: head_dim as i32,
                page_size: 16,
                max_blocks_per_seq: 0,
                window_left: 0,
                kv_dtype: Sm75QsaKvFormat::Fp16 as i32,
                mode: Sm75FlashAttnMode::BidirVarlenVit as i32,
                softmax_scale: (head_dim as f32).sqrt().recip(),
            };

            // 3. 27 ViT Transformer blocks
            for (layer_idx_usize, lw) in gpu.weights.layers.iter().enumerate() {
                let layer_idx = layer_idx_usize as u32;

                // 3a. Exact pre-attention LayerNorm (weight + optional bias)
                gpu.aot.vit_layernorm_fp16(
                    hidden_dev.as_ptr().cast(),
                    lw.norm1_weight.as_ptr().cast(),
                    opt_dev_ptr(lw.norm1_bias.as_ref()).cast(),
                    norm_dev.as_mut_ptr().cast(),
                    total_patches as i64,
                    hidden as i32,
                    self.norm_eps,
                    raw_stream,
                )?;

                // 3b. Contiguous Q, K, V projections [total_patches, num_heads, head_dim] + bias
                let q_w_ptr = lw.qkv_weight.as_ptr() as *const u8;
                let k_w_ptr = q_w_ptr.add(qkv_w_stride_bytes);
                let v_w_ptr = q_w_ptr.add(qkv_w_stride_bytes * 2);

                cublas.gemm_f16_row_major_nt(
                    total_patches as i32,
                    hidden as i32,
                    hidden as i32,
                    1.0,
                    norm_dev.as_ptr(),
                    q_w_ptr.cast(),
                    0.0,
                    q_dev.as_mut_ptr(),
                )?;
                cublas.gemm_f16_row_major_nt(
                    total_patches as i32,
                    hidden as i32,
                    hidden as i32,
                    1.0,
                    norm_dev.as_ptr(),
                    k_w_ptr.cast(),
                    0.0,
                    k_dev.as_mut_ptr(),
                )?;
                cublas.gemm_f16_row_major_nt(
                    total_patches as i32,
                    hidden as i32,
                    hidden as i32,
                    1.0,
                    norm_dev.as_ptr(),
                    v_w_ptr.cast(),
                    0.0,
                    v_dev.as_mut_ptr(),
                )?;
                if let Some(ref qkv_b) = lw.qkv_bias {
                    let q_b_ptr = qkv_b.as_ptr() as *const u8;
                    let k_b_ptr = q_b_ptr.add(qkv_b_stride_bytes);
                    let v_b_ptr = q_b_ptr.add(qkv_b_stride_bytes * 2);
                    gpu.aot.vit_bias_act_fp16(
                        q_dev.as_mut_ptr().cast(),
                        q_b_ptr.cast(),
                        total_patches as i64,
                        hidden as i32,
                        VIT_ACT_IDENTITY,
                        raw_stream,
                    )?;
                    gpu.aot.vit_bias_act_fp16(
                        k_dev.as_mut_ptr().cast(),
                        k_b_ptr.cast(),
                        total_patches as i64,
                        hidden as i32,
                        VIT_ACT_IDENTITY,
                        raw_stream,
                    )?;
                    gpu.aot.vit_bias_act_fp16(
                        v_dev.as_mut_ptr().cast(),
                        v_b_ptr.cast(),
                        total_patches as i64,
                        hidden as i32,
                        VIT_ACT_IDENTITY,
                        raw_stream,
                    )?;
                }

                // 3c. 2D ViT RoPE in-place on Q and K (head_dim=72, num_heads=16)
                gpu.aot.vit_rope_2d_fp16(
                    q_dev.as_mut_ptr().cast(),
                    k_dev.as_mut_ptr().cast(),
                    cos_sin_dev.as_ptr().cast::<f32>(),
                    total_patches as i32,
                    num_heads as i32,
                    head_dim as i32,
                    raw_stream,
                )?;

                // 3d. Bidirectional unpadded varlen per-frame ViT FlashAttention
                gpu.aot.flash_attn_forward(&attn_args, raw_stream)?;

                // 3e. Attention output projection + optional bias + residual add into hidden_dev
                cublas.gemm_f16_row_major_nt(
                    total_patches as i32,
                    hidden as i32,
                    hidden as i32,
                    1.0,
                    attn_out_dev.as_ptr(),
                    lw.proj_weight.as_ptr(),
                    1.0,
                    hidden_dev.as_mut_ptr(),
                )?;
                if let Some(ref b) = lw.proj_bias {
                    gpu.aot.vit_bias_act_fp16(
                        hidden_dev.as_mut_ptr().cast(),
                        b.as_ptr().cast(),
                        total_patches as i64,
                        hidden as i32,
                        VIT_ACT_IDENTITY,
                        raw_stream,
                    )?;
                }

                // 3f. Exact pre-MLP LayerNorm (weight + optional bias)
                gpu.aot.vit_layernorm_fp16(
                    hidden_dev.as_ptr().cast(),
                    lw.norm2_weight.as_ptr().cast(),
                    opt_dev_ptr(lw.norm2_bias.as_ref()).cast(),
                    norm_dev.as_mut_ptr().cast(),
                    total_patches as i64,
                    hidden as i32,
                    self.norm_eps,
                    raw_stream,
                )?;

                // 3g. MLP linear_fc1 -> bias + gelu_pytorch_tanh -> linear_fc2 + bias + residual
                cublas.gemm_f16_row_major_nt(
                    total_patches as i32,
                    inter as i32,
                    hidden as i32,
                    1.0,
                    norm_dev.as_ptr(),
                    lw.mlp_fc1_weight.as_ptr(),
                    0.0,
                    work_mid_dev.as_mut_ptr(),
                )?;
                gpu.aot.vit_bias_act_fp16(
                    work_mid_dev.as_mut_ptr().cast(),
                    opt_dev_ptr(lw.mlp_fc1_bias.as_ref()).cast(),
                    total_patches as i64,
                    inter as i32,
                    VIT_ACT_GELU_TANH,
                    raw_stream,
                )?;
                cublas.gemm_f16_row_major_nt(
                    total_patches as i32,
                    hidden as i32,
                    inter as i32,
                    1.0,
                    work_mid_dev.as_ptr(),
                    lw.mlp_fc2_weight.as_ptr(),
                    1.0,
                    hidden_dev.as_mut_ptr(),
                )?;
                if let Some(ref b) = lw.mlp_fc2_bias {
                    gpu.aot.vit_bias_act_fp16(
                        hidden_dev.as_mut_ptr().cast(),
                        b.as_ptr().cast(),
                        total_patches as i64,
                        hidden as i32,
                        VIT_ACT_IDENTITY,
                        raw_stream,
                    )?;
                }

                // 3h. Optional DeepStack visual tap (skipped when deepstack_visual_indexes == [])
                if let Some(tap_pos) = self
                    .geometry
                    .deepstack_visual_indexes
                    .iter()
                    .position(|&idx| idx == layer_idx)
                {
                    let tap_merger = gpu
                        .weights
                        .deepstack_mergers
                        .iter()
                        .find(|(idx, _)| *idx == layer_idx)
                        .map(|(_, mw)| mw)
                        .ok_or_else(|| {
                            Sm75Error::InvalidConfig(format!(
                                "missing deepstack_mergers weights for configured deepstack_visual_indexes layer {layer_idx}"
                            ))
                        })?;
                    run_merger_gpu(
                        &gpu.aot,
                        cublas,
                        tap_merger,
                        hidden_dev.as_ptr().cast(),
                        norm_dev.as_mut_ptr().cast(),
                        work_mid_dev.as_mut_ptr().cast(),
                        deepstack_out_devs[tap_pos].as_mut_ptr().cast(),
                        total_patches,
                        total_merged_tokens,
                        hidden,
                        merged_dim,
                        out_hidden,
                        self.norm_eps,
                        raw_stream,
                    )?;
                }
            }

            // 4. Final VisionPatchMerger (2x2 spatial merge 4*1152 -> out_hidden_size)
            run_merger_gpu(
                &gpu.aot,
                cublas,
                &gpu.weights.merger,
                hidden_dev.as_ptr().cast(),
                norm_dev.as_mut_ptr().cast(),
                work_mid_dev.as_mut_ptr().cast(),
                merge_out_dev.as_mut_ptr().cast(),
                total_patches,
                total_merged_tokens,
                hidden,
                merged_dim,
                out_hidden,
                self.norm_eps,
                raw_stream,
            )?;

            // 5. Enqueue all D2H copies (DeepStack taps + final) and perform ONE stream sync
            for (tap_pos, tap_dev) in deepstack_out_devs.iter().enumerate() {
                let tap_bytes = u16_slice_as_mut_bytes(&mut chunk_deepstack_hosts[tap_pos]);
                gpu.runtime
                    .memcpy_d2h_async(tap_bytes, tap_dev.as_ptr(), &gpu.stream)?;
            }
            let out_bytes = u16_slice_as_mut_bytes(&mut chunk_final_host);
            gpu.runtime
                .memcpy_d2h_async(out_bytes, merge_out_dev.as_ptr(), &gpu.stream)?;
            gpu.stream.synchronize()?;
        }
        drop(patches_f16);
        Ok((chunk_final_host, chunk_deepstack_hosts))
    }

    /// Exact FP16 real-weight CPU reference path matching `encode_images_gpu` and `qwen3_vl.py`
    /// operator-for-operator (exact LayerNorm, all biases, `gelu_pytorch_tanh`, `gelu_exact`,
    /// per-frame `cu_seqlens` bidirectional attention, and DeepStack `use_postshuffle_norm`).
    fn encode_images_real_cpu(
        &self,
        weights: &VisionHostWeights,
        preprocessed: &[PreprocessedImage],
    ) -> Result<VisionBatch> {
        let num_images = preprocessed.len();
        let hidden = self.geometry.hidden_size as usize;
        let inter = self.geometry.intermediate_size as usize;
        let out_hidden = self.geometry.out_hidden_size as usize;
        let num_heads = self.geometry.num_heads as usize;
        let head_dim = self.geometry.head_dim() as usize;
        let merge = self.geometry.spatial_merge_size as usize;
        let merged_dim = merge * merge * hidden;
        let patch_dim = self.preprocess.patch_dim();

        let mut grid_thw = Vec::with_capacity(num_images);
        let mut tokens_per_image = Vec::with_capacity(num_images);
        let mut mm_block_hashes = Vec::with_capacity(num_images);
        let mut cu_seqlens = Vec::with_capacity(num_images + 1);
        cu_seqlens.push(0usize);

        let mut total_patches = 0usize;
        let mut total_merged_tokens = 0usize;
        for p in preprocessed {
            grid_thw.push(p.grid_thw);
            tokens_per_image.push(p.num_merged_tokens);
            mm_block_hashes.push(p.content_hash);
            let [t, h, w] = p.grid_thw;
            let frame_patches = (h as usize) * (w as usize);
            for _ in 0..t {
                total_patches += frame_patches;
                cu_seqlens.push(total_patches);
            }
            total_merged_tokens += p.num_merged_tokens as usize;
        }

        let cos_sin_2d = build_vit_rope_2d_cos_sin(
            &grid_thw,
            self.geometry.spatial_merge_size,
            head_dim as u32,
            self.rope_theta,
        )?;

        let mut patches_f16 = Vec::with_capacity(total_patches * patch_dim);
        for p in preprocessed {
            for &val in &p.patches_f32 {
                patches_f16.push(f32_to_f16(val));
            }
        }

        // 1. Conv3d patch embed + optional bias
        let mut hidden_f16 = vec![0u16; total_patches * hidden];
        gemm_f16_nt_cpu(
            &patches_f16,
            &weights.patch_embed_weight,
            &mut hidden_f16,
            total_patches,
            hidden,
            patch_dim,
            0.0,
        );
        vit_bias_act_cpu_f16(
            &mut hidden_f16,
            weights.patch_embed_bias.as_deref(),
            total_patches,
            hidden,
            VIT_ACT_IDENTITY,
        )?;

        // 2. Bilinear 2D positional embedding interpolation + residual add
        let mut pos_out_f16 = vec![0u16; total_patches * hidden];
        vit_pos_embed_bilinear_cpu_f16(
            &hidden_f16,
            &weights.pos_table,
            &grid_thw,
            &mut pos_out_f16,
            hidden,
            weights.table_grid_h as usize,
            weights.table_grid_w as usize,
            merge,
        )?;
        hidden_f16 = pos_out_f16;

        let mut norm_f16 = vec![0u16; total_patches * hidden];
        let mut q_f16 = vec![0u16; total_patches * hidden];
        let mut k_f16 = vec![0u16; total_patches * hidden];
        let mut v_f16 = vec![0u16; total_patches * hidden];
        let mut attn_out_f16 = vec![0u16; total_patches * hidden];
        let mut mlp_mid_f16 = vec![0u16; total_patches * inter];
        let mut deepstack_embeds: Vec<(u32, Vec<u16>)> = self
            .geometry
            .deepstack_visual_indexes
            .iter()
            .map(|&idx| (idx, Vec::new()))
            .collect();

        let scale = (head_dim as f32).sqrt().recip();
        let qkv_w_stride = hidden * hidden;

        // 3. ViT transformer blocks
        for (layer_idx_usize, lw) in weights.layers.iter().enumerate() {
            let layer_idx = layer_idx_usize as u32;

            vit_layernorm_cpu_f16(
                &hidden_f16,
                Some(&lw.norm1_weight),
                lw.norm1_bias.as_deref(),
                &mut norm_f16,
                total_patches,
                hidden,
                self.norm_eps,
            )?;

            gemm_f16_nt_cpu(
                &norm_f16,
                &lw.qkv_weight[0..qkv_w_stride],
                &mut q_f16,
                total_patches,
                hidden,
                hidden,
                0.0,
            );
            gemm_f16_nt_cpu(
                &norm_f16,
                &lw.qkv_weight[qkv_w_stride..2 * qkv_w_stride],
                &mut k_f16,
                total_patches,
                hidden,
                hidden,
                0.0,
            );
            gemm_f16_nt_cpu(
                &norm_f16,
                &lw.qkv_weight[2 * qkv_w_stride..3 * qkv_w_stride],
                &mut v_f16,
                total_patches,
                hidden,
                hidden,
                0.0,
            );
            if let Some(ref qkv_b) = lw.qkv_bias {
                vit_bias_act_cpu_f16(
                    &mut q_f16,
                    Some(&qkv_b[0..hidden]),
                    total_patches,
                    hidden,
                    VIT_ACT_IDENTITY,
                )?;
                vit_bias_act_cpu_f16(
                    &mut k_f16,
                    Some(&qkv_b[hidden..2 * hidden]),
                    total_patches,
                    hidden,
                    VIT_ACT_IDENTITY,
                )?;
                vit_bias_act_cpu_f16(
                    &mut v_f16,
                    Some(&qkv_b[2 * hidden..3 * hidden]),
                    total_patches,
                    hidden,
                    VIT_ACT_IDENTITY,
                )?;
            }

            vit_rope_2d_cpu_f16(
                Some(&mut q_f16),
                Some(&mut k_f16),
                &cos_sin_2d,
                total_patches,
                num_heads,
                head_dim,
            )?;

            // Exact per-frame bidirectional varlen attention
            for seq in 0..(cu_seqlens.len() - 1) {
                let start = cu_seqlens[seq];
                let end = cu_seqlens[seq + 1];
                let n = end - start;
                if n == 0 {
                    continue;
                }
                let mut scores = vec![0.0f32; n];
                let mut acc = vec![0.0f32; head_dim];
                for h in 0..num_heads {
                    for qi in 0..n {
                        let q_off = (start + qi) * hidden + h * head_dim;
                        let mut max_s = f32::NEG_INFINITY;
                        for ki in 0..n {
                            let k_off = (start + ki) * hidden + h * head_dim;
                            let mut dot = 0.0f32;
                            for d in 0..head_dim {
                                dot += f16_to_f32(q_f16[q_off + d]) * f16_to_f32(k_f16[k_off + d]);
                            }
                            let s = dot * scale;
                            scores[ki] = s;
                            if s > max_s {
                                max_s = s;
                            }
                        }
                        let mut denom = 0.0f32;
                        for s in &mut scores {
                            *s = (*s - max_s).exp();
                            denom += *s;
                        }
                        let inv_denom = if denom > 0.0 { 1.0 / denom } else { 0.0 };
                        acc.fill(0.0);
                        for ki in 0..n {
                            let w = scores[ki] * inv_denom;
                            let v_off = (start + ki) * hidden + h * head_dim;
                            for d in 0..head_dim {
                                acc[d] += w * f16_to_f32(v_f16[v_off + d]);
                            }
                        }
                        let o_off = (start + qi) * hidden + h * head_dim;
                        for d in 0..head_dim {
                            attn_out_f16[o_off + d] = f32_to_f16(acc[d]);
                        }
                    }
                }
            }

            gemm_f16_nt_cpu(
                &attn_out_f16,
                &lw.proj_weight,
                &mut hidden_f16,
                total_patches,
                hidden,
                hidden,
                1.0,
            );
            vit_bias_act_cpu_f16(
                &mut hidden_f16,
                lw.proj_bias.as_deref(),
                total_patches,
                hidden,
                VIT_ACT_IDENTITY,
            )?;

            vit_layernorm_cpu_f16(
                &hidden_f16,
                Some(&lw.norm2_weight),
                lw.norm2_bias.as_deref(),
                &mut norm_f16,
                total_patches,
                hidden,
                self.norm_eps,
            )?;

            gemm_f16_nt_cpu(
                &norm_f16,
                &lw.mlp_fc1_weight,
                &mut mlp_mid_f16,
                total_patches,
                inter,
                hidden,
                0.0,
            );
            vit_bias_act_cpu_f16(
                &mut mlp_mid_f16,
                lw.mlp_fc1_bias.as_deref(),
                total_patches,
                inter,
                VIT_ACT_GELU_TANH,
            )?;

            gemm_f16_nt_cpu(
                &mlp_mid_f16,
                &lw.mlp_fc2_weight,
                &mut hidden_f16,
                total_patches,
                hidden,
                inter,
                1.0,
            );
            vit_bias_act_cpu_f16(
                &mut hidden_f16,
                lw.mlp_fc2_bias.as_deref(),
                total_patches,
                hidden,
                VIT_ACT_IDENTITY,
            )?;

            if let Some(tap_pos) = self
                .geometry
                .deepstack_visual_indexes
                .iter()
                .position(|&idx| idx == layer_idx)
            {
                let tap_merger = weights
                    .deepstack_mergers
                    .iter()
                    .find(|(idx, _)| *idx == layer_idx)
                    .map(|(_, mw)| mw)
                    .ok_or_else(|| {
                        Sm75Error::InvalidConfig(format!(
                            "missing deepstack_mergers weights for configured deepstack_visual_indexes layer {layer_idx}"
                        ))
                    })?;
                deepstack_embeds[tap_pos].1 = run_merger_cpu(
                    tap_merger,
                    &hidden_f16,
                    total_patches,
                    total_merged_tokens,
                    hidden,
                    merged_dim,
                    out_hidden,
                    self.norm_eps,
                )?;
            }
        }

        // 4. Final VisionPatchMerger
        let patch_embeds_f16 = run_merger_cpu(
            &weights.merger,
            &hidden_f16,
            total_patches,
            total_merged_tokens,
            hidden,
            merged_dim,
            out_hidden,
            self.norm_eps,
        )?;

        let mrope_pos_ids =
            build_vision_only_mrope_3d_positions(&grid_thw, self.geometry.spatial_merge_size)?;

        Ok(VisionBatch {
            num_images: num_images as u32,
            tokens_per_image,
            grid_thw,
            patch_embeds_f16,
            deepstack_embeds,
            mrope_pos_ids,
            mrope_position_delta: 0,
            mm_block_hashes,
        })
    }

    /// Deterministic lightweight CPU/mock execution path exercising every ViT stage
    /// (Conv3d patch embed, exact bilinear 2D pos embed, 27 blocks with 2D RoPE +
    /// per-frame bidirectional attention + GELU MLP + DeepStack taps, and `2x2` `VisionPatchMerger`)
    /// without requiring on-disk weight files.
    fn encode_images_cpu(&self, preprocessed: &[PreprocessedImage]) -> Result<VisionBatch> {
        let num_images = preprocessed.len();
        let hidden = self.geometry.hidden_size as usize;
        let out_hidden = self.geometry.out_hidden_size as usize;
        let num_heads = self.geometry.num_heads as usize;
        let head_dim = self.geometry.head_dim() as usize;
        let merge = self.geometry.spatial_merge_size as usize;
        let merge_area = merge * merge;

        let mut grid_thw = Vec::with_capacity(num_images);
        let mut tokens_per_image = Vec::with_capacity(num_images);
        let mut mm_block_hashes = Vec::with_capacity(num_images);
        let mut cu_seqlens = Vec::with_capacity(num_images + 1);
        cu_seqlens.push(0usize);

        let mut total_patches = 0usize;
        for p in preprocessed {
            grid_thw.push(p.grid_thw);
            tokens_per_image.push(p.num_merged_tokens);
            mm_block_hashes.push(p.content_hash);
            let [t, h, w] = p.grid_thw;
            let frame_patches = (h as usize) * (w as usize);
            for _ in 0..t {
                total_patches += frame_patches;
                cu_seqlens.push(total_patches);
            }
        }

        // 1. Deterministic Conv3d patch embedding: [total_patches, patch_dim] -> [total_patches, hidden]
        let mut hidden_states = vec![0.0f32; total_patches * hidden];
        let mut patch_cursor = 0usize;
        for p in preprocessed {
            let patch_dim = p.patch_dim;
            let inv_norm = 1.0f32 / (patch_dim as f32).sqrt();
            let n_p = p.num_patches();
            for local in 0..n_p {
                let src = &p.patches_f32[local * patch_dim..(local + 1) * patch_dim];
                let dst = &mut hidden_states[patch_cursor * hidden..(patch_cursor + 1) * hidden];
                // Fold every patch pixel into hidden_size via deterministic strided projection
                // so every single pixel mutation propagates cleanly into the embedding vector.
                for (i, &v) in src.iter().enumerate() {
                    let d0 = i % hidden;
                    let d1 = (i * 7 + 13) % hidden;
                    let sign = if ((i ^ (i >> 3)) & 1) == 0 {
                        1.0f32
                    } else {
                        -1.0f32
                    };
                    dst[d0] += v * inv_norm;
                    dst[d1] += v * sign * (0.5 * inv_norm);
                }
                patch_cursor += 1;
            }
        }

        // 2. Exact bilinear 2D positional embedding interpolation (matching sm75_vit_pos_embed_bilinear_fp16)
        add_deterministic_bilinear_pos_embed(
            &mut hidden_states,
            &grid_thw,
            hidden,
            self.pos_table_grid_h as usize,
            self.pos_table_grid_w as usize,
            merge,
        );

        // 3. 2D ViT RoPE (cos, sin) frequency table for head_dim=72
        let cos_sin_2d = build_vit_rope_2d_cos_sin(
            &grid_thw,
            self.geometry.spatial_merge_size,
            head_dim as u32,
            self.rope_theta,
        )?;

        // Scratch buffers reused across all 27 layers
        let mut normed = vec![0.0f32; total_patches * hidden];
        let mut q = vec![0.0f32; total_patches * hidden];
        let mut k = vec![0.0f32; total_patches * hidden];
        let mut v = vec![0.0f32; total_patches * hidden];
        let mut attn_out = vec![0.0f32; total_patches * hidden];
        let mut deepstack_embeds: Vec<(u32, Vec<u16>)> = self
            .geometry
            .deepstack_visual_indexes
            .iter()
            .map(|&idx| (idx, Vec::new()))
            .collect();

        // 4. 27 ViT Transformer blocks
        for layer_idx in 0..self.geometry.depth {
            // 4a. LayerNorm1
            layer_norm_rows(&hidden_states, &mut normed, total_patches, hidden, self.norm_eps);

            // 4b. Lightweight structured Q, K, V projections
            let phase = (layer_idx as f32) * 0.13 + 0.1;
            let cq = phase.cos();
            let sq = phase.sin();
            let ck = (phase * 1.7).cos();
            let sk = (phase * 1.7).sin();
            let cv = (phase * 2.3).cos();
            let sv = (phase * 2.3).sin();

            for p in 0..total_patches {
                let row = &normed[p * hidden..(p + 1) * hidden];
                let q_row = &mut q[p * hidden..(p + 1) * hidden];
                let k_row = &mut k[p * hidden..(p + 1) * hidden];
                let v_row = &mut v[p * hidden..(p + 1) * hidden];
                for d in 0..hidden {
                    let partner = (d + 37) % hidden;
                    let a = row[d];
                    let b = row[partner];
                    q_row[d] = a * cq + b * sq;
                    k_row[d] = a * ck - b * sk;
                    v_row[d] = a * cv + b * sv;
                }
            }

            // 4c. Exact 2D ViT RoPE on Q and K
            apply_vit_rope_2d_f32(&mut q, &cos_sin_2d, total_patches, num_heads, head_dim)?;
            apply_vit_rope_2d_f32(&mut k, &cos_sin_2d, total_patches, num_heads, head_dim)?;

            // 4d. Unpadded varlen bidirectional per-frame multi-head attention
            let scale = (head_dim as f32).sqrt().recip();
            for seq_idx in 0..(cu_seqlens.len() - 1) {
                let start = cu_seqlens[seq_idx];
                let end = cu_seqlens[seq_idx + 1];
                let n_seq = end - start;
                if n_seq == 0 {
                    continue;
                }

                if n_seq <= CPU_MOCK_EXACT_ATTN_MAX_PATCHES {
                    let mut scores = [0.0f32; CPU_MOCK_EXACT_ATTN_MAX_PATCHES];
                    for h in 0..num_heads {
                        for qi in 0..n_seq {
                            let q_off = (start + qi) * hidden + h * head_dim;
                            let q_vec = &q[q_off..q_off + head_dim];
                            let mut max_s = f32::NEG_INFINITY;
                            for ki in 0..n_seq {
                                let k_off = (start + ki) * hidden + h * head_dim;
                                let k_vec = &k[k_off..k_off + head_dim];
                                let mut dot = 0.0f32;
                                for d in 0..head_dim {
                                    dot += q_vec[d] * k_vec[d];
                                }
                                let s = dot * scale;
                                scores[ki] = s;
                                if s > max_s {
                                    max_s = s;
                                }
                            }
                            let mut denom = 0.0f32;
                            for s in &mut scores[..n_seq] {
                                *s = (*s - max_s).exp();
                                denom += *s;
                            }
                            let inv_denom = if denom > 0.0 { 1.0 / denom } else { 0.0 };

                            let out_off = (start + qi) * hidden + h * head_dim;
                            let out_vec = &mut attn_out[out_off..out_off + head_dim];
                            out_vec.fill(0.0);
                            for ki in 0..n_seq {
                                let w = scores[ki] * inv_denom;
                                let v_off = (start + ki) * hidden + h * head_dim;
                                let v_vec = &v[v_off..v_off + head_dim];
                                for d in 0..head_dim {
                                    out_vec[d] += w * v_vec[d];
                                }
                            }
                        }
                    }
                } else {
                    // Bounded O(N) global bidirectional mixing for large resolutions in CPU mock mode.
                    let inv_n = 1.0f32 / (n_seq as f32);
                    let mut mean_v = vec![0.0f32; hidden];
                    for pi in start..end {
                        let v_row = &v[pi * hidden..(pi + 1) * hidden];
                        for d in 0..hidden {
                            mean_v[d] += v_row[d] * inv_n;
                        }
                    }
                    for pi in start..end {
                        let q_row = &q[pi * hidden..(pi + 1) * hidden];
                        let k_row = &k[pi * hidden..(pi + 1) * hidden];
                        let v_row = &v[pi * hidden..(pi + 1) * hidden];
                        let o_row = &mut attn_out[pi * hidden..(pi + 1) * hidden];
                        for h in 0..num_heads {
                            let base = h * head_dim;
                            let mut self_dot = 0.0f32;
                            for d in 0..head_dim {
                                self_dot += q_row[base + d] * k_row[base + d];
                            }
                            let gate = 1.0 / (1.0 + (-self_dot * scale).exp());
                            let inv_g = 1.0 - gate;
                            for d in 0..head_dim {
                                o_row[base + d] =
                                    gate * v_row[base + d] + inv_g * mean_v[base + d];
                            }
                        }
                    }
                }
            }

            // Residual add (attention branch scaled gently for depth=27 stability)
            let attn_scale = 0.12f32;
            for i in 0..hidden_states.len() {
                hidden_states[i] += attn_scale * attn_out[i];
            }

            // 4e. LayerNorm2 + gelu_pytorch_tanh MLP + residual add
            layer_norm_rows(&hidden_states, &mut normed, total_patches, hidden, self.norm_eps);
            let mlp_scale = 0.12f32;
            let shift = ((layer_idx as usize) * 19 + 5) % hidden;
            for p in 0..total_patches {
                let n_row = &normed[p * hidden..(p + 1) * hidden];
                let h_row = &mut hidden_states[p * hidden..(p + 1) * hidden];
                for d in 0..hidden {
                    let up = n_row[d] * 0.75 + n_row[(d + shift) % hidden] * 0.25;
                    let act = gelu_tanh_f32(up);
                    h_row[d] += mlp_scale * act;
                }
            }

            // 4f. DeepStack visual tap (post-shuffle LayerNorm + exact GELU)
            if let Some(tap_pos) = self
                .geometry
                .deepstack_visual_indexes
                .iter()
                .position(|&idx| idx == layer_idx)
            {
                deepstack_embeds[tap_pos].1 = vision_patch_merger_cpu(
                    &hidden_states,
                    total_patches,
                    hidden,
                    merge_area,
                    out_hidden,
                    self.norm_eps,
                    true,
                    layer_idx + 1,
                )?;
            }
        }

        // 5. Final VisionPatchMerger (pre-shuffle LayerNorm + 2x2 merge + exact GELU)
        let patch_embeds_f16 = vision_patch_merger_cpu(
            &hidden_states,
            total_patches,
            hidden,
            merge_area,
            out_hidden,
            self.norm_eps,
            false,
            0,
        )?;

        let mrope_pos_ids =
            build_vision_only_mrope_3d_positions(&grid_thw, self.geometry.spatial_merge_size)?;

        Ok(VisionBatch {
            num_images: num_images as u32,
            tokens_per_image,
            grid_thw,
            patch_embeds_f16,
            deepstack_embeds,
            mrope_pos_ids,
            mrope_position_delta: 0,
            mm_block_hashes,
        })
    }
}

pub(super) enum MediaStorage<'a> {
    Borrowed(&'a [MediaInput]),
    Owned(Vec<MediaInput>),
}

impl MediaStorage<'_> {
    #[inline]
    fn as_slice(&self) -> &[MediaInput] {
        match self {
            Self::Borrowed(s) => s,
            Self::Owned(v) => v.as_slice(),
        }
    }

    fn release_image_rgb(&mut self, media_idx: usize) {
        if let Self::Owned(items) = self {
            if let Some(MediaInput::Image(img)) = items.get_mut(media_idx) {
                img.rgb_bytes.clear();
                img.rgb_bytes.shrink_to_fit();
            }
        }
    }

    fn release_video_frame_rgb(&mut self, media_idx: usize, frame_idx: usize) {
        if let Self::Owned(items) = self {
            if let Some(MediaInput::Video(vid)) = items.get_mut(media_idx) {
                if let Some(frame) = vid.frames.get_mut(frame_idx) {
                    frame.rgb_bytes.clear();
                    frame.rgb_bytes.shrink_to_fit();
                }
            }
        }
    }

    fn release_unreferenced(
        &mut self,
        img_refs: &HashMap<usize, usize>,
        vid_frame_refs: &HashMap<(usize, usize), usize>,
    ) {
        if let Self::Owned(items) = self {
            for (media_idx, item) in items.iter_mut().enumerate() {
                match item {
                    MediaInput::Image(img) => {
                        if img_refs.get(&media_idx).copied().unwrap_or(0) == 0 {
                            img.rgb_bytes.clear();
                            img.rgb_bytes.shrink_to_fit();
                        }
                    }
                    MediaInput::Video(vid) => {
                        for (fi, frame) in vid.frames.iter_mut().enumerate() {
                            if vid_frame_refs.get(&(media_idx, fi)).copied().unwrap_or(0) == 0 {
                                frame.rgb_bytes.clear();
                                frame.rgb_bytes.shrink_to_fit();
                            }
                        }
                    }
                }
            }
        }
    }

    fn release_all(&mut self) {
        if let Self::Owned(items) = self {
            for item in items.iter_mut() {
                match item {
                    MediaInput::Image(img) => {
                        img.rgb_bytes.clear();
                        img.rgb_bytes.shrink_to_fit();
                    }
                    MediaInput::Video(vid) => {
                        for frame in &mut vid.frames {
                            frame.rgb_bytes.clear();
                            frame.rgb_bytes.shrink_to_fit();
                        }
                    }
                }
            }
        }
    }
}

pub(super) enum PlannedMediaSlice {
    Image {
        media_idx: usize,
        content_hash: [u8; 32],
        key: VisionEmbedKey,
    },
    VideoPair {
        media_idx: usize,
        frame_indices: Vec<usize>,
        out_h: u32,
        out_w: u32,
        expected_grid: [u32; 3],
        expected_tokens: u32,
        midpoint_ts_sec: f32,
        pair_hash: [u8; 32],
        key: VisionEmbedKey,
    },
}

#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn run_merger_gpu(
    aot: &Sm75AotLibrary,
    cublas: &CublasHandle,
    mw: &VisionMergerWeights,
    hidden_dev_ptr: *const c_void,
    norm_dev_ptr: *mut c_void,
    merge_mid_dev_ptr: *mut c_void,
    merge_out_dev_ptr: *mut c_void,
    total_patches: usize,
    total_merged_tokens: usize,
    hidden: usize,
    merged_dim: usize,
    out_hidden: usize,
    norm_eps: f32,
    raw_stream: Sm75Stream,
) -> Result<()> {
    if mw.use_postshuffle_norm {
        // DeepStack merger: view(-1, merged_dim) FIRST, then LayerNorm(merged_dim)
        aot.vit_layernorm_fp16(
            hidden_dev_ptr.cast(),
            mw.norm_weight.as_ptr().cast(),
            opt_dev_ptr(mw.norm_bias.as_ref()).cast(),
            norm_dev_ptr.cast(),
            total_merged_tokens as i64,
            merged_dim as i32,
            norm_eps,
            raw_stream,
        )?;
    } else {
        // Main merger: LayerNorm(hidden) FIRST, then zero-copy view(-1, merged_dim)
        aot.vit_layernorm_fp16(
            hidden_dev_ptr.cast(),
            mw.norm_weight.as_ptr().cast(),
            opt_dev_ptr(mw.norm_bias.as_ref()).cast(),
            norm_dev_ptr.cast(),
            total_patches as i64,
            hidden as i32,
            norm_eps,
            raw_stream,
        )?;
    }
    cublas.gemm_f16_row_major_nt(
        total_merged_tokens as i32,
        merged_dim as i32,
        merged_dim as i32,
        1.0,
        (norm_dev_ptr as *const c_void).cast(),
        mw.fc1_weight.as_ptr(),
        0.0,
        merge_mid_dev_ptr.cast(),
    )?;
    aot.vit_bias_act_fp16(
        merge_mid_dev_ptr.cast(),
        opt_dev_ptr(mw.fc1_bias.as_ref()).cast(),
        total_merged_tokens as i64,
        merged_dim as i32,
        VIT_ACT_GELU_EXACT,
        raw_stream,
    )?;
    cublas.gemm_f16_row_major_nt(
        total_merged_tokens as i32,
        out_hidden as i32,
        merged_dim as i32,
        1.0,
        (merge_mid_dev_ptr as *const c_void).cast(),
        mw.fc2_weight.as_ptr(),
        0.0,
        merge_out_dev_ptr.cast(),
    )?;
    if let Some(ref b) = mw.fc2_bias {
        aot.vit_bias_act_fp16(
            merge_out_dev_ptr.cast(),
            b.as_ptr().cast(),
            total_merged_tokens as i64,
            out_hidden as i32,
            VIT_ACT_IDENTITY,
            raw_stream,
        )?;
    }
    Ok(())
}
