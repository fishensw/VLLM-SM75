use sm75_core::step::{DecodedVideo, MediaInput};
use sm75_core::{
    DecodedImage, EngineHandle, EngineMetrics, KvPoolStats, ModelArch, Result as Sm75Result,
    Sm75Config, Sm75Error, TokenDelta, VisionEncoder,
};
use sm75_engine::Sm75Engine;
use sm75_server::{
    DpIslandMetric, DpTelemetrySummary, ExecutionRequest, ParserKind, RequestExecutor,
    Sm75Tokenizer, VideoInputSource as ServerVideoInputSource,
};
use sm75_vision::{
    build_mrope_3d_positions_with_delta_multi, compute_images_mm_block_hashes,
    decode_image_sources, decode_video_source, estimate_decoded_image_tokens,
    estimate_muse_image_tokens, estimate_video_frame_tokens, validate_video_count,
    MuseVisionTransformer, PreprocessConfig, QwenVisionHolder, VideoDecodeConfig,
    VideoInputSource as VisionVideoInputSource, VideoPreprocessConfig, MAX_VISION_IMAGES,
    MUSE_MAX_IMAGE_TOKENS,
};
use std::sync::Arc;
use std::time::Instant;
use tokio::sync::mpsc;

pub(crate) struct EngineServerAdapter {
    pub(crate) engine: Arc<Sm75Engine>,
    pub(crate) vision: Option<QwenVisionHolder>,
    pub(crate) muse_vision: Option<MuseVisionTransformer>,
    pub(crate) vision_enabled: bool,
    pub(crate) has_audio_tower: bool,
    pub(crate) tokenizer: Arc<Sm75Tokenizer>,
    pub(crate) preprocess_cfg: PreprocessConfig,
    pub(crate) video_preprocess_cfg: VideoPreprocessConfig,
    pub(crate) spatial_merge_size: u32,
    pub(crate) parser_kind: ParserKind,
}

impl EngineHandle for EngineServerAdapter {
    fn config(&self) -> &Sm75Config {
        self.engine.config()
    }

    fn metrics(&self) -> Arc<EngineMetrics> {
        self.engine.metrics()
    }

    fn kv_stats(&self) -> KvPoolStats {
        self.engine.kv_stats()
    }

    fn is_ready(&self) -> bool {
        self.engine.is_ready()
    }
}

fn encode_muse_vision_batch(
    muse_vit: &MuseVisionTransformer,
    images: &[DecodedImage],
) -> Sm75Result<sm75_core::VisionBatch> {
    let is_multi_thread = tokio::runtime::Handle::try_current()
        .is_ok_and(|h| h.runtime_flavor() == tokio::runtime::RuntimeFlavor::MultiThread);
    if is_multi_thread {
        tokio::task::block_in_place(|| muse_vit.encode_images(images))
    } else {
        muse_vit.encode_images(images)
    }
}

impl RequestExecutor for EngineServerAdapter {
    fn submit(&self, req: ExecutionRequest) -> Sm75Result<mpsc::UnboundedReceiver<TokenDelta>> {
        self.submit_with_grammar(req, None)
    }

    fn submit_with_grammar(
        &self,
        req: ExecutionRequest,
        grammar: Option<sm75_engine::BoxedTokenGrammar>,
    ) -> Sm75Result<mpsc::UnboundedReceiver<TokenDelta>> {
        let media: Vec<MediaInput> = if !req.media.is_empty() {
            req.media
        } else if !req.images.is_empty() {
            req.images.into_iter().map(MediaInput::Image).collect()
        } else {
            Vec::new()
        };
        let vision_batch = if !media.is_empty() {
            if !self.vision_enabled {
                return Err(Sm75Error::InvalidConfig(
                    "vision disabled (SM75_VISION=0)".to_string(),
                ));
            }
            if let Some(ref muse_vit) = self.muse_vision {
                if !muse_vit.is_enabled() {
                    return Err(Sm75Error::InvalidConfig(
                        "vision disabled (SM75_VISION=0)".to_string(),
                    ));
                }
                let mut flat_images: Vec<DecodedImage> = Vec::with_capacity(media.len());
                for item in media {
                    match item {
                        MediaInput::Image(img) => flat_images.push(img),
                        MediaInput::Video(vid) => flat_images.extend(vid.frames),
                    }
                }
                let t0 = Instant::now();
                let mut vb = encode_muse_vision_batch(muse_vit, &flat_images)?;
                let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
                let vision_tokens: u32 = vb.tokens_per_image.iter().sum();
                tracing::info!(
                    num_images = flat_images.len(),
                    vision_tokens,
                    elapsed_ms,
                    "encoded Muse vision batch"
                );
                if req.mm_block_hashes.len() == flat_images.len() {
                    vb.mm_block_hashes = req.mm_block_hashes;
                }
                // Muse-Glimmer uses 1D RoPE; clear any vision-only mrope_pos_ids emitted by ViT.
                vb.mrope_pos_ids = [Vec::new(), Vec::new(), Vec::new()];
                vb.mrope_position_delta = 0;
                Some(vb)
            } else if let Some(ref vit) = self.vision {
                let is_multi_thread = tokio::runtime::Handle::try_current().is_ok_and(|h| {
                    h.runtime_flavor() == tokio::runtime::RuntimeFlavor::MultiThread
                });
                let video_cfg = self.video_preprocess_cfg;
                let mut vb = if is_multi_thread {
                    tokio::task::block_in_place(|| {
                        vit.spawn_preencode_media(media, video_cfg).wait()
                    })?
                } else {
                    vit.spawn_preencode_media(media, video_cfg).wait()?
                };
                if vb.mm_block_hashes.len() != vb.grid_thw.len()
                    && req.mm_block_hashes.len() == vb.grid_thw.len()
                {
                    vb.mm_block_hashes = req.mm_block_hashes;
                }
                let sp = self.tokenizer.special_tokens();
                if !vb.grid_thw.is_empty() && !req.prompt_token_ids.is_empty() {
                    let mut pad_ids = vec![sp.image_pad];
                    if let Some(vid_pad) = sp.id_of(sm75_tokenizer::TOK_VIDEO_PAD) {
                        if vid_pad != sp.image_pad {
                            pad_ids.push(vid_pad);
                        }
                    }
                    match build_mrope_3d_positions_with_delta_multi(
                        &req.prompt_token_ids,
                        &pad_ids,
                        sp.vision_start,
                        &vb.grid_thw,
                        self.spatial_merge_size,
                    ) {
                        Ok((mrope_pos, delta)) => {
                            vb.mrope_pos_ids = mrope_pos;
                            vb.mrope_position_delta = delta;
                        }
                        Err(err) => {
                            tracing::warn!(
                                %err,
                                "failed to build full-prompt 3D MRoPE positions; clearing vision-only mrope_pos_ids"
                            );
                            vb.mrope_pos_ids = [Vec::new(), Vec::new(), Vec::new()];
                            vb.mrope_position_delta = 0;
                        }
                    }
                } else {
                    vb.mrope_pos_ids = [Vec::new(), Vec::new(), Vec::new()];
                    vb.mrope_position_delta = 0;
                }
                Some(vb)
            } else {
                return Err(Sm75Error::Vision(
                    "multimodal request received but vision encoder is not loaded for this model"
                        .to_string(),
                ));
            }
        } else {
            None
        };
        if grammar.is_some() {
            self.engine.submit_generation_unbounded_with_grammar(
                req.request_id,
                req.prompt_token_ids,
                req.sampling,
                vision_batch,
                req.vision_token_positions,
                grammar,
            )
        } else {
            self.engine.submit_generation_unbounded(
                req.request_id,
                req.prompt_token_ids,
                req.sampling,
                vision_batch,
                req.vision_token_positions,
            )
        }
    }

    fn cancel(&self, request_id: &str) {
        let _ = self.engine.abort_request(request_id);
    }

    fn parser_kind(&self) -> ParserKind {
        self.parser_kind
    }

    fn spec_enabled(&self) -> bool {
        self.engine.spec_enabled()
    }

    fn set_spec_enabled(&self, enabled: bool) -> bool {
        self.engine.set_spec_enabled(enabled)
    }

    fn decode_images_from_sources(
        &self,
        sources: &[&str],
        max_images: usize,
    ) -> Sm75Result<Option<(Vec<DecodedImage>, Vec<[u8; 32]>)>> {
        if !self.vision_enabled {
            return Err(Sm75Error::InvalidConfig(
                "vision disabled (SM75_VISION=0)".to_string(),
            ));
        }
        let limit = max_images.min(MAX_VISION_IMAGES as usize);
        if sources.len() > limit {
            return Err(Sm75Error::InvalidConfig(format!(
                "request contains {} images, exceeding max_images_per_prompt={limit}",
                sources.len()
            )));
        }
        let images = decode_image_sources(sources)?;
        let hashes = compute_images_mm_block_hashes(&images)?;
        Ok(Some((images, hashes)))
    }

    fn estimate_image_token_counts(
        &self,
        images: &[DecodedImage],
        _default_image_tokens: usize,
    ) -> Sm75Result<Vec<usize>> {
        if !self.vision_enabled {
            return Err(Sm75Error::InvalidConfig(
                "vision disabled (SM75_VISION=0)".to_string(),
            ));
        }
        let mut counts = Vec::with_capacity(images.len());
        if self.engine.config().arch == ModelArch::MuseGlimmer15_30B {
            for img in images {
                let (_grid, num_toks) =
                    estimate_muse_image_tokens(img.height, img.width, MUSE_MAX_IMAGE_TOKENS)?;
                counts.push(num_toks as usize);
            }
            return Ok(counts);
        }
        for img in images {
            let (_grid, num_toks) = estimate_decoded_image_tokens(img, &self.preprocess_cfg)?;
            counts.push(num_toks as usize);
        }
        Ok(counts)
    }

    fn decode_videos_from_sources(
        &self,
        sources: &[ServerVideoInputSource],
        fps_override: Option<f32>,
        max_frames_override: Option<u32>,
    ) -> Sm75Result<Vec<DecodedVideo>> {
        if !self.vision_enabled {
            return Err(Sm75Error::InvalidConfig(
                "vision disabled (SM75_VISION=0)".to_string(),
            ));
        }
        let cfg = self.engine.config();
        if cfg.max_videos_per_prompt == 0 && !sources.is_empty() {
            return Err(Sm75Error::InvalidConfig(
                "video input is disabled (max_videos_per_prompt=0)".to_string(),
            ));
        }
        validate_video_count(sources.len(), cfg.max_videos_per_prompt)?;
        let decode_cfg = VideoDecodeConfig {
            fps: fps_override.unwrap_or(cfg.video_fps),
            max_frames: max_frames_override.unwrap_or(cfg.video_max_frames),
            ..VideoDecodeConfig::default()
        };
        let mut decoded = Vec::with_capacity(sources.len());
        for (idx, src) in sources.iter().enumerate() {
            let vision_src = match src {
                ServerVideoInputSource::FrameList(frames) => {
                    VisionVideoInputSource::FrameList(frames.clone())
                }
                ServerVideoInputSource::DataUrlOrPath(raw) => {
                    VisionVideoInputSource::DataUrlOrPath(raw.clone())
                }
            };
            let vid = decode_video_source(&vision_src, &decode_cfg)
                .map_err(|e| Sm75Error::Vision(format!("video[{idx}]: {e}")))?;
            decoded.push(vid);
        }
        Ok(decoded)
    }

    fn estimate_video_frame_token_counts(
        &self,
        videos: &[DecodedVideo],
    ) -> Sm75Result<Vec<Vec<(f32, usize)>>> {
        if !self.vision_enabled {
            return Err(Sm75Error::InvalidConfig(
                "vision disabled (SM75_VISION=0)".to_string(),
            ));
        }
        let mut out = Vec::with_capacity(videos.len());
        if self.engine.config().arch == ModelArch::MuseGlimmer15_30B {
            for vid in videos {
                let mut per_frame = Vec::with_capacity(vid.frames.len());
                let fallback_fps = if vid.fps.is_finite() && vid.fps > 0.0 {
                    vid.fps.max(0.25)
                } else {
                    2.0
                };
                for (idx, frame) in vid.frames.iter().enumerate() {
                    let (_grid, num_toks) = estimate_muse_image_tokens(
                        frame.height,
                        frame.width,
                        MUSE_MAX_IMAGE_TOKENS,
                    )?;
                    let ts = vid
                        .timestamps_sec
                        .get(idx)
                        .copied()
                        .filter(|v| v.is_finite())
                        .unwrap_or_else(|| (idx as f32) / fallback_fps);
                    per_frame.push((ts, num_toks as usize));
                }
                out.push(per_frame);
            }
            return Ok(out);
        }
        for vid in videos {
            out.push(estimate_video_frame_tokens(vid, &self.video_preprocess_cfg)?);
        }
        Ok(out)
    }

    fn has_audio_tower(&self) -> bool {
        self.has_audio_tower
    }

    fn media_limits(&self) -> (u32, u32, f32, u32) {
        let cfg = self.engine.config();
        (
            cfg.max_images_per_prompt,
            cfg.max_videos_per_prompt,
            cfg.video_fps,
            cfg.video_max_frames,
        )
    }

    fn dp_telemetry(&self) -> Option<DpTelemetrySummary> {
        let r = self.engine.router_snapshot();
        let statuses = self.engine.island_statuses();
        let islands = statuses
            .into_iter()
            .map(|s| DpIslandMetric {
                island_id: s.island_id,
                device_ids: s.device_ids,
                root_complex_ids: s.root_complex_ids,
                healthy: s.healthy,
                is_idle: s.is_idle,
                active_requests: s.active_requests,
                queued_tokens: s.queued_tokens,
                kv_usage_ratio: s.kv_usage_ratio,
                kv_used_blocks: s.kv_used_blocks,
                kv_total_blocks: s.kv_total_blocks,
                prefix_hit_tokens: s.prefix_hit_tokens,
                prefix_query_tokens: s.prefix_query_tokens,
                tracked_prefix_blocks: s.tracked_prefix_blocks,
                routed_requests_total: s.routed_requests_total,
                prefix_hit_requests_total: s.prefix_hit_requests_total,
                overload_redirects_total: s.overload_redirects_total,
                unhealthy_failovers_total: s.unhealthy_failovers_total,
                cuda_graph_captures: s.cuda_graph_captures,
                cuda_graph_replays: s.cuda_graph_replays,
            })
            .collect();
        Some(DpTelemetrySummary {
            num_islands: r.num_islands,
            healthy_islands: r.healthy_islands,
            total_routed_requests: r.total_routed_requests,
            total_prefix_hits: r.total_prefix_hits,
            total_overload_redirects: r.total_overload_redirects,
            total_unhealthy_failovers: r.total_unhealthy_failovers,
            islands,
        })
    }

    fn ssd_kv_telemetry(&self) -> Option<sm75_server::executor::SsdKvTelemetrySnapshot> {
        self.engine.sync_ssd_kv_metrics();
        let s = self.engine.metrics().ssd_kv_metrics();
        Some(sm75_server::executor::SsdKvTelemetrySnapshot {
            used_bytes: s.used_bytes,
            quota_bytes: s.quota_bytes,
            restore_bytes_total: s.restore_bytes_total,
            last_restore_mib_per_s: s.last_restore_mib_per_s,
            hit_tokens_total: s.hit_tokens_total,
            skipped_quota_total: s.skipped_quota_total,
            d2_defer_timeouts_total: s.d2_defer_timeouts_total,
        })
    }
}

