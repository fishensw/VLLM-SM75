use super::*;

pub(crate) const DEFAULT_IMAGE_TOKENS_FALLBACK: usize = 64;

/// Honest HTTP 400 error message returned when audio input is submitted to a vision-only model.
pub(crate) const AUDIO_UNSUPPORTED_MESSAGE: &str =
    "Audio input is not supported by this model checkpoint (vision-only; no audio_tower weights loaded). Load an audio-capable Omni checkpoint for native audio inference.";

/// Ordered multimodal item collected during request parsing (preserves exact reading order).
#[derive(Debug, Clone)]
pub(crate) enum CollectedMediaItem {
    Image(String),
    Video {
        source: VideoInputSource,
        fps: Option<f32>,
        max_frames: Option<u32>,
    },
}

/// Decoded multimodal bundle shared by OpenAI Chat, OpenAI Responses, and Anthropic gateways.
#[derive(Debug, Clone, Default)]
pub(crate) struct DecodedMediaBundle {
    pub images: Vec<DecodedImage>,
    pub media: Vec<MediaInput>,
    pub mm_block_hashes: Vec<[u8; 32]>,
    pub image_token_counts: Vec<usize>,
    pub video_frame_token_counts: Vec<Vec<(f32, usize)>>,
}

fn validate_video_override_params(fps: Option<f32>, max_frames: Option<u32>) -> Result<()> {
    if let Some(f) = fps {
        if !f.is_finite() || f <= 0.0 || f > 60.0 {
            return Err(Sm75Error::InvalidConfig(format!(
                "video fps={f} must be finite and in (0.0, 60.0]"
            )));
        }
    }
    if let Some(mf) = max_frames {
        let cap = sm75_core::config::MAX_CONFIG_VIDEO_FRAMES;
        if mf == 0 || mf > cap {
            return Err(Sm75Error::InvalidConfig(format!(
                "video max_frames={mf} must be in [1, {cap}]"
            )));
        }
    }
    Ok(())
}

fn derive_video_slice_hash(video_hash: &[u8; 32], slice_idx: usize) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(b"sm75-video-slice-hash-v1:");
    hasher.update(video_hash);
    hasher.update((slice_idx as u64).to_le_bytes());
    let mut out = [0u8; 32];
    out.copy_from_slice(&hasher.finalize());
    out
}

/// Validate audio capability, enforce image/video limits & SSRF policies, decode all images and
/// videos on `MediaDecodePool`, and reassemble `MediaInput` + `mm_block_hashes` in exact reading order.
pub(crate) async fn decode_collected_media(
    state: &Arc<ServerState>,
    items: Vec<CollectedMediaItem>,
    audio_count: usize,
    req_fps_override: Option<f32>,
    req_max_frames_override: Option<u32>,
) -> Result<DecodedMediaBundle> {
    let cfg = state.executor.config();
    if audio_count > 0 {
        if !state.executor.has_audio_tower() {
            return Err(Sm75Error::InvalidConfig(
                AUDIO_UNSUPPORTED_MESSAGE.to_string(),
            ));
        }
        let max_audios = cfg.max_audios_per_prompt as usize;
        if audio_count > max_audios {
            return Err(Sm75Error::InvalidConfig(format!(
                "request contains {audio_count} audio inputs, exceeding max_audios_per_prompt={max_audios}"
            )));
        }
    }

    if items.is_empty() {
        return Ok(DecodedMediaBundle::default());
    }

    validate_video_override_params(req_fps_override, req_max_frames_override)?;

    let (max_images_cfg, max_videos_cfg, _, _) = state.executor.media_limits();
    let max_images = (max_images_cfg as usize).min(MAX_IMAGES_PER_PROMPT);
    let max_videos =
        (max_videos_cfg as usize).min(sm75_core::config::MAX_CONFIG_VIDEOS_PER_PROMPT as usize);

    enum OrderSlot {
        Image(usize),
        Video(usize),
    }

    let mut image_sources: Vec<String> = Vec::new();
    let mut video_specs: Vec<(VideoInputSource, Option<f32>, Option<u32>)> = Vec::new();
    let mut order: Vec<OrderSlot> = Vec::with_capacity(items.len());

    for item in items {
        match item {
            CollectedMediaItem::Image(src) => {
                if image_sources.len() >= max_images {
                    return Err(Sm75Error::InvalidConfig(format!(
                        "request exceeds max_images_per_prompt={max_images}"
                    )));
                }
                let idx = image_sources.len();
                image_sources.push(src);
                order.push(OrderSlot::Image(idx));
            }
            CollectedMediaItem::Video {
                source,
                fps,
                max_frames,
            } => {
                if max_videos == 0 {
                    return Err(Sm75Error::InvalidConfig(
                        "video input is disabled (max_videos_per_prompt=0)".to_string(),
                    ));
                }
                if video_specs.len() >= max_videos {
                    return Err(Sm75Error::InvalidConfig(format!(
                        "request exceeds max_videos_per_prompt={max_videos}"
                    )));
                }
                let eff_fps = fps.or(req_fps_override);
                let eff_mf = max_frames.or(req_max_frames_override);
                validate_video_override_params(eff_fps, eff_mf)?;
                let idx = video_specs.len();
                video_specs.push((source, eff_fps, eff_mf));
                order.push(OrderSlot::Video(idx));
            }
        }
    }

    // Fast synchronous SSRF & URL scheme validation before acquiring blocking decode permits.
    for (idx, src) in image_sources.iter().enumerate() {
        state
            .media_pool
            .validate_source_policy(src)
            .map_err(|e| Sm75Error::Vision(format!("image[{idx}]: {e}")))?;
    }
    for (idx, (src, _, _)) in video_specs.iter().enumerate() {
        match src {
            VideoInputSource::DataUrlOrPath(raw) => {
                state
                    .media_pool
                    .validate_video_source_policy(raw)
                    .map_err(|e| Sm75Error::Vision(format!("video[{idx}]: {e}")))?;
            }
            VideoInputSource::FrameList(frames) => {
                state
                    .media_pool
                    .validate_video_frame_list_policy(frames)
                    .map_err(|e| Sm75Error::Vision(format!("video[{idx}]: {e}")))?;
            }
        }
    }

    let permits = image_sources.len().saturating_add(video_specs.len()).max(1);
    let executor = Arc::clone(&state.executor);
    let media_pool = Arc::clone(&state.media_pool);

    media_pool
        .run_blocking_with_permits(permits, move || -> Result<DecodedMediaBundle> {
            let (images, img_hashes, image_token_counts) = if image_sources.is_empty() {
                (Vec::new(), Vec::new(), Vec::new())
            } else {
                let refs: Vec<&str> = image_sources.iter().map(String::as_str).collect();
                let (imgs, hashes) = match executor.decode_images_from_sources(&refs, max_images)? {
                    Some(pair) => pair,
                    None => decode_fallback_image_sources(&refs, max_images)?,
                };
                let counts =
                    executor.estimate_image_token_counts(&imgs, DEFAULT_IMAGE_TOKENS_FALLBACK)?;
                (imgs, hashes, counts)
            };

            let (decoded_videos, video_frame_token_counts) = if video_specs.is_empty() {
                (Vec::new(), Vec::new())
            } else {
                let first_ov = (video_specs[0].1, video_specs[0].2);
                let uniform_overrides = video_specs
                    .iter()
                    .all(|(_, f, m)| (*f, *m) == first_ov);
                let vids = if uniform_overrides {
                    let sources: Vec<VideoInputSource> =
                        video_specs.into_iter().map(|(s, _, _)| s).collect();
                    executor.decode_videos_from_sources(&sources, first_ov.0, first_ov.1)?
                } else {
                    let mut acc = Vec::with_capacity(video_specs.len());
                    for (src, v_fps, v_mf) in video_specs {
                        let mut one = executor.decode_videos_from_sources(
                            std::slice::from_ref(&src),
                            v_fps,
                            v_mf,
                        )?;
                        if let Some(v) = one.pop() {
                            acc.push(v);
                        }
                    }
                    acc
                };
                let frame_counts = executor.estimate_video_frame_token_counts(&vids)?;
                (vids, frame_counts)
            };

            let mut media = Vec::with_capacity(order.len());
            let mut mm_block_hashes = Vec::new();
            let mut vid_slots: Vec<Option<sm75_core::step::DecodedVideo>> =
                decoded_videos.into_iter().map(Some).collect();

            for slot in order {
                match slot {
                    OrderSlot::Image(i) => {
                        if let Some(img) = images.get(i) {
                            media.push(MediaInput::Image(img.clone()));
                        }
                        if let Some(&h) = img_hashes.get(i) {
                            mm_block_hashes.push(h);
                        }
                    }
                    OrderSlot::Video(v) => {
                        if let Some(vid) = vid_slots.get_mut(v).and_then(Option::take) {
                            let slice_count = video_frame_token_counts
                                .get(v)
                                .map(|s| s.len())
                                .unwrap_or(0)
                                .max(1);
                            for slice_idx in 0..slice_count {
                                mm_block_hashes
                                    .push(derive_video_slice_hash(&vid.content_hash, slice_idx));
                            }
                            media.push(MediaInput::Video(vid));
                        }
                    }
                }
            }

            Ok(DecodedMediaBundle {
                images,
                media,
                mm_block_hashes,
                image_token_counts,
                video_frame_token_counts,
            })
        })
        .await
}

fn extract_video_payload(
    payload: &VideoPayload,
    outer_fps: Option<f32>,
    outer_max_frames: Option<u32>,
) -> Result<(VideoInputSource, Option<f32>, Option<u32>)> {
    match payload {
        VideoPayload::Frames(list) => Ok((
            VideoInputSource::FrameList(list.clone()),
            outer_fps,
            outer_max_frames,
        )),
        VideoPayload::Url(u) => {
            let trimmed = u.trim();
            if trimmed.is_empty() {
                return Err(Sm75Error::InvalidConfig("empty video URL".to_string()));
            }
            Ok((
                VideoInputSource::DataUrlOrPath(trimmed.to_string()),
                outer_fps,
                outer_max_frames,
            ))
        }
        VideoPayload::Object {
            url,
            frames,
            fps,
            max_frames,
        } => {
            let eff_fps = outer_fps.or(*fps);
            let eff_mf = outer_max_frames.or(*max_frames);
            if let Some(f) = frames {
                Ok((VideoInputSource::FrameList(f.clone()), eff_fps, eff_mf))
            } else if let Some(u) = url.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
                Ok((
                    VideoInputSource::DataUrlOrPath(u.to_string()),
                    eff_fps,
                    eff_mf,
                ))
            } else {
                Err(Sm75Error::InvalidConfig(
                    "video object must specify non-empty 'url' or 'frames'".to_string(),
                ))
            }
        }
    }
}

fn extract_video_url_part(
    video_url: &VideoUrl,
    outer_fps: Option<f32>,
    outer_max_frames: Option<u32>,
) -> Result<(VideoInputSource, Option<f32>, Option<u32>)> {
    let trimmed = video_url.url().trim();
    if trimmed.is_empty() {
        return Err(Sm75Error::InvalidConfig("empty video_url".to_string()));
    }
    Ok((
        VideoInputSource::DataUrlOrPath(trimmed.to_string()),
        outer_fps.or_else(|| video_url.fps()),
        outer_max_frames.or_else(|| video_url.max_frames()),
    ))
}

pub(super) fn collect_chat_media_items(
    api_msgs: &[ApiChatMessage],
) -> Result<(Vec<CollectedMediaItem>, usize)> {
    let mut items = Vec::new();
    let mut audio_count = 0usize;
    for m in api_msgs {
        if let Some(ApiMessageContent::Parts(arr)) = &m.content {
            for part in arr {
                match part {
                    ApiContentPart::Text { .. } => {}
                    ApiContentPart::ImageUrl { image_url } => {
                        items.push(CollectedMediaItem::Image(image_url.url().to_string()));
                    }
                    ApiContentPart::VideoUrl {
                        video_url,
                        fps,
                        max_frames,
                    } => {
                        let (source, eff_fps, eff_mf) =
                            extract_video_url_part(video_url, *fps, *max_frames)?;
                        items.push(CollectedMediaItem::Video {
                            source,
                            fps: eff_fps,
                            max_frames: eff_mf,
                        });
                    }
                    ApiContentPart::Video {
                        video,
                        fps,
                        max_frames,
                    } => {
                        let (source, eff_fps, eff_mf) =
                            extract_video_payload(video, *fps, *max_frames)?;
                        items.push(CollectedMediaItem::Video {
                            source,
                            fps: eff_fps,
                            max_frames: eff_mf,
                        });
                    }
                    ApiContentPart::InputVideo {
                        video_url,
                        video,
                        input_video,
                        url,
                        frames,
                        fps,
                        max_frames,
                    } => {
                        let (source, eff_fps, eff_mf) = if let Some(vu) = video_url {
                            extract_video_url_part(vu, *fps, *max_frames)?
                        } else if let Some(v) = video {
                            extract_video_payload(v, *fps, *max_frames)?
                        } else if let Some(iv) = input_video {
                            extract_video_payload(iv, *fps, *max_frames)?
                        } else if let Some(f) = frames {
                            (VideoInputSource::FrameList(f.clone()), *fps, *max_frames)
                        } else if let Some(u) =
                            url.as_deref().map(str::trim).filter(|s| !s.is_empty())
                        {
                            (
                                VideoInputSource::DataUrlOrPath(u.to_string()),
                                *fps,
                                *max_frames,
                            )
                        } else {
                            return Err(Sm75Error::InvalidConfig(
                                "input_video requires 'video_url', 'video', 'url', or 'frames'"
                                    .to_string(),
                            ));
                        };
                        items.push(CollectedMediaItem::Video {
                            source,
                            fps: eff_fps,
                            max_frames: eff_mf,
                        });
                    }
                    ApiContentPart::InputAudio { .. }
                    | ApiContentPart::AudioUrl { .. }
                    | ApiContentPart::Audio { .. } => {
                        audio_count += 1;
                    }
                }
            }
        }
    }
    Ok((items, audio_count))
}

pub(super) fn build_chat_messages(
    api_msgs: &[ApiChatMessage],
    image_token_counts: &[usize],
    video_frame_token_counts: &[Vec<(f32, usize)>],
    default_image_tokens: usize,
) -> Vec<ChatMessage> {
    let mut out_msgs = Vec::with_capacity(api_msgs.len());
    let mut img_idx = 0usize;
    let mut vid_idx = 0usize;

    for m in api_msgs {
        let mut parts = Vec::new();
        if let Some(content) = &m.content {
            match content {
                ApiMessageContent::Text(t) => {
                    parts.push(ContentPart::Text(t.clone()));
                }
                ApiMessageContent::Parts(arr) => {
                    for part in arr {
                        match part {
                            ApiContentPart::Text { text } => {
                                parts.push(ContentPart::Text(text.clone()));
                            }
                            ApiContentPart::ImageUrl { .. } => {
                                let num_visual_tokens = image_token_counts
                                    .get(img_idx)
                                    .copied()
                                    .filter(|&n| n > 0)
                                    .unwrap_or(default_image_tokens);
                                img_idx += 1;
                                parts.push(ContentPart::Image { num_visual_tokens });
                            }
                            ApiContentPart::VideoUrl { .. }
                            | ApiContentPart::Video { .. }
                            | ApiContentPart::InputVideo { .. } => {
                                let frame_tokens = video_frame_token_counts
                                    .get(vid_idx)
                                    .cloned()
                                    .unwrap_or_default();
                                vid_idx += 1;
                                parts.push(ContentPart::Video { frame_tokens });
                            }
                            ApiContentPart::InputAudio { .. }
                            | ApiContentPart::AudioUrl { .. }
                            | ApiContentPart::Audio { .. } => {
                                parts.push(ContentPart::Audio {
                                    num_audio_tokens: 1,
                                });
                            }
                        }
                    }
                }
            }
        }

        let tool_calls = m
            .tool_calls
            .as_ref()
            .map(|list| {
                list.iter()
                    .map(|tc| {
                        let args = serde_json::from_str::<serde_json::Value>(&tc.function.arguments)
                            .unwrap_or_else(|_| serde_json::json!({}));
                        ChatToolCall {
                            id: Some(tc.id.clone()),
                            name: tc.function.name.clone(),
                            arguments: args,
                        }
                    })
                    .collect()
            })
            .unwrap_or_default();

        out_msgs.push(ChatMessage {
            role: m.role.clone(),
            content: parts,
            reasoning_content: m.reasoning_content.clone(),
            tool_calls,
            tool_call_id: m.tool_call_id.clone(),
            name: m.name.clone(),
        });
    }

    out_msgs
}
