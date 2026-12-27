//! Pure-Rust + SM75-AOT Multi-Image (up to 128 images) Vision ViT Pipeline (`sm75-vision`).
//!
//! - `decode`: Pure-Rust JPEG / PNG / WebP, `data:image/<fmt>;base64,...`, and local path /
//!   `file://` decoding, configurable per-prompt enforcement (up to `MAX_VISION_IMAGES = 128`),
//!   and deterministic SHA-256 `content_hash` computation exposed for OpenAI API ingestion and
//!   Radix prefix cache keys.
//! - `preprocess`: Exact Qwen4 / Qwen3.8 dynamic resolution `smart_resize`, `CatmullRom` bicubic
//!   resizing, `[0.5, 0.5, 0.5]` / CLIP normalization, `preprocessor_config.json` override support,
//!   temporal duplication, and `2x2` spatial-merge patchify.
//! - `mrope`: Exact 3D Interleaved-MRoPE `(T, H, W)` position IDs + decode delta continuation for
//!   mixed text + image prompts, 3D Interleaved-MRoPE CPU reference, and 2D ViT RoPE `(cos, sin)`
//!   frequency tables (`head_dim = 72`).
//! - `vit`: `Qwen3VisionTransformer` implementing `sm75_core::VisionEncoder` with real SM75 GPU
//!   AOT execution (`sm75_vit_layernorm_fp16`, `sm75_vit_bias_act_fp16`,
//!   `sm75_vit_pos_embed_bilinear_fp16`, `sm75_vit_rope_2d_fp16`, `sm75_vit_deepstack_inject_fp16`),
//!   exact real-weight FP16 CPU reference execution, and deterministic lightweight CPU/mock fallback.

pub mod decode;
pub mod embed_cache;
pub mod mrope;
pub mod muse_vit;
pub mod preprocess;
pub mod video_decode;
pub mod vit;

pub use decode::{
    compute_decoded_image_hash, compute_image_content_hash, compute_images_mm_block_hashes,
    decode_image_bytes, decode_image_bytes_batch, decode_image_bytes_batch_with_limit,
    decode_image_data_url, decode_image_data_urls, decode_image_data_urls_with_limit,
    decode_image_file, decode_image_sources, decode_image_sources_with_limit,
    decode_image_url_or_path, decode_images, decode_images_with_limit, format_content_hash_hex,
    from_rgb_bytes, validate_image_count, ImageInput, MAX_IMAGE_FILE_BYTES, MAX_VISION_IMAGES,
};
pub use embed_cache::{
    compute_geom_digest_from_bytes, compute_qwen_geom_digest, compute_qwen_video_geom_digest,
    mm_disk_cache_dir, parse_image_embed_cache_bytes_env, parse_image_embed_cache_mb,
    CachedVisionOutput, VisionCacheStats, VisionDiskCacheStats, VisionEmbedCache, VisionEmbedKey,
    DEFAULT_IMAGE_EMBED_CACHE_MB, DISK_CACHE_SUBDIR, ENV_IMAGE_EMBED_CACHE_MB,
    VISION_EMBED_DISK_HEADER_BYTES, VISION_EMBED_DISK_MAGIC, VISION_EMBED_DISK_VERSION,
};
pub use mrope::{
    apply_interleaved_mrope_3d_f32, apply_vit_rope_2d_f32, build_mrope_3d_positions,
    build_mrope_3d_positions_multi, build_mrope_3d_positions_with_delta,
    build_mrope_3d_positions_with_delta_multi, build_mrope_cos_sin_cache,
    build_vision_only_mrope_3d_positions, build_vit_rope_2d_cos_sin, compute_mrope_position_delta,
    flatten_mrope_3d_positions, mrope_decode_position, mrope_interleaved_axis,
    DEFAULT_IMAGE_PAD_TOKEN_ID, DEFAULT_LLM_ROPE_THETA, DEFAULT_QWEN3VL_MROPE_SECTION,
    DEFAULT_QWEN4_MROPE_SECTION, DEFAULT_VIDEO_PAD_TOKEN_ID, DEFAULT_VISION_END_TOKEN_ID,
    DEFAULT_VISION_START_TOKEN_ID, DEFAULT_VIT_ROPE_THETA,
};
pub use preprocess::{
    estimate_decoded_image_tokens, estimate_muse_image_tokens, estimate_video_frame_tokens,
    preprocess_image, preprocess_muse_image, preprocess_video_frames, smart_resize,
    PreprocessConfig, PreprocessedImage, PreprocessedVideoSlice, VideoPreprocessConfig,
    MAX_ASPECT_RATIO, MUSE_DEFAULT_MAX_PIXELS, MUSE_DEFAULT_MIN_PIXELS, MUSE_IMAGE_MEAN,
    MUSE_IMAGE_STD, MUSE_MAX_IMAGE_TOKENS, MUSE_MERGE_SIZE, MUSE_PATCH_SIZE, MUSE_PATCH_WIDTH,
    MUSE_SMART_RESIZE_FACTOR, MUSE_TEMPORAL_PATCH_SIZE, QWEN25_SMART_RESIZE_FACTOR,
    QWEN3_IMAGE_MEAN, QWEN3_IMAGE_STD, QWEN4_DEFAULT_MAX_PIXELS, QWEN4_DEFAULT_MIN_PIXELS,
    QWEN4_SMART_RESIZE_FACTOR, QWEN4_VIDEO_DEFAULT_MAX_PIXELS,
    QWEN4_VIDEO_DEFAULT_MAX_TOKENS_PER_FRAME, QWEN4_VIDEO_DEFAULT_MIN_PIXELS,
    QWEN_CLIP_IMAGE_MEAN, QWEN_CLIP_IMAGE_STD, QWEN_IMAGE_MEAN, QWEN_IMAGE_STD,
};
pub use video_decode::{
    compute_effective_fps, compute_scaled_video_dims, compute_video_content_hash,
    decode_video_source, validate_video_count, VideoDecodeConfig, VideoInputSource,
    DEFAULT_MAX_VIDEO_FILE_BYTES, DEFAULT_VIDEO_DECODE_TIMEOUT_SECS, MAX_VIDEO_SCALED_LONG_SIDE,
    MAX_VIDEO_SCALED_SHORT_SIDE,
};
pub use muse_vit::{
    bf16_to_f32, build_muse_ij_pos_embeds, build_muse_rope_2d_cos_sin, build_muse_window_layout,
    compute_muse_geom_digest, compute_muse_model_tag, compute_muse_weights_fingerprint,
    dequantize_mxfp8_matrix, dequantize_mxfp8_row, dequantize_nvfp4_matrix, dequantize_nvfp4_row,
    e8m0_to_f32, f32_to_bf16_rne, fold_2x2_channel_first_f32, fp4_e2m1_to_f32, fp8_e4m3fn_to_f32,
    muse_bidirectional_attention_f32, muse_bidirectional_attention_qkv_f32,
    muse_ij_pos_embed_interpolate_row, parse_muse_vision_mode, parse_muse_vision_mode_env,
    MuseDenseWeight, MuseMxfp8Weight, MuseNvfp4Weight, MuseVisionConfig, MuseVisionHostWeights,
    MuseVisionLayerWeights, MuseVisionMode, MuseVisionTransformer, MuseVisionWeightKeys,
    MuseWindowLayout, MuseWindowSpan, E2M1_LUT, MUSE_IMAGE_TOKEN_ID, MUSE_VIDEO_TOKEN_ID,
    MUSE_VISION_ADAPTER_HIDDEN_SIZE, MUSE_VISION_ADAPTER_IN_DIM, MUSE_VISION_HEAD_DIM,
    MUSE_VISION_HIDDEN_SIZE, MUSE_VISION_INTERMEDIATE_SIZE, MUSE_VISION_NORM_EPS,
    MUSE_VISION_NUM_HEADS, MUSE_VISION_NUM_LAYERS, MUSE_VISION_OUT_HIDDEN_SIZE,
    MUSE_VISION_POS_EMB_SIDE, MUSE_VISION_ROPE_THETA,
};
pub use vit::{
    compute_fast_weights_fingerprint, compute_host_weights_fingerprint, compute_qwen_model_tag,
    effective_vit_arena_bytes, f16_to_f32, f32_to_f16, gelu_exact_f32, gelu_tanh_f32,
    load_video_preprocess_config, parse_vision_geometry_from_config_json,
    parse_vision_residency_mode, parse_vision_residency_mode_env, spawn_preencode_media,
    spawn_preencode_vision, spawn_preencode_vision_sources, vit_bias_act_cpu_f16,
    vit_deepstack_inject_cpu_f16, vit_layernorm_cpu_f16, vit_layernorm_inplace_cpu_f16,
    vit_pos_embed_bilinear_cpu_f16, vit_rope_2d_cpu_f16, EphemeralScopeGuard,
    Qwen3VisionTransformer, QwenVisionHolder, VisionGpuWeights, VisionHostWeights,
    VisionLayerHostWeights, VisionLayerWeights, VisionMergerHostWeights, VisionMergerWeights,
    VisionPreencodeHandle, VisionResidencyMode, VisionWeightKeys,
    DEEPSTACK_HIGH_RES_VIT_ARENA_BYTES, DEFAULT_POS_TABLE_GRID, DEFAULT_VIT_ARENA_BYTES,
    DEFAULT_VIT_NORM_EPS, VIT_ACT_GELU_EXACT, VIT_ACT_GELU_TANH, VIT_ACT_IDENTITY,
};

#[cfg(test)]
mod tests {
    use super::*;
    use base64::engine::general_purpose::STANDARD;
    use base64::Engine as _;
    use image::{DynamicImage, ImageFormat, Rgb, RgbImage};
    use sm75_core::{DecodedImage, Sm75Error, VisionEncoder, VisionGeometry};
    use sm75_cuda::{CudaRuntime, DEFAULT_MOCK_T10_MEM_BYTES};
    use std::io::Cursor;

    fn make_synthetic_rgb(width: u32, height: u32, seed: u8) -> RgbImage {
        let mut img = RgbImage::new(width, height);
        for y in 0..height {
            for x in 0..width {
                let r = seed.wrapping_add((x.wrapping_mul(7) & 0xff) as u8);
                let g = seed
                    .wrapping_mul(3)
                    .wrapping_add((y.wrapping_mul(11) & 0xff) as u8);
                let b = ((x ^ y) & 0xff) as u8 ^ seed;
                img.put_pixel(x, y, Rgb([r, g, b]));
            }
        }
        img
    }

    fn encode_in_memory(img: &RgbImage, format: ImageFormat) -> Vec<u8> {
        let mut cursor = Cursor::new(Vec::new());
        DynamicImage::ImageRgb8(img.clone())
            .write_to(&mut cursor, format)
            .expect("in-memory image encoding must succeed");
        cursor.into_inner()
    }

    fn make_det_f16_vec(len: usize, scale: f32, offset: f32, seed: usize) -> Vec<u16> {
        (0..len)
            .map(|i| {
                let x = (((i.wrapping_mul(17).wrapping_add(seed * 31)) % 29) as f32 - 14.0) / 14.0;
                f32_to_f16(x * scale + offset)
            })
            .collect()
    }

    fn make_compact_host_weights(
        geom: &VisionGeometry,
        table_grid: u32,
        seed_base: usize,
        with_biases: bool,
    ) -> VisionHostWeights {
        let hidden = geom.hidden_size as usize;
        let inter = geom.intermediate_size as usize;
        let out_hidden = geom.out_hidden_size as usize;
        let merge = geom.spatial_merge_size as usize;
        let merged_dim = merge * merge * hidden;
        let patch_dim = PreprocessConfig::from_geometry(geom).patch_dim();

        let opt_vec = |len: usize, scale: f32, off: f32, seed: usize| -> Option<Vec<u16>> {
            if with_biases {
                Some(make_det_f16_vec(len, scale, off, seed))
            } else {
                None
            }
        };

        let mut layers = Vec::with_capacity(geom.depth as usize);
        for l in 0..(geom.depth as usize) {
            let s = seed_base + l * 100;
            layers.push(VisionLayerHostWeights {
                norm1_weight: make_det_f16_vec(hidden, 0.15, 1.0, s + 1),
                norm1_bias: opt_vec(hidden, 0.12, 0.03, s + 2),
                qkv_weight: make_det_f16_vec(3 * hidden * hidden, 0.12, 0.0, s + 3),
                qkv_bias: opt_vec(3 * hidden, 0.15, -0.02, s + 4),
                proj_weight: make_det_f16_vec(hidden * hidden, 0.10, 0.0, s + 5),
                proj_bias: opt_vec(hidden, 0.10, 0.01, s + 6),
                norm2_weight: make_det_f16_vec(hidden, 0.15, 1.0, s + 7),
                norm2_bias: opt_vec(hidden, 0.12, -0.02, s + 8),
                mlp_fc1_weight: make_det_f16_vec(inter * hidden, 0.12, 0.0, s + 9),
                mlp_fc1_bias: opt_vec(inter, 0.20, 0.05, s + 10),
                mlp_fc2_weight: make_det_f16_vec(hidden * inter, 0.10, 0.0, s + 11),
                mlp_fc2_bias: opt_vec(hidden, 0.10, -0.01, s + 12),
            });
        }

        let merger = VisionMergerHostWeights {
            use_postshuffle_norm: false,
            norm_weight: make_det_f16_vec(hidden, 0.15, 1.0, seed_base + 700),
            norm_bias: opt_vec(hidden, 0.10, 0.02, seed_base + 701),
            fc1_weight: make_det_f16_vec(merged_dim * merged_dim, 0.08, 0.0, seed_base + 702),
            fc1_bias: opt_vec(merged_dim, 0.15, 0.03, seed_base + 703),
            fc2_weight: make_det_f16_vec(out_hidden * merged_dim, 0.08, 0.0, seed_base + 704),
            fc2_bias: opt_vec(out_hidden, 0.10, -0.02, seed_base + 705),
        };

        let mut deepstack_mergers = Vec::with_capacity(geom.deepstack_visual_indexes.len());
        for (tap_k, &layer_idx) in geom.deepstack_visual_indexes.iter().enumerate() {
            let ts = seed_base + 900 + tap_k * 50;
            deepstack_mergers.push((
                layer_idx,
                VisionMergerHostWeights {
                    use_postshuffle_norm: true,
                    norm_weight: make_det_f16_vec(merged_dim, 0.15, 1.0, ts + 1),
                    norm_bias: opt_vec(merged_dim, 0.10, 0.04, ts + 2),
                    fc1_weight: make_det_f16_vec(merged_dim * merged_dim, 0.08, 0.0, ts + 3),
                    fc1_bias: opt_vec(merged_dim, 0.15, -0.03, ts + 4),
                    fc2_weight: make_det_f16_vec(out_hidden * merged_dim, 0.08, 0.0, ts + 5),
                    fc2_bias: opt_vec(out_hidden, 0.10, 0.02, ts + 6),
                },
            ));
        }

        VisionHostWeights {
            patch_embed_weight: make_det_f16_vec(hidden * patch_dim, 0.04, 0.0, seed_base + 1),
            patch_embed_bias: opt_vec(hidden, 0.10, 0.02, seed_base + 2),
            pos_table: make_det_f16_vec(
                (table_grid as usize) * (table_grid as usize) * hidden,
                0.08,
                0.0,
                seed_base + 3,
            ),
            table_grid_h: table_grid,
            table_grid_w: table_grid,
            layers,
            merger,
            deepstack_mergers,
        }
    }

    #[test]
    fn decode_png_jpeg_and_base64_data_urls_up_to_128_and_reject_129() {
        assert_eq!(MAX_VISION_IMAGES, 128);
        let rgb_a = make_synthetic_rgb(64, 64, 17);
        let rgb_b = make_synthetic_rgb(96, 64, 91);

        let png_bytes = encode_in_memory(&rgb_a, ImageFormat::Png);
        let jpg_bytes = encode_in_memory(&rgb_b, ImageFormat::Jpeg);

        // Single PNG raw bytes decode
        let dec_png = decode_image_bytes(&png_bytes).unwrap();
        assert_eq!((dec_png.width, dec_png.height), (64, 64));
        assert_eq!(dec_png.rgb_bytes.len(), 64 * 64 * 3);
        assert_eq!(dec_png.rgb_bytes, rgb_a.as_raw().as_slice());

        // Single JPEG raw bytes decode
        let dec_jpg = decode_image_bytes(&jpg_bytes).unwrap();
        assert_eq!((dec_jpg.width, dec_jpg.height), (96, 64));
        assert_eq!(dec_jpg.rgb_bytes.len(), 96 * 64 * 3);

        // Base64 data URLs (PNG and JPEG)
        let png_url = format!("data:image/png;base64,{}", STANDARD.encode(&png_bytes));
        let jpg_url = format!("data:image/jpeg;base64,{}", STANDARD.encode(&jpg_bytes));

        let dec_png_url = decode_image_data_url(&png_url).unwrap();
        assert_eq!(dec_png_url.content_hash, dec_png.content_hash);
        assert_eq!(dec_png_url.rgb_bytes, dec_png.rgb_bytes);

        let dec_jpg_url = decode_image_data_url(&jpg_url).unwrap();
        assert_eq!(dec_jpg_url.content_hash, dec_jpg.content_hash);

        // 1 image batch via ImageInput
        let one = decode_images(&[ImageInput::DataUrl(&png_url)]).unwrap();
        assert_eq!(one.len(), 1);

        // 8 images mixed PNG/JPEG raw bytes and data URLs
        let eight_inputs = [
            ImageInput::Bytes(&png_bytes),
            ImageInput::Bytes(&jpg_bytes),
            ImageInput::DataUrl(&png_url),
            ImageInput::DataUrl(&jpg_url),
            ImageInput::Bytes(&png_bytes),
            ImageInput::DataUrl(&png_url),
            ImageInput::Bytes(&jpg_bytes),
            ImageInput::DataUrl(&jpg_url),
        ];
        let eight = decode_images_with_limit(&eight_inputs, 8).unwrap();
        assert_eq!(eight.len(), 8);
        assert_eq!(eight[0].content_hash, eight[2].content_hash);
        assert_eq!(eight[1].content_hash, eight[3].content_hash);
        assert_ne!(eight[0].content_hash, eight[1].content_hash);

        // Custom limit 8 rejects 9, while default decode_images accepts 64 and 128
        let nine_inputs = vec![ImageInput::Bytes(&png_bytes); 9];
        assert!(matches!(
            decode_images_with_limit(&nine_inputs, 8),
            Err(Sm75Error::Vision(_))
        ));
        assert_eq!(decode_images(&nine_inputs).unwrap().len(), 9);

        let inputs_64: Vec<ImageInput<'_>> = (0..64)
            .map(|i| {
                if i % 2 == 0 {
                    ImageInput::Bytes(&png_bytes)
                } else {
                    ImageInput::DataUrl(&jpg_url)
                }
            })
            .collect();
        assert_eq!(decode_images(&inputs_64).unwrap().len(), 64);

        let inputs_128 = vec![ImageInput::Bytes(&png_bytes); 128];
        assert_eq!(
            decode_images(&inputs_128).unwrap().len(),
            MAX_VISION_IMAGES as usize
        );

        // 129 images MUST be rejected with Sm75Error::Vision
        let inputs_129 = vec![ImageInput::Bytes(&png_bytes); 129];
        let err = decode_images(&inputs_129).unwrap_err();
        assert!(matches!(err, Sm75Error::Vision(_)));

        // Invalid data URL scheme rejected
        assert!(matches!(
            decode_image_data_url("https://example.com/a.png"),
            Err(Sm75Error::Vision(_))
        ));
    }

    #[test]
    fn decode_local_file_file_url_sources_and_sha256_radix_hashes() {
        let rgb = make_synthetic_rgb(64, 64, 42);
        let png_bytes = encode_in_memory(&rgb, ImageFormat::Png);
        let data_url = format!("data:image/png;base64,{}", STANDARD.encode(&png_bytes));

        let tmp_path = std::env::temp_dir().join(format!(
            "sm75_vision_test_{}_img.png",
            std::process::id()
        ));
        std::fs::write(&tmp_path, &png_bytes).expect("write temp test png");

        let dec_bytes = decode_image_bytes(&png_bytes).unwrap();
        let dec_file = decode_image_file(&tmp_path).unwrap();
        let path_str = tmp_path.to_string_lossy().to_string();
        let dec_path = decode_image_url_or_path(&path_str).unwrap();

        let file_url = if path_str.starts_with('/') {
            format!("file://{path_str}")
        } else {
            format!("file:///{}", path_str.replace('\\', "/"))
        };
        let dec_file_url = decode_image_url_or_path(&file_url).unwrap();

        assert_eq!(dec_file.content_hash, dec_bytes.content_hash);
        assert_eq!(dec_path.content_hash, dec_bytes.content_hash);
        assert_eq!(dec_file_url.content_hash, dec_bytes.content_hash);

        let hex = format_content_hash_hex(&dec_file.content_hash);
        assert_eq!(hex.len(), 64);
        assert!(hex.bytes().all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase()));

        // Remote HTTP/HTTPS URLs are strictly rejected
        assert!(matches!(
            decode_image_url_or_path("https://example.com/photo.png"),
            Err(Sm75Error::Vision(_))
        ));
        assert!(matches!(
            decode_image_url_or_path("http://127.0.0.1/photo.png"),
            Err(Sm75Error::Vision(_))
        ));

        // 8-image mixed sources (data URL + local path + file:// URL + ImageInput::FilePath)
        let eight_sources = [
            data_url.as_str(),
            path_str.as_str(),
            file_url.as_str(),
            data_url.as_str(),
            path_str.as_str(),
            file_url.as_str(),
            data_url.as_str(),
            path_str.as_str(),
        ];
        let decoded_eight = decode_image_sources(&eight_sources).unwrap();
        assert_eq!(decoded_eight.len(), 8);
        let hashes = compute_images_mm_block_hashes(&decoded_eight).unwrap();
        assert_eq!(hashes.len(), 8);
        for h in &hashes {
            assert_eq!(*h, dec_bytes.content_hash);
        }

        // 9 sources rejected only when caller limits to 8; 16/64/128 accepted; 129 rejected
        let nine_sources = [
            data_url.as_str(),
            path_str.as_str(),
            file_url.as_str(),
            data_url.as_str(),
            path_str.as_str(),
            file_url.as_str(),
            data_url.as_str(),
            path_str.as_str(),
            file_url.as_str(),
        ];
        assert!(matches!(
            decode_image_sources_with_limit(&nine_sources, 8),
            Err(Sm75Error::Vision(_))
        ));
        assert_eq!(decode_image_sources(&nine_sources).unwrap().len(), 9);

        let sources_128 = vec![data_url.as_str(); 128];
        let decoded_128 = decode_image_sources(&sources_128).unwrap();
        assert_eq!(decoded_128.len(), 128);
        assert_eq!(compute_images_mm_block_hashes(&decoded_128).unwrap().len(), 128);

        let sources_129 = vec![data_url.as_str(); 129];
        assert!(matches!(
            decode_image_sources(&sources_129),
            Err(Sm75Error::Vision(_))
        ));

        // ImageInput::FilePath works cleanly
        let via_input = decode_images(&[ImageInput::FilePath(tmp_path.as_path())]).unwrap();
        assert_eq!(via_input.len(), 1);
        assert_eq!(via_input[0].content_hash, dec_bytes.content_hash);

        // Tampered rgb_bytes vs stored content_hash is recomputed cleanly by compute_decoded_image_hash
        let mut mutated = dec_file.clone();
        mutated.rgb_bytes[0] ^= 0xff;
        let recomputed = compute_decoded_image_hash(&mutated).unwrap();
        assert_ne!(recomputed, dec_bytes.content_hash);

        let _ = std::fs::remove_file(&tmp_path);
    }

    #[test]
    fn smart_resize_divisibility_budget_clamping_and_aspect_guard() {
        // Standard Qwen4/Qwen3.8 factor = 32 (patch=16, merge=2)
        let (h, w) = smart_resize(100, 150, 32, 4096, 1_048_576).unwrap();
        assert_eq!((h, w), (96, 160));
        assert_eq!(h % 32, 0);
        assert_eq!(w % 32, 0);

        // Min-pixel upscaling clamp
        let (h_min, w_min) = smart_resize(24, 24, 32, 16_384, 1_048_576).unwrap();
        assert_eq!(h_min % 32, 0);
        assert_eq!(w_min % 32, 0);
        assert!((h_min as u64) * (w_min as u64) >= 16_384);
        assert_eq!((h_min, w_min), (128, 128));

        // Max-pixel downscaling clamp
        let (h_max, w_max) = smart_resize(2048, 1024, 32, 4096, 262_144).unwrap();
        assert_eq!(h_max % 32, 0);
        assert_eq!(w_max % 32, 0);
        assert!((h_max as u64) * (w_max as u64) <= 262_144);
        assert!(h_max > w_max);

        // Configurable factor = 28 (Qwen2.5-VL compatibility)
        let (h28, w28) = smart_resize(224, 310, 28, 3136, 802_816).unwrap();
        assert_eq!(h28 % 28, 0);
        assert_eq!(w28 % 28, 0);

        // Extreme aspect ratio (> 200) MUST fail with Sm75Error::Vision
        let extreme = smart_resize(2010, 10, 32, 4096, 1_048_576);
        assert!(matches!(extreme, Err(Sm75Error::Vision(_))));

        // Boundary aspect ratio (== 200) succeeds
        let ok_boundary = smart_resize(2000, 10, 32, 4096, 1_048_576);
        assert!(ok_boundary.is_ok());
        let (hb, wb) = ok_boundary.unwrap();
        assert_eq!(hb % 32, 0);
        assert_eq!(wb % 32, 0);

        // Zero dimensions rejected
        assert!(matches!(
            smart_resize(0, 64, 32, 4096, 1_048_576),
            Err(Sm75Error::Vision(_))
        ));
    }

    #[test]
    fn preprocess_qwen3_qwen4_norm_preprocessor_json_and_token_estimator() {
        // Qwen4 / Qwen3.8 (patch_size=16) defaults to [0.5, 0.5, 0.5] normalization
        let cfg = PreprocessConfig::qwen4_default();
        assert_eq!(cfg.mean, QWEN3_IMAGE_MEAN);
        assert_eq!(cfg.std, QWEN3_IMAGE_STD);
        assert_eq!(cfg.factor(), 32);
        assert_eq!(cfg.patch_dim(), 3 * 2 * 16 * 16);

        // Legacy Qwen2.5-VL (patch_size=14) retains CLIP normalization defaults
        let mut legacy_geom = VisionGeometry::qwen_default(2048);
        legacy_geom.patch_size = 14;
        let legacy_cfg = PreprocessConfig::from_geometry(&legacy_geom);
        assert_eq!(legacy_cfg.mean, QWEN_CLIP_IMAGE_MEAN);
        assert_eq!(legacy_cfg.std, QWEN_CLIP_IMAGE_STD);

        // preprocessor_config.json overrides (both nested size and explicit mean/std)
        let pp_json = r#"{
            "image_mean": [0.5, 0.5, 0.5],
            "image_std": [0.5, 0.5, 0.5],
            "patch_size": 16,
            "merge_size": 2,
            "temporal_patch_size": 2,
            "size": {
                "shortest_edge": 4096,
                "longest_edge": 262144
            }
        }"#;
        let parsed = PreprocessConfig::qwen4_default().with_preprocessor_json_str(pp_json);
        assert_eq!(parsed.min_pixels, 4096);
        assert_eq!(parsed.max_pixels, 262_144);
        assert_eq!(parsed.mean, [0.5, 0.5, 0.5]);
        assert_eq!(parsed.std, [0.5, 0.5, 0.5]);

        // Constant-color 64x64 image -> exact [0.5, 0.5, 0.5] normalized values:
        // R=255 -> +1.0, G=0 -> -1.0, B=255 -> +1.0
        let mut rgb = Vec::with_capacity(64 * 64 * 3);
        for _ in 0..(64 * 64) {
            rgb.extend_from_slice(&[255u8, 0u8, 255u8]);
        }
        let img = from_rgb_bytes(64, 64, rgb).unwrap();
        let (est_grid, est_tokens) = parsed.estimate_image_tokens(img.height, img.width).unwrap();
        let pre = preprocess_image(&img, &parsed).unwrap();
        assert_eq!(pre.grid_thw, est_grid);
        assert_eq!(pre.num_merged_tokens, est_tokens);
        assert_eq!(pre.grid_thw, [1, 4, 4]);
        assert_eq!(pre.num_merged_tokens, 4);

        // Inside each patch of 1536 values: c=0 -> 0..512 (+1.0), c=1 -> 512..1024 (-1.0), c=2 -> 1024..1536 (+1.0)
        for p in 0..pre.num_patches() {
            let patch = &pre.patches_f32[p * 1536..(p + 1) * 1536];
            assert!((patch[0] - 1.0).abs() < 1e-5);
            assert!((patch[512] + 1.0).abs() < 1e-5);
            assert!((patch[1024] - 1.0).abs() < 1e-5);
        }

        // DecodedImage token estimation helper matches preprocess_image exactly
        let (dec_grid, dec_tokens) = estimate_decoded_image_tokens(&img, &parsed).unwrap();
        assert_eq!(dec_grid, [1, 4, 4]);
        assert_eq!(dec_tokens, 4);
    }

    #[test]
    fn mrope_3d_positions_mixed_text_and_two_images_and_vit_rope_2d() {
        let vs = DEFAULT_VISION_START_TOKEN_ID;
        let ve = DEFAULT_VISION_END_TOKEN_ID;
        let pad = DEFAULT_IMAGE_PAD_TOKEN_ID;

        // Image 0: grid_thw=[1, 4, 4] -> merged (1, 2, 2) = 4 tokens, span=2
        // Image 1: grid_thw=[1, 4, 6] -> merged (1, 2, 3) = 6 tokens, span=3
        let token_ids = vec![
            10, 11, vs, pad, pad, pad, pad, ve, 12, vs, pad, pad, pad, pad, pad, pad, ve, 13,
        ];
        let grid_thw = vec![[1, 4, 4], [1, 4, 6]];

        let pos = build_mrope_3d_positions(&token_ids, pad, vs, &grid_thw, 2).unwrap();
        assert_eq!(
            pos[0],
            vec![0, 1, 2, 3, 3, 3, 3, 5, 6, 7, 8, 8, 8, 8, 8, 8, 11, 12]
        );
        assert_eq!(
            pos[1],
            vec![0, 1, 2, 3, 3, 4, 4, 5, 6, 7, 8, 8, 8, 9, 9, 9, 11, 12]
        );
        assert_eq!(
            pos[2],
            vec![0, 1, 2, 3, 4, 3, 4, 5, 6, 7, 8, 9, 10, 8, 9, 10, 11, 12]
        );
        assert_eq!(compute_mrope_position_delta(&pos), 13 - 18);

        // 2D ViT RoPE frequency table for head_dim=72 (Qwen4/Qwen3.8)
        let cos_sin = build_vit_rope_2d_cos_sin(&grid_thw, 2, 72, DEFAULT_VIT_ROPE_THETA).unwrap();
        let total_patches = 16 + 24;
        assert_eq!(cos_sin.len(), total_patches * 72);
        // Patch 0 has (r=0, c=0) => cos=1, sin=0 for all 36 pairs
        for j in 0..36 {
            assert!((cos_sin[j * 2] - 1.0).abs() < 1e-6);
            assert!(cos_sin[j * 2 + 1].abs() < 1e-6);
        }
        // Patch 3 of Image 0 (spatial-merge 2x2 block (0,0), intra (1,1) => r=1, c=1):
        // Check exact inv_freq[j] = 10000^(-2*j/36) for row (0..18) and col (18..36)
        let p3 = &cos_sin[3 * 72..4 * 72];
        for j in 0..18 {
            let freq = 1.0f64 / DEFAULT_VIT_ROPE_THETA.powf((2 * j) as f64 / 36.0);
            assert!((p3[j * 2] - (freq.cos() as f32)).abs() < 1e-5);
            assert!((p3[j * 2 + 1] - (freq.sin() as f32)).abs() < 1e-5);
            assert!((p3[(18 + j) * 2] - (freq.cos() as f32)).abs() < 1e-5);
            assert!((p3[(18 + j) * 2 + 1] - (freq.sin() as f32)).abs() < 1e-5);
        }
        // Every (cos, sin) pair lies on the unit circle
        for p in 0..total_patches {
            for j in 0..36 {
                let c = cos_sin[p * 72 + j * 2];
                let s = cos_sin[p * 72 + j * 2 + 1];
                assert!((c * c + s * s - 1.0).abs() < 1e-5);
            }
        }
    }

    #[test]
    fn interleaved_mrope_3d_decode_continuation_and_partial_rotary_apply() {
        let vs = DEFAULT_VISION_START_TOKEN_ID;
        let ve = DEFAULT_VISION_END_TOKEN_ID;
        let pad = DEFAULT_IMAGE_PAD_TOKEN_ID;
        let token_ids = vec![
            10, 11, vs, pad, pad, pad, pad, ve, 12, vs, pad, pad, pad, pad, pad, pad, ve, 13,
        ];
        let grid_thw = vec![[1, 4, 4], [1, 4, 6]];

        let (pos, delta) =
            build_mrope_3d_positions_with_delta(&token_ids, pad, vs, &grid_thw, 2).unwrap();
        assert_eq!(delta, -5);
        // Seamless autoregressive decode continuation after prompt length 18 (last text pos = 12)
        assert_eq!(mrope_decode_position(18, delta), [13, 13, 13]);
        assert_eq!(mrope_decode_position(19, delta), [14, 14, 14]);
        assert_eq!(mrope_decode_position(25, delta), [20, 20, 20]);

        let flat = flatten_mrope_3d_positions(&pos).unwrap();
        assert_eq!(flat.len(), 3 * token_ids.len());
        assert_eq!(&flat[..18], pos[0].as_slice());
        assert_eq!(&flat[18..36], pos[1].as_slice());
        assert_eq!(&flat[36..54], pos[2].as_slice());

        // Axis interleaving for Qwen4 [11, 11, 10] (32 pairs = rotary_dim 64)
        let qwen4_axes: Vec<usize> = (0..32)
            .map(|p| mrope_interleaved_axis(p, DEFAULT_QWEN4_MROPE_SECTION))
            .collect();
        assert_eq!(qwen4_axes.iter().filter(|&&a| a == 0).count(), 11);
        assert_eq!(qwen4_axes.iter().filter(|&&a| a == 1).count(), 11);
        assert_eq!(qwen4_axes.iter().filter(|&&a| a == 2).count(), 10);
        assert_eq!(&qwen4_axes[..6], &[0, 1, 2, 0, 1, 2]);
        assert_eq!(qwen4_axes[30], 0);
        assert_eq!(qwen4_axes[31], 1);

        // Axis interleaving for Qwen3-VL [24, 20, 20] (64 pairs = rotary_dim 128)
        let qwen3_axes: Vec<usize> = (0..64)
            .map(|p| mrope_interleaved_axis(p, DEFAULT_QWEN3VL_MROPE_SECTION))
            .collect();
        assert_eq!(qwen3_axes.iter().filter(|&&a| a == 0).count(), 24);
        assert_eq!(qwen3_axes.iter().filter(|&&a| a == 1).count(), 20);
        assert_eq!(qwen3_axes.iter().filter(|&&a| a == 2).count(), 20);
        assert_eq!(&qwen3_axes[60..64], &[0, 0, 0, 0]);

        // Partial 3D Interleaved-MRoPE apply: head_dim=256, rotary_dim=64 (dims 64..256 untouched)
        let cos_sin_cache =
            build_mrope_cos_sin_cache(64, 64, DEFAULT_LLM_ROPE_THETA).unwrap();
        let num_tokens = 2usize;
        let num_heads = 2usize;
        let head_dim = 256usize;
        let mrope_2tok = [vec![3, 13], vec![4, 13], vec![7, 13]];
        let orig: Vec<f32> = (0..(num_tokens * num_heads * head_dim))
            .map(|i| ((i % 19) as f32 - 9.0) * 0.125)
            .collect();
        let mut rotated = orig.clone();
        apply_interleaved_mrope_3d_f32(
            &mut rotated,
            &mrope_2tok,
            &cos_sin_cache,
            num_heads,
            head_dim,
            64,
            DEFAULT_QWEN4_MROPE_SECTION,
        )
        .unwrap();

        for t in 0..num_tokens {
            for h in 0..num_heads {
                let base = (t * num_heads + h) * head_dim;
                // Unrotated tail [64..256] MUST be bit-for-bit identical
                assert_eq!(&rotated[base + 64..base + head_dim], &orig[base + 64..base + head_dim]);
                // Rotary slice [0..64] MUST rotate and preserve L2 norm
                assert_ne!(&rotated[base..base + 64], &orig[base..base + 64]);
                let n0: f32 = orig[base..base + 64].iter().map(|v| v * v).sum();
                let n1: f32 = rotated[base..base + 64].iter().map(|v| v * v).sum();
                assert!((n0 - n1).abs() < 1e-4);
            }
        }
    }

    #[test]
    fn config_json_parsing_qwen4_2048_and_qwen38_5120_and_weight_keys() {
        let qwen4_cfg = r#"{
            "architectures": ["Qwen3_5MoeForConditionalGeneration"],
            "text_config": { "hidden_size": 2048, "num_hidden_layers": 40 },
            "vision_config": {
                "depth": 27,
                "hidden_size": 1152,
                "hidden_act": "gelu_pytorch_tanh",
                "in_channels": 3,
                "intermediate_size": 4304,
                "num_heads": 16,
                "num_position_embeddings": 2304,
                "out_hidden_size": 2048,
                "patch_size": 16,
                "spatial_merge_size": 2,
                "temporal_patch_size": 2,
                "deepstack_visual_indexes": []
            }
        }"#;
        let vit4 = Qwen3VisionTransformer::from_config_json(qwen4_cfg).unwrap();
        assert_eq!(vit4.geometry().depth, 27);
        assert_eq!(vit4.geometry().hidden_size, 1152);
        assert_eq!(vit4.geometry().intermediate_size, 4304);
        assert_eq!(vit4.geometry().num_heads, 16);
        assert_eq!(vit4.geometry().head_dim(), 72);
        assert_eq!(vit4.geometry().out_hidden_size, 2048);
        assert_eq!(vit4.pos_table_grid(), (48, 48));
        assert!(vit4.geometry().deepstack_visual_indexes.is_empty());

        let qwen38_cfg = r#"{
            "text_config": { "hidden_size": 5120 },
            "vision_config": {
                "depth": 27,
                "hidden_size": 1152,
                "intermediate_size": 4304,
                "num_heads": 16,
                "num_position_embeddings": 2304,
                "out_hidden_size": 5120,
                "patch_size": 16,
                "spatial_merge_size": 2,
                "temporal_patch_size": 2,
                "deepstack_visual_indexes": []
            }
        }"#;
        let vit38 = Qwen3VisionTransformer::from_config_json(qwen38_cfg).unwrap();
        assert_eq!(vit38.geometry().out_hidden_size, 5120);
        assert_eq!(vit38.pos_table_grid(), (48, 48));
        assert!(vit38.geometry().deepstack_visual_indexes.is_empty());

        // Verify Qwen3.8 (out=5120) encodes with DeepStack OFF cleanly
        let png = encode_in_memory(&make_synthetic_rgb(64, 64, 7), ImageFormat::Png);
        let img = decode_image_bytes(&png).unwrap();
        let batch38 = vit38.encode_images(&[img]).unwrap();
        assert_eq!(batch38.tokens_per_image, vec![4]);
        assert_eq!(batch38.patch_embeds_f16.len(), 4 * 5120);
        assert!(batch38.deepstack_embeds.is_empty());

        // Verify canonical safetensors model.visual.* key generation (DeepStack OFF vs ON)
        let keys = VisionWeightKeys::qwen_default();
        assert_eq!(keys.patch_embed_proj_weight(), "model.visual.patch_embed.proj.weight");
        assert_eq!(keys.patch_embed_proj_bias(), "model.visual.patch_embed.proj.bias");
        assert_eq!(keys.pos_embed_weight(), "model.visual.pos_embed.weight");
        assert_eq!(keys.block_attn_qkv_bias(26), "model.visual.blocks.26.attn.qkv.bias");
        assert_eq!(keys.merger_fc2_weight(), "model.visual.merger.linear_fc2.weight");
        assert_eq!(
            keys.deepstack_merger_norm_weight(1),
            "model.visual.deepstack_merger_list.1.norm.weight"
        );
        // 3 root + 27 * 12 block + 6 merger = 333 keys when DeepStack is []
        assert_eq!(keys.all_required_keys(vit4.geometry()).len(), 333);

        let ds_cfg = r#"{
            "vision_config": {
                "depth": 27,
                "hidden_size": 1152,
                "intermediate_size": 4304,
                "num_heads": 16,
                "num_position_embeddings": 2304,
                "out_hidden_size": 2048,
                "deepstack_visual_indexes": [8, 16, 24]
            }
        }"#;
        let (ds_geom, gh, gw) = parse_vision_geometry_from_config_json(ds_cfg).unwrap();
        assert_eq!((gh, gw), (48, 48));
        assert_eq!(ds_geom.deepstack_visual_indexes, vec![8, 16, 24]);
        // 333 + 3 * 6 = 351 keys when 3 DeepStack taps enabled
        assert_eq!(keys.all_required_keys(&ds_geom).len(), 351);
    }

    #[test]
    fn qwen3_vit_encodes_8_images_with_deepstack_and_deterministic_hashes() {
        let mut geom = VisionGeometry::qwen_default(2048);
        geom.deepstack_visual_indexes = vec![8, 16, 24];
        assert_eq!(geom.depth, 27);
        assert_eq!(geom.hidden_size, 1152);
        assert_eq!(geom.num_heads, 16);
        assert_eq!(geom.head_dim(), 72);

        let vit = Qwen3VisionTransformer::new(geom).unwrap();
        assert_eq!(vit.max_images_per_prompt(), MAX_VISION_IMAGES);

        // 8 images with mixed resolutions: 64x64 -> [1,4,4] (4 tokens), 64x96 -> [1,4,6] (6 tokens)
        let mut images = Vec::with_capacity(8);
        for i in 0..8u8 {
            let (w, h) = if i % 2 == 0 { (64, 64) } else { (96, 64) };
            let rgb = make_synthetic_rgb(w, h, i.wrapping_mul(29).wrapping_add(5));
            let png = encode_in_memory(&rgb, ImageFormat::Png);
            images.push(decode_image_bytes(&png).unwrap());
        }

        let batch = vit.encode_images(&images).unwrap();
        assert_eq!(batch.num_images, 8);
        assert_eq!(
            batch.grid_thw,
            vec![
                [1, 4, 4],
                [1, 4, 6],
                [1, 4, 4],
                [1, 4, 6],
                [1, 4, 4],
                [1, 4, 6],
                [1, 4, 4],
                [1, 4, 6],
            ]
        );
        assert_eq!(batch.tokens_per_image, vec![4, 6, 4, 6, 4, 6, 4, 6]);
        let total_tokens: usize = batch.tokens_per_image.iter().map(|&n| n as usize).sum();
        assert_eq!(total_tokens, 40);

        assert_eq!(batch.patch_embeds_f16.len(), total_tokens * 2048);
        assert!(batch.patch_embeds_f16.iter().any(|&bits| bits != 0));
        assert!(batch
            .patch_embeds_f16
            .iter()
            .all(|&bits| f16_to_f32(bits).is_finite()));

        // DeepStack layer taps at [8, 16, 24]
        assert_eq!(batch.deepstack_embeds.len(), 3);
        let tapped_layers: Vec<u32> = batch.deepstack_embeds.iter().map(|(l, _)| *l).collect();
        assert_eq!(tapped_layers, vec![8, 16, 24]);
        for (_, tap) in &batch.deepstack_embeds {
            assert_eq!(tap.len(), total_tokens * 2048);
            assert!(tap.iter().any(|&bits| bits != 0));
            assert!(tap.iter().all(|&bits| f16_to_f32(bits).is_finite()));
        }

        // MRoPE positions length matches total merged visual tokens
        assert_eq!(batch.mrope_pos_ids[0].len(), total_tokens);
        assert_eq!(batch.mrope_pos_ids[1].len(), total_tokens);
        assert_eq!(batch.mrope_pos_ids[2].len(), total_tokens);

        // Deterministic mm_block_hashes: identical image -> identical hash; modified pixel -> different hash
        assert_eq!(batch.mm_block_hashes.len(), 8);
        let batch_repeat = vit.encode_images(&images[..1]).unwrap();
        assert_eq!(batch_repeat.mm_block_hashes[0], batch.mm_block_hashes[0]);
        assert_eq!(
            &batch_repeat.patch_embeds_f16[..],
            &batch.patch_embeds_f16[..4 * 2048]
        );

        let mut modified = images[0].clone();
        modified.rgb_bytes[0] ^= 0xff;
        let batch_modified = vit.encode_images(&[modified]).unwrap();
        assert_ne!(batch_modified.mm_block_hashes[0], batch.mm_block_hashes[0]);
        assert_ne!(
            &batch_modified.patch_embeds_f16[..],
            &batch_repeat.patch_embeds_f16[..]
        );

        // Custom limit 8 rejects 9; default 128 accepts 16 and 64 and rejects 129
        let mut nine = images.clone();
        nine.push(images[0].clone());
        let vit_lim8 = Qwen3VisionTransformer::new(vit.geometry().clone())
            .unwrap()
            .with_max_images(8)
            .unwrap();
        assert!(matches!(vit_lim8.encode_images(&nine), Err(Sm75Error::Vision(_))));
        assert!(Qwen3VisionTransformer::new(vit.geometry().clone())
            .unwrap()
            .with_max_images(129)
            .is_err());

        let images_16: Vec<DecodedImage> = (0..16).map(|i| images[i % 8].clone()).collect();
        let batch_16 = vit.encode_images(&images_16).unwrap();
        assert_eq!(batch_16.num_images, 16);
        assert_eq!(batch_16.tokens_per_image.len(), 16);
        assert_eq!(batch_16.mm_block_hashes.len(), 16);

        let images_64: Vec<DecodedImage> = (0..64).map(|i| images[i % 8].clone()).collect();
        let batch_64 = vit.encode_images(&images_64).unwrap();
        assert_eq!(batch_64.num_images, 64);
        assert_eq!(batch_64.tokens_per_image.len(), 64);
        assert_eq!(batch_64.mm_block_hashes.len(), 64);
        assert_eq!(batch_64.patch_embeds_f16.len(), 8 * total_tokens * 2048);
        assert_eq!(batch_64.mrope_pos_ids[0].len(), 8 * total_tokens);

        let images_129: Vec<DecodedImage> = (0..129).map(|i| images[i % 8].clone()).collect();
        assert!(matches!(
            vit.encode_images(&images_129),
            Err(Sm75Error::Vision(_))
        ));

        // Verify Muse with_max_images accepts 1..=128 and rejects 0 / 129
        let muse_128 = MuseVisionTransformer::muse_glimmer_default(MuseVisionMode::Ephemeral)
            .unwrap()
            .with_max_images(128)
            .unwrap();
        assert_eq!(muse_128.max_images_per_prompt(), 128);
        assert!(MuseVisionTransformer::muse_glimmer_default(MuseVisionMode::Ephemeral)
            .unwrap()
            .with_max_images(0)
            .is_err());
        assert!(MuseVisionTransformer::muse_glimmer_default(MuseVisionMode::Ephemeral)
            .unwrap()
            .with_max_images(129)
            .is_err());

        // Verify Qwen3.8 3-tap DeepStack ephemeral arena cap auto-bumps 128 MiB -> 192 MiB
        assert_eq!(DEFAULT_VIT_ARENA_BYTES, 128 * 1024 * 1024);
        assert_eq!(DEEPSTACK_HIGH_RES_VIT_ARENA_BYTES, 192 * 1024 * 1024);
        let qwen4_geom = VisionGeometry::qwen_default(2048);
        assert_eq!(
            effective_vit_arena_bytes(&qwen4_geom, DEFAULT_VIT_ARENA_BYTES),
            DEFAULT_VIT_ARENA_BYTES
        );
        let mut qwen38_3tap = VisionGeometry::qwen_default(5120);
        qwen38_3tap.deepstack_visual_indexes = vec![8, 16, 24];
        assert_eq!(
            effective_vit_arena_bytes(&qwen38_3tap, DEFAULT_VIT_ARENA_BYTES),
            DEEPSTACK_HIGH_RES_VIT_ARENA_BYTES
        );
        assert_eq!(
            effective_vit_arena_bytes(&qwen38_3tap, 256 * 1024 * 1024),
            256 * 1024 * 1024
        );
        let mut qwen38_2tap = VisionGeometry::qwen_default(5120);
        qwen38_2tap.deepstack_visual_indexes = vec![8, 16];
        assert_eq!(
            effective_vit_arena_bytes(&qwen38_2tap, DEFAULT_VIT_ARENA_BYTES),
            DEFAULT_VIT_ARENA_BYTES
        );
    }

    #[test]
    fn cpu_f16_kernel_parity_helpers_bilinear_rope_and_deepstack_masked() {
        // FP16 round-trip exactness for key IEEE values
        for &v in &[0.0f32, -0.0, 1.0, -2.5, 0.000061035156, 65504.0] {
            let h = f32_to_f16(v);
            let back = f16_to_f32(h);
            assert!((back - v).abs() <= 1e-3, "v={v}, h={h:#x}, back={back}");
        }

        // Bilinear pos embed corner check on spatial-merge ordered [1, 2, 2] grid
        let hidden = 8usize;
        let mut pos_table = vec![0u16; 2 * 2 * hidden];
        for r in 0..2 {
            for c in 0..2 {
                let val = (r * 10 + c + 1) as f32;
                for d in 0..hidden {
                    pos_table[(r * 2 + c) * hidden + d] = f32_to_f16(val);
                }
            }
        }
        let patch_in = vec![f32_to_f16(1.0); 4 * hidden];
        let mut out = vec![0u16; 4 * hidden];
        vit_pos_embed_bilinear_cpu_f16(&patch_in, &pos_table, &[[1, 2, 2]], &mut out, hidden, 2, 2, 2)
            .unwrap();
        // Spatial merge order for [1, 2, 2], merge=2 -> (0,0), (0,1), (1,0), (1,1)
        assert!((f16_to_f32(out[0]) - 2.0).abs() < 1e-3);
        assert!((f16_to_f32(out[hidden]) - 3.0).abs() < 1e-3);
        assert!((f16_to_f32(out[2 * hidden]) - 12.0).abs() < 1e-3);
        assert!((f16_to_f32(out[3 * hidden]) - 13.0).abs() < 1e-3);

        // Bilinear 48x48 endpoint alignment on [1, 4, 6] grid:
        // Last patch (bh=1, bw=2, mh=1, mw=1 => r=3, c=5) must hit exact table corner (47, 47)
        let mut table48 = vec![f32_to_f16(0.0); 48 * 48 * hidden];
        for r in 0..48 {
            for c in 0..48 {
                let v = (r as f32) * 0.25 + (c as f32) * 0.125;
                for d in 0..hidden {
                    table48[(r * 48 + c) * hidden + d] = f32_to_f16(v);
                }
            }
        }
        let zeros24 = vec![f32_to_f16(0.0); 24 * hidden];
        let mut out24 = vec![0u16; 24 * hidden];
        vit_pos_embed_bilinear_cpu_f16(&zeros24, &table48, &[[1, 4, 6]], &mut out24, hidden, 48, 48, 2)
            .unwrap();
        // Patch 0 => (r=0, c=0) => table(0,0) = 0.0
        assert!(f16_to_f32(out24[0]).abs() < 1e-3);
        // Patch 23 => (r=3, c=5) => table(47,47) = 47*0.25 + 47*0.125 = 17.625
        assert!((f16_to_f32(out24[23 * hidden]) - 17.625).abs() < 2e-2);

        // 2D RoPE FP16 rotates non-origin patch (r=1, c=1) and preserves per-head L2 norm
        let cs = build_vit_rope_2d_cos_sin(&[[1, 2, 2]], 2, 72, DEFAULT_VIT_ROPE_THETA).unwrap();
        let mut q = vec![f32_to_f16(0.5); 4 * 16 * 72];
        let mut k = vec![f32_to_f16(-0.25); 4 * 16 * 72];
        let p3_start = 3 * 16 * 72;
        let q_p3_before = q[p3_start..p3_start + 72].to_vec();
        let norm_before: f32 = q_p3_before.iter().map(|&b| f16_to_f32(b).powi(2)).sum();
        vit_rope_2d_cpu_f16(Some(&mut q), Some(&mut k), &cs, 4, 16, 72).unwrap();
        let q_p3_after = &q[p3_start..p3_start + 72];
        assert_ne!(q_p3_after, q_p3_before.as_slice());
        let norm_after: f32 = q_p3_after.iter().map(|&b| f16_to_f32(b).powi(2)).sum();
        assert!((norm_before - norm_after).abs() < 1e-2);

        // DeepStack inject skips negative HC-SP masked indices (-1) cleanly
        let mut hidden_seq = vec![f32_to_f16(2.0); 4 * hidden];
        let visual = vec![f32_to_f16(3.5); 3 * hidden];
        let indices = [1i32, -1, 3];
        vit_deepstack_inject_cpu_f16(&mut hidden_seq, &visual, &indices, hidden).unwrap();
        assert!((f16_to_f32(hidden_seq[0]) - 2.0).abs() < 1e-3);
        assert!((f16_to_f32(hidden_seq[hidden]) - 5.5).abs() < 1e-3);
        assert!((f16_to_f32(hidden_seq[2 * hidden]) - 2.0).abs() < 1e-3);
        assert!((f16_to_f32(hidden_seq[3 * hidden]) - 5.5).abs() < 1e-3);
    }

    #[test]
    fn cpu_f16_layernorm_and_bias_act_parity_and_gelu_formulas() {
        // Shifted input [10, 12, 14, 16] proves mean-centering (LayerNorm) vs uncentered RMSNorm:
        // mean = 13, centered = [-3, -1, +1, +3], var = 5, std = sqrt(5) ~= 2.236068
        let x: Vec<u16> = [10.0f32, 12.0, 14.0, 16.0]
            .into_iter()
            .map(f32_to_f16)
            .collect();
        let w: Vec<u16> = [2.0f32, 1.0, 0.5, 1.5]
            .into_iter()
            .map(f32_to_f16)
            .collect();
        let b: Vec<u16> = [0.25f32, -0.5, 1.0, 0.0]
            .into_iter()
            .map(f32_to_f16)
            .collect();
        let mut out = vec![0u16; 4];
        vit_layernorm_cpu_f16(&x, Some(&w), Some(&b), &mut out, 1, 4, 1e-6).unwrap();

        let rstd = (5.0f32 + 1e-6).sqrt().recip();
        let expected = [
            -3.0 * rstd * 2.0 + 0.25,
            -1.0 * rstd * 1.0 - 0.5,
            1.0 * rstd * 0.5 + 1.0,
            3.0 * rstd * 1.5,
        ];
        for i in 0..4 {
            assert!(
                (f16_to_f32(out[i]) - expected[i]).abs() < 2e-3,
                "lane {i}: got {}, expected {}",
                f16_to_f32(out[i]),
                expected[i]
            );
        }

        // In-place LayerNorm produces bit-exact output
        let mut inplace = x.clone();
        vit_layernorm_inplace_cpu_f16(&mut inplace, Some(&w), Some(&b), 1, 4, 1e-6).unwrap();
        assert_eq!(inplace, out);

        // Unweighted LayerNorm (None weight/bias) has zero mean and unit variance
        let mut unit_out = vec![0u16; 4];
        vit_layernorm_cpu_f16(&x, None, None, &mut unit_out, 1, 4, 1e-6).unwrap();
        let mean_u: f32 = unit_out.iter().map(|&v| f16_to_f32(v)).sum::<f32>() / 4.0;
        assert!(mean_u.abs() < 2e-3);

        // GELU tanh vs exact spot values
        assert!(gelu_tanh_f32(0.0).abs() < 1e-6);
        assert!(gelu_exact_f32(0.0).abs() < 1e-6);
        assert!((gelu_tanh_f32(1.0) - 0.841192).abs() < 1e-4);
        assert!((gelu_exact_f32(1.0) - 0.8413447).abs() < 1e-4);
        assert!((gelu_exact_f32(-1.0) - (-0.15865525)).abs() < 1e-4);

        // vit_bias_act_cpu_f16 modes 0 / 1 / 2 with bias & null bias
        let vals = [-1.5f32, -0.5, 0.5, 1.5];
        let bias = [0.25f32, -0.25, 0.5, -0.5];
        let bias_f16: Vec<u16> = bias.iter().copied().map(f32_to_f16).collect();
        for &mode in &[VIT_ACT_IDENTITY, VIT_ACT_GELU_TANH, VIT_ACT_GELU_EXACT] {
            let mut buf: Vec<u16> = vals.iter().copied().map(f32_to_f16).collect();
            vit_bias_act_cpu_f16(&mut buf, Some(&bias_f16), 1, 4, mode).unwrap();
            for i in 0..4 {
                let s = vals[i] + bias[i];
                let want = match mode {
                    VIT_ACT_GELU_TANH => gelu_tanh_f32(s),
                    VIT_ACT_GELU_EXACT => gelu_exact_f32(s),
                    _ => s,
                };
                assert!((f16_to_f32(buf[i]) - want).abs() < 2e-3);
            }
        }
        // Null bias with GELU exact still applies activation
        let mut no_bias: Vec<u16> = vals.iter().copied().map(f32_to_f16).collect();
        vit_bias_act_cpu_f16(&mut no_bias, None, 1, 4, VIT_ACT_GELU_EXACT).unwrap();
        for i in 0..4 {
            assert!((f16_to_f32(no_bias[i]) - gelu_exact_f32(vals[i])).abs() < 2e-3);
        }
    }

    #[test]
    fn real_weight_vit_cpu_forward_biases_layernorm_cu_seqlens_and_deepstack() {
        let mut geom_off = VisionGeometry {
            depth: 2,
            hidden_size: 16,
            intermediate_size: 32,
            num_heads: 2,
            out_hidden_size: 24,
            patch_size: 16,
            spatial_merge_size: 2,
            temporal_patch_size: 2,
            deepstack_visual_indexes: Vec::new(),
            video_token_id: None,
            video_min_pixels: 4096,
            video_max_pixels: 25_165_824,
        };
        let hw_off = make_compact_host_weights(&geom_off, 4, 11, true);

        // Verify VisionGpuWeights::upload_from_host + validate on MockCpu CudaRuntime
        let mock_rt = CudaRuntime::new_mock(1, DEFAULT_MOCK_T10_MEM_BYTES);
        let gpu_weights = VisionGpuWeights::upload_from_host(&mock_rt, &geom_off, &hw_off).unwrap();
        let patch_dim = PreprocessConfig::from_geometry(&geom_off).patch_dim();
        gpu_weights.validate(&geom_off, patch_dim).unwrap();

        let vit_off = Qwen3VisionTransformer::new(geom_off.clone())
            .unwrap()
            .with_host_weights(hw_off.clone())
            .unwrap();
        assert!(vit_off.has_host_weights());

        let img_a = decode_image_bytes(&encode_in_memory(
            &make_synthetic_rgb(64, 64, 19),
            ImageFormat::Png,
        ))
        .unwrap();
        let img_b = decode_image_bytes(&encode_in_memory(
            &make_synthetic_rgb(64, 64, 107),
            ImageFormat::Png,
        ))
        .unwrap();
        let img_b_alt = decode_image_bytes(&encode_in_memory(
            &make_synthetic_rgb(64, 64, 211),
            ImageFormat::Png,
        ))
        .unwrap();

        let batch_ab = vit_off.encode_images(&[img_a.clone(), img_b.clone()]).unwrap();
        assert_eq!(batch_ab.num_images, 2);
        assert_eq!(batch_ab.tokens_per_image, vec![4, 4]);
        assert_eq!(batch_ab.patch_embeds_f16.len(), 8 * 24);
        assert!(batch_ab.deepstack_embeds.is_empty());
        assert!(batch_ab
            .patch_embeds_f16
            .iter()
            .all(|&b| f16_to_f32(b).is_finite()));

        // Multi-image cu_seqlens attention isolation: changing image 1 MUST leave image 0 bit-exact!
        let batch_ab_alt = vit_off
            .encode_images(&[img_a.clone(), img_b_alt.clone()])
            .unwrap();
        assert_eq!(
            &batch_ab.patch_embeds_f16[..4 * 24],
            &batch_ab_alt.patch_embeds_f16[..4 * 24]
        );
        assert_ne!(
            &batch_ab.patch_embeds_f16[4 * 24..],
            &batch_ab_alt.patch_embeds_f16[4 * 24..]
        );

        // Bias wiring check: removing biases must change output measurably
        let hw_no_bias = make_compact_host_weights(&geom_off, 4, 11, false);
        let vit_no_bias = Qwen3VisionTransformer::new(geom_off.clone())
            .unwrap()
            .with_host_weights(hw_no_bias)
            .unwrap();
        let batch_no_bias = vit_no_bias.encode_images(&[img_a.clone()]).unwrap();
        assert_ne!(
            batch_no_bias.patch_embeds_f16.as_slice(),
            &batch_ab.patch_embeds_f16[..4 * 24]
        );

        // DeepStack ON ([0, 1]) with post-shuffle LayerNorm (norm_dim=64) vs main merger (norm_dim=16)
        geom_off.deepstack_visual_indexes = vec![0, 1];
        let hw_on = make_compact_host_weights(&geom_off, 4, 11, true);
        let gpu_weights_on =
            VisionGpuWeights::upload_from_host(&mock_rt, &geom_off, &hw_on).unwrap();
        gpu_weights_on.validate(&geom_off, patch_dim).unwrap();

        let vit_on = Qwen3VisionTransformer::new(geom_off.clone())
            .unwrap()
            .with_host_weights(hw_on)
            .unwrap();
        let batch_ds = vit_on.encode_images(&[img_a.clone(), img_b]).unwrap();
        assert_eq!(batch_ds.deepstack_embeds.len(), 2);
        assert_eq!(batch_ds.deepstack_embeds[0].0, 0);
        assert_eq!(batch_ds.deepstack_embeds[1].0, 1);
        assert_eq!(batch_ds.deepstack_embeds[0].1.len(), 8 * 24);
        assert_eq!(batch_ds.deepstack_embeds[1].1.len(), 8 * 24);
        assert_ne!(batch_ds.deepstack_embeds[0].1, batch_ds.deepstack_embeds[1].1);
        assert_ne!(batch_ds.deepstack_embeds[1].1, batch_ds.patch_embeds_f16);
        for (_, tap) in &batch_ds.deepstack_embeds {
            assert!(tap.iter().all(|&b| f16_to_f32(b).is_finite()));
        }

        // Verify encode_images_with_prompt_and_delta works end-to-end
        let vs = DEFAULT_VISION_START_TOKEN_ID;
        let ve = DEFAULT_VISION_END_TOKEN_ID;
        let pad = DEFAULT_IMAGE_PAD_TOKEN_ID;
        let prompt_ids = vec![100, vs, pad, pad, pad, pad, ve, 200];
        let (prompt_batch, delta) = vit_on
            .encode_images_with_prompt_and_delta(&[img_a], &prompt_ids, pad, vs)
            .unwrap();
        assert_eq!(prompt_batch.mrope_pos_ids[0].len(), prompt_ids.len());
        assert_eq!(prompt_batch.mrope_position_delta, delta);
        assert_eq!(mrope_decode_position(prompt_ids.len(), delta), [6, 6, 6]);
    }

    #[test]
    fn mrope_3d_positions_with_delta_multi_mixed_image_and_video_pads() {
        let vs = DEFAULT_VISION_START_TOKEN_ID;
        let ve = DEFAULT_VISION_END_TOKEN_ID;
        let ipad = DEFAULT_IMAGE_PAD_TOKEN_ID;
        let vpad = DEFAULT_VIDEO_PAD_TOKEN_ID;

        // Prompt: [text, vs, image_pad*4, ve, ts_tok, vs, video_pad*6, ve, ts_tok, vs, video_pad*6, ve, text]
        let token_ids = vec![
            10, vs, ipad, ipad, ipad, ipad, ve, 20, vs, vpad, vpad, vpad, vpad, vpad, vpad, ve, 21,
            vs, vpad, vpad, vpad, vpad, vpad, vpad, ve, 30,
        ];
        let grid_thw = vec![[1, 4, 4], [1, 4, 6], [1, 4, 6]];

        let (pos, delta) = build_mrope_3d_positions_with_delta_multi(
            &token_ids,
            &[ipad, vpad],
            vs,
            &grid_thw,
            2,
        )
        .unwrap();
        assert_eq!(pos[0].len(), token_ids.len());
        assert_eq!(pos[1].len(), token_ids.len());
        assert_eq!(pos[2].len(), token_ids.len());
        // text(0), vs(1), img[2..6] -> base 2+2=4, ve(4), ts(5), vs(6), vid0[9..15] -> base 7+3=10,
        // ve(10), ts(11), vs(12), vid1[18..24] -> base 13+3=16, ve(16), text(17) => max_pos = 17.
        assert_eq!(pos[0][0], 0);
        assert_eq!(pos[0][2..6], [2, 2, 2, 2]);
        assert_eq!(pos[1][2..6], [2, 2, 3, 3]);
        assert_eq!(pos[2][2..6], [2, 3, 2, 3]);
        assert_eq!(pos[0][9..15], [7, 7, 7, 7, 7, 7]);
        assert_eq!(pos[1][9..15], [7, 7, 7, 8, 8, 8]);
        assert_eq!(pos[2][9..15], [7, 8, 9, 7, 8, 9]);
        assert_eq!(pos[0][25], 17);
        assert_eq!(delta, 18 - 26);
        assert_eq!(mrope_decode_position(token_ids.len(), delta), [18, 18, 18]);

        // Reject mixed pad token inside a single span.
        let bad_mixed = vec![10, vs, ipad, vpad, ipad, ipad, ve];
        assert!(build_mrope_3d_positions_with_delta_multi(
            &bad_mixed,
            &[ipad, vpad],
            vs,
            &[[1, 4, 4]],
            2,
        )
        .is_err());

        // Single-pad wrapper delegates identically.
        let img_only = vec![10, vs, ipad, ipad, ipad, ipad, ve];
        let a = build_mrope_3d_positions_with_delta(&img_only, ipad, vs, &[[1, 4, 4]], 2).unwrap();
        let b =
            build_mrope_3d_positions_with_delta_multi(&img_only, &[ipad], vs, &[[1, 4, 4]], 2)
                .unwrap();
        assert_eq!(a, b);
    }
}
