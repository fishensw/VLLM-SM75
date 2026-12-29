    use super::*;

    #[test]
    fn missing_deepstack_merger_weights_returns_invalid_config_error() {
        let geom = VisionGeometry {
            depth: 2,
            hidden_size: 16,
            intermediate_size: 32,
            num_heads: 2,
            out_hidden_size: 24,
            patch_size: 16,
            spatial_merge_size: 2,
            temporal_patch_size: 2,
            deepstack_visual_indexes: vec![1],
            video_token_id: None,
            video_min_pixels: 4096,
            video_max_pixels: 25_165_824,
        };
        let hidden = geom.hidden_size as usize;
        let inter = geom.intermediate_size as usize;
        let out_hidden = geom.out_hidden_size as usize;
        let merged_dim = 4 * hidden;
        let patch_dim = PreprocessConfig::from_geometry(&geom).patch_dim();

        let make_layer = || VisionLayerHostWeights {
            norm1_weight: vec![f32_to_f16(1.0); hidden],
            norm1_bias: None,
            qkv_weight: vec![0u16; 3 * hidden * hidden],
            qkv_bias: None,
            proj_weight: vec![0u16; hidden * hidden],
            proj_bias: None,
            norm2_weight: vec![f32_to_f16(1.0); hidden],
            norm2_bias: None,
            mlp_fc1_weight: vec![0u16; inter * hidden],
            mlp_fc1_bias: None,
            mlp_fc2_weight: vec![0u16; hidden * inter],
            mlp_fc2_bias: None,
        };
        let host = VisionHostWeights {
            patch_embed_weight: vec![0u16; hidden * patch_dim],
            patch_embed_bias: None,
            pos_table: vec![0u16; 4 * 4 * hidden],
            table_grid_h: 4,
            table_grid_w: 4,
            layers: vec![make_layer(), make_layer()],
            merger: VisionMergerHostWeights {
                use_postshuffle_norm: false,
                norm_weight: vec![f32_to_f16(1.0); hidden],
                norm_bias: None,
                fc1_weight: vec![0u16; merged_dim * merged_dim],
                fc1_bias: None,
                fc2_weight: vec![0u16; out_hidden * merged_dim],
                fc2_bias: None,
            },
            deepstack_mergers: Vec::new(),
        };

        assert!(matches!(
            host.validate(&geom, patch_dim),
            Err(Sm75Error::InvalidConfig(_))
        ));
        assert!(matches!(
            Qwen3VisionTransformer::new(geom).unwrap().with_host_weights(host),
            Err(Sm75Error::InvalidConfig(_))
        ));
    }

    #[test]
    fn vision_residency_mode_parsing_matches_muse_contract() {
        assert_eq!(parse_vision_residency_mode(None), VisionResidencyMode::Ephemeral);
        assert_eq!(parse_vision_residency_mode(Some("")), VisionResidencyMode::Ephemeral);
        assert_eq!(
            parse_vision_residency_mode(Some("ephemeral")),
            VisionResidencyMode::Ephemeral
        );
        assert_eq!(parse_vision_residency_mode(Some("1")), VisionResidencyMode::Ephemeral);
        assert_eq!(
            parse_vision_residency_mode(Some("resident")),
            VisionResidencyMode::Resident
        );
        assert_eq!(parse_vision_residency_mode(Some("0")), VisionResidencyMode::Disabled);
        assert_eq!(
            parse_vision_residency_mode(Some("false")),
            VisionResidencyMode::Disabled
        );
        assert_eq!(
            parse_vision_residency_mode(Some("disabled")),
            VisionResidencyMode::Disabled
        );
        assert!(VisionResidencyMode::Ephemeral.is_enabled());
        assert!(VisionResidencyMode::Resident.is_enabled());
        assert!(!VisionResidencyMode::Disabled.is_enabled());
        assert_eq!(
            VisionResidencyMode::from_muse_mode(VisionResidencyMode::Ephemeral.to_muse_mode()),
            VisionResidencyMode::Ephemeral
        );
    }

    #[test]
    fn ephemeral_scope_guard_resets_to_zero_on_drop_error_and_panic() {
        let active = AtomicUsize::new(0);
        let peak = AtomicUsize::new(0);

        // Normal scope exit + dynamic byte adjustment.
        {
            let mut g = EphemeralScopeGuard::enter(&active, Some(&peak), 1024);
            assert_eq!(active.load(Ordering::Acquire), 1024);
            assert_eq!(g.tracked_bytes(), 1024);
            g.set_bytes(2048);
            assert_eq!(active.load(Ordering::Acquire), 2048);
            g.set_bytes(512);
            assert_eq!(active.load(Ordering::Acquire), 512);
        }
        assert_eq!(active.load(Ordering::Acquire), 0);
        assert_eq!(peak.load(Ordering::Acquire), 2048);

        // Early error exit.
        let err_res: Result<()> = (|| {
            let _g = EphemeralScopeGuard::enter(&active, Some(&peak), 777);
            assert_eq!(active.load(Ordering::Acquire), 777);
            Err(Sm75Error::Vision("simulated upload failure".to_string()))
        })();
        assert!(err_res.is_err());
        assert_eq!(active.load(Ordering::Acquire), 0);

        // Panic unwind.
        let panic_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _g = EphemeralScopeGuard::enter(&active, Some(&peak), 4096);
            assert_eq!(active.load(Ordering::Acquire), 4096);
            panic!("simulated kernel panic");
        }));
        assert!(panic_res.is_err());
        assert_eq!(active.load(Ordering::Acquire), 0);
        assert_eq!(peak.load(Ordering::Acquire), 4096);
    }

    #[test]
    fn qwen_vision_holder_ephemeral_cache_hit_miss_and_async_preencode() {
        let geom = VisionGeometry {
            depth: 1,
            hidden_size: 16,
            intermediate_size: 32,
            num_heads: 2,
            out_hidden_size: 24,
            patch_size: 16,
            spatial_merge_size: 2,
            temporal_patch_size: 2,
            deepstack_visual_indexes: vec![0],
            video_token_id: None,
            video_min_pixels: 4096,
            video_max_pixels: 25_165_824,
        };
        let hidden = geom.hidden_size as usize;
        let inter = geom.intermediate_size as usize;
        let out_hidden = geom.out_hidden_size as usize;
        let merged_dim = 4 * hidden;
        let patch_dim = PreprocessConfig::from_geometry(&geom).patch_dim();

        let make_vec = |len: usize, bias: f32| -> Vec<u16> {
            (0..len)
                .map(|i| f32_to_f16(((i % 13) as f32 - 6.0) * 0.02 + bias))
                .collect()
        };
        let host = Arc::new(VisionHostWeights {
            patch_embed_weight: make_vec(hidden * patch_dim, 0.0),
            patch_embed_bias: Some(make_vec(hidden, 0.01)),
            pos_table: make_vec(4 * 4 * hidden, 0.0),
            table_grid_h: 4,
            table_grid_w: 4,
            layers: vec![VisionLayerHostWeights {
                norm1_weight: vec![f32_to_f16(1.0); hidden],
                norm1_bias: Some(make_vec(hidden, 0.0)),
                qkv_weight: make_vec(3 * hidden * hidden, 0.0),
                qkv_bias: Some(make_vec(3 * hidden, 0.0)),
                proj_weight: make_vec(hidden * hidden, 0.0),
                proj_bias: Some(make_vec(hidden, 0.0)),
                norm2_weight: vec![f32_to_f16(1.0); hidden],
                norm2_bias: Some(make_vec(hidden, 0.0)),
                mlp_fc1_weight: make_vec(inter * hidden, 0.0),
                mlp_fc1_bias: Some(make_vec(inter, 0.0)),
                mlp_fc2_weight: make_vec(hidden * inter, 0.0),
                mlp_fc2_bias: Some(make_vec(hidden, 0.0)),
            }],
            merger: VisionMergerHostWeights {
                use_postshuffle_norm: false,
                norm_weight: vec![f32_to_f16(1.0); hidden],
                norm_bias: None,
                fc1_weight: make_vec(merged_dim * merged_dim, 0.0),
                fc1_bias: None,
                fc2_weight: make_vec(out_hidden * merged_dim, 0.0),
                fc2_bias: None,
            },
            deepstack_mergers: vec![(
                0,
                VisionMergerHostWeights {
                    use_postshuffle_norm: true,
                    norm_weight: vec![f32_to_f16(1.0); merged_dim],
                    norm_bias: None,
                    fc1_weight: make_vec(merged_dim * merged_dim, 0.01),
                    fc1_bias: None,
                    fc2_weight: make_vec(out_hidden * merged_dim, 0.0),
                    fc2_bias: None,
                },
            )],
        });

        let cache = Arc::new(VisionEmbedCache::new(1024 * 1024));
        let load_calls = Arc::new(AtomicUsize::new(0));
        let load_calls_cb = Arc::clone(&load_calls);
        let geom_cb = geom.clone();
        let host_cb = Arc::clone(&host);
        let holder = QwenVisionHolder::with_lazy_loader(
            VisionResidencyMode::Ephemeral,
            Arc::clone(&cache),
            move |mode| {
                load_calls_cb.fetch_add(1, Ordering::SeqCst);
                Ok(Some(
                    Qwen3VisionTransformer::new(geom_cb.clone())?
                        .with_residency_mode(mode)
                        .with_host_weights_arc(Arc::clone(&host_cb))?,
                ))
            },
        );
        assert!(!holder.is_loaded());
        assert_eq!(holder.resident_gpu_bytes(), 0);
        assert_eq!(holder.active_ephemeral_bytes(), 0);

        let make_img = |seed: u8| -> DecodedImage {
            let mut rgb = Vec::with_capacity(64 * 64 * 3);
            for y in 0..64u8 {
                for x in 0..64u8 {
                    rgb.push(x.wrapping_add(seed));
                    rgb.push(y.wrapping_add(seed.wrapping_mul(3)));
                    rgb.push((x ^ y).wrapping_add(seed));
                }
            }
            crate::decode::from_rgb_bytes(64, 64, rgb).unwrap()
        };
        let img_a = make_img(7);
        let img_b = make_img(41);

        // First call: lazy load once, cache miss.
        let b1 = holder.encode_images(&[img_a.clone()]).unwrap();
        assert_eq!(load_calls.load(Ordering::SeqCst), 1);
        assert_eq!(holder.resident_gpu_bytes(), 0);
        assert_eq!(holder.active_ephemeral_bytes(), 0);
        assert_eq!(holder.cache_stats().misses, 1);
        assert_eq!(holder.cache_stats().hits, 0);
        assert_eq!(b1.deepstack_embeds.len(), 1);

        // Second call: cache hit, bit-exact embeddings + DeepStack tap.
        let b2 = holder.encode_images(&[img_a.clone()]).unwrap();
        assert_eq!(holder.cache_stats().hits, 1);
        assert_eq!(holder.cache_stats().misses, 1);
        assert_eq!(b2.patch_embeds_f16, b1.patch_embeds_f16);
        assert_eq!(b2.deepstack_embeds, b1.deepstack_embeds);

        // Partial miss: img_a hits, img_b misses.
        let b_ab = holder.encode_images(&[img_a.clone(), img_b.clone()]).unwrap();
        assert_eq!(holder.cache_stats().hits, 2);
        assert_eq!(holder.cache_stats().misses, 2);
        assert_eq!(b_ab.num_images, 2);
        assert_eq!(&b_ab.patch_embeds_f16[..4 * out_hidden], b1.patch_embeds_f16.as_slice());

        // Async pre-encode returns bit-exact result (and hits cache cleanly).
        let handle = holder.spawn_preencode_vision(vec![img_a.clone(), img_b]);
        let b_async = handle.wait().unwrap();
        assert_eq!(b_async.patch_embeds_f16, b_ab.patch_embeds_f16);
        assert_eq!(b_async.deepstack_embeds, b_ab.deepstack_embeds);
        assert_eq!(holder.cache_stats().hits, 4);

        // Stale content_hash with mutated pixel MUST miss cache and change output.
        let mut img_a_mut = img_a;
        img_a_mut.rgb_bytes[0] ^= 0xff;
        let b_mut = holder.encode_images(&[img_a_mut]).unwrap();
        assert_eq!(holder.cache_stats().misses, 3);
        assert_ne!(b_mut.patch_embeds_f16, b1.patch_embeds_f16);

        // Disabled mode rejects encode even when cache is warm.
        let disabled = QwenVisionHolder::new(VisionResidencyMode::Disabled, cache);
        assert!(matches!(
            disabled.encode_images(&[]),
            Err(Sm75Error::Vision(_))
        ));
    }

    #[test]
    fn mixed_media_video_pair_cache_temporal_split_and_config_parsing() {
        let cfg_json = r#"{
            "video_token_id": 151656,
            "vision_config": {
                "depth": 2,
                "hidden_size": 16,
                "intermediate_size": 32,
                "num_heads": 2,
                "num_position_embeddings": 16,
                "out_hidden_size": 24,
                "patch_size": 16,
                "spatial_merge_size": 2,
                "temporal_patch_size": 2,
                "video_min_pixels": 4096,
                "video_max_pixels": 12582912,
                "deepstack_visual_indexes": []
            }
        }"#;
        let (geom, gh, gw) = parse_vision_geometry_from_config_json(cfg_json).unwrap();
        assert_eq!((gh, gw), (4, 4));
        assert_eq!(geom.video_token_id, Some(151_656));
        assert_eq!(geom.video_min_pixels, 4096);
        assert_eq!(geom.video_max_pixels, 12_582_912);

        // Optional video_preprocessor_config.json loading from directory.
        let tmp_dir = std::env::temp_dir().join(format!(
            "sm75_vit_vpp_{}",
            std::process::id()
        ));
        let _ = std::fs::create_dir_all(&tmp_dir);
        let default_vpp = load_video_preprocess_config(&tmp_dir, &geom);
        assert_eq!(default_vpp.max_pixels, 12_582_912);
        std::fs::write(
            tmp_dir.join("video_preprocessor_config.json"),
            r#"{"max_tokens_per_frame": 128, "max_pixels": 6291456}"#,
        )
        .unwrap();
        let file_vpp = load_video_preprocess_config(&tmp_dir, &geom);
        assert_eq!(file_vpp.max_tokens_per_frame, 128);
        assert_eq!(file_vpp.max_pixels, 6_291_456);
        let _ = std::fs::remove_dir_all(&tmp_dir);

        let vit = Arc::new(
            Qwen3VisionTransformer::new(geom)
                .unwrap()
                .with_pos_table_grid(4, 4)
                .unwrap(),
        );
        let cache = Arc::new(VisionEmbedCache::new(4 * 1024 * 1024));
        let holder = QwenVisionHolder::from_encoder(Arc::clone(&vit), Arc::clone(&cache));

        let make_frame = |seed: u8| -> DecodedImage {
            let mut rgb = Vec::with_capacity(64 * 64 * 3);
            for y in 0..64u8 {
                for x in 0..64u8 {
                    rgb.push(x.wrapping_add(seed));
                    rgb.push(y.wrapping_add(seed.wrapping_mul(5)));
                    rgb.push((x ^ y).wrapping_add(seed));
                }
            }
            crate::decode::from_rgb_bytes(64, 64, rgb).unwrap()
        };

        let img0 = make_frame(1);
        let f0 = make_frame(10);
        let f1 = make_frame(20);
        let f2 = make_frame(30);
        let img1 = make_frame(99);
        let vid = sm75_core::step::DecodedVideo {
            frames: vec![f0, f1, f2],
            timestamps_sec: vec![0.0, 0.5, 1.0],
            fps: 2.0,
            content_hash: [0x55; 32],
        };
        let media = vec![
            MediaInput::Image(img0),
            MediaInput::Video(vid),
            MediaInput::Image(img1),
        ];

        let vcfg = VideoPreprocessConfig::default();
        // First run: 1 image + 2 video pairs (3 frames -> padded to 4) + 1 image = 4 slices, all misses.
        let batch1 = holder
            .spawn_preencode_media(media.clone(), vcfg)
            .wait()
            .unwrap();
        assert_eq!(batch1.num_images, 4);
        assert_eq!(batch1.tokens_per_image, vec![4, 4, 4, 4]);
        assert_eq!(batch1.grid_thw, vec![[1, 4, 4]; 4]);
        assert_eq!(batch1.patch_embeds_f16.len(), 16 * 24);
        assert_eq!(batch1.mm_block_hashes.len(), 4);
        assert_eq!(holder.cache_stats().misses, 4);
        assert_eq!(holder.cache_stats().hits, 0);

        // Second run: 100% frame-pair & image cache hit, bit-exact match!
        let batch2 = holder.encode_media_slices(&media, &vcfg).unwrap();
        assert_eq!(holder.cache_stats().hits, 4);
        assert_eq!(batch2.patch_embeds_f16, batch1.patch_embeds_f16);
        assert_eq!(batch2.mm_block_hashes, batch1.mm_block_hashes);

        // VisionEncoder::encode_media trait method works cleanly on Qwen3VisionTransformer.
        let batch_trait = vit.encode_media(&media).unwrap();
        assert_eq!(batch_trait.patch_embeds_f16, batch1.patch_embeds_f16);

        // Temporal split calculator splits grid_t > 1 safely when single_need > arena_cap.
        let q4_vit = Qwen3VisionTransformer::qwen4_default().unwrap();
        let one_bin = q4_vit.estimate_arena_bytes_for_totals(1, 1024, 256, 1);
        let full_64 = q4_vit.estimate_arena_bytes_for_totals(1, 64 * 1024, 64 * 256, 64);
        assert!(one_bin <= DEFAULT_VIT_ARENA_BYTES);
        assert!(full_64 > DEFAULT_VIT_ARENA_BYTES);
        let bins = q4_vit
            .compute_temporal_split_bins([64, 32, 32], DEFAULT_VIT_ARENA_BYTES)
            .unwrap();
        assert!(bins >= 1 && bins < 64);
        assert!(
            q4_vit.estimate_arena_bytes_for_totals(1, bins * 1024, bins * 256, bins)
                <= DEFAULT_VIT_ARENA_BYTES
        );
    }
