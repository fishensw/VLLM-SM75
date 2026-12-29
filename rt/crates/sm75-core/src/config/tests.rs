    use super::*;

    #[test]
    fn default_kv_dtype_is_fp8() {
        let mut cfg = Sm75Config::default();
        assert_eq!(cfg.kv_dtype, KvCacheDType::Fp8);
        cfg.normalize_and_validate().unwrap();
    }

    #[test]
    fn default_quant_modes_and_sqnr_threshold() {
        let mut cfg = Sm75Config::default();
        assert_eq!(cfg.dense_quant, DenseQuantMode::Int8Group128);
        assert_eq!(cfg.lm_head_quant, LmHeadQuantMode::W8A16);
        assert_eq!(cfg.int8_sqnr_min_db, 35.0);
        assert_eq!(cfg.dense_quant.as_str(), "int8-group128");
        assert_eq!(cfg.lm_head_quant.as_str(), "w8a16");
        cfg.normalize_and_validate().unwrap();

        let json = serde_json::to_string(&cfg).unwrap();
        assert!(json.contains("\"dense_quant\":\"int8-group128\""));
        assert!(json.contains("\"lm_head_quant\":\"w8a16\""));
        assert!(json.contains("\"int8_sqnr_min_db\":35.0"));

        let decoded: Sm75Config = serde_json::from_str(&json).unwrap();
        assert_eq!(decoded.dense_quant, DenseQuantMode::Int8Group128);
        assert_eq!(decoded.lm_head_quant, LmHeadQuantMode::W8A16);
        assert_eq!(decoded.int8_sqnr_min_db, 35.0);
    }

    #[test]
    fn free_dense_and_lm_head_quant_matrix() {
        for dense in [
            DenseQuantMode::Int8Group128,
            DenseQuantMode::W8A16,
            DenseQuantMode::Fp16,
        ] {
            for lm_head in [
                LmHeadQuantMode::W8A16,
                LmHeadQuantMode::Fp16,
                LmHeadQuantMode::Int8Group128,
            ] {
                for kv in [KvCacheDType::Fp16, KvCacheDType::Fp8, KvCacheDType::Nvfp4] {
                    let mut cfg = Sm75Config {
                        dense_quant: dense,
                        lm_head_quant: lm_head,
                        kv_dtype: kv,
                        spec_mode: SpecMode::Mtp { num_spec_tokens: 4 },
                        ..Default::default()
                    };
                    cfg.normalize_and_validate().unwrap();
                }
            }
        }
    }

    #[test]
    fn validates_int8_sqnr_min_db_and_serde_backward_compat() {
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -0.5] {
            let mut cfg = Sm75Config {
                int8_sqnr_min_db: bad,
                ..Default::default()
            };
            assert!(cfg.normalize_and_validate().is_err());
        }
        for ok in [0.0, 35.0, 999.0] {
            let mut cfg = Sm75Config {
                int8_sqnr_min_db: ok,
                ..Default::default()
            };
            cfg.normalize_and_validate().unwrap();
        }

        let mut val: serde_json::Value = serde_json::to_value(Sm75Config::default()).unwrap();
        let obj = val.as_object_mut().unwrap();
        obj.remove("dense_quant");
        obj.remove("lm_head_quant");
        obj.remove("int8_sqnr_min_db");
        let parsed: Sm75Config = serde_json::from_value(val).unwrap();
        assert_eq!(parsed.dense_quant, DenseQuantMode::Int8Group128);
        assert_eq!(parsed.lm_head_quant, LmHeadQuantMode::W8A16);
        assert_eq!(parsed.int8_sqnr_min_db, 35.0);
    }

    #[test]
    fn v030_env_parsers_and_serde_defaults() {
        for off in ["0", "off", "OFF", "false", "False", "no", " no "] {
            assert!(!parse_vision_env_value(Some(off)), "expected false for {off:?}");
        }
        for on in [None, Some(""), Some("1"), Some("true"), Some("yes"), Some("on"), Some("auto")] {
            assert!(parse_vision_env_value(on), "expected true for {on:?}");
        }

        for on in ["1", "true", "TRUE", "on", " On "] {
            assert!(parse_lm_head_certify_env_value(Some(on)), "expected true for {on:?}");
        }
        for off in [None, Some(""), Some("0"), Some("false"), Some("off"), Some("no")] {
            assert!(!parse_lm_head_certify_env_value(off), "expected false for {off:?}");
        }

        let mut val: serde_json::Value = serde_json::to_value(Sm75Config::default()).unwrap();
        let obj = val.as_object_mut().unwrap();
        obj.remove("vision_enabled");
        obj.remove("lm_head_certify_qpn4");
        obj.remove("prefill_stall_budget_ms");
        obj.remove("pure_phase_interleave");
        let parsed: Sm75Config = serde_json::from_value(val).unwrap();
        assert!(parsed.vision_enabled);
        assert!(!parsed.lm_head_certify_qpn4);
        assert_eq!(parsed.prefill_stall_budget_ms, 150);
        assert!(parsed.pure_phase_interleave);
    }

    #[test]
    fn auto_for_gpus_unified_defaults_and_non_pow2_rounding() {
        assert_eq!(
            ParallelTopology::auto_for_gpus(1, ModelArch::Qwen4Moe35BA3B, false),
            ParallelTopology { tp: 1, ep: 1, dcp: 1, dp: 1 }
        );
        assert_eq!(
            ParallelTopology::auto_for_gpus(2, ModelArch::Qwen4Moe35BA3B, false),
            ParallelTopology { tp: 2, ep: 2, dcp: 1, dp: 1 }
        );
        assert_eq!(
            ParallelTopology::auto_for_gpus(3, ModelArch::Qwen4Moe35BA3B, false),
            ParallelTopology { tp: 2, ep: 2, dcp: 1, dp: 1 }
        );
        assert_eq!(
            ParallelTopology::auto_for_gpus(4, ModelArch::Qwen4Moe35BA3B, false),
            ParallelTopology { tp: 4, ep: 4, dcp: 2, dp: 1 }
        );
        for n in [5, 6, 7] {
            assert_eq!(
                ParallelTopology::auto_for_gpus(n, ModelArch::Qwen4Moe35BA3B, false),
                ParallelTopology { tp: 4, ep: 4, dcp: 2, dp: 1 }
            );
            assert_eq!(
                ParallelTopology::auto_for_gpus(n, ModelArch::Qwen38Dense27B, false),
                ParallelTopology { tp: 4, ep: 1, dcp: 1, dp: 1 }
            );
        }
        assert_eq!(
            ParallelTopology::auto_for_gpus(8, ModelArch::Qwen4Moe35BA3B, false),
            ParallelTopology { tp: 8, ep: 4, dcp: 4, dp: 1 }
        );
        assert_eq!(
            ParallelTopology::auto_for_gpus(8, ModelArch::Qwen4Moe35BA3B, true),
            ParallelTopology { tp: 4, ep: 4, dcp: 2, dp: 2 }
        );
        assert_eq!(
            ParallelTopology::auto_for_gpus(2, ModelArch::Qwen38Dense27B, false),
            ParallelTopology { tp: 2, ep: 1, dcp: 1, dp: 1 }
        );
        assert_eq!(
            ParallelTopology::auto_for_gpus(8, ModelArch::Qwen38Dense27B, false),
            ParallelTopology { tp: 8, ep: 1, dcp: 4, dp: 1 }
        );
    }

    #[test]
    fn normalize_and_validate_rejects_invalid_topology_and_scalar_bounds() {
        // Reject TP=2+DCP=2 and TP=4+DCP=4 on Qwen4 (exceed QSA_BLOCK_M=8), allow TP=1+DCP=1.
        for bad_topo in [
            ParallelTopology { tp: 2, ep: 2, dcp: 2, dp: 1 },
            ParallelTopology { tp: 4, ep: 4, dcp: 4, dp: 1 },
            ParallelTopology { tp: 4, ep: 0, dcp: 2, dp: 1 },
            ParallelTopology { tp: 4, ep: 3, dcp: 2, dp: 1 },
            ParallelTopology { tp: 4, ep: 8, dcp: 2, dp: 1 },
            ParallelTopology { tp: 4, ep: 4, dcp: 2, dp: 0 },
            ParallelTopology { tp: 3, ep: 1, dcp: 1, dp: 1 },
        ] {
            let mut cfg = Sm75Config {
                arch: ModelArch::Qwen4Moe35BA3B,
                topology: bad_topo,
                ..Default::default()
            };
            assert!(
                cfg.normalize_and_validate().is_err(),
                "expected error for {bad_topo:?}"
            );
        }

        for good_topo in [
            ParallelTopology { tp: 1, ep: 1, dcp: 1, dp: 1 },
            ParallelTopology { tp: 2, ep: 2, dcp: 1, dp: 1 },
            ParallelTopology { tp: 4, ep: 4, dcp: 2, dp: 1 },
            ParallelTopology { tp: 8, ep: 4, dcp: 4, dp: 1 },
            ParallelTopology { tp: 4, ep: 4, dcp: 2, dp: 2 },
            ParallelTopology { tp: 2, ep: 2, dcp: 1, dp: 4 },
        ] {
            let mut cfg = Sm75Config {
                arch: ModelArch::Qwen4Moe35BA3B,
                topology: good_topo,
                ..Default::default()
            };
            cfg.normalize_and_validate().unwrap();
        }

        for bad_len in [-2, 0] {
            let mut cfg = Sm75Config {
                max_model_len: bad_len,
                ..Default::default()
            };
            assert!(cfg.normalize_and_validate().is_err());
        }
        let mut bad_batch = Sm75Config {
            max_num_batched_tokens: 0,
            ..Default::default()
        };
        assert!(bad_batch.normalize_and_validate().is_err());
        for bad_offload in [-1.0, f32::NAN, f32::INFINITY] {
            let mut cfg = Sm75Config {
                cpu_kv_offload_gib: bad_offload,
                ..Default::default()
            };
            assert!(cfg.normalize_and_validate().is_err());
        }

        // Verify ModelGeometry::from_hf_config_json keeps gdn/attn counts consistent on override.
        let tmp = std::env::temp_dir().join(format!(
            "sm75_geom_override_{}.json",
            std::process::id()
        ));
        std::fs::write(
            &tmp,
            r#"{"text_config":{"model_type":"qwen4_moe_text","num_hidden_layers":16}}"#,
        )
        .unwrap();
        let g = ModelGeometry::from_hf_config_json(&tmp).unwrap();
        let _ = std::fs::remove_file(&tmp);
        assert_eq!(g.num_hidden_layers, 16);
        assert_eq!(g.num_attn_layers, 4);
        assert_eq!(g.num_gdn_layers, 12);
    }

    #[test]
    fn muse_glimmer_from_hf_config_json_and_topology_contract() {
        let arch_json = serde_json::to_string(&ModelArch::MuseGlimmer15_30B).unwrap();
        assert_eq!(arch_json, "\"muse_glimmer_1_5_30b\"");
        let arch_back: ModelArch = serde_json::from_str(&arch_json).unwrap();
        assert_eq!(arch_back, ModelArch::MuseGlimmer15_30B);

        let mut layer_types = Vec::with_capacity(52);
        for l in 0..52u32 {
            if l % 4 == 3 {
                layer_types.push("full_attention");
            } else {
                layer_types.push("sliding_attention");
            }
        }
        let cfg_doc = serde_json::json!({
            "architectures": ["MuseGlimmerForConditionalGeneration"],
            "model_type": "muse_glimmer",
            "text_config": {
                "model_type": "muse_glimmer_text",
                "hidden_size": 6656,
                "intermediate_size": 19968,
                "vocab_size": 202048,
                "num_hidden_layers": 52,
                "num_attention_heads": 32,
                "num_key_value_heads": 2,
                "head_dim": 128,
                "sliding_window": 2048,
                "max_position_embeddings": 1048576,
                "rms_norm_eps": 1e-5,
                "post_norm_eps": 1e-8,
                "rope_theta": 500000.0,
                "qk_scale_factor": 3.87,
                "output_multiplier": 0.19611613513818404,
                "final_logit_softcapping": 20.0,
                "layer_types": layer_types,
            },
            "vision_config": {
                "depth": 50,
                "hidden_size": 1536,
                "intermediate_size": 8960,
                "num_heads": 16,
                "out_hidden_size": 6656,
                "patch_size": 14,
                "spatial_merge_size": 2,
                "temporal_patch_size": 2,
            }
        });
        let tmp = std::env::temp_dir().join(format!(
            "sm75_muse_geom_{}.json",
            std::process::id()
        ));
        std::fs::write(&tmp, serde_json::to_string(&cfg_doc).unwrap()).unwrap();
        let g = ModelGeometry::from_hf_config_json(&tmp).unwrap();
        let _ = std::fs::remove_file(&tmp);

        assert_eq!(g.arch, ModelArch::MuseGlimmer15_30B);
        assert_eq!(g.hidden_size, 6656);
        assert_eq!(g.intermediate_size, 19968);
        assert_eq!(g.vocab_size, 202_048);
        assert_eq!(g.num_hidden_layers, 52);
        assert_eq!(g.num_gdn_layers, 0);
        assert_eq!(g.num_attn_layers, 52);
        assert_eq!(g.num_swa_layers(), 39);
        assert_eq!(g.num_global_attn_layers(), 13);
        assert_eq!(g.num_attention_heads, 32);
        assert_eq!(g.num_key_value_heads, 2);
        assert_eq!(g.head_dim, 128);
        assert_eq!(g.sliding_window, Some(2048));
        assert_eq!(g.max_position_embeddings, 1_048_576);
        assert!((g.rms_norm_eps - 1e-5).abs() < 1e-9);
        assert!((g.post_norm_eps - 1e-8).abs() < 1e-12);
        assert!((g.qk_scale_factor - 3.87).abs() < 1e-6);
        assert!((g.output_multiplier - 0.196_116_14_f32).abs() < 1e-7);
        assert!((g.final_logit_softcapping - 20.0).abs() < 1e-6);
        assert!(g.use_gemma_layer_norm_offset);
        assert!(g.has_embed_norm);
        assert!(g.has_attn_gate);
        for l in 0..52usize {
            if l % 4 == 3 {
                assert_eq!(g.layer_kind(l), LayerAttnKind::FullAttention);
                assert!(!g.is_sliding_layer(l));
                assert!(!g.layer_uses_rope(l));
                assert_eq!(g.layer_rope_theta[l], 0.0);
            } else {
                assert_eq!(g.layer_kind(l), LayerAttnKind::SlidingAttention);
                assert!(g.is_sliding_layer(l));
                assert!(g.layer_uses_rope(l));
                assert_eq!(g.layer_rope_theta[l], 500_000.0);
            }
        }
        let v = g.vision.expect("muse vision config must be parsed");
        assert_eq!(v.depth, 50);
        assert_eq!(v.hidden_size, 1536);
        assert_eq!(v.intermediate_size, 8960);
        assert_eq!(v.num_heads, 16);
        assert_eq!(v.out_hidden_size, 6656);
        assert_eq!(v.patch_size, 14);
        assert_eq!(v.spatial_merge_size, 2);
        assert_eq!(v.temporal_patch_size, 2);

        // Topology defaults + deterministic KV-head replication on TP4 / TP8.
        for (gpus, tp) in [(1, 1), (2, 2), (4, 4), (8, 8)] {
            let topo = ParallelTopology::auto_for_gpus(gpus, ModelArch::MuseGlimmer15_30B, false);
            assert_eq!(topo, ParallelTopology { tp, ep: 1, dcp: 1, dp: 1 });
            let mut cfg = Sm75Config {
                arch: ModelArch::MuseGlimmer15_30B,
                topology: topo,
                ..Default::default()
            };
            cfg.normalize_and_validate().unwrap();
        }
        assert_eq!(
            ParallelTopology { tp: 4, ep: 1, dcp: 1, dp: 1 }.local_kv_heads(2),
            1
        );
        assert_eq!(
            ParallelTopology { tp: 4, ep: 1, dcp: 1, dp: 1 }.kv_head_replica_group(2),
            2
        );
        assert_eq!(
            ParallelTopology { tp: 8, ep: 1, dcp: 1, dp: 1 }.kv_head_replica_group(2),
            4
        );
        for dp_topo in [
            ParallelTopology { tp: 2, ep: 1, dcp: 1, dp: 2 },
            ParallelTopology { tp: 4, ep: 1, dcp: 1, dp: 2 },
            ParallelTopology { tp: 2, ep: 1, dcp: 1, dp: 4 },
        ] {
            let mut cfg = Sm75Config {
                arch: ModelArch::MuseGlimmer15_30B,
                topology: dp_topo,
                ..Default::default()
            };
            cfg.normalize_and_validate().unwrap();
        }
        assert_eq!(MUSE_SWA_RING_CAP, 2064);
        assert_eq!(MAX_MUSE_SWA_RING_SLOTS, 64);
        for bad_dcp in [2u32, 4] {
            let mut cfg = Sm75Config {
                arch: ModelArch::MuseGlimmer15_30B,
                topology: ParallelTopology {
                    tp: 4,
                    ep: 1,
                    dcp: bad_dcp,
                    dp: 1,
                },
                ..Default::default()
            };
            assert!(
                cfg.normalize_and_validate().is_err(),
                "MuseGlimmer15_30B must reject dcp={bad_dcp}"
            );
        }

        // Backward compat: JSON missing new ModelGeometry fields deserializes cleanly.
        let mut val: serde_json::Value = serde_json::to_value(ModelGeometry::qwen4_35b_a3b()).unwrap();
        let obj = val.as_object_mut().unwrap();
        for k in [
            "layer_types",
            "layer_rope_theta",
            "sliding_window",
            "qk_scale_factor",
            "output_multiplier",
            "final_logit_softcapping",
            "post_norm_eps",
            "use_gemma_layer_norm_offset",
            "has_embed_norm",
            "has_attn_gate",
        ] {
            obj.remove(k);
        }
        let decoded: ModelGeometry = serde_json::from_value(val).unwrap();
        assert_eq!(decoded.qk_scale_factor, 1.0);
        assert_eq!(decoded.output_multiplier, 1.0);
        assert_eq!(decoded.final_logit_softcapping, 0.0);
        assert!((decoded.post_norm_eps - 1e-5).abs() < 1e-9);
        assert!(!decoded.use_gemma_layer_norm_offset);
        assert!(!decoded.has_embed_norm);
        assert!(!decoded.has_attn_gate);
        assert_eq!(decoded.sliding_window, None);
    }

    #[test]
    fn ssd_cache_and_c103_fields_serde_defaults_and_validation() {
        let mut cfg = Sm75Config::default();
        assert_eq!(cfg.ssd_cache.ssd_cache_dir, None);
        assert!(!cfg.ssd_cache.is_enabled());
        assert_eq!(cfg.ssd_cache.ssd_cache_max_gb, 256);
        assert_eq!(cfg.ssd_cache.ssd_cache_interval_tokens, 98_304);
        assert_eq!(cfg.ssd_cache.ssd_cache_min_context_tokens, 2_048);
        assert_eq!(cfg.ssd_cache.ssd_cache_protect_long_tokens, 32_768);
        assert_eq!(cfg.ssd_cache.ssd_cache_read_threads, 8);
        assert_eq!(cfg.ssd_cache.ssd_cache_pinned_slots, 8);
        assert_eq!(cfg.ssd_cache.ssd_cache_drain_timeout_ms, 150_000);
        assert!(cfg.ssd_cache.ssd_cache_direct_io);
        assert_eq!(cfg.image_embed_cache_mb, 2048);
        assert_eq!(cfg.prefill_chunk_12k_mode, "auto");
        assert_eq!(DEFAULT_IDLE_COALESCE_MS, 10);
        cfg.normalize_and_validate().unwrap();

        let mut val: serde_json::Value = serde_json::to_value(&cfg).unwrap();
        let obj = val.as_object_mut().unwrap();
        obj.remove("ssd_cache");
        obj.remove("image_embed_cache_mb");
        obj.remove("prefill_chunk_12k_mode");
        let parsed: Sm75Config = serde_json::from_value(val).unwrap();
        assert_eq!(parsed.ssd_cache, SsdPrefixCacheConfig::default());
        assert_eq!(parsed.image_embed_cache_mb, 2048);
        assert_eq!(parsed.prefill_chunk_12k_mode, "auto");

        // Partial ssd_cache JSON fills remaining defaults cleanly.
        let partial: SsdPrefixCacheConfig =
            serde_json::from_str(r#"{"ssd_cache_dir":"/mnt/nvme/sm75"}"#).unwrap();
        assert!(partial.is_enabled());
        assert_eq!(partial.ssd_cache_pinned_slots, 8);
        assert_eq!(partial.ssd_cache_read_threads, 8);
        assert_eq!(partial.quota_bytes(), 256u64 * 1024 * 1024 * 1024);

        // Validation catches out-of-range settings.
        let mut bad = Sm75Config::default();
        bad.ssd_cache.ssd_cache_pinned_slots = 0;
        assert!(bad.normalize_and_validate().is_err());

        let mut bad2 = Sm75Config::default();
        bad2.ssd_cache.ssd_cache_dir = Some("/tmp/v5".to_string());
        bad2.ssd_cache.ssd_cache_max_gb = 0;
        assert!(bad2.normalize_and_validate().is_err());

        // Non-destructive CapacityUnavailable error variant exists and formats cleanly.
        let err = Sm75Error::CapacityUnavailable("ledger full".to_string());
        assert!(err.to_string().contains("capacity unavailable"));
    }

    #[test]
    fn max_images_per_prompt_defaults_to_64_and_caps_at_128() {
        let cfg = Sm75Config::default();
        assert_eq!(DEFAULT_MAX_IMAGES_PER_PROMPT, 64);
        assert_eq!(MAX_CONFIG_IMAGES_PER_PROMPT, 128);
        assert_eq!(cfg.max_images_per_prompt, 64);

        for ok in [1u32, 8, 64, 128] {
            let mut c = Sm75Config {
                max_images_per_prompt: ok,
                ..Default::default()
            };
            c.normalize_and_validate().unwrap();
        }
        for bad in [0u32, 129, 256] {
            let mut c = Sm75Config {
                max_images_per_prompt: bad,
                ..Default::default()
            };
            assert!(c.normalize_and_validate().is_err(), "expected err for max_images_per_prompt={bad}");
        }
    }

    #[test]
    fn video_and_audio_config_defaults_validation_and_geometry_fields() {
        let mut cfg = Sm75Config::default();
        assert_eq!(DEFAULT_MAX_VIDEOS_PER_PROMPT, 2);
        assert_eq!(MAX_CONFIG_VIDEOS_PER_PROMPT, 8);
        assert_eq!(DEFAULT_VIDEO_FPS, 2.0);
        assert_eq!(DEFAULT_VIDEO_MAX_FRAMES, 32);
        assert_eq!(MAX_CONFIG_VIDEO_FRAMES, 128);
        assert_eq!(DEFAULT_MAX_AUDIOS_PER_PROMPT, 0);
        assert_eq!(MAX_CONFIG_AUDIOS_PER_PROMPT, 8);
        assert_eq!(cfg.max_videos_per_prompt, 2);
        assert_eq!(cfg.video_fps, 2.0);
        assert_eq!(cfg.video_max_frames, 32);
        assert_eq!(cfg.max_audios_per_prompt, 0);
        cfg.normalize_and_validate().unwrap();

        // Serde backward compatibility when new fields are omitted from JSON.
        let mut val: serde_json::Value = serde_json::to_value(&cfg).unwrap();
        let obj = val.as_object_mut().unwrap();
        for key in [
            "max_videos_per_prompt",
            "video_fps",
            "video_max_frames",
            "max_audios_per_prompt",
        ] {
            obj.remove(key);
        }
        let parsed: Sm75Config = serde_json::from_value(val).unwrap();
        assert_eq!(parsed.max_videos_per_prompt, DEFAULT_MAX_VIDEOS_PER_PROMPT);
        assert_eq!(parsed.video_fps, DEFAULT_VIDEO_FPS);
        assert_eq!(parsed.video_max_frames, DEFAULT_VIDEO_MAX_FRAMES);
        assert_eq!(parsed.max_audios_per_prompt, DEFAULT_MAX_AUDIOS_PER_PROMPT);

        // Validation boundaries.
        for ok_v in [0u32, 2, 8] {
            let mut c = Sm75Config {
                max_videos_per_prompt: ok_v,
                ..Default::default()
            };
            c.normalize_and_validate().unwrap();
        }
        assert!(Sm75Config {
            max_videos_per_prompt: 9,
            ..Default::default()
        }
        .normalize_and_validate()
        .is_err());

        for bad_fps in [0.0f32, -1.0, 61.0, f32::NAN, f32::INFINITY] {
            let mut c = Sm75Config {
                video_fps: bad_fps,
                ..Default::default()
            };
            assert!(c.normalize_and_validate().is_err());
        }
        for bad_frames in [0u32, 129] {
            let mut c = Sm75Config {
                video_max_frames: bad_frames,
                ..Default::default()
            };
            assert!(c.normalize_and_validate().is_err());
        }
        assert!(Sm75Config {
            max_audios_per_prompt: 9,
            ..Default::default()
        }
        .normalize_and_validate()
        .is_err());

        // VisionGeometry & ModelGeometry video/audio fields + HF config.json parsing.
        let g = ModelGeometry::qwen4_35b_a3b();
        assert!(!g.has_audio_tower);
        let vg = g.vision.unwrap();
        assert_eq!(vg.video_token_id, None);
        assert_eq!(vg.video_min_pixels, 4096);
        assert_eq!(vg.video_max_pixels, 25_165_824);

        let tmp = std::env::temp_dir().join(format!(
            "sm75_video_audio_geom_{}.json",
            std::process::id()
        ));
        std::fs::write(
            &tmp,
            r#"{"video_token_id":151656,"audio_config":{"d_model":1280},"vision_config":{"depth":27,"hidden_size":1152,"intermediate_size":4304,"num_heads":16,"out_hidden_size":2048,"patch_size":16,"spatial_merge_size":2,"temporal_patch_size":2,"video_min_pixels":8192,"video_max_pixels":12582912}}"#,
        )
        .unwrap();
        let loaded = ModelGeometry::from_hf_config_json(&tmp).unwrap();
        let _ = std::fs::remove_file(&tmp);
        assert!(loaded.has_audio_tower);
        let lv = loaded.vision.unwrap();
        assert_eq!(lv.video_token_id, Some(151_656));
        assert_eq!(lv.video_min_pixels, 8192);
        assert_eq!(lv.video_max_pixels, 12_582_912);
    }
