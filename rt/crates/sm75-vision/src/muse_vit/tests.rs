    use super::*;
    use crate::decode::from_rgb_bytes;
    use crate::preprocess::{estimate_muse_image_tokens, preprocess_muse_image, MUSE_PATCH_WIDTH};
    use sm75_cuda::DEFAULT_MOCK_T10_MEM_BYTES;

    #[test]
    fn muse_ij_pos_encoding_interpolation_boundaries_and_transposed_coords() {
        // Side=4 toy table where entry (r, c) holds [r * 10 + c, r, c, 1.0].
        let side = 4usize;
        let width = 4usize;
        let mut table = vec![0.0f32; side * side * width];
        for r in 0..side {
            for c in 0..side {
                let off = (r * side + c) * width;
                table[off] = (r * 10 + c) as f32;
                table[off + 1] = r as f32;
                table[off + 2] = c as f32;
                table[off + 3] = 1.0;
            }
        }

        // Exact hit when h == w == side: index=6 -> r_t=6/4=1, c_t=6%4=2 -> y=1.0, x=2.0.
        let mut out = vec![0.0f32; width];
        muse_ij_pos_embed_interpolate_row(&table, side, width, 6, 4, 4, &mut out).unwrap();
        assert!((out[0] - 12.0).abs() < 1e-6);
        assert!((out[1] - 1.0).abs() < 1e-6);
        assert!((out[2] - 2.0).abs() < 1e-6);
        assert!((out[3] - 1.0).abs() < 1e-6);

        // Transposed non-square check (h=2, w=4, index=3):
        // y = (3 / 2 + 0.5) * 4 / 4 - 0.5 = 1.0 (NOT 3 / 4 = 0)
        // x = (3 % 2 + 0.5) * 4 / 2 - 0.5 = 2.5 -> midpoint between c=2 and c=3
        muse_ij_pos_embed_interpolate_row(&table, side, width, 3, 2, 4, &mut out).unwrap();
        assert!((out[0] - 12.5).abs() < 1e-6);
        assert!((out[1] - 1.0).abs() < 1e-6);
        assert!((out[2] - 2.5).abs() < 1e-6);
        assert!((out[3] - 1.0).abs() < 1e-6);

        // Out-of-bounds zero padding check (h=8, w=8, side=4, index=0):
        // y = 0.5 * 4 / 8 - 0.5 = -0.25, x = -0.25 -> top=-1, left=-1; only (0,0) valid
        // weight = (1 - 0.25) * (1 - 0.25) = 0.5625 (zero-padded outside table!)
        muse_ij_pos_embed_interpolate_row(&table, side, width, 0, 8, 8, &mut out).unwrap();
        assert!((out[3] - 0.5625).abs() < 1e-6);
        assert!((out[0] - 0.0).abs() < 1e-6);

        // Lower-right corner out-of-bounds zero padding (index=63: 63/8=7, 63%8=7):
        // y = 7.5 * 4 / 8 - 0.5 = 3.25, x = 3.25 -> only (3,3) valid with weight 0.75 * 0.75
        muse_ij_pos_embed_interpolate_row(&table, side, width, 63, 8, 8, &mut out).unwrap();
        assert!((out[0] - 33.0 * 0.5625).abs() < 1e-5);
        assert!((out[3] - 0.5625).abs() < 1e-6);
    }

    #[test]
    fn muse_2x2_channel_first_fold_matches_fastllm_index_formula() {
        // 4x4 patch grid with window_side=2 (4 windows of 2x2), width=3 channels.
        let h = 4usize;
        let w = 4usize;
        let width = 3usize;
        let layout = build_muse_window_layout(h, w, 2).unwrap();
        assert_eq!(layout.windows.len(), 4);
        assert_eq!(layout.xs[0], 1.0);
        assert_eq!(layout.ys[0], 1.0);

        // Store unique value (r * 100 + c * 10 + j) at packed row layout.order[r*w + c].
        let mut post = vec![0.0f32; h * w * width];
        for r in 0..h {
            for c in 0..w {
                let row = layout.order[r * w + c];
                for j in 0..width {
                    post[row * width + j] = (r * 100 + c * 10 + j) as f32;
                }
            }
        }

        let merged = fold_2x2_channel_first_f32(&post, &layout.order, h, w, width).unwrap();
        assert_eq!(merged.len(), 4 * (width * 4));
        // Token 3 is bottom-right 2x2 block: (r=2..4, c=2..4).
        // Channel-first layout for j=2: [TL(2,2,2), TR(2,3,2), BL(3,2,2), BR(3,3,2)].
        let tok3 = &merged[3 * 12..4 * 12];
        assert_eq!(tok3[0..4], [220.0, 230.0, 320.0, 330.0]);
        assert_eq!(tok3[4..8], [221.0, 231.0, 321.0, 331.0]);
        assert_eq!(tok3[8..12], [222.0, 232.0, 322.0, 332.0]);
    }

    #[test]
    fn muse_nvfp4_and_mxfp8_e8m0_dequantization_accuracy() {
        // 1. NVFP4 row of k=16:
        //    byte 0: low=0x2 (+1.0), high=0x7 (+6.0)
        //    byte 1: low=0xF (-6.0), high=0x1 (+0.5)
        //    remaining bytes: 0x3 (+1.5), 0xB (-1.5)
        let mut packed = [0xB3u8; 8];
        packed[0] = 0x72;
        packed[1] = 0x1F;
        // FP8 E4M3FN scale = 0x3C => 1.5; weight_scale_2 = 0.25 => effective scale = 0.375.
        let mut out_nvfp4 = vec![0.0f32; 16];
        dequantize_nvfp4_row(&packed, &[0x3Cu8], 0.25, &mut out_nvfp4).unwrap();
        assert!((out_nvfp4[0] - 0.375).abs() < 1e-6);
        assert!((out_nvfp4[1] - 2.25).abs() < 1e-6);
        assert!((out_nvfp4[2] - (-2.25)).abs() < 1e-6);
        assert!((out_nvfp4[3] - 0.1875).abs() < 1e-6);
        assert!((out_nvfp4[4] - 0.5625).abs() < 1e-6);
        assert!((out_nvfp4[5] - (-0.5625)).abs() < 1e-6);

        // 2. MXFP8 (E4M3FN weights + E8M0 scale per 32 elements):
        //    0x38 => 1.0, 0x7E => 448.0, 0xFE => -448.0, 0x01 => 2^-9
        assert_eq!(e8m0_to_f32(127), 1.0);
        assert_eq!(e8m0_to_f32(128), 2.0);
        assert_eq!(e8m0_to_f32(125), 0.25);
        assert!((e8m0_to_f32(0) - 2.0f32.powi(-127)).abs() == 0.0);
        assert!(e8m0_to_f32(255).is_nan());

        let mut w_e4m3 = vec![0x38u8; 64];
        w_e4m3[0] = 0x7E; // +448.0
        w_e4m3[1] = 0xFE; // -448.0
        w_e4m3[32] = 0x01; // 1/512
        // group 0 scale = 2^(125-127) = 0.25; group 1 scale = 2^(129-127) = 4.0
        let mut out_mxfp8 = vec![0.0f32; 64];
        dequantize_mxfp8_row(&w_e4m3, &[125u8, 129u8], &mut out_mxfp8).unwrap();
        assert!((out_mxfp8[0] - 112.0).abs() < 1e-5);
        assert!((out_mxfp8[1] - (-112.0)).abs() < 1e-5);
        assert!((out_mxfp8[2] - 0.25).abs() < 1e-6);
        assert!((out_mxfp8[32] - (4.0 / 512.0)).abs() < 1e-6);
        assert!((out_mxfp8[33] - 4.0).abs() < 1e-6);
    }

    #[test]
    fn muse_ephemeral_mode_holds_zero_gpu_vram_and_encodes_without_flashinfer() {
        assert_eq!(parse_muse_vision_mode(None), MuseVisionMode::Ephemeral);
        assert_eq!(parse_muse_vision_mode(Some("ephemeral")), MuseVisionMode::Ephemeral);
        assert_eq!(parse_muse_vision_mode(Some("resident")), MuseVisionMode::Resident);
        assert_eq!(parse_muse_vision_mode(Some("0")), MuseVisionMode::Disabled);
        assert_eq!(parse_muse_vision_mode(Some("off")), MuseVisionMode::Disabled);

        let rt = CudaRuntime::new_mock(1, DEFAULT_MOCK_T10_MEM_BYTES);
        let (free_before, _) = rt.mem_get_info(0).unwrap();

        // Compact toy Muse config with head_dim = 96 (16 * 96 = 1536? Use 4 * 96 = 384? No, use 1 * 96 = 96!)
        // Validates head_dim = 96 runs cleanly without touching flashinfer {64,72,128,256}.
        let tiny_cfg = MuseVisionConfig {
            num_layers: 2,
            hidden_size: 96,
            intermediate_size: 128,
            num_heads: 1,
            layer_norm_eps: 1e-5,
            pos_emb_height: 2,
            pos_emb_width: 2,
            rope_theta: 10_000.0,
            use_ij_pos_encoding: true,
            patch_size: 14,
            merge_size: 2,
            temporal_patch_size: 2,
            max_image_tokens: 4096,
            adapter_hidden_size: 32,
            out_hidden_size: 48,
            layer_is_window: vec![true, false],
        };
        let pw = tiny_cfg.patch_width();
        let h = tiny_cfg.hidden_size;
        let inter = tiny_cfg.intermediate_size;
        let make_mxfp8 = |n: usize, k: usize| MuseMxfp8Weight {
            weight_e4m3: vec![0x38u8; n * k],
            scales_e8m0: vec![120u8; n * (k / 32)], // 2^-7
            bias: Some(vec![0.0f32; n]),
            n,
            k,
        };
        let layer = MuseVisionLayerWeights {
            norm1_weight: vec![1.0f32; h],
            norm1_bias: vec![0.0f32; h],
            q_proj: make_mxfp8(h, h),
            k_proj: make_mxfp8(h, h),
            v_proj: make_mxfp8(h, h),
            o_proj: make_mxfp8(h, h),
            norm2_weight: vec![1.0f32; h],
            norm2_bias: vec![0.0f32; h],
            mlp_fc1: MuseNvfp4Weight {
                packed: vec![0x22u8; inter * (h / 2)],
                scales_e4m3: vec![0x38u8; inter * (h / 16)],
                weight_scale_2: 1.0 / 64.0,
                bias: Some(vec![0.0f32; inter]),
                n: inter,
                k: h,
            },
            mlp_fc2: make_mxfp8(h, inter),
        };
        let host_weights = Arc::new(MuseVisionHostWeights {
            patch_embed_weight: MuseDenseWeight::Bf16 {
                data: vec![f32_to_bf16_rne(0.01); h * pw],
                n: h,
                k: pw,
            },
            pos_table: vec![0.02f32; 4 * h],
            ln_pre_weight: vec![1.0f32; h],
            ln_pre_bias: vec![0.0f32; h],
            ln_post_weight: vec![1.0f32; h],
            ln_post_bias: vec![0.0f32; h],
            layers: vec![layer.clone(), layer],
            adapter_fc1: MuseDenseWeight::Bf16 {
                data: vec![f32_to_bf16_rne(0.01); 32 * (4 * h)],
                n: 32,
                k: 4 * h,
            },
            adapter_fc2: MuseDenseWeight::Bf16 {
                data: vec![f32_to_bf16_rne(0.01); 32 * 32],
                n: 32,
                k: 32,
            },
            vision_projection: MuseDenseWeight::Bf16 {
                data: vec![f32_to_bf16_rne(0.02); 48 * 32],
                n: 48,
                k: 32,
            },
        });

        let eph = MuseVisionTransformer::new(tiny_cfg.clone(), MuseVisionMode::Ephemeral)
            .unwrap()
            .with_gpu_runtime(Arc::clone(&rt), None, 0)
            .unwrap()
            .with_host_weights(Arc::clone(&host_weights))
            .unwrap();
        assert_eq!(eph.resident_gpu_bytes(), 0);
        assert_eq!(eph.ephemeral_active_gpu_bytes(), 0);
        assert!(eph.host_weight_bytes() > 0);
        let (free_after_init, _) = rt.mem_get_info(0).unwrap();
        assert_eq!(free_after_init, free_before);

        // Verify preprocess_muse_image normalization (255 -> +1.0, 0 -> -1.0) & raster shape.
        let mut rgb = Vec::with_capacity(56 * 56 * 3);
        for px in 0..(56 * 56) {
            if px % 2 == 0 {
                rgb.extend_from_slice(&[255, 0, 255]);
            } else {
                rgb.extend_from_slice(&[0, 255, 0]);
            }
        }
        let img = from_rgb_bytes(56, 56, rgb).unwrap();
        let (est_grid, est_tok) = estimate_muse_image_tokens(56, 56, 4096).unwrap();
        assert_eq!(est_grid, [1, 4, 4]);
        assert_eq!(est_tok, 4);
        let pre = preprocess_muse_image(&img, 4096).unwrap();
        assert_eq!(pre.patch_dim, MUSE_PATCH_WIDTH);
        assert_eq!(pre.num_patches(), 16);
        // Layout is [T=2, C=3, ph=14, pw=14] -> [R0, G0, B0, R1, G1, B1].
        assert!((pre.patches_f32[0] - 1.0).abs() < 1e-6); // R0(0,0)
        assert!((pre.patches_f32[1] - (-1.0)).abs() < 1e-6); // R0(0,1)
        assert!((pre.patches_f32[196] - (-1.0)).abs() < 1e-6); // G0(0,0)
        assert!((pre.patches_f32[392] - 1.0).abs() < 1e-6); // B0(0,0)
        assert!((pre.patches_f32[588] - 1.0).abs() < 1e-6); // R1(0,0)
        assert!((pre.patches_f32[784] - (-1.0)).abs() < 1e-6); // G1(0,0)
        assert!((pre.patches_f32[980] - 1.0).abs() < 1e-6); // B1(0,0)

        let batch = eph.encode_images(&[img]).unwrap();
        assert_eq!(batch.num_images, 1);
        assert_eq!(batch.tokens_per_image, vec![4]);
        assert_eq!(batch.grid_thw, vec![[1, 4, 4]]);
        assert_eq!(batch.patch_embeds_f16.len(), 4 * 48);
        assert!(batch.deepstack_embeds.is_empty());
        assert!(batch.patch_embeds_f16.iter().all(|&b| f16_to_f32(b).is_finite()));
        assert_eq!(eph.resident_gpu_bytes(), 0);
        assert_eq!(eph.ephemeral_active_gpu_bytes(), 0);

        // Resident mode allocates GPU bytes, and release_gpu_weights frees back to 0.
        let mut res = MuseVisionTransformer::new(tiny_cfg, MuseVisionMode::Resident)
            .unwrap()
            .with_gpu_runtime(Arc::clone(&rt), None, 0)
            .unwrap()
            .with_host_weights(host_weights)
            .unwrap();
        assert!(res.resident_gpu_bytes() > 0);
        res.release_gpu_weights();
        assert_eq!(res.resident_gpu_bytes(), 0);

        // Disabled mode rejects encode cleanly and holds 0 VRAM.
        let dis = MuseVisionTransformer::muse_glimmer_default(MuseVisionMode::Disabled).unwrap();
        assert_eq!(dis.resident_gpu_bytes(), 0);
        assert!(!dis.is_enabled());
        assert!(matches!(
            dis.encode_images(&[]),
            Err(Sm75Error::Vision(_))
        ));

        // Verify default Muse-Glimmer-1.5 geometry & key count.
        let def_cfg = MuseVisionConfig::muse_glimmer_1_5_default();
        assert_eq!(def_cfg.num_layers, 50);
        assert_eq!(def_cfg.head_dim(), 96);
        assert_eq!(def_cfg.patch_width(), 1176);
        assert_eq!(def_cfg.merged_dim(), 6144);
        assert_eq!(def_cfg.out_hidden_size, 6656);
        assert!(def_cfg.layer_is_window[48]);
        assert!(!def_cfg.layer_is_window[49]);
        assert!(!def_cfg.layer_is_window[3]);
        assert!(def_cfg.layer_is_window[0]);
        assert_eq!(MuseVisionWeightKeys::all_required_keys(&def_cfg).len(), 9 + 50 * 23);

        // Verify config.json parsing uses text_config.hidden_size=6656 (not top-level 6144).
        let mini_json = r#"{
            "out_hidden_size": 6144,
            "projector_hidden_size": 4096,
            "text_config": { "hidden_size": 6656 },
            "vision_config": {
                "hidden_size": 1536,
                "intermediate_size": 8960,
                "layer_norm_eps": 1e-05,
                "layer_types": ["window_attention", "full_attention"],
                "num_attention_heads": 16,
                "num_hidden_layers": 2,
                "patch_size": 14,
                "merge_size": 2,
                "patch_temporal": 2,
                "pos_emb_height": 32,
                "pos_emb_width": 32,
                "rope_parameters": { "rope_theta": 10000.0 },
                "use_ij_pos_encoding": true
            }
        }"#;
        let parsed = MuseVisionConfig::from_config_json(mini_json).unwrap();
        assert_eq!(parsed.out_hidden_size, 6656);
        assert_eq!(parsed.adapter_hidden_size, 4096);
        assert_eq!(parsed.num_layers, 2);
        assert_eq!(parsed.layer_is_window, vec![true, false]);
    }

    #[test]
    fn muse_parallel_dequant_and_attention_match_scalar_reference() {
        // 1. NVFP4 parallel dequantization (>= 65_536 elements) matches reference bit-for-bit.
        let n = 512usize;
        let k = 128usize; // 65_536 elems
        let packed: Vec<u8> = (0..(n * (k / 2)))
            .map(|i| (((i * 37) & 0x0f) | (((i * 13 + 7) & 0x0f) << 4)) as u8)
            .collect();
        let scales_e4m3: Vec<u8> = (0..(n * (k / 16)))
            .map(|i| match i % 5 {
                0 => 0x38, // 1.0
                1 => 0x3C, // 1.5
                2 => 0x20, // 0.125
                3 => 0x7F, // NaN -> 0
                _ => 0xB8, // -1.0 (verify sign preservation)
            })
            .collect();
        let nvfp4 = MuseNvfp4Weight {
            packed,
            scales_e4m3,
            weight_scale_2: 0.25,
            bias: None,
            n,
            k,
        };
        let ref_nvfp4: Vec<u16> = nvfp4
            .dequantize_f32()
            .unwrap()
            .into_iter()
            .map(f32_to_f16_clamped)
            .collect();
        let mut par_nvfp4 = vec![0u16; n * k];
        nvfp4.dequantize_f16_into(&mut par_nvfp4).unwrap();
        assert_eq!(par_nvfp4, ref_nvfp4);

        // 2. MXFP8 parallel dequantization (>= 65_536 elements) matches reference bit-for-bit.
        let weight_e4m3: Vec<u8> = (0..(n * k))
            .map(|i| {
                let b = (i * 53) as u8;
                if b == 0x7F { 0x7E } else { b }
            })
            .collect();
        let scales_e8m0: Vec<u8> = (0..(n * (k / 32)))
            .map(|i| match i % 6 {
                0 => 127, // 1.0
                1 => 125, // 0.25
                2 => 129, // 4.0
                3 => 255, // NaN -> 0
                4 => 0,   // 2^-127
                _ => 120, // 2^-7
            })
            .collect();
        let mxfp8 = MuseMxfp8Weight {
            weight_e4m3,
            scales_e8m0,
            bias: None,
            n,
            k,
        };
        let ref_mxfp8: Vec<u16> = mxfp8
            .dequantize_f32()
            .unwrap()
            .into_iter()
            .map(f32_to_f16_clamped)
            .collect();
        let mut par_mxfp8 = vec![0u16; n * k];
        mxfp8.dequantize_f16_into(&mut par_mxfp8).unwrap();
        assert_eq!(par_mxfp8, ref_mxfp8);

        // 3. Dense BF16 parallel conversion (>= 65_536 elements).
        let dense = MuseDenseWeight::Bf16 {
            data: (0..(n * k))
                .map(|i| f32_to_bf16_rne(((i % 251) as f32 - 125.0) * 0.03125))
                .collect(),
            n,
            k,
        };
        let ref_dense: Vec<u16> = match &dense {
            MuseDenseWeight::Bf16 { data, .. } => data
                .iter()
                .map(|&b| f32_to_f16_clamped(bf16_to_f32(b)))
                .collect(),
            MuseDenseWeight::F32 { .. } => unreachable!(),
        };
        let mut par_dense = vec![0u16; n * k];
        dense.to_f16_into(&mut par_dense).unwrap();
        assert_eq!(par_dense, ref_dense);

        // 4. Parallel multi-head attention (n=64, num_heads=4, head_dim=96) matches scalar path.
        let an = 64usize;
        let heads = 4usize;
        let hd = 96usize;
        let width = heads * hd;
        let q: Vec<f32> = (0..(an * width))
            .map(|i| ((i % 29) as f32 - 14.0) * 0.05)
            .collect();
        let k_in: Vec<f32> = (0..(an * width))
            .map(|i| ((i % 31) as f32 - 15.0) * 0.04)
            .collect();
        let v: Vec<f32> = (0..(an * width))
            .map(|i| ((i % 23) as f32 - 11.0) * 0.06)
            .collect();
        let xs: Vec<f32> = (0..an).map(|i| ((i % 8) + 1) as f32).collect();
        let ys: Vec<f32> = (0..an).map(|i| ((i / 8) + 1) as f32).collect();
        let angles = build_muse_rope_2d_cos_sin(&xs, &ys, hd, MUSE_VISION_ROPE_THETA).unwrap();
        let par_out = muse_bidirectional_attention_qkv_f32(
            &q,
            &k_in,
            &v,
            &xs,
            &ys,
            heads,
            hd,
            MUSE_VISION_ROPE_THETA,
        )
        .unwrap();
        let mut ref_q = vec![0.0f32; an * width];
        let mut ref_k = vec![0.0f32; an * width];
        let mut ref_v = vec![0.0f32; an * width];
        let mut ref_h = vec![0.0f32; an * width];
        run_head_attention_chunk_f32(
            &q,
            &k_in,
            &v,
            &angles,
            an,
            width,
            hd,
            0,
            1.0f32 / (hd as f32).sqrt(),
            &mut ref_q,
            &mut ref_k,
            &mut ref_v,
            &mut ref_h,
        );
        for i in 0..an {
            for h in 0..heads {
                let src = h * an * hd + i * hd;
                let dst = i * width + h * hd;
                for d in 0..hd {
                    assert!(
                        (par_out[dst + d] - ref_h[src + d]).abs() < 1e-6,
                        "mismatch at tok={i} head={h} d={d}"
                    );
                }
            }
        }
    }

    #[test]
    fn muse_ephemeral_vram_estimate_fits_tight_t10_budget() {
        let cfg = MuseVisionConfig::muse_glimmer_1_5_default();
        let req_224 = estimate_muse_ephemeral_vram_bytes(&cfg, 256);
        let req_1024 = estimate_muse_ephemeral_vram_bytes(&cfg, 4096);
        assert!(req_224 > MUSE_EPHEMERAL_SAFETY_MARGIN_BYTES);
        assert!(
            req_224 < 256 * 1024 * 1024,
            "224x224 ephemeral VRAM estimate {req_224} must be < 256 MiB"
        );
        assert!(
            req_1024 < 384 * 1024 * 1024,
            "1024x1024 (n=4096) ephemeral VRAM estimate {req_1024} must be < 384 MiB"
        );
        assert!(req_1024 > req_224);
        assert!(is_cuda_oom(&Sm75Error::Cuda {
            code: 2,
            msg: "cudaMalloc failed".to_string(),
        }));
        assert!(is_cuda_oom(&Sm75Error::Cuda {
            code: -1,
            msg: "device Out of Memory".to_string(),
        }));
        assert!(!is_cuda_oom(&Sm75Error::Vision("unrelated".to_string())));

        // Verify mock encode completes with 0 active ephemeral GPU bytes.
        let vit = MuseVisionTransformer::muse_glimmer_default(MuseVisionMode::Ephemeral).unwrap();
        let rgb = vec![128u8; 56 * 56 * 3];
        let img = from_rgb_bytes(56, 56, rgb).unwrap();
        let batch = vit.encode_images(&[img]).unwrap();
        assert_eq!(batch.num_images, 1);
        assert_eq!(vit.resident_gpu_bytes(), 0);
        assert_eq!(vit.ephemeral_active_gpu_bytes(), 0);
    }

    #[test]
    fn muse_vision_embed_cache_hit_skips_encode_and_isolates_qwen_key() {
        let mut tiny_cfg = MuseVisionConfig::muse_glimmer_1_5_default();
        tiny_cfg.num_layers = 1;
        tiny_cfg.hidden_size = 32;
        tiny_cfg.intermediate_size = 64;
        tiny_cfg.num_heads = 2;
        tiny_cfg.pos_emb_height = 2;
        tiny_cfg.pos_emb_width = 2;
        tiny_cfg.adapter_hidden_size = 16;
        tiny_cfg.out_hidden_size = 24;
        tiny_cfg.layer_is_window = vec![false];

        let h = tiny_cfg.hidden_size;
        let inter = tiny_cfg.intermediate_size;
        let pw = tiny_cfg.patch_width();
        let make_mxfp8 = |n: usize, k: usize| MuseMxfp8Weight {
            weight_e4m3: vec![0x38u8; n * k],
            scales_e8m0: vec![124u8; n * (k / 32)],
            bias: Some(vec![0.01f32; n]),
            n,
            k,
        };
        let layer = MuseVisionLayerWeights {
            norm1_weight: vec![1.0f32; h],
            norm1_bias: vec![0.0f32; h],
            q_proj: make_mxfp8(h, h),
            k_proj: make_mxfp8(h, h),
            v_proj: make_mxfp8(h, h),
            o_proj: make_mxfp8(h, h),
            norm2_weight: vec![1.0f32; h],
            norm2_bias: vec![0.0f32; h],
            mlp_fc1: MuseNvfp4Weight {
                packed: vec![0x22u8; inter * (h / 2)],
                scales_e4m3: vec![0x38u8; inter * (h / 16)],
                weight_scale_2: 0.125,
                bias: Some(vec![0.02f32; inter]),
                n: inter,
                k: h,
            },
            mlp_fc2: make_mxfp8(h, inter),
        };
        let host_weights = Arc::new(MuseVisionHostWeights {
            patch_embed_weight: MuseDenseWeight::Bf16 {
                data: vec![f32_to_bf16_rne(0.01); h * pw],
                n: h,
                k: pw,
            },
            pos_table: vec![0.02f32; 4 * h],
            ln_pre_weight: vec![1.0f32; h],
            ln_pre_bias: vec![0.0f32; h],
            ln_post_weight: vec![1.0f32; h],
            ln_post_bias: vec![0.0f32; h],
            layers: vec![layer],
            adapter_fc1: MuseDenseWeight::Bf16 {
                data: vec![f32_to_bf16_rne(0.01); 16 * (4 * h)],
                n: 16,
                k: 4 * h,
            },
            adapter_fc2: MuseDenseWeight::Bf16 {
                data: vec![f32_to_bf16_rne(0.01); 16 * 16],
                n: 16,
                k: 16,
            },
            vision_projection: MuseDenseWeight::Bf16 {
                data: vec![f32_to_bf16_rne(0.02); 24 * 16],
                n: 24,
                k: 16,
            },
        });

        let cache = Arc::new(VisionEmbedCache::new(1024 * 1024));
        let muse = MuseVisionTransformer::new(tiny_cfg.clone(), MuseVisionMode::Ephemeral)
            .unwrap()
            .with_host_weights(host_weights)
            .unwrap()
            .with_embed_cache(Arc::clone(&cache));
        assert!(muse.embed_cache().is_some());
        assert!(muse.model_tag().starts_with("muse_vit:"));

        let mut rgb = Vec::with_capacity(56 * 56 * 3);
        for px in 0..(56 * 56) {
            rgb.extend_from_slice(&[(px % 251) as u8, ((px * 3) % 251) as u8, ((px * 7) % 251) as u8]);
        }
        let img = from_rgb_bytes(56, 56, rgb).unwrap();

        // First call misses cache and runs ephemeral ViT-G/14 encode.
        let b1 = muse.encode_images_with_cache(&[img.clone()], &cache).unwrap();
        assert_eq!(cache.stats().misses, 1);
        assert_eq!(cache.stats().hits, 0);
        assert_eq!(muse.resident_gpu_bytes(), 0);
        assert_eq!(muse.ephemeral_active_gpu_bytes(), 0);

        // Qwen-style key with identical image_sha256 MUST NOT collide with Muse entry.
        let qwen_key = VisionEmbedKey::new(
            b1.mm_block_hashes[0],
            compute_muse_geom_digest(&tiny_cfg),
            "qwen3_vit:d27_h1152_o2048_g48x48:mock",
        );
        assert!(cache.get(&qwen_key).is_none());

        // Second encoder with identical model_tag and NO host weights (mock path) proves cache hit
        // skips ViT execution completely and returns the exact real-weight embeddings from b1.
        let tag = muse.model_tag();
        let no_weights = MuseVisionTransformer::new(tiny_cfg, MuseVisionMode::Ephemeral)
            .unwrap()
            .with_model_tag(tag);
        let b_hit = no_weights
            .encode_images_with_cache(&[img.clone()], &cache)
            .unwrap();
        assert_eq!(b_hit.patch_embeds_f16, b1.patch_embeds_f16);
        assert_eq!(b_hit.grid_thw, b1.grid_thw);
        assert_eq!(b_hit.tokens_per_image, b1.tokens_per_image);
        assert_eq!(b_hit.mm_block_hashes, b1.mm_block_hashes);
        assert_eq!(b_hit.mrope_pos_ids, b1.mrope_pos_ids);
        let misses_after_hit = cache.stats().misses;
        let hits_after_hit = cache.stats().hits;
        assert!(hits_after_hit >= 1);

        // Calling VisionEncoder::encode_images on the cache-attached encoder also hits cache.
        let b_trait = muse.encode_images(&[img.clone()]).unwrap();
        assert_eq!(b_trait.patch_embeds_f16, b1.patch_embeds_f16);
        assert_eq!(cache.stats().hits, hits_after_hit + 1);
        assert_eq!(cache.stats().misses, misses_after_hit);

        // Mutated pixel with stale content_hash MUST miss cache and produce different output.
        let mut img_mut = img;
        img_mut.rgb_bytes[0] ^= 0xff;
        let b_mut = muse.encode_images_with_cache(&[img_mut], &cache).unwrap();
        assert_eq!(cache.stats().misses, misses_after_hit + 1);
        assert_ne!(b_mut.patch_embeds_f16, b1.patch_embeds_f16);

        // Disabled mode rejects even when cache is warm.
        let dis = MuseVisionTransformer::muse_glimmer_default(MuseVisionMode::Disabled).unwrap();
        assert!(matches!(
            dis.encode_images_with_cache(&[], &cache),
            Err(Sm75Error::Vision(_))
        ));
    }
