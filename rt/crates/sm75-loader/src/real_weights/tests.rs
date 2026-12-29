    use super::*;
    use crate::safetensors::encode_safetensors_bytes;

    fn f32_to_bf16_le(vals: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 2);
        for &v in vals {
            let bits = (v.to_bits() >> 16) as u16;
            out.extend_from_slice(&bits.to_le_bytes());
        }
        out
    }

    #[test]
    fn bf16_to_f16_exact_rne_and_finite_clamping() {
        // Exact representable values
        assert_eq!(f32_to_f16_bits_clamped(0.0), 0x0000);
        assert_eq!(f32_to_f16_bits_clamped(-0.0), 0x8000);
        assert_eq!(f32_to_f16_bits_clamped(1.0), 0x3C00);
        assert_eq!(f32_to_f16_bits_clamped(-2.0), 0xC000);
        assert_eq!(f32_to_f16_bits_clamped(65504.0), 0x7BFF);
        assert_eq!(f32_to_f16_bits_clamped(-65504.0), 0xFBFF);

        // Overflowing BF16 / Inf / NaN values MUST clamp to finite FP16 (zero Inf/NaN!)
        assert_eq!(f32_to_f16_bits_clamped(100_000.0), 0x7BFF);
        assert_eq!(f32_to_f16_bits_clamped(-1.0e20), 0xFBFF);
        assert_eq!(f32_to_f16_bits_clamped(f32::INFINITY), 0x7BFF);
        assert_eq!(f32_to_f16_bits_clamped(f32::NEG_INFINITY), 0xFBFF);
        assert_eq!(f32_to_f16_bits_clamped(f32::NAN), 0x0000);

        // Subnormal boundaries and IEEE-754 RNE ties-to-even
        assert_eq!(f32_to_f16_bits_clamped(2.0f32.powi(-14)), 0x0400); // smallest normal
        assert_eq!(f32_to_f16_bits_clamped(2.0f32.powi(-15)), 0x0200); // half smallest normal
        assert_eq!(f32_to_f16_bits_clamped(2.0f32.powi(-24)), 0x0001); // smallest subnormal
        assert_eq!(f32_to_f16_bits_clamped(2.0f32.powi(-25)), 0x0000); // exact tie -> even (0)
        assert_eq!(f32_to_f16_bits_clamped(1.5 * 2.0f32.powi(-25)), 0x0001);

        // Normal ties-to-even: 1.0 + 2^-11 ties between 0x3C00 (even) and 0x3C01 (odd) -> 0x3C00
        assert_eq!(f32_to_f16_bits_clamped(1.0 + 2.0f32.powi(-11)), 0x3C00);
        // 1.0 + 2^-10 + 2^-11 ties between 0x3C01 (odd) and 0x3C02 (even) -> 0x3C02
        assert_eq!(
            f32_to_f16_bits_clamped(1.0 + 2.0f32.powi(-10) + 2.0f32.powi(-11)),
            0x3C02
        );

        // Batch BF16 bytes conversion & round-trip check
        let src = [-12.5f32, -0.25, 0.0, 0.125, 3.5, 131072.0, -262144.0];
        let bf16_raw = f32_to_bf16_le(&src);
        let f32_back = bf16_bytes_to_f32(&bf16_raw);
        for (a, b) in src.iter().zip(f32_back.iter()) {
            assert!((a - b).abs() < 1e-3, "bf16->f32 mismatch: {a} vs {b}");
        }
        let f16_bits = bf16_bytes_to_f16_bits(&bf16_raw);
        assert_eq!(f16_bits.len(), src.len());
        for &bits in &f16_bits {
            let v = f16_bits_to_f32(bits);
            assert!(v.is_finite(), "FP16 output must be strictly finite, got {v}");
        }
        assert_eq!(f16_bits_to_f32(f16_bits[5]), 65504.0);
        assert_eq!(f16_bits_to_f32(f16_bits[6]), -65504.0);
    }

    #[test]
    fn lazy_mmap_inspector_detects_qwen4_nvfp4_and_slices_rows() {
        let tmp_dir = std::env::temp_dir().join(format!(
            "sm75_real_weights_qwen4_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp_dir);
        std::fs::create_dir_all(&tmp_dir).unwrap();

        let embed_vals: Vec<f32> = (0..(16 * 8)).map(|i| (i as f32) * 0.01 - 0.5).collect();
        let embed_bytes = f32_to_bf16_le(&embed_vals);
        let small_bf16 = f32_to_bf16_le(&[0.1, -0.2, 0.3, -0.4, 0.5, -0.6, 0.7, -0.8]);
        let alog_f32 = [0.25f32, -0.5, 0.1, 0.0];
        let dt_bf16 = f32_to_bf16_le(&[0.5, 0.25, -0.1, 0.75]);
        let conv_bf16 = f32_to_bf16_le(&vec![0.1f32; 8 * 4]);
        let hc_norm_bf16 = f32_to_bf16_le(&vec![0.05f32; 32]);
        let hc_down_bf16 = f32_to_bf16_le(&vec![0.02f32; 4 * 32]);
        let hc_up_bf16 = f32_to_bf16_le(&vec![0.02f32; 32 * 4]);
        let hc_inj_bf16 = f32_to_bf16_le(&vec![0.1f32; 4 * 32]);
        let gate_bf16 = f32_to_bf16_le(&vec![0.1f32; 2 * 8]);

        let shard0 = encode_safetensors_bytes(
            &[
                (
                    "model.language_model.embed_tokens.weight",
                    SafeDType::BF16,
                    &[16, 8],
                    &embed_bytes,
                ),
                (
                    "lm_head.weight",
                    SafeDType::BF16,
                    &[16, 8],
                    &embed_bytes,
                ),
                (
                    "model.language_model.layers.0.linear_attn.in_proj_qkv.weight",
                    SafeDType::BF16,
                    &[8, 1],
                    &small_bf16,
                ),
                (
                    "model.language_model.layers.0.linear_attn.A_log",
                    SafeDType::F32,
                    &[4],
                    bytemuck::cast_slice(&alog_f32),
                ),
                (
                    "model.language_model.layers.0.linear_attn.dt_bias",
                    SafeDType::BF16,
                    &[4],
                    &dt_bf16,
                ),
                (
                    "model.language_model.layers.0.linear_attn.conv1d.weight",
                    SafeDType::BF16,
                    &[8, 1, 4],
                    &conv_bf16,
                ),
                (
                    "model.language_model.layers.0.linear_attn.out_proj.weight",
                    SafeDType::BF16,
                    &[8, 1],
                    &small_bf16,
                ),
                (
                    "model.language_model.layers.0.attn_hyper_connection.hc_norm.weight",
                    SafeDType::BF16,
                    &[32],
                    &hc_norm_bf16,
                ),
                (
                    "model.language_model.layers.0.attn_hyper_connection.input_mix_weight_down.weight",
                    SafeDType::BF16,
                    &[4, 32],
                    &hc_down_bf16,
                ),
                (
                    "model.language_model.layers.0.attn_hyper_connection.input_mix_weight_up.weight",
                    SafeDType::BF16,
                    &[32, 4],
                    &hc_up_bf16,
                ),
                (
                    "model.language_model.layers.0.attn_hyper_connection.block_inject_weight.weight",
                    SafeDType::BF16,
                    &[4, 32],
                    &hc_inj_bf16,
                ),
                (
                    "model.language_model.layers.0.mlp.gate.weight",
                    SafeDType::BF16,
                    &[2, 8],
                    &gate_bf16,
                ),
            ],
            None,
        );

        let exp_u8 = vec![0x21u8; 8 * 4];
        let exp_sc = vec![0x38u8; 8];
        let exp_s2 = [0.5f32];
        let ple_shard = vec![0x38u8; 16 * 8];
        let vis_pos = f32_to_bf16_le(&vec![0.05f32; 16 * 8]);

        let shard1 = encode_safetensors_bytes(
            &[
                (
                    "model.language_model.layers.0.mlp.experts.0.gate_proj.weight",
                    SafeDType::U8,
                    &[8, 4],
                    &exp_u8,
                ),
                (
                    "model.language_model.layers.0.mlp.experts.0.gate_proj.weight_scale",
                    SafeDType::F8E4M3,
                    &[8, 1],
                    &exp_sc,
                ),
                (
                    "model.language_model.layers.0.mlp.experts.0.gate_proj.weight_scale_2",
                    SafeDType::F32,
                    &[],
                    bytemuck::cast_slice(&exp_s2),
                ),
                (
                    "model.language_model.layers.0.mlp.experts.0.up_proj.weight",
                    SafeDType::U8,
                    &[8, 4],
                    &exp_u8,
                ),
                (
                    "model.language_model.layers.0.mlp.experts.0.down_proj.weight",
                    SafeDType::U8,
                    &[8, 4],
                    &exp_u8,
                ),
                (
                    "model.language_model.layers.0.mlp.experts.1.gate_proj.weight",
                    SafeDType::U8,
                    &[8, 4],
                    &exp_u8,
                ),
                (
                    "model.language_model.layers.1.ple.conv1d.weight",
                    SafeDType::BF16,
                    &[8, 1, 4],
                    &conv_bf16,
                ),
                (
                    "model.language_model.layers.1.ple.key_proj.weight",
                    SafeDType::BF16,
                    &[8, 1],
                    &small_bf16,
                ),
                (
                    "model.language_model.layers.1.ple.value_proj.weight",
                    SafeDType::BF16,
                    &[8, 1],
                    &small_bf16,
                ),
                (
                    "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight",
                    SafeDType::F8E4M3,
                    &[16, 8],
                    &ple_shard,
                ),
                (
                    "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_1.weight",
                    SafeDType::F8E4M3,
                    &[16, 8],
                    &ple_shard,
                ),
                (
                    "model.language_model.layers.3.self_attn.q_proj.weight",
                    SafeDType::BF16,
                    &[8, 1],
                    &small_bf16,
                ),
                (
                    "model.language_model.layers.3.self_attn.k_proj.weight",
                    SafeDType::BF16,
                    &[8, 1],
                    &small_bf16,
                ),
                (
                    "model.language_model.layers.3.self_attn.v_proj.weight",
                    SafeDType::BF16,
                    &[8, 1],
                    &small_bf16,
                ),
                (
                    "model.language_model.layers.3.self_attn.o_proj.weight",
                    SafeDType::BF16,
                    &[8, 1],
                    &small_bf16,
                ),
                (
                    "model.language_model.layers.3.self_attn.index_qk_proj.weight",
                    SafeDType::BF16,
                    &[8, 1],
                    &small_bf16,
                ),
                (
                    "model.visual.pos_embed.weight",
                    SafeDType::BF16,
                    &[16, 8],
                    &vis_pos,
                ),
                (
                    "model.visual.blocks.0.attn.qkv.weight",
                    SafeDType::BF16,
                    &[8, 1],
                    &small_bf16,
                ),
            ],
            None,
        );

        let f0 = "model-00001-of-00002.safetensors";
        let f1 = "model-00002-of-00002.safetensors";
        std::fs::write(tmp_dir.join(f0), &shard0).unwrap();
        std::fs::write(tmp_dir.join(f1), &shard1).unwrap();

        let s0_parsed = SafetensorsShard::from_bytes(f0, shard0).unwrap();
        let s1_parsed = SafetensorsShard::from_bytes(f1, shard1).unwrap();
        let mut wmap = serde_json::Map::new();
        for n in s0_parsed.tensor_names() {
            wmap.insert(n.to_string(), serde_json::Value::String(f0.to_string()));
        }
        for n in s1_parsed.tensor_names() {
            wmap.insert(n.to_string(), serde_json::Value::String(f1.to_string()));
        }
        let idx_doc = serde_json::json!({
            "metadata": {"total_size": 1024},
            "weight_map": wmap,
        });
        std::fs::write(
            tmp_dir.join("model.safetensors.index.json"),
            serde_json::to_string_pretty(&idx_doc).unwrap(),
        )
        .unwrap();

        let insp = RealCheckpointInspector::open(&tmp_dir).unwrap();
        assert_eq!(insp.shard_count(), 2);
        assert_eq!(insp.tensor_count(), 30);
        // Lazy guarantee: ZERO shards mmapped on open()!
        assert_eq!(insp.loaded_shard_count(), 0);

        // Partial row slice from shard 0 maps ONLY shard 0.
        let (rows_f16, rows_shape) = insp
            .read_tensor_rows_as_f16("model.language_model.embed_tokens.weight", 4)
            .unwrap();
        assert_eq!(insp.loaded_shard_count(), 1);
        assert_eq!(rows_shape, vec![4, 8]);
        assert_eq!(rows_f16.len(), 32);
        assert!((f16_bits_to_f32(rows_f16[0]) - (-0.5)).abs() < 1e-2);

        // Full arch detection verifies Qwen4Nvfp4 with zero missing expected tensors.
        let det = insp.detect_model_arch();
        assert_eq!(det.kind, CheckpointKind::Qwen4Nvfp4);
        assert_eq!(det.lm_prefix, "model.language_model.");
        assert_eq!(det.num_layers, 3); // layers 0, 1, 3
        assert_eq!(det.num_experts, 2);
        assert_eq!(det.ple_layer_index, Some(1));
        assert_eq!(det.ple_shard_count, 2);
        assert_eq!(det.ple_engram_total_bytes, 256);
        assert!(det.has_hc_gated_residual);
        assert!(det.has_qsa_layer3);
        assert!(det.has_vision_encoder);
        assert_eq!(det.vision_block_count, 1);
        assert_eq!(det.vision_pos_embed_shape, Some(vec![16, 8]));
        assert!(
            det.layer_binding_summary.missing_expected_tensors.is_empty(),
            "missing: {:?}",
            det.layer_binding_summary.missing_expected_tensors
        );

        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn lazy_mmap_inspector_detects_qwen38_fp8() {
        let tmp_dir = std::env::temp_dir().join(format!(
            "sm75_real_weights_qwen38_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp_dir);
        std::fs::create_dir_all(&tmp_dir).unwrap();

        let embed_bf16 = f32_to_bf16_le(&vec![0.1f32; 8 * 8]);
        let fp8_w = vec![0x38u8; 8 * 8];
        let sinv_bf16 = f32_to_bf16_le(&[0.5f32]);
        let alog_f32 = [0.2f32; 4];
        let dt_bf16 = f32_to_bf16_le(&[0.3f32; 4]);
        let conv_bf16 = f32_to_bf16_le(&vec![0.1f32; 8 * 4]);
        let pos_bf16 = f32_to_bf16_le(&vec![0.02f32; 16 * 8]);

        let shard = encode_safetensors_bytes(
            &[
                (
                    "model.language_model.embed_tokens.weight",
                    SafeDType::BF16,
                    &[8, 8],
                    &embed_bf16,
                ),
                (
                    "model.language_model.layers.0.linear_attn.in_proj_qkv.weight",
                    SafeDType::F8E4M3,
                    &[8, 8],
                    &fp8_w,
                ),
                (
                    "model.language_model.layers.0.linear_attn.in_proj_qkv.weight_scale_inv",
                    SafeDType::BF16,
                    &[1, 1],
                    &sinv_bf16,
                ),
                (
                    "model.language_model.layers.0.linear_attn.A_log",
                    SafeDType::F32,
                    &[4],
                    bytemuck::cast_slice(&alog_f32),
                ),
                (
                    "model.language_model.layers.0.linear_attn.dt_bias",
                    SafeDType::BF16,
                    &[4],
                    &dt_bf16,
                ),
                (
                    "model.language_model.layers.0.linear_attn.conv1d.weight",
                    SafeDType::BF16,
                    &[8, 1, 4],
                    &conv_bf16,
                ),
                (
                    "model.language_model.layers.0.linear_attn.out_proj.weight",
                    SafeDType::F8E4M3,
                    &[8, 8],
                    &fp8_w,
                ),
                (
                    "model.language_model.layers.3.self_attn.q_proj.weight",
                    SafeDType::F8E4M3,
                    &[8, 8],
                    &fp8_w,
                ),
                (
                    "model.visual.pos_embed.weight",
                    SafeDType::BF16,
                    &[16, 8],
                    &pos_bf16,
                ),
                (
                    "model.visual.blocks.0.attn.qkv.weight",
                    SafeDType::BF16,
                    &[8, 8],
                    &embed_bf16,
                ),
            ],
            None,
        );
        std::fs::write(tmp_dir.join("model.safetensors"), &shard).unwrap();

        let insp = RealCheckpointInspector::open(&tmp_dir).unwrap();
        let det = insp.detect_model_arch();
        assert_eq!(det.kind, CheckpointKind::Qwen38Fp8);
        assert!(!det.has_moe_experts);
        assert!(det.has_gdn_layer0);
        assert_eq!(det.dense_weight_dtype, Some(SafeDType::F8E4M3));
        assert!(det.has_vision_encoder);
        assert_eq!(det.vision_pos_embed_shape, Some(vec![16, 8]));
        assert!(det.layer_binding_summary.missing_expected_tensors.is_empty());

        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn humming_nvfp4_weight_scale_8x8_block_transpose_matches_humming() {
        // Shape [N=64, G=2] -> [G=2, N=64] with 8x8 transpose inside each 64-byte tile.
        let mut src = vec![0u8; 64 * 2];
        for n in 0..64usize {
            src[n * 2] = n as u8;
            src[n * 2 + 1] = (100 + n) as u8;
        }
        let dst = transform_humming_nvfp4_weight_scale(&src, 64, 2).unwrap();
        assert_eq!(dst.len(), 128);
        // First 8 entries of g=0 are [0, 8, 16, 24, 32, 40, 48, 56]
        assert_eq!(&dst[0..8], &[0, 8, 16, 24, 32, 40, 48, 56]);
        // Second 8 entries of g=0 are [1, 9, 17, 25, 33, 41, 49, 57]
        assert_eq!(&dst[8..16], &[1, 9, 17, 25, 33, 41, 49, 57]);
        // First 8 entries of g=1 are [100, 108, 116, 124, 132, 140, 148, 156]
        assert_eq!(&dst[64..72], &[100, 108, 116, 124, 132, 140, 148, 156]);
    }

    #[test]
    fn zero_alloc_shard_view_raw_slice_and_mtp_detection() {
        let tmp_dir = std::env::temp_dir().join(format!(
            "sm75_real_weights_mtp_slice_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp_dir);
        std::fs::create_dir_all(&tmp_dir).unwrap();

        let ple_bytes: Vec<u8> = (0..64u8).collect();
        let mtp_bf16 = f32_to_bf16_le(&[0.5, -0.5, 0.25, -0.25]);
        let shard = encode_safetensors_bytes(
            &[
                (
                    "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight",
                    SafeDType::F8E4M3,
                    &[8, 8],
                    &ple_bytes,
                ),
                (
                    "mtp.layers.0.self_attn.q_proj.weight",
                    SafeDType::BF16,
                    &[2, 2],
                    &mtp_bf16,
                ),
            ],
            None,
        );
        std::fs::write(tmp_dir.join("model.safetensors"), &shard).unwrap();

        let insp = RealCheckpointInspector::open(&tmp_dir).unwrap();
        let det = insp.detect_model_arch();
        assert!(det.has_mtp);
        assert_eq!(det.mtp_prefix.as_deref(), Some("mtp."));

        let (file_idx, off, len, dtype) = insp
            .resolve_shard_view(
                "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight",
            )
            .unwrap();
        assert_eq!(len, 64);
        assert_eq!(dtype, SafeDType::F8E4M3);
        assert_eq!(insp.shard_bytes_at(file_idx, off, len), &ple_bytes[..]);
        assert_eq!(insp.shard_bytes_at(file_idx, off + 16, 8), &ple_bytes[16..24]);

        let raw = insp
            .resolve_raw_tensor_slice(
                "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight",
            )
            .unwrap();
        assert_eq!(raw.len, 64);
        assert_eq!(raw.dtype, SafeDType::F8E4M3);
        assert_eq!(raw.shape, vec![8, 8]);
        assert_eq!(unsafe { raw.as_bytes() }, &ple_bytes[..]);

        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn lazy_mmap_inspector_detects_muse_glimmer_nvfp4_and_flags_non_nvfp4() {
        let tmp_dir = std::env::temp_dir().join(format!(
            "sm75_real_weights_muse_nvfp4_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp_dir);
        std::fs::create_dir_all(&tmp_dir).unwrap();

        let embed_bf16 = f32_to_bf16_le(&vec![0.1f32; 8 * 8]);
        let gate_bf16 = f32_to_bf16_le(&vec![0.05f32; 8 * 8]);
        let nvfp4_w = vec![0x21u8; 8 * 4];
        let nvfp4_s = vec![0x38u8; 8];
        let nvfp4_s2 = [0.5f32];
        let shard = encode_safetensors_bytes(
            &[
                (
                    "model.language_model.embed_tokens.weight",
                    SafeDType::BF16,
                    &[8, 8],
                    &embed_bf16,
                ),
                (
                    "model.language_model.layers.0.self_attn.gate_proj.weight",
                    SafeDType::BF16,
                    &[8, 8],
                    &gate_bf16,
                ),
                (
                    "model.language_model.layers.0.self_attn.q_proj.weight",
                    SafeDType::U8,
                    &[8, 4],
                    &nvfp4_w,
                ),
                (
                    "model.language_model.layers.0.mlp.gate_proj.weight",
                    SafeDType::U8,
                    &[8, 4],
                    &nvfp4_w,
                ),
                (
                    "model.language_model.layers.0.mlp.gate_proj.weight_scale",
                    SafeDType::F8E4M3,
                    &[8, 1],
                    &nvfp4_s,
                ),
                (
                    "model.language_model.layers.0.mlp.gate_proj.weight_scale_2",
                    SafeDType::F32,
                    &[],
                    bytemuck::cast_slice(&nvfp4_s2),
                ),
            ],
            None,
        );
        std::fs::write(tmp_dir.join("model.safetensors"), &shard).unwrap();

        let cfg_nvfp4 = serde_json::json!({
            "architectures": ["MuseGlimmerForConditionalGeneration"],
            "model_type": "muse_glimmer",
            "quantization_config": {
                "quant_method": "modelopt",
                "quantized_layers": {
                    "model.language_model.layers.0.mlp.gate_proj": {"quant_algo": "W4A16_NVFP4"},
                    "model.language_model.layers.0.self_attn.q_proj": "NVFP4"
                }
            }
        });
        std::fs::write(
            tmp_dir.join("config.json"),
            serde_json::to_string(&cfg_nvfp4).unwrap(),
        )
        .unwrap();

        let insp = RealCheckpointInspector::open(&tmp_dir).unwrap();
        let det = insp.detect_model_arch();
        assert_eq!(det.kind, CheckpointKind::MuseGlimmerNvfp4);
        assert!(det.kind.is_muse_glimmer());
        assert!(det.kind.uses_nvfp4_weights());
        assert_eq!(det.kind.as_str(), "muse_glimmer_nvfp4");
        assert!(det.layer_binding_summary.missing_expected_tensors.is_empty());

        // Non-NVFP4 Muse-Glimmer checkpoint (e.g. FP8) must NOT be misclassified as MuseGlimmerNvfp4.
        let cfg_fp8 = serde_json::json!({
            "architectures": ["MuseGlimmerForConditionalGeneration"],
            "model_type": "muse_glimmer",
            "quantization_config": {
                "quant_method": "fp8"
            }
        });
        std::fs::write(
            tmp_dir.join("config.json"),
            serde_json::to_string(&cfg_fp8).unwrap(),
        )
        .unwrap();
        let det_fp8 = insp.detect_model_arch();
        assert_eq!(det_fp8.kind, CheckpointKind::Unknown);
        assert!(!det_fp8.layer_binding_summary.missing_expected_tensors.is_empty());

        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn lazy_mmap_inspector_detects_muse_glimmer_vision_tower() {
        let tmp_dir = std::env::temp_dir().join(format!(
            "sm75_real_weights_muse_vision_tower_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp_dir);
        std::fs::create_dir_all(&tmp_dir).unwrap();

        let bf16 = f32_to_bf16_le(&vec![0.05f32; 8 * 8]);
        let shard = encode_safetensors_bytes(
            &[
                (
                    "model.language_model.embed_tokens.weight",
                    SafeDType::BF16,
                    &[8, 8],
                    &bf16,
                ),
                (
                    "model.language_model.layers.0.self_attn.gate_proj.weight",
                    SafeDType::BF16,
                    &[8, 8],
                    &bf16,
                ),
                (
                    "model.vision_tower.patch_embedder.proj.weight",
                    SafeDType::BF16,
                    &[8, 8],
                    &bf16,
                ),
                (
                    "model.vision_tower.layers.0.self_attn.q_proj.weight",
                    SafeDType::BF16,
                    &[8, 8],
                    &bf16,
                ),
                (
                    "model.vision_adapter.fc1.weight",
                    SafeDType::BF16,
                    &[8, 8],
                    &bf16,
                ),
                (
                    "model.vision_projection.weight",
                    SafeDType::BF16,
                    &[8, 8],
                    &bf16,
                ),
            ],
            None,
        );
        std::fs::write(tmp_dir.join("model.safetensors"), &shard).unwrap();

        let cfg_nvfp4 = serde_json::json!({
            "architectures": ["MuseGlimmerForConditionalGeneration"],
            "model_type": "muse_glimmer",
            "quantization_config": {
                "quant_method": "modelopt",
                "quantized_layers": {
                    "model.language_model.layers.0.mlp.gate_proj": {"quant_algo": "W4A16_NVFP4"}
                }
            }
        });
        std::fs::write(
            tmp_dir.join("config.json"),
            serde_json::to_string(&cfg_nvfp4).unwrap(),
        )
        .unwrap();

        let insp = RealCheckpointInspector::open(&tmp_dir).unwrap();
        let det = insp.detect_model_arch();
        assert_eq!(det.kind, CheckpointKind::MuseGlimmerNvfp4);
        assert_eq!(det.visual_prefix.as_deref(), Some("model.vision_tower."));
        assert!(det.has_vision_encoder);
        assert_eq!(det.vision_block_count, 1);
        assert!(det.layer_binding_summary.missing_expected_tensors.is_empty());

        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn probe_audio_tower_presence_distinguishes_vision_only_and_audio_checkpoints() {
        let base = std::env::temp_dir().join(format!(
            "sm75_probe_audio_tower_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&base);

        // 1. Qwen4-35B-A3B vision-only checkpoint (audio_token_id: null, no audio tensors) -> false
        let vis_dir = base.join("qwen4_vision_only");
        std::fs::create_dir_all(&vis_dir).unwrap();
        let vis_cfg = serde_json::json!({
            "model_type": "qwen4_moe",
            "audio_token_id": null,
            "audio_config": null,
            "vision_config": {"depth": 27}
        });
        std::fs::write(
            vis_dir.join("config.json"),
            serde_json::to_string(&vis_cfg).unwrap(),
        )
        .unwrap();
        let vis_idx = serde_json::json!({
            "metadata": {"total_size": 128},
            "weight_map": {
                "model.language_model.embed_tokens.weight": "model-00001.safetensors",
                "model.visual.blocks.0.attn.qkv.weight": "model-00001.safetensors",
                "mtp.layers.0.self_attn.q_proj.weight": "model-00001.safetensors",
                "lm_head.weight": "model-00001.safetensors"
            }
        });
        std::fs::write(
            vis_dir.join("model.safetensors.index.json"),
            serde_json::to_string(&vis_idx).unwrap(),
        )
        .unwrap();
        assert!(!probe_audio_tower_presence(&vis_dir));

        // 2. Audio checkpoint via non-null JSON object `audio_config` in config.json -> true
        let cfg_obj_dir = base.join("omni_audio_config");
        std::fs::create_dir_all(&cfg_obj_dir).unwrap();
        let audio_cfg = serde_json::json!({
            "model_type": "qwen_omni",
            "audio_config": {"d_model": 1280, "encoder_layers": 32},
            "audio_token_id": null
        });
        std::fs::write(
            cfg_obj_dir.join("config.json"),
            serde_json::to_string(&audio_cfg).unwrap(),
        )
        .unwrap();
        assert!(probe_audio_tower_presence(&cfg_obj_dir));

        // 3. Audio checkpoint via numeric `audio_token_id` in config.json -> true
        let cfg_tok_dir = base.join("omni_audio_token_id");
        std::fs::create_dir_all(&cfg_tok_dir).unwrap();
        let audio_tok_cfg = serde_json::json!({
            "model_type": "qwen_omni",
            "audio_token_id": 248058
        });
        std::fs::write(
            cfg_tok_dir.join("config.json"),
            serde_json::to_string(&audio_tok_cfg).unwrap(),
        )
        .unwrap();
        assert!(probe_audio_tower_presence(&cfg_tok_dir));

        // 4. Audio checkpoint via sharded index tensor key prefix (`thinker.audio_tower.*`) -> true
        let idx_audio_dir = base.join("omni_index_audio");
        std::fs::create_dir_all(&idx_audio_dir).unwrap();
        std::fs::write(
            idx_audio_dir.join("config.json"),
            serde_json::to_string(&vis_cfg).unwrap(),
        )
        .unwrap();
        let audio_idx = serde_json::json!({
            "weight_map": {
                "model.language_model.embed_tokens.weight": "model-00001.safetensors",
                "thinker.audio_tower.conv1.weight": "model-00002.safetensors"
            }
        });
        std::fs::write(
            idx_audio_dir.join("model.safetensors.index.json"),
            serde_json::to_string(&audio_idx).unwrap(),
        )
        .unwrap();
        assert!(probe_audio_tower_presence(&idx_audio_dir));

        // 5. Single `model.safetensors` header check: audio prefix -> true, vision-only -> false
        let single_audio_dir = base.join("single_audio");
        std::fs::create_dir_all(&single_audio_dir).unwrap();
        let dummy_bf16 = f32_to_bf16_le(&[0.1, 0.2, 0.3, 0.4]);
        let audio_shard = encode_safetensors_bytes(
            &[(
                "model.audio_tower.layers.0.self_attn.q_proj.weight",
                SafeDType::BF16,
                &[2, 2],
                &dummy_bf16,
            )],
            None,
        );
        std::fs::write(single_audio_dir.join("model.safetensors"), &audio_shard).unwrap();
        assert!(probe_audio_tower_presence(&single_audio_dir));

        let single_vis_dir = base.join("single_vision_only");
        std::fs::create_dir_all(&single_vis_dir).unwrap();
        let vis_shard = encode_safetensors_bytes(
            &[(
                "model.visual.blocks.0.attn.qkv.weight",
                SafeDType::BF16,
                &[2, 2],
                &dummy_bf16,
            )],
            None,
        );
        std::fs::write(single_vis_dir.join("model.safetensors"), &vis_shard).unwrap();
        assert!(!probe_audio_tower_presence(&single_vis_dir));

        let _ = std::fs::remove_dir_all(&base);
    }
