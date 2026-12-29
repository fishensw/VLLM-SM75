    use super::*;
    use sm75_loader::encode_safetensors_bytes;

    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn gpu_drafter_types_are_send_and_sync() {
        assert_send_sync::<Qwen4SpecDrafterGpu>();
        assert_send_sync::<Qwen4DFlash2GpuDrafter>();
        assert_send_sync::<Qwen4MtpGpuDrafter>();
        assert_send_sync::<Qwen38DSparkGpuDrafter>();
        assert_send_sync::<Qwen38MtpGpuDrafter>();
        assert_send_sync::<MtpGpuDrafter>();
        assert_send_sync::<Qwen38SpecDrafterGpu>();
        assert_send_sync::<MuseSpecDrafterGpu>();
        assert_send_sync::<SharedTargetLmHead>();
        assert_send_sync::<SharedTargetNvfp4Embed>();
    }

    #[test]
    fn drafter_none_variant_reports_inactive_defaults() {
        let mut d_none = Qwen4SpecDrafterGpu::None;
        assert!(!d_none.is_active());
        assert_eq!(d_none.num_spec_tokens(), 0);
        assert_eq!(d_none.weights_vram_bytes(), 0);
        assert!(!d_none.needs_dflash_aux());
        assert!(!d_none.needs_mtp_multi_hidden());
        d_none.reset_seq_slot(0);

        let mut q38_none = Qwen38SpecDrafterGpu::None;
        assert!(!q38_none.is_active());
        assert_eq!(q38_none.num_spec_tokens(), 0);
        assert_eq!(q38_none.weights_vram_bytes(), 0);
        assert!(!q38_none.needs_dspark_aux());
        assert!(!q38_none.needs_mtp_hidden());
        q38_none.reset_seq_slot(0);

        let mut muse_none = MuseSpecDrafterGpu::None;
        assert!(!muse_none.is_active());
        assert_eq!(muse_none.num_spec_tokens(), 0);
        assert_eq!(muse_none.weights_vram_bytes(), 0);
        assert!(!muse_none.needs_dflash_aux());
        assert!(muse_none.target_layer_ids().is_empty());
        muse_none.reset_seq_slot(0);
        muse_none.rollback_uncommitted(&[0], &[2]).unwrap();
    }

    #[test]
    fn muse_gpu_drafter_rejects_mtp_and_dspark_with_dflash2_guidance() {
        let rt = CudaRuntime::new_mock(1, 16 * 1024 * 1024 * 1024);
        let cfg_mtp = Sm75Config {
            arch: ModelArch::MuseGlimmer15_30B,
            spec_mode: SpecMode::Mtp { num_spec_tokens: 4 },
            ..Sm75Config::default()
        };
        let mtp_err = MtpGpuDrafter::load(&cfg_mtp, 4, 0, 1, 0, &rt, 4)
            .expect_err("MtpGpuDrafter must reject Muse");
        assert!(mtp_err.to_string().contains("DFlash-2"));

        let muse_mtp_err = MuseSpecDrafterGpu::load_for_config(&cfg_mtp, 0, 1, 0, &rt, None, 56, 4)
            .expect_err("MuseSpecDrafterGpu must reject MTP");
        assert!(muse_mtp_err.to_string().contains("DFlash-2"));

        let cfg_off = Sm75Config {
            arch: ModelArch::MuseGlimmer15_30B,
            spec_mode: SpecMode::Off,
            ..Sm75Config::default()
        };
        let off = MuseSpecDrafterGpu::load_for_config(&cfg_off, 0, 1, 0, &rt, None, 56, 4).unwrap();
        assert!(!off.is_active());
    }

    #[test]
    fn dspark_gpu_drafter_loads_synthetic_5l_qwen3_checkpoint_and_calibrates_confidence() {
        let tmp_dir = std::env::temp_dir().join(format!(
            "sm75_dspark_gpu_drafter_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp_dir);
        std::fs::create_dir_all(&tmp_dir).unwrap();

        let h = 128usize;
        let q_h = 4usize;
        let kv_h = 2usize;
        let hd = 64usize;
        let inter = 256usize;
        let cfg_json = format!(
            r#"{{
                "model_type": "qwen3",
                "architectures": ["Qwen3ForCausalLM"],
                "num_hidden_layers": 5,
                "hidden_size": {h},
                "num_attention_heads": {q_h},
                "num_key_value_heads": {kv_h},
                "head_dim": {hd},
                "intermediate_size": {inter},
                "rms_norm_eps": 1e-6,
                "rope_theta": 1000000.0,
                "dspark_config": {{
                    "block_size": 7,
                    "mask_token_id": 248070,
                    "target_layer_ids": [5, 19, 33, 47, 61],
                    "confidence_head_alpha": 1.0,
                    "markov_rank": 256
                }}
            }}"#
        );
        std::fs::write(tmp_dir.join("config.json"), cfg_json).unwrap();

        let ones_h: Vec<u16> = vec![f32_to_f16_bits_clamped(1.0); h];
        let ones_hd: Vec<u16> = vec![f32_to_f16_bits_clamped(1.0); hd];
        let small_fc: Vec<u16> = vec![f32_to_f16_bits_clamped(0.01); h * (5 * h)];
        let small_q: Vec<u16> = vec![f32_to_f16_bits_clamped(0.01); (q_h * hd) * h];
        let small_kv: Vec<u16> = vec![f32_to_f16_bits_clamped(0.01); (kv_h * hd) * h];
        let small_o: Vec<u16> = vec![f32_to_f16_bits_clamped(0.01); h * (q_h * hd)];
        let small_mlp_u: Vec<u16> = vec![f32_to_f16_bits_clamped(0.01); inter * h];
        let small_mlp_d: Vec<u16> = vec![f32_to_f16_bits_clamped(0.01); h * inter];
        let conf_w: Vec<u16> = vec![f32_to_f16_bits_clamped(0.05); h];

        let mut owned: Vec<(String, Vec<usize>, Vec<u8>)> = Vec::new();
        owned.push((
            "fc.weight".to_string(),
            vec![h, 5 * h],
            bytemuck::cast_slice(&small_fc).to_vec(),
        ));
        owned.push((
            "hidden_norm.weight".to_string(),
            vec![h],
            bytemuck::cast_slice(&ones_h).to_vec(),
        ));
        owned.push((
            "model.norm.weight".to_string(),
            vec![h],
            bytemuck::cast_slice(&ones_h).to_vec(),
        ));
        owned.push((
            "confidence_head.weight".to_string(),
            vec![1, h],
            bytemuck::cast_slice(&conf_w).to_vec(),
        ));
        for l in 0..5usize {
            let p = format!("model.layers.{l}.");
            owned.push((
                format!("{p}input_layernorm.weight"),
                vec![h],
                bytemuck::cast_slice(&ones_h).to_vec(),
            ));
            owned.push((
                format!("{p}self_attn.q_proj.weight"),
                vec![q_h * hd, h],
                bytemuck::cast_slice(&small_q).to_vec(),
            ));
            owned.push((
                format!("{p}self_attn.k_proj.weight"),
                vec![kv_h * hd, h],
                bytemuck::cast_slice(&small_kv).to_vec(),
            ));
            owned.push((
                format!("{p}self_attn.v_proj.weight"),
                vec![kv_h * hd, h],
                bytemuck::cast_slice(&small_kv).to_vec(),
            ));
            owned.push((
                format!("{p}self_attn.q_norm.weight"),
                vec![hd],
                bytemuck::cast_slice(&ones_hd).to_vec(),
            ));
            owned.push((
                format!("{p}self_attn.k_norm.weight"),
                vec![hd],
                bytemuck::cast_slice(&ones_hd).to_vec(),
            ));
            owned.push((
                format!("{p}self_attn.o_proj.weight"),
                vec![h, q_h * hd],
                bytemuck::cast_slice(&small_o).to_vec(),
            ));
            owned.push((
                format!("{p}post_attention_layernorm.weight"),
                vec![h],
                bytemuck::cast_slice(&ones_h).to_vec(),
            ));
            owned.push((
                format!("{p}mlp.gate_proj.weight"),
                vec![inter, h],
                bytemuck::cast_slice(&small_mlp_u).to_vec(),
            ));
            owned.push((
                format!("{p}mlp.up_proj.weight"),
                vec![inter, h],
                bytemuck::cast_slice(&small_mlp_u).to_vec(),
            ));
            owned.push((
                format!("{p}mlp.down_proj.weight"),
                vec![h, inter],
                bytemuck::cast_slice(&small_mlp_d).to_vec(),
            ));
        }

        let entries: Vec<(&str, SafeDType, &[usize], &[u8])> = owned
            .iter()
            .map(|(n, s, b)| (n.as_str(), SafeDType::F16, s.as_slice(), b.as_slice()))
            .collect();
        let st_bytes = encode_safetensors_bytes(&entries, None);
        std::fs::write(tmp_dir.join("model.safetensors"), &st_bytes).unwrap();

        let runtime = CudaRuntime::new_mock(2, 16 * 1024 * 1024 * 1024);
        let mut drafter = Qwen38DSparkGpuDrafter::load_with_quant(
            tmp_dir.to_str().unwrap(),
            7,
            7,
            1.0,
            256,
            0,
            2,
            0,
            &runtime,
            4,
            DenseQuantMode::Fp16,
            DEFAULT_INT8_SQNR_MIN_DB,
            false,
            56,
        )
        .unwrap();

        assert_eq!(drafter.num_spec_tokens(), 7);
        assert_eq!(drafter.block_size(), 7);
        assert_eq!(drafter.num_layers(), 5);
        assert_eq!(drafter.hidden_size(), h);
        assert_eq!(drafter.target_layer_ids(), &DSPARK_TARGET_LAYERS);
        assert!(drafter.weights_vram_bytes() > 0);
        assert!(drafter.has_confidence_head());

        let c_hi = drafter.calibrated_confidence(0.92, 0);
        let c_lo = drafter.calibrated_confidence(0.12, 5);
        assert!(c_hi > 0.8 && c_lo < 0.2, "c_hi={c_hi}, c_lo={c_lo}");
        drafter.reset_seq_slot(0);

        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn mtp_gpu_drafter_loads_qwen38_dense_mtp_layer_for_mtp3_and_mtp4() {
        let tmp_dir = std::env::temp_dir().join(format!(
            "sm75_qwen38_mtp_gpu_drafter_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp_dir);
        std::fs::create_dir_all(&tmp_dir).unwrap();

        let h = 128usize;
        let q_h = 4usize;
        let kv_h = 2usize;
        let hd = 64usize;
        let inter = 256usize;
        let cfg_json = format!(
            r#"{{
                "model_type": "qwen3_next",
                "hidden_size": {h},
                "num_hidden_layers": 64,
                "num_attention_heads": {q_h},
                "num_key_value_heads": {kv_h},
                "head_dim": {hd},
                "intermediate_size": {inter},
                "rms_norm_eps": 1e-6,
                "rope_theta": 10000000.0
            }}"#
        );
        std::fs::write(tmp_dir.join("config.json"), cfg_json).unwrap();

        let ones_h: Vec<u16> = vec![f32_to_f16_bits_clamped(0.0); h];
        let ones_hd: Vec<u16> = vec![f32_to_f16_bits_clamped(0.0); hd];
        let small_fc: Vec<u16> = vec![f32_to_f16_bits_clamped(0.01); h * (2 * h)];
        let small_qg: Vec<u16> = vec![f32_to_f16_bits_clamped(0.01); (2 * q_h * hd) * h];
        let small_kv: Vec<u16> = vec![f32_to_f16_bits_clamped(0.01); (kv_h * hd) * h];
        let small_o: Vec<u16> = vec![f32_to_f16_bits_clamped(0.01); h * (q_h * hd)];
        let small_mlp_u: Vec<u16> = vec![f32_to_f16_bits_clamped(0.01); inter * h];
        let small_mlp_d: Vec<u16> = vec![f32_to_f16_bits_clamped(0.01); h * inter];

        let owned: Vec<(String, Vec<usize>, Vec<u8>)> = vec![
            (
                "mtp.pre_fc_norm_embedding.weight".to_string(),
                vec![h],
                bytemuck::cast_slice(&ones_h).to_vec(),
            ),
            (
                "mtp.pre_fc_norm_hidden.weight".to_string(),
                vec![h],
                bytemuck::cast_slice(&ones_h).to_vec(),
            ),
            (
                "mtp.fc.weight".to_string(),
                vec![h, 2 * h],
                bytemuck::cast_slice(&small_fc).to_vec(),
            ),
            (
                "mtp.norm.weight".to_string(),
                vec![h],
                bytemuck::cast_slice(&ones_h).to_vec(),
            ),
            (
                "mtp.layers.0.input_layernorm.weight".to_string(),
                vec![h],
                bytemuck::cast_slice(&ones_h).to_vec(),
            ),
            (
                "mtp.layers.0.self_attn.q_proj.weight".to_string(),
                vec![2 * q_h * hd, h],
                bytemuck::cast_slice(&small_qg).to_vec(),
            ),
            (
                "mtp.layers.0.self_attn.k_proj.weight".to_string(),
                vec![kv_h * hd, h],
                bytemuck::cast_slice(&small_kv).to_vec(),
            ),
            (
                "mtp.layers.0.self_attn.v_proj.weight".to_string(),
                vec![kv_h * hd, h],
                bytemuck::cast_slice(&small_kv).to_vec(),
            ),
            (
                "mtp.layers.0.self_attn.q_norm.weight".to_string(),
                vec![hd],
                bytemuck::cast_slice(&ones_hd).to_vec(),
            ),
            (
                "mtp.layers.0.self_attn.k_norm.weight".to_string(),
                vec![hd],
                bytemuck::cast_slice(&ones_hd).to_vec(),
            ),
            (
                "mtp.layers.0.self_attn.o_proj.weight".to_string(),
                vec![h, q_h * hd],
                bytemuck::cast_slice(&small_o).to_vec(),
            ),
            (
                "mtp.layers.0.post_attention_layernorm.weight".to_string(),
                vec![h],
                bytemuck::cast_slice(&ones_h).to_vec(),
            ),
            (
                "mtp.layers.0.mlp.gate_proj.weight".to_string(),
                vec![inter, h],
                bytemuck::cast_slice(&small_mlp_u).to_vec(),
            ),
            (
                "mtp.layers.0.mlp.up_proj.weight".to_string(),
                vec![inter, h],
                bytemuck::cast_slice(&small_mlp_u).to_vec(),
            ),
            (
                "mtp.layers.0.mlp.down_proj.weight".to_string(),
                vec![h, inter],
                bytemuck::cast_slice(&small_mlp_d).to_vec(),
            ),
        ];

        let entries: Vec<(&str, SafeDType, &[usize], &[u8])> = owned
            .iter()
            .map(|(n, s, b)| (n.as_str(), SafeDType::F16, s.as_slice(), b.as_slice()))
            .collect();
        let st_bytes = encode_safetensors_bytes(&entries, None);
        std::fs::write(tmp_dir.join("model.safetensors"), &st_bytes).unwrap();

        let runtime = CudaRuntime::new_mock(2, 16 * 1024 * 1024 * 1024);
        let mut cfg = Sm75Config {
            model_path: tmp_dir.to_str().unwrap().to_string(),
            arch: ModelArch::Qwen38Dense27B,
            dense_quant: DenseQuantMode::Fp16,
            spec_mode: SpecMode::Mtp { num_spec_tokens: 3 },
            ..Sm75Config::default()
        };
        cfg.topology.tp = 2;

        let mut mtp3 = MtpGpuDrafter::load(&cfg, 3, 0, 2, 0, &runtime, 4).unwrap();
        assert_eq!(mtp3.num_spec_tokens(), 3);
        assert!(mtp3.weights_vram_bytes() > 0);
        mtp3.reset_seq_slot(0);

        let mtp4 = MtpGpuDrafter::load(&cfg, 4, 1, 2, 0, &runtime, 4).unwrap();
        assert_eq!(mtp4.num_spec_tokens(), 4);
        assert!(mtp4.weights_vram_bytes() > 0);

        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn qwen38_nvfp4_use_stream_k_policy_disables_sk_for_large_n() {
        for &m in &[1usize, 8, 16, 31, 32, 64, 69] {
            for &n in &[5120usize, 8704, 17408, 31040, 62080, 248320] {
                assert_eq!(
                    q38_nvfp4_use_stream_k(m, n, true),
                    0,
                    "expected sk=0 for Qwen3.8 NVFP4 shape M={m}, N={n}"
                );
            }
        }
        // Only small-N single-M-tile shapes (`m <= 16 && n <= 512`) may use Stream-K.
        assert_eq!(q38_nvfp4_use_stream_k(1, 512, true), 1);
        assert_eq!(q38_nvfp4_use_stream_k(16, 256, true), 1);
        assert_eq!(q38_nvfp4_use_stream_k(16, 512, false), 0);
        assert_eq!(q38_nvfp4_use_stream_k(17, 512, true), 0);
        assert_eq!(q38_nvfp4_use_stream_k(31, 512, true), 0);
    }

    #[test]
    fn dspark_yarn_rope_cos_sin_matches_hf_qwen3_parameters() {
        let yarn_cfg = DSparkYarnRopeConfig {
            enabled: true,
            factor: 32.0,
            original_max_position_embeddings: 8192,
            beta_fast: 32.0,
            beta_slow: 1.0,
            truncate: true,
            attention_factor: None,
            mscale: None,
            mscale_all_dim: None,
        };
        let table = DSparkYarnRopeTable::from_config(128, 10_000_000.0, &yarn_cfg);
        assert!(table.enabled);
        assert_eq!(table.inv_freq.len(), 64);

        let expected_mscale = 0.1 * 32.0f64.ln() + 1.0;
        assert!(
            (table.attention_factor - expected_mscale).abs() < 1e-12,
            "mscale={} expected={}",
            table.attention_factor,
            expected_mscale
        );
        // High-frequency dim 0 extrapolates (`inv_freq[0] == 1.0`), low-frequency dim 63
        // interpolates by `factor = 32.0`.
        assert!((table.inv_freq[0] - 1.0).abs() < 1e-12);
        let expected_last = 1.0 / (32.0 * 10_000_000.0f64.powf(126.0 / 128.0));
        assert!(
            (table.inv_freq[63] - expected_last).abs() / expected_last < 1e-12,
            "inv_freq[63]={} expected={}",
            table.inv_freq[63],
            expected_last
        );

        let cs = table.build_cos_sin_for_positions(&[0, 31, 8192, 16384]);
        assert_eq!(cs.len(), 4 * 128);
        // At `pos = 0`, `mscale` scales cos even when `pos < 8192` (`cos == mscale`, `sin == 0`).
        for j in 0..64 {
            assert!((cs[2 * j] - expected_mscale as f32).abs() < 1e-5);
            assert!(cs[2 * j + 1].abs() < 1e-6);
        }
        // At `pos = 31`, verify norm `cos^2 + sin^2 == mscale^2` for all rotary pairs.
        let m2 = (expected_mscale * expected_mscale) as f32;
        for j in 0..64 {
            let c = cs[128 + 2 * j];
            let s = cs[128 + 2 * j + 1];
            assert!((c * c + s * s - m2).abs() < 1e-4);
        }
    }

    #[test]
    fn dspark_block7_inputs_vanilla_markov_and_synthetic_load() {
        // 1. Official `block_size = 7`: input `[anchor, MASK * 6]` at `[31..38]`, rows `0..7`.
        let (toks, pos) = build_dspark_draft_block_inputs(42, DFLASH2_QWEN38_MASK_TOKEN_ID, 31, 7);
        assert_eq!(toks.len(), 7);
        assert_eq!(pos, vec![31, 32, 33, 34, 35, 36, 37]);
        assert_eq!(toks[0], 42);
        for &t in &toks[1..] {
            assert_eq!(t, DFLASH2_QWEN38_MASK_TOKEN_ID as i32);
        }

        // 2. Sequential `VanillaMarkov`: `logits[j] = base_logits[j] + w2 @ w1[prev_tok]`.
        let vocab = 8usize;
        let rank = 4usize;
        let k_draft = 7usize;
        let base_logits = vec![0.0f32; k_draft * vocab];
        let mut w1 = vec![0.0f32; vocab * rank];
        let mut w2 = vec![0.0f32; vocab * rank];
        // Map token `t` -> next token `(t + 1) % vocab` via one-hot cyclic basis on first 4 dims
        // plus unique dot products so `0 -> 1 -> 2 -> 3 -> 0 -> 1 -> 2 -> 3`.
        for t in 0..4 {
            w1[t * rank + t] = 2.0;
            let next_t = (t + 1) % 4;
            w2[next_t * rank + t] = 2.0;
        }
        let drafted_from_0 =
            apply_vanilla_markov_sequence_f32(&base_logits, &w1, &w2, vocab, rank, k_draft, 0);
        assert_eq!(drafted_from_0, vec![1, 2, 3, 0, 1, 2, 3]);
        let drafted_from_2 =
            apply_vanilla_markov_sequence_f32(&base_logits, &w1, &w2, vocab, rank, k_draft, 2);
        assert_eq!(drafted_from_2, vec![3, 0, 1, 2, 3, 0, 1]);

        // 3. Synthetic 5L DSpark checkpoint with YaRN `rope_parameters` + `markov_head` on TP2.
        let tmp_dir = std::env::temp_dir().join(format!(
            "sm75_dspark_yarn_markov_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp_dir);
        std::fs::create_dir_all(&tmp_dir).unwrap();

        let h = 128usize;
        let q_h = 4usize;
        let kv_h = 2usize;
        let hd = 64usize;
        let inter = 256usize;
        let mk_vocab = 64usize;
        let mk_rank = 16usize;
        let cfg_json = format!(
            r#"{{
                "model_type": "qwen3",
                "num_hidden_layers": 5,
                "hidden_size": {h},
                "num_attention_heads": {q_h},
                "num_key_value_heads": {kv_h},
                "head_dim": {hd},
                "intermediate_size": {inter},
                "rms_norm_eps": 1e-6,
                "rope_parameters": {{
                    "rope_type": "yarn",
                    "rope_theta": 10000000.0,
                    "factor": 32.0,
                    "original_max_position_embeddings": 8192,
                    "beta_fast": 32.0,
                    "beta_slow": 1.0
                }},
                "dflash_config": {{
                    "block_size": 7,
                    "mask_token_id": 248070,
                    "target_layer_ids": [5, 19, 33, 47, 61]
                }}
            }}"#
        );
        std::fs::write(tmp_dir.join("config.json"), cfg_json).unwrap();

        let ones_h: Vec<u16> = vec![f32_to_f16_bits_clamped(1.0); h];
        let ones_hd: Vec<u16> = vec![f32_to_f16_bits_clamped(1.0); hd];
        let small_fc: Vec<u16> = vec![f32_to_f16_bits_clamped(0.01); h * (5 * h)];
        let small_q: Vec<u16> = vec![f32_to_f16_bits_clamped(0.01); (q_h * hd) * h];
        let small_kv: Vec<u16> = vec![f32_to_f16_bits_clamped(0.01); (kv_h * hd) * h];
        let small_o: Vec<u16> = vec![f32_to_f16_bits_clamped(0.01); h * (q_h * hd)];
        let small_mlp_u: Vec<u16> = vec![f32_to_f16_bits_clamped(0.01); inter * h];
        let small_mlp_d: Vec<u16> = vec![f32_to_f16_bits_clamped(0.01); h * inter];
        let small_mk: Vec<u16> = vec![f32_to_f16_bits_clamped(0.02); mk_vocab * mk_rank];

        let mut owned: Vec<(String, Vec<usize>, Vec<u8>)> = vec![
            ("fc.weight".to_string(), vec![h, 5 * h], bytemuck::cast_slice(&small_fc).to_vec()),
            ("hidden_norm.weight".to_string(), vec![h], bytemuck::cast_slice(&ones_h).to_vec()),
            ("model.norm.weight".to_string(), vec![h], bytemuck::cast_slice(&ones_h).to_vec()),
            (
                "markov_head.markov_w1.weight".to_string(),
                vec![mk_vocab, mk_rank],
                bytemuck::cast_slice(&small_mk).to_vec(),
            ),
            (
                "markov_head.markov_w2.weight".to_string(),
                vec![mk_vocab, mk_rank],
                bytemuck::cast_slice(&small_mk).to_vec(),
            ),
        ];
        for l in 0..5usize {
            let p = format!("model.layers.{l}.");
            owned.push((format!("{p}input_layernorm.weight"), vec![h], bytemuck::cast_slice(&ones_h).to_vec()));
            owned.push((format!("{p}self_attn.q_proj.weight"), vec![q_h * hd, h], bytemuck::cast_slice(&small_q).to_vec()));
            owned.push((format!("{p}self_attn.k_proj.weight"), vec![kv_h * hd, h], bytemuck::cast_slice(&small_kv).to_vec()));
            owned.push((format!("{p}self_attn.v_proj.weight"), vec![kv_h * hd, h], bytemuck::cast_slice(&small_kv).to_vec()));
            owned.push((format!("{p}self_attn.q_norm.weight"), vec![hd], bytemuck::cast_slice(&ones_hd).to_vec()));
            owned.push((format!("{p}self_attn.k_norm.weight"), vec![hd], bytemuck::cast_slice(&ones_hd).to_vec()));
            owned.push((format!("{p}self_attn.o_proj.weight"), vec![h, q_h * hd], bytemuck::cast_slice(&small_o).to_vec()));
            owned.push((format!("{p}post_attention_layernorm.weight"), vec![h], bytemuck::cast_slice(&ones_h).to_vec()));
            owned.push((format!("{p}mlp.gate_proj.weight"), vec![inter, h], bytemuck::cast_slice(&small_mlp_u).to_vec()));
            owned.push((format!("{p}mlp.up_proj.weight"), vec![inter, h], bytemuck::cast_slice(&small_mlp_u).to_vec()));
            owned.push((format!("{p}mlp.down_proj.weight"), vec![h, inter], bytemuck::cast_slice(&small_mlp_d).to_vec()));
        }
        let entries: Vec<(&str, SafeDType, &[usize], &[u8])> = owned
            .iter()
            .map(|(n, s, b)| (n.as_str(), SafeDType::F16, s.as_slice(), b.as_slice()))
            .collect();
        std::fs::write(
            tmp_dir.join("model.safetensors"),
            encode_safetensors_bytes(&entries, None),
        )
        .unwrap();

        let runtime = CudaRuntime::new_mock(2, 16 * 1024 * 1024 * 1024);
        let drafter = Qwen38DSparkGpuDrafter::load_with_quant(
            tmp_dir.to_str().unwrap(),
            7,
            7,
            1.0,
            256,
            1,
            2,
            0,
            &runtime,
            4,
            DenseQuantMode::Fp16,
            DEFAULT_INT8_SQNR_MIN_DB,
            false,
            56,
        )
        .unwrap();

        assert!(drafter.yarn_enabled());
        assert!(drafter.has_markov_head());
        assert!(!drafter.draft_config().add_unit_offset);
        assert_eq!(drafter.draft_config().rope_theta, 10_000_000.0);
        assert_eq!(
            drafter.ctx_window_tokens(),
            (drafter.pages_per_seq - 1) * DSPARK_PAGE_SIZE
        );
        let mk = drafter.markov_head.as_ref().unwrap();
        assert_eq!(mk.vocab_size, mk_vocab);
        assert_eq!(mk.vocab_local, mk_vocab / 2);
        assert_eq!(mk.rank_dim, mk_rank);

        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn dspark_single_ingestion_and_ctx_chunk_tail_skip_math() {
        assert_eq!(DSPARK_CTX_CHUNK, 512);
        let ctx_win = 127 * DSPARK_PAGE_SIZE; // 2032 context tokens (+ 16-slot draft scratch page)

        // Single-chunk short prompt (`M = 31`): ingested ONCE -> `seq_kv_len = 31` (NOT 62!).
        let (skip, keep, len) = compute_dspark_ring_ingest_slice(0, 31, ctx_win);
        assert_eq!((skip, keep, len), (0, 31, 31));

        // 512 prompt fits in exactly 1 `DSPARK_CTX_CHUNK` chunk with 0 skipped tokens.
        let (skip, keep, len) = compute_dspark_ring_ingest_slice(0, 512, ctx_win);
        assert_eq!((skip, keep, len), (0, 512, 512));
        assert_eq!(keep.div_ceil(DSPARK_CTX_CHUNK), 1);

        // 4096 prompt skips the 2064 overwritten head tokens and processes 2032 tokens in 4 chunks.
        let (skip, keep, len) = compute_dspark_ring_ingest_slice(0, 4096, ctx_win);
        assert_eq!((skip, keep, len), (2064, 2032, 2032));
        assert_eq!(keep.div_ceil(DSPARK_CTX_CHUNK), 4);

        // 16384 prompt split into two 8192 prefill chunks + decode verify of 5 committed tokens:
        let (s1, k1, l1) = compute_dspark_ring_ingest_slice(0, 8192, ctx_win);
        assert_eq!((s1, k1, l1), (6160, 2032, 2032));
        let (s2, k2, l2) = compute_dspark_ring_ingest_slice(l1, 8192, ctx_win);
        assert_eq!((s2, k2, l2), (6160, 2032, 2032));
        let (s3, k3, l3) = compute_dspark_ring_ingest_slice(l2, 5, ctx_win);
        assert_eq!((s3, k3, l3), (0, 5, 2032));
    }

    #[test]
    fn mtp_prefill_offset_successor_ring_advance_and_seam_math() {
        let win = 2048usize;
        // Chunk 0 of 10 tokens (0..10): 9 interior pairs (h_0,t_1)..(h_8,t_9), h_9 cached as seam.
        assert_eq!(compute_mtp_prefill_ring_advance(0, 0, 10, false, win), (0, 9, 9, 9));
        // Chunk 1 of 6 tokens (10..16) with active seam: 1 seam pair (h_9,t_10) + 5 interior = 6 pairs.
        assert_eq!(compute_mtp_prefill_ring_advance(9, 9, 6, true, win), (0, 6, 15, 15));
        // 1-token final chunk with active seam: 1 seam pair ingested.
        assert_eq!(compute_mtp_prefill_ring_advance(15, 15, 1, true, win), (0, 1, 16, 16));
        // Long prompt chunk exceeding ring window (`4097` tokens -> `4096` pairs): skip 2048 head pairs!
        assert_eq!(
            compute_mtp_prefill_ring_advance(0, 0, 4097, false, win),
            (2048, 2048, 2048, 0)
        );
        // Subsequent 5-token chunk wraps cleanly around ring_pos without pinning to `win - 1`.
        assert_eq!(
            compute_mtp_prefill_ring_advance(2048, 2046, 5, true, win),
            (0, 5, 2048, 3)
        );
    }

    #[test]
    fn target_workspace_shares_single_scratch_across_all_verify_widths_and_batches() {
        let rt = CudaRuntime::new_mock(4, 16 * 1024 * 1024 * 1024);
        let mut ws = TargetWorkspace::new(&rt, SPEC_DEVICE_CHAIN_MAX_BATCH, 16, 2048, 62080, 4)
            .unwrap();
        let baseline_bytes = ws.shared_scratch_bytes();
        assert!(baseline_bytes > 0);
        assert!(ws.peer_gather_cap_elems() > 0);
        assert!(!ws.peer_gather_ptr().is_null());

        let hidden_addr = ws.hidden_ptr() as usize;
        let logits_addr = ws.logits_ptr() as usize;
        let peer_addr = ws.peer_gather_ptr() as usize;

        // Register EVERY `(B, W)` bucket for `B in 1..=4` and `W in [1, 2, 3, 5, 8, 16]`:
        // total scratch VRAM MUST remain strictly constant (0 per-width duplicate allocations!).
        for b in 1..=SPEC_DEVICE_CHAIN_MAX_BATCH {
            for &w in &SPEC_SHARED_VERIFY_WIDTHS {
                assert!(ws.supports_width(b, w));
                let rec = ws.acquire_or_insert_record(b, w).unwrap();
                assert_eq!(rec.batch_size, b);
                assert_eq!(rec.verify_width, w);
                assert_eq!(rec.total_tokens, b * w);
                assert!(ws.mark_record_warmed_up(b, w));
                assert!(ws.mark_record_captured(b, w));
                assert_eq!(ws.record_replay(b, w), Some(1));
                assert_eq!(ws.shared_scratch_bytes(), baseline_bytes);
                assert_eq!(ws.hidden_ptr() as usize, hidden_addr);
                assert_eq!(ws.logits_ptr() as usize, logits_addr);
                assert_eq!(ws.peer_gather_ptr() as usize, peer_addr);
            }
        }
        assert_eq!(
            ws.record_count(),
            SPEC_DEVICE_CHAIN_MAX_BATCH * SPEC_SHARED_VERIFY_WIDTHS.len()
        );
        // Out-of-bounds batch/width rejected cleanly without modifying records or scratch.
        assert!(ws.acquire_or_insert_record(5, 8).is_err());
        assert!(ws.acquire_or_insert_record(1, 17).is_err());

        // Invalidation clears records and increments bindings_generation without reallocating.
        let gen0 = ws.bindings_generation();
        ws.invalidate_records();
        assert_eq!(ws.record_count(), 0);
        assert_eq!(ws.bindings_generation(), gen0 + 1);
        assert_eq!(ws.shared_scratch_bytes(), baseline_bytes);
    }

    #[test]
    fn device_chain_verify_state_transitions_for_b1_to_b4_and_mismatch_fallback() {
        let mut st = DeviceChainVerifyState::default();
        assert_eq!(st.max_batch(), 4);
        assert_eq!(st.phase(), DeviceChainPhase::Idle);
        assert!(DeviceChainVerifyState::is_eligible(1, 8, true));
        assert!(DeviceChainVerifyState::is_eligible(4, 16, true));
        assert!(!DeviceChainVerifyState::is_eligible(5, 8, true));
        assert!(!DeviceChainVerifyState::is_eligible(4, 8, false));

        // B=4 DFlash2-7 / Muse DFlash-2 happy path: DraftReadyOnDevice -> VerifyQueued -> Idle.
        let slots = [0u32, 1, 2, 3];
        let spec = st
            .begin_device_draft(4, 7, &slots, 0x1000_0000, true)
            .unwrap();
        assert_eq!(spec.batch_size, 4);
        assert_eq!(spec.draft_width, 7);
        assert_eq!(spec.verify_width, 8);
        assert_eq!(st.phase(), DeviceChainPhase::DraftReadyOnDevice);
        assert_eq!(st.last_device_draft_tokens_ptr(), (0x1000_0000 as *const i32, 4, 7));

        assert!(st.chain_to_verify(4, 8, &slots));
        assert_eq!(st.phase(), DeviceChainPhase::VerifyQueued);
        st.finish_verify_cycle(2);
        assert_eq!(st.phase(), DeviceChainPhase::Idle);
        assert_eq!(st.chained_steps_total(), 1);
        assert_eq!(st.host_syncs_avoided_total(), 3);
        assert_eq!(st.fallback_steps_total(), 0);

        // Width or slot mismatch safely drops back to Idle and increments fallback counter.
        let _ = st
            .begin_device_draft(3, 3, &[2, 4, 6], 0x2000_0000, true)
            .unwrap();
        assert!(!st.chain_to_verify(3, 8, &[2, 4, 6]));
        assert_eq!(st.phase(), DeviceChainPhase::Idle);
        assert_eq!(st.fallback_steps_total(), 1);

        // B > 4 rejected cleanly.
        assert!(st
            .begin_device_draft(5, 3, &[0, 1, 2, 3, 4], 0x3000_0000, true)
            .is_err());
        assert_eq!(st.fallback_steps_total(), 2);
    }

    #[test]
    fn wave3_peer_sum_allreduce_allows_graph_capture_and_preserves_per_tok_fast_ar() {
        let cap = 4 * 256 * 3328;
        let max_elems = 1_048_576;

        // Inside CUDA Graph capture, large non-per-tok payloads (Muse `16x3328 = 53K`,
        // `64x3328 = 213K`, Qwen4 `72x2048 = 147K`) safely use UVA `p2p_allgather_fp16` +
        // 16B `sm75_dflash_sum_peer_fp16` when `peers_initialized`.
        assert!(spec_prefer_peer_sum_allreduce(
            true, 16, 3328, 4, true, cap, true, max_elems, true, max_elems,
        ));
        assert!(spec_prefer_peer_sum_allreduce(
            true, 64, 3328, 4, true, cap, true, max_elems, false, 0,
        ));
        assert!(spec_prefer_peer_sum_allreduce(
            true, 72, 2048, 4, true, cap, true, max_elems, true, max_elems,
        ));
        // Never attempt DMA-only peer-sum during graph capture when UVA peers are uninitialized.
        assert!(!spec_prefer_peer_sum_allreduce(
            true, 16, 3328, 4, true, cap, false, max_elems, true, max_elems,
        ));
        // Outside graph capture, DMA-only fallback remains eligible.
        assert!(spec_prefer_peer_sum_allreduce(
            false, 16, 3328, 4, true, cap, false, max_elems, true, max_elems,
        ));
        // Preserve 1-launch per-token P2P AR fast path for Qwen4 `H=2048, T <= 64` (e.g. `32x2048=65K`).
        assert!(!spec_prefer_peer_sum_allreduce(
            true, 32, 2048, 4, true, cap, true, max_elems, true, max_elems,
        ));
        assert!(!spec_prefer_peer_sum_allreduce(
            false, 64, 2048, 4, true, cap, true, max_elems, true, max_elems,
        ));
        // Respect <= 32_768 threshold, scratch capacity, and AOT symbol availability.
        assert!(!spec_prefer_peer_sum_allreduce(
            true, 8, 3328, 4, true, cap, true, max_elems, true, max_elems,
        ));
        assert!(!spec_prefer_peer_sum_allreduce(
            true, 16, 3328, 4, true, 1024, true, max_elems, true, max_elems,
        ));
        assert!(!spec_prefer_peer_sum_allreduce(
            true, 16, 3328, 4, false, cap, true, max_elems, true, max_elems,
        ));
    }
