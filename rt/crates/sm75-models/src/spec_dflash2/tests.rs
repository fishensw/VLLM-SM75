    use super::*;
    use sm75_cuda::DEFAULT_MOCK_T10_MEM_BYTES;

    fn write_synthetic_safetensors(
        path: &Path,
        tensors: &[(&str, &str, Vec<usize>, Vec<u8>)],
    ) {
        let mut header_map = serde_json::Map::new();
        let mut data = Vec::new();
        for (name, dtype, shape, bytes) in tensors {
            let start = data.len();
            data.extend_from_slice(bytes);
            let end = data.len();
            let mut entry = serde_json::Map::new();
            entry.insert("dtype".into(), serde_json::Value::String((*dtype).into()));
            entry.insert(
                "shape".into(),
                serde_json::Value::Array(shape.iter().map(|&s| serde_json::json!(s)).collect()),
            );
            entry.insert("data_offsets".into(), serde_json::json!([start, end]));
            header_map.insert((*name).into(), serde_json::Value::Object(entry));
        }
        let header_bytes = serde_json::to_vec(&serde_json::Value::Object(header_map)).unwrap();
        let mut file_bytes = Vec::with_capacity(8 + header_bytes.len() + data.len());
        file_bytes.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        file_bytes.extend_from_slice(&header_bytes);
        file_bytes.extend_from_slice(&data);
        std::fs::write(path, file_bytes).unwrap();
    }

    #[test]
    fn dflash2_config_parses_real_qwen4_dflash2_schema() {
        let json = r#"{
            "hidden_size": 2048,
            "intermediate_size": 6144,
            "num_hidden_layers": 5,
            "num_attention_heads": 16,
            "num_key_value_heads": 2,
            "head_dim": 128,
            "sliding_window": 2048,
            "torch_dtype": "bfloat16",
            "rms_norm_eps": 1e-6,
            "rope_theta": 10000000.0,
            "partial_rotary_factor": 1.0,
            "vocab_size": 248320,
            "dflash_config": {
                "block_size": 8,
                "mask_token_id": 248077,
                "target_layer_ids": [19, 23, 27, 31, 35],
                "conv_kernel_size": 2,
                "conv_group_size": 16,
                "selector_rank": 256,
                "selector_top_k": 16,
                "attention_value_scale": 0.70710678,
                "output_multiplier": 1.25,
                "input_embedding_scale": 0.9,
                "final_logit_softcapping": 30.0
            }
        }"#;
        let cfg = DFlash2DraftConfig::from_json_str(json).unwrap();
        assert_eq!(cfg.hidden_size, 2048);
        assert_eq!(cfg.num_hidden_layers, 5);
        assert!(!cfg.is_causal);
        assert!(cfg.is_neox_style);
        assert!(cfg.is_bf16_checkpoint);
        assert!((cfg.attention_value_scale - std::f32::consts::FRAC_1_SQRT_2).abs() < 1e-6);
        assert_eq!(cfg.block_size, 8);
        assert_eq!(cfg.mask_token_id, 248_077);
        assert_eq!(cfg.target_layer_ids, vec![19, 23, 27, 31, 35]);
        assert_eq!(cfg.conv_kernel_size, 2);
        assert_eq!(cfg.conv_group_size, 16);
        assert_eq!(cfg.selector_rank, 256);
        assert_eq!(cfg.selector_top_k, 16);
        assert!((cfg.output_multiplier - 1.25).abs() < 1e-6);
        assert!((cfg.input_embedding_scale - 0.9).abs() < 1e-6);
        assert_eq!(cfg.final_logit_softcapping, Some(30.0));

        // Verify explicit top-level `is_causal` & `is_neox_style` parsing + graph cap buckets.
        let causal_json = r#"{"is_causal": true, "is_neox_style": false, "dflash_config": {"causal": false}}"#;
        let causal_cfg = DFlash2DraftConfig::from_json_str(causal_json).unwrap();
        assert!(causal_cfg.is_causal);
        assert!(!causal_cfg.is_neox_style);
        assert_eq!(select_ctx_graph_cap(0), None);
        assert_eq!(select_ctx_graph_cap(1), Some(8));
        assert_eq!(select_ctx_graph_cap(8), Some(8));
        assert_eq!(select_ctx_graph_cap(9), Some(16));
        assert_eq!(select_ctx_graph_cap(32), Some(32));
        assert_eq!(select_ctx_graph_cap(64), Some(64));
        assert_eq!(select_ctx_graph_cap(65), None);
    }

    #[test]
    fn dflash2_drafter_is_send_and_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<Qwen4DFlash2GpuDrafter>();
    }

    #[test]
    fn dflash2_loads_real_bf16_safetensors_and_shards_tp4_correctly() {
        let dir = std::env::temp_dir().join(format!(
            "sm75_dflash2_unit_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let h = 64usize;
        let inter = 128usize;
        let layers = 2usize;
        let q_heads = 16usize;
        let kv_heads = 2usize;
        let hd = 4usize;
        let taps = 2usize;
        let group_size = 16usize;
        let num_groups = h / group_size; // 4
        let rank_sel = 16usize;
        let vocab = 32usize;
        let fc_in = h * 5;

        let cfg_json = serde_json::json!({
            "hidden_size": h,
            "intermediate_size": inter,
            "num_hidden_layers": layers,
            "num_attention_heads": q_heads,
            "num_key_value_heads": kv_heads,
            "head_dim": hd,
            "sliding_window": 32,
            "torch_dtype": "bfloat16",
            "rms_norm_eps": 1e-6,
            "rope_theta": 10_000_000.0,
            "partial_rotary_factor": 1.0,
            "vocab_size": vocab,
            "dflash_config": {
                "block_size": 8,
                "mask_token_id": 7,
                "target_layer_ids": [19, 23, 27, 31, 35],
                "conv_kernel_size": taps,
                "conv_group_size": group_size,
                "selector_rank": rank_sel,
                "selector_top_k": 4,
                "attention_value_scale": 1.0,
                "output_multiplier": 1.0,
                "input_embedding_scale": 1.0
            }
        });
        std::fs::write(dir.join("config.json"), cfg_json.to_string()).unwrap();

        let bf16_zeros = |n: usize| vec![0u8; n * 2];
        let mut owned: BTreeMap<String, (Vec<usize>, Vec<u8>)> = BTreeMap::new();
        owned.insert("fc.weight".into(), (vec![h, fc_in], bf16_zeros(h * fc_in)));
        owned.insert("hidden_norm.weight".into(), (vec![h], bf16_zeros(h)));
        owned.insert("norm.weight".into(), (vec![h], bf16_zeros(h)));
        for l in 0..layers {
            let p = format!("layers.{l}.");
            owned.insert(format!("{p}input_layernorm.weight"), (vec![h], bf16_zeros(h)));
            owned.insert(
                format!("{p}post_attention_layernorm.weight"),
                (vec![h], bf16_zeros(h)),
            );
            for c in ["attention_conv", "mlp_conv"] {
                owned.insert(
                    format!("{p}{c}.base_kernel"),
                    (vec![2, taps, h], bf16_zeros(2 * taps * h)),
                );
                owned.insert(
                    format!("{p}{c}.kernel_projection.weight"),
                    (
                        vec![2 * taps * num_groups, h],
                        bf16_zeros(2 * taps * num_groups * h),
                    ),
                );
            }
            owned.insert(
                format!("{p}self_attn.q_proj.weight"),
                (vec![q_heads * hd, h], bf16_zeros(q_heads * hd * h)),
            );
            owned.insert(
                format!("{p}self_attn.k_proj.weight"),
                (vec![kv_heads * hd, h], bf16_zeros(kv_heads * hd * h)),
            );
            owned.insert(
                format!("{p}self_attn.v_proj.weight"),
                (vec![kv_heads * hd, h], bf16_zeros(kv_heads * hd * h)),
            );
            owned.insert(
                format!("{p}self_attn.q_norm.weight"),
                (vec![hd], bf16_zeros(hd)),
            );
            owned.insert(
                format!("{p}self_attn.k_norm.weight"),
                (vec![hd], bf16_zeros(hd)),
            );
            owned.insert(
                format!("{p}self_attn.o_proj.weight"),
                (vec![h, q_heads * hd], bf16_zeros(h * q_heads * hd)),
            );
            owned.insert(
                format!("{p}mlp.gate_proj.weight"),
                (vec![inter, h], bf16_zeros(inter * h)),
            );
            owned.insert(
                format!("{p}mlp.up_proj.weight"),
                (vec![inter, h], bf16_zeros(inter * h)),
            );
            owned.insert(
                format!("{p}mlp.down_proj.weight"),
                (vec![h, inter], bf16_zeros(h * inter)),
            );
        }
        owned.insert(
            "candidate_selector.hidden_projection.weight".into(),
            (vec![rank_sel, h], bf16_zeros(rank_sel * h)),
        );
        owned.insert(
            "candidate_selector.predecessor_codebook".into(),
            (vec![vocab, rank_sel], bf16_zeros(vocab * rank_sel)),
        );
        owned.insert(
            "candidate_selector.successor_codebook".into(),
            (vec![vocab, rank_sel], bf16_zeros(vocab * rank_sel)),
        );

        let refs: Vec<(&str, &str, Vec<usize>, Vec<u8>)> = owned
            .iter()
            .map(|(k, (s, b))| (k.as_str(), "BF16", s.clone(), b.clone()))
            .collect();
        write_synthetic_safetensors(&dir.join("model.safetensors"), &refs);

        let rt = CudaRuntime::new_mock(4, DEFAULT_MOCK_T10_MEM_BYTES);
        for rank in 0..4u32 {
            let mut d = Qwen4DFlash2GpuDrafter::load(
                dir.to_str().unwrap(),
                7,
                8,
                rank,
                4,
                rank as i32,
                &rt,
                4,
            )
            .unwrap();
            assert_eq!(d.num_spec_tokens(), 7);
            assert!(!d.config().is_causal);
            assert!(d.use_sm75_transport);
            assert!((d.mlp_accum_limit - (32752.0 / 4.0)).abs() < 1e-4);
            assert_eq!(d.q_heads_local, 4);
            assert_eq!(d.kv_heads_local, 1);
            assert_eq!(d.inter_local, 32);
            assert_eq!(d.selector.rank_local, 4);
            assert!(d.weights_vram_bytes() > 0);
            d.ctx_lens[0] = 42;
            d.reset_seq_slot(0);
            assert_eq!(d.ctx_lens[0], 0);
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn int8_w8a8_dual_path_routing_policy_matches_contract_c_r1b() {
        for m in 0..=8 {
            assert_eq!(
                select_w8a8_dispatch_path(m, true, true),
                Int8W8A8DispatchPath::Dp4aGemv
            );
            // Wave R1-B.2 Turbo default (`decode_w8a8=false`): ALL M <= 8 route to zero-act-quant W8A16!
            assert_eq!(
                select_int8_dispatch_path(m, 256, 8192, false, true, true, true, true),
                Int8DispatchPath::W8A16Gemv
            );
            // Opt-in `SM75_RT_INT8_DECODE_W8A8=1` switches M <= 8 back to __dp4a W8A8 for A/B.
            assert_eq!(
                select_int8_dispatch_path(m, 256, 8192, true, true, true, true, true),
                Int8DispatchPath::Dp4aW8A8Gemv
            );
        }
        assert_eq!(
            select_w8a8_dispatch_path(9, true, true),
            Int8W8A8DispatchPath::HummingImma
        );
        assert_eq!(
            select_w8a8_dispatch_path(64, true, true),
            Int8W8A8DispatchPath::HummingImma
        );
        // Wave R1-B.2 Turbo Prefill (`M > 8`): skinny-N (`N <= 512 && K >= 2048`) selects Stream-K!
        assert_eq!(
            select_int8_dispatch_path(32, 256, 8192, false, true, true, true, true),
            Int8DispatchPath::HummingImmaSk
        );
        assert_eq!(
            select_int8_dispatch_path(32, 256, 2048, false, true, true, true, true),
            Int8DispatchPath::HummingImmaSk
        );
        assert_eq!(
            select_int8_dispatch_path(32, 512, 2048, false, true, true, true, true),
            Int8DispatchPath::HummingImmaSk
        );
        // Without locks or when `sk_supported` latched false -> clean sk=0 Humming IMMA.
        assert_eq!(
            select_int8_dispatch_path(32, 256, 8192, false, true, true, true, false),
            Int8DispatchPath::HummingImma
        );
        assert_eq!(
            select_int8_dispatch_path(32, 256, 8192, false, true, false, true, true),
            Int8DispatchPath::HummingImma
        );
        // Large-N (`N > 512`) or short-K (`K < 2048`) uses standard deterministic `sk=0` Humming.
        assert_eq!(
            select_int8_dispatch_path(32, 3072, 2048, false, true, true, true, true),
            Int8DispatchPath::HummingImma
        );
        assert_eq!(
            select_int8_dispatch_path(32, 256, 1024, false, true, true, true, true),
            Int8DispatchPath::HummingImma
        );
        // Missing Humming registry or non-Humming scale layout cleanly falls back to __dp4a GEMV.
        assert_eq!(
            select_w8a8_dispatch_path(64, false, true),
            Int8W8A8DispatchPath::Dp4aGemv
        );
        assert_eq!(
            select_w8a8_dispatch_path(64, true, false),
            Int8W8A8DispatchPath::Dp4aGemv
        );
        assert_eq!(
            select_int8_dispatch_path(64, 256, 8192, false, false, true, true, true),
            Int8DispatchPath::Dp4aW8A8Gemv
        );
    }

    #[test]
    fn dflash2_int8_group128_quantizes_aligned_layers_and_respects_sqnr_fallback() {
        let dir = std::env::temp_dir().join(format!(
            "sm75_dflash2_int8_unit_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let h = 128usize;
        let inter = 512usize; // inter_local = 128 on TP4
        let layers = 2usize;
        let q_heads = 4usize;
        let kv_heads = 4usize;
        let hd = 128usize; // q_rows = 128, kv_rows = 128 on TP4
        let taps = 2usize;
        let group_size = 4usize;
        let num_groups = h / group_size; // 32 -> conv_both = 128
        let rank_sel = 256usize; // rank_local = 64 on TP4
        let vocab = 64usize;
        let fc_in = h * 5; // 640 (% 128 == 0)

        let cfg_json = serde_json::json!({
            "hidden_size": h,
            "intermediate_size": inter,
            "num_hidden_layers": layers,
            "num_attention_heads": q_heads,
            "num_key_value_heads": kv_heads,
            "head_dim": hd,
            "sliding_window": 32,
            "torch_dtype": "bfloat16",
            "rms_norm_eps": 1e-6,
            "rope_theta": 10_000_000.0,
            "partial_rotary_factor": 1.0,
            "vocab_size": vocab,
            "dflash_config": {
                "block_size": 8,
                "mask_token_id": 7,
                "target_layer_ids": [19, 23, 27, 31, 35],
                "conv_kernel_size": taps,
                "conv_group_size": group_size,
                "selector_rank": rank_sel,
                "selector_top_k": 4,
                "attention_value_scale": 1.0,
                "output_multiplier": 1.0,
                "input_embedding_scale": 1.0
            }
        });
        std::fs::write(dir.join("config.json"), cfg_json.to_string()).unwrap();

        // Smooth deterministic non-zero BF16 weights yield high INT8 Group128 SQNR (~45+ dB).
        let bf16_smooth = |n: usize| -> Vec<u8> {
            let mut bytes = Vec::with_capacity(n * 2);
            for i in 0..n {
                let v = (((i % 29) as f32) - 14.0) * 0.05;
                let bf16 = ((v.to_bits() + 0x7fff + ((v.to_bits() >> 16) & 1)) >> 16) as u16;
                bytes.extend_from_slice(&bf16.to_le_bytes());
            }
            bytes
        };
        let mut owned: BTreeMap<String, (Vec<usize>, Vec<u8>)> = BTreeMap::new();
        owned.insert("fc.weight".into(), (vec![h, fc_in], bf16_smooth(h * fc_in)));
        owned.insert("hidden_norm.weight".into(), (vec![h], bf16_smooth(h)));
        owned.insert("norm.weight".into(), (vec![h], bf16_smooth(h)));
        for l in 0..layers {
            let p = format!("layers.{l}.");
            owned.insert(
                format!("{p}input_layernorm.weight"),
                (vec![h], bf16_smooth(h)),
            );
            owned.insert(
                format!("{p}post_attention_layernorm.weight"),
                (vec![h], bf16_smooth(h)),
            );
            for c in ["attention_conv", "mlp_conv"] {
                owned.insert(
                    format!("{p}{c}.base_kernel"),
                    (vec![2, taps, h], bf16_smooth(2 * taps * h)),
                );
                owned.insert(
                    format!("{p}{c}.kernel_projection.weight"),
                    (
                        vec![2 * taps * num_groups, h],
                        bf16_smooth(2 * taps * num_groups * h),
                    ),
                );
            }
            owned.insert(
                format!("{p}self_attn.q_proj.weight"),
                (vec![q_heads * hd, h], bf16_smooth(q_heads * hd * h)),
            );
            owned.insert(
                format!("{p}self_attn.k_proj.weight"),
                (vec![kv_heads * hd, h], bf16_smooth(kv_heads * hd * h)),
            );
            owned.insert(
                format!("{p}self_attn.v_proj.weight"),
                (vec![kv_heads * hd, h], bf16_smooth(kv_heads * hd * h)),
            );
            owned.insert(
                format!("{p}self_attn.q_norm.weight"),
                (vec![hd], bf16_smooth(hd)),
            );
            owned.insert(
                format!("{p}self_attn.k_norm.weight"),
                (vec![hd], bf16_smooth(hd)),
            );
            owned.insert(
                format!("{p}self_attn.o_proj.weight"),
                (vec![h, q_heads * hd], bf16_smooth(h * q_heads * hd)),
            );
            owned.insert(
                format!("{p}mlp.gate_proj.weight"),
                (vec![inter, h], bf16_smooth(inter * h)),
            );
            owned.insert(
                format!("{p}mlp.up_proj.weight"),
                (vec![inter, h], bf16_smooth(inter * h)),
            );
            owned.insert(
                format!("{p}mlp.down_proj.weight"),
                (vec![h, inter], bf16_smooth(h * inter)),
            );
        }
        owned.insert(
            "candidate_selector.hidden_projection.weight".into(),
            (vec![rank_sel, h], bf16_smooth(rank_sel * h)),
        );
        owned.insert(
            "candidate_selector.predecessor_codebook".into(),
            (vec![vocab, rank_sel], bf16_smooth(vocab * rank_sel)),
        );
        owned.insert(
            "candidate_selector.successor_codebook".into(),
            (vec![vocab, rank_sel], bf16_smooth(vocab * rank_sel)),
        );

        let refs: Vec<(&str, &str, Vec<usize>, Vec<u8>)> = owned
            .iter()
            .map(|(k, (s, b))| (k.as_str(), "BF16", s.clone(), b.clone()))
            .collect();
        write_synthetic_safetensors(&dir.join("model.safetensors"), &refs);

        let rt = CudaRuntime::new_mock(4, DEFAULT_MOCK_T10_MEM_BYTES);
        let fp16_drafter = Qwen4DFlash2GpuDrafter::load_with_quant(
            dir.to_str().unwrap(),
            7,
            8,
            0,
            4,
            0,
            &rt,
            4,
            DenseQuantMode::Fp16,
            LmHeadQuantMode::Fp16,
            DEFAULT_INT8_SQNR_MIN_DB,
            false,
            56,
        )
        .unwrap();
        assert!(fp16_drafter.fc_weight.is_fp16());
        assert_eq!(fp16_drafter.quant_summary().quantized_tensors, 0);

        let mut int8_drafter = Qwen4DFlash2GpuDrafter::load_with_quant(
            dir.to_str().unwrap(),
            7,
            8,
            0,
            4,
            0,
            &rt,
            4,
            DenseQuantMode::Int8Group128,
            LmHeadQuantMode::W8A16,
            DEFAULT_INT8_SQNR_MIN_DB,
            true,
            56,
        )
        .unwrap();
        // Wave R1-B.2 Turbo: fc (1) + 2 layers x (attn_conv, mlp_conv, fused qkv, fused kv, o, gate_up, down = 7) = 15
        // (`CandidateSelector.hidden_projection` is hard-locked FP16 per Upgrade 5!).
        assert_eq!(int8_drafter.quant_summary().quantized_tensors, 15);
        assert_eq!(int8_drafter.quant_summary().fp16_fallback_tensors, 0);
        assert!(int8_drafter.quant_summary().min_sqnr_db_reported() >= DEFAULT_INT8_SQNR_MIN_DB);
        assert!(int8_drafter.quant_summary().saved_vram_bytes > 0);
        assert!(int8_drafter.weights_vram_bytes() < fp16_drafter.weights_vram_bytes());
        assert!(int8_drafter.fc_weight.is_w8a8());
        // CandidateSelector.hidden_projection MUST stay exact FP16 (`rank_local * h * 2` bytes).
        assert_eq!(
            int8_drafter.selector.hidden_projection.len(),
            int8_drafter.selector.rank_local * h * 2
        );
        assert_eq!(
            int8_drafter.selector.hidden_projection.len(),
            fp16_drafter.selector.hidden_projection.len()
        );
        match &int8_drafter.layers[0].qkv {
            DFlash2QkvWeights::FusedInt8 { qkv_proj, kv_proj } => {
                assert!(qkv_proj.is_w8a8());
                assert!(kv_proj.is_w8a8());
                assert_eq!(qkv_proj.as_int8_flat().unwrap().n, 384);
                assert_eq!(kv_proj.as_int8_flat().unwrap().n, 256);
            }
            DFlash2QkvWeights::Split { .. } | DFlash2QkvWeights::FusedNvfp4 { .. } => {
                panic!("expected FusedInt8 QKV in DFlash2 INT8 mode")
            }
        }
        assert!(int8_drafter.layers[0].down_proj.is_w8a8());
        assert!(int8_drafter.layers[0].down_proj_l2_bound > 0.0);
        // Verify 3-way QKV gather table geometry for `q_dim=128, kv_dim=128`.
        assert_eq!(int8_drafter.qkv_split_tbl.unit_cols, 128);
        assert_eq!(int8_drafter.qkv_split_tbl.u0, 1);
        assert_eq!(int8_drafter.qkv_split_tbl.u1, 1);
        assert_eq!(int8_drafter.qkv_split_tbl.u2, 1);

        // Attach shared W8A16 lm_head with zero extra VRAM allocation.
        let mut lm_summary = Int8QuantSummary::default();
        let lm_bf16: Vec<u16> = (0..(64 * h))
            .map(|i| {
                let v = (((i % 29) as f32) - 14.0) * 0.05;
                ((v.to_bits() + 0x7fff + ((v.to_bits() >> 16) & 1)) >> 16) as u16
            })
            .collect();
        let lm_host = SlicedWeightHost::Bf16(lm_bf16);
        let lm_weight = quantize_and_upload_lm_head_weight(
            &rt,
            "lm_head.weight",
            lm_host,
            64,
            h,
            LmHeadQuantMode::W8A16,
            DEFAULT_INT8_SQNR_MIN_DB,
            true,
            0,
            &mut lm_summary,
        )
        .unwrap();
        assert!(lm_weight.is_w8a16());
        assert_eq!(lm_summary.quantized_tensors, 1);
        assert_eq!(lm_summary.w8a16_tensors, 1);
        assert!(lm_summary.saved_vram_bytes > 0);
        assert!(lm_summary.min_sqnr_db_reported() >= DEFAULT_INT8_SQNR_MIN_DB);
        let shared = lm_weight.as_shared_lm_head().unwrap();
        assert_eq!(shared.mode, LmHeadQuantMode::W8A16);
        int8_drafter.set_shared_lm_head_int8(Some(shared));
        assert!(int8_drafter.shared_lm_head_int8.is_some());
        assert_eq!(int8_drafter.lm_head_quant, LmHeadQuantMode::W8A16);
        // Clearing shared INT8 lm_head (e.g. SQNR fallback to FP16) syncs telemetry to Fp16.
        int8_drafter.set_shared_lm_head_int8(None);
        assert!(int8_drafter.shared_lm_head_int8.is_none());
        assert_eq!(int8_drafter.lm_head_quant, LmHeadQuantMode::Fp16);

        // Strict impossible SQNR threshold forces clean auto-fallback to FP16 on every tensor.
        let fallback_drafter = Qwen4DFlash2GpuDrafter::load_with_quant(
            dir.to_str().unwrap(),
            7,
            8,
            0,
            4,
            0,
            &rt,
            4,
            DenseQuantMode::Int8Group128,
            LmHeadQuantMode::W8A16,
            99.0,
            true,
            56,
        )
        .unwrap();
        assert_eq!(fallback_drafter.quant_summary().quantized_tensors, 0);
        assert_eq!(fallback_drafter.quant_summary().fp16_fallback_tensors, 15);
        assert!(fallback_drafter.fc_weight.is_fp16());
        assert!(matches!(
            fallback_drafter.layers[0].qkv,
            DFlash2QkvWeights::Split { .. }
        ));
        assert_eq!(
            fallback_drafter.weights_vram_bytes(),
            fp16_drafter.weights_vram_bytes()
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn muse_dflash2_config_parses_ms_nvfp4_assistant_schema_and_exclusions() {
        // Exact verified schema from `ms_nvfp4_assistant_config.json` (Contract C-006).
        let json = r#"{
            "architectures": ["DFlash2DraftModel"],
            "model_type": "qwen3",
            "hidden_size": 6656,
            "intermediate_size": 19968,
            "num_hidden_layers": 5,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "rms_norm_eps": 1e-05,
            "rope_parameters": {
                "rope_theta": 500000.0,
                "rope_type": "default"
            },
            "vocab_size": 202048,
            "max_position_embeddings": 1048576,
            "hidden_act": "silu",
            "attention_bias": false,
            "tie_word_embeddings": false,
            "is_causal": false,
            "num_target_layers": 52,
            "bos_token_id": 200000,
            "eos_token_id": [200001, 200008],
            "pad_token_id": 200018,
            "dflash_config": {
                "block_size": 16,
                "mask_token_id": 201818,
                "target_layer_ids": [1, 13, 25, 37, 49],
                "conv_kernel_size": 2,
                "conv_group_size": 16,
                "selector_rank": 256,
                "selector_top_k": 16
            },
            "dtype": "bfloat16",
            "sliding_window": 2048,
            "use_sliding_window": true,
            "max_window_layers": 5,
            "layer_types": [
                "sliding_attention",
                "sliding_attention",
                "sliding_attention",
                "sliding_attention",
                "sliding_attention"
            ],
            "quantization_config": {
                "quant_method": "modelopt",
                "quant_algo": "W4A16_NVFP4",
                "group_size": 16,
                "kv_cache_quant_algo": null,
                "exclude_modules": [
                    "candidate_selector*",
                    "*attention_conv*",
                    "*mlp_conv*",
                    "*embed_tokens*",
                    "*lm_head*"
                ]
            },
            "use_cache": false
        }"#;

        let cfg = DFlash2DraftConfig::from_json_str(json).unwrap();
        assert!(cfg.is_muse_glimmer());
        assert_eq!(cfg.hidden_size, 6656);
        assert_eq!(cfg.target_hidden_size, 6656);
        assert_eq!(cfg.intermediate_size, 19968);
        assert_eq!(cfg.num_hidden_layers, 5);
        assert_eq!(cfg.num_attention_heads, 32);
        assert_eq!(cfg.num_key_value_heads, 8);
        assert_eq!(cfg.head_dim, 128);
        assert!((cfg.rms_norm_eps - 1e-5).abs() < 1e-10);
        assert!((cfg.rope_theta - 500_000.0).abs() < 1e-3);
        assert_eq!(cfg.sliding_window, 2048);
        assert!(cfg.use_sliding_window);
        assert_eq!(cfg.max_window_layers, Some(5));
        assert!(cfg.is_all_sliding_attention());
        assert_eq!(cfg.layer_types.len(), 5);
        assert!(!cfg.is_causal);
        assert_eq!(cfg.vocab_size, 202_048);
        assert_eq!(cfg.max_position_embeddings, 1_048_576);
        assert_eq!(cfg.num_target_layers, Some(52));
        assert_eq!(cfg.bos_token_id, Some(200_000));
        assert_eq!(cfg.eos_token_ids, vec![200_001, 200_008]);
        assert_eq!(cfg.pad_token_id, Some(200_018));
        assert_eq!(cfg.block_size, 16);
        assert_eq!(cfg.mask_token_id, 201_818);
        assert_eq!(cfg.target_layer_ids, vec![1, 13, 25, 37, 49]);
        assert_eq!(cfg.conv_kernel_size, 2);
        assert_eq!(cfg.conv_group_size, 16);
        assert_eq!(cfg.selector_rank, 256);
        assert_eq!(cfg.selector_top_k, 16);

        // W4A16_NVFP4 quantization config & exclude_modules verification.
        assert!(cfg.is_w4a16_nvfp4());
        let qc = cfg.quantization.as_ref().unwrap();
        assert_eq!(qc.quant_method, "modelopt");
        assert_eq!(qc.quant_algo, "W4A16_NVFP4");
        assert_eq!(qc.group_size, 16);
        assert_eq!(qc.kv_cache_quant_algo, None);

        // Excluded modules stay BF16/FP16.
        for excluded in [
            "candidate_selector.hidden_projection.weight",
            "model.candidate_selector.hidden_projection.weight",
            "candidate_selector.predecessor_codebook",
            "candidate_selector.successor_codebook",
            "layers.0.attention_conv.kernel_projection.weight",
            "model.layers.4.attention_conv.base_kernel",
            "layers.2.mlp_conv.kernel_projection.weight",
            "model.embed_tokens.weight",
            "lm_head.weight",
        ] {
            assert!(
                qc.is_module_excluded(excluded) && !qc.is_nvfp4_eligible(excluded),
                "expected '{excluded}' to be excluded from W4A16_NVFP4"
            );
        }

        // 5-layer Attention QKV/O, MLP GateUp/Down, and fc are NVFP4-eligible.
        for eligible in [
            "fc.weight",
            "model.fc.weight",
            "layers.0.self_attn.q_proj.weight",
            "layers.0.self_attn.k_proj.weight",
            "layers.0.self_attn.v_proj.weight",
            "layers.0.self_attn.o_proj.weight",
            "layers.4.mlp.gate_proj.weight",
            "layers.4.mlp.up_proj.weight",
            "layers.4.mlp.down_proj.weight",
        ] {
            assert!(
                !qc.is_module_excluded(eligible) && qc.is_nvfp4_eligible(eligible),
                "expected '{eligible}' to be eligible for W4A16_NVFP4"
            );
        }

        // Preset helper matches parsed config.
        let preset = DFlash2DraftConfig::muse_glimmer_1_5_30b_default();
        assert_eq!(preset.hidden_size, cfg.hidden_size);
        assert_eq!(preset.target_layer_ids, cfg.target_layer_ids);
        assert_eq!(preset.mask_token_id, cfg.mask_token_id);
        assert_eq!(preset.quantization, cfg.quantization);
    }

    #[test]
    fn muse_tp1_tp2_tp4_tp8_sharding_and_synthetic_nvfp4_load_verify_contract() {
        let cfg = DFlash2DraftConfig::muse_glimmer_1_5_30b_default();
        let expected = [
            // (tp, q_h, kv_h, q_dim, kv_dim, qkv_dim, inter_local, rank_local)
            (1usize, 32usize, 8usize, 4096usize, 1024usize, 6144usize, 19968usize, 256usize),
            (2, 16, 4, 2048, 512, 3072, 9984, 128),
            (4, 8, 2, 1024, 256, 1536, 4992, 64),
            (8, 4, 1, 512, 128, 768, 2496, 32),
        ];
        for (tp, qh, kvh, qd, kvd, qkvd, inter_l, rank_l) in expected {
            for rank in 0..tp {
                let s = cfg.resolve_tp_sharding(tp, rank).unwrap();
                assert_eq!(s.q_heads_local, qh);
                assert_eq!(s.kv_heads_local, kvh);
                assert_eq!(s.kv_rank, rank);
                assert_eq!(s.q_dim_local, qd);
                assert_eq!(s.kv_dim_local, kvd);
                assert_eq!(s.qkv_dim_local, qkvd);
                assert_eq!(s.inter_local, inter_l);
                assert_eq!(s.rank_local, rank_l);
                assert_eq!(s.num_conv_groups, 416);
                // All Muse Humming AOT NVFP4 dimensions are 64-aligned in N and 16-aligned in K.
                assert_eq!(s.qkv_dim_local % 64, 0);
                assert_eq!(s.q_dim_local % 16, 0);
                assert_eq!((2 * s.inter_local) % 64, 0);
                assert_eq!(s.inter_local % 16, 0);
            }
        }

        // Load a compact synthetic W4A16_NVFP4 Muse DFlash-2 checkpoint across TP1/2/4/8 on MockCpu.
        let dir = std::env::temp_dir().join(format!(
            "sm75_muse_dflash2_nvfp4_unit_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let h = 256usize; // 64-aligned, 16-aligned
        let inter = 512usize; // TP8 -> inter_local=64, 2*inter_local=128 (% 64 == 0)
        let layers = 5usize;
        let q_heads = 32usize;
        let kv_heads = 8usize;
        let hd = 64usize; // TP8 -> q_dim=256, kv_dim=64, qkv_dim=384 (%64==0); TP1 -> qkv_dim=3072
        let taps = 2usize;
        let group_size = 16usize;
        let num_groups = h / group_size;
        let rank_sel = 64usize; // TP8 -> 8
        let vocab = 64usize;
        let fc_in = h * 5;

        let cfg_json = serde_json::json!({
            "architectures": ["DFlash2DraftModel"],
            "model_type": "qwen3",
            "hidden_size": h,
            "intermediate_size": inter,
            "num_hidden_layers": layers,
            "num_attention_heads": q_heads,
            "num_key_value_heads": kv_heads,
            "head_dim": hd,
            "rms_norm_eps": 1e-5,
            "rope_parameters": {"rope_theta": 500000.0, "rope_type": "default"},
            "vocab_size": vocab,
            "is_causal": false,
            "num_target_layers": 52,
            "bos_token_id": 200000,
            "eos_token_id": [200001, 200008],
            "pad_token_id": 200018,
            "dflash_config": {
                "block_size": 16,
                "mask_token_id": 201818,
                "target_layer_ids": [1, 13, 25, 37, 49],
                "conv_kernel_size": taps,
                "conv_group_size": group_size,
                "selector_rank": rank_sel,
                "selector_top_k": 16
            },
            "dtype": "bfloat16",
            "sliding_window": 2048,
            "use_sliding_window": true,
            "max_window_layers": 5,
            "layer_types": [
                "sliding_attention",
                "sliding_attention",
                "sliding_attention",
                "sliding_attention",
                "sliding_attention"
            ],
            "quantization_config": {
                "quant_method": "modelopt",
                "quant_algo": "W4A16_NVFP4",
                "group_size": 16,
                "kv_cache_quant_algo": null,
                "exclude_modules": [
                    "candidate_selector*",
                    "*attention_conv*",
                    "*mlp_conv*",
                    "*embed_tokens*",
                    "*lm_head*"
                ]
            }
        });
        std::fs::write(dir.join("config.json"), cfg_json.to_string()).unwrap();

        let bf16_zeros = |n: usize| vec![0u8; n * 2];
        let mut owned: BTreeMap<String, (&'static str, Vec<usize>, Vec<u8>)> = BTreeMap::new();
        fn add_nvfp4(
            owned: &mut BTreeMap<String, (&'static str, Vec<usize>, Vec<u8>)>,
            stem: String,
            n: usize,
            k: usize,
        ) {
            owned.insert(
                format!("{stem}.weight"),
                ("U8", vec![n, k / 2], vec![0x21u8; n * (k / 2)]),
            );
            owned.insert(
                format!("{stem}.weight_scale"),
                ("F8_E4M3", vec![n, k / 16], vec![0x38u8; n * (k / 16)]),
            );
            owned.insert(
                format!("{stem}.weight_scale_2"),
                ("F32", vec![1], 1.0f32.to_le_bytes().to_vec()),
            );
        }

        add_nvfp4(&mut owned, "fc".into(), h, fc_in);
        owned.insert("hidden_norm.weight".into(), ("BF16", vec![h], bf16_zeros(h)));
        owned.insert("norm.weight".into(), ("BF16", vec![h], bf16_zeros(h)));
        for l in 0..layers {
            let p = format!("layers.{l}.");
            owned.insert(format!("{p}input_layernorm.weight"), ("BF16", vec![h], bf16_zeros(h)));
            owned.insert(
                format!("{p}post_attention_layernorm.weight"),
                ("BF16", vec![h], bf16_zeros(h)),
            );
            for c in ["attention_conv", "mlp_conv"] {
                owned.insert(
                    format!("{p}{c}.base_kernel"),
                    ("BF16", vec![2, taps, h], bf16_zeros(2 * taps * h)),
                );
                owned.insert(
                    format!("{p}{c}.kernel_projection.weight"),
                    (
                        "BF16",
                        vec![2 * taps * num_groups, h],
                        bf16_zeros(2 * taps * num_groups * h),
                    ),
                );
            }
            add_nvfp4(&mut owned, format!("{p}self_attn.q_proj"), q_heads * hd, h);
            add_nvfp4(&mut owned, format!("{p}self_attn.k_proj"), kv_heads * hd, h);
            add_nvfp4(&mut owned, format!("{p}self_attn.v_proj"), kv_heads * hd, h);
            add_nvfp4(&mut owned, format!("{p}self_attn.o_proj"), h, q_heads * hd);
            owned.insert(format!("{p}self_attn.q_norm.weight"), ("BF16", vec![hd], bf16_zeros(hd)));
            owned.insert(format!("{p}self_attn.k_norm.weight"), ("BF16", vec![hd], bf16_zeros(hd)));
            add_nvfp4(&mut owned, format!("{p}mlp.gate_proj"), inter, h);
            add_nvfp4(&mut owned, format!("{p}mlp.up_proj"), inter, h);
            add_nvfp4(&mut owned, format!("{p}mlp.down_proj"), h, inter);
        }
        owned.insert(
            "candidate_selector.hidden_projection.weight".into(),
            ("BF16", vec![rank_sel, h], bf16_zeros(rank_sel * h)),
        );
        owned.insert(
            "candidate_selector.predecessor_codebook".into(),
            ("BF16", vec![vocab, rank_sel], bf16_zeros(vocab * rank_sel)),
        );
        owned.insert(
            "candidate_selector.successor_codebook".into(),
            ("BF16", vec![vocab, rank_sel], bf16_zeros(vocab * rank_sel)),
        );

        let refs: Vec<(&str, &str, Vec<usize>, Vec<u8>)> = owned
            .iter()
            .map(|(k, (dt, s, b))| (k.as_str(), *dt, s.clone(), b.clone()))
            .collect();
        write_synthetic_safetensors(&dir.join("model.safetensors"), &refs);

        for tp in [1u32, 2, 4, 8] {
            let rt = CudaRuntime::new_mock(tp as usize, DEFAULT_MOCK_T10_MEM_BYTES);
            let mut d = Qwen4DFlash2GpuDrafter::load_with_quant_and_aot(
                dir.to_str().unwrap(),
                15,
                16,
                0,
                tp,
                0,
                &rt,
                None,
                4,
                DenseQuantMode::Int8Group128,
                LmHeadQuantMode::W8A16,
                DEFAULT_INT8_SQNR_MIN_DB,
                true,
                56,
            )
            .unwrap();
            assert!(d.is_nvfp4_active());
            assert!(!d.use_sm75_transport);
            assert_eq!(d.num_spec_tokens(), 15);
            assert_eq!(d.config().block_size, 16);
            assert_eq!(d.target_layer_ids(), &[1, 13, 25, 37, 49]);
            assert_eq!(d.q_heads_local, 32 / (tp as usize));
            assert_eq!(d.kv_heads_local, 8 / (tp as usize));
            assert!(d.fc_weight.is_nvfp4());
            assert!(matches!(
                d.layers[0].qkv,
                DFlash2QkvWeights::FusedNvfp4 { .. }
            ));
            assert!(d.layers[0].o_proj.is_nvfp4());
            assert!(d.layers[0].gate_up_proj.is_nvfp4());
            assert!(d.layers[0].down_proj.is_nvfp4());
            // Excluded conv modules MUST stay FP16 (never NVFP4 or INT8).
            assert!(d.layers[0].attn_conv.proj_both.is_fp16());
            assert!(d.layers[0].mlp_conv.proj_both.is_fp16());
            // Verify shared NVFP4 target embed + lm_head setters and rollback hook.
            d.set_shared_nvfp4_embed(Some(SharedTargetNvfp4Embed {
                w_packed_addr: 0x1000,
                w_scale_fp8_addr: 0x2000,
                w_scale2: 1.0,
                apply_unit_rmsnorm: true,
                rms_eps: 1e-5,
            }));
            d.set_shared_target_lm_head(SharedTargetLmHead::Nvfp4 {
                repacked_addr: 0x3000,
                scale_addr: 0x4000,
                scale2_addr: 0x5000,
                locks_addr: 0,
                num_sms: 56,
            });
            d.ctx_lens[0] = 64;
            d.rollback_uncommitted(&[0], &[11]).unwrap();
            assert_eq!(d.ctx_lens[0], 53);
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn muse_adaptive_draft_controller_buckets_plain_fallback_recovery_and_kv_stepdown() {
        // 1. Env parsing (`SM75_DFLASH_ADAPTIVE`: default true, "0"/"false"/"off" -> false).
        assert!(parse_dflash_adaptive_env_value(None));
        assert!(parse_dflash_adaptive_env_value(Some("1")));
        assert!(!parse_dflash_adaptive_env_value(Some("0")));
        assert!(!parse_dflash_adaptive_env_value(Some("false")));
        assert!(!parse_dflash_adaptive_env_value(Some("off")));

        // 2. Allowed width buckets (`B <= 8` vs `B > 8`) with user `num_speculative_tokens` truncation & dedup.
        assert_eq!(
            DraftWidths::for_batch(1, 15, 16, true).widths(),
            &[15, 7, 4, 2, 1]
        );
        assert_eq!(
            DraftWidths::for_batch(8, 15, 16, true).widths(),
            &[15, 7, 4, 2, 1]
        );
        assert_eq!(
            DraftWidths::for_batch(9, 15, 16, true).widths(),
            &[7, 3, 2, 1]
        );
        assert_eq!(
            DraftWidths::for_batch(4, 10, 16, true).widths(),
            &[10, 7, 4, 2, 1]
        );
        assert_eq!(
            DraftWidths::for_batch(4, 6, 16, true).widths(),
            &[6, 4, 2, 1]
        );
        assert_eq!(
            DraftWidths::for_batch(12, 5, 16, true).widths(),
            &[5, 3, 2, 1]
        );
        assert_eq!(
            DraftWidths::for_batch(4, 1, 16, true).widths(),
            &[1]
        );
        // Fixed mode (`SM75_DFLASH_ADAPTIVE=0`): locks to upper bound.
        assert_eq!(DraftWidths::for_batch(1, 15, 16, false).widths(), &[15]);
        assert_eq!(DraftWidths::for_batch(12, 15, 16, false).widths(), &[7]);

        // 3. Adaptive selection: high acceptance -> k=15; KV cap -> legal step-down (never non-bucket).
        let mut ctrl = MuseAdaptiveDraftController::new(true, 15, 16).with_plain_probe_interval(3);
        for _ in 0..6 {
            ctrl.observe_spec_step(&[1], true, 15, &[15], &[14], 15.0);
        }
        let d_hi = ctrl.select_decision(&[1], true, 15, |_| true);
        assert_eq!(d_hi.mode, MuseDecodeMode::Speculative);
        assert_eq!(d_hi.draft_width, 15);
        assert_eq!(d_hi.verify_width, 16);
        assert!(d_hi.maintain_draft_context);

        // KV only fits verify_width <= 6 -> MUST step down to legal bucket k=4 (verify_width=5), NOT k=5!
        let d_kv = ctrl.select_decision(&[1], true, 15, |vw| vw <= 6);
        assert_eq!(d_kv.mode, MuseDecodeMode::Speculative);
        assert_eq!(d_kv.draft_width, 4);
        assert_eq!(d_kv.verify_width, 5);

        // KV fits only verify_width == 1 -> clean PlainKvConstrained fallback maintaining draft context.
        let d_kv_plain = ctrl.select_decision(&[1], true, 15, |vw| vw <= 1);
        assert_eq!(d_kv_plain.mode, MuseDecodeMode::PlainKvConstrained);
        assert_eq!(d_kv_plain.draft_width, 0);
        assert_eq!(d_kv_plain.verify_width, 1);
        assert!(d_kv_plain.maintain_draft_context);

        // 4. Acceptance collapse -> downshift to k=1 -> slower than plain -> PlainPerformanceFallback
        //    -> keep maintaining draft KV -> periodic probe -> rebound -> auto-recover!
        let mut collapse_ctrl =
            MuseAdaptiveDraftController::new(true, 15, 16).with_plain_probe_interval(2);
        // Seed latency observations: speculative k=1 takes 14 ms while plain decode takes 10 ms.
        for _ in 0..10 {
            collapse_ctrl.observe_spec_step(&[7], true, 1, &[1], &[0], 14.0);
        }
        // First collapse decision prices plain decode when plain_ms_per_token is unmeasured.
        let d_price = collapse_ctrl.select_decision(&[7], true, 15, |_| true);
        assert_eq!(d_price.mode, MuseDecodeMode::PlainPerformanceFallback);
        assert_eq!(d_price.draft_width, 0);
        assert!(d_price.maintain_draft_context);
        collapse_ctrl.observe_plain_step(&[7], true, 10.0);

        // Now spec (14 ms/tok) > plain (10 ms/tok) -> enters Plain mode!
        let d_plain1 = collapse_ctrl.select_decision(&[7], true, 15, |_| true);
        assert_eq!(d_plain1.mode, MuseDecodeMode::PlainPerformanceFallback);
        assert!(collapse_ctrl.is_in_plain_mode(1, true));
        assert_eq!(collapse_ctrl.plain_fallback_count(1, true), 1);
        collapse_ctrl.observe_plain_step(&[7], true, 10.0);

        let d_plain2 = collapse_ctrl.select_decision(&[7], true, 15, |_| true);
        assert_eq!(d_plain2.mode, MuseDecodeMode::PlainPerformanceFallback);
        collapse_ctrl.observe_plain_step(&[7], true, 10.0);

        // After 2 plain rounds (`plain_probe_interval = 2`), controller emits a recovery probe!
        let d_probe = collapse_ctrl.select_decision(&[7], true, 15, |_| true);
        assert_eq!(d_probe.mode, MuseDecodeMode::Speculative);
        assert!(d_probe.is_probe);
        assert_eq!(d_probe.draft_width, 1);

        // Acceptance rebounds (accepted=1 in 12ms -> 6 ms/tok < 10 ms/tok plain) -> auto-recovers!
        collapse_ctrl.observe_spec_step(&[7], true, 1, &[1], &[1], 12.0);
        assert!(!collapse_ctrl.is_in_plain_mode(1, true));
        assert_eq!(collapse_ctrl.plain_recovery_count(1, true), 1);

        // Continued high acceptance scales width back up past k=1!
        for _ in 0..8 {
            collapse_ctrl.observe_spec_step(&[7], true, 4, &[4], &[4], 13.0);
        }
        let d_recovered = collapse_ctrl.select_decision(&[7], true, 15, |_| true);
        assert_eq!(d_recovered.mode, MuseDecodeMode::Speculative);
        assert!(d_recovered.draft_width >= 4);

        // 5. Fixed mode (`SM75_DFLASH_ADAPTIVE=0`) stays locked at max width regardless of low EMA.
        let mut fixed_ctrl = MuseAdaptiveDraftController::new(false, 15, 16);
        for _ in 0..5 {
            fixed_ctrl.observe_spec_step(&[9], true, 15, &[15], &[0], 20.0);
        }
        let d_fixed = fixed_ctrl.select_decision(&[9], true, 15, |_| true);
        assert_eq!(d_fixed.draft_width, 15);
        assert_eq!(d_fixed.verify_width, 16);
    }

    #[test]
    fn muse_adaptive_controller_ignores_graph_capture_spike_for_wide_buckets() {
        let mut ctrl = MuseAdaptiveDraftController::new(true, 15, 16);

        // Initial B=1 choice starts at k=15 (fits 1 bm=16 Humming tile).
        let d0 = ctrl.select_decision(&[1], true, 15, |_| true);
        assert_eq!(d0.mode, MuseDecodeMode::Speculative);
        assert_eq!(d0.draft_width, 15);

        // Non-finite / <= 0 durations are ignored and do not consume warmup slots.
        ctrl.observe_spec_step(&[1], true, 15, &[15], &[6], 0.0);
        ctrl.observe_spec_step(&[1], true, 15, &[15], &[6], -10.0);
        ctrl.observe_spec_step(&[1], true, 15, &[15], &[6], f64::NAN);
        ctrl.observe_spec_step(&[1], true, 15, &[15], &[6], f64::INFINITY);
        {
            let st = &ctrl.batch_states[&(1, true)];
            assert_eq!(st.width_obs_count.get(&15).copied().unwrap_or(0), 0);
            assert!(!st.measured_ms.contains_key(&15));
            assert!(st.spec_ms_per_token.is_none());
        }

        // Step 1 (eager warmup = 150 ms) & Step 2 (CUDA Graph capture = 150 ms) on k=15
        // MUST NOT poison `measured_ms[15]` or `spec_ms_per_token` or demote k=15!
        ctrl.observe_spec_step(&[1], true, 15, &[15], &[5], 150.0);
        assert!(!ctrl.batch_states[&(1, true)].measured_ms.contains_key(&15));
        assert!(ctrl.batch_states[&(1, true)].spec_ms_per_token.is_none());
        let d1 = ctrl.select_decision(&[1], true, 15, |_| true);
        assert_eq!(d1.draft_width, 15);

        ctrl.observe_spec_step(&[1], true, 15, &[15], &[6], 150.0);
        assert!(!ctrl.batch_states[&(1, true)].measured_ms.contains_key(&15));
        assert!(ctrl.batch_states[&(1, true)].spec_ms_per_token.is_none());
        let d2 = ctrl.select_decision(&[1], true, 15, |_| true);
        assert_eq!(d2.draft_width, 15);

        // Same immunity for k=7: two 150 ms warmup/capture spikes leave `measured_ms[7]` empty.
        ctrl.observe_spec_step(&[1], true, 7, &[7], &[5], 150.0);
        ctrl.observe_spec_step(&[1], true, 7, &[7], &[5], 150.0);
        assert!(!ctrl.batch_states[&(1, true)].measured_ms.contains_key(&7));
        assert!(ctrl.batch_states[&(1, true)].spec_ms_per_token.is_none());
        let d_after_k7_spikes = ctrl.select_decision(&[1], true, 15, |_| true);
        assert_eq!(d_after_k7_spikes.draft_width, 15);

        // Step 3 steady-state graph replay (`22 ms` on k=15, `21 ms` on k=7) establishes clean baselines.
        ctrl.observe_spec_step(&[1], true, 15, &[15], &[6], 22.0);
        ctrl.observe_spec_step(&[1], true, 7, &[7], &[5], 21.0);
        {
            let st = &ctrl.batch_states[&(1, true)];
            assert!((st.measured_ms[&15] - 22.0).abs() < 1e-9);
            assert!((st.measured_ms[&7] - 21.0).abs() < 1e-9);
            assert!(st.spec_ms_per_token.is_some());
        }
        let d3 = ctrl.select_decision(&[1], true, 15, |_| true);
        assert_eq!(d3.mode, MuseDecodeMode::Speculative);
        assert_eq!(d3.draft_width, 15);
        assert_eq!(d3.verify_width, 16);

        // Step 4 transient outlier (`150 ms` on k=15) is clamped at `2.0 * prev` (`44 ms`),
        // yielding `0.7 * 22.0 + 0.3 * 44.0 = 28.6 ms` instead of unclamped `60.4 ms`.
        ctrl.observe_spec_step(&[1], true, 15, &[15], &[6], 150.0);
        let after_outlier = ctrl.batch_states[&(1, true)].measured_ms[&15];
        assert!(
            (after_outlier - 28.6).abs() < 1e-9,
            "expected clamped EMA 28.6 ms, got {after_outlier}"
        );
        // Steady runs quickly recover and keep k=15 unlocked.
        for _ in 0..3 {
            ctrl.observe_spec_step(&[1], true, 15, &[15], &[7], 22.0);
        }
        let d_steady = ctrl.select_decision(&[1], true, 15, |_| true);
        assert_eq!(d_steady.mode, MuseDecodeMode::Speculative);
        assert_eq!(d_steady.draft_width, 15);
        assert!(!ctrl.is_in_plain_mode(1, true));
    }

    #[test]
    fn muse_swa_ring_and_global_paged_rollback_and_residual_capture_plan() {
        // Residual capture plan for 52L Muse target (`[1, 13, 25, 37, 49]`, H=6656).
        let cap = MuseResidualCapturePlan::new(vec![1, 13, 25, 37, 49], 6656, 16);
        assert_eq!(cap.fc_in_dim, 5 * 6656);
        assert_eq!(cap.capture_slot(1), Some(0));
        assert_eq!(cap.capture_slot(13), Some(1));
        assert_eq!(cap.capture_slot(25), Some(2));
        assert_eq!(cap.capture_slot(37), Some(3));
        assert_eq!(cap.capture_slot(49), Some(4));
        assert_eq!(cap.capture_slot(0), None);
        assert_eq!(cap.capture_slot(51), None);
        assert_eq!(cap.aux_buffer_bytes(16), 16 * 33_280 * 2);
        assert_eq!(cap.row_byte_offset(2, 3), (2 * 33_280 + 3 * 6656) * 2);

        // Exact rollback crossing a 16-token Global Paged KV boundary:
        // pre_verify_len=30, width=16 (len_before=46 -> 3 pages: 16+16+14),
        // accepted_drafts=1 -> keep=2, discard=14, committed_len=32 (exact 2 pages -> release 1 page!).
        let plan = MuseRollbackPlan::compute(
            MuseSeqRollbackSpec {
                seq_slot: 3,
                pre_verify_len: 30,
                verify_width: 16,
                accepted_drafts: 1,
                remaining_output_budget: Some(100),
                verify_row_offset: 16,
            },
            16,
            2048,
            2064,
        )
        .unwrap();
        assert_eq!(plan.keep, 2);
        assert_eq!(plan.discard, 14);
        assert_eq!(plan.committed_len, 32);
        assert_eq!(plan.global_paged.pages_before, 3);
        assert_eq!(plan.global_paged.pages_to_keep, 2);
        assert_eq!(plan.global_paged.pages_to_release, 1);
        assert_eq!(plan.global_paged.new_last_page_len, 16);
        assert!(plan.swa_ring.wrap_safe);
        assert_eq!(plan.swa_ring.new_ring_cursor, 32);
        assert_eq!(plan.swa_ring.paged_swa_drop_pages, 0);

        // Wrapped SWA check (> 2048 tokens) with output budget truncation:
        // pre_verify_len=4096, width=16, accepted=12, remaining_budget=5 -> keep=5, discard=11!
        let wrapped = MuseRollbackPlan::compute(
            MuseSeqRollbackSpec {
                seq_slot: 0,
                pre_verify_len: 4096,
                verify_width: 16,
                accepted_drafts: 12,
                remaining_output_budget: Some(5),
                verify_row_offset: 0,
            },
            16,
            2048,
            2064,
        )
        .unwrap();
        assert_eq!(wrapped.keep, 5);
        assert_eq!(wrapped.discard, 11);
        assert_eq!(wrapped.committed_len, 4101);
        assert!(wrapped.swa_ring.wrap_safe);
        assert_eq!(wrapped.swa_ring.paged_swa_drop_pages, (4101 - 2048) / 16);

        // Undersized ring (`cap == 2048` while `len_before > 2048` and `width == 16`) flags `!wrap_safe`.
        let unsafe_ring = MuseRollbackPlan::compute(
            MuseSeqRollbackSpec {
                seq_slot: 0,
                pre_verify_len: 2048,
                verify_width: 16,
                accepted_drafts: 0,
                remaining_output_budget: None,
                verify_row_offset: 0,
            },
            16,
            2048,
            2048,
        )
        .unwrap();
        assert!(!unsafe_ring.swa_ring.wrap_safe);
    }

    #[test]
    fn dflash2_shared_draft_workspace_hosts_b1_to_b4_and_all_widths_without_duplication() {
        let rt = CudaRuntime::new_mock(4, DEFAULT_MOCK_T10_MEM_BYTES);
        let bindings = DFlash2DraftGraphBindings {
            stream_raw: 0x100,
            embed_tokens_tp: 0x200,
            embed_scale_addr: 0x300,
            embed_is_nvfp4: true,
            lm_head_tp: 0x400,
            lm_head_scale: 0x500,
            lm_head_scale2: 0x600,
            lm_head_mode: 3,
            vocab_start: 0,
            vocab_end: 50_512,
            world_size: 4,
            p2p_staging_addr: 0x700,
        };
        let h = 6656usize;
        let q_dim = 1024usize;
        let kv_dim = 256usize;
        let conv_both_dim = 2 * 2 * (h / 16);
        let inter_local = 4992usize;
        let rank_local = 64usize;
        let vocab_local = 50_512usize;
        let top_k = 16usize;

        let ws = DFlash2SharedDraftWorkspace::new(
            &rt,
            bindings,
            SPEC_DEVICE_CHAIN_MAX_BATCH,
            16,
            15,
            h,
            q_dim,
            kv_dim,
            conv_both_dim,
            inter_local,
            rank_local,
            vocab_local,
            top_k,
            top_k,
            false,
            false,
        )
        .unwrap();
        let single_ws_bytes = ws.vram_bytes();
        assert!(single_ws_bytes > 0);
        assert!(ws.peer_gather_cap_elems >= 4 * 64 * h);

        // Verify ALL `B=1..4` x adaptive widths (`2, 3, 5, 8, 16`) fit inside this ONE shared workspace.
        let mut records: BTreeMap<(usize, usize), DFlash2DraftGraphRecord> = BTreeMap::new();
        for b in 1..=SPEC_DEVICE_CHAIN_MAX_BATCH {
            for &block_size in &[2usize, 3, 5, 8, 16] {
                let k_steps = block_size - 1;
                let t_draft = b * block_size;
                let m_mask = b * k_steps;
                let total_meta_i32 = align4(t_draft) * 2 + align4(b) * 3;
                let topk_elems = m_mask * top_k;
                let total_topk_packed = align4(topk_elems) + topk_elems;
                let rows_per_seq = 1 + k_steps.saturating_sub(1) * top_k;
                let total_edge_in_i32 = align4(b) + align4(m_mask * top_k) + m_mask;
                let total_edge_elems = b * rows_per_seq * top_k + m_mask * top_k;
                assert!(
                    ws.can_host(
                        bindings,
                        b,
                        t_draft,
                        m_mask,
                        total_meta_i32,
                        total_topk_packed,
                        total_edge_in_i32,
                        total_edge_elems,
                        false,
                    ),
                    "shared workspace must host B={b}, block_size={block_size} without rebuild"
                );
                let gkey = (b << 8) | block_size;
                records.insert((b, block_size), DFlash2DraftGraphRecord::new(&rt, gkey, true, 0));
            }
        }
        assert_eq!(records.len(), 20);
        assert_eq!(ws.vram_bytes(), single_ws_bytes);

        // Muse DFlash-2 assistant NVFP4 defaults to 100% deterministic `(sk=0, bm=16)` at `m <= 16`,
        // deterministic `(sk=0, bm=64)` at `m > 16` (`C=4` `m=32` reads 30B weights once!), and
        // opt-in Stream-K `(sk=1, bm=0)` only when `force_sk = true` (`SM75_MUSE_HUMMING_SK=1`).
        assert_eq!(muse_humming_nvfp4_launch_policy(16, 1536, 56, true, false), (0, 16));
        assert_eq!(muse_humming_nvfp4_launch_policy(16, 3072, 56, true, false), (0, 16));
        assert_eq!(muse_humming_nvfp4_launch_policy(16, 4992, 56, true, false), (0, 16));
        assert_eq!(muse_humming_nvfp4_launch_policy(16, 1536, 56, true, true), (1, 0));
        assert_eq!(muse_humming_nvfp4_launch_policy(32, 1536, 56, true, false), (0, 64));
        assert_eq!(muse_humming_nvfp4_launch_policy(32, 4992, 56, true, true), (0, 64));
    }

    #[test]
    fn wave3_w8a16_lm_head_tc_and_p2p_per_tok_64_policy() {
        let rt = CudaRuntime::new_mock(4, DEFAULT_MOCK_T10_MEM_BYTES);
        let mk_shared = |mode: LmHeadQuantMode, n: usize, k: usize, humming_layout: bool, humming_ok: bool| {
            SharedLmHeadInt8 {
                weight: Arc::new(Int8FlatWeight {
                    qweight_flat: rt.alloc_device(16).unwrap(),
                    w_scale: rt.alloc_device(16).unwrap(),
                    n,
                    k,
                    bs_is_humming_layout: humming_layout,
                    humming_supported: AtomicBool::new(humming_ok),
                    humming_sk_supported: AtomicBool::new(false),
                    cublaslt_per_ch: None,
                }),
                mode,
            }
        };

        // W8A16 keeps C=1 (`m_mask <= 8`) strictly on exact W8A16 GEMV (even with decode_w8a8=true),
        // and upgrades C=2..4 (`m_mask = 14, 28`) to Humming IMMA TC when layout & support hold.
        let lm_w8a16 = mk_shared(LmHeadQuantMode::W8A16, 62080, 2048, true, true);
        assert!(!should_use_lm_head_w8a8_tc(&lm_w8a16, 1, 2048, false));
        assert!(!should_use_lm_head_w8a8_tc(&lm_w8a16, 7, 2048, true));
        assert!(!should_use_lm_head_w8a8_tc(&lm_w8a16, 8, 2048, true));
        assert!(should_use_lm_head_w8a8_tc(&lm_w8a16, 9, 2048, false));
        assert!(should_use_lm_head_w8a8_tc(&lm_w8a16, 14, 2048, false));
        assert!(should_use_lm_head_w8a8_tc(&lm_w8a16, 28, 2048, false));
        assert!(!should_use_lm_head_w8a8_tc(&lm_w8a16, 28, 2000, false));

        // Latching `humming_supported = false` or non-Humming layout cleanly falls back to W8A16 GEMV.
        lm_w8a16.weight.humming_supported.store(false, Ordering::Relaxed);
        assert!(!should_use_lm_head_w8a8_tc(&lm_w8a16, 28, 2048, false));
        let lm_non_humming = mk_shared(LmHeadQuantMode::W8A16, 62080, 2048, false, true);
        assert!(!should_use_lm_head_w8a8_tc(&lm_non_humming, 28, 2048, false));

        // Int8Group128 preserves `m_mask > 8 || decode_w8a8`; Fp16 stays false.
        let lm_w8a8 = mk_shared(LmHeadQuantMode::Int8Group128, 62080, 2048, true, true);
        assert!(!should_use_lm_head_w8a8_tc(&lm_w8a8, 7, 2048, false));
        assert!(should_use_lm_head_w8a8_tc(&lm_w8a8, 7, 2048, true));
        assert!(should_use_lm_head_w8a8_tc(&lm_w8a8, 28, 2048, false));
        let lm_fp16 = mk_shared(LmHeadQuantMode::Fp16, 62080, 2048, true, true);
        assert!(!should_use_lm_head_w8a8_tc(&lm_fp16, 28, 2048, true));

        // 1-launch UVA P2P fast AR: covers Qwen4 `t_draft=32, H=2048` (`65_536`) up to `64 x 2048`,
        // and preserves the `<= 32_768` single-CTA cap for arbitrary hidden sizes (e.g. Muse `3328`).
        assert!(dflash2_p2p_fast_ar_eligible(8, 2048));
        assert!(dflash2_p2p_fast_ar_eligible(32, 2048));
        assert!(dflash2_p2p_fast_ar_eligible(64, 2048));
        assert!(!dflash2_p2p_fast_ar_eligible(65, 2048));
        assert!(dflash2_p2p_fast_ar_eligible(8, 3328));
        assert!(!dflash2_p2p_fast_ar_eligible(16, 3328));
        assert!(!dflash2_p2p_fast_ar_eligible(0, 2048));
    }
