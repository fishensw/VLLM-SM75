    use super::*;
    use crate::real_weights::f32_to_f16_bits_clamped;

    fn f32_to_bf16_bits_rne(x: f32) -> u16 {
        let bits = x.to_bits();
        let lsb = (bits >> 16) & 1;
        let round_bias = 0x7FFFu32 + lsb;
        ((bits.wrapping_add(round_bias)) >> 16) as u16
    }

    fn f32_to_fp8_e4m3fn_nearest(x: f32) -> u8 {
        if x.is_nan() {
            return 0x7F;
        }
        let mut best_code = 0u8;
        let mut best_err = f32::INFINITY;
        for code in 0u8..=255u8 {
            let v = fp8_e4m3fn_to_f32(code);
            if v.is_nan() {
                continue;
            }
            let err = (x - v).abs();
            if err < best_err {
                best_err = err;
                best_code = code;
            }
        }
        best_code
    }

    fn dequant_flat(qw: &QuantInt8Weight, row: usize, k_idx: usize) -> f32 {
        let kc = k_idx / INT8_PACK_K;
        let lane = k_idx % INT8_PACK_K;
        let q = qw.qweight_flat[(kc * qw.n + row) * INT8_PACK_K + lane];
        let g = k_idx / INT8_GROUP_SIZE;
        let n_idx = if qw.bs_is_humming_layout {
            humming_bs_perm(row)
        } else {
            row
        };
        let scale = qw.w_scale[g * qw.n + n_idx];
        (q as f32) * scale
    }

    #[test]
    fn fp8_e4m3fn_decoder_matches_ocp_vectors() {
        assert_eq!(fp8_e4m3fn_to_f32(0x00).to_bits(), 0.0f32.to_bits());
        assert_eq!(fp8_e4m3fn_to_f32(0x80).to_bits(), (-0.0f32).to_bits());
        assert_eq!(fp8_e4m3fn_to_f32(0x01), 1.0 / 512.0);
        assert_eq!(fp8_e4m3fn_to_f32(0x07), 7.0 / 512.0);
        assert_eq!(fp8_e4m3fn_to_f32(0x08), 1.0 / 64.0);
        assert_eq!(fp8_e4m3fn_to_f32(0x38), 1.0);
        assert_eq!(fp8_e4m3fn_to_f32(0xB8), -1.0);
        assert_eq!(fp8_e4m3fn_to_f32(0x40), 2.0);
        assert_eq!(fp8_e4m3fn_to_f32(0x7E), 448.0);
        assert_eq!(fp8_e4m3fn_to_f32(0xFE), -448.0);
        assert!(fp8_e4m3fn_to_f32(0x7F).is_nan());
        assert!(fp8_e4m3fn_to_f32(0xFF).is_nan());
    }

    #[test]
    fn humming_bs_perm_is_involution_matching_tile_transpose() {
        for r in 0..256 {
            let p = humming_bs_perm(r);
            assert_eq!(humming_bs_perm(p), r);
            let tile = r / 64;
            let local = r % 64;
            let col8 = local / 8;
            let row8 = local % 8;
            assert_eq!(p, tile * 64 + row8 * 8 + col8);
        }
    }

    #[test]
    fn bf16_and_fp16_quantize_flat_layout_and_sqnr_pass() {
        let (n, k) = (128usize, 256usize);
        let mut src_f32 = vec![0.0f32; n * k];
        for r in 0..n {
            for c in 0..k {
                let s = ((r * 131 + c * 17) as f32 * 0.037).sin();
                let t = ((r * 7 + c * 53) as f32 * 0.019).cos();
                src_f32[r * k + c] = 0.25 * (s + 0.5 * t);
            }
        }
        let bf16: Vec<u16> = src_f32.iter().map(|&v| f32_to_bf16_bits_rne(v)).collect();
        let fp16: Vec<u16> = src_f32.iter().map(|&v| f32_to_f16_bits_clamped(v)).collect();

        let q_bf16 = quantize_bf16_to_int8_g128_flat(&bf16, n, k, true, 35.0).unwrap();
        assert_eq!(q_bf16.qweight_flat.len(), n * k);
        assert_eq!(q_bf16.w_scale.len(), (k / 128) * n);
        assert!(q_bf16.bs_is_humming_layout);
        assert!(q_bf16.sqnr_db >= 40.0, "got {}", q_bf16.sqnr_db);
        assert!(q_bf16.passed_sqnr);

        let q_bf16_plain = quantize_bf16_to_int8_g128_flat(&bf16, n, k, false, 35.0).unwrap();
        assert!(!q_bf16_plain.bs_is_humming_layout);
        assert_eq!(q_bf16.qweight_flat, q_bf16_plain.qweight_flat);
        for g in 0..(k / 128) {
            for r in 0..n {
                assert_eq!(
                    q_bf16.w_scale[g * n + humming_bs_perm(r)].to_bits(),
                    q_bf16_plain.w_scale[g * n + r].to_bits()
                );
            }
        }

        // Verify exact flat coordinate decoding against source BF16.
        for r in [0, 7, 8, 63, 64, 127] {
            for c in [0, 15, 16, 127, 128, 255] {
                let w = bf16_bits_to_f32(bf16[r * k + c]);
                let d = dequant_flat(&q_bf16, r, c);
                assert!((w - d).abs() <= q_bf16.max_abs_err + 1e-6);
            }
        }

        let q_fp16 = quantize_fp16_to_int8_g128_flat(&fp16, n, k, true, 35.0).unwrap();
        assert!(q_fp16.passed_sqnr);
        assert!(q_fp16.sqnr_db >= 40.0, "got {}", q_fp16.sqnr_db);

        // High threshold triggers fallback flag (`passed_sqnr == false`) cleanly.
        let q_strict = quantize_fp16_to_int8_g128_flat(&fp16, n, k, true, 80.0).unwrap();
        assert!(!q_strict.passed_sqnr);
    }

    #[test]
    fn unaligned_n_disables_bs_humming_layout_and_zero_group_uses_unit_scale() {
        let (n, k) = (40usize, 128usize);
        let mut bf16 = vec![0u16; n * k];
        // Leave row 0 all zeros; populate row 1 with exact integers 1..=127.
        for c in 1..128 {
            bf16[k + c] = f32_to_bf16_bits_rne(c as f32);
        }
        let qw = quantize_bf16_to_int8_g128_flat(&bf16, n, k, true, 35.0).unwrap();
        assert!(!qw.bs_is_humming_layout);
        assert_eq!(qw.w_scale[0], 1.0f32);
        for c in 0..k {
            assert_eq!(dequant_flat(&qw, 0, c), 0.0f32);
        }
        assert_eq!(qw.w_scale[1], 1.0f32);
        for c in 0..128 {
            assert_eq!(dequant_flat(&qw, 1, c), c as f32);
        }
        assert!(qw.passed_sqnr);
        assert!(qw.sqnr_db.is_infinite());

        // All-zero tensor -> signal == 0 => SQNR == +inf.
        let zeros = vec![0u16; 64 * 128];
        let qz = quantize_fp16_to_int8_g128_flat(&zeros, 64, 128, true, 35.0).unwrap();
        assert!(qz.bs_is_humming_layout);
        assert!(qz.sqnr_db.is_infinite() && qz.sqnr_db.is_sign_positive());
        assert!(qz.passed_sqnr);
        assert!(qz.w_scale.iter().all(|&s| s == 1.0f32));
        assert!(qz.qweight_flat.iter().all(|&q| q == 0i8));
    }

    #[test]
    fn fp8_block128_quantize_roundtrip_and_non_128_block_k() {
        let (n, k) = (256usize, 256usize);
        let (bn, bk) = (128usize, 128usize);
        let scale_n = n / bn;
        let scale_k = k / bk;
        let w_scale_inv = vec![0.02f32, 0.04f32, 0.03f32, 0.05f32];
        assert_eq!(w_scale_inv.len(), scale_n * scale_k);

        let mut fp8 = vec![0u8; n * k];
        for r in 0..n {
            for c in 0..k {
                let target = ((r * 29 + c * 13) as f32 * 0.071).sin() * 6.0;
                fp8[r * k + c] = f32_to_fp8_e4m3fn_nearest(target);
            }
        }
        let qw =
            quantize_fp8_block128_to_int8_g128_flat(&fp8, &w_scale_inv, n, k, bn, bk, true, 35.0)
                .unwrap();
        assert!(qw.bs_is_humming_layout);
        assert!(qw.passed_sqnr);
        assert!(qw.sqnr_db >= 40.0, "got {}", qw.sqnr_db);

        // Check a non-128 block_k (block_n=64, block_k=64) also works cleanly.
        let s_inv_64 = vec![0.01f32; (n / 64) * (k / 64)];
        let qw64 =
            quantize_fp8_block128_to_int8_g128_flat(&fp8, &s_inv_64, n, k, 64, 64, true, 35.0)
                .unwrap();
        assert!(qw64.passed_sqnr);
        assert!(qw64.sqnr_db >= 40.0, "got {}", qw64.sqnr_db);

        // NaN FP8 input triggers clean fallback rather than leaking NaN scales.
        let mut bad_fp8 = fp8.clone();
        bad_fp8[5] = 0x7F;
        let qbad =
            quantize_fp8_block128_to_int8_g128_flat(&bad_fp8, &w_scale_inv, n, k, bn, bk, true, 35.0)
                .unwrap();
        assert!(!qbad.passed_sqnr);
        assert!(qbad.w_scale.iter().all(|s| s.is_finite()));
    }

    #[test]
    fn shape_and_length_validation_errors() {
        assert!(quantize_bf16_to_int8_g128_flat(&[], 0, 128, true, 35.0).is_err());
        assert!(quantize_bf16_to_int8_g128_flat(&[0; 64 * 64], 64, 64, true, 35.0).is_err());
        assert!(quantize_fp16_to_int8_g128_flat(&[0; 10], 64, 128, true, 35.0).is_err());
        assert!(quantize_fp8_block128_to_int8_g128_flat(
            &[0; 128 * 128],
            &[1.0; 2],
            128,
            128,
            128,
            128,
            true,
            35.0
        )
        .is_err());
        assert!(quantize_fp8_block128_to_int8_g128_flat(
            &[0; 128 * 128],
            &[],
            128,
            128,
            0,
            128,
            true,
            35.0
        )
        .is_err());
    }

    #[test]
    fn round_ties_even_behavior_matches_contract() {
        // Construct values strictly hitting 0.5 and 1.5 ties with amax = 127.0 -> scale = 1.0.
        let (n, k) = (1usize, 128usize);
        let mut fp16 = vec![0u16; k];
        fp16[0] = f32_to_f16_bits_clamped(127.0);
        fp16[1] = f32_to_f16_bits_clamped(0.5); // ties-to-even -> 0
        fp16[2] = f32_to_f16_bits_clamped(1.5); // ties-to-even -> 2
        fp16[3] = f32_to_f16_bits_clamped(2.5); // ties-to-even -> 2
        fp16[4] = f32_to_f16_bits_clamped(-1.5); // ties-to-even -> -2
        fp16[5] = f32_to_f16_bits_clamped(-0.5); // ties-to-even -> 0
        let qw = quantize_fp16_to_int8_g128_flat(&fp16, n, k, false, 35.0).unwrap();
        assert_eq!(qw.w_scale[0], 1.0f32);
        assert_eq!(qw.qweight_flat[0], 127);
        assert_eq!(qw.qweight_flat[1], 0);
        assert_eq!(qw.qweight_flat[2], 2);
        assert_eq!(qw.qweight_flat[3], 2);
        assert_eq!(qw.qweight_flat[4], -2);
        assert_eq!(qw.qweight_flat[5], 0);
    }

    #[test]
    fn never_quantize_hard_locks_all_five_categories_and_alignment() {
        // Category 1: MoE router & shared expert gate.
        assert!(should_never_quantize_tensor("model.layers.0.mlp.gate.weight", 256, 2048));
        assert!(should_never_quantize_tensor("model.layers.0.block_sparse_moe.gate.weight", 256, 2048));
        assert!(should_never_quantize_tensor("model.layers.0.mlp.shared_expert_gate.weight", 64, 2048));
        assert!(should_never_quantize_tensor("model.layers.0.mlp.router.weight", 256, 2048));

        // Category 2: QSA Indexer.
        assert!(should_never_quantize_tensor("model.layers.3.self_attn.index_qk_proj.weight", 512, 2048));
        assert!(should_never_quantize_tensor("model.layers.3.self_attn.indexer.wq_b.weight", 512, 2048));
        assert!(should_never_quantize_tensor("model.layers.3.self_attn.indexer.k_proj.weight", 128, 2048));

        // Category 3: embed_tokens, lm_head, norms.
        assert!(should_never_quantize_tensor("model.embed_tokens.weight", 248320, 2048));
        assert!(should_never_quantize_tensor("lm_head.weight", 62080, 2048));
        assert!(is_lm_head_tensor("lm_head.weight"));
        assert!(is_lm_head_tensor("model.lm_head.weight"));
        assert!(!is_lm_head_tensor("model.layers.0.self_attn.q_proj.weight"));
        assert!(should_never_quantize_tensor("model.layers.0.input_layernorm.weight", 2048, 2048));
        assert!(should_never_quantize_tensor("model.layers.0.self_attn.q_norm.weight", 256, 256));
        assert!(should_never_quantize_tensor("model.norm.weight", 2048, 2048));

        // Category 4: GDN SSM scalars/conv & PLE/Engram.
        assert!(should_never_quantize_tensor("model.layers.0.linear_attn.A_log", 64, 128));
        assert!(should_never_quantize_tensor("model.layers.0.linear_attn.dt_bias", 64, 128));
        assert!(should_never_quantize_tensor("model.layers.0.linear_attn.conv1d.weight", 8192, 128));
        assert!(should_never_quantize_tensor("model.layers.2.ple.conv1d.weight", 8192, 128));
        assert!(should_never_quantize_tensor("model.layers.2.ple.gate_proj.weight", 2048, 2048));
        assert!(should_never_quantize_tensor("model.layers.2.ple_engram.weight", 2048, 2048));

        // Category 5: NVFP4 routed expert weights.
        assert!(should_never_quantize_tensor("model.layers.0.mlp.experts.0.down_proj.weight", 2048, 512));
        assert!(should_never_quantize_tensor("model.layers.0.mlp.experts.0.gate_proj.weight_packed", 512, 1024));
        assert!(should_never_quantize_tensor("model.layers.0.mlp.experts.0.gate_proj.weight_scale", 512, 128));

        // Category 6: Small or unaligned projections (including zero dimensions).
        assert!(should_never_quantize_tensor("model.layers.0.self_attn.q_proj.weight", 0, 2048));
        assert!(should_never_quantize_tensor("model.layers.0.self_attn.q_proj.weight", 2048, 0));
        assert!(should_never_quantize_tensor("model.layers.0.self_attn.q_proj.weight", 32, 2048));
        assert!(should_never_quantize_tensor("model.layers.0.self_attn.q_proj.weight", 96, 2048));
        assert!(should_never_quantize_tensor("model.layers.0.self_attn.q_proj.weight", 2048, 64));
        assert!(should_never_quantize_tensor("model.layers.0.self_attn.q_proj.weight", 2048, 192));

        // Eligible dense projections (including SwiGLU gate_proj, shared_expert, and names
        // merely containing "ple_" as an inner substring like "example_proj") MUST pass!
        assert!(!should_never_quantize_tensor("model.layers.0.mlp.example_proj.weight", 2048, 2048));
        assert!(!should_never_quantize_tensor("model.layers.0.self_attn.q_proj.weight", 4096, 2048));
        assert!(!should_never_quantize_tensor("model.layers.0.self_attn.o_proj.weight", 2048, 4096));
        assert!(!should_never_quantize_tensor("model.layers.0.linear_attn.in_proj_qkv.weight", 6144, 2048));
        assert!(!should_never_quantize_tensor("model.layers.0.mlp.shared_expert.gate_proj.weight", 512, 2048));
        assert!(!should_never_quantize_tensor("model.layers.0.mlp.shared_expert.gate_up_proj.weight", 1024, 2048));
        assert!(!should_never_quantize_tensor("model.layers.0.mlp.down_proj.weight", 5120, 17408));
        assert!(!should_never_quantize_tensor("model.layers.0.hc.phi_pre.weight", 256, 8192));
    }

    #[test]
    fn direct_fp8_sliced_quant_avoids_fp16_clamping_and_matches_full() {
        // Construct a [128, 256] FP8 E4M3FN matrix with block-128 scale 200.0 so max FP8 (448.0 * 200 = 89600.0)
        // exceeds FP16 max (65504.0): direct FP8 -> FP32 -> INT8-G128 preserves exact dynamic range!
        let (full_n, full_k) = (128usize, 256usize);
        let mut raw_fp8 = vec![0u8; full_n * full_k];
        for r in 0..full_n {
            for c in 0..full_k {
                // Mix normal FP8 codes including 0x7E (448.0) and signed values.
                let code = match (r + c) % 6 {
                    0 => 0x7Eu8, // +448.0 -> +89600.0 (would clamp to 65504.0 via FP16!)
                    1 => 0xFEu8, // -448.0 -> -89600.0
                    2 => 0x48u8, // +4.0
                    3 => 0xC8u8, // -4.0
                    4 => 0x38u8, // +1.0
                    _ => 0xB8u8, // -1.0
                };
                raw_fp8[r * full_k + c] = code;
            }
        }
        let scales = vec![200.0f32, 0.5f32]; // [1, 2] block-128 scales
        let scale_bytes: Vec<u8> = scales.iter().flat_map(|s| s.to_le_bytes()).collect();

        // 1. Row-range slice [64..128) (TP=2 row shard) directly FP8 -> FP32 -> INT8-G128.
        let q_rows = quantize_fp8_row_ranges_to_int8_g128_flat(
            &raw_fp8,
            full_n,
            full_k,
            &[(64, 64)],
            &scale_bytes,
            SafeDType::F32,
            &[1, 2],
            (128, 128),
            true,
            35.0,
            "test_row_slice",
        )
        .unwrap();
        assert_eq!(q_rows.n, 64);
        assert_eq!(q_rows.k, 256);
        assert!(q_rows.passed_sqnr && q_rows.sqnr_db > 45.0);
        // Group 0 has amax = 448 * 200 = 89600 -> scale = 89600 / 127 = 705.5118 (NOT clamped to 65504 / 127 = 515.78!).
        let s0 = q_rows.w_scale[humming_bs_perm(0)];
        assert!((s0 - (89600.0f32 / 127.0f32)).abs() < 1e-2, "expected ~705.51, got {s0}");

        // 2. Column-slice [0..128) (TP=2 col shard) directly FP8 -> FP32 -> INT8-G128.
        let q_cols = quantize_fp8_col_slice_to_int8_g128_flat(
            &raw_fp8,
            full_n,
            full_k,
            0,
            128,
            &scale_bytes,
            SafeDType::F32,
            &[1, 2],
            (128, 128),
            true,
            35.0,
            "test_col_slice",
        )
        .unwrap();
        assert_eq!(q_cols.n, 128);
        assert_eq!(q_cols.k, 128);
        assert!(q_cols.passed_sqnr && q_cols.sqnr_db > 45.0);
        let s_col0 = q_cols.w_scale[humming_bs_perm(0)];
        assert!((s_col0 - (89600.0f32 / 127.0f32)).abs() < 1e-2);

        // 3. Direct F32 quant matches FP8 col-slice bit-for-bit.
        let mut f32_col = vec![0.0f32; full_n * 128];
        for r in 0..full_n {
            for c in 0..128 {
                f32_col[r * 128 + c] = fp8_e4m3fn_to_f32(raw_fp8[r * full_k + c]) * 200.0f32;
            }
        }
        let q_f32 = quantize_f32_to_int8_g128_flat(&f32_col, full_n, 128, true, 35.0).unwrap();
        assert_eq!(q_cols.qweight_flat, q_f32.qweight_flat);
        assert_eq!(q_cols.w_scale, q_f32.w_scale);
    }
