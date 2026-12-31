//! Authoritative `PrecisionMode` Single-Source-of-Truth (SSOT) unit tests for
//! `VLLM-SM75-RT v0.2.2-beta11` (`sm75-core`).

use sm75_core::config::{
    DenseQuantMode, LmHeadQuantMode, ModelArch, MoePrefillAccumMode, PrecisionMode, PrefillArDType,
    QsaIndexerDType, QuantScheme, Sm75Config,
};
use sm75_core::tuning::{
    canonical_tuning_descriptors, expand_precision_mode, expand_precision_mode_for_arch,
    infer_precision_mode, infer_precision_mode_for_arch, recommended_precision_mode,
    resolve_moe_prefill_accum, scan_debug_env_overrides_from_iter, AutoBool, CliEmitMode,
    DebugOverrides, DualFp16ResolvedMode, EffectiveRuntimeConfig, HardwareTopologyProfile,
    ParamSource, RtTuningConfig, SCHEMA_HASH,
};

const GIB: u64 = 1024 * 1024 * 1024;

#[test]
fn precision_mode_bijection_all_pairs_and_parse_aliases() {
    let dense_all = [
        DenseQuantMode::Fp16,
        DenseQuantMode::Int8Group128,
        DenseQuantMode::W8A16,
    ];
    let lm_all = [
        LmHeadQuantMode::Fp16,
        LmHeadQuantMode::W8A16,
        LmHeadQuantMode::Int8Group128,
    ];

    for d in dense_all {
        for l in lm_all {
            let inferred = infer_precision_mode(d, l);
            match (d, l) {
                (DenseQuantMode::Fp16, LmHeadQuantMode::Fp16) => {
                    assert_eq!(inferred, PrecisionMode::Fp16Quality);
                }
                (DenseQuantMode::Int8Group128, LmHeadQuantMode::W8A16) => {
                    assert_eq!(inferred, PrecisionMode::Int8Speed);
                }
                _ => assert_eq!(inferred, PrecisionMode::Custom),
            }
            assert_eq!(
                expand_precision_mode(inferred, d, l),
                (d, l),
                "round-trip bijection broken for ({d:?}, {l:?})"
            );
        }
    }

    assert_eq!(
        expand_precision_mode(
            PrecisionMode::Fp16Quality,
            DenseQuantMode::W8A16,
            LmHeadQuantMode::Int8Group128
        ),
        (DenseQuantMode::Fp16, LmHeadQuantMode::Fp16)
    );
    assert_eq!(
        expand_precision_mode(
            PrecisionMode::Int8Speed,
            DenseQuantMode::Fp16,
            LmHeadQuantMode::Fp16
        ),
        (DenseQuantMode::Int8Group128, LmHeadQuantMode::W8A16)
    );

    for raw in [
        "",
        "fp16_quality",
        "fp16-quality",
        "FP16",
        "quality",
        "lossless",
        "default",
    ] {
        assert_eq!(
            PrecisionMode::parse_str(raw).unwrap(),
            PrecisionMode::Fp16Quality,
            "alias '{raw}' should parse to Fp16Quality"
        );
    }
    for raw in [
        "int8_speed",
        "int8-speed",
        "INT8",
        "speed",
        "turbo",
        "int8_turbo",
        "fast",
        "sm75",
    ] {
        assert_eq!(
            PrecisionMode::parse_str(raw).unwrap(),
            PrecisionMode::Int8Speed,
            "alias '{raw}' should parse to Int8Speed"
        );
    }
    assert_eq!(
        PrecisionMode::parse_str("custom").unwrap(),
        PrecisionMode::Custom
    );
    assert!(PrecisionMode::parse_str("fp4_lossy").is_err());
    assert!(PrecisionMode::parse_str("bogus").is_err());
}

#[test]
fn precision_mode_hardware_guardrails() {
    // All architectures & quants (including native 1-byte Humming FP8 Qwen3.8-27B on 16G)
    // default to lossless `Fp16Quality` (INT8 Turbo OFF).
    assert_eq!(
        recommended_precision_mode(ModelArch::Qwen38Dense27B, QuantScheme::Fp8, 4, 16 * GIB),
        PrecisionMode::Fp16Quality
    );
    assert_eq!(
        recommended_precision_mode(ModelArch::Qwen38Dense27B, QuantScheme::Fp8, 2, 16 * GIB),
        PrecisionMode::Fp16Quality
    );
    assert_eq!(
        recommended_precision_mode(ModelArch::Qwen38Dense27B, QuantScheme::Fp8, 4, 24 * GIB),
        PrecisionMode::Fp16Quality
    );
    assert_eq!(
        recommended_precision_mode(ModelArch::Qwen38Dense27B, QuantScheme::Fp8, 8, 16 * GIB),
        PrecisionMode::Fp16Quality
    );
    assert_eq!(
        recommended_precision_mode(
            ModelArch::Qwen4Moe35BA3B,
            QuantScheme::Nvfp4Mixed,
            4,
            16 * GIB
        ),
        PrecisionMode::Fp16Quality
    );
    assert_eq!(
        recommended_precision_mode(
            ModelArch::MuseGlimmer15_30B,
            QuantScheme::Nvfp4Mixed,
            4,
            16 * GIB
        ),
        PrecisionMode::Fp16Quality
    );
}

#[test]
fn resolve_qwen4_tp2_16g_lifts_chunk_and_frees_weight_vram() {
    let hw2 = HardwareTopologyProfile::for_synthetic(2, 16.0, 56, false, 64.0);

    let mut cfg_fp16 = RtTuningConfig::default();
    cfg_fp16.precision_mode = PrecisionMode::Fp16Quality;
    let eff_fp16 = EffectiveRuntimeConfig::resolve_with_typed_debug_overrides(
        &cfg_fp16,
        &hw2,
        ModelArch::Qwen4Moe35BA3B,
        QuantScheme::Nvfp4Mixed,
        DebugOverrides::default(),
    );

    let mut cfg_int8 = RtTuningConfig::default();
    cfg_int8.precision_mode = PrecisionMode::Int8Speed;
    let eff_int8 = EffectiveRuntimeConfig::resolve_with_typed_debug_overrides(
        &cfg_int8,
        &hw2,
        ModelArch::Qwen4Moe35BA3B,
        QuantScheme::Nvfp4Mixed,
        DebugOverrides::default(),
    );

    assert_eq!(eff_fp16.precision_mode, PrecisionMode::Fp16Quality);
    assert_eq!(eff_fp16.dense_quant, DenseQuantMode::Fp16);
    assert_eq!(eff_fp16.lm_head_quant, LmHeadQuantMode::Fp16);
    assert_eq!(eff_fp16.prefill_chunk_tokens, 2_048);
    assert_eq!(eff_fp16.dual_fp16_cache_policy, AutoBool::Auto);
    assert_eq!(eff_fp16.dual_fp16_cache, DualFp16ResolvedMode::Off);

    assert_eq!(eff_int8.precision_mode, PrecisionMode::Int8Speed);
    assert_eq!(eff_int8.dense_quant, DenseQuantMode::Int8Group128);
    assert_eq!(eff_int8.lm_head_quant, LmHeadQuantMode::W8A16);
    assert_eq!(eff_int8.prefill_chunk_tokens, 5_120);
    assert_eq!(eff_int8.dual_fp16_cache_policy, AutoBool::Auto);
    assert_eq!(eff_int8.dual_fp16_cache, DualFp16ResolvedMode::Off);

    assert!(
        eff_int8.estimated_free_after_weights_bytes > eff_fp16.estimated_free_after_weights_bytes,
        "Int8Speed must reduce estimated weight VRAM (free bytes {} <= {})",
        eff_int8.estimated_free_after_weights_bytes,
        eff_fp16.estimated_free_after_weights_bytes
    );
    assert!(
        eff_int8.estimated_kv_bytes_per_rank > eff_fp16.estimated_kv_bytes_per_rank,
        "Int8Speed must expand KV budget per rank ({} <= {})",
        eff_int8.estimated_kv_bytes_per_rank,
        eff_fp16.estimated_kv_bytes_per_rank
    );

    // Qwen4-NVFP4 keeps exact `fp32` moe_prefill_accum in BOTH Fp16Quality and Int8Speed (protects
    // E2M1 dynamic range & 2-CTA NVFP4 kernel); Qwen4-FP8 auto-enables `fp16_prescaled` ONLY in Int8Speed.
    assert_eq!(eff_fp16.moe_prefill_accum, MoePrefillAccumMode::Fp32);
    assert_eq!(eff_int8.moe_prefill_accum, MoePrefillAccumMode::Fp32);
    assert_eq!(eff_int8.prefill_ar_dtype, PrefillArDType::Int8);
    assert_eq!(eff_int8.qsa_indexer_dtype, QsaIndexerDType::Int8);

    let eff_fp8_int8 = EffectiveRuntimeConfig::resolve_with_typed_debug_overrides(
        &cfg_int8,
        &hw2,
        ModelArch::Qwen4Moe35BA3B,
        QuantScheme::Fp8,
        DebugOverrides::default(),
    );
    assert_eq!(eff_fp8_int8.precision_mode, PrecisionMode::Int8Speed);
    assert_eq!(
        eff_fp8_int8.moe_prefill_accum,
        MoePrefillAccumMode::Fp16Prescaled
    );
    assert_eq!(eff_fp8_int8.prefill_ar_dtype, PrefillArDType::Int8);
    assert_eq!(eff_fp8_int8.qsa_indexer_dtype, QsaIndexerDType::Int8);

    let eff_fp8_fp16 = EffectiveRuntimeConfig::resolve_with_typed_debug_overrides(
        &cfg_fp16,
        &hw2,
        ModelArch::Qwen4Moe35BA3B,
        QuantScheme::Fp8,
        DebugOverrides::default(),
    );
    assert_eq!(eff_fp8_fp16.moe_prefill_accum, MoePrefillAccumMode::Fp32);
    assert_eq!(eff_fp8_fp16.prefill_ar_dtype, PrefillArDType::Fp16);
    assert_eq!(eff_fp8_fp16.qsa_indexer_dtype, QsaIndexerDType::Fp16);

    // Promoted standard env vars MUST NOT be flagged as debug overrides.
    assert!(scan_debug_env_overrides_from_iter([
        ("SM75_PREFILL_AR_DTYPE", "int8"),
        ("SM75_QSA_INDEXER_DTYPE", "int8"),
        ("SM75_MOE_PREFILL_ACCUM", "fp16_prescaled"),
    ])
    .is_empty());
}

#[test]
fn resolve_muse_hard_locks_fp16_quality_with_chinese_rationale() {
    let hw4 = HardwareTopologyProfile::reference_4xt10();
    let mut cfg = RtTuningConfig::default();
    cfg.precision_mode = PrecisionMode::Int8Speed;
    cfg.dense_quant = DenseQuantMode::Int8Group128;
    cfg.lm_head_quant = LmHeadQuantMode::W8A16;

    let eff = EffectiveRuntimeConfig::resolve_with_typed_debug_overrides(
        &cfg,
        &hw4,
        ModelArch::MuseGlimmer15_30B,
        QuantScheme::Nvfp4Mixed,
        DebugOverrides::default(),
    );
    assert_eq!(eff.precision_mode, PrecisionMode::Fp16Quality);
    assert_eq!(eff.dense_quant, DenseQuantMode::Fp16);
    assert_eq!(eff.lm_head_quant, LmHeadQuantMode::Fp16);
    assert_eq!(eff.prefill_ar_dtype, PrefillArDType::Fp16);
    assert_eq!(eff.qsa_indexer_dtype, QsaIndexerDType::Fp16);
    assert_eq!(eff.moe_prefill_accum, MoePrefillAccumMode::Fp32);
    assert!(!eff.hc_prefill_imma);
    assert!(!eff.int8_cublaslt_prefill);
    assert!(!eff.decode_w8a8);
    let pm = eff
        .resolved_params
        .iter()
        .find(|p| p.key == "precision_mode")
        .expect("precision_mode entry must be present");
    assert!(
        pm.reason_zh.contains("Muse-Glimmer") && pm.reason_zh.contains("NVFP4"),
        "unexpected Muse lock reason_zh: {}",
        pm.reason_zh
    );
}

#[test]
fn resolve_dual_fp16_auto_cli_minimal_and_schema_descriptor() {
    let hw4 = HardwareTopologyProfile::reference_4xt10();

    // Fp16Quality -> dual_fp16_cache == Off, Minimal CLI emits 0 precision flags.
    let mut cfg_fp16 = RtTuningConfig::default();
    cfg_fp16.precision_mode = PrecisionMode::Fp16Quality;
    let eff_fp16 = EffectiveRuntimeConfig::resolve_with_typed_debug_overrides(
        &cfg_fp16,
        &hw4,
        ModelArch::Qwen4Moe35BA3B,
        QuantScheme::Nvfp4Mixed,
        DebugOverrides::default(),
    );
    assert_eq!(eff_fp16.dual_fp16_cache, DualFp16ResolvedMode::Off);
    let cli_fp16 = eff_fp16.to_cli_args(CliEmitMode::Minimal);
    for flag in [
        "--precision-mode",
        "--dense-quant",
        "--lm-head-quant",
        "--int8-sqnr-min-db",
    ] {
        assert!(
            !cli_fp16.iter().any(|t| t == flag),
            "Fp16Quality Minimal CLI must omit {flag}, got {cli_fp16:?}"
        );
    }

    // Int8Speed -> dual_fp16_cache == Off, Minimal CLI emits single concise `--precision-mode int8_speed` and zero SM75_*.
    let mut cfg_int8 = RtTuningConfig::default();
    cfg_int8.precision_mode = PrecisionMode::Int8Speed;
    let eff_int8 = EffectiveRuntimeConfig::resolve_with_typed_debug_overrides(
        &cfg_int8,
        &hw4,
        ModelArch::Qwen4Moe35BA3B,
        QuantScheme::Nvfp4Mixed,
        DebugOverrides::default(),
    );
    assert_eq!(eff_int8.dual_fp16_cache, DualFp16ResolvedMode::Off);
    let cli_int8 = eff_int8.to_cli_args(CliEmitMode::Minimal);
    assert!(
        cli_int8
            .windows(2)
            .any(|w| w[0] == "--precision-mode" && w[1] == "int8_speed"),
        "Int8Speed Minimal CLI must emit --precision-mode int8_speed, got {cli_int8:?}"
    );
    assert!(!cli_int8.iter().any(|t| t == "--dense-quant"));
    assert!(!cli_int8.iter().any(|t| t == "--lm-head-quant"));
    assert!(!cli_int8.iter().any(|t| t == "--prefill-ar-dtype"));
    assert!(!cli_int8.iter().any(|t| t == "--qsa-indexer-dtype"));
    assert!(!cli_int8.iter().any(|t| t == "--moe-prefill-accum"));
    assert!(
        !cli_int8.iter().any(|t| t.contains("SM75_")),
        "Minimal CLI must not leak SM75_* env vars: {cli_int8:?}"
    );

    // Custom (W8A16, Fp16) -> Minimal CLI emits only non-default `--dense-quant w8a16`.
    let mut cfg_custom = RtTuningConfig::default();
    cfg_custom.precision_mode = PrecisionMode::Custom;
    cfg_custom.dense_quant = DenseQuantMode::W8A16;
    cfg_custom.lm_head_quant = LmHeadQuantMode::Fp16;
    let eff_custom = EffectiveRuntimeConfig::resolve_with_typed_debug_overrides(
        &cfg_custom,
        &hw4,
        ModelArch::Qwen4Moe35BA3B,
        QuantScheme::Nvfp4Mixed,
        DebugOverrides::default(),
    );
    assert_eq!(eff_custom.precision_mode, PrecisionMode::Custom);
    let cli_custom = eff_custom.to_cli_args(CliEmitMode::Minimal);
    assert!(!cli_custom.iter().any(|t| t == "--precision-mode"));
    assert!(cli_custom
        .windows(2)
        .any(|w| w[0] == "--dense-quant" && w[1] == "w8a16"));
    assert!(!cli_custom.iter().any(|t| t == "--lm-head-quant"));

    // Schema hash & canonical Tier-1/Tier-3 precision descriptors.
    assert_eq!(SCHEMA_HASH, "c701-v022-beta11-int8v2-ssot-20261231");
    let descriptors = canonical_tuning_descriptors();
    let pm_desc = descriptors
        .iter()
        .find(|d| d.key == "precision_mode")
        .expect("canonical_tuning_descriptors must contain precision_mode");
    assert_eq!(pm_desc.tier, 1);
    assert_eq!(pm_desc.group, "precision");
    assert_eq!(pm_desc.cli_flag, "--precision-mode");
    assert_eq!(pm_desc.env_var, "SM75_PRECISION_MODE");
    assert_eq!(pm_desc.default, serde_json::json!("fp16_quality"));
    assert!(pm_desc.restart_required);

    for (key, flag, env) in [
        ("prefill_ar_dtype", "--prefill-ar-dtype", "SM75_PREFILL_AR_DTYPE"),
        ("qsa_indexer_dtype", "--qsa-indexer-dtype", "SM75_QSA_INDEXER_DTYPE"),
        ("moe_prefill_accum", "--moe-prefill-accum", "SM75_MOE_PREFILL_ACCUM"),
    ] {
        let d = descriptors
            .iter()
            .find(|p| p.key == key)
            .unwrap_or_else(|| panic!("missing descriptor for {key}"));
        assert_eq!(d.tier, 3);
        assert_eq!(d.group, "precision");
        assert_eq!(d.cli_flag, flag);
        assert_eq!(d.env_var, env);
    }
}

#[test]
fn beta11_arch_aware_bijection_qwen38_no_false_custom_and_rollbacks() {
    let hw4 = HardwareTopologyProfile::reference_4xt10();

    // 1. Qwen3.8 has no QSA Indexer or MoE: Int8Speed locks qsa_indexer_dtype=Fp16,
    //    moe_prefill_accum=Fp32, and MUST stay PrecisionMode::Int8Speed (never false Custom!).
    let mut q38_int8 = RtTuningConfig::default();
    q38_int8.precision_mode = PrecisionMode::Int8Speed;
    let eff_q38 = EffectiveRuntimeConfig::resolve_with_typed_debug_overrides(
        &q38_int8,
        &hw4,
        ModelArch::Qwen38Dense27B,
        QuantScheme::Fp8,
        DebugOverrides::default(),
    );
    assert_eq!(eff_q38.precision_mode, PrecisionMode::Int8Speed);
    assert_eq!(eff_q38.dense_quant, DenseQuantMode::Int8Group128);
    assert_eq!(eff_q38.lm_head_quant, LmHeadQuantMode::W8A16);
    assert_eq!(eff_q38.prefill_ar_dtype, PrefillArDType::Int8);
    assert_eq!(eff_q38.qsa_indexer_dtype, QsaIndexerDType::Fp16);
    assert_eq!(eff_q38.moe_prefill_accum, MoePrefillAccumMode::Fp32);
    assert!(!eff_q38.int8_cublaslt_prefill);
    let q38_fp = eff_q38.prefill_fast_path_flags();
    assert!(q38_fp.prefill_ar_i8);
    assert!(!q38_fp.qsa_indexer_i8);
    assert!(!q38_fp.moe_fp16_prescaled);

    // 2. Arch-aware bijection round-trip across Qwen4 FP8, Qwen4 NVFP4, Qwen3.8, and Muse.
    for (arch, quant) in [
        (ModelArch::Qwen4Moe35BA3B, QuantScheme::Fp8),
        (ModelArch::Qwen4Moe35BA3B, QuantScheme::Nvfp4Mixed),
        (ModelArch::Qwen38Dense27B, QuantScheme::Fp8),
    ] {
        for mode in [PrecisionMode::Fp16Quality, PrecisionMode::Int8Speed] {
            let b = expand_precision_mode_for_arch(
                arch,
                quant,
                mode,
                DenseQuantMode::Fp16,
                LmHeadQuantMode::Fp16,
                PrefillArDType::Fp16,
                QsaIndexerDType::Fp16,
                MoePrefillAccumMode::Auto,
            );
            assert_eq!(
                infer_precision_mode_for_arch(
                    arch,
                    quant,
                    b.dense_quant,
                    b.lm_head_quant,
                    b.prefill_ar_dtype,
                    b.qsa_indexer_dtype,
                    b.moe_prefill_accum,
                ),
                mode
            );
        }
    }

    // Qwen4-FP8 explicit fp32 rollback on top of INT8 bundle flips to Custom cleanly;
    // Qwen4-NVFP4 explicit fp32 stays Int8Speed cleanly.
    assert_eq!(
        infer_precision_mode_for_arch(
            ModelArch::Qwen4Moe35BA3B,
            QuantScheme::Fp8,
            DenseQuantMode::Int8Group128,
            LmHeadQuantMode::W8A16,
            PrefillArDType::Int8,
            QsaIndexerDType::Int8,
            MoePrefillAccumMode::Fp32,
        ),
        PrecisionMode::Custom
    );
    assert_eq!(
        infer_precision_mode_for_arch(
            ModelArch::Qwen4Moe35BA3B,
            QuantScheme::Nvfp4Mixed,
            DenseQuantMode::Int8Group128,
            LmHeadQuantMode::W8A16,
            PrefillArDType::Int8,
            QsaIndexerDType::Int8,
            MoePrefillAccumMode::Fp32,
        ),
        PrecisionMode::Int8Speed
    );

    // 3. Fp16Quality strictly rejects explicit moe_prefill_accum=fp16_prescaled on Sm75Config.
    let mut bad_fp16 = Sm75Config {
        arch: ModelArch::Qwen4Moe35BA3B,
        quant: QuantScheme::Fp8,
        precision_mode: PrecisionMode::Fp16Quality,
        moe_prefill_accum: MoePrefillAccumMode::Fp16Prescaled,
        ..Default::default()
    };
    assert!(bad_fp16.normalize_and_validate().is_err());

    assert_eq!(
        resolve_moe_prefill_accum(
            ModelArch::Qwen4Moe35BA3B,
            QuantScheme::Fp8,
            PrecisionMode::Fp16Quality,
            MoePrefillAccumMode::Fp16Prescaled,
        ),
        MoePrefillAccumMode::Fp32
    );

    // 4. Pool-2 QsaIndexerDType SSOT byte sizing & tags.
    assert_eq!(QsaIndexerDType::Fp16.format_tag(), 0);
    assert_eq!(QsaIndexerDType::Int8.format_tag(), 1);
    assert_eq!(QsaIndexerDType::Fp16.manifest_tag(), "fp16");
    assert_eq!(QsaIndexerDType::Int8.manifest_tag(), "int8_soa132");
    assert_eq!(QsaIndexerDType::Fp16.bytes_per_compressed_page(4, 128), 1024);
    assert_eq!(QsaIndexerDType::Fp16.bytes_per_compressed_page(8, 128), 2048);
    assert_eq!(QsaIndexerDType::Fp16.bytes_per_compressed_page(16, 128), 4096);
    assert_eq!(QsaIndexerDType::Int8.bytes_per_compressed_page(4, 128), 528);
    assert_eq!(QsaIndexerDType::Int8.bytes_per_compressed_page(8, 128), 1056);
    assert_eq!(QsaIndexerDType::Int8.bytes_per_compressed_page(16, 128), 2112);

    // 5. Rollback debug env vars fold into fingerprint and force FP16 cleanly.
    let mut q4_int8 = RtTuningConfig::default();
    q4_int8.precision_mode = PrecisionMode::Int8Speed;
    let eff_base = EffectiveRuntimeConfig::resolve_with_typed_debug_overrides(
        &q4_int8,
        &hw4,
        ModelArch::Qwen4Moe35BA3B,
        QuantScheme::Fp8,
        DebugOverrides::default(),
    );
    let base_fp = eff_base.prefill_fast_path_flags();
    assert!(base_fp.hc_int8_imma);
    assert!(base_fp.prefill_ar_i8);
    assert!(base_fp.qsa_indexer_i8);
    assert!(base_fp.moe_fp16_prescaled);

    let ov_ar = DebugOverrides::from_iter([("SM75_PREFILL_AR_FORCE_FP16", "1")]);
    assert_eq!(ov_ar.entries.len(), 1);
    assert_eq!(ov_ar.entries[0].category, "collectives_ab");
    let eff_ar_rb = EffectiveRuntimeConfig::resolve_with_typed_debug_overrides(
        &q4_int8,
        &hw4,
        ModelArch::Qwen4Moe35BA3B,
        QuantScheme::Fp8,
        ov_ar,
    );
    assert_eq!(eff_ar_rb.prefill_ar_dtype, PrefillArDType::Fp16);
    assert!(!eff_ar_rb.prefill_ar_oneway_d2h);
    assert!(!eff_ar_rb.prefill_fast_path_flags().prefill_ar_i8);
    assert_ne!(eff_ar_rb.config_fingerprint, eff_base.config_fingerprint);
    assert_eq!(
        eff_ar_rb
            .resolved_params
            .iter()
            .find(|p| p.key == "prefill_ar_dtype")
            .map(|p| p.source),
        Some(ParamSource::Env)
    );

    let ov_oneway = DebugOverrides::from_iter([("SM75_PREFILL_AR_ONEWAY_D2H", "1")]);
    let eff_oneway = EffectiveRuntimeConfig::resolve_with_typed_debug_overrides(
        &q4_int8,
        &hw4,
        ModelArch::Qwen4Moe35BA3B,
        QuantScheme::Fp8,
        ov_oneway,
    );
    assert_eq!(eff_oneway.prefill_ar_dtype, PrefillArDType::Int8);
    assert!(eff_oneway.prefill_ar_oneway_d2h);
    assert_ne!(eff_oneway.config_fingerprint, eff_base.config_fingerprint);

    let ov_idx = DebugOverrides::from_iter([("SM75_QSA_INDEXER_FORCE_FP16", "1")]);
    assert_eq!(ov_idx.entries.len(), 1);
    assert_eq!(ov_idx.entries[0].category, "kernel_ab");
    let eff_idx_rb = EffectiveRuntimeConfig::resolve_with_typed_debug_overrides(
        &q4_int8,
        &hw4,
        ModelArch::Qwen4Moe35BA3B,
        QuantScheme::Fp8,
        ov_idx,
    );
    assert_eq!(eff_idx_rb.qsa_indexer_dtype, QsaIndexerDType::Fp16);
    assert!(!eff_idx_rb.prefill_fast_path_flags().qsa_indexer_i8);
    assert_ne!(eff_idx_rb.config_fingerprint, eff_base.config_fingerprint);
}
