use super::*;
use crate::bench::*;
use crate::cli::*;
use crate::config_builder::*;
use crate::startup::*;
use sm75_core::config::{
    DenseQuantMode, LmHeadQuantMode, DEFAULT_MAX_AUDIOS_PER_PROMPT, DEFAULT_MAX_VIDEOS_PER_PROMPT,
    DEFAULT_VIDEO_FPS, DEFAULT_VIDEO_MAX_FRAMES,
};
use sm75_core::{
    DecodedImage, KvCacheDType, ModelArch, ParallelTopology, QuantScheme, SamplingParams,
    Sm75Config, Sm75Error,
};
use sm75_engine::EngineTopologyPlan;
use sm75_server::{ExecutionRequest, ParserKind};
use sm75_vision::{
    estimate_muse_image_tokens, MuseVisionConfig, MuseVisionMode, MuseVisionTransformer,
    VideoPreprocessConfig, MUSE_MAX_IMAGE_TOKENS,
};
use std::path::Path;

#[test]
fn cli_parses_auto_max_len_and_watch_your_norms() {
    let cli = Cli::try_parse_from([
        "sm75-rt",
        "--arch",
        "qwen4",
        "--quant",
        "nvfp4",
        "--kv-cache-dtype",
        "nvfp4",
        "--max-model-len",
        "-1",
        "--moe-top-k",
        "4",
        "--spec-method",
        "dflash2",
        "--draft-model",
        "/models/dflash2",
        "--num-spec-tokens",
        "7",
        "--tp",
        "4",
        "--ep",
        "4",
        "--dcp",
        "2",
        "--check-config",
    ])
    .unwrap();

    let cfg = build_config(&cli).unwrap();
    assert_eq!(cfg.max_model_len, -1);
    assert_eq!(cfg.effective_moe_top_k(), 4);
    assert!(cfg.moe_norm_calibration, "k=4 != k_train=8 must enable token_alpha");
    assert_eq!(cfg.spec_mode.method_name(), "dflash2");
    assert_eq!(cfg.topology.tp, 4);
    assert_eq!(cfg.topology.ep, 4);
    assert_eq!(cfg.topology.dcp, 2);

    let stats = estimate_kv_stats(&cfg);
    let combined = format_ultra_combined_capacity_line(&stats);
    assert!(combined.contains("GPU KV cache size:"));
    assert!(combined.contains("Maximum concurrency for"));
}

#[test]
fn cli_parses_qwen38_dspark_and_auto_keyword() {
    let cli = Cli::try_parse_from([
        "sm75-rt",
        "--arch",
        "qwen38",
        "--quant",
        "fp8",
        "--kv-cache-dtype",
        "fp8",
        "--max-model-len",
        "auto",
        "--spec-method",
        "dspark",
        "--draft-model",
        "/models/dspark",
        "--tp",
        "8",
        "--check-config",
    ])
    .unwrap();

    let cfg = build_config(&cli).unwrap();
    assert_eq!(cfg.arch, ModelArch::Qwen38Dense27B);
    assert_eq!(cfg.max_model_len, -1);
    assert!(!cfg.moe_norm_calibration);
    assert_eq!(cfg.spec_mode.method_name(), "dspark");
    assert_eq!(cfg.topology.tp, 8);
    assert_eq!(cfg.topology.dcp, 4);
}

#[test]
fn cli_parses_verify_real_weights_flags() {
    let cli = Cli::try_parse_from([
        "sm75-rt",
        "--verify-real-weights",
        "/models/RadixArk/Qwen4-35B-A3B-NVFP4",
        "--device",
        "2",
        "--verify-output-json",
        "/tmp/verify.json",
    ])
    .unwrap();
    assert_eq!(
        cli.verify_real_weights.as_deref(),
        Some(Path::new("/models/RadixArk/Qwen4-35B-A3B-NVFP4"))
    );
    assert_eq!(cli.device, 2);
    assert_eq!(
        cli.verify_output_json.as_deref(),
        Some(Path::new("/tmp/verify.json"))
    );
}

#[test]
fn cli_parses_bench_real_model_flags() {
    let cli = Cli::try_parse_from([
        "sm75-rt",
        "--bench-real-model",
        "/models/RadixArk/Qwen4-35B-A3B-NVFP4",
        "--tp",
        "4",
        "--ep",
        "4",
        "--kv-cache-dtype",
        "nvfp4",
        "--prompt",
        "Hello Qwen4",
        "--max-new-tokens",
        "32",
        "--prompt-lens",
        "512,2048,4096",
        "--concurrency-list",
        "1,4",
        "--bench-output-json",
        "/tmp/bench.json",
    ])
    .unwrap();
    assert_eq!(
        cli.bench_real_model.as_deref(),
        Some(Path::new("/models/RadixArk/Qwen4-35B-A3B-NVFP4"))
    );
    assert_eq!(cli.tp, 4);
    assert_eq!(cli.ep, Some(4));
    assert_eq!(cli.prompt, "Hello Qwen4");
    assert_eq!(cli.max_new_tokens, 32);
    assert_eq!(parse_u32_csv(cli.prompt_lens.as_deref().unwrap()).unwrap(), vec![512, 2048, 4096]);
    assert_eq!(
        parse_u32_csv(cli.concurrency_list.as_deref().unwrap()).unwrap(),
        vec![1, 4]
    );
    assert_eq!(
        cli.bench_output_json.as_deref(),
        Some(Path::new("/tmp/bench.json"))
    );
}

#[test]
fn default_nccl_env_applies_missing_and_preserves_overrides() {
    let store = std::cell::RefCell::new(std::collections::HashMap::<String, String>::new());
    store
        .borrow_mut()
        .insert("NCCL_P2P_LEVEL".to_string(), "NVL".to_string());
    store
        .borrow_mut()
        .insert("NCCL_BUFFSIZE".to_string(), "16777216".to_string());

    let applied = apply_default_nccl_env_with(
        |k| store.borrow().contains_key(k),
        |k, v| {
            store.borrow_mut().insert(k.to_string(), v.to_string());
        },
    );

    let store = store.into_inner();
    assert_eq!(DEFAULT_NCCL_ENV.len(), 10);
    assert!(DEFAULT_NCCL_ENV.contains(&("NCCL_BUFFSIZE", "4194304")));
    assert_eq!(applied.len(), 8);
    assert_eq!(store.get("NCCL_P2P_LEVEL").map(String::as_str), Some("NVL"));
    assert_eq!(store.get("NCCL_BUFFSIZE").map(String::as_str), Some("16777216"));
    assert_eq!(store.get("NCCL_P2P_DISABLE").map(String::as_str), Some("0"));
    assert_eq!(store.get("NCCL_IB_DISABLE").map(String::as_str), Some("1"));
    assert_eq!(store.get("NCCL_NET").map(String::as_str), Some("Socket"));
    assert_eq!(store.get("NCCL_SOCKET_IFNAME").map(String::as_str), Some("lo"));
    assert_eq!(store.get("NCCL_GIN_ENABLE").map(String::as_str), Some("0"));
    assert_eq!(store.get("NCCL_SHM_DISABLE").map(String::as_str), Some("0"));
    assert_eq!(store.get("NCCL_CUMEM_ENABLE").map(String::as_str), Some("0"));
    assert_eq!(
        store.get("NCCL_IGNORE_CPU_AFFINITY").map(String::as_str),
        Some("1")
    );
    assert_eq!(store.get("NCCL_ALGO"), None);
}

#[test]
fn cli_defaults_kv_cache_dtype_to_fp8_and_allows_all_overrides() {
    let cli = Cli::try_parse_from(["sm75-rt", "--check-config"]).unwrap();
    let cfg = build_config(&cli).unwrap();
    assert_eq!(cfg.kv_dtype, KvCacheDType::Fp8);

    for (raw, expected) in [
        ("fp16", KvCacheDType::Fp16),
        ("fp8", KvCacheDType::Fp8),
        ("nvfp4", KvCacheDType::Nvfp4),
    ] {
        let cli_ovr = Cli::try_parse_from([
            "sm75-rt",
            "--kv-cache-dtype",
            raw,
            "--check-config",
        ])
        .unwrap();
        let cfg_ovr = build_config(&cli_ovr).unwrap();
        assert_eq!(cfg_ovr.kv_dtype, expected);
    }
}

#[test]
fn cli_defaults_dense_and_lm_head_quant_and_allows_all_combos() {
    let cli = Cli::try_parse_from(["sm75-rt", "--check-config"]).unwrap();
    let cfg = build_config(&cli).unwrap();
    assert_eq!(cfg.dense_quant, DenseQuantMode::Int8Group128);
    assert_eq!(cfg.lm_head_quant, LmHeadQuantMode::W8A16);
    assert_eq!(cfg.int8_sqnr_min_db, 35.0);

    for (dense_raw, dense_exp) in [
        ("int8-group128", DenseQuantMode::Int8Group128),
        ("w8a16", DenseQuantMode::W8A16),
        ("fp16", DenseQuantMode::Fp16),
    ] {
        for (lm_raw, lm_exp) in [
            ("w8a16", LmHeadQuantMode::W8A16),
            ("fp16", LmHeadQuantMode::Fp16),
            ("int8-group128", LmHeadQuantMode::Int8Group128),
        ] {
            let cli_ovr = Cli::try_parse_from([
                "sm75-rt",
                "--dense-quant",
                dense_raw,
                "--lm-head-quant",
                lm_raw,
                "--int8-sqnr-min-db",
                "38.5",
                "--kv-cache-dtype",
                "nvfp4",
                "--spec-method",
                "dflash2",
                "--draft-model",
                "/models/dflash2",
                "--check-config",
            ])
            .unwrap();
            let cfg_ovr = build_config(&cli_ovr).unwrap();
            assert_eq!(cfg_ovr.dense_quant, dense_exp);
            assert_eq!(cfg_ovr.lm_head_quant, lm_exp);
            assert_eq!(cfg_ovr.int8_sqnr_min_db, 38.5);
            assert_eq!(cfg_ovr.kv_dtype, KvCacheDType::Nvfp4);
            assert_eq!(cfg_ovr.spec_mode.method_name(), "dflash2");
        }
    }
}

#[test]
fn check_config_topology_plan_8gpu_tp8_dcp4_and_dp2_tp4() {
    let cli_tp8 = Cli::try_parse_from([
        "sm75-rt",
        "--arch",
        "qwen4",
        "--quant",
        "nvfp4",
        "--kv-cache-dtype",
        "nvfp4",
        "--tp",
        "8",
        "--ep",
        "8",
        "--dcp",
        "4",
        "--dp",
        "1",
        "--check-config",
    ])
    .unwrap();
    let cfg_tp8 = build_config(&cli_tp8).unwrap();
    let plan_tp8 = EngineTopologyPlan::from_config(&cfg_tp8).unwrap();
    assert_eq!(plan_tp8.world_size, 8);
    assert_eq!(plan_tp8.num_islands, 1);
    assert_eq!(plan_tp8.local_experts_per_rank, 32);
    assert_eq!(plan_tp8.dcp_qsa_packed_m, 8);
    assert!(plan_tp8.qsa_block_m_full);
    assert!(plan_tp8.dual_root_complex);
    assert!(plan_tp8.all_islands_disjoint());
    let json_tp8 = topology_plan_to_json(&plan_tp8);
    assert_eq!(json_tp8["world_size"], 8);
    assert_eq!(json_tp8["all_islands_disjoint"], true);

    let cli_dp2 = Cli::try_parse_from([
        "sm75-rt",
        "--arch",
        "qwen4",
        "--quant",
        "nvfp4",
        "--kv-cache-dtype",
        "nvfp4",
        "--tp",
        "4",
        "--ep",
        "4",
        "--dcp",
        "2",
        "--dp",
        "2",
        "--check-config",
    ])
    .unwrap();
    let cfg_dp2 = build_config(&cli_dp2).unwrap();
    let plan_dp2 = EngineTopologyPlan::from_config(&cfg_dp2).unwrap();
    assert_eq!(plan_dp2.world_size, 8);
    assert_eq!(plan_dp2.num_islands, 2);
    assert_eq!(plan_dp2.island_plans[0].device_ids, vec![0, 1, 2, 3]);
    assert_eq!(plan_dp2.island_plans[1].device_ids, vec![4, 5, 6, 7]);
    assert!(plan_dp2.all_islands_disjoint());
    assert!(plan_dp2.dual_root_complex);

    let cli_bad = Cli::try_parse_from([
        "sm75-rt",
        "--arch",
        "qwen4",
        "--tp",
        "4",
        "--ep",
        "8",
        "--dcp",
        "2",
        "--dp",
        "2",
        "--check-config",
    ])
    .unwrap();
    assert!(build_config(&cli_bad).is_err());

    // Default quant when omitted without a checkpoint dir remains Nvfp4Mixed.
    let cli_def = Cli::try_parse_from(["sm75-rt", "--check-config"]).unwrap();
    assert_eq!(build_config(&cli_def).unwrap().quant, QuantScheme::Nvfp4Mixed);
    let cli_fp8 = Cli::try_parse_from(["sm75-rt", "--quant", "fp8", "--check-config"]).unwrap();
    assert_eq!(build_config(&cli_fp8).unwrap().quant, QuantScheme::Fp8);

    // Unified topology contract: 8-GPU Qwen4 defaults to ep=4, dcp=4 when omitted.
    let cli_8gpu_auto = Cli::try_parse_from([
        "sm75-rt",
        "--arch",
        "qwen4",
        "--tp",
        "8",
        "--dp",
        "1",
        "--check-config",
    ])
    .unwrap();
    let cfg_8gpu_auto = build_config(&cli_8gpu_auto).unwrap();
    assert_eq!(cfg_8gpu_auto.topology.ep, 4);
    assert_eq!(cfg_8gpu_auto.topology.dcp, 4);
    let plan_8gpu_auto = EngineTopologyPlan::from_config(&cfg_8gpu_auto).unwrap();
    let stats_8gpu_auto = kv_stats_from_topology_plan(&cfg_8gpu_auto, &plan_8gpu_auto);
    assert_eq!(stats_8gpu_auto.total_gpu_kv_tokens, plan_8gpu_auto.aggregate_gpu_kv_tokens);
    assert_eq!(stats_8gpu_auto.gpu_kv_bytes_per_rank, plan_8gpu_auto.estimated_kv_bytes_per_rank);
    assert_eq!(stats_8gpu_auto.effective_max_model_len, plan_8gpu_auto.effective_max_model_len);

    // DP=4 x TP=2 on Qwen4 derives per-island TP=2 defaults (ep=2, dcp=1) instead of world=8 defaults.
    let cli_dp4_tp2 = Cli::try_parse_from([
        "sm75-rt",
        "--arch",
        "qwen4",
        "--tp",
        "2",
        "--dp",
        "4",
        "--check-config",
    ])
    .unwrap();
    let cfg_dp4_tp2 = build_config(&cli_dp4_tp2).unwrap();
    assert_eq!(cfg_dp4_tp2.topology.ep, 2);
    assert_eq!(cfg_dp4_tp2.topology.dcp, 1);
    assert!(EngineTopologyPlan::from_config(&cfg_dp4_tp2).unwrap().dual_root_complex);
}

#[test]
fn check_config_24gib_titan_fallback_only_for_out_of_kv_blocks() {
    // 1. Default 16 GiB T10 path: Qwen4-NVFP4 TP4 fits without fallback.
    let cli_t10 = Cli::try_parse_from([
        "sm75-rt",
        "--arch",
        "qwen4",
        "--quant",
        "nvfp4",
        "--kv-cache-dtype",
        "nvfp4",
        "--tp",
        "4",
        "--ep",
        "4",
        "--dcp",
        "2",
        "--dp",
        "1",
        "--check-config",
    ])
    .unwrap();
    let cfg_t10 = build_config(&cli_t10).unwrap();
    let (plan_t10, used_fb_t10) = plan_topology_for_check_config(&cfg_t10).unwrap();
    assert!(!used_fb_t10);
    assert_eq!(plan_t10.total_gpu_mem_bytes_per_rank, 16 * 1024 * 1024 * 1024);

    // 2. Qwen4-FP8 TP2 exceeds 16 GiB T10 (OutOfKvBlocks) -> falls back to 24 GiB Titan RTX.
    let cli_titan = Cli::try_parse_from([
        "sm75-rt",
        "--arch",
        "qwen4",
        "--quant",
        "fp8",
        "--kv-cache-dtype",
        "fp8",
        "--tp",
        "2",
        "--ep",
        "1",
        "--dcp",
        "1",
        "--dp",
        "1",
        "--check-config",
    ])
    .unwrap();
    let cfg_titan = build_config(&cli_titan).unwrap();
    assert!(matches!(
        EngineTopologyPlan::from_config(&cfg_titan),
        Err(Sm75Error::OutOfKvBlocks(_))
    ));
    let (plan_titan, used_fb_titan) = plan_topology_for_check_config(&cfg_titan).unwrap();
    assert!(used_fb_titan);
    assert_eq!(plan_titan.total_gpu_mem_bytes_per_rank, TITAN_RTX_24GIB_BYTES);
    assert!(plan_titan.estimated_kv_bytes_per_rank > 0);

    // 3. InvalidConfig (ep=8 on tp=4) is rejected upfront by build_config() and must NOT
    // trigger 24 GiB fallback in plan_topology_for_check_config().
    let cli_bad = Cli::try_parse_from([
        "sm75-rt",
        "--arch",
        "qwen4",
        "--tp",
        "4",
        "--ep",
        "8",
        "--dcp",
        "2",
        "--dp",
        "2",
        "--check-config",
    ])
    .unwrap();
    assert!(build_config(&cli_bad).is_err());
    let cfg_bad = Sm75Config {
        arch: ModelArch::Qwen4Moe35BA3B,
        topology: ParallelTopology {
            tp: 4,
            ep: 8,
            dcp: 2,
            dp: 2,
        },
        ..Default::default()
    };
    assert!(matches!(
        plan_topology_for_check_config(&cfg_bad),
        Err(Sm75Error::InvalidConfig(_))
    ));
}

#[test]
fn cli_vision_flag_and_diagnostic_subcommands_preserve_compat() {
    assert!(resolve_vision_enabled(VisionArg::Auto, true));
    assert!(!resolve_vision_enabled(VisionArg::Auto, false));
    assert!(!resolve_vision_enabled(VisionArg::Off, true));
    assert!(!resolve_vision_enabled(VisionArg::Off, false));

    let cli_off = Cli::try_parse_from(["sm75-rt", "--vision", "off", "--check-config"]).unwrap();
    assert_eq!(cli_off.vision, VisionArg::Off);
    assert!(cli_off.command.is_none());
    assert!(!build_config(&cli_off).unwrap().vision_enabled);

    let cli_serve =
        Cli::try_parse_from(["sm75-rt", "serve", "--model", "/models/qwen4", "--port", "9000"])
            .unwrap();
    assert!(matches!(cli_serve.command, Some(Command::Serve)));
    assert_eq!(cli_serve.model, "/models/qwen4");
    assert_eq!(cli_serve.port, 9000);

    let cli_doc = Cli::try_parse_from(["sm75-rt", "doctor", "--json", "--skip-p2p"]).unwrap();
    match cli_doc.command {
        Some(Command::Doctor(ref d)) => {
            assert!(d.json);
            assert!(d.skip_p2p);
        }
        other => panic!("expected Doctor subcommand, got {other:?}"),
    }

    let cli_plan_after = Cli::try_parse_from([
        "sm75-rt",
        "plan",
        "--model",
        "/models/qwen4",
        "--tp",
        "4",
        "--vision",
        "off",
        "--pack",
        "/cache/rank0.sm75pack",
        "--json",
    ])
    .unwrap();
    assert_eq!(cli_plan_after.model, "/models/qwen4");
    assert_eq!(cli_plan_after.tp, 4);
    assert_eq!(cli_plan_after.vision, VisionArg::Off);
    match cli_plan_after.command {
        Some(Command::Plan(ref p)) => {
            assert!(p.json);
            assert_eq!(p.pack.as_deref(), Some(Path::new("/cache/rank0.sm75pack")));
        }
        other => panic!("expected Plan subcommand, got {other:?}"),
    }

    let cli_plan_before =
        Cli::try_parse_from(["sm75-rt", "--model", "/models/qwen4", "plan", "--json"]).unwrap();
    assert_eq!(cli_plan_before.model, "/models/qwen4");
    assert!(matches!(cli_plan_before.command, Some(Command::Plan(_))));

    let cli_audit = Cli::try_parse_from([
        "sm75-rt",
        "audit-ptx",
        "--strict",
        "--aot-so",
        "/opt/libvllm_sm75_aot.so",
        "--humming-so",
        "/opt/libhumming_sm75_aot.so",
        "--json",
    ])
    .unwrap();
    match cli_audit.command {
        Some(Command::AuditPtx(ref a)) => {
            assert!(a.strict);
            assert!(a.json);
            assert_eq!(
                a.aot_so.as_deref(),
                Some(Path::new("/opt/libvllm_sm75_aot.so"))
            );
            assert_eq!(
                a.humming_so.as_deref(),
                Some(Path::new("/opt/libhumming_sm75_aot.so"))
            );
        }
        other => panic!("expected AuditPtx subcommand, got {other:?}"),
    }
}

#[test]
fn vision_disabled_adapter_rejects_image_requests_with_clear_400_message() {
    let rt = CudaRuntime::new_mock(2, sm75_cuda::DEFAULT_MOCK_T10_MEM_BYTES);
    let mut cfg = Sm75Config {
        arch: ModelArch::Qwen4Moe35BA3B,
        quant: QuantScheme::Nvfp4Mixed,
        kv_dtype: KvCacheDType::Fp8,
        vision_enabled: false,
        topology: ParallelTopology::auto_for_gpus(2, ModelArch::Qwen4Moe35BA3B, false),
        ..Default::default()
    };
    cfg.normalize_and_validate().unwrap();
    let engine = Arc::new(Sm75Engine::start(cfg.clone(), rt).unwrap());
    let tok = Arc::new(Sm75Tokenizer::fallback_byte());
    let vg = cfg
        .geometry()
        .vision
        .unwrap_or_else(|| VisionGeometry::qwen_default(cfg.geometry().hidden_size));
    let adapter = EngineServerAdapter {
        engine: Arc::clone(&engine),
        vision: None,
        muse_vision: None,
        vision_enabled: false,
        has_audio_tower: false,
        tokenizer: tok,
        preprocess_cfg: PreprocessConfig::from_geometry(&vg),
        video_preprocess_cfg: VideoPreprocessConfig::from_geometry(&vg),
        spatial_merge_size: vg.spatial_merge_size.max(1),
        parser_kind: ParserKind::Qwen4,
    };
    let err = adapter
        .decode_images_from_sources(&["/tmp/img.png"], 8)
        .unwrap_err();
    assert_eq!(err.to_string(), "invalid configuration: vision disabled (SM75_VISION=0)");
    assert!(err.to_string().contains("vision disabled (SM75_VISION=0)"));
    engine.shutdown();
}

#[test]
fn cli_parses_muse_glimmer_aliases_defaults_and_topologies() {
    for arch_alias in ["muse_glimmer", "muse-glimmer", "muse", "muse_glimmer_1_5_30b"] {
        let cli = Cli::try_parse_from([
            "sm75-rt",
            "--arch",
            arch_alias,
            "--quant",
            "nvfp4",
            "--tp",
            "4",
            "--check-config",
        ])
        .unwrap();
        let cfg = build_config(&cli).unwrap();
        assert_eq!(cfg.arch, ModelArch::MuseGlimmer15_30B);
        assert_eq!(cfg.served_model_name, "Muse-Glimmer-1.5-30B-NVFP4");
        assert_eq!(cfg.effective_moe_top_k(), 0);
        assert!(!cfg.moe_norm_calibration);
        assert_eq!(resolve_parser_kind(cli.parser, cfg.arch), ParserKind::MuseGlimmer);
        assert_eq!(cfg.topology.ep, 1);
        assert_eq!(cfg.topology.dcp, 1);
    }

    for parser_alias in ["muse_glimmer", "muse"] {
        let cli = Cli::try_parse_from([
            "sm75-rt",
            "--arch",
            "muse_glimmer",
            "--parser",
            parser_alias,
            "--check-config",
        ])
        .unwrap();
        assert_eq!(resolve_parser_kind(cli.parser, ModelArch::MuseGlimmer15_30B), ParserKind::MuseGlimmer);
    }

    // detect_arch_fallback matches name containing `muse`/`glimmer` and `config.json` `model_type == "muse_glimmer"`.
    let cli_by_name = Cli::try_parse_from([
        "sm75-rt",
        "--model",
        "Muse-Glimmer-1.5-30B-NVFP4",
        "--tp",
        "2",
        "--check-config",
    ])
    .unwrap();
    assert_eq!(
        detect_arch_fallback(&cli_by_name, "/nonexistent/Muse-Glimmer-1.5-30B-NVFP4"),
        ModelArch::MuseGlimmer15_30B
    );
    let tmp_dir = std::env::temp_dir().join(format!(
        "sm75_muse_detect_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&tmp_dir);
    std::fs::create_dir_all(&tmp_dir).unwrap();
    std::fs::write(
        tmp_dir.join("config.json"),
        r#"{"model_type":"muse_glimmer","text_config":{"model_type":"muse_glimmer_text"}}"#,
    )
    .unwrap();
    let cli_by_cfg = Cli::try_parse_from([
        "sm75-rt",
        "--model",
        &tmp_dir.display().to_string(),
        "--tp",
        "2",
        "--check-config",
    ])
    .unwrap();
    assert_eq!(
        detect_arch_fallback(&cli_by_cfg, &tmp_dir.display().to_string()),
        ModelArch::MuseGlimmer15_30B
    );
    let _ = std::fs::remove_dir_all(&tmp_dir);

    // Validate TP2, TP4, TP8, and DP2xTP2 1M planning via check-config topology helper.
    for (tp, dp) in [("2", "1"), ("4", "1"), ("8", "1"), ("2", "2")] {
        let cli_topo = Cli::try_parse_from([
            "sm75-rt",
            "--arch",
            "muse",
            "--tp",
            tp,
            "--dp",
            dp,
            "--max-model-len",
            "1048576",
            "--check-config",
        ])
        .unwrap();
        let cfg_topo = build_config(&cli_topo).unwrap();
        let (plan, used_fb) = plan_topology_for_check_config(&cfg_topo).unwrap();
        assert!(!used_fb);
        assert!(plan.total_gpu_kv_tokens_per_island >= 1_048_576);
        assert!(plan.all_islands_disjoint());
    }

    // Verify Muse vision token estimator & preprocessor hooks compile and match 4096 cap.
    let (grid, toks) = estimate_muse_image_tokens(448, 448, MUSE_MAX_IMAGE_TOKENS).unwrap();
    assert_eq!(MUSE_MAX_IMAGE_TOKENS, 4096);
    assert_eq!(grid, [1, 32, 32]);
    assert_eq!(toks, 256);

    // Verify speculative CLI aliases (`T1B-H3` contract) & `--spec-adaptive` parsing.
    let cli_spec_alias = Cli::try_parse_from([
        "sm75-rt",
        "--arch",
        "muse_glimmer",
        "--speculative-method",
        "dflash2",
        "--speculative-draft-model",
        "/models/muse-draft",
        "--num-speculative-tokens",
        "7",
        "--spec-adaptive=true",
        "--check-config",
    ])
    .unwrap();
    let cfg_spec_alias = build_config(&cli_spec_alias).unwrap();
    assert_eq!(cfg_spec_alias.spec_mode.method_name(), "dflash2");
    assert_eq!(cfg_spec_alias.spec_mode.num_draft_tokens(), 7);
    assert_eq!(cli_spec_alias.spec_adaptive, Some(true));
    let cli_spec_bare = Cli::try_parse_from([
        "sm75-rt",
        "--spec-adaptive",
        "serve",
    ])
    .unwrap();
    assert_eq!(cli_spec_bare.spec_adaptive, Some(true));
    assert!(matches!(cli_spec_bare.command, Some(Command::Serve)));
    assert_eq!(
        parse_spec_adaptive_from_args(&["--spec-adaptive=0".to_string()]),
        Some(false)
    );
    assert_eq!(
        parse_spec_adaptive_from_args(&["--spec-adaptive".to_string()]),
        Some(true)
    );
}

#[test]
fn muse_glimmer_ephemeral_vision_adapter_encodes_without_hard_reject() {
    let rt = CudaRuntime::new_mock(2, sm75_cuda::DEFAULT_MOCK_T10_MEM_BYTES);
    let mut cfg = Sm75Config {
        arch: ModelArch::MuseGlimmer15_30B,
        quant: QuantScheme::Nvfp4Mixed,
        kv_dtype: KvCacheDType::Fp8,
        vision_enabled: true,
        topology: ParallelTopology::auto_for_gpus(2, ModelArch::MuseGlimmer15_30B, false),
        ..Default::default()
    };
    cfg.normalize_and_validate().unwrap();
    let engine = Arc::new(Sm75Engine::start(cfg.clone(), rt).unwrap());
    let tok = Arc::new(Sm75Tokenizer::fallback_byte());
    let vg = cfg
        .geometry()
        .vision
        .unwrap_or_else(|| VisionGeometry::muse_glimmer_default(cfg.geometry().hidden_size));
    let tiny_cfg = MuseVisionConfig {
        num_layers: 1,
        hidden_size: 16,
        intermediate_size: 32,
        num_heads: 4,
        layer_norm_eps: 1e-5,
        pos_emb_height: 4,
        pos_emb_width: 4,
        rope_theta: 10_000.0,
        use_ij_pos_encoding: true,
        patch_size: 14,
        merge_size: 2,
        temporal_patch_size: 2,
        max_image_tokens: MUSE_MAX_IMAGE_TOKENS,
        adapter_hidden_size: 16,
        out_hidden_size: 32,
        layer_is_window: vec![true],
    };
    let muse_vit = MuseVisionTransformer::new(tiny_cfg, MuseVisionMode::Ephemeral).unwrap();
    assert_eq!(muse_vit.resident_gpu_bytes(), 0);
    assert_eq!(muse_vit.ephemeral_active_gpu_bytes(), 0);

    let adapter = EngineServerAdapter {
        engine: Arc::clone(&engine),
        vision: None,
        muse_vision: Some(muse_vit),
        vision_enabled: true,
        has_audio_tower: false,
        tokenizer: tok,
        preprocess_cfg: PreprocessConfig::from_geometry(&vg),
        video_preprocess_cfg: VideoPreprocessConfig::from_geometry(&vg),
        spatial_merge_size: vg.spatial_merge_size.max(1),
        parser_kind: ParserKind::MuseGlimmer,
    };
    let img = DecodedImage {
        width: 448,
        height: 448,
        rgb_bytes: vec![128u8; 448 * 448 * 3],
        content_hash: [7u8; 32],
    };
    let mut prompt_token_ids = Vec::with_capacity(258);
    prompt_token_ids.push(1u32);
    prompt_token_ids.resize(257, 200_092u32);
    prompt_token_ids.push(2u32);
    let req = ExecutionRequest {
        request_id: "muse-vis-ephemeral-1".to_string(),
        prompt_token_ids,
        sampling: SamplingParams {
            max_tokens: 1,
            ..Default::default()
        },
        images: vec![img],
        media: Vec::new(),
        mm_block_hashes: vec![[7u8; 32]],
        vision_token_positions: (1..=256).collect(),
        enable_thinking: false,
        has_tools: false,
        first_tool_name: None,
    };
    let _rx = adapter
        .submit(req)
        .expect("Muse Ephemeral Vision adapter must encode images without HTTP 500 rejection");
    let mv = adapter.muse_vision.as_ref().unwrap();
    assert_eq!(mv.resident_gpu_bytes(), 0);
    assert_eq!(mv.ephemeral_active_gpu_bytes(), 0);
    engine.shutdown();
}

#[test]
fn cli_parses_v0220_ssd_embed_cache_and_chunk_12k_flags() {
    let cli_def = Cli::try_parse_from(["sm75-rt", "serve"]).unwrap();
    let cfg_def = build_config(&cli_def).unwrap();
    assert_eq!(cfg_def.ssd_cache.ssd_cache_dir, None);
    assert_eq!(cfg_def.ssd_cache.ssd_cache_max_gb, 256);
    assert_eq!(cfg_def.ssd_cache.ssd_cache_interval_tokens, 98_304);
    assert_eq!(cfg_def.image_embed_cache_mb, 2048);
    assert_eq!(cfg_def.prefill_chunk_12k_mode, "auto");

    let cli_plan = Cli::try_parse_from([
        "sm75-rt",
        "plan",
        "--arch",
        "qwen4",
        "--tp",
        "8",
        "--ssd-cache-dir",
        "/tmp/sm75-ssd-cache",
        "--ssd-cache-max-gb",
        "512",
        "--ssd-cache-interval-tokens",
        "65536",
        "--image-embed-cache-mb",
        "1024",
        "--prefill-chunk-12k",
        "1",
        "--json",
    ])
    .unwrap();
    let cfg_plan = build_config(&cli_plan).unwrap();
    assert_eq!(
        cfg_plan.ssd_cache.ssd_cache_dir.as_deref(),
        Some("/tmp/sm75-ssd-cache")
    );
    assert_eq!(cfg_plan.ssd_cache.ssd_cache_max_gb, 512);
    assert_eq!(cfg_plan.ssd_cache.ssd_cache_interval_tokens, 65_536);
    assert_eq!(cfg_plan.image_embed_cache_mb, 1024);
    assert_eq!(cfg_plan.prefill_chunk_12k_mode, "1");

    assert!(Cli::try_parse_from([
        "sm75-rt",
        "plan",
        "--prefill-chunk-12k",
        "invalid",
    ])
    .is_err());

    // P1-2: --max-num-batched-tokens default tracks plan.rs (12288 / 5120 / 2048).
    let q4_tp4 = build_config(
        &Cli::try_parse_from(["sm75-rt", "serve", "--arch", "qwen4", "--tp", "4"]).unwrap(),
    )
    .unwrap();
    assert_eq!(q4_tp4.max_num_batched_tokens, 12_288);
    let q4_tp4_off = build_config(
        &Cli::try_parse_from([
            "sm75-rt",
            "serve",
            "--arch",
            "qwen4",
            "--tp",
            "4",
            "--prefill-chunk-12k",
            "0",
        ])
        .unwrap(),
    )
    .unwrap();
    assert_eq!(q4_tp4_off.max_num_batched_tokens, 5_120);
    let muse_tp4 = build_config(
        &Cli::try_parse_from([
            "sm75-rt",
            "serve",
            "--arch",
            "muse_glimmer",
            "--tp",
            "4",
        ])
        .unwrap(),
    )
    .unwrap();
    assert_eq!(muse_tp4.max_num_batched_tokens, 2_048);
    let muse_clamped = build_config(
        &Cli::try_parse_from([
            "sm75-rt",
            "serve",
            "--arch",
            "muse_glimmer",
            "--tp",
            "4",
            "--max-num-batched-tokens",
            "8192",
        ])
        .unwrap(),
    )
    .unwrap();
    assert_eq!(muse_clamped.max_num_batched_tokens, 2_048);
    let q4_explicit = build_config(
        &Cli::try_parse_from([
            "sm75-rt",
            "serve",
            "--arch",
            "qwen4",
            "--tp",
            "4",
            "--max-num-batched-tokens",
            "4096",
        ])
        .unwrap(),
    )
    .unwrap();
    assert_eq!(q4_explicit.max_num_batched_tokens, 4_096);
    assert_eq!(
        q4_explicit.max_images_per_prompt,
        sm75_core::config::DEFAULT_MAX_IMAGES_PER_PROMPT
    );
    let q4_forced_12k = build_config(
        &Cli::try_parse_from([
            "sm75-rt",
            "serve",
            "--arch",
            "qwen4",
            "--quant",
            "fp8",
            "--tp",
            "4",
            "--prefill-chunk-12k",
            "1",
        ])
        .unwrap(),
    )
    .unwrap();
    assert_eq!(q4_forced_12k.max_num_batched_tokens, 12_288);
    let q4_explicit_overrides_12k = build_config(
        &Cli::try_parse_from([
            "sm75-rt",
            "serve",
            "--arch",
            "qwen4",
            "--tp",
            "4",
            "--prefill-chunk-12k",
            "1",
            "--max-num-batched-tokens",
            "4096",
        ])
        .unwrap(),
    )
    .unwrap();
    assert_eq!(q4_explicit_overrides_12k.max_num_batched_tokens, 4_096);
}

#[test]
fn cli_parses_pcie_throughput_and_video_audio_flags_and_probes_audio_tower() {
    // 1. pcie-throughput subcommand (human + --json)
    let cli_pcie = Cli::try_parse_from(["sm75-rt", "pcie-throughput", "--json"]).unwrap();
    match cli_pcie.command {
        Some(Command::PcieThroughput(ref p)) => assert!(p.json),
        other => panic!("expected PcieThroughput, got {other:?}"),
    }
    let cli_pcie_plain = Cli::try_parse_from(["sm75-rt", "pcie-throughput"]).unwrap();
    match cli_pcie_plain.command {
        Some(Command::PcieThroughput(ref p)) => assert!(!p.json),
        other => panic!("expected PcieThroughput, got {other:?}"),
    }

    // 2. Default video/audio CLI flags
    let cli_def = Cli::try_parse_from(["sm75-rt", "--check-config"]).unwrap();
    let cfg_def = build_config(&cli_def).unwrap();
    assert_eq!(cfg_def.max_videos_per_prompt, DEFAULT_MAX_VIDEOS_PER_PROMPT);
    assert_eq!(cfg_def.video_fps, DEFAULT_VIDEO_FPS);
    assert_eq!(cfg_def.video_max_frames, DEFAULT_VIDEO_MAX_FRAMES);
    assert_eq!(cfg_def.max_audios_per_prompt, DEFAULT_MAX_AUDIOS_PER_PROMPT);

    // 3. Explicit video/audio CLI flag overrides
    let cli_ovr = Cli::try_parse_from([
        "sm75-rt",
        "--max-videos-per-prompt",
        "4",
        "--video-fps",
        "1.5",
        "--video-max-frames",
        "48",
        "--max-audios-per-prompt",
        "2",
        "--check-config",
    ])
    .unwrap();
    let cfg_ovr = build_config(&cli_ovr).unwrap();
    assert_eq!(cfg_ovr.max_videos_per_prompt, 4);
    assert_eq!(cfg_ovr.video_fps, 1.5);
    assert_eq!(cfg_ovr.video_max_frames, 48);
    assert_eq!(cfg_ovr.max_audios_per_prompt, 2);

    // 4. probe_checkpoint_audio_tower distinguishes vision-only vs Omni audio checkpoints
    let base = std::env::temp_dir().join(format!(
        "sm75_audio_probe_{}",
        std::process::id()
    ));
    let vis_only = base.join("vis_only");
    let with_audio = base.join("omni_audio");
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&vis_only).unwrap();
    std::fs::create_dir_all(&with_audio).unwrap();
    std::fs::write(
        vis_only.join("config.json"),
        r#"{"vision_config":{"depth":27}}"#,
    )
    .unwrap();
    std::fs::write(
        with_audio.join("config.json"),
        r#"{"audio_config":{"d_model":1280}}"#,
    )
    .unwrap();
    assert!(!probe_checkpoint_audio_tower(&vis_only));
    assert!(probe_checkpoint_audio_tower(&with_audio));
    let _ = std::fs::remove_dir_all(&base);
}
