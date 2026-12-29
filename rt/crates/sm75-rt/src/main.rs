mod adapter;
mod audit_ptx;
mod bench;
mod cli;
mod config_builder;
mod doctor;
mod plan;
mod startup;
mod vision_loader;

use adapter::EngineServerAdapter;
use bench::run_bench_real_model;
use clap::Parser;
use cli::{
    apply_spec_adaptive_env_before_tokio, resolve_parser_kind, run_pcie_throughput, Cli, Command,
};
use config_builder::build_config_with_detection;
use sm75_core::{EngineHandle, ModelArch, VisionGeometry};
use sm75_cuda::CudaRuntime;
use sm75_engine::{Sm75Engine, ENGINE_RUNTIME_NAME};
use sm75_server::{
    estimate_kv_stats, serve, EchoMockExecutor, RequestExecutor, ServerState, Sm75Tokenizer,
};
use sm75_vision::{load_video_preprocess_config, PreprocessConfig, QwenVisionHolder};
use startup::{
    emit_startup_capacity_lines, format_ultra_combined_capacity_line, kv_stats_from_topology_plan,
    plan_topology_for_check_config, set_default_nccl_env, topology_plan_to_json,
};
use std::net::{IpAddr, SocketAddr};
use std::path::Path;
use std::process::ExitCode;
use std::sync::Arc;
use tracing_subscriber::EnvFilter;
use vision_loader::{
    load_muse_vision_transformer, load_vision_transformer, probe_checkpoint_audio_tower,
};

fn main() -> ExitCode {
    // Apply proven 4xT10 PCIe NCCL P2P defaults and sync SM75_SPEC_ADAPTIVE / SM75_DFLASH_ADAPTIVE
    // while strictly single-threaded (before Tokio spawns worker threads).
    let applied_nccl_defaults = set_default_nccl_env();
    let raw_args: Vec<String> = std::env::args().skip(1).collect();
    apply_spec_adaptive_env_before_tokio(&raw_args);

    let rt = match tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
    {
        Ok(rt) => rt,
        Err(e) => {
            eprintln!("failed to initialize tokio runtime: {e}");
            return ExitCode::FAILURE;
        }
    };
    rt.block_on(async_main(applied_nccl_defaults))
}

async fn async_main(applied_nccl_defaults: Vec<(&'static str, &'static str)>) -> ExitCode {
    let cli = Cli::parse();

    match cli.command {
        Some(Command::Doctor(ref args)) => {
            return doctor::run_doctor(args);
        }
        Some(Command::AuditPtx(ref args)) => {
            return audit_ptx::run_audit_ptx(args);
        }
        Some(Command::PcieThroughput(ref args)) => {
            return run_pcie_throughput(args);
        }
        Some(Command::Plan(ref args)) => {
            let (cfg, _) = match build_config_with_detection(&cli) {
                Ok(pair) => pair,
                Err(msg) => {
                    eprintln!("sm75-rt plan configuration error: {msg}");
                    return ExitCode::from(2);
                }
            };
            return plan::run_plan(&cfg, args);
        }
        Some(Command::Serve) | None => {}
    }

    if let Some(model_dir) = cli.bench_real_model.clone() {
        return run_bench_real_model(cli, model_dir, &applied_nccl_defaults).await;
    }

    if let Some(ref model_dir) = cli.verify_real_weights {
        match sm75_models::verify_real_weights_dir(model_dir, cli.device) {
            Ok(report) => {
                let json = match serde_json::to_string_pretty(&report) {
                    Ok(s) => s,
                    Err(e) => {
                        eprintln!("failed to serialize real-weight verification report: {e}");
                        return ExitCode::FAILURE;
                    }
                };
                if let Some(ref out_path) = cli.verify_output_json {
                    if let Some(parent) = out_path.parent() {
                        if !parent.as_os_str().is_empty() {
                            let _ = std::fs::create_dir_all(parent);
                        }
                    }
                    if let Err(e) = std::fs::write(out_path, format!("{json}\n")) {
                        eprintln!("failed to write {}: {e}", out_path.display());
                        return ExitCode::FAILURE;
                    }
                }
                println!("{json}");
                return if report.passed {
                    ExitCode::SUCCESS
                } else {
                    ExitCode::FAILURE
                };
            }
            Err(err) => {
                eprintln!("sm75-rt --verify-real-weights failed: {err}");
                return ExitCode::FAILURE;
            }
        }
    }

    let (cfg, auto_det) = match build_config_with_detection(&cli) {
        Ok(pair) => pair,
        Err(msg) => {
            eprintln!("sm75-rt configuration error: {msg}");
            return ExitCode::from(2);
        }
    };

    if cli.check_config {
        let (topo_plan, used_24gib_fallback) = match plan_topology_for_check_config(&cfg) {
            Ok(pair) => pair,
            Err(err) => {
                eprintln!("sm75-rt topology validation error: {err}");
                return ExitCode::from(2);
            }
        };
        if used_24gib_fallback {
            eprintln!(
                "sm75-rt notice: profile exceeds 16 GiB T10 VRAM; validated against 24 GiB SM75 Titan RTX"
            );
        }
        let kv_stats = kv_stats_from_topology_plan(&cfg, &topo_plan);
        let geom = cfg.geometry();
        let mut safe_cfg = cfg.clone();
        if safe_cfg.api_key.is_some() {
            safe_cfg.api_key = Some("***".to_string());
        }
        let mut capacity_lines = kv_stats.vllm_compat_startup_lines();
        capacity_lines.push(format_ultra_combined_capacity_line(&kv_stats));

        let report = serde_json::json!({
            "engine_runtime": ENGINE_RUNTIME_NAME,
            "status": "valid",
            "supported_real_model": sm75_models::is_supported_real_model(cfg.arch, cfg.quant),
            "auto_detected_checkpoint": auto_det,
            "config": safe_cfg,
            "topology_plan": topology_plan_to_json(&topo_plan),
            "watch_your_norms": {
                "is_moe": geom.num_experts > 0,
                "k_train": geom.k_train,
                "effective_moe_top_k": cfg.effective_moe_top_k(),
                "token_alpha_enabled": cfg.moe_norm_calibration,
                "moe_alpha_max": cfg.moe_alpha_max,
            },
            "kv_pool_stats": kv_stats,
            "startup_capacity_lines": capacity_lines,
        });

        emit_startup_capacity_lines(&kv_stats);
        match serde_json::to_string_pretty(&report) {
            Ok(json) => {
                println!("{json}");
                return ExitCode::SUCCESS;
            }
            Err(e) => {
                eprintln!("failed to serialize config report: {e}");
                return ExitCode::FAILURE;
            }
        }
    }

    let kv_stats = match plan_topology_for_check_config(&cfg) {
        Ok((topo_plan, _)) => kv_stats_from_topology_plan(&cfg, &topo_plan),
        Err(_) => estimate_kv_stats(&cfg),
    };

    let filter = EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info"));
    tracing_subscriber::fmt().with_env_filter(filter).init();
    if !applied_nccl_defaults.is_empty() {
        tracing::debug!(
            defaults = ?applied_nccl_defaults,
            "applied default 4xT10 PCIe NCCL P2P environment variables"
        );
    }
    if let Some(ref det) = auto_det {
        tracing::info!(
            kind = det.kind.as_str(),
            arch = ?det.arch,
            quant = ?det.quant,
            is_draft = det.is_draft,
            layers = det.num_layers,
            experts = det.num_experts,
            has_mtp = det.has_mtp,
            has_vision = det.has_vision_encoder,
            shards = det.shard_count,
            tensors = det.tensor_count,
            "auto-detected Safetensors checkpoint routing"
        );
        if det.is_draft {
            tracing::warn!(
                model_path = %cfg.model_path,
                "detected DSpark draft checkpoint passed as --model; pass it via --draft-model instead"
            );
        }
    }

    let tokenizer = if !cfg.model_path.is_empty() && Path::new(&cfg.model_path).is_dir() {
        match Sm75Tokenizer::from_dir(Path::new(&cfg.model_path)) {
            Ok(tok) => Arc::new(tok),
            Err(err) if cli.mock_engine => {
                tracing::warn!(error = %err, "using fallback byte tokenizer in --mock-engine mode");
                Arc::new(Sm75Tokenizer::fallback_byte())
            }
            Err(err) => {
                tracing::error!(error = %err, path = %cfg.model_path, "failed to load tokenizer");
                return ExitCode::FAILURE;
            }
        }
    } else if cli.mock_engine {
        Arc::new(Sm75Tokenizer::fallback_byte())
    } else {
        tracing::error!(
            model_path = %cfg.model_path,
            "model directory not found; pass a valid --model path or use --mock-engine"
        );
        return ExitCode::FAILURE;
    };

    tracing::info!(
        runtime = ENGINE_RUNTIME_NAME,
        model = %cfg.served_model_name,
        arch = ?cfg.arch,
        quant = ?cfg.quant,
        dense_quant = cfg.dense_quant.as_str(),
        lm_head_quant = cfg.lm_head_quant.as_str(),
        int8_sqnr_min_db = cfg.int8_sqnr_min_db,
        kv_dtype = ?cfg.kv_dtype,
        spec_method = cfg.spec_mode.method_name(),
        moe_top_k = cfg.effective_moe_top_k(),
        watch_your_norms = cfg.moe_norm_calibration,
        tp = cfg.topology.tp,
        ep = cfg.topology.ep,
        dcp = cfg.topology.dcp,
        dp = cfg.topology.dp,
        vision_enabled = cfg.vision_enabled,
        mock_engine = cli.mock_engine,
        "starting sm75-rt runtime"
    );

    let has_audio_tower =
        !cfg.model_path.is_empty() && probe_checkpoint_audio_tower(Path::new(&cfg.model_path));
    let mut engine_for_shutdown: Option<Arc<Sm75Engine>> = None;
    let executor: Arc<dyn RequestExecutor> = if cli.mock_engine {
        emit_startup_capacity_lines(&kv_stats);
        Arc::new(
            EchoMockExecutor::new(cfg.clone(), Arc::clone(&tokenizer))
                .with_parser_kind(resolve_parser_kind(cli.parser, cfg.arch))
                .with_audio_tower(has_audio_tower),
        )
    } else {
        let allow_synthetic = std::env::var("SM75_ALLOW_SYNTHETIC_GPU").as_deref() == Ok("1");
        if !allow_synthetic && !sm75_models::is_supported_real_model(cfg.arch, cfg.quant) {
            tracing::error!(
                arch = ?cfg.arch,
                quant = ?cfg.quant,
                "sm75-rt real-weight GPU serving supports Qwen4-(NVFP4/FP8), Qwen3.8-27B-(FP8/NVFP4), and Muse-Glimmer-1.5-30B-NVFP4"
            );
            return ExitCode::FAILURE;
        }
        let num_gpus = cfg.topology.world_size().max(1);
        let runtime = CudaRuntime::try_real_or_mock(num_gpus as usize);
        let engine = match Sm75Engine::start(cfg.clone(), Arc::clone(&runtime)) {
            Ok(e) => Arc::new(e),
            Err(err) => {
                tracing::error!(error = %err, "failed to initialize Sm75Engine");
                return ExitCode::FAILURE;
            }
        };
        if !allow_synthetic && !engine.uses_real_weights() {
            tracing::error!(
                model_path = %cfg.model_path,
                "sm75-rt did not attach real GPU weights"
            );
            let _ = engine.shutdown_drain();
            return ExitCode::FAILURE;
        }
        let live_kv_stats = engine.kv_stats();
        emit_startup_capacity_lines(&live_kv_stats);
        let model_dir = Path::new(&cfg.model_path);
        let (vision, muse_vision, preprocess_cfg, video_preprocess_cfg, spatial_merge_size) =
            if !cfg.vision_enabled {
                let geom = cfg.geometry();
                let vg = geom.vision.unwrap_or_else(|| {
                    if cfg.arch == ModelArch::MuseGlimmer15_30B {
                        VisionGeometry::muse_glimmer_default(geom.hidden_size)
                    } else {
                        VisionGeometry::qwen_default(geom.hidden_size)
                    }
                });
                let sm = vg.spatial_merge_size.max(1);
                let pp = PreprocessConfig::from_geometry(&vg);
                let vpp = load_video_preprocess_config(model_dir, &vg);
                if cfg.arch == ModelArch::MuseGlimmer15_30B {
                    tracing::info!(
                        vision_enabled = false,
                        estimated_vram_saved_gib = 0.0_f64,
                        "vision disabled (SM75_VISION=0 / --vision off): Muse-Glimmer Ephemeral Vision already holds 0 GiB idle VRAM"
                    );
                } else {
                    tracing::info!(
                        vision_enabled = false,
                        estimated_vram_saved_gib = 0.96_f64,
                        "vision disabled (SM75_VISION=0 / --vision off): skipping 27L Vision ViT load on GPU 0 (reclaiming ~0.96 GiB VRAM and 1-3s startup)"
                    );
                }
                (None, None, pp, vpp, sm)
            } else if cfg.arch == ModelArch::MuseGlimmer15_30B {
                match load_muse_vision_transformer(&cfg, &runtime, engine.vision_embed_cache()) {
                    Ok((mv, pp, sm)) => {
                        let geom = cfg.geometry();
                        let vg = geom
                            .vision
                            .unwrap_or_else(|| VisionGeometry::muse_glimmer_default(geom.hidden_size));
                        let vpp = load_video_preprocess_config(model_dir, &vg);
                        (None, mv, pp, vpp, sm)
                    }
                    Err(err) => {
                        tracing::error!(
                            model_path = %cfg.model_path,
                            error = %err,
                            "failed to load Muse-Glimmer Vision ViT weights; refusing to degrade to synthetic mock"
                        );
                        let _ = engine.shutdown_drain();
                        return ExitCode::FAILURE;
                    }
                }
            } else {
                match load_vision_transformer(&cfg, &runtime) {
                    Ok((v, pp, vpp, sm)) => {
                        let holder = v.map(|vit| {
                            QwenVisionHolder::from_encoder(Arc::new(vit), engine.vision_embed_cache())
                        });
                        (holder, None, pp, vpp, sm)
                    }
                    Err(err) => {
                        tracing::error!(
                            model_path = %cfg.model_path,
                            error = %err,
                            "failed to load Vision ViT weights; refusing to degrade to synthetic mock"
                        );
                        let _ = engine.shutdown_drain();
                        return ExitCode::FAILURE;
                    }
                }
            };
        tracing::info!(
            has_audio_tower,
            max_images_per_prompt = cfg.max_images_per_prompt,
            max_videos_per_prompt = cfg.max_videos_per_prompt,
            video_fps = cfg.video_fps,
            video_max_frames = cfg.video_max_frames,
            "multimodal capability summary initialized"
        );
        engine_for_shutdown = Some(Arc::clone(&engine));
        Arc::new(EngineServerAdapter {
            engine,
            vision,
            muse_vision,
            vision_enabled: cfg.vision_enabled,
            has_audio_tower,
            tokenizer: Arc::clone(&tokenizer),
            preprocess_cfg,
            video_preprocess_cfg,
            spatial_merge_size,
            parser_kind: resolve_parser_kind(cli.parser, cfg.arch),
        })
    };
    let state = Arc::new(ServerState::new(executor, tokenizer));

    let ip: IpAddr = match cfg.host.parse() {
        Ok(addr) => addr,
        Err(e) => {
            tracing::error!(host = %cfg.host, error = %e, "invalid --host address");
            if let Some(ref eng) = engine_for_shutdown {
                let _ = eng.shutdown_drain();
            }
            return ExitCode::from(2);
        }
    };
    let bind_addr = SocketAddr::new(ip, cfg.port);

    let serve_res = serve(state, bind_addr).await;
    if let Some(ref eng) = engine_for_shutdown {
        // `sm75_server::serve` exits cleanly on SIGINT/SIGTERM after draining HTTP connections;
        // drain all islands and flush V5 SSD prefix writes before process exit.
        let drained = eng.shutdown_drain();
        tracing::info!(
            drained,
            drain_timeout_ms = cfg.ssd_cache.ssd_cache_drain_timeout_ms,
            "sm75-rt graceful shutdown_drain completed"
        );
    }
    if let Err(e) = serve_res {
        tracing::error!(error = %e, "sm75-rt server exited with error");
        return ExitCode::FAILURE;
    }

    ExitCode::SUCCESS
}


#[cfg(test)]
mod tests;
