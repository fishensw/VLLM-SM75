use crate::cli::{resolve_vision_enabled, Cli, SpecMethodArg};
use crate::plan;
use sm75_core::config::{DenseQuantMode, LmHeadQuantMode, SsdPrefixCacheConfig};
use sm75_core::{
    KvCacheDType, ModelArch, ModelGeometry, ParallelTopology, QuantScheme, Sm75Config, SpecMode,
};
use sm75_engine::EngineTopologyPlan;
use sm75_models::AutoDetectedCheckpoint;
use std::path::{Path, PathBuf};

pub(crate) fn resolve_local_model_dir(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.is_empty() || Path::new(trimmed).is_dir() {
        return trimmed.to_string();
    }
    let parts: Vec<&str> = trimmed.split('/').filter(|s| !s.is_empty()).collect();
    if parts.len() != 2 || parts.iter().any(|p| *p == "." || *p == "..") {
        return trimmed.to_string();
    }
    let (org, repo) = (parts[0], parts[1]);

    // 1. Check HuggingFace hub cache (`models--{org}--{repo}/refs/main` -> `snapshots/<rev>`).
    let mut hf_roots: Vec<PathBuf> = Vec::new();
    if let Ok(v) = std::env::var("HF_HUB_CACHE") {
        if !v.trim().is_empty() {
            hf_roots.push(PathBuf::from(v));
        }
    }
    if let Ok(v) = std::env::var("HF_HOME") {
        if !v.trim().is_empty() {
            hf_roots.push(PathBuf::from(v).join("hub"));
        }
    }
    if let Ok(home) = std::env::var("HOME") {
        if !home.trim().is_empty() {
            hf_roots.push(PathBuf::from(home).join(".cache/huggingface/hub"));
        }
    }
    hf_roots.push(PathBuf::from("/root/.cache/huggingface/hub"));
    hf_roots.push(PathBuf::from("/data/cache/huggingface/hub"));

    let hf_model_dir_name = format!("models--{org}--{repo}");
    for root in hf_roots {
        let model_root = root.join(&hf_model_dir_name);
        if !model_root.is_dir() {
            continue;
        }
        let ref_main = model_root.join("refs/main");
        if let Ok(rev) = std::fs::read_to_string(&ref_main) {
            let snap = model_root.join("snapshots").join(rev.trim());
            if snap.join("config.json").is_file() {
                return snap.display().to_string();
            }
        }
        let snaps_dir = model_root.join("snapshots");
        if let Ok(entries) = std::fs::read_dir(&snaps_dir) {
            let mut candidates: Vec<PathBuf> = entries
                .flatten()
                .map(|e| e.path())
                .filter(|p| p.is_dir() && p.join("config.json").is_file())
                .collect();
            candidates.sort();
            if let Some(best) = candidates.pop() {
                return best.display().to_string();
            }
        }
    }

    // 2. Check ModelScope hub cache (`hub/models/{org}/{repo}` or `hub/{org}/{repo}`).
    let mut ms_roots: Vec<PathBuf> = Vec::new();
    if let Ok(v) = std::env::var("MODELSCOPE_CACHE") {
        if !v.trim().is_empty() {
            let base = PathBuf::from(v);
            ms_roots.push(base.join("hub/models"));
            ms_roots.push(base.join("hub"));
            ms_roots.push(base);
        }
    }
    if let Ok(home) = std::env::var("HOME") {
        if !home.trim().is_empty() {
            let base = PathBuf::from(home).join(".cache/modelscope");
            ms_roots.push(base.join("hub/models"));
            ms_roots.push(base.join("hub"));
        }
    }
    ms_roots.push(PathBuf::from("/root/.cache/modelscope/hub/models"));
    ms_roots.push(PathBuf::from("/root/.cache/modelscope/hub"));

    for root in ms_roots {
        let cand = root.join(org).join(repo);
        if cand.join("config.json").is_file()
            || cand.join("model.safetensors").is_file()
            || cand.join("model.safetensors.index.json").is_file()
        {
            return cand.display().to_string();
        }
    }

    trimmed.to_string()
}

pub(crate) fn detect_arch_and_quant(
    cli: &Cli,
    resolved_model_path: &str,
) -> (ModelArch, QuantScheme, Option<AutoDetectedCheckpoint>) {
    let auto_det = if !resolved_model_path.is_empty()
        && Path::new(resolved_model_path).is_dir()
        && sm75_models::is_real_safetensors_dir(resolved_model_path)
    {
        match sm75_models::auto_detect_checkpoint(Path::new(resolved_model_path)) {
            Ok(det) => Some(det),
            Err(err) => {
                eprintln!(
                    "sm75-rt warning: failed to inspect Safetensors checkpoint at {resolved_model_path}: {err}"
                );
                None
            }
        }
    } else {
        None
    };

    let arch = if let Some(a) = cli.arch {
        let explicit: ModelArch = a.into();
        if let Some(ref det) = auto_det {
            if let Some(det_arch) = det.arch {
                if det_arch != explicit {
                    eprintln!(
                        "sm75-rt warning: explicit --arch {explicit:?} differs from auto-detected checkpoint arch {det_arch:?} ({:?}); using explicit --arch",
                        det.kind
                    );
                }
            }
        }
        explicit
    } else if let Some(det_arch) = auto_det.as_ref().and_then(|d| d.arch) {
        det_arch
    } else {
        detect_arch_fallback(cli, resolved_model_path)
    };

    let quant = if let Some(q) = cli.quant {
        let explicit: QuantScheme = q.into();
        if let Some(ref det) = auto_det {
            if let Some(det_quant) = det.quant {
                if det_quant != explicit {
                    eprintln!(
                        "sm75-rt warning: explicit --quant {explicit:?} differs from auto-detected checkpoint quant {det_quant:?} ({:?}); using explicit --quant",
                        det.kind
                    );
                }
            }
        }
        explicit
    } else if let Some(det_quant) = auto_det.as_ref().and_then(|d| d.quant) {
        det_quant
    } else {
        let lower = cli.model.to_ascii_lowercase();
        if lower.contains("fp8") {
            QuantScheme::Fp8
        } else {
            QuantScheme::Nvfp4Mixed
        }
    };

    (arch, quant, auto_det)
}

pub(crate) fn detect_arch_fallback(cli: &Cli, resolved_model_path: &str) -> ModelArch {
    if !resolved_model_path.is_empty() {
        let cfg_path = Path::new(resolved_model_path).join("config.json");
        if cfg_path.is_file() {
            if let Ok(raw) = std::fs::read_to_string(&cfg_path) {
                if let Ok(val) = serde_json::from_str::<serde_json::Value>(&raw) {
                    let mt = val
                        .get("model_type")
                        .and_then(|v| v.as_str())
                        .unwrap_or("");
                    let tc_mt = val
                        .get("text_config")
                        .and_then(|tc| tc.get("model_type"))
                        .and_then(|v| v.as_str())
                        .unwrap_or("");
                    if mt == "muse_glimmer"
                        || mt == "muse_glimmer_text"
                        || tc_mt == "muse_glimmer"
                        || tc_mt == "muse_glimmer_text"
                    {
                        return ModelArch::MuseGlimmer15_30B;
                    }
                }
            }
            if let Ok(geom) = ModelGeometry::from_hf_config_json(&cfg_path) {
                return geom.arch;
            }
        }
    }
    let lower = cli.model.to_ascii_lowercase();
    let resolved_lower = resolved_model_path.to_ascii_lowercase();
    if lower.contains("muse")
        || lower.contains("glimmer")
        || resolved_lower.contains("muse")
        || resolved_lower.contains("glimmer")
    {
        return ModelArch::MuseGlimmer15_30B;
    }
    if lower.contains("qwen3.8")
        || lower.contains("qwen38")
        || lower.contains("27b")
        || resolved_lower.contains("qwen3.8")
        || resolved_lower.contains("qwen38")
    {
        return ModelArch::Qwen38Dense27B;
    }
    ModelArch::Qwen4Moe35BA3B
}

pub(crate) fn build_config_with_detection(
    cli: &Cli,
) -> std::result::Result<(Sm75Config, Option<AutoDetectedCheckpoint>), String> {
    let resolved_model_path = resolve_local_model_dir(&cli.model);
    let (arch, quant, auto_det) = detect_arch_and_quant(cli, &resolved_model_path);
    let served_model_name = cli
        .served_model_name
        .clone()
        .filter(|s| !s.trim().is_empty())
        .or_else(|| {
            Path::new(&cli.model)
                .file_name()
                .and_then(|n| n.to_str())
                .filter(|s| !s.is_empty())
                .map(|s| s.to_string())
        })
        .unwrap_or_else(|| match (arch, quant) {
            (ModelArch::Qwen4Moe35BA3B, QuantScheme::Nvfp4Mixed) => {
                "Qwen4-35B-A3B-NVFP4".to_string()
            }
            (ModelArch::Qwen4Moe35BA3B, QuantScheme::Fp8) => "Qwen4-35B-A3B-FP8".to_string(),
            (ModelArch::Qwen38Dense27B, QuantScheme::Fp8) => "Qwen3.8-27B-FP8".to_string(),
            (ModelArch::Qwen38Dense27B, QuantScheme::Nvfp4Mixed) => "Qwen3.8-27B-NVFP4".to_string(),
            (ModelArch::MuseGlimmer15_30B, QuantScheme::Nvfp4Mixed) => {
                "Muse-Glimmer-1.5-30B-NVFP4".to_string()
            }
            (ModelArch::MuseGlimmer15_30B, QuantScheme::Fp8) => {
                "Muse-Glimmer-1.5-30B-FP8".to_string()
            }
        });

    let dp = cli.dp.max(1);
    let auto_topo = ParallelTopology::auto_for_gpus(cli.tp, arch, false);
    let topology = ParallelTopology {
        tp: cli.tp,
        ep: cli.ep.unwrap_or(auto_topo.ep),
        dcp: cli.dcp.unwrap_or(auto_topo.dcp),
        dp,
    };

    let spec_mode = match cli.spec_method {
        SpecMethodArg::Off => SpecMode::Off,
        SpecMethodArg::Mtp => SpecMode::Mtp {
            num_spec_tokens: cli.num_spec_tokens.unwrap_or(4),
        },
        SpecMethodArg::Dflash2 => {
            let draft_path = cli
                .draft_model
                .clone()
                .filter(|s| !s.trim().is_empty())
                .ok_or_else(|| {
                    "--draft-model is required when --spec-method dflash2 is selected".to_string()
                })?;
            let resolved_draft_path = resolve_local_model_dir(&draft_path);
            let k = cli.num_spec_tokens.unwrap_or(7);
            SpecMode::DFlash2 {
                draft_model_path: resolved_draft_path,
                num_spec_tokens: k,
                block_size: k + 1,
            }
        }
        SpecMethodArg::Dspark => {
            let draft_path = cli
                .draft_model
                .clone()
                .filter(|s| !s.trim().is_empty())
                .ok_or_else(|| {
                    "--draft-model is required when --spec-method dspark is selected".to_string()
                })?;
            let resolved_draft_path = resolve_local_model_dir(&draft_path);
            let k = cli.num_spec_tokens.unwrap_or(7);
            SpecMode::DSpark {
                draft_model_path: resolved_draft_path,
                num_spec_tokens: k,
                block_size: k,
                confidence_alpha: 1.0,
                markov_rank: 256,
            }
        }
    };

    let mut ssd_cache = SsdPrefixCacheConfig {
        ssd_cache_dir: cli
            .ssd_cache_dir
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string),
        ssd_cache_max_gb: cli.ssd_cache_max_gb,
        ssd_cache_interval_tokens: cli.ssd_cache_interval_tokens,
        ..SsdPrefixCacheConfig::default()
    };
    ssd_cache.apply_env_overrides();

    let vision_enabled = resolve_vision_enabled(cli.vision, sm75_core::parse_vision_env());
    let kv_dtype: KvCacheDType = cli.kv_cache_dtype.into();
    let dense_quant: DenseQuantMode = cli.dense_quant.into();
    let lm_head_quant: LmHeadQuantMode = cli.lm_head_quant.into();
    let max_num_batched_tokens = match cli.max_num_batched_tokens {
        Some(explicit) if arch == ModelArch::MuseGlimmer15_30B && explicit > 2048 => {
            eprintln!(
                "sm75-rt warning: clamping --max-num-batched-tokens={explicit} to 2048 on Muse-Glimmer for Pool 1A SWA ring safety"
            );
            2048
        }
        Some(explicit) => {
            let mode_lower = cli.prefill_chunk_12k.trim().to_ascii_lowercase();
            if arch != ModelArch::MuseGlimmer15_30B
                && matches!(mode_lower.as_str(), "1" | "true" | "on" | "yes")
                && explicit < plan::PREFILL_CHUNK_12K_TOKENS
            {
                let msg = format!(
                    "explicit --max-num-batched-tokens={explicit} overrides --prefill-chunk-12k={}",
                    cli.prefill_chunk_12k
                );
                tracing::warn!(
                    explicit_max_num_batched_tokens = explicit,
                    prefill_chunk_12k = %cli.prefill_chunk_12k,
                    "{msg}"
                );
                eprintln!("sm75-rt warning: {msg}");
            }
            explicit
        }
        None => {
            let probe_cfg = Sm75Config {
                arch,
                quant,
                dense_quant,
                lm_head_quant,
                kv_dtype,
                max_num_seqs: cli.max_num_seqs,
                gpu_memory_utilization: cli.gpu_memory_utilization,
                spec_mode: spec_mode.clone(),
                topology,
                vision_enabled,
                prefill_chunk_12k_mode: cli.prefill_chunk_12k.clone(),
                ..Sm75Config::default()
            };
            let topo_opt = EngineTopologyPlan::from_config(&probe_cfg).ok();
            plan::resolve_prefill_chunk_tokens(&probe_cfg, topo_opt.as_ref())
        }
    };

    let mut cfg = Sm75Config {
        model_path: resolved_model_path,
        served_model_name,
        arch,
        quant,
        dense_quant,
        lm_head_quant,
        int8_sqnr_min_db: cli.int8_sqnr_min_db,
        kv_dtype,
        max_model_len: cli.max_model_len,
        max_num_seqs: cli.max_num_seqs,
        max_num_batched_tokens,
        long_prefill_token_threshold: cli.long_prefill_token_threshold,
        gpu_memory_utilization: cli.gpu_memory_utilization,
        cpu_kv_offload_gib: cli.cpu_kv_offload_gib,
        moe_top_k: cli.moe_top_k.or(match arch {
            ModelArch::Qwen4Moe35BA3B => Some(8),
            ModelArch::Qwen38Dense27B | ModelArch::MuseGlimmer15_30B => None,
        }),
        moe_norm_calibration: false,
        moe_alpha_max: 2.0,
        spec_mode,
        topology,
        max_images_per_prompt: cli.max_images_per_prompt,
        max_videos_per_prompt: cli.max_videos_per_prompt,
        video_fps: cli.video_fps,
        video_max_frames: cli.video_max_frames,
        max_audios_per_prompt: cli.max_audios_per_prompt,
        enable_cuda_graph: true,
        pstate_blocking_sync: true,
        profile_layers: cli.profile_layers,
        host: cli.host.clone(),
        port: cli.port,
        api_key: cli.api_key.clone().filter(|k| !k.is_empty()),
        vision_enabled,
        lm_head_certify_qpn4: sm75_core::parse_lm_head_certify_env(),
        prefill_stall_budget_ms: sm75_core::DEFAULT_PREFILL_STALL_BUDGET_MS,
        pure_phase_interleave: sm75_core::DEFAULT_PURE_PHASE_INTERLEAVE,
        ssd_cache,
        image_embed_cache_mb: cli.image_embed_cache_mb,
        prefill_chunk_12k_mode: cli.prefill_chunk_12k.clone(),
    };

    cfg.normalize_and_validate()
        .map_err(|e| e.to_string())?;
    Ok((cfg, auto_det))
}

#[cfg(test)]
pub(crate) fn build_config(cli: &Cli) -> std::result::Result<Sm75Config, String> {
    build_config_with_detection(cli).map(|(cfg, _)| cfg)
}

