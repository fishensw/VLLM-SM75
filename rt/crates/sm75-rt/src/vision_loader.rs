use sm75_core::{ModelArch, Result as Sm75Result, Sm75Config, Sm75Error, VisionGeometry};
use sm75_cuda::CudaRuntime;
use sm75_vision::{
    load_video_preprocess_config, parse_muse_vision_mode_env, parse_vision_residency_mode_env,
    MuseDenseWeight, MuseMxfp8Weight, MuseNvfp4Weight, MuseVisionConfig, MuseVisionHostWeights,
    MuseVisionLayerWeights, MuseVisionMode, MuseVisionTransformer, MuseVisionWeightKeys,
    PreprocessConfig, Qwen3VisionTransformer, VideoPreprocessConfig, VisionEmbedCache,
    VisionGpuWeights, VisionHostWeights, VisionLayerHostWeights, VisionMergerHostWeights,
    VisionResidencyMode, VisionWeightKeys, DEFAULT_VIT_ARENA_BYTES,
};
use std::path::Path;
use std::sync::Arc;

fn load_host_vision_weights(
    inspector: &sm75_models::RealCheckpointInspector,
    geom: &VisionGeometry,
    prefix: &str,
) -> Sm75Result<VisionHostWeights> {
    let keys = VisionWeightKeys::new(prefix);
    let read_req = |name: String| -> Sm75Result<Vec<u16>> {
        let (data, _shape) = inspector.read_tensor_as_f16(&name)?;
        Ok(data)
    };
    let read_opt = |name: String| -> Sm75Result<Option<Vec<u16>>> {
        if inspector.has_tensor(&name) {
            let (data, _shape) = inspector.read_tensor_as_f16(&name)?;
            Ok(Some(data))
        } else {
            Ok(None)
        }
    };

    let patch_embed_weight = read_req(keys.patch_embed_proj_weight())?;
    let patch_embed_bias = read_opt(keys.patch_embed_proj_bias())?;
    let (pos_table, pos_shape) = inspector.read_tensor_as_f16(&keys.pos_embed_weight())?;
    let (table_grid_h, table_grid_w) = if pos_shape.len() == 2 && pos_shape[0] > 0 {
        let num_pos = pos_shape[0] as u32;
        let side = (num_pos as f64).sqrt().round() as u32;
        if side == 0 || side.saturating_mul(side) != num_pos {
            return Err(Sm75Error::Vision(format!(
                "visual pos_embed num_pos={num_pos} is not a positive perfect square"
            )));
        }
        (side, side)
    } else if pos_shape.len() == 3 && pos_shape[0] > 0 && pos_shape[1] > 0 {
        (pos_shape[0] as u32, pos_shape[1] as u32)
    } else {
        return Err(Sm75Error::Vision(format!(
            "unexpected visual pos_embed shape: {pos_shape:?}"
        )));
    };

    let mut layers = Vec::with_capacity(geom.depth as usize);
    for layer in 0..geom.depth {
        layers.push(VisionLayerHostWeights {
            norm1_weight: read_req(keys.block_norm1_weight(layer))?,
            norm1_bias: read_opt(keys.block_norm1_bias(layer))?,
            qkv_weight: read_req(keys.block_attn_qkv_weight(layer))?,
            qkv_bias: read_opt(keys.block_attn_qkv_bias(layer))?,
            proj_weight: read_req(keys.block_attn_proj_weight(layer))?,
            proj_bias: read_opt(keys.block_attn_proj_bias(layer))?,
            norm2_weight: read_req(keys.block_norm2_weight(layer))?,
            norm2_bias: read_opt(keys.block_norm2_bias(layer))?,
            mlp_fc1_weight: read_req(keys.block_mlp_fc1_weight(layer))?,
            mlp_fc1_bias: read_opt(keys.block_mlp_fc1_bias(layer))?,
            mlp_fc2_weight: read_req(keys.block_mlp_fc2_weight(layer))?,
            mlp_fc2_bias: read_opt(keys.block_mlp_fc2_bias(layer))?,
        });
    }

    let merger = VisionMergerHostWeights {
        use_postshuffle_norm: false,
        norm_weight: read_req(keys.merger_norm_weight())?,
        norm_bias: read_opt(keys.merger_norm_bias())?,
        fc1_weight: read_req(keys.merger_fc1_weight())?,
        fc1_bias: read_opt(keys.merger_fc1_bias())?,
        fc2_weight: read_req(keys.merger_fc2_weight())?,
        fc2_bias: read_opt(keys.merger_fc2_bias())?,
    };

    let mut deepstack_mergers = Vec::with_capacity(geom.deepstack_visual_indexes.len());
    for (tap_idx, &layer_idx) in geom.deepstack_visual_indexes.iter().enumerate() {
        deepstack_mergers.push((
            layer_idx,
            VisionMergerHostWeights {
                use_postshuffle_norm: true,
                norm_weight: read_req(keys.deepstack_merger_norm_weight(tap_idx))?,
                norm_bias: read_opt(keys.deepstack_merger_norm_bias(tap_idx))?,
                fc1_weight: read_req(keys.deepstack_merger_fc1_weight(tap_idx))?,
                fc1_bias: read_opt(keys.deepstack_merger_fc1_bias(tap_idx))?,
                fc2_weight: read_req(keys.deepstack_merger_fc2_weight(tap_idx))?,
                fc2_bias: read_opt(keys.deepstack_merger_fc2_bias(tap_idx))?,
            },
        ));
    }

    Ok(VisionHostWeights {
        patch_embed_weight,
        patch_embed_bias,
        pos_table,
        table_grid_h,
        table_grid_w,
        layers,
        merger,
        deepstack_mergers,
    })
}

/// Probe whether a checkpoint directory (or single `.safetensors` file) carries an `audio_tower`
/// (matches `sm75_loader::real_weights::probe_audio_tower_presence` without requiring a direct
/// `sm75-loader` dependency in `sm75-rt/Cargo.toml`).
pub(crate) fn probe_checkpoint_audio_tower(model_dir: &Path) -> bool {
    const AUDIO_PREFIXES: &[&str] = &[
        "model.audio.",
        "audio_tower.",
        "model.audio_tower.",
        "thinker.audio_tower.",
        "audio_encoder.",
    ];
    let is_audio_key = |name: &str| AUDIO_PREFIXES.iter().any(|p| name.starts_with(p));
    let check_cfg_obj = |obj: &serde_json::Map<String, serde_json::Value>| -> bool {
        obj.get("audio_config")
            .and_then(serde_json::Value::as_object)
            .is_some()
            || obj
                .get("audio_token_id")
                .is_some_and(serde_json::Value::is_number)
            || obj
                .get("has_audio_tower")
                .and_then(serde_json::Value::as_bool)
                == Some(true)
    };
    let safetensors_has_audio = |path: &Path| -> bool {
        use std::io::Read as _;
        let Ok(mut f) = std::fs::File::open(path) else {
            return false;
        };
        let mut len_buf = [0u8; 8];
        if f.read_exact(&mut len_buf).is_err() {
            return false;
        }
        let Ok(hdr_len) = usize::try_from(u64::from_le_bytes(len_buf)) else {
            return false;
        };
        if hdr_len == 0 || hdr_len > 256 * 1024 * 1024 {
            return false;
        }
        let mut hdr = vec![0u8; hdr_len];
        if f.read_exact(&mut hdr).is_err() {
            return false;
        }
        serde_json::from_slice::<serde_json::Value>(&hdr)
            .ok()
            .and_then(|v| v.as_object().cloned())
            .is_some_and(|obj| obj.keys().any(|k| k != "__metadata__" && is_audio_key(k)))
    };

    if !model_dir.exists() {
        return false;
    }
    if model_dir.is_file() {
        return safetensors_has_audio(model_dir);
    }

    let cfg_path = model_dir.join("config.json");
    if cfg_path.is_file() {
        if let Ok(raw) = std::fs::read_to_string(&cfg_path) {
            if let Ok(val) = serde_json::from_str::<serde_json::Value>(&raw) {
                if let Some(root) = val.as_object() {
                    if check_cfg_obj(root)
                        || root
                            .get("thinker_config")
                            .and_then(serde_json::Value::as_object)
                            .is_some_and(check_cfg_obj)
                    {
                        return true;
                    }
                }
            }
        }
    }

    let idx_path = model_dir.join("model.safetensors.index.json");
    if idx_path.is_file() {
        if let Ok(raw) = std::fs::read_to_string(&idx_path) {
            if let Ok(val) = serde_json::from_str::<serde_json::Value>(&raw) {
                if val
                    .get("weight_map")
                    .and_then(serde_json::Value::as_object)
                    .is_some_and(|wmap| wmap.keys().any(|k| is_audio_key(k)))
                {
                    return true;
                }
            }
        }
    }

    let single_path = model_dir.join("model.safetensors");
    single_path.is_file() && safetensors_has_audio(&single_path)
}

pub(crate) fn load_vision_transformer(
    cfg: &Sm75Config,
    runtime: &Arc<CudaRuntime>,
) -> Sm75Result<(
    Option<Qwen3VisionTransformer>,
    PreprocessConfig,
    VideoPreprocessConfig,
    u32,
)> {
    let model_dir = Path::new(&cfg.model_path);
    if cfg.arch == ModelArch::MuseGlimmer15_30B {
        let geom = cfg.geometry();
        let vg = geom
            .vision
            .unwrap_or_else(|| VisionGeometry::muse_glimmer_default(geom.hidden_size));
        let spatial_merge_size = vg.spatial_merge_size.max(1);
        let preprocess_cfg = PreprocessConfig::from_geometry(&vg);
        let video_preprocess_cfg = load_video_preprocess_config(model_dir, &vg);
        tracing::info!(
            arch = "muse_glimmer_1_5_30b",
            idle_vit_vram_gib = 0.0_f64,
            "Muse-Glimmer uses Ephemeral Vision (0 GiB idle VRAM); skipping resident ViT load on GPU 0"
        );
        return Ok((None, preprocess_cfg, video_preprocess_cfg, spatial_merge_size));
    }
    if !cfg.vision_enabled {
        let geom = cfg.geometry();
        let vg = geom
            .vision
            .unwrap_or_else(|| VisionGeometry::qwen_default(geom.hidden_size));
        let spatial_merge_size = vg.spatial_merge_size.max(1);
        let preprocess_cfg = PreprocessConfig::from_geometry(&vg);
        let video_preprocess_cfg = load_video_preprocess_config(model_dir, &vg);
        tracing::info!(
            vision_enabled = false,
            "vision disabled (SM75_VISION=0); skipping Vision ViT weight load"
        );
        return Ok((None, preprocess_cfg, video_preprocess_cfg, spatial_merge_size));
    }
    let geom = cfg.geometry();
    let cfg_json_path = model_dir.join("config.json");
    let raw_cfg_json = if cfg_json_path.is_file() {
        let raw = std::fs::read_to_string(&cfg_json_path)?;
        raw.contains("\"vision_config\"").then_some(raw)
    } else {
        None
    };
    let fallback_vg = geom
        .vision
        .unwrap_or_else(|| VisionGeometry::qwen_default(geom.hidden_size));
    let build_base_vit = |pp_override: Option<PreprocessConfig>,
                          vpp_override: Option<VideoPreprocessConfig>|
     -> Sm75Result<Qwen3VisionTransformer> {
        let mut v = if let Some(ref raw_cfg) = raw_cfg_json {
            Qwen3VisionTransformer::from_config_json(raw_cfg)?
        } else {
            Qwen3VisionTransformer::new(fallback_vg.clone())?
        }
        .with_max_images(cfg.max_images_per_prompt)?;
        if let Some(pp) = pp_override {
            v = v.with_preprocess(pp);
        }
        if let Some(vpp) = vpp_override {
            v = v.with_video_preprocess(vpp);
        }
        Ok(v)
    };
    let mut vit = build_base_vit(None, None)?;

    let spatial_merge_size = vit.geometry().spatial_merge_size.max(1);
    let mut preprocess_cfg = PreprocessConfig::from_geometry(vit.geometry());
    let pp_path = model_dir.join("preprocessor_config.json");
    if pp_path.is_file() {
        match preprocess_cfg.with_preprocessor_json_file(&pp_path) {
            Ok(loaded) => preprocess_cfg = loaded,
            Err(err) => tracing::warn!(
                path = %pp_path.display(),
                error = %err,
                "failed to parse preprocessor_config.json; using vision geometry defaults"
            ),
        }
    }
    let video_preprocess_cfg = load_video_preprocess_config(model_dir, vit.geometry());
    vit = vit
        .with_preprocess(preprocess_cfg)
        .with_video_preprocess(video_preprocess_cfg);

    let is_real = !cfg.model_path.is_empty() && sm75_models::is_real_safetensors_dir(&cfg.model_path);
    if !is_real {
        return Ok((
            Some(vit),
            preprocess_cfg,
            video_preprocess_cfg,
            spatial_merge_size,
        ));
    }

    let inspector = sm75_models::RealCheckpointInspector::open(model_dir)?;
    let det = inspector.detect_model_arch();
    if !det.has_vision_encoder {
        tracing::info!(
            model_path = %cfg.model_path,
            "checkpoint contains no model.visual.* weights; disabling vision encoder"
        );
        return Ok((None, preprocess_cfg, video_preprocess_cfg, spatial_merge_size));
    }

    let visual_prefix = det.visual_prefix.as_deref().unwrap_or("model.visual");
    let host_weights = Arc::new(load_host_vision_weights(
        &inspector,
        vit.geometry(),
        visual_prefix,
    )?);
    let residency_mode = parse_vision_residency_mode_env();
    if !runtime.is_mock() {
        let gpu_attempt: Sm75Result<Qwen3VisionTransformer> = (|| {
            runtime.set_device(0)?;
            let aot = sm75_models::try_load_aot_library()?;
            if residency_mode == VisionResidencyMode::Resident {
                let gpu_weights =
                    VisionGpuWeights::upload_from_host(runtime, vit.geometry(), &host_weights)?;
                vit.with_residency_mode(VisionResidencyMode::Resident)
                    .with_gpu_backend(
                        Arc::clone(runtime),
                        Arc::new(aot),
                        gpu_weights,
                        DEFAULT_VIT_ARENA_BYTES,
                    )
            } else {
                vit.with_ephemeral_gpu_backend(
                    Arc::clone(runtime),
                    Arc::new(aot),
                    Arc::clone(&host_weights),
                    DEFAULT_VIT_ARENA_BYTES,
                    0,
                )
            }
        })();
        match gpu_attempt {
            Ok(gpu_vit) => {
                tracing::info!(
                    prefix = visual_prefix,
                    layers = det.vision_block_count,
                    device_id = 0,
                    residency_mode = residency_mode.as_str(),
                    "attached real SM75 GPU Vision ViT weights"
                );
                return Ok((
                    Some(gpu_vit),
                    preprocess_cfg,
                    video_preprocess_cfg,
                    spatial_merge_size,
                ));
            }
            Err(err) => {
                tracing::warn!(
                    error = %err,
                    device_id = 0,
                    residency_mode = residency_mode.as_str(),
                    "GPU Vision ViT initialization failed (OOM/AOT/device); falling back cleanly to exact FP16 host weights"
                );
                vit = build_base_vit(Some(preprocess_cfg), Some(video_preprocess_cfg))?;
            }
        }
    }

    vit = vit.with_host_weights_arc(host_weights)?;
    tracing::info!(
        prefix = visual_prefix,
        layers = det.vision_block_count,
        "attached exact FP16 host Vision ViT weights"
    );
    Ok((
        Some(vit),
        preprocess_cfg,
        video_preprocess_cfg,
        spatial_merge_size,
    ))
}

fn load_host_muse_vision_weights(
    inspector: &sm75_models::RealCheckpointInspector,
    cfg: &MuseVisionConfig,
) -> Sm75Result<MuseVisionHostWeights> {
    let read_f32_vec = |name: &str| -> Sm75Result<Vec<f32>> {
        let (data, _shape) = inspector.read_tensor_as_f32_any(name)?;
        Ok(data)
    };
    let read_bias_opt = |name: &str| -> Sm75Result<Option<Vec<f32>>> {
        if inspector.has_tensor(name) {
            Ok(Some(read_f32_vec(name)?))
        } else {
            Ok(None)
        }
    };
    let read_dense = |name: &str, flatten_tail: bool| -> Sm75Result<MuseDenseWeight> {
        let (dtype_tag, shape, bf16_or_f32) = {
            let (raw, meta) = inspector.read_tensor_bytes(name)?;
            let tag = format!("{:?}", meta.dtype);
            let bytes = if tag == "BF16" || tag == "F32" {
                Some(raw.to_vec())
            } else {
                None
            };
            (tag, meta.shape, bytes)
        };
        let (n, k) = if flatten_tail {
            if shape.is_empty() {
                return Err(Sm75Error::Vision(format!(
                    "Muse vision dense tensor '{name}' is scalar"
                )));
            }
            let tail = shape[1..]
                .iter()
                .copied()
                .fold(1usize, |acc, d| acc.saturating_mul(d));
            (shape[0], tail)
        } else if shape.len() == 2 {
            (shape[0], shape[1])
        } else {
            return Err(Sm75Error::Vision(format!(
                "Muse vision dense tensor '{name}' expected 2D shape, got {shape:?}"
            )));
        };
        let expected_elems = n.checked_mul(k).ok_or_else(|| {
            Sm75Error::Vision(format!("Muse vision dense tensor '{name}' shape overflow"))
        })?;
        match (dtype_tag.as_str(), bf16_or_f32) {
            ("BF16", Some(raw)) => {
                if raw.len() != expected_elems * 2 {
                    return Err(Sm75Error::Vision(format!(
                        "Muse vision BF16 tensor '{name}' byte len {} != {}",
                        raw.len(),
                        expected_elems * 2
                    )));
                }
                let data = raw
                    .chunks_exact(2)
                    .map(|c| u16::from_le_bytes([c[0], c[1]]))
                    .collect();
                Ok(MuseDenseWeight::Bf16 { data, n, k })
            }
            ("F32", Some(raw)) => {
                if raw.len() != expected_elems * 4 {
                    return Err(Sm75Error::Vision(format!(
                        "Muse vision F32 tensor '{name}' byte len {} != {}",
                        raw.len(),
                        expected_elems * 4
                    )));
                }
                let data = raw
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect();
                Ok(MuseDenseWeight::F32 { data, n, k })
            }
            _ => {
                let (data, _) = inspector.read_tensor_as_f32_any(name)?;
                if data.len() != expected_elems {
                    return Err(Sm75Error::Vision(format!(
                        "Muse vision tensor '{name}' elem len {} != {}",
                        data.len(),
                        expected_elems
                    )));
                }
                Ok(MuseDenseWeight::F32 { data, n, k })
            }
        }
    };
    let read_mxfp8 = |prefix: &str| -> Sm75Result<MuseMxfp8Weight> {
        let w_name = format!("{prefix}.weight");
        let s_name = format!("{prefix}.weight_scale_inv");
        let b_name = format!("{prefix}.bias");
        let (w_raw, w_meta) = inspector.read_tensor_bytes(&w_name)?;
        if w_meta.shape.len() != 2 {
            return Err(Sm75Error::Vision(format!(
                "Muse vision MXFP8 tensor '{w_name}' expected 2D shape, got {:?}",
                w_meta.shape
            )));
        }
        let (n, k) = (w_meta.shape[0], w_meta.shape[1]);
        let weight_e4m3 = w_raw.to_vec();
        let (s_raw, _s_meta) = inspector.read_tensor_bytes(&s_name)?;
        let scales_e8m0 = s_raw.to_vec();
        let bias = read_bias_opt(&b_name)?;
        Ok(MuseMxfp8Weight {
            weight_e4m3,
            scales_e8m0,
            bias,
            n,
            k,
        })
    };
    let read_nvfp4 = |prefix: &str| -> Sm75Result<MuseNvfp4Weight> {
        let w_name = format!("{prefix}.weight");
        let s_name = format!("{prefix}.weight_scale");
        let s2_name = format!("{prefix}.weight_scale_2");
        let b_name = format!("{prefix}.bias");
        let (w_raw, w_meta) = inspector.read_tensor_bytes(&w_name)?;
        if w_meta.shape.len() != 2 {
            return Err(Sm75Error::Vision(format!(
                "Muse vision NVFP4 tensor '{w_name}' expected 2D shape, got {:?}",
                w_meta.shape
            )));
        }
        let n = w_meta.shape[0];
        let k = w_meta.shape[1].checked_mul(2).ok_or_else(|| {
            Sm75Error::Vision(format!("Muse vision NVFP4 tensor '{w_name}' k overflow"))
        })?;
        let packed = w_raw.to_vec();
        let (s_raw, _s_meta) = inspector.read_tensor_bytes(&s_name)?;
        let scales_e4m3 = s_raw.to_vec();
        let (s2_vals, _) = inspector.read_tensor_as_f32_any(&s2_name)?;
        if s2_vals.len() != 1 {
            return Err(Sm75Error::Vision(format!(
                "Muse vision NVFP4 scale '{s2_name}' expected scalar, got {} element(s)",
                s2_vals.len()
            )));
        }
        let bias = read_bias_opt(&b_name)?;
        Ok(MuseNvfp4Weight {
            packed,
            scales_e4m3,
            weight_scale_2: s2_vals[0],
            bias,
            n,
            k,
        })
    };

    let patch_embed_weight = read_dense(MuseVisionWeightKeys::PATCH_EMBED_WEIGHT, true)?;
    let pos_table = read_f32_vec(MuseVisionWeightKeys::POS_EMBED_TABLE)?;
    let ln_pre_weight = read_f32_vec(MuseVisionWeightKeys::LN_PRE_WEIGHT)?;
    let ln_pre_bias = read_f32_vec(MuseVisionWeightKeys::LN_PRE_BIAS)?;
    let ln_post_weight = read_f32_vec(MuseVisionWeightKeys::LN_POST_WEIGHT)?;
    let ln_post_bias = read_f32_vec(MuseVisionWeightKeys::LN_POST_BIAS)?;

    let mut layers = Vec::with_capacity(cfg.num_layers);
    for layer_idx in 0..cfg.num_layers {
        let p = MuseVisionWeightKeys::layer_prefix(layer_idx);
        layers.push(MuseVisionLayerWeights {
            norm1_weight: read_f32_vec(&format!("{p}.norm1.weight"))?,
            norm1_bias: read_f32_vec(&format!("{p}.norm1.bias"))?,
            q_proj: read_mxfp8(&format!("{p}.attn.q_proj"))?,
            k_proj: read_mxfp8(&format!("{p}.attn.k_proj"))?,
            v_proj: read_mxfp8(&format!("{p}.attn.v_proj"))?,
            o_proj: read_mxfp8(&format!("{p}.attn.proj"))?,
            norm2_weight: read_f32_vec(&format!("{p}.norm2.weight"))?,
            norm2_bias: read_f32_vec(&format!("{p}.norm2.bias"))?,
            mlp_fc1: read_nvfp4(&format!("{p}.mlp.fc1"))?,
            mlp_fc2: read_mxfp8(&format!("{p}.mlp.fc2"))?,
        });
    }

    let adapter_fc1 = read_dense(MuseVisionWeightKeys::ADAPTER_FC1_WEIGHT, false)?;
    let adapter_fc2 = read_dense(MuseVisionWeightKeys::ADAPTER_FC2_WEIGHT, false)?;
    let vision_projection = read_dense(MuseVisionWeightKeys::PROJECTION_WEIGHT, false)?;

    Ok(MuseVisionHostWeights {
        patch_embed_weight,
        pos_table,
        ln_pre_weight,
        ln_pre_bias,
        ln_post_weight,
        ln_post_bias,
        layers,
        adapter_fc1,
        adapter_fc2,
        vision_projection,
    })
}

pub(crate) fn load_muse_vision_transformer(
    cfg: &Sm75Config,
    runtime: &Arc<CudaRuntime>,
    embed_cache: Arc<VisionEmbedCache>,
) -> Sm75Result<(Option<MuseVisionTransformer>, PreprocessConfig, u32)> {
    let geom = cfg.geometry();
    let vg = geom
        .vision
        .unwrap_or_else(|| VisionGeometry::muse_glimmer_default(geom.hidden_size));
    let preprocess_cfg = PreprocessConfig::from_geometry(&vg);
    let mut spatial_merge_size = vg.spatial_merge_size.max(1);

    let mode = if !cfg.vision_enabled {
        MuseVisionMode::Disabled
    } else {
        parse_muse_vision_mode_env()
    };
    if !mode.is_enabled() {
        tracing::info!(
            arch = "muse_glimmer_1_5_30b",
            vision_enabled = false,
            idle_vit_vram_gib = 0.0_f64,
            "Muse-Glimmer vision disabled (SM75_VISION=0); 0 GiB GPU VRAM used"
        );
        return Ok((None, preprocess_cfg, spatial_merge_size));
    }

    let model_dir = Path::new(&cfg.model_path);
    let cfg_json_path = model_dir.join("config.json");
    let raw_cfg_json = if cfg_json_path.is_file() {
        let raw = std::fs::read_to_string(&cfg_json_path)?;
        raw.contains("\"vision_config\"").then_some(raw)
    } else {
        None
    };
    let mut vit = if let Some(ref raw_cfg) = raw_cfg_json {
        MuseVisionTransformer::from_config_json(raw_cfg, mode)?
    } else {
        MuseVisionTransformer::muse_glimmer_default(mode)?
    }
    .with_max_images(cfg.max_images_per_prompt)?
    .with_embed_cache(embed_cache);
    spatial_merge_size = vit.config().merge_size.max(1) as u32;

    let is_real = !cfg.model_path.is_empty() && sm75_models::is_real_safetensors_dir(&cfg.model_path);
    if !is_real {
        return Ok((Some(vit), preprocess_cfg, spatial_merge_size));
    }

    let inspector = sm75_models::RealCheckpointInspector::open(model_dir)?;
    if !inspector.has_tensor(MuseVisionWeightKeys::PATCH_EMBED_WEIGHT) {
        tracing::info!(
            model_path = %cfg.model_path,
            "checkpoint contains no model.vision_tower.* weights; disabling Muse vision encoder"
        );
        return Ok((None, preprocess_cfg, spatial_merge_size));
    }

    let host_weights = load_host_muse_vision_weights(&inspector, vit.config())?;
    let host_weight_mib = (host_weights.host_bytes() as f64) / (1024.0 * 1024.0);
    vit = vit.with_host_weights(Arc::new(host_weights))?;
    if !runtime.is_mock() {
        let aot = sm75_models::try_load_aot_library().ok().map(Arc::new);
        vit = vit.with_gpu_runtime(Arc::clone(runtime), aot, 0)?;
    }

    tracing::info!(
        arch = "muse_glimmer_1_5_30b",
        mode = mode.as_str(),
        layers = vit.config().num_layers,
        host_weight_mib,
        resident_gpu_bytes = vit.resident_gpu_bytes(),
        "loaded Muse-Glimmer ViT-G/14 vision encoder (Ephemeral mode holds 0 GiB idle GPU VRAM)"
    );
    Ok((Some(vit), preprocess_cfg, spatial_merge_size))
}

