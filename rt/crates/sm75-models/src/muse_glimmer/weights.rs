//! Checkpoint weight loading, NVFP4 repacking, and ephemeral vision encoder hydration for `MuseGlimmerGpuRunner`.
use super::*;

/// Ephemeral ViT-G/14 holder on Rank 0 (`SM75_VISION=ephemeral` default -> **0 GiB VRAM idle**).
pub(super) struct MuseVisionHolder {
    model_dir: PathBuf,
    mode: MuseVisionMode,
    max_images_per_prompt: u32,
    runtime: Arc<CudaRuntime>,
    aot: Arc<Sm75AotLibrary>,
    device_id: i32,
    encoder: Option<MuseVisionTransformer>,
}

impl MuseVisionHolder {
    fn new(
        model_dir: PathBuf,
        mode: MuseVisionMode,
        max_images_per_prompt: u32,
        runtime: Arc<CudaRuntime>,
        aot: Arc<Sm75AotLibrary>,
        device_id: i32,
    ) -> Self {
        Self {
            model_dir,
            mode,
            max_images_per_prompt: max_images_per_prompt.clamp(1, MAX_VISION_IMAGES),
            runtime,
            aot,
            device_id,
            encoder: None,
        }
    }

    pub(super) fn ensure_loaded(&mut self) -> Result<&MuseVisionTransformer> {
        if !self.mode.is_enabled() {
            return Err(Sm75Error::Vision(
                "Muse-Glimmer vision encoder is disabled (SM75_VISION=0)".to_string(),
            ));
        }
        if self.encoder.is_none() {
            let inspector = RealCheckpointInspector::open(&self.model_dir)?;
            let cfg_text = inspector.read_config_json()?;
            let vcfg = match cfg_text.as_deref() {
                Some(txt) => MuseVisionConfig::from_config_json(txt)
                    .unwrap_or_else(|_| MuseVisionConfig::muse_glimmer_1_5_default()),
                None => MuseVisionConfig::muse_glimmer_1_5_default(),
            };
            let mut vit = MuseVisionTransformer::new(vcfg.clone(), self.mode)?
                .with_max_images(self.max_images_per_prompt)?;
            if inspector.has_tensor(MuseVisionWeightKeys::PATCH_EMBED_WEIGHT) {
                let host_weights = load_muse_vision_host_weights(&inspector, &vcfg)?;
                vit = vit.with_host_weights(Arc::new(host_weights))?;
            }
            vit = vit.with_gpu_runtime(
                Arc::clone(&self.runtime),
                Some(Arc::clone(&self.aot)),
                self.device_id,
            )?;
            self.encoder = Some(vit);
        }
        self.encoder
            .as_ref()
            .ok_or_else(|| Sm75Error::Vision("failed to initialize MuseVisionTransformer".into()))
    }
}

fn load_muse_vision_dense(
    inspector: &RealCheckpointInspector,
    name: &str,
    exp_n: usize,
    exp_k: usize,
) -> Result<MuseDenseWeight> {
    let (raw, meta) = inspector.read_tensor_bytes(name)?;
    let n = meta.shape.first().copied().unwrap_or(exp_n);
    let k: usize = if meta.shape.len() > 1 {
        meta.shape[1..].iter().product()
    } else {
        exp_k
    };
    match meta.dtype {
        SafeDType::BF16 => {
            let data: Vec<u16> = raw
                .chunks_exact(2)
                .map(|c| u16::from_le_bytes([c[0], c[1]]))
                .collect();
            Ok(MuseDenseWeight::Bf16 { data, n, k })
        }
        SafeDType::F32 => {
            let data: Vec<f32> = raw
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            Ok(MuseDenseWeight::F32 { data, n, k })
        }
        SafeDType::F16 => {
            let data: Vec<f32> = raw
                .chunks_exact(2)
                .map(|c| f16_bits_to_f32(u16::from_le_bytes([c[0], c[1]])))
                .collect();
            Ok(MuseDenseWeight::F32 { data, n, k })
        }
        other => Err(Sm75Error::Vision(format!(
            "unsupported dense vision tensor '{name}' dtype {other:?}"
        ))),
    }
}

fn load_muse_vision_mxfp8(
    inspector: &RealCheckpointInspector,
    stem: &str,
    exp_n: usize,
    exp_k: usize,
) -> Result<MuseMxfp8Weight> {
    let w_name = format!("{stem}.weight");
    let s_name = format!("{stem}.weight_scale_inv");
    let b_name = format!("{stem}.bias");
    let (w_bytes, w_meta) = inspector.read_tensor_bytes(&w_name)?;
    let (s_bytes, _) = inspector.read_tensor_bytes(&s_name)?;
    let n = w_meta.shape.first().copied().unwrap_or(exp_n);
    let k = w_meta.shape.get(1).copied().unwrap_or(exp_k);
    let bias = if inspector.has_tensor(&b_name) {
        Some(inspector.read_tensor_as_f32(&b_name)?.0)
    } else {
        None
    };
    Ok(MuseMxfp8Weight {
        weight_e4m3: w_bytes.to_vec(),
        scales_e8m0: s_bytes.to_vec(),
        bias,
        n,
        k,
    })
}

fn load_muse_vision_nvfp4(
    inspector: &RealCheckpointInspector,
    stem: &str,
    exp_n: usize,
    exp_k: usize,
) -> Result<MuseNvfp4Weight> {
    let w_name = format!("{stem}.weight");
    let s_name = format!("{stem}.weight_scale");
    let s2_name = format!("{stem}.weight_scale_2");
    let b_name = format!("{stem}.bias");
    let (w_bytes, w_meta) = inspector.read_tensor_bytes(&w_name)?;
    let (s_bytes, _) = inspector.read_tensor_bytes(&s_name)?;
    let (s2_vals, _) = inspector.read_tensor_as_f32_any(&s2_name)?;
    let n = w_meta.shape.first().copied().unwrap_or(exp_n);
    let k = w_meta.shape.get(1).map(|c| c * 2).unwrap_or(exp_k);
    let bias = if inspector.has_tensor(&b_name) {
        Some(inspector.read_tensor_as_f32(&b_name)?.0)
    } else {
        None
    };
    Ok(MuseNvfp4Weight {
        packed: w_bytes.to_vec(),
        scales_e4m3: s_bytes.to_vec(),
        weight_scale_2: s2_vals.first().copied().unwrap_or(1.0),
        bias,
        n,
        k,
    })
}

fn load_muse_vision_host_weights(
    inspector: &RealCheckpointInspector,
    cfg: &MuseVisionConfig,
) -> Result<MuseVisionHostWeights> {
    let h = cfg.hidden_size;
    let inter = cfg.intermediate_size;
    let pw = cfg.patch_width();
    let merged = cfg.merged_dim();
    let ah = cfg.adapter_hidden_size;
    let out_h = cfg.out_hidden_size;

    let patch_embed_weight =
        load_muse_vision_dense(inspector, MuseVisionWeightKeys::PATCH_EMBED_WEIGHT, h, pw)?;
    let (pos_table, _) = inspector.read_tensor_as_f32(MuseVisionWeightKeys::POS_EMBED_TABLE)?;
    let (ln_pre_weight, _) = inspector.read_tensor_as_f32(MuseVisionWeightKeys::LN_PRE_WEIGHT)?;
    let (ln_pre_bias, _) = inspector.read_tensor_as_f32(MuseVisionWeightKeys::LN_PRE_BIAS)?;
    let (ln_post_weight, _) = inspector.read_tensor_as_f32(MuseVisionWeightKeys::LN_POST_WEIGHT)?;
    let (ln_post_bias, _) = inspector.read_tensor_as_f32(MuseVisionWeightKeys::LN_POST_BIAS)?;

    let mut layers = Vec::with_capacity(cfg.num_layers);
    for l in 0..cfg.num_layers {
        let p = MuseVisionWeightKeys::layer_prefix(l);
        layers.push(MuseVisionLayerWeights {
            norm1_weight: inspector.read_tensor_as_f32(&format!("{p}.norm1.weight"))?.0,
            norm1_bias: inspector.read_tensor_as_f32(&format!("{p}.norm1.bias"))?.0,
            q_proj: load_muse_vision_mxfp8(inspector, &format!("{p}.attn.q_proj"), h, h)?,
            k_proj: load_muse_vision_mxfp8(inspector, &format!("{p}.attn.k_proj"), h, h)?,
            v_proj: load_muse_vision_mxfp8(inspector, &format!("{p}.attn.v_proj"), h, h)?,
            o_proj: load_muse_vision_mxfp8(inspector, &format!("{p}.attn.proj"), h, h)?,
            norm2_weight: inspector.read_tensor_as_f32(&format!("{p}.norm2.weight"))?.0,
            norm2_bias: inspector.read_tensor_as_f32(&format!("{p}.norm2.bias"))?.0,
            mlp_fc1: load_muse_vision_nvfp4(inspector, &format!("{p}.mlp.fc1"), inter, h)?,
            mlp_fc2: load_muse_vision_mxfp8(inspector, &format!("{p}.mlp.fc2"), h, inter)?,
        });
    }

    let adapter_fc1 =
        load_muse_vision_dense(inspector, MuseVisionWeightKeys::ADAPTER_FC1_WEIGHT, ah, merged)?;
    let adapter_fc2 =
        load_muse_vision_dense(inspector, MuseVisionWeightKeys::ADAPTER_FC2_WEIGHT, ah, ah)?;
    let vision_projection =
        load_muse_vision_dense(inspector, MuseVisionWeightKeys::PROJECTION_WEIGHT, out_h, ah)?;

    let weights = MuseVisionHostWeights {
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
    };
    weights.validate(cfg)?;
    Ok(weights)
}

/* ========================================================================= */
/* 6. Weight Loaders (Safetensors -> Humming NVFP4 1x16 + `.sm75pack` v2)    */
/* ========================================================================= */

pub(super) fn upload_bytes(runtime: &Arc<CudaRuntime>, data: &[u8]) -> Result<DeviceBuffer> {
    let mut buf = runtime.alloc_device(data.len().max(16))?;
    if !data.is_empty() {
        buf.copy_from_host(data)?;
    }
    Ok(buf)
}

pub(super) fn upload_f16(runtime: &Arc<CudaRuntime>, vals: &[u16]) -> Result<DeviceBuffer> {
    upload_bytes(runtime, bytemuck::cast_slice(vals))
}

pub(super) fn upload_f32(runtime: &Arc<CudaRuntime>, vals: &[f32]) -> Result<DeviceBuffer> {
    upload_bytes(runtime, bytemuck::cast_slice(vals))
}

fn has_nvfp4_stem(inspector: &RealCheckpointInspector, stem: &str) -> bool {
    inspector.has_tensor(&format!("{stem}.weight"))
        && inspector.has_tensor(&format!("{stem}.weight_scale"))
        && inspector.has_tensor(&format!("{stem}.weight_scale_2"))
}

fn repack_nvfp4_to_device(
    runtime: &Arc<CudaRuntime>,
    aot: &Sm75AotLibrary,
    stream: &CudaStream,
    packed_bytes: &[u8],
    scale_humming: &[u8],
    scale2_val: f32,
    shape_n: usize,
    shape_k: usize,
) -> Result<MuseLinearWeight> {
    let expected_packed = (shape_n * shape_k) / 2;
    if packed_bytes.len() != expected_packed {
        return Err(Sm75Error::InvalidConfig(format!(
            "NVFP4 packed weight mismatch for [{shape_n}, {shape_k}]: got {} B, expected {expected_packed} B",
            packed_bytes.len()
        )));
    }
    let src_dev = upload_bytes(runtime, packed_bytes)?;
    let dst_repacked = runtime.alloc_device(expected_packed)?;
    let repack_args = Sm75HummingRepackArgs {
        src_weight: src_dev.as_ptr(),
        dst_repacked: dst_repacked.raw_mut_ptr(),
        num_experts: 1,
        shape_n: shape_n as i32,
        shape_k: shape_k as i32,
        weight_bits: 4,
    };
    unsafe {
        aot.humming_repack_weight(&repack_args, stream.raw())?;
    }
    stream.synchronize()?;
    let scale = upload_bytes(runtime, scale_humming)?;
    let scale2 = upload_f32(runtime, &[scale2_val])?;
    Ok(MuseLinearWeight::Nvfp4 {
        repacked: dst_repacked,
        scale,
        scale2,
        scale2_host: scale2_val,
        shape_n,
        shape_k,
    })
}

/// Slice `[row_start..row_end)` from a 2D ModelOpt NVFP4 projection (`weight`, `weight_scale`, `weight_scale_2`).
fn slice_nvfp4_rows(
    inspector: &RealCheckpointInspector,
    stem: &str,
    row_start: usize,
    row_end: usize,
) -> Result<(Vec<u8>, Vec<u8>, f32, usize)> {
    let w_name = format!("{stem}.weight");
    let s_name = format!("{stem}.weight_scale");
    let s2_name = format!("{stem}.weight_scale_2");
    let (w_bytes, w_meta) = inspector.read_tensor_bytes(&w_name)?;
    let (s_bytes, _) = inspector.read_tensor_bytes(&s_name)?;
    let (s2_vals, _) = inspector.read_tensor_as_f32_any(&s2_name)?;
    if w_meta.shape.len() != 2 || w_meta.dtype != SafeDType::U8 {
        return Err(Sm75Error::InvalidConfig(format!(
            "{w_name}: expected 2D U8 NVFP4 packed tensor, got {:?} {:?}",
            w_meta.dtype, w_meta.shape
        )));
    }
    let total_rows = w_meta.shape[0];
    let packed_k = w_meta.shape[1];
    let shape_k = packed_k * 2;
    let groups_k = shape_k / 16;
    if row_start > row_end || row_end > total_rows {
        return Err(Sm75Error::InvalidConfig(format!(
            "{w_name}: row slice [{row_start}..{row_end}) out of bounds for rows={total_rows}"
        )));
    }
    let w_end_b = row_end * packed_k;
    let s_end_b = row_end * groups_k;
    if w_end_b > w_bytes.len() || s_end_b > s_bytes.len() {
        return Err(Sm75Error::InvalidConfig(format!(
            "{w_name}: NVFP4 byte slice overflow (w {} > {}, s {} > {})",
            w_end_b,
            w_bytes.len(),
            s_end_b,
            s_bytes.len()
        )));
    }
    let w_slice = w_bytes[row_start * packed_k..w_end_b].to_vec();
    let s_slice = s_bytes[row_start * groups_k..s_end_b].to_vec();
    let s2 = s2_vals.first().copied().unwrap_or(1.0);
    Ok((w_slice, s_slice, s2, shape_k))
}

/// Slice `[col_start..col_end)` (both multiples of 16) from a 2D ModelOpt NVFP4 projection.
fn slice_nvfp4_cols(
    inspector: &RealCheckpointInspector,
    stem: &str,
    col_start: usize,
    col_end: usize,
) -> Result<(Vec<u8>, Vec<u8>, f32, usize)> {
    let w_name = format!("{stem}.weight");
    let s_name = format!("{stem}.weight_scale");
    let s2_name = format!("{stem}.weight_scale_2");
    let (w_bytes, w_meta) = inspector.read_tensor_bytes(&w_name)?;
    let (s_bytes, _) = inspector.read_tensor_bytes(&s_name)?;
    let (s2_vals, _) = inspector.read_tensor_as_f32_any(&s2_name)?;
    if w_meta.shape.len() != 2 || w_meta.dtype != SafeDType::U8 {
        return Err(Sm75Error::InvalidConfig(format!(
            "{w_name}: expected 2D U8 NVFP4 packed tensor, got {:?} {:?}",
            w_meta.dtype, w_meta.shape
        )));
    }
    if col_start % 16 != 0 || col_end % 16 != 0 || col_start > col_end {
        return Err(Sm75Error::InvalidConfig(format!(
            "{w_name}: NVFP4 col slice [{col_start}..{col_end}) must be 16-aligned"
        )));
    }
    let shape_n = w_meta.shape[0];
    let packed_k_full = w_meta.shape[1];
    let full_k = packed_k_full * 2;
    let groups_k_full = full_k / 16;
    if col_end > full_k {
        return Err(Sm75Error::InvalidConfig(format!(
            "{w_name}: col slice [{col_start}..{col_end}) exceeds K={full_k}"
        )));
    }
    if shape_n * packed_k_full > w_bytes.len() || shape_n * groups_k_full > s_bytes.len() {
        return Err(Sm75Error::InvalidConfig(format!(
            "{w_name}: NVFP4 buffer shorter than expected for [{shape_n}, {full_k}]"
        )));
    }
    let p_s = col_start / 2;
    let p_e = col_end / 2;
    let g_s = col_start / 16;
    let g_e = col_end / 16;
    let p_w = p_e - p_s;
    let g_w = g_e - g_s;
    let mut w_out = Vec::with_capacity(shape_n * p_w);
    let mut s_out = Vec::with_capacity(shape_n * g_w);
    for r in 0..shape_n {
        let wr = r * packed_k_full;
        w_out.extend_from_slice(&w_bytes[wr + p_s..wr + p_e]);
        let sr = r * groups_k_full;
        s_out.extend_from_slice(&s_bytes[sr + g_s..sr + g_e]);
    }
    let s2 = s2_vals.first().copied().unwrap_or(1.0);
    Ok((w_out, s_out, s2, shape_n))
}

/// Load & fuse `[Q, K, V, Gate]` NVFP4 1x16 projections with deterministic KV-head replication.
fn load_muse_fused_qkv_gate(
    inspector: &RealCheckpointInspector,
    runtime: &Arc<CudaRuntime>,
    aot: &Sm75AotLibrary,
    stream: &CudaStream,
    layer_prefix: &str,
    shard: &MuseTpShardLayout,
) -> Result<MuseLinearWeight> {
    let q_stem = format!("{layer_prefix}.self_attn.q_proj");
    let k_stem = format!("{layer_prefix}.self_attn.k_proj");
    let v_stem = format!("{layer_prefix}.self_attn.v_proj");
    let g_stem = format!("{layer_prefix}.self_attn.gate_proj");

    let q_start = shard.rank * shard.q_dim_local;
    let q_end = q_start + shard.q_dim_local;
    let kv_start = shard.kv_head_idx * MUSE_HEAD_DIM;
    let kv_end = kv_start + shard.kv_dim_local;

    let (qw, qs, qs2, k_dim) = slice_nvfp4_rows(inspector, &q_stem, q_start, q_end)?;
    let (kw, ks, ks2, _) = slice_nvfp4_rows(inspector, &k_stem, kv_start, kv_end)?;
    let (vw, vs, vs2, _) = slice_nvfp4_rows(inspector, &v_stem, kv_start, kv_end)?;
    let (gw, gs, gs2, _) = slice_nvfp4_rows(inspector, &g_stem, q_start, q_end)?;

    let mut packed = Vec::with_capacity(qw.len() + kw.len() + vw.len() + gw.len());
    packed.extend_from_slice(&qw);
    packed.extend_from_slice(&kw);
    packed.extend_from_slice(&vw);
    packed.extend_from_slice(&gw);

    let (fused_scales, s2_fused) =
        fuse_nvfp4_multi_scales(&[(&qs, qs2), (&ks, ks2), (&vs, vs2), (&gs, gs2)]);
    let scale_humming = transform_humming_nvfp4_weight_scale(
        &fused_scales,
        shard.qkv_gate_dim_local,
        k_dim / 16,
    )?;
    repack_nvfp4_to_device(
        runtime,
        aot,
        stream,
        &packed,
        &scale_humming,
        s2_fused,
        shard.qkv_gate_dim_local,
        k_dim,
    )
}

/// Load & fuse MLP `[gate_proj, up_proj]` NVFP4 1x16 projections (`[2 * inter_local, 6656]`).
fn load_muse_fused_gate_up(
    inspector: &RealCheckpointInspector,
    runtime: &Arc<CudaRuntime>,
    aot: &Sm75AotLibrary,
    stream: &CudaStream,
    layer_prefix: &str,
    shard: &MuseTpShardLayout,
) -> Result<MuseLinearWeight> {
    let g_stem = format!("{layer_prefix}.mlp.gate_proj");
    let u_stem = format!("{layer_prefix}.mlp.up_proj");
    let r_start = shard.inter_start;
    let r_end = r_start + shard.inter_local;

    let (gw, gs, gs2, k_dim) = slice_nvfp4_rows(inspector, &g_stem, r_start, r_end)?;
    let (uw, us, us2, _) = slice_nvfp4_rows(inspector, &u_stem, r_start, r_end)?;

    let mut packed = Vec::with_capacity(gw.len() + uw.len());
    packed.extend_from_slice(&gw);
    packed.extend_from_slice(&uw);

    let (fused_scales, s2_fused) = fuse_nvfp4_multi_scales(&[(&gs, gs2), (&us, us2)]);
    let scale_humming = transform_humming_nvfp4_weight_scale(
        &fused_scales,
        shard.gate_up_dim_local,
        k_dim / 16,
    )?;
    repack_nvfp4_to_device(
        runtime,
        aot,
        stream,
        &packed,
        &scale_humming,
        s2_fused,
        shard.gate_up_dim_local,
        k_dim,
    )
}

/// Load a column-sharded NVFP4 Row-Parallel projection (`o_proj` or `down_proj`).
fn load_muse_col_sharded_nvfp4(
    inspector: &RealCheckpointInspector,
    runtime: &Arc<CudaRuntime>,
    aot: &Sm75AotLibrary,
    stream: &CudaStream,
    stem: &str,
    col_start: usize,
    col_end: usize,
) -> Result<MuseLinearWeight> {
    let (packed, scales, s2, shape_n) = slice_nvfp4_cols(inspector, stem, col_start, col_end)?;
    let shape_k = col_end - col_start;
    let scale_humming = transform_humming_nvfp4_weight_scale(&scales, shape_n, shape_k / 16)?;
    repack_nvfp4_to_device(
        runtime,
        aot,
        stream,
        &packed,
        &scale_humming,
        s2,
        shape_n,
        shape_k,
    )
}

/// Load a row-sharded NVFP4 projection (vocab-sharded 64-aligned `lm_head`).
fn load_muse_row_sharded_nvfp4(
    inspector: &RealCheckpointInspector,
    runtime: &Arc<CudaRuntime>,
    aot: &Sm75AotLibrary,
    stream: &CudaStream,
    stem: &str,
    row_start: usize,
    row_end: usize,
) -> Result<MuseLinearWeight> {
    let (packed, scales, s2, shape_k) = slice_nvfp4_rows(inspector, stem, row_start, row_end)?;
    let shape_n = row_end - row_start;
    let scale_humming = transform_humming_nvfp4_weight_scale(&scales, shape_n, shape_k / 16)?;
    repack_nvfp4_to_device(
        runtime,
        aot,
        stream,
        &packed,
        &scale_humming,
        s2,
        shape_n,
        shape_k,
    )
}

/// Load `lm_head` (ModelOpt NVFP4 primary, BF16/FP16 row-sharded fallback).
fn load_muse_lm_head(
    inspector: &RealCheckpointInspector,
    runtime: &Arc<CudaRuntime>,
    aot: &Sm75AotLibrary,
    stream: &CudaStream,
    lm_prefix: &str,
    shard: &MuseTpShardLayout,
) -> Result<MuseLinearWeight> {
    let candidates = [
        "lm_head".to_string(),
        format!("{lm_prefix}lm_head"),
        "model.language_model.lm_head".to_string(),
    ];
    let stem = candidates
        .iter()
        .find(|s| inspector.has_tensor(&format!("{s}.weight")))
        .cloned()
        .ok_or_else(|| {
            Sm75Error::Loader(format!(
                "Muse-Glimmer missing lm_head.weight (tried: {})",
                candidates.join(", ")
            ))
        })?;
    if has_nvfp4_stem(inspector, &stem) {
        return load_muse_row_sharded_nvfp4(
            inspector,
            runtime,
            aot,
            stream,
            &stem,
            shard.vocab_offset,
            shard.vocab_end,
        );
    }
    let w_name = format!("{stem}.weight");
    let (raw, meta) = inspector.read_tensor_bytes(&w_name)?;
    let shape_k = meta.shape.get(1).copied().unwrap_or(MUSE_HIDDEN_SIZE);
    let shape_n = shard.vocab_local;
    let row_bytes = shape_k * meta.dtype.element_bytes();
    let slice = &raw[shard.vocab_offset * row_bytes..shard.vocab_end * row_bytes];
    let f16_vals: Vec<u16> = match meta.dtype {
        SafeDType::BF16 => slice
            .chunks_exact(2)
            .map(|c| f32_to_f16_bits_clamped(bf16_bits_to_f32(u16::from_le_bytes([c[0], c[1]]))))
            .collect(),
        SafeDType::F16 => slice
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect(),
        SafeDType::F32 => slice
            .chunks_exact(4)
            .map(|c| f32_to_f16_bits_clamped(f32::from_le_bytes([c[0], c[1], c[2], c[3]])))
            .collect(),
        other => {
            return Err(Sm75Error::Loader(format!(
                "unsupported lm_head dtype {other:?} for '{w_name}'"
            )));
        }
    };
    Ok(MuseLinearWeight::Fp16 {
        weight: upload_f16(runtime, &f16_vals)?,
        shape_n,
        shape_k,
    })
}

/// Load `embed_tokens` as ModelOpt NVFP4 (Invariant 1) or FP16 fallback.
fn load_muse_embed_tokens(
    inspector: &RealCheckpointInspector,
    runtime: &Arc<CudaRuntime>,
    lm_prefix: &str,
) -> Result<MuseEmbedTable> {
    let candidates = [
        format!("{lm_prefix}embed_tokens"),
        "model.language_model.embed_tokens".to_string(),
        "model.embed_tokens".to_string(),
    ];
    let stem = candidates
        .iter()
        .find(|s| inspector.has_tensor(&format!("{s}.weight")))
        .cloned()
        .ok_or_else(|| {
            Sm75Error::Loader(format!(
                "Muse-Glimmer missing embed_tokens.weight (tried: {})",
                candidates.join(", ")
            ))
        })?;
    if has_nvfp4_stem(inspector, &stem) {
        let (w_bytes, w_meta) = inspector.read_tensor_bytes(&format!("{stem}.weight"))?;
        let (s_bytes, _) = inspector.read_tensor_bytes(&format!("{stem}.weight_scale"))?;
        let (s2_vals, _) = inspector.read_tensor_as_f32_any(&format!("{stem}.weight_scale_2"))?;
        if w_meta.dtype != SafeDType::U8 || w_meta.shape.len() != 2 {
            return Err(Sm75Error::InvalidConfig(format!(
                "{stem}.weight: expected 2D U8 NVFP4 embed_tokens, got {:?} {:?}",
                w_meta.dtype, w_meta.shape
            )));
        }
        let w_scale2 = s2_vals.first().copied().unwrap_or(1.0);
        if !w_scale2.is_finite() {
            return Err(Sm75Error::InvalidConfig(format!(
                "{stem}.weight_scale_2 is non-finite ({w_scale2})"
            )));
        }
        return Ok(MuseEmbedTable::Nvfp4 {
            w_packed: upload_bytes(runtime, w_bytes)?,
            w_scale_fp8: upload_bytes(runtime, s_bytes)?,
            w_scale2,
        });
    }
    let (f16_vals, _) = inspector.read_tensor_as_f16(&format!("{stem}.weight"))?;
    Ok(MuseEmbedTable::Fp16(upload_f16(runtime, &f16_vals)?))
}

fn load_muse_weights_from_safetensors(
    inspector: &RealCheckpointInspector,
    lm_prefix: &str,
    meta: &MuseRuntimeMeta,
    shard: &MuseTpShardLayout,
    runtime: &Arc<CudaRuntime>,
    aot: &Sm75AotLibrary,
    stream: &CudaStream,
) -> Result<(
    MuseEmbedTable,
    DeviceBuffer,
    DeviceBuffer,
    MuseLinearWeight,
    Vec<MuseLayerWeights>,
)> {
    // Prefetch all language-model shards in parallel.
    let mut prefetch_names = Vec::with_capacity(meta.num_layers * 16 + 8);
    prefetch_names.push(format!("{lm_prefix}embed_tokens.weight"));
    prefetch_names.push(format!("{lm_prefix}norm.weight"));
    prefetch_names.push("lm_head.weight".to_string());
    for l in 0..meta.num_layers {
        let p = format!("{lm_prefix}layers.{l}");
        for suffix in [
            "input_layernorm.weight",
            "post_attention_layernorm.weight",
            "pre_feedforward_layernorm.weight",
            "post_feedforward_layernorm.weight",
            "self_attn.q_proj.weight",
            "self_attn.k_proj.weight",
            "self_attn.v_proj.weight",
            "self_attn.gate_proj.weight",
            "self_attn.o_proj.weight",
            "mlp.gate_proj.weight",
            "mlp.up_proj.weight",
            "mlp.down_proj.weight",
        ] {
            prefetch_names.push(format!("{p}.{suffix}"));
        }
    }
    let _ = inspector.prefetch_shards_for_tensors(&prefetch_names);

    let embed_tokens = load_muse_embed_tokens(inspector, runtime, lm_prefix)?;

    // Invariant 7: Final norm is PLAIN RMSNorm (NEVER +1.0!).
    let final_norm_candidates = [
        format!("{lm_prefix}norm.weight"),
        "model.language_model.norm.weight".to_string(),
        "model.norm.weight".to_string(),
    ];
    let final_norm_name = final_norm_candidates
        .iter()
        .find(|n| inspector.has_tensor(n))
        .cloned()
        .ok_or_else(|| {
            Sm75Error::Loader(format!(
                "Muse-Glimmer missing final norm.weight (tried: {})",
                final_norm_candidates.join(", ")
            ))
        })?;
    let (final_norm_raw_f32, _) = inspector.read_tensor_as_f32(&final_norm_name)?;
    let final_norm_f16 = upload_f16(runtime, &f32_plain_to_f16(&final_norm_raw_f32))?;

    let lm_head_tp = load_muse_lm_head(inspector, runtime, aot, stream, lm_prefix, shard)?;

    // Layer 0 input_layernorm FP16 pre-offset `(1.0 + w)` for initial `rmsnorm_fp16(..., add_unit_offset=0)`.
    let (l0_in_f32, _) =
        inspector.read_tensor_as_f32(&format!("{lm_prefix}layers.0.input_layernorm.weight"))?;
    let layer0_input_norm_f16 = upload_f16(
        runtime,
        &if meta.use_gemma_layer_norm_offset {
            f32_add_unit_offset_to_f16(&l0_in_f32)
        } else {
            f32_plain_to_f16(&l0_in_f32)
        },
    )?;

    // Parallel CPU decode of all 52 layers' FP32 norm tensors.
    let norm_vecs: Vec<(Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>)> = (0..meta.num_layers)
        .into_par_iter()
        .map(|l| -> Result<_> {
            let p = format!("{lm_prefix}layers.{l}");
            let n_in = inspector
                .read_tensor_as_f32(&format!("{p}.input_layernorm.weight"))?
                .0;
            let n_post_attn = inspector
                .read_tensor_as_f32(&format!("{p}.post_attention_layernorm.weight"))?
                .0;
            let n_pre_ffn = inspector
                .read_tensor_as_f32(&format!("{p}.pre_feedforward_layernorm.weight"))?
                .0;
            let n_post_ffn = inspector
                .read_tensor_as_f32(&format!("{p}.post_feedforward_layernorm.weight"))?
                .0;
            Ok((n_in, n_post_attn, n_pre_ffn, n_post_ffn))
        })
        .collect::<Result<Vec<_>>>()?;

    let mut layers = Vec::with_capacity(meta.num_layers);
    let mut swa_idx = 0usize;
    let mut global_idx = 0usize;
    let o_col_start = shard.rank * shard.q_dim_local;
    let o_col_end = o_col_start + shard.q_dim_local;
    let down_col_start = shard.inter_start;
    let down_col_end = down_col_start + shard.inter_local;

    for (l, (n_in, n_post_attn, n_pre_ffn, n_post_ffn)) in norm_vecs.into_iter().enumerate() {
        let p = format!("{lm_prefix}layers.{l}");
        let is_global = meta.is_global_layer(l);
        let pool_idx = if is_global {
            let id = global_idx;
            global_idx += 1;
            id
        } else {
            let id = swa_idx;
            swa_idx += 1;
            id
        };

        let qkv_gate_proj =
            load_muse_fused_qkv_gate(inspector, runtime, aot, stream, &p, shard)?;
        let o_proj = load_muse_col_sharded_nvfp4(
            inspector,
            runtime,
            aot,
            stream,
            &format!("{p}.self_attn.o_proj"),
            o_col_start,
            o_col_end,
        )?;
        let gate_up_proj = load_muse_fused_gate_up(inspector, runtime, aot, stream, &p, shard)?;
        let down_proj = load_muse_col_sharded_nvfp4(
            inspector,
            runtime,
            aot,
            stream,
            &format!("{p}.mlp.down_proj"),
            down_col_start,
            down_col_end,
        )?;

        layers.push(MuseLayerWeights {
            layer_idx: l,
            is_global,
            pool_idx,
            input_layernorm_f32: upload_f32(runtime, &n_in)?,
            post_attention_layernorm_f32: upload_f32(runtime, &n_post_attn)?,
            pre_feedforward_layernorm_f32: upload_f32(runtime, &n_pre_ffn)?,
            post_feedforward_layernorm_f32: upload_f32(runtime, &n_post_ffn)?,
            qkv_gate_proj,
            o_proj,
            gate_up_proj,
            down_proj,
        });
    }

    Ok((
        embed_tokens,
        layer0_input_norm_f16,
        final_norm_f16,
        lm_head_tp,
        layers,
    ))
}

impl MuseGlimmerGpuRunner {
    /// Load `Muse-Glimmer-1.5-30B-NVFP4` weights (warm `.sm75pack` v2 or lazy mmap Safetensors),
    /// allocate Pool 1A SWA-2048 ring + Pool 1B Global paged KV, and initialize Decode CUDA Graph IO.
    pub fn load_from_checkpoint(ctx: ModelExecutionContext) -> Result<Self> {
        let load_start = Instant::now();
        let config = ctx.config;
        let rank = ctx.rank as usize;
        let tp = config.topology.tp.max(1) as usize;
        let device_id = ctx.device_id;
        let runtime = ctx.runtime;
        let aot = ctx.aot.ok_or_else(|| {
            Sm75Error::InvalidConfig(
                "MuseGlimmerGpuRunner requires loaded Sm75AotLibrary (`libvllm_sm75_aot.so`)"
                    .to_string(),
            )
        })?;
        if runtime.backend() == CudaBackend::RealCuda && !aot.has_muse_ops() {
            return Err(Sm75Error::AotKernel {
                status: sm75_aot_sys::SM75_ERR_UNSUPPORTED,
                op: "sm75_muse_ops_suite",
            });
        }
        runtime.set_device(device_id)?;
        let num_sms = runtime
            .device_info(device_id)
            .map(|d| d.multi_processor_count.max(1) as u32)
            .unwrap_or(56);
        let stream = ctx.stream;
        let cublas = runtime.create_cublas()?;
        cublas.set_stream(&stream)?;

        let model_dir = PathBuf::from(&config.model_path);
        let inspector = RealCheckpointInspector::open(&model_dir)?;
        let det = inspector.detect_model_arch();
        if det.kind != CheckpointKind::MuseGlimmerNvfp4 && det.kind != CheckpointKind::Unknown {
            return Err(Sm75Error::InvalidConfig(format!(
                "MuseGlimmerGpuRunner expected MuseGlimmerNvfp4 checkpoint, got {:?}",
                det.kind
            )));
        }
        let cfg_text = inspector.read_config_json()?;
        let meta = MuseRuntimeMeta::from_config_json(cfg_text.as_deref());
        let shard = compute_muse_tp_shard_layout(rank, tp, meta.vocab_size)?;

        let geom = ModelGeometry::muse_glimmer_1_5_30b();
        let kv_dtype = config.kv_dtype;

        let pack_spec = ModelPackSpec::from_config(
            &config,
            SM75_AOT_ABI_VERSION as u32,
            false,
            false,
        );
        let pack_key = compute_model_pack_key(&pack_spec).ok();

        let (
            embed_tokens,
            layer0_input_norm_f16,
            final_norm_f16,
            lm_head_tp,
            layers,
            mut pack_cache_status,
            hydrated_from_pack,
        ) = if let Some(ref key) = pack_key {
            if let Some(h) = weight_pack::try_hydrate_muse_from_pack(
                &pack_spec,
                key,
                rank as u32,
                &meta,
                &shard,
                &runtime,
                &stream,
            ) {
                (
                    h.embed_tokens,
                    h.layer0_input_norm_f16,
                    h.final_norm_f16,
                    h.lm_head_tp,
                    h.layers,
                    h.status,
                    true,
                )
            } else {
                let (e, l0, fn_, lm, ls) = load_muse_weights_from_safetensors(
                    &inspector,
                    &det.lm_prefix,
                    &meta,
                    &shard,
                    &runtime,
                    &aot,
                    &stream,
                )?;
                (
                    e,
                    l0,
                    fn_,
                    lm,
                    ls,
                    pack_cache_miss_status(key.short_hex(), 0.0, 0),
                    false,
                )
            }
        } else {
            let (e, l0, fn_, lm, ls) = load_muse_weights_from_safetensors(
                &inspector,
                &det.lm_prefix,
                &meta,
                &shard,
                &runtime,
                &aot,
                &stream,
            )?;
            (e, l0, fn_, lm, ls, pack_cache_miss_status("none", 0.0, 0), false)
        };

        let unit_ones = vec![0x3C00u16; meta.hidden_size]; // IEEE-754 FP16 1.0
        let unit_ones_fp16 = upload_f16(&runtime, &unit_ones)?;

        // Reusable zero-initialized Stream-K lock buffer (256 KiB; Humming self-resets locks
        // before every kernel exit so it is 100% CUDA Graph capture/replay safe).
        let mut humming_locks = runtime.alloc_device(65_536 * std::mem::size_of::<i32>())?;
        humming_locks.zero_async(&stream)?;
        stream.synchronize()?;

        let target_weights_vram_bytes = embed_tokens.vram_bytes()
            + (unit_ones_fp16.len() + layer0_input_norm_f16.len() + final_norm_f16.len()) as u64
            + lm_head_tp.vram_bytes()
            + layers.iter().map(MuseLayerWeights::vram_bytes).sum::<u64>();

        if !hydrated_from_pack {
            let pack_meta = MuseGlimmerPackMeta::from_runtime(
                &meta,
                &shard,
                embed_tokens.is_nvfp4(),
                embed_tokens.scale2(),
            );
            let written_bytes = if let Some(ref key) = pack_key {
                weight_pack::try_write_muse_pack(
                    &pack_spec,
                    key,
                    rank as u32,
                    &pack_meta,
                    &embed_tokens,
                    &layer0_input_norm_f16,
                    &final_norm_f16,
                    &lm_head_tp,
                    &layers,
                    target_weights_vram_bytes,
                )
                .unwrap_or(0)
            } else {
                0
            };
            pack_cache_status.load_ms = load_start.elapsed().as_secs_f64() * 1000.0;
            pack_cache_status.pack_bytes = written_bytes;
            inspector.advise_dontneed_loaded_shards();
        }

        // Pool 1A (39-layer fixed FP16 SWA ring, physical cap = MUSE_SWA_RING_CAP = 2064,
        // max slots = MAX_MUSE_SWA_RING_SLOTS = 64) + Pool 1B (13-layer Global paged KV).
        let swa_layer_count = meta.swa_layer_count();
        let global_layer_count = meta.global_layer_count();
        let swa_ring_cap = meta.swa_ring_cap.max(MUSE_SWA_RING_CAP as usize);
        let max_swa_slots = (config.max_num_seqs as usize).clamp(1, MAX_MUSE_SWA_RING_SLOTS as usize);

        // Load worker-colocated GPU DFlash-2 drafter BEFORE Pool 1B KV cache sizing so KV pool
        // headroom accurately reflects draft weights + 5-layer draft SWA rings.
        let dflash2: Option<Box<Qwen4DFlash2GpuDrafter>> = match &config.spec_mode {
            SpecMode::DFlash2 {
                draft_model_path,
                num_spec_tokens,
                block_size,
            } if !draft_model_path.trim().is_empty() => {
                let mut drafter = Qwen4DFlash2GpuDrafter::load_with_quant_and_aot(
                    draft_model_path,
                    *num_spec_tokens,
                    *block_size,
                    rank as u32,
                    tp as u32,
                    device_id,
                    &runtime,
                    Some(&aot),
                    max_swa_slots,
                    DenseQuantMode::Fp16,
                    LmHeadQuantMode::Fp16,
                    DEFAULT_INT8_SQNR_MIN_DB,
                    false,
                    num_sms,
                )?;
                match &embed_tokens {
                    MuseEmbedTable::Nvfp4 {
                        w_packed,
                        w_scale_fp8,
                        w_scale2,
                    } => {
                        drafter.set_shared_nvfp4_embed(Some(SharedTargetNvfp4Embed {
                            w_packed_addr: w_packed.as_ptr() as usize,
                            w_scale_fp8_addr: w_scale_fp8.as_ptr() as usize,
                            w_scale2: *w_scale2,
                            apply_unit_rmsnorm: meta.has_embed_norm,
                            rms_eps: meta.rms_norm_eps,
                        }));
                    }
                    MuseEmbedTable::Fp16(_) => {
                        drafter.set_shared_nvfp4_embed(None);
                    }
                }
                match &lm_head_tp {
                    MuseLinearWeight::Nvfp4 {
                        repacked,
                        scale,
                        scale2,
                        ..
                    } => {
                        drafter.set_shared_target_lm_head(SharedTargetLmHead::Nvfp4 {
                            repacked_addr: repacked.as_ptr() as usize,
                            scale_addr: scale.as_ptr() as usize,
                            scale2_addr: scale2.as_ptr() as usize,
                            locks_addr: humming_locks.raw_mut_ptr() as usize,
                            num_sms,
                        });
                    }
                    MuseLinearWeight::Fp16 { .. } => {
                        drafter.set_shared_target_lm_head(SharedTargetLmHead::Fp16);
                    }
                }
                tracing::info!(
                    rank,
                    device_id,
                    tp,
                    draft_model_path = %draft_model_path,
                    num_spec_tokens = drafter.num_spec_tokens(),
                    block_size = drafter.config().block_size,
                    draft_weights_mib = drafter.weights_vram_bytes() / (1024 * 1024),
                    nvfp4_active = drafter.is_nvfp4_active(),
                    adaptive = drafter.adaptive_controller().is_enabled(),
                    target_layers = ?drafter.target_layer_ids(),
                    "loaded Muse-Glimmer GPU DFlash-2 drafter with shared target NVFP4 embed & lm_head"
                );
                Some(Box::new(drafter))
            }
            _ => None,
        };
        let weights_vram_bytes =
            target_weights_vram_bytes + dflash2.as_ref().map_or(0, |d| d.weights_vram_bytes());

        let one_swa_ring_bytes =
            max_swa_slots * swa_ring_cap * shard.kv_local * meta.head_dim * 2;
        let injected_swa_addr = ctx.kv_pools.swa_ring;

        // P1-6: Reuse externally allocated Pool 1A `swa_ring` on ALL TP ranks (TP==1 and TP>1)
        // for zero duplicate VRAM; self-allocate ONLY when `ctx.kv_pools.swa_ring == 0` (unit/standalone).
        let swa_pool = if injected_swa_addr != 0 {
            MuseSwaRingPool::External {
                base_addr: injected_swa_addr,
                one_ring_bytes: one_swa_ring_bytes,
                num_swa_layers: swa_layer_count,
            }
        } else {
            let mut k_rings = Vec::with_capacity(swa_layer_count);
            let mut v_rings = Vec::with_capacity(swa_layer_count);
            for _ in 0..swa_layer_count {
                let mut k = runtime.alloc_device(one_swa_ring_bytes)?;
                let mut v = runtime.alloc_device(one_swa_ring_bytes)?;
                k.zero_async(&stream)?;
                v.zero_async(&stream)?;
                k_rings.push(k);
                v_rings.push(v);
            }
            stream.synchronize()?;
            MuseSwaRingPool::Owned { k_rings, v_rings }
        };

        let row_bytes = muse_global_kv_row_bytes(kv_dtype, meta.head_dim);
        let one_layer_block_bytes = MUSE_PAGE_SIZE * shard.kv_local * row_bytes;
        let all_global_layers_block_bytes = global_layer_count * 2 * one_layer_block_bytes;

        // P0-1: Dynamically size Prefill `StaticArena` from `SM75_PREFILL_WS_MB` and free VRAM
        // (256-384 MiB auto covering `chunk_tokens <= 2048` while strictly preserving a KV floor).
        let (free_before_arena, _total_vram_pre) = runtime.mem_get_info(device_id)?;
        let min_kv_floor_bytes = MUSE_MIN_KV_RESERVE_BYTES
            .saturating_add(all_global_layers_block_bytes.saturating_mul(64))
            .min(free_before_arena / 2);
        let prefill_ws_env = std::env::var("SM75_PREFILL_WS_MB").ok();
        let arena_bytes = if runtime.backend() == CudaBackend::RealCuda {
            resolve_muse_prefill_arena_bytes(
                MUSE_DEFAULT_PREFILL_CHUNK_TOKENS,
                &shard,
                free_before_arena,
                min_kv_floor_bytes,
                prefill_ws_env.as_deref(),
            )
        } else {
            crate::context::DEFAULT_MOCK_ARENA_BYTES
        };
        let arena = StaticArena::new(&runtime, arena_bytes)?;
        let max_prefill_chunk_tokens = if runtime.backend() == CudaBackend::RealCuda {
            compute_muse_max_prefill_chunk_tokens(arena_bytes, &shard, meta.hidden_size)
                .min(meta.sliding_window)
                .min(swa_ring_cap)
                .max(1)
        } else {
            meta.sliding_window.min(swa_ring_cap).max(1)
        };

        // Contract C-001b: Select topology-aware lossless FP16 Prefill AllReduce route (`HostPinnedPipe`
        // on Xeon PHB/NODE cross-RC hosts without a PCIe Switch; `Tp4DirectRsPush4` on true PCIe
        // Switch full-mesh fabrics). Decode CUDA Graph (`rows <= 16`) always keeps 4-in-1 UVA P2P.
        let base_dev = (device_id - rank as i32).max(0);
        let device_ids: Vec<i32> = (0..tp).map(|r| base_dev + r as i32).collect();
        let all_pairs_ok = ctx
            .p2p_buffers
            .as_ref()
            .is_some_and(|p| p.peers_initialized);
        let intra_pix_ok = ctx
            .p2p_buffers
            .as_ref()
            .is_some_and(|p| p.peers_initialized || p.dcp_peers_initialized);
        let pix_group_size = ctx.pix_group_size.max(1);
        let has_switch = if tp > 1 {
            has_pcie_switch_full_mesh(&runtime, &device_ids)
        } else {
            false
        };
        let prefill_ar_route = if tp > 1 {
            select_prefill_fp16_ar_route_v2(
                P2pDmaMode::from_env(),
                tp,
                4096,
                has_switch,
                all_pairs_ok,
                intra_pix_ok,
                pix_group_size,
                aot.has_p2p_tp4_direct_rs_push4(),
                aot.has_p2p_hier_pix_node_ar(),
                true,
                false,
            )
        } else {
            PrefillCollectiveRoute::NcclFp16
        };
        let host_pinned_ar =
            if tp > 1 && prefill_ar_route == PrefillCollectiveRoute::HostPinnedPipe {
                let max_bt = (config.max_num_batched_tokens as usize).max(max_prefill_chunk_tokens);
                let hp_cap = max_bt.clamp(4096, 8192) * MUSE_HIDDEN_SIZE;
                match HostPinnedAllReduceState::get_or_init_for_group(&runtime, &device_ids, hp_cap)
                {
                    Ok(state) => Some(state),
                    Err(err) => {
                        tracing::warn!(
                            rank,
                            tp,
                            error = %err,
                            "HostPinnedAllReduceState init failed; falling back to lossless FP16 P2P/NCCL prefill AR"
                        );
                        None
                    }
                }
            } else {
                None
            };

        // Pre-allocate chunk-sized `eager_dflash_aux` BEFORE Pool 1B KV allocation when GPU
        // DFlash-2 is active so long-context prefill chunks never incur lazy VRAM OOM.
        let (eager_dflash_aux, eager_dflash_aux_cap_tokens) =
            if dflash2.is_some() && runtime.backend() == CudaBackend::RealCuda {
                let aux_cap = max_prefill_chunk_tokens.clamp(64, MUSE_DEFAULT_PREFILL_CHUNK_TOKENS);
                let aux_bytes = aux_cap * MUSE_DFLASH2_TARGET_LAYERS.len() * meta.hidden_size * 2;
                (Some(runtime.alloc_device(aux_bytes)?), aux_cap)
            } else {
                (None, 0usize)
            };

        // Size Pool 1B Global paged blocks from remaining free VRAM while respecting gpu_memory_utilization.
        let (free_after_swa, total_vram) = runtime.mem_get_info(device_id)?;
        let util = (config.gpu_memory_utilization as f64).clamp(0.10, 0.96);
        let target_used = (total_vram as f64 * util) as usize;
        let currently_used = total_vram.saturating_sub(free_after_swa);
        let headroom = target_used
            .saturating_sub(currently_used)
            .min(free_after_swa.saturating_sub(MUSE_MIN_KV_RESERVE_BYTES));
        let eff_max_model_len = if config.max_model_len > 0 {
            (config.max_model_len as usize).min(MUSE_MAX_POSITION_EMBEDDINGS)
        } else {
            MUSE_MAX_POSITION_EMBEDDINGS
        };
        let min_blocks = eff_max_model_len
            .div_ceil(MUSE_PAGE_SIZE)
            .clamp(16, 4096);
        let desired_blocks = if all_global_layers_block_bytes > 0 {
            (headroom / all_global_layers_block_bytes).max(16)
        } else {
            min_blocks
        };
        let allocated_kv_blocks = desired_blocks as u64;
        let per_layer_kv_bytes = (allocated_kv_blocks as usize) * one_layer_block_bytes;
        let mut global_kv = Vec::with_capacity(global_layer_count);
        for _ in 0..global_layer_count {
            let mut k_cache = runtime.alloc_device(per_layer_kv_bytes)?;
            let mut v_cache = runtime.alloc_device(per_layer_kv_bytes)?;
            k_cache.zero_async(&stream)?;
            v_cache.zero_async(&stream)?;
            global_kv.push(MuseGlobalKvLayer { k_cache, v_cache });
        }
        stream.synchronize()?;

        let kv_vram_bytes =
            swa_pool.owned_vram_bytes() + (global_layer_count * 2 * per_layer_kv_bytes) as u64;

        let max_blocks_per_seq = eff_max_model_len
            .div_ceil(MUSE_PAGE_SIZE)
            .clamp(64, allocated_kv_blocks.max(64) as usize);
        let graph_io = MuseDecodeGraphIO::allocate(
            &runtime,
            &shard,
            meta.hidden_size,
            max_blocks_per_seq,
            num_sms,
        )?;
        let eager_pins = MuseEagerPins::new(&runtime)?;

        let tp_sync = ctx
            .tp_sync
            .unwrap_or_else(|| TpSyncState::new(tp));
        let dflash2_capture_enabled = dflash2.is_some()
            || matches!(
                config.spec_mode,
                SpecMode::DFlash2 { .. } | SpecMode::DSpark { .. }
            );

        // L3 V5 SSD Prefix Cache is attached via `ModelForward::attach_shared_ssd_v5` (or
        // `attach_ssd_v5_from_kv_manager`) so all TP ranks share Sm75Engine's single
        // `(V5DiskPrefixStore, V5WriteCoordinator)` and unified `/metrics` (zero duplicate writers!).
        let ssd_v5: Option<MuseV5SsdHandle> = None;

        // Ephemeral ViT-G/14 on Rank 0 ONLY (default `SM75_VISION=ephemeral`: 0 GiB VRAM idle!).
        let vision_mode = if !config.vision_enabled {
            MuseVisionMode::Disabled
        } else {
            parse_muse_vision_mode_env()
        };
        let vision_max_images = config.max_images_per_prompt.clamp(1, MAX_VISION_IMAGES);
        let vision_holder = if rank == 0 && vision_mode.is_enabled() {
            Some(Mutex::new(MuseVisionHolder::new(
                model_dir.clone(),
                vision_mode,
                vision_max_images,
                Arc::clone(&runtime),
                Arc::clone(&aot),
                device_id,
            )))
        } else {
            None
        };

        tracing::info!(
            rank,
            device_id,
            tp,
            layers = meta.num_layers,
            swa_layers = swa_layer_count,
            global_layers = global_layer_count,
            q_local = shard.q_local,
            kv_local = shard.kv_local,
            kv_head_idx = shard.kv_head_idx,
            qkv_gate_n = shard.qkv_gate_dim_local,
            inter_local = shard.inter_local,
            vocab_local = shard.vocab_local,
            kv_dtype = ?kv_dtype,
            allocated_kv_blocks,
            weights_mib = weights_vram_bytes / (1024 * 1024),
            kv_mib = kv_vram_bytes / (1024 * 1024),
            has_pcie_switch = has_switch,
            prefill_ar_route = ?prefill_ar_route,
            host_pinned_ar_cap_elems = host_pinned_ar.as_ref().map_or(0, |s| s.cap_elems()),
            dflash2_active = dflash2.is_some(),
            dflash2_nvfp4 = dflash2.as_ref().is_some_and(|d| d.is_nvfp4_active()),
            vision_mode = vision_mode.as_str(),
            vision_max_images,
            pack_hit = pack_cache_status.hit,
            "loaded 52-layer Muse-Glimmer-1.5-30B-NVFP4 native SM75 GPU runner"
        );

        Ok(Self {
            config,
            geom,
            meta,
            shard,
            rank,
            tp,
            device_id,
            num_sms,
            pix_group_size,
            kv_dtype,
            active_copy: ctx
                .active_tier
                .map(|tier| crate::peer_kv::ActiveCopy::new(tier, &runtime, device_id))
                .transpose()?,
            peer_copy: ctx
                .peer_kv
                .map(|tier| crate::peer_kv::RankCopy::new(tier, &runtime, device_id))
                .transpose()?,
            runtime,
            aot,
            cublas: Arc::new(Mutex::new(cublas)),
            stream,
            arena,
            nccl_comm: ctx.nccl_comm,
            p2p_buffers: ctx.p2p_buffers,
            tp_sync,
            has_pcie_switch_full_mesh: has_switch,
            prefill_ar_route,
            host_pinned_ar,
            humming_locks,
            embed_tokens,
            unit_ones_fp16,
            layer0_input_norm_f16,
            final_norm_f16,
            lm_head_tp,
            layers,
            swa_pool,
            global_kv,
            swa_ring_cap,
            max_swa_slots,
            max_prefill_chunk_tokens,
            swa_ring_slots: ctx.swa_ring_slots,
            allocated_kv_blocks,
            weights_vram_bytes,
            kv_vram_bytes,
            graph_io,
            eager_pins,
            eager_dflash_aux,
            eager_dflash_aux_cap_tokens,
            last_dflash_aux_tokens: 0,
            dflash2_capture_enabled,
            dflash2,
            seq_seen_tokens: (0..max_swa_slots)
                .map(|_| MuseBoundedPenaltyTracker::new(MUSE_MAX_PENALTY_TOKENS))
                .collect(),
            slot_owner: vec![None; max_swa_slots],
            grammar_mask_hook: None,
            pack_cache_status,
            vision_holder,
            ssd_v5,
        })
    }
}
