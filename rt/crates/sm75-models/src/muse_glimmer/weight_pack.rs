//! Rank-local Muse .sm75pack v2 binding. The runner lends the stream and
//! device context, receives owned buffers on a hit and lends weights for writes.
use super::{
    upload_f32, MuseEmbedTable, MuseGlimmerPackMeta, MuseLayerWeights, MuseLinearWeight,
    MuseRuntimeMeta, MuseTpShardLayout, MUSE_PACK_META_ENTRY,
};
use sm75_core::{PackCacheStatus, Result, Sm75Error};
use sm75_cuda::{CudaRuntime, CudaStream, DeviceBuffer, PinnedRing};
use sm75_loader::{
    pack_cache_disabled_from_env, LayerPrecision, LoadedGpuTensor, ModelPackBuilder,
    ModelPackHydrator, ModelPackKey, ModelPackSpec, Nvfp4PackedRecord, PackTensorInput, SafeDType,
};
use std::{collections::HashMap, sync::Arc};

fn muse_pack_write_buf_f16(
    builder: &mut ModelPackBuilder,
    name: &str,
    buf: &DeviceBuffer,
    scratch: &mut Vec<u8>,
) -> Result<()> {
    let nbytes = buf.len();
    scratch.resize(nbytes, 0);
    buf.copy_to_host(&mut scratch[..nbytes])?;
    builder.write_fp16_bytes(name, vec![nbytes / 2], &scratch[..nbytes])
}

fn muse_pack_write_buf_f32(
    builder: &mut ModelPackBuilder,
    name: &str,
    buf: &DeviceBuffer,
    scratch: &mut Vec<u8>,
) -> Result<()> {
    let nbytes = buf.len();
    scratch.resize(nbytes, 0);
    buf.copy_to_host(&mut scratch[..nbytes])?;
    builder.write_raw_tensor(&PackTensorInput {
        name: name.to_string(),
        dtype: SafeDType::F32,
        shape: vec![nbytes / 4],
        precision: LayerPrecision::Fp32,
        repacked_for_sm75: false,
        bs_is_humming_layout: false,
        scale2: None,
        sqnr_fallback_flags: 0,
        failed_experts: Vec::new(),
        quant_kind: "fp32".to_string(),
        data: &scratch[..nbytes],
    })
}

fn muse_pack_write_linear(
    builder: &mut ModelPackBuilder,
    name: &str,
    w: &MuseLinearWeight,
    scratch_a: &mut Vec<u8>,
    scratch_b: &mut Vec<u8>,
) -> Result<()> {
    match w {
        MuseLinearWeight::Nvfp4 {
            repacked,
            scale,
            scale2_host,
            shape_n,
            shape_k,
            ..
        } => {
            let wb = repacked.len();
            scratch_a.resize(wb, 0);
            repacked.copy_to_host(&mut scratch_a[..wb])?;
            let sb = scale.len();
            scratch_b.resize(sb, 0);
            scale.copy_to_host(&mut scratch_b[..sb])?;
            let s2_slice = [*scale2_host];
            builder.write_nvfp4_bundle(
                name,
                &Nvfp4PackedRecord {
                    weight_repacked: &scratch_a[..wb],
                    weight_shape: vec![*shape_n, *shape_k],
                    scale_humming: &scratch_b[..sb],
                    scale_shape: vec![*shape_n, *shape_k / 16],
                    scale2: *scale2_host,
                    scale2_vec: Some(&s2_slice),
                    weight_vec4: None,
                    vec4_shape: None,
                },
            )
        }
        MuseLinearWeight::Fp16 {
            weight,
            shape_n,
            shape_k,
        } => {
            let wb = weight.len();
            scratch_a.resize(wb, 0);
            weight.copy_to_host(&mut scratch_a[..wb])?;
            builder.write_fp16_bytes(name, vec![*shape_n, *shape_k], &scratch_a[..wb])
        }
    }
}

fn muse_pack_take_buf(
    tensors: &mut HashMap<String, LoadedGpuTensor>,
    name: &str,
) -> Result<DeviceBuffer> {
    tensors
        .remove(name)
        .map(|t| t.buffer)
        .ok_or_else(|| Sm75Error::Loader(format!(".sm75pack missing required tensor '{name}'")))
}

fn muse_pack_hydrate_linear(
    hydrator: &ModelPackHydrator,
    tensors: &mut HashMap<String, LoadedGpuTensor>,
    runtime: &Arc<CudaRuntime>,
    name: &str,
) -> Result<MuseLinearWeight> {
    let nv_w = format!("{name}.weight");
    let nv_s = format!("{name}.weight_scale");
    if hydrator.has_tensor(&nv_w) && hydrator.has_tensor(&nv_s) {
        let entry = hydrator
            .entry(&nv_w)
            .ok_or_else(|| Sm75Error::Loader(format!(".sm75pack missing entry '{nv_w}'")))?;
        let shape_n = entry.shape.first().copied().unwrap_or(0);
        let shape_k = entry.shape.get(1).copied().unwrap_or(0);
        let s2_val = entry.scale2.unwrap_or(1.0);
        let repacked = muse_pack_take_buf(tensors, &nv_w)?;
        let scale = muse_pack_take_buf(tensors, &nv_s)?;
        let scale2 = if let Some(t2) = tensors.remove(&format!("{name}.weight_scale_2")) {
            t2.buffer
        } else {
            upload_f32(runtime, &[s2_val])?
        };
        return Ok(MuseLinearWeight::Nvfp4 {
            repacked,
            scale,
            scale2,
            scale2_host: s2_val,
            shape_n,
            shape_k,
        });
    }
    let entry = hydrator
        .entry(name)
        .ok_or_else(|| Sm75Error::Loader(format!(".sm75pack missing entry '{name}'")))?;
    let shape_n = entry.shape.first().copied().unwrap_or(0);
    let shape_k = entry.shape.get(1).copied().unwrap_or(0);
    let weight = muse_pack_take_buf(tensors, name)?;
    Ok(MuseLinearWeight::Fp16 {
        weight,
        shape_n,
        shape_k,
    })
}

pub(super) struct MuseHydratedWeights {
    pub(super) embed_tokens: MuseEmbedTable,
    pub(super) layer0_input_norm_f16: DeviceBuffer,
    pub(super) final_norm_f16: DeviceBuffer,
    pub(super) lm_head_tp: MuseLinearWeight,
    pub(super) layers: Vec<MuseLayerWeights>,
    pub(super) status: PackCacheStatus,
}

pub(super) fn try_hydrate_muse_from_pack(
    spec: &ModelPackSpec,
    key: &ModelPackKey,
    rank: u32,
    meta: &MuseRuntimeMeta,
    shard: &MuseTpShardLayout,
    runtime: &Arc<CudaRuntime>,
    stream: &CudaStream,
) -> Option<MuseHydratedWeights> {
    let hydrator = match ModelPackHydrator::try_open_for_spec(spec, key, rank) {
        Ok(Some(h)) => h,
        Ok(None) => return None,
        Err(err) => {
            tracing::warn!(target: super::PACK_LOG_TARGET,rank, error = %err, "failed to probe Muse-Glimmer .sm75pack; falling back to safetensors");
            return None;
        }
    };

    let meta_bytes = match hydrator.read_tensor_to_vec(MUSE_PACK_META_ENTRY) {
        Ok(b) => b,
        Err(err) => {
            tracing::warn!(target: super::PACK_LOG_TARGET,rank, error = %err, "Muse-Glimmer .sm75pack missing muse.pack.meta.json; rebuilding");
            return None;
        }
    };
    let pack_meta: MuseGlimmerPackMeta = match serde_json::from_slice(&meta_bytes) {
        Ok(m) => m,
        Err(err) => {
            tracing::warn!(target: super::PACK_LOG_TARGET,rank, error = %err, "Muse-Glimmer .sm75pack corrupt muse.pack.meta.json; rebuilding");
            return None;
        }
    };
    if pack_meta.num_layers != meta.num_layers
        || pack_meta.tp_size != shard.tp
        || pack_meta.rank != shard.rank
        || pack_meta.vocab_local != shard.vocab_local
        || pack_meta.qkv_gate_dim_local != shard.qkv_gate_dim_local
        || pack_meta.inter_local != shard.inter_local
    {
        tracing::warn!(target: super::PACK_LOG_TARGET,
            rank,
            "Muse-Glimmer .sm75pack geometry mismatch against active rank/TP; rebuilding"
        );
        return None;
    }

    let mut pinned_ring = match PinnedRing::double_buffered(runtime, 16 * 1024 * 1024) {
        Ok(r) => r,
        Err(err) => {
            tracing::warn!(target: super::PACK_LOG_TARGET,rank, error = %err, "failed to allocate PinnedRing for Muse .sm75pack; rebuilding");
            return None;
        }
    };
    let (mut tensors, stats, status) = match hydrator.stream_all_to_gpu(
        runtime,
        &mut pinned_ring,
        stream,
    ) {
        Ok(res) => res,
        Err(err) => {
            tracing::warn!(target: super::PACK_LOG_TARGET,rank, error = %err, "failed to stream Muse .sm75pack to GPU; falling back");
            return None;
        }
    };
    let _ = tensors.remove(MUSE_PACK_META_ENTRY);

    let build_res = (|| -> Result<MuseHydratedWeights> {
        let embed_tokens = if pack_meta.embed_is_nvfp4 {
            let w_packed = muse_pack_take_buf(&mut tensors, "embed_tokens.weight")?;
            let w_scale_fp8 = muse_pack_take_buf(&mut tensors, "embed_tokens.weight_scale")?;
            MuseEmbedTable::Nvfp4 {
                w_packed,
                w_scale_fp8,
                w_scale2: pack_meta.embed_scale2,
            }
        } else {
            MuseEmbedTable::Fp16(muse_pack_take_buf(&mut tensors, "embed_tokens")?)
        };
        let layer0_input_norm_f16 = muse_pack_take_buf(&mut tensors, "layer0_input_norm_f16")?;
        let final_norm_f16 = muse_pack_take_buf(&mut tensors, "final_norm_f16")?;
        let lm_head_tp = muse_pack_hydrate_linear(&hydrator, &mut tensors, runtime, "lm_head_tp")?;

        let mut layers = Vec::with_capacity(meta.num_layers);
        let mut swa_idx = 0usize;
        let mut global_idx = 0usize;
        for l in 0..meta.num_layers {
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
            layers.push(MuseLayerWeights {
                layer_idx: l,
                is_global,
                pool_idx,
                input_layernorm_f32: muse_pack_take_buf(
                    &mut tensors,
                    &format!("l{l}.input_layernorm_f32"),
                )?,
                post_attention_layernorm_f32: muse_pack_take_buf(
                    &mut tensors,
                    &format!("l{l}.post_attention_layernorm_f32"),
                )?,
                pre_feedforward_layernorm_f32: muse_pack_take_buf(
                    &mut tensors,
                    &format!("l{l}.pre_feedforward_layernorm_f32"),
                )?,
                post_feedforward_layernorm_f32: muse_pack_take_buf(
                    &mut tensors,
                    &format!("l{l}.post_feedforward_layernorm_f32"),
                )?,
                qkv_gate_proj: muse_pack_hydrate_linear(
                    &hydrator,
                    &mut tensors,
                    runtime,
                    &format!("l{l}.attn.qkv_gate_proj"),
                )?,
                o_proj: muse_pack_hydrate_linear(
                    &hydrator,
                    &mut tensors,
                    runtime,
                    &format!("l{l}.attn.o_proj"),
                )?,
                gate_up_proj: muse_pack_hydrate_linear(
                    &hydrator,
                    &mut tensors,
                    runtime,
                    &format!("l{l}.mlp.gate_up_proj"),
                )?,
                down_proj: muse_pack_hydrate_linear(
                    &hydrator,
                    &mut tensors,
                    runtime,
                    &format!("l{l}.mlp.down_proj"),
                )?,
            });
        }
        Ok(MuseHydratedWeights {
            embed_tokens,
            layer0_input_norm_f16,
            final_norm_f16,
            lm_head_tp,
            layers,
            status,
        })
    })();

    match build_res {
        Ok(h) => {
            tracing::info!(target: super::PACK_LOG_TARGET,
                rank,
                fingerprint = %h.status.fingerprint_short,
                tensors = stats.tensors_loaded,
                mib = stats.bytes_transferred / (1024 * 1024),
                load_ms = format_args!("{:.1}", h.status.load_ms),
                "hydrated Muse-Glimmer-1.5-30B-NVFP4 from warm .sm75pack v2 cache"
            );
            Some(h)
        }
        Err(err) => {
            tracing::warn!(target: super::PACK_LOG_TARGET,rank, error = %err, "Muse-Glimmer .sm75pack incomplete; falling back to safetensors");
            None
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn try_write_muse_pack(
    spec: &ModelPackSpec,
    key: &ModelPackKey,
    rank: u32,
    pack_meta: &MuseGlimmerPackMeta,
    embed_tokens: &MuseEmbedTable,
    layer0_input_norm_f16: &DeviceBuffer,
    final_norm_f16: &DeviceBuffer,
    lm_head_tp: &MuseLinearWeight,
    layers: &[MuseLayerWeights],
    weights_vram_bytes: u64,
) -> Option<u64> {
    if pack_cache_disabled_from_env() {
        return None;
    }
    let estimated = weights_vram_bytes.saturating_add(64 * 1024 * 1024);
    let mut builder = match ModelPackBuilder::try_begin_for_spec(spec, key, rank, estimated) {
        Ok(Some(b)) => b,
        Ok(None) => {
            tracing::info!(target: super::PACK_LOG_TARGET,
                rank,
                "Muse-Glimmer .sm75pack lock held by peer process; skipping duplicate write"
            );
            return None;
        }
        Err(err) => {
            tracing::warn!(target: super::PACK_LOG_TARGET,rank, error = %err, "cannot start Muse-Glimmer .sm75pack write; continuing");
            return None;
        }
    };

    let write_res = (|| -> Result<u64> {
        let meta_json = serde_json::to_vec(pack_meta)?;
        builder.write_raw_tensor(&PackTensorInput {
            name: MUSE_PACK_META_ENTRY.to_string(),
            dtype: SafeDType::U8,
            shape: vec![meta_json.len()],
            precision: LayerPrecision::Fp32,
            repacked_for_sm75: false,
            bs_is_humming_layout: false,
            scale2: None,
            sqnr_fallback_flags: 0,
            failed_experts: Vec::new(),
            quant_kind: "muse_meta_json".to_string(),
            data: &meta_json,
        })?;

        let mut scratch_a = Vec::new();
        let mut scratch_b = Vec::new();

        match embed_tokens {
            MuseEmbedTable::Nvfp4 {
                w_packed,
                w_scale_fp8,
                w_scale2,
            } => {
                let wb = w_packed.len();
                scratch_a.resize(wb, 0);
                w_packed.copy_to_host(&mut scratch_a[..wb])?;
                builder.write_raw_tensor(&PackTensorInput {
                    name: "embed_tokens.weight".to_string(),
                    dtype: SafeDType::U8,
                    shape: vec![pack_meta.vocab_size, pack_meta.hidden_size / 2],
                    precision: LayerPrecision::Nvfp4,
                    repacked_for_sm75: false,
                    bs_is_humming_layout: false,
                    scale2: Some(*w_scale2),
                    sqnr_fallback_flags: 0,
                    failed_experts: Vec::new(),
                    quant_kind: "nvfp4_embed_packed".to_string(),
                    data: &scratch_a[..wb],
                })?;
                let sb = w_scale_fp8.len();
                scratch_b.resize(sb, 0);
                w_scale_fp8.copy_to_host(&mut scratch_b[..sb])?;
                builder.write_raw_tensor(&PackTensorInput {
                    name: "embed_tokens.weight_scale".to_string(),
                    dtype: SafeDType::F8E4M3,
                    shape: vec![pack_meta.vocab_size, pack_meta.hidden_size / 16],
                    precision: LayerPrecision::Nvfp4,
                    repacked_for_sm75: false,
                    bs_is_humming_layout: false,
                    scale2: Some(*w_scale2),
                    sqnr_fallback_flags: 0,
                    failed_experts: Vec::new(),
                    quant_kind: "nvfp4_embed_scale".to_string(),
                    data: &scratch_b[..sb],
                })?;
            }
            MuseEmbedTable::Fp16(buf) => {
                muse_pack_write_buf_f16(&mut builder, "embed_tokens", buf, &mut scratch_a)?;
            }
        }

        muse_pack_write_buf_f16(
            &mut builder,
            "layer0_input_norm_f16",
            layer0_input_norm_f16,
            &mut scratch_a,
        )?;
        muse_pack_write_buf_f16(
            &mut builder,
            "final_norm_f16",
            final_norm_f16,
            &mut scratch_a,
        )?;
        muse_pack_write_linear(
            &mut builder,
            "lm_head_tp",
            lm_head_tp,
            &mut scratch_a,
            &mut scratch_b,
        )?;

        for lw in layers {
            let l = lw.layer_idx;
            muse_pack_write_buf_f32(
                &mut builder,
                &format!("l{l}.input_layernorm_f32"),
                &lw.input_layernorm_f32,
                &mut scratch_a,
            )?;
            muse_pack_write_buf_f32(
                &mut builder,
                &format!("l{l}.post_attention_layernorm_f32"),
                &lw.post_attention_layernorm_f32,
                &mut scratch_a,
            )?;
            muse_pack_write_buf_f32(
                &mut builder,
                &format!("l{l}.pre_feedforward_layernorm_f32"),
                &lw.pre_feedforward_layernorm_f32,
                &mut scratch_a,
            )?;
            muse_pack_write_buf_f32(
                &mut builder,
                &format!("l{l}.post_feedforward_layernorm_f32"),
                &lw.post_feedforward_layernorm_f32,
                &mut scratch_a,
            )?;
            muse_pack_write_linear(
                &mut builder,
                &format!("l{l}.attn.qkv_gate_proj"),
                &lw.qkv_gate_proj,
                &mut scratch_a,
                &mut scratch_b,
            )?;
            muse_pack_write_linear(
                &mut builder,
                &format!("l{l}.attn.o_proj"),
                &lw.o_proj,
                &mut scratch_a,
                &mut scratch_b,
            )?;
            muse_pack_write_linear(
                &mut builder,
                &format!("l{l}.mlp.gate_up_proj"),
                &lw.gate_up_proj,
                &mut scratch_a,
                &mut scratch_b,
            )?;
            muse_pack_write_linear(
                &mut builder,
                &format!("l{l}.mlp.down_proj"),
                &lw.down_proj,
                &mut scratch_a,
                &mut scratch_b,
            )?;
        }

        let info = builder.commit()?;
        tracing::info!(target: super::PACK_LOG_TARGET,
            rank,
            path = %info.path.display(),
            entries = info.entries_written,
            mib = info.file_bytes / (1024 * 1024),
            elapsed_ms = format_args!("{:.1}", info.elapsed_ms),
            "persisted Muse-Glimmer-1.5-30B-NVFP4 .sm75pack v2 warm cache"
        );
        Ok(info.file_bytes)
    })();

    match write_res {
        Ok(bytes) => Some(bytes),
        Err(err) => {
            tracing::warn!(target: super::PACK_LOG_TARGET,rank, error = %err, "failed to write Muse-Glimmer .sm75pack v2; continuing");
            None
        }
    }
}
