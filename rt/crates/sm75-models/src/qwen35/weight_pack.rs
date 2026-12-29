//! Qwen3.8 rank-local .sm75pack v2 binding. The runner owns the device context and stream.
//! Hydration transfers owned buffers to the runner. Writing only borrows live weights.
use super::{
    Q38FullAttnLayerWeights, Q38GdnLayerWeights, Q38LayerWeights, Q38MixerWeights, Q38MlpWeights,
    Qwen38LinearWeight, Qwen38RuntimeMeta,
};
use crate::spec_dflash2::{
    humming_int8_prefers_stream_k, DenseLinearWeight, Int8FlatWeight, Int8QuantSummary,
};
use crate::spec_gpu::upload_f32;
use sm75_core::{PackCacheStatus, Result, Sm75Error};
use sm75_cuda::{CudaRuntime, CudaStream, DeviceBuffer, PinnedRing};
use sm75_loader::cache::{check_disk_space_for_tp, scaled_pack_required_bytes};
use sm75_loader::{
    LayerPrecision, LoadedGpuTensor, ModelPackBuilder, ModelPackHydrator, ModelPackSpec,
    Nvfp4PackedRecord, PackTensorInput, SafeDType, INT8_GROUP_SIZE,
};
use std::{
    collections::HashMap,
    sync::{atomic::AtomicBool, Arc},
};

/// Per-full-attention-layer metadata persisted inside `.sm75pack` v2 (`q38.pack.meta.json`).
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize, PartialEq)]
struct Q38FullAttnPackMeta {
    is_gated_q: bool,
    k_scale: f32,
    v_scale: f32,
}

/// Rank-level structural metadata persisted inside `.sm75pack` v2 (`q38.pack.meta.json`)
/// so warm `.sm75pack` hydration skips ALL 129 serial GPU repack syncs and Safetensors decoding.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize, PartialEq)]
struct Q38PackMeta {
    num_layers: usize,
    gdn_count: usize,
    attn_count: usize,
    any_gated_q: bool,
    any_plain_q: bool,
    full_attn_meta: Vec<Q38FullAttnPackMeta>,
    quantized_tensors: usize,
    w8a16_tensors: usize,
    fp16_fallback_tensors: usize,
}

fn q38_pack_write_buf_f16(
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

fn q38_pack_write_buf_f32(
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

fn q38_pack_write_linear(
    builder: &mut ModelPackBuilder,
    name: &str,
    w: &Qwen38LinearWeight,
    scratch_a: &mut Vec<u8>,
    scratch_b: &mut Vec<u8>,
) -> Result<()> {
    match w {
        Qwen38LinearWeight::Nvfp4 {
            repacked,
            scale,
            scale2,
            shape_n,
            shape_k,
        } => {
            let wb = repacked.len();
            scratch_a.resize(wb, 0);
            repacked.copy_to_host(&mut scratch_a[..wb])?;
            let sb = scale.len();
            scratch_b.resize(sb, 0);
            scale.copy_to_host(&mut scratch_b[..sb])?;
            let mut s2_raw = vec![0u8; scale2.len().max(4)];
            scale2.copy_to_host(&mut s2_raw[..scale2.len()])?;
            let s2_val = f32::from_le_bytes([s2_raw[0], s2_raw[1], s2_raw[2], s2_raw[3]]);
            let s2_slice = [s2_val];
            builder.write_nvfp4_bundle(
                name,
                &Nvfp4PackedRecord {
                    weight_repacked: &scratch_a[..wb],
                    weight_shape: vec![*shape_n, *shape_k],
                    scale_humming: &scratch_b[..sb],
                    scale_shape: vec![*shape_n, *shape_k / 16],
                    scale2: s2_val,
                    scale2_vec: Some(&s2_slice),
                    weight_vec4: None,
                    vec4_shape: None,
                },
            )
        }
        Qwen38LinearWeight::Dense(DenseLinearWeight::Fp16(buf)) => {
            q38_pack_write_buf_f16(builder, name, buf, scratch_a)
        }
        Qwen38LinearWeight::Dense(DenseLinearWeight::Int8W8A8(flat)) => {
            let qb = flat.n * flat.k;
            let q_len = flat.qweight_flat.len();
            scratch_a.resize(q_len, 0);
            flat.qweight_flat.copy_to_host(&mut scratch_a[..q_len])?;
            let sb = (flat.k / INT8_GROUP_SIZE) * flat.n * 4;
            let s_len = flat.w_scale.len();
            scratch_b.resize(s_len, 0);
            flat.w_scale.copy_to_host(&mut scratch_b[..s_len])?;
            let q_i8: &[i8] = bytemuck::cast_slice(&scratch_a[..qb]);
            let s_f32: &[f32] = bytemuck::cast_slice(&scratch_b[..sb]);
            builder.write_int8_raw(
                name,
                q_i8,
                s_f32,
                flat.n,
                flat.k,
                None,
                flat.bs_is_humming_layout,
                0,
                Vec::new(),
            )
        }
        Qwen38LinearWeight::Dense(DenseLinearWeight::Int8W8A16(flat)) => {
            let qb = flat.n * flat.k;
            let q_len = flat.qweight_flat.len();
            scratch_a.resize(q_len, 0);
            flat.qweight_flat.copy_to_host(&mut scratch_a[..q_len])?;
            let sb = (flat.k / INT8_GROUP_SIZE) * flat.n * 4;
            let s_len = flat.w_scale.len();
            scratch_b.resize(s_len, 0);
            flat.w_scale.copy_to_host(&mut scratch_b[..s_len])?;
            let q_i8: &[i8] = bytemuck::cast_slice(&scratch_a[..qb]);
            let s_f32: &[f32] = bytemuck::cast_slice(&scratch_b[..sb]);
            builder.write_int8_raw(
                name,
                q_i8,
                s_f32,
                flat.n,
                flat.k,
                None,
                flat.bs_is_humming_layout,
                1,
                Vec::new(),
            )
        }
    }
}

fn q38_pack_take_buf(
    tensors: &mut HashMap<String, LoadedGpuTensor>,
    name: &str,
) -> Result<DeviceBuffer> {
    tensors
        .remove(name)
        .map(|t| t.buffer)
        .ok_or_else(|| Sm75Error::Loader(format!(".sm75pack missing required tensor '{name}'")))
}

fn q38_pack_hydrate_linear(
    hydrator: &ModelPackHydrator,
    tensors: &mut HashMap<String, LoadedGpuTensor>,
    runtime: &Arc<CudaRuntime>,
    name: &str,
    has_humming_int8: bool,
) -> Result<Qwen38LinearWeight> {
    let nvfp4_w = format!("{name}.weight");
    let nvfp4_s = format!("{name}.weight_scale");
    if hydrator.has_tensor(&nvfp4_w) && hydrator.has_tensor(&nvfp4_s) {
        let entry = hydrator
            .entry(&nvfp4_w)
            .ok_or_else(|| Sm75Error::Loader(format!(".sm75pack missing entry '{nvfp4_w}'")))?;
        let shape_n = entry.shape.first().copied().unwrap_or(0);
        let shape_k = entry.shape.get(1).copied().unwrap_or(0);
        let s2_val = entry.scale2.unwrap_or(1.0);
        let repacked = q38_pack_take_buf(tensors, &nvfp4_w)?;
        let scale = q38_pack_take_buf(tensors, &nvfp4_s)?;
        let scale2_key = format!("{name}.weight_scale_2");
        let scale2 = if let Some(t2) = tensors.remove(&scale2_key) {
            t2.buffer
        } else {
            upload_f32(runtime, &[s2_val])?
        };
        return Ok(Qwen38LinearWeight::Nvfp4 {
            repacked,
            scale,
            scale2,
            shape_n,
            shape_k,
        });
    }

    let i8_q = format!("{name}.qweight_flat");
    let i8_s = format!("{name}.w_scale");
    if hydrator.has_tensor(&i8_q) && hydrator.has_tensor(&i8_s) {
        let entry = hydrator
            .entry(&i8_q)
            .ok_or_else(|| Sm75Error::Loader(format!(".sm75pack missing entry '{i8_q}'")))?;
        let k_packs = entry.shape.first().copied().unwrap_or(0);
        let n = entry.shape.get(1).copied().unwrap_or(0);
        let k = k_packs * 16;
        let bs_is_humming_layout = entry.bs_is_humming_layout;
        let is_w8a16 = (entry.sqnr_fallback_flags & 1) != 0;
        let qweight_flat = q38_pack_take_buf(tensors, &i8_q)?;
        let w_scale = q38_pack_take_buf(tensors, &i8_s)?;
        let flat = Arc::new(Int8FlatWeight {
            qweight_flat,
            w_scale,
            n,
            k,
            bs_is_humming_layout,
            humming_supported: AtomicBool::new(has_humming_int8),
            humming_sk_supported: AtomicBool::new(
                has_humming_int8 && humming_int8_prefers_stream_k(n, k),
            ),
            cublaslt_per_ch: None,
        });
        return Ok(Qwen38LinearWeight::Dense(if is_w8a16 {
            DenseLinearWeight::Int8W8A16(flat)
        } else {
            DenseLinearWeight::Int8W8A8(flat)
        }));
    }

    let fp16_buf = q38_pack_take_buf(tensors, name)?;
    Ok(Qwen38LinearWeight::Dense(DenseLinearWeight::Fp16(fp16_buf)))
}

pub(super) struct Q38HydratedWeights {
    pub(super) embed_tokens: DeviceBuffer,
    pub(super) final_norm: DeviceBuffer,
    pub(super) lm_head_tp: Qwen38LinearWeight,
    pub(super) layers: Vec<Q38LayerWeights>,
    pub(super) gdn_count: usize,
    pub(super) attn_count: usize,
    pub(super) any_gated_q: bool,
    pub(super) any_plain_q: bool,
    pub(super) quant_summary: Int8QuantSummary,
    pub(super) status: PackCacheStatus,
}

pub(super) fn try_hydrate_qwen38_from_pack(
    spec: &ModelPackSpec,
    key: &sm75_loader::ModelPackKey,
    rank: u32,
    meta: &Qwen38RuntimeMeta,
    runtime: &Arc<CudaRuntime>,
    stream: &CudaStream,
    has_humming_int8: bool,
) -> Option<Q38HydratedWeights> {
    let hydrator = match ModelPackHydrator::try_open_for_spec(spec, key, rank) {
        Ok(Some(h)) => h,
        Ok(None) => return None,
        Err(err) => {
            tracing::warn!(target: super::PACK_LOG_TARGET,rank, error = %err, "failed to probe Qwen3.8 .sm75pack; falling back to safetensors");
            return None;
        }
    };

    let meta_bytes = match hydrator.read_tensor_to_vec("q38.pack.meta.json") {
        Ok(b) => b,
        Err(err) => {
            tracing::warn!(target: super::PACK_LOG_TARGET,rank, error = %err, "Qwen3.8 .sm75pack missing q38.pack.meta.json; rebuilding");
            return None;
        }
    };
    let pack_meta: Q38PackMeta = match serde_json::from_slice(&meta_bytes) {
        Ok(m) => m,
        Err(err) => {
            tracing::warn!(target: super::PACK_LOG_TARGET,rank, error = %err, "Qwen3.8 .sm75pack corrupt q38.pack.meta.json; rebuilding");
            return None;
        }
    };
    if pack_meta.num_layers != meta.num_layers {
        return None;
    }

    let mut pinned_ring = match PinnedRing::double_buffered(runtime, 16 * 1024 * 1024) {
        Ok(r) => r,
        Err(err) => {
            tracing::warn!(target: super::PACK_LOG_TARGET,rank, error = %err, "failed to allocate PinnedRing for .sm75pack; rebuilding");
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
            tracing::warn!(target: super::PACK_LOG_TARGET,rank, error = %err, "failed to stream Qwen3.8 .sm75pack to GPU; falling back");
            return None;
        }
    };
    let _ = tensors.remove("q38.pack.meta.json");

    let build_res = (|| -> Result<Q38HydratedWeights> {
        let embed_tokens = q38_pack_take_buf(&mut tensors, "embed_tokens")?;
        let final_norm = q38_pack_take_buf(&mut tensors, "final_norm")?;
        let lm_head_tp = q38_pack_hydrate_linear(
            &hydrator,
            &mut tensors,
            runtime,
            "lm_head_tp",
            has_humming_int8,
        )?;

        let mut layers = Vec::with_capacity(meta.num_layers);
        let mut gdn_idx_c = 0usize;
        let mut attn_idx_c = 0usize;
        for l in 0..meta.num_layers {
            let input_layernorm =
                q38_pack_take_buf(&mut tensors, &format!("l{l}.input_layernorm"))?;
            let post_attention_layernorm =
                q38_pack_take_buf(&mut tensors, &format!("l{l}.post_attention_layernorm"))?;
            let mixer = if meta.is_full_attn(l) {
                let attn_idx = attn_idx_c;
                attn_idx_c += 1;
                let fm = pack_meta.full_attn_meta.get(attn_idx).ok_or_else(|| {
                    Sm75Error::Loader(format!(".sm75pack missing full_attn_meta[{attn_idx}]"))
                })?;
                let qkv_proj = q38_pack_hydrate_linear(
                    &hydrator,
                    &mut tensors,
                    runtime,
                    &format!("l{l}.attn.qkv_proj"),
                    has_humming_int8,
                )?;
                let o_proj = q38_pack_hydrate_linear(
                    &hydrator,
                    &mut tensors,
                    runtime,
                    &format!("l{l}.attn.o_proj"),
                    has_humming_int8,
                )?;
                let q_norm = q38_pack_take_buf(&mut tensors, &format!("l{l}.attn.q_norm"))?;
                let k_norm = q38_pack_take_buf(&mut tensors, &format!("l{l}.attn.k_norm"))?;
                Q38MixerWeights::FullAttn {
                    attn_idx,
                    w: Q38FullAttnLayerWeights {
                        qkv_proj,
                        o_proj,
                        q_norm,
                        k_norm,
                        is_gated_q: fm.is_gated_q,
                        k_scale: fm.k_scale,
                        v_scale: fm.v_scale,
                    },
                }
            } else {
                let gdn_idx = gdn_idx_c;
                gdn_idx_c += 1;
                let in_proj_qkvz = q38_pack_hydrate_linear(
                    &hydrator,
                    &mut tensors,
                    runtime,
                    &format!("l{l}.gdn.in_proj_qkvz"),
                    has_humming_int8,
                )?;
                let in_proj_ab = q38_pack_take_buf(&mut tensors, &format!("l{l}.gdn.in_proj_ab"))?;
                let conv1d = q38_pack_take_buf(&mut tensors, &format!("l{l}.gdn.conv1d"))?;
                let a_log = q38_pack_take_buf(&mut tensors, &format!("l{l}.gdn.a_log"))?;
                let dt_bias = q38_pack_take_buf(&mut tensors, &format!("l{l}.gdn.dt_bias"))?;
                let norm_w = q38_pack_take_buf(&mut tensors, &format!("l{l}.gdn.norm_w"))?;
                let out_proj = q38_pack_hydrate_linear(
                    &hydrator,
                    &mut tensors,
                    runtime,
                    &format!("l{l}.gdn.out_proj"),
                    has_humming_int8,
                )?;
                Q38MixerWeights::Gdn {
                    gdn_idx,
                    w: Q38GdnLayerWeights {
                        in_proj_qkvz,
                        in_proj_ab,
                        conv1d,
                        a_log,
                        dt_bias,
                        norm_w,
                        out_proj,
                    },
                }
            };
            let gate_up_proj = q38_pack_hydrate_linear(
                &hydrator,
                &mut tensors,
                runtime,
                &format!("l{l}.mlp.gate_up_proj"),
                has_humming_int8,
            )?;
            let down_proj = q38_pack_hydrate_linear(
                &hydrator,
                &mut tensors,
                runtime,
                &format!("l{l}.mlp.down_proj"),
                has_humming_int8,
            )?;
            layers.push(Q38LayerWeights {
                input_layernorm,
                mixer,
                post_attention_layernorm,
                mlp: Q38MlpWeights {
                    gate_up_proj,
                    down_proj,
                },
            });
        }

        let mut quant_summary = Int8QuantSummary::default();
        quant_summary.quantized_tensors = pack_meta.quantized_tensors;
        quant_summary.w8a16_tensors = pack_meta.w8a16_tensors;
        quant_summary.fp16_fallback_tensors = pack_meta.fp16_fallback_tensors;

        tracing::info!(target: super::PACK_LOG_TARGET,
            rank,
            fp = %status.fingerprint_short,
            tensors = stats.tensors_loaded,
            mib = stats.bytes_transferred / (1024 * 1024),
            load_ms = format_args!("{:.1}", status.load_ms),
            "hydrated Qwen3.8-27B pre-repacked weights directly from .sm75pack (0 GPU repack syncs)"
        );
        Ok(Q38HydratedWeights {
            embed_tokens,
            final_norm,
            lm_head_tp,
            layers,
            gdn_count: gdn_idx_c,
            attn_count: attn_idx_c,
            any_gated_q: pack_meta.any_gated_q,
            any_plain_q: pack_meta.any_plain_q,
            quant_summary,
            status,
        })
    })();

    match build_res {
        Ok(h) => Some(h),
        Err(err) => {
            tracing::warn!(target: super::PACK_LOG_TARGET,rank, error = %err, "incomplete Qwen3.8 .sm75pack hydration; falling back to safetensors");
            None
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn try_write_qwen38_pack(
    spec: &ModelPackSpec,
    key: &sm75_loader::ModelPackKey,
    rank: u32,
    embed_tokens: &DeviceBuffer,
    final_norm: &DeviceBuffer,
    lm_head_tp: &Qwen38LinearWeight,
    layers: &[Q38LayerWeights],
    gdn_count: usize,
    attn_count: usize,
    any_gated_q: bool,
    any_plain_q: bool,
    quant_summary: &Int8QuantSummary,
) -> u64 {
    let est_bytes: u64 = (embed_tokens.len() + final_norm.len()) as u64
        + lm_head_tp.vram_bytes()
        + layers
            .iter()
            .map(|l| {
                let mb = match &l.mixer {
                    Q38MixerWeights::Gdn { w, .. } => {
                        w.in_proj_qkvz.vram_bytes()
                            + w.out_proj.vram_bytes()
                            + (w.in_proj_ab.len()
                                + w.conv1d.len()
                                + w.a_log.len()
                                + w.dt_bias.len()
                                + w.norm_w.len()) as u64
                    }
                    Q38MixerWeights::FullAttn { w, .. } => {
                        w.qkv_proj.vram_bytes()
                            + w.o_proj.vram_bytes()
                            + (w.q_norm.len() + w.k_norm.len()) as u64
                    }
                };
                (l.input_layernorm.len() + l.post_attention_layernorm.len()) as u64
                    + mb
                    + l.mlp.gate_up_proj.vram_bytes()
                    + l.mlp.down_proj.vram_bytes()
            })
            .sum::<u64>();

    if rank == 0 {
        if let Err(err) = check_disk_space_for_tp(&spec.cache_dir, est_bytes, spec.topology.tp) {
            tracing::warn!(target: super::PACK_LOG_TARGET,rank, error = %err, "skipping Qwen3.8 .sm75pack write (TP-scaled disk preflight)");
            return 0;
        }
    }
    let preflight_bytes = if rank == 0 {
        scaled_pack_required_bytes(est_bytes, spec.topology.tp)
    } else {
        est_bytes
    };
    let mut builder = match ModelPackBuilder::try_begin_for_spec(spec, key, rank, preflight_bytes) {
        Ok(Some(b)) => b,
        Ok(None) => return 0,
        Err(err) => {
            tracing::warn!(target: super::PACK_LOG_TARGET,rank, error = %err, "skipping Qwen3.8 .sm75pack write");
            return 0;
        }
    };

    let write_res = (|| -> Result<u64> {
        let mut full_attn_meta = Vec::with_capacity(attn_count);
        for layer in layers {
            if let Q38MixerWeights::FullAttn { w, .. } = &layer.mixer {
                full_attn_meta.push(Q38FullAttnPackMeta {
                    is_gated_q: w.is_gated_q,
                    k_scale: w.k_scale,
                    v_scale: w.v_scale,
                });
            }
        }
        let pack_meta = Q38PackMeta {
            num_layers: layers.len(),
            gdn_count,
            attn_count,
            any_gated_q,
            any_plain_q,
            full_attn_meta,
            quantized_tensors: quant_summary.quantized_tensors,
            w8a16_tensors: quant_summary.w8a16_tensors,
            fp16_fallback_tensors: quant_summary.fp16_fallback_tensors,
        };
        let meta_json = serde_json::to_vec(&pack_meta)
            .map_err(|e| Sm75Error::Loader(format!("serialize q38.pack.meta.json failed: {e}")))?;
        builder.write_raw_tensor(&PackTensorInput {
            name: "q38.pack.meta.json".to_string(),
            dtype: SafeDType::U8,
            shape: vec![meta_json.len()],
            precision: LayerPrecision::Fp32,
            repacked_for_sm75: false,
            bs_is_humming_layout: false,
            scale2: None,
            sqnr_fallback_flags: 0,
            failed_experts: Vec::new(),
            quant_kind: "q38_meta_json".to_string(),
            data: &meta_json,
        })?;

        let mut scratch_a = Vec::new();
        let mut scratch_b = Vec::new();
        q38_pack_write_buf_f16(&mut builder, "embed_tokens", embed_tokens, &mut scratch_a)?;
        q38_pack_write_buf_f16(&mut builder, "final_norm", final_norm, &mut scratch_a)?;
        q38_pack_write_linear(
            &mut builder,
            "lm_head_tp",
            lm_head_tp,
            &mut scratch_a,
            &mut scratch_b,
        )?;

        for (l, layer) in layers.iter().enumerate() {
            q38_pack_write_buf_f16(
                &mut builder,
                &format!("l{l}.input_layernorm"),
                &layer.input_layernorm,
                &mut scratch_a,
            )?;
            q38_pack_write_buf_f16(
                &mut builder,
                &format!("l{l}.post_attention_layernorm"),
                &layer.post_attention_layernorm,
                &mut scratch_a,
            )?;
            match &layer.mixer {
                Q38MixerWeights::FullAttn { w, .. } => {
                    q38_pack_write_linear(
                        &mut builder,
                        &format!("l{l}.attn.qkv_proj"),
                        &w.qkv_proj,
                        &mut scratch_a,
                        &mut scratch_b,
                    )?;
                    q38_pack_write_linear(
                        &mut builder,
                        &format!("l{l}.attn.o_proj"),
                        &w.o_proj,
                        &mut scratch_a,
                        &mut scratch_b,
                    )?;
                    q38_pack_write_buf_f16(
                        &mut builder,
                        &format!("l{l}.attn.q_norm"),
                        &w.q_norm,
                        &mut scratch_a,
                    )?;
                    q38_pack_write_buf_f16(
                        &mut builder,
                        &format!("l{l}.attn.k_norm"),
                        &w.k_norm,
                        &mut scratch_a,
                    )?;
                }
                Q38MixerWeights::Gdn { w, .. } => {
                    q38_pack_write_linear(
                        &mut builder,
                        &format!("l{l}.gdn.in_proj_qkvz"),
                        &w.in_proj_qkvz,
                        &mut scratch_a,
                        &mut scratch_b,
                    )?;
                    q38_pack_write_buf_f16(
                        &mut builder,
                        &format!("l{l}.gdn.in_proj_ab"),
                        &w.in_proj_ab,
                        &mut scratch_a,
                    )?;
                    q38_pack_write_buf_f16(
                        &mut builder,
                        &format!("l{l}.gdn.conv1d"),
                        &w.conv1d,
                        &mut scratch_a,
                    )?;
                    q38_pack_write_buf_f32(
                        &mut builder,
                        &format!("l{l}.gdn.a_log"),
                        &w.a_log,
                        &mut scratch_a,
                    )?;
                    q38_pack_write_buf_f32(
                        &mut builder,
                        &format!("l{l}.gdn.dt_bias"),
                        &w.dt_bias,
                        &mut scratch_a,
                    )?;
                    q38_pack_write_buf_f16(
                        &mut builder,
                        &format!("l{l}.gdn.norm_w"),
                        &w.norm_w,
                        &mut scratch_a,
                    )?;
                    q38_pack_write_linear(
                        &mut builder,
                        &format!("l{l}.gdn.out_proj"),
                        &w.out_proj,
                        &mut scratch_a,
                        &mut scratch_b,
                    )?;
                }
            }
            q38_pack_write_linear(
                &mut builder,
                &format!("l{l}.mlp.gate_up_proj"),
                &layer.mlp.gate_up_proj,
                &mut scratch_a,
                &mut scratch_b,
            )?;
            q38_pack_write_linear(
                &mut builder,
                &format!("l{l}.mlp.down_proj"),
                &layer.mlp.down_proj,
                &mut scratch_a,
                &mut scratch_b,
            )?;
        }

        let info = builder.commit()?;
        tracing::info!(target: super::PACK_LOG_TARGET,
            rank,
            path = %info.path.display(),
            entries = info.entries_written,
            mib = info.payload_bytes / (1024 * 1024),
            "persisted Qwen3.8-27B pre-repacked rank .sm75pack cache"
        );
        Ok(info.payload_bytes)
    })();

    match write_res {
        Ok(bytes) => bytes,
        Err(err) => {
            tracing::warn!(target: super::PACK_LOG_TARGET,rank, error = %err, "best-effort Qwen3.8 .sm75pack write failed");
            0
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn q38_pack_v2_metadata_wire_format() {
        let meta = Q38PackMeta {
            num_layers: 64,
            gdn_count: 48,
            attn_count: 16,
            any_gated_q: true,
            any_plain_q: false,
            full_attn_meta: vec![Q38FullAttnPackMeta {
                is_gated_q: true,
                k_scale: 1.0,
                v_scale: 1.0,
            }],
            quantized_tensors: 120,
            w8a16_tensors: 1,
            fp16_fallback_tensors: 0,
        };
        let encoded = serde_json::to_vec(&meta).unwrap();
        let decoded: Q38PackMeta = serde_json::from_slice(&encoded).unwrap();
        assert_eq!(decoded, meta);
        assert_eq!(encoded, br#"{"num_layers":64,"gdn_count":48,"attn_count":16,"any_gated_q":true,"any_plain_q":false,"full_attn_meta":[{"is_gated_q":true,"k_scale":1.0,"v_scale":1.0}],"quantized_tensors":120,"w8a16_tensors":1,"fp16_fallback_tensors":0}"#);
    }
}
