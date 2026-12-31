//! `.sm75pack` v2 warm-cache metadata, V3 zero-churn keying, post-ready cancellable commit,
//! and hydration for `Muse-Glimmer-1.5-30B-NVFP4` (closing Drift D10).
//!
//! Uses `crate::common::pack_io::{PackLayoutFlags, PackQuantSummary, build_unified_pack_layout_flags,
//! compute_model_pack_abi_u32, finite_f32, pack_read_json_meta, pack_take_buf, pack_write_buf_f16,
//! pack_write_buf_f32, pack_write_json_meta}` gated strictly on `PACK_WEIGHT_LAYOUT_VERSION` (zero
//! `.so` binary byte-hashing), pinned pure-FP16 quant fields (`int8_sqnr_min_db = 0.0`), and
//! Qwen4's post-ready cancellable async commit lifecycle (`wait_for_engine_ready_or_local_cancel`).

use crate::common::pack_io::{
    build_unified_pack_layout_flags, compute_model_pack_abi_u32, finite_f32, pack_read_json_meta,
    pack_take_buf, pack_write_buf_f16, pack_write_buf_f32, pack_write_json_meta, PackLayoutFlags,
    PackQuantSummary,
};
use crate::common::weights::{upload_f32, Int8QuantSummary, Nvfp4LinearWeight};
use crate::models::muse::config::{MuseRuntimeMeta, MuseTpShardLayout, MUSE_PACK_META_ENTRY};
use crate::models::muse::weights::{MuseEmbedTable, MuseLayerWeights, MuseLinearWeight};
use sm75_aot_sys::Sm75AotLibrary;
use sm75_core::{PackCacheStatus, Result, Sm75Config, Sm75Error};
use sm75_cuda::{CudaRuntime, CudaStream, DeviceBuffer};
use sm75_loader::cache::{
    check_disk_space_for_tp, scaled_pack_required_bytes, PACK_WEIGHT_LAYOUT_VERSION,
};
use sm75_loader::model_pack::{
    acquire_pack_commit_slot_with_cancel, is_pack_commit_cancelled,
    register_owned_pack_commit_guard, wait_for_engine_ready_or_local_cancel, CapturedPackEntry,
};
use sm75_loader::{
    default_pack_pinned_ring, host_malloc_trim, pack_cache_disabled_from_env, AsyncPackWriter,
    LayerPrecision, LoadedGpuTensor, ModelPackBuilder, ModelPackHydrator, ModelPackKey,
    ModelPackSpec, Nvfp4PackedRecord, PackCacheMode, PackEntryMeta, PackTensorInput, SafeDType,
};
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

/// Rank-level structural metadata persisted inside `.sm75pack` v2 (`muse.pack.meta.json`)
/// so warm restarts hydrate pre-repacked NVFP4 weights in seconds with zero Safetensors parsing.
/// Every `f32` field uses `common::pack_io::finite_f32` so non-finite floats NEVER corrupt JSON.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize, PartialEq)]
pub struct MuseGlimmerPackMeta {
    pub num_layers: usize,
    pub swa_layer_count: usize,
    pub global_layer_count: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub vocab_size: usize,
    pub tp_size: usize,
    pub rank: usize,
    pub q_local: usize,
    pub kv_local: usize,
    pub kv_head_idx: usize,
    pub qkv_gate_dim_local: usize,
    pub inter_local: usize,
    pub vocab_offset: usize,
    pub vocab_local: usize,
    pub embed_is_nvfp4: bool,
    #[serde(with = "finite_f32")]
    pub embed_scale2: f32,
    #[serde(with = "finite_f32")]
    pub rms_norm_eps: f32,
    #[serde(with = "finite_f32")]
    pub post_norm_eps: f32,
    #[serde(with = "finite_f32")]
    pub qk_scale_factor: f32,
    #[serde(with = "finite_f32")]
    pub rope_theta: f32,
    #[serde(with = "finite_f32")]
    pub output_multiplier: f32,
    #[serde(with = "finite_f32")]
    pub final_logit_softcapping: f32,
    pub layer_is_global: Vec<bool>,
}

impl MuseGlimmerPackMeta {
    pub fn from_runtime(
        meta: &MuseRuntimeMeta,
        shard: &MuseTpShardLayout,
        embed_is_nvfp4: bool,
        embed_scale2: f32,
    ) -> Self {
        Self {
            num_layers: meta.num_layers,
            swa_layer_count: meta.swa_layer_count(),
            global_layer_count: meta.global_layer_count(),
            hidden_size: meta.hidden_size,
            intermediate_size: meta.intermediate_size,
            vocab_size: meta.vocab_size,
            tp_size: shard.tp,
            rank: shard.rank,
            q_local: shard.q_local,
            kv_local: shard.kv_local,
            kv_head_idx: shard.kv_head_idx,
            qkv_gate_dim_local: shard.qkv_gate_dim_local,
            inter_local: shard.inter_local,
            vocab_offset: shard.vocab_offset,
            vocab_local: shard.vocab_local,
            embed_is_nvfp4,
            embed_scale2: if embed_scale2.is_finite() {
                embed_scale2
            } else {
                1.0
            },
            rms_norm_eps: meta.rms_norm_eps,
            post_norm_eps: meta.post_norm_eps,
            qk_scale_factor: meta.qk_scale_factor,
            rope_theta: meta.rope_theta,
            output_multiplier: meta.output_multiplier,
            final_logit_softcapping: meta.final_logit_softcapping,
            layer_is_global: meta.layer_is_global.clone(),
        }
    }

    /// Return a finite-safe [`PackQuantSummary`] descriptor (Muse backbone weights are native
    /// ModelOpt NVFP4 with zero INT8-quantized projections, so `min_sqnr_db` stays finite `0.0`).
    #[inline]
    pub fn quant_summary(&self) -> PackQuantSummary {
        PackQuantSummary::from(&Int8QuantSummary::default())
    }
}

/// Construct unified [`PackLayoutFlags`] for `Muse-Glimmer-1.5-30B-NVFP4` gated strictly
/// on [`PACK_WEIGHT_LAYOUT_VERSION`] (zero `.so` / kernel ABI churn).
#[inline]
pub(crate) fn muse_pack_layout_flags() -> PackLayoutFlags {
    build_unified_pack_layout_flags(
        PACK_WEIGHT_LAYOUT_VERSION,
        false,
        false,
        false,
        false,
        false,
        0,
    )
}

/// Construct V3 `ModelPackSpec` carrying unified [`PackLayoutFlags`], strictly gated on
/// [`PACK_WEIGHT_LAYOUT_VERSION`] with ZERO `.so` binary byte-hashing and pinned pure-FP16
/// quant fields (`dense_quant = "fp16"`, `lm_head_quant = "fp16"`, `int8_sqnr_min_db = 0.0`).
pub(crate) fn build_muse_pack_spec(config: &Sm75Config, _aot: &Sm75AotLibrary) -> ModelPackSpec {
    let flags = muse_pack_layout_flags();
    let mut spec =
        ModelPackSpec::from_config(config, compute_model_pack_abi_u32(flags), false, false)
            .with_layout_flags(flags)
            .with_precision_mode(Some("fp16_quality".to_string()));
    // Muse-Glimmer is 100% native NVFP4/FP16; pin quant fields so changing `--dense-quant`,
    // `--lm-head-quant`, or `--int8-sqnr-min-db` never builds duplicate 15.5 GiB `.sm75pack` files.
    spec.dense_quant = "fp16".into();
    spec.lm_head_quant = "fp16".into();
    spec.int8_sqnr_min_db = 0.0;
    spec
}

fn muse_pack_write_linear(
    writer: &mut AsyncPackWriter,
    name: &str,
    w: &MuseLinearWeight,
) -> Result<()> {
    match w {
        MuseLinearWeight::Nvfp4(nv) => {
            let mut wb_buf = vec![0u8; nv.repacked.len()];
            nv.repacked.copy_to_host(&mut wb_buf)?;
            let mut sb_buf = vec![0u8; nv.scale.len()];
            nv.scale.copy_to_host(&mut sb_buf)?;
            let safe_s2 = if nv.scale2_host.is_finite() {
                nv.scale2_host
            } else {
                1.0
            };
            let s2_slice = [safe_s2];
            writer.write_nvfp4_bundle(
                name,
                &Nvfp4PackedRecord {
                    weight_repacked: &wb_buf,
                    weight_shape: vec![nv.shape_n, nv.shape_k],
                    scale_humming: &sb_buf,
                    scale_shape: vec![nv.shape_n, nv.shape_k / 16],
                    scale2: safe_s2,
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
            let mut wb_buf = vec![0u8; weight.len()];
            weight.copy_to_host(&mut wb_buf)?;
            writer.write_fp16_bytes_owned(name, vec![*shape_n, *shape_k], wb_buf)
        }
    }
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
        let s2_val = entry.scale2.filter(|v| v.is_finite()).unwrap_or(1.0);
        let repacked = pack_take_buf(tensors, &nv_w)?;
        let scale = pack_take_buf(tensors, &nv_s)?;
        let scale2 = if let Some(t2) = tensors.remove(&format!("{name}.weight_scale_2")) {
            t2.buffer
        } else {
            upload_f32(runtime, &[s2_val])?
        };
        return Ok(MuseLinearWeight::Nvfp4(Nvfp4LinearWeight {
            repacked,
            scale,
            scale2,
            scale2_host: s2_val,
            shape_n,
            shape_k,
        }));
    }
    let entry = hydrator
        .entry(name)
        .ok_or_else(|| Sm75Error::Loader(format!(".sm75pack missing entry '{name}'")))?;
    let shape_n = entry.shape.first().copied().unwrap_or(0);
    let shape_k = entry.shape.get(1).copied().unwrap_or(0);
    let weight = pack_take_buf(tensors, name)?;
    Ok(MuseLinearWeight::Fp16 {
        weight,
        shape_n,
        shape_k,
    })
}

pub(crate) struct MuseHydratedWeights {
    pub(crate) embed_tokens: MuseEmbedTable,
    pub(crate) layer0_input_norm_f16: DeviceBuffer,
    pub(crate) final_norm_f16: DeviceBuffer,
    pub(crate) lm_head_tp: MuseLinearWeight,
    pub(crate) layers: Vec<MuseLayerWeights>,
    pub(crate) status: PackCacheStatus,
}

pub(crate) fn try_hydrate_muse_from_pack(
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
            tracing::warn!(rank, error = %err, "failed to probe Muse-Glimmer .sm75pack; falling back to safetensors");
            return None;
        }
    };

    let pack_meta: MuseGlimmerPackMeta =
        match pack_read_json_meta(&hydrator, MUSE_PACK_META_ENTRY) {
            Ok(Some(m)) => m,
            Ok(None) => {
                tracing::warn!(rank, "Muse-Glimmer .sm75pack missing muse.pack.meta.json; rebuilding");
                return None;
            }
            Err(err) => {
                tracing::warn!(rank, error = %err, "Muse-Glimmer .sm75pack corrupt muse.pack.meta.json; rebuilding");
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
        tracing::warn!(
            rank,
            "Muse-Glimmer .sm75pack geometry mismatch against active rank/TP; rebuilding"
        );
        return None;
    }

    let mut pinned_ring = match default_pack_pinned_ring(runtime) {
        Ok(r) => r,
        Err(err) => {
            tracing::warn!(rank, error = %err, "failed to allocate PinnedRing for Muse .sm75pack; rebuilding");
            return None;
        }
    };
    let (mut tensors, stats, status) =
        match hydrator.stream_all_to_gpu(runtime, &mut pinned_ring, stream) {
            Ok(res) => res,
            Err(err) => {
                tracing::warn!(rank, error = %err, "failed to stream Muse .sm75pack to GPU; falling back");
                return None;
            }
        };
    let _ = tensors.remove(MUSE_PACK_META_ENTRY);

    let build_res = (|| -> Result<MuseHydratedWeights> {
        let embed_tokens = if pack_meta.embed_is_nvfp4 {
            let w_packed = pack_take_buf(&mut tensors, "embed_tokens.weight")?;
            let w_scale_fp8 = pack_take_buf(&mut tensors, "embed_tokens.weight_scale")?;
            MuseEmbedTable::Nvfp4 {
                w_packed,
                w_scale_fp8,
                w_scale2: pack_meta.embed_scale2,
            }
        } else {
            MuseEmbedTable::Fp16(pack_take_buf(&mut tensors, "embed_tokens")?)
        };
        let layer0_input_norm_f16 = pack_take_buf(&mut tensors, "layer0_input_norm_f16")?;
        let final_norm_f16 = pack_take_buf(&mut tensors, "final_norm_f16")?;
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
                input_layernorm_f32: pack_take_buf(
                    &mut tensors,
                    &format!("l{l}.input_layernorm_f32"),
                )?,
                post_attention_layernorm_f32: pack_take_buf(
                    &mut tensors,
                    &format!("l{l}.post_attention_layernorm_f32"),
                )?,
                pre_feedforward_layernorm_f32: pack_take_buf(
                    &mut tensors,
                    &format!("l{l}.pre_feedforward_layernorm_f32"),
                )?,
                post_feedforward_layernorm_f32: pack_take_buf(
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
            tracing::info!(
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
            tracing::warn!(rank, error = %err, "Muse-Glimmer .sm75pack incomplete; falling back to safetensors");
            None
        }
    }
}

fn write_muse_entries_to_disk(
    spec: &ModelPackSpec,
    key: &ModelPackKey,
    rank: u32,
    pack_cache_mode: &str,
    estimated_bytes: u64,
    entries: Vec<CapturedPackEntry>,
    local_cancel: &Arc<AtomicBool>,
) -> Result<u64> {
    let is_cancelled = || is_pack_commit_cancelled() || local_cancel.load(Ordering::Acquire);
    if is_cancelled() {
        return Err(Sm75Error::Loader(format!(
            "rank {rank} Muse-Glimmer .sm75pack commit cancelled"
        )));
    }
    if PackCacheMode::parse(Some(pack_cache_mode)).allows_read() {
        if let Ok(Some(_existing)) = ModelPackHydrator::try_open_for_spec(spec, key, rank) {
            tracing::info!(
                rank,
                fp = %key.short_hex(),
                "skipping redundant Muse-Glimmer .sm75pack commit (already committed by sibling DP island)"
            );
            return Ok(0);
        }
    }
    if rank == 0 {
        check_disk_space_for_tp(&spec.cache_dir, estimated_bytes, spec.topology.tp)?;
    }
    let preflight_bytes = if rank == 0 {
        scaled_pack_required_bytes(estimated_bytes, spec.topology.tp)
    } else {
        estimated_bytes
    };
    let Some(builder) = ModelPackBuilder::try_begin_for_spec(spec, key, rank, preflight_bytes)?
    else {
        tracing::info!(
            rank,
            "Muse-Glimmer .sm75pack lock held by peer process; skipping duplicate write"
        );
        return Ok(0);
    };
    let mut builder = builder.with_cancel_flag(Arc::clone(local_cancel));
    for entry in entries {
        if is_cancelled() {
            drop(builder);
            return Err(Sm75Error::Loader(format!(
                "rank {rank} Muse-Glimmer .sm75pack commit cancelled during write"
            )));
        }
        builder.write_raw_tensor(&PackTensorInput {
            name: entry.name,
            dtype: entry.dtype,
            shape: entry.shape,
            precision: entry.precision,
            repacked_for_sm75: entry.repacked_for_sm75,
            bs_is_humming_layout: entry.meta.bs_is_humming_layout,
            scale2: entry.meta.scale2,
            sqnr_fallback_flags: entry.meta.sqnr_fallback_flags,
            failed_experts: entry.meta.failed_experts,
            quant_kind: entry.meta.quant_kind,
            data: &entry.data,
        })?;
    }
    if is_cancelled() {
        drop(builder);
        return Err(Sm75Error::Loader(format!(
            "rank {rank} Muse-Glimmer .sm75pack commit cancelled before atomic commit"
        )));
    }
    let info = builder.commit()?;
    let fp_short = info.fingerprint_short();
    tracing::info!(
        rank,
        fp = %fp_short,
        entries = info.entries_written,
        pack_mib = info.file_bytes / (1024 * 1024),
        elapsed_ms = format_args!("{:.1}", info.elapsed_ms),
        path = %info.path.display(),
        "committed Muse-Glimmer-1.5-30B-NVFP4 .sm75pack v2 cache"
    );
    let _ = host_malloc_trim();
    Ok(info.file_bytes)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn try_write_muse_pack(
    spec: &ModelPackSpec,
    key: &ModelPackKey,
    rank: u32,
    pack_cache_mode: &str,
    async_commit: bool,
    pack_meta: &MuseGlimmerPackMeta,
    embed_tokens: &MuseEmbedTable,
    layer0_input_norm_f16: &DeviceBuffer,
    final_norm_f16: &DeviceBuffer,
    lm_head_tp: &MuseLinearWeight,
    layers: &[MuseLayerWeights],
    weights_vram_bytes: u64,
) -> Option<u64> {
    if pack_cache_disabled_from_env()
        || !PackCacheMode::from_env().allows_write()
        || !PackCacheMode::parse(Some(pack_cache_mode)).allows_write()
        || is_pack_commit_cancelled()
    {
        return None;
    }
    let estimated = weights_vram_bytes.saturating_add(64 * 1024 * 1024);
    if rank == 0 {
        if let Err(err) = check_disk_space_for_tp(&spec.cache_dir, estimated, spec.topology.tp) {
            tracing::warn!(rank, error = %err, "skipping Muse-Glimmer .sm75pack write (TP-scaled disk preflight)");
            return None;
        }
    }

    let collect_res = (|| -> Result<Vec<CapturedPackEntry>> {
        let mut writer = AsyncPackWriter::in_memory_collector(rank);
        pack_write_json_meta(&mut writer, MUSE_PACK_META_ENTRY, pack_meta)?;

        match embed_tokens {
            MuseEmbedTable::Nvfp4 {
                w_packed,
                w_scale_fp8,
                w_scale2,
            } => {
                let safe_s2 = if w_scale2.is_finite() { *w_scale2 } else { 1.0 };
                let mut wb_buf = vec![0u8; w_packed.len()];
                w_packed.copy_to_host(&mut wb_buf)?;
                writer.write_owned_tensor(
                    "embed_tokens.weight".to_string(),
                    SafeDType::U8,
                    vec![pack_meta.vocab_size, pack_meta.hidden_size / 2],
                    LayerPrecision::Nvfp4,
                    false,
                    PackEntryMeta {
                        bs_is_humming_layout: false,
                        scale2: Some(safe_s2),
                        sqnr_fallback_flags: 0,
                        failed_experts: Vec::new(),
                        quant_kind: "nvfp4_embed_packed".to_string(),
                    },
                    wb_buf,
                )?;
                let mut sb_buf = vec![0u8; w_scale_fp8.len()];
                w_scale_fp8.copy_to_host(&mut sb_buf)?;
                writer.write_owned_tensor(
                    "embed_tokens.weight_scale".to_string(),
                    SafeDType::F8E4M3,
                    vec![pack_meta.vocab_size, pack_meta.hidden_size / 16],
                    LayerPrecision::Nvfp4,
                    false,
                    PackEntryMeta {
                        bs_is_humming_layout: false,
                        scale2: Some(safe_s2),
                        sqnr_fallback_flags: 0,
                        failed_experts: Vec::new(),
                        quant_kind: "nvfp4_embed_scale".to_string(),
                    },
                    sb_buf,
                )?;
            }
            MuseEmbedTable::Fp16(buf) => {
                pack_write_buf_f16(&mut writer, "embed_tokens", buf)?;
            }
        }

        pack_write_buf_f16(&mut writer, "layer0_input_norm_f16", layer0_input_norm_f16)?;
        pack_write_buf_f16(&mut writer, "final_norm_f16", final_norm_f16)?;
        muse_pack_write_linear(&mut writer, "lm_head_tp", lm_head_tp)?;

        for lw in layers {
            let l = lw.layer_idx;
            pack_write_buf_f32(
                &mut writer,
                &format!("l{l}.input_layernorm_f32"),
                &lw.input_layernorm_f32,
            )?;
            pack_write_buf_f32(
                &mut writer,
                &format!("l{l}.post_attention_layernorm_f32"),
                &lw.post_attention_layernorm_f32,
            )?;
            pack_write_buf_f32(
                &mut writer,
                &format!("l{l}.pre_feedforward_layernorm_f32"),
                &lw.pre_feedforward_layernorm_f32,
            )?;
            pack_write_buf_f32(
                &mut writer,
                &format!("l{l}.post_feedforward_layernorm_f32"),
                &lw.post_feedforward_layernorm_f32,
            )?;
            muse_pack_write_linear(
                &mut writer,
                &format!("l{l}.attn.qkv_gate_proj"),
                &lw.qkv_gate_proj,
            )?;
            muse_pack_write_linear(&mut writer, &format!("l{l}.attn.o_proj"), &lw.o_proj)?;
            muse_pack_write_linear(
                &mut writer,
                &format!("l{l}.mlp.gate_up_proj"),
                &lw.gate_up_proj,
            )?;
            muse_pack_write_linear(&mut writer, &format!("l{l}.mlp.down_proj"), &lw.down_proj)?;
        }

        Ok(writer.into_captured_entries())
    })();

    let entries = match collect_res {
        Ok(e) => e,
        Err(err) => {
            tracing::warn!(rank, error = %err, "failed to stage Muse-Glimmer .sm75pack v2 entries; continuing");
            return None;
        }
    };
    let total_bytes: u64 = entries
        .iter()
        .fold(0u64, |acc, e| acc.saturating_add(e.data.len() as u64));

    if !async_commit {
        let local_cancel = Arc::new(AtomicBool::new(false));
        return match write_muse_entries_to_disk(
            spec,
            key,
            rank,
            pack_cache_mode,
            estimated.max(total_bytes),
            entries,
            &local_cancel,
        ) {
            Ok(bytes) => Some(bytes),
            Err(err) => {
                tracing::warn!(rank, error = %err, "synchronous Muse-Glimmer .sm75pack commit failed");
                None
            }
        };
    }

    let spec_bg = spec.clone();
    let key_bg = key.clone();
    let mode_bg = pack_cache_mode.to_string();
    let est_bg = estimated.max(total_bytes);
    let local_cancel = Arc::new(AtomicBool::new(false));
    let cancel_bg = Arc::clone(&local_cancel);
    let owned_guard = register_owned_pack_commit_guard();
    let spawn_res = std::thread::Builder::new()
        .name(format!("sm75-muse-pack-postready-r{rank}"))
        .spawn(move || {
            let _owned_guard = owned_guard;
            if !wait_for_engine_ready_or_local_cancel(&cancel_bg) {
                tracing::debug!(
                    rank,
                    "aborted deferred Muse-Glimmer .sm75pack commit before ready gate"
                );
                return;
            }
            let Some(_slot_guard) = acquire_pack_commit_slot_with_cancel(&cancel_bg) else {
                tracing::debug!(
                    rank,
                    "aborted deferred Muse-Glimmer .sm75pack commit while waiting for writer slot"
                );
                return;
            };
            if let Err(err) = write_muse_entries_to_disk(
                &spec_bg,
                &key_bg,
                rank,
                &mode_bg,
                est_bg,
                entries,
                &cancel_bg,
            ) {
                if is_pack_commit_cancelled() || cancel_bg.load(Ordering::Acquire) {
                    tracing::info!(
                        rank,
                        "aborted in-flight Muse-Glimmer .sm75pack commit cleanly on shutdown"
                    );
                } else {
                    tracing::warn!(
                        rank,
                        error = %err,
                        "background post-ready Muse-Glimmer .sm75pack commit failed"
                    );
                }
            }
        });
    match spawn_res {
        Ok(_handle) => {
            if rank == 0 {
                let qsum = pack_meta.quant_summary();
                tracing::info!(
                    rank,
                    async_commit = true,
                    deferred_mib = total_bytes / (1024 * 1024),
                    quantized_int8 = qsum.quantized_tensors,
                    "scheduled post-ready cancellable Muse-Glimmer-1.5-30B-NVFP4 .sm75pack v2 commit"
                );
            }
            Some(total_bytes)
        }
        Err(err) => {
            tracing::warn!(rank, error = %err, "failed to spawn post-ready Muse-Glimmer .sm75pack thread");
            None
        }
    }
}
