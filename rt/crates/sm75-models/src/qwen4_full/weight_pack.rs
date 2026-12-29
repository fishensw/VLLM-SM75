//! Qwen4 rank-local `.sm75pack` v2 metadata, hydration, and writing.
//! The runner owns the device context and stream; hydration transfers owned buffers
//! back to the runner and writing borrows live weights.

use super::{
    upload_f16, upload_f32, AttentionBlockWeights, GdnInProjWeights, GdnLayerWeights,
    HcBlockWeights, HcWeightRepr, LayerWeights, LmHeadQpn4Shadow, MoeLayerWeights,
    MoeRoutedExperts, NativeFp8DenseWeight, PleLayerWeights, QsaIndexerWeights,
    QsaLayerWeights, QsaQkvWeights, QWEN4_HIDDEN_SIZE,
};
use crate::spec_dflash2::{
    CublasLtInt8PerChannel, DenseLinearWeight, Int8FlatWeight, Int8QuantSummary,
    CUBLASLT_INT8_PER_CH_SQNR_MIN_DB,
};
use sm75_core::{PackCacheStatus, Result, Sm75Config, Sm75Error};
use sm75_cuda::{CudaRuntime, CudaStream, DeviceBuffer, PinnedRing};
use sm75_loader::cache::{check_disk_space_for_tp, scaled_pack_required_bytes};
use sm75_loader::model_pack::{
    pack_cache_disabled_from_env, ModelPackBuilder, ModelPackHydrator, ModelPackSpec,
    Nvfp4PackedRecord,
};
use sm75_loader::{LayerPrecision, PackTensorInput, SafeDType, INT8_GROUP_SIZE};
use std::collections::HashMap;
use std::path::Path;
use std::sync::atomic::AtomicBool;
use std::sync::Arc;

pub(super) const QWEN4_PACK_META_ENTRY: &str = "__qwen4_pack_meta__.json";
pub(super) const QWEN4_PACK_SCHEMA_VERSION: u32 = 1;

#[derive(serde::Serialize, serde::Deserialize)]
pub(super) enum Qwen4DensePackKind {
    Fp16,
    W8A8 {
        n: usize,
        k: usize,
        bs_is_humming: bool,
        #[serde(default)]
        has_cublaslt_pc: bool,
    },
    W8A16 {
        n: usize,
        k: usize,
        bs_is_humming: bool,
    },
}

#[derive(serde::Serialize, serde::Deserialize)]
pub(super) struct Qwen4PackQsaMeta {
    qkv_kind: String, // "fused_fp16" | "fused_int8" | "split"
    has_idx_qk_fp16: bool,
    has_indexer: bool,
    has_q_ln: bool,
    has_k_ln: bool,
    idx_heads: usize,
    idx_dim: usize,
    k_scale: f32,
    v_scale: f32,
}

#[derive(serde::Serialize, serde::Deserialize)]
pub(super) struct Qwen4PackMoeMeta {
    is_nvfp4: bool,
    has_vec4: bool,
    shared_inter_local: usize,
    w13_bs_humming: bool,
    w2_bs_humming: bool,
    has_w2_i8: bool,
    has_w2_fp16_only: bool,
    fallback_w13_ids: Vec<usize>,
    fallback_w2_ids: Vec<usize>,
}

#[derive(serde::Serialize, serde::Deserialize)]
pub(super) struct Qwen4PackQuantSummary {
    quantized_tensors: usize,
    w8a16_tensors: usize,
    fp16_fallback_tensors: usize,
    sqnr_count: usize,
    sqnr_sum_db: f64,
    min_sqnr_db: f32,
    saved_vram_bytes: u64,
}

#[derive(serde::Serialize, serde::Deserialize)]
pub(super) struct Qwen4PackManifestMeta {
    schema_version: u32,
    is_qwen4_fp8: bool,
    vocab_size: usize,
    vocab_offset: usize,
    vocab_end: usize,
    num_layers: usize,
    ple_layer_idx: usize,
    has_ple: bool,
    has_lm_head_qpn4: bool,
    has_skinny_vec4: bool,
    final_hc_is_split: bool,
    layer_hc_split: Vec<(bool, bool)>,
    layer_is_gdn: Vec<bool>,
    gdn_in_proj_kind: Vec<String>,
    qsa_meta: Vec<Qwen4PackQsaMeta>,
    moe_meta: Vec<Qwen4PackMoeMeta>,
    dense_kinds: HashMap<String, Qwen4DensePackKind>,
    quant_summary: Qwen4PackQuantSummary,
}

pub(super) struct HydratedQwen4Weights {
    pub(super) vocab_size: usize,
    pub(super) vocab_offset: usize,
    pub(super) vocab_end: usize,
    pub(super) vocab_local: usize,
    pub(super) embed_tokens: DeviceBuffer,
    pub(super) lm_head_tp: DenseLinearWeight,
    pub(super) lm_head_qpn4: Option<LmHeadQpn4Shadow>,
    pub(super) final_hc_mixer: HcBlockWeights,
    pub(super) ple_weights: Option<PleLayerWeights>,
    pub(super) layers: Vec<LayerWeights>,
    pub(super) gdn_count: usize,
    pub(super) qsa_count: usize,
    pub(super) quant_summary: Int8QuantSummary,
    pub(super) pack_status: PackCacheStatus,
}

fn pack_write_dev_buf(
    builder: &mut ModelPackBuilder,
    stage: &mut Vec<u8>,
    name: &str,
    buf: &DeviceBuffer,
    dtype: SafeDType,
    precision: LayerPrecision,
    repacked_for_sm75: bool,
    quant_kind: &str,
) -> Result<()> {
    let nbytes = buf.len();
    if stage.len() < nbytes {
        stage.resize(nbytes, 0);
    }
    buf.copy_to_host(&mut stage[..nbytes])?;
    let elem_b = dtype.element_bytes().max(1);
    builder.write_raw_tensor(&PackTensorInput {
        name: name.to_string(),
        dtype,
        shape: vec![nbytes / elem_b],
        precision,
        repacked_for_sm75,
        bs_is_humming_layout: false,
        scale2: None,
        sqnr_fallback_flags: 0,
        failed_experts: Vec::new(),
        quant_kind: quant_kind.to_string(),
        data: &stage[..nbytes],
    })
}

fn pack_write_dense_weight(
    builder: &mut ModelPackBuilder,
    stage: &mut Vec<u8>,
    dense_kinds: &mut HashMap<String, Qwen4DensePackKind>,
    key: &str,
    w: &DenseLinearWeight,
) -> Result<()> {
    match w {
        DenseLinearWeight::Fp16(buf) => {
            dense_kinds.insert(key.to_string(), Qwen4DensePackKind::Fp16);
            pack_write_dev_buf(
                builder,
                stage,
                key,
                buf,
                SafeDType::F16,
                LayerPrecision::Fp16,
                false,
                "fp16",
            )
        }
        DenseLinearWeight::Int8W8A8(flat) => {
            let has_pc = flat.cublaslt_per_ch.is_some();
            dense_kinds.insert(
                key.to_string(),
                Qwen4DensePackKind::W8A8 {
                    n: flat.n,
                    k: flat.k,
                    bs_is_humming: flat.bs_is_humming_layout,
                    has_cublaslt_pc: has_pc,
                },
            );
            let qlen = flat.qweight_flat.len();
            let slen = flat.w_scale.len();
            let mut qbuf = vec![0u8; qlen];
            let mut sbuf = vec![0u8; slen];
            flat.qweight_flat.copy_to_host(&mut qbuf)?;
            flat.w_scale.copy_to_host(&mut sbuf)?;
            builder.write_int8_raw(
                key,
                bytemuck::cast_slice(&qbuf),
                bytemuck::cast_slice(&sbuf),
                flat.n,
                flat.k,
                None,
                flat.bs_is_humming_layout,
                0,
                Vec::new(),
            )?;
            if let Some(ref pc) = flat.cublaslt_per_ch {
                pack_write_dev_buf(
                    builder,
                    stage,
                    &format!("{key}.cublaslt_q"),
                    &pc.qweight_rowmajor,
                    SafeDType::U8,
                    LayerPrecision::Fp16,
                    false,
                    "int8_pc_rm",
                )?;
                pack_write_dev_buf(
                    builder,
                    stage,
                    &format!("{key}.cublaslt_s"),
                    &pc.w_scale_ch,
                    SafeDType::F32,
                    LayerPrecision::Fp16,
                    false,
                    "int8_pc_s",
                )?;
            }
            Ok(())
        }
        DenseLinearWeight::Int8W8A16(flat) => {
            dense_kinds.insert(
                key.to_string(),
                Qwen4DensePackKind::W8A16 {
                    n: flat.n,
                    k: flat.k,
                    bs_is_humming: flat.bs_is_humming_layout,
                },
            );
            let qlen = flat.qweight_flat.len();
            let slen = flat.w_scale.len();
            let mut qbuf = vec![0u8; qlen];
            let mut sbuf = vec![0u8; slen];
            flat.qweight_flat.copy_to_host(&mut qbuf)?;
            flat.w_scale.copy_to_host(&mut sbuf)?;
            builder.write_int8_raw(
                key,
                bytemuck::cast_slice(&qbuf),
                bytemuck::cast_slice(&sbuf),
                flat.n,
                flat.k,
                None,
                flat.bs_is_humming_layout,
                0,
                Vec::new(),
            )
        }
    }
}

fn pack_take_buf(
    map: &mut HashMap<String, sm75_loader::LoadedGpuTensor>,
    key: &str,
) -> Result<DeviceBuffer> {
    map.remove(key)
        .map(|t| t.buffer)
        .ok_or_else(|| Sm75Error::Loader(format!(".sm75pack missing required GPU tensor '{key}'")))
}

fn pack_take_dense_weight(
    map: &mut HashMap<String, sm75_loader::LoadedGpuTensor>,
    dense_kinds: &HashMap<String, Qwen4DensePackKind>,
    key: &str,
    has_humming_int8: bool,
) -> Result<DenseLinearWeight> {
    let kind = dense_kinds
        .get(key)
        .ok_or_else(|| Sm75Error::Loader(format!(".sm75pack missing dense_kind for '{key}'")))?;
    match kind {
        Qwen4DensePackKind::Fp16 => Ok(DenseLinearWeight::Fp16(pack_take_buf(map, key)?)),
        Qwen4DensePackKind::W8A8 {
            n,
            k,
            bs_is_humming,
            has_cublaslt_pc,
        } => {
            let qweight_flat = pack_take_buf(map, &format!("{key}.qweight_flat"))?;
            let w_scale = pack_take_buf(map, &format!("{key}.w_scale"))?;
            let cublaslt_per_ch = if *has_cublaslt_pc {
                let qweight_rowmajor = pack_take_buf(map, &format!("{key}.cublaslt_q"))?;
                let w_scale_ch = pack_take_buf(map, &format!("{key}.cublaslt_s"))?;
                Some(CublasLtInt8PerChannel {
                    qweight_rowmajor,
                    w_scale_ch,
                    sqnr_db: CUBLASLT_INT8_PER_CH_SQNR_MIN_DB,
                })
            } else {
                None
            };
            Ok(DenseLinearWeight::Int8W8A8(Arc::new(Int8FlatWeight {
                qweight_flat,
                w_scale,
                n: *n,
                k: *k,
                bs_is_humming_layout: *bs_is_humming,
                humming_supported: AtomicBool::new(has_humming_int8 && *bs_is_humming),
                humming_sk_supported: AtomicBool::new(
                    has_humming_int8 && *bs_is_humming && *n <= 512 && *k >= 2048,
                ),
                cublaslt_per_ch,
            })))
        }
        Qwen4DensePackKind::W8A16 {
            n,
            k,
            bs_is_humming,
        } => {
            let qweight_flat = pack_take_buf(map, &format!("{key}.qweight_flat"))?;
            let w_scale = pack_take_buf(map, &format!("{key}.w_scale"))?;
            Ok(DenseLinearWeight::Int8W8A16(Arc::new(Int8FlatWeight {
                qweight_flat,
                w_scale,
                n: *n,
                k: *k,
                bs_is_humming_layout: *bs_is_humming,
                humming_supported: AtomicBool::new(has_humming_int8 && *bs_is_humming),
                humming_sk_supported: AtomicBool::new(
                    has_humming_int8 && *bs_is_humming && *n <= 512 && *k >= 2048,
                ),
                cublaslt_per_ch: None,
            })))
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn try_hydrate_qwen4_from_pack(
    hydrator: &ModelPackHydrator,
    runtime: &Arc<CudaRuntime>,
    stream: &CudaStream,
    expected_is_fp8: bool,
    expected_num_layers: usize,
    expected_has_vec4: bool,
    expected_has_qpn4: bool,
    has_humming_int8: bool,
    rank: usize,
    tp: usize,
) -> Result<Option<HydratedQwen4Weights>> {
    if !hydrator.has_tensor(QWEN4_PACK_META_ENTRY) {
        return Ok(None);
    }
    let meta_bytes = hydrator.read_tensor_to_vec(QWEN4_PACK_META_ENTRY)?;
    let meta: Qwen4PackManifestMeta = match serde_json::from_slice(&meta_bytes) {
        Ok(m) => m,
        Err(err) => {
            tracing::warn!(rank, error = %err, "ignoring .sm75pack with unreadable Qwen4 meta");
            return Ok(None);
        }
    };
    if meta.schema_version != QWEN4_PACK_SCHEMA_VERSION
        || meta.is_qwen4_fp8 != expected_is_fp8
        || meta.num_layers != expected_num_layers
        || meta.has_skinny_vec4 != expected_has_vec4
        || meta.has_lm_head_qpn4 != expected_has_qpn4
        || meta.vocab_offset != (meta.vocab_size * rank) / tp
        || meta.vocab_end != (meta.vocab_size * (rank + 1)) / tp
    {
        tracing::warn!(
            rank,
            pack_schema = meta.schema_version,
            pack_fp8 = meta.is_qwen4_fp8,
            pack_vec4 = meta.has_skinny_vec4,
            pack_qpn4 = meta.has_lm_head_qpn4,
            "ignoring .sm75pack with mismatched Qwen4 layout metadata"
        );
        return Ok(None);
    }

    let mut ring = PinnedRing::double_buffered(runtime, 16 * 1024 * 1024)?;
    let (mut gpu_map, _stats, pack_status) = hydrator.stream_all_to_gpu(runtime, &mut ring, stream)?;
    let _ = gpu_map.remove(QWEN4_PACK_META_ENTRY);

    let vocab_size = meta.vocab_size;
    let vocab_offset = meta.vocab_offset;
    let vocab_end = meta.vocab_end;
    let vocab_local = vocab_end.saturating_sub(vocab_offset);

    let embed_tokens = pack_take_buf(&mut gpu_map, "embed_tokens")?;
    let lm_head_tp = pack_take_dense_weight(&mut gpu_map, &meta.dense_kinds, "lm_head_tp", has_humming_int8)?;
    let lm_head_qpn4 = if meta.has_lm_head_qpn4 {
        Some(LmHeadQpn4Shadow {
            qweight_qpn4: pack_take_buf(&mut gpu_map, "lm_head_qpn4.qweight")?,
            w_scale_qpn4_fp16: pack_take_buf(&mut gpu_map, "lm_head_qpn4.w_scale")?,
            n: vocab_local,
            k: QWEN4_HIDDEN_SIZE,
        })
    } else {
        None
    };

    let hydrate_hc = |map: &mut HashMap<String, sm75_loader::LoadedGpuTensor>,
                      pfx: &str,
                      is_split: bool,
                      has_inject: bool|
     -> Result<HcBlockWeights> {
        let hc_norm = pack_take_buf(map, &format!("{pfx}.hc_norm"))?;
        let weights = if is_split {
            let w_down = pack_take_dense_weight(
                map,
                &meta.dense_kinds,
                &format!("{pfx}.w_down"),
                has_humming_int8,
            )?;
            let w_inj = if has_inject {
                Some(pack_take_buf(map, &format!("{pfx}.w_inj"))?)
            } else {
                None
            };
            let w_up = pack_take_dense_weight(
                map,
                &meta.dense_kinds,
                &format!("{pfx}.w_up"),
                has_humming_int8,
            )?;
            HcWeightRepr::Split {
                w_down,
                w_inj,
                w_up,
            }
        } else {
            HcWeightRepr::FusedFp16 {
                w_down_inj: pack_take_buf(map, &format!("{pfx}.w_down_inj"))?,
                w_up: pack_take_buf(map, &format!("{pfx}.w_up"))?,
            }
        };
        Ok(HcBlockWeights {
            hc_norm,
            weights,
            has_inject,
        })
    };

    let final_hc_mixer = hydrate_hc(&mut gpu_map, "final_hc", meta.final_hc_is_split, false)?;
    let ple_weights = if meta.has_ple {
        Some(PleLayerWeights {
            key_val_proj: pack_take_buf(&mut gpu_map, "ple.key_val_proj")?,
            norm_key: pack_take_buf(&mut gpu_map, "ple.norm_key")?,
            norm_query: pack_take_buf(&mut gpu_map, "ple.norm_query")?,
            norm_conv: pack_take_buf(&mut gpu_map, "ple.norm_conv")?,
            conv1d: pack_take_buf(&mut gpu_map, "ple.conv1d")?,
        })
    } else {
        None
    };

    let mut layers = Vec::with_capacity(meta.num_layers);
    let mut gdn_count = 0usize;
    let mut qsa_count = 0usize;

    for l in 0..meta.num_layers {
        let (attn_split, mlp_split) = meta.layer_hc_split[l];
        let attn_hc = hydrate_hc(&mut gpu_map, &format!("l{l}.attn_hc"), attn_split, true)?;
        let mlp_hc = hydrate_hc(&mut gpu_map, &format!("l{l}.mlp_hc"), mlp_split, true)?;

        let attn = if meta.layer_is_gdn[l] {
            let gdn_idx = gdn_count;
            gdn_count += 1;
            let pfx = format!("l{l}.gdn");
            let in_proj = match meta.gdn_in_proj_kind[gdn_idx].as_str() {
                "fused_fp16" => GdnInProjWeights::FusedFp16 {
                    in_proj_all: pack_take_buf(&mut gpu_map, &format!("{pfx}.in_proj_all"))?,
                },
                "fused_int8" => GdnInProjWeights::FusedInt8 {
                    in_proj_qkvz: pack_take_dense_weight(
                        &mut gpu_map,
                        &meta.dense_kinds,
                        &format!("{pfx}.in_proj_qkvz"),
                        has_humming_int8,
                    )?,
                    in_proj_ab_fp16: pack_take_buf(&mut gpu_map, &format!("{pfx}.in_proj_ab"))?,
                },
                _ => GdnInProjWeights::Split {
                    in_proj_qkv: pack_take_dense_weight(
                        &mut gpu_map,
                        &meta.dense_kinds,
                        &format!("{pfx}.in_proj_qkv"),
                        has_humming_int8,
                    )?,
                    in_proj_z: pack_take_dense_weight(
                        &mut gpu_map,
                        &meta.dense_kinds,
                        &format!("{pfx}.in_proj_z"),
                        has_humming_int8,
                    )?,
                    in_proj_ab_fp16: pack_take_buf(&mut gpu_map, &format!("{pfx}.in_proj_ab"))?,
                },
            };
            AttentionBlockWeights::Gdn {
                gdn_idx,
                w: GdnLayerWeights {
                    in_proj,
                    conv1d: pack_take_buf(&mut gpu_map, &format!("{pfx}.conv1d"))?,
                    a_log: pack_take_buf(&mut gpu_map, &format!("{pfx}.a_log"))?,
                    dt_bias: pack_take_buf(&mut gpu_map, &format!("{pfx}.dt_bias"))?,
                    norm_w: pack_take_buf(&mut gpu_map, &format!("{pfx}.norm_w"))?,
                    out_proj: pack_take_dense_weight(
                        &mut gpu_map,
                        &meta.dense_kinds,
                        &format!("{pfx}.out_proj"),
                        has_humming_int8,
                    )?,
                },
            }
        } else {
            let qsa_idx = qsa_count;
            qsa_count += 1;
            let qm = &meta.qsa_meta[qsa_idx];
            let pfx = format!("l{l}.qsa");
            let idx_qk = if qm.has_idx_qk_fp16 {
                Some(pack_take_buf(&mut gpu_map, &format!("{pfx}.index_qk_fp16"))?)
            } else {
                None
            };
            let qkv = match qm.qkv_kind.as_str() {
                "fused_fp16" => QsaQkvWeights::FusedFp16 {
                    qkv_proj: pack_take_buf(&mut gpu_map, &format!("{pfx}.qkv_proj"))?,
                },
                "fused_int8" => QsaQkvWeights::FusedInt8 {
                    qkv_proj: pack_take_dense_weight(
                        &mut gpu_map,
                        &meta.dense_kinds,
                        &format!("{pfx}.qkv_proj"),
                        has_humming_int8,
                    )?,
                    index_qk_proj_fp16: idx_qk,
                },
                _ => QsaQkvWeights::Split {
                    q_proj: pack_take_dense_weight(
                        &mut gpu_map,
                        &meta.dense_kinds,
                        &format!("{pfx}.q_proj"),
                        has_humming_int8,
                    )?,
                    k_proj: pack_take_dense_weight(
                        &mut gpu_map,
                        &meta.dense_kinds,
                        &format!("{pfx}.k_proj"),
                        has_humming_int8,
                    )?,
                    v_proj: pack_take_dense_weight(
                        &mut gpu_map,
                        &meta.dense_kinds,
                        &format!("{pfx}.v_proj"),
                        has_humming_int8,
                    )?,
                    index_qk_proj_fp16: idx_qk,
                },
            };
            let indexer = if qm.has_indexer {
                Some(QsaIndexerWeights {
                    q_layernorm: if qm.has_q_ln {
                        Some(pack_take_buf(&mut gpu_map, &format!("{pfx}.q_ln"))?)
                    } else {
                        None
                    },
                    k_layernorm: if qm.has_k_ln {
                        Some(pack_take_buf(&mut gpu_map, &format!("{pfx}.k_ln"))?)
                    } else {
                        None
                    },
                    idx_heads: qm.idx_heads,
                    idx_dim: qm.idx_dim,
                })
            } else {
                None
            };
            AttentionBlockWeights::Qsa {
                qsa_idx,
                w: QsaLayerWeights {
                    qkv,
                    q_norm: pack_take_buf(&mut gpu_map, &format!("{pfx}.q_norm"))?,
                    k_norm: pack_take_buf(&mut gpu_map, &format!("{pfx}.k_norm"))?,
                    o_proj: pack_take_dense_weight(
                        &mut gpu_map,
                        &meta.dense_kinds,
                        &format!("{pfx}.o_proj"),
                        has_humming_int8,
                    )?,
                    indexer,
                    k_scale: qm.k_scale,
                    v_scale: qm.v_scale,
                },
            }
        };

        let mm = &meta.moe_meta[l];
        let mpfx = format!("l{l}.moe");
        let router_and_shared_gate = pack_take_buf(&mut gpu_map, &format!("{mpfx}.router_sg"))?;
        let routed = if mm.is_nvfp4 {
            let w13_base = format!("layers.{l}.moe.w13");
            let w2_base = format!("layers.{l}.moe.w2");
            MoeRoutedExperts::Nvfp4 {
                w13_repacked: pack_take_buf(&mut gpu_map, &format!("{w13_base}.weight"))?,
                w13_scale: pack_take_buf(&mut gpu_map, &format!("{w13_base}.weight_scale"))?,
                w13_scale2: pack_take_buf(&mut gpu_map, &format!("{w13_base}.weight_scale_2"))?,
                w2_repacked: pack_take_buf(&mut gpu_map, &format!("{w2_base}.weight"))?,
                w2_scale: pack_take_buf(&mut gpu_map, &format!("{w2_base}.weight_scale"))?,
                w2_scale2: pack_take_buf(&mut gpu_map, &format!("{w2_base}.weight_scale_2"))?,
                w13_vec4: if mm.has_vec4 {
                    Some(pack_take_buf(&mut gpu_map, &format!("{w13_base}.weight_vec4"))?)
                } else {
                    None
                },
                w13_scale_vec4: if mm.has_vec4 {
                    Some(pack_take_buf(&mut gpu_map, &format!("{w13_base}.weight_scale_vec4"))?)
                } else {
                    None
                },
                w2_vec4: if mm.has_vec4 {
                    Some(pack_take_buf(&mut gpu_map, &format!("{w2_base}.weight_vec4"))?)
                } else {
                    None
                },
                w2_scale_vec4: if mm.has_vec4 {
                    Some(pack_take_buf(&mut gpu_map, &format!("{w2_base}.weight_scale_vec4"))?)
                } else {
                    None
                },
            }
        } else {
            let mut fallback_w13_fp16 = Vec::with_capacity(mm.fallback_w13_ids.len());
            for &eid in &mm.fallback_w13_ids {
                fallback_w13_fp16.push((
                    eid,
                    pack_take_buf(&mut gpu_map, &format!("{mpfx}.fb_w13.{eid}"))?,
                ));
            }
            let mut fallback_w2_fp16 = Vec::with_capacity(mm.fallback_w2_ids.len());
            for &eid in &mm.fallback_w2_ids {
                fallback_w2_fp16.push((
                    eid,
                    pack_take_buf(&mut gpu_map, &format!("{mpfx}.fb_w2.{eid}"))?,
                ));
            }
            MoeRoutedExperts::Int8Group128 {
                w13_qweight: pack_take_buf(&mut gpu_map, &format!("{mpfx}.w13_q"))?,
                w13_scale: pack_take_buf(&mut gpu_map, &format!("{mpfx}.w13_s"))?,
                w13_bs_humming: mm.w13_bs_humming,
                w2_qweight: if mm.has_w2_i8 {
                    Some(pack_take_buf(&mut gpu_map, &format!("{mpfx}.w2_q"))?)
                } else {
                    None
                },
                w2_scale: if mm.has_w2_i8 {
                    Some(pack_take_buf(&mut gpu_map, &format!("{mpfx}.w2_s"))?)
                } else {
                    None
                },
                w2_bs_humming: mm.w2_bs_humming,
                fallback_w13_fp16,
                fallback_w2_fp16,
                w2_fp16_only: if mm.has_w2_fp16_only {
                    Some(pack_take_buf(&mut gpu_map, &format!("{mpfx}.w2_fp16"))?)
                } else {
                    None
                },
            }
        };
        let shared_w13 = pack_take_dense_weight(
            &mut gpu_map,
            &meta.dense_kinds,
            &format!("{mpfx}.shared_w13"),
            has_humming_int8,
        )?;
        let shared_w2 = pack_take_dense_weight(
            &mut gpu_map,
            &meta.dense_kinds,
            &format!("{mpfx}.shared_w2"),
            has_humming_int8,
        )?;

        layers.push(LayerWeights {
            attn_hc,
            attn,
            mlp_hc,
            moe: MoeLayerWeights {
                router_and_shared_gate,
                routed,
                shared_w13,
                shared_w2,
                shared_inter_local: mm.shared_inter_local,
            },
        });
    }

    let quant_summary = Int8QuantSummary {
        quantized_tensors: meta.quant_summary.quantized_tensors,
        w8a16_tensors: meta.quant_summary.w8a16_tensors,
        fp16_fallback_tensors: meta.quant_summary.fp16_fallback_tensors,
        sqnr_count: meta.quant_summary.sqnr_count,
        sqnr_sum_db: meta.quant_summary.sqnr_sum_db,
        min_sqnr_db: meta.quant_summary.min_sqnr_db,
        saved_vram_bytes: meta.quant_summary.saved_vram_bytes,
    };

    Ok(Some(HydratedQwen4Weights {
        vocab_size,
        vocab_offset,
        vocab_end,
        vocab_local,
        embed_tokens,
        lm_head_tp,
        lm_head_qpn4,
        final_hc_mixer,
        ple_weights,
        layers,
        gdn_count,
        qsa_count,
        quant_summary,
        pack_status,
    }))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn try_commit_qwen4_to_pack(
    spec: &ModelPackSpec,
    key: &sm75_loader::ModelPackKey,
    rank: usize,
    is_qwen4_fp8: bool,
    vocab_size: usize,
    vocab_offset: usize,
    vocab_end: usize,
    ple_layer_idx: usize,
    has_skinny_vec4: bool,
    embed_tokens: &DeviceBuffer,
    lm_head_tp: &DenseLinearWeight,
    lm_head_qpn4: Option<&LmHeadQpn4Shadow>,
    final_hc_mixer: &HcBlockWeights,
    ple_weights: Option<&PleLayerWeights>,
    layers: &[LayerWeights],
    quant_summary: &Int8QuantSummary,
    est_bytes: u64,
) -> Result<Option<u64>> {
    if pack_cache_disabled_from_env() {
        return Ok(None);
    }
    if rank == 0 {
        check_disk_space_for_tp(&spec.cache_dir, est_bytes, spec.topology.tp)?;
    }
    let preflight_bytes = if rank == 0 {
        scaled_pack_required_bytes(est_bytes, spec.topology.tp)
    } else {
        est_bytes
    };
    let Some(mut builder) =
        ModelPackBuilder::try_begin_for_spec(spec, key, rank as u32, preflight_bytes)?
    else {
        return Ok(None);
    };

    let mut stage = Vec::<u8>::new();
    let mut dense_kinds = HashMap::<String, Qwen4DensePackKind>::new();

    pack_write_dev_buf(
        &mut builder,
        &mut stage,
        "embed_tokens",
        embed_tokens,
        SafeDType::F16,
        LayerPrecision::Fp16,
        false,
        "fp16",
    )?;
    pack_write_dense_weight(&mut builder, &mut stage, &mut dense_kinds, "lm_head_tp", lm_head_tp)?;
    if let Some(qpn) = lm_head_qpn4 {
        pack_write_dev_buf(
            &mut builder,
            &mut stage,
            "lm_head_qpn4.qweight",
            &qpn.qweight_qpn4,
            SafeDType::U8,
            LayerPrecision::Nvfp4,
            true,
            "int4_qpn4_g128",
        )?;
        pack_write_dev_buf(
            &mut builder,
            &mut stage,
            "lm_head_qpn4.w_scale",
            &qpn.w_scale_qpn4_fp16,
            SafeDType::F16,
            LayerPrecision::Fp16,
            true,
            "int4_qpn4_scale",
        )?;
    }

    let write_hc = |builder: &mut ModelPackBuilder,
                    stage: &mut Vec<u8>,
                    dense_kinds: &mut HashMap<String, Qwen4DensePackKind>,
                    pfx: &str,
                    hc: &HcBlockWeights|
     -> Result<bool> {
        pack_write_dev_buf(
            builder,
            stage,
            &format!("{pfx}.hc_norm"),
            &hc.hc_norm,
            SafeDType::F16,
            LayerPrecision::Fp16,
            false,
            "fp16",
        )?;
        match &hc.weights {
            HcWeightRepr::FusedFp16 { w_down_inj, w_up } => {
                pack_write_dev_buf(
                    builder,
                    stage,
                    &format!("{pfx}.w_down_inj"),
                    w_down_inj,
                    SafeDType::F16,
                    LayerPrecision::Fp16,
                    false,
                    "fp16",
                )?;
                pack_write_dev_buf(
                    builder,
                    stage,
                    &format!("{pfx}.w_up"),
                    w_up,
                    SafeDType::F16,
                    LayerPrecision::Fp16,
                    false,
                    "fp16",
                )?;
                Ok(false)
            }
            HcWeightRepr::Split {
                w_down,
                w_inj,
                w_up,
            } => {
                pack_write_dense_weight(
                    builder,
                    stage,
                    dense_kinds,
                    &format!("{pfx}.w_down"),
                    w_down,
                )?;
                if let Some(ref inj) = w_inj {
                    pack_write_dev_buf(
                        builder,
                        stage,
                        &format!("{pfx}.w_inj"),
                        inj,
                        SafeDType::F16,
                        LayerPrecision::Fp16,
                        false,
                        "fp16",
                    )?;
                }
                pack_write_dense_weight(
                    builder,
                    stage,
                    dense_kinds,
                    &format!("{pfx}.w_up"),
                    w_up,
                )?;
                Ok(true)
            }
        }
    };

    let final_hc_is_split = write_hc(&mut builder, &mut stage, &mut dense_kinds, "final_hc", final_hc_mixer)?;
    if let Some(ple) = ple_weights {
        pack_write_dev_buf(&mut builder, &mut stage, "ple.key_val_proj", &ple.key_val_proj, SafeDType::F16, LayerPrecision::Fp16, false, "fp16")?;
        pack_write_dev_buf(&mut builder, &mut stage, "ple.norm_key", &ple.norm_key, SafeDType::F16, LayerPrecision::Fp16, false, "fp16")?;
        pack_write_dev_buf(&mut builder, &mut stage, "ple.norm_query", &ple.norm_query, SafeDType::F16, LayerPrecision::Fp16, false, "fp16")?;
        pack_write_dev_buf(&mut builder, &mut stage, "ple.norm_conv", &ple.norm_conv, SafeDType::F16, LayerPrecision::Fp16, false, "fp16")?;
        pack_write_dev_buf(&mut builder, &mut stage, "ple.conv1d", &ple.conv1d, SafeDType::F16, LayerPrecision::Fp16, false, "fp16")?;
    }

    let mut layer_hc_split = Vec::with_capacity(layers.len());
    let mut layer_is_gdn = Vec::with_capacity(layers.len());
    let mut gdn_in_proj_kind = Vec::new();
    let mut qsa_meta = Vec::new();
    let mut moe_meta = Vec::with_capacity(layers.len());

    for (l, layer) in layers.iter().enumerate() {
        let a_sp = write_hc(&mut builder, &mut stage, &mut dense_kinds, &format!("l{l}.attn_hc"), &layer.attn_hc)?;
        let m_sp = write_hc(&mut builder, &mut stage, &mut dense_kinds, &format!("l{l}.mlp_hc"), &layer.mlp_hc)?;
        layer_hc_split.push((a_sp, m_sp));

        match &layer.attn {
            AttentionBlockWeights::Gdn { w, .. } => {
                layer_is_gdn.push(true);
                let pfx = format!("l{l}.gdn");
                match &w.in_proj {
                    GdnInProjWeights::FusedFp16 { in_proj_all } => {
                        gdn_in_proj_kind.push("fused_fp16".to_string());
                        pack_write_dev_buf(&mut builder, &mut stage, &format!("{pfx}.in_proj_all"), in_proj_all, SafeDType::F16, LayerPrecision::Fp16, false, "fp16")?;
                    }
                    GdnInProjWeights::FusedInt8 { in_proj_qkvz, in_proj_ab_fp16 } => {
                        gdn_in_proj_kind.push("fused_int8".to_string());
                        pack_write_dense_weight(&mut builder, &mut stage, &mut dense_kinds, &format!("{pfx}.in_proj_qkvz"), in_proj_qkvz)?;
                        pack_write_dev_buf(&mut builder, &mut stage, &format!("{pfx}.in_proj_ab"), in_proj_ab_fp16, SafeDType::F16, LayerPrecision::Fp16, false, "fp16")?;
                    }
                    GdnInProjWeights::Split { in_proj_qkv, in_proj_z, in_proj_ab_fp16 } => {
                        gdn_in_proj_kind.push("split".to_string());
                        pack_write_dense_weight(&mut builder, &mut stage, &mut dense_kinds, &format!("{pfx}.in_proj_qkv"), in_proj_qkv)?;
                        pack_write_dense_weight(&mut builder, &mut stage, &mut dense_kinds, &format!("{pfx}.in_proj_z"), in_proj_z)?;
                        pack_write_dev_buf(&mut builder, &mut stage, &format!("{pfx}.in_proj_ab"), in_proj_ab_fp16, SafeDType::F16, LayerPrecision::Fp16, false, "fp16")?;
                    }
                }
                pack_write_dev_buf(&mut builder, &mut stage, &format!("{pfx}.conv1d"), &w.conv1d, SafeDType::F16, LayerPrecision::Fp16, false, "fp16")?;
                pack_write_dev_buf(&mut builder, &mut stage, &format!("{pfx}.a_log"), &w.a_log, SafeDType::F32, LayerPrecision::Fp32, false, "fp32")?;
                pack_write_dev_buf(&mut builder, &mut stage, &format!("{pfx}.dt_bias"), &w.dt_bias, SafeDType::F32, LayerPrecision::Fp32, false, "fp32")?;
                pack_write_dev_buf(&mut builder, &mut stage, &format!("{pfx}.norm_w"), &w.norm_w, SafeDType::F16, LayerPrecision::Fp16, false, "fp16")?;
                pack_write_dense_weight(&mut builder, &mut stage, &mut dense_kinds, &format!("{pfx}.out_proj"), &w.out_proj)?;
            }
            AttentionBlockWeights::Qsa { w, .. } => {
                layer_is_gdn.push(false);
                let pfx = format!("l{l}.qsa");
                let (qkv_kind, has_idx_qk_fp16) = match &w.qkv {
                    QsaQkvWeights::FusedFp16 { qkv_proj } => {
                        pack_write_dev_buf(&mut builder, &mut stage, &format!("{pfx}.qkv_proj"), qkv_proj, SafeDType::F16, LayerPrecision::Fp16, false, "fp16")?;
                        ("fused_fp16".to_string(), false)
                    }
                    QsaQkvWeights::FusedInt8 { qkv_proj, index_qk_proj_fp16 } => {
                        pack_write_dense_weight(&mut builder, &mut stage, &mut dense_kinds, &format!("{pfx}.qkv_proj"), qkv_proj)?;
                        if let Some(ref iqk) = index_qk_proj_fp16 {
                            pack_write_dev_buf(&mut builder, &mut stage, &format!("{pfx}.index_qk_fp16"), iqk, SafeDType::F16, LayerPrecision::Fp16, false, "fp16")?;
                        }
                        ("fused_int8".to_string(), index_qk_proj_fp16.is_some())
                    }
                    QsaQkvWeights::Split { q_proj, k_proj, v_proj, index_qk_proj_fp16 } => {
                        pack_write_dense_weight(&mut builder, &mut stage, &mut dense_kinds, &format!("{pfx}.q_proj"), q_proj)?;
                        pack_write_dense_weight(&mut builder, &mut stage, &mut dense_kinds, &format!("{pfx}.k_proj"), k_proj)?;
                        pack_write_dense_weight(&mut builder, &mut stage, &mut dense_kinds, &format!("{pfx}.v_proj"), v_proj)?;
                        if let Some(ref iqk) = index_qk_proj_fp16 {
                            pack_write_dev_buf(&mut builder, &mut stage, &format!("{pfx}.index_qk_fp16"), iqk, SafeDType::F16, LayerPrecision::Fp16, false, "fp16")?;
                        }
                        ("split".to_string(), index_qk_proj_fp16.is_some())
                    }
                };
                pack_write_dev_buf(&mut builder, &mut stage, &format!("{pfx}.q_norm"), &w.q_norm, SafeDType::F16, LayerPrecision::Fp16, false, "fp16")?;
                pack_write_dev_buf(&mut builder, &mut stage, &format!("{pfx}.k_norm"), &w.k_norm, SafeDType::F16, LayerPrecision::Fp16, false, "fp16")?;
                pack_write_dense_weight(&mut builder, &mut stage, &mut dense_kinds, &format!("{pfx}.o_proj"), &w.o_proj)?;
                let (has_indexer, has_q_ln, has_k_ln, idx_heads, idx_dim) = if let Some(ref idxw) = w.indexer {
                    if let Some(ref qln) = idxw.q_layernorm {
                        pack_write_dev_buf(&mut builder, &mut stage, &format!("{pfx}.q_ln"), qln, SafeDType::F16, LayerPrecision::Fp16, false, "fp16")?;
                    }
                    if let Some(ref kln) = idxw.k_layernorm {
                        pack_write_dev_buf(&mut builder, &mut stage, &format!("{pfx}.k_ln"), kln, SafeDType::F16, LayerPrecision::Fp16, false, "fp16")?;
                    }
                    (true, idxw.q_layernorm.is_some(), idxw.k_layernorm.is_some(), idxw.idx_heads, idxw.idx_dim)
                } else {
                    (false, false, false, 0, 0)
                };
                qsa_meta.push(Qwen4PackQsaMeta {
                    qkv_kind,
                    has_idx_qk_fp16,
                    has_indexer,
                    has_q_ln,
                    has_k_ln,
                    idx_heads,
                    idx_dim,
                    k_scale: w.k_scale,
                    v_scale: w.v_scale,
                });
            }
        }

        let mpfx = format!("l{l}.moe");
        pack_write_dev_buf(&mut builder, &mut stage, &format!("{mpfx}.router_sg"), &layer.moe.router_and_shared_gate, SafeDType::F16, LayerPrecision::Fp16, false, "fp16")?;
        match &layer.moe.routed {
            MoeRoutedExperts::Nvfp4 {
                w13_repacked,
                w13_scale,
                w13_scale2,
                w2_repacked,
                w2_scale,
                w2_scale2,
                w13_vec4,
                w13_scale_vec4,
                w2_vec4,
                w2_scale_vec4,
            } => {
                let mut b_w13 = vec![0u8; w13_repacked.len()];
                let mut b_s13 = vec![0u8; w13_scale.len()];
                let mut b_s13_2 = vec![0u8; w13_scale2.len()];
                w13_repacked.copy_to_host(&mut b_w13)?;
                w13_scale.copy_to_host(&mut b_s13)?;
                w13_scale2.copy_to_host(&mut b_s13_2)?;
                let b_v4_13 = match w13_vec4 {
                    Some(v) => {
                        let mut buf = vec![0u8; v.len()];
                        v.copy_to_host(&mut buf)?;
                        Some(buf)
                    }
                    None => None,
                };
                builder.write_nvfp4_moe_w13(
                    l,
                    &Nvfp4PackedRecord {
                        weight_repacked: &b_w13,
                        weight_shape: vec![b_w13.len()],
                        scale_humming: &b_s13,
                        scale_shape: vec![b_s13.len()],
                        scale2: 1.0,
                        scale2_vec: Some(bytemuck::cast_slice(&b_s13_2)),
                        weight_vec4: b_v4_13.as_deref(),
                        vec4_shape: b_v4_13.as_ref().map(|v| vec![v.len()]),
                    },
                )?;
                if let Some(sv4) = w13_scale_vec4 {
                    pack_write_dev_buf(&mut builder, &mut stage, &format!("layers.{l}.moe.w13.weight_scale_vec4"), sv4, SafeDType::U8, LayerPrecision::Nvfp4, true, "nvfp4_scale_vec4")?;
                }

                let mut b_w2 = vec![0u8; w2_repacked.len()];
                let mut b_s2 = vec![0u8; w2_scale.len()];
                let mut b_s2_2 = vec![0u8; w2_scale2.len()];
                w2_repacked.copy_to_host(&mut b_w2)?;
                w2_scale.copy_to_host(&mut b_s2)?;
                w2_scale2.copy_to_host(&mut b_s2_2)?;
                let b_v4_2 = match w2_vec4 {
                    Some(v) => {
                        let mut buf = vec![0u8; v.len()];
                        v.copy_to_host(&mut buf)?;
                        Some(buf)
                    }
                    None => None,
                };
                builder.write_nvfp4_moe_w2(
                    l,
                    &Nvfp4PackedRecord {
                        weight_repacked: &b_w2,
                        weight_shape: vec![b_w2.len()],
                        scale_humming: &b_s2,
                        scale_shape: vec![b_s2.len()],
                        scale2: 1.0,
                        scale2_vec: Some(bytemuck::cast_slice(&b_s2_2)),
                        weight_vec4: b_v4_2.as_deref(),
                        vec4_shape: b_v4_2.as_ref().map(|v| vec![v.len()]),
                    },
                )?;
                if let Some(sv4) = w2_scale_vec4 {
                    pack_write_dev_buf(&mut builder, &mut stage, &format!("layers.{l}.moe.w2.weight_scale_vec4"), sv4, SafeDType::U8, LayerPrecision::Nvfp4, true, "nvfp4_scale_vec4")?;
                }
                moe_meta.push(Qwen4PackMoeMeta {
                    is_nvfp4: true,
                    has_vec4: w13_vec4.is_some()
                        && w13_scale_vec4.is_some()
                        && w2_vec4.is_some()
                        && w2_scale_vec4.is_some(),
                    shared_inter_local: layer.moe.shared_inter_local,
                    w13_bs_humming: false,
                    w2_bs_humming: false,
                    has_w2_i8: false,
                    has_w2_fp16_only: false,
                    fallback_w13_ids: Vec::new(),
                    fallback_w2_ids: Vec::new(),
                });
            }
            MoeRoutedExperts::Int8Group128 {
                w13_qweight,
                w13_scale,
                w13_bs_humming,
                w2_qweight,
                w2_scale,
                w2_bs_humming,
                fallback_w13_fp16,
                fallback_w2_fp16,
                w2_fp16_only,
            } => {
                pack_write_dev_buf(&mut builder, &mut stage, &format!("{mpfx}.w13_q"), w13_qweight, SafeDType::I8, LayerPrecision::Fp8, true, "int8_g128_expert_flat")?;
                pack_write_dev_buf(&mut builder, &mut stage, &format!("{mpfx}.w13_s"), w13_scale, SafeDType::F32, LayerPrecision::Fp32, true, "int8_g128_expert_scale")?;
                if let (Some(w2q), Some(w2s)) = (w2_qweight, w2_scale) {
                    pack_write_dev_buf(&mut builder, &mut stage, &format!("{mpfx}.w2_q"), w2q, SafeDType::I8, LayerPrecision::Fp8, true, "int8_g128_expert_flat")?;
                    pack_write_dev_buf(&mut builder, &mut stage, &format!("{mpfx}.w2_s"), w2s, SafeDType::F32, LayerPrecision::Fp32, true, "int8_g128_expert_scale")?;
                }
                if let Some(w2f) = w2_fp16_only {
                    pack_write_dev_buf(&mut builder, &mut stage, &format!("{mpfx}.w2_fp16"), w2f, SafeDType::F16, LayerPrecision::Fp16, false, "fp16")?;
                }
                let mut fb13_ids = Vec::with_capacity(fallback_w13_fp16.len());
                for &(eid, ref buf) in fallback_w13_fp16 {
                    fb13_ids.push(eid);
                    pack_write_dev_buf(&mut builder, &mut stage, &format!("{mpfx}.fb_w13.{eid}"), buf, SafeDType::F16, LayerPrecision::Fp16, false, "fp16")?;
                }
                let mut fb2_ids = Vec::with_capacity(fallback_w2_fp16.len());
                for &(eid, ref buf) in fallback_w2_fp16 {
                    fb2_ids.push(eid);
                    pack_write_dev_buf(&mut builder, &mut stage, &format!("{mpfx}.fb_w2.{eid}"), buf, SafeDType::F16, LayerPrecision::Fp16, false, "fp16")?;
                }
                moe_meta.push(Qwen4PackMoeMeta {
                    is_nvfp4: false,
                    has_vec4: false,
                    shared_inter_local: layer.moe.shared_inter_local,
                    w13_bs_humming: *w13_bs_humming,
                    w2_bs_humming: *w2_bs_humming,
                    has_w2_i8: w2_qweight.is_some() && w2_scale.is_some(),
                    has_w2_fp16_only: w2_fp16_only.is_some(),
                    fallback_w13_ids: fb13_ids,
                    fallback_w2_ids: fb2_ids,
                });
            }
        }
        pack_write_dense_weight(&mut builder, &mut stage, &mut dense_kinds, &format!("{mpfx}.shared_w13"), &layer.moe.shared_w13)?;
        pack_write_dense_weight(&mut builder, &mut stage, &mut dense_kinds, &format!("{mpfx}.shared_w2"), &layer.moe.shared_w2)?;
    }

    let manifest_meta = Qwen4PackManifestMeta {
        schema_version: QWEN4_PACK_SCHEMA_VERSION,
        is_qwen4_fp8,
        vocab_size,
        vocab_offset,
        vocab_end,
        num_layers: layers.len(),
        ple_layer_idx,
        has_ple: ple_weights.is_some(),
        has_lm_head_qpn4: lm_head_qpn4.is_some(),
        has_skinny_vec4,
        final_hc_is_split,
        layer_hc_split,
        layer_is_gdn,
        gdn_in_proj_kind,
        qsa_meta,
        moe_meta,
        dense_kinds,
        quant_summary: Qwen4PackQuantSummary {
            quantized_tensors: quant_summary.quantized_tensors,
            w8a16_tensors: quant_summary.w8a16_tensors,
            fp16_fallback_tensors: quant_summary.fp16_fallback_tensors,
            sqnr_count: quant_summary.sqnr_count,
            sqnr_sum_db: quant_summary.sqnr_sum_db,
            min_sqnr_db: quant_summary.min_sqnr_db,
            saved_vram_bytes: quant_summary.saved_vram_bytes,
        },
    };
    let meta_json = serde_json::to_vec(&manifest_meta)
        .map_err(|e| Sm75Error::Loader(format!("serialize Qwen4 .sm75pack meta failed: {e}")))?;
    builder.write_raw_tensor(&PackTensorInput {
        name: QWEN4_PACK_META_ENTRY.to_string(),
        dtype: SafeDType::U8,
        shape: vec![meta_json.len()],
        precision: LayerPrecision::Fp16,
        repacked_for_sm75: true,
        bs_is_humming_layout: false,
        scale2: None,
        sqnr_fallback_flags: 0,
        failed_experts: Vec::new(),
        quant_kind: "qwen4_pack_meta_v1".to_string(),
        data: &meta_json,
    })?;

    let info = builder.commit()?;
    tracing::info!(
        rank,
        entries = info.entries_written,
        pack_mib = info.file_bytes / (1024 * 1024),
        elapsed_ms = format_args!("{:.1}", info.elapsed_ms),
        path = %info.path.display(),
        "committed Qwen4 .sm75pack v2 warm-restart cache"
    );
    Ok(Some(info.file_bytes))
}
