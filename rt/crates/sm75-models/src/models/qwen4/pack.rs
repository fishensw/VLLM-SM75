//! Qwen4 `SM75PK02` `.sm75pack` v2 warm-restart hydration & async background commit.
//!
//! Delegates JSON finite-float safety and shared tensor I/O directly to `crate::common::pack_io`
//! so `Int8QuantSummary::min_sqnr_db == f32::INFINITY` NEVER writes JSON `null` and legacy packs
//! with `null` float fields recover cleanly on warm hydration.

use super::config::{
    NativeFp8DenseKey, FP8_DENSE_GDN_QKV, FP8_DENSE_GDN_QKVZ, FP8_DENSE_GDN_Z, QWEN4_HIDDEN_SIZE,
    QWEN4_ROUTER_SG_PADDED_N,
};
use super::weights::{
    AttentionBlockWeights, GdnInProjWeights, GdnLayerWeights, HcBlockWeights, HcWeightRepr,
    LayerWeights, LmHeadQpn4Shadow, MoeLayerWeights, MoeRoutedExperts, PleLayerWeights,
    QsaIndexerWeights, QsaLayerWeights, QsaQkvWeights,
};
use crate::common::pack_io::{
    deserialize_json_with_null_f32_recovery, pack_take_buf, pack_take_dense_weight,
    serialize_json_finite, DensePackKind, PackQuantSummary,
};
use crate::common::weights::{DenseLinearWeight, Int8QuantSummary};
use crate::spec::Qwen4SpecDrafterGpu;
use sm75_core::{PackCacheStatus, Result, Sm75Error};
use sm75_cuda::{CudaRuntime, CudaStream, DeviceBuffer};
use sm75_loader::cache::{check_disk_space_for_tp, scaled_pack_required_bytes};
use sm75_loader::model_pack::{
    acquire_pack_commit_slot_with_cancel, is_pack_commit_cancelled, pack_cache_disabled_from_env,
    register_owned_pack_commit_guard, wait_for_engine_ready_or_local_cancel,
    wake_pack_commit_ready_gate, AsyncPackWriter, CapturedPackEntry, ModelPackBuilder,
    ModelPackHydrator, ModelPackKey, ModelPackSpec, PackCacheMode, DUAL_FP16_PACK_PREFIX,
    SPEC_PACK_PREFIX,
};
use sm75_loader::{
    default_pack_pinned_ring, host_malloc_trim, LayerPrecision, LoadedGpuTensor, PackEntryMeta,
    PackTensorInput, SafeDType, INT8_GROUP_SIZE, INT8_PACK_K,
};
use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

pub(super) const QWEN4_PACK_META_ENTRY: &str = "__qwen4_pack_meta__.json";
pub(super) const QWEN4_PACK_SCHEMA_VERSION: u32 = 1;

#[derive(serde::Serialize, serde::Deserialize)]
pub(super) struct Qwen4PackQsaMeta {
    pub(super) qkv_kind: String, // "fused_fp16" | "fused_int8" | "split"
    pub(super) has_idx_qk_fp16: bool,
    pub(super) has_indexer: bool,
    pub(super) has_q_ln: bool,
    pub(super) has_k_ln: bool,
    pub(super) idx_heads: usize,
    pub(super) idx_dim: usize,
    pub(super) k_scale: f32,
    pub(super) v_scale: f32,
}

#[derive(serde::Serialize, serde::Deserialize)]
pub(super) struct Qwen4PackMoeMeta {
    pub(super) is_nvfp4: bool,
    pub(super) has_vec4: bool,
    pub(super) shared_inter_local: usize,
    pub(super) w13_bs_humming: bool,
    pub(super) w2_bs_humming: bool,
    pub(super) has_w2_i8: bool,
    pub(super) has_w2_fp16_only: bool,
    pub(super) fallback_w13_ids: Vec<usize>,
    pub(super) fallback_w2_ids: Vec<usize>,
}


#[derive(serde::Serialize, serde::Deserialize)]
pub(super) struct Qwen4PackManifestMeta {
    pub(super) schema_version: u32,
    pub(super) is_qwen4_fp8: bool,
    pub(super) vocab_size: usize,
    pub(super) vocab_offset: usize,
    pub(super) vocab_end: usize,
    pub(super) num_layers: usize,
    pub(super) ple_layer_idx: usize,
    pub(super) has_ple: bool,
    pub(super) has_lm_head_qpn4: bool,
    pub(super) has_skinny_vec4: bool,
    pub(super) final_hc_is_split: bool,
    pub(super) layer_hc_split: Vec<(bool, bool)>,
    pub(super) layer_is_gdn: Vec<bool>,
    pub(super) gdn_in_proj_kind: Vec<String>,
    pub(super) qsa_meta: Vec<Qwen4PackQsaMeta>,
    pub(super) moe_meta: Vec<Qwen4PackMoeMeta>,
    pub(super) dense_kinds: HashMap<String, DensePackKind>,
    pub(super) quant_summary: PackQuantSummary,
    #[serde(default)]
    pub(super) dual_fp16_keys: Vec<(usize, u8)>,
    #[serde(default)]
    pub(super) has_spec_mtp4: bool,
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
    pub(super) hydrated_dual_fp16: HashMap<NativeFp8DenseKey, DeviceBuffer>,
    pub(super) hydrated_spec_mtp4_meta: Option<Vec<u8>>,
    pub(super) hydrated_spec_tensors: HashMap<String, LoadedGpuTensor>,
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
    let meta: Qwen4PackManifestMeta = match deserialize_json_with_null_f32_recovery(&meta_bytes) {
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

    let mut ring = default_pack_pinned_ring(runtime)?;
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
    let mut retired_router_bufs: Vec<DeviceBuffer> = Vec::new();
    let unpadded_router_bytes = 257 * QWEN4_HIDDEN_SIZE * 2;
    let padded_router_bytes = QWEN4_ROUTER_SG_PADDED_N * QWEN4_HIDDEN_SIZE * 2;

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
        let raw_router_sg = pack_take_buf(&mut gpu_map, &format!("{mpfx}.router_sg"))?;
        let router_and_shared_gate = if raw_router_sg.len() == unpadded_router_bytes {
            let mut padded = runtime.alloc_device(padded_router_bytes)?;
            padded.zero_async(stream)?;
            unsafe {
                runtime.memcpy_d2d_async(
                    padded.raw_mut_ptr(),
                    raw_router_sg.as_ptr(),
                    unpadded_router_bytes,
                    stream,
                )?;
            }
            retired_router_bufs.push(raw_router_sg);
            padded
        } else {
            raw_router_sg
        };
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
    if !retired_router_bufs.is_empty() {
        stream.synchronize()?;
        drop(retired_router_bufs);
    }

    let mut hydrated_dual_fp16: HashMap<NativeFp8DenseKey, DeviceBuffer> = HashMap::new();
    for &(layer_idx, tag) in &meta.dual_fp16_keys {
        let key = format!("{DUAL_FP16_PACK_PREFIX}l{layer_idx}.t{tag}");
        if let Some(t) = gpu_map.remove(&key) {
            hydrated_dual_fp16.insert((layer_idx, tag), t.buffer);
        }
    }
    let hydrated_spec_mtp4_meta = if meta.has_spec_mtp4 {
        hydrator.read_spec_meta_json("mtp4")
    } else {
        None
    };
    let mut hydrated_spec_tensors: HashMap<String, LoadedGpuTensor> = HashMap::new();
    if hydrated_spec_mtp4_meta.is_some() {
        let spec_meta_key = format!("{SPEC_PACK_PREFIX}mtp4.meta.json");
        let _ = gpu_map.remove(&spec_meta_key);
        for (k, v) in gpu_map.drain() {
            if k.starts_with(SPEC_PACK_PREFIX) {
                hydrated_spec_tensors.insert(k, v);
            }
        }
    }

    let quant_summary = meta.quant_summary.into_int8_quant_summary();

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
        hydrated_dual_fp16,
        hydrated_spec_mtp4_meta,
        hydrated_spec_tensors,
    }))
}


/// Immutable GPU tensor descriptor recorded during cold load for true post-ready,
/// zero-startup-stall `.sm75pack` v2 serialization on a dedicated non-blocking copy stream.
struct PackGpuTensorDesc {
    name: String,
    device_addr: u64,
    byte_len: usize,
    dtype: SafeDType,
    shape: Vec<usize>,
    precision: LayerPrecision,
    repacked_for_sm75: bool,
    meta: PackEntryMeta,
    validate_finite_f32: bool,
}

/// Owned handle to a runner's post-ready background `.sm75pack` committer thread.
///
/// Retains the per-runner `cancel_flag` and `JoinHandle<()>` directly on `Qwen4FullGpuRunner`
/// (declared strictly before all GPU weight `DeviceBuffer` fields AND explicitly cancelled &
/// joined first in `Drop for Qwen4FullGpuRunner`) so the background D2H committer is 100%
/// guaranteed to terminate strictly before any `DeviceBuffer` invokes `cudaFree()`.
pub(super) struct Qwen4PackCommitHandle {
    rank: usize,
    cancel_flag: Arc<AtomicBool>,
    join_handle: Option<std::thread::JoinHandle<()>>,
}

impl Qwen4PackCommitHandle {
    /// Signal per-runner cancellation, wake any ready-gate waiter, and synchronously join
    /// the background committer thread so zero GPU device pointers remain live.
    pub(super) fn cancel_and_join(&mut self) {
        self.cancel_flag.store(true, Ordering::Release);
        wake_pack_commit_ready_gate();
        if let Some(handle) = self.join_handle.take() {
            if let Err(err) = handle.join() {
                tracing::warn!(
                    rank = self.rank,
                    ?err,
                    "post-ready Qwen4 .sm75pack committer thread panicked during join"
                );
            }
        }
    }
}

impl Drop for Qwen4PackCommitHandle {
    fn drop(&mut self) {
        self.cancel_and_join();
    }
}

/// Probe and hydrate the decoupled `rank<N>-<fp>.mtp.sm75pack` sidecar sharing the exact same
/// base model fingerprint (`Off <-> DFlash2 <-> MTP` keep 100% base `.sm75pack` cache hit!).
pub(super) fn try_hydrate_qwen4_mtp_sidecar(
    spec: &ModelPackSpec,
    key: &ModelPackKey,
    rank: usize,
    runtime: &Arc<CudaRuntime>,
    stream: &CudaStream,
) -> Result<Option<(Vec<u8>, HashMap<String, LoadedGpuTensor>)>> {
    if pack_cache_disabled_from_env() || !PackCacheMode::from_env().allows_read() {
        return Ok(None);
    }
    let sidecar_path = spec.rank_mtp_sidecar_path(key, rank as u32);
    if !sidecar_path.is_file() {
        return Ok(None);
    }
    let hydrator = match ModelPackHydrator::open_and_validate(
        &sidecar_path,
        key.digest_sha256(),
        rank as u32,
        spec.topology,
    ) {
        Ok(h) => h,
        Err(err) => {
            tracing::warn!(
                rank,
                path = %sidecar_path.display(),
                error = %err,
                "ignoring stale or invalid Qwen4 .mtp.sm75pack sidecar; will rebuild from safetensors"
            );
            return Ok(None);
        }
    };
    let Some(meta_bytes) = hydrator.read_spec_meta_json("mtp4") else {
        return Ok(None);
    };
    let mut ring = default_pack_pinned_ring(runtime)?;
    let (mut gpu_map, stats, status) = hydrator.stream_all_to_gpu(runtime, &mut ring, stream)?;
    let spec_meta_key = format!("{SPEC_PACK_PREFIX}mtp4.meta.json");
    let _ = gpu_map.remove(&spec_meta_key);
    let mut spec_tensors = HashMap::new();
    for (k, v) in gpu_map.drain() {
        if k.starts_with(SPEC_PACK_PREFIX) {
            spec_tensors.insert(k, v);
        }
    }
    if rank == 0 {
        tracing::info!(
            rank,
            fp = %status.fingerprint_short,
            tensors = stats.tensors_loaded,
            mib = stats.bytes_transferred / (1024 * 1024),
            load_ms = format_args!("{:.1}", status.load_ms),
            "hydrated Qwen4 MTP4 weights from decoupled .mtp.sm75pack sidecar"
        );
    }
    Ok(Some((meta_bytes, spec_tensors)))
}

/// Deferred `.sm75pack` v2 commit plan holding ONLY lightweight immutable GPU weight descriptors
/// (~100 KiB host RAM) + serialized manifest JSON + optional decoupled `.mtp.sm75pack` sidecar
/// entries so startup `/health` readiness NEVER blocks on writing 36+ GiB to NVMe.
pub(super) struct Qwen4PackCommitPlan {
    spec: ModelPackSpec,
    key: ModelPackKey,
    pack_cache_mode: String,
    rank: usize,
    device_id: i32,
    runtime: Arc<CudaRuntime>,
    write_base: bool,
    gpu_tensors: Vec<PackGpuTensorDesc>,
    captured_spec_entries: Vec<CapturedPackEntry>,
    manifest_meta_json: Vec<u8>,
    total_payload_bytes: u64,
    has_spec_mtp4: bool,
    dual_fp16_count: usize,
}

impl Qwen4PackCommitPlan {
    #[inline]
    pub(super) fn total_payload_bytes(&self) -> u64 {
        self.total_payload_bytes
    }

    /// Execute this pack commit synchronously (used only when `SM75_PACK_ASYNC_COMMIT=0`).
    pub(super) fn execute_sync(self) -> Result<u64> {
        let rank = self.rank;
        let has_spec_mtp4 = self.has_spec_mtp4;
        let dual_fp16_entries = self.dual_fp16_count;
        let local_cancel = Arc::new(AtomicBool::new(false));
        let bytes = write_qwen4_pack_plan_to_disk(self, &local_cancel)?;
        if rank == 0 {
            tracing::info!(
                rank,
                async_commit = false,
                committed_mib = bytes / (1024 * 1024),
                has_spec_mtp4,
                dual_fp16_entries,
                "committed Qwen4 .sm75pack v2 cache synchronously"
            );
        }
        Ok(bytes)
    }

    /// Spawn a true post-ready background committer thread owned by `Qwen4PackCommitHandle`
    /// that waits indefinitely for `/health` readiness when the engine ready gate is armed,
    /// serializes 1 rank at a time to avoid NVMe/PCIe contention, deduplicates `DP=2` sibling
    /// writes, copies immutable GPU weights on a dedicated non-blocking stream into a single
    /// reusable bounce buffer, and aborts cleanly in `< 500 ms` (deleting `.tmp-*`) on SIGTERM
    /// or runner drop.
    pub(super) fn spawn_post_ready_commit(self) -> Result<Qwen4PackCommitHandle> {
        let rank = self.rank;
        let total_bytes = self.total_payload_bytes;
        let has_spec_mtp4 = self.has_spec_mtp4;
        let dual_fp16_entries = self.dual_fp16_count;
        let cancel_flag = Arc::new(AtomicBool::new(false));
        let cancel_bg = Arc::clone(&cancel_flag);
        let owned_guard = register_owned_pack_commit_guard();
        let handle = std::thread::Builder::new()
            .name(format!("sm75-pack-postready-r{rank}"))
            .spawn(move || {
                let _owned_guard = owned_guard;
                // Wait indefinitely until KV alloc + CUDA Graph warmup finish and engine is ready
                // (or global/local cancellation fires). Never auto-proceed mid-startup!
                if !wait_for_engine_ready_or_local_cancel(&cancel_bg) {
                    tracing::debug!(
                        rank,
                        "aborted deferred Qwen4 .sm75pack commit before ready gate"
                    );
                    return;
                }
                // Serialize 1 rank at a time so NVMe write bandwidth & PCIe DMA stay smooth and
                // peak host RAM stays bounded to one single reusable bounce buffer.
                let Some(_slot_guard) = acquire_pack_commit_slot_with_cancel(&cancel_bg) else {
                    tracing::debug!(
                        rank,
                        "aborted deferred Qwen4 .sm75pack commit while waiting for writer slot"
                    );
                    return;
                };
                match write_qwen4_pack_plan_to_disk(self, &cancel_bg) {
                    Ok(_) => {}
                    Err(err) => {
                        if is_pack_commit_cancelled() || cancel_bg.load(Ordering::Acquire) {
                            tracing::info!(
                                rank,
                                "aborted in-flight Qwen4 .sm75pack commit cleanly on shutdown"
                            );
                        } else {
                            tracing::warn!(
                                rank,
                                error = %err,
                                "background post-ready Qwen4 .sm75pack commit failed"
                            );
                        }
                    }
                }
            })
            .map_err(|e| {
                Sm75Error::Loader(format!(
                    "failed to spawn post-ready .sm75pack commit thread for rank {rank}: {e}"
                ))
            })?;
        if rank == 0 {
            tracing::info!(
                rank,
                async_commit = true,
                deferred_mib = total_bytes / (1024 * 1024),
                has_spec_mtp4,
                dual_fp16_entries,
                "scheduled post-ready non-blocking Qwen4 .sm75pack v2 commit"
            );
        }
        Ok(Qwen4PackCommitHandle {
            rank,
            cancel_flag,
            join_handle: Some(handle),
        })
    }
}

fn push_dev_buf_desc_len(
    out: &mut Vec<PackGpuTensorDesc>,
    name: String,
    buf: &DeviceBuffer,
    byte_len: usize,
    dtype: SafeDType,
    precision: LayerPrecision,
    repacked_for_sm75: bool,
    quant_kind: &str,
) {
    let clamped_len = byte_len.min(buf.len());
    let elem_b = dtype.element_bytes().max(1);
    out.push(PackGpuTensorDesc {
        name,
        device_addr: buf.device_addr(),
        byte_len: clamped_len,
        dtype,
        shape: vec![clamped_len / elem_b],
        precision,
        repacked_for_sm75,
        meta: PackEntryMeta {
            bs_is_humming_layout: false,
            scale2: None,
            sqnr_fallback_flags: 0,
            failed_experts: Vec::new(),
            quant_kind: quant_kind.to_string(),
        },
        validate_finite_f32: false,
    });
}

fn push_dev_buf_desc(
    out: &mut Vec<PackGpuTensorDesc>,
    name: String,
    buf: &DeviceBuffer,
    dtype: SafeDType,
    precision: LayerPrecision,
    repacked_for_sm75: bool,
    quant_kind: &str,
) {
    push_dev_buf_desc_len(
        out,
        name,
        buf,
        buf.len(),
        dtype,
        precision,
        repacked_for_sm75,
        quant_kind,
    );
}

fn push_dense_weight_descs(
    out: &mut Vec<PackGpuTensorDesc>,
    dense_kinds: &mut HashMap<String, DensePackKind>,
    key: &str,
    w: &DenseLinearWeight,
) -> Result<()> {
    match w {
        DenseLinearWeight::Fp16(buf) => {
            dense_kinds.insert(key.to_string(), DensePackKind::Fp16);
            push_dev_buf_desc(
                out,
                key.to_string(),
                buf,
                SafeDType::F16,
                LayerPrecision::Fp16,
                false,
                "fp16",
            );
            Ok(())
        }
        DenseLinearWeight::Int8W8A8(flat) => {
            if flat.n == 0 || flat.k == 0 || flat.k % INT8_GROUP_SIZE != 0 {
                return Err(Sm75Error::InvalidConfig(format!(
                    "invalid INT8 Group128 shape for '{key}': n={}, k={}",
                    flat.n, flat.k
                )));
            }
            let has_pc = flat.cublaslt_per_ch.is_some();
            dense_kinds.insert(
                key.to_string(),
                DensePackKind::W8A8 {
                    n: flat.n,
                    k: flat.k,
                    bs_is_humming: flat.bs_is_humming_layout,
                    has_cublaslt_pc: has_pc,
                },
            );
            let k_packs = flat.k / INT8_PACK_K;
            let num_groups = flat.k / INT8_GROUP_SIZE;
            out.push(PackGpuTensorDesc {
                name: format!("{key}.qweight_flat"),
                device_addr: flat.qweight_flat.device_addr(),
                byte_len: flat.qweight_flat.len(),
                dtype: SafeDType::I8,
                shape: vec![k_packs, flat.n, INT8_PACK_K],
                precision: LayerPrecision::Fp8,
                repacked_for_sm75: true,
                meta: PackEntryMeta {
                    bs_is_humming_layout: flat.bs_is_humming_layout,
                    scale2: None,
                    sqnr_fallback_flags: 0,
                    failed_experts: Vec::new(),
                    quant_kind: "int8_g128_flat".to_string(),
                },
                validate_finite_f32: false,
            });
            out.push(PackGpuTensorDesc {
                name: format!("{key}.w_scale"),
                device_addr: flat.w_scale.device_addr(),
                byte_len: flat.w_scale.len(),
                dtype: SafeDType::F32,
                shape: vec![num_groups, flat.n],
                precision: LayerPrecision::Fp32,
                repacked_for_sm75: true,
                meta: PackEntryMeta {
                    bs_is_humming_layout: flat.bs_is_humming_layout,
                    scale2: None,
                    sqnr_fallback_flags: 0,
                    failed_experts: Vec::new(),
                    quant_kind: "int8_g128_scale".to_string(),
                },
                validate_finite_f32: false,
            });
            if let Some(ref pc) = flat.cublaslt_per_ch {
                push_dev_buf_desc(
                    out,
                    format!("{key}.cublaslt_q"),
                    &pc.qweight_rowmajor,
                    SafeDType::U8,
                    LayerPrecision::Fp16,
                    false,
                    "int8_pc_rm",
                );
                push_dev_buf_desc(
                    out,
                    format!("{key}.cublaslt_s"),
                    &pc.w_scale_ch,
                    SafeDType::F32,
                    LayerPrecision::Fp16,
                    false,
                    "int8_pc_s",
                );
            }
            Ok(())
        }
        DenseLinearWeight::Int8W8A16(flat) => {
            if flat.n == 0 || flat.k == 0 || flat.k % INT8_GROUP_SIZE != 0 {
                return Err(Sm75Error::InvalidConfig(format!(
                    "invalid INT8 Group128 shape for '{key}': n={}, k={}",
                    flat.n, flat.k
                )));
            }
            dense_kinds.insert(
                key.to_string(),
                DensePackKind::W8A16 {
                    n: flat.n,
                    k: flat.k,
                    bs_is_humming: flat.bs_is_humming_layout,
                },
            );
            let k_packs = flat.k / INT8_PACK_K;
            let num_groups = flat.k / INT8_GROUP_SIZE;
            out.push(PackGpuTensorDesc {
                name: format!("{key}.qweight_flat"),
                device_addr: flat.qweight_flat.device_addr(),
                byte_len: flat.qweight_flat.len(),
                dtype: SafeDType::I8,
                shape: vec![k_packs, flat.n, INT8_PACK_K],
                precision: LayerPrecision::Fp8,
                repacked_for_sm75: true,
                meta: PackEntryMeta {
                    bs_is_humming_layout: flat.bs_is_humming_layout,
                    scale2: None,
                    sqnr_fallback_flags: 0,
                    failed_experts: Vec::new(),
                    quant_kind: "int8_g128_flat".to_string(),
                },
                validate_finite_f32: false,
            });
            out.push(PackGpuTensorDesc {
                name: format!("{key}.w_scale"),
                device_addr: flat.w_scale.device_addr(),
                byte_len: flat.w_scale.len(),
                dtype: SafeDType::F32,
                shape: vec![num_groups, flat.n],
                precision: LayerPrecision::Fp32,
                repacked_for_sm75: true,
                meta: PackEntryMeta {
                    bs_is_humming_layout: flat.bs_is_humming_layout,
                    scale2: None,
                    sqnr_fallback_flags: 0,
                    failed_experts: Vec::new(),
                    quant_kind: "int8_g128_scale".to_string(),
                },
                validate_finite_f32: false,
            });
            Ok(())
        }
    }
}

fn push_nvfp4_moe_descs(
    out: &mut Vec<PackGpuTensorDesc>,
    base_name: &str,
    repacked: &DeviceBuffer,
    scale: &DeviceBuffer,
    scale2: &DeviceBuffer,
    vec4: Option<&DeviceBuffer>,
    scale_vec4: Option<&DeviceBuffer>,
) {
    out.push(PackGpuTensorDesc {
        name: format!("{base_name}.weight"),
        device_addr: repacked.device_addr(),
        byte_len: repacked.len(),
        dtype: SafeDType::U8,
        shape: vec![repacked.len()],
        precision: LayerPrecision::Nvfp4,
        repacked_for_sm75: true,
        meta: PackEntryMeta {
            bs_is_humming_layout: true,
            scale2: Some(1.0),
            sqnr_fallback_flags: 0,
            failed_experts: Vec::new(),
            quant_kind: "nvfp4_humming".to_string(),
        },
        validate_finite_f32: false,
    });
    out.push(PackGpuTensorDesc {
        name: format!("{base_name}.weight_scale"),
        device_addr: scale.device_addr(),
        byte_len: scale.len(),
        dtype: SafeDType::F8E4M3,
        shape: vec![scale.len()],
        precision: LayerPrecision::Nvfp4,
        repacked_for_sm75: true,
        meta: PackEntryMeta {
            bs_is_humming_layout: true,
            scale2: Some(1.0),
            sqnr_fallback_flags: 0,
            failed_experts: Vec::new(),
            quant_kind: "nvfp4_scale_humming".to_string(),
        },
        validate_finite_f32: false,
    });
    out.push(PackGpuTensorDesc {
        name: format!("{base_name}.weight_scale_2"),
        device_addr: scale2.device_addr(),
        byte_len: scale2.len(),
        dtype: SafeDType::F32,
        shape: vec![scale2.len() / 4],
        precision: LayerPrecision::Fp32,
        repacked_for_sm75: false,
        meta: PackEntryMeta {
            bs_is_humming_layout: false,
            scale2: Some(1.0),
            sqnr_fallback_flags: 0,
            failed_experts: Vec::new(),
            quant_kind: "nvfp4_scale2_vec".to_string(),
        },
        validate_finite_f32: true,
    });
    if let Some(v4) = vec4 {
        out.push(PackGpuTensorDesc {
            name: format!("{base_name}.weight_vec4"),
            device_addr: v4.device_addr(),
            byte_len: v4.len(),
            dtype: SafeDType::U8,
            shape: vec![v4.len()],
            precision: LayerPrecision::Nvfp4,
            repacked_for_sm75: true,
            meta: PackEntryMeta {
                bs_is_humming_layout: true,
                scale2: Some(1.0),
                sqnr_fallback_flags: 0,
                failed_experts: Vec::new(),
                quant_kind: "nvfp4_vec4".to_string(),
            },
            validate_finite_f32: false,
        });
    }
    if let Some(sv4) = scale_vec4 {
        push_dev_buf_desc(
            out,
            format!("{base_name}.weight_scale_vec4"),
            sv4,
            SafeDType::U8,
            LayerPrecision::Nvfp4,
            true,
            "nvfp4_scale_vec4",
        );
    }
}

fn write_qwen4_pack_plan_to_disk(
    plan: Qwen4PackCommitPlan,
    local_cancel: &Arc<AtomicBool>,
) -> Result<u64> {
    let is_cancelled = || is_pack_commit_cancelled() || local_cancel.load(Ordering::Acquire);
    if is_cancelled() {
        return Err(Sm75Error::Loader(format!(
            "rank {} Qwen4 .sm75pack commit cancelled",
            plan.rank
        )));
    }
    let allows_read = PackCacheMode::parse(Some(&plan.pack_cache_mode)).allows_read();
    let mut committed_total = 0u64;

    // 1. Commit decoupled base pack (`rank<N>-<fp>.sm75pack`, zero `spec.*` entries).
    // [P1-3] Under DP=2, sibling islands share identical target rank-`r` `.sm75pack` keys.
    // After acquiring the serialized commit slot, do a fast header-only existence check so
    // Island 1 skips a redundant 36 GiB D2H + NVMe rewrite once Island 0 has already committed.
    if plan.write_base {
        let base_exists = allows_read
            && ModelPackHydrator::try_open_for_spec(&plan.spec, &plan.key, plan.rank as u32)
                .ok()
                .flatten()
                .is_some();
        if base_exists {
            tracing::info!(
                rank = plan.rank,
                fp = %plan.key.short_hex(),
                "skipping redundant Qwen4 base .sm75pack commit (already committed by sibling DP island)"
            );
        } else {
            let base_bytes: u64 = plan
                .gpu_tensors
                .iter()
                .fold(plan.manifest_meta_json.len() as u64, |acc, d| {
                    acc.saturating_add(d.byte_len as u64)
                });
            let est_bytes = base_bytes.max(64 * 1024 * 1024);
            if plan.rank == 0 {
                check_disk_space_for_tp(&plan.spec.cache_dir, est_bytes, plan.spec.topology.tp)?;
            }
            let preflight_bytes = if plan.rank == 0 {
                scaled_pack_required_bytes(est_bytes, plan.spec.topology.tp)
            } else {
                est_bytes
            };
            if let Some(builder) = ModelPackBuilder::try_begin_for_spec(
                &plan.spec,
                &plan.key,
                plan.rank as u32,
                preflight_bytes,
            )? {
                let mut builder = builder.with_cancel_flag(Arc::clone(local_cancel));

                plan.runtime.set_device(plan.device_id)?;
                let copy_stream = plan.runtime.create_stream()?;
                const D2H_CHUNK_BYTES: usize = 32 * 1024 * 1024;
                let mut bounce: Vec<u8> = Vec::new();

                for desc in &plan.gpu_tensors {
                    if is_cancelled() {
                        drop(builder);
                        return Err(Sm75Error::Loader(format!(
                            "rank {} Qwen4 .sm75pack commit cancelled",
                            plan.rank
                        )));
                    }
                    bounce.resize(desc.byte_len, 0u8);
                    let mut off = 0usize;
                    while off < desc.byte_len {
                        if is_cancelled() {
                            drop(builder);
                            return Err(Sm75Error::Loader(format!(
                                "rank {} Qwen4 .sm75pack commit cancelled during D2H",
                                plan.rank
                            )));
                        }
                        let take = (desc.byte_len - off).min(D2H_CHUNK_BYTES);
                        let src_ptr = (desc.device_addr as usize + off) as *const c_void;
                        unsafe {
                            plan.runtime.memcpy_d2h_async(
                                &mut bounce[off..off + take],
                                src_ptr,
                                &copy_stream,
                            )?;
                        }
                        copy_stream.synchronize()?;
                        off += take;
                    }
                    if desc.validate_finite_f32 {
                        if bounce.len() % 4 != 0
                            || bounce
                                .chunks_exact(4)
                                .any(|c| !f32::from_le_bytes([c[0], c[1], c[2], c[3]]).is_finite())
                        {
                            drop(builder);
                            return Err(Sm75Error::InvalidConfig(format!(
                                "non-finite element in NVFP4 scale2_vec for '{}'",
                                desc.name
                            )));
                        }
                    }
                    builder.write_raw_tensor(&PackTensorInput {
                        name: desc.name.clone(),
                        dtype: desc.dtype,
                        shape: desc.shape.clone(),
                        precision: desc.precision,
                        repacked_for_sm75: desc.repacked_for_sm75,
                        bs_is_humming_layout: desc.meta.bs_is_humming_layout,
                        scale2: desc.meta.scale2,
                        sqnr_fallback_flags: desc.meta.sqnr_fallback_flags,
                        failed_experts: desc.meta.failed_experts.clone(),
                        quant_kind: desc.meta.quant_kind.clone(),
                        data: &bounce,
                    })?;
                }
                drop(bounce);
                drop(copy_stream);

                if is_cancelled() {
                    drop(builder);
                    return Err(Sm75Error::Loader(format!(
                        "rank {} Qwen4 .sm75pack commit cancelled before manifest meta",
                        plan.rank
                    )));
                }
                builder.write_raw_tensor(&PackTensorInput {
                    name: QWEN4_PACK_META_ENTRY.to_string(),
                    dtype: SafeDType::U8,
                    shape: vec![plan.manifest_meta_json.len()],
                    precision: LayerPrecision::Fp16,
                    repacked_for_sm75: true,
                    bs_is_humming_layout: false,
                    scale2: None,
                    sqnr_fallback_flags: 0,
                    failed_experts: Vec::new(),
                    quant_kind: "qwen4_pack_meta_v1".to_string(),
                    data: &plan.manifest_meta_json,
                })?;

                if is_cancelled() {
                    drop(builder);
                    return Err(Sm75Error::Loader(format!(
                        "rank {} Qwen4 .sm75pack commit cancelled before atomic commit",
                        plan.rank
                    )));
                }
                let info = builder.commit()?;
                let fp_short = info.fingerprint_short();
                committed_total = committed_total.saturating_add(info.file_bytes);
                tracing::info!(
                    rank = plan.rank,
                    fp = %fp_short,
                    entries = info.entries_written,
                    pack_mib = info.file_bytes / (1024 * 1024),
                    elapsed_ms = format_args!("{:.1}", info.elapsed_ms),
                    path = %info.path.display(),
                    "committed Qwen4 base .sm75pack v2 cache"
                );
            }
        }
    }

    // 2. Commit decoupled MTP sidecar (`rank<N>-<fp>.mtp.sm75pack`) when MTP4 is active.
    if !plan.captured_spec_entries.is_empty() && !is_cancelled() {
        let sidecar_path = plan.spec.rank_mtp_sidecar_path(&plan.key, plan.rank as u32);
        let sidecar_exists = allows_read
            && sidecar_path.is_file()
            && ModelPackHydrator::open_and_validate(
                &sidecar_path,
                plan.key.digest_sha256(),
                plan.rank as u32,
                plan.spec.topology,
            )
            .is_ok();
        if sidecar_exists {
            tracing::info!(
                rank = plan.rank,
                fp = %plan.key.short_hex(),
                "skipping redundant Qwen4 .mtp.sm75pack sidecar commit (already committed)"
            );
        } else {
            let sidecar_bytes: u64 = plan
                .captured_spec_entries
                .iter()
                .fold(0u64, |acc, e| acc.saturating_add(e.data.len() as u64))
                .max(16 * 1024 * 1024);
            if let Some(builder) = ModelPackBuilder::try_begin_mtp_sidecar_for_spec(
                &plan.spec,
                &plan.key,
                plan.rank as u32,
                sidecar_bytes,
            )? {
                let mut builder = builder.with_cancel_flag(Arc::clone(local_cancel));
                for entry in &plan.captured_spec_entries {
                    if is_cancelled() {
                        drop(builder);
                        return Err(Sm75Error::Loader(format!(
                            "rank {} Qwen4 .mtp.sm75pack commit cancelled during write",
                            plan.rank
                        )));
                    }
                    builder.write_raw_tensor(&PackTensorInput {
                        name: entry.name.clone(),
                        dtype: entry.dtype,
                        shape: entry.shape.clone(),
                        precision: entry.precision,
                        repacked_for_sm75: entry.repacked_for_sm75,
                        bs_is_humming_layout: entry.meta.bs_is_humming_layout,
                        scale2: entry.meta.scale2,
                        sqnr_fallback_flags: entry.meta.sqnr_fallback_flags,
                        failed_experts: entry.meta.failed_experts.clone(),
                        quant_kind: entry.meta.quant_kind.clone(),
                        data: &entry.data,
                    })?;
                }
                if is_cancelled() {
                    drop(builder);
                    return Err(Sm75Error::Loader(format!(
                        "rank {} Qwen4 .mtp.sm75pack commit cancelled before atomic commit",
                        plan.rank
                    )));
                }
                let info = builder.commit()?;
                committed_total = committed_total.saturating_add(info.file_bytes);
                tracing::info!(
                    rank = plan.rank,
                    fp = %info.fingerprint_short(),
                    entries = info.entries_written,
                    pack_mib = info.file_bytes / (1024 * 1024),
                    elapsed_ms = format_args!("{:.1}", info.elapsed_ms),
                    path = %info.path.display(),
                    "committed Qwen4 decoupled .mtp.sm75pack sidecar"
                );
            }
        }
    }

    let _ = host_malloc_trim();
    Ok(committed_total)
}

/// Prepare a sidecar-only post-ready commit plan for decoupled `rank<N>-<fp>.mtp.sm75pack`
/// when the base `.sm75pack` already hit cache (`Off -> MTP` toggle saves 36 GiB!).
#[allow(clippy::too_many_arguments)]
pub(super) fn prepare_qwen4_mtp_sidecar_commit_plan(
    spec: &ModelPackSpec,
    key: &ModelPackKey,
    rank: usize,
    device_id: i32,
    runtime: &Arc<CudaRuntime>,
    tp: usize,
    ep: usize,
    pack_cache_mode: &str,
    spec_drafter: &Qwen4SpecDrafterGpu,
) -> Result<Option<Qwen4PackCommitPlan>> {
    if pack_cache_disabled_from_env()
        || !PackCacheMode::from_env().allows_write()
        || !PackCacheMode::parse(Some(pack_cache_mode)).allows_write()
        || !spec_drafter.needs_mtp_multi_hidden()
    {
        return Ok(None);
    }
    let mut collector = AsyncPackWriter::in_memory_collector(rank as u32);
    let wrote = spec_drafter.write_to_pack(&mut collector, rank as u32, tp as u32, ep as u32)?;
    if !wrote {
        return Ok(None);
    }
    let captured_spec_entries = collector.into_captured_entries();
    let total_payload_bytes: u64 = captured_spec_entries
        .iter()
        .fold(0u64, |acc, e| acc.saturating_add(e.data.len() as u64));
    Ok(Some(Qwen4PackCommitPlan {
        spec: spec.clone(),
        key: key.clone(),
        pack_cache_mode: pack_cache_mode.to_string(),
        rank,
        device_id,
        runtime: Arc::clone(runtime),
        write_base: false,
        gpu_tensors: Vec::new(),
        captured_spec_entries,
        manifest_meta_json: Vec::new(),
        total_payload_bytes,
        has_spec_mtp4: true,
        dual_fp16_count: 0,
    }))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn prepare_qwen4_pack_commit_plan(
    spec: &ModelPackSpec,
    key: &ModelPackKey,
    rank: usize,
    device_id: i32,
    runtime: &Arc<CudaRuntime>,
    tp: usize,
    ep: usize,
    pack_cache_mode: &str,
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
    dual_fp16_dense: &HashMap<NativeFp8DenseKey, DeviceBuffer>,
    spec_drafter: &Qwen4SpecDrafterGpu,
    quant_summary: &Int8QuantSummary,
) -> Result<Option<Qwen4PackCommitPlan>> {
    if pack_cache_disabled_from_env()
        || !PackCacheMode::from_env().allows_write()
        || !PackCacheMode::parse(Some(pack_cache_mode)).allows_write()
    {
        return Ok(None);
    }

    let mut gpu_tensors: Vec<PackGpuTensorDesc> = Vec::with_capacity(layers.len() * 24 + 32);
    let mut dense_kinds = HashMap::<String, DensePackKind>::new();

    push_dev_buf_desc(
        &mut gpu_tensors,
        "embed_tokens".to_string(),
        embed_tokens,
        SafeDType::F16,
        LayerPrecision::Fp16,
        false,
        "fp16",
    );
    push_dense_weight_descs(&mut gpu_tensors, &mut dense_kinds, "lm_head_tp", lm_head_tp)?;
    if let Some(qpn) = lm_head_qpn4 {
        push_dev_buf_desc(
            &mut gpu_tensors,
            "lm_head_qpn4.qweight".to_string(),
            &qpn.qweight_qpn4,
            SafeDType::U8,
            LayerPrecision::Nvfp4,
            true,
            "int4_qpn4_g128",
        );
        push_dev_buf_desc(
            &mut gpu_tensors,
            "lm_head_qpn4.w_scale".to_string(),
            &qpn.w_scale_qpn4_fp16,
            SafeDType::F16,
            LayerPrecision::Fp16,
            true,
            "int4_qpn4_scale",
        );
    }

    let push_hc = |out: &mut Vec<PackGpuTensorDesc>,
                   dense_kinds: &mut HashMap<String, DensePackKind>,
                   pfx: &str,
                   hc: &HcBlockWeights|
     -> Result<bool> {
        push_dev_buf_desc(
            out,
            format!("{pfx}.hc_norm"),
            &hc.hc_norm,
            SafeDType::F16,
            LayerPrecision::Fp16,
            false,
            "fp16",
        );
        match &hc.weights {
            HcWeightRepr::FusedFp16 { w_down_inj, w_up } => {
                push_dev_buf_desc(
                    out,
                    format!("{pfx}.w_down_inj"),
                    w_down_inj,
                    SafeDType::F16,
                    LayerPrecision::Fp16,
                    false,
                    "fp16",
                );
                push_dev_buf_desc(
                    out,
                    format!("{pfx}.w_up"),
                    w_up,
                    SafeDType::F16,
                    LayerPrecision::Fp16,
                    false,
                    "fp16",
                );
                Ok(false)
            }
            HcWeightRepr::Split {
                w_down,
                w_inj,
                w_up,
            } => {
                push_dense_weight_descs(out, dense_kinds, &format!("{pfx}.w_down"), w_down)?;
                if let Some(ref inj) = w_inj {
                    push_dev_buf_desc(
                        out,
                        format!("{pfx}.w_inj"),
                        inj,
                        SafeDType::F16,
                        LayerPrecision::Fp16,
                        false,
                        "fp16",
                    );
                }
                push_dense_weight_descs(out, dense_kinds, &format!("{pfx}.w_up"), w_up)?;
                Ok(true)
            }
        }
    };

    let final_hc_is_split = push_hc(&mut gpu_tensors, &mut dense_kinds, "final_hc", final_hc_mixer)?;
    if let Some(ple) = ple_weights {
        push_dev_buf_desc(&mut gpu_tensors, "ple.key_val_proj".to_string(), &ple.key_val_proj, SafeDType::F16, LayerPrecision::Fp16, false, "fp16");
        push_dev_buf_desc(&mut gpu_tensors, "ple.norm_key".to_string(), &ple.norm_key, SafeDType::F16, LayerPrecision::Fp16, false, "fp16");
        push_dev_buf_desc(&mut gpu_tensors, "ple.norm_query".to_string(), &ple.norm_query, SafeDType::F16, LayerPrecision::Fp16, false, "fp16");
        push_dev_buf_desc(&mut gpu_tensors, "ple.norm_conv".to_string(), &ple.norm_conv, SafeDType::F16, LayerPrecision::Fp16, false, "fp16");
        push_dev_buf_desc(&mut gpu_tensors, "ple.conv1d".to_string(), &ple.conv1d, SafeDType::F16, LayerPrecision::Fp16, false, "fp16");
    }

    let mut layer_hc_split = Vec::with_capacity(layers.len());
    let mut layer_is_gdn = Vec::with_capacity(layers.len());
    let mut gdn_in_proj_kind = Vec::new();
    let mut qsa_meta = Vec::new();
    let mut moe_meta = Vec::with_capacity(layers.len());

    for (l, layer) in layers.iter().enumerate() {
        let a_sp = push_hc(&mut gpu_tensors, &mut dense_kinds, &format!("l{l}.attn_hc"), &layer.attn_hc)?;
        let m_sp = push_hc(&mut gpu_tensors, &mut dense_kinds, &format!("l{l}.mlp_hc"), &layer.mlp_hc)?;
        layer_hc_split.push((a_sp, m_sp));

        match &layer.attn {
            AttentionBlockWeights::Gdn { w, .. } => {
                layer_is_gdn.push(true);
                let pfx = format!("l{l}.gdn");
                match &w.in_proj {
                    GdnInProjWeights::FusedFp16 { in_proj_all } => {
                        gdn_in_proj_kind.push("fused_fp16".to_string());
                        push_dev_buf_desc(&mut gpu_tensors, format!("{pfx}.in_proj_all"), in_proj_all, SafeDType::F16, LayerPrecision::Fp16, false, "fp16");
                    }
                    GdnInProjWeights::FusedInt8 { in_proj_qkvz, in_proj_ab_fp16 } => {
                        gdn_in_proj_kind.push("fused_int8".to_string());
                        push_dense_weight_descs(&mut gpu_tensors, &mut dense_kinds, &format!("{pfx}.in_proj_qkvz"), in_proj_qkvz)?;
                        push_dev_buf_desc(&mut gpu_tensors, format!("{pfx}.in_proj_ab"), in_proj_ab_fp16, SafeDType::F16, LayerPrecision::Fp16, false, "fp16");
                    }
                    GdnInProjWeights::Split { in_proj_qkv, in_proj_z, in_proj_ab_fp16 } => {
                        gdn_in_proj_kind.push("split".to_string());
                        push_dense_weight_descs(&mut gpu_tensors, &mut dense_kinds, &format!("{pfx}.in_proj_qkv"), in_proj_qkv)?;
                        push_dense_weight_descs(&mut gpu_tensors, &mut dense_kinds, &format!("{pfx}.in_proj_z"), in_proj_z)?;
                        push_dev_buf_desc(&mut gpu_tensors, format!("{pfx}.in_proj_ab"), in_proj_ab_fp16, SafeDType::F16, LayerPrecision::Fp16, false, "fp16");
                    }
                }
                push_dev_buf_desc(&mut gpu_tensors, format!("{pfx}.conv1d"), &w.conv1d, SafeDType::F16, LayerPrecision::Fp16, false, "fp16");
                push_dev_buf_desc(&mut gpu_tensors, format!("{pfx}.a_log"), &w.a_log, SafeDType::F32, LayerPrecision::Fp32, false, "fp32");
                push_dev_buf_desc(&mut gpu_tensors, format!("{pfx}.dt_bias"), &w.dt_bias, SafeDType::F32, LayerPrecision::Fp32, false, "fp32");
                push_dev_buf_desc(&mut gpu_tensors, format!("{pfx}.norm_w"), &w.norm_w, SafeDType::F16, LayerPrecision::Fp16, false, "fp16");
                push_dense_weight_descs(&mut gpu_tensors, &mut dense_kinds, &format!("{pfx}.out_proj"), &w.out_proj)?;
            }
            AttentionBlockWeights::Qsa { w, .. } => {
                layer_is_gdn.push(false);
                let pfx = format!("l{l}.qsa");
                let (qkv_kind, has_idx_qk_fp16) = match &w.qkv {
                    QsaQkvWeights::FusedFp16 { qkv_proj } => {
                        push_dev_buf_desc(&mut gpu_tensors, format!("{pfx}.qkv_proj"), qkv_proj, SafeDType::F16, LayerPrecision::Fp16, false, "fp16");
                        ("fused_fp16".to_string(), false)
                    }
                    QsaQkvWeights::FusedInt8 { qkv_proj, index_qk_proj_fp16 } => {
                        push_dense_weight_descs(&mut gpu_tensors, &mut dense_kinds, &format!("{pfx}.qkv_proj"), qkv_proj)?;
                        if let Some(ref iqk) = index_qk_proj_fp16 {
                            push_dev_buf_desc(&mut gpu_tensors, format!("{pfx}.index_qk_fp16"), iqk, SafeDType::F16, LayerPrecision::Fp16, false, "fp16");
                        }
                        ("fused_int8".to_string(), index_qk_proj_fp16.is_some())
                    }
                    QsaQkvWeights::Split { q_proj, k_proj, v_proj, index_qk_proj_fp16 } => {
                        push_dense_weight_descs(&mut gpu_tensors, &mut dense_kinds, &format!("{pfx}.q_proj"), q_proj)?;
                        push_dense_weight_descs(&mut gpu_tensors, &mut dense_kinds, &format!("{pfx}.k_proj"), k_proj)?;
                        push_dense_weight_descs(&mut gpu_tensors, &mut dense_kinds, &format!("{pfx}.v_proj"), v_proj)?;
                        if let Some(ref iqk) = index_qk_proj_fp16 {
                            push_dev_buf_desc(&mut gpu_tensors, format!("{pfx}.index_qk_fp16"), iqk, SafeDType::F16, LayerPrecision::Fp16, false, "fp16");
                        }
                        ("split".to_string(), index_qk_proj_fp16.is_some())
                    }
                };
                push_dev_buf_desc(&mut gpu_tensors, format!("{pfx}.q_norm"), &w.q_norm, SafeDType::F16, LayerPrecision::Fp16, false, "fp16");
                push_dev_buf_desc(&mut gpu_tensors, format!("{pfx}.k_norm"), &w.k_norm, SafeDType::F16, LayerPrecision::Fp16, false, "fp16");
                push_dense_weight_descs(&mut gpu_tensors, &mut dense_kinds, &format!("{pfx}.o_proj"), &w.o_proj)?;
                let (has_indexer, has_q_ln, has_k_ln, idx_heads, idx_dim) = if let Some(ref idxw) = w.indexer {
                    if let Some(ref qln) = idxw.q_layernorm {
                        push_dev_buf_desc(&mut gpu_tensors, format!("{pfx}.q_ln"), qln, SafeDType::F16, LayerPrecision::Fp16, false, "fp16");
                    }
                    if let Some(ref kln) = idxw.k_layernorm {
                        push_dev_buf_desc(&mut gpu_tensors, format!("{pfx}.k_ln"), kln, SafeDType::F16, LayerPrecision::Fp16, false, "fp16");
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
        // Keep on-disk `.sm75pack` v2 `router_sg` strictly `[257, 2048]` (zero pack ABI change!);
        // hydration zero-pads rows 257..264 in GPU memory for 8-row HMMA alignment.
        let router_disk_bytes = layer
            .moe
            .router_and_shared_gate
            .len()
            .min(257 * QWEN4_HIDDEN_SIZE * 2);
        push_dev_buf_desc_len(
            &mut gpu_tensors,
            format!("{mpfx}.router_sg"),
            &layer.moe.router_and_shared_gate,
            router_disk_bytes,
            SafeDType::F16,
            LayerPrecision::Fp16,
            false,
            "fp16",
        );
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
                push_nvfp4_moe_descs(
                    &mut gpu_tensors,
                    &format!("layers.{l}.moe.w13"),
                    w13_repacked,
                    w13_scale,
                    w13_scale2,
                    w13_vec4.as_ref(),
                    w13_scale_vec4.as_ref(),
                );
                push_nvfp4_moe_descs(
                    &mut gpu_tensors,
                    &format!("layers.{l}.moe.w2"),
                    w2_repacked,
                    w2_scale,
                    w2_scale2,
                    w2_vec4.as_ref(),
                    w2_scale_vec4.as_ref(),
                );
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
                push_dev_buf_desc(&mut gpu_tensors, format!("{mpfx}.w13_q"), w13_qweight, SafeDType::I8, LayerPrecision::Fp8, true, "int8_g128_expert_flat");
                push_dev_buf_desc(&mut gpu_tensors, format!("{mpfx}.w13_s"), w13_scale, SafeDType::F32, LayerPrecision::Fp32, true, "int8_g128_expert_scale");
                if let (Some(w2q), Some(w2s)) = (w2_qweight, w2_scale) {
                    push_dev_buf_desc(&mut gpu_tensors, format!("{mpfx}.w2_q"), w2q, SafeDType::I8, LayerPrecision::Fp8, true, "int8_g128_expert_flat");
                    push_dev_buf_desc(&mut gpu_tensors, format!("{mpfx}.w2_s"), w2s, SafeDType::F32, LayerPrecision::Fp32, true, "int8_g128_expert_scale");
                }
                if let Some(w2f) = w2_fp16_only {
                    push_dev_buf_desc(&mut gpu_tensors, format!("{mpfx}.w2_fp16"), w2f, SafeDType::F16, LayerPrecision::Fp16, false, "fp16");
                }
                let mut fb13_ids = Vec::with_capacity(fallback_w13_fp16.len());
                for &(eid, ref buf) in fallback_w13_fp16 {
                    fb13_ids.push(eid);
                    push_dev_buf_desc(&mut gpu_tensors, format!("{mpfx}.fb_w13.{eid}"), buf, SafeDType::F16, LayerPrecision::Fp16, false, "fp16");
                }
                let mut fb2_ids = Vec::with_capacity(fallback_w2_fp16.len());
                for &(eid, ref buf) in fallback_w2_fp16 {
                    fb2_ids.push(eid);
                    push_dev_buf_desc(&mut gpu_tensors, format!("{mpfx}.fb_w2.{eid}"), buf, SafeDType::F16, LayerPrecision::Fp16, false, "fp16");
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
        push_dense_weight_descs(&mut gpu_tensors, &mut dense_kinds, &format!("{mpfx}.shared_w13"), &layer.moe.shared_w13)?;
        push_dense_weight_descs(&mut gpu_tensors, &mut dense_kinds, &format!("{mpfx}.shared_w2"), &layer.moe.shared_w2)?;
    }

    // Contract C-502: persist optional Dual-FP16 dense/shared caches & speculative MTP4 weights!
    // Skip redundant tag `FP8_DENSE_GDN_QKVZ` if both `QKV` and `Z` are also present (hydration
    // D2D-concats them on GPU), preserving zero disk bloat & 100% `.sm75pack` v2 compatibility.
    let mut dual_fp16_keys: Vec<(usize, u8)> = dual_fp16_dense
        .keys()
        .copied()
        .filter(|&(l, tag)| {
            !(tag == FP8_DENSE_GDN_QKVZ
                && dual_fp16_dense.contains_key(&(l, FP8_DENSE_GDN_QKV))
                && dual_fp16_dense.contains_key(&(l, FP8_DENSE_GDN_Z)))
        })
        .collect();
    dual_fp16_keys.sort_unstable();
    for &(layer_idx, tag) in &dual_fp16_keys {
        if let Some(buf) = dual_fp16_dense.get(&(layer_idx, tag)) {
            push_dev_buf_desc(
                &mut gpu_tensors,
                format!("{DUAL_FP16_PACK_PREFIX}l{layer_idx}.t{tag}"),
                buf,
                SafeDType::F16,
                LayerPrecision::Fp16,
                false,
                "fp16",
            );
        }
    }

    let (has_spec_mtp4, captured_spec_entries) = if spec_drafter.needs_mtp_multi_hidden() {
        let mut collector = AsyncPackWriter::in_memory_collector(rank as u32);
        let wrote = spec_drafter.write_to_pack(&mut collector, rank as u32, tp as u32, ep as u32)?;
        (wrote, collector.into_captured_entries())
    } else {
        (false, Vec::new())
    };

    let dual_fp16_count = dual_fp16_keys.len();
    // Base `.sm75pack` stores ZERO `spec.*` entries (`has_spec_mtp4: false`); MTP4 weights live
    // in the decoupled `rank<N>-<fp>.mtp.sm75pack` sidecar sharing the exact base fingerprint!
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
        quant_summary: PackQuantSummary::from(quant_summary),
        dual_fp16_keys,
        has_spec_mtp4: false,
    };
    let manifest_meta_json = serialize_json_finite(&manifest_meta)?;

    let mut total_payload_bytes: u64 = manifest_meta_json.len() as u64;
    for d in &gpu_tensors {
        total_payload_bytes = total_payload_bytes.saturating_add(d.byte_len as u64);
    }
    for e in &captured_spec_entries {
        total_payload_bytes = total_payload_bytes.saturating_add(e.data.len() as u64);
    }

    Ok(Some(Qwen4PackCommitPlan {
        spec: spec.clone(),
        key: key.clone(),
        pack_cache_mode: pack_cache_mode.to_string(),
        rank,
        device_id,
        runtime: Arc::clone(runtime),
        write_base: true,
        gpu_tensors,
        captured_spec_entries,
        manifest_meta_json,
        total_payload_bytes,
        has_spec_mtp4,
        dual_fp16_count,
    }))
}

