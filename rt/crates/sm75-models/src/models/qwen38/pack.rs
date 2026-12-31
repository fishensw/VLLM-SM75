//! Unified `.sm75pack` v2 serialization, V3 zero-churn keying, decoupled `.mtp.sm75pack`
//! sidecar support, post-ready cancellable commit, and warm GPU hydration for `Qwen3.8-27B`
//! (closing Drift D10 via `crate::common::pack_io::{PackLayoutFlags, PackQuantSummary,
//! pack_write_json_meta, pack_read_json_meta}` + `finite_f32` so `min_sqnr_db = f32::INFINITY`
//! NEVER corrupts warm pack loading!).

use super::config::Qwen38Config;
use super::weights::{
    Q38FullAttnLayerWeights, Q38GdnLayerWeights, Q38LayerWeights, Q38MixerWeights, Q38MlpWeights,
    Qwen38LinearWeight,
};
use crate::common::gemm::humming_int8_prefers_stream_k;
use crate::common::pack_io::{
    build_unified_pack_layout_flags, compute_model_pack_abi_u32, pack_read_json_meta,
    pack_take_buf, pack_write_buf_f16, pack_write_buf_f32, pack_write_dev_buf,
    pack_write_json_meta, PackQuantSummary,
};
use crate::common::weights::{
    upload_f32, CublasLtInt8PerChannel, DenseLinearWeight, HummingFp8LinearWeight, Int8FlatWeight,
    Int8QuantSummary, Nvfp4LinearWeight, CUBLASLT_INT8_PER_CH_SQNR_MIN_DB, FP8_BLOCK_SIZE,
};
use crate::context::env_int8_cublaslt_prefill;
use crate::spec::Qwen38SpecDrafterGpu;
use sm75_core::{PackCacheStatus, Result, Sm75Config, Sm75Error};
use sm75_cuda::{CudaRuntime, CudaStream, DeviceBuffer};
use sm75_loader::cache::{
    check_disk_space_for_tp, is_pure_fp16_quant, scaled_pack_required_bytes,
    PACK_WEIGHT_LAYOUT_VERSION,
};
use sm75_loader::model_pack::{
    acquire_pack_commit_slot_with_cancel, is_pack_commit_cancelled,
    register_owned_pack_commit_guard, wait_for_engine_ready_or_local_cancel, CapturedPackEntry,
};
use sm75_loader::{
    default_pack_pinned_ring, host_malloc_trim, pack_cache_disabled_from_env, AsyncPackWriter,
    LayerPrecision, LoadedGpuTensor, ModelPackBuilder, ModelPackHydrator, ModelPackKey,
    ModelPackSpec, Nvfp4PackedRecord, PackCacheMode, PackEntryMeta, PackTensorInput, SafeDType,
    INT8_GROUP_SIZE, SPEC_PACK_PREFIX,
};
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

/// Architecture-private [`PackLayoutFlags::arch_extra_bits`] flag isolating Qwen3.8 native
/// 1-byte Humming `FP8_E4M3` `.sm75pack` caches (~6.9 GiB/GPU) from legacy 13.5 GiB FP16 packs
/// without altering Qwen4, Muse-Glimmer, Qwen3.8-NVFP4, or Qwen3.8-INT8 cache fingerprints.
pub(crate) const Q38_PACK_ARCH_BIT_NATIVE_FP8_HUMMING: u16 = 1 << 0;

/// Build unified V3 [`ModelPackSpec`] for Qwen3.8 carrying canonical [`PackLayoutFlags`],
/// strictly gated on [`PACK_WEIGHT_LAYOUT_VERSION`] with ZERO `.so` binary byte-hashing,
/// canonicalized pure-FP16 quant knobs, and decoupled MTP sidecar (`include_spec_drafter = false`
/// so `Off <-> DSpark <-> MTP` achieve 100% base `.sm75pack` cache hit).
pub(crate) fn build_q38_pack_spec(
    config: &Sm75Config,
    has_humming_int8: bool,
    decode_w8a8: bool,
    native_fp8_humming: bool,
) -> ModelPackSpec {
    let pure_fp16 = is_pure_fp16_quant(config.dense_quant.as_str(), config.lm_head_quant.as_str());
    let arch_extra_bits = if native_fp8_humming {
        Q38_PACK_ARCH_BIT_NATIVE_FP8_HUMMING
    } else {
        0
    };
    let flags = build_unified_pack_layout_flags(
        PACK_WEIGHT_LAYOUT_VERSION,
        false, // skinny_vec4 (Qwen4 MoE only)
        false, // lm_head_qpn4
        !pure_fp16 && env_int8_cublaslt_prefill(),
        false, // dual_fp16_cache
        false, // decoupled `.mtp.sm75pack` sidecar: base pack never includes bit 12
        arch_extra_bits,
    );
    let mut spec = ModelPackSpec::from_config(
        config,
        compute_model_pack_abi_u32(flags),
        if pure_fp16 { false } else { has_humming_int8 },
        if pure_fp16 { false } else { decode_w8a8 },
    )
    .with_layout_flags(flags);
    if pure_fp16 {
        spec.dense_quant = "fp16".into();
        spec.lm_head_quant = "fp16".into();
        spec.int8_sqnr_min_db = 0.0;
    }
    spec
}

/// Per-full-attention-layer metadata persisted inside `.sm75pack` v2 (`q38.pack.meta.json`).
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize, PartialEq)]
pub(crate) struct Q38FullAttnPackMeta {
    pub(crate) is_gated_q: bool,
    #[serde(with = "sm75_loader::pack::finite_f32")]
    pub(crate) k_scale: f32,
    #[serde(with = "sm75_loader::pack::finite_f32")]
    pub(crate) v_scale: f32,
}

/// Rank-level structural metadata persisted inside `.sm75pack` v2 (`q38.pack.meta.json`)
/// with finite-safe `PackQuantSummary` (never emits JSON `null` for `f32::INFINITY`).
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize, PartialEq)]
pub(crate) struct Q38PackMeta {
    pub(crate) num_layers: usize,
    pub(crate) gdn_count: usize,
    pub(crate) attn_count: usize,
    pub(crate) any_gated_q: bool,
    pub(crate) any_plain_q: bool,
    pub(crate) full_attn_meta: Vec<Q38FullAttnPackMeta>,
    #[serde(default)]
    pub(crate) quantized_tensors: usize,
    #[serde(default)]
    pub(crate) w8a16_tensors: usize,
    #[serde(default)]
    pub(crate) fp16_fallback_tensors: usize,
    #[serde(default)]
    pub(crate) quant_summary: PackQuantSummary,
    #[serde(default)]
    pub(crate) spec_drafter_kind: Option<String>,
}

fn q38_pack_write_linear(
    writer: &mut AsyncPackWriter,
    name: &str,
    w: &Qwen38LinearWeight,
) -> Result<()> {
    match w {
        Qwen38LinearWeight::Nvfp4(nv) => {
            let mut wb_buf = vec![0u8; nv.repacked.len()];
            nv.repacked.copy_to_host(&mut wb_buf)?;
            let mut sb_buf = vec![0u8; nv.scale.len()];
            nv.scale.copy_to_host(&mut sb_buf)?;
            let mut s2_raw = vec![0u8; nv.scale2.len().max(4)];
            nv.scale2.copy_to_host(&mut s2_raw[..nv.scale2.len()])?;
            let raw_s2 = f32::from_le_bytes([s2_raw[0], s2_raw[1], s2_raw[2], s2_raw[3]]);
            let s2_val = if raw_s2.is_finite() { raw_s2 } else { 1.0 };
            let s2_slice = [s2_val];
            writer.write_nvfp4_bundle(
                name,
                &Nvfp4PackedRecord {
                    weight_repacked: &wb_buf,
                    weight_shape: vec![nv.shape_n, nv.shape_k],
                    scale_humming: &sb_buf,
                    scale_shape: vec![nv.shape_n, nv.shape_k / 16],
                    scale2: s2_val,
                    scale2_vec: Some(&s2_slice),
                    weight_vec4: None,
                    vec4_shape: None,
                },
            )
        }
        Qwen38LinearWeight::Fp8(fp8) => {
            let mut wb_buf = vec![0u8; fp8.repacked.len()];
            fp8.repacked.copy_to_host(&mut wb_buf)?;
            let mut sb_buf = vec![0u8; fp8.scale_f32.len()];
            fp8.scale_f32.copy_to_host(&mut sb_buf)?;
            writer.write_owned_tensor(
                format!("{name}.fp8_weight"),
                SafeDType::U8,
                vec![fp8.shape_n, fp8.shape_k],
                LayerPrecision::Fp8,
                true,
                PackEntryMeta {
                    bs_is_humming_layout: false,
                    scale2: None,
                    sqnr_fallback_flags: 0,
                    failed_experts: Vec::new(),
                    quant_kind: "humming_fp8_e4m3".to_string(),
                },
                wb_buf,
            )?;
            writer.write_owned_tensor(
                format!("{name}.fp8_scale"),
                SafeDType::F32,
                vec![fp8.shape_k / FP8_BLOCK_SIZE, fp8.shape_n / FP8_BLOCK_SIZE],
                LayerPrecision::Fp8,
                false,
                PackEntryMeta {
                    bs_is_humming_layout: false,
                    scale2: None,
                    sqnr_fallback_flags: 0,
                    failed_experts: Vec::new(),
                    quant_kind: "humming_fp8_bs".to_string(),
                },
                sb_buf,
            )
        }
        Qwen38LinearWeight::Dense(DenseLinearWeight::Fp16(buf)) => {
            pack_write_buf_f16(writer, name, buf)
        }
        Qwen38LinearWeight::Dense(DenseLinearWeight::Int8W8A8(flat)) => {
            let mut q_i8 = vec![0i8; flat.qweight_flat.len()];
            let mut s_f32 = vec![0f32; flat.w_scale.len() / 4];
            flat.qweight_flat
                .copy_to_host(bytemuck::cast_slice_mut(&mut q_i8))?;
            flat.w_scale
                .copy_to_host(bytemuck::cast_slice_mut(&mut s_f32))?;
            writer.write_int8_raw(
                name,
                &q_i8[..flat.n * flat.k],
                &s_f32[..(flat.k / INT8_GROUP_SIZE) * flat.n],
                flat.n,
                flat.k,
                None,
                flat.bs_is_humming_layout,
                0,
                Vec::new(),
            )?;
            if let Some(ref pc) = flat.cublaslt_per_ch {
                pack_write_dev_buf(
                    writer,
                    &format!("{name}.cublaslt_q"),
                    &pc.qweight_rowmajor,
                    SafeDType::U8,
                    LayerPrecision::Fp16,
                    false,
                    "int8_pc_rm",
                )?;
                pack_write_dev_buf(
                    writer,
                    &format!("{name}.cublaslt_s"),
                    &pc.w_scale_ch,
                    SafeDType::F32,
                    LayerPrecision::Fp16,
                    false,
                    "int8_pc_s",
                )?;
            }
            Ok(())
        }
        Qwen38LinearWeight::Dense(DenseLinearWeight::Int8W8A16(flat)) => {
            let mut q_i8 = vec![0i8; flat.qweight_flat.len()];
            let mut s_f32 = vec![0f32; flat.w_scale.len() / 4];
            flat.qweight_flat
                .copy_to_host(bytemuck::cast_slice_mut(&mut q_i8))?;
            flat.w_scale
                .copy_to_host(bytemuck::cast_slice_mut(&mut s_f32))?;
            writer.write_int8_raw(
                name,
                &q_i8[..flat.n * flat.k],
                &s_f32[..(flat.k / INT8_GROUP_SIZE) * flat.n],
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
        let s2_val = entry.scale2.filter(|v| v.is_finite()).unwrap_or(1.0);
        let repacked = pack_take_buf(tensors, &nvfp4_w)?;
        let scale = pack_take_buf(tensors, &nvfp4_s)?;
        let scale2_key = format!("{name}.weight_scale_2");
        let scale2 = if let Some(t2) = tensors.remove(&scale2_key) {
            t2.buffer
        } else {
            upload_f32(runtime, &[s2_val])?
        };
        return Ok(Qwen38LinearWeight::Nvfp4(Nvfp4LinearWeight {
            repacked,
            scale,
            scale2,
            scale2_host: s2_val,
            shape_n,
            shape_k,
        }));
    }

    let fp8_w = format!("{name}.fp8_weight");
    let fp8_s = format!("{name}.fp8_scale");
    if hydrator.has_tensor(&fp8_w) && hydrator.has_tensor(&fp8_s) {
        let entry = hydrator
            .entry(&fp8_w)
            .ok_or_else(|| Sm75Error::Loader(format!(".sm75pack missing entry '{fp8_w}'")))?;
        let shape_n = entry.shape.first().copied().unwrap_or(0);
        let shape_k = entry.shape.get(1).copied().unwrap_or(0);
        if shape_n == 0
            || shape_k == 0
            || (shape_n % FP8_BLOCK_SIZE) != 0
            || (shape_k % FP8_BLOCK_SIZE) != 0
        {
            return Err(Sm75Error::Loader(format!(
                ".sm75pack invalid Humming FP8 shape [{shape_n}, {shape_k}] for '{fp8_w}'"
            )));
        }
        let repacked = pack_take_buf(tensors, &fp8_w)?;
        let scale_f32 = pack_take_buf(tensors, &fp8_s)?;
        let expected_w_bytes = shape_n * shape_k;
        let expected_s_bytes = (shape_k / FP8_BLOCK_SIZE) * (shape_n / FP8_BLOCK_SIZE) * 4;
        if repacked.len() != expected_w_bytes || scale_f32.len() != expected_s_bytes {
            return Err(Sm75Error::Loader(format!(
                ".sm75pack Humming FP8 byte mismatch for '{name}': w={}B (exp {expected_w_bytes}B), s={}B (exp {expected_s_bytes}B)",
                repacked.len(),
                scale_f32.len()
            )));
        }
        return Ok(Qwen38LinearWeight::Fp8(HummingFp8LinearWeight {
            repacked,
            scale_f32,
            shape_n,
            shape_k,
        }));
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
        let qweight_flat = pack_take_buf(tensors, &i8_q)?;
        let w_scale = pack_take_buf(tensors, &i8_s)?;
        let pc_q_key = format!("{name}.cublaslt_q");
        let pc_s_key = format!("{name}.cublaslt_s");
        let cublaslt_per_ch = if !is_w8a16
            && hydrator.has_tensor(&pc_q_key)
            && hydrator.has_tensor(&pc_s_key)
        {
            Some(CublasLtInt8PerChannel {
                qweight_rowmajor: pack_take_buf(tensors, &pc_q_key)?,
                w_scale_ch: pack_take_buf(tensors, &pc_s_key)?,
                sqnr_db: CUBLASLT_INT8_PER_CH_SQNR_MIN_DB,
            })
        } else {
            None
        };
        let flat = Arc::new(Int8FlatWeight {
            qweight_flat,
            w_scale,
            n,
            k,
            bs_is_humming_layout,
            humming_supported: AtomicBool::new(has_humming_int8 && bs_is_humming_layout),
            humming_sk_supported: AtomicBool::new(
                has_humming_int8
                    && bs_is_humming_layout
                    && humming_int8_prefers_stream_k(n, k),
            ),
            cublaslt_per_ch,
        });
        return Ok(Qwen38LinearWeight::Dense(if is_w8a16 {
            DenseLinearWeight::Int8W8A16(flat)
        } else {
            DenseLinearWeight::Int8W8A8(flat)
        }));
    }

    let fp16_buf = pack_take_buf(tensors, name)?;
    Ok(Qwen38LinearWeight::Dense(DenseLinearWeight::Fp16(fp16_buf)))
}

pub(crate) struct Q38HydratedWeights {
    pub(crate) embed_tokens: DeviceBuffer,
    pub(crate) final_norm: DeviceBuffer,
    pub(crate) lm_head_tp: Qwen38LinearWeight,
    pub(crate) layers: Vec<Q38LayerWeights>,
    pub(crate) gdn_count: usize,
    pub(crate) attn_count: usize,
    pub(crate) any_gated_q: bool,
    pub(crate) any_plain_q: bool,
    pub(crate) quant_summary: Int8QuantSummary,
    pub(crate) status: PackCacheStatus,
    pub(crate) hydrated_spec_meta: Option<(String, Vec<u8>)>,
    pub(crate) hydrated_spec_tensors: HashMap<String, LoadedGpuTensor>,
}

pub(crate) fn try_hydrate_qwen38_from_pack(
    spec: &ModelPackSpec,
    key: &ModelPackKey,
    rank: u32,
    meta: &Qwen38Config,
    runtime: &Arc<CudaRuntime>,
    stream: &CudaStream,
    has_humming_int8: bool,
) -> Option<Q38HydratedWeights> {
    let hydrator = match ModelPackHydrator::try_open_for_spec(spec, key, rank) {
        Ok(Some(h)) => h,
        Ok(None) => return None,
        Err(err) => {
            tracing::warn!(rank, error = %err, "failed to probe Qwen3.8 .sm75pack; falling back to safetensors");
            return None;
        }
    };

    let pack_meta: Q38PackMeta = match pack_read_json_meta(&hydrator, "q38.pack.meta.json") {
        Ok(Some(m)) => m,
        Ok(None) => {
            tracing::warn!(rank, "Qwen3.8 .sm75pack missing q38.pack.meta.json; rebuilding");
            return None;
        }
        Err(err) => {
            tracing::warn!(rank, error = %err, "Qwen3.8 .sm75pack corrupt q38.pack.meta.json; rebuilding");
            return None;
        }
    };
    if pack_meta.num_layers != meta.num_layers {
        return None;
    }

    let mut pinned_ring = match default_pack_pinned_ring(runtime) {
        Ok(r) => r,
        Err(err) => {
            tracing::warn!(rank, error = %err, "failed to allocate PinnedRing for .sm75pack; rebuilding");
            return None;
        }
    };
    let (mut tensors, stats, status) =
        match hydrator.stream_all_to_gpu(runtime, &mut pinned_ring, stream) {
            Ok(res) => res,
            Err(err) => {
                tracing::warn!(rank, error = %err, "failed to stream Qwen3.8 .sm75pack to GPU; falling back");
                return None;
            }
        };
    let _ = tensors.remove("q38.pack.meta.json");

    let build_res = (|| -> Result<Q38HydratedWeights> {
        let embed_tokens = pack_take_buf(&mut tensors, "embed_tokens")?;
        let final_norm = pack_take_buf(&mut tensors, "final_norm")?;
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
            let input_layernorm = pack_take_buf(&mut tensors, &format!("l{l}.input_layernorm"))?;
            let post_attention_layernorm =
                pack_take_buf(&mut tensors, &format!("l{l}.post_attention_layernorm"))?;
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
                let q_norm = pack_take_buf(&mut tensors, &format!("l{l}.attn.q_norm"))?;
                let k_norm = pack_take_buf(&mut tensors, &format!("l{l}.attn.k_norm"))?;
                Q38MixerWeights::FullAttn {
                    attn_idx,
                    w: Q38FullAttnLayerWeights {
                        qkv_proj,
                        o_proj,
                        q_norm,
                        k_norm,
                        is_gated_q: fm.is_gated_q,
                        k_scale: if fm.k_scale.is_finite() && fm.k_scale > 0.0 {
                            fm.k_scale
                        } else {
                            1.0
                        },
                        v_scale: if fm.v_scale.is_finite() && fm.v_scale > 0.0 {
                            fm.v_scale
                        } else {
                            1.0
                        },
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
                let in_proj_ab = pack_take_buf(&mut tensors, &format!("l{l}.gdn.in_proj_ab"))?;
                let conv1d = pack_take_buf(&mut tensors, &format!("l{l}.gdn.conv1d"))?;
                let a_log = pack_take_buf(&mut tensors, &format!("l{l}.gdn.a_log"))?;
                let dt_bias = pack_take_buf(&mut tensors, &format!("l{l}.gdn.dt_bias"))?;
                let norm_w = pack_take_buf(&mut tensors, &format!("l{l}.gdn.norm_w"))?;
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

        let mut quant_summary = pack_meta.quant_summary.into_int8_quant_summary();
        if quant_summary.quantized_tensors == 0 && pack_meta.quantized_tensors > 0 {
            quant_summary.quantized_tensors = pack_meta.quantized_tensors;
            quant_summary.w8a16_tensors = pack_meta.w8a16_tensors;
            quant_summary.fp16_fallback_tensors = pack_meta.fp16_fallback_tensors;
        }

        // Prefer decoupled `rank<N>-<fp>.mtp.sm75pack` sidecar so toggling `Off <-> DSpark <-> MTP`
        // hits the exact same base `.sm75pack`, with fallback to legacy embedded `spec.*` entries.
        let mut hydrated_spec_meta = None;
        let mut hydrated_spec_tensors = HashMap::new();
        let sidecar_path = spec.rank_mtp_sidecar_path(key, rank);
        if sidecar_path.is_file() && PackCacheMode::from_env().allows_read() {
            if let Ok(sidecar_hydrator) = ModelPackHydrator::open_and_validate(
                &sidecar_path,
                key.digest_sha256(),
                rank,
                spec.topology,
            ) {
                let kind_opt = if sidecar_hydrator.has_spec_drafter_meta("q38_mtp") {
                    Some("q38_mtp")
                } else if sidecar_hydrator.has_spec_drafter_meta("mtp4") {
                    Some("mtp4")
                } else {
                    None
                };
                if let Some(kind) = kind_opt {
                    if let Some(meta_bytes) = sidecar_hydrator.read_spec_meta_json(kind) {
                        if let Ok((mut s_tensors, _, _)) =
                            sidecar_hydrator.stream_all_to_gpu(runtime, &mut pinned_ring, stream)
                        {
                            let meta_key = format!("{SPEC_PACK_PREFIX}{kind}.meta.json");
                            let _ = s_tensors.remove(&meta_key);
                            for (k, v) in s_tensors.drain() {
                                if k.starts_with(SPEC_PACK_PREFIX) {
                                    hydrated_spec_tensors.insert(k, v);
                                }
                            }
                            hydrated_spec_meta = Some((kind.to_string(), meta_bytes));
                        }
                    }
                }
            }
        }
        if hydrated_spec_meta.is_none() {
            if let Some(kind) = pack_meta.spec_drafter_kind.as_deref() {
                if matches!(kind, "q38_mtp" | "mtp4") {
                    if let Some(bytes) = hydrator.read_spec_meta_json(kind) {
                        let meta_key = format!("{SPEC_PACK_PREFIX}{kind}.meta.json");
                        let _ = tensors.remove(&meta_key);
                        for (k, v) in tensors.drain() {
                            if k.starts_with(SPEC_PACK_PREFIX) {
                                hydrated_spec_tensors.insert(k, v);
                            }
                        }
                        hydrated_spec_meta = Some((kind.to_string(), bytes));
                    }
                }
            }
        }

        tracing::info!(
            rank,
            fp = %status.fingerprint_short,
            tensors = stats.tensors_loaded,
            mib = stats.bytes_transferred / (1024 * 1024),
            load_ms = format_args!("{:.1}", status.load_ms),
            has_cached_spec = hydrated_spec_meta.is_some(),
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
            hydrated_spec_meta,
            hydrated_spec_tensors,
        })
    })();

    match build_res {
        Ok(h) => Some(h),
        Err(err) => {
            tracing::warn!(rank, error = %err, "incomplete Qwen3.8 .sm75pack hydration; falling back to safetensors");
            None
        }
    }
}

fn write_qwen38_collected_entries(
    spec: &ModelPackSpec,
    key: &ModelPackKey,
    rank: u32,
    pack_cache_mode: &str,
    est_bytes: u64,
    base_entries: Vec<CapturedPackEntry>,
    mtp_entries: Vec<CapturedPackEntry>,
    local_cancel: &Arc<AtomicBool>,
) -> Result<u64> {
    let is_cancelled = || is_pack_commit_cancelled() || local_cancel.load(Ordering::Acquire);
    if is_cancelled() {
        return Err(Sm75Error::Loader(format!(
            "rank {rank} Qwen3.8 .sm75pack commit cancelled"
        )));
    }
    let allows_read = PackCacheMode::parse(Some(pack_cache_mode)).allows_read();
    let mut committed_bytes = 0u64;

    // 1. Commit decoupled base pack (`rank<N>-<fp>.sm75pack`, zero `spec.*` entries).
    let base_already_exists = allows_read
        && ModelPackHydrator::try_open_for_spec(spec, key, rank)
            .ok()
            .flatten()
            .is_some();
    if !base_already_exists {
        if rank == 0 {
            check_disk_space_for_tp(&spec.cache_dir, est_bytes, spec.topology.tp)?;
        }
        let preflight_bytes = if rank == 0 {
            scaled_pack_required_bytes(est_bytes, spec.topology.tp)
        } else {
            est_bytes
        };
        if let Some(builder) =
            ModelPackBuilder::try_begin_for_spec(spec, key, rank, preflight_bytes)?
        {
            let mut builder = builder.with_cancel_flag(Arc::clone(local_cancel));
            for entry in base_entries {
                if is_cancelled() {
                    drop(builder);
                    return Err(Sm75Error::Loader(format!(
                        "rank {rank} Qwen3.8 .sm75pack commit cancelled during base write"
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
                    "rank {rank} Qwen3.8 .sm75pack commit cancelled before atomic commit"
                )));
            }
            let info = builder.commit()?;
            committed_bytes = committed_bytes.saturating_add(info.file_bytes);
            tracing::info!(
                rank,
                fp = %info.fingerprint_short(),
                entries = info.entries_written,
                pack_mib = info.file_bytes / (1024 * 1024),
                elapsed_ms = format_args!("{:.1}", info.elapsed_ms),
                path = %info.path.display(),
                "committed Qwen3.8-27B base .sm75pack v2 cache"
            );
        }
    } else {
        tracing::info!(
            rank,
            fp = %key.short_hex(),
            "skipping redundant Qwen3.8 base .sm75pack commit (already committed by sibling DP island)"
        );
    }

    // 2. Commit decoupled MTP sidecar (`rank<N>-<fp>.mtp.sm75pack`) when MTP is active.
    if !mtp_entries.is_empty() && !is_cancelled() {
        let sidecar_path = spec.rank_mtp_sidecar_path(key, rank);
        let sidecar_exists = allows_read
            && sidecar_path.is_file()
            && ModelPackHydrator::open_and_validate(
                &sidecar_path,
                key.digest_sha256(),
                rank,
                spec.topology,
            )
            .is_ok();
        if !sidecar_exists {
            let mtp_est: u64 = mtp_entries
                .iter()
                .fold(0u64, |acc, e| acc.saturating_add(e.data.len() as u64))
                .max(16 * 1024 * 1024);
            if let Some(builder) =
                ModelPackBuilder::try_begin_mtp_sidecar_for_spec(spec, key, rank, mtp_est)?
            {
                let mut builder = builder.with_cancel_flag(Arc::clone(local_cancel));
                for entry in mtp_entries {
                    if is_cancelled() {
                        drop(builder);
                        return Err(Sm75Error::Loader(format!(
                            "rank {rank} Qwen3.8 .mtp.sm75pack commit cancelled during write"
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
                        "rank {rank} Qwen3.8 .mtp.sm75pack commit cancelled before atomic commit"
                    )));
                }
                let info = builder.commit()?;
                committed_bytes = committed_bytes.saturating_add(info.file_bytes);
                tracing::info!(
                    rank,
                    fp = %info.fingerprint_short(),
                    entries = info.entries_written,
                    pack_mib = info.file_bytes / (1024 * 1024),
                    path = %info.path.display(),
                    "committed Qwen3.8-27B decoupled .mtp.sm75pack sidecar"
                );
            }
        }
    }

    let _ = host_malloc_trim();
    Ok(committed_bytes)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn try_write_qwen38_pack(
    spec: &ModelPackSpec,
    key: &ModelPackKey,
    rank: u32,
    pack_cache_mode: &str,
    async_commit: bool,
    embed_tokens: &DeviceBuffer,
    final_norm: &DeviceBuffer,
    lm_head_tp: &Qwen38LinearWeight,
    layers: &[Q38LayerWeights],
    spec_drafter: &Qwen38SpecDrafterGpu,
    gdn_count: usize,
    attn_count: usize,
    any_gated_q: bool,
    any_plain_q: bool,
    quant_summary: &Int8QuantSummary,
) -> u64 {
    if pack_cache_disabled_from_env()
        || !PackCacheMode::from_env().allows_write()
        || !PackCacheMode::parse(Some(pack_cache_mode)).allows_write()
        || is_pack_commit_cancelled()
    {
        return 0;
    }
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
            tracing::warn!(rank, error = %err, "skipping Qwen3.8 .sm75pack write (TP-scaled disk preflight)");
            return 0;
        }
    }

    let collect_res = (|| -> Result<(Vec<CapturedPackEntry>, Vec<CapturedPackEntry>)> {
        let mut writer = AsyncPackWriter::in_memory_collector(rank);

        pack_write_buf_f16(&mut writer, "embed_tokens", embed_tokens)?;
        pack_write_buf_f16(&mut writer, "final_norm", final_norm)?;
        q38_pack_write_linear(&mut writer, "lm_head_tp", lm_head_tp)?;

        for (l, layer) in layers.iter().enumerate() {
            pack_write_buf_f16(
                &mut writer,
                &format!("l{l}.input_layernorm"),
                &layer.input_layernorm,
            )?;
            pack_write_buf_f16(
                &mut writer,
                &format!("l{l}.post_attention_layernorm"),
                &layer.post_attention_layernorm,
            )?;
            match &layer.mixer {
                Q38MixerWeights::FullAttn { w, .. } => {
                    q38_pack_write_linear(
                        &mut writer,
                        &format!("l{l}.attn.qkv_proj"),
                        &w.qkv_proj,
                    )?;
                    q38_pack_write_linear(&mut writer, &format!("l{l}.attn.o_proj"), &w.o_proj)?;
                    pack_write_buf_f16(&mut writer, &format!("l{l}.attn.q_norm"), &w.q_norm)?;
                    pack_write_buf_f16(&mut writer, &format!("l{l}.attn.k_norm"), &w.k_norm)?;
                }
                Q38MixerWeights::Gdn { w, .. } => {
                    q38_pack_write_linear(
                        &mut writer,
                        &format!("l{l}.gdn.in_proj_qkvz"),
                        &w.in_proj_qkvz,
                    )?;
                    pack_write_buf_f16(
                        &mut writer,
                        &format!("l{l}.gdn.in_proj_ab"),
                        &w.in_proj_ab,
                    )?;
                    pack_write_buf_f16(&mut writer, &format!("l{l}.gdn.conv1d"), &w.conv1d)?;
                    pack_write_buf_f32(&mut writer, &format!("l{l}.gdn.a_log"), &w.a_log)?;
                    pack_write_buf_f32(&mut writer, &format!("l{l}.gdn.dt_bias"), &w.dt_bias)?;
                    pack_write_buf_f16(&mut writer, &format!("l{l}.gdn.norm_w"), &w.norm_w)?;
                    q38_pack_write_linear(
                        &mut writer,
                        &format!("l{l}.gdn.out_proj"),
                        &w.out_proj,
                    )?;
                }
            }
            q38_pack_write_linear(
                &mut writer,
                &format!("l{l}.mlp.gate_up_proj"),
                &layer.mlp.gate_up_proj,
            )?;
            q38_pack_write_linear(
                &mut writer,
                &format!("l{l}.mlp.down_proj"),
                &layer.mlp.down_proj,
            )?;
        }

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
        // Base `.sm75pack` stores ZERO `spec.*` entries so `Off <-> DSpark <-> MTP` share 100% cache!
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
            quant_summary: PackQuantSummary::from(quant_summary),
            spec_drafter_kind: None,
        };
        pack_write_json_meta(&mut writer, "q38.pack.meta.json", &pack_meta)?;
        let base_entries = writer.into_captured_entries();

        // Decoupled MTP sidecar (`rank<N>-<fp>.mtp.sm75pack`) when `SpecMode::Mtp` is active.
        let mtp_entries = if spec_drafter.needs_mtp_hidden() {
            let mut mtp_collector = AsyncPackWriter::in_memory_collector(rank);
            let _ = spec_drafter.write_to_pack(
                &mut mtp_collector,
                rank,
                spec.topology.tp,
                spec.topology.ep,
            )?;
            mtp_collector.into_captured_entries()
        } else {
            Vec::new()
        };
        Ok((base_entries, mtp_entries))
    })();

    let (base_entries, mtp_entries) = match collect_res {
        Ok(pair) => pair,
        Err(err) => {
            tracing::warn!(rank, error = %err, "best-effort Qwen3.8 .sm75pack staging failed");
            return 0;
        }
    };
    let total_bytes: u64 = base_entries
        .iter()
        .chain(mtp_entries.iter())
        .fold(0u64, |acc, e| acc.saturating_add(e.data.len() as u64));
    let has_mtp_sidecar = !mtp_entries.is_empty();

    if !async_commit {
        let local_cancel = Arc::new(AtomicBool::new(false));
        return match write_qwen38_collected_entries(
            spec,
            key,
            rank,
            pack_cache_mode,
            est_bytes.max(total_bytes),
            base_entries,
            mtp_entries,
            &local_cancel,
        ) {
            Ok(bytes) => bytes,
            Err(err) => {
                tracing::warn!(rank, error = %err, "synchronous Qwen3.8 .sm75pack commit failed");
                0
            }
        };
    }

    let spec_bg = spec.clone();
    let key_bg = key.clone();
    let mode_bg = pack_cache_mode.to_string();
    let est_bg = est_bytes.max(total_bytes);
    let local_cancel = Arc::new(AtomicBool::new(false));
    let cancel_bg = Arc::clone(&local_cancel);
    let owned_guard = register_owned_pack_commit_guard();
    match std::thread::Builder::new()
        .name(format!("sm75-q38-pack-postready-r{rank}"))
        .spawn(move || {
            let _owned_guard = owned_guard;
            if !wait_for_engine_ready_or_local_cancel(&cancel_bg) {
                tracing::debug!(
                    rank,
                    "aborted deferred Qwen3.8 .sm75pack commit before ready gate"
                );
                return;
            }
            let Some(_slot_guard) = acquire_pack_commit_slot_with_cancel(&cancel_bg) else {
                tracing::debug!(
                    rank,
                    "aborted deferred Qwen3.8 .sm75pack commit while waiting for writer slot"
                );
                return;
            };
            if let Err(err) = write_qwen38_collected_entries(
                &spec_bg,
                &key_bg,
                rank,
                &mode_bg,
                est_bg,
                base_entries,
                mtp_entries,
                &cancel_bg,
            ) {
                if is_pack_commit_cancelled() || cancel_bg.load(Ordering::Acquire) {
                    tracing::info!(
                        rank,
                        "aborted in-flight Qwen3.8 .sm75pack commit cleanly on shutdown"
                    );
                } else {
                    tracing::warn!(
                        rank,
                        error = %err,
                        "background post-ready Qwen3.8 .sm75pack commit failed"
                    );
                }
            }
        }) {
        Ok(_handle) => {
            if rank == 0 {
                tracing::info!(
                    rank,
                    async_commit = true,
                    has_mtp_sidecar,
                    deferred_mib = total_bytes / (1024 * 1024),
                    "scheduled post-ready cancellable Qwen3.8-27B .sm75pack v2 commit"
                );
            }
            total_bytes
        }
        Err(err) => {
            tracing::warn!(rank, error = %err, "failed to spawn post-ready Qwen3.8 .sm75pack thread");
            0
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use sm75_core::{DenseQuantMode, LmHeadQuantMode, ModelArch, QuantScheme};
    use sm75_loader::compute_model_pack_key;

    fn make_stub_safetensors_dir(tag: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "sm75_q38_fp8_pack_key_{tag}_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let hdr = br#"{"x":{"dtype":"F16","shape":[1],"data_offsets":[0,2]}}"#;
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&(hdr.len() as u64).to_le_bytes());
        bytes.extend_from_slice(hdr);
        bytes.extend_from_slice(&[0u8; 2]);
        std::fs::write(dir.join("model.safetensors"), &bytes).unwrap();
        dir
    }

    #[test]
    fn qwen38_native_fp8_pack_key_does_not_collide_with_legacy_fp16_or_int8() {
        let dir = make_stub_safetensors_dir("noncollision");
        let mut cfg_fp16 = Sm75Config::default();
        cfg_fp16.arch = ModelArch::Qwen38Dense27B;
        cfg_fp16.quant = QuantScheme::Fp8;
        cfg_fp16.model_path = dir.to_string_lossy().into_owned();
        cfg_fp16.dense_quant = DenseQuantMode::Fp16;
        cfg_fp16.lm_head_quant = LmHeadQuantMode::Fp16;
        cfg_fp16.topology.tp = 4;

        let spec_legacy_fp16 = build_q38_pack_spec(&cfg_fp16, false, false, false);
        let spec_native_fp8 = build_q38_pack_spec(&cfg_fp16, false, false, true);
        assert_eq!(
            spec_legacy_fp16.layout_flags.unwrap().arch_extra_bits,
            0
        );
        assert_eq!(
            spec_native_fp8.layout_flags.unwrap().arch_extra_bits,
            Q38_PACK_ARCH_BIT_NATIVE_FP8_HUMMING
        );

        let key_legacy_fp16 = compute_model_pack_key(&spec_legacy_fp16).unwrap();
        let key_native_fp8 = compute_model_pack_key(&spec_native_fp8).unwrap();
        assert_ne!(
            key_legacy_fp16.digest_sha256(),
            key_native_fp8.digest_sha256(),
            "native 1-byte FP8 pack key must never collide with legacy 13.5 GiB FP16 pack key"
        );

        let mut cfg_int8 = cfg_fp16.clone();
        cfg_int8.dense_quant = DenseQuantMode::Int8Group128;
        cfg_int8.lm_head_quant = LmHeadQuantMode::W8A16;
        let spec_int8 = build_q38_pack_spec(&cfg_int8, true, false, false);
        assert_eq!(spec_int8.layout_flags.unwrap().arch_extra_bits, 0);
        let key_int8 = compute_model_pack_key(&spec_int8).unwrap();
        assert_ne!(
            key_native_fp8.digest_sha256(),
            key_int8.digest_sha256(),
            "native 1-byte FP8 pack key must never collide with INT8 pack key"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }
}
