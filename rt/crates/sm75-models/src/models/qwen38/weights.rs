//! Weight representations, TP/DCP safetensors sharding loaders, NVFP4/INT8/FP16 linear
//! dispatchers, and self-contained Qwen3.8 Vision ViT loader built on `crate::common::weights`
//! and `crate::common::gemm`.

use super::config::{Qwen38Config, Q38_INT8_ACT_SCRATCH_MAX_ELEMS};
use crate::common::gemm::{
    humming_fp8_dense_kernel_available, humming_int8_prefers_stream_k, launch_dense_linear,
    launch_fp16_gemm, launch_humming_fp8_linear, launch_nvfp4_linear, q38_nvfp4_use_stream_k,
    Int8ActScratch,
};
use crate::common::vision_mrope::VisionEmbedMode;
use crate::common::weights::{
    concat_and_transpose_fp8_block128_scales, decode_cols_f16, decode_cols_host, decode_rows_f16,
    decode_rows_host, enqueue_humming_fp8_repack_deferred, fuse_nvfp4_w13_scales, load_full_f16,
    quantize_and_upload_dense_weight, read_scalar_f32_with_prefetch,
    repack_nvfp4_to_device_deferred, slice_fp8_block128_cols, slice_fp8_block128_rows,
    upload_bytes, upload_f16, upload_f32, DeferredSyncDrop, DenseLinearWeight,
    HummingFp8LinearWeight, Int8FlatWeight, Int8QuantSummary, Nvfp4LinearWeight, SharedLmHeadInt8,
    SlicedWeightHost, FP8_BLOCK_SIZE,
};
use crate::context::env_int8_cublaslt_prefill;
use crate::spec::SharedTargetLmHead;
use sm75_aot_sys::{Sm75AotLibrary, Sm75HummingRepackArgs};
use sm75_core::{DenseQuantMode, LmHeadQuantMode, Result, Sm75Error};
use sm75_cuda::{CublasHandle, CudaRuntime, CudaStream, DeviceBuffer, StaticArena};
use sm75_loader::quant_int8::{
    quantize_fp8_col_slice_to_int8_g128_flat, quantize_fp8_row_ranges_to_int8_g128_flat,
};
use sm75_loader::{
    should_never_quantize_tensor, transform_humming_nvfp4_weight_scale, PrefetchedLayerRaw,
    QuantConversionOutcome, RealCheckpointInspector, SafeDType, INT8_GROUP_SIZE,
};
use sm75_vision::{
    Qwen3VisionTransformer, VisionHostWeights, VisionLayerHostWeights, VisionMergerHostWeights,
    VisionWeightKeys, DEFAULT_VIT_ARENA_BYTES, MAX_VISION_IMAGES,
};
use std::ffi::c_void;
use std::sync::atomic::AtomicBool;
use std::sync::Arc;

/// Unified linear weight for `Qwen3.8-27B-FP8` (native 1-byte Humming `FP8_E4M3` default when
/// `int8_speed` is OFF, single-copy INT8 Group128 / W8A16 when ON, or FP16 fallback) and
/// `Qwen3.8-27B-NVFP4` (exact Humming `FP16xNVFP4` for MLP & `lm_head` + dense for GDN/Attn).
pub(crate) enum Qwen38LinearWeight {
    Dense(DenseLinearWeight),
    Fp8(HummingFp8LinearWeight),
    Nvfp4(Nvfp4LinearWeight),
}

impl Qwen38LinearWeight {
    #[inline]
    pub(crate) fn vram_bytes(&self) -> u64 {
        match self {
            Self::Dense(w) => w.vram_bytes() as u64,
            Self::Fp8(w) => w.vram_bytes() as u64,
            Self::Nvfp4(w) => w.vram_bytes() as u64,
        }
    }

    #[inline(always)]
    pub(crate) fn is_fp8(&self) -> bool {
        matches!(self, Self::Fp8(_))
    }

    #[inline(always)]
    pub(crate) fn as_int8_flat(&self) -> Option<&Int8FlatWeight> {
        match self {
            Self::Dense(w) => w.as_int8_flat(),
            Self::Fp8(_) | Self::Nvfp4(_) => None,
        }
    }

    #[inline(always)]
    pub(crate) fn raw_fp16_ptr(&self) -> *const c_void {
        match self {
            Self::Dense(DenseLinearWeight::Fp16(b)) => b.as_ptr(),
            _ => std::ptr::null(),
        }
    }

    /// Frozen W3 cross-track contract helper matching `SpecRuntimeRefs::lm_head_int8`.
    #[inline]
    pub(crate) fn as_shared_lm_head_int8(&self) -> Option<SharedLmHeadInt8> {
        match self {
            Self::Dense(DenseLinearWeight::Int8W8A16(w)) => Some(SharedLmHeadInt8 {
                weight: Arc::clone(w),
                mode: LmHeadQuantMode::W8A16,
            }),
            Self::Dense(DenseLinearWeight::Int8W8A8(w)) => Some(SharedLmHeadInt8 {
                weight: Arc::clone(w),
                mode: LmHeadQuantMode::Int8Group128,
            }),
            _ => None,
        }
    }

    #[inline]
    pub(crate) fn to_shared_lm_head(
        &self,
        locks_addr: usize,
        num_sms: u32,
    ) -> SharedTargetLmHead {
        match self {
            Self::Dense(DenseLinearWeight::Fp16(_)) | Self::Fp8(_) => SharedTargetLmHead::Fp16,
            Self::Dense(DenseLinearWeight::Int8W8A16(w)) => {
                SharedTargetLmHead::Int8(SharedLmHeadInt8 {
                    weight: Arc::clone(w),
                    mode: LmHeadQuantMode::W8A16,
                })
            }
            Self::Dense(DenseLinearWeight::Int8W8A8(w)) => {
                SharedTargetLmHead::Int8(SharedLmHeadInt8 {
                    weight: Arc::clone(w),
                    mode: LmHeadQuantMode::Int8Group128,
                })
            }
            Self::Nvfp4(w) => SharedTargetLmHead::Nvfp4 {
                repacked_addr: w.repacked.as_ptr() as usize,
                scale_addr: w.scale.as_ptr() as usize,
                scale2_addr: w.scale2.as_ptr() as usize,
                locks_addr,
                num_sms,
            },
        }
    }
}

/// Allocate static fixed-address `Int8ActScratch` sized for Qwen3.8 F06 (`<= 25 MiB/GPU`,
/// fitting full `M = 5120 x K = 5120` prefill passes without chunking).
/// When `need_w8a8 == false` (e.g. `fp16_quality` or pure FP16/NVFP4 weights), allocates only
/// a 32 B sentinel (`cap_elems = 0`, matching Qwen4's `allocate_qwen4_int8_act_scratch`),
/// saving `~25 MiB/GPU` of resident VRAM.
pub(crate) fn allocate_q38_int8_act_scratch(
    runtime: &Arc<CudaRuntime>,
    need_w8a8: bool,
    max_batched_tokens: usize,
    max_k: usize,
) -> Result<Int8ActScratch> {
    if !need_w8a8 {
        return Int8ActScratch::allocate(runtime, false, 0);
    }
    let cap_elems =
        (max_batched_tokens * max_k).clamp(512 * 5120, Q38_INT8_ACT_SCRATCH_MAX_ELEMS);
    let q_buf = runtime.alloc_device(cap_elems)?;
    let s_buf = runtime.alloc_device((cap_elems / INT8_GROUP_SIZE).max(1) * 4)?;
    Ok(Int8ActScratch {
        q_buf,
        s_buf,
        cap_elems,
    })
}

/// Zero-overhead FP16 NT linear launcher delegating to `common::gemm::launch_fp16_gemm`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn q38_linear_f16_nt(
    cublas: &CublasHandle,
    aot: &Sm75AotLibrary,
    stream: &CudaStream,
    m: usize,
    n: usize,
    k: usize,
    a: *const c_void,
    b: *const c_void,
    c: *mut c_void,
) -> Result<()> {
    launch_fp16_gemm(cublas, aot, stream, m, n, k, a, b, c)
}

/// Zero-overhead unified Qwen3.8 linear dispatcher (`Nvfp4` Humming AOT or `DenseLinearWeight`)
/// delegating to `common::gemm::{launch_nvfp4_linear, launch_dense_linear}`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn q38_dispatch_linear(
    _runtime: &CudaRuntime,
    aot: &Sm75AotLibrary,
    cublas: &CublasHandle,
    stream: &CudaStream,
    arena: &mut StaticArena,
    scratch: &Int8ActScratch,
    num_sms: u32,
    decode_w8a8: bool,
    locks: *mut i32,
    m: usize,
    n: usize,
    k: usize,
    a_fp16: *const c_void,
    w: &Qwen38LinearWeight,
    c_fp16: *mut c_void,
) -> Result<()> {
    if m == 0 || n == 0 || k == 0 {
        return Ok(());
    }
    match w {
        Qwen38LinearWeight::Nvfp4(nv) => {
            let use_sk = q38_nvfp4_use_stream_k(m, n, !locks.is_null());
            let bm = if m > 32 { 64u32 } else { 16u32 };
            launch_nvfp4_linear(aot, stream, num_sms, locks, use_sk, bm, m, a_fp16, nv, c_fp16)
        }
        Qwen38LinearWeight::Fp8(fp8) => {
            launch_humming_fp8_linear(aot, stream, num_sms, locks, m, a_fp16, fp8, c_fp16)
        }
        Qwen38LinearWeight::Dense(dw) => launch_dense_linear(
            aot,
            cublas,
            stream,
            arena,
            Some(scratch),
            num_sms,
            decode_w8a8,
            locks,
            m,
            n,
            k,
            a_fp16,
            dw,
            c_fp16,
        ),
    }
}

/// Fused GDN input projections (`in_proj_qkvz` + permanently FP16 `in_proj_ab`).
pub(crate) struct Q38GdnLayerWeights {
    pub(crate) in_proj_qkvz: Qwen38LinearWeight, // [conv_ch + v_span, H]
    pub(crate) in_proj_ab: DeviceBuffer,         // Permanently FP16 [2 * v_h, H]
    pub(crate) conv1d: DeviceBuffer,             // Permanently FP16 [conv_ch, 4]
    pub(crate) a_log: DeviceBuffer,              // Permanently FP32 [v_h]
    pub(crate) dt_bias: DeviceBuffer,            // Permanently FP32 [v_h]
    pub(crate) norm_w: DeviceBuffer,             // Permanently FP16 [128]
    pub(crate) out_proj: Qwen38LinearWeight,     // [H, v_span]
}

pub(crate) struct Q38FullAttnLayerWeights {
    pub(crate) qkv_proj: Qwen38LinearWeight, // Fused [(1 or 2)*q_h*D + kv_h*D + kv_h*D, H]
    pub(crate) o_proj: Qwen38LinearWeight,   // [H, q_h*D]
    pub(crate) q_norm: DeviceBuffer,         // Permanently FP16 [D]
    pub(crate) k_norm: DeviceBuffer,         // Permanently FP16 [D]
    pub(crate) is_gated_q: bool,
    pub(crate) k_scale: f32,
    pub(crate) v_scale: f32,
}

pub(crate) enum Q38MixerWeights {
    Gdn {
        gdn_idx: usize,
        w: Q38GdnLayerWeights,
    },
    FullAttn {
        attn_idx: usize,
        w: Q38FullAttnLayerWeights,
    },
}

pub(crate) struct Q38MlpWeights {
    pub(crate) gate_up_proj: Qwen38LinearWeight, // [2 * inter_local, H]
    pub(crate) down_proj: Qwen38LinearWeight,    // [H, inter_local]
}

pub(crate) struct Q38LayerWeights {
    pub(crate) input_layernorm: DeviceBuffer, // Permanently FP16 [H]
    pub(crate) mixer: Q38MixerWeights,
    pub(crate) post_attention_layernorm: DeviceBuffer, // Permanently FP16 [H]
    pub(crate) mlp: Q38MlpWeights,
}

pub(crate) struct Q38KvPool {
    pub(crate) k_cache: DeviceBuffer, // [num_blocks, 16, kv_h, row_bytes]
    pub(crate) v_cache: DeviceBuffer, // [num_blocks, 16, kv_h, row_bytes]
}

#[inline]
pub(crate) fn has_nvfp4_weight(inspector: &RealCheckpointInspector, weight_name: &str) -> bool {
    let stem = weight_name.strip_suffix(".weight").unwrap_or(weight_name);
    inspector.has_tensor(&format!("{stem}.weight_scale_2"))
}

/// Slice rows `[row_start..row_end)` from a packed NVFP4 weight (`[N, K/2]` U8) + Humming scale
/// (`[K/16, N]` FP8 E4M3 with intra-64 8x8 tile perm) and repack for Humming SM75 AOT.
#[allow(clippy::too_many_arguments)]
pub(crate) fn load_nvfp4_row_sharded_linear(
    inspector: &RealCheckpointInspector,
    runtime: &Arc<CudaRuntime>,
    aot: &Sm75AotLibrary,
    stream: &CudaStream,
    weight_name: &str,
    row_start: usize,
    row_end: usize,
) -> Result<Qwen38LinearWeight> {
    let bundle = inspector.read_nvfp4_linear_bundle(weight_name)?;
    let local_n = row_end.saturating_sub(row_start);
    let shape_k = bundle.shape_k;
    let k_bytes = shape_k / 2;
    let num_groups_k = shape_k / 16;
    if local_n == 0 || local_n % 64 != 0 || row_start % 64 != 0 || row_end > bundle.shape_n {
        return Err(Sm75Error::InvalidConfig(format!(
            "NVFP4 row slice [{row_start}..{row_end}) for '{weight_name}' (N={}) must be 64-aligned",
            bundle.shape_n
        )));
    }

    let w_slice = &bundle.weight_packed[row_start * k_bytes..row_end * k_bytes];
    let mut s_slice = Vec::with_capacity(num_groups_k * local_n);
    for g in 0..num_groups_k {
        let base = g * bundle.shape_n;
        s_slice.extend_from_slice(&bundle.weight_scale_humming[base + row_start..base + row_end]);
    }

    let d_src = upload_bytes(runtime, w_slice)?;
    let d_repacked = runtime.alloc_device(w_slice.len())?;
    let rargs = Sm75HummingRepackArgs {
        src_weight: d_src.as_ptr(),
        dst_repacked: d_repacked.raw_mut_ptr(),
        num_experts: 1,
        shape_n: local_n as i32,
        shape_k: shape_k as i32,
        weight_bits: 4,
    };
    unsafe {
        aot.humming_repack_weight(&rargs, stream.raw())?;
    }
    stream.synchronize()?;

    Ok(Qwen38LinearWeight::Nvfp4(Nvfp4LinearWeight {
        repacked: d_repacked,
        scale: upload_bytes(runtime, &s_slice)?,
        scale2: upload_f32(runtime, &[bundle.weight_scale_2])?,
        scale2_host: bundle.weight_scale_2,
        shape_n: local_n,
        shape_k,
    }))
}

/// CPU-side preparation for fused NVFP4 `[gate_proj, up_proj]` row shards (no CUDA sync).
pub(crate) fn prep_nvfp4_fused_gate_up(
    inspector: &RealCheckpointInspector,
    gate_weight_name: &str,
    up_weight_name: &str,
    row_start: usize,
    row_end: usize,
    prefetched: Option<&PrefetchedLayerRaw>,
) -> Result<(Vec<u8>, Vec<u8>, f32, usize, usize)> {
    let g_stem = gate_weight_name
        .strip_suffix(".weight")
        .unwrap_or(gate_weight_name);
    let u_stem = up_weight_name
        .strip_suffix(".weight")
        .unwrap_or(up_weight_name);
    let (gw_raw, _, g_shape) =
        inspector.read_tensor_bytes_with_prefetch(gate_weight_name, prefetched)?;
    let (uw_raw, _, u_shape) =
        inspector.read_tensor_bytes_with_prefetch(up_weight_name, prefetched)?;
    if g_shape.len() != 2 || u_shape.len() != 2 || g_shape != u_shape {
        return Err(Sm75Error::InvalidConfig(format!(
            "NVFP4 gate/up shape mismatch: {:?} vs {:?}",
            g_shape, u_shape
        )));
    }
    let local_n = row_end.saturating_sub(row_start);
    let k_bytes = g_shape[1];
    let shape_k = k_bytes * 2;
    let num_groups_k = shape_k / 16;

    let (gs_raw, _, _) =
        inspector.read_tensor_bytes_with_prefetch(&format!("{g_stem}.weight_scale"), prefetched)?;
    let (us_raw, _, _) =
        inspector.read_tensor_bytes_with_prefetch(&format!("{u_stem}.weight_scale"), prefetched)?;
    let g_s2 = read_scalar_f32_with_prefetch(
        inspector,
        &format!("{g_stem}.weight_scale_2"),
        prefetched,
    )?;
    let u_s2 = read_scalar_f32_with_prefetch(
        inspector,
        &format!("{u_stem}.weight_scale_2"),
        prefetched,
    )?;

    let mut w_cat = Vec::with_capacity(2 * local_n * k_bytes);
    w_cat.extend_from_slice(&gw_raw[row_start * k_bytes..row_end * k_bytes]);
    w_cat.extend_from_slice(&uw_raw[row_start * k_bytes..row_end * k_bytes]);

    let gs_sl = &gs_raw[row_start * num_groups_k..row_end * num_groups_k];
    let us_sl = &us_raw[row_start * num_groups_k..row_end * num_groups_k];
    let (s_cat_raw, s2_fused) = fuse_nvfp4_w13_scales(gs_sl, g_s2, us_sl, u_s2);
    let s_humming = transform_humming_nvfp4_weight_scale(&s_cat_raw, 2 * local_n, num_groups_k)?;
    Ok((w_cat, s_humming, s2_fused, 2 * local_n, shape_k))
}

/// CPU-side preparation for column-sharded NVFP4 `down_proj` (no CUDA sync).
pub(crate) fn prep_nvfp4_col_sharded_linear(
    inspector: &RealCheckpointInspector,
    weight_name: &str,
    col_start: usize,
    col_end: usize,
    prefetched: Option<&PrefetchedLayerRaw>,
) -> Result<(Vec<u8>, Vec<u8>, f32, usize, usize)> {
    let stem = weight_name.strip_suffix(".weight").unwrap_or(weight_name);
    let (w_raw, _, w_shape) = inspector.read_tensor_bytes_with_prefetch(weight_name, prefetched)?;
    let (s_raw, _, _) =
        inspector.read_tensor_bytes_with_prefetch(&format!("{stem}.weight_scale"), prefetched)?;
    let s2 = read_scalar_f32_with_prefetch(
        inspector,
        &format!("{stem}.weight_scale_2"),
        prefetched,
    )?;
    if w_shape.len() != 2 {
        return Err(Sm75Error::InvalidConfig(format!(
            "{weight_name}: expected 2D NVFP4 weight, got {:?}",
            w_shape
        )));
    }
    let shape_n = w_shape[0];
    let full_k_bytes = w_shape[1];
    let full_k = full_k_bytes * 2;
    let local_k = col_end.saturating_sub(col_start);
    if local_k == 0 || col_start % 16 != 0 || local_k % 16 != 0 || col_end > full_k {
        return Err(Sm75Error::InvalidConfig(format!(
            "NVFP4 col slice [{col_start}..{col_end}) for '{weight_name}' (K={full_k}) must be 16-aligned"
        )));
    }
    let local_k_bytes = local_k / 2;
    let b0 = col_start / 2;
    let b1 = b0 + local_k_bytes;
    let full_groups_k = full_k / 16;
    let local_groups_k = local_k / 16;
    let g0 = col_start / 16;
    let g1 = g0 + local_groups_k;

    let (w_sl, s_sl_raw) = if col_start == 0 && local_k == full_k {
        (w_raw.to_vec(), s_raw.to_vec())
    } else {
        let mut w_out = Vec::with_capacity(shape_n * local_k_bytes);
        let mut s_out = Vec::with_capacity(shape_n * local_groups_k);
        for r in 0..shape_n {
            w_out.extend_from_slice(&w_raw[r * full_k_bytes + b0..r * full_k_bytes + b1]);
            s_out.extend_from_slice(&s_raw[r * full_groups_k + g0..r * full_groups_k + g1]);
        }
        (w_out, s_out)
    };
    let s_humming = transform_humming_nvfp4_weight_scale(&s_sl_raw, shape_n, local_groups_k)?;
    Ok((w_sl, s_humming, s2, shape_n, local_k))
}

/// Enqueue Humming NVFP4 repack without syncing; caller synchronizes once per layer via `repack_guard`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn enqueue_nvfp4_repack_deferred(
    runtime: &Arc<CudaRuntime>,
    aot: &Sm75AotLibrary,
    stream: &CudaStream,
    repack_guard: &mut DeferredSyncDrop<'_>,
    packed_bytes: &[u8],
    scale_humming: &[u8],
    scale2: f32,
    shape_n: usize,
    shape_k: usize,
) -> Result<Qwen38LinearWeight> {
    let w = repack_nvfp4_to_device_deferred(
        runtime,
        aot,
        stream,
        repack_guard,
        packed_bytes,
        scale_humming,
        scale2,
        shape_n,
        shape_k,
    )?;
    Ok(Qwen38LinearWeight::Nvfp4(w))
}

/// Try loading one or more concatenated row-sharded `F8_E4M3` block-128x128 checkpoint tensors as
/// a single native 1-byte Humming `FP8_E4M3` weight when `dense_quant == DenseQuantMode::Fp16`
/// and a matching compiled Humming kernel is registered in `libhumming_sm75_aot.so`.
/// Returns `Ok(None)` to fall back cleanly to `DenseLinearWeight::Fp16` when ineligible.
#[allow(clippy::too_many_arguments)]
fn try_load_q38_fp8_fused_rows_deferred(
    inspector: &RealCheckpointInspector,
    runtime: &Arc<CudaRuntime>,
    aot: &Sm75AotLibrary,
    stream: &CudaStream,
    repack_guard: &mut DeferredSyncDrop<'_>,
    dense_quant: DenseQuantMode,
    parts: &[(&str, &[(usize, usize)])],
) -> Result<Option<Qwen38LinearWeight>> {
    if dense_quant != DenseQuantMode::Fp16 || parts.is_empty() {
        return Ok(None);
    }
    let mut total_n = 0usize;
    let mut common_k: Option<usize> = None;
    for &(weight_name, row_ranges) in parts {
        let Some(meta) = inspector.tensor_meta(weight_name) else {
            return Ok(None);
        };
        if meta.dtype != SafeDType::F8E4M3 || meta.shape.len() != 2 || row_ranges.is_empty() {
            return Ok(None);
        }
        let full_n = meta.shape[0];
        let full_k = meta.shape[1];
        if full_n == 0
            || full_k == 0
            || (full_n % FP8_BLOCK_SIZE) != 0
            || (full_k % FP8_BLOCK_SIZE) != 0
        {
            return Ok(None);
        }
        if let Some(prev_k) = common_k {
            if prev_k != full_k {
                return Ok(None);
            }
        } else {
            common_k = Some(full_k);
        }
        for &(rs, re) in row_ranges {
            if rs >= re
                || re > full_n
                || (rs % FP8_BLOCK_SIZE) != 0
                || (re % FP8_BLOCK_SIZE) != 0
            {
                return Ok(None);
            }
            total_n = total_n.saturating_add(re - rs);
        }
    }
    let Some(shape_k) = common_k else {
        return Ok(None);
    };
    if !humming_fp8_dense_kernel_available(aot, total_n, shape_k) {
        return Ok(None);
    }

    let mut sliced = Vec::with_capacity(parts.len());
    for &(weight_name, row_ranges) in parts {
        let Some(part) = slice_fp8_block128_rows(inspector, weight_name, row_ranges)? else {
            return Ok(None);
        };
        sliced.push(part);
    }
    let mut w_cat = Vec::with_capacity(total_n * shape_k);
    let mut scale_parts: Vec<(&[f32], usize)> = Vec::with_capacity(sliced.len());
    for (w_part, s_part, part_n, _) in &sliced {
        w_cat.extend_from_slice(w_part);
        scale_parts.push((s_part.as_slice(), part_n / FP8_BLOCK_SIZE));
    }
    let scale_kn = concat_and_transpose_fp8_block128_scales(&scale_parts, shape_k / FP8_BLOCK_SIZE)?;
    let w = enqueue_humming_fp8_repack_deferred(
        runtime,
        aot,
        stream,
        repack_guard,
        &w_cat,
        &scale_kn,
        total_n,
        shape_k,
    )?;
    Ok(Some(Qwen38LinearWeight::Fp8(w)))
}

/// Try loading a column-sharded `F8_E4M3` block-128x128 checkpoint tensor as a native 1-byte
/// Humming `FP8_E4M3` weight when `dense_quant == DenseQuantMode::Fp16`.
#[allow(clippy::too_many_arguments)]
fn try_load_q38_fp8_col_sharded_deferred(
    inspector: &RealCheckpointInspector,
    runtime: &Arc<CudaRuntime>,
    aot: &Sm75AotLibrary,
    stream: &CudaStream,
    repack_guard: &mut DeferredSyncDrop<'_>,
    dense_quant: DenseQuantMode,
    weight_name: &str,
    col_start: usize,
    col_end: usize,
) -> Result<Option<Qwen38LinearWeight>> {
    if dense_quant != DenseQuantMode::Fp16 {
        return Ok(None);
    }
    let Some(meta) = inspector.tensor_meta(weight_name) else {
        return Ok(None);
    };
    if meta.dtype != SafeDType::F8E4M3 || meta.shape.len() != 2 {
        return Ok(None);
    }
    let shape_n = meta.shape[0];
    let local_k = col_end.saturating_sub(col_start);
    if !humming_fp8_dense_kernel_available(aot, shape_n, local_k) {
        return Ok(None);
    }
    let Some((w_bytes, scale_kn, n, k)) =
        slice_fp8_block128_cols(inspector, weight_name, col_start, col_end)?
    else {
        return Ok(None);
    };
    let w = enqueue_humming_fp8_repack_deferred(
        runtime,
        aot,
        stream,
        repack_guard,
        &w_bytes,
        &scale_kn,
        n,
        k,
    )?;
    Ok(Some(Qwen38LinearWeight::Fp8(w)))
}

/// Load a full-width dense linear tensor directly through R2-02 `read_linear_as_int8_g128_or_fallback`
/// when `tp == 1`, or slice rows and quantize directly (`FP8 -> FP32 -> INT8-G128`, F01) when `tp > 1`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn load_q38_row_sharded_dense(
    inspector: &RealCheckpointInspector,
    runtime: &Arc<CudaRuntime>,
    weight_name: &str,
    row_ranges: &[(usize, usize)],
    full_rows: usize,
    fp8_block_size: (usize, usize),
    dense_quant: DenseQuantMode,
    int8_sqnr_min_db: f32,
    has_humming_int8: bool,
    rank: u32,
    quant_summary: &mut Int8QuantSummary,
) -> Result<Qwen38LinearWeight> {
    let is_full = row_ranges.len() == 1 && row_ranges[0] == (0, full_rows);
    if is_full && dense_quant == DenseQuantMode::Int8Group128 && !env_int8_cublaslt_prefill() {
        let (outcome, _audit) = inspector.read_linear_as_int8_g128_or_fallback(
            weight_name,
            has_humming_int8,
            int8_sqnr_min_db,
            fp8_block_size,
            false,
        )?;
        match outcome {
            QuantConversionOutcome::Int8(qw) => {
                let fp16_bytes = qw.n * qw.k * 2;
                let int8_bytes = qw.qweight_flat.len() + qw.w_scale.len() * 4;
                quant_summary.record_quantized(
                    false,
                    qw.sqnr_db,
                    fp16_bytes.saturating_sub(int8_bytes) as u64,
                );
                let qweight_flat = upload_bytes(runtime, bytemuck::cast_slice(&qw.qweight_flat))?;
                let w_scale = upload_f32(runtime, &qw.w_scale)?;
                let flat = Arc::new(Int8FlatWeight {
                    qweight_flat,
                    w_scale,
                    n: qw.n,
                    k: qw.k,
                    bs_is_humming_layout: qw.bs_is_humming_layout,
                    humming_supported: AtomicBool::new(has_humming_int8 && qw.bs_is_humming_layout),
                    humming_sk_supported: AtomicBool::new(
                        has_humming_int8
                            && qw.bs_is_humming_layout
                            && humming_int8_prefers_stream_k(qw.n, qw.k),
                    ),
                    cublaslt_per_ch: None,
                });
                return Ok(Qwen38LinearWeight::Dense(DenseLinearWeight::Int8W8A8(flat)));
            }
            QuantConversionOutcome::FallbackFp16 { .. } => {
                quant_summary.record_fallback();
                let (f16_vals, _, _) = decode_rows_f16(inspector, weight_name, row_ranges)?;
                return Ok(Qwen38LinearWeight::Dense(DenseLinearWeight::Fp16(
                    upload_f16(runtime, &f16_vals)?,
                )));
            }
        }
    }
    // F01: Direct sliced `FP8 -> FP32 -> INT8-G128` on `TP > 1` (zero intermediate FP16 clamping!).
    if !is_full && dense_quant == DenseQuantMode::Int8Group128 && !env_int8_cublaslt_prefill() {
        if let Some(meta) = inspector.tensor_meta(weight_name) {
            if meta.dtype == SafeDType::F8E4M3 && meta.shape.len() == 2 {
                let slice_n: usize = row_ranges.iter().map(|&(s, e)| e.saturating_sub(s)).sum();
                let k = meta.shape[1];
                if !should_never_quantize_tensor(weight_name, slice_n, k) {
                    let (raw, _) = inspector.read_tensor_bytes(weight_name)?;
                    let stem = weight_name.strip_suffix(".weight").unwrap_or(weight_name);
                    let scale_name = [
                        format!("{stem}.weight_scale_inv"),
                        format!("{stem}.weight_scale"),
                        format!("{stem}.scale_inv"),
                    ]
                    .into_iter()
                    .find(|c| inspector.has_tensor(c));
                    if let Some(ref sn) = scale_name {
                        let (s_raw, s_meta) = inspector.read_tensor_bytes(sn)?;
                        let ranges_len: Vec<(usize, usize)> = row_ranges
                            .iter()
                            .map(|&(s, e)| (s, e.saturating_sub(s)))
                            .collect();
                        let qw = quantize_fp8_row_ranges_to_int8_g128_flat(
                            &raw,
                            meta.shape[0],
                            k,
                            &ranges_len,
                            &s_raw,
                            s_meta.dtype,
                            &s_meta.shape,
                            fp8_block_size,
                            has_humming_int8,
                            int8_sqnr_min_db,
                            weight_name,
                        )?;
                        if qw.passed_sqnr {
                            let fp16_bytes = qw.n * qw.k * 2;
                            let int8_bytes = qw.qweight_flat.len() + qw.w_scale.len() * 4;
                            quant_summary.record_quantized(
                                false,
                                qw.sqnr_db,
                                fp16_bytes.saturating_sub(int8_bytes) as u64,
                            );
                            let qweight_flat =
                                upload_bytes(runtime, bytemuck::cast_slice(&qw.qweight_flat))?;
                            let w_scale = upload_f32(runtime, &qw.w_scale)?;
                            let flat = Arc::new(Int8FlatWeight {
                                qweight_flat,
                                w_scale,
                                n: qw.n,
                                k: qw.k,
                                bs_is_humming_layout: qw.bs_is_humming_layout,
                                humming_supported: AtomicBool::new(
                                    has_humming_int8 && qw.bs_is_humming_layout,
                                ),
                                humming_sk_supported: AtomicBool::new(
                                    has_humming_int8
                                        && qw.bs_is_humming_layout
                                        && humming_int8_prefers_stream_k(qw.n, qw.k),
                                ),
                                cublaslt_per_ch: None,
                            });
                            return Ok(Qwen38LinearWeight::Dense(DenseLinearWeight::Int8W8A8(flat)));
                        }
                        quant_summary.record_fallback();
                        let (f16_vals, _, _) =
                            decode_rows_f16(inspector, weight_name, row_ranges)?;
                        return Ok(Qwen38LinearWeight::Dense(DenseLinearWeight::Fp16(
                            upload_f16(runtime, &f16_vals)?,
                        )));
                    }
                }
            }
        }
    }
    let (host, n, k) = decode_rows_host(inspector, weight_name, row_ranges)?;
    let w = quantize_and_upload_dense_weight(
        runtime,
        weight_name,
        host,
        n,
        k,
        dense_quant,
        int8_sqnr_min_db,
        has_humming_int8,
        rank,
        quant_summary,
    )?;
    Ok(Qwen38LinearWeight::Dense(w))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn load_q38_col_sharded_dense(
    inspector: &RealCheckpointInspector,
    runtime: &Arc<CudaRuntime>,
    weight_name: &str,
    col_start: usize,
    col_end: usize,
    full_cols: usize,
    fp8_block_size: (usize, usize),
    dense_quant: DenseQuantMode,
    int8_sqnr_min_db: f32,
    has_humming_int8: bool,
    rank: u32,
    quant_summary: &mut Int8QuantSummary,
) -> Result<Qwen38LinearWeight> {
    let is_full = col_start == 0 && col_end == full_cols;
    if is_full && dense_quant == DenseQuantMode::Int8Group128 && !env_int8_cublaslt_prefill() {
        let (outcome, _audit) = inspector.read_linear_as_int8_g128_or_fallback(
            weight_name,
            has_humming_int8,
            int8_sqnr_min_db,
            fp8_block_size,
            false,
        )?;
        match outcome {
            QuantConversionOutcome::Int8(qw) => {
                let fp16_bytes = qw.n * qw.k * 2;
                let int8_bytes = qw.qweight_flat.len() + qw.w_scale.len() * 4;
                quant_summary.record_quantized(
                    false,
                    qw.sqnr_db,
                    fp16_bytes.saturating_sub(int8_bytes) as u64,
                );
                let qweight_flat = upload_bytes(runtime, bytemuck::cast_slice(&qw.qweight_flat))?;
                let w_scale = upload_f32(runtime, &qw.w_scale)?;
                let flat = Arc::new(Int8FlatWeight {
                    qweight_flat,
                    w_scale,
                    n: qw.n,
                    k: qw.k,
                    bs_is_humming_layout: qw.bs_is_humming_layout,
                    humming_supported: AtomicBool::new(has_humming_int8 && qw.bs_is_humming_layout),
                    humming_sk_supported: AtomicBool::new(
                        has_humming_int8
                            && qw.bs_is_humming_layout
                            && humming_int8_prefers_stream_k(qw.n, qw.k),
                    ),
                    cublaslt_per_ch: None,
                });
                return Ok(Qwen38LinearWeight::Dense(DenseLinearWeight::Int8W8A8(flat)));
            }
            QuantConversionOutcome::FallbackFp16 { .. } => {
                quant_summary.record_fallback();
                let (f16_vals, _, _) =
                    decode_cols_f16(inspector, weight_name, col_start, col_end)?;
                return Ok(Qwen38LinearWeight::Dense(DenseLinearWeight::Fp16(
                    upload_f16(runtime, &f16_vals)?,
                )));
            }
        }
    }
    // F01: Direct column-sliced `FP8 -> FP32 -> INT8-G128` on `TP > 1` (zero FP16 intermediate clamp!).
    if !is_full && dense_quant == DenseQuantMode::Int8Group128 && !env_int8_cublaslt_prefill() {
        if let Some(meta) = inspector.tensor_meta(weight_name) {
            if meta.dtype == SafeDType::F8E4M3 && meta.shape.len() == 2 {
                let n = meta.shape[0];
                let col_len = col_end.saturating_sub(col_start);
                if !should_never_quantize_tensor(weight_name, n, col_len) {
                    let (raw, _) = inspector.read_tensor_bytes(weight_name)?;
                    let stem = weight_name.strip_suffix(".weight").unwrap_or(weight_name);
                    let scale_name = [
                        format!("{stem}.weight_scale_inv"),
                        format!("{stem}.weight_scale"),
                        format!("{stem}.scale_inv"),
                    ]
                    .into_iter()
                    .find(|c| inspector.has_tensor(c));
                    if let Some(ref sn) = scale_name {
                        let (s_raw, s_meta) = inspector.read_tensor_bytes(sn)?;
                        let qw = quantize_fp8_col_slice_to_int8_g128_flat(
                            &raw,
                            n,
                            meta.shape[1],
                            col_start,
                            col_len,
                            &s_raw,
                            s_meta.dtype,
                            &s_meta.shape,
                            fp8_block_size,
                            has_humming_int8,
                            int8_sqnr_min_db,
                            weight_name,
                        )?;
                        if qw.passed_sqnr {
                            let fp16_bytes = qw.n * qw.k * 2;
                            let int8_bytes = qw.qweight_flat.len() + qw.w_scale.len() * 4;
                            quant_summary.record_quantized(
                                false,
                                qw.sqnr_db,
                                fp16_bytes.saturating_sub(int8_bytes) as u64,
                            );
                            let qweight_flat =
                                upload_bytes(runtime, bytemuck::cast_slice(&qw.qweight_flat))?;
                            let w_scale = upload_f32(runtime, &qw.w_scale)?;
                            let flat = Arc::new(Int8FlatWeight {
                                qweight_flat,
                                w_scale,
                                n: qw.n,
                                k: qw.k,
                                bs_is_humming_layout: qw.bs_is_humming_layout,
                                humming_supported: AtomicBool::new(
                                    has_humming_int8 && qw.bs_is_humming_layout,
                                ),
                                humming_sk_supported: AtomicBool::new(
                                    has_humming_int8
                                        && qw.bs_is_humming_layout
                                        && humming_int8_prefers_stream_k(qw.n, qw.k),
                                ),
                                cublaslt_per_ch: None,
                            });
                            return Ok(Qwen38LinearWeight::Dense(DenseLinearWeight::Int8W8A8(flat)));
                        }
                        quant_summary.record_fallback();
                        let (f16_vals, _, _) =
                            decode_cols_f16(inspector, weight_name, col_start, col_end)?;
                        return Ok(Qwen38LinearWeight::Dense(DenseLinearWeight::Fp16(
                            upload_f16(runtime, &f16_vals)?,
                        )));
                    }
                }
            }
        }
    }
    let (host, n, k) = decode_cols_host(inspector, weight_name, col_start, col_end)?;
    let w = quantize_and_upload_dense_weight(
        runtime,
        weight_name,
        host,
        n,
        k,
        dense_quant,
        int8_sqnr_min_db,
        has_humming_int8,
        rank,
        quant_summary,
    )?;
    Ok(Qwen38LinearWeight::Dense(w))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn load_q38_gdn_layer(
    inspector: &RealCheckpointInspector,
    runtime: &Arc<CudaRuntime>,
    aot: &Sm75AotLibrary,
    stream: &CudaStream,
    prefix: &str,
    rank: usize,
    _tp: usize,
    meta: &Qwen38Config,
    gdn_q_local: usize,
    gdn_v_local: usize,
    fp8_block_size: (usize, usize),
    dense_quant: DenseQuantMode,
    int8_sqnr_min_db: f32,
    has_humming_int8: bool,
    quant_summary: &mut Int8QuantSummary,
) -> Result<Q38GdnLayerWeights> {
    let hd = meta.gdn_head_dim;
    let total_q = meta.gdn_q_heads;
    let total_v = meta.gdn_v_heads;
    let q_start = rank * gdn_q_local * hd;
    let q_end = q_start + gdn_q_local * hd;
    let v_start = rank * gdn_v_local * hd;
    let v_end = v_start + gdn_v_local * hd;
    let conv_ch = (2 * gdn_q_local + gdn_v_local) * hd;
    let v_span = gdn_v_local * hd;

    let qkv_name = format!("{prefix}in_proj_qkv.weight");
    let z_name = format!("{prefix}in_proj_z.weight");
    let qkvz_name = format!("{prefix}in_proj_qkvz.weight");
    let mut repack_guard = DeferredSyncDrop::new(stream);

    let in_proj_qkvz = if inspector.has_tensor(&qkv_name) && inspector.has_tensor(&z_name) {
        let q_tot = total_q * hd;
        let qkv_ranges = [
            (q_start, q_end),
            (q_tot + q_start, q_tot + q_end),
            (2 * q_tot + v_start, 2 * q_tot + v_end),
        ];
        let z_ranges = [(v_start, v_end)];
        if let Some(w_fp8) = try_load_q38_fp8_fused_rows_deferred(
            inspector,
            runtime,
            aot,
            stream,
            &mut repack_guard,
            dense_quant,
            &[(&qkv_name, &qkv_ranges), (&z_name, &z_ranges)],
        )? {
            w_fp8
        } else {
            let (qkv_host, _, k_dim) = decode_rows_host(inspector, &qkv_name, &qkv_ranges)?;
            let (z_host, _, _) = decode_rows_host(inspector, &z_name, &z_ranges)?;
            let fused = SlicedWeightHost::concat(qkv_host, z_host);
            let w = quantize_and_upload_dense_weight(
                runtime,
                &format!("{prefix}in_proj_qkvz.weight"),
                fused,
                conv_ch + v_span,
                k_dim,
                dense_quant,
                int8_sqnr_min_db,
                has_humming_int8,
                rank as u32,
                quant_summary,
            )?;
            Qwen38LinearWeight::Dense(w)
        }
    } else if inspector.has_tensor(&qkvz_name) {
        let q_tot = total_q * hd;
        let v_tot = total_v * hd;
        let ranges = [
            (q_start, q_end),
            (q_tot + q_start, q_tot + q_end),
            (2 * q_tot + v_start, 2 * q_tot + v_end),
            (2 * q_tot + v_tot + v_start, 2 * q_tot + v_tot + v_end),
        ];
        if let Some(w_fp8) = try_load_q38_fp8_fused_rows_deferred(
            inspector,
            runtime,
            aot,
            stream,
            &mut repack_guard,
            dense_quant,
            &[(&qkvz_name, &ranges)],
        )? {
            w_fp8
        } else {
            load_q38_row_sharded_dense(
                inspector,
                runtime,
                &qkvz_name,
                &ranges,
                2 * q_tot + 2 * v_tot,
                fp8_block_size,
                dense_quant,
                int8_sqnr_min_db,
                has_humming_int8,
                rank as u32,
                quant_summary,
            )?
        }
    } else {
        return Err(Sm75Error::Loader(format!(
            "GDN layer '{prefix}' missing both in_proj_qkv+in_proj_z and in_proj_qkvz"
        )));
    };

    // Permanently FP16 `in_proj_ab` (`[2 * v_h, H]`, never-quantize GDN scalar gates).
    let a_name = format!("{prefix}in_proj_a.weight");
    let b_name = format!("{prefix}in_proj_b.weight");
    let ba_name = format!("{prefix}in_proj_ba.weight");
    let vh_s = rank * gdn_v_local;
    let vh_e = vh_s + gdn_v_local;
    let in_proj_ab = if inspector.has_tensor(&a_name) && inspector.has_tensor(&b_name) {
        let (mut a_f16, _, _) = decode_rows_f16(inspector, &a_name, &[(vh_s, vh_e)])?;
        let (b_f16, _, _) = decode_rows_f16(inspector, &b_name, &[(vh_s, vh_e)])?;
        a_f16.extend_from_slice(&b_f16);
        upload_f16(runtime, &a_f16)?
    } else if inspector.has_tensor(&ba_name) {
        let (mut a_f16, _, _) =
            decode_rows_f16(inspector, &ba_name, &[(total_v + vh_s, total_v + vh_e)])?;
        let (b_f16, _, _) = decode_rows_f16(inspector, &ba_name, &[(vh_s, vh_e)])?;
        a_f16.extend_from_slice(&b_f16);
        upload_f16(runtime, &a_f16)?
    } else {
        return Err(Sm75Error::Loader(format!(
            "GDN layer '{prefix}' missing in_proj_a/b and in_proj_ba"
        )));
    };

    // Permanently FP16 `conv1d` sliced to `[q_local; k_local; v_local]`.
    let q_tot = total_q * hd;
    let conv_ranges = [
        (q_start, q_end),
        (q_tot + q_start, q_tot + q_end),
        (2 * q_tot + v_start, 2 * q_tot + v_end),
    ];
    let (conv_f16, _, _) =
        decode_rows_f16(inspector, &format!("{prefix}conv1d.weight"), &conv_ranges)?;
    let conv1d = upload_f16(runtime, &conv_f16)?;

    // Permanently FP32 `A_log` & `dt_bias` (`[gdn_v_local]`).
    let (a_log_all, _) = inspector.read_tensor_as_f32(&format!("{prefix}A_log"))?;
    let a_log = upload_f32(runtime, &a_log_all[vh_s..vh_e])?;
    let (dt_all, _) = inspector.read_tensor_as_f32(&format!("{prefix}dt_bias"))?;
    let dt_bias = upload_f32(runtime, &dt_all[vh_s..vh_e])?;

    // Permanently FP16 `norm.weight` (`[128]`).
    let (norm_w, _) = load_full_f16(inspector, runtime, &format!("{prefix}norm.weight"))?;

    // Column-sharded `out_proj` (`[H, gdn_v_local * 128]`).
    let out_name = format!("{prefix}out_proj.weight");
    let full_v_cols = total_v * hd;
    let out_proj = if let Some(w_fp8) = try_load_q38_fp8_col_sharded_deferred(
        inspector,
        runtime,
        aot,
        stream,
        &mut repack_guard,
        dense_quant,
        &out_name,
        v_start,
        v_end,
    )? {
        w_fp8
    } else {
        load_q38_col_sharded_dense(
            inspector,
            runtime,
            &out_name,
            v_start,
            v_end,
            full_v_cols,
            fp8_block_size,
            dense_quant,
            int8_sqnr_min_db,
            has_humming_int8,
            rank as u32,
            quant_summary,
        )?
    };
    repack_guard.sync_and_release()?;

    Ok(Q38GdnLayerWeights {
        in_proj_qkvz,
        in_proj_ab,
        conv1d,
        a_log,
        dt_bias,
        norm_w,
        out_proj,
    })
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn load_q38_full_attn_layer(
    inspector: &RealCheckpointInspector,
    runtime: &Arc<CudaRuntime>,
    aot: &Sm75AotLibrary,
    stream: &CudaStream,
    prefix: &str,
    rank: usize,
    kv_rank: usize,
    meta: &Qwen38Config,
    q_local: usize,
    kv_local: usize,
    fp8_block_size: (usize, usize),
    dense_quant: DenseQuantMode,
    int8_sqnr_min_db: f32,
    has_humming_int8: bool,
    quant_summary: &mut Int8QuantSummary,
) -> Result<Q38FullAttnLayerWeights> {
    let hd = meta.head_dim;
    let q_name = format!("{prefix}q_proj.weight");
    let k_name = format!("{prefix}k_proj.weight");
    let v_name = format!("{prefix}v_proj.weight");
    let o_name = format!("{prefix}o_proj.weight");

    let q_meta = inspector
        .tensor_meta(&q_name)
        .ok_or_else(|| Sm75Error::Loader(format!("missing tensor '{q_name}'")))?;
    let is_gated_q = q_meta.shape[0] >= 2 * meta.num_q_heads * hd;
    let q_mult = if is_gated_q { 2 } else { 1 };
    let q_rows_local = q_mult * q_local * hd;
    let q_row_s = rank * q_rows_local;
    let q_row_e = q_row_s + q_rows_local;

    let kv_rows_local = kv_local * hd;
    let kv_row_s = kv_rank * kv_rows_local;
    let kv_row_e = kv_row_s + kv_rows_local;
    let mut repack_guard = DeferredSyncDrop::new(stream);

    let qkv_proj = if let Some(w_fp8) = try_load_q38_fp8_fused_rows_deferred(
        inspector,
        runtime,
        aot,
        stream,
        &mut repack_guard,
        dense_quant,
        &[
            (&q_name, &[(q_row_s, q_row_e)]),
            (&k_name, &[(kv_row_s, kv_row_e)]),
            (&v_name, &[(kv_row_s, kv_row_e)]),
        ],
    )? {
        w_fp8
    } else {
        let (q_h, _, k_dim) = decode_rows_host(inspector, &q_name, &[(q_row_s, q_row_e)])?;
        let (k_h, _, _) = decode_rows_host(inspector, &k_name, &[(kv_row_s, kv_row_e)])?;
        let (v_h, _, _) = decode_rows_host(inspector, &v_name, &[(kv_row_s, kv_row_e)])?;
        let qkv_host = SlicedWeightHost::concat(SlicedWeightHost::concat(q_h, k_h), v_h);
        let qkv_w = quantize_and_upload_dense_weight(
            runtime,
            &format!("{prefix}qkv_proj.weight"),
            qkv_host,
            q_rows_local + 2 * kv_rows_local,
            k_dim,
            dense_quant,
            int8_sqnr_min_db,
            has_humming_int8,
            rank as u32,
            quant_summary,
        )?;
        Qwen38LinearWeight::Dense(qkv_w)
    };

    let o_col_s = rank * q_local * hd;
    let o_col_e = o_col_s + q_local * hd;
    let o_proj = if let Some(w_fp8) = try_load_q38_fp8_col_sharded_deferred(
        inspector,
        runtime,
        aot,
        stream,
        &mut repack_guard,
        dense_quant,
        &o_name,
        o_col_s,
        o_col_e,
    )? {
        w_fp8
    } else {
        load_q38_col_sharded_dense(
            inspector,
            runtime,
            &o_name,
            o_col_s,
            o_col_e,
            meta.num_q_heads * hd,
            fp8_block_size,
            dense_quant,
            int8_sqnr_min_db,
            has_humming_int8,
            rank as u32,
            quant_summary,
        )?
    };
    repack_guard.sync_and_release()?;

    let (q_norm, _) = load_full_f16(inspector, runtime, &format!("{prefix}q_norm.weight"))?;
    let (k_norm, _) = load_full_f16(inspector, runtime, &format!("{prefix}k_norm.weight"))?;

    let k_scale = inspector
        .read_tensor_as_f32(&format!("{prefix}k_scale"))
        .ok()
        .and_then(|(v, _)| v.first().copied())
        .filter(|v| v.is_finite() && *v > 0.0)
        .unwrap_or(1.0);
    let v_scale = inspector
        .read_tensor_as_f32(&format!("{prefix}v_scale"))
        .ok()
        .and_then(|(v, _)| v.first().copied())
        .filter(|v| v.is_finite() && *v > 0.0)
        .unwrap_or(1.0);

    Ok(Q38FullAttnLayerWeights {
        qkv_proj,
        o_proj,
        q_norm,
        k_norm,
        is_gated_q,
        k_scale,
        v_scale,
    })
}

pub(crate) fn q38_mlp_nvfp4_prefetch_names(lp: &str, layer_idx: usize) -> Vec<String> {
    let prefix = format!("{lp}layers.{layer_idx}.mlp.");
    vec![
        format!("{prefix}gate_proj.weight"),
        format!("{prefix}gate_proj.weight_scale"),
        format!("{prefix}gate_proj.weight_scale_2"),
        format!("{prefix}up_proj.weight"),
        format!("{prefix}up_proj.weight_scale"),
        format!("{prefix}up_proj.weight_scale_2"),
        format!("{prefix}down_proj.weight"),
        format!("{prefix}down_proj.weight_scale"),
        format!("{prefix}down_proj.weight_scale_2"),
    ]
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn load_q38_mlp_layer(
    inspector: &RealCheckpointInspector,
    runtime: &Arc<CudaRuntime>,
    aot: &Sm75AotLibrary,
    stream: &CudaStream,
    prefix: &str,
    inter_start: usize,
    inter_end: usize,
    full_inter: usize,
    fp8_block_size: (usize, usize),
    dense_quant: DenseQuantMode,
    int8_sqnr_min_db: f32,
    has_humming_int8: bool,
    rank: u32,
    quant_summary: &mut Int8QuantSummary,
    prefetched: Option<&PrefetchedLayerRaw>,
) -> Result<Q38MlpWeights> {
    let gate_name = format!("{prefix}gate_proj.weight");
    let up_name = format!("{prefix}up_proj.weight");
    let down_name = format!("{prefix}down_proj.weight");
    let local_inter = inter_end - inter_start;

    let gu_nvfp4 = has_nvfp4_weight(inspector, &gate_name) && has_nvfp4_weight(inspector, &up_name);
    let dn_nvfp4 = has_nvfp4_weight(inspector, &down_name);

    // Contract C-502: Parallelize NVFP4 gate_up + down CPU prep with Rayon and batch BOTH GPU
    // repacks into ONE `stream.synchronize()` per layer via `DeferredSyncDrop`!
    if gu_nvfp4 && dn_nvfp4 {
        let (gu_res, dn_res) = rayon::join(
            || {
                prep_nvfp4_fused_gate_up(
                    inspector, &gate_name, &up_name, inter_start, inter_end, prefetched,
                )
            },
            || {
                prep_nvfp4_col_sharded_linear(
                    inspector, &down_name, inter_start, inter_end, prefetched,
                )
            },
        );
        let (gu_w, gu_s, gu_s2, gu_n, gu_k) = gu_res?;
        let (dn_w, dn_s, dn_s2, dn_n, dn_k) = dn_res?;
        let mut repack_guard = DeferredSyncDrop::new(stream);
        let gate_up_proj = enqueue_nvfp4_repack_deferred(
            runtime,
            aot,
            stream,
            &mut repack_guard,
            &gu_w,
            &gu_s,
            gu_s2,
            gu_n,
            gu_k,
        )?;
        let down_proj = enqueue_nvfp4_repack_deferred(
            runtime,
            aot,
            stream,
            &mut repack_guard,
            &dn_w,
            &dn_s,
            dn_s2,
            dn_n,
            dn_k,
        )?;
        repack_guard.sync_and_release()?;
        return Ok(Q38MlpWeights {
            gate_up_proj,
            down_proj,
        });
    }

    let mut repack_guard = DeferredSyncDrop::new(stream);
    let gate_up_proj = if gu_nvfp4 {
        let (gu_w, gu_s, gu_s2, gu_n, gu_k) = prep_nvfp4_fused_gate_up(
            inspector, &gate_name, &up_name, inter_start, inter_end, prefetched,
        )?;
        enqueue_nvfp4_repack_deferred(
            runtime,
            aot,
            stream,
            &mut repack_guard,
            &gu_w,
            &gu_s,
            gu_s2,
            gu_n,
            gu_k,
        )?
    } else if let Some(w_fp8) = try_load_q38_fp8_fused_rows_deferred(
        inspector,
        runtime,
        aot,
        stream,
        &mut repack_guard,
        dense_quant,
        &[
            (&gate_name, &[(inter_start, inter_end)]),
            (&up_name, &[(inter_start, inter_end)]),
        ],
    )? {
        w_fp8
    } else {
        let (g_h, _, k_dim) = decode_rows_host(inspector, &gate_name, &[(inter_start, inter_end)])?;
        let (u_h, _, _) = decode_rows_host(inspector, &up_name, &[(inter_start, inter_end)])?;
        let fused = SlicedWeightHost::concat(g_h, u_h);
        let w = quantize_and_upload_dense_weight(
            runtime,
            &format!("{prefix}gate_up_proj.weight"),
            fused,
            2 * local_inter,
            k_dim,
            dense_quant,
            int8_sqnr_min_db,
            has_humming_int8,
            rank,
            quant_summary,
        )?;
        Qwen38LinearWeight::Dense(w)
    };

    let down_proj = if dn_nvfp4 {
        let (dn_w, dn_s, dn_s2, dn_n, dn_k) = prep_nvfp4_col_sharded_linear(
            inspector, &down_name, inter_start, inter_end, prefetched,
        )?;
        enqueue_nvfp4_repack_deferred(
            runtime,
            aot,
            stream,
            &mut repack_guard,
            &dn_w,
            &dn_s,
            dn_s2,
            dn_n,
            dn_k,
        )?
    } else if let Some(w_fp8) = try_load_q38_fp8_col_sharded_deferred(
        inspector,
        runtime,
        aot,
        stream,
        &mut repack_guard,
        dense_quant,
        &down_name,
        inter_start,
        inter_end,
    )? {
        w_fp8
    } else {
        load_q38_col_sharded_dense(
            inspector,
            runtime,
            &down_name,
            inter_start,
            inter_end,
            full_inter,
            fp8_block_size,
            dense_quant,
            int8_sqnr_min_db,
            has_humming_int8,
            rank,
            quant_summary,
        )?
    };
    repack_guard.sync_and_release()?;

    Ok(Q38MlpWeights {
        gate_up_proj,
        down_proj,
    })
}

/* ========================================================================= */
/* Self-Contained Qwen3.8 Vision ViT Loader (Drift D9: Ephemeral / Resident) */
/* ========================================================================= */

fn read_vision_tensor_flat_f16(
    inspector: &RealCheckpointInspector,
    name: &str,
) -> Result<(Vec<u16>, Vec<usize>)> {
    let meta = inspector
        .tensor_meta(name)
        .ok_or_else(|| Sm75Error::Loader(format!("missing vision tensor '{name}'")))?;
    if meta.shape.len() <= 1 {
        return inspector.read_tensor_as_f16(name);
    }
    let rows = meta.shape[0];
    let (vals, _, _) = decode_rows_f16(inspector, name, &[(0, rows)])?;
    Ok((vals, meta.shape.clone()))
}

fn read_opt_vision_tensor_flat_f16(
    inspector: &RealCheckpointInspector,
    name: &str,
) -> Result<Option<Vec<u16>>> {
    if !inspector.has_tensor(name) {
        return Ok(None);
    }
    Ok(Some(read_vision_tensor_flat_f16(inspector, name)?.0))
}

/// Self-contained SM75 GPU `Qwen3VisionTransformer` loader for `Qwen3.8-27B` (`out_hidden_size = 5120`),
/// honoring `VisionEmbedMode` (`Ephemeral` 0-GiB idle VRAM default, `Resident`, or `Disabled`) and
/// supporting up to `MAX_VISION_IMAGES = 128` images with optional DeepStack mergers (Drift D9).
#[allow(clippy::too_many_arguments)]
pub(crate) fn load_q38_vision_transformer(
    inspector: &RealCheckpointInspector,
    runtime: &Arc<CudaRuntime>,
    aot: &Arc<Sm75AotLibrary>,
    device_id: i32,
    visual_prefix: Option<&str>,
    max_images_per_prompt: u32,
    mode: VisionEmbedMode,
) -> Result<Option<Qwen3VisionTransformer>> {
    if !mode.is_enabled() {
        return Ok(None);
    }
    let keys = match visual_prefix {
        Some(p) if !p.is_empty() => VisionWeightKeys::new(p),
        _ => VisionWeightKeys::qwen_default(),
    };
    if !inspector.has_tensor(&keys.patch_embed_proj_weight()) {
        return Ok(None);
    }

    let vit = if let Some(cfg_str) = inspector.read_config_json()? {
        match Qwen3VisionTransformer::from_config_json(&cfg_str) {
            Ok(v) => v,
            Err(_) => Qwen3VisionTransformer::qwen38_default()?,
        }
    } else {
        Qwen3VisionTransformer::qwen38_default()?
    };
    let vit = vit.with_max_images(max_images_per_prompt.clamp(1, MAX_VISION_IMAGES))?;
    let geom = vit.geometry().clone();

    let (patch_embed_weight, _) =
        read_vision_tensor_flat_f16(inspector, &keys.patch_embed_proj_weight())?;
    let patch_embed_bias =
        read_opt_vision_tensor_flat_f16(inspector, &keys.patch_embed_proj_bias())?;
    let (pos_table, pos_shape) =
        read_vision_tensor_flat_f16(inspector, &keys.pos_embed_weight())?;
    let num_pos_entries = pos_shape.first().copied().unwrap_or(2304);
    let side = (num_pos_entries as f64).sqrt().round() as u32;
    let (table_grid_h, table_grid_w) =
        if (side as usize) * (side as usize) == num_pos_entries && side > 0 {
            (side, side)
        } else {
            (48u32, (num_pos_entries / 48).max(1) as u32)
        };

    let mut layers = Vec::with_capacity(geom.depth as usize);
    for l in 0..geom.depth {
        layers.push(VisionLayerHostWeights {
            norm1_weight: read_vision_tensor_flat_f16(inspector, &keys.block_norm1_weight(l))?.0,
            norm1_bias: read_opt_vision_tensor_flat_f16(inspector, &keys.block_norm1_bias(l))?,
            qkv_weight: read_vision_tensor_flat_f16(inspector, &keys.block_attn_qkv_weight(l))?.0,
            qkv_bias: read_opt_vision_tensor_flat_f16(inspector, &keys.block_attn_qkv_bias(l))?,
            proj_weight: read_vision_tensor_flat_f16(inspector, &keys.block_attn_proj_weight(l))?.0,
            proj_bias: read_opt_vision_tensor_flat_f16(inspector, &keys.block_attn_proj_bias(l))?,
            norm2_weight: read_vision_tensor_flat_f16(inspector, &keys.block_norm2_weight(l))?.0,
            norm2_bias: read_opt_vision_tensor_flat_f16(inspector, &keys.block_norm2_bias(l))?,
            mlp_fc1_weight: read_vision_tensor_flat_f16(inspector, &keys.block_mlp_fc1_weight(l))?
                .0,
            mlp_fc1_bias: read_opt_vision_tensor_flat_f16(inspector, &keys.block_mlp_fc1_bias(l))?,
            mlp_fc2_weight: read_vision_tensor_flat_f16(inspector, &keys.block_mlp_fc2_weight(l))?
                .0,
            mlp_fc2_bias: read_opt_vision_tensor_flat_f16(inspector, &keys.block_mlp_fc2_bias(l))?,
        });
    }

    let merger = VisionMergerHostWeights {
        use_postshuffle_norm: false,
        norm_weight: read_vision_tensor_flat_f16(inspector, &keys.merger_norm_weight())?.0,
        norm_bias: read_opt_vision_tensor_flat_f16(inspector, &keys.merger_norm_bias())?,
        fc1_weight: read_vision_tensor_flat_f16(inspector, &keys.merger_fc1_weight())?.0,
        fc1_bias: read_opt_vision_tensor_flat_f16(inspector, &keys.merger_fc1_bias())?,
        fc2_weight: read_vision_tensor_flat_f16(inspector, &keys.merger_fc2_weight())?.0,
        fc2_bias: read_opt_vision_tensor_flat_f16(inspector, &keys.merger_fc2_bias())?,
    };

    let mut deepstack_mergers = Vec::new();
    for (tap_idx, &layer_idx) in geom.deepstack_visual_indexes.iter().enumerate() {
        if inspector.has_tensor(&keys.deepstack_merger_norm_weight(tap_idx)) {
            deepstack_mergers.push((
                layer_idx,
                VisionMergerHostWeights {
                    use_postshuffle_norm: true,
                    norm_weight: read_vision_tensor_flat_f16(
                        inspector,
                        &keys.deepstack_merger_norm_weight(tap_idx),
                    )?
                    .0,
                    norm_bias: read_opt_vision_tensor_flat_f16(
                        inspector,
                        &keys.deepstack_merger_norm_bias(tap_idx),
                    )?,
                    fc1_weight: read_vision_tensor_flat_f16(
                        inspector,
                        &keys.deepstack_merger_fc1_weight(tap_idx),
                    )?
                    .0,
                    fc1_bias: read_opt_vision_tensor_flat_f16(
                        inspector,
                        &keys.deepstack_merger_fc1_bias(tap_idx),
                    )?,
                    fc2_weight: read_vision_tensor_flat_f16(
                        inspector,
                        &keys.deepstack_merger_fc2_weight(tap_idx),
                    )?
                    .0,
                    fc2_bias: read_opt_vision_tensor_flat_f16(
                        inspector,
                        &keys.deepstack_merger_fc2_bias(tap_idx),
                    )?,
                },
            ));
        }
    }

    let host_weights = VisionHostWeights {
        patch_embed_weight,
        patch_embed_bias,
        pos_table,
        table_grid_h,
        table_grid_w,
        layers,
        merger,
        deepstack_mergers,
    };

    let vit = vit.with_gpu_backend_for_mode(
        mode,
        Arc::clone(runtime),
        Arc::clone(aot),
        Arc::new(host_weights),
        DEFAULT_VIT_ARENA_BYTES,
        device_id,
    )?;
    Ok(Some(vit))
}
