//! Checkpoint loading, NVFP4 sharding/repacking, and `Qwen4DFlash2GpuDrafter::load*`.

use super::*;

pub(super) fn has_nvfp4_weight(inspector: &RealCheckpointInspector, weight_name: &str) -> bool {
    let stem = weight_name.strip_suffix(".weight").unwrap_or(weight_name);
    inspector.has_tensor(&format!("{stem}.weight_scale_2"))
        && inspector
            .tensor_meta(weight_name)
            .is_some_and(|m| m.dtype == SafeDType::U8)
}

/// Rescale FP8 E4M3FN group-16 scales for 3-way fused `qkv_proj = [q_proj, k_proj, v_proj]`
/// onto one common tensor-level FP32 `s2_fused = max(|q_s2|, |k_s2|, |v_s2|, 1e-30)`.
pub(super) fn fuse_nvfp4_qkv_scales(
    q_scale: &[u8],
    q_s2: f32,
    k_scale: &[u8],
    k_s2: f32,
    v_scale: &[u8],
    v_s2: f32,
) -> (Vec<u8>, f32) {
    let s2_fused = q_s2.abs().max(k_s2.abs()).max(v_s2.abs()).max(1e-30);
    let mut fused = Vec::with_capacity(q_scale.len() + k_scale.len() + v_scale.len());
    for (sl, s2) in [(q_scale, q_s2), (k_scale, k_s2), (v_scale, v_s2)] {
        let ratio = s2 / s2_fused;
        if (ratio - 1.0).abs() < 1e-7 {
            fused.extend_from_slice(sl);
        } else {
            for &b in sl {
                fused.push(f32_to_fp8_e4m3fn(fp8_e4m3fn_to_f32(b) * ratio));
            }
        }
    }
    (fused, s2_fused)
}

/// Repack packed NVFP4 U8 bytes into SM75 Humming layout on `RealCuda` when `aot` is present,
/// or upload directly on `MockCpu` / unit tests.
pub(super) fn repack_or_upload_nvfp4(
    runtime: &Arc<CudaRuntime>,
    aot: Option<&Sm75AotLibrary>,
    stream: &CudaStream,
    packed_bytes: &[u8],
    shape_n: usize,
    shape_k: usize,
) -> Result<DeviceBuffer> {
    if runtime.backend() == CudaBackend::RealCuda {
        if let Some(lib) = aot {
            let d_src = upload_bytes(runtime, packed_bytes)?;
            let d_repacked = runtime.alloc_device(packed_bytes.len().max(16))?;
            let rargs = Sm75HummingRepackArgs {
                src_weight: d_src.as_ptr(),
                dst_repacked: d_repacked.raw_mut_ptr(),
                num_experts: 1,
                shape_n: shape_n as i32,
                shape_k: shape_k as i32,
                weight_bits: 4,
            };
            unsafe {
                lib.humming_repack_weight(&rargs, stream.raw())?;
            }
            stream.synchronize()?;
            return Ok(d_repacked);
        }
    }
    upload_bytes(runtime, packed_bytes)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn load_dflash2_nvfp4_row_sharded(
    inspector: &RealCheckpointInspector,
    runtime: &Arc<CudaRuntime>,
    aot: Option<&Sm75AotLibrary>,
    stream: &CudaStream,
    weight_name: &str,
    row_start: usize,
    row_end: usize,
) -> Result<DFlash2LinearWeight> {
    let bundle = inspector.read_nvfp4_linear_bundle(weight_name)?;
    let local_n = row_end.saturating_sub(row_start);
    let shape_k = bundle.shape_k;
    let k_bytes = shape_k / 2;
    let num_groups_k = shape_k / 16;
    if local_n == 0 || local_n % 64 != 0 || row_start % 64 != 0 || row_end > bundle.shape_n {
        return Err(Sm75Error::InvalidConfig(format!(
            "DFlash2 NVFP4 row slice [{row_start}..{row_end}) for '{weight_name}' (N={}) must be 64-aligned",
            bundle.shape_n
        )));
    }
    let w_slice = &bundle.weight_packed[row_start * k_bytes..row_end * k_bytes];
    let mut s_slice = Vec::with_capacity(num_groups_k * local_n);
    for g in 0..num_groups_k {
        let base = g * bundle.shape_n;
        s_slice.extend_from_slice(&bundle.weight_scale_humming[base + row_start..base + row_end]);
    }
    let repacked = repack_or_upload_nvfp4(runtime, aot, stream, w_slice, local_n, shape_k)?;
    Ok(DFlash2LinearWeight::Nvfp4 {
        repacked,
        scale: upload_bytes(runtime, &s_slice)?,
        scale2: upload_f32(runtime, &[bundle.weight_scale_2])?,
        shape_n: local_n,
        shape_k,
    })
}

#[allow(clippy::too_many_arguments)]
pub(super) fn load_dflash2_nvfp4_col_sharded(
    inspector: &RealCheckpointInspector,
    runtime: &Arc<CudaRuntime>,
    aot: Option<&Sm75AotLibrary>,
    stream: &CudaStream,
    weight_name: &str,
    col_start: usize,
    col_end: usize,
) -> Result<DFlash2LinearWeight> {
    let bundle = inspector.read_nvfp4_linear_bundle(weight_name)?;
    let shape_n = bundle.shape_n;
    let local_k = col_end.saturating_sub(col_start);
    if local_k == 0 || col_start % 16 != 0 || local_k % 16 != 0 || col_end > bundle.shape_k {
        return Err(Sm75Error::InvalidConfig(format!(
            "DFlash2 NVFP4 col slice [{col_start}..{col_end}) for '{weight_name}' (K={}) must be 16-aligned",
            bundle.shape_k
        )));
    }
    let full_k_bytes = bundle.shape_k / 2;
    let local_k_bytes = local_k / 2;
    let b0 = col_start / 2;
    let b1 = b0 + local_k_bytes;
    let mut w_sl = Vec::with_capacity(shape_n * local_k_bytes);
    if col_start == 0 && local_k == bundle.shape_k {
        w_sl.extend_from_slice(&bundle.weight_packed);
    } else {
        for r in 0..shape_n {
            w_sl.extend_from_slice(
                &bundle.weight_packed[r * full_k_bytes + b0..r * full_k_bytes + b1],
            );
        }
    }
    let g0 = col_start / 16;
    let g1 = col_end / 16;
    let s_sl = &bundle.weight_scale_humming[g0 * shape_n..g1 * shape_n];
    let repacked = repack_or_upload_nvfp4(runtime, aot, stream, &w_sl, shape_n, local_k)?;
    Ok(DFlash2LinearWeight::Nvfp4 {
        repacked,
        scale: upload_bytes(runtime, s_sl)?,
        scale2: upload_f32(runtime, &[bundle.weight_scale_2])?,
        shape_n,
        shape_k: local_k,
    })
}

#[allow(clippy::too_many_arguments)]
pub(super) fn load_dflash2_nvfp4_fused_qkv(
    inspector: &RealCheckpointInspector,
    runtime: &Arc<CudaRuntime>,
    aot: Option<&Sm75AotLibrary>,
    stream: &CudaStream,
    q_name: &str,
    k_name: &str,
    v_name: &str,
    q_range: (usize, usize),
    kv_range: (usize, usize),
) -> Result<DFlash2LinearWeight> {
    let qb = inspector.read_nvfp4_linear_bundle(q_name)?;
    let kb = inspector.read_nvfp4_linear_bundle(k_name)?;
    let vb = inspector.read_nvfp4_linear_bundle(v_name)?;
    if qb.shape_k != kb.shape_k || kb.shape_k != vb.shape_k {
        return Err(Sm75Error::InvalidConfig(format!(
            "DFlash2 NVFP4 QKV K mismatch: q={}, k={}, v={}",
            qb.shape_k, kb.shape_k, vb.shape_k
        )));
    }
    let shape_k = qb.shape_k;
    let k_bytes = shape_k / 2;
    let num_groups_k = shape_k / 16;
    let q_n = q_range.1.saturating_sub(q_range.0);
    let kv_n = kv_range.1.saturating_sub(kv_range.0);
    let qkv_n = q_n + 2 * kv_n;
    if qkv_n == 0 || qkv_n % 64 != 0 {
        return Err(Sm75Error::InvalidConfig(format!(
            "DFlash2 NVFP4 fused QKV N={qkv_n} must be 64-aligned"
        )));
    }

    let q_stem = q_name.strip_suffix(".weight").unwrap_or(q_name);
    let k_stem = k_name.strip_suffix(".weight").unwrap_or(k_name);
    let v_stem = v_name.strip_suffix(".weight").unwrap_or(v_name);
    let (qs_raw, _) = inspector.read_tensor_bytes(&format!("{q_stem}.weight_scale"))?;
    let (ks_raw, _) = inspector.read_tensor_bytes(&format!("{k_stem}.weight_scale"))?;
    let (vs_raw, _) = inspector.read_tensor_bytes(&format!("{v_stem}.weight_scale"))?;

    let mut w_cat = Vec::with_capacity(qkv_n * k_bytes);
    w_cat.extend_from_slice(&qb.weight_packed[q_range.0 * k_bytes..q_range.1 * k_bytes]);
    w_cat.extend_from_slice(&kb.weight_packed[kv_range.0 * k_bytes..kv_range.1 * k_bytes]);
    w_cat.extend_from_slice(&vb.weight_packed[kv_range.0 * k_bytes..kv_range.1 * k_bytes]);

    let qs_sl = &qs_raw[q_range.0 * num_groups_k..q_range.1 * num_groups_k];
    let ks_sl = &ks_raw[kv_range.0 * num_groups_k..kv_range.1 * num_groups_k];
    let vs_sl = &vs_raw[kv_range.0 * num_groups_k..kv_range.1 * num_groups_k];
    let (s_cat_raw, s2_fused) = fuse_nvfp4_qkv_scales(
        qs_sl,
        qb.weight_scale_2,
        ks_sl,
        kb.weight_scale_2,
        vs_sl,
        vb.weight_scale_2,
    );
    let s_humming = transform_humming_nvfp4_weight_scale(&s_cat_raw, qkv_n, num_groups_k)?;
    let repacked = repack_or_upload_nvfp4(runtime, aot, stream, &w_cat, qkv_n, shape_k)?;
    Ok(DFlash2LinearWeight::Nvfp4 {
        repacked,
        scale: upload_bytes(runtime, &s_humming)?,
        scale2: upload_f32(runtime, &[s2_fused])?,
        shape_n: qkv_n,
        shape_k,
    })
}

#[allow(clippy::too_many_arguments)]
pub(super) fn load_dflash2_nvfp4_fused_gate_up(
    inspector: &RealCheckpointInspector,
    runtime: &Arc<CudaRuntime>,
    aot: Option<&Sm75AotLibrary>,
    stream: &CudaStream,
    gate_name: &str,
    up_name: &str,
    row_start: usize,
    row_end: usize,
) -> Result<DFlash2LinearWeight> {
    let gb = inspector.read_nvfp4_linear_bundle(gate_name)?;
    let ub = inspector.read_nvfp4_linear_bundle(up_name)?;
    if gb.shape_n != ub.shape_n || gb.shape_k != ub.shape_k {
        return Err(Sm75Error::InvalidConfig(format!(
            "DFlash2 NVFP4 gate/up shape mismatch: [{},{}] vs [{},{}]",
            gb.shape_n, gb.shape_k, ub.shape_n, ub.shape_k
        )));
    }
    let local_n = row_end.saturating_sub(row_start);
    let shape_k = gb.shape_k;
    let k_bytes = shape_k / 2;
    let num_groups_k = shape_k / 16;
    if local_n == 0 || (2 * local_n) % 64 != 0 || row_end > gb.shape_n {
        return Err(Sm75Error::InvalidConfig(format!(
            "DFlash2 NVFP4 gate_up row slice [{row_start}..{row_end}) incompatible with N={}",
            gb.shape_n
        )));
    }
    let g_stem = gate_name.strip_suffix(".weight").unwrap_or(gate_name);
    let u_stem = up_name.strip_suffix(".weight").unwrap_or(up_name);
    let (gs_raw, _) = inspector.read_tensor_bytes(&format!("{g_stem}.weight_scale"))?;
    let (us_raw, _) = inspector.read_tensor_bytes(&format!("{u_stem}.weight_scale"))?;

    let mut w_cat = Vec::with_capacity(2 * local_n * k_bytes);
    w_cat.extend_from_slice(&gb.weight_packed[row_start * k_bytes..row_end * k_bytes]);
    w_cat.extend_from_slice(&ub.weight_packed[row_start * k_bytes..row_end * k_bytes]);

    let gs_sl = &gs_raw[row_start * num_groups_k..row_end * num_groups_k];
    let us_sl = &us_raw[row_start * num_groups_k..row_end * num_groups_k];
    let (s_cat_raw, s2_fused) =
        fuse_nvfp4_w13_scales(gs_sl, gb.weight_scale_2, us_sl, ub.weight_scale_2);
    let s_humming = transform_humming_nvfp4_weight_scale(&s_cat_raw, 2 * local_n, num_groups_k)?;
    let repacked = repack_or_upload_nvfp4(runtime, aot, stream, &w_cat, 2 * local_n, shape_k)?;
    Ok(DFlash2LinearWeight::Nvfp4 {
        repacked,
        scale: upload_bytes(runtime, &s_humming)?,
        scale2: upload_f32(runtime, &[s2_fused])?,
        shape_n: 2 * local_n,
        shape_k,
    })
}

#[allow(clippy::too_many_arguments)]
pub(super) fn load_dflash2_nvfp4_presplit_gate_up(
    inspector: &RealCheckpointInspector,
    runtime: &Arc<CudaRuntime>,
    aot: Option<&Sm75AotLibrary>,
    stream: &CudaStream,
    gu_name: &str,
    inter_full: usize,
    row_start: usize,
    row_end: usize,
) -> Result<DFlash2LinearWeight> {
    let b = inspector.read_nvfp4_linear_bundle(gu_name)?;
    let local_n = row_end.saturating_sub(row_start);
    let shape_k = b.shape_k;
    let k_bytes = shape_k / 2;
    let num_groups_k = shape_k / 16;
    if local_n == 0 || (2 * local_n) % 64 != 0 || inter_full + row_end > b.shape_n {
        return Err(Sm75Error::InvalidConfig(format!(
            "DFlash2 NVFP4 fused gate_up_proj slice [{row_start}..{row_end}) out of bounds for N={}",
            b.shape_n
        )));
    }
    let stem = gu_name.strip_suffix(".weight").unwrap_or(gu_name);
    let (s_raw, _) = inspector.read_tensor_bytes(&format!("{stem}.weight_scale"))?;
    let mut w_cat = Vec::with_capacity(2 * local_n * k_bytes);
    w_cat.extend_from_slice(&b.weight_packed[row_start * k_bytes..row_end * k_bytes]);
    w_cat.extend_from_slice(
        &b.weight_packed[(inter_full + row_start) * k_bytes..(inter_full + row_end) * k_bytes],
    );
    let mut s_cat = Vec::with_capacity(2 * local_n * num_groups_k);
    s_cat.extend_from_slice(&s_raw[row_start * num_groups_k..row_end * num_groups_k]);
    s_cat.extend_from_slice(
        &s_raw[(inter_full + row_start) * num_groups_k..(inter_full + row_end) * num_groups_k],
    );
    let s_humming = transform_humming_nvfp4_weight_scale(&s_cat, 2 * local_n, num_groups_k)?;
    let repacked = repack_or_upload_nvfp4(runtime, aot, stream, &w_cat, 2 * local_n, shape_k)?;
    Ok(DFlash2LinearWeight::Nvfp4 {
        repacked,
        scale: upload_bytes(runtime, &s_humming)?,
        scale2: upload_f32(runtime, &[b.weight_scale_2])?,
        shape_n: 2 * local_n,
        shape_k,
    })
}

#[allow(clippy::too_many_arguments)]
pub(super) fn load_conv_weights(
    inspector: &RealCheckpointInspector,
    runtime: &Arc<CudaRuntime>,
    prefix: &str,
    hidden_size: usize,
    taps: usize,
    num_groups: usize,
    dense_quant: DenseQuantMode,
    exclude_quant: bool,
    int8_sqnr_min_db: f32,
    has_humming_int8: bool,
    rank: u32,
    quant_summary: &mut Int8QuantSummary,
) -> Result<DFlash2ConvWeights> {
    let base_name = resolve_required(
        inspector,
        &[
            format!("{prefix}.base_kernel"),
            format!("{prefix}.base_kernel.weight"),
        ],
        &format!("{prefix}.base_kernel"),
    )?;
    let (base_raw, base_meta) = inspector.read_tensor_bytes(&base_name)?;
    let expected_side_elems = taps * hidden_size;
    let total_elems: usize = base_meta.shape.iter().product();
    if total_elems != 2 * expected_side_elems {
        return Err(Sm75Error::Loader(format!(
            "DFlash2 '{base_name}' expected {} elements ([2, {taps}, {hidden_size}]), got shape {:?}",
            2 * expected_side_elems,
            base_meta.shape
        )));
    }
    let all_base_f16 = decode_raw_slice_f16(base_raw, base_meta.dtype, total_elems, &base_name)?;
    let base_prepare = upload_f16(runtime, &all_base_f16[..expected_side_elems])?;
    let base_finish = upload_f16(runtime, &all_base_f16[expected_side_elems..])?;

    // Keep `kernel_projection.weight [2 * taps * num_groups, hidden_size]` fused so prepare+finish
    // deltas execute in 1 single GEMM (consumed via `delta_row_stride = 2 * taps * num_groups`).
    let proj_name = resolve_required(
        inspector,
        &[
            format!("{prefix}.kernel_projection.weight"),
            format!("{prefix}.kernel_projection"),
        ],
        &format!("{prefix}.kernel_projection"),
    )?;
    let proj_total_rows = 2 * taps * num_groups;
    let eff_quant = if exclude_quant {
        DenseQuantMode::Fp16
    } else {
        dense_quant
    };
    let (proj_host, _, _) = decode_rows_host(inspector, &proj_name, &[(0, proj_total_rows)])?;
    let proj_both = DFlash2LinearWeight::Dense(quantize_and_upload_dense_weight(
        runtime,
        &proj_name,
        proj_host,
        proj_total_rows,
        hidden_size,
        eff_quant,
        int8_sqnr_min_db,
        has_humming_int8,
        rank,
        quant_summary,
    )?);

    Ok(DFlash2ConvWeights {
        base_prepare,
        base_finish,
        proj_both,
    })
}

/// Load DFlash2 per-layer `q_proj` / `k_proj` / `v_proj`:
/// - Checkpoint-native ModelOpt `W4A16_NVFP4` (Muse-Glimmer assistant, not in `exclude_modules`):
///   fuses `[q, k, v]` into one `FusedNvfp4 { qkv_proj }` hitting Humming AOT `"muse_glimmer"` QKV!
/// - `--dense-quant fp16`: keeps exact `Split` FP16 weights with zero duplicate VRAM;
/// - `--dense-quant int8-group128` / `w8a16`: fuses into single-copy `qkv_proj [q_rows + 2*kv_rows, H]`
///   (draft attention) and `kv_proj [2*kv_rows, H]` (context KV append) when aligned & passing SQNR,
///   cleanly falling back to `Split` FP16 on SQNR failure with exact FP16 VRAM parity.
#[allow(clippy::too_many_arguments)]
pub(super) fn load_dflash2_qkv_weights(
    inspector: &RealCheckpointInspector,
    runtime: &Arc<CudaRuntime>,
    aot: Option<&Sm75AotLibrary>,
    stream: &CudaStream,
    cfg: &DFlash2DraftConfig,
    lp: &str,
    r: usize,
    q_rows: usize,
    kv_rank: usize,
    kv_rows: usize,
    dense_quant: DenseQuantMode,
    int8_sqnr_min_db: f32,
    has_humming_int8: bool,
    rank: u32,
    quant_summary: &mut Int8QuantSummary,
) -> Result<DFlash2QkvWeights> {
    let q_name = format!("{lp}self_attn.q_proj.weight");
    let k_name = format!("{lp}self_attn.k_proj.weight");
    let v_name = format!("{lp}self_attn.v_proj.weight");
    let q_range = [(r * q_rows, (r + 1) * q_rows)];
    let kv_range = [(kv_rank * kv_rows, (kv_rank + 1) * kv_rows)];

    if !cfg.is_nvfp4_excluded(&q_name)
        && !cfg.is_nvfp4_excluded(&k_name)
        && !cfg.is_nvfp4_excluded(&v_name)
        && has_nvfp4_weight(inspector, &q_name)
        && has_nvfp4_weight(inspector, &k_name)
        && has_nvfp4_weight(inspector, &v_name)
    {
        let qkv_proj = load_dflash2_nvfp4_fused_qkv(
            inspector,
            runtime,
            aot,
            stream,
            &q_name,
            &k_name,
            &v_name,
            q_range[0],
            kv_range[0],
        )?;
        return Ok(DFlash2QkvWeights::FusedNvfp4 { qkv_proj });
    }

    if dense_quant == DenseQuantMode::Fp16 {
        let (q_f16, _, _) = decode_rows_f16(inspector, &q_name, &q_range)?;
        let (k_f16, _, _) = decode_rows_f16(inspector, &k_name, &kv_range)?;
        let (v_f16, _, _) = decode_rows_f16(inspector, &v_name, &kv_range)?;
        return Ok(DFlash2QkvWeights::Split {
            q_proj: DFlash2LinearWeight::Dense(DenseLinearWeight::Fp16(upload_f16(runtime, &q_f16)?)),
            k_proj: DFlash2LinearWeight::Dense(DenseLinearWeight::Fp16(upload_f16(runtime, &k_f16)?)),
            v_proj: DFlash2LinearWeight::Dense(DenseLinearWeight::Fp16(upload_f16(runtime, &v_f16)?)),
        });
    }

    let (q_host, q_n, q_k) = decode_rows_host(inspector, &q_name, &q_range)?;
    let (k_host, k_n, k_k) = decode_rows_host(inspector, &k_name, &kv_range)?;
    let (v_host, v_n, v_k) = decode_rows_host(inspector, &v_name, &kv_range)?;
    let kv_n = k_n + v_n;
    let qkv_n = q_n + kv_n;
    let qkv_name = format!("{lp}self_attn.qkv_proj.weight");
    let kv_name = format!("{lp}self_attn.kv_proj.weight");
    let can_fuse = q_k == k_k
        && k_k == v_k
        && !should_never_quantize_tensor(&qkv_name, qkv_n, q_k)
        && !should_never_quantize_tensor(&kv_name, kv_n, k_k);

    if can_fuse {
        let kv_host = SlicedWeightHost::concat(k_host, v_host);
        let kv_qw = kv_host.quantize_int8_g128(kv_n, k_k, true, int8_sqnr_min_db)?;
        let qkv_host = SlicedWeightHost::concat(q_host, kv_host);
        let qkv_qw = qkv_host.quantize_int8_g128(qkv_n, q_k, true, int8_sqnr_min_db)?;

        if qkv_qw.passed_sqnr && kv_qw.passed_sqnr {
            let is_w8a16 = dense_quant == DenseQuantMode::W8A16;
            let fp16_baseline = qkv_n * q_k * 2;
            let qkv_bytes = qkv_qw.qweight_flat.len() + qkv_qw.w_scale.len() * 4;
            let kv_bytes = kv_qw.qweight_flat.len() + kv_qw.w_scale.len() * 4;
            let net_saved = fp16_baseline.saturating_sub(qkv_bytes + kv_bytes) as u64;
            quant_summary.record_quantized(is_w8a16, qkv_qw.sqnr_db, net_saved);
            quant_summary.record_quantized(is_w8a16, kv_qw.sqnr_db, 0);

            let qkv_flat = Arc::new(Int8FlatWeight {
                qweight_flat: upload_bytes(
                    runtime,
                    bytemuck::cast_slice::<i8, u8>(&qkv_qw.qweight_flat),
                )?,
                w_scale: upload_f32(runtime, &qkv_qw.w_scale)?,
                n: qkv_qw.n,
                k: qkv_qw.k,
                bs_is_humming_layout: qkv_qw.bs_is_humming_layout,
                humming_supported: AtomicBool::new(has_humming_int8 && qkv_qw.bs_is_humming_layout),
                humming_sk_supported: AtomicBool::new(
                    has_humming_int8
                        && qkv_qw.bs_is_humming_layout
                        && humming_int8_prefers_stream_k(qkv_qw.n, qkv_qw.k),
                ),
                cublaslt_per_ch: None,
            });
            let kv_flat = Arc::new(Int8FlatWeight {
                qweight_flat: upload_bytes(
                    runtime,
                    bytemuck::cast_slice::<i8, u8>(&kv_qw.qweight_flat),
                )?,
                w_scale: upload_f32(runtime, &kv_qw.w_scale)?,
                n: kv_qw.n,
                k: kv_qw.k,
                bs_is_humming_layout: kv_qw.bs_is_humming_layout,
                humming_supported: AtomicBool::new(has_humming_int8 && kv_qw.bs_is_humming_layout),
                humming_sk_supported: AtomicBool::new(
                    has_humming_int8
                        && kv_qw.bs_is_humming_layout
                        && humming_int8_prefers_stream_k(kv_qw.n, kv_qw.k),
                ),
                cublaslt_per_ch: None,
            });
            let (qkv_proj, kv_proj) = if is_w8a16 {
                (
                    DFlash2LinearWeight::Dense(DenseLinearWeight::Int8W8A16(qkv_flat)),
                    DFlash2LinearWeight::Dense(DenseLinearWeight::Int8W8A16(kv_flat)),
                )
            } else {
                (
                    DFlash2LinearWeight::Dense(DenseLinearWeight::Int8W8A8(qkv_flat)),
                    DFlash2LinearWeight::Dense(DenseLinearWeight::Int8W8A8(kv_flat)),
                )
            };
            return Ok(DFlash2QkvWeights::FusedInt8 { qkv_proj, kv_proj });
        }

        // SQNR below threshold -> record fallback and slice back into zero-redundancy FP16 Split.
        quant_summary.record_fallback();
        quant_summary.record_fallback();
        if rank == 0 {
            tracing::warn!(
                rank,
                layer_prefix = lp,
                qkv_sqnr_db = format_args!("{:.2}", qkv_qw.sqnr_db),
                kv_sqnr_db = format_args!("{:.2}", kv_qw.sqnr_db),
                min_sqnr_db = format_args!("{:.2}", int8_sqnr_min_db),
                "DFlash2 fused qkv/kv INT8 SQNR below threshold; auto-falling back to FP16 Split"
            );
        }
        let all_f16 = qkv_host.into_f16_vec();
        let q_elems = q_n * q_k;
        let k_elems = k_n * k_k;
        return Ok(DFlash2QkvWeights::Split {
            q_proj: DFlash2LinearWeight::Dense(DenseLinearWeight::Fp16(upload_f16(
                runtime,
                &all_f16[..q_elems],
            )?)),
            k_proj: DFlash2LinearWeight::Dense(DenseLinearWeight::Fp16(upload_f16(
                runtime,
                &all_f16[q_elems..q_elems + k_elems],
            )?)),
            v_proj: DFlash2LinearWeight::Dense(DenseLinearWeight::Fp16(upload_f16(
                runtime,
                &all_f16[q_elems + k_elems..],
            )?)),
        });
    }

    let q_proj = DFlash2LinearWeight::Dense(quantize_and_upload_dense_weight(
        runtime,
        &q_name,
        q_host,
        q_n,
        q_k,
        dense_quant,
        int8_sqnr_min_db,
        has_humming_int8,
        rank,
        quant_summary,
    )?);
    let k_proj = DFlash2LinearWeight::Dense(quantize_and_upload_dense_weight(
        runtime,
        &k_name,
        k_host,
        k_n,
        k_k,
        dense_quant,
        int8_sqnr_min_db,
        has_humming_int8,
        rank,
        quant_summary,
    )?);
    let v_proj = DFlash2LinearWeight::Dense(quantize_and_upload_dense_weight(
        runtime,
        &v_name,
        v_host,
        v_n,
        v_k,
        dense_quant,
        int8_sqnr_min_db,
        has_humming_int8,
        rank,
        quant_summary,
    )?);
    Ok(DFlash2QkvWeights::Split {
        q_proj,
        k_proj,
        v_proj,
    })
}


impl Qwen4DFlash2GpuDrafter {
    /// Load all real DFlash2 Safetensors weights (legacy FP16 compatibility signature preserved
    /// for `spec_gpu.rs` and existing tests; delegates to [`Self::load_with_quant`]).
    #[allow(clippy::too_many_arguments)]
    pub fn load(
        draft_model_path: &str,
        requested_num_spec_tokens: u32,
        requested_block_size: u32,
        rank: u32,
        world_size: u32,
        device_id: i32,
        runtime: &Arc<CudaRuntime>,
        max_num_seqs: usize,
    ) -> Result<Self> {
        Self::load_with_quant(
            draft_model_path,
            requested_num_spec_tokens,
            requested_block_size,
            rank,
            world_size,
            device_id,
            runtime,
            max_num_seqs,
            DenseQuantMode::Fp16,
            LmHeadQuantMode::Fp16,
            DEFAULT_INT8_SQNR_MIN_DB,
            false,
            0,
        )
    }

    /// Load all real DFlash2 Safetensors weights with Wave R1-B SM75 native INT8 `Group128`
    /// online quantization and allocate the 5-layer SWA Context KV Ring Pool on `device_id`.
    #[allow(clippy::too_many_arguments)]
    pub fn load_with_quant(
        draft_model_path: &str,
        requested_num_spec_tokens: u32,
        requested_block_size: u32,
        rank: u32,
        world_size: u32,
        device_id: i32,
        runtime: &Arc<CudaRuntime>,
        max_num_seqs: usize,
        dense_quant: DenseQuantMode,
        lm_head_quant: LmHeadQuantMode,
        int8_sqnr_min_db: f32,
        has_humming_int8: bool,
        num_sms: u32,
    ) -> Result<Self> {
        Self::load_with_quant_and_aot(
            draft_model_path,
            requested_num_spec_tokens,
            requested_block_size,
            rank,
            world_size,
            device_id,
            runtime,
            None,
            max_num_seqs,
            dense_quant,
            lm_head_quant,
            int8_sqnr_min_db,
            has_humming_int8,
            num_sms,
        )
    }

    /// Generalized loader supporting BOTH Qwen4 DFlash2-7 (BF16/INT8) and
    /// `meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant` (`W4A16_NVFP4`, repacked via `aot`
    /// for Humming SM75 AOT `"muse_glimmer"` kernels).
    #[allow(clippy::too_many_arguments)]
    pub fn load_with_quant_and_aot(
        draft_model_path: &str,
        requested_num_spec_tokens: u32,
        requested_block_size: u32,
        rank: u32,
        world_size: u32,
        device_id: i32,
        runtime: &Arc<CudaRuntime>,
        aot: Option<&Sm75AotLibrary>,
        max_num_seqs: usize,
        dense_quant: DenseQuantMode,
        lm_head_quant: LmHeadQuantMode,
        int8_sqnr_min_db: f32,
        has_humming_int8: bool,
        num_sms: u32,
    ) -> Result<Self> {
        let trimmed = draft_model_path.trim();
        if trimmed.is_empty() {
            return Err(Sm75Error::InvalidConfig(
                "DFlash2 draft_model_path must be non-empty".to_string(),
            ));
        }

        runtime.set_device(device_id)?;
        let load_stream = runtime.create_stream()?;
        let path = Path::new(trimmed);
        let mut cfg = DFlash2DraftConfig::load_from_dir(path)?;
        let inspector = RealCheckpointInspector::open(path)?;

        // Auto-detect optional `model.` prefix.
        let prefix = if inspector.has_tensor("fc.weight") {
            ""
        } else if inspector.has_tensor("model.fc.weight") {
            "model."
        } else {
            return Err(Sm75Error::Loader(format!(
                "DFlash2 checkpoint '{}' missing 'fc.weight' or 'model.fc.weight'",
                path.display()
            )));
        };

        let tp = world_size.max(1) as usize;
        let r = rank as usize;
        if r >= tp {
            return Err(Sm75Error::InvalidConfig(format!(
                "DFlash2 rank={r} >= world_size={tp}"
            )));
        }

        // Verify actual tensor shapes against config.json (handling packed NVFP4 U8 `K/2` dim!).
        let fc_name = format!("{prefix}fc.weight");
        let fc_meta = inspector
            .tensor_meta(&fc_name)
            .ok_or_else(|| Sm75Error::Loader(format!("missing '{fc_name}'")))?;
        if fc_meta.shape.len() != 2 {
            return Err(Sm75Error::Loader(format!(
                "DFlash2 '{fc_name}' expected 2D, got {:?}",
                fc_meta.shape
            )));
        }
        let fc_is_nvfp4 = has_nvfp4_weight(&inspector, &fc_name) && !cfg.is_nvfp4_excluded(&fc_name);
        cfg.hidden_size = fc_meta.shape[0];
        let fc_in_dim = if fc_is_nvfp4 || fc_meta.dtype == SafeDType::U8 {
            fc_meta.shape[1] * 2
        } else {
            fc_meta.shape[1]
        };
        if fc_meta.dtype == SafeDType::BF16 {
            cfg.is_bf16_checkpoint = true;
        }
        let env_sm75_transport = std::env::var("VLLM_DFLASH2_SM75_TRANSPORT")
            .map(|v| v.trim() != "0")
            .unwrap_or(true);
        let use_sm75_transport =
            env_sm75_transport && cfg.is_bf16_checkpoint && !cfg.is_w4a16_nvfp4() && !fc_is_nvfp4;
        let graph_enabled = std::env::var("SM75_DFLASH2_DISABLE_GRAPH")
            .map(|v| v.trim() != "1")
            .unwrap_or(true);
        let mlp_accum_limit = DFLASH2_SM75_HALF_PAYLOAD_LIMIT / (tp as f32);

        if !cfg.is_neox_style {
            tracing::warn!(
                path = %path.display(),
                "DFlash2 config sets is_neox_style=false, but qsa_neox_partial_rope_fp16 applies NeoX-style RoPE; draft acceptance may degrade if checkpoint expects interleaved RoPE"
            );
        }

        if !cfg.target_layer_ids.is_empty() {
            let expected_fc_in = cfg.target_layer_ids.len() * cfg.target_hidden_size;
            if fc_in_dim != expected_fc_in {
                tracing::warn!(
                    fc_in_dim,
                    expected_fc_in,
                    target_layer_ids = ?cfg.target_layer_ids,
                    target_hidden_size = cfg.target_hidden_size,
                    "DFlash2 fc.weight input dim differs from target_layer_ids.len() * target_hidden_size"
                );
            }
            if cfg.hidden_size == 2048
                && fc_in_dim == 5 * 2048
                && cfg.target_layer_ids.as_slice() != [19, 23, 27, 31, 35]
            {
                tracing::warn!(
                    target_layer_ids = ?cfg.target_layer_ids,
                    expected_qwen4_taps = ?[19, 23, 27, 31, 35],
                    "DFlash2 target_layer_ids differs from Qwen4 captured tap layers [19,23,27,31,35]"
                );
            }
            if cfg.hidden_size == 6656
                && fc_in_dim == 5 * 6656
                && cfg.target_layer_ids.as_slice() != [1, 13, 25, 37, 49]
            {
                tracing::warn!(
                    target_layer_ids = ?cfg.target_layer_ids,
                    expected_muse_taps = ?[1, 13, 25, 37, 49],
                    "DFlash2 target_layer_ids differs from Muse-Glimmer captured tap layers [1,13,25,37,49]"
                );
            }
        }

        let sel_proj_name = resolve_required(
            &inspector,
            &[
                format!("{prefix}candidate_selector.hidden_projection.weight"),
                "candidate_selector.hidden_projection.weight".to_string(),
            ],
            "candidate_selector.hidden_projection.weight",
        )?;
        if let Some(m) = inspector.tensor_meta(&sel_proj_name) {
            if m.shape.len() == 2 {
                cfg.selector_rank = m.shape[0];
            }
        }

        if cfg.block_size < 2 {
            cfg.block_size = (requested_block_size as usize).max(2);
        }
        let num_spec_tokens = if requested_num_spec_tokens > 0 {
            (requested_num_spec_tokens as usize).min(cfg.block_size - 1)
        } else {
            cfg.block_size - 1
        };

        let sharding = cfg.resolve_tp_sharding(tp, r)?;
        let q_heads_local = sharding.q_heads_local;
        let kv_heads_local = sharding.kv_heads_local;
        let kv_rank = sharding.kv_rank;
        let inter_local = sharding.inter_local;
        let rank_local = sharding.rank_local;
        let num_groups = sharding.num_conv_groups;

        let mut quant_summary = Int8QuantSummary::default();

        // 1. Top-level weights (`fc`, `hidden_norm`, `norm`, optional `mask_embedding`).
        let fc_weight = if fc_is_nvfp4 {
            load_dflash2_nvfp4_row_sharded(
                &inspector,
                runtime,
                aot,
                &load_stream,
                &fc_name,
                0,
                cfg.hidden_size,
            )?
        } else {
            let (fc_host, fc_n, fc_k) = decode_full_2d_host(&inspector, &fc_name)?;
            let eff_fc_quant = if cfg.is_nvfp4_excluded(&fc_name) {
                DenseQuantMode::Fp16
            } else {
                dense_quant
            };
            DFlash2LinearWeight::Dense(quantize_and_upload_dense_weight(
                runtime,
                &fc_name,
                fc_host,
                fc_n,
                fc_k,
                eff_fc_quant,
                int8_sqnr_min_db,
                has_humming_int8,
                rank,
                &mut quant_summary,
            )?)
        };
        let hidden_norm_name = resolve_required(
            &inspector,
            &[
                format!("{prefix}hidden_norm.weight"),
                format!("{prefix}encoder.output_norm_enc.weight"),
            ],
            "hidden_norm.weight",
        )?;
        let (hidden_norm, _) = load_full_f16(&inspector, runtime, &hidden_norm_name)?;
        let final_norm_name = format!("{prefix}norm.weight");
        let (final_norm, _) = load_full_f16(&inspector, runtime, &final_norm_name)?;

        let mask_embedding = inspector
            .resolve_first_present(&[&format!("{prefix}mask_embedding"), "mask_embedding"])
            .map(|n| load_full_f16(&inspector, runtime, &n).map(|(b, _)| b))
            .transpose()?;

        // 2. Per-layer weights (`layers.0..num_hidden_layers`).
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        let q_rows = q_heads_local * cfg.head_dim;
        let kv_rows = kv_heads_local * cfg.head_dim;

        for l in 0..cfg.num_hidden_layers {
            let lp = format!("{prefix}layers.{l}.");
            let (input_layernorm, _) =
                load_full_f16(&inspector, runtime, &format!("{lp}input_layernorm.weight"))?;
            let (post_attention_layernorm, _) = load_full_f16(
                &inspector,
                runtime,
                &format!("{lp}post_attention_layernorm.weight"),
            )?;

            let attn_conv_prefix = format!("{lp}attention_conv");
            let attn_conv = load_conv_weights(
                &inspector,
                runtime,
                &attn_conv_prefix,
                cfg.hidden_size,
                cfg.conv_kernel_size,
                num_groups,
                dense_quant,
                cfg.is_nvfp4_excluded(&attn_conv_prefix),
                int8_sqnr_min_db,
                has_humming_int8,
                rank,
                &mut quant_summary,
            )?;
            let mlp_conv_prefix = format!("{lp}mlp_conv");
            let mlp_conv = load_conv_weights(
                &inspector,
                runtime,
                &mlp_conv_prefix,
                cfg.hidden_size,
                cfg.conv_kernel_size,
                num_groups,
                dense_quant,
                cfg.is_nvfp4_excluded(&mlp_conv_prefix),
                int8_sqnr_min_db,
                has_humming_int8,
                rank,
                &mut quant_summary,
            )?;

            let qkv = load_dflash2_qkv_weights(
                &inspector,
                runtime,
                aot,
                &load_stream,
                &cfg,
                &lp,
                r,
                q_rows,
                kv_rank,
                kv_rows,
                dense_quant,
                int8_sqnr_min_db,
                has_humming_int8,
                rank,
                &mut quant_summary,
            )?;

            let (q_norm, _) =
                load_full_f16(&inspector, runtime, &format!("{lp}self_attn.q_norm.weight"))?;
            let (k_norm, _) =
                load_full_f16(&inspector, runtime, &format!("{lp}self_attn.k_norm.weight"))?;

            let o_name = format!("{lp}self_attn.o_proj.weight");
            let o_proj = if !cfg.is_nvfp4_excluded(&o_name) && has_nvfp4_weight(&inspector, &o_name)
            {
                load_dflash2_nvfp4_col_sharded(
                    &inspector,
                    runtime,
                    aot,
                    &load_stream,
                    &o_name,
                    r * q_rows,
                    (r + 1) * q_rows,
                )?
            } else {
                let (o_host, o_n, o_k) =
                    decode_cols_host(&inspector, &o_name, r * q_rows, (r + 1) * q_rows)?;
                DFlash2LinearWeight::Dense(quantize_and_upload_dense_weight(
                    runtime,
                    &o_name,
                    o_host,
                    o_n,
                    o_k,
                    dense_quant,
                    int8_sqnr_min_db,
                    has_humming_int8,
                    rank,
                    &mut quant_summary,
                )?)
            };

            let sink_name = format!("{lp}self_attn.attention_sink_bias");
            let sink_bias = if inspector.has_tensor(&sink_name) {
                let (vals, _) = inspector.read_tensor_as_f32(&sink_name)?;
                let start = r * q_heads_local;
                let end = start + q_heads_local;
                if end > vals.len() {
                    return Err(Sm75Error::Loader(format!(
                        "DFlash2 '{sink_name}' len {} < expected {end}",
                        vals.len()
                    )));
                }
                Some(upload_f32(runtime, &vals[start..end])?)
            } else {
                None
            };

            let gate_name = format!("{lp}mlp.gate_proj.weight");
            let up_name = format!("{lp}mlp.up_proj.weight");
            let fused_gu_name = format!("{lp}mlp.gate_up_proj.weight");
            let gate_up_proj = if inspector.has_tensor(&gate_name) && inspector.has_tensor(&up_name)
            {
                if !cfg.is_nvfp4_excluded(&gate_name)
                    && !cfg.is_nvfp4_excluded(&up_name)
                    && has_nvfp4_weight(&inspector, &gate_name)
                    && has_nvfp4_weight(&inspector, &up_name)
                {
                    load_dflash2_nvfp4_fused_gate_up(
                        &inspector,
                        runtime,
                        aot,
                        &load_stream,
                        &gate_name,
                        &up_name,
                        r * inter_local,
                        (r + 1) * inter_local,
                    )?
                } else {
                    let (gate_host, _, _) = decode_rows_host(
                        &inspector,
                        &gate_name,
                        &[(r * inter_local, (r + 1) * inter_local)],
                    )?;
                    let (up_host, _, _) = decode_rows_host(
                        &inspector,
                        &up_name,
                        &[(r * inter_local, (r + 1) * inter_local)],
                    )?;
                    let gu_host = SlicedWeightHost::concat(gate_host, up_host);
                    DFlash2LinearWeight::Dense(quantize_and_upload_dense_weight(
                        runtime,
                        &fused_gu_name,
                        gu_host,
                        2 * inter_local,
                        cfg.hidden_size,
                        dense_quant,
                        int8_sqnr_min_db,
                        has_humming_int8,
                        rank,
                        &mut quant_summary,
                    )?)
                }
            } else if inspector.has_tensor(&fused_gu_name) {
                if !cfg.is_nvfp4_excluded(&fused_gu_name)
                    && has_nvfp4_weight(&inspector, &fused_gu_name)
                {
                    load_dflash2_nvfp4_presplit_gate_up(
                        &inspector,
                        runtime,
                        aot,
                        &load_stream,
                        &fused_gu_name,
                        cfg.intermediate_size,
                        r * inter_local,
                        (r + 1) * inter_local,
                    )?
                } else {
                    let (gu_host, gu_n, gu_k) = decode_rows_host(
                        &inspector,
                        &fused_gu_name,
                        &[
                            (r * inter_local, (r + 1) * inter_local),
                            (
                                cfg.intermediate_size + r * inter_local,
                                cfg.intermediate_size + (r + 1) * inter_local,
                            ),
                        ],
                    )?;
                    DFlash2LinearWeight::Dense(quantize_and_upload_dense_weight(
                        runtime,
                        &fused_gu_name,
                        gu_host,
                        gu_n,
                        gu_k,
                        dense_quant,
                        int8_sqnr_min_db,
                        has_humming_int8,
                        rank,
                        &mut quant_summary,
                    )?)
                }
            } else {
                return Err(Sm75Error::Loader(format!(
                    "DFlash2 layer {l} missing mlp gate_proj/up_proj or gate_up_proj"
                )));
            };

            let down_name = format!("{lp}mlp.down_proj.weight");
            let (down_proj, down_proj_l2_bound) =
                if !cfg.is_nvfp4_excluded(&down_name) && has_nvfp4_weight(&inspector, &down_name) {
                    let w = load_dflash2_nvfp4_col_sharded(
                        &inspector,
                        runtime,
                        aot,
                        &load_stream,
                        &down_name,
                        r * inter_local,
                        (r + 1) * inter_local,
                    )?;
                    (w, 0.0f32)
                } else {
                    let (down_host, down_n, down_k) = decode_cols_host(
                        &inspector,
                        &down_name,
                        r * inter_local,
                        (r + 1) * inter_local,
                    )?;
                    let l2 = down_host.max_row_l2_norm(cfg.hidden_size, inter_local);
                    let w = DFlash2LinearWeight::Dense(quantize_and_upload_dense_weight(
                        runtime,
                        &down_name,
                        down_host,
                        down_n,
                        down_k,
                        dense_quant,
                        int8_sqnr_min_db,
                        has_humming_int8,
                        rank,
                        &mut quant_summary,
                    )?);
                    (w, l2)
                };

            layers.push(DFlash2LayerWeights {
                input_layernorm,
                post_attention_layernorm,
                attn_conv,
                mlp_conv,
                qkv,
                q_norm,
                k_norm,
                o_proj,
                sink_bias,
                gate_up_proj,
                down_proj,
                down_proj_l2_bound,
            });
        }

        // 3. TP-sharded `candidate_selector`: `hidden_projection` is hard-locked FP16
        //    (Wave R1-B.2 Upgrade 5 & Muse `exclude_modules = ["candidate_selector*", ...]` — NEVER quantize!).
        let (sel_h_f16, _, _) = decode_rows_f16(
            &inspector,
            &sel_proj_name,
            &[(r * rank_local, (r + 1) * rank_local)],
        )?;
        let hidden_projection = upload_f16(runtime, &sel_h_f16)?;

        let pred_name = resolve_required(
            &inspector,
            &[
                format!("{prefix}candidate_selector.predecessor_codebook"),
                "candidate_selector.predecessor_codebook".to_string(),
            ],
            "candidate_selector.predecessor_codebook",
        )?;
        let (pred_f16, pred_vocab, _) =
            decode_cols_f16(&inspector, &pred_name, r * rank_local, (r + 1) * rank_local)?;
        let predecessor_codebook = upload_f16(runtime, &pred_f16)?;

        let succ_name = resolve_required(
            &inspector,
            &[
                format!("{prefix}candidate_selector.successor_codebook"),
                "candidate_selector.successor_codebook".to_string(),
            ],
            "candidate_selector.successor_codebook",
        )?;
        let (succ_f16, succ_vocab, _) =
            decode_cols_f16(&inspector, &succ_name, r * rank_local, (r + 1) * rank_local)?;
        let successor_codebook = upload_f16(runtime, &succ_f16)?;

        let codebook_vocab = pred_vocab.min(succ_vocab);
        let selector = DFlash2CandidateSelectorWeights {
            hidden_projection,
            predecessor_codebook,
            successor_codebook,
            rank_local,
            codebook_vocab,
        };

        // 4. 5-layer SWA Context KV Ring Pool (`[max_seq_slots * sliding_window, kv_heads_local, head_dim]`).
        let max_seq_slots = max_num_seqs.max(1);
        let window = cfg.sliding_window.max(16);
        cfg.sliding_window = window;
        let ring_bytes = max_seq_slots * window * kv_heads_local * cfg.head_dim * 2;
        let mut kv_rings = Vec::with_capacity(cfg.num_hidden_layers);
        for _ in 0..cfg.num_hidden_layers {
            let k_ring = runtime.alloc_device(ring_bytes)?;
            let v_ring = runtime.alloc_device(ring_bytes)?;
            kv_rings.push(DFlash2KvRingLayer { k_ring, v_ring });
        }

        let decode_w8a8 = env_int8_decode_w8a8();
        let has_nvfp4_qkv = layers.iter().any(|l| l.qkv.is_nvfp4());
        let has_any_nvfp4 = fc_weight.is_nvfp4()
            || has_nvfp4_qkv
            || layers.iter().any(|l| {
                l.o_proj.is_nvfp4() || l.gate_up_proj.is_nvfp4() || l.down_proj.is_nvfp4()
            });
        let use_sm75_transport = use_sm75_transport && !has_any_nvfp4;
        let need_w8a8_scratch = fc_weight.is_w8a8()
            || matches!(
                lm_head_quant,
                LmHeadQuantMode::Int8Group128 | LmHeadQuantMode::W8A16
            )
            || layers.iter().any(|l| {
                l.attn_conv.proj_both.is_w8a8()
                    || l.mlp_conv.proj_both.is_w8a8()
                    || l.qkv.any_w8a8()
                    || l.o_proj.is_w8a8()
                    || l.gate_up_proj.is_w8a8()
                    || l.down_proj.is_w8a8()
            });
        // Zeroed Stream-K lock buffer (`65_536 * i32 = 256 KiB` when W8A8/NVFP4 active; `16 B` dummy otherwise).
        let humming_locks = if need_w8a8_scratch || has_any_nvfp4 {
            upload_bytes(runtime, &vec![0u8; 65_536 * std::mem::size_of::<i32>()])?
        } else {
            runtime.alloc_device(16)?
        };
        let qkv_split_tbl = FusedSplit3Table::allocate(
            runtime,
            max_seq_slots
                .max(DFLASH2_DRAFT_GRAPH_MAX_BATCH)
                .saturating_mul(cfg.block_size)
                .max(if has_nvfp4_qkv {
                    DFLASH2_CTX_CHUNK_TOKENS
                } else {
                    1
                }),
            q_rows,
            kv_rows,
            kv_rows,
        )?;

        let mut weights_vram_bytes = (fc_weight.vram_bytes()
            + hidden_norm.len()
            + final_norm.len()
            + mask_embedding.as_ref().map_or(0, |b| b.len())) as u64
            + selector.vram_bytes();
        for layer in &layers {
            weights_vram_bytes += layer.vram_bytes();
        }
        for ring in &kv_rings {
            weights_vram_bytes += ring.vram_bytes();
        }

        let rotary_dim = ((cfg.head_dim as f32) * cfg.partial_rotary_factor)
            .round()
            .clamp(2.0, cfg.head_dim as f32) as i32;
        let rotary_dim = rotary_dim & !1; // Ensure even rotary dimension.

        let staging = DFlash2PinnedStaging::new(
            runtime,
            max_seq_slots,
            cfg.block_size,
            num_spec_tokens,
            cfg.selector_top_k,
        )?;
        let adaptive_ctrl = MuseAdaptiveDraftController::from_env(num_spec_tokens, cfg.block_size);

        tracing::info!(
            rank,
            world_size,
            device_id,
            layers = layers.len(),
            block_size = cfg.block_size,
            num_spec_tokens,
            is_causal = cfg.is_causal,
            is_neox_style = cfg.is_neox_style,
            attention_value_scale = cfg.attention_value_scale,
            use_sm75_transport,
            has_any_nvfp4,
            adaptive_draft = adaptive_ctrl.is_enabled(),
            dense_quant = dense_quant.as_str(),
            lm_head_quant = lm_head_quant.as_str(),
            decode_w8a8,
            quantized_tensors = quant_summary.quantized_tensors,
            fp16_fallback_tensors = quant_summary.fp16_fallback_tensors,
            min_sqnr_db = format_args!("{:.2}", quant_summary.min_sqnr_db_reported()),
            saved_vram_mib = format_args!("{:.1}", quant_summary.saved_vram_mib()),
            graph_enabled,
            target_layer_ids = ?cfg.target_layer_ids,
            q_heads_local,
            kv_heads_local,
            rank_local,
            sliding_window = cfg.sliding_window,
            max_seq_slots,
            vram_mib = weights_vram_bytes / (1024 * 1024),
            path = %path.display(),
            "loaded DFlash2 GPU drafter weights (NVFP4/INT8/FP16), transport, CUDA Graph & SWA KV rings"
        );

        let ctx_meta_ev = runtime.create_event()?;
        Ok(Self {
            runtime: Arc::clone(runtime),
            cfg,
            num_spec_tokens,
            fc_in_dim,
            q_heads_local,
            kv_heads_local,
            inter_local,
            rotary_dim,
            max_seq_slots,
            use_sm75_transport,
            graph_enabled,
            mlp_accum_limit,
            dense_quant,
            lm_head_quant,
            decode_w8a8,
            num_sms,
            need_w8a8_scratch,
            has_any_nvfp4,
            has_nvfp4_qkv,
            quant_summary,
            ctx_graph_records: BTreeMap::new(),
            draft_graph_records: BTreeMap::new(),
            ctx_workspace: None,
            draft_workspace: None,
            device_chain: DeviceChainVerifyState::new(
                max_seq_slots.min(SPEC_DEVICE_CHAIN_MAX_BATCH),
            ),
            humming_locks,
            qkv_split_tbl,
            fc_weight,
            hidden_norm,
            final_norm,
            mask_embedding,
            layers,
            selector,
            shared_lm_head_int8: None,
            shared_target_lm_head: None,
            shared_nvfp4_embed: None,
            kv_rings,
            ctx_lens: vec![0u32; max_seq_slots],
            adaptive_ctrl,
            staging,
            ctx_meta_ev,
            ctx_meta_in_flight: false,
            pending_async_ctx: Vec::new(),
            weights_vram_bytes,
        })
    }

    /// Attach the target model's shared single-copy INT8 `lm_head_tp` weight (`W8A16` default or
    /// `Int8Group128`) so DFlash2 reuses it with zero duplicate VRAM. Passing `None` (e.g. when
    /// `lm_head_tp` fell back to FP16 on SQNR) resets `self.lm_head_quant` to `LmHeadQuantMode::Fp16`.
    pub(crate) fn set_shared_lm_head_int8(&mut self, shared: Option<SharedLmHeadInt8>) {
        match shared {
            Some(ref s) => {
                self.lm_head_quant = s.mode;
                if matches!(s.mode, LmHeadQuantMode::Int8Group128 | LmHeadQuantMode::W8A16) {
                    self.need_w8a8_scratch = true;
                }
            }
            None => {
                self.lm_head_quant = LmHeadQuantMode::Fp16;
            }
        }
        self.shared_lm_head_int8 = shared;
        self.shared_target_lm_head = None;
        self.draft_graph_records.clear();
    }
}
