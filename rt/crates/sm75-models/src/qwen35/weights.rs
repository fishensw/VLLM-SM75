//! Checkpoint weight loading, sharding, and vision encoder hydration for `Qwen38FullGpuRunner`.
use super::*;

/// Pre-add `+1.0f32` to 0-centered Qwen3.8 RMSNorm weights in FP32 and convert to FP16 bits.
#[inline]
pub(super) fn f32_add_unit_offset_to_f16(vals: &[f32]) -> Vec<u16> {
    vals.iter()
        .map(|&v| f32_to_f16_bits_clamped(v + 1.0f32))
        .collect()
}

/// Load a 0-centered Qwen3.8 RMSNorm weight (`input_layernorm`, `post_attention_layernorm`,
/// `final_norm`), pre-adding `+1.0` in FP32 -> FP16 ONCE at weight load time so BOTH
/// `p2p_allreduce_fp16_residual_rmsnorm` (which computes `a * rrms * w` without `+1.0`) AND
/// `rmsnorm_fp16` / `fused_add_rmsnorm_fp16` (`add_unit_offset = 0`) produce identical results.
fn load_full_f16_plus_one(
    inspector: &RealCheckpointInspector,
    runtime: &Arc<CudaRuntime>,
    name: &str,
) -> Result<(DeviceBuffer, Vec<usize>)> {
    let (vals_f32, shape) = inspector.read_tensor_as_f32(name)?;
    let vals_f16 = f32_add_unit_offset_to_f16(&vals_f32);
    Ok((upload_f16(runtime, &vals_f16)?, shape))
}

/// Slice rows `[row_start..row_end)` from a packed NVFP4 weight (`[N, K/2]` U8) + Humming scale
/// (`[K/16, N]` FP8 E4M3 with intra-64 8x8 tile perm) and repack for Humming SM75 AOT.
#[allow(clippy::too_many_arguments)]
fn load_nvfp4_row_sharded_linear(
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

    Ok(Qwen38LinearWeight::Nvfp4 {
        repacked: d_repacked,
        scale: upload_bytes(runtime, &s_slice)?,
        scale2: upload_f32(runtime, &[bundle.weight_scale_2])?,
        shape_n: local_n,
        shape_k,
    })
}

/// Fuse NVFP4 `gate_proj` + `up_proj` row shards `[row_start..row_end)` into one Humming
/// `[2 * local_n, shape_k]` NVFP4 linear weight via `fuse_nvfp4_w13_scales` + `humming_repack_weight`.
#[allow(clippy::too_many_arguments)]
fn load_nvfp4_fused_gate_up(
    inspector: &RealCheckpointInspector,
    runtime: &Arc<CudaRuntime>,
    aot: &Sm75AotLibrary,
    stream: &CudaStream,
    gate_weight_name: &str,
    up_weight_name: &str,
    row_start: usize,
    row_end: usize,
) -> Result<Qwen38LinearWeight> {
    let g_bundle = inspector.read_nvfp4_linear_bundle(gate_weight_name)?;
    let u_bundle = inspector.read_nvfp4_linear_bundle(up_weight_name)?;
    if g_bundle.shape_n != u_bundle.shape_n || g_bundle.shape_k != u_bundle.shape_k {
        return Err(Sm75Error::InvalidConfig(format!(
            "NVFP4 gate/up shape mismatch: [{},{}] vs [{},{}]",
            g_bundle.shape_n, g_bundle.shape_k, u_bundle.shape_n, u_bundle.shape_k
        )));
    }
    let local_n = row_end.saturating_sub(row_start);
    let shape_k = g_bundle.shape_k;
    let k_bytes = shape_k / 2;
    let num_groups_k = shape_k / 16;

    // Raw scales (`[N, K/16]`) are rescaled cleanly by `fuse_nvfp4_w13_scales` then transformed.
    let g_stem = gate_weight_name
        .strip_suffix(".weight")
        .unwrap_or(gate_weight_name);
    let u_stem = up_weight_name
        .strip_suffix(".weight")
        .unwrap_or(up_weight_name);
    let (gs_raw, _) = inspector.read_tensor_bytes(&format!("{g_stem}.weight_scale"))?;
    let (us_raw, _) = inspector.read_tensor_bytes(&format!("{u_stem}.weight_scale"))?;

    let mut w_cat = Vec::with_capacity(2 * local_n * k_bytes);
    w_cat.extend_from_slice(&g_bundle.weight_packed[row_start * k_bytes..row_end * k_bytes]);
    w_cat.extend_from_slice(&u_bundle.weight_packed[row_start * k_bytes..row_end * k_bytes]);

    let gs_sl = &gs_raw[row_start * num_groups_k..row_end * num_groups_k];
    let us_sl = &us_raw[row_start * num_groups_k..row_end * num_groups_k];
    let (s_cat_raw, s2_fused) = fuse_nvfp4_w13_scales(
        gs_sl,
        g_bundle.weight_scale_2,
        us_sl,
        u_bundle.weight_scale_2,
    );
    let s_humming = transform_humming_nvfp4_weight_scale(&s_cat_raw, 2 * local_n, num_groups_k)?;

    let d_src = upload_bytes(runtime, &w_cat)?;
    let d_repacked = runtime.alloc_device(w_cat.len())?;
    let rargs = Sm75HummingRepackArgs {
        src_weight: d_src.as_ptr(),
        dst_repacked: d_repacked.raw_mut_ptr(),
        num_experts: 1,
        shape_n: (2 * local_n) as i32,
        shape_k: shape_k as i32,
        weight_bits: 4,
    };
    unsafe {
        aot.humming_repack_weight(&rargs, stream.raw())?;
    }
    stream.synchronize()?;

    Ok(Qwen38LinearWeight::Nvfp4 {
        repacked: d_repacked,
        scale: upload_bytes(runtime, &s_humming)?,
        scale2: upload_f32(runtime, &[s2_fused])?,
        shape_n: 2 * local_n,
        shape_k,
    })
}

/// Slice columns `[col_start..col_end)` from a packed NVFP4 `down_proj` (`[N, K/2]`) and repack.
#[allow(clippy::too_many_arguments)]
fn load_nvfp4_col_sharded_linear(
    inspector: &RealCheckpointInspector,
    runtime: &Arc<CudaRuntime>,
    aot: &Sm75AotLibrary,
    stream: &CudaStream,
    weight_name: &str,
    col_start: usize,
    col_end: usize,
) -> Result<Qwen38LinearWeight> {
    let bundle = inspector.read_nvfp4_linear_bundle(weight_name)?;
    let shape_n = bundle.shape_n;
    let local_k = col_end.saturating_sub(col_start);
    if local_k == 0 || col_start % 16 != 0 || local_k % 16 != 0 || col_end > bundle.shape_k {
        return Err(Sm75Error::InvalidConfig(format!(
            "NVFP4 col slice [{col_start}..{col_end}) for '{weight_name}' (K={}) must be 16-aligned",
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
            w_sl.extend_from_slice(&bundle.weight_packed[r * full_k_bytes + b0..r * full_k_bytes + b1]);
        }
    }

    // `weight_scale_humming` is `[K/16, N]` so slicing groups `g0..g1` is contiguous and exact!
    let g0 = col_start / 16;
    let g1 = col_end / 16;
    let s_sl = &bundle.weight_scale_humming[g0 * shape_n..g1 * shape_n];

    let d_src = upload_bytes(runtime, &w_sl)?;
    let d_repacked = runtime.alloc_device(w_sl.len())?;
    let rargs = Sm75HummingRepackArgs {
        src_weight: d_src.as_ptr(),
        dst_repacked: d_repacked.raw_mut_ptr(),
        num_experts: 1,
        shape_n: shape_n as i32,
        shape_k: local_k as i32,
        weight_bits: 4,
    };
    unsafe {
        aot.humming_repack_weight(&rargs, stream.raw())?;
    }
    stream.synchronize()?;

    Ok(Qwen38LinearWeight::Nvfp4 {
        repacked: d_repacked,
        scale: upload_bytes(runtime, s_sl)?,
        scale2: upload_f32(runtime, &[bundle.weight_scale_2])?,
        shape_n,
        shape_k: local_k,
    })
}

/// Load a full-width dense linear tensor directly through R2-02 `read_linear_as_int8_g128_or_fallback`
/// when `tp == 1`, or slice rows/cols and quantize through `quantize_and_upload_dense_weight` when `tp > 1`.
#[allow(clippy::too_many_arguments)]
fn load_q38_row_sharded_dense(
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
                quant_summary.quantized_tensors += 1;
                if qw.sqnr_db.is_finite() {
                    quant_summary.min_sqnr_db = quant_summary.min_sqnr_db.min(qw.sqnr_db);
                }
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
                quant_summary.fp16_fallback_tensors += 1;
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
fn load_q38_col_sharded_dense(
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
                quant_summary.quantized_tensors += 1;
                if qw.sqnr_db.is_finite() {
                    quant_summary.min_sqnr_db = quant_summary.min_sqnr_db.min(qw.sqnr_db);
                }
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
                quant_summary.fp16_fallback_tensors += 1;
                let (f16_vals, _, _) =
                    crate::spec_gpu::decode_cols_f16(inspector, weight_name, col_start, col_end)?;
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
                        let (f16_vals, _, _) = crate::spec_gpu::decode_cols_f16(
                            inspector,
                            weight_name,
                            col_start,
                            col_end,
                        )?;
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

fn has_nvfp4_weight(inspector: &RealCheckpointInspector, weight_name: &str) -> bool {
    let stem = weight_name.strip_suffix(".weight").unwrap_or(weight_name);
    inspector.has_tensor(&format!("{stem}.weight_scale_2"))
}

#[allow(clippy::too_many_arguments)]
fn load_q38_gdn_layer(
    inspector: &RealCheckpointInspector,
    runtime: &Arc<CudaRuntime>,
    prefix: &str,
    rank: usize,
    _tp: usize,
    meta: &Qwen38RuntimeMeta,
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

    let in_proj_qkvz = if inspector.has_tensor(&qkv_name) && inspector.has_tensor(&z_name) {
        let q_tot = total_q * hd;
        let qkv_ranges = [
            (q_start, q_end),
            (q_tot + q_start, q_tot + q_end),
            (2 * q_tot + v_start, 2 * q_tot + v_end),
        ];
        let (qkv_host, _, k_dim) = decode_rows_host(inspector, &qkv_name, &qkv_ranges)?;
        let (z_host, _, _) = decode_rows_host(inspector, &z_name, &[(v_start, v_end)])?;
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
    } else if inspector.has_tensor(&qkvz_name) {
        // Grouped Qwen3.5/3.8 `in_proj_qkvz`: `[q_tot, k_tot, v_tot, z_tot]` (or interleaved per q-group).
        let q_tot = total_q * hd;
        let v_tot = total_v * hd;
        let ranges = [
            (q_start, q_end),
            (q_tot + q_start, q_tot + q_end),
            (2 * q_tot + v_start, 2 * q_tot + v_end),
            (2 * q_tot + v_tot + v_start, 2 * q_tot + v_tot + v_end),
        ];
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
        // `in_proj_ba` has `[b(total_v); a(total_v)]` -> reorder to `[a_local; b_local]`.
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

    // Column-sharded `out_proj` (`[H, gdn_v_local * 128]`, FP8/BF16 -> single-copy INT8 Group128).
    let out_name = format!("{prefix}out_proj.weight");
    let full_v_cols = total_v * hd;
    let out_proj = load_q38_col_sharded_dense(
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
    )?;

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
fn load_q38_full_attn_layer(
    inspector: &RealCheckpointInspector,
    runtime: &Arc<CudaRuntime>,
    prefix: &str,
    rank: usize,
    kv_rank: usize,
    meta: &Qwen38RuntimeMeta,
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

    let o_col_s = rank * q_local * hd;
    let o_col_e = o_col_s + q_local * hd;
    let o_proj = load_q38_col_sharded_dense(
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
    )?;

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
        qkv_proj: Qwen38LinearWeight::Dense(qkv_w),
        o_proj,
        q_norm,
        k_norm,
        is_gated_q,
        k_scale,
        v_scale,
    })
}

#[allow(clippy::too_many_arguments)]
fn load_q38_mlp_layer(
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
) -> Result<Q38MlpWeights> {
    let gate_name = format!("{prefix}gate_proj.weight");
    let up_name = format!("{prefix}up_proj.weight");
    let down_name = format!("{prefix}down_proj.weight");
    let local_inter = inter_end - inter_start;

    let gate_up_proj = if has_nvfp4_weight(inspector, &gate_name)
        && has_nvfp4_weight(inspector, &up_name)
    {
        load_nvfp4_fused_gate_up(
            inspector,
            runtime,
            aot,
            stream,
            &gate_name,
            &up_name,
            inter_start,
            inter_end,
        )?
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

    let down_proj = if has_nvfp4_weight(inspector, &down_name) {
        load_nvfp4_col_sharded_linear(
            inspector,
            runtime,
            aot,
            stream,
            &down_name,
            inter_start,
            inter_end,
        )?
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

    Ok(Q38MlpWeights {
        gate_up_proj,
        down_proj,
    })
}

impl Qwen38FullGpuRunner {
    /// Frozen Contract `C-R2.2`: Load real `Qwen3.8-27B-FP8` or `Qwen3.8-27B-NVFP4` weights
    /// onto one TP rank, auto-sizing the unlocked KV cache pool and attaching optional
    /// `DSpark-7` / `MTP3/4` speculative drafters and multi-image ViT (up to 128 images, `out_hidden_size = 5120`).
    pub fn load_from_checkpoint(ctx: ModelExecutionContext) -> Result<Self> {
        let t0 = Instant::now();
        let config = ctx.config.clone();
        let geom = ModelGeometry::qwen38_27b();
        let rank = ctx.rank as usize;
        let device_id = ctx.device_id;
        let tp = config.topology.tp.max(1) as usize;

        let runtime = Arc::clone(&ctx.runtime);
        runtime.set_device(device_id)?;
        let aot = ctx
            .aot
            .clone()
            .ok_or_else(|| Sm75Error::Internal("Qwen38FullGpuRunner requires Sm75AotLibrary".into()))?;
        aot.sm75_aot_verify_device(device_id)?;
        // G03: Snapshot decoupled intra-PIX DCP readiness BEFORE moving fields out of `ctx`.
        let dcp_peers_ok = ctx.dcp_peers_ready();
        let stream = ctx.stream;
        let cublas = runtime.create_cublas()?;
        cublas.set_stream(&stream)?;
        let tp_sync = ctx.tp_sync.clone().unwrap_or_else(|| TpSyncState::new(tp));
        let num_sms = runtime
            .device_info(device_id)
            .map(|d| d.multi_processor_count.max(1) as u32)
            .unwrap_or(56);
        let has_humming_int8 =
            aot.has_humming_int8_gemm() && aot.humming_int8_registered_kernel_count() > 0;
        let decode_w8a8 = env_int8_decode_w8a8();
        let dense_quant = config.dense_quant;
        let int8_sqnr_min_db = config.int8_sqnr_min_db;
        let mut quant_summary = Int8QuantSummary::default();

        let inspector = RealCheckpointInspector::open(&config.model_path)?;
        let det = inspector.detect_model_arch();
        let cfg_str = inspector.read_config_json()?;
        let meta = Qwen38RuntimeMeta::from_config_json(cfg_str.as_deref());
        let (_recipe, fp8_block_size) = inspector
            .load_recipe()
            .unwrap_or_else(|_| (ModeloptMixedRecipe::default_for_checkpoint(det.kind), (128, 128)));
        let lp = det.lm_prefix.clone();
        let vision_prefix = if det.has_vision_encoder {
            det.visual_prefix.clone()
        } else {
            None
        };

        let embed_name = format!("{lp}embed_tokens.weight");
        let embed_meta = inspector
            .tensor_meta(&embed_name)
            .ok_or_else(|| Sm75Error::Loader(format!("missing tensor '{embed_name}'")))?;
        let vocab_size = embed_meta.shape[0];
        let req_dcp = config.topology.dcp.max(1) as usize;
        // G03: Allow `dcp > 1` whenever decoupled intra-PIX DCP peers are ready (`dcp_peers_ok`),
        // including 8-GPU Dual-RC `[0..4]|[4..8]` where global TP P2P is absent.
        let dcp = if req_dcp > 1 {
            if !matches!(req_dcp, 2 | 4) || tp < req_dcp || (tp % req_dcp) != 0 {
                return Err(Sm75Error::InvalidConfig(format!(
                    "Qwen38FullGpuRunner requires DCP in {{1,2,4}} dividing TP={tp}, got DCP={req_dcp}"
                )));
            }
            if !dcp_peers_ok {
                return Err(Sm75Error::InvalidConfig(format!(
                    "Qwen38FullGpuRunner requires initialized Direct UVA intra-PIX DCP peers for DCP={req_dcp} (rank={rank}, tp={tp}); refusing silent downgrade to dcp=1 out of sync with EngineIsland page_size*dcp"
                )));
            }
            req_dcp
        } else {
            1
        };
        let shard = compute_qwen38_tp_shard_layout(rank, tp, dcp, vocab_size)?;

        let checkpoint_kind = match det.kind {
            CheckpointKind::Qwen38Nvfp4 | CheckpointKind::Qwen38Fp8 => det.kind,
            CheckpointKind::MuseGlimmerNvfp4 => {
                return Err(Sm75Error::InvalidConfig(
                    "Qwen38FullGpuRunner cannot load MuseGlimmerNvfp4 checkpoint; use MuseGlimmerGpuRunner".to_string(),
                ));
            }
            _ => {
                if has_nvfp4_weight(&inspector, &format!("{lp}layers.0.mlp.gate_proj.weight")) {
                    CheckpointKind::Qwen38Nvfp4
                } else {
                    CheckpointKind::Qwen38Fp8
                }
            }
        };

        let (free_before_weights, total_vram) = runtime.mem_get_info(device_id)?;
        tracing::info!(
            rank,
            device_id,
            tp,
            dcp,
            dcp_rank = shard.dcp_rank,
            checkpoint_kind = checkpoint_kind.as_str(),
            layers = meta.num_layers,
            hidden = meta.hidden_size,
            inter_local = shard.inter_local,
            q_local = shard.q_local,
            kv_local = shard.kv_local,
            gdn_q_local = shard.gdn_q_local,
            gdn_v_local = shard.gdn_v_local,
            vocab_local = shard.vocab_local,
            has_humming_int8,
            dense_quant = dense_quant.as_str(),
            lm_head_quant = config.lm_head_quant.as_str(),
            has_vision_encoder = vision_prefix.is_some(),
            free_mib = free_before_weights / (1024 * 1024),
            total_mib = total_vram / (1024 * 1024),
            model_path = %config.model_path,
            "loading 64-layer Qwen3.8-27B real weights"
        );

        // Try warm `.sm75pack` hydration first to skip all 129 serial GPU repack syncs and
        // Safetensors FP8/BF16 decoding; fall back transparently to cold Safetensors on miss.
        let pack_spec = ModelPackSpec::from_config(
            &config,
            aot.abi_version().max(0) as u32,
            has_humming_int8,
            decode_w8a8,
        );
        let pack_key_opt = compute_model_pack_key(&pack_spec).ok();
        let hydrated_opt = pack_key_opt.as_ref().and_then(|pk| {
            weight_pack::try_hydrate_qwen38_from_pack(
                &pack_spec,
                pk,
                rank as u32,
                &meta,
                &runtime,
                &stream,
                has_humming_int8,
            )
        });

        let (
            embed_tokens,
            final_norm,
            lm_head_tp,
            layers,
            gdn_count,
            attn_count,
            any_gated_q,
            any_plain_q,
            pack_cache_status,
        ) = if let Some(h) = hydrated_opt {
            quant_summary = h.quant_summary;
            inspector.advise_dontneed_loaded_shards();
            drop(inspector);
            (
                h.embed_tokens,
                h.final_norm,
                h.lm_head_tp,
                h.layers,
                h.gdn_count,
                h.attn_count,
                h.any_gated_q,
                h.any_plain_q,
                h.status,
            )
        } else {
            // 1. Vocab-parallel `embed_tokens` (permanently FP16, never quantized) & `final_norm`
            //    (pre-offset `+1.0` in FP32 -> FP16 so P2P fused RMSNorm matches exact `(1 + w)`).
            let (embed_f16, _, _) = decode_rows_f16(
                &inspector,
                &embed_name,
                &[(shard.vocab_offset, shard.vocab_end)],
            )?;
            let embed_tokens = upload_f16(&runtime, &embed_f16)?;
            let (final_norm, _) =
                load_full_f16_plus_one(&inspector, &runtime, &format!("{lp}norm.weight"))?;

            // 2. Vocab-parallel `lm_head`: NVFP4 on `Qwen3.8-27B-NVFP4` if present, else W8A16 default!
            let lm_head_name = inspector
                .resolve_first_present(&["lm_head.weight", &format!("{lp}lm_head.weight")])
                .unwrap_or_else(|| embed_name.clone());
            let lm_head_tp = if has_nvfp4_weight(&inspector, &lm_head_name) {
                load_nvfp4_row_sharded_linear(
                    &inspector,
                    &runtime,
                    &aot,
                    &stream,
                    &lm_head_name,
                    shard.vocab_offset,
                    shard.vocab_end,
                )?
            } else {
                let (lm_host, lm_n, lm_k) = decode_rows_host(
                    &inspector,
                    &lm_head_name,
                    &[(shard.vocab_offset, shard.vocab_end)],
                )?;
                let w = quantize_and_upload_lm_head_weight(
                    &runtime,
                    &lm_head_name,
                    lm_host,
                    lm_n,
                    lm_k,
                    config.lm_head_quant,
                    int8_sqnr_min_db,
                    has_humming_int8,
                    rank as u32,
                    &mut quant_summary,
                )?;
                Qwen38LinearWeight::Dense(w)
            };

            // 3. Load all 64 transformer layers (48 GDN + 16 FullAttn, 64 Dense SwiGLU MLPs).
            let mut layers = Vec::with_capacity(meta.num_layers);
            let mut gdn_count = 0usize;
            let mut attn_count = 0usize;
            let mut any_gated_q = false;
            let mut any_plain_q = false;

            for l in 0..meta.num_layers {
                let lprefix = format!("{lp}layers.{l}.");
                let (input_layernorm, _) = load_full_f16_plus_one(
                    &inspector,
                    &runtime,
                    &format!("{lprefix}input_layernorm.weight"),
                )?;
                let (post_attention_layernorm, _) = load_full_f16_plus_one(
                    &inspector,
                    &runtime,
                    &format!("{lprefix}post_attention_layernorm.weight"),
                )?;

                let mixer = if meta.is_full_attn(l) {
                    let attn_idx = attn_count;
                    attn_count += 1;
                    let w = load_q38_full_attn_layer(
                        &inspector,
                        &runtime,
                        &format!("{lprefix}self_attn."),
                        rank,
                        shard.kv_rank,
                        &meta,
                        shard.q_local,
                        shard.kv_local,
                        fp8_block_size,
                        dense_quant,
                        int8_sqnr_min_db,
                        has_humming_int8,
                        &mut quant_summary,
                    )?;
                    if w.is_gated_q {
                        any_gated_q = true;
                    } else {
                        any_plain_q = true;
                    }
                    Q38MixerWeights::FullAttn { attn_idx, w }
                } else {
                    let gdn_idx = gdn_count;
                    gdn_count += 1;
                    let w = load_q38_gdn_layer(
                        &inspector,
                        &runtime,
                        &format!("{lprefix}linear_attn."),
                        rank,
                        tp,
                        &meta,
                        shard.gdn_q_local,
                        shard.gdn_v_local,
                        fp8_block_size,
                        dense_quant,
                        int8_sqnr_min_db,
                        has_humming_int8,
                        &mut quant_summary,
                    )?;
                    Q38MixerWeights::Gdn { gdn_idx, w }
                };

                let mlp = load_q38_mlp_layer(
                    &inspector,
                    &runtime,
                    &aot,
                    &stream,
                    &format!("{lprefix}mlp."),
                    shard.inter_start,
                    shard.inter_start + shard.inter_local,
                    meta.intermediate_size,
                    fp8_block_size,
                    dense_quant,
                    int8_sqnr_min_db,
                    has_humming_int8,
                    rank as u32,
                    &mut quant_summary,
                )?;

                layers.push(Q38LayerWeights {
                    input_layernorm,
                    mixer,
                    post_attention_layernorm,
                    mlp,
                });
            }

            stream.synchronize()?;
            inspector.advise_dontneed_loaded_shards();
            drop(inspector);

            let pack_bytes = if let Some(ref pk) = pack_key_opt {
                weight_pack::try_write_qwen38_pack(
                    &pack_spec,
                    pk,
                    rank as u32,
                    &embed_tokens,
                    &final_norm,
                    &lm_head_tp,
                    &layers,
                    gdn_count,
                    attn_count,
                    any_gated_q,
                    any_plain_q,
                    &quant_summary,
                )
            } else {
                0
            };
            let fp_short = pack_key_opt
                .as_ref()
                .map(|pk| pk.short_hex().to_string())
                .unwrap_or_else(|| "none".to_string());
            let miss_status =
                pack_cache_miss_status(&fp_short, t0.elapsed().as_secs_f64() * 1000.0, pack_bytes);
            (
                embed_tokens,
                final_norm,
                lm_head_tp,
                layers,
                gdn_count,
                attn_count,
                any_gated_q,
                any_plain_q,
                miss_status,
            )
        };

        let fp8_lut = upload_f16(&runtime, &build_fp8_e4m3_to_f16_lut())?;
        let mut humming_locks = runtime.alloc_device(65_536 * std::mem::size_of::<i32>())?;
        humming_locks.zero_async(&stream)?;
        // Constant +16.0 FP16 (`0x4C00`, `sigmoid(+16) == 1.0`) for optional ungated NVFP4 WMMA.
        let unit_gate_elems = Q38_TILED_Q_CHUNK * (shard.q_local * dcp) * meta.head_dim;
        let unit_gate_buf = upload_f16(&runtime, &vec![0x4C00u16; unit_gate_elems.max(256)])?;
        stream.synchronize()?;

        // 4. G08: Size `max_seq_slots` safely for speculative widened GDN SSM rings (prevents
        //    TP=2 DSpark-7 OOM!), then load optional `DSpark-7` / `MTP3/4` GPU speculative drafter.
        let (free_before_spec, _) = runtime.mem_get_info(device_id)?;
        let req_seq_slots = (config.max_num_seqs as usize).clamp(1, 64);
        let est_spec_slots = 1 + (config.spec_mode.num_draft_tokens() as usize);
        let max_seq_slots = if est_spec_slots > 1 {
            let per_seq_rec_bytes = gdn_count
                * (est_spec_slots * shard.gdn_v_local * 128 * 128 * 4
                    + (3 + est_spec_slots - 1) * shard.gdn_conv_ch * 2);
            let est_spec_drafter_bytes = (256 * 1024 * 1024usize)
                .saturating_add((2048 * 1024 * 1024usize) / tp.max(1));
            let rec_cap_bytes = free_before_spec.saturating_sub(est_spec_drafter_bytes) * 35 / 100;
            let fit = if per_seq_rec_bytes > 0 {
                (rec_cap_bytes / per_seq_rec_bytes).max(1)
            } else {
                req_seq_slots
            };
            req_seq_slots.min(fit)
        } else {
            req_seq_slots
        };
        let mut spec_drafter = Qwen38SpecDrafterGpu::load_for_config(
            &config,
            rank as u32,
            tp as u32,
            device_id,
            &runtime,
            has_humming_int8,
            num_sms,
            max_seq_slots,
        )?;
        let shared_lm = lm_head_tp.to_shared_lm_head(humming_locks.as_ptr() as usize, num_sms);
        spec_drafter.set_shared_lm_head(shared_lm);
        let max_spec_slots = 1 + spec_drafter.num_spec_tokens();
        let gdn_conv_state_len = 3 + max_spec_slots.saturating_sub(1);

        // 5. StaticArena + INT8 activation scratch + fused split tables BEFORE unlocked KV sizing.
        drop(ctx.arena);
        let max_bt = (config.max_num_batched_tokens as usize).max(128);
        let max_k = meta.hidden_size.max(shard.inter_local);
        let int8_act_scratch = Q38Int8ActScratch::allocate(&runtime, max_bt, max_k)?;
        let needed_arena = (max_bt * (3 * shard.inter_local + meta.hidden_size * 6) * 2
            + 128 * 1024 * 1024)
            .clamp(256 * 1024 * 1024, 768 * 1024 * 1024);
        let arena = StaticArena::new(&runtime, needed_arena)?;

        // Direct UVA DCP2/4 workspace (`~18 MiB/card` on TP4+DCP2 / TP8+DCP4) allocated BEFORE KV sizing.
        let dcp_ws = if dcp > 1 {
            let mut ws = DcpDirectWorkspace::allocate(
                &runtime,
                dcp,
                shard.dcp_rank,
                DCP_DIRECT_MAX_TOKENS,
                shard.q_local,
                meta.head_dim,
            )?;
            ws.exchange_peers(rank as u32, &tp_sync)?;
            Some(ws)
        } else {
            None
        };

        let gdn_v_span = shard.gdn_v_local * meta.gdn_head_dim;
        let gdn_qkvz_split_tbl =
            FusedSplit2Table::allocate(&runtime, max_bt, shard.gdn_conv_ch, gdn_v_span)?;
        let kv_span = shard.kv_local * meta.head_dim;
        let attn_qkv_split_tbl_gated = if any_gated_q {
            Some(FusedSplit3Table::allocate(
                &runtime,
                max_bt,
                2 * shard.q_local * meta.head_dim,
                kv_span,
                kv_span,
            )?)
        } else {
            None
        };
        let attn_qkv_split_tbl_plain = if any_plain_q {
            Some(FusedSplit3Table::allocate(
                &runtime,
                max_bt,
                shard.q_local * meta.head_dim,
                kv_span,
                kv_span,
            )?)
        } else {
            None
        };

        // 6. Allocate GDN recurrent pools (`48` layers, widened for rollback-free spec decode).
        let mut gdn_pools = Vec::with_capacity(gdn_count);
        let mut gdn_pool_bytes = 0u64;
        for _ in 0..gdn_count {
            let mut conv_state =
                runtime.alloc_device(max_seq_slots * gdn_conv_state_len * shard.gdn_conv_ch * 2)?;
            let mut ssm_state = runtime
                .alloc_device(max_seq_slots * max_spec_slots * shard.gdn_v_local * 128 * 128 * 4)?;
            conv_state.zero_async(&stream)?;
            ssm_state.zero_async(&stream)?;
            gdn_pool_bytes += (conv_state.len() + ssm_state.len()) as u64;
            gdn_pools.push(Q38GdnPool {
                conv_state,
                ssm_state,
            });
        }
        stream.synchronize()?;

        // Pre-allocate persistent eager speculative aux hidden buffers BEFORE `mem_get_info`
        // KV sizing so long prefills (4K/8K/16K+) perform ZERO dynamic `cudaMalloc` calls after
        // the KV cache claims GPU memory.
        let eager_dspark_aux = if spec_drafter.needs_dspark_aux() {
            Some(runtime.alloc_device(max_bt * 5 * meta.hidden_size * 2)?)
        } else {
            None
        };
        let eager_mtp_hidden = if spec_drafter.needs_mtp_hidden() {
            Some(runtime.alloc_device(max_bt * meta.hidden_size * 2)?)
        } else {
            None
        };
        let eager_aux_cap_tokens = max_bt;

        // 7. Reserve bounded Pool3 GDN checkpoint VRAM BEFORE sizing the unlocked KV pool
        //    (prevents runtime OOM under full KV load!).
        let max_pool3_slots = resolve_pool3_max_slots(DEFAULT_QWEN38_POOL3_MAX_SLOTS);
        let pool3_reserved_bytes = Q38Pool3CheckpointBank::bytes_for_slots(
            gdn_pools.len(),
            shard.gdn_v_local,
            shard.gdn_conv_ch,
            max_pool3_slots,
        );
        let (free_for_kv, _) = runtime.mem_get_info(device_id)?;
        let kv_dtype = config.kv_dtype;
        let kv_row_bytes: usize = match kv_dtype {
            KvCacheDType::Fp16 => meta.head_dim * 2,
            KvCacheDType::Fp8 => meta.head_dim,
            KvCacheDType::Nvfp4 => 144,
        };
        let bytes_per_block_all_layers =
            attn_count.max(1) * 2 * QWEN38_PAGE_SIZE * shard.kv_local * kv_row_bytes;
        let reserve_vram = ((total_vram as f64) * (1.0 - config.gpu_memory_utilization as f64))
            .max(192.0 * 1024.0 * 1024.0) as usize;
        // G06: Reserve 960 MiB on rank 0 BEFORE KV pool sizing when Vision ViT is enabled!
        let vision_reserved_bytes = if config.vision_enabled && rank == 0 && vision_prefix.is_some() {
            960 * 1024 * 1024usize
        } else {
            0usize
        };
        let kv_budget = free_for_kv
            .saturating_sub(reserve_vram)
            .saturating_sub(pool3_reserved_bytes)
            .saturating_sub(vision_reserved_bytes);
        let max_fit_blocks = (kv_budget / bytes_per_block_all_layers.max(1)).max(16);
        let num_kv_blocks = max_fit_blocks;

        let mut kv_pools = Vec::with_capacity(attn_count);
        let mut kv_vram_bytes = gdn_pool_bytes;
        let one_kv_block_bytes = QWEN38_PAGE_SIZE * shard.kv_local * kv_row_bytes;
        let one_layer_kv_bytes = num_kv_blocks * one_kv_block_bytes;
        for _ in 0..attn_count {
            let k_cache = runtime.alloc_device(one_layer_kv_bytes)?;
            let v_cache = runtime.alloc_device(one_layer_kv_bytes)?;
            // G08: Zero KV block 0 so startup decode CUDA Graph pre-capture reads finite zeros (no NaN!).
            unsafe {
                runtime.memset_zero_async(k_cache.raw_mut_ptr(), one_kv_block_bytes, &stream)?;
                runtime.memset_zero_async(v_cache.raw_mut_ptr(), one_kv_block_bytes, &stream)?;
            }
            kv_vram_bytes += (k_cache.len() + v_cache.len()) as u64;
            kv_pools.push(Q38KvPool { k_cache, v_cache });
        }
        stream.synchronize()?;

        let max_graph_blocks_per_seq = QWEN38_MAX_POS
            .div_ceil(QWEN38_PAGE_SIZE * dcp)
            .min(num_kv_blocks);
        let graph_io = Q38DecodeGraphIO::allocate(
            &runtime,
            &stream,
            meta.hidden_size,
            max_seq_slots,
            max_graph_blocks_per_seq,
            spec_drafter.needs_dspark_aux(),
            spec_drafter.needs_mtp_hidden(),
        )?;
        let eager_pins = Q38EagerPinned::new(&runtime)?;

        let weights_vram_bytes = (free_before_weights.saturating_sub(free_for_kv) as u64)
            .max(spec_drafter.weights_vram_bytes());

        let pool3_bank = Q38Pool3CheckpointBank::new(
            gdn_pools.len(),
            shard.gdn_v_local,
            shard.gdn_conv_ch,
            max_pool3_slots,
        );
        let eager_vision = std::env::var("SM75_EAGER_LOAD_VISION")
            .ok()
            .as_deref()
            == Some("1");
        // G06: Gate eager Vision load strictly on `config.vision_enabled && rank == 0` with `device_id`.
        let vision_encoder = if eager_vision
            && config.vision_enabled
            && rank == 0
            && vision_prefix.is_some()
            && config.max_images_per_prompt > 0
        {
            let v_insp = RealCheckpointInspector::open(&config.model_path)?;
            load_qwen_vision_transformer(
                &v_insp,
                &runtime,
                &aot,
                device_id,
                vision_prefix.as_deref(),
                meta.hidden_size,
                config.max_images_per_prompt.clamp(1, MAX_VISION_IMAGES),
            )?
        } else {
            None
        };

        let (free_final, _) = runtime.mem_get_info(device_id)?;
        tracing::info!(
            rank,
            device_id,
            elapsed_s = format_args!("{:.2}", t0.elapsed().as_secs_f64()),
            checkpoint_kind = checkpoint_kind.as_str(),
            weights_mib = weights_vram_bytes / (1024 * 1024),
            kv_mib = kv_vram_bytes / (1024 * 1024),
            kv_blocks = num_kv_blocks,
            kv_tokens = num_kv_blocks * QWEN38_PAGE_SIZE * dcp,
            dcp,
            spec_active = spec_drafter.is_active(),
            spec_k = spec_drafter.num_spec_tokens(),
            free_vram_mib = free_final / (1024 * 1024),
            "Qwen38FullGpuRunner ready on GPU"
        );

        let prefill_profile = if config.profile_layers && rank == 0 {
            Some(Q38PrefillProfile::new(&runtime, meta.num_layers)?)
        } else {
            None
        };
        Ok(Self {
            prefill_profile,
            config,
            geom,
            meta,
            checkpoint_kind,
            rank,
            device_id,
            tp,
            dcp,
            dcp_rank: shard.dcp_rank,
            gdn_q_heads: shard.gdn_q_local,
            gdn_v_heads: shard.gdn_v_local,
            gdn_conv_ch: shard.gdn_conv_ch,
            attn_q_heads: shard.q_local,
            attn_kv_heads: shard.kv_local,
            inter_local: shard.inter_local,
            vocab_size,
            vocab_offset: shard.vocab_offset,
            vocab_end: shard.vocab_end,
            vocab_local: shard.vocab_local,
            num_sms,
            decode_w8a8,
            peer_restored: vec![false; max_seq_slots],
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
            stream,
            cublas: Arc::new(Mutex::new(cublas)),
            arena,
            nccl_comm: ctx.nccl_comm,
            p2p_buffers: ctx.p2p_buffers,
            dcp_ws,
            tp_sync,
            embed_tokens,
            final_norm,
            lm_head_tp,
            layers,
            fp8_lut,
            humming_locks,
            unit_gate_buf,
            int8_act_scratch,
            gdn_qkvz_split_tbl,
            attn_qkv_split_tbl_gated,
            attn_qkv_split_tbl_plain,
            quant_summary,
            spec_drafter,
            max_seq_slots,
            max_spec_slots,
            gdn_conv_state_len,
            num_kv_blocks: num_kv_blocks as u64,
            kv_dtype,
            gdn_pools,
            kv_pools,
            pool3_bank,
            vision_prefix,
            vision_encoder: Mutex::new(vision_encoder),
            mrope_cos_sin_cache: None,
            mrope_cache_max_pos: 0,
            graph_io,
            eager_pins,
            eager_dspark_aux,
            eager_mtp_hidden,
            eager_aux_cap_tokens,
            slot_owner: vec![None; max_seq_slots],
            slot_uploaded_bt_len: vec![0; max_seq_slots],
            seq_seen_tokens: (0..max_seq_slots).map(|_| HashSet::new()).collect(),
            grammar_mask_hook: None,
            pack_cache_status,
            weights_vram_bytes,
            kv_vram_bytes,
        })
    }

    pub fn has_vision_encoder(&self) -> bool {
        self.vision_prefix.is_some()
    }

    fn ensure_vision_encoder_loaded(&self) -> Result<()> {
        if !self.config.vision_enabled {
            return Err(Sm75Error::Vision(
                "vision encoder is disabled by config.vision_enabled=false".to_string(),
            ));
        }
        let mut guard = self
            .vision_encoder
            .lock()
            .map_err(|_| Sm75Error::Internal("vision_encoder mutex poisoned".to_string()))?;
        if guard.is_some() {
            return Ok(());
        }
        if self.vision_prefix.is_none() {
            return Err(Sm75Error::Vision(
                "Qwen3.8 checkpoint has no vision encoder tensors".to_string(),
            ));
        }
        let inspector = RealCheckpointInspector::open(&self.config.model_path)?;
        *guard = load_qwen_vision_transformer(
            &inspector,
            &self.runtime,
            &self.aot,
            self.device_id,
            self.vision_prefix.as_deref(),
            self.meta.hidden_size,
            self.config.max_images_per_prompt.clamp(1, MAX_VISION_IMAGES),
        )?;
        Ok(())
    }

    pub fn encode_images(&self, images: &[DecodedImage]) -> Result<VisionBatch> {
        self.ensure_vision_encoder_loaded()?;
        let guard = self
            .vision_encoder
            .lock()
            .map_err(|_| Sm75Error::Internal("vision_encoder mutex poisoned".to_string()))?;
        let vit = guard
            .as_ref()
            .ok_or_else(|| Sm75Error::Vision("vision encoder unavailable".to_string()))?;
        vit.encode_images(images)
    }

    pub fn encode_images_with_prompt_and_delta(
        &self,
        images: &[DecodedImage],
        token_ids: &[u32],
    ) -> Result<(VisionBatch, i32)> {
        self.ensure_vision_encoder_loaded()?;
        let guard = self
            .vision_encoder
            .lock()
            .map_err(|_| Sm75Error::Internal("vision_encoder mutex poisoned".to_string()))?;
        let vit = guard
            .as_ref()
            .ok_or_else(|| Sm75Error::Vision("vision encoder unavailable".to_string()))?;
        vit.encode_images_with_prompt_and_delta(
            images,
            token_ids,
            DEFAULT_IMAGE_PAD_TOKEN_ID,
            DEFAULT_VISION_START_TOKEN_ID,
        )
    }

    pub(super) fn ensure_mrope_cos_sin_cache(&mut self, needed_max_pos: usize) -> Result<*const f32> {
        let max_cap = (self.geom.max_position_embeddings as usize)
            .max(QWEN38_MAX_POS)
            .min(1_048_576);
        let req_len = needed_max_pos
            .clamp(4096, max_cap)
            .next_power_of_two()
            .min(max_cap);
        if self.mrope_cos_sin_cache.is_none() || self.mrope_cache_max_pos < req_len {
            let host_cache = build_mrope_cos_sin_cache(
                req_len,
                self.meta.rotary_dim as u32,
                self.meta.rope_theta as f64,
            )?;
            let buf = upload_f32(&self.runtime, &host_cache)?;
            self.mrope_cos_sin_cache = Some(buf);
            self.mrope_cache_max_pos = req_len;
        }
        Ok(self
            .mrope_cos_sin_cache
            .as_ref()
            .map(|b| b.as_ptr() as *const f32)
            .unwrap_or(std::ptr::null()))
    }
}
