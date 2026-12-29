//! Shared P2P collectives, checkpoint weight decoders/uploaders, and shared target LM head dispatch.

use super::*;

/// E2M1 4-bit NVFP4 nibble lookup table (`[0..16]`).
pub(super) const E2M1_LUT: [f32; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

/// Runtime GPU handles and shared target model tables borrowed by speculative drafters
/// during prefill context updates and post-step draft proposals.

pub(crate) unsafe fn spec_sum_peer_partials_fp16(
    refs: &SpecRuntimeRefs<'_>,
    peer_ptrs: &[*const c_void],
    out_fp16: *mut c_void,
    num_elems: usize,
) -> Result<bool> {
    if num_elems == 0 || peer_ptrs.is_empty() {
        return Ok(true);
    }
    if peer_ptrs.len() == 1 {
        if peer_ptrs[0] != out_fp16 as *const c_void {
            refs.runtime
                .memcpy_d2d_async(out_fp16, peer_ptrs[0], num_elems * 2, refs.stream)?;
        }
        return Ok(true);
    }
    if peer_ptrs.len() > 8 || !refs.aot.has_dflash_sum_peer_fp16() {
        return Ok(false);
    }
    match refs.aot.dflash_sum_peer_fp16(
        peer_ptrs.as_ptr(),
        out_fp16,
        peer_ptrs.len() as i32,
        num_elems as i64,
        refs.stream.raw(),
    ) {
        Ok(()) => Ok(true),
        Err(Sm75Error::AotKernel {
            status: SM75_ERR_UNSUPPORTED,
            ..
        }) => Ok(false),
        Err(err) => Err(err),
    }
}

/// AllGather peer FP16 partials into a contiguous `[world_size, num_elems]` scratch slab and
/// reduce them with 100% lossless 16B vectorized FP32 accumulation (`aot.dflash_sum_peer_fp16`).
/// Returns `Ok(true)` if executed cleanly, or `Ok(false)` to fall back to standard P2P/NCCL AR.
pub(crate) unsafe fn spec_allgather_and_sum_peer_fp16(
    refs: &SpecRuntimeRefs<'_>,
    in_ptr: *const c_void,
    out_ptr: *mut c_void,
    gathered_buf: *mut c_void,
    gathered_cap_elems: usize,
    num_elems: usize,
) -> Result<bool> {
    let ws = refs.world_size as usize;
    if ws <= 1 || ws > 8 || num_elems == 0 || !refs.aot.has_dflash_sum_peer_fp16() {
        return Ok(false);
    }
    if gathered_buf.is_null() || gathered_cap_elems < ws.saturating_mul(num_elems) {
        return Ok(false);
    }
    let Some(p2p) = refs.p2p_buffers else {
        return Ok(false);
    };

    let gathered = if !is_thread_local_capture_active()
        && p2p.prefill_peers_initialized
        && p2p.prefill_slot_elems >= num_elems
        && refs.aot.has_p2p_dma_collectives()
    {
        let epoch = p2p.next_prefill_epoch();
        match refs.aot.p2p_dma_allgather_fp16(
            in_ptr,
            gathered_buf,
            p2p.prefill_peer_buf_ptrs_host.as_ptr(),
            p2p.prefill_peer_flag_ptrs.as_ptr() as *const u64,
            p2p.prefill_staging.raw_mut_ptr(),
            p2p.prefill_flags.raw_mut_ptr() as *mut u32,
            epoch,
            num_elems as i64,
            p2p.prefill_slot_elems as i64,
            p2p.world_size as i32,
            p2p.rank as i32,
            p2p.pix_group_size as i32,
            refs.stream.raw(),
        ) {
            Ok(()) => true,
            Err(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                ..
            }) => false,
            Err(err) => return Err(err),
        }
    } else if p2p.peers_initialized
        && num_elems <= p2p.max_elems
        && num_elems <= (i32::MAX as usize)
    {
        match refs.aot.p2p_allgather_fp16(
            in_ptr,
            gathered_buf,
            p2p.peer_buf_ptrs.as_ptr() as *const u64,
            p2p.peer_flag_ptrs.as_ptr() as *const u64,
            p2p.local_staging.raw_mut_ptr(),
            p2p.local_flags.raw_mut_ptr() as *mut u32,
            p2p.epoch.raw_mut_ptr() as *mut u64,
            1,
            num_elems as i32,
            p2p.world_size as i32,
            p2p.rank as i32,
            refs.stream.raw(),
        ) {
            Ok(()) => true,
            Err(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                ..
            }) => false,
            Err(err) => return Err(err),
        }
    } else {
        false
    };

    if !gathered {
        return Ok(false);
    }

    let mut peer_ptrs = [std::ptr::null::<c_void>(); 8];
    let stride_bytes = num_elems * 2;
    for r in 0..ws {
        peer_ptrs[r] = (gathered_buf as *const u8).add(r * stride_bytes) as *const c_void;
    }
    spec_sum_peer_partials_fp16(refs, &peer_ptrs[..ws], out_ptr, num_elems)
}

/// Direct UVA P2P FP16 AllReduce Sum across TP ranks (zero NCCL inside CUDA Graphs),
/// optionally leveraging a caller-provided `[world_size, elems]` peer-gather scratch buffer
/// for 16B vectorized FP32-accum `sm75_dflash_sum_peer_fp16` on large batches (both eager
/// Copy-Engine DMA and CUDA-Graph-safe UVA `p2p_allgather_fp16` when `p2p.peers_initialized`)
/// or when `p2p_allreduce_fp16_residual_rmsnorm` is unsupported.
pub(crate) unsafe fn p2p_allreduce_fp16_with_peer_scratch(
    refs: &SpecRuntimeRefs<'_>,
    in_ptr: *const c_void,
    out_ptr: *mut c_void,
    peer_gather_buf: *mut c_void,
    peer_gather_cap_elems: usize,
    num_tokens: usize,
    hidden_size: usize,
) -> Result<()> {
    if num_tokens == 0 || hidden_size == 0 {
        return Ok(());
    }
    let elems = num_tokens * hidden_size;
    if refs.world_size <= 1 {
        if in_ptr != out_ptr as *const c_void {
            refs.runtime
                .memcpy_d2d_async(out_ptr, in_ptr, elems * 2, refs.stream)?;
        }
        return Ok(());
    }

    // Prefer AllGather + lossless 16B `sm75_dflash_sum_peer_fp16` on large speculative batches
    // (e.g. Muse `B=1..4` `53K..213K` elems or `T > 64`): uses Copy-Engine DMA outside capture
    // and CUDA-Graph-safe UVA `p2p_allgather_fp16` + `dflash_sum_peer_fp16` inside capture when
    // `p2p.peers_initialized` (fixed device peer pointers packed by value, zero host sync),
    // while preserving the 1-launch per-token P2P AR fast path for `H == 2048, T <= 64`.
    let prefer_peer_sum = !peer_gather_buf.is_null()
        && refs.p2p_buffers.is_some_and(|p| {
            spec_prefer_peer_sum_allreduce(
                is_thread_local_capture_active(),
                num_tokens,
                hidden_size,
                refs.world_size,
                refs.aot.has_dflash_sum_peer_fp16(),
                peer_gather_cap_elems,
                p.peers_initialized,
                p.max_elems,
                p.prefill_peers_initialized,
                p.prefill_slot_elems,
            )
        });
    if prefer_peer_sum
        && spec_allgather_and_sum_peer_fp16(
            refs,
            in_ptr,
            out_ptr,
            peer_gather_buf,
            peer_gather_cap_elems,
            elems,
        )?
    {
        return Ok(());
    }

    if let Some(p2p) = refs.p2p_buffers.filter(|p| p.peers_initialized) {
        if elems <= p2p.max_elems {
            let args = p2p.build_args(
                in_ptr,
                std::ptr::null_mut(),
                std::ptr::null(),
                out_ptr,
                num_tokens as i64,
                hidden_size as i32,
                1e-6,
            );
            match refs
                .aot
                .p2p_allreduce_fp16_residual_rmsnorm(&args, refs.stream.raw())
            {
                Ok(()) => return Ok(()),
                Err(Sm75Error::AotKernel {
                    status: SM75_ERR_UNSUPPORTED,
                    ..
                }) => {
                    if spec_allgather_and_sum_peer_fp16(
                        refs,
                        in_ptr,
                        out_ptr,
                        peer_gather_buf,
                        peer_gather_cap_elems,
                        elems,
                    )? {
                        return Ok(());
                    }
                }
                Err(err) => return Err(err),
            }
        } else {
            let chunk_toks = (p2p.max_elems / hidden_size).max(1);
            let mut offset = 0usize;
            let mut chunk_ok = true;
            while offset < num_tokens {
                let ct = (num_tokens - offset).min(chunk_toks);
                let byte_off = offset * hidden_size * 2;
                let args = p2p.build_args(
                    (in_ptr as *const u8).add(byte_off) as *const c_void,
                    std::ptr::null_mut(),
                    std::ptr::null(),
                    (out_ptr as *mut u8).add(byte_off) as *mut c_void,
                    ct as i64,
                    hidden_size as i32,
                    1e-6,
                );
                match refs
                    .aot
                    .p2p_allreduce_fp16_residual_rmsnorm(&args, refs.stream.raw())
                {
                    Ok(()) => {}
                    Err(Sm75Error::AotKernel {
                        status: SM75_ERR_UNSUPPORTED,
                        ..
                    }) => {
                        chunk_ok = false;
                        break;
                    }
                    Err(err) => return Err(err),
                }
                offset += ct;
            }
            if chunk_ok {
                return Ok(());
            }
        }
    } else if !is_thread_local_capture_active()
        && spec_allgather_and_sum_peer_fp16(
            refs,
            in_ptr,
            out_ptr,
            peer_gather_buf,
            peer_gather_cap_elems,
            elems,
        )?
    {
        return Ok(());
    }

    // G04: Fallback cleanly to eager NCCL AllReduce when Direct UVA P2P is unavailable
    // (non-P2P 2080Ti/PCIe or 8-GPU Dual-RC cross-node), strictly outside CUDA Graph capture.
    if is_thread_local_capture_active() {
        return Err(Sm75Error::Cuda {
            code: -1,
            msg: format!(
                "spec drafter TP={} cannot fall back to NCCL during active CUDA Graph capture (Direct UVA P2P peers not initialized)",
                refs.world_size
            ),
        });
    }
    if let Some(comm_lock) = refs.nccl_comm {
        let comm = comm_lock.lock().map_err(|_| {
            Sm75Error::Internal("spec drafter NcclComm mutex poisoned during AllReduce".to_string())
        })?;
        return comm.all_reduce_f16(in_ptr, out_ptr, elems, refs.stream);
    }

    Err(Sm75Error::Cuda {
        code: -1,
        msg: format!(
            "spec drafter TP={} AllReduce failed: Direct UVA P2P peers are not initialized and no NcclComm fallback is available",
            refs.world_size
        ),
    })
}

/// Direct UVA P2P FP16 AllReduce Sum across TP ranks (zero NCCL), with automatic
/// chunking when `num_tokens * hidden_size > p2p.max_elems`.
pub(crate) unsafe fn p2p_allreduce_fp16(
    refs: &SpecRuntimeRefs<'_>,
    in_ptr: *const c_void,
    out_ptr: *mut c_void,
    num_tokens: usize,
    hidden_size: usize,
) -> Result<()> {
    p2p_allreduce_fp16_with_peer_scratch(
        refs,
        in_ptr,
        out_ptr,
        std::ptr::null_mut(),
        0,
        num_tokens,
        hidden_size,
    )
}

/// Vocab-parallel FP16 token embedding lookup using the target model's sharded
/// `embed_tokens_tp [vocab_local, hidden_size]` followed by Direct UVA P2P AllReduce.
pub(crate) unsafe fn tp_embed_tokens_fp16(
    refs: &mut SpecRuntimeRefs<'_>,
    d_token_ids: *const i32,
    out_f16: *mut c_void,
    num_tokens: usize,
    hidden_size: usize,
) -> Result<()> {
    if num_tokens == 0 {
        return Ok(());
    }
    if refs.embed_tokens_tp.is_null() {
        return Err(Sm75Error::InvalidConfig(
            "SpecRuntimeRefs::embed_tokens_tp is null".to_string(),
        ));
    }
    if refs.world_size <= 1 {
        return refs.aot.vocab_parallel_embed_hc_fp16(
            refs.embed_tokens_tp,
            d_token_ids,
            out_f16,
            num_tokens as i64,
            hidden_size as i32,
            1,
            refs.vocab_start as i32,
            refs.vocab_end as i32,
            refs.stream.raw(),
        );
    }

    let mark = refs.arena.checkpoint();
    let d_local = refs.arena.alloc(num_tokens * hidden_size * 2)?;
    let res = (|refs: &mut SpecRuntimeRefs<'_>| -> Result<()> {
        refs.aot.vocab_parallel_embed_hc_fp16(
            refs.embed_tokens_tp,
            d_token_ids,
            d_local.as_mut_ptr(),
            num_tokens as i64,
            hidden_size as i32,
            1,
            refs.vocab_start as i32,
            refs.vocab_end as i32,
            refs.stream.raw(),
        )?;
        p2p_allreduce_fp16(refs, d_local.as_ptr(), out_f16, num_tokens, hidden_size)
    })(refs);
    refs.arena.restore(mark);
    res
}

/* ========================================================================= */
/* Exact Safetensors -> FP16 / FP32 Weight Decoding & GPU Upload Helpers     */
/* ========================================================================= */

#[inline]
pub(crate) fn fp8_e4m3fn_to_f32(b: u8) -> f32 {
    let sign = if (b & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
    let exp = ((b >> 3) & 0x0F) as i32;
    let man = (b & 0x07) as i32;
    if exp == 0 {
        sign * (man as f32) * (1.0f32 / 512.0f32)
    } else if exp == 15 && man == 7 {
        0.0f32
    } else {
        let f32_sign = ((b as u32) & 0x80) << 24;
        let f32_exp = ((exp + 120) as u32) << 23;
        let f32_man = (man as u32) << 20;
        f32::from_bits(f32_sign | f32_exp | f32_man)
    }
}

pub(crate) fn upload_bytes(runtime: &Arc<CudaRuntime>, bytes: &[u8]) -> Result<DeviceBuffer> {
    let mut buf = runtime.alloc_device(bytes.len().max(16))?;
    if !bytes.is_empty() {
        buf.copy_from_host(bytes)?;
    }
    Ok(buf)
}

pub(crate) fn upload_f16(runtime: &Arc<CudaRuntime>, vals: &[u16]) -> Result<DeviceBuffer> {
    upload_bytes(runtime, bytemuck::cast_slice(vals))
}

pub(crate) fn upload_f32(runtime: &Arc<CudaRuntime>, vals: &[f32]) -> Result<DeviceBuffer> {
    upload_bytes(runtime, bytemuck::cast_slice(vals))
}

pub(crate) fn read_scalar_f32(inspector: &RealCheckpointInspector, name: &str) -> Result<f32> {
    let (vals, _) = inspector.read_tensor_as_f32(name)?;
    vals.first()
        .copied()
        .ok_or_else(|| Sm75Error::Loader(format!("scalar tensor '{name}' is empty")))
}

pub(super) fn read_fp8_scale_info(
    inspector: &RealCheckpointInspector,
    weight_name: &str,
    rows: usize,
    cols: usize,
) -> Result<(Vec<f32>, usize, usize, usize)> {
    let stem = weight_name.strip_suffix(".weight").unwrap_or(weight_name);
    let scale_name = inspector.resolve_first_present(&[
        &format!("{stem}.weight_scale_inv"),
        &format!("{stem}.weight_scale"),
    ]);
    let Some(sname) = scale_name else {
        return Ok((vec![1.0f32], 1, rows.max(1), cols.max(1)));
    };
    let (vals, shape) = inspector.read_tensor_as_f32(&sname)?;
    if vals.len() <= 1 {
        let s = vals.first().copied().unwrap_or(1.0);
        return Ok((vec![s], 1, rows.max(1), cols.max(1)));
    }
    if shape.len() == 2 {
        let sr = shape[0].max(1);
        let sc = shape[1].max(1);
        let br = rows.div_ceil(sr).max(1);
        let bc = cols.div_ceil(sc).max(1);
        return Ok((vals, sc, br, bc));
    }
    if shape.len() == 1 && shape[0] == rows {
        return Ok((vals, 1, 1, cols.max(1)));
    }
    Ok((vec![vals[0]], 1, rows.max(1), cols.max(1)))
}

/// Decode one or more row ranges `[start..end)` of a `>= 2D` tensor into exact FP16 bits.
pub(crate) fn decode_rows_f16(
    inspector: &RealCheckpointInspector,
    weight_name: &str,
    row_ranges: &[(usize, usize)],
) -> Result<(Vec<u16>, usize, usize)> {
    let (raw, meta) = inspector.read_tensor_bytes(weight_name)?;
    if meta.shape.len() < 2 {
        return Err(Sm75Error::Loader(format!(
            "tensor '{weight_name}' expected >=2D, got {:?}",
            meta.shape
        )));
    }
    let total_rows = meta.shape[0];
    let packed_cols: usize = meta.shape[1..].iter().product();
    let logical_cols = if meta.dtype == SafeDType::U8 {
        packed_cols * 2
    } else {
        packed_cols
    };
    let out_rows: usize = row_ranges.iter().map(|&(s, e)| e.saturating_sub(s)).sum();
    for &(s, e) in row_ranges {
        if s > e || e > total_rows {
            return Err(Sm75Error::Loader(format!(
                "row slice [{s}..{e}] out of bounds for '{weight_name}' rows={total_rows}"
            )));
        }
    }

    let mut out = Vec::with_capacity(out_rows * logical_cols);
    match meta.dtype {
        SafeDType::BF16 => {
            for &(s, e) in row_ranges {
                let bytes = &raw[s * packed_cols * 2..e * packed_cols * 2];
                for chunk in bytes.chunks_exact(2) {
                    let v = bf16_bits_to_f32(u16::from_le_bytes([chunk[0], chunk[1]]));
                    out.push(f32_to_f16_bits_clamped(v));
                }
            }
        }
        SafeDType::F16 => {
            for &(s, e) in row_ranges {
                let bytes = &raw[s * packed_cols * 2..e * packed_cols * 2];
                for chunk in bytes.chunks_exact(2) {
                    out.push(u16::from_le_bytes([chunk[0], chunk[1]]));
                }
            }
        }
        SafeDType::F32 => {
            for &(s, e) in row_ranges {
                let bytes = &raw[s * packed_cols * 4..e * packed_cols * 4];
                for chunk in bytes.chunks_exact(4) {
                    let v = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                    out.push(f32_to_f16_bits_clamped(v));
                }
            }
        }
        SafeDType::F8E4M3 => {
            let (scales, scale_cols, br, bc) =
                read_fp8_scale_info(inspector, weight_name, total_rows, logical_cols)?;
            for &(s, e) in row_ranges {
                for r in s..e {
                    let sr = r / br;
                    let row_bytes = &raw[r * logical_cols..(r + 1) * logical_cols];
                    for (c, &b) in row_bytes.iter().enumerate() {
                        let sc = c / bc;
                        let scale = scales[sr * scale_cols + sc];
                        out.push(f32_to_f16_bits_clamped(fp8_e4m3fn_to_f32(b) * scale));
                    }
                }
            }
        }
        SafeDType::U8 => {
            let stem = weight_name.strip_suffix(".weight").unwrap_or(weight_name);
            let (sc_bytes, _) = inspector.read_tensor_bytes(&format!("{stem}.weight_scale"))?;
            let s2 = read_scalar_f32(inspector, &format!("{stem}.weight_scale_2"))?;
            let g_k = logical_cols / 16;
            for &(s, e) in row_ranges {
                for r in s..e {
                    let w_row = &raw[r * packed_cols..(r + 1) * packed_cols];
                    let sc_row = &sc_bytes[r * g_k..(r + 1) * g_k];
                    for (byte_idx, &packed) in w_row.iter().enumerate() {
                        let scale = fp8_e4m3fn_to_f32(sc_row[(byte_idx * 2) / 16]) * s2;
                        let lo = E2M1_LUT[(packed & 0x0F) as usize] * scale;
                        let hi = E2M1_LUT[(packed >> 4) as usize] * scale;
                        out.push(f32_to_f16_bits_clamped(lo));
                        out.push(f32_to_f16_bits_clamped(hi));
                    }
                }
            }
        }
        other => {
            return Err(Sm75Error::Loader(format!(
                "unsupported weight dtype {:?} for '{weight_name}'",
                other
            )));
        }
    }
    Ok((out, out_rows, logical_cols))
}

/// Decode column slice `[col_start..col_end)` of a 2D tensor into exact FP16 bits.
pub(crate) fn decode_cols_f16(
    inspector: &RealCheckpointInspector,
    weight_name: &str,
    col_start: usize,
    col_end: usize,
) -> Result<(Vec<u16>, usize, usize)> {
    let (raw, meta) = inspector.read_tensor_bytes(weight_name)?;
    if meta.shape.len() != 2 {
        return Err(Sm75Error::Loader(format!(
            "tensor '{weight_name}' expected 2D, got {:?}",
            meta.shape
        )));
    }
    let rows = meta.shape[0];
    let packed_cols = meta.shape[1];
    let logical_cols = if meta.dtype == SafeDType::U8 {
        packed_cols * 2
    } else {
        packed_cols
    };
    if col_start > col_end || col_end > logical_cols {
        return Err(Sm75Error::Loader(format!(
            "col slice [{col_start}..{col_end}] out of bounds for '{weight_name}' cols={logical_cols}"
        )));
    }
    let out_cols = col_end - col_start;
    let mut out = Vec::with_capacity(rows * out_cols);

    match meta.dtype {
        SafeDType::BF16 => {
            for r in 0..rows {
                let row_off = r * logical_cols * 2;
                let sl = &raw[row_off + col_start * 2..row_off + col_end * 2];
                for chunk in sl.chunks_exact(2) {
                    let v = bf16_bits_to_f32(u16::from_le_bytes([chunk[0], chunk[1]]));
                    out.push(f32_to_f16_bits_clamped(v));
                }
            }
        }
        SafeDType::F16 => {
            for r in 0..rows {
                let row_off = r * logical_cols * 2;
                let sl = &raw[row_off + col_start * 2..row_off + col_end * 2];
                for chunk in sl.chunks_exact(2) {
                    out.push(u16::from_le_bytes([chunk[0], chunk[1]]));
                }
            }
        }
        SafeDType::F32 => {
            for r in 0..rows {
                let row_off = r * logical_cols * 4;
                let sl = &raw[row_off + col_start * 4..row_off + col_end * 4];
                for chunk in sl.chunks_exact(4) {
                    let v = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                    out.push(f32_to_f16_bits_clamped(v));
                }
            }
        }
        SafeDType::F8E4M3 => {
            let (scales, scale_cols, br, bc) =
                read_fp8_scale_info(inspector, weight_name, rows, logical_cols)?;
            for r in 0..rows {
                let sr = r / br;
                let row_off = r * logical_cols;
                for c in col_start..col_end {
                    let sc = c / bc;
                    let scale = scales[sr * scale_cols + sc];
                    out.push(f32_to_f16_bits_clamped(
                        fp8_e4m3fn_to_f32(raw[row_off + c]) * scale,
                    ));
                }
            }
        }
        SafeDType::U8 => {
            if col_start % 2 != 0 || col_end % 2 != 0 {
                return Err(Sm75Error::Loader(format!(
                    "NVFP4 col slice [{col_start}..{col_end}] must be even for '{weight_name}'"
                )));
            }
            let stem = weight_name.strip_suffix(".weight").unwrap_or(weight_name);
            let (sc_bytes, _) = inspector.read_tensor_bytes(&format!("{stem}.weight_scale"))?;
            let s2 = read_scalar_f32(inspector, &format!("{stem}.weight_scale_2"))?;
            let g_k = logical_cols / 16;
            for r in 0..rows {
                let w_row = &raw[r * packed_cols..(r + 1) * packed_cols];
                let sc_row = &sc_bytes[r * g_k..(r + 1) * g_k];
                for byte_idx in (col_start / 2)..(col_end / 2) {
                    let packed = w_row[byte_idx];
                    let scale = fp8_e4m3fn_to_f32(sc_row[(byte_idx * 2) / 16]) * s2;
                    let lo = E2M1_LUT[(packed & 0x0F) as usize] * scale;
                    let hi = E2M1_LUT[(packed >> 4) as usize] * scale;
                    out.push(f32_to_f16_bits_clamped(lo));
                    out.push(f32_to_f16_bits_clamped(hi));
                }
            }
        }
        other => {
            return Err(Sm75Error::Loader(format!(
                "unsupported weight dtype {:?} for '{weight_name}'",
                other
            )));
        }
    }
    Ok((out, rows, out_cols))
}

/// Load an entire 1D or 2D tensor into FP16 device memory.
pub(crate) fn load_full_f16(
    inspector: &RealCheckpointInspector,
    runtime: &Arc<CudaRuntime>,
    name: &str,
) -> Result<(DeviceBuffer, Vec<usize>)> {
    let meta = inspector
        .tensor_meta(name)
        .ok_or_else(|| Sm75Error::Loader(format!("missing tensor '{name}' in checkpoint")))?;
    if meta.shape.len() == 1 {
        let (vals, shape) = inspector.read_tensor_as_f16(name)?;
        return Ok((upload_f16(runtime, &vals)?, shape));
    }
    let rows = meta.shape[0];
    let (vals, out_r, out_c) = decode_rows_f16(inspector, name, &[(0, rows)])?;
    Ok((upload_f16(runtime, &vals)?, vec![out_r, out_c]))
}

/// Resolve the first existing tensor name among `candidates` or return a descriptive error.
pub(crate) fn resolve_required(
    inspector: &RealCheckpointInspector,
    candidates: &[String],
    label: &str,
) -> Result<String> {
    let refs: Vec<&str> = candidates.iter().map(String::as_str).collect();
    inspector.resolve_first_present(&refs).ok_or_else(|| {
        Sm75Error::Loader(format!(
            "missing required {label} tensor; tried: {}",
            refs.join(", ")
        ))
    })
}

/// Decode a raw BF16/F16/F32 byte slice of `num_elems` elements into FP16 bits.
pub(crate) fn decode_raw_slice_f16(
    raw: &[u8],
    dtype: SafeDType,
    num_elems: usize,
    tensor_name: &str,
) -> Result<Vec<u16>> {
    let mut out = Vec::with_capacity(num_elems);
    match dtype {
        SafeDType::BF16 => {
            let expected = num_elems * 2;
            if raw.len() < expected {
                return Err(Sm75Error::Loader(format!(
                    "BF16 tensor '{tensor_name}' slice {} B < expected {expected} B",
                    raw.len()
                )));
            }
            for chunk in raw[..expected].chunks_exact(2) {
                let v = bf16_bits_to_f32(u16::from_le_bytes([chunk[0], chunk[1]]));
                out.push(f32_to_f16_bits_clamped(v));
            }
        }
        SafeDType::F16 => {
            let expected = num_elems * 2;
            if raw.len() < expected {
                return Err(Sm75Error::Loader(format!(
                    "F16 tensor '{tensor_name}' slice {} B < expected {expected} B",
                    raw.len()
                )));
            }
            for chunk in raw[..expected].chunks_exact(2) {
                out.push(u16::from_le_bytes([chunk[0], chunk[1]]));
            }
        }
        SafeDType::F32 => {
            let expected = num_elems * 4;
            if raw.len() < expected {
                return Err(Sm75Error::Loader(format!(
                    "F32 tensor '{tensor_name}' slice {} B < expected {expected} B",
                    raw.len()
                )));
            }
            for chunk in raw[..expected].chunks_exact(4) {
                let v = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                out.push(f32_to_f16_bits_clamped(v));
            }
        }
        other => {
            return Err(Sm75Error::Loader(format!(
                "unsupported raw slice dtype {:?} for '{tensor_name}'",
                other
            )));
        }
    }
    Ok(out)
}

/* ========================================================================= */
/* Shared Target lm_head & Dense Linear Helpers for DSpark-7 / MTP3/4        */
/* ========================================================================= */

/// Optional NVFP4 Hot-Vocab draft LM head (`sm75_lm_head_hot_vocab_nvfp4`, e.g. 81,920 hot
/// tokens) reducing MTP4 draft-head HBM traffic by ~4x (716 MB -> 177 MB) with fused 2-stage argmax.
pub struct HotVocabNvfp4Head {
    pub w_hot_nvfp4: DeviceBuffer,
    pub w_hot_scale: DeviceBuffer,
    pub w_scale2: Option<DeviceBuffer>,
    pub hot_to_global_ids: Option<DeviceBuffer>,
    pub hot_vocab_size: usize,
    pub w_is_vec4: bool,
}

impl std::fmt::Debug for HotVocabNvfp4Head {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HotVocabNvfp4Head")
            .field("hot_vocab_size", &self.hot_vocab_size)
            .field("w_is_vec4", &self.w_is_vec4)
            .finish()
    }
}

/// Zero-copy shared reference to the target model's vocab-sharded `lm_head`
/// (`[vocab_local, hidden_size]`), supporting FP16, INT8 W8A16/W8A8, and NVFP4.
#[derive(Clone)]
pub enum SharedTargetLmHead {
    /// Use `refs.lm_head_tp` directly as an FP16 `[vocab_local, hidden_size]` weight matrix.
    Fp16,
    /// Borrow the target runner's single-copy SM75 INT8 Group128 `lm_head_tp`.
    Int8(SharedLmHeadInt8),
    /// Borrow the target runner's Humming-repacked NVFP4 `lm_head_tp` (e.g. `Qwen3.8-27B-NVFP4`).
    Nvfp4 {
        repacked_addr: usize,
        scale_addr: usize,
        scale2_addr: usize,
        locks_addr: usize,
        num_sms: u32,
    },
}

impl std::fmt::Debug for SharedTargetLmHead {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Fp16 => write!(f, "SharedTargetLmHead::Fp16"),
            Self::Int8(s) => f
                .debug_struct("SharedTargetLmHead::Int8")
                .field("mode", &s.mode)
                .field("n", &s.weight.n)
                .field("k", &s.weight.k)
                .finish(),
            Self::Nvfp4 { num_sms, .. } => f
                .debug_struct("SharedTargetLmHead::Nvfp4")
                .field("num_sms", num_sms)
                .finish(),
        }
    }
}

/// Fast FP16 row-major NT linear helper (uses SM75 GEMV for skinny decode, cuBLAS TC otherwise).
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn spec_linear_f16_nt(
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
    if m == 0 || n == 0 || k == 0 {
        return Ok(());
    }
    if (2..=8).contains(&m) && aot.has_transposed_tc_gemm() {
        match aot.transposed_tc_gemm_fp16_m2_8(
            a,
            b,
            c,
            m as i32,
            n as i32,
            k as i32,
            stream.raw(),
        ) {
            Ok(()) => return Ok(()),
            Err(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                ..
            }) => {}
            Err(err) => return Err(err),
        }
    }
    if (k % 8) == 0 && (m <= 4 || (m <= 8 && n <= 32)) {
        match aot.fp16_gemv_nt(a, b, c, m as i32, n as i32, k as i32, stream.raw()) {
            Ok(()) => return Ok(()),
            Err(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                ..
            }) => {}
            Err(err) => return Err(err),
        }
    }
    cublas.gemm_f16_row_major_nt(m as i32, n as i32, k as i32, 1.0, a, b, 0.0, c)
}

/// Dispatch a `DenseLinearWeight` for speculative drafters (`M=2..8` Transposed TC INT8,
/// W8A16 decode `M == 1`, Humming IMMA with `sk=1` strictly gated to `M <= 256` on prefill).
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn spec_dispatch_dense_linear(
    aot: &Sm75AotLibrary,
    cublas: &CublasHandle,
    stream: &CudaStream,
    arena: &mut StaticArena,
    num_sms: u32,
    decode_w8a8: bool,
    locks: *mut i32,
    m: usize,
    n: usize,
    k: usize,
    a_fp16: *const c_void,
    w: &DenseLinearWeight,
    c_fp16: *mut c_void,
) -> Result<()> {
    if m == 0 || n == 0 || k == 0 {
        return Ok(());
    }
    match w {
        DenseLinearWeight::Fp16(buf) => {
            spec_linear_f16_nt(cublas, aot, stream, m, n, k, a_fp16, buf.as_ptr(), c_fp16)
        }
        DenseLinearWeight::Int8W8A16(flat) => aot.int8_gemv_w8a16_group128(
            a_fp16,
            flat.qweight_flat.as_ptr() as *const i8,
            flat.w_scale.as_ptr() as *const f32,
            c_fp16,
            m as i32,
            n as i32,
            k as i32,
            i32::from(flat.bs_is_humming_layout),
            stream.raw(),
        ),
        DenseLinearWeight::Int8W8A8(flat) => {
            let tc_min_m = transposed_tc_int8_min_m(decode_w8a8);
            if m >= tc_min_m
                && m <= 8
                && aot.has_transposed_tc_gemm()
                && (k % INT8_GROUP_SIZE) == 0
                && (!flat.bs_is_humming_layout || (n % 64) == 0)
            {
                let mark = arena.checkpoint();
                let d_q = arena.alloc((m * k).max(16))?;
                let d_s = arena.alloc_typed::<f32>((m * (k / INT8_GROUP_SIZE)).max(1))?;
                let tc_res = (|| -> Result<bool> {
                    aot.quantize_dynamic_group128_fp16_to_int8(
                        a_fp16,
                        d_q.as_mut_ptr() as *mut i8,
                        d_s.as_mut_ptr() as *mut f32,
                        m as i32,
                        k as i32,
                        stream.raw(),
                    )?;
                    match aot.transposed_tc_gemm_int8_g128_m2_8(
                        d_q.as_ptr() as *const i8,
                        d_s.as_ptr() as *const f32,
                        flat.qweight_flat.as_ptr() as *const i8,
                        flat.w_scale.as_ptr() as *const f32,
                        c_fp16,
                        m as i32,
                        n as i32,
                        k as i32,
                        i32::from(flat.bs_is_humming_layout),
                        stream.raw(),
                    ) {
                        Ok(()) => Ok(true),
                        Err(Sm75Error::AotKernel {
                            status: SM75_ERR_UNSUPPORTED,
                            ..
                        }) => Ok(false),
                        Err(err) => Err(err),
                    }
                })();
                arena.restore(mark);
                if tc_res? {
                    return Ok(());
                }
            }
            if m <= 8 && !decode_w8a8 {
                return aot.int8_gemv_w8a16_group128(
                    a_fp16,
                    flat.qweight_flat.as_ptr() as *const i8,
                    flat.w_scale.as_ptr() as *const f32,
                    c_fp16,
                    m as i32,
                    n as i32,
                    k as i32,
                    i32::from(flat.bs_is_humming_layout),
                    stream.raw(),
                );
            }
            let mark = arena.checkpoint();
            let d_q = arena.alloc((m * k).max(16))?;
            let d_s = arena.alloc_typed::<f32>((m * (k / INT8_GROUP_SIZE)).max(1))?;
            let sk_locks = if m <= 256 { locks } else { std::ptr::null_mut() };
            let res = (|| -> Result<()> {
                aot.quantize_dynamic_group128_fp16_to_int8(
                    a_fp16,
                    d_q.as_mut_ptr() as *mut i8,
                    d_s.as_mut_ptr() as *mut f32,
                    m as i32,
                    k as i32,
                    stream.raw(),
                )?;
                dispatch_w8a8_int8_weight(
                    aot,
                    stream,
                    num_sms,
                    sk_locks,
                    m,
                    n,
                    k,
                    d_q.as_ptr() as *const i8,
                    d_s.as_ptr() as *const f32,
                    flat,
                    c_fp16,
                )
            })();
            arena.restore(mark);
            res
        }
    }
}

/// Stream-K gating policy for `Qwen3.8-27B-NVFP4` dense linear & `lm_head` Humming GEMMs.
///
/// Only small-N single-M-tile shapes (`m <= 16 && n <= 512`) may enable Stream-K; all large-N
/// MLP (`N = 5120 / 8704 / 17408`) and vocab-sharded `lm_head` (`N = 31040..248320`) shapes run
/// deterministic `use_stream_k = 0` (`bm = 16` for `m <= 32`, `bm = 64` for `m > 32`).
#[inline]
pub(crate) fn q38_nvfp4_use_stream_k(m: usize, n: usize, has_locks: bool) -> i32 {
    if m <= 16 && n <= 512 && has_locks {
        1
    } else {
        0
    }
}

/// Project hidden states `[num_rows, hidden_size]` through the target model's shared vocab-sharded
/// `lm_head` (FP16, INT8 W8A16/W8A8, or NVFP4) into `out_logits [num_rows, vocab_local]` FP16.
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn project_shared_lm_head(
    refs: &mut SpecRuntimeRefs<'_>,
    shared: &SharedTargetLmHead,
    num_sms: u32,
    locks: *mut i32,
    h_in: *const c_void,
    num_rows: usize,
    hidden_size: usize,
    out_logits: *mut c_void,
) -> Result<()> {
    let vocab_local = (refs.vocab_end - refs.vocab_start) as usize;
    if num_rows == 0 || vocab_local == 0 {
        return Ok(());
    }
    match shared {
        SharedTargetLmHead::Fp16 => {
            if refs.lm_head_tp.is_null() {
                return Err(Sm75Error::InvalidConfig(
                    "SpecRuntimeRefs::lm_head_tp is null for FP16 shared lm_head".to_string(),
                ));
            }
            spec_linear_f16_nt(
                refs.cublas,
                refs.aot,
                refs.stream,
                num_rows,
                vocab_local,
                hidden_size,
                h_in,
                refs.lm_head_tp,
                out_logits,
            )
        }
        SharedTargetLmHead::Int8(sh) => match sh.mode {
            LmHeadQuantMode::W8A16 | LmHeadQuantMode::Fp16 => refs.aot.int8_gemv_w8a16_group128(
                h_in,
                sh.weight.qweight_flat.as_ptr() as *const i8,
                sh.weight.w_scale.as_ptr() as *const f32,
                out_logits,
                num_rows as i32,
                vocab_local as i32,
                hidden_size as i32,
                i32::from(sh.weight.bs_is_humming_layout),
                refs.stream.raw(),
            ),
            LmHeadQuantMode::Int8Group128 => {
                if num_rows <= 8 {
                    refs.aot.int8_gemv_w8a16_group128(
                        h_in,
                        sh.weight.qweight_flat.as_ptr() as *const i8,
                        sh.weight.w_scale.as_ptr() as *const f32,
                        out_logits,
                        num_rows as i32,
                        vocab_local as i32,
                        hidden_size as i32,
                        i32::from(sh.weight.bs_is_humming_layout),
                        refs.stream.raw(),
                    )
                } else {
                    let mark = refs.arena.checkpoint();
                    let d_q = refs.arena.alloc((num_rows * hidden_size).max(16))?;
                    let d_s = refs
                        .arena
                        .alloc_typed::<f32>((num_rows * (hidden_size / INT8_GROUP_SIZE)).max(1))?;
                    let sk_locks = if num_rows <= 256 {
                        locks
                    } else {
                        std::ptr::null_mut()
                    };
                    let res = (|| -> Result<()> {
                        refs.aot.quantize_dynamic_group128_fp16_to_int8(
                            h_in,
                            d_q.as_mut_ptr() as *mut i8,
                            d_s.as_mut_ptr() as *mut f32,
                            num_rows as i32,
                            hidden_size as i32,
                            refs.stream.raw(),
                        )?;
                        dispatch_w8a8_int8_weight(
                            refs.aot,
                            refs.stream,
                            num_sms,
                            sk_locks,
                            num_rows,
                            vocab_local,
                            hidden_size,
                            d_q.as_ptr() as *const i8,
                            d_s.as_ptr() as *const f32,
                            &sh.weight,
                            out_logits,
                        )
                    })();
                    refs.arena.restore(mark);
                    res
                }
            }
        },
        SharedTargetLmHead::Nvfp4 {
            repacked_addr,
            scale_addr,
            scale2_addr,
            locks_addr,
            num_sms: lm_sms,
        } => {
            let use_sk = q38_nvfp4_use_stream_k(num_rows, vocab_local, *locks_addr != 0);
            let bm = if num_rows > 32 { 64u32 } else { 16u32 };
            let mut args = Sm75HummingGemmArgs {
                a: h_in,
                b: *repacked_addr as *const c_void,
                c: out_logits,
                bs: *scale_addr as *const c_void,
                bs2: *scale2_addr as *const c_void,
                sorted_ids: std::ptr::null(),
                expert_ids: std::ptr::null(),
                num_tokens_padded: std::ptr::null(),
                expert_layout: std::ptr::null(),
                routed_scale: std::ptr::null(),
                locks: if use_sk != 0 {
                    *locks_addr as *mut i32
                } else {
                    std::ptr::null_mut()
                },
                shape_m: num_rows as u32,
                shape_n: vocab_local as u32,
                shape_k: hidden_size as u32,
                num_experts: 0,
                top_k: 1,
                num_sms: (*lm_sms).max(num_sms),
                gemm_kind: Sm75HummingGemmKind::Dense as i32,
                weight_dtype: Sm75HummingWeightDType::Nvfp4E2M1 as i32,
                use_routed_scale: 0,
                use_stream_k: use_sk,
            };
            match refs.aot.humming_gemm_bm(&args, bm, refs.stream.raw()) {
                Ok(()) => Ok(()),
                Err(Sm75Error::AotKernel {
                    status: SM75_ERR_UNSUPPORTED,
                    ..
                }) if bm != 16 || args.use_stream_k != 0 => {
                    args.use_stream_k = 0;
                    args.locks = std::ptr::null_mut();
                    refs.aot.humming_gemm_bm(&args, 16, refs.stream.raw())
                }
                Err(err) => Err(err),
            }
        }
    }
}

/* ========================================================================= */
/* Qwen38DSparkGpuDrafter (RadixArk/Qwen3.8-27B-DSpark, 5L Qwen3 Full Attn)  */
/* ========================================================================= */

