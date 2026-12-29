//! Encoding pipelines (CPU, ephemeral GPU, resident GPU, mock, cache) for `MuseVisionTransformer`.

use super::*;

impl MuseVisionTransformer {
    /// Encode a single preprocessed frame on CPU in exact FP32 math matching
    /// `fastllm_muse_glimmer_vision.cpp` (`[num_merged_tokens, out_hidden_size]` FP16 output).
    fn encode_frame_cpu(
        &self,
        frame: &PreprocessedImage,
        w: &MuseVisionHostWeights,
    ) -> Result<Vec<u16>> {
        let cfg = &self.config;
        let h = frame.grid_thw[1] as usize;
        let gw = frame.grid_thw[2] as usize;
        let n = h * gw;
        let width = cfg.hidden_size;
        let inter = cfg.intermediate_size;
        let pw = cfg.patch_width();
        let heads = cfg.num_heads;
        let head_dim = cfg.head_dim();
        let side = cfg.pos_emb_height;

        let layout = build_muse_window_layout(h, gw, side)?;
        let mut packed_patches = vec![0.0f32; n * pw];
        for raster_idx in 0..n {
            let packed_row = layout.order[raster_idx];
            packed_patches[packed_row * pw..(packed_row + 1) * pw]
                .copy_from_slice(&frame.patches_f32[raster_idx * pw..(raster_idx + 1) * pw]);
        }
        let positions = build_muse_ij_pos_embeds(&w.pos_table, side, width, h, gw, &layout)?;

        let mut projected = linear_dense_f32(&packed_patches, n, &w.patch_embed_weight)?;
        for (dst, &pos) in projected.iter_mut().zip(positions.iter()) {
            *dst += pos;
        }
        let mut hidden = layer_norm_f32(
            &projected,
            n,
            width,
            &w.ln_pre_weight,
            &w.ln_pre_bias,
            cfg.layer_norm_eps,
        );

        let mut row_scratch = vec![0.0f32; pw.max(width).max(inter)];
        for (layer_idx, lw) in w.layers.iter().enumerate() {
            let normed = layer_norm_f32(
                &hidden,
                n,
                width,
                &lw.norm1_weight,
                &lw.norm1_bias,
                cfg.layer_norm_eps,
            );
            let q = linear_mxfp8_f32(&normed, n, &lw.q_proj, &mut row_scratch)?;
            let k = linear_mxfp8_f32(&normed, n, &lw.k_proj, &mut row_scratch)?;
            let v = linear_mxfp8_f32(&normed, n, &lw.v_proj, &mut row_scratch)?;

            let is_window = cfg.layer_is_window[layer_idx] && layout.windows.len() > 1;
            let attn_out = if !is_window {
                muse_bidirectional_attention_qkv_f32(
                    &q,
                    &k,
                    &v,
                    &layout.xs,
                    &layout.ys,
                    heads,
                    head_dim,
                    cfg.rope_theta,
                )?
            } else {
                let mut combined = vec![0.0f32; n * width];
                for win in &layout.windows {
                    let s = win.start * width;
                    let e = (win.start + win.length) * width;
                    let part = muse_bidirectional_attention_qkv_f32(
                        &q[s..e],
                        &k[s..e],
                        &v[s..e],
                        &layout.xs[win.start..win.start + win.length],
                        &layout.ys[win.start..win.start + win.length],
                        heads,
                        head_dim,
                        cfg.rope_theta,
                    )?;
                    combined[s..e].copy_from_slice(&part);
                }
                combined
            };

            let residual = linear_mxfp8_f32(&attn_out, n, &lw.o_proj, &mut row_scratch)?;
            for (dst, &res) in hidden.iter_mut().zip(residual.iter()) {
                *dst += res;
            }

            // Feed-forward layer is independent across patches (chunked in 1024-patch slices).
            let mut start = 0usize;
            while start < n {
                let chunk = (n - start).min(MUSE_MLP_CHUNK_PATCHES);
                let slice = &mut hidden[start * width..(start + chunk) * width];
                let norm2 = layer_norm_f32(
                    slice,
                    chunk,
                    width,
                    &lw.norm2_weight,
                    &lw.norm2_bias,
                    cfg.layer_norm_eps,
                );
                let mut mid = linear_nvfp4_f32(&norm2, chunk, &lw.mlp_fc1, &mut row_scratch)?;
                for val in &mut mid {
                    *val = gelu_exact_f32(*val);
                }
                let out = linear_mxfp8_f32(&mid, chunk, &lw.mlp_fc2, &mut row_scratch)?;
                for (dst, &o) in slice.iter_mut().zip(out.iter()) {
                    *dst += o;
                }
                start += chunk;
            }
        }

        let post = layer_norm_f32(
            &hidden,
            n,
            width,
            &w.ln_post_weight,
            &w.ln_post_bias,
            cfg.layer_norm_eps,
        );
        let merged = fold_2x2_channel_first_f32(&post, &layout.order, h, gw, width)?;
        let num_tokens = n / 4;
        let mut first = linear_dense_f32(&merged, num_tokens, &w.adapter_fc1)?;
        for val in &mut first {
            *val = gelu_exact_f32(*val);
        }
        let mut second = linear_dense_f32(&first, num_tokens, &w.adapter_fc2)?;
        for val in &mut second {
            *val = gelu_exact_f32(*val);
        }
        let projected_out = linear_dense_f32(&second, num_tokens, &w.vision_projection)?;
        Ok(projected_out.into_iter().map(f32_to_f16_clamped).collect())
    }

    /// Encode one frame with transient GPU GEMM/LayerNorm/GELU acceleration:
    /// - Allocates ONE reusable set of transient `EphemeralBuffer` scratch buffers and ONE
    ///   reusable host staging buffer (`PinnedBuffer` DMA when available) for the entire 50-layer
    ///   forward (eliminating ~300 per-layer `cudaMalloc`/`cudaFree` stalls).
    /// - Parallelizes NVFP4/MXFP8/BF16 -> FP16 dequantization and `head_dim = 96` bidirectional
    ///   attention across CPU cores via zero-dependency `std::thread::scope`.
    /// - Drops every transient `DeviceBuffer` on return and unconditionally resets
    ///   `ephemeral_active_gpu_bytes` to `0` via `EphemeralScopeGuard`.
    fn encode_frame_ephemeral_gpu(
        &self,
        frame: &PreprocessedImage,
        w: &MuseVisionHostWeights,
        ctx: &MuseGpuContext,
        aot: &Sm75AotLibrary,
    ) -> Result<Vec<u16>> {
        let _guard = EphemeralScopeGuard {
            active: &self.ephemeral_active_gpu_bytes,
        };
        ctx.runtime.set_device(ctx.device_id)?;
        let stream = ctx.runtime.create_stream()?;
        let cublas = ctx.runtime.create_cublas()?;
        cublas.set_stream(&stream)?;
        let raw_stream: Sm75Stream = stream.raw().cast();

        let cfg = &self.config;
        let h = frame.grid_thw[1] as usize;
        let gw = frame.grid_thw[2] as usize;
        let n = h * gw;
        let width = cfg.hidden_size;
        let inter = cfg.intermediate_size;
        let pw = cfg.patch_width();
        let heads = cfg.num_heads;
        let head_dim = cfg.head_dim();
        let side = cfg.pos_emb_height;
        let merged_dim = cfg.merged_dim();
        let ah = cfg.adapter_hidden_size;
        let out_h = cfg.out_hidden_size;
        let num_tokens = n / 4;
        let max_chunk = n.min(MUSE_MLP_CHUNK_PATCHES);
        let max_w_elems = (width * pw)
            .max(width * width)
            .max(inter * width)
            .max(ah * merged_dim)
            .max(ah * ah)
            .max(out_h * ah);
        let max_bias_elems = width.max(inter);

        let layout = build_muse_window_layout(h, gw, side)?;
        let rope_angles =
            build_muse_rope_2d_cos_sin(&layout.xs, &layout.ys, head_dim, cfg.rope_theta)?;
        let mut packed_patches_f16 = vec![0u16; n * pw];
        for raster_idx in 0..n {
            let dst = layout.order[raster_idx] * pw;
            let src = raster_idx * pw;
            write_f32_to_f16_slice(
                &frame.patches_f32[src..src + pw],
                &mut packed_patches_f16[dst..dst + pw],
            );
        }
        let positions_f32 = build_muse_ij_pos_embeds(&w.pos_table, side, width, h, gw, &layout)?;
        let mut positions_f16 = vec![0u16; n * width];
        write_f32_to_f16_slice(&positions_f32, &mut positions_f16);

        let alloc_raw = |bytes: usize| -> Result<EphemeralBuffer> {
            EphemeralBuffer::alloc_uninit(
                &ctx.runtime,
                bytes,
                &self.ephemeral_active_gpu_bytes,
                &self.ephemeral_peak_gpu_bytes,
            )
        };

        // Single reusable host staging (pinned DMA preferred) + reusable bias/LN staging.
        let mut weight_stage = EphemeralHostStage::new(&ctx.runtime, max_w_elems);
        let mut bias_stage = vec![0u16; max_bias_elems];
        let mut bias2_stage = vec![0u16; width];
        let mut ln_w_stage = vec![0u16; width];
        let mut ln_b_stage = vec![0u16; width];

        // Single reusable transient GPU scratch set across all 50 layers + adapter + projection.
        let weight_dev = alloc_raw(max_w_elems * 2)?;
        let bias_dev = alloc_raw(max_bias_elems * 2)?;
        let bias2_dev = alloc_raw(width * 2)?;
        let ln_w_dev = alloc_raw(width * 2)?;
        let ln_b_dev = alloc_raw(width * 2)?;
        let hidden_dev = alloc_raw(n * width * 2)?;
        let norm_dev = alloc_raw(n * width * 2)?;
        let attn_buf_dev = alloc_raw(n * width * 2)?;
        let mid_dev = alloc_raw(max_chunk * inter * 2)?;
        let fc2_extra_w_dev = if n > MUSE_MLP_CHUNK_PATCHES {
            Some(alloc_raw(width * inter * 2)?)
        } else {
            None
        };

        // Patch embedding + positional add + ln_pre (drops patches_dev immediately after).
        {
            let patches_dev = alloc_raw(n * pw * 2)?;
            let patch_w_elems = width * pw;
            w.patch_embed_weight
                .to_f16_into(weight_stage.as_mut_u16(patch_w_elems))?;
            write_f32_to_f16_slice(&w.ln_pre_weight, &mut ln_w_stage);
            write_f32_to_f16_slice(&w.ln_pre_bias, &mut ln_b_stage);
            let hidden_ptr = hidden_dev.buf.raw_mut_ptr();
            unsafe {
                ctx.runtime.memcpy_h2d_async(
                    patches_dev.buf.raw_mut_ptr(),
                    u16_as_bytes(&packed_patches_f16),
                    &stream,
                )?;
                ctx.runtime.memcpy_h2d_async(
                    hidden_ptr,
                    u16_as_bytes(&positions_f16),
                    &stream,
                )?;
                ctx.runtime.memcpy_h2d_async(
                    weight_dev.buf.raw_mut_ptr(),
                    weight_stage.as_bytes(patch_w_elems),
                    &stream,
                )?;
                cublas.gemm_f16_row_major_nt(
                    n as i32,
                    width as i32,
                    pw as i32,
                    1.0,
                    patches_dev.buf.as_ptr(),
                    weight_dev.buf.as_ptr(),
                    1.0,
                    hidden_ptr,
                )?;
                ctx.runtime.memcpy_h2d_async(
                    ln_w_dev.buf.raw_mut_ptr(),
                    u16_as_bytes(&ln_w_stage),
                    &stream,
                )?;
                ctx.runtime.memcpy_h2d_async(
                    ln_b_dev.buf.raw_mut_ptr(),
                    u16_as_bytes(&ln_b_stage),
                    &stream,
                )?;
                aot.vit_layernorm_fp16(
                    hidden_ptr as *const c_void,
                    ln_w_dev.buf.as_ptr(),
                    ln_b_dev.buf.as_ptr(),
                    hidden_ptr,
                    n as i64,
                    width as i32,
                    cfg.layer_norm_eps,
                    raw_stream,
                )?;
            }
            stream.synchronize()?;
        }

        // Reusable host buffers for parallel head_dim=96 attention across all 50 layers.
        let attn_elems = n * width;
        let mut q_host_f16 = vec![0u16; attn_elems];
        let mut k_host_f16 = vec![0u16; attn_elems];
        let mut v_host_f16 = vec![0u16; attn_elems];
        let mut q_host = vec![0.0f32; attn_elems];
        let mut k_host = vec![0.0f32; attn_elems];
        let mut v_host = vec![0.0f32; attn_elems];
        let mut q_rot = vec![0.0f32; attn_elems];
        let mut k_rot = vec![0.0f32; attn_elems];
        let mut v_rot = vec![0.0f32; attn_elems];
        let mut head_out_buf = vec![0.0f32; attn_elems];
        let mut attn_out_f32 = vec![0.0f32; attn_elems];
        let mut attn_out_f16 = vec![0u16; attn_elems];

        for (layer_idx, lw) in w.layers.iter().enumerate() {
            write_f32_to_f16_slice(&lw.norm1_weight, &mut ln_w_stage);
            write_f32_to_f16_slice(&lw.norm1_bias, &mut ln_b_stage);
            unsafe {
                ctx.runtime.memcpy_h2d_async(
                    ln_w_dev.buf.raw_mut_ptr(),
                    u16_as_bytes(&ln_w_stage),
                    &stream,
                )?;
                ctx.runtime.memcpy_h2d_async(
                    ln_b_dev.buf.raw_mut_ptr(),
                    u16_as_bytes(&ln_b_stage),
                    &stream,
                )?;
                aot.vit_layernorm_fp16(
                    hidden_dev.buf.as_ptr(),
                    ln_w_dev.buf.as_ptr(),
                    ln_b_dev.buf.as_ptr(),
                    norm_dev.buf.raw_mut_ptr(),
                    n as i64,
                    width as i32,
                    cfg.layer_norm_eps,
                    raw_stream,
                )?;
            }

            run_ephemeral_mxfp8_proj_reuse(
                &ctx.runtime,
                &cublas,
                aot,
                &stream,
                raw_stream,
                norm_dev.buf.as_ptr(),
                n,
                &lw.q_proj,
                &weight_dev.buf,
                &bias_dev.buf,
                &attn_buf_dev.buf,
                &mut weight_stage,
                &mut bias_stage,
                &mut q_host_f16,
            )?;
            run_ephemeral_mxfp8_proj_reuse(
                &ctx.runtime,
                &cublas,
                aot,
                &stream,
                raw_stream,
                norm_dev.buf.as_ptr(),
                n,
                &lw.k_proj,
                &weight_dev.buf,
                &bias_dev.buf,
                &attn_buf_dev.buf,
                &mut weight_stage,
                &mut bias_stage,
                &mut k_host_f16,
            )?;
            run_ephemeral_mxfp8_proj_reuse(
                &ctx.runtime,
                &cublas,
                aot,
                &stream,
                raw_stream,
                norm_dev.buf.as_ptr(),
                n,
                &lw.v_proj,
                &weight_dev.buf,
                &bias_dev.buf,
                &attn_buf_dev.buf,
                &mut weight_stage,
                &mut bias_stage,
                &mut v_host_f16,
            )?;

            write_f16_to_f32_slice(&q_host_f16, &mut q_host);
            write_f16_to_f32_slice(&k_host_f16, &mut k_host);
            write_f16_to_f32_slice(&v_host_f16, &mut v_host);

            let is_window = cfg.layer_is_window[layer_idx] && layout.windows.len() > 1;
            if !is_window {
                muse_bidirectional_attention_qkv_scratch_f32(
                    &q_host,
                    &k_host,
                    &v_host,
                    &rope_angles,
                    n,
                    heads,
                    head_dim,
                    &mut q_rot,
                    &mut k_rot,
                    &mut v_rot,
                    &mut head_out_buf,
                    &mut attn_out_f32,
                );
            } else {
                for win in &layout.windows {
                    let s = win.start * width;
                    let e = (win.start + win.length) * width;
                    let win_elems = e - s;
                    let as_off = win.start * head_dim;
                    let ae_off = (win.start + win.length) * head_dim;
                    muse_bidirectional_attention_qkv_scratch_f32(
                        &q_host[s..e],
                        &k_host[s..e],
                        &v_host[s..e],
                        &rope_angles[as_off..ae_off],
                        win.length,
                        heads,
                        head_dim,
                        &mut q_rot[..win_elems],
                        &mut k_rot[..win_elems],
                        &mut v_rot[..win_elems],
                        &mut head_out_buf[..win_elems],
                        &mut attn_out_f32[s..e],
                    );
                }
            }

            write_f32_to_f16_slice(&attn_out_f32, &mut attn_out_f16);
            let o_elems = lw.o_proj.n * lw.o_proj.k;
            lw.o_proj
                .dequantize_f16_into(weight_stage.as_mut_u16(o_elems))?;
            unsafe {
                ctx.runtime.memcpy_h2d_async(
                    attn_buf_dev.buf.raw_mut_ptr(),
                    u16_as_bytes(&attn_out_f16),
                    &stream,
                )?;
                ctx.runtime.memcpy_h2d_async(
                    weight_dev.buf.raw_mut_ptr(),
                    weight_stage.as_bytes(o_elems),
                    &stream,
                )?;
                if let Some(b) = lw.o_proj.bias.as_deref() {
                    write_f32_to_f16_slice(b, &mut bias_stage[..lw.o_proj.n]);
                    ctx.runtime.memcpy_h2d_async(
                        bias_dev.buf.raw_mut_ptr(),
                        u16_as_bytes(&bias_stage[..lw.o_proj.n]),
                        &stream,
                    )?;
                    aot.vit_bias_act_fp16(
                        hidden_dev.buf.raw_mut_ptr(),
                        bias_dev.buf.as_ptr(),
                        n as i64,
                        width as i32,
                        VIT_ACT_IDENTITY,
                        raw_stream,
                    )?;
                }
                cublas.gemm_f16_row_major_nt(
                    n as i32,
                    width as i32,
                    width as i32,
                    1.0,
                    attn_buf_dev.buf.as_ptr(),
                    weight_dev.buf.as_ptr(),
                    1.0,
                    hidden_dev.buf.raw_mut_ptr(),
                )?;
            }
            stream.synchronize()?;

            // Chunked MLP: norm2 -> fc1 -> exact GELU -> fc2 -> residual into hidden_dev.
            write_f32_to_f16_slice(&lw.norm2_weight, &mut ln_w_stage);
            write_f32_to_f16_slice(&lw.norm2_bias, &mut ln_b_stage);
            let fc1_b_ptr = if let Some(b) = lw.mlp_fc1.bias.as_deref() {
                write_f32_to_f16_slice(b, &mut bias_stage[..inter]);
                unsafe {
                    ctx.runtime.memcpy_h2d_async(
                        bias_dev.buf.raw_mut_ptr(),
                        u16_as_bytes(&bias_stage[..inter]),
                        &stream,
                    )?;
                }
                bias_dev.buf.as_ptr()
            } else {
                std::ptr::null()
            };
            let has_fc2_b = if let Some(b) = lw.mlp_fc2.bias.as_deref() {
                write_f32_to_f16_slice(b, &mut bias2_stage[..width]);
                unsafe {
                    ctx.runtime.memcpy_h2d_async(
                        bias2_dev.buf.raw_mut_ptr(),
                        u16_as_bytes(&bias2_stage[..width]),
                        &stream,
                    )?;
                }
                true
            } else {
                false
            };
            unsafe {
                ctx.runtime.memcpy_h2d_async(
                    ln_w_dev.buf.raw_mut_ptr(),
                    u16_as_bytes(&ln_w_stage),
                    &stream,
                )?;
                ctx.runtime.memcpy_h2d_async(
                    ln_b_dev.buf.raw_mut_ptr(),
                    u16_as_bytes(&ln_b_stage),
                    &stream,
                )?;
            }

            let fc1_elems = lw.mlp_fc1.n * lw.mlp_fc1.k;
            let fc2_elems = lw.mlp_fc2.n * lw.mlp_fc2.k;
            if n <= MUSE_MLP_CHUNK_PATCHES {
                lw.mlp_fc1
                    .dequantize_f16_into(weight_stage.as_mut_u16(fc1_elems))?;
                unsafe {
                    aot.vit_layernorm_fp16(
                        hidden_dev.buf.as_ptr(),
                        ln_w_dev.buf.as_ptr(),
                        ln_b_dev.buf.as_ptr(),
                        norm_dev.buf.raw_mut_ptr(),
                        n as i64,
                        width as i32,
                        cfg.layer_norm_eps,
                        raw_stream,
                    )?;
                    ctx.runtime.memcpy_h2d_async(
                        weight_dev.buf.raw_mut_ptr(),
                        weight_stage.as_bytes(fc1_elems),
                        &stream,
                    )?;
                    cublas.gemm_f16_row_major_nt(
                        n as i32,
                        inter as i32,
                        width as i32,
                        1.0,
                        norm_dev.buf.as_ptr(),
                        weight_dev.buf.as_ptr(),
                        0.0,
                        mid_dev.buf.raw_mut_ptr(),
                    )?;
                    aot.vit_bias_act_fp16(
                        mid_dev.buf.raw_mut_ptr(),
                        fc1_b_ptr,
                        n as i64,
                        inter as i32,
                        VIT_ACT_GELU_EXACT,
                        raw_stream,
                    )?;
                }
                stream.synchronize()?;

                lw.mlp_fc2
                    .dequantize_f16_into(weight_stage.as_mut_u16(fc2_elems))?;
                unsafe {
                    ctx.runtime.memcpy_h2d_async(
                        weight_dev.buf.raw_mut_ptr(),
                        weight_stage.as_bytes(fc2_elems),
                        &stream,
                    )?;
                    if has_fc2_b {
                        aot.vit_bias_act_fp16(
                            hidden_dev.buf.raw_mut_ptr(),
                            bias2_dev.buf.as_ptr(),
                            n as i64,
                            width as i32,
                            VIT_ACT_IDENTITY,
                            raw_stream,
                        )?;
                    }
                    cublas.gemm_f16_row_major_nt(
                        n as i32,
                        width as i32,
                        inter as i32,
                        1.0,
                        mid_dev.buf.as_ptr(),
                        weight_dev.buf.as_ptr(),
                        1.0,
                        hidden_dev.buf.raw_mut_ptr(),
                    )?;
                }
                stream.synchronize()?;
            } else {
                let fc2_w_dev = fc2_extra_w_dev.as_ref().ok_or_else(|| {
                    Sm75Error::Internal("missing ephemeral fc2 weight buffer".to_string())
                })?;
                lw.mlp_fc1
                    .dequantize_f16_into(weight_stage.as_mut_u16(fc1_elems))?;
                unsafe {
                    ctx.runtime.memcpy_h2d_async(
                        weight_dev.buf.raw_mut_ptr(),
                        weight_stage.as_bytes(fc1_elems),
                        &stream,
                    )?;
                }
                stream.synchronize()?;

                lw.mlp_fc2
                    .dequantize_f16_into(weight_stage.as_mut_u16(fc2_elems))?;
                unsafe {
                    ctx.runtime.memcpy_h2d_async(
                        fc2_w_dev.buf.raw_mut_ptr(),
                        weight_stage.as_bytes(fc2_elems),
                        &stream,
                    )?;
                    let mut start = 0usize;
                    while start < n {
                        let chunk = (n - start).min(MUSE_MLP_CHUNK_PATCHES);
                        let rows_ptr = (hidden_dev.buf.raw_mut_ptr() as *mut u8)
                            .add(start * width * 2) as *mut c_void;
                        aot.vit_layernorm_fp16(
                            rows_ptr as *const c_void,
                            ln_w_dev.buf.as_ptr(),
                            ln_b_dev.buf.as_ptr(),
                            norm_dev.buf.raw_mut_ptr(),
                            chunk as i64,
                            width as i32,
                            cfg.layer_norm_eps,
                            raw_stream,
                        )?;
                        cublas.gemm_f16_row_major_nt(
                            chunk as i32,
                            inter as i32,
                            width as i32,
                            1.0,
                            norm_dev.buf.as_ptr(),
                            weight_dev.buf.as_ptr(),
                            0.0,
                            mid_dev.buf.raw_mut_ptr(),
                        )?;
                        aot.vit_bias_act_fp16(
                            mid_dev.buf.raw_mut_ptr(),
                            fc1_b_ptr,
                            chunk as i64,
                            inter as i32,
                            VIT_ACT_GELU_EXACT,
                            raw_stream,
                        )?;
                        if has_fc2_b {
                            aot.vit_bias_act_fp16(
                                rows_ptr,
                                bias2_dev.buf.as_ptr(),
                                chunk as i64,
                                width as i32,
                                VIT_ACT_IDENTITY,
                                raw_stream,
                            )?;
                        }
                        cublas.gemm_f16_row_major_nt(
                            chunk as i32,
                            width as i32,
                            inter as i32,
                            1.0,
                            mid_dev.buf.as_ptr(),
                            fc2_w_dev.buf.as_ptr(),
                            1.0,
                            rows_ptr,
                        )?;
                        start += chunk;
                    }
                }
                stream.synchronize()?;
            }
        }

        let mut post_f16 = vec![0u16; n * width];
        write_f32_to_f16_slice(&w.ln_post_weight, &mut ln_w_stage);
        write_f32_to_f16_slice(&w.ln_post_bias, &mut ln_b_stage);
        {
            let hidden_ptr = hidden_dev.buf.raw_mut_ptr();
            unsafe {
                ctx.runtime.memcpy_h2d_async(
                    ln_w_dev.buf.raw_mut_ptr(),
                    u16_as_bytes(&ln_w_stage),
                    &stream,
                )?;
                ctx.runtime.memcpy_h2d_async(
                    ln_b_dev.buf.raw_mut_ptr(),
                    u16_as_bytes(&ln_b_stage),
                    &stream,
                )?;
                aot.vit_layernorm_fp16(
                    hidden_ptr as *const c_void,
                    ln_w_dev.buf.as_ptr(),
                    ln_b_dev.buf.as_ptr(),
                    hidden_ptr,
                    n as i64,
                    width as i32,
                    cfg.layer_norm_eps,
                    raw_stream,
                )?;
                ctx.runtime.memcpy_d2h_async(
                    u16_as_mut_bytes(&mut post_f16),
                    hidden_ptr as *const c_void,
                    &stream,
                )?;
            }
            stream.synchronize()?;
        }
        drop(fc2_extra_w_dev);
        drop(mid_dev);
        drop(attn_buf_dev);
        drop(norm_dev);
        drop(hidden_dev);
        drop(bias2_dev);
        drop(bias_dev);
        drop(ln_b_dev);
        drop(ln_w_dev);

        let post_f32: Vec<f32> = post_f16.into_iter().map(f16_to_f32).collect();
        let merged_f32 = fold_2x2_channel_first_f32(&post_f32, &layout.order, h, gw, width)?;
        let mut merged_f16 = vec![0u16; num_tokens * merged_dim];
        write_f32_to_f16_slice(&merged_f32, &mut merged_f16);

        let merged_dev = alloc_raw(num_tokens * merged_dim * 2)?;
        let first_dev = alloc_raw(num_tokens * ah * 2)?;
        let a1_elems = ah * merged_dim;
        w.adapter_fc1
            .to_f16_into(weight_stage.as_mut_u16(a1_elems))?;
        unsafe {
            ctx.runtime.memcpy_h2d_async(
                merged_dev.buf.raw_mut_ptr(),
                u16_as_bytes(&merged_f16),
                &stream,
            )?;
            ctx.runtime.memcpy_h2d_async(
                weight_dev.buf.raw_mut_ptr(),
                weight_stage.as_bytes(a1_elems),
                &stream,
            )?;
            cublas.gemm_f16_row_major_nt(
                num_tokens as i32,
                ah as i32,
                merged_dim as i32,
                1.0,
                merged_dev.buf.as_ptr(),
                weight_dev.buf.as_ptr(),
                0.0,
                first_dev.buf.raw_mut_ptr(),
            )?;
            aot.vit_bias_act_fp16(
                first_dev.buf.raw_mut_ptr(),
                std::ptr::null(),
                num_tokens as i64,
                ah as i32,
                VIT_ACT_GELU_EXACT,
                raw_stream,
            )?;
        }
        stream.synchronize()?;
        drop(merged_dev);

        let second_dev = alloc_raw(num_tokens * ah * 2)?;
        let a2_elems = ah * ah;
        w.adapter_fc2
            .to_f16_into(weight_stage.as_mut_u16(a2_elems))?;
        unsafe {
            ctx.runtime.memcpy_h2d_async(
                weight_dev.buf.raw_mut_ptr(),
                weight_stage.as_bytes(a2_elems),
                &stream,
            )?;
            cublas.gemm_f16_row_major_nt(
                num_tokens as i32,
                ah as i32,
                ah as i32,
                1.0,
                first_dev.buf.as_ptr(),
                weight_dev.buf.as_ptr(),
                0.0,
                second_dev.buf.raw_mut_ptr(),
            )?;
            aot.vit_bias_act_fp16(
                second_dev.buf.raw_mut_ptr(),
                std::ptr::null(),
                num_tokens as i64,
                ah as i32,
                VIT_ACT_GELU_EXACT,
                raw_stream,
            )?;
        }
        stream.synchronize()?;
        drop(first_dev);

        let mut out_f16 = vec![0u16; num_tokens * out_h];
        let out_dev = alloc_raw(num_tokens * out_h * 2)?;
        let proj_elems = out_h * ah;
        w.vision_projection
            .to_f16_into(weight_stage.as_mut_u16(proj_elems))?;
        unsafe {
            ctx.runtime.memcpy_h2d_async(
                weight_dev.buf.raw_mut_ptr(),
                weight_stage.as_bytes(proj_elems),
                &stream,
            )?;
            cublas.gemm_f16_row_major_nt(
                num_tokens as i32,
                out_h as i32,
                ah as i32,
                1.0,
                second_dev.buf.as_ptr(),
                weight_dev.buf.as_ptr(),
                0.0,
                out_dev.buf.raw_mut_ptr(),
            )?;
            ctx.runtime.memcpy_d2h_async(
                u16_as_mut_bytes(&mut out_f16),
                out_dev.buf.as_ptr(),
                &stream,
            )?;
        }
        stream.synchronize()?;
        Ok(out_f16)
    }

    /// Encode one frame using already-resident GPU FP16 weights (active only in `Resident` mode).
    fn encode_frame_resident_gpu(
        &self,
        frame: &PreprocessedImage,
        w: &MuseVisionHostWeights,
        ctx: &MuseGpuContext,
        rw: &MuseResidentGpuWeights,
        aot: &Sm75AotLibrary,
    ) -> Result<Vec<u16>> {
        ctx.runtime.set_device(ctx.device_id)?;
        let stream = ctx.runtime.create_stream()?;
        let cublas = ctx.runtime.create_cublas()?;
        cublas.set_stream(&stream)?;
        let raw_stream: Sm75Stream = stream.raw().cast();

        let cfg = &self.config;
        let h = frame.grid_thw[1] as usize;
        let gw = frame.grid_thw[2] as usize;
        let n = h * gw;
        let width = cfg.hidden_size;
        let inter = cfg.intermediate_size;
        let pw = cfg.patch_width();
        let heads = cfg.num_heads;
        let head_dim = cfg.head_dim();
        let side = cfg.pos_emb_height;

        let layout = build_muse_window_layout(h, gw, side)?;
        let mut packed_patches_f16 = vec![0u16; n * pw];
        for raster_idx in 0..n {
            let dst = layout.order[raster_idx] * pw;
            let src = raster_idx * pw;
            for j in 0..pw {
                packed_patches_f16[dst + j] = f32_to_f16_clamped(frame.patches_f32[src + j]);
            }
        }
        let positions_f16 = f32_slice_to_f16(&build_muse_ij_pos_embeds(
            &w.pos_table,
            side,
            width,
            h,
            gw,
            &layout,
        )?);

        let mut patches_dev = ctx.runtime.alloc_device(n * pw * 2)?;
        patches_dev.copy_from_host(u16_as_bytes(&packed_patches_f16))?;
        let mut hidden_dev = ctx.runtime.alloc_device(n * width * 2)?;
        hidden_dev.copy_from_host(u16_as_bytes(&positions_f16))?;
        let norm_dev = ctx.runtime.alloc_device(n * width * 2)?;
        let attn_buf_dev = ctx.runtime.alloc_device(n * width * 2)?;
        let mut mid_dev = ctx
            .runtime
            .alloc_device(n.min(MUSE_MLP_CHUNK_PATCHES) * inter * 2)?;

        let hidden_ptr = hidden_dev.raw_mut_ptr();
        unsafe {
            cublas.gemm_f16_row_major_nt(
                n as i32,
                width as i32,
                pw as i32,
                1.0,
                patches_dev.as_ptr(),
                rw.patch_embed.as_ptr(),
                1.0,
                hidden_ptr,
            )?;
            aot.vit_layernorm_fp16(
                hidden_ptr as *const c_void,
                rw.ln_pre_weight.as_ptr(),
                rw.ln_pre_bias.as_ptr(),
                hidden_ptr,
                n as i64,
                width as i32,
                cfg.layer_norm_eps,
                raw_stream,
            )?;
        }
        drop(patches_dev);

        let mut q_f16 = vec![0u16; n * width];
        let mut k_f16 = vec![0u16; n * width];
        let mut v_f16 = vec![0u16; n * width];
        let mut q_host = vec![0.0f32; n * width];
        let mut k_host = vec![0.0f32; n * width];
        let mut v_host = vec![0.0f32; n * width];

        for (layer_idx, lw) in rw.layers.iter().enumerate() {
            unsafe {
                aot.vit_layernorm_fp16(
                    hidden_dev.as_ptr(),
                    lw.norm1_weight.as_ptr(),
                    lw.norm1_bias.as_ptr(),
                    norm_dev.raw_mut_ptr(),
                    n as i64,
                    width as i32,
                    cfg.layer_norm_eps,
                    raw_stream,
                )?;
                for (proj_w, proj_b, host_dst) in [
                    (&lw.q_proj, lw.q_bias.as_ref(), &mut q_f16),
                    (&lw.k_proj, lw.k_bias.as_ref(), &mut k_f16),
                    (&lw.v_proj, lw.v_bias.as_ref(), &mut v_f16),
                ] {
                    cublas.gemm_f16_row_major_nt(
                        n as i32,
                        width as i32,
                        width as i32,
                        1.0,
                        norm_dev.as_ptr(),
                        proj_w.as_ptr(),
                        0.0,
                        attn_buf_dev.raw_mut_ptr(),
                    )?;
                    if let Some(b) = proj_b {
                        aot.vit_bias_act_fp16(
                            attn_buf_dev.raw_mut_ptr(),
                            b.as_ptr(),
                            n as i64,
                            width as i32,
                            VIT_ACT_IDENTITY,
                            raw_stream,
                        )?;
                    }
                    stream.synchronize()?;
                    attn_buf_dev.copy_to_host(u16_as_mut_bytes(host_dst))?;
                }
            }
            for i in 0..(n * width) {
                q_host[i] = f16_to_f32(q_f16[i]);
                k_host[i] = f16_to_f32(k_f16[i]);
                v_host[i] = f16_to_f32(v_f16[i]);
            }
            let is_window = cfg.layer_is_window[layer_idx] && layout.windows.len() > 1;
            let attn_out_f32 = if !is_window {
                muse_bidirectional_attention_qkv_f32(
                    &q_host,
                    &k_host,
                    &v_host,
                    &layout.xs,
                    &layout.ys,
                    heads,
                    head_dim,
                    cfg.rope_theta,
                )?
            } else {
                let mut combined = vec![0.0f32; n * width];
                for win in &layout.windows {
                    let s = win.start * width;
                    let e = (win.start + win.length) * width;
                    let part = muse_bidirectional_attention_qkv_f32(
                        &q_host[s..e],
                        &k_host[s..e],
                        &v_host[s..e],
                        &layout.xs[win.start..win.start + win.length],
                        &layout.ys[win.start..win.start + win.length],
                        heads,
                        head_dim,
                        cfg.rope_theta,
                    )?;
                    combined[s..e].copy_from_slice(&part);
                }
                combined
            };
            let mut attn_out_dev = ctx.runtime.alloc_device(n * width * 2)?;
            attn_out_dev.copy_from_host(u16_as_bytes(&f32_slice_to_f16(&attn_out_f32)))?;
            unsafe {
                if let Some(ref b) = lw.o_bias {
                    aot.vit_bias_act_fp16(
                        hidden_dev.as_mut_ptr(),
                        b.as_ptr(),
                        n as i64,
                        width as i32,
                        VIT_ACT_IDENTITY,
                        raw_stream,
                    )?;
                }
                cublas.gemm_f16_row_major_nt(
                    n as i32,
                    width as i32,
                    width as i32,
                    1.0,
                    attn_out_dev.as_ptr(),
                    lw.o_proj.as_ptr(),
                    1.0,
                    hidden_dev.as_mut_ptr(),
                )?;
                let mut start = 0usize;
                while start < n {
                    let chunk = (n - start).min(MUSE_MLP_CHUNK_PATCHES);
                    let rows_ptr = (hidden_dev.as_mut_ptr() as *mut u8)
                        .add(start * width * 2) as *mut c_void;
                    aot.vit_layernorm_fp16(
                        rows_ptr as *const c_void,
                        lw.norm2_weight.as_ptr(),
                        lw.norm2_bias.as_ptr(),
                        norm_dev.raw_mut_ptr(),
                        chunk as i64,
                        width as i32,
                        cfg.layer_norm_eps,
                        raw_stream,
                    )?;
                    cublas.gemm_f16_row_major_nt(
                        chunk as i32,
                        inter as i32,
                        width as i32,
                        1.0,
                        norm_dev.as_ptr(),
                        lw.mlp_fc1.as_ptr(),
                        0.0,
                        mid_dev.as_mut_ptr(),
                    )?;
                    aot.vit_bias_act_fp16(
                        mid_dev.as_mut_ptr(),
                        lw.mlp_fc1_bias
                            .as_ref()
                            .map_or(std::ptr::null(), |b| b.as_ptr()),
                        chunk as i64,
                        inter as i32,
                        VIT_ACT_GELU_EXACT,
                        raw_stream,
                    )?;
                    if let Some(ref b) = lw.mlp_fc2_bias {
                        aot.vit_bias_act_fp16(
                            rows_ptr,
                            b.as_ptr(),
                            chunk as i64,
                            width as i32,
                            VIT_ACT_IDENTITY,
                            raw_stream,
                        )?;
                    }
                    cublas.gemm_f16_row_major_nt(
                        chunk as i32,
                        width as i32,
                        inter as i32,
                        1.0,
                        mid_dev.as_ptr(),
                        lw.mlp_fc2.as_ptr(),
                        1.0,
                        rows_ptr,
                    )?;
                    start += chunk;
                }
            }
            stream.synchronize()?;
        }

        let mut post_f16 = vec![0u16; n * width];
        let hidden_ptr = hidden_dev.raw_mut_ptr();
        unsafe {
            aot.vit_layernorm_fp16(
                hidden_ptr as *const c_void,
                rw.ln_post_weight.as_ptr(),
                rw.ln_post_bias.as_ptr(),
                hidden_ptr,
                n as i64,
                width as i32,
                cfg.layer_norm_eps,
                raw_stream,
            )?;
        }
        stream.synchronize()?;
        hidden_dev.copy_to_host(u16_as_mut_bytes(&mut post_f16))?;
        drop(mid_dev);
        drop(attn_buf_dev);
        drop(norm_dev);
        drop(hidden_dev);

        let post_f32: Vec<f32> = post_f16.into_iter().map(f16_to_f32).collect();
        let merged_f32 = fold_2x2_channel_first_f32(&post_f32, &layout.order, h, gw, width)?;
        let num_tokens = n / 4;
        let merged_dim = cfg.merged_dim();
        let ah = cfg.adapter_hidden_size;
        let out_h = cfg.out_hidden_size;

        let mut merged_dev = ctx.runtime.alloc_device(num_tokens * merged_dim * 2)?;
        merged_dev.copy_from_host(u16_as_bytes(&f32_slice_to_f16(&merged_f32)))?;
        let mut first_dev = ctx.runtime.alloc_device(num_tokens * ah * 2)?;
        let mut second_dev = ctx.runtime.alloc_device(num_tokens * ah * 2)?;
        let mut out_dev = ctx.runtime.alloc_device(num_tokens * out_h * 2)?;
        unsafe {
            cublas.gemm_f16_row_major_nt(
                num_tokens as i32,
                ah as i32,
                merged_dim as i32,
                1.0,
                merged_dev.as_ptr(),
                rw.adapter_fc1.as_ptr(),
                0.0,
                first_dev.as_mut_ptr(),
            )?;
            aot.vit_bias_act_fp16(
                first_dev.as_mut_ptr(),
                std::ptr::null(),
                num_tokens as i64,
                ah as i32,
                VIT_ACT_GELU_EXACT,
                raw_stream,
            )?;
            cublas.gemm_f16_row_major_nt(
                num_tokens as i32,
                ah as i32,
                ah as i32,
                1.0,
                first_dev.as_ptr(),
                rw.adapter_fc2.as_ptr(),
                0.0,
                second_dev.as_mut_ptr(),
            )?;
            aot.vit_bias_act_fp16(
                second_dev.as_mut_ptr(),
                std::ptr::null(),
                num_tokens as i64,
                ah as i32,
                VIT_ACT_GELU_EXACT,
                raw_stream,
            )?;
            cublas.gemm_f16_row_major_nt(
                num_tokens as i32,
                out_h as i32,
                ah as i32,
                1.0,
                second_dev.as_ptr(),
                rw.vision_projection.as_ptr(),
                0.0,
                out_dev.as_mut_ptr(),
            )?;
        }
        stream.synchronize()?;
        let mut out_f16 = vec![0u16; num_tokens * out_h];
        out_dev.copy_to_host(u16_as_mut_bytes(&mut out_f16))?;
        Ok(out_f16)
    }

    /// Lightweight deterministic CPU mock output when no checkpoint weights are attached.
    fn encode_frame_mock(&self, frame: &PreprocessedImage) -> Vec<u16> {
        let num_tokens = frame.num_merged_tokens as usize;
        let out_h = self.config.out_hidden_size;
        let pw = frame.patch_dim;
        let gh = frame.grid_thw[1] as usize;
        let gw = frame.grid_thw[2] as usize;
        let mut out = Vec::with_capacity(num_tokens * out_h);
        for tok in 0..num_tokens {
            let br = (tok / (gw / 2)) * 2;
            let bc = (tok % (gw / 2)) * 2;
            let mut mean_val = 0.0f32;
            for dr in 0..2 {
                for dc in 0..2 {
                    let p_idx = (br + dr) * gw + (bc + dc);
                    let patch = &frame.patches_f32[p_idx * pw..(p_idx + 1) * pw];
                    mean_val += patch.iter().copied().sum::<f32>();
                }
            }
            mean_val /= (4 * pw).max(1) as f32;
            let seed = (frame.content_hash[tok % 32] as f32) / 255.0 - 0.5;
            for o in 0..out_h {
                let phase = ((tok * 13 + o * 7) % 64) as f32 * 0.1;
                let v = (mean_val + seed * 0.25) * phase.cos() + 0.05 * phase.sin();
                out.push(f32_to_f16_clamped(v));
            }
        }
        let _ = gh;
        out
    }
    fn encode_single_frame(
        &self,
        frame: &PreprocessedImage,
        last_free_bytes: &mut usize,
        max_required_bytes: &mut usize,
    ) -> Result<(Vec<u16>, &'static str)> {
        let Some(weights) = self.host_weights.as_ref() else {
            return Ok((self.encode_frame_mock(frame), "mock"));
        };
        let (frame_out, frame_path) = match (self.mode, self.gpu_ctx.as_ref()) {
            (MuseVisionMode::Resident, Some(ctx))
                if ctx.runtime.backend() == CudaBackend::RealCuda =>
            {
                match (ctx.resident_weights.as_ref(), ctx.aot.as_deref()) {
                    (Some(rw), Some(aot)) => (
                        self.encode_frame_resident_gpu(frame, weights, ctx, rw, aot)?,
                        "resident_gpu",
                    ),
                    (rw_opt, aot_opt) => {
                        tracing::warn!(
                            mode = self.mode.as_str(),
                            has_resident_weights = rw_opt.is_some(),
                            has_aot = aot_opt.is_some(),
                            num_patches = frame.num_patches(),
                            "resident Muse ViT missing GPU weights or AOT library; falling back to CPU"
                        );
                        (self.encode_frame_cpu(frame, weights)?, "cpu_fallback")
                    }
                }
            }
            (MuseVisionMode::Ephemeral, Some(ctx))
                if ctx.runtime.backend() == CudaBackend::RealCuda =>
            {
                let required_bytes =
                    estimate_muse_ephemeral_vram_bytes(&self.config, frame.num_patches());
                *max_required_bytes = (*max_required_bytes).max(required_bytes);
                let free_bytes = match ctx.runtime.mem_get_info(ctx.device_id) {
                    Ok((free, _)) => free,
                    Err(err) => {
                        tracing::warn!(
                            device_id = ctx.device_id,
                            error = %err,
                            "ephemeral Muse ViT mem_get_info failed; falling back to CPU"
                        );
                        0
                    }
                };
                *last_free_bytes = free_bytes;
                if free_bytes >= required_bytes {
                    if let Some(aot) = ctx.aot.as_deref() {
                        match self.encode_frame_ephemeral_gpu(frame, weights, ctx, aot) {
                            Ok(out) => (out, "ephemeral_gpu"),
                            Err(err) if is_cuda_oom(&err) => {
                                tracing::warn!(
                                    device_id = ctx.device_id,
                                    free_mib = free_bytes / (1024 * 1024),
                                    required_mib = required_bytes.div_ceil(1024 * 1024),
                                    num_patches = frame.num_patches(),
                                    error = %err,
                                    "ephemeral Muse ViT hit CUDA OOM; falling back to CPU"
                                );
                                (self.encode_frame_cpu(frame, weights)?, "cpu_fallback")
                            }
                            Err(err) => return Err(err),
                        }
                    } else {
                        tracing::warn!(
                            device_id = ctx.device_id,
                            num_patches = frame.num_patches(),
                            "ephemeral Muse ViT missing SM75 AOT library; falling back to CPU"
                        );
                        (self.encode_frame_cpu(frame, weights)?, "cpu_fallback")
                    }
                } else {
                    tracing::warn!(
                        device_id = ctx.device_id,
                        free_mib = free_bytes / (1024 * 1024),
                        required_mib = required_bytes.div_ceil(1024 * 1024),
                        num_patches = frame.num_patches(),
                        "ephemeral Muse ViT free VRAM below dynamic required budget; falling back to CPU"
                    );
                    (self.encode_frame_cpu(frame, weights)?, "cpu_fallback")
                }
            }
            _ => (self.encode_frame_cpu(frame, weights)?, "cpu_fallback"),
        };
        Ok((frame_out, frame_path))
    }

    pub(super) fn encode_images_uncached(&self, images: &[DecodedImage]) -> Result<VisionBatch> {
        if !self.mode.is_enabled() {
            return Err(Sm75Error::Vision(
                "MuseVisionTransformer is disabled (SM75_VISION=0)".to_string(),
            ));
        }
        validate_image_count(images.len(), self.max_images_per_prompt)?;
        if images.is_empty() {
            return Ok(VisionBatch::default());
        }
        let num_images = images.len();
        let mut grid_thw = Vec::with_capacity(num_images);
        let mut tokens_per_image = Vec::with_capacity(num_images);
        let mut mm_block_hashes = Vec::with_capacity(num_images);
        let mut patch_embeds_f16 = Vec::new();
        let mut total_tokens = 0usize;
        let mut total_patches = 0usize;

        let t0 = std::time::Instant::now();
        let mut exec_path: Option<&'static str> = None;
        let mut last_free_bytes: usize = 0;
        let mut max_required_bytes: usize = 0;

        for (idx, img) in images.iter().enumerate() {
            let frame = preprocess_muse_image(img, self.config.max_image_tokens)
                .map_err(|e| Sm75Error::Vision(format!("muse preprocess image[{idx}]: {e}")))?;
            total_patches += frame.num_patches();
            total_tokens += frame.num_merged_tokens as usize;
            grid_thw.push(frame.grid_thw);
            tokens_per_image.push(frame.num_merged_tokens);
            mm_block_hashes.push(frame.content_hash);
            let (frame_out, frame_path) =
                self.encode_single_frame(&frame, &mut last_free_bytes, &mut max_required_bytes)?;
            // Drop each preprocessed frame immediately for O(1) host-RAM residency across 64+ images.
            drop(frame);
            exec_path = match exec_path {
                Some("cpu_fallback") => Some("cpu_fallback"),
                _ => Some(frame_path),
            };
            patch_embeds_f16.extend_from_slice(&frame_out);
        }

        let exec_path = exec_path.unwrap_or(if self.host_weights.is_some() {
            "cpu_fallback"
        } else {
            "mock"
        });

        let mrope_pos_ids =
            build_vision_only_mrope_3d_positions(&grid_thw, self.config.merge_size as u32)?;
        let active_ephemeral_bytes = self.ephemeral_active_gpu_bytes();
        let peak_ephemeral_mib = self.ephemeral_peak_gpu_bytes() / (1024 * 1024);
        let free_mib = last_free_bytes / (1024 * 1024);
        let required_mib = max_required_bytes.div_ceil(1024 * 1024);
        let elapsed_ms = t0.elapsed().as_millis() as u64;
        tracing::info!(
            mode = self.mode.as_str(),
            path = exec_path,
            num_images,
            total_patches,
            total_tokens,
            free_mib,
            required_mib,
            peak_ephemeral_mib,
            active_ephemeral_bytes,
            elapsed_ms,
            "muse vision encode complete"
        );
        Ok(VisionBatch {
            num_images: num_images as u32,
            tokens_per_image,
            grid_thw,
            patch_embeds_f16,
            deepstack_embeds: Vec::new(),
            mrope_pos_ids,
            mrope_position_delta: 0,
            mm_block_hashes,
        })
    }

    /// Encode images through a content-hashed `VisionEmbedCache` using a Muse-specific
    /// `(image_sha256, muse_geom_digest, muse_model_tag)` key so Qwen4 and Muse never collide.
    ///
    /// On cache hit: returns cached FP16 embeddings immediately with zero preprocessing, zero GPU
    /// upload, and zero ViT execution. On cache miss: runs the existing ephemeral/resident/CPU
    /// ViT-G/14 path and stores each encoded image into `cache`.
    pub fn encode_images_with_cache(
        &self,
        images: &[DecodedImage],
        cache: &VisionEmbedCache,
    ) -> Result<VisionBatch> {
        if !self.mode.is_enabled() {
            return Err(Sm75Error::Vision(
                "MuseVisionTransformer is disabled (SM75_VISION=0)".to_string(),
            ));
        }
        validate_image_count(images.len(), self.max_images_per_prompt)?;
        if images.is_empty() {
            return Ok(VisionBatch::default());
        }
        if !cache.is_enabled() {
            return self.encode_images_uncached(images);
        }

        let t0 = std::time::Instant::now();
        let geom_digest = compute_muse_geom_digest(&self.config);
        let model_tag = self.model_tag();
        let out_h = self.config.out_hidden_size;

        let mut slots: Vec<Arc<CachedVisionOutput>> = Vec::with_capacity(images.len());
        let mut mm_block_hashes: Vec<[u8; 32]> = Vec::with_capacity(images.len());
        let mut batch_misses: HashMap<[u8; 32], Arc<CachedVisionOutput>> = HashMap::new();
        let mut total_tokens = 0usize;
        let mut total_patches = 0usize;
        let mut cache_hits = 0usize;
        let mut cache_misses = 0usize;
        let mut exec_path: Option<&'static str> = None;
        let mut last_free_bytes: usize = 0;
        let mut max_required_bytes: usize = 0;

        for (idx, img) in images.iter().enumerate() {
            let content_hash = compute_decoded_image_hash(img)
                .map_err(|e| Sm75Error::Vision(format!("muse image[{idx}] hash: {e}")))?;
            let key = VisionEmbedKey::new(content_hash, geom_digest, model_tag.clone());
            if let Some(hit) = cache.get(&key) {
                if hit.patch_embeds_f16.len() == (hit.num_merged_tokens as usize) * out_h
                    && hit.deepstack_embeds.is_empty()
                {
                    total_tokens += hit.num_merged_tokens as usize;
                    cache_hits += 1;
                    slots.push(hit);
                    mm_block_hashes.push(content_hash);
                    continue;
                }
            }
            if let Some(dup) = batch_misses.get(&content_hash) {
                total_tokens += dup.num_merged_tokens as usize;
                cache_hits += 1;
                slots.push(Arc::clone(dup));
                mm_block_hashes.push(content_hash);
                continue;
            }
            let frame = preprocess_muse_image(img, self.config.max_image_tokens)
                .map_err(|e| Sm75Error::Vision(format!("muse preprocess image[{idx}]: {e}")))?;
            total_patches += frame.num_patches();
            let (frame_out, frame_path) =
                self.encode_single_frame(&frame, &mut last_free_bytes, &mut max_required_bytes)?;
            exec_path = match exec_path {
                Some("cpu_fallback") => Some("cpu_fallback"),
                _ => Some(frame_path),
            };
            let entry = Arc::new(CachedVisionOutput::new(
                frame_out,
                frame.grid_thw,
                frame.num_merged_tokens,
            ));
            let _ = cache.insert_arc(key, Arc::clone(&entry));
            total_tokens += entry.num_merged_tokens as usize;
            cache_misses += 1;
            batch_misses.insert(content_hash, Arc::clone(&entry));
            slots.push(entry);
            mm_block_hashes.push(content_hash);
        }

        let mut grid_thw = Vec::with_capacity(images.len());
        let mut tokens_per_image = Vec::with_capacity(images.len());
        let mut patch_embeds_f16 = Vec::with_capacity(total_tokens * out_h);
        for entry in &slots {
            grid_thw.push(entry.grid_thw);
            tokens_per_image.push(entry.num_merged_tokens);
            patch_embeds_f16.extend_from_slice(&entry.patch_embeds_f16);
        }
        let mrope_pos_ids =
            build_vision_only_mrope_3d_positions(&grid_thw, self.config.merge_size as u32)?;

        let path_label = match (cache_hits, cache_misses, exec_path) {
            (_, 0, _) => "cache_hit",
            (0, _, Some(p)) => p,
            (_, _, Some(_)) => "cache_partial",
            _ => "mock",
        };
        tracing::info!(
            mode = self.mode.as_str(),
            path = path_label,
            num_images = images.len(),
            cache_hits,
            cache_misses,
            total_patches,
            total_tokens,
            free_mib = last_free_bytes / (1024 * 1024),
            required_mib = max_required_bytes.div_ceil(1024 * 1024),
            peak_ephemeral_mib = self.ephemeral_peak_gpu_bytes() / (1024 * 1024),
            active_ephemeral_bytes = self.ephemeral_active_gpu_bytes(),
            elapsed_ms = t0.elapsed().as_millis() as u64,
            "muse vision encode complete"
        );
        Ok(VisionBatch {
            num_images: images.len() as u32,
            tokens_per_image,
            grid_thw,
            patch_embeds_f16,
            deepstack_embeds: Vec::new(),
            mrope_pos_ids,
            mrope_position_delta: 0,
            mm_block_hashes,
        })
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn run_ephemeral_mxfp8_proj_reuse(
    runtime: &Arc<CudaRuntime>,
    cublas: &CublasHandle,
    aot: &Sm75AotLibrary,
    stream: &CudaStream,
    raw_stream: Sm75Stream,
    norm_ptr: *const c_void,
    n: usize,
    weight: &MuseMxfp8Weight,
    weight_dev: &DeviceBuffer,
    bias_dev: &DeviceBuffer,
    out_buf: &DeviceBuffer,
    weight_stage: &mut EphemeralHostStage,
    bias_stage: &mut [u16],
    host_dst: &mut [u16],
) -> Result<()> {
    let w_elems = weight.n * weight.k;
    weight.dequantize_f16_into(weight_stage.as_mut_u16(w_elems))?;
    let out_mut_ptr = out_buf.raw_mut_ptr();
    unsafe {
        runtime.memcpy_h2d_async(
            weight_dev.raw_mut_ptr(),
            weight_stage.as_bytes(w_elems),
            stream,
        )?;
        cublas.gemm_f16_row_major_nt(
            n as i32,
            weight.n as i32,
            weight.k as i32,
            1.0,
            norm_ptr,
            weight_dev.as_ptr(),
            0.0,
            out_mut_ptr,
        )?;
        if let Some(b) = weight.bias.as_deref() {
            write_f32_to_f16_slice(b, &mut bias_stage[..weight.n]);
            runtime.memcpy_h2d_async(
                bias_dev.raw_mut_ptr(),
                u16_as_bytes(&bias_stage[..weight.n]),
                stream,
            )?;
            aot.vit_bias_act_fp16(
                out_mut_ptr,
                bias_dev.as_ptr(),
                n as i64,
                weight.n as i32,
                VIT_ACT_IDENTITY,
                raw_stream,
            )?;
        }
        runtime.memcpy_d2h_async(
            u16_as_mut_bytes(host_dst),
            out_mut_ptr as *const c_void,
            stream,
        )?;
    }
    stream.synchronize()?;
    Ok(())
}
