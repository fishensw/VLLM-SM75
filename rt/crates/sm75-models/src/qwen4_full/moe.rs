use super::*;

impl Qwen4FullGpuRunner {
    /// Execute one layer's compact local-only EP MoE + shared expert (`d_block_in_ptr -> d_local_mlp_out_ptr`).
    /// Shared verbatim between Decode/CUDA Graph, single-batch Prefill, and 2-microbatch Ping-Pong.
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn run_layer_moe(
        &mut self,
        cublas: &CublasHandle,
        layer_idx: usize,
        view: &StepView,
        d_block_in_ptr: *const c_void,
        d_local_mlp_out_ptr: *mut c_void,
    ) -> Result<()> {
        let total_tokens = view.total_tokens;
        let humming_locks = self.humming_locks.raw_mut_ptr() as *mut i32;
        let prof_on = !view.in_cuda_graph && self.profiler.is_some();
        let allow_prefill_fast =
            !view.in_cuda_graph && view.has_prefill && is_prefill_fast_token_count(total_tokens);
        let deterministic_moe = env_deterministic_moe_enabled();
        let top_k = self.config.effective_moe_top_k() as usize;
        let alpha_max = if self.config.moe_norm_calibration {
            self.config.moe_alpha_max
        } else {
            0.0f32
        };
        let d_block_in = RawConstPtr(d_block_in_ptr);
        let d_local_mlp_out = RawMutPtr(d_local_mlp_out_ptr);
        // --- Wave 1 + P0-2: Compact Local-Only EP4 MoE (Zero Silent 2-Chunk Split at T=4096/5120!) ---
        let moe = &self.layers[layer_idx].moe;
        let num_local = self.moe_num_local_experts;
        let expert_start = self.moe_expert_start;
        let local_inter = self.moe_local_inter;
        let shared_inter = moe.shared_inter_local;

        // Dynamically fit as many tokens as possible in ONE MoE pass (zero artificial split!).
        let bm: usize = if total_tokens >= 128 && self.humming_prefill_bm64_ok {
            64
        } else {
            16
        };
        let moe_is_int8_fused_prefill = allow_prefill_fast
            && matches!(
                &moe.routed,
                MoeRoutedExperts::Int8Group128 {
                    w2_qweight: Some(_),
                    w2_scale: Some(_),
                    fallback_w2_fp16,
                    ..
                } if fallback_w2_fp16.is_empty() && (local_inter % INT8_GROUP_SIZE) == 0
            );

        // Contract C-403 / C-201.1 / C-106 3-Stage Fused MoE Prefill (`SM75_MOE_PREFILL_FUSED=1`,
        // default ON; `SM75_MOE_PREFILL_ACCUM=fp32` default exact FP32 accumulation!):
        // Pre-fills `local_mlp_ptr` with `sigmoid(shared_gate) * shared_out` then runs:
        // - `sm75_moe_nvfp4_prefill_2cta_fp32_sm75` (Contract C-403 2-CTA/SM lossless FP32_EXACT
        //   when `SM75_MOE_NVFP4_2CTA_FP32=auto` & `num_tokens in 64..=5120`, or `=1`), OR
        // - `sm75_moe_prefill_fused_sm75` (NVFP4 BM128), OR
        // - `sm75_moe_prefill_fused_int8_g128_sm75` (Int8Group128 when `w13_bs_humming == w2_bs_humming`).
        let moe_accum_mode = env_moe_prefill_accum_mode();
        let use_nvfp4_2cta = matches!(&moe.routed, MoeRoutedExperts::Nvfp4 { .. })
            && (QWEN4_HIDDEN_SIZE % 128) == 0
            && (local_inter % 128) == 0
            && num_local <= 256
            && top_k <= 32
            && should_use_moe_nvfp4_2cta_fp32(
                env_moe_nvfp4_2cta_mode(),
                self.aot.has_moe_nvfp4_prefill_2cta_fp32_sm75(),
                moe_accum_mode,
                total_tokens,
                top_k,
                256,
            );
        let can_try_fused_moe_nvfp4 = !deterministic_moe && allow_prefill_fast
            && !view.in_cuda_graph
            && env_moe_prefill_fused_enabled()
            && (use_nvfp4_2cta || self.aot.has_moe_prefill_fused_sm75())
            && matches!(&moe.routed, MoeRoutedExperts::Nvfp4 { .. });
        let can_try_fused_moe_int8 = !deterministic_moe && allow_prefill_fast
            && !view.in_cuda_graph
            && env_moe_prefill_fused_enabled()
            && self.aot.has_moe_prefill_fused_int8_g128_sm75()
            && (QWEN4_HIDDEN_SIZE % 128) == 0
            && (local_inter % 128) == 0
            && num_local <= 256
            && !moe.routed.has_fp16_fallback()
            && matches!(
                &moe.routed,
                MoeRoutedExperts::Int8Group128 {
                    w13_bs_humming,
                    w2_qweight: Some(_),
                    w2_scale: Some(_),
                    w2_bs_humming,
                    ..
                } if *w13_bs_humming == *w2_bs_humming
            );
        let can_try_fused_moe_prefill = can_try_fused_moe_nvfp4 || can_try_fused_moe_int8;
        let fused_ws_full = if can_try_fused_moe_nvfp4 {
            if use_nvfp4_2cta {
                sm75_moe_nvfp4_prefill_2cta_workspace_bytes(
                    total_tokens,
                    local_inter,
                    num_local,
                    top_k,
                )
            } else {
                sm75_moe_prefill_fused_workspace_bytes(total_tokens, local_inter, num_local, top_k)
            }
        } else if can_try_fused_moe_int8 {
            sm75_moe_prefill_fused_int8_g128_workspace_bytes(
                total_tokens,
                local_inter,
                num_local,
                top_k,
            )
        } else {
            usize::MAX
        };
        let avail_bytes_for_fused = self.arena.remaining_bytes().saturating_sub(16 * 1024 * 1024);
        let fused_overhead_full = total_tokens * (257 * 2 + top_k * 8)
            + (total_tokens * (3 * shared_inter + QWEN4_HIDDEN_SIZE) * 2).max(fused_ws_full);
        let use_fused_moe_prefill_full =
            can_try_fused_moe_prefill && fused_ws_full > 0 && fused_overhead_full <= avail_bytes_for_fused;

        if use_fused_moe_prefill_full {
            let fmark = self.arena.checkpoint();
            let ct = total_tokens;
            let ct_routes = ct * top_k;
            let mlp_in_ptr = d_block_in.as_ptr();
            let local_mlp_ptr = d_local_mlp_out.as_mut_ptr();

            let t_moe_r =
                prof_begin_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on)?;
            let d_r = self.arena.alloc(ct * 256 * 2)?;
            let d_sg = self.arena.alloc(ct * 2)?;
            let w_base = moe.router_and_shared_gate.as_ptr() as *const u8;
            linear_f16_nt(
                cublas,
                &self.aot,
                &self.stream,
                ct,
                256,
                QWEN4_HIDDEN_SIZE,
                mlp_in_ptr,
                w_base as *const c_void,
                d_r.as_mut_ptr(),
            )?;
            linear_f16_nt(
                cublas,
                &self.aot,
                &self.stream,
                ct,
                1,
                QWEN4_HIDDEN_SIZE,
                mlp_in_ptr,
                w_base.add(256 * QWEN4_HIDDEN_SIZE * 2) as *const c_void,
                d_sg.as_mut_ptr(),
            )?;
            let d_topk_weights = self.arena.alloc_typed::<f32>(ct_routes)?;
            let d_topk_ids = self.arena.alloc_typed::<i32>(ct_routes)?;
            let topk_args = Sm75TopkSoftmaxArgs {
                gating_output: d_r.as_ptr(),
                topk_weights: d_topk_weights.as_mut_ptr() as *mut f32,
                topk_ids: d_topk_ids.as_mut_ptr(),
                num_tokens: ct as i64,
                num_experts: 256,
                top_k: top_k as i32,
                k_train: 8,
                gate_dtype: Sm75DType::F16 as i32,
                id_dtype: Sm75DType::I32 as i32,
                alpha_max,
            };
            self.aot
                .topk_softmax_token_alpha(&topk_args, self.stream.raw())?;
            prof_end_opt(
                &mut self.profiler,
                &self.runtime,
                &self.stream,
                prof_on,
                t_moe_r,
                PROF_MOE_ROUTED,
            )?;

            // Pre-fill `local_mlp_ptr` with Shared Expert (`sigmoid(shared_gate) * shared_out`)
            // inside `sh_mark`, then release shared scratch BEFORE allocating `d_fused_ws`!
            let sh_mark = self.arena.checkpoint();
            let t_moe_s =
                prof_begin_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on)?;
            let d_shared_gu = self.arena.alloc(ct * (2 * shared_inter) * 2)?;
            let d_shared_act = self.arena.alloc(ct * shared_inter * 2)?;
            let d_shared_out = self.arena.alloc(ct * QWEN4_HIDDEN_SIZE * 2)?;

            let mut sh_w13_done = false;
            if let Some(w_sh13_f16) =
                self.dual_fp16_dense.get(&(layer_idx, FP8_DENSE_SH_W13))
            {
                cublas.gemm_f16_row_major_nt_on_stream(
                    ct as i32,
                    (2 * shared_inter) as i32,
                    QWEN4_HIDDEN_SIZE as i32,
                    1.0,
                    mlp_in_ptr,
                    w_sh13_f16.as_ptr(),
                    0.0,
                    d_shared_gu.as_mut_ptr(),
                    &self.stream,
                )?;
                sh_w13_done = true;
            } else if let Some(w_sh13_fp8) =
                self.native_fp8_dense.get(&(layer_idx, FP8_DENSE_SH_W13))
            {
                dispatch_native_fp8_prefill_gemm(
                    &self.aot,
                    cublas,
                    &self.stream,
                    &mut self.arena,
                    ct,
                    mlp_in_ptr,
                    w_sh13_fp8,
                    d_shared_gu.as_mut_ptr(),
                )?;
                sh_w13_done = true;
            } else if let DenseLinearWeight::Int8W8A8(flat) = &moe.shared_w13 {
                sh_w13_done = try_dispatch_qwen4_cublaslt_int8_prefill(
                    &self.aot,
                    cublas,
                    &self.stream,
                    &mut self.arena,
                    true,
                    ct,
                    2 * shared_inter,
                    QWEN4_HIDDEN_SIZE,
                    mlp_in_ptr,
                    flat,
                    d_shared_gu.as_mut_ptr(),
                )?;
            }
            if !sh_w13_done {
                dispatch_dense_linear_with_prefill(
                    &self.aot,
                    cublas,
                    &self.stream,
                    &mut self.arena,
                    &self.int8_act_scratch,
                    self.num_sms,
                    self.decode_w8a8,
                    humming_locks,
                    true,
                    ct,
                    2 * shared_inter,
                    QWEN4_HIDDEN_SIZE,
                    mlp_in_ptr,
                    &moe.shared_w13,
                    d_shared_gu.as_mut_ptr(),
                )?;
            }

            let mut sh_w2_done = false;
            if let Some(w_sh2_f16) = self.dual_fp16_dense.get(&(layer_idx, FP8_DENSE_SH_W2)) {
                self.aot.silu_and_mul_fp16(
                    d_shared_gu.as_ptr(),
                    d_shared_act.as_mut_ptr(),
                    ct as i64,
                    shared_inter as i32,
                    self.stream.raw(),
                )?;
                cublas.gemm_f16_row_major_nt_on_stream(
                    ct as i32,
                    QWEN4_HIDDEN_SIZE as i32,
                    shared_inter as i32,
                    1.0,
                    d_shared_act.as_ptr(),
                    w_sh2_f16.as_ptr(),
                    0.0,
                    d_shared_out.as_mut_ptr(),
                    &self.stream,
                )?;
                sh_w2_done = true;
            } else if let Some(w_sh2_fp8) =
                self.native_fp8_dense.get(&(layer_idx, FP8_DENSE_SH_W2))
            {
                self.aot.silu_and_mul_fp16(
                    d_shared_gu.as_ptr(),
                    d_shared_act.as_mut_ptr(),
                    ct as i64,
                    shared_inter as i32,
                    self.stream.raw(),
                )?;
                dispatch_native_fp8_prefill_gemm(
                    &self.aot,
                    cublas,
                    &self.stream,
                    &mut self.arena,
                    ct,
                    d_shared_act.as_ptr(),
                    w_sh2_fp8,
                    d_shared_out.as_mut_ptr(),
                )?;
                sh_w2_done = true;
            } else if let DenseLinearWeight::Int8W8A8(w2_flat) = &moe.shared_w2 {
                if w2_flat.cublaslt_per_ch.is_some()
                    && ct >= 32
                    && cublas.is_int8_tensor_core_available()
                    && self.aot.has_quantize_per_row_i8_fp16()
                    && self.aot.has_dequant_i32_per_row_col_to_fp16()
                {
                    self.aot.silu_and_mul_fp16(
                        d_shared_gu.as_ptr(),
                        d_shared_act.as_mut_ptr(),
                        ct as i64,
                        shared_inter as i32,
                        self.stream.raw(),
                    )?;
                    sh_w2_done = try_dispatch_qwen4_cublaslt_int8_prefill(
                        &self.aot,
                        cublas,
                        &self.stream,
                        &mut self.arena,
                        true,
                        ct,
                        QWEN4_HIDDEN_SIZE,
                        shared_inter,
                        d_shared_act.as_ptr(),
                        w2_flat,
                        d_shared_out.as_mut_ptr(),
                    )?;
                }
            }
            if !sh_w2_done {
                self.aot.silu_and_mul_fp16(
                    d_shared_gu.as_ptr(),
                    d_shared_act.as_mut_ptr(),
                    ct as i64,
                    shared_inter as i32,
                    self.stream.raw(),
                )?;
                dispatch_dense_linear_with_prefill(
                    &self.aot,
                    cublas,
                    &self.stream,
                    &mut self.arena,
                    &self.int8_act_scratch,
                    self.num_sms,
                    self.decode_w8a8,
                    humming_locks,
                    true,
                    ct,
                    QWEN4_HIDDEN_SIZE,
                    shared_inter,
                    d_shared_act.as_ptr(),
                    &moe.shared_w2,
                    d_shared_out.as_mut_ptr(),
                )?;
            }

            // Write `sigmoid(shared_gate) * shared_out` into `local_mlp_ptr` (`num_local_experts = 0`).
            self.aot.moe_scatter_add_shared_fp16(
                d_shared_out.as_ptr(),
                d_topk_ids.as_ptr() as *const i32,
                d_shared_out.as_ptr(),
                d_sg.as_ptr(),
                local_mlp_ptr,
                ct as i64,
                1,
                QWEN4_HIDDEN_SIZE as i32,
                0,
                0,
                self.stream.raw(),
            )?;
            prof_end_opt(
                &mut self.profiler,
                &self.runtime,
                &self.stream,
                prof_on,
                t_moe_s,
                PROF_MOE_SHARED,
            )?;
            self.arena.restore(sh_mark);

            let t_moe_r2 =
                prof_begin_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on)?;
            let d_fused_ws = self.arena.alloc(fused_ws_full)?;
            let fused_rc = match &moe.routed {
                MoeRoutedExperts::Nvfp4 {
                    w13_repacked,
                    w13_scale,
                    w13_scale2,
                    w2_repacked,
                    w2_scale,
                    w2_scale2,
                    ..
                } => {
                    if use_nvfp4_2cta {
                        self.aot.moe_nvfp4_prefill_2cta_fp32_sm75(
                            mlp_in_ptr,
                            d_topk_ids.as_ptr() as *const i32,
                            d_topk_weights.as_ptr() as *const f32,
                            w13_repacked.as_ptr(),
                            w13_scale.as_ptr(),
                            w13_scale2.as_ptr() as *const f32,
                            w2_repacked.as_ptr(),
                            w2_scale.as_ptr(),
                            w2_scale2.as_ptr() as *const f32,
                            local_mlp_ptr,
                            d_fused_ws.as_mut_ptr(),
                            fused_ws_full,
                            ct as i32,
                            QWEN4_HIDDEN_SIZE as i32,
                            local_inter as i32,
                            num_local as i32,
                            expert_start as i32,
                            top_k as i32,
                            SM75_MOE_PREFILL_DEFAULT_DOWN_BAND_NTILES,
                            self.stream.raw(),
                        )
                    } else {
                        self.aot.moe_prefill_fused_sm75(
                            mlp_in_ptr,
                            d_topk_ids.as_ptr() as *const i32,
                            d_topk_weights.as_ptr() as *const f32,
                            w13_repacked.as_ptr(),
                            w13_scale.as_ptr(),
                            w13_scale2.as_ptr() as *const f32,
                            w2_repacked.as_ptr(),
                            w2_scale.as_ptr(),
                            w2_scale2.as_ptr() as *const f32,
                            local_mlp_ptr,
                            d_fused_ws.as_mut_ptr(),
                            fused_ws_full,
                            ct as i32,
                            QWEN4_HIDDEN_SIZE as i32,
                            local_inter as i32,
                            num_local as i32,
                            expert_start as i32,
                            top_k as i32,
                            SM75_MOE_PREFILL_QUANT_NVFP4,
                            moe_accum_mode,
                            SM75_MOE_PREFILL_DEFAULT_DOWN_BAND_NTILES,
                            self.stream.raw(),
                        )
                    }
                }
                MoeRoutedExperts::Int8Group128 {
                    w13_qweight,
                    w13_scale,
                    w13_bs_humming,
                    w2_qweight: Some(w2_qweight),
                    w2_scale: Some(w2_scale),
                    w2_bs_humming,
                    ..
                } if *w13_bs_humming == *w2_bs_humming => {
                    let mut accum_mode = env_moe_prefill_accum_mode();
                    if !*w13_bs_humming {
                        accum_mode |= SM75_INT8_SCALE_RAW_LAYOUT_BIT;
                    }
                    self.aot.moe_prefill_fused_int8_g128_sm75(
                        mlp_in_ptr,
                        d_topk_ids.as_ptr() as *const i32,
                        d_topk_weights.as_ptr() as *const f32,
                        w13_qweight.as_ptr() as *const i8,
                        w13_scale.as_ptr() as *const f32,
                        w2_qweight.as_ptr() as *const i8,
                        w2_scale.as_ptr() as *const f32,
                        local_mlp_ptr,
                        d_fused_ws.as_mut_ptr(),
                        fused_ws_full,
                        ct as i32,
                        QWEN4_HIDDEN_SIZE as i32,
                        local_inter as i32,
                        num_local as i32,
                        expert_start as i32,
                        top_k as i32,
                        accum_mode,
                        SM75_MOE_PREFILL_DEFAULT_DOWN_BAND_NTILES,
                        self.stream.raw(),
                    )
                }
                _ => Err(Sm75Error::AotKernel {
                    status: SM75_ERR_UNSUPPORTED,
                    op: "sm75_moe_prefill_fused_int8_g128_sm75",
                }),
            };
            match fused_rc {
                Ok(()) => {
                    if let Some(prof) = &mut self.profiler {
                        if use_nvfp4_2cta {
                            prof.dispatch.nvfp4_2cta += 1;
                        } else if can_try_fused_moe_nvfp4 {
                            prof.dispatch.nvfp4_bm128 += 1;
                        } else {
                            prof.dispatch.fused_int8 += 1;
                        }
                    }
                    prof_end_opt(
                        &mut self.profiler,
                        &self.runtime,
                        &self.stream,
                        prof_on,
                        t_moe_r2,
                        PROF_MOE_ROUTED,
                    )?;
                    self.arena.restore(fmark);
                    return Ok(());
                }
                Err(Sm75Error::AotKernel {
                    status: SM75_ERR_UNSUPPORTED,
                    ..
                }) => {
                    self.arena.restore(fmark);
                }
                Err(err) => {
                    self.arena.restore(fmark);
                    return Err(err);
                }
            }
        }
        if let Some(prof) = &mut self.profiler {
            prof.dispatch.unfused_moe += 1;
        }
        let moe_has_weighted_scatter_prefill = !deterministic_moe && allow_prefill_fast
            && self.aot.has_moe_scatter_add_weighted_compact_fp16()
            && matches!(
                &moe.routed,
                MoeRoutedExperts::Int8Group128 {
                    w2_qweight: Some(_),
                    w2_scale: Some(_),
                    fallback_w2_fp16,
                    ..
                } if fallback_w2_fp16.is_empty()
            );
        // P0-2 buffer lifetime reuse on Prefill (`!in_cuda_graph && has_prefill && T >= 32`):
        // - `d_w2_out` aliases `d_a_compact` (disjoint lifetimes: `d_a_compact` ends after `w13`)
        // - `d_act` is omitted when `use_fused_silu_int8`
        // - `d_act_q`/`d_act_s` reuse `d_a_q`/`d_a_s` (disjoint lifetimes)
        // - `d_w2_raw` is omitted when `use_weighted_compact_scatter`
        let extra_i8_compact_bytes = match &moe.routed {
            MoeRoutedExperts::Nvfp4 { .. } => 0usize,
            MoeRoutedExperts::Int8Group128 { .. } if allow_prefill_fast => {
                let w2_raw_b = if moe_has_weighted_scatter_prefill {
                    0
                } else {
                    QWEN4_HIDDEN_SIZE * 2
                };
                w2_raw_b + QWEN4_HIDDEN_SIZE + 128
            }
            MoeRoutedExperts::Int8Group128 { .. } => {
                QWEN4_HIDDEN_SIZE * 2 + QWEN4_HIDDEN_SIZE + local_inter + 128
            }
        };
        let per_compact_bytes = if allow_prefill_fast {
            let d_act_b = if moe_is_int8_fused_prefill {
                0
            } else {
                local_inter * 2
            };
            // `d_w2_out` reuses `d_a_compact` on Prefill!
            (QWEN4_HIDDEN_SIZE + 2 * local_inter) * 2 + d_act_b + 16 + extra_i8_compact_bytes
        } else {
            (QWEN4_HIDDEN_SIZE + 2 * local_inter + local_inter + QWEN4_HIDDEN_SIZE) * 2
                + 16
                + extra_i8_compact_bytes
        };
        let per_tok_fixed_bytes = (257 + 3 * shared_inter + QWEN4_HIDDEN_SIZE) * 2 + top_k * 16;
        let avail_bytes = self.arena.remaining_bytes().saturating_sub(16 * 1024 * 1024);
        let full_routes = total_tokens * top_k;
        // P0-2: Remove bogus `+ num_local * bm` padding from unpadded `compact_cap` on Prefill
        // (preserving full 2x EP load-imbalance safety margin -> zero dropped routes!).
        let full_compact_cap = moe_compact_capacity(
            full_routes,
            self.ep,
            if allow_prefill_fast { 512 } else { num_local * bm + 256 },
            deterministic_moe,
        );
        let full_est = total_tokens * per_tok_fixed_bytes
            + full_compact_cap * per_compact_bytes
            + num_local * bm * 8;
        let moe_chunk = if full_est <= avail_bytes || view.in_cuda_graph {
            total_tokens
        } else {
            let routes_per_tok = if !deterministic_moe && self.ep > 1 {
                (top_k * 2).div_ceil(self.ep).min(top_k)
            } else {
                top_k
            };
            let per_tok_total = per_tok_fixed_bytes + routes_per_tok * per_compact_bytes;
            let overhead = if allow_prefill_fast {
                512 * per_compact_bytes + num_local * bm * 8
            } else {
                (num_local * bm + 256) * per_compact_bytes
            };
            ((avail_bytes.saturating_sub(overhead)) / per_tok_total.max(1)).clamp(64, total_tokens)
        };

        let mut chunk_start = 0usize;
        while chunk_start < total_tokens {
            let ct = (total_tokens - chunk_start).min(moe_chunk);
            let cmark = self.arena.checkpoint();
            let ct_routes = ct * top_k;
            let use_skinny_nvfp4 = !deterministic_moe
                && ct <= (SM75_SKINNY_MOE_MAX_M_V0220 as usize).max(32)
                && top_k <= 16
                && (local_inter % 32) == 0
                && (QWEN4_HIDDEN_SIZE % 32) == 0
                && self.aot.has_skinny_moe_nvfp4()
                && matches!(
                    &moe.routed,
                    MoeRoutedExperts::Nvfp4 {
                        w13_vec4: Some(_),
                        w13_scale_vec4: Some(_),
                        w2_vec4: Some(_),
                        w2_scale_vec4: Some(_),
                        ..
                    }
                );
            // F02 sweet spot measured on 4xT10: `ct <= 2` (`C=1..2`) wins on Skinny W8A16 GEMV
            // (`106.6 vs 103.1 tok/s`, zero act quant & zero bm=16 pad), whereas `ct >= 3` (`C=4+`)
            // wins on Tensor Core Humming INT8 (`w13 sk=1` + fused `silu_mul_to_int8` + fused scatter).
            let use_skinny_int8 = !deterministic_moe && ct <= 2
                && ct_routes <= 128
                && self.aot.has_skinny_moe_int8_g128_w8a16()
                && (QWEN4_HIDDEN_SIZE % INT8_GROUP_SIZE) == 0
                && (local_inter % INT8_GROUP_SIZE) == 0
                && (2 * local_inter) % 64 == 0
                && matches!(
                    &moe.routed,
                    MoeRoutedExperts::Int8Group128 {
                        w13_bs_humming: true,
                        w2_qweight: Some(_),
                        w2_scale: Some(_),
                        w2_bs_humming: true,
                        fallback_w13_fp16,
                        fallback_w2_fp16,
                        ..
                    } if fallback_w13_fp16.is_empty() && fallback_w2_fp16.is_empty()
                );
            // F02 + Contract C-106: `ct_bm = 8` for `ct <= 8` (100% unchanged Decode CUDA Graph!),
            // `ct_bm = 16` for `ct in 9..=32` (56-SM `skinny_moe_nvfp4` v0.2.2.0 `SPLIT_U=3`,
            // covering DFlash2-7 `C=4 (toks=32)`!); `ct_bm = 1` for Skinny INT8; `64` for prefill.
            let ct_bm: usize = if use_skinny_nvfp4 {
                if ct <= 8 {
                    8
                } else {
                    16
                }
            } else if use_skinny_int8 {
                1
            } else if (ct_routes >= 257 || ct >= 32) && self.humming_prefill_bm64_ok {
                64
            } else {
                16
            };
            let compact_cap = moe_compact_capacity(
                ct_routes,
                self.ep,
                if allow_prefill_fast { 512 } else { num_local * ct_bm + 256 },
                deterministic_moe,
            );
            let max_padded = compact_cap + num_local * ct_bm;
            let max_blocks = max_padded.div_ceil(ct_bm);

            let mlp_in_ptr = (d_block_in.as_ptr() as *const u8)
                .add(chunk_start * QWEN4_HIDDEN_SIZE * 2)
                as *const c_void;
            let local_mlp_ptr = (d_local_mlp_out.as_mut_ptr() as *mut u8)
                .add(chunk_start * QWEN4_HIDDEN_SIZE * 2)
                as *mut c_void;

            // Router logits + shared gate (1 fused GEMV on `ct == 1`!).
            let t_moe_r = prof_begin_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on)?;
            let (d_router_ptr, d_shared_gate_ptr) = if ct == 1 {
                let d_rs = self.arena.alloc(257 * 2)?;
                linear_f16_nt(
                    cublas,
                    &self.aot,
                    &self.stream,
                    1,
                    257,
                    QWEN4_HIDDEN_SIZE,
                    mlp_in_ptr,
                    moe.router_and_shared_gate.as_ptr(),
                    d_rs.as_mut_ptr(),
                )?;
                let base = d_rs.as_ptr() as *const u8;
                (base as *const c_void, base.add(256 * 2) as *const c_void)
            } else {
                let d_r = self.arena.alloc(ct * 256 * 2)?;
                let d_sg = self.arena.alloc(ct * 2)?;
                let w_base = moe.router_and_shared_gate.as_ptr() as *const u8;
                linear_f16_nt(
                    cublas,
                    &self.aot,
                    &self.stream,
                    ct,
                    256,
                    QWEN4_HIDDEN_SIZE,
                    mlp_in_ptr,
                    w_base as *const c_void,
                    d_r.as_mut_ptr(),
                )?;
                linear_f16_nt(
                    cublas,
                    &self.aot,
                    &self.stream,
                    ct,
                    1,
                    QWEN4_HIDDEN_SIZE,
                    mlp_in_ptr,
                    w_base.add(256 * QWEN4_HIDDEN_SIZE * 2) as *const c_void,
                    d_sg.as_mut_ptr(),
                )?;
                (d_r.as_ptr(), d_sg.as_ptr())
            };

            let d_topk_weights = self.arena.alloc_typed::<f32>(ct_routes)?;
            let d_topk_ids = self.arena.alloc_typed::<i32>(ct_routes)?;
            let d_sorted_ids = self.arena.alloc_typed::<u32>(max_padded)?;
            let d_expert_ids = self.arena.alloc_typed::<u32>(max_blocks)?;
            let d_num_padded = self.arena.alloc_typed::<u32>(1)?;
            let d_num_local_routes = self.arena.alloc_typed::<u32>(1)?;
            let d_token_compact_slots = self.arena.alloc_typed::<i32>(ct_routes)?;
            let d_compact_src_tokens = self.arena.alloc_typed::<i32>(compact_cap)?;
            let d_compact_weights = self.arena.alloc_typed::<f32>(compact_cap)?;
            let align_ws_ptr = if ct_routes > 2048 {
                self.arena.alloc_typed::<u32>(3 * num_local)?.as_mut_ptr() as *mut u32
            } else {
                std::ptr::null_mut()
            };

            let skip_d_act_prefill =
                allow_prefill_fast && !use_skinny_nvfp4 && !use_skinny_int8 && moe_is_int8_fused_prefill;
            let d_act_opt = if skip_d_act_prefill {
                None
            } else {
                Some(self.arena.alloc(compact_cap * local_inter * 2)?)
            };
            let d_act_mut_ptr = d_act_opt
                .as_ref()
                .map(|b| b.as_mut_ptr())
                .unwrap_or(std::ptr::null_mut());
            let d_act_ptr = d_act_mut_ptr as *const c_void;
            let d_shared_gu = self.arena.alloc(ct * (2 * shared_inter) * 2)?;
            let d_shared_act = self.arena.alloc(ct * shared_inter * 2)?;
            let d_shared_out = self.arena.alloc(ct * QWEN4_HIDDEN_SIZE * 2)?;

            let topk_args = Sm75TopkSoftmaxArgs {
                gating_output: d_router_ptr,
                topk_weights: d_topk_weights.as_mut_ptr() as *mut f32,
                topk_ids: d_topk_ids.as_mut_ptr(),
                num_tokens: ct as i64,
                num_experts: 256,
                top_k: top_k as i32,
                k_train: 8,
                gate_dtype: Sm75DType::F16 as i32,
                id_dtype: Sm75DType::I32 as i32,
                alpha_max,
            };
            self.aot
                .topk_softmax_token_alpha(&topk_args, self.stream.raw())?;

            let use_weighted_compact_scatter = !deterministic_moe
                && !use_skinny_nvfp4
                && !use_skinny_int8
                && self.aot.has_moe_scatter_add_weighted_compact_fp16()
                && matches!(
                    &moe.routed,
                    MoeRoutedExperts::Int8Group128 {
                        w2_qweight: Some(_),
                        w2_scale: Some(_),
                        fallback_w2_fp16,
                        ..
                    } if fallback_w2_fp16.is_empty()
                );
            if use_skinny_int8 {
                // Fill unused tail rows `cid >= num_local_routes` with sentinel `-1` so
                // `skinny_moe_int8_g128_w8a16` skips them immediately (zero DRAM read, zero NaN, graph-safe).
                self.runtime.memcpy_d2d_async(
                    d_expert_ids.as_mut_ptr(),
                    self.d_neg_one_i32.as_ptr(),
                    compact_cap * 4,
                    &self.stream,
                )?;
            }
            if use_skinny_int8 || use_weighted_compact_scatter {
                // Zero `d_compact_weights` so any unused compact row `cid >= num_local_routes`
                // has weight `0.0f` and is skipped safely by weighted scatter-add (100% graph safe).
                self.runtime.memset_zero_async(
                    d_compact_weights.as_mut_ptr(),
                    compact_cap * 4,
                    &self.stream,
                )?;
            }

            self.aot.moe_align_ep_compact(
                d_topk_ids.as_ptr() as *const i32,
                d_topk_weights.as_ptr() as *const f32,
                d_sorted_ids.as_mut_ptr() as *mut u32,
                d_expert_ids.as_mut_ptr() as *mut u32,
                d_num_padded.as_mut_ptr() as *mut u32,
                d_num_local_routes.as_mut_ptr() as *mut u32,
                d_token_compact_slots.as_mut_ptr() as *mut i32,
                d_compact_src_tokens.as_mut_ptr() as *mut i32,
                d_compact_weights.as_mut_ptr() as *mut f32,
                align_ws_ptr,
                ct as i32,
                top_k as i32,
                expert_start as i32,
                num_local as i32,
                ct_bm as i32,
                compact_cap as i32,
                self.stream.raw(),
            )?;

            if use_skinny_nvfp4 {
                // W2 `§11r` Skinny NVFP4 MoE (`M <= 8`): eliminates Humming `bm=16` padding
                // AND 4 launches/layer (`gather`, `w13`, `silu_mul`, `scatter_add`)!
                if let MoeRoutedExperts::Nvfp4 {
                    w13_scale2,
                    w2_scale2,
                    w13_vec4: Some(w13_v4),
                    w13_scale_vec4: Some(w13_sv4),
                    w2_vec4: Some(w2_v4),
                    w2_scale_vec4: Some(w2_sv4),
                    ..
                } = &moe.routed
                {
                    self.aot.skinny_moe_nvfp4_w13_swiglu(
                        mlp_in_ptr,
                        w13_v4.as_ptr(),
                        w13_sv4.as_ptr(),
                        w13_scale2.as_ptr() as *const f32,
                        d_sorted_ids.as_ptr() as *const u32,
                        d_expert_ids.as_ptr() as *const u32,
                        d_num_padded.as_ptr() as *const u32,
                        d_compact_src_tokens.as_ptr() as *const i32,
                        d_act_mut_ptr,
                        max_blocks as i32,
                        ct_bm as i32,
                        compact_cap as i32,
                        num_local as i32,
                        local_inter as i32,
                        QWEN4_HIDDEN_SIZE as i32,
                        self.stream.raw(),
                    )?;
                    prof_end_opt(
                        &mut self.profiler,
                        &self.runtime,
                        &self.stream,
                        prof_on,
                        t_moe_r,
                        PROF_MOE_ROUTED,
                    )?;

                    let t_moe_s = prof_begin_opt(
                        &mut self.profiler,
                        &self.runtime,
                        &self.stream,
                        prof_on,
                    )?;
                    dispatch_dense_linear(
                        &self.aot,
                        cublas,
                        &self.stream,
                        &mut self.arena,
                        &self.int8_act_scratch,
                        self.num_sms,
                        self.decode_w8a8,
                        humming_locks,
                        ct,
                        2 * shared_inter,
                        QWEN4_HIDDEN_SIZE,
                        mlp_in_ptr,
                        &moe.shared_w13,
                        d_shared_gu.as_mut_ptr(),
                    )?;
                    if let DenseLinearWeight::Int8W8A8(w2_flat) = &moe.shared_w2 {
                        let use_fused_silu_i8 = (shared_inter % INT8_GROUP_SIZE) == 0
                            && (ct > 8
                                || self.decode_w8a8
                                || can_use_transposed_tc_int8_m2_8_for_mode(
                                    &self.aot,
                                    ct,
                                    QWEN4_HIDDEN_SIZE,
                                    shared_inter,
                                    w2_flat.bs_is_humming_layout,
                                    self.decode_w8a8,
                                ));
                        if use_fused_silu_i8 {
                            let (q_ptr, s_ptr, act_mark) = acquire_int8_act_ptrs(
                                &self.int8_act_scratch,
                                &mut self.arena,
                                ct,
                                shared_inter,
                            )?;
                            let w2_res = (|| -> Result<()> {
                                self.aot.silu_mul_to_int8_g128(
                                    d_shared_gu.as_ptr(),
                                    q_ptr,
                                    s_ptr,
                                    ct as i32,
                                    shared_inter as i32,
                                    self.stream.raw(),
                                )?;
                                dispatch_w8a8_int8_weight(
                                    &self.aot,
                                    &self.stream,
                                    self.num_sms,
                                    sk_locks_for_m(humming_locks, ct),
                                    ct,
                                    QWEN4_HIDDEN_SIZE,
                                    shared_inter,
                                    q_ptr as *const i8,
                                    s_ptr as *const f32,
                                    w2_flat,
                                    d_shared_out.as_mut_ptr(),
                                )
                            })();
                            if let Some(m_ck) = act_mark {
                                self.arena.restore(m_ck);
                            }
                            w2_res?;
                        } else {
                            self.aot.silu_and_mul_fp16(
                                d_shared_gu.as_ptr(),
                                d_shared_act.as_mut_ptr(),
                                ct as i64,
                                shared_inter as i32,
                                self.stream.raw(),
                            )?;
                            dispatch_dense_linear(
                                &self.aot,
                                cublas,
                                &self.stream,
                                &mut self.arena,
                                &self.int8_act_scratch,
                                self.num_sms,
                                self.decode_w8a8,
                                humming_locks,
                                ct,
                                QWEN4_HIDDEN_SIZE,
                                shared_inter,
                                d_shared_act.as_ptr(),
                                &moe.shared_w2,
                                d_shared_out.as_mut_ptr(),
                            )?;
                        }
                    } else {
                        self.aot.silu_and_mul_fp16(
                            d_shared_gu.as_ptr(),
                            d_shared_act.as_mut_ptr(),
                            ct as i64,
                            shared_inter as i32,
                            self.stream.raw(),
                        )?;
                        dispatch_dense_linear(
                            &self.aot,
                            cublas,
                            &self.stream,
                            &mut self.arena,
                            &self.int8_act_scratch,
                            self.num_sms,
                            self.decode_w8a8,
                            humming_locks,
                            ct,
                            QWEN4_HIDDEN_SIZE,
                            shared_inter,
                            d_shared_act.as_ptr(),
                            &moe.shared_w2,
                            d_shared_out.as_mut_ptr(),
                        )?;
                    }

                    self.aot.skinny_moe_nvfp4_w2_shared_reduce(
                        d_act_ptr,
                        w2_v4.as_ptr(),
                        w2_sv4.as_ptr(),
                        w2_scale2.as_ptr() as *const f32,
                        d_sorted_ids.as_ptr() as *const u32,
                        d_expert_ids.as_ptr() as *const u32,
                        d_num_padded.as_ptr() as *const u32,
                        d_compact_src_tokens.as_ptr() as *const i32,
                        d_compact_weights.as_ptr() as *const f32,
                        d_shared_out.as_ptr(),
                        d_shared_gate_ptr,
                        local_mlp_ptr,
                        ct as i32,
                        top_k as i32,
                        max_blocks as i32,
                        ct_bm as i32,
                        compact_cap as i32,
                        num_local as i32,
                        QWEN4_HIDDEN_SIZE as i32,
                        local_inter as i32,
                        self.stream.raw(),
                    )?;
                    prof_end_opt(
                        &mut self.profiler,
                        &self.runtime,
                        &self.stream,
                        prof_on,
                        t_moe_s,
                        PROF_MOE_SHARED,
                    )?;
                }
                self.arena.restore(cmark);
                chunk_start += ct;
                continue;
            }

            let d_a_compact = self.arena.alloc(compact_cap * QWEN4_HIDDEN_SIZE * 2)?;
            let d_w13_out = self.arena.alloc(compact_cap * (2 * local_inter) * 2)?;
            // P0-2: On Prefill (`allow_prefill_fast`), `d_w2_out` aliases `d_a_compact`
            // (strictly disjoint lifetimes: `d_a_compact` is never read after `w13`!),
            // saving `4,096 B/row` (69-86 MiB) with zero extra kernels!
            let d_w2_out_owned = if allow_prefill_fast && !use_skinny_int8 {
                None
            } else {
                Some(self.arena.alloc(compact_cap * QWEN4_HIDDEN_SIZE * 2)?)
            };
            let d_w2_out_mut_ptr = d_w2_out_owned
                .as_ref()
                .map(|b| b.as_mut_ptr())
                .unwrap_or_else(|| d_a_compact.as_mut_ptr());
            let d_w2_out_ptr = d_w2_out_mut_ptr as *const c_void;

            self.aot.moe_gather_compact_fp16(
                mlp_in_ptr,
                d_compact_src_tokens.as_ptr() as *const i32,
                d_num_local_routes.as_ptr() as *const u32,
                d_a_compact.as_mut_ptr(),
                compact_cap as i32,
                QWEN4_HIDDEN_SIZE as i32,
                self.stream.raw(),
            )?;

            match &moe.routed {
                MoeRoutedExperts::Nvfp4 {
                    w13_repacked,
                    w13_scale,
                    w13_scale2,
                    w2_repacked,
                    w2_scale,
                    w2_scale2,
                    ..
                } => {
                    // R1A-5A: Keep Humming SM75 AOT NVFP4 w13 Stream-K (`sk=1`) strictly for decode
                    // (`ct <= 16`) so `ct=54..127` prefill uses deterministic `sk=0` (no unzeroed-arena error).
                    let w13_args = Sm75HummingGemmArgs {
                        a: d_a_compact.as_ptr(),
                        b: w13_repacked.as_ptr(),
                        c: d_w13_out.as_mut_ptr(),
                        bs: w13_scale.as_ptr(),
                        bs2: w13_scale2.as_ptr(),
                        sorted_ids: d_sorted_ids.as_ptr() as *const u32,
                        expert_ids: d_expert_ids.as_ptr() as *const u32,
                        num_tokens_padded: d_num_padded.as_ptr() as *const u32,
                        expert_layout: std::ptr::null(),
                        routed_scale: std::ptr::null(),
                        locks: self.humming_locks.raw_mut_ptr() as *mut i32,
                        shape_m: compact_cap as u32,
                        shape_n: (2 * local_inter) as u32,
                        shape_k: QWEN4_HIDDEN_SIZE as u32,
                        num_experts: num_local as u32,
                        top_k: 1,
                        num_sms: self.num_sms,
                        gemm_kind: Sm75HummingGemmKind::MoeIndexed as i32,
                        weight_dtype: Sm75HummingWeightDType::Nvfp4E2M1 as i32,
                        use_routed_scale: 0,
                        use_stream_k: i32::from(!deterministic_moe && ct <= 32),
                    };
                    self.aot
                        .humming_gemm_bm(&w13_args, ct_bm as u32, self.stream.raw())?;

                    self.aot.silu_and_mul_compact_fp16(
                        d_w13_out.as_ptr(),
                        d_act_mut_ptr,
                        d_num_local_routes.as_ptr() as *const u32,
                        compact_cap as i32,
                        local_inter as i32,
                        self.stream.raw(),
                    )?;

                    // Deterministic Humming SM75 AOT NVFP4 w2 (`routed_scale = compact_weights`, `use_stream_k = 0`).
                    let w2_args = Sm75HummingGemmArgs {
                        a: d_act_ptr,
                        b: w2_repacked.as_ptr(),
                        c: d_w2_out_mut_ptr,
                        bs: w2_scale.as_ptr(),
                        bs2: w2_scale2.as_ptr(),
                        sorted_ids: d_sorted_ids.as_ptr() as *const u32,
                        expert_ids: d_expert_ids.as_ptr() as *const u32,
                        num_tokens_padded: d_num_padded.as_ptr() as *const u32,
                        expert_layout: std::ptr::null(),
                        routed_scale: d_compact_weights.as_ptr(),
                        locks: self.humming_locks.raw_mut_ptr() as *mut i32,
                        shape_m: compact_cap as u32,
                        shape_n: QWEN4_HIDDEN_SIZE as u32,
                        shape_k: local_inter as u32,
                        num_experts: num_local as u32,
                        top_k: 1,
                        num_sms: self.num_sms,
                        gemm_kind: Sm75HummingGemmKind::MoeIndexed as i32,
                        weight_dtype: Sm75HummingWeightDType::Nvfp4E2M1 as i32,
                        use_routed_scale: 1,
                        use_stream_k: 0,
                    };
                    self.aot
                        .humming_gemm_bm(&w2_args, ct_bm as u32, self.stream.raw())?;
                }
                MoeRoutedExperts::Int8Group128 {
                    w13_qweight,
                    w13_scale,
                    w13_bs_humming: _,
                    w2_qweight,
                    w2_scale,
                    w2_bs_humming: _,
                    fallback_w13_fp16,
                    fallback_w2_fp16,
                    w2_fp16_only,
                } => {
                    if use_skinny_int8 {
                        // F02 Skinny MoE INT8 W8A16 (`ct <= 8`): ZERO activation quantization,
                        // fused routed scale on `w2` directly into `d_w2_out` (ZERO `d_w2_raw` / `hc_pre_mix`).
                        let (w2_q, w2_s) = (
                            w2_qweight.as_ref().unwrap(),
                            w2_scale.as_ref().unwrap(),
                        );
                        self.aot.skinny_moe_int8_g128_w8a16(
                            d_a_compact.as_ptr(),
                            w13_qweight.as_ptr(),
                            w13_scale.as_ptr(),
                            d_expert_ids.as_ptr() as *const i32,
                            std::ptr::null(),
                            d_w13_out.as_mut_ptr(),
                            compact_cap as i32,
                            (2 * local_inter) as i32,
                            QWEN4_HIDDEN_SIZE as i32,
                            num_local as i32,
                            self.stream.raw(),
                        )?;
                        self.aot.silu_and_mul_compact_fp16(
                            d_w13_out.as_ptr(),
                            d_act_mut_ptr,
                            d_num_local_routes.as_ptr() as *const u32,
                            compact_cap as i32,
                            local_inter as i32,
                            self.stream.raw(),
                        )?;
                        self.aot.skinny_moe_int8_g128_w8a16(
                            d_act_ptr,
                            w2_q.as_ptr(),
                            w2_s.as_ptr(),
                            d_expert_ids.as_ptr() as *const i32,
                            d_compact_weights.as_ptr() as *const f32,
                            d_w2_out_mut_ptr,
                            compact_cap as i32,
                            QWEN4_HIDDEN_SIZE as i32,
                            local_inter as i32,
                            num_local as i32,
                            self.stream.raw(),
                        )?;
                    } else {
                        // Qwen4-35B-A3B-FP8: Humming `m8n8k16` MoE Indexed `W8A8` (`gemm_kind = 1`)
                        // with F02 `sk=1` on `w13` (`compact_cap <= 256`), fused `silu_mul_to_int8_g128`,
                        // and fused `moe_scatter_add_weighted_compact_fp16` (eliminating `d_w2_raw` + `hc_pre_mix`).
                        let i8_mark = self.arena.checkpoint();
                        let d_a_q = self.arena.alloc((compact_cap * QWEN4_HIDDEN_SIZE).max(16))?;
                        let d_a_s = self.arena.alloc_typed::<f32>(
                            (compact_cap * (QWEN4_HIDDEN_SIZE / INT8_GROUP_SIZE)).max(1),
                        )?;
                        self.aot.quantize_dynamic_group128_fp16_to_int8(
                            d_a_compact.as_ptr(),
                            d_a_q.as_mut_ptr() as *mut i8,
                            d_a_s.as_mut_ptr() as *mut f32,
                            compact_cap as i32,
                            QWEN4_HIDDEN_SIZE as i32,
                            self.stream.raw(),
                        )?;

                        let try_w13_sk = !deterministic_moe && compact_cap <= 256 && !humming_locks.is_null();
                        let mut w13_i8_args = Sm75HummingInt8GemmArgs {
                            a: d_a_q.as_ptr() as *const i8,
                            as_: d_a_s.as_ptr() as *const f32,
                            b: w13_qweight.as_ptr() as *const i8,
                            c: d_w13_out.as_mut_ptr(),
                            bs: w13_scale.as_ptr() as *const f32,
                            sorted_ids: d_sorted_ids.as_ptr() as *const u32,
                            expert_ids: d_expert_ids.as_ptr() as *const u32,
                            num_tokens_padded: d_num_padded.as_ptr() as *const u32,
                            expert_layout: std::ptr::null(),
                            routed_scale: std::ptr::null(),
                            locks: if try_w13_sk {
                                humming_locks
                            } else {
                                std::ptr::null_mut()
                            },
                            shape_m: compact_cap as u32,
                            shape_n: (2 * local_inter) as u32,
                            shape_k: QWEN4_HIDDEN_SIZE as u32,
                            num_experts: num_local as u32,
                            top_k: 1,
                            num_sms: self.num_sms,
                            gemm_kind: Sm75HummingGemmKind::MoeIndexed as i32,
                            use_routed_scale: 0,
                            use_stream_k: i32::from(try_w13_sk),
                            preferred_block_m: ct_bm as u32,
                        };
                        match self
                            .aot
                            .humming_gemm_int8_group128(&w13_i8_args, self.stream.raw())
                        {
                            Ok(()) => {}
                            Err(Sm75Error::AotKernel {
                                status: SM75_ERR_UNSUPPORTED,
                                ..
                            }) if try_w13_sk => {
                                w13_i8_args.use_stream_k = 0;
                                w13_i8_args.locks = std::ptr::null_mut();
                                self.aot.humming_gemm_int8_group128(
                                    &w13_i8_args,
                                    self.stream.raw(),
                                )?;
                            }
                            Err(err) => return Err(err),
                        }

                        // Optional exact FP16 overwrite for any w13 expert that failed SQNR gate.
                        let mut host_route_map: Option<(Vec<i32>, Vec<i32>, Vec<f32>)> = None;
                        if !fallback_w13_fp16.is_empty()
                            || !fallback_w2_fp16.is_empty()
                            || w2_fp16_only.is_some()
                        {
                            let mut h_ids = vec![0i32; ct_routes];
                            let mut h_cslots = vec![-1i32; ct_routes];
                            let mut h_cweights = vec![0.0f32; compact_cap];
                            self.runtime.memcpy_d2h_async(
                                bytemuck::cast_slice_mut(&mut h_ids),
                                d_topk_ids.as_ptr(),
                                &self.stream,
                            )?;
                            self.runtime.memcpy_d2h_async(
                                bytemuck::cast_slice_mut(&mut h_cslots),
                                d_token_compact_slots.as_ptr(),
                                &self.stream,
                            )?;
                            self.runtime.memcpy_d2h_async(
                                bytemuck::cast_slice_mut(&mut h_cweights),
                                d_compact_weights.as_ptr(),
                                &self.stream,
                            )?;
                            self.stream.synchronize()?;
                            host_route_map = Some((h_ids, h_cslots, h_cweights));
                        }

                        if let Some((ref h_ids, ref h_cslots, _)) = host_route_map {
                            for &(fb_local_e, ref fb_w13_buf) in fallback_w13_fp16 {
                                let target_global = (expert_start + fb_local_e) as i32;
                                for r in 0..ct_routes {
                                    let cslot = h_cslots[r];
                                    if h_ids[r] == target_global
                                        && cslot >= 0
                                        && (cslot as usize) < compact_cap
                                    {
                                        let row = cslot as usize;
                                        let a_row = (d_a_compact.as_ptr() as *const u8)
                                            .add(row * QWEN4_HIDDEN_SIZE * 2)
                                            as *const c_void;
                                        let c_row = (d_w13_out.as_mut_ptr() as *mut u8)
                                            .add(row * (2 * local_inter) * 2)
                                            as *mut c_void;
                                        linear_f16_nt(
                                            cublas,
                                            &self.aot,
                                            &self.stream,
                                            1,
                                            2 * local_inter,
                                            QWEN4_HIDDEN_SIZE,
                                            a_row,
                                            fb_w13_buf.as_ptr(),
                                            c_row,
                                        )?;
                                    }
                                }
                            }
                        }

                        let use_fused_silu_int8 = w2_qweight.is_some()
                            && w2_scale.is_some()
                            && fallback_w2_fp16.is_empty()
                            && (local_inter % INT8_GROUP_SIZE) == 0;

                        if !use_fused_silu_int8 {
                            self.aot.silu_and_mul_compact_fp16(
                                d_w13_out.as_ptr(),
                                d_act_mut_ptr,
                                d_num_local_routes.as_ptr() as *const u32,
                                compact_cap as i32,
                                local_inter as i32,
                                self.stream.raw(),
                            )?;
                        }

                        if let (Some(ref w2_q), Some(ref w2_s)) = (w2_qweight, w2_scale) {
                            // P0-2: On Prefill (`local_inter <= QWEN4_HIDDEN_SIZE`), reuse
                            // `d_a_q` & `d_a_s` (dead after `w13`) for `d_act_q` & `d_act_s`!
                            let reuse_aq =
                                allow_prefill_fast && local_inter <= QWEN4_HIDDEN_SIZE;
                            let d_act_q_owned = if reuse_aq {
                                None
                            } else {
                                Some(self.arena.alloc((compact_cap * local_inter).max(16))?)
                            };
                            let d_act_s_owned = if reuse_aq {
                                None
                            } else {
                                Some(self.arena.alloc_typed::<f32>(
                                    (compact_cap * (local_inter / INT8_GROUP_SIZE)).max(1),
                                )?)
                            };
                            let d_act_q_mut_ptr = d_act_q_owned
                                .as_ref()
                                .map(|b| b.as_mut_ptr() as *mut i8)
                                .unwrap_or_else(|| d_a_q.as_mut_ptr() as *mut i8);
                            let d_act_s_mut_ptr = d_act_s_owned
                                .as_ref()
                                .map(|b| b.as_mut_ptr() as *mut f32)
                                .unwrap_or_else(|| d_a_s.as_mut_ptr() as *mut f32);
                            if use_fused_silu_int8 {
                                // F02: Single fused kernel `[gate | up]` -> INT8 Group128 `(d_act_q, d_act_s)`.
                                self.aot.silu_mul_to_int8_g128(
                                    d_w13_out.as_ptr(),
                                    d_act_q_mut_ptr,
                                    d_act_s_mut_ptr,
                                    compact_cap as i32,
                                    local_inter as i32,
                                    self.stream.raw(),
                                )?;
                            } else {
                                self.aot.quantize_dynamic_group128_fp16_to_int8(
                                    d_act_ptr,
                                    d_act_q_mut_ptr,
                                    d_act_s_mut_ptr,
                                    compact_cap as i32,
                                    local_inter as i32,
                                    self.stream.raw(),
                                )?;
                            }

                            if use_weighted_compact_scatter {
                                // F02: Write unweighted `w2` directly into `d_w2_out` (NO `d_w2_raw`,
                                // NO `hc_pre_mix_fp16`); `moe_scatter_add_weighted_compact_fp16` applies
                                // `d_compact_weights` exactly 1x during final scatter-add!
                                let w2_i8_args = Sm75HummingInt8GemmArgs {
                                    a: d_act_q_mut_ptr as *const i8,
                                    as_: d_act_s_mut_ptr as *const f32,
                                    b: w2_q.as_ptr() as *const i8,
                                    c: d_w2_out_mut_ptr,
                                    bs: w2_s.as_ptr() as *const f32,
                                    sorted_ids: d_sorted_ids.as_ptr() as *const u32,
                                    expert_ids: d_expert_ids.as_ptr() as *const u32,
                                    num_tokens_padded: d_num_padded.as_ptr() as *const u32,
                                    expert_layout: std::ptr::null(),
                                    routed_scale: std::ptr::null(),
                                    locks: std::ptr::null_mut(),
                                    shape_m: compact_cap as u32,
                                    shape_n: QWEN4_HIDDEN_SIZE as u32,
                                    shape_k: local_inter as u32,
                                    num_experts: num_local as u32,
                                    top_k: 1,
                                    num_sms: self.num_sms,
                                    gemm_kind: Sm75HummingGemmKind::MoeIndexed as i32,
                                    use_routed_scale: 0,
                                    use_stream_k: 0,
                                    preferred_block_m: ct_bm as u32,
                                };
                                self.aot
                                    .humming_gemm_int8_group128(&w2_i8_args, self.stream.raw())?;
                            } else {
                                let d_w2_raw =
                                    self.arena.alloc(compact_cap * QWEN4_HIDDEN_SIZE * 2)?;
                                let w2_i8_args = Sm75HummingInt8GemmArgs {
                                    a: d_act_q_mut_ptr as *const i8,
                                    as_: d_act_s_mut_ptr as *const f32,
                                    b: w2_q.as_ptr() as *const i8,
                                    c: d_w2_raw.as_mut_ptr(),
                                    bs: w2_s.as_ptr() as *const f32,
                                    sorted_ids: d_sorted_ids.as_ptr() as *const u32,
                                    expert_ids: d_expert_ids.as_ptr() as *const u32,
                                    num_tokens_padded: d_num_padded.as_ptr() as *const u32,
                                    expert_layout: std::ptr::null(),
                                    routed_scale: std::ptr::null(),
                                    locks: std::ptr::null_mut(),
                                    shape_m: compact_cap as u32,
                                    shape_n: QWEN4_HIDDEN_SIZE as u32,
                                    shape_k: local_inter as u32,
                                    num_experts: num_local as u32,
                                    top_k: 1,
                                    num_sms: self.num_sms,
                                    gemm_kind: Sm75HummingGemmKind::MoeIndexed as i32,
                                    use_routed_scale: 0,
                                    use_stream_k: 0,
                                    preferred_block_m: ct_bm as u32,
                                };
                                self.aot
                                    .humming_gemm_int8_group128(&w2_i8_args, self.stream.raw())?;

                                // Apply routing weights EXACTLY ONCE (1x) in FP32 (`d_w2_raw -> d_w2_out`)
                                // before `moe_scatter_add_compact_fp16` (which sums unweighted rows).
                                self.aot.hc_pre_mix_fp16(
                                    d_w2_raw.as_ptr(),
                                    d_compact_weights.as_ptr() as *const f32,
                                    std::ptr::null(),
                                    d_w2_out_mut_ptr,
                                    compact_cap as i64,
                                    QWEN4_HIDDEN_SIZE as i32,
                                    1,
                                    self.stream.raw(),
                                )?;

                                // Per-expert SQNR FP16 fallback overwrites `d_w2_out[row]` directly
                                // (`beta = 0.0`, `alpha = h_cweights[row]`) -> exact 1x scaling, 0x double-scaling.
                                if let Some((ref h_ids, ref h_cslots, ref h_cweights)) =
                                    host_route_map
                                {
                                    for &(fb_local_e, ref fb_w2_buf) in fallback_w2_fp16 {
                                        let target_global = (expert_start + fb_local_e) as i32;
                                        for r in 0..ct_routes {
                                            let cslot = h_cslots[r];
                                            if h_ids[r] == target_global
                                                && cslot >= 0
                                                && (cslot as usize) < compact_cap
                                            {
                                                let row = cslot as usize;
                                                let alpha = h_cweights[row];
                                                let a_row = (d_act_ptr as *const u8)
                                                    .add(row * local_inter * 2)
                                                    as *const c_void;
                                                let c_row = (d_w2_out_mut_ptr as *mut u8)
                                                    .add(row * QWEN4_HIDDEN_SIZE * 2)
                                                    as *mut c_void;
                                                cublas.gemm_f16_row_major_nt(
                                                    1,
                                                    QWEN4_HIDDEN_SIZE as i32,
                                                    local_inter as i32,
                                                    alpha,
                                                    a_row,
                                                    fb_w2_buf.as_ptr(),
                                                    0.0,
                                                    c_row,
                                                )?;
                                            }
                                        }
                                    }
                                }
                            }
                        } else if let (
                            Some(ref w2_all_fp16),
                            Some((ref h_ids, ref h_cslots, ref h_cweights)),
                        ) = (w2_fp16_only, &host_route_map)
                        {
                            let one_e_bytes = QWEN4_HIDDEN_SIZE * local_inter * 2;
                            for r in 0..ct_routes {
                                let cslot = h_cslots[r];
                                let gid = h_ids[r];
                                if cslot >= 0
                                    && (cslot as usize) < compact_cap
                                    && gid >= expert_start as i32
                                    && gid < (expert_start + num_local) as i32
                                {
                                    let row = cslot as usize;
                                    let local_e = (gid as usize) - expert_start;
                                    let alpha = h_cweights[row];
                                    let a_row = (d_act_ptr as *const u8)
                                        .add(row * local_inter * 2)
                                        as *const c_void;
                                    let w_row = (w2_all_fp16.as_ptr() as *const u8)
                                        .add(local_e * one_e_bytes)
                                        as *const c_void;
                                    let c_row = (d_w2_out_mut_ptr as *mut u8)
                                        .add(row * QWEN4_HIDDEN_SIZE * 2)
                                        as *mut c_void;
                                    cublas.gemm_f16_row_major_nt(
                                        1,
                                        QWEN4_HIDDEN_SIZE as i32,
                                        local_inter as i32,
                                        alpha,
                                        a_row,
                                        w_row,
                                        0.0,
                                        c_row,
                                    )?;
                                }
                            }
                        }
                        self.arena.restore(i8_mark);
                    }
                }
            }
            prof_end_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on, t_moe_r, PROF_MOE_ROUTED)?;

            let shared_humming_locks = if shared_prefill_stream_k_allowed(
                env_qwen4_shared_no_stream_k(), view.in_cuda_graph, view.has_prefill, ct,
            ) {
                humming_locks
            } else {
                std::ptr::null_mut()
            };
            // TP-sharded Shared Expert (`shared_w13` + `shared_w2`):
            // P0-3 wires 596 TOPS `cublasLt` INT8 (or native FP8 SMEM-Swizzle + `cublasGemmEx`)
            // on Prefill (`allow_prefill_fast && ct >= 32`), leaving Decode 100% untouched.
            let t_moe_s = prof_begin_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on)?;
            let mut sh_w13_done = false;
            if allow_prefill_fast {
                if let Some(w_sh13_f16) =
                    self.dual_fp16_dense.get(&(layer_idx, FP8_DENSE_SH_W13))
                {
                    cublas.gemm_f16_row_major_nt_on_stream(
                        ct as i32,
                        (2 * shared_inter) as i32,
                        QWEN4_HIDDEN_SIZE as i32,
                        1.0,
                        mlp_in_ptr,
                        w_sh13_f16.as_ptr(),
                        0.0,
                        d_shared_gu.as_mut_ptr(),
                        &self.stream,
                    )?;
                    sh_w13_done = true;
                }
            }
            if !sh_w13_done {
                if let Some(w_sh13_fp8) =
                    self.native_fp8_dense.get(&(layer_idx, FP8_DENSE_SH_W13))
                {
                    dispatch_native_fp8_prefill_gemm(
                        &self.aot,
                        cublas,
                        &self.stream,
                        &mut self.arena,
                        ct,
                        mlp_in_ptr,
                        w_sh13_fp8,
                        d_shared_gu.as_mut_ptr(),
                    )?;
                    sh_w13_done = true;
                } else if let (true, DenseLinearWeight::Int8W8A8(flat)) =
                    (allow_prefill_fast, &moe.shared_w13)
                {
                    sh_w13_done = try_dispatch_qwen4_cublaslt_int8_prefill(
                        &self.aot,
                        cublas,
                        &self.stream,
                        &mut self.arena,
                        allow_prefill_fast,
                        ct,
                        2 * shared_inter,
                        QWEN4_HIDDEN_SIZE,
                        mlp_in_ptr,
                        flat,
                        d_shared_gu.as_mut_ptr(),
                    )?;
                }
            }
            if !sh_w13_done {
                dispatch_dense_linear_with_prefill(
                    &self.aot,
                    cublas,
                    &self.stream,
                    &mut self.arena,
                    &self.int8_act_scratch,
                    self.num_sms,
                    self.decode_w8a8,
                    shared_humming_locks,
                    allow_prefill_fast,
                    ct,
                    2 * shared_inter,
                    QWEN4_HIDDEN_SIZE,
                    mlp_in_ptr,
                    &moe.shared_w13,
                    d_shared_gu.as_mut_ptr(),
                )?;
            }
            let mut sh_w2_done = false;
            if allow_prefill_fast {
                if let Some(w_sh2_f16) =
                    self.dual_fp16_dense.get(&(layer_idx, FP8_DENSE_SH_W2))
                {
                    self.aot.silu_and_mul_fp16(
                        d_shared_gu.as_ptr(),
                        d_shared_act.as_mut_ptr(),
                        ct as i64,
                        shared_inter as i32,
                        self.stream.raw(),
                    )?;
                    cublas.gemm_f16_row_major_nt_on_stream(
                        ct as i32,
                        QWEN4_HIDDEN_SIZE as i32,
                        shared_inter as i32,
                        1.0,
                        d_shared_act.as_ptr(),
                        w_sh2_f16.as_ptr(),
                        0.0,
                        d_shared_out.as_mut_ptr(),
                        &self.stream,
                    )?;
                    sh_w2_done = true;
                }
            }
            if !sh_w2_done {
                if let Some(w_sh2_fp8) =
                    self.native_fp8_dense.get(&(layer_idx, FP8_DENSE_SH_W2))
                {
                    self.aot.silu_and_mul_fp16(
                        d_shared_gu.as_ptr(),
                        d_shared_act.as_mut_ptr(),
                        ct as i64,
                        shared_inter as i32,
                        self.stream.raw(),
                    )?;
                    dispatch_native_fp8_prefill_gemm(
                        &self.aot,
                        cublas,
                        &self.stream,
                        &mut self.arena,
                        ct,
                        d_shared_act.as_ptr(),
                        w_sh2_fp8,
                        d_shared_out.as_mut_ptr(),
                    )?;
                    sh_w2_done = true;
                } else if let (true, DenseLinearWeight::Int8W8A8(w2_flat)) =
                    (allow_prefill_fast, &moe.shared_w2)
                {
                    if w2_flat.cublaslt_per_ch.is_some()
                        && ct >= 32
                        && cublas.is_int8_tensor_core_available()
                        && self.aot.has_quantize_per_row_i8_fp16()
                        && self.aot.has_dequant_i32_per_row_col_to_fp16()
                    {
                        self.aot.silu_and_mul_fp16(
                            d_shared_gu.as_ptr(),
                            d_shared_act.as_mut_ptr(),
                            ct as i64,
                            shared_inter as i32,
                            self.stream.raw(),
                        )?;
                        sh_w2_done = try_dispatch_qwen4_cublaslt_int8_prefill(
                            &self.aot,
                            cublas,
                            &self.stream,
                            &mut self.arena,
                            allow_prefill_fast,
                            ct,
                            QWEN4_HIDDEN_SIZE,
                            shared_inter,
                            d_shared_act.as_ptr(),
                            w2_flat,
                            d_shared_out.as_mut_ptr(),
                        )?;
                    }
                    if !sh_w2_done
                        && ct >= 32
                        && (shared_inter % INT8_GROUP_SIZE) == 0
                        && env_dense_int8_fused_prefill_enabled()
                        && self.aot.has_dense_prefill_int8_g128_fp16out_sm75()
                    {
                        self.aot.silu_and_mul_fp16(
                            d_shared_gu.as_ptr(),
                            d_shared_act.as_mut_ptr(),
                            ct as i64,
                            shared_inter as i32,
                            self.stream.raw(),
                        )?;
                        sh_w2_done = try_dispatch_qwen4_dense_int8_fused_prefill(
                            &self.aot,
                            &self.stream,
                            allow_prefill_fast,
                            ct,
                            QWEN4_HIDDEN_SIZE,
                            shared_inter,
                            d_shared_act.as_ptr(),
                            w2_flat,
                            d_shared_out.as_mut_ptr(),
                        )?;
                    }
                }
            }
            if sh_w2_done {
                // Handled via P0-3 native FP8 or cuBLASLt INT8 Prefill fast path!
            } else if let DenseLinearWeight::Int8W8A8(w2_flat) = &moe.shared_w2 {
                let use_fused_silu_i8 = (shared_inter % INT8_GROUP_SIZE) == 0
                    && (ct > 8
                        || self.decode_w8a8
                        || can_use_transposed_tc_int8_m2_8_for_mode(
                            &self.aot,
                            ct,
                            QWEN4_HIDDEN_SIZE,
                            shared_inter,
                            w2_flat.bs_is_humming_layout,
                            self.decode_w8a8,
                        ));
                if use_fused_silu_i8 {
                    let chunk_m =
                        int8_scratch_chunk_rows(self.int8_act_scratch.cap_elems, shared_inter);
                    if chunk_m > 0 {
                        let q_ptr = self.int8_act_scratch.q_buf.raw_mut_ptr() as *mut i8;
                        let s_ptr = self.int8_act_scratch.s_buf.raw_mut_ptr() as *mut f32;
                        let mut m_off = 0usize;
                        while m_off < ct {
                            let cm = (ct - m_off).min(chunk_m);
                            let gu_chunk = (d_shared_gu.as_ptr() as *const u8)
                                .add(m_off * (2 * shared_inter) * 2)
                                as *const c_void;
                            let out_chunk = (d_shared_out.as_mut_ptr() as *mut u8)
                                .add(m_off * QWEN4_HIDDEN_SIZE * 2)
                                as *mut c_void;
                            self.aot.silu_mul_to_int8_g128(
                                gu_chunk,
                                q_ptr,
                                s_ptr,
                                cm as i32,
                                shared_inter as i32,
                                self.stream.raw(),
                            )?;
                            dispatch_w8a8_int8_weight(
                                &self.aot,
                                &self.stream,
                                self.num_sms,
                                sk_locks_for_m(shared_humming_locks, cm),
                                cm,
                                QWEN4_HIDDEN_SIZE,
                                shared_inter,
                                q_ptr as *const i8,
                                s_ptr as *const f32,
                                w2_flat,
                                out_chunk,
                            )?;
                            m_off += cm;
                        }
                    } else {
                        let (q_ptr, s_ptr, act_mark) = acquire_int8_act_ptrs(
                            &self.int8_act_scratch,
                            &mut self.arena,
                            ct,
                            shared_inter,
                        )?;
                        let w2_res = (|| -> Result<()> {
                            self.aot.silu_mul_to_int8_g128(
                                d_shared_gu.as_ptr(),
                                q_ptr,
                                s_ptr,
                                ct as i32,
                                shared_inter as i32,
                                self.stream.raw(),
                            )?;
                            dispatch_w8a8_int8_weight(
                                &self.aot,
                                &self.stream,
                                self.num_sms,
                                sk_locks_for_m(shared_humming_locks, ct),
                                ct,
                                QWEN4_HIDDEN_SIZE,
                                shared_inter,
                                q_ptr as *const i8,
                                s_ptr as *const f32,
                                w2_flat,
                                d_shared_out.as_mut_ptr(),
                            )
                        })();
                        if let Some(m_ck) = act_mark {
                            self.arena.restore(m_ck);
                        }
                        w2_res?;
                    }
                } else {
                    self.aot.silu_and_mul_fp16(
                        d_shared_gu.as_ptr(),
                        d_shared_act.as_mut_ptr(),
                        ct as i64,
                        shared_inter as i32,
                        self.stream.raw(),
                    )?;
                    dispatch_dense_linear(
                        &self.aot,
                        cublas,
                        &self.stream,
                        &mut self.arena,
                        &self.int8_act_scratch,
                        self.num_sms,
                        self.decode_w8a8,
                        shared_humming_locks,
                        ct,
                        QWEN4_HIDDEN_SIZE,
                        shared_inter,
                        d_shared_act.as_ptr(),
                        &moe.shared_w2,
                        d_shared_out.as_mut_ptr(),
                    )?;
                }
            } else {
                self.aot.silu_and_mul_fp16(
                    d_shared_gu.as_ptr(),
                    d_shared_act.as_mut_ptr(),
                    ct as i64,
                    shared_inter as i32,
                    self.stream.raw(),
                )?;
                dispatch_dense_linear(
                    &self.aot,
                    cublas,
                    &self.stream,
                    &mut self.arena,
                    &self.int8_act_scratch,
                    self.num_sms,
                    self.decode_w8a8,
                    shared_humming_locks,
                    ct,
                    QWEN4_HIDDEN_SIZE,
                    shared_inter,
                    d_shared_act.as_ptr(),
                    &moe.shared_w2,
                    d_shared_out.as_mut_ptr(),
                )?;
            }

            if self.dump_layer_stats && !view.in_cuda_graph && self.rank == 0
                && layer_idx == 0 && total_tokens <= 128 && chunk_start + ct == total_tokens
            {
                self.dump_hidden_stats(
                    "layer0_shared_output", d_shared_out.as_ptr(), ct - 1,
                    QWEN4_HIDDEN_SIZE, total_tokens,
                )?;
            }

            if use_weighted_compact_scatter {
                // F02: Write `sigmoid(shared_gate) * shared_out` into `local_mlp_ptr` (num_local_experts=0),
                // then fuse weighted scatter-add directly from unweighted `d_w2_out` (0 `hc_pre_mix`!).
                self.aot.moe_scatter_add_shared_fp16(
                    d_shared_out.as_ptr(),
                    d_topk_ids.as_ptr() as *const i32,
                    d_shared_out.as_ptr(),
                    d_shared_gate_ptr,
                    local_mlp_ptr,
                    ct as i64,
                    1,
                    QWEN4_HIDDEN_SIZE as i32,
                    0,
                    0,
                    self.stream.raw(),
                )?;
                self.aot.moe_scatter_add_weighted_compact_fp16(
                    d_w2_out_ptr,
                    d_compact_weights.as_ptr() as *const f32,
                    d_compact_src_tokens.as_ptr() as *const i32,
                    local_mlp_ptr,
                    compact_cap as i32,
                    QWEN4_HIDDEN_SIZE as i32,
                    self.stream.raw(),
                )?;
            } else {
                // One writer per token/hidden element, FP32 reduction in original top-k order.
                self.aot.moe_scatter_add_compact_fp16(
                    d_w2_out_ptr,
                    d_token_compact_slots.as_ptr() as *const i32,
                    d_shared_out.as_ptr(),
                    d_shared_gate_ptr,
                    local_mlp_ptr,
                    ct as i64,
                    top_k as i32,
                    QWEN4_HIDDEN_SIZE as i32,
                    self.stream.raw(),
                )?;
            }
            prof_end_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on, t_moe_s, PROF_MOE_SHARED)?;

            self.arena.restore(cmark);
            chunk_start += ct;
        }
        Ok(())
    }
}
