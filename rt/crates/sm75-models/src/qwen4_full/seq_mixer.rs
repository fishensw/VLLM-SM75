use super::*;

impl Qwen4FullGpuRunner {
    /// Execute one layer's GDN or QSA sequence mixer (`d_block_in_ptr -> d_local_attn_out_ptr`).
    /// Shared verbatim between Decode/CUDA Graph, single-batch Prefill, and 2-microbatch Ping-Pong.
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn run_layer_seq_mixer(
        &mut self,
        cublas: &CublasHandle,
        layer_idx: usize,
        view: &StepView,
        eager: Option<&EagerHostMeta<'_>>,
        d_block_in_ptr: *const c_void,
        d_local_attn_out_ptr: *mut c_void,
        local_kv_share: Option<QsaLocalKvShare>,
    ) -> Result<()> {
        let total_tokens = view.total_tokens;
        let num_seqs = view.num_seqs;
        let humming_locks = self.humming_locks.raw_mut_ptr() as *mut i32;
        let prof_on = !view.in_cuda_graph && self.profiler.is_some();
        let allow_prefill_fast =
            !view.in_cuda_graph && view.has_prefill && is_prefill_fast_token_count(total_tokens);
        let kv_fmt = self.kv_dtype.aot_format_id();
        let kv_row_elems: i64 = match self.kv_dtype {
            KvCacheDType::Fp16 => 256,
            KvCacheDType::Fp8 => 256,
            KvCacheDType::Nvfp4 => 144,
        };
        let conv_is_prefill = if view.is_all_single_token { 0i32 } else { 1i32 };
        let conv_cu_ptr = if view.is_all_single_token {
            std::ptr::null()
        } else {
            view.d_cu_seqlens
        };
        let use_spec_state_kernels = self.max_spec_slots > 1
            && !view.has_prefill
            && view.max_seq_tokens <= self.max_spec_slots;
        let d_block_in = RawConstPtr(d_block_in_ptr);
        let d_local_attn_out = RawMutPtr(d_local_attn_out_ptr);
        // --- GDN or QSA Sequence Mixer (writes un-reduced `d_local_attn_out`) ---
        let seq_mark = self.arena.checkpoint();
        match self.layers[layer_idx].attn {
            AttentionBlockWeights::Gdn { gdn_idx, ref w } => {
                let t_gdn = prof_begin_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on)?;
                let q_h = self.gdn_q_heads;
                let v_h = self.gdn_v_heads;
                let conv_ch = self.gdn_conv_ch;
                let v_span = v_h * 128;

                let (d_qkv_ptr, d_z_ptr, d_a_ptr, d_b_ptr) = match &w.in_proj {
                    GdnInProjWeights::FusedFp16 { in_proj_all } => {
                        if total_tokens == 1 {
                            let total_out = conv_ch + v_span + 2 * v_h;
                            let d_all = self.arena.alloc(total_out * 2)?;
                            linear_f16_nt(
                                cublas,
                                &self.aot,
                                &self.stream,
                                1,
                                total_out,
                                QWEN4_HIDDEN_SIZE,
                                d_block_in.as_ptr(),
                                in_proj_all.as_ptr(),
                                d_all.as_mut_ptr(),
                            )?;
                            let base = d_all.as_ptr() as *const u8;
                            (
                                base as *const c_void,
                                base.add(conv_ch * 2) as *const c_void,
                                base.add((conv_ch + v_span) * 2) as *const c_void,
                                base.add((conv_ch + v_span + v_h) * 2) as *const c_void,
                            )
                        } else {
                            let d_qkv = self.arena.alloc(total_tokens * conv_ch * 2)?;
                            let d_z = self.arena.alloc(total_tokens * v_span * 2)?;
                            let d_a = self.arena.alloc(total_tokens * v_h * 2)?;
                            let d_b = self.arena.alloc(total_tokens * v_h * 2)?;
                            let w_base = in_proj_all.as_ptr() as *const u8;
                            let w_qkv = w_base as *const c_void;
                            let w_z =
                                w_base.add(conv_ch * QWEN4_HIDDEN_SIZE * 2) as *const c_void;
                            let w_a = w_base.add((conv_ch + v_span) * QWEN4_HIDDEN_SIZE * 2)
                                as *const c_void;
                            let w_b =
                                w_base.add((conv_ch + v_span + v_h) * QWEN4_HIDDEN_SIZE * 2)
                                    as *const c_void;

                            linear_f16_nt(
                                cublas,
                                &self.aot,
                                &self.stream,
                                total_tokens,
                                conv_ch,
                                QWEN4_HIDDEN_SIZE,
                                d_block_in.as_ptr(),
                                w_qkv,
                                d_qkv.as_mut_ptr(),
                            )?;
                            linear_f16_nt(
                                cublas,
                                &self.aot,
                                &self.stream,
                                total_tokens,
                                v_span,
                                QWEN4_HIDDEN_SIZE,
                                d_block_in.as_ptr(),
                                w_z,
                                d_z.as_mut_ptr(),
                            )?;
                            linear_f16_nt(
                                cublas,
                                &self.aot,
                                &self.stream,
                                total_tokens,
                                v_h,
                                QWEN4_HIDDEN_SIZE,
                                d_block_in.as_ptr(),
                                w_a,
                                d_a.as_mut_ptr(),
                            )?;
                            linear_f16_nt(
                                cublas,
                                &self.aot,
                                &self.stream,
                                total_tokens,
                                v_h,
                                QWEN4_HIDDEN_SIZE,
                                d_block_in.as_ptr(),
                                w_b,
                                d_b.as_mut_ptr(),
                            )?;
                            (d_qkv.as_ptr(), d_z.as_ptr(), d_a.as_ptr(), d_b.as_ptr())
                        }
                    }
                    GdnInProjWeights::FusedInt8 {
                        in_proj_qkvz,
                        in_proj_ab_fp16,
                    } => {
                        let (d_a_ptr, d_b_ptr) = if total_tokens == 1 {
                            let d_ab = self.arena.alloc(2 * v_h * 2)?;
                            linear_f16_nt(
                                cublas,
                                &self.aot,
                                &self.stream,
                                1,
                                2 * v_h,
                                QWEN4_HIDDEN_SIZE,
                                d_block_in.as_ptr(),
                                in_proj_ab_fp16.as_ptr(),
                                d_ab.as_mut_ptr(),
                            )?;
                            let base = d_ab.as_ptr() as *const u8;
                            (base as *const c_void, base.add(v_h * 2) as *const c_void)
                        } else {
                            let d_a = self.arena.alloc(total_tokens * v_h * 2)?;
                            let d_b = self.arena.alloc(total_tokens * v_h * 2)?;
                            let w_ab = in_proj_ab_fp16.as_ptr() as *const u8;
                            linear_f16_nt(
                                cublas,
                                &self.aot,
                                &self.stream,
                                total_tokens,
                                v_h,
                                QWEN4_HIDDEN_SIZE,
                                d_block_in.as_ptr(),
                                w_ab as *const c_void,
                                d_a.as_mut_ptr(),
                            )?;
                            linear_f16_nt(
                                cublas,
                                &self.aot,
                                &self.stream,
                                total_tokens,
                                v_h,
                                QWEN4_HIDDEN_SIZE,
                                d_block_in.as_ptr(),
                                w_ab.add(v_h * QWEN4_HIDDEN_SIZE * 2) as *const c_void,
                                d_b.as_mut_ptr(),
                            )?;
                            (d_a.as_ptr(), d_b.as_ptr())
                        };
                        if total_tokens == 1 {
                            if let (Some(w_qkv_fp8), Some(w_z_fp8)) = (
                                self.native_fp8_dense.get(&(layer_idx, FP8_DENSE_GDN_QKV)),
                                self.native_fp8_dense.get(&(layer_idx, FP8_DENSE_GDN_Z)),
                            ) {
                                let d_qkv = self.arena.alloc(conv_ch * 2)?;
                                let d_z = self.arena.alloc(v_span * 2)?;
                                dispatch_native_fp8_prefill_gemm(
                                    &self.aot,
                                    cublas,
                                    &self.stream,
                                    &mut self.arena,
                                    1,
                                    d_block_in.as_ptr(),
                                    w_qkv_fp8,
                                    d_qkv.as_mut_ptr(),
                                )?;
                                dispatch_native_fp8_prefill_gemm(
                                    &self.aot,
                                    cublas,
                                    &self.stream,
                                    &mut self.arena,
                                    1,
                                    d_block_in.as_ptr(),
                                    w_z_fp8,
                                    d_z.as_mut_ptr(),
                                )?;
                                (d_qkv.as_ptr(), d_z.as_ptr(), d_a_ptr, d_b_ptr)
                            } else {
                                let d_qkvz = self.arena.alloc((conv_ch + v_span) * 2)?;
                                dispatch_dense_linear(
                                    &self.aot,
                                    cublas,
                                    &self.stream,
                                    &mut self.arena,
                                    &self.int8_act_scratch,
                                    self.num_sms,
                                    self.decode_w8a8,
                                    humming_locks,
                                    1,
                                    conv_ch + v_span,
                                    QWEN4_HIDDEN_SIZE,
                                    d_block_in.as_ptr(),
                                    in_proj_qkvz,
                                    d_qkvz.as_mut_ptr(),
                                )?;
                                let base = d_qkvz.as_ptr() as *const u8;
                                (
                                    base as *const c_void,
                                    base.add(conv_ch * 2) as *const c_void,
                                    d_a_ptr,
                                    d_b_ptr,
                                )
                            }
                        } else {
                            let d_qkv = self.arena.alloc(total_tokens * conv_ch * 2)?;
                            let d_z = self.arena.alloc(total_tokens * v_span * 2)?;
                            // P0-3 native FP8 or P0-2/P0-3 cuBLASLt INT8 direct row-sliced GEMM:
                            // eliminates fused `d_qkvz` buffer AND 2x redundant `moe_gather`!
                            let mut direct_done = false;
                            if allow_prefill_fast {
                                if let (Some(w_qkv_f16), Some(w_z_f16)) = (
                                    self.dual_fp16_dense.get(&(layer_idx, FP8_DENSE_GDN_QKV)),
                                    self.dual_fp16_dense.get(&(layer_idx, FP8_DENSE_GDN_Z)),
                                ) {
                                    cublas.gemm_f16_row_major_nt_on_stream(
                                        total_tokens as i32,
                                        conv_ch as i32,
                                        QWEN4_HIDDEN_SIZE as i32,
                                        1.0,
                                        d_block_in.as_ptr(),
                                        w_qkv_f16.as_ptr(),
                                        0.0,
                                        d_qkv.as_mut_ptr(),
                                        &self.stream,
                                    )?;
                                    cublas.gemm_f16_row_major_nt_on_stream(
                                        total_tokens as i32,
                                        v_span as i32,
                                        QWEN4_HIDDEN_SIZE as i32,
                                        1.0,
                                        d_block_in.as_ptr(),
                                        w_z_f16.as_ptr(),
                                        0.0,
                                        d_z.as_mut_ptr(),
                                        &self.stream,
                                    )?;
                                    direct_done = true;
                                }
                            }
                            if !direct_done {
                                if let (Some(w_qkv_fp8), Some(w_z_fp8)) = (
                                    self.native_fp8_dense.get(&(layer_idx, FP8_DENSE_GDN_QKV)),
                                    self.native_fp8_dense.get(&(layer_idx, FP8_DENSE_GDN_Z)),
                                ) {
                                    dispatch_native_fp8_prefill_gemm(
                                        &self.aot,
                                        cublas,
                                        &self.stream,
                                        &mut self.arena,
                                        total_tokens,
                                        d_block_in.as_ptr(),
                                        w_qkv_fp8,
                                        d_qkv.as_mut_ptr(),
                                    )?;
                                    dispatch_native_fp8_prefill_gemm(
                                        &self.aot,
                                        cublas,
                                        &self.stream,
                                        &mut self.arena,
                                        total_tokens,
                                        d_block_in.as_ptr(),
                                        w_z_fp8,
                                        d_z.as_mut_ptr(),
                                    )?;
                                    direct_done = true;
                                } else if let (true, DenseLinearWeight::Int8W8A8(flat)) =
                                    (allow_prefill_fast, in_proj_qkvz)
                                {
                                    direct_done = try_dispatch_qwen4_cublaslt_int8_prefill_multi(
                                        &self.aot,
                                        cublas,
                                        &self.stream,
                                        &mut self.arena,
                                        allow_prefill_fast,
                                        total_tokens,
                                        QWEN4_HIDDEN_SIZE,
                                        d_block_in.as_ptr(),
                                        flat,
                                        &[
                                            (conv_ch, d_qkv.as_mut_ptr()),
                                            (v_span, d_z.as_mut_ptr()),
                                        ],
                                    )?;
                                }
                            }
                            if !direct_done {
                                let qkvz_mark = self.arena.checkpoint();
                                let d_qkvz =
                                    self.arena.alloc(total_tokens * (conv_ch + v_span) * 2)?;
                                let fused_res = (|| -> Result<()> {
                                    dispatch_dense_linear_with_prefill(
                                        &self.aot,
                                        cublas,
                                        &self.stream,
                                        &mut self.arena,
                                        &self.int8_act_scratch,
                                        self.num_sms,
                                        self.decode_w8a8,
                                        humming_locks,
                                        allow_prefill_fast,
                                        total_tokens,
                                        conv_ch + v_span,
                                        QWEN4_HIDDEN_SIZE,
                                        d_block_in.as_ptr(),
                                        in_proj_qkvz,
                                        d_qkvz.as_mut_ptr(),
                                    )?;
                                    self.gdn_qkvz_split_tbl.split_fp16(
                                        &self.aot,
                                        &self.runtime,
                                        &self.stream,
                                        d_qkvz.as_ptr(),
                                        d_qkv.as_mut_ptr(),
                                        d_z.as_mut_ptr(),
                                        total_tokens,
                                    )
                                })();
                                self.arena.restore(qkvz_mark);
                                fused_res?;
                            }
                            (d_qkv.as_ptr(), d_z.as_ptr(), d_a_ptr, d_b_ptr)
                        }
                    }
                    GdnInProjWeights::Split {
                        in_proj_qkv,
                        in_proj_z,
                        in_proj_ab_fp16,
                    } => {
                        let d_qkv = self.arena.alloc(total_tokens * conv_ch * 2)?;
                        let d_z = self.arena.alloc(total_tokens * v_span * 2)?;
                        let (d_a_ptr, d_b_ptr) = if total_tokens == 1 {
                            let d_ab = self.arena.alloc(2 * v_h * 2)?;
                            linear_f16_nt(
                                cublas,
                                &self.aot,
                                &self.stream,
                                1,
                                2 * v_h,
                                QWEN4_HIDDEN_SIZE,
                                d_block_in.as_ptr(),
                                in_proj_ab_fp16.as_ptr(),
                                d_ab.as_mut_ptr(),
                            )?;
                            let base = d_ab.as_ptr() as *const u8;
                            (base as *const c_void, base.add(v_h * 2) as *const c_void)
                        } else {
                            let d_a = self.arena.alloc(total_tokens * v_h * 2)?;
                            let d_b = self.arena.alloc(total_tokens * v_h * 2)?;
                            let w_ab = in_proj_ab_fp16.as_ptr() as *const u8;
                            linear_f16_nt(
                                cublas,
                                &self.aot,
                                &self.stream,
                                total_tokens,
                                v_h,
                                QWEN4_HIDDEN_SIZE,
                                d_block_in.as_ptr(),
                                w_ab as *const c_void,
                                d_a.as_mut_ptr(),
                            )?;
                            linear_f16_nt(
                                cublas,
                                &self.aot,
                                &self.stream,
                                total_tokens,
                                v_h,
                                QWEN4_HIDDEN_SIZE,
                                d_block_in.as_ptr(),
                                w_ab.add(v_h * QWEN4_HIDDEN_SIZE * 2) as *const c_void,
                                d_b.as_mut_ptr(),
                            )?;
                            (d_a.as_ptr(), d_b.as_ptr())
                        };
                        // Quantize `d_block_in` ONCE per M-chunk when `M > 8 || decode_w8a8` or
                        // `M in 2..=8` with W2 `§11r` Transposed TC IMMA INT8 Group128; on Prefill,
                        // prefer Contract C-201.3 fused dense INT8-g128 -> FP16 (zero act quant!).
                        let gdn_split_fused_prefill = allow_prefill_fast
                            && env_dense_int8_fused_prefill_enabled()
                            && self.aot.has_dense_prefill_int8_g128_fp16out_sm75()
                            && (in_proj_qkv.is_int8() || in_proj_z.is_int8());
                        let gdn_use_prequant = total_tokens > 8
                            || self.decode_w8a8
                            || ((2..=8).contains(&total_tokens)
                                && self.aot.has_transposed_tc_gemm());
                        if gdn_split_fused_prefill {
                            dispatch_dense_linear_with_prefill(
                                &self.aot,
                                cublas,
                                &self.stream,
                                &mut self.arena,
                                &self.int8_act_scratch,
                                self.num_sms,
                                self.decode_w8a8,
                                humming_locks,
                                allow_prefill_fast,
                                total_tokens,
                                conv_ch,
                                QWEN4_HIDDEN_SIZE,
                                d_block_in.as_ptr(),
                                in_proj_qkv,
                                d_qkv.as_mut_ptr(),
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
                                allow_prefill_fast,
                                total_tokens,
                                v_span,
                                QWEN4_HIDDEN_SIZE,
                                d_block_in.as_ptr(),
                                in_proj_z,
                                d_z.as_mut_ptr(),
                            )?;
                        } else if gdn_use_prequant
                            && (in_proj_qkv.is_w8a8() || in_proj_z.is_w8a8())
                        {
                            let chunk_m = int8_scratch_chunk_rows(
                                self.int8_act_scratch.cap_elems,
                                QWEN4_HIDDEN_SIZE,
                            );
                            if chunk_m > 0 {
                                let q_ptr = self.int8_act_scratch.q_buf.raw_mut_ptr() as *mut i8;
                                let s_ptr = self.int8_act_scratch.s_buf.raw_mut_ptr() as *mut f32;
                                let mut m_off = 0usize;
                                while m_off < total_tokens {
                                    let cm = (total_tokens - m_off).min(chunk_m);
                                    let a_chunk = (d_block_in.as_ptr() as *const u8)
                                        .add(m_off * QWEN4_HIDDEN_SIZE * 2)
                                        as *const c_void;
                                    let qkv_chunk = (d_qkv.as_mut_ptr() as *mut u8)
                                        .add(m_off * conv_ch * 2)
                                        as *mut c_void;
                                    let z_chunk = (d_z.as_mut_ptr() as *mut u8)
                                        .add(m_off * v_span * 2)
                                        as *mut c_void;
                                    if cm > 8
                                        || self.decode_w8a8
                                        || ((2..=8).contains(&cm)
                                            && self.aot.has_transposed_tc_gemm())
                                    {
                                        self.aot.quantize_dynamic_group128_fp16_to_int8(
                                            a_chunk,
                                            q_ptr,
                                            s_ptr,
                                            cm as i32,
                                            QWEN4_HIDDEN_SIZE as i32,
                                            self.stream.raw(),
                                        )?;
                                    }
                                    dispatch_dense_prequant(
                                        &self.aot,
                                        cublas,
                                        &self.stream,
                                        self.num_sms,
                                        self.decode_w8a8,
                                        humming_locks,
                                        cm,
                                        conv_ch,
                                        QWEN4_HIDDEN_SIZE,
                                        a_chunk,
                                        q_ptr as *const i8,
                                        s_ptr as *const f32,
                                        in_proj_qkv,
                                        qkv_chunk,
                                    )?;
                                    dispatch_dense_prequant(
                                        &self.aot,
                                        cublas,
                                        &self.stream,
                                        self.num_sms,
                                        self.decode_w8a8,
                                        humming_locks,
                                        cm,
                                        v_span,
                                        QWEN4_HIDDEN_SIZE,
                                        a_chunk,
                                        q_ptr as *const i8,
                                        s_ptr as *const f32,
                                        in_proj_z,
                                        z_chunk,
                                    )?;
                                    m_off += cm;
                                }
                            } else {
                                let (q_ptr, s_ptr, act_mark) = acquire_int8_act_ptrs(
                                    &self.int8_act_scratch,
                                    &mut self.arena,
                                    total_tokens,
                                    QWEN4_HIDDEN_SIZE,
                                )?;
                                let proj_res = (|| -> Result<()> {
                                    self.aot.quantize_dynamic_group128_fp16_to_int8(
                                        d_block_in.as_ptr(),
                                        q_ptr,
                                        s_ptr,
                                        total_tokens as i32,
                                        QWEN4_HIDDEN_SIZE as i32,
                                        self.stream.raw(),
                                    )?;
                                    dispatch_dense_prequant(
                                        &self.aot,
                                        cublas,
                                        &self.stream,
                                        self.num_sms,
                                        self.decode_w8a8,
                                        humming_locks,
                                        total_tokens,
                                        conv_ch,
                                        QWEN4_HIDDEN_SIZE,
                                        d_block_in.as_ptr(),
                                        q_ptr as *const i8,
                                        s_ptr as *const f32,
                                        in_proj_qkv,
                                        d_qkv.as_mut_ptr(),
                                    )?;
                                    dispatch_dense_prequant(
                                        &self.aot,
                                        cublas,
                                        &self.stream,
                                        self.num_sms,
                                        self.decode_w8a8,
                                        humming_locks,
                                        total_tokens,
                                        v_span,
                                        QWEN4_HIDDEN_SIZE,
                                        d_block_in.as_ptr(),
                                        q_ptr as *const i8,
                                        s_ptr as *const f32,
                                        in_proj_z,
                                        d_z.as_mut_ptr(),
                                    )
                                })();
                                if let Some(m_ck) = act_mark {
                                    self.arena.restore(m_ck);
                                }
                                proj_res?;
                            }
                        } else {
                            dispatch_dense_prequant(
                                &self.aot,
                                cublas,
                                &self.stream,
                                self.num_sms,
                                self.decode_w8a8,
                                humming_locks,
                                total_tokens,
                                conv_ch,
                                QWEN4_HIDDEN_SIZE,
                                d_block_in.as_ptr(),
                                std::ptr::null(),
                                std::ptr::null(),
                                in_proj_qkv,
                                d_qkv.as_mut_ptr(),
                            )?;
                            dispatch_dense_prequant(
                                &self.aot,
                                cublas,
                                &self.stream,
                                self.num_sms,
                                self.decode_w8a8,
                                humming_locks,
                                total_tokens,
                                v_span,
                                QWEN4_HIDDEN_SIZE,
                                d_block_in.as_ptr(),
                                std::ptr::null(),
                                std::ptr::null(),
                                in_proj_z,
                                d_z.as_mut_ptr(),
                            )?;
                        }
                        (d_qkv.as_ptr(), d_z.as_ptr(), d_a_ptr, d_b_ptr)
                    }
                };

                let use_gdn_fused_conv_l2 = allow_prefill_fast
                    && !use_spec_state_kernels
                    && env_gdn_fused_conv_l2_enabled()
                    && self.aot.has_gdn_conv1d_split_l2norm_fp16();
                let d_q = self.arena.alloc(total_tokens * q_h * 128 * 2)?;
                let d_k = self.arena.alloc(total_tokens * q_h * 128 * 2)?;
                let d_v = self.arena.alloc(total_tokens * v_span * 2)?;
                let d_g = self.arena.alloc_typed::<f32>(total_tokens * v_h)?;
                let d_beta = self.arena.alloc_typed::<f32>(total_tokens * v_h)?;
                let d_o_raw = self.arena.alloc(total_tokens * v_span * 2)?;
                let d_o_gated = self.arena.alloc(total_tokens * v_span * 2)?;

                let gdn_pool = &self.gdn_pools[gdn_idx];

                // Pool3 mid-chunk GDN Conv checkpoint capture BEFORE causal conv overwrites `conv_state`.
                if let Some(em) = eager {
                    if gdn_idx < self.pool3_bank.gdn_conv.len() {
                        let row_bytes = conv_ch * 2;
                        let st3_bytes = 3 * row_bytes;
                        let wide_bytes = self.gdn_conv_state_len * row_bytes;
                        let conv_ckpt_ptr = self.pool3_bank.gdn_conv[gdn_idx].raw_mut_ptr() as *mut u8;
                        for s in 0..num_seqs {
                            let rel = em.h_mid_ckpt_rel_offsets.get(s).copied().unwrap_or(-1);
                            let cslot = em.h_mid_ckpt_slots.get(s).copied().unwrap_or(-1);
                            if rel > 0 && cslot >= 0 && (cslot as usize) < self.pool3_bank.capacity_slots {
                                let rel_u = rel as usize;
                                let seq_base = em.h_cu_seqlens[s] as usize;
                                let live_slot = em.h_state_indices[s] as usize;
                                let prev = em.h_prev_accepted_slots[s] as usize;
                                let dst_base = conv_ckpt_ptr.add((cslot as usize) * st3_bytes);
                                if rel_u >= 3 {
                                    let src = (d_qkv_ptr as *const u8)
                                        .add((seq_base + rel_u - 3) * row_bytes)
                                        as *const c_void;
                                    self.runtime.memcpy_d2d_async(
                                        dst_base as *mut c_void,
                                        src,
                                        st3_bytes,
                                        &self.stream,
                                    )?;
                                } else {
                                    let keep_old = 3 - rel_u;
                                    let old_src = (gdn_pool.conv_state.as_ptr() as *const u8)
                                        .add(live_slot * wide_bytes + (prev + rel_u) * row_bytes)
                                        as *const c_void;
                                    self.runtime.memcpy_d2d_async(
                                        dst_base as *mut c_void,
                                        old_src,
                                        keep_old * row_bytes,
                                        &self.stream,
                                    )?;
                                    let new_src = (d_qkv_ptr as *const u8)
                                        .add(seq_base * row_bytes)
                                        as *const c_void;
                                    self.runtime.memcpy_d2d_async(
                                        dst_base.add(keep_old * row_bytes) as *mut c_void,
                                        new_src,
                                        rel_u * row_bytes,
                                        &self.stream,
                                    )?;
                                }
                            }
                        }
                    }
                }

                // Contract C-106: Fused GDN Conv1D + Split Q/K/V + L2Norm on Prefill
                // (`SM75_GDN_FUSED_CONV_L2=1`, default ON), skipping `d_conv_qkv` HBM round-trip!
                // Decode & CUDA Graph stay 100% on the unchanged two-kernel path below.
                let mut gdn_fused_conv_done = false;
                if use_gdn_fused_conv_l2 {
                    let fconv_mark = self.arena.checkpoint();
                    let fused_res = if self.max_spec_slots > 1 {
                        let row_bytes = conv_ch * 2;
                        let st3_bytes = 3 * row_bytes;
                        let wide_bytes = self.gdn_conv_state_len * row_bytes;
                        let d_tmp_c = self.arena.alloc(num_seqs * st3_bytes)?;
                        let em = eager.expect("eager host meta required for fused prefill conv");
                        for s in 0..num_seqs {
                            let slot = em.h_state_indices[s] as usize;
                            let prev = em.h_prev_accepted_slots[s] as usize;
                            let src = (gdn_pool.conv_state.as_ptr() as *const u8)
                                .add(slot * wide_bytes + prev * row_bytes)
                                as *const c_void;
                            let dst = (d_tmp_c.as_mut_ptr() as *mut u8).add(s * st3_bytes)
                                as *mut c_void;
                            self.runtime
                                .memcpy_d2d_async(dst, src, st3_bytes, &self.stream)?;
                        }
                        let r = self.aot.gdn_conv1d_split_l2norm_fp16(
                            d_qkv_ptr,
                            w.conv1d.as_ptr(),
                            std::ptr::null(),
                            d_tmp_c.as_mut_ptr(),
                            view.d_cu_seqlens,
                            std::ptr::null(),
                            d_q.as_mut_ptr(),
                            d_k.as_mut_ptr(),
                            d_v.as_mut_ptr(),
                            num_seqs as i32,
                            total_tokens as i32,
                            q_h as i32,
                            v_h as i32,
                            128,
                            4,
                            QWEN4_RMS_EPS,
                            self.stream.raw(),
                        );
                        if r.is_ok() {
                            for s in 0..num_seqs {
                                let slot = em.h_state_indices[s] as usize;
                                let src = (d_tmp_c.as_ptr() as *const u8).add(s * st3_bytes)
                                    as *const c_void;
                                let dst = (gdn_pool.conv_state.raw_mut_ptr() as *mut u8)
                                    .add(slot * wide_bytes)
                                    as *mut c_void;
                                self.runtime
                                    .memcpy_d2d_async(dst, src, st3_bytes, &self.stream)?;
                            }
                        }
                        r
                    } else {
                        self.aot.gdn_conv1d_split_l2norm_fp16(
                            d_qkv_ptr,
                            w.conv1d.as_ptr(),
                            std::ptr::null(),
                            gdn_pool.conv_state.raw_mut_ptr(),
                            view.d_cu_seqlens,
                            view.d_state_indices,
                            d_q.as_mut_ptr(),
                            d_k.as_mut_ptr(),
                            d_v.as_mut_ptr(),
                            num_seqs as i32,
                            total_tokens as i32,
                            q_h as i32,
                            v_h as i32,
                            128,
                            4,
                            QWEN4_RMS_EPS,
                            self.stream.raw(),
                        )
                    };
                    self.arena.restore(fconv_mark);
                    match fused_res {
                        Ok(()) => gdn_fused_conv_done = true,
                        Err(Sm75Error::AotKernel {
                            status: SM75_ERR_UNSUPPORTED,
                            ..
                        }) => {}
                        Err(err) => return Err(err),
                    }
                }

                if !gdn_fused_conv_done {
                    let conv_mark = self.arena.checkpoint();
                    let d_conv_qkv = self.arena.alloc(total_tokens * conv_ch * 2)?;
                    // Causal Conv1D (spec ring vs prefill staging vs standard).
                    if use_spec_state_kernels {
                        self.aot.gdn_causal_conv1d_spec_fp16(
                            d_qkv_ptr,
                            w.conv1d.as_ptr(),
                            std::ptr::null(),
                            gdn_pool.conv_state.raw_mut_ptr(),
                            view.d_state_indices,
                            view.d_prev_accepted_slots,
                            view.d_cu_seqlens,
                            d_conv_qkv.as_mut_ptr(),
                            num_seqs as i32,
                            0,
                            conv_ch as i32,
                            4,
                            self.gdn_conv_state_len as i32,
                            1,
                            self.stream.raw(),
                        )?;
                    } else if self.max_spec_slots > 1 {
                        let row_bytes = conv_ch * 2;
                        let st3_bytes = 3 * row_bytes;
                        let wide_bytes = self.gdn_conv_state_len * row_bytes;
                        let d_tmp_c = self.arena.alloc(num_seqs * st3_bytes)?;
                        let em = eager.expect("eager host meta required for long prefill conv");
                        for s in 0..num_seqs {
                            let slot = em.h_state_indices[s] as usize;
                            let prev = em.h_prev_accepted_slots[s] as usize;
                            let src = (gdn_pool.conv_state.as_ptr() as *const u8)
                                .add(slot * wide_bytes + prev * row_bytes)
                                as *const c_void;
                            let dst = (d_tmp_c.as_mut_ptr() as *mut u8).add(s * st3_bytes)
                                as *mut c_void;
                            self.runtime
                                .memcpy_d2d_async(dst, src, st3_bytes, &self.stream)?;
                        }
                        self.aot.gdn_causal_conv1d_fp16(
                            d_qkv_ptr,
                            w.conv1d.as_ptr(),
                            std::ptr::null(),
                            d_tmp_c.as_mut_ptr(),
                            std::ptr::null(),
                            d_conv_qkv.as_mut_ptr(),
                            total_tokens as i32,
                            conv_ch as i32,
                            4,
                            1,
                            1,
                            view.d_cu_seqlens,
                            self.stream.raw(),
                        )?;
                        for s in 0..num_seqs {
                            let slot = em.h_state_indices[s] as usize;
                            let src = (d_tmp_c.as_ptr() as *const u8).add(s * st3_bytes)
                                as *const c_void;
                            let dst = (gdn_pool.conv_state.raw_mut_ptr() as *mut u8)
                                .add(slot * wide_bytes)
                                as *mut c_void;
                            self.runtime
                                .memcpy_d2d_async(dst, src, st3_bytes, &self.stream)?;
                        }
                    } else {
                        self.aot.gdn_causal_conv1d_fp16(
                            d_qkv_ptr,
                            w.conv1d.as_ptr(),
                            std::ptr::null(),
                            gdn_pool.conv_state.raw_mut_ptr(),
                            view.d_state_indices,
                            d_conv_qkv.as_mut_ptr(),
                            total_tokens as i32,
                            conv_ch as i32,
                            4,
                            1,
                            conv_is_prefill,
                            conv_cu_ptr,
                            self.stream.raw(),
                        )?;
                    }

                    self.aot.gdn_split_l2norm_fp16(
                        d_conv_qkv.as_ptr(),
                        d_q.as_mut_ptr(),
                        d_k.as_mut_ptr(),
                        d_v.as_mut_ptr(),
                        total_tokens as i64,
                        q_h as i32,
                        v_h as i32,
                        128,
                        QWEN4_RMS_EPS,
                        self.stream.raw(),
                    )?;
                    self.arena.restore(conv_mark);
                }

                self.aot.gdn_fused_sigmoid_gating(
                    d_a_ptr,
                    d_b_ptr,
                    w.a_log.as_ptr() as *const f32,
                    w.dt_bias.as_ptr() as *const f32,
                    d_g.as_mut_ptr() as *mut f32,
                    d_beta.as_mut_ptr() as *mut f32,
                    total_tokens as i64,
                    v_h as i32,
                    self.stream.raw(),
                )?;

                let scale = 1.0f32 / (128.0f32).sqrt();
                let ssm_per_slot_elems = self.max_spec_slots * v_h * 128 * 128;
                let has_mid_ckpt = eager.is_some_and(|em| {
                    em.h_mid_ckpt_rel_offsets
                        .iter()
                        .zip(em.h_mid_ckpt_slots.iter())
                        .any(|(&o, &s)| o > 0 && s >= 0)
                });
                let mid_ckpt_all_chunk64 = !has_mid_ckpt
                    || eager.is_some_and(|em| {
                        em.h_mid_ckpt_rel_offsets
                            .iter()
                            .zip(em.h_mid_ckpt_slots.iter())
                            .all(|(&o, &s)| o <= 0 || s < 0 || (o % 64) == 0)
                    });

                if !view.in_cuda_graph
                    && !view.is_spec_verify
                    && view.max_seq_tokens >= 64
                    && total_tokens >= 64
                    && mid_ckpt_all_chunk64
                {
                    // F04: 4-Kernel WY Fused GDN Prefill (`has_gdn_wy_prefill()`) or legacy
                    // Wave-1 `gdn_chunk.cu` prefill + Pool3 export!
                    let em = eager.expect("eager host meta required for chunked GDN");
                    let nt_total: usize = (0..num_seqs)
                        .map(|s| {
                            let sl = (em.h_cu_seqlens[s + 1] - em.h_cu_seqlens[s]).max(0)
                                as usize;
                            sl.div_ceil(64)
                        })
                        .sum();
                    let gdn_cmark = self.arena.checkpoint();
                    let one_ssm_bytes = v_h * 128 * 128 * 4;
                    let slot_ssm_bytes = self.max_spec_slots * one_ssm_bytes;

                    let use_gdn_wy_2cta = !view.in_cuda_graph
                        && view.has_prefill
                        && env_gdn_wy_2cta_enabled()
                        && self.aot.has_gdn_wy_2cta_prefill();
                    if use_gdn_wy_2cta || self.aot.has_gdn_wy_prefill() {
                        let d_g_cumsum = self.arena.alloc_typed::<f32>(total_tokens * v_h)?;
                        let d_a_bar = self.arena.alloc(total_tokens * v_h * 64 * 2)?;
                        let d_p_mat = self.arena.alloc(total_tokens * v_h * 64 * 2)?;

                        if use_gdn_wy_2cta {
                            self.aot.gdn_wy_prep_ap_2cta_sm75(
                                d_q.as_ptr(),
                                d_k.as_ptr(),
                                d_beta.as_ptr() as *const f32,
                                d_g.as_ptr() as *const f32,
                                d_g_cumsum.as_mut_ptr() as *mut f32,
                                d_a_bar.as_mut_ptr(),
                                d_p_mat.as_mut_ptr(),
                                view.d_cu_seqlens,
                                std::ptr::null(),
                                total_tokens as i32,
                                num_seqs as i32,
                                nt_total as i32,
                                v_h as i32,
                                q_h as i32,
                                self.stream.raw(),
                            )?;
                        } else {
                            self.aot.gdn_wy_prep_ap_fp16(
                                d_q.as_ptr(),
                                d_k.as_ptr(),
                                d_beta.as_ptr() as *const f32,
                                d_g.as_ptr() as *const f32,
                                d_g_cumsum.as_mut_ptr() as *mut f32,
                                d_a_bar.as_mut_ptr(),
                                d_p_mat.as_mut_ptr(),
                                view.d_cu_seqlens,
                                std::ptr::null(),
                                total_tokens as i32,
                                num_seqs as i32,
                                nt_total as i32,
                                v_h as i32,
                                q_h as i32,
                                self.stream.raw(),
                            )?;
                        }

                        let all_prev_zero = em.h_prev_accepted_slots[..num_seqs]
                            .iter()
                            .all(|&p| p == 0);
                        let (h0_ptr, ht_ptr, st_idx_ptr, st_stride_elems, need_scatter) =
                            if all_prev_zero {
                                (
                                    gdn_pool.ssm_state.as_ptr() as *const f32,
                                    gdn_pool.ssm_state.raw_mut_ptr() as *mut f32,
                                    view.d_state_indices,
                                    (slot_ssm_bytes / 4) as i64,
                                    false,
                                )
                            } else if num_seqs == 1 {
                                let slot0 = em.h_state_indices[0] as usize;
                                let prev0 = em.h_prev_accepted_slots[0] as usize;
                                (
                                    (gdn_pool.ssm_state.as_ptr() as *const u8)
                                        .add(slot0 * slot_ssm_bytes + prev0 * one_ssm_bytes)
                                        as *const f32,
                                    (gdn_pool.ssm_state.raw_mut_ptr() as *mut u8)
                                        .add(slot0 * slot_ssm_bytes)
                                        as *mut f32,
                                    std::ptr::null(),
                                    (one_ssm_bytes / 4) as i64,
                                    false,
                                )
                            } else {
                                let d_h_pack = self.arena.alloc(num_seqs * one_ssm_bytes)?;
                                for s in 0..num_seqs {
                                    let slot = em.h_state_indices[s] as usize;
                                    let prev = em.h_prev_accepted_slots[s] as usize;
                                    self.runtime.memcpy_d2d_async(
                                        (d_h_pack.as_mut_ptr() as *mut u8)
                                            .add(s * one_ssm_bytes)
                                            as *mut c_void,
                                        (gdn_pool.ssm_state.as_ptr() as *const u8)
                                            .add(slot * slot_ssm_bytes + prev * one_ssm_bytes)
                                            as *const c_void,
                                        one_ssm_bytes,
                                        &self.stream,
                                    )?;
                                }
                                (
                                    d_h_pack.as_ptr() as *const f32,
                                    d_h_pack.as_mut_ptr() as *mut f32,
                                    std::ptr::null(),
                                    (one_ssm_bytes / 4) as i64,
                                    true,
                                )
                            };

                        let (chunk_ckpt_ptr, chunk_ckpt_offs_ptr) = if has_mid_ckpt {
                            let d_ck_tmp = self.arena.alloc(num_seqs * one_ssm_bytes)?;
                            let d_ck_offs = self.arena.alloc_typed::<i32>(num_seqs)?;
                            self.runtime.memcpy_h2d_async(
                                d_ck_offs.as_mut_ptr(),
                                bytemuck::cast_slice(&em.h_mid_ckpt_rel_offsets[..num_seqs]),
                                &self.stream,
                            )?;
                            (
                                d_ck_tmp.as_mut_ptr() as *mut f32,
                                d_ck_offs.as_ptr() as *const i32,
                            )
                        } else {
                            (std::ptr::null_mut(), std::ptr::null())
                        };

                        if use_gdn_wy_2cta {
                            self.aot.gdn_wy_recurrent_o_2cta_sm75(
                                d_q.as_ptr(),
                                d_k.as_ptr(),
                                d_v.as_ptr(),
                                d_a_bar.as_ptr(),
                                d_p_mat.as_ptr(),
                                d_g_cumsum.as_ptr() as *const f32,
                                h0_ptr,
                                d_o_raw.as_mut_ptr(),
                                ht_ptr,
                                view.d_cu_seqlens,
                                st_idx_ptr,
                                chunk_ckpt_ptr,
                                chunk_ckpt_offs_ptr,
                                st_stride_elems,
                                scale,
                                total_tokens as i32,
                                num_seqs as i32,
                                v_h as i32,
                                q_h as i32,
                                128,
                                0,
                                self.stream.raw(),
                            )?;
                        } else {
                            self.aot.gdn_wy_recurrent_o_fp16(
                                d_q.as_ptr(),
                                d_k.as_ptr(),
                                d_v.as_ptr(),
                                d_a_bar.as_ptr(),
                                d_p_mat.as_ptr(),
                                d_g_cumsum.as_ptr() as *const f32,
                                h0_ptr,
                                d_o_raw.as_mut_ptr(),
                                ht_ptr,
                                view.d_cu_seqlens,
                                st_idx_ptr,
                                chunk_ckpt_ptr,
                                chunk_ckpt_offs_ptr,
                                st_stride_elems,
                                scale,
                                total_tokens as i32,
                                num_seqs as i32,
                                v_h as i32,
                                q_h as i32,
                                128,
                                0,
                                self.stream.raw(),
                            )?;
                        }

                        if has_mid_ckpt && gdn_idx < self.pool3_bank.gdn_ssm.len() {
                            for s in 0..num_seqs {
                                let rel = em.h_mid_ckpt_rel_offsets[s];
                                let cslot = em.h_mid_ckpt_slots[s];
                                if rel > 0
                                    && cslot >= 0
                                    && (cslot as usize) < self.pool3_bank.capacity_slots
                                {
                                    self.runtime.memcpy_d2d_async(
                                        (self.pool3_bank.gdn_ssm[gdn_idx].raw_mut_ptr()
                                            as *mut u8)
                                            .add((cslot as usize) * one_ssm_bytes)
                                            as *mut c_void,
                                        (chunk_ckpt_ptr as *const u8).add(s * one_ssm_bytes)
                                            as *const c_void,
                                        one_ssm_bytes,
                                        &self.stream,
                                    )?;
                                }
                            }
                        }

                        if need_scatter {
                            for s in 0..num_seqs {
                                let slot = em.h_state_indices[s] as usize;
                                self.runtime.memcpy_d2d_async(
                                    (gdn_pool.ssm_state.raw_mut_ptr() as *mut u8)
                                        .add(slot * slot_ssm_bytes)
                                        as *mut c_void,
                                    (ht_ptr as *const u8).add(s * one_ssm_bytes)
                                        as *const c_void,
                                    one_ssm_bytes,
                                    &self.stream,
                                )?;
                            }
                        }
                    } else {
                        let d_g_cumsum = self.arena.alloc_typed::<f32>(total_tokens * v_h)?;
                        let d_chunk_indices =
                            self.arena.alloc_typed::<i32>(2 * nt_total.max(1))?;
                        let d_chunk_offsets = self.arena.alloc_typed::<i32>(num_seqs + 1)?;
                        let d_w = self.arena.alloc(total_tokens * v_span * 2)?;
                        let d_u = self.arena.alloc(total_tokens * v_span * 2)?;
                        let d_v_new = self.arena.alloc(total_tokens * v_span * 2)?;
                        let d_h_chunks =
                            self.arena.alloc(nt_total.max(1) * v_h * 128 * 128 * 2)?;

                        self.aot.gdn_chunk_local_cumsum_fp32(
                            d_g.as_ptr() as *const f32,
                            d_g_cumsum.as_mut_ptr() as *mut f32,
                            view.d_cu_seqlens,
                            d_chunk_indices.as_mut_ptr() as *mut i32,
                            d_chunk_offsets.as_mut_ptr() as *mut i32,
                            total_tokens as i32,
                            num_seqs as i32,
                            v_h as i32,
                            nt_total as i32,
                            self.stream.raw(),
                        )?;

                        self.aot.gdn_wu_fp16(
                            d_k.as_ptr(),
                            d_v.as_ptr(),
                            d_beta.as_ptr(),
                            d_g_cumsum.as_ptr(),
                            d_w.as_mut_ptr(),
                            d_u.as_mut_ptr(),
                            view.d_cu_seqlens as *const c_void,
                            d_chunk_indices.as_ptr(),
                            nt_total as i32,
                            total_tokens as i32,
                            v_h as i32,
                            q_h as i32,
                            self.stream.raw(),
                        )?;

                        let (h0_ptr, ht_ptr, need_scatter) = if num_seqs == 1 {
                            let slot0 = em.h_state_indices[0] as usize;
                            let prev0 = em.h_prev_accepted_slots[0] as usize;
                            let src = (gdn_pool.ssm_state.raw_mut_ptr() as *mut u8)
                                .add(slot0 * slot_ssm_bytes + prev0 * one_ssm_bytes)
                                as *mut c_void;
                            let dst = (gdn_pool.ssm_state.raw_mut_ptr() as *mut u8)
                                .add(slot0 * slot_ssm_bytes)
                                as *mut c_void;
                            (src as *const c_void, dst, false)
                        } else {
                            let d_h_pack = self.arena.alloc(num_seqs * one_ssm_bytes)?;
                            for s in 0..num_seqs {
                                let slot = em.h_state_indices[s] as usize;
                                let prev = em.h_prev_accepted_slots[s] as usize;
                                let src = (gdn_pool.ssm_state.as_ptr() as *const u8)
                                    .add(slot * slot_ssm_bytes + prev * one_ssm_bytes)
                                    as *const c_void;
                                let dst = (d_h_pack.as_mut_ptr() as *mut u8)
                                    .add(s * one_ssm_bytes)
                                    as *mut c_void;
                                self.runtime.memcpy_d2d_async(
                                    dst,
                                    src,
                                    one_ssm_bytes,
                                    &self.stream,
                                )?;
                            }
                            (d_h_pack.as_ptr(), d_h_pack.as_mut_ptr(), true)
                        };

                        let (chunk_ckpt_ptr, chunk_ckpt_offs_ptr) = if has_mid_ckpt {
                            let d_ck_tmp = self.arena.alloc(num_seqs * one_ssm_bytes)?;
                            let d_ck_offs = self.arena.alloc_typed::<i32>(num_seqs)?;
                            self.runtime.memcpy_h2d_async(
                                d_ck_offs.as_mut_ptr(),
                                bytemuck::cast_slice(&em.h_mid_ckpt_rel_offsets[..num_seqs]),
                                &self.stream,
                            )?;
                            (d_ck_tmp.as_mut_ptr(), d_ck_offs.as_ptr() as *const c_void)
                        } else {
                            (std::ptr::null_mut(), std::ptr::null())
                        };

                        self.aot.gdn_h_fp16(
                            d_k.as_ptr(),
                            d_w.as_ptr(),
                            d_u.as_ptr(),
                            d_g_cumsum.as_ptr(),
                            h0_ptr,
                            d_h_chunks.as_mut_ptr(),
                            d_v_new.as_mut_ptr(),
                            ht_ptr,
                            view.d_cu_seqlens as *const c_void,
                            d_chunk_offsets.as_ptr(),
                            chunk_ckpt_ptr,
                            chunk_ckpt_offs_ptr,
                            0,
                            num_seqs as i32,
                            total_tokens as i32,
                            v_h as i32,
                            q_h as i32,
                            128,
                            self.stream.raw(),
                        )?;

                        if has_mid_ckpt && gdn_idx < self.pool3_bank.gdn_ssm.len() {
                            for s in 0..num_seqs {
                                let rel = em.h_mid_ckpt_rel_offsets[s];
                                let cslot = em.h_mid_ckpt_slots[s];
                                if rel > 0
                                    && cslot >= 0
                                    && (cslot as usize) < self.pool3_bank.capacity_slots
                                {
                                    let src = (chunk_ckpt_ptr as *const u8)
                                        .add(s * one_ssm_bytes)
                                        as *const c_void;
                                    let dst = (self.pool3_bank.gdn_ssm[gdn_idx].raw_mut_ptr()
                                        as *mut u8)
                                        .add((cslot as usize) * one_ssm_bytes)
                                        as *mut c_void;
                                    self.runtime.memcpy_d2d_async(
                                        dst,
                                        src,
                                        one_ssm_bytes,
                                        &self.stream,
                                    )?;
                                }
                            }
                        }

                        if need_scatter {
                            for s in 0..num_seqs {
                                let slot = em.h_state_indices[s] as usize;
                                let src = (ht_ptr as *const u8).add(s * one_ssm_bytes)
                                    as *const c_void;
                                let dst = (gdn_pool.ssm_state.raw_mut_ptr() as *mut u8)
                                    .add(slot * slot_ssm_bytes)
                                    as *mut c_void;
                                self.runtime.memcpy_d2d_async(
                                    dst,
                                    src,
                                    one_ssm_bytes,
                                    &self.stream,
                                )?;
                            }
                        }

                        self.aot.gdn_o_fp16(
                            d_q.as_ptr(),
                            d_k.as_ptr(),
                            d_v_new.as_ptr(),
                            d_h_chunks.as_ptr(),
                            d_g_cumsum.as_ptr(),
                            d_o_raw.as_mut_ptr(),
                            view.d_cu_seqlens as *const c_void,
                            d_chunk_indices.as_ptr(),
                            scale,
                            nt_total as i32,
                            total_tokens as i32,
                            v_h as i32,
                            q_h as i32,
                            128,
                            self.stream.raw(),
                        )?;
                    }
                    self.arena.restore(gdn_cmark);
                } else if use_spec_state_kernels {
                    // Wave 3: Zero-copy multi-slot speculative verify GDN (handles seq_len=1 and K+1!).
                    self.aot.gdn_spec_verify_fp16(
                        d_q.as_ptr(),
                        d_k.as_ptr(),
                        d_v.as_ptr(),
                        d_g.as_ptr() as *const f32,
                        d_beta.as_ptr() as *const f32,
                        gdn_pool.ssm_state.raw_mut_ptr() as *mut f32,
                        d_o_raw.as_mut_ptr(),
                        view.d_state_indices,
                        view.d_prev_accepted_slots,
                        view.d_cu_seqlens,
                        num_seqs as i32,
                        0,
                        self.max_spec_slots as i32,
                        q_h as i32,
                        v_h as i32,
                        scale,
                        self.stream.raw(),
                    )?;
                } else {
                    // Wave 2: Single static `gdn_forward_indexed_fp16` launch (ZERO host slot loops!).
                    let (q_arg, k_arg, packed_flag, max_seq_arg) = if view.is_all_single_token {
                        // Fast 8-warp float4 decode1 path — skips `gdn_pack_qk_fp16` completely!
                        (d_q.as_ptr(), d_k.as_ptr(), 0i32, 1i32)
                    } else {
                        let d_q_pack = self.arena.alloc(total_tokens * q_h * 128 * 2)?;
                        let d_k_pack = self.arena.alloc(total_tokens * q_h * 128 * 2)?;
                        let pack_args = Sm75GdnPackQkArgs {
                            q_in: d_q.as_ptr(),
                            k_in: d_k.as_ptr(),
                            q_packed: d_q_pack.as_mut_ptr(),
                            k_packed: d_k_pack.as_mut_ptr(),
                            total_rows: total_tokens as i64,
                            q_heads: q_h as i32,
                        };
                        self.aot.gdn_pack_qk_fp16(&pack_args, self.stream.raw())?;
                        (d_q_pack.as_ptr(), d_k_pack.as_ptr(), 1i32, 0i32)
                    };

                    let gdn_fmark = self.arena.checkpoint();
                    let one_ssm_elems = v_h * 128 * 128;
                    let one_ssm_bytes = one_ssm_elems * 4;
                    let slot_ssm_bytes = self.max_spec_slots * one_ssm_bytes;
                    let stage_spec_ssm = self.max_spec_slots > 1
                        && eager.is_some_and(|em| {
                            num_seqs > 1 || em.h_prev_accepted_slots[0] != 0
                        });
                    let (init_st_ptr, fin_st_ptr, st_idx_ptr, st_stride_b) =
                        if stage_spec_ssm {
                            let em = eager.expect("eager host meta required for spec SSM stage");
                            let d_h_pack = self.arena.alloc(num_seqs * one_ssm_bytes)?;
                            for s in 0..num_seqs {
                                let slot = em.h_state_indices[s] as usize;
                                let prev = em.h_prev_accepted_slots[s] as usize;
                                let src = (gdn_pool.ssm_state.as_ptr() as *const u8)
                                    .add(slot * slot_ssm_bytes + prev * one_ssm_bytes)
                                    as *const c_void;
                                let dst = (d_h_pack.as_mut_ptr() as *mut u8)
                                    .add(s * one_ssm_bytes)
                                    as *mut c_void;
                                self.runtime.memcpy_d2d_async(
                                    dst,
                                    src,
                                    one_ssm_bytes,
                                    &self.stream,
                                )?;
                            }
                            (
                                d_h_pack.as_ptr() as *const f32,
                                d_h_pack.as_mut_ptr() as *mut f32,
                                std::ptr::null(),
                                one_ssm_elems as i64,
                            )
                        } else {
                            (
                                gdn_pool.ssm_state.as_ptr() as *const f32,
                                gdn_pool.ssm_state.raw_mut_ptr() as *mut f32,
                                view.d_state_indices,
                                ssm_per_slot_elems as i64,
                            )
                        };

                    let (fwd_ckpt_offs_ptr, fwd_ckpt_rows_ptr, fwd_ckpt_state_ptr, fwd_ckpt_cap, fwd_ckpt_sb, fwd_ckpt_sh) =
                        if has_mid_ckpt && gdn_idx < self.pool3_bank.gdn_ssm.len() {
                            let em = eager.expect("eager host meta required for GDN ckpt export");
                            let d_ck_offs = self.arena.alloc_typed::<i32>(num_seqs)?;
                            let d_ck_rows = self.arena.alloc_typed::<i32>(num_seqs)?;
                            self.runtime.memcpy_h2d_async(
                                d_ck_offs.as_mut_ptr(),
                                bytemuck::cast_slice(&em.h_mid_ckpt_rel_offsets[..num_seqs]),
                                &self.stream,
                            )?;
                            self.runtime.memcpy_h2d_async(
                                d_ck_rows.as_mut_ptr(),
                                bytemuck::cast_slice(&em.h_mid_ckpt_slots[..num_seqs]),
                                &self.stream,
                            )?;
                            (
                                d_ck_offs.as_ptr() as *const i32,
                                d_ck_rows.as_ptr() as *const i32,
                                self.pool3_bank.gdn_ssm[gdn_idx].raw_mut_ptr() as *mut f32,
                                self.pool3_bank.capacity_slots as i32,
                                (v_h * 128 * 128) as i64,
                                (128 * 128) as i64,
                            )
                        } else {
                            (
                                std::ptr::null(),
                                std::ptr::null(),
                                std::ptr::null_mut(),
                                0i32,
                                0i64,
                                0i64,
                            )
                        };

                    let fargs = Sm75GdnForwardArgs {
                        q: q_arg,
                        k: k_arg,
                        v: d_v.as_ptr(),
                        gate: d_g.as_ptr() as *const f32,
                        beta: d_beta.as_ptr() as *const f32,
                        initial_state: init_st_ptr,
                        output: d_o_raw.as_mut_ptr(),
                        final_state: fin_st_ptr,
                        cu_seqlens: view.d_cu_seqlens,
                        ckpt_offsets: fwd_ckpt_offs_ptr,
                        ckpt_rows: fwd_ckpt_rows_ptr,
                        ckpt_state: fwd_ckpt_state_ptr,
                        ckpt_capacity: fwd_ckpt_cap,
                        input_batch: 1,
                        batch: num_seqs as i32,
                        tokens: total_tokens as i32,
                        q_heads: q_h as i32,
                        v_heads: v_h as i32,
                        warps_per_block: 2,
                        packed_qk: packed_flag,
                        scale,
                        q_stride_b: (total_tokens * q_h * 128) as i64,
                        q_stride_t: (q_h * 128) as i64,
                        q_stride_h: 128,
                        q_stride_d: 1,
                        k_stride_b: (total_tokens * q_h * 128) as i64,
                        k_stride_t: (q_h * 128) as i64,
                        k_stride_h: 128,
                        k_stride_d: 1,
                        v_stride_b: (total_tokens * v_span) as i64,
                        v_stride_t: v_span as i64,
                        v_stride_h: 128,
                        v_stride_d: 1,
                        gate_stride_b: (total_tokens * v_h) as i64,
                        gate_stride_t: v_h as i64,
                        gate_stride_h: 1,
                        beta_stride_b: (total_tokens * v_h) as i64,
                        beta_stride_t: v_h as i64,
                        beta_stride_h: 1,
                        state_stride_b: st_stride_b,
                        state_stride_h: 128 * 128,
                        state_stride_row: 128,
                        state_stride_col: 1,
                        ckpt_stride_b: fwd_ckpt_sb,
                        ckpt_stride_h: fwd_ckpt_sh,
                        ckpt_stride_row: 128,
                        ckpt_stride_col: 1,
                    };
                    self.aot.gdn_forward_indexed_fp16(
                        &fargs,
                        st_idx_ptr,
                        max_seq_arg,
                        self.stream.raw(),
                    )?;
                    if stage_spec_ssm {
                        let em = eager.expect("eager host meta required for spec SSM scatter");
                        for s in 0..num_seqs {
                            let slot = em.h_state_indices[s] as usize;
                            let src = (fin_st_ptr as *const u8).add(s * one_ssm_bytes)
                                as *const c_void;
                            let dst = (gdn_pool.ssm_state.raw_mut_ptr() as *mut u8)
                                .add(slot * slot_ssm_bytes)
                                as *mut c_void;
                            self.runtime.memcpy_d2d_async(
                                dst,
                                src,
                                one_ssm_bytes,
                                &self.stream,
                            )?;
                        }
                    }
                    self.arena.restore(gdn_fmark);
                }

                // Qwen4-35B-A3B uses `output_gate_type = "sigmoid"`.
                self.aot.gdn_rmsnorm_sigmoid_gate_fp16(
                    d_o_raw.as_ptr(),
                    d_z_ptr,
                    w.norm_w.as_ptr(),
                    d_o_gated.as_mut_ptr(),
                    total_tokens as i64,
                    v_h as i32,
                    128,
                    QWEN4_RMS_EPS,
                    self.stream.raw(),
                )?;

                let mut gdn_out_done = false;
                if allow_prefill_fast {
                    if let Some(w_out_f16) =
                        self.dual_fp16_dense.get(&(layer_idx, FP8_DENSE_GDN_OUT))
                    {
                        cublas.gemm_f16_row_major_nt_on_stream(
                            total_tokens as i32,
                            QWEN4_HIDDEN_SIZE as i32,
                            v_span as i32,
                            1.0,
                            d_o_gated.as_ptr(),
                            w_out_f16.as_ptr(),
                            0.0,
                            d_local_attn_out.as_mut_ptr(),
                            &self.stream,
                        )?;
                        gdn_out_done = true;
                    }
                }
                if !gdn_out_done {
                    if let Some(w_out_fp8) =
                        self.native_fp8_dense.get(&(layer_idx, FP8_DENSE_GDN_OUT))
                    {
                        dispatch_native_fp8_prefill_gemm(
                            &self.aot,
                            cublas,
                            &self.stream,
                            &mut self.arena,
                            total_tokens,
                            d_o_gated.as_ptr(),
                            w_out_fp8,
                            d_local_attn_out.as_mut_ptr(),
                        )?;
                        gdn_out_done = true;
                    } else if let (true, DenseLinearWeight::Int8W8A8(flat)) =
                        (allow_prefill_fast, &w.out_proj)
                    {
                        gdn_out_done = try_dispatch_qwen4_cublaslt_int8_prefill(
                            &self.aot,
                            cublas,
                            &self.stream,
                            &mut self.arena,
                            allow_prefill_fast,
                            total_tokens,
                            QWEN4_HIDDEN_SIZE,
                            v_span,
                            d_o_gated.as_ptr(),
                            flat,
                            d_local_attn_out.as_mut_ptr(),
                        )?;
                    }
                }
                if !gdn_out_done {
                    dispatch_dense_linear_with_prefill(
                        &self.aot,
                        cublas,
                        &self.stream,
                        &mut self.arena,
                        &self.int8_act_scratch,
                        self.num_sms,
                        self.decode_w8a8,
                        humming_locks,
                        allow_prefill_fast,
                        total_tokens,
                        QWEN4_HIDDEN_SIZE,
                        v_span,
                        d_o_gated.as_ptr(),
                        &w.out_proj,
                        d_local_attn_out.as_mut_ptr(),
                    )?;
                }
                prof_end_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on, t_gdn, PROF_GDN)?;
            }
            AttentionBlockWeights::Qsa { qsa_idx, ref w } => {
                let t_qsa_proj =
                    prof_begin_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on)?;
                let q_h = self.qsa_q_heads;
                let kv_h = self.qsa_kv_heads;
                let qsa_pool = &self.qsa_pools[qsa_idx];
                // P0-4 / Gate 3: Fresh prefill (`start_pos == 0`, `T <= 16384`) has 100% locally
                // replicated FP16 `(d_k, d_v)` on every DCP rank -> varlen `fa2_d256` for `[0..2051)`
                // + local `qsa_union_page_verify_m2_8(..., 8)` for `[2051..seq_len)` eliminates the
                // 252 MB DCP2 cross-GPU transfer AND cuts GDDR6 KV BW by ~7x!
                let qsa_all_start_zero = if let Some(share) = local_kv_share {
                    share.tok_offset == 0
                } else {
                    eager.is_some_and(|em| {
                        (0..num_seqs).all(|s| {
                            let s0 = em.h_cu_seqlens[s] as usize;
                            em.h_token_vis_lens.get(s0).copied() == Some(1)
                        }) && em.plan.sequences[em.seq_offset..em.seq_offset + num_seqs]
                            .iter()
                            .all(|s| s.context_len == s.token_ids.len() as u32)
                    })
                };
                // Contract C-402: Restrict `use_local_fp16_qsa_prefill` STRICTLY to pure-dense
                // `max_vis <= 2051` (`seq_start == 0 && seq_end <= 2051`) so `512/1024/2048` and
                // `4K MB0 (0..2048)` stay on ultra-fast zero-Indexer local FP16 `fa2_d256`, while
                // EVERY `max_vis > 2051` batch (`4K MB1 2048..4096` and `8K..131K MB0 0..4096/6144`)
                // gets `fused_qknorm_rope_kv_store` + Direct BQ=4 / BQ=2 FP8 + `Dcp2PeerCeStage`
                // instead of being trapped in slow legacy `qsa_union_page_verify_m2_8(FP16)`!
                let is_local_kv_continuation =
                    local_kv_share.is_some_and(|share| share.tok_offset > 0);
                let use_local_fp16_qsa_prefill = allow_prefill_fast
                    && qsa_all_start_zero
                    && !is_local_kv_continuation
                    && view.max_vis <= QWEN4_QSA_OUTPUT_WIDTH as i32
                    && self.aot.has_fa2_d256_paged_prefill();
                let kv_alloc_tokens = if use_local_fp16_qsa_prefill
                    && num_seqs == 1
                    && !is_local_kv_continuation
                {
                    total_tokens.div_ceil(QWEN4_QSA_PAGE_SIZE) * QWEN4_QSA_PAGE_SIZE
                } else {
                    total_tokens
                };

                let q_out_cols = q_h * 512;
                let kv_out_cols = kv_h * 256;
                let (idx_q_cols, idx_k_cols) = w
                    .indexer
                    .as_ref()
                    .map(|i| (i.idx_heads * i.idx_dim, i.idx_dim))
                    .unwrap_or((0, 0));

                let (d_q_gate_ptr, d_k_ptr, d_v_ptr, d_q_idx_ptr, d_k_idx_ptr) = match &w.qkv {
                    QsaQkvWeights::FusedFp16 { qkv_proj } => {
                        if total_tokens == 1 {
                            let fused_cols =
                                q_out_cols + 2 * kv_out_cols + idx_q_cols + idx_k_cols;
                            let d_qkv = self.arena.alloc(fused_cols * 2)?;
                            linear_f16_nt(
                                cublas,
                                &self.aot,
                                &self.stream,
                                1,
                                fused_cols,
                                QWEN4_HIDDEN_SIZE,
                                d_block_in.as_ptr(),
                                qkv_proj.as_ptr(),
                                d_qkv.as_mut_ptr(),
                            )?;
                            let base = d_qkv.as_mut_ptr() as *mut u8;
                            let idx_off = (q_out_cols + 2 * kv_out_cols) * 2;
                            let qi_ptr = if idx_q_cols > 0 {
                                base.add(idx_off) as *mut c_void
                            } else {
                                std::ptr::null_mut()
                            };
                            let ki_ptr = if idx_k_cols > 0 {
                                base.add(idx_off + idx_q_cols * 2) as *mut c_void
                            } else {
                                std::ptr::null_mut()
                            };
                            (
                                base as *const c_void,
                                base.add(q_out_cols * 2) as *mut c_void,
                                base.add((q_out_cols + kv_out_cols) * 2) as *mut c_void,
                                qi_ptr,
                                ki_ptr,
                            )
                        } else {
                            let d_q_gate = self.arena.alloc(total_tokens * q_out_cols * 2)?;
                            let d_k = self.arena.alloc(kv_alloc_tokens * kv_out_cols * 2)?;
                            let d_v = self.arena.alloc(kv_alloc_tokens * kv_out_cols * 2)?;
                            let w_base = qkv_proj.as_ptr() as *const u8;
                            let w_q = w_base as *const c_void;
                            let w_k = w_base.add(q_out_cols * QWEN4_HIDDEN_SIZE * 2)
                                as *const c_void;
                            let w_v = w_base
                                .add((q_out_cols + kv_out_cols) * QWEN4_HIDDEN_SIZE * 2)
                                as *const c_void;

                            linear_f16_nt(
                                cublas,
                                &self.aot,
                                &self.stream,
                                total_tokens,
                                q_out_cols,
                                QWEN4_HIDDEN_SIZE,
                                d_block_in.as_ptr(),
                                w_q,
                                d_q_gate.as_mut_ptr(),
                            )?;
                            linear_f16_nt(
                                cublas,
                                &self.aot,
                                &self.stream,
                                total_tokens,
                                kv_out_cols,
                                QWEN4_HIDDEN_SIZE,
                                d_block_in.as_ptr(),
                                w_k,
                                d_k.as_mut_ptr(),
                            )?;
                            linear_f16_nt(
                                cublas,
                                &self.aot,
                                &self.stream,
                                total_tokens,
                                kv_out_cols,
                                QWEN4_HIDDEN_SIZE,
                                d_block_in.as_ptr(),
                                w_v,
                                d_v.as_mut_ptr(),
                            )?;
                            let (qi_ptr, ki_ptr) = if idx_q_cols > 0 {
                                let idx_w_off =
                                    (q_out_cols + 2 * kv_out_cols) * QWEN4_HIDDEN_SIZE * 2;
                                project_qsa_index_qk_fp16(
                                    &self.aot,
                                    cublas,
                                    &self.stream,
                                    &mut self.arena,
                                    &self.runtime,
                                    self.nccl_comm.as_ref(),
                                    self.host_pinned_ar.as_ref(),
                                    self.qsa_idx_qk_split_tbl.as_ref(),
                                    self.tp,
                                    self.rank,
                                    allow_prefill_fast,
                                    view.in_cuda_graph,
                                    total_tokens,
                                    idx_q_cols,
                                    idx_k_cols,
                                    d_block_in.as_ptr(),
                                    w_base.add(idx_w_off) as *const c_void,
                                )?
                            } else {
                                (std::ptr::null_mut(), std::ptr::null_mut())
                            };
                            (
                                d_q_gate.as_ptr(),
                                d_k.as_mut_ptr(),
                                d_v.as_mut_ptr(),
                                qi_ptr,
                                ki_ptr,
                            )
                        }
                    }
                    QsaQkvWeights::FusedInt8 {
                        qkv_proj,
                        index_qk_proj_fp16,
                    } => {
                        let (qi_ptr, ki_ptr) = if let (true, Some(idx_w)) =
                            (idx_q_cols > 0, index_qk_proj_fp16.as_ref())
                        {
                            if total_tokens == 1 {
                                let d_iqk =
                                    self.arena.alloc((idx_q_cols + idx_k_cols) * 2)?;
                                linear_f16_nt(
                                    cublas,
                                    &self.aot,
                                    &self.stream,
                                    1,
                                    idx_q_cols + idx_k_cols,
                                    QWEN4_HIDDEN_SIZE,
                                    d_block_in.as_ptr(),
                                    idx_w.as_ptr(),
                                    d_iqk.as_mut_ptr(),
                                )?;
                                let base = d_iqk.as_mut_ptr() as *mut u8;
                                (base as *mut c_void, base.add(idx_q_cols * 2) as *mut c_void)
                            } else {
                                project_qsa_index_qk_fp16(
                                    &self.aot,
                                    cublas,
                                    &self.stream,
                                    &mut self.arena,
                                    &self.runtime,
                                    self.nccl_comm.as_ref(),
                                    self.host_pinned_ar.as_ref(),
                                    self.qsa_idx_qk_split_tbl.as_ref(),
                                    self.tp,
                                    self.rank,
                                    allow_prefill_fast,
                                    view.in_cuda_graph,
                                    total_tokens,
                                    idx_q_cols,
                                    idx_k_cols,
                                    d_block_in.as_ptr(),
                                    idx_w.as_ptr(),
                                )?
                            }
                        } else {
                            (std::ptr::null_mut(), std::ptr::null_mut())
                        };
                        let fused_qkv_cols = q_out_cols + 2 * kv_out_cols;
                        if total_tokens == 1 {
                            if let (Some(w_q_fp8), Some(w_k_fp8), Some(w_v_fp8)) = (
                                self.native_fp8_dense.get(&(layer_idx, FP8_DENSE_QSA_Q)),
                                self.native_fp8_dense.get(&(layer_idx, FP8_DENSE_QSA_K)),
                                self.native_fp8_dense.get(&(layer_idx, FP8_DENSE_QSA_V)),
                            ) {
                                let d_q_gate = self.arena.alloc(q_out_cols * 2)?;
                                let d_k = self.arena.alloc(kv_out_cols * 2)?;
                                let d_v = self.arena.alloc(kv_out_cols * 2)?;
                                dispatch_native_fp8_prefill_gemm(
                                    &self.aot,
                                    cublas,
                                    &self.stream,
                                    &mut self.arena,
                                    1,
                                    d_block_in.as_ptr(),
                                    w_q_fp8,
                                    d_q_gate.as_mut_ptr(),
                                )?;
                                dispatch_native_fp8_prefill_gemm(
                                    &self.aot,
                                    cublas,
                                    &self.stream,
                                    &mut self.arena,
                                    1,
                                    d_block_in.as_ptr(),
                                    w_k_fp8,
                                    d_k.as_mut_ptr(),
                                )?;
                                dispatch_native_fp8_prefill_gemm(
                                    &self.aot,
                                    cublas,
                                    &self.stream,
                                    &mut self.arena,
                                    1,
                                    d_block_in.as_ptr(),
                                    w_v_fp8,
                                    d_v.as_mut_ptr(),
                                )?;
                                (
                                    d_q_gate.as_ptr(),
                                    d_k.as_mut_ptr(),
                                    d_v.as_mut_ptr(),
                                    qi_ptr,
                                    ki_ptr,
                                )
                            } else {
                                let d_qkv = self.arena.alloc(fused_qkv_cols * 2)?;
                                dispatch_dense_linear(
                                    &self.aot,
                                    cublas,
                                    &self.stream,
                                    &mut self.arena,
                                    &self.int8_act_scratch,
                                    self.num_sms,
                                    self.decode_w8a8,
                                    humming_locks,
                                    1,
                                    fused_qkv_cols,
                                    QWEN4_HIDDEN_SIZE,
                                    d_block_in.as_ptr(),
                                    qkv_proj,
                                    d_qkv.as_mut_ptr(),
                                )?;
                                let base = d_qkv.as_mut_ptr() as *mut u8;
                                (
                                    base as *const c_void,
                                    base.add(q_out_cols * 2) as *mut c_void,
                                    base.add((q_out_cols + kv_out_cols) * 2) as *mut c_void,
                                    qi_ptr,
                                    ki_ptr,
                                )
                            }
                        } else {
                            let d_q_gate = self.arena.alloc(total_tokens * q_out_cols * 2)?;
                            let d_k = self.arena.alloc(kv_alloc_tokens * kv_out_cols * 2)?;
                            let d_v = self.arena.alloc(kv_alloc_tokens * kv_out_cols * 2)?;
                            // P0-3 native FP8 or P0-2/P0-3 cuBLASLt INT8 direct row-sliced GEMM:
                            // eliminates fused `d_qkv` buffer AND 3x redundant `moe_gather`!
                            let mut direct_done = false;
                            if allow_prefill_fast {
                                if let (Some(w_q_f16), Some(w_k_f16), Some(w_v_f16)) = (
                                    self.dual_fp16_dense.get(&(layer_idx, FP8_DENSE_QSA_Q)),
                                    self.dual_fp16_dense.get(&(layer_idx, FP8_DENSE_QSA_K)),
                                    self.dual_fp16_dense.get(&(layer_idx, FP8_DENSE_QSA_V)),
                                ) {
                                    cublas.gemm_f16_row_major_nt_on_stream(
                                        total_tokens as i32,
                                        q_out_cols as i32,
                                        QWEN4_HIDDEN_SIZE as i32,
                                        1.0,
                                        d_block_in.as_ptr(),
                                        w_q_f16.as_ptr(),
                                        0.0,
                                        d_q_gate.as_mut_ptr(),
                                        &self.stream,
                                    )?;
                                    cublas.gemm_f16_row_major_nt_on_stream(
                                        total_tokens as i32,
                                        kv_out_cols as i32,
                                        QWEN4_HIDDEN_SIZE as i32,
                                        1.0,
                                        d_block_in.as_ptr(),
                                        w_k_f16.as_ptr(),
                                        0.0,
                                        d_k.as_mut_ptr(),
                                        &self.stream,
                                    )?;
                                    cublas.gemm_f16_row_major_nt_on_stream(
                                        total_tokens as i32,
                                        kv_out_cols as i32,
                                        QWEN4_HIDDEN_SIZE as i32,
                                        1.0,
                                        d_block_in.as_ptr(),
                                        w_v_f16.as_ptr(),
                                        0.0,
                                        d_v.as_mut_ptr(),
                                        &self.stream,
                                    )?;
                                    direct_done = true;
                                }
                            }
                            if !direct_done {
                                if let (Some(w_q_fp8), Some(w_k_fp8), Some(w_v_fp8)) = (
                                    self.native_fp8_dense.get(&(layer_idx, FP8_DENSE_QSA_Q)),
                                    self.native_fp8_dense.get(&(layer_idx, FP8_DENSE_QSA_K)),
                                    self.native_fp8_dense.get(&(layer_idx, FP8_DENSE_QSA_V)),
                                ) {
                                    dispatch_native_fp8_prefill_gemm(
                                        &self.aot,
                                        cublas,
                                        &self.stream,
                                        &mut self.arena,
                                        total_tokens,
                                        d_block_in.as_ptr(),
                                        w_q_fp8,
                                        d_q_gate.as_mut_ptr(),
                                    )?;
                                    dispatch_native_fp8_prefill_gemm(
                                        &self.aot,
                                        cublas,
                                        &self.stream,
                                        &mut self.arena,
                                        total_tokens,
                                        d_block_in.as_ptr(),
                                        w_k_fp8,
                                        d_k.as_mut_ptr(),
                                    )?;
                                    dispatch_native_fp8_prefill_gemm(
                                        &self.aot,
                                        cublas,
                                        &self.stream,
                                        &mut self.arena,
                                        total_tokens,
                                        d_block_in.as_ptr(),
                                        w_v_fp8,
                                        d_v.as_mut_ptr(),
                                    )?;
                                    direct_done = true;
                                } else if let (true, DenseLinearWeight::Int8W8A8(flat)) =
                                    (allow_prefill_fast, qkv_proj)
                                {
                                    direct_done = try_dispatch_qwen4_cublaslt_int8_prefill_multi(
                                        &self.aot,
                                        cublas,
                                        &self.stream,
                                        &mut self.arena,
                                        allow_prefill_fast,
                                        total_tokens,
                                        QWEN4_HIDDEN_SIZE,
                                        d_block_in.as_ptr(),
                                        flat,
                                        &[
                                            (q_out_cols, d_q_gate.as_mut_ptr()),
                                            (kv_out_cols, d_k.as_mut_ptr()),
                                            (kv_out_cols, d_v.as_mut_ptr()),
                                        ],
                                    )?;
                                }
                            }
                            if !direct_done {
                                let qkv_mark = self.arena.checkpoint();
                                let d_qkv = self.arena.alloc(total_tokens * fused_qkv_cols * 2)?;
                                let fused_res = (|| -> Result<()> {
                                    dispatch_dense_linear_with_prefill(
                                        &self.aot,
                                        cublas,
                                        &self.stream,
                                        &mut self.arena,
                                        &self.int8_act_scratch,
                                        self.num_sms,
                                        self.decode_w8a8,
                                        humming_locks,
                                        allow_prefill_fast,
                                        total_tokens,
                                        fused_qkv_cols,
                                        QWEN4_HIDDEN_SIZE,
                                        d_block_in.as_ptr(),
                                        qkv_proj,
                                        d_qkv.as_mut_ptr(),
                                    )?;
                                    self.qsa_qkv_split_tbl.split_fp16(
                                        &self.aot,
                                        &self.runtime,
                                        &self.stream,
                                        d_qkv.as_ptr(),
                                        d_q_gate.as_mut_ptr(),
                                        d_k.as_mut_ptr(),
                                        d_v.as_mut_ptr(),
                                        total_tokens,
                                    )
                                })();
                                self.arena.restore(qkv_mark);
                                fused_res?;
                            }
                            (
                                d_q_gate.as_ptr(),
                                d_k.as_mut_ptr(),
                                d_v.as_mut_ptr(),
                                qi_ptr,
                                ki_ptr,
                            )
                        }
                    }
                    QsaQkvWeights::Split {
                        q_proj,
                        k_proj,
                        v_proj,
                        index_qk_proj_fp16,
                    } => {
                        let d_q_gate = self.arena.alloc(total_tokens * q_out_cols * 2)?;
                        let d_k = self.arena.alloc(kv_alloc_tokens * kv_out_cols * 2)?;
                        let d_v = self.arena.alloc(kv_alloc_tokens * kv_out_cols * 2)?;
                        let (qi_ptr, ki_ptr) = if let (true, Some(idx_w)) =
                            (idx_q_cols > 0, index_qk_proj_fp16.as_ref())
                        {
                            if total_tokens == 1 {
                                let d_iqk =
                                    self.arena.alloc((idx_q_cols + idx_k_cols) * 2)?;
                                linear_f16_nt(
                                    cublas,
                                    &self.aot,
                                    &self.stream,
                                    1,
                                    idx_q_cols + idx_k_cols,
                                    QWEN4_HIDDEN_SIZE,
                                    d_block_in.as_ptr(),
                                    idx_w.as_ptr(),
                                    d_iqk.as_mut_ptr(),
                                )?;
                                let base = d_iqk.as_mut_ptr() as *mut u8;
                                (base as *mut c_void, base.add(idx_q_cols * 2) as *mut c_void)
                            } else {
                                project_qsa_index_qk_fp16(
                                    &self.aot,
                                    cublas,
                                    &self.stream,
                                    &mut self.arena,
                                    &self.runtime,
                                    self.nccl_comm.as_ref(),
                                    self.host_pinned_ar.as_ref(),
                                    self.qsa_idx_qk_split_tbl.as_ref(),
                                    self.tp,
                                    self.rank,
                                    allow_prefill_fast,
                                    view.in_cuda_graph,
                                    total_tokens,
                                    idx_q_cols,
                                    idx_k_cols,
                                    d_block_in.as_ptr(),
                                    idx_w.as_ptr(),
                                )?
                            }
                        } else {
                            (std::ptr::null_mut(), std::ptr::null_mut())
                        };
                        // Quantize `d_block_in` ONCE per M-chunk when `M > 8 || decode_w8a8` or
                        // `M in 2..=8` with W2 `§11r` Transposed TC IMMA INT8 Group128; on Prefill,
                        // prefer Contract C-201.3 fused dense INT8-g128 -> FP16 (zero act quant!).
                        let qsa_split_fused_prefill = allow_prefill_fast
                            && env_dense_int8_fused_prefill_enabled()
                            && self.aot.has_dense_prefill_int8_g128_fp16out_sm75()
                            && (q_proj.is_int8() || k_proj.is_int8() || v_proj.is_int8());
                        let qsa_use_prequant = total_tokens > 8
                            || self.decode_w8a8
                            || ((2..=8).contains(&total_tokens)
                                && self.aot.has_transposed_tc_gemm());
                        if qsa_split_fused_prefill {
                            dispatch_dense_linear_with_prefill(
                                &self.aot,
                                cublas,
                                &self.stream,
                                &mut self.arena,
                                &self.int8_act_scratch,
                                self.num_sms,
                                self.decode_w8a8,
                                humming_locks,
                                allow_prefill_fast,
                                total_tokens,
                                q_out_cols,
                                QWEN4_HIDDEN_SIZE,
                                d_block_in.as_ptr(),
                                q_proj,
                                d_q_gate.as_mut_ptr(),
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
                                allow_prefill_fast,
                                total_tokens,
                                kv_out_cols,
                                QWEN4_HIDDEN_SIZE,
                                d_block_in.as_ptr(),
                                k_proj,
                                d_k.as_mut_ptr(),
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
                                allow_prefill_fast,
                                total_tokens,
                                kv_out_cols,
                                QWEN4_HIDDEN_SIZE,
                                d_block_in.as_ptr(),
                                v_proj,
                                d_v.as_mut_ptr(),
                            )?;
                        } else if qsa_use_prequant
                            && (q_proj.is_w8a8() || k_proj.is_w8a8() || v_proj.is_w8a8())
                        {
                            let chunk_m = int8_scratch_chunk_rows(
                                self.int8_act_scratch.cap_elems,
                                QWEN4_HIDDEN_SIZE,
                            );
                            if chunk_m > 0 {
                                let q_ptr = self.int8_act_scratch.q_buf.raw_mut_ptr() as *mut i8;
                                let s_ptr = self.int8_act_scratch.s_buf.raw_mut_ptr() as *mut f32;
                                let mut m_off = 0usize;
                                while m_off < total_tokens {
                                    let cm = (total_tokens - m_off).min(chunk_m);
                                    let a_chunk = (d_block_in.as_ptr() as *const u8)
                                        .add(m_off * QWEN4_HIDDEN_SIZE * 2)
                                        as *const c_void;
                                    let q_chunk = (d_q_gate.as_mut_ptr() as *mut u8)
                                        .add(m_off * q_out_cols * 2)
                                        as *mut c_void;
                                    let k_chunk = (d_k.as_mut_ptr() as *mut u8)
                                        .add(m_off * kv_out_cols * 2)
                                        as *mut c_void;
                                    let v_chunk = (d_v.as_mut_ptr() as *mut u8)
                                        .add(m_off * kv_out_cols * 2)
                                        as *mut c_void;
                                    if cm > 8
                                        || self.decode_w8a8
                                        || ((2..=8).contains(&cm)
                                            && self.aot.has_transposed_tc_gemm())
                                    {
                                        self.aot.quantize_dynamic_group128_fp16_to_int8(
                                            a_chunk,
                                            q_ptr,
                                            s_ptr,
                                            cm as i32,
                                            QWEN4_HIDDEN_SIZE as i32,
                                            self.stream.raw(),
                                        )?;
                                    }
                                    dispatch_dense_prequant(
                                        &self.aot,
                                        cublas,
                                        &self.stream,
                                        self.num_sms,
                                        self.decode_w8a8,
                                        humming_locks,
                                        cm,
                                        q_out_cols,
                                        QWEN4_HIDDEN_SIZE,
                                        a_chunk,
                                        q_ptr as *const i8,
                                        s_ptr as *const f32,
                                        q_proj,
                                        q_chunk,
                                    )?;
                                    dispatch_dense_prequant(
                                        &self.aot,
                                        cublas,
                                        &self.stream,
                                        self.num_sms,
                                        self.decode_w8a8,
                                        humming_locks,
                                        cm,
                                        kv_out_cols,
                                        QWEN4_HIDDEN_SIZE,
                                        a_chunk,
                                        q_ptr as *const i8,
                                        s_ptr as *const f32,
                                        k_proj,
                                        k_chunk,
                                    )?;
                                    dispatch_dense_prequant(
                                        &self.aot,
                                        cublas,
                                        &self.stream,
                                        self.num_sms,
                                        self.decode_w8a8,
                                        humming_locks,
                                        cm,
                                        kv_out_cols,
                                        QWEN4_HIDDEN_SIZE,
                                        a_chunk,
                                        q_ptr as *const i8,
                                        s_ptr as *const f32,
                                        v_proj,
                                        v_chunk,
                                    )?;
                                    m_off += cm;
                                }
                            } else {
                                let (q_ptr, s_ptr, act_mark) = acquire_int8_act_ptrs(
                                    &self.int8_act_scratch,
                                    &mut self.arena,
                                    total_tokens,
                                    QWEN4_HIDDEN_SIZE,
                                )?;
                                let proj_res = (|| -> Result<()> {
                                    self.aot.quantize_dynamic_group128_fp16_to_int8(
                                        d_block_in.as_ptr(),
                                        q_ptr,
                                        s_ptr,
                                        total_tokens as i32,
                                        QWEN4_HIDDEN_SIZE as i32,
                                        self.stream.raw(),
                                    )?;
                                    dispatch_dense_prequant(
                                        &self.aot,
                                        cublas,
                                        &self.stream,
                                        self.num_sms,
                                        self.decode_w8a8,
                                        humming_locks,
                                        total_tokens,
                                        q_out_cols,
                                        QWEN4_HIDDEN_SIZE,
                                        d_block_in.as_ptr(),
                                        q_ptr as *const i8,
                                        s_ptr as *const f32,
                                        q_proj,
                                        d_q_gate.as_mut_ptr(),
                                    )?;
                                    dispatch_dense_prequant(
                                        &self.aot,
                                        cublas,
                                        &self.stream,
                                        self.num_sms,
                                        self.decode_w8a8,
                                        humming_locks,
                                        total_tokens,
                                        kv_out_cols,
                                        QWEN4_HIDDEN_SIZE,
                                        d_block_in.as_ptr(),
                                        q_ptr as *const i8,
                                        s_ptr as *const f32,
                                        k_proj,
                                        d_k.as_mut_ptr(),
                                    )?;
                                    dispatch_dense_prequant(
                                        &self.aot,
                                        cublas,
                                        &self.stream,
                                        self.num_sms,
                                        self.decode_w8a8,
                                        humming_locks,
                                        total_tokens,
                                        kv_out_cols,
                                        QWEN4_HIDDEN_SIZE,
                                        d_block_in.as_ptr(),
                                        q_ptr as *const i8,
                                        s_ptr as *const f32,
                                        v_proj,
                                        d_v.as_mut_ptr(),
                                    )
                                })();
                                if let Some(m_ck) = act_mark {
                                    self.arena.restore(m_ck);
                                }
                                proj_res?;
                            }
                        } else {
                            dispatch_dense_prequant(
                                &self.aot,
                                cublas,
                                &self.stream,
                                self.num_sms,
                                self.decode_w8a8,
                                humming_locks,
                                total_tokens,
                                q_out_cols,
                                QWEN4_HIDDEN_SIZE,
                                d_block_in.as_ptr(),
                                std::ptr::null(),
                                std::ptr::null(),
                                q_proj,
                                d_q_gate.as_mut_ptr(),
                            )?;
                            dispatch_dense_prequant(
                                &self.aot,
                                cublas,
                                &self.stream,
                                self.num_sms,
                                self.decode_w8a8,
                                humming_locks,
                                total_tokens,
                                kv_out_cols,
                                QWEN4_HIDDEN_SIZE,
                                d_block_in.as_ptr(),
                                std::ptr::null(),
                                std::ptr::null(),
                                k_proj,
                                d_k.as_mut_ptr(),
                            )?;
                            dispatch_dense_prequant(
                                &self.aot,
                                cublas,
                                &self.stream,
                                self.num_sms,
                                self.decode_w8a8,
                                humming_locks,
                                total_tokens,
                                kv_out_cols,
                                QWEN4_HIDDEN_SIZE,
                                d_block_in.as_ptr(),
                                std::ptr::null(),
                                std::ptr::null(),
                                v_proj,
                                d_v.as_mut_ptr(),
                            )?;
                        }
                        (
                            d_q_gate.as_ptr(),
                            d_k.as_mut_ptr(),
                            d_v.as_mut_ptr(),
                            qi_ptr,
                            ki_ptr,
                        )
                    }
                };

                let d_q = self.arena.alloc(total_tokens * q_h * 256 * 2)?;
                let d_gate = self.arena.alloc(total_tokens * q_h * 256 * 2)?;
                let d_attn_out = self.arena.alloc(total_tokens * q_h * 256 * 2)?;

                let sel_width = view.sel_width;
                let idx_stride = (sel_width + 1) as usize;

                self.aot.qsa_split_qgate_fp16(
                    d_q_gate_ptr,
                    d_q.as_mut_ptr(),
                    d_gate.as_mut_ptr(),
                    total_tokens as i64,
                    q_h as i32,
                    256,
                    self.stream.raw(),
                )?;

                // Apply checkpoint static `k_scale`/`v_scale` when FP8 KV cache is active (1.0 if absent).
                let (kv_k_scale, kv_v_scale) = if kv_fmt == Sm75QsaKvFormat::Fp8 as i32 {
                    (w.k_scale, w.v_scale)
                } else {
                    (1.0f32, 1.0f32)
                };

                // W2 `§11r`: Single-launch fused QK-RMSNorm + partial NeoX RoPE + KV quant store
                // for pure-text QSA (replaces 4 launches/layer with 1!). Skipped when
                // `use_local_fp16_qsa_prefill` needs RMSNorm'd + RoPE'd FP16 `d_k_ptr` in-place.
                let mut fused_qknorm_rope_kv_done = false;
                if !use_local_fp16_qsa_prefill
                    && view.d_mrope_pos_3d.is_null()
                    && self.aot.has_fused_qknorm_rope_kv_store()
                {
                    match self.aot.fused_qknorm_rope_kv_store(
                        d_q.as_mut_ptr(),
                        d_k_ptr as *const c_void,
                        d_v_ptr as *const c_void,
                        w.q_norm.as_ptr(),
                        w.k_norm.as_ptr(),
                        view.d_rope_positions,
                        view.d_dcp_slot_mapping,
                        qsa_pool.k_cache.raw_mut_ptr(),
                        qsa_pool.v_cache.raw_mut_ptr(),
                        total_tokens as i32,
                        q_h as i32,
                        kv_h as i32,
                        256,
                        QWEN4_QSA_ROTARY_DIM,
                        QWEN4_QSA_PAGE_SIZE as i32,
                        kv_fmt,
                        1,
                        QWEN4_RMS_EPS,
                        QWEN4_ROPE_THETA,
                        kv_k_scale,
                        kv_v_scale,
                        self.stream.raw(),
                    ) {
                        Ok(()) => fused_qknorm_rope_kv_done = true,
                        Err(Sm75Error::AotKernel {
                            status: SM75_ERR_UNSUPPORTED,
                            ..
                        }) => {}
                        Err(err) => return Err(err),
                    }
                }
                if !fused_qknorm_rope_kv_done {
                    self.aot.qk_rmsnorm_fp16(
                        d_q.as_mut_ptr(),
                        w.q_norm.as_ptr(),
                        total_tokens as i64,
                        q_h as i32,
                        256,
                        QWEN4_RMS_EPS,
                        1,
                        self.stream.raw(),
                    )?;
                    self.aot.qk_rmsnorm_fp16(
                        d_k_ptr,
                        w.k_norm.as_ptr(),
                        total_tokens as i64,
                        kv_h as i32,
                        256,
                        QWEN4_RMS_EPS,
                        1,
                        self.stream.raw(),
                    )?;

                    if !view.d_mrope_pos_3d.is_null() && !view.d_mrope_cos_sin.is_null() {
                        let [sec_t, sec_h, sec_w] = DEFAULT_QWEN4_MROPE_SECTION;
                        self.aot.interleaved_mrope_3d_fp16(
                            d_q.as_mut_ptr(),
                            d_k_ptr,
                            view.d_mrope_pos_3d,
                            view.d_mrope_cos_sin,
                            total_tokens as i64,
                            q_h as i32,
                            kv_h as i32,
                            256,
                            QWEN4_QSA_ROTARY_DIM,
                            sec_t as i32,
                            sec_h as i32,
                            sec_w as i32,
                            self.stream.raw(),
                        )?;
                    } else {
                        self.aot.qsa_neox_partial_rope_fp16(
                            d_q.as_mut_ptr(),
                            d_k_ptr,
                            view.d_rope_positions,
                            total_tokens as i64,
                            q_h as i32,
                            kv_h as i32,
                            256,
                            QWEN4_QSA_ROTARY_DIM,
                            QWEN4_ROPE_THETA,
                            self.stream.raw(),
                        )?;
                    }

                    // Store main KV cache (DCP-interleaved when `dcp > 1`, full when `dcp == 1`).
                    self.aot.qsa_kv_quant_store(
                        d_k_ptr as *const c_void,
                        d_v_ptr as *const c_void,
                        view.d_dcp_slot_mapping,
                        qsa_pool.k_cache.raw_mut_ptr(),
                        qsa_pool.v_cache.raw_mut_ptr(),
                        total_tokens as i32,
                        kv_h as i32,
                        256,
                        QWEN4_QSA_PAGE_SIZE as i32,
                        kv_fmt,
                        kv_k_scale,
                        kv_v_scale,
                        self.stream.raw(),
                    )?;
                }
                if let Some(share) = local_kv_share {
                    let copy_bytes = total_tokens * kv_out_cols * 2;
                    let dst_off = share.tok_offset * kv_out_cols * 2;
                    self.runtime.memcpy_d2d_async(
                        (share.k_full as *mut u8).add(dst_off) as *mut c_void,
                        d_k_ptr as *const c_void,
                        copy_bytes,
                        &self.stream,
                    )?;
                    self.runtime.memcpy_d2d_async(
                        (share.v_full as *mut u8).add(dst_off) as *mut c_void,
                        d_v_ptr as *const c_void,
                        copy_bytes,
                        &self.stream,
                    )?;
                }

                // --- R1A-02/03: Real Qwen4 `compress_ratio = 4` Lossless FP16 QSA Indexer ---
                // Shared `view.d_block_table` (`comp_page_size = (16 * dcp) / 4`), persistent
                // slot-indexed `raw_k_ring`, single-kernel unbounded decode graph, and inverted
                // outer-KV / inner-row prefill loop matching `vllm-sm75`!
                let comp_page_size =
                    (QWEN4_QSA_PAGE_SIZE * self.dcp) / QWEN4_QSA_COMPRESS_RATIO;
                let block_topk = QWEN4_QSA_BLOCK_TOPK as i32; // 512
                // QA-H P0-4: Pre-validate strict step-1 causal visibility on host BEFORE selecting
                // `qsa_v0220_active` / `block_idx_stride=512`. Any batch with a non-step1 sequence
                // (`seq_vis_blocks > block_topk`) routes directly into the proven eager indexer +
                // `run_qsa_topk_fast_chunked` path with zero dummy-score fallback!
                let qsa_v0220_all_step1 = eager.is_some_and(|em| {
                    (0..num_seqs).all(|s_idx| {
                        let seq_tok_start = em.h_cu_seqlens[s_idx] as usize;
                        let seq_tok_end = em.h_cu_seqlens[s_idx + 1] as usize;
                        let seq_len = seq_tok_end - seq_tok_start;
                        if seq_len == 0 {
                            return true;
                        }
                        let seq_vis_blocks =
                            em.h_seq_max_vis[s_idx] / (QWEN4_QSA_COMPRESS_RATIO as i32);
                        if seq_vis_blocks <= block_topk {
                            return true;
                        }
                        let score_start_in_seq =
                            if use_local_fp16_qsa_prefill && !is_local_kv_continuation {
                                seq_len.min(QWEN4_QSA_OUTPUT_WIDTH)
                            } else {
                                0usize
                            };
                        let score_rows = seq_len.saturating_sub(score_start_in_seq);
                        if score_rows == 0 {
                            return true;
                        }
                        let tok_score_base = seq_tok_start + score_start_in_seq;
                        is_strict_step1_vis_slice(
                            &em.h_token_vis_lens[tok_score_base..tok_score_base + score_rows],
                        )
                    })
                });
                let qsa_v0220_active = allow_prefill_fast
                    && env_qsa_prefill_v0220_enabled()
                    && self.aot.has_qsa_sparse_prefill_v0220()
                    && w.indexer
                        .as_ref()
                        .is_some_and(|i| i.idx_heads == 4 && i.idx_dim == 128)
                    && qsa_v0220_all_step1;
                let block_idx_stride = if qsa_v0220_active {
                    QWEN4_QSA_BLOCK_TOPK // 512: direct ascending sorted block IDs for BQ=4 planner!
                } else {
                    QWEN4_QSA_BLOCK_TOPK + 1 // 513
                };
                // Defer `d_indices [T, 2052]` (`48-96 MiB` under Chunk-12K!) when v0.2.2.0
                // direct BQ=4 sparse flash prefill will consume sorted `d_block_indices`
                // directly, keeping `avail_plan >= seq_groups * 2064 * 5` (0 sync fallback!).
                let defer_d_indices = qsa_v0220_active
                    && w.indexer.is_some()
                    && qsa_pool.compressed_k_cache.is_some()
                    && qsa_pool.raw_k_ring.is_some()
                    && !use_local_fp16_qsa_prefill
                    && view.max_vis > QWEN4_QSA_OUTPUT_WIDTH as i32
                    && self.dcp == 2
                    && kv_fmt == Sm75QsaKvFormat::Fp8 as i32
                    && self.dcp_ws.is_some()
                    && (self.dcp2_peer_ce_stage.is_some() || self.dcp2_fp16_stage.is_some());
                let mut d_indices_ptr: *mut i32 = if defer_d_indices {
                    std::ptr::null_mut()
                } else {
                    self.arena
                        .alloc_typed::<i32>(total_tokens * idx_stride)?
                        .as_mut_ptr() as *mut i32
                };
                // Keep sorted `d_block_indices` alive across QSA attention when v0.2.2.0 direct
                // BQ=4 planner can consume it directly (eliminating `qsa_expand_block_indices`
                // AND `qsa_dcp_localize_packed_i32` on Prefill!).
                let mut d_v0220_sorted_blocks_ptr: *const i32 = std::ptr::null();
                let idx_mark = self.arena.checkpoint();
                if let (Some(ref idxw), Some(ref comp_k_cache), Some(ref raw_k_ring)) = (
                    &w.indexer,
                    &qsa_pool.compressed_k_cache,
                    &qsa_pool.raw_k_ring,
                ) {
                    let idx_rot = QWEN4_QSA_ROTARY_DIM.min(idxw.idx_dim as i32);
                    // Norm + partial RoPE on `q_idx` ONLY (`qsa_compress_store_fp16` pools raw K
                    // first, then applies Gemma RMSNorm + RoPE at `first_pos`!).
                    if let Some(ref qln) = idxw.q_layernorm {
                        self.aot.qk_rmsnorm_fp16(
                            d_q_idx_ptr,
                            qln.as_ptr(),
                            total_tokens as i64,
                            idxw.idx_heads as i32,
                            idxw.idx_dim as i32,
                            QWEN4_RMS_EPS,
                            1,
                            self.stream.raw(),
                        )?;
                    }
                    if !view.d_mrope_pos_3d.is_null() && !view.d_mrope_cos_sin.is_null() {
                        let [sec_t, sec_h, sec_w] = DEFAULT_QWEN4_MROPE_SECTION;
                        self.aot.interleaved_mrope_3d_fp16(
                            d_q_idx_ptr,
                            std::ptr::null_mut(),
                            view.d_mrope_pos_3d,
                            view.d_mrope_cos_sin,
                            total_tokens as i64,
                            idxw.idx_heads as i32,
                            0,
                            idxw.idx_dim as i32,
                            idx_rot,
                            sec_t as i32,
                            sec_h as i32,
                            sec_w as i32,
                            self.stream.raw(),
                        )?;
                    } else {
                        self.aot.qsa_neox_partial_rope_fp16(
                            d_q_idx_ptr,
                            std::ptr::null_mut(),
                            view.d_rope_positions,
                            total_tokens as i64,
                            idxw.idx_heads as i32,
                            0,
                            idxw.idx_dim as i32,
                            idx_rot,
                            QWEN4_ROPE_THETA,
                            self.stream.raw(),
                        )?;
                    }

                    let k_ln_ptr = idxw
                        .k_layernorm
                        .as_ref()
                        .map(|b| b.as_ptr())
                        .unwrap_or(std::ptr::null());
                    self.aot.qsa_compress_store_fp16(
                        d_k_idx_ptr as *const c_void,
                        view.d_positions_i64,
                        view.d_rope_positions_i64,
                        view.d_token_to_req,
                        raw_k_ring.raw_mut_ptr(),
                        k_ln_ptr,
                        view.d_block_table,
                        comp_k_cache.raw_mut_ptr(),
                        total_tokens as i32,
                        idxw.idx_dim as i32,
                        QWEN4_QSA_COMPRESS_RATIO as i32,
                        QWEN4_QSA_RING_CAP as i32,
                        comp_page_size as i32,
                        view.table_width as i32,
                        idx_rot,
                        QWEN4_ROPE_THETA,
                        QWEN4_RMS_EPS,
                        1,
                        self.stream.raw(),
                    )?;

                    let d_block_indices =
                        self.arena.alloc_typed::<i32>(total_tokens * block_idx_stride)?;

                    if view.in_cuda_graph {
                        // Unbounded single-kernel decode graph (`1..max_graph_ctx`, ZERO 64K cliff!):
                        // 1) `qsa_mqa_paged_decode_fp16` (GPU-driven `visible_blocks` early-exit)
                        // 2) `qsa_topk_fast(512)` (32-CTA 11-bit MSB hist; 0-score-read fast path when `vis_blk <= 512`)
                        // 3) `qsa_expand_block_indices(512, 513, 4)` -> `d_indices [T, 2052]`
                        let max_comp_blocks = (view.table_width * comp_page_size) as i32;
                        let decode_query_len = if view.uniform_seq_len && num_seqs > 0 {
                            (total_tokens / num_seqs) as i32
                        } else {
                            1i32
                        };
                        let d_scores_f32 = self
                            .arena
                            .alloc_typed::<f32>(total_tokens * (max_comp_blocks as usize))?;

                        // W2 `§11r`: SM75 HMMA `m16n8k8` QSA Indexer Scorer (2-4x faster) with
                        // transparent fallback to `qsa_mqa_paged_decode_fp16`.
                        let mut hmma_scored = false;
                        if self.aot.has_qsa_union_scorer() {
                            match self.aot.qsa_scorer_hmma_m16n8k8(
                                d_q_idx_ptr as *const c_void,
                                comp_k_cache.as_ptr(),
                                view.d_block_table,
                                view.d_token_to_req,
                                view.d_visible_blocks,
                                std::ptr::null(),
                                d_scores_f32.as_mut_ptr() as *mut f32,
                                total_tokens as i32,
                                num_seqs as i32,
                                decode_query_len,
                                idxw.idx_heads as i32,
                                idxw.idx_dim as i32,
                                comp_page_size as i32,
                                view.table_width as i32,
                                max_comp_blocks,
                                1.0f32,
                                self.stream.raw(),
                            ) {
                                Ok(()) => hmma_scored = true,
                                Err(Sm75Error::AotKernel {
                                    status: SM75_ERR_UNSUPPORTED,
                                    ..
                                }) => {}
                                Err(err) => return Err(err),
                            }
                        }
                        if !hmma_scored {
                            self.aot.qsa_mqa_paged_decode_fp16(
                                d_q_idx_ptr as *const c_void,
                                comp_k_cache.as_ptr(),
                                view.d_block_table,
                                view.d_token_to_req,
                                view.d_visible_blocks,
                                d_scores_f32.as_mut_ptr() as *mut f32,
                                total_tokens as i32,
                                num_seqs as i32,
                                decode_query_len,
                                idxw.idx_heads as i32,
                                idxw.idx_dim as i32,
                                comp_page_size as i32,
                                view.table_width as i32,
                                max_comp_blocks,
                                1.0f32,
                                self.stream.raw(),
                            )?;
                        }
                        let topk_ws_bytes = total_tokens * SM75_QSA_TOPK_FAST_WS_PER_TOKEN;
                        let d_topk_ws = self.arena.alloc(topk_ws_bytes)?;
                        self.aot.qsa_topk_fast(
                            d_scores_f32.as_ptr() as *const f32,
                            view.d_visible_blocks,
                            d_block_indices.as_mut_ptr() as *mut i32,
                            d_topk_ws.as_mut_ptr(),
                            topk_ws_bytes as i32,
                            total_tokens as i32,
                            max_comp_blocks,
                            block_topk,
                            self.stream.raw(),
                        )?;
                        self.aot.qsa_expand_block_indices(
                            d_block_indices.as_ptr() as *const i32,
                            view.d_positions_i64,
                            view.d_visible_blocks,
                            d_indices_ptr,
                            total_tokens as i32,
                            block_topk,
                            block_idx_stride as i32,
                            QWEN4_QSA_COMPRESS_RATIO as i32,
                            self.stream.raw(),
                        )?;
                    } else if use_local_fp16_qsa_prefill
                        && !is_local_kv_continuation
                        && view.max_vis <= QWEN4_QSA_OUTPUT_WIDTH as i32
                    {
                        // P0-4: `comp_k_cache` & `raw_k_ring` are populated above, and all
                        // tokens have `vis <= 2051` so local dense `fa2_d256` handles 100%
                        // of attention without reading `d_indices`!
                    } else if qsa_v0220_active {
                        // Contract C-106 v0.2.2.0 128K-1M Causal SMEM Indexer + 2-Pass Sorted TopK-512:
                        // - Causal-area-balanced TP4 row split (16-row aligned equal-FLOP trapezoids!)
                        // - `qsa_indexer_causal_smem_fp16out` (reads paged `comp_k_cache` directly,
                        //   writes 2B ord15 u16 scores -> removes 64K cap, supports 128K-1M!)
                        // - `qsa_topk512_2pass_sorted` (1 launch/chunk emitting strictly ascending
                        //   block IDs directly into stride-512 `d_block_indices`!)
                        let em = eager.expect("eager host meta required for v0220 indexer");
                        let d_dummy_u16 = self.arena.alloc(16)?;
                        for s_idx in 0..num_seqs {
                            let slot = em.h_state_indices[s_idx] as usize;
                            let seq_tok_start = em.h_cu_seqlens[s_idx] as usize;
                            let seq_tok_end = em.h_cu_seqlens[s_idx + 1] as usize;
                            let seq_len = seq_tok_end - seq_tok_start;
                            if seq_len == 0 {
                                continue;
                            }
                            let seq_vis = em.h_seq_max_vis[s_idx];
                            let seq_vis_blocks =
                                seq_vis / (QWEN4_QSA_COMPRESS_RATIO as i32);
                            let blk_idx_seq = (d_block_indices.as_mut_ptr() as *mut i32)
                                .add(seq_tok_start * block_idx_stride);
                            let vis_blk_seq = view.d_visible_blocks.add(seq_tok_start);

                            if seq_vis_blocks <= block_topk {
                                self.aot.qsa_topk512_2pass_sorted(
                                    d_dummy_u16.as_ptr() as *const u16,
                                    vis_blk_seq,
                                    blk_idx_seq,
                                    seq_len as i32,
                                    seq_vis_blocks.max(1),
                                    block_topk,
                                    self.stream.raw(),
                                )?;
                                continue;
                            }

                            let bt_row = view.d_block_table.add(slot * view.table_width);
                            let score_start_in_seq =
                                if use_local_fp16_qsa_prefill && !is_local_kv_continuation {
                                    seq_len.min(QWEN4_QSA_OUTPUT_WIDTH)
                                } else {
                                    0usize
                                };
                            let score_rows = seq_len.saturating_sub(score_start_in_seq);
                            if score_rows == 0 {
                                continue;
                            }
                            let blk_idx_score_base =
                                blk_idx_seq.add(score_start_in_seq * block_idx_stride);
                            let tok_score_base = seq_tok_start + score_start_in_seq;

                            let use_tp_shard = score_rows >= self.tp * 16
                                && self.tp > 1
                                && (self.has_fast_prefill_all_gather_i32(view.in_cuda_graph)
                                    || (self.runtime.has_nccl() && self.nccl_comm.is_some()));

                            let smark = self.arena.checkpoint();
                            let (tp_bounds, max_rows_tp, my_start, my_count, dst_local_ptr, all_gather_buf) =
                                if use_tp_shard {
                                    let p_prefix =
                                        (em.h_token_vis_lens[tok_score_base] - 1).max(0) as usize;
                                    let bounds = compute_causal_area_tp_row_bounds(
                                        score_rows,
                                        p_prefix,
                                        self.tp,
                                    );
                                    let max_r = (0..self.tp)
                                        .map(|r| bounds[r + 1] - bounds[r])
                                        .max()
                                        .unwrap_or(0)
                                        .max(1);
                                    let ms = bounds[self.rank];
                                    let mc = bounds[self.rank + 1] - ms;
                                    let d_loc = self
                                        .arena
                                        .alloc_typed::<i32>(max_r * block_idx_stride)?;
                                    let d_all = self.arena.alloc_typed::<i32>(
                                        max_r * self.tp * block_idx_stride,
                                    )?;
                                    (
                                        bounds,
                                        max_r,
                                        ms,
                                        mc,
                                        d_loc.as_mut_ptr() as *mut i32,
                                        Some(d_all.as_mut_ptr() as *mut i32),
                                    )
                                } else {
                                    (
                                        vec![0, score_rows],
                                        score_rows,
                                        0,
                                        score_rows,
                                        blk_idx_score_base,
                                        None,
                                    )
                                };

                            if my_count > 0 {
                                let seq_vis_blk_u = seq_vis_blocks as usize;
                                // 2 B/elem ord15 u16 scores -> up to 128 rows @ 256K blocks (1M ctx) in 64 MiB!
                                let score_budget = self
                                    .arena
                                    .remaining_bytes()
                                    .saturating_sub(32 * 1024 * 1024)
                                    .min(64 * 1024 * 1024)
                                    .max(seq_vis_blk_u.max(1) * 2);
                                let cap_rows =
                                    (score_budget / (seq_vis_blk_u.max(1) * 2)).clamp(1, 1024);
                                let row_chunk = my_count.min(cap_rows);
                                let d_scores_u16 = self
                                    .arena
                                    .alloc_typed::<u16>(row_chunk * seq_vis_blk_u)?;

                                let mut r_off = 0usize;
                                while r_off < my_count {
                                    let rc = (my_count - r_off).min(row_chunk);
                                    let g_row_base = tok_score_base + my_start + r_off;
                                    let seq_start_pos = (em.h_token_vis_lens[g_row_base] - 1).max(0);
                                    let last_vis_blk = (em.h_token_vis_lens[g_row_base + rc - 1]
                                        / (QWEN4_QSA_COMPRESS_RATIO as i32))
                                        .clamp(1, seq_vis_blocks);
                                    if last_vis_blk <= block_topk {
                                        self.aot.qsa_topk512_2pass_sorted(
                                            d_dummy_u16.as_ptr() as *const u16,
                                            view.d_visible_blocks.add(g_row_base),
                                            dst_local_ptr.add(r_off * block_idx_stride),
                                            rc as i32,
                                            last_vis_blk,
                                            block_topk,
                                            self.stream.raw(),
                                        )?;
                                    } else {
                                        let q_chunk = (d_q_idx_ptr as *const u8)
                                            .add(g_row_base * idx_q_cols * 2)
                                            as *const c_void;
                                        self.aot.qsa_indexer_causal_smem_fp16out(
                                            q_chunk,
                                            comp_k_cache.as_ptr(),
                                            bt_row,
                                            std::ptr::null(),
                                            d_scores_u16.as_mut_ptr() as *mut u16,
                                            0,
                                            rc as i32,
                                            seq_start_pos,
                                            last_vis_blk,
                                            comp_page_size as i32,
                                            Sm75QsaKvFormat::Fp16 as i32,
                                            self.stream.raw(),
                                        )?;
                                        self.aot.qsa_topk512_2pass_sorted(
                                            d_scores_u16.as_ptr() as *const u16,
                                            view.d_visible_blocks.add(g_row_base),
                                            dst_local_ptr.add(r_off * block_idx_stride),
                                            rc as i32,
                                            last_vis_blk,
                                            block_topk,
                                            self.stream.raw(),
                                        )?;
                                    }
                                    r_off += rc;
                                }
                            }

                            if let Some(d_all_ptr) = all_gather_buf {
                                // Contract C-402: Route QSA Indexer `i32` AllGather through the
                                // active fast Prefill AR backend (`DirectP2pButterfly` /
                                // `HierP2pHostPinned` / `HostPinnedAllReduceState` /
                                // `HostPinnedAsyncCoarse`, all auto-tiled), never falling back
                                // to blocking `NcclComm::all_gather_i32`!
                                self.prefill_all_gather_i32(
                                    dst_local_ptr as *const i32,
                                    d_all_ptr,
                                    max_rows_tp * block_idx_stride,
                                    view.in_cuda_graph,
                                )?;
                                for r in 0..self.tp {
                                    let r_start = tp_bounds[r];
                                    let r_cnt = tp_bounds[r + 1] - r_start;
                                    if r_cnt > 0 {
                                        self.runtime.memcpy_d2d_async(
                                            blk_idx_score_base.add(r_start * block_idx_stride)
                                                as *mut c_void,
                                            d_all_ptr.add(r * max_rows_tp * block_idx_stride)
                                                as *const c_void,
                                            r_cnt * block_idx_stride * 4,
                                            &self.stream,
                                        )?;
                                    }
                                }
                            }
                            self.arena.restore(smark);
                        }

                        d_v0220_sorted_blocks_ptr = d_block_indices.as_ptr() as *const i32;
                        // Defer `qsa_expand_block_indices` so direct BQ=4 sparse prefill skips it!
                    } else {
                        // Eager Prefill & Decode (P0-4):
                        // - `seq_vis_blocks <= 512`: `qsa_topk_fast` 0-score-read fast path
                        // - `seq_len <= 8`: single-kernel `qsa_mqa_paged_decode_fp16` / HMMA
                        // - `seq_len > 8`: lower-triangular `qsa_indexer_causal_scores_fp16`
                        //   (halves FLOPs & skips dense `[0..2051)` rows on local FA2 prefill)
                        //   + chunked `qsa_topk_fast` replacing slow `qsa_persistent_topk`!
                        let em = eager.expect("eager host meta required for eager indexer");
                        for s_idx in 0..num_seqs {
                            let slot = em.h_state_indices[s_idx] as usize;
                            let seq_tok_start = em.h_cu_seqlens[s_idx] as usize;
                            let seq_tok_end = em.h_cu_seqlens[s_idx + 1] as usize;
                            let seq_len = seq_tok_end - seq_tok_start;
                            if seq_len == 0 {
                                continue;
                            }
                            let seq_vis = em.h_seq_max_vis[s_idx];
                            let seq_vis_blocks =
                                seq_vis / (QWEN4_QSA_COMPRESS_RATIO as i32);
                            let blk_idx_seq = (d_block_indices.as_mut_ptr() as *mut i32)
                                .add(seq_tok_start * block_idx_stride);
                            let vis_blk_seq = view.d_visible_blocks.add(seq_tok_start);

                            if seq_vis_blocks <= block_topk {
                                run_qsa_topk_fast_chunked(
                                    &self.aot,
                                    &self.stream,
                                    &mut self.arena,
                                    std::ptr::null(),
                                    vis_blk_seq,
                                    blk_idx_seq,
                                    seq_len,
                                    seq_vis_blocks.max(1) as usize,
                                    block_topk as usize,
                                )?;
                                continue;
                            }

                            let seq_vis_blk_u = seq_vis_blocks as usize;
                            // Cover ALL `seq_len <= MAX_DECODE_GRAPH_TOKENS` (`1..=64`, e.g. cold
                            // SSD-restore tails `T = 4, 9, 13, 32, 64` at `256K..1M`!) with pure-GPU
                            // `qsa_scorer_hmma_m16n8k8` / `qsa_mqa_paged_decode_fp16` + `qsa_topk_fast`:
                            // ZERO NCCL calls, ZERO 64K cap, chunked to <=64 MiB `d_scores_f32`!
                            if seq_len <= MAX_DECODE_GRAPH_TOKENS {
                                let smark = self.arena.checkpoint();
                                let cap_rows = (64 * 1024 * 1024usize
                                    / (seq_vis_blk_u.max(1) * 4))
                                    .clamp(1, seq_len);
                                let row_chunk = seq_len.min(cap_rows);
                                let d_scores_f32 =
                                    self.arena.alloc_typed::<f32>(row_chunk * seq_vis_blk_u)?;
                                let topk_ws_bytes = row_chunk * SM75_QSA_TOPK_FAST_WS_PER_TOKEN;
                                let d_topk_ws = self.arena.alloc(topk_ws_bytes)?;

                                let mut r_off = 0usize;
                                while r_off < seq_len {
                                    let rc = (seq_len - r_off).min(row_chunk);
                                    let q_sub = (d_q_idx_ptr as *const u8)
                                        .add((seq_tok_start + r_off) * idx_q_cols * 2)
                                        as *const c_void;
                                    let t2r_sub = view.d_token_to_req.add(seq_tok_start + r_off);
                                    let vis_sub = vis_blk_seq.add(r_off);
                                    let blk_sub = blk_idx_seq.add(r_off * block_idx_stride);
                                    let q_group = if rc <= 8 {
                                        rc as i32
                                    } else if rc % 8 == 0 {
                                        8
                                    } else if rc % 4 == 0 {
                                        4
                                    } else {
                                        1
                                    };
                                    let q_reqs = if rc <= 8 { 1 } else { 0 };
                                    let mut hmma_scored = false;
                                    if self.aot.has_qsa_union_scorer() {
                                        match self.aot.qsa_scorer_hmma_m16n8k8(
                                            q_sub,
                                            comp_k_cache.as_ptr(),
                                            view.d_block_table,
                                            t2r_sub,
                                            vis_sub,
                                            std::ptr::null(),
                                            d_scores_f32.as_mut_ptr() as *mut f32,
                                            rc as i32,
                                            q_reqs,
                                            q_group,
                                            idxw.idx_heads as i32,
                                            idxw.idx_dim as i32,
                                            comp_page_size as i32,
                                            view.table_width as i32,
                                            seq_vis_blocks,
                                            1.0f32,
                                            self.stream.raw(),
                                        ) {
                                            Ok(()) => hmma_scored = true,
                                            Err(Sm75Error::AotKernel {
                                                status: SM75_ERR_UNSUPPORTED,
                                                ..
                                            }) => {}
                                            Err(err) => return Err(err),
                                        }
                                    }
                                    if !hmma_scored {
                                        self.aot.qsa_mqa_paged_decode_fp16(
                                            q_sub,
                                            comp_k_cache.as_ptr(),
                                            view.d_block_table,
                                            t2r_sub,
                                            vis_sub,
                                            d_scores_f32.as_mut_ptr() as *mut f32,
                                            rc as i32,
                                            q_reqs,
                                            q_group,
                                            idxw.idx_heads as i32,
                                            idxw.idx_dim as i32,
                                            comp_page_size as i32,
                                            view.table_width as i32,
                                            seq_vis_blocks,
                                            1.0f32,
                                            self.stream.raw(),
                                        )?;
                                    }
                                    self.aot.qsa_topk_fast(
                                        d_scores_f32.as_ptr() as *const f32,
                                        vis_sub,
                                        blk_sub,
                                        d_topk_ws.as_mut_ptr(),
                                        (rc * SM75_QSA_TOPK_FAST_WS_PER_TOKEN) as i32,
                                        rc as i32,
                                        seq_vis_blocks,
                                        block_topk,
                                        self.stream.raw(),
                                    )?;
                                    r_off += rc;
                                }
                                self.arena.restore(smark);
                                continue;
                            }

                            let bt_row = view.d_block_table.add(slot * view.table_width);
                            // When local FA2 handles `[0..2051)`, skip scoring those dense prefix
                            // rows (cuts 50% of Indexer compute at T=4096!).
                            let score_start_in_seq =
                                if use_local_fp16_qsa_prefill && !is_local_kv_continuation {
                                    seq_len.min(QWEN4_QSA_OUTPUT_WIDTH)
                                } else {
                                    0usize
                                };
                            let score_rows = seq_len.saturating_sub(score_start_in_seq);
                            if score_rows == 0 {
                                continue;
                            }
                            let blk_idx_score_base =
                                blk_idx_seq.add(score_start_in_seq * block_idx_stride);
                            let tok_score_base = seq_tok_start + score_start_in_seq;
                            let use_tp_shard = score_rows >= self.tp * 4
                                && self.tp > 1
                                && (self.has_fast_prefill_all_gather_i32(view.in_cuda_graph)
                                    || (self.runtime.has_nccl() && self.nccl_comm.is_some()));

                            let smark = self.arena.checkpoint();
                            let (rows_local, my_start, my_count, dst_local_ptr, all_gather_buf) =
                                if use_tp_shard {
                                    let rl = score_rows.div_ceil(self.tp);
                                    let ms = (self.rank * rl).min(score_rows);
                                    let me = ((self.rank + 1) * rl).min(score_rows);
                                    let d_loc = self
                                        .arena
                                        .alloc_typed::<i32>(rl * block_idx_stride)?;
                                    let d_all = self.arena.alloc_typed::<i32>(
                                        rl * self.tp * block_idx_stride,
                                    )?;
                                    (
                                        rl,
                                        ms,
                                        me - ms,
                                        d_loc.as_mut_ptr() as *mut i32,
                                        Some(d_all.as_mut_ptr() as *mut i32),
                                    )
                                } else {
                                    (score_rows, 0, score_rows, blk_idx_score_base, None)
                                };

                            if my_count > 0 {
                                // P1-5: Causal fast path requires `h_token_vis_lens` to step
                                // strictly by `+1` across all rows handled in this slice so
                                // `k_pos <= (q_start_tok + qi) / compress_ratio` never drops
                                // any visible compressed block; otherwise fall back safely!
                                let my_vis_slice = &em.h_token_vis_lens
                                    [tok_score_base + my_start
                                        ..tok_score_base + my_start + my_count];
                                let use_causal_indexer = self.aot.has_qsa_indexer_causal()
                                    && seq_vis_blk_u <= 16_384
                                    && is_strict_step1_vis_slice(my_vis_slice);
                                if use_causal_indexer {
                                    let cap_rows = (32 * 1024 * 1024usize
                                        / (seq_vis_blk_u.max(1) * 4))
                                        .clamp(1, 512);
                                    let row_chunk = my_count.min(cap_rows);
                                    let d_k_chunk =
                                        self.arena.alloc(seq_vis_blk_u * idxw.idx_dim * 2)?;
                                    let d_scores_f32 = self
                                        .arena
                                        .alloc_typed::<f32>(row_chunk * seq_vis_blk_u)?;

                                    let mut r_off = 0usize;
                                    while r_off < my_count {
                                        let rc = (my_count - r_off).min(row_chunk);
                                        let g_row_base = tok_score_base + my_start + r_off;
                                        let q_start_tok = em.h_token_vis_lens[g_row_base].max(0);
                                        let last_vis_blk = (em.h_token_vis_lens
                                            [g_row_base + rc - 1]
                                            / (QWEN4_QSA_COMPRESS_RATIO as i32))
                                            .clamp(1, seq_vis_blocks);

                                        if last_vis_blk <= block_topk {
                                            run_qsa_topk_fast_chunked(
                                                &self.aot,
                                                &self.stream,
                                                &mut self.arena,
                                                std::ptr::null(),
                                                view.d_visible_blocks.add(g_row_base),
                                                dst_local_ptr.add(r_off * block_idx_stride),
                                                rc,
                                                last_vis_blk as usize,
                                                block_topk as usize,
                                            )?;
                                        } else {
                                            self.aot.qsa_dequant_kv_range_fp16(
                                                comp_k_cache.as_ptr(),
                                                std::ptr::null(),
                                                bt_row,
                                                std::ptr::null(),
                                                std::ptr::null(),
                                                d_k_chunk.as_mut_ptr(),
                                                std::ptr::null_mut(),
                                                0,
                                                last_vis_blk,
                                                self.num_kv_blocks as i32,
                                                comp_page_size as i32,
                                                view.table_width as i32,
                                                1,
                                                0,
                                                idxw.idx_dim as i32,
                                                Sm75QsaKvFormat::Fp16 as i32,
                                                self.stream.raw(),
                                            )?;
                                            let q_chunk = (d_q_idx_ptr as *const u8)
                                                .add(g_row_base * idx_q_cols * 2)
                                                as *const c_void;
                                            self.aot.qsa_indexer_causal_scores_fp16(
                                                q_chunk,
                                                d_k_chunk.as_ptr(),
                                                std::ptr::null(),
                                                d_scores_f32.as_mut_ptr() as *mut f32,
                                                rc as i32,
                                                last_vis_blk,
                                                idxw.idx_dim as i32,
                                                idxw.idx_heads as i32,
                                                q_start_tok,
                                                QWEN4_QSA_COMPRESS_RATIO as i32,
                                                self.stream.raw(),
                                            )?;
                                            run_qsa_topk_fast_chunked(
                                                &self.aot,
                                                &self.stream,
                                                &mut self.arena,
                                                d_scores_f32.as_ptr() as *const f32,
                                                view.d_visible_blocks.add(g_row_base),
                                                dst_local_ptr.add(r_off * block_idx_stride),
                                                rc,
                                                last_vis_blk as usize,
                                                block_topk as usize,
                                            )?;
                                        }
                                        r_off += rc;
                                    }
                                } else {
                                    let cap_rows = (64 * 1024 * 1024usize
                                        / (seq_vis_blk_u.max(1) * 4))
                                        .max(1);
                                    let row_chunk = my_count.min(cap_rows);
                                    let kv_tile = INDEXER_PREFILL_KV_TILE.min(seq_vis_blk_u);
                                    let row_tile = INDEXER_PREFILL_ROW_TILE.min(row_chunk);
                                    let d_k_tile =
                                        self.arena.alloc(kv_tile * idxw.idx_dim * 2)?;
                                    let d_raw_scores = self.arena.alloc(
                                        row_tile * idxw.idx_heads * kv_tile * 2,
                                    )?;
                                    let d_scores_f32 = self
                                        .arena
                                        .alloc_typed::<f32>(row_chunk * seq_vis_blk_u)?;

                                    let mut r_off = 0usize;
                                    while r_off < my_count {
                                        let rc = (my_count - r_off).min(row_chunk);
                                        let g_row_base = tok_score_base + my_start + r_off;

                                        let mut kv_off = 0usize;
                                        while kv_off < seq_vis_blk_u {
                                            let ct_kv = (seq_vis_blk_u - kv_off).min(kv_tile);
                                            self.aot.qsa_dequant_kv_range_fp16(
                                                comp_k_cache.as_ptr(),
                                                std::ptr::null(),
                                                bt_row,
                                                std::ptr::null(),
                                                std::ptr::null(),
                                                d_k_tile.as_mut_ptr(),
                                                std::ptr::null_mut(),
                                                kv_off as i32,
                                                ct_kv as i32,
                                                self.num_kv_blocks as i32,
                                                comp_page_size as i32,
                                                view.table_width as i32,
                                                1,
                                                0,
                                                idxw.idx_dim as i32,
                                                Sm75QsaKvFormat::Fp16 as i32,
                                                self.stream.raw(),
                                            )?;

                                            let mut r_sub = 0usize;
                                            while r_sub < rc {
                                                let r_ct = (rc - r_sub).min(row_tile);
                                                let q_sub = (d_q_idx_ptr as *const u8)
                                                    .add((g_row_base + r_sub) * idx_q_cols * 2)
                                                    as *const c_void;
                                                let vis_sub = view
                                                    .d_visible_blocks
                                                    .add(g_row_base + r_sub);
                                                let scores_sub =
                                                    (d_scores_f32.as_mut_ptr() as *mut f32)
                                                        .add(r_sub * seq_vis_blk_u);
                                                linear_f16_nt(
                                                    cublas,
                                                    &self.aot,
                                                    &self.stream,
                                                    r_ct * idxw.idx_heads,
                                                    ct_kv,
                                                    idxw.idx_dim,
                                                    q_sub,
                                                    d_k_tile.as_ptr(),
                                                    d_raw_scores.as_mut_ptr(),
                                                )?;
                                                self.aot.qsa_relu_sum_4heads_fp16(
                                                    d_raw_scores.as_ptr(),
                                                    vis_sub,
                                                    scores_sub,
                                                    r_ct as i32,
                                                    ct_kv as i32,
                                                    kv_off as i32,
                                                    seq_vis_blocks,
                                                    1.0f32,
                                                    self.stream.raw(),
                                                )?;
                                                r_sub += r_ct;
                                            }
                                            kv_off += ct_kv;
                                        }

                                        run_qsa_topk_fast_chunked(
                                            &self.aot,
                                            &self.stream,
                                            &mut self.arena,
                                            d_scores_f32.as_ptr() as *const f32,
                                            view.d_visible_blocks.add(g_row_base),
                                            dst_local_ptr.add(r_off * block_idx_stride),
                                            rc,
                                            seq_vis_blk_u,
                                            block_topk as usize,
                                        )?;
                                        r_off += rc;
                                    }
                                }
                            }

                            if let Some(d_all_ptr) = all_gather_buf {
                                self.prefill_all_gather_i32(
                                    dst_local_ptr as *const i32,
                                    d_all_ptr,
                                    rows_local * block_idx_stride,
                                    view.in_cuda_graph,
                                )?;
                                self.runtime.memcpy_d2d_async(
                                    blk_idx_score_base as *mut c_void,
                                    d_all_ptr as *const c_void,
                                    score_rows * block_idx_stride * 4,
                                    &self.stream,
                                )?;
                            }
                            self.arena.restore(smark);
                        }

                        self.aot.qsa_expand_block_indices(
                            d_block_indices.as_ptr() as *const i32,
                            view.d_positions_i64,
                            view.d_visible_blocks,
                            d_indices_ptr,
                            total_tokens as i32,
                            block_topk,
                            block_idx_stride as i32,
                            QWEN4_QSA_COMPRESS_RATIO as i32,
                            self.stream.raw(),
                        )?;
                    }
                } else if view.max_vis <= sel_width {
                    self.aot.qsa_persistent_topk(
                        d_q.as_ptr() as *const f32,
                        view.d_token_vis_lens,
                        d_indices_ptr,
                        total_tokens as i32,
                        sel_width,
                        sel_width,
                        self.stream.raw(),
                    )?;
                } else {
                    // Fallback sink + sliding window if checkpoint omitted indexer weights.
                    let em = eager.expect("eager host meta required for sink fallback");
                    let mut host_idx = vec![-1i32; total_tokens * idx_stride];
                    for t in 0..total_tokens {
                        let vis = em.h_token_vis_lens[t];
                        let base = t * idx_stride;
                        if vis <= sel_width {
                            for p in 0..vis {
                                host_idx[base + p as usize] = p;
                            }
                            host_idx[base + sel_width as usize] = vis;
                        } else {
                            let sinks = 64i32.min(sel_width / 4);
                            let recent = sel_width - sinks;
                            for p in 0..sinks {
                                host_idx[base + p as usize] = p;
                            }
                            let start_r = vis - recent;
                            for j in 0..recent {
                                host_idx[base + (sinks + j) as usize] = start_r + j;
                            }
                            host_idx[base + sel_width as usize] = sel_width;
                        }
                    }
                    self.runtime.memcpy_h2d_async(
                        d_indices_ptr as *mut c_void,
                        bytemuck::cast_slice(&host_idx),
                        &self.stream,
                    )?;
                    self.stream.synchronize()?;
                }
                if d_v0220_sorted_blocks_ptr.is_null() {
                    self.arena.restore(idx_mark);
                }
                prof_end_opt(
                    &mut self.profiler,
                    &self.runtime,
                    &self.stream,
                    prof_on,
                    t_qsa_proj,
                    PROF_QSA_PROJ_IDX,
                )?;

                // --- QSA WMMA Attention with Adaptive Split-K + Fused Gated Direct UVA DCP2/4 ---
                let t_qsa_attn =
                    prof_begin_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on)?;
                let stride_kv_head = kv_row_elems;
                let stride_kv_page = (kv_h as i64) * stride_kv_head;
                let stride_kv_block = (QWEN4_QSA_PAGE_SIZE as i64) * stride_kv_page;

                let max_tiles = ((sel_width + 31) / 32).clamp(1, 65);
                let desired_splits = if total_tokens <= 2 {
                    32
                } else if total_tokens <= 8 {
                    16
                } else if total_tokens <= 32 {
                    8
                } else if total_tokens <= 64 {
                    4
                } else {
                    1
                };
                let num_splits = desired_splits.min(max_tiles).max(1);

                let qsa_group_q_len = if view.uniform_seq_len && num_seqs > 0 {
                    (total_tokens / num_seqs) as i32
                } else {
                    1i32
                };
                let mut qsa_exec_mark = self.arena.checkpoint();
                let mut qsa_prefill_fa2_done = false;

                // Contract C-402 / C-403 / C-106 Direct BQ=4 & Adaptive Long-Context BQ=2 Sparse
                // Flash Prefill + Lossless Pair-Local CE-DMA DCP2 (`allgather_q_fp16` + `reduce_fp16_gated`):
                // Routes EVERY `max_vis > 2051` DCP=2 FP8 prefill (including `4K MB1 2048..4096` and
                // `8K..131K MB0 0..4096/6144`!) directly into native SM75 PTX sparse flash kernels,
                // switching adaptively from `Bq=4` to `Bq=2` when `seq_max_vis >= SM75_QSA_BQ2_MIN_VIS`
                // (default `0` = opt-in disabled so 16K..131K stay on faster `Bq=4` on 56-SM Turing).
                if !d_v0220_sorted_blocks_ptr.is_null()
                    && !use_local_fp16_qsa_prefill
                    && view.max_vis > QWEN4_QSA_OUTPUT_WIDTH as i32
                    && self.dcp == 2
                    && kv_fmt == Sm75QsaKvFormat::Fp8 as i32
                    && self.dcp_ws.is_some()
                    && (self.dcp2_peer_ce_stage.is_some() || self.dcp2_fp16_stage.is_some())
                {
                    let em = eager.expect("eager host meta required for v0220 BQ4/BQ2 sparse prefill");
                    let dcp_ws = self.dcp_ws.as_ref().unwrap();
                    let total_dcp_heads = self.dcp * q_h;
                    let d_q_all = self
                        .arena
                        .alloc(total_tokens * total_dcp_heads * 256 * 2)?;
                    let d_local_o_fp16 = self
                        .arena
                        .alloc(total_tokens * total_dcp_heads * 256 * 2)?;
                    let d_local_lse_f32_2 = self
                        .arena
                        .alloc_typed::<f32>(total_tokens * total_dcp_heads * 2)?;
                    // Contract C-402: Use pre-uploaded per-layer FP8 V-scales (ZERO pageable H2D!).
                    let v_scales_ptr = qsa_pool
                        .d_v_scales_fp8
                        .as_ref()
                        .map_or(std::ptr::null(), |b| b.as_ptr() as *const f32);

                    Self::dcp_allgather_q_fp16(
                        &self.aot,
                        &self.stream,
                        self.dcp,
                        self.dcp_rank,
                        dcp_ws,
                        self.dcp2_peer_ce_stage.as_deref(),
                        self.host_pinned_dcp.as_deref(),
                        d_q.as_ptr(),
                        d_q_all.as_mut_ptr(),
                        total_tokens,
                        q_h,
                        allow_prefill_fast,
                    )?;

                    let bq2_min_vis = env_qsa_bq2_min_vis();
                    let has_bq2 = self.aot.has_qsa_sparse_bq2_prefill();
                    let mut all_bq_ok = true;
                    for s_idx in 0..num_seqs {
                        let slot = em.h_state_indices[s_idx] as usize;
                        let seq_tok_start = em.h_cu_seqlens[s_idx] as usize;
                        let seq_tok_end = em.h_cu_seqlens[s_idx + 1] as usize;
                        let seq_len = seq_tok_end - seq_tok_start;
                        if seq_len == 0 {
                            continue;
                        }
                        let use_bq2 = has_bq2
                            && bq2_min_vis.is_some_and(|min_v| em.h_seq_max_vis[s_idx] >= min_v);
                        let (group_q, zero_ovf_cap, zero_ovf_min) = if use_bq2 {
                            // Bq=2: 2 rows * (512 + 1 tail) = 1026 <= SM75_QSA_BQ2_MAX_UNION_BLOCKS (1032)
                            (2usize, SM75_QSA_BQ2_MAX_UNION_BLOCKS, 1026usize)
                        } else {
                            // Bq=4: 4 rows * (512 + 1 tail) = 2052 <= 2064
                            (4usize, 2064usize, 2052usize)
                        };
                        let seq_groups = seq_len.div_ceil(group_q);
                        // Inside `pmark`, only `d_plan_blocks`, `d_plan_masks8`, and `d_plan_counts`
                        // are allocated and restored immediately per sequence; reserve 1 MiB so
                        // `avail_plan` fits `zero_ovf_cap` under Chunk-12K (0 sync fallback!).
                        let avail_plan = self
                            .arena
                            .remaining_bytes()
                            .saturating_sub(1024 * 1024);
                        let max_union_blocks = if seq_groups * zero_ovf_cap * 5 <= avail_plan {
                            zero_ovf_cap
                        } else {
                            (avail_plan / (seq_groups.max(1) * 5)).clamp(512, zero_ovf_cap)
                        };
                        if max_union_blocks < 512 {
                            all_bq_ok = false;
                            break;
                        }
                        let pmark = self.arena.checkpoint();
                        let d_plan_blocks = self
                            .arena
                            .alloc_typed::<i32>(seq_groups * max_union_blocks)?;
                        let d_plan_masks8 = self
                            .arena
                            .alloc(seq_groups * max_union_blocks)?;
                        let d_plan_counts = self.arena.alloc_typed::<i32>(seq_groups)?;
                        let blk_seq = d_v0220_sorted_blocks_ptr
                            .add(seq_tok_start * QWEN4_QSA_BLOCK_TOPK);
                        let qpos_seq = view.d_positions.add(seq_tok_start);
                        let plan_res = if use_bq2 {
                            self.aot.qsa_plan_bq2_union_blocks(
                                blk_seq,
                                qpos_seq,
                                seq_len as i32,
                                block_topk,
                                self.dcp_rank as i32,
                                d_plan_blocks.as_mut_ptr() as *mut i32,
                                d_plan_masks8.as_mut_ptr() as *mut u8,
                                d_plan_counts.as_mut_ptr() as *mut i32,
                                max_union_blocks as i32,
                                self.stream.raw(),
                            )
                        } else {
                            self.aot.qsa_plan_direct_bq4_dcp2(
                                blk_seq,
                                qpos_seq,
                                seq_len as i32,
                                block_topk,
                                self.dcp_rank as i32,
                                d_plan_blocks.as_mut_ptr() as *mut i32,
                                d_plan_masks8.as_mut_ptr() as *mut u8,
                                d_plan_counts.as_mut_ptr() as *mut i32,
                                max_union_blocks as i32,
                                self.stream.raw(),
                            )
                        };
                        match plan_res {
                            Ok(()) => {}
                            Err(Sm75Error::AotKernel {
                                status: SM75_ERR_UNSUPPORTED,
                                ..
                            }) => {
                                self.arena.restore(pmark);
                                all_bq_ok = false;
                                break;
                            }
                            Err(err) => return Err(err),
                        }
                        // Overflow is mathematically impossible when `max_union_blocks >= zero_ovf_min`
                        // (`1026` for Bq=2, `2052` for Bq=4); skip D2H + stream sync flush!
                        if max_union_blocks < zero_ovf_min {
                            if let Some(prof) = &mut self.profiler {
                                prof.dispatch.overflow_reads += 1;
                            }
                            let mut h_counts = vec![0i32; seq_groups];
                            self.runtime.memcpy_d2h_async(
                                bytemuck::cast_slice_mut(&mut h_counts),
                                d_plan_counts.as_ptr(),
                                &self.stream,
                            )?;
                            self.stream.synchronize()?;
                            if h_counts.iter().any(|&c| c < 0) {
                                self.arena.restore(pmark);
                                all_bq_ok = false;
                                break;
                            }
                        }

                        let bt_row = view.d_block_table.add(slot * view.table_width);
                        let q_seq = (d_q_all.as_ptr() as *const u8)
                            .add(seq_tok_start * total_dcp_heads * 256 * 2)
                            as *const c_void;
                        let o_seq = (d_local_o_fp16.as_mut_ptr() as *mut u8)
                            .add(seq_tok_start * total_dcp_heads * 256 * 2)
                            as *mut c_void;
                        let lse_seq = (d_local_lse_f32_2.as_mut_ptr() as *mut f32)
                            .add(seq_tok_start * total_dcp_heads * 2);
                        let flash_res = if use_bq2 {
                            self.aot.qsa_flash_bq2_g8_bn32_ptx(
                                q_seq,
                                qsa_pool.k_cache.as_ptr(),
                                qsa_pool.v_cache.as_ptr(),
                                std::ptr::null(),
                                v_scales_ptr,
                                bt_row,
                                d_plan_blocks.as_ptr() as *const i32,
                                d_plan_masks8.as_ptr() as *const u8,
                                d_plan_counts.as_ptr() as *const i32,
                                o_seq,
                                lse_seq,
                                seq_len as i32,
                                total_dcp_heads as i32,
                                QWEN4_QSA_PAGE_SIZE as i32,
                                view.table_width as i32,
                                max_union_blocks as i32,
                                0,
                                0,
                                (1.0f32 / 16.0f32) * kv_k_scale,
                                self.stream.raw(),
                            )
                        } else {
                            self.aot.qsa_flash_bq4_g8_bn32_ptx(
                                q_seq,
                                qsa_pool.k_cache.as_ptr(),
                                qsa_pool.v_cache.as_ptr(),
                                std::ptr::null(),
                                v_scales_ptr,
                                bt_row,
                                d_plan_blocks.as_ptr() as *const i32,
                                d_plan_masks8.as_ptr() as *const u8,
                                d_plan_counts.as_ptr() as *const i32,
                                o_seq,
                                lse_seq,
                                seq_len as i32,
                                total_dcp_heads as i32,
                                QWEN4_QSA_PAGE_SIZE as i32,
                                view.table_width as i32,
                                max_union_blocks as i32,
                                0,
                                0,
                                (1.0f32 / 16.0f32) * kv_k_scale,
                                self.stream.raw(),
                            )
                        };
                        match flash_res {
                            Ok(()) => {
                                if let Some(prof) = &mut self.profiler {
                                    if use_bq2 {
                                        prof.dispatch.bq2_launches += 1;
                                    } else {
                                        prof.dispatch.bq4_launches += 1;
                                    }
                                }
                                self.arena.restore(pmark);
                            }
                            Err(Sm75Error::AotKernel {
                                status: SM75_ERR_UNSUPPORTED,
                                ..
                            }) => {
                                self.arena.restore(pmark);
                                all_bq_ok = false;
                                break;
                            }
                            Err(err) => return Err(err),
                        }
                    }

                    if all_bq_ok {
                        if let Some(ref peer_ce) = self.dcp2_peer_ce_stage {
                            peer_ce.reduce_fp16_gated(
                                self.dcp_rank,
                                d_local_o_fp16.as_ptr(),
                                d_local_lse_f32_2.as_ptr() as *const f32,
                                d_gate.as_ptr(),
                                d_attn_out.as_mut_ptr(),
                                total_tokens,
                                &self.stream,
                            )?;
                        } else {
                            self.dcp2_fp16_stage
                                .as_ref()
                                .unwrap()
                                .reduce_fp16_gated(
                                    &self.runtime,
                                    &self.aot,
                                    &self.stream,
                                    self.dcp_rank,
                                    d_local_o_fp16.as_ptr(),
                                    d_local_lse_f32_2.as_ptr() as *const f32,
                                    d_gate.as_ptr(),
                                    d_attn_out.as_mut_ptr(),
                                    total_tokens,
                                    total_dcp_heads,
                                )?;
                        }
                        qsa_prefill_fa2_done = true;
                        if let Some(prof) = &mut self.profiler {
                            prof.dispatch.direct_completed += 1;
                        }
                    } else {
                        self.arena.restore(qsa_exec_mark);
                    }
                }

                // Short cached extensions also reach paged attention (in particular NVFP4).
                // Keep sorted blocks alive until their token indices are fully materialized.
                if expand_sorted_qsa_indices(
                    !d_v0220_sorted_blocks_ptr.is_null(),
                    qsa_prefill_fa2_done,
                ) {
                    if d_indices_ptr.is_null() {
                        let d_idx_fb = self.arena.alloc_typed::<i32>(total_tokens * idx_stride)?;
                        d_indices_ptr = d_idx_fb.as_mut_ptr() as *mut i32;
                    }
                    self.aot.qsa_expand_block_indices(
                        d_v0220_sorted_blocks_ptr,
                        view.d_positions_i64,
                        view.d_visible_blocks,
                        d_indices_ptr,
                        total_tokens as i32,
                        block_topk,
                        QWEN4_QSA_BLOCK_TOPK as i32,
                        QWEN4_QSA_COMPRESS_RATIO as i32,
                        self.stream.raw(),
                    )?;
                    if !defer_d_indices {
                        self.arena.restore(idx_mark);
                        qsa_exec_mark = idx_mark;
                    } else {
                        qsa_exec_mark = self.arena.checkpoint();
                    }
                    d_v0220_sorted_blocks_ptr = std::ptr::null();
                }

                if qsa_prefill_fa2_done {
                    // Already completed via Contract C-106 v0.2.2.0 BQ=4 + FP16 DCP2 fast path!
                } else if use_local_fp16_qsa_prefill {
                    // P0-4 Fast Path A: Fresh Prefill (`start_pos == 0`, `T <= 16384`):
                    // Every DCP rank has 100% locally replicated FP16 `(d_k, d_v)`.
                    // - `[0 .. min(seq_len, 2051))`: exact dense causal `fa2_d256` (32x faster!)
                    // - `[2051 .. seq_len)`: local `qsa_paged_wmma` directly on local FP16
                    //   `(d_k, d_v)` -> ZERO 252 MB DCP2 cross-GPU transfer!
                    let em = eager.expect("eager host meta required for local FA2 prefill");
                    let fa2_ws_bytes = 256 * 1024usize;
                    let d_fa2_ws = self.arena.alloc(fa2_ws_bytes)?;
                    let mut all_seqs_ok = true;
                    for s_idx in 0..num_seqs {
                        let seq_tok_start = em.h_cu_seqlens[s_idx] as usize;
                        let seq_tok_end = em.h_cu_seqlens[s_idx + 1] as usize;
                        let seq_len = seq_tok_end - seq_tok_start;
                        if seq_len == 0 {
                            continue;
                        }
                        let dense_len = if is_local_kv_continuation {
                            0usize
                        } else {
                            seq_len.min(QWEN4_QSA_OUTPUT_WIDTH)
                        };
                        let sparse_len = seq_len.saturating_sub(dense_len);
                        let q_seq = (d_q.as_ptr() as *const u8)
                            .add(seq_tok_start * q_h * 256 * 2)
                            as *const c_void;
                        let k_seq = (d_k_ptr as *const u8)
                            .add(seq_tok_start * kv_h * 256 * 2)
                            as *const c_void;
                        let v_seq = (d_v_ptr as *const u8)
                            .add(seq_tok_start * kv_h * 256 * 2)
                            as *const c_void;
                        let gate_seq = (d_gate.as_ptr() as *const u8)
                            .add(seq_tok_start * q_h * 256 * 2)
                            as *const c_void;
                        let out_seq = (d_attn_out.as_mut_ptr() as *mut u8)
                            .add(seq_tok_start * q_h * 256 * 2)
                            as *mut c_void;

                        if dense_len > 0 {
                            match self.aot.fa2_d256_paged_prefill_fp16(
                                q_seq,
                                k_seq,
                                v_seq,
                                std::ptr::null(),
                                std::ptr::null(),
                                std::ptr::null(),
                                std::ptr::null(),
                                gate_seq,
                                out_seq,
                                std::ptr::null_mut(),
                                d_fa2_ws.as_mut_ptr(),
                                fa2_ws_bytes,
                                1,
                                dense_len as i32,
                                q_h as i32,
                                kv_h as i32,
                                QWEN4_QSA_PAGE_SIZE as i32,
                                0,
                                -1,
                                Sm75QsaKvFormat::Fp16 as i32,
                                1,
                                1,
                                0,
                                1.0f32 / 16.0f32,
                                1.0f32,
                                self.stream.raw(),
                            ) {
                                Ok(()) => {}
                                Err(Sm75Error::AotKernel {
                                    status: SM75_ERR_UNSUPPORTED,
                                    ..
                                }) => {
                                    all_seqs_ok = false;
                                    break;
                                }
                                Err(err) => return Err(err),
                            }
                        }

                        if sparse_len > 0 {
                            let sp_mark = self.arena.checkpoint();
                            let (n_blks, k_local_ptr, v_local_ptr) =
                                if let Some(share) =
                                    local_kv_share.filter(|s| s.tok_offset > 0)
                                {
                                    (
                                        share.total_kv_tokens.div_ceil(QWEN4_QSA_PAGE_SIZE),
                                        share.k_full as *const c_void,
                                        share.v_full as *const c_void,
                                    )
                                } else {
                                    let nb = seq_len.div_ceil(QWEN4_QSA_PAGE_SIZE);
                                    if num_seqs == 1 {
                                        (nb, k_seq, v_seq)
                                    } else {
                                        let pad_bytes =
                                            nb * QWEN4_QSA_PAGE_SIZE * kv_h * 256 * 2;
                                        let copy_bytes = seq_len * kv_h * 256 * 2;
                                        let d_k_pad = self.arena.alloc(pad_bytes)?;
                                        let d_v_pad = self.arena.alloc(pad_bytes)?;
                                        self.runtime.memcpy_d2d_async(
                                            d_k_pad.as_mut_ptr(),
                                            k_seq,
                                            copy_bytes,
                                            &self.stream,
                                        )?;
                                        self.runtime.memcpy_d2d_async(
                                            d_v_pad.as_mut_ptr(),
                                            v_seq,
                                            copy_bytes,
                                            &self.stream,
                                        )?;
                                        (nb, d_k_pad.as_ptr(), d_v_pad.as_ptr())
                                    }
                                };
                            // Contract C-402: Use pre-uploaded constant `[0..n_blks)` & `[0; sparse_len]`
                            // device buffers (ZERO per-layer synchronous pageable H2D copies!).
                            let d_lin_bt_ptr = if n_blks <= self.qsa_lin_bt_cap {
                                self.d_qsa_lin_bt_i32.as_ptr() as *const i32
                            } else {
                                let h_lin_bt: Vec<i32> = (0..n_blks as i32).collect();
                                let d_lin_bt = self.arena.alloc_typed::<i32>(n_blks)?;
                                self.runtime.memcpy_h2d_async(
                                    d_lin_bt.as_mut_ptr(),
                                    bytemuck::cast_slice(&h_lin_bt),
                                    &self.stream,
                                )?;
                                d_lin_bt.as_ptr() as *const i32
                            };
                            let d_zero_req_ptr = if sparse_len <= self.qsa_zero_req_cap {
                                self.d_qsa_zero_i32.as_ptr() as *const i32
                            } else {
                                let h_zero_req = vec![0i32; sparse_len];
                                let d_zero_req = self.arena.alloc_typed::<i32>(sparse_len)?;
                                self.runtime.memcpy_h2d_async(
                                    d_zero_req.as_mut_ptr(),
                                    bytemuck::cast_slice(&h_zero_req),
                                    &self.stream,
                                )?;
                                d_zero_req.as_ptr() as *const i32
                            };

                            let q_sp = (q_seq as *const u8)
                                .add(dense_len * q_h * 256 * 2)
                                as *const c_void;
                            let gate_sp = (gate_seq as *const u8)
                                .add(dense_len * q_h * 256 * 2)
                                as *const c_void;
                            let out_sp = (out_seq as *mut u8)
                                .add(dense_len * q_h * 256 * 2)
                                as *mut c_void;
                            let idx_sp = (d_indices_ptr as *const i32)
                                .add((seq_tok_start + dense_len) * idx_stride);
                            let fp16_stride_head = 256i64;
                            let fp16_stride_page = (kv_h as i64) * fp16_stride_head;
                            let fp16_stride_blk =
                                (QWEN4_QSA_PAGE_SIZE as i64) * fp16_stride_page;
                            let qsa_local_args = Sm75QsaPagedArgs {
                                q: q_sp,
                                k_cache: k_local_ptr,
                                v_cache: v_local_ptr,
                                indices: idx_sp,
                                block_table: d_lin_bt_ptr,
                                token_to_req: d_zero_req_ptr,
                                partial_output: std::ptr::null_mut(),
                                partial_lse: std::ptr::null_mut(),
                                output: out_sp,
                                output_gate: gate_sp,
                                lut: std::ptr::null(),
                                softmax_scale: 1.0f32 / 16.0f32,
                                output_scale: 1.0f32,
                                stride_q_row: (q_h * 256) as i64,
                                stride_q_head: 256,
                                stride_k_block: fp16_stride_blk,
                                stride_k_page: fp16_stride_page,
                                stride_k_head: fp16_stride_head,
                                stride_v_block: fp16_stride_blk,
                                stride_v_page: fp16_stride_page,
                                stride_v_head: fp16_stride_head,
                                stride_indices_row: idx_stride as i64,
                                stride_table_req: n_blks as i64,
                                stride_out_row: (q_h * 256) as i64,
                                stride_out_head: 256,
                                stride_gate_row: (q_h * 256) as i64,
                                stride_gate_head: 256,
                                rows: sparse_len as i32,
                                num_blocks: n_blks as i32,
                                num_requests: 1,
                                sel_width,
                                page_size: QWEN4_QSA_PAGE_SIZE as i32,
                                table_width: n_blks as i32,
                                kv_heads: kv_h as i32,
                                heads: q_h as i32,
                                num_splits: 1,
                                kv_format: Sm75QsaKvFormat::Fp16 as i32,
                                return_lse: 0,
                            };
                            // Gate 3: 8-query union-page attention for `vis <= 6144`, `qsa_paged_wmma` above.
                            let local_max_vis = local_kv_share
                                .filter(|s| s.tok_offset > 0)
                                .map(|s| s.total_kv_tokens as i32)
                                .unwrap_or(seq_len as i32);
                            Self::launch_qsa_prefill_union_or_paged(
                                &self.aot,
                                &qsa_local_args,
                                local_max_vis,
                                self.stream.raw(),
                            )?;
                            self.arena.restore(sp_mark);
                        }
                    }
                    if all_seqs_ok {
                        qsa_prefill_fa2_done = true;
                    } else {
                        self.arena.restore(qsa_exec_mark);
                    }
                } else if allow_prefill_fast
                    && view.max_vis <= QWEN4_QSA_OUTPUT_WIDTH as i32
                    && (kv_fmt == Sm75QsaKvFormat::Fp16 as i32
                        || kv_fmt == Sm75QsaKvFormat::Fp8 as i32)
                    && self.aot.has_fa2_d256_paged_prefill()
                    && (self.dcp <= 1 || self.aot.has_fa2_d256_paged_prefill_lse())
                {
                    // P0-4 Fast Path B: Paged Prefill (`start_pos > 0`, `max_vis <= 2051`)
                    // using `fa2_d256_paged_prefill_fp16` (`dcp == 1`) or
                    // `fa2_d256_paged_prefill_lse_fp16` (`dcp > 1`, `is_lse_base_on_e = 1`)!
                    let em = eager.expect("eager host meta required for paged FA2 prefill");
                    let d_batch_bt_ptr = if num_seqs == 1 {
                        let slot = em.h_state_indices[0] as usize;
                        view.d_block_table.add(slot * view.table_width)
                    } else {
                        let mut h_batch_bt = vec![-1i32; num_seqs * view.table_width];
                        for (s_idx, seq) in em.plan.sequences
                            [em.seq_offset..em.seq_offset + num_seqs]
                            .iter()
                            .enumerate()
                        {
                            let row_off = s_idx * view.table_width;
                            for (bi, &bid) in
                                seq.block_table.iter().enumerate().take(view.table_width)
                            {
                                h_batch_bt[row_off + bi] = bid;
                            }
                        }
                        let d_batch_bt = self.arena.alloc_typed::<i32>(h_batch_bt.len())?;
                        self.runtime.memcpy_h2d_async(
                            d_batch_bt.as_mut_ptr(),
                            bytemuck::cast_slice(&h_batch_bt),
                            &self.stream,
                        )?;
                        d_batch_bt.as_ptr() as *const i32
                    };
                    let mut h_seq_lens_kv = vec![0i32; num_seqs];
                    for s_idx in 0..num_seqs {
                        let seq_vis = em.h_seq_max_vis[s_idx];
                        h_seq_lens_kv[s_idx] = if self.dcp > 1 {
                            let max_pos = seq_vis - 1;
                            if max_pos >= self.dcp_rank as i32 {
                                (max_pos - self.dcp_rank as i32) / (self.dcp as i32) + 1
                            } else {
                                0
                            }
                        } else {
                            seq_vis
                        };
                    }
                    let d_seq_lens_kv = self.arena.alloc_typed::<i32>(num_seqs)?;
                    self.runtime.memcpy_h2d_async(
                        d_seq_lens_kv.as_mut_ptr(),
                        bytemuck::cast_slice(&h_seq_lens_kv),
                        &self.stream,
                    )?;
                    let fa2_ws_bytes = 256 * 1024usize;
                    let d_fa2_ws = self.arena.alloc(fa2_ws_bytes)?;
                    let kv_lut_ptr = if kv_fmt == Sm75QsaKvFormat::Fp16 as i32 {
                        std::ptr::null()
                    } else {
                        self.fp8_lut.as_ptr()
                    };

                    if self.dcp <= 1 {
                        match self.aot.fa2_d256_paged_prefill_fp16(
                            d_q.as_ptr(),
                            qsa_pool.k_cache.as_ptr(),
                            qsa_pool.v_cache.as_ptr(),
                            view.d_cu_seqlens,
                            d_batch_bt_ptr,
                            d_seq_lens_kv.as_ptr() as *const i32,
                            kv_lut_ptr,
                            d_gate.as_ptr(),
                            d_attn_out.as_mut_ptr(),
                            std::ptr::null_mut(),
                            d_fa2_ws.as_mut_ptr(),
                            fa2_ws_bytes,
                            num_seqs as i32,
                            total_tokens as i32,
                            q_h as i32,
                            kv_h as i32,
                            QWEN4_QSA_PAGE_SIZE as i32,
                            view.table_width as i32,
                            -1,
                            kv_fmt,
                            1,
                            1,
                            0,
                            (1.0f32 / 16.0f32) * kv_k_scale,
                            kv_v_scale,
                            self.stream.raw(),
                        ) {
                            Ok(()) => qsa_prefill_fa2_done = true,
                            Err(Sm75Error::AotKernel {
                                status: SM75_ERR_UNSUPPORTED,
                                ..
                            }) => {
                                self.arena.restore(qsa_exec_mark);
                            }
                            Err(err) => return Err(err),
                        }
                    } else {
                        let dcp_ws = self.dcp_ws.as_ref().unwrap();
                        let total_dcp_heads = self.dcp * q_h;
                        let d_q_all = self
                            .arena
                            .alloc(total_tokens * total_dcp_heads * 256 * 2)?;
                        let d_dcp_partial_out = self
                            .arena
                            .alloc_typed::<f32>(total_tokens * total_dcp_heads * 256)?;
                        let d_dcp_partial_lse = self
                            .arena
                            .alloc_typed::<f32>(total_tokens * total_dcp_heads)?;
                        let h_dcp_vis: Vec<i32> = em
                            .h_token_vis_lens
                            .iter()
                            .map(|&v| {
                                let pos = v - 1;
                                if pos >= self.dcp_rank as i32 {
                                    (pos - self.dcp_rank as i32) / (self.dcp as i32) + 1
                                } else {
                                    0
                                }
                            })
                            .collect();
                        let d_dcp_vis = self.arena.alloc_typed::<i32>(total_tokens)?;
                        self.runtime.memcpy_h2d_async(
                            d_dcp_vis.as_mut_ptr(),
                            bytemuck::cast_slice(&h_dcp_vis),
                            &self.stream,
                        )?;
                        Self::dcp_allgather_q_fp16(
                            &self.aot,
                            &self.stream,
                            self.dcp,
                            self.dcp_rank,
                            dcp_ws,
                            self.dcp2_peer_ce_stage.as_deref(),
                            self.host_pinned_dcp.as_deref(),
                            d_q.as_ptr(),
                            d_q_all.as_mut_ptr(),
                            total_tokens,
                            q_h,
                            allow_prefill_fast,
                        )?;
                        match self.aot.fa2_d256_paged_prefill_lse_fp16(
                            d_q_all.as_ptr(),
                            qsa_pool.k_cache.as_ptr(),
                            qsa_pool.v_cache.as_ptr(),
                            view.d_cu_seqlens,
                            d_batch_bt_ptr,
                            d_seq_lens_kv.as_ptr() as *const i32,
                            d_dcp_vis.as_ptr() as *const i32,
                            kv_lut_ptr,
                            std::ptr::null(),
                            d_dcp_partial_out.as_mut_ptr(),
                            d_dcp_partial_lse.as_mut_ptr() as *mut f32,
                            d_fa2_ws.as_mut_ptr(),
                            fa2_ws_bytes,
                            num_seqs as i32,
                            total_tokens as i32,
                            total_dcp_heads as i32,
                            kv_h as i32,
                            QWEN4_QSA_PAGE_SIZE as i32,
                            view.table_width as i32,
                            -1,
                            kv_fmt,
                            1,
                            1,
                            (1.0f32 / 16.0f32) * kv_k_scale,
                            kv_v_scale,
                            self.stream.raw(),
                        ) {
                            Ok(()) => {
                                // `fa2_d256_paged_prefill_lse_fp16` emits natural-log LSE!
                                Self::dcp_lse_reduce_gated_fp16(
                                    &self.aot,
                                    &self.stream,
                                    &mut self.arena,
                                    self.dcp,
                                    self.dcp_rank,
                                    dcp_ws,
                                    self.host_pinned_dcp.as_deref(),
                                    d_dcp_partial_out.as_ptr() as *const f32,
                                    d_dcp_partial_lse.as_ptr() as *const f32,
                                    d_gate.as_ptr(),
                                    d_attn_out.as_mut_ptr(),
                                    total_tokens,
                                    q_h,
                                    true,
                                    allow_prefill_fast,
                                )?;
                                qsa_prefill_fa2_done = true;
                            }
                            Err(Sm75Error::AotKernel {
                                status: SM75_ERR_UNSUPPORTED,
                                ..
                            }) => {
                                self.arena.restore(qsa_exec_mark);
                            }
                            Err(err) => return Err(err),
                        }
                    }
                }

                if let Some(prof) = &mut self.profiler {
                    if qsa_prefill_fa2_done {
                        prof.dispatch.fa2_completed += 1;
                    } else {
                        prof.dispatch.legacy_qsa += 1;
                    }
                }
                if qsa_prefill_fa2_done {
                    // Completed via P0-4 FA2 D256 fast path!
                } else if self.dcp > 1 {
                    let dcp_ws = self.dcp_ws.as_ref().unwrap();
                    let total_dcp_heads = self.dcp * q_h; // 8 heads (100% fills QSA_BLOCK_M=8!)
                    let d_dcp_indices =
                        self.arena.alloc_typed::<i32>(total_tokens * idx_stride)?;
                    let d_q_all = self
                        .arena
                        .alloc(total_tokens * total_dcp_heads * 256 * 2)?;
                    let d_dcp_partial_out = self
                        .arena
                        .alloc_typed::<f32>(total_tokens * total_dcp_heads * 256)?;
                    let d_dcp_partial_lse = self
                        .arena
                        .alloc_typed::<f32>(total_tokens * total_dcp_heads)?;

                    // 1. Localize global expanded indices (`2051`) to this DCP rank (`pos % dcp == dcp_rank`).
                    self.aot.qsa_dcp_localize_packed_i32(
                        d_indices_ptr as *const i32,
                        d_dcp_indices.as_mut_ptr() as *mut i32,
                        std::ptr::null_mut(),
                        idx_stride as i64,
                        idx_stride as i64,
                        total_tokens as i32,
                        sel_width,
                        self.dcp as i32,
                        self.dcp_rank as i32,
                        1,
                        self.stream.raw(),
                    )?;

                    // 2. Q-head AllGather across the DCP group (Contract C-402 pair-local CE-DMA
                    //    `Dcp2PeerCeStage` on Prefill; Copy-Engine HostPinned fallback on non-Switch;
                    //    unchanged in-graph Direct UVA on Decode!).
                    Self::dcp_allgather_q_fp16(
                        &self.aot,
                        &self.stream,
                        self.dcp,
                        self.dcp_rank,
                        dcp_ws,
                        self.dcp2_peer_ce_stage.as_deref(),
                        self.host_pinned_dcp.as_deref(),
                        d_q.as_ptr(),
                        d_q_all.as_mut_ptr(),
                        total_tokens,
                        q_h,
                        allow_prefill_fast,
                    )?;

                    // 3. SM75 WMMA QSA over all 8 Q heads (returning FP32 partial_out + log2 LSE).
                    //    Gate 3: Prefill (`allow_prefill_fast`) uses `qsa_union_page_verify_m2_8`
                    //    (~7x less GDDR6 KV BW); Decode/CUDA Graph stays 100% on `launch_qsa_paged_or_union`.
                    if num_splits == 1 {
                        let qsa_args = Sm75QsaPagedArgs {
                            q: d_q_all.as_ptr(),
                            k_cache: qsa_pool.k_cache.as_ptr(),
                            v_cache: qsa_pool.v_cache.as_ptr(),
                            indices: d_dcp_indices.as_ptr() as *const i32,
                            block_table: view.d_block_table,
                            token_to_req: view.d_token_to_req,
                            partial_output: std::ptr::null_mut(),
                            partial_lse: d_dcp_partial_lse.as_mut_ptr(),
                            output: d_dcp_partial_out.as_mut_ptr(),
                            output_gate: std::ptr::null(),
                            lut: if kv_fmt == Sm75QsaKvFormat::Fp16 as i32 {
                                std::ptr::null()
                            } else {
                                self.fp8_lut.as_ptr()
                            },
                            softmax_scale: (1.0f32 / 16.0f32) * kv_k_scale,
                            output_scale: kv_v_scale,
                            stride_q_row: (total_dcp_heads * 256) as i64,
                            stride_q_head: 256,
                            stride_k_block: stride_kv_block,
                            stride_k_page: stride_kv_page,
                            stride_k_head: stride_kv_head,
                            stride_v_block: stride_kv_block,
                            stride_v_page: stride_kv_page,
                            stride_v_head: stride_kv_head,
                            stride_indices_row: idx_stride as i64,
                            stride_table_req: view.table_width as i64,
                            stride_out_row: (total_dcp_heads * 256) as i64,
                            stride_out_head: 256,
                            stride_gate_row: 0,
                            stride_gate_head: 0,
                            rows: total_tokens as i32,
                            num_blocks: self.num_kv_blocks as i32,
                            num_requests: self.max_seq_slots as i32,
                            sel_width,
                            page_size: QWEN4_QSA_PAGE_SIZE as i32,
                            table_width: view.table_width as i32,
                            kv_heads: kv_h as i32,
                            heads: total_dcp_heads as i32,
                            num_splits: 1,
                            kv_format: kv_fmt,
                            return_lse: 1,
                        };
                        if allow_prefill_fast {
                            Self::launch_qsa_prefill_union_per_seq(
                                &self.aot,
                                &qsa_args,
                                num_seqs,
                                view.max_vis,
                                eager,
                                self.stream.raw(),
                            )?;
                        } else {
                            Self::launch_qsa_paged_or_union(
                                &self.aot,
                                &qsa_args,
                                qsa_group_q_len,
                                self.stream.raw(),
                            )?;
                        }
                    } else {
                        let d_split_out = self.arena.alloc_typed::<f32>(
                            (num_splits as usize) * total_tokens * total_dcp_heads * 256,
                        )?;
                        let d_split_lse = self.arena.alloc_typed::<f32>(
                            (num_splits as usize) * total_tokens * total_dcp_heads,
                        )?;
                        let qsa_args = Sm75QsaPagedArgs {
                            q: d_q_all.as_ptr(),
                            k_cache: qsa_pool.k_cache.as_ptr(),
                            v_cache: qsa_pool.v_cache.as_ptr(),
                            indices: d_dcp_indices.as_ptr() as *const i32,
                            block_table: view.d_block_table,
                            token_to_req: view.d_token_to_req,
                            partial_output: d_split_out.as_mut_ptr(),
                            partial_lse: d_split_lse.as_mut_ptr(),
                            output: std::ptr::null_mut(),
                            output_gate: std::ptr::null(),
                            lut: if kv_fmt == Sm75QsaKvFormat::Fp16 as i32 {
                                std::ptr::null()
                            } else {
                                self.fp8_lut.as_ptr()
                            },
                            softmax_scale: (1.0f32 / 16.0f32) * kv_k_scale,
                            output_scale: kv_v_scale,
                            stride_q_row: (total_dcp_heads * 256) as i64,
                            stride_q_head: 256,
                            stride_k_block: stride_kv_block,
                            stride_k_page: stride_kv_page,
                            stride_k_head: stride_kv_head,
                            stride_v_block: stride_kv_block,
                            stride_v_page: stride_kv_page,
                            stride_v_head: stride_kv_head,
                            stride_indices_row: idx_stride as i64,
                            stride_table_req: view.table_width as i64,
                            stride_out_row: (total_dcp_heads * 256) as i64,
                            stride_out_head: 256,
                            stride_gate_row: 0,
                            stride_gate_head: 0,
                            rows: total_tokens as i32,
                            num_blocks: self.num_kv_blocks as i32,
                            num_requests: self.max_seq_slots as i32,
                            sel_width,
                            page_size: QWEN4_QSA_PAGE_SIZE as i32,
                            table_width: view.table_width as i32,
                            kv_heads: kv_h as i32,
                            heads: total_dcp_heads as i32,
                            num_splits,
                            kv_format: kv_fmt,
                            return_lse: 1,
                        };
                        if allow_prefill_fast {
                            Self::launch_qsa_prefill_union_or_paged(
                                &self.aot,
                                &qsa_args,
                                view.max_vis,
                                self.stream.raw(),
                            )?;
                        } else {
                            Self::launch_qsa_paged_or_union(
                                &self.aot,
                                &qsa_args,
                                qsa_group_q_len,
                                self.stream.raw(),
                            )?;
                        }

                        let merge_args = Sm75QsaMergeSplitkArgs {
                            partial_output: d_split_out.as_ptr() as *const f32,
                            partial_lse: d_split_lse.as_ptr() as *const f32,
                            output_gate: std::ptr::null(),
                            output: d_dcp_partial_out.as_mut_ptr(),
                            out_lse: d_dcp_partial_lse.as_mut_ptr() as *mut f32,
                            stride_out_row: (total_dcp_heads * 256) as i64,
                            stride_out_head: 256,
                            stride_gate_row: 0,
                            stride_gate_head: 0,
                            rows: total_tokens as i32,
                            heads: total_dcp_heads as i32,
                            num_splits,
                            return_lse: 1,
                        };
                        self.aot.qsa_merge_splitk(&merge_args, self.stream.raw())?;
                    }

                    // 4. DCP FP32 LSE Reduce + Sigmoid Gate -> FP16 (HostPinned Copy-Engine
                    //    on non-PCIe-Switch Prefill; unchanged Direct UVA on Decode!).
                    Self::dcp_lse_reduce_gated_fp16(
                        &self.aot,
                        &self.stream,
                        &mut self.arena,
                        self.dcp,
                        self.dcp_rank,
                        dcp_ws,
                        self.host_pinned_dcp.as_deref(),
                        d_dcp_partial_out.as_ptr() as *const f32,
                        d_dcp_partial_lse.as_ptr() as *const f32,
                        d_gate.as_ptr(),
                        d_attn_out.as_mut_ptr(),
                        total_tokens,
                        q_h,
                        false,
                        allow_prefill_fast,
                    )?;
                } else if num_splits == 1 {
                    let qsa_args = Sm75QsaPagedArgs {
                        q: d_q.as_ptr(),
                        k_cache: qsa_pool.k_cache.as_ptr(),
                        v_cache: qsa_pool.v_cache.as_ptr(),
                        indices: d_indices_ptr as *const i32,
                        block_table: view.d_block_table,
                        token_to_req: view.d_token_to_req,
                        partial_output: std::ptr::null_mut(),
                        partial_lse: std::ptr::null_mut(),
                        output: d_attn_out.as_mut_ptr(),
                        output_gate: d_gate.as_ptr(),
                        lut: if kv_fmt == Sm75QsaKvFormat::Fp16 as i32 {
                            std::ptr::null()
                        } else {
                            self.fp8_lut.as_ptr()
                        },
                        softmax_scale: (1.0f32 / 16.0f32) * kv_k_scale,
                        output_scale: kv_v_scale,
                        stride_q_row: (q_h * 256) as i64,
                        stride_q_head: 256,
                        stride_k_block: stride_kv_block,
                        stride_k_page: stride_kv_page,
                        stride_k_head: stride_kv_head,
                        stride_v_block: stride_kv_block,
                        stride_v_page: stride_kv_page,
                        stride_v_head: stride_kv_head,
                        stride_indices_row: idx_stride as i64,
                        stride_table_req: view.table_width as i64,
                        stride_out_row: (q_h * 256) as i64,
                        stride_out_head: 256,
                        stride_gate_row: (q_h * 256) as i64,
                        stride_gate_head: 256,
                        rows: total_tokens as i32,
                        num_blocks: self.num_kv_blocks as i32,
                        num_requests: self.max_seq_slots as i32,
                        sel_width,
                        page_size: QWEN4_QSA_PAGE_SIZE as i32,
                        table_width: view.table_width as i32,
                        kv_heads: kv_h as i32,
                        heads: q_h as i32,
                        num_splits: 1,
                        kv_format: kv_fmt,
                        return_lse: 0,
                    };
                    if allow_prefill_fast {
                        Self::launch_qsa_prefill_union_per_seq(
                            &self.aot,
                            &qsa_args,
                            num_seqs,
                            view.max_vis,
                            eager,
                            self.stream.raw(),
                        )?;
                    } else {
                        Self::launch_qsa_paged_or_union(
                            &self.aot,
                            &qsa_args,
                            qsa_group_q_len,
                            self.stream.raw(),
                        )?;
                    }
                } else {
                    let d_split_out = self.arena.alloc_typed::<f32>(
                        (num_splits as usize) * total_tokens * q_h * 256,
                    )?;
                    let d_split_lse = self
                        .arena
                        .alloc_typed::<f32>((num_splits as usize) * total_tokens * q_h)?;
                    let qsa_args = Sm75QsaPagedArgs {
                        q: d_q.as_ptr(),
                        k_cache: qsa_pool.k_cache.as_ptr(),
                        v_cache: qsa_pool.v_cache.as_ptr(),
                        indices: d_indices_ptr as *const i32,
                        block_table: view.d_block_table,
                        token_to_req: view.d_token_to_req,
                        partial_output: d_split_out.as_mut_ptr(),
                        partial_lse: d_split_lse.as_mut_ptr(),
                        output: std::ptr::null_mut(),
                        output_gate: std::ptr::null(),
                        lut: if kv_fmt == Sm75QsaKvFormat::Fp16 as i32 {
                            std::ptr::null()
                        } else {
                            self.fp8_lut.as_ptr()
                        },
                        softmax_scale: (1.0f32 / 16.0f32) * kv_k_scale,
                        output_scale: kv_v_scale,
                        stride_q_row: (q_h * 256) as i64,
                        stride_q_head: 256,
                        stride_k_block: stride_kv_block,
                        stride_k_page: stride_kv_page,
                        stride_k_head: stride_kv_head,
                        stride_v_block: stride_kv_block,
                        stride_v_page: stride_kv_page,
                        stride_v_head: stride_kv_head,
                        stride_indices_row: idx_stride as i64,
                        stride_table_req: view.table_width as i64,
                        stride_out_row: (q_h * 256) as i64,
                        stride_out_head: 256,
                        stride_gate_row: (q_h * 256) as i64,
                        stride_gate_head: 256,
                        rows: total_tokens as i32,
                        num_blocks: self.num_kv_blocks as i32,
                        num_requests: self.max_seq_slots as i32,
                        sel_width,
                        page_size: QWEN4_QSA_PAGE_SIZE as i32,
                        table_width: view.table_width as i32,
                        kv_heads: kv_h as i32,
                        heads: q_h as i32,
                        num_splits,
                        kv_format: kv_fmt,
                        return_lse: 0,
                    };
                    if allow_prefill_fast {
                        Self::launch_qsa_prefill_union_or_paged(
                            &self.aot,
                            &qsa_args,
                            view.max_vis,
                            self.stream.raw(),
                        )?;
                    } else {
                        Self::launch_qsa_paged_or_union(
                            &self.aot,
                            &qsa_args,
                            qsa_group_q_len,
                            self.stream.raw(),
                        )?;
                    }

                    let merge_args = Sm75QsaMergeSplitkArgs {
                        partial_output: d_split_out.as_ptr() as *const f32,
                        partial_lse: d_split_lse.as_ptr() as *const f32,
                        output_gate: d_gate.as_ptr(),
                        output: d_attn_out.as_mut_ptr(),
                        out_lse: std::ptr::null_mut(),
                        stride_out_row: (q_h * 256) as i64,
                        stride_out_head: 256,
                        stride_gate_row: (q_h * 256) as i64,
                        stride_gate_head: 256,
                        rows: total_tokens as i32,
                        heads: q_h as i32,
                        num_splits,
                        return_lse: 0,
                    };
                    self.aot.qsa_merge_splitk(&merge_args, self.stream.raw())?;
                }
                self.arena.restore(qsa_exec_mark);
                if !d_v0220_sorted_blocks_ptr.is_null() {
                    self.arena.restore(idx_mark);
                }

                let mut qsa_o_done = false;
                if allow_prefill_fast {
                    if let Some(w_o_f16) =
                        self.dual_fp16_dense.get(&(layer_idx, FP8_DENSE_QSA_O))
                    {
                        cublas.gemm_f16_row_major_nt_on_stream(
                            total_tokens as i32,
                            QWEN4_HIDDEN_SIZE as i32,
                            (q_h * 256) as i32,
                            1.0,
                            d_attn_out.as_ptr(),
                            w_o_f16.as_ptr(),
                            0.0,
                            d_local_attn_out.as_mut_ptr(),
                            &self.stream,
                        )?;
                        qsa_o_done = true;
                    }
                }
                if !qsa_o_done {
                    if let Some(w_o_fp8) =
                        self.native_fp8_dense.get(&(layer_idx, FP8_DENSE_QSA_O))
                    {
                        dispatch_native_fp8_prefill_gemm(
                            &self.aot,
                            cublas,
                            &self.stream,
                            &mut self.arena,
                            total_tokens,
                            d_attn_out.as_ptr(),
                            w_o_fp8,
                            d_local_attn_out.as_mut_ptr(),
                        )?;
                        qsa_o_done = true;
                    } else if let (true, DenseLinearWeight::Int8W8A8(flat)) =
                        (allow_prefill_fast, &w.o_proj)
                    {
                        qsa_o_done = try_dispatch_qwen4_cublaslt_int8_prefill(
                            &self.aot,
                            cublas,
                            &self.stream,
                            &mut self.arena,
                            allow_prefill_fast,
                            total_tokens,
                            QWEN4_HIDDEN_SIZE,
                            q_h * 256,
                            d_attn_out.as_ptr(),
                            flat,
                            d_local_attn_out.as_mut_ptr(),
                        )?;
                    }
                }
                if !qsa_o_done {
                    dispatch_dense_linear_with_prefill(
                        &self.aot,
                        cublas,
                        &self.stream,
                        &mut self.arena,
                        &self.int8_act_scratch,
                        self.num_sms,
                        self.decode_w8a8,
                        humming_locks,
                        allow_prefill_fast,
                        total_tokens,
                        QWEN4_HIDDEN_SIZE,
                        q_h * 256,
                        d_attn_out.as_ptr(),
                        &w.o_proj,
                        d_local_attn_out.as_mut_ptr(),
                    )?;
                }
                prof_end_opt(
                    &mut self.profiler,
                    &self.runtime,
                    &self.stream,
                    prof_on,
                    t_qsa_attn,
                    PROF_QSA_ATTN_DCP,
                )?;
            }
        }
        self.arena.restore(seq_mark);
        Ok(())
    }
}
