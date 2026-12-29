//! GPU forward execution, TP collectives, and sampling for `Qwen38FullGpuRunner`.
use super::*;

impl Qwen38FullGpuRunner {
    /// `#2032` pre-allocation guard: grows persistent eager aux/MTP buffers once on rare
    /// oversize bursts instead of performing lockless transient `alloc_device` on hot paths.
    pub(super) fn ensure_eager_aux_capacity(&mut self, needed_tokens: usize) -> Result<()> {
        let need_ds = self.spec_drafter.needs_dspark_aux();
        let need_mtp = self.spec_drafter.needs_mtp_hidden();
        if !need_ds && !need_mtp {
            return Ok(());
        }
        let ds_ok = !need_ds || self.eager_dspark_aux.is_some();
        let mtp_ok = !need_mtp || self.eager_mtp_hidden.is_some();
        if needed_tokens <= self.eager_aux_cap_tokens && ds_ok && mtp_ok {
            return Ok(());
        }
        let new_cap = needed_tokens.max(self.eager_aux_cap_tokens).next_power_of_two();
        self.stream.synchronize()?;
        if need_ds {
            self.eager_dspark_aux = Some(
                self.runtime
                    .alloc_device(new_cap * 5 * self.meta.hidden_size * 2)?,
            );
        }
        if need_mtp {
            self.eager_mtp_hidden = Some(
                self.runtime
                    .alloc_device(new_cap * self.meta.hidden_size * 2)?,
            );
        }
        self.eager_aux_cap_tokens = new_cap;
        Ok(())
    }

    #[inline]
    pub(super) fn can_use_p2p(&self, num_tokens: usize, hidden_size: usize) -> bool {
        if self.tp <= 1 {
            return false;
        }
        let Some(ref p2p) = self.p2p_buffers else {
            return false;
        };
        p2p.peers_initialized && num_tokens * hidden_size <= p2p.max_elems
    }

    unsafe fn tp_allreduce_fp16(
        &self,
        in_ptr: *const c_void,
        out_ptr: *mut c_void,
        num_tokens: usize,
        hidden_size: usize,
        in_cuda_graph: bool,
    ) -> Result<&'static str> {
        let elems = num_tokens * hidden_size;
        if self.tp <= 1 || elems == 0 {
            if in_ptr != out_ptr as *const c_void && elems > 0 {
                self.runtime
                    .memcpy_d2d_async(out_ptr, in_ptr, elems * 2, &self.stream)?;
            }
            return Ok("tp_local_copy");
        }
        if let Some(ref p2p) = self.p2p_buffers {
            if p2p.peers_initialized && (in_cuda_graph || num_tokens <= P2P_PER_TOK_MAX_TOKENS) {
                let chunk_toks = (p2p.max_elems / hidden_size).max(1);
                let mut off = 0usize;
                while off < num_tokens {
                    let ct = (num_tokens - off).min(chunk_toks);
                    let byte_off = off * hidden_size * 2;
                    let args = p2p.build_args(
                        (in_ptr as *const u8).add(byte_off) as *const c_void,
                        std::ptr::null_mut(),
                        std::ptr::null(),
                        (out_ptr as *mut u8).add(byte_off) as *mut c_void,
                        ct as i64,
                        hidden_size as i32,
                        self.meta.rms_norm_eps,
                    );
                    self.aot
                        .p2p_allreduce_fp16_residual_rmsnorm(&args, self.stream.raw())?;
                    off += ct;
                }
                return Ok("tp_uva");
            }
        }
        if let Some(ref comm_mtx) = self.nccl_comm {
            let comm = comm_mtx
                .lock()
                .map_err(|_| Sm75Error::Internal("NcclComm mutex poisoned".to_string()))?;
            comm.all_reduce_f16(in_ptr, out_ptr, elems, &self.stream)?;
            return Ok("tp_nccl");
        }
        if let Some(ref p2p) = self.p2p_buffers {
            if p2p.peers_initialized {
                let chunk_toks = (p2p.max_elems / hidden_size).max(1);
                let mut off = 0usize;
                while off < num_tokens {
                    let ct = (num_tokens - off).min(chunk_toks);
                    let byte_off = off * hidden_size * 2;
                    let args = p2p.build_args(
                        (in_ptr as *const u8).add(byte_off) as *const c_void,
                        std::ptr::null_mut(),
                        std::ptr::null(),
                        (out_ptr as *mut u8).add(byte_off) as *mut c_void,
                        ct as i64,
                        hidden_size as i32,
                        self.meta.rms_norm_eps,
                    );
                    self.aot
                        .p2p_allreduce_fp16_residual_rmsnorm(&args, self.stream.raw())?;
                    off += ct;
                }
                return Ok("tp_uva");
            }
        }
        // G08: Never silently copy local shard when `tp > 1` lacks both Direct UVA P2P and NCCL!
        Err(Sm75Error::Cuda {
            code: -1,
            msg: format!(
                "Qwen38FullGpuRunner TP={} AllReduce failed (rank={}, in_cuda_graph={in_cuda_graph}): neither Direct UVA P2P peers nor NcclComm are available",
                self.tp, self.rank
            ),
        })
    }

    /// Execute TP AllReduce + Residual Add + RMSNorm (single fused P2P kernel on decode / graph!).
    #[allow(clippy::too_many_arguments)]
    unsafe fn tp_allreduce_add_rmsnorm(
        &mut self,
        local_in: *const c_void,
        residual_inout: *mut c_void,
        norm_weight: *const c_void,
        normed_out: *mut c_void,
        num_tokens: usize,
        hidden_size: usize,
        in_cuda_graph: bool,
        profiling: bool,
    ) -> Result<()> {
        if self.tp > 1 && self.can_use_p2p(num_tokens, hidden_size) {
            if let Some(ref p2p) = self.p2p_buffers {
                if in_cuda_graph || num_tokens <= P2P_PER_TOK_MAX_TOKENS {
                    let args = p2p.build_args(
                        local_in,
                        residual_inout,
                        norm_weight,
                        normed_out,
                        num_tokens as i64,
                        hidden_size as i32,
                        self.meta.rms_norm_eps,
                    );
                    return self
                        .aot
                        .p2p_allreduce_fp16_residual_rmsnorm(&args, self.stream.raw());
                }
            }
        }
        // The transformer allocates local output and normalized output separately.
        // TP1 uses the same helper to copy into the in-place normalization buffer.
        debug_assert_ne!(local_in, normed_out as *const c_void);
        let route =
            self.tp_allreduce_fp16(local_in, normed_out, num_tokens, hidden_size, in_cuda_graph)?;
        if profiling {
            self.prefill_profile
                .as_mut()
                .unwrap()
                .mark(&self.stream, route)?;
        }
        self.aot.fused_add_rmsnorm_fp16(
            normed_out,
            residual_inout,
            norm_weight,
            num_tokens as i64,
            hidden_size as i32,
            self.meta.rms_norm_eps,
            0,
            self.stream.raw(),
        )?;
        Ok(())
    }

    /// Execute the full 64-layer `Qwen3.8-27B` GPU forward pass (48 GDN + 16 FullAttn + 64 MLP +
    /// optional multi-image ViT / DeepStack / 3D MRoPE / Pool3 GDN export / DSpark-7 & MTP taps + `lm_head`).
    pub(super) unsafe fn run_transformer_gpu(
        &mut self,
        cublas: &CublasHandle,
        view: &Q38StepView,
        eager: Option<&Q38EagerMeta<'_>>,
    ) -> Result<()> {
        let profiling = view.has_prefill && !view.in_cuda_graph && self.prefill_profile.is_some();
        if profiling {
            self.prefill_profile.as_mut().unwrap().begin(&self.stream)?;
        }
        macro_rules! mark {
            ($phase:expr) => {
                if profiling {
                    self.prefill_profile
                        .as_mut()
                        .unwrap()
                        .mark(&self.stream, $phase)?;
                }
            };
        }
        let total_tokens = view.total_tokens;
        let num_seqs = view.num_seqs;
        let h = self.meta.hidden_size;
        let eps = self.meta.rms_norm_eps;
        let humming_locks = self.humming_locks.raw_mut_ptr() as *mut i32;
        let kv_fmt = self.kv_dtype.aot_format_id();
        let kv_row_elems: i64 = match self.kv_dtype {
            KvCacheDType::Fp16 => self.meta.head_dim as i64,
            KvCacheDType::Fp8 => self.meta.head_dim as i64,
            KvCacheDType::Nvfp4 => 144,
        };
        let lut_ptr = if kv_fmt == Sm75QsaKvFormat::Fp16 as i32 {
            std::ptr::null()
        } else {
            self.fp8_lut.as_ptr()
        };

        let d_residual = self.arena.alloc(total_tokens * h * 2)?;
        let d_normed = self.arena.alloc(total_tokens * h * 2)?;
        let d_local_out = self.arena.alloc(total_tokens * h * 2)?;

        // 1. Vocab-Parallel Embedding Lookup + AllReduce + optional multi-image ViT replacement.
        // Text-only tail chunks after images carry `plan.vision` (with 3D MRoPE) and empty
        // `vision_token_positions` / `patch_embeds_f16`: skip scatter while still applying 3D MRoPE.
        let vision_batch_opt = if view.in_cuda_graph {
            None
        } else {
            eager.and_then(|em| em.plan.vision.as_ref())
        };
        let vision_scatter_ops: Vec<(usize, i32)> = if vision_batch_opt.is_some() {
            let em = eager.expect("eager meta required for vision injection");
            q38_collect_vision_scatter_ops(em.plan, em.h_cu_seqlens, total_tokens)
        } else {
            Vec::new()
        };
        let has_vision_embeds = vision_batch_opt
            .is_some_and(|vb| !vb.patch_embeds_f16.is_empty())
            && !vision_scatter_ops.is_empty();

        let embed_dst = if self.tp <= 1 {
            d_residual.as_mut_ptr()
        } else {
            d_local_out.as_mut_ptr()
        };
        self.aot.vocab_parallel_embed_hc_fp16(
            self.embed_tokens.as_ptr(),
            view.d_token_ids,
            embed_dst,
            total_tokens as i64,
            h as i32,
            1,
            self.vocab_offset as i32,
            self.vocab_end as i32,
            self.stream.raw(),
        )?;
        if self.tp > 1 {
            self.tp_allreduce_fp16(
                d_local_out.as_ptr(),
                d_residual.as_mut_ptr(),
                total_tokens,
                h,
                view.in_cuda_graph,
            )?;
        }
        if has_vision_embeds {
            if let Some(vb) = vision_batch_opt {
                q38_scatter_vision_embeds_bounded(
                    &self.runtime,
                    &self.stream,
                    &mut self.arena,
                    d_residual.as_mut_ptr(),
                    &vb.patch_embeds_f16,
                    &vision_scatter_ops,
                    h,
                )?;
            }
        }

        // Initial input_layernorm for layer 0 (`+1.0` pre-added at load time -> `add_unit_offset = 0`).
        // F06: When prefill `M > 8` feeds a FullAttn INT8 GEMM directly and fits in `int8_act_scratch`,
        // fuse RMSNorm + Group128 INT8 quantization via `sm75_rmsnorm_to_int8_g128`!
        let mut normed_int8_ready = false;
        let can_fuse_l0_norm_i8 = !view.in_cuda_graph
            && total_tokens > 8
            && (h % INT8_GROUP_SIZE) == 0
            && total_tokens * h <= self.int8_act_scratch.cap_elems
            && matches!(
                &self.layers[0].mixer,
                Q38MixerWeights::FullAttn { w, .. }
                    if matches!(
                        &w.qkv_proj,
                        Qwen38LinearWeight::Dense(DenseLinearWeight::Int8W8A8(f))
                            if !(env_int8_cublaslt_prefill() && total_tokens >= 256 && f.cublaslt_per_ch.is_some() && self.aot.has_quantize_per_row_i8_fp16() && self.aot.has_dequant_i32_per_row_col_to_fp16())
                    )
            );
        if can_fuse_l0_norm_i8 {
            self.aot.rmsnorm_to_int8_g128(
                d_residual.as_ptr(),
                self.layers[0].input_layernorm.as_ptr(),
                self.int8_act_scratch.q_buf.raw_mut_ptr() as *mut i8,
                self.int8_act_scratch.s_buf.raw_mut_ptr() as *mut f32,
                total_tokens as i32,
                h as i32,
                eps,
                0,
                self.stream.raw(),
            )?;
            normed_int8_ready = true;
        } else {
            self.aot.rmsnorm_fp16(
                d_residual.as_ptr(),
                self.layers[0].input_layernorm.as_ptr(),
                d_normed.as_mut_ptr(),
                total_tokens as i64,
                h as i32,
                eps,
                0,
                self.stream.raw(),
            )?;
        }

        let use_spec_state_kernels = self.max_spec_slots > 1
            && !view.has_prefill
            && view.max_seq_tokens <= self.max_spec_slots;
        let conv_is_prefill = if view.is_all_single_token { 0i32 } else { 1i32 };
        let conv_cu_ptr = if view.is_all_single_token {
            std::ptr::null()
        } else {
            view.d_cu_seqlens
        };
        let num_layers = self.layers.len();
        let mut dspark_tap_idx = 0usize;

        let dense_table_start = eager.map_or(Some(0), |em| {
            q38_dense_table_start(&em.h_state_indices[..num_seqs])
        });
        mark!("embedding");
        for layer_idx in 0..num_layers {
            // Optional DeepStack injection on matching transformer layers (bounded <= 32 MiB staging).
            if let Some(vb) = vision_batch_opt {
                if !vision_scatter_ops.is_empty() {
                    if let Some((_, ds_f16)) = vb
                        .deepstack_embeds
                        .iter()
                        .find(|(l, d)| *l as usize == layer_idx && !d.is_empty())
                    {
                        if q38_inject_deepstack_bounded(
                            &self.runtime,
                            &self.aot,
                            &self.stream,
                            &mut self.arena,
                            d_residual.as_mut_ptr(),
                            ds_f16,
                            &vision_scatter_ops,
                            h,
                        )? {
                            let can_fuse_ds_norm_i8 = !view.in_cuda_graph
                                && total_tokens > 8
                                && (h % INT8_GROUP_SIZE) == 0
                                && total_tokens * h <= self.int8_act_scratch.cap_elems
                                && matches!(
                                    &self.layers[layer_idx].mixer,
                                    Q38MixerWeights::FullAttn { w, .. }
                                        if matches!(
                                            &w.qkv_proj,
                                            Qwen38LinearWeight::Dense(DenseLinearWeight::Int8W8A8(f))
                                                if !(env_int8_cublaslt_prefill() && total_tokens >= 256 && f.cublaslt_per_ch.is_some() && self.aot.has_quantize_per_row_i8_fp16() && self.aot.has_dequant_i32_per_row_col_to_fp16())
                                        )
                                );
                            if can_fuse_ds_norm_i8 {
                                self.aot.rmsnorm_to_int8_g128(
                                    d_residual.as_ptr(),
                                    self.layers[layer_idx].input_layernorm.as_ptr(),
                                    self.int8_act_scratch.q_buf.raw_mut_ptr() as *mut i8,
                                    self.int8_act_scratch.s_buf.raw_mut_ptr() as *mut f32,
                                    total_tokens as i32,
                                    h as i32,
                                    eps,
                                    0,
                                    self.stream.raw(),
                                )?;
                                normed_int8_ready = true;
                            } else {
                                self.aot.rmsnorm_fp16(
                                    d_residual.as_ptr(),
                                    self.layers[layer_idx].input_layernorm.as_ptr(),
                                    d_normed.as_mut_ptr(),
                                    total_tokens as i64,
                                    h as i32,
                                    eps,
                                    0,
                                    self.stream.raw(),
                                )?;
                                normed_int8_ready = false;
                            }
                        }
                    }
                }
            }

            // --- A. Sequence Mixer: GDN (48L) vs Full Causal Paged Attention (16L) ---
            let mix_mark = self.arena.checkpoint();
            match &self.layers[layer_idx].mixer {
                Q38MixerWeights::Gdn { gdn_idx, w } => {
                    let gdn_idx = *gdn_idx;
                    let q_h = self.gdn_q_heads;
                    let v_h = self.gdn_v_heads;
                    let conv_ch = self.gdn_conv_ch;
                    let v_span = v_h * 128;

                    let d_qkvz = self.arena.alloc(total_tokens * (conv_ch + v_span) * 2)?;
                    q38_dispatch_linear(
                        &self.runtime,
                        &self.aot,
                        cublas,
                        &self.stream,
                        &mut self.arena,
                        &self.int8_act_scratch,
                        self.num_sms,
                        self.decode_w8a8,
                        humming_locks,
                        total_tokens,
                        conv_ch + v_span,
                        h,
                        d_normed.as_ptr(),
                        &w.in_proj_qkvz,
                        d_qkvz.as_mut_ptr(),
                    )?;
                    mark!("gdn_projection");
                    let (d_qkv_ptr, d_z_ptr) = if total_tokens == 1 {
                        let base = d_qkvz.as_ptr() as *const u8;
                        (
                            base as *const c_void,
                            base.add(conv_ch * 2) as *const c_void,
                        )
                    } else {
                        let d_qkv = self.arena.alloc(total_tokens * conv_ch * 2)?;
                        let d_z = self.arena.alloc(total_tokens * v_span * 2)?;
                        let tbl = &self.gdn_qkvz_split_tbl;
                        if total_tokens <= tbl.max_tokens {
                            self.aot.moe_gather_compact_fp16(
                                d_qkvz.as_ptr(),
                                tbl.idx0.as_ptr() as *const i32,
                                tbl.d_u32_max.as_ptr() as *const u32,
                                d_qkv.as_mut_ptr(),
                                (total_tokens * tbl.u0) as i32,
                                tbl.unit_cols as i32,
                                self.stream.raw(),
                            )?;
                            self.aot.moe_gather_compact_fp16(
                                d_qkvz.as_ptr(),
                                tbl.idx1.as_ptr() as *const i32,
                                tbl.d_u32_max.as_ptr() as *const u32,
                                d_z.as_mut_ptr(),
                                (total_tokens * tbl.u1) as i32,
                                tbl.unit_cols as i32,
                                self.stream.raw(),
                            )?;
                        } else {
                            let row_stride = (conv_ch + v_span) * 2;
                            for t in 0..total_tokens {
                                let src = (d_qkvz.as_ptr() as *const u8).add(t * row_stride);
                                self.runtime.memcpy_d2d_async(
                                    (d_qkv.as_mut_ptr() as *mut u8).add(t * conv_ch * 2)
                                        as *mut c_void,
                                    src as *const c_void,
                                    conv_ch * 2,
                                    &self.stream,
                                )?;
                                self.runtime.memcpy_d2d_async(
                                    (d_z.as_mut_ptr() as *mut u8).add(t * v_span * 2)
                                        as *mut c_void,
                                    src.add(conv_ch * 2) as *const c_void,
                                    v_span * 2,
                                    &self.stream,
                                )?;
                            }
                        }
                        (d_qkv.as_ptr(), d_z.as_ptr())
                    };

                    // FP16 scalar gates `in_proj_ab [2*v_h, H]` (never quantized).
                    let (d_a_ptr, d_b_ptr) = if total_tokens == 1 {
                        let d_ab = self.arena.alloc(2 * v_h * 2)?;
                        q38_linear_f16_nt(
                            cublas,
                            &self.aot,
                            &self.stream,
                            1,
                            2 * v_h,
                            h,
                            d_normed.as_ptr(),
                            w.in_proj_ab.as_ptr(),
                            d_ab.as_mut_ptr(),
                        )?;
                        let base = d_ab.as_ptr() as *const u8;
                        (base as *const c_void, base.add(v_h * 2) as *const c_void)
                    } else {
                        let d_a = self.arena.alloc(total_tokens * v_h * 2)?;
                        let d_b = self.arena.alloc(total_tokens * v_h * 2)?;
                        let w_ab = w.in_proj_ab.as_ptr() as *const u8;
                        q38_linear_f16_nt(
                            cublas,
                            &self.aot,
                            &self.stream,
                            total_tokens,
                            v_h,
                            h,
                            d_normed.as_ptr(),
                            w_ab as *const c_void,
                            d_a.as_mut_ptr(),
                        )?;
                        q38_linear_f16_nt(
                            cublas,
                            &self.aot,
                            &self.stream,
                            total_tokens,
                            v_h,
                            h,
                            d_normed.as_ptr(),
                            w_ab.add(v_h * h * 2) as *const c_void,
                            d_b.as_mut_ptr(),
                        )?;
                        (d_a.as_ptr(), d_b.as_ptr())
                    };

                    let d_conv_qkv = self.arena.alloc(total_tokens * conv_ch * 2)?;
                    let d_q = self.arena.alloc(total_tokens * q_h * 128 * 2)?;
                    let d_k = self.arena.alloc(total_tokens * q_h * 128 * 2)?;
                    let d_v = self.arena.alloc(total_tokens * v_span * 2)?;
                    let d_g = self.arena.alloc_typed::<f32>(total_tokens * v_h)?;
                    let d_beta = self.arena.alloc_typed::<f32>(total_tokens * v_h)?;
                    let d_o_raw = self.arena.alloc(total_tokens * v_span * 2)?;
                    let d_o_gated = self.arena.alloc(total_tokens * v_span * 2)?;

                    let gdn_pool = &self.gdn_pools[gdn_idx];

                    // Pool3 mid-chunk GDN Conv capture BEFORE conv overwrites `conv_state`.
                    if let Some(em) = eager {
                        if gdn_idx < self.pool3_bank.gdn_conv.len() {
                            let row_bytes = conv_ch * 2;
                            let st3_bytes = 3 * row_bytes;
                            let wide_bytes = self.gdn_conv_state_len * row_bytes;
                            let conv_ckpt_ptr =
                                self.pool3_bank.gdn_conv[gdn_idx].raw_mut_ptr() as *mut u8;
                            for s in 0..num_seqs {
                                let rel = em.h_mid_ckpt_rel_offsets.get(s).copied().unwrap_or(-1);
                                let cslot = em.h_mid_ckpt_slots.get(s).copied().unwrap_or(-1);
                                if rel > 0
                                    && cslot >= 0
                                    && (cslot as usize) < self.pool3_bank.capacity_slots
                                {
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

                    // Causal Conv1D (spec ring vs prefill stage vs standard).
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
                        let em = eager.expect("eager meta required for prefill GDN conv");
                        for s in 0..num_seqs {
                            let slot = em.h_state_indices[s] as usize;
                            let prev = em.h_prev_accepted_slots[s] as usize;
                            self.runtime.memcpy_d2d_async(
                                (d_tmp_c.as_mut_ptr() as *mut u8).add(s * st3_bytes) as *mut c_void,
                                (gdn_pool.conv_state.as_ptr() as *const u8)
                                    .add(slot * wide_bytes + prev * row_bytes)
                                    as *const c_void,
                                st3_bytes,
                                &self.stream,
                            )?;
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
                            self.runtime.memcpy_d2d_async(
                                (gdn_pool.conv_state.raw_mut_ptr() as *mut u8)
                                    .add(slot * wide_bytes)
                                    as *mut c_void,
                                (d_tmp_c.as_ptr() as *const u8).add(s * st3_bytes) as *const c_void,
                                st3_bytes,
                                &self.stream,
                            )?;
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
                        eps,
                        self.stream.raw(),
                    )?;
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

                    mark!("gdn_conv_and_gates");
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

                    let chunked_gdn = !view.in_cuda_graph
                        && !view.is_spec_verify
                        && view.max_seq_tokens >= 64
                        && total_tokens >= 64
                        && mid_ckpt_all_chunk64;
                    if chunked_gdn {
                        let em = eager.expect("eager meta required for chunked GDN");
                        let nt_total: usize = (0..num_seqs)
                            .map(|s| {
                                ((em.h_cu_seqlens[s + 1] - em.h_cu_seqlens[s]).max(0) as usize)
                                    .div_ceil(64)
                            })
                            .sum();
                        let cmark = self.arena.checkpoint();
                        let one_ssm_bytes = v_h * 128 * 128 * 4;
                        let slot_ssm_bytes = self.max_spec_slots * one_ssm_bytes;

                        if self.aot.has_gdn_wy_prefill() {
                            // 4-Kernel WY Fused GDN Prefill (0 h/w/u/v_new HBM writes, 5x less workspace,
                            // bv_hint=0 auto-tunes for Tesla T10 56 SMs!).
                            let d_g_cumsum = self.arena.alloc_typed::<f32>(total_tokens * v_h)?;
                            let d_a_bar = self.arena.alloc(total_tokens * v_h * 64 * 2)?;
                            let d_p_mat = self.arena.alloc(total_tokens * v_h * 64 * 2)?;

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
                                0, // bv_hint=0 auto-adapts for T10 56-SM wave scheduling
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
                                (
                                    (gdn_pool.ssm_state.as_ptr() as *const u8)
                                        .add(slot0 * slot_ssm_bytes + prev0 * one_ssm_bytes)
                                        as *const c_void,
                                    (gdn_pool.ssm_state.raw_mut_ptr() as *mut u8)
                                        .add(slot0 * slot_ssm_bytes)
                                        as *mut c_void,
                                    false,
                                )
                            } else {
                                let d_h_pack = self.arena.alloc(num_seqs * one_ssm_bytes)?;
                                for s in 0..num_seqs {
                                    let slot = em.h_state_indices[s] as usize;
                                    let prev = em.h_prev_accepted_slots[s] as usize;
                                    self.runtime.memcpy_d2d_async(
                                        (d_h_pack.as_mut_ptr() as *mut u8).add(s * one_ssm_bytes)
                                            as *mut c_void,
                                        (gdn_pool.ssm_state.as_ptr() as *const u8)
                                            .add(slot * slot_ssm_bytes + prev * one_ssm_bytes)
                                            as *const c_void,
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
                        self.arena.restore(cmark);
                    } else if use_spec_state_kernels {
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
                        let (q_arg, k_arg, packed_flag, max_seq_arg) = if view.is_all_single_token {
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

                        let fmark = self.arena.checkpoint();
                        let (ck_offs, ck_rows, ck_st, ck_cap, ck_sb, ck_sh) =
                            if has_mid_ckpt && gdn_idx < self.pool3_bank.gdn_ssm.len() {
                                let em = eager.expect("eager meta required for GDN ckpt");
                                let d_co = self.arena.alloc_typed::<i32>(num_seqs)?;
                                let d_cr = self.arena.alloc_typed::<i32>(num_seqs)?;
                                self.runtime.memcpy_h2d_async(
                                    d_co.as_mut_ptr(),
                                    bytemuck::cast_slice(&em.h_mid_ckpt_rel_offsets[..num_seqs]),
                                    &self.stream,
                                )?;
                                self.runtime.memcpy_h2d_async(
                                    d_cr.as_mut_ptr(),
                                    bytemuck::cast_slice(&em.h_mid_ckpt_slots[..num_seqs]),
                                    &self.stream,
                                )?;
                                (
                                    d_co.as_ptr() as *const i32,
                                    d_cr.as_ptr() as *const i32,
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
                                    0,
                                    0,
                                    0,
                                )
                            };

                        let fargs = Sm75GdnForwardArgs {
                            q: q_arg,
                            k: k_arg,
                            v: d_v.as_ptr(),
                            gate: d_g.as_ptr() as *const f32,
                            beta: d_beta.as_ptr() as *const f32,
                            initial_state: gdn_pool.ssm_state.as_ptr() as *const f32,
                            output: d_o_raw.as_mut_ptr(),
                            final_state: gdn_pool.ssm_state.raw_mut_ptr() as *mut f32,
                            cu_seqlens: view.d_cu_seqlens,
                            ckpt_offsets: ck_offs,
                            ckpt_rows: ck_rows,
                            ckpt_state: ck_st,
                            ckpt_capacity: ck_cap,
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
                            state_stride_b: ssm_per_slot_elems as i64,
                            state_stride_h: 128 * 128,
                            state_stride_row: 128,
                            state_stride_col: 1,
                            ckpt_stride_b: ck_sb,
                            ckpt_stride_h: ck_sh,
                            ckpt_stride_row: 128,
                            ckpt_stride_col: 1,
                        };
                        self.aot.gdn_forward_indexed_fp16(
                            &fargs,
                            view.d_state_indices,
                            max_seq_arg,
                            self.stream.raw(),
                        )?;
                        self.arena.restore(fmark);
                    }

                    mark!(if !chunked_gdn {
                        "gdn_recurrent"
                    } else if self.aot.has_gdn_wy_prefill() {
                        "gdn_wy"
                    } else {
                        "gdn_chunk"
                    });
                    if self.meta.gdn_gate_sigmoid {
                        self.aot.gdn_rmsnorm_sigmoid_gate_fp16(
                            d_o_raw.as_ptr(),
                            d_z_ptr,
                            w.norm_w.as_ptr(),
                            d_o_gated.as_mut_ptr(),
                            total_tokens as i64,
                            v_h as i32,
                            128,
                            eps,
                            self.stream.raw(),
                        )?;
                    } else {
                        self.aot.gdn_rmsnorm_silu_gate_fp16(
                            d_o_raw.as_ptr(),
                            d_z_ptr,
                            w.norm_w.as_ptr(),
                            d_o_gated.as_mut_ptr(),
                            total_tokens as i64,
                            v_h as i32,
                            128,
                            eps,
                            self.stream.raw(),
                        )?;
                    }

                    q38_dispatch_linear(
                        &self.runtime,
                        &self.aot,
                        cublas,
                        &self.stream,
                        &mut self.arena,
                        &self.int8_act_scratch,
                        self.num_sms,
                        self.decode_w8a8,
                        humming_locks,
                        total_tokens,
                        h,
                        v_span,
                        d_o_gated.as_ptr(),
                        &w.out_proj,
                        d_local_out.as_mut_ptr(),
                    )?;
                    mark!("gdn_output");
                }
                Q38MixerWeights::FullAttn { attn_idx, w } => {
                    let attn_idx = *attn_idx;
                    let q_h = self.attn_q_heads;
                    let kv_h = self.attn_kv_heads;
                    let hd = self.meta.head_dim;
                    let q_dim = q_h * hd;
                    let q_proj_cols = if w.is_gated_q { 2 * q_dim } else { q_dim };
                    let kv_dim = kv_h * hd;
                    let total_qkv = q_proj_cols + 2 * kv_dim;

                    let d_qkv = self.arena.alloc(total_tokens * total_qkv * 2)?;
                    if normed_int8_ready {
                        if let Qwen38LinearWeight::Dense(DenseLinearWeight::Int8W8A8(flat)) =
                            &w.qkv_proj
                        {
                            dispatch_w8a8_int8_weight(
                                &self.aot,
                                &self.stream,
                                self.num_sms,
                                sk_locks_for_m(humming_locks, total_tokens),
                                total_tokens,
                                total_qkv,
                                h,
                                self.int8_act_scratch.q_buf.as_ptr() as *const i8,
                                self.int8_act_scratch.s_buf.as_ptr() as *const f32,
                                flat,
                                d_qkv.as_mut_ptr(),
                            )?;
                        } else {
                            q38_dispatch_linear(
                                &self.runtime,
                                &self.aot,
                                cublas,
                                &self.stream,
                                &mut self.arena,
                                &self.int8_act_scratch,
                                self.num_sms,
                                self.decode_w8a8,
                                humming_locks,
                                total_tokens,
                                total_qkv,
                                h,
                                d_normed.as_ptr(),
                                &w.qkv_proj,
                                d_qkv.as_mut_ptr(),
                            )?;
                        }
                    } else {
                        q38_dispatch_linear(
                            &self.runtime,
                            &self.aot,
                            cublas,
                            &self.stream,
                            &mut self.arena,
                            &self.int8_act_scratch,
                            self.num_sms,
                            self.decode_w8a8,
                            humming_locks,
                            total_tokens,
                            total_qkv,
                            h,
                            d_normed.as_ptr(),
                            &w.qkv_proj,
                            d_qkv.as_mut_ptr(),
                        )?;
                    }

                    let (d_qg_ptr, d_k_ptr, d_v_ptr) = if total_tokens == 1 {
                        let base = d_qkv.as_mut_ptr() as *mut u8;
                        (
                            base as *mut c_void,
                            base.add(q_proj_cols * 2) as *mut c_void,
                            base.add((q_proj_cols + kv_dim) * 2) as *mut c_void,
                        )
                    } else {
                        let d_qg = self.arena.alloc(total_tokens * q_proj_cols * 2)?;
                        let d_k = self.arena.alloc(total_tokens * kv_dim * 2)?;
                        let d_v = self.arena.alloc(total_tokens * kv_dim * 2)?;
                        let tbl_opt = if w.is_gated_q {
                            self.attn_qkv_split_tbl_gated.as_ref()
                        } else {
                            self.attn_qkv_split_tbl_plain.as_ref()
                        };
                        if let Some(tbl) = tbl_opt.filter(|t| total_tokens <= t.max_tokens) {
                            self.aot.moe_gather_compact_fp16(
                                d_qkv.as_ptr(),
                                tbl.idx0.as_ptr() as *const i32,
                                tbl.d_u32_max.as_ptr() as *const u32,
                                d_qg.as_mut_ptr(),
                                (total_tokens * tbl.u0) as i32,
                                tbl.unit_cols as i32,
                                self.stream.raw(),
                            )?;
                            self.aot.moe_gather_compact_fp16(
                                d_qkv.as_ptr(),
                                tbl.idx1.as_ptr() as *const i32,
                                tbl.d_u32_max.as_ptr() as *const u32,
                                d_k.as_mut_ptr(),
                                (total_tokens * tbl.u1) as i32,
                                tbl.unit_cols as i32,
                                self.stream.raw(),
                            )?;
                            self.aot.moe_gather_compact_fp16(
                                d_qkv.as_ptr(),
                                tbl.idx2.as_ptr() as *const i32,
                                tbl.d_u32_max.as_ptr() as *const u32,
                                d_v.as_mut_ptr(),
                                (total_tokens * tbl.u2) as i32,
                                tbl.unit_cols as i32,
                                self.stream.raw(),
                            )?;
                        } else {
                            let rs = total_qkv * 2;
                            for t in 0..total_tokens {
                                let src = (d_qkv.as_ptr() as *const u8).add(t * rs);
                                self.runtime.memcpy_d2d_async(
                                    (d_qg.as_mut_ptr() as *mut u8).add(t * q_proj_cols * 2)
                                        as *mut c_void,
                                    src as *const c_void,
                                    q_proj_cols * 2,
                                    &self.stream,
                                )?;
                                self.runtime.memcpy_d2d_async(
                                    (d_k.as_mut_ptr() as *mut u8).add(t * kv_dim * 2) as *mut c_void,
                                    src.add(q_proj_cols * 2) as *const c_void,
                                    kv_dim * 2,
                                    &self.stream,
                                )?;
                                self.runtime.memcpy_d2d_async(
                                    (d_v.as_mut_ptr() as *mut u8).add(t * kv_dim * 2) as *mut c_void,
                                    src.add((q_proj_cols + kv_dim) * 2) as *const c_void,
                                    kv_dim * 2,
                                    &self.stream,
                                )?;
                            }
                        }
                        (d_qg.as_mut_ptr(), d_k.as_mut_ptr(), d_v.as_mut_ptr())
                    };

                    let (d_q_ptr, d_gate_ptr) = if w.is_gated_q {
                        let d_q = self.arena.alloc(total_tokens * q_dim * 2)?;
                        let d_gate = self.arena.alloc(total_tokens * q_dim * 2)?;
                        self.aot.qsa_split_qgate_fp16(
                            d_qg_ptr as *const c_void,
                            d_q.as_mut_ptr(),
                            d_gate.as_mut_ptr(),
                            total_tokens as i64,
                            q_h as i32,
                            hd as i32,
                            self.stream.raw(),
                        )?;
                        (d_q.as_mut_ptr(), d_gate.as_ptr())
                    } else {
                        (d_qg_ptr, std::ptr::null())
                    };

                    self.aot.qk_rmsnorm_fp16(
                        d_q_ptr,
                        w.q_norm.as_ptr(),
                        total_tokens as i64,
                        q_h as i32,
                        hd as i32,
                        eps,
                        1,
                        self.stream.raw(),
                    )?;
                    self.aot.qk_rmsnorm_fp16(
                        d_k_ptr,
                        w.k_norm.as_ptr(),
                        total_tokens as i64,
                        kv_h as i32,
                        hd as i32,
                        eps,
                        1,
                        self.stream.raw(),
                    )?;

                    if !view.d_mrope_pos_3d.is_null() && !view.d_mrope_cos_sin.is_null() {
                        let [sec_t, sec_h, sec_w] = DEFAULT_QWEN4_MROPE_SECTION;
                        self.aot.interleaved_mrope_3d_fp16(
                            d_q_ptr,
                            d_k_ptr,
                            view.d_mrope_pos_3d,
                            view.d_mrope_cos_sin,
                            total_tokens as i64,
                            q_h as i32,
                            kv_h as i32,
                            hd as i32,
                            self.meta.rotary_dim,
                            sec_t as i32,
                            sec_h as i32,
                            sec_w as i32,
                            self.stream.raw(),
                        )?;
                    } else {
                        self.aot.qsa_neox_partial_rope_fp16(
                            d_q_ptr,
                            d_k_ptr,
                            view.d_rope_positions,
                            total_tokens as i64,
                            q_h as i32,
                            kv_h as i32,
                            hd as i32,
                            self.meta.rotary_dim,
                            self.meta.rope_theta,
                            self.stream.raw(),
                        )?;
                    }

                    let kv_pool = &self.kv_pools[attn_idx];
                    let (ks, vs) = if kv_fmt == Sm75QsaKvFormat::Fp8 as i32 {
                        (w.k_scale, w.v_scale)
                    } else {
                        (1.0f32, 1.0f32)
                    };
                    self.aot.qsa_kv_quant_store(
                        d_k_ptr as *const c_void,
                        d_v_ptr as *const c_void,
                        view.d_slot_mapping,
                        kv_pool.k_cache.raw_mut_ptr(),
                        kv_pool.v_cache.raw_mut_ptr(),
                        total_tokens as i32,
                        kv_h as i32,
                        hd as i32,
                        QWEN38_PAGE_SIZE as i32,
                        kv_fmt,
                        ks,
                        vs,
                        self.stream.raw(),
                    )?;

                    let d_attn_out = self.arena.alloc(total_tokens * q_dim * 2)?;
                    let softmax_scale = 1.0f32 / (hd as f32).sqrt();
                    let stride_kv_head = kv_row_elems;
                    let stride_kv_page = (kv_h as i64) * stride_kv_head;
                    let stride_kv_block = (QWEN38_PAGE_SIZE as i64) * stride_kv_page;
                    mark!("attention_projection_kv");
                    let dcp_single_shot_mem_ok = if self.dcp > 1 {
                        total_tokens * (self.dcp * q_h) * hd * 6 <= 96 * 1024 * 1024
                    } else {
                        true
                    };

                    if !view.in_cuda_graph
                        && self.dcp <= 1
                        && hd == 256
                        && kv_fmt != Sm75QsaKvFormat::Nvfp4 as i32
                        && self.aot.has_fa2_d256_paged_prefill()
                        && (view.has_prefill
                            || view.max_seq_tokens >= 16
                            || view.max_vis > Q38_TILED_KV_CHUNK as i32)
                    {
                        // FA2 D=256 Paged Prefill (all 16 gated & ungated full-attention layers,
                        // fused FP32 sigmoid gate, LPT causal tiling, FP16/FP8 KV LUT -> 32x less KV read!).
                        let amark = self.arena.checkpoint();
                        let bt_for_fa2: *const i32 = if let Some(start) = dense_table_start {
                            view.d_block_table.add(start * view.table_width)
                        } else if let Some(em) = eager {
                            let d_bt_dense =
                                self.arena.alloc_typed::<i32>(num_seqs * view.table_width)?;
                            let row_bytes = view.table_width * 4;
                            for s in 0..num_seqs {
                                let slot = em.h_state_indices[s] as usize;
                                self.runtime.memcpy_d2d_async(
                                    (d_bt_dense.as_mut_ptr() as *mut u8).add(s * row_bytes)
                                        as *mut c_void,
                                    (view.d_block_table as *const u8).add(slot * row_bytes)
                                        as *const c_void,
                                    row_bytes,
                                    &self.stream,
                                )?;
                            }
                            d_bt_dense.as_ptr() as *const i32
                        } else {
                            view.d_block_table
                        };
                        let lpt_ws_bytes = if num_seqs > 1 {
                            sm75_fa2_d256_lpt_workspace_bytes(num_seqs, total_tokens)
                        } else {
                            0
                        };
                        let (ws_ptr, ws_bytes) = if lpt_ws_bytes > 0 {
                            let d_ws = self.arena.alloc(lpt_ws_bytes)?;
                            (d_ws.as_mut_ptr(), d_ws.len())
                        } else {
                            (std::ptr::null_mut(), 0)
                        };
                        let gate_opt = if w.is_gated_q {
                            d_gate_ptr
                        } else {
                            std::ptr::null()
                        };
                        self.aot.fa2_d256_paged_prefill_fp16(
                            d_q_ptr as *const c_void,
                            kv_pool.k_cache.as_ptr(),
                            kv_pool.v_cache.as_ptr(),
                            view.d_cu_seqlens,
                            bt_for_fa2,
                            view.d_seq_lens_kv,
                            lut_ptr,
                            gate_opt,
                            d_attn_out.as_mut_ptr(),
                            std::ptr::null_mut(),
                            ws_ptr,
                            ws_bytes,
                            num_seqs as i32,
                            total_tokens as i32,
                            q_h as i32,
                            kv_h as i32,
                            QWEN38_PAGE_SIZE as i32,
                            view.table_width as i32,
                            0,
                            kv_fmt,
                            1,
                            0,
                            0,
                            softmax_scale * ks,
                            vs,
                            self.stream.raw(),
                        )?;
                        self.arena.restore(amark);
                    } else if !view.in_cuda_graph
                        && self.dcp > 1
                        && hd == 256
                        && kv_fmt != Sm75QsaKvFormat::Nvfp4 as i32
                        && self.aot.has_fa2_d256_paged_prefill_lse()
                        && dcp_single_shot_mem_ok
                        && (view.has_prefill
                            || view.max_seq_tokens >= 16
                            || view.max_vis > Q38_TILED_KV_CHUNK as i32)
                    {
                        // F05: FA2 D=256 Paged Prefill with DCP=2/4 LSE merge (`15.93x` speedup on
                        // Qwen3.8-FP8 with DCP=2/4!): Q-head P2P AllGather -> `fa2_d256_paged_prefill_lse_fp16`
                        // (FP32 output + natural-log LSE `is_lse_base_on_e=1`) -> `dcp_direct_a2a_lse_reduce_gated_fp16`.
                        let amark = self.arena.checkpoint();
                        let dcp_ws = self.dcp_ws.as_ref().unwrap();
                        let total_dcp_heads = self.dcp * q_h;
                        let dcp_q_dim = total_dcp_heads * hd;
                        let d_q_all = self.arena.alloc(total_tokens * dcp_q_dim * 2)?;
                        let d_dcp_partial_out =
                            self.arena.alloc_typed::<f32>(total_tokens * dcp_q_dim)?;
                        let d_dcp_partial_lse =
                            self.arena.alloc_typed::<f32>(total_tokens * total_dcp_heads)?;

                        // 1. Direct UVA Q-head P2P AllGather across the DCP group.
                        let mut ag_off = 0usize;
                        while ag_off < total_tokens {
                            let ct = (total_tokens - ag_off).min(dcp_ws.max_tokens);
                            let in_chunk = (d_q_ptr as *const u8).add(ag_off * q_dim * 2)
                                as *const c_void;
                            let out_chunk = (d_q_all.as_mut_ptr() as *mut u8)
                                .add(ag_off * dcp_q_dim * 2)
                                as *mut c_void;
                            self.aot.p2p_allgather_fp16(
                                in_chunk,
                                out_chunk,
                                dcp_ws.peer_q_buf_ptrs.as_ptr() as *const u64,
                                dcp_ws.peer_q_flag_ptrs.as_ptr() as *const u64,
                                dcp_ws.q_staging.raw_mut_ptr(),
                                dcp_ws.q_flags.raw_mut_ptr() as *mut u32,
                                dcp_ws.q_epoch.raw_mut_ptr() as *mut u64,
                                ct as i64,
                                q_dim as i32,
                                self.dcp as i32,
                                self.dcp_rank as i32,
                                self.stream.raw(),
                            )?;
                            ag_off += ct;
                        }

                        mark!("dcp_gather");
                        // 2. Compact block_table to dense [num_seqs, table_width] when slots != 0..num_seqs.
                        let bt_for_fa2: *const i32 = if let Some(start) = dense_table_start {
                            view.d_block_table.add(start * view.table_width)
                        } else if let Some(em) = eager {
                            let d_bt_dense =
                                self.arena.alloc_typed::<i32>(num_seqs * view.table_width)?;
                            let row_bytes = view.table_width * 4;
                            for s in 0..num_seqs {
                                let slot = em.h_state_indices[s] as usize;
                                self.runtime.memcpy_d2d_async(
                                    (d_bt_dense.as_mut_ptr() as *mut u8).add(s * row_bytes)
                                        as *mut c_void,
                                    (view.d_block_table as *const u8).add(slot * row_bytes)
                                        as *const c_void,
                                    row_bytes,
                                    &self.stream,
                                )?;
                            }
                            d_bt_dense.as_ptr() as *const i32
                        } else {
                            view.d_block_table
                        };
                        let lpt_ws_bytes = if num_seqs > 1 {
                            sm75_fa2_d256_lpt_workspace_bytes(num_seqs, total_tokens)
                        } else {
                            0
                        };
                        let (ws_ptr, ws_bytes) = if lpt_ws_bytes > 0 {
                            let d_ws = self.arena.alloc(lpt_ws_bytes)?;
                            (d_ws.as_mut_ptr(), d_ws.len())
                        } else {
                            (std::ptr::null_mut(), 0)
                        };

                        // 3. FA2 D=256 paged prefill with per-token DCP visibility lens -> FP32 + natural-log LSE.
                        self.aot.fa2_d256_paged_prefill_lse_fp16(
                            d_q_all.as_ptr(),
                            kv_pool.k_cache.as_ptr(),
                            kv_pool.v_cache.as_ptr(),
                            view.d_cu_seqlens,
                            bt_for_fa2,
                            view.d_seq_lens_kv,
                            view.d_token_vis_lens,
                            lut_ptr,
                            std::ptr::null(),
                            d_dcp_partial_out.as_mut_ptr(),
                            d_dcp_partial_lse.as_mut_ptr() as *mut f32,
                            ws_ptr,
                            ws_bytes,
                            num_seqs as i32,
                            total_tokens as i32,
                            total_dcp_heads as i32,
                            kv_h as i32,
                            QWEN38_PAGE_SIZE as i32,
                            view.table_width as i32,
                            0,
                            kv_fmt,
                            1,
                            1, // output_is_fp32 = 1 for exact DCP LSE merge
                            softmax_scale * ks,
                            vs,
                            self.stream.raw(),
                        )?;

                        mark!("fa2_dcp");
                        // 4. Direct UVA DCP FP32 LSE All-to-All Reduce (base-e LSE!) + optional sigmoid gate -> FP16.
                        let gate_mode = if w.is_gated_q { 0i32 } else { -1i32 };
                        let mut dcp_off = 0usize;
                        while dcp_off < total_tokens {
                            let ct = (total_tokens - dcp_off).min(dcp_ws.max_tokens);
                            let po_ptr = (d_dcp_partial_out.as_ptr() as *const f32)
                                .add(dcp_off * dcp_q_dim);
                            let pl_ptr = (d_dcp_partial_lse.as_ptr() as *const f32)
                                .add(dcp_off * total_dcp_heads);
                            let gate_chunk = if w.is_gated_q {
                                (d_gate_ptr as *const u8).add(dcp_off * q_dim * 2) as *const c_void
                            } else {
                                std::ptr::null()
                            };
                            let out_chunk = (d_attn_out.as_mut_ptr() as *mut u8)
                                .add(dcp_off * q_dim * 2)
                                as *mut c_void;
                            let mut dcp_args = dcp_ws.build_lse_reduce_args(
                                po_ptr,
                                pl_ptr,
                                std::ptr::null_mut(),
                                ct,
                                total_dcp_heads,
                            );
                            // CRITICAL (F05): `sm75_fa2_d256_paged_prefill_lse_fp16` outputs natural-log LSE!
                            dcp_args.is_lse_base_on_e = 1;
                            self.aot.dcp_direct_a2a_lse_reduce_gated_fp16(
                                &dcp_args,
                                gate_chunk,
                                out_chunk,
                                gate_mode,
                                self.stream.raw(),
                            )?;
                            dcp_off += ct;
                        }
                        mark!("dcp_reduce");
                        self.arena.restore(amark);
                    } else if self.dcp <= 1
                        && !w.is_gated_q
                        && kv_fmt != Sm75QsaKvFormat::Nvfp4 as i32
                        && (vs - 1.0f32).abs() < 1e-6
                        && (!view.in_cuda_graph
                            || eager.is_some_and(|em| {
                                (0..num_seqs).all(|s| em.h_state_indices[s] as usize == s)
                            }))
                    {
                        // Ungated DCP=1 FP16/FP8 full causal paged FlashAttention-2 (supports up to 262K).
                        // G08: Compact `view.d_block_table` into dense `d_bt_dense` when slots != 0..num_seqs!
                        let amark = self.arena.checkpoint();
                        let bt_for_fa: *const i32 = if let Some(start) = dense_table_start {
                            view.d_block_table.add(start * view.table_width)
                        } else if let Some(em) = eager {
                            let d_bt_dense =
                                self.arena.alloc_typed::<i32>(num_seqs * view.table_width)?;
                            let row_bytes = view.table_width * 4;
                            for s in 0..num_seqs {
                                let slot = em.h_state_indices[s] as usize;
                                self.runtime.memcpy_d2d_async(
                                    (d_bt_dense.as_mut_ptr() as *mut u8).add(s * row_bytes)
                                        as *mut c_void,
                                    (view.d_block_table as *const u8).add(slot * row_bytes)
                                        as *const c_void,
                                    row_bytes,
                                    &self.stream,
                                )?;
                            }
                            d_bt_dense.as_ptr() as *const i32
                        } else {
                            view.d_block_table
                        };
                        let ws_bytes = (total_tokens * q_h * 32).max(64 * 1024);
                        let d_fa_ws = self.arena.alloc(ws_bytes)?;
                        let fa_args = Sm75FlashAttnArgs {
                            q: d_q_ptr as *const c_void,
                            k: kv_pool.k_cache.as_ptr(),
                            v: kv_pool.v_cache.as_ptr(),
                            cu_seqlens_q: view.d_cu_seqlens,
                            cu_seqlens_kv: std::ptr::null(),
                            block_table: bt_for_fa,
                            seq_lens_kv: view.d_seq_lens_kv,
                            kv_lut: lut_ptr,
                            output: d_attn_out.as_mut_ptr(),
                            lse: std::ptr::null_mut(),
                            workspace: d_fa_ws.as_mut_ptr(),
                            workspace_bytes: d_fa_ws.len(),
                            batch_size: num_seqs as i32,
                            num_qo_tokens: total_tokens as i32,
                            num_kv_tokens: total_tokens as i32,
                            num_qo_heads: q_h as i32,
                            num_kv_heads: kv_h as i32,
                            head_dim: hd as i32,
                            page_size: QWEN38_PAGE_SIZE as i32,
                            max_blocks_per_seq: view.table_width as i32,
                            window_left: 0,
                            kv_dtype: kv_fmt,
                            mode: Sm75FlashAttnMode::CausalPaged as i32,
                            softmax_scale: softmax_scale * ks,
                        };
                        self.aot.flash_attn_forward(&fa_args, self.stream.raw())?;
                        self.arena.restore(amark);
                    } else if view.max_vis <= Q38_TILED_KV_CHUNK as i32
                        && (total_tokens * (view.max_vis as usize + 1) * 4) <= 64 * 1024 * 1024
                        && (view.in_cuda_graph || dcp_single_shot_mem_ok)
                    {
                        // Fast single-shot SM75 WMMA paged attention (100% CUDA Graph safe,
                        // supports FP16 / FP8 / NVFP4 + fused FP32 sigmoid gate + Direct UVA DCP2/4!).
                        // `view.max_vis` is rank-invariant (`dcp_max_vis` or static graph tier),
                        // ensuring all DCP ranks enter identical branches & P2P chunk counts.
                        let amark = self.arena.checkpoint();
                        let sel_w = view.max_vis.max(1);
                        let d_idx =
                            self.arena.alloc_typed::<i32>(total_tokens * (sel_w as usize + 1))?;
                        self.aot.qsa_persistent_topk(
                            d_q_ptr as *const f32,
                            view.d_token_vis_lens,
                            d_idx.as_mut_ptr() as *mut i32,
                            total_tokens as i32,
                            sel_w,
                            sel_w,
                            self.stream.raw(),
                        )?;
                        let num_tiles = ((sel_w as usize) + 31) / 32;
                        let num_splits = if total_tokens <= 8 && num_tiles >= 4 {
                            (num_tiles / 2).clamp(1, 32)
                        } else {
                            1
                        };
                        if self.dcp > 1 {
                            let dcp_ws = self.dcp_ws.as_ref().unwrap();
                            let total_dcp_heads = self.dcp * q_h;
                            let dcp_q_dim = total_dcp_heads * hd;
                            let d_q_all = self.arena.alloc(total_tokens * dcp_q_dim * 2)?;
                            let d_dcp_partial_out =
                                self.arena.alloc_typed::<f32>(total_tokens * dcp_q_dim)?;
                            let d_dcp_partial_lse =
                                self.arena.alloc_typed::<f32>(total_tokens * total_dcp_heads)?;

                            // 1. Direct UVA Q-head P2P AllGather across the DCP group.
                            let mut ag_off = 0usize;
                            while ag_off < total_tokens {
                                let ct = (total_tokens - ag_off).min(dcp_ws.max_tokens);
                                let in_chunk = (d_q_ptr as *const u8).add(ag_off * q_dim * 2)
                                    as *const c_void;
                                let out_chunk = (d_q_all.as_mut_ptr() as *mut u8)
                                    .add(ag_off * dcp_q_dim * 2)
                                    as *mut c_void;
                                self.aot.p2p_allgather_fp16(
                                    in_chunk,
                                    out_chunk,
                                    dcp_ws.peer_q_buf_ptrs.as_ptr() as *const u64,
                                    dcp_ws.peer_q_flag_ptrs.as_ptr() as *const u64,
                                    dcp_ws.q_staging.raw_mut_ptr(),
                                    dcp_ws.q_flags.raw_mut_ptr() as *mut u32,
                                    dcp_ws.q_epoch.raw_mut_ptr() as *mut u64,
                                    ct as i64,
                                    q_dim as i32,
                                    self.dcp as i32,
                                    self.dcp_rank as i32,
                                    self.stream.raw(),
                                )?;
                                ag_off += ct;
                            }

                            // 2. Local DCP WMMA attention over `total_dcp_heads` returning FP32 + log2 LSE.
                            if num_splits == 1 {
                                let qsa_args = Sm75QsaPagedArgs {
                                    q: d_q_all.as_ptr(),
                                    k_cache: kv_pool.k_cache.as_ptr(),
                                    v_cache: kv_pool.v_cache.as_ptr(),
                                    indices: d_idx.as_ptr() as *const i32,
                                    block_table: view.d_block_table,
                                    token_to_req: view.d_token_to_req,
                                    partial_output: std::ptr::null_mut(),
                                    partial_lse: d_dcp_partial_lse.as_mut_ptr(),
                                    output: d_dcp_partial_out.as_mut_ptr(),
                                    output_gate: std::ptr::null(),
                                    lut: lut_ptr,
                                    softmax_scale: softmax_scale * ks,
                                    output_scale: vs,
                                    stride_q_row: dcp_q_dim as i64,
                                    stride_q_head: hd as i64,
                                    stride_k_block: stride_kv_block,
                                    stride_k_page: stride_kv_page,
                                    stride_k_head: stride_kv_head,
                                    stride_v_block: stride_kv_block,
                                    stride_v_page: stride_kv_page,
                                    stride_v_head: stride_kv_head,
                                    stride_indices_row: (sel_w + 1) as i64,
                                    stride_table_req: view.table_width as i64,
                                    stride_out_row: dcp_q_dim as i64,
                                    stride_out_head: hd as i64,
                                    stride_gate_row: 0,
                                    stride_gate_head: 0,
                                    rows: total_tokens as i32,
                                    num_blocks: self.num_kv_blocks as i32,
                                    num_requests: self.max_seq_slots as i32,
                                    sel_width: sel_w,
                                    page_size: QWEN38_PAGE_SIZE as i32,
                                    table_width: view.table_width as i32,
                                    kv_heads: kv_h as i32,
                                    heads: total_dcp_heads as i32,
                                    num_splits: 1,
                                    kv_format: kv_fmt,
                                    return_lse: 1,
                                };
                                self.aot.qsa_paged_wmma(&qsa_args, self.stream.raw())?;
                            } else {
                                let d_part_out = self
                                    .arena
                                    .alloc_typed::<f32>(num_splits * total_tokens * dcp_q_dim)?;
                                let d_part_lse = self.arena.alloc_typed::<f32>(
                                    num_splits * total_tokens * total_dcp_heads,
                                )?;
                                let qsa_args = Sm75QsaPagedArgs {
                                    q: d_q_all.as_ptr(),
                                    k_cache: kv_pool.k_cache.as_ptr(),
                                    v_cache: kv_pool.v_cache.as_ptr(),
                                    indices: d_idx.as_ptr() as *const i32,
                                    block_table: view.d_block_table,
                                    token_to_req: view.d_token_to_req,
                                    partial_output: d_part_out.as_mut_ptr(),
                                    partial_lse: d_part_lse.as_mut_ptr(),
                                    output: std::ptr::null_mut(),
                                    output_gate: std::ptr::null(),
                                    lut: lut_ptr,
                                    softmax_scale: softmax_scale * ks,
                                    output_scale: vs,
                                    stride_q_row: dcp_q_dim as i64,
                                    stride_q_head: hd as i64,
                                    stride_k_block: stride_kv_block,
                                    stride_k_page: stride_kv_page,
                                    stride_k_head: stride_kv_head,
                                    stride_v_block: stride_kv_block,
                                    stride_v_page: stride_kv_page,
                                    stride_v_head: stride_kv_head,
                                    stride_indices_row: (sel_w + 1) as i64,
                                    stride_table_req: view.table_width as i64,
                                    stride_out_row: dcp_q_dim as i64,
                                    stride_out_head: hd as i64,
                                    stride_gate_row: 0,
                                    stride_gate_head: 0,
                                    rows: total_tokens as i32,
                                    num_blocks: self.num_kv_blocks as i32,
                                    num_requests: self.max_seq_slots as i32,
                                    sel_width: sel_w,
                                    page_size: QWEN38_PAGE_SIZE as i32,
                                    table_width: view.table_width as i32,
                                    kv_heads: kv_h as i32,
                                    heads: total_dcp_heads as i32,
                                    num_splits: num_splits as i32,
                                    kv_format: kv_fmt,
                                    return_lse: 1,
                                };
                                self.aot.qsa_paged_wmma(&qsa_args, self.stream.raw())?;
                                let merge_args = Sm75QsaMergeSplitkArgs {
                                    partial_output: d_part_out.as_ptr() as *const f32,
                                    partial_lse: d_part_lse.as_ptr() as *const f32,
                                    output_gate: std::ptr::null(),
                                    output: d_dcp_partial_out.as_mut_ptr(),
                                    out_lse: d_dcp_partial_lse.as_mut_ptr() as *mut f32,
                                    stride_out_row: dcp_q_dim as i64,
                                    stride_out_head: hd as i64,
                                    stride_gate_row: 0,
                                    stride_gate_head: 0,
                                    rows: total_tokens as i32,
                                    heads: total_dcp_heads as i32,
                                    num_splits: num_splits as i32,
                                    return_lse: 1,
                                };
                                self.aot.qsa_merge_splitk(&merge_args, self.stream.raw())?;
                            }

                            // 3. Fused Direct UVA DCP FP32 LSE All-to-All Reduce + optional sigmoid gate -> FP16.
                            let gate_mode = if w.is_gated_q { 0i32 } else { -1i32 };
                            let mut dcp_off = 0usize;
                            while dcp_off < total_tokens {
                                let ct = (total_tokens - dcp_off).min(dcp_ws.max_tokens);
                                let po_ptr = (d_dcp_partial_out.as_ptr() as *const f32)
                                    .add(dcp_off * dcp_q_dim);
                                let pl_ptr = (d_dcp_partial_lse.as_ptr() as *const f32)
                                    .add(dcp_off * total_dcp_heads);
                                let gate_chunk = if w.is_gated_q {
                                    (d_gate_ptr as *const u8).add(dcp_off * q_dim * 2)
                                        as *const c_void
                                } else {
                                    std::ptr::null()
                                };
                                let out_chunk = (d_attn_out.as_mut_ptr() as *mut u8)
                                    .add(dcp_off * q_dim * 2)
                                    as *mut c_void;
                                let dcp_args = dcp_ws.build_lse_reduce_args(
                                    po_ptr,
                                    pl_ptr,
                                    std::ptr::null_mut(),
                                    ct,
                                    total_dcp_heads,
                                );
                                self.aot.dcp_direct_a2a_lse_reduce_gated_fp16(
                                    &dcp_args,
                                    gate_chunk,
                                    out_chunk,
                                    gate_mode,
                                    self.stream.raw(),
                                )?;
                                dcp_off += ct;
                            }
                        } else {
                            let eff_gate = if w.is_gated_q {
                                d_gate_ptr
                            } else {
                                self.unit_gate_buf.as_ptr()
                            };
                            if num_splits == 1 {
                                let qsa_args = Sm75QsaPagedArgs {
                                    q: d_q_ptr as *const c_void,
                                    k_cache: kv_pool.k_cache.as_ptr(),
                                    v_cache: kv_pool.v_cache.as_ptr(),
                                    indices: d_idx.as_ptr() as *const i32,
                                    block_table: view.d_block_table,
                                    token_to_req: view.d_token_to_req,
                                    partial_output: std::ptr::null_mut(),
                                    partial_lse: std::ptr::null_mut(),
                                    output: d_attn_out.as_mut_ptr(),
                                    output_gate: eff_gate,
                                    lut: lut_ptr,
                                    softmax_scale: softmax_scale * ks,
                                    output_scale: vs,
                                    stride_q_row: q_dim as i64,
                                    stride_q_head: hd as i64,
                                    stride_k_block: stride_kv_block,
                                    stride_k_page: stride_kv_page,
                                    stride_k_head: stride_kv_head,
                                    stride_v_block: stride_kv_block,
                                    stride_v_page: stride_kv_page,
                                    stride_v_head: stride_kv_head,
                                    stride_indices_row: (sel_w + 1) as i64,
                                    stride_table_req: view.table_width as i64,
                                    stride_out_row: q_dim as i64,
                                    stride_out_head: hd as i64,
                                    stride_gate_row: if w.is_gated_q { q_dim as i64 } else { 0 },
                                    stride_gate_head: hd as i64,
                                    rows: total_tokens as i32,
                                    num_blocks: self.num_kv_blocks as i32,
                                    num_requests: self.max_seq_slots as i32,
                                    sel_width: sel_w,
                                    page_size: QWEN38_PAGE_SIZE as i32,
                                    table_width: view.table_width as i32,
                                    kv_heads: kv_h as i32,
                                    heads: q_h as i32,
                                    num_splits: 1,
                                    kv_format: kv_fmt,
                                    return_lse: 0,
                                };
                                self.aot.qsa_paged_wmma(&qsa_args, self.stream.raw())?;
                            } else {
                                let d_part_out = self
                                    .arena
                                    .alloc_typed::<f32>(num_splits * total_tokens * q_dim)?;
                                let d_part_lse = self
                                    .arena
                                    .alloc_typed::<f32>(num_splits * total_tokens * q_h)?;
                                let qsa_args = Sm75QsaPagedArgs {
                                    q: d_q_ptr as *const c_void,
                                    k_cache: kv_pool.k_cache.as_ptr(),
                                    v_cache: kv_pool.v_cache.as_ptr(),
                                    indices: d_idx.as_ptr() as *const i32,
                                    block_table: view.d_block_table,
                                    token_to_req: view.d_token_to_req,
                                    partial_output: d_part_out.as_mut_ptr(),
                                    partial_lse: d_part_lse.as_mut_ptr(),
                                    output: std::ptr::null_mut(),
                                    output_gate: std::ptr::null(),
                                    lut: lut_ptr,
                                    softmax_scale: softmax_scale * ks,
                                    output_scale: vs,
                                    stride_q_row: q_dim as i64,
                                    stride_q_head: hd as i64,
                                    stride_k_block: stride_kv_block,
                                    stride_k_page: stride_kv_page,
                                    stride_k_head: stride_kv_head,
                                    stride_v_block: stride_kv_block,
                                    stride_v_page: stride_kv_page,
                                    stride_v_head: stride_kv_head,
                                    stride_indices_row: (sel_w + 1) as i64,
                                    stride_table_req: view.table_width as i64,
                                    stride_out_row: q_dim as i64,
                                    stride_out_head: hd as i64,
                                    stride_gate_row: 0,
                                    stride_gate_head: 0,
                                    rows: total_tokens as i32,
                                    num_blocks: self.num_kv_blocks as i32,
                                    num_requests: self.max_seq_slots as i32,
                                    sel_width: sel_w,
                                    page_size: QWEN38_PAGE_SIZE as i32,
                                    table_width: view.table_width as i32,
                                    kv_heads: kv_h as i32,
                                    heads: q_h as i32,
                                    num_splits: num_splits as i32,
                                    kv_format: kv_fmt,
                                    return_lse: 0,
                                };
                                self.aot.qsa_paged_wmma(&qsa_args, self.stream.raw())?;
                                let merge_args = Sm75QsaMergeSplitkArgs {
                                    partial_output: d_part_out.as_ptr() as *const f32,
                                    partial_lse: d_part_lse.as_ptr() as *const f32,
                                    output_gate: eff_gate,
                                    output: d_attn_out.as_mut_ptr(),
                                    out_lse: std::ptr::null_mut(),
                                    stride_out_row: q_dim as i64,
                                    stride_out_head: hd as i64,
                                    stride_gate_row: if w.is_gated_q { q_dim as i64 } else { 0 },
                                    stride_gate_head: hd as i64,
                                    rows: total_tokens as i32,
                                    heads: q_h as i32,
                                    num_splits: num_splits as i32,
                                    return_lse: 0,
                                };
                                self.aot.qsa_merge_splitk(&merge_args, self.stream.raw())?;
                            }
                        }
                        self.arena.restore(amark);
                    } else {
                        // Ultra-long context tiled WMMA FlashAttention (up to 262,144 tokens = 64 x 4096)
                        // supporting FP16, FP8, NVFP4 KV caches + exact FP32 sigmoid gate + Direct UVA DCP2/4!
                        let em = eager.expect("eager meta required for >4K tiled attention");
                        let amark = self.arena.checkpoint();
                        let eff_heads = if self.dcp > 1 { self.dcp * q_h } else { q_h };
                        let eff_q_dim = eff_heads * hd;
                        let num_kv_chunks =
                            (view.max_vis.max(1) as usize).div_ceil(Q38_TILED_KV_CHUNK).min(64);
                        let d_chunk_idx = self
                            .arena
                            .alloc_typed::<i32>(Q38_TILED_Q_CHUNK * (Q38_TILED_KV_CHUNK + 1))?;
                        let d_part_out = self.arena.alloc_typed::<f32>(
                            num_kv_chunks * Q38_TILED_Q_CHUNK * eff_q_dim,
                        )?;
                        let d_part_lse = self.arena.alloc_typed::<f32>(
                            num_kv_chunks * Q38_TILED_Q_CHUNK * eff_heads,
                        )?;
                        let d_dcp_q_tile = if self.dcp > 1 {
                            Some(self.arena.alloc(Q38_TILED_Q_CHUNK * eff_q_dim * 2)?)
                        } else {
                            None
                        };
                        let d_dcp_merged_out = if self.dcp > 1 {
                            Some(
                                self.arena
                                    .alloc_typed::<f32>(Q38_TILED_Q_CHUNK * eff_q_dim)?,
                            )
                        } else {
                            None
                        };
                        let d_dcp_merged_lse = if self.dcp > 1 {
                            Some(
                                self.arena
                                    .alloc_typed::<f32>(Q38_TILED_Q_CHUNK * eff_heads)?,
                            )
                        } else {
                            None
                        };
                        let mut h_idx_chunk =
                            vec![-1i32; Q38_TILED_Q_CHUNK * (Q38_TILED_KV_CHUNK + 1)];

                        let mut q_off = 0usize;
                        while q_off < total_tokens {
                            let q_ct = (total_tokens - q_off).min(Q38_TILED_Q_CHUNK);
                            let q_sub = (d_q_ptr as *const u8).add(q_off * q_dim * 2) as *const c_void;
                            let out_sub = (d_attn_out.as_mut_ptr() as *mut u8)
                                .add(q_off * q_dim * 2)
                                as *mut c_void;
                            let gate_sub = if w.is_gated_q {
                                (d_gate_ptr as *const u8).add(q_off * q_dim * 2) as *const c_void
                            } else if self.dcp > 1 {
                                std::ptr::null()
                            } else {
                                self.unit_gate_buf.as_ptr()
                            };
                            let t2r_sub = view.d_token_to_req.add(q_off);

                            let q_tile_ptr = if self.dcp > 1 {
                                let dcp_ws = self.dcp_ws.as_ref().unwrap();
                                let q_all_buf = d_dcp_q_tile.as_ref().unwrap();
                                self.aot.p2p_allgather_fp16(
                                    q_sub,
                                    q_all_buf.as_mut_ptr(),
                                    dcp_ws.peer_q_buf_ptrs.as_ptr() as *const u64,
                                    dcp_ws.peer_q_flag_ptrs.as_ptr() as *const u64,
                                    dcp_ws.q_staging.raw_mut_ptr(),
                                    dcp_ws.q_flags.raw_mut_ptr() as *mut u32,
                                    dcp_ws.q_epoch.raw_mut_ptr() as *mut u64,
                                    q_ct as i64,
                                    q_dim as i32,
                                    self.dcp as i32,
                                    self.dcp_rank as i32,
                                    self.stream.raw(),
                                )?;
                                q_all_buf.as_ptr()
                            } else {
                                q_sub
                            };

                            let mut max_vis_chunk = 1usize;
                            for r in 0..q_ct {
                                max_vis_chunk =
                                    max_vis_chunk.max(em.h_token_vis_lens[q_off + r].max(1) as usize);
                            }
                            let eff_chunks = max_vis_chunk.div_ceil(Q38_TILED_KV_CHUNK).min(64);

                            for c in 0..eff_chunks {
                                let kv_start = c * Q38_TILED_KV_CHUNK;
                                let kv_end = (kv_start + Q38_TILED_KV_CHUNK).min(max_vis_chunk);
                                let sel_w = (kv_end - kv_start).max(1);
                                let stride = sel_w + 1;
                                for r in 0..q_ct {
                                    let vis = em.h_token_vis_lens[q_off + r].max(0) as usize;
                                    let valid = vis.saturating_sub(kv_start).min(sel_w);
                                    let row_base = r * stride;
                                    for j in 0..valid {
                                        h_idx_chunk[row_base + j] = (kv_start + j) as i32;
                                    }
                                    for j in valid..sel_w {
                                        h_idx_chunk[row_base + j] = -1;
                                    }
                                    h_idx_chunk[row_base + sel_w] = valid as i32;
                                }
                                let upload_len = q_ct * stride;
                                self.runtime.memcpy_h2d_async(
                                    d_chunk_idx.as_mut_ptr(),
                                    bytemuck::cast_slice(&h_idx_chunk[..upload_len]),
                                    &self.stream,
                                )?;

                                let part_o_c = (d_part_out.as_mut_ptr() as *mut f32)
                                    .add(c * q_ct * eff_q_dim)
                                    as *mut c_void;
                                let part_l_c = (d_part_lse.as_mut_ptr() as *mut f32)
                                    .add(c * q_ct * eff_heads)
                                    as *mut c_void;
                                let qsa_args = Sm75QsaPagedArgs {
                                    q: q_tile_ptr,
                                    k_cache: kv_pool.k_cache.as_ptr(),
                                    v_cache: kv_pool.v_cache.as_ptr(),
                                    indices: d_chunk_idx.as_ptr() as *const i32,
                                    block_table: view.d_block_table,
                                    token_to_req: t2r_sub,
                                    partial_output: std::ptr::null_mut(),
                                    partial_lse: part_l_c,
                                    output: part_o_c,
                                    output_gate: std::ptr::null(),
                                    lut: lut_ptr,
                                    softmax_scale: softmax_scale * ks,
                                    output_scale: vs,
                                    stride_q_row: eff_q_dim as i64,
                                    stride_q_head: hd as i64,
                                    stride_k_block: stride_kv_block,
                                    stride_k_page: stride_kv_page,
                                    stride_k_head: stride_kv_head,
                                    stride_v_block: stride_kv_block,
                                    stride_v_page: stride_kv_page,
                                    stride_v_head: stride_kv_head,
                                    stride_indices_row: stride as i64,
                                    stride_table_req: view.table_width as i64,
                                    stride_out_row: eff_q_dim as i64,
                                    stride_out_head: hd as i64,
                                    stride_gate_row: 0,
                                    stride_gate_head: 0,
                                    rows: q_ct as i32,
                                    num_blocks: self.num_kv_blocks as i32,
                                    num_requests: self.max_seq_slots as i32,
                                    sel_width: sel_w as i32,
                                    page_size: QWEN38_PAGE_SIZE as i32,
                                    table_width: view.table_width as i32,
                                    kv_heads: kv_h as i32,
                                    heads: eff_heads as i32,
                                    num_splits: 1,
                                    kv_format: kv_fmt,
                                    return_lse: 1,
                                };
                                self.aot.qsa_paged_wmma(&qsa_args, self.stream.raw())?;
                            }

                            if self.dcp > 1 {
                                let dcp_ws = self.dcp_ws.as_ref().unwrap();
                                let merged_o = d_dcp_merged_out.as_ref().unwrap();
                                let merged_l = d_dcp_merged_lse.as_ref().unwrap();
                                let merge_args = Sm75QsaMergeSplitkArgs {
                                    partial_output: d_part_out.as_ptr() as *const f32,
                                    partial_lse: d_part_lse.as_ptr() as *const f32,
                                    output_gate: std::ptr::null(),
                                    output: merged_o.as_mut_ptr(),
                                    out_lse: merged_l.as_mut_ptr() as *mut f32,
                                    stride_out_row: eff_q_dim as i64,
                                    stride_out_head: hd as i64,
                                    stride_gate_row: 0,
                                    stride_gate_head: 0,
                                    rows: q_ct as i32,
                                    heads: eff_heads as i32,
                                    num_splits: eff_chunks as i32,
                                    return_lse: 1,
                                };
                                self.aot.qsa_merge_splitk(&merge_args, self.stream.raw())?;

                                let dcp_args = dcp_ws.build_lse_reduce_args(
                                    merged_o.as_ptr() as *const f32,
                                    merged_l.as_ptr() as *const f32,
                                    std::ptr::null_mut(),
                                    q_ct,
                                    eff_heads,
                                );
                                let gate_mode = if w.is_gated_q { 0i32 } else { -1i32 };
                                self.aot.dcp_direct_a2a_lse_reduce_gated_fp16(
                                    &dcp_args,
                                    gate_sub,
                                    out_sub,
                                    gate_mode,
                                    self.stream.raw(),
                                )?;
                            } else {
                                let merge_args = Sm75QsaMergeSplitkArgs {
                                    partial_output: d_part_out.as_ptr() as *const f32,
                                    partial_lse: d_part_lse.as_ptr() as *const f32,
                                    output_gate: gate_sub,
                                    output: out_sub,
                                    out_lse: std::ptr::null_mut(),
                                    stride_out_row: q_dim as i64,
                                    stride_out_head: hd as i64,
                                    stride_gate_row: if w.is_gated_q { q_dim as i64 } else { 0 },
                                    stride_gate_head: hd as i64,
                                    rows: q_ct as i32,
                                    heads: q_h as i32,
                                    num_splits: eff_chunks as i32,
                                    return_lse: 0,
                                };
                                self.aot.qsa_merge_splitk(&merge_args, self.stream.raw())?;
                            }
                            q_off += q_ct;
                        }
                        self.arena.restore(amark);
                    }

                    mark!("attention_remaining");
                    q38_dispatch_linear(
                        &self.runtime,
                        &self.aot,
                        cublas,
                        &self.stream,
                        &mut self.arena,
                        &self.int8_act_scratch,
                        self.num_sms,
                        self.decode_w8a8,
                        humming_locks,
                        total_tokens,
                        h,
                        q_dim,
                        d_attn_out.as_ptr(),
                        &w.o_proj,
                        d_local_out.as_mut_ptr(),
                    )?;
                    mark!("attention_output");
                }
            }
            self.arena.restore(mix_mark);

            // AllReduce + Residual Add + Post-Attention RMSNorm.
            self.tp_allreduce_add_rmsnorm(
                d_local_out.as_ptr(),
                d_residual.as_mut_ptr(),
                self.layers[layer_idx].post_attention_layernorm.as_ptr(),
                d_normed.as_mut_ptr(),
                total_tokens,
                h,
                view.in_cuda_graph,
                profiling,
            )?;

            mark!("tp_post_attention");
            // --- B. Dense SwiGLU MLP (NVFP4 on Qwen3.8-NVFP4, Humming INT8 / W8A16 on FP8) ---
            let mlp_mark = self.arena.checkpoint();
            let mlp = &self.layers[layer_idx].mlp;
            let inter = self.inter_local;
            let d_gate_up = self.arena.alloc(total_tokens * (2 * inter) * 2)?;
            q38_dispatch_linear(
                &self.runtime,
                &self.aot,
                cublas,
                &self.stream,
                &mut self.arena,
                &self.int8_act_scratch,
                self.num_sms,
                self.decode_w8a8,
                humming_locks,
                total_tokens,
                2 * inter,
                h,
                d_normed.as_ptr(),
                &mlp.gate_up_proj,
                d_gate_up.as_mut_ptr(),
            )?;

            let tc_min_m = transposed_tc_int8_min_m(self.decode_w8a8);
            let use_fused_int8_down = (total_tokens > 8
                || self.decode_w8a8
                || (total_tokens >= tc_min_m
                    && total_tokens <= 8
                    && self.aot.has_transposed_tc_gemm()))
                && (inter % INT8_GROUP_SIZE) == 0;
            if let (true, Some(down_flat)) = (use_fused_int8_down, mlp.down_proj.as_int8_flat()) {
                let chunk_m = q38_int8_chunk_rows(self.int8_act_scratch.cap_elems, inter);
                if chunk_m > 0 {
                    let q_ptr = self.int8_act_scratch.q_buf.raw_mut_ptr() as *mut i8;
                    let s_ptr = self.int8_act_scratch.s_buf.raw_mut_ptr() as *mut f32;
                    let mut m_off = 0usize;
                    while m_off < total_tokens {
                        let cm = (total_tokens - m_off).min(chunk_m);
                        let gu_c = (d_gate_up.as_ptr() as *const u8)
                            .add(m_off * (2 * inter) * 2)
                            as *const c_void;
                        let out_c = (d_local_out.as_mut_ptr() as *mut u8)
                            .add(m_off * h * 2)
                            as *mut c_void;
                        self.aot.silu_mul_to_int8_g128(
                            gu_c,
                            q_ptr,
                            s_ptr,
                            cm as i32,
                            inter as i32,
                            self.stream.raw(),
                        )?;
                        let mut dispatched_tc = false;
                        if cm >= tc_min_m
                            && cm <= 8
                            && self.aot.has_transposed_tc_gemm()
                            && (!down_flat.bs_is_humming_layout || (h % 64) == 0)
                        {
                            match self.aot.transposed_tc_gemm_int8_g128_m2_8(
                                q_ptr as *const i8,
                                s_ptr as *const f32,
                                down_flat.qweight_flat.as_ptr() as *const i8,
                                down_flat.w_scale.as_ptr() as *const f32,
                                out_c,
                                cm as i32,
                                h as i32,
                                inter as i32,
                                i32::from(down_flat.bs_is_humming_layout),
                                self.stream.raw(),
                            ) {
                                Ok(()) => dispatched_tc = true,
                                Err(Sm75Error::AotKernel {
                                    status: SM75_ERR_UNSUPPORTED,
                                    ..
                                }) => {}
                                Err(err) => return Err(err),
                            }
                        }
                        if !dispatched_tc {
                            dispatch_w8a8_int8_weight(
                                &self.aot,
                                &self.stream,
                                self.num_sms,
                                sk_locks_for_m(humming_locks, cm),
                                cm,
                                h,
                                inter,
                                q_ptr as *const i8,
                                s_ptr as *const f32,
                                down_flat,
                                out_c,
                            )?;
                        }
                        m_off += cm;
                    }
                } else {
                    let d_act_q = self.arena.alloc((total_tokens * inter).max(16))?;
                    let d_act_s = self
                        .arena
                        .alloc_typed::<f32>((total_tokens * (inter / INT8_GROUP_SIZE)).max(1))?;
                    self.aot.silu_mul_to_int8_g128(
                        d_gate_up.as_ptr(),
                        d_act_q.as_mut_ptr() as *mut i8,
                        d_act_s.as_mut_ptr() as *mut f32,
                        total_tokens as i32,
                        inter as i32,
                        self.stream.raw(),
                    )?;
                    let mut dispatched_tc = false;
                    if total_tokens >= tc_min_m
                        && total_tokens <= 8
                        && self.aot.has_transposed_tc_gemm()
                        && (!down_flat.bs_is_humming_layout || (h % 64) == 0)
                    {
                        match self.aot.transposed_tc_gemm_int8_g128_m2_8(
                            d_act_q.as_ptr() as *const i8,
                            d_act_s.as_ptr() as *const f32,
                            down_flat.qweight_flat.as_ptr() as *const i8,
                            down_flat.w_scale.as_ptr() as *const f32,
                            d_local_out.as_mut_ptr(),
                            total_tokens as i32,
                            h as i32,
                            inter as i32,
                            i32::from(down_flat.bs_is_humming_layout),
                            self.stream.raw(),
                        ) {
                            Ok(()) => dispatched_tc = true,
                            Err(Sm75Error::AotKernel {
                                status: SM75_ERR_UNSUPPORTED,
                                ..
                            }) => {}
                            Err(err) => return Err(err),
                        }
                    }
                    if !dispatched_tc {
                        dispatch_w8a8_int8_weight(
                            &self.aot,
                            &self.stream,
                            self.num_sms,
                            sk_locks_for_m(humming_locks, total_tokens),
                            total_tokens,
                            h,
                            inter,
                            d_act_q.as_ptr() as *const i8,
                            d_act_s.as_ptr() as *const f32,
                            down_flat,
                            d_local_out.as_mut_ptr(),
                        )?;
                    }
                }
            } else {
                let d_act = self.arena.alloc(total_tokens * inter * 2)?;
                self.aot.silu_and_mul_fp16(
                    d_gate_up.as_ptr(),
                    d_act.as_mut_ptr(),
                    total_tokens as i64,
                    inter as i32,
                    self.stream.raw(),
                )?;
                q38_dispatch_linear(
                    &self.runtime,
                    &self.aot,
                    cublas,
                    &self.stream,
                    &mut self.arena,
                    &self.int8_act_scratch,
                    self.num_sms,
                    self.decode_w8a8,
                    humming_locks,
                    total_tokens,
                    h,
                    inter,
                    d_act.as_ptr(),
                    &mlp.down_proj,
                    d_local_out.as_mut_ptr(),
                )?;
            }
            mark!("mlp");
            self.arena.restore(mlp_mark);

            // AllReduce + Residual Add + Next Layer Input RMSNorm (or Final RMSNorm on layer 63).
            let next_norm_ptr = if layer_idx + 1 < num_layers {
                self.layers[layer_idx + 1].input_layernorm.as_ptr()
            } else {
                self.final_norm.as_ptr()
            };
            self.tp_allreduce_add_rmsnorm(
                d_local_out.as_ptr(),
                d_residual.as_mut_ptr(),
                next_norm_ptr,
                d_normed.as_mut_ptr(),
                total_tokens,
                h,
                view.in_cuda_graph,
                profiling,
            )?;
            mark!("tp_post_mlp");
            normed_int8_ready = false;

            // Capture DSpark-7 5-layer auxiliary hidden states `[T, 5, H]` at [5, 19, 33, 47, 61].
            if !view.d_dspark_aux.is_null()
                && dspark_tap_idx < QWEN38_AUX_TARGET_LAYERS.len()
                && layer_idx == QWEN38_AUX_TARGET_LAYERS[dspark_tap_idx] as usize
            {
                self.aot.copy_strided_rows_fp16(
                    d_residual.as_ptr(),
                    view.d_dspark_aux,
                    total_tokens as i64,
                    h as i32,
                    (5 * h) as i32,
                    (dspark_tap_idx * h) as i32,
                    self.stream.raw(),
                )?;
                dspark_tap_idx += 1;
            }
        }

        if profiling {
            let phases = self.prefill_profile.as_ref().unwrap().finish()?;
            tracing::info!(
                total_tokens, num_seqs, max_vis = view.max_vis, dcp = self.dcp,
                phase_calls_ms = ?phases, "Qwen3.8 prefill CUDA profile"
            );
        }

        // Capture last-layer post-final-norm hidden `[T, H]` for MTP3/4.
        if !view.d_mtp_hidden.is_null() {
            self.runtime.memcpy_d2d_async(
                view.d_mtp_hidden,
                d_normed.as_ptr(),
                total_tokens * h * 2,
                &self.stream,
            )?;
        }

        // 2. Vocab-Parallel `lm_head` + GPU argmax / top-K / repetition penalty / optional LSE.
        if !view.compute_lm_head {
            return Ok(());
        }
        let lm_mark = self.arena.checkpoint();
        let (lm_in_ptr, lm_rows) = if view.lm_head_all_rows {
            (d_normed.as_ptr(), total_tokens)
        } else {
            let em = eager.expect("eager meta required for last-token lm_head gather");
            let d_last = self.arena.alloc(num_seqs * h * 2)?;
            for s in 0..num_seqs {
                let last_row = (em.h_cu_seqlens[s + 1] - 1).max(0) as usize;
                self.runtime.memcpy_d2d_async(
                    (d_last.as_mut_ptr() as *mut u8).add(s * h * 2) as *mut c_void,
                    (d_normed.as_ptr() as *const u8).add(last_row * h * 2) as *const c_void,
                    h * 2,
                    &self.stream,
                )?;
            }
            (d_last.as_ptr(), num_seqs)
        };

        let d_logits = self.arena.alloc(lm_rows * self.vocab_local * 2)?;
        q38_dispatch_linear(
            &self.runtime,
            &self.aot,
            cublas,
            &self.stream,
            &mut self.arena,
            &self.int8_act_scratch,
            self.num_sms,
            self.decode_w8a8,
            humming_locks,
            lm_rows,
            self.vocab_local,
            h,
            lm_in_ptr,
            &self.lm_head_tp,
            d_logits.as_mut_ptr(),
        )?;

        // Apply per-step GrammarMaskHook bitmask to local FP16 logits prior to argmax/top-K/LSE.
        if !view.in_cuda_graph {
            if let Some(ref hook) = self.grammar_mask_hook {
                if hook.has_any_mask() {
                    let row_bytes = self.vocab_local * 2;
                    let mut h_row = vec![0u16; self.vocab_local];
                    let mut synced = false;
                    for r in 0..lm_rows {
                        let s_idx = if view.lm_head_all_rows {
                            if let Some(em) = eager {
                                (0..num_seqs)
                                    .rev()
                                    .find(|&s| (em.h_cu_seqlens[s] as usize) <= r)
                                    .unwrap_or(0)
                            } else {
                                r.min(num_seqs.saturating_sub(1))
                            }
                        } else {
                            r.min(num_seqs.saturating_sub(1))
                        };
                        if hook.slot_mask(s_idx).is_some() {
                            if !synced {
                                self.stream.synchronize()?;
                                synced = true;
                            }
                            let row_dev = (d_logits.as_mut_ptr() as *mut u8).add(r * row_bytes);
                            self.runtime.memcpy_d2h_async(
                                bytemuck::cast_slice_mut(&mut h_row),
                                row_dev as *const c_void,
                                &self.stream,
                            )?;
                            self.stream.synchronize()?;
                            q38_apply_grammar_mask_f16_shard(
                                hook,
                                s_idx,
                                self.vocab_offset,
                                &mut h_row,
                            );
                            self.runtime.memcpy_h2d_async(
                                row_dev as *mut c_void,
                                bytemuck::cast_slice(&h_row),
                                &self.stream,
                            )?;
                        }
                    }
                }
            }
        }

        if !view.d_penalty_token_ids.is_null() && view.max_penalty_len > 0 {
            self.aot.apply_rep_penalty_and_sample_fp16(
                d_logits.as_mut_ptr(),
                view.d_penalty_token_ids,
                view.d_penalty_lens,
                view.d_rep_penalties,
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                view.d_out_ids,
                view.d_out_vals,
                view.d_out_topk_ids,
                view.d_out_topk_vals,
                lm_rows as i32,
                self.vocab_local as i32,
                self.vocab_offset as i32,
                view.max_penalty_len,
                if view.use_topk_extract {
                    view.extract_k as i32
                } else {
                    0
                },
                self.stream.raw(),
            )?;
        } else if view.use_topk_extract {
            self.aot.topk_vocab_fp16(
                d_logits.as_ptr(),
                view.d_out_topk_ids,
                view.d_out_topk_vals,
                lm_rows as i32,
                self.vocab_local as i32,
                self.vocab_offset as i32,
                view.extract_k as i32,
                self.stream.raw(),
            )?;
        } else {
            self.aot.argmax_with_val_fp16(
                d_logits.as_ptr(),
                view.d_out_ids,
                view.d_out_vals,
                lm_rows as i32,
                self.vocab_local as i32,
                self.vocab_offset as i32,
                self.stream.raw(),
            )?;
        }

        if view.compute_lse && !view.d_lse_max.is_null() && !view.d_lse_sum_exp.is_null() {
            self.aot.vocab_row_lse_fp16(
                d_logits.as_ptr(),
                view.d_lse_max,
                view.d_lse_sum_exp,
                lm_rows as i32,
                self.vocab_local as i32,
                self.stream.raw(),
            )?;
        }
        self.arena.restore(lm_mark);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn finalize_and_propose(
        &mut self,
        plan: &StepPlan,
        state_indices: &[usize],
        row_offsets: &[usize],
        start_positions: &[u32],
        lm_rows: usize,
        lm_head_all_rows: bool,
        use_topk_extract: bool,
        extract_k: usize,
        h_out_ids: &[i32],
        h_out_vals: &[f32],
        h_topk_ids: &[i32],
        h_topk_vals: &[f32],
        h_lse_max: &[f32],
        h_lse_sum: &[f32],
        d_dspark_aux: *const c_void,
        d_mtp_hidden: *const c_void,
    ) -> Result<ForwardOutput> {
        let num_seqs = plan.sequences.len();
        let any_logprobs = plan.sequences.iter().any(|s| s.sampling.logprobs);
        let global_log_z = if any_logprobs && !h_lse_max.is_empty() {
            self.tp_sync
                .reduce_vocab_lse_batch(self.rank as u32, h_lse_max, h_lse_sum)
        } else {
            Vec::new()
        };

        let (row_tokens, merged_topk_ids, merged_topk_vals) = if use_topk_extract {
            let local_u32: Vec<u32> = h_topk_ids.iter().map(|&id| id.max(0) as u32).collect();
            let (m_ids, m_vals) = self.tp_sync.merge_vocab_topk_batch(
                self.rank as u32,
                &local_u32,
                h_topk_vals,
                lm_rows,
                extract_k,
            );
            let mut toks = Vec::with_capacity(lm_rows);
            for r in 0..lm_rows {
                let s_idx = if lm_head_all_rows {
                    row_offsets
                        .iter()
                        .rposition(|&off| off <= r)
                        .unwrap_or(0)
                } else {
                    r.min(num_seqs - 1)
                };
                let sp = &plan.sequences[s_idx].sampling;
                let max_len = m_ids.len().min(m_vals.len());
                let base = r.saturating_mul(extract_k).min(max_len);
                let end = base.saturating_add(extract_k).min(max_len);
                let is_seq_greedy =
                    sp.temperature <= 1e-5 && (sp.repetition_penalty - 1.0).abs() <= 1e-5;
                if is_seq_greedy {
                    let tok = if let Some(ref hook) = self.grammar_mask_hook {
                        m_ids[base..end]
                            .iter()
                            .zip(&m_vals[base..end])
                            .find(|(&id, &v)| {
                                v > f32::NEG_INFINITY && hook.is_token_allowed(s_idx, id as usize)
                            })
                            .map(|(&id, _)| id)
                            .unwrap_or_else(|| {
                                let fallback = m_ids.get(base).copied().unwrap_or(0);
                                q38_enforce_grammar_token(
                                    hook,
                                    s_idx,
                                    fallback,
                                    self.vocab_size as u32,
                                )
                            })
                    } else {
                        m_ids.get(base).copied().unwrap_or(0)
                    };
                    toks.push(tok);
                } else {
                    let seed = sp.seed.unwrap_or(
                        plan.step_id ^ ((plan.sequences[s_idx].seq_id) << 16) ^ (r as u64),
                    );
                    let cands: Vec<(i32, f32)> = m_ids[base..end]
                        .iter()
                        .zip(&m_vals[base..end])
                        .map(|(&id, &v)| {
                            let eff_v = match self.grammar_mask_hook.as_ref() {
                                Some(hook) if !hook.is_token_allowed(s_idx, id as usize) => {
                                    f32::NEG_INFINITY
                                }
                                _ => v,
                            };
                            (id as i32, eff_v)
                        })
                        .collect();
                    let (tok, _) = sample_from_candidates(&cands, sp, seed);
                    toks.push(tok);
                }
            }
            (toks, m_ids, m_vals)
        } else {
            let local_u32: Vec<u32> = h_out_ids.iter().map(|&id| id.max(0) as u32).collect();
            let winners = self
                .tp_sync
                .reduce_vocab_argmax_batch(self.rank as u32, &local_u32, h_out_vals);
            (winners, Vec::new(), Vec::new())
        };

        let mut next_token_ids = Vec::with_capacity(num_seqs);
        let mut emitted_tokens = Vec::with_capacity(num_seqs);
        let mut accepted_drafts = Vec::with_capacity(num_seqs);
        let mut committed_slot_idx = Vec::with_capacity(num_seqs);
        let mut emitted_logprobs = Vec::with_capacity(num_seqs);
        let mut bonus_tokens = Vec::with_capacity(num_seqs);
        let mut next_positions = Vec::with_capacity(num_seqs);
        let mut committed_counts = Vec::with_capacity(num_seqs);

        for (s_idx, seq) in plan.sequences.iter().enumerate() {
            let slot = state_indices[s_idx];
            if seq.is_prefill && !seq.is_final_prefill_chunk {
                emitted_tokens.push(Vec::new());
                accepted_drafts.push(0);
                committed_slot_idx.push(0);
                emitted_logprobs.push(Vec::new());
                bonus_tokens.push(0);
                next_positions.push(seq.context_len);
                committed_counts.push(seq.token_ids.len());
                continue;
            }
            if !seq.is_prefill && !seq.draft_tokens.is_empty() && lm_head_all_rows {
                let r0 = row_offsets[s_idx];
                let r1 = (r0 + seq.token_ids.len()).min(row_tokens.len());
                let mut seq_preds = row_tokens[r0..r1].to_vec();
                if let (Some(ref hook), Some(first)) = (&self.grammar_mask_hook, seq_preds.first_mut()) {
                    *first = q38_enforce_grammar_token(hook, s_idx, *first, self.vocab_size as u32);
                }
                let (emitted, acc, bonus, commit_idx) =
                    q38_verify_draft_rows(&seq_preds, &seq.draft_tokens);
                for &t in &emitted {
                    self.seq_seen_tokens[slot].insert(t);
                }
                if seq.sampling.logprobs && use_topk_extract {
                    let mut lps = Vec::with_capacity(emitted.len());
                    for (j, &tok) in emitted.iter().enumerate() {
                        let r = r0 + j;
                        let base = r.saturating_mul(extract_k);
                        let end = (base + extract_k)
                            .min(merged_topk_ids.len())
                            .min(merged_topk_vals.len());
                        let (ids_s, vals_s) = if base < end {
                            (&merged_topk_ids[base..end], &merged_topk_vals[base..end])
                        } else {
                            (&[][..], &[][..])
                        };
                        let lz = global_log_z.get(r).copied().unwrap_or(f32::NAN);
                        lps.push(q38_build_token_logprob_entry(
                            tok,
                            ids_s,
                            vals_s,
                            lz,
                            seq.sampling.top_logprobs as usize,
                        ));
                    }
                    emitted_logprobs.push(lps);
                } else {
                    emitted_logprobs.push(Vec::new());
                }
                next_token_ids.push(bonus);
                emitted_tokens.push(emitted);
                accepted_drafts.push(acc as u8);
                committed_slot_idx.push(commit_idx as u8);
                bonus_tokens.push(bonus);
                next_positions.push(start_positions[s_idx] + (acc as u32) + 1);
                committed_counts.push(acc + 1);
            } else {
                let row = if lm_head_all_rows {
                    (row_offsets[s_idx] + seq.token_ids.len().saturating_sub(1))
                        .min(row_tokens.len().saturating_sub(1))
                } else {
                    s_idx.min(row_tokens.len().saturating_sub(1))
                };
                let mut tok = row_tokens[row];
                if let Some(ref hook) = self.grammar_mask_hook {
                    tok = q38_enforce_grammar_token(hook, s_idx, tok, self.vocab_size as u32);
                }
                self.seq_seen_tokens[slot].insert(tok);
                if seq.sampling.logprobs && use_topk_extract {
                    let base = row.saturating_mul(extract_k);
                    let end = (base + extract_k)
                        .min(merged_topk_ids.len())
                        .min(merged_topk_vals.len());
                    let (ids_s, vals_s) = if base < end {
                        (&merged_topk_ids[base..end], &merged_topk_vals[base..end])
                    } else {
                        (&[][..], &[][..])
                    };
                    let lz = global_log_z.get(row).copied().unwrap_or(f32::NAN);
                    emitted_logprobs.push(vec![q38_build_token_logprob_entry(
                        tok,
                        ids_s,
                        vals_s,
                        lz,
                        seq.sampling.top_logprobs as usize,
                    )]);
                } else {
                    emitted_logprobs.push(Vec::new());
                }
                next_token_ids.push(tok);
                emitted_tokens.push(vec![tok]);
                accepted_drafts.push(0);
                committed_slot_idx.push(0);
                bonus_tokens.push(tok);
                next_positions.push(seq.context_len);
                committed_counts.push(seq.token_ids.len());
            }
        }

        // Propose next step's speculative draft tokens (`DSpark-7` or `MTP3/4`) on GPU!
        // Reset StaticArena first so the drafter owns the full arena regardless of caller path.
        let mut next_drafts = if self.spec_drafter.is_active() {
            self.arena.reset();
            let cublas_arc = Arc::clone(&self.cublas);
            let cublas = cublas_arc
                .lock()
                .map_err(|_| Sm75Error::Internal("CublasHandle mutex poisoned".to_string()))?;
            let mut refs = SpecRuntimeRefs {
                config: &self.config,
                rank: self.rank as u32,
                world_size: self.tp as u32,
                device_id: self.device_id,
                runtime: &self.runtime,
                aot: &self.aot,
                cublas: &cublas,
                stream: &self.stream,
                p2p_buffers: self.p2p_buffers.as_ref(),
                nccl_comm: self.nccl_comm.as_ref(),
                tp_sync: &self.tp_sync,
                embed_tokens_tp: self.embed_tokens.as_ptr(),
                vocab_start: self.vocab_offset as u32,
                vocab_end: self.vocab_end as u32,
                lm_head_tp: self.lm_head_tp.raw_fp16_ptr(),
                lm_head_int8: self.lm_head_tp.as_shared_lm_head_int8(),
                vocab_size: self.vocab_size as u32,
                arena: &mut self.arena,
            };
            let slots_u32: Vec<u32> = state_indices.iter().map(|&s| s as u32).collect();
            let batch_tokens: Vec<u32> = plan
                .sequences
                .iter()
                .flat_map(|s| s.token_ids.iter().copied())
                .collect();
            // SAFETY: Rank-local buffers cover the scheduled rows and outlive stream execution.
            unsafe {
                self.spec_drafter.propose_after_step_with_tokens(
                    &mut refs,
                    &slots_u32,
                    &bonus_tokens,
                    &next_positions,
                    row_offsets,
                    &committed_counts,
                    d_dspark_aux,
                    d_mtp_hidden,
                    Some(&batch_tokens),
                )
            }?
        } else {
            vec![Vec::new(); num_seqs]
        };
        for (s_idx, seq) in plan.sequences.iter().enumerate() {
            if seq.is_prefill && !seq.is_final_prefill_chunk {
                if let Some(d) = next_drafts.get_mut(s_idx) {
                    d.clear();
                }
            }
        }

        Ok(ForwardOutput {
            next_token_ids,
            target_probs: Vec::new(),
            aux_hidden_layer_ids: if self.spec_drafter.needs_dspark_aux() {
                QWEN38_AUX_TARGET_LAYERS.to_vec()
            } else {
                Vec::new()
            },
            emitted_tokens,
            accepted_drafts,
            committed_slot_idx,
            next_drafts,
            emitted_logprobs,
        })
    }
}
