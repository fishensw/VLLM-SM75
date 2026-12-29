use super::*;

impl Qwen4FullGpuRunner {
    /// Execute the 40-layer Qwen4 forward pass + optional `final_hc_mixer`, `lm_head_tp`, and
    /// GPU argmax / top-K sampling.
    ///
    /// When `view.in_cuda_graph == true`: strictly 100% pure GPU kernels, ZERO `stream.synchronize()`,
    /// ZERO NCCL calls, ZERO pageable H2D/D2H, and ZERO dynamic host loops over slot permutations!
    pub(super) unsafe fn run_transformer_gpu(
        &mut self,
        cublas: &CublasHandle,
        view: &StepView,
        eager: Option<&EagerHostMeta<'_>>,
    ) -> Result<()> {
        self.run_transformer_gpu_stage(cublas, view, eager, TransformerStage::Full)
    }

    pub(super) unsafe fn run_transformer_gpu_stage(
        &mut self,
        cublas: &CublasHandle,
        view: &StepView,
        eager: Option<&EagerHostMeta<'_>>,
        stage: TransformerStage,
    ) -> Result<()> {
        let total_tokens = view.total_tokens;
        let num_seqs = view.num_seqs;
        let humming_locks = self.humming_locks.raw_mut_ptr() as *mut i32;
        let prof_on = !view.in_cuda_graph && self.profiler.is_some();
        let use_hc_sp = view.use_hc_sp && !view.in_cuda_graph && self.tp > 1;
        let t_pad = if use_hc_sp {
            total_tokens.div_ceil(self.tp) * self.tp
        } else {
            total_tokens
        };
        // Reserve <= `tp` tail rows on multi-GPU Prefill so Ping-Pong HC-SP microbatch B can
        // pad cleanly to a multiple of `tp` without overflowing `[0..total_tokens)` buffers.
        let t_alloc = if !view.in_cuda_graph && view.has_prefill && self.tp > 1 {
            t_pad.max(total_tokens.div_ceil(self.tp) * self.tp)
        } else {
            t_pad
        };
        let t_local = if use_hc_sp { t_pad / self.tp } else { total_tokens };
        let num_layers = self.layers.len();
        let has_ple = self.ple_weights.is_some() && self.ple_conv_state.is_some();
        let allow_prefill_fast =
            !view.in_cuda_graph && view.has_prefill && is_prefill_fast_token_count(total_tokens);
        let vision_batch_opt = if view.in_cuda_graph {
            None
        } else {
            eager.and_then(|em| em.plan.vision.as_ref())
        };
        let vision_scatter_ops: Vec<(usize, i32)> = if vision_batch_opt.is_some() {
            let em = eager.expect("eager host meta required for vision injection");
            qwen4_collect_vision_scatter_ops(em.plan, em.h_cu_seqlens, total_tokens)
        } else {
            Vec::new()
        };
        let has_vision_embeds = vision_batch_opt
            .is_some_and(|vb| !vb.patch_embeds_f16.is_empty())
            && !vision_scatter_ops.is_empty();

        // Contract C-106 / C-202: Plan 3-MB Coarse Async SP4-HC / 2-MB Full-Token AR Ping-Pong
        // UPFRONT BEFORE allocating `d_hc_streams` so Compact SP4 Arena (`T/4` local streams,
        // saving `144-240 MiB` at `T=12288`!) can reclaim temporary Layer-0 buffers before Layers 1..39!
        // When a C-202 2-MB Full AR backend (`DirectP2pButterfly`, `HierP2pHostPinned`, or
        // `HostPinnedAsyncCoarse`) is active and `SM75_PREFILL_HC_SP` is `auto`, select 2-MB Full AR;
        // explicit `SM75_PREFILL_HC_SP=1` still selects 3-MB SP4-HC.
        let requested_3mb_hc_sp = match env_prefill_hc_sp_mode() {
            PrefillHcSpMode::Enabled => true,
            PrefillHcSpMode::Disabled => false,
            PrefillHcSpMode::Auto => {
                self.c202_prefill_ar.is_none()
                    && resolve_prefill_hc_sp_enabled(self.switch_full_mesh)
            }
        } && total_tokens >= 1536
            && view.d_mtp_multi_hidden.is_null();
        // Avoid selecting a 3-MB split which cannot actually perform its
        // communication. Such a split otherwise defeats the ready 2-MB C-202 plan.
        let prefer_3mb_hc_sp = can_plan_hc_sp4(
            requested_3mb_hc_sp,
            self.host_pinned_ar.is_some(),
            self.prefill_p2p.as_ref().is_some_and(|p| p.push_sp4_ok),
        );
        let pingpong_plan = if !view.in_cuda_graph
            && view.has_prefill
            && !use_hc_sp
            && stage == TransformerStage::Full
            && total_tokens >= 1024
            && self.tp > 1
            && !has_vision_embeds
            && view.d_mrope_pos_3d.is_null()
            && !matches!(self.prefill_pingpong_mode, PrefillPingPongMode::Disabled)
        {
            eager.and_then(|em| {
                let candidate = plan_prefill_pingpong_split(
                    total_tokens,
                    num_seqs,
                    self.tp,
                    prefer_3mb_hc_sp,
                    em.h_cu_seqlens,
                    em.h_mid_ckpt_rel_offsets,
                    em.h_mid_ckpt_slots,
                )?;
                let max_mb_elems = candidate
                    .mbs
                    .iter()
                    .map(|m| m.tok_len * QWEN4_HIDDEN_SIZE)
                    .max()
                    .unwrap_or(total_tokens * QWEN4_HIDDEN_SIZE);
                let max_mb_t_pad = candidate
                    .mbs
                    .iter()
                    .map(|m| m.tok_len.div_ceil(self.tp) * self.tp)
                    .max()
                    .unwrap_or(total_tokens);
                let need_elems = max_mb_t_pad * QWEN4_HIDDEN_SIZE;
                let c202_fits = candidate.mbs.len() == 2
                    && self
                        .c202_prefill_ar
                        .as_ref()
                        .is_some_and(|ar| self.tp == ar.world_size() && ar.cap_elems() >= max_mb_elems);
                let hp_fits = self
                    .host_pinned_ar
                    .as_ref()
                    .is_some_and(|hp| hp.cap_elems() >= need_elems);
                let push_sp4_fits = prefer_3mb_hc_sp
                    && candidate.mbs.len() == 3
                    && self
                        .prefill_p2p
                        .as_ref()
                        .is_some_and(|p| p.push_sp4_ok && p.cap_elems >= need_elems);
                if c202_fits || hp_fits || push_sp4_fits {
                    Some(candidate)
                } else {
                    None
                }
            })
        } else {
            None
        };
        let pp_can_use_hc_sp = pingpong_plan.as_ref().is_some_and(|pp| {
            prefer_3mb_hc_sp
                && pp.mbs.len() == 3
                && pp.mbs[0].tok_len % self.tp == 0
                && pp.mbs[1].tok_len % self.tp == 0
                && (pp.mbs[0].tok_len
                    + pp.mbs[1].tok_len
                    + pp.mbs[2].tok_len.div_ceil(self.tp) * self.tp
                    <= t_alloc)
        });
        let use_compact_sp4 = pp_can_use_hc_sp
            && resolve_prefill_chunk_12k_enabled(&self.config.prefill_chunk_12k_mode, self.tp);

        let d_hc_streams_compact_opt = if use_compact_sp4 {
            let compact_toks = t_alloc / self.tp;
            Some((
                self.arena.alloc(compact_toks * QWEN4_HC_HIDDEN * 2)?,
                self.arena.alloc(compact_toks * QWEN4_HC_COUNT * 2)?,
            ))
        } else {
            None
        };
        let d_block_in = self.arena.alloc(t_alloc * QWEN4_HIDDEN_SIZE * 2)?;
        let d_local_attn_out = self.arena.alloc(t_alloc * QWEN4_HIDDEN_SIZE * 2)?;

        // When Compact SP4 is active, temporary Layer-0 full-token buffers (`d_hc_streams`,
        // `d_block_out`, `d_inj_logits`, `d_ple_prefetch_buf`) live inside `l0_compact_mark` and
        // are reclaimed IMMEDIATELY after Layer 1 PLE (`-240 MiB` at `T=12288`!).
        let l0_compact_mark = self.arena.checkpoint();
        let d_hc_streams = self.arena.alloc(t_alloc * QWEN4_HC_HIDDEN * 2)?;
        let d_block_out = self.arena.alloc(t_alloc * QWEN4_HIDDEN_SIZE * 2)?;
        let d_inj_logits = self.arena.alloc(t_alloc * QWEN4_HC_COUNT * 2)?;
        let d_local_mlp_out_owned = if use_compact_sp4 || pingpong_plan.is_some() {
            // In both Compact SP4 and 2-MB Full-Token AR Ping-Pong, each microbatch's Attn AR
            // is waited before its MoE writes `mlp_ptrs[m]` and its MLP AR is waited before
            // the next layer's Attn writes `attn_ptrs[m]` -> strictly disjoint lifetimes
            // (`-48 MiB` StaticArena under Chunk-12K, preserving `avail_plan` headroom!).
            None
        } else {
            Some(self.arena.alloc(t_alloc * QWEN4_HIDDEN_SIZE * 2)?)
        };
        let d_local_mlp_out = d_local_mlp_out_owned
            .as_ref()
            .map(|b| RawMutPtr(b.as_mut_ptr()))
            .unwrap_or_else(|| RawMutPtr(d_local_attn_out.as_mut_ptr()));
        let d_hc_rs_buf = if use_hc_sp {
            Some(self.arena.alloc(t_local * QWEN4_HIDDEN_SIZE * 2)?)
        } else {
            None
        };
        let d_hc_block_in_local = if use_hc_sp {
            Some(self.arena.alloc(t_local * QWEN4_HIDDEN_SIZE * 2)?)
        } else {
            None
        };

        if t_alloc > total_tokens {
            let tail = t_alloc - total_tokens;
            self.runtime.memset_zero_async(
                (d_hc_streams.as_mut_ptr() as *mut u8)
                    .add(total_tokens * QWEN4_HC_HIDDEN * 2) as *mut c_void,
                tail * QWEN4_HC_HIDDEN * 2,
                &self.stream,
            )?;
            self.runtime.memset_zero_async(
                (d_inj_logits.as_mut_ptr() as *mut u8)
                    .add(total_tokens * QWEN4_HC_COUNT * 2) as *mut c_void,
                tail * QWEN4_HC_COUNT * 2,
                &self.stream,
            )?;
            self.runtime.memset_zero_async(
                (d_local_attn_out.as_mut_ptr() as *mut u8)
                    .add(total_tokens * QWEN4_HIDDEN_SIZE * 2) as *mut c_void,
                tail * QWEN4_HIDDEN_SIZE * 2,
                &self.stream,
            )?;
            if d_local_mlp_out_owned.is_some() {
                self.runtime.memset_zero_async(
                    (d_local_mlp_out.as_mut_ptr() as *mut u8)
                        .add(total_tokens * QWEN4_HIDDEN_SIZE * 2) as *mut c_void,
                    tail * QWEN4_HIDDEN_SIZE * 2,
                    &self.stream,
                )?;
            }
        }

        // 1. Vocab-Parallel Embedding Lookup + 1x hidden AllReduce + optional 1..=128-image ViT
        //    embedding replacement (via bounds-checked `vision_scatter_ops`) + HC 4-stream expand.
        let mut pending_unreduced: Option<*const c_void> = None;
        if stage == TransformerStage::Layers1ToEnd {
            // Split-Verify L1..39 entry: restore Layer 0 handoff state from fixed `DecodeGraphIO` buffers!
            self.runtime.memcpy_d2d_async(
                d_hc_streams.as_mut_ptr(),
                self.graph_io.d_split_hc_streams.as_ptr(),
                total_tokens * QWEN4_HC_HIDDEN * 2,
                &self.stream,
            )?;
            self.runtime.memcpy_d2d_async(
                d_inj_logits.as_mut_ptr(),
                self.graph_io.d_split_inj_logits.as_ptr(),
                total_tokens * QWEN4_HC_COUNT * 2,
                &self.stream,
            )?;
            self.runtime.memcpy_d2d_async(
                d_local_mlp_out.as_mut_ptr(),
                self.graph_io.d_split_local_mlp_out.as_ptr(),
                total_tokens * QWEN4_HIDDEN_SIZE * 2,
                &self.stream,
            )?;
            pending_unreduced = Some(d_local_mlp_out.as_ptr());
        } else if self.tp <= 1 && !has_vision_embeds {
            let t_ep = prof_begin_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on)?;
            self.aot.vocab_parallel_embed_hc_fp16(
                self.embed_tokens.as_ptr(),
                view.d_token_ids,
                d_hc_streams.as_mut_ptr(),
                total_tokens as i64,
                QWEN4_HIDDEN_SIZE as i32,
                QWEN4_HC_COUNT as i32,
                0,
                self.vocab_size as i32,
                self.stream.raw(),
            )?;
            prof_end_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on, t_ep, PROF_EMBED_PLE)?;
        } else {
            let t_ep1 = prof_begin_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on)?;
            let embed_dst = if self.tp <= 1 {
                d_block_out.as_mut_ptr()
            } else {
                d_block_in.as_mut_ptr()
            };
            self.aot.vocab_parallel_embed_hc_fp16(
                self.embed_tokens.as_ptr(),
                view.d_token_ids,
                embed_dst,
                total_tokens as i64,
                QWEN4_HIDDEN_SIZE as i32,
                1,
                self.vocab_offset as i32,
                self.vocab_end as i32,
                self.stream.raw(),
            )?;
            prof_end_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on, t_ep1, PROF_EMBED_PLE)?;
            if self.tp > 1 {
                let t_ar = prof_begin_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on)?;
                self.tp_allreduce_fp16(
                    d_block_in.as_ptr(),
                    d_block_out.as_mut_ptr(),
                    total_tokens,
                    QWEN4_HIDDEN_SIZE,
                    view.in_cuda_graph,
                )?;
                prof_end_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on, t_ar, PROF_COMM_AR)?;
            }
            if has_vision_embeds {
                let vb = vision_batch_opt.unwrap();
                let total_vis_rows = vb.patch_embeds_f16.len() / QWEN4_HIDDEN_SIZE;
                let valid_end = vision_scatter_ops.partition_point(|&(vr, _)| vr < total_vis_rows);
                let ops = &vision_scatter_ops[..valid_end];
                if !ops.is_empty() {
                    // Contract C-203: Bounded `<= 32 MiB` H2D scatter (`<= 4096` visual tokens =
                    // `16 MiB` staging slice in `self.arena`) indexing `patch_embeds_f16` by
                    // original `vis_row` so filtered positions never shift subsequent rows!
                    let vis_mark = self.arena.checkpoint();
                    let row_bytes = QWEN4_HIDDEN_SIZE * 2;
                    let max_fit_rows = self
                        .arena
                        .remaining_bytes()
                        .saturating_sub(1024 * 1024)
                        / row_bytes;
                    let stage_cap = ops.len().min(
                        VISION_SCATTER_MAX_TOKENS_PER_CHUNK.min(max_fit_rows.max(1)),
                    );
                    let d_vis_emb = self.arena.alloc(stage_cap * row_bytes)?;
                    let mut op_idx = 0usize;
                    while op_idx < ops.len() {
                        let vr0 = ops[op_idx].0;
                        let mut cur_rows = 1usize;
                        while op_idx + cur_rows < ops.len()
                            && cur_rows < stage_cap
                            && ops[op_idx + cur_rows].0 == vr0 + cur_rows
                        {
                            cur_rows += 1;
                        }
                        let emb_start = vr0 * QWEN4_HIDDEN_SIZE;
                        let emb_end = (vr0 + cur_rows) * QWEN4_HIDDEN_SIZE;
                        self.runtime.memcpy_h2d_async(
                            d_vis_emb.as_mut_ptr(),
                            bytemuck::cast_slice(&vb.patch_embeds_f16[emb_start..emb_end]),
                            &self.stream,
                        )?;
                        // Coalesce contiguous destination spans within this consecutive `vis_row` run.
                        let mut local_idx = 0usize;
                        while local_idx < cur_rows {
                            let start_dst = ops[op_idx + local_idx].1 as usize;
                            let mut span = 1usize;
                            while local_idx + span < cur_rows
                                && ops[op_idx + local_idx + span].1 as usize == start_dst + span
                            {
                                span += 1;
                            }
                            let src_ptr = (d_vis_emb.as_ptr() as *const u8)
                                .add(local_idx * row_bytes)
                                as *const c_void;
                            let dst_ptr = (d_block_out.as_mut_ptr() as *mut u8)
                                .add(start_dst * row_bytes)
                                as *mut c_void;
                            self.runtime.memcpy_d2d_async(
                                dst_ptr,
                                src_ptr,
                                span * row_bytes,
                                &self.stream,
                            )?;
                            local_idx += span;
                        }
                        op_idx += cur_rows;
                    }
                    self.arena.restore(vis_mark);
                }
            }
            let t_ep2 = prof_begin_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on)?;
            self.aot.hc_expand_streams_fp16(
                d_block_out.as_ptr(),
                d_hc_streams.as_mut_ptr(),
                total_tokens as i64,
                QWEN4_HIDDEN_SIZE as i32,
                QWEN4_HC_COUNT as i32,
                self.stream.raw(),
            )?;
            prof_end_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on, t_ep2, PROF_EMBED_PLE)?;
        }

        let d_hc_local_ptr = (d_hc_streams.as_mut_ptr() as *mut u8)
            .add(self.rank * t_local * QWEN4_HC_HIDDEN * 2) as *mut c_void;
        let d_inj_local_ptr = (d_inj_logits.as_mut_ptr() as *mut u8)
            .add(self.rank * t_local * QWEN4_HC_COUNT * 2) as *mut c_void;

        let use_prefill_2stream_hc =
            allow_prefill_fast && total_tokens >= 64 && self.tp > 1 && self.prefill_p2p.is_some();
        // P0-5: Async Layer-1 PLE H2D overlap on `copy_stream` (skip when arena headroom is tight
        // during Layer 0 so Layer 0 HC-IMMA + GDN/MoE ALWAYS keep >= 240 MiB free!).
        let ple_prefetch_bytes = total_tokens * QWEN4_HIDDEN_SIZE * 2;
        let use_async_ple_prefetch = !view.in_cuda_graph
            && view.has_prefill
            && view.d_ple_emb.is_null()
            && has_ple
            && self.ple_table.is_some()
            && stage == TransformerStage::Full
            && eager.is_some()
            && num_layers > QWEN4_PLE_LAYER_IDX
            && self.arena.remaining_bytes() >= 240 * 1024 * 1024 + ple_prefetch_bytes;
        let d_ple_prefetch_buf = if use_async_ple_prefetch {
            Some(self.arena.alloc(ple_prefetch_bytes)?)
        } else {
            None
        };
        let mut ple_prefetched_ok = false;

        let dump_on = self.dump_layer_stats
            && !view.in_cuda_graph
            && self.rank == 0
            && total_tokens > 0
            && total_tokens <= 128;
        if dump_on {
            tracing::info!(
                total_tokens, num_seqs, max_vis = view.max_vis,
                has_prefill = view.has_prefill, allow_prefill_fast, use_hc_sp,
                per_token_p2p_eligible = self.can_use_p2p(total_tokens, QWEN4_HIDDEN_SIZE),
                dense = ?self.config.dense_quant, decode_w8a8 = self.decode_w8a8,
                deterministic_moe = env_deterministic_moe_enabled(),
                seq_ends = ?eager.map(|meta| meta.h_seq_max_vis),
                packed_offsets = ?eager.map(|meta| meta.h_cu_seqlens),
                "[layer-stats] Qwen4 eager batch"
            );
        }
        let dump_last_tok = total_tokens.saturating_sub(1);
        let layer_range = match stage {
            TransformerStage::Full => 0..num_layers,
            TransformerStage::EmbedAndLayer0 => 0..num_layers.min(1),
            TransformerStage::Layers1ToEnd => num_layers.min(1)..num_layers,
        };

        let mut pingpong_final_hc_done = false;
        if let Some(pp) = pingpong_plan {
            let n_mb = pp.mbs.len();
            debug_assert!(n_mb == 2 || n_mb == 3);
            let hp_ar_opt = self.host_pinned_ar.as_ref().map(Arc::clone);
            let em = eager.expect("eager host meta required for ping-pong prefill");

            let mb_tok_start: Vec<usize> = pp.mbs.iter().map(|m| m.tok_start).collect();
            let mb_tok_len: Vec<usize> = pp.mbs.iter().map(|m| m.tok_len).collect();
            let mb_elems: Vec<usize> = mb_tok_len.iter().map(|&t| t * QWEN4_HIDDEN_SIZE).collect();

            let mb_t_pad: Vec<usize> = mb_tok_len
                .iter()
                .map(|&t| t.div_ceil(self.tp) * self.tp)
                .collect();
            let mb_t_loc: Vec<usize> = mb_t_pad.iter().map(|&tp_len| tp_len / self.tp).collect();
            let mb_shard_elems: Vec<usize> = mb_t_loc
                .iter()
                .map(|&tl| tl * QWEN4_HIDDEN_SIZE)
                .collect();

            let use_pp_hc_sp = pp_can_use_hc_sp;
            let use_pp_push_sp4 = use_pp_hc_sp
                && self.prefill_p2p.as_ref().is_some_and(|p| {
                    p.push_sp4_ok
                        && p.cap_elems
                            >= mb_shard_elems.iter().copied().max().unwrap_or(0) * self.tp
                });

            if use_pp_hc_sp && env_sp4_trace_enabled() {
                tracing::info!(rank = self.rank, total_tokens, ?mb_tok_len,
                    ?mb_shard_elems, use_compact_sp4, use_pp_push_sp4, "SP4 prefill plan");
            }
            if let Some(prof) = &mut self.profiler {
                prof.dispatch.microbatch_tokens.clone_from(&mb_tok_len);
                prof.dispatch.hc_sp = use_pp_hc_sp;
                prof.dispatch.compact_sp4 = use_compact_sp4;
                prof.dispatch.push_sp4 = use_pp_push_sp4;
            }
            let mut hc_ptrs = Vec::with_capacity(n_mb);
            let mut hc_loc_ptrs = Vec::with_capacity(n_mb);
            let mut inj_ptrs = Vec::with_capacity(n_mb);
            let mut inj_loc_ptrs = Vec::with_capacity(n_mb);
            let mut bin_ptrs = Vec::with_capacity(n_mb);
            let mut bout_ptrs = Vec::with_capacity(n_mb);
            let mut attn_ptrs = Vec::with_capacity(n_mb);
            let mut mlp_ptrs = Vec::with_capacity(n_mb);
            let mut compact_tok_off = 0usize;
            for m in 0..n_mb {
                let ts = mb_tok_start[m];
                let tl = mb_t_loc[m];
                let hc_m = (d_hc_streams.as_mut_ptr() as *mut u8)
                    .add(ts * QWEN4_HC_HIDDEN * 2) as *mut c_void;
                let inj_m = (d_inj_logits.as_mut_ptr() as *mut u8)
                    .add(ts * QWEN4_HC_COUNT * 2) as *mut c_void;
                hc_ptrs.push(hc_m);
                inj_ptrs.push(inj_m);
                if let Some((ref hc_cmp, ref inj_cmp)) = d_hc_streams_compact_opt {
                    hc_loc_ptrs.push(
                        (hc_cmp.as_mut_ptr() as *mut u8)
                            .add(compact_tok_off * QWEN4_HC_HIDDEN * 2)
                            as *mut c_void,
                    );
                    inj_loc_ptrs.push(
                        (inj_cmp.as_mut_ptr() as *mut u8)
                            .add(compact_tok_off * QWEN4_HC_COUNT * 2)
                            as *mut c_void,
                    );
                    compact_tok_off += tl;
                } else {
                    hc_loc_ptrs.push(
                        (hc_m as *mut u8).add(self.rank * tl * QWEN4_HC_HIDDEN * 2) as *mut c_void,
                    );
                    inj_loc_ptrs.push(
                        (inj_m as *mut u8).add(self.rank * tl * QWEN4_HC_COUNT * 2) as *mut c_void,
                    );
                }
                bin_ptrs.push(
                    (d_block_in.as_mut_ptr() as *mut u8).add(ts * QWEN4_HIDDEN_SIZE * 2)
                        as *mut c_void,
                );
                bout_ptrs.push(
                    (d_block_out.as_mut_ptr() as *mut u8).add(ts * QWEN4_HIDDEN_SIZE * 2)
                        as *mut c_void,
                );
                attn_ptrs.push(
                    (d_local_attn_out.as_mut_ptr() as *mut u8).add(ts * QWEN4_HIDDEN_SIZE * 2)
                        as *mut c_void,
                );
                mlp_ptrs.push(
                    (d_local_mlp_out.as_mut_ptr() as *mut u8).add(ts * QWEN4_HIDDEN_SIZE * 2)
                        as *mut c_void,
                );
            }

            let pp_meta_mark = self.arena.checkpoint();

            let mut h_cu_vecs: Vec<Vec<i32>> = Vec::with_capacity(n_mb);
            let mut h_prev_vecs: Vec<Vec<i32>> = Vec::with_capacity(n_mb);
            let mut h_mv_vecs: Vec<Vec<i32>> = Vec::with_capacity(n_mb);
            let mut mb_views: Vec<StepView> = Vec::with_capacity(n_mb);

            // Unified microbatch host + device view construction covering single-seq, multi-seq
            // sequence-split, AND Contract C-106 arbitrary 64-aligned token-boundary multi-seq splits!
            for m in 0..n_mb {
                let spec = &pp.mbs[m];
                let ts = spec.tok_start;
                let tl = spec.tok_len;
                let sa = spec.seq_start;
                let h_cu_m = spec.local_cu_seqlens.clone();
                let h_prev_m: Vec<i32> = (0..spec.seq_count)
                    .map(|i| {
                        if spec.seq_is_continuation.get(i).copied().unwrap_or(false) {
                            0i32
                        } else {
                            em.h_prev_accepted_slots[sa + i]
                        }
                    })
                    .collect();
                let h_mv_m: Vec<i32> = (0..spec.seq_count)
                    .map(|i| {
                        let loc_end = h_cu_m[i + 1] as usize;
                        em.h_token_vis_lens[ts + loc_end.saturating_sub(1)]
                    })
                    .collect();
                let max_st = h_cu_m
                    .windows(2)
                    .map(|w| (w[1] - w[0]).max(0) as usize)
                    .max()
                    .unwrap_or(1);
                let mv_m = h_mv_m.iter().copied().max().unwrap_or(1);
                let d_dflash_aux_m = if view.d_dflash_aux.is_null() {
                    std::ptr::null_mut()
                } else {
                    (view.d_dflash_aux as *mut u8).add(ts * 5 * QWEN4_HIDDEN_SIZE * 2)
                        as *mut c_void
                };
                mb_views.push(StepView {
                    total_tokens: tl,
                    num_seqs: spec.seq_count,
                    max_seq_tokens: max_st,
                    max_vis: mv_m,
                    uniform_seq_len: spec.seq_count == 1,
                    is_all_single_token: false,
                    use_hc_sp: false,
                    d_token_ids: view.d_token_ids.add(ts),
                    d_positions: view.d_positions.add(ts),
                    d_positions_i64: view.d_positions_i64.add(ts),
                    d_rope_positions: view.d_rope_positions.add(ts),
                    d_rope_positions_i64: if view.d_rope_positions_i64.is_null() {
                        std::ptr::null()
                    } else {
                        view.d_rope_positions_i64.add(ts)
                    },
                    d_slot_mapping: view.d_slot_mapping.add(ts),
                    d_dcp_slot_mapping: view.d_dcp_slot_mapping.add(ts),
                    d_cu_seqlens: view.d_cu_seqlens,
                    d_state_indices: view.d_state_indices.add(sa),
                    d_prev_accepted_slots: view.d_prev_accepted_slots.add(sa),
                    d_token_to_req: view.d_token_to_req.add(ts),
                    d_token_vis_lens: view.d_token_vis_lens.add(ts),
                    d_visible_blocks: view.d_visible_blocks.add(ts),
                    d_dflash_aux: d_dflash_aux_m,
                    ..*view
                });
                h_cu_vecs.push(h_cu_m);
                h_prev_vecs.push(h_prev_m);
                h_mv_vecs.push(h_mv_m);
            }
            let upload_mb_view_dev_ptrs = |arena: &mut StaticArena,
                                           runtime: &Arc<CudaRuntime>,
                                           stream: &CudaStream,
                                           views: &mut [StepView]|
             -> Result<()> {
                for m in 0..n_mb {
                    let spec = &pp.mbs[m];
                    views[m].d_cu_seqlens = if pp.is_seq_split && m == 0 {
                        view.d_cu_seqlens
                    } else {
                        let b = arena.alloc_typed::<i32>(h_cu_vecs[m].len())?;
                        runtime.memcpy_h2d_async(
                            b.as_mut_ptr(),
                            bytemuck::cast_slice(&h_cu_vecs[m]),
                            stream,
                        )?;
                        b.as_ptr() as *const i32
                    };
                    let any_cont = spec.seq_is_continuation.iter().any(|&c| c);
                    views[m].d_prev_accepted_slots = if !any_cont {
                        view.d_prev_accepted_slots.add(spec.seq_start)
                    } else {
                        let b = arena.alloc_typed::<i32>(h_prev_vecs[m].len())?;
                        runtime.memcpy_h2d_async(
                            b.as_mut_ptr(),
                            bytemuck::cast_slice(&h_prev_vecs[m]),
                            stream,
                        )?;
                        b.as_ptr() as *const i32
                    };
                }
                Ok(())
            };
            upload_mb_view_dev_ptrs(&mut self.arena, &self.runtime, &self.stream, &mut mb_views)?;

            let mb_ems: Vec<EagerHostMeta<'_>> = (0..n_mb)
                .map(|m| {
                    let spec = &pp.mbs[m];
                    EagerHostMeta {
                        plan: em.plan,
                        seq_offset: spec.seq_start,
                        h_cu_seqlens: &h_cu_vecs[m],
                        h_state_indices: &em.h_state_indices
                            [spec.seq_start..spec.seq_start + spec.seq_count],
                        h_prev_accepted_slots: &h_prev_vecs[m],
                        h_seq_max_vis: &h_mv_vecs[m],
                        h_token_vis_lens: &em.h_token_vis_lens
                            [spec.tok_start..spec.tok_start + spec.tok_len],
                        h_mid_ckpt_rel_offsets: &spec.mid_ckpt_rel,
                        h_mid_ckpt_slots: &spec.mid_ckpt_slot,
                    }
                })
                .collect();

            // Contract C-402: Restrict local FP16 QSA prefill strictly to pure-dense
            // `max_vis <= 2051` (`seq_start == 0 && seq_end <= 2051`). Cross-microbatch
            // `QsaLocalKvShare` continuations previously kept `use_local_fp16_qsa_prefill = true`
            // up to `6144`, blocking Direct BQ=4 FP8 and trapping 4K MB1 (`2048..4096`) in slow
            // legacy `qsa_union_page_verify_m2_8(FP16)`!
            let qsa_single_seq_start_zero = false;

            // Launch Layer-1 PLE async prefetch immediately so H2D overlaps with ALL of Layer 0!
            if use_async_ple_prefetch {
                if let Some(ref d_ple_dst) = d_ple_prefetch_buf {
                    ple_prefetched_ok = self.prefetch_layer1_ple_async(
                        eager,
                        total_tokens,
                        d_ple_dst.as_mut_ptr(),
                    )?;
                }
            }

            let need_final_hc = view.compute_lm_head || !view.d_mtp_multi_hidden.is_null();

            if use_pp_hc_sp {
                // =========================================================================
                // Contract C-106: 3-Microbatch Coarse Async SP4-HC Ring + Compact SP4 Arena
                // - Layer 0 + Layer 1 PLE run inside temporary `l0_compact_mark`, then copy
                //   this rank's `T/4` shard into `d_hc_streams_compact` and restore `l0_compact_mark`
                //   (reclaiming `144-240 MiB` before Layers 1..39 -> enables Chunk-12288 in <=512 MiB!).
                // - Layers 1..39 + Final use non-blocking `submit_reduce_scatter_coarse` /
                //   `submit_allgather_coarse` / `wait_coarse_ticket` (4-slot ring, 1 barrier +
                //   1 H2D, zero host stall!) OR BAR1-canary `p2p_push_*4_fp16` on switch-mesh!
                // =========================================================================
                let start_layer = if has_ple && num_layers > QWEN4_PLE_LAYER_IDX {
                    let l0_qsa_mark = self.arena.checkpoint();
                    let l0_qsa_kv = if qsa_single_seq_start_zero
                        && matches!(self.layers[0].attn, AttentionBlockWeights::Qsa { .. })
                    {
                        let kv_pad_toks =
                            total_tokens.div_ceil(QWEN4_QSA_PAGE_SIZE) * QWEN4_QSA_PAGE_SIZE;
                        let kv_bytes = kv_pad_toks * self.qsa_kv_heads * 256 * 2;
                        let d_k_full = self.arena.alloc(kv_bytes)?;
                        let d_v_full = self.arena.alloc(kv_bytes)?;
                        Some((d_k_full.as_mut_ptr(), d_v_full.as_mut_ptr()))
                    } else {
                        None
                    };

                    if let Some(ref hp_ar) = hp_ar_opt {
                        let mut l0_ep_a = [0u64; 3];
                        for m in 0..2 {
                            self.run_hc_block_fused(
                                cublas,
                                HcTarget::Attn(0),
                                hc_ptrs[m],
                                None,
                                None,
                                inj_ptrs[m],
                                bin_ptrs[m],
                                bout_ptrs[m],
                                mb_tok_len[m],
                                false,
                            )?;
                            let sh = l0_qsa_kv.map(|(kf, vf)| QsaLocalKvShare {
                                k_full: kf,
                                v_full: vf,
                                tok_offset: mb_tok_start[m],
                                total_kv_tokens: mb_tok_start[m] + mb_tok_len[m],
                            });
                            self.run_layer_seq_mixer(
                                cublas,
                                0,
                                &mb_views[m],
                                Some(&mb_ems[m]),
                                bin_ptrs[m] as *const c_void,
                                attn_ptrs[m],
                                sh,
                            )?;
                            l0_ep_a[m] = hp_ar.begin_d2h(
                                self.rank,
                                attn_ptrs[m] as *const c_void,
                                mb_elems[m],
                                &self.stream,
                            )?;
                        }
                        let t_a0 =
                            prof_begin_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on)?;
                        hp_ar.finish_reduce_and_h2d(
                            self.rank,
                            bout_ptrs[0],
                            mb_elems[0],
                            l0_ep_a[0],
                            &self.stream,
                        )?;
                        prof_end_opt(
                            &mut self.profiler,
                            &self.runtime,
                            &self.stream,
                            prof_on,
                            t_a0,
                            PROF_COMM_AR,
                        )?;
                        self.run_hc_block_fused(
                            cublas,
                            HcTarget::Attn(0),
                            hc_ptrs[2],
                            None,
                            None,
                            inj_ptrs[2],
                            bin_ptrs[2],
                            bout_ptrs[2],
                            mb_tok_len[2],
                            false,
                        )?;
                        let sh2 = l0_qsa_kv.map(|(kf, vf)| QsaLocalKvShare {
                            k_full: kf,
                            v_full: vf,
                            tok_offset: mb_tok_start[2],
                            total_kv_tokens: mb_tok_start[2] + mb_tok_len[2],
                        });
                        self.run_layer_seq_mixer(
                            cublas,
                            0,
                            &mb_views[2],
                            Some(&mb_ems[2]),
                            bin_ptrs[2] as *const c_void,
                            attn_ptrs[2],
                            sh2,
                        )?;
                        self.arena.restore(l0_qsa_mark);
                        l0_ep_a[2] = hp_ar.begin_d2h(
                            self.rank,
                            attn_ptrs[2] as *const c_void,
                            mb_elems[2],
                            &self.stream,
                        )?;

                        let mut l0_ep_m = [0u64; 3];
                        self.run_hc_block_fused(
                            cublas,
                            HcTarget::Mlp(0),
                            hc_ptrs[0],
                            None,
                            Some(bout_ptrs[0] as *const c_void),
                            inj_ptrs[0],
                            bin_ptrs[0],
                            bout_ptrs[0],
                            mb_tok_len[0],
                            false,
                        )?;
                        self.run_layer_moe(
                            cublas,
                            0,
                            &mb_views[0],
                            bin_ptrs[0] as *const c_void,
                            mlp_ptrs[0],
                        )?;
                        let t_a1 =
                            prof_begin_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on)?;
                        hp_ar.finish_reduce_and_h2d(
                            self.rank,
                            bout_ptrs[1],
                            mb_elems[1],
                            l0_ep_a[1],
                            &self.stream,
                        )?;
                        prof_end_opt(
                            &mut self.profiler,
                            &self.runtime,
                            &self.stream,
                            prof_on,
                            t_a1,
                            PROF_COMM_AR,
                        )?;
                        l0_ep_m[0] = hp_ar.begin_d2h(
                            self.rank,
                            mlp_ptrs[0] as *const c_void,
                            mb_elems[0],
                            &self.stream,
                        )?;

                        self.run_hc_block_fused(
                            cublas,
                            HcTarget::Mlp(0),
                            hc_ptrs[1],
                            None,
                            Some(bout_ptrs[1] as *const c_void),
                            inj_ptrs[1],
                            bin_ptrs[1],
                            bout_ptrs[1],
                            mb_tok_len[1],
                            false,
                        )?;
                        self.run_layer_moe(
                            cublas,
                            0,
                            &mb_views[1],
                            bin_ptrs[1] as *const c_void,
                            mlp_ptrs[1],
                        )?;
                        let t_a2 =
                            prof_begin_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on)?;
                        hp_ar.finish_reduce_and_h2d(
                            self.rank,
                            bout_ptrs[2],
                            mb_elems[2],
                            l0_ep_a[2],
                            &self.stream,
                        )?;
                        prof_end_opt(
                            &mut self.profiler,
                            &self.runtime,
                            &self.stream,
                            prof_on,
                            t_a2,
                            PROF_COMM_AR,
                        )?;
                        l0_ep_m[1] = hp_ar.begin_d2h(
                            self.rank,
                            mlp_ptrs[1] as *const c_void,
                            mb_elems[1],
                            &self.stream,
                        )?;

                        self.run_hc_block_fused(
                            cublas,
                            HcTarget::Mlp(0),
                            hc_ptrs[2],
                            None,
                            Some(bout_ptrs[2] as *const c_void),
                            inj_ptrs[2],
                            bin_ptrs[2],
                            bout_ptrs[2],
                            mb_tok_len[2],
                            false,
                        )?;
                        self.run_layer_moe(
                            cublas,
                            0,
                            &mb_views[2],
                            bin_ptrs[2] as *const c_void,
                            mlp_ptrs[2],
                        )?;
                        let t_m0 =
                            prof_begin_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on)?;
                        hp_ar.finish_reduce_and_h2d(
                            self.rank,
                            bout_ptrs[0],
                            mb_elems[0],
                            l0_ep_m[0],
                            &self.stream,
                        )?;
                        prof_end_opt(
                            &mut self.profiler,
                            &self.runtime,
                            &self.stream,
                            prof_on,
                            t_m0,
                            PROF_COMM_AR,
                        )?;
                        l0_ep_m[2] = hp_ar.begin_d2h(
                            self.rank,
                            mlp_ptrs[2] as *const c_void,
                            mb_elems[2],
                            &self.stream,
                        )?;
                        let t_hc0 =
                            prof_begin_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on)?;
                        self.aot.hc_combine_norm_fp16(
                            hc_ptrs[0] as *const c_void,
                            bout_ptrs[0] as *const c_void,
                            inj_ptrs[0] as *const c_void,
                            std::ptr::null(),
                            hc_ptrs[0],
                            std::ptr::null_mut(),
                            mb_tok_len[0] as i64,
                            QWEN4_HIDDEN_SIZE as i32,
                            QWEN4_HC_COUNT as i32,
                            QWEN4_RMS_EPS,
                            self.stream.raw(),
                        )?;
                        prof_end_opt(
                            &mut self.profiler,
                            &self.runtime,
                            &self.stream,
                            prof_on,
                            t_hc0,
                            PROF_HC,
                        )?;
                        for m in 1..3 {
                            let t_mm = prof_begin_opt(
                                &mut self.profiler,
                                &self.runtime,
                                &self.stream,
                                prof_on,
                            )?;
                            hp_ar.finish_reduce_and_h2d(
                                self.rank,
                                bout_ptrs[m],
                                mb_elems[m],
                                l0_ep_m[m],
                                &self.stream,
                            )?;
                            prof_end_opt(
                                &mut self.profiler,
                                &self.runtime,
                                &self.stream,
                                prof_on,
                                t_mm,
                                PROF_COMM_AR,
                            )?;
                            let t_hcm = prof_begin_opt(
                                &mut self.profiler,
                                &self.runtime,
                                &self.stream,
                                prof_on,
                            )?;
                            self.aot.hc_combine_norm_fp16(
                                hc_ptrs[m] as *const c_void,
                                bout_ptrs[m] as *const c_void,
                                inj_ptrs[m] as *const c_void,
                                std::ptr::null(),
                                hc_ptrs[m],
                                std::ptr::null_mut(),
                                mb_tok_len[m] as i64,
                                QWEN4_HIDDEN_SIZE as i32,
                                QWEN4_HC_COUNT as i32,
                                QWEN4_RMS_EPS,
                                self.stream.raw(),
                            )?;
                            prof_end_opt(
                                &mut self.profiler,
                                &self.runtime,
                                &self.stream,
                                prof_on,
                                t_hcm,
                                PROF_HC,
                            )?;
                        }
                    } else {
                        // Switch-mesh BAR1 Push4 SP4 host (no `host_pinned_ar`): run Layer 0
                        // cleanly per microbatch via `tp_allreduce_fp16`.
                        for m in 0..3 {
                            self.run_hc_block_fused(
                                cublas,
                                HcTarget::Attn(0),
                                hc_ptrs[m],
                                None,
                                None,
                                inj_ptrs[m],
                                bin_ptrs[m],
                                bout_ptrs[m],
                                mb_tok_len[m],
                                false,
                            )?;
                            let sh = l0_qsa_kv.map(|(kf, vf)| QsaLocalKvShare {
                                k_full: kf,
                                v_full: vf,
                                tok_offset: mb_tok_start[m],
                                total_kv_tokens: mb_tok_start[m] + mb_tok_len[m],
                            });
                            self.run_layer_seq_mixer(
                                cublas,
                                0,
                                &mb_views[m],
                                Some(&mb_ems[m]),
                                bin_ptrs[m] as *const c_void,
                                attn_ptrs[m],
                                sh,
                            )?;
                            self.run_hc_block_fused(
                                cublas,
                                HcTarget::Mlp(0),
                                hc_ptrs[m],
                                Some(attn_ptrs[m] as *const c_void),
                                None,
                                inj_ptrs[m],
                                bin_ptrs[m],
                                bout_ptrs[m],
                                mb_tok_len[m],
                                false,
                            )?;
                            self.run_layer_moe(
                                cublas,
                                0,
                                &mb_views[m],
                                bin_ptrs[m] as *const c_void,
                                mlp_ptrs[m],
                            )?;
                            self.tp_allreduce_fp16(
                                mlp_ptrs[m] as *const c_void,
                                bout_ptrs[m],
                                mb_tok_len[m],
                                QWEN4_HIDDEN_SIZE,
                                false,
                            )?;
                            self.aot.hc_combine_norm_fp16(
                                hc_ptrs[m] as *const c_void,
                                bout_ptrs[m] as *const c_void,
                                inj_ptrs[m] as *const c_void,
                                std::ptr::null(),
                                hc_ptrs[m],
                                std::ptr::null_mut(),
                                mb_tok_len[m] as i64,
                                QWEN4_HIDDEN_SIZE as i32,
                                QWEN4_HC_COUNT as i32,
                                QWEN4_RMS_EPS,
                                self.stream.raw(),
                            )?;
                        }
                        self.arena.restore(l0_qsa_mark);
                    }
                    if dump_on {
                        self.dump_hidden_stats(
                            "layer1_pre_ple",
                            d_hc_streams.as_ptr(),
                            dump_last_tok,
                            QWEN4_HC_HIDDEN,
                            total_tokens,
                        )?;
                    }
                    self.run_layer1_ple_stage(
                        cublas,
                        view,
                        eager,
                        d_hc_streams.as_mut_ptr(),
                        d_ple_prefetch_buf
                            .as_ref()
                            .map_or(std::ptr::null(), |b| b.as_ptr()),
                        ple_prefetched_ok,
                        dump_on,
                        dump_last_tok,
                    )?;
                    QWEN4_PLE_LAYER_IDX
                } else {
                    0usize
                };

                // Contract C-106 Compact SP4 Arena handoff: copy each MB's local `T/4` shard
                // into `d_hc_streams_compact` and restore `l0_compact_mark` to reclaim
                // `d_hc_streams` (`192 MiB`) + `d_block_out` (`48 MiB`) + `d_ple_prefetch_buf`!
                let sp_ring_mark = if use_compact_sp4 {
                    for m in 0..3 {
                        let tl = mb_t_loc[m];
                        let src_hc = (hc_ptrs[m] as *const u8)
                            .add(self.rank * tl * QWEN4_HC_HIDDEN * 2)
                            as *const c_void;
                        self.runtime.memcpy_d2d_async(
                            hc_loc_ptrs[m],
                            src_hc,
                            tl * QWEN4_HC_HIDDEN * 2,
                            &self.stream,
                        )?;
                        let src_inj = (inj_ptrs[m] as *const u8)
                            .add(self.rank * tl * QWEN4_HC_COUNT * 2)
                            as *const c_void;
                        self.runtime.memcpy_d2d_async(
                            inj_loc_ptrs[m],
                            src_inj,
                            tl * QWEN4_HC_COUNT * 2,
                            &self.stream,
                        )?;
                    }
                    self.arena.restore(l0_compact_mark);
                    // Re-upload lightweight `d_cu_seqlens` / `d_prev_accepted_slots` (`< 1 KiB`)
                    // into the reclaimed arena (host `h_cu_vecs`/`mb_ems` remain valid untouched!).
                    upload_mb_view_dev_ptrs(
                        &mut self.arena,
                        &self.runtime,
                        &self.stream,
                        &mut mb_views,
                    )?;
                    l0_compact_mark
                } else {
                    pp_meta_mark
                };

                // Allocate compact local RS & AG staging slices (`3 * 2 * (mb/4) * 2048 * 2 <= 24 MiB` @ 12K).
                let mut rs_loc_ptrs = vec![std::ptr::null_mut(); n_mb];
                let mut bin_loc_ptrs = vec![std::ptr::null_mut(); n_mb];
                for m in 0..n_mb {
                    let b_rs = self.arena.alloc(mb_shard_elems[m] * 2)?;
                    let b_bin = self.arena.alloc(mb_shard_elems[m] * 2)?;
                    rs_loc_ptrs[m] = b_rs.as_mut_ptr();
                    bin_loc_ptrs[m] = b_bin.as_mut_ptr();
                }

                let n_phases = num_layers.saturating_sub(start_layer) * 2;
                let n_steps = n_phases * 3;
                let total_hc_steps = if need_final_hc { n_steps + 3 } else { n_steps };
                let mut pend_rs: [Option<CoarseSp4CommTicket>; 3] = [None, None, None];
                let mut pend_ag: [Option<CoarseSp4CommTicket>; 3] = [None, None, None];
                let mut qsa_kv_mark: Option<usize> = None;
                let mut qsa_kv_pair: Option<(*mut c_void, *mut c_void)> = None;
                let _ = HOST_PINNED_AR_SLOTS;

                let hc_target_for_step = |s: usize| -> HcTarget {
                    if s >= n_steps {
                        HcTarget::Final
                    } else {
                        let phase = s / 3;
                        let layer = start_layer + phase / 2;
                        if phase % 2 == 0 {
                            HcTarget::Attn(layer)
                        } else {
                            HcTarget::Mlp(layer)
                        }
                    }
                };

                // Prologue: prime `HC/4(0) -> submit_AG(0)` & `HC/4(1) -> submit_AG(1)`!
                if n_steps > 0 {
                    for m in 0..2 {
                        self.run_hc_block_fused(
                            cublas,
                            hc_target_for_step(m),
                            hc_loc_ptrs[m],
                            None,
                            None,
                            inj_loc_ptrs[m],
                            bin_loc_ptrs[m],
                            std::ptr::null_mut(),
                            mb_t_loc[m],
                            false,
                        )?;
                        if use_pp_push_sp4 {
                            self.hc_sp_all_gather_f16(
                                bin_loc_ptrs[m] as *const c_void,
                                bin_ptrs[m],
                                mb_shard_elems[m],
                            )?;
                        } else if let Some(ref hp_ar) = hp_ar_opt {
                            pend_ag[m] = Some(hp_ar.submit_allgather_coarse(
                                self.rank,
                                bin_loc_ptrs[m] as *const c_void,
                                bin_ptrs[m],
                                mb_shard_elems[m],
                                &self.stream,
                            )?);
                        }
                    }
                }

                // Steady-State 3-MB Coarse Async SP4-HC Ring (`s = 0..n_steps`):
                // Non-blocking `submit_reduce_scatter_coarse` & `submit_allgather_coarse` run
                // D2H + AVX SIMD reduce + single contiguous H2D on dedicated helper threads while
                // the GPU executes `Compute(s)` & `HC/4(s+2)` on `self.stream`!
                for s in 0..n_steps {
                    let phase = s / 3;
                    let m = s % 3;
                    let prev1 = (s + 2) % 3;
                    let layer = start_layer + phase / 2;
                    let is_attn = phase % 2 == 0;

                    // Step A: GPU-side fence `self.stream` on async `AG(s)` completion (`ev_done[slot]`).
                    if let (Some(ref hp_ar), Some(ag_ticket)) = (&hp_ar_opt, pend_ag[m].take()) {
                        let t_ag =
                            prof_begin_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on)?;
                        hp_ar.wait_coarse_ticket(ag_ticket, &self.stream)?;
                        prof_end_opt(
                            &mut self.profiler,
                            &self.runtime,
                            &self.stream,
                            prof_on,
                            t_ag,
                            PROF_COMM_AR,
                        )?;
                    }

                    // Step B + C: Launch GPU `Compute(s)` + non-blocking `submit_RS(s)` on `self.stream`.
                    if is_attn {
                        if m == 0
                            && qsa_single_seq_start_zero
                            && matches!(self.layers[layer].attn, AttentionBlockWeights::Qsa { .. })
                        {
                            qsa_kv_mark = Some(self.arena.checkpoint());
                            let kv_pad_toks =
                                total_tokens.div_ceil(QWEN4_QSA_PAGE_SIZE) * QWEN4_QSA_PAGE_SIZE;
                            let kv_bytes = kv_pad_toks * self.qsa_kv_heads * 256 * 2;
                            let d_k_full = self.arena.alloc(kv_bytes)?;
                            let d_v_full = self.arena.alloc(kv_bytes)?;
                            qsa_kv_pair = Some((d_k_full.as_mut_ptr(), d_v_full.as_mut_ptr()));
                        }
                        if !mb_views[m].d_dflash_aux.is_null() {
                            if let Some(feat_idx) =
                                DFLASH2_TAP_LAYERS.iter().position(|&l| l == layer)
                            {
                                self.aot.copy_strided_rows_fp16(
                                    bin_ptrs[m] as *const c_void,
                                    mb_views[m].d_dflash_aux,
                                    mb_tok_len[m] as i64,
                                    QWEN4_HIDDEN_SIZE as i32,
                                    (5 * QWEN4_HIDDEN_SIZE) as i32,
                                    (feat_idx * QWEN4_HIDDEN_SIZE) as i32,
                                    self.stream.raw(),
                                )?;
                            }
                        }
                        let share = qsa_kv_pair.map(|(kf, vf)| QsaLocalKvShare {
                            k_full: kf,
                            v_full: vf,
                            tok_offset: mb_tok_start[m],
                            total_kv_tokens: mb_tok_start[m] + mb_tok_len[m],
                        });
                        let mixer = self.run_layer_seq_mixer(
                            cublas,
                            layer,
                            &mb_views[m],
                            Some(&mb_ems[m]),
                            bin_ptrs[m] as *const c_void,
                            attn_ptrs[m],
                            share,
                        );
                        if use_pp_push_sp4 && s == 0 {
                            agree_first_sp4_mixer(&self.tp_sync, self.rank, mixer)?;
                        } else {
                            mixer?;
                        }
                        if m == 2 {
                            if let Some(mk) = qsa_kv_mark.take() {
                                qsa_kv_pair = None;
                                self.arena.restore(mk);
                            }
                        }
                        if use_pp_push_sp4 {
                            self.hc_sp_reduce_scatter_f16(
                                attn_ptrs[m] as *const c_void,
                                rs_loc_ptrs[m],
                                mb_shard_elems[m],
                            )?;
                        } else if let Some(ref hp_ar) = hp_ar_opt {
                            pend_rs[m] = Some(hp_ar.submit_reduce_scatter_coarse(
                                self.rank,
                                attn_ptrs[m] as *const c_void,
                                rs_loc_ptrs[m],
                                mb_shard_elems[m],
                                &self.stream,
                            )?);
                        }
                    } else {
                        self.run_layer_moe(
                            cublas,
                            layer,
                            &mb_views[m],
                            bin_ptrs[m] as *const c_void,
                            mlp_ptrs[m],
                        )?;
                        if need_final_hc || s + 3 < n_steps {
                            if use_pp_push_sp4 {
                                self.hc_sp_reduce_scatter_f16(
                                    mlp_ptrs[m] as *const c_void,
                                    rs_loc_ptrs[m],
                                    mb_shard_elems[m],
                                )?;
                            } else if let Some(ref hp_ar) = hp_ar_opt {
                                pend_rs[m] = Some(hp_ar.submit_reduce_scatter_coarse(
                                    self.rank,
                                    mlp_ptrs[m] as *const c_void,
                                    rs_loc_ptrs[m],
                                    mb_shard_elems[m],
                                    &self.stream,
                                )?);
                            }
                        }
                    }

                    // Step D: Prime `HC/4(2)` at `s == 0`, or wait `RS(s - 1)` -> `HC/4(s + 2)` -> `submit_AG(s + 2)`!
                    if s == 0 {
                        self.run_hc_block_fused(
                            cublas,
                            hc_target_for_step(2),
                            hc_loc_ptrs[2],
                            None,
                            None,
                            inj_loc_ptrs[2],
                            bin_loc_ptrs[2],
                            std::ptr::null_mut(),
                            mb_t_loc[2],
                            false,
                        )?;
                        if use_pp_push_sp4 {
                            self.hc_sp_all_gather_f16(
                                bin_loc_ptrs[2] as *const c_void,
                                bin_ptrs[2],
                                mb_shard_elems[2],
                            )?;
                        } else if let Some(ref hp_ar) = hp_ar_opt {
                            pend_ag[2] = Some(hp_ar.submit_allgather_coarse(
                                self.rank,
                                bin_loc_ptrs[2] as *const c_void,
                                bin_ptrs[2],
                                mb_shard_elems[2],
                                &self.stream,
                            )?);
                        }
                    } else if use_pp_push_sp4 || pend_rs[prev1].is_some() {
                        if let (Some(ref hp_ar), Some(rs_ticket)) =
                            (&hp_ar_opt, pend_rs[prev1].take())
                        {
                            let t_rs = prof_begin_opt(
                                &mut self.profiler,
                                &self.runtime,
                                &self.stream,
                                prof_on,
                            )?;
                            hp_ar.wait_coarse_ticket(rs_ticket, &self.stream)?;
                            prof_end_opt(
                                &mut self.profiler,
                                &self.runtime,
                                &self.stream,
                                prof_on,
                                t_rs,
                                PROF_COMM_AR,
                            )?;
                        }
                        let next_s = s + 2;
                        if next_s < total_hc_steps {
                            self.run_hc_block_fused(
                                cublas,
                                hc_target_for_step(next_s),
                                hc_loc_ptrs[prev1],
                                None,
                                Some(rs_loc_ptrs[prev1] as *const c_void),
                                inj_loc_ptrs[prev1],
                                bin_loc_ptrs[prev1],
                                std::ptr::null_mut(),
                                mb_t_loc[prev1],
                                false,
                            )?;
                            if use_pp_push_sp4 {
                                self.hc_sp_all_gather_f16(
                                    bin_loc_ptrs[prev1] as *const c_void,
                                    bin_ptrs[prev1],
                                    mb_shard_elems[prev1],
                                )?;
                            } else if let Some(ref hp_ar) = hp_ar_opt {
                                pend_ag[prev1] = Some(hp_ar.submit_allgather_coarse(
                                    self.rank,
                                    bin_loc_ptrs[prev1] as *const c_void,
                                    bin_ptrs[prev1],
                                    mb_shard_elems[prev1],
                                    &self.stream,
                                )?);
                            }
                        }
                    }
                }

                if !need_final_hc {
                    debug_assert!(pend_rs.iter().all(Option::is_none));
                    debug_assert!(pend_ag.iter().all(Option::is_none));
                    self.arena.restore(sp_ring_mark);
                    return Ok(());
                }

                // Epilogue (`need_final_hc == true`): wait Final AG(0) & AG(1), then finish RS(2) -> Final HC(2) -> AG(2)!
                for m in 0..2 {
                    if let (Some(ref hp_ar), Some(ag_ticket)) = (&hp_ar_opt, pend_ag[m].take()) {
                        let t_ag =
                            prof_begin_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on)?;
                        hp_ar.wait_coarse_ticket(ag_ticket, &self.stream)?;
                        prof_end_opt(
                            &mut self.profiler,
                            &self.runtime,
                            &self.stream,
                            prof_on,
                            t_ag,
                            PROF_COMM_AR,
                        )?;
                    }
                }
                let final_red_2 = if use_pp_push_sp4 {
                    Some(rs_loc_ptrs[2] as *const c_void)
                } else if let (Some(ref hp_ar), Some(rs_ticket)) = (&hp_ar_opt, pend_rs[2].take()) {
                    let t_rs2 =
                        prof_begin_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on)?;
                    hp_ar.wait_coarse_ticket(rs_ticket, &self.stream)?;
                    prof_end_opt(
                        &mut self.profiler,
                        &self.runtime,
                        &self.stream,
                        prof_on,
                        t_rs2,
                        PROF_COMM_AR,
                    )?;
                    Some(rs_loc_ptrs[2] as *const c_void)
                } else {
                    None
                };
                self.run_hc_block_fused(
                    cublas,
                    HcTarget::Final,
                    hc_loc_ptrs[2],
                    None,
                    final_red_2,
                    inj_loc_ptrs[2],
                    bin_loc_ptrs[2],
                    std::ptr::null_mut(),
                    mb_t_loc[2],
                    false,
                )?;
                if use_pp_push_sp4 {
                    self.hc_sp_all_gather_f16(
                        bin_loc_ptrs[2] as *const c_void,
                        bin_ptrs[2],
                        mb_shard_elems[2],
                    )?;
                } else if let Some(ref hp_ar) = hp_ar_opt {
                    let t_ag2 =
                        prof_begin_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on)?;
                    let ag2 = hp_ar.submit_allgather_coarse(
                        self.rank,
                        bin_loc_ptrs[2] as *const c_void,
                        bin_ptrs[2],
                        mb_shard_elems[2],
                        &self.stream,
                    )?;
                    hp_ar.wait_coarse_ticket(ag2, &self.stream)?;
                    prof_end_opt(
                        &mut self.profiler,
                        &self.runtime,
                        &self.stream,
                        prof_on,
                        t_ag2,
                        PROF_COMM_AR,
                    )?;
                }
                debug_assert!(pend_rs.iter().all(Option::is_none));
                debug_assert!(pend_ag.iter().all(Option::is_none));
                let _ = sp_ring_mark;
            } else {
                // =========================================================================
                // Contract C-202: 2-Microbatch Full-Token Lossless AR Ping-Pong
                // (`DirectP2pButterfly` 0-DDR4 CE-DMA | `HierP2pHostPinned` 0.5x-DDR4 |
                // `HostPinnedAsyncCoarse` 2-4 chunk async worker | legacy `HostPinnedAllReduceState`
                // safe fallback when `world_size != 4` or `elems > cap`):
                // Double-buffered `slot = m & 1` overlaps `AR(m)` 100% with `Compute(m ^ 1)`.
                // =========================================================================
                assert_eq!(n_mb, 2);
                let c202_ar_opt = self.c202_prefill_ar.clone();
                let mut pend_ar: [Option<PrefillAr2MbTicket>; 2] = [None, None];
                for layer_idx in 0..num_layers {
                    if layer_idx == QWEN4_PLE_LAYER_IDX && has_ple {
                        for m in 0..2 {
                            if let Some(tk) = pend_ar[m].take() {
                                let t_ar = prof_begin_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on)?;
                                wait_prefill_ar_2mb(
                                    c202_ar_opt.as_ref(),
                                    hp_ar_opt.as_ref(),
                                    self.rank,
                                    tk,
                                    &self.stream,
                                )?;
                                prof_end_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on, t_ar, PROF_COMM_AR)?;
                                let t_hc = prof_begin_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on)?;
                                self.aot.hc_combine_norm_fp16(
                                    hc_ptrs[m] as *const c_void,
                                    bout_ptrs[m] as *const c_void,
                                    inj_ptrs[m] as *const c_void,
                                    std::ptr::null(),
                                    hc_ptrs[m],
                                    std::ptr::null_mut(),
                                    mb_tok_len[m] as i64,
                                    QWEN4_HIDDEN_SIZE as i32,
                                    QWEN4_HC_COUNT as i32,
                                    QWEN4_RMS_EPS,
                                    self.stream.raw(),
                                )?;
                                prof_end_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on, t_hc, PROF_HC)?;
                            }
                        }
                        if dump_on {
                            self.dump_hidden_stats(
                                "layer1_pre_ple",
                                d_hc_streams.as_ptr(),
                                dump_last_tok,
                                QWEN4_HC_HIDDEN,
                                total_tokens,
                            )?;
                        }
                        self.run_layer1_ple_stage(
                            cublas,
                            view,
                            eager,
                            d_hc_streams.as_mut_ptr(),
                            d_ple_prefetch_buf
                                .as_ref()
                                .map_or(std::ptr::null(), |b| b.as_ptr()),
                            ple_prefetched_ok,
                            dump_on,
                            dump_last_tok,
                        )?;
                    }

                    let qsa_kv_mark = self.arena.checkpoint();
                    let qsa_kv_pair = if qsa_single_seq_start_zero
                        && matches!(self.layers[layer_idx].attn, AttentionBlockWeights::Qsa { .. })
                    {
                        let kv_pad_toks =
                            total_tokens.div_ceil(QWEN4_QSA_PAGE_SIZE) * QWEN4_QSA_PAGE_SIZE;
                        let kv_bytes = kv_pad_toks * self.qsa_kv_heads * 256 * 2;
                        let d_k_full = self.arena.alloc(kv_bytes)?;
                        let d_v_full = self.arena.alloc(kv_bytes)?;
                        Some((d_k_full.as_mut_ptr(), d_v_full.as_mut_ptr()))
                    } else {
                        None
                    };

                    let skip_final_ar = (layer_idx + 1 == num_layers) && !need_final_hc;
                    let mut ep_attn: [Option<PrefillAr2MbTicket>; 2] = [None, None];
                    for m in 0..2 {
                        let pend_red = if let Some(tk) = pend_ar[m].take() {
                            let t_ar = prof_begin_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on)?;
                            wait_prefill_ar_2mb(
                                c202_ar_opt.as_ref(),
                                hp_ar_opt.as_ref(),
                                self.rank,
                                tk,
                                &self.stream,
                            )?;
                            prof_end_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on, t_ar, PROF_COMM_AR)?;
                            Some(bout_ptrs[m] as *const c_void)
                        } else {
                            None
                        };
                        self.run_hc_block_fused(
                            cublas,
                            HcTarget::Attn(layer_idx),
                            hc_ptrs[m],
                            None,
                            pend_red,
                            inj_ptrs[m],
                            bin_ptrs[m],
                            bout_ptrs[m],
                            mb_tok_len[m],
                            false,
                        )?;
                        if !mb_views[m].d_dflash_aux.is_null() {
                            if let Some(feat_idx) =
                                DFLASH2_TAP_LAYERS.iter().position(|&l| l == layer_idx)
                            {
                                self.aot.copy_strided_rows_fp16(
                                    bin_ptrs[m] as *const c_void,
                                    mb_views[m].d_dflash_aux,
                                    mb_tok_len[m] as i64,
                                    QWEN4_HIDDEN_SIZE as i32,
                                    (5 * QWEN4_HIDDEN_SIZE) as i32,
                                    (feat_idx * QWEN4_HIDDEN_SIZE) as i32,
                                    self.stream.raw(),
                                )?;
                            }
                        }
                        let share = qsa_kv_pair.map(|(kf, vf)| QsaLocalKvShare {
                            k_full: kf,
                            v_full: vf,
                            tok_offset: mb_tok_start[m],
                            total_kv_tokens: mb_tok_start[m] + mb_tok_len[m],
                        });
                        self.run_layer_seq_mixer(
                            cublas,
                            layer_idx,
                            &mb_views[m],
                            Some(&mb_ems[m]),
                            bin_ptrs[m] as *const c_void,
                            attn_ptrs[m],
                            share,
                        )?;
                        ep_attn[m] = Some(submit_prefill_ar_2mb(
                            c202_ar_opt.as_ref(),
                            hp_ar_opt.as_ref(),
                            self.rank,
                            self.tp,
                            attn_ptrs[m] as *const c_void,
                            bout_ptrs[m],
                            mb_elems[m],
                            m & 1,
                            &self.stream,
                        )?);
                    }
                    self.arena.restore(qsa_kv_mark);

                    for m in 0..2 {
                        if let Some(tk_a) = ep_attn[m].take() {
                            let t_ar = prof_begin_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on)?;
                            wait_prefill_ar_2mb(
                                c202_ar_opt.as_ref(),
                                hp_ar_opt.as_ref(),
                                self.rank,
                                tk_a,
                                &self.stream,
                            )?;
                            prof_end_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on, t_ar, PROF_COMM_AR)?;
                        }
                        self.run_hc_block_fused(
                            cublas,
                            HcTarget::Mlp(layer_idx),
                            hc_ptrs[m],
                            None,
                            Some(bout_ptrs[m] as *const c_void),
                            inj_ptrs[m],
                            bin_ptrs[m],
                            bout_ptrs[m],
                            mb_tok_len[m],
                            false,
                        )?;
                        self.run_layer_moe(
                            cublas,
                            layer_idx,
                            &mb_views[m],
                            bin_ptrs[m] as *const c_void,
                            mlp_ptrs[m],
                        )?;
                        if !skip_final_ar {
                            pend_ar[m] = Some(submit_prefill_ar_2mb(
                                c202_ar_opt.as_ref(),
                                hp_ar_opt.as_ref(),
                                self.rank,
                                self.tp,
                                mlp_ptrs[m] as *const c_void,
                                bout_ptrs[m],
                                mb_elems[m],
                                m & 1,
                                &self.stream,
                            )?);
                        }
                    }
                }

                if !need_final_hc {
                    self.arena.restore(pp_meta_mark);
                    return Ok(());
                }

                for m in 0..2 {
                    let final_red = if let Some(tk) = pend_ar[m].take() {
                        let t_ar = prof_begin_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on)?;
                        wait_prefill_ar_2mb(
                            c202_ar_opt.as_ref(),
                            hp_ar_opt.as_ref(),
                            self.rank,
                            tk,
                            &self.stream,
                        )?;
                        prof_end_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on, t_ar, PROF_COMM_AR)?;
                        Some(bout_ptrs[m] as *const c_void)
                    } else {
                        None
                    };
                    self.run_hc_block_fused(
                        cublas,
                        HcTarget::Final,
                        hc_ptrs[m],
                        None,
                        final_red,
                        inj_ptrs[m],
                        bin_ptrs[m],
                        bout_ptrs[m],
                        mb_tok_len[m],
                        false,
                    )?;
                }
                if !view.d_mtp_multi_hidden.is_null() {
                    self.runtime.memcpy_d2d_async(
                        view.d_mtp_multi_hidden,
                        d_hc_streams.as_ptr(),
                        total_tokens * QWEN4_HC_HIDDEN * 2,
                        &self.stream,
                    )?;
                }
            }
            self.arena.restore(if use_compact_sp4 {
                l0_compact_mark
            } else {
                pp_meta_mark
            });
            pingpong_final_hc_done = true;
        } else {
            for layer_idx in layer_range {
                // Optional DeepStack multimodal visual injection on matching transformer layers
                // (Contract C-203: bounded `<= 32 MiB` H2D scatter, indexing by original `vis_row`).
                if let Some(vb) = vision_batch_opt {
                    if !vision_scatter_ops.is_empty() {
                        if let Some((_, ds_f16)) = vb
                            .deepstack_embeds
                            .iter()
                            .find(|(l, data)| *l as usize == layer_idx && !data.is_empty())
                        {
                            let total_ds_rows = ds_f16.len() / QWEN4_HIDDEN_SIZE;
                            let valid_end =
                                vision_scatter_ops.partition_point(|&(vr, _)| vr < total_ds_rows);
                            let ops = &vision_scatter_ops[..valid_end];
                            if !ops.is_empty() {
                                let ds_mark = self.arena.checkpoint();
                                let row_bytes = QWEN4_HIDDEN_SIZE * 2;
                                let per_tok_bytes = row_bytes + std::mem::size_of::<i32>();
                                let max_fit_rows = self
                                    .arena
                                    .remaining_bytes()
                                    .saturating_sub(1024 * 1024)
                                    / per_tok_bytes;
                                let stage_cap = ops.len().min(
                                    VISION_SCATTER_MAX_TOKENS_PER_CHUNK.min(max_fit_rows.max(1)),
                                );
                                let d_ds_emb = self.arena.alloc(stage_cap * row_bytes)?;
                                let d_ds_idx = self.arena.alloc_typed::<i32>(stage_cap)?;
                                let mut stream_indices = Vec::with_capacity(stage_cap);
                                let mut op_idx = 0usize;
                                while op_idx < ops.len() {
                                    let vr0 = ops[op_idx].0;
                                    let mut cur_rows = 1usize;
                                    while op_idx + cur_rows < ops.len()
                                        && cur_rows < stage_cap
                                        && ops[op_idx + cur_rows].0 == vr0 + cur_rows
                                    {
                                        cur_rows += 1;
                                    }
                                    let ds_start = vr0 * QWEN4_HIDDEN_SIZE;
                                    let ds_end = (vr0 + cur_rows) * QWEN4_HIDDEN_SIZE;
                                    self.runtime.memcpy_h2d_async(
                                        d_ds_emb.as_mut_ptr(),
                                        bytemuck::cast_slice(&ds_f16[ds_start..ds_end]),
                                        &self.stream,
                                    )?;
                                    // Inject into each of the 4 HC streams (`[T, 4, H]` strided via stream-0..3 views).
                                    for c in 0..QWEN4_HC_COUNT {
                                        stream_indices.clear();
                                        stream_indices.extend(
                                            ops[op_idx..op_idx + cur_rows]
                                                .iter()
                                                .map(|&(_, p)| p * (QWEN4_HC_COUNT as i32) + (c as i32)),
                                        );
                                        self.runtime.memcpy_h2d_async(
                                            d_ds_idx.as_mut_ptr(),
                                            bytemuck::cast_slice(&stream_indices),
                                            &self.stream,
                                        )?;
                                        self.aot.vit_deepstack_inject_fp16(
                                            d_hc_streams.as_mut_ptr(),
                                            d_ds_emb.as_ptr(),
                                            d_ds_idx.as_ptr() as *const i32,
                                            cur_rows as i32,
                                            QWEN4_HIDDEN_SIZE as i32,
                                            self.stream.raw(),
                                        )?;
                                    }
                                    op_idx += cur_rows;
                                }
                                self.arena.restore(ds_mark);
                            }
                        }
                    }
                }

                // Prefill HC-SP activates immediately after Layer 1 PLE (or Layer 0 if no PLE),
                // covering 79 of 81 HC blocks (97.5%) with 4x less HC compute and ZERO 80 MiB
                // pre-PLE multi-stream AllGather!
                let layer_hc_sp = use_hc_sp && (!has_ple || layer_idx >= QWEN4_PLE_LAYER_IDX);

                // --- Layer 1 PLE/Engram BEFORE attn_hyper_connection ---
                if layer_idx == QWEN4_PLE_LAYER_IDX && self.ple_weights.is_some() && self.ple_conv_state.is_some() {
                    // First materialize Layer 0 MoE pending combine into `d_hc_streams` without norm.
                    if let Some(local_ptr) = pending_unreduced.take() {
                        let mut fused_done = false;
                        if total_tokens <= P2P_PER_TOK_MAX_TOKENS
                            && self.can_use_p2p(total_tokens, QWEN4_HIDDEN_SIZE)
                        {
                            if let Some(ref p2p) = self.p2p_buffers {
                                let p2p_args = p2p.build_args(
                                    local_ptr,
                                    std::ptr::null_mut(),
                                    std::ptr::null(),
                                    std::ptr::null_mut(),
                                    total_tokens as i64,
                                    QWEN4_HIDDEN_SIZE as i32,
                                    QWEN4_RMS_EPS,
                                );
                                let t_ar = prof_begin_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on)?;
                                match self.aot.p2p_allreduce_hc_combine_norm_fp16(
                                    &p2p_args,
                                    d_hc_streams.as_ptr(),
                                    d_inj_logits.as_ptr(),
                                    std::ptr::null(),
                                    d_hc_streams.as_mut_ptr(),
                                    std::ptr::null_mut(),
                                    QWEN4_HC_COUNT as i32,
                                    self.stream.raw(),
                                ) {
                                    Ok(()) => {
                                        prof_end_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on, t_ar, PROF_COMM_AR)?;
                                        fused_done = true;
                                    }
                                    Err(Sm75Error::AotKernel {
                                        status: SM75_ERR_UNSUPPORTED,
                                        ..
                                    }) => {}
                                    Err(err) => return Err(err),
                                }
                            }
                        }
                        if !fused_done {
                            let red_ptr = if self.tp > 1 {
                                let t_ar = prof_begin_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on)?;
                                self.tp_allreduce_fp16(
                                    local_ptr,
                                    d_block_out.as_mut_ptr(),
                                    total_tokens,
                                    QWEN4_HIDDEN_SIZE,
                                    view.in_cuda_graph,
                                )?;
                                prof_end_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on, t_ar, PROF_COMM_AR)?;
                                d_block_out.as_ptr()
                            } else {
                                local_ptr
                            };
                            let t_hc = prof_begin_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on)?;
                            self.aot.hc_combine_norm_fp16(
                                d_hc_streams.as_ptr(),
                                red_ptr,
                                d_inj_logits.as_ptr(),
                                std::ptr::null(),
                                d_hc_streams.as_mut_ptr(),
                                std::ptr::null_mut(),
                                total_tokens as i64,
                                QWEN4_HIDDEN_SIZE as i32,
                                QWEN4_HC_COUNT as i32,
                                QWEN4_RMS_EPS,
                                self.stream.raw(),
                            )?;
                            prof_end_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on, t_hc, PROF_HC)?;
                        }
                    }
                    if dump_on {
                        self.dump_hidden_stats(
                            "layer1_pre_ple",
                            d_hc_streams.as_ptr(),
                            dump_last_tok,
                            QWEN4_HC_HIDDEN,
                            total_tokens,
                        )?;
                    }

                    self.run_layer1_ple_stage(
                    cublas,
                    view,
                    eager,
                    d_hc_streams.as_mut_ptr(),
                    d_ple_prefetch_buf
                        .as_ref()
                        .map_or(std::ptr::null(), |b| b.as_ptr()),
                    ple_prefetched_ok,
                    dump_on,
                    dump_last_tok,
                )?;
                }

                // --- Attention / GDN HyperConnection ---
                if layer_hc_sp {
                    let rs_buf = d_hc_rs_buf.as_ref().unwrap().as_mut_ptr();
                    let bin_loc = d_hc_block_in_local.as_ref().unwrap().as_mut_ptr();
                    let pending_reduced = if let Some(pend_ptr) = pending_unreduced.take() {
                        let t_rs =
                            prof_begin_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on)?;
                        self.hc_sp_reduce_scatter_f16(
                            pend_ptr,
                            rs_buf,
                            t_local * QWEN4_HIDDEN_SIZE,
                        )?;
                        prof_end_opt(
                            &mut self.profiler,
                            &self.runtime,
                            &self.stream,
                            prof_on,
                            t_rs,
                            PROF_COMM_AR,
                        )?;
                        Some(rs_buf as *const c_void)
                    } else {
                        None
                    };
                    self.run_hc_block_fused(
                        cublas,
                        HcTarget::Attn(layer_idx),
                        d_hc_local_ptr,
                        None,
                        pending_reduced,
                        d_inj_local_ptr,
                        bin_loc,
                        d_block_out.as_mut_ptr(),
                        t_local,
                        false,
                    )?;
                    let t_ag = prof_begin_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on)?;
                    self.hc_sp_all_gather_f16(
                        bin_loc as *const c_void,
                        d_block_in.as_mut_ptr(),
                        t_local * QWEN4_HIDDEN_SIZE,
                    )?;
                    prof_end_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on, t_ag, PROF_COMM_AR)?;
                } else {
                    let pend = pending_unreduced.take();
                    if let (true, Some(pend_ptr)) = (use_prefill_2stream_hc, pend) {
                        self.run_hc_block_prefill_overlapped(
                            cublas,
                            HcTarget::Attn(layer_idx),
                            d_hc_streams.as_mut_ptr(),
                            pend_ptr,
                            d_inj_logits.as_mut_ptr(),
                            d_block_in.as_mut_ptr(),
                            d_block_out.as_mut_ptr(),
                            total_tokens,
                        )?;
                    } else {
                        self.run_hc_block_fused(
                            cublas,
                            HcTarget::Attn(layer_idx),
                            d_hc_streams.as_mut_ptr(),
                            pend,
                            None,
                            d_inj_logits.as_mut_ptr(),
                            d_block_in.as_mut_ptr(),
                            d_block_out.as_mut_ptr(),
                            total_tokens,
                            view.in_cuda_graph,
                        )?;
                    }
                }

                // --- Wave 3: DFlash2 5-Layer Target Auxiliary Hidden Capture (`[T, 5, 2048]`) ---
                if !view.d_dflash_aux.is_null() {
                    if let Some(feat_idx) = DFLASH2_TAP_LAYERS.iter().position(|&l| l == layer_idx) {
                        self.aot.copy_strided_rows_fp16(
                            d_block_in.as_ptr(),
                            view.d_dflash_aux,
                            total_tokens as i64,
                            QWEN4_HIDDEN_SIZE as i32,
                            (5 * QWEN4_HIDDEN_SIZE) as i32,
                            (feat_idx * QWEN4_HIDDEN_SIZE) as i32,
                            self.stream.raw(),
                        )?;
                    }
                }

                if dump_on && layer_idx == 0 {
                    self.dump_hidden_stats(
                        "layer0_mixer_input",
                        d_block_in.as_ptr(),
                        dump_last_tok,
                        QWEN4_HIDDEN_SIZE,
                        total_tokens,
                    )?;
                }

                // --- GDN or QSA Sequence Mixer (writes un-reduced `d_local_attn_out`) ---
            self.run_layer_seq_mixer(
                cublas,
                layer_idx,
                view,
                eager,
                d_block_in.as_ptr(),
                d_local_attn_out.as_mut_ptr(),
                None,
            )?;

                if dump_on && layer_idx == 0 {
                    self.dump_hidden_stats(
                        "layer0_mixer_local",
                        d_local_attn_out.as_ptr(),
                        dump_last_tok,
                        QWEN4_HIDDEN_SIZE,
                        total_tokens,
                    )?;
                }

                // --- MLP HyperConnection (fuses P2P AllReduce of `d_local_attn_out` or HC-SP RS/AG!) ---
                if layer_hc_sp {
                    let rs_buf = d_hc_rs_buf.as_ref().unwrap().as_mut_ptr();
                    let bin_loc = d_hc_block_in_local.as_ref().unwrap().as_mut_ptr();
                    let t_rs = prof_begin_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on)?;
                    self.hc_sp_reduce_scatter_f16(
                        d_local_attn_out.as_ptr(),
                        rs_buf,
                        t_local * QWEN4_HIDDEN_SIZE,
                    )?;
                    prof_end_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on, t_rs, PROF_COMM_AR)?;
                    self.run_hc_block_fused(
                        cublas,
                        HcTarget::Mlp(layer_idx),
                        d_hc_local_ptr,
                        None,
                        Some(rs_buf as *const c_void),
                        d_inj_local_ptr,
                        bin_loc,
                        d_block_out.as_mut_ptr(),
                        t_local,
                        false,
                    )?;
                    let t_ag = prof_begin_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on)?;
                    self.hc_sp_all_gather_f16(
                        bin_loc as *const c_void,
                        d_block_in.as_mut_ptr(),
                        t_local * QWEN4_HIDDEN_SIZE,
                    )?;
                    prof_end_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on, t_ag, PROF_COMM_AR)?;
                } else if use_prefill_2stream_hc {
                    self.run_hc_block_prefill_overlapped(
                        cublas,
                        HcTarget::Mlp(layer_idx),
                        d_hc_streams.as_mut_ptr(),
                        d_local_attn_out.as_ptr(),
                        d_inj_logits.as_mut_ptr(),
                        d_block_in.as_mut_ptr(),
                        d_block_out.as_mut_ptr(),
                        total_tokens,
                    )?;
                } else {
                    self.run_hc_block_fused(
                        cublas,
                        HcTarget::Mlp(layer_idx),
                        d_hc_streams.as_mut_ptr(),
                        Some(d_local_attn_out.as_ptr()),
                        None,
                        d_inj_logits.as_mut_ptr(),
                        d_block_in.as_mut_ptr(),
                        d_block_out.as_mut_ptr(),
                        total_tokens,
                        view.in_cuda_graph,
                    )?;
                }

                // --- Wave 1 + P0-2: Compact Local-Only EP4 MoE (Zero Silent 2-Chunk Split at T=4096/5120!) ---
            self.run_layer_moe(
                cublas,
                layer_idx,
                view,
                d_block_in.as_ptr(),
                d_local_mlp_out.as_mut_ptr(),
            )?;

                // Defer AllReduce / ReduceScatter into next layer's `attn_hc` (or `final_hc_mixer`)!
                pending_unreduced = Some(d_local_mlp_out.as_ptr());

                // P0-5: Right after Layer-0 GPU kernels are enqueued onto `self.stream`, asynchronously
                // gather Layer-1 PLE into double-buffered pinned host memory (ZERO host barriers when
                // resident RAM!) and launch H2D on `self.copy_stream` -> `self.ple_ready_ev`!
                if layer_idx == 0 && use_async_ple_prefetch {
                if let Some(ref d_ple_dst) = d_ple_prefetch_buf {
                    ple_prefetched_ok = self.prefetch_layer1_ple_async(
                        eager,
                        total_tokens,
                        d_ple_dst.as_mut_ptr(),
                    )?;
                }
            }

                if dump_on && (layer_idx == 0 || layer_idx == 3 || layer_idx == 39) {
                    // The existing layer tags sample the MoE input. Sample the
                    // local MoE output separately before next-layer TP reduction.
                    if layer_idx == 0 {
                        self.dump_hidden_stats(
                            "layer0_moe_local",
                            d_local_mlp_out.as_ptr(),
                            dump_last_tok,
                            QWEN4_HIDDEN_SIZE,
                            total_tokens,
                        )?;
                    }
                    let tag = match layer_idx {
                        0 => "layer0",
                        3 => "layer3",
                        _ => "layer39",
                    };
                    self.dump_hidden_stats(
                        tag,
                        d_block_in.as_ptr(),
                        dump_last_tok,
                        QWEN4_HIDDEN_SIZE,
                        total_tokens,
                    )?;
                }
            }
        }

        // Split-Verify L0 exit: persist Layer 0 handoff state into fixed `DecodeGraphIO` buffers
        // so Graph L1..39 resumes cleanly right after `ple_ready_ev`!
        if stage == TransformerStage::EmbedAndLayer0 {
            self.runtime.memcpy_d2d_async(
                self.graph_io.d_split_hc_streams.raw_mut_ptr(),
                d_hc_streams.as_ptr(),
                total_tokens * QWEN4_HC_HIDDEN * 2,
                &self.stream,
            )?;
            self.runtime.memcpy_d2d_async(
                self.graph_io.d_split_inj_logits.raw_mut_ptr(),
                d_inj_logits.as_ptr(),
                total_tokens * QWEN4_HC_COUNT * 2,
                &self.stream,
            )?;
            self.runtime.memcpy_d2d_async(
                self.graph_io.d_split_local_mlp_out.raw_mut_ptr(),
                d_local_mlp_out.as_ptr(),
                total_tokens * QWEN4_HIDDEN_SIZE * 2,
                &self.stream,
            )?;
            return Ok(());
        }

        // Skip `final_hc_mixer` + `lm_head_tp` + sampler on intermediate prefill chunks when MTP4
        // does not need post-Layer-39 `d_mtp_multi_hidden`!
        if !view.compute_lm_head && view.d_mtp_multi_hidden.is_null() {
            return Ok(());
        }

        // --- Final HyperConnection Mixer (`use_combine=False`) ---
        if !pingpong_final_hc_done {
            if use_hc_sp {
                let rs_buf = d_hc_rs_buf.as_ref().unwrap().as_mut_ptr();
                let bin_loc = d_hc_block_in_local.as_ref().unwrap().as_mut_ptr();
                let pend_ptr = pending_unreduced.take().unwrap();
                let t_rs = prof_begin_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on)?;
                self.hc_sp_reduce_scatter_f16(pend_ptr, rs_buf, t_local * QWEN4_HIDDEN_SIZE)?;
                prof_end_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on, t_rs, PROF_COMM_AR)?;
                self.run_hc_block_fused(
                    cublas,
                    HcTarget::Final,
                    d_hc_local_ptr,
                    None,
                    Some(rs_buf as *const c_void),
                    d_inj_local_ptr,
                    bin_loc,
                    d_block_out.as_mut_ptr(),
                    t_local,
                    false,
                )?;
                let t_ag = prof_begin_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on)?;
                self.hc_sp_all_gather_f16(
                    bin_loc as *const c_void,
                    d_block_in.as_mut_ptr(),
                    t_local * QWEN4_HIDDEN_SIZE,
                )?;
                if !view.d_mtp_multi_hidden.is_null() {
                    let d_mtp_all = self.arena.alloc(t_pad * QWEN4_HC_HIDDEN * 2)?;
                    {
                        let comm = self
                            .nccl_comm
                            .as_ref()
                            .unwrap()
                            .lock()
                            .map_err(|_| Sm75Error::Internal("NcclComm poisoned".into()))?;
                        comm.all_gather_f16(
                            d_hc_local_ptr as *const c_void,
                            d_mtp_all.as_mut_ptr(),
                            t_local * QWEN4_HC_HIDDEN,
                            &self.stream,
                        )?;
                    }
                    self.runtime.memcpy_d2d_async(
                        view.d_mtp_multi_hidden,
                        d_mtp_all.as_ptr(),
                        total_tokens * QWEN4_HC_HIDDEN * 2,
                        &self.stream,
                    )?;
                }
                prof_end_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on, t_ag, PROF_COMM_AR)?;
            } else {
                let pend = pending_unreduced.take();
                if let (true, Some(pend_ptr)) = (use_prefill_2stream_hc, pend) {
                    self.run_hc_block_prefill_overlapped(
                        cublas,
                        HcTarget::Final,
                        d_hc_streams.as_mut_ptr(),
                        pend_ptr,
                        d_inj_logits.as_mut_ptr(),
                        d_block_in.as_mut_ptr(),
                        d_block_out.as_mut_ptr(),
                        total_tokens,
                    )?;
                } else {
                    self.run_hc_block_fused(
                        cublas,
                        HcTarget::Final,
                        d_hc_streams.as_mut_ptr(),
                        pend,
                        None,
                        d_inj_logits.as_mut_ptr(),
                        d_block_in.as_mut_ptr(),
                        d_block_out.as_mut_ptr(),
                        total_tokens,
                        view.in_cuda_graph,
                    )?;
                }
                if !view.d_mtp_multi_hidden.is_null() {
                    self.runtime.memcpy_d2d_async(
                        view.d_mtp_multi_hidden,
                        d_hc_streams.as_ptr(),
                        total_tokens * QWEN4_HC_HIDDEN * 2,
                        &self.stream,
                    )?;
                }
            }

        }

        if !view.compute_lm_head {
            return Ok(());
        }

        if dump_on {
            self.dump_hidden_stats(
                "final_hc",
                d_block_in.as_ptr(),
                dump_last_tok,
                QWEN4_HIDDEN_SIZE,
                total_tokens,
            )?;
        }

        // --- Generalized TP Vocab-Sharded `lm_head` + GPU Argmax / Radix Top-K ---
        let t_lm = prof_begin_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on)?;
        let (lm_rows, h_lm_ptr): (usize, *const c_void) = if view.lm_head_all_rows {
            (total_tokens, d_block_in.as_ptr())
        } else if num_seqs == 1 {
            (
                1,
                (d_block_in.as_ptr() as *const u8)
                    .add((total_tokens - 1) * QWEN4_HIDDEN_SIZE * 2) as *const c_void,
            )
        } else {
            let em = eager.expect("eager host meta required for multi-seq prefill gather");
            let d_last = self.arena.alloc(num_seqs * QWEN4_HIDDEN_SIZE * 2)?;
            let row_bytes = QWEN4_HIDDEN_SIZE * 2;
            for s in 0..num_seqs {
                let last_t = (em.h_cu_seqlens[s + 1] - 1) as usize;
                let src = (d_block_in.as_ptr() as *const u8).add(last_t * row_bytes)
                    as *const c_void;
                let dst = (d_last.as_mut_ptr() as *mut u8).add(s * row_bytes) as *mut c_void;
                self.runtime
                    .memcpy_d2d_async(dst, src, row_bytes, &self.stream)?;
            }
            (num_seqs, d_last.as_ptr())
        };

        let grammar_active = !view.in_cuda_graph
            && self
                .grammar_mask_hook
                .as_ref()
                .is_some_and(GrammarMaskHook::has_any_mask);
        let qpn4_certified = if !grammar_active && !view.use_topk_extract {
            self.try_lm_head_int4_qpn4_certify_w3b(h_lm_ptr, view, lm_rows)?
        } else {
            false
        };

        if !qpn4_certified {
            let d_local_logits = self.arena.alloc(lm_rows * self.vocab_local * 2)?;
            let lm_allow_prefill_fast = !view.in_cuda_graph
                && view.has_prefill
                && is_prefill_fast_token_count(lm_rows);
            dispatch_dense_linear_with_prefill(
                &self.aot,
                cublas,
                &self.stream,
                &mut self.arena,
                &self.int8_act_scratch,
                self.num_sms,
                self.decode_w8a8,
                humming_locks,
                lm_allow_prefill_fast,
                lm_rows,
                self.vocab_local,
                QWEN4_HIDDEN_SIZE,
                h_lm_ptr,
                &self.lm_head_tp,
                d_local_logits.as_mut_ptr(),
            )?;

            if grammar_active {
                self.apply_grammar_mask_to_gpu_logits(
                    d_local_logits.as_mut_ptr(),
                    lm_rows,
                    view,
                    eager,
                )?;
            }

            if !view.use_topk_extract {
                self.aot.argmax_with_val_fp16(
                    d_local_logits.as_ptr(),
                    view.d_out_ids,
                    view.d_out_vals,
                    lm_rows as i32,
                    self.vocab_local as i32,
                    self.vocab_offset as i32,
                    self.stream.raw(),
                )?;
            } else {
                self.aot.apply_rep_penalty_and_sample_fp16(
                    d_local_logits.as_mut_ptr(),
                    view.d_penalty_token_ids,
                    view.d_penalty_lens,
                    view.d_rep_penalties,
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    view.d_out_topk_ids,
                    view.d_out_topk_vals,
                    lm_rows as i32,
                    self.vocab_local as i32,
                    self.vocab_offset as i32,
                    view.max_penalty_len,
                    view.extract_k as i32,
                    self.stream.raw(),
                )?;
            }
            if view.compute_lse && !view.d_lse_max.is_null() && !view.d_lse_sum_exp.is_null() {
                self.aot.vocab_row_lse_fp16(
                    d_local_logits.as_ptr(),
                    view.d_lse_max,
                    view.d_lse_sum_exp,
                    lm_rows as i32,
                    self.vocab_local as i32,
                    self.stream.raw(),
                )?;
            }
        }
        if !view.use_topk_extract {
            let _ = self.try_p2p_top1_reduce_in_graph_w3b(
                view.d_out_ids as *const i32,
                view.d_out_vals as *const f32,
                view.d_out_ids,
                view.d_out_vals,
                lm_rows,
            )?;
        }
        prof_end_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on, t_lm, PROF_LM_HEAD)?;

        Ok(())
    }

    /// Reduce per-rank GPU argmax or Top-K outputs across TP ranks, run exact speculative
    /// verification, update `seq_seen_tokens`, and invoke `spec_drafter.propose_after_step`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn finalize_and_propose(
        &mut self,
        plan: &StepPlan,
        use_topk_extract: bool,
        lm_rows: usize,
        lm_head_all_rows: bool,
        extract_k: usize,
        raw_ids: &[i32],
        raw_vals: &[f32],
        global_log_z: Option<&[f32]>,
        state_indices: &[usize],
        row_offsets: &[usize],
        start_positions: &[u32],
        d_dflash_aux: *const c_void,
        d_mtp_multi_hidden: *const c_void,
    ) -> Result<ForwardOutput> {
        let num_seqs = plan.sequences.len();
        let any_logprobs =
            global_log_z.is_some() && plan.sequences.iter().any(|s| s.sampling.logprobs);

        // 1. Reduce per-row predictions across all TP ranks in ONE barrier pair!
        let (row_preds, row_probs, merged_topk): (
            Vec<u32>,
            Vec<f32>,
            Option<(Vec<u32>, Vec<f32>)>,
        ) = if !use_topk_extract {
            let local_u32: Vec<u32> = raw_ids.iter().map(|&id| id.max(0) as u32).collect();
            let winners = if self.can_use_p2p_top1_reduce(lm_rows) {
                // Global greedy argmax already reduced in-graph via `§11s` `sm75_p2p_top1_reduce_fp16`!
                local_u32
            } else {
                self.tp_sync
                    .reduce_vocab_argmax_batch(self.rank as u32, &local_u32, raw_vals)
            };
            (winners, vec![1.0f32; lm_rows], None)
        } else {
            let local_u32: Vec<u32> = raw_ids.iter().map(|&id| id.max(0) as u32).collect();
            let (m_ids, m_vals) = self.tp_sync.merge_vocab_topk_batch(
                self.rank as u32,
                &local_u32,
                raw_vals,
                lm_rows,
                extract_k,
            );
            let mut preds = Vec::with_capacity(lm_rows);
            let mut probs = Vec::with_capacity(lm_rows);
            {
                let mut cands: Vec<(i32, f32)> = Vec::with_capacity(extract_k);
                let mut sample_row = |row: usize, seq: &SequenceStep, row_j: usize| -> (u32, f32) {
                    let base = row.saturating_mul(extract_k);
                    let is_seq_greedy = seq.sampling.temperature <= 1e-5
                        && (seq.sampling.repetition_penalty - 1.0).abs() <= 1e-5;
                    if is_seq_greedy {
                        let tok = m_ids.get(base).copied().unwrap_or(0);
                        let prob = if let Some(lz) = global_log_z {
                            let v = m_vals.get(base).copied().unwrap_or(f32::NEG_INFINITY);
                            let z = lz.get(row).copied().unwrap_or(f32::NAN);
                            if z == f32::INFINITY {
                                if v == f32::INFINITY {
                                    let end = base.saturating_add(extract_k).min(m_vals.len());
                                    let inf_cnt = if base < end {
                                        m_vals[base..end]
                                            .iter()
                                            .filter(|&&x| x == f32::INFINITY)
                                            .count()
                                            .max(1)
                                    } else {
                                        1
                                    };
                                    1.0f32 / (inf_cnt as f32)
                                } else {
                                    0.0f32
                                }
                            } else if v.is_finite() && z.is_finite() {
                                (v - z).min(0.0f32).exp().clamp(0.0, 1.0)
                            } else {
                                1.0f32
                            }
                        } else {
                            1.0f32
                        };
                        (tok, prob)
                    } else {
                        cands.clear();
                        let end = base
                            .saturating_add(extract_k)
                            .min(m_ids.len())
                            .min(m_vals.len());
                        for k in base..end {
                            cands.push((m_ids[k] as i32, m_vals[k]));
                        }
                        let seed = seq
                            .sampling
                            .seed
                            .unwrap_or(0x5157_454E_3400_1337)
                            ^ plan.step_id.wrapping_mul(0x9E37_79B9_7F4A_7C15)
                            ^ (seq.seq_id << 32)
                            ^ (row_j as u64);
                        sample_from_candidates(&cands, &seq.sampling, seed)
                    }
                };
                if lm_head_all_rows {
                    for (s_idx, seq) in plan.sequences.iter().enumerate() {
                        let r0 = row_offsets[s_idx];
                        let slen = seq.token_ids.len();
                        for j in 0..slen {
                            let (tok, prob) = sample_row(r0 + j, seq, j);
                            preds.push(tok);
                            probs.push(prob);
                        }
                    }
                } else {
                    for (s_idx, seq) in plan.sequences.iter().enumerate() {
                        let (tok, prob) = sample_row(s_idx, seq, 0);
                        preds.push(tok);
                        probs.push(prob);
                    }
                }
            }
            let kept = if any_logprobs {
                Some((m_ids, m_vals))
            } else {
                None
            };
            (preds, probs, kept)
        };

        // 2. Verify speculative drafts per sequence & collect emitted tokens / bonus tokens / logprobs.
        let mut next_token_ids = Vec::with_capacity(num_seqs);
        let mut target_probs = Vec::with_capacity(num_seqs);
        let mut emitted_tokens = Vec::with_capacity(num_seqs);
        let mut accepted_drafts = Vec::with_capacity(num_seqs);
        let mut committed_slot_idx = Vec::with_capacity(num_seqs);
        let mut emitted_logprobs: Vec<Vec<TokenLogprobEntry>> = if any_logprobs {
            Vec::with_capacity(num_seqs)
        } else {
            Vec::new()
        };

        let mut bonus_tokens = Vec::with_capacity(num_seqs);
        let mut next_positions = Vec::with_capacity(num_seqs);
        let mut committed_counts = Vec::with_capacity(num_seqs);

        for (s_idx, seq) in plan.sequences.iter().enumerate() {
            let slot = state_indices[s_idx];
            if seq.is_prefill {
                if seq.is_final_prefill_chunk {
                    let row = if lm_head_all_rows {
                        row_offsets[s_idx] + seq.token_ids.len() - 1
                    } else {
                        s_idx
                    };
                    let tok = self.enforce_grammar_token(s_idx, row_preds[row]);
                    let prob = row_probs[row];
                    self.seq_seen_tokens[slot].insert(tok);
                    next_token_ids.push(tok);
                    target_probs.push(prob);
                    emitted_tokens.push(vec![tok]);
                    if any_logprobs {
                        if seq.sampling.logprobs {
                            if let (Some(lz), Some((ref m_ids, ref m_vals))) =
                                (global_log_z, &merged_topk)
                            {
                                emitted_logprobs.push(vec![build_token_logprob_entry(
                                    m_ids,
                                    m_vals,
                                    extract_k,
                                    row,
                                    tok,
                                    lz[row],
                                    seq.sampling.top_logprobs,
                                )]);
                            } else {
                                emitted_logprobs.push(Vec::new());
                            }
                        } else {
                            emitted_logprobs.push(Vec::new());
                        }
                    }
                    accepted_drafts.push(0);
                    committed_slot_idx.push(0);
                    bonus_tokens.push(tok);
                    next_positions.push(seq.context_len);
                    committed_counts.push(seq.token_ids.len());
                } else {
                    next_token_ids.push(0);
                    target_probs.push(1.0);
                    emitted_tokens.push(Vec::new());
                    if any_logprobs {
                        emitted_logprobs.push(Vec::new());
                    }
                    accepted_drafts.push(0);
                    committed_slot_idx.push(0);
                    bonus_tokens.push(0);
                    next_positions.push(seq.context_len);
                    committed_counts.push(seq.token_ids.len());
                }
            } else if !seq.draft_tokens.is_empty() && lm_head_all_rows {
                let r0 = row_offsets[s_idx];
                let slen = seq.token_ids.len();
                let mut seq_preds = row_preds[r0..r0 + slen].to_vec();
                if !seq_preds.is_empty() {
                    seq_preds[0] = self.enforce_grammar_token(s_idx, seq_preds[0]);
                }
                let (emitted, acc, bonus, bonus_off) =
                    verify_draft_rows(&seq_preds, &seq.draft_tokens);
                for &t in &emitted {
                    self.seq_seen_tokens[slot].insert(t);
                }
                if any_logprobs {
                    if seq.sampling.logprobs {
                        if let (Some(lz), Some((ref m_ids, ref m_vals))) =
                            (global_log_z, &merged_topk)
                        {
                            let entries: Vec<TokenLogprobEntry> = emitted
                                .iter()
                                .enumerate()
                                .map(|(j, &t)| {
                                    let row = r0 + j;
                                    build_token_logprob_entry(
                                        m_ids,
                                        m_vals,
                                        extract_k,
                                        row,
                                        t,
                                        lz[row],
                                        seq.sampling.top_logprobs,
                                    )
                                })
                                .collect();
                            emitted_logprobs.push(entries);
                        } else {
                            emitted_logprobs.push(Vec::new());
                        }
                    } else {
                        emitted_logprobs.push(Vec::new());
                    }
                }
                next_token_ids.push(bonus);
                target_probs.push(row_probs[r0 + bonus_off]);
                emitted_tokens.push(emitted);
                accepted_drafts.push(acc as u8);
                committed_slot_idx.push(acc as u8);
                bonus_tokens.push(bonus);
                next_positions.push(start_positions[s_idx] + (acc as u32) + 1);
                committed_counts.push(acc + 1);
            } else {
                let row = if lm_head_all_rows {
                    row_offsets[s_idx] + seq.token_ids.len() - 1
                } else {
                    s_idx
                };
                let tok = self.enforce_grammar_token(s_idx, row_preds[row]);
                let prob = row_probs[row];
                self.seq_seen_tokens[slot].insert(tok);
                next_token_ids.push(tok);
                target_probs.push(prob);
                emitted_tokens.push(vec![tok]);
                if any_logprobs {
                    if seq.sampling.logprobs {
                        if let (Some(lz), Some((ref m_ids, ref m_vals))) =
                            (global_log_z, &merged_topk)
                        {
                            emitted_logprobs.push(vec![build_token_logprob_entry(
                                m_ids,
                                m_vals,
                                extract_k,
                                row,
                                tok,
                                lz[row],
                                seq.sampling.top_logprobs,
                            )]);
                        } else {
                            emitted_logprobs.push(Vec::new());
                        }
                    } else {
                        emitted_logprobs.push(Vec::new());
                    }
                }
                accepted_drafts.push(0);
                committed_slot_idx.push(0);
                bonus_tokens.push(tok);
                next_positions.push(start_positions[s_idx] + 1);
                committed_counts.push(1);
            }
        }

        // 3. Wave 3: Run worker-colocated GPU speculative drafter (`DFlash2-7` / `MTP4` / `DSpark-7`).
        let mut next_drafts = vec![Vec::new(); num_seqs];
        if self.spec_drafter.is_active() {
            let cublas_arc = Arc::clone(&self.cublas);
            let cublas = cublas_arc.lock().map_err(|_| {
                Sm75Error::Internal("CublasHandle mutex poisoned during spec propose".to_string())
            })?;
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
                lm_head_tp: self.lm_head_tp.raw_weight_ptr(),
                lm_head_int8: self.lm_head_tp.shared_int8_view(),
                vocab_size: self.vocab_size as u32,
                arena: &mut self.arena,
            };

            let any_prefill = plan.sequences.iter().any(|s| s.is_prefill);
            let all_prefill = plan.sequences.iter().all(|s| s.is_prefill);

            // Feed prompt context into DFlash2 SWA KV ring for any prefill sequences in this batch.
            if any_prefill && self.spec_drafter.needs_dflash_aux() && !d_dflash_aux.is_null() {
                if all_prefill {
                    let p_slots: Vec<u32> = state_indices.iter().map(|&s| s as u32).collect();
                    let p_counts: Vec<u32> =
                        plan.sequences.iter().map(|s| s.token_ids.len() as u32).collect();
                    self.spec_drafter.on_prefill_context(
                        &mut refs,
                        &p_slots,
                        start_positions,
                        &p_counts,
                        d_dflash_aux,
                    )?;
                } else {
                    // Mixed prefill+decode step: ingest each prefill slice at its exact `d_dflash_aux` offset.
                    for (s_idx, seq) in plan.sequences.iter().enumerate() {
                        if seq.is_prefill {
                            let row_off_bytes = row_offsets[s_idx] * 5 * QWEN4_HIDDEN_SIZE * 2;
                            let sub_aux = unsafe {
                                (d_dflash_aux as *const u8).add(row_off_bytes) as *const c_void
                            };
                            self.spec_drafter.on_prefill_context(
                                &mut refs,
                                &[state_indices[s_idx] as u32],
                                &[start_positions[s_idx]],
                                &[seq.token_ids.len() as u32],
                                sub_aux,
                            )?;
                        }
                    }
                }
            }

            // Cross-track contract (W3-N2): Feed prompt multi-stream hidden states + prompt tokens
            // into MTP4's 2-stage KV-only prefill ring for any prefill sequences in this batch!
            if any_prefill
                && self.spec_drafter.needs_mtp_multi_hidden()
                && !d_mtp_multi_hidden.is_null()
            {
                if all_prefill {
                    let p_slots: Vec<u32> = state_indices.iter().map(|&s| s as u32).collect();
                    let p_counts: Vec<u32> =
                        plan.sequences.iter().map(|s| s.token_ids.len() as u32).collect();
                    let mut p_tokens = Vec::with_capacity(
                        plan.sequences.iter().map(|s| s.token_ids.len()).sum(),
                    );
                    for seq in &plan.sequences {
                        p_tokens.extend_from_slice(&seq.token_ids);
                    }
                    self.spec_drafter.on_prefill_context_with_tokens(
                        &mut refs,
                        &p_slots,
                        start_positions,
                        &p_counts,
                        d_mtp_multi_hidden,
                        Some(&p_tokens),
                    )?;
                } else {
                    for (s_idx, seq) in plan.sequences.iter().enumerate() {
                        if seq.is_prefill {
                            let row_off_bytes = row_offsets[s_idx] * QWEN4_HC_HIDDEN * 2;
                            let sub_mtp = unsafe {
                                (d_mtp_multi_hidden as *const u8).add(row_off_bytes)
                                    as *const c_void
                            };
                            self.spec_drafter.on_prefill_context_with_tokens(
                                &mut refs,
                                &[state_indices[s_idx] as u32],
                                &[start_positions[s_idx]],
                                &[seq.token_ids.len() as u32],
                                sub_mtp,
                                Some(&seq.token_ids),
                            )?;
                        }
                    }
                }
            }

            // Propose next step's `K` draft tokens for decode sequences and final prefill chunks.
            if !any_prefill {
                let d_slots: Vec<u32> = state_indices.iter().map(|&s| s as u32).collect();
                // SAFETY: Rank-local buffers cover the scheduled rows and outlive stream execution.
                let proposed = unsafe {
                    self.spec_drafter.propose_after_step(
                        &mut refs,
                        &d_slots,
                        &bonus_tokens,
                        &next_positions,
                        row_offsets,
                        &committed_counts,
                        d_dflash_aux,
                        d_mtp_multi_hidden,
                    )
                }?;
                for (i, d) in proposed.into_iter().enumerate().take(num_seqs) {
                    next_drafts[i] = d;
                }
            } else {
                // Separate final-prefill seqs (d_dflash_aux=null since `on_prefill_context` already
                // updated SWA ring!) from any co-batched decode seqs (valid `d_dflash_aux`).
                let mut pf_idx = Vec::new();
                let mut pf_slots = Vec::new();
                let mut pf_bonus = Vec::new();
                let mut pf_pos = Vec::new();
                let mut pf_offs = Vec::new();
                let mut pf_cnts = Vec::new();

                let mut dc_idx = Vec::new();
                let mut dc_slots = Vec::new();
                let mut dc_bonus = Vec::new();
                let mut dc_pos = Vec::new();
                let mut dc_offs = Vec::new();
                let mut dc_cnts = Vec::new();

                for (s_idx, seq) in plan.sequences.iter().enumerate() {
                    if seq.is_prefill {
                        if seq.is_final_prefill_chunk {
                            pf_idx.push(s_idx);
                            pf_slots.push(state_indices[s_idx] as u32);
                            pf_bonus.push(bonus_tokens[s_idx]);
                            pf_pos.push(next_positions[s_idx]);
                            pf_offs.push(row_offsets[s_idx]);
                            pf_cnts.push(committed_counts[s_idx]);
                        }
                    } else {
                        dc_idx.push(s_idx);
                        dc_slots.push(state_indices[s_idx] as u32);
                        dc_bonus.push(bonus_tokens[s_idx]);
                        dc_pos.push(next_positions[s_idx]);
                        dc_offs.push(row_offsets[s_idx]);
                        dc_cnts.push(committed_counts[s_idx]);
                    }
                }

                if !pf_idx.is_empty() {
                    // SAFETY: Rank-local buffers cover the scheduled rows and outlive stream execution.
                    let proposed = unsafe {
                        self.spec_drafter.propose_after_step(
                            &mut refs,
                            &pf_slots,
                            &pf_bonus,
                            &pf_pos,
                            &pf_offs,
                            &pf_cnts,
                            std::ptr::null(),
                            d_mtp_multi_hidden,
                        )
                    }?;
                    for (&s_idx, d) in pf_idx.iter().zip(proposed.into_iter()) {
                        next_drafts[s_idx] = d;
                    }
                }
                if !dc_idx.is_empty() {
                    // SAFETY: Rank-local buffers cover the scheduled rows and outlive stream execution.
                    let proposed = unsafe {
                        self.spec_drafter.propose_after_step(
                            &mut refs,
                            &dc_slots,
                            &dc_bonus,
                            &dc_pos,
                            &dc_offs,
                            &dc_cnts,
                            d_dflash_aux,
                            d_mtp_multi_hidden,
                        )
                    }?;
                    for (&s_idx, d) in dc_idx.iter().zip(proposed.into_iter()) {
                        next_drafts[s_idx] = d;
                    }
                }
            }
        }

        Ok(ForwardOutput {
            next_token_ids,
            target_probs,
            aux_hidden_layer_ids: Vec::new(),
            emitted_tokens,
            accepted_drafts,
            committed_slot_idx,
            next_drafts,
            emitted_logprobs,
        })
    }
}
