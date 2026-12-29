//! Runtime context-KV ingest and draft proposal execution for `Qwen4DFlash2GpuDrafter`.

use super::*;

impl Qwen4DFlash2GpuDrafter {
    fn wait_ctx_meta_ready(&mut self) -> Result<()> {
        if self.ctx_meta_in_flight {
            self.ctx_meta_ev.synchronize()?;
            self.ctx_meta_in_flight = false;
        }
        Ok(())
    }

    /// Zero-bubble async `ctx_kv_graph` kick-off right at Verify completion (overlapping GPU
    /// context-KV projection on `refs.stream` with Verify D2H + CPU TP argmax/verify!).
    ///
    /// Ring-wrap safety invariant:
    /// - When all sequences satisfy `start_pos + seq_len <= sliding_window`, projects ALL `seq_len`
    ///   verify rows with zero risk of overwriting any in-window token (`covered = seq_len`).
    /// - When any sequence has wrapped past `sliding_window`, projects only the guaranteed-committed
    ///   root row `j = 0` (`covered = 1`) so live window entries are NEVER clobbered; `propose_after_step`
    ///   appends any additional accepted draft rows `1..committed`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn launch_ctx_kv_async(
        &mut self,
        refs: &SpecRuntimeRefs<'_>,
        seq_slots: &[u32],
        start_positions: &[u32],
        row_offsets: &[usize],
        seq_lens: &[usize],
        d_dflash_aux: *const c_void,
    ) -> Result<bool> {
        self.pending_async_ctx.clear();
        let batch_size = seq_slots
            .len()
            .min(start_positions.len())
            .min(row_offsets.len())
            .min(seq_lens.len());
        let allow_cuda_graph = self.graph_enabled
            && refs.config.enable_cuda_graph
            && refs.runtime.backend() == CudaBackend::RealCuda;
        if !allow_cuda_graph || batch_size == 0 || d_dflash_aux.is_null() {
            return Ok(false);
        }

        let window = self.cfg.sliding_window as u32;
        let all_unwrapped = (0..batch_size)
            .all(|s| start_positions[s].saturating_add(seq_lens[s] as u32) <= window);

        let mut items = Vec::with_capacity(if all_unwrapped {
            seq_lens[..batch_size].iter().sum()
        } else {
            batch_size
        });
        let mut coverage = Vec::with_capacity(batch_size);
        for s in 0..batch_size {
            let slot = (seq_slots[s] as usize) % self.max_seq_slots;
            let start_pos = start_positions[s];
            let slen = seq_lens[s];
            let cov = if all_unwrapped { slen } else { slen.min(1) };
            for j in 0..cov {
                items.push(CtxKvItem {
                    src_row: row_offsets[s] + j,
                    seq_slot: slot as u32,
                    pos: start_pos + j as u32,
                });
            }
            coverage.push((slot as u32, start_pos, cov));
        }

        let Some(cap) = select_ctx_graph_cap(items.len()) else {
            return Ok(false);
        };
        self.wait_ctx_meta_ready()?;
        let mut dma_guard = StreamSyncOnDrop::new(refs.stream);
        self.append_context_kv_items_graph(refs, d_dflash_aux, &items, cap, &mut dma_guard)?;
        self.ctx_meta_ev.record(refs.stream)?;
        self.ctx_meta_in_flight = true;
        // Transfer DMA lifetime ownership from stack guard to `ctx_meta_ev` so this call stays
        // 100% asynchronous and overlaps with Verify D2H!
        dma_guard.disarm();
        self.pending_async_ctx = coverage;
        Ok(true)
    }

    /// Eager chunked projection + ring store of committed target auxiliary hidden rows
    /// (used for large prefill chunks `> 64` tokens, `MockCpu`, or `SM75_DFLASH2_DISABLE_GRAPH=1`).
    fn append_context_kv_items_eager(
        &mut self,
        refs: &mut SpecRuntimeRefs<'_>,
        d_dflash_aux: *const c_void,
        items: &[CtxKvItem],
    ) -> Result<()> {
        if items.is_empty() || d_dflash_aux.is_null() {
            return Ok(());
        }

        let h = self.cfg.hidden_size;
        let fc_in = self.fc_in_dim;
        let q_h = self.q_heads_local;
        let kv_h = self.kv_heads_local;
        let hd = self.cfg.head_dim;
        let q_dim = q_h * hd;
        let kv_dim = kv_h * hd;
        let kv_proj_out_dim = if self.has_nvfp4_qkv {
            q_dim + 2 * kv_dim
        } else {
            2 * kv_dim
        };
        let window = self.cfg.sliding_window as u32;
        let total = items.len();

        ensure_pinned_bytes(
            &self.staging.runtime,
            &mut self.staging.ctx_meta,
            total * 2 * 4,
        )?;
        {
            let meta_i32: &mut [i32] = bytemuck::cast_slice_mut(
                &mut self.staging.ctx_meta.as_mut_slice()[..total * 2 * 4],
            );
            for (idx, it) in items.iter().enumerate() {
                meta_i32[idx] = it.pos as i32;
                meta_i32[total + idx] = (it.seq_slot * window + (it.pos % window)) as i32;
            }
        }
        let meta_bytes = self.staging.ctx_meta.as_slice();
        let num_sms = self.num_sms;
        let decode_w8a8 = self.decode_w8a8;
        let humming_locks = if self.humming_locks.len() >= 65_536 * std::mem::size_of::<i32>() {
            self.humming_locks.raw_mut_ptr() as *mut i32
        } else {
            std::ptr::null_mut()
        };
        let qkv_split_tbl = &self.qkv_split_tbl;
        let need_w8a8_scratch = self.need_w8a8_scratch;
        let use_sm75_transport = self.use_sm75_transport;
        let eps = self.cfg.rms_norm_eps;
        let rope_theta = self.cfg.rope_theta;
        let rotary_dim = self.rotary_dim;
        let fc_weight = &self.fc_weight;
        let hidden_norm = &self.hidden_norm;
        let layers = &self.layers;
        let kv_rings = &self.kv_rings;

        let mut offset = 0usize;
        while offset < total {
            let chunk = &items[offset..(offset + DFLASH2_CTX_CHUNK_TOKENS).min(total)];
            let ct = chunk.len();
            let mark = refs.arena.checkpoint();
            let pos_bytes = &meta_bytes[offset * 4..(offset + ct) * 4];
            let ring_bytes = &meta_bytes[(total + offset) * 4..(total + offset + ct) * 4];

            let res = (|refs: &mut SpecRuntimeRefs<'_>| -> Result<()> {
                let base_row = chunk[0].src_row;
                let is_contiguous = chunk
                    .iter()
                    .enumerate()
                    .all(|(i, it)| it.src_row == base_row + i);

                let d_ctx_in_ptr: *const c_void = if is_contiguous {
                    unsafe {
                        (d_dflash_aux as *const u8).add(base_row * fc_in * 2) as *const c_void
                    }
                } else {
                    let d_gathered = refs.arena.alloc(ct * fc_in * 2)?;
                    let row_bytes = fc_in * 2;
                    let mut i = 0usize;
                    while i < ct {
                        let run_src = chunk[i].src_row;
                        let mut run_len = 1usize;
                        while i + run_len < ct && chunk[i + run_len].src_row == run_src + run_len {
                            run_len += 1;
                        }
                        unsafe {
                            let src = (d_dflash_aux as *const u8).add(run_src * row_bytes)
                                as *const c_void;
                            let dst = (d_gathered.as_mut_ptr() as *mut u8).add(i * row_bytes)
                                as *mut c_void;
                            refs.runtime.memcpy_d2d_async(
                                dst,
                                src,
                                run_len * row_bytes,
                                refs.stream,
                            )?;
                        }
                        i += run_len;
                    }
                    d_gathered.as_ptr()
                };

                let d_pos = refs.arena.alloc_typed::<i32>(ct)?;
                let d_ring_slots = refs.arena.alloc_typed::<i32>(ct)?;
                let d_ctx_proj = refs.arena.alloc(ct * h * 2)?;
                let d_ctx_norm = refs.arena.alloc(ct * h * 2)?;
                let d_kv = refs.arena.alloc(ct * kv_proj_out_dim * 2)?;
                let d_k = refs.arena.alloc(ct * kv_dim * 2)?;
                let d_v = refs.arena.alloc(ct * kv_dim * 2)?;
                let max_k = fc_in.max(h);
                let max_groups = (max_k / INT8_GROUP_SIZE).max(1);
                let d_act_q = refs.arena.alloc(if need_w8a8_scratch {
                    (ct * max_k).max(16)
                } else {
                    16
                })?;
                let d_act_s = refs.arena.alloc_typed::<f32>(if need_w8a8_scratch {
                    (ct * max_groups).max(1)
                } else {
                    1
                })?;

                unsafe {
                    refs.runtime
                        .memcpy_h2d_async(d_pos.as_mut_ptr(), pos_bytes, refs.stream)?;
                    refs.runtime.memcpy_h2d_async(
                        d_ring_slots.as_mut_ptr(),
                        ring_bytes,
                        refs.stream,
                    )?;
                    launch_ctx_kv_ops(
                        refs,
                        num_sms,
                        decode_w8a8,
                        humming_locks,
                        qkv_split_tbl,
                        use_sm75_transport,
                        fc_weight,
                        hidden_norm,
                        layers,
                        kv_rings,
                        d_ctx_in_ptr,
                        d_pos.as_ptr() as *const i32,
                        d_ring_slots.as_ptr() as *const i32,
                        d_ctx_proj.as_mut_ptr(),
                        d_ctx_norm.as_mut_ptr(),
                        d_kv.as_mut_ptr(),
                        d_k.as_mut_ptr(),
                        d_v.as_mut_ptr(),
                        d_act_q.as_mut_ptr() as *mut i8,
                        d_act_s.as_mut_ptr() as *mut f32,
                        ct,
                        h,
                        fc_in,
                        q_dim,
                        kv_h,
                        hd,
                        eps,
                        rotary_dim,
                        rope_theta,
                    )
                }
            })(refs);

            refs.arena.restore(mark);
            res?;
            offset += ct;
        }
        Ok(())
    }

    /// CUDA-Graph-accelerated context-KV append for decode steps (`items.len() <= 64`):
    /// packs `pos` + `ring_slots` (padded with `-1`) into 1 pinned H2D + coalesced D2D into shared
    /// `DFlash2SharedCtxWorkspace`, then replays 1 captured CUDA Graph replacing 27 eager kernels!
    fn append_context_kv_items_graph(
        &mut self,
        refs: &SpecRuntimeRefs<'_>,
        d_dflash_aux: *const c_void,
        items: &[CtxKvItem],
        cap: usize,
        dma_guard: &mut StreamSyncOnDrop<'_>,
    ) -> Result<()> {
        if items.is_empty() || d_dflash_aux.is_null() {
            return Ok(());
        }

        let h = self.cfg.hidden_size;
        let fc_in = self.fc_in_dim;
        let q_h = self.q_heads_local;
        let kv_h = self.kv_heads_local;
        let hd = self.cfg.head_dim;
        let q_dim = q_h * hd;
        let kv_dim = kv_h * hd;
        let kv_proj_out_dim = if self.has_nvfp4_qkv {
            q_dim + 2 * kv_dim
        } else {
            2 * kv_dim
        };
        let window = self.cfg.sliding_window as u32;
        let total = items.len();
        let cur_stream_raw = refs.stream.raw() as usize;

        let needs_ws_rebuild = match self.ctx_workspace.as_ref() {
            Some(ws) => !ws.can_host(cur_stream_raw, cap, self.need_w8a8_scratch),
            None => true,
        };
        if needs_ws_rebuild {
            if self.ctx_workspace.is_some() {
                let _ = refs.stream.synchronize();
                for rec in self.ctx_graph_records.values_mut() {
                    rec.graph
                        .get_mut()
                        .unwrap_or_else(|e| e.into_inner())
                        .clear();
                }
                self.ctx_graph_records.clear();
                self.ctx_workspace = None;
            }
            let ws = DFlash2SharedCtxWorkspace::new(
                &self.runtime,
                refs.stream,
                DFLASH2_CTX_GRAPH_MAX_TOKENS.max(cap),
                fc_in,
                h,
                kv_dim,
                kv_proj_out_dim,
                self.need_w8a8_scratch,
            )?;
            self.ctx_workspace = Some(ws);
        }

        let off_ring_i32 = align4(cap);
        let total_meta_i32 = off_ring_i32 + align4(cap);
        let total_meta_bytes = total_meta_i32 * 4;

        ensure_pinned_bytes(
            &self.staging.runtime,
            &mut self.staging.ctx_meta,
            total_meta_bytes,
        )?;
        {
            let meta_i32: &mut [i32] = bytemuck::cast_slice_mut(
                &mut self.staging.ctx_meta.as_mut_slice()[..total_meta_bytes],
            );
            for (idx, it) in items.iter().enumerate() {
                meta_i32[idx] = it.pos as i32;
                meta_i32[off_ring_i32 + idx] = (it.seq_slot * window + (it.pos % window)) as i32;
            }
            for idx in total..off_ring_i32 {
                meta_i32[idx] = 0;
            }
            for idx in total..align4(cap) {
                meta_i32[off_ring_i32 + idx] = -1;
            }
        }

        let runtime_arc = &self.runtime;
        let ws = self
            .ctx_workspace
            .as_ref()
            .expect("shared ctx workspace initialized");
        let rec = self
            .ctx_graph_records
            .entry(cap)
            .or_insert_with(|| DFlash2CtxGraphRecord::new(runtime_arc, cap));
        let meta_bytes = &self.staging.ctx_meta.as_slice()[..total_meta_bytes];
        let num_sms = self.num_sms;
        let decode_w8a8 = self.decode_w8a8;
        let humming_locks = if self.humming_locks.len() >= 65_536 * std::mem::size_of::<i32>() {
            self.humming_locks.raw_mut_ptr() as *mut i32
        } else {
            std::ptr::null_mut()
        };
        let qkv_split_tbl = &self.qkv_split_tbl;
        let use_sm75_transport = self.use_sm75_transport;
        let eps = self.cfg.rms_norm_eps;
        let rope_theta = self.cfg.rope_theta;
        let rotary_dim = self.rotary_dim;
        let fc_weight = &self.fc_weight;
        let hidden_norm = &self.hidden_norm;
        let layers = &self.layers;
        let kv_rings = &self.kv_rings;

        // Stage committed auxiliary rows into shared `ws.d_aux_in` (coalesced D2D runs)
        // + 1 single packed pinned H2D into shared `ws.d_meta`.
        let row_bytes = fc_in * 2;
        let mut i = 0usize;
        while i < total {
            let run_src = items[i].src_row;
            let mut run_len = 1usize;
            while i + run_len < total && items[i + run_len].src_row == run_src + run_len {
                run_len += 1;
            }
            unsafe {
                let src = (d_dflash_aux as *const u8).add(run_src * row_bytes) as *const c_void;
                let dst =
                    (ws.d_aux_in.raw_mut_ptr() as *mut u8).add(i * row_bytes) as *mut c_void;
                refs.runtime
                    .memcpy_d2d_async(dst, src, run_len * row_bytes, refs.stream)?;
            }
            i += run_len;
        }
        unsafe {
            dma_guard.arm();
            refs.runtime
                .memcpy_h2d_async(ws.d_meta.raw_mut_ptr(), meta_bytes, refs.stream)?;
        }

        let d_aux_ptr = ws.d_aux_in.as_ptr();
        let d_pos_ptr = ws.d_meta.as_ptr() as *const i32;
        let d_ring_ptr = unsafe { d_pos_ptr.add(off_ring_i32) };
        let d_proj_ptr = ws.d_proj.raw_mut_ptr();
        let d_norm_ptr = ws.d_norm.raw_mut_ptr();
        let d_kv_ptr = ws.d_kv.raw_mut_ptr();
        let d_k_ptr = ws.d_k.raw_mut_ptr();
        let d_v_ptr = ws.d_v.raw_mut_ptr();
        let d_act_q_ptr = ws.d_act_q.raw_mut_ptr() as *mut i8;
        let d_act_s_ptr = ws.d_act_s.raw_mut_ptr() as *mut f32;

        let launch_body = || unsafe {
            launch_ctx_kv_ops(
                refs,
                num_sms,
                decode_w8a8,
                humming_locks,
                qkv_split_tbl,
                use_sm75_transport,
                fc_weight,
                hidden_norm,
                layers,
                kv_rings,
                d_aux_ptr,
                d_pos_ptr,
                d_ring_ptr,
                d_proj_ptr,
                d_norm_ptr,
                d_kv_ptr,
                d_k_ptr,
                d_v_ptr,
                d_act_q_ptr,
                d_act_s_ptr,
                cap,
                h,
                fc_in,
                q_dim,
                kv_h,
                hd,
                eps,
                rotary_dim,
                rope_theta,
            )
        };

        let ctx_graph = rec.graph.get_mut().unwrap_or_else(|e| e.into_inner());
        if rec.captured && !rec.capture_failed {
            unsafe { ctx_graph.replay_key_on_raw_stream(cap, refs.stream.raw()) }
        } else if !rec.warmed_up {
            refs.cublas.set_stream(refs.stream)?;
            launch_body()?;
            rec.warmed_up = true;
            Ok(())
        } else if !rec.capture_failed {
            // G07 / #2032 dual `tp_sync` barrier: `stream.synchronize()` -> barrier 1 -> capture -> barrier 2
            // so no TP rank holds `libcuda`'s global graph-capture write-lock while a peer runs P2P!
            let mut pre_err: Option<Sm75Error> = refs.cublas.set_stream(refs.stream).err();
            if pre_err.is_none() {
                match refs.stream.synchronize() {
                    Ok(()) => dma_guard.disarm(),
                    Err(e) => pre_err = Some(e),
                }
            }
            let all_pre_ok = refs.tp_sync.barrier_all_ok(refs.rank, pre_err.is_none());
            if !all_pre_ok {
                rec.capture_failed = true;
                ctx_graph.clear();
                return Err(pre_err.unwrap_or_else(|| Sm75Error::Cuda {
                    code: -1,
                    msg: format!(
                        "DFlash2 context-KV CUDA Graph pre-capture failed on >=1 peer TP rank (cap={cap})"
                    ),
                }));
            }
            let cap_res = unsafe {
                ctx_graph.capture_key_on_raw_stream(cap, refs.stream.raw(), || launch_body())
            };
            let all_cap_ok = refs.tp_sync.barrier_all_ok(refs.rank, cap_res.is_ok());
            if all_cap_ok {
                rec.captured = true;
                tracing::info!(
                    rank = refs.rank,
                    cap,
                    "captured DFlash2 context-KV append CUDA Graph (shared workspace)"
                );
                unsafe { ctx_graph.replay_key_on_raw_stream(cap, refs.stream.raw()) }
            } else {
                rec.capture_failed = true;
                ctx_graph.clear();
                tracing::warn!(
                    rank = refs.rank,
                    cap,
                    err = ?cap_res.err(),
                    "DFlash2 context-KV CUDA Graph capture failed on >=1 TP rank; falling back to eager"
                );
                launch_body()
            }
        } else {
            refs.cublas.set_stream(refs.stream)?;
            launch_body()
        }
    }

    /// Append prefill chunk target auxiliary hidden states into all 5 DFlash2 SWA KV rings.
    #[allow(clippy::too_many_arguments)]
    pub fn on_prefill_context(
        &mut self,
        refs: &mut SpecRuntimeRefs<'_>,
        seq_slots: &[u32],
        seq_start_positions: &[u32],
        seq_token_counts: &[u32],
        d_dflash_aux: *const c_void,
    ) -> Result<()> {
        if seq_slots.is_empty() || d_dflash_aux.is_null() {
            return Ok(());
        }
        let n = seq_slots
            .len()
            .min(seq_start_positions.len())
            .min(seq_token_counts.len());
        let total: usize = seq_token_counts[..n].iter().map(|&c| c as usize).sum();
        if total == 0 {
            return Ok(());
        }

        let mut items = Vec::with_capacity(total);
        let mut cursor = 0usize;
        for s in 0..n {
            let slot = (seq_slots[s] as usize) % self.max_seq_slots;
            let start_pos = seq_start_positions[s];
            let cnt = seq_token_counts[s];
            if start_pos == 0 {
                self.ctx_lens[slot] = 0;
            }
            for j in 0..cnt {
                items.push(CtxKvItem {
                    src_row: cursor + j as usize,
                    seq_slot: slot as u32,
                    pos: start_pos + j,
                });
            }
            cursor += cnt as usize;
            self.ctx_lens[slot] = start_pos + cnt;
        }

        self.pending_async_ctx.clear();
        self.wait_ctx_meta_ready()?;
        let mut dma_guard = StreamSyncOnDrop::new(refs.stream);
        dma_guard.arm();
        self.append_context_kv_items_eager(refs, d_dflash_aux, &items)?;
        // Synchronize prefill context KV upload before reusing `ctx_meta` pinned staging.
        refs.stream.synchronize()?;
        dma_guard.disarm();
        Ok(())
    }

    /// Append newly committed context KV (when `!d_dflash_aux.is_null()`), run the DFlash2
    /// block forward (respecting `config.is_causal` / `dflash_config.causal`) with SM75
    /// BF16-range transport or Muse `W4A16_NVFP4` Humming kernels and CUDA Graph replay, select
    /// top-16 candidates via shared `lm_head_tp`, and execute 1-launch batched all-edges + walk.
    #[allow(clippy::too_many_arguments)]
    pub fn propose_after_step(
        &mut self,
        refs: &mut SpecRuntimeRefs<'_>,
        seq_slots: &[u32],
        bonus_tokens: &[u32],
        next_positions: &[u32],
        row_offsets: &[usize],
        committed_counts: &[usize],
        d_dflash_aux: *const c_void,
    ) -> Result<Vec<Vec<u32>>> {
        let default_width = self.num_spec_tokens;
        self.propose_after_step_with_width(
            refs,
            seq_slots,
            bonus_tokens,
            next_positions,
            row_offsets,
            committed_counts,
            d_dflash_aux,
            default_width,
        )
    }

    /// Adaptive-width variant of [`Self::propose_after_step`]:
    /// - `draft_width == 0` (Plain decode fallback): still updates all 5 DFlash-2 SWA KV rings
    ///   with committed target residuals so draft KV history stays hot for instant recovery, then
    ///   returns empty draft slices without launching the 5-layer draft block.
    /// - `draft_width in 1..=self.num_spec_tokens`: executes the exact adaptive block
    ///   (`block_size = draft_width + 1`, or `self.cfg.block_size` at full width) with per-
    ///   `(batch_size, block_size)` CUDA Graph buckets.
    #[allow(clippy::too_many_arguments)]
    pub fn propose_after_step_with_width(
        &mut self,
        refs: &mut SpecRuntimeRefs<'_>,
        seq_slots: &[u32],
        bonus_tokens: &[u32],
        next_positions: &[u32],
        row_offsets: &[usize],
        committed_counts: &[usize],
        d_dflash_aux: *const c_void,
        draft_width: usize,
    ) -> Result<Vec<Vec<u32>>> {
        let batch_size = seq_slots.len();
        if batch_size == 0 || self.num_spec_tokens == 0 {
            return Ok(vec![Vec::new(); batch_size]);
        }
        if bonus_tokens.len() < batch_size
            || next_positions.len() < batch_size
            || row_offsets.len() < batch_size
            || committed_counts.len() < batch_size
        {
            return Err(Sm75Error::InvalidConfig(format!(
                "DFlash2 propose_after_step slice length mismatch for batch_size={batch_size}"
            )));
        }

        let k_steps = draft_width.min(self.num_spec_tokens);
        let vocab_local = refs.vocab_end.saturating_sub(refs.vocab_start) as usize;
        let h_cfg = self.cfg.hidden_size;
        if k_steps > 0 {
            let has_valid_shared_lm_head = self
                .shared_lm_head_int8
                .as_ref()
                .is_some_and(|lm| lm.weight.n == vocab_local && lm.weight.k == h_cfg)
                || matches!(
                    self.shared_target_lm_head,
                    Some(SharedTargetLmHead::Nvfp4 { .. })
                );
            if vocab_local == 0 || (!has_valid_shared_lm_head && refs.lm_head_tp.is_null()) {
                return Err(Sm75Error::InvalidConfig(
                    "DFlash2 requires valid shared lm_head_tp and non-zero vocab_local".to_string(),
                ));
            }
        }

        let mut dma_guard = StreamSyncOnDrop::new(refs.stream);
        let allow_cuda_graph = self.graph_enabled
            && refs.config.enable_cuda_graph
            && refs.runtime.backend() == CudaBackend::RealCuda;

        // 1. Optional Context KV Append (skips rows already projected asynchronously by
        //    `launch_ctx_kv_async` during Verify D2H overlap; also runs when `k_steps == 0`
        //    so Plain decode keeps draft SWA KV history synchronized!).
        let prefilled = std::mem::take(&mut self.pending_async_ctx);
        if !d_dflash_aux.is_null() {
            let total_committed: usize = committed_counts[..batch_size].iter().sum();
            if total_committed > 0 {
                let mut items = Vec::with_capacity(total_committed);
                for s in 0..batch_size {
                    let slot = (seq_slots[s] as usize) % self.max_seq_slots;
                    let committed = committed_counts[s];
                    if committed == 0 {
                        continue;
                    }
                    let base_pos = next_positions[s].saturating_sub(committed as u32);
                    if base_pos == 0 {
                        self.ctx_lens[slot] = 0;
                    }
                    let skip_rows = prefilled
                        .get(s)
                        .and_then(|&(pslot, ppos, cov)| {
                            if pslot == slot as u32 && ppos == base_pos {
                                Some(cov.min(committed))
                            } else {
                                None
                            }
                        })
                        .unwrap_or(0);
                    for j in skip_rows..committed {
                        items.push(CtxKvItem {
                            src_row: row_offsets[s] + j,
                            seq_slot: slot as u32,
                            pos: base_pos + j as u32,
                        });
                    }
                    self.ctx_lens[slot] = next_positions[s];
                }
                if !items.is_empty() {
                    self.wait_ctx_meta_ready()?;
                    if let Some(cap) = if allow_cuda_graph {
                        select_ctx_graph_cap(items.len())
                    } else {
                        None
                    } {
                        self.append_context_kv_items_graph(
                            refs,
                            d_dflash_aux,
                            &items,
                            cap,
                            &mut dma_guard,
                        )?;
                    } else {
                        dma_guard.arm();
                        self.append_context_kv_items_eager(refs, d_dflash_aux, &items)?;
                    }
                }
            }
        }

        // Plain-decode maintenance mode: context KV is updated, skip draft generation.
        if k_steps == 0 {
            if dma_guard.armed {
                refs.stream.synchronize()?;
                dma_guard.disarm();
            }
            return Ok(vec![Vec::new(); batch_size]);
        }

        // 2. Pack all 5 draft metadata arrays (`ids`, `pos`, `slots`, `ctx_lens`, `anchors`)
        //    into 1 single 16B-aligned pinned H2D transfer!
        let block_size = if k_steps == self.num_spec_tokens {
            self.cfg.block_size
        } else {
            k_steps + 1
        };
        let t_draft = batch_size * block_size;
        let m_mask = batch_size * k_steps;
        let top_k = self.cfg.selector_top_k.max(1);
        let eff_top_k = top_k.min(vocab_local);
        let topk_elems = m_mask * eff_top_k;
        let off_topk_vals_elems = align4(topk_elems);
        let total_topk_packed_elems = off_topk_vals_elems + topk_elems;
        let rows_per_seq = 1 + k_steps.saturating_sub(1) * top_k;
        let total_edge_in_i32 = align4(batch_size) + align4(m_mask * top_k) + m_mask;
        let total_edge_elems = batch_size * rows_per_seq * top_k + m_mask * top_k;

        let h = self.cfg.hidden_size;
        let q_h = self.q_heads_local;
        let kv_h = self.kv_heads_local;
        let hd = self.cfg.head_dim;
        let q_dim = q_h * hd;
        let kv_dim = kv_h * hd;
        let conv_both_dim = 2 * self.cfg.conv_kernel_size * (h / self.cfg.conv_group_size);
        let inter_local = self.inter_local;

        let off_ids = 0usize;
        let off_pos = align4(t_draft);
        let off_slots = off_pos + align4(t_draft);
        let off_ctx = off_slots + align4(batch_size);
        let off_anchors = off_ctx + align4(batch_size);
        let total_meta_i32 = off_anchors + align4(batch_size);
        let total_meta_bytes = total_meta_i32 * 4;

        ensure_pinned_bytes(
            &self.staging.runtime,
            &mut self.staging.draft_meta,
            total_meta_bytes,
        )?;
        let mut chain_slots = [0u32; SPEC_DEVICE_CHAIN_MAX_BATCH];
        {
            let meta_i32: &mut [i32] = bytemuck::cast_slice_mut(
                &mut self.staging.draft_meta.as_mut_slice()[..total_meta_bytes],
            );
            for b in 0..batch_size {
                let slot = (seq_slots[b] as usize) % self.max_seq_slots;
                if b < SPEC_DEVICE_CHAIN_MAX_BATCH {
                    chain_slots[b] = slot as u32;
                }
                meta_i32[off_slots + b] = slot as i32;
                meta_i32[off_ctx + b] = self.ctx_lens[slot] as i32;
                meta_i32[off_anchors + b] = bonus_tokens[b] as i32;

                let row_base = b * block_size;
                meta_i32[off_ids + row_base] = bonus_tokens[b] as i32;
                for j in 1..block_size {
                    meta_i32[off_ids + row_base + j] = self.cfg.mask_token_id as i32;
                }
                let pos0 = next_positions[b];
                for j in 0..block_size {
                    meta_i32[off_pos + row_base + j] = (pos0 + j as u32) as i32;
                }
            }
        }

        // 3. `pr/07` Shared-Workspace CUDA Graph Fast Path (5-layer draft + h_sel + lm_head_tp +
        //    topk, PLUS in-graph `sm75_p2p_spec_selector_graph` for zero-sync `B=1..4` device-chain!).
        let p2p_ok = refs.world_size <= 1
            || refs.p2p_buffers.is_some_and(|p| p.peers_initialized);
        let use_draft_graph = allow_cuda_graph
            && batch_size <= DFLASH2_DRAFT_GRAPH_MAX_BATCH
            && p2p_ok;

        if use_draft_graph {
            let (lm_head_ptr, lm_head_scale_ptr, lm_head_scale2_ptr, lm_head_mode_u8) =
                if let Some(SharedTargetLmHead::Nvfp4 {
                    repacked_addr,
                    scale_addr,
                    scale2_addr,
                    ..
                }) = self.shared_target_lm_head.as_ref()
                {
                    (*repacked_addr, *scale_addr, *scale2_addr, 3u8)
                } else {
                    match self
                        .shared_lm_head_int8
                        .as_ref()
                        .filter(|lm| lm.weight.n == vocab_local && lm.weight.k == h)
                    {
                        Some(lm) => (
                            lm.weight.qweight_flat.as_ptr() as usize,
                            lm.weight.w_scale.as_ptr() as usize,
                            0usize,
                            match lm.mode {
                                LmHeadQuantMode::Fp16 => 0u8,
                                LmHeadQuantMode::W8A16 => 1u8,
                                LmHeadQuantMode::Int8Group128 => 2u8,
                            },
                        ),
                        None => (refs.lm_head_tp as usize, 0usize, 0usize, 0u8),
                    }
                };
            let (embed_ptr, embed_scale_addr, embed_is_nvfp4) = match self.shared_nvfp4_embed {
                Some(emb) => (emb.w_packed_addr, emb.w_scale_fp8_addr, true),
                None => (refs.embed_tokens_tp as usize, 0usize, false),
            };
            let bindings = DFlash2DraftGraphBindings {
                stream_raw: refs.stream.raw() as usize,
                embed_tokens_tp: embed_ptr,
                embed_scale_addr,
                embed_is_nvfp4,
                lm_head_tp: lm_head_ptr,
                lm_head_scale: lm_head_scale_ptr,
                lm_head_scale2: lm_head_scale2_ptr,
                lm_head_mode: lm_head_mode_u8,
                vocab_start: refs.vocab_start,
                vocab_end: refs.vocab_end,
                world_size: refs.world_size,
                p2p_staging_addr: refs
                    .p2p_buffers
                    .map_or(0, |p| p.local_staging.device_addr()),
            };
            let slot_key = (batch_size, block_size);
            let graph_key = (batch_size << 8) | (block_size & 0xFF);
            let inline_selector = can_inline_p2p_spec_selector_graph(
                refs,
                &self.selector,
                batch_size,
                k_steps,
                top_k,
                eff_top_k,
            );
            let selector_path_mode: i32 =
                if std::env::var("SM75_DFLASH2_VITERBI").as_deref() == Ok("1") {
                    1
                } else {
                    0
                };

            let needs_ws_rebuild = match self.draft_workspace.as_ref() {
                Some(ws) => !ws.can_host(
                    bindings,
                    batch_size,
                    t_draft,
                    m_mask,
                    total_meta_i32,
                    total_topk_packed_elems,
                    total_edge_in_i32,
                    total_edge_elems,
                    self.need_w8a8_scratch,
                ),
                None => true,
            };
            if needs_ws_rebuild {
                if self.draft_workspace.is_some() {
                    let _ = refs.stream.synchronize();
                    for rec in self.draft_graph_records.values_mut() {
                        rec.graph
                            .get_mut()
                            .unwrap_or_else(|e| e.into_inner())
                            .clear();
                    }
                    self.draft_graph_records.clear();
                    self.draft_workspace = None;
                }
                // High-water-mark sizing covers `B=1..4` and all widths `1/2/3/5/8/16` in ONE allocation!
                let hwm_batch =
                    batch_size.max(SPEC_DEVICE_CHAIN_MAX_BATCH.min(self.max_seq_slots.max(1)));
                let hwm_block = block_size.max(self.cfg.block_size.max(2));
                let hwm_k_steps = k_steps.max(self.num_spec_tokens.max(1));
                let ws = DFlash2SharedDraftWorkspace::new(
                    &self.runtime,
                    bindings,
                    hwm_batch,
                    hwm_block,
                    hwm_k_steps,
                    h,
                    q_dim,
                    kv_dim,
                    conv_both_dim,
                    inter_local,
                    self.selector.rank_local,
                    vocab_local,
                    top_k,
                    eff_top_k,
                    self.use_sm75_transport,
                    self.need_w8a8_scratch,
                )?;
                self.draft_workspace = Some(ws);
            }

            let runtime_arc = &self.runtime;
            let ws = self
                .draft_workspace
                .as_ref()
                .expect("shared draft workspace initialized");
            let rec = self
                .draft_graph_records
                .entry(slot_key)
                .or_insert_with(|| {
                    DFlash2DraftGraphRecord::new(
                        runtime_arc,
                        graph_key,
                        inline_selector,
                        selector_path_mode,
                    )
                });
            if rec.selector_in_graph != inline_selector
                || rec.selector_path_mode != selector_path_mode
            {
                let _ = refs.stream.synchronize();
                rec.graph
                    .get_mut()
                    .unwrap_or_else(|e| e.into_inner())
                    .clear();
                rec.selector_in_graph = inline_selector;
                rec.selector_path_mode = selector_path_mode;
                rec.warmed_up = false;
                rec.captured = false;
                rec.capture_failed = false;
            }

            let staging = &mut self.staging;
            let device_chain = &mut self.device_chain;
            let cfg = &self.cfg;
            let layers = &self.layers;
            let kv_rings = &self.kv_rings;
            let selector = &self.selector;
            let final_norm = &self.final_norm;
            let mask_embedding = self.mask_embedding.as_ref();
            let shared_lm_head = self
                .shared_lm_head_int8
                .as_ref()
                .filter(|lm| lm.weight.n == vocab_local && lm.weight.k == h);
            let shared_target_lm_head = self.shared_target_lm_head.as_ref();
            let shared_nvfp4_embed = self.shared_nvfp4_embed;
            let num_sms = self.num_sms;
            let decode_w8a8 = self.decode_w8a8;
            let humming_locks = if self.humming_locks.len() >= 65_536 * std::mem::size_of::<i32>()
            {
                self.humming_locks.raw_mut_ptr() as *mut i32
            } else {
                std::ptr::null_mut()
            };
            let qkv_split_tbl = &self.qkv_split_tbl;
            let use_sm75_transport = self.use_sm75_transport;
            let mlp_accum_limit = self.mlp_accum_limit;
            let rotary_dim = self.rotary_dim;

            let refs_ref: &SpecRuntimeRefs<'_> = &*refs;
            let h2d_res = unsafe {
                dma_guard.arm();
                refs_ref.runtime.memcpy_h2d_async(
                    ws.d_draft_meta.raw_mut_ptr(),
                    &staging.draft_meta.as_slice()[..total_meta_bytes],
                    refs_ref.stream,
                )
            };

            let bufs = ws.as_bufs(off_pos, off_slots, off_ctx, off_topk_vals_elems);
            let d_edge_in_ptr = ws.d_edge_in.raw_mut_ptr();
            let d_edge_out_ptr = ws.d_edge_out.raw_mut_ptr();
            let off_cands_i32 = align4(batch_size);
            let off_drafts_i32 = off_cands_i32 + align4(m_mask * top_k);
            let d_anchor_ids_ptr = unsafe { bufs.d_draft_ids.add(off_anchors) };
            let d_out_cand_ids_ptr = unsafe { (d_edge_in_ptr as *mut i32).add(off_cands_i32) };
            let d_out_draft_tokens_ptr =
                unsafe { (d_edge_in_ptr as *mut i32).add(off_drafts_i32) };
            let logit_softcap = cfg.final_logit_softcapping.unwrap_or(0.0f32);

            let launch_body = || unsafe {
                launch_draft_propose_ops(
                    refs_ref,
                    num_sms,
                    decode_w8a8,
                    humming_locks,
                    qkv_split_tbl,
                    cfg,
                    layers,
                    kv_rings,
                    selector,
                    final_norm,
                    mask_embedding,
                    shared_lm_head,
                    shared_target_lm_head,
                    shared_nvfp4_embed,
                    q_h,
                    kv_h,
                    inter_local,
                    rotary_dim,
                    use_sm75_transport,
                    mlp_accum_limit,
                    batch_size,
                    block_size,
                    k_steps,
                    eff_top_k,
                    vocab_local,
                    bufs,
                )?;
                if inline_selector {
                    let ws_i32 = refs_ref.world_size.max(1) as i32;
                    let (peer_buf_ptrs, peer_flag_ptrs, local_staging, local_flags, epoch_ptr) =
                        if ws_i32 > 1 {
                            let p2p = refs_ref
                                .p2p_buffers
                                .expect("inline_selector checked p2p_buffers");
                            (
                                p2p.peer_buf_ptrs.as_ptr() as *const u64,
                                p2p.peer_flag_ptrs.as_ptr() as *const u64,
                                p2p.local_staging.raw_mut_ptr(),
                                p2p.local_flags.raw_mut_ptr() as *mut u32,
                                p2p.epoch.raw_mut_ptr() as *mut u64,
                            )
                        } else {
                            (
                                std::ptr::null(),
                                std::ptr::null(),
                                std::ptr::null_mut(),
                                std::ptr::null_mut(),
                                std::ptr::null_mut(),
                            )
                        };
                    refs_ref.aot.p2p_spec_selector_graph(
                        d_anchor_ids_ptr,
                        bufs.d_topk_ids as *const i32,
                        bufs.d_topk_vals as *const f32,
                        bufs.d_h_sel as *const c_void,
                        selector.predecessor_codebook.as_ptr(),
                        selector.successor_codebook.as_ptr(),
                        d_out_draft_tokens_ptr,
                        d_out_cand_ids_ptr,
                        d_edge_out_ptr as *mut f32,
                        peer_buf_ptrs,
                        peer_flag_ptrs,
                        local_staging,
                        local_flags,
                        epoch_ptr,
                        batch_size as i32,
                        k_steps as i32,
                        top_k as i32,
                        eff_top_k as i32,
                        selector.rank_local as i32,
                        selector.codebook_vocab as i32,
                        cfg.output_multiplier,
                        logit_softcap,
                        selector_path_mode,
                        ws_i32,
                        refs_ref.rank as i32,
                        refs_ref.stream.raw(),
                    )?;
                }
                Ok(())
            };

            let draft_graph = rec.graph.get_mut().unwrap_or_else(|e| e.into_inner());
            if rec.captured && !rec.capture_failed {
                h2d_res?;
                unsafe {
                    draft_graph.replay_key_on_raw_stream(graph_key, refs_ref.stream.raw())?;
                }
            } else if !rec.warmed_up {
                // 1st call for this (batch_size, block_size): warm up cuBLAS/Humming heuristics eagerly.
                h2d_res?;
                refs_ref.cublas.set_stream(refs_ref.stream)?;
                launch_body()?;
                rec.warmed_up = true;
            } else if !rec.capture_failed {
                // 2nd call: collect H2D / cublas / sync status BEFORE the TP barrier so a
                // single-rank error never strands sibling TP ranks in `Barrier::wait()`.
                let mut pre_err: Option<Sm75Error> = h2d_res.err();
                if pre_err.is_none() {
                    if let Err(e) = refs_ref.cublas.set_stream(refs_ref.stream) {
                        pre_err = Some(e);
                    }
                }
                if pre_err.is_none() {
                    match refs_ref.stream.synchronize() {
                        Ok(()) => dma_guard.disarm(),
                        Err(e) => pre_err = Some(e),
                    }
                }
                let local_pre_ok = if pre_err.is_none() { 1.0f32 } else { 0.0f32 };
                let sum_pre_ok =
                    refs_ref.tp_sync.sum_f32_slice(refs_ref.rank, &[local_pre_ok])[0];
                let all_pre_ok = sum_pre_ok >= (refs_ref.world_size.max(1) as f32) - 0.5;
                if !all_pre_ok {
                    rec.capture_failed = true;
                    draft_graph.clear();
                    return Err(pre_err.unwrap_or_else(|| Sm75Error::Cuda {
                        code: -1,
                        msg: format!(
                            "DFlash2 draft CUDA Graph pre-capture failed on >=1 peer TP rank (batch_size={batch_size}, block_size={block_size})"
                        ),
                    }));
                }

                let cap_res = unsafe {
                    draft_graph.capture_key_on_raw_stream(
                        graph_key,
                        refs_ref.stream.raw(),
                        || launch_body(),
                    )
                };
                let local_ok = if cap_res.is_ok() { 1.0f32 } else { 0.0f32 };
                let sum_ok = refs_ref.tp_sync.sum_f32_slice(refs_ref.rank, &[local_ok])[0];
                let all_ranks_ok = sum_ok >= (refs_ref.world_size.max(1) as f32) - 0.5;

                if all_ranks_ok {
                    rec.captured = true;
                    tracing::info!(
                        rank = refs_ref.rank,
                        batch_size,
                        block_size,
                        t_draft,
                        m_mask,
                        inline_selector,
                        shared_ws_mib = format_args!("{:.1}", ws.vram_bytes() as f64 / (1024.0 * 1024.0)),
                        "captured DFlash2 draft CUDA Graph (pr/07 shared workspace)"
                    );
                    unsafe {
                        draft_graph.replay_key_on_raw_stream(graph_key, refs_ref.stream.raw())?;
                    }
                } else {
                    rec.capture_failed = true;
                    draft_graph.clear();
                    tracing::warn!(
                        rank = refs_ref.rank,
                        batch_size,
                        block_size,
                        err = ?cap_res.err(),
                        "DFlash2 draft CUDA Graph capture failed on >=1 TP rank; falling back to eager"
                    );
                    launch_body()?;
                }
            } else {
                h2d_res?;
                refs_ref.cublas.set_stream(refs_ref.stream)?;
                launch_body()?;
            }

            if inline_selector {
                let _ = device_chain.begin_device_draft(
                    batch_size,
                    k_steps,
                    &chain_slots[..batch_size],
                    d_out_draft_tokens_ptr as usize,
                    true,
                );
                let draft_out_bytes = m_mask * 4;
                ensure_pinned_bytes(&staging.runtime, &mut staging.edge_out, draft_out_bytes)?;
                unsafe {
                    dma_guard.arm();
                    refs_ref.runtime.memcpy_d2h_async(
                        &mut staging.edge_out.as_mut_slice()[..draft_out_bytes],
                        d_out_draft_tokens_ptr as *const c_void,
                        refs_ref.stream,
                    )?;
                }
                refs_ref.stream.synchronize()?;
                dma_guard.disarm();
                let h_drafts: &[i32] =
                    bytemuck::cast_slice(&staging.edge_out.as_slice()[..draft_out_bytes]);
                let mut chosen: Vec<Vec<u32>> = vec![vec![0u32; k_steps]; batch_size];
                for b in 0..batch_size {
                    for step in 0..k_steps {
                        chosen[b][step] = h_drafts[b * k_steps + step].max(0) as u32;
                    }
                }
                return Ok(chosen);
            }

            let d_h_sel_ptr = ws.d_h_sel.as_ptr();
            let d_topk_packed_ptr = ws.d_topk_packed.as_ptr();
            return finish_topk_and_all_edges(
                refs_ref,
                cfg,
                selector,
                staging,
                &mut dma_guard,
                bonus_tokens,
                batch_size,
                k_steps,
                top_k,
                eff_top_k,
                off_topk_vals_elems,
                total_topk_packed_elems,
                d_h_sel_ptr,
                d_topk_packed_ptr,
                d_edge_in_ptr,
                d_edge_out_ptr,
            );
        }

        // 4. Eager Fallback Path (`MockCpu`, `SM75_DFLASH2_DISABLE_GRAPH=1`, `!enable_cuda_graph`, or `B > 16`).
        let cfg = &self.cfg;
        let layers = &self.layers;
        let kv_rings = &self.kv_rings;
        let selector = &self.selector;
        let final_norm = &self.final_norm;
        let mask_embedding = self.mask_embedding.as_ref();
        let shared_lm_head = self
            .shared_lm_head_int8
            .as_ref()
            .filter(|lm| lm.weight.n == vocab_local && lm.weight.k == h);
        let shared_target_lm_head = self.shared_target_lm_head.as_ref();
        let shared_nvfp4_embed = self.shared_nvfp4_embed;
        let num_sms = self.num_sms;
        let decode_w8a8 = self.decode_w8a8;
        let humming_locks = if self.humming_locks.len() >= 65_536 * std::mem::size_of::<i32>() {
            self.humming_locks.raw_mut_ptr() as *mut i32
        } else {
            std::ptr::null_mut()
        };
        let qkv_split_tbl = &self.qkv_split_tbl;
        let need_w8a8_scratch = self.need_w8a8_scratch;
        let use_sm75_transport = self.use_sm75_transport;
        let mlp_accum_limit = self.mlp_accum_limit;
        let rotary_dim = self.rotary_dim;
        let staging = &mut self.staging;

        let step_mark = refs.arena.checkpoint();
        let result = (|refs: &mut SpecRuntimeRefs<'_>,
                       staging: &mut DFlash2PinnedStaging,
                       dma_guard: &mut StreamSyncOnDrop<'_>|
         -> Result<Vec<Vec<u32>>> {
            let d_draft_meta = refs.arena.alloc_typed::<i32>(total_meta_i32)?;
            let d_x_f16 = refs.arena.alloc(t_draft * h * 2)?;
            let d_res_f32 = refs.arena.alloc_typed::<f32>(t_draft * h)?;
            let d_h_f16 = refs.arena.alloc(t_draft * h * 2)?;
            let d_h_f32 = refs.arena.alloc_typed::<f32>(t_draft * h)?;
            let d_delta_both = refs.arena.alloc(t_draft * conv_both_dim * 2)?;
            let d_conv_in = refs.arena.alloc(t_draft * h * 2)?;
            let d_qkv = refs.arena.alloc(t_draft * (q_dim + 2 * kv_dim) * 2)?;
            let d_q = refs.arena.alloc(t_draft * q_dim * 2)?;
            let d_k = refs.arena.alloc(t_draft * kv_dim * 2)?;
            let d_v = refs.arena.alloc(t_draft * kv_dim * 2)?;
            let d_attn_out = refs.arena.alloc(t_draft * q_dim * 2)?;
            let d_o_local = refs.arena.alloc(t_draft * h * 2)?;
            let d_o_reduced = refs.arena.alloc(t_draft * h * 2)?;
            let ws_eager = refs.world_size.max(1) as usize;
            let desired_peer_elems = if ws_eager > 1
                && ws_eager <= 8
                && refs.aot.has_dflash_sum_peer_fp16()
            {
                ws_eager.saturating_mul(t_draft).saturating_mul(h)
            } else {
                0
            };
            let (d_peer_gather, peer_gather_cap_elems) =
                if desired_peer_elems > 0 && desired_peer_elems.saturating_mul(2) <= (16 << 20) {
                    (refs.arena.alloc(desired_peer_elems * 2)?, desired_peer_elems)
                } else {
                    (refs.arena.alloc(16)?, 0)
                };
            let d_gu = refs.arena.alloc(t_draft * (2 * inter_local) * 2)?;
            let d_act = refs.arena.alloc(t_draft * inter_local * 2)?;
            let max_k = h.max(q_dim).max(inter_local);
            let max_groups = (max_k / INT8_GROUP_SIZE).max(1);
            let d_act_q = refs.arena.alloc(if need_w8a8_scratch {
                (t_draft * max_k).max(16)
            } else {
                16
            })?;
            let d_act_s = refs.arena.alloc_typed::<f32>(if need_w8a8_scratch {
                (t_draft * max_groups).max(1)
            } else {
                1
            })?;
            let ws = refs.world_size.max(1) as usize;
            let d_scales_local = refs
                .arena
                .alloc_typed::<f32>(if use_sm75_transport { t_draft } else { 1 })?;
            let d_scales_gathered = refs.arena.alloc_typed::<f32>(
                if use_sm75_transport && ws > 1 {
                    t_draft * ws
                } else {
                    1
                },
            )?;
            let d_scales_shared = refs.arena.alloc_typed::<f32>(
                if use_sm75_transport && ws > 1 {
                    t_draft
                } else {
                    1
                },
            )?;
            let d_mask = if batch_size > 1 {
                Some(refs.arena.alloc(m_mask * h * 2)?)
            } else {
                None
            };
            let d_h_sel = refs.arena.alloc(m_mask * selector.rank_local * 2)?;
            let lm_chunk = m_mask.min(DFLASH2_LM_HEAD_CHUNK_ROWS).max(1);
            let d_lm_logits = refs.arena.alloc(lm_chunk * vocab_local * 2)?;
            let d_topk_packed = refs.arena.alloc_typed::<i32>(total_topk_packed_elems)?;

            let rows_per_seq = 1 + (k_steps - 1) * top_k;
            let total_edge_in_i32 = align4(batch_size) + align4(m_mask * top_k) + m_mask;
            let total_edge_elems = batch_size * rows_per_seq * top_k + m_mask * top_k;
            let d_edge_in = refs.arena.alloc_typed::<i32>(total_edge_in_i32)?;
            let d_edge_out = refs.arena.alloc_typed::<f32>(total_edge_elems)?;

            let d_draft_ids = d_draft_meta.as_ptr() as *const i32;
            let d_topk_ids = d_topk_packed.as_mut_ptr() as *mut i32;
            let d_topk_vals =
                unsafe { (d_topk_packed.as_mut_ptr() as *mut f32).add(off_topk_vals_elems) };
            let bufs = DFlash2DraftBufs {
                d_draft_ids,
                d_draft_pos: unsafe { d_draft_ids.add(off_pos) },
                d_seq_slots: unsafe { d_draft_ids.add(off_slots) },
                d_ctx_lens: unsafe { d_draft_ids.add(off_ctx) },
                d_x_f16: d_x_f16.as_mut_ptr(),
                d_res_f32: d_res_f32.as_mut_ptr() as *mut f32,
                d_h_f16: d_h_f16.as_mut_ptr(),
                d_h_f32: d_h_f32.as_mut_ptr(),
                d_delta_both: d_delta_both.as_mut_ptr(),
                d_conv_in: d_conv_in.as_mut_ptr(),
                d_qkv: d_qkv.as_mut_ptr(),
                d_q: d_q.as_mut_ptr(),
                d_k: d_k.as_mut_ptr(),
                d_v: d_v.as_mut_ptr(),
                d_attn_out: d_attn_out.as_mut_ptr(),
                d_o_local: d_o_local.as_mut_ptr(),
                d_o_reduced: d_o_reduced.as_mut_ptr(),
                d_peer_gather: d_peer_gather.as_mut_ptr(),
                peer_gather_cap_elems,
                d_gu: d_gu.as_mut_ptr(),
                d_act: d_act.as_mut_ptr(),
                d_act_q: d_act_q.as_mut_ptr() as *mut i8,
                d_act_s: d_act_s.as_mut_ptr() as *mut f32,
                d_scales_local: d_scales_local.as_mut_ptr() as *mut f32,
                d_scales_gathered: d_scales_gathered.as_mut_ptr() as *mut f32,
                d_scales_shared: d_scales_shared.as_mut_ptr() as *mut f32,
                d_mask: d_mask.map_or(std::ptr::null_mut(), |s| s.as_mut_ptr()),
                d_h_sel: d_h_sel.as_mut_ptr(),
                d_lm_logits: d_lm_logits.as_mut_ptr(),
                d_topk_ids,
                d_topk_vals,
            };

            unsafe {
                dma_guard.arm();
                refs.runtime.memcpy_h2d_async(
                    d_draft_meta.as_mut_ptr(),
                    &staging.draft_meta.as_slice()[..total_meta_bytes],
                    refs.stream,
                )?;
                launch_draft_propose_ops(
                    refs,
                    num_sms,
                    decode_w8a8,
                    humming_locks,
                    qkv_split_tbl,
                    cfg,
                    layers,
                    kv_rings,
                    selector,
                    final_norm,
                    mask_embedding,
                    shared_lm_head,
                    shared_target_lm_head,
                    shared_nvfp4_embed,
                    q_h,
                    kv_h,
                    inter_local,
                    rotary_dim,
                    use_sm75_transport,
                    mlp_accum_limit,
                    batch_size,
                    block_size,
                    k_steps,
                    eff_top_k,
                    vocab_local,
                    bufs,
                )?;
            }

            finish_topk_and_all_edges(
                refs,
                cfg,
                selector,
                staging,
                dma_guard,
                bonus_tokens,
                batch_size,
                k_steps,
                top_k,
                eff_top_k,
                off_topk_vals_elems,
                total_topk_packed_elems,
                d_h_sel.as_ptr(),
                d_topk_packed.as_ptr(),
                d_edge_in.as_mut_ptr(),
                d_edge_out.as_mut_ptr(),
            )
        })(refs, staging, &mut dma_guard);

        drop(dma_guard);
        refs.arena.restore(step_mark);
        result
    }
}

