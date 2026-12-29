//! Shared context/draft workspaces, CUDA Graph bindings, and graph-capturable launch routines.

use super::*;

pub(super) struct DFlash2SharedCtxWorkspace {
    pub(super) stream_raw: usize,
    pub(super) max_cap: usize,
    pub(super) has_w8a8_scratch: bool,
    pub(super) d_aux_in: DeviceBuffer, // FP16 [max_cap, fc_in]
    pub(super) d_meta: DeviceBuffer,   // packed I32 [pos[align4(max_cap)], ring_slots[align4(max_cap)]]
    pub(super) d_proj: DeviceBuffer,   // FP16 [max_cap, H]
    pub(super) d_norm: DeviceBuffer,   // FP16 [max_cap, H]
    pub(super) d_kv: DeviceBuffer,     // FP16 [max_cap, kv_proj_out_dim] (2*kv_dim or q_dim+2*kv_dim for NVFP4)
    pub(super) d_k: DeviceBuffer,      // FP16 [max_cap, kv_dim]
    pub(super) d_v: DeviceBuffer,      // FP16 [max_cap, kv_dim]
    pub(super) d_act_q: DeviceBuffer,  // INT8 [max_cap, max(fc_in, H)] (16 B dummy when FP16/W8A16 only)
    pub(super) d_act_s: DeviceBuffer,  // FP32 [max_cap, max(fc_in, H) / 128]
}

impl DFlash2SharedCtxWorkspace {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn new(
        runtime: &Arc<CudaRuntime>,
        stream: &CudaStream,
        max_cap: usize,
        fc_in: usize,
        h: usize,
        kv_dim: usize,
        kv_proj_out_dim: usize,
        need_w8a8_scratch: bool,
    ) -> Result<Self> {
        let cap = max_cap.max(DFLASH2_CTX_GRAPH_MAX_TOKENS);
        let total_meta_i32 = align4(cap) * 2;
        let mut d_aux_in = runtime.alloc_device((cap * fc_in * 2).max(16))?;
        // Ensure padding rows start with clean finite zeros.
        d_aux_in.zero_async(stream)?;
        let d_meta = runtime.alloc_device((total_meta_i32 * 4).max(16))?;
        let d_proj = runtime.alloc_device((cap * h * 2).max(16))?;
        let d_norm = runtime.alloc_device((cap * h * 2).max(16))?;
        let d_kv = runtime.alloc_device((cap * kv_proj_out_dim.max(2 * kv_dim) * 2).max(16))?;
        let d_k = runtime.alloc_device((cap * kv_dim * 2).max(16))?;
        let d_v = runtime.alloc_device((cap * kv_dim * 2).max(16))?;
        let max_k = fc_in.max(h);
        let max_groups = (max_k / INT8_GROUP_SIZE).max(1);
        let d_act_q = runtime.alloc_device(if need_w8a8_scratch {
            (cap * max_k).max(16)
        } else {
            16
        })?;
        let d_act_s = runtime.alloc_device(if need_w8a8_scratch {
            (cap * max_groups * 4).max(16)
        } else {
            16
        })?;
        Ok(Self {
            stream_raw: stream.raw() as usize,
            max_cap: cap,
            has_w8a8_scratch: need_w8a8_scratch,
            d_aux_in,
            d_meta,
            d_proj,
            d_norm,
            d_kv,
            d_k,
            d_v,
            d_act_q,
            d_act_s,
        })
    }

    #[inline]
    pub(super) fn can_host(&self, stream_raw: usize, cap: usize, need_w8a8_scratch: bool) -> bool {
        self.stream_raw == stream_raw
            && cap <= self.max_cap
            && (!need_w8a8_scratch || self.has_w8a8_scratch)
    }

    #[inline]
    pub(super) fn vram_bytes(&self) -> u64 {
        (self.d_aux_in.len()
            + self.d_meta.len()
            + self.d_proj.len()
            + self.d_norm.len()
            + self.d_kv.len()
            + self.d_k.len()
            + self.d_v.len()
            + self.d_act_q.len()
            + self.d_act_s.len()) as u64
    }
}

/// Lightweight per-`cap` CUDA Graph record sharing [`DFlash2SharedCtxWorkspace`] (0 duplicate VRAM).
pub(super) struct DFlash2CtxGraphRecord {
    pub(super) graph: Mutex<ThreadLocalCudaGraph>,
    pub(super) warmed_up: bool,
    pub(super) captured: bool,
    pub(super) capture_failed: bool,
}

impl DFlash2CtxGraphRecord {
    pub(super) fn new(runtime: &Arc<CudaRuntime>, cap: usize) -> Self {
        Self {
            graph: Mutex::new(ThreadLocalCudaGraph::new(
                Arc::clone(runtime),
                vec![cap as u32],
            )),
            warmed_up: false,
            captured: false,
            capture_failed: false,
        }
    }
}

/// External runtime pointer bindings baked into the shared DFlash2 draft CUDA Graph workspace.
/// If any external binding changes across steps, records are cleared and the workspace rebinds.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) struct DFlash2DraftGraphBindings {
    pub(super) stream_raw: usize,
    pub(super) embed_tokens_tp: usize,
    pub(super) embed_scale_addr: usize,
    pub(super) embed_is_nvfp4: bool,
    pub(super) lm_head_tp: usize,
    pub(super) lm_head_scale: usize,
    pub(super) lm_head_scale2: usize,
    pub(super) lm_head_mode: u8,
    pub(super) vocab_start: u32,
    pub(super) vocab_end: u32,
    pub(super) world_size: u32,
    pub(super) p2p_staging_addr: u64,
}

/// Raw device pointer bundle shared by both CUDA Graph capture/replay and eager execution
/// of the 5-layer DFlash2 draft + `h_sel` + `lm_head_tp` + `topk_vocab_fp16` body.
#[derive(Clone, Copy)]
pub(super) struct DFlash2DraftBufs {
    pub(super) d_draft_ids: *const i32,
    pub(super) d_draft_pos: *const i32,
    pub(super) d_seq_slots: *const i32,
    pub(super) d_ctx_lens: *const i32,
    pub(super) d_x_f16: *mut c_void,
    pub(super) d_res_f32: *mut f32,
    pub(super) d_h_f16: *mut c_void,
    pub(super) d_h_f32: *mut c_void,
    pub(super) d_delta_both: *mut c_void,
    pub(super) d_conv_in: *mut c_void,
    pub(super) d_qkv: *mut c_void,
    pub(super) d_q: *mut c_void,
    pub(super) d_k: *mut c_void,
    pub(super) d_v: *mut c_void,
    pub(super) d_attn_out: *mut c_void,
    pub(super) d_o_local: *mut c_void,
    pub(super) d_o_reduced: *mut c_void,
    pub(super) d_peer_gather: *mut c_void,
    pub(super) peer_gather_cap_elems: usize,
    pub(super) d_gu: *mut c_void,
    pub(super) d_act: *mut c_void,
    pub(super) d_act_q: *mut i8,
    pub(super) d_act_s: *mut f32,
    pub(super) d_scales_local: *mut f32,
    pub(super) d_scales_gathered: *mut f32,
    pub(super) d_scales_shared: *mut f32,
    pub(super) d_mask: *mut c_void,
    pub(super) d_h_sel: *mut c_void,
    pub(super) d_lm_logits: *mut c_void,
    pub(super) d_topk_ids: *mut i32,
    pub(super) d_topk_vals: *mut f32,
}

/// Single `pr/07` shared fixed-address GPU workspace backing ALL `(batch_size, block_size)`
/// DFlash2 draft CUDA Graphs across widths `1/2/3/5/8/16` and batches `B=1..4..16` with
/// ZERO per-width VRAM duplication (eliminates up to 17x redundant scratch allocations!).
pub(super) struct DFlash2SharedDraftWorkspace {
    pub(super) bindings: DFlash2DraftGraphBindings,
    pub(super) cap_batch: usize,
    pub(super) cap_t_draft: usize,
    pub(super) cap_m_mask: usize,
    pub(super) cap_meta_i32: usize,
    pub(super) cap_topk_packed_elems: usize,
    pub(super) cap_edge_in_i32: usize,
    pub(super) cap_edge_elems: usize,
    pub(super) has_w8a8_scratch: bool,
    pub(super) d_draft_meta: DeviceBuffer,
    pub(super) d_x_f16: DeviceBuffer,
    pub(super) d_res_f32: DeviceBuffer,
    pub(super) d_h_f16: DeviceBuffer,
    pub(super) d_h_f32: DeviceBuffer,
    pub(super) d_delta_both: DeviceBuffer,
    pub(super) d_conv_in: DeviceBuffer,
    pub(super) d_qkv: DeviceBuffer,
    pub(super) d_q: DeviceBuffer,
    pub(super) d_k: DeviceBuffer,
    pub(super) d_v: DeviceBuffer,
    pub(super) d_attn_out: DeviceBuffer,
    pub(super) d_o_local: DeviceBuffer,
    pub(super) d_o_reduced: DeviceBuffer,
    pub(super) d_peer_gather: DeviceBuffer,
    pub(super) peer_gather_cap_elems: usize,
    pub(super) d_gu: DeviceBuffer,
    pub(super) d_act: DeviceBuffer,
    pub(super) d_act_q: DeviceBuffer,
    pub(super) d_act_s: DeviceBuffer,
    pub(super) d_scales_local: DeviceBuffer,
    pub(super) d_scales_gathered: DeviceBuffer,
    pub(super) d_scales_shared: DeviceBuffer,
    pub(super) d_mask: DeviceBuffer,
    pub(super) d_h_sel: DeviceBuffer,
    pub(super) d_lm_logits: DeviceBuffer,
    pub(super) d_topk_packed: DeviceBuffer,
    pub(super) d_edge_in: DeviceBuffer,
    pub(super) d_edge_out: DeviceBuffer,
}

impl DFlash2SharedDraftWorkspace {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn new(
        runtime: &Arc<CudaRuntime>,
        bindings: DFlash2DraftGraphBindings,
        cap_batch: usize,
        cap_block_size: usize,
        cap_k_steps: usize,
        h: usize,
        q_dim: usize,
        kv_dim: usize,
        conv_both_dim: usize,
        inter_local: usize,
        rank_local: usize,
        vocab_local: usize,
        top_k: usize,
        eff_top_k: usize,
        use_sm75_transport: bool,
        need_w8a8_scratch: bool,
    ) -> Result<Self> {
        let cb = cap_batch.max(1);
        let cblk = cap_block_size.max(2);
        let ck = cap_k_steps.max(1);
        let cap_t_draft = cb * cblk;
        let cap_m_mask = cb * ck;

        // Packed `[ids(align4(T)), pos(align4(T)), slots(align4(B)), ctx(align4(B)), anchors(align4(B))]`
        let cap_meta_i32 = align4(cap_t_draft) * 2 + align4(cb) * 3;

        let topk_elems = cap_m_mask * eff_top_k.max(1);
        let cap_topk_packed_elems = align4(topk_elems) + topk_elems;
        let lm_chunk = cap_m_mask.min(DFLASH2_LM_HEAD_CHUNK_ROWS).max(1);

        let rows_per_seq = 1 + ck.saturating_sub(1) * top_k.max(1);
        // Layout: `[anchor_ids(align4(B)), out_cand_ids(align4(M*K)), out_draft_tokens(M)]`
        let cap_edge_in_i32 = align4(cb) + align4(cap_m_mask * top_k.max(1)) + cap_m_mask;
        // Layout: `[edges_f32(B * rows_per_seq * K), unary_f32(M * K)]` for `§11s` in-graph selector!
        let cap_edge_elems = cb * rows_per_seq * top_k.max(1) + cap_m_mask * top_k.max(1);

        let ws = bindings.world_size.max(1) as usize;
        let max_k = h.max(q_dim).max(inter_local);
        let max_groups = (max_k / INT8_GROUP_SIZE).max(1);
        let desired_peer_elems = if ws > 1 && ws <= 8 {
            ws.saturating_mul(cap_t_draft).saturating_mul(h)
        } else {
            0
        };
        let (d_peer_gather, peer_gather_cap_elems) =
            if desired_peer_elems > 0 && desired_peer_elems.saturating_mul(2) <= (16 << 20) {
                (
                    runtime.alloc_device(desired_peer_elems * 2)?,
                    desired_peer_elems,
                )
            } else {
                (runtime.alloc_device(16)?, 0)
            };

        Ok(Self {
            bindings,
            cap_batch: cb,
            cap_t_draft,
            cap_m_mask,
            cap_meta_i32,
            cap_topk_packed_elems,
            cap_edge_in_i32,
            cap_edge_elems,
            has_w8a8_scratch: need_w8a8_scratch,
            d_draft_meta: runtime.alloc_device((cap_meta_i32 * 4).max(16))?,
            d_x_f16: runtime.alloc_device((cap_t_draft * h * 2).max(16))?,
            d_res_f32: runtime.alloc_device((cap_t_draft * h * 4).max(16))?,
            d_h_f16: runtime.alloc_device((cap_t_draft * h * 2).max(16))?,
            d_h_f32: runtime.alloc_device((cap_t_draft * h * 4).max(16))?,
            d_delta_both: runtime.alloc_device((cap_t_draft * conv_both_dim * 2).max(16))?,
            d_conv_in: runtime.alloc_device((cap_t_draft * h * 2).max(16))?,
            d_qkv: runtime.alloc_device((cap_t_draft * (q_dim + 2 * kv_dim) * 2).max(16))?,
            d_q: runtime.alloc_device((cap_t_draft * q_dim * 2).max(16))?,
            d_k: runtime.alloc_device((cap_t_draft * kv_dim * 2).max(16))?,
            d_v: runtime.alloc_device((cap_t_draft * kv_dim * 2).max(16))?,
            d_attn_out: runtime.alloc_device((cap_t_draft * q_dim * 2).max(16))?,
            d_o_local: runtime.alloc_device((cap_t_draft * h * 2).max(16))?,
            d_o_reduced: runtime.alloc_device((cap_t_draft * h * 2).max(16))?,
            d_peer_gather,
            peer_gather_cap_elems,
            d_gu: runtime.alloc_device((cap_t_draft * (2 * inter_local) * 2).max(16))?,
            d_act: runtime.alloc_device((cap_t_draft * inter_local * 2).max(16))?,
            d_act_q: runtime.alloc_device(if need_w8a8_scratch {
                (cap_t_draft * max_k).max(16)
            } else {
                16
            })?,
            d_act_s: runtime.alloc_device(if need_w8a8_scratch {
                (cap_t_draft * max_groups * 4).max(16)
            } else {
                16
            })?,
            d_scales_local: runtime.alloc_device(if use_sm75_transport {
                (cap_t_draft * 4).max(16)
            } else {
                16
            })?,
            d_scales_gathered: runtime.alloc_device(if use_sm75_transport && ws > 1 {
                (cap_t_draft * ws * 4).max(16)
            } else {
                16
            })?,
            d_scales_shared: runtime.alloc_device(if use_sm75_transport && ws > 1 {
                (cap_t_draft * 4).max(16)
            } else {
                16
            })?,
            d_mask: runtime.alloc_device((cap_m_mask * h * 2).max(16))?,
            d_h_sel: runtime.alloc_device((cap_m_mask * rank_local * 2).max(16))?,
            d_lm_logits: runtime.alloc_device((lm_chunk * vocab_local * 2).max(16))?,
            d_topk_packed: runtime.alloc_device((cap_topk_packed_elems * 4).max(16))?,
            d_edge_in: runtime.alloc_device((cap_edge_in_i32 * 4).max(16))?,
            d_edge_out: runtime.alloc_device((cap_edge_elems * 4).max(16))?,
        })
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn can_host(
        &self,
        bindings: DFlash2DraftGraphBindings,
        batch_size: usize,
        t_draft: usize,
        m_mask: usize,
        total_meta_i32: usize,
        total_topk_packed_elems: usize,
        total_edge_in_i32: usize,
        total_edge_elems: usize,
        need_w8a8_scratch: bool,
    ) -> bool {
        self.bindings == bindings
            && batch_size <= self.cap_batch
            && t_draft <= self.cap_t_draft
            && m_mask <= self.cap_m_mask
            && total_meta_i32 <= self.cap_meta_i32
            && total_topk_packed_elems <= self.cap_topk_packed_elems
            && total_edge_in_i32 <= self.cap_edge_in_i32
            && total_edge_elems <= self.cap_edge_elems
            && (!need_w8a8_scratch || self.has_w8a8_scratch)
    }

    #[inline]
    pub(super) fn vram_bytes(&self) -> u64 {
        (self.d_draft_meta.len()
            + self.d_x_f16.len()
            + self.d_res_f32.len()
            + self.d_h_f16.len()
            + self.d_h_f32.len()
            + self.d_delta_both.len()
            + self.d_conv_in.len()
            + self.d_qkv.len()
            + self.d_q.len()
            + self.d_k.len()
            + self.d_v.len()
            + self.d_attn_out.len()
            + self.d_o_local.len()
            + self.d_o_reduced.len()
            + self.d_peer_gather.len()
            + self.d_gu.len()
            + self.d_act.len()
            + self.d_act_q.len()
            + self.d_act_s.len()
            + self.d_scales_local.len()
            + self.d_scales_gathered.len()
            + self.d_scales_shared.len()
            + self.d_mask.len()
            + self.d_h_sel.len()
            + self.d_lm_logits.len()
            + self.d_topk_packed.len()
            + self.d_edge_in.len()
            + self.d_edge_out.len()) as u64
    }

    #[inline]
    pub(super) fn as_bufs(
        &self,
        off_pos: usize,
        off_slots: usize,
        off_ctx: usize,
        off_topk_vals_elems: usize,
    ) -> DFlash2DraftBufs {
        let d_draft_ids = self.d_draft_meta.as_ptr() as *const i32;
        let d_topk_ids = self.d_topk_packed.raw_mut_ptr() as *mut i32;
        let d_topk_vals =
            unsafe { (self.d_topk_packed.raw_mut_ptr() as *mut f32).add(off_topk_vals_elems) };
        DFlash2DraftBufs {
            d_draft_ids,
            d_draft_pos: unsafe { d_draft_ids.add(off_pos) },
            d_seq_slots: unsafe { d_draft_ids.add(off_slots) },
            d_ctx_lens: unsafe { d_draft_ids.add(off_ctx) },
            d_x_f16: self.d_x_f16.raw_mut_ptr(),
            d_res_f32: self.d_res_f32.raw_mut_ptr() as *mut f32,
            d_h_f16: self.d_h_f16.raw_mut_ptr(),
            d_h_f32: self.d_h_f32.raw_mut_ptr(),
            d_delta_both: self.d_delta_both.raw_mut_ptr(),
            d_conv_in: self.d_conv_in.raw_mut_ptr(),
            d_qkv: self.d_qkv.raw_mut_ptr(),
            d_q: self.d_q.raw_mut_ptr(),
            d_k: self.d_k.raw_mut_ptr(),
            d_v: self.d_v.raw_mut_ptr(),
            d_attn_out: self.d_attn_out.raw_mut_ptr(),
            d_o_local: self.d_o_local.raw_mut_ptr(),
            d_o_reduced: self.d_o_reduced.raw_mut_ptr(),
            d_peer_gather: self.d_peer_gather.raw_mut_ptr(),
            peer_gather_cap_elems: self.peer_gather_cap_elems,
            d_gu: self.d_gu.raw_mut_ptr(),
            d_act: self.d_act.raw_mut_ptr(),
            d_act_q: self.d_act_q.raw_mut_ptr() as *mut i8,
            d_act_s: self.d_act_s.raw_mut_ptr() as *mut f32,
            d_scales_local: self.d_scales_local.raw_mut_ptr() as *mut f32,
            d_scales_gathered: self.d_scales_gathered.raw_mut_ptr() as *mut f32,
            d_scales_shared: self.d_scales_shared.raw_mut_ptr() as *mut f32,
            d_mask: self.d_mask.raw_mut_ptr(),
            d_h_sel: self.d_h_sel.raw_mut_ptr(),
            d_lm_logits: self.d_lm_logits.raw_mut_ptr(),
            d_topk_ids,
            d_topk_vals,
        }
    }
}

/// Lightweight per-`(batch_size, block_size)` CUDA Graph record referencing the single shared
/// [`DFlash2SharedDraftWorkspace`] (0 duplicate VRAM across widths `1/2/3/5/8/16`).
pub(super) struct DFlash2DraftGraphRecord {
    pub(super) graph: Mutex<ThreadLocalCudaGraph>,
    pub(super) selector_in_graph: bool,
    pub(super) selector_path_mode: i32,
    pub(super) warmed_up: bool,
    pub(super) captured: bool,
    pub(super) capture_failed: bool,
}

impl DFlash2DraftGraphRecord {
    pub(super) fn new(
        runtime: &Arc<CudaRuntime>,
        graph_key: usize,
        selector_in_graph: bool,
        selector_path_mode: i32,
    ) -> Self {
        Self {
            graph: Mutex::new(ThreadLocalCudaGraph::new(
                Arc::clone(runtime),
                vec![graph_key as u32],
            )),
            selector_in_graph,
            selector_path_mode,
            warmed_up: false,
            captured: false,
            capture_failed: false,
        }
    }
}

/// Returns `true` when `sm75_p2p_spec_selector_graph` can be chained directly inside the single
/// captured `B=1..4` DFlash-2 draft CUDA Graph (eliminating Sync #1, both CPU TP barriers, and
/// the second H2D transfer for Qwen4 `DFlash2-7` and Muse `DFlash-2`).
#[inline]
pub(super) fn can_inline_p2p_spec_selector_graph(
    refs: &SpecRuntimeRefs<'_>,
    selector: &DFlash2CandidateSelectorWeights,
    batch_size: usize,
    k_steps: usize,
    top_k: usize,
    eff_top_k: usize,
) -> bool {
    let ws = refs.world_size.max(1) as usize;
    if refs.runtime.backend() != CudaBackend::RealCuda
        || !refs.aot.has_p2p_spec_selector_graph()
        || batch_size == 0
        || batch_size > SPEC_DEVICE_CHAIN_MAX_BATCH
        || k_steps == 0
        || k_steps > 16
        || top_k == 0
        || top_k > 16
        || eff_top_k == 0
        || eff_top_k > 16
        || selector.rank_local == 0
        || selector.codebook_vocab == 0
        || ws > 8
    {
        return false;
    }
    if ws > 1 {
        let m_mask = batch_size * k_steps;
        let rows_per_seq = 1 + k_steps.saturating_sub(1) * top_k;
        let total_edges = batch_size * rows_per_seq * top_k;
        let need_u64_fp16 = ((m_mask * eff_top_k + 1) & !1) * 4;
        let need_f32_fp16 = ((total_edges + 3) & !3) * 2;
        refs.p2p_buffers.is_some_and(|p| {
            p.peers_initialized && p.max_elems >= need_u64_fp16.max(need_f32_fp16)
        })
    } else {
        true
    }
}

/// Pure GPU context-KV projection + ring-store kernel sequence (ZERO host allocs, ZERO arena
/// allocs, ZERO syncs — 100% CUDA Graph capture safe).
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn launch_ctx_kv_ops(
    refs: &SpecRuntimeRefs<'_>,
    num_sms: u32,
    decode_w8a8: bool,
    humming_locks: *mut i32,
    qkv_split_tbl: &FusedSplit3Table,
    use_sm75_transport: bool,
    fc_weight: &DFlash2LinearWeight,
    hidden_norm: &DeviceBuffer,
    layers: &[DFlash2LayerWeights],
    kv_rings: &[DFlash2KvRingLayer],
    d_aux_in: *const c_void,
    d_pos: *const i32,
    d_ring_slots: *const i32,
    d_ctx_proj: *mut c_void,
    d_ctx_norm: *mut c_void,
    d_kv: *mut c_void,
    d_k: *mut c_void,
    d_v: *mut c_void,
    d_act_q: *mut i8,
    d_act_s: *mut f32,
    num_tokens: usize,
    h: usize,
    fc_in: usize,
    q_dim: usize,
    kv_h: usize,
    hd: usize,
    eps: f32,
    rotary_dim: i32,
    rope_theta: f32,
) -> Result<()> {
    let kv_dim = kv_h * hd;
    // 1. `fc(d_aux_in)` `[num_tokens, fc_in] -> [num_tokens, H]`
    dflash2_linear_auto(
        refs,
        num_sms,
        decode_w8a8,
        humming_locks,
        num_tokens,
        h,
        fc_in,
        d_aux_in,
        d_act_q,
        d_act_s,
        fc_weight,
        d_ctx_proj,
    )?;

    // 2. `hidden_norm` + optional 1x shared DynamicGroup128 quant reused across all 5 layers' KV
    //    (used when `num_tokens > 8`, `decode_w8a8`, or SM75 Transposed TC INT8 IMMA on `M in 2..=8`).
    let tc_min_m = transposed_tc_int8_min_m(decode_w8a8);
    let use_w8a8_path = num_tokens > 8
        || decode_w8a8
        || (num_tokens >= tc_min_m && num_tokens <= 8 && refs.aot.has_transposed_tc_gemm());
    let all_kv_w8a8 =
        use_w8a8_path && !layers.is_empty() && layers.iter().all(|l| l.qkv.all_kv_w8a8());
    let any_kv_w8a8 = use_w8a8_path && layers.iter().any(|l| l.qkv.any_kv_w8a8());
    if !use_sm75_transport && all_kv_w8a8 && (h % INT8_GROUP_SIZE) == 0 {
        refs.aot.rmsnorm_to_int8_g128(
            d_ctx_proj as *const c_void,
            hidden_norm.as_ptr(),
            d_act_q,
            d_act_s,
            num_tokens as i32,
            h as i32,
            eps,
            0,
            refs.stream.raw(),
        )?;
    } else {
        dflash2_residual_rmsnorm(
            refs,
            use_sm75_transport,
            d_ctx_proj as *const c_void,
            std::ptr::null(),
            hidden_norm.as_ptr(),
            d_ctx_norm,
            std::ptr::null_mut(),
            num_tokens as i64,
            h as i32,
            eps,
            0,
            1.0,
        )?;
        if any_kv_w8a8 {
            refs.aot.quantize_dynamic_group128_fp16_to_int8(
                d_ctx_norm as *const c_void,
                d_act_q,
                d_act_s,
                num_tokens as i32,
                h as i32,
                refs.stream.raw(),
            )?;
        }
    }

    // 3. Per-layer fused `kv_proj` / `qkv_proj` (NVFP4) / split `k_proj`+`v_proj` -> plain `k_norm` -> NeoX RoPE -> KV ring store
    //    (`attention_value_scale` is applied linearly in FP32 inside `swa_attn_scaled`!)
    for (l, layer) in layers.iter().enumerate() {
        match &layer.qkv {
            DFlash2QkvWeights::FusedNvfp4 { qkv_proj } => {
                dflash2_linear_prequant(
                    refs,
                    num_sms,
                    decode_w8a8,
                    humming_locks,
                    num_tokens,
                    q_dim + 2 * kv_dim,
                    h,
                    d_ctx_norm as *const c_void,
                    d_act_q as *const i8,
                    d_act_s as *const f32,
                    qkv_proj,
                    d_kv,
                )?;
                qkv_split_tbl.split_kv_only_fp16(
                    refs.aot,
                    refs.runtime,
                    refs.stream,
                    d_kv as *const c_void,
                    d_k,
                    d_v,
                    num_tokens,
                )?;
            }
            DFlash2QkvWeights::FusedInt8 { kv_proj, .. } => {
                dflash2_linear_prequant(
                    refs,
                    num_sms,
                    decode_w8a8,
                    humming_locks,
                    num_tokens,
                    2 * kv_dim,
                    h,
                    d_ctx_norm as *const c_void,
                    d_act_q as *const i8,
                    d_act_s as *const f32,
                    kv_proj,
                    d_kv,
                )?;
                refs.aot.qsa_split_qgate_fp16(
                    d_kv as *const c_void,
                    d_k,
                    d_v,
                    num_tokens as i64,
                    1,
                    kv_dim as i32,
                    refs.stream.raw(),
                )?;
            }
            DFlash2QkvWeights::Split { k_proj, v_proj, .. } => {
                dflash2_linear_prequant(
                    refs,
                    num_sms,
                    decode_w8a8,
                    humming_locks,
                    num_tokens,
                    kv_dim,
                    h,
                    d_ctx_norm as *const c_void,
                    d_act_q as *const i8,
                    d_act_s as *const f32,
                    k_proj,
                    d_k,
                )?;
                dflash2_linear_prequant(
                    refs,
                    num_sms,
                    decode_w8a8,
                    humming_locks,
                    num_tokens,
                    kv_dim,
                    h,
                    d_ctx_norm as *const c_void,
                    d_act_q as *const i8,
                    d_act_s as *const f32,
                    v_proj,
                    d_v,
                )?;
            }
        }
        refs.aot.qk_rmsnorm_fp16(
            d_k,
            layer.k_norm.as_ptr(),
            num_tokens as i64,
            kv_h as i32,
            hd as i32,
            eps,
            0,
            refs.stream.raw(),
        )?;
        refs.aot.qsa_neox_partial_rope_fp16(
            std::ptr::null_mut(),
            d_k,
            d_pos,
            num_tokens as i64,
            0,
            kv_h as i32,
            hd as i32,
            rotary_dim,
            rope_theta,
            refs.stream.raw(),
        )?;
        refs.aot.dflash2_kv_ring_store_fp16(
            d_k as *const c_void,
            d_v as *const c_void,
            d_ring_slots,
            kv_rings[l].k_ring.raw_mut_ptr(),
            kv_rings[l].v_ring.raw_mut_ptr(),
            num_tokens as i32,
            kv_h as i32,
            hd as i32,
            refs.stream.raw(),
        )?;
    }
    Ok(())
}

/// Pure GPU 5-layer DFlash2 draft + `h_sel` + `lm_head_tp` + `topk_vocab_fp16` kernel sequence.
/// ZERO host allocations, ZERO arena allocations, ZERO syncs, ZERO NCCL — 100% CUDA Graph safe.
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn launch_draft_propose_ops(
    refs: &SpecRuntimeRefs<'_>,
    num_sms: u32,
    decode_w8a8: bool,
    humming_locks: *mut i32,
    qkv_split_tbl: &FusedSplit3Table,
    cfg: &DFlash2DraftConfig,
    layers: &[DFlash2LayerWeights],
    kv_rings: &[DFlash2KvRingLayer],
    selector: &DFlash2CandidateSelectorWeights,
    final_norm: &DeviceBuffer,
    mask_embedding: Option<&DeviceBuffer>,
    shared_lm_head: Option<&SharedLmHeadInt8>,
    shared_target_lm_head: Option<&SharedTargetLmHead>,
    shared_nvfp4_embed: Option<SharedTargetNvfp4Embed>,
    q_h: usize,
    kv_h: usize,
    inter_local: usize,
    rotary_dim: i32,
    use_sm75_transport: bool,
    mlp_accum_limit: f32,
    batch_size: usize,
    block_size: usize,
    k_steps: usize,
    eff_top_k: usize,
    vocab_local: usize,
    bufs: DFlash2DraftBufs,
) -> Result<()> {
    let t_draft = batch_size * block_size;
    let m_mask = batch_size * k_steps;
    let h = cfg.hidden_size;
    let hd = cfg.head_dim;
    let q_dim = q_h * hd;
    let kv_dim = kv_h * hd;
    let taps = cfg.conv_kernel_size;
    let group_size = cfg.conv_group_size;
    let conv_proj_dim = taps * (h / group_size);
    let conv_both_dim = 2 * conv_proj_dim;
    let eps = cfg.rms_norm_eps;
    let attn_scale = 1.0f32 / (hd as f32).sqrt();
    let causal_flag = if cfg.is_causal { 1i32 } else { 0i32 };
    let res_gain = if use_sm75_transport {
        DFLASH2_SM75_RESIDUAL_GAIN
    } else {
        1.0
    };
    let attn_out_scale = if use_sm75_transport {
        cfg.attention_value_scale / DFLASH2_SM75_RESIDUAL_GAIN
    } else {
        cfg.attention_value_scale
    };
    let mlp_prep_scale = if use_sm75_transport {
        1.0 / DFLASH2_SM75_ACTIVATION_GAIN
    } else {
        1.0
    };
    let mlp_finish_in_scale = if use_sm75_transport {
        1.0 / DFLASH2_SM75_RESIDUAL_GAIN
    } else {
        1.0
    };
    let d_delta_fin_ptr =
        (bufs.d_delta_both as *const u8).add(conv_proj_dim * 2) as *const c_void;

    // 1. Shared token embeddings -> `d_x_f16 [T_draft, H]` (Muse replicated NVFP4 table or
    //    vocab-parallel FP16 table reusing `d_o_local` scratch).
    if let Some(emb) = shared_nvfp4_embed {
        refs.aot.nvfp4_embedding_lookup_fp16(
            bufs.d_draft_ids,
            emb.w_packed_addr as *const c_void,
            emb.w_scale_fp8_addr as *const c_void,
            emb.w_scale2,
            bufs.d_x_f16,
            t_draft as i32,
            h as i32,
            i32::from(emb.apply_unit_rmsnorm),
            emb.rms_eps,
            refs.stream.raw(),
        )?;
    } else {
        dflash2_tp_embed_tokens_fp16_with_scratch(
            refs,
            bufs.d_draft_ids,
            bufs.d_o_local,
            bufs.d_x_f16,
            bufs.d_peer_gather,
            bufs.peer_gather_cap_elems,
            t_draft,
            h,
        )?;
    }

    // Optional dedicated mask embedding override (if shipped by checkpoint).
    if let Some(mask_emb) = mask_embedding {
        let row_bytes = h * 2;
        for b in 0..batch_size {
            for j in 1..block_size {
                let dst = (bufs.d_x_f16 as *mut u8).add((b * block_size + j) * row_bytes)
                    as *mut c_void;
                refs.runtime
                    .memcpy_d2d_async(dst, mask_emb.as_ptr(), row_bytes, refs.stream)?;
            }
        }
    }

    // Layer 0 input norm initializes FP32 residual (`residual_in = null`, `x_is_fp32 = 0`).
    dflash2_residual_rmsnorm(
        refs,
        use_sm75_transport,
        bufs.d_x_f16 as *const c_void,
        std::ptr::null(),
        layers[0].input_layernorm.as_ptr(),
        bufs.d_h_f16,
        bufs.d_res_f32,
        t_draft as i64,
        h as i32,
        eps,
        0,
        cfg.input_embedding_scale,
    )?;

    // 2. Execute all 5 DFlash2 decoder layers.
    for (l, layer) in layers.iter().enumerate() {
        if l > 0 {
            dflash2_residual_rmsnorm(
                refs,
                use_sm75_transport,
                bufs.d_h_f32 as *const c_void,
                bufs.d_res_f32 as *const f32,
                layer.input_layernorm.as_ptr(),
                bufs.d_h_f16,
                bufs.d_res_f32,
                t_draft as i64,
                h as i32,
                eps,
                1,
                res_gain,
            )?;
        }

        // --- Attention sublayer ---
        dflash2_linear_auto(
            refs,
            num_sms,
            decode_w8a8,
            humming_locks,
            t_draft,
            conv_both_dim,
            h,
            bufs.d_h_f16 as *const c_void,
            bufs.d_act_q,
            bufs.d_act_s,
            &layer.attn_conv.proj_both,
            bufs.d_delta_both,
        )?;
        refs.aot.dflash2_dynamic_grouped_conv_scaled_fp16(
            bufs.d_h_f16 as *const c_void,
            layer.attn_conv.base_prepare.as_ptr(),
            bufs.d_delta_both as *const c_void,
            std::ptr::null(),
            bufs.d_conv_in,
            t_draft as i32,
            block_size as i32,
            h as i32,
            taps as i32,
            group_size as i32,
            conv_both_dim as i32,
            0,
            1.0,
            1.0,
            refs.stream.raw(),
        )?;

        // Fused single-launch `qkv_proj [q_dim + 2*kv_dim, H]` + 128-bit `uint4` unpack
        // (Wave R1-B.2 INT8 or Contract C-006 Muse W4A16_NVFP4), or Split `q`/`k`/`v`.
        match &layer.qkv {
            DFlash2QkvWeights::FusedInt8 { qkv_proj, .. }
            | DFlash2QkvWeights::FusedNvfp4 { qkv_proj } => {
                dflash2_linear_auto(
                    refs,
                    num_sms,
                    decode_w8a8,
                    humming_locks,
                    t_draft,
                    q_dim + 2 * kv_dim,
                    h,
                    bufs.d_conv_in as *const c_void,
                    bufs.d_act_q,
                    bufs.d_act_s,
                    qkv_proj,
                    bufs.d_qkv,
                )?;
                qkv_split_tbl.split_fp16(
                    refs.aot,
                    refs.runtime,
                    refs.stream,
                    bufs.d_qkv as *const c_void,
                    bufs.d_q,
                    bufs.d_k,
                    bufs.d_v,
                    t_draft,
                )?;
            }
            DFlash2QkvWeights::Split {
                q_proj,
                k_proj,
                v_proj,
            } => {
                let tc_min_m = transposed_tc_int8_min_m(decode_w8a8);
                let any_qkv_w8a8 = (t_draft > 8
                    || decode_w8a8
                    || (t_draft >= tc_min_m && t_draft <= 8 && refs.aot.has_transposed_tc_gemm()))
                    && (q_proj.is_w8a8() || k_proj.is_w8a8() || v_proj.is_w8a8());
                if any_qkv_w8a8 {
                    refs.aot.quantize_dynamic_group128_fp16_to_int8(
                        bufs.d_conv_in as *const c_void,
                        bufs.d_act_q,
                        bufs.d_act_s,
                        t_draft as i32,
                        h as i32,
                        refs.stream.raw(),
                    )?;
                }
                dflash2_linear_prequant(
                    refs,
                    num_sms,
                    decode_w8a8,
                    humming_locks,
                    t_draft,
                    q_dim,
                    h,
                    bufs.d_conv_in as *const c_void,
                    bufs.d_act_q as *const i8,
                    bufs.d_act_s as *const f32,
                    q_proj,
                    bufs.d_q,
                )?;
                dflash2_linear_prequant(
                    refs,
                    num_sms,
                    decode_w8a8,
                    humming_locks,
                    t_draft,
                    kv_dim,
                    h,
                    bufs.d_conv_in as *const c_void,
                    bufs.d_act_q as *const i8,
                    bufs.d_act_s as *const f32,
                    k_proj,
                    bufs.d_k,
                )?;
                dflash2_linear_prequant(
                    refs,
                    num_sms,
                    decode_w8a8,
                    humming_locks,
                    t_draft,
                    kv_dim,
                    h,
                    bufs.d_conv_in as *const c_void,
                    bufs.d_act_q as *const i8,
                    bufs.d_act_s as *const f32,
                    v_proj,
                    bufs.d_v,
                )?;
            }
        }

        refs.aot.qk_rmsnorm_fp16(
            bufs.d_q,
            layer.q_norm.as_ptr(),
            t_draft as i64,
            q_h as i32,
            hd as i32,
            eps,
            0,
            refs.stream.raw(),
        )?;
        refs.aot.qk_rmsnorm_fp16(
            bufs.d_k,
            layer.k_norm.as_ptr(),
            t_draft as i64,
            kv_h as i32,
            hd as i32,
            eps,
            0,
            refs.stream.raw(),
        )?;
        refs.aot.qsa_neox_partial_rope_fp16(
            bufs.d_q,
            bufs.d_k,
            bufs.d_draft_pos,
            t_draft as i64,
            q_h as i32,
            kv_h as i32,
            hd as i32,
            rotary_dim,
            cfg.rope_theta,
            refs.stream.raw(),
        )?;

        let sink_ptr = layer
            .sink_bias
            .as_ref()
            .map_or(std::ptr::null(), |b| b.as_ptr() as *const f32);
        refs.aot.dflash2_swa_attn_scaled_fp16(
            bufs.d_q as *const c_void,
            bufs.d_k as *const c_void,
            bufs.d_v as *const c_void,
            kv_rings[l].k_ring.as_ptr(),
            kv_rings[l].v_ring.as_ptr(),
            bufs.d_seq_slots,
            bufs.d_ctx_lens,
            sink_ptr,
            bufs.d_attn_out,
            batch_size as i32,
            block_size as i32,
            q_h as i32,
            kv_h as i32,
            hd as i32,
            cfg.sliding_window as i32,
            causal_flag,
            attn_scale,
            attn_out_scale,
            refs.stream.raw(),
        )?;

        dflash2_linear_auto(
            refs,
            num_sms,
            decode_w8a8,
            humming_locks,
            t_draft,
            h,
            q_dim,
            bufs.d_attn_out as *const c_void,
            bufs.d_act_q,
            bufs.d_act_s,
            &layer.o_proj,
            bufs.d_o_local,
        )?;
        dflash2_p2p_allreduce_fp16(
            refs,
            bufs.d_o_local as *const c_void,
            bufs.d_o_reduced,
            bufs.d_peer_gather,
            bufs.peer_gather_cap_elems,
            t_draft,
            h,
        )?;

        refs.aot.dflash2_dynamic_grouped_conv_scaled_fp16(
            bufs.d_o_reduced as *const c_void,
            layer.attn_conv.base_finish.as_ptr(),
            d_delta_fin_ptr,
            std::ptr::null(),
            bufs.d_h_f32,
            t_draft as i32,
            block_size as i32,
            h as i32,
            taps as i32,
            group_size as i32,
            conv_both_dim as i32,
            1, // FP32 output for SM75 range-preserving residual transport
            1.0,
            1.0,
            refs.stream.raw(),
        )?;

        // --- Post-attention residual RMSNorm ---
        dflash2_residual_rmsnorm(
            refs,
            use_sm75_transport,
            bufs.d_h_f32 as *const c_void,
            bufs.d_res_f32 as *const f32,
            layer.post_attention_layernorm.as_ptr(),
            bufs.d_h_f16,
            bufs.d_res_f32,
            t_draft as i64,
            h as i32,
            eps,
            1,
            res_gain,
        )?;

        // --- MLP sublayer ---
        dflash2_linear_auto(
            refs,
            num_sms,
            decode_w8a8,
            humming_locks,
            t_draft,
            conv_both_dim,
            h,
            bufs.d_h_f16 as *const c_void,
            bufs.d_act_q,
            bufs.d_act_s,
            &layer.mlp_conv.proj_both,
            bufs.d_delta_both,
        )?;
        refs.aot.dflash2_dynamic_grouped_conv_scaled_fp16(
            bufs.d_h_f16 as *const c_void,
            layer.mlp_conv.base_prepare.as_ptr(),
            bufs.d_delta_both as *const c_void,
            std::ptr::null(),
            bufs.d_conv_in,
            t_draft as i32,
            block_size as i32,
            h as i32,
            taps as i32,
            group_size as i32,
            conv_both_dim as i32,
            0,
            1.0,
            mlp_prep_scale,
            refs.stream.raw(),
        )?;

        dflash2_linear_auto(
            refs,
            num_sms,
            decode_w8a8,
            humming_locks,
            t_draft,
            2 * inter_local,
            h,
            bufs.d_conv_in as *const c_void,
            bufs.d_act_q,
            bufs.d_act_s,
            &layer.gate_up_proj,
            bufs.d_gu,
        )?;

        if use_sm75_transport {
            refs.aot.dflash2_mlp_encode_bf16_fp16(
                bufs.d_gu as *const c_void,
                bufs.d_act,
                bufs.d_scales_local,
                t_draft as i64,
                inter_local as i32,
                DFLASH2_SM75_ACTIVATION_GAIN,
                DFLASH2_SM75_HALF_PAYLOAD_LIMIT,
                layer.down_proj_l2_bound,
                mlp_accum_limit,
                refs.stream.raw(),
            )?;

            let d_shared_scales_ptr: *const f32 = if refs.world_size > 1 {
                dflash2_p2p_allgather_f32_scales(
                    refs,
                    bufs.d_scales_local as *const f32,
                    bufs.d_scales_gathered,
                    bufs.d_o_reduced as *mut f32,
                    t_draft,
                )?;
                refs.aot.dflash2_mlp_sync_scales_fp16(
                    bufs.d_act,
                    bufs.d_scales_local as *const f32,
                    bufs.d_scales_gathered as *const f32,
                    bufs.d_scales_shared,
                    t_draft as i64,
                    inter_local as i32,
                    refs.world_size as i32,
                    refs.stream.raw(),
                )?;
                bufs.d_scales_shared as *const f32
            } else {
                bufs.d_scales_local as *const f32
            };

            dflash2_linear_auto(
                refs,
                num_sms,
                decode_w8a8,
                humming_locks,
                t_draft,
                h,
                inter_local,
                bufs.d_act as *const c_void,
                bufs.d_act_q,
                bufs.d_act_s,
                &layer.down_proj,
                bufs.d_o_local,
            )?;
            dflash2_p2p_allreduce_fp16(
                refs,
                bufs.d_o_local as *const c_void,
                bufs.d_o_reduced,
                bufs.d_peer_gather,
                bufs.peer_gather_cap_elems,
                t_draft,
                h,
            )?;
            refs.aot.dflash2_dynamic_grouped_conv_scaled_fp16(
                bufs.d_o_reduced as *const c_void,
                layer.mlp_conv.base_finish.as_ptr(),
                d_delta_fin_ptr,
                d_shared_scales_ptr,
                bufs.d_h_f32,
                t_draft as i32,
                block_size as i32,
                h as i32,
                taps as i32,
                group_size as i32,
                conv_both_dim as i32,
                1,
                mlp_finish_in_scale,
                1.0,
                refs.stream.raw(),
            )?;
        } else {
            if let (true, DFlash2LinearWeight::Dense(DenseLinearWeight::Int8W8A8(flat))) = (
                (t_draft > 8
                    || decode_w8a8
                    || ((2..=8).contains(&t_draft) && refs.aot.has_transposed_tc_gemm()))
                    && (inter_local % INT8_GROUP_SIZE) == 0,
                &layer.down_proj,
            ) {
                refs.aot.silu_mul_to_int8_g128(
                    bufs.d_gu as *const c_void,
                    bufs.d_act_q,
                    bufs.d_act_s,
                    t_draft as i32,
                    inter_local as i32,
                    refs.stream.raw(),
                )?;
                dispatch_w8a8_int8_weight(
                    refs.aot,
                    refs.stream,
                    num_sms,
                    humming_locks,
                    t_draft,
                    h,
                    inter_local,
                    bufs.d_act_q as *const i8,
                    bufs.d_act_s as *const f32,
                    flat,
                    bufs.d_o_local,
                )?;
            } else {
                refs.aot.silu_and_mul_fp16(
                    bufs.d_gu as *const c_void,
                    bufs.d_act,
                    t_draft as i64,
                    inter_local as i32,
                    refs.stream.raw(),
                )?;
                dflash2_linear_auto(
                    refs,
                    num_sms,
                    decode_w8a8,
                    humming_locks,
                    t_draft,
                    h,
                    inter_local,
                    bufs.d_act as *const c_void,
                    bufs.d_act_q,
                    bufs.d_act_s,
                    &layer.down_proj,
                    bufs.d_o_local,
                )?;
            }
            dflash2_p2p_allreduce_fp16(
                refs,
                bufs.d_o_local as *const c_void,
                bufs.d_o_reduced,
                bufs.d_peer_gather,
                bufs.peer_gather_cap_elems,
                t_draft,
                h,
            )?;
            refs.aot.dflash2_dynamic_grouped_conv_scaled_fp16(
                bufs.d_o_reduced as *const c_void,
                layer.mlp_conv.base_finish.as_ptr(),
                d_delta_fin_ptr,
                std::ptr::null(),
                bufs.d_h_f32,
                t_draft as i32,
                block_size as i32,
                h as i32,
                taps as i32,
                group_size as i32,
                conv_both_dim as i32,
                1,
                1.0,
                1.0,
                refs.stream.raw(),
            )?;
        }
    }

    // 3. Final Norm (`d_h_f16` holds final normalized block hidden states `[T_draft, H]`).
    dflash2_residual_rmsnorm(
        refs,
        use_sm75_transport,
        bufs.d_h_f32 as *const c_void,
        bufs.d_res_f32 as *const f32,
        final_norm.as_ptr(),
        bufs.d_h_f16,
        bufs.d_res_f32,
        t_draft as i64,
        h as i32,
        eps,
        1,
        res_gain,
    )?;

    // 4. Extract the `K = num_spec_tokens` mask rows (`1..=K` per seq).
    let d_mask_h_ptr: *const c_void = if batch_size == 1 {
        (bufs.d_h_f16 as *const u8).add(h * 2) as *const c_void
    } else {
        let seq_mask_bytes = k_steps * h * 2;
        for b in 0..batch_size {
            let src =
                (bufs.d_h_f16 as *const u8).add((b * block_size + 1) * h * 2) as *const c_void;
            let dst = (bufs.d_mask as *mut u8).add(b * seq_mask_bytes) as *mut c_void;
            refs.runtime
                .memcpy_d2d_async(dst, src, seq_mask_bytes, refs.stream)?;
        }
        bufs.d_mask as *const c_void
    };

    // 5. Project selector hidden `[M_mask, rank_local]` on GPU — ALWAYS FP16 (Upgrade 5 hard lock).
    gemm_f16_nt(
        refs,
        m_mask,
        selector.rank_local,
        h,
        d_mask_h_ptr,
        selector.hidden_projection.as_ptr(),
        bufs.d_h_sel,
    )?;

    // Quantize `d_mask_h_ptr` when `lm_head_tp` selects W8A8 Tensor Core dispatch:
    // - `Int8Group128`: `m_mask > 8 || decode_w8a8`
    // - `W8A16`: keeps `m_mask <= 8` (`C=1, K=7 -> m_mask=7`) strictly on exact `int8_gemv_w8a16_group128`;
    //   for `m_mask > 8` (`C=2..4 -> m_mask=14..28`), upgrades to Humming `m8n8k16` IMMA Tensor Core!
    let use_lm_w8a8 = shared_lm_head
        .is_some_and(|lm| should_use_lm_head_w8a8_tc(lm, m_mask, h, decode_w8a8));
    if use_lm_w8a8 {
        refs.aot.quantize_dynamic_group128_fp16_to_int8(
            d_mask_h_ptr,
            bufs.d_act_q,
            bufs.d_act_s,
            m_mask as i32,
            h as i32,
            refs.stream.raw(),
        )?;
    }

    // 6. Shared `lm_head_tp` (Muse NVFP4, Qwen4 `W8A16` default, optional `W8A8`, or `Fp16`) + GPU `topk_vocab_fp16`.
    let lm_chunk = m_mask.min(DFLASH2_LM_HEAD_CHUNK_ROWS).max(1);
    let h_groups = h / INT8_GROUP_SIZE;
    let mut row_off = 0usize;
    while row_off < m_mask {
        let cr = (m_mask - row_off).min(lm_chunk);
        let h_chunk_ptr = (d_mask_h_ptr as *const u8).add(row_off * h * 2) as *const c_void;
        let out_off = row_off * eff_top_k;
        if let Some(SharedTargetLmHead::Nvfp4 {
            repacked_addr,
            scale_addr,
            scale2_addr,
            locks_addr,
            num_sms: lm_sms,
        }) = shared_target_lm_head
        {
            let lm_locks = if *locks_addr != 0 {
                *locks_addr as *mut i32
            } else {
                humming_locks
            };
            dflash2_dispatch_nvfp4_humming(
                refs,
                (*lm_sms).max(num_sms),
                lm_locks,
                cr,
                vocab_local,
                h,
                h_chunk_ptr,
                *repacked_addr as *const c_void,
                *scale_addr as *const c_void,
                *scale2_addr as *const c_void,
                bufs.d_lm_logits,
            )?;
        } else if let Some(lm) = shared_lm_head {
            match lm.mode {
                LmHeadQuantMode::W8A16 | LmHeadQuantMode::Int8Group128 => {
                    if use_lm_w8a8 {
                        let q_chunk = bufs.d_act_q.add(row_off * h) as *const i8;
                        let s_chunk = bufs.d_act_s.add(row_off * h_groups) as *const f32;
                        dispatch_w8a8_int8_weight(
                            refs.aot,
                            refs.stream,
                            num_sms,
                            humming_locks,
                            cr,
                            vocab_local,
                            h,
                            q_chunk,
                            s_chunk,
                            &lm.weight,
                            bufs.d_lm_logits,
                        )?;
                    } else {
                        refs.aot.int8_gemv_w8a16_group128(
                            h_chunk_ptr,
                            lm.weight.qweight_flat.as_ptr() as *const i8,
                            lm.weight.w_scale.as_ptr() as *const f32,
                            bufs.d_lm_logits,
                            cr as i32,
                            vocab_local as i32,
                            h as i32,
                            i32::from(lm.weight.bs_is_humming_layout),
                            refs.stream.raw(),
                        )?;
                    }
                }
                LmHeadQuantMode::Fp16 => {
                    gemm_f16_nt(
                        refs,
                        cr,
                        vocab_local,
                        h,
                        h_chunk_ptr,
                        refs.lm_head_tp,
                        bufs.d_lm_logits,
                    )?;
                }
            }
        } else {
            gemm_f16_nt(
                refs,
                cr,
                vocab_local,
                h,
                h_chunk_ptr,
                refs.lm_head_tp,
                bufs.d_lm_logits,
            )?;
        }
        refs.aot.topk_vocab_fp16(
            bufs.d_lm_logits as *const c_void,
            bufs.d_topk_ids.add(out_off),
            bufs.d_topk_vals.add(out_off),
            cr as i32,
            vocab_local as i32,
            refs.vocab_start as i32,
            eff_top_k as i32,
            refs.stream.raw(),
        )?;
        row_off += cr;
    }

    Ok(())
}

/// W3-B active `sm75_aot.h §11s` `sm75_p2p_spec_selector_graph`:
/// Executes in-graph P2P AllGather(top16) + AllReduce(edges) + GPU greedy/Viterbi selection,
/// eliminating Sync #1, both CPU TP barriers, and host-side edge D2H in `finish_topk_and_all_edges`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub(super) fn try_p2p_spec_selector_graph_w3b(
    refs: &SpecRuntimeRefs<'_>,
    cfg: &DFlash2DraftConfig,
    selector: &DFlash2CandidateSelectorWeights,
    staging: &mut DFlash2PinnedStaging,
    dma_guard: &mut StreamSyncOnDrop<'_>,
    bonus_tokens: &[u32],
    batch_size: usize,
    k_steps: usize,
    top_k: usize,
    eff_top_k: usize,
    off_topk_vals_elems: usize,
    d_h_sel: *const c_void,
    d_topk_packed: *const c_void,
    d_edge_in: *mut c_void,
    d_edge_out: *mut c_void,
) -> Result<Option<Vec<Vec<u32>>>> {
    let ws = refs.world_size.max(1) as usize;
    if refs.runtime.backend() != CudaBackend::RealCuda
        || !refs.aot.has_p2p_spec_selector_graph()
        || batch_size == 0
        || k_steps == 0
        || k_steps > 16
        || top_k == 0
        || top_k > 16
        || eff_top_k == 0
        || eff_top_k > 16
        || ws > 8
    {
        return Ok(None);
    }

    let m_mask = batch_size * k_steps;
    let rows_per_seq = 1 + k_steps.saturating_sub(1) * top_k;
    let total_edges = batch_size * rows_per_seq * top_k;
    let (peer_buf_ptrs, peer_flag_ptrs, local_staging, local_flags, epoch_ptr) = if ws > 1 {
        let Some(p2p) = refs.p2p_buffers else {
            return Ok(None);
        };
        let need_u64_fp16 = ((m_mask * eff_top_k + 1) & !1) * 4;
        let need_f32_fp16 = ((total_edges + 3) & !3) * 2;
        if !p2p.peers_initialized || p2p.max_elems < need_u64_fp16.max(need_f32_fp16) {
            return Ok(None);
        }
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

    let anchor_bytes = batch_size * 4;
    let draft_out_bytes = m_mask * 4;
    ensure_pinned_bytes(&staging.runtime, &mut staging.edge_in, anchor_bytes)?;
    ensure_pinned_bytes(&staging.runtime, &mut staging.edge_out, draft_out_bytes)?;
    {
        let h_anchors: &mut [i32] =
            bytemuck::cast_slice_mut(&mut staging.edge_in.as_mut_slice()[..anchor_bytes]);
        for b in 0..batch_size {
            h_anchors[b] = bonus_tokens[b] as i32;
        }
    }

    let off_cands_i32 = align4(batch_size);
    let off_drafts_i32 = off_cands_i32 + align4(m_mask * top_k);
    let path_mode: i32 = if std::env::var("SM75_DFLASH2_VITERBI").as_deref() == Ok("1") {
        1
    } else {
        0
    };
    let logit_softcap = cfg.final_logit_softcapping.unwrap_or(0.0f32);

    unsafe {
        dma_guard.arm();
        refs.runtime.memcpy_h2d_async(
            d_edge_in,
            &staging.edge_in.as_slice()[..anchor_bytes],
            refs.stream,
        )?;
        let d_anchor_ids = d_edge_in as *const i32;
        let d_out_cand_ids = (d_edge_in as *mut i32).add(off_cands_i32);
        let d_out_draft_tokens = (d_edge_in as *mut i32).add(off_drafts_i32);
        let d_local_topk_ids = d_topk_packed as *const i32;
        let d_local_topk_vals = (d_topk_packed as *const f32).add(off_topk_vals_elems);

        match refs.aot.p2p_spec_selector_graph(
            d_anchor_ids,
            d_local_topk_ids,
            d_local_topk_vals,
            d_h_sel,
            selector.predecessor_codebook.as_ptr(),
            selector.successor_codebook.as_ptr(),
            d_out_draft_tokens,
            d_out_cand_ids,
            d_edge_out as *mut f32,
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
            path_mode,
            ws as i32,
            refs.rank as i32,
            refs.stream.raw(),
        ) {
            Ok(()) => {}
            Err(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                ..
            }) => {
                refs.stream.synchronize()?;
                dma_guard.disarm();
                return Ok(None);
            }
            Err(err) => return Err(err),
        }

        refs.runtime.memcpy_d2h_async(
            &mut staging.edge_out.as_mut_slice()[..draft_out_bytes],
            d_out_draft_tokens as *const c_void,
            refs.stream,
        )?;
    }
    refs.stream.synchronize()?;
    dma_guard.disarm();

    let h_drafts: &[i32] =
        bytemuck::cast_slice(&staging.edge_out.as_slice()[..draft_out_bytes]);
    let mut chosen: Vec<Vec<u32>> = vec![vec![0u32; k_steps]; batch_size];
    for b in 0..batch_size {
        for step in 0..k_steps {
            chosen[b][step] = h_drafts[b * k_steps + step].max(0) as u32;
        }
    }
    Ok(Some(chosen))
}

/// Complete post-draft Top-K D2H (Sync #1), global Top-K merge, 1-launch batched all-edges
/// (Sync #2), TP partial-score sum, and CPU greedy Markov walk (or single-point W3-B in-graph
/// `sm75_p2p_spec_selector_graph` fast path when registered in `§11s`).
#[allow(clippy::too_many_arguments)]
pub(super) fn finish_topk_and_all_edges(
    refs: &SpecRuntimeRefs<'_>,
    cfg: &DFlash2DraftConfig,
    selector: &DFlash2CandidateSelectorWeights,
    staging: &mut DFlash2PinnedStaging,
    dma_guard: &mut StreamSyncOnDrop<'_>,
    bonus_tokens: &[u32],
    batch_size: usize,
    k_steps: usize,
    top_k: usize,
    eff_top_k: usize,
    off_topk_vals_elems: usize,
    total_topk_packed_elems: usize,
    d_h_sel: *const c_void,
    d_topk_packed: *const c_void,
    d_edge_in: *mut c_void,
    d_edge_out: *mut c_void,
) -> Result<Vec<Vec<u32>>> {
    if let Some(in_graph_chosen) = try_p2p_spec_selector_graph_w3b(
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
        d_h_sel,
        d_topk_packed,
        d_edge_in,
        d_edge_out,
    )? {
        return Ok(in_graph_chosen);
    }
    let m_mask = batch_size * k_steps;
    let topk_elems = m_mask * eff_top_k;
    let total_topk_packed_bytes = total_topk_packed_elems * 4;

    ensure_pinned_bytes(
        &staging.runtime,
        &mut staging.topk_packed,
        total_topk_packed_bytes,
    )?;
    unsafe {
        dma_guard.arm();
        refs.runtime.memcpy_d2h_async(
            &mut staging.topk_packed.as_mut_slice()[..total_topk_packed_bytes],
            d_topk_packed,
            refs.stream,
        )?;
    }
    // Sync #1 of 2: wait for global Top-K candidates (and any prior ctx_meta/draft_meta H2D).
    refs.stream.synchronize()?;
    dma_guard.disarm();

    let packed_bytes = &staging.topk_packed.as_slice()[..total_topk_packed_bytes];
    let local_ids_i32: &[i32] = bytemuck::cast_slice(&packed_bytes[..topk_elems * 4]);
    let local_vals: &[f32] =
        bytemuck::cast_slice(&packed_bytes[off_topk_vals_elems * 4..total_topk_packed_bytes]);
    let local_ids_u32: Vec<u32> = local_ids_i32.iter().map(|&id| id.max(0) as u32).collect();
    let (cand_ids_u32, mut unary_logits) = refs.tp_sync.merge_vocab_topk_batch(
        refs.rank,
        &local_ids_u32,
        local_vals,
        m_mask,
        top_k,
    );

    // Apply `output_multiplier` and optional `final_logit_softcapping` matching `qwen3_dflash2.py`.
    let out_mult = cfg.output_multiplier;
    for v in &mut unary_logits {
        let mut s = *v * out_mult;
        if let Some(cap) = cfg.final_logit_softcapping {
            s = (s / cap).tanh() * cap;
        }
        *v = s;
    }

    // 1-Launch Batched All-Edges Kernel + 1 Pinned D2H + Sync #2 + Fast CPU Greedy Walk.
    let rows_per_seq = 1 + (k_steps - 1) * top_k;
    let total_edge_elems = batch_size * rows_per_seq * top_k;
    let total_edge_bytes = total_edge_elems * 4;
    let off_cands_i32 = align4(batch_size);
    let total_edge_in_i32 = off_cands_i32 + m_mask * top_k;
    let total_edge_in_bytes = total_edge_in_i32 * 4;

    ensure_pinned_bytes(&staging.runtime, &mut staging.edge_in, total_edge_in_bytes)?;
    ensure_pinned_bytes(&staging.runtime, &mut staging.edge_out, total_edge_bytes)?;
    {
        let edge_in_i32: &mut [i32] =
            bytemuck::cast_slice_mut(&mut staging.edge_in.as_mut_slice()[..total_edge_in_bytes]);
        for b in 0..batch_size {
            edge_in_i32[b] = bonus_tokens[b] as i32;
        }
        for (i, &cid) in cand_ids_u32.iter().take(m_mask * top_k).enumerate() {
            edge_in_i32[off_cands_i32 + i] = cid as i32;
        }
    }

    unsafe {
        dma_guard.arm();
        refs.runtime.memcpy_h2d_async(
            d_edge_in,
            &staging.edge_in.as_slice()[..total_edge_in_bytes],
            refs.stream,
        )?;
        let d_anchor_ptr = d_edge_in as *const i32;
        let d_cands_ptr = d_anchor_ptr.add(off_cands_i32);
        refs.aot.dflash2_all_edges_partial_f32(
            d_anchor_ptr,
            d_cands_ptr,
            d_h_sel,
            selector.predecessor_codebook.as_ptr(),
            selector.successor_codebook.as_ptr(),
            d_edge_out as *mut f32,
            batch_size as i32,
            k_steps as i32,
            top_k as i32,
            selector.rank_local as i32,
            selector.codebook_vocab as i32,
            refs.stream.raw(),
        )?;
        refs.runtime.memcpy_d2h_async(
            &mut staging.edge_out.as_mut_slice()[..total_edge_bytes],
            d_edge_out as *const c_void,
            refs.stream,
        )?;
    }
    // Sync #2 of 2: wait for all K steps' transition edge partial scores.
    refs.stream.synchronize()?;
    dma_guard.disarm();

    let local_edges: &[f32] =
        bytemuck::cast_slice(&staging.edge_out.as_slice()[..total_edge_bytes]);
    let edge_global = refs.tp_sync.sum_f32_slice(refs.rank, local_edges);

    let mut chosen: Vec<Vec<u32>> = vec![vec![0u32; k_steps]; batch_size];
    for b in 0..batch_size {
        let mut prev_c = 0usize;
        for step in 0..k_steps {
            let u_base = (b * k_steps + step) * top_k;
            let row_in_seq = if step == 0 {
                0
            } else {
                1 + (step - 1) * top_k + prev_c
            };
            let e_base = (b * rows_per_seq + row_in_seq) * top_k;
            let mut best_c = 0usize;
            let mut best_score = f32::NEG_INFINITY;
            for c in 0..top_k {
                let score = unary_logits[u_base + c] + edge_global[e_base + c];
                if !score.is_nan() && score > best_score {
                    best_score = score;
                    best_c = c;
                }
            }
            chosen[b][step] = cand_ids_u32[u_base + best_c];
            prev_c = best_c;
        }
    }
    Ok(chosen)
}
