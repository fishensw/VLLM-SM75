//! Qwen4 Sequence Mixing: Gated DeltaNet (30/40 layers, delegating shared Conv1D+L2 / 2-CTA WY
//! prefill / sigmoid gating primitives to `crate::common::gdn`) and Query-Shared Sparse Paged
//! Attention (10/40 layers, compress-4 indexer, BQ=4/BQ=2 sparse flash prefill, DCP2/DCP4 via
//! `crate::common::comm::UnifiedDcpStage`).

use super::config::{
    compute_causal_area_tp_row_bounds, compute_q4_dcp_slot, env_dense_int8_fused_prefill_enabled,
    env_local_index_qk_enabled, env_qsa_prefill_union_long_g, env_qsa_prefill_v0220_enabled,
    env_qsa_union_verify_enabled, is_prefill_fast_token_count, prof_begin_opt, prof_end_opt,
    select_qsa_prefill_union_group, EagerHostMeta, QsaLocalKvShare, RawConstPtr, RawMutPtr,
    StepView, FP8_DENSE_GDN_OUT, FP8_DENSE_GDN_QKV, FP8_DENSE_GDN_QKVZ, FP8_DENSE_GDN_Z,
    FP8_DENSE_QSA_K, FP8_DENSE_QSA_O, FP8_DENSE_QSA_Q, FP8_DENSE_QSA_V, INDEXER_PREFILL_KV_TILE,
    INDEXER_PREFILL_ROW_TILE, MAX_DECODE_GRAPH_TOKENS, PROF_GDN, PROF_QSA_ATTN_DCP,
    PROF_QSA_PROJ_IDX, QWEN4_HIDDEN_SIZE, QWEN4_QSA_BLOCK_TOPK, QWEN4_QSA_COMPRESS_RATIO,
    QWEN4_QSA_OUTPUT_WIDTH, QWEN4_QSA_PAGE_SIZE, QWEN4_QSA_RING_CAP, QWEN4_QSA_ROTARY_DIM,
    QWEN4_RMS_EPS, QWEN4_ROPE_THETA,
};
use super::forward::Qwen4FullGpuRunner;
use super::moe::{
    acquire_int8_act_ptrs, dispatch_dense_linear, dispatch_dense_linear_with_prefill,
    dispatch_dense_prequant, dispatch_native_fp8_ring_or_arena, prefetch_native_fp8_dense,
    try_dispatch_qwen4_cublaslt_int8_prefill, try_dispatch_qwen4_cublaslt_int8_prefill_multi,
};
use super::weights::{
    AttentionBlockWeights, CompKCacheMutPtr, CompKCachePtr, GdnInProjWeights, QsaPagedKvPool,
    QsaQkvWeights,
};
use crate::common::comm::{
    drain_on_error, submit_prefill_all_gather_i32_async, wait_prefill_all_gather_i32_async,
    PendingAllGatherI32, PrefillAr2MbBackend, UnifiedDcpHeadSplitTicket, UnifiedDcpStage,
};
use crate::common::gdn::{
    env_gdn_fused_conv_l2_enabled, gdn_capture_mid_chunk_conv_ckpt_strided,
    gdn_conv1d_and_split_l2, gdn_decode_or_spec_step, gdn_output_norm_gate,
    gdn_prefill_wy_chunk_recurrence, gdn_sigmoid_gating, GdnEagerHostRefs, GdnLayerCkptDst,
    GdnStateLayout, GdnStepParams,
};
use crate::common::gemm::{
    int8_scratch_chunk_rows, launch_fp16_gemm as linear_f16_nt, FusedSplit2Table,
};
use crate::common::weights::DenseLinearWeight;
use crate::context::DcpDirectWorkspace;
use sm75_aot_sys::loader::SM75_QSA_TOPK_FAST_WS_PER_TOKEN;
use sm75_aot_sys::{
    Sm75AotLibrary, Sm75GdnForwardArgs, Sm75GdnPackQkArgs, Sm75QsaKvFormat,
    Sm75QsaMergeSplitkArgs, Sm75QsaPagedArgs, SM75_ERR_UNSUPPORTED, SM75_QSA_BQ2_MAX_UNION_BLOCKS,
};
use sm75_core::config::QsaIndexerDType;
use sm75_core::metrics::PrefillStageKind;
use sm75_core::{KvCacheDType, Result, Sm75Error};
use sm75_cuda::p2p::{HostPinnedAllReduceState, HostPinnedDcpState};
use sm75_cuda::{CublasHandle, CudaRuntime, CudaStream, NcclComm, StaticArena};
use sm75_vision::DEFAULT_QWEN4_MROPE_SECTION;
use std::ffi::c_void;
use std::sync::{Arc, Mutex};

/// Zero the `slot` slice of every QSA layer's persistent open-group `raw_k_ring`
/// (`[max_seq_slots, QWEN4_QSA_RING_CAP, idx_dim]` FP16) so no tail raw K vectors from a
/// previous request can leak across a Pool3 restore boundary.
pub(super) unsafe fn zero_qsa_raw_k_rings_for_slot(
    runtime: &CudaRuntime,
    stream: &CudaStream,
    qsa_pools: &[QsaPagedKvPool],
    slot: usize,
) -> Result<()> {
    for qp in qsa_pools {
        if let Some(ref ring) = qp.raw_k_ring {
            let ring_bytes = QWEN4_QSA_RING_CAP * qp.idx_dim * 2;
            let rptr = (ring.raw_mut_ptr() as *mut u8).add(slot * ring_bytes) as *mut c_void;
            runtime.memset_zero_async(rptr, ring_bytes, stream)?;
        }
    }
    Ok(())
}


/// Default (`SM75_LOCAL_INDEX_QK != "0"`): executes a single local `[M, 2048] @ [2048, 640]^T`
/// FP16 GEMM on already-replicated `d_block_in` + vectorized `FusedSplit2Table::split_fp16` into
/// `(d_qi, d_ki)` — eliminating 40 synchronous AllGather round-trips per 12K chunk while keeping
/// Decode / CUDA Graph 100% untouched! Explicit `SM75_LOCAL_INDEX_QK=0` preserves legacy TP4
/// token-sharded AllGather for Wave 3 A/B comparison.
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn project_qsa_index_qk_fp16(
    aot: &Sm75AotLibrary,
    cublas: &CublasHandle,
    stream: &CudaStream,
    arena: &mut StaticArena,
    runtime: &CudaRuntime,
    nccl_comm: Option<&Mutex<NcclComm>>,
    host_pinned_ar: Option<&Arc<HostPinnedAllReduceState>>,
    idx_qk_split_tbl: Option<&FusedSplit2Table>,
    tp: usize,
    rank: usize,
    allow_prefill_fast: bool,
    in_cuda_graph: bool,
    total_tokens: usize,
    idx_q_cols: usize,
    idx_k_cols: usize,
    d_block_in: *const c_void,
    w_idx_ptr: *const c_void,
) -> Result<(*mut c_void, *mut c_void)> {
    let w_idx = w_idx_ptr as *const u8;
    let w_k_ptr = w_idx.add(idx_q_cols * QWEN4_HIDDEN_SIZE * 2) as *const c_void;
    let local_index_qk = env_local_index_qk_enabled();
    let t_pad = total_tokens.div_ceil(tp.max(1)) * tp.max(1);
    let t_loc = t_pad / tp.max(1);
    let can_hp_ag = !in_cuda_graph
        && host_pinned_ar.is_some_and(|hp| {
            let cap = hp.ag_cap_shard_elems();
            t_loc * idx_q_cols <= cap && t_loc * idx_k_cols <= cap
        });
    let use_tp4_split = !local_index_qk
        && allow_prefill_fast
        && env_qsa_prefill_v0220_enabled()
        && total_tokens >= 256
        && tp == 4
        && (can_hp_ag || (runtime.has_nccl() && nccl_comm.is_some()));

    if use_tp4_split {
        let my_start = rank * t_loc;
        let my_t = total_tokens.saturating_sub(my_start).min(t_loc);
        let d_qi = arena.alloc(t_pad * idx_q_cols * 2)?;
        let d_ki = arena.alloc(t_pad * idx_k_cols * 2)?;
        let m_tp = arena.checkpoint();
        let res = (|| -> Result<()> {
            let d_qi_loc = arena.alloc(t_loc * idx_q_cols * 2)?;
            let d_ki_loc = arena.alloc(t_loc * idx_k_cols * 2)?;
            if my_t > 0 {
                let x_sub = (d_block_in as *const u8)
                    .add(my_start * QWEN4_HIDDEN_SIZE * 2)
                    as *const c_void;
                linear_f16_nt(
                    cublas,
                    aot,
                    stream,
                    my_t,
                    idx_q_cols,
                    QWEN4_HIDDEN_SIZE,
                    x_sub,
                    w_idx_ptr,
                    d_qi_loc.as_mut_ptr(),
                )?;
                linear_f16_nt(
                    cublas,
                    aot,
                    stream,
                    my_t,
                    idx_k_cols,
                    QWEN4_HIDDEN_SIZE,
                    x_sub,
                    w_k_ptr,
                    d_ki_loc.as_mut_ptr(),
                )?;
            }
            if can_hp_ag {
                let hp = host_pinned_ar.unwrap();
                let tk_q = hp.submit_allgather_coarse(
                    rank,
                    d_qi_loc.as_ptr(),
                    d_qi.as_mut_ptr(),
                    t_loc * idx_q_cols,
                    stream,
                )?;
                let tk_k = hp.submit_allgather_coarse(
                    rank,
                    d_ki_loc.as_ptr(),
                    d_ki.as_mut_ptr(),
                    t_loc * idx_k_cols,
                    stream,
                )?;
                hp.wait_coarse_ticket(tk_q, stream)?;
                hp.wait_coarse_ticket(tk_k, stream)
            } else {
                let comm = nccl_comm
                    .unwrap()
                    .lock()
                    .map_err(|_| Sm75Error::Internal("NcclComm poisoned".into()))?;
                comm.all_gather_f16(
                    d_qi_loc.as_ptr(),
                    d_qi.as_mut_ptr(),
                    t_loc * idx_q_cols,
                    stream,
                )?;
                comm.all_gather_f16(
                    d_ki_loc.as_ptr(),
                    d_ki.as_mut_ptr(),
                    t_loc * idx_k_cols,
                    stream,
                )
            }
        })();
        arena.restore(m_tp);
        res?;
        return Ok((d_qi.as_mut_ptr(), d_ki.as_mut_ptr()));
    }

    let d_qi = arena.alloc(total_tokens * idx_q_cols * 2)?;
    let d_ki = arena.alloc(total_tokens * idx_k_cols * 2)?;
    if local_index_qk && !in_cuda_graph {
        if let Some(tbl) = idx_qk_split_tbl.filter(|t| t.n0 == idx_q_cols && t.n1 == idx_k_cols) {
            let fused_cols = idx_q_cols + idx_k_cols;
            let fused_bytes = total_tokens * fused_cols * 2;
            if arena.remaining_bytes() >= fused_bytes.saturating_add(8 * 1024 * 1024) {
                let m_qk = arena.checkpoint();
                let split_res = (|| -> Result<()> {
                    let d_qk = arena.alloc(fused_bytes)?;
                    linear_f16_nt(
                        cublas,
                        aot,
                        stream,
                        total_tokens,
                        fused_cols,
                        QWEN4_HIDDEN_SIZE,
                        d_block_in,
                        w_idx_ptr,
                        d_qk.as_mut_ptr(),
                    )?;
                    tbl.split_fp16(
                        aot,
                        runtime,
                        stream,
                        d_qk.as_ptr(),
                        d_qi.as_mut_ptr(),
                        d_ki.as_mut_ptr(),
                        total_tokens,
                    )
                })();
                arena.restore(m_qk);
                split_res?;
                return Ok((d_qi.as_mut_ptr(), d_ki.as_mut_ptr()));
            }
        }
    }
    linear_f16_nt(
        cublas,
        aot,
        stream,
        total_tokens,
        idx_q_cols,
        QWEN4_HIDDEN_SIZE,
        d_block_in,
        w_idx_ptr,
        d_qi.as_mut_ptr(),
    )?;
    linear_f16_nt(
        cublas,
        aot,
        stream,
        total_tokens,
        idx_k_cols,
        QWEN4_HIDDEN_SIZE,
        d_block_in,
        w_k_ptr,
        d_ki.as_mut_ptr(),
    )?;
    Ok((d_qi.as_mut_ptr(), d_ki.as_mut_ptr()))
}

/// Returns `true` iff every adjacent token visibility length in `vis` advances by strictly `+1`
/// (required precondition for lower-triangular causal indexer fast path `k_pos <= (q_start_tok + qi) / 4`).
#[inline]
pub(super) fn is_strict_step1_vis_slice(vis: &[i32]) -> bool {
    vis.windows(2).all(|w| w[1] == w[0] + 1)
}

/// Chunked wrapper around `aot.qsa_topk_fast` (`<= 64` rows per call, `<= 4.51 MiB` arena ws)
/// replacing slow `qsa_persistent_topk` on QSA Prefill (Contract C-002 P0-4).
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn run_qsa_topk_fast_chunked(
    aot: &Sm75AotLibrary,
    stream: &CudaStream,
    arena: &mut StaticArena,
    d_scores: *const f32,
    d_vis_lens: *const i32,
    d_out_indices: *mut i32,
    num_rows: usize,
    num_cols: usize,
    top_k: usize,
) -> Result<()> {
    if num_rows == 0 {
        return Ok(());
    }
    let chunk = num_rows.min(64);
    let ws_bytes = chunk * SM75_QSA_TOPK_FAST_WS_PER_TOKEN;
    let out_stride = top_k + 1;
    let mark = arena.checkpoint();
    let res = (|| -> Result<()> {
        let d_ws = arena.alloc(ws_bytes)?;
        let mut r_off = 0usize;
        while r_off < num_rows {
            let rc = (num_rows - r_off).min(chunk);
            // `sm75_qsa_topk_fast` requires non-null `scores_in` even on the `vis <= top_k`
            // zero-score-read fast path; pass the aligned workspace address as safe non-null dummy.
            let s_ptr = if d_scores.is_null() {
                d_ws.as_ptr() as *const f32
            } else {
                d_scores.add(r_off * num_cols)
            };
            aot.qsa_topk_fast(
                s_ptr,
                d_vis_lens.add(r_off),
                d_out_indices.add(r_off * out_stride),
                d_ws.as_mut_ptr(),
                (rc * SM75_QSA_TOPK_FAST_WS_PER_TOKEN) as i32,
                rc as i32,
                num_cols as i32,
                top_k as i32,
                stream.raw(),
            )?;
            r_off += rc;
        }
        Ok(())
    })();
    arena.restore(mark);
    res
}

/// Dispatch a `DenseLinearWeight` using zero-act-quant `W8A16` on `M <= 8 && !decode_w8a8`,


impl Qwen4FullGpuRunner {
    /// Compute DCP-interleaved KV slot mapping (`cp_interleave = 1`): token at logical `pos`
    /// stores to rank `pos % dcp == dcp_rank` at `local_pos = pos / dcp`, else `-1`.
    #[inline]
    pub(super) fn compute_dcp_slot(&self, block_table: &[i32], pos: i32, global_slot: i64) -> i64 {
        compute_q4_dcp_slot(self.dcp, self.dcp_rank, block_table, pos, global_slot)
    }


    /// Dispatch W2 `§11r` Union-Page QSA Verify (`M = 2..=8`, opt-in via `SM75_QSA_UNION_VERIFY=1`)
    /// or default 8-Q-head `sm75_qsa_paged_wmma` (3.0x faster on Tesla T10 silicon).
    /// Decode & CUDA Graph hot paths stay strictly on this unchanged dispatcher!
    #[inline]
    pub(super) unsafe fn launch_qsa_paged_or_union(
        aot: &Sm75AotLibrary,
        args: &Sm75QsaPagedArgs,
        group_query_len: i32,
        stream: *mut c_void,
    ) -> Result<()> {
        if env_qsa_union_verify_enabled()
            && (2..=8).contains(&group_query_len)
            && args.rows >= 2
            && (args.rows % group_query_len) == 0
            && aot.has_qsa_union_scorer()
        {
            match aot.qsa_union_page_verify_m2_8(args, group_query_len, stream) {
                Ok(()) => return Ok(()),
                Err(Sm75Error::AotKernel {
                    status: SM75_ERR_UNSUPPORTED,
                    ..
                }) => {}
                Err(err) => return Err(err),
            }
        }
        aot.qsa_paged_wmma(args, stream)
    }

    /// Prefill-only multi-query union QSA dispatcher (`!in_cuda_graph && has_prefill`):
    /// uses `sm75_qsa_union_page_verify_m2_8(..., min(rows, 8))` when `max_vis <= 6144`
    /// (2x faster on Fast Path A `T=5120`), and falls back to `qsa_paged_wmma` (`group = 1`,
    /// packing all 8 DCP Q heads into 1 CTA) when `max_vis > 6144` to prevent scattered-page
    /// union explosion at 10K-1M context (overridable via `SM75_QSA_PREFILL_UNION_LONG_G`).
    #[inline]
    pub(super) unsafe fn launch_qsa_prefill_union_or_paged(
        aot: &Sm75AotLibrary,
        args: &Sm75QsaPagedArgs,
        max_vis: i32,
        stream: *mut c_void,
    ) -> Result<()> {
        let g_len = select_qsa_prefill_union_group(
            max_vis,
            args.rows,
            env_qsa_prefill_union_long_g(),
        );
        if g_len >= 2 && aot.has_qsa_union_scorer() {
            match aot.qsa_union_page_verify_m2_8(args, g_len, stream) {
                Ok(()) => return Ok(()),
                Err(Sm75Error::AotKernel {
                    status: SM75_ERR_UNSUPPORTED,
                    ..
                }) => {}
                Err(err) => return Err(err),
            }
        }
        aot.qsa_paged_wmma(args, stream)
    }

    /// Prefill-only per-sequence union QSA dispatcher (`num_splits == 1`): keeps every union
    /// group strictly inside one sequence and selects union group size per sequence `max_vis`
    /// (`<= 6144 -> group=8`, `> 6144 -> qsa_paged_wmma`).
    #[inline]
    pub(super) unsafe fn launch_qsa_prefill_union_per_seq(
        aot: &Sm75AotLibrary,
        args: &Sm75QsaPagedArgs,
        num_seqs: usize,
        default_max_vis: i32,
        eager: Option<&EagerHostMeta<'_>>,
        stream: *mut c_void,
    ) -> Result<()> {
        if num_seqs <= 1 || args.num_splits > 1 {
            let mv = eager
                .and_then(|em| em.h_seq_max_vis.first().copied())
                .unwrap_or(default_max_vis);
            return Self::launch_qsa_prefill_union_or_paged(aot, args, mv, stream);
        }
        let Some(em) = eager else {
            return Self::launch_qsa_prefill_union_or_paged(aot, args, default_max_vis, stream);
        };
        let out_elem_bytes: usize = if args.return_lse != 0 { 4 } else { 2 };
        for s_idx in 0..num_seqs {
            let seq_start = em.h_cu_seqlens[s_idx] as usize;
            let seq_end = em.h_cu_seqlens[s_idx + 1] as usize;
            let seq_len = seq_end.saturating_sub(seq_start);
            if seq_len == 0 {
                continue;
            }
            let seq_mv = em
                .h_seq_max_vis
                .get(s_idx)
                .copied()
                .unwrap_or(default_max_vis);
            let mut sub = *args;
            sub.q = (args.q as *const u8)
                .add(seq_start * (args.stride_q_row as usize) * 2)
                as *const c_void;
            sub.indices = args.indices.add(seq_start * (args.stride_indices_row as usize));
            sub.token_to_req = args.token_to_req.add(seq_start);
            sub.output = (args.output as *mut u8)
                .add(seq_start * (args.stride_out_row as usize) * out_elem_bytes)
                as *mut c_void;
            if !args.partial_lse.is_null() {
                sub.partial_lse = (args.partial_lse as *mut u8)
                    .add(seq_start * (args.heads as usize) * 4)
                    as *mut c_void;
            }
            if !args.output_gate.is_null() {
                sub.output_gate = (args.output_gate as *const u8)
                    .add(seq_start * (args.stride_gate_row as usize) * 2)
                    as *const c_void;
            }
            sub.rows = seq_len as i32;
            Self::launch_qsa_prefill_union_or_paged(aot, &sub, seq_mv, stream)?;
        }
        Ok(())
    }

    /// DCP Q-head AllGather (Contract C-402):
    /// 1. Prefill (`allow_prefill_fast && dcp == 2`): prefers pair-local CE-DMA
    ///    `Dcp2PeerCeStage::allgather_q_fp16` (1-shot `cudaMemcpyPeerAsync` + local `cudaMemcpy2DAsync`,
    ///    eliminating 60 SM UVA barriers, 0 DDR4, 0 CPU sync) whenever `can_allgather_q_fp16()` holds.
    /// 2. Non-Switch fallback (`allow_prefill_fast && total_tokens >= 64`): `HostPinnedDcpState`.
    /// 3. Decode & CUDA Graph: 100% untouched on `p2p_allgather_fp16`.
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn dcp_allgather_q_fp16(
        aot: &Sm75AotLibrary,
        stream: &CudaStream,
        dcp: usize,
        dcp_rank: usize,
        dcp_ws: &DcpDirectWorkspace,
        dcp2_stage: Option<&UnifiedDcpStage>,
        host_pinned_dcp: Option<&HostPinnedDcpState>,
        d_q: *const c_void,
        d_q_all: *mut c_void,
        total_tokens: usize,
        q_h: usize,
        allow_prefill_fast: bool,
    ) -> Result<()> {
        if allow_prefill_fast && matches!(dcp, 2 | 4) {
            if let Some(stage) = dcp2_stage {
                if stage.can_allgather_q_fp16() {
                    return stage.allgather_q_fp16(
                        dcp_rank,
                        d_q,
                        d_q_all,
                        total_tokens,
                        stream,
                    );
                }
            }
        }
        if allow_prefill_fast && total_tokens >= 64 {
            if let Some(hp_dcp) = host_pinned_dcp {
                return hp_dcp.allgather_q_fp16(
                    dcp_rank,
                    d_q,
                    d_q_all,
                    total_tokens,
                    q_h * 256,
                    stream,
                );
            }
        }
        let total_dcp_heads = dcp * q_h;
        let mut ag_off = 0usize;
        while ag_off < total_tokens {
            let ct = (total_tokens - ag_off).min(dcp_ws.max_tokens);
            let in_chunk = (d_q as *const u8).add(ag_off * q_h * 256 * 2) as *const c_void;
            let out_chunk =
                (d_q_all as *mut u8).add(ag_off * total_dcp_heads * 256 * 2) as *mut c_void;
            aot.p2p_allgather_fp16(
                in_chunk,
                out_chunk,
                dcp_ws.peer_q_buf_ptrs.as_ptr() as *const u64,
                dcp_ws.peer_q_flag_ptrs.as_ptr() as *const u64,
                dcp_ws.q_staging.raw_mut_ptr(),
                dcp_ws.q_flags.raw_mut_ptr() as *mut u32,
                dcp_ws.q_epoch.raw_mut_ptr() as *mut u64,
                ct as i64,
                (q_h * 256) as i32,
                dcp as i32,
                dcp_rank as i32,
                stream.raw(),
            )?;
            ag_off += ct;
        }
        Ok(())
    }

    /// Contract C-402: Returns `true` when an active non-NCCL Prefill AR state can execute
    /// lossless auto-tiled `all_gather_i32` for QSA Indexer without touching `NcclComm`.
    #[inline]
    pub(super) fn has_fast_prefill_all_gather_i32(&self, in_cuda_graph: bool) -> bool {
        if in_cuda_graph || self.tp <= 1 {
            return false;
        }
        self.c202_prefill_ar
            .as_ref()
            .is_some_and(|b| b.world_size() == self.tp)
            || self
                .host_pinned_ar
                .as_ref()
                .is_some_and(|hp| hp.world_size() == self.tp)
    }

    /// Contract C-402: Lossless bitwise-exact `i32` AllGather for QSA Indexer routed through the
    /// active Prefill AR state (`DirectP2pButterfly` -> `HierP2pHostPinned` ->
    /// `HostPinnedAllReduceState` -> `HostPinnedAsyncCoarse`), never falling back to blocking
    /// `NcclComm::all_gather_i32` whenever any fast prefill AR backend is initialized.
    pub(super) unsafe fn prefill_all_gather_i32(
        &self,
        in_shard_i32: *const i32,
        out_full_i32: *mut i32,
        shard_i32_elems: usize,
        in_cuda_graph: bool,
    ) -> Result<()> {
        if !in_cuda_graph {
            if let Some(ref c202) = self.c202_prefill_ar {
                if c202.world_size() == self.tp
                    && matches!(
                        c202,
                        PrefillAr2MbBackend::DirectP2pButterfly(_)
                            | PrefillAr2MbBackend::HierP2pHostPinned(_)
                    )
                {
                    return c202.all_gather_i32(
                        self.rank,
                        in_shard_i32,
                        out_full_i32,
                        shard_i32_elems,
                        &self.stream,
                    );
                }
            }
            if let Some(ref hp_ar) = self.host_pinned_ar {
                if hp_ar.world_size() == self.tp {
                    return hp_ar.all_gather_i32(
                        self.rank,
                        in_shard_i32,
                        out_full_i32,
                        shard_i32_elems,
                        &self.stream,
                    );
                }
            }
            if let Some(ref c202) = self.c202_prefill_ar {
                if c202.world_size() == self.tp {
                    return c202.all_gather_i32(
                        self.rank,
                        in_shard_i32,
                        out_full_i32,
                        shard_i32_elems,
                        &self.stream,
                    );
                }
            }
        }
        let comm = self
            .nccl_comm
            .as_ref()
            .ok_or_else(|| {
                Sm75Error::Internal(
                    "prefill_all_gather_i32: no active prefill AR backend or NcclComm".to_string(),
                )
            })?
            .lock()
            .map_err(|_| Sm75Error::Internal("NcclComm poisoned".into()))?;
        comm.all_gather_i32(
            in_shard_i32 as *const c_void,
            out_full_i32 as *mut c_void,
            shard_i32_elems,
            &self.stream,
        )
    }

    /// DCP FP32 LSE-Reduce + Sigmoid Gate -> FP16: routes Prefill (`allow_prefill_fast && T >= 64`)
    /// through Copy-Engine + AVX-512F/AVX2 `HostPinnedDcpState` + `qsa_dcp_gate_f32_to_f16` on
    /// non-PCIe-Switch hosts, keeping Decode & CUDA Graph 100% on `dcp_direct_a2a_lse_reduce_gated_fp16`.
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn dcp_lse_reduce_gated_fp16(
        aot: &Sm75AotLibrary,
        stream: &CudaStream,
        arena: &mut StaticArena,
        dcp: usize,
        dcp_rank: usize,
        dcp_ws: &DcpDirectWorkspace,
        host_pinned_dcp: Option<&HostPinnedDcpState>,
        d_dcp_partial_out: *const f32,
        d_dcp_partial_lse: *const f32,
        d_gate: *const c_void,
        d_attn_out: *mut c_void,
        total_tokens: usize,
        q_h: usize,
        is_lse_base_on_e: bool,
        allow_prefill_fast: bool,
    ) -> Result<()> {
        if allow_prefill_fast && total_tokens >= 64 {
            if let Some(hp_dcp) = host_pinned_dcp {
                let mark = arena.checkpoint();
                let res = (|| -> Result<()> {
                    let d_merged_f32 = arena.alloc_typed::<f32>(total_tokens * q_h * 256)?;
                    hp_dcp.lse_reduce_f32(
                        dcp_rank,
                        d_dcp_partial_out,
                        d_dcp_partial_lse,
                        d_merged_f32.as_mut_ptr() as *mut f32,
                        total_tokens,
                        q_h,
                        256,
                        is_lse_base_on_e,
                        stream,
                    )?;
                    aot.qsa_dcp_gate_f32_to_f16(
                        d_merged_f32.as_ptr() as *const f32,
                        d_gate,
                        d_attn_out,
                        (total_tokens * q_h * 256) as i64,
                        0,
                        stream.raw(),
                    )
                })();
                arena.restore(mark);
                return res;
            }
        }
        let total_dcp_heads = dcp * q_h;
        let mut dcp_off = 0usize;
        while dcp_off < total_tokens {
            let ct = (total_tokens - dcp_off).min(dcp_ws.max_tokens);
            let po_ptr = d_dcp_partial_out.add(dcp_off * total_dcp_heads * 256);
            let pl_ptr = d_dcp_partial_lse.add(dcp_off * total_dcp_heads);
            let gate_chunk = (d_gate as *const u8).add(dcp_off * q_h * 256 * 2) as *const c_void;
            let out_chunk = (d_attn_out as *mut u8).add(dcp_off * q_h * 256 * 2) as *mut c_void;
            let mut dcp_args = dcp_ws.build_lse_reduce_args(
                po_ptr,
                pl_ptr,
                std::ptr::null_mut(),
                ct,
                total_dcp_heads,
            );
            if is_lse_base_on_e {
                dcp_args.is_lse_base_on_e = 1;
            }
            aot.dcp_direct_a2a_lse_reduce_gated_fp16(
                &dcp_args,
                gate_chunk,
                out_chunk,
                0,
                stream.raw(),
            )?;
            dcp_off += ct;
        }
        Ok(())
    }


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
        self.run_layer_seq_mixer_with_slot(
            cublas,
            layer_idx,
            view,
            eager,
            d_block_in_ptr,
            d_local_attn_out_ptr,
            local_kv_share,
            0,
        )
    }

    /// Execute one layer's QSA Main QKV projection (`q_proj`, `k_proj`, `v_proj`, optional
    /// `index_qk`), `qsa_split_qgate_fp16` into pre-allocated `(d_q_out, d_gate_out)`,
    /// `fused_qknorm_rope_kv_store` (or unfused fallback), and optional `local_kv_share` copies.
    ///
    /// When `keep_local_kv_buffers == false` (used by v0.2.2-beta9 `#5A` Stage 2 overlapped
    /// behind async `all_gather_i32`), transient `d_q_gate`/`d_k`/`d_v` are allocated inside an
    /// inner arena checkpoint and restored immediately upon return, returning four null pointers.
    #[allow(clippy::too_many_arguments)]
    unsafe fn run_qsa_main_qkv_and_kv_store(
        &mut self,
        cublas: &CublasHandle,
        layer_idx: usize,
        qsa_idx: usize,
        view: &StepView,
        allow_prefill_fast: bool,
        kv_fmt: i32,
        use_local_fp16_qsa_prefill: bool,
        kv_alloc_tokens: usize,
        d_block_in_ptr: *const c_void,
        d_q_out: *mut c_void,
        d_gate_out: *mut c_void,
        local_kv_share: Option<QsaLocalKvShare>,
        project_index_qk: bool,
        keep_local_kv_buffers: bool,
    ) -> Result<(*mut c_void, *mut c_void, *mut c_void, *mut c_void)> {
        let total_tokens = view.total_tokens;
        let q_h = self.qsa_q_heads;
        let kv_h = self.qsa_kv_heads;
        let q_out_cols = q_h * 512;
        let kv_out_cols = kv_h * 256;
        let humming_locks = self.humming_locks.raw_mut_ptr() as *mut i32;
        let d_block_in = RawConstPtr(d_block_in_ptr);
        let qsa_pool = &self.qsa_pools[qsa_idx];
        let AttentionBlockWeights::Qsa { ref w, .. } = self.layers[layer_idx].attn else {
            return Err(Sm75Error::Internal(format!(
                "run_qsa_main_qkv_and_kv_store called on non-QSA layer {layer_idx}"
            )));
        };
        let (idx_q_cols, idx_k_cols) = w
            .indexer
            .as_ref()
            .map(|i| (i.idx_heads * i.idx_dim, i.idx_dim))
            .unwrap_or((0, 0));

        let qkv_tmp_mark = if !keep_local_kv_buffers {
            Some(self.arena.checkpoint())
        } else {
            None
        };

        let body_res = (|| -> Result<(*mut c_void, *mut c_void, *mut c_void, *mut c_void)> {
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
                        let qi_ptr = if project_index_qk && idx_q_cols > 0 {
                            base.add(idx_off) as *mut c_void
                        } else {
                            std::ptr::null_mut()
                        };
                        let ki_ptr = if project_index_qk && idx_k_cols > 0 {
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
                        let fused_qkv_cols = q_out_cols + 2 * kv_out_cols;
                        let fused_qkv_bytes = total_tokens * fused_qkv_cols * 2;
                        // v0.2.2-beta10 (P0-1): Fuse Q+K+V projections (`[q_out_cols + 2*kv_out_cols, H]`)
                        // into 1 single GEMM + `FusedSplit3Table::split_fp16` so `d_block_in` is read ONCE
                        // instead of 3x (zero accuracy loss, falls back cleanly when arena is tight).
                        if self.arena.remaining_bytes()
                            >= fused_qkv_bytes.saturating_add(8 * 1024 * 1024)
                        {
                            let qkv_mark = self.arena.checkpoint();
                            let fused_res = (|| -> Result<()> {
                                let d_qkv = self.arena.alloc(fused_qkv_bytes)?;
                                linear_f16_nt(
                                    cublas,
                                    &self.aot,
                                    &self.stream,
                                    total_tokens,
                                    fused_qkv_cols,
                                    QWEN4_HIDDEN_SIZE,
                                    d_block_in.as_ptr(),
                                    w_base as *const c_void,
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
                        } else {
                            let w_q = w_base as *const c_void;
                            let w_k = w_base
                                .add(q_out_cols * QWEN4_HIDDEN_SIZE * 2)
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
                        }
                        let (qi_ptr, ki_ptr) = if project_index_qk && idx_q_cols > 0 {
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
                    let (qi_ptr, ki_ptr) = if let (true, true, Some(idx_w)) =
                        (project_index_qk, idx_q_cols > 0, index_qk_proj_fp16.as_ref())
                    {
                        if total_tokens == 1 {
                            let d_iqk = self.arena.alloc((idx_q_cols + idx_k_cols) * 2)?;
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
                            dispatch_native_fp8_ring_or_arena(
                                self.fp8_half_ring.as_mut(),
                                (layer_idx, FP8_DENSE_QSA_Q),
                                &self.aot,
                                cublas,
                                &self.stream,
                                &mut self.arena,
                                1,
                                d_block_in.as_ptr(),
                                w_q_fp8,
                                d_q_gate.as_mut_ptr(),
                                view.in_cuda_graph,
                            )?;
                            dispatch_native_fp8_ring_or_arena(
                                self.fp8_half_ring.as_mut(),
                                (layer_idx, FP8_DENSE_QSA_K),
                                &self.aot,
                                cublas,
                                &self.stream,
                                &mut self.arena,
                                1,
                                d_block_in.as_ptr(),
                                w_k_fp8,
                                d_k.as_mut_ptr(),
                                view.in_cuda_graph,
                            )?;
                            dispatch_native_fp8_ring_or_arena(
                                self.fp8_half_ring.as_mut(),
                                (layer_idx, FP8_DENSE_QSA_V),
                                &self.aot,
                                cublas,
                                &self.stream,
                                &mut self.arena,
                                1,
                                d_block_in.as_ptr(),
                                w_v_fp8,
                                d_v.as_mut_ptr(),
                                view.in_cuda_graph,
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
                                prefetch_native_fp8_dense(
                                    self.fp8_half_ring.as_mut(),
                                    &self.native_fp8_dense,
                                    (layer_idx, FP8_DENSE_QSA_K),
                                    &self.aot,
                                    view.in_cuda_graph,
                                );
                                dispatch_native_fp8_ring_or_arena(
                                    self.fp8_half_ring.as_mut(),
                                    (layer_idx, FP8_DENSE_QSA_Q),
                                    &self.aot,
                                    cublas,
                                    &self.stream,
                                    &mut self.arena,
                                    total_tokens,
                                    d_block_in.as_ptr(),
                                    w_q_fp8,
                                    d_q_gate.as_mut_ptr(),
                                    view.in_cuda_graph,
                                )?;
                                prefetch_native_fp8_dense(
                                    self.fp8_half_ring.as_mut(),
                                    &self.native_fp8_dense,
                                    (layer_idx, FP8_DENSE_QSA_V),
                                    &self.aot,
                                    view.in_cuda_graph,
                                );
                                dispatch_native_fp8_ring_or_arena(
                                    self.fp8_half_ring.as_mut(),
                                    (layer_idx, FP8_DENSE_QSA_K),
                                    &self.aot,
                                    cublas,
                                    &self.stream,
                                    &mut self.arena,
                                    total_tokens,
                                    d_block_in.as_ptr(),
                                    w_k_fp8,
                                    d_k.as_mut_ptr(),
                                    view.in_cuda_graph,
                                )?;
                                dispatch_native_fp8_ring_or_arena(
                                    self.fp8_half_ring.as_mut(),
                                    (layer_idx, FP8_DENSE_QSA_V),
                                    &self.aot,
                                    cublas,
                                    &self.stream,
                                    &mut self.arena,
                                    total_tokens,
                                    d_block_in.as_ptr(),
                                    w_v_fp8,
                                    d_v.as_mut_ptr(),
                                    view.in_cuda_graph,
                                )?;
                                prefetch_native_fp8_dense(
                                    self.fp8_half_ring.as_mut(),
                                    &self.native_fp8_dense,
                                    (layer_idx, FP8_DENSE_QSA_O),
                                    &self.aot,
                                    view.in_cuda_graph,
                                );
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
                                    self.cublaslt_int8_scratch_cap_bytes,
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
                    let (qi_ptr, ki_ptr) = if let (true, true, Some(idx_w)) =
                        (project_index_qk, idx_q_cols > 0, index_qk_proj_fp16.as_ref())
                    {
                        if total_tokens == 1 {
                            let d_iqk = self.arena.alloc((idx_q_cols + idx_k_cols) * 2)?;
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
                    let qsa_split_fused_prefill = allow_prefill_fast
                        && env_dense_int8_fused_prefill_enabled()
                        && self.aot.has_dense_prefill_int8_g128_fp16out_sm75()
                        && (q_proj.is_int8() || k_proj.is_int8() || v_proj.is_int8());
                    let qsa_use_prequant = total_tokens > 8
                        || self.decode_w8a8
                        || ((2..=8).contains(&total_tokens) && self.aot.has_transposed_tc_gemm());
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
                                    || ((2..=8).contains(&cm) && self.aot.has_transposed_tc_gemm())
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

            self.aot.qsa_split_qgate_fp16(
                d_q_gate_ptr,
                d_q_out,
                d_gate_out,
                total_tokens as i64,
                q_h as i32,
                256,
                self.stream.raw(),
            )?;

            let (kv_k_scale, kv_v_scale) = if kv_fmt == Sm75QsaKvFormat::Fp8 as i32 {
                (w.k_scale, w.v_scale)
            } else {
                (1.0f32, 1.0f32)
            };

            let mut fused_qknorm_rope_kv_done = false;
            if !use_local_fp16_qsa_prefill
                && view.d_mrope_pos_3d.is_null()
                && self.aot.has_fused_qknorm_rope_kv_store()
            {
                match self.aot.fused_qknorm_rope_kv_store(
                    d_q_out,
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
                    d_q_out,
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
                        d_q_out,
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
                        d_q_out,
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
            Ok((d_k_ptr, d_v_ptr, d_q_idx_ptr, d_k_idx_ptr))
        })();

        if let Some(mark) = qkv_tmp_mark {
            self.arena.restore(mark);
            body_res?;
            Ok((
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
            ))
        } else {
            body_res
        }
    }

    /// Unified type-safe Pool-2 compress-4 producer dispatching FP16 vs Page-Local INT8-SoA (`132 B/blk`).
    #[allow(clippy::too_many_arguments)]
    unsafe fn launch_qsa_compress_store(
        &self,
        raw_k_in: *const c_void,
        positions: *const i64,
        rope_positions: *const i64,
        token_to_req: *const i32,
        raw_k_ring: *mut c_void,
        k_ln_weight: *const c_void,
        comp_block_table: *const i32,
        comp_k_mut: CompKCacheMutPtr,
        num_tokens: i32,
        idx_dim: i32,
        comp_page_size: i32,
        comp_table_width: i32,
        rotary_dim: i32,
    ) -> Result<()> {
        match comp_k_mut {
            CompKCacheMutPtr::Fp16(dst) => self.aot.qsa_compress_store_fp16(
                raw_k_in,
                positions,
                rope_positions,
                token_to_req,
                raw_k_ring,
                k_ln_weight,
                comp_block_table,
                dst,
                num_tokens,
                idx_dim,
                QWEN4_QSA_COMPRESS_RATIO as i32,
                QWEN4_QSA_RING_CAP as i32,
                comp_page_size,
                comp_table_width,
                rotary_dim,
                QWEN4_ROPE_THETA,
                QWEN4_RMS_EPS,
                1,
                self.stream.raw(),
            ),
            CompKCacheMutPtr::Int8Soa(dst) => self.aot.qsa_compress_store_int8_soa(
                raw_k_in,
                positions,
                rope_positions,
                token_to_req,
                raw_k_ring,
                k_ln_weight,
                comp_block_table,
                dst,
                num_tokens,
                idx_dim,
                QWEN4_QSA_COMPRESS_RATIO as i32,
                QWEN4_QSA_RING_CAP as i32,
                comp_page_size,
                comp_table_width,
                rotary_dim,
                QWEN4_ROPE_THETA,
                QWEN4_RMS_EPS,
                1,
                self.stream.raw(),
            ),
        }
    }

    /// Unified type-safe Decode/Verify (`M=1..8`) Pool-2 scorer (CUDA-Graph-safe `__dp4a` for
    /// `Int8Soa`, existing HMMA `m16n8k8` / FP16 MQA for lossless `Fp16`).
    #[allow(clippy::too_many_arguments)]
    unsafe fn launch_qsa_decode_scorer(
        &self,
        q_idx: *const c_void,
        comp_k_ptr: CompKCachePtr,
        comp_block_table: *const i32,
        token_to_req: *const i32,
        visible_blocks: *const i32,
        scores_out: *mut f32,
        num_tokens: i32,
        num_reqs: i32,
        decode_query_len: i32,
        idx_heads: i32,
        idx_dim: i32,
        comp_page_size: i32,
        comp_table_width: i32,
        max_comp_blocks: i32,
    ) -> Result<()> {
        match comp_k_ptr {
            CompKCachePtr::Int8Soa(p) => self.aot.qsa_scorer_dp4a_int8_soa(
                q_idx,
                p,
                comp_block_table,
                token_to_req,
                visible_blocks,
                std::ptr::null(),
                scores_out,
                num_tokens,
                num_reqs,
                decode_query_len,
                idx_heads,
                idx_dim,
                comp_page_size,
                comp_table_width,
                max_comp_blocks,
                1.0f32,
                self.stream.raw(),
            ),
            CompKCachePtr::Fp16(p) => {
                let mut hmma_scored = false;
                if self.aot.has_qsa_union_scorer() {
                    match self.aot.qsa_scorer_hmma_m16n8k8(
                        q_idx,
                        p,
                        comp_block_table,
                        token_to_req,
                        visible_blocks,
                        std::ptr::null(),
                        scores_out,
                        num_tokens,
                        num_reqs,
                        decode_query_len,
                        idx_heads,
                        idx_dim,
                        comp_page_size,
                        comp_table_width,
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
                        q_idx,
                        p,
                        comp_block_table,
                        token_to_req,
                        visible_blocks,
                        scores_out,
                        num_tokens,
                        num_reqs,
                        decode_query_len,
                        idx_heads,
                        idx_dim,
                        comp_page_size,
                        comp_table_width,
                        max_comp_blocks,
                        1.0f32,
                        self.stream.raw(),
                    )?;
                }
                Ok(())
            }
        }
    }

    /// Unified type-safe Pool-2 ranged dequant to contiguous FP16 for rare eager/3D-MRoPE fallbacks.
    #[allow(clippy::too_many_arguments)]
    unsafe fn launch_qsa_dequant_pool2_to_fp16(
        &self,
        comp_k_ptr: CompKCachePtr,
        bt_row: *const i32,
        out_fp16: *mut c_void,
        k_start: i32,
        num_blocks_out: i32,
        comp_page_size: i32,
        max_blocks_per_seq: i32,
        idx_dim: i32,
    ) -> Result<()> {
        match comp_k_ptr {
            CompKCachePtr::Fp16(p) => self.aot.qsa_dequant_kv_range_fp16(
                p,
                std::ptr::null(),
                bt_row,
                std::ptr::null(),
                std::ptr::null(),
                out_fp16,
                std::ptr::null_mut(),
                k_start,
                num_blocks_out,
                self.num_kv_blocks as i32,
                comp_page_size,
                max_blocks_per_seq,
                1,
                0,
                idx_dim,
                Sm75QsaKvFormat::Fp16 as i32,
                self.stream.raw(),
            ),
            CompKCachePtr::Int8Soa(p) => self.aot.qsa_dequant_pool2_int8_soa_to_fp16(
                p,
                bt_row,
                out_fp16,
                k_start,
                num_blocks_out,
                self.num_kv_blocks as i32,
                comp_page_size,
                max_blocks_per_seq,
                idx_dim,
                self.stream.raw(),
            ),
        }
    }

    /// Run v0.2.2-beta9/beta11 Rev32K indexer + Top-512 (FP16 HMMA or INT8-SoA IMMA) or v0.2.2.0
    /// `qsa_indexer_causal_smem_fp16out` + `qsa_topk512_2pass_sorted` FP16 fallback over `my_count`
    /// rows of a single step-1 sequence, emitting strictly ascending `[my_count, 512]` block IDs
    /// into `dst_local_ptr`.
    ///
    /// When `q_idx_is_local == true`, `q_idx_base_ptr` starts at local row `0` (`[my_count, idx_q_cols]`),
    /// so passing `row_start_offset = 0` and `seq_start_pos = (em.h_token_vis_lens[g_row_base] - 1).max(0)`
    /// indexes `q_idx_loc[r_off + r]` AND computes the exact causal visibility
    /// `(orig_seq_start_pos + my_start + r_off + r + 1) / 4`.
    #[allow(clippy::too_many_arguments)]
    unsafe fn run_qsa_v0220_seq_score_topk512(
        &mut self,
        em: &EagerHostMeta<'_>,
        view: &StepView,
        slot: usize,
        tok_score_base: usize,
        my_start: usize,
        my_count: usize,
        seq_vis_blocks: i32,
        q_idx_base_ptr: *const c_void,
        q_idx_is_local: bool,
        idx_q_cols: usize,
        idx_dim: usize,
        comp_k_cache_ptr: CompKCachePtr,
        comp_page_size: usize,
        block_topk: i32,
        block_idx_stride: usize,
        d_dummy_u16_ptr: *const u16,
        dst_local_ptr: *mut i32,
        use_beta9_rev32k: bool,
    ) -> Result<()> {
        if my_count == 0 {
            return Ok(());
        }
        let bt_row = view.d_block_table.add(slot * view.table_width);
        let seq_vis_blk_u = seq_vis_blocks as usize;
        let effective_use_rev32k =
            use_beta9_rev32k || matches!(comp_k_cache_ptr, CompKCachePtr::Int8Soa(_));
        let smark = self.arena.checkpoint();
        let res = (|| -> Result<()> {
            if effective_use_rev32k {
                let arena_headroom = self
                    .arena
                    .remaining_bytes()
                    .saturating_sub(16 * 1024 * 1024)
                    .min(48 * 1024 * 1024);
                let mut row_chunk = my_count.min(1024).max(1);
                let mut ws_bytes = 0u64;
                loop {
                    self.aot.qsa_indexer_rev32k_workspace_bytes(
                        row_chunk as i32,
                        seq_vis_blocks,
                        &mut ws_bytes,
                    )?;
                    if (ws_bytes as usize) <= arena_headroom || row_chunk <= 1 {
                        break;
                    }
                    row_chunk = (row_chunk / 2).max(1);
                }
                let d_rev_ws = self.arena.alloc((ws_bytes as usize).max(16))?;
                let mut r_off = 0usize;
                while r_off < my_count {
                    let rc = (my_count - r_off).min(row_chunk);
                    let g_row_base = tok_score_base + my_start + r_off;
                    let seq_start_pos = (em.h_token_vis_lens[g_row_base] - 1).max(0);
                    let last_vis_blk = (em.h_token_vis_lens[g_row_base + rc - 1]
                        / (QWEN4_QSA_COMPRESS_RATIO as i32))
                        .clamp(1, seq_vis_blocks);
                    let q_row_off = if q_idx_is_local { r_off } else { g_row_base };
                    let q_chunk = (q_idx_base_ptr as *const u8)
                        .add(q_row_off * idx_q_cols * 2)
                        as *const c_void;
                    match comp_k_cache_ptr {
                        CompKCachePtr::Fp16(p) => self.aot.qsa_indexer_rev32k_topk512_fp16(
                            q_chunk,
                            p,
                            bt_row,
                            std::ptr::null(),
                            dst_local_ptr.add(r_off * block_idx_stride),
                            d_rev_ws.as_mut_ptr(),
                            ws_bytes,
                            rc as i32,
                            0,
                            seq_start_pos,
                            last_vis_blk,
                            comp_page_size as i32,
                            view.table_width as i32,
                            idx_dim as i32,
                            1.0f32,
                            self.stream.raw(),
                        )?,
                        CompKCachePtr::Int8Soa(p) => self.aot.qsa_indexer_rev32k_int8_soa_sm75(
                            q_chunk,
                            p,
                            bt_row,
                            std::ptr::null(),
                            dst_local_ptr.add(r_off * block_idx_stride),
                            d_rev_ws.as_mut_ptr(),
                            ws_bytes,
                            rc as i32,
                            0,
                            seq_start_pos,
                            last_vis_blk,
                            comp_page_size as i32,
                            view.table_width as i32,
                            idx_dim as i32,
                            1.0f32,
                            self.stream.raw(),
                        )?,
                    }
                    r_off += rc;
                }
            } else {
                let CompKCachePtr::Fp16(comp_k_fp16_ptr) = comp_k_cache_ptr else {
                    return Err(Sm75Error::Internal(
                        "INT8-SoA Pool-2 requires Rev32K INT8 indexer".to_string(),
                    ));
                };
                // Fallback: v0.2.2.0 2B ord15 u16 causal SMEM scorer + 2-pass sorted TopK-512.
                let score_budget = self
                    .arena
                    .remaining_bytes()
                    .saturating_sub(32 * 1024 * 1024)
                    .min(64 * 1024 * 1024)
                    .max(seq_vis_blk_u.max(1) * 2);
                let cap_rows = (score_budget / (seq_vis_blk_u.max(1) * 2)).clamp(1, 1024);
                let row_chunk = my_count.min(cap_rows);
                let d_scores_u16 = self.arena.alloc_typed::<u16>(row_chunk * seq_vis_blk_u)?;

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
                            d_dummy_u16_ptr,
                            view.d_visible_blocks.add(g_row_base),
                            dst_local_ptr.add(r_off * block_idx_stride),
                            rc as i32,
                            last_vis_blk,
                            block_topk,
                            self.stream.raw(),
                        )?;
                    } else {
                        let q_row_off = if q_idx_is_local { r_off } else { g_row_base };
                        let q_chunk = (q_idx_base_ptr as *const u8)
                            .add(q_row_off * idx_q_cols * 2)
                            as *const c_void;
                        self.aot.qsa_indexer_causal_smem_fp16out(
                            q_chunk,
                            comp_k_fp16_ptr,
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
            Ok(())
        })();
        self.arena.restore(smark);
        res
    }

    /// Execute one layer's GDN or QSA sequence mixer (`d_block_in_ptr -> d_local_attn_out_ptr`)
    /// with explicit microbatch ping-pong slot `mb_slot` (`0` or `1`) for slot-aware async
    /// `all_gather_i32` submission (v0.2.2-beta9 `#5A`).
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn run_layer_seq_mixer_with_slot(
        &mut self,
        cublas: &CublasHandle,
        layer_idx: usize,
        view: &StepView,
        eager: Option<&EagerHostMeta<'_>>,
        d_block_in_ptr: *const c_void,
        d_local_attn_out_ptr: *mut c_void,
        local_kv_share: Option<QsaLocalKvShare>,
        mb_slot: usize,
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
        let attn_dispatch = match self.layers[layer_idx].attn {
            AttentionBlockWeights::Gdn { gdn_idx, .. } => (true, gdn_idx),
            AttentionBlockWeights::Qsa { qsa_idx, .. } => (false, qsa_idx),
        };
        if attn_dispatch.0 {
            let gdn_idx = attn_dispatch.1;
            let AttentionBlockWeights::Gdn { ref w, .. } = self.layers[layer_idx].attn else {
                unreachable!()
            };
            {
                let t_gdn = prof_begin_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on)?;
                if !view.in_cuda_graph {
                    self.stage_profiler
                        .start_stage_on_stream(PrefillStageKind::Gdn, Some(&self.stream));
                }
                let q_h = self.gdn_q_heads;
                let v_h = self.gdn_v_heads;
                let conv_ch = self.gdn_conv_ch;
                let v_span = v_h * 128;
                let use_fused_conv_l2 = allow_prefill_fast
                    && !use_spec_state_kernels
                    && env_gdn_fused_conv_l2_enabled()
                    && self.aot.has_gdn_conv1d_split_l2norm_fp16();
                let use_strided_gdn = !view.in_cuda_graph
                    && total_tokens > 1
                    && use_fused_conv_l2
                    && self.beta9_moe_gdn_strided
                    && self.aot.has_beta9_moe_gdn_strided()
                    && (self.max_spec_slots <= 1 || eager.is_some());

                // Returns `(d_qkv_ptr, x_row_stride, d_z_ptr, z_tok_stride, d_a_or_ab_ptr, d_b_ptr, ab_tok_stride)`.
                // When `ab_tok_stride > 0`, `d_a_or_ab_ptr` points to fused strided `ab` (`a[v_h]; b[v_h]`).
                let (
                    d_qkv_ptr,
                    x_row_stride,
                    d_z_ptr,
                    z_tok_stride,
                    d_a_ptr,
                    d_b_ptr,
                    ab_tok_stride,
                ) = match &w.in_proj {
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
                                conv_ch,
                                base.add(conv_ch * 2) as *const c_void,
                                v_span,
                                base.add((conv_ch + v_span) * 2) as *const c_void,
                                base.add((conv_ch + v_span + v_h) * 2) as *const c_void,
                                0usize,
                            )
                        } else if use_strided_gdn {
                            // v0.2.2-beta9 #4C: Single fused GEMM `[T, 3088, 2048]` -> zero split!
                            let total_out = conv_ch + v_span + 2 * v_h;
                            let d_all = self.arena.alloc(total_tokens * total_out * 2)?;
                            linear_f16_nt(
                                cublas,
                                &self.aot,
                                &self.stream,
                                total_tokens,
                                total_out,
                                QWEN4_HIDDEN_SIZE,
                                d_block_in.as_ptr(),
                                in_proj_all.as_ptr(),
                                d_all.as_mut_ptr(),
                            )?;
                            let base = d_all.as_ptr() as *const u8;
                            (
                                base as *const c_void,
                                total_out,
                                base.add(conv_ch * 2) as *const c_void,
                                total_out,
                                base.add((conv_ch + v_span) * 2) as *const c_void,
                                std::ptr::null(),
                                total_out,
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
                            (
                                d_qkv.as_ptr(),
                                conv_ch,
                                d_z.as_ptr(),
                                v_span,
                                d_a.as_ptr(),
                                d_b.as_ptr(),
                                0usize,
                            )
                        }
                    }
                    GdnInProjWeights::FusedInt8 {
                        in_proj_qkvz,
                        in_proj_ab_fp16,
                    } => {
                        let (d_a_ptr, d_b_ptr, ab_stride) = if total_tokens == 1 {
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
                            (
                                base as *const c_void,
                                base.add(v_h * 2) as *const c_void,
                                0usize,
                            )
                        } else if use_strided_gdn {
                            // v0.2.2-beta9 #4C: Single fused `ab` GEMM `[T, 2*v_h, 2048]` (`ab_tok_stride = 2*v_h`).
                            let d_ab = self.arena.alloc(total_tokens * 2 * v_h * 2)?;
                            linear_f16_nt(
                                cublas,
                                &self.aot,
                                &self.stream,
                                total_tokens,
                                2 * v_h,
                                QWEN4_HIDDEN_SIZE,
                                d_block_in.as_ptr(),
                                in_proj_ab_fp16.as_ptr(),
                                d_ab.as_mut_ptr(),
                            )?;
                            (d_ab.as_ptr(), std::ptr::null(), 2 * v_h)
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
                            (d_a.as_ptr(), d_b.as_ptr(), 0usize)
                        };
                        if total_tokens == 1 {
                            if let Some(w_qkvz_fp8) =
                                self.native_fp8_dense.get(&(layer_idx, FP8_DENSE_GDN_QKVZ))
                            {
                                let d_qkvz = self.arena.alloc((conv_ch + v_span) * 2)?;
                                dispatch_native_fp8_ring_or_arena(
                                    self.fp8_half_ring.as_mut(),
                                    (layer_idx, FP8_DENSE_GDN_QKVZ),
                                    &self.aot,
                                    cublas,
                                    &self.stream,
                                    &mut self.arena,
                                    1,
                                    d_block_in.as_ptr(),
                                    w_qkvz_fp8,
                                    d_qkvz.as_mut_ptr(),
                                    view.in_cuda_graph,
                                )?;
                                let base = d_qkvz.as_ptr() as *const u8;
                                (
                                    base as *const c_void,
                                    conv_ch,
                                    base.add(conv_ch * 2) as *const c_void,
                                    v_span,
                                    d_a_ptr,
                                    d_b_ptr,
                                    ab_stride,
                                )
                            } else if let (Some(w_qkv_fp8), Some(w_z_fp8)) = (
                                self.native_fp8_dense.get(&(layer_idx, FP8_DENSE_GDN_QKV)),
                                self.native_fp8_dense.get(&(layer_idx, FP8_DENSE_GDN_Z)),
                            ) {
                                let d_qkv = self.arena.alloc(conv_ch * 2)?;
                                let d_z = self.arena.alloc(v_span * 2)?;
                                dispatch_native_fp8_ring_or_arena(
                                    self.fp8_half_ring.as_mut(),
                                    (layer_idx, FP8_DENSE_GDN_QKV),
                                    &self.aot,
                                    cublas,
                                    &self.stream,
                                    &mut self.arena,
                                    1,
                                    d_block_in.as_ptr(),
                                    w_qkv_fp8,
                                    d_qkv.as_mut_ptr(),
                                    view.in_cuda_graph,
                                )?;
                                dispatch_native_fp8_ring_or_arena(
                                    self.fp8_half_ring.as_mut(),
                                    (layer_idx, FP8_DENSE_GDN_Z),
                                    &self.aot,
                                    cublas,
                                    &self.stream,
                                    &mut self.arena,
                                    1,
                                    d_block_in.as_ptr(),
                                    w_z_fp8,
                                    d_z.as_mut_ptr(),
                                    view.in_cuda_graph,
                                )?;
                                (
                                    d_qkv.as_ptr(),
                                    conv_ch,
                                    d_z.as_ptr(),
                                    v_span,
                                    d_a_ptr,
                                    d_b_ptr,
                                    ab_stride,
                                )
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
                                    conv_ch,
                                    base.add(conv_ch * 2) as *const c_void,
                                    v_span,
                                    d_a_ptr,
                                    d_b_ptr,
                                    ab_stride,
                                )
                            }
                        } else if use_strided_gdn {
                            // v0.2.2-beta9 #4C: Single fused `qkvz` GEMM `[T, 3072, 2048]` across
                            // Dual-FP16 (`FP8_DENSE_GDN_QKVZ`), NativeFp8 (`FP8_DENSE_GDN_QKVZ` +
                            // async `FP8_DENSE_GDN_OUT` prefetch), and FusedInt8 (`in_proj_qkvz`,
                            // zero `split_fp16`!). Falls back cleanly to separate QKV/Z if only
                            // split Dual-FP16 / NativeFp8 entries are populated.
                            let qkvz_cols = conv_ch + v_span;
                            if self.dual_fp16_gdn_qkvz_fused {
                                if let Some(w_qkvz_f16) =
                                    self.dual_fp16_dense.get(&(layer_idx, FP8_DENSE_GDN_QKVZ))
                                {
                                    let d_qkvz = self.arena.alloc(total_tokens * qkvz_cols * 2)?;
                                    cublas.gemm_f16_row_major_nt_on_stream(
                                        total_tokens as i32,
                                        qkvz_cols as i32,
                                        QWEN4_HIDDEN_SIZE as i32,
                                        1.0,
                                        d_block_in.as_ptr(),
                                        w_qkvz_f16.as_ptr(),
                                        0.0,
                                        d_qkvz.as_mut_ptr(),
                                        &self.stream,
                                    )?;
                                    let base = d_qkvz.as_ptr() as *const u8;
                                    (
                                        base as *const c_void,
                                        qkvz_cols,
                                        base.add(conv_ch * 2) as *const c_void,
                                        qkvz_cols,
                                        d_a_ptr,
                                        d_b_ptr,
                                        ab_stride,
                                    )
                                } else if let (Some(w_qkv_f16), Some(w_z_f16)) = (
                                    self.dual_fp16_dense.get(&(layer_idx, FP8_DENSE_GDN_QKV)),
                                    self.dual_fp16_dense.get(&(layer_idx, FP8_DENSE_GDN_Z)),
                                ) {
                                    let d_qkv = self.arena.alloc(total_tokens * conv_ch * 2)?;
                                    let d_z = self.arena.alloc(total_tokens * v_span * 2)?;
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
                                    (
                                        d_qkv.as_ptr(),
                                        conv_ch,
                                        d_z.as_ptr(),
                                        v_span,
                                        d_a_ptr,
                                        d_b_ptr,
                                        ab_stride,
                                    )
                                } else if let Some(w_qkvz_fp8) =
                                    self.native_fp8_dense.get(&(layer_idx, FP8_DENSE_GDN_QKVZ))
                                {
                                    let d_qkvz = self.arena.alloc(total_tokens * qkvz_cols * 2)?;
                                    dispatch_native_fp8_ring_or_arena(
                                        self.fp8_half_ring.as_mut(),
                                        (layer_idx, FP8_DENSE_GDN_QKVZ),
                                        &self.aot,
                                        cublas,
                                        &self.stream,
                                        &mut self.arena,
                                        total_tokens,
                                        d_block_in.as_ptr(),
                                        w_qkvz_fp8,
                                        d_qkvz.as_mut_ptr(),
                                        view.in_cuda_graph,
                                    )?;
                                    prefetch_native_fp8_dense(
                                        self.fp8_half_ring.as_mut(),
                                        &self.native_fp8_dense,
                                        (layer_idx, FP8_DENSE_GDN_OUT),
                                        &self.aot,
                                        view.in_cuda_graph,
                                    );
                                    let base = d_qkvz.as_ptr() as *const u8;
                                    (
                                        base as *const c_void,
                                        qkvz_cols,
                                        base.add(conv_ch * 2) as *const c_void,
                                        qkvz_cols,
                                        d_a_ptr,
                                        d_b_ptr,
                                        ab_stride,
                                    )
                                } else if let (Some(w_qkv_fp8), Some(w_z_fp8)) = (
                                    self.native_fp8_dense.get(&(layer_idx, FP8_DENSE_GDN_QKV)),
                                    self.native_fp8_dense.get(&(layer_idx, FP8_DENSE_GDN_Z)),
                                ) {
                                    let d_qkv = self.arena.alloc(total_tokens * conv_ch * 2)?;
                                    let d_z = self.arena.alloc(total_tokens * v_span * 2)?;
                                    prefetch_native_fp8_dense(
                                        self.fp8_half_ring.as_mut(),
                                        &self.native_fp8_dense,
                                        (layer_idx, FP8_DENSE_GDN_Z),
                                        &self.aot,
                                        view.in_cuda_graph,
                                    );
                                    dispatch_native_fp8_ring_or_arena(
                                        self.fp8_half_ring.as_mut(),
                                        (layer_idx, FP8_DENSE_GDN_QKV),
                                        &self.aot,
                                        cublas,
                                        &self.stream,
                                        &mut self.arena,
                                        total_tokens,
                                        d_block_in.as_ptr(),
                                        w_qkv_fp8,
                                        d_qkv.as_mut_ptr(),
                                        view.in_cuda_graph,
                                    )?;
                                    prefetch_native_fp8_dense(
                                        self.fp8_half_ring.as_mut(),
                                        &self.native_fp8_dense,
                                        (layer_idx, FP8_DENSE_GDN_OUT),
                                        &self.aot,
                                        view.in_cuda_graph,
                                    );
                                    dispatch_native_fp8_ring_or_arena(
                                        self.fp8_half_ring.as_mut(),
                                        (layer_idx, FP8_DENSE_GDN_Z),
                                        &self.aot,
                                        cublas,
                                        &self.stream,
                                        &mut self.arena,
                                        total_tokens,
                                        d_block_in.as_ptr(),
                                        w_z_fp8,
                                        d_z.as_mut_ptr(),
                                        view.in_cuda_graph,
                                    )?;
                                    (
                                        d_qkv.as_ptr(),
                                        conv_ch,
                                        d_z.as_ptr(),
                                        v_span,
                                        d_a_ptr,
                                        d_b_ptr,
                                        ab_stride,
                                    )
                                } else {
                                    let d_qkvz = self.arena.alloc(total_tokens * qkvz_cols * 2)?;
                                    let mut qkvz_done = false;
                                    if let DenseLinearWeight::Int8W8A8(flat) = in_proj_qkvz {
                                        qkvz_done = try_dispatch_qwen4_cublaslt_int8_prefill(
                                            &self.aot,
                                            cublas,
                                            &self.stream,
                                            &mut self.arena,
                                            allow_prefill_fast,
                                            self.cublaslt_int8_scratch_cap_bytes,
                                            total_tokens,
                                            qkvz_cols,
                                            QWEN4_HIDDEN_SIZE,
                                            d_block_in.as_ptr(),
                                            flat,
                                            d_qkvz.as_mut_ptr(),
                                        )?;
                                    }
                                    if !qkvz_done {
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
                                            qkvz_cols,
                                            QWEN4_HIDDEN_SIZE,
                                            d_block_in.as_ptr(),
                                            in_proj_qkvz,
                                            d_qkvz.as_mut_ptr(),
                                        )?;
                                    }
                                    let base = d_qkvz.as_ptr() as *const u8;
                                    (
                                        base as *const c_void,
                                        qkvz_cols,
                                        base.add(conv_ch * 2) as *const c_void,
                                        qkvz_cols,
                                        d_a_ptr,
                                        d_b_ptr,
                                        ab_stride,
                                    )
                                }
                            } else if let (Some(w_qkv_f16), Some(w_z_f16)) = (
                                self.dual_fp16_dense.get(&(layer_idx, FP8_DENSE_GDN_QKV)),
                                self.dual_fp16_dense.get(&(layer_idx, FP8_DENSE_GDN_Z)),
                            ) {
                                let d_qkv = self.arena.alloc(total_tokens * conv_ch * 2)?;
                                let d_z = self.arena.alloc(total_tokens * v_span * 2)?;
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
                                (
                                    d_qkv.as_ptr(),
                                    conv_ch,
                                    d_z.as_ptr(),
                                    v_span,
                                    d_a_ptr,
                                    d_b_ptr,
                                    ab_stride,
                                )
                            } else if let Some(w_qkvz_fp8) =
                                self.native_fp8_dense.get(&(layer_idx, FP8_DENSE_GDN_QKVZ))
                            {
                                let d_qkvz = self.arena.alloc(total_tokens * qkvz_cols * 2)?;
                                dispatch_native_fp8_ring_or_arena(
                                    self.fp8_half_ring.as_mut(),
                                    (layer_idx, FP8_DENSE_GDN_QKVZ),
                                    &self.aot,
                                    cublas,
                                    &self.stream,
                                    &mut self.arena,
                                    total_tokens,
                                    d_block_in.as_ptr(),
                                    w_qkvz_fp8,
                                    d_qkvz.as_mut_ptr(),
                                    view.in_cuda_graph,
                                )?;
                                prefetch_native_fp8_dense(
                                    self.fp8_half_ring.as_mut(),
                                    &self.native_fp8_dense,
                                    (layer_idx, FP8_DENSE_GDN_OUT),
                                    &self.aot,
                                    view.in_cuda_graph,
                                );
                                let base = d_qkvz.as_ptr() as *const u8;
                                (
                                    base as *const c_void,
                                    qkvz_cols,
                                    base.add(conv_ch * 2) as *const c_void,
                                    qkvz_cols,
                                    d_a_ptr,
                                    d_b_ptr,
                                    ab_stride,
                                )
                            } else if let (Some(w_qkv_fp8), Some(w_z_fp8)) = (
                                self.native_fp8_dense.get(&(layer_idx, FP8_DENSE_GDN_QKV)),
                                self.native_fp8_dense.get(&(layer_idx, FP8_DENSE_GDN_Z)),
                            ) {
                                let d_qkv = self.arena.alloc(total_tokens * conv_ch * 2)?;
                                let d_z = self.arena.alloc(total_tokens * v_span * 2)?;
                                prefetch_native_fp8_dense(
                                    self.fp8_half_ring.as_mut(),
                                    &self.native_fp8_dense,
                                    (layer_idx, FP8_DENSE_GDN_Z),
                                    &self.aot,
                                    view.in_cuda_graph,
                                );
                                dispatch_native_fp8_ring_or_arena(
                                    self.fp8_half_ring.as_mut(),
                                    (layer_idx, FP8_DENSE_GDN_QKV),
                                    &self.aot,
                                    cublas,
                                    &self.stream,
                                    &mut self.arena,
                                    total_tokens,
                                    d_block_in.as_ptr(),
                                    w_qkv_fp8,
                                    d_qkv.as_mut_ptr(),
                                    view.in_cuda_graph,
                                )?;
                                prefetch_native_fp8_dense(
                                    self.fp8_half_ring.as_mut(),
                                    &self.native_fp8_dense,
                                    (layer_idx, FP8_DENSE_GDN_OUT),
                                    &self.aot,
                                    view.in_cuda_graph,
                                );
                                dispatch_native_fp8_ring_or_arena(
                                    self.fp8_half_ring.as_mut(),
                                    (layer_idx, FP8_DENSE_GDN_Z),
                                    &self.aot,
                                    cublas,
                                    &self.stream,
                                    &mut self.arena,
                                    total_tokens,
                                    d_block_in.as_ptr(),
                                    w_z_fp8,
                                    d_z.as_mut_ptr(),
                                    view.in_cuda_graph,
                                )?;
                                (
                                    d_qkv.as_ptr(),
                                    conv_ch,
                                    d_z.as_ptr(),
                                    v_span,
                                    d_a_ptr,
                                    d_b_ptr,
                                    ab_stride,
                                )
                            } else {
                                let d_qkvz = self.arena.alloc(total_tokens * qkvz_cols * 2)?;
                                let mut qkvz_done = false;
                                if let DenseLinearWeight::Int8W8A8(flat) = in_proj_qkvz {
                                    qkvz_done = try_dispatch_qwen4_cublaslt_int8_prefill(
                                        &self.aot,
                                        cublas,
                                        &self.stream,
                                        &mut self.arena,
                                        allow_prefill_fast,
                                        self.cublaslt_int8_scratch_cap_bytes,
                                        total_tokens,
                                        qkvz_cols,
                                        QWEN4_HIDDEN_SIZE,
                                        d_block_in.as_ptr(),
                                        flat,
                                        d_qkvz.as_mut_ptr(),
                                    )?;
                                }
                                if !qkvz_done {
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
                                        qkvz_cols,
                                        QWEN4_HIDDEN_SIZE,
                                        d_block_in.as_ptr(),
                                        in_proj_qkvz,
                                        d_qkvz.as_mut_ptr(),
                                    )?;
                                }
                                let base = d_qkvz.as_ptr() as *const u8;
                                (
                                    base as *const c_void,
                                    qkvz_cols,
                                    base.add(conv_ch * 2) as *const c_void,
                                    qkvz_cols,
                                    d_a_ptr,
                                    d_b_ptr,
                                    ab_stride,
                                )
                            }
                        } else {
                            let d_qkv = self.arena.alloc(total_tokens * conv_ch * 2)?;
                            let d_z = self.arena.alloc(total_tokens * v_span * 2)?;
                            // P0-3 native FP8 or P0-2/P0-3 cuBLASLt INT8 direct row-sliced GEMM:
                            // eliminates fused `d_qkvz` buffer AND 2x redundant `moe_gather`!
                            let mut direct_done = false;
                            if allow_prefill_fast {
                                if let Some(w_qkvz_f16) =
                                    self.dual_fp16_dense.get(&(layer_idx, FP8_DENSE_GDN_QKVZ))
                                {
                                    let w_base = w_qkvz_f16.as_ptr() as *const u8;
                                    cublas.gemm_f16_row_major_nt_on_stream(
                                        total_tokens as i32,
                                        conv_ch as i32,
                                        QWEN4_HIDDEN_SIZE as i32,
                                        1.0,
                                        d_block_in.as_ptr(),
                                        w_base as *const c_void,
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
                                        w_base.add(conv_ch * QWEN4_HIDDEN_SIZE * 2)
                                            as *const c_void,
                                        0.0,
                                        d_z.as_mut_ptr(),
                                        &self.stream,
                                    )?;
                                    direct_done = true;
                                } else if let (Some(w_qkv_f16), Some(w_z_f16)) = (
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
                                if let Some(w_qkvz_fp8) =
                                    self.native_fp8_dense.get(&(layer_idx, FP8_DENSE_GDN_QKVZ))
                                {
                                    let qkvz_mark = self.arena.checkpoint();
                                    let split_res = (|| -> Result<()> {
                                        let d_qkvz = self
                                            .arena
                                            .alloc(total_tokens * (conv_ch + v_span) * 2)?;
                                        dispatch_native_fp8_ring_or_arena(
                                            self.fp8_half_ring.as_mut(),
                                            (layer_idx, FP8_DENSE_GDN_QKVZ),
                                            &self.aot,
                                            cublas,
                                            &self.stream,
                                            &mut self.arena,
                                            total_tokens,
                                            d_block_in.as_ptr(),
                                            w_qkvz_fp8,
                                            d_qkvz.as_mut_ptr(),
                                            view.in_cuda_graph,
                                        )?;
                                        prefetch_native_fp8_dense(
                                            self.fp8_half_ring.as_mut(),
                                            &self.native_fp8_dense,
                                            (layer_idx, FP8_DENSE_GDN_OUT),
                                            &self.aot,
                                            view.in_cuda_graph,
                                        );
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
                                    split_res?;
                                    direct_done = true;
                                } else if let (Some(w_qkv_fp8), Some(w_z_fp8)) = (
                                    self.native_fp8_dense.get(&(layer_idx, FP8_DENSE_GDN_QKV)),
                                    self.native_fp8_dense.get(&(layer_idx, FP8_DENSE_GDN_Z)),
                                ) {
                                    prefetch_native_fp8_dense(
                                        self.fp8_half_ring.as_mut(),
                                        &self.native_fp8_dense,
                                        (layer_idx, FP8_DENSE_GDN_Z),
                                        &self.aot,
                                        view.in_cuda_graph,
                                    );
                                    dispatch_native_fp8_ring_or_arena(
                                        self.fp8_half_ring.as_mut(),
                                        (layer_idx, FP8_DENSE_GDN_QKV),
                                        &self.aot,
                                        cublas,
                                        &self.stream,
                                        &mut self.arena,
                                        total_tokens,
                                        d_block_in.as_ptr(),
                                        w_qkv_fp8,
                                        d_qkv.as_mut_ptr(),
                                        view.in_cuda_graph,
                                    )?;
                                    prefetch_native_fp8_dense(
                                        self.fp8_half_ring.as_mut(),
                                        &self.native_fp8_dense,
                                        (layer_idx, FP8_DENSE_GDN_OUT),
                                        &self.aot,
                                        view.in_cuda_graph,
                                    );
                                    dispatch_native_fp8_ring_or_arena(
                                        self.fp8_half_ring.as_mut(),
                                        (layer_idx, FP8_DENSE_GDN_Z),
                                        &self.aot,
                                        cublas,
                                        &self.stream,
                                        &mut self.arena,
                                        total_tokens,
                                        d_block_in.as_ptr(),
                                        w_z_fp8,
                                        d_z.as_mut_ptr(),
                                        view.in_cuda_graph,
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
                                        self.cublaslt_int8_scratch_cap_bytes,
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
                            (
                                d_qkv.as_ptr(),
                                conv_ch,
                                d_z.as_ptr(),
                                v_span,
                                d_a_ptr,
                                d_b_ptr,
                                ab_stride,
                            )
                        }
                    }
                    GdnInProjWeights::Split {
                        in_proj_qkv,
                        in_proj_z,
                        in_proj_ab_fp16,
                    } => {
                        let d_qkv = self.arena.alloc(total_tokens * conv_ch * 2)?;
                        let d_z = self.arena.alloc(total_tokens * v_span * 2)?;
                        let (d_a_ptr, d_b_ptr, ab_stride) = if total_tokens == 1 {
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
                            (
                                base as *const c_void,
                                base.add(v_h * 2) as *const c_void,
                                0usize,
                            )
                        } else if use_strided_gdn {
                            let d_ab = self.arena.alloc(total_tokens * 2 * v_h * 2)?;
                            linear_f16_nt(
                                cublas,
                                &self.aot,
                                &self.stream,
                                total_tokens,
                                2 * v_h,
                                QWEN4_HIDDEN_SIZE,
                                d_block_in.as_ptr(),
                                in_proj_ab_fp16.as_ptr(),
                                d_ab.as_mut_ptr(),
                            )?;
                            (d_ab.as_ptr(), std::ptr::null(), 2 * v_h)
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
                            (d_a.as_ptr(), d_b.as_ptr(), 0usize)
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
                        (
                            d_qkv.as_ptr(),
                            conv_ch,
                            d_z.as_ptr(),
                            v_span,
                            d_a_ptr,
                            d_b_ptr,
                            ab_stride,
                        )
                    }
                };

                let d_q = self.arena.alloc(total_tokens * q_h * 128 * 2)?;
                let d_k = self.arena.alloc(total_tokens * q_h * 128 * 2)?;
                let d_v = self.arena.alloc(total_tokens * v_span * 2)?;
                let d_g = self.arena.alloc_typed::<f32>(total_tokens * v_h)?;
                let d_beta = self.arena.alloc_typed::<f32>(total_tokens * v_h)?;
                let d_o_raw = self.arena.alloc(total_tokens * v_span * 2)?;
                let d_o_gated = self.arena.alloc(total_tokens * v_span * 2)?;

                let gdn_pool = &self.gdn_pools[gdn_idx];
                let gdn_layout = GdnStateLayout::new(q_h, v_h, 128, 4, self.max_spec_slots);
                let gdn_eager = eager.map(|em| GdnEagerHostRefs {
                    cu_seqlens: em.h_cu_seqlens,
                    state_indices: em.h_state_indices,
                    prev_accepted_slots: em.h_prev_accepted_slots,
                    mid_ckpt_rel_offsets: em.h_mid_ckpt_rel_offsets,
                    mid_ckpt_slots: em.h_mid_ckpt_slots,
                });
                let ckpt_dst = GdnLayerCkptDst {
                    conv_ckpt_base: self
                        .pool3_bank
                        .gdn_conv()
                        .get(gdn_idx)
                        .map_or(std::ptr::null_mut(), |b| b.raw_mut_ptr() as *mut u8),
                    ssm_ckpt_base: self
                        .pool3_bank
                        .gdn_ssm()
                        .get(gdn_idx)
                        .map_or(std::ptr::null_mut(), |b| b.raw_mut_ptr() as *mut u8),
                    capacity_slots: self.pool3_bank.capacity_slots(),
                };
                let gdn_params = GdnStepParams {
                    layout: gdn_layout,
                    total_tokens,
                    num_seqs,
                    max_seq_tokens: view.max_seq_tokens,
                    eps: QWEN4_RMS_EPS,
                    in_cuda_graph: view.in_cuda_graph,
                    has_prefill: view.has_prefill,
                    is_spec_verify: view.is_spec_verify,
                    is_all_single_token: view.is_all_single_token,
                    allow_prefill_fast,
                    use_spec_state_kernels,
                    conv_is_prefill,
                    d_cu_seqlens: view.d_cu_seqlens,
                    conv_cu_ptr,
                    d_state_indices: view.d_state_indices,
                    d_prev_accepted_slots: view.d_prev_accepted_slots,
                    eager: gdn_eager,
                    ckpt_dst,
                };

                // Pool3 mid-chunk GDN Conv checkpoint capture BEFORE causal conv overwrites `conv_state`.
                gdn_capture_mid_chunk_conv_ckpt_strided(
                    &self.runtime,
                    &self.stream,
                    &gdn_params,
                    d_qkv_ptr,
                    gdn_pool.conv_state.as_ptr(),
                    x_row_stride,
                )?;

                // Fused GDN Conv1D + Split Q/K/V + L2Norm (strided prefill when `#4C` fused,
                // else contiguous fused prefill or exact 2-kernel decode/spec path).
                if use_strided_gdn && x_row_stride != conv_ch {
                    if self.max_spec_slots > 1 {
                        let fconv_mark = self.arena.checkpoint();
                        let row_bytes = conv_ch * 2;
                        let st3_bytes = gdn_layout.conv_hist_bytes();
                        let wide_bytes = gdn_layout.conv_wide_slot_bytes();
                        let d_tmp_c = self.arena.alloc(num_seqs * st3_bytes)?;
                        let em = eager
                            .expect("eager host meta required for strided prefill conv");
                        let conv_res = (|| -> Result<()> {
                            for s in 0..num_seqs {
                                let slot = em.h_state_indices[s] as usize;
                                let prev = em.h_prev_accepted_slots[s] as usize;
                                let src = (gdn_pool.conv_state.as_ptr() as *const u8)
                                    .add(slot * wide_bytes + prev * row_bytes)
                                    as *const c_void;
                                let dst = (d_tmp_c.as_mut_ptr() as *mut u8)
                                    .add(s * st3_bytes)
                                    as *mut c_void;
                                self.runtime.memcpy_d2d_async(
                                    dst,
                                    src,
                                    st3_bytes,
                                    &self.stream,
                                )?;
                            }
                            self.aot.gdn_conv1d_split_l2norm_strided_fp16(
                                d_qkv_ptr,
                                x_row_stride as i32,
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
                            )?;
                            for s in 0..num_seqs {
                                let slot = em.h_state_indices[s] as usize;
                                let src = (d_tmp_c.as_ptr() as *const u8)
                                    .add(s * st3_bytes)
                                    as *const c_void;
                                let dst = (gdn_pool.conv_state.raw_mut_ptr() as *mut u8)
                                    .add(slot * wide_bytes)
                                    as *mut c_void;
                                self.runtime.memcpy_d2d_async(
                                    dst,
                                    src,
                                    st3_bytes,
                                    &self.stream,
                                )?;
                            }
                            Ok(())
                        })();
                        self.arena.restore(fconv_mark);
                        conv_res?;
                    } else {
                        self.aot.gdn_conv1d_split_l2norm_strided_fp16(
                            d_qkv_ptr,
                            x_row_stride as i32,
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
                        )?;
                    }
                } else {
                    gdn_conv1d_and_split_l2(
                        &self.runtime,
                        &self.aot,
                        &self.stream,
                        &mut self.arena,
                        &gdn_params,
                        d_qkv_ptr,
                        w.conv1d.as_ptr(),
                        gdn_pool.conv_state.raw_mut_ptr(),
                        d_q.as_mut_ptr(),
                        d_k.as_mut_ptr(),
                        d_v.as_mut_ptr(),
                    )?;
                }

                if ab_tok_stride > 0 {
                    self.aot.gdn_fused_sigmoid_gating_strided_fp16(
                        d_a_ptr,
                        ab_tok_stride as i32,
                        w.a_log.as_ptr() as *const f32,
                        w.dt_bias.as_ptr() as *const f32,
                        d_g.as_mut_ptr() as *mut f32,
                        d_beta.as_mut_ptr() as *mut f32,
                        total_tokens as i64,
                        v_h as i32,
                        self.stream.raw(),
                    )?;
                } else {
                    gdn_sigmoid_gating(
                        &self.aot,
                        &self.stream,
                        d_a_ptr,
                        d_b_ptr,
                        w.a_log.as_ptr() as *const f32,
                        w.dt_bias.as_ptr() as *const f32,
                        d_g.as_mut_ptr() as *mut f32,
                        d_beta.as_mut_ptr() as *mut f32,
                        total_tokens,
                        v_h,
                    )?;
                }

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
                    gdn_prefill_wy_chunk_recurrence(
                        &self.runtime,
                        &self.aot,
                        &self.stream,
                        &mut self.arena,
                        &gdn_params,
                        d_q.as_ptr(),
                        d_k.as_ptr(),
                        d_v.as_ptr(),
                        d_g.as_ptr() as *const f32,
                        d_beta.as_ptr() as *const f32,
                        gdn_pool.ssm_state.raw_mut_ptr() as *mut f32,
                        d_o_raw.as_mut_ptr(),
                        has_mid_ckpt,
                    )?;
                } else {
                    let stage_spec_ssm = !use_spec_state_kernels
                        && self.max_spec_slots > 1
                        && eager.is_some_and(|em| {
                            num_seqs > 1 || em.h_prev_accepted_slots[0] != 0
                        });
                    if !stage_spec_ssm {
                        gdn_decode_or_spec_step(
                            &self.runtime,
                            &self.aot,
                            &self.stream,
                            &mut self.arena,
                            &gdn_params,
                            d_q.as_ptr(),
                            d_k.as_ptr(),
                            d_v.as_ptr(),
                            d_g.as_ptr() as *const f32,
                            d_beta.as_ptr() as *const f32,
                            gdn_pool.ssm_state.raw_mut_ptr() as *mut f32,
                            d_o_raw.as_mut_ptr(),
                            has_mid_ckpt,
                        )?;
                    } else {
                        // Multi-sequence or non-zero `prev_accepted_slot` eager short-prefill under
                        // widened speculative SSM slots: pack active slots -> indexed forward -> scatter.
                        let scale = 1.0f32 / (128.0f32).sqrt();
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
                        let gdn_fmark = self.arena.checkpoint();
                        let one_ssm_elems = v_h * 128 * 128;
                        let one_ssm_bytes = one_ssm_elems * 4;
                        let slot_ssm_bytes = self.max_spec_slots * one_ssm_bytes;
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
                            self.runtime
                                .memcpy_d2d_async(dst, src, one_ssm_bytes, &self.stream)?;
                        }
                        let (
                            fwd_ckpt_offs_ptr,
                            fwd_ckpt_rows_ptr,
                            fwd_ckpt_state_ptr,
                            fwd_ckpt_cap,
                            fwd_ckpt_sb,
                            fwd_ckpt_sh,
                        ) = if has_mid_ckpt && gdn_idx < self.pool3_bank.gdn_ssm().len() {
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
                                self.pool3_bank.gdn_ssm()[gdn_idx].raw_mut_ptr() as *mut f32,
                                self.pool3_bank.capacity_slots() as i32,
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
                            initial_state: d_h_pack.as_ptr() as *const f32,
                            output: d_o_raw.as_mut_ptr(),
                            final_state: d_h_pack.as_mut_ptr() as *mut f32,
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
                            state_stride_b: one_ssm_elems as i64,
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
                            std::ptr::null(),
                            max_seq_arg,
                            self.stream.raw(),
                        )?;
                        for s in 0..num_seqs {
                            let slot = em.h_state_indices[s] as usize;
                            let src = (d_h_pack.as_ptr() as *const u8).add(s * one_ssm_bytes)
                                as *const c_void;
                            let dst = (gdn_pool.ssm_state.raw_mut_ptr() as *mut u8)
                                .add(slot * slot_ssm_bytes)
                                as *mut c_void;
                            self.runtime
                                .memcpy_d2d_async(dst, src, one_ssm_bytes, &self.stream)?;
                        }
                        self.arena.restore(gdn_fmark);
                    }
                }

                // Qwen4-35B-A3B uses `output_gate_type = "sigmoid"` (`GATE_SILU = false`).
                if use_strided_gdn && z_tok_stride != v_span {
                    self.aot.gdn_rmsnorm_sigmoid_gate_strided_fp16(
                        d_o_raw.as_ptr(),
                        d_z_ptr,
                        z_tok_stride as i32,
                        w.norm_w.as_ptr(),
                        d_o_gated.as_mut_ptr(),
                        total_tokens as i64,
                        v_h as i32,
                        128,
                        QWEN4_RMS_EPS,
                        self.stream.raw(),
                    )?;
                } else {
                    gdn_output_norm_gate::<false>(
                        &self.aot,
                        &self.stream,
                        d_o_raw.as_ptr(),
                        d_z_ptr,
                        w.norm_w.as_ptr(),
                        d_o_gated.as_mut_ptr(),
                        total_tokens,
                        v_h,
                        128,
                        QWEN4_RMS_EPS,
                    )?;
                }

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
                        dispatch_native_fp8_ring_or_arena(
                            self.fp8_half_ring.as_mut(),
                            (layer_idx, FP8_DENSE_GDN_OUT),
                            &self.aot,
                            cublas,
                            &self.stream,
                            &mut self.arena,
                            total_tokens,
                            d_o_gated.as_ptr(),
                            w_out_fp8,
                            d_local_attn_out.as_mut_ptr(),
                            view.in_cuda_graph,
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
                            self.cublaslt_int8_scratch_cap_bytes,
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
                if !view.in_cuda_graph {
                    self.stage_profiler
                        .end_stage_on_stream(PrefillStageKind::Gdn, Some(&self.stream));
                }
                prof_end_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on, t_gdn, PROF_GDN)?;
            }
        } else {
            let qsa_idx = attn_dispatch.1;
            {
                let t_qsa_proj =
                    prof_begin_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on)?;
                let q_h = self.qsa_q_heads;
                let kv_h = self.qsa_kv_heads;
                let q_out_cols = q_h * 512;
                let kv_out_cols = kv_h * 256;

                // Extract Copy metadata/pointers up front so `self.layers` and `self.qsa_pools`
                // are not held borrowed across `&mut self` helpers.
                let (
                    has_indexer,
                    idx_heads,
                    idx_dim,
                    q_ln_ptr,
                    k_ln_ptr,
                    w_idx_ptr,
                    w_k_scale,
                    w_v_scale,
                ) = {
                    let AttentionBlockWeights::Qsa { ref w, .. } = self.layers[layer_idx].attn
                    else {
                        unreachable!()
                    };
                    let (has_idx, ih, id, qln, kln) = if let Some(ref idxw) = w.indexer {
                        (
                            true,
                            idxw.idx_heads,
                            idxw.idx_dim,
                            idxw.q_layernorm.as_ref().map(|b| b.as_ptr()),
                            idxw.k_layernorm.as_ref().map(|b| b.as_ptr()),
                        )
                    } else {
                        (false, 0usize, 0usize, None, None)
                    };
                    let iq_cols = ih * id;
                    let w_idx = if iq_cols > 0 {
                        match &w.qkv {
                            QsaQkvWeights::FusedFp16 { qkv_proj } => Some(
                                (qkv_proj.as_ptr() as *const u8)
                                    .add((q_out_cols + 2 * kv_out_cols) * QWEN4_HIDDEN_SIZE * 2)
                                    as *const c_void,
                            ),
                            QsaQkvWeights::FusedInt8 {
                                index_qk_proj_fp16, ..
                            }
                            | QsaQkvWeights::Split {
                                index_qk_proj_fp16, ..
                            } => index_qk_proj_fp16.as_ref().map(|b| b.as_ptr()),
                        }
                    } else {
                        None
                    };
                    (has_idx, ih, id, qln, kln, w_idx, w.k_scale, w.v_scale)
                };
                let (comp_k_cache_ptr_opt, comp_k_cache_mut_opt, raw_k_ring_mut_opt) = {
                    let qp = &self.qsa_pools[qsa_idx];
                    (
                        qp.comp_k_ptr(self.qsa_indexer_dtype),
                        qp.comp_k_mut_ptr(self.qsa_indexer_dtype),
                        qp.raw_k_ring.as_ref().map(|b| b.raw_mut_ptr()),
                    )
                };
                let (kv_k_scale, kv_v_scale) = if kv_fmt == Sm75QsaKvFormat::Fp8 as i32 {
                    (w_k_scale, w_v_scale)
                } else {
                    (1.0f32, 1.0f32)
                };

                // P0-4 / Gate 3: Fresh prefill (`start_pos == 0`, `T <= 16384`) has 100% locally
                // replicated FP16 `(d_k, d_v)` on every DCP rank -> varlen `fa2_d256` for `[0..2051)`.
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

                let (idx_q_cols, idx_k_cols) = if has_indexer {
                    (idx_heads * idx_dim, idx_dim)
                } else {
                    (0, 0)
                };

                // Hoist QSA v0.2.2.0 / v0.2.2-beta9 Indexer eligibility above Main QKV so
                // `#3` (split/skip W_q_idx), `#2` (Rev32K), and `#5A` (Indexer-Before-QKV +
                // async `all_gather_i32` overlapped behind Main QKV) can coordinate cleanly!
                let comp_page_size =
                    (QWEN4_QSA_PAGE_SIZE * self.dcp) / QWEN4_QSA_COMPRESS_RATIO;
                let block_topk = QWEN4_QSA_BLOCK_TOPK as i32; // 512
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
                    && has_indexer
                    && idx_heads == 4
                    && idx_dim == 128
                    && qsa_v0220_all_step1;
                let has_indexer_buffers = has_indexer
                    && w_idx_ptr.is_some()
                    && comp_k_cache_ptr_opt.is_some()
                    && raw_k_ring_mut_opt.is_some();
                let block_idx_stride = if qsa_v0220_active {
                    QWEN4_QSA_BLOCK_TOPK // 512: direct ascending sorted block IDs for BQ=4 planner!
                } else {
                    QWEN4_QSA_BLOCK_TOPK + 1 // 513
                };
                let defer_d_indices = qsa_v0220_active
                    && has_indexer
                    && comp_k_cache_ptr_opt.is_some()
                    && raw_k_ring_mut_opt.is_some()
                    && !use_local_fp16_qsa_prefill
                    && view.max_vis > QWEN4_QSA_OUTPUT_WIDTH as i32
                    && self.dcp == 2
                    && kv_fmt == Sm75QsaKvFormat::Fp8 as i32
                    && self.dcp_ws.is_some()
                    && self.dcp2_stage.is_some();

                let use_beta9_rev32k = !view.in_cuda_graph
                    && qsa_v0220_active
                    && qsa_v0220_all_step1
                    && match self.qsa_indexer_dtype {
                        QsaIndexerDType::Int8 => self.aot.has_qsa_indexer_rev32k_int8_soa(),
                        QsaIndexerDType::Fp16 => {
                            self.beta9_qsa_rev32k && self.aot.has_qsa_indexer_rev32k()
                        }
                    };
                let use_split_index_qk = !view.in_cuda_graph
                    && allow_prefill_fast
                    && self.beta9_split_index_qk
                    && qsa_v0220_active
                    && view.d_mrope_pos_3d.is_null()
                    && num_seqs <= 4
                    && has_indexer_buffers
                    && eager.is_some();

                struct QsaV0220SeqPlan {
                    slot: usize,
                    seq_tok_start: usize,
                    seq_len: usize,
                    seq_vis_blocks: i32,
                    score_rows: usize,
                    tok_score_base: usize,
                    use_tp_shard: bool,
                    tp_bounds: Vec<usize>,
                    max_rows_tp: usize,
                    my_start: usize,
                    my_count: usize,
                    packed_row_offset: usize,
                }

                let can_tp_ag_i32 = self.tp > 1
                    && (self.has_fast_prefill_all_gather_i32(view.in_cuda_graph)
                        || (self.runtime.has_nccl() && self.nccl_comm.is_some()));
                let mut v0220_seq_plans: Vec<QsaV0220SeqPlan> = Vec::new();
                let mut total_packed_rows = 0usize;
                if qsa_v0220_active && has_indexer_buffers {
                    if let Some(em) = eager {
                        v0220_seq_plans.reserve(num_seqs);
                        for s_idx in 0..num_seqs {
                            let slot = em.h_state_indices[s_idx] as usize;
                            let seq_tok_start = em.h_cu_seqlens[s_idx] as usize;
                            let seq_tok_end = em.h_cu_seqlens[s_idx + 1] as usize;
                            let seq_len = seq_tok_end - seq_tok_start;
                            let seq_vis_blocks =
                                em.h_seq_max_vis[s_idx] / (QWEN4_QSA_COMPRESS_RATIO as i32);
                            let score_start_in_seq =
                                if use_local_fp16_qsa_prefill && !is_local_kv_continuation {
                                    seq_len.min(QWEN4_QSA_OUTPUT_WIDTH)
                                } else {
                                    0usize
                                };
                            let score_rows = seq_len.saturating_sub(score_start_in_seq);
                            let tok_score_base = seq_tok_start + score_start_in_seq;
                            let use_tp_shard = seq_vis_blocks > block_topk
                                && score_rows >= self.tp * 16
                                && can_tp_ag_i32;
                            let (tp_bounds, max_rows_tp, my_start, my_count, packed_row_offset) =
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
                                    let poff = total_packed_rows;
                                    total_packed_rows += max_r;
                                    (bounds, max_r, ms, mc, poff)
                                } else {
                                    (vec![0, score_rows], score_rows, 0, score_rows, 0)
                                };
                            v0220_seq_plans.push(QsaV0220SeqPlan {
                                slot,
                                seq_tok_start,
                                seq_len,
                                seq_vis_blocks,
                                score_rows,
                                tok_score_base,
                                use_tp_shard,
                                tp_bounds,
                                max_rows_tp,
                                my_start,
                                my_count,
                                packed_row_offset,
                            });
                        }
                    }
                }
                let any_seq_gt_512 = v0220_seq_plans
                    .iter()
                    .any(|p| p.seq_vis_blocks > block_topk && p.score_rows > 0);
                let use_async_ag_i32 = !view.in_cuda_graph
                    && self.beta9_async_ag_i32
                    && qsa_v0220_active
                    && has_indexer_buffers
                    && !use_local_fp16_qsa_prefill
                    && total_packed_rows > 0;

                // Pre-allocate attention-lifetime buffers (`d_q`, `d_gate`, `d_attn_out`) BEFORE
                // `idx_mark` / `ag_mark` so `#5A` can free `d_loc_packed + d_all_packed` cleanly
                // BEFORE Attention allocates `d_q_all` / `d_local_o_fp16` / `d_plan_blocks`!
                let d_q = self.arena.alloc(total_tokens * q_h * 256 * 2)?;
                let d_gate = self.arena.alloc(total_tokens * q_h * 256 * 2)?;
                let d_attn_out = self.arena.alloc(total_tokens * q_h * 256 * 2)?;
                let sel_width = view.sel_width;
                let idx_stride = (sel_width + 1) as usize;

                let mut d_indices_ptr: *mut i32 = std::ptr::null_mut();
                let mut indices_populated = false;
                let mut d_v0220_sorted_blocks_ptr: *const i32 = std::ptr::null();
                let mut v0220_indices_expanded = true;
                let d_k_ptr: *mut c_void;
                let d_v_ptr: *mut c_void;
                let idx_mark;

                if use_async_ag_i32 {
                    // =========================================================================
                    // v0.2.2-beta9 #5A: Indexer-Before-QKV + Async `all_gather_i32` Overlapped
                    // Behind Main QKV (`#3` sharded W_q_idx + `#2` Rev32K + slot-aware async AG)
                    // =========================================================================
                    if !defer_d_indices {
                        d_indices_ptr = self
                            .arena
                            .alloc_typed::<i32>(total_tokens * idx_stride)?
                            .as_mut_ptr() as *mut i32;
                    }
                    idx_mark = self.arena.checkpoint();
                    let d_block_indices =
                        self.arena.alloc_typed::<i32>(total_tokens * block_idx_stride)?;
                    let d_block_indices_ptr = d_block_indices.as_mut_ptr() as *mut i32;

                    let ag_mark = self.arena.checkpoint();
                    let d_loc_packed = self
                        .arena
                        .alloc_typed::<i32>(total_packed_rows * block_idx_stride)?;
                    let d_all_packed = self
                        .arena
                        .alloc_typed::<i32>(self.tp * total_packed_rows * block_idx_stride)?;
                    let d_loc_packed_ptr = d_loc_packed.as_mut_ptr() as *mut i32;
                    let d_all_packed_ptr = d_all_packed.as_mut_ptr() as *mut i32;

                    // Overlap `W_Q` FP8->FP16 ring prefetch concurrently with Stage 1 Indexer!
                    prefetch_native_fp8_dense(
                        self.fp8_half_ring.as_mut(),
                        &self.native_fp8_dense,
                        (layer_idx, FP8_DENSE_QSA_Q),
                        &self.aot,
                        view.in_cuda_graph,
                    );

                    if !view.in_cuda_graph {
                        self.stage_profiler.start_stage_on_stream(
                            PrefillStageKind::QsaIndexer,
                            Some(&self.stream),
                        );
                    }

                    // --- Stage 1: Indexer (#3 + compress_store + #2 Rev32K) into `d_loc_packed` ---
                    let em = eager.expect("eager host meta required for #5A async indexer");
                    let w_idx_p = w_idx_ptr.expect("w_idx_ptr required for #5A");
                    let comp_k_ptr = comp_k_cache_ptr_opt.expect("comp_k_cache required for #5A");
                    let comp_k_mut = comp_k_cache_mut_opt.expect("comp_k_cache required for #5A");
                    let raw_k_ring_mut = raw_k_ring_mut_opt.expect("raw_k_ring required for #5A");
                    let idx_rot = QWEN4_QSA_ROTARY_DIM.min(idx_dim as i32);
                    let k_ln_raw = k_ln_ptr.unwrap_or(std::ptr::null());

                    let idx_tmp_mark = self.arena.checkpoint();
                    let stage1_res = (|| -> Result<()> {
                        let d_dummy_u16 = self.arena.alloc(16)?;
                        if use_split_index_qk {
                            // #3 Zero-Comm: local `W_k_idx [T, 128]` + causal-area-sharded `W_q_idx`!
                            let w_k_idx_ptr = (w_idx_p as *const u8)
                                .add(idx_q_cols * QWEN4_HIDDEN_SIZE * 2)
                                as *const c_void;
                            let d_k_idx = self.arena.alloc(total_tokens * idx_k_cols * 2)?;
                            linear_f16_nt(
                                cublas,
                                &self.aot,
                                &self.stream,
                                total_tokens,
                                idx_k_cols,
                                QWEN4_HIDDEN_SIZE,
                                d_block_in.as_ptr(),
                                w_k_idx_ptr,
                                d_k_idx.as_mut_ptr(),
                            )?;
                            self.launch_qsa_compress_store(
                                d_k_idx.as_ptr(),
                                view.d_positions_i64,
                                view.d_rope_positions_i64,
                                view.d_token_to_req,
                                raw_k_ring_mut,
                                k_ln_raw,
                                view.d_block_table,
                                comp_k_mut,
                                total_tokens as i32,
                                idx_dim as i32,
                                comp_page_size as i32,
                                view.table_width as i32,
                                idx_rot,
                            )?;
                            for sp in &v0220_seq_plans {
                                if sp.seq_len == 0 {
                                    continue;
                                }
                                if sp.seq_vis_blocks <= block_topk {
                                    self.aot.qsa_topk512_2pass_sorted(
                                        d_dummy_u16.as_ptr() as *const u16,
                                        view.d_visible_blocks.add(sp.seq_tok_start),
                                        d_block_indices_ptr
                                            .add(sp.seq_tok_start * block_idx_stride),
                                        sp.seq_len as i32,
                                        sp.seq_vis_blocks.max(1),
                                        block_topk,
                                        self.stream.raw(),
                                    )?;
                                    continue;
                                }
                                if sp.score_rows == 0 || sp.my_count == 0 {
                                    continue;
                                }
                                let seq_q_mark = self.arena.checkpoint();
                                let seq_res = (|| -> Result<()> {
                                    let d_q_idx_loc =
                                        self.arena.alloc(sp.my_count * idx_q_cols * 2)?;
                                    let x_sub = (d_block_in.as_ptr() as *const u8)
                                        .add((sp.tok_score_base + sp.my_start) * QWEN4_HIDDEN_SIZE * 2)
                                        as *const c_void;
                                    linear_f16_nt(
                                        cublas,
                                        &self.aot,
                                        &self.stream,
                                        sp.my_count,
                                        idx_q_cols,
                                        QWEN4_HIDDEN_SIZE,
                                        x_sub,
                                        w_idx_p,
                                        d_q_idx_loc.as_mut_ptr(),
                                    )?;
                                    if let Some(qln_p) = q_ln_ptr {
                                        self.aot.qk_rmsnorm_fp16(
                                            d_q_idx_loc.as_mut_ptr(),
                                            qln_p,
                                            sp.my_count as i64,
                                            idx_heads as i32,
                                            idx_dim as i32,
                                            QWEN4_RMS_EPS,
                                            1,
                                            self.stream.raw(),
                                        )?;
                                    }
                                    self.aot.qsa_neox_partial_rope_fp16(
                                        d_q_idx_loc.as_mut_ptr(),
                                        std::ptr::null_mut(),
                                        view.d_rope_positions.add(sp.tok_score_base + sp.my_start),
                                        sp.my_count as i64,
                                        idx_heads as i32,
                                        0,
                                        idx_dim as i32,
                                        idx_rot,
                                        QWEN4_ROPE_THETA,
                                        self.stream.raw(),
                                    )?;
                                    let dst_local_ptr = if sp.use_tp_shard {
                                        d_loc_packed_ptr
                                            .add(sp.packed_row_offset * block_idx_stride)
                                    } else {
                                        d_block_indices_ptr
                                            .add(sp.tok_score_base * block_idx_stride)
                                    };
                                    self.run_qsa_v0220_seq_score_topk512(
                                        em,
                                        view,
                                        sp.slot,
                                        sp.tok_score_base,
                                        sp.my_start,
                                        sp.my_count,
                                        sp.seq_vis_blocks,
                                        d_q_idx_loc.as_ptr(),
                                        true,
                                        idx_q_cols,
                                        idx_dim,
                                        comp_k_ptr,
                                        comp_page_size,
                                        block_topk,
                                        block_idx_stride,
                                        d_dummy_u16.as_ptr() as *const u16,
                                        dst_local_ptr,
                                        use_beta9_rev32k,
                                    )
                                })();
                                self.arena.restore(seq_q_mark);
                                seq_res?;
                            }
                        } else {
                            let (d_qi_p, d_ki_p) = project_qsa_index_qk_fp16(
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
                                w_idx_p,
                            )?;
                            if let Some(qln_p) = q_ln_ptr {
                                self.aot.qk_rmsnorm_fp16(
                                    d_qi_p,
                                    qln_p,
                                    total_tokens as i64,
                                    idx_heads as i32,
                                    idx_dim as i32,
                                    QWEN4_RMS_EPS,
                                    1,
                                    self.stream.raw(),
                                )?;
                            }
                            if !view.d_mrope_pos_3d.is_null() && !view.d_mrope_cos_sin.is_null() {
                                let [sec_t, sec_h, sec_w] = DEFAULT_QWEN4_MROPE_SECTION;
                                self.aot.interleaved_mrope_3d_fp16(
                                    d_qi_p,
                                    std::ptr::null_mut(),
                                    view.d_mrope_pos_3d,
                                    view.d_mrope_cos_sin,
                                    total_tokens as i64,
                                    idx_heads as i32,
                                    0,
                                    idx_dim as i32,
                                    idx_rot,
                                    sec_t as i32,
                                    sec_h as i32,
                                    sec_w as i32,
                                    self.stream.raw(),
                                )?;
                            } else {
                                self.aot.qsa_neox_partial_rope_fp16(
                                    d_qi_p,
                                    std::ptr::null_mut(),
                                    view.d_rope_positions,
                                    total_tokens as i64,
                                    idx_heads as i32,
                                    0,
                                    idx_dim as i32,
                                    idx_rot,
                                    QWEN4_ROPE_THETA,
                                    self.stream.raw(),
                                )?;
                            }
                            self.launch_qsa_compress_store(
                                d_ki_p as *const c_void,
                                view.d_positions_i64,
                                view.d_rope_positions_i64,
                                view.d_token_to_req,
                                raw_k_ring_mut,
                                k_ln_raw,
                                view.d_block_table,
                                comp_k_mut,
                                total_tokens as i32,
                                idx_dim as i32,
                                comp_page_size as i32,
                                view.table_width as i32,
                                idx_rot,
                            )?;
                            for sp in &v0220_seq_plans {
                                if sp.seq_len == 0 {
                                    continue;
                                }
                                if sp.seq_vis_blocks <= block_topk {
                                    self.aot.qsa_topk512_2pass_sorted(
                                        d_dummy_u16.as_ptr() as *const u16,
                                        view.d_visible_blocks.add(sp.seq_tok_start),
                                        d_block_indices_ptr
                                            .add(sp.seq_tok_start * block_idx_stride),
                                        sp.seq_len as i32,
                                        sp.seq_vis_blocks.max(1),
                                        block_topk,
                                        self.stream.raw(),
                                    )?;
                                    continue;
                                }
                                if sp.score_rows == 0 || sp.my_count == 0 {
                                    continue;
                                }
                                let dst_local_ptr = if sp.use_tp_shard {
                                    d_loc_packed_ptr.add(sp.packed_row_offset * block_idx_stride)
                                } else {
                                    d_block_indices_ptr.add(sp.tok_score_base * block_idx_stride)
                                };
                                self.run_qsa_v0220_seq_score_topk512(
                                    em,
                                    view,
                                    sp.slot,
                                    sp.tok_score_base,
                                    sp.my_start,
                                    sp.my_count,
                                    sp.seq_vis_blocks,
                                    d_qi_p as *const c_void,
                                    false,
                                    idx_q_cols,
                                    idx_dim,
                                    comp_k_ptr,
                                    comp_page_size,
                                    block_topk,
                                    block_idx_stride,
                                    d_dummy_u16.as_ptr() as *const u16,
                                    dst_local_ptr,
                                    use_beta9_rev32k,
                                )?;
                            }
                        }
                        Ok(())
                    })();
                    // Free ALL Indexer transient workspace BEFORE Stage 2 starts!
                    self.arena.restore(idx_tmp_mark);
                    if let Err(err) = stage1_res {
                        if !view.in_cuda_graph {
                            self.stage_profiler.end_stage_on_stream(
                                PrefillStageKind::QsaIndexer,
                                Some(&self.stream),
                            );
                        }
                        self.arena.restore(seq_mark);
                        return Err(err);
                    }

                    // Submit ONE slot-aware async `all_gather_i32` for all TP-sharded sequences!
                    let pending_ag: PendingAllGatherI32 = submit_prefill_all_gather_i32_async(
                        &self.runtime,
                        &self.stream,
                        Some((&self.stream_comm, &self.comm_start_ev)),
                        self.rank,
                        self.tp,
                        d_loc_packed_ptr as *const i32,
                        d_all_packed_ptr,
                        total_packed_rows * block_idx_stride,
                        view.in_cuda_graph,
                        mb_slot,
                        self.c202_prefill_ar.as_ref(),
                        self.host_pinned_ar.as_ref(),
                        self.nccl_comm.as_ref(),
                    )?;
                    if !view.in_cuda_graph {
                        self.stage_profiler.end_stage_on_stream(
                            PrefillStageKind::QsaIndexer,
                            Some(&self.stream),
                        );
                        self.stage_profiler.start_stage_on_stream(
                            PrefillStageKind::QsaAttn,
                            Some(&self.stream),
                        );
                    }

                    // --- Stage 2 (overlapped behind `pending_ag`!): Main QKV + split + QK-norm/RoPE + KV store ---
                    let stage2_res = self.run_qsa_main_qkv_and_kv_store(
                        cublas,
                        layer_idx,
                        qsa_idx,
                        view,
                        allow_prefill_fast,
                        kv_fmt,
                        use_local_fp16_qsa_prefill,
                        kv_alloc_tokens,
                        d_block_in.as_ptr(),
                        d_q.as_mut_ptr(),
                        d_gate.as_mut_ptr(),
                        local_kv_share,
                        false, // project_index_qk = false (completed in Stage 1)
                        false, // keep_local_kv_buffers = false (free transient QKV before Stage 3)
                    );
                    if !view.in_cuda_graph {
                        self.stage_profiler.end_stage_on_stream(
                            PrefillStageKind::QsaAttn,
                            Some(&self.stream),
                        );
                    }
                    if let Err(err) = stage2_res {
                        // CRITICAL: drain in-flight DMA BEFORE restoring `ag_mark`/`seq_mark`!
                        drain_on_error(pending_ag);
                        self.arena.restore(seq_mark);
                        return Err(err);
                    }

                    // --- Stage 3: Wait for `pending_ag` strictly BEFORE `dcp_allgather_q_fp16`,
                    // unpack `d_all_packed` -> `d_block_indices`, and free `ag_mark` BEFORE Attention! ---
                    if !view.in_cuda_graph {
                        self.stage_profiler.start_stage_on_stream(
                            PrefillStageKind::CommAr,
                            Some(&self.stream),
                        );
                    }
                    let wait_res = wait_prefill_all_gather_i32_async(pending_ag, &self.stream);
                    if let Err(err) = wait_res {
                        if !view.in_cuda_graph {
                            self.stage_profiler.end_stage_on_stream(
                                PrefillStageKind::CommAr,
                                Some(&self.stream),
                            );
                        }
                        self.arena.restore(seq_mark);
                        return Err(err);
                    }
                    for sp in &v0220_seq_plans {
                        if !sp.use_tp_shard {
                            continue;
                        }
                        let blk_idx_score_base =
                            d_block_indices_ptr.add(sp.tok_score_base * block_idx_stride);
                        for r in 0..self.tp {
                            let r_start = sp.tp_bounds[r];
                            let r_cnt = sp.tp_bounds[r + 1] - r_start;
                            if r_cnt > 0 {
                                self.runtime.memcpy_d2d_async(
                                    blk_idx_score_base.add(r_start * block_idx_stride)
                                        as *mut c_void,
                                    d_all_packed_ptr.add(
                                        (r * total_packed_rows + sp.packed_row_offset)
                                            * block_idx_stride,
                                    ) as *const c_void,
                                    r_cnt * block_idx_stride * 4,
                                    &self.stream,
                                )?;
                            }
                        }
                    }
                    if !view.in_cuda_graph {
                        self.stage_profiler.end_stage_on_stream(
                            PrefillStageKind::CommAr,
                            Some(&self.stream),
                        );
                    }
                    self.arena.restore(ag_mark);

                    d_v0220_sorted_blocks_ptr = d_block_indices_ptr as *const i32;
                    v0220_indices_expanded = false;
                    d_k_ptr = std::ptr::null_mut();
                    d_v_ptr = std::ptr::null_mut();
                } else {
                    // =========================================================================
                    // Standard QKV-then-Indexer path (Decode CUDA Graph, eager <=64, <=2K skip,
                    // TP=1, multimodal 3D MRoPE, non-step1, or `beta9_async_ag_i32 == false`).
                    // =========================================================================
                    if !view.in_cuda_graph {
                        self.stage_profiler.start_stage_on_stream(
                            PrefillStageKind::QsaAttn,
                            Some(&self.stream),
                        );
                    }
                    let (dk_p, dv_p, d_q_idx_ptr, d_k_idx_ptr) = self
                        .run_qsa_main_qkv_and_kv_store(
                            cublas,
                            layer_idx,
                            qsa_idx,
                            view,
                            allow_prefill_fast,
                            kv_fmt,
                            use_local_fp16_qsa_prefill,
                            kv_alloc_tokens,
                            d_block_in.as_ptr(),
                            d_q.as_mut_ptr(),
                            d_gate.as_mut_ptr(),
                            local_kv_share,
                            !use_split_index_qk,
                            true,
                        )?;
                    if !view.in_cuda_graph {
                        self.stage_profiler.end_stage_on_stream(
                            PrefillStageKind::QsaAttn,
                            Some(&self.stream),
                        );
                    }
                    d_k_ptr = dk_p;
                    d_v_ptr = dv_p;

                    if !defer_d_indices {
                        d_indices_ptr = self
                            .arena
                            .alloc_typed::<i32>(total_tokens * idx_stride)?
                            .as_mut_ptr() as *mut i32;
                    }
                    idx_mark = self.arena.checkpoint();
                    if !view.in_cuda_graph {
                        self.stage_profiler.start_stage_on_stream(
                            PrefillStageKind::QsaIndexer,
                            Some(&self.stream),
                        );
                    }

                    if use_split_index_qk {
                        // v0.2.2-beta9 #3: Zero-Comm local `W_k_idx [T, 128]` + `<=2K` skip of
                        // `W_q_idx` (80% free savings even on TP=1!) OR sharded `W_q_idx` + `#2` Rev32K!
                        let em = eager.expect("eager host meta required for split index_qk");
                        let w_idx_p = w_idx_ptr.expect("w_idx_ptr required for split index_qk");
                        let w_k_idx_ptr = (w_idx_p as *const u8)
                            .add(idx_q_cols * QWEN4_HIDDEN_SIZE * 2)
                            as *const c_void;
                        let comp_k_ptr =
                            comp_k_cache_ptr_opt.expect("comp_k_cache required for split index_qk");
                        let comp_k_mut =
                            comp_k_cache_mut_opt.expect("comp_k_cache required for split index_qk");
                        let raw_k_ring_mut =
                            raw_k_ring_mut_opt.expect("raw_k_ring required for split index_qk");
                        let idx_rot = QWEN4_QSA_ROTARY_DIM.min(idx_dim as i32);
                        let k_ln_raw = k_ln_ptr.unwrap_or(std::ptr::null());

                        if !any_seq_gt_512
                            && use_local_fp16_qsa_prefill
                            && !is_local_kv_continuation
                            && view.max_vis <= QWEN4_QSA_OUTPUT_WIDTH as i32
                        {
                            // Pure-dense `<=2K` fresh prefill: ONLY compute `d_k_idx [T, 128]` +
                            // `qsa_compress_store_fp16`, skipping `W_q_idx` + norm + RoPE + TopK!
                            let d_k_idx = self.arena.alloc(total_tokens * idx_k_cols * 2)?;
                            linear_f16_nt(
                                cublas,
                                &self.aot,
                                &self.stream,
                                total_tokens,
                                idx_k_cols,
                                QWEN4_HIDDEN_SIZE,
                                d_block_in.as_ptr(),
                                w_k_idx_ptr,
                                d_k_idx.as_mut_ptr(),
                            )?;
                            self.launch_qsa_compress_store(
                                d_k_idx.as_ptr(),
                                view.d_positions_i64,
                                view.d_rope_positions_i64,
                                view.d_token_to_req,
                                raw_k_ring_mut,
                                k_ln_raw,
                                view.d_block_table,
                                comp_k_mut,
                                total_tokens as i32,
                                idx_dim as i32,
                                comp_page_size as i32,
                                view.table_width as i32,
                                idx_rot,
                            )?;
                        } else {
                            let d_block_indices = self
                                .arena
                                .alloc_typed::<i32>(total_tokens * block_idx_stride)?;
                            let d_block_indices_ptr = d_block_indices.as_mut_ptr() as *mut i32;
                            let idx_tmp_mark = self.arena.checkpoint();
                            let split_res = (|| -> Result<()> {
                                let d_dummy_u16 = self.arena.alloc(16)?;
                                let d_k_idx = self.arena.alloc(total_tokens * idx_k_cols * 2)?;
                                linear_f16_nt(
                                    cublas,
                                    &self.aot,
                                    &self.stream,
                                    total_tokens,
                                    idx_k_cols,
                                    QWEN4_HIDDEN_SIZE,
                                    d_block_in.as_ptr(),
                                    w_k_idx_ptr,
                                    d_k_idx.as_mut_ptr(),
                                )?;
                                self.launch_qsa_compress_store(
                                    d_k_idx.as_ptr(),
                                    view.d_positions_i64,
                                    view.d_rope_positions_i64,
                                    view.d_token_to_req,
                                    raw_k_ring_mut,
                                    k_ln_raw,
                                    view.d_block_table,
                                    comp_k_mut,
                                    total_tokens as i32,
                                    idx_dim as i32,
                                    comp_page_size as i32,
                                    view.table_width as i32,
                                    idx_rot,
                                )?;
                                for sp in &v0220_seq_plans {
                                    if sp.seq_len == 0 {
                                        continue;
                                    }
                                    let blk_idx_seq = d_block_indices_ptr
                                        .add(sp.seq_tok_start * block_idx_stride);
                                    if sp.seq_vis_blocks <= block_topk {
                                        self.aot.qsa_topk512_2pass_sorted(
                                            d_dummy_u16.as_ptr() as *const u16,
                                            view.d_visible_blocks.add(sp.seq_tok_start),
                                            blk_idx_seq,
                                            sp.seq_len as i32,
                                            sp.seq_vis_blocks.max(1),
                                            block_topk,
                                            self.stream.raw(),
                                        )?;
                                        continue;
                                    }
                                    if sp.score_rows == 0 {
                                        continue;
                                    }
                                    let blk_idx_score_base = d_block_indices_ptr
                                        .add(sp.tok_score_base * block_idx_stride);
                                    let smark = self.arena.checkpoint();
                                    let seq_res = (|| -> Result<()> {
                                        let (dst_local_ptr, all_gather_buf) = if sp.use_tp_shard {
                                            let d_loc = self.arena.alloc_typed::<i32>(
                                                sp.max_rows_tp * block_idx_stride,
                                            )?;
                                            let d_all = self.arena.alloc_typed::<i32>(
                                                sp.max_rows_tp * self.tp * block_idx_stride,
                                            )?;
                                            (
                                                d_loc.as_mut_ptr() as *mut i32,
                                                Some(d_all.as_mut_ptr() as *mut i32),
                                            )
                                        } else {
                                            (blk_idx_score_base, None)
                                        };
                                        if sp.my_count > 0 {
                                            let qm = self.arena.checkpoint();
                                            let q_res = (|| -> Result<()> {
                                                let d_q_idx_loc = self
                                                    .arena
                                                    .alloc(sp.my_count * idx_q_cols * 2)?;
                                                let x_sub = (d_block_in.as_ptr() as *const u8)
                                                    .add(
                                                        (sp.tok_score_base + sp.my_start)
                                                            * QWEN4_HIDDEN_SIZE
                                                            * 2,
                                                    )
                                                    as *const c_void;
                                                linear_f16_nt(
                                                    cublas,
                                                    &self.aot,
                                                    &self.stream,
                                                    sp.my_count,
                                                    idx_q_cols,
                                                    QWEN4_HIDDEN_SIZE,
                                                    x_sub,
                                                    w_idx_p,
                                                    d_q_idx_loc.as_mut_ptr(),
                                                )?;
                                                if let Some(qln_p) = q_ln_ptr {
                                                    self.aot.qk_rmsnorm_fp16(
                                                        d_q_idx_loc.as_mut_ptr(),
                                                        qln_p,
                                                        sp.my_count as i64,
                                                        idx_heads as i32,
                                                        idx_dim as i32,
                                                        QWEN4_RMS_EPS,
                                                        1,
                                                        self.stream.raw(),
                                                    )?;
                                                }
                                                self.aot.qsa_neox_partial_rope_fp16(
                                                    d_q_idx_loc.as_mut_ptr(),
                                                    std::ptr::null_mut(),
                                                    view.d_rope_positions
                                                        .add(sp.tok_score_base + sp.my_start),
                                                    sp.my_count as i64,
                                                    idx_heads as i32,
                                                    0,
                                                    idx_dim as i32,
                                                    idx_rot,
                                                    QWEN4_ROPE_THETA,
                                                    self.stream.raw(),
                                                )?;
                                                self.run_qsa_v0220_seq_score_topk512(
                                                    em,
                                                    view,
                                                    sp.slot,
                                                    sp.tok_score_base,
                                                    sp.my_start,
                                                    sp.my_count,
                                                    sp.seq_vis_blocks,
                                                    d_q_idx_loc.as_ptr(),
                                                    true,
                                                    idx_q_cols,
                                                    idx_dim,
                                                    comp_k_ptr,
                                                    comp_page_size,
                                                    block_topk,
                                                    block_idx_stride,
                                                    d_dummy_u16.as_ptr() as *const u16,
                                                    dst_local_ptr,
                                                    use_beta9_rev32k,
                                                )
                                            })();
                                            self.arena.restore(qm);
                                            q_res?;
                                        }
                                        if let Some(d_all_ptr) = all_gather_buf {
                                            self.prefill_all_gather_i32(
                                                dst_local_ptr as *const i32,
                                                d_all_ptr,
                                                sp.max_rows_tp * block_idx_stride,
                                                view.in_cuda_graph,
                                            )?;
                                            for r in 0..self.tp {
                                                let r_start = sp.tp_bounds[r];
                                                let r_cnt = sp.tp_bounds[r + 1] - r_start;
                                                if r_cnt > 0 {
                                                    self.runtime.memcpy_d2d_async(
                                                        blk_idx_score_base
                                                            .add(r_start * block_idx_stride)
                                                            as *mut c_void,
                                                        d_all_ptr.add(
                                                            r * sp.max_rows_tp * block_idx_stride,
                                                        )
                                                            as *const c_void,
                                                        r_cnt * block_idx_stride * 4,
                                                        &self.stream,
                                                    )?;
                                                }
                                            }
                                        }
                                        Ok(())
                                    })();
                                    self.arena.restore(smark);
                                    seq_res?;
                                }
                                Ok(())
                            })();
                            self.arena.restore(idx_tmp_mark);
                            split_res?;
                            d_v0220_sorted_blocks_ptr = d_block_indices_ptr as *const i32;
                            v0220_indices_expanded = false;
                        }
                    } else if let (true, Some(comp_k_ptr), Some(comp_k_mut), Some(raw_k_ring_mut)) = (
                        has_indexer,
                        comp_k_cache_ptr_opt,
                        comp_k_cache_mut_opt,
                        raw_k_ring_mut_opt,
                    ) {
                        let idx_rot = QWEN4_QSA_ROTARY_DIM.min(idx_dim as i32);
                        // Norm + partial RoPE on `q_idx` ONLY (`qsa_compress_store_fp16` pools raw K
                        // first, then applies Gemma RMSNorm + RoPE at `first_pos`!).
                        if let Some(qln_p) = q_ln_ptr {
                            self.aot.qk_rmsnorm_fp16(
                                d_q_idx_ptr,
                                qln_p,
                                total_tokens as i64,
                                idx_heads as i32,
                                idx_dim as i32,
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
                                idx_heads as i32,
                                0,
                                idx_dim as i32,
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
                                idx_heads as i32,
                                0,
                                idx_dim as i32,
                                idx_rot,
                                QWEN4_ROPE_THETA,
                                self.stream.raw(),
                            )?;
                        }

                        let k_ln_raw = k_ln_ptr.unwrap_or(std::ptr::null());
                        self.launch_qsa_compress_store(
                            d_k_idx_ptr as *const c_void,
                            view.d_positions_i64,
                            view.d_rope_positions_i64,
                            view.d_token_to_req,
                            raw_k_ring_mut,
                            k_ln_raw,
                            view.d_block_table,
                            comp_k_mut,
                            total_tokens as i32,
                            idx_dim as i32,
                            comp_page_size as i32,
                            view.table_width as i32,
                            idx_rot,
                        )?;

                        let d_block_indices =
                            self.arena.alloc_typed::<i32>(total_tokens * block_idx_stride)?;

                        if view.in_cuda_graph {
                            // Unbounded single-kernel decode graph (`1..max_graph_ctx`, ZERO 64K cliff!):
                            let max_comp_blocks = (view.table_width * comp_page_size) as i32;
                            let decode_query_len = if view.uniform_seq_len && num_seqs > 0 {
                                (total_tokens / num_seqs) as i32
                            } else {
                                1i32
                            };
                            let d_scores_f32 = self
                                .arena
                                .alloc_typed::<f32>(total_tokens * (max_comp_blocks as usize))?;

                            self.launch_qsa_decode_scorer(
                                d_q_idx_ptr as *const c_void,
                                comp_k_ptr,
                                view.d_block_table,
                                view.d_token_to_req,
                                view.d_visible_blocks,
                                d_scores_f32.as_mut_ptr() as *mut f32,
                                total_tokens as i32,
                                num_seqs as i32,
                                decode_query_len,
                                idx_heads as i32,
                                idx_dim as i32,
                                comp_page_size as i32,
                                view.table_width as i32,
                                max_comp_blocks,
                            )?;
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
                            indices_populated = true;
                        } else if use_local_fp16_qsa_prefill
                            && !is_local_kv_continuation
                            && view.max_vis <= QWEN4_QSA_OUTPUT_WIDTH as i32
                        {
                            // P0-4: `comp_k_cache` & `raw_k_ring` are populated above, and all
                            // tokens have `vis <= 2051` so local dense `fa2_d256` handles 100%
                            // of attention without reading `d_indices`!
                        } else if qsa_v0220_active {
                            // v0.2.2-beta9 #2 Rev32K (or v0.2.2.0 ord15 u16 fallback) on non-split path.
                            let em = eager.expect("eager host meta required for v0220 indexer");
                            let d_block_indices_ptr = d_block_indices.as_mut_ptr() as *mut i32;
                            let idx_tmp_mark = self.arena.checkpoint();
                            let v0220_res = (|| -> Result<()> {
                                let d_dummy_u16 = self.arena.alloc(16)?;
                                for sp in &v0220_seq_plans {
                                    if sp.seq_len == 0 {
                                        continue;
                                    }
                                    let blk_idx_seq = d_block_indices_ptr
                                        .add(sp.seq_tok_start * block_idx_stride);
                                    if sp.seq_vis_blocks <= block_topk {
                                        self.aot.qsa_topk512_2pass_sorted(
                                            d_dummy_u16.as_ptr() as *const u16,
                                            view.d_visible_blocks.add(sp.seq_tok_start),
                                            blk_idx_seq,
                                            sp.seq_len as i32,
                                            sp.seq_vis_blocks.max(1),
                                            block_topk,
                                            self.stream.raw(),
                                        )?;
                                        continue;
                                    }
                                    if sp.score_rows == 0 {
                                        continue;
                                    }
                                    let blk_idx_score_base = d_block_indices_ptr
                                        .add(sp.tok_score_base * block_idx_stride);
                                    let smark = self.arena.checkpoint();
                                    let seq_res = (|| -> Result<()> {
                                        let (dst_local_ptr, all_gather_buf) = if sp.use_tp_shard {
                                            let d_loc = self.arena.alloc_typed::<i32>(
                                                sp.max_rows_tp * block_idx_stride,
                                            )?;
                                            let d_all = self.arena.alloc_typed::<i32>(
                                                sp.max_rows_tp * self.tp * block_idx_stride,
                                            )?;
                                            (
                                                d_loc.as_mut_ptr() as *mut i32,
                                                Some(d_all.as_mut_ptr() as *mut i32),
                                            )
                                        } else {
                                            (blk_idx_score_base, None)
                                        };
                                        self.run_qsa_v0220_seq_score_topk512(
                                            em,
                                            view,
                                            sp.slot,
                                            sp.tok_score_base,
                                            sp.my_start,
                                            sp.my_count,
                                            sp.seq_vis_blocks,
                                            d_q_idx_ptr as *const c_void,
                                            false,
                                            idx_q_cols,
                                            idx_dim,
                                            comp_k_ptr,
                                            comp_page_size,
                                            block_topk,
                                            block_idx_stride,
                                            d_dummy_u16.as_ptr() as *const u16,
                                            dst_local_ptr,
                                            use_beta9_rev32k,
                                        )?;
                                        if let Some(d_all_ptr) = all_gather_buf {
                                            self.prefill_all_gather_i32(
                                                dst_local_ptr as *const i32,
                                                d_all_ptr,
                                                sp.max_rows_tp * block_idx_stride,
                                                view.in_cuda_graph,
                                            )?;
                                            for r in 0..self.tp {
                                                let r_start = sp.tp_bounds[r];
                                                let r_cnt = sp.tp_bounds[r + 1] - r_start;
                                                if r_cnt > 0 {
                                                    self.runtime.memcpy_d2d_async(
                                                        blk_idx_score_base
                                                            .add(r_start * block_idx_stride)
                                                            as *mut c_void,
                                                        d_all_ptr.add(
                                                            r * sp.max_rows_tp * block_idx_stride,
                                                        )
                                                            as *const c_void,
                                                        r_cnt * block_idx_stride * 4,
                                                        &self.stream,
                                                    )?;
                                                }
                                            }
                                        }
                                        Ok(())
                                    })();
                                    self.arena.restore(smark);
                                    seq_res?;
                                }
                                Ok(())
                            })();
                            self.arena.restore(idx_tmp_mark);
                            v0220_res?;
                            d_v0220_sorted_blocks_ptr = d_block_indices_ptr as *const i32;
                            v0220_indices_expanded = false;
                        } else {
                            // Eager Prefill & Decode (P0-4):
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
                                if seq_len <= MAX_DECODE_GRAPH_TOKENS {
                                    let smark = self.arena.checkpoint();
                                    let cap_rows = (64 * 1024 * 1024usize
                                        / (seq_vis_blk_u.max(1) * 4))
                                        .clamp(1, seq_len);
                                    let row_chunk = seq_len.min(cap_rows);
                                    let d_scores_f32 =
                                        self.arena.alloc_typed::<f32>(row_chunk * seq_vis_blk_u)?;
                                    let topk_ws_bytes =
                                        row_chunk * SM75_QSA_TOPK_FAST_WS_PER_TOKEN;
                                    let d_topk_ws = self.arena.alloc(topk_ws_bytes)?;

                                    let mut r_off = 0usize;
                                    while r_off < seq_len {
                                        let rc = (seq_len - r_off).min(row_chunk);
                                        let q_sub = (d_q_idx_ptr as *const u8)
                                            .add((seq_tok_start + r_off) * idx_q_cols * 2)
                                            as *const c_void;
                                        let t2r_sub =
                                            view.d_token_to_req.add(seq_tok_start + r_off);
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
                                        self.launch_qsa_decode_scorer(
                                            q_sub,
                                            comp_k_ptr,
                                            view.d_block_table,
                                            t2r_sub,
                                            vis_sub,
                                            d_scores_f32.as_mut_ptr() as *mut f32,
                                            rc as i32,
                                            q_reqs,
                                            q_group,
                                            idx_heads as i32,
                                            idx_dim as i32,
                                            comp_page_size as i32,
                                            view.table_width as i32,
                                            seq_vis_blocks,
                                        )?;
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
                                let (
                                    rows_local,
                                    my_start,
                                    my_count,
                                    dst_local_ptr,
                                    all_gather_buf,
                                ) = if use_tp_shard {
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
                                            self.arena.alloc(seq_vis_blk_u * idx_dim * 2)?;
                                        let d_scores_f32 = self
                                            .arena
                                            .alloc_typed::<f32>(row_chunk * seq_vis_blk_u)?;

                                        let mut r_off = 0usize;
                                        while r_off < my_count {
                                            let rc = (my_count - r_off).min(row_chunk);
                                            let g_row_base = tok_score_base + my_start + r_off;
                                            let q_start_tok =
                                                em.h_token_vis_lens[g_row_base].max(0);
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
                                                self.launch_qsa_dequant_pool2_to_fp16(
                                                    comp_k_ptr,
                                                    bt_row,
                                                    d_k_chunk.as_mut_ptr(),
                                                    0,
                                                    last_vis_blk,
                                                    comp_page_size as i32,
                                                    view.table_width as i32,
                                                    idx_dim as i32,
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
                                                    idx_dim as i32,
                                                    idx_heads as i32,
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
                                        let d_k_tile = self.arena.alloc(kv_tile * idx_dim * 2)?;
                                        let d_raw_scores = self
                                            .arena
                                            .alloc(row_tile * idx_heads * kv_tile * 2)?;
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
                                                self.launch_qsa_dequant_pool2_to_fp16(
                                                    comp_k_ptr,
                                                    bt_row,
                                                    d_k_tile.as_mut_ptr(),
                                                    kv_off as i32,
                                                    ct_kv as i32,
                                                    comp_page_size as i32,
                                                    view.table_width as i32,
                                                    idx_dim as i32,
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
                                                        r_ct * idx_heads,
                                                        ct_kv,
                                                        idx_dim,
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
                            indices_populated = true;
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
                        indices_populated = true;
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
                        indices_populated = true;
                    }

                    if !view.in_cuda_graph {
                        self.stage_profiler.end_stage_on_stream(
                            PrefillStageKind::QsaIndexer,
                            Some(&self.stream),
                        );
                    }
                    if d_v0220_sorted_blocks_ptr.is_null() {
                        self.arena.restore(idx_mark);
                    }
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
                if !view.in_cuda_graph {
                    self.stage_profiler
                        .start_stage_on_stream(PrefillStageKind::QsaAttn, Some(&self.stream));
                }
                let qsa_pool = &self.qsa_pools[qsa_idx];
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
                    && self.dcp2_stage.is_some()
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
                        self.dcp2_stage.as_ref(),
                        self.host_pinned_dcp.as_deref(),
                        d_q.as_ptr(),
                        d_q_all.as_mut_ptr(),
                        total_tokens,
                        q_h,
                        allow_prefill_fast,
                    )?;

                    let bq2_min_vis = self.qsa_bq2_min_vis;
                    let has_bq2 = self.aot.has_qsa_sparse_bq2_prefill();
                    let dcp2_stage = self.dcp2_stage.as_ref().unwrap();
                    let any_seq_bq2 = has_bq2
                        && bq2_min_vis.is_some_and(|min_v| {
                            (0..num_seqs).any(|s_idx| {
                                em.h_cu_seqlens[s_idx + 1] > em.h_cu_seqlens[s_idx]
                                    && em.h_seq_max_vis[s_idx] >= min_v
                            })
                        });
                    let avail_plan_probe = self
                        .arena
                        .remaining_bytes()
                        .saturating_sub(1024 * 1024);
                    // Require EVERY sequence (including single-sequence batches) to fit
                    // `zero_ovf_cap` before entering inline head-split DCP2 so asymmetric
                    // rank-0/rank-1 planner overflow can never deadlock the DCP2 peer pair.
                    let all_seqs_zero_ovf_fit = (0..num_seqs).all(|s_idx| {
                        let slen =
                            (em.h_cu_seqlens[s_idx + 1] - em.h_cu_seqlens[s_idx]) as usize;
                        if slen == 0 {
                            return true;
                        }
                        let use_bq2 = has_bq2
                            && bq2_min_vis
                                .is_some_and(|min_v| em.h_seq_max_vis[s_idx] >= min_v);
                        let (gq, cap) = if use_bq2 {
                            (2usize, SM75_QSA_BQ2_MAX_UNION_BLOCKS)
                        } else {
                            (4usize, 2064usize)
                        };
                        slen.div_ceil(gq) * cap * 5 <= avail_plan_probe
                    });
                    // v0.2.2-beta10 (P0-1): 4-Head Head-Split Chunk-Pipelined DCP2!
                    // Emits `[2, total_tokens, q_h, 256]` FP16 + `[2, total_tokens, q_h, 2]` LSE
                    // (same total bytes as flat `[total_tokens, 2*q_h, 256]`) and pipelines depth-1
                    // `qsa_flash_headsplit(chunk k+1)` on compute stream with `0.5x`-traffic
                    // `dcp2_stage.submit_reduce_fp16_headsplit_chunk(chunk k)` on comm/DMA stream!
                    let use_headsplit_dcp =
                        dcp2_stage.can_reduce_fp16_headsplit(&self.runtime, &self.aot)
                            && self.aot.has_qsa_flash_bq4_headsplit()
                            && (!any_seq_bq2 || self.aot.has_qsa_flash_bq2_headsplit())
                            && (total_dcp_heads & 1) == 0
                            && all_seqs_zero_ovf_fit;

                    if use_headsplit_dcp {
                        let runtime = &self.runtime;
                        let aot = &self.aot;
                        let stream = &self.stream;
                        let arena = &mut self.arena;
                        let dcp_rank = self.dcp_rank;
                        let max_stage_chunk = dcp2_stage.max_chunk_tokens();
                        let mut pending_hs: Option<UnifiedDcpHeadSplitTicket> = None;
                        let mut any_hs_submitted = false;

                        let hs_res: Result<bool> = (|| -> Result<bool> {
                            for s_idx in 0..num_seqs {
                                let slot = em.h_state_indices[s_idx] as usize;
                                let seq_tok_start = em.h_cu_seqlens[s_idx] as usize;
                                let seq_tok_end = em.h_cu_seqlens[s_idx + 1] as usize;
                                let seq_len = seq_tok_end - seq_tok_start;
                                if seq_len == 0 {
                                    continue;
                                }
                                let use_bq2 = has_bq2
                                    && bq2_min_vis
                                        .is_some_and(|min_v| em.h_seq_max_vis[s_idx] >= min_v);
                                let (group_q, zero_ovf_cap, zero_ovf_min) = if use_bq2 {
                                    (2usize, SM75_QSA_BQ2_MAX_UNION_BLOCKS, 1026usize)
                                } else {
                                    (4usize, 2064usize, 2052usize)
                                };
                                let seq_groups = seq_len.div_ceil(group_q);
                                let avail_plan =
                                    arena.remaining_bytes().saturating_sub(1024 * 1024);
                                let max_union_blocks =
                                    if seq_groups * zero_ovf_cap * 5 <= avail_plan {
                                        zero_ovf_cap
                                    } else {
                                        (avail_plan / (seq_groups.max(1) * 5))
                                            .clamp(512, zero_ovf_cap)
                                    };
                                if max_union_blocks < 512 {
                                    return if !any_hs_submitted {
                                        Ok(false)
                                    } else {
                                        Err(Sm75Error::Internal(
                                            "QSA head-split planner arena exhausted mid-batch"
                                                .into(),
                                        ))
                                    };
                                }
                                let pmark = arena.checkpoint();
                                let d_plan_blocks =
                                    arena.alloc_typed::<i32>(seq_groups * max_union_blocks)?;
                                let d_plan_masks8 = arena.alloc(seq_groups * max_union_blocks)?;
                                let d_plan_counts = arena.alloc_typed::<i32>(seq_groups)?;
                                let blk_seq = d_v0220_sorted_blocks_ptr
                                    .add(seq_tok_start * QWEN4_QSA_BLOCK_TOPK);
                                let qpos_seq = view.d_positions.add(seq_tok_start);
                                let plan_res = if use_bq2 {
                                    aot.qsa_plan_bq2_union_blocks(
                                        blk_seq,
                                        qpos_seq,
                                        seq_len as i32,
                                        block_topk,
                                        dcp_rank as i32,
                                        d_plan_blocks.as_mut_ptr() as *mut i32,
                                        d_plan_masks8.as_mut_ptr() as *mut u8,
                                        d_plan_counts.as_mut_ptr() as *mut i32,
                                        max_union_blocks as i32,
                                        stream.raw(),
                                    )
                                } else {
                                    aot.qsa_plan_direct_bq4_dcp2(
                                        blk_seq,
                                        qpos_seq,
                                        seq_len as i32,
                                        block_topk,
                                        dcp_rank as i32,
                                        d_plan_blocks.as_mut_ptr() as *mut i32,
                                        d_plan_masks8.as_mut_ptr() as *mut u8,
                                        d_plan_counts.as_mut_ptr() as *mut i32,
                                        max_union_blocks as i32,
                                        stream.raw(),
                                    )
                                };
                                match plan_res {
                                    Ok(()) => {}
                                    Err(Sm75Error::AotKernel {
                                        status: SM75_ERR_UNSUPPORTED,
                                        ..
                                    }) if !any_hs_submitted => {
                                        arena.restore(pmark);
                                        return Ok(false);
                                    }
                                    Err(err) => {
                                        arena.restore(pmark);
                                        return Err(err);
                                    }
                                }
                                if max_union_blocks < zero_ovf_min {
                                    let mut h_counts = vec![0i32; seq_groups];
                                    runtime.memcpy_d2h_async(
                                        bytemuck::cast_slice_mut(&mut h_counts),
                                        d_plan_counts.as_ptr(),
                                        stream,
                                    )?;
                                    stream.synchronize()?;
                                    if h_counts.iter().any(|&c| c < 0) {
                                        arena.restore(pmark);
                                        return if !any_hs_submitted {
                                            Ok(false)
                                        } else {
                                            Err(Sm75Error::Internal(
                                                "QSA head-split planner overflow mid-batch".into(),
                                            ))
                                        };
                                    }
                                }

                                let bt_row = view.d_block_table.add(slot * view.table_width);
                                let q_seq = (d_q_all.as_ptr() as *const u8)
                                    .add(seq_tok_start * total_dcp_heads * 256 * 2)
                                    as *const c_void;
                                // Head-split layout `[2, total_tokens, q_h, 256]` FP16 +
                                // `[2, total_tokens, q_h, 2]` FP32 LSE: half 0 and half 1 are
                                // separated by `out_row_stride = total_tokens`.
                                let o_seq_hs = (d_local_o_fp16.as_mut_ptr() as *mut u8)
                                    .add(seq_tok_start * q_h * 256 * 2)
                                    as *mut c_void;
                                let lse_seq_hs = (d_local_lse_f32_2.as_mut_ptr() as *mut f32)
                                    .add(seq_tok_start * q_h * 2);

                                // 512..1024 tokens/chunk (aligned to `group_q` = 4 or 2) so 4-8
                                // chunks overlap `qsa_flash(k+1)` with `dcp2.reduce(k)`.
                                let target_chunk_toks =
                                    if seq_len <= 2048 { 512usize } else { 1024usize };
                                let chunk_toks =
                                    (target_chunk_toks.min(max_stage_chunk) / group_q).max(1)
                                        * group_q;
                                let chunk_groups = chunk_toks / group_q;
                                let mut g_off = 0usize;
                                while g_off < seq_groups {
                                    let g_cnt = (seq_groups - g_off).min(chunk_groups);
                                    let row_in_seq = g_off * group_q;
                                    let chunk_rows =
                                        (seq_len - row_in_seq).min(g_cnt * group_q);
                                    let flash_res = if use_bq2 {
                                        aot.qsa_flash_bq2_g8_bn32_headsplit_ptx(
                                            q_seq,
                                            qsa_pool.k_cache.as_ptr(),
                                            qsa_pool.v_cache.as_ptr(),
                                            std::ptr::null(),
                                            v_scales_ptr,
                                            bt_row,
                                            d_plan_blocks.as_ptr() as *const i32,
                                            d_plan_masks8.as_ptr() as *const u8,
                                            d_plan_counts.as_ptr() as *const i32,
                                            o_seq_hs,
                                            lse_seq_hs,
                                            seq_len as i32,
                                            total_dcp_heads as i32,
                                            QWEN4_QSA_PAGE_SIZE as i32,
                                            view.table_width as i32,
                                            max_union_blocks as i32,
                                            g_off as i32,
                                            g_cnt as i32,
                                            0,
                                            total_tokens as i32,
                                            (1.0f32 / 16.0f32) * kv_k_scale,
                                            stream.raw(),
                                        )
                                    } else {
                                        aot.qsa_flash_bq4_g8_bn32_headsplit_ptx(
                                            q_seq,
                                            qsa_pool.k_cache.as_ptr(),
                                            qsa_pool.v_cache.as_ptr(),
                                            std::ptr::null(),
                                            v_scales_ptr,
                                            bt_row,
                                            d_plan_blocks.as_ptr() as *const i32,
                                            d_plan_masks8.as_ptr() as *const u8,
                                            d_plan_counts.as_ptr() as *const i32,
                                            o_seq_hs,
                                            lse_seq_hs,
                                            seq_len as i32,
                                            total_dcp_heads as i32,
                                            QWEN4_QSA_PAGE_SIZE as i32,
                                            view.table_width as i32,
                                            max_union_blocks as i32,
                                            g_off as i32,
                                            g_cnt as i32,
                                            0,
                                            total_tokens as i32,
                                            (1.0f32 / 16.0f32) * kv_k_scale,
                                            stream.raw(),
                                        )
                                    };
                                    match flash_res {
                                        Ok(()) => {}
                                        Err(Sm75Error::AotKernel {
                                            status: SM75_ERR_UNSUPPORTED,
                                            ..
                                        }) if !any_hs_submitted => {
                                            arena.restore(pmark);
                                            return Ok(false);
                                        }
                                        Err(err) => {
                                            arena.restore(pmark);
                                            return Err(err);
                                        }
                                    }
                                    let next_tk = dcp2_stage.submit_reduce_fp16_headsplit_chunk(
                                        stream,
                                        dcp_rank,
                                        d_local_o_fp16.as_ptr(),
                                        d_local_lse_f32_2.as_ptr() as *const f32,
                                        total_tokens,
                                        seq_tok_start + row_in_seq,
                                        chunk_rows,
                                        total_dcp_heads,
                                    )?;
                                    any_hs_submitted = true;
                                    if let Some(prev) = pending_hs.replace(next_tk) {
                                        dcp2_stage.finish_reduce_fp16_headsplit_chunk(
                                            runtime,
                                            aot,
                                            stream,
                                            prev,
                                            d_gate.as_ptr(),
                                            d_attn_out.as_mut_ptr(),
                                        )?;
                                    }
                                    g_off += g_cnt;
                                }
                                arena.restore(pmark);
                            }
                            if let Some(last) = pending_hs.take() {
                                dcp2_stage.finish_reduce_fp16_headsplit_chunk(
                                    runtime,
                                    aot,
                                    stream,
                                    last,
                                    d_gate.as_ptr(),
                                    d_attn_out.as_mut_ptr(),
                                )?;
                            }
                            Ok(true)
                        })();

                        match hs_res {
                            Ok(true) => {
                                qsa_prefill_fa2_done = true;
                            }
                            Ok(false) => {
                                if let Some(tk) = pending_hs.take() {
                                    dcp2_stage.drain_headsplit_ticket_on_error(tk);
                                }
                                arena.restore(qsa_exec_mark);
                            }
                            Err(err) => {
                                dcp2_stage.abort_headsplit();
                                if let Some(tk) = pending_hs.take() {
                                    dcp2_stage.drain_headsplit_ticket_on_error(tk);
                                }
                                arena.restore(qsa_exec_mark);
                                return Err(err);
                            }
                        }
                    } else {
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
                                && bq2_min_vis
                                    .is_some_and(|min_v| em.h_seq_max_vis[s_idx] >= min_v);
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
                            self.dcp2_stage.as_ref().unwrap().reduce_fp16_gated(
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
                            qsa_prefill_fa2_done = true;
                        } else {
                            self.arena.restore(qsa_exec_mark);
                        }
                    }
                }

                // Lazily expand v0.2.2.0 sorted block IDs ONLY if we fell back to legacy QSA paths!
                if !qsa_prefill_fa2_done && !v0220_indices_expanded && !d_v0220_sorted_blocks_ptr.is_null() {
                    let need_expand = use_local_fp16_qsa_prefill
                        || view.max_vis > QWEN4_QSA_OUTPUT_WIDTH as i32
                        || kv_fmt == Sm75QsaKvFormat::Nvfp4 as i32;
                    if need_expand {
                        if d_indices_ptr.is_null() {
                            let d_idx_fb =
                                self.arena.alloc_typed::<i32>(total_tokens * idx_stride)?;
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
                        indices_populated = true;
                    }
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
                            self.dcp2_stage.as_ref(),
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

                if !qsa_prefill_fa2_done
                    && !indices_populated
                    && view.max_vis <= QWEN4_QSA_OUTPUT_WIDTH as i32
                {
                    if d_indices_ptr.is_null() {
                        let d_idx_fb =
                            self.arena.alloc_typed::<i32>(total_tokens * idx_stride)?;
                        d_indices_ptr = d_idx_fb.as_mut_ptr() as *mut i32;
                    }
                    self.aot.qsa_persistent_topk(
                        d_q.as_ptr() as *const f32,
                        view.d_token_vis_lens,
                        d_indices_ptr,
                        total_tokens as i32,
                        sel_width,
                        sel_width,
                        self.stream.raw(),
                    )?;
                    indices_populated = true;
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
                        self.dcp2_stage.as_ref(),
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

                let AttentionBlockWeights::Qsa { ref w, .. } = self.layers[layer_idx].attn else {
                    unreachable!()
                };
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
                        dispatch_native_fp8_ring_or_arena(
                            self.fp8_half_ring.as_mut(),
                            (layer_idx, FP8_DENSE_QSA_O),
                            &self.aot,
                            cublas,
                            &self.stream,
                            &mut self.arena,
                            total_tokens,
                            d_attn_out.as_ptr(),
                            w_o_fp8,
                            d_local_attn_out.as_mut_ptr(),
                            view.in_cuda_graph,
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
                            self.cublaslt_int8_scratch_cap_bytes,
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
                if !view.in_cuda_graph {
                    self.stage_profiler
                        .end_stage_on_stream(PrefillStageKind::QsaAttn, Some(&self.stream));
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
