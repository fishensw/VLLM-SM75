//! 16-layer Full Causal Paged Attention execution for `Qwen3.8-27B` (`head_dim = 256`,
//! Gated / Ungated Q, FP16 / FP8 / NVFP4 KV cache, 3D Interleaved-MRoPE):
//!
//! - **PR #22**: Zero-copy contiguous block-table fast path via `dense_table_start`
//!   (`view.d_block_table.add(start * view.table_width)`, skipping D2D compaction!).
//! - **Drift D5 / D11**: Generalized DCP (`dcp in {2, 4}`) Q-head AllGather via
//!   `crate::common::comm::UnifiedDcpStage` (Peer CE-DMA, zero SM UVA / zero DDR4 on eager
//!   prefill) with fallback to `HostPinnedDcpState` and Direct UVA `DcpDirectWorkspace`.
//! - **Drift D8**: Uncapped single-shot SM75 WMMA Decode CUDA Graph attention supporting
//!   extended context tiers well beyond `4096` (up to `262,144` / `1,048,576`) with dynamic
//!   early-exit at `valid_count` and adaptive split-K.

use super::config::{QWEN38_PAGE_SIZE, Q38_TILED_KV_CHUNK, Q38_TILED_Q_CHUNK};
use super::decode_graph::{Q38EagerMeta, Q38StepView};
use super::weights::{q38_dispatch_linear, Q38FullAttnLayerWeights, Q38KvPool, Qwen38LinearWeight};
use crate::common::comm::UnifiedDcpStage;
use crate::common::gemm::{
    dense_int8_fused_prefill_shape_valid, dispatch_w8a8_int8_weight, sk_locks_for_m,
    try_dispatch_dense_int8_fused_prefill_with_mode, FusedSplit3Table, Int8ActScratch,
};
use crate::common::weights::{DenseLinearWeight, Int8FlatWeight};
use crate::context::DcpDirectWorkspace;
use sm75_aot_sys::types::sm75_fa2_d256_lpt_workspace_bytes;
use sm75_aot_sys::{
    Sm75AotLibrary, Sm75FlashAttnArgs, Sm75FlashAttnMode, Sm75QsaKvFormat, Sm75QsaMergeSplitkArgs,
    Sm75QsaPagedArgs, SM75_MOE_PREFILL_ACCUM_FP16_PRESCALED,
};
use sm75_core::Result;
use sm75_cuda::p2p::HostPinnedDcpState;
use sm75_cuda::{CublasHandle, CudaRuntime, CudaStream, DeviceBuffer, StaticArena};
use sm75_vision::DEFAULT_QWEN4_MROPE_SECTION;
use std::ffi::c_void;

/// Minimum prefill rows `M` for Qwen3.8 Pillar C-3 `dense_int8_fused(accum_mode=1)` on 16 GiB
/// GPUs (`cublaslt_per_ch.is_none()` -> 130 TFLOPS, 0 B shadow VRAM).
pub(crate) const Q38_DENSE_INT8_FUSED_MIN_M: usize = 64;

/// Check whether a concrete `Int8FlatWeight` qualifies for Qwen3.8 Pillar C-3
/// `dense_int8_fused(accum_mode=1)` dispatch on the current eager prefill step.
#[inline(always)]
pub(crate) fn q38_can_use_dense_int8_fused_flat(
    allow_dense_int8_fused: bool,
    in_cuda_graph: bool,
    aot: &Sm75AotLibrary,
    m: usize,
    n: usize,
    k: usize,
    flat: &Int8FlatWeight,
) -> bool {
    allow_dense_int8_fused
        && !in_cuda_graph
        && m >= Q38_DENSE_INT8_FUSED_MIN_M
        && flat.cublaslt_per_ch.is_none()
        && aot.has_dense_prefill_int8_g128_fp16out_sm75()
        && dense_int8_fused_prefill_shape_valid(
            m,
            n,
            k,
            flat.bs_is_humming_layout,
            SM75_MOE_PREFILL_ACCUM_FP16_PRESCALED,
        )
}

/// Qwen3.8 linear dispatcher adding Pillar C-3 explicit parameterized
/// `try_dispatch_dense_int8_fused_prefill_with_mode(..., SM75_MOE_PREFILL_ACCUM_FP16_PRESCALED)`
/// on 16 GiB `Int8Speed` prefill (`cublaslt_per_ch.is_none() && m >= 64`), keeping `Fp16Quality`,
/// NVFP4, cuBLASLt shadow, and Decode/CUDA Graph 100% untouched.
///
/// # Safety
/// Device pointers must be valid on `stream`'s active CUDA device.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn q38_dispatch_linear_prefill(
    runtime: &CudaRuntime,
    aot: &Sm75AotLibrary,
    cublas: &CublasHandle,
    stream: &CudaStream,
    arena: &mut StaticArena,
    scratch: &Int8ActScratch,
    num_sms: u32,
    decode_w8a8: bool,
    locks: *mut i32,
    allow_dense_int8_fused: bool,
    in_cuda_graph: bool,
    m: usize,
    n: usize,
    k: usize,
    a_fp16: *const c_void,
    w: &Qwen38LinearWeight,
    c_fp16: *mut c_void,
) -> Result<()> {
    if m == 0 || n == 0 || k == 0 {
        return Ok(());
    }
    if allow_dense_int8_fused && !in_cuda_graph && m >= Q38_DENSE_INT8_FUSED_MIN_M {
        if let Qwen38LinearWeight::Dense(DenseLinearWeight::Int8W8A8(flat)) = w {
            if flat.cublaslt_per_ch.is_none()
                && try_dispatch_dense_int8_fused_prefill_with_mode(
                    aot,
                    stream,
                    true,
                    m,
                    n,
                    k,
                    a_fp16,
                    flat,
                    c_fp16,
                    SM75_MOE_PREFILL_ACCUM_FP16_PRESCALED,
                )?
            {
                return Ok(());
            }
        }
    }
    q38_dispatch_linear(
        runtime,
        aot,
        cublas,
        stream,
        arena,
        scratch,
        num_sms,
        decode_w8a8,
        locks,
        m,
        n,
        k,
        a_fp16,
        w,
        c_fp16,
    )
}

/// Zero-allocation immutable runtime bundle for [`run_full_attn_layer`].
pub(crate) struct Q38FullAttnCtx<'a> {
    pub(crate) runtime: &'a CudaRuntime,
    pub(crate) aot: &'a Sm75AotLibrary,
    pub(crate) cublas: &'a CublasHandle,
    pub(crate) stream: &'a CudaStream,
    pub(crate) int8_act_scratch: &'a Int8ActScratch,
    pub(crate) num_sms: u32,
    pub(crate) decode_w8a8: bool,
    pub(crate) allow_dense_int8_fused: bool,
    pub(crate) humming_locks: *mut i32,
    pub(crate) h: usize,
    pub(crate) eps: f32,
    pub(crate) rotary_dim: i32,
    pub(crate) rope_theta: f32,
    pub(crate) q_h: usize,
    pub(crate) kv_h: usize,
    pub(crate) hd: usize,
    pub(crate) dcp: usize,
    pub(crate) dcp_rank: usize,
    pub(crate) dcp_ws: Option<&'a DcpDirectWorkspace>,
    pub(crate) dcp_stage: Option<&'a UnifiedDcpStage>,
    pub(crate) host_pinned_dcp: Option<&'a HostPinnedDcpState>,
    pub(crate) attn_qkv_split_tbl_gated: Option<&'a FusedSplit3Table>,
    pub(crate) attn_qkv_split_tbl_plain: Option<&'a FusedSplit3Table>,
    pub(crate) unit_gate_buf: &'a DeviceBuffer,
    pub(crate) num_kv_blocks: u64,
    pub(crate) max_seq_slots: usize,
    pub(crate) kv_fmt: i32,
    pub(crate) kv_row_elems: i64,
    pub(crate) lut_ptr: *const c_void,
}

/// Resolve the dense `[num_seqs, table_width]` block-table pointer for FA2 kernels using PR #22's
/// contiguous-slice fast path (`dense_table_start`), falling back to D2D compaction ONLY when
/// active sequence slots are non-contiguous or out of order.
///
/// # Safety
/// Device pointers inside `view` must be valid on `stream`'s active CUDA device.
#[inline(always)]
unsafe fn resolve_fa2_block_table(
    runtime: &CudaRuntime,
    stream: &CudaStream,
    arena: &mut StaticArena,
    view: &Q38StepView,
    eager: Option<&Q38EagerMeta<'_>>,
    dense_table_start: Option<usize>,
) -> Result<*const i32> {
    if let Some(offset) = dense_table_start.and_then(|start| start.checked_mul(view.table_width)) {
        return Ok(view.d_block_table.add(offset));
    }
    if let Some(em) = eager {
        let num_seqs = view.num_seqs;
        let d_bt_dense = arena.alloc_typed::<i32>(num_seqs * view.table_width)?;
        let row_bytes = view.table_width * 4;
        for s in 0..num_seqs {
            let slot = em.h_state_indices[s] as usize;
            runtime.memcpy_d2d_async(
                (d_bt_dense.as_mut_ptr() as *mut u8).add(s * row_bytes) as *mut c_void,
                (view.d_block_table as *const u8).add(slot * row_bytes) as *const c_void,
                row_bytes,
                stream,
            )?;
        }
        return Ok(d_bt_dense.as_ptr() as *const i32);
    }
    Ok(view.d_block_table)
}

/// Unified DCP (`dcp in {2, 4}`) Q-head AllGather:
/// 1. Eager prefill (`!in_cuda_graph`): Peer CE-DMA via `UnifiedDcpStage::allgather_q_fp16`
///    (0 SM UVA, 0 host DDR4, supports BOTH `dcp == 2` and `dcp == 4`).
/// 2. Eager prefill fallback (`total_tokens >= 64`): `HostPinnedDcpState::allgather_q_fp16`.
/// 3. Decode & CUDA Graph (100% graph safe, zero NCCL): Direct UVA `p2p_allgather_fp16`.
///
/// # Safety
/// Device pointers must be valid on `ctx.stream`'s active CUDA device.
#[inline(always)]
unsafe fn dcp_allgather_q_fp16(
    ctx: &Q38FullAttnCtx<'_>,
    d_q_local: *const c_void,
    d_q_all: *mut c_void,
    num_tokens: usize,
    in_cuda_graph: bool,
) -> Result<()> {
    let q_dim = ctx.q_h * ctx.hd;
    let total_dcp_heads = ctx.dcp * ctx.q_h;
    let dcp_q_dim = total_dcp_heads * ctx.hd;

    if !in_cuda_graph {
        if let Some(stage) = ctx.dcp_stage {
            if stage.dcp_size() == ctx.dcp && stage.can_allgather_q_fp16() {
                return stage.allgather_q_fp16(
                    ctx.dcp_rank,
                    d_q_local,
                    d_q_all,
                    num_tokens,
                    ctx.stream,
                );
            }
        }
        if num_tokens >= 64 {
            if let Some(hp_dcp) = ctx.host_pinned_dcp {
                if hp_dcp.dcp_size() == ctx.dcp {
                    return hp_dcp.allgather_q_fp16(
                        ctx.dcp_rank,
                        d_q_local,
                        d_q_all,
                        num_tokens,
                        q_dim,
                        ctx.stream,
                    );
                }
            }
        }
    }

    let dcp_ws = ctx
        .dcp_ws
        .expect("DcpDirectWorkspace required when dcp > 1");
    let mut ag_off = 0usize;
    while ag_off < num_tokens {
        let ct = (num_tokens - ag_off).min(dcp_ws.max_tokens);
        let in_chunk = (d_q_local as *const u8).add(ag_off * q_dim * 2) as *const c_void;
        let out_chunk = (d_q_all as *mut u8).add(ag_off * dcp_q_dim * 2) as *mut c_void;
        ctx.aot.p2p_allgather_fp16(
            in_chunk,
            out_chunk,
            dcp_ws.peer_q_buf_ptrs.as_ptr() as *const u64,
            dcp_ws.peer_q_flag_ptrs.as_ptr() as *const u64,
            dcp_ws.q_staging.raw_mut_ptr(),
            dcp_ws.q_flags.raw_mut_ptr() as *mut u32,
            dcp_ws.q_epoch.raw_mut_ptr() as *mut u64,
            ct as i64,
            q_dim as i32,
            ctx.dcp as i32,
            ctx.dcp_rank as i32,
            ctx.stream.raw(),
        )?;
        ag_off += ct;
    }
    Ok(())
}

/// Execute one Qwen3.8 Full Causal Paged Attention layer (`qkv_proj` -> QK-RMSNorm ->
/// RoPE / 3D MRoPE -> KV store -> FA2 D=256 / Graph-Safe WMMA / Tiled WMMA -> `o_proj`).
///
/// # Safety
/// All device pointers must be valid on `ctx.stream`'s active CUDA device.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn run_full_attn_layer(
    ctx: &Q38FullAttnCtx<'_>,
    arena: &mut StaticArena,
    w: &Q38FullAttnLayerWeights,
    kv_pool: &Q38KvPool,
    view: &Q38StepView,
    eager: Option<&Q38EagerMeta<'_>>,
    dense_table_start: Option<usize>,
    normed_int8_ready: bool,
    d_normed: *const c_void,
    d_local_out: *mut c_void,
) -> Result<()> {
    let total_tokens = view.total_tokens;
    let num_seqs = view.num_seqs;
    let q_h = ctx.q_h;
    let kv_h = ctx.kv_h;
    let hd = ctx.hd;
    let q_dim = q_h * hd;
    let q_proj_cols = if w.is_gated_q { 2 * q_dim } else { q_dim };
    let kv_dim = kv_h * hd;
    let total_qkv = q_proj_cols + 2 * kv_dim;

    let d_qkv = arena.alloc(total_tokens * total_qkv * 2)?;
    if normed_int8_ready {
        if let Qwen38LinearWeight::Dense(DenseLinearWeight::Int8W8A8(flat)) = &w.qkv_proj {
            dispatch_w8a8_int8_weight(
                ctx.aot,
                ctx.stream,
                ctx.num_sms,
                sk_locks_for_m(ctx.humming_locks, total_tokens),
                total_tokens,
                total_qkv,
                ctx.h,
                ctx.int8_act_scratch.q_buf.as_ptr() as *const i8,
                ctx.int8_act_scratch.s_buf.as_ptr() as *const f32,
                flat,
                d_qkv.as_mut_ptr(),
            )?;
        } else {
            q38_dispatch_linear_prefill(
                ctx.runtime,
                ctx.aot,
                ctx.cublas,
                ctx.stream,
                arena,
                ctx.int8_act_scratch,
                ctx.num_sms,
                ctx.decode_w8a8,
                ctx.humming_locks,
                ctx.allow_dense_int8_fused,
                view.in_cuda_graph,
                total_tokens,
                total_qkv,
                ctx.h,
                d_normed,
                &w.qkv_proj,
                d_qkv.as_mut_ptr(),
            )?;
        }
    } else {
        q38_dispatch_linear_prefill(
            ctx.runtime,
            ctx.aot,
            ctx.cublas,
            ctx.stream,
            arena,
            ctx.int8_act_scratch,
            ctx.num_sms,
            ctx.decode_w8a8,
            ctx.humming_locks,
            ctx.allow_dense_int8_fused,
            view.in_cuda_graph,
            total_tokens,
            total_qkv,
            ctx.h,
            d_normed,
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
        let d_qg = arena.alloc(total_tokens * q_proj_cols * 2)?;
        let d_k = arena.alloc(total_tokens * kv_dim * 2)?;
        let d_v = arena.alloc(total_tokens * kv_dim * 2)?;
        let tbl_opt = if w.is_gated_q {
            ctx.attn_qkv_split_tbl_gated
        } else {
            ctx.attn_qkv_split_tbl_plain
        };
        if let Some(tbl) = tbl_opt {
            tbl.split_fp16(
                ctx.aot,
                ctx.runtime,
                ctx.stream,
                d_qkv.as_ptr(),
                d_qg.as_mut_ptr(),
                d_k.as_mut_ptr(),
                d_v.as_mut_ptr(),
                total_tokens,
            )?;
        } else {
            let rs = total_qkv * 2;
            for t in 0..total_tokens {
                let src = (d_qkv.as_ptr() as *const u8).add(t * rs);
                ctx.runtime.memcpy_d2d_async(
                    (d_qg.as_mut_ptr() as *mut u8).add(t * q_proj_cols * 2) as *mut c_void,
                    src as *const c_void,
                    q_proj_cols * 2,
                    ctx.stream,
                )?;
                ctx.runtime.memcpy_d2d_async(
                    (d_k.as_mut_ptr() as *mut u8).add(t * kv_dim * 2) as *mut c_void,
                    src.add(q_proj_cols * 2) as *const c_void,
                    kv_dim * 2,
                    ctx.stream,
                )?;
                ctx.runtime.memcpy_d2d_async(
                    (d_v.as_mut_ptr() as *mut u8).add(t * kv_dim * 2) as *mut c_void,
                    src.add((q_proj_cols + kv_dim) * 2) as *const c_void,
                    kv_dim * 2,
                    ctx.stream,
                )?;
            }
        }
        (d_qg.as_mut_ptr(), d_k.as_mut_ptr(), d_v.as_mut_ptr())
    };

    let (d_q_ptr, d_gate_ptr) = if w.is_gated_q {
        let d_q = arena.alloc(total_tokens * q_dim * 2)?;
        let d_gate = arena.alloc(total_tokens * q_dim * 2)?;
        ctx.aot.qsa_split_qgate_fp16(
            d_qg_ptr as *const c_void,
            d_q.as_mut_ptr(),
            d_gate.as_mut_ptr(),
            total_tokens as i64,
            q_h as i32,
            hd as i32,
            ctx.stream.raw(),
        )?;
        (d_q.as_mut_ptr(), d_gate.as_ptr())
    } else {
        (d_qg_ptr, std::ptr::null())
    };

    ctx.aot.qk_rmsnorm_fp16(
        d_q_ptr,
        w.q_norm.as_ptr(),
        total_tokens as i64,
        q_h as i32,
        hd as i32,
        ctx.eps,
        1,
        ctx.stream.raw(),
    )?;
    ctx.aot.qk_rmsnorm_fp16(
        d_k_ptr,
        w.k_norm.as_ptr(),
        total_tokens as i64,
        kv_h as i32,
        hd as i32,
        ctx.eps,
        1,
        ctx.stream.raw(),
    )?;

    if !view.d_mrope_pos_3d.is_null() && !view.d_mrope_cos_sin.is_null() {
        let [sec_t, sec_h, sec_w] = DEFAULT_QWEN4_MROPE_SECTION;
        ctx.aot.interleaved_mrope_3d_fp16(
            d_q_ptr,
            d_k_ptr,
            view.d_mrope_pos_3d,
            view.d_mrope_cos_sin,
            total_tokens as i64,
            q_h as i32,
            kv_h as i32,
            hd as i32,
            ctx.rotary_dim,
            sec_t as i32,
            sec_h as i32,
            sec_w as i32,
            ctx.stream.raw(),
        )?;
    } else {
        ctx.aot.qsa_neox_partial_rope_fp16(
            d_q_ptr,
            d_k_ptr,
            view.d_rope_positions,
            total_tokens as i64,
            q_h as i32,
            kv_h as i32,
            hd as i32,
            ctx.rotary_dim,
            ctx.rope_theta,
            ctx.stream.raw(),
        )?;
    }

    let (ks, vs) = if ctx.kv_fmt == Sm75QsaKvFormat::Fp8 as i32 {
        (w.k_scale, w.v_scale)
    } else {
        (1.0f32, 1.0f32)
    };
    ctx.aot.qsa_kv_quant_store(
        d_k_ptr as *const c_void,
        d_v_ptr as *const c_void,
        view.d_slot_mapping,
        kv_pool.k_cache.raw_mut_ptr(),
        kv_pool.v_cache.raw_mut_ptr(),
        total_tokens as i32,
        kv_h as i32,
        hd as i32,
        QWEN38_PAGE_SIZE as i32,
        ctx.kv_fmt,
        ks,
        vs,
        ctx.stream.raw(),
    )?;

    let d_attn_out = arena.alloc(total_tokens * q_dim * 2)?;
    let softmax_scale = 1.0f32 / (hd as f32).sqrt();
    let stride_kv_head = ctx.kv_row_elems;
    let stride_kv_page = (kv_h as i64) * stride_kv_head;
    let stride_kv_block = (QWEN38_PAGE_SIZE as i64) * stride_kv_page;
    let dcp_single_shot_mem_ok = if ctx.dcp > 1 {
        total_tokens * (ctx.dcp * q_h) * hd * 6 <= 96 * 1024 * 1024
    } else {
        true
    };
    let single_shot_idx_bytes = total_tokens
        .saturating_mul(view.max_vis.max(1) as usize + 1)
        .saturating_mul(4);
    let use_single_shot_wmma = if view.in_cuda_graph {
        // Drift D8: `decode_graph_bucket_key` already vetted `view.max_vis` (tiered up to 262K/1M)
        // and index-buffer arena headroom, so CUDA Graph decode ALWAYS runs the graph-safe WMMA path.
        true
    } else {
        view.max_vis <= Q38_TILED_KV_CHUNK as i32
            && single_shot_idx_bytes <= 64 * 1024 * 1024
            && dcp_single_shot_mem_ok
    };

    if !view.in_cuda_graph
        && ctx.dcp <= 1
        && hd == 256
        && ctx.kv_fmt != Sm75QsaKvFormat::Nvfp4 as i32
        && ctx.aot.has_fa2_d256_paged_prefill()
        && (view.has_prefill
            || view.max_seq_tokens >= 16
            || view.max_vis > Q38_TILED_KV_CHUNK as i32)
    {
        // FA2 D=256 Paged Prefill (all 16 gated & ungated full-attention layers, PR #22 zero-copy BT).
        let amark = arena.checkpoint();
        let bt_for_fa2 =
            resolve_fa2_block_table(ctx.runtime, ctx.stream, arena, view, eager, dense_table_start)?;
        let lpt_ws_bytes = if num_seqs > 1 {
            sm75_fa2_d256_lpt_workspace_bytes(num_seqs, total_tokens)
        } else {
            0
        };
        let (ws_ptr, ws_bytes) = if lpt_ws_bytes > 0 {
            let d_ws = arena.alloc(lpt_ws_bytes)?;
            (d_ws.as_mut_ptr(), d_ws.len())
        } else {
            (std::ptr::null_mut(), 0)
        };
        let gate_opt = if w.is_gated_q {
            d_gate_ptr
        } else {
            std::ptr::null()
        };
        ctx.aot.fa2_d256_paged_prefill_fp16(
            d_q_ptr as *const c_void,
            kv_pool.k_cache.as_ptr(),
            kv_pool.v_cache.as_ptr(),
            view.d_cu_seqlens,
            bt_for_fa2,
            view.d_seq_lens_kv,
            ctx.lut_ptr,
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
            ctx.kv_fmt,
            1,
            0,
            0,
            softmax_scale * ks,
            vs,
            ctx.stream.raw(),
        )?;
        arena.restore(amark);
    } else if !view.in_cuda_graph
        && ctx.dcp > 1
        && hd == 256
        && ctx.kv_fmt != Sm75QsaKvFormat::Nvfp4 as i32
        && ctx.aot.has_fa2_d256_paged_prefill_lse()
        && dcp_single_shot_mem_ok
        && (view.has_prefill
            || view.max_seq_tokens >= 16
            || view.max_vis > Q38_TILED_KV_CHUNK as i32)
    {
        // F05 + PR #22 + D5/D11: FA2 D=256 Paged Prefill with DCP=2/4 LSE merge.
        let amark = arena.checkpoint();
        let dcp_ws = ctx.dcp_ws.unwrap();
        let total_dcp_heads = ctx.dcp * q_h;
        let dcp_q_dim = total_dcp_heads * hd;
        let d_q_all = arena.alloc(total_tokens * dcp_q_dim * 2)?;
        let d_dcp_partial_out = arena.alloc_typed::<f32>(total_tokens * dcp_q_dim)?;
        let d_dcp_partial_lse = arena.alloc_typed::<f32>(total_tokens * total_dcp_heads)?;

        // 1. Generalized DCP (`dcp in {2, 4}`) Q-head AllGather (UnifiedDcpStage Peer CE-DMA -> HostPinned -> UVA).
        dcp_allgather_q_fp16(ctx, d_q_ptr as *const c_void, d_q_all.as_mut_ptr(), total_tokens, false)?;

        // 2. PR #22 zero-copy contiguous block-table slice (compact only when non-contiguous).
        let bt_for_fa2 =
            resolve_fa2_block_table(ctx.runtime, ctx.stream, arena, view, eager, dense_table_start)?;
        let lpt_ws_bytes = if num_seqs > 1 {
            sm75_fa2_d256_lpt_workspace_bytes(num_seqs, total_tokens)
        } else {
            0
        };
        let (ws_ptr, ws_bytes) = if lpt_ws_bytes > 0 {
            let d_ws = arena.alloc(lpt_ws_bytes)?;
            (d_ws.as_mut_ptr(), d_ws.len())
        } else {
            (std::ptr::null_mut(), 0)
        };

        // 3. FA2 D=256 paged prefill with per-token DCP visibility lens -> FP32 + natural-log LSE.
        ctx.aot.fa2_d256_paged_prefill_lse_fp16(
            d_q_all.as_ptr(),
            kv_pool.k_cache.as_ptr(),
            kv_pool.v_cache.as_ptr(),
            view.d_cu_seqlens,
            bt_for_fa2,
            view.d_seq_lens_kv,
            view.d_token_vis_lens,
            ctx.lut_ptr,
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
            ctx.kv_fmt,
            1,
            1, // output_is_fp32 = 1 for exact DCP LSE merge
            softmax_scale * ks,
            vs,
            ctx.stream.raw(),
        )?;

        // 4. Direct UVA DCP FP32 LSE All-to-All Reduce (base-e LSE!) + optional sigmoid gate -> FP16.
        let gate_mode = if w.is_gated_q { 0i32 } else { -1i32 };
        let mut dcp_off = 0usize;
        while dcp_off < total_tokens {
            let ct = (total_tokens - dcp_off).min(dcp_ws.max_tokens);
            let po_ptr = (d_dcp_partial_out.as_ptr() as *const f32).add(dcp_off * dcp_q_dim);
            let pl_ptr = (d_dcp_partial_lse.as_ptr() as *const f32).add(dcp_off * total_dcp_heads);
            let gate_chunk = if w.is_gated_q {
                (d_gate_ptr as *const u8).add(dcp_off * q_dim * 2) as *const c_void
            } else {
                std::ptr::null()
            };
            let out_chunk =
                (d_attn_out.as_mut_ptr() as *mut u8).add(dcp_off * q_dim * 2) as *mut c_void;
            let mut dcp_args = dcp_ws.build_lse_reduce_args(
                po_ptr,
                pl_ptr,
                std::ptr::null_mut(),
                ct,
                total_dcp_heads,
            );
            // CRITICAL (F05): `sm75_fa2_d256_paged_prefill_lse_fp16` outputs natural-log LSE!
            dcp_args.is_lse_base_on_e = 1;
            ctx.aot.dcp_direct_a2a_lse_reduce_gated_fp16(
                &dcp_args,
                gate_chunk,
                out_chunk,
                gate_mode,
                ctx.stream.raw(),
            )?;
            dcp_off += ct;
        }
        arena.restore(amark);
    } else if !view.in_cuda_graph
        && ctx.dcp <= 1
        && !w.is_gated_q
        && ctx.kv_fmt != Sm75QsaKvFormat::Nvfp4 as i32
        && (vs - 1.0f32).abs() < 1e-6
    {
        // Ungated DCP=1 FP16/FP8 full causal paged FlashAttention-2 (PR #22 zero-copy BT).
        let amark = arena.checkpoint();
        let bt_for_fa =
            resolve_fa2_block_table(ctx.runtime, ctx.stream, arena, view, eager, dense_table_start)?;
        let ws_bytes = (total_tokens * q_h * 32).max(64 * 1024);
        let d_fa_ws = arena.alloc(ws_bytes)?;
        let fa_args = Sm75FlashAttnArgs {
            q: d_q_ptr as *const c_void,
            k: kv_pool.k_cache.as_ptr(),
            v: kv_pool.v_cache.as_ptr(),
            cu_seqlens_q: view.d_cu_seqlens,
            cu_seqlens_kv: std::ptr::null(),
            block_table: bt_for_fa,
            seq_lens_kv: view.d_seq_lens_kv,
            kv_lut: ctx.lut_ptr,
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
            kv_dtype: ctx.kv_fmt,
            mode: Sm75FlashAttnMode::CausalPaged as i32,
            softmax_scale: softmax_scale * ks,
        };
        ctx.aot.flash_attn_forward(&fa_args, ctx.stream.raw())?;
        arena.restore(amark);
    } else if use_single_shot_wmma {
        // Fast single-shot SM75 WMMA paged attention (100% CUDA Graph safe, extended beyond 4096
        // context via Drift D8 context tiers, supporting FP16 / FP8 / NVFP4 + fused FP32 sigmoid
        // gate + Direct UVA DCP2/4!).
        let amark = arena.checkpoint();
        let sel_w = view.max_vis.max(1);
        let d_idx = arena.alloc_typed::<i32>(total_tokens * (sel_w as usize + 1))?;
        ctx.aot.qsa_persistent_topk(
            d_q_ptr as *const f32,
            view.d_token_vis_lens,
            d_idx.as_mut_ptr() as *mut i32,
            total_tokens as i32,
            sel_w,
            sel_w,
            ctx.stream.raw(),
        )?;
        let num_tiles = (sel_w as usize).div_ceil(32);
        let max_splits_cap = if (sel_w as usize) > Q38_TILED_KV_CHUNK {
            64usize
        } else {
            32usize
        };
        let num_splits = if total_tokens <= 8 && num_tiles >= 4 {
            (num_tiles / 2).clamp(1, max_splits_cap)
        } else if view.in_cuda_graph && total_tokens <= 32 && num_tiles >= 128 {
            (num_tiles / 16).clamp(1, 16)
        } else {
            1
        };
        if ctx.dcp > 1 {
            let dcp_ws = ctx.dcp_ws.unwrap();
            let total_dcp_heads = ctx.dcp * q_h;
            let dcp_q_dim = total_dcp_heads * hd;
            let d_q_all = arena.alloc(total_tokens * dcp_q_dim * 2)?;
            let d_dcp_partial_out = arena.alloc_typed::<f32>(total_tokens * dcp_q_dim)?;
            let d_dcp_partial_lse = arena.alloc_typed::<f32>(total_tokens * total_dcp_heads)?;

            // 1. Q-head AllGather (Direct UVA inside CUDA Graph; UnifiedDcpStage on eager).
            dcp_allgather_q_fp16(
                ctx,
                d_q_ptr as *const c_void,
                d_q_all.as_mut_ptr(),
                total_tokens,
                view.in_cuda_graph,
            )?;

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
                    lut: ctx.lut_ptr,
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
                    num_blocks: ctx.num_kv_blocks as i32,
                    num_requests: ctx.max_seq_slots as i32,
                    sel_width: sel_w,
                    page_size: QWEN38_PAGE_SIZE as i32,
                    table_width: view.table_width as i32,
                    kv_heads: kv_h as i32,
                    heads: total_dcp_heads as i32,
                    num_splits: 1,
                    kv_format: ctx.kv_fmt,
                    return_lse: 1,
                };
                ctx.aot.qsa_paged_wmma(&qsa_args, ctx.stream.raw())?;
            } else {
                let d_part_out = arena.alloc_typed::<f32>(num_splits * total_tokens * dcp_q_dim)?;
                let d_part_lse =
                    arena.alloc_typed::<f32>(num_splits * total_tokens * total_dcp_heads)?;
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
                    lut: ctx.lut_ptr,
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
                    num_blocks: ctx.num_kv_blocks as i32,
                    num_requests: ctx.max_seq_slots as i32,
                    sel_width: sel_w,
                    page_size: QWEN38_PAGE_SIZE as i32,
                    table_width: view.table_width as i32,
                    kv_heads: kv_h as i32,
                    heads: total_dcp_heads as i32,
                    num_splits: num_splits as i32,
                    kv_format: ctx.kv_fmt,
                    return_lse: 1,
                };
                ctx.aot.qsa_paged_wmma(&qsa_args, ctx.stream.raw())?;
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
                ctx.aot.qsa_merge_splitk(&merge_args, ctx.stream.raw())?;
            }

            // 3. Fused Direct UVA DCP FP32 LSE All-to-All Reduce + optional sigmoid gate -> FP16.
            let gate_mode = if w.is_gated_q { 0i32 } else { -1i32 };
            let mut dcp_off = 0usize;
            while dcp_off < total_tokens {
                let ct = (total_tokens - dcp_off).min(dcp_ws.max_tokens);
                let po_ptr = (d_dcp_partial_out.as_ptr() as *const f32).add(dcp_off * dcp_q_dim);
                let pl_ptr =
                    (d_dcp_partial_lse.as_ptr() as *const f32).add(dcp_off * total_dcp_heads);
                let gate_chunk = if w.is_gated_q {
                    (d_gate_ptr as *const u8).add(dcp_off * q_dim * 2) as *const c_void
                } else {
                    std::ptr::null()
                };
                let out_chunk =
                    (d_attn_out.as_mut_ptr() as *mut u8).add(dcp_off * q_dim * 2) as *mut c_void;
                let dcp_args = dcp_ws.build_lse_reduce_args(
                    po_ptr,
                    pl_ptr,
                    std::ptr::null_mut(),
                    ct,
                    total_dcp_heads,
                );
                ctx.aot.dcp_direct_a2a_lse_reduce_gated_fp16(
                    &dcp_args,
                    gate_chunk,
                    out_chunk,
                    gate_mode,
                    ctx.stream.raw(),
                )?;
                dcp_off += ct;
            }
        } else {
            let eff_gate = if w.is_gated_q {
                d_gate_ptr
            } else {
                ctx.unit_gate_buf.as_ptr()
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
                    lut: ctx.lut_ptr,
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
                    num_blocks: ctx.num_kv_blocks as i32,
                    num_requests: ctx.max_seq_slots as i32,
                    sel_width: sel_w,
                    page_size: QWEN38_PAGE_SIZE as i32,
                    table_width: view.table_width as i32,
                    kv_heads: kv_h as i32,
                    heads: q_h as i32,
                    num_splits: 1,
                    kv_format: ctx.kv_fmt,
                    return_lse: 0,
                };
                ctx.aot.qsa_paged_wmma(&qsa_args, ctx.stream.raw())?;
            } else {
                let d_part_out = arena.alloc_typed::<f32>(num_splits * total_tokens * q_dim)?;
                let d_part_lse = arena.alloc_typed::<f32>(num_splits * total_tokens * q_h)?;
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
                    lut: ctx.lut_ptr,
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
                    num_blocks: ctx.num_kv_blocks as i32,
                    num_requests: ctx.max_seq_slots as i32,
                    sel_width: sel_w,
                    page_size: QWEN38_PAGE_SIZE as i32,
                    table_width: view.table_width as i32,
                    kv_heads: kv_h as i32,
                    heads: q_h as i32,
                    num_splits: num_splits as i32,
                    kv_format: ctx.kv_fmt,
                    return_lse: 0,
                };
                ctx.aot.qsa_paged_wmma(&qsa_args, ctx.stream.raw())?;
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
                ctx.aot.qsa_merge_splitk(&merge_args, ctx.stream.raw())?;
            }
        }
        arena.restore(amark);
    } else {
        // Ultra-long context tiled WMMA FlashAttention (up to 262,144 tokens = 64 x 4096)
        // supporting FP16, FP8, NVFP4 KV caches + exact FP32 sigmoid gate + Generalized DCP2/4!
        let em = eager.expect("eager meta required for >4K tiled attention");
        let amark = arena.checkpoint();
        let eff_heads = if ctx.dcp > 1 { ctx.dcp * q_h } else { q_h };
        let eff_q_dim = eff_heads * hd;
        let num_kv_chunks = (view.max_vis.max(1) as usize)
            .div_ceil(Q38_TILED_KV_CHUNK)
            .min(64);
        let d_chunk_idx = arena.alloc_typed::<i32>(Q38_TILED_Q_CHUNK * (Q38_TILED_KV_CHUNK + 1))?;
        let d_part_out = arena.alloc_typed::<f32>(num_kv_chunks * Q38_TILED_Q_CHUNK * eff_q_dim)?;
        let d_part_lse = arena.alloc_typed::<f32>(num_kv_chunks * Q38_TILED_Q_CHUNK * eff_heads)?;
        let d_dcp_q_tile = if ctx.dcp > 1 {
            Some(arena.alloc(Q38_TILED_Q_CHUNK * eff_q_dim * 2)?)
        } else {
            None
        };
        let d_dcp_merged_out = if ctx.dcp > 1 {
            Some(arena.alloc_typed::<f32>(Q38_TILED_Q_CHUNK * eff_q_dim)?)
        } else {
            None
        };
        let d_dcp_merged_lse = if ctx.dcp > 1 {
            Some(arena.alloc_typed::<f32>(Q38_TILED_Q_CHUNK * eff_heads)?)
        } else {
            None
        };
        let mut h_idx_chunk = vec![-1i32; Q38_TILED_Q_CHUNK * (Q38_TILED_KV_CHUNK + 1)];

        let mut q_off = 0usize;
        while q_off < total_tokens {
            let q_ct = (total_tokens - q_off).min(Q38_TILED_Q_CHUNK);
            let q_sub = (d_q_ptr as *const u8).add(q_off * q_dim * 2) as *const c_void;
            let out_sub =
                (d_attn_out.as_mut_ptr() as *mut u8).add(q_off * q_dim * 2) as *mut c_void;
            let gate_sub = if w.is_gated_q {
                (d_gate_ptr as *const u8).add(q_off * q_dim * 2) as *const c_void
            } else if ctx.dcp > 1 {
                std::ptr::null()
            } else {
                ctx.unit_gate_buf.as_ptr()
            };
            let t2r_sub = view.d_token_to_req.add(q_off);

            let q_tile_ptr = if ctx.dcp > 1 {
                let q_all_buf = d_dcp_q_tile.as_ref().unwrap();
                dcp_allgather_q_fp16(ctx, q_sub, q_all_buf.as_mut_ptr(), q_ct, false)?;
                q_all_buf.as_ptr()
            } else {
                q_sub
            };

            let mut max_vis_chunk = 1usize;
            for r in 0..q_ct {
                max_vis_chunk = max_vis_chunk.max(em.h_token_vis_lens[q_off + r].max(1) as usize);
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
                ctx.runtime.memcpy_h2d_async(
                    d_chunk_idx.as_mut_ptr(),
                    bytemuck::cast_slice(&h_idx_chunk[..upload_len]),
                    ctx.stream,
                )?;

                let part_o_c = (d_part_out.as_mut_ptr() as *mut f32).add(c * q_ct * eff_q_dim)
                    as *mut c_void;
                let part_l_c = (d_part_lse.as_mut_ptr() as *mut f32).add(c * q_ct * eff_heads)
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
                    lut: ctx.lut_ptr,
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
                    num_blocks: ctx.num_kv_blocks as i32,
                    num_requests: ctx.max_seq_slots as i32,
                    sel_width: sel_w as i32,
                    page_size: QWEN38_PAGE_SIZE as i32,
                    table_width: view.table_width as i32,
                    kv_heads: kv_h as i32,
                    heads: eff_heads as i32,
                    num_splits: 1,
                    kv_format: ctx.kv_fmt,
                    return_lse: 1,
                };
                ctx.aot.qsa_paged_wmma(&qsa_args, ctx.stream.raw())?;
            }

            if ctx.dcp > 1 {
                let dcp_ws = ctx.dcp_ws.unwrap();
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
                ctx.aot.qsa_merge_splitk(&merge_args, ctx.stream.raw())?;

                let dcp_args = dcp_ws.build_lse_reduce_args(
                    merged_o.as_ptr() as *const f32,
                    merged_l.as_ptr() as *const f32,
                    std::ptr::null_mut(),
                    q_ct,
                    eff_heads,
                );
                let gate_mode = if w.is_gated_q { 0i32 } else { -1i32 };
                ctx.aot.dcp_direct_a2a_lse_reduce_gated_fp16(
                    &dcp_args,
                    gate_sub,
                    out_sub,
                    gate_mode,
                    ctx.stream.raw(),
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
                ctx.aot.qsa_merge_splitk(&merge_args, ctx.stream.raw())?;
            }
            q_off += q_ct;
        }
        arena.restore(amark);
    }

    q38_dispatch_linear_prefill(
        ctx.runtime,
        ctx.aot,
        ctx.cublas,
        ctx.stream,
        arena,
        ctx.int8_act_scratch,
        ctx.num_sms,
        ctx.decode_w8a8,
        ctx.humming_locks,
        ctx.allow_dense_int8_fused,
        view.in_cuda_graph,
        total_tokens,
        ctx.h,
        q_dim,
        d_attn_out.as_ptr(),
        &w.o_proj,
        d_local_out,
    )
}
