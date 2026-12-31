//! Qwen4 Hyper-Connections (HC / HC-SP) fused prefill & decode kernels plus TP collective
//! transport, absorbing PR #21 Hunks 2 & 3:
//! - Hunk 2: `p2p_push_allgather4_fp16` unpacks directly into `recv_ptr` (eliminating `ar_buf`
//!   write-read race and redundant D2D copy).
//! - Hunk 3: [`agree_first_sp4_mixer`] host-side voting barrier via `TpSyncState::barrier_all_ok`
//!   preventing a single failing rank from deadlocking peer ranks inside device-side peer wait.

use super::config::{
    env_prefill_hc_imma_enabled, env_prefill_hc_up_fused, prof_begin_opt, prof_end_opt, HcTarget,
    MAX_DECODE_GRAPH_TOKENS, PROF_COMM_AR, PROF_HC, QWEN4_HC_COUNT,
    QWEN4_HC_DECODE_PARTIAL_MAX_M, QWEN4_HC_DECODE_SPLIT_K, QWEN4_HC_HIDDEN, QWEN4_HC_LOWRANK,
    QWEN4_HIDDEN_SIZE, QWEN4_RMS_EPS,
};
use super::forward::Qwen4FullGpuRunner;
use super::weights::{HcBlockWeights, HcWeightRepr};
use crate::common::comm::{tp_allgather_fp16_serialized, tp_reduce_scatter_fp16};
use crate::common::gemm::{
    acquire_int8_act_ptrs, dispatch_dense_linear, dispatch_w8a8_int8_weight,
    int8_scratch_chunk_rows, launch_fp16_gemm as linear_f16_nt, sk_locks_for_m,
};
use crate::common::weights::DenseLinearWeight;
use crate::context::{TpSyncState, P2P_PER_TOK_MAX_TOKENS};
use sm75_aot_sys::SM75_ERR_UNSUPPORTED;
use sm75_core::config::PrefillArDType;
use sm75_core::{Result, Sm75Error};
use sm75_cuda::p2p::{PrefillCollectiveRoute, PREFILL_FP16_P2P_MIN_ELEMS};
use sm75_cuda::{CublasHandle, CudaStream, DeviceBuffer};
use sm75_loader::INT8_GROUP_SIZE;
use std::ffi::c_void;
use std::sync::OnceLock;

/// Optional Gate-2 A/B override (`SM75_BETA10_HC_FP16_HYBRID=1`, default `false`):
/// - Default (`false`): 2-stage zero-`d_xn` 256T double-buffered FP16+FP32 HMMA prefill
///   (`Stage 1(out_xn=NULL)` -> `Stage 2a(zero-d_xn 256T DB)` -> `Stage 2b(USE_XN_OPT=false)`),
///   eliminating `d_xn` write+read (`~11 GB` HBM / `~68 MiB` Arena).
/// - Override (`true`): Hybrid cuBLAS `w_down` (`Stage 1(out_xn=d_xn)` -> cuBLAS -> `Stage 2b(USE_XN_OPT=true)`).
#[inline(always)]
fn env_beta10_hc_fp16_hybrid() -> bool {
    static CACHED: OnceLock<bool> = OnceLock::new();
    *CACHED.get_or_init(|| {
        matches!(
            std::env::var("SM75_BETA10_HC_FP16_HYBRID")
                .ok()
                .as_deref()
                .map(str::trim)
                .map(str::to_ascii_lowercase)
                .as_deref(),
            Some("1" | "true" | "yes" | "on" | "enabled")
        )
    })
}

/// Unified raw-pointer view over an FP16 HyperConnection block (`FusedFp16` OR `Split` with
/// `DenseLinearWeight::Fp16` `w_down` & `w_up`), enabling the v0.2.2-beta9 zero-`d_xn` /
/// zero-`d_gate` 3-kernel FP16+FP32 HMMA prefill path without duplicating dispatch across weight
/// representations.
#[derive(Clone, Copy)]
struct HcFp16View {
    w_down_ptr: *const c_void,
    w_inj_ptr: *const c_void,
    w_up_ptr: *const c_void,
}

impl HcFp16View {
    #[inline]
    fn from_hc(hc: &HcBlockWeights) -> Option<Self> {
        match &hc.weights {
            HcWeightRepr::FusedFp16 { w_down_inj, w_up } => {
                let w_down_ptr = w_down_inj.as_ptr();
                let w_inj_ptr = if hc.has_inject {
                    // SAFETY: `w_down_inj` packs `[QWEN4_HC_LOWRANK + QWEN4_HC_COUNT, QWEN4_HC_HIDDEN]` FP16.
                    unsafe {
                        (w_down_ptr as *const u8)
                            .add(QWEN4_HC_LOWRANK * QWEN4_HC_HIDDEN * 2)
                            as *const c_void
                    }
                } else {
                    std::ptr::null()
                };
                Some(Self {
                    w_down_ptr,
                    w_inj_ptr,
                    w_up_ptr: w_up.as_ptr(),
                })
            }
            HcWeightRepr::Split {
                w_down,
                w_inj,
                w_up,
            } => match (w_down, w_up) {
                (DenseLinearWeight::Fp16(wd), DenseLinearWeight::Fp16(wu)) => {
                    let w_inj_ptr = if hc.has_inject {
                        w_inj.as_ref().map_or(std::ptr::null(), DeviceBuffer::as_ptr)
                    } else {
                        std::ptr::null()
                    };
                    Some(Self {
                        w_down_ptr: wd.as_ptr(),
                        w_inj_ptr,
                        w_up_ptr: wu.as_ptr(),
                    })
                }
                _ => None,
            },
        }
    }
}

/// Clean prefill/decode dispatch selector for [`Qwen4FullGpuRunner::run_hc_block_fused`].
#[derive(Clone, Copy, PartialEq, Eq)]
enum HcPrefillDispatch {
    Int8Imma,
    Fp16Fused,
    DecodeOrLegacy,
}

/// PR #21 Hunk 3: A fast rank must not enqueue a device-side peer wait while another rank
/// is still inside its first GDN output GEMM submission. Vote on host return, never on GPU
/// completion. Preserve the original error on the failing rank.
#[inline]
pub(super) fn agree_first_sp4_mixer(
    sync: &TpSyncState,
    rank: usize,
    local: Result<()>,
) -> Result<()> {
    let ready = sync.barrier_all_ok(rank as u32, local.is_ok());
    local?;
    if !ready {
        return Err(Sm75Error::Internal(
            "SP4 first mixer submission failed on a peer before reduce-scatter".into(),
        ));
    }
    Ok(())
}

impl Qwen4FullGpuRunner {
    /// True if Direct UVA P2P (`1 <= num_tokens <= MAX_DECODE_GRAPH_TOKENS` (64),
    /// `hidden_size == 2048`) can service this decode / C=4 speculative verify step inside
    /// CUDA Graphs (P1-03: per-token arena handles `<= 64` = `P2P_PER_TOK_MAX_TOKENS`,
    /// covering `C=4` MTP4=20 tok & DFlash2-7=32 tok directly!).
    #[inline]
    pub(super) fn can_use_p2p(&self, num_tokens: usize, hidden_size: usize) -> bool {
        if self.tp <= 1
            || num_tokens == 0
            || num_tokens > MAX_DECODE_GRAPH_TOKENS
            || hidden_size != QWEN4_HIDDEN_SIZE
        {
            return false;
        }
        if let Some(ref p2p) = self.p2p_buffers {
            p2p.peers_initialized && (num_tokens * hidden_size) <= p2p.max_elems
        } else {
            false
        }
    }


    /// Execute lossless FP16 TP AllReduce Sum on an explicit `target_stream` (`self.stream` or
    /// `self.stream_comm`) for Prefill (`!in_cuda_graph && elems >= 4096`), routing via:
    /// 1) `p2p_tp4_direct_rs_push4_fp16` (full-mesh P2P TP4),
    /// 2) `p2p_hier_pix_node_ar_fp16` (Dual-RC 2-level PIX+NODE), or
    /// 3) `NcclComm::all_reduce_f16` (lossless FP16 fallback).
    /// Strictly 100% lossless FP16 (no FP8/INT8 compression); Decode paths never call this.
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn tp_allreduce_fp16_prefill_on_stream(
        &self,
        in_ptr: *const c_void,
        out_ptr: *mut c_void,
        num_tokens: usize,
        hidden_size: usize,
        target_stream: &CudaStream,
    ) -> Result<()> {
        if num_tokens == 0 {
            return Ok(());
        }
        let elems = num_tokens * hidden_size;
        if self.tp <= 1 {
            if in_ptr != out_ptr as *const c_void {
                self.runtime
                    .memcpy_d2d_async(out_ptr, in_ptr, elems * 2, target_stream)?;
            }
            return Ok(());
        }

        if elems >= PREFILL_FP16_P2P_MIN_ELEMS {
            if let Some(ref c202_ar) = self.c202_prefill_ar {
                if self.tp == c202_ar.world_size() && elems <= c202_ar.cap_elems() {
                    return c202_ar.allreduce_fp16(self.rank, in_ptr, out_ptr, elems, target_stream);
                }
                if let Some(ref hp_ar) = self.host_pinned_ar {
                    if elems <= hp_ar.cap_elems() {
                        return hp_ar.allreduce_fp16(
                            self.rank,
                            in_ptr,
                            out_ptr,
                            elems,
                            target_stream,
                        );
                    }
                }
                if self.tp == c202_ar.world_size() {
                    return c202_ar.allreduce_fp16(self.rank, in_ptr, out_ptr, elems, target_stream);
                }
            }
            if let Some(ref hp_ar) = self.host_pinned_ar {
                return hp_ar.allreduce_fp16(self.rank, in_ptr, out_ptr, elems, target_stream);
            }
            if let Some(ref pp2p) = self.prefill_p2p {
                let mut off = 0usize;
                let mut all_ok = true;
                while off < elems {
                    let c_elems = (elems - off).min(pp2p.cap_elems);
                    let in_chunk = (in_ptr as *const u8).add(off * 2) as *const c_void;
                    let out_chunk = (out_ptr as *mut u8).add(off * 2) as *mut c_void;
                    let ar_buf_ptr = pp2p.ar_buf.raw_mut_ptr();
                    // Stage directly into UVA `pp2p.ar_buf` (`== peer_ptrs[rank]`) so the kernel
                    // skips internal publish/unpack copies (2 D2D copies total instead of 3).
                    if in_chunk != ar_buf_ptr as *const c_void {
                        self.runtime.memcpy_d2d_async(
                            ar_buf_ptr,
                            in_chunk,
                            c_elems * 2,
                            target_stream,
                        )?;
                    }
                    let status = match pp2p.route {
                        PrefillCollectiveRoute::Tp4DirectRsPush4 => {
                            self.aot.p2p_tp4_direct_rs_push4_fp16(
                                pp2p.peer_ptrs_host.as_ptr(),
                                ar_buf_ptr,
                                pp2p.ar_scratch.raw_mut_ptr(),
                                self.rank as i32,
                                self.tp as i32,
                                c_elems as i64,
                                target_stream.raw(),
                            )
                        }
                        PrefillCollectiveRoute::HierPixNodeAr { intra_group_size } => {
                            self.aot.p2p_hier_pix_node_ar_fp16(
                                pp2p.peer_ptrs_host.as_ptr(),
                                ar_buf_ptr,
                                pp2p.ar_scratch.raw_mut_ptr(),
                                self.rank as i32,
                                self.tp as i32,
                                intra_group_size as i32,
                                c_elems as i64,
                                target_stream.raw(),
                            )
                        }
                        _ => Err(Sm75Error::AotKernel {
                            status: SM75_ERR_UNSUPPORTED,
                            op: "prefill_p2p_ar",
                        }),
                    };
                    match status {
                        Ok(()) => {
                            if out_chunk != ar_buf_ptr {
                                self.runtime.memcpy_d2d_async(
                                    out_chunk,
                                    ar_buf_ptr as *const c_void,
                                    c_elems * 2,
                                    target_stream,
                                )?;
                            }
                            off += c_elems;
                        }
                        Err(Sm75Error::AotKernel {
                            status: SM75_ERR_UNSUPPORTED,
                            ..
                        }) if off == 0 => {
                            all_ok = false;
                            break;
                        }
                        Err(err) => return Err(err),
                    }
                }
                if all_ok {
                    return Ok(());
                }
            }
        }

        if self.runtime.has_nccl() {
            if let Some(ref comm_lock) = self.nccl_comm {
                let comm = comm_lock.lock().map_err(|_| {
                    Sm75Error::Internal(
                        "NcclComm mutex poisoned during prefill AllReduce".to_string(),
                    )
                })?;
                return comm.all_reduce_f16(in_ptr, out_ptr, elems, target_stream);
            }
        }
        self.tp_allreduce_fp16(in_ptr, out_ptr, num_tokens, hidden_size, false)
    }

    /// Prefill Transformer-layer AllReduce on `target_stream` honoring opt-in `PrefillArDType::Int8`
    /// (`PrecisionMode::Int8Speed`) via `PrefillAr2MbBackend::allreduce_slot_with_dtype`, while
    /// keeping default `Fp16Quality`, Layer-0 embedding AR, and Decode/CUDA Graph 100% lossless FP16.
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn tp_allreduce_prefill_transformer_on_stream(
        &self,
        in_ptr: *const c_void,
        out_ptr: *mut c_void,
        num_tokens: usize,
        hidden_size: usize,
        target_stream: &CudaStream,
    ) -> Result<()> {
        if num_tokens == 0 {
            return Ok(());
        }
        let elems = num_tokens * hidden_size;
        if self.tp <= 1 {
            if in_ptr != out_ptr as *const c_void {
                self.runtime
                    .memcpy_d2d_async(out_ptr, in_ptr, elems * 2, target_stream)?;
            }
            return Ok(());
        }
        if elems >= PREFILL_FP16_P2P_MIN_ELEMS {
            if let Some(ref c202_ar) = self.c202_prefill_ar {
                if self.tp == c202_ar.world_size() && elems <= c202_ar.cap_elems() {
                    return c202_ar.allreduce_slot_with_dtype(
                        self.rank,
                        in_ptr,
                        out_ptr,
                        elems,
                        0,
                        self.prefill_ar_dtype,
                        self.prefill_ar_oneway_d2h,
                        self.prefill_ar_force_fp16,
                        target_stream,
                    );
                }
                if self.host_pinned_ar.is_none() && self.tp == c202_ar.world_size() {
                    return c202_ar.allreduce_slot_with_dtype(
                        self.rank,
                        in_ptr,
                        out_ptr,
                        elems,
                        0,
                        self.prefill_ar_dtype,
                        self.prefill_ar_oneway_d2h,
                        self.prefill_ar_force_fp16,
                        target_stream,
                    );
                }
            }
        }
        self.tp_allreduce_fp16_prefill_on_stream(
            in_ptr,
            out_ptr,
            num_tokens,
            hidden_size,
            target_stream,
        )
    }

    /// Transformer-layer TP AllReduce Sum (`FP16 [num_tokens, hidden_size]`):
    /// routes Prefill (`!in_cuda_graph && !p2p_per_tok_ok && elems >= 4096`) through
    /// [`Self::tp_allreduce_prefill_transformer_on_stream`] (opt-in INT8 wire under `Int8Speed`,
    /// 100% lossless FP16 under default `Fp16Quality`), and keeps Decode / CUDA Graph 100% isolated
    /// on lossless [`Self::tp_allreduce_fp16`].
    pub(super) unsafe fn tp_allreduce_transformer_fp16(
        &self,
        in_ptr: *const c_void,
        out_ptr: *mut c_void,
        num_tokens: usize,
        hidden_size: usize,
        in_cuda_graph: bool,
    ) -> Result<()> {
        if num_tokens == 0 {
            return Ok(());
        }
        let elems = num_tokens * hidden_size;
        if self.tp <= 1 {
            if in_ptr != out_ptr as *const c_void {
                self.runtime
                    .memcpy_d2d_async(out_ptr, in_ptr, elems * 2, &self.stream)?;
            }
            return Ok(());
        }
        let p2p_per_tok_ok = self.can_use_p2p(num_tokens, hidden_size);
        if !in_cuda_graph
            && !p2p_per_tok_ok
            && elems >= PREFILL_FP16_P2P_MIN_ELEMS
            && (self.c202_prefill_ar.is_some()
                || self.host_pinned_ar.is_some()
                || self.prefill_p2p.is_some())
        {
            return self.tp_allreduce_prefill_transformer_on_stream(
                in_ptr,
                out_ptr,
                num_tokens,
                hidden_size,
                &self.stream,
            );
        }
        self.tp_allreduce_fp16(in_ptr, out_ptr, num_tokens, hidden_size, in_cuda_graph)
    }

    /// 2-Stream Half-Pipelined Prefill AllReduce + HyperConnection Overlap
    /// (Contract C-002 P0-1): overlaps Half-1 Prefill AllReduce on `self.stream_comm`
    /// with Half-0 HyperConnection compute on `self.stream`, strictly isolated to Prefill
    /// (`!in_cuda_graph && has_prefill && total_tokens >= 64`).
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn run_hc_block_prefill_overlapped(
        &mut self,
        cublas: &CublasHandle,
        hc_idx: HcTarget,
        hc_streams: *mut c_void,
        pending_unreduced: *const c_void,
        inj_logits: *mut c_void,
        out_block_in: *mut c_void,
        d_block_out_scratch: *mut c_void,
        total_tokens: usize,
    ) -> Result<()> {
        let t0 = ((total_tokens / 2) / 16) * 16;
        let t1 = total_tokens.saturating_sub(t0);
        if t0 < 32 || t1 < 32 {
            self.tp_allreduce_prefill_transformer_on_stream(
                pending_unreduced,
                d_block_out_scratch,
                total_tokens,
                QWEN4_HIDDEN_SIZE,
                &self.stream,
            )?;
            return self.run_hc_block_fused(
                cublas,
                hc_idx,
                hc_streams,
                None,
                Some(d_block_out_scratch as *const c_void),
                inj_logits,
                out_block_in,
                d_block_out_scratch,
                total_tokens,
                false,
            );
        }

        let pend_1 =
            (pending_unreduced as *const u8).add(t0 * QWEN4_HIDDEN_SIZE * 2) as *const c_void;
        let out_1 =
            (d_block_out_scratch as *mut u8).add(t0 * QWEN4_HIDDEN_SIZE * 2) as *mut c_void;
        let hc_1 = (hc_streams as *mut u8).add(t0 * QWEN4_HC_HIDDEN * 2) as *mut c_void;
        let inj_1 = (inj_logits as *mut u8).add(t0 * QWEN4_HC_COUNT * 2) as *mut c_void;
        let bin_1 = (out_block_in as *mut u8).add(t0 * QWEN4_HIDDEN_SIZE * 2) as *mut c_void;

        // 1. Fence `stream_comm` on producer completion on `self.stream`.
        self.comm_start_ev.record(&self.stream)?;
        self.stream_comm.wait_event(&self.comm_start_ev)?;

        // 2. Queue Half-0 AR -> `comm_half0_ev` -> Half-1 AR -> `comm_done_ev` on `stream_comm`.
        self.tp_allreduce_prefill_transformer_on_stream(
            pending_unreduced,
            d_block_out_scratch,
            t0,
            QWEN4_HIDDEN_SIZE,
            &self.stream_comm,
        )?;
        self.comm_half0_ev.record(&self.stream_comm)?;
        self.tp_allreduce_prefill_transformer_on_stream(
            pend_1,
            out_1,
            t1,
            QWEN4_HIDDEN_SIZE,
            &self.stream_comm,
        )?;
        self.comm_done_ev.record(&self.stream_comm)?;

        // 3. Run Half-0 HC on `self.stream` concurrently with Half-1 AR on `stream_comm`!
        self.stream.wait_event(&self.comm_half0_ev)?;
        self.run_hc_block_fused(
            cublas,
            hc_idx,
            hc_streams,
            None,
            Some(d_block_out_scratch as *const c_void),
            inj_logits,
            out_block_in,
            d_block_out_scratch,
            t0,
            false,
        )?;

        // 4. Wait for Half-1 AR completion and run Half-1 HC on `self.stream`.
        self.stream.wait_event(&self.comm_done_ev)?;
        self.run_hc_block_fused(
            cublas,
            hc_idx,
            hc_1,
            None,
            Some(out_1 as *const c_void),
            inj_1,
            bin_1,
            out_1,
            t1,
            false,
        )
    }

    /// Execute TP AllReduce Sum (`FP16 [num_tokens, hidden_size]`):
    /// - `tp <= 1`: zero-overhead D2D copy if `in_ptr != out_ptr`.
    /// - Decode (`in_cuda_graph` or `T <= MAX_DECODE_GRAPH_TOKENS`): 100% isolated Direct UVA P2P.
    /// - Prefill (`!in_cuda_graph && elems >= 4096`): lossless FP16 `p2p_tp4_direct_rs_push4_fp16`
    ///   / `p2p_hier_pix_node_ar_fp16` (via `SM75_ENABLE_P2P_DMA=auto|1`) or `NcclComm::all_reduce_f16`.
    pub(super) unsafe fn tp_allreduce_fp16(
        &self,
        in_ptr: *const c_void,
        out_ptr: *mut c_void,
        num_tokens: usize,
        hidden_size: usize,
        in_cuda_graph: bool,
    ) -> Result<()> {
        if num_tokens == 0 {
            return Ok(());
        }
        let elems = num_tokens * hidden_size;
        if self.tp <= 1 {
            if in_ptr != out_ptr as *const c_void {
                self.runtime
                    .memcpy_d2d_async(out_ptr, in_ptr, elems * 2, &self.stream)?;
            }
            return Ok(());
        }

        // Prefill lossless FP16 HostPinnedPipe / Direct / Hier P2P AllReduce
        // (`!in_cuda_graph && !p2p_per_tok_ok && elems >= 4096`): strictly isolated from Decode!
        let p2p_per_tok_ok = self.can_use_p2p(num_tokens, hidden_size);
        if !in_cuda_graph
            && !p2p_per_tok_ok
            && elems >= PREFILL_FP16_P2P_MIN_ELEMS
            && (self.c202_prefill_ar.is_some()
                || self.host_pinned_ar.is_some()
                || self.prefill_p2p.is_some())
        {
            return self.tp_allreduce_fp16_prefill_on_stream(
                in_ptr,
                out_ptr,
                num_tokens,
                hidden_size,
                &self.stream,
            );
        }

        // R1A-6A: Keep Direct UVA P2P strictly for per-token multi-CTA decode (`T <= 64, H == 2048`);
        // route `T > 64` outside CUDA Graph directly to ONE single-shot `NcclComm::all_reduce_f16`!
        if !p2p_per_tok_ok && !in_cuda_graph && self.runtime.has_nccl() {
            if let Some(ref comm_lock) = self.nccl_comm {
                let comm = comm_lock.lock().map_err(|_| {
                    Sm75Error::Internal(
                        "NcclComm mutex poisoned during prefill AllReduce".to_string(),
                    )
                })?;
                return comm.all_reduce_f16(in_ptr, out_ptr, elems, &self.stream);
            }
        }

        if let Some(ref p2p) = self.p2p_buffers {
            if p2p.peers_initialized && p2p.max_elems >= hidden_size {
                if elems <= p2p.max_elems {
                    let args = p2p.build_args(
                        in_ptr,
                        std::ptr::null_mut(),
                        std::ptr::null(),
                        out_ptr,
                        num_tokens as i64,
                        hidden_size as i32,
                        QWEN4_RMS_EPS,
                    );
                    if elems <= 32_768 && (elems % 8) == 0 {
                        match self.aot.p2p_allreduce_hc_combine_norm_fp16(
                            &args,
                            std::ptr::null(),
                            std::ptr::null(),
                            std::ptr::null(),
                            std::ptr::null_mut(),
                            std::ptr::null_mut(),
                            0,
                            self.stream.raw(),
                        ) {
                            Ok(()) => return Ok(()),
                            Err(Sm75Error::AotKernel {
                                status: SM75_ERR_UNSUPPORTED,
                                ..
                            }) => {}
                            Err(err) => return Err(err),
                        }
                    }
                    return self
                        .aot
                        .p2p_allreduce_fp16_residual_rmsnorm(&args, self.stream.raw());
                }

                // Balanced chunking fallback when NCCL is unavailable or inside a CUDA Graph.
                let max_chunk_toks = (p2p.max_elems / hidden_size).max(1);
                let num_chunks = num_tokens.div_ceil(max_chunk_toks);
                let base_toks = num_tokens / num_chunks;
                let rem_toks = num_tokens % num_chunks;
                let mut offset = 0usize;
                for c in 0..num_chunks {
                    let ct = base_toks + usize::from(c < rem_toks);
                    let byte_off = offset * hidden_size * 2;
                    let args = p2p.build_args(
                        (in_ptr as *const u8).add(byte_off) as *const c_void,
                        std::ptr::null_mut(),
                        std::ptr::null(),
                        (out_ptr as *mut u8).add(byte_off) as *mut c_void,
                        ct as i64,
                        hidden_size as i32,
                        QWEN4_RMS_EPS,
                    );
                    self.aot
                        .p2p_allreduce_fp16_residual_rmsnorm(&args, self.stream.raw())?;
                    offset += ct;
                }
                return Ok(());
            }
        }

        Err(Sm75Error::Cuda {
            code: -1,
            msg: format!(
                "TP={} AllReduce requires initialized P2P peers or NcclComm",
                self.tp
            ),
        })
    }

    /// Prefill HC-SP ReduceScatter Sum (`FP16 [tp * shard_elems] -> [shard_elems]`):
    /// Contract C-106 priority:
    /// 1) BAR1-canary-verified lossless `p2p_push_reducescatter4_fp16` (PCIe-Switch full-mesh TP4),
    /// 2) Coarse-shard lossless `HostPinnedAllReduceState::reduce_scatter_coarse_fp16` (1 barrier + 1 H2D),
    /// 3) Copy-Engine DMA Hierarchical PIX+NODE RS + lossless `NcclComm::reduce_scatter_f16`
    ///    (delegated to `common::comm::tp_reduce_scatter_fp16`).
    pub(super) unsafe fn hc_sp_reduce_scatter_f16(
        &self,
        send_ptr: *const c_void,
        recv_ptr: *mut c_void,
        shard_elems: usize,
    ) -> Result<()> {
        if shard_elems == 0 {
            return Ok(());
        }
        let total_elems = shard_elems * self.tp;
        if let Some(ref p2p) = self.prefill_p2p {
            if p2p.can_push_sp4(&self.aot, self.tp, shard_elems) {
                return p2p.p2p_push_reducescatter4_fp16(
                    &self.aot,
                    self.rank,
                    self.tp,
                    send_ptr,
                    recv_ptr,
                    shard_elems,
                    &self.stream,
                );
            }
        }
        if let Some(ref hp_ar) = self.host_pinned_ar {
            if total_elems >= PREFILL_FP16_P2P_MIN_ELEMS && total_elems <= hp_ar.cap_elems() {
                return hp_ar.reduce_scatter_coarse_fp16(
                    self.rank,
                    send_ptr,
                    recv_ptr,
                    shard_elems,
                    &self.stream,
                );
            }
        }
        let dma_p2p = if self.p2p_dma_mode.is_enabled_or_auto() {
            self.p2p_buffers.as_ref()
        } else {
            None
        };
        tp_reduce_scatter_fp16(
            &self.runtime,
            &self.aot,
            &self.stream,
            self.rank,
            self.tp,
            send_ptr,
            recv_ptr,
            shard_elems,
            dma_p2p,
            self.nccl_comm.as_ref(),
        )
    }

    /// Prefill HC-SP AllGather (`FP16 [shard_elems] -> [tp * shard_elems]`):
    /// Delegates to FIFO-serialized [`crate::common::comm::tp_allgather_fp16_serialized`]
    /// (BAR1-canary push SP4 -> `HostPinnedAllReduceState` serialized AG -> P2P-DMA -> NCCL).
    pub(super) unsafe fn hc_sp_all_gather_f16(
        &self,
        send_ptr: *const c_void,
        recv_ptr: *mut c_void,
        shard_elems: usize,
    ) -> Result<()> {
        tp_allgather_fp16_serialized(
            &self.runtime,
            &self.aot,
            &self.stream,
            self.rank,
            self.tp,
            send_ptr,
            recv_ptr,
            shard_elems,
            self.p2p_dma_mode.is_enabled_or_auto(),
            self.prefill_p2p.as_ref(),
            self.host_pinned_ar.as_ref(),
            self.p2p_buffers.as_ref(),
            self.nccl_comm.as_ref(),
        )
    }

    /// Transformer-layer Prefill HC-SP ReduceScatter Sum (`FP16 [tp * shard_elems] -> [shard_elems]`):
    /// routes BAR1 SP4 Push through `p2p_push_reducescatter4_int8_g128` when `prefill_ar_dtype == Int8`
    /// and `!prefill_ar_force_fp16` (default `Fp16Quality` & Layer-0 embed RS stay strictly FP16!).
    pub(super) unsafe fn hc_sp_reduce_scatter_transformer_f16(
        &self,
        send_ptr: *const c_void,
        recv_ptr: *mut c_void,
        shard_elems: usize,
    ) -> Result<()> {
        if shard_elems == 0 {
            return Ok(());
        }
        if self.prefill_ar_dtype == PrefillArDType::Int8 && !self.prefill_ar_force_fp16 {
            if let Some(ref p2p) = self.prefill_p2p {
                if p2p.can_push_sp4_int8_g128(&self.aot, self.tp, shard_elems) {
                    return p2p.p2p_push_reducescatter4_int8_g128(
                        &self.aot,
                        self.rank,
                        self.tp,
                        send_ptr,
                        recv_ptr,
                        shard_elems,
                        &self.stream,
                    );
                }
            }
        }
        self.hc_sp_reduce_scatter_f16(send_ptr, recv_ptr, shard_elems)
    }

    /// Transformer-layer Prefill HC-SP AllGather (`FP16 [shard_elems] -> [tp * shard_elems]`):
    /// routes BAR1 SP4 Push through `p2p_push_allgather4_int8_g128` when `prefill_ar_dtype == Int8`
    /// and `!prefill_ar_force_fp16` (default `Fp16Quality` stays strictly lossless FP16!).
    pub(super) unsafe fn hc_sp_all_gather_transformer_f16(
        &self,
        send_ptr: *const c_void,
        recv_ptr: *mut c_void,
        shard_elems: usize,
    ) -> Result<()> {
        if shard_elems == 0 {
            return Ok(());
        }
        if self.prefill_ar_dtype == PrefillArDType::Int8 && !self.prefill_ar_force_fp16 {
            if let Some(ref p2p) = self.prefill_p2p {
                if p2p.can_push_sp4_int8_g128(&self.aot, self.tp, shard_elems) {
                    return p2p.p2p_push_allgather4_int8_g128(
                        &self.aot,
                        self.rank,
                        self.tp,
                        send_ptr,
                        recv_ptr,
                        shard_elems,
                        &self.stream,
                    );
                }
            }
        }
        self.hc_sp_all_gather_f16(send_ptr, recv_ptr, shard_elems)
    }

    /// Execute one HyperConnection block with optional fused single-CTA P2P AllReduce + HC Combine Norm.
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn run_hc_block_fused(
        &mut self,
        cublas: &CublasHandle,
        hc_idx: HcTarget,
        hc_streams: *mut c_void,
        pending_unreduced: Option<*const c_void>,
        pending_reduced: Option<*const c_void>,
        inj_logits: *mut c_void,
        out_block_in: *mut c_void,
        d_block_out_scratch: *mut c_void,
        num_tokens: usize,
        in_cuda_graph: bool,
    ) -> Result<()> {
        let (
            hc_norm_ptr,
            has_inject,
            hc_is_split_int8,
            hc_is_split_w8a8,
            hc_w_up_is_humming,
            fp16_view,
        ) = {
            let hc = match hc_idx {
                HcTarget::Attn(l) => &self.layers[l].attn_hc,
                HcTarget::Mlp(l) => &self.layers[l].mlp_hc,
                HcTarget::Final => &self.final_hc_mixer,
            };
            let (is_i8, is_w8a8, wu_hum) = match &hc.weights {
                HcWeightRepr::Split { w_down, w_up, .. } => (
                    w_down.is_int8() && w_up.is_int8(),
                    w_down.is_w8a8() && w_up.is_w8a8(),
                    w_up.as_int8_flat().is_some_and(|w| w.bs_is_humming_layout),
                ),
                HcWeightRepr::FusedFp16 { .. } => (false, false, false),
            };
            (
                hc.hc_norm.as_ptr(),
                hc.has_inject,
                is_i8,
                is_w8a8,
                wu_hum,
                HcFp16View::from_hc(hc),
            )
        };
        let out_next_inj = if has_inject { Some(inj_logits) } else { None };
        let use_fused_decode_w8a16 = num_tokens <= 8
            && !self.decode_w8a8
            && hc_is_split_int8
            && self.has_hc_fused_int8
            && num_tokens <= QWEN4_HC_DECODE_PARTIAL_MAX_M;

        let prof_on = !in_cuda_graph && self.profiler.is_some();
        let mark = self.arena.checkpoint();

        // Unified HC Prefill dispatch table (Decode `M <= 8` & CUDA Graph remain 100% untouched):
        //   1. `Int8Imma`: W8A8 Humming INT8 2-stage (`hc_prefill_imma_sm75.cu`).
        //   2. `Fp16Fused`: v0.2.2-beta9 3-kernel zero-`d_xn` / zero-`d_gate` FP16+FP32 HMMA
        //      (`hc_prefill_fp16_sm75.cu`, matching both `FusedFp16` and `Split` FP16).
        //   3. `DecodeOrLegacy`: existing decode/graph path or legacy `d_xn` fallback.
        let dispatch = if !in_cuda_graph && num_tokens > 8 {
            if hc_is_split_w8a8
                && hc_w_up_is_humming
                && self.has_hc_fused_int8
                && self.aot.has_hc_prefill_imma()
                && env_prefill_hc_imma_enabled()
            {
                HcPrefillDispatch::Int8Imma
            } else if self.beta9_hc_fp16_fused
                && self.aot.has_hc_prefill_fp16()
                && fp16_view.is_some()
            {
                HcPrefillDispatch::Fp16Fused
            } else {
                HcPrefillDispatch::DecodeOrLegacy
            }
        } else {
            HcPrefillDispatch::DecodeOrLegacy
        };

        if dispatch == HcPrefillDispatch::Int8Imma {
            let imma_need = num_tokens
                * (QWEN4_HC_HIDDEN + 256 + QWEN4_HC_COUNT * 4 + QWEN4_HC_LOWRANK * 3 + 128)
                + 4 * 1024 * 1024;
            if self.arena.remaining_bytes() >= imma_need {
                let stage1_block_out_ptr: *const c_void = if let Some(local_ptr) = pending_unreduced
                {
                    if self.tp > 1 {
                        let t_ar =
                            prof_begin_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on)?;
                        self.tp_allreduce_transformer_fp16(
                            local_ptr,
                            d_block_out_scratch,
                            num_tokens,
                            QWEN4_HIDDEN_SIZE,
                            in_cuda_graph,
                        )?;
                        prof_end_opt(
                            &mut self.profiler,
                            &self.runtime,
                            &self.stream,
                            prof_on,
                            t_ar,
                            PROF_COMM_AR,
                        )?;
                        d_block_out_scratch as *const c_void
                    } else {
                        local_ptr
                    }
                } else {
                    pending_reduced.unwrap_or(std::ptr::null())
                };

                let d_s1_q = self.arena.alloc((num_tokens * QWEN4_HC_HIDDEN).max(16))?;
                let d_s1_s = self
                    .arena
                    .alloc_typed::<f32>((num_tokens * (QWEN4_HC_HIDDEN / INT8_GROUP_SIZE)).max(4))?;
                let d_rrms = self
                    .arena
                    .alloc_typed::<f32>((num_tokens * QWEN4_HC_COUNT).max(4))?;
                let d_down_q = self.arena.alloc((num_tokens * QWEN4_HC_LOWRANK).max(16))?;
                let d_down_s = self
                    .arena
                    .alloc_typed::<f32>((num_tokens * (QWEN4_HC_LOWRANK / INT8_GROUP_SIZE)).max(4))?;
                let humming_locks = self.humming_locks.raw_mut_ptr() as *mut i32;
                let use_fused_stage2a = self.aot.has_hc_stage2a_down_imma_silu_sm75();

                let (wd_q_ptr, wd_s_ptr, wd_bs_humming, wu_q_ptr, wu_s_ptr, w_inj_ptr, has_split) = {
                    let hc = match hc_idx {
                        HcTarget::Attn(l) => &self.layers[l].attn_hc,
                        HcTarget::Mlp(l) => &self.layers[l].mlp_hc,
                        HcTarget::Final => &self.final_hc_mixer,
                    };
                    if let HcWeightRepr::Split {
                        w_down,
                        w_inj,
                        w_up,
                    } = &hc.weights
                    {
                        let wd = w_down.as_int8_flat().unwrap();
                        let wu = w_up.as_int8_flat().unwrap();
                        let w_inj_p = if has_inject {
                            w_inj.as_ref().map_or(std::ptr::null(), DeviceBuffer::as_ptr)
                        } else {
                            std::ptr::null()
                        };
                        (
                            wd.qweight_flat.as_ptr() as *const i8,
                            wd.w_scale.as_ptr() as *const f32,
                            wd.bs_is_humming_layout,
                            wu.qweight_flat.as_ptr() as *const i8,
                            wu.w_scale.as_ptr() as *const f32,
                            w_inj_p,
                            true,
                        )
                    } else {
                        (
                            std::ptr::null(),
                            std::ptr::null(),
                            false,
                            std::ptr::null(),
                            std::ptr::null(),
                            std::ptr::null(),
                            false,
                        )
                    }
                };

                let t_hc_imma =
                    prof_begin_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on)?;
                let imma_res = if has_split {
                    match self.aot.hc_stage1_norm_int8_inj_sm75(
                        hc_streams,
                        stage1_block_out_ptr,
                        hc_norm_ptr,
                        w_inj_ptr,
                        d_s1_q.as_mut_ptr() as *mut i8,
                        d_s1_s.as_mut_ptr() as *mut f32,
                        d_rrms.as_mut_ptr() as *mut f32,
                        inj_logits,
                        num_tokens as i32,
                        QWEN4_HIDDEN_SIZE as i32,
                        QWEN4_RMS_EPS,
                        self.stream.raw(),
                    ) {
                        Ok(()) => {
                            let mut stage2a_done = false;
                            if use_fused_stage2a {
                                match self.aot.hc_stage2a_down_imma_silu_sm75(
                                    d_s1_q.as_ptr() as *const i8,
                                    d_s1_s.as_ptr() as *const f32,
                                    wd_q_ptr,
                                    wd_s_ptr,
                                    d_down_q.as_mut_ptr() as *mut i8,
                                    d_down_s.as_mut_ptr() as *mut f32,
                                    num_tokens as i32,
                                    QWEN4_HC_LOWRANK as i32,
                                    QWEN4_HC_HIDDEN as i32,
                                    QWEN4_HC_COUNT as i32,
                                    i32::from(wd_bs_humming),
                                    self.stream.raw(),
                                ) {
                                    Ok(()) => stage2a_done = true,
                                    Err(Sm75Error::AotKernel {
                                        status: SM75_ERR_UNSUPPORTED,
                                        ..
                                    }) => {}
                                    Err(err) => return Err(err),
                                }
                            }
                            if !stage2a_done {
                                let d_down = self
                                    .arena
                                    .alloc((num_tokens * QWEN4_HC_LOWRANK * 2).max(16))?;
                                let hc = match hc_idx {
                                    HcTarget::Attn(l) => &self.layers[l].attn_hc,
                                    HcTarget::Mlp(l) => &self.layers[l].mlp_hc,
                                    HcTarget::Final => &self.final_hc_mixer,
                                };
                                let HcWeightRepr::Split { w_down, .. } = &hc.weights else {
                                    unreachable!("has_split verified HcWeightRepr::Split");
                                };
                                let wd = w_down.as_int8_flat().unwrap();
                                dispatch_w8a8_int8_weight(
                                    &self.aot,
                                    &self.stream,
                                    self.num_sms,
                                    sk_locks_for_m(humming_locks, num_tokens),
                                    num_tokens,
                                    QWEN4_HC_LOWRANK,
                                    QWEN4_HC_HIDDEN,
                                    d_s1_q.as_ptr() as *const i8,
                                    d_s1_s.as_ptr() as *const f32,
                                    wd,
                                    d_down.as_mut_ptr(),
                                )?;
                                self.aot.hc_silu_div_to_int8_g128(
                                    d_down.as_ptr(),
                                    d_down_q.as_mut_ptr() as *mut i8,
                                    d_down_s.as_mut_ptr() as *mut f32,
                                    num_tokens as i32,
                                    QWEN4_HC_LOWRANK as i32,
                                    QWEN4_HC_COUNT as i32,
                                    self.stream.raw(),
                                )?;
                            }
                            self.aot.hc_stage2_up_imma_gate_mix_sm75(
                                d_down_q.as_ptr() as *const i8,
                                d_down_s.as_ptr() as *const f32,
                                wu_q_ptr,
                                wu_s_ptr,
                                hc_streams as *const c_void,
                                d_rrms.as_ptr() as *const f32,
                                hc_norm_ptr,
                                std::ptr::null(),
                                out_block_in,
                                num_tokens as i32,
                                QWEN4_HIDDEN_SIZE as i32,
                                QWEN4_HC_LOWRANK as i32,
                                self.stream.raw(),
                            )?;
                            Ok(true)
                        }
                        Err(Sm75Error::AotKernel {
                            status: SM75_ERR_UNSUPPORTED,
                            ..
                        }) => Ok(false),
                        Err(err) => Err(err),
                    }
                } else {
                    Ok(false)
                };
                if imma_res? {
                    prof_end_opt(
                        &mut self.profiler,
                        &self.runtime,
                        &self.stream,
                        prof_on,
                        t_hc_imma,
                        PROF_HC,
                    )?;
                    self.arena.restore(mark);
                    return Ok(());
                }
                self.arena.restore(mark);
            }
        } else if dispatch == HcPrefillDispatch::Fp16Fused {
            let view = fp16_view.expect("Fp16Fused dispatch requires HcFp16View");
            let d_xn_bytes = num_tokens * QWEN4_HC_HIDDEN * 2;
            let down_bytes = (num_tokens * QWEN4_HC_LOWRANK * 2).max(16);
            // v0.2.2-beta10 (P0-2): Default directly to the 2-stage zero-`d_xn` 256T double-buffered
            // FP16+FP32 HMMA path (`Stage 1(out_xn=NULL)` -> `Stage 2a(zero-d_xn 256T DB BM=64)` ->
            // `Stage 2b(USE_XN_OPT=false, 256T DB BM=64x64x64 + 16B LDG.128 epilogue)`), saving
            // `~11 GB` HBM (`d_xn` write+read) and `~68 MiB` Arena.
            // Opt-in `SM75_BETA10_HC_FP16_HYBRID=1` retains the Hybrid cuBLAS `w_down` path strictly
            // for Gate-2 A/B silicon comparison.
            let use_hybrid_cublas_down = env_beta10_hc_fp16_hybrid()
                && num_tokens >= 64
                && self.arena.remaining_bytes() >= d_xn_bytes + down_bytes + 16 * 1024 * 1024;
            let split_k: i32 = if num_tokens <= 512 { 4 } else { 1 };
            let rrms_bytes = (num_tokens * QWEN4_HC_COUNT * 4).max(16);
            let ws_bytes = if !use_hybrid_cublas_down && split_k == 4 {
                (4 * num_tokens * QWEN4_HC_LOWRANK * 4).max(16)
            } else {
                0
            };
            let fp16_need = if use_hybrid_cublas_down {
                d_xn_bytes + down_bytes + 4096
            } else {
                rrms_bytes + down_bytes + ws_bytes + 4096
            };
            if self.arena.remaining_bytes() >= fp16_need {
                let stage1_block_out_ptr: *const c_void =
                    if let Some(local_ptr) = pending_unreduced {
                        if self.tp > 1 {
                            let t_ar = prof_begin_opt(
                                &mut self.profiler,
                                &self.runtime,
                                &self.stream,
                                prof_on,
                            )?;
                            self.tp_allreduce_transformer_fp16(
                                local_ptr,
                                d_block_out_scratch,
                                num_tokens,
                                QWEN4_HIDDEN_SIZE,
                                in_cuda_graph,
                            )?;
                            prof_end_opt(
                                &mut self.profiler,
                                &self.runtime,
                                &self.stream,
                                prof_on,
                                t_ar,
                                PROF_COMM_AR,
                            )?;
                            d_block_out_scratch as *const c_void
                        } else {
                            local_ptr
                        }
                    } else {
                        pending_reduced.unwrap_or(std::ptr::null())
                    };

                let prev_inj_ptr = if stage1_block_out_ptr.is_null() {
                    std::ptr::null()
                } else {
                    inj_logits as *const c_void
                };
                let out_inj_ptr = out_next_inj.unwrap_or(std::ptr::null_mut());
                let w_inj_arg = if out_inj_ptr.is_null() {
                    std::ptr::null()
                } else {
                    view.w_inj_ptr
                };

                let t_hc_fp16 =
                    prof_begin_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on)?;
                let fp16_res = if use_hybrid_cublas_down {
                    let d_xn = self.arena.alloc(d_xn_bytes)?;
                    let d_down = self.arena.alloc(down_bytes)?;
                    match self.aot.hc_stage1_combine_norm_inj_fp16(
                        hc_streams,
                        stage1_block_out_ptr,
                        prev_inj_ptr,
                        hc_norm_ptr,
                        w_inj_arg,
                        std::ptr::null_mut(),
                        out_inj_ptr,
                        d_xn.as_mut_ptr(),
                        num_tokens as i32,
                        QWEN4_HIDDEN_SIZE as i32,
                        QWEN4_RMS_EPS,
                        self.stream.raw(),
                    ) {
                        Ok(()) => {
                            linear_f16_nt(
                                cublas,
                                &self.aot,
                                &self.stream,
                                num_tokens,
                                QWEN4_HC_LOWRANK,
                                QWEN4_HC_HIDDEN,
                                d_xn.as_ptr(),
                                view.w_down_ptr,
                                d_down.as_mut_ptr(),
                            )?;
                            self.aot.hc_stage2_up_hmma_gate_mix_fp16(
                                d_down.as_ptr(),
                                view.w_up_ptr,
                                std::ptr::null(),
                                std::ptr::null(),
                                std::ptr::null(),
                                d_xn.as_ptr(),
                                out_block_in,
                                num_tokens as i32,
                                QWEN4_HIDDEN_SIZE as i32,
                                QWEN4_HC_LOWRANK as i32,
                                self.stream.raw(),
                            )?;
                            Ok(true)
                        }
                        Err(Sm75Error::AotKernel {
                            status: SM75_ERR_UNSUPPORTED,
                            ..
                        }) => Ok(false),
                        Err(err) => Err(err),
                    }
                } else {
                    let d_rrms = self
                        .arena
                        .alloc_typed::<f32>((num_tokens * QWEN4_HC_COUNT).max(4))?;
                    let d_down = self.arena.alloc(down_bytes)?;
                    let ws_ptr = if split_k == 4 {
                        self.arena
                            .alloc_typed::<f32>((4 * num_tokens * QWEN4_HC_LOWRANK).max(4))?
                            .as_mut_ptr()
                    } else {
                        std::ptr::null_mut()
                    };
                    match self.aot.hc_stage1_combine_norm_inj_fp16(
                        hc_streams,
                        stage1_block_out_ptr,
                        prev_inj_ptr,
                        hc_norm_ptr,
                        w_inj_arg,
                        d_rrms.as_mut_ptr(),
                        out_inj_ptr,
                        std::ptr::null_mut(),
                        num_tokens as i32,
                        QWEN4_HIDDEN_SIZE as i32,
                        QWEN4_RMS_EPS,
                        self.stream.raw(),
                    ) {
                        Ok(()) => {
                            self.aot.hc_stage2a_down_hmma_fp16(
                                hc_streams as *const c_void,
                                d_rrms.as_ptr(),
                                hc_norm_ptr,
                                view.w_down_ptr,
                                d_down.as_mut_ptr(),
                                ws_ptr,
                                num_tokens as i32,
                                QWEN4_HIDDEN_SIZE as i32,
                                QWEN4_HC_LOWRANK as i32,
                                split_k,
                                self.stream.raw(),
                            )?;
                            self.aot.hc_stage2_up_hmma_gate_mix_fp16(
                                d_down.as_ptr(),
                                view.w_up_ptr,
                                hc_streams as *const c_void,
                                d_rrms.as_ptr(),
                                hc_norm_ptr,
                                std::ptr::null(),
                                out_block_in,
                                num_tokens as i32,
                                QWEN4_HIDDEN_SIZE as i32,
                                QWEN4_HC_LOWRANK as i32,
                                self.stream.raw(),
                            )?;
                            Ok(true)
                        }
                        Err(Sm75Error::AotKernel {
                            status: SM75_ERR_UNSUPPORTED,
                            ..
                        }) => Ok(false),
                        Err(err) => Err(err),
                    }
                };
                if fp16_res? {
                    prof_end_opt(
                        &mut self.profiler,
                        &self.runtime,
                        &self.stream,
                        prof_on,
                        t_hc_fp16,
                        PROF_HC,
                    )?;
                    self.arena.restore(mark);
                    return Ok(());
                }
                self.arena.restore(mark);
            }
        }

        let d_xn = self.arena.alloc(num_tokens * QWEN4_HC_HIDDEN * 2)?;

        // Prefill `M = 2560` (`2560 * 8192 = 20 MiB > 10 MiB` static `int8_act_scratch`):
        // spill Stage-1 INT8 `(q, s)` cleanly into temporary `self.arena` (0 B resident VRAM,
        // strictly `!in_cuda_graph`) so `hc_combine_norm_to_int8_g128` + single-launch `w_down`
        // avoid re-reading `40 MiB` `d_xn` + 2x chunked `quantize_dynamic` per HC block!
        let stage1_elems = num_tokens * QWEN4_HC_HIDDEN;
        let stage1_want_int8 = num_tokens > 8 && hc_is_split_w8a8 && self.has_hc_fused_int8;
        let stage1_q_bytes = stage1_elems;
        let stage1_s_elems = num_tokens * (QWEN4_HC_HIDDEN / INT8_GROUP_SIZE);
        let stage1_s_bytes = stage1_s_elems * 4;
        let stage2_needed_bytes =
            num_tokens * (QWEN4_HC_HIDDEN + QWEN4_HC_LOWRANK) * 2 + 16 * 1024 * 1024;
        let (stage1_q_ptr, stage1_s_ptr, use_fused_stage1_int8) = if stage1_want_int8
            && self.int8_act_scratch.cap_elems >= stage1_elems
        {
            (
                self.int8_act_scratch.q_buf.raw_mut_ptr() as *mut i8,
                self.int8_act_scratch.s_buf.raw_mut_ptr() as *mut f32,
                true,
            )
        } else if stage1_want_int8
            && !in_cuda_graph
            && self.arena.remaining_bytes() >= stage1_q_bytes + stage1_s_bytes + stage2_needed_bytes
        {
            let dq = self.arena.alloc(stage1_q_bytes.max(16))?;
            let ds = self.arena.alloc_typed::<f32>(stage1_s_elems.max(4))?;
            (dq.as_mut_ptr() as *mut i8, ds.as_mut_ptr() as *mut f32, true)
        } else {
            (std::ptr::null_mut(), std::ptr::null_mut(), false)
        };

        // Stage 1: Fused P2P AllReduce + HC Combine + (1+w) RMSNorm (1 single-CTA kernel for T<=16!),
        // or Prefill fused `hc_combine_norm_to_int8_g128` (emits FP16 `d_xn` + INT8 `(q,s)` in 1 pass),
        // or fallback AllReduce + `hc_combine_norm_fp16`.
        let mut did_fused = false;
        let mut stage1_emitted_int8 = false;
        if let Some(local_ptr) = pending_unreduced {
            if num_tokens <= P2P_PER_TOK_MAX_TOKENS
                && self.can_use_p2p(num_tokens, QWEN4_HIDDEN_SIZE)
            {
                if let Some(ref p2p) = self.p2p_buffers {
                    let p2p_args = p2p.build_args(
                        local_ptr,
                        std::ptr::null_mut(),
                        std::ptr::null(),
                        std::ptr::null_mut(),
                        num_tokens as i64,
                        QWEN4_HIDDEN_SIZE as i32,
                        QWEN4_RMS_EPS,
                    );
                    let t_ar = prof_begin_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on)?;
                    match self.aot.p2p_allreduce_hc_combine_norm_fp16(
                        &p2p_args,
                        hc_streams as *const c_void,
                        inj_logits as *const c_void,
                        hc_norm_ptr,
                        hc_streams,
                        d_xn.as_mut_ptr(),
                        QWEN4_HC_COUNT as i32,
                        self.stream.raw(),
                    ) {
                        Ok(()) => {
                            prof_end_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on, t_ar, PROF_COMM_AR)?;
                            did_fused = true;
                        }
                        Err(Sm75Error::AotKernel {
                            status: SM75_ERR_UNSUPPORTED,
                            ..
                        }) => {}
                        Err(err) => return Err(err),
                    }
                }
            }
            if !did_fused {
                let reduced_ptr = if self.tp > 1 {
                    let t_ar = prof_begin_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on)?;
                    self.tp_allreduce_transformer_fp16(
                        local_ptr,
                        d_block_out_scratch,
                        num_tokens,
                        QWEN4_HIDDEN_SIZE,
                        in_cuda_graph,
                    )?;
                    prof_end_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on, t_ar, PROF_COMM_AR)?;
                    d_block_out_scratch as *const c_void
                } else {
                    local_ptr
                };
                let t_hc = prof_begin_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on)?;
                if use_fused_stage1_int8 {
                    self.aot.hc_combine_norm_to_int8_g128(
                        hc_streams as *const c_void,
                        reduced_ptr,
                        inj_logits as *const c_void,
                        hc_norm_ptr,
                        hc_streams,
                        d_xn.as_mut_ptr(),
                        stage1_q_ptr,
                        stage1_s_ptr,
                        num_tokens as i32,
                        QWEN4_HIDDEN_SIZE as i32,
                        QWEN4_HC_COUNT as i32,
                        QWEN4_RMS_EPS,
                        self.stream.raw(),
                    )?;
                    stage1_emitted_int8 = true;
                } else {
                    self.aot.hc_combine_norm_fp16(
                        hc_streams as *const c_void,
                        reduced_ptr,
                        inj_logits as *const c_void,
                        hc_norm_ptr,
                        hc_streams,
                        d_xn.as_mut_ptr(),
                        num_tokens as i64,
                        QWEN4_HIDDEN_SIZE as i32,
                        QWEN4_HC_COUNT as i32,
                        QWEN4_RMS_EPS,
                        self.stream.raw(),
                    )?;
                }
                prof_end_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on, t_hc, PROF_HC)?;
                did_fused = true;
            }
        }

        if !did_fused {
            let out_res_ptr = if pending_reduced.is_some() {
                hc_streams
            } else {
                std::ptr::null_mut()
            };
            let t_hc = prof_begin_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on)?;
            if use_fused_stage1_int8 {
                self.aot.hc_combine_norm_to_int8_g128(
                    hc_streams as *const c_void,
                    pending_reduced.unwrap_or(std::ptr::null()),
                    if pending_reduced.is_some() {
                        inj_logits as *const c_void
                    } else {
                        std::ptr::null()
                    },
                    hc_norm_ptr,
                    out_res_ptr,
                    d_xn.as_mut_ptr(),
                    stage1_q_ptr,
                    stage1_s_ptr,
                    num_tokens as i32,
                    QWEN4_HIDDEN_SIZE as i32,
                    QWEN4_HC_COUNT as i32,
                    QWEN4_RMS_EPS,
                    self.stream.raw(),
                )?;
                stage1_emitted_int8 = true;
            } else {
                self.aot.hc_combine_norm_fp16(
                    hc_streams as *const c_void,
                    pending_reduced.unwrap_or(std::ptr::null()),
                    if pending_reduced.is_some() {
                        inj_logits as *const c_void
                    } else {
                        std::ptr::null()
                    },
                    hc_norm_ptr,
                    out_res_ptr,
                    d_xn.as_mut_ptr(),
                    num_tokens as i64,
                    QWEN4_HIDDEN_SIZE as i32,
                    QWEN4_HC_COUNT as i32,
                    QWEN4_RMS_EPS,
                    self.stream.raw(),
                )?;
            }
            prof_end_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on, t_hc, PROF_HC)?;
        }

        // Stage 2: Down-projection + injection logits + SiLU/4 + Up-projection + Gate-mix.
        // - `FusedFp16` (`--dense-quant fp16`): exact 2-kernel fused FP16 GEMV on `M <= 8`.
        // - `Split` (Wave R1-B.2 Turbo INT8):
        //   * Decode (`M <= 8`, `!decode_w8a8`, `has_hc_fused_int8`): 2-kernel zero-act-quant W8A16
        //     (`hc_down_inj_gemv_w8a16` + `hc_up_gate_mix_gemv_w8a16`, `split_k = 4`, 0 DRAM round-trips!);
        //   * Prefill (`M > 8`, `has_hc_fused_int8`): fused Stage-1 `(q,s)` -> Humming `w_down` (`sk=1`)
        //     + FP16 `w_inj` + fused `hc_silu_div_to_int8_g128` -> Humming `w_up` -> `hc_gate_mix_fp16`!
        let humming_locks = self.humming_locks.raw_mut_ptr() as *mut i32;
        let t_hc2 = prof_begin_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on)?;
        {
            let hc = match hc_idx {
                HcTarget::Attn(l) => &self.layers[l].attn_hc,
                HcTarget::Mlp(l) => &self.layers[l].mlp_hc,
                HcTarget::Final => &self.final_hc_mixer,
            };
            match &hc.weights {
                HcWeightRepr::FusedFp16 { w_down_inj, w_up } => {
                    let d_down_act = self.arena.alloc(num_tokens * QWEN4_HC_LOWRANK * 2)?;
                    let w_down_inj_ptr = w_down_inj.as_ptr();
                    let w_up_ptr = w_up.as_ptr();
                    if num_tokens <= 8 {
                        let inj_dst = out_next_inj.unwrap_or(std::ptr::null_mut());
                        self.aot.hc_down_inj_silu_gemv_fp16(
                            d_xn.as_ptr(),
                            w_down_inj_ptr,
                            d_down_act.as_mut_ptr(),
                            inj_dst,
                            num_tokens as i32,
                            QWEN4_HC_LOWRANK as i32,
                            QWEN4_HC_COUNT as i32,
                            QWEN4_HC_HIDDEN as i32,
                            self.stream.raw(),
                        )?;
                        self.aot.hc_up_gate_mix_gemv_fp16(
                            d_down_act.as_ptr(),
                            w_up_ptr,
                            d_xn.as_ptr(),
                            out_block_in,
                            num_tokens as i32,
                            QWEN4_HIDDEN_SIZE as i32,
                            QWEN4_HC_COUNT as i32,
                            QWEN4_HC_LOWRANK as i32,
                            self.stream.raw(),
                        )?;
                    } else {
                        let d_gate = self.arena.alloc(num_tokens * QWEN4_HC_HIDDEN * 2)?;
                        let d_down = self.arena.alloc(num_tokens * QWEN4_HC_LOWRANK * 2)?;
                        linear_f16_nt(
                            cublas,
                            &self.aot,
                            &self.stream,
                            num_tokens,
                            QWEN4_HC_LOWRANK,
                            QWEN4_HC_HIDDEN,
                            d_xn.as_ptr(),
                            w_down_inj_ptr,
                            d_down.as_mut_ptr(),
                        )?;
                        if has_inject {
                            if let Some(inj_dst) = out_next_inj {
                                let w_inj_ptr = (w_down_inj_ptr as *const u8)
                                    .add(QWEN4_HC_LOWRANK * QWEN4_HC_HIDDEN * 2)
                                    as *const c_void;
                                linear_f16_nt(
                                    cublas,
                                    &self.aot,
                                    &self.stream,
                                    num_tokens,
                                    QWEN4_HC_COUNT,
                                    QWEN4_HC_HIDDEN,
                                    d_xn.as_ptr(),
                                    w_inj_ptr,
                                    inj_dst,
                                )?;
                            }
                        }
                        self.aot.hc_silu_div_fp16(
                            d_down.as_ptr(),
                            d_down_act.as_mut_ptr(),
                            num_tokens as i64,
                            QWEN4_HC_LOWRANK as i32,
                            QWEN4_HC_COUNT as i32,
                            self.stream.raw(),
                        )?;
                        linear_f16_nt(
                            cublas,
                            &self.aot,
                            &self.stream,
                            num_tokens,
                            QWEN4_HC_HIDDEN,
                            QWEN4_HC_LOWRANK,
                            d_down_act.as_ptr(),
                            w_up_ptr,
                            d_gate.as_mut_ptr(),
                        )?;
                        self.aot.hc_gate_mix_fp16(
                            d_xn.as_ptr(),
                            d_gate.as_ptr(),
                            out_block_in,
                            num_tokens as i64,
                            QWEN4_HIDDEN_SIZE as i32,
                            QWEN4_HC_COUNT as i32,
                            self.stream.raw(),
                        )?;
                    }
                }
                HcWeightRepr::Split {
                    w_down,
                    w_inj,
                    w_up,
                } => {
                    if use_fused_decode_w8a16 {
                        let wd = w_down.as_int8_flat().unwrap();
                        let wu = w_up.as_int8_flat().unwrap();
                        let (w_inj_ptr, inj_dst_ptr) = match (w_inj.as_ref(), out_next_inj) {
                            (Some(b), Some(dst)) => (b.as_ptr(), dst),
                            _ => (std::ptr::null(), std::ptr::null_mut()),
                        };
                        let split_k = QWEN4_HC_DECODE_SPLIT_K as i32;
                        self.aot.hc_down_inj_gemv_w8a16(
                            d_xn.as_ptr(),
                            wd.qweight_flat.as_ptr() as *const i8,
                            wd.w_scale.as_ptr() as *const f32,
                            w_inj_ptr,
                            self.int8_act_scratch.hc_down_partial.raw_mut_ptr() as *mut f32,
                            inj_dst_ptr,
                            num_tokens as i32,
                            QWEN4_HC_HIDDEN as i32,
                            QWEN4_HC_LOWRANK as i32,
                            QWEN4_HC_COUNT as i32,
                            i32::from(wd.bs_is_humming_layout),
                            split_k,
                            self.stream.raw(),
                        )?;
                        self.aot.hc_up_gate_mix_gemv_w8a16(
                            self.int8_act_scratch.hc_down_partial.as_ptr() as *const f32,
                            wu.qweight_flat.as_ptr() as *const i8,
                            wu.w_scale.as_ptr() as *const f32,
                            d_xn.as_ptr(),
                            out_block_in,
                            num_tokens as i32,
                            QWEN4_HIDDEN_SIZE as i32,
                            QWEN4_HC_LOWRANK as i32,
                            QWEN4_HC_COUNT as i32,
                            i32::from(wu.bs_is_humming_layout),
                            split_k,
                            self.stream.raw(),
                        )?;
                    } else {
                        let d_down = self.arena.alloc(num_tokens * QWEN4_HC_LOWRANK * 2)?;
                        if stage1_emitted_int8 {
                            let wd = w_down.as_int8_flat().unwrap();
                            dispatch_w8a8_int8_weight(
                                &self.aot,
                                &self.stream,
                                self.num_sms,
                                sk_locks_for_m(humming_locks, num_tokens),
                                num_tokens,
                                QWEN4_HC_LOWRANK,
                                QWEN4_HC_HIDDEN,
                                stage1_q_ptr as *const i8,
                                stage1_s_ptr as *const f32,
                                wd,
                                d_down.as_mut_ptr(),
                            )?;
                        } else {
                            dispatch_dense_linear(
                                &self.aot,
                                cublas,
                                &self.stream,
                                &mut self.arena,
                                &self.int8_act_scratch,
                                self.num_sms,
                                self.decode_w8a8,
                                humming_locks,
                                num_tokens,
                                QWEN4_HC_LOWRANK,
                                QWEN4_HC_HIDDEN,
                                d_xn.as_ptr(),
                                w_down,
                                d_down.as_mut_ptr(),
                            )?;
                        }
                        if let (Some(w_inj_buf), Some(inj_dst)) = (w_inj.as_ref(), out_next_inj) {
                            linear_f16_nt(
                                cublas,
                                &self.aot,
                                &self.stream,
                                num_tokens,
                                QWEN4_HC_COUNT,
                                QWEN4_HC_HIDDEN,
                                d_xn.as_ptr(),
                                w_inj_buf.as_ptr(),
                                inj_dst,
                            )?;
                        }
                        // Final Track I Closure: Fused Prefill SM75 Tensor-Core `w_up + gate_mix`
                        // (`split_k = -1` sentinel on `hc_up_gate_mix_gemv_w8a16`, eliminating
                        // `d_gate [M, 8192]` allocation & write+read = `-13.4 GB` DRAM per chunk!).
                        let mut up_gate_fused_done = false;
                        if !in_cuda_graph
                            && num_tokens > 8
                            && self.has_hc_fused_int8
                            && env_prefill_hc_up_fused()
                            && QWEN4_HC_COUNT == 4
                            && (QWEN4_HC_LOWRANK % 128) == 0
                            && (QWEN4_HIDDEN_SIZE % 64) == 0
                        {
                            if let Some(wu) = w_up.as_int8_flat() {
                                match self.aot.hc_up_gate_mix_gemv_w8a16(
                                    d_down.as_ptr() as *const f32, // sentinel `split_k = -1`: raw pre-SiLU FP16 `d_down`
                                    wu.qweight_flat.as_ptr() as *const i8,
                                    wu.w_scale.as_ptr() as *const f32,
                                    d_xn.as_ptr(),
                                    out_block_in,
                                    num_tokens as i32,
                                    QWEN4_HIDDEN_SIZE as i32,
                                    QWEN4_HC_LOWRANK as i32,
                                    QWEN4_HC_COUNT as i32,
                                    i32::from(wu.bs_is_humming_layout),
                                    -1,
                                    self.stream.raw(),
                                ) {
                                    Ok(()) => up_gate_fused_done = true,
                                    Err(Sm75Error::AotKernel {
                                        status: SM75_ERR_UNSUPPORTED,
                                        ..
                                    }) => {}
                                    Err(err) => return Err(err),
                                }
                            }
                        }
                        if !up_gate_fused_done {
                            let d_gate = self.arena.alloc(num_tokens * QWEN4_HC_HIDDEN * 2)?;
                            if let (true, DenseLinearWeight::Int8W8A8(wu)) = (
                                (num_tokens > 8 || self.decode_w8a8) && self.has_hc_fused_int8,
                                w_up,
                            ) {
                                let chunk_m = int8_scratch_chunk_rows(
                                    self.int8_act_scratch.cap_elems,
                                    QWEN4_HC_LOWRANK,
                                );
                                if chunk_m > 0 {
                                    let q_ptr = self.int8_act_scratch.q_buf.raw_mut_ptr() as *mut i8;
                                    let s_ptr = self.int8_act_scratch.s_buf.raw_mut_ptr() as *mut f32;
                                    let mut m_off = 0usize;
                                    while m_off < num_tokens {
                                        let cm = (num_tokens - m_off).min(chunk_m);
                                        let down_chunk = (d_down.as_ptr() as *const u8)
                                            .add(m_off * QWEN4_HC_LOWRANK * 2)
                                            as *const c_void;
                                        let gate_chunk = (d_gate.as_mut_ptr() as *mut u8)
                                            .add(m_off * QWEN4_HC_HIDDEN * 2)
                                            as *mut c_void;
                                        self.aot.hc_silu_div_to_int8_g128(
                                            down_chunk,
                                            q_ptr,
                                            s_ptr,
                                            cm as i32,
                                            QWEN4_HC_LOWRANK as i32,
                                            QWEN4_HC_COUNT as i32,
                                            self.stream.raw(),
                                        )?;
                                        dispatch_w8a8_int8_weight(
                                            &self.aot,
                                            &self.stream,
                                            self.num_sms,
                                            sk_locks_for_m(humming_locks, cm),
                                            cm,
                                            QWEN4_HC_HIDDEN,
                                            QWEN4_HC_LOWRANK,
                                            q_ptr as *const i8,
                                            s_ptr as *const f32,
                                            wu,
                                            gate_chunk,
                                        )?;
                                        m_off += cm;
                                    }
                                } else {
                                    let (q_ptr, s_ptr, act_mark) = acquire_int8_act_ptrs(
                                        &self.int8_act_scratch,
                                        &mut self.arena,
                                        num_tokens,
                                        QWEN4_HC_LOWRANK,
                                    )?;
                                    let up_res = (|| -> Result<()> {
                                        self.aot.hc_silu_div_to_int8_g128(
                                            d_down.as_ptr(),
                                            q_ptr,
                                            s_ptr,
                                            num_tokens as i32,
                                            QWEN4_HC_LOWRANK as i32,
                                            QWEN4_HC_COUNT as i32,
                                            self.stream.raw(),
                                        )?;
                                        dispatch_w8a8_int8_weight(
                                            &self.aot,
                                            &self.stream,
                                            self.num_sms,
                                            sk_locks_for_m(humming_locks, num_tokens),
                                            num_tokens,
                                            QWEN4_HC_HIDDEN,
                                            QWEN4_HC_LOWRANK,
                                            q_ptr as *const i8,
                                            s_ptr as *const f32,
                                            wu,
                                            d_gate.as_mut_ptr(),
                                        )
                                    })();
                                    if let Some(m_ck) = act_mark {
                                        self.arena.restore(m_ck);
                                    }
                                    up_res?;
                                }
                            } else {
                                let d_down_act = self.arena.alloc(num_tokens * QWEN4_HC_LOWRANK * 2)?;
                                self.aot.hc_silu_div_fp16(
                                    d_down.as_ptr(),
                                    d_down_act.as_mut_ptr(),
                                    num_tokens as i64,
                                    QWEN4_HC_LOWRANK as i32,
                                    QWEN4_HC_COUNT as i32,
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
                                    num_tokens,
                                    QWEN4_HC_HIDDEN,
                                    QWEN4_HC_LOWRANK,
                                    d_down_act.as_ptr(),
                                    w_up,
                                    d_gate.as_mut_ptr(),
                                )?;
                            }
                            self.aot.hc_gate_mix_fp16(
                                d_xn.as_ptr(),
                                d_gate.as_ptr(),
                                out_block_in,
                                num_tokens as i64,
                                QWEN4_HIDDEN_SIZE as i32,
                                QWEN4_HC_COUNT as i32,
                                self.stream.raw(),
                            )?;
                        }
                    }
                }
            }
        }
        prof_end_opt(&mut self.profiler, &self.runtime, &self.stream, prof_on, t_hc2, PROF_HC)?;

        self.arena.restore(mark);
        Ok(())
    }


}
