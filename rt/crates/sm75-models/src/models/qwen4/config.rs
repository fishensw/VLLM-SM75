//! Qwen4-35B-A3B architectural constants, runtime policy resolvers, Pool3 checkpoint bank
//! adapter, layer profiler, and shared per-step metadata structs.

use crate::common::cache_state::CheckpointBank;
use crate::common::vision_mrope::{
    collect_vision_scatter_ops, extract_mrope_t_axis_i64, mrope_cache_req_len,
};
use crate::context::TpSyncState;
use sm75_aot_sys::{
    SM75_MOE_PREFILL_ACCUM_FP16_PRESCALED, SM75_MOE_PREFILL_ACCUM_FP32_EXACT,
};
use sm75_core::{
    Result, SeqId, Sm75Config, Sm75Error, StepPlan, DEFAULT_PLE_PAD_TOKEN_ID,
};
use sm75_cuda::p2p::{P2pDmaMode, PrefillArRoute};
use sm75_cuda::{CudaEvent, CudaRuntime, CudaStream, DeviceBuffer, PinnedBuffer};
use std::ffi::c_void;
use std::sync::{Arc, OnceLock};

/// Exact DFlash2 target hidden-state tap layers for 40-layer `Qwen4-35B-A3B` (mock/high-level API).
pub const QWEN4_DFLASH2_TARGET_LAYERS: [u32; 5] = [19, 23, 27, 31, 35];

/// Exact PLE/Engram host-table injection layer(s) for `Qwen4-35B-A3B` (1-based).
pub const QWEN4_PLE_LAYERS: [u32; 1] = [2];

/// Structured Qwen4-35B-A3B architecture configuration descriptor.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Qwen4Config {
    pub num_layers: usize,
    pub hidden_size: usize,
    pub hc_count: usize,
    pub hc_lowrank: usize,
    pub vocab_size: usize,
    pub qsa_page_size: usize,
    pub qsa_topk: usize,
    pub qsa_compress_ratio: usize,
    pub qsa_rotary_dim: i32,
    pub rope_theta: f32,
    pub rms_eps: f32,
    pub ple_layer_idx: usize,
    pub ple_conv_kernel: usize,
    pub ple_conv_dilation: usize,
    pub eos_token_id: i64,
}

/// Backward-compatible alias for [`Qwen4Config`].
pub type Qwen4FullConfig = Qwen4Config;

impl Default for Qwen4Config {
    #[inline]
    fn default() -> Self {
        Self {
            num_layers: QWEN4_NUM_LAYERS,
            hidden_size: QWEN4_HIDDEN_SIZE,
            hc_count: QWEN4_HC_COUNT,
            hc_lowrank: QWEN4_HC_LOWRANK,
            vocab_size: QWEN4_VOCAB_SIZE,
            qsa_page_size: QWEN4_QSA_PAGE_SIZE,
            qsa_topk: QWEN4_QSA_TOPK,
            qsa_compress_ratio: QWEN4_QSA_COMPRESS_RATIO,
            qsa_rotary_dim: QWEN4_QSA_ROTARY_DIM,
            rope_theta: QWEN4_ROPE_THETA,
            rms_eps: QWEN4_RMS_EPS,
            ple_layer_idx: QWEN4_PLE_LAYER_IDX,
            ple_conv_kernel: QWEN4_PLE_CONV_KERNEL,
            ple_conv_dilation: QWEN4_PLE_CONV_DILATION,
            eos_token_id: QWEN4_EOS_TOKEN_ID,
        }
    }
}

/// Default Qwen4 PLE EOS / padding token ID (`248_046` = `<|im_end|>`, matching
/// `Qwen4-35B-A3B-NVFP4/config.json` and `DEFAULT_PLE_PAD_TOKEN_ID`).
pub const QWEN4_EOS_TOKEN_ID: i64 = DEFAULT_PLE_PAD_TOKEN_ID as i64;
pub const QWEN4_NUM_LAYERS: usize = 40;
pub const QWEN4_HIDDEN_SIZE: usize = 2048;
pub const QWEN4_HC_COUNT: usize = 4;
pub const QWEN4_HC_HIDDEN: usize = QWEN4_HIDDEN_SIZE * QWEN4_HC_COUNT; // 8192
pub const QWEN4_HC_LOWRANK: usize = 256;
pub(super) const QWEN4_HC_DECODE_SPLIT_K: usize = 4;
pub(super) const QWEN4_HC_DECODE_PARTIAL_MAX_M: usize = 16;
pub const QWEN4_VOCAB_SIZE: usize = 248_320;
pub const QWEN4_QSA_PAGE_SIZE: usize = 16;
/// Blocks packed per V5 SSD super-blob in layer-major order (64x fewer blobs/syscalls at 1M ctx!).
pub const QWEN4_V5_BLOCKS_PER_BLOB: usize = 64;
pub const QWEN4_QSA_TOPK: usize = 2048;
/// Real Qwen4 QSA Indexer compression ratio (`indexer_compress_ratio = 4`, mean-pool 4 raw K).
pub const QWEN4_QSA_COMPRESS_RATIO: usize = 4;
/// Compressed-block top-K selected by QSA Indexer (`2048 / 4 = 512`).
pub const QWEN4_QSA_BLOCK_TOPK: usize = QWEN4_QSA_TOPK / QWEN4_QSA_COMPRESS_RATIO;
/// Expanded QSA selection width (`512 * 4 + 3 = 2051` tokens: top-512 blocks + up to 3 open-tail tokens).
pub const QWEN4_QSA_OUTPUT_WIDTH: usize = QWEN4_QSA_TOPK + (QWEN4_QSA_COMPRESS_RATIO - 1);
/// Row stride of packed QSA index buffer (`2051` token indices + `1` valid count at column `2051`).
pub const QWEN4_QSA_IDX_STRIDE: usize = QWEN4_QSA_OUTPUT_WIDTH + 1;
/// Per-request raw K ring capacity (`>= 3 + (K+1)` for rollback-free DFlash2-7 / MTP4 speculative verify).
pub const QWEN4_QSA_RING_CAP: usize = 16;
pub const QWEN4_QSA_ROTARY_DIM: i32 = 64;
pub const QWEN4_ROPE_THETA: f32 = 10_000_000.0;
pub const QWEN4_RMS_EPS: f32 = 1e-6;
pub const QWEN4_PLE_LAYER_IDX: usize = 1; // 1-based ple_layer_ids = [2]
pub const QWEN4_PLE_CONV_KERNEL: usize = 4;
pub const QWEN4_PLE_CONV_DILATION: usize = 3;
pub const QWEN4_PLE_STATE_LEN: usize = (QWEN4_PLE_CONV_KERNEL - 1) * QWEN4_PLE_CONV_DILATION; // 9

/// 0-indexed target transformer layers captured for DFlash2-7 auxiliary conditioning (`[T, 5, 2048]`).
pub(super) const DFLASH2_TAP_LAYERS: [usize; 5] = [20, 24, 28, 32, 36];
/// Maximum total decode tokens captured in `FULL_DECODE_ONLY` CUDA Graphs (e.g. B=8 x (K+1)=8).
pub(super) const MAX_DECODE_GRAPH_TOKENS: usize = 64;

/// Prefill fast-path token threshold (`total_tokens > MAX_DECODE_GRAPH_TOKENS`, i.e. `>= 65`).
/// Strictly disjoint from Direct UVA P2P (`can_use_p2p`: `T <= P2P_PER_TOK_MAX_TOKENS == 64`),
/// preventing `32 <= T <= 64` split-brain mixing of Direct UVA P2P `wait_for_epoch` with
/// Prefill-only collectives (`Dcp2Fp16Stage`, `HostPinnedAllReduceState`) and `cudaFuncSetAttribute`.
#[inline]
pub(super) const fn is_prefill_fast_token_count(total_tokens: usize) -> bool {
    total_tokens > MAX_DECODE_GRAPH_TOKENS
}
/// Maximum concurrent sequences in a decode CUDA Graph batch.
pub(super) const MAX_DECODE_GRAPH_SEQS: usize = 64;
/// Maximum tracked unique penalty tokens uploaded per row for GPU repetition penalty.
pub(super) const MAX_GPU_PENALTY_LEN: usize = 1024;
/// Per-rank Top-K extracted on GPU for stochastic / rep-penalty TP sampling.
pub(super) const GPU_STOCHASTIC_EXTRACT_K: usize = 64;
/// Prefill QSA Indexer outer compressed-K tile (`4096` compressed blocks = `16,384` logical tokens).
pub(super) const INDEXER_PREFILL_KV_TILE: usize = 4096;
/// Prefill QSA Indexer inner query row tile for cuBLAS TC MQA GEMM.
pub(super) const INDEXER_PREFILL_ROW_TILE: usize = 256;
/// Direct UVA DCP chunk size (`2048` tokens -> ~48 MiB/card on TP4+DCP2, 4x fewer prefill P2P barriers).
pub(super) const QWEN4_DCP_DIRECT_MAX_TOKENS: usize = 2048;
/// Contract C-203: Bounded `<= 32 MiB` H2D staging cap for multi-image vision & DeepStack scatter
/// (`4096` visual tokens * `2048 * 2 B` = `16 MiB` <= `32 MiB`, never allocating O(N) `256+ MiB`).
pub(super) const VISION_SCATTER_MAX_TOKENS_PER_CHUNK: usize = 4096;
/// Contract C-403: Temporary `cublasLt` INT8 Prefill GEMM output cap (`96 MiB`, safely clamped
/// to available arena headroom) so `MB = 6144` runs in 1 single pass instead of `4912 + 1232`.
pub(super) const CUBLASLT_INT8_PREFILL_SCRATCH_CAP_BYTES: usize = 96 * 1024 * 1024;
/// Contract C-401: Matches `sm75_engine::worker::POOL3_CKPT_STATE_SLOT_BIAS` (`-2`),
/// decoding negative Pool 3 checkpoint sentinels (`0 -> -2`, `1 -> -3`, ...).
pub(super) const QWEN4_POOL3_CKPT_STATE_SLOT_BIAS: i32 = -2;
/// Contract C-403: Default visible-token threshold for switching QSA sparse prefill from
/// `Bq=4` to `Bq=2` (`SM75_QSA_BQ2_MIN_VIS`, default `0` = opt-in disabled so 16K..131K stay on
/// faster `Bq=4` on 56-SM Turing; set a positive integer e.g. `12288` to opt in).
pub(super) const DEFAULT_QSA_BQ2_MIN_VIS: i32 = 0;

/// Collect `(vis_row, global_pos)` scatter pairs across packed batch sequences (Contract C-203).
///
/// Advances `vis_cursor` strictly once per entry in `seq.vision_token_positions` so any filtered
/// out-of-range position cannot shift subsequent `patch_embeds_f16` or `deepstack_embeds` rows,
/// and enforces `(rel_p as usize) < seq.token_ids.len()` + checked `usize` arithmetic so a
/// malformed position in one sequence can never overwrite another sequence's embeddings.

/// Collect `(vis_row, global_pos)` scatter pairs across packed batch sequences (Contract C-203),
/// delegating directly to [`crate::common::vision_mrope::collect_vision_scatter_ops`].
#[inline(always)]
pub(crate) fn qwen4_collect_vision_scatter_ops(
    plan: &StepPlan,
    h_cu_seqlens: &[i32],
    total_tokens: usize,
) -> Vec<(usize, i32)> {
    collect_vision_scatter_ops(plan, h_cu_seqlens, total_tokens)
}

/// Compute lazy `mrope_cos_sin_cache` table length capped at `max_position_embeddings.min(1M)`,
/// delegating directly to [`crate::common::vision_mrope::mrope_cache_req_len`].
#[inline(always)]
pub(super) fn qwen4_mrope_cache_req_len(
    needed_max_pos: usize,
    max_position_embeddings: usize,
) -> usize {
    mrope_cache_req_len(needed_max_pos, max_position_embeddings)
}

/// Extract the 3D MRoPE `T`-axis as non-negative `i64` positions for `qsa_compress_store_fp16`,
/// delegating directly to [`crate::common::vision_mrope::extract_mrope_t_axis_i64`].
#[inline(always)]
pub(super) fn qwen4_extract_mrope_t_axis_i64(flat_3d: &[i32], total_tokens: usize) -> Vec<i64> {
    extract_mrope_t_axis_i64(flat_3d, total_tokens)
}

/// Default upper cap on auto-sized decode CUDA Graph context span (`1M` tokens, removing the old
/// `524_288` cliff; runtime honors `effective_tuning.max_auto_decode_graph_ctx` clamped to pool/max_model_len).
pub(super) const MAX_AUTO_DECODE_GRAPH_CTX: usize = sm75_core::tuning::DEFAULT_MAX_AUTO_DECODE_GRAPH_CTX as usize;



/// Default bounded Pool3 GPU checkpoint slot cap on Qwen4 (`16` slots ~= `248 MiB` on TP4,
/// pre-deducted from `kv_budget_bytes` while retaining `>= 3.5M` NVFP4 KV tokens).
pub const DEFAULT_QWEN4_POOL3_MAX_SLOTS: usize = 16;

/// Resolve Pool3 max GPU checkpoint slots honoring `SM75_POOL3_MAX_SLOTS` and
/// `SM75_DISABLE_PREFIX_CACHE=1`.
pub(crate) fn resolve_pool3_max_slots(default_slots: usize) -> usize {
    if let Ok(val) = std::env::var("SM75_POOL3_MAX_SLOTS") {
        if let Ok(parsed) = val.trim().parse::<usize>() {
            return parsed.min(256);
        }
    }
    if std::env::var("SM75_DISABLE_PREFIX_CACHE")
        .ok()
        .as_deref()
        == Some("1")
    {
        return 0;
    }
    default_slots
}

/// Compute this TP rank's disjoint byte offset inside a shared pinned host KV DMA buffer
/// (`[rank * payload_per_rank .. (rank + 1) * payload_per_rank]`), delegating bounds checks
/// to [`crate::common::cache_state::compute_rank_kv_dma_offset`].
#[inline(always)]
pub(crate) fn compute_rank_kv_dma_offset(
    rank: usize,
    world_size: usize,
    payload_per_rank: usize,
    op_byte_len: usize,
) -> Result<usize> {
    let eff_rank = if world_size <= 1 { 0usize } else { rank };
    crate::common::cache_state::compute_rank_kv_dma_offset(
        eff_rank,
        payload_per_rank,
        op_byte_len,
    )
}

/// Default bounded Host-RAM spill cap per GPU rank for evicted Pool3 GDN + PLE checkpoints.
pub const DEFAULT_QWEN4_POOL3_MAX_HOST_SPILL_SLOTS: usize = 64;

#[inline]
pub(super) fn resolve_qwen4_pool3_max_host_spill_slots(tp: usize) -> usize {
    crate::common::cache_state::resolve_pool3_max_host_spill_slots(
        tp,
        DEFAULT_QWEN4_POOL3_MAX_HOST_SPILL_SLOTS,
    )
}

/// Zero-overhead Qwen4 Pool3 GPU checkpoint bank + lazy-pinned `HostStateSlab` L2 spill adapter
/// backed directly by [`crate::common::cache_state::CheckpointBank`].
#[derive(Debug)]
pub(super) struct Pool3GpuCheckpointBank {
    inner: CheckpointBank<64>,
}

impl Pool3GpuCheckpointBank {
    pub(super) fn new(
        num_gdn_layers: usize,
        gdn_v_heads: usize,
        gdn_conv_ch: usize,
        has_ple: bool,
        max_slots: usize,
        tp: usize,
    ) -> Self {
        Self::with_host_spill_cap(
            num_gdn_layers,
            gdn_v_heads,
            gdn_conv_ch,
            has_ple,
            max_slots,
            resolve_qwen4_pool3_max_host_spill_slots(tp),
        )
    }

    pub(super) fn with_host_spill_cap(
        num_gdn_layers: usize,
        gdn_v_heads: usize,
        gdn_conv_ch: usize,
        has_ple: bool,
        max_slots: usize,
        max_host_spill_slots: usize,
    ) -> Self {
        let ple_slot_bytes = if has_ple {
            QWEN4_PLE_STATE_LEN * QWEN4_HC_HIDDEN * std::mem::size_of::<u16>()
        } else {
            0
        };
        Self {
            inner: CheckpointBank::<64>::new_gdn(
                num_gdn_layers,
                gdn_v_heads,
                gdn_conv_ch,
                ple_slot_bytes,
                max_slots,
                max_host_spill_slots,
            ),
        }
    }

    #[inline(always)]
    pub(super) fn bytes_for_slots(
        num_gdn_layers: usize,
        gdn_v_heads: usize,
        gdn_conv_ch: usize,
        has_ple: bool,
        slots: usize,
    ) -> usize {
        if slots == 0 {
            return 0;
        }
        let ssm = num_gdn_layers * gdn_v_heads * 128 * 128 * std::mem::size_of::<f32>();
        let conv = num_gdn_layers * 3 * gdn_conv_ch * std::mem::size_of::<u16>();
        let ple = if has_ple {
            QWEN4_PLE_STATE_LEN * QWEN4_HC_HIDDEN * std::mem::size_of::<u16>()
        } else {
            0
        };
        slots.saturating_mul(ssm + conv + ple)
    }

    #[inline(always)]
    pub(super) fn capacity_slots(&self) -> usize {
        self.inner.capacity_slots()
    }

    #[inline(always)]
    pub(super) fn gdn_ssm(&self) -> &[DeviceBuffer] {
        &self.inner.primary
    }

    #[inline(always)]
    pub(super) fn gdn_conv(&self) -> &[DeviceBuffer] {
        &self.inner.secondary
    }

    #[inline(always)]
    pub(super) fn ple_conv(&self) -> Option<&DeviceBuffer> {
        self.inner.aux.as_ref()
    }

    #[inline(always)]
    pub(super) fn gdn_ssm_slot_bytes(&self) -> usize {
        self.inner.primary_slot_bytes()
    }

    #[inline(always)]
    pub(super) fn gdn_conv_slot_bytes(&self) -> usize {
        self.inner.secondary_slot_bytes()
    }

    #[inline(always)]
    pub(super) fn ple_conv_slot_bytes(&self) -> usize {
        if self.inner.aux_slot_bytes() > 0 {
            self.inner.aux_slot_bytes()
        } else {
            QWEN4_PLE_STATE_LEN * QWEN4_HC_HIDDEN * std::mem::size_of::<u16>()
        }
    }

    #[inline(always)]
    pub(super) fn has_committed(&self, ckpt_slot: usize, expected_offset: i32) -> bool {
        self.inner.has_committed(ckpt_slot, expected_offset)
    }

    #[inline(always)]
    pub(super) fn gpu_slot_matches_hash(&self, ckpt_slot: usize, block_hash: u64) -> bool {
        self.inner.gpu_slot_matches_hash(ckpt_slot, block_hash)
    }

    #[inline(always)]
    #[allow(dead_code)]
    pub(super) fn has_host_spill(&self, block_hash: u64) -> bool {
        self.inner.has_host_spill(block_hash)
    }

    #[inline(always)]
    #[allow(dead_code)]
    pub(super) fn host_spill_len(&self) -> usize {
        self.inner.host_spill_len()
    }

    #[inline(always)]
    pub(super) fn ensure_slot(
        &mut self,
        runtime: &Arc<CudaRuntime>,
        stream: &CudaStream,
        ckpt_slot: usize,
    ) -> Result<()> {
        self.inner.ensure_slot(runtime, stream, ckpt_slot)
    }

    #[inline(always)]
    pub(super) fn register_slot_hash(&mut self, ckpt_slot: usize, block_hash: u64) {
        self.inner.register_slot_hash(ckpt_slot, block_hash);
    }

    #[inline(always)]
    pub(super) fn mark_committed_with_hash(
        &mut self,
        ckpt_slot: usize,
        token_offset: i32,
        block_hash: Option<u64>,
    ) {
        self.inner
            .mark_committed_with_hash(ckpt_slot, token_offset, block_hash);
    }

    #[inline(always)]
    pub(super) fn mark_committed(&mut self, ckpt_slot: usize, token_offset: i32) {
        self.inner.mark_committed(ckpt_slot, token_offset);
    }

    #[inline(always)]
    #[allow(dead_code)]
    pub(super) fn evict(&mut self, ckpt_slot: usize) {
        self.inner.evict(ckpt_slot);
    }

    #[inline(always)]
    pub(super) fn spill_slot_to_host(
        &mut self,
        runtime: &Arc<CudaRuntime>,
        stream: &CudaStream,
        block_hash: Option<u64>,
        ckpt_slot: usize,
    ) -> Result<bool> {
        self.inner
            .spill_slot_to_host(runtime, stream, block_hash, ckpt_slot)
    }

    #[inline(always)]
    pub(super) fn restore_host_to_gpu_slot(
        &mut self,
        runtime: &Arc<CudaRuntime>,
        stream: &CudaStream,
        block_hash: Option<u64>,
        ckpt_slot: usize,
    ) -> Result<bool> {
        self.inner
            .restore_host_to_gpu_slot(runtime, stream, block_hash, ckpt_slot)
    }

    #[inline(always)]
    pub(super) fn restore_host_to_gpu_slot_checked(
        &mut self,
        runtime: &Arc<CudaRuntime>,
        stream: &CudaStream,
        block_hash: Option<u64>,
        ckpt_slot: usize,
        expected_offset: Option<i32>,
    ) -> Result<bool> {
        self.inner.restore_host_to_gpu_slot_checked(
            runtime,
            stream,
            block_hash,
            ckpt_slot,
            expected_offset,
        )
    }
}

#[derive(Clone, Copy)]
pub(super) enum HcTarget {
    Attn(usize),
    Mlp(usize),
    Final,
}

pub(super) const PROF_CATS: usize = 9;
pub(super) const PROF_EMBED_PLE: usize = 0;
pub(super) const PROF_HC: usize = 1;
pub(super) const PROF_GDN: usize = 2;
pub(super) const PROF_QSA_PROJ_IDX: usize = 3;
pub(super) const PROF_QSA_ATTN_DCP: usize = 4;
pub(super) const PROF_MOE_ROUTED: usize = 5;
pub(super) const PROF_MOE_SHARED: usize = 6;
pub(super) const PROF_COMM_AR: usize = 7;
pub(super) const PROF_LM_HEAD: usize = 8;

/// Zero-overhead-when-disabled CUDA Event layer profiler (`--profile-layers` / `SM75_PROFILE_LAYERS=1`).
pub(super) struct LayerProfiler {
    pub(super) disable_graph: bool,
    pub(super) eager_decode_done: bool,
    pub(super) decode_step_counter: u64,
    pub(super) prefill_step_counter: u64,
    pub(super) events: Vec<CudaEvent>,
    pub(super) spans: Vec<(usize, usize, usize)>, // (start_ev_idx, end_ev_idx, category)
    pub(super) cursor: usize,
    pub(super) step_start_ev: CudaEvent,
    pub(super) step_end_ev: CudaEvent,
    pub(super) graph_start_ev: CudaEvent,
    pub(super) graph_end_ev: CudaEvent,
    pub(super) last_ple_ms: f64,
    pub(super) last_h2d_ms: f64,
}

impl LayerProfiler {
    pub(super) fn new(runtime: &Arc<CudaRuntime>, disable_graph: bool) -> Result<Self> {
        let initial_cap = 900usize;
        let mut events = Vec::with_capacity(initial_cap);
        for _ in 0..initial_cap {
            events.push(runtime.create_timing_event()?);
        }
        Ok(Self {
            disable_graph,
            eager_decode_done: false,
            decode_step_counter: 0,
            prefill_step_counter: 0,
            events,
            spans: Vec::with_capacity(initial_cap / 2),
            cursor: 0,
            step_start_ev: runtime.create_timing_event()?,
            step_end_ev: runtime.create_timing_event()?,
            graph_start_ev: runtime.create_timing_event()?,
            graph_end_ev: runtime.create_timing_event()?,
            last_ple_ms: 0.0,
            last_h2d_ms: 0.0,
        })
    }

    #[inline]
    pub(super) fn reset_step(&mut self) {
        self.spans.clear();
        self.cursor = 0;
    }

    #[inline]
    pub(super) fn alloc_and_record(&mut self, runtime: &Arc<CudaRuntime>, stream: &CudaStream) -> Result<usize> {
        let idx = self.cursor;
        if idx >= self.events.len() {
            self.events.push(runtime.create_timing_event()?);
        }
        self.events[idx].record(stream)?;
        self.cursor = idx + 1;
        Ok(idx)
    }

    #[inline]
    pub(super) fn begin(&mut self, runtime: &Arc<CudaRuntime>, stream: &CudaStream) -> Result<usize> {
        self.alloc_and_record(runtime, stream)
    }

    #[inline]
    pub(super) fn end(
        &mut self,
        runtime: &Arc<CudaRuntime>,
        stream: &CudaStream,
        start_idx: usize,
        cat: usize,
    ) -> Result<()> {
        let end_idx = self.alloc_and_record(runtime, stream)?;
        self.spans.push((start_idx, end_idx, cat));
        Ok(())
    }

    pub(super) fn summarize_and_log(
        &mut self,
        rank: usize,
        mode: &str,
        num_seqs: usize,
        total_tokens: usize,
        max_vis: i32,
        is_prefill: bool,
    ) -> Result<()> {
        let step_num = if is_prefill {
            self.prefill_step_counter += 1;
            self.prefill_step_counter
        } else {
            self.decode_step_counter += 1;
            self.decode_step_counter
        };
        if rank != 0 {
            return Ok(());
        }
        if !is_prefill && step_num > 1 && (step_num % 32) != 0 {
            return Ok(());
        }
        let total_ms = self
            .step_end_ev
            .elapsed_ms_since(&self.step_start_ev)
            .unwrap_or(0.0)
            .max(1e-6);
        let mut cat_ms = [0.0f64; PROF_CATS];
        for &(s_idx, e_idx, cat) in &self.spans {
            if cat < PROF_CATS {
                if let Ok(dt) = self.events[e_idx].elapsed_ms_since(&self.events[s_idx]) {
                    cat_ms[cat] += dt.max(0.0) as f64;
                }
            }
        }
        let tot = total_ms as f64;
        let pct = |v: f64| 100.0 * v / tot;
        tracing::info!(
            "[profile-layers] mode={} step={} seqs={} toks={} max_vis={} total={:.3}ms | \
             embed_ple={:.3}ms({:.1}%) hc={:.3}ms({:.1}%) gdn_proj_and_core={:.3}ms({:.1}%) \
             qsa_proj_and_indexer={:.3}ms({:.1}%) qsa_attn_and_dcp={:.3}ms({:.1}%) \
             moe_routed={:.3}ms({:.1}%) moe_shared={:.3}ms({:.1}%) comm_ar={:.3}ms({:.1}%) \
             lm_head_and_sample={:.3}ms({:.1}%)",
            mode,
            step_num,
            num_seqs,
            total_tokens,
            max_vis,
            tot,
            cat_ms[PROF_EMBED_PLE],
            pct(cat_ms[PROF_EMBED_PLE]),
            cat_ms[PROF_HC],
            pct(cat_ms[PROF_HC]),
            cat_ms[PROF_GDN],
            pct(cat_ms[PROF_GDN]),
            cat_ms[PROF_QSA_PROJ_IDX],
            pct(cat_ms[PROF_QSA_PROJ_IDX]),
            cat_ms[PROF_QSA_ATTN_DCP],
            pct(cat_ms[PROF_QSA_ATTN_DCP]),
            cat_ms[PROF_MOE_ROUTED],
            pct(cat_ms[PROF_MOE_ROUTED]),
            cat_ms[PROF_MOE_SHARED],
            pct(cat_ms[PROF_MOE_SHARED]),
            cat_ms[PROF_COMM_AR],
            pct(cat_ms[PROF_COMM_AR]),
            cat_ms[PROF_LM_HEAD],
            pct(cat_ms[PROF_LM_HEAD]),
        );
        Ok(())
    }

    pub(super) fn log_graph_replay(
        &mut self,
        rank: usize,
        num_seqs: usize,
        total_tokens: usize,
        max_vis: i32,
        finalize_ms: f64,
    ) {
        self.decode_step_counter += 1;
        let step_num = self.decode_step_counter;
        if rank != 0 || (step_num % 32) != 0 {
            return;
        }
        let graph_gpu_ms = self
            .graph_end_ev
            .elapsed_ms_since(&self.graph_start_ev)
            .unwrap_or(0.0) as f64;
        let host_ms = self.last_ple_ms + self.last_h2d_ms + finalize_ms;
        tracing::info!(
            "[profile-layers] mode=decode_graph step={} seqs={} toks={} max_vis={} total={:.3}ms | \
             ple_ms={:.3} h2d_ms={:.3} graph_gpu_ms={:.3} finalize_ms={:.3} host_ms={:.3} \
             (set SM75_PROFILE_DISABLE_GRAPH=1 for per-step eager category breakdown)",
            step_num,
            num_seqs,
            total_tokens,
            max_vis,
            graph_gpu_ms + host_ms,
            self.last_ple_ms,
            self.last_h2d_ms,
            graph_gpu_ms,
            finalize_ms,
            host_ms,
        );
    }
}

#[inline]
pub(super) fn prof_begin_opt(
    profiler: &mut Option<LayerProfiler>,
    runtime: &Arc<CudaRuntime>,
    stream: &CudaStream,
    active: bool,
) -> Result<usize> {
    if !active {
        return Ok(usize::MAX);
    }
    if let Some(ref mut p) = profiler {
        return p.begin(runtime, stream);
    }
    Ok(usize::MAX)
}

#[inline]
pub(super) fn prof_end_opt(
    profiler: &mut Option<LayerProfiler>,
    runtime: &Arc<CudaRuntime>,
    stream: &CudaStream,
    active: bool,
    start_idx: usize,
    cat: usize,
) -> Result<()> {
    if !active || start_idx == usize::MAX {
        return Ok(());
    }
    if let Some(ref mut p) = profiler {
        return p.end(runtime, stream, start_idx, cat);
    }
    Ok(())
}

/// Exact IEEE-754 binary16 -> binary32 conversion (handles normals, subnormals, ±0, ±inf, NaN).
#[inline]
pub(super) fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = ((bits & 0x8000) as u32) << 16;
    let exp = ((bits >> 10) & 0x1F) as u32;
    let mant = (bits & 0x03FF) as u32;
    if exp == 0 {
        if mant == 0 {
            f32::from_bits(sign)
        } else {
            // Subnormal: mant * 2^-24 (`0x3380_0000` == 2^-24 in IEEE-754 f32).
            let v = (mant as f32) * f32::from_bits(0x3380_0000);
            if sign != 0 { -v } else { v }
        }
    } else if exp == 31 {
        f32::from_bits(sign | 0x7F80_0000 | (mant << 13))
    } else {
        f32::from_bits(sign | ((exp + 112) << 23) | (mant << 13))
    }
}


/// Pre-sized pinned host staging for eager prefill/decode (`#2032` eliminates hot-path
/// `cudaHostAlloc` reallocation jitter by pre-allocating upfront for `max_bt`).
/// Double-buffered `ple_bufs[2]` + per-slot completion events enable zero-stall P0-5 async
/// Layer-1 PLE H2D overlap on `copy_stream`.
pub(super) struct EagerPinnedStaging {
    pub(super) meta_buf: PinnedBuffer,
    pub(super) ple_bufs: [PinnedBuffer; 2],
    pub(super) ple_events: [CudaEvent; 2],
    pub(super) ple_in_flight: [bool; 2],
    pub(super) ple_next_slot: usize,
    pub(super) done_event: CudaEvent,
    pub(super) in_flight: bool,
}

impl EagerPinnedStaging {
    pub(super) fn new(runtime: &Arc<CudaRuntime>, max_bt: usize, max_seq_slots: usize) -> Result<Self> {
        // Pre-size pinned metadata buffer to cover up to 1M context (`32_768` pages/seq * 4 B +
        // 512 KiB overhead) upfront so 256K/512K/1M steps NEVER trigger mid-step `cudaHostAlloc` /
        // `cudaFreeHost` while peer ranks may hold Direct UVA P2P streams!
        let min_1m_meta = max_seq_slots
            .saturating_mul(32_768 * 4)
            .saturating_add(512 * 1024);
        let init_meta = (max_bt.saturating_mul(128))
            .max(min_1m_meta)
            .max(1024 * 1024)
            .next_power_of_two();
        let init_ple = (max_bt.saturating_mul(QWEN4_HIDDEN_SIZE * 2))
            .max(16 * 1024 * 1024)
            .next_power_of_two();
        Ok(Self {
            meta_buf: PinnedBuffer::new(Arc::clone(runtime), init_meta)?,
            ple_bufs: [
                PinnedBuffer::new(Arc::clone(runtime), init_ple)?,
                PinnedBuffer::new(Arc::clone(runtime), init_ple)?,
            ],
            ple_events: [runtime.create_event()?, runtime.create_event()?],
            ple_in_flight: [false, false],
            ple_next_slot: 0,
            done_event: runtime.create_event()?,
            in_flight: false,
        })
    }

    pub(super) fn wait_ready(&mut self) -> Result<()> {
        if self.in_flight {
            self.done_event.synchronize()?;
            self.in_flight = false;
        }
        Ok(())
    }

    pub(super) fn ensure_meta_cap(
        &mut self,
        runtime: &Arc<CudaRuntime>,
        tp_sync: &TpSyncState,
        rank: usize,
        tp: usize,
        bytes: usize,
    ) -> Result<()> {
        if self.meta_buf.len() < bytes {
            if tp > 1 {
                let _ = tp_sync.barrier_all_ok(rank as u32, true);
            }
            let res = (|| -> Result<()> {
                self.wait_ready()?;
                let new_len = bytes.next_power_of_two().max(1024 * 1024);
                self.meta_buf = PinnedBuffer::new(Arc::clone(runtime), new_len)?;
                Ok(())
            })();
            if tp > 1 {
                let all_ok = tp_sync.barrier_all_ok(rank as u32, res.is_ok());
                res?;
                if !all_ok {
                    return Err(Sm75Error::Cuda {
                        code: -1,
                        msg: "EagerPinnedStaging::ensure_meta_cap reallocation failed on >=1 TP rank"
                            .to_string(),
                    });
                }
                return Ok(());
            }
            return res;
        }
        Ok(())
    }

    /// Acquire the next double-buffered PLE pinned slot, synchronizing ONLY that slot's prior
    /// async H2D event (never stalling the compute stream or the sibling ping-pong slot).
    pub(super) fn acquire_ple_slot(&mut self, runtime: &Arc<CudaRuntime>, bytes: usize) -> Result<usize> {
        let slot = self.ple_next_slot;
        self.ple_next_slot ^= 1;
        if self.ple_in_flight[slot] {
            self.ple_events[slot].synchronize()?;
            self.ple_in_flight[slot] = false;
        }
        if self.ple_bufs[slot].len() < bytes {
            let new_len = bytes.next_power_of_two().max(16 * 1024 * 1024);
            self.ple_bufs[slot] = PinnedBuffer::new(Arc::clone(runtime), new_len)?;
        }
        Ok(slot)
    }

    pub(super) fn mark_ple_slot_in_flight(&mut self, slot: usize, stream: &CudaStream) -> Result<()> {
        self.ple_events[slot].record(stream)?;
        self.ple_in_flight[slot] = true;
        Ok(())
    }

    pub(super) fn record_in_flight(&mut self, stream: &CudaStream) -> Result<()> {
        self.done_event.record(stream)?;
        self.in_flight = true;
        Ok(())
    }
}

/// Lightweight read-only device pointer wrapper allowing `run_layer_seq_mixer` / `run_layer_moe`
/// to operate identically on full-step `ArenaSlice` buffers and ping-pong microbatch sub-slices.
#[derive(Clone, Copy)]
pub(super) struct RawConstPtr(pub(super) *const c_void);

impl RawConstPtr {
    #[inline]
    pub(super) fn as_ptr(self) -> *const c_void {
        self.0
    }
}

/// Lightweight mutable device pointer wrapper for ping-pong microbatch sub-slices.
#[derive(Clone, Copy)]
pub(super) struct RawMutPtr(pub(super) *mut c_void);

impl RawMutPtr {
    #[inline]
    pub(super) fn as_mut_ptr(self) -> *mut c_void {
        self.0
    }

    #[inline]
    pub(super) fn as_ptr(self) -> *const c_void {
        self.0 as *const c_void
    }
}

/// Shared contiguous local FP16 `(K, V)` buffer across Microbatch A and Microbatch B on
/// single-sequence `start_pos == 0` Prefill (`T <= 16384`) so BOTH microbatches execute
/// zero-DCP local `fa2_d256` + `qsa_union_page_verify_m2_8`.
#[derive(Clone, Copy)]
pub(super) struct QsaLocalKvShare {
    pub(super) k_full: *mut c_void,
    pub(super) v_full: *mut c_void,
    pub(super) tok_offset: usize,
    pub(super) total_kv_tokens: usize,
}

/// Policy parsed from `SM75_PREFILL_PINGPONG=auto|1|0` (default `auto`: enabled on
/// `HostPinnedPipe` Prefill with `total_tokens >= 1024`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum PrefillPingPongMode {
    Auto,
    Enabled,
    Disabled,
}

pub(super) fn env_prefill_pingpong_mode() -> PrefillPingPongMode {
    static CACHED: OnceLock<PrefillPingPongMode> = OnceLock::new();
    *CACHED.get_or_init(|| {
        match std::env::var("SM75_PREFILL_PINGPONG")
            .ok()
            .as_deref()
            .map(str::trim)
            .map(str::to_ascii_lowercase)
            .as_deref()
        {
            Some("0" | "false" | "no" | "off" | "disabled") => PrefillPingPongMode::Disabled,
            Some("1" | "true" | "yes" | "on" | "enabled") => PrefillPingPongMode::Enabled,
            _ => PrefillPingPongMode::Auto,
        }
    })
}

/// Opt-in toggle for Host-Pinned Copy-Engine DCP (`SM75_HOST_PINNED_DCP=1`, default `false`
/// because `dcp_direct_a2a` beats 419 MB FP32 D2H+H2D on 10K+ QSA prefill).
#[inline(always)]
pub(super) fn env_host_pinned_dcp_enabled() -> bool {
    static CACHED: OnceLock<bool> = OnceLock::new();
    *CACHED.get_or_init(|| {
        matches!(
            std::env::var("SM75_HOST_PINNED_DCP")
                .ok()
                .as_deref()
                .map(str::trim)
                .map(str::to_ascii_lowercase)
                .as_deref(),
            Some("1" | "true" | "yes" | "on")
        )
    })
}

/// Contract C-106 v0.2.2.0 QSA 128K-1M Sparse Prefill + Causal Indexer + FP16 DCP2 toggle
/// (`SM75_QSA_PREFILL_V0220=1`, default ON).
#[inline(always)]
pub(super) fn env_qsa_prefill_v0220_enabled() -> bool {
    static CACHED: OnceLock<bool> = OnceLock::new();
    *CACHED.get_or_init(|| {
        !matches!(
            std::env::var("SM75_QSA_PREFILL_V0220")
                .ok()
                .as_deref()
                .map(str::trim)
                .map(str::to_ascii_lowercase)
                .as_deref(),
            Some("0" | "false" | "no" | "off" | "disabled")
        )
    })
}

/// Contract C-106 v0.2.2.0 HC Prefill INT8 IMMA 2-stage kernel toggle
/// (`SM75_PREFILL_HC_IMMA=1`, default ON for `M > 8 && !in_cuda_graph`).
#[inline(always)]
pub(super) fn env_prefill_hc_imma_enabled() -> bool {
    static CACHED: OnceLock<bool> = OnceLock::new();
    *CACHED.get_or_init(|| {
        !matches!(
            std::env::var("SM75_PREFILL_HC_IMMA")
                .ok()
                .as_deref()
                .map(str::trim)
                .map(str::to_ascii_lowercase)
                .as_deref(),
            Some("0" | "false" | "no" | "off" | "disabled")
        )
    })
}

/// Contract C-106 v0.2.2.0 Coarse Lossless SP4-HC policy (`SM75_PREFILL_HC_SP=auto|1|0`,
/// default `auto`: enabled for `T >= 1536` with non-blocking `submit_reduce_scatter_coarse` /
/// `submit_allgather_coarse` or BAR1-canary `p2p_push_*4_fp16`; `0` cleanly falls back to
/// proven 2-MB Full AR Ping-Pong for Gate 3 A/B comparison).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum PrefillHcSpMode {
    Auto,
    Enabled,
    Disabled,
}

#[inline(always)]
pub(super) fn env_prefill_hc_sp_mode() -> PrefillHcSpMode {
    static CACHED: OnceLock<PrefillHcSpMode> = OnceLock::new();
    *CACHED.get_or_init(|| {
        match std::env::var("SM75_PREFILL_HC_SP")
            .ok()
            .as_deref()
            .map(str::trim)
            .map(str::to_ascii_lowercase)
            .as_deref()
        {
            Some("0" | "false" | "no" | "off" | "disabled") => PrefillHcSpMode::Disabled,
            Some("1" | "true" | "yes" | "on" | "enabled") => PrefillHcSpMode::Enabled,
            _ => PrefillHcSpMode::Auto,
        }
    })
}

/// Resolve `SM75_PREFILL_HC_SP` topology policy:
/// - Explicit `"1"|"true"|"on"` -> `true` (3-MB SP4-HC)
/// - Explicit `"0"|"false"|"off"` -> `false` (2-MB Full AR Ping-Pong)
/// - Default `"auto"` -> `switch_full_mesh` (`false` on non-switch Xeon PHB/NODE where 2-MB
///   Full AR wins by +8.9% across 8K-131K; `true` on PCIe-switch full-mesh via `p2p_push_*4_fp16`!).
#[inline]
pub(super) fn resolve_prefill_hc_sp_enabled_with_mode(
    mode: PrefillHcSpMode,
    switch_full_mesh: bool,
) -> bool {
    match mode {
        PrefillHcSpMode::Enabled => true,
        PrefillHcSpMode::Disabled => false,
        PrefillHcSpMode::Auto => switch_full_mesh,
    }
}

#[inline]
pub(super) fn resolve_prefill_hc_sp_enabled(switch_full_mesh: bool) -> bool {
    resolve_prefill_hc_sp_enabled_with_mode(env_prefill_hc_sp_mode(), switch_full_mesh)
}

/// Contract C-106 Chunk-12288 & Compact SP4 Arena policy (`SM75_PREFILL_CHUNK_12K=auto|1|0`,
/// default `auto`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum PrefillChunk12kMode {
    Auto,
    Enabled,
    Disabled,
}

#[inline]
pub(super) fn parse_prefill_chunk_12k_mode_str(raw: &str) -> PrefillChunk12kMode {
    match raw.trim().to_ascii_lowercase().as_str() {
        "0" | "false" | "no" | "off" | "disabled" => PrefillChunk12kMode::Disabled,
        "1" | "true" | "yes" | "on" | "enabled" => PrefillChunk12kMode::Enabled,
        _ => PrefillChunk12kMode::Auto,
    }
}

#[inline(always)]
pub(super) fn env_prefill_chunk_12k_mode() -> PrefillChunk12kMode {
    static CACHED: OnceLock<PrefillChunk12kMode> = OnceLock::new();
    *CACHED.get_or_init(|| {
        std::env::var("SM75_PREFILL_CHUNK_12K")
            .ok()
            .as_deref()
            .map(parse_prefill_chunk_12k_mode_str)
            .unwrap_or(PrefillChunk12kMode::Auto)
    })
}

/// Resolve Chunk-12288 & Compact SP4 policy honoring CLI/config `prefill_chunk_12k_mode` FIRST
/// (`"0"` -> off, `"1"` -> on, `"auto"` -> check `SM75_PREFILL_CHUNK_12K` env, then auto-enable
/// on `tp >= 4`).
#[inline]
pub(super) fn resolve_prefill_chunk_12k_enabled_with_env(
    config_mode: &str,
    env_mode: PrefillChunk12kMode,
    tp: usize,
) -> bool {
    match parse_prefill_chunk_12k_mode_str(config_mode) {
        PrefillChunk12kMode::Disabled => false,
        PrefillChunk12kMode::Enabled => true,
        PrefillChunk12kMode::Auto => match env_mode {
            PrefillChunk12kMode::Disabled => false,
            PrefillChunk12kMode::Enabled => true,
            PrefillChunk12kMode::Auto => tp >= 4,
        },
    }
}

#[inline]
pub(super) fn resolve_prefill_chunk_12k_enabled(config_mode: &str, tp: usize) -> bool {
    resolve_prefill_chunk_12k_enabled_with_env(config_mode, env_prefill_chunk_12k_mode(), tp)
}

/// Derive `(identity, checkpoint_key)` for a Qwen4 rank's TP/DCP shard and KV dtype
/// (independent of `is_on_grid`, so `export_ssd_v5_checkpoint` and `restore_ssd_v5_checkpoint`
/// address the exact same per-rank shard without TP collisions).
/// - `rank == 0`: uses `(identity_key, checkpoint_key)` directly so `island.rs::try_restore_ssd_v5_for_request`
///   matches `store.list_checkpoints(Some(identity_key), None, max_len, "prefix")` 100% verbatim.
/// - `rank > 0`: uses deterministic 64-hex SHA-256 rank-scoped `(rank_identity, rank_key)`.

#[inline(always)]
pub(super) fn env_moe_prefill_fused_enabled() -> bool {
    static CACHED: OnceLock<bool> = OnceLock::new();
    *CACHED.get_or_init(|| {
        !matches!(
            std::env::var("SM75_MOE_PREFILL_FUSED")
                .ok()
                .as_deref()
                .map(str::trim)
                .map(str::to_ascii_lowercase)
                .as_deref(),
            Some("0" | "false" | "no" | "off" | "disabled")
        )
    })
}

/// Contract C-106 Fused MoE Prefill accumulator mode (`SM75_MOE_PREFILL_ACCUM=fp32|fp16_prescaled`,
/// default `fp32` = `SM75_MOE_PREFILL_ACCUM_FP32_EXACT` per lossless precision invariant!).
#[inline]
pub(super) fn parse_moe_prefill_accum_mode(raw: Option<&str>) -> i32 {
    match raw
        .map(str::trim)
        .map(str::to_ascii_lowercase)
        .as_deref()
    {
        Some("fp16_prescaled" | "fp16" | "1") => SM75_MOE_PREFILL_ACCUM_FP16_PRESCALED,
        _ => SM75_MOE_PREFILL_ACCUM_FP32_EXACT,
    }
}

#[inline(always)]
pub(super) fn env_moe_prefill_accum_mode() -> i32 {
    static CACHED: OnceLock<i32> = OnceLock::new();
    *CACHED.get_or_init(|| {
        let raw = std::env::var("SM75_MOE_PREFILL_ACCUM").ok();
        parse_moe_prefill_accum_mode(raw.as_deref())
    })
}

/// Contract C-401: Decode `T1A-H3`'s negative Pool 3 checkpoint sentinel (`state_slot <= -2` ->
/// `ckpt_slot = (-2 - state_slot) as usize`); returns `None` for live slots (`>= 0`) and `-1`.
#[inline]
pub(super) fn decode_pool3_ckpt_state_slot(state_slot: i32) -> Option<usize> {
    if state_slot <= QWEN4_POOL3_CKPT_STATE_SLOT_BIAS {
        let cs = (QWEN4_POOL3_CKPT_STATE_SLOT_BIAS as i64) - (state_slot as i64);
        usize::try_from(cs).ok()
    } else {
        None
    }
}

/// Pure parser for `SM75_LOCAL_INDEX_QK` (Contract C-402: default ON; `0|false|no|off|disabled`
/// opts back into legacy TP4-split + AllGather for Wave 3 A/B comparison).
#[inline]
pub(super) fn parse_local_index_qk_env(raw: Option<&str>) -> bool {
    !matches!(
        raw.map(str::trim)
            .map(str::to_ascii_lowercase)
            .as_deref(),
        Some("0" | "false" | "no" | "off" | "disabled")
    )
}

#[inline(always)]
pub(super) fn env_local_index_qk_enabled() -> bool {
    static CACHED: OnceLock<bool> = OnceLock::new();
    *CACHED.get_or_init(|| {
        parse_local_index_qk_env(std::env::var("SM75_LOCAL_INDEX_QK").ok().as_deref())
    })
}

/// Pure parser for `SM75_QSA_BQ2_MIN_VIS` (Contract C-403: default `0` = opt-in disabled so
/// 16K..131K stay on faster `Bq=4` on 56-SM Turing; set an explicit positive integer such as
/// `SM75_QSA_BQ2_MIN_VIS=12288` to enable adaptive `Bq=2`).
#[inline]
pub(super) fn parse_qsa_bq2_min_vis(raw: Option<&str>) -> Option<i32> {
    let default_opt = if DEFAULT_QSA_BQ2_MIN_VIS > 0 {
        Some(DEFAULT_QSA_BQ2_MIN_VIS)
    } else {
        None
    };
    match raw.map(str::trim) {
        None | Some("") => default_opt,
        Some(s) => {
            let lower = s.to_ascii_lowercase();
            if matches!(lower.as_str(), "0" | "false" | "no" | "off" | "disabled") {
                return None;
            }
            match lower.parse::<i32>() {
                Ok(v) if v <= 0 => None,
                Ok(v) => Some(v),
                Err(_) => default_opt,
            }
        }
    }
}

#[inline(always)]
pub(super) fn env_qsa_bq2_min_vis() -> Option<i32> {
    static CACHED: OnceLock<Option<i32>> = OnceLock::new();
    *CACHED.get_or_init(|| {
        parse_qsa_bq2_min_vis(std::env::var("SM75_QSA_BQ2_MIN_VIS").ok().as_deref())
    })
}

/// Contract C-403: 2-CTA/SM lossless `FP32_EXACT` NVFP4 MoE Prefill policy
/// (`SM75_MOE_NVFP4_2CTA_FP32=auto|1|0`, default `auto`: enable when `num_tokens >= 64` and
/// `avg_tok_per_expert <= 160`, i.e. `num_tokens <= 5120` for 256 experts / top-8).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum MoeNvfp42CtaMode {
    Auto,
    Enabled,
    Disabled,
}

#[inline]
pub(super) fn parse_moe_nvfp4_2cta_mode(raw: Option<&str>) -> MoeNvfp42CtaMode {
    match raw
        .map(str::trim)
        .map(str::to_ascii_lowercase)
        .as_deref()
    {
        Some("0" | "false" | "no" | "off" | "disabled") => MoeNvfp42CtaMode::Disabled,
        Some("1" | "true" | "yes" | "on" | "enabled" | "force") => MoeNvfp42CtaMode::Enabled,
        _ => MoeNvfp42CtaMode::Auto,
    }
}

#[inline(always)]
pub(super) fn env_moe_nvfp4_2cta_mode() -> MoeNvfp42CtaMode {
    static CACHED: OnceLock<MoeNvfp42CtaMode> = OnceLock::new();
    *CACHED.get_or_init(|| {
        parse_moe_nvfp4_2cta_mode(std::env::var("SM75_MOE_NVFP4_2CTA_FP32").ok().as_deref())
    })
}

#[inline]
pub(super) fn should_use_moe_nvfp4_2cta_fp32(
    mode: MoeNvfp42CtaMode,
    has_kernel: bool,
    accum_mode: i32,
    num_tokens: usize,
    top_k: usize,
    total_experts: usize,
) -> bool {
    if !has_kernel || accum_mode != SM75_MOE_PREFILL_ACCUM_FP32_EXACT || num_tokens == 0 {
        return false;
    }
    match mode {
        MoeNvfp42CtaMode::Disabled => false,
        MoeNvfp42CtaMode::Enabled => true,
        MoeNvfp42CtaMode::Auto => {
            num_tokens >= 64
                && num_tokens.saturating_mul(top_k.max(1))
                    <= 160usize.saturating_mul(total_experts.max(1))
        }
    }
}

/// Contract C-106 Dual-FP16 Persistent Weight Cache policy (`SM75_DUAL_FP16_CACHE=auto|1|0`).
/// Under `auto`, enabled ONLY when GPU free VRAM >= 7680 MiB (boosts NVFP4 dense projections
/// while automatically skipping tight-VRAM FP8 to protect >= 1M KV capacity!).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum DualFp16CacheMode {
    Auto,
    Enabled,
    Disabled,
}

pub(super) const DUAL_FP16_CACHE_AUTO_MIN_FREE_BYTES: usize = 7680 * 1024 * 1024;

#[inline(always)]
pub(super) fn env_dual_fp16_cache_mode() -> DualFp16CacheMode {
    static CACHED: OnceLock<DualFp16CacheMode> = OnceLock::new();
    *CACHED.get_or_init(|| {
        match std::env::var("SM75_DUAL_FP16_CACHE")
            .ok()
            .as_deref()
            .map(str::trim)
            .map(str::to_ascii_lowercase)
            .as_deref()
        {
            Some("0" | "false" | "no" | "off" | "disabled") => DualFp16CacheMode::Disabled,
            Some("1" | "true" | "yes" | "on" | "enabled") => DualFp16CacheMode::Enabled,
            _ => DualFp16CacheMode::Auto,
        }
    })
}

#[inline]
pub(super) fn should_enable_dual_fp16_cache(mode: DualFp16CacheMode, free_vram_bytes: usize) -> bool {
    should_enable_dual_fp16_cache_with_min(
        mode,
        free_vram_bytes,
        DUAL_FP16_CACHE_AUTO_MIN_FREE_BYTES,
    )
}

#[inline]
pub(super) fn should_enable_dual_fp16_cache_with_min(
    mode: DualFp16CacheMode,
    free_vram_bytes: usize,
    auto_min_free_bytes: usize,
) -> bool {
    match mode {
        DualFp16CacheMode::Enabled => true,
        DualFp16CacheMode::Disabled => false,
        DualFp16CacheMode::Auto => free_vram_bytes >= auto_min_free_bytes,
    }
}

/// Contract C-106 Fused GDN Conv1D + Split + L2Norm Prefill toggle (`SM75_GDN_FUSED_CONV_L2=1`, default ON).

/// ~89 ms / 12K tokens across GDN/QSA dense projections, so default remains cublasLt INT8 TC.
#[inline]
pub(super) fn parse_dense_int8_fused_prefill_env(val: Option<&str>) -> bool {
    matches!(
        val.map(str::trim)
            .map(str::to_ascii_lowercase)
            .as_deref(),
        Some("1" | "true" | "yes" | "on" | "enabled")
    )
}

/// Contract C-201.3 Fused Dense Prefill INT8-g128 -> FP16 GEMM toggle
/// (`SM75_DENSE_INT8_FUSED_PREFILL=1`, default OFF / opt-in; strictly gated on
/// `!in_cuda_graph && has_prefill`).
#[inline(always)]
pub(super) fn env_dense_int8_fused_prefill_enabled() -> bool {
    static CACHED: OnceLock<bool> = OnceLock::new();
    *CACHED.get_or_init(|| {
        parse_dense_int8_fused_prefill_env(
            std::env::var("SM75_DENSE_INT8_FUSED_PREFILL").ok().as_deref(),
        )
    })
}

/// Contract C-202 empirical topology gate for 2-MB C-202 Prefill AllReduce backends:
/// - Explicit `SM75_PREFILL_AR_ROUTE=direct_p2p|hier_p2p|host_pinned_async` activates C-202
///   whenever `tp in {2, 4, 8}` and `p2p_dma_mode != Disabled`.
/// - `PrefillArRoute::Auto` activates C-202 probing ONLY on PCIe Switch full-mesh hosts
///   (`switch_full_mesh == true`). On non-Switch hosts (`!switch_full_mesh`), returns `false`
///   so 2-MB Ping-Pong retains the proven 16-chunk pipelined `HostPinnedAllReduceState`
///   (`D2H<->AVX2<->H2D` streaming overlap).
#[allow(dead_code)]
#[inline]
pub(super) fn should_enable_c202_prefill_ar(
    tp: usize,
    p2p_dma_mode: P2pDmaMode,
    requested_route: PrefillArRoute,
    switch_full_mesh: bool,
) -> bool {
    tp > 1
        && matches!(tp, 2 | 4 | 8)
        && !matches!(p2p_dma_mode, P2pDmaMode::Disabled)
        && (switch_full_mesh || requested_route != PrefillArRoute::Auto)
}

/// Compute causal-area-balanced TP row split bounds (`len == tp + 1`, 16-row aligned):
/// `cut(r) = round(sqrt(p^2 + (r+1)/tp * total_work) - p)` where `total_work = (p + rows)^2 - p^2`.
/// Equalizes causal trapezoid attention/indexer FLOPs across all `tp` GPUs (e.g. 4x balanced at 4K-1M).
pub(super) fn compute_causal_area_tp_row_bounds(
    score_rows: usize,
    prefix_len: usize,
    tp: usize,
) -> Vec<usize> {
    let tp_n = tp.max(1);
    let mut bounds = vec![0usize; tp_n + 1];
    bounds[tp_n] = score_rows;
    if score_rows == 0 || tp_n == 1 {
        return bounds;
    }
    let p_f = prefix_len as f64;
    let rows_f = score_rows as f64;
    let total_work = (p_f + rows_f) * (p_f + rows_f) - p_f * p_f;
    let mut prev = 0usize;
    for r in 0..(tp_n - 1) {
        let frac = ((r + 1) as f64) / (tp_n as f64);
        let raw_cut = (p_f * p_f + frac * total_work).sqrt() - p_f;
        let rounded = raw_cut.round().max(0.0) as usize;
        // Align to 16 rows (matching QSA indexer TQ=16 tile) while preserving monotonic bounds.
        let aligned = ((rounded + 8) / 16) * 16;
        let clamped = aligned.clamp(prev, score_rows);
        bounds[r + 1] = clamped;
        prev = clamped;
    }
    bounds
}

/// Opt-in fused Prefill `hc_up_gate_mix_gemv_w8a16(..., split_k = -1)` toggle
/// (`SM75_PREFILL_HC_UP_FUSED=1` enables for A/B; default `false` because Humming INT8 2x IMMA
/// `w_up` + `hc_gate_mix_fp16` is ~20 ms faster per 5120-tok chunk than W8A16 FP16 `m16n8k8`).
#[inline(always)]
pub(super) fn env_prefill_hc_up_fused() -> bool {
    static CACHED: OnceLock<bool> = OnceLock::new();
    *CACHED.get_or_init(|| {
        matches!(
            std::env::var("SM75_PREFILL_HC_UP_FUSED")
                .ok()
                .as_deref()
                .map(str::trim)
                .map(str::to_ascii_lowercase)
                .as_deref(),
            Some("1" | "true" | "yes" | "on")
        )
    })
}

/// Optional A/B override for QSA Prefill union group size when `max_vis > 6144`
/// (`SM75_QSA_PREFILL_UNION_LONG_G=1|2|4`, default `1` = `qsa_paged_wmma` packing all 8 DCP Q
/// heads into 1 CTA with zero union explosion!).
#[inline(always)]
pub(super) fn env_qsa_prefill_union_long_g() -> i32 {
    static CACHED: OnceLock<i32> = OnceLock::new();
    *CACHED.get_or_init(|| {
        std::env::var("SM75_QSA_PREFILL_UNION_LONG_G")
            .ok()
            .and_then(|v| v.trim().parse::<i32>().ok())
            .filter(|&g| (1..=8).contains(&g))
            .unwrap_or(1)
    })
}

/// Maximum visible context length for 8-query QSA union-page Prefill attention (`group = 8`).
/// Above `6144`, scattered top-512 pages across queries explode union size (2-head CTA union is
/// 4x slower than 8-head `qsa_paged_wmma` on 10K-15K); defaulting to `group = 1` keeps 10K+ fast!
pub(super) const QSA_PREFILL_UNION_M8_MAX_VIS: i32 = 6144;

#[inline]
pub(super) fn select_qsa_prefill_union_group(max_vis: i32, rows: i32, long_g_override: i32) -> i32 {
    if rows < 2 {
        return 1;
    }
    if max_vis <= QSA_PREFILL_UNION_M8_MAX_VIS {
        rows.min(8)
    } else if (2..=8).contains(&long_g_override) {
        rows.min(long_g_override)
    } else {
        1
    }
}

/// One contiguous microbatch slice inside a 2- or 3-microbatch overlapped Prefill pipeline.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct PrefillMicrobatchSpec {
    pub(super) tok_start: usize,
    pub(super) tok_len: usize,
    pub(super) seq_start: usize,
    pub(super) seq_count: usize,
    /// Local cumulative sequence lengths (`len == seq_count + 1`) when a packed multi-sequence
    /// batch is split at arbitrary token boundaries (`is_seq_split == false && seq_count >= 1`).
    pub(super) local_cu_seqlens: Vec<i32>,
    /// Per-local-sequence flag: `true` if this microbatch starts mid-sequence (continuation of a
    /// sequence already partially processed by an earlier microbatch in the same step).
    pub(super) seq_is_continuation: Vec<bool>,
    pub(super) mid_ckpt_rel: Vec<i32>,
    pub(super) mid_ckpt_slot: Vec<i32>,
}

/// Deterministic 3-microbatch (when `prefer_3mb && total_tokens >= 1536`, unlocking Single-Stream
/// HC-SP with 64-aligned `t0, t1` preserving GDN WY chunking + Pool-3 mid-chunk checkpoints +
/// `tp in {2,4,8}` alignment!) or 2-microbatch (Full-Token AR fallback) Prefill split.
/// Supports both sequence-boundary splits and arbitrary 64-aligned token-boundary balanced splits
/// across heterogeneous multi-sequence packed batches.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct PrefillPingPongPlan {
    pub(super) is_seq_split: bool,
    pub(super) mbs: Vec<PrefillMicrobatchSpec>,
}

/// Helper: build arbitrary token-boundary microbatches `spans = [(tok_start, tok_len), ...]`
/// across a packed multi-sequence batch `h_cu_seqlens`, ensuring every mid-chunk Pool3 checkpoint
/// lands strictly inside a single microbatch with valid relative offset.
pub(super) fn build_multi_seq_token_boundary_plan(
    spans: &[(usize, usize)],
    num_seqs: usize,
    h_cu_seqlens: &[i32],
    h_mid_ckpt_rel_offsets: &[i32],
    h_mid_ckpt_slots: &[i32],
) -> Option<PrefillPingPongPlan> {
    if spans.len() < 2 || h_cu_seqlens.len() < num_seqs + 1 {
        return None;
    }
    let mut mbs = Vec::with_capacity(spans.len());
    for &(mb_s, mb_len) in spans {
        if mb_len == 0 {
            return None;
        }
        let mb_e = mb_s + mb_len;
        let mut first_seq: Option<usize> = None;
        let mut last_seq = 0usize;
        let mut local_cu = vec![0i32];
        let mut seq_is_cont = Vec::new();
        let mut mid_rel = Vec::new();
        let mut mid_slot = Vec::new();
        for s in 0..num_seqs {
            let ss = h_cu_seqlens[s] as usize;
            let se = h_cu_seqlens[s + 1] as usize;
            let ov_s = ss.max(mb_s);
            let ov_e = se.min(mb_e);
            if ov_e <= ov_s {
                continue;
            }
            if first_seq.is_none() {
                first_seq = Some(s);
            }
            last_seq = s;
            let cur_len = (ov_e - ov_s) as i32;
            let prev_cu = *local_cu.last().unwrap();
            local_cu.push(prev_cu + cur_len);
            let is_cont = ov_s > ss;
            seq_is_cont.push(is_cont);

            let rel = h_mid_ckpt_rel_offsets.get(s).copied().unwrap_or(-1);
            let cslot = h_mid_ckpt_slots.get(s).copied().unwrap_or(-1);
            if rel > 0 && cslot >= 0 {
                let ckpt_global = ss + (rel as usize);
                if ckpt_global == mb_s || ckpt_global == mb_e {
                    // Never land a mid-chunk Pool3 checkpoint directly on an MB boundary.
                    return None;
                }
                if ckpt_global > ov_s && ckpt_global < ov_e {
                    let local_rel = (ckpt_global - ov_s) as i32;
                    // Preserve GDN WY chunk64 alignment when mid-chunk checkpoint is active.
                    if (rel % 64) == 0 && (local_rel % 64) != 0 {
                        return None;
                    }
                    mid_rel.push(local_rel);
                    mid_slot.push(cslot);
                } else {
                    mid_rel.push(-1);
                    mid_slot.push(-1);
                }
            } else {
                mid_rel.push(-1);
                mid_slot.push(-1);
            }
        }
        let seq_start = first_seq?;
        let seq_count = last_seq - seq_start + 1;
        if *local_cu.last().unwrap() as usize != mb_len || local_cu.len() != seq_count + 1 {
            return None;
        }
        mbs.push(PrefillMicrobatchSpec {
            tok_start: mb_s,
            tok_len: mb_len,
            seq_start,
            seq_count,
            local_cu_seqlens: local_cu,
            seq_is_continuation: seq_is_cont,
            mid_ckpt_rel: mid_rel,
            mid_ckpt_slot: mid_slot,
        });
    }
    Some(PrefillPingPongPlan {
        is_seq_split: false,
        mbs,
    })
}

pub(super) fn plan_prefill_pingpong_split(
    total_tokens: usize,
    num_seqs: usize,
    tp: usize,
    prefer_3mb: bool,
    h_cu_seqlens: &[i32],
    h_mid_ckpt_rel_offsets: &[i32],
    h_mid_ckpt_slots: &[i32],
) -> Option<PrefillPingPongPlan> {
    if total_tokens < 1024 || num_seqs == 0 {
        return None;
    }
    let tp_align = tp.max(1);
    if num_seqs == 1 {
        let rel = h_mid_ckpt_rel_offsets.first().copied().unwrap_or(-1);
        let cslot = h_mid_ckpt_slots.first().copied().unwrap_or(-1);
        let has_valid_ckpt = rel > 0 && cslot >= 0 && (rel as usize) < total_tokens;

        // 3-Microbatch 64-aligned split (`total_tokens >= 1536` & `prefer_3mb`):
        // aligns `t0` & `t1` to 64 (multiple of `kBT=64` GDN WY chunk AND `tp in {2,4,8}`),
        // nudging `t0` or `t1` by +/-64 if `rel` lands exactly on a split boundary so
        // `0 < local_rel < tok_len` and `local_rel % 64 == 0` strictly hold!
        if prefer_3mb && total_tokens >= 1536 {
            let mut t0 = ((total_tokens / 3) & !63usize).max(64);
            let mut t1 = (((total_tokens.saturating_sub(t0)) / 2) & !63usize).max(64);
            let mut t2 = total_tokens.saturating_sub(t0 + t1);
            if has_valid_ckpt {
                let rel_u = rel as usize;
                if rel_u == t0 {
                    if t1 >= 256 + 64 {
                        t0 += 64;
                        t1 -= 64;
                    } else if t0 >= 256 + 64 {
                        t0 -= 64;
                        t1 += 64;
                    }
                }
                if rel_u == t0 + t1 {
                    if t2 >= 256 + 64 {
                        t1 += 64;
                        t2 -= 64;
                    } else if t1 >= 256 + 64 {
                        t1 -= 64;
                        t2 += 64;
                    }
                }
            }
            if t0 >= 256
                && t1 >= 256
                && t2 >= 256
                && t0 % tp_align == 0
                && t1 % tp_align == 0
                && (!has_valid_ckpt || ((rel as usize) != t0 && (rel as usize) != t0 + t1))
            {
                let spans = [(0usize, t0), (t0, t1), (t0 + t1, t2)];
                let mbs = spans
                    .into_iter()
                    .enumerate()
                    .map(|(idx, (tok_start, tok_len))| {
                        let (mid_ckpt_rel, mid_ckpt_slot) = if has_valid_ckpt
                            && (rel as usize) > tok_start
                            && (rel as usize) < tok_start + tok_len
                        {
                            (vec![rel - (tok_start as i32)], vec![cslot])
                        } else {
                            (vec![-1], vec![-1])
                        };
                        PrefillMicrobatchSpec {
                            tok_start,
                            tok_len,
                            seq_start: 0,
                            seq_count: 1,
                            local_cu_seqlens: vec![0, tok_len as i32],
                            seq_is_continuation: vec![idx > 0],
                            mid_ckpt_rel,
                            mid_ckpt_slot,
                        }
                    })
                    .collect();
                return Some(PrefillPingPongPlan {
                    is_seq_split: false,
                    mbs,
                });
            }
        }

        // 2-Microbatch 64-aligned split (`SM75_PREFILL_HC_SP=0`, `T in 1024..1536`, or MTP4).
        let mut t_a = ((total_tokens / 2) & !63usize).max(64);
        if has_valid_ckpt && (rel as usize) == t_a {
            if t_a + 64 + 256 <= total_tokens {
                t_a += 64;
            } else if t_a >= 64 + 256 {
                t_a -= 64;
            } else {
                return None;
            }
        }
        let t_b = total_tokens.saturating_sub(t_a);
        if t_a < 256 || t_b < 256 {
            return None;
        }
        let (rel_a, slot_a, rel_b, slot_b) = if has_valid_ckpt {
            if (rel as usize) < t_a {
                (vec![rel], vec![cslot], vec![-1], vec![-1])
            } else {
                (vec![-1], vec![-1], vec![rel - (t_a as i32)], vec![cslot])
            }
        } else {
            (vec![-1], vec![-1], vec![-1], vec![-1])
        };
        return Some(PrefillPingPongPlan {
            is_seq_split: false,
            mbs: vec![
                PrefillMicrobatchSpec {
                    tok_start: 0,
                    tok_len: t_a,
                    seq_start: 0,
                    seq_count: 1,
                    local_cu_seqlens: vec![0, t_a as i32],
                    seq_is_continuation: vec![false],
                    mid_ckpt_rel: rel_a,
                    mid_ckpt_slot: slot_a,
                },
                PrefillMicrobatchSpec {
                    tok_start: t_a,
                    tok_len: t_b,
                    seq_start: 0,
                    seq_count: 1,
                    local_cu_seqlens: vec![0, t_b as i32],
                    seq_is_continuation: vec![true],
                    mid_ckpt_rel: rel_b,
                    mid_ckpt_slot: slot_b,
                },
            ],
        });
    }

    // Multi-sequence: prefer a `tp`-aligned 3-way sequence split when `prefer_3mb && num_seqs >= 3`
    // and reasonably balanced (`max_mb <= 55%` of total tokens) so 3-MB HC-SP runs directly on `C=4`.
    if prefer_3mb && total_tokens >= 1536 && num_seqs >= 3 {
        let mut best_pair: Option<(usize, usize)> = None;
        let mut best_max = usize::MAX;
        for s1 in 1..num_seqs.saturating_sub(1) {
            let l0 = h_cu_seqlens[s1] as usize;
            if l0 < 256 || (l0 % tp_align) != 0 {
                continue;
            }
            for s2 in (s1 + 1)..num_seqs {
                let l1 = (h_cu_seqlens[s2] as usize).saturating_sub(l0);
                let l2 = total_tokens.saturating_sub(h_cu_seqlens[s2] as usize);
                if l1 < 256 || l2 < 256 || (l1 % tp_align) != 0 {
                    continue;
                }
                let mx = l0.max(l1).max(l2);
                if mx < best_max {
                    best_max = mx;
                    best_pair = Some((s1, s2));
                }
            }
        }
        if let Some((s1, s2)) = best_pair {
            if best_max * 100 <= total_tokens * 55 {
                let ranges = [(0usize, s1), (s1, s2), (s2, num_seqs)];
                let mbs = ranges
                    .into_iter()
                    .map(|(sa, sb)| {
                        let tok_start = h_cu_seqlens[sa] as usize;
                        let tok_end = h_cu_seqlens[sb] as usize;
                        let local_cu: Vec<i32> = h_cu_seqlens[sa..=sb]
                            .iter()
                            .map(|&c| c - (tok_start as i32))
                            .collect();
                        PrefillMicrobatchSpec {
                            tok_start,
                            tok_len: tok_end.saturating_sub(tok_start),
                            seq_start: sa,
                            seq_count: sb - sa,
                            local_cu_seqlens: local_cu,
                            seq_is_continuation: vec![false; sb - sa],
                            mid_ckpt_rel: h_mid_ckpt_rel_offsets.get(sa..sb).unwrap_or(&[]).to_vec(),
                            mid_ckpt_slot: h_mid_ckpt_slots.get(sa..sb).unwrap_or(&[]).to_vec(),
                        }
                    })
                    .collect();
                return Some(PrefillPingPongPlan {
                    is_seq_split: true,
                    mbs,
                });
            }
        }
    }

    // Balanced 2-way sequence split when sequences divide cleanly within 60/40 balance.
    let mut best_s = 0usize;
    let mut best_diff = usize::MAX;
    let half = total_tokens / 2;
    for s in 1..num_seqs {
        let ta = h_cu_seqlens[s] as usize;
        let diff = ta.abs_diff(half);
        if diff < best_diff {
            best_diff = diff;
            best_s = s;
        }
    }
    if best_s > 0 && best_s < num_seqs {
        let t_a = h_cu_seqlens[best_s] as usize;
        let t_b = total_tokens.saturating_sub(t_a);
        if t_a >= 256 && t_b >= 256 && t_a.max(t_b) * 10 <= total_tokens * 6 {
            let cu_a: Vec<i32> = h_cu_seqlens[0..=best_s].to_vec();
            let cu_b: Vec<i32> = h_cu_seqlens[best_s..=num_seqs]
                .iter()
                .map(|&c| c - (t_a as i32))
                .collect();
            let mbs = vec![
                PrefillMicrobatchSpec {
                    tok_start: 0,
                    tok_len: t_a,
                    seq_start: 0,
                    seq_count: best_s,
                    local_cu_seqlens: cu_a,
                    seq_is_continuation: vec![false; best_s],
                    mid_ckpt_rel: h_mid_ckpt_rel_offsets.get(..best_s).unwrap_or(&[]).to_vec(),
                    mid_ckpt_slot: h_mid_ckpt_slots.get(..best_s).unwrap_or(&[]).to_vec(),
                },
                PrefillMicrobatchSpec {
                    tok_start: t_a,
                    tok_len: t_b,
                    seq_start: best_s,
                    seq_count: num_seqs - best_s,
                    local_cu_seqlens: cu_b,
                    seq_is_continuation: vec![false; num_seqs - best_s],
                    mid_ckpt_rel: h_mid_ckpt_rel_offsets
                        .get(best_s..num_seqs)
                        .unwrap_or(&[])
                        .to_vec(),
                    mid_ckpt_slot: h_mid_ckpt_slots
                        .get(best_s..num_seqs)
                        .unwrap_or(&[])
                        .to_vec(),
                },
            ];
            return Some(PrefillPingPongPlan {
                is_seq_split: true,
                mbs,
            });
        }
    }

    // Contract C-106: Arbitrary 64-aligned token-boundary balanced split for heterogeneous
    // multi-sequence packed batches (e.g., 1 long 10K prompt + short prompts) so ping-pong
    // & 3-MB SP4-HC stay balanced even when no clean sequence-boundary cut exists!
    if prefer_3mb && total_tokens >= 1536 {
        let t0 = ((total_tokens / 3) & !63usize).max(64);
        let t1 = (((total_tokens.saturating_sub(t0)) / 2) & !63usize).max(64);
        let t2 = total_tokens.saturating_sub(t0 + t1);
        if t0 >= 256 && t1 >= 256 && t2 >= 256 && t0 % tp_align == 0 && t1 % tp_align == 0 {
            if let Some(plan) = build_multi_seq_token_boundary_plan(
                &[(0, t0), (t0, t1), (t0 + t1, t2)],
                num_seqs,
                h_cu_seqlens,
                h_mid_ckpt_rel_offsets,
                h_mid_ckpt_slots,
            ) {
                return Some(plan);
            }
        }
    }
    let t_a = ((total_tokens / 2) & !63usize).max(64);
    let t_b = total_tokens.saturating_sub(t_a);
    if t_a >= 256 && t_b >= 256 {
        if let Some(plan) = build_multi_seq_token_boundary_plan(
            &[(0, t_a), (t_a, t_b)],
            num_seqs,
            h_cu_seqlens,
            h_mid_ckpt_rel_offsets,
            h_mid_ckpt_slots,
        ) {
            return Some(plan);
        }
    }
    None
}

/// Native block-scaled FP8 E4M3FN dense weight (`128x128` block scales) for SM75 SMEM-Swizzle

pub(super) type NativeFp8DenseKey = (usize, u8);
pub(super) const FP8_DENSE_GDN_QKV: u8 = 0;
pub(super) const FP8_DENSE_GDN_Z: u8 = 1;
pub(super) const FP8_DENSE_GDN_OUT: u8 = 2;
pub(super) const FP8_DENSE_QSA_Q: u8 = 3;
pub(super) const FP8_DENSE_QSA_K: u8 = 4;
pub(super) const FP8_DENSE_QSA_V: u8 = 5;
pub(super) const FP8_DENSE_QSA_O: u8 = 6;
pub(super) const FP8_DENSE_SH_W13: u8 = 7;
pub(super) const FP8_DENSE_SH_W2: u8 = 8;
pub(super) const FP8_DENSE_GDN_QKVZ: u8 = 9;
/// HMMA 8-row-aligned in-memory row stride for fused `router_gate [256, 2048] + shared_expert_gate [1, 2048]`
/// (`257` -> `264`, zero-padded in GPU memory while keeping `.sm75pack` v2 strictly `[257, 2048]`).
pub(super) const QWEN4_ROUTER_SG_PADDED_N: usize = 264;

/// Execution slice selector for `run_transformer_gpu` enabling Zero-Bubble Split-Verify L0 / L1..39
/// with zero duplication of the 40-layer transformer loop.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum TransformerStage {
    Full,
    EmbedAndLayer0,
    Layers1ToEnd,
}

#[derive(Clone, Copy)]
pub(super) struct StepView {
    pub(super) total_tokens: usize,
    pub(super) num_seqs: usize,
    pub(super) max_seq_tokens: usize,
    pub(super) table_width: usize,
    pub(super) max_vis: i32,
    pub(super) sel_width: i32,
    pub(super) uniform_seq_len: bool,
    pub(super) is_all_single_token: bool,
    pub(super) is_spec_verify: bool,
    pub(super) has_prefill: bool,
    pub(super) in_cuda_graph: bool,
    pub(super) use_hc_sp: bool,
    pub(super) compute_lm_head: bool,
    pub(super) lm_head_all_rows: bool,
    pub(super) use_topk_extract: bool,
    pub(super) compute_lse: bool,
    pub(super) extract_k: usize,
    pub(super) d_token_ids: *const i32,
    pub(super) d_positions: *const i32,
    pub(super) d_positions_i64: *const i64,
    /// RoPE-only I32 positions (`(pos + mrope_position_delta).max(0)`); aliases `d_positions` on pure-text eager steps.
    pub(super) d_rope_positions: *const i32,
    /// Optional RoPE-only I64 positions for `sm75_qsa_compress_store_fp16` arg 3 (3D MRoPE T-axis on
    /// multimodal prefill, `(pos + delta).max(0)` on multimodal decode / Decode CUDA Graphs, `NULL` on pure-text eager).
    pub(super) d_rope_positions_i64: *const i64,
    pub(super) d_slot_mapping: *const i64,
    pub(super) d_dcp_slot_mapping: *const i64,
    pub(super) d_cu_seqlens: *const i32,
    pub(super) d_state_indices: *const i32,
    pub(super) d_prev_accepted_slots: *const i32,
    pub(super) d_token_to_req: *const i32,
    pub(super) d_token_vis_lens: *const i32,
    pub(super) d_visible_blocks: *const i32,
    pub(super) d_block_table: *const i32,
    pub(super) d_ple_emb: *const c_void,
    pub(super) d_dflash_aux: *mut c_void,
    pub(super) d_mtp_multi_hidden: *mut c_void,
    pub(super) d_out_ids: *mut i32,
    pub(super) d_out_vals: *mut f32,
    pub(super) d_out_topk_ids: *mut i32,
    pub(super) d_out_topk_vals: *mut f32,
    pub(super) d_lse_max: *mut f32,
    pub(super) d_lse_sum_exp: *mut f32,
    pub(super) d_penalty_token_ids: *const i32,
    pub(super) d_penalty_lens: *const i32,
    pub(super) d_rep_penalties: *const f32,
    pub(super) max_penalty_len: i32,
    /// Optional 3D Interleaved-MRoPE positions `[3, total_tokens]` I32 (null on pure-text steps).
    pub(super) d_mrope_pos_3d: *const i32,
    /// Optional 3D Interleaved-MRoPE cos/sin table `[max_pos, rotary_dim]` FP32 (null on pure-text steps).
    pub(super) d_mrope_cos_sin: *const f32,
}

pub(super) struct EagerHostMeta<'a> {
    pub(super) plan: &'a StepPlan,
    /// Base sequence index into `plan.sequences` (`0` on full batch, `s_mid` on multi-seq microbatch B).
    pub(super) seq_offset: usize,
    pub(super) h_cu_seqlens: &'a [i32],
    pub(super) h_state_indices: &'a [i32],
    pub(super) h_prev_accepted_slots: &'a [i32],
    pub(super) h_seq_max_vis: &'a [i32],
    pub(super) h_token_vis_lens: &'a [i32],
    /// Relative mid-chunk Pool3 checkpoint offsets (`1..seq_len`, or `-1` if no mid-chunk export).
    pub(super) h_mid_ckpt_rel_offsets: &'a [i32],
    /// Destination GPU Pool3 `ckpt_slot` per sequence (`-1` if no mid-chunk export).
    pub(super) h_mid_ckpt_slots: &'a [i32],
}


/// Matches `KvCacheManager::logical_page_size()` and `QsaPagedKvPool::compressed_k_cache`
/// (`comp_page_size = logical_page_size / 4`) with strict 1:1 `seq.block_table` indexing.
#[inline]
pub(super) fn q4_logical_page_size(dcp: usize) -> usize {
    QWEN4_QSA_PAGE_SIZE * dcp.max(1)
}

/// Compute DCP-interleaved KV physical slot (`cp_interleave = 1`):
/// - `pos < 0` -> `-1` (skip KV store, never OOB).
/// - `dcp <= 1` -> `global_slot`.
/// - `dcp > 1` -> token at logical `pos` stores on rank `pos % dcp == dcp_rank` at
///   `local_pos = pos / dcp`, indexing `block_table[local_pos / 16]` == `block_table[pos / (16 * dcp)]`,
///   with intra-page offset `local_pos % 16`; returns `-1` for other ranks or missing/negative blocks.
#[inline]
pub(super) fn compute_q4_dcp_slot(
    dcp: usize,
    dcp_rank: usize,
    block_table: &[i32],
    pos: i32,
    global_slot: i64,
) -> i64 {
    if pos < 0 {
        return -1;
    }
    if dcp <= 1 {
        return global_slot;
    }
    let u_pos = pos as usize;
    if u_pos % dcp != dcp_rank {
        return -1;
    }
    let local_pos = u_pos / dcp;
    let local_blk = local_pos / QWEN4_QSA_PAGE_SIZE;
    let local_off = local_pos % QWEN4_QSA_PAGE_SIZE;
    match block_table.get(local_blk).copied() {
        Some(phys) if phys >= 0 => {
            (phys as i64) * (QWEN4_QSA_PAGE_SIZE as i64) + (local_off as i64)
        }
        _ => -1,
    }
}

/// Decide whether `forward_step` should restore a committed Pool3 checkpoint into `slot`
/// (fallback path when `execute_pool3_ops(Restore)` has not already switched `slot_owner`).
/// Guards against wiping state during multi-chunk prefill continuation (`slot_owner == Some(seq_id)`)
/// or misinterpreting a forward-export `ckpt_slot` (`ckpt_offset > start_pos`) as a restore source.
#[inline]
pub(super) fn should_restore_pool3_in_forward_step(
    slot_owner: Option<SeqId>,
    seq_id: SeqId,
    start_pos: u32,
    ckpt_slot: i32,
    ckpt_offset: i32,
    has_committed_at_start: bool,
) -> bool {
    start_pos > 0
        && ckpt_slot >= 0
        && slot_owner != Some(seq_id)
        && (ckpt_offset <= 0 || ckpt_offset == start_pos as i32)
        && has_committed_at_start
}


/// Shared Qwen4 static INT8 activation quantization scratch + FP32 HC Split-K partial buffer,
/// consolidated onto [`crate::common::gemm::HcInt8ActScratch`] (`Deref<Target = Int8ActScratch>`).
pub(super) type Int8ActScratch = crate::common::gemm::HcInt8ActScratch;

/// Allocate Qwen4's [`crate::common::gemm::HcInt8ActScratch`] with exact capacity clamping
/// (`<= 16.6 MiB/GPU`, `48 B` when FP16-only) and fixed-address `hc_down_partial` (64 KiB when
/// HC INT8 is active).
pub(super) fn allocate_qwen4_int8_act_scratch(
    runtime: &Arc<CudaRuntime>,
    need_w8a8: bool,
    need_hc_partial: bool,
    max_bt: usize,
) -> Result<crate::common::gemm::HcInt8ActScratch> {
    let hc_partial_bytes = if need_hc_partial {
        QWEN4_HC_DECODE_SPLIT_K * QWEN4_HC_DECODE_PARTIAL_MAX_M * QWEN4_HC_LOWRANK * 4
    } else {
        16
    };
    let cap_elems_req = if need_w8a8 {
        max_bt
            .saturating_mul(QWEN4_HIDDEN_SIZE)
            .max(MAX_DECODE_GRAPH_TOKENS * QWEN4_HC_HIDDEN)
    } else {
        0
    };
    crate::common::gemm::HcInt8ActScratch::allocate(
        runtime,
        need_w8a8,
        cap_elems_req,
        hc_partial_bytes,
    )
}

impl super::forward::Qwen4FullGpuRunner {
    /// Resolved live v0.2.2-beta9/beta11 prefill fast-path flags reflecting both config
    /// policy and actual loaded AOT kernels / GPU allocations.
    #[inline]
    pub(super) fn active_prefill_fast_paths(&self) -> sm75_core::metrics::PrefillFastPathFlags {
        let qsa_indexer_i8 =
            self.qsa_indexer_dtype == sm75_core::config::QsaIndexerDType::Int8;
        let hc_int8_imma = self.config.dense_quant == sm75_core::DenseQuantMode::Int8Group128
            && self.has_hc_fused_int8
            && self.aot.has_hc_prefill_imma()
            && env_prefill_hc_imma_enabled();
        let prefill_ar_i8 = self.tp > 1
            && self.prefill_ar_dtype == sm75_core::config::PrefillArDType::Int8
            && !self.prefill_ar_force_fp16
            && ((self.c202_prefill_ar.is_some()
                && crate::common::comm::has_p2p_int8_ar_aot_symbols())
                || (self.prefill_p2p.as_ref().is_some_and(|p| p.push_sp4_ok)
                    && self.aot.has_p2p_push_sp4_int8_g128()));
        sm75_core::metrics::PrefillFastPathFlags {
            hc_fp16_fused: self.beta9_hc_fp16_fused && self.aot.has_hc_prefill_fp16(),
            qsa_rev32k: if qsa_indexer_i8 {
                self.aot.has_qsa_indexer_rev32k_int8_soa()
            } else {
                self.beta9_qsa_rev32k && self.aot.has_qsa_indexer_rev32k()
            },
            split_index_qk: self.beta9_split_index_qk,
            moe_gdn_strided: self.beta9_moe_gdn_strided && self.aot.has_beta9_moe_gdn_strided(),
            async_ag_i32: self.beta9_async_ag_i32,
            fp8_half_ring: self.fp8_half_ring.is_some(),
            sp4_l0_ple: self.beta9_sp4_l0_ple && self.tp > 1,
            hc_int8_imma,
            prefill_ar_i8,
            qsa_indexer_i8,
            moe_fp16_prescaled: self.moe_prefill_accum_mode
                == SM75_MOE_PREFILL_ACCUM_FP16_PRESCALED,
        }
    }
}

/// Compute unlocked GPU KV pool block count (`num_kv_blocks = max_fit_blocks`, Wave R1-B.2 Upgrade 4)
/// and DCP-aware `per_seq_blocks` for validation/logging.
/// Preserves `.max(16)` safety floor and leaves `--max-model-len -1` auto-adaptation intact.
#[inline]
pub(super) fn compute_kv_pool_blocks(
    kv_budget_bytes: usize,
    per_block_all_layers: usize,
    max_model_len: i64,
    dcp: usize,
) -> (usize, usize) {
    let max_fit_blocks = (kv_budget_bytes / per_block_all_layers).max(16);
    let tokens_per_block = QWEN4_QSA_PAGE_SIZE * dcp.max(1);
    let per_seq_blocks = if max_model_len > 0 {
        (max_model_len as usize).div_ceil(tokens_per_block)
    } else {
        0
    };
    (max_fit_blocks, per_seq_blocks)
}

/// Compute M-dimension chunk rows fitting inside static `Int8ActScratch` (`cap_elems`),
/// aligned down to 64 when `>= 64` for Humming SM75 `block_m=64` Tensor Core efficiency.

/// (`T >= 32`: QKV / O / Shared Expert / GDN). Default ON; uses the unified
/// `context::env_int8_cublaslt_prefill_override()` parser so `SM75_INT8_CUBLASLT_PREFILL=1/0`
/// has identical semantics across `context.rs` and `qwen4_full.rs` (zero polarity conflict!).
#[inline(always)]
pub(super) fn env_qwen4_int8_cublaslt_enabled() -> bool {
    static CACHED: OnceLock<bool> = OnceLock::new();
    *CACHED.get_or_init(|| {
        if let Ok(v) = std::env::var("SM75_QWEN4_INT8_CUBLASLT") {
            if let Some(flag) = crate::context::parse_int8_cublaslt_prefill_override_str(Some(&v)) {
                return flag;
            }
        }
        crate::context::env_int8_cublaslt_prefill_override().unwrap_or(true)
    })
}

/// Opt-in native FP8 block-scaled dense storage (`SM75_NATIVE_FP8_DENSE=1`, FP8 checkpoints only):
/// stores 1-byte FP8 weights without extra resident VRAM and dispatches `T >= 256` Prefill via
/// SM75 SMEM-Swizzle `fp8_dequant_f16` (into Prefill arena temp buffer) + `cublasGemmEx(FP32 acc)`.
#[inline(always)]
pub(super) fn env_native_fp8_dense_enabled() -> bool {
    static CACHED: OnceLock<bool> = OnceLock::new();
    *CACHED.get_or_init(|| {
        matches!(
            std::env::var("SM75_NATIVE_FP8_DENSE")
                .ok()
                .as_deref()
                .map(str::trim)
                .map(str::to_ascii_lowercase)
                .as_deref(),
            Some("1" | "true" | "on" | "yes")
        )
    })
}


/// Resolve Prefill `StaticArena` capacity from `SM75_PREFILL_WS_MB` (Contract C-002 P0-2).
/// Default `"auto"` lifts the old 512 MiB cap safely (up to 768 MiB) so `T=4096` and `T=5120`
/// complete MoE in 1 chunk with zero silent 2-chunk split, while strictly preserving a minimum
/// KV-cache + Pool3 + Vision VRAM floor (`min_kv_floor_bytes`).
pub(super) fn resolve_prefill_arena_bytes_with_chunk12k(
    max_bt: usize,
    free_vram_bytes: usize,
    min_kv_floor_bytes: usize,
    env_raw: Option<&str>,
    chunk12k_enabled: bool,
) -> usize {
    let mib = 1024 * 1024usize;
    let safe_max = free_vram_bytes
        .saturating_sub(min_kv_floor_bytes)
        .clamp(128 * mib, 1024 * mib);

    if let Some(raw) = env_raw.map(str::trim).filter(|s| !s.is_empty()) {
        if !raw.eq_ignore_ascii_case("auto") {
            if let Ok(mb) = raw.parse::<usize>() {
                if mb > 0 {
                    return (mb.saturating_mul(mib)).clamp(128 * mib, safe_max);
                }
            }
        }
    }

    // Contract C-106 Chunk-12288 (`max_bt >= 8192`): Layer-0 full-batch buffers (`d_hc_streams`
    // 192 MiB + `d_block_in/out/attn/mlp` 192 MiB + optional `d_hc_compact` 48 MiB = 408-456 MiB)
    // need `800 MiB` auto-target (still clamped by `safe_max`) so Layer 0 keeps >340 MiB headroom
    // for `hc_prefill_imma` (~114 MiB full / ~41 MiB 3-MB), Layer-0 GDN/MoE, and both `SP=1` and
    // `SP=0`, while preserving ~1.18M KV on 4xT10 FP8 and ~3.55M KV on 4xT10 NVFP4.
    // For `max_bt < 8192` (e.g. 4096/5120), keep `[256..768] MiB` unchanged.
    let auto_target = if max_bt >= 8192 {
        let _ = chunk12k_enabled;
        800 * mib
    } else {
        max_bt
            .saturating_mul(49_152 * 2)
            .saturating_add(256 * mib)
            .clamp(256 * mib, 768 * mib)
    };
    auto_target.min(safe_max).max(128 * mib)
}

pub(super) fn resolve_prefill_arena_bytes(
    max_bt: usize,
    free_vram_bytes: usize,
    min_kv_floor_bytes: usize,
    env_raw: Option<&str>,
) -> usize {
    resolve_prefill_arena_bytes_with_chunk12k(
        max_bt,
        free_vram_bytes,
        min_kv_floor_bytes,
        env_raw,
        resolve_prefill_chunk_12k_enabled("auto", 4),
    )
}

/// Pure-GPU Prefill INT8 Tensor Core GEMM via `cublasLtMatmul(CUDA_R_8I, CUBLAS_COMPUTE_32I)`


/// Unified single check for Skinny NVFP4 MoE duplicate VEC4 weight layout (`M <= 32`):
/// honors explicit `config.tuning.skinny_moe_nvfp4` / `effective_tuning.skinny_moe_nvfp4` /
/// `SM75_SKINNY_MOE_NVFP4` first, and derives headroom strictly deterministically from
/// `(total_vram_bytes, est_vec4_bytes, tp)` — NEVER transient `free_before_weights` — so
/// `.sm75pack` V3 cache keys never flip across warm restarts (preserving 4xT10 `16 GiB, tp=4`
/// -> `false` and `~7.0 GiB` NVFP4 KV capacity, while preventing 22 GiB 2080Ti `tp=2` OOM).
#[inline]
pub(super) fn resolve_skinny_moe_nvfp4_enabled(
    config: &Sm75Config,
    total_vram_bytes: usize,
    _free_before_weights: usize,
    est_vec4_bytes: usize,
    tp: usize,
) -> bool {
    let deterministic_usable_vram = total_vram_bytes.saturating_mul(9) / 10;
    let headroom_ok = should_enable_skinny_vec4(deterministic_usable_vram, est_vec4_bytes, tp);
    if !headroom_ok {
        return false;
    }
    match config.tuning.skinny_moe_nvfp4 {
        sm75_core::AutoBool::On => return true,
        sm75_core::AutoBool::Off => return false,
        sm75_core::AutoBool::Auto => {}
    }
    if let Some(eff) = config.effective_tuning.as_ref() {
        let explicit = eff.resolved_params.iter().any(|p| {
            p.key == "skinny_moe_nvfp4"
                && !matches!(
                    p.source,
                    sm75_core::ParamSource::Default | sm75_core::ParamSource::HwAuto
                )
        });
        if explicit {
            return eff.skinny_moe_nvfp4;
        }
    }
    match std::env::var("SM75_SKINNY_MOE_NVFP4")
        .ok()
        .as_deref()
        .map(str::trim)
        .map(str::to_ascii_lowercase)
        .as_deref()
    {
        Some("1" | "true" | "on" | "yes") => true,
        Some("0" | "false" | "off" | "no") => false,
        _ => total_vram_bytes >= 20 * 1024 * 1024 * 1024 || tp >= 8,
    }
}

#[allow(dead_code)]
#[inline(always)]
pub(super) fn env_skinny_moe_nvfp4_enabled(total_vram_bytes: usize) -> bool {
    static CACHED: OnceLock<Option<bool>> = OnceLock::new();
    let override_flag = *CACHED.get_or_init(|| {
        match std::env::var("SM75_SKINNY_MOE_NVFP4")
            .ok()
            .as_deref()
            .map(str::trim)
            .map(str::to_ascii_lowercase)
            .as_deref()
        {
            Some("1" | "true" | "on" | "yes") => Some(true),
            Some("0" | "false" | "off" | "no") => Some(false),
            _ => None,
        }
    });
    override_flag.unwrap_or(total_vram_bytes >= 20 * 1024 * 1024 * 1024)
}

/// Check whether experimental `§11r` `sm75_qsa_union_page_verify_m2_8` is enabled.
/// Real Tesla T10 silicon benchmarks show 8-Q-head `sm75_qsa_paged_wmma` is ~3.0x faster than
/// 2-head-pair union bitmap re-scan (`242 us` vs `737 us`), so default OFF (opt-in via
/// `SM75_QSA_UNION_VERIFY=1`), while 3.39x-faster `sm75_qsa_scorer_hmma_m16n8k8` stays ON.
#[inline(always)]
pub(super) fn env_qsa_union_verify_enabled() -> bool {
    static CACHED: OnceLock<bool> = OnceLock::new();
    *CACHED.get_or_init(|| {
        matches!(
            std::env::var("SM75_QSA_UNION_VERIFY")
                .ok()
                .as_deref()
                .map(str::trim),
            Some("1" | "true" | "on" | "yes")
        )
    })
}

/// Check whether Zero-Bubble Split-Verify L0/L1 dual CUDA Graphs (overlapping PLE CPU lookup + H2D
/// on `copy_stream` with L0 GPU execution) are enabled (default `true`; opt-out via `SM75_SPLIT_VERIFY_GRAPH=0`).
#[inline(always)]
pub(super) fn env_split_verify_graph_enabled() -> bool {
    static CACHED: OnceLock<bool> = OnceLock::new();
    *CACHED.get_or_init(|| {
        !matches!(
            std::env::var("SM75_SPLIT_VERIFY_GRAPH")
                .ok()
                .as_deref()
                .map(str::trim),
            Some("0" | "false" | "off" | "no")
        )
    })
}

/// Compute exact TP-scaled base weight footprint (`0.42 GiB + 19.67 GiB / tp`) and require
/// `>= 4.0 GiB` remaining KV headroom before auto-enabling Skinny NVFP4 VEC4 (G05: prevents
/// 22GB 2080Ti TP=2 OOM while staying enabled on 16GB T10 TP=4).
#[inline]
pub(crate) fn should_enable_skinny_vec4(
    free_before_weights: usize,
    est_vec4_bytes: usize,
    tp: usize,
) -> bool {
    const SHARED_BASE_BYTES: usize = 450_971_566; // 0.42 GiB
    const SHARDED_BASE_BYTES: usize = 21_120_501_350; // 19.67 GiB
    const MIN_KV_HEADROOM_BYTES: usize = 4 * 1024 * 1024 * 1024; // 4.0 GiB
    let est_base = SHARED_BASE_BYTES.saturating_add(SHARDED_BASE_BYTES / tp.max(1));
    free_before_weights
        >= est_base
            .saturating_add(est_vec4_bytes)
            .saturating_add(MIN_KV_HEADROOM_BYTES)
}

