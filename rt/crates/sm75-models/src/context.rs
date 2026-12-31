//! Shared execution context, GPU scratch management, collective dispatch helpers,
//! and deterministic CPU/mock math utilities shared by `Qwen4ExpModel`, `Qwen35Model`,
//! and the speculative drafters.

use sm75_aot_sys::{
    Sm75AotLibrary, Sm75DType, Sm75DirectDcpArgs, Sm75HummingWeightDType, Sm75P2pAllReduceArgs,
};
use sm75_core::{
    KvPoolKind, ModelArch, QuantScheme, Result, SamplingParams, SeqId, SequenceStep, Sm75Config,
    Sm75Error, StepPlan,
};
use sm75_cuda::p2p::P2pDmaMode;
use sm75_cuda::{
    is_thread_local_capture_active, CudaBackend, CudaRuntime, CudaStream, DeviceBuffer, NcclComm,
    StaticArena,
};
use sm75_loader::{LoadedGpuTensor, PinnedEngramTable};
use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Barrier, Mutex, OnceLock};

/// Parse `SM75_ENABLE_P2P_DMA` aligned with `sm75_cuda::p2p::P2pDmaMode::from_env()`
/// (v0.2.1.0 Contract C-002: `"auto"` default and `"1"`/`"true"`/`"on"` enable prefill
/// Copy-Engine DMA staging on multi-GPU TP; `"0"`/`"false"`/`"off"`/`"disabled"` disable it).
#[inline]
pub fn env_enable_p2p_dma() -> bool {
    P2pDmaMode::from_env().is_enabled_or_auto()
}

/// Resolve effective `P2pDmaMode` from `Sm75Config` (preferring `effective_tuning`
/// and `config.tuning.p2p_dma_mode` before falling back to `SM75_ENABLE_P2P_DMA` env).
#[inline]
pub fn resolve_p2p_dma_mode_for_config(config: &Sm75Config) -> P2pDmaMode {
    if let Some(eff) = config.effective_tuning.as_ref() {
        return P2pDmaMode::from_tuning_str(eff.p2p_dma_mode.as_str());
    }
    if config.tuning.p2p_dma_mode != sm75_core::P2pDmaModePolicy::Auto {
        return P2pDmaMode::from_tuning_str(config.tuning.p2p_dma_mode.as_str());
    }
    P2pDmaMode::from_env()
}

/// Return `true` when prefill Copy-Engine DMA staging should be enabled for `config`.
#[inline]
pub fn p2p_dma_enabled_for_config(config: &Sm75Config) -> bool {
    resolve_p2p_dma_mode_for_config(config).is_enabled_or_auto()
}

/// Pure helper parsing `SM75_DISABLE_CUDA_GRAPH` (`1|true|yes|on` -> `true`).
#[inline]
pub fn env_disable_cuda_graph() -> bool {
    std::env::var("SM75_DISABLE_CUDA_GRAPH")
        .map(|v| {
            matches!(
                v.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "on"
            )
        })
        .unwrap_or(false)
}

/// Single authoritative CUDA Graph enable check shared by target runners AND speculative drafters
/// (DFlash-2, Qwen4 MTP4, Qwen3.8 MTP): returns `false` whenever `config.effective_tuning`,
/// `config.disable_cuda_graph`, `!config.enable_cuda_graph`, or `SM75_DISABLE_CUDA_GRAPH=1` disables graphs.
#[inline]
pub fn cuda_graph_enabled_for_config(config: &Sm75Config) -> bool {
    if config.disable_cuda_graph || !config.enable_cuda_graph || config.tuning.disable_cuda_graph {
        return false;
    }
    if let Some(eff) = config.effective_tuning.as_ref() {
        if eff.disable_cuda_graph {
            return false;
        }
    }
    !env_disable_cuda_graph()
}

/// Single authoritative adaptive speculative drafting check honoring `config.effective_tuning.spec_adaptive`
/// and `config.spec_adaptive` (default `true`; never silently ignored when `false`).
#[inline]
pub fn spec_adaptive_enabled_for_config(config: &Sm75Config) -> bool {
    if let Some(eff) = config.effective_tuning.as_ref() {
        return eff.spec_adaptive;
    }
    if !config.spec_adaptive || !config.tuning.spec_adaptive {
        return false;
    }
    for var in ["SM75_SPEC_ADAPTIVE", "SM75_DFLASH_ADAPTIVE"] {
        if let Ok(raw) = std::env::var(var) {
            match raw.trim().to_ascii_lowercase().as_str() {
                "0" | "false" | "off" | "no" => return false,
                "1" | "true" | "on" | "yes" => return true,
                _ => {}
            }
        }
    }
    true
}

/// Canonical string identifier for `ModelArch` shared across runners, worker pool, and server.
#[inline]
pub fn model_arch_label(arch: ModelArch) -> &'static str {
    match arch {
        ModelArch::Qwen4Moe35BA3B => "qwen4_moe_35b_a3b",
        ModelArch::Qwen38Dense27B => "qwen38_dense_27b",
        ModelArch::MuseGlimmer15_30B => "muse_glimmer_1_5_30b",
    }
}

/// Post-probe live GPU runtime facts recorded by model runners & worker pools so
/// `GET /v1/runtime/config`, `GET /health`, and `sm75_runtime_config_info` reflect real live GPU decisions.
#[derive(Debug, Clone, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct LiveRuntimeFacts {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub arch: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tp: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prefill_ar_route: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub switch_full_mesh: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub arena_mib: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dual_fp16_cache: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub skinny_moe_nvfp4: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub kv_blocks: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pix_group_size: Option<u32>,
    #[serde(skip_serializing_if = "Vec::is_empty", default)]
    pub device_ids: Vec<i32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub per_gpu_vram_bytes: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub num_sms: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub all_pairs_p2p: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub intra_pair_p2p: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub has_nccl: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prefill_hc_sp: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub muse_split_kv_waves: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_auto_decode_graph_ctx: Option<usize>,
}

static LIVE_RUNTIME_FACTS: OnceLock<Mutex<Option<LiveRuntimeFacts>>> = OnceLock::new();

fn live_runtime_facts_cell() -> &'static Mutex<Option<LiveRuntimeFacts>> {
    LIVE_RUNTIME_FACTS.get_or_init(|| Mutex::new(None))
}

/// Clear any previously recorded live GPU runtime facts (called at engine startup).
pub fn reset_live_runtime_facts() {
    if let Ok(mut guard) = live_runtime_facts_cell().lock() {
        *guard = None;
    }
}

/// Update/merge post-probe live GPU runtime facts in place.
pub fn update_live_runtime_facts<F>(f: F)
where
    F: FnOnce(&mut LiveRuntimeFacts),
{
    if let Ok(mut guard) = live_runtime_facts_cell().lock() {
        let entry = guard.get_or_insert_with(LiveRuntimeFacts::default);
        f(entry);
    }
}

/// Read the latest recorded post-probe live GPU runtime facts snapshot.
pub fn last_live_runtime_facts() -> Option<LiveRuntimeFacts> {
    live_runtime_facts_cell()
        .lock()
        .ok()
        .and_then(|guard| guard.clone())
}

/// Minimum batch size `M` for `transposed_tc_gemm_int8_g128_m2_8` when `decode_w8a8 == false`
/// (F07: defaults to `4` so `M=2..3` stays on zero-quant W8A16 GEMV; configurable via
/// `SM75_RT_TRANSPOSED_TC_MIN_M`).
#[inline]
pub(crate) fn env_transposed_tc_min_m() -> usize {
    static MIN_M: OnceLock<usize> = OnceLock::new();
    *MIN_M.get_or_init(|| {
        std::env::var("SM75_RT_TRANSPOSED_TC_MIN_M")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .map(|v| v.clamp(2, 9))
            .unwrap_or(4)
    })
}

/// Effective minimum `M` for `transposed_tc_gemm_int8_g128_m2_8` respecting `decode_w8a8` (F07).
#[inline]
pub(crate) fn transposed_tc_int8_min_m(decode_w8a8: bool) -> usize {
    if decode_w8a8 {
        2
    } else {
        env_transposed_tc_min_m()
    }
}

/// Unified parser for `SM75_INT8_CUBLASLT_PREFILL` eliminating polarity ambiguity across
/// `context.rs` (Qwen3.8/DFlash2, opt-in default `false`) and `qwen4_full.rs` (Qwen4, default `true`):
/// - `"1"|"true"|"yes"|"on"` -> `Some(true)`
/// - `"0"|"false"|"no"|"off"` -> `Some(false)`
/// - unset or unrecognized -> `None` (caller applies architecture default).
#[inline]
pub fn parse_int8_cublaslt_prefill_override_str(raw: Option<&str>) -> Option<bool> {
    match raw.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
        Some("1" | "true" | "yes" | "on") => Some(true),
        Some("0" | "false" | "no" | "off") => Some(false),
        _ => None,
    }
}

/// Read explicit `SM75_INT8_CUBLASLT_PREFILL` override (`Some(true)` / `Some(false)` / `None`).
#[inline]
pub fn env_int8_cublaslt_prefill_override() -> Option<bool> {
    parse_int8_cublaslt_prefill_override_str(
        std::env::var("SM75_INT8_CUBLASLT_PREFILL").ok().as_deref(),
    )
}

/// Opt-in gate `SM75_INT8_CUBLASLT_PREFILL=1` (F08, default `false` for Qwen3.8/DFlash2 until
/// 4xT10 A/B certified) enabling cuBLASLt per-tensor/per-channel INT8 Tensor Core GEMM on smooth
/// `M >= 256` projections.
#[inline]
pub(crate) fn env_int8_cublaslt_prefill() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| env_int8_cublaslt_prefill_override().unwrap_or(false))
}

/// Default GPU `StaticArena` scratch size on real Tesla T10 hardware (64 MiB).
pub const DEFAULT_REAL_ARENA_BYTES: usize = 64 * 1024 * 1024;
/// Compact `StaticArena` scratch size on `CudaBackend::MockCpu` (256 KiB).
pub const DEFAULT_MOCK_ARENA_BYTES: usize = 256 * 1024;
/// Max tokens per Direct UVA P2P AllReduce tile (`1024 * 2048 * 2B * 2 * 4 = 32 MiB` on TP4;
/// `5120` prefill tokens runs in 5 smooth 4-MiB hierarchical PIX+NODE tiles and `89` tokens in 1 tile).
pub const P2P_MAX_DECODE_TOKENS: usize = 1024;
/// Max tokens served by per-token independent multi-CTA P2P AllReduce (`<<<num_tokens, 256>>>`).
/// Lockstep with `rt/csrc/kernels/p2p_collectives.cu` (`kPerTokMaxTokens = 64LL`, P1-03):
/// covers `C=4` MTP4 (20 tok) and `C=4` DFlash2-7 (32 tok) directly inside CUDA Graphs!
pub const P2P_PER_TOK_MAX_TOKENS: usize = 64;
/// Dynamic `H`-scaled per-rank FP16 slot capacity for the per-token + reserved f32-scales arena
/// (`(64 * hidden_size + 64)` aligned up to 8 FP16 = 16 B).
///
/// For Qwen4 (`hidden_size == 2048`), returns `64 * 2048 + 64 = 131_136`, bit-identical to
/// `P2P_PER_TOK_ARENA_SLOT_ELEMS` and `kPerTokArenaSlotFp16` in `p2p_collectives.cu`; for
/// wider architectures (Qwen3.8 `H=5120`, Muse `H=6656`), scales proportionally without
/// under-allocating staging memory.
#[inline]
pub const fn p2p_per_tok_arena_slot_elems(hidden_size: usize) -> usize {
    let h = if hidden_size == 0 { 2048 } else { hidden_size };
    let raw = P2P_PER_TOK_MAX_TOKENS.saturating_mul(h).saturating_add(64);
    (raw + 7) & !7usize
}
/// Qwen4 (`H = 2048`) per-rank FP16 slot capacity (`64 * 2048 + 64 = 131_136`, 16B aligned).
/// Prefer [`p2p_per_tok_arena_slot_elems`] for architecture-agnostic hidden sizes.
pub const P2P_PER_TOK_ARENA_SLOT_ELEMS: usize = p2p_per_tok_arena_slot_elems(2048);
/// Number of `u64` epoch slots in `P2pScratchBuffers::epoch`:
/// `[0]=legacy_epoch, [1]=stage_cap|per_tok_bit, [2..2+64]=per_tok_epochs, [66]=f32_scales_epoch`.
pub const P2P_EPOCH_SLOTS: usize = 2 + P2P_PER_TOK_MAX_TOKENS + 1;
/// Capability bit stored in bit 63 of `P2pScratchBuffers::epoch[1]` signaling the extended
/// per-token arena (`67` u64 epochs, `(2 + 2*65)*ws` flags, trailing `2*ws*131136` FP16 staging).
pub const P2P_PER_TOK_CAP_BIT: u64 = 1u64 << 63;
/// Default max tokens per Direct UVA DCP2/4 A2A chunk (`512` -> ~12 MiB staging per card on TP4/TP8).
pub const DCP_DIRECT_MAX_TOKENS: usize = 512;

/// Alias expected by speculative GPU drafters (`SpecRuntimeRefs::p2p_buffers`).
pub type P2pAllReduceWorkspace = P2pScratchBuffers;

/// Per-rank UVA device addresses exchanged within a DCP group (`dcp_size = 2` on TP4, `4` on TP8).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DcpPeerEntry {
    pub out_bufs: [usize; 2],
    pub lse_bufs: [usize; 2],
    pub q_bufs: [usize; 2],
    pub flag_ptr: usize,
}

/// Shared in-process multi-GPU synchronization state across TP worker threads
/// (1-process N-GPU architecture): handles startup UVA P2P/DCP pointer table exchange,
/// microsecond-latency TP vocab-sharded argmax / top-K logit reduction, FP32 vector sum
/// (for DFlash2 rank-sharded codebooks), and Rank-0 PLE buffer broadcast.
pub struct TpSyncState {
    world_size: usize,
    p2p_barrier: Barrier,
    p2p_addrs: Mutex<Vec<(u64, u64)>>,
    dcp_barrier: Barrier,
    dcp_entries: Mutex<Vec<DcpPeerEntry>>,
    dcp_ready_slots: Mutex<Vec<bool>>,
    reduce_barrier_in: Barrier,
    reduce_barrier_out: Barrier,
    barrier_ok_slots: Mutex<Vec<bool>>,
    argmax_slots: Mutex<Vec<Vec<(i32, f32)>>>,
    topk_slots: Mutex<Vec<Vec<Vec<(i32, f32)>>>>,
    argmax_batch_slots: Mutex<Vec<Vec<(u32, f32)>>>,
    topk_batch_slots: Mutex<Vec<(Vec<u32>, Vec<f32>)>>,
    lse_batch_slots: Mutex<Vec<(Vec<f32>, Vec<f32>)>>,
    f32_sum_slots: Mutex<Vec<Vec<f32>>>,
    ple_broadcast_buf: Mutex<Vec<u16>>,
}

impl std::fmt::Debug for TpSyncState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TpSyncState")
            .field("world_size", &self.world_size)
            .finish()
    }
}

impl TpSyncState {
    pub fn new(world_size: usize) -> Arc<Self> {
        let ws = world_size.max(1);
        Arc::new(Self {
            world_size: ws,
            p2p_barrier: Barrier::new(ws),
            p2p_addrs: Mutex::new(vec![(0u64, 0u64); ws]),
            dcp_barrier: Barrier::new(ws),
            dcp_entries: Mutex::new(vec![DcpPeerEntry::default(); ws]),
            dcp_ready_slots: Mutex::new(vec![false; ws]),
            reduce_barrier_in: Barrier::new(ws),
            reduce_barrier_out: Barrier::new(ws),
            barrier_ok_slots: Mutex::new(vec![false; ws]),
            argmax_slots: Mutex::new(vec![Vec::new(); ws]),
            topk_slots: Mutex::new(vec![Vec::new(); ws]),
            argmax_batch_slots: Mutex::new(vec![Vec::new(); ws]),
            topk_batch_slots: Mutex::new(vec![(Vec::new(), Vec::new()); ws]),
            lse_batch_slots: Mutex::new(vec![(Vec::new(), Vec::new()); ws]),
            f32_sum_slots: Mutex::new(vec![Vec::new(); ws]),
            ple_broadcast_buf: Mutex::new(Vec::new()),
        })
    }

    pub fn world_size(&self) -> usize {
        self.world_size
    }

    /// Exchange `(local_staging_uva, local_flags_uva)` across all `world_size` GPU worker threads.
    pub fn register_and_exchange_p2p(
        &self,
        rank: usize,
        staging_addr: u64,
        flag_addr: u64,
    ) -> (Vec<u64>, Vec<u64>) {
        {
            let mut addrs = self.p2p_addrs.lock().expect("TpSyncState p2p_addrs poisoned");
            if rank < addrs.len() {
                addrs[rank] = (staging_addr, flag_addr);
            }
        }
        self.p2p_barrier.wait();
        let (bufs, flags) = {
            let addrs = self.p2p_addrs.lock().expect("TpSyncState p2p_addrs poisoned");
            let bufs = addrs.iter().map(|&(b, _)| b).collect();
            let flags = addrs.iter().map(|&(_, f)| f).collect();
            (bufs, flags)
        };
        self.p2p_barrier.wait();
        (bufs, flags)
    }

    /// Exchange `DcpPeerEntry` across the rank's DCP group `[group_start..group_start + dcp_size]`.
    pub fn exchange_dcp_peers(
        &self,
        rank: u32,
        dcp_size: usize,
        entry: DcpPeerEntry,
    ) -> Vec<DcpPeerEntry> {
        let dcp = dcp_size.max(1).min(self.world_size);
        let r = rank as usize;
        if self.world_size <= 1 || dcp <= 1 {
            return vec![entry];
        }
        {
            let mut entries = self
                .dcp_entries
                .lock()
                .expect("TpSyncState dcp_entries poisoned");
            if r < entries.len() {
                entries[r] = entry;
            }
        }
        self.dcp_barrier.wait();
        let group = {
            let entries = self
                .dcp_entries
                .lock()
                .expect("TpSyncState dcp_entries poisoned");
            let group_start = (r / dcp) * dcp;
            let group_end = (group_start + dcp).min(entries.len());
            entries[group_start..group_end].to_vec()
        };
        self.dcp_barrier.wait();
        group
    }

    /// Exchange intra-PIX DCP readiness flags within each `[group_start..group_start + dcp_size]`
    /// group across all TP ranks (G03 dual-RC intra-PIX DCP decoupling).
    pub fn exchange_intra_pix_dcp_ready(
        &self,
        rank: u32,
        dcp_size: usize,
        local_ready: bool,
    ) -> bool {
        let dcp = dcp_size.max(1).min(self.world_size);
        let r = rank as usize;
        if self.world_size <= 1 || dcp <= 1 {
            return local_ready;
        }
        {
            let mut slots = self
                .dcp_ready_slots
                .lock()
                .expect("TpSyncState dcp_ready_slots poisoned");
            if r < slots.len() {
                slots[r] = local_ready;
            }
        }
        self.dcp_barrier.wait();
        let group_ok = {
            let slots = self
                .dcp_ready_slots
                .lock()
                .expect("TpSyncState dcp_ready_slots poisoned");
            let group_start = (r / dcp) * dcp;
            let group_end = (group_start + dcp).min(slots.len());
            slots[group_start..group_end].iter().all(|&ok| ok)
        };
        self.dcp_barrier.wait();
        group_ok
    }

    /// Lockstep all-rank boolean reduction barrier (#2032 / G07): waits for every TP rank,
    /// returning `true` iff every rank reported `local_ok == true`. Used to bracket every
    /// CUDA Graph capture (`stream.synchronize()` -> barrier 1 -> capture -> barrier 2).
    pub fn barrier_all_ok(&self, rank: u32, local_ok: bool) -> bool {
        if self.world_size <= 1 {
            return local_ok;
        }
        let r = rank as usize;
        {
            let mut slots = self
                .barrier_ok_slots
                .lock()
                .expect("TpSyncState barrier_ok_slots poisoned");
            if r < slots.len() {
                slots[r] = local_ok;
            }
        }
        self.reduce_barrier_in.wait();
        let all_ok = {
            let slots = self
                .barrier_ok_slots
                .lock()
                .expect("TpSyncState barrier_ok_slots poisoned");
            slots.iter().all(|&ok| ok)
        };
        self.reduce_barrier_out.wait();
        all_ok
    }

    /// Reduce per-rank vocab-sharded argmax `(global_token_id, max_logit)` across all TP ranks
    /// using only 8 bytes per sequence and zero NCCL / zero 248K AllGather.
    pub fn reduce_vocab_argmax(
        &self,
        rank: usize,
        local_ids: &[i32],
        local_vals: &[f32],
    ) -> Vec<(i32, f32)> {
        let batch = local_ids.len().min(local_vals.len());
        if self.world_size <= 1 {
            return (0..batch).map(|i| (local_ids[i], local_vals[i])).collect();
        }
        {
            let mut slots = self
                .argmax_slots
                .lock()
                .expect("TpSyncState argmax_slots poisoned");
            if rank < slots.len() {
                slots[rank] = (0..batch).map(|i| (local_ids[i], local_vals[i])).collect();
            }
        }
        self.reduce_barrier_in.wait();
        let result = {
            let slots = self
                .argmax_slots
                .lock()
                .expect("TpSyncState argmax_slots poisoned");
            let mut best = vec![(0i32, f32::NEG_INFINITY); batch];
            for r_pairs in slots.iter() {
                for (b, &(tok_id, val)) in r_pairs.iter().enumerate().take(batch) {
                    let (cur_id, cur_val) = best[b];
                    let better = if val.is_nan() {
                        false
                    } else if cur_val.is_nan() || val > cur_val {
                        true
                    } else if val == cur_val {
                        tok_id < cur_id
                    } else {
                        false
                    };
                    if better {
                        best[b] = (tok_id, val);
                    }
                }
            }
            best
        };
        self.reduce_barrier_out.wait();
        result
    }

    /// Reduce a full batch of vocab-sharded argmax rows (e.g. `B * (K + 1)` speculative verify rows)
    /// across all TP ranks in a single barrier pair, returning global winning `u32` token IDs.
    pub fn reduce_vocab_argmax_batch(
        &self,
        rank: u32,
        local_ids: &[u32],
        local_vals: &[f32],
    ) -> Vec<u32> {
        let batch = local_ids.len().min(local_vals.len());
        if self.world_size <= 1 {
            return local_ids[..batch].to_vec();
        }
        let r = rank as usize;
        {
            let mut slots = self
                .argmax_batch_slots
                .lock()
                .expect("TpSyncState argmax_batch_slots poisoned");
            if r < slots.len() {
                let slot = &mut slots[r];
                slot.clear();
                slot.reserve(batch);
                for i in 0..batch {
                    slot.push((local_ids[i], local_vals[i]));
                }
            }
        }
        self.reduce_barrier_in.wait();
        let winners = {
            let slots = self
                .argmax_batch_slots
                .lock()
                .expect("TpSyncState argmax_batch_slots poisoned");
            let mut best = vec![(u32::MAX, f32::NEG_INFINITY); batch];
            for r_pairs in slots.iter() {
                for (b, &(tok_id, val)) in r_pairs.iter().enumerate().take(batch) {
                    let (cur_id, cur_val) = best[b];
                    let better = if val.is_nan() {
                        false
                    } else if cur_val.is_nan() || val > cur_val {
                        true
                    } else if val == cur_val {
                        tok_id < cur_id
                    } else {
                        false
                    };
                    if better {
                        best[b] = (tok_id, val);
                    }
                }
            }
            best.into_iter()
                .map(|(id, _)| if id == u32::MAX { 0 } else { id })
                .collect()
        };
        self.reduce_barrier_out.wait();
        winners
    }

    /// Gather per-rank top-K `(global_token_id, logit)` candidates across all TP ranks for
    /// temperature / top-p / top-k sampling.
    pub fn reduce_vocab_topk(
        &self,
        rank: usize,
        local_cands: Vec<Vec<(i32, f32)>>,
    ) -> Vec<Vec<(i32, f32)>> {
        let batch = local_cands.len();
        if self.world_size <= 1 {
            return local_cands;
        }
        {
            let mut slots = self
                .topk_slots
                .lock()
                .expect("TpSyncState topk_slots poisoned");
            if rank < slots.len() {
                slots[rank] = local_cands;
            }
        }
        self.reduce_barrier_in.wait();
        let merged = {
            let slots = self
                .topk_slots
                .lock()
                .expect("TpSyncState topk_slots poisoned");
            let mut out: Vec<Vec<(i32, f32)>> = (0..batch).map(|_| Vec::new()).collect();
            for r_batch in slots.iter() {
                for (b, cands) in r_batch.iter().enumerate().take(batch) {
                    out[b].extend_from_slice(cands);
                }
            }
            out
        };
        self.reduce_barrier_out.wait();
        merged
    }

    /// Merge flat `[num_rows * k_local]` per-rank top-K vocab candidates across all TP ranks into
    /// exact global descending `[num_rows * top_k]` `(ids, vals)` in a single barrier pair.
    pub fn merge_vocab_topk_batch(
        &self,
        rank: u32,
        local_ids: &[u32],
        local_vals: &[f32],
        num_rows: usize,
        top_k: usize,
    ) -> (Vec<u32>, Vec<f32>) {
        if num_rows == 0 || top_k == 0 {
            return (Vec::new(), Vec::new());
        }
        let local_len = local_ids.len().min(local_vals.len());
        let k_in = local_len / num_rows;

        if self.world_size <= 1 {
            let mut out_ids = vec![0u32; num_rows * top_k];
            let mut out_vals = vec![f32::NEG_INFINITY; num_rows * top_k];
            let mut row_cands: Vec<(u32, f32)> = Vec::with_capacity(k_in);
            for row in 0..num_rows {
                row_cands.clear();
                let base = row * k_in;
                for j in 0..k_in {
                    let v = local_vals[base + j];
                    row_cands.push((local_ids[base + j], if v.is_nan() { f32::NEG_INFINITY } else { v }));
                }
                row_cands.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                let dst = row * top_k;
                for (j, &(id, v)) in row_cands.iter().take(top_k).enumerate() {
                    out_ids[dst + j] = id;
                    out_vals[dst + j] = v;
                }
            }
            return (out_ids, out_vals);
        }

        let r = rank as usize;
        {
            let mut slots = self
                .topk_batch_slots
                .lock()
                .expect("TpSyncState topk_batch_slots poisoned");
            if r < slots.len() {
                slots[r].0.clear();
                slots[r].0.extend_from_slice(&local_ids[..num_rows * k_in]);
                slots[r].1.clear();
                slots[r].1.extend_from_slice(&local_vals[..num_rows * k_in]);
            }
        }
        self.reduce_barrier_in.wait();
        let (out_ids, out_vals) = {
            let slots = self
                .topk_batch_slots
                .lock()
                .expect("TpSyncState topk_batch_slots poisoned");
            let mut out_ids = vec![0u32; num_rows * top_k];
            let mut out_vals = vec![f32::NEG_INFINITY; num_rows * top_k];
            let mut row_cands: Vec<(u32, f32)> = Vec::with_capacity(self.world_size * k_in.max(top_k));
            for row in 0..num_rows {
                row_cands.clear();
                for (r_ids, r_vals) in slots.iter() {
                    let rk = r_ids.len().min(r_vals.len()) / num_rows;
                    let base = row * rk;
                    for j in 0..rk {
                        let v = r_vals[base + j];
                        row_cands.push((
                            r_ids[base + j],
                            if v.is_nan() { f32::NEG_INFINITY } else { v },
                        ));
                    }
                }
                if top_k < row_cands.len() {
                    row_cands.select_nth_unstable_by(top_k, |a, b| {
                        b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
                    });
                    row_cands.truncate(top_k);
                }
                row_cands.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                let dst = row * top_k;
                for (j, &(id, v)) in row_cands.iter().take(top_k).enumerate() {
                    out_ids[dst + j] = id;
                    out_vals[dst + j] = v;
                }
            }
            (out_ids, out_vals)
        };
        self.reduce_barrier_out.wait();
        (out_ids, out_vals)
    }

    /// Reduce per-rank `(local_max, local_sum_exp)` across all TP ranks into exact global
    /// full-vocabulary `log_sum_exp` (`log_Z[row]`) for mathematically exact OpenAI `logprobs`.
    pub fn reduce_vocab_lse_batch(
        &self,
        rank: u32,
        local_max: &[f32],
        local_sum_exp: &[f32],
    ) -> Vec<f32> {
        let num_rows = local_max.len().min(local_sum_exp.len());
        if num_rows == 0 {
            return Vec::new();
        }
        if self.world_size <= 1 {
            return (0..num_rows)
                .map(|r| {
                    let m = local_max[r];
                    let s = local_sum_exp[r];
                    if m == f32::INFINITY {
                        f32::INFINITY
                    } else if m.is_finite() && s.is_finite() && s > 0.0 {
                        m + s.ln()
                    } else {
                        0.0f32
                    }
                })
                .collect();
        }
        let r = rank as usize;
        {
            let mut slots = self
                .lse_batch_slots
                .lock()
                .expect("TpSyncState lse_batch_slots poisoned");
            if r < slots.len() {
                slots[r].0.clear();
                slots[r].0.extend_from_slice(&local_max[..num_rows]);
                slots[r].1.clear();
                slots[r].1.extend_from_slice(&local_sum_exp[..num_rows]);
            }
        }
        self.reduce_barrier_in.wait();
        let out = {
            let slots = self
                .lse_batch_slots
                .lock()
                .expect("TpSyncState lse_batch_slots poisoned");
            let mut global_max = vec![f32::NEG_INFINITY; num_rows];
            for (r_max, _) in slots.iter() {
                for row in 0..num_rows.min(r_max.len()) {
                    let m = r_max[row];
                    if !m.is_nan() && m > global_max[row] {
                        global_max[row] = m;
                    }
                }
            }
            let mut global_sum = vec![0.0f64; num_rows];
            for (r_max, r_sum) in slots.iter() {
                for row in 0..num_rows.min(r_max.len()).min(r_sum.len()) {
                    let m = r_max[row];
                    let s = r_sum[row];
                    if global_max[row].is_finite() && m.is_finite() && s.is_finite() && s > 0.0 {
                        global_sum[row] += (s as f64) * ((m - global_max[row]) as f64).exp();
                    }
                }
            }
            (0..num_rows)
                .map(|row| {
                    if global_max[row] == f32::INFINITY {
                        f32::INFINITY
                    } else if global_max[row].is_finite() && global_sum[row] > 0.0 {
                        global_max[row] + (global_sum[row].ln() as f32)
                    } else {
                        0.0f32
                    }
                })
                .collect()
        };
        self.reduce_barrier_out.wait();
        out
    }

    /// Elementwise FP32 sum across all TP ranks in a single barrier pair
    /// (used for DFlash2 rank-sharded transition-bias partial sums).
    pub fn sum_f32_slice(&self, rank: u32, local_vals: &[f32]) -> Vec<f32> {
        let len = local_vals.len();
        if self.world_size <= 1 || len == 0 {
            return local_vals.to_vec();
        }
        let r = rank as usize;
        {
            let mut slots = self
                .f32_sum_slots
                .lock()
                .expect("TpSyncState f32_sum_slots poisoned");
            if r < slots.len() {
                slots[r].clear();
                slots[r].extend_from_slice(local_vals);
            }
        }
        self.reduce_barrier_in.wait();
        let summed = {
            let slots = self
                .f32_sum_slots
                .lock()
                .expect("TpSyncState f32_sum_slots poisoned");
            let mut acc = vec![0.0f32; len];
            for r_vals in slots.iter() {
                for (dst, &v) in acc.iter_mut().zip(r_vals.iter()) {
                    *dst += v;
                }
            }
            acc
        };
        self.reduce_barrier_out.wait();
        summed
    }

    /// Broadcast Rank-0's gathered PLE FP16 buffer to all TP ranks in a single barrier pair,
    /// eliminating `TP×` duplicate CPU N-gram lookups and page faults.
    pub fn broadcast_ple_buffer(&self, rank: u32, local_buf: Option<&[u16]>, out_buf: &mut Vec<u16>) {
        if self.world_size <= 1 {
            if let Some(src) = local_buf {
                out_buf.clear();
                out_buf.extend_from_slice(src);
            }
            return;
        }
        if rank == 0 {
            let mut shared = self
                .ple_broadcast_buf
                .lock()
                .expect("TpSyncState ple_broadcast_buf poisoned");
            shared.clear();
            if let Some(src) = local_buf {
                shared.extend_from_slice(src);
                out_buf.clear();
                out_buf.extend_from_slice(src);
            }
        }
        self.reduce_barrier_in.wait();
        if rank != 0 {
            let shared = self
                .ple_broadcast_buf
                .lock()
                .expect("TpSyncState ple_broadcast_buf poisoned");
            out_buf.clear();
            out_buf.extend_from_slice(&shared);
        }
        self.reduce_barrier_out.wait();
    }
}

/// Raw GPU addresses (stored as `usize` for safe `Send + Sync`) of the 5 decoupled KV pools
/// (including Pool 1A `SwaRing` for Muse-Glimmer 39-layer SWA-2048).
#[derive(Debug, Clone, Copy, Default)]
pub struct KvPoolAddrs {
    pub main_attention: usize,
    pub qsa_indexer: usize,
    pub gdn_recurrent: usize,
    pub aux_state_and_draft: usize,
    pub swa_ring: usize,
}

impl KvPoolAddrs {
    pub fn ptr_for(&self, kind: KvPoolKind) -> *mut c_void {
        match kind {
            KvPoolKind::MainAttention => self.main_attention as *mut c_void,
            KvPoolKind::QsaIndexer => self.qsa_indexer as *mut c_void,
            KvPoolKind::GdnRecurrent => self.gdn_recurrent as *mut c_void,
            KvPoolKind::AuxStateAndDraft => self.aux_state_and_draft as *mut c_void,
            KvPoolKind::SwaRing => self.swa_ring as *mut c_void,
        }
    }
}

/// Device staging buffers backing Direct UVA P2P AllReduce (zero NCCL inside decode graphs)
/// and eager prefill Copy-Engine DMA Hierarchical PIX+NODE AllGather / ReduceScatter.
pub struct P2pScratchBuffers {
    pub local_staging: DeviceBuffer,
    pub local_flags: DeviceBuffer,
    pub epoch: DeviceBuffer,
    pub peer_buf_ptrs: DeviceBuffer,
    pub peer_buf_ptrs_host: Vec<u64>,
    pub peer_flag_ptrs: DeviceBuffer,
    pub world_size: u32,
    pub rank: u32,
    pub pix_group_size: u32,
    pub max_elems: usize,
    pub peers_initialized: bool,
    /// True when intra-PIX DCP group UVA peers are initialized (decoupled from global TP `peers_initialized`, G03).
    pub dcp_peers_initialized: bool,
    // Dedicated 40 MiB/GPU double-buffered staging for eager prefill DMA collectives
    // (allocated on multi-GPU TP when `SM75_ENABLE_P2P_DMA` is `"auto"` or `"1"`;
    // 16B dummy with `prefill_slot_elems = 0` when explicitly disabled via `"0"` or TP==1).
    pub prefill_staging: DeviceBuffer,
    pub prefill_flags: DeviceBuffer,
    pub prefill_peer_buf_ptrs_host: Vec<u64>,
    pub prefill_peer_flag_ptrs: DeviceBuffer,
    pub prefill_slot_elems: usize,
    pub prefill_epoch: AtomicU64,
    pub prefill_peers_initialized: bool,
}

impl std::fmt::Debug for P2pScratchBuffers {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("P2pScratchBuffers")
            .field("world_size", &self.world_size)
            .field("rank", &self.rank)
            .field("pix_group_size", &self.pix_group_size)
            .field("max_elems", &self.max_elems)
            .field("peers_initialized", &self.peers_initialized)
            .field("dcp_peers_initialized", &self.dcp_peers_initialized)
            .field("prefill_slot_elems", &self.prefill_slot_elems)
            .field("prefill_peers_initialized", &self.prefill_peers_initialized)
            .finish()
    }
}

impl P2pScratchBuffers {
    pub fn allocate(
        runtime: &Arc<CudaRuntime>,
        world_size: u32,
        rank: u32,
        pix_group_size: u32,
        max_elems: usize,
    ) -> Result<Self> {
        Self::allocate_with_prefill_dma(
            runtime,
            world_size,
            rank,
            pix_group_size,
            max_elems,
            env_enable_p2p_dma(),
        )
    }

    pub fn allocate_with_prefill_dma(
        runtime: &Arc<CudaRuntime>,
        world_size: u32,
        rank: u32,
        pix_group_size: u32,
        max_elems: usize,
        enable_prefill_dma: bool,
    ) -> Result<Self> {
        Self::allocate_with_prefill_dma_and_hidden(
            runtime,
            world_size,
            rank,
            pix_group_size,
            max_elems,
            enable_prefill_dma,
            2048,
        )
    }

    /// Allocate Direct UVA P2P staging buffers with dynamic `hidden_size`-scaled per-token arena
    /// capacity (`p2p_per_tok_arena_slot_elems(hidden_size)`). For Qwen4 (`hidden_size = 2048`),
    /// produces bit-identical staging sizes to [`Self::allocate_with_prefill_dma`].
    pub fn allocate_with_prefill_dma_and_hidden(
        runtime: &Arc<CudaRuntime>,
        world_size: u32,
        rank: u32,
        pix_group_size: u32,
        max_elems: usize,
        enable_prefill_dma: bool,
        hidden_size: usize,
    ) -> Result<Self> {
        let ws = world_size.max(1) as usize;
        let elems = max_elems.max(256);
        // Align staging slot stride to 8 FP16 (16 B = 4 FP32) so every parity half and rank slot
        // stays 16B aligned for uint4 / float4 vectorization across all variable-size P2P calls.
        let stage_elems = (elems + 7) & !7usize;
        let per_tok_slot_elems = p2p_per_tok_arena_slot_elems(hidden_size);
        let enable_per_tok = stage_elems >= per_tok_slot_elems;
        let total_stage_elems = if enable_per_tok {
            stage_elems + per_tok_slot_elems
        } else {
            stage_elems
        };
        let local_staging = runtime.alloc_device(2 * ws * total_stage_elems * 2)?;
        // Legacy `epoch[0]` flags occupy `[0 .. 2*ws)`; per-token independent CTAs `0..64` plus
        // reserved slot `64` (`f32_scales` AllGather) occupy `[2*ws .. 132*ws)` (disjoint!).
        let flags_bytes = (2 + 2 * (P2P_PER_TOK_MAX_TOKENS + 1)) * ws * std::mem::size_of::<u32>();
        let prefill_flags_bytes = 2 * ws * std::mem::size_of::<u32>();
        let mut local_flags = runtime.alloc_device(flags_bytes)?;
        // `P2P_EPOCH_SLOTS` (67) * u64 (`[0]=legacy_epoch, [1]=stage_cap|per_tok_bit, [2..66]=per_tok_epochs, [66]=f32_scales_epoch`).
        let mut epoch = runtime.alloc_device(P2P_EPOCH_SLOTS * std::mem::size_of::<u64>())?;
        // CRITICAL: Zero `local_flags` and initialize `epoch` before any P2P kernel executes!
        local_flags.copy_from_host(&vec![0u8; flags_bytes])?;
        let mut epoch_init = [0u64; P2P_EPOCH_SLOTS];
        epoch_init[1] = if enable_per_tok {
            (stage_elems as u64) | P2P_PER_TOK_CAP_BIT
        } else {
            stage_elems as u64
        };
        epoch.copy_from_host(bytemuck::cast_slice(&epoch_init))?;
        let mut peer_buf_ptrs = runtime.alloc_device(ws * std::mem::size_of::<u64>())?;
        let mut peer_flag_ptrs = runtime.alloc_device(ws * std::mem::size_of::<u64>())?;
        let zero_ptrs = vec![0u64; ws];
        peer_buf_ptrs.copy_from_host(bytemuck::cast_slice(&zero_ptrs))?;
        peer_flag_ptrs.copy_from_host(bytemuck::cast_slice(&zero_ptrs))?;

        // Dedicated 40 MiB/GPU double-buffered prefill DMA staging follows `enable_prefill_dma`
        // (`auto` default & `on` allocate on multi-GPU TP; explicit `off` keeps 16B dummy).
        let (prefill_staging, prefill_slot_elems) = if ws > 1 && enable_prefill_dma {
            let prefill_target_bytes = 40 * 1024 * 1024usize;
            let prefill_cap_slot = (prefill_target_bytes / (2 * ws * 2)) & !7usize;
            let slot_elems = if elems >= 65_536 {
                prefill_cap_slot.max(256)
            } else {
                stage_elems
            };
            (runtime.alloc_device(2 * ws * slot_elems * 2)?, slot_elems)
        } else {
            (runtime.alloc_device(16)?, 0usize)
        };
        let mut prefill_flags = runtime.alloc_device(prefill_flags_bytes)?;
        prefill_flags.copy_from_host(&vec![0u8; prefill_flags_bytes])?;
        let mut prefill_peer_flag_ptrs = runtime.alloc_device(ws * std::mem::size_of::<u64>())?;
        prefill_peer_flag_ptrs.copy_from_host(bytemuck::cast_slice(&zero_ptrs))?;

        Ok(Self {
            local_staging,
            local_flags,
            epoch,
            peer_buf_ptrs,
            peer_buf_ptrs_host: zero_ptrs.clone(),
            peer_flag_ptrs,
            world_size: world_size.max(1),
            rank,
            pix_group_size: pix_group_size.max(1),
            max_elems: elems,
            peers_initialized: false,
            dcp_peers_initialized: false,
            prefill_staging,
            prefill_flags,
            prefill_peer_buf_ptrs_host: zero_ptrs,
            prefill_peer_flag_ptrs,
            prefill_slot_elems,
            prefill_epoch: AtomicU64::new(0),
            prefill_peers_initialized: false,
        })
    }

    /// Upload the full `[world_size]` UVA staging & flag pointer tables received from peers.
    pub fn set_peer_ptrs(&mut self, buf_addrs: &[u64], flag_addrs: &[u64]) -> Result<()> {
        let ws = self.world_size as usize;
        if buf_addrs.len() != ws || flag_addrs.len() != ws {
            return Err(Sm75Error::InvalidConfig(format!(
                "P2pScratchBuffers::set_peer_ptrs length mismatch: expected {ws}, got ({}, {})",
                buf_addrs.len(),
                flag_addrs.len()
            )));
        }
        self.peer_buf_ptrs
            .copy_from_host(bytemuck::cast_slice(buf_addrs))?;
        self.peer_buf_ptrs_host = buf_addrs.to_vec();
        self.peer_flag_ptrs
            .copy_from_host(bytemuck::cast_slice(flag_addrs))?;
        self.peers_initialized = buf_addrs.iter().all(|&a| a != 0)
            && flag_addrs.iter().all(|&a| a != 0);
        if self.peers_initialized {
            self.dcp_peers_initialized = true;
        }
        Ok(())
    }

    /// Store host UVA staging addresses and upload device flag pointers for eager prefill DMA P2P.
    pub fn set_prefill_peer_ptrs(&mut self, buf_addrs: &[u64], flag_addrs: &[u64]) -> Result<()> {
        let ws = self.world_size as usize;
        if buf_addrs.len() != ws || flag_addrs.len() != ws {
            return Err(Sm75Error::InvalidConfig(format!(
                "P2pScratchBuffers::set_prefill_peer_ptrs length mismatch: expected {ws}, got ({}, {})",
                buf_addrs.len(),
                flag_addrs.len()
            )));
        }
        self.prefill_peer_buf_ptrs_host = buf_addrs.to_vec();
        self.prefill_peer_flag_ptrs
            .copy_from_host(bytemuck::cast_slice(flag_addrs))?;
        self.prefill_peers_initialized = buf_addrs.iter().all(|&a| a != 0)
            && flag_addrs.iter().all(|&a| a != 0);
        Ok(())
    }

    /// Advance and return the monotonic host-tracked epoch (`>= 1`) for eager prefill DMA P2P
    /// (`parity = epoch & 1`). Strictly for eager prefill outside CUDA Graph capture.
    #[inline]
    pub fn next_prefill_epoch(&self) -> u64 {
        self.prefill_epoch.fetch_add(1, Ordering::Relaxed) + 1
    }

    /// Return the `[world_size]` host UVA staging pointers (`*mut c_void`) for v0.2.1.0
    /// 100% lossless FP16 P2P collectives (`p2p_ar_postnorm_res_prenorm_fp16`,
    /// `p2p_tp4_direct_rs_push4_fp16`, `p2p_hier_pix_node_ar_fp16`).
    pub fn peer_buf_host_void_ptrs(&self) -> Vec<*mut c_void> {
        self.peer_buf_ptrs_host
            .iter()
            .map(|&addr| addr as *mut c_void)
            .collect()
    }

    /// Construct `Sm75P2pAllReduceArgs` for a decode-graph-safe Direct UVA P2P AllReduce.
    pub fn build_args(
        &self,
        local_input: *const c_void,
        local_residual: *mut c_void,
        rmsnorm_weight: *const c_void,
        output: *mut c_void,
        num_tokens: i64,
        hidden_size: i32,
        eps: f32,
    ) -> Sm75P2pAllReduceArgs {
        Sm75P2pAllReduceArgs {
            local_input,
            local_residual,
            rmsnorm_weight,
            output,
            peer_buf_ptrs: self.peer_buf_ptrs.as_ptr() as *const u64,
            peer_flag_ptrs: self.peer_flag_ptrs.as_ptr() as *const u64,
            local_staging: self.local_staging.raw_mut_ptr(),
            local_flags: self.local_flags.raw_mut_ptr() as *mut u32,
            epoch: self.epoch.raw_mut_ptr() as *mut u64,
            num_tokens,
            hidden_size,
            world_size: self.world_size as i32,
            rank: self.rank as i32,
            pix_group_size: self.pix_group_size as i32,
            eps,
        }
    }
}

/// Device staging buffers backing Direct UVA DCP2/4 Q-head P2P AllGather and FP32 LSE All-to-All Reduce
/// (100% CUDA Graph safe, zero NCCL).
pub struct DcpDirectWorkspace {
    pub dcp_size: usize,
    pub dcp_rank: usize,
    pub max_tokens: usize,
    pub heads_per_rank: usize,
    pub head_dim: usize,
    // LSE A2A Reduce buffers (`sm75_dcp_direct_a2a_lse_reduce`)
    pub received_output: DeviceBuffer, // FP32 [2, dcp_size, max_tokens, heads_per_rank, head_dim]
    pub received_lse: DeviceBuffer,    // FP32 [2, dcp_size, max_tokens, heads_per_rank]
    pub received_signal: DeviceBuffer, // U32  [2, dcp_size]
    pub lse_epoch: DeviceBuffer,       // I64  [1]
    pub peer_out_ptrs: DeviceBuffer,   // I64  [dcp_size]
    pub peer_lse_ptrs: DeviceBuffer,   // I64  [dcp_size]
    pub peer_sig_ptrs: DeviceBuffer,   // I64  [dcp_size]
    // DCP-group Q-head AllGather buffers (`sm75_p2p_allgather_fp16`)
    pub q_staging: DeviceBuffer,       // FP16 [2, dcp_size, max_tokens * heads_per_rank * head_dim]
    pub q_flags: DeviceBuffer,         // U32  [2, dcp_size]
    pub q_epoch: DeviceBuffer,         // U64  [2]: [counter, slot_cap_fp16]
    pub peer_q_buf_ptrs: DeviceBuffer, // U64  [dcp_size]
    pub peer_q_flag_ptrs: DeviceBuffer,// U64  [dcp_size]
    pub peers_initialized: bool,
}

impl std::fmt::Debug for DcpDirectWorkspace {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DcpDirectWorkspace")
            .field("dcp_size", &self.dcp_size)
            .field("dcp_rank", &self.dcp_rank)
            .field("max_tokens", &self.max_tokens)
            .field("heads_per_rank", &self.heads_per_rank)
            .field("head_dim", &self.head_dim)
            .field("peers_initialized", &self.peers_initialized)
            .finish()
    }
}

impl DcpDirectWorkspace {
    pub fn allocate(
        runtime: &Arc<CudaRuntime>,
        dcp_size: usize,
        dcp_rank: usize,
        max_tokens: usize,
        heads_per_rank: usize,
        head_dim: usize,
    ) -> Result<Self> {
        let ws = dcp_size.max(1);
        let mt = max_tokens.max(1);
        let hpr = heads_per_rank.max(1);
        let hd = head_dim.max(8);

        let recv_out_bytes = 2 * ws * mt * hpr * hd * std::mem::size_of::<f32>();
        let recv_lse_bytes = 2 * ws * mt * hpr * std::mem::size_of::<f32>();
        let sig_bytes = 2 * ws * std::mem::size_of::<u32>();
        let q_slot_elems = ((mt * hpr * hd) + 7) & !7usize;
        let q_stage_bytes = 2 * ws * q_slot_elems * 2;
        let ptr_bytes = ws * std::mem::size_of::<u64>();

        let received_output = runtime.alloc_device(recv_out_bytes)?;
        let received_lse = runtime.alloc_device(recv_lse_bytes)?;
        let mut received_signal = runtime.alloc_device(sig_bytes)?;
        let mut lse_epoch = runtime.alloc_device(std::mem::size_of::<i64>())?;
        let mut peer_out_ptrs = runtime.alloc_device(ptr_bytes)?;
        let mut peer_lse_ptrs = runtime.alloc_device(ptr_bytes)?;
        let mut peer_sig_ptrs = runtime.alloc_device(ptr_bytes)?;

        let q_staging = runtime.alloc_device(q_stage_bytes)?;
        let mut q_flags = runtime.alloc_device(sig_bytes)?;
        // 16 B (`[epoch_counter, q_slot_cap_fp16]`): fixed double-buffer stride for `sm75_p2p_allgather_fp16`!
        let mut q_epoch = runtime.alloc_device(2 * std::mem::size_of::<u64>())?;
        let mut peer_q_buf_ptrs = runtime.alloc_device(ptr_bytes)?;
        let mut peer_q_flag_ptrs = runtime.alloc_device(ptr_bytes)?;

        // CRITICAL: Zero signal/flag/epoch counters before any direct UVA spin-wait executes!
        let zero_sig = vec![0u8; sig_bytes];
        let zero_ptrs = vec![0u64; ws];
        received_signal.copy_from_host(&zero_sig)?;
        lse_epoch.copy_from_host(&0i64.to_le_bytes())?;
        peer_out_ptrs.copy_from_host(bytemuck::cast_slice(&zero_ptrs))?;
        peer_lse_ptrs.copy_from_host(bytemuck::cast_slice(&zero_ptrs))?;
        peer_sig_ptrs.copy_from_host(bytemuck::cast_slice(&zero_ptrs))?;
        q_flags.copy_from_host(&zero_sig)?;
        let q_epoch_init = [0u64, q_slot_elems as u64];
        q_epoch.copy_from_host(bytemuck::cast_slice(&q_epoch_init))?;
        peer_q_buf_ptrs.copy_from_host(bytemuck::cast_slice(&zero_ptrs))?;
        peer_q_flag_ptrs.copy_from_host(bytemuck::cast_slice(&zero_ptrs))?;

        Ok(Self {
            dcp_size: ws,
            dcp_rank,
            max_tokens: mt,
            heads_per_rank: hpr,
            head_dim: hd,
            received_output,
            received_lse,
            received_signal,
            lse_epoch,
            peer_out_ptrs,
            peer_lse_ptrs,
            peer_sig_ptrs,
            q_staging,
            q_flags,
            q_epoch,
            peer_q_buf_ptrs,
            peer_q_flag_ptrs,
            peers_initialized: false,
        })
    }

    pub fn local_entry(&self) -> DcpPeerEntry {
        DcpPeerEntry {
            out_bufs: [self.received_output.device_addr() as usize, 0],
            lse_bufs: [self.received_lse.device_addr() as usize, 0],
            q_bufs: [
                self.q_staging.device_addr() as usize,
                self.q_flags.device_addr() as usize,
            ],
            flag_ptr: self.received_signal.device_addr() as usize,
        }
    }

    pub fn exchange_peers(&mut self, rank: u32, tp_sync: &TpSyncState) -> Result<bool> {
        let peers = tp_sync.exchange_dcp_peers(rank, self.dcp_size, self.local_entry());
        if peers.len() != self.dcp_size {
            return Err(Sm75Error::InvalidConfig(format!(
                "DcpDirectWorkspace::exchange_peers expected {} peers, got {}",
                self.dcp_size,
                peers.len()
            )));
        }
        let out_ptrs: Vec<i64> = peers.iter().map(|p| p.out_bufs[0] as i64).collect();
        let lse_ptrs: Vec<i64> = peers.iter().map(|p| p.lse_bufs[0] as i64).collect();
        let sig_ptrs: Vec<i64> = peers.iter().map(|p| p.flag_ptr as i64).collect();
        let q_buf_ptrs: Vec<u64> = peers.iter().map(|p| p.q_bufs[0] as u64).collect();
        let q_flag_ptrs: Vec<u64> = peers.iter().map(|p| p.q_bufs[1] as u64).collect();

        self.peer_out_ptrs
            .copy_from_host(bytemuck::cast_slice(&out_ptrs))?;
        self.peer_lse_ptrs
            .copy_from_host(bytemuck::cast_slice(&lse_ptrs))?;
        self.peer_sig_ptrs
            .copy_from_host(bytemuck::cast_slice(&sig_ptrs))?;
        self.peer_q_buf_ptrs
            .copy_from_host(bytemuck::cast_slice(&q_buf_ptrs))?;
        self.peer_q_flag_ptrs
            .copy_from_host(bytemuck::cast_slice(&q_flag_ptrs))?;

        self.peers_initialized = out_ptrs.iter().all(|&p| p != 0)
            && lse_ptrs.iter().all(|&p| p != 0)
            && sig_ptrs.iter().all(|&p| p != 0)
            && q_buf_ptrs.iter().all(|&p| p != 0)
            && q_flag_ptrs.iter().all(|&p| p != 0);
        Ok(self.peers_initialized)
    }

    /// Build `Sm75DirectDcpArgs` for a chunk of `num_tokens <= self.max_tokens` FP32 partial outputs
    /// + log2 FP32 LSE (`is_lse_base_on_e = 0`).
    pub fn build_lse_reduce_args(
        &self,
        partial_output: *const f32,
        partial_lse: *const f32,
        combined_output: *mut f32,
        num_tokens: usize,
        total_heads: usize,
    ) -> Sm75DirectDcpArgs {
        Sm75DirectDcpArgs {
            partial_output,
            partial_lse: partial_lse as *const c_void,
            seq_lens: std::ptr::null(),
            query_start_loc: std::ptr::null(),
            peer_output_ptrs: self.peer_out_ptrs.as_ptr() as *const i64,
            peer_lse_ptrs: self.peer_lse_ptrs.as_ptr() as *const i64,
            peer_signal_ptrs: self.peer_sig_ptrs.as_ptr() as *const i64,
            received_output: self.received_output.as_ptr() as *const f32,
            received_lse: self.received_lse.as_ptr() as *const f32,
            received_signal: self.received_signal.as_ptr() as *const u32,
            epoch: self.lse_epoch.raw_mut_ptr() as *mut i64,
            combined_output,
            num_tokens: num_tokens as i64,
            max_num_tokens: self.max_tokens as i64,
            num_seqs: 0,
            total_heads: total_heads as i64,
            head_dim: self.head_dim as i64,
            output_token_stride: (total_heads * self.head_dim) as i64,
            lse_token_stride: total_heads as i64,
            world_size: self.dcp_size as i32,
            rank: self.dcp_rank as i32,
            lse_dtype: Sm75DType::F32 as i32,
            is_lse_base_on_e: 0,
        }
    }
}

/// Execution record emitted per transformer layer for verification, profiling, and unit testing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LayerExecRecord {
    pub layer_idx: u32,
    pub is_attention: bool,
    pub ran_hc_sp_prefill: bool,
    pub ran_ple_engram: bool,
    pub ran_deepstack_inject: bool,
    pub ran_gdn_chunked: bool,
    pub ran_gdn_recurrent: bool,
    pub ran_qsa_pipeline: bool,
    pub ran_flash_attn_causal: bool,
    pub ran_dcp_lse_reduce: bool,
    pub ran_moe_watch_your_norms: bool,
    pub ran_dense_mlp: bool,
    pub used_p2p_allreduce: bool,
    pub used_nccl_allreduce: bool,
    pub tapped_aux_hidden: bool,
}

/// Summary trace of the most recent forward step executed by a model instance.
#[derive(Debug, Clone, Default)]
pub struct StepExecTrace {
    pub step_id: u64,
    pub total_tokens: u32,
    pub is_pure_decode: bool,
    pub used_real_aot_kernels: bool,
    pub used_mrope_3d: bool,
    pub deepstack_layers_injected: Vec<u32>,
    pub ple_layers_executed: Vec<u32>,
    pub aux_tapped_layers: Vec<u32>,
    pub gdn_layers_executed: u32,
    pub attn_layers_executed: u32,
    pub p2p_allreduce_calls: u32,
    pub nccl_allreduce_calls: u32,
    pub dcp_reduce_calls: u32,
    pub gdn_checkpoints_exported: u32,
    pub layer_records: Vec<LayerExecRecord>,
}

/// Per-rank execution context passed to `Qwen4ExpModel` / `Qwen35Model` / `Qwen4FullGpuRunner`.
pub struct ModelExecutionContext {
    pub config: Sm75Config,
    pub rank: u32,
    pub device_id: i32,
    /// Ordered physical CUDA device IDs participating in this TP domain (populated by `worker.rs`
    /// from the resolved `DeviceTopology`, avoiding unsafe `(device_id - rank)..(+tp)` reconstruction
    /// under sparse `CUDA_VISIBLE_DEVICES` masks like `0,2,4,6`).
    pub device_ids: Vec<i32>,
    pub runtime: Arc<CudaRuntime>,
    pub aot: Option<Arc<Sm75AotLibrary>>,
    pub engram_table: Option<Arc<PinnedEngramTable>>,
    pub real_ple_table: Option<Arc<crate::qwen4_full::RealPleDiskTable>>,
    pub tp_sync: Option<Arc<TpSyncState>>,
    pub weights: HashMap<String, LoadedGpuTensor>,
    pub stream: CudaStream,
    pub arena: StaticArena,
    pub nccl_comm: Option<Mutex<NcclComm>>,
    pub p2p_buffers: Option<P2pScratchBuffers>,
    /// True when intra-PIX DCP UVA P2P peers are ready (may be `true` even when global TP
    /// `p2p_buffers` is `None` or `!peers_initialized`, e.g., 8-GPU dual-RC `[0..4]|[4..8]`, G03).
    pub dcp_peers_initialized: bool,
    pub kv_pools: KvPoolAddrs,
    /// Optional per-sequence Pool 1A SWA ring slot mapping passthrough (`MuseGlimmerGpuRunner`).
    pub swa_ring_slots: Vec<i32>,
    pub pix_group_size: u32,
    pub node_group_id: usize,
    pub node_group_count: usize,
    pub dcp_group_id: usize,
    pub dcp_rank: usize,
}

impl std::fmt::Debug for ModelExecutionContext {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ModelExecutionContext")
            .field("arch", &self.config.arch)
            .field("rank", &self.rank)
            .field("device_id", &self.device_id)
            .field("pix_group_size", &self.pix_group_size)
            .field("node_group_id", &self.node_group_id)
            .field("node_group_count", &self.node_group_count)
            .field("dcp_group_id", &self.dcp_group_id)
            .field("dcp_rank", &self.dcp_rank)
            .field("dcp_peers_initialized", &self.dcp_peers_initialized)
            .field("backend", &self.runtime.backend())
            .field("has_aot", &self.aot.is_some())
            .field("has_engram", &self.engram_table.is_some())
            .field("loaded_weights", &self.weights.len())
            .finish()
    }
}

impl ModelExecutionContext {
    /// Construct a lightweight execution context for a rank (works cleanly on both `MockCpu` and `RealCuda`).
    pub fn new(
        config: Sm75Config,
        rank: u32,
        device_id: i32,
        runtime: Arc<CudaRuntime>,
        aot: Option<Arc<Sm75AotLibrary>>,
    ) -> Result<Self> {
        Self::new_with_p2p_options(config, rank, device_id, runtime, aot, true)
    }

    /// Construct a per-rank execution context, allocating `P2pScratchBuffers` ONLY when
    /// `p2p_all_pairs_ok == true` (G03: skips 72–104 MiB/GPU P2P staging on non-P2P / dual-RC hosts
    /// where global TP AllReduce runs via NCCL).
    pub fn new_with_p2p_options(
        config: Sm75Config,
        rank: u32,
        device_id: i32,
        runtime: Arc<CudaRuntime>,
        aot: Option<Arc<Sm75AotLibrary>>,
        p2p_all_pairs_ok: bool,
    ) -> Result<Self> {
        let stream = runtime.create_stream()?;
        let arena_bytes = if runtime.backend() == CudaBackend::RealCuda {
            DEFAULT_REAL_ARENA_BYTES
        } else {
            DEFAULT_MOCK_ARENA_BYTES
        };
        let arena = StaticArena::new(&runtime, arena_bytes)?;
        let tp = config.topology.tp.max(1);
        let pix_group_size = config
            .effective_tuning
            .as_ref()
            .map(|e| e.pix_group_size)
            .filter(|&g| g >= 1)
            .unwrap_or_else(|| {
                if tp == 8 {
                    4
                } else if tp >= 4 && tp % 2 == 0 {
                    2
                } else {
                    tp
                }
            });
        let enable_prefill_dma = p2p_dma_enabled_for_config(&config);
        let p2p_buffers = if tp > 1 && p2p_all_pairs_ok {
            let hidden = (config.geometry().hidden_size as usize).max(1);
            let max_elems = if runtime.backend() == CudaBackend::RealCuda {
                // 32 MiB/card on Qwen4 TP4 (`1024 * 2048 * 2B * 2 * 4`); cap at 64 MiB/card for
                // wider TP8/H=5120 configs while always guaranteeing >= 128 tokens for decode graphs.
                let vram_cap_elems = (64 * 1024 * 1024) / (2 * (tp as usize) * 2);
                let cap_toks = (vram_cap_elems / hidden).max(128);
                P2P_MAX_DECODE_TOKENS.min(cap_toks) * hidden
            } else {
                256
            };
            Some(P2pScratchBuffers::allocate_with_prefill_dma_and_hidden(
                &runtime,
                tp,
                rank,
                pix_group_size,
                max_elems,
                enable_prefill_dma,
                hidden,
            )?)
        } else {
            None
        };

        Ok(Self {
            config,
            rank,
            device_id,
            device_ids: vec![device_id],
            runtime,
            aot,
            engram_table: None,
            real_ple_table: None,
            tp_sync: None,
            weights: HashMap::new(),
            stream,
            arena,
            nccl_comm: None,
            p2p_buffers,
            dcp_peers_initialized: false,
            kv_pools: KvPoolAddrs::default(),
            swa_ring_slots: Vec::new(),
            pix_group_size,
            node_group_id: 0,
            node_group_count: 1,
            dcp_group_id: 0,
            dcp_rank: 0,
        })
    }

    pub fn with_device_ids(mut self, device_ids: Vec<i32>) -> Self {
        if !device_ids.is_empty() {
            self.device_ids = device_ids;
        }
        self
    }

    pub fn with_engram_table(mut self, engram: Arc<PinnedEngramTable>) -> Self {
        self.engram_table = Some(engram);
        self
    }

    pub fn with_real_ple_table(
        mut self,
        ple_table: Arc<crate::qwen4_full::RealPleDiskTable>,
    ) -> Self {
        self.real_ple_table = Some(ple_table);
        self
    }

    pub fn with_tp_sync(mut self, tp_sync: Arc<TpSyncState>) -> Self {
        self.tp_sync = Some(tp_sync);
        self
    }

    /// Exchange Direct UVA P2P staging & flag pointers across all TP worker threads via `tp_sync`
    /// and upload the full `[world_size]` peer pointer tables onto this rank's GPU.
    pub fn exchange_p2p_peers(&mut self) -> Result<bool> {
        let (Some(ref mut p2p), Some(ref sync)) = (&mut self.p2p_buffers, &self.tp_sync) else {
            return Ok(false);
        };
        let staging_addr = p2p.local_staging.device_addr();
        let flag_addr = p2p.local_flags.device_addr();
        let (buf_addrs, flag_addrs) =
            sync.register_and_exchange_p2p(self.rank as usize, staging_addr, flag_addr);
        p2p.set_peer_ptrs(&buf_addrs, &flag_addrs)?;
        if p2p.prefill_slot_elems > 0 {
            let prefill_staging_addr = p2p.prefill_staging.device_addr();
            let prefill_flag_addr = p2p.prefill_flags.device_addr();
            let (p_buf_addrs, p_flag_addrs) = sync.register_and_exchange_p2p(
                self.rank as usize,
                prefill_staging_addr,
                prefill_flag_addr,
            );
            p2p.set_prefill_peer_ptrs(&p_buf_addrs, &p_flag_addrs)?;
        }
        self.dcp_peers_initialized = p2p.dcp_peers_initialized;
        Ok(p2p.peers_initialized)
    }

    /// Exchange intra-PIX DCP readiness within each DCP group (`dcp_size > 1`) WITHOUT requiring
    /// global all-pairs TP P2P (`peers_initialized` remains `false` so TP AllReduce uses NCCL
    /// while intra-PIX DCP All2All runs Direct UVA P2P, G03).
    pub fn exchange_intra_pix_dcp_peers(&mut self, dcp_size: usize) -> Result<bool> {
        if dcp_size <= 1 {
            return Ok(false);
        }
        let Some(ref sync) = self.tp_sync else {
            return Ok(false);
        };
        let ok = sync.exchange_intra_pix_dcp_ready(self.rank, dcp_size, true);
        self.dcp_peers_initialized = ok;
        if let Some(ref mut p2p) = self.p2p_buffers {
            p2p.dcp_peers_initialized = ok;
        }
        Ok(ok)
    }

    /// True when Direct UVA DCP peer links are initialized (either via global all-pairs P2P
    /// or decoupled intra-PIX DCP P2P exchange, G03).
    #[inline]
    pub fn dcp_peers_ready(&self) -> bool {
        self.dcp_peers_initialized
            || self
                .p2p_buffers
                .as_ref()
                .is_some_and(|p| p.dcp_peers_initialized || p.peers_initialized)
    }

    pub fn with_nccl_comm(mut self, comm: NcclComm) -> Self {
        self.nccl_comm = Some(Mutex::new(comm));
        self
    }

    pub fn with_kv_pools(mut self, pools: KvPoolAddrs) -> Self {
        self.kv_pools = pools;
        self
    }

    pub fn with_swa_ring_pool(mut self, swa_ring_addr: usize) -> Self {
        self.kv_pools.swa_ring = swa_ring_addr;
        self
    }

    pub fn with_swa_ring_slots(mut self, slots: Vec<i32>) -> Self {
        self.swa_ring_slots = slots;
        self
    }

    #[inline]
    pub fn swa_ring_pool_ptr(&self) -> *mut c_void {
        self.kv_pools.ptr_for(KvPoolKind::SwaRing)
    }

    pub fn with_weights(mut self, weights: HashMap<String, LoadedGpuTensor>) -> Self {
        self.weights = weights;
        self
    }

    pub fn with_pix_group_size(mut self, pix_group_size: u32) -> Self {
        let pg = pix_group_size.max(1);
        self.pix_group_size = pg;
        if let Some(ref mut p2p) = self.p2p_buffers {
            p2p.pix_group_size = pg;
        }
        self
    }

    pub fn with_node_group_id(mut self, node_group_id: usize) -> Self {
        self.node_group_id = node_group_id;
        self
    }

    pub fn with_node_group_count(mut self, node_group_count: usize) -> Self {
        self.node_group_count = node_group_count.max(1);
        self
    }

    pub fn with_dcp_group_id(mut self, dcp_group_id: usize) -> Self {
        self.dcp_group_id = dcp_group_id;
        self
    }

    pub fn with_dcp_rank(mut self, dcp_rank: usize) -> Self {
        self.dcp_rank = dcp_rank;
        self
    }

    /// One-line builder configuring hierarchical 2-level `PIX + NODE` and `DCP` rank coordinates
    /// together (also syncs `p2p_buffers.pix_group_size`).
    pub fn with_domain_topology(
        mut self,
        pix_group_size: u32,
        node_group_id: usize,
        node_group_count: usize,
        dcp_group_id: usize,
        dcp_rank: usize,
    ) -> Self {
        self = self.with_pix_group_size(pix_group_size);
        self.node_group_id = node_group_id;
        self.node_group_count = node_group_count.max(1);
        self.dcp_group_id = dcp_group_id;
        self.dcp_rank = dcp_rank;
        self
    }

    /// True only when running on real CUDA hardware with both `libvllm_sm75_aot.so`
    /// and GPU-resident model weights loaded.
    #[inline]
    pub fn can_dispatch_real_aot(&self) -> bool {
        self.runtime.backend() == CudaBackend::RealCuda
            && self.aot.is_some()
            && !self.weights.is_empty()
    }

    /// Query the real GPU SM count (`multi_processor_count`) for this rank via
    /// [`CudaRuntime::query_device_props`], eliminating any hardcoded `56`-SM T10 assumption.
    #[inline]
    pub fn device_sm_count(&self) -> u32 {
        self.runtime
            .query_device_props(self.device_id)
            .map(|p| p.multi_processor_count.max(1))
            .unwrap_or_else(|_| {
                self.runtime
                    .device_info(self.device_id)
                    .map(|d| d.multi_processor_count.max(1) as u32)
                    .unwrap_or(1)
            })
    }

    #[inline]
    pub fn weight_ptr(&self, name: &str) -> Option<*const c_void> {
        self.weights.get(name).map(|t| t.buffer.as_ptr())
    }

    #[inline]
    pub fn humming_weight_dtype(&self) -> Sm75HummingWeightDType {
        match self.config.quant {
            QuantScheme::Fp8 => Sm75HummingWeightDType::Fp8E4M3,
            QuantScheme::Nvfp4Mixed => Sm75HummingWeightDType::Nvfp4E2M1,
        }
    }

    /// Execute TP AllReduce strictly enforcing ZERO NCCL inside decode CUDA graphs!
    /// Returns `(used_p2p, used_nccl)`.
    pub fn collective_allreduce_residual_norm(
        &self,
        local_input: *const c_void,
        local_residual: *mut c_void,
        rmsnorm_weight: *const c_void,
        output: *mut c_void,
        num_tokens: i64,
        hidden_size: i32,
        eps: f32,
        is_pure_decode: bool,
    ) -> Result<(bool, bool)> {
        let tp = self.config.topology.tp;
        if tp <= 1 {
            if self.can_dispatch_real_aot() {
                if let Some(ref aot) = self.aot {
                    if !local_residual.is_null() && !rmsnorm_weight.is_null() {
                        // SAFETY: Caller supplies valid device pointers in RealCuda mode.
                        unsafe {
                            aot.fused_add_rmsnorm_fp16(
                                local_input as *mut c_void,
                                local_residual,
                                rmsnorm_weight,
                                num_tokens,
                                hidden_size,
                                eps,
                                1,
                                self.stream.raw(),
                            )?;
                        }
                    }
                }
            }
            return Ok((false, false));
        }

        // CRITICAL SM75 INVARIANT: Decode path or active thread-local CUDA graph capture
        // MUST use Direct UVA P2P AllReduce — NEVER NCCL!
        let force_p2p = is_pure_decode || is_thread_local_capture_active();
        if force_p2p {
            if self.can_dispatch_real_aot() {
                if let (Some(ref aot), Some(ref p2p)) = (&self.aot, &self.p2p_buffers) {
                    if !p2p.peers_initialized {
                        return Err(Sm75Error::Cuda {
                            code: -1,
                            msg: format!(
                                "TP={} Direct UVA P2P AllReduce requires initialized peer pointers (rank={}, node_group_id={}/{})",
                                tp, self.rank, self.node_group_id, self.node_group_count
                            ),
                        });
                    }
                    let args = p2p.build_args(
                        local_input,
                        local_residual,
                        rmsnorm_weight,
                        output,
                        num_tokens,
                        hidden_size,
                        eps,
                    );
                    // SAFETY: Valid device pointers in RealCuda mode.
                    unsafe {
                        aot.p2p_allreduce_fp16_residual_rmsnorm(&args, self.stream.raw())?;
                    }
                }
            }
            return Ok((true, false));
        }

        // Eager prefill path (outside CUDA graph capture): NCCL AllReduce + fused residual RMSNorm.
        if let Some(ref comm_lock) = self.nccl_comm {
            let comm = comm_lock.lock().map_err(|_| {
                Sm75Error::Internal("NcclComm mutex poisoned during prefill AllReduce".to_string())
            })?;
            let elems = (num_tokens.max(0) as usize) * (hidden_size.max(0) as usize);
            if self.can_dispatch_real_aot() {
                // SAFETY: Outside thread-local graph capture; valid device buffers.
                unsafe {
                    comm.all_reduce_f16(local_input, output, elems, &self.stream)?;
                }
                if let Some(ref aot) = self.aot {
                    if !local_residual.is_null() && !rmsnorm_weight.is_null() {
                        unsafe {
                            aot.fused_add_rmsnorm_fp16(
                                output,
                                local_residual,
                                rmsnorm_weight,
                                num_tokens,
                                hidden_size,
                                eps,
                                1,
                                self.stream.raw(),
                            )?;
                        }
                    }
                }
            } else {
                // Even in MockCpu eager prefill, invoke NCCL with null/zero to prove graph-safety guard passes.
                unsafe {
                    comm.all_reduce_f16(
                        std::ptr::null(),
                        std::ptr::null_mut(),
                        0,
                        &self.stream,
                    )?;
                }
            }
            return Ok((false, true));
        }

        // Fallback when no NcclComm was attached: Direct UVA P2P AllReduce works on prefill too.
        Ok((true, false))
    }
}

/// Deterministic SplitMix64 hash for reproducible CPU/mock hidden state evolution and sampling.
#[inline]
pub fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = x;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Deterministic transition mapping `(arch, token, context_pos, aux_sig)` to a realistic
/// next token ID (within safe printable/normal vocab range `[128, vocab_size - 512)`) and
/// normalized top-1 probability in `[0.55, 0.92]`.
///
/// Both the target models (`Qwen4ExpModel`, `Qwen35Model`) and the speculative drafters
/// share this baseline transition in `MockCpu` mode so end-to-end speculative verification
/// achieves realistic multi-token acceptance rates while still exercising rejections/rollbacks.
pub fn mock_predict_next_token(
    arch: ModelArch,
    prev_token: u32,
    context_pos: u32,
    state_salt: u64,
    vocab_size: u32,
    sampling: &SamplingParams,
) -> (u32, f32) {
    let arch_tag: u64 = match arch {
        ModelArch::Qwen4Moe35BA3B => 0x5157_454E_3400_0001,
        ModelArch::Qwen38Dense27B => 0x5157_454E_3338_0002,
        ModelArch::MuseGlimmer15_30B => 0x4D55_5345_3135_0003,
    };
    let seed_mix = sampling.seed.unwrap_or(0);
    let h = splitmix64(
        arch_tag
            ^ ((prev_token as u64) << 17)
            ^ ((context_pos as u64).wrapping_mul(0x517C_C1B7_2722_0A95))
            ^ state_salt
            ^ seed_mix,
    );

    // Keep synthetic tokens in a clean non-special region [256, min(vocab_size - 512, 65536)).
    let span = vocab_size.saturating_sub(1024).clamp(256, 65_000) as u64;
    let mut next_tok = 256 + (h % span) as u32;

    // Avoid accidentally colliding with caller stop tokens unless explicitly targeted.
    if sampling.stop_token_ids.contains(&next_tok) {
        next_tok = 256 + ((h.wrapping_add(1)) % span) as u32;
    }

    // Probability reflects temperature sharpness: greedy/low-temp -> higher peak prob.
    let temp = sampling.temperature.clamp(0.0, 2.0);
    let frac = ((h >> 32) & 0xFFFF) as f32 / 65535.0;
    let base_prob = if temp <= 0.05 {
        0.88 + 0.10 * frac
    } else {
        (0.62 + 0.28 * frac - 0.08 * temp).clamp(0.35, 0.96)
    };
    (next_tok, base_prob)
}

/// Extract a compact 8-element FP32 auxiliary hidden vector representing a tapped layer.
pub fn mock_layer_aux_hidden(layer_idx: u32, token_id: u32, state_sig: u64) -> [f32; 8] {
    let mut out = [0.0f32; 8];
    let mut s = splitmix64(((layer_idx as u64) << 32) ^ (token_id as u64) ^ state_sig);
    for slot in &mut out {
        s = splitmix64(s);
        let centered = ((s & 0xFFFF) as f32 / 32768.0) - 1.0;
        *slot = centered;
    }
    out
}

/// Per-sequence recurrent GDN/PLE state history used in MockCpu simulation to verify
/// speculative checkpointing and exact rollback semantics.
#[derive(Debug, Clone, Default)]
pub struct SeqRecurrentHistory {
    pub gdn_state_ring: Vec<u64>,
    pub ple_conv_ring: Vec<u64>,
    pub checkpoints: HashMap<i32, (u64, u64)>,
}

impl SeqRecurrentHistory {
    pub fn push_step(&mut self, gdn_sig: u64, ple_sig: u64) {
        const MAX_HISTORY: usize = 32;
        if self.gdn_state_ring.len() >= MAX_HISTORY {
            self.gdn_state_ring.remove(0);
        }
        if self.ple_conv_ring.len() >= MAX_HISTORY {
            self.ple_conv_ring.remove(0);
        }
        self.gdn_state_ring.push(gdn_sig);
        self.ple_conv_ring.push(ple_sig);
    }

    pub fn current_gdn(&self) -> u64 {
        self.gdn_state_ring.last().copied().unwrap_or(0)
    }

    pub fn current_ple(&self) -> u64 {
        self.ple_conv_ring.last().copied().unwrap_or(0)
    }

    pub fn export_checkpoint(&mut self, ckpt_slot: i32) {
        if ckpt_slot >= 0 {
            self.checkpoints
                .insert(ckpt_slot, (self.current_gdn(), self.current_ple()));
        }
    }

    pub fn rewind(&mut self, steps: u32) -> u32 {
        let avail = self.gdn_state_ring.len().saturating_sub(1);
        let drop_n = (steps as usize).min(avail);
        let new_gdn_len = self.gdn_state_ring.len().saturating_sub(drop_n);
        let new_ple_len = self.ple_conv_ring.len().saturating_sub(drop_n);
        self.gdn_state_ring.truncate(new_gdn_len);
        self.ple_conv_ring.truncate(new_ple_len);
        drop_n as u32
    }
}

/// Compute per-sequence active token count on a `StepPlan` for verification.
pub fn validate_step_plan(plan: &StepPlan) -> Result<()> {
    if plan.sequences.is_empty() {
        return Err(Sm75Error::InvalidConfig(
            "StepPlan contains zero sequences".to_string(),
        ));
    }
    for seq in &plan.sequences {
        if seq.token_ids.is_empty() {
            return Err(Sm75Error::InvalidConfig(format!(
                "SequenceStep seq_id={} has empty token_ids",
                seq.seq_id
            )));
        }
    }
    Ok(())
}

/// Helper to fold vision patch embeddings and DeepStack residual layers for a sequence.
pub fn fold_vision_signature(plan: &StepPlan, seq: &SequenceStep, layer_idx: u32) -> (bool, u64) {
    let Some(ref vision) = plan.vision else {
        return (false, 0);
    };
    let mut injected = false;
    let mut sig = 0u64;

    if layer_idx == 0 && !vision.patch_embeds_f16.is_empty() {
        let mut acc = 0u64;
        for (i, &bits) in vision.patch_embeds_f16.iter().take(64).enumerate() {
            acc = acc.wrapping_add((bits as u64).wrapping_mul((i as u64) + 1));
        }
        for &pos in &seq.vision_token_positions {
            acc ^= splitmix64(pos as u64);
        }
        sig ^= splitmix64(acc);
    }

    for (ds_layer, embeds) in &vision.deepstack_embeds {
        if *ds_layer == layer_idx {
            injected = true;
            let mut acc = (*ds_layer as u64).wrapping_mul(0x9E37_79B9);
            for &bits in embeds.iter().take(64) {
                acc = acc.wrapping_mul(31).wrapping_add(bits as u64);
            }
            sig ^= splitmix64(acc);
        }
    }

    (injected, sig)
}

/// Update sequence recurrent history map helper.
pub fn ensure_seq_history(
    map: &mut HashMap<SeqId, SeqRecurrentHistory>,
    seq_id: SeqId,
) -> &mut SeqRecurrentHistory {
    map.entry(seq_id).or_default()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tp_sync_wave1_to_3_collectives_exact_across_4_ranks() {
        let sync = TpSyncState::new(4);
        let mut handles = Vec::new();
        for rank in 0..4u32 {
            let s = Arc::clone(&sync);
            handles.push(std::thread::spawn(move || {
                // 1. exchange_dcp_peers (dcp_size=2 -> groups {0,1} and {2,3})
                let my_entry = DcpPeerEntry {
                    out_bufs: [0x1000 + rank as usize, 0],
                    lse_bufs: [0x2000 + rank as usize, 0],
                    q_bufs: [0x3000 + rank as usize, 0x4000 + rank as usize],
                    flag_ptr: 0x5000 + rank as usize,
                };
                let peers = s.exchange_dcp_peers(rank, 2, my_entry);
                assert_eq!(peers.len(), 2);
                let g0 = ((rank as usize) / 2) * 2;
                assert_eq!(peers[0].out_bufs[0], 0x1000 + g0);
                assert_eq!(peers[1].out_bufs[0], 0x1000 + g0 + 1);
                assert_eq!(peers[1].flag_ptr, 0x5000 + g0 + 1);

                // 2. reduce_vocab_argmax_batch (4 verify rows, including exact tie-break!)
                let local_ids = [
                    rank * 100 + 1,
                    rank * 100 + 2,
                    rank * 100 + 3,
                    rank * 100 + 4,
                ];
                let local_vals = [
                    if rank == 3 { 8.0 } else { 1.0 },
                    5.0, // exact tie across all ranks -> rank 0's smallest token id wins!
                    if rank == 1 { 12.5 } else { f32::NAN },
                    if rank == 2 { -0.5 } else { -3.0 },
                ];
                let winners = s.reduce_vocab_argmax_batch(rank, &local_ids, &local_vals);
                assert_eq!(winners, vec![301, 2, 103, 204]);

                // 3. merge_vocab_topk_batch (2 rows, top_k=3)
                let tk_ids = [
                    rank * 10 + 1,
                    rank * 10 + 2,
                    rank * 10 + 3,
                    rank * 10 + 4,
                    rank * 10 + 5,
                    rank * 10 + 6,
                ];
                let tk_vals = [
                    (rank as f32) * 2.0 + 1.0,
                    (rank as f32) * 2.0,
                    (rank as f32) * 2.0 - 1.0,
                    10.0 - (rank as f32),
                    5.0 - (rank as f32),
                    1.0,
                ];
                let (m_ids, m_vals) = s.merge_vocab_topk_batch(rank, &tk_ids, &tk_vals, 2, 3);
                assert_eq!(m_ids, vec![31, 32, 21, 4, 14, 24]);
                assert!((m_vals[0] - 7.0).abs() < 1e-6);
                assert!((m_vals[1] - 6.0).abs() < 1e-6);
                assert!((m_vals[2] - 5.0).abs() < 1e-6);
                assert!((m_vals[3] - 10.0).abs() < 1e-6);

                // 4. sum_f32_slice
                let partial = [rank as f32 + 1.0, (rank as f32) * 10.0, -0.5];
                let summed = s.sum_f32_slice(rank, &partial);
                assert!((summed[0] - 10.0).abs() < 1e-6);
                assert!((summed[1] - 60.0).abs() < 1e-6);
                assert!((summed[2] - (-2.0)).abs() < 1e-6);

                // 5. broadcast_ple_buffer
                let r0_data = [0x3C00u16, 0x4000, 0x4200, 0x4400];
                let mut out_ple = Vec::new();
                s.broadcast_ple_buffer(
                    rank,
                    if rank == 0 { Some(&r0_data) } else { None },
                    &mut out_ple,
                );
                assert_eq!(out_ple, r0_data);
            }));
        }
        for h in handles {
            h.join().unwrap();
        }
    }

    #[test]
    fn model_execution_context_domain_topology_defaults_and_builders() {
        let rt = CudaRuntime::new_mock(8, sm75_cuda::DEFAULT_MOCK_T10_MEM_BYTES);
        let mut cfg = Sm75Config::default();
        cfg.topology.tp = 8;
        cfg.topology.ep = 8;
        cfg.topology.dcp = 4;

        // Backward-compatible defaults: node_group_id=0, node_group_count=1, dcp_group_id=0, dcp_rank=0.
        let ctx = ModelExecutionContext::new(cfg.clone(), 5, 5, Arc::clone(&rt), None).unwrap();
        assert_eq!(ctx.pix_group_size, 4);
        assert_eq!(ctx.node_group_id, 0);
        assert_eq!(ctx.node_group_count, 1);
        assert_eq!(ctx.dcp_group_id, 0);
        assert_eq!(ctx.dcp_rank, 0);
        assert_eq!(ctx.p2p_buffers.as_ref().unwrap().pix_group_size, 4);

        // Individual with_* builders.
        let ctx = ctx
            .with_node_group_id(1)
            .with_node_group_count(2)
            .with_dcp_group_id(1)
            .with_dcp_rank(1);
        assert_eq!(ctx.node_group_id, 1);
        assert_eq!(ctx.node_group_count, 2);
        assert_eq!(ctx.dcp_group_id, 1);
        assert_eq!(ctx.dcp_rank, 1);

        // Zero node_group_count clamps safely to 1.
        let ctx = ctx.with_node_group_count(0);
        assert_eq!(ctx.node_group_count, 1);

        // One-line composite builder propagates pix_group_size to p2p_buffers and sets all 4 fields.
        let ctx2 = ModelExecutionContext::new(cfg, 6, 6, rt, None)
            .unwrap()
            .with_domain_topology(2, 1, 2, 1, 2);
        assert_eq!(ctx2.pix_group_size, 2);
        assert_eq!(ctx2.p2p_buffers.as_ref().unwrap().pix_group_size, 2);
        assert_eq!(ctx2.node_group_id, 1);
        assert_eq!(ctx2.node_group_count, 2);
        assert_eq!(ctx2.dcp_group_id, 1);
        assert_eq!(ctx2.dcp_rank, 2);
    }

    #[test]
    fn tp_sync_8gpu_p2p_and_dcp4_workspace_exact() {
        let rt = CudaRuntime::new_mock(8, sm75_cuda::DEFAULT_MOCK_T10_MEM_BYTES);
        let sync = TpSyncState::new(8);
        let mut handles = Vec::new();
        for rank in 0..8u32 {
            let rt_r = Arc::clone(&rt);
            let s = Arc::clone(&sync);
            handles.push(std::thread::spawn(move || {
                // 8-GPU global UVA P2P pointer exchange.
                let (bufs, flags) = s.register_and_exchange_p2p(
                    rank as usize,
                    0x10_0000 + (rank as u64) * 0x1000,
                    0x20_0000 + (rank as u64) * 0x1000,
                );
                assert_eq!(bufs.len(), 8);
                assert_eq!(flags.len(), 8);
                assert_eq!(bufs[7], 0x10_7000);
                assert_eq!(flags[4], 0x20_4000);

                // TP8+DCP4 quad peer groups: {0,1,2,3} and {4,5,6,7} with 2 Q heads/rank -> 8 total.
                let dcp_rank = (rank % 4) as usize;
                let mut dcp_ws = DcpDirectWorkspace::allocate(&rt_r, 4, dcp_rank, 16, 2, 256).unwrap();
                let ok = dcp_ws.exchange_peers(rank, &s).unwrap();
                assert!(ok);
                let args = dcp_ws.build_lse_reduce_args(
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null_mut(),
                    8,
                    8,
                );
                assert_eq!(args.world_size, 4);
                assert_eq!(args.rank, dcp_rank as i32);
                assert_eq!(args.total_heads, 8);
                assert_eq!(args.head_dim, 256);
                assert_eq!(args.output_token_stride, 8 * 256);
                assert_eq!(args.lse_token_stride, 8);
            }));
        }
        for h in handles {
            h.join().unwrap();
        }
    }

    #[test]
    fn dual_rc_intra_pix_dcp_decoupled_from_global_tp_p2p_and_lazy_prefill_staging() {
        let rt = CudaRuntime::new_mock(8, sm75_cuda::DEFAULT_MOCK_T10_MEM_BYTES);
        let sync = TpSyncState::new(8);
        let mut cfg = Sm75Config::default();
        cfg.topology.tp = 8;
        cfg.topology.ep = 8;
        cfg.topology.dcp = 4;

        // 1. When p2p_all_pairs_ok == false (8-GPU Dual-RC [0..4]|[4..8] without cross-RC P2P),
        //    ModelExecutionContext skips P2pScratchBuffers allocation completely, yet
        //    exchange_intra_pix_dcp_peers(4) enables DCP4 while global TP P2P stays disabled.
        let mut handles = Vec::new();
        for rank in 0..8u32 {
            let rt_r = Arc::clone(&rt);
            let s = Arc::clone(&sync);
            let cfg_r = cfg.clone();
            handles.push(std::thread::spawn(move || {
                let mut ctx =
                    ModelExecutionContext::new_with_p2p_options(cfg_r, rank, rank as i32, rt_r, None, false)
                        .unwrap()
                        .with_tp_sync(Arc::clone(&s))
                        .with_domain_topology(4, (rank / 4) as usize, 2, (rank / 4) as usize, (rank % 4) as usize);
                assert!(ctx.p2p_buffers.is_none());
                assert!(!ctx.dcp_peers_ready());

                let dcp_ok = ctx.exchange_intra_pix_dcp_peers(4).unwrap();
                assert!(dcp_ok);
                assert!(ctx.dcp_peers_ready());
                assert!(ctx.p2p_buffers.is_none());

                // Verify TpSyncState::barrier_all_ok lockstep semantics (#2032).
                assert!(s.barrier_all_ok(rank, true));
                assert!(!s.barrier_all_ok(rank, rank != 3));
            }));
        }
        for h in handles {
            h.join().unwrap();
        }

        // 2. When p2p_all_pairs_ok == true, prefill_staging aligns with `P2pDmaMode::from_env()`
        //    (`auto`/unset or `1` allocates staging on multi-GPU TP; explicit `0` keeps 16 B dummy),
        //    and P1-03 per-token arena sizes match `kPerTokMaxTokens = 64` (67 epochs, 132*ws flags).
        assert_eq!(P2P_PER_TOK_MAX_TOKENS, 64);
        assert_eq!(P2P_PER_TOK_ARENA_SLOT_ELEMS, 64 * 2048 + 64);
        assert_eq!(P2P_EPOCH_SLOTS, 67);
        {
            let ctx_p2p = ModelExecutionContext::new_with_p2p_options(cfg, 0, 0, rt.clone(), None, true).unwrap();
            let p2p = ctx_p2p.p2p_buffers.as_ref().unwrap();
            if env_enable_p2p_dma() {
                assert!(p2p.prefill_slot_elems > 0);
                assert!(p2p.prefill_staging.len() > 16);
            } else {
                assert_eq!(p2p.prefill_slot_elems, 0);
                assert_eq!(p2p.prefill_staging.len(), 16);
            }
            assert_eq!(p2p.epoch.len(), P2P_EPOCH_SLOTS * std::mem::size_of::<u64>());
            assert_eq!(
                p2p.local_flags.len(),
                (2 + 2 * (P2P_PER_TOK_MAX_TOKENS + 1)) * 8 * std::mem::size_of::<u32>()
            );
        }
        // Verify per-token arena enables cleanly when max_elems >= P2P_PER_TOK_ARENA_SLOT_ELEMS (131136).
        let p2p_64 = P2pScratchBuffers::allocate(&rt, 4, 0, 2, 128 * 2048).unwrap();
        assert!(p2p_64.max_elems >= P2P_PER_TOK_ARENA_SLOT_ELEMS);
        assert_eq!(
            p2p_64.local_staging.len(),
            2 * 4 * (128 * 2048 + P2P_PER_TOK_ARENA_SLOT_ELEMS) * 2
        );

        // Verify dynamic H-scaled per-token arena helper matches Qwen4 bit-for-bit and scales
        // cleanly for Qwen3.8 (H=5120) and Muse (H=6656).
        assert_eq!(p2p_per_tok_arena_slot_elems(2048), P2P_PER_TOK_ARENA_SLOT_ELEMS);
        assert_eq!(p2p_per_tok_arena_slot_elems(5120), 64 * 5120 + 64);
        assert_eq!(p2p_per_tok_arena_slot_elems(6656), 64 * 6656 + 64);
        let p2p_q38 = P2pScratchBuffers::allocate_with_prefill_dma_and_hidden(
            &rt,
            4,
            0,
            2,
            128 * 5120,
            false,
            5120,
        )
        .unwrap();
        assert_eq!(
            p2p_q38.local_staging.len(),
            2 * 4 * (128 * 5120 + p2p_per_tok_arena_slot_elems(5120)) * 2
        );

        // Verify ModelExecutionContext::device_sm_count queries live runtime props (non-56 GPUs!).
        let rt_t4 = CudaRuntime::new_mock_with_sm_count(
            2,
            sm75_cuda::DEFAULT_MOCK_T10_MEM_BYTES,
            40,
            "Mock NVIDIA Tesla T4",
        );
        let ctx_t4 = ModelExecutionContext::new(Sm75Config::default(), 0, 0, rt_t4, None).unwrap();
        assert_eq!(ctx_t4.device_sm_count(), 40);
    }
}
