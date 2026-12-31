//! Real GPU `Qwen4MtpGpuDrafter` (Native MTP4 `mtp.*` 31 BF16 -> FP16 tensors from
//! `RadixArk/Qwen4-35B-A3B-NVFP4`):
//!
//! - Loads all 31 BF16 -> FP16 tensors: `pre_fc_norm_embedding`, `fc_embedding` (replicated),
//!   `pre_fc_norm_hidden`, `fc_hidden` (replicated), `layers.0.{attn_hyper_connection,
//!   mlp_hyper_connection, self_attn, mlp.{gate, shared_expert, shared_expert_gate, experts}}`,
//!   and `hyper_connection_mixer` (`use_combine = false`, drops `block_inject_weight`).
//! - Shards `mlp.experts.{gate_up_proj, down_proj}` across EP4 (64 BF16 -> FP16 experts/rank =
//!   384 MiB/rank) and executes active local experts directly via cuBLAS FP16 GEMM (exact BF16 ->
//!   FP16 precision, zero Humming repack).
//! - Maintains a compact 1-layer paged FP16 QSA KV ring (`<= 2048` tokens/seq, `< 64 MiB/rank`)
//!   executed via SM75 WMMA `sm75_qsa_paged_wmma` with fused `sigmoid(output_gate)`.

use crate::common::gemm::dispatch_w8a8_int8_weight;
use crate::common::pack_io::{
    deserialize_json_with_null_f32_recovery, serialize_json_finite,
};
use crate::common::weights::{
    decode_cols_f16, decode_raw_slice_f16, decode_rows_f16, load_full_f16, upload_f16,
};
use crate::spec::workspace::{
    p2p_allreduce_fp16_with_peer_scratch, query_device_sm_count, tp_embed_tokens_fp16,
    DeviceChainVerifyState, HotVocabNvfp4Head, SpecRuntimeRefs, TargetWorkspaceGraphRecord,
    SPEC_DEVICE_CHAIN_MAX_BATCH,
};
use sm75_aot_sys::{
    Sm75AotLibrary, Sm75DType, Sm75QsaKvFormat, Sm75QsaPagedArgs, Sm75TopkSoftmaxArgs,
    SM75_ERR_UNSUPPORTED,
};
use sm75_core::{LmHeadQuantMode, ModelArch, Result, Sm75Config, Sm75Error};
use sm75_cuda::{
    CublasHandle, CudaBackend, CudaRuntime, CudaStream, DeviceBuffer, PinnedBuffer, StaticArena,
    ThreadLocalCudaGraph,
};
use sm75_loader::{AsyncPackWriter, LoadedGpuTensor, RealCheckpointInspector, INT8_GROUP_SIZE};
use std::collections::{BTreeMap, HashMap};
use std::ffi::c_void;
use std::path::Path;
use std::sync::{Arc, Mutex};

const MTP_HIDDEN_SIZE: usize = 2048;
const MTP_HC_COUNT: usize = 4;
const MTP_HC_HIDDEN: usize = MTP_HIDDEN_SIZE * MTP_HC_COUNT; // 8192
const MTP_HC_LOWRANK: usize = 256;
const MTP_QSA_HEAD_DIM: usize = 256;
const MTP_QSA_PAGE_SIZE: usize = 16;
const MTP_QSA_ROTARY_DIM: i32 = 64;
const MTP_ROPE_THETA: f32 = 10_000_000.0;
const MTP_RMS_EPS: f32 = 1e-6;
const MTP_MAX_KV_BYTES_PER_RANK: usize = 64 * 1024 * 1024;
const MTP_DEFAULT_PAGES_PER_SEQ: usize = 128; // 128 * 16 = 2048 tokens/seq
const MTP_PREFILL_CHUNK: usize = 512;
const MTP_SUPERGRAPH_MAX_BATCH: usize = 8;

#[inline]
fn env_mtp_graph_disabled() -> bool {
    if crate::context::env_disable_cuda_graph() {
        return true;
    }
    for var in ["SM75_MTP_DISABLE_GRAPH", "SM75_DISABLE_MTP_GRAPH"] {
        if let Ok(v) = std::env::var(var) {
            if matches!(
                v.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "on"
            ) {
                return true;
            }
        }
    }
    false
}

/// Deterministic `lm_head` dispatch routing selector for `Qwen4MtpGpuDrafter`
/// (prevents ever feeding INT8 `qweight_flat` into FP16 cuBLAS).
#[inline]
pub(crate) fn select_mtp4_lm_head_dispatch_kind(
    int8_mode: Option<LmHeadQuantMode>,
    batch_size: usize,
) -> &'static str {
    match int8_mode {
        Some(LmHeadQuantMode::W8A16 | LmHeadQuantMode::Fp16) => "w8a16",
        Some(LmHeadQuantMode::Int8Group128) => {
            if batch_size <= 8 {
                "w8a16"
            } else {
                "w8a8"
            }
        }
        None => "fp16",
    }
}

/// Persistent fixed-address GPU/pinned state for the 2-Graph Zero-Sync MTP4 Super-Graph
/// (`SyncCompact` + `MTP_DRAFT_GRAPH`) with `pr/07` shared scratch/record tracking and
/// `B=1..4` multi-GPU device-chained verification state.
#[allow(dead_code)]
struct Mtp4SuperGraphState {
    // Declared FIRST so CUDA Graph handles / records drop before fixed-address `DeviceBuffer`s.
    draft_graph: Mutex<ThreadLocalCudaGraph>,
    shared_records: BTreeMap<(usize, usize), TargetWorkspaceGraphRecord>,
    enabled: bool,
    max_batch: usize,
    num_spec_tokens: usize,
    d_slot_kv_lens: DeviceBuffer,
    d_slot_ring_pos: DeviceBuffer,
    d_cur_toks: DeviceBuffer,
    d_cur_pos: DeviceBuffer,
    d_cur_kv_lens: DeviceBuffer,
    d_cur_ring_pos: DeviceBuffer,
    d_cur_kv_slots: DeviceBuffer,
    d_seq_slots: DeviceBuffer,
    d_draft_tokens_out: DeviceBuffer,
    d_global_ids: DeviceBuffer,
    d_peer_gather: DeviceBuffer,
    peer_gather_cap_elems: usize,
    d_cur_multi_hidden: DeviceBuffer,
    d_next_multi_hidden: DeviceBuffer,
    h_draft_tokens_pin: PinnedBuffer,
    device_chain: DeviceChainVerifyState,
}

impl Mtp4SuperGraphState {
    fn new(
        runtime: &Arc<CudaRuntime>,
        max_seq_slots: usize,
        num_spec_tokens: usize,
        hc_hidden: usize,
        hidden_size: usize,
        world_size: usize,
    ) -> Result<Self> {
        let max_batch = max_seq_slots.clamp(1, MTP_SUPERGRAPH_MAX_BATCH);
        let k_steps = num_spec_tokens.max(1);
        let ws = world_size.max(1);
        let d_slot_kv_lens = runtime.alloc_device(max_seq_slots.max(1) * 4)?;
        let d_slot_ring_pos = runtime.alloc_device(max_seq_slots.max(1) * 4)?;
        let d_cur_toks = runtime.alloc_device(max_batch * 4)?;
        let d_cur_pos = runtime.alloc_device(max_batch * 4)?;
        let d_cur_kv_lens = runtime.alloc_device(max_batch * 4)?;
        let d_cur_ring_pos = runtime.alloc_device(max_batch * 4)?;
        let d_cur_kv_slots = runtime.alloc_device(max_batch * 8)?;
        let d_seq_slots = runtime.alloc_device(max_batch * 4)?;
        let d_draft_tokens_out = runtime.alloc_device(max_batch * k_steps * 4)?;
        let d_global_ids = runtime.alloc_device(max_batch * 4)?;
        let desired_peer_elems = if ws > 1 && ws <= 8 {
            ws.saturating_mul(max_batch).saturating_mul(hidden_size.max(1))
        } else {
            0
        };
        let (d_peer_gather, peer_gather_cap_elems) =
            if desired_peer_elems > 0 && desired_peer_elems.saturating_mul(2) <= (8 << 20) {
                (
                    runtime.alloc_device(desired_peer_elems * 2)?,
                    desired_peer_elems,
                )
            } else {
                (runtime.alloc_device(16)?, 0)
            };
        let d_cur_multi_hidden = runtime.alloc_device(max_batch * hc_hidden * 2)?;
        let d_next_multi_hidden = runtime.alloc_device(max_batch * hc_hidden * 2)?;
        let h_draft_tokens_pin = PinnedBuffer::new(Arc::clone(runtime), max_batch * k_steps * 4)?;
        let draft_graph = Mutex::new(ThreadLocalCudaGraph::new(
            Arc::clone(runtime),
            vec![1, 2, 3, 4, 8],
        ));
        Ok(Self {
            draft_graph,
            shared_records: BTreeMap::new(),
            enabled: !env_mtp_graph_disabled(),
            max_batch,
            num_spec_tokens: k_steps,
            d_slot_kv_lens,
            d_slot_ring_pos,
            d_cur_toks,
            d_cur_pos,
            d_cur_kv_lens,
            d_cur_ring_pos,
            d_cur_kv_slots,
            d_seq_slots,
            d_draft_tokens_out,
            d_global_ids,
            d_peer_gather,
            peer_gather_cap_elems,
            d_cur_multi_hidden,
            d_next_multi_hidden,
            h_draft_tokens_pin,
            device_chain: DeviceChainVerifyState::new(max_batch.min(SPEC_DEVICE_CHAIN_MAX_BATCH)),
        })
    }

    #[inline]
    fn record_shared_width(&mut self, batch_size: usize, verify_width: usize, hidden_size: usize) {
        let span = batch_size
            .saturating_mul(verify_width)
            .saturating_mul(hidden_size)
            .saturating_mul(2);
        let rec = self
            .shared_records
            .entry((batch_size, verify_width))
            .or_insert_with(|| TargetWorkspaceGraphRecord::new(batch_size, verify_width, 1, span));
        rec.warmed_up = true;
        rec.replay_count = rec.replay_count.saturating_add(1);
    }

    #[inline]
    fn vram_bytes(&self) -> u64 {
        (self.d_slot_kv_lens.len()
            + self.d_slot_ring_pos.len()
            + self.d_cur_toks.len()
            + self.d_cur_pos.len()
            + self.d_cur_kv_lens.len()
            + self.d_cur_ring_pos.len()
            + self.d_cur_kv_slots.len()
            + self.d_seq_slots.len()
            + self.d_draft_tokens_out.len()
            + self.d_global_ids.len()
            + self.d_peer_gather.len()
            + self.d_cur_multi_hidden.len()
            + self.d_next_multi_hidden.len()) as u64
    }
}

struct MtpHcBlockWeights {
    hc_norm: DeviceBuffer,    // FP16 [hc_H]
    w_down_inj: DeviceBuffer, // FP16 [lowrank + hc_count, hc_H] or [lowrank, hc_H]
    w_up: DeviceBuffer,       // FP16 [hc_H, lowrank]
    has_inject: bool,
}

impl MtpHcBlockWeights {
    fn vram_bytes(&self) -> u64 {
        (self.hc_norm.len() + self.w_down_inj.len() + self.w_up.len()) as u64
    }
}

struct MtpQsaWeights {
    q_proj: DeviceBuffer, // FP16 [q_h * 512, H]
    k_proj: DeviceBuffer, // FP16 [kv_h * 256, H]
    v_proj: DeviceBuffer, // FP16 [kv_h * 256, H]
    q_norm: DeviceBuffer, // FP16 [256]
    k_norm: DeviceBuffer, // FP16 [256]
    o_proj: DeviceBuffer, // FP16 [H, q_h * 256]
    has_indexer_in_ckpt: bool,
}

impl MtpQsaWeights {
    fn vram_bytes(&self) -> u64 {
        (self.q_proj.len()
            + self.k_proj.len()
            + self.v_proj.len()
            + self.q_norm.len()
            + self.k_norm.len()
            + self.o_proj.len()) as u64
    }
}

struct MtpMoeWeights {
    router_gate: DeviceBuffer,  // FP16 [num_experts, H]
    experts_w13: DeviceBuffer,  // FP16 [num_local_experts, 2 * local_inter, H]
    experts_w2: DeviceBuffer,   // FP16 [num_local_experts, H, local_inter]
    shared_w13: DeviceBuffer,   // FP16 [2 * shared_inter_local, H]
    shared_w2: DeviceBuffer,    // FP16 [H, shared_inter_local]
    shared_gate: DeviceBuffer,  // FP16 [1, H]
    num_experts: usize,
    expert_start: usize,
    num_local_experts: usize,
    local_inter: usize,
    shared_inter_local: usize,
}

impl MtpMoeWeights {
    fn vram_bytes(&self) -> u64 {
        (self.router_gate.len()
            + self.experts_w13.len()
            + self.experts_w2.len()
            + self.shared_w13.len()
            + self.shared_w2.len()
            + self.shared_gate.len()) as u64
    }
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
struct Mtp4PackMeta {
    version: u32,
    rank: usize,
    tp: usize,
    ep: usize,
    hidden_size: usize,
    hc_count: usize,
    hc_hidden: usize,
    hc_lowrank: usize,
    qsa_q_heads: usize,
    qsa_kv_heads: usize,
    attn_hc_has_inject: bool,
    mlp_hc_has_inject: bool,
    final_hc_has_inject: bool,
    qsa_has_indexer_in_ckpt: bool,
    moe_num_experts: usize,
    moe_expert_start: usize,
    moe_num_local_experts: usize,
    moe_local_inter: usize,
    moe_shared_inter_local: usize,
}

/// Real GPU worker-colocated `Qwen4-35B-A3B` Native MTP4 speculative drafter.
pub struct Qwen4MtpGpuDrafter {
    num_spec_tokens: usize,
    hidden_size: usize,
    hc_count: usize,
    hc_hidden: usize,
    hc_lowrank: usize,
    qsa_q_heads: usize,
    qsa_kv_heads: usize,
    max_seq_slots: usize,
    pages_per_seq: usize,
    window_tokens: usize,
    total_kv_blocks: usize,
    // GPU weights (31 BF16 -> FP16 tensors)
    pre_fc_norm_embedding: DeviceBuffer, // FP16 [H]
    fc_embedding: DeviceBuffer,          // FP16 [H, H] (replicated)
    pre_fc_norm_hidden: DeviceBuffer,    // FP16 [hc_H]
    fc_hidden: DeviceBuffer,             // FP16 [H, H] (replicated)
    attn_hc: MtpHcBlockWeights,
    self_attn: MtpQsaWeights,
    mlp_hc: MtpHcBlockWeights,
    moe: MtpMoeWeights,
    final_hc_mixer: MtpHcBlockWeights,
    // Compact 1-layer paged FP16 QSA KV pool (< 64 MiB/rank)
    k_cache: DeviceBuffer, // FP16 [total_kv_blocks, 16, kv_h, 256]
    v_cache: DeviceBuffer, // FP16 [total_kv_blocks, 16, kv_h, 256]
    // Scratch locks for optional W8A8 lm_head_int8 (`batch_size > 8`)
    num_sms: u32,
    humming_locks: DeviceBuffer,
    // Per-slot KV ring & `#1994` offset-successor prefill seam state
    mtp_kv_lens: Vec<u32>,
    mtp_ring_pos: Vec<u32>,
    mtp_last_base_len: Vec<u32>,
    mtp_last_base_ring: Vec<u32>,
    mtp_has_pending_drafts: Vec<bool>,
    mtp_last_pos: Vec<u32>,
    mtp_prefilled_up_to_pos: Vec<u32>,
    mtp_pending_seam_hidden: DeviceBuffer, // FP16 [max_seq_slots, hc_hidden]
    mtp_has_pending_seam: Vec<bool>,
    mtp_pending_seam_pos: Vec<u32>,
    supergraph: Mtp4SuperGraphState,
    hot_vocab_head: Option<HotVocabNvfp4Head>,
    weights_vram_bytes: u64,
}

impl std::fmt::Debug for Qwen4MtpGpuDrafter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Qwen4MtpGpuDrafter")
            .field("num_spec_tokens", &self.num_spec_tokens)
            .field("hidden_size", &self.hidden_size)
            .field("qsa_q_heads", &self.qsa_q_heads)
            .field("qsa_kv_heads", &self.qsa_kv_heads)
            .field("moe_expert_start", &self.moe.expert_start)
            .field("moe_num_local_experts", &self.moe.num_local_experts)
            .field("moe_local_inter", &self.moe.local_inter)
            .field("window_tokens", &self.window_tokens)
            .field("max_seq_slots", &self.max_seq_slots)
            .field("has_indexer_in_ckpt", &self.self_attn.has_indexer_in_ckpt)
            .field("weights_vram_mib", &(self.weights_vram_bytes / (1024 * 1024)))
            .finish()
    }
}

fn load_norm_expanded_f16(
    inspector: &RealCheckpointInspector,
    runtime: &Arc<CudaRuntime>,
    name: &str,
    hidden_size: usize,
    hc_count: usize,
) -> Result<DeviceBuffer> {
    let (vals, _) = inspector.read_tensor_as_f16(name)?;
    let hc_hidden = hidden_size * hc_count;
    if vals.len() == hc_hidden {
        upload_f16(runtime, &vals)
    } else if vals.len() == hidden_size {
        let mut rep = Vec::with_capacity(hc_hidden);
        for _ in 0..hc_count {
            rep.extend_from_slice(&vals);
        }
        upload_f16(runtime, &rep)
    } else {
        Err(Sm75Error::Loader(format!(
            "MTP norm '{name}' expected len {hc_hidden} or {hidden_size}, got {}",
            vals.len()
        )))
    }
}

fn load_mtp_hc_block(
    inspector: &RealCheckpointInspector,
    runtime: &Arc<CudaRuntime>,
    prefix: &str,
    hidden_size: usize,
    hc_count: usize,
    hc_lowrank: usize,
    has_inject: bool,
) -> Result<MtpHcBlockWeights> {
    let hc_norm = load_norm_expanded_f16(
        inspector,
        runtime,
        &format!("{prefix}.hc_norm.weight"),
        hidden_size,
        hc_count,
    )?;
    let (mut w_down, _, _) = decode_rows_f16(
        inspector,
        &format!("{prefix}.input_mix_weight_down.weight"),
        &[(0, hc_lowrank)],
    )?;
    if has_inject {
        let (w_inj, _, _) = decode_rows_f16(
            inspector,
            &format!("{prefix}.block_inject_weight.weight"),
            &[(0, hc_count)],
        )?;
        w_down.extend_from_slice(&w_inj);
    }
    let w_down_inj = upload_f16(runtime, &w_down)?;
    let (w_up, _) = load_full_f16(
        inspector,
        runtime,
        &format!("{prefix}.input_mix_weight_up.weight"),
    )?;
    Ok(MtpHcBlockWeights {
        hc_norm,
        w_down_inj,
        w_up,
        has_inject,
    })
}

#[allow(clippy::too_many_arguments)]
fn load_mtp_qsa(
    inspector: &RealCheckpointInspector,
    runtime: &Arc<CudaRuntime>,
    prefix: &str,
    rank: usize,
    q_h: usize,
    kv_rank: usize,
    kv_h: usize,
) -> Result<MtpQsaWeights> {
    let q_rows = q_h * (2 * MTP_QSA_HEAD_DIM);
    let (q_f16, _, _) = decode_rows_f16(
        inspector,
        &format!("{prefix}q_proj.weight"),
        &[(rank * q_rows, (rank + 1) * q_rows)],
    )?;
    let q_proj = upload_f16(runtime, &q_f16)?;

    let kv_rows = kv_h * MTP_QSA_HEAD_DIM;
    let kv_range = [(kv_rank * kv_rows, (kv_rank + 1) * kv_rows)];
    let (k_f16, _, _) = decode_rows_f16(inspector, &format!("{prefix}k_proj.weight"), &kv_range)?;
    let k_proj = upload_f16(runtime, &k_f16)?;
    let (v_f16, _, _) = decode_rows_f16(inspector, &format!("{prefix}v_proj.weight"), &kv_range)?;
    let v_proj = upload_f16(runtime, &v_f16)?;

    let (q_norm, _) = load_full_f16(inspector, runtime, &format!("{prefix}q_norm.weight"))?;
    let (k_norm, _) = load_full_f16(inspector, runtime, &format!("{prefix}k_norm.weight"))?;

    let o_cols = q_h * MTP_QSA_HEAD_DIM;
    let (o_f16, _, _) = decode_cols_f16(
        inspector,
        &format!("{prefix}o_proj.weight"),
        rank * o_cols,
        (rank + 1) * o_cols,
    )?;
    let o_proj = upload_f16(runtime, &o_f16)?;

    let has_indexer_in_ckpt = inspector
        .resolve_first_present(&[
            &format!("{prefix}indexer.index_qk_proj.weight"),
            &format!("{prefix}index_qk_proj.weight"),
        ])
        .is_some();

    Ok(MtpQsaWeights {
        q_proj,
        k_proj,
        v_proj,
        q_norm,
        k_norm,
        o_proj,
        has_indexer_in_ckpt,
    })
}

#[allow(clippy::too_many_arguments)]
fn load_mtp_moe(
    inspector: &RealCheckpointInspector,
    runtime: &Arc<CudaRuntime>,
    prefix: &str,
    hidden_size: usize,
    tp: usize,
    ep: usize,
    rank: usize,
) -> Result<MtpMoeWeights> {
    let (router_gate, router_shape) =
        load_full_f16(inspector, runtime, &format!("{prefix}gate.weight"))?;
    if router_shape.len() != 2 || router_shape[1] != hidden_size {
        return Err(Sm75Error::Loader(format!(
            "MTP router gate '{prefix}gate.weight' expected [E, {hidden_size}], got {:?}",
            router_shape
        )));
    }
    let num_experts = router_shape[0];
    if num_experts == 0 || num_experts % ep != 0 {
        return Err(Sm75Error::InvalidConfig(format!(
            "MTP num_experts={num_experts} not divisible by ep={ep}"
        )));
    }
    let num_local_experts = num_experts / ep;
    let ep_rank = rank % ep;
    let expert_start = ep_rank * num_local_experts;
    let tp_within_ep = tp / ep;
    let tp_sub_rank = rank / ep;

    // Shared expert (`shared_expert.{gate_proj, up_proj, down_proj}.weight` or fused `gate_up_proj.weight`).
    let shared_down_name = format!("{prefix}shared_expert.down_proj.weight");
    let shared_down_meta = inspector.tensor_meta(&shared_down_name).ok_or_else(|| {
        Sm75Error::Loader(format!("missing MTP tensor '{shared_down_name}'"))
    })?;
    if shared_down_meta.shape.len() != 2 {
        return Err(Sm75Error::Loader(format!(
            "MTP '{shared_down_name}' expected 2D, got {:?}",
            shared_down_meta.shape
        )));
    }
    let shared_inter_full = shared_down_meta.shape[1];
    if shared_inter_full == 0 || shared_inter_full % tp != 0 {
        return Err(Sm75Error::InvalidConfig(format!(
            "MTP shared_inter_full={shared_inter_full} not divisible by tp={tp}"
        )));
    }
    let shared_inter_local = shared_inter_full / tp;
    let shared_inter_start = rank * shared_inter_local;

    let sg_name = format!("{prefix}shared_expert.gate_proj.weight");
    let su_name = format!("{prefix}shared_expert.up_proj.weight");
    let sgu_name = format!("{prefix}shared_expert.gate_up_proj.weight");
    let shared_w13 = if inspector.has_tensor(&sg_name) && inspector.has_tensor(&su_name) {
        let (mut w, _, _) = decode_rows_f16(
            inspector,
            &sg_name,
            &[(shared_inter_start, shared_inter_start + shared_inter_local)],
        )?;
        let (u, _, _) = decode_rows_f16(
            inspector,
            &su_name,
            &[(shared_inter_start, shared_inter_start + shared_inter_local)],
        )?;
        w.extend_from_slice(&u);
        upload_f16(runtime, &w)?
    } else if inspector.has_tensor(&sgu_name) {
        let (w, _, _) = decode_rows_f16(
            inspector,
            &sgu_name,
            &[
                (shared_inter_start, shared_inter_start + shared_inter_local),
                (
                    shared_inter_full + shared_inter_start,
                    shared_inter_full + shared_inter_start + shared_inter_local,
                ),
            ],
        )?;
        upload_f16(runtime, &w)?
    } else {
        return Err(Sm75Error::Loader(format!(
            "missing MTP shared_expert gate_proj/up_proj under '{prefix}'"
        )));
    };

    let (sd_f16, _, _) = decode_cols_f16(
        inspector,
        &shared_down_name,
        shared_inter_start,
        shared_inter_start + shared_inter_local,
    )?;
    let shared_w2 = upload_f16(runtime, &sd_f16)?;
    let (shared_gate, _) = load_full_f16(
        inspector,
        runtime,
        &format!("{prefix}shared_expert_gate.weight"),
    )?;

    // Routed experts: primary fused 3D checkpoint format (`experts.gate_up_proj` [256, 1024, 2048]
    // & `experts.down_proj` [256, 2048, 512]) with per-expert 2D fallback!
    let fused_gu_name = inspector.resolve_first_present(&[
        &format!("{prefix}experts.gate_up_proj"),
        &format!("{prefix}experts.gate_up_proj.weight"),
        &format!("{prefix}experts.w13_weight"),
    ]);
    let fused_down_name = inspector.resolve_first_present(&[
        &format!("{prefix}experts.down_proj"),
        &format!("{prefix}experts.down_proj.weight"),
        &format!("{prefix}experts.w2_weight"),
    ]);

    let (experts_w13, experts_w2, local_inter) =
        if let (Some(gu_name), Some(dn_name)) = (fused_gu_name, fused_down_name) {
            let (gu_raw, gu_meta) = inspector.read_tensor_bytes(&gu_name)?;
            let (dn_raw, dn_meta) = inspector.read_tensor_bytes(&dn_name)?;
            if gu_meta.shape.len() != 3 || dn_meta.shape.len() != 3 {
                return Err(Sm75Error::Loader(format!(
                    "MTP fused experts expected 3D tensors, got gu={:?}, down={:?}",
                    gu_meta.shape, dn_meta.shape
                )));
            }
            if gu_meta.shape[0] != num_experts || dn_meta.shape[0] != num_experts {
                return Err(Sm75Error::Loader(format!(
                    "MTP fused experts E mismatch: router={num_experts}, gu={}, down={}",
                    gu_meta.shape[0], dn_meta.shape[0]
                )));
            }

            // Detect `[E, 2*inter, H]` vs transposed `[E, H, 2*inter]`.
            let (gu_transposed, full_inter) = if gu_meta.shape[2] == hidden_size {
                (false, gu_meta.shape[1] / 2)
            } else if gu_meta.shape[1] == hidden_size {
                (true, gu_meta.shape[2] / 2)
            } else {
                return Err(Sm75Error::Loader(format!(
                    "MTP fused '{gu_name}' shape {:?} incompatible with hidden_size={hidden_size}",
                    gu_meta.shape
                )));
            };
            let dn_transposed = if dn_meta.shape[1] == hidden_size && dn_meta.shape[2] == full_inter
            {
                false
            } else if dn_meta.shape[2] == hidden_size && dn_meta.shape[1] == full_inter {
                true
            } else {
                return Err(Sm75Error::Loader(format!(
                    "MTP fused '{dn_name}' shape {:?} incompatible with H={hidden_size}, inter={full_inter}",
                    dn_meta.shape
                )));
            };

            if full_inter == 0 || full_inter % tp_within_ep != 0 {
                return Err(Sm75Error::InvalidConfig(format!(
                    "MTP expert full_inter={full_inter} not divisible by tp_within_ep={tp_within_ep}"
                )));
            }
            let local_inter = full_inter / tp_within_ep;
            let inter_start = tp_sub_rank * local_inter;

            let gu_elem_bytes = gu_meta.dtype.element_bytes();
            let dn_elem_bytes = dn_meta.dtype.element_bytes();
            let gu_expert_elems = (2 * full_inter) * hidden_size;
            let dn_expert_elems = hidden_size * full_inter;

            let mut w13_all = Vec::with_capacity(num_local_experts * 2 * local_inter * hidden_size);
            let mut w2_all = Vec::with_capacity(num_local_experts * hidden_size * local_inter);

            for local_e in 0..num_local_experts {
                let global_e = expert_start + local_e;
                let gu_off = global_e * gu_expert_elems * gu_elem_bytes;
                let gu_end = gu_off + gu_expert_elems * gu_elem_bytes;
                let gu_full_f16 = decode_raw_slice_f16(
                    &gu_raw[gu_off..gu_end],
                    gu_meta.dtype,
                    gu_expert_elems,
                    &gu_name,
                )?;

                if !gu_transposed {
                    // Layout `[2 * full_inter, H]`: rows `[0..full_inter]` = gate, `[full_inter..]` = up.
                    if inter_start == 0 && local_inter == full_inter {
                        w13_all.extend_from_slice(&gu_full_f16);
                    } else {
                        let g0 = inter_start * hidden_size;
                        let g1 = (inter_start + local_inter) * hidden_size;
                        let u0 = (full_inter + inter_start) * hidden_size;
                        let u1 = (full_inter + inter_start + local_inter) * hidden_size;
                        w13_all.extend_from_slice(&gu_full_f16[g0..g1]);
                        w13_all.extend_from_slice(&gu_full_f16[u0..u1]);
                    }
                } else {
                    // Transposed `[H, 2 * full_inter]` -> convert to row-major `[2 * local_inter, H]`.
                    let cols = 2 * full_inter;
                    for r in inter_start..(inter_start + local_inter) {
                        for k in 0..hidden_size {
                            w13_all.push(gu_full_f16[k * cols + r]);
                        }
                    }
                    for r in (full_inter + inter_start)..(full_inter + inter_start + local_inter) {
                        for k in 0..hidden_size {
                            w13_all.push(gu_full_f16[k * cols + r]);
                        }
                    }
                }

                let dn_off = global_e * dn_expert_elems * dn_elem_bytes;
                let dn_end = dn_off + dn_expert_elems * dn_elem_bytes;
                let dn_full_f16 = decode_raw_slice_f16(
                    &dn_raw[dn_off..dn_end],
                    dn_meta.dtype,
                    dn_expert_elems,
                    &dn_name,
                )?;

                if !dn_transposed {
                    // Layout `[H, full_inter]`.
                    if inter_start == 0 && local_inter == full_inter {
                        w2_all.extend_from_slice(&dn_full_f16);
                    } else {
                        for row in 0..hidden_size {
                            let base = row * full_inter;
                            w2_all.extend_from_slice(
                                &dn_full_f16[base + inter_start..base + inter_start + local_inter],
                            );
                        }
                    }
                } else {
                    // Transposed `[full_inter, H]` -> convert to row-major `[H, local_inter]`.
                    for row in 0..hidden_size {
                        for c in inter_start..(inter_start + local_inter) {
                            w2_all.push(dn_full_f16[c * hidden_size + row]);
                        }
                    }
                }
            }

            (upload_f16(runtime, &w13_all)?, upload_f16(runtime, &w2_all)?, local_inter)
        } else {
            // Per-expert 2D fallback (`experts.{e}.{gate_proj, up_proj, down_proj}.weight`).
            let probe_name = format!("{prefix}experts.{expert_start}.down_proj.weight");
            let probe_meta = inspector.tensor_meta(&probe_name).ok_or_else(|| {
                Sm75Error::Loader(format!(
                    "missing MTP routed experts (neither fused '{prefix}experts.gate_up_proj' nor '{probe_name}')"
                ))
            })?;
            let full_inter = probe_meta.shape[1];
            if full_inter == 0 || full_inter % tp_within_ep != 0 {
                return Err(Sm75Error::InvalidConfig(format!(
                    "MTP expert full_inter={full_inter} not divisible by tp_within_ep={tp_within_ep}"
                )));
            }
            let local_inter = full_inter / tp_within_ep;
            let inter_start = tp_sub_rank * local_inter;
            let mut w13_all = Vec::with_capacity(num_local_experts * 2 * local_inter * hidden_size);
            let mut w2_all = Vec::with_capacity(num_local_experts * hidden_size * local_inter);
            for local_e in 0..num_local_experts {
                let global_e = expert_start + local_e;
                let ep_p = format!("{prefix}experts.{global_e}.");
                let (g, _, _) = decode_rows_f16(
                    inspector,
                    &format!("{ep_p}gate_proj.weight"),
                    &[(inter_start, inter_start + local_inter)],
                )?;
                let (u, _, _) = decode_rows_f16(
                    inspector,
                    &format!("{ep_p}up_proj.weight"),
                    &[(inter_start, inter_start + local_inter)],
                )?;
                w13_all.extend_from_slice(&g);
                w13_all.extend_from_slice(&u);
                let (d, _, _) = decode_cols_f16(
                    inspector,
                    &format!("{ep_p}down_proj.weight"),
                    inter_start,
                    inter_start + local_inter,
                )?;
                w2_all.extend_from_slice(&d);
            }
            (upload_f16(runtime, &w13_all)?, upload_f16(runtime, &w2_all)?, local_inter)
        };

    Ok(MtpMoeWeights {
        router_gate,
        experts_w13,
        experts_w2,
        shared_w13,
        shared_w2,
        shared_gate,
        num_experts,
        expert_start,
        num_local_experts,
        local_inter,
        shared_inter_local,
    })
}

impl Qwen4MtpGpuDrafter {
    /// Load all real native MTP4 (`mtp.*`) BF16 -> FP16 tensors from `config.model_path` and
    /// allocate a compact 1-layer paged FP16 QSA KV buffer (`< 64 MiB/rank`).
    #[allow(clippy::too_many_arguments)]
    pub fn load(
        config: &Sm75Config,
        num_spec_tokens: u32,
        rank: u32,
        world_size: u32,
        device_id: i32,
        runtime: &Arc<CudaRuntime>,
        max_num_seqs: usize,
    ) -> Result<Self> {
        match config.arch {
            ModelArch::Qwen4Moe35BA3B | ModelArch::Qwen38Dense27B => {}
            ModelArch::MuseGlimmer15_30B => {
                return Err(Sm75Error::InvalidConfig(
                    "Muse-Glimmer-1.5-30B has no built-in MTP head; please use DFlash-2 (SpecMode::DFlash2 with meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant)".to_string(),
                ));
            }
        }
        let model_path = config.model_path.trim();
        if model_path.is_empty() {
            return Err(Sm75Error::InvalidConfig(
                "MTP4 requires non-empty config.model_path".to_string(),
            ));
        }

        runtime.set_device(device_id)?;
        let inspector = RealCheckpointInspector::open(Path::new(model_path))?;
        let det = inspector.detect_model_arch();

        // Detect MTP prefix (`"mtp."`, `"model.mtp."`, `"model.language_model.mtp."`, ...).
        let mut prefix_candidates: Vec<String> = Vec::new();
        if let Some(ref mp) = det.mtp_prefix {
            prefix_candidates.push(mp.clone());
        }
        for p in [
            "mtp.",
            "model.mtp.",
            "model.language_model.mtp.",
            "language_model.mtp.",
        ] {
            if !prefix_candidates.iter().any(|x| x == p) {
                prefix_candidates.push(p.to_string());
            }
        }
        let mtp_prefix = prefix_candidates
            .into_iter()
            .find(|p| inspector.has_tensor(&format!("{p}fc_embedding.weight")))
            .ok_or_else(|| {
                Sm75Error::Loader(format!(
                    "no native MTP weights ('mtp.fc_embedding.weight' / 'model.language_model.mtp.fc_embedding.weight') found in '{model_path}'"
                ))
            })?;

        let tp = world_size.max(1) as usize;
        let r = rank as usize;
        let ep = (config.topology.ep.max(1) as usize).min(tp);
        if r >= tp {
            return Err(Sm75Error::InvalidConfig(format!(
                "MTP4 rank={r} >= world_size={tp}"
            )));
        }
        if tp % ep != 0 || 16 % tp != 0 {
            return Err(Sm75Error::InvalidConfig(format!(
                "unsupported MTP4 sharding tp={tp}, ep={ep}"
            )));
        }

        let qsa_q_heads = 16 / tp;
        let qsa_kv_heads = (2 / tp).max(1);
        let qsa_kv_rank = if tp >= 2 { (r * 2) / tp } else { 0 };

        let hidden_size = MTP_HIDDEN_SIZE;
        let hc_count = MTP_HC_COUNT;
        let hc_hidden = MTP_HC_HIDDEN;
        let hc_lowrank = MTP_HC_LOWRANK;

        // 1. Pre-FC norms & replicated linear projections (`fc_embedding`, `fc_hidden`).
        let (pre_fc_norm_embedding, _) = load_full_f16(
            &inspector,
            runtime,
            &format!("{mtp_prefix}pre_fc_norm_embedding.weight"),
        )?;
        let (fc_embedding, _) = load_full_f16(
            &inspector,
            runtime,
            &format!("{mtp_prefix}fc_embedding.weight"),
        )?;
        let pre_fc_norm_hidden = load_norm_expanded_f16(
            &inspector,
            runtime,
            &format!("{mtp_prefix}pre_fc_norm_hidden.weight"),
            hidden_size,
            hc_count,
        )?;
        let (fc_hidden, _) = load_full_f16(
            &inspector,
            runtime,
            &format!("{mtp_prefix}fc_hidden.weight"),
        )?;

        // 2. Layer 0 (`mtp.layers.0.*`): HC + QSA + MoE.
        let l0 = format!("{mtp_prefix}layers.0.");
        let attn_hc = load_mtp_hc_block(
            &inspector,
            runtime,
            &format!("{l0}attn_hyper_connection"),
            hidden_size,
            hc_count,
            hc_lowrank,
            true,
        )?;
        let self_attn = load_mtp_qsa(
            &inspector,
            runtime,
            &format!("{l0}self_attn."),
            r,
            qsa_q_heads,
            qsa_kv_rank,
            qsa_kv_heads,
        )?;
        let mlp_hc = load_mtp_hc_block(
            &inspector,
            runtime,
            &format!("{l0}mlp_hyper_connection"),
            hidden_size,
            hc_count,
            hc_lowrank,
            true,
        )?;
        let moe = load_mtp_moe(
            &inspector,
            runtime,
            &format!("{l0}mlp."),
            hidden_size,
            tp,
            ep,
            r,
        )?;

        // 3. Final `mtp.hyper_connection_mixer.*` (`use_combine = false`, drops `block_inject_weight`).
        let final_hc_mixer = load_mtp_hc_block(
            &inspector,
            runtime,
            &format!("{mtp_prefix}hyper_connection_mixer"),
            hidden_size,
            hc_count,
            hc_lowrank,
            false,
        )?;

        // 4. Compact 1-layer paged FP16 QSA KV pool (strictly <= 64 MiB/rank).
        let max_seq_slots = max_num_seqs.max(1);
        let bytes_per_page_kv = 2 * MTP_QSA_PAGE_SIZE * qsa_kv_heads * MTP_QSA_HEAD_DIM * 2;
        let max_pages_total = (MTP_MAX_KV_BYTES_PER_RANK / bytes_per_page_kv).max(max_seq_slots);
        let pages_per_seq = (max_pages_total / max_seq_slots).clamp(1, MTP_DEFAULT_PAGES_PER_SEQ);
        let window_tokens = pages_per_seq * MTP_QSA_PAGE_SIZE;
        let total_kv_blocks = max_seq_slots * pages_per_seq;
        let single_cache_bytes =
            total_kv_blocks * MTP_QSA_PAGE_SIZE * qsa_kv_heads * MTP_QSA_HEAD_DIM * 2;
        let k_cache = runtime.alloc_device(single_cache_bytes)?;
        let v_cache = runtime.alloc_device(single_cache_bytes)?;
        let mut humming_locks = runtime.alloc_device(16_384 * std::mem::size_of::<i32>())?;
        if runtime.backend() == CudaBackend::RealCuda {
            let zero_stream = runtime.create_stream()?;
            humming_locks.zero_async(&zero_stream)?;
            zero_stream.synchronize()?;
        }
        let mtp_pending_seam_hidden = runtime.alloc_device(max_seq_slots * hc_hidden * 2)?;
        let eff_spec = (num_spec_tokens as usize).max(1);
        let mut supergraph = Mtp4SuperGraphState::new(
            runtime,
            max_seq_slots,
            eff_spec,
            hc_hidden,
            hidden_size,
            tp,
        )?;
        supergraph.enabled =
            supergraph.enabled && crate::context::cuda_graph_enabled_for_config(config);

        let weights_vram_bytes = (pre_fc_norm_embedding.len()
            + fc_embedding.len()
            + pre_fc_norm_hidden.len()
            + fc_hidden.len()
            + k_cache.len()
            + v_cache.len()
            + mtp_pending_seam_hidden.len()) as u64
            + attn_hc.vram_bytes()
            + self_attn.vram_bytes()
            + mlp_hc.vram_bytes()
            + moe.vram_bytes()
            + final_hc_mixer.vram_bytes()
            + supergraph.vram_bytes();
        tracing::info!(
            rank,
            world_size,
            ep,
            device_id,
            mtp_prefix = %mtp_prefix,
            num_spec_tokens = eff_spec,
            moe_expert_start = moe.expert_start,
            moe_local_experts = moe.num_local_experts,
            moe_local_inter = moe.local_inter,
            window_tokens,
            kv_mib = (single_cache_bytes * 2) / (1024 * 1024),
            total_vram_mib = weights_vram_bytes / (1024 * 1024),
            supergraph_enabled = supergraph.enabled,
            "loaded Qwen4MtpGpuDrafter real BF16->FP16 weights & compact paged FP16 QSA KV"
        );

        Ok(Self {
            num_spec_tokens: eff_spec,
            hidden_size,
            hc_count,
            hc_hidden,
            hc_lowrank,
            qsa_q_heads,
            qsa_kv_heads,
            max_seq_slots,
            pages_per_seq,
            window_tokens,
            total_kv_blocks,
            pre_fc_norm_embedding,
            fc_embedding,
            pre_fc_norm_hidden,
            fc_hidden,
            attn_hc,
            self_attn,
            mlp_hc,
            moe,
            final_hc_mixer,
            k_cache,
            v_cache,
            num_sms: query_device_sm_count(runtime, device_id),
            humming_locks,
            mtp_kv_lens: vec![0u32; max_seq_slots],
            mtp_ring_pos: vec![0u32; max_seq_slots],
            mtp_last_base_len: vec![0u32; max_seq_slots],
            mtp_last_base_ring: vec![0u32; max_seq_slots],
            mtp_has_pending_drafts: vec![false; max_seq_slots],
            mtp_last_pos: vec![0u32; max_seq_slots],
            mtp_prefilled_up_to_pos: vec![0u32; max_seq_slots],
            mtp_pending_seam_hidden,
            mtp_has_pending_seam: vec![false; max_seq_slots],
            mtp_pending_seam_pos: vec![0u32; max_seq_slots],
            supergraph,
            hot_vocab_head: None,
            weights_vram_bytes,
        })
    }

    /// Persist all 25 GPU FP16 weight buffers and geometry metadata into `.sm75pack` v2 (`SM75PK02`)
    /// so warm restarts skip cold Safetensors MTP4 BF16->FP16 decoding (Contract C-502).
    pub fn write_to_pack(
        &self,
        writer: &mut AsyncPackWriter,
        rank: u32,
        world_size: u32,
        ep: u32,
    ) -> Result<()> {
        let mut write_buf = |key: &str, buf: &DeviceBuffer| -> Result<()> {
            let mut host = vec![0u8; buf.len()];
            buf.copy_to_host(&mut host)?;
            let elems = host.len() / 2;
            writer.write_fp16_bytes_owned(key, vec![elems], host)
        };
        write_buf("spec.mtp4.pre_fc_norm_embedding", &self.pre_fc_norm_embedding)?;
        write_buf("spec.mtp4.fc_embedding", &self.fc_embedding)?;
        write_buf("spec.mtp4.pre_fc_norm_hidden", &self.pre_fc_norm_hidden)?;
        write_buf("spec.mtp4.fc_hidden", &self.fc_hidden)?;
        write_buf("spec.mtp4.attn_hc.hc_norm", &self.attn_hc.hc_norm)?;
        write_buf("spec.mtp4.attn_hc.w_down_inj", &self.attn_hc.w_down_inj)?;
        write_buf("spec.mtp4.attn_hc.w_up", &self.attn_hc.w_up)?;
        write_buf("spec.mtp4.self_attn.q_proj", &self.self_attn.q_proj)?;
        write_buf("spec.mtp4.self_attn.k_proj", &self.self_attn.k_proj)?;
        write_buf("spec.mtp4.self_attn.v_proj", &self.self_attn.v_proj)?;
        write_buf("spec.mtp4.self_attn.q_norm", &self.self_attn.q_norm)?;
        write_buf("spec.mtp4.self_attn.k_norm", &self.self_attn.k_norm)?;
        write_buf("spec.mtp4.self_attn.o_proj", &self.self_attn.o_proj)?;
        write_buf("spec.mtp4.mlp_hc.hc_norm", &self.mlp_hc.hc_norm)?;
        write_buf("spec.mtp4.mlp_hc.w_down_inj", &self.mlp_hc.w_down_inj)?;
        write_buf("spec.mtp4.mlp_hc.w_up", &self.mlp_hc.w_up)?;
        write_buf("spec.mtp4.moe.router_gate", &self.moe.router_gate)?;
        write_buf("spec.mtp4.moe.experts_w13", &self.moe.experts_w13)?;
        write_buf("spec.mtp4.moe.experts_w2", &self.moe.experts_w2)?;
        write_buf("spec.mtp4.moe.shared_w13", &self.moe.shared_w13)?;
        write_buf("spec.mtp4.moe.shared_w2", &self.moe.shared_w2)?;
        write_buf("spec.mtp4.moe.shared_gate", &self.moe.shared_gate)?;
        write_buf("spec.mtp4.final_hc.hc_norm", &self.final_hc_mixer.hc_norm)?;
        write_buf("spec.mtp4.final_hc.w_down_inj", &self.final_hc_mixer.w_down_inj)?;
        write_buf("spec.mtp4.final_hc.w_up", &self.final_hc_mixer.w_up)?;

        let meta = Mtp4PackMeta {
            version: 1,
            rank: rank as usize,
            tp: world_size.max(1) as usize,
            ep: ep.max(1) as usize,
            hidden_size: self.hidden_size,
            hc_count: self.hc_count,
            hc_hidden: self.hc_hidden,
            hc_lowrank: self.hc_lowrank,
            qsa_q_heads: self.qsa_q_heads,
            qsa_kv_heads: self.qsa_kv_heads,
            attn_hc_has_inject: self.attn_hc.has_inject,
            mlp_hc_has_inject: self.mlp_hc.has_inject,
            final_hc_has_inject: self.final_hc_mixer.has_inject,
            qsa_has_indexer_in_ckpt: self.self_attn.has_indexer_in_ckpt,
            moe_num_experts: self.moe.num_experts,
            moe_expert_start: self.moe.expert_start,
            moe_num_local_experts: self.moe.num_local_experts,
            moe_local_inter: self.moe.local_inter,
            moe_shared_inter_local: self.moe.shared_inter_local,
        };
        let meta_json = serialize_json_finite(&meta)?;
        writer.write_spec_meta_json_owned("mtp4", meta_json)
    }

    /// Hydrate `Qwen4MtpGpuDrafter` directly from pre-streamed `.sm75pack` v2 GPU buffers.
    /// Returns `Ok(None)` cleanly if metadata mismatches or any entry is missing (cold fallback).
    #[allow(clippy::too_many_arguments)]
    pub fn try_hydrate_from_pack(
        meta_bytes: &[u8],
        gpu_map: &mut HashMap<String, LoadedGpuTensor>,
        config: &Sm75Config,
        num_spec_tokens: u32,
        rank: u32,
        world_size: u32,
        device_id: i32,
        runtime: &Arc<CudaRuntime>,
        max_num_seqs: usize,
    ) -> Result<Option<Self>> {
        let meta: Mtp4PackMeta = match deserialize_json_with_null_f32_recovery(meta_bytes) {
            Ok(m) => m,
            Err(_) => return Ok(None),
        };
        let tp = world_size.max(1) as usize;
        let r = rank as usize;
        let ep = (config.topology.ep.max(1) as usize).min(tp);
        if meta.version != 1
            || meta.tp != tp
            || meta.ep != ep
            || meta.rank != r
            || meta.hidden_size != MTP_HIDDEN_SIZE
            || meta.hc_count != MTP_HC_COUNT
            || meta.hc_hidden != MTP_HC_HIDDEN
            || meta.hc_lowrank != MTP_HC_LOWRANK
        {
            return Ok(None);
        }
        const REQUIRED_KEYS: [&str; 25] = [
            "spec.mtp4.pre_fc_norm_embedding",
            "spec.mtp4.fc_embedding",
            "spec.mtp4.pre_fc_norm_hidden",
            "spec.mtp4.fc_hidden",
            "spec.mtp4.attn_hc.hc_norm",
            "spec.mtp4.attn_hc.w_down_inj",
            "spec.mtp4.attn_hc.w_up",
            "spec.mtp4.self_attn.q_proj",
            "spec.mtp4.self_attn.k_proj",
            "spec.mtp4.self_attn.v_proj",
            "spec.mtp4.self_attn.q_norm",
            "spec.mtp4.self_attn.k_norm",
            "spec.mtp4.self_attn.o_proj",
            "spec.mtp4.mlp_hc.hc_norm",
            "spec.mtp4.mlp_hc.w_down_inj",
            "spec.mtp4.mlp_hc.w_up",
            "spec.mtp4.moe.router_gate",
            "spec.mtp4.moe.experts_w13",
            "spec.mtp4.moe.experts_w2",
            "spec.mtp4.moe.shared_w13",
            "spec.mtp4.moe.shared_w2",
            "spec.mtp4.moe.shared_gate",
            "spec.mtp4.final_hc.hc_norm",
            "spec.mtp4.final_hc.w_down_inj",
            "spec.mtp4.final_hc.w_up",
        ];
        if !REQUIRED_KEYS.iter().all(|k| gpu_map.contains_key(*k)) {
            return Ok(None);
        }

        runtime.set_device(device_id)?;
        let take = |map: &mut HashMap<String, LoadedGpuTensor>, k: &str| -> Result<DeviceBuffer> {
            map.remove(k)
                .map(|t| t.buffer)
                .ok_or_else(|| Sm75Error::Loader(format!(".sm75pack missing '{k}'")))
        };

        let pre_fc_norm_embedding = take(gpu_map, "spec.mtp4.pre_fc_norm_embedding")?;
        let fc_embedding = take(gpu_map, "spec.mtp4.fc_embedding")?;
        let pre_fc_norm_hidden = take(gpu_map, "spec.mtp4.pre_fc_norm_hidden")?;
        let fc_hidden = take(gpu_map, "spec.mtp4.fc_hidden")?;
        let attn_hc = MtpHcBlockWeights {
            hc_norm: take(gpu_map, "spec.mtp4.attn_hc.hc_norm")?,
            w_down_inj: take(gpu_map, "spec.mtp4.attn_hc.w_down_inj")?,
            w_up: take(gpu_map, "spec.mtp4.attn_hc.w_up")?,
            has_inject: meta.attn_hc_has_inject,
        };
        let self_attn = MtpQsaWeights {
            q_proj: take(gpu_map, "spec.mtp4.self_attn.q_proj")?,
            k_proj: take(gpu_map, "spec.mtp4.self_attn.k_proj")?,
            v_proj: take(gpu_map, "spec.mtp4.self_attn.v_proj")?,
            q_norm: take(gpu_map, "spec.mtp4.self_attn.q_norm")?,
            k_norm: take(gpu_map, "spec.mtp4.self_attn.k_norm")?,
            o_proj: take(gpu_map, "spec.mtp4.self_attn.o_proj")?,
            has_indexer_in_ckpt: meta.qsa_has_indexer_in_ckpt,
        };
        let mlp_hc = MtpHcBlockWeights {
            hc_norm: take(gpu_map, "spec.mtp4.mlp_hc.hc_norm")?,
            w_down_inj: take(gpu_map, "spec.mtp4.mlp_hc.w_down_inj")?,
            w_up: take(gpu_map, "spec.mtp4.mlp_hc.w_up")?,
            has_inject: meta.mlp_hc_has_inject,
        };
        let moe = MtpMoeWeights {
            router_gate: take(gpu_map, "spec.mtp4.moe.router_gate")?,
            experts_w13: take(gpu_map, "spec.mtp4.moe.experts_w13")?,
            experts_w2: take(gpu_map, "spec.mtp4.moe.experts_w2")?,
            shared_w13: take(gpu_map, "spec.mtp4.moe.shared_w13")?,
            shared_w2: take(gpu_map, "spec.mtp4.moe.shared_w2")?,
            shared_gate: take(gpu_map, "spec.mtp4.moe.shared_gate")?,
            num_experts: meta.moe_num_experts,
            expert_start: meta.moe_expert_start,
            num_local_experts: meta.moe_num_local_experts,
            local_inter: meta.moe_local_inter,
            shared_inter_local: meta.moe_shared_inter_local,
        };
        let final_hc_mixer = MtpHcBlockWeights {
            hc_norm: take(gpu_map, "spec.mtp4.final_hc.hc_norm")?,
            w_down_inj: take(gpu_map, "spec.mtp4.final_hc.w_down_inj")?,
            w_up: take(gpu_map, "spec.mtp4.final_hc.w_up")?,
            has_inject: meta.final_hc_has_inject,
        };

        let qsa_q_heads = meta.qsa_q_heads;
        let qsa_kv_heads = meta.qsa_kv_heads;
        let max_seq_slots = max_num_seqs.max(1);
        let bytes_per_page_kv = 2 * MTP_QSA_PAGE_SIZE * qsa_kv_heads * MTP_QSA_HEAD_DIM * 2;
        let max_pages_total = (MTP_MAX_KV_BYTES_PER_RANK / bytes_per_page_kv).max(max_seq_slots);
        let pages_per_seq = (max_pages_total / max_seq_slots).clamp(1, MTP_DEFAULT_PAGES_PER_SEQ);
        let window_tokens = pages_per_seq * MTP_QSA_PAGE_SIZE;
        let total_kv_blocks = max_seq_slots * pages_per_seq;
        let single_cache_bytes =
            total_kv_blocks * MTP_QSA_PAGE_SIZE * qsa_kv_heads * MTP_QSA_HEAD_DIM * 2;
        let k_cache = runtime.alloc_device(single_cache_bytes)?;
        let v_cache = runtime.alloc_device(single_cache_bytes)?;
        let mut humming_locks = runtime.alloc_device(16_384 * std::mem::size_of::<i32>())?;
        if runtime.backend() == CudaBackend::RealCuda {
            let zero_stream = runtime.create_stream()?;
            humming_locks.zero_async(&zero_stream)?;
            zero_stream.synchronize()?;
        }
        let mtp_pending_seam_hidden = runtime.alloc_device(max_seq_slots * meta.hc_hidden * 2)?;
        let eff_spec = (num_spec_tokens as usize).max(1);
        let mut supergraph = Mtp4SuperGraphState::new(
            runtime,
            max_seq_slots,
            eff_spec,
            meta.hc_hidden,
            meta.hidden_size,
            tp,
        )?;
        supergraph.enabled =
            supergraph.enabled && crate::context::cuda_graph_enabled_for_config(config);
        let weights_vram_bytes = (pre_fc_norm_embedding.len()
            + fc_embedding.len()
            + pre_fc_norm_hidden.len()
            + fc_hidden.len()
            + k_cache.len()
            + v_cache.len()
            + mtp_pending_seam_hidden.len()) as u64
            + attn_hc.vram_bytes()
            + self_attn.vram_bytes()
            + mlp_hc.vram_bytes()
            + moe.vram_bytes()
            + final_hc_mixer.vram_bytes()
            + supergraph.vram_bytes();
        tracing::info!(
            rank,
            world_size,
            ep,
            device_id,
            num_spec_tokens = eff_spec,
            total_vram_mib = weights_vram_bytes / (1024 * 1024),
            "hydrated Qwen4MtpGpuDrafter directly from .sm75pack v2 (zero safetensors I/O)"
        );

        Ok(Some(Self {
            num_spec_tokens: eff_spec,
            hidden_size: meta.hidden_size,
            hc_count: meta.hc_count,
            hc_hidden: meta.hc_hidden,
            hc_lowrank: meta.hc_lowrank,
            qsa_q_heads,
            qsa_kv_heads,
            max_seq_slots,
            pages_per_seq,
            window_tokens,
            total_kv_blocks,
            pre_fc_norm_embedding,
            fc_embedding,
            pre_fc_norm_hidden,
            fc_hidden,
            attn_hc,
            self_attn,
            mlp_hc,
            moe,
            final_hc_mixer,
            k_cache,
            v_cache,
            num_sms: query_device_sm_count(runtime, device_id),
            humming_locks,
            mtp_kv_lens: vec![0u32; max_seq_slots],
            mtp_ring_pos: vec![0u32; max_seq_slots],
            mtp_last_base_len: vec![0u32; max_seq_slots],
            mtp_last_base_ring: vec![0u32; max_seq_slots],
            mtp_has_pending_drafts: vec![false; max_seq_slots],
            mtp_last_pos: vec![0u32; max_seq_slots],
            mtp_prefilled_up_to_pos: vec![0u32; max_seq_slots],
            mtp_pending_seam_hidden,
            mtp_has_pending_seam: vec![false; max_seq_slots],
            mtp_pending_seam_pos: vec![0u32; max_seq_slots],
            supergraph,
            hot_vocab_head: None,
            weights_vram_bytes,
        }))
    }

    #[inline]
    pub fn num_spec_tokens(&self) -> usize {
        self.num_spec_tokens
    }

    #[inline]
    pub fn weights_vram_bytes(&self) -> u64 {
        self.weights_vram_bytes
    }

    #[inline]
    pub fn supergraph_enabled(&self) -> bool {
        self.supergraph.enabled
    }

    pub fn set_supergraph_enabled(&mut self, enabled: bool) {
        self.supergraph.enabled = self.supergraph.enabled && enabled;
    }

    #[inline]
    pub fn device_chain_state(&self) -> &DeviceChainVerifyState {
        &self.supergraph.device_chain
    }

    #[inline]
    pub fn shared_workspace_bytes(&self) -> u64 {
        self.supergraph.vram_bytes()
    }

    #[inline]
    pub fn last_device_draft_tokens_ptr(&self) -> (*const i32, usize, usize) {
        self.supergraph.device_chain.last_device_draft_tokens_ptr()
    }

    pub fn set_hot_vocab_head(&mut self, head: Option<HotVocabNvfp4Head>) {
        self.hot_vocab_head = head;
    }

    pub fn reset_seq_slot(&mut self, seq_slot: u32) {
        let idx = seq_slot as usize;
        if idx < self.mtp_kv_lens.len() {
            self.mtp_kv_lens[idx] = 0;
            self.mtp_ring_pos[idx] = 0;
            self.mtp_last_base_len[idx] = 0;
            self.mtp_last_base_ring[idx] = 0;
            self.mtp_has_pending_drafts[idx] = false;
            self.mtp_last_pos[idx] = 0;
            self.mtp_prefilled_up_to_pos[idx] = 0;
            self.mtp_has_pending_seam[idx] = false;
            self.mtp_pending_seam_pos[idx] = 0;
        }
        self.supergraph.device_chain.reset();
    }

    /// Project `[batch_size, H]` through the shared target `lm_head` (honoring `refs.lm_head_int8`
    /// W8A16/W8A8 before falling back to FP16 cuBLAS/Transposed-TC, eliminating P0 silent INT8
    /// weight corruption).
    #[allow(clippy::too_many_arguments)]
    unsafe fn project_lm_head(
        refs: &mut SpecRuntimeRefs<'_>,
        d_sample_h: *const c_void,
        batch_size: usize,
        h: usize,
        vocab_local: usize,
        num_sms: u32,
        locks: *mut i32,
        d_local_logits: *mut c_void,
    ) -> Result<()> {
        // Full-vocab target `lm_head` fallback (hot-vocab NVFP4 draft head is dispatched directly
        // via `refs.aot.lm_head_hot_vocab_nvfp4` in `propose_after_step` with fused 2-stage argmax).
        if let Some(sh) = refs.lm_head_int8.clone() {
            return match sh.mode {
                LmHeadQuantMode::W8A16 | LmHeadQuantMode::Fp16 => refs.aot.int8_gemv_w8a16_group128(
                    d_sample_h,
                    sh.weight.qweight_flat.as_ptr() as *const i8,
                    sh.weight.w_scale.as_ptr() as *const f32,
                    d_local_logits,
                    batch_size as i32,
                    vocab_local as i32,
                    h as i32,
                    i32::from(sh.weight.bs_is_humming_layout),
                    refs.stream.raw(),
                ),
                LmHeadQuantMode::Int8Group128 => {
                    if batch_size <= 8 {
                        refs.aot.int8_gemv_w8a16_group128(
                            d_sample_h,
                            sh.weight.qweight_flat.as_ptr() as *const i8,
                            sh.weight.w_scale.as_ptr() as *const f32,
                            d_local_logits,
                            batch_size as i32,
                            vocab_local as i32,
                            h as i32,
                            i32::from(sh.weight.bs_is_humming_layout),
                            refs.stream.raw(),
                        )
                    } else {
                        let mark = refs.arena.checkpoint();
                        let d_q = refs.arena.alloc((batch_size * h).max(16))?;
                        let d_s = refs.arena.alloc_typed::<f32>(
                            (batch_size * (h / INT8_GROUP_SIZE)).max(1),
                        )?;
                        let sk_locks = if batch_size <= 256 {
                            locks
                        } else {
                            std::ptr::null_mut()
                        };
                        let res = (|| -> Result<()> {
                            refs.aot.quantize_dynamic_group128_fp16_to_int8(
                                d_sample_h,
                                d_q.as_mut_ptr() as *mut i8,
                                d_s.as_mut_ptr() as *mut f32,
                                batch_size as i32,
                                h as i32,
                                refs.stream.raw(),
                            )?;
                            dispatch_w8a8_int8_weight(
                                refs.aot,
                                refs.stream,
                                num_sms,
                                sk_locks,
                                batch_size,
                                vocab_local,
                                h,
                                d_q.as_ptr() as *const i8,
                                d_s.as_ptr() as *const f32,
                                &sh.weight,
                                d_local_logits,
                            )
                        })();
                        refs.arena.restore(mark);
                        res
                    }
                }
            };
        }
        if refs.lm_head_tp.is_null() {
            return Err(Sm75Error::InvalidConfig(
                "MTP4 requires non-null lm_head_tp when lm_head_int8 is None".to_string(),
            ));
        }
        if (2..=8).contains(&batch_size) && refs.aot.has_transposed_tc_gemm() {
            match refs.aot.transposed_tc_gemm_fp16_m2_8(
                d_sample_h,
                refs.lm_head_tp,
                d_local_logits,
                batch_size as i32,
                vocab_local as i32,
                h as i32,
                refs.stream.raw(),
            ) {
                Ok(()) => return Ok(()),
                Err(Sm75Error::AotKernel {
                    status: SM75_ERR_UNSUPPORTED,
                    ..
                }) => {}
                Err(err) => return Err(err),
            }
        }
        refs.cublas.gemm_f16_row_major_nt(
            batch_size as i32,
            vocab_local as i32,
            h as i32,
            1.0,
            d_sample_h,
            refs.lm_head_tp,
            0.0,
            d_local_logits,
        )
    }

    /// 2-stage KV-only Prefill kernel runner for a contiguous chunk of `chunk_len` (`<= 512`)
    /// target multi-stream hidden states:
    ///   Stage 1: `pre_fc_norm_hidden` -> `fc_hidden` (+ optional offset-successor token embed)
    ///            -> `attn_hyper_connection` (`d_block_in`)
    ///   Stage 2: `k_proj`/`v_proj` -> `k_norm` -> K-only `qsa_neox_partial_rope_fp16`
    ///            -> `qsa_kv_quant_store` into `self.k_cache` / `self.v_cache`.
    #[allow(clippy::too_many_arguments)]
    unsafe fn ingest_kv_rows_chunk(
        &self,
        refs: &mut SpecRuntimeRefs<'_>,
        d_multi_hidden_chunk: *const c_void,
        opt_token_ids: Option<&[i32]>,
        positions: &[i32],
        slot_mappings: &[i64],
    ) -> Result<()> {
        let count = positions.len();
        if count == 0 {
            return Ok(());
        }
        let h = self.hidden_size;
        let hc_h = self.hc_hidden;
        let hc_c = self.hc_count;
        let kv_h = self.qsa_kv_heads;
        let mark = refs.arena.checkpoint();
        let res = (|refs: &mut SpecRuntimeRefs<'_>| -> Result<()> {
            let d_pos = refs.arena.alloc_typed::<i32>(count)?;
            let d_slots = refs.arena.alloc_typed::<i64>(count)?;
            let d_h_norm = refs.arena.alloc(count * hc_h * 2)?;
            let d_hc_streams = refs.arena.alloc(count * hc_h * 2)?;
            let d_block_in = refs.arena.alloc(count * h * 2)?;
            let d_k = refs.arena.alloc(count * kv_h * MTP_QSA_HEAD_DIM * 2)?;
            let d_v = refs.arena.alloc(count * kv_h * MTP_QSA_HEAD_DIM * 2)?;

            refs.runtime
                .memcpy_h2d_async(d_pos.as_mut_ptr(), bytemuck::cast_slice(positions), refs.stream)?;
            refs.runtime.memcpy_h2d_async(
                d_slots.as_mut_ptr(),
                bytemuck::cast_slice(slot_mappings),
                refs.stream,
            )?;

            // Stage 1: Multi-hidden projection + optional `#1994` offset-successor token embed.
            refs.aot.rmsnorm_fp16(
                d_multi_hidden_chunk,
                self.pre_fc_norm_hidden.as_ptr(),
                d_h_norm.as_mut_ptr(),
                count as i64,
                hc_h as i32,
                MTP_RMS_EPS,
                1,
                refs.stream.raw(),
            )?;
            refs.cublas.gemm_f16_row_major_nt(
                (count * hc_c) as i32,
                h as i32,
                h as i32,
                1.0,
                d_h_norm.as_ptr(),
                self.fc_hidden.as_ptr(),
                0.0,
                d_hc_streams.as_mut_ptr(),
            )?;

            if let Some(toks) = opt_token_ids {
                let d_toks = refs.arena.alloc_typed::<i32>(count)?;
                let d_emb = refs.arena.alloc(count * h * 2)?;
                let d_emb_norm = refs.arena.alloc(count * h * 2)?;
                let d_emb_proj = refs.arena.alloc(count * h * 2)?;
                refs.runtime.memcpy_h2d_async(
                    d_toks.as_mut_ptr(),
                    bytemuck::cast_slice(toks),
                    refs.stream,
                )?;
                tp_embed_tokens_fp16(refs, d_toks.as_ptr() as *const i32, d_emb.as_mut_ptr(), count, h)?;
                refs.aot.rmsnorm_fp16(
                    d_emb.as_ptr(),
                    self.pre_fc_norm_embedding.as_ptr(),
                    d_emb_norm.as_mut_ptr(),
                    count as i64,
                    h as i32,
                    MTP_RMS_EPS,
                    1,
                    refs.stream.raw(),
                )?;
                refs.cublas.gemm_f16_row_major_nt(
                    count as i32,
                    h as i32,
                    h as i32,
                    1.0,
                    d_emb_norm.as_ptr(),
                    self.fc_embedding.as_ptr(),
                    0.0,
                    d_emb_proj.as_mut_ptr(),
                )?;
                Self::run_hc_block(
                    refs.cublas,
                    refs.runtime,
                    refs.aot,
                    refs.stream,
                    refs.arena,
                    &self.attn_hc,
                    d_hc_streams.as_mut_ptr(),
                    Some(d_emb_proj.as_ptr()),
                    None,
                    d_block_in.as_mut_ptr(),
                    None,
                    count,
                    h,
                    hc_c,
                    self.hc_lowrank,
                )?;
            } else {
                Self::run_hc_block(
                    refs.cublas,
                    refs.runtime,
                    refs.aot,
                    refs.stream,
                    refs.arena,
                    &self.attn_hc,
                    d_hc_streams.as_mut_ptr(),
                    None,
                    None,
                    d_block_in.as_mut_ptr(),
                    None,
                    count,
                    h,
                    hc_c,
                    self.hc_lowrank,
                )?;
            }

            // Stage 2: KV-only projection + k_norm + K-only partial RoPE + paged KV store.
            refs.cublas.gemm_f16_row_major_nt(
                count as i32,
                (kv_h * MTP_QSA_HEAD_DIM) as i32,
                h as i32,
                1.0,
                d_block_in.as_ptr(),
                self.self_attn.k_proj.as_ptr(),
                0.0,
                d_k.as_mut_ptr(),
            )?;
            refs.cublas.gemm_f16_row_major_nt(
                count as i32,
                (kv_h * MTP_QSA_HEAD_DIM) as i32,
                h as i32,
                1.0,
                d_block_in.as_ptr(),
                self.self_attn.v_proj.as_ptr(),
                0.0,
                d_v.as_mut_ptr(),
            )?;
            refs.aot.qk_rmsnorm_fp16(
                d_k.as_mut_ptr(),
                self.self_attn.k_norm.as_ptr(),
                count as i64,
                kv_h as i32,
                MTP_QSA_HEAD_DIM as i32,
                MTP_RMS_EPS,
                1,
                refs.stream.raw(),
            )?;
            refs.aot.qsa_neox_partial_rope_fp16(
                std::ptr::null_mut(),
                d_k.as_mut_ptr(),
                d_pos.as_ptr() as *const i32,
                count as i64,
                0,
                kv_h as i32,
                MTP_QSA_HEAD_DIM as i32,
                MTP_QSA_ROTARY_DIM,
                MTP_ROPE_THETA,
                refs.stream.raw(),
            )?;
            refs.aot.qsa_kv_quant_store(
                d_k.as_ptr(),
                d_v.as_ptr(),
                d_slots.as_ptr() as *const i64,
                self.k_cache.raw_mut_ptr(),
                self.v_cache.raw_mut_ptr(),
                count as i32,
                kv_h as i32,
                MTP_QSA_HEAD_DIM as i32,
                MTP_QSA_PAGE_SIZE as i32,
                Sm75QsaKvFormat::Fp16 as i32,
                1.0,
                1.0,
                refs.stream.raw(),
            )?;
            Ok(())
        })(refs);
        refs.arena.restore(mark);
        res
    }

    /// 2-stage KV-only Prefill ingestion (`#1994` offset-successor semantics: row `t` consumes
    /// token `t + 1`) populating MTP4's paged KV ring on prefill chunks.
    #[allow(clippy::too_many_arguments)]
    pub fn on_prefill_context(
        &mut self,
        refs: &mut SpecRuntimeRefs<'_>,
        seq_slots: &[u32],
        seq_start_positions: &[u32],
        seq_token_counts: &[u32],
        d_mtp_multi_hidden: *const c_void,
    ) -> Result<()> {
        self.on_prefill_context_with_tokens(
            refs,
            seq_slots,
            seq_start_positions,
            seq_token_counts,
            d_mtp_multi_hidden,
            None,
        )
    }

    /// 2-stage KV-only Prefill ingestion with optional flat prompt `token_ids` for exact `#1994`
    /// offset-successor `(h_t, tok_{t+1})` pairing across chunked prefill seam boundaries.
    #[allow(clippy::too_many_arguments)]
    pub fn on_prefill_context_with_tokens(
        &mut self,
        refs: &mut SpecRuntimeRefs<'_>,
        seq_slots: &[u32],
        seq_start_positions: &[u32],
        seq_token_counts: &[u32],
        d_mtp_multi_hidden: *const c_void,
        all_token_ids: Option<&[u32]>,
    ) -> Result<()> {
        let num_seqs = seq_slots.len();
        if num_seqs == 0 {
            return Ok(());
        }
        let is_real = refs.runtime.backend() == CudaBackend::RealCuda && !d_mtp_multi_hidden.is_null();
        let row_bytes = self.hc_hidden * 2;
        let win = self.window_tokens;

        let mut row_cursor = 0usize;
        for s_idx in 0..num_seqs {
            let cnt = seq_token_counts.get(s_idx).copied().unwrap_or(0) as usize;
            let start_pos = seq_start_positions.get(s_idx).copied().unwrap_or(0);
            let slot = (seq_slots[s_idx] as usize) % self.max_seq_slots;
            let seq_row_off = row_cursor;
            row_cursor += cnt;
            if cnt == 0 {
                continue;
            }

            if start_pos == 0 || start_pos < self.mtp_prefilled_up_to_pos[slot] {
                self.reset_seq_slot(slot as u32);
            }

            let seam_active = self.mtp_has_pending_seam[slot]
                && self.mtp_pending_seam_pos[slot].saturating_add(1) == start_pos;
            let interior_pairs = cnt.saturating_sub(1);
            let total_pairs = interior_pairs + usize::from(seam_active);

            // Skip head pairs that would immediately be overwritten by later pairs in this chunk.
            let skip_pairs = total_pairs.saturating_sub(win);
            let mut cur_len = self.mtp_kv_lens[slot] as usize;
            let mut cur_ring = (self.mtp_ring_pos[slot] as usize) % win;
            if skip_pairs > 0 {
                cur_len = (cur_len + skip_pairs).min(win);
                cur_ring = (cur_ring + skip_pairs) % win;
            }

            let seq_toks = all_token_ids.and_then(|all| all.get(seq_row_off..seq_row_off + cnt));

            // 1. Optional seam pair `(pending_seam_hidden[slot], chunk_tok[0])` at RoPE pos `start_pos`.
            let mut pair_idx = 0usize;
            if seam_active {
                if pair_idx >= skip_pairs {
                    if is_real {
                        let pos_i32 = [start_pos as i32];
                        let phys_slot = [(slot * win + cur_ring) as i64];
                        let tok_arr = seq_toks.map(|ts| [ts[0] as i32]);
                        unsafe {
                            let seam_ptr = (self.mtp_pending_seam_hidden.as_ptr() as *const u8)
                                .add(slot * row_bytes)
                                as *const c_void;
                            self.ingest_kv_rows_chunk(
                                refs,
                                seam_ptr,
                                tok_arr.as_ref().map(|a| &a[..]),
                                &pos_i32,
                                &phys_slot,
                            )?;
                        }
                    }
                    cur_len = (cur_len + 1).min(win);
                    cur_ring = (cur_ring + 1) % win;
                }
                pair_idx += 1;
            }

            // 2. Interior pairs `(h[t], tok[t + 1])` at RoPE pos `start_pos + t + 1` in chunks <= 512.
            let start_t = skip_pairs.saturating_sub(pair_idx);
            let mut t = start_t;
            while t < interior_pairs {
                let c = (interior_pairs - t).min(MTP_PREFILL_CHUNK);
                if is_real {
                    let mut pos_vec = Vec::with_capacity(c);
                    let mut slot_vec = Vec::with_capacity(c);
                    let mut tok_vec = seq_toks.map(|_| Vec::with_capacity(c));
                    for j in 0..c {
                        pos_vec.push((start_pos + (t + j + 1) as u32) as i32);
                        slot_vec.push((slot * win + cur_ring) as i64);
                        if let (Some(tv), Some(st)) = (tok_vec.as_mut(), seq_toks) {
                            tv.push(st[t + j + 1] as i32);
                        }
                        cur_len = (cur_len + 1).min(win);
                        cur_ring = (cur_ring + 1) % win;
                    }
                    unsafe {
                        let h_ptr = (d_mtp_multi_hidden as *const u8)
                            .add((seq_row_off + t) * row_bytes)
                            as *const c_void;
                        self.ingest_kv_rows_chunk(
                            refs,
                            h_ptr,
                            tok_vec.as_deref(),
                            &pos_vec,
                            &slot_vec,
                        )?;
                    }
                } else {
                    cur_len = (cur_len + c).min(win);
                    cur_ring = (cur_ring + c) % win;
                }
                t += c;
            }

            // Save final row `h[cnt - 1]` as pending seam for next prefill chunk (if non-final).
            if is_real {
                unsafe {
                    let src = (d_mtp_multi_hidden as *const u8)
                        .add((seq_row_off + cnt - 1) * row_bytes)
                        as *const c_void;
                    let dst = (self.mtp_pending_seam_hidden.as_mut_ptr() as *mut u8)
                        .add(slot * row_bytes) as *mut c_void;
                    refs.runtime.memcpy_d2d_async(dst, src, row_bytes, refs.stream)?;
                }
            }
            self.mtp_has_pending_seam[slot] = true;
            self.mtp_pending_seam_pos[slot] = start_pos + (cnt as u32) - 1;
            self.mtp_kv_lens[slot] = cur_len as u32;
            self.mtp_ring_pos[slot] = cur_ring as u32;
            self.mtp_last_base_len[slot] = cur_len as u32;
            self.mtp_last_base_ring[slot] = cur_ring as u32;
            self.mtp_has_pending_drafts[slot] = false;
            self.mtp_last_pos[slot] = start_pos + (cnt as u32);
            self.mtp_prefilled_up_to_pos[slot] = start_pos + (cnt as u32);
        }
        Ok(())
    }

    /// Execute one HyperConnection block (`attn_hc`, `mlp_hc`, or `final_hc_mixer`).
    /// When `pending_block_out` is `Some` and `pending_inj_logits` is `None`, fuses
    /// `hc_streams[t, s, d] += pending_block_out[t, d]` (unit scale `1.0`) with `hc_norm`!
    #[allow(clippy::too_many_arguments)]
    unsafe fn run_hc_block(
        cublas: &CublasHandle,
        runtime: &CudaRuntime,
        aot: &Sm75AotLibrary,
        stream: &CudaStream,
        arena: &mut StaticArena,
        hc: &MtpHcBlockWeights,
        hc_streams: *mut c_void,
        pending_block_out: Option<*const c_void>,
        pending_inj_logits: Option<*const c_void>,
        out_block_in: *mut c_void,
        out_next_inj: Option<*mut c_void>,
        num_tokens: usize,
        hidden_size: usize,
        hc_count: usize,
        hc_lowrank: usize,
    ) -> Result<()> {
        let hc_hidden = hidden_size * hc_count;
        let mark = arena.checkpoint();
        let res = (|arena: &mut StaticArena| -> Result<()> {
            let d_xn = arena.alloc(num_tokens * hc_hidden * 2)?;
            let d_down_act = arena.alloc(num_tokens * hc_lowrank * 2)?;
            let d_gate = arena.alloc(num_tokens * hc_hidden * 2)?;

            let out_res_ptr = if pending_block_out.is_some() {
                hc_streams
            } else {
                std::ptr::null_mut()
            };
            aot.hc_combine_norm_fp16(
                hc_streams,
                pending_block_out.unwrap_or(std::ptr::null()),
                pending_inj_logits.unwrap_or(std::ptr::null()),
                hc.hc_norm.as_ptr(),
                out_res_ptr,
                d_xn.as_mut_ptr(),
                num_tokens as i64,
                hidden_size as i32,
                hc_count as i32,
                MTP_RMS_EPS,
                stream.raw(),
            )?;

            let d_down_ptr: *const c_void = if num_tokens == 1 && hc.has_inject {
                let d_down_inj = arena.alloc((hc_lowrank + hc_count) * 2)?;
                cublas.gemm_f16_row_major_nt(
                    1,
                    (hc_lowrank + hc_count) as i32,
                    hc_hidden as i32,
                    1.0,
                    d_xn.as_ptr(),
                    hc.w_down_inj.as_ptr(),
                    0.0,
                    d_down_inj.as_mut_ptr(),
                )?;
                if let Some(inj_dst) = out_next_inj {
                    let inj_src =
                        (d_down_inj.as_ptr() as *const u8).add(hc_lowrank * 2) as *const c_void;
                    runtime.memcpy_d2d_async(inj_dst, inj_src, hc_count * 2, stream)?;
                }
                d_down_inj.as_ptr()
            } else {
                let d_down = arena.alloc(num_tokens * hc_lowrank * 2)?;
                cublas.gemm_f16_row_major_nt(
                    num_tokens as i32,
                    hc_lowrank as i32,
                    hc_hidden as i32,
                    1.0,
                    d_xn.as_ptr(),
                    hc.w_down_inj.as_ptr(),
                    0.0,
                    d_down.as_mut_ptr(),
                )?;
                if hc.has_inject {
                    if let Some(inj_dst) = out_next_inj {
                        let w_inj_ptr = (hc.w_down_inj.as_ptr() as *const u8)
                            .add(hc_lowrank * hc_hidden * 2)
                            as *const c_void;
                        cublas.gemm_f16_row_major_nt(
                            num_tokens as i32,
                            hc_count as i32,
                            hc_hidden as i32,
                            1.0,
                            d_xn.as_ptr(),
                            w_inj_ptr,
                            0.0,
                            inj_dst,
                        )?;
                    }
                }
                d_down.as_ptr()
            };

            aot.hc_silu_div_fp16(
                d_down_ptr,
                d_down_act.as_mut_ptr(),
                num_tokens as i64,
                hc_lowrank as i32,
                hc_count as i32,
                stream.raw(),
            )?;
            cublas.gemm_f16_row_major_nt(
                num_tokens as i32,
                hc_hidden as i32,
                hc_lowrank as i32,
                1.0,
                d_down_act.as_ptr(),
                hc.w_up.as_ptr(),
                0.0,
                d_gate.as_mut_ptr(),
            )?;
            aot.hc_gate_mix_fp16(
                d_xn.as_ptr(),
                d_gate.as_ptr(),
                out_block_in,
                num_tokens as i64,
                hidden_size as i32,
                hc_count as i32,
                stream.raw(),
            )?;
            Ok(())
        })(arena);
        arena.restore(mark);
        res
    }

    /// Execute `num_spec_tokens` (4) autoregressive native MTP steps starting from
    /// `d_mtp_multi_hidden[row_of_committed_anchor]` and `bonus_tokens`.
    #[allow(clippy::too_many_arguments)]
    pub fn propose_after_step(
        &mut self,
        refs: &mut SpecRuntimeRefs<'_>,
        seq_slots: &[u32],
        bonus_tokens: &[u32],
        next_positions: &[u32],
        row_offsets: &[usize],
        committed_counts: &[usize],
        d_mtp_multi_hidden: *const c_void,
    ) -> Result<Vec<Vec<u32>>> {
        let batch_size = seq_slots.len();
        let k_steps = self.num_spec_tokens;
        if batch_size == 0 || k_steps == 0 {
            return Ok(vec![Vec::new(); batch_size]);
        }
        if d_mtp_multi_hidden.is_null() {
            return Err(Sm75Error::InvalidConfig(
                "MTP4 propose_after_step requires non-null d_mtp_multi_hidden".to_string(),
            ));
        }
        if bonus_tokens.len() < batch_size
            || next_positions.len() < batch_size
            || row_offsets.len() < batch_size
            || committed_counts.len() < batch_size
        {
            return Err(Sm75Error::InvalidConfig(format!(
                "MTP4 propose_after_step slice length mismatch for batch_size={batch_size}"
            )));
        }

        let vocab_local = refs.vocab_end.saturating_sub(refs.vocab_start) as usize;
        if vocab_local == 0 || (refs.lm_head_int8.is_none() && refs.lm_head_tp.is_null()) {
            return Err(Sm75Error::InvalidConfig(
                "MTP4 requires valid shared lm_head_int8 or FP16 lm_head_tp and non-zero vocab_local"
                    .to_string(),
            ));
        }

        let h = self.hidden_size;
        let hc_h = self.hc_hidden;
        let hc_c = self.hc_count;
        let q_h = self.qsa_q_heads;
        let kv_h = self.qsa_kv_heads;
        let win = self.window_tokens;
        let top_k = refs.config.effective_moe_top_k() as usize;
        let alpha_max = if refs.config.moe_norm_calibration {
            refs.config.moe_alpha_max
        } else {
            0.0f32
        };

        // Resolve per-sequence starting MTP KV ring offset (`base_lens[b]`, `base_rings[b]`),
        // ingesting any un-ingested prompt prefix rows (single-chunk or final prefill chunk) or
        // un-cached 100%-accepted tail draft row via 2-stage KV-only prefill before step 0!
        let mut base_lens = Vec::with_capacity(batch_size);
        let mut base_rings = Vec::with_capacity(batch_size);
        let mut norm_slots = Vec::with_capacity(batch_size);
        let mut h_block_table = vec![-1i32; batch_size * self.pages_per_seq];
        let mut h_token_to_req = Vec::with_capacity(batch_size);

        for b in 0..batch_size {
            let slot = (seq_slots[b] as usize) % self.max_seq_slots;
            norm_slots.push(slot);
            h_token_to_req.push(b as i32);

            let pos = next_positions[b];
            let cnt = committed_counts[b].max(1);
            if pos == 0 || pos < self.mtp_last_pos[slot] {
                self.reset_seq_slot(slot as u32);
            }

            if self.mtp_has_pending_drafts[slot] {
                // Previous call wrote KVs for step 0 (`prev_base`) and steps `1..k_steps-1`.
                // Preserve accepted draft KVs; if all `k_steps` drafts were accepted (`acc == k_steps`),
                // ingest the single tail accepted row `r0 + k_steps - 1` so zero KV holes occur!
                let accepted_drafts = cnt.saturating_sub(1);
                let max_prev_draft_kvs = k_steps.saturating_sub(1);
                let preserved = accepted_drafts.min(max_prev_draft_kvs);
                let delta_preserved = 1 + preserved;
                let mut cur_len = ((self.mtp_last_base_len[slot] as usize) + delta_preserved).min(win);
                let mut cur_ring = ((self.mtp_last_base_ring[slot] as usize) + delta_preserved) % win;

                if accepted_drafts > max_prev_draft_kvs
                    && refs.runtime.backend() == CudaBackend::RealCuda
                {
                    let extra = accepted_drafts - max_prev_draft_kvs;
                    let start_j = max_prev_draft_kvs;
                    let row_bytes = hc_h * 2;
                    let mut pos_vec = Vec::with_capacity(extra);
                    let mut slot_vec = Vec::with_capacity(extra);
                    for j in 0..extra {
                        let row_pos = pos.saturating_sub((extra - j) as u32);
                        pos_vec.push(row_pos as i32);
                        slot_vec.push((slot * win + cur_ring) as i64);
                        cur_len = (cur_len + 1).min(win);
                        cur_ring = (cur_ring + 1) % win;
                    }
                    unsafe {
                        let h_ptr = (d_mtp_multi_hidden as *const u8)
                            .add((row_offsets[b] + start_j) * row_bytes)
                            as *const c_void;
                        self.ingest_kv_rows_chunk(refs, h_ptr, None, &pos_vec, &slot_vec)?;
                    }
                } else if accepted_drafts > max_prev_draft_kvs {
                    let extra = accepted_drafts - max_prev_draft_kvs;
                    cur_len = (cur_len + extra).min(win);
                    cur_ring = (cur_ring + extra) % win;
                }
                base_lens.push(cur_len as u32);
                base_rings.push(cur_ring as u32);
            } else {
                // Fresh / final prefill chunk: if `cnt > 1` or a pending seam exists and hasn't been
                // ingested by `on_prefill_context`, populate MTP KV with the `cnt - 1` prefix rows now!
                let chunk_start = pos.saturating_sub(cnt as u32);
                if (cnt > 1 || self.mtp_has_pending_seam[slot])
                    && chunk_start >= self.mtp_prefilled_up_to_pos[slot]
                {
                    let row_bytes = hc_h * 2;
                    unsafe {
                        let seq_ptr = (d_mtp_multi_hidden as *const u8)
                            .add(row_offsets[b] * row_bytes)
                            as *const c_void;
                        self.on_prefill_context(
                            refs,
                            &[slot as u32],
                            &[chunk_start],
                            &[cnt as u32],
                            seq_ptr,
                        )?;
                    }
                }
                self.mtp_has_pending_seam[slot] = false;
                base_lens.push(self.mtp_kv_lens[slot]);
                base_rings.push(self.mtp_ring_pos[slot]);
            }

            let page_base = (slot * self.pages_per_seq) as i32;
            let row_off = b * self.pages_per_seq;
            for p in 0..self.pages_per_seq {
                h_block_table[row_off + p] = page_base + p as i32;
            }
        }

        // Activate §11s MTP4 Super-Graph primitives (`mtp_sync_compact`, `mtp_advance_draft_step`,
        // `lm_head_hot_vocab_nvfp4`) gated by `refs.aot.has_*()`!
        let can_sync_compact = self.supergraph.enabled
            && crate::context::cuda_graph_enabled_for_config(refs.config)
            && refs.runtime.backend() == CudaBackend::RealCuda
            && batch_size <= self.supergraph.max_batch
            && k_steps <= self.supergraph.num_spec_tokens
            && refs.aot.has_mtp_sync_compact()
            && (0..batch_size).all(|b| {
                let cnt = committed_counts[b].max(1) as u32;
                next_positions[b] >= cnt
            });
        let use_in_graph_advance = can_sync_compact && refs.aot.has_mtp_advance_draft_step();
        let can_p2p_top1 = refs.world_size > 1
            && refs.world_size <= 8
            && batch_size <= SPEC_DEVICE_CHAIN_MAX_BATCH
            && refs.aot.has_p2p_top1_reduce_fp16()
            && refs
                .p2p_buffers
                .is_some_and(|p| p.peers_initialized && p.max_elems >= ((batch_size + 1) & !1) * 4);
        let zero_sync_device_chain =
            use_in_graph_advance && (refs.world_size <= 1 || can_p2p_top1);
        let use_hot_vocab = self
            .hot_vocab_head
            .as_ref()
            .is_some_and(|hv| {
                hv.hot_vocab_size > 0 && (!hv.w_is_vec4 || (hv.hot_vocab_size % 32) == 0)
            })
            && refs.aot.has_lm_head_hot_vocab_nvfp4()
            && (h % 32) == 0;

        let locks = self.humming_locks.raw_mut_ptr() as *mut i32;
        let num_sms = self.num_sms;
        let peer_gather_ptr = self.supergraph.d_peer_gather.raw_mut_ptr();
        let peer_gather_cap = self.supergraph.peer_gather_cap_elems;
        let step_mark = refs.arena.checkpoint();
        let res = (|refs: &mut SpecRuntimeRefs<'_>| -> Result<Vec<Vec<u32>>> {
            let d_block_table = refs.arena.alloc_typed::<i32>(batch_size * self.pages_per_seq)?;
            let d_token_to_req = refs.arena.alloc_typed::<i32>(batch_size)?;
            let d_cur_toks = refs.arena.alloc_typed::<i32>(batch_size)?;
            let d_pos = refs.arena.alloc_typed::<i32>(batch_size)?;
            let d_slot_mapping = refs.arena.alloc_typed::<i64>(batch_size)?;
            let d_vis_lens = refs.arena.alloc_typed::<i32>(batch_size)?;

            let d_cur_multi_hidden = refs.arena.alloc(batch_size * hc_h * 2)?;
            let d_emb = refs.arena.alloc(batch_size * h * 2)?;
            let d_emb_norm = refs.arena.alloc(batch_size * h * 2)?;
            let d_emb_proj = refs.arena.alloc(batch_size * h * 2)?;
            let d_h_norm = refs.arena.alloc(batch_size * hc_h * 2)?;
            let d_hc_streams = refs.arena.alloc(batch_size * hc_h * 2)?;
            let d_block_in = refs.arena.alloc(batch_size * h * 2)?;
            let d_block_out = refs.arena.alloc(batch_size * h * 2)?;
            let d_inj_logits = refs.arena.alloc(batch_size * hc_c * 2)?;
            let d_sample_h = refs.arena.alloc(batch_size * h * 2)?;

            let mut cur_tokens: Vec<i32> = bonus_tokens[..batch_size]
                .iter()
                .map(|&t| t as i32)
                .collect();

            let (active_mh_ptr, active_mh_mut, active_tok_ptr, active_pos_ptr, active_slot_ptr, active_vis_ptr) =
                if can_sync_compact {
                    let d_row_offs = refs.arena.alloc_typed::<i32>(batch_size)?;
                    let d_acc_lens = refs.arena.alloc_typed::<i32>(batch_size)?;
                    let d_start_pos = refs.arena.alloc_typed::<i32>(batch_size)?;
                    let mut h_row_offs = Vec::with_capacity(batch_size);
                    let mut h_acc_lens = Vec::with_capacity(batch_size);
                    let mut h_slots_i32 = Vec::with_capacity(batch_size);
                    let mut h_start_pos = Vec::with_capacity(batch_size);
                    let mut h_slot_lens = vec![0i32; self.max_seq_slots];
                    let mut h_slot_rings = vec![0i32; self.max_seq_slots];
                    let mut total_target_rows = 1usize;
                    for b in 0..batch_size {
                        let slot = norm_slots[b];
                        let r0 = row_offsets[b];
                        let cnt = committed_counts[b].max(1);
                        let acc = cnt.saturating_sub(1);
                        total_target_rows = total_target_rows.max(r0 + cnt);
                        h_row_offs.push(r0 as i32);
                        h_acc_lens.push(acc as i32);
                        h_slots_i32.push(slot as i32);
                        h_start_pos.push((next_positions[b] - (acc as u32) - 1) as i32);
                        h_slot_lens[slot] = base_lens[b] as i32;
                        h_slot_rings[slot] = ((base_rings[b] as usize) % win) as i32;
                    }
                    unsafe {
                        refs.runtime.memcpy_h2d_async(
                            d_block_table.as_mut_ptr(),
                            bytemuck::cast_slice(&h_block_table),
                            refs.stream,
                        )?;
                        refs.runtime.memcpy_h2d_async(
                            d_token_to_req.as_mut_ptr(),
                            bytemuck::cast_slice(&h_token_to_req),
                            refs.stream,
                        )?;
                        refs.runtime.memcpy_h2d_async(
                            d_row_offs.as_mut_ptr(),
                            bytemuck::cast_slice(&h_row_offs),
                            refs.stream,
                        )?;
                        refs.runtime.memcpy_h2d_async(
                            d_acc_lens.as_mut_ptr(),
                            bytemuck::cast_slice(&h_acc_lens),
                            refs.stream,
                        )?;
                        refs.runtime.memcpy_h2d_async(
                            self.supergraph.d_seq_slots.raw_mut_ptr(),
                            bytemuck::cast_slice(&h_slots_i32),
                            refs.stream,
                        )?;
                        refs.runtime.memcpy_h2d_async(
                            d_start_pos.as_mut_ptr(),
                            bytemuck::cast_slice(&h_start_pos),
                            refs.stream,
                        )?;
                        refs.runtime.memcpy_h2d_async(
                            self.supergraph.d_cur_toks.raw_mut_ptr(),
                            bytemuck::cast_slice(&cur_tokens),
                            refs.stream,
                        )?;
                        refs.runtime.memcpy_h2d_async(
                            self.supergraph.d_slot_kv_lens.raw_mut_ptr(),
                            bytemuck::cast_slice(&h_slot_lens),
                            refs.stream,
                        )?;
                        refs.runtime.memcpy_h2d_async(
                            self.supergraph.d_slot_ring_pos.raw_mut_ptr(),
                            bytemuck::cast_slice(&h_slot_rings),
                            refs.stream,
                        )?;
                        refs.aot.mtp_sync_compact(
                            d_mtp_multi_hidden,
                            std::ptr::null(),
                            d_row_offs.as_ptr() as *const i32,
                            d_acc_lens.as_ptr() as *const i32,
                            self.supergraph.d_seq_slots.as_ptr() as *const i32,
                            d_start_pos.as_ptr() as *const i32,
                            self.supergraph.d_slot_kv_lens.raw_mut_ptr() as *mut i32,
                            self.supergraph.d_slot_ring_pos.raw_mut_ptr() as *mut i32,
                            self.supergraph.d_cur_multi_hidden.raw_mut_ptr(),
                            std::ptr::null_mut(),
                            self.supergraph.d_cur_pos.raw_mut_ptr() as *mut i32,
                            self.supergraph.d_cur_kv_lens.raw_mut_ptr() as *mut i32,
                            self.supergraph.d_cur_ring_pos.raw_mut_ptr() as *mut i32,
                            self.supergraph.d_cur_kv_slots.raw_mut_ptr() as *mut i64,
                            batch_size as i32,
                            total_target_rows as i32,
                            self.max_seq_slots as i32,
                            win as i32,
                            hc_h as i32,
                            -1,
                            refs.stream.raw(),
                        )?;
                    }
                    (
                        self.supergraph.d_cur_multi_hidden.as_ptr(),
                        self.supergraph.d_cur_multi_hidden.raw_mut_ptr(),
                        self.supergraph.d_cur_toks.as_ptr() as *const i32,
                        self.supergraph.d_cur_pos.as_ptr() as *const i32,
                        self.supergraph.d_cur_kv_slots.as_ptr() as *const i64,
                        self.supergraph.d_cur_kv_lens.as_ptr() as *const i32,
                    )
                } else {
                    unsafe {
                        refs.runtime.memcpy_h2d_async(
                            d_block_table.as_mut_ptr(),
                            bytemuck::cast_slice(&h_block_table),
                            refs.stream,
                        )?;
                        refs.runtime.memcpy_h2d_async(
                            d_token_to_req.as_mut_ptr(),
                            bytemuck::cast_slice(&h_token_to_req),
                            refs.stream,
                        )?;

                        // Gather initial anchor multi-stream hidden states `[B, 8192]` FP16.
                        let row_bytes = hc_h * 2;
                        for b in 0..batch_size {
                            let anchor_row = row_offsets[b] + committed_counts[b].saturating_sub(1);
                            let src = (d_mtp_multi_hidden as *const u8).add(anchor_row * row_bytes)
                                as *const c_void;
                            let dst = (d_cur_multi_hidden.as_mut_ptr() as *mut u8)
                                .add(b * row_bytes) as *mut c_void;
                            refs.runtime
                                .memcpy_d2d_async(dst, src, row_bytes, refs.stream)?;
                        }
                    }
                    (
                        d_cur_multi_hidden.as_ptr(),
                        d_cur_multi_hidden.as_mut_ptr(),
                        d_cur_toks.as_ptr() as *const i32,
                        d_pos.as_ptr() as *const i32,
                        d_slot_mapping.as_ptr() as *const i64,
                        d_vis_lens.as_ptr() as *const i32,
                    )
                };

            let mut drafts: Vec<Vec<u32>> = vec![vec![0u32; k_steps]; batch_size];
            let mut h_pos = vec![0i32; batch_size];
            let mut h_slot_mapping = vec![0i64; batch_size];
            let mut h_vis_lens = vec![0i32; batch_size];
            let mut h_topk_ids = vec![0i32; batch_size * top_k];
            let mut h_topk_weights = vec![0.0f32; batch_size * top_k];
            let mut h_local_ids = vec![0i32; batch_size];
            let mut h_local_vals = vec![f32::NEG_INFINITY; batch_size];

            let stride_kv_head = MTP_QSA_HEAD_DIM as i64;
            let stride_kv_page = (kv_h as i64) * stride_kv_head;
            let stride_kv_block = (MTP_QSA_PAGE_SIZE as i64) * stride_kv_page;

            for step in 0..k_steps {
                let mut max_vis = 1i32;
                for b in 0..batch_size {
                    let vis = (((base_lens[b] as usize) + step + 1).min(self.window_tokens)) as i32;
                    if vis > max_vis {
                        max_vis = vis;
                    }
                }

                let (step_tok_ptr, step_pos_ptr, step_slot_ptr, step_vis_ptr) =
                    if use_in_graph_advance || (can_sync_compact && step == 0) {
                        (
                            active_tok_ptr,
                            active_pos_ptr,
                            active_slot_ptr,
                            active_vis_ptr,
                        )
                    } else {
                        for b in 0..batch_size {
                            let slot = norm_slots[b];
                            let pos = next_positions[b] + step as u32;
                            let ring_idx = ((base_rings[b] as usize) + step) % self.window_tokens;
                            let phys_slot = (slot * self.window_tokens + ring_idx) as i64;
                            let vis =
                                (((base_lens[b] as usize) + step + 1).min(self.window_tokens))
                                    as i32;
                            h_pos[b] = pos as i32;
                            h_slot_mapping[b] = phys_slot;
                            h_vis_lens[b] = vis;
                        }
                        unsafe {
                            refs.runtime.memcpy_h2d_async(
                                d_cur_toks.as_mut_ptr(),
                                bytemuck::cast_slice(&cur_tokens),
                                refs.stream,
                            )?;
                            refs.runtime.memcpy_h2d_async(
                                d_pos.as_mut_ptr(),
                                bytemuck::cast_slice(&h_pos),
                                refs.stream,
                            )?;
                            refs.runtime.memcpy_h2d_async(
                                d_slot_mapping.as_mut_ptr(),
                                bytemuck::cast_slice(&h_slot_mapping),
                                refs.stream,
                            )?;
                            refs.runtime.memcpy_h2d_async(
                                d_vis_lens.as_mut_ptr(),
                                bytemuck::cast_slice(&h_vis_lens),
                                refs.stream,
                            )?;
                        }
                        (
                            d_cur_toks.as_ptr() as *const i32,
                            d_pos.as_ptr() as *const i32,
                            d_slot_mapping.as_ptr() as *const i64,
                            d_vis_lens.as_ptr() as *const i32,
                        )
                    };

                unsafe {
                    // 1. Embedding branch: shared `embed_tokens_tp` -> `pre_fc_norm_embedding (1+w)` -> `fc_embedding`
                    tp_embed_tokens_fp16(
                        refs,
                        step_tok_ptr,
                        d_emb.as_mut_ptr(),
                        batch_size,
                        h,
                    )?;
                    refs.aot.rmsnorm_fp16(
                        d_emb.as_ptr(),
                        self.pre_fc_norm_embedding.as_ptr(),
                        d_emb_norm.as_mut_ptr(),
                        batch_size as i64,
                        h as i32,
                        MTP_RMS_EPS,
                        1,
                        refs.stream.raw(),
                    )?;
                    refs.cublas.gemm_f16_row_major_nt(
                        batch_size as i32,
                        h as i32,
                        h as i32,
                        1.0,
                        d_emb_norm.as_ptr(),
                        self.fc_embedding.as_ptr(),
                        0.0,
                        d_emb_proj.as_mut_ptr(),
                    )?;

                    // 2. Multi-hidden branch: `pre_fc_norm_hidden (1+w)` -> `fc_hidden` across `[B*4, 2048]`
                    refs.aot.rmsnorm_fp16(
                        active_mh_ptr,
                        self.pre_fc_norm_hidden.as_ptr(),
                        d_h_norm.as_mut_ptr(),
                        batch_size as i64,
                        hc_h as i32,
                        MTP_RMS_EPS,
                        1,
                        refs.stream.raw(),
                    )?;
                    refs.cublas.gemm_f16_row_major_nt(
                        (batch_size * hc_c) as i32,
                        h as i32,
                        h as i32,
                        1.0,
                        d_h_norm.as_ptr(),
                        self.fc_hidden.as_ptr(),
                        0.0,
                        d_hc_streams.as_mut_ptr(),
                    )?;

                    // 3. Fuse `d_hc_streams += broadcast(d_emb_proj)` with `attn_hyper_connection`!
                    Self::run_hc_block(
                        refs.cublas,
                        refs.runtime,
                        refs.aot,
                        refs.stream,
                        refs.arena,
                        &self.attn_hc,
                        d_hc_streams.as_mut_ptr(),
                        Some(d_emb_proj.as_ptr()),
                        None, // unit injection scale 1.0 -> exact `inputs_embeds.unsqueeze(-2) + hidden_states`
                        d_block_in.as_mut_ptr(),
                        Some(d_inj_logits.as_mut_ptr()),
                        batch_size,
                        h,
                        hc_c,
                        self.hc_lowrank,
                    )?;
                }

                // 4. `mtp.layers.0.self_attn` (QSA with compact paged FP16 KV + fused sigmoid gate)
                let attn_mark = refs.arena.checkpoint();
                let attn_res = (|refs: &mut SpecRuntimeRefs<'_>| -> Result<()> {
                    let d_q_gate = refs.arena.alloc(batch_size * q_h * 512 * 2)?;
                    let d_q = refs.arena.alloc(batch_size * q_h * MTP_QSA_HEAD_DIM * 2)?;
                    let d_gate = refs.arena.alloc(batch_size * q_h * MTP_QSA_HEAD_DIM * 2)?;
                    let d_k = refs.arena.alloc(batch_size * kv_h * MTP_QSA_HEAD_DIM * 2)?;
                    let d_v = refs.arena.alloc(batch_size * kv_h * MTP_QSA_HEAD_DIM * 2)?;
                    let d_attn_out = refs.arena.alloc(batch_size * q_h * MTP_QSA_HEAD_DIM * 2)?;
                    let d_local_out = refs.arena.alloc(batch_size * h * 2)?;

                    let sel_width = max_vis.max(1);
                    let d_indices = refs
                        .arena
                        .alloc_typed::<i32>(batch_size * ((sel_width + 1) as usize))?;

                    unsafe {
                        refs.cublas.gemm_f16_row_major_nt(
                            batch_size as i32,
                            (q_h * 512) as i32,
                            h as i32,
                            1.0,
                            d_block_in.as_ptr(),
                            self.self_attn.q_proj.as_ptr(),
                            0.0,
                            d_q_gate.as_mut_ptr(),
                        )?;
                        refs.cublas.gemm_f16_row_major_nt(
                            batch_size as i32,
                            (kv_h * MTP_QSA_HEAD_DIM) as i32,
                            h as i32,
                            1.0,
                            d_block_in.as_ptr(),
                            self.self_attn.k_proj.as_ptr(),
                            0.0,
                            d_k.as_mut_ptr(),
                        )?;
                        refs.cublas.gemm_f16_row_major_nt(
                            batch_size as i32,
                            (kv_h * MTP_QSA_HEAD_DIM) as i32,
                            h as i32,
                            1.0,
                            d_block_in.as_ptr(),
                            self.self_attn.v_proj.as_ptr(),
                            0.0,
                            d_v.as_mut_ptr(),
                        )?;

                        refs.aot.qsa_split_qgate_fp16(
                            d_q_gate.as_ptr(),
                            d_q.as_mut_ptr(),
                            d_gate.as_mut_ptr(),
                            batch_size as i64,
                            q_h as i32,
                            MTP_QSA_HEAD_DIM as i32,
                            refs.stream.raw(),
                        )?;
                        refs.aot.qk_rmsnorm_fp16(
                            d_q.as_mut_ptr(),
                            self.self_attn.q_norm.as_ptr(),
                            batch_size as i64,
                            q_h as i32,
                            MTP_QSA_HEAD_DIM as i32,
                            MTP_RMS_EPS,
                            1,
                            refs.stream.raw(),
                        )?;
                        refs.aot.qk_rmsnorm_fp16(
                            d_k.as_mut_ptr(),
                            self.self_attn.k_norm.as_ptr(),
                            batch_size as i64,
                            kv_h as i32,
                            MTP_QSA_HEAD_DIM as i32,
                            MTP_RMS_EPS,
                            1,
                            refs.stream.raw(),
                        )?;
                        refs.aot.qsa_neox_partial_rope_fp16(
                            d_q.as_mut_ptr(),
                            d_k.as_mut_ptr(),
                            step_pos_ptr,
                            batch_size as i64,
                            q_h as i32,
                            kv_h as i32,
                            MTP_QSA_HEAD_DIM as i32,
                            MTP_QSA_ROTARY_DIM,
                            MTP_ROPE_THETA,
                            refs.stream.raw(),
                        )?;
                        refs.aot.qsa_kv_quant_store(
                            d_k.as_ptr(),
                            d_v.as_ptr(),
                            step_slot_ptr,
                            self.k_cache.raw_mut_ptr(),
                            self.v_cache.raw_mut_ptr(),
                            batch_size as i32,
                            kv_h as i32,
                            MTP_QSA_HEAD_DIM as i32,
                            MTP_QSA_PAGE_SIZE as i32,
                            Sm75QsaKvFormat::Fp16 as i32,
                            1.0,
                            1.0,
                            refs.stream.raw(),
                        )?;

                        // Exact dense causal indices `0..vis` on GPU (`max_vis <= window_tokens <= 2048`).
                        refs.aot.qsa_persistent_topk(
                            d_q.as_ptr() as *const f32,
                            step_vis_ptr,
                            d_indices.as_mut_ptr() as *mut i32,
                            batch_size as i32,
                            max_vis,
                            sel_width,
                            refs.stream.raw(),
                        )?;

                        let qsa_args = Sm75QsaPagedArgs {
                            q: d_q.as_ptr(),
                            k_cache: self.k_cache.as_ptr(),
                            v_cache: self.v_cache.as_ptr(),
                            indices: d_indices.as_ptr() as *const i32,
                            block_table: d_block_table.as_ptr() as *const i32,
                            token_to_req: d_token_to_req.as_ptr() as *const i32,
                            partial_output: std::ptr::null_mut(),
                            partial_lse: std::ptr::null_mut(),
                            output: d_attn_out.as_mut_ptr(),
                            output_gate: d_gate.as_ptr(),
                            lut: std::ptr::null(),
                            softmax_scale: 1.0f32 / 16.0f32, // 1 / sqrt(256)
                            output_scale: 1.0f32,
                            stride_q_row: (q_h * MTP_QSA_HEAD_DIM) as i64,
                            stride_q_head: MTP_QSA_HEAD_DIM as i64,
                            stride_k_block: stride_kv_block,
                            stride_k_page: stride_kv_page,
                            stride_k_head: stride_kv_head,
                            stride_v_block: stride_kv_block,
                            stride_v_page: stride_kv_page,
                            stride_v_head: stride_kv_head,
                            stride_indices_row: (sel_width + 1) as i64,
                            stride_table_req: self.pages_per_seq as i64,
                            stride_out_row: (q_h * MTP_QSA_HEAD_DIM) as i64,
                            stride_out_head: MTP_QSA_HEAD_DIM as i64,
                            stride_gate_row: (q_h * MTP_QSA_HEAD_DIM) as i64,
                            stride_gate_head: MTP_QSA_HEAD_DIM as i64,
                            rows: batch_size as i32,
                            num_blocks: self.total_kv_blocks as i32,
                            num_requests: batch_size as i32,
                            sel_width,
                            page_size: MTP_QSA_PAGE_SIZE as i32,
                            table_width: self.pages_per_seq as i32,
                            kv_heads: kv_h as i32,
                            heads: q_h as i32,
                            num_splits: 1,
                            kv_format: Sm75QsaKvFormat::Fp16 as i32,
                            return_lse: 0,
                        };
                        refs.aot.qsa_paged_wmma(&qsa_args, refs.stream.raw())?;

                        refs.cublas.gemm_f16_row_major_nt(
                            batch_size as i32,
                            h as i32,
                            (q_h * MTP_QSA_HEAD_DIM) as i32,
                            1.0,
                            d_attn_out.as_ptr(),
                            self.self_attn.o_proj.as_ptr(),
                            0.0,
                            d_local_out.as_mut_ptr(),
                        )?;
                        p2p_allreduce_fp16_with_peer_scratch(
                            refs,
                            d_local_out.as_ptr(),
                            d_block_out.as_mut_ptr(),
                            peer_gather_ptr,
                            peer_gather_cap,
                            batch_size,
                            h,
                        )?;
                    }
                    Ok(())
                })(refs);
                refs.arena.restore(attn_mark);
                attn_res?;

                // 5. `mtp.layers.0.mlp_hyper_connection`
                unsafe {
                    Self::run_hc_block(
                        refs.cublas,
                        refs.runtime,
                        refs.aot,
                        refs.stream,
                        refs.arena,
                        &self.mlp_hc,
                        d_hc_streams.as_mut_ptr(),
                        Some(d_block_out.as_ptr()),
                        Some(d_inj_logits.as_ptr()),
                        d_block_in.as_mut_ptr(),
                        Some(d_inj_logits.as_mut_ptr()),
                        batch_size,
                        h,
                        hc_c,
                        self.hc_lowrank,
                    )?;
                }

                // 6. `mtp.layers.0.mlp` (EP4 BF16 -> FP16 MoE via cuBLAS FP16 GEMM + Shared Expert)
                let mlp_mark = refs.arena.checkpoint();
                let mlp_res = (|refs: &mut SpecRuntimeRefs<'_>| -> Result<()> {
                    let m_routed = batch_size * top_k;
                    let local_inter = self.moe.local_inter;
                    let shared_inter = self.moe.shared_inter_local;

                    let d_router_logits = refs.arena.alloc(batch_size * self.moe.num_experts * 2)?;
                    let d_topk_weights = refs.arena.alloc_typed::<f32>(m_routed)?;
                    let d_topk_ids = refs.arena.alloc_typed::<i32>(m_routed)?;
                    let d_gu = refs.arena.alloc(2 * local_inter * 2)?;
                    let d_act = refs.arena.alloc(local_inter * 2)?;
                    let d_w2_out = refs.arena.alloc(m_routed * h * 2)?;
                    let d_shared_gu = refs.arena.alloc(batch_size * (2 * shared_inter) * 2)?;
                    let d_shared_act = refs.arena.alloc(batch_size * shared_inter * 2)?;
                    let d_shared_out = refs.arena.alloc(batch_size * h * 2)?;
                    let d_shared_gate = refs.arena.alloc(batch_size * 2)?;
                    let d_local_mlp = refs.arena.alloc(batch_size * h * 2)?;

                    unsafe {
                        refs.cublas.gemm_f16_row_major_nt(
                            batch_size as i32,
                            self.moe.num_experts as i32,
                            h as i32,
                            1.0,
                            d_block_in.as_ptr(),
                            self.moe.router_gate.as_ptr(),
                            0.0,
                            d_router_logits.as_mut_ptr(),
                        )?;
                        let topk_args = Sm75TopkSoftmaxArgs {
                            gating_output: d_router_logits.as_ptr(),
                            topk_weights: d_topk_weights.as_mut_ptr() as *mut f32,
                            topk_ids: d_topk_ids.as_mut_ptr(),
                            num_tokens: batch_size as i64,
                            num_experts: self.moe.num_experts as i32,
                            top_k: top_k as i32,
                            k_train: 8,
                            gate_dtype: Sm75DType::F16 as i32,
                            id_dtype: Sm75DType::I32 as i32,
                            alpha_max,
                        };
                        refs.aot
                            .topk_softmax_token_alpha(&topk_args, refs.stream.raw())?;

                        // Shared expert overlaps while tiny topk_ids/weights copy D2H.
                        refs.cublas.gemm_f16_row_major_nt(
                            batch_size as i32,
                            (2 * shared_inter) as i32,
                            h as i32,
                            1.0,
                            d_block_in.as_ptr(),
                            self.moe.shared_w13.as_ptr(),
                            0.0,
                            d_shared_gu.as_mut_ptr(),
                        )?;
                        refs.aot.silu_and_mul_fp16(
                            d_shared_gu.as_ptr(),
                            d_shared_act.as_mut_ptr(),
                            batch_size as i64,
                            shared_inter as i32,
                            refs.stream.raw(),
                        )?;
                        refs.cublas.gemm_f16_row_major_nt(
                            batch_size as i32,
                            h as i32,
                            shared_inter as i32,
                            1.0,
                            d_shared_act.as_ptr(),
                            self.moe.shared_w2.as_ptr(),
                            0.0,
                            d_shared_out.as_mut_ptr(),
                        )?;
                        refs.cublas.gemm_f16_row_major_nt(
                            batch_size as i32,
                            1,
                            h as i32,
                            1.0,
                            d_block_in.as_ptr(),
                            self.moe.shared_gate.as_ptr(),
                            0.0,
                            d_shared_gate.as_mut_ptr(),
                        )?;

                        refs.runtime.memcpy_d2h_async(
                            bytemuck::cast_slice_mut(&mut h_topk_ids),
                            d_topk_ids.as_ptr(),
                            refs.stream,
                        )?;
                        refs.runtime.memcpy_d2h_async(
                            bytemuck::cast_slice_mut(&mut h_topk_weights),
                            d_topk_weights.as_ptr(),
                            refs.stream,
                        )?;
                    }
                    refs.stream.synchronize()?;

                    // Dispatch exact BF16 -> FP16 cuBLAS GEMMs ONLY for active local experts!
                    let e_start = self.moe.expert_start as i32;
                    let e_end = e_start + (self.moe.num_local_experts as i32);
                    let w13_expert_bytes = (2 * local_inter) * h * 2;
                    let w2_expert_bytes = h * local_inter * 2;

                    unsafe {
                        for t in 0..batch_size {
                            let x_ptr =
                                (d_block_in.as_ptr() as *const u8).add(t * h * 2) as *const c_void;
                            for r_idx in 0..top_k {
                                let flat = t * top_k + r_idx;
                                let eid = h_topk_ids[flat];
                                if eid < e_start || eid >= e_end {
                                    continue;
                                }
                                let local_e = (eid - e_start) as usize;
                                let route_w = h_topk_weights[flat];
                                let w13_ptr = (self.moe.experts_w13.as_ptr() as *const u8)
                                    .add(local_e * w13_expert_bytes)
                                    as *const c_void;
                                let w2_ptr = (self.moe.experts_w2.as_ptr() as *const u8)
                                    .add(local_e * w2_expert_bytes)
                                    as *const c_void;
                                let out_ptr = (d_w2_out.as_mut_ptr() as *mut u8).add(flat * h * 2)
                                    as *mut c_void;

                                refs.cublas.gemm_f16_row_major_nt(
                                    1,
                                    (2 * local_inter) as i32,
                                    h as i32,
                                    1.0,
                                    x_ptr,
                                    w13_ptr,
                                    0.0,
                                    d_gu.as_mut_ptr(),
                                )?;
                                refs.aot.silu_and_mul_fp16(
                                    d_gu.as_ptr(),
                                    d_act.as_mut_ptr(),
                                    1,
                                    local_inter as i32,
                                    refs.stream.raw(),
                                )?;
                                refs.cublas.gemm_f16_row_major_nt(
                                    1,
                                    h as i32,
                                    local_inter as i32,
                                    route_w, // Fuse exact FP32 router scale inside cuBLAS!
                                    d_act.as_ptr(),
                                    w2_ptr,
                                    0.0,
                                    out_ptr,
                                )?;
                            }
                        }

                        refs.aot.moe_scatter_add_shared_fp16(
                            d_w2_out.as_ptr(),
                            d_topk_ids.as_ptr() as *const i32,
                            d_shared_out.as_ptr(),
                            d_shared_gate.as_ptr(),
                            d_local_mlp.as_mut_ptr(),
                            batch_size as i64,
                            top_k as i32,
                            h as i32,
                            e_start,
                            self.moe.num_local_experts as i32,
                            refs.stream.raw(),
                        )?;
                        p2p_allreduce_fp16_with_peer_scratch(
                            refs,
                            d_local_mlp.as_ptr(),
                            d_block_out.as_mut_ptr(),
                            peer_gather_ptr,
                            peer_gather_cap,
                            batch_size,
                            h,
                        )?;
                    }
                    Ok(())
                })(refs);
                refs.arena.restore(mlp_mark);
                mlp_res?;

                // 7. `mtp.hyper_connection_mixer` (`use_combine = false`):
                //    Updates `d_hc_streams` in place to `next_multi_hidden [B, 8192]`
                //    and emits `d_sample_h [B, 2048]`!
                unsafe {
                    Self::run_hc_block(
                        refs.cublas,
                        refs.runtime,
                        refs.aot,
                        refs.stream,
                        refs.arena,
                        &self.final_hc_mixer,
                        d_hc_streams.as_mut_ptr(),
                        Some(d_block_out.as_ptr()),
                        Some(d_inj_logits.as_ptr()),
                        d_sample_h.as_mut_ptr(),
                        None,
                        batch_size,
                        h,
                        hc_c,
                        self.hc_lowrank,
                    )?;
                    if !use_in_graph_advance && step + 1 < k_steps {
                        refs.runtime.memcpy_d2d_async(
                            active_mh_mut,
                            d_hc_streams.as_ptr(),
                            batch_size * hc_h * 2,
                            refs.stream,
                        )?;
                    }
                }

                // 8. §11s NVFP4 hot-vocab draft head (when attached & supported) or shared
                //    `refs.lm_head_int8` (W8A16/W8A8) / FP16 `refs.lm_head_tp` + `argmax_with_val_fp16`
                let lm_mark = refs.arena.checkpoint();
                let lm_res = (|refs: &mut SpecRuntimeRefs<'_>| -> Result<()> {
                    let d_ids = refs.arena.alloc_typed::<i32>(batch_size)?;
                    let d_vals = refs.arena.alloc_typed::<f32>(batch_size)?;
                    unsafe {
                        if let (true, Some(ref hv)) = (use_hot_vocab, self.hot_vocab_head.as_ref()) {
                            let grid_x = hv.hot_vocab_size.div_ceil(32);
                            let n_stage1 = batch_size * grid_x;
                            let vals_bytes = (n_stage1 * 4 + 15) & !15;
                            let ws_bytes = vals_bytes + n_stage1 * 4;
                            let d_hv_ws = refs.arena.alloc(ws_bytes.max(16))?;
                            let s2_ptr = hv
                                .w_scale2
                                .as_ref()
                                .map_or(std::ptr::null(), |b| b.as_ptr() as *const f32);
                            let id_map_ptr = hv
                                .hot_to_global_ids
                                .as_ref()
                                .map_or(std::ptr::null(), |b| b.as_ptr() as *const i32);
                            refs.aot.lm_head_hot_vocab_nvfp4(
                                d_sample_h.as_ptr(),
                                hv.w_hot_nvfp4.as_ptr(),
                                hv.w_hot_scale.as_ptr(),
                                s2_ptr,
                                id_map_ptr,
                                std::ptr::null_mut(),
                                d_ids.as_mut_ptr() as *mut i32,
                                d_vals.as_mut_ptr() as *mut f32,
                                d_hv_ws.as_mut_ptr(),
                                d_hv_ws.len(),
                                batch_size as i32,
                                hv.hot_vocab_size as i32,
                                h as i32,
                                refs.vocab_start as i32,
                                i32::from(hv.w_is_vec4),
                                refs.stream.raw(),
                            )?;
                        } else {
                            let d_local_logits = refs.arena.alloc(batch_size * vocab_local * 2)?;
                            Self::project_lm_head(
                                refs,
                                d_sample_h.as_ptr(),
                                batch_size,
                                h,
                                vocab_local,
                                num_sms,
                                locks,
                                d_local_logits.as_mut_ptr(),
                            )?;
                            refs.aot.argmax_with_val_fp16(
                                d_local_logits.as_ptr(),
                                d_ids.as_mut_ptr() as *mut i32,
                                d_vals.as_mut_ptr() as *mut f32,
                                batch_size as i32,
                                vocab_local as i32,
                                refs.vocab_start as i32,
                                refs.stream.raw(),
                            )?;
                        }
                        if zero_sync_device_chain {
                            let step_winner_ptr = if can_p2p_top1 {
                                let p2p = refs
                                    .p2p_buffers
                                    .expect("can_p2p_top1 checked p2p_buffers");
                                refs.aot.p2p_top1_reduce_fp16(
                                    d_ids.as_ptr() as *const i32,
                                    d_vals.as_ptr() as *const f32,
                                    self.supergraph.d_global_ids.raw_mut_ptr() as *mut i32,
                                    std::ptr::null_mut(),
                                    p2p.peer_buf_ptrs.as_ptr() as *const u64,
                                    p2p.peer_flag_ptrs.as_ptr() as *const u64,
                                    p2p.local_staging.raw_mut_ptr(),
                                    p2p.local_flags.raw_mut_ptr() as *mut u32,
                                    p2p.epoch.raw_mut_ptr() as *mut u64,
                                    batch_size as i32,
                                    refs.world_size as i32,
                                    refs.rank as i32,
                                    refs.stream.raw(),
                                )?;
                                self.supergraph.d_global_ids.as_ptr() as *const i32
                            } else {
                                d_ids.as_ptr() as *const i32
                            };
                            refs.aot.mtp_advance_draft_step(
                                step_winner_ptr,
                                self.supergraph.d_draft_tokens_out.raw_mut_ptr() as *mut i32,
                                self.supergraph.d_cur_toks.raw_mut_ptr() as *mut i32,
                                self.supergraph.d_cur_pos.raw_mut_ptr() as *mut i32,
                                self.supergraph.d_cur_kv_lens.raw_mut_ptr() as *mut i32,
                                self.supergraph.d_cur_ring_pos.raw_mut_ptr() as *mut i32,
                                self.supergraph.d_cur_kv_slots.raw_mut_ptr() as *mut i64,
                                self.supergraph.d_seq_slots.as_ptr() as *const i32,
                                d_hc_streams.as_ptr(),
                                active_mh_mut,
                                batch_size as i32,
                                k_steps as i32,
                                step as i32,
                                win as i32,
                                hc_h as i32,
                                refs.stream.raw(),
                            )?;
                        } else {
                            refs.runtime.memcpy_d2h_async(
                                bytemuck::cast_slice_mut(&mut h_local_ids),
                                d_ids.as_ptr(),
                                refs.stream,
                            )?;
                            refs.runtime.memcpy_d2h_async(
                                bytemuck::cast_slice_mut(&mut h_local_vals),
                                d_vals.as_ptr(),
                                refs.stream,
                            )?;
                        }
                    }
                    if !zero_sync_device_chain {
                        refs.stream.synchronize()?;
                    }
                    Ok(())
                })(refs);
                refs.arena.restore(lm_mark);
                lm_res?;

                if zero_sync_device_chain {
                    continue;
                }

                let local_ids_u32: Vec<u32> = h_local_ids.iter().map(|&id| id.max(0) as u32).collect();
                let winners =
                    refs.tp_sync
                        .reduce_vocab_argmax_batch(refs.rank, &local_ids_u32, &h_local_vals);
                for b in 0..batch_size {
                    let tok = winners[b];
                    drafts[b][step] = tok;
                    cur_tokens[b] = tok as i32;
                }
                if use_in_graph_advance {
                    unsafe {
                        refs.runtime.memcpy_h2d_async(
                            d_cur_toks.as_mut_ptr(),
                            bytemuck::cast_slice(&cur_tokens),
                            refs.stream,
                        )?;
                        refs.aot.mtp_advance_draft_step(
                            d_cur_toks.as_ptr() as *const i32,
                            self.supergraph.d_draft_tokens_out.raw_mut_ptr() as *mut i32,
                            self.supergraph.d_cur_toks.raw_mut_ptr() as *mut i32,
                            self.supergraph.d_cur_pos.raw_mut_ptr() as *mut i32,
                            self.supergraph.d_cur_kv_lens.raw_mut_ptr() as *mut i32,
                            self.supergraph.d_cur_ring_pos.raw_mut_ptr() as *mut i32,
                            self.supergraph.d_cur_kv_slots.raw_mut_ptr() as *mut i64,
                            self.supergraph.d_seq_slots.as_ptr() as *const i32,
                            d_hc_streams.as_ptr(),
                            active_mh_mut,
                            batch_size as i32,
                            k_steps as i32,
                            step as i32,
                            win as i32,
                            hc_h as i32,
                            refs.stream.raw(),
                        )?;
                    }
                }
            }

            Ok(drafts)
        })(refs);

        refs.arena.restore(step_mark);

        let mut drafts = res?;
        if zero_sync_device_chain {
            self.supergraph
                .record_shared_width(batch_size, k_steps + 1, h);
            if batch_size <= SPEC_DEVICE_CHAIN_MAX_BATCH {
                let chain_slots: Vec<u32> = norm_slots.iter().map(|&s| s as u32).collect();
                let _ = self.supergraph.device_chain.begin_device_draft(
                    batch_size,
                    k_steps,
                    &chain_slots,
                    self.supergraph.d_draft_tokens_out.as_ptr() as usize,
                    true,
                );
            }
            let n_draft_bytes = batch_size * k_steps * 4;
            unsafe {
                refs.runtime.memcpy_d2h_async(
                    &mut self.supergraph.h_draft_tokens_pin.as_mut_slice()[..n_draft_bytes],
                    self.supergraph.d_draft_tokens_out.as_ptr(),
                    refs.stream,
                )?;
            }
            refs.stream.synchronize()?;
            let draft_i32: &[i32] =
                bytemuck::cast_slice(&self.supergraph.h_draft_tokens_pin.as_slice()[..n_draft_bytes]);
            for b in 0..batch_size {
                for step in 0..k_steps {
                    drafts[b][step] = draft_i32[b * k_steps + step].max(0) as u32;
                }
            }
        }

        for b in 0..batch_size {
            let slot = norm_slots[b];
            self.mtp_last_base_len[slot] = base_lens[b];
            self.mtp_last_base_ring[slot] = base_rings[b];
            self.mtp_kv_lens[slot] = ((base_lens[b] as usize) + 1).min(win) as u32;
            self.mtp_ring_pos[slot] = (((base_rings[b] as usize) + 1) % win) as u32;
            self.mtp_has_pending_drafts[slot] = true;
            self.mtp_last_pos[slot] = next_positions[b];
            self.mtp_has_pending_seam[slot] = false;
        }
        Ok(drafts)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use sm75_core::ParallelTopology;
    use sm75_cuda::{CudaRuntime, DEFAULT_MOCK_T10_MEM_BYTES};
    use std::collections::BTreeMap;

    fn write_synthetic_safetensors(
        path: &Path,
        tensors: &[(&str, &str, Vec<usize>, Vec<u8>)],
    ) {
        let mut header_map = serde_json::Map::new();
        let mut data = Vec::new();
        for (name, dtype, shape, bytes) in tensors {
            let start = data.len();
            data.extend_from_slice(bytes);
            let end = data.len();
            let mut entry = serde_json::Map::new();
            entry.insert("dtype".into(), serde_json::Value::String((*dtype).into()));
            entry.insert(
                "shape".into(),
                serde_json::Value::Array(shape.iter().map(|&s| serde_json::json!(s)).collect()),
            );
            entry.insert("data_offsets".into(), serde_json::json!([start, end]));
            header_map.insert((*name).into(), serde_json::Value::Object(entry));
        }
        let header_bytes = serde_json::to_vec(&serde_json::Value::Object(header_map)).unwrap();
        let mut file_bytes = Vec::with_capacity(8 + header_bytes.len() + data.len());
        file_bytes.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        file_bytes.extend_from_slice(&header_bytes);
        file_bytes.extend_from_slice(&data);
        std::fs::write(path, file_bytes).unwrap();
    }

    #[test]
    fn mtp4_loads_all_31_fused_3d_bf16_tensors_and_shards_tp4_ep4() {
        let dir = std::env::temp_dir().join(format!("sm75_mtp4_unit_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        // Keep exact Qwen4 hidden/HC/QSA dims with compact expert count E=8 & inter=16 for fast test.
        let h = MTP_HIDDEN_SIZE;
        let hc_h = MTP_HC_HIDDEN;
        let lr = MTP_HC_LOWRANK;
        let hc_c = MTP_HC_COUNT;
        let num_experts = 8usize;
        let expert_inter = 16usize;
        let shared_inter = 16usize;

        let bf16_zeros = |n: usize| vec![0u8; n * 2];
        let mut t: BTreeMap<String, (Vec<usize>, Vec<u8>)> = BTreeMap::new();

        // 4 top-level pre-fc tensors
        t.insert("mtp.pre_fc_norm_embedding.weight".into(), (vec![h], bf16_zeros(h)));
        t.insert("mtp.fc_embedding.weight".into(), (vec![h, h], bf16_zeros(h * h)));
        t.insert("mtp.pre_fc_norm_hidden.weight".into(), (vec![hc_h], bf16_zeros(hc_h)));
        t.insert("mtp.fc_hidden.weight".into(), (vec![h, h], bf16_zeros(h * h)));

        // 3 final hyper_connection_mixer tensors (no block_inject_weight)
        t.insert("mtp.hyper_connection_mixer.hc_norm.weight".into(), (vec![hc_h], bf16_zeros(hc_h)));
        t.insert(
            "mtp.hyper_connection_mixer.input_mix_weight_down.weight".into(),
            (vec![lr, hc_h], bf16_zeros(lr * hc_h)),
        );
        t.insert(
            "mtp.hyper_connection_mixer.input_mix_weight_up.weight".into(),
            (vec![hc_h, lr], bf16_zeros(hc_h * lr)),
        );

        // 8 layer-0 HC tensors (attn + mlp)
        for hc in ["attn_hyper_connection", "mlp_hyper_connection"] {
            let p = format!("mtp.layers.0.{hc}.");
            t.insert(format!("{p}hc_norm.weight"), (vec![hc_h], bf16_zeros(hc_h)));
            t.insert(
                format!("{p}input_mix_weight_down.weight"),
                (vec![lr, hc_h], bf16_zeros(lr * hc_h)),
            );
            t.insert(
                format!("{p}block_inject_weight.weight"),
                (vec![hc_c, hc_h], bf16_zeros(hc_c * hc_h)),
            );
            t.insert(
                format!("{p}input_mix_weight_up.weight"),
                (vec![hc_h, lr], bf16_zeros(hc_h * lr)),
            );
        }

        // 9 layer-0 QSA + indexer tensors
        let sa = "mtp.layers.0.self_attn.";
        t.insert(format!("{sa}q_proj.weight"), (vec![16 * 512, h], bf16_zeros(16 * 512 * h)));
        t.insert(format!("{sa}k_proj.weight"), (vec![2 * 256, h], bf16_zeros(2 * 256 * h)));
        t.insert(format!("{sa}v_proj.weight"), (vec![2 * 256, h], bf16_zeros(2 * 256 * h)));
        t.insert(format!("{sa}o_proj.weight"), (vec![h, 16 * 256], bf16_zeros(h * 16 * 256)));
        t.insert(format!("{sa}q_norm.weight"), (vec![256], bf16_zeros(256)));
        t.insert(format!("{sa}k_norm.weight"), (vec![256], bf16_zeros(256)));
        t.insert(
            format!("{sa}indexer.index_qk_proj.weight"),
            (vec![5 * 128, h], bf16_zeros(5 * 128 * h)),
        );
        t.insert(format!("{sa}indexer.q_layernorm.weight"), (vec![128], bf16_zeros(128)));
        t.insert(format!("{sa}indexer.k_layernorm.weight"), (vec![128], bf16_zeros(128)));

        // 7 layer-0 MoE + shared expert tensors (total = 31 tensors!)
        let mlp = "mtp.layers.0.mlp.";
        t.insert(
            format!("{mlp}gate.weight"),
            (vec![num_experts, h], bf16_zeros(num_experts * h)),
        );
        t.insert(
            format!("{mlp}shared_expert.gate_proj.weight"),
            (vec![shared_inter, h], bf16_zeros(shared_inter * h)),
        );
        t.insert(
            format!("{mlp}shared_expert.up_proj.weight"),
            (vec![shared_inter, h], bf16_zeros(shared_inter * h)),
        );
        t.insert(
            format!("{mlp}shared_expert.down_proj.weight"),
            (vec![h, shared_inter], bf16_zeros(h * shared_inter)),
        );
        t.insert(format!("{mlp}shared_expert_gate.weight"), (vec![1, h], bf16_zeros(h)));
        t.insert(
            format!("{mlp}experts.gate_up_proj"),
            (
                vec![num_experts, 2 * expert_inter, h],
                bf16_zeros(num_experts * 2 * expert_inter * h),
            ),
        );
        t.insert(
            format!("{mlp}experts.down_proj"),
            (
                vec![num_experts, h, expert_inter],
                bf16_zeros(num_experts * h * expert_inter),
            ),
        );
        assert_eq!(t.len(), 31);

        let refs: Vec<(&str, &str, Vec<usize>, Vec<u8>)> = t
            .iter()
            .map(|(k, (s, b))| (k.as_str(), "BF16", s.clone(), b.clone()))
            .collect();
        write_synthetic_safetensors(&dir.join("model.safetensors"), &refs);

        let rt = CudaRuntime::new_mock(4, DEFAULT_MOCK_T10_MEM_BYTES);
        let cfg = Sm75Config {
            arch: ModelArch::Qwen4Moe35BA3B,
            model_path: dir.to_string_lossy().to_string(),
            topology: ParallelTopology {
                tp: 4,
                ep: 4,
                dcp: 2,
                dp: 1,
            },
            ..Default::default()
        };

        for rank in 0..4u32 {
            let mut m = Qwen4MtpGpuDrafter::load(&cfg, 4, rank, 4, rank as i32, &rt, 4).unwrap();
            assert_eq!(m.num_spec_tokens(), 4);
            assert_eq!(m.qsa_q_heads, 4);
            assert_eq!(m.qsa_kv_heads, 1);
            assert_eq!(m.moe.num_local_experts, 2);
            assert_eq!(m.moe.expert_start, (rank as usize) * 2);
            assert_eq!(m.moe.local_inter, expert_inter);
            assert_eq!(m.moe.shared_inter_local, shared_inter / 4);
            assert!(m.self_attn.has_indexer_in_ckpt);
            assert_eq!(m.window_tokens, 2048);
            assert!(m.k_cache.len() + m.v_cache.len() <= MTP_MAX_KV_BYTES_PER_RANK);
            m.mtp_kv_lens[0] = 17;
            m.reset_seq_slot(0);
            assert_eq!(m.mtp_kv_lens[0], 0);
            assert_eq!(m.mtp_ring_pos[0], 0);
            assert!(!m.mtp_has_pending_seam[0]);
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn mtp4_lm_head_dispatch_routes_w8a16_w8a8_and_fp16() {
        assert_eq!(
            select_mtp4_lm_head_dispatch_kind(Some(LmHeadQuantMode::W8A16), 1),
            "w8a16"
        );
        assert_eq!(
            select_mtp4_lm_head_dispatch_kind(Some(LmHeadQuantMode::W8A16), 16),
            "w8a16"
        );
        assert_eq!(
            select_mtp4_lm_head_dispatch_kind(Some(LmHeadQuantMode::Int8Group128), 4),
            "w8a16"
        );
        assert_eq!(
            select_mtp4_lm_head_dispatch_kind(Some(LmHeadQuantMode::Int8Group128), 16),
            "w8a8"
        );
        assert_eq!(select_mtp4_lm_head_dispatch_kind(None, 4), "fp16");
    }

    #[test]
    fn mtp4_rejects_muse_glimmer_arch_with_dflash2_guidance() {
        let rt = CudaRuntime::new_mock(1, DEFAULT_MOCK_T10_MEM_BYTES);
        let cfg = Sm75Config {
            arch: ModelArch::MuseGlimmer15_30B,
            model_path: "/nonexistent/muse".to_string(),
            ..Default::default()
        };
        let err = Qwen4MtpGpuDrafter::load(&cfg, 4, 0, 1, 0, &rt, 4)
            .expect_err("Muse MTP4 load must fail cleanly");
        let msg = err.to_string();
        assert!(
            msg.contains("Muse-Glimmer-1.5-30B") && msg.contains("DFlash-2"),
            "unexpected error: {msg}"
        );
    }

    #[test]
    fn mtp4_supergraph_shared_workspace_and_b1_to_b4_device_chain() {
        let rt = CudaRuntime::new_mock(4, DEFAULT_MOCK_T10_MEM_BYTES);
        let mut sg = Mtp4SuperGraphState::new(&rt, 4, 4, MTP_HC_HIDDEN, MTP_HIDDEN_SIZE, 4).unwrap();
        let initial_bytes = sg.vram_bytes();
        assert!(sg.peer_gather_cap_elems >= 4 * 4 * MTP_HIDDEN_SIZE);

        // Recording both MTP3 (`verify_width=4`) and MTP4 (`verify_width=5`) across `B=1..4`
        // reuses the exact same fixed-address workspace with zero extra VRAM allocation.
        for b in 1..=SPEC_DEVICE_CHAIN_MAX_BATCH {
            for &w in &[4usize, 5] {
                sg.record_shared_width(b, w, MTP_HIDDEN_SIZE);
            }
        }
        assert_eq!(sg.shared_records.len(), 8);
        assert_eq!(sg.vram_bytes(), initial_bytes);

        let slots = [0u32, 1, 2, 3];
        let spec = sg
            .device_chain
            .begin_device_draft(4, 4, &slots, 0x2000_0000, true)
            .unwrap();
        assert_eq!(spec.batch_size, 4);
        assert_eq!(spec.verify_width, 5);
        assert!(sg.device_chain.chain_to_verify(4, 5, &slots));
        sg.device_chain.finish_verify_cycle(3);
        assert_eq!(sg.device_chain.chained_steps_total(), 1);
        assert_eq!(sg.device_chain.host_syncs_avoided_total(), 4);
    }
}
