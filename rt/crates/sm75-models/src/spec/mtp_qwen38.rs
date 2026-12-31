//! GPU worker-colocated `Qwen3.8-27B` native dense MTP (`MTP3` / `MTP4`) speculative drafter
//! with fused `B=1..8` CUDA SuperGraph capture, compact paged FP16 KV, and `.sm75pack` v2 support.

use crate::common::gemm::env_int8_decode_w8a8;
use crate::common::pack_io::{
    deserialize_json_with_null_f32_recovery, serialize_json_finite,
};
use crate::common::weights::{
    decode_cols_host, decode_rows_host, load_full_f16, quantize_and_upload_dense_weight,
    resolve_required, DenseLinearWeight, Int8QuantSummary, SlicedWeightHost,
};
use crate::spec::workspace::{
    p2p_allreduce_fp16, p2p_allreduce_fp16_with_peer_scratch, project_shared_lm_head,
    resolve_device_sm_count, spec_dispatch_dense_linear, spec_linear_f16_nt, spec_pack_has_dense,
    spec_pack_take_buf, spec_pack_take_dense, spec_pack_write_buf_f16, spec_pack_write_dense,
    tp_embed_tokens_fp16, DeviceChainVerifyState, HotVocabNvfp4Head, PackedDenseWeightMeta,
    SharedTargetLmHead, SpecRuntimeRefs, TargetWorkspaceGraphRecord, SPEC_DEVICE_CHAIN_MAX_BATCH,
};
use sm75_aot_sys::{Sm75FlashAttnArgs, Sm75FlashAttnMode, Sm75QsaKvFormat};
use sm75_core::{DenseQuantMode, Result, Sm75Config, Sm75Error};
use sm75_cuda::{
    CudaBackend, CudaRuntime, DeviceBuffer, PinnedBuffer, ThreadLocalCudaGraph,
};
use sm75_loader::{AsyncPackWriter, LoadedGpuTensor, RealCheckpointInspector, SafeDType};
use std::collections::{BTreeMap, HashMap};
use std::ffi::c_void;
use std::path::Path;
use std::sync::Mutex;
use std::sync::Arc;

/* ========================================================================= */

const Q38_MTP_PAGE_SIZE: usize = 16;
const Q38_MTP_DEFAULT_PAGES_PER_SEQ: usize = 128; // 2048 tokens/seq
const Q38_MTP_MAX_KV_BYTES_PER_RANK: usize = 64 * 1024 * 1024;

enum Q38MtpFcWeights {
    /// Single fused `mtp.fc.weight [H, 2*H]` applied to `[norm(emb), norm(hidden)]`.
    Concat { fc: DenseLinearWeight },
    /// Split `mtp.fc_embedding [H, H]` + `mtp.fc_hidden [H, H]`.
    Split {
        fc_embedding: DenseLinearWeight,
        fc_hidden: DenseLinearWeight,
    },
}

impl Q38MtpFcWeights {
    fn vram_bytes(&self) -> u64 {
        match self {
            Self::Concat { fc } => fc.vram_bytes() as u64,
            Self::Split {
                fc_embedding,
                fc_hidden,
            } => (fc_embedding.vram_bytes() + fc_hidden.vram_bytes()) as u64,
        }
    }
}

const Q38_MTP_PREFILL_CHUNK: usize = 512;
const Q38_MTP_SUPERGRAPH_MAX_BATCH: usize = 8;

#[inline]
fn env_q38_mtp_graph_disabled() -> bool {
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

/// Pure `#1994` offset-successor prefill KV ring advancement helper:
/// given `(cur_len, cur_ring, count, seam_active, window_tokens)`, returns
/// `(skip_pairs, ingested_pairs, new_len, new_ring)` where row `t` consumes token `t + 1`.
#[inline]
pub(crate) fn compute_mtp_prefill_ring_advance(
    cur_len: usize,
    cur_ring: usize,
    count: usize,
    seam_active: bool,
    window_tokens: usize,
) -> (usize, usize, usize, usize) {
    if count == 0 || window_tokens == 0 {
        return (0, 0, cur_len, cur_ring);
    }
    let total_pairs = count.saturating_sub(1) + usize::from(seam_active);
    let skip_pairs = total_pairs.saturating_sub(window_tokens);
    let ingested_pairs = total_pairs - skip_pairs;
    let new_len = (cur_len + total_pairs).min(window_tokens);
    let new_ring = (cur_ring + total_pairs) % window_tokens;
    (skip_pairs, ingested_pairs, new_len, new_ring)
}

/// Persistent fixed-address GPU/pinned state for the 2-Graph Zero-Sync Qwen3.8 MTP4 Super-Graph
/// (`SyncCompact` + `MTP_DRAFT_GRAPH`).
///
/// W3-A owns all fixed-address device buffers, pinned draft readout buffer, and the thread-local
/// CUDA graph cache; W3-B (`sm75_aot.h §11s`) binds `mtp_sync_compact`, `mtp_advance_draft_step`,
/// and `lm_head_hot_vocab_nvfp4` into `draft_graph`.
#[allow(dead_code)]
struct Q38MtpSuperGraphState {
    // Declared BEFORE device buffers so CUDA Graph handles destroy first.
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
    d_global_ids: DeviceBuffer,
    d_draft_tokens_out: DeviceBuffer,
    d_cur_hidden: DeviceBuffer,
    d_next_hidden: DeviceBuffer,
    d_peer_gather: DeviceBuffer,
    peer_gather_cap_elems: usize,
    h_draft_tokens_pin: PinnedBuffer,
    device_chain: DeviceChainVerifyState,
}

impl Q38MtpSuperGraphState {
    fn new(
        runtime: &Arc<CudaRuntime>,
        max_seq_slots: usize,
        num_spec_tokens: usize,
        hidden_size: usize,
        world_size: usize,
    ) -> Result<Self> {
        let max_batch = max_seq_slots.clamp(1, Q38_MTP_SUPERGRAPH_MAX_BATCH);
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
        let d_global_ids = runtime.alloc_device(max_batch * 4)?;
        let d_draft_tokens_out = runtime.alloc_device(max_batch * k_steps * 4)?;
        let d_cur_hidden = runtime.alloc_device(max_batch * hidden_size * 2)?;
        let d_next_hidden = runtime.alloc_device(max_batch * hidden_size * 2)?;
        let desired_peer_elems = if ws > 1 && ws <= 8 {
            ws.saturating_mul(max_batch).saturating_mul(hidden_size)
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
        let h_draft_tokens_pin = PinnedBuffer::new(Arc::clone(runtime), max_batch * k_steps * 4)?;
        let draft_graph =
            Mutex::new(ThreadLocalCudaGraph::new(Arc::clone(runtime), vec![1, 2, 3, 4, 8]));
        Ok(Self {
            draft_graph,
            shared_records: BTreeMap::new(),
            enabled: !env_q38_mtp_graph_disabled(),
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
            d_global_ids,
            d_draft_tokens_out,
            d_cur_hidden,
            d_next_hidden,
            d_peer_gather,
            peer_gather_cap_elems,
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
            + self.d_global_ids.len()
            + self.d_draft_tokens_out.len()
            + self.d_cur_hidden.len()
            + self.d_next_hidden.len()
            + self.d_peer_gather.len()) as u64
    }
}

/// Real GPU single-layer dense MTP3/MTP4 drafter for `Qwen3.8-27B-FP8` & `Qwen3.8-27B-NVFP4`
/// loading native `mtp.layers.0.*` weights directly from the target checkpoint.
pub struct Qwen38MtpGpuDrafter {
    num_spec_tokens: usize,
    hidden_size: usize,
    q_heads_local: usize,
    kv_heads_local: usize,
    head_dim: usize,
    rotary_dim: i32,
    rope_theta: f32,
    rms_norm_eps: f32,
    is_gated_q: bool,
    inter_local: usize,
    max_seq_slots: usize,
    pages_per_seq: usize,
    window_tokens: usize,
    num_sms: u32,
    decode_w8a8: bool,
    // GPU weights (`mtp.*` + `mtp.layers.0.*`)
    pre_fc_norm_embedding: DeviceBuffer,
    pre_fc_norm_hidden: DeviceBuffer,
    fc: Q38MtpFcWeights,
    input_layernorm: DeviceBuffer,
    q_proj: DenseLinearWeight,
    k_proj: DenseLinearWeight,
    v_proj: DenseLinearWeight,
    q_norm: Option<DeviceBuffer>,
    k_norm: Option<DeviceBuffer>,
    o_proj: DenseLinearWeight,
    post_attention_layernorm: DeviceBuffer,
    gate_up_proj: DenseLinearWeight,
    down_proj: DenseLinearWeight,
    final_norm: DeviceBuffer,
    humming_locks: DeviceBuffer,
    zero_hidden_row: DeviceBuffer,
    // Compact 1-layer paged FP16 KV pool
    k_cache: DeviceBuffer,
    v_cache: DeviceBuffer,
    // Per-slot KV ring & `#1994` offset-successor prefill seam state
    seq_kv_lens: Vec<usize>,
    seq_ring_pos: Vec<usize>,
    seq_last_base_len: Vec<usize>,
    seq_last_base_ring: Vec<usize>,
    seq_has_pending_drafts: Vec<bool>,
    seq_last_pos: Vec<u32>,
    seq_prefilled_up_to_pos: Vec<u32>,
    pending_seam_hidden: DeviceBuffer, // FP16 [max_seq_slots, H]
    seq_has_pending_seam: Vec<bool>,
    seq_pending_seam_pos: Vec<u32>,
    supergraph: Q38MtpSuperGraphState,
    hot_vocab_head: Option<HotVocabNvfp4Head>,
    shared_lm_head: SharedTargetLmHead,
    quant_summary: Int8QuantSummary,
    weights_vram_bytes: u64,
}

impl std::fmt::Debug for Qwen38MtpGpuDrafter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Qwen38MtpGpuDrafter")
            .field("num_spec_tokens", &self.num_spec_tokens)
            .field("hidden_size", &self.hidden_size)
            .field("q_heads_local", &self.q_heads_local)
            .field("kv_heads_local", &self.kv_heads_local)
            .field("head_dim", &self.head_dim)
            .field("is_gated_q", &self.is_gated_q)
            .field("inter_local", &self.inter_local)
            .field("weights_vram_mib", &(self.weights_vram_bytes / (1024 * 1024)))
            .finish()
    }
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
struct Q38MtpPackMeta {
    version: u32,
    rank: usize,
    tp: usize,
    hidden_size: usize,
    q_heads_local: usize,
    kv_heads_local: usize,
    head_dim: usize,
    rotary_dim: i32,
    rope_theta: f32,
    rms_norm_eps: f32,
    is_gated_q: bool,
    inter_local: usize,
    fc_is_concat: bool,
    has_q_norm: bool,
    has_k_norm: bool,
    dense_kinds: HashMap<String, PackedDenseWeightMeta>,
}

impl Qwen38MtpGpuDrafter {
    /// Persist `Qwen38MtpGpuDrafter` quantized weights into `.sm75pack` v2 (Contract C-502).
    pub fn write_to_pack(
        &self,
        writer: &mut AsyncPackWriter,
        rank: u32,
        world_size: u32,
    ) -> Result<()> {
        let mut dense_kinds = HashMap::new();
        spec_pack_write_buf_f16(
            writer,
            "spec.q38_mtp.pre_fc_norm_embedding",
            &self.pre_fc_norm_embedding,
        )?;
        spec_pack_write_buf_f16(
            writer,
            "spec.q38_mtp.pre_fc_norm_hidden",
            &self.pre_fc_norm_hidden,
        )?;
        let fc_is_concat = match &self.fc {
            Q38MtpFcWeights::Concat { fc } => {
                spec_pack_write_dense(writer, &mut dense_kinds, "spec.q38_mtp.fc", fc)?;
                true
            }
            Q38MtpFcWeights::Split {
                fc_embedding,
                fc_hidden,
            } => {
                spec_pack_write_dense(
                    writer,
                    &mut dense_kinds,
                    "spec.q38_mtp.fc_embedding",
                    fc_embedding,
                )?;
                spec_pack_write_dense(
                    writer,
                    &mut dense_kinds,
                    "spec.q38_mtp.fc_hidden",
                    fc_hidden,
                )?;
                false
            }
        };
        spec_pack_write_buf_f16(writer, "spec.q38_mtp.input_layernorm", &self.input_layernorm)?;
        spec_pack_write_dense(writer, &mut dense_kinds, "spec.q38_mtp.q_proj", &self.q_proj)?;
        spec_pack_write_dense(writer, &mut dense_kinds, "spec.q38_mtp.k_proj", &self.k_proj)?;
        spec_pack_write_dense(writer, &mut dense_kinds, "spec.q38_mtp.v_proj", &self.v_proj)?;
        if let Some(ref qn) = self.q_norm {
            spec_pack_write_buf_f16(writer, "spec.q38_mtp.q_norm", qn)?;
        }
        if let Some(ref kn) = self.k_norm {
            spec_pack_write_buf_f16(writer, "spec.q38_mtp.k_norm", kn)?;
        }
        spec_pack_write_dense(writer, &mut dense_kinds, "spec.q38_mtp.o_proj", &self.o_proj)?;
        spec_pack_write_buf_f16(
            writer,
            "spec.q38_mtp.post_attention_layernorm",
            &self.post_attention_layernorm,
        )?;
        spec_pack_write_dense(
            writer,
            &mut dense_kinds,
            "spec.q38_mtp.gate_up_proj",
            &self.gate_up_proj,
        )?;
        spec_pack_write_dense(
            writer,
            &mut dense_kinds,
            "spec.q38_mtp.down_proj",
            &self.down_proj,
        )?;
        spec_pack_write_buf_f16(writer, "spec.q38_mtp.final_norm", &self.final_norm)?;

        let meta = Q38MtpPackMeta {
            version: 1,
            rank: rank as usize,
            tp: world_size.max(1) as usize,
            hidden_size: self.hidden_size,
            q_heads_local: self.q_heads_local,
            kv_heads_local: self.kv_heads_local,
            head_dim: self.head_dim,
            rotary_dim: self.rotary_dim,
            rope_theta: self.rope_theta,
            rms_norm_eps: self.rms_norm_eps,
            is_gated_q: self.is_gated_q,
            inter_local: self.inter_local,
            fc_is_concat,
            has_q_norm: self.q_norm.is_some(),
            has_k_norm: self.k_norm.is_some(),
            dense_kinds,
        };
        let meta_json = serialize_json_finite(&meta)?;
        writer.write_spec_meta_json_owned("q38_mtp", meta_json)
    }

    /// Hydrate `Qwen38MtpGpuDrafter` directly from `.sm75pack` v2 GPU buffers (zero safetensors I/O).
    #[allow(clippy::too_many_arguments)]
    pub fn try_hydrate_from_pack(
        meta_bytes: &[u8],
        gpu_map: &mut HashMap<String, LoadedGpuTensor>,
        num_spec_tokens: u32,
        rank: u32,
        world_size: u32,
        device_id: i32,
        runtime: &Arc<CudaRuntime>,
        max_num_seqs: usize,
        has_humming_int8: bool,
        num_sms: u32,
    ) -> Result<Option<Self>> {
        let meta: Q38MtpPackMeta = match deserialize_json_with_null_f32_recovery(meta_bytes) {
            Ok(m) => m,
            Err(_) => return Ok(None),
        };
        let tp = world_size.max(1) as usize;
        let r = rank as usize;
        if meta.version != 1 || meta.tp != tp || meta.rank != r {
            return Ok(None);
        }
        let fc_ok = if meta.fc_is_concat {
            spec_pack_has_dense(gpu_map, &meta.dense_kinds, "spec.q38_mtp.fc")
        } else {
            spec_pack_has_dense(gpu_map, &meta.dense_kinds, "spec.q38_mtp.fc_embedding")
                && spec_pack_has_dense(gpu_map, &meta.dense_kinds, "spec.q38_mtp.fc_hidden")
        };
        if !fc_ok
            || !gpu_map.contains_key("spec.q38_mtp.pre_fc_norm_embedding")
            || !gpu_map.contains_key("spec.q38_mtp.pre_fc_norm_hidden")
            || !gpu_map.contains_key("spec.q38_mtp.input_layernorm")
            || !gpu_map.contains_key("spec.q38_mtp.post_attention_layernorm")
            || !gpu_map.contains_key("spec.q38_mtp.final_norm")
            || !spec_pack_has_dense(gpu_map, &meta.dense_kinds, "spec.q38_mtp.q_proj")
            || !spec_pack_has_dense(gpu_map, &meta.dense_kinds, "spec.q38_mtp.k_proj")
            || !spec_pack_has_dense(gpu_map, &meta.dense_kinds, "spec.q38_mtp.v_proj")
            || !spec_pack_has_dense(gpu_map, &meta.dense_kinds, "spec.q38_mtp.o_proj")
            || !spec_pack_has_dense(gpu_map, &meta.dense_kinds, "spec.q38_mtp.gate_up_proj")
            || !spec_pack_has_dense(gpu_map, &meta.dense_kinds, "spec.q38_mtp.down_proj")
            || (meta.has_q_norm && !gpu_map.contains_key("spec.q38_mtp.q_norm"))
            || (meta.has_k_norm && !gpu_map.contains_key("spec.q38_mtp.k_norm"))
        {
            return Ok(None);
        }

        runtime.set_device(device_id)?;
        let pre_fc_norm_embedding = spec_pack_take_buf(gpu_map, "spec.q38_mtp.pre_fc_norm_embedding")?;
        let pre_fc_norm_hidden = spec_pack_take_buf(gpu_map, "spec.q38_mtp.pre_fc_norm_hidden")?;
        let fc = if meta.fc_is_concat {
            Q38MtpFcWeights::Concat {
                fc: spec_pack_take_dense(
                    gpu_map,
                    &meta.dense_kinds,
                    "spec.q38_mtp.fc",
                    has_humming_int8,
                )?,
            }
        } else {
            Q38MtpFcWeights::Split {
                fc_embedding: spec_pack_take_dense(
                    gpu_map,
                    &meta.dense_kinds,
                    "spec.q38_mtp.fc_embedding",
                    has_humming_int8,
                )?,
                fc_hidden: spec_pack_take_dense(
                    gpu_map,
                    &meta.dense_kinds,
                    "spec.q38_mtp.fc_hidden",
                    has_humming_int8,
                )?,
            }
        };
        let input_layernorm = spec_pack_take_buf(gpu_map, "spec.q38_mtp.input_layernorm")?;
        let q_proj = spec_pack_take_dense(
            gpu_map,
            &meta.dense_kinds,
            "spec.q38_mtp.q_proj",
            has_humming_int8,
        )?;
        let k_proj = spec_pack_take_dense(
            gpu_map,
            &meta.dense_kinds,
            "spec.q38_mtp.k_proj",
            has_humming_int8,
        )?;
        let v_proj = spec_pack_take_dense(
            gpu_map,
            &meta.dense_kinds,
            "spec.q38_mtp.v_proj",
            has_humming_int8,
        )?;
        let q_norm = if meta.has_q_norm {
            Some(spec_pack_take_buf(gpu_map, "spec.q38_mtp.q_norm")?)
        } else {
            None
        };
        let k_norm = if meta.has_k_norm {
            Some(spec_pack_take_buf(gpu_map, "spec.q38_mtp.k_norm")?)
        } else {
            None
        };
        let o_proj = spec_pack_take_dense(
            gpu_map,
            &meta.dense_kinds,
            "spec.q38_mtp.o_proj",
            has_humming_int8,
        )?;
        let post_attention_layernorm =
            spec_pack_take_buf(gpu_map, "spec.q38_mtp.post_attention_layernorm")?;
        let gate_up_proj = spec_pack_take_dense(
            gpu_map,
            &meta.dense_kinds,
            "spec.q38_mtp.gate_up_proj",
            has_humming_int8,
        )?;
        let down_proj = spec_pack_take_dense(
            gpu_map,
            &meta.dense_kinds,
            "spec.q38_mtp.down_proj",
            has_humming_int8,
        )?;
        let final_norm = spec_pack_take_buf(gpu_map, "spec.q38_mtp.final_norm")?;

        let h = meta.hidden_size;
        let hd = meta.head_dim;
        let max_seq_slots = max_num_seqs.clamp(1, 64);
        let bytes_per_page = 2 * Q38_MTP_PAGE_SIZE * meta.kv_heads_local * hd * 2;
        let max_pages_total =
            (Q38_MTP_MAX_KV_BYTES_PER_RANK / bytes_per_page.max(1)).max(max_seq_slots * 4);
        let pages_per_seq =
            (max_pages_total / max_seq_slots).clamp(4, Q38_MTP_DEFAULT_PAGES_PER_SEQ);
        let window_tokens = pages_per_seq * Q38_MTP_PAGE_SIZE;
        let kv_bytes =
            max_seq_slots * pages_per_seq * Q38_MTP_PAGE_SIZE * meta.kv_heads_local * hd * 2;
        let k_cache = runtime.alloc_device(kv_bytes)?;
        let v_cache = runtime.alloc_device(kv_bytes)?;
        let mut humming_locks = runtime.alloc_device(16_384 * std::mem::size_of::<i32>())?;
        let mut zero_hidden_row = runtime.alloc_device((h * 2).max(16))?;
        let pending_seam_hidden = runtime.alloc_device((max_seq_slots * h * 2).max(16))?;
        if runtime.backend() == CudaBackend::RealCuda {
            let zero_stream = runtime.create_stream()?;
            humming_locks.zero_async(&zero_stream)?;
            zero_hidden_row.zero_async(&zero_stream)?;
            zero_stream.synchronize()?;
        }
        let eff_spec = (num_spec_tokens as usize).clamp(1, 16);
        let supergraph = Q38MtpSuperGraphState::new(runtime, max_seq_slots, eff_spec, h, tp)?;

        let weights_vram_bytes = (pre_fc_norm_embedding.len()
            + pre_fc_norm_hidden.len()
            + input_layernorm.len()
            + q_proj.vram_bytes()
            + k_proj.vram_bytes()
            + v_proj.vram_bytes()
            + q_norm.as_ref().map_or(0, DeviceBuffer::len)
            + k_norm.as_ref().map_or(0, DeviceBuffer::len)
            + o_proj.vram_bytes()
            + post_attention_layernorm.len()
            + gate_up_proj.vram_bytes()
            + down_proj.vram_bytes()
            + final_norm.len()
            + pending_seam_hidden.len()
            + 2 * kv_bytes) as u64
            + fc.vram_bytes()
            + supergraph.vram_bytes();
        tracing::info!(
            rank,
            tp,
            num_spec_tokens = eff_spec,
            weights_mib = weights_vram_bytes / (1024 * 1024),
            "hydrated Qwen38MtpGpuDrafter directly from .sm75pack v2 (zero safetensors I/O)"
        );

        Ok(Some(Self {
            num_spec_tokens: eff_spec,
            hidden_size: h,
            q_heads_local: meta.q_heads_local,
            kv_heads_local: meta.kv_heads_local,
            head_dim: hd,
            rotary_dim: meta.rotary_dim,
            rope_theta: meta.rope_theta,
            rms_norm_eps: meta.rms_norm_eps,
            is_gated_q: meta.is_gated_q,
            inter_local: meta.inter_local,
            max_seq_slots,
            pages_per_seq,
            window_tokens,
            num_sms: resolve_device_sm_count(runtime, device_id, num_sms),
            decode_w8a8: env_int8_decode_w8a8(),
            pre_fc_norm_embedding,
            pre_fc_norm_hidden,
            fc,
            input_layernorm,
            q_proj,
            k_proj,
            v_proj,
            q_norm,
            k_norm,
            o_proj,
            post_attention_layernorm,
            gate_up_proj,
            down_proj,
            final_norm,
            humming_locks,
            zero_hidden_row,
            k_cache,
            v_cache,
            seq_kv_lens: vec![0; max_seq_slots],
            seq_ring_pos: vec![0; max_seq_slots],
            seq_last_base_len: vec![0; max_seq_slots],
            seq_last_base_ring: vec![0; max_seq_slots],
            seq_has_pending_drafts: vec![false; max_seq_slots],
            seq_last_pos: vec![0; max_seq_slots],
            seq_prefilled_up_to_pos: vec![0; max_seq_slots],
            pending_seam_hidden,
            seq_has_pending_seam: vec![false; max_seq_slots],
            seq_pending_seam_pos: vec![0; max_seq_slots],
            supergraph,
            hot_vocab_head: None,
            shared_lm_head: SharedTargetLmHead::Fp16,
            quant_summary: Int8QuantSummary::default(),
            weights_vram_bytes,
        }))
    }

    /// Load native `mtp.layers.0.*` from a `Qwen3.8-27B` checkpoint for real `MTP3`/`MTP4` drafting.
    #[allow(clippy::too_many_arguments)]
    pub fn load_with_quant(
        config: &Sm75Config,
        num_spec_tokens: u32,
        rank: u32,
        world_size: u32,
        device_id: i32,
        runtime: &Arc<CudaRuntime>,
        max_num_seqs: usize,
        dense_quant: DenseQuantMode,
        int8_sqnr_min_db: f32,
        has_humming_int8: bool,
        num_sms: u32,
    ) -> Result<Self> {
        runtime.set_device(device_id)?;
        let inspector = RealCheckpointInspector::open(&config.model_path)?;
        let tp = (world_size as usize).max(1);
        let r = rank as usize;
        if r >= tp {
            return Err(Sm75Error::InvalidConfig(format!(
                "Qwen38MtpGpuDrafter rank={r} >= tp={tp}"
            )));
        }

        let mp = if inspector.has_tensor("mtp.layers.0.input_layernorm.weight") {
            "mtp."
        } else if inspector.has_tensor("model.mtp.layers.0.input_layernorm.weight") {
            "model.mtp."
        } else if inspector.has_tensor("model.language_model.mtp.layers.0.input_layernorm.weight") {
            "model.language_model.mtp."
        } else {
            "mtp."
        };

        let in_ln_name = format!("{mp}layers.0.input_layernorm.weight");
        let in_ln_meta = inspector.tensor_meta(&in_ln_name).ok_or_else(|| {
            Sm75Error::Loader(format!(
                "missing Qwen3.8 MTP weight '{in_ln_name}' in {}",
                config.model_path
            ))
        })?;
        let h = in_ln_meta.shape[0];

        let q_name = format!("{mp}layers.0.self_attn.q_proj.weight");
        let k_name = format!("{mp}layers.0.self_attn.k_proj.weight");
        let v_name = format!("{mp}layers.0.self_attn.v_proj.weight");
        let o_name = format!("{mp}layers.0.self_attn.o_proj.weight");
        let g_name = format!("{mp}layers.0.mlp.gate_proj.weight");
        let u_name = format!("{mp}layers.0.mlp.up_proj.weight");
        let d_name = format!("{mp}layers.0.mlp.down_proj.weight");

        let q_meta = inspector
            .tensor_meta(&q_name)
            .ok_or_else(|| Sm75Error::Loader(format!("missing '{q_name}'")))?;
        let k_meta = inspector
            .tensor_meta(&k_name)
            .ok_or_else(|| Sm75Error::Loader(format!("missing '{k_name}'")))?;
        let o_meta = inspector
            .tensor_meta(&o_name)
            .ok_or_else(|| Sm75Error::Loader(format!("missing '{o_name}'")))?;
        let g_meta = inspector
            .tensor_meta(&g_name)
            .ok_or_else(|| Sm75Error::Loader(format!("missing '{g_name}'")))?;

        let q_out_total = q_meta.shape[0];
        let o_in_total = if o_meta.dtype == SafeDType::U8 {
            o_meta.shape[1] * 2
        } else {
            o_meta.shape[1]
        };
        let is_gated_q = q_out_total == o_in_total * 2;
        let k_out_total = k_meta.shape[0];

        let q_norm_name = format!("{mp}layers.0.self_attn.q_norm.weight");
        let hd = inspector
            .tensor_meta(&q_norm_name)
            .and_then(|m| m.shape.first().copied())
            .unwrap_or(256);
        let total_q_heads = (o_in_total / hd).max(1);
        let total_kv_heads = (k_out_total / hd).max(1);
        let inter_total = g_meta.shape[0];

        if total_q_heads % tp != 0 || inter_total % tp != 0 {
            return Err(Sm75Error::InvalidConfig(format!(
                "Qwen38MtpGpuDrafter Q={total_q_heads} / inter={inter_total} not divisible by tp={tp}"
            )));
        }

        let q_heads_local = total_q_heads / tp;
        let kv_heads_local = (total_kv_heads / tp).max(1);
        let kv_rank = if tp > total_kv_heads {
            (r * total_kv_heads) / tp
        } else {
            r
        };
        let inter_local = inter_total / tp;

        let mut quant_summary = Int8QuantSummary::default();
        let (pre_fc_norm_embedding, _) = load_full_f16(
            &inspector,
            runtime,
            &format!("{mp}pre_fc_norm_embedding.weight"),
        )?;
        let (pre_fc_norm_hidden, _) = load_full_f16(
            &inspector,
            runtime,
            &format!("{mp}pre_fc_norm_hidden.weight"),
        )?;

        let fc = if inspector.has_tensor(&format!("{mp}fc.weight")) {
            let fc_name = format!("{mp}fc.weight");
            let (host, n, k) = decode_rows_host(&inspector, &fc_name, &[(0, h)])?;
            let w = quantize_and_upload_dense_weight(
                runtime,
                &fc_name,
                host,
                n,
                k,
                dense_quant,
                int8_sqnr_min_db,
                has_humming_int8,
                rank,
                &mut quant_summary,
            )?;
            Q38MtpFcWeights::Concat { fc: w }
        } else {
            let fe_name = format!("{mp}fc_embedding.weight");
            let fh_name = format!("{mp}fc_hidden.weight");
            let (fe_host, fe_n, fe_k) = decode_rows_host(&inspector, &fe_name, &[(0, h)])?;
            let (fh_host, fh_n, fh_k) = decode_rows_host(&inspector, &fh_name, &[(0, h)])?;
            Q38MtpFcWeights::Split {
                fc_embedding: quantize_and_upload_dense_weight(
                    runtime,
                    &fe_name,
                    fe_host,
                    fe_n,
                    fe_k,
                    dense_quant,
                    int8_sqnr_min_db,
                    has_humming_int8,
                    rank,
                    &mut quant_summary,
                )?,
                fc_hidden: quantize_and_upload_dense_weight(
                    runtime,
                    &fh_name,
                    fh_host,
                    fh_n,
                    fh_k,
                    dense_quant,
                    int8_sqnr_min_db,
                    has_humming_int8,
                    rank,
                    &mut quant_summary,
                )?,
            }
        };

        let (input_layernorm, _) = load_full_f16(&inspector, runtime, &in_ln_name)?;
        let (post_attention_layernorm, _) = load_full_f16(
            &inspector,
            runtime,
            &format!("{mp}layers.0.post_attention_layernorm.weight"),
        )?;
        let final_norm_name = resolve_required(
            &inspector,
            &[
                format!("{mp}norm.weight"),
                format!("{mp}final_norm.weight"),
                "model.norm.weight".to_string(),
            ],
            "Qwen3.8 MTP final norm",
        )?;
        let (final_norm, _) = load_full_f16(&inspector, runtime, &final_norm_name)?;

        let q_local_rows = q_heads_local * hd * if is_gated_q { 2 } else { 1 };
        let kv_local_rows = kv_heads_local * hd;
        let o_local_cols = q_heads_local * hd;

        let (q_host, q_n, q_k) = decode_rows_host(
            &inspector,
            &q_name,
            &[(r * q_local_rows, (r + 1) * q_local_rows)],
        )?;
        let (k_host, k_n, k_k) = decode_rows_host(
            &inspector,
            &k_name,
            &[(kv_rank * kv_local_rows, (kv_rank + 1) * kv_local_rows)],
        )?;
        let (v_host, v_n, v_k) = decode_rows_host(
            &inspector,
            &v_name,
            &[(kv_rank * kv_local_rows, (kv_rank + 1) * kv_local_rows)],
        )?;
        let (o_host, o_n, o_k) =
            decode_cols_host(&inspector, &o_name, r * o_local_cols, (r + 1) * o_local_cols)?;

        let q_proj = quantize_and_upload_dense_weight(
            runtime,
            &q_name,
            q_host,
            q_n,
            q_k,
            dense_quant,
            int8_sqnr_min_db,
            has_humming_int8,
            rank,
            &mut quant_summary,
        )?;
        let k_proj = quantize_and_upload_dense_weight(
            runtime,
            &k_name,
            k_host,
            k_n,
            k_k,
            dense_quant,
            int8_sqnr_min_db,
            has_humming_int8,
            rank,
            &mut quant_summary,
        )?;
        let v_proj = quantize_and_upload_dense_weight(
            runtime,
            &v_name,
            v_host,
            v_n,
            v_k,
            dense_quant,
            int8_sqnr_min_db,
            has_humming_int8,
            rank,
            &mut quant_summary,
        )?;
        let o_proj = quantize_and_upload_dense_weight(
            runtime,
            &o_name,
            o_host,
            o_n,
            o_k,
            dense_quant,
            int8_sqnr_min_db,
            has_humming_int8,
            rank,
            &mut quant_summary,
        )?;

        let q_norm = inspector
            .resolve_first_present(&[&q_norm_name])
            .map(|n| load_full_f16(&inspector, runtime, &n).map(|(b, _)| b))
            .transpose()?;
        let k_norm = inspector
            .resolve_first_present(&[&format!("{mp}layers.0.self_attn.k_norm.weight")])
            .map(|n| load_full_f16(&inspector, runtime, &n).map(|(b, _)| b))
            .transpose()?;

        let (g_host, _, g_k) = decode_rows_host(
            &inspector,
            &g_name,
            &[(r * inter_local, (r + 1) * inter_local)],
        )?;
        let (u_host, _, _) = decode_rows_host(
            &inspector,
            &u_name,
            &[(r * inter_local, (r + 1) * inter_local)],
        )?;
        let gu_host = SlicedWeightHost::concat(g_host, u_host);
        let gate_up_proj = quantize_and_upload_dense_weight(
            runtime,
            &format!("{mp}layers.0.mlp.gate_up_proj.weight"),
            gu_host,
            2 * inter_local,
            g_k,
            dense_quant,
            int8_sqnr_min_db,
            has_humming_int8,
            rank,
            &mut quant_summary,
        )?;
        let (d_host, d_n, d_k) =
            decode_cols_host(&inspector, &d_name, r * inter_local, (r + 1) * inter_local)?;
        let down_proj = quantize_and_upload_dense_weight(
            runtime,
            &d_name,
            d_host,
            d_n,
            d_k,
            dense_quant,
            int8_sqnr_min_db,
            has_humming_int8,
            rank,
            &mut quant_summary,
        )?;

        let max_seq_slots = max_num_seqs.clamp(1, 64);
        let bytes_per_page = 2 * Q38_MTP_PAGE_SIZE * kv_heads_local * hd * 2;
        let max_pages_total =
            (Q38_MTP_MAX_KV_BYTES_PER_RANK / bytes_per_page.max(1)).max(max_seq_slots * 4);
        let pages_per_seq = (max_pages_total / max_seq_slots).clamp(4, Q38_MTP_DEFAULT_PAGES_PER_SEQ);
        let window_tokens = pages_per_seq * Q38_MTP_PAGE_SIZE;
        let kv_bytes = max_seq_slots * pages_per_seq * Q38_MTP_PAGE_SIZE * kv_heads_local * hd * 2;
        let k_cache = runtime.alloc_device(kv_bytes)?;
        let v_cache = runtime.alloc_device(kv_bytes)?;

        let mut humming_locks = runtime.alloc_device(16_384 * std::mem::size_of::<i32>())?;
        let mut zero_hidden_row = runtime.alloc_device((h * 2).max(16))?;
        let pending_seam_hidden = runtime.alloc_device((max_seq_slots * h * 2).max(16))?;
        if runtime.backend() == CudaBackend::RealCuda {
            let zero_stream = runtime.create_stream()?;
            humming_locks.zero_async(&zero_stream)?;
            zero_hidden_row.zero_async(&zero_stream)?;
            zero_stream.synchronize()?;
        }
        let eff_spec = (num_spec_tokens as usize).clamp(1, 16);
        let mut supergraph = Q38MtpSuperGraphState::new(runtime, max_seq_slots, eff_spec, h, tp)?;
        supergraph.enabled =
            supergraph.enabled && crate::context::cuda_graph_enabled_for_config(config);

        let weights_vram_bytes = (pre_fc_norm_embedding.len()
            + pre_fc_norm_hidden.len()
            + input_layernorm.len()
            + q_proj.vram_bytes()
            + k_proj.vram_bytes()
            + v_proj.vram_bytes()
            + q_norm.as_ref().map_or(0, DeviceBuffer::len)
            + k_norm.as_ref().map_or(0, DeviceBuffer::len)
            + o_proj.vram_bytes()
            + post_attention_layernorm.len()
            + gate_up_proj.vram_bytes()
            + down_proj.vram_bytes()
            + final_norm.len()
            + pending_seam_hidden.len()
            + 2 * kv_bytes) as u64
            + fc.vram_bytes()
            + supergraph.vram_bytes();

        inspector.advise_dontneed_loaded_shards();

        Ok(Self {
            num_spec_tokens: eff_spec,
            hidden_size: h,
            q_heads_local,
            kv_heads_local,
            head_dim: hd,
            rotary_dim: (hd as i32).min(64),
            rope_theta: 10_000_000.0,
            rms_norm_eps: 1e-6,
            is_gated_q,
            inter_local,
            max_seq_slots,
            pages_per_seq,
            window_tokens,
            num_sms: resolve_device_sm_count(runtime, device_id, num_sms),
            decode_w8a8: env_int8_decode_w8a8(),
            pre_fc_norm_embedding,
            pre_fc_norm_hidden,
            fc,
            input_layernorm,
            q_proj,
            k_proj,
            v_proj,
            q_norm,
            k_norm,
            o_proj,
            post_attention_layernorm,
            gate_up_proj,
            down_proj,
            final_norm,
            humming_locks,
            zero_hidden_row,
            k_cache,
            v_cache,
            seq_kv_lens: vec![0; max_seq_slots],
            seq_ring_pos: vec![0; max_seq_slots],
            seq_last_base_len: vec![0; max_seq_slots],
            seq_last_base_ring: vec![0; max_seq_slots],
            seq_has_pending_drafts: vec![false; max_seq_slots],
            seq_last_pos: vec![0; max_seq_slots],
            seq_prefilled_up_to_pos: vec![0; max_seq_slots],
            pending_seam_hidden,
            seq_has_pending_seam: vec![false; max_seq_slots],
            seq_pending_seam_pos: vec![0; max_seq_slots],
            supergraph,
            hot_vocab_head: None,
            shared_lm_head: SharedTargetLmHead::Fp16,
            quant_summary,
            weights_vram_bytes,
        })
    }

    pub fn set_shared_lm_head(&mut self, lm_head: SharedTargetLmHead) {
        self.shared_lm_head = lm_head;
    }

    pub fn set_hot_vocab_head(&mut self, head: Option<HotVocabNvfp4Head>) {
        self.hot_vocab_head = head;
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

    #[inline]
    pub(crate) fn quant_summary(&self) -> &Int8QuantSummary {
        &self.quant_summary
    }

    pub fn reset_seq_slot(&mut self, seq_slot: u32) {
        let s = (seq_slot as usize) % self.max_seq_slots;
        self.seq_kv_lens[s] = 0;
        self.seq_ring_pos[s] = 0;
        self.seq_last_base_len[s] = 0;
        self.seq_last_base_ring[s] = 0;
        self.seq_has_pending_drafts[s] = false;
        self.seq_last_pos[s] = 0;
        self.seq_prefilled_up_to_pos[s] = 0;
        self.seq_has_pending_seam[s] = false;
        self.seq_pending_seam_pos[s] = 0;
    }

    /// 2-stage KV-only Prefill / Accepted-Suffix ingestion for a contiguous chunk (`<= 512`)
    /// of target hidden states (`#1994` offset-successor semantics: row `t` consumes token `t + 1`).
    ///
    /// Stage 1: `pre_fc_norm_hidden` (+ optional `tp_embed_tokens_fp16` -> `pre_fc_norm_embedding`)
    ///          -> `fc` -> single `input_layernorm` (no double RMSNorm in `Split` mode!).
    /// Stage 2: `k_proj`/`v_proj` -> optional `k_norm` -> K-only `qsa_neox_partial_rope_fp16`
    ///          -> `qsa_kv_quant_store`.
    #[allow(clippy::too_many_arguments)]
    unsafe fn ingest_kv_rows_chunk(
        &self,
        refs: &mut SpecRuntimeRefs<'_>,
        d_hidden_chunk: *const c_void,
        opt_token_ids: Option<&[i32]>,
        positions: &[i32],
        slot_mappings: &[i64],
    ) -> Result<()> {
        let count = positions.len();
        if count == 0 {
            return Ok(());
        }
        let h = self.hidden_size;
        let hd = self.head_dim;
        let kv_h = self.kv_heads_local;
        let kv_dim = kv_h * hd;
        let row_bytes = h * 2;
        let locks = self.humming_locks.raw_mut_ptr() as *mut i32;

        let mark = refs.arena.checkpoint();
        let res = (|refs: &mut SpecRuntimeRefs<'_>| -> Result<()> {
            let d_pos = refs.arena.alloc_typed::<i32>(count)?;
            let d_slots = refs.arena.alloc_typed::<i64>(count)?;
            let d_h_norm = refs.arena.alloc(count * row_bytes)?;
            let d_mtp_h = refs.arena.alloc(count * row_bytes)?;
            let d_norm = refs.arena.alloc(count * row_bytes)?;
            let d_k = refs.arena.alloc(count * kv_dim * 2)?;
            let d_v = refs.arena.alloc(count * kv_dim * 2)?;

            refs.runtime.memcpy_h2d_async(
                d_pos.as_mut_ptr(),
                bytemuck::cast_slice(positions),
                refs.stream,
            )?;
            refs.runtime.memcpy_h2d_async(
                d_slots.as_mut_ptr(),
                bytemuck::cast_slice(slot_mappings),
                refs.stream,
            )?;

            refs.aot.rmsnorm_fp16(
                d_hidden_chunk,
                self.pre_fc_norm_hidden.as_ptr(),
                d_h_norm.as_mut_ptr(),
                count as i64,
                h as i32,
                self.rms_norm_eps,
                1,
                refs.stream.raw(),
            )?;

            // Stage 1: Fuse hidden (+ optional offset-successor token embed) + single `input_layernorm`.
            let d_norm_in: *const c_void = match (&self.fc, opt_token_ids) {
                (Q38MtpFcWeights::Concat { fc }, Some(toks)) => {
                    let d_toks = refs.arena.alloc_typed::<i32>(count)?;
                    let d_emb = refs.arena.alloc(count * row_bytes)?;
                    let d_emb_norm = refs.arena.alloc(count * row_bytes)?;
                    let d_cat = refs.arena.alloc(count * 2 * row_bytes)?;
                    refs.runtime.memcpy_h2d_async(
                        d_toks.as_mut_ptr(),
                        bytemuck::cast_slice(toks),
                        refs.stream,
                    )?;
                    tp_embed_tokens_fp16(
                        refs,
                        d_toks.as_ptr() as *const i32,
                        d_emb.as_mut_ptr(),
                        count,
                        h,
                    )?;
                    refs.aot.rmsnorm_fp16(
                        d_emb.as_ptr(),
                        self.pre_fc_norm_embedding.as_ptr(),
                        d_emb_norm.as_mut_ptr(),
                        count as i64,
                        h as i32,
                        self.rms_norm_eps,
                        1,
                        refs.stream.raw(),
                    )?;
                    for i in 0..count {
                        let dst_row = (d_cat.as_mut_ptr() as *mut u8).add(i * 2 * row_bytes);
                        let src_e = (d_emb_norm.as_ptr() as *const u8).add(i * row_bytes)
                            as *const c_void;
                        let src_h =
                            (d_h_norm.as_ptr() as *const u8).add(i * row_bytes) as *const c_void;
                        refs.runtime.memcpy_d2d_async(
                            dst_row as *mut c_void,
                            src_e,
                            row_bytes,
                            refs.stream,
                        )?;
                        refs.runtime.memcpy_d2d_async(
                            dst_row.add(row_bytes) as *mut c_void,
                            src_h,
                            row_bytes,
                            refs.stream,
                        )?;
                    }
                    spec_dispatch_dense_linear(
                        refs.aot,
                        refs.cublas,
                        refs.stream,
                        refs.arena,
                        self.num_sms,
                        self.decode_w8a8,
                        locks,
                        count,
                        h,
                        2 * h,
                        d_cat.as_ptr(),
                        fc,
                        d_mtp_h.as_mut_ptr(),
                    )?;
                    refs.aot.rmsnorm_fp16(
                        d_mtp_h.as_ptr(),
                        self.input_layernorm.as_ptr(),
                        d_norm.as_mut_ptr(),
                        count as i64,
                        h as i32,
                        self.rms_norm_eps,
                        1,
                        refs.stream.raw(),
                    )?;
                    d_norm.as_ptr()
                }
                (Q38MtpFcWeights::Concat { fc }, None) => {
                    let d_cat = refs.arena.alloc(count * 2 * row_bytes)?;
                    for i in 0..count {
                        let dst_row = (d_cat.as_mut_ptr() as *mut u8).add(i * 2 * row_bytes);
                        let src_h =
                            (d_h_norm.as_ptr() as *const u8).add(i * row_bytes) as *const c_void;
                        refs.runtime.memcpy_d2d_async(
                            dst_row as *mut c_void,
                            self.zero_hidden_row.as_ptr(),
                            row_bytes,
                            refs.stream,
                        )?;
                        refs.runtime.memcpy_d2d_async(
                            dst_row.add(row_bytes) as *mut c_void,
                            src_h,
                            row_bytes,
                            refs.stream,
                        )?;
                    }
                    spec_dispatch_dense_linear(
                        refs.aot,
                        refs.cublas,
                        refs.stream,
                        refs.arena,
                        self.num_sms,
                        self.decode_w8a8,
                        locks,
                        count,
                        h,
                        2 * h,
                        d_cat.as_ptr(),
                        fc,
                        d_mtp_h.as_mut_ptr(),
                    )?;
                    refs.aot.rmsnorm_fp16(
                        d_mtp_h.as_ptr(),
                        self.input_layernorm.as_ptr(),
                        d_norm.as_mut_ptr(),
                        count as i64,
                        h as i32,
                        self.rms_norm_eps,
                        1,
                        refs.stream.raw(),
                    )?;
                    d_norm.as_ptr()
                }
                (
                    Q38MtpFcWeights::Split {
                        fc_embedding,
                        fc_hidden,
                    },
                    Some(toks),
                ) => {
                    let d_toks = refs.arena.alloc_typed::<i32>(count)?;
                    let d_emb = refs.arena.alloc(count * row_bytes)?;
                    let d_emb_norm = refs.arena.alloc(count * row_bytes)?;
                    refs.runtime.memcpy_h2d_async(
                        d_toks.as_mut_ptr(),
                        bytemuck::cast_slice(toks),
                        refs.stream,
                    )?;
                    tp_embed_tokens_fp16(
                        refs,
                        d_toks.as_ptr() as *const i32,
                        d_emb.as_mut_ptr(),
                        count,
                        h,
                    )?;
                    refs.aot.rmsnorm_fp16(
                        d_emb.as_ptr(),
                        self.pre_fc_norm_embedding.as_ptr(),
                        d_emb_norm.as_mut_ptr(),
                        count as i64,
                        h as i32,
                        self.rms_norm_eps,
                        1,
                        refs.stream.raw(),
                    )?;
                    spec_dispatch_dense_linear(
                        refs.aot,
                        refs.cublas,
                        refs.stream,
                        refs.arena,
                        self.num_sms,
                        self.decode_w8a8,
                        locks,
                        count,
                        h,
                        h,
                        d_emb_norm.as_ptr(),
                        fc_embedding,
                        d_mtp_h.as_mut_ptr(),
                    )?;
                    spec_dispatch_dense_linear(
                        refs.aot,
                        refs.cublas,
                        refs.stream,
                        refs.arena,
                        self.num_sms,
                        self.decode_w8a8,
                        locks,
                        count,
                        h,
                        h,
                        d_h_norm.as_ptr(),
                        fc_hidden,
                        d_norm.as_mut_ptr(),
                    )?;
                    // Single fused add + RMSNorm: `d_mtp_h += d_norm`, `d_norm = rmsnorm(d_mtp_h)`.
                    refs.aot.fused_add_rmsnorm_fp16(
                        d_norm.as_mut_ptr(),
                        d_mtp_h.as_mut_ptr(),
                        self.input_layernorm.as_ptr(),
                        count as i64,
                        h as i32,
                        self.rms_norm_eps,
                        1,
                        refs.stream.raw(),
                    )?;
                    d_norm.as_ptr()
                }
                (Q38MtpFcWeights::Split { fc_hidden, .. }, None) => {
                    spec_dispatch_dense_linear(
                        refs.aot,
                        refs.cublas,
                        refs.stream,
                        refs.arena,
                        self.num_sms,
                        self.decode_w8a8,
                        locks,
                        count,
                        h,
                        h,
                        d_h_norm.as_ptr(),
                        fc_hidden,
                        d_mtp_h.as_mut_ptr(),
                    )?;
                    refs.aot.rmsnorm_fp16(
                        d_mtp_h.as_ptr(),
                        self.input_layernorm.as_ptr(),
                        d_norm.as_mut_ptr(),
                        count as i64,
                        h as i32,
                        self.rms_norm_eps,
                        1,
                        refs.stream.raw(),
                    )?;
                    d_norm.as_ptr()
                }
            };

            // Stage 2: KV-only projection + optional k_norm + K-only RoPE + paged KV store.
            spec_dispatch_dense_linear(
                refs.aot,
                refs.cublas,
                refs.stream,
                refs.arena,
                self.num_sms,
                self.decode_w8a8,
                locks,
                count,
                kv_dim,
                h,
                d_norm_in,
                &self.k_proj,
                d_k.as_mut_ptr(),
            )?;
            spec_dispatch_dense_linear(
                refs.aot,
                refs.cublas,
                refs.stream,
                refs.arena,
                self.num_sms,
                self.decode_w8a8,
                locks,
                count,
                kv_dim,
                h,
                d_norm_in,
                &self.v_proj,
                d_v.as_mut_ptr(),
            )?;
            if let Some(ref kn) = self.k_norm {
                refs.aot.qk_rmsnorm_fp16(
                    d_k.as_mut_ptr(),
                    kn.as_ptr(),
                    count as i64,
                    kv_h as i32,
                    hd as i32,
                    self.rms_norm_eps,
                    1,
                    refs.stream.raw(),
                )?;
            }
            refs.aot.qsa_neox_partial_rope_fp16(
                std::ptr::null_mut(),
                d_k.as_mut_ptr(),
                d_pos.as_ptr() as *const i32,
                count as i64,
                0,
                kv_h as i32,
                hd as i32,
                self.rotary_dim,
                self.rope_theta,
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
                hd as i32,
                Q38_MTP_PAGE_SIZE as i32,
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

    /// 2-stage KV-only Prefill ingestion populating `Qwen38MtpGpuDrafter`'s paged KV ring.
    #[allow(clippy::too_many_arguments)]
    pub fn on_prefill_context(
        &mut self,
        refs: &mut SpecRuntimeRefs<'_>,
        seq_slots: &[u32],
        seq_start_positions: &[u32],
        seq_token_counts: &[u32],
        d_target_hidden: *const c_void,
    ) -> Result<()> {
        self.on_prefill_context_with_tokens(
            refs,
            seq_slots,
            seq_start_positions,
            seq_token_counts,
            d_target_hidden,
            None,
        )
    }

    /// 2-stage KV-only Prefill ingestion with flat prompt `token_ids` obeying `#1994`
    /// offset-successor semantics (`row t` consumes `tok_{t+1}`, preserving chunk seams).
    #[allow(clippy::too_many_arguments)]
    pub fn on_prefill_context_with_tokens(
        &mut self,
        refs: &mut SpecRuntimeRefs<'_>,
        seq_slots: &[u32],
        seq_start_positions: &[u32],
        seq_token_counts: &[u32],
        d_target_hidden: *const c_void,
        all_token_ids: Option<&[u32]>,
    ) -> Result<()> {
        let num_seqs = seq_slots.len();
        if num_seqs == 0 {
            return Ok(());
        }
        let is_real =
            refs.runtime.backend() == CudaBackend::RealCuda && !d_target_hidden.is_null();
        let row_bytes = self.hidden_size * 2;
        let win = self.window_tokens;

        let mut row_cursor = 0usize;
        for s_idx in 0..num_seqs {
            let cnt = seq_token_counts.get(s_idx).copied().unwrap_or(0) as usize;
            let start_pos = seq_start_positions.get(s_idx).copied().unwrap_or(0);
            let s = (seq_slots[s_idx] as usize) % self.max_seq_slots;
            let seq_row_off = row_cursor;
            row_cursor += cnt;
            if cnt == 0 {
                continue;
            }

            if start_pos == 0 || start_pos < self.seq_prefilled_up_to_pos[s] {
                self.reset_seq_slot(s as u32);
            }

            let seam_active = self.seq_has_pending_seam[s]
                && self.seq_pending_seam_pos[s].saturating_add(1) == start_pos;
            let interior_pairs = cnt.saturating_sub(1);
            let (skip_pairs, _, _, _) = compute_mtp_prefill_ring_advance(
                self.seq_kv_lens[s],
                self.seq_ring_pos[s],
                cnt,
                seam_active,
                win,
            );

            let mut cur_len = self.seq_kv_lens[s];
            let mut cur_ring = self.seq_ring_pos[s] % win;
            if skip_pairs > 0 {
                cur_len = (cur_len + skip_pairs).min(win);
                cur_ring = (cur_ring + skip_pairs) % win;
            }

            let seq_toks = all_token_ids.and_then(|all| all.get(seq_row_off..seq_row_off + cnt));

            // 1. Optional seam pair `(pending_seam_hidden[s], chunk_tok[0])` at RoPE pos `start_pos`.
            let mut pair_idx = 0usize;
            if seam_active {
                if pair_idx >= skip_pairs {
                    if is_real {
                        let pos_i32 = [start_pos as i32];
                        let phys_slot = [(s * win + cur_ring) as i64];
                        let tok_arr = seq_toks.map(|ts| [ts[0] as i32]);
                        unsafe {
                            let seam_ptr = (self.pending_seam_hidden.as_ptr() as *const u8)
                                .add(s * row_bytes)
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
                let c = (interior_pairs - t).min(Q38_MTP_PREFILL_CHUNK);
                if is_real {
                    let mut pos_vec = Vec::with_capacity(c);
                    let mut slot_vec = Vec::with_capacity(c);
                    let mut tok_vec = seq_toks.map(|_| Vec::with_capacity(c));
                    for j in 0..c {
                        pos_vec.push((start_pos + (t + j + 1) as u32) as i32);
                        slot_vec.push((s * win + cur_ring) as i64);
                        if let (Some(tv), Some(st)) = (tok_vec.as_mut(), seq_toks) {
                            tv.push(st[t + j + 1] as i32);
                        }
                        cur_len = (cur_len + 1).min(win);
                        cur_ring = (cur_ring + 1) % win;
                    }
                    unsafe {
                        let h_ptr = (d_target_hidden as *const u8)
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

            if is_real {
                unsafe {
                    let src = (d_target_hidden as *const u8)
                        .add((seq_row_off + cnt - 1) * row_bytes)
                        as *const c_void;
                    let dst = (self.pending_seam_hidden.as_mut_ptr() as *mut u8)
                        .add(s * row_bytes) as *mut c_void;
                    refs.runtime.memcpy_d2d_async(dst, src, row_bytes, refs.stream)?;
                }
            }
            self.seq_has_pending_seam[s] = true;
            self.seq_pending_seam_pos[s] = start_pos + (cnt as u32) - 1;
            self.seq_kv_lens[s] = cur_len;
            self.seq_ring_pos[s] = cur_ring;
            self.seq_last_base_len[s] = cur_len;
            self.seq_last_base_ring[s] = cur_ring;
            self.seq_has_pending_drafts[s] = false;
            self.seq_last_pos[s] = start_pos + (cnt as u32);
            self.seq_prefilled_up_to_pos[s] = start_pos + (cnt as u32);
        }
        Ok(())
    }

    /// Execute `num_spec_tokens` (3 for MTP3 / 4 for MTP4) real autoregressive GPU steps through
    /// `mtp.layers.0.*`, sharing the target model's `embed_tokens_tp` and `lm_head`.
    #[allow(clippy::too_many_arguments)]
    pub fn propose_after_step(
        &mut self,
        refs: &mut SpecRuntimeRefs<'_>,
        seq_slots: &[u32],
        bonus_tokens: &[u32],
        next_positions: &[u32],
        row_offsets: &[usize],
        committed_counts: &[usize],
        d_target_hidden: *const c_void,
    ) -> Result<Vec<Vec<u32>>> {
        self.propose_after_step_with_tokens(
            refs,
            seq_slots,
            bonus_tokens,
            next_positions,
            row_offsets,
            committed_counts,
            d_target_hidden,
            None,
        )
    }

    /// Execute `num_spec_tokens` autoregressive MTP steps with optional flat batch `all_token_ids`
    /// so prompt prefix rows and accepted verify suffix rows are written to MTP KV with exact
    /// `#1994` offset-successor `(h_target[t], tok_{t+1})` pairs before step 0!
    #[allow(clippy::too_many_arguments)]
    pub fn propose_after_step_with_tokens(
        &mut self,
        refs: &mut SpecRuntimeRefs<'_>,
        seq_slots: &[u32],
        bonus_tokens: &[u32],
        next_positions: &[u32],
        row_offsets: &[usize],
        committed_counts: &[usize],
        d_target_hidden: *const c_void,
        all_token_ids: Option<&[u32]>,
    ) -> Result<Vec<Vec<u32>>> {
        let batch = seq_slots.len();
        if batch == 0 {
            return Ok(Vec::new());
        }
        let k_steps = self.num_spec_tokens;
        if refs.runtime.backend() != CudaBackend::RealCuda || d_target_hidden.is_null() {
            return Ok(bonus_tokens.iter().map(|&t| vec![t; k_steps]).collect());
        }

        let h = self.hidden_size;
        let hd = self.head_dim;
        let q_h = self.q_heads_local;
        let kv_h = self.kv_heads_local;
        let q_proj_rows = q_h * hd * if self.is_gated_q { 2 } else { 1 };
        let q_dim = q_h * hd;
        let kv_dim = kv_h * hd;
        let inter = self.inter_local;
        let win = self.window_tokens;
        let row_bytes = h * 2;
        let vocab_local = (refs.vocab_end - refs.vocab_start) as usize;
        let locks = self.humming_locks.raw_mut_ptr() as *mut i32;

        // Resolve per-sequence starting MTP KV ring offset (`base_lens[i]`, `base_rings[i]`),
        // writing any un-ingested prompt prefix rows or accepted verify suffix rows into MTP KV
        // BEFORE step 0 (eliminates uninitialized KV holes & draft-hidden drift!).
        let mut base_lens = Vec::with_capacity(batch);
        let mut base_rings = Vec::with_capacity(batch);
        let mut norm_slots = Vec::with_capacity(batch);
        for i in 0..batch {
            let s = (seq_slots[i] as usize) % self.max_seq_slots;
            norm_slots.push(s);
            let r0 = row_offsets.get(i).copied().unwrap_or(i);
            let cnt = committed_counts.get(i).copied().unwrap_or(1).max(1);
            let pos = next_positions[i];
            if pos == 0 || pos < self.seq_last_pos[s] {
                self.reset_seq_slot(s as u32);
            }

            if self.seq_has_pending_drafts[s] {
                let acc = cnt.saturating_sub(1);
                let prev_len = self.seq_last_base_len[s];
                let prev_ring = self.seq_last_base_ring[s] % win;
                let seq_toks = all_token_ids.and_then(|all| all.get(r0..r0 + cnt));

                if acc > 0 {
                    if let Some(st) = seq_toks {
                        // Refresh all `acc` accepted suffix rows `(h_target[r0 + j], tok_{j+1})`
                        // at ring slots `(prev_ring + 1 + j) % win` with exact ground-truth target
                        // hidden states (zero drift + zero missing tail KV even at `acc == k_steps`).
                        let mut pos_vec = Vec::with_capacity(acc);
                        let mut slot_vec = Vec::with_capacity(acc);
                        let mut tok_vec = Vec::with_capacity(acc);
                        for j in 0..acc {
                            let ring_j = (prev_ring + 1 + j) % win;
                            let row_pos = pos.saturating_sub((acc - j) as u32);
                            pos_vec.push(row_pos as i32);
                            slot_vec.push((s * win + ring_j) as i64);
                            tok_vec.push(st[j + 1] as i32);
                        }
                        unsafe {
                            let h_ptr =
                                (d_target_hidden as *const u8).add(r0 * row_bytes) as *const c_void;
                            self.ingest_kv_rows_chunk(
                                refs,
                                h_ptr,
                                Some(&tok_vec),
                                &pos_vec,
                                &slot_vec,
                            )?;
                        }
                    } else {
                        // Legacy caller without `all_token_ids`: preserve `1 + min(acc, k_steps-1)`
                        // previously-written draft KVs and ingest any extra accepted tail rows.
                        let max_prev_draft_kvs = k_steps.saturating_sub(1);
                        if acc > max_prev_draft_kvs {
                            let extra = acc - max_prev_draft_kvs;
                            let mut pos_vec = Vec::with_capacity(extra);
                            let mut slot_vec = Vec::with_capacity(extra);
                            for j in 0..extra {
                                let ring_j = (prev_ring + 1 + max_prev_draft_kvs + j) % win;
                                let row_pos = pos.saturating_sub((extra - j) as u32);
                                pos_vec.push(row_pos as i32);
                                slot_vec.push((s * win + ring_j) as i64);
                            }
                            unsafe {
                                let h_ptr = (d_target_hidden as *const u8)
                                    .add((r0 + max_prev_draft_kvs) * row_bytes)
                                    as *const c_void;
                                self.ingest_kv_rows_chunk(refs, h_ptr, None, &pos_vec, &slot_vec)?;
                            }
                        }
                    }
                }
                base_lens.push((prev_len + 1 + acc).min(win));
                base_rings.push((prev_ring + 1 + acc) % win);
            } else {
                // Fresh / final prefill chunk: ingest pending seam + `(cnt - 1)` prefix rows now.
                let chunk_start = pos.saturating_sub(cnt as u32);
                if (cnt > 1 || self.seq_has_pending_seam[s])
                    && chunk_start >= self.seq_prefilled_up_to_pos[s]
                {
                    let seq_toks = all_token_ids.and_then(|all| all.get(r0..r0 + cnt));
                    unsafe {
                        let seq_ptr =
                            (d_target_hidden as *const u8).add(r0 * row_bytes) as *const c_void;
                        self.on_prefill_context_with_tokens(
                            refs,
                            &[s as u32],
                            &[chunk_start],
                            &[cnt as u32],
                            seq_ptr,
                            seq_toks,
                        )?;
                    }
                }
                self.seq_has_pending_seam[s] = false;
                base_lens.push(self.seq_kv_lens[s]);
                base_rings.push(self.seq_ring_pos[s] % win);
            }
        }

        // Activate §11s MTP4 Super-Graph primitives (`mtp_sync_compact`, `mtp_advance_draft_step`,
        // `lm_head_hot_vocab_nvfp4`) gated by `refs.aot.has_*()`!
        let can_sync_compact = self.supergraph.enabled
            && crate::context::cuda_graph_enabled_for_config(refs.config)
            && batch <= self.supergraph.max_batch
            && k_steps <= self.supergraph.num_spec_tokens
            && refs.aot.has_mtp_sync_compact()
            && (0..batch).all(|i| {
                let cnt = committed_counts.get(i).copied().unwrap_or(1).max(1) as u32;
                next_positions[i] >= cnt
            });
        let use_in_graph_advance = can_sync_compact && refs.aot.has_mtp_advance_draft_step();
        let can_p2p_top1 = refs.world_size > 1
            && refs.world_size <= 8
            && batch <= SPEC_DEVICE_CHAIN_MAX_BATCH
            && refs.aot.has_p2p_top1_reduce_fp16()
            && refs
                .p2p_buffers
                .is_some_and(|p| p.peers_initialized && p.max_elems >= ((batch + 1) & !1) * 4);
        let zero_sync_all_steps =
            use_in_graph_advance && (refs.world_size <= 1 || can_p2p_top1);
        let use_hot_vocab = self
            .hot_vocab_head
            .as_ref()
            .is_some_and(|hv| {
                hv.hot_vocab_size > 0 && (!hv.w_is_vec4 || (hv.hot_vocab_size % 32) == 0)
            })
            && refs.aot.has_lm_head_hot_vocab_nvfp4()
            && (h % 32) == 0;

        let mark = refs.arena.checkpoint();
        let d_cur_h = refs.arena.alloc(batch * h * 2)?;
        let d_emb = refs.arena.alloc(batch * h * 2)?;
        let d_emb_norm = refs.arena.alloc(batch * h * 2)?;
        let d_h_norm = refs.arena.alloc(batch * h * 2)?;
        let d_cat = refs.arena.alloc(batch * (2 * h) * 2)?;
        let d_mtp_h = refs.arena.alloc(batch * h * 2)?;
        let d_norm = refs.arena.alloc(batch * h * 2)?;
        let d_q_raw = refs.arena.alloc(batch * q_proj_rows * 2)?;
        let d_q = refs.arena.alloc(batch * q_dim * 2)?;
        let d_gate = refs.arena.alloc(batch * q_dim * 2)?;
        let d_k = refs.arena.alloc(batch * kv_dim * 2)?;
        let d_v = refs.arena.alloc(batch * kv_dim * 2)?;
        let d_attn_out = refs.arena.alloc(batch * q_dim * 2)?;
        let d_local_out = refs.arena.alloc(batch * h * 2)?;
        let d_reduced = refs.arena.alloc(batch * h * 2)?;
        let d_gu = refs.arena.alloc(batch * (2 * inter) * 2)?;
        let d_act = refs.arena.alloc(batch * inter * 2)?;
        let d_logits = if use_hot_vocab {
            refs.arena.alloc(16)?
        } else {
            refs.arena.alloc(batch * vocab_local * 2)?
        };
        let d_tok_ids = refs.arena.alloc_typed::<i32>(batch)?;
        let d_pos_ids = refs.arena.alloc_typed::<i32>(batch)?;
        let d_kv_slots = refs.arena.alloc_typed::<i64>(batch)?;
        let d_cu_q = refs.arena.alloc_typed::<i32>(batch + 1)?;
        let d_seq_lens_kv = refs.arena.alloc_typed::<i32>(batch)?;
        let d_block_table = refs.arena.alloc_typed::<i32>(batch * self.pages_per_seq)?;
        let d_t2r = refs.arena.alloc_typed::<i32>(batch)?;
        let d_fa_ws = refs.arena.alloc(64 * 1024)?;
        let d_out_ids = refs.arena.alloc_typed::<i32>(batch)?;
        let d_out_vals = refs.arena.alloc_typed::<f32>(batch)?;

        // Gather each sequence's last committed target hidden row `[batch, H]` and block tables.
        let mut h_block_table = vec![-1i32; batch * self.pages_per_seq];
        let mut h_cu_q = Vec::with_capacity(batch + 1);
        let mut h_t2r = Vec::with_capacity(batch);
        h_cu_q.push(0i32);
        let mut total_target_rows = 1usize;
        for i in 0..batch {
            let r0 = row_offsets.get(i).copied().unwrap_or(i);
            let cnt = committed_counts.get(i).copied().unwrap_or(1).max(1);
            total_target_rows = total_target_rows.max(r0 + cnt);
            let s = norm_slots[i];
            let base_page = s * self.pages_per_seq;
            for p in 0..self.pages_per_seq {
                h_block_table[i * self.pages_per_seq + p] = (base_page + p) as i32;
            }
            h_cu_q.push((i + 1) as i32);
            h_t2r.push(i as i32);
        }

        let (active_cur_h_ptr, active_cur_h_mut, active_tok_ptr, active_pos_ptr, active_kv_slots_ptr, active_kv_lens_ptr) =
            if can_sync_compact {
                let d_row_offs = refs.arena.alloc_typed::<i32>(batch)?;
                let d_acc_lens = refs.arena.alloc_typed::<i32>(batch)?;
                let d_start_pos = refs.arena.alloc_typed::<i32>(batch)?;
                let mut h_row_offs = Vec::with_capacity(batch);
                let mut h_acc_lens = Vec::with_capacity(batch);
                let mut h_slots_i32 = Vec::with_capacity(batch);
                let mut h_start_pos = Vec::with_capacity(batch);
                let mut h_bonus_i32 = Vec::with_capacity(batch);
                let mut h_slot_lens = vec![0i32; self.max_seq_slots];
                let mut h_slot_rings = vec![0i32; self.max_seq_slots];
                for i in 0..batch {
                    let s = norm_slots[i];
                    let r0 = row_offsets.get(i).copied().unwrap_or(i);
                    let cnt = committed_counts.get(i).copied().unwrap_or(1).max(1);
                    let acc = cnt.saturating_sub(1);
                    h_row_offs.push(r0 as i32);
                    h_acc_lens.push(acc as i32);
                    h_slots_i32.push(s as i32);
                    h_start_pos.push((next_positions[i] - (acc as u32) - 1) as i32);
                    h_bonus_i32.push(bonus_tokens[i] as i32);
                    h_slot_lens[s] = base_lens[i] as i32;
                    h_slot_rings[s] = base_rings[i] as i32;
                }
                unsafe {
                    refs.runtime.memcpy_h2d_async(
                        d_block_table.as_mut_ptr(),
                        bytemuck::cast_slice(&h_block_table),
                        refs.stream,
                    )?;
                    refs.runtime.memcpy_h2d_async(
                        d_cu_q.as_mut_ptr(),
                        bytemuck::cast_slice(&h_cu_q),
                        refs.stream,
                    )?;
                    refs.runtime.memcpy_h2d_async(
                        d_t2r.as_mut_ptr(),
                        bytemuck::cast_slice(&h_t2r),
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
                        bytemuck::cast_slice(&h_bonus_i32),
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
                        d_target_hidden,
                        std::ptr::null(),
                        d_row_offs.as_ptr() as *const i32,
                        d_acc_lens.as_ptr() as *const i32,
                        self.supergraph.d_seq_slots.as_ptr() as *const i32,
                        d_start_pos.as_ptr() as *const i32,
                        self.supergraph.d_slot_kv_lens.raw_mut_ptr() as *mut i32,
                        self.supergraph.d_slot_ring_pos.raw_mut_ptr() as *mut i32,
                        self.supergraph.d_cur_hidden.raw_mut_ptr(),
                        std::ptr::null_mut(),
                        self.supergraph.d_cur_pos.raw_mut_ptr() as *mut i32,
                        self.supergraph.d_cur_kv_lens.raw_mut_ptr() as *mut i32,
                        self.supergraph.d_cur_ring_pos.raw_mut_ptr() as *mut i32,
                        self.supergraph.d_cur_kv_slots.raw_mut_ptr() as *mut i64,
                        batch as i32,
                        total_target_rows as i32,
                        self.max_seq_slots as i32,
                        win as i32,
                        h as i32,
                        -1,
                        refs.stream.raw(),
                    )?;
                }
                (
                    self.supergraph.d_cur_hidden.as_ptr(),
                    self.supergraph.d_cur_hidden.raw_mut_ptr(),
                    self.supergraph.d_cur_toks.as_ptr() as *const i32,
                    self.supergraph.d_cur_pos.as_ptr() as *const i32,
                    self.supergraph.d_cur_kv_slots.as_ptr() as *const i64,
                    self.supergraph.d_cur_kv_lens.as_ptr() as *const i32,
                )
            } else {
                unsafe {
                    for i in 0..batch {
                        let r0 = row_offsets.get(i).copied().unwrap_or(i);
                        let cnt = committed_counts.get(i).copied().unwrap_or(1).max(1);
                        let last_row = r0 + cnt - 1;
                        let src = (d_target_hidden as *const u8).add(last_row * row_bytes)
                            as *const c_void;
                        let dst =
                            (d_cur_h.as_mut_ptr() as *mut u8).add(i * row_bytes) as *mut c_void;
                        refs.runtime.memcpy_d2d_async(dst, src, row_bytes, refs.stream)?;
                    }
                    refs.runtime.memcpy_h2d_async(
                        d_block_table.as_mut_ptr(),
                        bytemuck::cast_slice(&h_block_table),
                        refs.stream,
                    )?;
                    refs.runtime.memcpy_h2d_async(
                        d_cu_q.as_mut_ptr(),
                        bytemuck::cast_slice(&h_cu_q),
                        refs.stream,
                    )?;
                    refs.runtime.memcpy_h2d_async(
                        d_t2r.as_mut_ptr(),
                        bytemuck::cast_slice(&h_t2r),
                        refs.stream,
                    )?;
                }
                (
                    d_cur_h.as_ptr(),
                    d_cur_h.as_mut_ptr(),
                    d_tok_ids.as_ptr() as *const i32,
                    d_pos_ids.as_ptr() as *const i32,
                    d_kv_slots.as_ptr() as *const i64,
                    d_seq_lens_kv.as_ptr() as *const i32,
                )
            };

        let mut cur_tokens: Vec<u32> = bonus_tokens.to_vec();
        let mut cur_positions: Vec<u32> = next_positions.to_vec();
        let mut all_drafts: Vec<Vec<u32>> = vec![Vec::with_capacity(k_steps); batch];
        let mut h_ids = vec![0i32; batch];
        let mut h_vals = vec![0.0f32; batch];
        let shared_lm = match (&self.shared_lm_head, refs.lm_head_int8.as_ref()) {
            (SharedTargetLmHead::Fp16, Some(sh)) => SharedTargetLmHead::Int8(sh.clone()),
            _ => self.shared_lm_head.clone(),
        };

        for step in 0..k_steps {
            let mut max_kv_len = 1usize;
            for i in 0..batch {
                let cur_kv = (base_lens[i] + step + 1).min(win);
                max_kv_len = max_kv_len.max(cur_kv);
            }

            let step_tok_ptr: *const i32;
            let step_pos_ptr: *const i32;
            let step_kv_slots_ptr: *const i64;
            let step_kv_lens_ptr: *const i32;
            if use_in_graph_advance || (can_sync_compact && step == 0) {
                step_tok_ptr = active_tok_ptr;
                step_pos_ptr = active_pos_ptr;
                step_kv_slots_ptr = active_kv_slots_ptr;
                step_kv_lens_ptr = active_kv_lens_ptr;
            } else {
                let h_tok_i32: Vec<i32> = cur_tokens.iter().map(|&t| t as i32).collect();
                let h_pos_i32: Vec<i32> = cur_positions.iter().map(|&p| p as i32).collect();
                let mut h_slots = Vec::with_capacity(batch);
                let mut h_kv_lens = Vec::with_capacity(batch);
                for i in 0..batch {
                    let s = norm_slots[i];
                    let base_page = s * self.pages_per_seq;
                    let ring_pos = (base_rings[i] + step) % win;
                    let page_id = base_page + (ring_pos / Q38_MTP_PAGE_SIZE);
                    let page_off = ring_pos % Q38_MTP_PAGE_SIZE;
                    h_slots.push((page_id * Q38_MTP_PAGE_SIZE + page_off) as i64);
                    let cur_kv = (base_lens[i] + step + 1).min(win);
                    h_kv_lens.push(cur_kv as i32);
                }
                unsafe {
                    refs.runtime.memcpy_h2d_async(
                        d_tok_ids.as_mut_ptr(),
                        bytemuck::cast_slice(&h_tok_i32),
                        refs.stream,
                    )?;
                    refs.runtime.memcpy_h2d_async(
                        d_pos_ids.as_mut_ptr(),
                        bytemuck::cast_slice(&h_pos_i32),
                        refs.stream,
                    )?;
                    refs.runtime.memcpy_h2d_async(
                        d_kv_slots.as_mut_ptr(),
                        bytemuck::cast_slice(&h_slots),
                        refs.stream,
                    )?;
                    refs.runtime.memcpy_h2d_async(
                        d_seq_lens_kv.as_mut_ptr(),
                        bytemuck::cast_slice(&h_kv_lens),
                        refs.stream,
                    )?;
                }
                step_tok_ptr = d_tok_ids.as_ptr() as *const i32;
                step_pos_ptr = d_pos_ids.as_ptr() as *const i32;
                step_kv_slots_ptr = d_kv_slots.as_ptr() as *const i64;
                step_kv_lens_ptr = d_seq_lens_kv.as_ptr() as *const i32;
            }

            unsafe {
                tp_embed_tokens_fp16(refs, step_tok_ptr, d_emb.as_mut_ptr(), batch, h)?;
                refs.aot.rmsnorm_fp16(
                    d_emb.as_ptr(),
                    self.pre_fc_norm_embedding.as_ptr(),
                    d_emb_norm.as_mut_ptr(),
                    batch as i64,
                    h as i32,
                    self.rms_norm_eps,
                    1,
                    refs.stream.raw(),
                )?;
                refs.aot.rmsnorm_fp16(
                    active_cur_h_ptr,
                    self.pre_fc_norm_hidden.as_ptr(),
                    d_h_norm.as_mut_ptr(),
                    batch as i64,
                    h as i32,
                    self.rms_norm_eps,
                    1,
                    refs.stream.raw(),
                )?;

                // Single transformer layer (`mtp.layers.0`):
                //   Concat -> `fc` -> `rmsnorm_fp16` into `d_norm`
                //   Split  -> `fc_embedding` + `fc_hidden` -> fused `fused_add_rmsnorm_fp16`
                //             (`d_mtp_h += d_reduced`, `d_reduced = rmsnorm(d_mtp_h)`),
                //             eliminating the wasted duplicate `rmsnorm_fp16`!
                let d_norm_in: *const c_void = match &self.fc {
                    Q38MtpFcWeights::Concat { fc } => {
                        for i in 0..batch {
                            let dst_row = (d_cat.as_mut_ptr() as *mut u8).add(i * 2 * row_bytes);
                            let src_e = (d_emb_norm.as_ptr() as *const u8).add(i * row_bytes)
                                as *const c_void;
                            let src_h = (d_h_norm.as_ptr() as *const u8).add(i * row_bytes)
                                as *const c_void;
                            refs.runtime.memcpy_d2d_async(
                                dst_row as *mut c_void,
                                src_e,
                                row_bytes,
                                refs.stream,
                            )?;
                            refs.runtime.memcpy_d2d_async(
                                dst_row.add(row_bytes) as *mut c_void,
                                src_h,
                                row_bytes,
                                refs.stream,
                            )?;
                        }
                        spec_dispatch_dense_linear(
                            refs.aot,
                            refs.cublas,
                            refs.stream,
                            refs.arena,
                            self.num_sms,
                            self.decode_w8a8,
                            locks,
                            batch,
                            h,
                            2 * h,
                            d_cat.as_ptr(),
                            fc,
                            d_mtp_h.as_mut_ptr(),
                        )?;
                        refs.aot.rmsnorm_fp16(
                            d_mtp_h.as_ptr(),
                            self.input_layernorm.as_ptr(),
                            d_norm.as_mut_ptr(),
                            batch as i64,
                            h as i32,
                            self.rms_norm_eps,
                            1,
                            refs.stream.raw(),
                        )?;
                        d_norm.as_ptr()
                    }
                    Q38MtpFcWeights::Split {
                        fc_embedding,
                        fc_hidden,
                    } => {
                        spec_dispatch_dense_linear(
                            refs.aot,
                            refs.cublas,
                            refs.stream,
                            refs.arena,
                            self.num_sms,
                            self.decode_w8a8,
                            locks,
                            batch,
                            h,
                            h,
                            d_emb_norm.as_ptr(),
                            fc_embedding,
                            d_mtp_h.as_mut_ptr(),
                        )?;
                        spec_dispatch_dense_linear(
                            refs.aot,
                            refs.cublas,
                            refs.stream,
                            refs.arena,
                            self.num_sms,
                            self.decode_w8a8,
                            locks,
                            batch,
                            h,
                            h,
                            d_h_norm.as_ptr(),
                            fc_hidden,
                            d_reduced.as_mut_ptr(),
                        )?;
                        refs.aot.fused_add_rmsnorm_fp16(
                            d_reduced.as_mut_ptr(),
                            d_mtp_h.as_mut_ptr(),
                            self.input_layernorm.as_ptr(),
                            batch as i64,
                            h as i32,
                            self.rms_norm_eps,
                            1,
                            refs.stream.raw(),
                        )?;
                        d_reduced.as_ptr()
                    }
                };
                spec_dispatch_dense_linear(
                    refs.aot,
                    refs.cublas,
                    refs.stream,
                    refs.arena,
                    self.num_sms,
                    self.decode_w8a8,
                    locks,
                    batch,
                    q_proj_rows,
                    h,
                    d_norm_in,
                    &self.q_proj,
                    d_q_raw.as_mut_ptr(),
                )?;
                spec_dispatch_dense_linear(
                    refs.aot,
                    refs.cublas,
                    refs.stream,
                    refs.arena,
                    self.num_sms,
                    self.decode_w8a8,
                    locks,
                    batch,
                    kv_dim,
                    h,
                    d_norm_in,
                    &self.k_proj,
                    d_k.as_mut_ptr(),
                )?;
                spec_dispatch_dense_linear(
                    refs.aot,
                    refs.cublas,
                    refs.stream,
                    refs.arena,
                    self.num_sms,
                    self.decode_w8a8,
                    locks,
                    batch,
                    kv_dim,
                    h,
                    d_norm_in,
                    &self.v_proj,
                    d_v.as_mut_ptr(),
                )?;

                let d_q_active_mut = if self.is_gated_q {
                    refs.aot.qsa_split_qgate_fp16(
                        d_q_raw.as_ptr(),
                        d_q.as_mut_ptr(),
                        d_gate.as_mut_ptr(),
                        batch as i64,
                        q_h as i32,
                        hd as i32,
                        refs.stream.raw(),
                    )?;
                    d_q.as_mut_ptr()
                } else {
                    d_q_raw.as_mut_ptr()
                };

                if let Some(ref qn) = self.q_norm {
                    refs.aot.qk_rmsnorm_fp16(
                        d_q_active_mut,
                        qn.as_ptr(),
                        batch as i64,
                        q_h as i32,
                        hd as i32,
                        self.rms_norm_eps,
                        1,
                        refs.stream.raw(),
                    )?;
                }
                if let Some(ref kn) = self.k_norm {
                    refs.aot.qk_rmsnorm_fp16(
                        d_k.as_mut_ptr(),
                        kn.as_ptr(),
                        batch as i64,
                        kv_h as i32,
                        hd as i32,
                        self.rms_norm_eps,
                        1,
                        refs.stream.raw(),
                    )?;
                }
                refs.aot.qsa_neox_partial_rope_fp16(
                    d_q_active_mut,
                    d_k.as_mut_ptr(),
                    step_pos_ptr,
                    batch as i64,
                    q_h as i32,
                    kv_h as i32,
                    hd as i32,
                    self.rotary_dim,
                    self.rope_theta,
                    refs.stream.raw(),
                )?;
                refs.aot.qsa_kv_quant_store(
                    d_k.as_ptr(),
                    d_v.as_ptr(),
                    step_kv_slots_ptr,
                    self.k_cache.raw_mut_ptr(),
                    self.v_cache.raw_mut_ptr(),
                    batch as i32,
                    kv_h as i32,
                    hd as i32,
                    Q38_MTP_PAGE_SIZE as i32,
                    Sm75QsaKvFormat::Fp16 as i32,
                    1.0,
                    1.0,
                    refs.stream.raw(),
                )?;

                if self.is_gated_q && hd == 256 && (q_h / kv_h) <= 8 {
                    let idx_mark = refs.arena.checkpoint();
                    let sel_w = max_kv_len as i32;
                    let d_idx = refs.arena.alloc_typed::<i32>(batch * (max_kv_len + 1))?;
                    refs.aot.qsa_persistent_topk(
                        d_q_active_mut as *const f32,
                        step_kv_lens_ptr,
                        d_idx.as_mut_ptr() as *mut i32,
                        batch as i32,
                        sel_w,
                        sel_w,
                        refs.stream.raw(),
                    )?;
                    let stride_kv_head = hd as i64;
                    let stride_kv_page = (kv_h as i64) * stride_kv_head;
                    let stride_kv_block = (Q38_MTP_PAGE_SIZE as i64) * stride_kv_page;
                    let qsa_args = sm75_aot_sys::Sm75QsaPagedArgs {
                        q: d_q_active_mut as *const c_void,
                        k_cache: self.k_cache.as_ptr(),
                        v_cache: self.v_cache.as_ptr(),
                        indices: d_idx.as_ptr() as *const i32,
                        block_table: d_block_table.as_ptr() as *const i32,
                        token_to_req: d_t2r.as_ptr() as *const i32,
                        partial_output: std::ptr::null_mut(),
                        partial_lse: std::ptr::null_mut(),
                        output: d_attn_out.as_mut_ptr(),
                        output_gate: d_gate.as_ptr(),
                        lut: std::ptr::null(),
                        softmax_scale: 1.0f32 / (hd as f32).sqrt(),
                        output_scale: 1.0,
                        stride_q_row: q_dim as i64,
                        stride_q_head: hd as i64,
                        stride_k_block: stride_kv_block,
                        stride_k_page: stride_kv_page,
                        stride_k_head: stride_kv_head,
                        stride_v_block: stride_kv_block,
                        stride_v_page: stride_kv_page,
                        stride_v_head: stride_kv_head,
                        stride_indices_row: (max_kv_len + 1) as i64,
                        stride_table_req: self.pages_per_seq as i64,
                        stride_out_row: q_dim as i64,
                        stride_out_head: hd as i64,
                        stride_gate_row: q_dim as i64,
                        stride_gate_head: hd as i64,
                        rows: batch as i32,
                        num_blocks: (self.max_seq_slots * self.pages_per_seq) as i32,
                        num_requests: batch as i32,
                        sel_width: sel_w,
                        page_size: Q38_MTP_PAGE_SIZE as i32,
                        table_width: self.pages_per_seq as i32,
                        kv_heads: kv_h as i32,
                        heads: q_h as i32,
                        num_splits: 1,
                        kv_format: Sm75QsaKvFormat::Fp16 as i32,
                        return_lse: 0,
                    };
                    refs.aot.qsa_paged_wmma(&qsa_args, refs.stream.raw())?;
                    refs.arena.restore(idx_mark);
                } else {
                    let fa_args = Sm75FlashAttnArgs {
                        q: d_q_active_mut as *const c_void,
                        k: self.k_cache.as_ptr(),
                        v: self.v_cache.as_ptr(),
                        cu_seqlens_q: d_cu_q.as_ptr() as *const i32,
                        cu_seqlens_kv: std::ptr::null(),
                        block_table: d_block_table.as_ptr() as *const i32,
                        seq_lens_kv: step_kv_lens_ptr,
                        kv_lut: std::ptr::null(),
                        output: d_attn_out.as_mut_ptr(),
                        lse: std::ptr::null_mut(),
                        workspace: d_fa_ws.as_mut_ptr(),
                        workspace_bytes: d_fa_ws.len(),
                        batch_size: batch as i32,
                        num_qo_tokens: batch as i32,
                        num_kv_tokens: batch as i32,
                        num_qo_heads: q_h as i32,
                        num_kv_heads: kv_h as i32,
                        head_dim: hd as i32,
                        page_size: Q38_MTP_PAGE_SIZE as i32,
                        max_blocks_per_seq: self.pages_per_seq as i32,
                        window_left: 0,
                        kv_dtype: Sm75QsaKvFormat::Fp16 as i32,
                        mode: Sm75FlashAttnMode::CausalPaged as i32,
                        softmax_scale: 1.0f32 / (hd as f32).sqrt(),
                    };
                    refs.aot.flash_attn_forward(&fa_args, refs.stream.raw())?;
                }

                spec_dispatch_dense_linear(
                    refs.aot,
                    refs.cublas,
                    refs.stream,
                    refs.arena,
                    self.num_sms,
                    self.decode_w8a8,
                    locks,
                    batch,
                    h,
                    q_dim,
                    d_attn_out.as_ptr(),
                    &self.o_proj,
                    d_local_out.as_mut_ptr(),
                )?;
                p2p_allreduce_fp16_with_peer_scratch(
                    refs,
                    d_local_out.as_ptr(),
                    d_reduced.as_mut_ptr(),
                    self.supergraph.d_peer_gather.raw_mut_ptr(),
                    self.supergraph.peer_gather_cap_elems,
                    batch,
                    h,
                )?;
                refs.aot.fused_add_rmsnorm_fp16(
                    d_reduced.as_mut_ptr(),
                    d_mtp_h.as_mut_ptr(),
                    self.post_attention_layernorm.as_ptr(),
                    batch as i64,
                    h as i32,
                    self.rms_norm_eps,
                    1,
                    refs.stream.raw(),
                )?;

                spec_dispatch_dense_linear(
                    refs.aot,
                    refs.cublas,
                    refs.stream,
                    refs.arena,
                    self.num_sms,
                    self.decode_w8a8,
                    locks,
                    batch,
                    2 * inter,
                    h,
                    d_reduced.as_ptr(),
                    &self.gate_up_proj,
                    d_gu.as_mut_ptr(),
                )?;
                refs.aot.silu_and_mul_fp16(
                    d_gu.as_ptr(),
                    d_act.as_mut_ptr(),
                    batch as i64,
                    inter as i32,
                    refs.stream.raw(),
                )?;
                spec_dispatch_dense_linear(
                    refs.aot,
                    refs.cublas,
                    refs.stream,
                    refs.arena,
                    self.num_sms,
                    self.decode_w8a8,
                    locks,
                    batch,
                    h,
                    inter,
                    d_act.as_ptr(),
                    &self.down_proj,
                    d_local_out.as_mut_ptr(),
                )?;
                p2p_allreduce_fp16_with_peer_scratch(
                    refs,
                    d_local_out.as_ptr(),
                    d_reduced.as_mut_ptr(),
                    self.supergraph.d_peer_gather.raw_mut_ptr(),
                    self.supergraph.peer_gather_cap_elems,
                    batch,
                    h,
                )?;
                refs.aot.fused_add_rmsnorm_fp16(
                    d_reduced.as_mut_ptr(),
                    d_mtp_h.as_mut_ptr(),
                    self.final_norm.as_ptr(),
                    batch as i64,
                    h as i32,
                    self.rms_norm_eps,
                    1,
                    refs.stream.raw(),
                )?;

                // Project draft head via §11s NVFP4 hot-vocab kernel (if attached & supported)
                // or shared target `lm_head` + `argmax_with_val_fp16`.
                if let (true, Some(ref hv)) = (use_hot_vocab, self.hot_vocab_head.as_ref()) {
                    let hv_mark = refs.arena.checkpoint();
                    let grid_x = hv.hot_vocab_size.div_ceil(32);
                    let n_stage1 = batch * grid_x;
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
                        d_reduced.as_ptr(),
                        hv.w_hot_nvfp4.as_ptr(),
                        hv.w_hot_scale.as_ptr(),
                        s2_ptr,
                        id_map_ptr,
                        std::ptr::null_mut(),
                        d_out_ids.as_mut_ptr() as *mut i32,
                        d_out_vals.as_mut_ptr() as *mut f32,
                        d_hv_ws.as_mut_ptr(),
                        d_hv_ws.len(),
                        batch as i32,
                        hv.hot_vocab_size as i32,
                        h as i32,
                        refs.vocab_start as i32,
                        i32::from(hv.w_is_vec4),
                        refs.stream.raw(),
                    )?;
                    refs.arena.restore(hv_mark);
                } else {
                    project_shared_lm_head(
                        refs,
                        &shared_lm,
                        self.num_sms,
                        locks,
                        d_reduced.as_ptr(),
                        batch,
                        h,
                        d_logits.as_mut_ptr(),
                    )?;
                    refs.aot.argmax_with_val_fp16(
                        d_logits.as_ptr(),
                        d_out_ids.as_mut_ptr() as *mut i32,
                        d_out_vals.as_mut_ptr() as *mut f32,
                        batch as i32,
                        vocab_local as i32,
                        refs.vocab_start as i32,
                        refs.stream.raw(),
                    )?;
                }

                if zero_sync_all_steps {
                    // TP=1 or TP=2..8 (`B=1..4`) zero-sync device-chained §11s advance:
                    // reduces per-rank top-1 via in-graph UVA P2P (`p2p_top1_reduce_fp16` on TP>1),
                    // writes `draft_tokens_out`, advances `cur_toks`/`cur_pos`/`cur_kv_lens`/
                    // `cur_ring_pos`/`cur_kv_slots`, and copies `d_mtp_h -> d_cur_hidden` on GPU
                    // with ZERO mid-loop host sync!
                    let step_winner_ptr = if can_p2p_top1 {
                        let p2p = refs.p2p_buffers.expect("can_p2p_top1 checked p2p_buffers");
                        refs.aot.p2p_top1_reduce_fp16(
                            d_out_ids.as_ptr() as *const i32,
                            d_out_vals.as_ptr() as *const f32,
                            self.supergraph.d_global_ids.raw_mut_ptr() as *mut i32,
                            std::ptr::null_mut(),
                            p2p.peer_buf_ptrs.as_ptr() as *const u64,
                            p2p.peer_flag_ptrs.as_ptr() as *const u64,
                            p2p.local_staging.raw_mut_ptr(),
                            p2p.local_flags.raw_mut_ptr() as *mut u32,
                            p2p.epoch.raw_mut_ptr() as *mut u64,
                            batch as i32,
                            refs.world_size as i32,
                            refs.rank as i32,
                            refs.stream.raw(),
                        )?;
                        self.supergraph.d_global_ids.as_ptr() as *const i32
                    } else {
                        d_out_ids.as_ptr() as *const i32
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
                        d_mtp_h.as_ptr(),
                        active_cur_h_mut,
                        batch as i32,
                        k_steps as i32,
                        step as i32,
                        win as i32,
                        h as i32,
                        refs.stream.raw(),
                    )?;
                    continue;
                }

                if !use_in_graph_advance && step + 1 < k_steps {
                    // Feed un-normed post-layer hidden `d_mtp_h` into next MTP step!
                    refs.runtime.memcpy_d2d_async(
                        active_cur_h_mut,
                        d_mtp_h.as_ptr(),
                        batch * row_bytes,
                        refs.stream,
                    )?;
                }

                refs.runtime.memcpy_d2h_async(
                    bytemuck::cast_slice_mut(&mut h_ids),
                    d_out_ids.as_ptr(),
                    refs.stream,
                )?;
                refs.runtime.memcpy_d2h_async(
                    bytemuck::cast_slice_mut(&mut h_vals),
                    d_out_vals.as_ptr(),
                    refs.stream,
                )?;
            }
            refs.stream.synchronize()?;

            let local_u32: Vec<u32> = h_ids.iter().map(|&id| id.max(0) as u32).collect();
            let winners = refs
                .tp_sync
                .reduce_vocab_argmax_batch(refs.rank, &local_u32, &h_vals);
            for i in 0..batch {
                all_drafts[i].push(winners[i]);
                cur_tokens[i] = winners[i];
                cur_positions[i] = cur_positions[i].saturating_add(1);
            }
            if use_in_graph_advance {
                let winners_i32: Vec<i32> = winners.iter().map(|&t| t as i32).collect();
                unsafe {
                    refs.runtime.memcpy_h2d_async(
                        d_out_ids.as_mut_ptr(),
                        bytemuck::cast_slice(&winners_i32),
                        refs.stream,
                    )?;
                    refs.aot.mtp_advance_draft_step(
                        d_out_ids.as_ptr() as *const i32,
                        self.supergraph.d_draft_tokens_out.raw_mut_ptr() as *mut i32,
                        self.supergraph.d_cur_toks.raw_mut_ptr() as *mut i32,
                        self.supergraph.d_cur_pos.raw_mut_ptr() as *mut i32,
                        self.supergraph.d_cur_kv_lens.raw_mut_ptr() as *mut i32,
                        self.supergraph.d_cur_ring_pos.raw_mut_ptr() as *mut i32,
                        self.supergraph.d_cur_kv_slots.raw_mut_ptr() as *mut i64,
                        self.supergraph.d_seq_slots.as_ptr() as *const i32,
                        d_mtp_h.as_ptr(),
                        active_cur_h_mut,
                        batch as i32,
                        k_steps as i32,
                        step as i32,
                        win as i32,
                        h as i32,
                        refs.stream.raw(),
                    )?;
                }
            }
        }

        if zero_sync_all_steps {
            self.supergraph
                .record_shared_width(batch, k_steps + 1, h);
            if batch <= SPEC_DEVICE_CHAIN_MAX_BATCH {
                let chain_slots: Vec<u32> = norm_slots.iter().map(|&s| s as u32).collect();
                let _ = self.supergraph.device_chain.begin_device_draft(
                    batch,
                    k_steps,
                    &chain_slots,
                    self.supergraph.d_draft_tokens_out.as_ptr() as usize,
                    true,
                );
            }
            let n_draft_elems = batch * k_steps;
            let n_draft_bytes = n_draft_elems * 4;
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
            for i in 0..batch {
                for step in 0..k_steps {
                    all_drafts[i].push(draft_i32[i * k_steps + step].max(0) as u32);
                }
            }
        }

        // Record exact persistent KV cursor (step 0's committed anchor wrote 1 entry at `base_rings[i]`;
        // steps `1..k_steps-1` remain speculative until next verify syncs accepted suffix).
        for i in 0..batch {
            let s = norm_slots[i];
            self.seq_last_base_len[s] = base_lens[i];
            self.seq_last_base_ring[s] = base_rings[i];
            self.seq_kv_lens[s] = (base_lens[i] + 1).min(win);
            self.seq_ring_pos[s] = (base_rings[i] + 1) % win;
            self.seq_has_pending_drafts[s] = true;
            self.seq_last_pos[s] = next_positions[i];
            self.seq_has_pending_seam[s] = false;
        }

        refs.arena.restore(mark);
        Ok(all_drafts)
    }
}

/// Unified real-weight GPU MTP3/MTP4 drafter loading native `mtp.layers.0.*` across BOTH

#[cfg(test)]
mod tests {
    use super::*;
    use crate::common::gemm::q38_nvfp4_use_stream_k;

    #[test]
    fn qwen38_nvfp4_use_stream_k_policy_disables_sk_for_large_n() {
        for &m in &[1usize, 8, 16, 31, 32, 64, 69] {
            for &n in &[5120usize, 8704, 17408, 31040, 62080, 248320] {
                assert_eq!(
                    q38_nvfp4_use_stream_k(m, n, true),
                    0,
                    "expected sk=0 for Qwen3.8 NVFP4 shape M={m}, N={n}"
                );
            }
        }
        // Only small-N single-M-tile shapes (`m <= 16 && n <= 512`) may use Stream-K.
        assert_eq!(q38_nvfp4_use_stream_k(1, 512, true), 1);
        assert_eq!(q38_nvfp4_use_stream_k(16, 256, true), 1);
        assert_eq!(q38_nvfp4_use_stream_k(16, 512, false), 0);
        assert_eq!(q38_nvfp4_use_stream_k(17, 512, true), 0);
        assert_eq!(q38_nvfp4_use_stream_k(31, 512, true), 0);
    }


    #[test]
    fn mtp_prefill_offset_successor_ring_advance_and_seam_math() {
        let win = 2048usize;
        // Chunk 0 of 10 tokens (0..10): 9 interior pairs (h_0,t_1)..(h_8,t_9), h_9 cached as seam.
        assert_eq!(compute_mtp_prefill_ring_advance(0, 0, 10, false, win), (0, 9, 9, 9));
        // Chunk 1 of 6 tokens (10..16) with active seam: 1 seam pair (h_9,t_10) + 5 interior = 6 pairs.
        assert_eq!(compute_mtp_prefill_ring_advance(9, 9, 6, true, win), (0, 6, 15, 15));
        // 1-token final chunk with active seam: 1 seam pair ingested.
        assert_eq!(compute_mtp_prefill_ring_advance(15, 15, 1, true, win), (0, 1, 16, 16));
        // Long prompt chunk exceeding ring window (`4097` tokens -> `4096` pairs): skip 2048 head pairs!
        assert_eq!(
            compute_mtp_prefill_ring_advance(0, 0, 4097, false, win),
            (2048, 2048, 2048, 0)
        );
        // Subsequent 5-token chunk wraps cleanly around ring_pos without pinning to `win - 1`.
        assert_eq!(
            compute_mtp_prefill_ring_advance(2048, 2046, 5, true, win),
            (0, 5, 2048, 3)
        );
    }

}
