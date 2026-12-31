//! `Qwen4ExpModel` (`Qwen4-35B-A3B` MoE + HyperConnection + Layer-2 PLE/Engram +
//! 30 GDN + 10 QSA Sparse Paged Attention + Watch Your Norms MoE).
//!
//! Supports both real Tesla T10 (SM75) GPU execution through `Sm75AotLibrary` + `CudaRuntime`
//! and deterministic `CudaBackend::MockCpu` execution for unit & integration testing.

use crate::context::{
    ensure_seq_history, fold_vision_signature, mock_layer_aux_hidden, mock_predict_next_token,
    splitmix64, validate_step_plan, LayerExecRecord, ModelExecutionContext, SeqRecurrentHistory,
    StepExecTrace,
};
use sm75_aot_sys::{
    Sm75DType, Sm75DirectDcpArgs, Sm75GdnForwardArgs, Sm75GdnPackQkArgs, Sm75HummingGemmArgs,
    Sm75HummingGemmKind, Sm75QsaMergeSplitkArgs, Sm75QsaPagedArgs, Sm75TopkSoftmaxArgs,
};
use sm75_core::{
    ForwardOutput, KvPoolKind, ModelArch, ModelForward, ModelGeometry, Pool3OpKind, Result, SeqId,
    Sm75Error, StepPlan,
};
use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::Arc;

use super::config::QWEN4_DFLASH2_TARGET_LAYERS;

/// Backward-compatible alias for [`Qwen4ExpModel`].
pub type Qwen4Model = Qwen4ExpModel;

/// `Qwen4-35B-A3B` model runner implementing `sm75_core::ModelForward`.
///
/// Architecture geometry:
/// - `hidden_size = 2048`, `num_hidden_layers = 40` (30 GDN + 10 QSA repeating 3+1)
/// - `num_experts = 256`, `k_train = 8`, `moe_intermediate_size = 512`, `shared_expert = 512`
/// - `hc_count = 4`, `hc_lowrank = 256` (Prefill-Only HC-SP aware!)
/// - `ple_layer_ids = [2]` backed by single-copy host-shared `Arc<PinnedEngramTable>`
/// - `vocab_size = 248_320`
pub struct Qwen4ExpModel {
    geometry: ModelGeometry,
    ctx: ModelExecutionContext,
    seq_history: HashMap<SeqId, SeqRecurrentHistory>,
    last_aux_hidden: HashMap<u32, Vec<[f32; 8]>>,
    last_trace: StepExecTrace,
    engram_staging_buf: Vec<u8>,
    pool3_mock_l1: HashMap<i32, (u64, u32)>,
    pool3_mock_l2: HashMap<u64, u32>,
}

impl std::fmt::Debug for Qwen4ExpModel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Qwen4ExpModel")
            .field("layers", &self.geometry.num_hidden_layers)
            .field("hidden_size", &self.geometry.hidden_size)
            .field("num_experts", &self.geometry.num_experts)
            .field("moe_top_k", &self.ctx.config.effective_moe_top_k())
            .field("watch_your_norms", &self.ctx.config.moe_norm_calibration)
            .field("rank", &self.ctx.rank)
            .finish()
    }
}

impl Qwen4ExpModel {
    pub fn new(ctx: ModelExecutionContext) -> Result<Self> {
        if ctx.config.arch != ModelArch::Qwen4Moe35BA3B {
            return Err(Sm75Error::InvalidConfig(format!(
                "Qwen4ExpModel requires ModelArch::Qwen4Moe35BA3B, got {:?}",
                ctx.config.arch
            )));
        }
        let geometry = ModelGeometry::qwen4_35b_a3b();
        Ok(Self {
            geometry,
            ctx,
            seq_history: HashMap::new(),
            last_aux_hidden: HashMap::new(),
            last_trace: StepExecTrace::default(),
            engram_staging_buf: Vec::new(),
            pool3_mock_l1: HashMap::new(),
            pool3_mock_l2: HashMap::new(),
        })
    }

    pub fn context(&self) -> &ModelExecutionContext {
        &self.ctx
    }

    pub fn context_mut(&mut self) -> &mut ModelExecutionContext {
        &mut self.ctx
    }

    /// Detailed execution trace of the most recent `forward_step`.
    pub fn last_trace(&self) -> &StepExecTrace {
        &self.last_trace
    }

    /// Extracted auxiliary hidden state vectors at DFlash2 target layers `[19, 23, 27, 31, 35]`.
    pub fn last_aux_hidden_states(&self) -> &HashMap<u32, Vec<[f32; 8]>> {
        &self.last_aux_hidden
    }

    /// Rewind tracked GDN/PLE recurrent history for rejected speculative tokens.
    pub fn rollback_sequences(&mut self, seq_ids: &[SeqId], rewind_steps: &[u32]) {
        for (&seq_id, &steps) in seq_ids.iter().zip(rewind_steps.iter()) {
            if let Some(hist) = self.seq_history.get_mut(&seq_id) {
                hist.rewind(steps);
            }
        }
    }

    /// Gather Layer-2 PLE/Engram embeddings from the single-copy host-shared `Arc<PinnedEngramTable>`
    /// into `self.engram_staging_buf`, returning a deterministic signature fold for MockCpu.
    fn gather_ple_engram_host(&mut self, all_tokens: &[u32]) -> Result<u64> {
        let Some(ref table) = self.ctx.engram_table else {
            // Even without a loaded host table (e.g., compact unit test), compute deterministic tag.
            let mut sig = 0x504C_4532_0000_0000u64;
            for &tok in all_tokens {
                sig ^= splitmix64((tok as u64).wrapping_add(0x454E_4752));
            }
            return Ok(sig);
        };

        let clamped: Vec<u32> = all_tokens
            .iter()
            .map(|&t| t % (table.num_rows().max(1) as u32))
            .collect();
        let req_bytes = clamped.len() * table.row_stride_bytes();
        if self.engram_staging_buf.len() < req_bytes {
            self.engram_staging_buf.resize(req_bytes, 0);
        }
        table.gather_rows_into(&clamped, &mut self.engram_staging_buf[..req_bytes])?;

        let mut sig = table.raw_addr() as u64;
        for &b in self.engram_staging_buf[..req_bytes].iter().take(128) {
            sig = sig.wrapping_mul(131).wrapping_add(b as u64);
        }
        Ok(splitmix64(sig))
    }

    /// Real SM75 GPU kernel dispatch for one Qwen4 transformer layer via `Sm75AotLibrary`.
    /// Only invoked when `self.ctx.can_dispatch_real_aot()` is `true`.
    #[allow(clippy::too_many_arguments)]
    fn dispatch_layer_gpu(
        &mut self,
        layer_idx: u32,
        plan: &StepPlan,
        num_tokens: i64,
        is_qsa: bool,
        is_ple_layer: bool,
        has_mrope_3d: bool,
        deepstack_layer: bool,
        hc_streams_ptr: *mut c_void,
        branch_buf_ptr: *mut c_void,
        residual_ptr: *mut c_void,
    ) -> Result<(bool, bool, bool)> {
        let aot = Arc::clone(self.ctx.aot.as_ref().ok_or_else(|| {
            Sm75Error::Internal("dispatch_layer_gpu called without Sm75AotLibrary".to_string())
        })?);
        let stream = self.ctx.stream.raw();
        let hidden = self.geometry.hidden_size as i32;
        let hc_count = self.geometry.hc_count as i32;
        let hc_lowrank = self.geometry.hc_lowrank as i32;
        let tp = self.ctx.config.topology.tp.max(1) as i32;
        let dcp = self.ctx.config.topology.dcp.max(1) as i32;
        let eps = self.geometry.rms_norm_eps;
        let layer_prefix = format!("model.layers.{layer_idx}");

        // 1. HyperConnection dynamic gates + pre-mix (Prefill-Only HC-SP sharded when !is_pure_decode && tp > 1).
        let hc_tokens = if !plan.is_pure_decode && tp > 1 {
            (num_tokens + tp as i64 - 1) / (tp as i64)
        } else {
            num_tokens
        };
        let gates_pre = self.ctx.arena.alloc_typed::<f32>((hc_tokens as usize) * (hc_count as usize))?;
        let gates_post = self.ctx.arena.alloc_typed::<f32>((hc_tokens as usize) * (hc_count as usize))?;
        let gates_res = self
            .ctx
            .arena
            .alloc_typed::<f32>((hc_tokens as usize) * (hc_count as usize) * (hc_count as usize))?;

        if let (Some(phi_pre), Some(phi_post), Some(phi_res)) = (
            self.ctx.weight_ptr(&format!("{layer_prefix}.hc.phi_pre")),
            self.ctx.weight_ptr(&format!("{layer_prefix}.hc.phi_post")),
            self.ctx.weight_ptr(&format!("{layer_prefix}.hc.phi_res")),
        ) {
            unsafe {
                aot.hc_dynamic_gates_fp16(
                    hc_streams_ptr as *const c_void,
                    phi_pre,
                    phi_post,
                    phi_res,
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null(),
                    1.0,
                    gates_pre.as_mut_ptr() as *mut f32,
                    gates_post.as_mut_ptr() as *mut f32,
                    gates_res.as_mut_ptr() as *mut f32,
                    hc_tokens,
                    hc_count,
                    hc_lowrank,
                    stream,
                )?;
                aot.hc_pre_mix_fp16(
                    hc_streams_ptr as *const c_void,
                    gates_pre.as_ptr() as *const f32,
                    gates_post.as_ptr() as *const f32,
                    branch_buf_ptr,
                    hc_tokens,
                    hidden,
                    hc_count,
                    stream,
                )?;
            }
        }

        // 2. Layer 2 PLE/Engram host lookup -> H2D -> gate_fuse + dilated_conv1d.
        if is_ple_layer {
            let engram_dev = self.ctx.arena.alloc(self.engram_staging_buf.len().max(256))?;
            if !self.engram_staging_buf.is_empty() {
                unsafe {
                    self.ctx.runtime.memcpy_h2d_async(
                        engram_dev.as_mut_ptr(),
                        &self.engram_staging_buf,
                        &self.ctx.stream,
                    )?;
                }
            }
            let ple_out = self.ctx.arena.alloc((num_tokens as usize) * (hidden as usize) * 2)?;
            if let (Some(w_k), Some(w_v), Some(rms_h), Some(rms_e)) = (
                self.ctx.weight_ptr(&format!("{layer_prefix}.ple.w_k.weight")),
                self.ctx.weight_ptr(&format!("{layer_prefix}.ple.w_v.weight")),
                self.ctx.weight_ptr(&format!("{layer_prefix}.ple.rms_h.weight")),
                self.ctx.weight_ptr(&format!("{layer_prefix}.ple.rms_e.weight")),
            ) {
                unsafe {
                    aot.ple_engram_gate_fuse_fp16(
                        branch_buf_ptr as *const c_void,
                        engram_dev.as_ptr(),
                        w_k,
                        w_v,
                        rms_h,
                        rms_e,
                        ple_out.as_mut_ptr(),
                        num_tokens,
                        hidden,
                        eps,
                        stream,
                    )?;
                }
            }
            if let Some(conv_w) = self
                .ctx
                .weight_ptr(&format!("{layer_prefix}.ple.conv1d.weight"))
            {
                let ple_state = self.ctx.kv_pools.ptr_for(KvPoolKind::AuxStateAndDraft);
                if !ple_state.is_null() {
                    unsafe {
                        aot.ple_dilated_conv1d_fp16(
                            ple_out.as_ptr(),
                            conv_w,
                            ple_state,
                            std::ptr::null(),
                            branch_buf_ptr,
                            num_tokens as i32,
                            self.geometry.ple_embed_dim as i32,
                            self.geometry.ple_conv_kernel_size as i32,
                            2,
                            i32::from(!plan.is_pure_decode),
                            std::ptr::null(),
                            stream,
                        )?;
                    }
                }
            }
        }

        // 3. Sequence Mixer: GDN (30/40) vs QSA Sparse Paged Attention (10/40).
        let mut ran_dcp = false;
        if is_qsa {
            let local_q_heads = (self.geometry.num_attention_heads as i32 / tp).max(1);
            let local_kv_heads = (self.geometry.num_key_value_heads as i32 / (tp / dcp).max(1)).max(1);
            let head_dim = self.geometry.head_dim as i32;
            let q_buf = self
                .ctx
                .arena
                .alloc((num_tokens as usize) * (local_q_heads as usize) * (head_dim as usize) * 2)?;
            let k_buf = self
                .ctx
                .arena
                .alloc((num_tokens as usize) * (local_kv_heads as usize) * (head_dim as usize) * 2)?;
            let v_buf = self
                .ctx
                .arena
                .alloc((num_tokens as usize) * (local_kv_heads as usize) * (head_dim as usize) * 2)?;

            if let (Some(q_norm), Some(k_norm)) = (
                self.ctx.weight_ptr(&format!("{layer_prefix}.self_attn.q_norm.weight")),
                self.ctx.weight_ptr(&format!("{layer_prefix}.self_attn.k_norm.weight")),
            ) {
                unsafe {
                    aot.qk_rmsnorm_fp16(
                        q_buf.as_mut_ptr(),
                        q_norm,
                        num_tokens,
                        local_q_heads,
                        head_dim,
                        eps,
                        1,
                        stream,
                    )?;
                    aot.qk_rmsnorm_fp16(
                        k_buf.as_mut_ptr(),
                        k_norm,
                        num_tokens,
                        local_kv_heads,
                        head_dim,
                        eps,
                        1,
                        stream,
                    )?;
                }
            }

            if let Some(cos_sin) = self.ctx.weight_ptr("model.rotary_emb.cos_sin_cache") {
                let pos_dev = self.ctx.arena.alloc_typed::<i32>((num_tokens as usize) * 3)?;
                let (sec_t, sec_h, sec_w) = if has_mrope_3d { (24, 20, 20) } else { (64, 0, 0) };
                unsafe {
                    aot.interleaved_mrope_3d_fp16(
                        q_buf.as_mut_ptr(),
                        k_buf.as_mut_ptr(),
                        pos_dev.as_ptr() as *const i32,
                        cos_sin as *const f32,
                        num_tokens,
                        local_q_heads,
                        local_kv_heads,
                        head_dim,
                        head_dim / 4,
                        sec_t,
                        sec_h,
                        sec_w,
                        stream,
                    )?;
                }
            }

            let kv_main = self.ctx.kv_pools.ptr_for(KvPoolKind::MainAttention);
            let kv_idx = self.ctx.kv_pools.ptr_for(KvPoolKind::QsaIndexer);
            if !kv_main.is_null() && !kv_idx.is_null() {
                let slot_dev = self.ctx.arena.alloc_typed::<i64>(num_tokens as usize)?;
                let scores_dev = self.ctx.arena.alloc_typed::<f32>(
                    (num_tokens as usize) * (self.geometry.qsa_top_k as usize).max(16),
                )?;
                let topk_indices = self.ctx.arena.alloc_typed::<i32>(
                    (num_tokens as usize) * ((self.geometry.qsa_top_k as usize) + 1),
                )?;
                let seq_lens_dev = self.ctx.arena.alloc_typed::<i32>(plan.sequences.len().max(1))?;
                let block_table_dev = self.ctx.arena.alloc_typed::<i32>(plan.sequences.len() * 64)?;
                let token_to_req_dev = self.ctx.arena.alloc_typed::<i32>(num_tokens as usize)?;

                unsafe {
                    aot.qsa_kv_quant_store(
                        k_buf.as_ptr(),
                        v_buf.as_ptr(),
                        slot_dev.as_ptr() as *const i64,
                        kv_main,
                        kv_main,
                        num_tokens as i32,
                        local_kv_heads,
                        head_dim,
                        16,
                        self.ctx.config.kv_dtype.aot_format_id(),
                        1.0,
                        1.0,
                        stream,
                    )?;
                    aot.qsa_mqa_indexer_fp16(
                        q_buf.as_ptr(),
                        kv_idx as *const c_void,
                        block_table_dev.as_ptr() as *const i32,
                        token_to_req_dev.as_ptr() as *const i32,
                        seq_lens_dev.as_ptr() as *const i32,
                        scores_dev.as_mut_ptr() as *mut f32,
                        num_tokens as i32,
                        self.geometry.qsa_indexer_heads as i32,
                        self.geometry.qsa_indexer_dim as i32,
                        16,
                        64,
                        self.geometry.qsa_top_k as i32,
                        1.0 / (self.geometry.qsa_indexer_dim as f32).sqrt(),
                        stream,
                    )?;
                    aot.qsa_persistent_topk(
                        scores_dev.as_ptr() as *const f32,
                        seq_lens_dev.as_ptr() as *const i32,
                        topk_indices.as_mut_ptr() as *mut i32,
                        num_tokens as i32,
                        self.geometry.qsa_top_k as i32,
                        self.geometry.qsa_top_k as i32,
                        stream,
                    )?;

                    let use_splitk = plan.is_pure_decode && dcp > 1;
                    let num_splits = if use_splitk { 2 } else { 1 };
                    let partial_out = self.ctx.arena.alloc_typed::<f32>(
                        (num_splits as usize) * (num_tokens as usize) * (local_q_heads as usize) * 256,
                    )?;
                    let partial_lse = self.ctx.arena.alloc_typed::<f32>(
                        (num_splits as usize) * (num_tokens as usize) * (local_q_heads as usize),
                    )?;

                    let qsa_args = Sm75QsaPagedArgs {
                        q: q_buf.as_ptr(),
                        k_cache: kv_main as *const c_void,
                        v_cache: kv_main as *const c_void,
                        indices: topk_indices.as_ptr() as *const i32,
                        block_table: block_table_dev.as_ptr() as *const i32,
                        token_to_req: token_to_req_dev.as_ptr() as *const i32,
                        partial_output: partial_out.as_mut_ptr(),
                        partial_lse: partial_lse.as_mut_ptr(),
                        output: branch_buf_ptr,
                        softmax_scale: 1.0 / (head_dim as f32).sqrt(),
                        output_scale: 1.0,
                        rows: num_tokens as i32,
                        num_requests: plan.sequences.len() as i32,
                        sel_width: self.geometry.qsa_top_k as i32,
                        page_size: 16,
                        table_width: 64,
                        kv_heads: local_kv_heads,
                        heads: local_q_heads,
                        num_splits,
                        kv_format: self.ctx.config.kv_dtype.aot_format_id(),
                        return_lse: i32::from(dcp > 1),
                        ..Default::default()
                    };
                    aot.qsa_paged_wmma(&qsa_args, stream)?;

                    if num_splits > 1 {
                        let merge_args = Sm75QsaMergeSplitkArgs {
                            partial_output: partial_out.as_ptr() as *const f32,
                            partial_lse: partial_lse.as_ptr() as *const f32,
                            output_gate: std::ptr::null(),
                            output: branch_buf_ptr,
                            out_lse: partial_lse.as_mut_ptr() as *mut f32,
                            rows: num_tokens as i32,
                            heads: local_q_heads,
                            num_splits,
                            return_lse: i32::from(dcp > 1),
                            ..Default::default()
                        };
                        aot.qsa_merge_splitk(&merge_args, stream)?;
                    }

                    if dcp > 1 {
                        let dcp_args = Sm75DirectDcpArgs {
                            partial_output: partial_out.as_ptr() as *const f32,
                            partial_lse: partial_lse.as_ptr(),
                            combined_output: branch_buf_ptr as *mut f32,
                            num_tokens,
                            max_num_tokens: num_tokens,
                            num_seqs: plan.sequences.len() as i64,
                            total_heads: local_q_heads as i64,
                            head_dim: head_dim as i64,
                            world_size: dcp,
                            rank: (self.ctx.rank as i32) % dcp,
                            lse_dtype: Sm75DType::F32 as i32,
                            is_lse_base_on_e: 0,
                            ..Default::default()
                        };
                        aot.dcp_direct_a2a_lse_reduce(&dcp_args, stream)?;
                        ran_dcp = true;
                    }
                }
            }
        } else {
            // GDN Layer (30/40): causal_conv1d -> fused_sigmoid_gating -> chunked (prefill) or pack_qk + forward (decode).
            let q_heads = (self.geometry.linear_num_key_heads as i32 / tp).max(1);
            let v_heads = (self.geometry.linear_num_value_heads as i32 / tp).max(1);
            let gdn_pool = self.ctx.kv_pools.ptr_for(KvPoolKind::GdnRecurrent);
            let conv_channels = (2 * q_heads + v_heads) * 128;
            let conv_out = self
                .ctx
                .arena
                .alloc((num_tokens as usize) * (conv_channels as usize) * 2)?;
            let gate_f32 = self
                .ctx
                .arena
                .alloc_typed::<f32>((num_tokens as usize) * (v_heads as usize))?;
            let beta_f32 = self
                .ctx
                .arena
                .alloc_typed::<f32>((num_tokens as usize) * (v_heads as usize))?;

            if let Some(conv_w) = self
                .ctx
                .weight_ptr(&format!("{layer_prefix}.linear_attn.conv1d.weight"))
            {
                if !gdn_pool.is_null() {
                    unsafe {
                        aot.gdn_causal_conv1d_fp16(
                            branch_buf_ptr as *const c_void,
                            conv_w,
                            std::ptr::null(),
                            gdn_pool,
                            std::ptr::null(),
                            conv_out.as_mut_ptr(),
                            num_tokens as i32,
                            conv_channels,
                            self.geometry.linear_conv_kernel_dim as i32,
                            1,
                            i32::from(!plan.is_pure_decode),
                            std::ptr::null(),
                            stream,
                        )?;
                    }
                }
            }

            if let (Some(a_log), Some(dt_bias)) = (
                self.ctx.weight_ptr(&format!("{layer_prefix}.linear_attn.A_log")),
                self.ctx.weight_ptr(&format!("{layer_prefix}.linear_attn.dt_bias")),
            ) {
                unsafe {
                    aot.gdn_fused_sigmoid_gating(
                        branch_buf_ptr as *const c_void,
                        branch_buf_ptr as *const c_void,
                        a_log as *const f32,
                        dt_bias as *const f32,
                        gate_f32.as_mut_ptr() as *mut f32,
                        beta_f32.as_mut_ptr() as *mut f32,
                        num_tokens,
                        v_heads,
                        stream,
                    )?;
                }
            }

            if !gdn_pool.is_null() {
                if plan.is_pure_decode {
                    let q_packed = self
                        .ctx
                        .arena
                        .alloc((num_tokens as usize) * (q_heads as usize) * 128 * 2)?;
                    let k_packed = self
                        .ctx
                        .arena
                        .alloc((num_tokens as usize) * (q_heads as usize) * 128 * 2)?;
                    let pack_args = Sm75GdnPackQkArgs {
                        q_in: conv_out.as_ptr(),
                        k_in: conv_out.as_ptr(),
                        q_packed: q_packed.as_mut_ptr(),
                        k_packed: k_packed.as_mut_ptr(),
                        total_rows: num_tokens,
                        q_heads,
                    };
                    let fwd_args = Sm75GdnForwardArgs {
                        q: q_packed.as_ptr(),
                        k: k_packed.as_ptr(),
                        v: conv_out.as_ptr(),
                        gate: gate_f32.as_ptr() as *const f32,
                        beta: beta_f32.as_ptr() as *const f32,
                        initial_state: gdn_pool as *const f32,
                        output: branch_buf_ptr,
                        final_state: gdn_pool as *mut f32,
                        input_batch: plan.sequences.len() as i32,
                        batch: plan.sequences.len() as i32,
                        tokens: (num_tokens as i32 / plan.sequences.len().max(1) as i32).max(1),
                        q_heads,
                        v_heads,
                        warps_per_block: 2,
                        packed_qk: 1,
                        scale: 1.0 / (128.0f32).sqrt(),
                        ..Default::default()
                    };
                    unsafe {
                        aot.gdn_pack_qk_fp16(&pack_args, stream)?;
                        aot.gdn_forward_fp16(&fwd_args, stream)?;
                    }
                } else {
                    let nt_total = ((num_tokens as i32) + 63) / 64;
                    let w_buf = self
                        .ctx
                        .arena
                        .alloc((num_tokens as usize) * (v_heads as usize) * 128 * 2)?;
                    let u_buf = self
                        .ctx
                        .arena
                        .alloc((num_tokens as usize) * (v_heads as usize) * 128 * 2)?;
                    let h_buf = self
                        .ctx
                        .arena
                        .alloc((nt_total.max(1) as usize) * (v_heads as usize) * 128 * 128 * 2)?;
                    let v_new_buf = self
                        .ctx
                        .arena
                        .alloc((num_tokens as usize) * (v_heads as usize) * 128 * 2)?;
                    unsafe {
                        aot.gdn_wu_fp16(
                            conv_out.as_ptr(),
                            conv_out.as_ptr(),
                            beta_f32.as_ptr(),
                            gate_f32.as_ptr(),
                            w_buf.as_mut_ptr(),
                            u_buf.as_mut_ptr(),
                            std::ptr::null(),
                            std::ptr::null(),
                            nt_total.max(1),
                            num_tokens as i32,
                            v_heads,
                            q_heads,
                            stream,
                        )?;
                        aot.gdn_h_fp16(
                            conv_out.as_ptr(),
                            w_buf.as_ptr(),
                            u_buf.as_ptr(),
                            gate_f32.as_ptr(),
                            gdn_pool as *const c_void,
                            h_buf.as_mut_ptr(),
                            v_new_buf.as_mut_ptr(),
                            gdn_pool,
                            std::ptr::null(),
                            std::ptr::null(),
                            std::ptr::null_mut(),
                            std::ptr::null(),
                            0,
                            plan.sequences.len() as i32,
                            num_tokens as i32,
                            v_heads,
                            q_heads,
                            128,
                            stream,
                        )?;
                        aot.gdn_o_fp16(
                            conv_out.as_ptr(),
                            conv_out.as_ptr(),
                            v_new_buf.as_ptr(),
                            h_buf.as_ptr(),
                            gate_f32.as_ptr(),
                            branch_buf_ptr,
                            std::ptr::null(),
                            std::ptr::null(),
                            1.0 / (128.0f32).sqrt(),
                            nt_total.max(1),
                            num_tokens as i32,
                            v_heads,
                            q_heads,
                            128,
                            stream,
                        )?;
                    }
                }
            }
        }

        // 4. Optional DeepStack visual residual injection.
        if deepstack_layer {
            let vis_idx = self.ctx.arena.alloc_typed::<i32>(1)?;
            unsafe {
                aot.vit_deepstack_inject_fp16(
                    branch_buf_ptr,
                    branch_buf_ptr as *const c_void,
                    vis_idx.as_ptr() as *const i32,
                    1,
                    hidden,
                    stream,
                )?;
            }
        }

        // 5. MoE layer: Watch Your Norms `topk_softmax_token_alpha` + Humming w13 + silu_and_mul + Humming w2 + Shared Expert.
        let top_k = self.ctx.config.effective_moe_top_k() as i32;
        let alpha_max = if self.ctx.config.moe_norm_calibration {
            self.ctx.config.moe_alpha_max
        } else {
            0.0
        };
        let topk_weights = self
            .ctx
            .arena
            .alloc_typed::<f32>((num_tokens as usize) * (top_k as usize))?;
        let topk_ids = self
            .ctx
            .arena
            .alloc_typed::<i32>((num_tokens as usize) * (top_k as usize))?;
        if let Some(gate_w) = self.ctx.weight_ptr(&format!("{layer_prefix}.mlp.gate.weight")) {
            let router_args = Sm75TopkSoftmaxArgs {
                gating_output: gate_w,
                topk_weights: topk_weights.as_mut_ptr() as *mut f32,
                topk_ids: topk_ids.as_mut_ptr(),
                num_tokens,
                num_experts: self.geometry.num_experts as i32,
                top_k,
                k_train: self.geometry.k_train as i32,
                gate_dtype: Sm75DType::F16 as i32,
                id_dtype: Sm75DType::I32 as i32,
                alpha_max,
            };
            unsafe {
                aot.topk_softmax_token_alpha(&router_args, stream)?;
            }
        }

        let moe_inter = self.geometry.moe_intermediate_size;
        let gate_up_buf = self.ctx.arena.alloc(
            (num_tokens as usize) * (top_k as usize) * (moe_inter as usize) * 2 * 2,
        )?;
        let act_buf = self
            .ctx
            .arena
            .alloc((num_tokens as usize) * (top_k as usize) * (moe_inter as usize) * 2)?;
        if let (Some(w13), Some(w2)) = (
            self.ctx.weight_ptr(&format!("{layer_prefix}.mlp.experts.w13")),
            self.ctx.weight_ptr(&format!("{layer_prefix}.mlp.experts.w2")),
        ) {
            let w13_args = Sm75HummingGemmArgs {
                a: branch_buf_ptr as *const c_void,
                b: w13,
                c: gate_up_buf.as_mut_ptr(),
                shape_m: num_tokens as u32,
                shape_n: moe_inter * 2,
                shape_k: self.geometry.hidden_size,
                num_experts: self.geometry.num_experts / self.ctx.config.topology.ep.max(1),
                top_k: top_k as u32,
                gemm_kind: Sm75HummingGemmKind::MoeIndexed as i32,
                weight_dtype: self.ctx.humming_weight_dtype() as i32,
                use_routed_scale: 0,
                use_stream_k: 0,
                ..Default::default()
            };
            let w2_args = Sm75HummingGemmArgs {
                a: act_buf.as_ptr(),
                b: w2,
                c: branch_buf_ptr,
                routed_scale: topk_weights.as_ptr(),
                shape_m: num_tokens as u32,
                shape_n: self.geometry.hidden_size,
                shape_k: moe_inter,
                num_experts: self.geometry.num_experts / self.ctx.config.topology.ep.max(1),
                top_k: top_k as u32,
                gemm_kind: Sm75HummingGemmKind::MoeIndexed as i32,
                weight_dtype: self.ctx.humming_weight_dtype() as i32,
                use_routed_scale: 1,
                use_stream_k: 0,
                ..Default::default()
            };
            unsafe {
                aot.humming_gemm(&w13_args, stream)?;
                aot.silu_and_mul_fp16(
                    gate_up_buf.as_ptr(),
                    act_buf.as_mut_ptr(),
                    num_tokens * (top_k as i64),
                    moe_inter as i32,
                    stream,
                )?;
                aot.humming_gemm(&w2_args, stream)?;
            }
        }

        // 6. Collective reduction: Direct UVA P2P AllReduce on decode/capture (ZERO NCCL!), NCCL on eager prefill.
        let norm_w = self
            .ctx
            .weight_ptr(&format!("{layer_prefix}.post_attention_layernorm.weight"))
            .unwrap_or(std::ptr::null());
        let (used_p2p, used_nccl) = self.ctx.collective_allreduce_residual_norm(
            branch_buf_ptr as *const c_void,
            residual_ptr,
            norm_w,
            branch_buf_ptr,
            num_tokens,
            hidden,
            eps,
            plan.is_pure_decode,
        )?;

        // 7. HyperConnection post-mix folding branch output back into 4 residual streams.
        unsafe {
            aot.hc_post_mix_fp16(
                hc_streams_ptr as *const c_void,
                branch_buf_ptr as *const c_void,
                gates_res.as_ptr() as *const f32,
                gates_post.as_ptr() as *const f32,
                hc_streams_ptr,
                hc_tokens,
                hidden,
                hc_count,
                stream,
            )?;
        }

        Ok((used_p2p, used_nccl, ran_dcp))
    }
}

impl ModelForward for Qwen4ExpModel {
    fn geometry(&self) -> &ModelGeometry {
        &self.geometry
    }

    fn forward_step(&mut self, plan: &StepPlan) -> Result<ForwardOutput> {
        validate_step_plan(plan)?;
        self.ctx.arena.reset();

        let all_tokens: Vec<u32> = plan
            .sequences
            .iter()
            .flat_map(|s| s.token_ids.iter().copied())
            .collect();
        let num_tokens = all_tokens.len() as i64;
        let tp = self.ctx.config.topology.tp;
        let dcp = self.ctx.config.topology.dcp;
        let has_mrope_3d = plan
            .vision
            .as_ref()
            .is_some_and(|v| !v.mrope_pos_ids[0].is_empty());
        let use_real_aot = self.ctx.can_dispatch_real_aot();

        // Layer-2 PLE/Engram single-copy host table lookup (shared across all N GPU worker threads!).
        let ple_sig = self.gather_ple_engram_host(&all_tokens)?;

        // Pre-allocate top-level stream buffers in StaticArena on RealCuda.
        let (hc_streams_ptr, branch_ptr, residual_ptr) = if use_real_aot {
            let hidden = self.geometry.hidden_size as usize;
            let hc = self.geometry.hc_count as usize;
            let hc_buf = self.ctx.arena.alloc((num_tokens as usize) * hc * hidden * 2)?;
            let br_buf = self.ctx.arena.alloc((num_tokens as usize) * hidden * 2)?;
            let res_buf = self.ctx.arena.alloc((num_tokens as usize) * hidden * 2)?;
            if let Some(ref aot) = self.ctx.aot {
                unsafe {
                    aot.hc_expand_streams_fp16(
                        br_buf.as_ptr(),
                        hc_buf.as_mut_ptr(),
                        num_tokens,
                        self.geometry.hidden_size as i32,
                        self.geometry.hc_count as i32,
                        self.ctx.stream.raw(),
                    )?;
                }
            }
            (hc_buf.as_mut_ptr(), br_buf.as_mut_ptr(), res_buf.as_mut_ptr())
        } else {
            (
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
            )
        };

        let mut trace = StepExecTrace {
            step_id: plan.step_id,
            total_tokens: all_tokens.len() as u32,
            is_pure_decode: plan.is_pure_decode,
            used_real_aot_kernels: use_real_aot,
            used_mrope_3d: has_mrope_3d,
            ..Default::default()
        };
        self.last_aux_hidden.clear();

        // Per-sequence running hidden state signatures for deterministic MockCpu modeling.
        let mut seq_sigs: Vec<u64> = plan
            .sequences
            .iter()
            .map(|seq| {
                let hist = ensure_seq_history(&mut self.seq_history, seq.seq_id);
                let mut acc = hist.current_gdn() ^ hist.current_ple();
                for &tok in &seq.token_ids {
                    acc = splitmix64(acc ^ (tok as u64));
                }
                acc
            })
            .collect();

        // Execute all 40 Qwen4 layers (30 GDN + 10 QSA, PLE at Layer 2, MoE + HC at every layer).
        for layer_idx in 0..self.geometry.num_hidden_layers {
            let is_qsa = self.geometry.is_attention_layer(layer_idx);
            let is_ple = self.geometry.ple_layer_ids.contains(&layer_idx);
            let ran_hc_sp_prefill = !plan.is_pure_decode && tp > 1 && self.geometry.hc_count > 1;
            let tapped_aux = QWEN4_DFLASH2_TARGET_LAYERS.contains(&layer_idx);

            let mut deepstack_hit = false;
            for (i, seq) in plan.sequences.iter().enumerate() {
                let (ds, vis_sig) = fold_vision_signature(plan, seq, layer_idx);
                if ds {
                    deepstack_hit = true;
                }
                seq_sigs[i] = splitmix64(seq_sigs[i] ^ vis_sig ^ (layer_idx as u64));
                if is_ple {
                    seq_sigs[i] = splitmix64(seq_sigs[i] ^ ple_sig);
                }
            }

            let (used_p2p, used_nccl, ran_dcp) = if use_real_aot {
                let arena_mark = self.ctx.arena.checkpoint();
                let res = self.dispatch_layer_gpu(
                    layer_idx,
                    plan,
                    num_tokens,
                    is_qsa,
                    is_ple,
                    has_mrope_3d,
                    deepstack_hit,
                    hc_streams_ptr,
                    branch_ptr,
                    residual_ptr,
                )?;
                self.ctx.arena.restore(arena_mark);
                res
            } else {
                // Execute collective guard even on MockCpu so zero-NCCL capture invariant is verified!
                let (p2p, nccl) = self.ctx.collective_allreduce_residual_norm(
                    std::ptr::null(),
                    std::ptr::null_mut(),
                    std::ptr::null(),
                    std::ptr::null_mut(),
                    num_tokens,
                    self.geometry.hidden_size as i32,
                    self.geometry.rms_norm_eps,
                    plan.is_pure_decode,
                )?;
                (p2p, nccl, is_qsa && dcp > 1)
            };

            if is_qsa {
                trace.attn_layers_executed += 1;
            } else {
                trace.gdn_layers_executed += 1;
            }
            if is_ple {
                trace.ple_layers_executed.push(layer_idx);
            }
            if deepstack_hit {
                trace.deepstack_layers_injected.push(layer_idx);
            }
            if used_p2p {
                trace.p2p_allreduce_calls += 1;
            }
            if used_nccl {
                trace.nccl_allreduce_calls += 1;
            }
            if ran_dcp {
                trace.dcp_reduce_calls += 1;
            }
            if tapped_aux {
                trace.aux_tapped_layers.push(layer_idx);
                let vecs: Vec<[f32; 8]> = plan
                    .sequences
                    .iter()
                    .enumerate()
                    .map(|(i, seq)| {
                        let last_tok = *seq.token_ids.last().unwrap_or(&0);
                        mock_layer_aux_hidden(layer_idx, last_tok, seq_sigs[i])
                    })
                    .collect();
                self.last_aux_hidden.insert(layer_idx, vecs);
            }

            trace.layer_records.push(LayerExecRecord {
                layer_idx,
                is_attention: is_qsa,
                ran_hc_sp_prefill,
                ran_ple_engram: is_ple,
                ran_deepstack_inject: deepstack_hit,
                ran_gdn_chunked: !is_qsa && !plan.is_pure_decode,
                ran_gdn_recurrent: !is_qsa && plan.is_pure_decode,
                ran_qsa_pipeline: is_qsa,
                ran_flash_attn_causal: false,
                ran_dcp_lse_reduce: ran_dcp,
                ran_moe_watch_your_norms: self.ctx.config.moe_norm_calibration,
                ran_dense_mlp: false,
                used_p2p_allreduce: used_p2p,
                used_nccl_allreduce: used_nccl,
                tapped_aux_hidden: tapped_aux,
            });
        }

        // Collapse 4 HyperConnection streams + final RMSNorm on RealCuda.
        if use_real_aot {
            if let Some(ref aot) = self.ctx.aot {
                unsafe {
                    aot.hc_collapse_streams_fp16(
                        hc_streams_ptr as *const c_void,
                        std::ptr::null(),
                        branch_ptr,
                        num_tokens,
                        self.geometry.hidden_size as i32,
                        self.geometry.hc_count as i32,
                        self.ctx.stream.raw(),
                    )?;
                    if let Some(final_norm) = self.ctx.weight_ptr("model.norm.weight") {
                        aot.rmsnorm_fp16(
                            branch_ptr as *const c_void,
                            final_norm,
                            residual_ptr,
                            num_tokens,
                            self.geometry.hidden_size as i32,
                            self.geometry.rms_norm_eps,
                            1,
                            self.ctx.stream.raw(),
                        )?;
                    }
                }
            }
        }

        // Update GDN/PLE recurrent checkpoint history and produce next_token_ids + target_probs.
        let mut next_token_ids = Vec::new();
        let mut target_probs = Vec::new();

        for (i, seq) in plan.sequences.iter().enumerate() {
            let hist = ensure_seq_history(&mut self.seq_history, seq.seq_id);
            hist.push_step(seq_sigs[i], ple_sig);
            if seq.ckpt_slot >= 0 {
                hist.export_checkpoint(seq.ckpt_slot);
                trace.gdn_checkpoints_exported += 1;
            }

            if plan.spec_k > 0 && !seq.draft_token_ids.is_empty() {
                // Speculative verification step: produce `k + 1` target predictions (k verify + 1 bonus).
                let start_pos = seq.context_len.saturating_sub(seq.token_ids.len() as u32);
                for (offset, &tok) in seq.token_ids.iter().enumerate() {
                    let pos = start_pos + (offset as u32) + 1;
                    let (pred, prob) = mock_predict_next_token(
                        ModelArch::Qwen4Moe35BA3B,
                        tok,
                        pos,
                        0,
                        self.geometry.vocab_size,
                        &seq.sampling,
                    );
                    next_token_ids.push(pred);
                    target_probs.push(prob);
                }
            } else {
                // Standard prefill or non-spec decode: 1 next token per sequence.
                let last_tok = *seq.token_ids.last().unwrap_or(&0);
                let salt = if plan.vision.is_some() { seq_sigs[i] } else { 0 };
                let (pred, prob) = mock_predict_next_token(
                    ModelArch::Qwen4Moe35BA3B,
                    last_tok,
                    seq.context_len,
                    salt,
                    self.geometry.vocab_size,
                    &seq.sampling,
                );
                next_token_ids.push(pred);
                target_probs.push(prob);
            }
        }

        self.last_trace = trace;

        Ok(ForwardOutput {
            next_token_ids,
            target_probs,
            aux_hidden_layer_ids: QWEN4_DFLASH2_TARGET_LAYERS.to_vec(),
            ..Default::default()
        })
    }

    fn execute_pool3_ops(&mut self, ops: &[Pool3OpKind]) -> Result<usize> {
        let mut executed = 0usize;
        for op in ops {
            match *op {
                Pool3OpKind::Save {
                    ckpt_slot,
                    block_hash,
                    token_offset,
                    ..
                } if ckpt_slot >= 0 => {
                    self.pool3_mock_l1
                        .insert(ckpt_slot, (block_hash, token_offset));
                    executed += 1;
                }
                Pool3OpKind::Evict {
                    ckpt_slot,
                    block_hash,
                } if ckpt_slot >= 0 => {
                    if let Some((saved_hash, saved_off)) = self.pool3_mock_l1.remove(&ckpt_slot) {
                        if saved_hash == block_hash {
                            self.pool3_mock_l2.insert(block_hash, saved_off);
                        }
                    }
                    executed += 1;
                }
                Pool3OpKind::Restore {
                    ckpt_slot,
                    block_hash,
                    token_offset,
                    from_host_payload,
                    ..
                } if ckpt_slot >= 0 => {
                    if from_host_payload {
                        if let Some(&saved_off) = self.pool3_mock_l2.get(&block_hash) {
                            if token_offset == 0 || saved_off == token_offset {
                                self.pool3_mock_l1
                                    .insert(ckpt_slot, (block_hash, saved_off));
                                executed += 1;
                            }
                        }
                    } else if let Some(&(saved_hash, saved_off)) =
                        self.pool3_mock_l1.get(&ckpt_slot)
                    {
                        if saved_hash == block_hash
                            && (token_offset == 0 || saved_off == token_offset)
                        {
                            executed += 1;
                        }
                    }
                }
                _ => {}
            }
        }
        Ok(executed)
    }
}


#[cfg(test)]
mod tests {
    use super::super::config::*;
    use super::super::forward::Qwen4FullGpuRunner;
    use super::super::hc::agree_first_sp4_mixer;
    use super::super::moe::acquire_int8_act_ptrs;
    use super::super::ple::{read_ple_eos_token_id, RealPleDiskTable};
    use super::super::qsa::{is_strict_step1_vis_slice, zero_qsa_raw_k_rings_for_slot};
    use super::super::ssd_v5::{
        qwen4_v5_contiguous_block_runs, qwen4_v5_contiguous_valid_block_runs,
        qwen4_v5_rank_scoped_keys,
    };
    use super::super::weights::{
        load_hc_block, load_moe_fp8_layer, HcWeightRepr, MoeRoutedExperts, QsaPagedKvPool,
    };
    use super::{Qwen4ExpModel, Qwen4Model};
    use crate::common::comm::Dcp2Fp16Stage;
    use crate::common::gemm::{
        int8_scratch_chunk_rows, sk_locks_for_m, FusedSplit2Table, FusedSplit3Table,
    };
    use crate::common::graph_io::{
        compute_block_table_upload_span, encode_decode_graph_bucket_key, VerMetaSlabOffsets,
    };
    use crate::common::sampling::{
        build_token_logprob_entry, clear_slot_host_tracking, sample_from_candidates,
        verify_draft_rows, BoundedPenaltyTracker,
    };
    use crate::common::weights::{
        f32_to_fp8_e4m3fn, fp8_e4m3fn_to_f32, fuse_nvfp4_w13_scales, is_qwen4_cublaslt_dense_proj,
        Int8QuantSummary,
    };
    use crate::context::{TpSyncState, P2P_PER_TOK_MAX_TOKENS};
    use sm75_aot_sys::{
        sm75_moe_nvfp4_prefill_2cta_workspace_bytes,
        sm75_moe_prefill_fused_int8_g128_workspace_bytes, sm75_moe_prefill_fused_workspace_bytes,
        SM75_INT8_SCALE_RAW_LAYOUT_BIT, SM75_MOE_PREFILL_ACCUM_FP16_PRESCALED,
        SM75_MOE_PREFILL_ACCUM_FP32_EXACT, SM75_QSA_BQ2_MAX_UNION_BLOCKS,
        SM75_SKINNY_MOE_MAX_M_V0220,
    };
    use sm75_core::{
        DenseQuantMode, KvCacheDType, SamplingParams, SequenceStep, Sm75Error, StepPlan,
        DEFAULT_PLE_PAD_TOKEN_ID,
    };
    use sm75_cuda::p2p::{
        has_intra_pair_p2p, probe_best_prefill_ar_route, should_enable_hier_pair_p2p,
        Dcp2PeerCeStage, P2pDmaMode, PrefillArRoute,
    };
    use sm75_cuda::{CudaRuntime, StaticArena, DEFAULT_MOCK_T10_MEM_BYTES};
    use sm75_kvcache::CpuKvOffloadStore;
    use sm75_loader::{
        encode_safetensors_bytes, f16_bits_to_f32, RealCheckpointInspector, SafeDType,
    };
    use sm75_vision::{
        flatten_mrope_3d_positions, DEFAULT_IMAGE_PAD_TOKEN_ID, DEFAULT_VISION_START_TOKEN_ID,
    };
    use std::collections::{HashMap, HashSet};
    use std::ffi::c_void;
    use std::sync::Arc;

    #[test]
    fn sp4_first_rs_requires_every_submission_and_recovers_next_round() {
        let sync = TpSyncState::new(4);
        std::thread::scope(|scope| {
            for rank in 0..4 {
                let sync = &sync;
                scope.spawn(move || {
                    let local = if rank == 1 || rank == 2 {
                        Err(Sm75Error::Cuda {
                            code: 14,
                            msg: "INT8 projection".into(),
                        })
                    } else {
                        Ok(())
                    };
                    let err = agree_first_sp4_mixer(sync, rank, local).unwrap_err();
                    if rank == 1 || rank == 2 {
                        assert!(matches!(err, Sm75Error::Cuda { code: 14, .. }));
                    } else {
                        assert!(matches!(err, Sm75Error::Internal(_)));
                    }
                    agree_first_sp4_mixer(sync, rank, Ok(())).unwrap();
                });
            }
        });
    }

    #[test]
    fn qwen4_core_runner_and_tables_are_send_and_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<Qwen4FullGpuRunner>();
        assert_send_sync::<Qwen4ExpModel>();
        assert_send_sync::<Qwen4Model>();
        assert_send_sync::<RealPleDiskTable>();
    }

    #[test]
    fn qwen4_pack_manifest_meta_serializes_infinity_min_sqnr_without_null() {
        use super::super::pack::{Qwen4PackManifestMeta, QWEN4_PACK_SCHEMA_VERSION};
        use crate::common::pack_io::{
            deserialize_json_with_null_f32_recovery, serialize_json_finite, PackQuantSummary,
        };
        let mut q = Int8QuantSummary::default();
        assert!(q.min_sqnr_db.is_infinite());
        let meta = Qwen4PackManifestMeta {
            schema_version: QWEN4_PACK_SCHEMA_VERSION,
            is_qwen4_fp8: false,
            vocab_size: QWEN4_VOCAB_SIZE,
            vocab_offset: 0,
            vocab_end: QWEN4_VOCAB_SIZE,
            num_layers: QWEN4_NUM_LAYERS,
            ple_layer_idx: QWEN4_PLE_LAYER_IDX,
            has_ple: true,
            has_lm_head_qpn4: false,
            has_skinny_vec4: false,
            final_hc_is_split: true,
            layer_hc_split: Vec::new(),
            layer_is_gdn: Vec::new(),
            gdn_in_proj_kind: Vec::new(),
            qsa_meta: Vec::new(),
            moe_meta: Vec::new(),
            dense_kinds: HashMap::new(),
            quant_summary: PackQuantSummary::from(&q),
            dual_fp16_keys: Vec::new(),
            has_spec_mtp4: false,
        };
        let raw = serialize_json_finite(&meta).unwrap();
        let text = std::str::from_utf8(&raw).unwrap();
        assert!(
            !text.contains("null"),
            "Qwen4PackManifestMeta JSON must never contain null: {text}"
        );
        let parsed: Qwen4PackManifestMeta =
            deserialize_json_with_null_f32_recovery(&raw).unwrap();
        assert!(parsed.quant_summary.min_sqnr_db.is_finite());
        q.record_quantized(true, 41.25, 4096);
        assert_eq!(PackQuantSummary::from(&q).min_sqnr_db, 41.25);
    }

    #[test]
    fn fp8_e4m3fn_roundtrip_and_w13_scale_fusion_exact() {
        for &val in &[0.0f32, 0.015625, 0.25, 1.0, 1.5, 6.0, 64.0, 448.0, -3.5] {
            let enc = f32_to_fp8_e4m3fn(val);
            let dec = fp8_e4m3fn_to_f32(enc);
            assert!(
                (dec - val).abs() <= 1e-5,
                "FP8 E4M3FN mismatch for {val}: enc={enc:#x} dec={dec}"
            );
        }

        let gate_s = [f32_to_fp8_e4m3fn(4.0), f32_to_fp8_e4m3fn(2.0)];
        let up_s = [f32_to_fp8_e4m3fn(8.0), f32_to_fp8_e4m3fn(1.0)];
        let (fused, s2) = fuse_nvfp4_w13_scales(&gate_s, 0.25, &up_s, 0.50);
        assert!((s2 - 0.50).abs() < 1e-7);
        assert!((fp8_e4m3fn_to_f32(fused[0]) * s2 - 1.0).abs() < 1e-4);
        assert!((fp8_e4m3fn_to_f32(fused[1]) * s2 - 0.5).abs() < 1e-4);
        assert!((fp8_e4m3fn_to_f32(fused[2]) * s2 - 4.0).abs() < 1e-4);
        assert!((fp8_e4m3fn_to_f32(fused[3]) * s2 - 0.5).abs() < 1e-4);
    }

    #[test]
    fn real_ple_disk_table_exact_ngram_hash_and_numeric_shard_sort() {
        let tmp_dir =
            std::env::temp_dir().join(format!("sm75_real_ple_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp_dir);
        std::fs::create_dir_all(&tmp_dir).unwrap();

        let mut shard_bufs: Vec<(String, Vec<u8>)> = Vec::new();
        for s in 0..11usize {
            let mut data = Vec::with_capacity(4 * 4);
            for r in 0..4usize {
                let global_row = (s * 4 + r) as f32;
                let fp8_val = f32_to_fp8_e4m3fn((global_row + 1.0) * 0.25);
                data.extend_from_slice(&[fp8_val; 4]);
            }
            shard_bufs.push((
                format!(
                    "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{s}.weight"
                ),
                data,
            ));
        }

        let mults: [i64; 3] = [13, 29, 47];
        let offsets: [i64; 16] = [0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30];
        let sizes: [i64; 16] = [2; 16];
        let w_scale: [f32; 1] = [2.0];

        let mut entries: Vec<(&str, SafeDType, &[usize], &[u8])> = Vec::new();
        for (name, data) in &shard_bufs {
            entries.push((name.as_str(), SafeDType::F8E4M3, &[4, 4], data.as_slice()));
        }
        entries.push((
            "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight_scale",
            SafeDType::F32,
            &[1],
            bytemuck::cast_slice(&w_scale),
        ));
        entries.push((
            "model.language_model.layers.1.ple.ple_embedding.layer_multipliers",
            SafeDType::I64,
            &[3],
            bytemuck::cast_slice(&mults),
        ));
        entries.push((
            "model.language_model.layers.1.ple.ple_embedding.ngram_heads_offsets",
            SafeDType::I64,
            &[16],
            bytemuck::cast_slice(&offsets),
        ));
        entries.push((
            "model.language_model.layers.1.ple.ple_embedding.ngram_heads_vocab_sizes",
            SafeDType::I64,
            &[16],
            bytemuck::cast_slice(&sizes),
        ));

        let st_bytes = encode_safetensors_bytes(&entries, None);
        std::fs::write(tmp_dir.join("model.safetensors"), &st_bytes).unwrap();

        let table = RealPleDiskTable::open(&tmp_dir).unwrap();
        assert_eq!(table.shard_count(), 11);
        assert_eq!(table.total_rows(), 44);
        assert_eq!(table.embed_dim(), 64);

        let mut hist = [QWEN4_EOS_TOKEN_ID, QWEN4_EOS_TOKEN_ID];
        let mut out = Vec::new();
        table
            .gather_tokens_into(&[100, 200], &mut hist, &mut out)
            .unwrap();
        assert_eq!(out.len(), 2 * 64);
        assert_eq!(hist, [200, 100]);

        // Verify stateless `gather_tokens_from_prev2` matches `gather_tokens_into` bit-for-bit!
        let mut out_stateless = Vec::new();
        table
            .gather_tokens_from_prev2(
                &[100, 200],
                0,
                [DEFAULT_PLE_PAD_TOKEN_ID, DEFAULT_PLE_PAD_TOKEN_ID],
                &mut out_stateless,
            )
            .unwrap();
        assert_eq!(out_stateless, out);

        let mixed0 = 100i64.wrapping_mul(13) ^ QWEN4_EOS_TOKEN_ID.wrapping_mul(29);
        let row0 = (offsets[0] + mixed0.rem_euclid(sizes[0])) as usize;
        let expected0 = fp8_e4m3fn_to_f32(f32_to_fp8_e4m3fn((row0 as f32 + 1.0) * 0.25)) * 2.0;
        assert!((f16_bits_to_f32(out[0]) - expected0).abs() < 1e-2);

        out.clear();
        table
            .gather_tokens_into(&[QWEN4_EOS_TOKEN_ID as u32, 300], &mut hist, &mut out)
            .unwrap();
        out_stateless.clear();
        table
            .gather_tokens_from_prev2(
                &[QWEN4_EOS_TOKEN_ID as u32, 300],
                2,
                [100, 200],
                &mut out_stateless,
            )
            .unwrap();
        assert_eq!(out_stateless, out);

        let mixed_eos = QWEN4_EOS_TOKEN_ID.wrapping_mul(13) ^ 200i64.wrapping_mul(29);
        let row_eos = (offsets[0] + mixed_eos.rem_euclid(sizes[0])) as usize;
        let exp_eos = fp8_e4m3fn_to_f32(f32_to_fp8_e4m3fn((row_eos as f32 + 1.0) * 0.25)) * 2.0;
        assert!((f16_bits_to_f32(out[0]) - exp_eos).abs() < 1e-2);

        let mixed_after = 300i64.wrapping_mul(13) ^ QWEN4_EOS_TOKEN_ID.wrapping_mul(29);
        let row_after = (offsets[0] + mixed_after.rem_euclid(sizes[0])) as usize;
        let exp_after =
            fp8_e4m3fn_to_f32(f32_to_fp8_e4m3fn((row_after as f32 + 1.0) * 0.25)) * 2.0;
        assert!((f16_bits_to_f32(out[64]) - exp_after).abs() < 1e-2);

        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn real_ple_eos_token_id_config_json_and_prefill_decode_reset_parity() {
        let tmp_dir =
            std::env::temp_dir().join(format!("sm75_real_ple_eos_parity_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp_dir);
        std::fs::create_dir_all(&tmp_dir).unwrap();

        // Build a small synthetic PLE table with distinct row values so any 1-row hash
        // mismatch immediately flips FP16 output bits!
        let mut shard0 = Vec::with_capacity(64 * 4);
        for r in 0..64usize {
            let fp8_val = f32_to_fp8_e4m3fn((r as f32 + 1.0) * 0.5);
            shard0.extend_from_slice(&[fp8_val; 4]);
        }
        let mults: [i64; 3] = [13, 29, 47];
        let offsets: [i64; 16] = [
            0, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48, 52, 56, 60,
        ];
        let sizes: [i64; 16] = [4; 16];
        let w_scale: [f32; 1] = [1.0];
        let entries: Vec<(&str, SafeDType, &[usize], &[u8])> = vec![
            (
                "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight",
                SafeDType::F8E4M3,
                &[64, 4],
                shard0.as_slice(),
            ),
            (
                "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight_scale",
                SafeDType::F32,
                &[1],
                bytemuck::cast_slice(&w_scale),
            ),
            (
                "model.language_model.layers.1.ple.ple_embedding.layer_multipliers",
                SafeDType::I64,
                &[3],
                bytemuck::cast_slice(&mults),
            ),
            (
                "model.language_model.layers.1.ple.ple_embedding.ngram_heads_offsets",
                SafeDType::I64,
                &[16],
                bytemuck::cast_slice(&offsets),
            ),
            (
                "model.language_model.layers.1.ple.ple_embedding.ngram_heads_vocab_sizes",
                SafeDType::I64,
                &[16],
                bytemuck::cast_slice(&sizes),
            ),
        ];
        let st_bytes = encode_safetensors_bytes(&entries, None);
        std::fs::write(tmp_dir.join("model.safetensors"), &st_bytes).unwrap();

        // 1. Missing config.json -> falls back to DEFAULT_PLE_PAD_TOKEN_ID (248_046 = <|im_end|>), NOT 248_044!
        assert_eq!(QWEN4_EOS_TOKEN_ID, 248_046);
        assert_eq!(read_ple_eos_token_id(&tmp_dir), 248_046);

        // 2. Top-level array `eos_token_id: [248046, 248044]` -> picks primary 248_046.
        std::fs::write(
            tmp_dir.join("config.json"),
            r#"{"eos_token_id": [248046, 248044]}"#,
        )
        .unwrap();
        assert_eq!(read_ple_eos_token_id(&tmp_dir), 248_046);

        // 3. Multimodal `text_config.eos_token_id` scalar overrides top-level.
        std::fs::write(
            tmp_dir.join("config.json"),
            r#"{"eos_token_id": 248044, "text_config": {"eos_token_id": 248046}}"#,
        )
        .unwrap();
        let table = RealPleDiskTable::open(&tmp_dir).unwrap();
        assert_eq!(table.eos_token_id(), 248_046);

        // 4. Full prefill vs token-by-token decode parity across pos=0,1,2, turn-boundary
        //    <|im_end|> (248_046) resets, non-reset <|endoftext|> (248_044), AND rayon >= 256 path!
        let mut seq: Vec<u32> = vec![
            151_644,
            872,
            198,
            42,
            248_046, // <|im_end|> turn-boundary reset!
            198,
            151_644,
            77_091,
            248_044, // <|endoftext|> is NOT eos_token_id=248_046 -> must NOT reset!
            999,
            248_046, // second <|im_end|> reset
            1001,
            1002,
        ];
        // Extend past 256 tokens to exercise rayon parallel prefill path as well.
        for i in 0..260u32 {
            seq.push(if i % 37 == 0 { 248_046 } else { 2000 + i });
        }

        let mut prefill_out = Vec::new();
        let mut hist = [248_046i64, 248_046i64];
        table
            .gather_tokens_into(&seq, &mut hist, &mut prefill_out)
            .unwrap();

        let embed_dim = table.embed_dim();
        assert_eq!(prefill_out.len(), seq.len() * embed_dim);

        let mut decode_out = Vec::new();
        for pos in 0..seq.len() {
            let prev2 = match pos {
                0 => [DEFAULT_PLE_PAD_TOKEN_ID, DEFAULT_PLE_PAD_TOKEN_ID],
                1 => [DEFAULT_PLE_PAD_TOKEN_ID, seq[0]],
                _ => [seq[pos - 2], seq[pos - 1]],
            };
            table
                .gather_tokens_from_prev2(&[seq[pos]], pos as u32, prev2, &mut decode_out)
                .unwrap();
        }
        assert_eq!(
            decode_out, prefill_out,
            "PLE decode gather_tokens_from_prev2 must match prefill gather_tokens_into bit-for-bit across 248_046 resets"
        );

        // 5. Verify custom non-248046 eos_token_id in config.json does NOT falsely remap 248_046 in decode!
        std::fs::write(tmp_dir.join("config.json"), r#"{"eos_token_id": 7777}"#).unwrap();
        let table_custom = RealPleDiskTable::open(&tmp_dir).unwrap();
        assert_eq!(table_custom.eos_token_id(), 7777);
        let custom_seq = [10u32, 248_046, 20, 7777, 30, 40];
        let mut c_prefill = Vec::new();
        let mut c_hist = [7777i64, 7777i64];
        table_custom
            .gather_tokens_into(&custom_seq, &mut c_hist, &mut c_prefill)
            .unwrap();
        let mut c_decode = Vec::new();
        for pos in 0..custom_seq.len() {
            let prev2 = match pos {
                0 => [DEFAULT_PLE_PAD_TOKEN_ID, DEFAULT_PLE_PAD_TOKEN_ID],
                1 => [DEFAULT_PLE_PAD_TOKEN_ID, custom_seq[0]],
                _ => [custom_seq[pos - 2], custom_seq[pos - 1]],
            };
            table_custom
                .gather_tokens_from_prev2(&[custom_seq[pos]], pos as u32, prev2, &mut c_decode)
                .unwrap();
        }
        assert_eq!(c_decode, c_prefill);

        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn spec_verify_and_decode_graph_bucket_keys_exact() {
        // 0 drafts accepted
        let (em0, acc0, b0, idx0) = verify_draft_rows(&[99, 10, 20, 30], &[1, 2, 3]);
        assert_eq!((em0, acc0, b0, idx0), (vec![99], 0, 99, 0));
        // 2 drafts accepted + bonus
        let (em2, acc2, b2, idx2) = verify_draft_rows(&[1, 2, 77, 88], &[1, 2, 3]);
        assert_eq!((em2, acc2, b2, idx2), (vec![1, 2, 77], 2, 77, 2));
        // All 7 drafts accepted + bonus
        let (em7, acc7, b7, idx7) =
            verify_draft_rows(&[10, 11, 12, 13, 14, 15, 16, 42], &[10, 11, 12, 13, 14, 15, 16]);
        assert_eq!(
            (em7, acc7, b7, idx7),
            (vec![10, 11, 12, 13, 14, 15, 16, 42], 7, 42, 7)
        );

        // Collision-free unbounded bucket key encoding (1 bucket serves 1..max_model_len!)
        let k1 = encode_decode_graph_bucket_key(1, 1, false, false);
        let k2 = encode_decode_graph_bucket_key(8, 1, true, false);
        let k3 = encode_decode_graph_bucket_key(4, 4, false, false);
        let k4 = encode_decode_graph_bucket_key(8, 1, true, true);
        let uniq: HashSet<usize> = [k1, k2, k3, k4].into_iter().collect();
        assert_eq!(uniq.len(), 4);
    }

    #[test]
    fn tp_sync_state_exchanges_p2p_ptrs_and_reduces_vocab_argmax_across_4_threads() {
        let sync = TpSyncState::new(4);
        let mut handles = Vec::new();
        for rank in 0..4usize {
            let s = Arc::clone(&sync);
            handles.push(std::thread::spawn(move || {
                let (bufs, flags) =
                    s.register_and_exchange_p2p(rank, 0x1000 + rank as u64, 0x2000 + rank as u64);
                assert_eq!(bufs, vec![0x1000, 0x1001, 0x1002, 0x1003]);
                assert_eq!(flags, vec![0x2000, 0x2001, 0x2002, 0x2003]);

                let local_ids = [(rank * 62080 + 7) as i32, (rank * 62080 + 42) as i32];
                let local_vals = [
                    if rank == 2 { 9.5f32 } else { 1.0 + rank as f32 },
                    if rank == 1 { 7.25f32 } else { -2.0 + rank as f32 },
                ];
                let best = s.reduce_vocab_argmax(rank, &local_ids, &local_vals);
                assert_eq!(best[0].0, (2 * 62080 + 7) as i32);
                assert_eq!(best[1].0, (1 * 62080 + 42) as i32);
            }));
        }
        for h in handles {
            h.join().unwrap();
        }
    }

    #[test]
    fn delta_block_table_upload_span_handles_steady_append_rollback_and_replacement() {
        let mut cached = [-1i32; 8];
        // Initial upload -> full [0..3]
        let bt1 = [10, 11, 12];
        assert_eq!(compute_block_table_upload_span(&bt1, &cached, 3, 0), (0, 3));
        cached[..3].copy_from_slice(&bt1);
        // Steady-state 15/16 steps -> 0 B upload (3, 3)
        assert_eq!(compute_block_table_upload_span(&bt1, &cached, 3, 3), (3, 3));
        // Append 1 new block -> delta-only [3..4]
        let bt2 = [10, 11, 12, 13];
        assert_eq!(compute_block_table_upload_span(&bt2, &cached, 4, 3), (3, 4));
        // Spec verify appends 2 blocks -> delta-only [3..5]
        let bt3 = [10, 11, 12, 13, 14];
        assert_eq!(compute_block_table_upload_span(&bt3, &cached, 5, 3), (3, 5));
        cached[..4].copy_from_slice(&bt2);
        // Spec rollback shrinks length -> full re-upload [0..3]
        assert_eq!(compute_block_table_upload_span(&bt1, &cached, 3, 4), (0, 3));
        // Tail block replaced after rollback+realloc -> full re-upload [0..4]
        let bt_tail_rep = [10, 11, 12, 99];
        assert_eq!(
            compute_block_table_upload_span(&bt_tail_rep, &cached, 4, 4),
            (0, 4)
        );
        // Head block replaced after CPU swap-in -> full re-upload [0..4]
        let bt_head_rep = [50, 11, 12, 13];
        assert_eq!(
            compute_block_table_upload_span(&bt_head_rep, &cached, 4, 4),
            (0, 4)
        );
        // Mid-table physical block swap with matching head, tail, and len -> MUST trigger full [0..4]!
        let bt_mid_swap = [10, 77, 88, 13];
        assert_eq!(
            compute_block_table_upload_span(&bt_mid_swap, &cached, 4, 4),
            (0, 4)
        );
        // Empty table -> (0, 0)
        assert_eq!(compute_block_table_upload_span(&[], &cached, 0, 3), (0, 0));
    }

    #[test]
    fn build_token_logprob_entry_matches_exact_tp4_full_vocab_log_softmax() {
        let sync = TpSyncState::new(4);
        let shard_logits: [[f32; 4]; 4] = [
            [1.0, 2.5, -0.5, 0.0],
            [4.0, 1.5, 0.25, -1.0],
            [0.5, 3.0, 2.0, -2.0],
            [2.25, -0.25, 3.5, 1.25],
        ];
        // Reference full-vocab log_Z over all 16 logits
        let all_logits: Vec<f32> = shard_logits.iter().flatten().copied().collect();
        let ref_max = all_logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let ref_log_z = ref_max
            + all_logits
                .iter()
                .map(|&v| ((v - ref_max) as f64).exp())
                .sum::<f64>()
                .ln() as f32;

        let mut handles = Vec::new();
        for rank in 0..4usize {
            let s = Arc::clone(&sync);
            let row = shard_logits[rank];
            handles.push(std::thread::spawn(move || {
                let lmax = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let lsum: f32 = row.iter().map(|&v| (v - lmax).exp()).sum();
                let mut pairs: Vec<(u32, f32)> = row
                    .iter()
                    .enumerate()
                    .map(|(j, &v)| ((rank * 4 + j) as u32, v))
                    .collect();
                pairs.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                let local_ids: Vec<u32> = pairs.iter().map(|p| p.0).collect();
                let local_vals: Vec<f32> = pairs.iter().map(|p| p.1).collect();

                let log_z = s.reduce_vocab_lse_batch(rank as u32, &[lmax], &[lsum]);
                let (m_ids, m_vals) =
                    s.merge_vocab_topk_batch(rank as u32, &local_ids, &local_vals, 1, 5);
                let entry = build_token_logprob_entry(&m_ids, &m_vals, 5, 0, m_ids[0], log_z[0], 5);

                assert!((log_z[0] - ref_log_z).abs() < 1e-5);
                assert_eq!(entry.token_id, 4); // rank 1, idx 0 -> logit 4.0
                assert!((entry.logprob - (4.0 - ref_log_z)).abs() < 1e-5);
                assert_eq!(entry.top_logprobs.len(), 5);
                assert_eq!(entry.top_logprobs[0].0, 4); // 4.0
                assert_eq!(entry.top_logprobs[1].0, 14); // 3.5
                assert_eq!(entry.top_logprobs[2].0, 9); // 3.0
                assert_eq!(entry.top_logprobs[3].0, 1); // 2.5
                assert_eq!(entry.top_logprobs[4].0, 12); // 2.25
                for w in entry.top_logprobs.windows(2) {
                    assert!(w[0].1 >= w[1].1);
                    assert!(w[0].1 <= 0.0);
                }
            }));
        }
        for h in handles {
            h.join().unwrap();
        }

        // +inf FP16 logit overflow: unique +inf -> 0.0, tied +inf -> -ln(2), finite -> -100.0 (never null/-inf!)
        let ids_u = [42u32, 7, 9, 11];
        let vals_u = [f32::INFINITY, 12.0, 8.0, 3.0];
        let e_u = build_token_logprob_entry(&ids_u, &vals_u, 4, 0, 42, f32::INFINITY, 4);
        assert_eq!(e_u.token_id, 42);
        assert_eq!(e_u.logprob, 0.0f32);
        assert_eq!(
            e_u.top_logprobs,
            vec![(42, 0.0), (7, -100.0), (9, -100.0), (11, -100.0)]
        );

        let ids_t = [10u32, 20, 30, 40];
        let vals_t = [f32::INFINITY, f32::INFINITY, 5.0, 1.0];
        let e_t = build_token_logprob_entry(&ids_t, &vals_t, 4, 0, 10, f32::INFINITY, 4);
        let exp_tie = -(2.0f32).ln();
        assert!((e_t.logprob - exp_tie).abs() < 1e-6);
        assert!(e_t.logprob.is_finite() && e_t.logprob <= 0.0);
        assert_eq!(e_t.top_logprobs.len(), 4);
        assert!((e_t.top_logprobs[0].1 - exp_tie).abs() < 1e-6);
        assert!((e_t.top_logprobs[1].1 - exp_tie).abs() < 1e-6);
        assert_eq!(e_t.top_logprobs[2], (30, -100.0));
        assert_eq!(e_t.top_logprobs[3], (40, -100.0));

        // Chosen finite token while another logit overflowed to +inf -> finite -100.0 (JSON-safe)
        let e_fin = build_token_logprob_entry(&ids_u, &vals_u, 4, 0, 7, f32::INFINITY, 2);
        assert_eq!(e_fin.logprob, -100.0f32);
    }

    #[test]
    fn qwen4_five_never_quantize_hard_locks_and_dual_path_routing() {
        use crate::common::gemm::{select_w8a8_dispatch_path, Int8W8A8DispatchPath};
        use sm75_loader::{is_lm_head_tensor, should_never_quantize_tensor};

        // Five never-quantize hard-lock categories + alignment guard on real Qwen4 tensor names.
        let never_quantize = [
            // Cat 1: MoE router & shared_expert_gate
            ("model.layers.0.mlp.gate.weight", 256, 2048),
            ("model.layers.0.mlp.shared_expert_gate.weight", 1, 2048),
            // Cat 2: QSA Indexer
            ("model.layers.3.self_attn.index_qk_proj.weight", 640, 2048),
            ("model.layers.3.self_attn.indexer.index_qk_proj.weight", 640, 2048),
            // Cat 3: embed_tokens, lm_head (separate policy), norms
            ("model.embed_tokens.weight", 62080, 2048),
            ("lm_head.weight", 62080, 2048),
            ("model.layers.0.attn_hyper_connection.hc_norm.weight", 8192, 128),
            ("model.layers.3.self_attn.q_norm.weight", 256, 128),
            // Cat 4: GDN conv/SSM scalars & PLE
            ("model.layers.0.linear_attn.conv1d.weight", 2048, 128),
            ("model.layers.0.linear_attn.A_log", 128, 128),
            ("model.layers.0.linear_attn.dt_bias", 128, 128),
            ("model.layers.1.ple.key_proj.weight", 8192, 2048),
            // Cat 5: NVFP4 routed experts
            ("model.layers.0.mlp.experts.0.gate_proj.weight", 256, 2048),
            ("model.layers.0.mlp.experts.0.down_proj.weight_scale", 2048, 128),
            // Cat 6: unaligned / tiny shapes (`N < 64` or `K % 128 != 0`, e.g. TP8 shared_w2 K=64)
            ("model.layers.0.attn_hyper_connection.block_inject_weight.weight", 4, 8192),
            ("model.layers.0.linear_attn.in_proj_a.weight", 8, 2048),
            ("model.layers.0.mlp.shared_expert.down_proj.weight", 2048, 64),
        ];
        for (name, n, k) in never_quantize {
            assert!(
                should_never_quantize_tensor(name, n, k),
                "expected never-quantize hard lock for {name} [{n}, {k}]"
            );
        }

        // All Qwen4 dense projections quantized under Wave R1-B (TP4 shapes).
        let quantize_allowed = [
            ("model.layers.0.attn_hyper_connection.input_mix_weight_down.weight", 256, 8192),
            ("model.layers.0.attn_hyper_connection.input_mix_weight_up.weight", 8192, 256),
            ("model.hyper_connection_mixer.input_mix_weight_down.weight", 256, 8192),
            ("model.layers.0.linear_attn.in_proj_qkv.weight", 2048, 2048),
            ("model.layers.0.linear_attn.in_proj_z.weight", 1024, 2048),
            ("model.layers.0.linear_attn.out_proj.weight", 2048, 1024),
            ("model.layers.3.self_attn.q_proj.weight", 2048, 2048),
            ("model.layers.3.self_attn.k_proj.weight", 256, 2048),
            ("model.layers.3.self_attn.v_proj.weight", 256, 2048),
            ("model.layers.3.self_attn.o_proj.weight", 2048, 1024),
            ("model.layers.0.mlp.shared_expert.gate_up_proj.weight", 256, 2048),
            ("model.layers.0.mlp.shared_expert.down_proj.weight", 2048, 128),
        ];
        for (name, n, k) in quantize_allowed {
            assert!(
                !should_never_quantize_tensor(name, n, k),
                "expected quantize-allowed for {name} [{n}, {k}]"
            );
        }
        assert!(is_lm_head_tensor("lm_head.weight"));
        assert!(is_lm_head_tensor("model.lm_head.weight"));

        // Dual-path routing check: Decode/Verify M <= 8 -> __dp4a GEMV; Prefill M > 8 -> Humming IMMA.
        assert_eq!(select_w8a8_dispatch_path(1, true, true), Int8W8A8DispatchPath::Dp4aGemv);
        assert_eq!(select_w8a8_dispatch_path(8, true, true), Int8W8A8DispatchPath::Dp4aGemv);
        assert_eq!(select_w8a8_dispatch_path(9, true, true), Int8W8A8DispatchPath::HummingImma);
        assert_eq!(select_w8a8_dispatch_path(512, false, true), Int8W8A8DispatchPath::Dp4aGemv);
    }

    #[test]
    fn qwen4_hc_online_int8_loader_and_compact_scratch_behavior() {
        use sm75_core::DEFAULT_INT8_SQNR_MIN_DB;
        use sm75_cuda::DEFAULT_MOCK_T10_MEM_BYTES;

        let dir = std::env::temp_dir().join(format!(
            "sm75_qwen4_hc_int8_unit_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let bf16_smooth = |n: usize| -> Vec<u8> {
            let mut bytes = Vec::with_capacity(n * 2);
            for i in 0..n {
                let v = (((i % 29) as f32) - 14.0) * 0.04;
                let bf16 = ((v.to_bits() + 0x7fff + ((v.to_bits() >> 16) & 1)) >> 16) as u16;
                bytes.extend_from_slice(&bf16.to_le_bytes());
            }
            bytes
        };
        let p = "model.layers.0.attn_hyper_connection";
        let norm_name = format!("{p}.hc_norm.weight");
        let down_name = format!("{p}.input_mix_weight_down.weight");
        let inj_name = format!("{p}.block_inject_weight.weight");
        let up_name = format!("{p}.input_mix_weight_up.weight");
        let norm_bytes = bf16_smooth(QWEN4_HC_HIDDEN);
        let down_bytes = bf16_smooth(QWEN4_HC_LOWRANK * QWEN4_HC_HIDDEN);
        let inj_bytes = bf16_smooth(QWEN4_HC_COUNT * QWEN4_HC_HIDDEN);
        let up_bytes = bf16_smooth(QWEN4_HC_HIDDEN * QWEN4_HC_LOWRANK);
        let entries: [(&str, SafeDType, &[usize], &[u8]); 4] = [
            (
                norm_name.as_str(),
                SafeDType::BF16,
                &[QWEN4_HC_HIDDEN],
                norm_bytes.as_slice(),
            ),
            (
                down_name.as_str(),
                SafeDType::BF16,
                &[QWEN4_HC_LOWRANK, QWEN4_HC_HIDDEN],
                down_bytes.as_slice(),
            ),
            (
                inj_name.as_str(),
                SafeDType::BF16,
                &[QWEN4_HC_COUNT, QWEN4_HC_HIDDEN],
                inj_bytes.as_slice(),
            ),
            (
                up_name.as_str(),
                SafeDType::BF16,
                &[QWEN4_HC_HIDDEN, QWEN4_HC_LOWRANK],
                up_bytes.as_slice(),
            ),
        ];
        let st_bytes = encode_safetensors_bytes(&entries, None);
        std::fs::write(dir.join("model.safetensors"), st_bytes).unwrap();

        let inspector = RealCheckpointInspector::open(&dir).unwrap();
        let rt = CudaRuntime::new_mock(1, DEFAULT_MOCK_T10_MEM_BYTES);

        // 1. `--dense-quant fp16`: preserves exact FusedFp16 layout with zero quantized tensors.
        let mut s_fp16 = Int8QuantSummary::default();
        let hc_fp16 = load_hc_block(
            &inspector,
            &rt,
            p,
            true,
            DenseQuantMode::Fp16,
            DEFAULT_INT8_SQNR_MIN_DB,
            false,
            0,
            &mut s_fp16,
        )
        .unwrap();
        assert!(matches!(hc_fp16.weights, HcWeightRepr::FusedFp16 { .. }));
        assert_eq!(s_fp16.quantized_tensors, 0);

        // 2. `--dense-quant int8-group128`: quantizes w_down & w_up, keeps w_inj FP16, saves ~3.88 MiB/block!
        let mut s_int8 = Int8QuantSummary::default();
        let hc_int8 = load_hc_block(
            &inspector,
            &rt,
            p,
            true,
            DenseQuantMode::Int8Group128,
            DEFAULT_INT8_SQNR_MIN_DB,
            true,
            0,
            &mut s_int8,
        )
        .unwrap();
        match &hc_int8.weights {
            HcWeightRepr::Split {
                w_down,
                w_inj,
                w_up,
            } => {
                assert!(w_down.is_w8a8());
                assert!(w_up.is_w8a8());
                assert!(w_inj.is_some());
            }
            HcWeightRepr::FusedFp16 { .. } => panic!("expected Split INT8 HC representation"),
        }
        assert_eq!(s_int8.quantized_tensors, 2);
        assert_eq!(s_int8.fp16_fallback_tensors, 0);
        assert!(s_int8.min_sqnr_db_reported() >= DEFAULT_INT8_SQNR_MIN_DB);
        assert!(s_int8.saved_vram_bytes > 3_500_000);

        // 3. Impossible SQNR gate (99 dB) triggers clean FP16 fallback on both projections.
        let mut s_fb = Int8QuantSummary::default();
        let hc_fb = load_hc_block(
            &inspector,
            &rt,
            p,
            true,
            DenseQuantMode::Int8Group128,
            99.0,
            true,
            0,
            &mut s_fb,
        )
        .unwrap();
        match &hc_fb.weights {
            HcWeightRepr::Split { w_down, w_up, .. } => {
                assert!(w_down.is_fp16());
                assert!(w_up.is_fp16());
            }
            HcWeightRepr::FusedFp16 { .. } => panic!("expected Split fallback HC representation"),
        }
        assert_eq!(s_fb.quantized_tensors, 0);
        assert_eq!(s_fb.fp16_fallback_tensors, 2);

        // 4. Compact Int8ActScratch bounds (`<= 16.6 MiB` when active, `48 B` when inactive) +
        //    64 KiB static FP32 `hc_down_partial` + zero-arena-spill M-chunking for wide K.
        let sc_off = crate::models::qwen4::config::allocate_qwen4_int8_act_scratch(&rt, false, false, 4096).unwrap();
        assert_eq!(sc_off.vram_bytes(), 48);
        assert_eq!(sc_off.hc_down_partial.len(), 16);
        assert_eq!(int8_scratch_chunk_rows(sc_off.cap_elems, QWEN4_HC_HIDDEN), 0);
        let sc_w8a16_only = crate::models::qwen4::config::allocate_qwen4_int8_act_scratch(&rt, false, true, 4096).unwrap();
        assert_eq!(sc_w8a16_only.hc_down_partial.len(), 65_536);
        assert_eq!(sc_w8a16_only.cap_elems, 0);
        let sc_on = crate::models::qwen4::config::allocate_qwen4_int8_act_scratch(&rt, true, true, 4096).unwrap();
        assert!(sc_on.vram_bytes() <= 17 * 1024 * 1024);
        assert_eq!(sc_on.hc_down_partial.len(), 65_536);
        assert_eq!(int8_scratch_chunk_rows(sc_on.cap_elems, QWEN4_HC_HIDDEN), 1024);
        let sc_8k = crate::models::qwen4::config::allocate_qwen4_int8_act_scratch(&rt, true, true, 8192).unwrap();
        assert!(sc_8k.vram_bytes() <= 17 * 1024 * 1024);
        assert_eq!(int8_scratch_chunk_rows(sc_8k.cap_elems, QWEN4_HC_HIDDEN), 2048);
        assert_eq!(int8_scratch_chunk_rows(sc_8k.cap_elems, QWEN4_HIDDEN_SIZE), 8192);
        // Verify chunk loop covers exact `7168` tokens (use_hc_sp == false) with zero arena spill.
        let mut covered = 0usize;
        let chunk_8k = int8_scratch_chunk_rows(sc_8k.cap_elems, QWEN4_HC_HIDDEN);
        while covered < 7168 {
            let cm = (7168 - covered).min(chunk_8k);
            assert!(cm * QWEN4_HC_HIDDEN <= sc_8k.cap_elems);
            covered += cm;
        }
        assert_eq!(covered, 7168);
        let mut arena = StaticArena::new(&rt, 64 * 1024 * 1024).unwrap();
        // Decode Graph max (64 x 8192 = 512 KiB) fits directly inside static scratch (`mark == None`).
        let (_, _, m_dec) = acquire_int8_act_ptrs(&sc_on, &mut arena, 64, QWEN4_HC_HIDDEN).unwrap();
        assert!(m_dec.is_none());
        // Direct fallback helper still spills cleanly if ever invoked with `cap_elems == 0`.
        let (_, _, m_fb) = acquire_int8_act_ptrs(&sc_off, &mut arena, 16, QWEN4_HIDDEN_SIZE).unwrap();
        let ck = m_fb.expect("expected arena fallback when static scratch is disabled");
        arena.restore(ck);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn qwen4_turbo_kv_pool_unlock_and_fused_split_tables() {
        use sm75_cuda::DEFAULT_MOCK_T10_MEM_BYTES;

        // Upgrade 4: KV pool takes full `max_fit_blocks` without artificial `wanted` truncation,
        // and `per_seq_blocks` divides by `QWEN4_QSA_PAGE_SIZE * dcp`.
        let per_block = 57_344usize; // NVFP4 + compress4 (~56 KiB/block across 10 QSA layers)
        let budget = 6_700 * 1024 * 1024usize; // ~6.54 GiB reclaimed after INT8
        let (blocks_dcp2, per_seq_dcp2) = compute_kv_pool_blocks(budget, per_block, 131_072, 2);
        assert_eq!(blocks_dcp2, budget / per_block);
        assert_eq!(per_seq_dcp2, 131_072usize.div_ceil(16 * 2));
        assert!(blocks_dcp2 * 16 * 2 > 3_500_000); // > 3.5M NVFP4 KV tokens unlocked!

        // `--max-model-len -1` yields `per_seq_blocks = 0` and full `max_fit_blocks`.
        let (blocks_auto, per_seq_auto) = compute_kv_pool_blocks(budget, per_block, -1, 2);
        assert_eq!(blocks_auto, blocks_dcp2);
        assert_eq!(per_seq_auto, 0);

        // Tiny budget still respects `.max(16)` safety lower bound.
        let (blocks_min, _) = compute_kv_pool_blocks(0, per_block, 131_072, 1);
        assert_eq!(blocks_min, 16);

        // Upgrade 3: FusedSplit2Table (GDN qkvz 2048+1024) & FusedSplit3Table (QSA qkv 2048+256+256)
        // both use pure 128-bit `uint4`-aligned `unit_cols` on TP4!
        let rt = CudaRuntime::new_mock(1, DEFAULT_MOCK_T10_MEM_BYTES);
        let gdn_tbl = FusedSplit2Table::allocate(&rt, 128, 2048, 1024).unwrap();
        assert_eq!(gdn_tbl.unit_cols, 1024);
        assert_eq!(gdn_tbl.u0, 2);
        assert_eq!(gdn_tbl.u1, 1);
        assert_eq!(gdn_tbl.unit_cols % 8, 0);

        let qsa_tbl = FusedSplit3Table::allocate(&rt, 128, 2048, 256, 256).unwrap();
        assert_eq!(qsa_tbl.unit_cols, 256);
        assert_eq!(qsa_tbl.u0, 8);
        assert_eq!(qsa_tbl.u1, 1);
        assert_eq!(qsa_tbl.u2, 1);
        assert_eq!(qsa_tbl.unit_cols % 8, 0);
    }

    #[test]
    fn sk_locks_gate_enables_stream_k_strictly_up_to_m_256() {
        let mut dummy = 0i32;
        let ptr = &mut dummy as *mut i32;
        assert_eq!(sk_locks_for_m(ptr, 1), ptr);
        assert_eq!(sk_locks_for_m(ptr, 64), ptr);
        assert_eq!(sk_locks_for_m(ptr, 256), ptr);
        assert!(sk_locks_for_m(ptr, 257).is_null());
        assert!(sk_locks_for_m(ptr, 1024).is_null());
        assert!(sk_locks_for_m(ptr, 4096).is_null());
    }

    #[test]
    fn pool3_gpu_checkpoint_bank_enforces_max_slots_single_alloc_and_preserves_kv_gate() {
        let rt = CudaRuntime::new_mock(1, DEFAULT_MOCK_T10_MEM_BYTES);
        let stream = rt.create_stream().unwrap();
        let mut bank = Pool3GpuCheckpointBank::new(2, 4, 256, true, 4, 4);
        assert_eq!(bank.capacity_slots(), 0);
        assert!(!bank.has_committed(0, 64));

        // Single-shot fixed allocation for `max_slots = 4` (never reallocates / double-buffers).
        bank.ensure_slot(&rt, &stream, 2).unwrap();
        assert_eq!(bank.capacity_slots(), 4);
        assert_eq!(bank.gdn_ssm().len(), 2);
        assert_eq!(bank.gdn_conv().len(), 2);
        assert!(bank.ple_conv().is_some());

        // Strict upper-bound guard rejects `ckpt_slot >= max_slots`.
        assert!(bank.ensure_slot(&rt, &stream, 4).is_err());
        assert!(bank.ensure_slot(&rt, &stream, 15).is_err());

        bank.mark_committed(2, 4096);
        assert!(bank.has_committed(2, 4096));
        assert!(bank.has_committed(2, -1));
        assert!(!bank.has_committed(2, 8192));

        bank.evict(2);
        assert!(!bank.has_committed(2, 4096));

        // Verify Qwen4 TP4 Pool3 pre-deduction (~248 MiB for 16 slots) still leaves >= 3.2M NVFP4 KV tokens.
        let pool3_bytes = Pool3GpuCheckpointBank::bytes_for_slots(
            30,
            8,
            2048,
            true,
            DEFAULT_QWEN4_POOL3_MAX_SLOTS,
        );
        assert!(pool3_bytes > 200 * 1024 * 1024 && pool3_bytes < 270 * 1024 * 1024);
        let per_block_nvfp4 = 10 * (2 * 16 * 144 + 8 * 128 * 2);
        let budget_after_pool3 = (6_700 * 1024 * 1024usize).saturating_sub(pool3_bytes);
        let (blocks, _) = compute_kv_pool_blocks(budget_after_pool3, per_block_nvfp4, -1, 2);
        assert!(blocks * 16 * 2 >= 3_200_000);

        // Verify real Host-RAM D2H spill -> H2D restore (GDN SSM/Conv + PLE Conv) & LRU cap,
        // including PreForward `register_slot_hash` -> `ensure_slot` -> `mark_committed` preserving `block_hash`.
        let mut spill_bank = Pool3GpuCheckpointBank::with_host_spill_cap(2, 1, 16, true, 2, 2);
        spill_bank.register_slot_hash(0, 0xBB01);
        spill_bank.ensure_slot(&rt, &stream, 0).unwrap();
        let ssm_b = spill_bank.gdn_ssm_slot_bytes();
        let conv_b = spill_bank.gdn_conv_slot_bytes();
        let ple_b = spill_bank.ple_conv_slot_bytes();
        let pat_ssm: Vec<u8> = (0..ssm_b).map(|i| ((i * 11 + 1) & 0xFF) as u8).collect();
        let pat_conv: Vec<u8> = (0..conv_b).map(|i| ((i * 5 + 9) & 0xFF) as u8).collect();
        let pat_ple: Vec<u8> = (0..ple_b).map(|i| ((i * 3 + 7) & 0xFF) as u8).collect();
        unsafe {
            rt.memcpy_h2d_async(spill_bank.gdn_ssm()[0].raw_mut_ptr(), &pat_ssm, &stream)
                .unwrap();
            rt.memcpy_h2d_async(spill_bank.gdn_conv()[0].raw_mut_ptr(), &pat_conv, &stream)
                .unwrap();
            rt.memcpy_h2d_async(
                spill_bank.ple_conv().unwrap().raw_mut_ptr(),
                &pat_ple,
                &stream,
            )
            .unwrap();
        }
        spill_bank.mark_committed(0, 4096);
        assert!(spill_bank.gpu_slot_matches_hash(0, 0xBB01));
        // Unoccupied slot 1 must NOT spill garbage.
        assert!(!spill_bank
            .spill_slot_to_host(&rt, &stream, Some(0xDEAD), 1)
            .unwrap());
        assert!(!spill_bank.has_host_spill(0xDEAD));
        // Occupied slot 0 spills to host RAM cleanly.
        assert!(spill_bank
            .spill_slot_to_host(&rt, &stream, Some(0xBB01), 0)
            .unwrap());
        assert!(!spill_bank.has_committed(0, -1));
        assert!(spill_bank.has_host_spill(0xBB01));

        // Restore into GPU slot 1 and verify bit-exact GDN SSM/Conv + PLE Conv.
        assert!(spill_bank
            .restore_host_to_gpu_slot(&rt, &stream, Some(0xBB01), 1)
            .unwrap());
        assert!(spill_bank.gpu_slot_matches_hash(1, 0xBB01));
        assert!(spill_bank.has_committed(1, 4096));
        let mut got_ssm = vec![0u8; ssm_b];
        let mut got_conv = vec![0u8; conv_b];
        let mut got_ple = vec![0u8; ple_b];
        unsafe {
            let s_src = (spill_bank.gdn_ssm()[0].as_ptr() as *const u8).add(ssm_b) as *const c_void;
            let c_src = (spill_bank.gdn_conv()[0].as_ptr() as *const u8).add(conv_b) as *const c_void;
            let p_src = (spill_bank.ple_conv().unwrap().as_ptr() as *const u8).add(ple_b)
                as *const c_void;
            rt.memcpy_d2h_async(&mut got_ssm, s_src, &stream).unwrap();
            rt.memcpy_d2h_async(&mut got_conv, c_src, &stream).unwrap();
            rt.memcpy_d2h_async(&mut got_ple, p_src, &stream).unwrap();
        }
        assert_eq!(got_ssm, pat_ssm);
        assert_eq!(got_conv, pat_conv);
        assert_eq!(got_ple, pat_ple);

        // LRU cap = 2 evicts oldest when 3rd hash spills.
        spill_bank.mark_committed_with_hash(0, 8192, Some(0xBB02));
        spill_bank
            .spill_slot_to_host(&rt, &stream, Some(0xBB02), 0)
            .unwrap();
        spill_bank.mark_committed_with_hash(0, 12288, Some(0xBB03));
        spill_bank
            .spill_slot_to_host(&rt, &stream, Some(0xBB03), 0)
            .unwrap();
        assert_eq!(spill_bank.host_spill_len(), 2);
        assert!(!spill_bank.has_host_spill(0xBB01));
        assert!(spill_bank.has_host_spill(0xBB02));
        assert!(spill_bank.has_host_spill(0xBB03));
    }

    #[test]
    fn tp_multi_rank_kv_dma_offsets_are_strictly_disjoint_and_bounds_checked() {
        let payload = 66_560usize; // Qwen4 TP4 NVFP4 + compK payload per rank
        let total_tp4 = payload * 4;
        for r in 0..4 {
            let off = compute_rank_kv_dma_offset(r, 4, payload, total_tp4).unwrap();
            assert_eq!(off, r * payload);
        }
        // Single-rank world always starts at offset 0.
        assert_eq!(compute_rank_kv_dma_offset(0, 1, payload, payload).unwrap(), 0);
        // Reject undersized host buffer on rank 3 to prevent out-of-bounds DMA / overwrite.
        assert!(compute_rank_kv_dma_offset(3, 4, payload, payload * 3).is_err());
        assert!(compute_rank_kv_dma_offset(1, 4, payload, payload).is_err());
    }

    #[test]
    fn qwen4_fp8_moe_layer_loads_int8_group128_and_promotes_sqnr_failures_to_fp16() {
        use std::collections::BTreeMap;
        use std::fs;
        use std::time::{SystemTime, UNIX_EPOCH};

        let ts = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("sm75_qwen4_fp8_moe_test_{ts}"));
        fs::create_dir_all(&dir).unwrap();

        let mut header = serde_json::Map::new();
        let mut blob: Vec<u8> = Vec::new();
        let mut push_tensor = |name: &str, dtype: &str, shape: &[usize], bytes: &[u8]| {
            let start = blob.len();
            blob.extend_from_slice(bytes);
            let end = blob.len();
            header.insert(
                name.to_string(),
                serde_json::json!({
                    "dtype": dtype,
                    "shape": shape,
                    "data_offsets": [start, end],
                }),
            );
        };

        let f16_zeros = |n: usize| vec![0u8; n * 2];
        push_tensor("model.layers.0.mlp.gate.weight", "F16", &[256, 2048], &f16_zeros(256 * 2048));
        push_tensor("model.layers.0.mlp.shared_expert_gate.weight", "F16", &[1, 2048], &f16_zeros(2048));
        push_tensor("model.layers.0.mlp.shared_expert.gate_proj.weight", "F16", &[128, 2048], &f16_zeros(128 * 2048));
        push_tensor("model.layers.0.mlp.shared_expert.up_proj.weight", "F16", &[128, 2048], &f16_zeros(128 * 2048));
        push_tensor("model.layers.0.mlp.shared_expert.down_proj.weight", "F16", &[2048, 128], &f16_zeros(2048 * 128));

        // 2 local FP8 128x128 block-scaled experts (`local_inter = 128`, `H = 2048`).
        for e in 0..2usize {
            let w_gu = vec![0x38u8; 128 * 2048]; // FP8 E4M3 1.0
            let s_gu: Vec<u8> = vec![0.25f32; 1 * 16]
                .into_iter()
                .flat_map(|v| v.to_le_bytes())
                .collect();
            let w_dn = vec![0x38u8; 2048 * 128];
            let s_dn: Vec<u8> = vec![0.25f32; 16 * 1]
                .into_iter()
                .flat_map(|v| v.to_le_bytes())
                .collect();
            let ep = format!("model.layers.0.mlp.experts.{e}");
            push_tensor(&format!("{ep}.gate_proj.weight"), "F8_E4M3", &[128, 2048], &w_gu);
            push_tensor(&format!("{ep}.gate_proj.weight_scale_inv"), "F32", &[1, 16], &s_gu);
            push_tensor(&format!("{ep}.up_proj.weight"), "F8_E4M3", &[128, 2048], &w_gu);
            push_tensor(&format!("{ep}.up_proj.weight_scale_inv"), "F32", &[1, 16], &s_gu);
            push_tensor(&format!("{ep}.down_proj.weight"), "F8_E4M3", &[2048, 128], &w_dn);
            push_tensor(&format!("{ep}.down_proj.weight_scale_inv"), "F32", &[16, 1], &s_dn);
        }

        let header_bytes = serde_json::to_vec(&serde_json::Value::Object(header)).unwrap();
        let mut st_bytes = Vec::with_capacity(8 + header_bytes.len() + blob.len());
        st_bytes.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        st_bytes.extend_from_slice(&header_bytes);
        st_bytes.extend_from_slice(&blob);
        fs::write(dir.join("model.safetensors"), &st_bytes).unwrap();
        let _ = BTreeMap::<String, String>::new();

        let inspector = RealCheckpointInspector::open(&dir).unwrap();
        let rt = CudaRuntime::new_mock(1, DEFAULT_MOCK_T10_MEM_BYTES);
        let mut summary = Int8QuantSummary::default();
        let mut native_fp8_dense = HashMap::new();
        let moe = load_moe_fp8_layer(
            &inspector,
            &rt,
            "model.layers.0.mlp.",
            0,
            0,
            2,
            0,
            128,
            0,
            128,
            (128, 128),
            DenseQuantMode::Int8Group128,
            35.0,
            true,
            false,
            0,
            &mut native_fp8_dense,
            &mut summary,
            None,
        )
        .unwrap();

        match &moe.routed {
            MoeRoutedExperts::Int8Group128 {
                w13_bs_humming,
                w2_qweight,
                fallback_w13_fp16,
                fallback_w2_fp16,
                w2_fp16_only,
                ..
            } => {
                assert!(*w13_bs_humming);
                assert!(w2_qweight.is_some());
                assert!(fallback_w13_fp16.is_empty());
                assert!(fallback_w2_fp16.is_empty());
                assert!(w2_fp16_only.is_none());
            }
            MoeRoutedExperts::Nvfp4 { .. } => panic!("expected Int8Group128 routed experts"),
        }
        assert!(summary.quantized_tensors >= 4);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn cpu_kv_offload_store_commit_saved_and_restored_roundtrip() {
        let rt = CudaRuntime::new_mock(1, DEFAULT_MOCK_T10_MEM_BYTES);
        let slot_bytes = 64 * 1024;
        let store = CpuKvOffloadStore::new(&rt, slot_bytes * 4, slot_bytes).unwrap();
        let hash = 0xDEAD_BEEF_CAFE_0001u64;
        let (slot_ref, _evicted) = store.reserve_slot(hash, slot_bytes).unwrap();
        assert!(slot_ref.host_ptr_addr != 0);
        store.commit_saved_slot(hash, slot_bytes).unwrap();
        assert!(store.contains(hash));
        assert!(store.commit_restored_slot(hash, slot_bytes).unwrap());
        let stats = store.stats();
        assert_eq!(stats.saved_blocks_total, 1);
        assert_eq!(stats.restored_blocks_total, 1);
    }

    #[test]
    fn qwen4_dcp1_dcp2_dcp4_logical_block_mapping_and_comp_page_alignment() {
        assert_eq!(q4_logical_page_size(1), 16);
        assert_eq!(q4_logical_page_size(2), 32);
        assert_eq!(q4_logical_page_size(4), 64);

        // Non-contiguous physical blocks covering up to 32 logical blocks (384/16 = 24 at DCP=1).
        let bt: Vec<i32> = (0..32).map(|i| 100 + i * 7).collect();
        for dcp in [1usize, 2, 4] {
            let lps = q4_logical_page_size(dcp);
            let comp_page_size = lps / QWEN4_QSA_COMPRESS_RATIO;
            let total_tokens = 5 * lps + 13;
            let req_blocks = total_tokens.div_ceil(lps);
            let active_bt = &bt[..req_blocks];

            for pos in 0..total_tokens {
                let expected_blk_idx = pos / lps;
                let expected_phys = active_bt[expected_blk_idx] as i64;
                let expected_off = ((pos / dcp) % QWEN4_QSA_PAGE_SIZE) as i64;
                // 1:1 alignment between KV logical block and compressed-4 QSA indexer page!
                assert_eq!((pos / QWEN4_QSA_COMPRESS_RATIO) / comp_page_size, expected_blk_idx);

                let mut owners = 0usize;
                for rank in 0..dcp {
                    let g_slot = if dcp == 1 {
                        expected_phys * (QWEN4_QSA_PAGE_SIZE as i64) + expected_off
                    } else {
                        -999
                    };
                    let slot = compute_q4_dcp_slot(dcp, rank, active_bt, pos as i32, g_slot);
                    if pos % dcp == rank {
                        owners += 1;
                        assert_eq!(
                            slot,
                            expected_phys * (QWEN4_QSA_PAGE_SIZE as i64) + expected_off,
                            "dcp={dcp} rank={rank} pos={pos}"
                        );
                        assert_eq!(slot / (QWEN4_QSA_PAGE_SIZE as i64), expected_phys);
                    } else {
                        assert_eq!(slot, -1, "non-owning rank must skip store");
                    }
                }
                assert_eq!(owners, 1, "each logical pos must map to exactly 1 DCP rank");
            }

            // CLI-20 -> CLI-08 shared prefix boundary check at 384 tokens (12 blocks at DCP=2, 6 at DCP=4):
            // prefix occupies bt[0..prefix_blks], first private token at pos=384 MUST land in bt[prefix_blks]!
            let prefix_blks = 384 / lps;
            let mut prefix_bt = bt[..prefix_blks].to_vec();
            prefix_bt.push(999); // private block allocated for suffix
            let suffix_slot = compute_q4_dcp_slot(
                dcp,
                0,
                &prefix_bt,
                384,
                999 * (QWEN4_QSA_PAGE_SIZE as i64),
            );
            assert_eq!(suffix_slot, 999 * (QWEN4_QSA_PAGE_SIZE as i64));

            // Out-of-bounds pos, negative pos, and negative physical block ID all safely yield -1.
            assert_eq!(
                compute_q4_dcp_slot(dcp, 0, active_bt, (req_blocks * lps) as i32, -1),
                -1
            );
            assert_eq!(compute_q4_dcp_slot(dcp, 0, active_bt, -1, 123), -1);
            if dcp > 1 {
                let bad_bt = [-1i32; 4];
                assert_eq!(compute_q4_dcp_slot(dcp, 0, &bad_bt, 0, 123), -1);
            }
        }
    }

    #[test]
    fn qwen4_pool3_restore_slot_isolation_and_multichunk_preservation() {
        let rt = CudaRuntime::new_mock(1, DEFAULT_MOCK_T10_MEM_BYTES);
        let stream = rt.create_stream().unwrap();

        // 1. Guard logic: restore only when switching slot owner at matching checkpoint boundary.
        assert!(should_restore_pool3_in_forward_step(Some(10), 11, 384, 2, 384, true));
        assert!(should_restore_pool3_in_forward_step(None, 11, 384, 2, -1, true));
        // Same seq_id (after PreForward Restore OR multi-chunk prefill continuation) must NOT re-restore/wipe!
        assert!(!should_restore_pool3_in_forward_step(Some(11), 11, 384, 2, 384, true));
        assert!(!should_restore_pool3_in_forward_step(Some(11), 11, 4480, 5, 8576, true));
        // Forward-export ckpt_slot (ckpt_offset > start_pos) must NOT be mistaken for a restore source!
        assert!(!should_restore_pool3_in_forward_step(Some(10), 11, 384, 5, 4480, true));
        // start_pos == 0 or uncommitted slot -> never restore.
        assert!(!should_restore_pool3_in_forward_step(Some(10), 11, 0, 2, 0, true));
        assert!(!should_restore_pool3_in_forward_step(Some(10), 11, 384, 2, 384, false));

        // 2. Host tracking + GPU raw_k_ring isolation across 2 sequence slots.
        let max_slots = 2usize;
        let idx_dim = 128usize;
        let ring_slot_bytes = QWEN4_QSA_RING_CAP * idx_dim * 2;
        let ring_buf = rt.alloc_device(max_slots * ring_slot_bytes).unwrap();
        let canary = vec![0xABu8; max_slots * ring_slot_bytes];
        unsafe {
            rt.memcpy_h2d_async(ring_buf.raw_mut_ptr(), &canary, &stream)
                .unwrap();
        }
        let dummy_kv = || rt.alloc_device(64).unwrap();
        let qsa_pools = vec![QsaPagedKvPool {
            k_cache: dummy_kv(),
            v_cache: dummy_kv(),
            compressed_k_cache: None,
            raw_k_ring: Some(ring_buf),
            d_v_scales_fp8: None,
            idx_dim,
        }];

        let mut slot_owner = vec![Some(10u64), Some(20u64)];
        let mut slot_uploaded_bt_len = vec![12usize, 8usize];
        let mut t0 = BoundedPenaltyTracker::new(MAX_GPU_PENALTY_LEN);
        for tok in [101u32, 102, 103] {
            t0.insert(tok);
        }
        let mut t1 = BoundedPenaltyTracker::new(MAX_GPU_PENALTY_LEN);
        t1.insert(201u32);
        let mut seq_seen_tokens = vec![t0, t1];

        // Restore new request seq_id=11 onto slot 0.
        unsafe {
            zero_qsa_raw_k_rings_for_slot(&rt, &stream, &qsa_pools, 0).unwrap();
        }
        clear_slot_host_tracking(
            &mut slot_owner,
            &mut slot_uploaded_bt_len,
            &mut seq_seen_tokens,
            0,
            11,
        );
        stream.synchronize().unwrap();

        // Slot 0 is completely clean and forces full block_table upload.
        assert_eq!(slot_owner[0], Some(11));
        assert_eq!(slot_uploaded_bt_len[0], 0);
        assert!(seq_seen_tokens[0].is_empty());
        let cached_row = [10i32, 11, 12, 13];
        assert_eq!(
            compute_block_table_upload_span(&[10, 11, 12, 55], &cached_row, 4, slot_uploaded_bt_len[0]),
            (0, 4)
        );

        let mut got_ring = vec![0u8; max_slots * ring_slot_bytes];
        unsafe {
            rt.memcpy_d2h_async(
                &mut got_ring,
                qsa_pools[0].raw_k_ring.as_ref().unwrap().as_ptr(),
                &stream,
            )
            .unwrap();
        }
        stream.synchronize().unwrap();
        assert!(got_ring[..ring_slot_bytes].iter().all(|&b| b == 0));
        // Sibling slot 1 must remain completely untouched.
        assert!(got_ring[ring_slot_bytes..].iter().all(|&b| b == 0xAB));
        assert_eq!(slot_owner[1], Some(20));
        assert_eq!(slot_uploaded_bt_len[1], 8);
        assert!(seq_seen_tokens[1].contains(&201));
    }

    #[test]
    fn qwen4_logprobs_true_false_greedy_parity_and_nan_safety() {
        let sync = TpSyncState::new(4);
        // Include NaN, ties across ranks (smaller global ID must win), and negative logits.
        let shards: [[f32; 4]; 4] = [
            [f32::NAN, 3.5, -1.0, 2.0],
            [3.5, 1.0, f32::NEG_INFINITY, 0.5],
            [2.5, 3.5, -0.25, f32::NAN],
            [-4.0, 3.0, 1.5, 0.0],
        ];
        let mut handles = Vec::new();
        for rank in 0..4usize {
            let s = Arc::clone(&sync);
            let row = shards[rank];
            handles.push(std::thread::spawn(move || {
                // Path A: logprobs=false greedy argmax (skip NaN, tie-break by smallest global id).
                let mut best_id = 0u32;
                let mut best_v = f32::NEG_INFINITY;
                for (j, &v) in row.iter().enumerate() {
                    let gid = (rank * 4 + j) as u32;
                    if !v.is_nan() && (v > best_v || (v == best_v && gid < best_id)) {
                        best_v = v;
                        best_id = gid;
                    }
                }
                let greedy_no_lp = s.reduce_vocab_argmax_batch(rank as u32, &[best_id], &[best_v]);

                // Path B: logprobs=true top-K merge + greedy pick + LSE.
                let mut pairs: Vec<(u32, f32)> = row
                    .iter()
                    .enumerate()
                    .map(|(j, &v)| {
                        (
                            (rank * 4 + j) as u32,
                            if v.is_nan() { f32::NEG_INFINITY } else { v },
                        )
                    })
                    .collect();
                pairs.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                let lids: Vec<u32> = pairs.iter().map(|p| p.0).collect();
                let lvals: Vec<f32> = pairs.iter().map(|p| p.1).collect();
                let lmax = lvals[0];
                let lsum: f32 = lvals
                    .iter()
                    .filter(|v| v.is_finite())
                    .map(|&v| (v - lmax).exp())
                    .sum();
                let (m_ids, m_vals) = s.merge_vocab_topk_batch(rank as u32, &lids, &lvals, 1, 4);
                let log_z = s.reduce_vocab_lse_batch(rank as u32, &[lmax], &[lsum]);

                assert_eq!(greedy_no_lp[0], 1); // rank 0 idx 1 (3.5) beats rank 1 idx 0 (id=4) & rank 2 idx 1 (id=9)
                assert_eq!(m_ids[0], greedy_no_lp[0]);
                let entry = build_token_logprob_entry(&m_ids, &m_vals, 4, 0, m_ids[0], log_z[0], 4);
                assert_eq!(entry.token_id, greedy_no_lp[0]);
                assert!(entry.logprob.is_finite() && entry.logprob <= 0.0);
                assert!(entry.top_logprobs.iter().all(|&(_, lp)| lp.is_finite() && lp <= 0.0));
            }));
        }
        for h in handles {
            h.join().unwrap();
        }

        // `sample_from_candidates` must NEVER select a NaN candidate under greedy or stochastic sampling!
        let nan_cands = [(99i32, f32::NAN), (42, 3.25), (7, 1.0)];
        let greedy_sp = SamplingParams {
            temperature: 0.0,
            ..Default::default()
        };
        assert_eq!(sample_from_candidates(&nan_cands, &greedy_sp, 123).0, 42);
        let stoch_sp = SamplingParams {
            temperature: 0.8,
            top_p: 0.95,
            top_k: 20,
            ..Default::default()
        };
        let (picked, prob) = sample_from_candidates(&nan_cands, &stoch_sp, 456);
        assert!(picked == 42 || picked == 7);
        assert!(prob.is_finite() && prob > 0.0 && prob <= 1.0);

        // Tied +inf candidates under stochastic sampling yield finite probability and valid +inf token.
        let inf_cands = [(10i32, f32::INFINITY), (20, f32::INFINITY), (30, 5.0)];
        let (inf_tok, inf_p) = sample_from_candidates(&inf_cands, &stoch_sp, 789);
        assert!(inf_tok == 10 || inf_tok == 20);
        assert!((inf_p - 0.5).abs() < 1e-6);

        // Out-of-bounds build_token_logprob_entry returns safe finite -100.0 without panicking.
        let oob = build_token_logprob_entry(&[], &[], 0, 0, 5, 1.0, 4);
        assert_eq!(oob.token_id, 5);
        assert_eq!(oob.logprob, -100.0f32);
        assert!(oob.top_logprobs.is_empty());
    }

    #[test]
    fn tp_scaled_skinny_vec4_guard_prevents_22gb_tp2_oom_and_enables_16gb_tp4() {
        let gib = 1024 * 1024 * 1024usize;
        // 22 GiB 2080Ti TP=2: free ~21 GiB, est_base ~10.25 GiB, est_vec4 ~8.6 GiB -> remaining ~2.15 GiB < 4 GiB => FALSE!
        let est_vec4_tp2 = (86 * gib) / 10;
        assert!(!should_enable_skinny_vec4(21 * gib, est_vec4_tp2, 2));

        // 16 GiB Tesla T10 TP=4: free ~15.5 GiB, est_base ~5.34 GiB, est_vec4 ~4.3 GiB -> remaining ~5.86 GiB >= 4 GiB => TRUE!
        let est_vec4_tp4 = (43 * gib) / 10;
        assert!(should_enable_skinny_vec4((155 * gib) / 10, est_vec4_tp4, 4));

        // 11 GiB 2080Ti TP=4: free ~10.2 GiB, est_base ~5.34 GiB, est_vec4 ~4.3 GiB -> remaining ~0.56 GiB < 4 GiB => FALSE!
        assert!(!should_enable_skinny_vec4((102 * gib) / 10, est_vec4_tp4, 4));
    }

    #[test]
    fn prefill_arena_auto_sizing_eliminates_moe_2chunk_split_at_4096_and_5120() {
        let mib = 1024 * 1024usize;
        let gib = 1024 * mib;
        let min_kv_floor = gib; // 1 GiB KV floor

        // 16 GiB Tesla T10 after weights (~9.5 GiB free): auto lifts 512 MiB cap safely.
        let arena_4096 = resolve_prefill_arena_bytes(4096, 9500 * mib, min_kv_floor, Some("auto"));
        let arena_5120 = resolve_prefill_arena_bytes(5120, 9500 * mib, min_kv_floor, None);
        assert!(arena_4096 >= 640 * mib && arena_4096 <= 768 * mib);
        assert!(arena_5120 >= 700 * mib && arena_5120 <= 768 * mib);

        // Explicit SM75_PREFILL_WS_MB override respected and clamped to KV floor safety bound.
        assert_eq!(
            resolve_prefill_arena_bytes(4096, 9500 * mib, min_kv_floor, Some("600")),
            600 * mib
        );
        // Tight VRAM (1.25 GiB free with 1 GiB KV floor): never crowds out KV floor!
        let arena_tight = resolve_prefill_arena_bytes(5120, 1280 * mib, min_kv_floor, Some("auto"));
        assert!(arena_tight <= 256 * mib && arena_tight >= 128 * mib);

        // Verify ZERO 2-chunk MoE split for T=4096 and T=5120 (both NVFP4 and FP8-INT8)!
        for total_tokens in [4096usize, 5120usize] {
            let arena_cap =
                resolve_prefill_arena_bytes(total_tokens, 9500 * mib, min_kv_floor, Some("auto"));
            // Fixed transformer step allocations (`hc_streams` + `block_in/out` + `local_attn/mlp` + `ple_prefetch`).
            let fixed_step = total_tokens * (QWEN4_HC_HIDDEN + 5 * QWEN4_HIDDEN_SIZE + QWEN4_HC_COUNT) * 2
                + 16 * mib;
            let avail_bytes = arena_cap.saturating_sub(fixed_step);
            let top_k = 8usize;
            let ep = 4usize;
            let local_inter = 512usize;
            let shared_inter = 256usize;
            let full_routes = total_tokens * top_k;
            let full_compact_cap = ((full_routes / ep) * 2 + 512).min(full_routes);
            let per_tok_fixed = (257 + 3 * shared_inter + QWEN4_HIDDEN_SIZE) * 2 + top_k * 16;

            // NVFP4 MoE (d_w2_out aliases d_a_compact)
            let nvfp4_per_cmp = (QWEN4_HIDDEN_SIZE + 2 * local_inter + local_inter) * 2 + 16;
            let nvfp4_est = total_tokens * per_tok_fixed + full_compact_cap * nvfp4_per_cmp + 64 * 64 * 8;
            assert!(
                nvfp4_est <= avail_bytes,
                "NVFP4 T={total_tokens} est={} > avail={}",
                nvfp4_est,
                avail_bytes
            );

            // FP8-INT8 MoE (d_w2_out aliases d_a_compact, d_act skipped, d_act_q/s reuse d_a_q/s, d_w2_raw skipped)
            let i8_per_cmp = (QWEN4_HIDDEN_SIZE + 2 * local_inter) * 2 + 16 + QWEN4_HIDDEN_SIZE + 128;
            let i8_est = total_tokens * per_tok_fixed + full_compact_cap * i8_per_cmp + 64 * 64 * 8;
            assert!(
                i8_est <= avail_bytes,
                "FP8-INT8 T={total_tokens} est={} > avail={}",
                i8_est,
                avail_bytes
            );
        }
    }

    #[test]
    fn qwen4_cublaslt_dense_proj_filter_covers_qkv_o_shared_gdn_and_excludes_locked_layers() {
        assert!(is_qwen4_cublaslt_dense_proj("model.layers.0.linear_attn.in_proj_qkvz.weight"));
        assert!(is_qwen4_cublaslt_dense_proj("model.layers.0.linear_attn.out_proj.weight"));
        assert!(is_qwen4_cublaslt_dense_proj("model.layers.3.self_attn.qkv_proj.weight"));
        assert!(is_qwen4_cublaslt_dense_proj("model.layers.3.self_attn.o_proj.weight"));
        assert!(is_qwen4_cublaslt_dense_proj("model.layers.0.mlp.shared_expert.gate_up_proj.weight"));
        assert!(is_qwen4_cublaslt_dense_proj("model.layers.0.mlp.shared_expert.down_proj.weight"));

        assert!(!is_qwen4_cublaslt_dense_proj("model.layers.0.attn_hyper_connection.input_mix_weight_down.weight"));
        assert!(!is_qwen4_cublaslt_dense_proj("model.layers.3.self_attn.index_qk_proj.weight"));
        assert!(!is_qwen4_cublaslt_dense_proj("model.layers.0.mlp.gate.weight"));
        assert!(!is_qwen4_cublaslt_dense_proj("model.layers.0.mlp.shared_expert_gate.weight"));
        assert!(!is_qwen4_cublaslt_dense_proj("model.embed_tokens.weight"));
        assert!(!is_qwen4_cublaslt_dense_proj("lm_head.weight"));
    }

    #[test]
    fn qsa_causal_indexer_step1_guard_and_compress_ratio_bounds() {
        assert!(is_strict_step1_vis_slice(&[]));
        assert!(is_strict_step1_vis_slice(&[2052]));
        assert!(is_strict_step1_vis_slice(&[2052, 2053, 2054, 2055, 2056]));
        assert!(!is_strict_step1_vis_slice(&[2052, 2053, 2055]));
        assert!(!is_strict_step1_vis_slice(&[2052, 2052]));
        assert!(!is_strict_step1_vis_slice(&[2055, 2054]));

        // Verify token-level `q_start_tok = vis[0]` with `compress_ratio = 4` covers every
        // visible block `[0 .. vis[qi]/4)` without ever dropping a visible block!
        let r = QWEN4_QSA_COMPRESS_RATIO as i32;
        for q_start_tok in 2048..=2055 {
            for qi in 0..64 {
                let vis = q_start_tok + qi;
                let vis_blk = vis / r;
                let max_k_computed = (q_start_tok + qi) / r;
                assert!(max_k_computed >= vis_blk - 1);
            }
        }
    }

    #[test]
    fn gate3_pingpong_plan_supports_mid_ckpt_and_qsa_union_group_avoids_long_explosion() {
        // 1. Gate 3 Iteration 3: 3-MB Single-Stream HC-SP splits (`prefer_3mb = true`) +
        //    2-MB Full-Token AR fallback (`prefer_3mb = false`, `T in 1024..1536`, `C=2`)!
        //    Case A: `T = 5120`, 3-MB 64-aligned `[1664, 1728, 1728]` (all multiples of 64 & TP=4).
        let sp_5120 =
            plan_prefill_pingpong_split(5120, 1, 4, true, &[0, 5120], &[-1], &[-1]).unwrap();
        assert!(!sp_5120.is_seq_split);
        assert_eq!(sp_5120.mbs.len(), 3);
        assert_eq!(
            sp_5120.mbs.iter().map(|m| m.tok_len).collect::<Vec<_>>(),
            vec![1664, 1728, 1728]
        );
        assert_eq!(sp_5120.mbs.iter().map(|m| m.tok_len).sum::<usize>(), 5120);

        //    Case B: `T = 3411` (final prefill chunk), 3-MB `[1088, 1152, 1171]` (`t0,t1 % 64 == 0`).
        let sp_3411 =
            plan_prefill_pingpong_split(3411, 1, 4, true, &[0, 3411], &[2048], &[5]).unwrap();
        assert_eq!(
            sp_3411.mbs.iter().map(|m| m.tok_len).collect::<Vec<_>>(),
            vec![1088, 1152, 1171]
        );
        assert_eq!(sp_3411.mbs[1].mid_ckpt_rel, vec![960]);
        assert_eq!(sp_3411.mbs[1].mid_ckpt_slot, vec![5]);
        assert_eq!(sp_3411.mbs[1].mid_ckpt_rel[0] % 64, 0);

        //    Case C: `T = 4273`, mid-ckpt lands on `t0 = 1408` -> nudges `t0` to `1472`!
        let sp_eq1 =
            plan_prefill_pingpong_split(4273, 1, 4, true, &[0, 4273], &[1408], &[3]).unwrap();
        assert_eq!(sp_eq1.mbs[0].tok_len, 1472);
        assert_eq!(sp_eq1.mbs[1].tok_len, 1344);
        assert_eq!(sp_eq1.mbs[2].tok_len, 1457);
        assert_eq!(sp_eq1.mbs[0].mid_ckpt_rel, vec![1408]);
        assert_eq!(sp_eq1.mbs[0].mid_ckpt_slot, vec![3]);
        assert!((sp_eq1.mbs[0].mid_ckpt_rel[0] as usize) < sp_eq1.mbs[0].tok_len);

        //    Case D: `T = 4273`, mid-ckpt lands on `t0 + t1 = 2816` -> nudges `t1` to `1472`!
        let sp_eq2 =
            plan_prefill_pingpong_split(4273, 1, 4, true, &[0, 4273], &[2816], &[4]).unwrap();
        assert_eq!(sp_eq2.mbs[0].tok_len, 1408);
        assert_eq!(sp_eq2.mbs[1].tok_len, 1472);
        assert_eq!(sp_eq2.mbs[2].tok_len, 1393);
        assert_eq!(sp_eq2.mbs[1].mid_ckpt_rel, vec![1408]);
        assert_eq!(sp_eq2.mbs[1].mid_ckpt_slot, vec![4]);

        //    Case E: `prefer_3mb = false` (`SM75_PREFILL_HC_SP=0`) -> clean 2-MB `[2560, 2560]`!
        let sp_2mb =
            plan_prefill_pingpong_split(5120, 1, 4, false, &[0, 5120], &[-1], &[-1]).unwrap();
        assert_eq!(sp_2mb.mbs.len(), 2);
        assert_eq!(
            sp_2mb.mbs.iter().map(|m| m.tok_len).collect::<Vec<_>>(),
            vec![2560, 2560]
        );

        //    Case F: `T = 1280` (`1024..1536`) -> clean 2-MB even when `prefer_3mb = true`!
        let sp_1280 =
            plan_prefill_pingpong_split(1280, 1, 4, true, &[0, 1280], &[-1], &[-1]).unwrap();
        assert_eq!(sp_1280.mbs.len(), 2);

        //    Case G: Multi-seq `C=4` (`tp=4` aligned) -> 3-way split; `C=2` -> 2-way split!
        let sp_m4 = plan_prefill_pingpong_split(
            5120,
            4,
            4,
            true,
            &[0, 1280, 2560, 3840, 5120],
            &[512, -1, 640, -1],
            &[1, -1, 2, -1],
        )
        .unwrap();
        assert!(sp_m4.is_seq_split);
        assert_eq!(sp_m4.mbs.len(), 3);
        assert_eq!(sp_m4.mbs[0].tok_len % 4, 0);
        assert_eq!(sp_m4.mbs[1].tok_len % 4, 0);

        let sp_m2 = plan_prefill_pingpong_split(
            4096,
            2,
            4,
            true,
            &[0, 2048, 4096],
            &[512, 1024],
            &[1, 2],
        )
        .unwrap();
        assert_eq!(sp_m2.mbs.len(), 2);

        // 2. Defaults (Contract C-106 v0.2.2.0 + Wave 3 real-GPU topology policy):
        //    - `SM75_PREFILL_HC_SP=auto` -> `switch_full_mesh` (`false` on PHB/NODE -> 2-MB AR;
        //      `true` on PCIe-switch full-mesh -> `p2p_push_*4_fp16`), explicit `"1"`/`"0"` overrides,
        //    - `SM75_PREFILL_HC_UP_FUSED` default OFF,
        //    - `SM75_QSA_PREFILL_UNION_LONG_G` default `1` (`qsa_paged_wmma` fallback above 6144)!
        if std::env::var("SM75_PREFILL_HC_SP").is_err() {
            assert_eq!(env_prefill_hc_sp_mode(), PrefillHcSpMode::Auto);
            assert!(!resolve_prefill_hc_sp_enabled(false));
            assert!(resolve_prefill_hc_sp_enabled(true));
        }
        assert!(resolve_prefill_hc_sp_enabled_with_mode(
            PrefillHcSpMode::Enabled,
            false
        ));
        assert!(!resolve_prefill_hc_sp_enabled_with_mode(
            PrefillHcSpMode::Disabled,
            true
        ));
        assert!(!resolve_prefill_hc_sp_enabled_with_mode(
            PrefillHcSpMode::Auto,
            false
        ));
        assert!(resolve_prefill_hc_sp_enabled_with_mode(
            PrefillHcSpMode::Auto,
            true
        ));
        if std::env::var("SM75_PREFILL_HC_UP_FUSED").is_err() {
            assert!(!env_prefill_hc_up_fused());
        }
        let default_long_g = env_qsa_prefill_union_long_g();
        if std::env::var("SM75_QSA_PREFILL_UNION_LONG_G").is_err() {
            assert_eq!(default_long_g, 1);
        }
        assert_eq!(select_qsa_prefill_union_group(5120, 3069, default_long_g), 8);
        assert_eq!(select_qsa_prefill_union_group(6144, 512, default_long_g), 8);
        assert_eq!(select_qsa_prefill_union_group(5120, 5, default_long_g), 5);
        assert_eq!(select_qsa_prefill_union_group(5120, 1, default_long_g), 1);
        assert_eq!(select_qsa_prefill_union_group(8533, 3413, 1), 1);
        assert_eq!(select_qsa_prefill_union_group(16384, 5120, 1), 1);
        assert_eq!(select_qsa_prefill_union_group(131072, 5120, 1), 1);
        assert_eq!(select_qsa_prefill_union_group(16384, 5120, 2), 2);
        assert_eq!(select_qsa_prefill_union_group(16384, 5120, 4), 4);

        // 3. Exact 3-MB Single-Stream HC-SP Ring Simulation:
        //    Verify `rs_in_flight <= 2`, `ag_in_flight <= 2`, zero ping-pong slot collisions,
        //    strict `HC -> AG -> Compute -> RS -> next HC` ordering, and clean drain for BOTH
        //    `need_final_hc = false` (intermediate chunk) and `need_final_hc = true` (final chunk)!
        struct RingChan {
            ep_ctr: u64,
            slot_busy: [bool; 2],
            pend: [Option<(u64, usize)>; 3],
            max_in_flight: usize,
        }
        impl RingChan {
            fn new() -> Self {
                Self {
                    ep_ctr: 0,
                    slot_busy: [false; 2],
                    pend: [None; 3],
                    max_in_flight: 0,
                }
            }
            fn begin(&mut self, m: usize, tag: usize) {
                self.ep_ctr += 1;
                let slot = (self.ep_ctr as usize) & 1;
                assert!(!self.slot_busy[slot], "slot {slot} collision at ep={}", self.ep_ctr);
                self.slot_busy[slot] = true;
                assert!(self.pend[m].is_none(), "overwrite pending mb {m}");
                self.pend[m] = Some((self.ep_ctr, tag));
                let cnt = self.pend.iter().filter(|x| x.is_some()).count();
                assert!(cnt <= 2, "in-flight {cnt} > 2");
                self.max_in_flight = self.max_in_flight.max(cnt);
            }
            fn finish(&mut self, m: usize) -> usize {
                let (ep, tag) = self.pend[m].take().expect("expected pending epoch");
                let slot = (ep as usize) & 1;
                assert!(self.slot_busy[slot]);
                self.slot_busy[slot] = false;
                tag
            }
        }
        for &need_final_hc in &[false, true] {
            let n_phases = 39usize * 2;
            let n_steps = n_phases * 3;
            let total_hc_steps = if need_final_hc { n_steps + 3 } else { n_steps };
            let mut rs = RingChan::new();
            let mut ag = RingChan::new();
            let mut computed = vec![false; n_steps];
            let mut final_done = [false; 3];

            // Prologue
            ag.begin(0, 0);
            ag.begin(1, 1);
            let mut relayed_ag = Some(ag.finish(0));

            // Main loop
            for s in 0..n_steps {
                let m = s % 3;
                let next_m = (s + 1) % 3;
                let prev1 = (s + 2) % 3;
                let is_attn = (s / 3) % 2 == 0;

                // Step A
                assert_eq!(relayed_ag.take(), Some(s));
                // Step B
                assert!(!computed[s]);
                computed[s] = true;
                // Step C
                if is_attn || need_final_hc || s + 3 < n_steps {
                    rs.begin(m, s);
                }
                // Step D1
                if s + 1 < total_hc_steps {
                    let tgt = ag.finish(next_m);
                    assert_eq!(tgt, s + 1);
                    relayed_ag = Some(tgt);
                }
                // Step D2
                if s == 0 {
                    ag.begin(2, 2);
                } else if rs.pend[prev1].is_some() {
                    let prod = rs.finish(prev1);
                    assert_eq!(prod, s - 1);
                    let next_s = s + 2;
                    if next_s < total_hc_steps {
                        ag.begin(prev1, next_s);
                    }
                }
            }

            if need_final_hc {
                assert_eq!(relayed_ag.take(), Some(n_steps));
                final_done[0] = true;
                assert_eq!(ag.finish(1), n_steps + 1);
                final_done[1] = true;
                assert_eq!(rs.finish(2), n_steps - 1);
                ag.begin(2, n_steps + 2);
                assert_eq!(ag.finish(2), n_steps + 2);
                final_done[2] = true;
                assert_eq!(final_done, [true, true, true]);
            }

            assert!(computed.iter().all(|&c| c));
            assert!(relayed_ag.is_none());
            assert!(rs.pend.iter().all(Option::is_none));
            assert!(ag.pend.iter().all(Option::is_none));
            assert_eq!(rs.slot_busy, [false, false]);
            assert_eq!(ag.slot_busy, [false, false]);
            assert!(rs.max_in_flight <= 2 && ag.max_in_flight <= 2);
        }
    }

    #[test]
    fn c106_v0220_causal_tp4_split_chunk12k_dual_fp16_moe_accum_and_latent_bug_fixes() {
        // 1. Causal-area-balanced TP4 row split (16-row aligned, equal trapezoid work).
        let b0 = compute_causal_area_tp_row_bounds(4096, 0, 4);
        assert_eq!(b0.len(), 5);
        assert_eq!(b0[0], 0);
        assert_eq!(b0[4], 4096);
        assert!(b0.windows(2).all(|w| w[1] >= w[0]));
        assert!(b0[1..4].iter().all(|&x| x % 16 == 0));
        // Rank 0 gets largest share (~2048 rows) because causal rows 0..2048 have half the avg width.
        assert_eq!(b0[1], 2048);
        let b_long = compute_causal_area_tp_row_bounds(4096, 131_072, 4);
        assert_eq!(b_long[0], 0);
        assert_eq!(b_long[4], 4096);
        // At 128K prefix, causal trapezoid is nearly rectangular -> ~1024 rows/rank!
        assert!((b_long[1] as isize - 1024).abs() <= 32);

        // 2. Chunk-12288 arena sizing & config `prefill_chunk_12k_mode` priority (QA-N P1-2).
        let mib = 1024 * 1024usize;
        let gib = 1024 * mib;
        let a12k = resolve_prefill_arena_bytes(12_288, 9500 * mib, gib, Some("auto"));
        assert_eq!(a12k, 800 * mib);
        // Tight VRAM still clamps safely below 800 MiB via `safe_max`.
        let a12k_tight = resolve_prefill_arena_bytes(12_288, 1600 * mib, gib, Some("auto"));
        assert_eq!(a12k_tight, 576 * mib);
        assert!(!resolve_prefill_chunk_12k_enabled_with_env(
            "0",
            PrefillChunk12kMode::Enabled,
            4
        ));
        assert!(resolve_prefill_chunk_12k_enabled_with_env(
            "1",
            PrefillChunk12kMode::Disabled,
            2
        ));
        assert!(resolve_prefill_chunk_12k_enabled_with_env(
            "auto",
            PrefillChunk12kMode::Auto,
            4
        ));
        assert!(!resolve_prefill_chunk_12k_enabled_with_env(
            "auto",
            PrefillChunk12kMode::Auto,
            2
        ));
        assert!(resolve_prefill_chunk_12k_enabled_with_env(
            "auto",
            PrefillChunk12kMode::Enabled,
            2
        ));
        assert!(!resolve_prefill_chunk_12k_enabled_with_env(
            "auto",
            PrefillChunk12kMode::Disabled,
            4
        ));
        let a12k_off =
            resolve_prefill_arena_bytes_with_chunk12k(12_288, 9500 * mib, gib, Some("auto"), false);
        assert_eq!(a12k_off, 800 * mib);

        // 2b. Per-rank V5 SSD key scoping: rank 0 keeps exact `(identity_key, checkpoint_key)` for
        // `island.rs::list_checkpoints` lookup; ranks > 0 use 64-hex SHA-256 rank-scoped keys.
        let (id0, k0) = qwen4_v5_rank_scoped_keys("convA", "ckpt1", 0, 4, 2, KvCacheDType::Fp8);
        let (id1, k1) = qwen4_v5_rank_scoped_keys("convA", "ckpt1", 1, 4, 2, KvCacheDType::Fp8);
        let (id2, k2) = qwen4_v5_rank_scoped_keys("convA", "ckpt1", 2, 4, 2, KvCacheDType::Fp8);
        assert_eq!((id0.as_str(), k0.as_str()), ("convA", "ckpt1"));
        assert_eq!(id1.len(), 64);
        assert_eq!(k1.len(), 64);
        assert_ne!(id0, id1);
        assert_ne!(k0, k1);
        assert_ne!(id1, id2);
        assert_ne!(k1, k2);

        // 3. Multi-seq arbitrary token-boundary split handles imbalanced packed batches!
        let sp_het = plan_prefill_pingpong_split(
            4100,
            2,
            4,
            true,
            &[0, 3800, 4100],
            &[-1, -1],
            &[-1, -1],
        )
        .unwrap();
        assert!(!sp_het.is_seq_split);
        assert_eq!(sp_het.mbs.len(), 3);
        assert_eq!(sp_het.mbs.iter().map(|m| m.tok_len).sum::<usize>(), 4100);
        assert_eq!(sp_het.mbs[0].tok_len % 64, 0);
        assert_eq!(sp_het.mbs[1].tok_len % 64, 0);
        assert!(sp_het.mbs[2].seq_is_continuation[0]);

        // 4. Dual-FP16 cache auto threshold strictly >= 7680 MiB.
        assert!(!should_enable_dual_fp16_cache(
            DualFp16CacheMode::Auto,
            7679 * mib
        ));
        assert!(should_enable_dual_fp16_cache(
            DualFp16CacheMode::Auto,
            7680 * mib
        ));
        assert!(should_enable_dual_fp16_cache(
            DualFp16CacheMode::Enabled,
            1024 * mib
        ));
        assert!(!should_enable_dual_fp16_cache(
            DualFp16CacheMode::Disabled,
            16 * gib
        ));

        // 5. Fused MoE Prefill default accum mode is strictly exact FP32, and
        //    `allow_prefill_fast` (`T >= 65`) is strictly disjoint from Direct UVA P2P (`T <= 64`)!
        assert_eq!(MAX_DECODE_GRAPH_TOKENS, P2P_PER_TOK_MAX_TOKENS);
        for t in [0usize, 1, 8, 31, 32, 48, 64] {
            assert!(!is_prefill_fast_token_count(t), "T={t} must stay disjoint from allow_prefill_fast");
        }
        for t in [65usize, 128, 4096, 12_288] {
            assert!(is_prefill_fast_token_count(t), "T={t} must enable allow_prefill_fast");
        }
        assert_eq!(
            parse_moe_prefill_accum_mode(None),
            SM75_MOE_PREFILL_ACCUM_FP32_EXACT
        );
        assert_eq!(
            parse_moe_prefill_accum_mode(Some("fp32")),
            SM75_MOE_PREFILL_ACCUM_FP32_EXACT
        );
        assert_eq!(
            parse_moe_prefill_accum_mode(Some("fp16_prescaled")),
            SM75_MOE_PREFILL_ACCUM_FP16_PRESCALED
        );
        assert_eq!(SM75_SKINNY_MOE_MAX_M_V0220, 16);

        // 6. Latent Bug #1 fix: `BoundedPenaltyTracker` is 100% deterministic past 1024 unique tokens!
        let mut tracker = BoundedPenaltyTracker::new(MAX_GPU_PENALTY_LEN);
        for tok in 0u32..1500u32 {
            tracker.insert(tok);
        }
        assert_eq!(tracker.len(), MAX_GPU_PENALTY_LEN);
        // Re-inserting old token 42 promotes it to most-recent and evicts oldest (476).
        tracker.insert(42);
        assert_eq!(tracker.len(), MAX_GPU_PENALTY_LEN);
        let rec_a = tracker.recent_tokens_i32(MAX_GPU_PENALTY_LEN);
        let rec_b = tracker.recent_tokens_i32(MAX_GPU_PENALTY_LEN);
        assert_eq!(rec_a, rec_b);
        assert_eq!(rec_a[0], 42);
        assert_eq!(rec_a[1], 1499);
        assert!(!tracker.contains(&0));
        assert!(tracker.contains(&42));

        // 7. Latent Bug #2 fix: `sample_from_candidates` preserves exact probability ties at `top_p`!
        // 4 identical logits -> each has p = 0.25; at top_p = 0.50, cumulative hits 0.50 at idx 2,
        // and exact ties at indices 2 and 3 MUST also be preserved so all 4 tokens remain sampleable!
        let tied = [(10i32, 2.0f32), (20, 2.0), (30, 2.0), (40, 2.0)];
        let sp_tie = SamplingParams {
            temperature: 1.0,
            top_p: 0.5,
            top_k: 0,
            min_p: 0.0,
            ..Default::default()
        };
        let mut seen = HashSet::new();
        for seed in 0u64..128u64 {
            let (tok, prob) = sample_from_candidates(&tied, &sp_tie, seed);
            seen.insert(tok);
            assert!((prob - 0.25).abs() < 1e-5);
        }
        assert_eq!(seen, HashSet::from([10u32, 20, 30, 40]));
    }

    #[test]
    fn qwen4_v5_ssd_super_blob_64_layer_major_70_block_roundtrip() {
        // 1. Contiguous run compression checks (cold-restart contiguous + fragmented + invalid IDs).
        let contig64: Vec<usize> = (0..QWEN4_V5_BLOCKS_PER_BLOB).collect();
        assert_eq!(qwen4_v5_contiguous_block_runs(&contig64), vec![(0, 0, 64)]);
        assert_eq!(
            qwen4_v5_contiguous_block_runs(&[10, 11, 12, 5, 6, 99]),
            vec![(0, 10, 3), (3, 5, 2), (5, 99, 1)]
        );
        assert_eq!(
            qwen4_v5_contiguous_valid_block_runs(&[10, 11, -1, 5, 6, 128, 7], 128),
            vec![(0, 10, 2), (3, 5, 2), (6, 7, 1)]
        );

        // 2. Bit-exact 70-block (64 full + 6 partial) layer-major Pool 1 & Pool 2 super-blob roundtrip
        //    under BOTH contiguous `[0..70)` AND non-contiguous permuted destination block IDs!
        let n_layers = 4usize;
        let total_phys_blks = 80usize;
        let one_kv_bytes = 64usize;
        let comp_bytes = 32usize;
        let n_blks = 70usize; // 64 full super-blob + 6 trailing partial super-blob!
        let src_blocks: Vec<usize> = (0..n_blks).collect();
        let dst_blocks_perm: Vec<i32> = (0..n_blks)
            .map(|i| ((i * 7 + 3) % total_phys_blks) as i32)
            .collect();
        // Ensure permutation is injective across 70 blocks (gcd(7, 80) == 1!).
        assert_eq!(
            dst_blocks_perm.iter().copied().collect::<HashSet<_>>().len(),
            n_blks
        );

        let mut src_k = vec![vec![0u8; total_phys_blks * one_kv_bytes]; n_layers];
        let mut src_v = vec![vec![0u8; total_phys_blks * one_kv_bytes]; n_layers];
        let mut src_c = vec![vec![0u8; total_phys_blks * comp_bytes]; n_layers];
        for l in 0..n_layers {
            for b in 0..total_phys_blks {
                for j in 0..one_kv_bytes {
                    src_k[l][b * one_kv_bytes + j] = ((l * 53 + b * 17 + j) & 0xFF) as u8;
                    src_v[l][b * one_kv_bytes + j] = ((l * 97 + b * 29 + j + 11) & 0xFF) as u8;
                }
                for j in 0..comp_bytes {
                    src_c[l][b * comp_bytes + j] = ((l * 41 + b * 13 + j + 7) & 0xFF) as u8;
                }
            }
        }

        // Pack into layer-major super-blobs (`QWEN4_V5_BLOCKS_PER_BLOB = 64` -> 2 blobs: 64 + 6).
        let p1_per_blk = n_layers * one_kv_bytes * 2;
        let p2_per_blk = n_layers * comp_bytes;
        let mut p1_blobs: Vec<Vec<u8>> = Vec::new();
        let mut p2_blobs: Vec<Vec<u8>> = Vec::new();
        for blk_chunk in src_blocks.chunks(QWEN4_V5_BLOCKS_PER_BLOB) {
            let n_blk = blk_chunk.len();
            let runs = qwen4_v5_contiguous_block_runs(blk_chunk);
            let mut b1 = vec![0u8; n_blk * p1_per_blk];
            let mut off = 0usize;
            for l in 0..n_layers {
                for &(rel_idx, phys_start, run_len) in &runs {
                    let h0 = off + rel_idx * one_kv_bytes;
                    let d0 = phys_start * one_kv_bytes;
                    let sz = run_len * one_kv_bytes;
                    b1[h0..h0 + sz].copy_from_slice(&src_k[l][d0..d0 + sz]);
                }
                off += n_blk * one_kv_bytes;
                for &(rel_idx, phys_start, run_len) in &runs {
                    let h0 = off + rel_idx * one_kv_bytes;
                    let d0 = phys_start * one_kv_bytes;
                    let sz = run_len * one_kv_bytes;
                    b1[h0..h0 + sz].copy_from_slice(&src_v[l][d0..d0 + sz]);
                }
                off += n_blk * one_kv_bytes;
            }
            p1_blobs.push(b1);

            let mut b2 = vec![0u8; n_blk * p2_per_blk];
            let mut off2 = 0usize;
            for l in 0..n_layers {
                for &(rel_idx, phys_start, run_len) in &runs {
                    let h0 = off2 + rel_idx * comp_bytes;
                    let d0 = phys_start * comp_bytes;
                    let sz = run_len * comp_bytes;
                    b2[h0..h0 + sz].copy_from_slice(&src_c[l][d0..d0 + sz]);
                }
                off2 += n_blk * comp_bytes;
            }
            p2_blobs.push(b2);
        }
        assert_eq!(p1_blobs.len(), 2);
        assert_eq!(p1_blobs[0].len(), 64 * p1_per_blk);
        assert_eq!(p1_blobs[1].len(), 6 * p1_per_blk);
        assert_eq!(p2_blobs.len(), 2);
        assert_eq!(p2_blobs[0].len(), 64 * p2_per_blk);
        assert_eq!(p2_blobs[1].len(), 6 * p2_per_blk);

        // Unpack into permuted destination block IDs (mirroring `restore_qwen4_checkpoint_from_ssd_inner`).
        let mut dst_k = vec![vec![0u8; total_phys_blks * one_kv_bytes]; n_layers];
        let mut dst_v = vec![vec![0u8; total_phys_blks * one_kv_bytes]; n_layers];
        let mut dst_c = vec![vec![0u8; total_phys_blks * comp_bytes]; n_layers];
        let mut blk_cursor = 0usize;
        for blob in &p1_blobs {
            let n_blk = blob.len() / p1_per_blk;
            let dst_slice = &dst_blocks_perm[blk_cursor..blk_cursor + n_blk];
            blk_cursor += n_blk;
            let runs = qwen4_v5_contiguous_valid_block_runs(dst_slice, total_phys_blks as u64);
            let mut off = 0usize;
            for l in 0..n_layers {
                for &(rel_idx, phys_start, run_len) in &runs {
                    let h0 = off + rel_idx * one_kv_bytes;
                    let d0 = phys_start * one_kv_bytes;
                    let sz = run_len * one_kv_bytes;
                    dst_k[l][d0..d0 + sz].copy_from_slice(&blob[h0..h0 + sz]);
                }
                off += n_blk * one_kv_bytes;
                for &(rel_idx, phys_start, run_len) in &runs {
                    let h0 = off + rel_idx * one_kv_bytes;
                    let d0 = phys_start * one_kv_bytes;
                    let sz = run_len * one_kv_bytes;
                    dst_v[l][d0..d0 + sz].copy_from_slice(&blob[h0..h0 + sz]);
                }
                off += n_blk * one_kv_bytes;
            }
        }
        let mut p2_cursor = 0usize;
        for blob in &p2_blobs {
            let n_blk = blob.len() / p2_per_blk;
            let dst_slice = &dst_blocks_perm[p2_cursor..p2_cursor + n_blk];
            p2_cursor += n_blk;
            let runs = qwen4_v5_contiguous_valid_block_runs(dst_slice, total_phys_blks as u64);
            let mut off = 0usize;
            for l in 0..n_layers {
                for &(rel_idx, phys_start, run_len) in &runs {
                    let h0 = off + rel_idx * comp_bytes;
                    let d0 = phys_start * comp_bytes;
                    let sz = run_len * comp_bytes;
                    dst_c[l][d0..d0 + sz].copy_from_slice(&blob[h0..h0 + sz]);
                }
                off += n_blk * comp_bytes;
            }
        }
        for l in 0..n_layers {
            for (logical_idx, &dst_bid_i32) in dst_blocks_perm.iter().enumerate() {
                let src_bid = src_blocks[logical_idx];
                let dst_bid = dst_bid_i32 as usize;
                assert_eq!(
                    &dst_k[l][dst_bid * one_kv_bytes..(dst_bid + 1) * one_kv_bytes],
                    &src_k[l][src_bid * one_kv_bytes..(src_bid + 1) * one_kv_bytes]
                );
                assert_eq!(
                    &dst_v[l][dst_bid * one_kv_bytes..(dst_bid + 1) * one_kv_bytes],
                    &src_v[l][src_bid * one_kv_bytes..(src_bid + 1) * one_kv_bytes]
                );
                assert_eq!(
                    &dst_c[l][dst_bid * comp_bytes..(dst_bid + 1) * comp_bytes],
                    &src_c[l][src_bid * comp_bytes..(src_bid + 1) * comp_bytes]
                );
            }
        }
    }

    #[test]
    fn c201_c202_c203_wiring_invariants_and_mock_route_selection() {
        // 1. C-201: INT8-g128 fused MoE workspace, raw scale layout flag bit, and opt-in dense fused default.
        assert_eq!(SM75_INT8_SCALE_RAW_LAYOUT_BIT, 2);
        let ws_6k = sm75_moe_prefill_fused_int8_g128_workspace_bytes(6144, 512, 64, 8);
        assert!(ws_6k > 48 * 1024 * 1024 && ws_6k < 64 * 1024 * 1024);
        assert!(!parse_dense_int8_fused_prefill_env(None));
        assert!(!parse_dense_int8_fused_prefill_env(Some("0")));
        assert!(!parse_dense_int8_fused_prefill_env(Some("false")));
        assert!(parse_dense_int8_fused_prefill_env(Some("1")));
        assert!(parse_dense_int8_fused_prefill_env(Some("true")));

        // 2. C-202: DCP2 chunk tokens raised to 6144 for both PeerCE and legacy fallback,
        //    and topology-aware C-202 AR gate (`Auto` on non-Switch keeps 16-chunk `host_pinned_pipelined`).
        assert_eq!(Dcp2PeerCeStage::CHUNK_TOKENS, 6144);
        assert_eq!(Dcp2Fp16Stage::CHUNK_TOKENS, 6144);
        assert!(!should_enable_c202_prefill_ar(
            4,
            P2pDmaMode::Auto,
            PrefillArRoute::Auto,
            false
        ));
        assert!(should_enable_c202_prefill_ar(
            4,
            P2pDmaMode::Auto,
            PrefillArRoute::Auto,
            true
        ));
        assert!(should_enable_c202_prefill_ar(
            4,
            P2pDmaMode::Auto,
            PrefillArRoute::DirectP2pButterfly,
            false
        ));
        assert!(should_enable_c202_prefill_ar(
            4,
            P2pDmaMode::Auto,
            PrefillArRoute::HierP2pHostPinned,
            false
        ));
        assert!(should_enable_c202_prefill_ar(
            4,
            P2pDmaMode::Auto,
            PrefillArRoute::HostPinnedAsyncCoarse,
            false
        ));
        assert!(!should_enable_c202_prefill_ar(
            4,
            P2pDmaMode::Disabled,
            PrefillArRoute::DirectP2pButterfly,
            true
        ));
        let rt = CudaRuntime::new_mock(4, 16 * 1024 * 1024 * 1024);
        let devs = [0i32, 1, 2, 3];
        let route_auto = probe_best_prefill_ar_route(&rt, &devs, None, PrefillArRoute::Auto);
        assert!(matches!(
            route_auto,
            PrefillArRoute::DirectP2pButterfly
                | PrefillArRoute::HierP2pHostPinned
                | PrefillArRoute::HostPinnedAsyncCoarse
        ));
        // Wave 0 generalized `DirectP2pButterflyArState` & `probe_best_prefill_ar_route` to
        // `world_size in {2, 4, 8}`: full-P2P mock TP2 (`&[0, 1]`) resolves `DirectP2pButterfly`,
        // while unsupported world sizes (e.g. `&[0, 1, 2]`) fall back to `HostPinnedAsyncCoarse`.
        let route_tp2 = probe_best_prefill_ar_route(&rt, &[0, 1], None, PrefillArRoute::Auto);
        assert_eq!(route_tp2, PrefillArRoute::DirectP2pButterfly);
        let route_unsupported_ws3 =
            probe_best_prefill_ar_route(&rt, &[0, 1, 2], None, PrefillArRoute::Auto);
        assert_eq!(route_unsupported_ws3, PrefillArRoute::HostPinnedAsyncCoarse);

        // 3. C-203: Multi-image ceiling (128) & bounded <= 32 MiB H2D scatter staging.
        assert_eq!(sm75_vision::MAX_VISION_IMAGES, 128);
        assert_eq!(64u32.clamp(1, sm75_vision::MAX_VISION_IMAGES), 64);
        assert_eq!(128u32.clamp(1, sm75_vision::MAX_VISION_IMAGES), 128);
        let max_vis_stage_bytes = VISION_SCATTER_MAX_TOKENS_PER_CHUNK * QWEN4_HIDDEN_SIZE * 2;
        assert!(max_vis_stage_bytes <= 32 * 1024 * 1024);
        let max_ds_stage_bytes =
            VISION_SCATTER_MAX_TOKENS_PER_CHUNK * (QWEN4_HIDDEN_SIZE * 2 + std::mem::size_of::<i32>());
        assert!(max_ds_stage_bytes <= 32 * 1024 * 1024);

        // 4. C-203 QA-H P1: `qwen4_collect_vision_scatter_ops` enforces per-sequence bounds and
        //    preserves exact `vis_row` indices when any out-of-range position is filtered!
        let packed_plan = StepPlan {
            step_id: 1,
            sequences: vec![
                SequenceStep {
                    seq_id: 1,
                    token_ids: vec![10, 11, 12, 13],
                    context_len: 4,
                    is_prefill: true,
                    vision_token_positions: vec![1, 5, 2], // `5 >= seq0.len()` must NOT clobber seq1!
                    ..Default::default()
                },
                SequenceStep {
                    seq_id: 2,
                    token_ids: vec![20, 21, 22, 23],
                    context_len: 4,
                    is_prefill: true,
                    vision_token_positions: vec![0, 3],
                    ..Default::default()
                },
            ],
            ..Default::default()
        };
        let ops = qwen4_collect_vision_scatter_ops(&packed_plan, &[0, 4, 8], 8);
        assert_eq!(ops, vec![(0, 1), (2, 2), (3, 4), (4, 7)]);
        // Text-only tail chunk returns empty scatter ops cleanly.
        let tail_plan = StepPlan {
            step_id: 2,
            sequences: vec![SequenceStep {
                seq_id: 3,
                token_ids: vec![30, 31, 32],
                context_len: 100,
                is_prefill: true,
                vision_token_positions: Vec::new(),
                ..Default::default()
            }],
            ..Default::default()
        };
        assert!(qwen4_collect_vision_scatter_ops(&tail_plan, &[0, 3], 3).is_empty());
    }

    #[test]
    fn c301_mrope_delta_clamping_continuity_qsa_k_rope_and_1m_cache_cap() {
        // 1. Pure-text identity (`delta == 0`): exact linear position with zero change.
        for pos in [0, 1, 17, 4096, 524_288, 1_048_575] {
            assert_eq!(crate::rope_pos_with_delta(pos, 0), pos);
        }

        // 2. Clamping (`>= 0`) and saturation safety for extreme negative/positive deltas.
        assert_eq!(crate::rope_pos_with_delta(0, -100), 0);
        assert_eq!(crate::rope_pos_with_delta(5, -5), 0);
        assert_eq!(crate::rope_pos_with_delta(5, -6), 0);
        assert_eq!(crate::rope_pos_with_delta(0, i32::MIN), 0);
        assert_eq!(crate::rope_pos_with_delta(-10, 0), 0);
        assert_eq!(crate::rope_pos_with_delta(i32::MAX, 42), i32::MAX);

        // 3. Negative-delta continuity across prefill -> plain decode AND speculative verify!
        //    Simulate a 2-image / multi-frame prompt: 2 prefix text tokens + 2x (2x2 merged = 4)
        //    visual spans + 2 suffix text tokens = 12 linear tokens, max 3D MRoPE pos = 7 -> delta = -4.
        let pad = DEFAULT_IMAGE_PAD_TOKEN_ID;
        let vs = DEFAULT_VISION_START_TOKEN_ID;
        let prompt_tokens = vec![10, vs, pad, pad, pad, pad, vs, pad, pad, pad, pad, 20];
        let (pos_3d, delta) = sm75_vision::build_mrope_3d_positions_with_delta(
            &prompt_tokens,
            pad,
            vs,
            &[[1, 4, 4], [1, 4, 4]],
            2,
        )
        .unwrap();
        let prompt_len = prompt_tokens.len() as i32;
        let max_prefill_pos = pos_3d
            .iter()
            .flat_map(|axis| axis.iter().copied())
            .max()
            .unwrap();
        assert!(delta < 0, "multi-image prompt must produce negative mrope_position_delta");
        assert_eq!(delta, (max_prefill_pos + 1) - prompt_len);
        // First decode token at linear `pos = prompt_len` continues seamlessly at `max_prefill_pos + 1`!
        assert_eq!(
            crate::rope_pos_with_delta(prompt_len, delta),
            max_prefill_pos + 1
        );
        // Speculative verify batch (e.g. DFlash2/MTP4 verifying 5 tokens at `prompt_len..prompt_len+5`):
        // linear KV slots remain `prompt_len + j`, while RoPE positions advance seamlessly by +1 each!
        for j in 0..5i32 {
            assert_eq!(
                crate::rope_pos_with_delta(prompt_len + j, delta),
                max_prefill_pos + 1 + j
            );
        }

        // 4. Bug #2: QSA compressed-K RoPE `T`-axis I64 extraction matches `pos_3d[0]` exactly.
        let flat_3d = flatten_mrope_3d_positions(&pos_3d).unwrap();
        let k_rope_t_i64 = qwen4_extract_mrope_t_axis_i64(&flat_3d, prompt_tokens.len());
        let expected_t_i64: Vec<i64> = pos_3d[0].iter().map(|&p| p as i64).collect();
        assert_eq!(k_rope_t_i64, expected_t_i64);

        // 5. Decode CUDA Graph `VerMetaSlabOffsets` includes 16B-aligned `off_rope_positions`
        //    and `off_rope_positions_i64` inside `greedy_upload_bytes` (single H2D, 0 recaptures).
        let layout = VerMetaSlabOffsets::compute_for(MAX_DECODE_GRAPH_TOKENS, MAX_DECODE_GRAPH_SEQS);
        assert_eq!(layout.off_rope_positions % 16, 0);
        assert_eq!(layout.off_rope_positions_i64 % 16, 0);
        assert!(layout.off_rope_positions >= layout.off_positions_i64 + MAX_DECODE_GRAPH_TOKENS * 8);
        assert!(layout.off_rope_positions_i64 >= layout.off_rope_positions + MAX_DECODE_GRAPH_TOKENS * 4);
        assert!(layout.off_rope_positions_i64 + MAX_DECODE_GRAPH_TOKENS * 8 <= layout.greedy_upload_bytes);
        assert!(layout.greedy_upload_bytes <= layout.total_bytes);

        // 6. Lazy 1M `mrope_cos_sin_cache` cap: normal prompts stay compact; >512K grows up to 1M.
        assert_eq!(qwen4_mrope_cache_req_len(512, 1_048_576), 4096);
        assert_eq!(qwen4_mrope_cache_req_len(524_288, 1_048_576), 524_288);
        assert_eq!(qwen4_mrope_cache_req_len(524_289, 1_048_576), 1_048_576);
        assert_eq!(qwen4_mrope_cache_req_len(2_000_000, 1_048_576), 1_048_576);
        assert_eq!(qwen4_mrope_cache_req_len(600_000, 262_144), 262_144);
        assert_eq!(qwen4_mrope_cache_req_len(usize::MAX, 1_048_576), 1_048_576);
    }

    #[test]
    fn c401_c402_c403_wiring_invariants() {
        // 1. C-401: POOL3_CKPT_STATE_SLOT_BIAS (-2) sentinel decoding & fail-closed offset guard.
        assert_eq!(QWEN4_POOL3_CKPT_STATE_SLOT_BIAS, -2);
        assert_eq!(decode_pool3_ckpt_state_slot(-2), Some(0));
        assert_eq!(decode_pool3_ckpt_state_slot(-3), Some(1));
        assert_eq!(decode_pool3_ckpt_state_slot(-10), Some(8));
        assert_eq!(decode_pool3_ckpt_state_slot(-1), None);
        assert_eq!(decode_pool3_ckpt_state_slot(0), None);
        assert_eq!(decode_pool3_ckpt_state_slot(7), None);
        assert_eq!(
            decode_pool3_ckpt_state_slot(i32::MIN),
            Some(((-2i64) - (i32::MIN as i64)) as usize)
        );

        // 2. C-402: Local single-GEMM index_qk_proj default ON + opt-out, and 96 MiB cublasLt cap.
        assert!(parse_local_index_qk_env(None));
        assert!(parse_local_index_qk_env(Some("1")));
        assert!(!parse_local_index_qk_env(Some("0")));
        assert!(!parse_local_index_qk_env(Some("false")));
        assert!(!parse_local_index_qk_env(Some("off")));
        assert_eq!(CUBLASLT_INT8_PREFILL_SCRATCH_CAP_BYTES, 96 * 1024 * 1024);
        let per_row_2048 = 2048usize + 4 + 2048 * 4;
        let cap_m_96m = (CUBLASLT_INT8_PREFILL_SCRATCH_CAP_BYTES / per_row_2048) & !3usize;
        assert!(cap_m_96m >= 6144, "MB=6144 must run in 1 single cublasLt INT8 pass");

        // 3. C-403: Adaptive Bq=2 threshold parser (default `0` = opt-in disabled) & union capacity.
        assert_eq!(DEFAULT_QSA_BQ2_MIN_VIS, 0);
        assert_eq!(parse_qsa_bq2_min_vis(None), None);
        assert_eq!(parse_qsa_bq2_min_vis(Some("")), None);
        assert_eq!(parse_qsa_bq2_min_vis(Some("invalid")), None);
        assert_eq!(parse_qsa_bq2_min_vis(Some("12288")), Some(12_288));
        assert_eq!(parse_qsa_bq2_min_vis(Some("8192")), Some(8192));
        assert_eq!(parse_qsa_bq2_min_vis(Some("0")), None);
        assert_eq!(parse_qsa_bq2_min_vis(Some("-1")), None);
        assert_eq!(parse_qsa_bq2_min_vis(Some("off")), None);
        assert_eq!(SM75_QSA_BQ2_MAX_UNION_BLOCKS, 1032);
        assert!(SM75_QSA_BQ2_MAX_UNION_BLOCKS >= 2 * (QWEN4_QSA_BLOCK_TOPK + 1));

        // 4. C-403: 2-CTA FP32_EXACT NVFP4 MoE selection policy & workspace sizing.
        assert_eq!(parse_moe_nvfp4_2cta_mode(None), MoeNvfp42CtaMode::Auto);
        assert_eq!(parse_moe_nvfp4_2cta_mode(Some("auto")), MoeNvfp42CtaMode::Auto);
        assert_eq!(parse_moe_nvfp4_2cta_mode(Some("1")), MoeNvfp42CtaMode::Enabled);
        assert_eq!(parse_moe_nvfp4_2cta_mode(Some("0")), MoeNvfp42CtaMode::Disabled);
        assert!(!should_use_moe_nvfp4_2cta_fp32(
            MoeNvfp42CtaMode::Auto,
            true,
            SM75_MOE_PREFILL_ACCUM_FP32_EXACT,
            32,
            8,
            256,
        ));
        assert!(should_use_moe_nvfp4_2cta_fp32(
            MoeNvfp42CtaMode::Auto,
            true,
            SM75_MOE_PREFILL_ACCUM_FP32_EXACT,
            2048,
            8,
            256,
        ));
        assert!(should_use_moe_nvfp4_2cta_fp32(
            MoeNvfp42CtaMode::Auto,
            true,
            SM75_MOE_PREFILL_ACCUM_FP32_EXACT,
            5120,
            8,
            256,
        ));
        assert!(!should_use_moe_nvfp4_2cta_fp32(
            MoeNvfp42CtaMode::Auto,
            true,
            SM75_MOE_PREFILL_ACCUM_FP32_EXACT,
            6144,
            8,
            256,
        ));
        assert!(should_use_moe_nvfp4_2cta_fp32(
            MoeNvfp42CtaMode::Enabled,
            true,
            SM75_MOE_PREFILL_ACCUM_FP32_EXACT,
            6144,
            8,
            256,
        ));
        assert!(!should_use_moe_nvfp4_2cta_fp32(
            MoeNvfp42CtaMode::Enabled,
            true,
            SM75_MOE_PREFILL_ACCUM_FP16_PRESCALED,
            2048,
            8,
            256,
        ));
        assert!(!should_use_moe_nvfp4_2cta_fp32(
            MoeNvfp42CtaMode::Disabled,
            true,
            SM75_MOE_PREFILL_ACCUM_FP32_EXACT,
            2048,
            8,
            256,
        ));
        let ws_2cta = sm75_moe_nvfp4_prefill_2cta_workspace_bytes(4096, 512, 64, 8);
        let ws_bm128 = sm75_moe_prefill_fused_workspace_bytes(4096, 512, 64, 8);
        assert!(ws_2cta > 0 && ws_2cta <= ws_bm128);

        // 5. Gate 1.5 QA: `Dcp2PeerCeStage::should_enable` & explicit `hier_p2p` gate.
        assert!(Dcp2PeerCeStage::should_enable(2, true, false, true));
        assert!(!Dcp2PeerCeStage::should_enable(2, false, false, true));
        assert!(!Dcp2PeerCeStage::should_enable(1, true, true, true));
        let rt_mock = CudaRuntime::new_mock(4, 16 * 1024 * 1024 * 1024);
        assert!(has_intra_pair_p2p(&rt_mock, &[0, 1, 2, 3], None));
        assert!(should_enable_hier_pair_p2p(
            4,
            P2pDmaMode::Auto,
            PrefillArRoute::HierP2pHostPinned,
            false,
            true,
            true,
        ));
        assert!(!should_enable_hier_pair_p2p(
            4,
            P2pDmaMode::Auto,
            PrefillArRoute::HierP2pHostPinned,
            false,
            false,
            true,
        ));
    }

}
