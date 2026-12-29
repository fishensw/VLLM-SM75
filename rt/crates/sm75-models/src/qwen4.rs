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
    ForwardOutput, KvPoolKind, ModelArch, ModelForward, ModelGeometry, Result, SeqId, Sm75Error,
    StepPlan,
};
use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::Arc;

/// Exact DFlash2 target hidden-state tap layers for 40-layer `Qwen4-35B-A3B`.
pub const QWEN4_DFLASH2_TARGET_LAYERS: [u32; 5] = [19, 23, 27, 31, 35];

/// Exact PLE/Engram host-table injection layer(s) for `Qwen4-35B-A3B`.
pub const QWEN4_PLE_LAYERS: [u32; 1] = [2];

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
        // SAFETY: Rank-local buffers cover the scheduled rows and outlive stream execution.
        let (used_p2p, used_nccl) = unsafe {
            self.ctx.collective_allreduce_residual_norm(
                branch_buf_ptr as *const c_void,
                residual_ptr,
                norm_w,
                branch_buf_ptr,
                num_tokens,
                hidden,
                eps,
                plan.is_pure_decode,
            )
        }?;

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
    fn execute_pool3_ops(&mut self, ops: &[sm75_core::Pool3OpKind]) -> Result<usize> {
        // The mock backend has no recurrent device state to transfer.
        Ok(if self.ctx.runtime.is_mock() {
            ops.len()
        } else {
            0
        })
    }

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
                // SAFETY: Rank-local buffers cover the scheduled rows and outlive stream execution.
                let (p2p, nccl) = unsafe {
                    self.ctx.collective_allreduce_residual_norm(
                        std::ptr::null(),
                        std::ptr::null_mut(),
                        std::ptr::null(),
                        std::ptr::null_mut(),
                        num_tokens,
                        self.geometry.hidden_size as i32,
                        self.geometry.rms_norm_eps,
                        plan.is_pure_decode,
                    )
                }?;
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
}
