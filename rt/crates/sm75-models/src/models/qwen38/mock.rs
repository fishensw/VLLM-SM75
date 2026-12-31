//! Deterministic CPU/mock & lightweight `RealCuda` model runner (`Qwen35Model`) for
//! `Qwen3.8-27B` plus the complete unit test suite verifying PR #22 and Drifts D1, D3–D11.

use super::config::{q38_enforce_grammar_token, QWEN38_AUX_TARGET_LAYERS};
use crate::context::{
    ensure_seq_history, fold_vision_signature, mock_layer_aux_hidden, mock_predict_next_token,
    splitmix64, validate_step_plan, LayerExecRecord, ModelExecutionContext, SeqRecurrentHistory,
    StepExecTrace,
};
use sm75_aot_sys::{
    Sm75DType, Sm75DirectDcpArgs, Sm75FlashAttnArgs, Sm75FlashAttnMode, Sm75GdnForwardArgs,
    Sm75GdnPackQkArgs, Sm75HummingGemmArgs, Sm75HummingGemmKind,
};
use sm75_core::{
    ForwardOutput, GrammarMaskHook, KvPoolKind, ModelArch, ModelForward, ModelGeometry,
    Pool3OpKind, Result, SeqId, Sm75Error, StepPlan,
};
use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::Arc;

/// `Qwen3.8-27B` model runner implementing `sm75_core::ModelForward` for `MockCpu` and
/// lightweight `RealCuda` AOT validation tests.
///
/// Architecture geometry:
/// - `hidden_size = 5120`, `intermediate_size = 17408` (Dense Humming MLP)
/// - `num_hidden_layers = 64` (48 GDN + 16 Full Attention repeating 3+1)
/// - `num_attention_heads = 24`, `num_key_value_heads = 4`, `head_dim = 256`
/// - `linear_num_key_heads = 16`, `linear_num_value_heads = 48`, `vocab_size = 248_320`
pub struct Qwen35Model {
    geometry: ModelGeometry,
    ctx: ModelExecutionContext,
    seq_history: HashMap<SeqId, SeqRecurrentHistory>,
    last_aux_hidden: HashMap<u32, Vec<[f32; 8]>>,
    last_trace: StepExecTrace,
    grammar_mask_hook: Option<GrammarMaskHook>,
    pool3_mock_l1: HashMap<i32, (u64, u32)>,
    pool3_mock_l2: HashMap<u64, u32>,
}

impl std::fmt::Debug for Qwen35Model {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Qwen35Model")
            .field("layers", &self.geometry.num_hidden_layers)
            .field("hidden_size", &self.geometry.hidden_size)
            .field("intermediate_size", &self.geometry.intermediate_size)
            .field("rank", &self.ctx.rank)
            .finish()
    }
}

impl Qwen35Model {
    pub fn new(ctx: ModelExecutionContext) -> Result<Self> {
        if ctx.config.arch != ModelArch::Qwen38Dense27B {
            return Err(Sm75Error::InvalidConfig(format!(
                "Qwen35Model requires ModelArch::Qwen38Dense27B, got {:?}",
                ctx.config.arch
            )));
        }
        let geometry = ModelGeometry::qwen38_27b();
        Ok(Self {
            geometry,
            ctx,
            seq_history: HashMap::new(),
            last_aux_hidden: HashMap::new(),
            last_trace: StepExecTrace::default(),
            grammar_mask_hook: None,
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

    /// Extracted auxiliary hidden states at `[5, 19, 33, 47, 61]` for DFlash2-7 & DSpark-7.
    pub fn last_aux_hidden_states(&self) -> &HashMap<u32, Vec<[f32; 8]>> {
        &self.last_aux_hidden
    }

    /// Rewind tracked GDN recurrent history for rejected speculative tokens.
    pub fn rollback_sequences(&mut self, seq_ids: &[SeqId], rewind_steps: &[u32]) {
        for (&seq_id, &steps) in seq_ids.iter().zip(rewind_steps.iter()) {
            if let Some(hist) = self.seq_history.get_mut(&seq_id) {
                hist.rewind(steps);
            }
        }
    }

    /// Real SM75 GPU kernel dispatch for one Qwen3.8 transformer layer via `Sm75AotLibrary`.
    #[allow(clippy::too_many_arguments)]
    fn dispatch_layer_gpu(
        &mut self,
        layer_idx: u32,
        plan: &StepPlan,
        num_tokens: i64,
        is_full_attn: bool,
        has_mrope_3d: bool,
        deepstack_layer: bool,
        hidden_ptr: *mut c_void,
        residual_ptr: *mut c_void,
    ) -> Result<(bool, bool, bool)> {
        let aot = Arc::clone(self.ctx.aot.as_ref().ok_or_else(|| {
            Sm75Error::Internal("dispatch_layer_gpu called without Sm75AotLibrary".to_string())
        })?);
        let stream = self.ctx.stream.raw();
        let hidden = self.geometry.hidden_size as i32;
        let tp = self.ctx.config.topology.tp.max(1) as i32;
        let dcp = self.ctx.config.topology.dcp.max(1) as i32;
        let eps = self.geometry.rms_norm_eps;
        let layer_prefix = format!("model.layers.{layer_idx}");

        // 1. Pre-attention / Pre-GDN RMSNorm.
        let normed = self
            .ctx
            .arena
            .alloc((num_tokens as usize) * (hidden as usize) * 2)?;
        if let Some(in_norm) = self
            .ctx
            .weight_ptr(&format!("{layer_prefix}.input_layernorm.weight"))
        {
            unsafe {
                aot.rmsnorm_fp16(
                    hidden_ptr as *const c_void,
                    in_norm,
                    normed.as_mut_ptr(),
                    num_tokens,
                    hidden,
                    eps,
                    1,
                    stream,
                )?;
            }
        }

        // 2. Sequence Mixer: Full Causal Paged Attention (16/64) vs GDN Linear Attention (48/64).
        let mut ran_dcp = false;
        if is_full_attn {
            let local_q_heads = (self.geometry.num_attention_heads as i32 / tp).max(1);
            let local_kv_heads =
                (self.geometry.num_key_value_heads as i32 / (tp / dcp).max(1)).max(1);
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
                self.ctx
                    .weight_ptr(&format!("{layer_prefix}.self_attn.q_norm.weight")),
                self.ctx
                    .weight_ptr(&format!("{layer_prefix}.self_attn.k_norm.weight")),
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
            if !kv_main.is_null() {
                let slot_dev = self.ctx.arena.alloc_typed::<i64>(num_tokens as usize)?;
                let cu_q_dev = self
                    .ctx
                    .arena
                    .alloc_typed::<i32>(plan.sequences.len() + 1)?;
                let seq_lens_dev = self.ctx.arena.alloc_typed::<i32>(plan.sequences.len().max(1))?;
                let block_table_dev = self.ctx.arena.alloc_typed::<i32>(plan.sequences.len() * 64)?;
                let attn_ws = self.ctx.arena.alloc(64 * 1024)?;
                let lse_dev = self
                    .ctx
                    .arena
                    .alloc_typed::<f32>((num_tokens as usize) * (local_q_heads as usize))?;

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

                    let fa_args = Sm75FlashAttnArgs {
                        q: q_buf.as_ptr(),
                        k: kv_main as *const c_void,
                        v: kv_main as *const c_void,
                        cu_seqlens_q: cu_q_dev.as_ptr() as *const i32,
                        cu_seqlens_kv: std::ptr::null(),
                        block_table: block_table_dev.as_ptr() as *const i32,
                        seq_lens_kv: seq_lens_dev.as_ptr() as *const i32,
                        kv_lut: std::ptr::null(),
                        output: normed.as_mut_ptr(),
                        lse: if dcp > 1 {
                            lse_dev.as_mut_ptr() as *mut f32
                        } else {
                            std::ptr::null_mut()
                        },
                        workspace: attn_ws.as_mut_ptr(),
                        workspace_bytes: attn_ws.len(),
                        batch_size: plan.sequences.len() as i32,
                        num_qo_tokens: num_tokens as i32,
                        num_kv_tokens: num_tokens as i32,
                        num_qo_heads: local_q_heads,
                        num_kv_heads: local_kv_heads,
                        head_dim,
                        page_size: 16,
                        max_blocks_per_seq: 64,
                        window_left: 0,
                        kv_dtype: self.ctx.config.kv_dtype.aot_format_id(),
                        mode: Sm75FlashAttnMode::CausalPaged as i32,
                        softmax_scale: 1.0 / (head_dim as f32).sqrt(),
                    };
                    aot.flash_attn_forward(&fa_args, stream)?;

                    if dcp > 1 {
                        let dcp_args = Sm75DirectDcpArgs {
                            partial_output: normed.as_ptr() as *const f32,
                            partial_lse: lse_dev.as_ptr(),
                            combined_output: normed.as_mut_ptr() as *mut f32,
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
                            normed.as_ptr(),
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
                self.ctx
                    .weight_ptr(&format!("{layer_prefix}.linear_attn.A_log")),
                self.ctx
                    .weight_ptr(&format!("{layer_prefix}.linear_attn.dt_bias")),
            ) {
                unsafe {
                    aot.gdn_fused_sigmoid_gating(
                        normed.as_ptr(),
                        normed.as_ptr(),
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
                        output: normed.as_mut_ptr(),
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
                            normed.as_mut_ptr(),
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

        // 3. Optional DeepStack visual residual injection.
        if deepstack_layer {
            let vis_idx = self.ctx.arena.alloc_typed::<i32>(1)?;
            unsafe {
                aot.vit_deepstack_inject_fp16(
                    normed.as_mut_ptr(),
                    normed.as_ptr(),
                    vis_idx.as_ptr() as *const i32,
                    1,
                    hidden,
                    stream,
                )?;
            }
        }

        // 4. Dense Humming MLP: gate_up -> silu_and_mul -> down_proj.
        let local_inter = (self.geometry.intermediate_size / (tp as u32)).max(1);
        let gate_up_buf = self
            .ctx
            .arena
            .alloc((num_tokens as usize) * (local_inter as usize) * 2 * 2)?;
        let act_buf = self
            .ctx
            .arena
            .alloc((num_tokens as usize) * (local_inter as usize) * 2)?;

        if let (Some(w_gate_up), Some(w_down)) = (
            self.ctx
                .weight_ptr(&format!("{layer_prefix}.mlp.gate_up_proj.weight")),
            self.ctx
                .weight_ptr(&format!("{layer_prefix}.mlp.down_proj.weight")),
        ) {
            let gu_args = Sm75HummingGemmArgs {
                a: normed.as_ptr(),
                b: w_gate_up,
                c: gate_up_buf.as_mut_ptr(),
                shape_m: num_tokens as u32,
                shape_n: local_inter * 2,
                shape_k: self.geometry.hidden_size,
                num_experts: 0,
                top_k: 1,
                gemm_kind: Sm75HummingGemmKind::Dense as i32,
                weight_dtype: self.ctx.humming_weight_dtype() as i32,
                use_routed_scale: 0,
                use_stream_k: 0,
                ..Default::default()
            };
            let down_args = Sm75HummingGemmArgs {
                a: act_buf.as_ptr(),
                b: w_down,
                c: normed.as_mut_ptr(),
                shape_m: num_tokens as u32,
                shape_n: self.geometry.hidden_size,
                shape_k: local_inter,
                num_experts: 0,
                top_k: 1,
                gemm_kind: Sm75HummingGemmKind::Dense as i32,
                weight_dtype: self.ctx.humming_weight_dtype() as i32,
                use_routed_scale: 0,
                use_stream_k: 0,
                ..Default::default()
            };
            unsafe {
                aot.humming_gemm(&gu_args, stream)?;
                aot.silu_and_mul_fp16(
                    gate_up_buf.as_ptr(),
                    act_buf.as_mut_ptr(),
                    num_tokens,
                    local_inter as i32,
                    stream,
                )?;
                aot.humming_gemm(&down_args, stream)?;
            }
        }

        // 5. Collective reduction: Direct UVA P2P AllReduce on decode/capture (ZERO NCCL!).
        let norm_w = self
            .ctx
            .weight_ptr(&format!("{layer_prefix}.post_attention_layernorm.weight"))
            .unwrap_or(std::ptr::null());
        let (used_p2p, used_nccl) = self.ctx.collective_allreduce_residual_norm(
            normed.as_ptr(),
            residual_ptr,
            norm_w,
            hidden_ptr,
            num_tokens,
            hidden,
            eps,
            plan.is_pure_decode,
        )?;

        Ok((used_p2p, used_nccl, ran_dcp))
    }
}

impl ModelForward for Qwen35Model {
    fn geometry(&self) -> &ModelGeometry {
        &self.geometry
    }

    fn forward_step(&mut self, plan: &StepPlan) -> Result<ForwardOutput> {
        validate_step_plan(plan)?;
        self.ctx.arena.reset();

        let total_tokens: usize = plan.sequences.iter().map(|s| s.token_ids.len()).sum();
        let num_tokens = total_tokens as i64;
        let dcp = self.ctx.config.topology.dcp;
        let has_mrope_3d = plan
            .vision
            .as_ref()
            .is_some_and(|v| !v.mrope_pos_ids[0].is_empty());
        let use_real_aot = self.ctx.can_dispatch_real_aot();

        let (hidden_ptr, residual_ptr) = if use_real_aot {
            let bytes = total_tokens * (self.geometry.hidden_size as usize) * 2;
            let h_buf = self.ctx.arena.alloc(bytes)?;
            let r_buf = self.ctx.arena.alloc(bytes)?;
            (h_buf.as_mut_ptr(), r_buf.as_mut_ptr())
        } else {
            (std::ptr::null_mut(), std::ptr::null_mut())
        };

        let mut trace = StepExecTrace {
            step_id: plan.step_id,
            total_tokens: total_tokens as u32,
            is_pure_decode: plan.is_pure_decode,
            used_real_aot_kernels: use_real_aot,
            used_mrope_3d: has_mrope_3d,
            ..Default::default()
        };
        self.last_aux_hidden.clear();

        let mut seq_sigs: Vec<u64> = plan
            .sequences
            .iter()
            .map(|seq| {
                let hist = ensure_seq_history(&mut self.seq_history, seq.seq_id);
                let mut acc = hist.current_gdn();
                for &tok in &seq.token_ids {
                    acc = splitmix64(acc ^ (tok as u64));
                }
                acc
            })
            .collect();

        // Execute all 64 Qwen3.8 layers (48 GDN + 16 Full Causal Paged Attention + Dense Humming MLP).
        for layer_idx in 0..self.geometry.num_hidden_layers {
            let is_full_attn = self.geometry.is_attention_layer(layer_idx);
            let tapped_aux = QWEN38_AUX_TARGET_LAYERS.contains(&layer_idx);

            let mut deepstack_hit = false;
            for (i, seq) in plan.sequences.iter().enumerate() {
                let (ds, vis_sig) = fold_vision_signature(plan, seq, layer_idx);
                if ds {
                    deepstack_hit = true;
                }
                seq_sigs[i] = splitmix64(seq_sigs[i] ^ vis_sig ^ (layer_idx as u64));
            }

            let (used_p2p, used_nccl, ran_dcp) = if use_real_aot {
                let arena_mark = self.ctx.arena.checkpoint();
                let res = self.dispatch_layer_gpu(
                    layer_idx,
                    plan,
                    num_tokens,
                    is_full_attn,
                    has_mrope_3d,
                    deepstack_hit,
                    hidden_ptr,
                    residual_ptr,
                )?;
                self.ctx.arena.restore(arena_mark);
                res
            } else {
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
                (p2p, nccl, is_full_attn && dcp > 1)
            };

            if is_full_attn {
                trace.attn_layers_executed += 1;
            } else {
                trace.gdn_layers_executed += 1;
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
                is_attention: is_full_attn,
                ran_hc_sp_prefill: false,
                ran_ple_engram: false,
                ran_deepstack_inject: deepstack_hit,
                ran_gdn_chunked: !is_full_attn && !plan.is_pure_decode,
                ran_gdn_recurrent: !is_full_attn && plan.is_pure_decode,
                ran_qsa_pipeline: false,
                ran_flash_attn_causal: is_full_attn,
                ran_dcp_lse_reduce: ran_dcp,
                ran_moe_watch_your_norms: false,
                ran_dense_mlp: true,
                used_p2p_allreduce: used_p2p,
                used_nccl_allreduce: used_nccl,
                tapped_aux_hidden: tapped_aux,
            });
        }

        // Final RMSNorm on RealCuda.
        if use_real_aot {
            if let Some(ref aot) = self.ctx.aot {
                if let Some(final_norm) = self.ctx.weight_ptr("model.norm.weight") {
                    unsafe {
                        aot.rmsnorm_fp16(
                            hidden_ptr as *const c_void,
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

        // Update GDN recurrent history and produce next_token_ids + target_probs.
        let mut next_token_ids = Vec::new();
        let mut target_probs = Vec::new();

        for (i, seq) in plan.sequences.iter().enumerate() {
            let hist = ensure_seq_history(&mut self.seq_history, seq.seq_id);
            hist.push_step(seq_sigs[i], 0);
            if seq.ckpt_slot >= 0 {
                hist.export_checkpoint(seq.ckpt_slot);
                trace.gdn_checkpoints_exported += 1;
            }

            if plan.spec_k > 0 && !seq.draft_token_ids.is_empty() {
                let start_pos = seq.context_len.saturating_sub(seq.token_ids.len() as u32);
                for (offset, &tok) in seq.token_ids.iter().enumerate() {
                    let pos = start_pos + (offset as u32) + 1;
                    let (mut pred, prob) = mock_predict_next_token(
                        ModelArch::Qwen38Dense27B,
                        tok,
                        pos,
                        0,
                        self.geometry.vocab_size,
                        &seq.sampling,
                    );
                    if let Some(ref hook) = self.grammar_mask_hook {
                        pred = q38_enforce_grammar_token(hook, i, pred, self.geometry.vocab_size);
                    }
                    next_token_ids.push(pred);
                    target_probs.push(prob);
                }
            } else {
                let last_tok = *seq.token_ids.last().unwrap_or(&0);
                let salt = if plan.vision.is_some() { seq_sigs[i] } else { 0 };
                let (mut pred, prob) = mock_predict_next_token(
                    ModelArch::Qwen38Dense27B,
                    last_tok,
                    seq.context_len,
                    salt,
                    self.geometry.vocab_size,
                    &seq.sampling,
                );
                if let Some(ref hook) = self.grammar_mask_hook {
                    pred = q38_enforce_grammar_token(hook, i, pred, self.geometry.vocab_size);
                }
                next_token_ids.push(pred);
                target_probs.push(prob);
            }
        }

        self.last_trace = trace;

        Ok(ForwardOutput {
            next_token_ids,
            target_probs,
            aux_hidden_layer_ids: QWEN38_AUX_TARGET_LAYERS.to_vec(),
            ..Default::default()
        })
    }

    fn set_grammar_mask_hook(&mut self, hook: Option<&GrammarMaskHook>) -> Result<()> {
        self.grammar_mask_hook = hook.filter(|h| h.has_any_mask()).cloned();
        Ok(())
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
mod qwen38_full_tests {
    use super::super::config::{
        compute_q38_dcp_local_vis_len, compute_q38_dcp_slot, compute_qwen38_tp_shard_layout,
        decode_pool3_ckpt_state_slot, q38_apply_grammar_mask_f16_shard,
        q38_build_step_mrope_3d_positions, q38_build_token_logprob_entry,
        q38_collect_vision_scatter_ops, q38_compute_block_table_upload_span, q38_dense_table_start,
        q38_enforce_grammar_token, q38_int8_chunk_rows, q38_logical_page_size,
        q38_should_restore_pool3_in_forward_step, q38_verify_draft_rows,
        q38_vision_stage_chunk_rows, resolve_q38_max_decode_graph_ctx, Qwen38RuntimeMeta,
        DEFAULT_QWEN38_POOL3_MAX_SLOTS, QWEN38_AUX_TARGET_LAYERS, QWEN38_PAGE_SIZE,
        QWEN38_VOCAB_SIZE, Q38_INT8_ACT_SCRATCH_MAX_ELEMS, Q38_MAX_GPU_PENALTY_LEN,
        Q38_VISION_STAGE_MAX_BYTES,
    };
    use super::super::forward::Qwen38FullGpuRunner;
    use super::super::pack::{Q38FullAttnPackMeta, Q38PackMeta};
    use super::super::ssd_v5::{
        q38_v5_contiguous_block_runs, q38_v5_contiguous_valid_block_runs, q38_v5_rank_scoped_keys,
    };
    use crate::common::cache_state::{compute_rank_kv_dma_offset, CheckpointBank};
    use crate::common::gemm::q38_nvfp4_use_stream_k;
    use crate::common::graph_io::{
        encode_tiered_decode_graph_bucket_key, select_decode_graph_ctx_tier,
    };
    use crate::common::pack_io::PackQuantSummary;
    use crate::common::sampling::{clear_slot_host_tracking, BoundedPenaltyTracker};
    use crate::common::vision_mrope::{flatten_mrope_3d_positions, scatter_vision_embeds_bounded};
    use crate::common::weights::{f32_add_unit_offset_to_f16, Int8QuantSummary};
    use crate::context::TpSyncState;
    use sm75_core::{
        GrammarMaskHook, KvCacheDType, ModelForward, SequenceStep, Sm75Config, StepPlan,
        VisionBatch,
    };
    use sm75_cuda::{CudaRuntime, StaticArena, DEFAULT_MOCK_T10_MEM_BYTES};
    use sm75_loader::f16_bits_to_f32;
    use sm75_vision::MAX_VISION_IMAGES;
    use std::ffi::c_void;
    use std::sync::Arc;

    fn assert_send_sync_model<T: ModelForward + Send + Sync>() {}

    #[test]
    fn qwen38_full_gpu_runner_satisfies_contract_c_r2_2_traits() {
        assert_send_sync_model::<Qwen38FullGpuRunner>();
    }

    #[test]
    fn q38_dense_table_slice_requires_in_order_adjacent_slots() {
        // PR #22 exact unit test: single nonzero slot and adjacent contiguous slices skip D2D compaction.
        assert_eq!(q38_dense_table_start(&[]), None);
        assert_eq!(q38_dense_table_start(&[0]), Some(0));
        assert_eq!(q38_dense_table_start(&[7]), Some(7));
        assert_eq!(q38_dense_table_start(&[3, 4, 5]), Some(3));
        assert_eq!(q38_dense_table_start(&[3, 5]), None);
        assert_eq!(q38_dense_table_start(&[4, 3]), None);
        assert_eq!(q38_dense_table_start(&[-1, 0]), None);
        assert_eq!(q38_dense_table_start(&[i32::MAX, -1]), None);
    }

    #[test]
    fn q38_d1_bounded_penalty_tracker_deterministic_past_1024_unique_tokens() {
        // Drift D1 LIVE BUG FIX: two independent TP ranks ingesting 2,048 unique tokens MUST emit
        // bit-identical penalty token lists (never randomized HashSet iteration order!).
        let mut rank0 = BoundedPenaltyTracker::new(Q38_MAX_GPU_PENALTY_LEN);
        let mut rank1 = BoundedPenaltyTracker::new(Q38_MAX_GPU_PENALTY_LEN);
        for tok in 0u32..2048u32 {
            rank0.insert(tok);
            rank1.insert(tok);
        }
        // Re-touch an older token to verify recency promotion is identical across ranks.
        rank0.insert(42);
        rank1.insert(42);

        let mut buf0 = [0i32; Q38_MAX_GPU_PENALTY_LEN];
        let mut buf1 = [0i32; Q38_MAX_GPU_PENALTY_LEN];
        let n0 = rank0.write_recent_tokens_i32(&mut buf0);
        let n1 = rank1.write_recent_tokens_i32(&mut buf1);
        assert_eq!(n0, Q38_MAX_GPU_PENALTY_LEN);
        assert_eq!(n1, Q38_MAX_GPU_PENALTY_LEN);
        assert_eq!(buf0, buf1);
        assert_eq!(buf0[0], 42);
        assert_eq!(buf0[1], 2047);
    }

    #[test]
    fn q38_d4_ssd_v5_rank_keys_and_contiguous_block_runs() {
        // Rank 0 preserves identity/key verbatim for island.rs matching; rank > 0 scopes via SHA-256.
        let (id0, ck0) = q38_v5_rank_scoped_keys("id_main", "ckpt_abc", 0, 4, 2, KvCacheDType::Fp8);
        assert_eq!(id0, "id_main");
        assert_eq!(ck0, "ckpt_abc");
        let (id1, ck1) = q38_v5_rank_scoped_keys("id_main", "ckpt_abc", 1, 4, 2, KvCacheDType::Fp8);
        let (id2, ck2) = q38_v5_rank_scoped_keys("id_main", "ckpt_abc", 2, 4, 2, KvCacheDType::Fp8);
        assert_ne!(id1, id0);
        assert_ne!(id1, id2);
        assert_ne!(ck1, ck2);
        assert_eq!(id1.len(), 64);
        assert_eq!(ck1.len(), 64);

        // Contiguous physical block run coalescing.
        assert_eq!(
            q38_v5_contiguous_block_runs(&[10, 11, 12, 20, 21, 5]),
            vec![(0, 10, 3), (3, 20, 2), (5, 5, 1)]
        );
        assert_eq!(
            q38_v5_contiguous_valid_block_runs(&[-1, 4, 5, 100, 7, 8], 64),
            vec![(1, 4, 2), (4, 7, 2)]
        );

        // Contract C-401 Pool 3 negative state_slot sentinel decoding.
        assert_eq!(decode_pool3_ckpt_state_slot(0), None);
        assert_eq!(decode_pool3_ckpt_state_slot(-1), None);
        assert_eq!(decode_pool3_ckpt_state_slot(-2), Some(0));
        assert_eq!(decode_pool3_ckpt_state_slot(-9), Some(7));
    }

    #[test]
    fn q38_d8_extended_decode_graph_ctx_tiers_beyond_4096() {
        let mut cfg = Sm75Config::default();
        cfg.max_model_len = 262_144;
        let max_ctx = resolve_q38_max_decode_graph_ctx(&cfg, 16_384, 1);
        assert_eq!(max_ctx, 262_144);
        assert_eq!(select_decode_graph_ctx_tier(17, max_ctx), Some((0, 256)));
        assert_eq!(select_decode_graph_ctx_tier(512, max_ctx), Some((1, 1024)));
        assert_eq!(select_decode_graph_ctx_tier(4096, max_ctx), Some((2, 4096)));
        // Context > 4096 stays in CUDA Graph across extended tiers!
        assert_eq!(select_decode_graph_ctx_tier(12_000, max_ctx), Some((3, 16_384)));
        assert_eq!(select_decode_graph_ctx_tier(60_000, max_ctx), Some((4, 65_536)));
        assert_eq!(select_decode_graph_ctx_tier(120_000, max_ctx), Some((5, 131_072)));
        assert_eq!(select_decode_graph_ctx_tier(262_144, max_ctx), Some((6, 262_144)));
        assert_eq!(select_decode_graph_ctx_tier(300_000, max_ctx), None);

        let k_4k = encode_tiered_decode_graph_bucket_key(1, 1, false, false, 2);
        let k_16k = encode_tiered_decode_graph_bucket_key(1, 1, false, false, 3);
        let k_262k = encode_tiered_decode_graph_bucket_key(1, 1, false, false, 6);
        assert_ne!(k_4k, k_16k);
        assert_ne!(k_16k, k_262k);
    }

    #[test]
    fn q38_d10_pack_meta_finite_serde_handles_infinity_sqnr() {
        // Default `Int8QuantSummary` starts with `min_sqnr_db = f32::INFINITY`; `PackQuantSummary`
        // MUST serialize strictly finite JSON without emitting `null` or breaking reload!
        let default_q = Int8QuantSummary::default();
        assert!(default_q.min_sqnr_db.is_infinite());
        let meta = Q38PackMeta {
            num_layers: 64,
            gdn_count: 48,
            attn_count: 16,
            any_gated_q: true,
            any_plain_q: false,
            full_attn_meta: vec![Q38FullAttnPackMeta {
                is_gated_q: true,
                k_scale: f32::INFINITY,
                v_scale: f32::NAN,
            }],
            quantized_tensors: 0,
            w8a16_tensors: 0,
            fp16_fallback_tensors: 0,
            quant_summary: PackQuantSummary::from(&default_q),
            spec_drafter_kind: Some("dspark".to_string()),
        };
        let json = serde_json::to_string(&meta).unwrap();
        assert!(!json.contains("null"), "finite pack meta must never emit null: {json}");
        let parsed: Q38PackMeta = serde_json::from_str(&json).unwrap();
        assert_eq!(parsed.num_layers, 64);
        assert!(parsed.full_attn_meta[0].k_scale.is_finite());
        assert!(parsed.full_attn_meta[0].v_scale.is_finite());
        assert!(parsed.quant_summary.min_sqnr_db.is_finite());
    }

    #[test]
    fn qwen38_tp_shard_layout_matches_tp1_tp2_tp4_tp8_and_dcp1_dcp2_dcp4() {
        let tp1 = compute_qwen38_tp_shard_layout(0, 1, 1, QWEN38_VOCAB_SIZE).unwrap();
        assert_eq!(
            (
                tp1.dcp,
                tp1.dcp_rank,
                tp1.head_tp,
                tp1.q_local,
                tp1.kv_local,
                tp1.inter_local,
                tp1.vocab_local
            ),
            (1, 0, 1, 24, 4, 17408, 248320)
        );

        let tp4 = compute_qwen38_tp_shard_layout(2, 4, 1, QWEN38_VOCAB_SIZE).unwrap();
        assert_eq!(
            (tp4.q_local, tp4.kv_local, tp4.kv_rank, tp4.inter_local, tp4.vocab_local),
            (6, 1, 2, 4352, 62080)
        );
        assert_eq!((tp4.gdn_q_local, tp4.gdn_v_local, tp4.gdn_conv_ch), (4, 12, 2560));

        // TP4 + DCP2: head_tp = 2, kv_local = 2, groups {0,1} -> kv_rank=0 and {2,3} -> kv_rank=1.
        for r in 0..4 {
            let s = compute_qwen38_tp_shard_layout(r, 4, 2, QWEN38_VOCAB_SIZE).unwrap();
            assert_eq!((s.dcp, s.dcp_rank, s.head_tp), (2, r % 2, 2));
            assert_eq!((s.q_local, s.kv_local, s.kv_rank), (6, 2, r / 2));
            assert_eq!((s.dcp * s.q_local) / s.kv_local, 6);
        }

        // TP4 + DCP4: head_tp = 1, kv_local = 4, kv_rank = 0.
        let tp4_d4 = compute_qwen38_tp_shard_layout(3, 4, 4, QWEN38_VOCAB_SIZE).unwrap();
        assert_eq!(
            (
                tp4_d4.dcp,
                tp4_d4.dcp_rank,
                tp4_d4.head_tp,
                tp4_d4.q_local,
                tp4_d4.kv_local,
                tp4_d4.kv_rank
            ),
            (4, 3, 1, 6, 4, 0)
        );

        // TP8 + DCP1 replicates KV across pairs (`kv_rank = (rank * 4) / 8`).
        let tp8_r0 = compute_qwen38_tp_shard_layout(0, 8, 1, QWEN38_VOCAB_SIZE).unwrap();
        let tp8_r1 = compute_qwen38_tp_shard_layout(1, 8, 1, QWEN38_VOCAB_SIZE).unwrap();
        let tp8_r7 = compute_qwen38_tp_shard_layout(7, 8, 1, QWEN38_VOCAB_SIZE).unwrap();
        assert_eq!(
            (tp8_r0.q_local, tp8_r0.kv_local, tp8_r0.kv_rank, tp8_r0.inter_local),
            (3, 1, 0, 2176)
        );
        assert_eq!(tp8_r1.kv_rank, 0);
        assert_eq!(tp8_r7.kv_rank, 3);
        assert_eq!(tp8_r7.vocab_local, 31040);

        // TP8 + DCP4: head_tp = 2, kv_local = 2, groups {0..3} -> kv_rank=0, {4..7} -> kv_rank=1.
        for r in 0..8 {
            let s = compute_qwen38_tp_shard_layout(r, 8, 4, QWEN38_VOCAB_SIZE).unwrap();
            assert_eq!((s.dcp, s.dcp_rank, s.head_tp), (4, r % 4, 2));
            assert_eq!((s.q_local, s.kv_local, s.kv_rank), (3, 2, r / 4));
            assert_eq!((s.dcp * s.q_local) / s.kv_local, 6);
        }

        // Invalid DCP > TP is rejected.
        assert!(compute_qwen38_tp_shard_layout(0, 2, 4, QWEN38_VOCAB_SIZE).is_err());

        // Verify DCP slot remapping and per-rank local visible length (`cp_interleave = 1`).
        let bt = [10i32, 20i32];
        assert_eq!(compute_q38_dcp_slot(2, 0, &bt, 0, 999), 10 * 16 + 0);
        assert_eq!(compute_q38_dcp_slot(2, 1, &bt, 0, 999), -1);
        assert_eq!(compute_q38_dcp_slot(2, 1, &bt, 1, 999), 10 * 16 + 0);
        assert_eq!(compute_q38_dcp_slot(2, 0, &bt, 31, 999), -1);
        assert_eq!(compute_q38_dcp_slot(2, 1, &bt, 31, 999), 10 * 16 + 15);
        assert_eq!(compute_q38_dcp_slot(2, 0, &bt, 32, 999), 20 * 16 + 0);
        assert_eq!(compute_q38_dcp_local_vis_len(0, 2, 0), 1);
        assert_eq!(compute_q38_dcp_local_vis_len(0, 2, 1), 0);
        assert_eq!(compute_q38_dcp_local_vis_len(31, 2, 0), 16);
        assert_eq!(compute_q38_dcp_local_vis_len(31, 2, 1), 16);
        assert_eq!(compute_q38_dcp_local_vis_len(32, 2, 0), 17);
        assert_eq!(compute_q38_dcp_local_vis_len(32, 2, 1), 16);
    }

    #[test]
    fn qwen38_rmsnorm_plus_one_pre_offset_helper_exact() {
        let raw = [-0.5f32, 0.0, 0.25, 1.5, -1.0];
        let encoded = f32_add_unit_offset_to_f16(&raw);
        let decoded: Vec<f32> = encoded.iter().map(|&bits| f16_bits_to_f32(bits)).collect();
        assert_eq!(decoded, vec![0.5, 1.0, 1.25, 2.5, 0.0]);
    }

    #[test]
    fn qwen38_runtime_meta_parses_3_to_1_gdn_full_attn_and_gate_type() {
        let cfg = r#"{
            "text_config": {
                "num_hidden_layers": 64,
                "hidden_size": 5120,
                "intermediate_size": 17408,
                "num_attention_heads": 24,
                "num_key_value_heads": 4,
                "head_dim": 256,
                "partial_rotary_factor": 0.25,
                "rope_theta": 10000000.0,
                "output_gate_type": "silu"
            }
        }"#;
        let meta = Qwen38RuntimeMeta::from_config_json(Some(cfg));
        assert_eq!(meta.num_layers, 64);
        assert_eq!(meta.rotary_dim, 64);
        assert!(!meta.gdn_gate_sigmoid);
        let full_attn_count = (0..meta.num_layers).filter(|&l| meta.is_full_attn(l)).count();
        assert_eq!(full_attn_count, 16);
        assert_eq!(meta.num_layers - full_attn_count, 48);
    }

    #[test]
    fn qwen38_pool3_gdn_checkpoint_bank_enforces_max_slots_single_alloc_and_budget() {
        let rt = CudaRuntime::new_mock(1, DEFAULT_MOCK_T10_MEM_BYTES);
        let stream = rt.create_stream().unwrap();
        let mut bank = CheckpointBank::<48>::new_gdn(4, 12, 2560, 0, 4, 8);
        assert_eq!(bank.capacity_slots(), 0);
        assert_eq!(bank.host_pinned_bytes(), 0); // Lazy-pinned HostStateSlab = 0 B at startup!
        assert!(!bank.has_committed(1, 2048));
        bank.ensure_slot(&rt, &stream, 1).unwrap();
        assert_eq!(bank.capacity_slots(), 4);
        // Hard upper-bound guard rejects `ckpt_slot >= max_slots`.
        assert!(bank.ensure_slot(&rt, &stream, 4).is_err());
        assert!(bank.ensure_slot(&rt, &stream, 9).is_err());

        bank.mark_committed(1, 2048);
        assert!(bank.has_committed(1, 2048));
        assert!(!bank.has_committed(1, 4096));
        bank.evict(1);
        assert!(!bank.has_committed(1, 2048));

        // Verify Qwen3.8 TP4 default Pool3 reservation (8 slots ~= 294 MiB).
        let full_bank = CheckpointBank::<48>::new_gdn(
            48,
            12,
            2560,
            0,
            DEFAULT_QWEN38_POOL3_MAX_SLOTS,
            32,
        );
        let bytes = full_bank.bytes_for_slots(DEFAULT_QWEN38_POOL3_MAX_SLOTS);
        assert!(bytes > 280 * 1024 * 1024 && bytes < 310 * 1024 * 1024);

        // Verify TP4/TP8 multi-rank KV DMA disjoint host offsets for Qwen3.8 FP8 KV blocks.
        let payload = 16 * 2 * QWEN38_PAGE_SIZE * 1 * 256; // 131,072 B/rank
        for r in 0..4 {
            assert_eq!(
                compute_rank_kv_dma_offset(r, payload, payload * 4).unwrap(),
                r * payload
            );
        }
        assert!(compute_rank_kv_dma_offset(3, payload, payload * 3).is_err());

        // Drift D3: Verify lazy-pinned `HostStateSlab` async D2H spill -> H2D restore bit-exact roundtrip + LRU cap.
        let mut spill_bank = CheckpointBank::<48>::new_gdn(2, 1, 16, 0, 2, 2);
        spill_bank.register_slot_hash(0, 0xAA01);
        spill_bank.ensure_slot(&rt, &stream, 0).unwrap();
        let ssm_b = spill_bank.primary_slot_bytes();
        let conv_b = spill_bank.secondary_slot_bytes();
        let pat_ssm: Vec<u8> = (0..ssm_b).map(|i| ((i * 7 + 3) & 0xFF) as u8).collect();
        let pat_conv: Vec<u8> = (0..conv_b).map(|i| ((i * 13 + 5) & 0xFF) as u8).collect();
        unsafe {
            rt.memcpy_h2d_async(spill_bank.primary[0].raw_mut_ptr(), &pat_ssm, &stream)
                .unwrap();
            rt.memcpy_h2d_async(spill_bank.secondary[0].raw_mut_ptr(), &pat_conv, &stream)
                .unwrap();
        }
        spill_bank.mark_committed(0, 2048);
        assert!(spill_bank.gpu_slot_matches_hash(0, 0xAA01));
        assert!(!spill_bank
            .spill_slot_to_host(&rt, &stream, Some(0xDEAD), 1)
            .unwrap());
        assert!(!spill_bank.has_host_spill(0xDEAD));
        assert!(spill_bank
            .spill_slot_to_host(&rt, &stream, Some(0xAA01), 0)
            .unwrap());
        assert!(spill_bank.host_pinned_bytes() > 0);
        assert!(!spill_bank.has_committed(0, -1));
        assert!(spill_bank.has_host_spill(0xAA01));

        // Restore host snapshot 0xAA01 into a DIFFERENT GPU slot (slot 1) and verify bit-exact!
        assert!(spill_bank
            .restore_host_to_gpu_slot(&rt, &stream, Some(0xAA01), 1)
            .unwrap());
        assert!(spill_bank.gpu_slot_matches_hash(1, 0xAA01));
        assert!(spill_bank.has_committed(1, 2048));
        let mut got_ssm = vec![0u8; ssm_b];
        let mut got_conv = vec![0u8; conv_b];
        unsafe {
            let s_src = (spill_bank.primary[0].as_ptr() as *const u8).add(ssm_b) as *const c_void;
            let c_src =
                (spill_bank.secondary[0].as_ptr() as *const u8).add(conv_b) as *const c_void;
            rt.memcpy_d2h_async(&mut got_ssm, s_src, &stream).unwrap();
            rt.memcpy_d2h_async(&mut got_conv, c_src, &stream).unwrap();
        }
        stream.synchronize().unwrap();
        assert_eq!(got_ssm, pat_ssm);
        assert_eq!(got_conv, pat_conv);

        // LRU cap = 2 evicts oldest when 3rd hash spills.
        spill_bank.mark_committed_with_hash(0, 4096, Some(0xAA02));
        spill_bank
            .spill_slot_to_host(&rt, &stream, Some(0xAA02), 0)
            .unwrap();
        spill_bank.mark_committed_with_hash(0, 6144, Some(0xAA03));
        spill_bank
            .spill_slot_to_host(&rt, &stream, Some(0xAA03), 0)
            .unwrap();
        assert_eq!(spill_bank.host_spill_len(), 2);
        assert!(!spill_bank.has_host_spill(0xAA01));
        assert!(spill_bank.has_host_spill(0xAA02));
        assert!(spill_bank.has_host_spill(0xAA03));
    }

    #[test]
    fn qwen38_spec_verify_and_graph_bucket_keys_exact() {
        let (emitted, acc, bonus, commit_idx) =
            q38_verify_draft_rows(&[10, 20, 99, 40], &[10, 20, 30]);
        assert_eq!(emitted, vec![10, 20, 99]);
        assert_eq!((acc, bonus, commit_idx), (2, 99, 2));

        let k_greedy = encode_tiered_decode_graph_bucket_key(1, 1, false, false, 0);
        let k_tier1 = encode_tiered_decode_graph_bucket_key(1, 1, false, false, 1);
        let k_spec = encode_tiered_decode_graph_bucket_key(8, 1, true, false, 0);
        let k_topk = encode_tiered_decode_graph_bucket_key(1, 1, false, true, 0);
        assert_ne!(k_greedy, k_tier1);
        assert_ne!(k_greedy, k_spec);
        assert_ne!(k_greedy, k_topk);
        assert_eq!(select_decode_graph_ctx_tier(17, 262_144), Some((0, 256)));
        assert_eq!(select_decode_graph_ctx_tier(512, 262_144), Some((1, 1024)));
        assert_eq!(select_decode_graph_ctx_tier(2048, 262_144), Some((2, 4096)));
    }

    #[test]
    fn qwen38_nvfp4_sk_policy_and_dspark_taps_exact() {
        assert_eq!(QWEN38_AUX_TARGET_LAYERS, [5, 19, 33, 47, 61]);
        let q38_nvfp4_ns = [2176usize, 4352, 5120, 8704, 17408, 31040, 62080, 124160, 248320];
        for &m in &[1usize, 8, 31, 32, 64, 69] {
            for &n in &q38_nvfp4_ns {
                assert_eq!(
                    q38_nvfp4_use_stream_k(m, n, true),
                    0,
                    "Qwen3.8 NVFP4 shape M={m}, N={n} must disable Stream-K"
                );
            }
        }
    }

    #[test]
    fn qwen38_delta_block_table_upload_span_grammar_mask_and_pack_meta() {
        let mut cached = vec![-1i32; 64];
        assert_eq!(q38_compute_block_table_upload_span(&[], &cached, 0, 64), None);
        let bt5 = [10, 11, 12, 13, 14];
        assert_eq!(
            q38_compute_block_table_upload_span(&bt5, &cached, 0, 64),
            Some((0, 5))
        );
        cached[..5].copy_from_slice(&bt5);
        assert_eq!(q38_compute_block_table_upload_span(&bt5, &cached, 5, 64), None);
        let bt6 = [10, 11, 12, 13, 14, 15];
        assert_eq!(
            q38_compute_block_table_upload_span(&bt6, &cached, 5, 64),
            Some((5, 6))
        );
        cached[5] = 15;
        let bt6_swapped = [10, 11, 99, 13, 14, 15];
        assert_eq!(
            q38_compute_block_table_upload_span(&bt6_swapped, &cached, 6, 64),
            Some((0, 6))
        );
        let bt2 = [10, 11];
        assert_eq!(
            q38_compute_block_table_upload_span(&bt2, &cached, 6, 64),
            Some((0, 2))
        );
        let bt90: Vec<i32> = (0..90).collect();
        cached.copy_from_slice(&bt90[..64]);
        assert_eq!(q38_compute_block_table_upload_span(&bt90, &cached, 64, 64), None);

        let mut hook = GrammarMaskHook::new(64, 2);
        let mask_words: Arc<[u32]> = Arc::from([0u32, (1u32 << 2) | (1u32 << 5)]);
        hook.set_slot_mask(0, Some(mask_words));
        let mut rank1_logits = vec![0x3C00u16; 32];
        let masked = q38_apply_grammar_mask_f16_shard(&hook, 0, 32, &mut rank1_logits);
        assert_eq!(masked, 30);
        assert_eq!(rank1_logits[2], 0x3C00u16);
        assert_eq!(rank1_logits[5], 0x3C00u16);
        assert_eq!(rank1_logits[0], 0xFC00u16);
        assert_eq!(q38_enforce_grammar_token(&hook, 0, 3, 64), 34);
        assert_eq!(q38_enforce_grammar_token(&hook, 0, 37, 64), 37);

        let meta = Q38PackMeta {
            num_layers: 64,
            gdn_count: 48,
            attn_count: 16,
            any_gated_q: true,
            any_plain_q: false,
            full_attn_meta: vec![Q38FullAttnPackMeta {
                is_gated_q: true,
                k_scale: 1.0,
                v_scale: 1.0,
            }],
            quantized_tensors: 120,
            w8a16_tensors: 1,
            fp16_fallback_tensors: 0,
            quant_summary: PackQuantSummary::default(),
            spec_drafter_kind: None,
        };
        let encoded = serde_json::to_vec(&meta).unwrap();
        let decoded: Q38PackMeta = serde_json::from_slice(&encoded).unwrap();
        assert_eq!(decoded, meta);
    }

    #[test]
    fn qwen38_dcp1_dcp2_dcp4_logical_block_mapping_and_vis_len_parity() {
        assert_eq!(q38_logical_page_size(1), 16);
        assert_eq!(q38_logical_page_size(2), 32);
        assert_eq!(q38_logical_page_size(4), 64);

        let bt: Vec<i32> = (0..16).map(|i| 200 + i * 5).collect();
        for dcp in [1usize, 2, 4] {
            let lps = q38_logical_page_size(dcp);
            let total_tokens = 4 * lps + 19;
            let req_blocks = total_tokens.div_ceil(lps);
            let active_bt = &bt[..req_blocks];

            for pos in 0..total_tokens {
                let expected_blk_idx = pos / lps;
                let expected_phys = active_bt[expected_blk_idx] as i64;
                let expected_off = ((pos / dcp) % QWEN38_PAGE_SIZE) as i64;

                let mut owners = 0usize;
                let mut total_local_vis = 0i32;
                let mut max_local_vis = 0i32;
                for rank in 0..dcp {
                    let g_slot = if dcp == 1 {
                        expected_phys * (QWEN38_PAGE_SIZE as i64) + expected_off
                    } else {
                        -999
                    };
                    let slot = compute_q38_dcp_slot(dcp, rank, active_bt, pos as i32, g_slot);
                    if pos % dcp == rank {
                        owners += 1;
                        assert_eq!(
                            slot,
                            expected_phys * (QWEN38_PAGE_SIZE as i64) + expected_off
                        );
                    } else {
                        assert_eq!(slot, -1);
                    }
                    let lv = compute_q38_dcp_local_vis_len(pos as i32, dcp, rank);
                    total_local_vis += lv;
                    max_local_vis = max_local_vis.max(lv);
                }
                assert_eq!(owners, 1);
                assert_eq!(total_local_vis, (pos + 1) as i32);
                assert_eq!(
                    (max_local_vis as usize).div_ceil(QWEN38_PAGE_SIZE),
                    (pos + 1).div_ceil(lps)
                );
            }

            assert_eq!(compute_q38_dcp_slot(dcp, 0, active_bt, -1, 42), -1);
            assert_eq!(
                compute_q38_dcp_slot(dcp, 0, active_bt, (req_blocks * lps) as i32, -1),
                -1
            );
            if dcp > 1 {
                assert_eq!(compute_q38_dcp_slot(dcp, 0, &[-1, -1], 0, 42), -1);
            }
        }
    }

    #[test]
    fn qwen38_pool3_restore_slot_isolation_and_logprobs_greedy_parity() {
        assert!(q38_should_restore_pool3_in_forward_step(
            Some(1),
            2,
            384,
            0,
            384,
            true
        ));
        assert!(!q38_should_restore_pool3_in_forward_step(
            Some(2),
            2,
            384,
            0,
            384,
            true
        ));
        assert!(!q38_should_restore_pool3_in_forward_step(
            Some(1),
            2,
            384,
            0,
            1024,
            true
        ));
        assert!(!q38_should_restore_pool3_in_forward_step(
            Some(1),
            2,
            0,
            0,
            0,
            true
        ));
        assert!(!q38_should_restore_pool3_in_forward_step(
            Some(1),
            2,
            384,
            0,
            384,
            false
        ));

        let mut slot_owner = vec![Some(10u64), Some(20u64)];
        let mut slot_uploaded_bt_len = vec![12usize, 6usize];
        let mut t0 = BoundedPenaltyTracker::new(Q38_MAX_GPU_PENALTY_LEN);
        for tok in [7u32, 8, 9] {
            t0.insert(tok);
        }
        let mut t1 = BoundedPenaltyTracker::new(Q38_MAX_GPU_PENALTY_LEN);
        t1.insert(50u32);
        let mut seq_seen_tokens = vec![t0, t1];
        clear_slot_host_tracking(
            &mut slot_owner,
            &mut slot_uploaded_bt_len,
            &mut seq_seen_tokens,
            0,
            11,
        );
        assert_eq!(slot_owner[0], Some(11));
        assert_eq!(slot_uploaded_bt_len[0], 0);
        assert!(seq_seen_tokens[0].is_empty());
        assert_eq!(slot_owner[1], Some(20));
        assert_eq!(slot_uploaded_bt_len[1], 6);
        assert!(seq_seen_tokens[1].contains(&50));
        let cached = [10i32, 11, 12, 13];
        assert_eq!(
            q38_compute_block_table_upload_span(
                &[10, 11, 12, 99],
                &cached,
                slot_uploaded_bt_len[0],
                64
            ),
            Some((0, 4))
        );

        let e_clamp = q38_build_token_logprob_entry(5, &[5, 6], &[4.0, 2.0], 3.999_999, 2);
        assert_eq!(e_clamp.logprob, 0.0f32);
        assert!(e_clamp
            .top_logprobs
            .iter()
            .all(|&(_, lp)| lp.is_finite() && lp <= 0.0));

        let e_inf = q38_build_token_logprob_entry(
            10,
            &[10, 20, 30, 40],
            &[f32::INFINITY, f32::INFINITY, 2.0, f32::NEG_INFINITY],
            f32::INFINITY,
            4,
        );
        let exp_tie = -(2.0f32).ln();
        assert!((e_inf.logprob - exp_tie).abs() < 1e-6);
        assert_eq!(e_inf.top_logprobs.len(), 3);
        assert_eq!(e_inf.top_logprobs[2], (30, -100.0));

        let e_empty = q38_build_token_logprob_entry(9, &[], &[], f32::NAN, 4);
        assert_eq!(e_empty.logprob, -100.0f32);
        assert!(e_empty.top_logprobs.is_empty());

        let sync = TpSyncState::new(4);
        let shards: [[f32; 4]; 4] = [
            [1.0, 4.25, f32::NAN, 0.0],
            [4.25, 2.0, -3.0, 1.5],
            [0.5, 4.25, 3.0, -1.0],
            [2.0, 1.0, 0.0, -2.0],
        ];
        let mut handles = Vec::new();
        for rank in 0..4usize {
            let s = Arc::clone(&sync);
            let row = shards[rank];
            handles.push(std::thread::spawn(move || {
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
                assert_eq!(greedy_no_lp[0], 1);
                assert_eq!(m_ids[0], greedy_no_lp[0]);
                let entry = q38_build_token_logprob_entry(m_ids[0], &m_ids, &m_vals, log_z[0], 4);
                assert_eq!(entry.token_id, greedy_no_lp[0]);
                assert!(entry.logprob.is_finite() && entry.logprob <= 0.0);
            }));
        }
        for h in handles {
            h.join().unwrap();
        }
    }

    #[test]
    fn q38_int8_chunk_rows_64_alignment_and_25m_single_pass() {
        assert_eq!(q38_int8_chunk_rows(Q38_INT8_ACT_SCRATCH_MAX_ELEMS, 5120), 5120);
        assert_eq!(q38_int8_chunk_rows(Q38_INT8_ACT_SCRATCH_MAX_ELEMS, 5120) % 64, 0);

        let cm_inter = q38_int8_chunk_rows(Q38_INT8_ACT_SCRATCH_MAX_ELEMS, 4352);
        assert_eq!(cm_inter, 6016);
        assert_eq!(cm_inter % 64, 0);
        assert!(cm_inter * 4352 <= Q38_INT8_ACT_SCRATCH_MAX_ELEMS);

        assert_eq!(q38_int8_chunk_rows(32 * 5120, 5120), 32);
        assert_eq!(q38_int8_chunk_rows(17 * 5120, 5120), 17);
    }

    #[test]
    fn q38_c203_bounded_32mib_vision_scatter_and_tail_chunk_mrope() {
        let h = 5120usize;
        let row_bytes = h * 2;
        let vis_rows = q38_vision_stage_chunk_rows(row_bytes, 0, 256 * 1024 * 1024);
        assert_eq!(vis_rows, 3276);
        assert!(vis_rows * row_bytes <= Q38_VISION_STAGE_MAX_BYTES);
        assert!(((vis_rows * row_bytes + 255) & !255) <= Q38_VISION_STAGE_MAX_BYTES);

        let ds_rows = q38_vision_stage_chunk_rows(row_bytes, 4, 256 * 1024 * 1024);
        assert_eq!(ds_rows, 3275);
        let ds_aligned = ((ds_rows * row_bytes + 255) & !255) + ((ds_rows * 4 + 255) & !255);
        assert!(ds_aligned <= Q38_VISION_STAGE_MAX_BYTES);

        let tight_avail = 4 * 1024 * 1024;
        let tight_ds_rows = q38_vision_stage_chunk_rows(row_bytes, 4, tight_avail);
        let tight_ds_aligned =
            ((tight_ds_rows * row_bytes + 255) & !255) + ((tight_ds_rows * 4 + 255) & !255);
        assert!(tight_ds_aligned <= tight_avail);

        let tail_len = 32usize;
        let tail_mrope: [Vec<i32>; 3] = [
            (100..100 + tail_len as i32).collect(),
            (100..100 + tail_len as i32).collect(),
            (100..100 + tail_len as i32).collect(),
        ];
        let tail_plan = StepPlan {
            step_id: 2,
            sequences: vec![SequenceStep {
                seq_id: 7,
                token_ids: vec![42; tail_len],
                context_len: 132,
                is_prefill: true,
                is_final_prefill_chunk: true,
                vision_token_positions: Vec::new(),
                ..Default::default()
            }],
            total_tokens: tail_len as u32,
            is_pure_decode: false,
            spec_k: 0,
            vision: Some(VisionBatch {
                num_images: 0,
                tokens_per_image: Vec::new(),
                grid_thw: Vec::new(),
                patch_embeds_f16: Vec::new(),
                deepstack_embeds: Vec::new(),
                mrope_pos_ids: tail_mrope.clone(),
                mrope_position_delta: 0,
                mm_block_hashes: Vec::new(),
            }),
        };
        let tail_ops = q38_collect_vision_scatter_ops(&tail_plan, &[0, tail_len as i32], tail_len);
        assert!(tail_ops.is_empty());
        let h_pos_tail: Vec<i32> = (100..100 + tail_len as i32).collect();
        let flat_tail = q38_build_step_mrope_3d_positions(&tail_plan, &h_pos_tail, &[0])
            .unwrap()
            .expect("text-only tail chunk must retain 3D MRoPE");
        assert_eq!(flat_tail, flatten_mrope_3d_positions(&tail_mrope).unwrap());

        let mixed_plan = StepPlan {
            step_id: 3,
            sequences: vec![
                SequenceStep {
                    seq_id: 1,
                    token_ids: vec![9],
                    context_len: 51,
                    is_prefill: false,
                    is_final_prefill_chunk: true,
                    vision_token_positions: Vec::new(),
                    ..Default::default()
                },
                tail_plan.sequences[0].clone(),
            ],
            total_tokens: (1 + tail_len) as u32,
            is_pure_decode: false,
            spec_k: 0,
            vision: tail_plan.vision.clone(),
        };
        let mut h_pos_mixed = vec![50i32];
        h_pos_mixed.extend_from_slice(&h_pos_tail);
        let flat_mixed = q38_build_step_mrope_3d_positions(&mixed_plan, &h_pos_mixed, &[0, 1])
            .unwrap()
            .expect("mixed decode + multimodal prefill chunk must apply 3D MRoPE");
        assert_eq!(flat_mixed.len(), 3 * (1 + tail_len));
        assert_eq!(flat_mixed[0], 50);
        assert_eq!(flat_mixed[1 + tail_len], 50);
        assert_eq!(flat_mixed[2 * (1 + tail_len)], 50);

        let rt = CudaRuntime::new_mock(1, DEFAULT_MOCK_T10_MEM_BYTES);
        let stream = rt.create_stream().unwrap();
        let total_toks = 4096usize;
        let mut arena = StaticArena::new(&rt, 80 * 1024 * 1024).unwrap();
        let d_residual = arena.alloc(total_toks * row_bytes).unwrap();
        unsafe {
            rt.memset_zero_async(d_residual.as_mut_ptr(), total_toks * row_bytes, &stream)
                .unwrap();
        }
        let n_vis = 4000usize;
        let mut vis_positions = Vec::with_capacity(n_vis);
        for i in 0..n_vis {
            let pos = if i < 2000 { 4 + i } else { 20 + i };
            vis_positions.push(pos as u32);
        }
        let mut patch_embeds_f16 = vec![0u16; n_vis * h];
        for r in 0..n_vis {
            let tag = ((r + 1) & 0xFFFF) as u16;
            patch_embeds_f16[r * h] = tag;
            patch_embeds_f16[r * h + h - 1] = tag ^ 0x5A5A;
        }
        let scatter_plan = StepPlan {
            step_id: 4,
            sequences: vec![SequenceStep {
                seq_id: 9,
                token_ids: vec![1; total_toks],
                context_len: total_toks as u32,
                is_prefill: true,
                is_final_prefill_chunk: false,
                vision_token_positions: vis_positions.clone(),
                ..Default::default()
            }],
            total_tokens: total_toks as u32,
            is_pure_decode: false,
            spec_k: 0,
            vision: None,
        };
        let ops = q38_collect_vision_scatter_ops(&scatter_plan, &[0, total_toks as i32], total_toks);
        assert_eq!(ops.len(), n_vis);
        let used_before = arena.used_bytes();
        unsafe {
            scatter_vision_embeds_bounded(
                &rt,
                &stream,
                &mut arena,
                d_residual.as_mut_ptr(),
                &patch_embeds_f16,
                &ops,
                h,
            )
            .unwrap();
        }
        assert_eq!(arena.used_bytes(), used_before);
        assert!(arena.peak_used_bytes() - used_before <= Q38_VISION_STAGE_MAX_BYTES);

        let mut host_res = vec![0u16; total_toks * h];
        unsafe {
            rt.memcpy_d2h_async(
                bytemuck::cast_slice_mut(&mut host_res),
                d_residual.as_ptr(),
                &stream,
            )
            .unwrap();
        }
        assert_eq!(host_res[0], 0);
        assert_eq!(host_res[2008 * h], 0);
        for check_r in [0usize, 1999, 2000, 3275, 3276, 3999] {
            let dst = vis_positions[check_r] as usize;
            let tag = ((check_r + 1) & 0xFFFF) as u16;
            assert_eq!(host_res[dst * h], tag);
            assert_eq!(host_res[dst * h + h - 1], tag ^ 0x5A5A);
        }
        assert_eq!(64u32.clamp(1, MAX_VISION_IMAGES), 64);
        assert_eq!(128u32.clamp(1, MAX_VISION_IMAGES), 128);
    }

    #[test]
    fn q38_c301_decode_mrope_delta_and_mixed_batch_continuity() {
        let tail_len = 8usize;
        let tail_mrope: [Vec<i32>; 3] = [
            (20..20 + tail_len as i32).collect(),
            (20..20 + tail_len as i32).collect(),
            (20..20 + tail_len as i32).collect(),
        ];
        let decode_linear_pos = 120i32;
        let decode_delta = -45i32;
        let decode_rope_pos = crate::rope_pos_with_delta(decode_linear_pos, decode_delta);
        assert_eq!(decode_rope_pos, 75);
        assert_eq!(crate::rope_pos_with_delta(10, -45), 0);
        assert_eq!(crate::rope_pos_with_delta(120, 0), 120);

        let mixed_plan = StepPlan {
            step_id: 9,
            sequences: vec![
                SequenceStep {
                    seq_id: 1,
                    token_ids: vec![77],
                    context_len: (decode_linear_pos + 1) as u32,
                    is_prefill: false,
                    is_final_prefill_chunk: true,
                    mrope_position_delta: decode_delta,
                    ..Default::default()
                },
                SequenceStep {
                    seq_id: 2,
                    token_ids: vec![88; tail_len],
                    context_len: 40,
                    is_prefill: true,
                    is_final_prefill_chunk: true,
                    ..Default::default()
                },
            ],
            total_tokens: (1 + tail_len) as u32,
            is_pure_decode: false,
            spec_k: 0,
            vision: Some(VisionBatch {
                num_images: 0,
                tokens_per_image: Vec::new(),
                grid_thw: Vec::new(),
                patch_embeds_f16: Vec::new(),
                deepstack_embeds: Vec::new(),
                mrope_pos_ids: tail_mrope,
                mrope_position_delta: -12,
                mm_block_hashes: Vec::new(),
            }),
        };
        let mut h_rope_mixed = vec![decode_rope_pos];
        h_rope_mixed.extend(32..32 + tail_len as i32);
        let flat = q38_build_step_mrope_3d_positions(&mixed_plan, &h_rope_mixed, &[0, 1])
            .unwrap()
            .expect("mixed decode-with-delta + multimodal prefill must build 3D MRoPE");
        let n = 1 + tail_len;
        assert_eq!(flat.len(), 3 * n);
        assert_eq!(flat[0], 75);
        assert_eq!(flat[n], 75);
        assert_eq!(flat[2 * n], 75);
        assert_eq!(flat[1], 20);
        assert_eq!(flat[n + 1], 20);
        assert_eq!(flat[2 * n + 1], 20);
    }
}
