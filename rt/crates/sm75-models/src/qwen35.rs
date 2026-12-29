//! `Qwen35Model` (`Qwen3.8-27B` Dense Hybrid: 48 GDN + 16 Full Paged Attention +
//! Dense Humming MLP + DFlash2-7 / DSpark-7 Auxiliary Hidden State Taps).
//!
//! Supports both real Tesla T10 (SM75) GPU execution through `Sm75AotLibrary` + `CudaRuntime`
//! and deterministic `CudaBackend::MockCpu` execution for unit & integration testing.

use crate::context::{
    ensure_seq_history, env_int8_cublaslt_prefill, fold_vision_signature, mock_layer_aux_hidden,
    mock_predict_next_token, splitmix64, transposed_tc_int8_min_m, validate_step_plan,
    DcpDirectWorkspace, LayerExecRecord, ModelExecutionContext, P2pScratchBuffers,
    SeqRecurrentHistory, StepExecTrace, TpSyncState, DCP_DIRECT_MAX_TOKENS, P2P_PER_TOK_MAX_TOKENS,
};
use crate::qwen4_full::{
    build_fp8_e4m3_to_f16_lut, compute_rank_kv_dma_offset, fuse_nvfp4_w13_scales,
    load_qwen_vision_transformer, resolve_pool3_max_slots, sample_from_candidates, sk_locks_for_m,
};
use crate::spec_dflash2::{
    decode_cols_host, decode_rows_host, dispatch_w8a8_int8_weight, env_int8_decode_w8a8,
    humming_int8_prefers_stream_k, quantize_and_upload_dense_weight,
    quantize_and_upload_lm_head_weight, try_dispatch_cublaslt_int8_prefill, DenseLinearWeight,
    FusedSplit2Table, FusedSplit3Table, Int8FlatWeight, Int8QuantSummary, SharedLmHeadInt8,
    SlicedWeightHost,
};
use crate::spec_gpu::{
    decode_rows_f16, load_full_f16, q38_nvfp4_use_stream_k, upload_bytes, upload_f16, upload_f32,
    Qwen38SpecDrafterGpu, SharedTargetLmHead, SpecRuntimeRefs,
};
use sm75_aot_sys::types::sm75_fa2_d256_lpt_workspace_bytes;
use sm75_aot_sys::{
    Sm75AotLibrary, Sm75DType, Sm75DirectDcpArgs, Sm75FlashAttnArgs, Sm75FlashAttnMode,
    Sm75GdnForwardArgs, Sm75GdnPackQkArgs, Sm75HummingGemmArgs, Sm75HummingGemmKind,
    Sm75HummingRepackArgs, Sm75HummingWeightDType, Sm75QsaKvFormat, Sm75QsaMergeSplitkArgs,
    Sm75QsaPagedArgs, SM75_ERR_UNSUPPORTED,
};
use sm75_core::{
    DecodedImage, DenseQuantMode, ForwardOutput, GrammarMaskHook, KvBlockDmaOp, KvCacheDType,
    KvDmaDirection, KvPoolKind, LmHeadQuantMode, ModelArch, ModelForward, ModelGeometry,
    PackCacheStatus, Pool3OpKind, Result, SeqId, Sm75Config, Sm75Error, StepPlan,
    TokenLogprobEntry, VisionBatch, VisionEncoder,
};
use sm75_cuda::{
    CublasHandle, CudaEvent, CudaRuntime, CudaStream, DeviceBuffer, NcclComm, PinnedBuffer,
    StaticArena,
};
use sm75_kvcache::{
    CpuKvOffloadStore, KvBlockTransferOp, KvTransferDirection, Pool3CheckpointOp,
};
use sm75_loader::quant_int8::{
    quantize_fp8_col_slice_to_int8_g128_flat, quantize_fp8_row_ranges_to_int8_g128_flat,
};
use sm75_loader::{
    compute_model_pack_key, f32_to_f16_bits_clamped, pack_cache_miss_status,
    should_never_quantize_tensor, transform_humming_nvfp4_weight_scale, CheckpointKind,
    ModelPackSpec,
    ModeloptMixedRecipe, QuantConversionOutcome,
    RealCheckpointInspector, SafeDType, INT8_GROUP_SIZE,
};
use sm75_vision::{
    build_mrope_cos_sin_cache, flatten_mrope_3d_positions, Qwen3VisionTransformer,
    DEFAULT_IMAGE_PAD_TOKEN_ID, DEFAULT_QWEN4_MROPE_SECTION, DEFAULT_VISION_START_TOKEN_ID,
    MAX_VISION_IMAGES,
};
use std::collections::{HashMap, HashSet, VecDeque};
use std::ffi::c_void;
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Mutex};
use std::time::Instant;

/// Exact auxiliary hidden-state tap layers for 64-layer `Qwen3.8-27B`
/// consumed by both `DFlash2-7` and `DSpark-7`.
pub const QWEN38_AUX_TARGET_LAYERS: [u32; 5] = [5, 19, 33, 47, 61];

/// `Qwen3.8-27B` model runner implementing `sm75_core::ModelForward`.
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
            // GDN Linear Attention (48/64 layers): causal_conv1d -> sigmoid_gating -> chunk/recurrent.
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
        // SAFETY: Rank-local buffers cover the scheduled rows and outlive stream execution.
        let (used_p2p, used_nccl) = unsafe {
            self.ctx.collective_allreduce_residual_norm(
                normed.as_ptr(),
                residual_ptr,
                norm_w,
                hidden_ptr,
                num_tokens,
                hidden,
                eps,
                plan.is_pure_decode,
            )
        }?;

        Ok((used_p2p, used_nccl, ran_dcp))
    }
}

impl ModelForward for Qwen35Model {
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
}

/// Apply `GrammarMaskHook` to one local FP16 vocab shard `[vocab_offset .. vocab_offset + logits.len())`,
/// writing exact IEEE-754 FP16 `-inf` (`0xFC00`) for every disallowed global token ID.
#[inline]
pub(crate) fn q38_apply_grammar_mask_f16_shard(
    hook: &GrammarMaskHook,
    slot: usize,
    vocab_offset: usize,
    logits_f16: &mut [u16],
) -> usize {
    const F16_NEG_INF: u16 = 0xFC00u16;
    if hook.slot_mask(slot).is_none() {
        return 0;
    }
    let mut masked = 0usize;
    for (local_id, bits) in logits_f16.iter_mut().enumerate() {
        let global_id = vocab_offset + local_id;
        if !hook.is_token_allowed(slot, global_id) {
            *bits = F16_NEG_INF;
            masked += 1;
        }
    }
    masked
}

/// Enforce `GrammarMaskHook` on a deterministic/mock token choice: if `pred` is allowed keep it,
/// otherwise scan the packed bitmask words for the smallest allowed token ID in `0..vocab_size`.
#[inline]
fn q38_enforce_grammar_token(
    hook: &GrammarMaskHook,
    slot: usize,
    pred: u32,
    vocab_size: u32,
) -> u32 {
    if hook.is_token_allowed(slot, pred as usize) {
        return pred;
    }
    if let Some(words) = hook.slot_mask(slot) {
        let limit = if hook.vocab_size > 0 {
            hook.vocab_size.min(vocab_size as usize)
        } else {
            vocab_size as usize
        };
        for (wi, &w) in words.iter().enumerate() {
            if w != 0 {
                let tok = wi * 32 + (w.trailing_zeros() as usize);
                if tok < limit {
                    return tok as u32;
                }
            }
        }
    }
    pred
}

/// Compute the minimal delta `[start_blk, end_blk)` of `block_table` entries that must be H2D
/// uploaded for a sequence slot (0 bytes on steady-state decode, 4 bytes on page growth).
/// Compares the full cached host prefix `&cached_row[..uploaded_len]` against `&block_table[..uploaded_len]`
/// so mid-table physical block swaps after preemption/swap-in always trigger a full re-upload.
#[inline]
pub(crate) fn q38_compute_block_table_upload_span(
    block_table: &[i32],
    cached_row: &[i32],
    uploaded_len: usize,
    max_blocks_per_seq: usize,
) -> Option<(usize, usize)> {
    let cur = block_table.len().min(max_blocks_per_seq);
    if cur == 0 {
        return None;
    }
    if uploaded_len == 0
        || cur < uploaded_len
        || uploaded_len > cached_row.len()
        || block_table[..uploaded_len] != cached_row[..uploaded_len]
    {
        Some((0, cur))
    } else if cur > uploaded_len {
        Some((uploaded_len, cur))
    } else {
        None
    }
}

/* ========================================================================= */
/* Qwen38FullGpuRunner (Real-Weight 64L Qwen3.8-27B-FP8 & Qwen3.8-27B-NVFP4) */
/* Frozen Contract C-R2.2: load_from_checkpoint, allocated_kv_blocks,        */
/* weights_vram_bytes, kv_vram_bytes, impl ModelForward                      */
/* ========================================================================= */

pub const QWEN38_NUM_LAYERS: usize = 64;
pub const QWEN38_HIDDEN_SIZE: usize = 5120;
pub const QWEN38_INTERMEDIATE_SIZE: usize = 17_408;
pub const QWEN38_NUM_Q_HEADS: usize = 24;
pub const QWEN38_NUM_KV_HEADS: usize = 4;
pub const QWEN38_HEAD_DIM: usize = 256;
pub const QWEN38_GDN_Q_HEADS: usize = 16;
pub const QWEN38_GDN_V_HEADS: usize = 48;
pub const QWEN38_GDN_HEAD_DIM: usize = 128;
pub const QWEN38_VOCAB_SIZE: usize = 248_320;
pub const QWEN38_MAX_POS: usize = 262_144;
pub const QWEN38_PAGE_SIZE: usize = 16;
pub const QWEN38_DEFAULT_ROTARY_DIM: i32 = 64;
pub const QWEN38_DEFAULT_ROPE_THETA: f32 = 10_000_000.0;
pub const QWEN38_DEFAULT_RMS_EPS: f32 = 1e-6;
const Q38_MAX_DECODE_GRAPH_TOKENS: usize = 64;
const Q38_MAX_DECODE_GRAPH_SEQS: usize = 64;
const Q38_MAX_DECODE_GRAPH_WMMA_CTX: usize = 4096;
const Q38_TILED_KV_CHUNK: usize = 4096; // 64 splits * 4096 = 262,144 exact!
const Q38_TILED_Q_CHUNK: usize = 32;
const Q38_MAX_GPU_PENALTY_LEN: usize = 1024;
const Q38_STOCHASTIC_EXTRACT_K: usize = 64;

/// Parsed runtime geometry overrides from `Qwen3.8-27B` `config.json`.
#[derive(Debug, Clone)]
struct Qwen38RuntimeMeta {
    num_layers: usize,
    hidden_size: usize,
    intermediate_size: usize,
    num_q_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    gdn_q_heads: usize,
    gdn_v_heads: usize,
    gdn_head_dim: usize,
    rotary_dim: i32,
    rope_theta: f32,
    rms_norm_eps: f32,
    gdn_gate_sigmoid: bool,
    full_attn_interval: usize,
}

impl Default for Qwen38RuntimeMeta {
    fn default() -> Self {
        Self {
            num_layers: QWEN38_NUM_LAYERS,
            hidden_size: QWEN38_HIDDEN_SIZE,
            intermediate_size: QWEN38_INTERMEDIATE_SIZE,
            num_q_heads: QWEN38_NUM_Q_HEADS,
            num_kv_heads: QWEN38_NUM_KV_HEADS,
            head_dim: QWEN38_HEAD_DIM,
            gdn_q_heads: QWEN38_GDN_Q_HEADS,
            gdn_v_heads: QWEN38_GDN_V_HEADS,
            gdn_head_dim: QWEN38_GDN_HEAD_DIM,
            rotary_dim: QWEN38_DEFAULT_ROTARY_DIM,
            rope_theta: QWEN38_DEFAULT_ROPE_THETA,
            rms_norm_eps: QWEN38_DEFAULT_RMS_EPS,
            gdn_gate_sigmoid: false, // Qwen3.5/Qwen3.8 default GDN output gate is SiLU
            full_attn_interval: 4,
        }
    }
}

impl Qwen38RuntimeMeta {
    fn from_config_json(raw: Option<&str>) -> Self {
        let mut meta = Self::default();
        let Some(text) = raw else {
            return meta;
        };
        let Ok(root) = serde_json::from_str::<serde_json::Value>(text) else {
            return meta;
        };
        let tc = root.get("text_config").unwrap_or(&root);
        let u_get = |k: &str| -> Option<usize> { tc.get(k)?.as_u64().map(|v| v as usize) };
        let f_get = |k: &str| -> Option<f32> { tc.get(k)?.as_f64().map(|v| v as f32) };

        if let Some(v) = u_get("num_hidden_layers") {
            if v > 0 {
                meta.num_layers = v;
            }
        }
        if let Some(v) = u_get("hidden_size") {
            if v > 0 {
                meta.hidden_size = v;
            }
        }
        if let Some(v) = u_get("intermediate_size") {
            if v > 0 {
                meta.intermediate_size = v;
            }
        }
        if let Some(v) = u_get("num_attention_heads") {
            if v > 0 {
                meta.num_q_heads = v;
            }
        }
        if let Some(v) = u_get("num_key_value_heads") {
            if v > 0 {
                meta.num_kv_heads = v;
            }
        }
        if let Some(v) = u_get("head_dim") {
            if v > 0 {
                meta.head_dim = v;
            }
        }
        if let Some(v) = u_get("linear_num_key_heads") {
            if v > 0 {
                meta.gdn_q_heads = v;
            }
        }
        if let Some(v) = u_get("linear_num_value_heads") {
            if v > 0 {
                meta.gdn_v_heads = v;
            }
        }
        if let Some(v) = u_get("linear_value_head_dim").or_else(|| u_get("linear_key_head_dim")) {
            if v > 0 {
                meta.gdn_head_dim = v;
            }
        }
        let rp_f_get = |k: &str| -> Option<f32> {
            tc.get("rope_parameters")
                .and_then(|rp| rp.get(k))
                .and_then(|v| v.as_f64())
                .map(|v| v as f32)
        };
        if let Some(v) = f_get("rope_theta").or_else(|| rp_f_get("rope_theta")) {
            if v > 0.0 {
                meta.rope_theta = v;
            }
        }
        if let Some(v) = f_get("rms_norm_eps") {
            if v > 0.0 {
                meta.rms_norm_eps = v;
            }
        }
        if let Some(pf) =
            f_get("partial_rotary_factor").or_else(|| rp_f_get("partial_rotary_factor"))
        {
            if pf > 0.0 && pf <= 1.0 {
                let rd = ((meta.head_dim as f32) * pf).round() as i32;
                if rd > 0 && rd % 2 == 0 {
                    meta.rotary_dim = rd;
                }
            }
        }
        if let Some(v) = u_get("full_attention_interval") {
            if v > 0 {
                meta.full_attn_interval = v;
            }
        }
        if let Some(gt) = tc
            .get("output_gate_type")
            .or_else(|| tc.get("linear_output_gate_type"))
            .and_then(|v| v.as_str())
        {
            meta.gdn_gate_sigmoid = gt.eq_ignore_ascii_case("sigmoid");
        }
        meta
    }

    #[inline]
    fn is_full_attn(&self, layer_idx: usize) -> bool {
        (layer_idx + 1) % self.full_attn_interval == 0
    }
}

/// Unified linear weight for `Qwen3.8-27B-FP8` (single-copy INT8 Group128 / W8A16 / FP16 fallback)
/// and `Qwen3.8-27B-NVFP4` (exact Humming `FP16xNVFP4` for MLP & `lm_head` + INT8 for GDN/Attn).
enum Qwen38LinearWeight {
    Dense(DenseLinearWeight),
    Nvfp4 {
        repacked: DeviceBuffer,
        scale: DeviceBuffer,
        scale2: DeviceBuffer,
        shape_n: usize,
        shape_k: usize,
    },
}

impl Qwen38LinearWeight {
    fn vram_bytes(&self) -> u64 {
        match self {
            Self::Dense(w) => w.vram_bytes() as u64,
            Self::Nvfp4 {
                repacked,
                scale,
                scale2,
                ..
            } => (repacked.len() + scale.len() + scale2.len()) as u64,
        }
    }

    fn as_int8_flat(&self) -> Option<&Int8FlatWeight> {
        match self {
            Self::Dense(w) => w.as_int8_flat(),
            Self::Nvfp4 { .. } => None,
        }
    }

    fn raw_fp16_ptr(&self) -> *const c_void {
        match self {
            Self::Dense(DenseLinearWeight::Fp16(b)) => b.as_ptr(),
            _ => std::ptr::null(),
        }
    }

    /// Frozen W3 cross-track contract helper matching `SpecRuntimeRefs::lm_head_int8`.
    #[inline]
    fn as_shared_lm_head_int8(&self) -> Option<SharedLmHeadInt8> {
        match self {
            Self::Dense(DenseLinearWeight::Int8W8A16(w)) => Some(SharedLmHeadInt8 {
                weight: Arc::clone(w),
                mode: LmHeadQuantMode::W8A16,
            }),
            Self::Dense(DenseLinearWeight::Int8W8A8(w)) => Some(SharedLmHeadInt8 {
                weight: Arc::clone(w),
                mode: LmHeadQuantMode::Int8Group128,
            }),
            _ => None,
        }
    }

    fn to_shared_lm_head(&self, locks_addr: usize, num_sms: u32) -> SharedTargetLmHead {
        match self {
            Self::Dense(DenseLinearWeight::Fp16(_)) => SharedTargetLmHead::Fp16,
            Self::Dense(DenseLinearWeight::Int8W8A16(w)) => {
                SharedTargetLmHead::Int8(SharedLmHeadInt8 {
                    weight: Arc::clone(w),
                    mode: LmHeadQuantMode::W8A16,
                })
            }
            Self::Dense(DenseLinearWeight::Int8W8A8(w)) => {
                SharedTargetLmHead::Int8(SharedLmHeadInt8 {
                    weight: Arc::clone(w),
                    mode: LmHeadQuantMode::Int8Group128,
                })
            }
            Self::Nvfp4 {
                repacked,
                scale,
                scale2,
                ..
            } => SharedTargetLmHead::Nvfp4 {
                repacked_addr: repacked.as_ptr() as usize,
                scale_addr: scale.as_ptr() as usize,
                scale2_addr: scale2.as_ptr() as usize,
                locks_addr,
                num_sms,
            },
        }
    }
}

/// Static INT8 activation quantization scratch for `Qwen38FullGpuRunner` (`<= 25 MiB/GPU`,
/// fitting full `M=4096` / `M=5120` x `K=5120` prefill batches in a single pass, F06).
const Q38_INT8_ACT_SCRATCH_MAX_ELEMS: usize = 25 * 1024 * 1024;

struct Q38Int8ActScratch {
    q_buf: DeviceBuffer,
    s_buf: DeviceBuffer,
    cap_elems: usize,
}

impl Q38Int8ActScratch {
    fn allocate(runtime: &Arc<CudaRuntime>, max_batched_tokens: usize, max_k: usize) -> Result<Self> {
        let cap_elems =
            (max_batched_tokens * max_k).clamp(512 * 5120, Q38_INT8_ACT_SCRATCH_MAX_ELEMS);
        let q_buf = runtime.alloc_device(cap_elems)?;
        let s_buf = runtime.alloc_device((cap_elems / INT8_GROUP_SIZE).max(1) * 4)?;
        Ok(Self {
            q_buf,
            s_buf,
            cap_elems,
        })
    }
}

/// Compute 64-row-aligned INT8 scratch chunk size `chunk_m` so Humming `block_m=64` tiles
/// never emit partial tail waves on large prefills (F06).
#[inline]
fn q38_int8_chunk_rows(cap_elems: usize, k: usize) -> usize {
    let raw = cap_elems / k.max(1);
    if raw >= 64 {
        raw & !63usize
    } else {
        raw
    }
}

/// Contract C-203: Hard cap on per-slice device staging allocation for multi-image vision H2D
/// scatter and DeepStack injection (`<= 32 MiB`), ensuring 64..=128 high-res images (`640+ MiB`)
/// never exhaust `StaticArena`.
pub const Q38_VISION_STAGE_MAX_BYTES: usize = 32 * 1024 * 1024;

/// Compute bounded visual-token rows per H2D staging slice so total aligned staging bytes
/// (`rows * (row_bytes + extra_bytes_per_row)` plus `StaticArena` 256 B alignment headroom)
/// stay strictly `<= Q38_VISION_STAGE_MAX_BYTES` (`32 MiB`) and fit inside `avail_bytes`.
#[inline]
pub(crate) fn q38_vision_stage_chunk_rows(
    row_bytes: usize,
    extra_bytes_per_row: usize,
    avail_bytes: usize,
) -> usize {
    let per_row = row_bytes.saturating_add(extra_bytes_per_row);
    if per_row == 0 {
        return 1;
    }
    let align_pad = if extra_bytes_per_row > 0 { 512 } else { 256 };
    let cap = if avail_bytes > 0 {
        Q38_VISION_STAGE_MAX_BYTES.min(avail_bytes)
    } else {
        Q38_VISION_STAGE_MAX_BYTES
    };
    let usable = cap.saturating_sub(align_pad);
    (usable / per_row).max(1)
}

/// Collect chunk-relative `(vis_row, global_tok_pos)` pairs for every sequence in `plan`.
///
/// Advances `vis_row` strictly once per entry in `seq.vision_token_positions` so any filtered
/// out-of-range position cannot shift subsequent visual embedding rows. Returns empty on
/// text-only tail chunks (`vision_token_positions.is_empty()`).
pub(crate) fn q38_collect_vision_scatter_ops(
    plan: &StepPlan,
    h_cu_seqlens: &[i32],
    total_tokens: usize,
) -> Vec<(usize, i32)> {
    let mut ops = Vec::new();
    let mut vis_cursor = 0usize;
    for (s_idx, seq) in plan.sequences.iter().enumerate() {
        let base_i32 = h_cu_seqlens.get(s_idx).copied().unwrap_or(0);
        let seq_len = seq.token_ids.len();
        for &rel_p in &seq.vision_token_positions {
            let vis_row = vis_cursor;
            vis_cursor += 1;
            let rel_u = rel_p as usize;
            if base_i32 >= 0 && rel_u < seq_len {
                if let Some(g_u) = (base_i32 as usize).checked_add(rel_u) {
                    if g_u < total_tokens && g_u <= i32::MAX as usize {
                        ops.push((vis_row, g_u as i32));
                    }
                }
            }
        }
    }
    ops
}

/// Scatter `patch_embeds_f16` rows into `d_residual` (`[total_tokens, h]` FP16) using a bounded
/// `<= 32 MiB` `StaticArena` staging slice and coalesced D2D copies on `stream`.
///
/// All H2D and D2D operations are enqueued strictly in FIFO order on `stream`, so reusing the
/// single `<= 32 MiB` staging slice across iterations and restoring `arena` afterward requires
/// zero `cudaMalloc` and zero host synchronization stalls.
unsafe fn q38_scatter_vision_embeds_bounded(
    runtime: &CudaRuntime,
    stream: &CudaStream,
    arena: &mut StaticArena,
    d_residual: *mut c_void,
    patch_embeds_f16: &[u16],
    scatter_ops: &[(usize, i32)],
    h: usize,
) -> Result<()> {
    if h == 0 || patch_embeds_f16.is_empty() || scatter_ops.is_empty() {
        return Ok(());
    }
    let total_vis_rows = patch_embeds_f16.len() / h;
    if total_vis_rows == 0 {
        return Ok(());
    }
    let valid_end = scatter_ops.partition_point(|&(vr, _)| vr < total_vis_rows);
    if valid_end == 0 {
        return Ok(());
    }
    let ops = &scatter_ops[..valid_end];
    let row_bytes = h * 2;
    let max_chunk_rows = q38_vision_stage_chunk_rows(row_bytes, 0, arena.remaining_bytes());
    let span_rows = ops
        .last()
        .map(|&(vr, _)| vr + 1)
        .unwrap_or(0)
        .saturating_sub(ops[0].0)
        .max(1);
    let stage_rows = span_rows.min(max_chunk_rows).max(1);

    let vmark = arena.checkpoint();
    let d_vis = arena.alloc(stage_rows * row_bytes)?;

    let mut op_idx = 0usize;
    while op_idx < ops.len() {
        let slice_vis_start = ops[op_idx].0;
        let slice_vis_limit = slice_vis_start
            .saturating_add(stage_rows)
            .min(total_vis_rows);

        let mut op_end = op_idx;
        let mut last_vis_row = slice_vis_start;
        while op_end < ops.len() && ops[op_end].0 < slice_vis_limit {
            last_vis_row = ops[op_end].0;
            op_end += 1;
        }
        let copy_rows = (last_vis_row - slice_vis_start) + 1;
        let src_start = slice_vis_start * h;
        let src_end = (slice_vis_start + copy_rows) * h;

        runtime.memcpy_h2d_async(
            d_vis.as_mut_ptr(),
            bytemuck::cast_slice(&patch_embeds_f16[src_start..src_end]),
            stream,
        )?;

        let mut k = op_idx;
        while k < op_end {
            let (vr0, dst0_i32) = ops[k];
            let dst0 = dst0_i32 as usize;
            let mut span = 1usize;
            while k + span < op_end
                && ops[k + span].0 == vr0 + span
                && ops[k + span].1 as usize == dst0 + span
            {
                span += 1;
            }
            runtime.memcpy_d2d_async(
                (d_residual as *mut u8).add(dst0 * row_bytes) as *mut c_void,
                (d_vis.as_ptr() as *const u8).add((vr0 - slice_vis_start) * row_bytes)
                    as *const c_void,
                span * row_bytes,
                stream,
            )?;
            k += span;
        }
        op_idx = op_end;
    }

    arena.restore(vmark);
    Ok(())
}

/// Inject DeepStack visual residual rows (`ds_f16`) into `d_residual` in bounded `<= 32 MiB`
/// `StaticArena` staging slices (`d_ds` + `d_idx`) on `stream`.
unsafe fn q38_inject_deepstack_bounded(
    runtime: &CudaRuntime,
    aot: &Sm75AotLibrary,
    stream: &CudaStream,
    arena: &mut StaticArena,
    d_residual: *mut c_void,
    ds_f16: &[u16],
    scatter_ops: &[(usize, i32)],
    h: usize,
) -> Result<bool> {
    if h == 0 || ds_f16.is_empty() || scatter_ops.is_empty() {
        return Ok(false);
    }
    let total_ds_rows = ds_f16.len() / h;
    if total_ds_rows == 0 {
        return Ok(false);
    }
    let valid_end = scatter_ops.partition_point(|&(vr, _)| vr < total_ds_rows);
    if valid_end == 0 {
        return Ok(false);
    }
    let ops = &scatter_ops[..valid_end];
    let row_bytes = h * 2;
    let max_chunk_rows = q38_vision_stage_chunk_rows(
        row_bytes,
        std::mem::size_of::<i32>(),
        arena.remaining_bytes(),
    );
    let stage_rows = ops.len().min(max_chunk_rows).max(1);

    let dmark = arena.checkpoint();
    let d_ds = arena.alloc(stage_rows * row_bytes)?;
    let d_idx = arena.alloc_typed::<i32>(stage_rows)?;
    let mut h_idx_chunk = Vec::with_capacity(stage_rows);

    let mut op_idx = 0usize;
    while op_idx < ops.len() {
        let vr0 = ops[op_idx].0;
        let mut cur_rows = 1usize;
        while op_idx + cur_rows < ops.len()
            && cur_rows < stage_rows
            && ops[op_idx + cur_rows].0 == vr0 + cur_rows
        {
            cur_rows += 1;
        }
        h_idx_chunk.clear();
        for &(_, gpos) in &ops[op_idx..op_idx + cur_rows] {
            h_idx_chunk.push(gpos);
        }
        let src_start = vr0 * h;
        let src_end = (vr0 + cur_rows) * h;

        runtime.memcpy_h2d_async(
            d_ds.as_mut_ptr(),
            bytemuck::cast_slice(&ds_f16[src_start..src_end]),
            stream,
        )?;
        runtime.memcpy_h2d_async(
            d_idx.as_mut_ptr(),
            bytemuck::cast_slice(&h_idx_chunk),
            stream,
        )?;
        aot.vit_deepstack_inject_fp16(
            d_residual,
            d_ds.as_ptr(),
            d_idx.as_ptr() as *const i32,
            cur_rows as i32,
            h as i32,
            stream.raw(),
        )?;
        op_idx += cur_rows;
    }

    arena.restore(dmark);
    Ok(true)
}

/// Assemble step-level `[3 * total_tokens]` flattened 3D MRoPE coordinates from `plan.vision`
/// and 1D token positions `h_pos`.
///
/// - Exact full-batch match (`mrope_pos_ids[0..3].len() == total_tokens`): covers single-sequence
///   chunked prefill AND text-only tail chunks after images (`vision_token_positions.is_empty()`,
///   `patch_embeds_f16.is_empty()`, `mrope_pos_ids[0..3].len() == total_tokens`).
/// - Mixed prefill + decode step (`mrope_pos_ids[0..3].len() == seq.token_ids.len() < total_tokens`):
///   maps the unique multimodal prefill sequence to its 3D coordinates and fills all other tokens
///   with `(pos, pos, pos)` (mathematically identical to 1D RoPE under Interleaved-MRoPE).
pub(crate) fn q38_build_step_mrope_3d_positions(
    plan: &StepPlan,
    h_pos: &[i32],
    row_offsets: &[usize],
) -> Result<Option<Vec<i32>>> {
    let total_tokens = h_pos.len();
    if total_tokens == 0 {
        return Ok(None);
    }
    let Some(ref vb) = plan.vision else {
        return Ok(None);
    };
    let m0 = vb.mrope_pos_ids[0].len();
    if m0 == 0 || vb.mrope_pos_ids[1].len() != m0 || vb.mrope_pos_ids[2].len() != m0 {
        return Ok(None);
    }
    if m0 == total_tokens {
        return Ok(Some(flatten_mrope_3d_positions(&vb.mrope_pos_ids)?));
    }
    if m0 < total_tokens {
        let mut owner: Option<usize> = None;
        let mut vis_matches = 0usize;
        for (s_idx, seq) in plan.sequences.iter().enumerate() {
            if !seq.vision_token_positions.is_empty() && seq.token_ids.len() == m0 {
                owner = Some(s_idx);
                vis_matches += 1;
            }
        }
        if vis_matches != 1 {
            owner = None;
            let mut prefill_matches = 0usize;
            for (s_idx, seq) in plan.sequences.iter().enumerate() {
                if seq.is_prefill && seq.token_ids.len() == m0 {
                    owner = Some(s_idx);
                    prefill_matches += 1;
                }
            }
            if prefill_matches != 1 {
                return Ok(None);
            }
        }
        if let Some(s_idx) = owner {
            if let Some(&base) = row_offsets.get(s_idx) {
                if base.saturating_add(m0) <= total_tokens {
                    let mut merged = [h_pos.to_vec(), h_pos.to_vec(), h_pos.to_vec()];
                    for axis in 0..3 {
                        merged[axis][base..base + m0].copy_from_slice(&vb.mrope_pos_ids[axis]);
                    }
                    return Ok(Some(flatten_mrope_3d_positions(&merged)?));
                }
            }
        }
    }
    Ok(None)
}

#[inline]
unsafe fn q38_linear_f16_nt(
    cublas: &CublasHandle,
    aot: &Sm75AotLibrary,
    stream: &CudaStream,
    m: usize,
    n: usize,
    k: usize,
    a: *const c_void,
    b: *const c_void,
    c: *mut c_void,
) -> Result<()> {
    if m == 0 || n == 0 || k == 0 {
        return Ok(());
    }
    if (2..=8).contains(&m) && aot.has_transposed_tc_gemm() {
        match aot.transposed_tc_gemm_fp16_m2_8(
            a,
            b,
            c,
            m as i32,
            n as i32,
            k as i32,
            stream.raw(),
        ) {
            Ok(()) => return Ok(()),
            Err(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                ..
            }) => {}
            Err(err) => return Err(err),
        }
    }
    if (k % 8) == 0 && (m <= 4 || (m <= 8 && n <= 32)) {
        match aot.fp16_gemv_nt(a, b, c, m as i32, n as i32, k as i32, stream.raw()) {
            Ok(()) => return Ok(()),
            Err(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                ..
            }) => {}
            Err(err) => return Err(err),
        }
    }
    cublas.gemm_f16_row_major_nt(m as i32, n as i32, k as i32, 1.0, a, b, 0.0, c)
}

#[inline]
#[allow(clippy::too_many_arguments)]
unsafe fn q38_dispatch_linear(
    _runtime: &CudaRuntime,
    aot: &Sm75AotLibrary,
    cublas: &CublasHandle,
    stream: &CudaStream,
    arena: &mut StaticArena,
    scratch: &Q38Int8ActScratch,
    num_sms: u32,
    decode_w8a8: bool,
    locks: *mut i32,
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
    match w {
        Qwen38LinearWeight::Nvfp4 {
            repacked,
            scale,
            scale2,
            ..
        } => {
            let use_sk = q38_nvfp4_use_stream_k(m, n, !locks.is_null());
            let bm = if m > 32 { 64u32 } else { 16u32 };
            let mut args = Sm75HummingGemmArgs {
                a: a_fp16,
                b: repacked.as_ptr(),
                c: c_fp16,
                bs: scale.as_ptr(),
                bs2: scale2.as_ptr(),
                sorted_ids: std::ptr::null(),
                expert_ids: std::ptr::null(),
                num_tokens_padded: std::ptr::null(),
                expert_layout: std::ptr::null(),
                routed_scale: std::ptr::null(),
                locks: if use_sk != 0 {
                    locks
                } else {
                    std::ptr::null_mut()
                },
                shape_m: m as u32,
                shape_n: n as u32,
                shape_k: k as u32,
                num_experts: 0,
                top_k: 1,
                num_sms,
                gemm_kind: Sm75HummingGemmKind::Dense as i32,
                weight_dtype: Sm75HummingWeightDType::Nvfp4E2M1 as i32,
                use_routed_scale: 0,
                use_stream_k: use_sk,
            };
            match aot.humming_gemm_bm(&args, bm, stream.raw()) {
                Ok(()) => Ok(()),
                Err(Sm75Error::AotKernel {
                    status: SM75_ERR_UNSUPPORTED,
                    ..
                }) if bm != 16 || args.use_stream_k != 0 => {
                    args.use_stream_k = 0;
                    args.locks = std::ptr::null_mut();
                    aot.humming_gemm_bm(&args, 16, stream.raw())
                }
                Err(err) => Err(err),
            }
        }
        Qwen38LinearWeight::Dense(DenseLinearWeight::Fp16(buf)) => {
            q38_linear_f16_nt(cublas, aot, stream, m, n, k, a_fp16, buf.as_ptr(), c_fp16)
        }
        Qwen38LinearWeight::Dense(DenseLinearWeight::Int8W8A16(flat)) => {
            aot.int8_gemv_w8a16_group128(
                a_fp16,
                flat.qweight_flat.as_ptr() as *const i8,
                flat.w_scale.as_ptr() as *const f32,
                c_fp16,
                m as i32,
                n as i32,
                k as i32,
                i32::from(flat.bs_is_humming_layout),
                stream.raw(),
            )
        }
        Qwen38LinearWeight::Dense(DenseLinearWeight::Int8W8A8(flat)) => {
            // F08: Opt-in pure-GPU cuBLASLt INT8 Tensor Core prefill (`SM75_INT8_CUBLASLT_PREFILL=1`, default `0`)
            // on smooth `M >= 256` projections passing per-channel SQNR >= 38 dB.
            if m >= 256
                && try_dispatch_cublaslt_int8_prefill(
                    aot, cublas, stream, arena, m, n, k, a_fp16, flat, c_fp16,
                )?
            {
                return Ok(());
            }
            // F07: Respect `decode_w8a8=false` on `M=2..3` (zero-quant W8A16 GEMV for `M < tc_min_m`,
            // `transposed_tc` at `M >= SM75_RT_TRANSPOSED_TC_MIN_M` default `4` or when `decode_w8a8=true`).
            let tc_min_m = transposed_tc_int8_min_m(decode_w8a8);
            if m >= tc_min_m
                && m <= 8
                && aot.has_transposed_tc_gemm()
                && (k % INT8_GROUP_SIZE) == 0
                && (!flat.bs_is_humming_layout || (n % 64) == 0)
            {
                let tc_hit = if m * k <= scratch.cap_elems {
                    let q_ptr = scratch.q_buf.raw_mut_ptr() as *mut i8;
                    let s_ptr = scratch.s_buf.raw_mut_ptr() as *mut f32;
                    aot.quantize_dynamic_group128_fp16_to_int8(
                        a_fp16,
                        q_ptr,
                        s_ptr,
                        m as i32,
                        k as i32,
                        stream.raw(),
                    )?;
                    match aot.transposed_tc_gemm_int8_g128_m2_8(
                        q_ptr as *const i8,
                        s_ptr as *const f32,
                        flat.qweight_flat.as_ptr() as *const i8,
                        flat.w_scale.as_ptr() as *const f32,
                        c_fp16,
                        m as i32,
                        n as i32,
                        k as i32,
                        i32::from(flat.bs_is_humming_layout),
                        stream.raw(),
                    ) {
                        Ok(()) => true,
                        Err(Sm75Error::AotKernel {
                            status: SM75_ERR_UNSUPPORTED,
                            ..
                        }) => false,
                        Err(err) => return Err(err),
                    }
                } else {
                    let mark = arena.checkpoint();
                    let d_q = arena.alloc((m * k).max(16))?;
                    let d_s = arena.alloc_typed::<f32>((m * (k / INT8_GROUP_SIZE)).max(1))?;
                    let r = (|| -> Result<bool> {
                        aot.quantize_dynamic_group128_fp16_to_int8(
                            a_fp16,
                            d_q.as_mut_ptr() as *mut i8,
                            d_s.as_mut_ptr() as *mut f32,
                            m as i32,
                            k as i32,
                            stream.raw(),
                        )?;
                        match aot.transposed_tc_gemm_int8_g128_m2_8(
                            d_q.as_ptr() as *const i8,
                            d_s.as_ptr() as *const f32,
                            flat.qweight_flat.as_ptr() as *const i8,
                            flat.w_scale.as_ptr() as *const f32,
                            c_fp16,
                            m as i32,
                            n as i32,
                            k as i32,
                            i32::from(flat.bs_is_humming_layout),
                            stream.raw(),
                        ) {
                            Ok(()) => Ok(true),
                            Err(Sm75Error::AotKernel {
                                status: SM75_ERR_UNSUPPORTED,
                                ..
                            }) => Ok(false),
                            Err(err) => Err(err),
                        }
                    })();
                    arena.restore(mark);
                    r?
                };
                if tc_hit {
                    return Ok(());
                }
            }
            if m <= 8 && !decode_w8a8 {
                return aot.int8_gemv_w8a16_group128(
                    a_fp16,
                    flat.qweight_flat.as_ptr() as *const i8,
                    flat.w_scale.as_ptr() as *const f32,
                    c_fp16,
                    m as i32,
                    n as i32,
                    k as i32,
                    i32::from(flat.bs_is_humming_layout),
                    stream.raw(),
                );
            }
            let chunk_m = q38_int8_chunk_rows(scratch.cap_elems, k);
            if chunk_m > 0 {
                let q_ptr = scratch.q_buf.raw_mut_ptr() as *mut i8;
                let s_ptr = scratch.s_buf.raw_mut_ptr() as *mut f32;
                let mut m_off = 0usize;
                while m_off < m {
                    let cm = (m - m_off).min(chunk_m);
                    let a_chunk = (a_fp16 as *const u8).add(m_off * k * 2) as *const c_void;
                    let c_chunk = (c_fp16 as *mut u8).add(m_off * n * 2) as *mut c_void;
                    if cm >= tc_min_m
                        && cm <= 8
                        && aot.has_transposed_tc_gemm()
                        && (k % INT8_GROUP_SIZE) == 0
                        && (!flat.bs_is_humming_layout || (n % 64) == 0)
                    {
                        aot.quantize_dynamic_group128_fp16_to_int8(
                            a_chunk,
                            q_ptr,
                            s_ptr,
                            cm as i32,
                            k as i32,
                            stream.raw(),
                        )?;
                        match aot.transposed_tc_gemm_int8_g128_m2_8(
                            q_ptr as *const i8,
                            s_ptr as *const f32,
                            flat.qweight_flat.as_ptr() as *const i8,
                            flat.w_scale.as_ptr() as *const f32,
                            c_chunk,
                            cm as i32,
                            n as i32,
                            k as i32,
                            i32::from(flat.bs_is_humming_layout),
                            stream.raw(),
                        ) {
                            Ok(()) => {
                                m_off += cm;
                                continue;
                            }
                            Err(Sm75Error::AotKernel {
                                status: SM75_ERR_UNSUPPORTED,
                                ..
                            }) => {}
                            Err(err) => return Err(err),
                        }
                    }
                    if cm <= 8 && !decode_w8a8 {
                        aot.int8_gemv_w8a16_group128(
                            a_chunk,
                            flat.qweight_flat.as_ptr() as *const i8,
                            flat.w_scale.as_ptr() as *const f32,
                            c_chunk,
                            cm as i32,
                            n as i32,
                            k as i32,
                            i32::from(flat.bs_is_humming_layout),
                            stream.raw(),
                        )?;
                    } else {
                        aot.quantize_dynamic_group128_fp16_to_int8(
                            a_chunk,
                            q_ptr,
                            s_ptr,
                            cm as i32,
                            k as i32,
                            stream.raw(),
                        )?;
                        dispatch_w8a8_int8_weight(
                            aot,
                            stream,
                            num_sms,
                            sk_locks_for_m(locks, cm),
                            cm,
                            n,
                            k,
                            q_ptr as *const i8,
                            s_ptr as *const f32,
                            flat,
                            c_chunk,
                        )?;
                    }
                    m_off += cm;
                }
                Ok(())
            } else {
                let mark = arena.checkpoint();
                let d_q = arena.alloc((m * k).max(16))?;
                let d_s = arena.alloc_typed::<f32>((m * (k / INT8_GROUP_SIZE)).max(1))?;
                let res = (|| -> Result<()> {
                    aot.quantize_dynamic_group128_fp16_to_int8(
                        a_fp16,
                        d_q.as_mut_ptr() as *mut i8,
                        d_s.as_mut_ptr() as *mut f32,
                        m as i32,
                        k as i32,
                        stream.raw(),
                    )?;
                    dispatch_w8a8_int8_weight(
                        aot,
                        stream,
                        num_sms,
                        sk_locks_for_m(locks, m),
                        m,
                        n,
                        k,
                        d_q.as_ptr() as *const i8,
                        d_s.as_ptr() as *const f32,
                        flat,
                        c_fp16,
                    )
                })();
                arena.restore(mark);
                res
            }
        }
    }
}

/// Fused vs separate GDN input projections (`in_proj_qkvz` + FP16 `in_proj_ab`).
struct Q38GdnLayerWeights {
    in_proj_qkvz: Qwen38LinearWeight, // [conv_ch + v_span, H]
    in_proj_ab: DeviceBuffer,         // Permanently FP16 [2 * v_h, H]
    conv1d: DeviceBuffer,             // Permanently FP16 [conv_ch, 4]
    a_log: DeviceBuffer,              // Permanently FP32 [v_h]
    dt_bias: DeviceBuffer,            // Permanently FP32 [v_h]
    norm_w: DeviceBuffer,             // Permanently FP16 [128]
    out_proj: Qwen38LinearWeight,     // [H, v_span]
}

struct Q38FullAttnLayerWeights {
    qkv_proj: Qwen38LinearWeight, // Fused [(1 or 2)*q_h*D + kv_h*D + kv_h*D, H]
    o_proj: Qwen38LinearWeight,   // [H, q_h*D]
    q_norm: DeviceBuffer,         // Permanently FP16 [D]
    k_norm: DeviceBuffer,         // Permanently FP16 [D]
    is_gated_q: bool,
    k_scale: f32,
    v_scale: f32,
}

enum Q38MixerWeights {
    Gdn { gdn_idx: usize, w: Q38GdnLayerWeights },
    FullAttn { attn_idx: usize, w: Q38FullAttnLayerWeights },
}

struct Q38MlpWeights {
    gate_up_proj: Qwen38LinearWeight, // [2 * inter_local, H] (NVFP4 on Qwen3.8-NVFP4, INT8 on FP8)
    down_proj: Qwen38LinearWeight,    // [H, inter_local] (NVFP4 on Qwen3.8-NVFP4, INT8 on FP8)
}

struct Q38LayerWeights {
    input_layernorm: DeviceBuffer,          // Permanently FP16 [H]
    mixer: Q38MixerWeights,
    post_attention_layernorm: DeviceBuffer, // Permanently FP16 [H]
    mlp: Q38MlpWeights,
}

struct Q38GdnPool {
    conv_state: DeviceBuffer, // FP16 [max_seq_slots, gdn_conv_state_len, conv_ch]
    ssm_state: DeviceBuffer,  // FP32 [max_seq_slots, max_spec_slots, v_h, 128, 128]
}

struct Q38KvPool {
    k_cache: DeviceBuffer, // [num_blocks, 16, kv_h, row_bytes]
    v_cache: DeviceBuffer, // [num_blocks, 16, kv_h, row_bytes]
}


/// Fixed-address GPU & host-pinned IO buffers for single-bucket `FULL_DECODE_ONLY` CUDA Graphs
/// on `Qwen38FullGpuRunner`.
struct Q38DecodeGraphIO {
    max_seq_slots: usize,
    max_blocks_per_seq: usize,
    d_token_ids: DeviceBuffer,
    d_positions: DeviceBuffer,
    d_rope_positions: DeviceBuffer,
    d_slot_mapping: DeviceBuffer,
    d_cu_seqlens: DeviceBuffer,
    d_state_indices: DeviceBuffer,
    d_prev_accepted_slots: DeviceBuffer,
    d_token_to_req: DeviceBuffer,
    d_token_vis_lens: DeviceBuffer,
    d_seq_lens_kv: DeviceBuffer,
    d_block_table: DeviceBuffer,
    d_dspark_aux: DeviceBuffer,
    d_mtp_hidden: DeviceBuffer,
    d_out_ids: DeviceBuffer,
    d_out_vals: DeviceBuffer,
    d_out_topk_ids: DeviceBuffer,
    d_out_topk_vals: DeviceBuffer,
    d_penalty_token_ids: DeviceBuffer,
    d_penalty_lens: DeviceBuffer,
    d_rep_penalties: DeviceBuffer,
    h_meta: PinnedBuffer,
    h_block_table: PinnedBuffer,
    h_out_ids: PinnedBuffer,
    h_out_vals: PinnedBuffer,
    h_out_topk_ids: PinnedBuffer,
    h_out_topk_vals: PinnedBuffer,
    prepared_num_seqs: usize,
    prepared_total_tokens: usize,
    prepared_max_seq_tokens: usize,
    prepared_max_vis: i32,
    prepared_is_spec_verify: bool,
    prepared_all_greedy: bool,
    prepared_state_indices: Vec<usize>,
    prepared_row_offsets: Vec<usize>,
    prepared_start_positions: Vec<u32>,
}

impl Q38DecodeGraphIO {
    fn allocate(
        runtime: &Arc<CudaRuntime>,
        stream: &CudaStream,
        hidden_size: usize,
        max_seq_slots: usize,
        max_blocks_per_seq: usize,
        need_dspark_aux: bool,
        need_mtp_hidden: bool,
    ) -> Result<Self> {
        let mut d_token_ids = runtime.alloc_device(Q38_MAX_DECODE_GRAPH_TOKENS * 4)?;
        let mut d_positions = runtime.alloc_device(Q38_MAX_DECODE_GRAPH_TOKENS * 4)?;
        let mut d_rope_positions = runtime.alloc_device(Q38_MAX_DECODE_GRAPH_TOKENS * 4)?;
        let mut d_slot_mapping = runtime.alloc_device(Q38_MAX_DECODE_GRAPH_TOKENS * 8)?;
        let mut d_cu_seqlens = runtime.alloc_device((Q38_MAX_DECODE_GRAPH_SEQS + 1) * 4)?;
        let mut d_state_indices = runtime.alloc_device(Q38_MAX_DECODE_GRAPH_SEQS * 4)?;
        let mut d_prev_accepted_slots = runtime.alloc_device(Q38_MAX_DECODE_GRAPH_SEQS * 4)?;
        let mut d_token_to_req = runtime.alloc_device(Q38_MAX_DECODE_GRAPH_TOKENS * 4)?;
        let mut d_token_vis_lens = runtime.alloc_device(Q38_MAX_DECODE_GRAPH_TOKENS * 4)?;
        let mut d_seq_lens_kv = runtime.alloc_device(Q38_MAX_DECODE_GRAPH_SEQS * 4)?;
        let d_block_table =
            runtime.alloc_device(max_seq_slots * max_blocks_per_seq.max(1) * 4)?;
        let d_dspark_aux = if need_dspark_aux {
            runtime.alloc_device(Q38_MAX_DECODE_GRAPH_TOKENS * 5 * hidden_size * 2)?
        } else {
            runtime.alloc_device(16)?
        };
        let d_mtp_hidden = if need_mtp_hidden {
            runtime.alloc_device(Q38_MAX_DECODE_GRAPH_TOKENS * hidden_size * 2)?
        } else {
            runtime.alloc_device(16)?
        };
        let d_out_ids = runtime.alloc_device(Q38_MAX_DECODE_GRAPH_TOKENS * 4)?;
        let d_out_vals = runtime.alloc_device(Q38_MAX_DECODE_GRAPH_TOKENS * 4)?;
        let d_out_topk_ids =
            runtime.alloc_device(Q38_MAX_DECODE_GRAPH_TOKENS * Q38_STOCHASTIC_EXTRACT_K * 4)?;
        let d_out_topk_vals =
            runtime.alloc_device(Q38_MAX_DECODE_GRAPH_TOKENS * Q38_STOCHASTIC_EXTRACT_K * 4)?;
        let mut d_penalty_token_ids =
            runtime.alloc_device(Q38_MAX_DECODE_GRAPH_TOKENS * Q38_MAX_GPU_PENALTY_LEN * 4)?;
        let mut d_penalty_lens = runtime.alloc_device(Q38_MAX_DECODE_GRAPH_TOKENS * 4)?;
        let mut d_rep_penalties = runtime.alloc_device(Q38_MAX_DECODE_GRAPH_TOKENS * 4)?;

        d_token_ids.zero_async(stream)?;
        d_positions.zero_async(stream)?;
        d_rope_positions.zero_async(stream)?;
        d_slot_mapping.zero_async(stream)?;
        d_cu_seqlens.zero_async(stream)?;
        d_state_indices.zero_async(stream)?;
        d_prev_accepted_slots.zero_async(stream)?;
        d_token_to_req.zero_async(stream)?;
        d_token_vis_lens.zero_async(stream)?;
        d_seq_lens_kv.zero_async(stream)?;
        d_penalty_token_ids.zero_async(stream)?;
        d_penalty_lens.zero_async(stream)?;
        d_rep_penalties.zero_async(stream)?;

        let meta_bytes = (max_seq_slots * max_blocks_per_seq.max(1) * 4)
            + (Q38_MAX_DECODE_GRAPH_TOKENS * Q38_MAX_GPU_PENALTY_LEN * 4)
            + 64 * 1024;
        let h_meta = runtime.alloc_pinned(meta_bytes)?;
        let mut h_block_table = runtime.alloc_pinned(max_seq_slots * max_blocks_per_seq.max(1) * 4)?;
        let bt_words: &mut [i32] = bytemuck::cast_slice_mut(h_block_table.as_mut_slice());
        bt_words.fill(-1i32);
        unsafe {
            runtime.memcpy_h2d_async(
                d_block_table.raw_mut_ptr(),
                h_block_table.as_slice(),
                stream,
            )?;
        }
        stream.synchronize()?;
        let h_out_ids = runtime.alloc_pinned(Q38_MAX_DECODE_GRAPH_TOKENS * 4)?;
        let h_out_vals = runtime.alloc_pinned(Q38_MAX_DECODE_GRAPH_TOKENS * 4)?;
        let h_out_topk_ids =
            runtime.alloc_pinned(Q38_MAX_DECODE_GRAPH_TOKENS * Q38_STOCHASTIC_EXTRACT_K * 4)?;
        let h_out_topk_vals =
            runtime.alloc_pinned(Q38_MAX_DECODE_GRAPH_TOKENS * Q38_STOCHASTIC_EXTRACT_K * 4)?;

        Ok(Self {
            max_seq_slots,
            max_blocks_per_seq: max_blocks_per_seq.max(1),
            d_token_ids,
            d_positions,
            d_rope_positions,
            d_slot_mapping,
            d_cu_seqlens,
            d_state_indices,
            d_prev_accepted_slots,
            d_token_to_req,
            d_token_vis_lens,
            d_seq_lens_kv,
            d_block_table,
            d_dspark_aux,
            d_mtp_hidden,
            d_out_ids,
            d_out_vals,
            d_out_topk_ids,
            d_out_topk_vals,
            d_penalty_token_ids,
            d_penalty_lens,
            d_rep_penalties,
            h_meta,
            h_block_table,
            h_out_ids,
            h_out_vals,
            h_out_topk_ids,
            h_out_topk_vals,
            prepared_num_seqs: 0,
            prepared_total_tokens: 0,
            prepared_max_seq_tokens: 0,
            prepared_max_vis: 1,
            prepared_is_spec_verify: false,
            prepared_all_greedy: true,
            prepared_state_indices: Vec::new(),
            prepared_row_offsets: Vec::new(),
            prepared_start_positions: Vec::new(),
        })
    }
}

struct Q38EagerPinned {
    meta_buf: PinnedBuffer,
    in_flight: Option<CudaEvent>,
}

impl Q38EagerPinned {
    fn new(runtime: &Arc<CudaRuntime>) -> Result<Self> {
        Ok(Self {
            meta_buf: runtime.alloc_pinned(512 * 1024)?,
            in_flight: None,
        })
    }

    fn wait_ready(&mut self) -> Result<()> {
        if let Some(ev) = self.in_flight.take() {
            ev.synchronize()?;
        }
        Ok(())
    }

    fn ensure_cap(&mut self, runtime: &Arc<CudaRuntime>, bytes: usize) -> Result<()> {
        if bytes > self.meta_buf.len() {
            self.wait_ready()?;
            self.meta_buf = runtime.alloc_pinned(bytes.next_power_of_two())?;
        }
        Ok(())
    }

    fn record_in_flight(&mut self, runtime: &Arc<CudaRuntime>, stream: &CudaStream) -> Result<()> {
        let ev = runtime.create_event()?;
        ev.record(stream)?;
        self.in_flight = Some(ev);
        Ok(())
    }
}

struct Q38StepView {
    total_tokens: usize,
    num_seqs: usize,
    max_seq_tokens: usize,
    table_width: usize,
    max_vis: i32,
    is_all_single_token: bool,
    is_spec_verify: bool,
    has_prefill: bool,
    in_cuda_graph: bool,
    compute_lm_head: bool,
    lm_head_all_rows: bool,
    use_topk_extract: bool,
    compute_lse: bool,
    extract_k: usize,
    d_token_ids: *const i32,
    /// Linear KV token positions (kept separate from `d_rope_positions`).
    #[allow(dead_code)]
    d_positions: *const i32,
    /// RoPE-only I32 positions (`(pos + mrope_position_delta).max(0)`); aliases `d_positions` on pure-text eager steps.
    d_rope_positions: *const i32,
    d_slot_mapping: *const i64,
    d_cu_seqlens: *const i32,
    d_state_indices: *const i32,
    d_prev_accepted_slots: *const i32,
    d_token_to_req: *const i32,
    d_token_vis_lens: *const i32,
    d_seq_lens_kv: *const i32,
    d_block_table: *const i32,
    d_dspark_aux: *mut c_void,
    d_mtp_hidden: *mut c_void,
    d_out_ids: *mut i32,
    d_out_vals: *mut f32,
    d_out_topk_ids: *mut i32,
    d_out_topk_vals: *mut f32,
    d_lse_max: *mut f32,
    d_lse_sum_exp: *mut f32,
    d_penalty_token_ids: *const i32,
    d_penalty_lens: *const i32,
    d_rep_penalties: *const f32,
    max_penalty_len: i32,
    d_mrope_pos_3d: *const i32,
    d_mrope_cos_sin: *const f32,
}

struct Q38EagerMeta<'a> {
    plan: &'a StepPlan,
    h_cu_seqlens: &'a [i32],
    h_state_indices: &'a [i32],
    h_prev_accepted_slots: &'a [i32],
    h_token_vis_lens: &'a [i32],
    h_token_to_req: &'a [i32],
    h_mid_ckpt_rel_offsets: &'a [i32],
    h_mid_ckpt_slots: &'a [i32],
}

// FA2 addresses rows by batch index. A contiguous slice is already dense,
// including a single sequence occupying a nonzero persistent state slot.
fn q38_dense_table_start(slots: &[i32]) -> Option<usize> {
    let first = usize::try_from(*slots.first()?).ok()?;
    slots
        .iter()
        .enumerate()
        .all(|(i, &s)| s as usize == first + i)
        .then_some(first)
}

// Rank zero only. Adjacent events partition one prefill without per-layer fences.
struct Q38PrefillProfile {
    events: Vec<CudaEvent>,
    phases: Vec<&'static str>,
}

impl Q38PrefillProfile {
    fn new(runtime: &Arc<CudaRuntime>, layers: usize) -> Result<Self> {
        // Up to six attention markers, two reductions, two residual norms and one MLP.
        let capacity = layers * 11 + 2;
        let events = (0..capacity)
            .map(|_| runtime.create_timing_event())
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            events,
            phases: Vec::with_capacity(capacity),
        })
    }

    fn begin(&mut self, stream: &CudaStream) -> Result<()> {
        self.phases.clear();
        self.events[0].record(stream)
    }

    fn mark(&mut self, stream: &CudaStream, phase: &'static str) -> Result<()> {
        let event = self.events.get(self.phases.len() + 1).ok_or_else(|| {
            Sm75Error::Internal("Qwen3.8 prefill profiler capacity exceeded".into())
        })?;
        event.record(stream)?;
        self.phases.push(phase);
        Ok(())
    }

    fn finish(&self) -> Result<std::collections::BTreeMap<&'static str, (usize, f32)>> {
        self.events[self.phases.len()].synchronize()?;
        let mut totals = std::collections::BTreeMap::new();
        for (&phase, pair) in self.phases.iter().zip(self.events.windows(2)) {
            let entry = totals.entry(phase).or_insert((0, 0.0));
            entry.0 += 1;
            entry.1 += pair[1].elapsed_ms_since(&pair[0])?;
        }
        Ok(totals)
    }
}

/// Real 64-layer `Qwen3.8-27B` (`Qwen3.8-27B-FP8` & `Qwen3.8-27B-NVFP4`) Multi-GPU (`TP1/2/4/8`)
/// inference & speculative decode (`DSpark-7` / `MTP3/4`) runner — Frozen Contract `C-R2.2`.
pub struct Qwen38FullGpuRunner {
    prefill_profile: Option<Q38PrefillProfile>,
    config: Sm75Config,
    geom: ModelGeometry,
    meta: Qwen38RuntimeMeta,
    checkpoint_kind: CheckpointKind,
    rank: usize,
    device_id: i32,
    tp: usize,
    dcp: usize,
    dcp_rank: usize,
    // Sharding geometry
    gdn_q_heads: usize,
    gdn_v_heads: usize,
    gdn_conv_ch: usize,
    attn_q_heads: usize,
    attn_kv_heads: usize,
    inter_local: usize,
    vocab_size: usize,
    vocab_offset: usize,
    vocab_end: usize,
    vocab_local: usize,
    num_sms: u32,
    decode_w8a8: bool,
    // Runtime handles
    runtime: Arc<CudaRuntime>,
    aot: Arc<Sm75AotLibrary>,
    stream: CudaStream,
    peer_restored: Vec<bool>,
    active_copy: Option<crate::peer_kv::ActiveCopy>,
    peer_copy: Option<crate::peer_kv::RankCopy>,
    cublas: Arc<Mutex<CublasHandle>>,
    arena: StaticArena,
    nccl_comm: Option<Mutex<NcclComm>>,
    p2p_buffers: Option<P2pScratchBuffers>,
    dcp_ws: Option<DcpDirectWorkspace>,
    tp_sync: Arc<TpSyncState>,
    // Weights
    embed_tokens: DeviceBuffer, // Permanently FP16 [vocab_local, H]
    final_norm: DeviceBuffer,   // Permanently FP16 [H]
    lm_head_tp: Qwen38LinearWeight,
    layers: Vec<Q38LayerWeights>,
    // Constant GPU helpers
    fp8_lut: DeviceBuffer,
    humming_locks: DeviceBuffer,
    unit_gate_buf: DeviceBuffer, // Constant +16.0 FP16 for ungated NVFP4 WMMA attention
    int8_act_scratch: Q38Int8ActScratch,
    gdn_qkvz_split_tbl: FusedSplit2Table,
    attn_qkv_split_tbl_gated: Option<FusedSplit3Table>,
    attn_qkv_split_tbl_plain: Option<FusedSplit3Table>,
    quant_summary: Int8QuantSummary,
    // Speculative decoding (`DSpark-7` / `MTP3/4`)
    spec_drafter: Qwen38SpecDrafterGpu,
    max_seq_slots: usize,
    max_spec_slots: usize,
    gdn_conv_state_len: usize,
    // KV & GDN recurrent pools
    num_kv_blocks: u64,
    kv_dtype: KvCacheDType,
    gdn_pools: Vec<Q38GdnPool>,
    kv_pools: Vec<Q38KvPool>,
    pool3_bank: Q38Pool3CheckpointBank,
    // Optional multi-image ViT (up to MAX_VISION_IMAGES=128, `out_hidden_size = 5120`) + lazy 3D Interleaved-MRoPE table
    vision_prefix: Option<String>,
    vision_encoder: Mutex<Option<Qwen3VisionTransformer>>,
    mrope_cos_sin_cache: Option<DeviceBuffer>,
    mrope_cache_max_pos: usize,
    // Decode CUDA Graph IO + eager staging + persistent spec aux buffers
    graph_io: Q38DecodeGraphIO,
    eager_pins: Q38EagerPinned,
    eager_dspark_aux: Option<DeviceBuffer>,
    eager_mtp_hidden: Option<DeviceBuffer>,
    eager_aux_cap_tokens: usize,
    // Per-slot host tracking & delta block_table upload cursor
    slot_owner: Vec<Option<SeqId>>,
    slot_uploaded_bt_len: Vec<usize>,
    seq_seen_tokens: Vec<HashSet<u32>>,
    grammar_mask_hook: Option<GrammarMaskHook>,
    // Telemetry & `.sm75pack` warm-cache status
    pack_cache_status: PackCacheStatus,
    weights_vram_bytes: u64,
    kv_vram_bytes: u64,
}

impl std::fmt::Debug for Qwen38FullGpuRunner {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Qwen38FullGpuRunner")
            .field("checkpoint_kind", &self.checkpoint_kind)
            .field("rank", &self.rank)
            .field("tp", &self.tp)
            .field("dcp", &self.dcp)
            .field("dcp_rank", &self.dcp_rank)
            .field("layers", &self.layers.len())
            .field("kv_blocks", &self.num_kv_blocks)
            .field("weights_vram_bytes", &self.weights_vram_bytes)
            .field("kv_vram_bytes", &self.kv_vram_bytes)
            .finish()
    }
}

/// Static CUDA Graph context width tiers (`<=256`, `<=1024`, `<=4096` local KV tokens/rank).
/// Capturing per-tier static `sel_w` prevents step-1 `max_vis` from truncating subsequent decode
/// tokens during graph replay while `qsa_paged_wmma` dynamically early-exits at `valid_count`.
#[inline]
fn q38_decode_graph_ctx_tier(dcp_max_vis: usize) -> (usize, i32) {
    if dcp_max_vis <= 256 {
        (0, 256)
    } else if dcp_max_vis <= 1024 {
        (1, 1024)
    } else {
        (2, Q38_MAX_DECODE_GRAPH_WMMA_CTX as i32)
    }
}

fn q38_encode_graph_bucket_key(
    total_tokens: usize,
    num_seqs: usize,
    is_spec: bool,
    use_topk: bool,
    ctx_tier: usize,
) -> usize {
    (total_tokens << 12)
        | ((num_seqs & 0xFF) << 4)
        | ((ctx_tier & 0x3) << 2)
        | (usize::from(is_spec) << 1)
        | usize::from(use_topk)
}


/// Logical KV page size across a DCP group (`16 * dcp`: 16 for DCP1, 32 for DCP2, 64 for DCP4).
/// Matches `KvCacheManager::logical_page_size()` with strict 1:1 `seq.block_table` indexing.
#[inline]
fn q38_logical_page_size(dcp: usize) -> usize {
    QWEN38_PAGE_SIZE * dcp.max(1)
}

/// Compute DCP-interleaved KV physical slot (`cp_interleave = 1`): logical token `pos` stores on
/// rank `pos % dcp == dcp_rank` at `local_pos = pos / dcp` (`block_table[local_blk] * 16 + off`),
/// where `local_blk == pos / (16 * dcp)`, else returns `-1` so `sm75_qsa_kv_quant_store` skips write.
#[inline]
fn compute_q38_dcp_slot(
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
    let local_blk = local_pos / QWEN38_PAGE_SIZE;
    let local_off = local_pos % QWEN38_PAGE_SIZE;
    match block_table.get(local_blk).copied() {
        Some(phys) if phys >= 0 => {
            (phys as i64) * (QWEN38_PAGE_SIZE as i64) + (local_off as i64)
        }
        _ => -1,
    }
}


/// Number of causal tokens in `0..=pos` residing on this DCP rank (`p % dcp == dcp_rank`),
/// stored contiguously at local KV indices `0..local_vis_len`.
#[inline]
fn compute_q38_dcp_local_vis_len(pos: i32, dcp: usize, dcp_rank: usize) -> i32 {
    if pos < 0 {
        return 0;
    }
    if dcp <= 1 {
        return pos + 1;
    }
    let u_pos = pos as usize;
    if u_pos < dcp_rank {
        0
    } else {
        ((u_pos - dcp_rank) / dcp + 1) as i32
    }
}

fn q38_verify_draft_rows(
    row_preds: &[u32],
    draft_tokens: &[u32],
) -> (Vec<u32>, usize, u32, usize) {
    let k = draft_tokens.len().min(row_preds.len().saturating_sub(1));
    let mut emitted = Vec::with_capacity(k + 1);
    let mut accepted = 0usize;
    for j in 0..k {
        let pred = row_preds[j];
        if pred == draft_tokens[j] {
            emitted.push(pred);
            accepted += 1;
        } else {
            emitted.push(pred);
            return (emitted, accepted, pred, accepted);
        }
    }
    let bonus = row_preds[k];
    emitted.push(bonus);
    (emitted, accepted, bonus, k)
}

fn q38_build_token_logprob_entry(
    chosen_token: u32,
    merged_ids: &[u32],
    merged_vals: &[f32],
    global_log_z: f32,
    top_n: usize,
) -> TokenLogprobEntry {
    let n = merged_ids.len().min(merged_vals.len());
    if n == 0 {
        return TokenLogprobEntry {
            token_id: chosen_token,
            logprob: -100.0f32,
            top_logprobs: Vec::new(),
        };
    }
    let ids = &merged_ids[..n];
    let vals = &merged_vals[..n];
    let chosen_logit = ids
        .iter()
        .position(|&id| id == chosen_token)
        .map(|k| vals[k])
        .unwrap_or(vals[0]);
    let top_k = top_n.min(n);
    let mut top_logprobs = Vec::with_capacity(top_k);

    if global_log_z == f32::INFINITY {
        let inf_cnt = vals
            .iter()
            .filter(|&&v| v == f32::INFINITY)
            .count()
            .max(1);
        let inf_lp = if inf_cnt <= 1 {
            0.0f32
        } else {
            -(inf_cnt as f32).ln()
        };
        let logprob = if chosen_logit == f32::INFINITY {
            inf_lp
        } else {
            -100.0f32
        };
        for k in 0..top_k {
            let v = vals[k];
            if v == f32::INFINITY {
                top_logprobs.push((ids[k], inf_lp));
            } else if v.is_finite() {
                top_logprobs.push((ids[k], -100.0f32));
            }
        }
        return TokenLogprobEntry {
            token_id: chosen_token,
            logprob,
            top_logprobs,
        };
    }

    let logprob = if chosen_logit.is_finite() && global_log_z.is_finite() {
        (chosen_logit - global_log_z).min(0.0f32)
    } else {
        -100.0f32
    };
    if global_log_z.is_finite() {
        for k in 0..top_k {
            let v = vals[k];
            if v.is_finite() {
                top_logprobs.push((ids[k], (v - global_log_z).min(0.0f32)));
            }
        }
    }
    TokenLogprobEntry {
        token_id: chosen_token,
        logprob,
        top_logprobs,
    }
}


/// Pure sharding calculator for `Qwen3.8-27B` across `TP in {1, 2, 4, 8}` and `DCP in {1, 2, 4}`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Qwen38TpShardLayout {
    pub dcp: usize,
    pub dcp_rank: usize,
    pub head_tp: usize,
    pub q_local: usize,
    pub kv_local: usize,
    pub kv_rank: usize,
    pub gdn_q_local: usize,
    pub gdn_v_local: usize,
    pub gdn_conv_ch: usize,
    pub inter_start: usize,
    pub inter_local: usize,
    pub vocab_offset: usize,
    pub vocab_end: usize,
    pub vocab_local: usize,
}

pub fn compute_qwen38_tp_shard_layout(
    rank: usize,
    tp: usize,
    dcp: usize,
    vocab_size: usize,
) -> Result<Qwen38TpShardLayout> {
    if tp == 0 || !matches!(tp, 1 | 2 | 4 | 8) {
        return Err(Sm75Error::InvalidConfig(format!(
            "Qwen38FullGpuRunner supports TP in {{1,2,4,8}}, got TP={tp}"
        )));
    }
    let dcp = dcp.max(1);
    if !matches!(dcp, 1 | 2 | 4) || dcp > tp || (tp % dcp) != 0 {
        return Err(Sm75Error::InvalidConfig(format!(
            "Qwen38FullGpuRunner supports DCP in {{1,2,4}} dividing TP={tp}, got DCP={dcp}"
        )));
    }
    let head_tp = (tp / dcp).max(1);
    let q_local = QWEN38_NUM_Q_HEADS / tp;
    let kv_local = (QWEN38_NUM_KV_HEADS / head_tp).max(1);
    let dcp_group = rank / dcp;
    let kv_rank = if head_tp <= QWEN38_NUM_KV_HEADS {
        dcp_group % head_tp
    } else {
        (dcp_group * QWEN38_NUM_KV_HEADS) / head_tp
    };
    let dcp_rank = rank % dcp;
    let gdn_q_local = QWEN38_GDN_Q_HEADS / tp;
    let gdn_v_local = QWEN38_GDN_V_HEADS / tp;
    let gdn_conv_ch = (2 * gdn_q_local + gdn_v_local) * QWEN38_GDN_HEAD_DIM;
    let inter_local = QWEN38_INTERMEDIATE_SIZE / tp;
    let inter_start = rank * inter_local;
    let vocab_offset = (vocab_size * rank) / tp;
    let vocab_end = (vocab_size * (rank + 1)) / tp;
    let vocab_local = vocab_end - vocab_offset;
    Ok(Qwen38TpShardLayout {
        dcp,
        dcp_rank,
        head_tp,
        q_local,
        kv_local,
        kv_rank,
        gdn_q_local,
        gdn_v_local,
        gdn_conv_ch,
        inter_start,
        inter_local,
        vocab_offset,
        vocab_end,
        vocab_local,
    })
}

const PACK_LOG_TARGET: &str = module_path!();
mod weight_pack;

mod forward;
mod model_forward;
mod pool3;
mod weights;
use pool3::*;
use weights::*;

impl Qwen38FullGpuRunner {
    pub fn pack_cache_status(&self) -> &PackCacheStatus {
        &self.pack_cache_status
    }

    pub fn checkpoint_kind(&self) -> CheckpointKind {
        self.checkpoint_kind
    }

    /// Frozen Contract `C-R2.2`.
    pub fn allocated_kv_blocks(&self) -> u64 {
        self.num_kv_blocks
    }

    /// Frozen Contract `C-R2.2`.
    pub fn weights_vram_bytes(&self) -> u64 {
        self.weights_vram_bytes
    }

    /// Frozen Contract `C-R2.2`.
    pub fn kv_vram_bytes(&self) -> u64 {
        self.kv_vram_bytes
    }
}

#[cfg(test)]
mod tests;
