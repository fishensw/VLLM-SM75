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
    PinnedRing, StaticArena,
};
use sm75_kvcache::{
    CpuKvOffloadStore, KvBlockTransferOp, KvTransferDirection, Pool3CheckpointOp,
};
use sm75_loader::cache::{check_disk_space_for_tp, scaled_pack_required_bytes};
use sm75_loader::quant_int8::{
    quantize_fp8_col_slice_to_int8_g128_flat, quantize_fp8_row_ranges_to_int8_g128_flat,
};
use sm75_loader::{
    compute_model_pack_key, f32_to_f16_bits_clamped, pack_cache_miss_status,
    should_never_quantize_tensor, transform_humming_nvfp4_weight_scale, CheckpointKind,
    LayerPrecision, LoadedGpuTensor, ModelPackBuilder, ModelPackHydrator, ModelPackSpec,
    ModeloptMixedRecipe, Nvfp4PackedRecord, PackTensorInput, QuantConversionOutcome,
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

/// Default bounded Pool3 GDN checkpoint slot cap on Qwen3.8 (`8` slots ~= `294 MiB` on TP4,
/// pre-deducted from `kv_budget` before KV allocation to eliminate runtime OOM).
pub const DEFAULT_QWEN38_POOL3_MAX_SLOTS: usize = 8;

/// Default bounded Host-RAM spill cap per GPU rank for evicted Pool3 GDN checkpoints
/// (`32` snapshots ~= `4.6 GiB` total across TP4; override via `SM75_POOL3_MAX_HOST_SPILL_SLOTS`).
pub const DEFAULT_QWEN38_POOL3_MAX_HOST_SPILL_SLOTS: usize = 32;

fn resolve_q38_pool3_max_host_spill_slots() -> usize {
    match std::env::var("SM75_POOL3_MAX_HOST_SPILL_SLOTS") {
        Ok(v) => v
            .trim()
            .parse::<usize>()
            .unwrap_or(DEFAULT_QWEN38_POOL3_MAX_HOST_SPILL_SLOTS),
        Err(_) => DEFAULT_QWEN38_POOL3_MAX_HOST_SPILL_SLOTS,
    }
}

/// Host-RAM backup snapshot of one evicted Qwen3.8 GPU Pool3 checkpoint slot.
struct Q38HostPool3Snapshot {
    lifetime: Arc<()>,
    token_offset: i32,
    gdn_ssm: Vec<Vec<u8>>,
    gdn_conv: Vec<Vec<u8>>,
}

/// Bounded single-allocation GPU Pool3 GDN checkpoint bank + bounded Host-RAM spill cache
/// for `Qwen38FullGpuRunner`.
///
/// Worst-case VRAM (`bytes_for_slots(max_slots)`) is pre-deducted before KV pool allocation,
/// and `ensure_slot` allocates the fixed `max_slots` bank ONCE with strict `ckpt_slot < max_slots`
/// enforcement (ZERO runtime reallocation / double-buffering OOM). Evicted occupied GPU slots are
/// spilled via real `memcpy_d2h_async` + stream sync into `host_spill` and restored via real
/// `memcpy_h2d_async` on prefix reuse.
struct Q38Pool3CheckpointBank {
    num_gdn_layers: usize,
    gdn_v_heads: usize,
    gdn_conv_ch: usize,
    max_slots: usize,
    capacity_slots: usize,
    gdn_ssm: Vec<DeviceBuffer>,
    gdn_conv: Vec<DeviceBuffer>,
    committed_offset: Vec<Option<i32>>,
    gpu_slot_hashes: Vec<Option<u64>>,
    host_spill: HashMap<u64, Q38HostPool3Snapshot>,
    host_spill_lru: VecDeque<u64>,
    max_host_spill_slots: usize,
}

impl Q38Pool3CheckpointBank {
    fn new(
        num_gdn_layers: usize,
        gdn_v_heads: usize,
        gdn_conv_ch: usize,
        max_slots: usize,
    ) -> Self {
        Self::with_host_spill_cap(
            num_gdn_layers,
            gdn_v_heads,
            gdn_conv_ch,
            max_slots,
            resolve_q38_pool3_max_host_spill_slots(),
        )
    }

    fn with_host_spill_cap(
        num_gdn_layers: usize,
        gdn_v_heads: usize,
        gdn_conv_ch: usize,
        max_slots: usize,
        max_host_spill_slots: usize,
    ) -> Self {
        Self {
            num_gdn_layers,
            gdn_v_heads,
            gdn_conv_ch,
            max_slots,
            capacity_slots: 0,
            gdn_ssm: Vec::new(),
            gdn_conv: Vec::new(),
            committed_offset: Vec::new(),
            gpu_slot_hashes: vec![None; max_slots],
            host_spill: HashMap::new(),
            host_spill_lru: VecDeque::new(),
            max_host_spill_slots,
        }
    }

    #[inline]
    fn fallback_slot_key(ckpt_slot: usize) -> u64 {
        0x8000_0000_0000_0000u64 | (ckpt_slot as u64)
    }

    #[inline]
    fn bytes_for_slots(
        num_gdn_layers: usize,
        gdn_v_heads: usize,
        gdn_conv_ch: usize,
        slots: usize,
    ) -> usize {
        if slots == 0 {
            return 0;
        }
        let ssm = num_gdn_layers * gdn_v_heads * 128 * 128 * std::mem::size_of::<f32>();
        let conv = num_gdn_layers * 3 * gdn_conv_ch * std::mem::size_of::<u16>();
        slots.saturating_mul(ssm + conv)
    }

    #[inline]
    fn ssm_slot_bytes(&self) -> usize {
        self.gdn_v_heads * 128 * 128 * std::mem::size_of::<f32>()
    }

    #[inline]
    fn conv_slot_bytes(&self) -> usize {
        3 * self.gdn_conv_ch * std::mem::size_of::<u16>()
    }

    #[inline]
    fn has_committed(&self, ckpt_slot: usize, expected_offset: i32) -> bool {
        self.committed_offset
            .get(ckpt_slot)
            .copied()
            .flatten()
            .is_some_and(|off| expected_offset < 0 || off == expected_offset)
    }

    #[inline]
    fn gpu_slot_matches_hash(&self, ckpt_slot: usize, block_hash: u64) -> bool {
        self.has_committed(ckpt_slot, -1)
            && self.gpu_slot_hashes.get(ckpt_slot).copied().flatten() == Some(block_hash)
    }

    fn touch_host_lru(&mut self, key: u64) {
        if let Some(pos) = self.host_spill_lru.iter().position(|&k| k == key) {
            self.host_spill_lru.remove(pos);
        }
        self.host_spill_lru.push_back(key);
    }

    // Validate the selected source before any H2D or copy into a live sequence.
    fn restore_offset_matches(&self, slot: usize, hash: u64, offset: u32, from_host: bool) -> bool {
        let Ok(expected) = i32::try_from(offset) else {
            return false;
        };
        if hash != 0 && self.gpu_slot_matches_hash(slot, hash)
            || hash == 0 && !from_host && self.has_committed(slot, -1)
        {
            return self.has_committed(slot, expected);
        }
        let key = if hash == 0 {
            Self::fallback_slot_key(slot)
        } else {
            hash
        };
        self.host_spill
            .get(&key)
            .is_some_and(|snap| snap.token_offset == expected)
    }

    fn host_snapshot(&self, key: u64) -> Option<(u32, std::sync::Weak<()>)> {
        let snap = self.host_spill.get(&key)?;
        Some((
            snap.token_offset.try_into().ok()?,
            Arc::downgrade(&snap.lifetime),
        ))
    }

    // Worker commands are serialized with scheduling. A second strong reference
    // means a later Restore in this batch already depends on this generation.
    fn spill_victim(&self, key: u64) -> Option<u64> {
        if let Some(existing) = self.host_spill.get(&key) {
            return (Arc::strong_count(&existing.lifetime) == 1).then_some(key);
        }
        self.host_spill_lru
            .iter()
            .copied()
            .find(|h| Arc::strong_count(&self.host_spill[h].lifetime) == 1)
    }

    fn ensure_slot(
        &mut self,
        runtime: &Arc<CudaRuntime>,
        stream: &CudaStream,
        ckpt_slot: usize,
    ) -> Result<()> {
        if self.max_slots == 0 || ckpt_slot >= self.max_slots {
            return Err(Sm75Error::InvalidConfig(format!(
                "Q38Pool3CheckpointBank ckpt_slot={ckpt_slot} exceeds max_pool3_slots={} (override via SM75_POOL3_MAX_SLOTS)",
                self.max_slots
            )));
        }
        if ckpt_slot < self.capacity_slots {
            return Ok(());
        }
        // Single-shot fixed allocation for all `max_slots` (budget pre-deducted before KV pool,
        // NEVER holds old + new buffers simultaneously!).
        let cap = self.max_slots;
        let ssm_b = self.ssm_slot_bytes();
        let conv_b = self.conv_slot_bytes();

        let mut new_ssm = Vec::with_capacity(self.num_gdn_layers);
        let mut new_conv = Vec::with_capacity(self.num_gdn_layers);
        for _ in 0..self.num_gdn_layers {
            let mut sb = runtime.alloc_device(cap * ssm_b)?;
            let mut cb = runtime.alloc_device(cap * conv_b)?;
            sb.zero_async(stream)?;
            cb.zero_async(stream)?;
            new_ssm.push(sb);
            new_conv.push(cb);
        }
        self.gdn_ssm = new_ssm;
        self.gdn_conv = new_conv;
        self.committed_offset = vec![None; cap];
        if self.gpu_slot_hashes.len() < cap {
            self.gpu_slot_hashes.resize(cap, None);
        }
        self.capacity_slots = cap;
        Ok(())
    }

    /// Pre-register the `block_hash` that `forward_step` is about to capture into `ckpt_slot`
    /// without marking the slot committed yet (prevents spilling uninitialized data if cancelled).
    fn register_slot_hash(&mut self, ckpt_slot: usize, block_hash: u64) {
        if block_hash != 0 && ckpt_slot < self.gpu_slot_hashes.len() {
            // A reservation must not expose a recycled slot under its new hash.
            if let Some(offset) = self.committed_offset.get_mut(ckpt_slot) {
                *offset = None;
            }
            self.gpu_slot_hashes[ckpt_slot] = Some(block_hash);
        }
    }

    fn mark_committed_with_hash(
        &mut self,
        ckpt_slot: usize,
        token_offset: i32,
        block_hash: Option<u64>,
    ) {
        if ckpt_slot < self.committed_offset.len() {
            self.committed_offset[ckpt_slot] = Some(token_offset);
        }
        if ckpt_slot < self.gpu_slot_hashes.len() {
            if let Some(h) = block_hash.filter(|&h| h != 0) {
                self.gpu_slot_hashes[ckpt_slot] = Some(h);
            } else if self.gpu_slot_hashes[ckpt_slot].is_none() {
                self.gpu_slot_hashes[ckpt_slot] = Some(Self::fallback_slot_key(ckpt_slot));
            }
        }
    }

    fn mark_committed(&mut self, ckpt_slot: usize, token_offset: i32) {
        self.mark_committed_with_hash(ckpt_slot, token_offset, None);
    }

    fn evict(&mut self, ckpt_slot: usize) {
        if ckpt_slot < self.committed_offset.len() {
            self.committed_offset[ckpt_slot] = None;
        }
        if ckpt_slot < self.gpu_slot_hashes.len() {
            self.gpu_slot_hashes[ckpt_slot] = None;
        }
    }

    /// Spill an occupied GPU `ckpt_slot` to Host RAM via real `memcpy_d2h_async` + stream sync
    /// BEFORE releasing `ckpt_slot`. Returns `Ok(true)` if the slot was occupied (and spilled).
    fn spill_slot_to_host(
        &mut self,
        runtime: &Arc<CudaRuntime>,
        stream: &CudaStream,
        block_hash: Option<u64>,
        ckpt_slot: usize,
    ) -> Result<bool> {
        let Some(token_offset) = self.committed_offset.get(ckpt_slot).copied().flatten() else {
            self.evict(ckpt_slot);
            return Ok(false);
        };
        if ckpt_slot >= self.capacity_slots {
            self.evict(ckpt_slot);
            return Ok(false);
        }
        let spill_key = block_hash
            .filter(|&h| h != 0)
            .or_else(|| self.gpu_slot_hashes.get(ckpt_slot).copied().flatten())
            .unwrap_or_else(|| Self::fallback_slot_key(ckpt_slot));

        if self.max_host_spill_slots > 0 && self.num_gdn_layers > 0 {
            let ssm_b = self.ssm_slot_bytes();
            let conv_b = self.conv_slot_bytes();
            let victim = if self.host_spill.contains_key(&spill_key)
                || self.host_spill.len() >= self.max_host_spill_slots
            {
                let Some(victim) = self.spill_victim(spill_key) else {
                    // Never evict a pending restore or grow the bounded cache.
                    self.evict(ckpt_slot);
                    return Ok(false);
                };
                Some(victim)
            } else {
                None
            };

            let mut gdn_ssm = Vec::with_capacity(self.num_gdn_layers);
            let mut gdn_conv = Vec::with_capacity(self.num_gdn_layers);
            unsafe {
                for l in 0..self.num_gdn_layers {
                    let mut sb = vec![0u8; ssm_b];
                    let s_src = (self.gdn_ssm[l].as_ptr() as *const u8).add(ckpt_slot * ssm_b)
                        as *const c_void;
                    runtime.memcpy_d2h_async(&mut sb, s_src, stream)?;
                    gdn_ssm.push(sb);

                    let mut cb = vec![0u8; conv_b];
                    let c_src = (self.gdn_conv[l].as_ptr() as *const u8).add(ckpt_slot * conv_b)
                        as *const c_void;
                    runtime.memcpy_d2h_async(&mut cb, c_src, stream)?;
                    gdn_conv.push(cb);
                }
            }
            stream.synchronize()?;
            if let Some(old) = victim {
                self.host_spill.remove(&old);
                self.host_spill_lru.retain(|&h| h != old);
            }
            self.host_spill_lru.push_back(spill_key);
            self.host_spill.insert(
                spill_key,
                Q38HostPool3Snapshot {
                    lifetime: Arc::new(()),
                    token_offset,
                    gdn_ssm,
                    gdn_conv,
                },
            );
        }
        self.evict(ckpt_slot);
        Ok(true)
    }

    /// Restore a host-spilled checkpoint (`block_hash` or slot fallback key) into GPU `ckpt_slot`
    /// via real `memcpy_h2d_async` + stream sync.
    fn restore_host_to_gpu_slot(
        &mut self,
        runtime: &Arc<CudaRuntime>,
        stream: &CudaStream,
        block_hash: Option<u64>,
        ckpt_slot: usize,
    ) -> Result<bool> {
        let key = block_hash
            .filter(|&h| h != 0)
            .unwrap_or_else(|| Self::fallback_slot_key(ckpt_slot));
        let Some(token_offset) = self.host_spill.get(&key).map(|s| s.token_offset) else {
            return Ok(false);
        };
        self.ensure_slot(runtime, stream, ckpt_slot)?;
        let ssm_b = self.ssm_slot_bytes();
        let conv_b = self.conv_slot_bytes();
        if let Some(snap) = self.host_spill.get(&key) {
            unsafe {
                for l in 0..self.num_gdn_layers {
                    let s_dst = (self.gdn_ssm[l].raw_mut_ptr() as *mut u8).add(ckpt_slot * ssm_b)
                        as *mut c_void;
                    runtime.memcpy_h2d_async(s_dst, &snap.gdn_ssm[l], stream)?;

                    let c_dst = (self.gdn_conv[l].raw_mut_ptr() as *mut u8).add(ckpt_slot * conv_b)
                        as *mut c_void;
                    runtime.memcpy_h2d_async(c_dst, &snap.gdn_conv[l], stream)?;
                }
            }
            stream.synchronize()?;
        }
        self.mark_committed_with_hash(ckpt_slot, token_offset, Some(key));
        self.touch_host_lru(key);
        Ok(true)
    }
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

/// Pre-add `+1.0f32` to 0-centered Qwen3.8 RMSNorm weights in FP32 and convert to FP16 bits.
#[inline]
fn f32_add_unit_offset_to_f16(vals: &[f32]) -> Vec<u16> {
    vals.iter()
        .map(|&v| f32_to_f16_bits_clamped(v + 1.0f32))
        .collect()
}

/// Load a 0-centered Qwen3.8 RMSNorm weight (`input_layernorm`, `post_attention_layernorm`,
/// `final_norm`), pre-adding `+1.0` in FP32 -> FP16 ONCE at weight load time so BOTH
/// `p2p_allreduce_fp16_residual_rmsnorm` (which computes `a * rrms * w` without `+1.0`) AND
/// `rmsnorm_fp16` / `fused_add_rmsnorm_fp16` (`add_unit_offset = 0`) produce identical results.
fn load_full_f16_plus_one(
    inspector: &RealCheckpointInspector,
    runtime: &Arc<CudaRuntime>,
    name: &str,
) -> Result<(DeviceBuffer, Vec<usize>)> {
    let (vals_f32, shape) = inspector.read_tensor_as_f32(name)?;
    let vals_f16 = f32_add_unit_offset_to_f16(&vals_f32);
    Ok((upload_f16(runtime, &vals_f16)?, shape))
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

/// Decide whether `forward_step` should restore a committed Pool3 checkpoint into `slot`
/// (fallback path when `execute_pool3_ops(Restore)` has not already switched `slot_owner`).
#[inline]
fn q38_should_restore_pool3_in_forward_step(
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

/// Clear host-side per-slot tracking state when transitioning `slot` to `seq_id` on Pool3 restore
/// or full reset: clears `seq_seen_tokens[slot]` (prevents cross-request repetition penalty leakage),
/// resets `slot_uploaded_bt_len[slot] = 0` (forces full delta `block_table` re-upload), and assigns
/// `slot_owner[slot] = Some(seq_id)`.
#[inline]
fn q38_clear_slot_host_tracking(
    slot_owner: &mut [Option<SeqId>],
    slot_uploaded_bt_len: &mut [usize],
    seq_seen_tokens: &mut [HashSet<u32>],
    slot: usize,
    seq_id: SeqId,
) {
    seq_seen_tokens[slot].clear();
    slot_owner[slot] = Some(seq_id);
    slot_uploaded_bt_len[slot] = 0;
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

/// Slice rows `[row_start..row_end)` from a packed NVFP4 weight (`[N, K/2]` U8) + Humming scale
/// (`[K/16, N]` FP8 E4M3 with intra-64 8x8 tile perm) and repack for Humming SM75 AOT.
#[allow(clippy::too_many_arguments)]
fn load_nvfp4_row_sharded_linear(
    inspector: &RealCheckpointInspector,
    runtime: &Arc<CudaRuntime>,
    aot: &Sm75AotLibrary,
    stream: &CudaStream,
    weight_name: &str,
    row_start: usize,
    row_end: usize,
) -> Result<Qwen38LinearWeight> {
    let bundle = inspector.read_nvfp4_linear_bundle(weight_name)?;
    let local_n = row_end.saturating_sub(row_start);
    let shape_k = bundle.shape_k;
    let k_bytes = shape_k / 2;
    let num_groups_k = shape_k / 16;
    if local_n == 0 || local_n % 64 != 0 || row_start % 64 != 0 || row_end > bundle.shape_n {
        return Err(Sm75Error::InvalidConfig(format!(
            "NVFP4 row slice [{row_start}..{row_end}) for '{weight_name}' (N={}) must be 64-aligned",
            bundle.shape_n
        )));
    }

    let w_slice = &bundle.weight_packed[row_start * k_bytes..row_end * k_bytes];
    let mut s_slice = Vec::with_capacity(num_groups_k * local_n);
    for g in 0..num_groups_k {
        let base = g * bundle.shape_n;
        s_slice.extend_from_slice(&bundle.weight_scale_humming[base + row_start..base + row_end]);
    }

    let d_src = upload_bytes(runtime, w_slice)?;
    let d_repacked = runtime.alloc_device(w_slice.len())?;
    let rargs = Sm75HummingRepackArgs {
        src_weight: d_src.as_ptr(),
        dst_repacked: d_repacked.raw_mut_ptr(),
        num_experts: 1,
        shape_n: local_n as i32,
        shape_k: shape_k as i32,
        weight_bits: 4,
    };
    unsafe {
        aot.humming_repack_weight(&rargs, stream.raw())?;
    }
    stream.synchronize()?;

    Ok(Qwen38LinearWeight::Nvfp4 {
        repacked: d_repacked,
        scale: upload_bytes(runtime, &s_slice)?,
        scale2: upload_f32(runtime, &[bundle.weight_scale_2])?,
        shape_n: local_n,
        shape_k,
    })
}

/// Fuse NVFP4 `gate_proj` + `up_proj` row shards `[row_start..row_end)` into one Humming
/// `[2 * local_n, shape_k]` NVFP4 linear weight via `fuse_nvfp4_w13_scales` + `humming_repack_weight`.
#[allow(clippy::too_many_arguments)]
fn load_nvfp4_fused_gate_up(
    inspector: &RealCheckpointInspector,
    runtime: &Arc<CudaRuntime>,
    aot: &Sm75AotLibrary,
    stream: &CudaStream,
    gate_weight_name: &str,
    up_weight_name: &str,
    row_start: usize,
    row_end: usize,
) -> Result<Qwen38LinearWeight> {
    let g_bundle = inspector.read_nvfp4_linear_bundle(gate_weight_name)?;
    let u_bundle = inspector.read_nvfp4_linear_bundle(up_weight_name)?;
    if g_bundle.shape_n != u_bundle.shape_n || g_bundle.shape_k != u_bundle.shape_k {
        return Err(Sm75Error::InvalidConfig(format!(
            "NVFP4 gate/up shape mismatch: [{},{}] vs [{},{}]",
            g_bundle.shape_n, g_bundle.shape_k, u_bundle.shape_n, u_bundle.shape_k
        )));
    }
    let local_n = row_end.saturating_sub(row_start);
    let shape_k = g_bundle.shape_k;
    let k_bytes = shape_k / 2;
    let num_groups_k = shape_k / 16;

    // Raw scales (`[N, K/16]`) are rescaled cleanly by `fuse_nvfp4_w13_scales` then transformed.
    let g_stem = gate_weight_name
        .strip_suffix(".weight")
        .unwrap_or(gate_weight_name);
    let u_stem = up_weight_name
        .strip_suffix(".weight")
        .unwrap_or(up_weight_name);
    let (gs_raw, _) = inspector.read_tensor_bytes(&format!("{g_stem}.weight_scale"))?;
    let (us_raw, _) = inspector.read_tensor_bytes(&format!("{u_stem}.weight_scale"))?;

    let mut w_cat = Vec::with_capacity(2 * local_n * k_bytes);
    w_cat.extend_from_slice(&g_bundle.weight_packed[row_start * k_bytes..row_end * k_bytes]);
    w_cat.extend_from_slice(&u_bundle.weight_packed[row_start * k_bytes..row_end * k_bytes]);

    let gs_sl = &gs_raw[row_start * num_groups_k..row_end * num_groups_k];
    let us_sl = &us_raw[row_start * num_groups_k..row_end * num_groups_k];
    let (s_cat_raw, s2_fused) = fuse_nvfp4_w13_scales(
        gs_sl,
        g_bundle.weight_scale_2,
        us_sl,
        u_bundle.weight_scale_2,
    );
    let s_humming = transform_humming_nvfp4_weight_scale(&s_cat_raw, 2 * local_n, num_groups_k)?;

    let d_src = upload_bytes(runtime, &w_cat)?;
    let d_repacked = runtime.alloc_device(w_cat.len())?;
    let rargs = Sm75HummingRepackArgs {
        src_weight: d_src.as_ptr(),
        dst_repacked: d_repacked.raw_mut_ptr(),
        num_experts: 1,
        shape_n: (2 * local_n) as i32,
        shape_k: shape_k as i32,
        weight_bits: 4,
    };
    unsafe {
        aot.humming_repack_weight(&rargs, stream.raw())?;
    }
    stream.synchronize()?;

    Ok(Qwen38LinearWeight::Nvfp4 {
        repacked: d_repacked,
        scale: upload_bytes(runtime, &s_humming)?,
        scale2: upload_f32(runtime, &[s2_fused])?,
        shape_n: 2 * local_n,
        shape_k,
    })
}

/// Slice columns `[col_start..col_end)` from a packed NVFP4 `down_proj` (`[N, K/2]`) and repack.
#[allow(clippy::too_many_arguments)]
fn load_nvfp4_col_sharded_linear(
    inspector: &RealCheckpointInspector,
    runtime: &Arc<CudaRuntime>,
    aot: &Sm75AotLibrary,
    stream: &CudaStream,
    weight_name: &str,
    col_start: usize,
    col_end: usize,
) -> Result<Qwen38LinearWeight> {
    let bundle = inspector.read_nvfp4_linear_bundle(weight_name)?;
    let shape_n = bundle.shape_n;
    let local_k = col_end.saturating_sub(col_start);
    if local_k == 0 || col_start % 16 != 0 || local_k % 16 != 0 || col_end > bundle.shape_k {
        return Err(Sm75Error::InvalidConfig(format!(
            "NVFP4 col slice [{col_start}..{col_end}) for '{weight_name}' (K={}) must be 16-aligned",
            bundle.shape_k
        )));
    }
    let full_k_bytes = bundle.shape_k / 2;
    let local_k_bytes = local_k / 2;
    let b0 = col_start / 2;
    let b1 = b0 + local_k_bytes;

    let mut w_sl = Vec::with_capacity(shape_n * local_k_bytes);
    if col_start == 0 && local_k == bundle.shape_k {
        w_sl.extend_from_slice(&bundle.weight_packed);
    } else {
        for r in 0..shape_n {
            w_sl.extend_from_slice(&bundle.weight_packed[r * full_k_bytes + b0..r * full_k_bytes + b1]);
        }
    }

    // `weight_scale_humming` is `[K/16, N]` so slicing groups `g0..g1` is contiguous and exact!
    let g0 = col_start / 16;
    let g1 = col_end / 16;
    let s_sl = &bundle.weight_scale_humming[g0 * shape_n..g1 * shape_n];

    let d_src = upload_bytes(runtime, &w_sl)?;
    let d_repacked = runtime.alloc_device(w_sl.len())?;
    let rargs = Sm75HummingRepackArgs {
        src_weight: d_src.as_ptr(),
        dst_repacked: d_repacked.raw_mut_ptr(),
        num_experts: 1,
        shape_n: shape_n as i32,
        shape_k: local_k as i32,
        weight_bits: 4,
    };
    unsafe {
        aot.humming_repack_weight(&rargs, stream.raw())?;
    }
    stream.synchronize()?;

    Ok(Qwen38LinearWeight::Nvfp4 {
        repacked: d_repacked,
        scale: upload_bytes(runtime, s_sl)?,
        scale2: upload_f32(runtime, &[bundle.weight_scale_2])?,
        shape_n,
        shape_k: local_k,
    })
}

/// Load a full-width dense linear tensor directly through R2-02 `read_linear_as_int8_g128_or_fallback`
/// when `tp == 1`, or slice rows/cols and quantize through `quantize_and_upload_dense_weight` when `tp > 1`.
#[allow(clippy::too_many_arguments)]
fn load_q38_row_sharded_dense(
    inspector: &RealCheckpointInspector,
    runtime: &Arc<CudaRuntime>,
    weight_name: &str,
    row_ranges: &[(usize, usize)],
    full_rows: usize,
    fp8_block_size: (usize, usize),
    dense_quant: DenseQuantMode,
    int8_sqnr_min_db: f32,
    has_humming_int8: bool,
    rank: u32,
    quant_summary: &mut Int8QuantSummary,
) -> Result<Qwen38LinearWeight> {
    let is_full = row_ranges.len() == 1 && row_ranges[0] == (0, full_rows);
    if is_full && dense_quant == DenseQuantMode::Int8Group128 && !env_int8_cublaslt_prefill() {
        let (outcome, _audit) = inspector.read_linear_as_int8_g128_or_fallback(
            weight_name,
            has_humming_int8,
            int8_sqnr_min_db,
            fp8_block_size,
            false,
        )?;
        match outcome {
            QuantConversionOutcome::Int8(qw) => {
                quant_summary.quantized_tensors += 1;
                if qw.sqnr_db.is_finite() {
                    quant_summary.min_sqnr_db = quant_summary.min_sqnr_db.min(qw.sqnr_db);
                }
                let qweight_flat = upload_bytes(runtime, bytemuck::cast_slice(&qw.qweight_flat))?;
                let w_scale = upload_f32(runtime, &qw.w_scale)?;
                let flat = Arc::new(Int8FlatWeight {
                    qweight_flat,
                    w_scale,
                    n: qw.n,
                    k: qw.k,
                    bs_is_humming_layout: qw.bs_is_humming_layout,
                    humming_supported: AtomicBool::new(has_humming_int8 && qw.bs_is_humming_layout),
                    humming_sk_supported: AtomicBool::new(
                        has_humming_int8
                            && qw.bs_is_humming_layout
                            && humming_int8_prefers_stream_k(qw.n, qw.k),
                    ),
                    cublaslt_per_ch: None,
                });
                return Ok(Qwen38LinearWeight::Dense(DenseLinearWeight::Int8W8A8(flat)));
            }
            QuantConversionOutcome::FallbackFp16 { .. } => {
                quant_summary.fp16_fallback_tensors += 1;
                let (f16_vals, _, _) = decode_rows_f16(inspector, weight_name, row_ranges)?;
                return Ok(Qwen38LinearWeight::Dense(DenseLinearWeight::Fp16(
                    upload_f16(runtime, &f16_vals)?,
                )));
            }
        }
    }
    // F01: Direct sliced `FP8 -> FP32 -> INT8-G128` on `TP > 1` (zero intermediate FP16 clamping!).
    if !is_full && dense_quant == DenseQuantMode::Int8Group128 && !env_int8_cublaslt_prefill() {
        if let Some(meta) = inspector.tensor_meta(weight_name) {
            if meta.dtype == SafeDType::F8E4M3 && meta.shape.len() == 2 {
                let slice_n: usize = row_ranges.iter().map(|&(s, e)| e.saturating_sub(s)).sum();
                let k = meta.shape[1];
                if !should_never_quantize_tensor(weight_name, slice_n, k) {
                    let (raw, _) = inspector.read_tensor_bytes(weight_name)?;
                    let stem = weight_name.strip_suffix(".weight").unwrap_or(weight_name);
                    let scale_name = [
                        format!("{stem}.weight_scale_inv"),
                        format!("{stem}.weight_scale"),
                        format!("{stem}.scale_inv"),
                    ]
                    .into_iter()
                    .find(|c| inspector.has_tensor(c));
                    if let Some(ref sn) = scale_name {
                        let (s_raw, s_meta) = inspector.read_tensor_bytes(sn)?;
                        let ranges_len: Vec<(usize, usize)> = row_ranges
                            .iter()
                            .map(|&(s, e)| (s, e.saturating_sub(s)))
                            .collect();
                        let qw = quantize_fp8_row_ranges_to_int8_g128_flat(
                            &raw,
                            meta.shape[0],
                            k,
                            &ranges_len,
                            &s_raw,
                            s_meta.dtype,
                            &s_meta.shape,
                            fp8_block_size,
                            has_humming_int8,
                            int8_sqnr_min_db,
                            weight_name,
                        )?;
                        if qw.passed_sqnr {
                            let fp16_bytes = qw.n * qw.k * 2;
                            let int8_bytes = qw.qweight_flat.len() + qw.w_scale.len() * 4;
                            quant_summary.record_quantized(
                                false,
                                qw.sqnr_db,
                                fp16_bytes.saturating_sub(int8_bytes) as u64,
                            );
                            let qweight_flat =
                                upload_bytes(runtime, bytemuck::cast_slice(&qw.qweight_flat))?;
                            let w_scale = upload_f32(runtime, &qw.w_scale)?;
                            let flat = Arc::new(Int8FlatWeight {
                                qweight_flat,
                                w_scale,
                                n: qw.n,
                                k: qw.k,
                                bs_is_humming_layout: qw.bs_is_humming_layout,
                                humming_supported: AtomicBool::new(
                                    has_humming_int8 && qw.bs_is_humming_layout,
                                ),
                                humming_sk_supported: AtomicBool::new(
                                    has_humming_int8
                                        && qw.bs_is_humming_layout
                                        && humming_int8_prefers_stream_k(qw.n, qw.k),
                                ),
                                cublaslt_per_ch: None,
                            });
                            return Ok(Qwen38LinearWeight::Dense(DenseLinearWeight::Int8W8A8(flat)));
                        }
                        quant_summary.record_fallback();
                        let (f16_vals, _, _) =
                            decode_rows_f16(inspector, weight_name, row_ranges)?;
                        return Ok(Qwen38LinearWeight::Dense(DenseLinearWeight::Fp16(
                            upload_f16(runtime, &f16_vals)?,
                        )));
                    }
                }
            }
        }
    }
    let (host, n, k) = decode_rows_host(inspector, weight_name, row_ranges)?;
    let w = quantize_and_upload_dense_weight(
        runtime,
        weight_name,
        host,
        n,
        k,
        dense_quant,
        int8_sqnr_min_db,
        has_humming_int8,
        rank,
        quant_summary,
    )?;
    Ok(Qwen38LinearWeight::Dense(w))
}

#[allow(clippy::too_many_arguments)]
fn load_q38_col_sharded_dense(
    inspector: &RealCheckpointInspector,
    runtime: &Arc<CudaRuntime>,
    weight_name: &str,
    col_start: usize,
    col_end: usize,
    full_cols: usize,
    fp8_block_size: (usize, usize),
    dense_quant: DenseQuantMode,
    int8_sqnr_min_db: f32,
    has_humming_int8: bool,
    rank: u32,
    quant_summary: &mut Int8QuantSummary,
) -> Result<Qwen38LinearWeight> {
    let is_full = col_start == 0 && col_end == full_cols;
    if is_full && dense_quant == DenseQuantMode::Int8Group128 && !env_int8_cublaslt_prefill() {
        let (outcome, _audit) = inspector.read_linear_as_int8_g128_or_fallback(
            weight_name,
            has_humming_int8,
            int8_sqnr_min_db,
            fp8_block_size,
            false,
        )?;
        match outcome {
            QuantConversionOutcome::Int8(qw) => {
                quant_summary.quantized_tensors += 1;
                if qw.sqnr_db.is_finite() {
                    quant_summary.min_sqnr_db = quant_summary.min_sqnr_db.min(qw.sqnr_db);
                }
                let qweight_flat = upload_bytes(runtime, bytemuck::cast_slice(&qw.qweight_flat))?;
                let w_scale = upload_f32(runtime, &qw.w_scale)?;
                let flat = Arc::new(Int8FlatWeight {
                    qweight_flat,
                    w_scale,
                    n: qw.n,
                    k: qw.k,
                    bs_is_humming_layout: qw.bs_is_humming_layout,
                    humming_supported: AtomicBool::new(has_humming_int8 && qw.bs_is_humming_layout),
                    humming_sk_supported: AtomicBool::new(
                        has_humming_int8
                            && qw.bs_is_humming_layout
                            && humming_int8_prefers_stream_k(qw.n, qw.k),
                    ),
                    cublaslt_per_ch: None,
                });
                return Ok(Qwen38LinearWeight::Dense(DenseLinearWeight::Int8W8A8(flat)));
            }
            QuantConversionOutcome::FallbackFp16 { .. } => {
                quant_summary.fp16_fallback_tensors += 1;
                let (f16_vals, _, _) =
                    crate::spec_gpu::decode_cols_f16(inspector, weight_name, col_start, col_end)?;
                return Ok(Qwen38LinearWeight::Dense(DenseLinearWeight::Fp16(
                    upload_f16(runtime, &f16_vals)?,
                )));
            }
        }
    }
    // F01: Direct column-sliced `FP8 -> FP32 -> INT8-G128` on `TP > 1` (zero FP16 intermediate clamp!).
    if !is_full && dense_quant == DenseQuantMode::Int8Group128 && !env_int8_cublaslt_prefill() {
        if let Some(meta) = inspector.tensor_meta(weight_name) {
            if meta.dtype == SafeDType::F8E4M3 && meta.shape.len() == 2 {
                let n = meta.shape[0];
                let col_len = col_end.saturating_sub(col_start);
                if !should_never_quantize_tensor(weight_name, n, col_len) {
                    let (raw, _) = inspector.read_tensor_bytes(weight_name)?;
                    let stem = weight_name.strip_suffix(".weight").unwrap_or(weight_name);
                    let scale_name = [
                        format!("{stem}.weight_scale_inv"),
                        format!("{stem}.weight_scale"),
                        format!("{stem}.scale_inv"),
                    ]
                    .into_iter()
                    .find(|c| inspector.has_tensor(c));
                    if let Some(ref sn) = scale_name {
                        let (s_raw, s_meta) = inspector.read_tensor_bytes(sn)?;
                        let qw = quantize_fp8_col_slice_to_int8_g128_flat(
                            &raw,
                            n,
                            meta.shape[1],
                            col_start,
                            col_len,
                            &s_raw,
                            s_meta.dtype,
                            &s_meta.shape,
                            fp8_block_size,
                            has_humming_int8,
                            int8_sqnr_min_db,
                            weight_name,
                        )?;
                        if qw.passed_sqnr {
                            let fp16_bytes = qw.n * qw.k * 2;
                            let int8_bytes = qw.qweight_flat.len() + qw.w_scale.len() * 4;
                            quant_summary.record_quantized(
                                false,
                                qw.sqnr_db,
                                fp16_bytes.saturating_sub(int8_bytes) as u64,
                            );
                            let qweight_flat =
                                upload_bytes(runtime, bytemuck::cast_slice(&qw.qweight_flat))?;
                            let w_scale = upload_f32(runtime, &qw.w_scale)?;
                            let flat = Arc::new(Int8FlatWeight {
                                qweight_flat,
                                w_scale,
                                n: qw.n,
                                k: qw.k,
                                bs_is_humming_layout: qw.bs_is_humming_layout,
                                humming_supported: AtomicBool::new(
                                    has_humming_int8 && qw.bs_is_humming_layout,
                                ),
                                humming_sk_supported: AtomicBool::new(
                                    has_humming_int8
                                        && qw.bs_is_humming_layout
                                        && humming_int8_prefers_stream_k(qw.n, qw.k),
                                ),
                                cublaslt_per_ch: None,
                            });
                            return Ok(Qwen38LinearWeight::Dense(DenseLinearWeight::Int8W8A8(flat)));
                        }
                        quant_summary.record_fallback();
                        let (f16_vals, _, _) = crate::spec_gpu::decode_cols_f16(
                            inspector,
                            weight_name,
                            col_start,
                            col_end,
                        )?;
                        return Ok(Qwen38LinearWeight::Dense(DenseLinearWeight::Fp16(
                            upload_f16(runtime, &f16_vals)?,
                        )));
                    }
                }
            }
        }
    }
    let (host, n, k) = decode_cols_host(inspector, weight_name, col_start, col_end)?;
    let w = quantize_and_upload_dense_weight(
        runtime,
        weight_name,
        host,
        n,
        k,
        dense_quant,
        int8_sqnr_min_db,
        has_humming_int8,
        rank,
        quant_summary,
    )?;
    Ok(Qwen38LinearWeight::Dense(w))
}

fn has_nvfp4_weight(inspector: &RealCheckpointInspector, weight_name: &str) -> bool {
    let stem = weight_name.strip_suffix(".weight").unwrap_or(weight_name);
    inspector.has_tensor(&format!("{stem}.weight_scale_2"))
}

#[allow(clippy::too_many_arguments)]
fn load_q38_gdn_layer(
    inspector: &RealCheckpointInspector,
    runtime: &Arc<CudaRuntime>,
    prefix: &str,
    rank: usize,
    _tp: usize,
    meta: &Qwen38RuntimeMeta,
    gdn_q_local: usize,
    gdn_v_local: usize,
    fp8_block_size: (usize, usize),
    dense_quant: DenseQuantMode,
    int8_sqnr_min_db: f32,
    has_humming_int8: bool,
    quant_summary: &mut Int8QuantSummary,
) -> Result<Q38GdnLayerWeights> {
    let hd = meta.gdn_head_dim;
    let total_q = meta.gdn_q_heads;
    let total_v = meta.gdn_v_heads;
    let q_start = rank * gdn_q_local * hd;
    let q_end = q_start + gdn_q_local * hd;
    let v_start = rank * gdn_v_local * hd;
    let v_end = v_start + gdn_v_local * hd;
    let conv_ch = (2 * gdn_q_local + gdn_v_local) * hd;
    let v_span = gdn_v_local * hd;

    let qkv_name = format!("{prefix}in_proj_qkv.weight");
    let z_name = format!("{prefix}in_proj_z.weight");
    let qkvz_name = format!("{prefix}in_proj_qkvz.weight");

    let in_proj_qkvz = if inspector.has_tensor(&qkv_name) && inspector.has_tensor(&z_name) {
        let q_tot = total_q * hd;
        let qkv_ranges = [
            (q_start, q_end),
            (q_tot + q_start, q_tot + q_end),
            (2 * q_tot + v_start, 2 * q_tot + v_end),
        ];
        let (qkv_host, _, k_dim) = decode_rows_host(inspector, &qkv_name, &qkv_ranges)?;
        let (z_host, _, _) = decode_rows_host(inspector, &z_name, &[(v_start, v_end)])?;
        let fused = SlicedWeightHost::concat(qkv_host, z_host);
        let w = quantize_and_upload_dense_weight(
            runtime,
            &format!("{prefix}in_proj_qkvz.weight"),
            fused,
            conv_ch + v_span,
            k_dim,
            dense_quant,
            int8_sqnr_min_db,
            has_humming_int8,
            rank as u32,
            quant_summary,
        )?;
        Qwen38LinearWeight::Dense(w)
    } else if inspector.has_tensor(&qkvz_name) {
        // Grouped Qwen3.5/3.8 `in_proj_qkvz`: `[q_tot, k_tot, v_tot, z_tot]` (or interleaved per q-group).
        let q_tot = total_q * hd;
        let v_tot = total_v * hd;
        let ranges = [
            (q_start, q_end),
            (q_tot + q_start, q_tot + q_end),
            (2 * q_tot + v_start, 2 * q_tot + v_end),
            (2 * q_tot + v_tot + v_start, 2 * q_tot + v_tot + v_end),
        ];
        load_q38_row_sharded_dense(
            inspector,
            runtime,
            &qkvz_name,
            &ranges,
            2 * q_tot + 2 * v_tot,
            fp8_block_size,
            dense_quant,
            int8_sqnr_min_db,
            has_humming_int8,
            rank as u32,
            quant_summary,
        )?
    } else {
        return Err(Sm75Error::Loader(format!(
            "GDN layer '{prefix}' missing both in_proj_qkv+in_proj_z and in_proj_qkvz"
        )));
    };

    // Permanently FP16 `in_proj_ab` (`[2 * v_h, H]`, never-quantize GDN scalar gates).
    let a_name = format!("{prefix}in_proj_a.weight");
    let b_name = format!("{prefix}in_proj_b.weight");
    let ba_name = format!("{prefix}in_proj_ba.weight");
    let vh_s = rank * gdn_v_local;
    let vh_e = vh_s + gdn_v_local;
    let in_proj_ab = if inspector.has_tensor(&a_name) && inspector.has_tensor(&b_name) {
        let (mut a_f16, _, _) = decode_rows_f16(inspector, &a_name, &[(vh_s, vh_e)])?;
        let (b_f16, _, _) = decode_rows_f16(inspector, &b_name, &[(vh_s, vh_e)])?;
        a_f16.extend_from_slice(&b_f16);
        upload_f16(runtime, &a_f16)?
    } else if inspector.has_tensor(&ba_name) {
        // `in_proj_ba` has `[b(total_v); a(total_v)]` -> reorder to `[a_local; b_local]`.
        let (mut a_f16, _, _) =
            decode_rows_f16(inspector, &ba_name, &[(total_v + vh_s, total_v + vh_e)])?;
        let (b_f16, _, _) = decode_rows_f16(inspector, &ba_name, &[(vh_s, vh_e)])?;
        a_f16.extend_from_slice(&b_f16);
        upload_f16(runtime, &a_f16)?
    } else {
        return Err(Sm75Error::Loader(format!(
            "GDN layer '{prefix}' missing in_proj_a/b and in_proj_ba"
        )));
    };

    // Permanently FP16 `conv1d` sliced to `[q_local; k_local; v_local]`.
    let q_tot = total_q * hd;
    let conv_ranges = [
        (q_start, q_end),
        (q_tot + q_start, q_tot + q_end),
        (2 * q_tot + v_start, 2 * q_tot + v_end),
    ];
    let (conv_f16, _, _) =
        decode_rows_f16(inspector, &format!("{prefix}conv1d.weight"), &conv_ranges)?;
    let conv1d = upload_f16(runtime, &conv_f16)?;

    // Permanently FP32 `A_log` & `dt_bias` (`[gdn_v_local]`).
    let (a_log_all, _) = inspector.read_tensor_as_f32(&format!("{prefix}A_log"))?;
    let a_log = upload_f32(runtime, &a_log_all[vh_s..vh_e])?;
    let (dt_all, _) = inspector.read_tensor_as_f32(&format!("{prefix}dt_bias"))?;
    let dt_bias = upload_f32(runtime, &dt_all[vh_s..vh_e])?;

    // Permanently FP16 `norm.weight` (`[128]`).
    let (norm_w, _) = load_full_f16(inspector, runtime, &format!("{prefix}norm.weight"))?;

    // Column-sharded `out_proj` (`[H, gdn_v_local * 128]`, FP8/BF16 -> single-copy INT8 Group128).
    let out_name = format!("{prefix}out_proj.weight");
    let full_v_cols = total_v * hd;
    let out_proj = load_q38_col_sharded_dense(
        inspector,
        runtime,
        &out_name,
        v_start,
        v_end,
        full_v_cols,
        fp8_block_size,
        dense_quant,
        int8_sqnr_min_db,
        has_humming_int8,
        rank as u32,
        quant_summary,
    )?;

    Ok(Q38GdnLayerWeights {
        in_proj_qkvz,
        in_proj_ab,
        conv1d,
        a_log,
        dt_bias,
        norm_w,
        out_proj,
    })
}

#[allow(clippy::too_many_arguments)]
fn load_q38_full_attn_layer(
    inspector: &RealCheckpointInspector,
    runtime: &Arc<CudaRuntime>,
    prefix: &str,
    rank: usize,
    kv_rank: usize,
    meta: &Qwen38RuntimeMeta,
    q_local: usize,
    kv_local: usize,
    fp8_block_size: (usize, usize),
    dense_quant: DenseQuantMode,
    int8_sqnr_min_db: f32,
    has_humming_int8: bool,
    quant_summary: &mut Int8QuantSummary,
) -> Result<Q38FullAttnLayerWeights> {
    let hd = meta.head_dim;
    let q_name = format!("{prefix}q_proj.weight");
    let k_name = format!("{prefix}k_proj.weight");
    let v_name = format!("{prefix}v_proj.weight");
    let o_name = format!("{prefix}o_proj.weight");

    let q_meta = inspector
        .tensor_meta(&q_name)
        .ok_or_else(|| Sm75Error::Loader(format!("missing tensor '{q_name}'")))?;
    let is_gated_q = q_meta.shape[0] >= 2 * meta.num_q_heads * hd;
    let q_mult = if is_gated_q { 2 } else { 1 };
    let q_rows_local = q_mult * q_local * hd;
    let q_row_s = rank * q_rows_local;
    let q_row_e = q_row_s + q_rows_local;

    let kv_rows_local = kv_local * hd;
    let kv_row_s = kv_rank * kv_rows_local;
    let kv_row_e = kv_row_s + kv_rows_local;

    let (q_h, _, k_dim) = decode_rows_host(inspector, &q_name, &[(q_row_s, q_row_e)])?;
    let (k_h, _, _) = decode_rows_host(inspector, &k_name, &[(kv_row_s, kv_row_e)])?;
    let (v_h, _, _) = decode_rows_host(inspector, &v_name, &[(kv_row_s, kv_row_e)])?;
    let qkv_host = SlicedWeightHost::concat(SlicedWeightHost::concat(q_h, k_h), v_h);
    let qkv_w = quantize_and_upload_dense_weight(
        runtime,
        &format!("{prefix}qkv_proj.weight"),
        qkv_host,
        q_rows_local + 2 * kv_rows_local,
        k_dim,
        dense_quant,
        int8_sqnr_min_db,
        has_humming_int8,
        rank as u32,
        quant_summary,
    )?;

    let o_col_s = rank * q_local * hd;
    let o_col_e = o_col_s + q_local * hd;
    let o_proj = load_q38_col_sharded_dense(
        inspector,
        runtime,
        &o_name,
        o_col_s,
        o_col_e,
        meta.num_q_heads * hd,
        fp8_block_size,
        dense_quant,
        int8_sqnr_min_db,
        has_humming_int8,
        rank as u32,
        quant_summary,
    )?;

    let (q_norm, _) = load_full_f16(inspector, runtime, &format!("{prefix}q_norm.weight"))?;
    let (k_norm, _) = load_full_f16(inspector, runtime, &format!("{prefix}k_norm.weight"))?;

    let k_scale = inspector
        .read_tensor_as_f32(&format!("{prefix}k_scale"))
        .ok()
        .and_then(|(v, _)| v.first().copied())
        .filter(|v| v.is_finite() && *v > 0.0)
        .unwrap_or(1.0);
    let v_scale = inspector
        .read_tensor_as_f32(&format!("{prefix}v_scale"))
        .ok()
        .and_then(|(v, _)| v.first().copied())
        .filter(|v| v.is_finite() && *v > 0.0)
        .unwrap_or(1.0);

    Ok(Q38FullAttnLayerWeights {
        qkv_proj: Qwen38LinearWeight::Dense(qkv_w),
        o_proj,
        q_norm,
        k_norm,
        is_gated_q,
        k_scale,
        v_scale,
    })
}

#[allow(clippy::too_many_arguments)]
fn load_q38_mlp_layer(
    inspector: &RealCheckpointInspector,
    runtime: &Arc<CudaRuntime>,
    aot: &Sm75AotLibrary,
    stream: &CudaStream,
    prefix: &str,
    inter_start: usize,
    inter_end: usize,
    full_inter: usize,
    fp8_block_size: (usize, usize),
    dense_quant: DenseQuantMode,
    int8_sqnr_min_db: f32,
    has_humming_int8: bool,
    rank: u32,
    quant_summary: &mut Int8QuantSummary,
) -> Result<Q38MlpWeights> {
    let gate_name = format!("{prefix}gate_proj.weight");
    let up_name = format!("{prefix}up_proj.weight");
    let down_name = format!("{prefix}down_proj.weight");
    let local_inter = inter_end - inter_start;

    let gate_up_proj = if has_nvfp4_weight(inspector, &gate_name)
        && has_nvfp4_weight(inspector, &up_name)
    {
        load_nvfp4_fused_gate_up(
            inspector,
            runtime,
            aot,
            stream,
            &gate_name,
            &up_name,
            inter_start,
            inter_end,
        )?
    } else {
        let (g_h, _, k_dim) = decode_rows_host(inspector, &gate_name, &[(inter_start, inter_end)])?;
        let (u_h, _, _) = decode_rows_host(inspector, &up_name, &[(inter_start, inter_end)])?;
        let fused = SlicedWeightHost::concat(g_h, u_h);
        let w = quantize_and_upload_dense_weight(
            runtime,
            &format!("{prefix}gate_up_proj.weight"),
            fused,
            2 * local_inter,
            k_dim,
            dense_quant,
            int8_sqnr_min_db,
            has_humming_int8,
            rank,
            quant_summary,
        )?;
        Qwen38LinearWeight::Dense(w)
    };

    let down_proj = if has_nvfp4_weight(inspector, &down_name) {
        load_nvfp4_col_sharded_linear(
            inspector,
            runtime,
            aot,
            stream,
            &down_name,
            inter_start,
            inter_end,
        )?
    } else {
        load_q38_col_sharded_dense(
            inspector,
            runtime,
            &down_name,
            inter_start,
            inter_end,
            full_inter,
            fp8_block_size,
            dense_quant,
            int8_sqnr_min_db,
            has_humming_int8,
            rank,
            quant_summary,
        )?
    };

    Ok(Q38MlpWeights {
        gate_up_proj,
        down_proj,
    })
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

/// Per-full-attention-layer metadata persisted inside `.sm75pack` v2 (`q38.pack.meta.json`).
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize, PartialEq)]
struct Q38FullAttnPackMeta {
    is_gated_q: bool,
    k_scale: f32,
    v_scale: f32,
}

/// Rank-level structural metadata persisted inside `.sm75pack` v2 (`q38.pack.meta.json`)
/// so warm `.sm75pack` hydration skips ALL 129 serial GPU repack syncs and Safetensors decoding.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize, PartialEq)]
struct Q38PackMeta {
    num_layers: usize,
    gdn_count: usize,
    attn_count: usize,
    any_gated_q: bool,
    any_plain_q: bool,
    full_attn_meta: Vec<Q38FullAttnPackMeta>,
    quantized_tensors: usize,
    w8a16_tensors: usize,
    fp16_fallback_tensors: usize,
}

fn q38_pack_write_buf_f16(
    builder: &mut ModelPackBuilder,
    name: &str,
    buf: &DeviceBuffer,
    scratch: &mut Vec<u8>,
) -> Result<()> {
    let nbytes = buf.len();
    scratch.resize(nbytes, 0);
    buf.copy_to_host(&mut scratch[..nbytes])?;
    builder.write_fp16_bytes(name, vec![nbytes / 2], &scratch[..nbytes])
}

fn q38_pack_write_buf_f32(
    builder: &mut ModelPackBuilder,
    name: &str,
    buf: &DeviceBuffer,
    scratch: &mut Vec<u8>,
) -> Result<()> {
    let nbytes = buf.len();
    scratch.resize(nbytes, 0);
    buf.copy_to_host(&mut scratch[..nbytes])?;
    builder.write_raw_tensor(&PackTensorInput {
        name: name.to_string(),
        dtype: SafeDType::F32,
        shape: vec![nbytes / 4],
        precision: LayerPrecision::Fp32,
        repacked_for_sm75: false,
        bs_is_humming_layout: false,
        scale2: None,
        sqnr_fallback_flags: 0,
        failed_experts: Vec::new(),
        quant_kind: "fp32".to_string(),
        data: &scratch[..nbytes],
    })
}

fn q38_pack_write_linear(
    builder: &mut ModelPackBuilder,
    name: &str,
    w: &Qwen38LinearWeight,
    scratch_a: &mut Vec<u8>,
    scratch_b: &mut Vec<u8>,
) -> Result<()> {
    match w {
        Qwen38LinearWeight::Nvfp4 {
            repacked,
            scale,
            scale2,
            shape_n,
            shape_k,
        } => {
            let wb = repacked.len();
            scratch_a.resize(wb, 0);
            repacked.copy_to_host(&mut scratch_a[..wb])?;
            let sb = scale.len();
            scratch_b.resize(sb, 0);
            scale.copy_to_host(&mut scratch_b[..sb])?;
            let mut s2_raw = vec![0u8; scale2.len().max(4)];
            scale2.copy_to_host(&mut s2_raw[..scale2.len()])?;
            let s2_val = f32::from_le_bytes([s2_raw[0], s2_raw[1], s2_raw[2], s2_raw[3]]);
            let s2_slice = [s2_val];
            builder.write_nvfp4_bundle(
                name,
                &Nvfp4PackedRecord {
                    weight_repacked: &scratch_a[..wb],
                    weight_shape: vec![*shape_n, *shape_k],
                    scale_humming: &scratch_b[..sb],
                    scale_shape: vec![*shape_n, *shape_k / 16],
                    scale2: s2_val,
                    scale2_vec: Some(&s2_slice),
                    weight_vec4: None,
                    vec4_shape: None,
                },
            )
        }
        Qwen38LinearWeight::Dense(DenseLinearWeight::Fp16(buf)) => {
            q38_pack_write_buf_f16(builder, name, buf, scratch_a)
        }
        Qwen38LinearWeight::Dense(DenseLinearWeight::Int8W8A8(flat)) => {
            let qb = flat.n * flat.k;
            let q_len = flat.qweight_flat.len();
            scratch_a.resize(q_len, 0);
            flat.qweight_flat.copy_to_host(&mut scratch_a[..q_len])?;
            let sb = (flat.k / INT8_GROUP_SIZE) * flat.n * 4;
            let s_len = flat.w_scale.len();
            scratch_b.resize(s_len, 0);
            flat.w_scale.copy_to_host(&mut scratch_b[..s_len])?;
            let q_i8: &[i8] = bytemuck::cast_slice(&scratch_a[..qb]);
            let s_f32: &[f32] = bytemuck::cast_slice(&scratch_b[..sb]);
            builder.write_int8_raw(
                name,
                q_i8,
                s_f32,
                flat.n,
                flat.k,
                None,
                flat.bs_is_humming_layout,
                0,
                Vec::new(),
            )
        }
        Qwen38LinearWeight::Dense(DenseLinearWeight::Int8W8A16(flat)) => {
            let qb = flat.n * flat.k;
            let q_len = flat.qweight_flat.len();
            scratch_a.resize(q_len, 0);
            flat.qweight_flat.copy_to_host(&mut scratch_a[..q_len])?;
            let sb = (flat.k / INT8_GROUP_SIZE) * flat.n * 4;
            let s_len = flat.w_scale.len();
            scratch_b.resize(s_len, 0);
            flat.w_scale.copy_to_host(&mut scratch_b[..s_len])?;
            let q_i8: &[i8] = bytemuck::cast_slice(&scratch_a[..qb]);
            let s_f32: &[f32] = bytemuck::cast_slice(&scratch_b[..sb]);
            builder.write_int8_raw(
                name,
                q_i8,
                s_f32,
                flat.n,
                flat.k,
                None,
                flat.bs_is_humming_layout,
                1,
                Vec::new(),
            )
        }
    }
}

fn q38_pack_take_buf(
    tensors: &mut HashMap<String, LoadedGpuTensor>,
    name: &str,
) -> Result<DeviceBuffer> {
    tensors
        .remove(name)
        .map(|t| t.buffer)
        .ok_or_else(|| Sm75Error::Loader(format!(".sm75pack missing required tensor '{name}'")))
}

fn q38_pack_hydrate_linear(
    hydrator: &ModelPackHydrator,
    tensors: &mut HashMap<String, LoadedGpuTensor>,
    runtime: &Arc<CudaRuntime>,
    name: &str,
    has_humming_int8: bool,
) -> Result<Qwen38LinearWeight> {
    let nvfp4_w = format!("{name}.weight");
    let nvfp4_s = format!("{name}.weight_scale");
    if hydrator.has_tensor(&nvfp4_w) && hydrator.has_tensor(&nvfp4_s) {
        let entry = hydrator
            .entry(&nvfp4_w)
            .ok_or_else(|| Sm75Error::Loader(format!(".sm75pack missing entry '{nvfp4_w}'")))?;
        let shape_n = entry.shape.first().copied().unwrap_or(0);
        let shape_k = entry.shape.get(1).copied().unwrap_or(0);
        let s2_val = entry.scale2.unwrap_or(1.0);
        let repacked = q38_pack_take_buf(tensors, &nvfp4_w)?;
        let scale = q38_pack_take_buf(tensors, &nvfp4_s)?;
        let scale2_key = format!("{name}.weight_scale_2");
        let scale2 = if let Some(t2) = tensors.remove(&scale2_key) {
            t2.buffer
        } else {
            upload_f32(runtime, &[s2_val])?
        };
        return Ok(Qwen38LinearWeight::Nvfp4 {
            repacked,
            scale,
            scale2,
            shape_n,
            shape_k,
        });
    }

    let i8_q = format!("{name}.qweight_flat");
    let i8_s = format!("{name}.w_scale");
    if hydrator.has_tensor(&i8_q) && hydrator.has_tensor(&i8_s) {
        let entry = hydrator
            .entry(&i8_q)
            .ok_or_else(|| Sm75Error::Loader(format!(".sm75pack missing entry '{i8_q}'")))?;
        let k_packs = entry.shape.first().copied().unwrap_or(0);
        let n = entry.shape.get(1).copied().unwrap_or(0);
        let k = k_packs * 16;
        let bs_is_humming_layout = entry.bs_is_humming_layout;
        let is_w8a16 = (entry.sqnr_fallback_flags & 1) != 0;
        let qweight_flat = q38_pack_take_buf(tensors, &i8_q)?;
        let w_scale = q38_pack_take_buf(tensors, &i8_s)?;
        let flat = Arc::new(Int8FlatWeight {
            qweight_flat,
            w_scale,
            n,
            k,
            bs_is_humming_layout,
            humming_supported: AtomicBool::new(has_humming_int8),
            humming_sk_supported: AtomicBool::new(
                has_humming_int8 && humming_int8_prefers_stream_k(n, k),
            ),
            cublaslt_per_ch: None,
        });
        return Ok(Qwen38LinearWeight::Dense(if is_w8a16 {
            DenseLinearWeight::Int8W8A16(flat)
        } else {
            DenseLinearWeight::Int8W8A8(flat)
        }));
    }

    let fp16_buf = q38_pack_take_buf(tensors, name)?;
    Ok(Qwen38LinearWeight::Dense(DenseLinearWeight::Fp16(fp16_buf)))
}

struct Q38HydratedWeights {
    embed_tokens: DeviceBuffer,
    final_norm: DeviceBuffer,
    lm_head_tp: Qwen38LinearWeight,
    layers: Vec<Q38LayerWeights>,
    gdn_count: usize,
    attn_count: usize,
    any_gated_q: bool,
    any_plain_q: bool,
    quant_summary: Int8QuantSummary,
    status: PackCacheStatus,
}

fn try_hydrate_qwen38_from_pack(
    spec: &ModelPackSpec,
    key: &sm75_loader::ModelPackKey,
    rank: u32,
    meta: &Qwen38RuntimeMeta,
    runtime: &Arc<CudaRuntime>,
    stream: &CudaStream,
    has_humming_int8: bool,
) -> Option<Q38HydratedWeights> {
    let hydrator = match ModelPackHydrator::try_open_for_spec(spec, key, rank) {
        Ok(Some(h)) => h,
        Ok(None) => return None,
        Err(err) => {
            tracing::warn!(rank, error = %err, "failed to probe Qwen3.8 .sm75pack; falling back to safetensors");
            return None;
        }
    };

    let meta_bytes = match hydrator.read_tensor_to_vec("q38.pack.meta.json") {
        Ok(b) => b,
        Err(err) => {
            tracing::warn!(rank, error = %err, "Qwen3.8 .sm75pack missing q38.pack.meta.json; rebuilding");
            return None;
        }
    };
    let pack_meta: Q38PackMeta = match serde_json::from_slice(&meta_bytes) {
        Ok(m) => m,
        Err(err) => {
            tracing::warn!(rank, error = %err, "Qwen3.8 .sm75pack corrupt q38.pack.meta.json; rebuilding");
            return None;
        }
    };
    if pack_meta.num_layers != meta.num_layers {
        return None;
    }

    let mut pinned_ring = match PinnedRing::double_buffered(runtime, 16 * 1024 * 1024) {
        Ok(r) => r,
        Err(err) => {
            tracing::warn!(rank, error = %err, "failed to allocate PinnedRing for .sm75pack; rebuilding");
            return None;
        }
    };
    let (mut tensors, stats, status) = match hydrator.stream_all_to_gpu(runtime, &mut pinned_ring, stream) {
        Ok(res) => res,
        Err(err) => {
            tracing::warn!(rank, error = %err, "failed to stream Qwen3.8 .sm75pack to GPU; falling back");
            return None;
        }
    };
    let _ = tensors.remove("q38.pack.meta.json");

    let build_res = (|| -> Result<Q38HydratedWeights> {
        let embed_tokens = q38_pack_take_buf(&mut tensors, "embed_tokens")?;
        let final_norm = q38_pack_take_buf(&mut tensors, "final_norm")?;
        let lm_head_tp =
            q38_pack_hydrate_linear(&hydrator, &mut tensors, runtime, "lm_head_tp", has_humming_int8)?;

        let mut layers = Vec::with_capacity(meta.num_layers);
        let mut gdn_idx_c = 0usize;
        let mut attn_idx_c = 0usize;
        for l in 0..meta.num_layers {
            let input_layernorm =
                q38_pack_take_buf(&mut tensors, &format!("l{l}.input_layernorm"))?;
            let post_attention_layernorm =
                q38_pack_take_buf(&mut tensors, &format!("l{l}.post_attention_layernorm"))?;
            let mixer = if meta.is_full_attn(l) {
                let attn_idx = attn_idx_c;
                attn_idx_c += 1;
                let fm = pack_meta.full_attn_meta.get(attn_idx).ok_or_else(|| {
                    Sm75Error::Loader(format!(".sm75pack missing full_attn_meta[{attn_idx}]"))
                })?;
                let qkv_proj = q38_pack_hydrate_linear(
                    &hydrator,
                    &mut tensors,
                    runtime,
                    &format!("l{l}.attn.qkv_proj"),
                    has_humming_int8,
                )?;
                let o_proj = q38_pack_hydrate_linear(
                    &hydrator,
                    &mut tensors,
                    runtime,
                    &format!("l{l}.attn.o_proj"),
                    has_humming_int8,
                )?;
                let q_norm = q38_pack_take_buf(&mut tensors, &format!("l{l}.attn.q_norm"))?;
                let k_norm = q38_pack_take_buf(&mut tensors, &format!("l{l}.attn.k_norm"))?;
                Q38MixerWeights::FullAttn {
                    attn_idx,
                    w: Q38FullAttnLayerWeights {
                        qkv_proj,
                        o_proj,
                        q_norm,
                        k_norm,
                        is_gated_q: fm.is_gated_q,
                        k_scale: fm.k_scale,
                        v_scale: fm.v_scale,
                    },
                }
            } else {
                let gdn_idx = gdn_idx_c;
                gdn_idx_c += 1;
                let in_proj_qkvz = q38_pack_hydrate_linear(
                    &hydrator,
                    &mut tensors,
                    runtime,
                    &format!("l{l}.gdn.in_proj_qkvz"),
                    has_humming_int8,
                )?;
                let in_proj_ab =
                    q38_pack_take_buf(&mut tensors, &format!("l{l}.gdn.in_proj_ab"))?;
                let conv1d = q38_pack_take_buf(&mut tensors, &format!("l{l}.gdn.conv1d"))?;
                let a_log = q38_pack_take_buf(&mut tensors, &format!("l{l}.gdn.a_log"))?;
                let dt_bias = q38_pack_take_buf(&mut tensors, &format!("l{l}.gdn.dt_bias"))?;
                let norm_w = q38_pack_take_buf(&mut tensors, &format!("l{l}.gdn.norm_w"))?;
                let out_proj = q38_pack_hydrate_linear(
                    &hydrator,
                    &mut tensors,
                    runtime,
                    &format!("l{l}.gdn.out_proj"),
                    has_humming_int8,
                )?;
                Q38MixerWeights::Gdn {
                    gdn_idx,
                    w: Q38GdnLayerWeights {
                        in_proj_qkvz,
                        in_proj_ab,
                        conv1d,
                        a_log,
                        dt_bias,
                        norm_w,
                        out_proj,
                    },
                }
            };
            let gate_up_proj = q38_pack_hydrate_linear(
                &hydrator,
                &mut tensors,
                runtime,
                &format!("l{l}.mlp.gate_up_proj"),
                has_humming_int8,
            )?;
            let down_proj = q38_pack_hydrate_linear(
                &hydrator,
                &mut tensors,
                runtime,
                &format!("l{l}.mlp.down_proj"),
                has_humming_int8,
            )?;
            layers.push(Q38LayerWeights {
                input_layernorm,
                mixer,
                post_attention_layernorm,
                mlp: Q38MlpWeights {
                    gate_up_proj,
                    down_proj,
                },
            });
        }

        let mut quant_summary = Int8QuantSummary::default();
        quant_summary.quantized_tensors = pack_meta.quantized_tensors;
        quant_summary.w8a16_tensors = pack_meta.w8a16_tensors;
        quant_summary.fp16_fallback_tensors = pack_meta.fp16_fallback_tensors;

        tracing::info!(
            rank,
            fp = %status.fingerprint_short,
            tensors = stats.tensors_loaded,
            mib = stats.bytes_transferred / (1024 * 1024),
            load_ms = format_args!("{:.1}", status.load_ms),
            "hydrated Qwen3.8-27B pre-repacked weights directly from .sm75pack (0 GPU repack syncs)"
        );
        Ok(Q38HydratedWeights {
            embed_tokens,
            final_norm,
            lm_head_tp,
            layers,
            gdn_count: gdn_idx_c,
            attn_count: attn_idx_c,
            any_gated_q: pack_meta.any_gated_q,
            any_plain_q: pack_meta.any_plain_q,
            quant_summary,
            status,
        })
    })();

    match build_res {
        Ok(h) => Some(h),
        Err(err) => {
            tracing::warn!(rank, error = %err, "incomplete Qwen3.8 .sm75pack hydration; falling back to safetensors");
            None
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn try_write_qwen38_pack(
    spec: &ModelPackSpec,
    key: &sm75_loader::ModelPackKey,
    rank: u32,
    embed_tokens: &DeviceBuffer,
    final_norm: &DeviceBuffer,
    lm_head_tp: &Qwen38LinearWeight,
    layers: &[Q38LayerWeights],
    gdn_count: usize,
    attn_count: usize,
    any_gated_q: bool,
    any_plain_q: bool,
    quant_summary: &Int8QuantSummary,
) -> u64 {
    let est_bytes: u64 = (embed_tokens.len() + final_norm.len()) as u64
        + lm_head_tp.vram_bytes()
        + layers
            .iter()
            .map(|l| {
                let mb = match &l.mixer {
                    Q38MixerWeights::Gdn { w, .. } => {
                        w.in_proj_qkvz.vram_bytes()
                            + w.out_proj.vram_bytes()
                            + (w.in_proj_ab.len()
                                + w.conv1d.len()
                                + w.a_log.len()
                                + w.dt_bias.len()
                                + w.norm_w.len()) as u64
                    }
                    Q38MixerWeights::FullAttn { w, .. } => {
                        w.qkv_proj.vram_bytes()
                            + w.o_proj.vram_bytes()
                            + (w.q_norm.len() + w.k_norm.len()) as u64
                    }
                };
                (l.input_layernorm.len() + l.post_attention_layernorm.len()) as u64
                    + mb
                    + l.mlp.gate_up_proj.vram_bytes()
                    + l.mlp.down_proj.vram_bytes()
            })
            .sum::<u64>();

    if rank == 0 {
        if let Err(err) = check_disk_space_for_tp(&spec.cache_dir, est_bytes, spec.topology.tp) {
            tracing::warn!(rank, error = %err, "skipping Qwen3.8 .sm75pack write (TP-scaled disk preflight)");
            return 0;
        }
    }
    let preflight_bytes = if rank == 0 {
        scaled_pack_required_bytes(est_bytes, spec.topology.tp)
    } else {
        est_bytes
    };
    let mut builder = match ModelPackBuilder::try_begin_for_spec(spec, key, rank, preflight_bytes) {
        Ok(Some(b)) => b,
        Ok(None) => return 0,
        Err(err) => {
            tracing::warn!(rank, error = %err, "skipping Qwen3.8 .sm75pack write");
            return 0;
        }
    };

    let write_res = (|| -> Result<u64> {
        let mut full_attn_meta = Vec::with_capacity(attn_count);
        for layer in layers {
            if let Q38MixerWeights::FullAttn { w, .. } = &layer.mixer {
                full_attn_meta.push(Q38FullAttnPackMeta {
                    is_gated_q: w.is_gated_q,
                    k_scale: w.k_scale,
                    v_scale: w.v_scale,
                });
            }
        }
        let pack_meta = Q38PackMeta {
            num_layers: layers.len(),
            gdn_count,
            attn_count,
            any_gated_q,
            any_plain_q,
            full_attn_meta,
            quantized_tensors: quant_summary.quantized_tensors,
            w8a16_tensors: quant_summary.w8a16_tensors,
            fp16_fallback_tensors: quant_summary.fp16_fallback_tensors,
        };
        let meta_json = serde_json::to_vec(&pack_meta)
            .map_err(|e| Sm75Error::Loader(format!("serialize q38.pack.meta.json failed: {e}")))?;
        builder.write_raw_tensor(&PackTensorInput {
            name: "q38.pack.meta.json".to_string(),
            dtype: SafeDType::U8,
            shape: vec![meta_json.len()],
            precision: LayerPrecision::Fp32,
            repacked_for_sm75: false,
            bs_is_humming_layout: false,
            scale2: None,
            sqnr_fallback_flags: 0,
            failed_experts: Vec::new(),
            quant_kind: "q38_meta_json".to_string(),
            data: &meta_json,
        })?;

        let mut scratch_a = Vec::new();
        let mut scratch_b = Vec::new();
        q38_pack_write_buf_f16(&mut builder, "embed_tokens", embed_tokens, &mut scratch_a)?;
        q38_pack_write_buf_f16(&mut builder, "final_norm", final_norm, &mut scratch_a)?;
        q38_pack_write_linear(&mut builder, "lm_head_tp", lm_head_tp, &mut scratch_a, &mut scratch_b)?;

        for (l, layer) in layers.iter().enumerate() {
            q38_pack_write_buf_f16(
                &mut builder,
                &format!("l{l}.input_layernorm"),
                &layer.input_layernorm,
                &mut scratch_a,
            )?;
            q38_pack_write_buf_f16(
                &mut builder,
                &format!("l{l}.post_attention_layernorm"),
                &layer.post_attention_layernorm,
                &mut scratch_a,
            )?;
            match &layer.mixer {
                Q38MixerWeights::FullAttn { w, .. } => {
                    q38_pack_write_linear(
                        &mut builder,
                        &format!("l{l}.attn.qkv_proj"),
                        &w.qkv_proj,
                        &mut scratch_a,
                        &mut scratch_b,
                    )?;
                    q38_pack_write_linear(
                        &mut builder,
                        &format!("l{l}.attn.o_proj"),
                        &w.o_proj,
                        &mut scratch_a,
                        &mut scratch_b,
                    )?;
                    q38_pack_write_buf_f16(
                        &mut builder,
                        &format!("l{l}.attn.q_norm"),
                        &w.q_norm,
                        &mut scratch_a,
                    )?;
                    q38_pack_write_buf_f16(
                        &mut builder,
                        &format!("l{l}.attn.k_norm"),
                        &w.k_norm,
                        &mut scratch_a,
                    )?;
                }
                Q38MixerWeights::Gdn { w, .. } => {
                    q38_pack_write_linear(
                        &mut builder,
                        &format!("l{l}.gdn.in_proj_qkvz"),
                        &w.in_proj_qkvz,
                        &mut scratch_a,
                        &mut scratch_b,
                    )?;
                    q38_pack_write_buf_f16(
                        &mut builder,
                        &format!("l{l}.gdn.in_proj_ab"),
                        &w.in_proj_ab,
                        &mut scratch_a,
                    )?;
                    q38_pack_write_buf_f16(
                        &mut builder,
                        &format!("l{l}.gdn.conv1d"),
                        &w.conv1d,
                        &mut scratch_a,
                    )?;
                    q38_pack_write_buf_f32(
                        &mut builder,
                        &format!("l{l}.gdn.a_log"),
                        &w.a_log,
                        &mut scratch_a,
                    )?;
                    q38_pack_write_buf_f32(
                        &mut builder,
                        &format!("l{l}.gdn.dt_bias"),
                        &w.dt_bias,
                        &mut scratch_a,
                    )?;
                    q38_pack_write_buf_f16(
                        &mut builder,
                        &format!("l{l}.gdn.norm_w"),
                        &w.norm_w,
                        &mut scratch_a,
                    )?;
                    q38_pack_write_linear(
                        &mut builder,
                        &format!("l{l}.gdn.out_proj"),
                        &w.out_proj,
                        &mut scratch_a,
                        &mut scratch_b,
                    )?;
                }
            }
            q38_pack_write_linear(
                &mut builder,
                &format!("l{l}.mlp.gate_up_proj"),
                &layer.mlp.gate_up_proj,
                &mut scratch_a,
                &mut scratch_b,
            )?;
            q38_pack_write_linear(
                &mut builder,
                &format!("l{l}.mlp.down_proj"),
                &layer.mlp.down_proj,
                &mut scratch_a,
                &mut scratch_b,
            )?;
        }

        let info = builder.commit()?;
        tracing::info!(
            rank,
            path = %info.path.display(),
            entries = info.entries_written,
            mib = info.payload_bytes / (1024 * 1024),
            "persisted Qwen3.8-27B pre-repacked rank .sm75pack cache"
        );
        Ok(info.payload_bytes)
    })();

    match write_res {
        Ok(bytes) => bytes,
        Err(err) => {
            tracing::warn!(rank, error = %err, "best-effort Qwen3.8 .sm75pack write failed");
            0
        }
    }
}

impl Qwen38FullGpuRunner {
    /// Frozen Contract `C-R2.2`: Load real `Qwen3.8-27B-FP8` or `Qwen3.8-27B-NVFP4` weights
    /// onto one TP rank, auto-sizing the unlocked KV cache pool and attaching optional
    /// `DSpark-7` / `MTP3/4` speculative drafters and multi-image ViT (up to 128 images, `out_hidden_size = 5120`).
    pub fn load_from_checkpoint(ctx: ModelExecutionContext) -> Result<Self> {
        let t0 = Instant::now();
        let config = ctx.config.clone();
        let geom = ModelGeometry::qwen38_27b();
        let rank = ctx.rank as usize;
        let device_id = ctx.device_id;
        let tp = config.topology.tp.max(1) as usize;

        let runtime = Arc::clone(&ctx.runtime);
        runtime.set_device(device_id)?;
        let aot = ctx
            .aot
            .clone()
            .ok_or_else(|| Sm75Error::Internal("Qwen38FullGpuRunner requires Sm75AotLibrary".into()))?;
        aot.sm75_aot_verify_device(device_id)?;
        // G03: Snapshot decoupled intra-PIX DCP readiness BEFORE moving fields out of `ctx`.
        let dcp_peers_ok = ctx.dcp_peers_ready();
        let stream = ctx.stream;
        let cublas = runtime.create_cublas()?;
        cublas.set_stream(&stream)?;
        let tp_sync = ctx.tp_sync.clone().unwrap_or_else(|| TpSyncState::new(tp));
        let num_sms = runtime
            .device_info(device_id)
            .map(|d| d.multi_processor_count.max(1) as u32)
            .unwrap_or(56);
        let has_humming_int8 =
            aot.has_humming_int8_gemm() && aot.humming_int8_registered_kernel_count() > 0;
        let decode_w8a8 = env_int8_decode_w8a8();
        let dense_quant = config.dense_quant;
        let int8_sqnr_min_db = config.int8_sqnr_min_db;
        let mut quant_summary = Int8QuantSummary::default();

        let inspector = RealCheckpointInspector::open(&config.model_path)?;
        let det = inspector.detect_model_arch();
        let cfg_str = inspector.read_config_json()?;
        let meta = Qwen38RuntimeMeta::from_config_json(cfg_str.as_deref());
        let (_recipe, fp8_block_size) = inspector
            .load_recipe()
            .unwrap_or_else(|_| (ModeloptMixedRecipe::default_for_checkpoint(det.kind), (128, 128)));
        let lp = det.lm_prefix.clone();
        let vision_prefix = if det.has_vision_encoder {
            det.visual_prefix.clone()
        } else {
            None
        };

        let embed_name = format!("{lp}embed_tokens.weight");
        let embed_meta = inspector
            .tensor_meta(&embed_name)
            .ok_or_else(|| Sm75Error::Loader(format!("missing tensor '{embed_name}'")))?;
        let vocab_size = embed_meta.shape[0];
        let req_dcp = config.topology.dcp.max(1) as usize;
        // G03: Allow `dcp > 1` whenever decoupled intra-PIX DCP peers are ready (`dcp_peers_ok`),
        // including 8-GPU Dual-RC `[0..4]|[4..8]` where global TP P2P is absent.
        let dcp = if req_dcp > 1 {
            if !matches!(req_dcp, 2 | 4) || tp < req_dcp || (tp % req_dcp) != 0 {
                return Err(Sm75Error::InvalidConfig(format!(
                    "Qwen38FullGpuRunner requires DCP in {{1,2,4}} dividing TP={tp}, got DCP={req_dcp}"
                )));
            }
            if !dcp_peers_ok {
                return Err(Sm75Error::InvalidConfig(format!(
                    "Qwen38FullGpuRunner requires initialized Direct UVA intra-PIX DCP peers for DCP={req_dcp} (rank={rank}, tp={tp}); refusing silent downgrade to dcp=1 out of sync with EngineIsland page_size*dcp"
                )));
            }
            req_dcp
        } else {
            1
        };
        let shard = compute_qwen38_tp_shard_layout(rank, tp, dcp, vocab_size)?;

        let checkpoint_kind = match det.kind {
            CheckpointKind::Qwen38Nvfp4 | CheckpointKind::Qwen38Fp8 => det.kind,
            CheckpointKind::MuseGlimmerNvfp4 => {
                return Err(Sm75Error::InvalidConfig(
                    "Qwen38FullGpuRunner cannot load MuseGlimmerNvfp4 checkpoint; use MuseGlimmerGpuRunner".to_string(),
                ));
            }
            _ => {
                if has_nvfp4_weight(&inspector, &format!("{lp}layers.0.mlp.gate_proj.weight")) {
                    CheckpointKind::Qwen38Nvfp4
                } else {
                    CheckpointKind::Qwen38Fp8
                }
            }
        };

        let (free_before_weights, total_vram) = runtime.mem_get_info(device_id)?;
        tracing::info!(
            rank,
            device_id,
            tp,
            dcp,
            dcp_rank = shard.dcp_rank,
            checkpoint_kind = checkpoint_kind.as_str(),
            layers = meta.num_layers,
            hidden = meta.hidden_size,
            inter_local = shard.inter_local,
            q_local = shard.q_local,
            kv_local = shard.kv_local,
            gdn_q_local = shard.gdn_q_local,
            gdn_v_local = shard.gdn_v_local,
            vocab_local = shard.vocab_local,
            has_humming_int8,
            dense_quant = dense_quant.as_str(),
            lm_head_quant = config.lm_head_quant.as_str(),
            has_vision_encoder = vision_prefix.is_some(),
            free_mib = free_before_weights / (1024 * 1024),
            total_mib = total_vram / (1024 * 1024),
            model_path = %config.model_path,
            "loading 64-layer Qwen3.8-27B real weights"
        );

        // Try warm `.sm75pack` hydration first to skip all 129 serial GPU repack syncs and
        // Safetensors FP8/BF16 decoding; fall back transparently to cold Safetensors on miss.
        let pack_spec = ModelPackSpec::from_config(
            &config,
            aot.abi_version().max(0) as u32,
            has_humming_int8,
            decode_w8a8,
        );
        let pack_key_opt = compute_model_pack_key(&pack_spec).ok();
        let hydrated_opt = pack_key_opt.as_ref().and_then(|pk| {
            try_hydrate_qwen38_from_pack(
                &pack_spec,
                pk,
                rank as u32,
                &meta,
                &runtime,
                &stream,
                has_humming_int8,
            )
        });

        let (
            embed_tokens,
            final_norm,
            lm_head_tp,
            layers,
            gdn_count,
            attn_count,
            any_gated_q,
            any_plain_q,
            pack_cache_status,
        ) = if let Some(h) = hydrated_opt {
            quant_summary = h.quant_summary;
            inspector.advise_dontneed_loaded_shards();
            drop(inspector);
            (
                h.embed_tokens,
                h.final_norm,
                h.lm_head_tp,
                h.layers,
                h.gdn_count,
                h.attn_count,
                h.any_gated_q,
                h.any_plain_q,
                h.status,
            )
        } else {
            // 1. Vocab-parallel `embed_tokens` (permanently FP16, never quantized) & `final_norm`
            //    (pre-offset `+1.0` in FP32 -> FP16 so P2P fused RMSNorm matches exact `(1 + w)`).
            let (embed_f16, _, _) = decode_rows_f16(
                &inspector,
                &embed_name,
                &[(shard.vocab_offset, shard.vocab_end)],
            )?;
            let embed_tokens = upload_f16(&runtime, &embed_f16)?;
            let (final_norm, _) =
                load_full_f16_plus_one(&inspector, &runtime, &format!("{lp}norm.weight"))?;

            // 2. Vocab-parallel `lm_head`: NVFP4 on `Qwen3.8-27B-NVFP4` if present, else W8A16 default!
            let lm_head_name = inspector
                .resolve_first_present(&["lm_head.weight", &format!("{lp}lm_head.weight")])
                .unwrap_or_else(|| embed_name.clone());
            let lm_head_tp = if has_nvfp4_weight(&inspector, &lm_head_name) {
                load_nvfp4_row_sharded_linear(
                    &inspector,
                    &runtime,
                    &aot,
                    &stream,
                    &lm_head_name,
                    shard.vocab_offset,
                    shard.vocab_end,
                )?
            } else {
                let (lm_host, lm_n, lm_k) = decode_rows_host(
                    &inspector,
                    &lm_head_name,
                    &[(shard.vocab_offset, shard.vocab_end)],
                )?;
                let w = quantize_and_upload_lm_head_weight(
                    &runtime,
                    &lm_head_name,
                    lm_host,
                    lm_n,
                    lm_k,
                    config.lm_head_quant,
                    int8_sqnr_min_db,
                    has_humming_int8,
                    rank as u32,
                    &mut quant_summary,
                )?;
                Qwen38LinearWeight::Dense(w)
            };

            // 3. Load all 64 transformer layers (48 GDN + 16 FullAttn, 64 Dense SwiGLU MLPs).
            let mut layers = Vec::with_capacity(meta.num_layers);
            let mut gdn_count = 0usize;
            let mut attn_count = 0usize;
            let mut any_gated_q = false;
            let mut any_plain_q = false;

            for l in 0..meta.num_layers {
                let lprefix = format!("{lp}layers.{l}.");
                let (input_layernorm, _) = load_full_f16_plus_one(
                    &inspector,
                    &runtime,
                    &format!("{lprefix}input_layernorm.weight"),
                )?;
                let (post_attention_layernorm, _) = load_full_f16_plus_one(
                    &inspector,
                    &runtime,
                    &format!("{lprefix}post_attention_layernorm.weight"),
                )?;

                let mixer = if meta.is_full_attn(l) {
                    let attn_idx = attn_count;
                    attn_count += 1;
                    let w = load_q38_full_attn_layer(
                        &inspector,
                        &runtime,
                        &format!("{lprefix}self_attn."),
                        rank,
                        shard.kv_rank,
                        &meta,
                        shard.q_local,
                        shard.kv_local,
                        fp8_block_size,
                        dense_quant,
                        int8_sqnr_min_db,
                        has_humming_int8,
                        &mut quant_summary,
                    )?;
                    if w.is_gated_q {
                        any_gated_q = true;
                    } else {
                        any_plain_q = true;
                    }
                    Q38MixerWeights::FullAttn { attn_idx, w }
                } else {
                    let gdn_idx = gdn_count;
                    gdn_count += 1;
                    let w = load_q38_gdn_layer(
                        &inspector,
                        &runtime,
                        &format!("{lprefix}linear_attn."),
                        rank,
                        tp,
                        &meta,
                        shard.gdn_q_local,
                        shard.gdn_v_local,
                        fp8_block_size,
                        dense_quant,
                        int8_sqnr_min_db,
                        has_humming_int8,
                        &mut quant_summary,
                    )?;
                    Q38MixerWeights::Gdn { gdn_idx, w }
                };

                let mlp = load_q38_mlp_layer(
                    &inspector,
                    &runtime,
                    &aot,
                    &stream,
                    &format!("{lprefix}mlp."),
                    shard.inter_start,
                    shard.inter_start + shard.inter_local,
                    meta.intermediate_size,
                    fp8_block_size,
                    dense_quant,
                    int8_sqnr_min_db,
                    has_humming_int8,
                    rank as u32,
                    &mut quant_summary,
                )?;

                layers.push(Q38LayerWeights {
                    input_layernorm,
                    mixer,
                    post_attention_layernorm,
                    mlp,
                });
            }

            stream.synchronize()?;
            inspector.advise_dontneed_loaded_shards();
            drop(inspector);

            let pack_bytes = if let Some(ref pk) = pack_key_opt {
                try_write_qwen38_pack(
                    &pack_spec,
                    pk,
                    rank as u32,
                    &embed_tokens,
                    &final_norm,
                    &lm_head_tp,
                    &layers,
                    gdn_count,
                    attn_count,
                    any_gated_q,
                    any_plain_q,
                    &quant_summary,
                )
            } else {
                0
            };
            let fp_short = pack_key_opt
                .as_ref()
                .map(|pk| pk.short_hex().to_string())
                .unwrap_or_else(|| "none".to_string());
            let miss_status =
                pack_cache_miss_status(&fp_short, t0.elapsed().as_secs_f64() * 1000.0, pack_bytes);
            (
                embed_tokens,
                final_norm,
                lm_head_tp,
                layers,
                gdn_count,
                attn_count,
                any_gated_q,
                any_plain_q,
                miss_status,
            )
        };

        let fp8_lut = upload_f16(&runtime, &build_fp8_e4m3_to_f16_lut())?;
        let mut humming_locks = runtime.alloc_device(65_536 * std::mem::size_of::<i32>())?;
        humming_locks.zero_async(&stream)?;
        // Constant +16.0 FP16 (`0x4C00`, `sigmoid(+16) == 1.0`) for optional ungated NVFP4 WMMA.
        let unit_gate_elems = Q38_TILED_Q_CHUNK * (shard.q_local * dcp) * meta.head_dim;
        let unit_gate_buf = upload_f16(&runtime, &vec![0x4C00u16; unit_gate_elems.max(256)])?;
        stream.synchronize()?;

        // 4. G08: Size `max_seq_slots` safely for speculative widened GDN SSM rings (prevents
        //    TP=2 DSpark-7 OOM!), then load optional `DSpark-7` / `MTP3/4` GPU speculative drafter.
        let (free_before_spec, _) = runtime.mem_get_info(device_id)?;
        let req_seq_slots = (config.max_num_seqs as usize).clamp(1, 64);
        let est_spec_slots = 1 + (config.spec_mode.num_draft_tokens() as usize);
        let max_seq_slots = if est_spec_slots > 1 {
            let per_seq_rec_bytes = gdn_count
                * (est_spec_slots * shard.gdn_v_local * 128 * 128 * 4
                    + (3 + est_spec_slots - 1) * shard.gdn_conv_ch * 2);
            let est_spec_drafter_bytes = (256 * 1024 * 1024usize)
                .saturating_add((2048 * 1024 * 1024usize) / tp.max(1));
            let rec_cap_bytes = free_before_spec.saturating_sub(est_spec_drafter_bytes) * 35 / 100;
            let fit = if per_seq_rec_bytes > 0 {
                (rec_cap_bytes / per_seq_rec_bytes).max(1)
            } else {
                req_seq_slots
            };
            req_seq_slots.min(fit)
        } else {
            req_seq_slots
        };
        let mut spec_drafter = Qwen38SpecDrafterGpu::load_for_config(
            &config,
            rank as u32,
            tp as u32,
            device_id,
            &runtime,
            has_humming_int8,
            num_sms,
            max_seq_slots,
        )?;
        let shared_lm = lm_head_tp.to_shared_lm_head(humming_locks.as_ptr() as usize, num_sms);
        spec_drafter.set_shared_lm_head(shared_lm);
        let max_spec_slots = 1 + spec_drafter.num_spec_tokens();
        let gdn_conv_state_len = 3 + max_spec_slots.saturating_sub(1);

        // 5. StaticArena + INT8 activation scratch + fused split tables BEFORE unlocked KV sizing.
        drop(ctx.arena);
        let max_bt = (config.max_num_batched_tokens as usize).max(128);
        let max_k = meta.hidden_size.max(shard.inter_local);
        let int8_act_scratch = Q38Int8ActScratch::allocate(&runtime, max_bt, max_k)?;
        let needed_arena = (max_bt * (3 * shard.inter_local + meta.hidden_size * 6) * 2
            + 128 * 1024 * 1024)
            .clamp(256 * 1024 * 1024, 768 * 1024 * 1024);
        let arena = StaticArena::new(&runtime, needed_arena)?;

        // Direct UVA DCP2/4 workspace (`~18 MiB/card` on TP4+DCP2 / TP8+DCP4) allocated BEFORE KV sizing.
        let dcp_ws = if dcp > 1 {
            let mut ws = DcpDirectWorkspace::allocate(
                &runtime,
                dcp,
                shard.dcp_rank,
                DCP_DIRECT_MAX_TOKENS,
                shard.q_local,
                meta.head_dim,
            )?;
            ws.exchange_peers(rank as u32, &tp_sync)?;
            Some(ws)
        } else {
            None
        };

        let gdn_v_span = shard.gdn_v_local * meta.gdn_head_dim;
        let gdn_qkvz_split_tbl =
            FusedSplit2Table::allocate(&runtime, max_bt, shard.gdn_conv_ch, gdn_v_span)?;
        let kv_span = shard.kv_local * meta.head_dim;
        let attn_qkv_split_tbl_gated = if any_gated_q {
            Some(FusedSplit3Table::allocate(
                &runtime,
                max_bt,
                2 * shard.q_local * meta.head_dim,
                kv_span,
                kv_span,
            )?)
        } else {
            None
        };
        let attn_qkv_split_tbl_plain = if any_plain_q {
            Some(FusedSplit3Table::allocate(
                &runtime,
                max_bt,
                shard.q_local * meta.head_dim,
                kv_span,
                kv_span,
            )?)
        } else {
            None
        };

        // 6. Allocate GDN recurrent pools (`48` layers, widened for rollback-free spec decode).
        let mut gdn_pools = Vec::with_capacity(gdn_count);
        let mut gdn_pool_bytes = 0u64;
        for _ in 0..gdn_count {
            let mut conv_state =
                runtime.alloc_device(max_seq_slots * gdn_conv_state_len * shard.gdn_conv_ch * 2)?;
            let mut ssm_state = runtime
                .alloc_device(max_seq_slots * max_spec_slots * shard.gdn_v_local * 128 * 128 * 4)?;
            conv_state.zero_async(&stream)?;
            ssm_state.zero_async(&stream)?;
            gdn_pool_bytes += (conv_state.len() + ssm_state.len()) as u64;
            gdn_pools.push(Q38GdnPool {
                conv_state,
                ssm_state,
            });
        }
        stream.synchronize()?;

        // Pre-allocate persistent eager speculative aux hidden buffers BEFORE `mem_get_info`
        // KV sizing so long prefills (4K/8K/16K+) perform ZERO dynamic `cudaMalloc` calls after
        // the KV cache claims GPU memory.
        let eager_dspark_aux = if spec_drafter.needs_dspark_aux() {
            Some(runtime.alloc_device(max_bt * 5 * meta.hidden_size * 2)?)
        } else {
            None
        };
        let eager_mtp_hidden = if spec_drafter.needs_mtp_hidden() {
            Some(runtime.alloc_device(max_bt * meta.hidden_size * 2)?)
        } else {
            None
        };
        let eager_aux_cap_tokens = max_bt;

        // 7. Reserve bounded Pool3 GDN checkpoint VRAM BEFORE sizing the unlocked KV pool
        //    (prevents runtime OOM under full KV load!).
        let max_pool3_slots = resolve_pool3_max_slots(DEFAULT_QWEN38_POOL3_MAX_SLOTS);
        let pool3_reserved_bytes = Q38Pool3CheckpointBank::bytes_for_slots(
            gdn_pools.len(),
            shard.gdn_v_local,
            shard.gdn_conv_ch,
            max_pool3_slots,
        );
        let (free_for_kv, _) = runtime.mem_get_info(device_id)?;
        let kv_dtype = config.kv_dtype;
        let kv_row_bytes: usize = match kv_dtype {
            KvCacheDType::Fp16 => meta.head_dim * 2,
            KvCacheDType::Fp8 => meta.head_dim,
            KvCacheDType::Nvfp4 => 144,
        };
        let bytes_per_block_all_layers =
            attn_count.max(1) * 2 * QWEN38_PAGE_SIZE * shard.kv_local * kv_row_bytes;
        let reserve_vram = ((total_vram as f64) * (1.0 - config.gpu_memory_utilization as f64))
            .max(192.0 * 1024.0 * 1024.0) as usize;
        // G06: Reserve 960 MiB on rank 0 BEFORE KV pool sizing when Vision ViT is enabled!
        let vision_reserved_bytes = if config.vision_enabled && rank == 0 && vision_prefix.is_some() {
            960 * 1024 * 1024usize
        } else {
            0usize
        };
        let kv_budget = free_for_kv
            .saturating_sub(reserve_vram)
            .saturating_sub(pool3_reserved_bytes)
            .saturating_sub(vision_reserved_bytes);
        let max_fit_blocks = (kv_budget / bytes_per_block_all_layers.max(1)).max(16);
        let num_kv_blocks = max_fit_blocks;

        let mut kv_pools = Vec::with_capacity(attn_count);
        let mut kv_vram_bytes = gdn_pool_bytes;
        let one_kv_block_bytes = QWEN38_PAGE_SIZE * shard.kv_local * kv_row_bytes;
        let one_layer_kv_bytes = num_kv_blocks * one_kv_block_bytes;
        for _ in 0..attn_count {
            let k_cache = runtime.alloc_device(one_layer_kv_bytes)?;
            let v_cache = runtime.alloc_device(one_layer_kv_bytes)?;
            // G08: Zero KV block 0 so startup decode CUDA Graph pre-capture reads finite zeros (no NaN!).
            unsafe {
                runtime.memset_zero_async(k_cache.raw_mut_ptr(), one_kv_block_bytes, &stream)?;
                runtime.memset_zero_async(v_cache.raw_mut_ptr(), one_kv_block_bytes, &stream)?;
            }
            kv_vram_bytes += (k_cache.len() + v_cache.len()) as u64;
            kv_pools.push(Q38KvPool { k_cache, v_cache });
        }
        stream.synchronize()?;

        let max_graph_blocks_per_seq = QWEN38_MAX_POS
            .div_ceil(QWEN38_PAGE_SIZE * dcp)
            .min(num_kv_blocks);
        let graph_io = Q38DecodeGraphIO::allocate(
            &runtime,
            &stream,
            meta.hidden_size,
            max_seq_slots,
            max_graph_blocks_per_seq,
            spec_drafter.needs_dspark_aux(),
            spec_drafter.needs_mtp_hidden(),
        )?;
        let eager_pins = Q38EagerPinned::new(&runtime)?;

        let weights_vram_bytes = (free_before_weights.saturating_sub(free_for_kv) as u64)
            .max(spec_drafter.weights_vram_bytes());

        let pool3_bank = Q38Pool3CheckpointBank::new(
            gdn_pools.len(),
            shard.gdn_v_local,
            shard.gdn_conv_ch,
            max_pool3_slots,
        );
        let eager_vision = std::env::var("SM75_EAGER_LOAD_VISION")
            .ok()
            .as_deref()
            == Some("1");
        // G06: Gate eager Vision load strictly on `config.vision_enabled && rank == 0` with `device_id`.
        let vision_encoder = if eager_vision
            && config.vision_enabled
            && rank == 0
            && vision_prefix.is_some()
            && config.max_images_per_prompt > 0
        {
            let v_insp = RealCheckpointInspector::open(&config.model_path)?;
            load_qwen_vision_transformer(
                &v_insp,
                &runtime,
                &aot,
                device_id,
                vision_prefix.as_deref(),
                meta.hidden_size,
                config.max_images_per_prompt.clamp(1, MAX_VISION_IMAGES),
            )?
        } else {
            None
        };

        let (free_final, _) = runtime.mem_get_info(device_id)?;
        tracing::info!(
            rank,
            device_id,
            elapsed_s = format_args!("{:.2}", t0.elapsed().as_secs_f64()),
            checkpoint_kind = checkpoint_kind.as_str(),
            weights_mib = weights_vram_bytes / (1024 * 1024),
            kv_mib = kv_vram_bytes / (1024 * 1024),
            kv_blocks = num_kv_blocks,
            kv_tokens = num_kv_blocks * QWEN38_PAGE_SIZE * dcp,
            dcp,
            spec_active = spec_drafter.is_active(),
            spec_k = spec_drafter.num_spec_tokens(),
            free_vram_mib = free_final / (1024 * 1024),
            "Qwen38FullGpuRunner ready on GPU"
        );

        let prefill_profile = if config.profile_layers && rank == 0 {
            Some(Q38PrefillProfile::new(&runtime, meta.num_layers)?)
        } else {
            None
        };
        Ok(Self {
            prefill_profile,
            config,
            geom,
            meta,
            checkpoint_kind,
            rank,
            device_id,
            tp,
            dcp,
            dcp_rank: shard.dcp_rank,
            gdn_q_heads: shard.gdn_q_local,
            gdn_v_heads: shard.gdn_v_local,
            gdn_conv_ch: shard.gdn_conv_ch,
            attn_q_heads: shard.q_local,
            attn_kv_heads: shard.kv_local,
            inter_local: shard.inter_local,
            vocab_size,
            vocab_offset: shard.vocab_offset,
            vocab_end: shard.vocab_end,
            vocab_local: shard.vocab_local,
            num_sms,
            decode_w8a8,
            peer_copy: ctx
                .peer_kv
                .map(|tier| crate::peer_kv::RankCopy::new(tier, &runtime, device_id))
                .transpose()?,
            runtime,
            aot,
            stream,
            cublas: Arc::new(Mutex::new(cublas)),
            arena,
            nccl_comm: ctx.nccl_comm,
            p2p_buffers: ctx.p2p_buffers,
            dcp_ws,
            tp_sync,
            embed_tokens,
            final_norm,
            lm_head_tp,
            layers,
            fp8_lut,
            humming_locks,
            unit_gate_buf,
            int8_act_scratch,
            gdn_qkvz_split_tbl,
            attn_qkv_split_tbl_gated,
            attn_qkv_split_tbl_plain,
            quant_summary,
            spec_drafter,
            max_seq_slots,
            max_spec_slots,
            gdn_conv_state_len,
            num_kv_blocks: num_kv_blocks as u64,
            kv_dtype,
            gdn_pools,
            kv_pools,
            pool3_bank,
            vision_prefix,
            vision_encoder: Mutex::new(vision_encoder),
            mrope_cos_sin_cache: None,
            mrope_cache_max_pos: 0,
            graph_io,
            eager_pins,
            eager_dspark_aux,
            eager_mtp_hidden,
            eager_aux_cap_tokens,
            slot_owner: vec![None; max_seq_slots],
            slot_uploaded_bt_len: vec![0; max_seq_slots],
            seq_seen_tokens: (0..max_seq_slots).map(|_| HashSet::new()).collect(),
            grammar_mask_hook: None,
            pack_cache_status,
            weights_vram_bytes,
            kv_vram_bytes,
        })
    }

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

    /// Save live GDN SSM + Conv recurrent state from `live_slot` into Pool3 GPU `ckpt_slot`.
    pub fn save_pool3_checkpoint_with_hash(
        &mut self,
        live_slot: usize,
        ckpt_slot: usize,
        token_offset: i32,
        block_hash: Option<u64>,
    ) -> Result<()> {
        self.runtime.set_device(self.device_id)?;
        let slot = live_slot % self.max_seq_slots;
        self.pool3_bank
            .ensure_slot(&self.runtime, &self.stream, ckpt_slot)?;
        let ssm_b = self.pool3_bank.ssm_slot_bytes();
        let live_ssm_stride = self.max_spec_slots * ssm_b;
        let conv_b = self.pool3_bank.conv_slot_bytes();
        let live_conv_stride = self.gdn_conv_state_len * self.gdn_conv_ch * 2;
        unsafe {
            for (gdn_idx, pool) in self.gdn_pools.iter().enumerate() {
                let s_src =
                    (pool.ssm_state.as_ptr() as *const u8).add(slot * live_ssm_stride) as *const c_void;
                let s_dst = (self.pool3_bank.gdn_ssm[gdn_idx].raw_mut_ptr() as *mut u8)
                    .add(ckpt_slot * ssm_b) as *mut c_void;
                self.runtime
                    .memcpy_d2d_async(s_dst, s_src, ssm_b, &self.stream)?;
                let c_src =
                    (pool.conv_state.as_ptr() as *const u8).add(slot * live_conv_stride) as *const c_void;
                let c_dst = (self.pool3_bank.gdn_conv[gdn_idx].raw_mut_ptr() as *mut u8)
                    .add(ckpt_slot * conv_b) as *mut c_void;
                self.runtime
                    .memcpy_d2d_async(c_dst, c_src, conv_b, &self.stream)?;
            }
        }
        self.pool3_bank
            .mark_committed_with_hash(ckpt_slot, token_offset, block_hash);
        Ok(())
    }

    /// Save live GDN SSM + Conv recurrent state from `live_slot` into Pool3 GPU `ckpt_slot`.
    pub fn save_pool3_checkpoint(
        &mut self,
        live_slot: usize,
        ckpt_slot: usize,
        token_offset: i32,
    ) -> Result<()> {
        self.save_pool3_checkpoint_with_hash(live_slot, ckpt_slot, token_offset, None)
    }

    /// Restore a Pool3 GDN checkpoint (spilling from Host RAM -> GPU `ckpt_slot` via H2D when
    /// `from_host_payload` or GPU slot misses `block_hash`, then copying GPU `ckpt_slot` -> live
    /// `gdn_state_slot` when `gdn_state_slot >= 0`).
    pub fn restore_pool3_checkpoint_with_hash(
        &mut self,
        block_hash: Option<u64>,
        ckpt_slot: usize,
        gdn_state_slot: i32,
        from_host_payload: bool,
    ) -> Result<bool> {
        self.runtime.set_device(self.device_id)?;
        let req_hash = block_hash.filter(|&h| h != 0);
        let gpu_matches = match req_hash {
            Some(h) => self.pool3_bank.gpu_slot_matches_hash(ckpt_slot, h),
            None => self.pool3_bank.has_committed(ckpt_slot, -1),
        };
        let need_host = !gpu_matches || (from_host_payload && req_hash.is_none());
        if need_host {
            let ok = self.pool3_bank.restore_host_to_gpu_slot(
                &self.runtime,
                &self.stream,
                block_hash,
                ckpt_slot,
            )?;
            if !ok {
                return Ok(false);
            }
        }
        if let Some(h) = req_hash {
            if !self.pool3_bank.gpu_slot_matches_hash(ckpt_slot, h) {
                return Ok(false);
            }
        } else if !self.pool3_bank.has_committed(ckpt_slot, -1) {
            return Ok(false);
        }
        if gdn_state_slot < 0 {
            return Ok(true);
        }
        let slot = (gdn_state_slot as usize) % self.max_seq_slots;
        let ssm_b = self.pool3_bank.ssm_slot_bytes();
        let live_ssm_stride = self.max_spec_slots * ssm_b;
        let conv_b = self.pool3_bank.conv_slot_bytes();
        let live_conv_stride = self.gdn_conv_state_len * self.gdn_conv_ch * 2;
        unsafe {
            for (gdn_idx, pool) in self.gdn_pools.iter().enumerate() {
                let s_src = (self.pool3_bank.gdn_ssm[gdn_idx].as_ptr() as *const u8)
                    .add(ckpt_slot * ssm_b) as *const c_void;
                let s_dst = (pool.ssm_state.raw_mut_ptr() as *mut u8).add(slot * live_ssm_stride)
                    as *mut c_void;
                self.runtime
                    .memcpy_d2d_async(s_dst, s_src, ssm_b, &self.stream)?;
                let c_src = (self.pool3_bank.gdn_conv[gdn_idx].as_ptr() as *const u8)
                    .add(ckpt_slot * conv_b) as *const c_void;
                let c_dst = (pool.conv_state.raw_mut_ptr() as *mut u8).add(slot * live_conv_stride)
                    as *mut c_void;
                self.runtime
                    .memcpy_d2d_async(c_dst, c_src, conv_b, &self.stream)?;
            }
        }
        Ok(true)
    }

    /// Restore committed Pool3 GDN SSM + Conv checkpoint `ckpt_slot` into live `live_slot`.
    pub fn restore_pool3_checkpoint(
        &mut self,
        live_slot: usize,
        ckpt_slot: usize,
    ) -> Result<bool> {
        self.restore_pool3_checkpoint_with_hash(None, ckpt_slot, live_slot as i32, false)
    }

    /// Spill an occupied GPU Pool3 `ckpt_slot` to Host RAM via D2H before releasing `ckpt_slot`.
    pub fn evict_pool3_checkpoint_with_hash(
        &mut self,
        block_hash: Option<u64>,
        ckpt_slot: usize,
    ) -> Result<bool> {
        self.runtime.set_device(self.device_id)?;
        self.pool3_bank
            .spill_slot_to_host(&self.runtime, &self.stream, block_hash, ckpt_slot)
    }

    pub fn evict_pool3_checkpoint(&mut self, ckpt_slot: usize) {
        let _ = self.evict_pool3_checkpoint_with_hash(None, ckpt_slot);
    }

    pub fn execute_pool3_ops(&mut self, ops: &[Pool3CheckpointOp]) -> Result<usize> {
        let mut count = 0usize;
        for op in ops {
            match op {
                Pool3CheckpointOp::Save {
                    block_hash,
                    gdn_state_slot,
                    ckpt_slot,
                    token_offset,
                    ..
                } => {
                    if *gdn_state_slot >= 0 && *ckpt_slot >= 0 {
                        self.save_pool3_checkpoint_with_hash(
                            *gdn_state_slot as usize,
                            *ckpt_slot as usize,
                            *token_offset as i32,
                            Some(*block_hash),
                        )?;
                        count += 1;
                    }
                }
                Pool3CheckpointOp::Restore {
                    seq_id,
                    block_hash,
                    gdn_state_slot,
                    ckpt_slot,
                    from_host_payload,
                    token_offset,
                    ..
                } => {
                    if *ckpt_slot >= 0
                        && self.pool3_bank.restore_offset_matches(
                            *ckpt_slot as usize,
                            *block_hash,
                            *token_offset,
                            *from_host_payload,
                        )
                    {
                        if self.restore_pool3_checkpoint_with_hash(
                            Some(*block_hash),
                            *ckpt_slot as usize,
                            *gdn_state_slot,
                            *from_host_payload,
                        )? {
                            if *gdn_state_slot >= 0 {
                                let slot = (*gdn_state_slot as usize) % self.max_seq_slots;
                                self.clear_non_ckpt_slot_state(slot, *seq_id);
                            }
                            count += 1;
                        }
                    }
                }
                Pool3CheckpointOp::Evict {
                    block_hash,
                    ckpt_slot,
                } => {
                    if *ckpt_slot >= 0 {
                        if self.evict_pool3_checkpoint_with_hash(
                            Some(*block_hash),
                            *ckpt_slot as usize,
                        )? {
                            count += 1;
                        }
                    }
                }
            }
        }
        Ok(count)
    }

    pub fn kv_block_payload_bytes_per_rank(&self) -> usize {
        let kv_row_bytes: usize = match self.kv_dtype {
            KvCacheDType::Fp16 => self.meta.head_dim * 2,
            KvCacheDType::Fp8 => self.meta.head_dim,
            KvCacheDType::Nvfp4 => 144,
        };
        let one_kv_block = QWEN38_PAGE_SIZE * self.attn_kv_heads * kv_row_bytes;
        self.kv_pools.len() * 2 * one_kv_block
    }

    /// Execute real async pinned-DMA KV block transfers (`GpuToCpu` / `CpuToGpu`) across all 16
    /// full-attention KV pools and commit transferred bytes to `CpuKvOffloadStore`.
    pub fn execute_kv_block_transfers(
        &mut self,
        ops: &[KvBlockTransferOp],
        cpu_offload: Option<&CpuKvOffloadStore>,
    ) -> Result<usize> {
        if ops.is_empty() {
            return Ok(0);
        }
        self.runtime.set_device(self.device_id)?;
        let kv_row_bytes: usize = match self.kv_dtype {
            KvCacheDType::Fp16 => self.meta.head_dim * 2,
            KvCacheDType::Fp8 => self.meta.head_dim,
            KvCacheDType::Nvfp4 => 144,
        };
        let one_kv_block = QWEN38_PAGE_SIZE * self.attn_kv_heads * kv_row_bytes;
        let needed = self.kv_block_payload_bytes_per_rank();
        let mut completed = Vec::with_capacity(ops.len());

        for op in ops {
            if op.data_copied || op.gpu_block_id < 0 || op.host_ptr_addr == 0 {
                continue;
            }
            let bid = op.gpu_block_id as usize;
            if (bid as u64) >= self.num_kv_blocks {
                return Err(Sm75Error::InvalidConfig(format!(
                    "Qwen38 KvBlockTransferOp gpu_block_id={bid} >= num_kv_blocks={}",
                    self.num_kv_blocks
                )));
            }
            let rank_base = compute_rank_kv_dma_offset(self.rank, self.tp, needed, op.byte_len)?;
            let mut host_off = 0usize;
            unsafe {
                for pool in &self.kv_pools {
                    let k_dev = (pool.k_cache.as_ptr() as *const u8).add(bid * one_kv_block);
                    let v_dev = (pool.v_cache.as_ptr() as *const u8).add(bid * one_kv_block);
                    match op.direction {
                        KvTransferDirection::GpuToCpu => {
                            let h_k = std::slice::from_raw_parts_mut(
                                (op.host_ptr_addr + rank_base + host_off) as *mut u8,
                                one_kv_block,
                            );
                            self.runtime
                                .memcpy_d2h_async(h_k, k_dev as *const c_void, &self.stream)?;
                            host_off += one_kv_block;
                            let h_v = std::slice::from_raw_parts_mut(
                                (op.host_ptr_addr + rank_base + host_off) as *mut u8,
                                one_kv_block,
                            );
                            self.runtime
                                .memcpy_d2h_async(h_v, v_dev as *const c_void, &self.stream)?;
                            host_off += one_kv_block;
                        }
                        KvTransferDirection::CpuToGpu => {
                            let h_k = std::slice::from_raw_parts(
                                (op.host_ptr_addr + rank_base + host_off) as *const u8,
                                one_kv_block,
                            );
                            self.runtime
                                .memcpy_h2d_async(k_dev as *mut c_void, h_k, &self.stream)?;
                            host_off += one_kv_block;
                            let h_v = std::slice::from_raw_parts(
                                (op.host_ptr_addr + rank_base + host_off) as *const u8,
                                one_kv_block,
                            );
                            self.runtime
                                .memcpy_h2d_async(v_dev as *mut c_void, h_v, &self.stream)?;
                            host_off += one_kv_block;
                        }
                    }
                }
            }
            completed.push((op.direction, op.block_hash, host_off));
        }

        if !completed.is_empty() {
            self.stream.synchronize()?;
            if let Some(store) = cpu_offload {
                for &(dir, hash, copied) in &completed {
                    match dir {
                        KvTransferDirection::GpuToCpu => {
                            store.commit_saved_slot(hash, copied)?;
                        }
                        KvTransferDirection::CpuToGpu => {
                            let _ = store.commit_restored_slot(hash, copied)?;
                        }
                    }
                }
            }
        }
        Ok(completed.len())
    }

    pub fn has_vision_encoder(&self) -> bool {
        self.vision_prefix.is_some()
    }

    fn ensure_vision_encoder_loaded(&self) -> Result<()> {
        if !self.config.vision_enabled {
            return Err(Sm75Error::Vision(
                "vision encoder is disabled by config.vision_enabled=false".to_string(),
            ));
        }
        let mut guard = self
            .vision_encoder
            .lock()
            .map_err(|_| Sm75Error::Internal("vision_encoder mutex poisoned".to_string()))?;
        if guard.is_some() {
            return Ok(());
        }
        if self.vision_prefix.is_none() {
            return Err(Sm75Error::Vision(
                "Qwen3.8 checkpoint has no vision encoder tensors".to_string(),
            ));
        }
        let inspector = RealCheckpointInspector::open(&self.config.model_path)?;
        *guard = load_qwen_vision_transformer(
            &inspector,
            &self.runtime,
            &self.aot,
            self.device_id,
            self.vision_prefix.as_deref(),
            self.meta.hidden_size,
            self.config.max_images_per_prompt.clamp(1, MAX_VISION_IMAGES),
        )?;
        Ok(())
    }

    pub fn encode_images(&self, images: &[DecodedImage]) -> Result<VisionBatch> {
        self.ensure_vision_encoder_loaded()?;
        let guard = self
            .vision_encoder
            .lock()
            .map_err(|_| Sm75Error::Internal("vision_encoder mutex poisoned".to_string()))?;
        let vit = guard
            .as_ref()
            .ok_or_else(|| Sm75Error::Vision("vision encoder unavailable".to_string()))?;
        vit.encode_images(images)
    }

    pub fn encode_images_with_prompt_and_delta(
        &self,
        images: &[DecodedImage],
        token_ids: &[u32],
    ) -> Result<(VisionBatch, i32)> {
        self.ensure_vision_encoder_loaded()?;
        let guard = self
            .vision_encoder
            .lock()
            .map_err(|_| Sm75Error::Internal("vision_encoder mutex poisoned".to_string()))?;
        let vit = guard
            .as_ref()
            .ok_or_else(|| Sm75Error::Vision("vision encoder unavailable".to_string()))?;
        vit.encode_images_with_prompt_and_delta(
            images,
            token_ids,
            DEFAULT_IMAGE_PAD_TOKEN_ID,
            DEFAULT_VISION_START_TOKEN_ID,
        )
    }

    fn ensure_mrope_cos_sin_cache(&mut self, needed_max_pos: usize) -> Result<*const f32> {
        let max_cap = (self.geom.max_position_embeddings as usize)
            .max(QWEN38_MAX_POS)
            .min(1_048_576);
        let req_len = needed_max_pos
            .clamp(4096, max_cap)
            .next_power_of_two()
            .min(max_cap);
        if self.mrope_cos_sin_cache.is_none() || self.mrope_cache_max_pos < req_len {
            let host_cache = build_mrope_cos_sin_cache(
                req_len,
                self.meta.rotary_dim as u32,
                self.meta.rope_theta as f64,
            )?;
            let buf = upload_f32(&self.runtime, &host_cache)?;
            self.mrope_cos_sin_cache = Some(buf);
            self.mrope_cache_max_pos = req_len;
        }
        Ok(self
            .mrope_cos_sin_cache
            .as_ref()
            .map(|b| b.as_ptr() as *const f32)
            .unwrap_or(std::ptr::null()))
    }

    /// Clean all non-checkpoint per-slot state when restoring a Pool3 prefix checkpoint into `slot`
    /// (preserves just-restored GDN SSM/Conv while eliminating stale `seq_seen_tokens`,
    /// `slot_uploaded_bt_len`, and speculative drafter KV ring state).
    fn clear_non_ckpt_slot_state(&mut self, slot: usize, seq_id: SeqId) {
        self.spec_drafter.reset_seq_slot(slot as u32);
        q38_clear_slot_host_tracking(
            &mut self.slot_owner,
            &mut self.slot_uploaded_bt_len,
            &mut self.seq_seen_tokens,
            slot,
            seq_id,
        );
    }

    fn reset_slot_state(&mut self, slot: usize, seq_id: SeqId) -> Result<()> {
        let ssm_slot_bytes = self.max_spec_slots * self.gdn_v_heads * 128 * 128 * 4;
        let conv_slot_bytes = self.gdn_conv_state_len * self.gdn_conv_ch * 2;
        unsafe {
            for pool in &self.gdn_pools {
                self.runtime.memset_zero_async(
                    (pool.ssm_state.raw_mut_ptr() as *mut u8).add(slot * ssm_slot_bytes)
                        as *mut c_void,
                    ssm_slot_bytes,
                    &self.stream,
                )?;
                self.runtime.memset_zero_async(
                    (pool.conv_state.raw_mut_ptr() as *mut u8).add(slot * conv_slot_bytes)
                        as *mut c_void,
                    conv_slot_bytes,
                    &self.stream,
                )?;
            }
        }
        self.clear_non_ckpt_slot_state(slot, seq_id);
        Ok(())
    }

    /// `#2032` pre-allocation guard: grows persistent eager aux/MTP buffers once on rare
    /// oversize bursts instead of performing lockless transient `alloc_device` on hot paths.
    fn ensure_eager_aux_capacity(&mut self, needed_tokens: usize) -> Result<()> {
        let need_ds = self.spec_drafter.needs_dspark_aux();
        let need_mtp = self.spec_drafter.needs_mtp_hidden();
        if !need_ds && !need_mtp {
            return Ok(());
        }
        let ds_ok = !need_ds || self.eager_dspark_aux.is_some();
        let mtp_ok = !need_mtp || self.eager_mtp_hidden.is_some();
        if needed_tokens <= self.eager_aux_cap_tokens && ds_ok && mtp_ok {
            return Ok(());
        }
        let new_cap = needed_tokens.max(self.eager_aux_cap_tokens).next_power_of_two();
        self.stream.synchronize()?;
        if need_ds {
            self.eager_dspark_aux = Some(
                self.runtime
                    .alloc_device(new_cap * 5 * self.meta.hidden_size * 2)?,
            );
        }
        if need_mtp {
            self.eager_mtp_hidden = Some(
                self.runtime
                    .alloc_device(new_cap * self.meta.hidden_size * 2)?,
            );
        }
        self.eager_aux_cap_tokens = new_cap;
        Ok(())
    }

    #[inline]
    fn can_use_p2p(&self, num_tokens: usize, hidden_size: usize) -> bool {
        if self.tp <= 1 {
            return false;
        }
        let Some(ref p2p) = self.p2p_buffers else {
            return false;
        };
        p2p.peers_initialized && num_tokens * hidden_size <= p2p.max_elems
    }

    unsafe fn tp_allreduce_fp16(
        &self,
        in_ptr: *const c_void,
        out_ptr: *mut c_void,
        num_tokens: usize,
        hidden_size: usize,
        in_cuda_graph: bool,
    ) -> Result<&'static str> {
        let elems = num_tokens * hidden_size;
        if self.tp <= 1 || elems == 0 {
            if in_ptr != out_ptr as *const c_void && elems > 0 {
                self.runtime
                    .memcpy_d2d_async(out_ptr, in_ptr, elems * 2, &self.stream)?;
            }
            return Ok("tp_local_copy");
        }
        if let Some(ref p2p) = self.p2p_buffers {
            if p2p.peers_initialized && (in_cuda_graph || num_tokens <= P2P_PER_TOK_MAX_TOKENS) {
                let chunk_toks = (p2p.max_elems / hidden_size).max(1);
                let mut off = 0usize;
                while off < num_tokens {
                    let ct = (num_tokens - off).min(chunk_toks);
                    let byte_off = off * hidden_size * 2;
                    let args = p2p.build_args(
                        (in_ptr as *const u8).add(byte_off) as *const c_void,
                        std::ptr::null_mut(),
                        std::ptr::null(),
                        (out_ptr as *mut u8).add(byte_off) as *mut c_void,
                        ct as i64,
                        hidden_size as i32,
                        self.meta.rms_norm_eps,
                    );
                    self.aot
                        .p2p_allreduce_fp16_residual_rmsnorm(&args, self.stream.raw())?;
                    off += ct;
                }
                return Ok("tp_uva");
            }
        }
        if let Some(ref comm_mtx) = self.nccl_comm {
            let comm = comm_mtx
                .lock()
                .map_err(|_| Sm75Error::Internal("NcclComm mutex poisoned".to_string()))?;
            comm.all_reduce_f16(in_ptr, out_ptr, elems, &self.stream)?;
            return Ok("tp_nccl");
        }
        if let Some(ref p2p) = self.p2p_buffers {
            if p2p.peers_initialized {
                let chunk_toks = (p2p.max_elems / hidden_size).max(1);
                let mut off = 0usize;
                while off < num_tokens {
                    let ct = (num_tokens - off).min(chunk_toks);
                    let byte_off = off * hidden_size * 2;
                    let args = p2p.build_args(
                        (in_ptr as *const u8).add(byte_off) as *const c_void,
                        std::ptr::null_mut(),
                        std::ptr::null(),
                        (out_ptr as *mut u8).add(byte_off) as *mut c_void,
                        ct as i64,
                        hidden_size as i32,
                        self.meta.rms_norm_eps,
                    );
                    self.aot
                        .p2p_allreduce_fp16_residual_rmsnorm(&args, self.stream.raw())?;
                    off += ct;
                }
                return Ok("tp_uva");
            }
        }
        // G08: Never silently copy local shard when `tp > 1` lacks both Direct UVA P2P and NCCL!
        Err(Sm75Error::Cuda {
            code: -1,
            msg: format!(
                "Qwen38FullGpuRunner TP={} AllReduce failed (rank={}, in_cuda_graph={in_cuda_graph}): neither Direct UVA P2P peers nor NcclComm are available",
                self.tp, self.rank
            ),
        })
    }

    /// Execute TP AllReduce + Residual Add + RMSNorm (single fused P2P kernel on decode / graph!).
    #[allow(clippy::too_many_arguments)]
    unsafe fn tp_allreduce_add_rmsnorm(
        &mut self,
        local_in: *const c_void,
        residual_inout: *mut c_void,
        norm_weight: *const c_void,
        normed_out: *mut c_void,
        num_tokens: usize,
        hidden_size: usize,
        in_cuda_graph: bool,
        profiling: bool,
    ) -> Result<()> {
        if self.tp > 1 && self.can_use_p2p(num_tokens, hidden_size) {
            if let Some(ref p2p) = self.p2p_buffers {
                if in_cuda_graph || num_tokens <= P2P_PER_TOK_MAX_TOKENS {
                    let args = p2p.build_args(
                        local_in,
                        residual_inout,
                        norm_weight,
                        normed_out,
                        num_tokens as i64,
                        hidden_size as i32,
                        self.meta.rms_norm_eps,
                    );
                    return self
                        .aot
                        .p2p_allreduce_fp16_residual_rmsnorm(&args, self.stream.raw());
                }
            }
        }
        // The transformer allocates local output and normalized output separately.
        // TP1 uses the same helper to copy into the in-place normalization buffer.
        debug_assert_ne!(local_in, normed_out as *const c_void);
        let route =
            self.tp_allreduce_fp16(local_in, normed_out, num_tokens, hidden_size, in_cuda_graph)?;
        if profiling {
            self.prefill_profile
                .as_mut()
                .unwrap()
                .mark(&self.stream, route)?;
        }
        self.aot.fused_add_rmsnorm_fp16(
            normed_out,
            residual_inout,
            norm_weight,
            num_tokens as i64,
            hidden_size as i32,
            self.meta.rms_norm_eps,
            0,
            self.stream.raw(),
        )?;
        Ok(())
    }

    /// Execute the full 64-layer `Qwen3.8-27B` GPU forward pass (48 GDN + 16 FullAttn + 64 MLP +
    /// optional multi-image ViT / DeepStack / 3D MRoPE / Pool3 GDN export / DSpark-7 & MTP taps + `lm_head`).
    unsafe fn run_transformer_gpu(
        &mut self,
        cublas: &CublasHandle,
        view: &Q38StepView,
        eager: Option<&Q38EagerMeta<'_>>,
    ) -> Result<()> {
        let profiling = view.has_prefill && !view.in_cuda_graph && self.prefill_profile.is_some();
        if profiling {
            self.prefill_profile.as_mut().unwrap().begin(&self.stream)?;
        }
        macro_rules! mark {
            ($phase:expr) => {
                if profiling {
                    self.prefill_profile
                        .as_mut()
                        .unwrap()
                        .mark(&self.stream, $phase)?;
                }
            };
        }
        let total_tokens = view.total_tokens;
        let num_seqs = view.num_seqs;
        let h = self.meta.hidden_size;
        let eps = self.meta.rms_norm_eps;
        let humming_locks = self.humming_locks.raw_mut_ptr() as *mut i32;
        let kv_fmt = self.kv_dtype.aot_format_id();
        let kv_row_elems: i64 = match self.kv_dtype {
            KvCacheDType::Fp16 => self.meta.head_dim as i64,
            KvCacheDType::Fp8 => self.meta.head_dim as i64,
            KvCacheDType::Nvfp4 => 144,
        };
        let lut_ptr = if kv_fmt == Sm75QsaKvFormat::Fp16 as i32 {
            std::ptr::null()
        } else {
            self.fp8_lut.as_ptr()
        };

        let d_residual = self.arena.alloc(total_tokens * h * 2)?;
        let d_normed = self.arena.alloc(total_tokens * h * 2)?;
        let d_local_out = self.arena.alloc(total_tokens * h * 2)?;

        // 1. Vocab-Parallel Embedding Lookup + AllReduce + optional multi-image ViT replacement.
        // Text-only tail chunks after images carry `plan.vision` (with 3D MRoPE) and empty
        // `vision_token_positions` / `patch_embeds_f16`: skip scatter while still applying 3D MRoPE.
        let vision_batch_opt = if view.in_cuda_graph {
            None
        } else {
            eager.and_then(|em| em.plan.vision.as_ref())
        };
        let vision_scatter_ops: Vec<(usize, i32)> = if vision_batch_opt.is_some() {
            let em = eager.expect("eager meta required for vision injection");
            q38_collect_vision_scatter_ops(em.plan, em.h_cu_seqlens, total_tokens)
        } else {
            Vec::new()
        };
        let has_vision_embeds = vision_batch_opt
            .is_some_and(|vb| !vb.patch_embeds_f16.is_empty())
            && !vision_scatter_ops.is_empty();

        let embed_dst = if self.tp <= 1 {
            d_residual.as_mut_ptr()
        } else {
            d_local_out.as_mut_ptr()
        };
        self.aot.vocab_parallel_embed_hc_fp16(
            self.embed_tokens.as_ptr(),
            view.d_token_ids,
            embed_dst,
            total_tokens as i64,
            h as i32,
            1,
            self.vocab_offset as i32,
            self.vocab_end as i32,
            self.stream.raw(),
        )?;
        if self.tp > 1 {
            self.tp_allreduce_fp16(
                d_local_out.as_ptr(),
                d_residual.as_mut_ptr(),
                total_tokens,
                h,
                view.in_cuda_graph,
            )?;
        }
        if has_vision_embeds {
            if let Some(vb) = vision_batch_opt {
                q38_scatter_vision_embeds_bounded(
                    &self.runtime,
                    &self.stream,
                    &mut self.arena,
                    d_residual.as_mut_ptr(),
                    &vb.patch_embeds_f16,
                    &vision_scatter_ops,
                    h,
                )?;
            }
        }

        // Initial input_layernorm for layer 0 (`+1.0` pre-added at load time -> `add_unit_offset = 0`).
        // F06: When prefill `M > 8` feeds a FullAttn INT8 GEMM directly and fits in `int8_act_scratch`,
        // fuse RMSNorm + Group128 INT8 quantization via `sm75_rmsnorm_to_int8_g128`!
        let mut normed_int8_ready = false;
        let can_fuse_l0_norm_i8 = !view.in_cuda_graph
            && total_tokens > 8
            && (h % INT8_GROUP_SIZE) == 0
            && total_tokens * h <= self.int8_act_scratch.cap_elems
            && matches!(
                &self.layers[0].mixer,
                Q38MixerWeights::FullAttn { w, .. }
                    if matches!(
                        &w.qkv_proj,
                        Qwen38LinearWeight::Dense(DenseLinearWeight::Int8W8A8(f))
                            if !(env_int8_cublaslt_prefill() && total_tokens >= 256 && f.cublaslt_per_ch.is_some() && self.aot.has_quantize_per_row_i8_fp16() && self.aot.has_dequant_i32_per_row_col_to_fp16())
                    )
            );
        if can_fuse_l0_norm_i8 {
            self.aot.rmsnorm_to_int8_g128(
                d_residual.as_ptr(),
                self.layers[0].input_layernorm.as_ptr(),
                self.int8_act_scratch.q_buf.raw_mut_ptr() as *mut i8,
                self.int8_act_scratch.s_buf.raw_mut_ptr() as *mut f32,
                total_tokens as i32,
                h as i32,
                eps,
                0,
                self.stream.raw(),
            )?;
            normed_int8_ready = true;
        } else {
            self.aot.rmsnorm_fp16(
                d_residual.as_ptr(),
                self.layers[0].input_layernorm.as_ptr(),
                d_normed.as_mut_ptr(),
                total_tokens as i64,
                h as i32,
                eps,
                0,
                self.stream.raw(),
            )?;
        }

        let use_spec_state_kernels = self.max_spec_slots > 1
            && !view.has_prefill
            && view.max_seq_tokens <= self.max_spec_slots;
        let conv_is_prefill = if view.is_all_single_token { 0i32 } else { 1i32 };
        let conv_cu_ptr = if view.is_all_single_token {
            std::ptr::null()
        } else {
            view.d_cu_seqlens
        };
        let num_layers = self.layers.len();
        let mut dspark_tap_idx = 0usize;

        let dense_table_start = eager.map_or(Some(0), |em| {
            q38_dense_table_start(&em.h_state_indices[..num_seqs])
        });
        mark!("embedding");
        for layer_idx in 0..num_layers {
            // Optional DeepStack injection on matching transformer layers (bounded <= 32 MiB staging).
            if let Some(vb) = vision_batch_opt {
                if !vision_scatter_ops.is_empty() {
                    if let Some((_, ds_f16)) = vb
                        .deepstack_embeds
                        .iter()
                        .find(|(l, d)| *l as usize == layer_idx && !d.is_empty())
                    {
                        if q38_inject_deepstack_bounded(
                            &self.runtime,
                            &self.aot,
                            &self.stream,
                            &mut self.arena,
                            d_residual.as_mut_ptr(),
                            ds_f16,
                            &vision_scatter_ops,
                            h,
                        )? {
                            let can_fuse_ds_norm_i8 = !view.in_cuda_graph
                                && total_tokens > 8
                                && (h % INT8_GROUP_SIZE) == 0
                                && total_tokens * h <= self.int8_act_scratch.cap_elems
                                && matches!(
                                    &self.layers[layer_idx].mixer,
                                    Q38MixerWeights::FullAttn { w, .. }
                                        if matches!(
                                            &w.qkv_proj,
                                            Qwen38LinearWeight::Dense(DenseLinearWeight::Int8W8A8(f))
                                                if !(env_int8_cublaslt_prefill() && total_tokens >= 256 && f.cublaslt_per_ch.is_some() && self.aot.has_quantize_per_row_i8_fp16() && self.aot.has_dequant_i32_per_row_col_to_fp16())
                                        )
                                );
                            if can_fuse_ds_norm_i8 {
                                self.aot.rmsnorm_to_int8_g128(
                                    d_residual.as_ptr(),
                                    self.layers[layer_idx].input_layernorm.as_ptr(),
                                    self.int8_act_scratch.q_buf.raw_mut_ptr() as *mut i8,
                                    self.int8_act_scratch.s_buf.raw_mut_ptr() as *mut f32,
                                    total_tokens as i32,
                                    h as i32,
                                    eps,
                                    0,
                                    self.stream.raw(),
                                )?;
                                normed_int8_ready = true;
                            } else {
                                self.aot.rmsnorm_fp16(
                                    d_residual.as_ptr(),
                                    self.layers[layer_idx].input_layernorm.as_ptr(),
                                    d_normed.as_mut_ptr(),
                                    total_tokens as i64,
                                    h as i32,
                                    eps,
                                    0,
                                    self.stream.raw(),
                                )?;
                                normed_int8_ready = false;
                            }
                        }
                    }
                }
            }

            // --- A. Sequence Mixer: GDN (48L) vs Full Causal Paged Attention (16L) ---
            let mix_mark = self.arena.checkpoint();
            match &self.layers[layer_idx].mixer {
                Q38MixerWeights::Gdn { gdn_idx, w } => {
                    let gdn_idx = *gdn_idx;
                    let q_h = self.gdn_q_heads;
                    let v_h = self.gdn_v_heads;
                    let conv_ch = self.gdn_conv_ch;
                    let v_span = v_h * 128;

                    let d_qkvz = self.arena.alloc(total_tokens * (conv_ch + v_span) * 2)?;
                    q38_dispatch_linear(
                        &self.runtime,
                        &self.aot,
                        cublas,
                        &self.stream,
                        &mut self.arena,
                        &self.int8_act_scratch,
                        self.num_sms,
                        self.decode_w8a8,
                        humming_locks,
                        total_tokens,
                        conv_ch + v_span,
                        h,
                        d_normed.as_ptr(),
                        &w.in_proj_qkvz,
                        d_qkvz.as_mut_ptr(),
                    )?;
                    mark!("gdn_projection");
                    let (d_qkv_ptr, d_z_ptr) = if total_tokens == 1 {
                        let base = d_qkvz.as_ptr() as *const u8;
                        (
                            base as *const c_void,
                            base.add(conv_ch * 2) as *const c_void,
                        )
                    } else {
                        let d_qkv = self.arena.alloc(total_tokens * conv_ch * 2)?;
                        let d_z = self.arena.alloc(total_tokens * v_span * 2)?;
                        let tbl = &self.gdn_qkvz_split_tbl;
                        if total_tokens <= tbl.max_tokens {
                            self.aot.moe_gather_compact_fp16(
                                d_qkvz.as_ptr(),
                                tbl.idx0.as_ptr() as *const i32,
                                tbl.d_u32_max.as_ptr() as *const u32,
                                d_qkv.as_mut_ptr(),
                                (total_tokens * tbl.u0) as i32,
                                tbl.unit_cols as i32,
                                self.stream.raw(),
                            )?;
                            self.aot.moe_gather_compact_fp16(
                                d_qkvz.as_ptr(),
                                tbl.idx1.as_ptr() as *const i32,
                                tbl.d_u32_max.as_ptr() as *const u32,
                                d_z.as_mut_ptr(),
                                (total_tokens * tbl.u1) as i32,
                                tbl.unit_cols as i32,
                                self.stream.raw(),
                            )?;
                        } else {
                            let row_stride = (conv_ch + v_span) * 2;
                            for t in 0..total_tokens {
                                let src = (d_qkvz.as_ptr() as *const u8).add(t * row_stride);
                                self.runtime.memcpy_d2d_async(
                                    (d_qkv.as_mut_ptr() as *mut u8).add(t * conv_ch * 2)
                                        as *mut c_void,
                                    src as *const c_void,
                                    conv_ch * 2,
                                    &self.stream,
                                )?;
                                self.runtime.memcpy_d2d_async(
                                    (d_z.as_mut_ptr() as *mut u8).add(t * v_span * 2)
                                        as *mut c_void,
                                    src.add(conv_ch * 2) as *const c_void,
                                    v_span * 2,
                                    &self.stream,
                                )?;
                            }
                        }
                        (d_qkv.as_ptr(), d_z.as_ptr())
                    };

                    // FP16 scalar gates `in_proj_ab [2*v_h, H]` (never quantized).
                    let (d_a_ptr, d_b_ptr) = if total_tokens == 1 {
                        let d_ab = self.arena.alloc(2 * v_h * 2)?;
                        q38_linear_f16_nt(
                            cublas,
                            &self.aot,
                            &self.stream,
                            1,
                            2 * v_h,
                            h,
                            d_normed.as_ptr(),
                            w.in_proj_ab.as_ptr(),
                            d_ab.as_mut_ptr(),
                        )?;
                        let base = d_ab.as_ptr() as *const u8;
                        (base as *const c_void, base.add(v_h * 2) as *const c_void)
                    } else {
                        let d_a = self.arena.alloc(total_tokens * v_h * 2)?;
                        let d_b = self.arena.alloc(total_tokens * v_h * 2)?;
                        let w_ab = w.in_proj_ab.as_ptr() as *const u8;
                        q38_linear_f16_nt(
                            cublas,
                            &self.aot,
                            &self.stream,
                            total_tokens,
                            v_h,
                            h,
                            d_normed.as_ptr(),
                            w_ab as *const c_void,
                            d_a.as_mut_ptr(),
                        )?;
                        q38_linear_f16_nt(
                            cublas,
                            &self.aot,
                            &self.stream,
                            total_tokens,
                            v_h,
                            h,
                            d_normed.as_ptr(),
                            w_ab.add(v_h * h * 2) as *const c_void,
                            d_b.as_mut_ptr(),
                        )?;
                        (d_a.as_ptr(), d_b.as_ptr())
                    };

                    let d_conv_qkv = self.arena.alloc(total_tokens * conv_ch * 2)?;
                    let d_q = self.arena.alloc(total_tokens * q_h * 128 * 2)?;
                    let d_k = self.arena.alloc(total_tokens * q_h * 128 * 2)?;
                    let d_v = self.arena.alloc(total_tokens * v_span * 2)?;
                    let d_g = self.arena.alloc_typed::<f32>(total_tokens * v_h)?;
                    let d_beta = self.arena.alloc_typed::<f32>(total_tokens * v_h)?;
                    let d_o_raw = self.arena.alloc(total_tokens * v_span * 2)?;
                    let d_o_gated = self.arena.alloc(total_tokens * v_span * 2)?;

                    let gdn_pool = &self.gdn_pools[gdn_idx];

                    // Pool3 mid-chunk GDN Conv capture BEFORE conv overwrites `conv_state`.
                    if let Some(em) = eager {
                        if gdn_idx < self.pool3_bank.gdn_conv.len() {
                            let row_bytes = conv_ch * 2;
                            let st3_bytes = 3 * row_bytes;
                            let wide_bytes = self.gdn_conv_state_len * row_bytes;
                            let conv_ckpt_ptr =
                                self.pool3_bank.gdn_conv[gdn_idx].raw_mut_ptr() as *mut u8;
                            for s in 0..num_seqs {
                                let rel = em.h_mid_ckpt_rel_offsets.get(s).copied().unwrap_or(-1);
                                let cslot = em.h_mid_ckpt_slots.get(s).copied().unwrap_or(-1);
                                if rel > 0
                                    && cslot >= 0
                                    && (cslot as usize) < self.pool3_bank.capacity_slots
                                {
                                    let rel_u = rel as usize;
                                    let seq_base = em.h_cu_seqlens[s] as usize;
                                    let live_slot = em.h_state_indices[s] as usize;
                                    let prev = em.h_prev_accepted_slots[s] as usize;
                                    let dst_base = conv_ckpt_ptr.add((cslot as usize) * st3_bytes);
                                    if rel_u >= 3 {
                                        let src = (d_qkv_ptr as *const u8)
                                            .add((seq_base + rel_u - 3) * row_bytes)
                                            as *const c_void;
                                        self.runtime.memcpy_d2d_async(
                                            dst_base as *mut c_void,
                                            src,
                                            st3_bytes,
                                            &self.stream,
                                        )?;
                                    } else {
                                        let keep_old = 3 - rel_u;
                                        let old_src = (gdn_pool.conv_state.as_ptr() as *const u8)
                                            .add(live_slot * wide_bytes + (prev + rel_u) * row_bytes)
                                            as *const c_void;
                                        self.runtime.memcpy_d2d_async(
                                            dst_base as *mut c_void,
                                            old_src,
                                            keep_old * row_bytes,
                                            &self.stream,
                                        )?;
                                        let new_src = (d_qkv_ptr as *const u8)
                                            .add(seq_base * row_bytes)
                                            as *const c_void;
                                        self.runtime.memcpy_d2d_async(
                                            dst_base.add(keep_old * row_bytes) as *mut c_void,
                                            new_src,
                                            rel_u * row_bytes,
                                            &self.stream,
                                        )?;
                                    }
                                }
                            }
                        }
                    }

                    // Causal Conv1D (spec ring vs prefill stage vs standard).
                    if use_spec_state_kernels {
                        self.aot.gdn_causal_conv1d_spec_fp16(
                            d_qkv_ptr,
                            w.conv1d.as_ptr(),
                            std::ptr::null(),
                            gdn_pool.conv_state.raw_mut_ptr(),
                            view.d_state_indices,
                            view.d_prev_accepted_slots,
                            view.d_cu_seqlens,
                            d_conv_qkv.as_mut_ptr(),
                            num_seqs as i32,
                            0,
                            conv_ch as i32,
                            4,
                            self.gdn_conv_state_len as i32,
                            1,
                            self.stream.raw(),
                        )?;
                    } else if self.max_spec_slots > 1 {
                        let row_bytes = conv_ch * 2;
                        let st3_bytes = 3 * row_bytes;
                        let wide_bytes = self.gdn_conv_state_len * row_bytes;
                        let d_tmp_c = self.arena.alloc(num_seqs * st3_bytes)?;
                        let em = eager.expect("eager meta required for prefill GDN conv");
                        for s in 0..num_seqs {
                            let slot = em.h_state_indices[s] as usize;
                            let prev = em.h_prev_accepted_slots[s] as usize;
                            self.runtime.memcpy_d2d_async(
                                (d_tmp_c.as_mut_ptr() as *mut u8).add(s * st3_bytes) as *mut c_void,
                                (gdn_pool.conv_state.as_ptr() as *const u8)
                                    .add(slot * wide_bytes + prev * row_bytes)
                                    as *const c_void,
                                st3_bytes,
                                &self.stream,
                            )?;
                        }
                        self.aot.gdn_causal_conv1d_fp16(
                            d_qkv_ptr,
                            w.conv1d.as_ptr(),
                            std::ptr::null(),
                            d_tmp_c.as_mut_ptr(),
                            std::ptr::null(),
                            d_conv_qkv.as_mut_ptr(),
                            total_tokens as i32,
                            conv_ch as i32,
                            4,
                            1,
                            1,
                            view.d_cu_seqlens,
                            self.stream.raw(),
                        )?;
                        for s in 0..num_seqs {
                            let slot = em.h_state_indices[s] as usize;
                            self.runtime.memcpy_d2d_async(
                                (gdn_pool.conv_state.raw_mut_ptr() as *mut u8)
                                    .add(slot * wide_bytes)
                                    as *mut c_void,
                                (d_tmp_c.as_ptr() as *const u8).add(s * st3_bytes) as *const c_void,
                                st3_bytes,
                                &self.stream,
                            )?;
                        }
                    } else {
                        self.aot.gdn_causal_conv1d_fp16(
                            d_qkv_ptr,
                            w.conv1d.as_ptr(),
                            std::ptr::null(),
                            gdn_pool.conv_state.raw_mut_ptr(),
                            view.d_state_indices,
                            d_conv_qkv.as_mut_ptr(),
                            total_tokens as i32,
                            conv_ch as i32,
                            4,
                            1,
                            conv_is_prefill,
                            conv_cu_ptr,
                            self.stream.raw(),
                        )?;
                    }

                    self.aot.gdn_split_l2norm_fp16(
                        d_conv_qkv.as_ptr(),
                        d_q.as_mut_ptr(),
                        d_k.as_mut_ptr(),
                        d_v.as_mut_ptr(),
                        total_tokens as i64,
                        q_h as i32,
                        v_h as i32,
                        128,
                        eps,
                        self.stream.raw(),
                    )?;
                    self.aot.gdn_fused_sigmoid_gating(
                        d_a_ptr,
                        d_b_ptr,
                        w.a_log.as_ptr() as *const f32,
                        w.dt_bias.as_ptr() as *const f32,
                        d_g.as_mut_ptr() as *mut f32,
                        d_beta.as_mut_ptr() as *mut f32,
                        total_tokens as i64,
                        v_h as i32,
                        self.stream.raw(),
                    )?;

                    mark!("gdn_conv_and_gates");
                    let scale = 1.0f32 / (128.0f32).sqrt();
                    let ssm_per_slot_elems = self.max_spec_slots * v_h * 128 * 128;
                    let has_mid_ckpt = eager.is_some_and(|em| {
                        em.h_mid_ckpt_rel_offsets
                            .iter()
                            .zip(em.h_mid_ckpt_slots.iter())
                            .any(|(&o, &s)| o > 0 && s >= 0)
                    });
                    let mid_ckpt_all_chunk64 = !has_mid_ckpt
                        || eager.is_some_and(|em| {
                            em.h_mid_ckpt_rel_offsets
                                .iter()
                                .zip(em.h_mid_ckpt_slots.iter())
                                .all(|(&o, &s)| o <= 0 || s < 0 || (o % 64) == 0)
                        });

                    let chunked_gdn = !view.in_cuda_graph
                        && !view.is_spec_verify
                        && view.max_seq_tokens >= 64
                        && total_tokens >= 64
                        && mid_ckpt_all_chunk64;
                    if chunked_gdn {
                        let em = eager.expect("eager meta required for chunked GDN");
                        let nt_total: usize = (0..num_seqs)
                            .map(|s| {
                                ((em.h_cu_seqlens[s + 1] - em.h_cu_seqlens[s]).max(0) as usize)
                                    .div_ceil(64)
                            })
                            .sum();
                        let cmark = self.arena.checkpoint();
                        let one_ssm_bytes = v_h * 128 * 128 * 4;
                        let slot_ssm_bytes = self.max_spec_slots * one_ssm_bytes;

                        if self.aot.has_gdn_wy_prefill() {
                            // 4-Kernel WY Fused GDN Prefill (0 h/w/u/v_new HBM writes, 5x less workspace,
                            // bv_hint=0 auto-tunes for Tesla T10 56 SMs!).
                            let d_g_cumsum = self.arena.alloc_typed::<f32>(total_tokens * v_h)?;
                            let d_a_bar = self.arena.alloc(total_tokens * v_h * 64 * 2)?;
                            let d_p_mat = self.arena.alloc(total_tokens * v_h * 64 * 2)?;

                            self.aot.gdn_wy_prep_ap_fp16(
                                d_q.as_ptr(),
                                d_k.as_ptr(),
                                d_beta.as_ptr() as *const f32,
                                d_g.as_ptr() as *const f32,
                                d_g_cumsum.as_mut_ptr() as *mut f32,
                                d_a_bar.as_mut_ptr(),
                                d_p_mat.as_mut_ptr(),
                                view.d_cu_seqlens,
                                std::ptr::null(),
                                total_tokens as i32,
                                num_seqs as i32,
                                nt_total as i32,
                                v_h as i32,
                                q_h as i32,
                                self.stream.raw(),
                            )?;

                            let all_prev_zero = em.h_prev_accepted_slots[..num_seqs]
                                .iter()
                                .all(|&p| p == 0);
                            let (h0_ptr, ht_ptr, st_idx_ptr, st_stride_elems, need_scatter) =
                                if all_prev_zero {
                                    (
                                        gdn_pool.ssm_state.as_ptr() as *const f32,
                                        gdn_pool.ssm_state.raw_mut_ptr() as *mut f32,
                                        view.d_state_indices,
                                        (slot_ssm_bytes / 4) as i64,
                                        false,
                                    )
                                } else if num_seqs == 1 {
                                    let slot0 = em.h_state_indices[0] as usize;
                                    let prev0 = em.h_prev_accepted_slots[0] as usize;
                                    (
                                        (gdn_pool.ssm_state.as_ptr() as *const u8)
                                            .add(slot0 * slot_ssm_bytes + prev0 * one_ssm_bytes)
                                            as *const f32,
                                        (gdn_pool.ssm_state.raw_mut_ptr() as *mut u8)
                                            .add(slot0 * slot_ssm_bytes)
                                            as *mut f32,
                                        std::ptr::null(),
                                        (one_ssm_bytes / 4) as i64,
                                        false,
                                    )
                                } else {
                                    let d_h_pack = self.arena.alloc(num_seqs * one_ssm_bytes)?;
                                    for s in 0..num_seqs {
                                        let slot = em.h_state_indices[s] as usize;
                                        let prev = em.h_prev_accepted_slots[s] as usize;
                                        self.runtime.memcpy_d2d_async(
                                            (d_h_pack.as_mut_ptr() as *mut u8)
                                                .add(s * one_ssm_bytes)
                                                as *mut c_void,
                                            (gdn_pool.ssm_state.as_ptr() as *const u8)
                                                .add(slot * slot_ssm_bytes + prev * one_ssm_bytes)
                                                as *const c_void,
                                            one_ssm_bytes,
                                            &self.stream,
                                        )?;
                                    }
                                    (
                                        d_h_pack.as_ptr() as *const f32,
                                        d_h_pack.as_mut_ptr() as *mut f32,
                                        std::ptr::null(),
                                        (one_ssm_bytes / 4) as i64,
                                        true,
                                    )
                                };

                            let (chunk_ckpt_ptr, chunk_ckpt_offs_ptr) = if has_mid_ckpt {
                                let d_ck_tmp = self.arena.alloc(num_seqs * one_ssm_bytes)?;
                                let d_ck_offs = self.arena.alloc_typed::<i32>(num_seqs)?;
                                self.runtime.memcpy_h2d_async(
                                    d_ck_offs.as_mut_ptr(),
                                    bytemuck::cast_slice(&em.h_mid_ckpt_rel_offsets[..num_seqs]),
                                    &self.stream,
                                )?;
                                (
                                    d_ck_tmp.as_mut_ptr() as *mut f32,
                                    d_ck_offs.as_ptr() as *const i32,
                                )
                            } else {
                                (std::ptr::null_mut(), std::ptr::null())
                            };

                            self.aot.gdn_wy_recurrent_o_fp16(
                                d_q.as_ptr(),
                                d_k.as_ptr(),
                                d_v.as_ptr(),
                                d_a_bar.as_ptr(),
                                d_p_mat.as_ptr(),
                                d_g_cumsum.as_ptr() as *const f32,
                                h0_ptr,
                                d_o_raw.as_mut_ptr(),
                                ht_ptr,
                                view.d_cu_seqlens,
                                st_idx_ptr,
                                chunk_ckpt_ptr,
                                chunk_ckpt_offs_ptr,
                                st_stride_elems,
                                scale,
                                total_tokens as i32,
                                num_seqs as i32,
                                v_h as i32,
                                q_h as i32,
                                128,
                                0, // bv_hint=0 auto-adapts for T10 56-SM wave scheduling
                                self.stream.raw(),
                            )?;

                            if has_mid_ckpt && gdn_idx < self.pool3_bank.gdn_ssm.len() {
                                for s in 0..num_seqs {
                                    let rel = em.h_mid_ckpt_rel_offsets[s];
                                    let cslot = em.h_mid_ckpt_slots[s];
                                    if rel > 0
                                        && cslot >= 0
                                        && (cslot as usize) < self.pool3_bank.capacity_slots
                                    {
                                        self.runtime.memcpy_d2d_async(
                                            (self.pool3_bank.gdn_ssm[gdn_idx].raw_mut_ptr()
                                                as *mut u8)
                                                .add((cslot as usize) * one_ssm_bytes)
                                                as *mut c_void,
                                            (chunk_ckpt_ptr as *const u8).add(s * one_ssm_bytes)
                                                as *const c_void,
                                            one_ssm_bytes,
                                            &self.stream,
                                        )?;
                                    }
                                }
                            }

                            if need_scatter {
                                for s in 0..num_seqs {
                                    let slot = em.h_state_indices[s] as usize;
                                    self.runtime.memcpy_d2d_async(
                                        (gdn_pool.ssm_state.raw_mut_ptr() as *mut u8)
                                            .add(slot * slot_ssm_bytes)
                                            as *mut c_void,
                                        (ht_ptr as *const u8).add(s * one_ssm_bytes)
                                            as *const c_void,
                                        one_ssm_bytes,
                                        &self.stream,
                                    )?;
                                }
                            }
                        } else {
                            let d_g_cumsum = self.arena.alloc_typed::<f32>(total_tokens * v_h)?;
                            let d_chunk_indices =
                                self.arena.alloc_typed::<i32>(2 * nt_total.max(1))?;
                            let d_chunk_offsets = self.arena.alloc_typed::<i32>(num_seqs + 1)?;
                            let d_w = self.arena.alloc(total_tokens * v_span * 2)?;
                            let d_u = self.arena.alloc(total_tokens * v_span * 2)?;
                            let d_v_new = self.arena.alloc(total_tokens * v_span * 2)?;
                            let d_h_chunks =
                                self.arena.alloc(nt_total.max(1) * v_h * 128 * 128 * 2)?;

                            self.aot.gdn_chunk_local_cumsum_fp32(
                                d_g.as_ptr() as *const f32,
                                d_g_cumsum.as_mut_ptr() as *mut f32,
                                view.d_cu_seqlens,
                                d_chunk_indices.as_mut_ptr() as *mut i32,
                                d_chunk_offsets.as_mut_ptr() as *mut i32,
                                total_tokens as i32,
                                num_seqs as i32,
                                v_h as i32,
                                nt_total as i32,
                                self.stream.raw(),
                            )?;
                            self.aot.gdn_wu_fp16(
                                d_k.as_ptr(),
                                d_v.as_ptr(),
                                d_beta.as_ptr(),
                                d_g_cumsum.as_ptr(),
                                d_w.as_mut_ptr(),
                                d_u.as_mut_ptr(),
                                view.d_cu_seqlens as *const c_void,
                                d_chunk_indices.as_ptr(),
                                nt_total as i32,
                                total_tokens as i32,
                                v_h as i32,
                                q_h as i32,
                                self.stream.raw(),
                            )?;

                            let (h0_ptr, ht_ptr, need_scatter) = if num_seqs == 1 {
                                let slot0 = em.h_state_indices[0] as usize;
                                let prev0 = em.h_prev_accepted_slots[0] as usize;
                                (
                                    (gdn_pool.ssm_state.as_ptr() as *const u8)
                                        .add(slot0 * slot_ssm_bytes + prev0 * one_ssm_bytes)
                                        as *const c_void,
                                    (gdn_pool.ssm_state.raw_mut_ptr() as *mut u8)
                                        .add(slot0 * slot_ssm_bytes)
                                        as *mut c_void,
                                    false,
                                )
                            } else {
                                let d_h_pack = self.arena.alloc(num_seqs * one_ssm_bytes)?;
                                for s in 0..num_seqs {
                                    let slot = em.h_state_indices[s] as usize;
                                    let prev = em.h_prev_accepted_slots[s] as usize;
                                    self.runtime.memcpy_d2d_async(
                                        (d_h_pack.as_mut_ptr() as *mut u8).add(s * one_ssm_bytes)
                                            as *mut c_void,
                                        (gdn_pool.ssm_state.as_ptr() as *const u8)
                                            .add(slot * slot_ssm_bytes + prev * one_ssm_bytes)
                                            as *const c_void,
                                        one_ssm_bytes,
                                        &self.stream,
                                    )?;
                                }
                                (d_h_pack.as_ptr(), d_h_pack.as_mut_ptr(), true)
                            };

                            let (chunk_ckpt_ptr, chunk_ckpt_offs_ptr) = if has_mid_ckpt {
                                let d_ck_tmp = self.arena.alloc(num_seqs * one_ssm_bytes)?;
                                let d_ck_offs = self.arena.alloc_typed::<i32>(num_seqs)?;
                                self.runtime.memcpy_h2d_async(
                                    d_ck_offs.as_mut_ptr(),
                                    bytemuck::cast_slice(&em.h_mid_ckpt_rel_offsets[..num_seqs]),
                                    &self.stream,
                                )?;
                                (d_ck_tmp.as_mut_ptr(), d_ck_offs.as_ptr() as *const c_void)
                            } else {
                                (std::ptr::null_mut(), std::ptr::null())
                            };

                            self.aot.gdn_h_fp16(
                                d_k.as_ptr(),
                                d_w.as_ptr(),
                                d_u.as_ptr(),
                                d_g_cumsum.as_ptr(),
                                h0_ptr,
                                d_h_chunks.as_mut_ptr(),
                                d_v_new.as_mut_ptr(),
                                ht_ptr,
                                view.d_cu_seqlens as *const c_void,
                                d_chunk_offsets.as_ptr(),
                                chunk_ckpt_ptr,
                                chunk_ckpt_offs_ptr,
                                0,
                                num_seqs as i32,
                                total_tokens as i32,
                                v_h as i32,
                                q_h as i32,
                                128,
                                self.stream.raw(),
                            )?;

                            if has_mid_ckpt && gdn_idx < self.pool3_bank.gdn_ssm.len() {
                                for s in 0..num_seqs {
                                    let rel = em.h_mid_ckpt_rel_offsets[s];
                                    let cslot = em.h_mid_ckpt_slots[s];
                                    if rel > 0
                                        && cslot >= 0
                                        && (cslot as usize) < self.pool3_bank.capacity_slots
                                    {
                                        self.runtime.memcpy_d2d_async(
                                            (self.pool3_bank.gdn_ssm[gdn_idx].raw_mut_ptr()
                                                as *mut u8)
                                                .add((cslot as usize) * one_ssm_bytes)
                                                as *mut c_void,
                                            (chunk_ckpt_ptr as *const u8).add(s * one_ssm_bytes)
                                                as *const c_void,
                                            one_ssm_bytes,
                                            &self.stream,
                                        )?;
                                    }
                                }
                            }

                            if need_scatter {
                                for s in 0..num_seqs {
                                    let slot = em.h_state_indices[s] as usize;
                                    self.runtime.memcpy_d2d_async(
                                        (gdn_pool.ssm_state.raw_mut_ptr() as *mut u8)
                                            .add(slot * slot_ssm_bytes)
                                            as *mut c_void,
                                        (ht_ptr as *const u8).add(s * one_ssm_bytes)
                                            as *const c_void,
                                        one_ssm_bytes,
                                        &self.stream,
                                    )?;
                                }
                            }

                            self.aot.gdn_o_fp16(
                                d_q.as_ptr(),
                                d_k.as_ptr(),
                                d_v_new.as_ptr(),
                                d_h_chunks.as_ptr(),
                                d_g_cumsum.as_ptr(),
                                d_o_raw.as_mut_ptr(),
                                view.d_cu_seqlens as *const c_void,
                                d_chunk_indices.as_ptr(),
                                scale,
                                nt_total as i32,
                                total_tokens as i32,
                                v_h as i32,
                                q_h as i32,
                                128,
                                self.stream.raw(),
                            )?;
                        }
                        self.arena.restore(cmark);
                    } else if use_spec_state_kernels {
                        self.aot.gdn_spec_verify_fp16(
                            d_q.as_ptr(),
                            d_k.as_ptr(),
                            d_v.as_ptr(),
                            d_g.as_ptr() as *const f32,
                            d_beta.as_ptr() as *const f32,
                            gdn_pool.ssm_state.raw_mut_ptr() as *mut f32,
                            d_o_raw.as_mut_ptr(),
                            view.d_state_indices,
                            view.d_prev_accepted_slots,
                            view.d_cu_seqlens,
                            num_seqs as i32,
                            0,
                            self.max_spec_slots as i32,
                            q_h as i32,
                            v_h as i32,
                            scale,
                            self.stream.raw(),
                        )?;
                    } else {
                        let (q_arg, k_arg, packed_flag, max_seq_arg) = if view.is_all_single_token {
                            (d_q.as_ptr(), d_k.as_ptr(), 0i32, 1i32)
                        } else {
                            let d_q_pack = self.arena.alloc(total_tokens * q_h * 128 * 2)?;
                            let d_k_pack = self.arena.alloc(total_tokens * q_h * 128 * 2)?;
                            let pack_args = Sm75GdnPackQkArgs {
                                q_in: d_q.as_ptr(),
                                k_in: d_k.as_ptr(),
                                q_packed: d_q_pack.as_mut_ptr(),
                                k_packed: d_k_pack.as_mut_ptr(),
                                total_rows: total_tokens as i64,
                                q_heads: q_h as i32,
                            };
                            self.aot.gdn_pack_qk_fp16(&pack_args, self.stream.raw())?;
                            (d_q_pack.as_ptr(), d_k_pack.as_ptr(), 1i32, 0i32)
                        };

                        let fmark = self.arena.checkpoint();
                        let (ck_offs, ck_rows, ck_st, ck_cap, ck_sb, ck_sh) =
                            if has_mid_ckpt && gdn_idx < self.pool3_bank.gdn_ssm.len() {
                                let em = eager.expect("eager meta required for GDN ckpt");
                                let d_co = self.arena.alloc_typed::<i32>(num_seqs)?;
                                let d_cr = self.arena.alloc_typed::<i32>(num_seqs)?;
                                self.runtime.memcpy_h2d_async(
                                    d_co.as_mut_ptr(),
                                    bytemuck::cast_slice(&em.h_mid_ckpt_rel_offsets[..num_seqs]),
                                    &self.stream,
                                )?;
                                self.runtime.memcpy_h2d_async(
                                    d_cr.as_mut_ptr(),
                                    bytemuck::cast_slice(&em.h_mid_ckpt_slots[..num_seqs]),
                                    &self.stream,
                                )?;
                                (
                                    d_co.as_ptr() as *const i32,
                                    d_cr.as_ptr() as *const i32,
                                    self.pool3_bank.gdn_ssm[gdn_idx].raw_mut_ptr() as *mut f32,
                                    self.pool3_bank.capacity_slots as i32,
                                    (v_h * 128 * 128) as i64,
                                    (128 * 128) as i64,
                                )
                            } else {
                                (
                                    std::ptr::null(),
                                    std::ptr::null(),
                                    std::ptr::null_mut(),
                                    0,
                                    0,
                                    0,
                                )
                            };

                        let fargs = Sm75GdnForwardArgs {
                            q: q_arg,
                            k: k_arg,
                            v: d_v.as_ptr(),
                            gate: d_g.as_ptr() as *const f32,
                            beta: d_beta.as_ptr() as *const f32,
                            initial_state: gdn_pool.ssm_state.as_ptr() as *const f32,
                            output: d_o_raw.as_mut_ptr(),
                            final_state: gdn_pool.ssm_state.raw_mut_ptr() as *mut f32,
                            cu_seqlens: view.d_cu_seqlens,
                            ckpt_offsets: ck_offs,
                            ckpt_rows: ck_rows,
                            ckpt_state: ck_st,
                            ckpt_capacity: ck_cap,
                            input_batch: 1,
                            batch: num_seqs as i32,
                            tokens: total_tokens as i32,
                            q_heads: q_h as i32,
                            v_heads: v_h as i32,
                            warps_per_block: 2,
                            packed_qk: packed_flag,
                            scale,
                            q_stride_b: (total_tokens * q_h * 128) as i64,
                            q_stride_t: (q_h * 128) as i64,
                            q_stride_h: 128,
                            q_stride_d: 1,
                            k_stride_b: (total_tokens * q_h * 128) as i64,
                            k_stride_t: (q_h * 128) as i64,
                            k_stride_h: 128,
                            k_stride_d: 1,
                            v_stride_b: (total_tokens * v_span) as i64,
                            v_stride_t: v_span as i64,
                            v_stride_h: 128,
                            v_stride_d: 1,
                            gate_stride_b: (total_tokens * v_h) as i64,
                            gate_stride_t: v_h as i64,
                            gate_stride_h: 1,
                            beta_stride_b: (total_tokens * v_h) as i64,
                            beta_stride_t: v_h as i64,
                            beta_stride_h: 1,
                            state_stride_b: ssm_per_slot_elems as i64,
                            state_stride_h: 128 * 128,
                            state_stride_row: 128,
                            state_stride_col: 1,
                            ckpt_stride_b: ck_sb,
                            ckpt_stride_h: ck_sh,
                            ckpt_stride_row: 128,
                            ckpt_stride_col: 1,
                        };
                        self.aot.gdn_forward_indexed_fp16(
                            &fargs,
                            view.d_state_indices,
                            max_seq_arg,
                            self.stream.raw(),
                        )?;
                        self.arena.restore(fmark);
                    }

                    mark!(if !chunked_gdn {
                        "gdn_recurrent"
                    } else if self.aot.has_gdn_wy_prefill() {
                        "gdn_wy"
                    } else {
                        "gdn_chunk"
                    });
                    if self.meta.gdn_gate_sigmoid {
                        self.aot.gdn_rmsnorm_sigmoid_gate_fp16(
                            d_o_raw.as_ptr(),
                            d_z_ptr,
                            w.norm_w.as_ptr(),
                            d_o_gated.as_mut_ptr(),
                            total_tokens as i64,
                            v_h as i32,
                            128,
                            eps,
                            self.stream.raw(),
                        )?;
                    } else {
                        self.aot.gdn_rmsnorm_silu_gate_fp16(
                            d_o_raw.as_ptr(),
                            d_z_ptr,
                            w.norm_w.as_ptr(),
                            d_o_gated.as_mut_ptr(),
                            total_tokens as i64,
                            v_h as i32,
                            128,
                            eps,
                            self.stream.raw(),
                        )?;
                    }

                    q38_dispatch_linear(
                        &self.runtime,
                        &self.aot,
                        cublas,
                        &self.stream,
                        &mut self.arena,
                        &self.int8_act_scratch,
                        self.num_sms,
                        self.decode_w8a8,
                        humming_locks,
                        total_tokens,
                        h,
                        v_span,
                        d_o_gated.as_ptr(),
                        &w.out_proj,
                        d_local_out.as_mut_ptr(),
                    )?;
                    mark!("gdn_output");
                }
                Q38MixerWeights::FullAttn { attn_idx, w } => {
                    let attn_idx = *attn_idx;
                    let q_h = self.attn_q_heads;
                    let kv_h = self.attn_kv_heads;
                    let hd = self.meta.head_dim;
                    let q_dim = q_h * hd;
                    let q_proj_cols = if w.is_gated_q { 2 * q_dim } else { q_dim };
                    let kv_dim = kv_h * hd;
                    let total_qkv = q_proj_cols + 2 * kv_dim;

                    let d_qkv = self.arena.alloc(total_tokens * total_qkv * 2)?;
                    if normed_int8_ready {
                        if let Qwen38LinearWeight::Dense(DenseLinearWeight::Int8W8A8(flat)) =
                            &w.qkv_proj
                        {
                            dispatch_w8a8_int8_weight(
                                &self.aot,
                                &self.stream,
                                self.num_sms,
                                sk_locks_for_m(humming_locks, total_tokens),
                                total_tokens,
                                total_qkv,
                                h,
                                self.int8_act_scratch.q_buf.as_ptr() as *const i8,
                                self.int8_act_scratch.s_buf.as_ptr() as *const f32,
                                flat,
                                d_qkv.as_mut_ptr(),
                            )?;
                        } else {
                            q38_dispatch_linear(
                                &self.runtime,
                                &self.aot,
                                cublas,
                                &self.stream,
                                &mut self.arena,
                                &self.int8_act_scratch,
                                self.num_sms,
                                self.decode_w8a8,
                                humming_locks,
                                total_tokens,
                                total_qkv,
                                h,
                                d_normed.as_ptr(),
                                &w.qkv_proj,
                                d_qkv.as_mut_ptr(),
                            )?;
                        }
                    } else {
                        q38_dispatch_linear(
                            &self.runtime,
                            &self.aot,
                            cublas,
                            &self.stream,
                            &mut self.arena,
                            &self.int8_act_scratch,
                            self.num_sms,
                            self.decode_w8a8,
                            humming_locks,
                            total_tokens,
                            total_qkv,
                            h,
                            d_normed.as_ptr(),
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
                        let d_qg = self.arena.alloc(total_tokens * q_proj_cols * 2)?;
                        let d_k = self.arena.alloc(total_tokens * kv_dim * 2)?;
                        let d_v = self.arena.alloc(total_tokens * kv_dim * 2)?;
                        let tbl_opt = if w.is_gated_q {
                            self.attn_qkv_split_tbl_gated.as_ref()
                        } else {
                            self.attn_qkv_split_tbl_plain.as_ref()
                        };
                        if let Some(tbl) = tbl_opt.filter(|t| total_tokens <= t.max_tokens) {
                            self.aot.moe_gather_compact_fp16(
                                d_qkv.as_ptr(),
                                tbl.idx0.as_ptr() as *const i32,
                                tbl.d_u32_max.as_ptr() as *const u32,
                                d_qg.as_mut_ptr(),
                                (total_tokens * tbl.u0) as i32,
                                tbl.unit_cols as i32,
                                self.stream.raw(),
                            )?;
                            self.aot.moe_gather_compact_fp16(
                                d_qkv.as_ptr(),
                                tbl.idx1.as_ptr() as *const i32,
                                tbl.d_u32_max.as_ptr() as *const u32,
                                d_k.as_mut_ptr(),
                                (total_tokens * tbl.u1) as i32,
                                tbl.unit_cols as i32,
                                self.stream.raw(),
                            )?;
                            self.aot.moe_gather_compact_fp16(
                                d_qkv.as_ptr(),
                                tbl.idx2.as_ptr() as *const i32,
                                tbl.d_u32_max.as_ptr() as *const u32,
                                d_v.as_mut_ptr(),
                                (total_tokens * tbl.u2) as i32,
                                tbl.unit_cols as i32,
                                self.stream.raw(),
                            )?;
                        } else {
                            let rs = total_qkv * 2;
                            for t in 0..total_tokens {
                                let src = (d_qkv.as_ptr() as *const u8).add(t * rs);
                                self.runtime.memcpy_d2d_async(
                                    (d_qg.as_mut_ptr() as *mut u8).add(t * q_proj_cols * 2)
                                        as *mut c_void,
                                    src as *const c_void,
                                    q_proj_cols * 2,
                                    &self.stream,
                                )?;
                                self.runtime.memcpy_d2d_async(
                                    (d_k.as_mut_ptr() as *mut u8).add(t * kv_dim * 2) as *mut c_void,
                                    src.add(q_proj_cols * 2) as *const c_void,
                                    kv_dim * 2,
                                    &self.stream,
                                )?;
                                self.runtime.memcpy_d2d_async(
                                    (d_v.as_mut_ptr() as *mut u8).add(t * kv_dim * 2) as *mut c_void,
                                    src.add((q_proj_cols + kv_dim) * 2) as *const c_void,
                                    kv_dim * 2,
                                    &self.stream,
                                )?;
                            }
                        }
                        (d_qg.as_mut_ptr(), d_k.as_mut_ptr(), d_v.as_mut_ptr())
                    };

                    let (d_q_ptr, d_gate_ptr) = if w.is_gated_q {
                        let d_q = self.arena.alloc(total_tokens * q_dim * 2)?;
                        let d_gate = self.arena.alloc(total_tokens * q_dim * 2)?;
                        self.aot.qsa_split_qgate_fp16(
                            d_qg_ptr as *const c_void,
                            d_q.as_mut_ptr(),
                            d_gate.as_mut_ptr(),
                            total_tokens as i64,
                            q_h as i32,
                            hd as i32,
                            self.stream.raw(),
                        )?;
                        (d_q.as_mut_ptr(), d_gate.as_ptr())
                    } else {
                        (d_qg_ptr, std::ptr::null())
                    };

                    self.aot.qk_rmsnorm_fp16(
                        d_q_ptr,
                        w.q_norm.as_ptr(),
                        total_tokens as i64,
                        q_h as i32,
                        hd as i32,
                        eps,
                        1,
                        self.stream.raw(),
                    )?;
                    self.aot.qk_rmsnorm_fp16(
                        d_k_ptr,
                        w.k_norm.as_ptr(),
                        total_tokens as i64,
                        kv_h as i32,
                        hd as i32,
                        eps,
                        1,
                        self.stream.raw(),
                    )?;

                    if !view.d_mrope_pos_3d.is_null() && !view.d_mrope_cos_sin.is_null() {
                        let [sec_t, sec_h, sec_w] = DEFAULT_QWEN4_MROPE_SECTION;
                        self.aot.interleaved_mrope_3d_fp16(
                            d_q_ptr,
                            d_k_ptr,
                            view.d_mrope_pos_3d,
                            view.d_mrope_cos_sin,
                            total_tokens as i64,
                            q_h as i32,
                            kv_h as i32,
                            hd as i32,
                            self.meta.rotary_dim,
                            sec_t as i32,
                            sec_h as i32,
                            sec_w as i32,
                            self.stream.raw(),
                        )?;
                    } else {
                        self.aot.qsa_neox_partial_rope_fp16(
                            d_q_ptr,
                            d_k_ptr,
                            view.d_rope_positions,
                            total_tokens as i64,
                            q_h as i32,
                            kv_h as i32,
                            hd as i32,
                            self.meta.rotary_dim,
                            self.meta.rope_theta,
                            self.stream.raw(),
                        )?;
                    }

                    let kv_pool = &self.kv_pools[attn_idx];
                    let (ks, vs) = if kv_fmt == Sm75QsaKvFormat::Fp8 as i32 {
                        (w.k_scale, w.v_scale)
                    } else {
                        (1.0f32, 1.0f32)
                    };
                    self.aot.qsa_kv_quant_store(
                        d_k_ptr as *const c_void,
                        d_v_ptr as *const c_void,
                        view.d_slot_mapping,
                        kv_pool.k_cache.raw_mut_ptr(),
                        kv_pool.v_cache.raw_mut_ptr(),
                        total_tokens as i32,
                        kv_h as i32,
                        hd as i32,
                        QWEN38_PAGE_SIZE as i32,
                        kv_fmt,
                        ks,
                        vs,
                        self.stream.raw(),
                    )?;

                    let d_attn_out = self.arena.alloc(total_tokens * q_dim * 2)?;
                    let softmax_scale = 1.0f32 / (hd as f32).sqrt();
                    let stride_kv_head = kv_row_elems;
                    let stride_kv_page = (kv_h as i64) * stride_kv_head;
                    let stride_kv_block = (QWEN38_PAGE_SIZE as i64) * stride_kv_page;
                    mark!("attention_projection_kv");
                    let dcp_single_shot_mem_ok = if self.dcp > 1 {
                        total_tokens * (self.dcp * q_h) * hd * 6 <= 96 * 1024 * 1024
                    } else {
                        true
                    };

                    if !view.in_cuda_graph
                        && self.dcp <= 1
                        && hd == 256
                        && kv_fmt != Sm75QsaKvFormat::Nvfp4 as i32
                        && self.aot.has_fa2_d256_paged_prefill()
                        && (view.has_prefill
                            || view.max_seq_tokens >= 16
                            || view.max_vis > Q38_TILED_KV_CHUNK as i32)
                    {
                        // FA2 D=256 Paged Prefill (all 16 gated & ungated full-attention layers,
                        // fused FP32 sigmoid gate, LPT causal tiling, FP16/FP8 KV LUT -> 32x less KV read!).
                        let amark = self.arena.checkpoint();
                        let bt_for_fa2: *const i32 = if let Some(start) = dense_table_start {
                            view.d_block_table.add(start * view.table_width)
                        } else if let Some(em) = eager {
                            let d_bt_dense =
                                self.arena.alloc_typed::<i32>(num_seqs * view.table_width)?;
                            let row_bytes = view.table_width * 4;
                            for s in 0..num_seqs {
                                let slot = em.h_state_indices[s] as usize;
                                self.runtime.memcpy_d2d_async(
                                    (d_bt_dense.as_mut_ptr() as *mut u8).add(s * row_bytes)
                                        as *mut c_void,
                                    (view.d_block_table as *const u8).add(slot * row_bytes)
                                        as *const c_void,
                                    row_bytes,
                                    &self.stream,
                                )?;
                            }
                            d_bt_dense.as_ptr() as *const i32
                        } else {
                            view.d_block_table
                        };
                        let lpt_ws_bytes = if num_seqs > 1 {
                            sm75_fa2_d256_lpt_workspace_bytes(num_seqs, total_tokens)
                        } else {
                            0
                        };
                        let (ws_ptr, ws_bytes) = if lpt_ws_bytes > 0 {
                            let d_ws = self.arena.alloc(lpt_ws_bytes)?;
                            (d_ws.as_mut_ptr(), d_ws.len())
                        } else {
                            (std::ptr::null_mut(), 0)
                        };
                        let gate_opt = if w.is_gated_q {
                            d_gate_ptr
                        } else {
                            std::ptr::null()
                        };
                        self.aot.fa2_d256_paged_prefill_fp16(
                            d_q_ptr as *const c_void,
                            kv_pool.k_cache.as_ptr(),
                            kv_pool.v_cache.as_ptr(),
                            view.d_cu_seqlens,
                            bt_for_fa2,
                            view.d_seq_lens_kv,
                            lut_ptr,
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
                            kv_fmt,
                            1,
                            0,
                            0,
                            softmax_scale * ks,
                            vs,
                            self.stream.raw(),
                        )?;
                        self.arena.restore(amark);
                    } else if !view.in_cuda_graph
                        && self.dcp > 1
                        && hd == 256
                        && kv_fmt != Sm75QsaKvFormat::Nvfp4 as i32
                        && self.aot.has_fa2_d256_paged_prefill_lse()
                        && dcp_single_shot_mem_ok
                        && (view.has_prefill
                            || view.max_seq_tokens >= 16
                            || view.max_vis > Q38_TILED_KV_CHUNK as i32)
                    {
                        // F05: FA2 D=256 Paged Prefill with DCP=2/4 LSE merge (`15.93x` speedup on
                        // Qwen3.8-FP8 with DCP=2/4!): Q-head P2P AllGather -> `fa2_d256_paged_prefill_lse_fp16`
                        // (FP32 output + natural-log LSE `is_lse_base_on_e=1`) -> `dcp_direct_a2a_lse_reduce_gated_fp16`.
                        let amark = self.arena.checkpoint();
                        let dcp_ws = self.dcp_ws.as_ref().unwrap();
                        let total_dcp_heads = self.dcp * q_h;
                        let dcp_q_dim = total_dcp_heads * hd;
                        let d_q_all = self.arena.alloc(total_tokens * dcp_q_dim * 2)?;
                        let d_dcp_partial_out =
                            self.arena.alloc_typed::<f32>(total_tokens * dcp_q_dim)?;
                        let d_dcp_partial_lse =
                            self.arena.alloc_typed::<f32>(total_tokens * total_dcp_heads)?;

                        // 1. Direct UVA Q-head P2P AllGather across the DCP group.
                        let mut ag_off = 0usize;
                        while ag_off < total_tokens {
                            let ct = (total_tokens - ag_off).min(dcp_ws.max_tokens);
                            let in_chunk = (d_q_ptr as *const u8).add(ag_off * q_dim * 2)
                                as *const c_void;
                            let out_chunk = (d_q_all.as_mut_ptr() as *mut u8)
                                .add(ag_off * dcp_q_dim * 2)
                                as *mut c_void;
                            self.aot.p2p_allgather_fp16(
                                in_chunk,
                                out_chunk,
                                dcp_ws.peer_q_buf_ptrs.as_ptr() as *const u64,
                                dcp_ws.peer_q_flag_ptrs.as_ptr() as *const u64,
                                dcp_ws.q_staging.raw_mut_ptr(),
                                dcp_ws.q_flags.raw_mut_ptr() as *mut u32,
                                dcp_ws.q_epoch.raw_mut_ptr() as *mut u64,
                                ct as i64,
                                q_dim as i32,
                                self.dcp as i32,
                                self.dcp_rank as i32,
                                self.stream.raw(),
                            )?;
                            ag_off += ct;
                        }

                        mark!("dcp_gather");
                        // 2. Compact block_table to dense [num_seqs, table_width] when slots != 0..num_seqs.
                        let bt_for_fa2: *const i32 = if let Some(start) = dense_table_start {
                            view.d_block_table.add(start * view.table_width)
                        } else if let Some(em) = eager {
                            let d_bt_dense =
                                self.arena.alloc_typed::<i32>(num_seqs * view.table_width)?;
                            let row_bytes = view.table_width * 4;
                            for s in 0..num_seqs {
                                let slot = em.h_state_indices[s] as usize;
                                self.runtime.memcpy_d2d_async(
                                    (d_bt_dense.as_mut_ptr() as *mut u8).add(s * row_bytes)
                                        as *mut c_void,
                                    (view.d_block_table as *const u8).add(slot * row_bytes)
                                        as *const c_void,
                                    row_bytes,
                                    &self.stream,
                                )?;
                            }
                            d_bt_dense.as_ptr() as *const i32
                        } else {
                            view.d_block_table
                        };
                        let lpt_ws_bytes = if num_seqs > 1 {
                            sm75_fa2_d256_lpt_workspace_bytes(num_seqs, total_tokens)
                        } else {
                            0
                        };
                        let (ws_ptr, ws_bytes) = if lpt_ws_bytes > 0 {
                            let d_ws = self.arena.alloc(lpt_ws_bytes)?;
                            (d_ws.as_mut_ptr(), d_ws.len())
                        } else {
                            (std::ptr::null_mut(), 0)
                        };

                        // 3. FA2 D=256 paged prefill with per-token DCP visibility lens -> FP32 + natural-log LSE.
                        self.aot.fa2_d256_paged_prefill_lse_fp16(
                            d_q_all.as_ptr(),
                            kv_pool.k_cache.as_ptr(),
                            kv_pool.v_cache.as_ptr(),
                            view.d_cu_seqlens,
                            bt_for_fa2,
                            view.d_seq_lens_kv,
                            view.d_token_vis_lens,
                            lut_ptr,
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
                            kv_fmt,
                            1,
                            1, // output_is_fp32 = 1 for exact DCP LSE merge
                            softmax_scale * ks,
                            vs,
                            self.stream.raw(),
                        )?;

                        mark!("fa2_dcp");
                        // 4. Direct UVA DCP FP32 LSE All-to-All Reduce (base-e LSE!) + optional sigmoid gate -> FP16.
                        let gate_mode = if w.is_gated_q { 0i32 } else { -1i32 };
                        let mut dcp_off = 0usize;
                        while dcp_off < total_tokens {
                            let ct = (total_tokens - dcp_off).min(dcp_ws.max_tokens);
                            let po_ptr = (d_dcp_partial_out.as_ptr() as *const f32)
                                .add(dcp_off * dcp_q_dim);
                            let pl_ptr = (d_dcp_partial_lse.as_ptr() as *const f32)
                                .add(dcp_off * total_dcp_heads);
                            let gate_chunk = if w.is_gated_q {
                                (d_gate_ptr as *const u8).add(dcp_off * q_dim * 2) as *const c_void
                            } else {
                                std::ptr::null()
                            };
                            let out_chunk = (d_attn_out.as_mut_ptr() as *mut u8)
                                .add(dcp_off * q_dim * 2)
                                as *mut c_void;
                            let mut dcp_args = dcp_ws.build_lse_reduce_args(
                                po_ptr,
                                pl_ptr,
                                std::ptr::null_mut(),
                                ct,
                                total_dcp_heads,
                            );
                            // CRITICAL (F05): `sm75_fa2_d256_paged_prefill_lse_fp16` outputs natural-log LSE!
                            dcp_args.is_lse_base_on_e = 1;
                            self.aot.dcp_direct_a2a_lse_reduce_gated_fp16(
                                &dcp_args,
                                gate_chunk,
                                out_chunk,
                                gate_mode,
                                self.stream.raw(),
                            )?;
                            dcp_off += ct;
                        }
                        mark!("dcp_reduce");
                        self.arena.restore(amark);
                    } else if self.dcp <= 1
                        && !w.is_gated_q
                        && kv_fmt != Sm75QsaKvFormat::Nvfp4 as i32
                        && (vs - 1.0f32).abs() < 1e-6
                        && (!view.in_cuda_graph
                            || eager.is_some_and(|em| {
                                (0..num_seqs).all(|s| em.h_state_indices[s] as usize == s)
                            }))
                    {
                        // Ungated DCP=1 FP16/FP8 full causal paged FlashAttention-2 (supports up to 262K).
                        // G08: Compact `view.d_block_table` into dense `d_bt_dense` when slots != 0..num_seqs!
                        let amark = self.arena.checkpoint();
                        let bt_for_fa: *const i32 = if let Some(start) = dense_table_start {
                            view.d_block_table.add(start * view.table_width)
                        } else if let Some(em) = eager {
                            let d_bt_dense =
                                self.arena.alloc_typed::<i32>(num_seqs * view.table_width)?;
                            let row_bytes = view.table_width * 4;
                            for s in 0..num_seqs {
                                let slot = em.h_state_indices[s] as usize;
                                self.runtime.memcpy_d2d_async(
                                    (d_bt_dense.as_mut_ptr() as *mut u8).add(s * row_bytes)
                                        as *mut c_void,
                                    (view.d_block_table as *const u8).add(slot * row_bytes)
                                        as *const c_void,
                                    row_bytes,
                                    &self.stream,
                                )?;
                            }
                            d_bt_dense.as_ptr() as *const i32
                        } else {
                            view.d_block_table
                        };
                        let ws_bytes = (total_tokens * q_h * 32).max(64 * 1024);
                        let d_fa_ws = self.arena.alloc(ws_bytes)?;
                        let fa_args = Sm75FlashAttnArgs {
                            q: d_q_ptr as *const c_void,
                            k: kv_pool.k_cache.as_ptr(),
                            v: kv_pool.v_cache.as_ptr(),
                            cu_seqlens_q: view.d_cu_seqlens,
                            cu_seqlens_kv: std::ptr::null(),
                            block_table: bt_for_fa,
                            seq_lens_kv: view.d_seq_lens_kv,
                            kv_lut: lut_ptr,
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
                            kv_dtype: kv_fmt,
                            mode: Sm75FlashAttnMode::CausalPaged as i32,
                            softmax_scale: softmax_scale * ks,
                        };
                        self.aot.flash_attn_forward(&fa_args, self.stream.raw())?;
                        self.arena.restore(amark);
                    } else if view.max_vis <= Q38_TILED_KV_CHUNK as i32
                        && (total_tokens * (view.max_vis as usize + 1) * 4) <= 64 * 1024 * 1024
                        && (view.in_cuda_graph || dcp_single_shot_mem_ok)
                    {
                        // Fast single-shot SM75 WMMA paged attention (100% CUDA Graph safe,
                        // supports FP16 / FP8 / NVFP4 + fused FP32 sigmoid gate + Direct UVA DCP2/4!).
                        // `view.max_vis` is rank-invariant (`dcp_max_vis` or static graph tier),
                        // ensuring all DCP ranks enter identical branches & P2P chunk counts.
                        let amark = self.arena.checkpoint();
                        let sel_w = view.max_vis.max(1);
                        let d_idx =
                            self.arena.alloc_typed::<i32>(total_tokens * (sel_w as usize + 1))?;
                        self.aot.qsa_persistent_topk(
                            d_q_ptr as *const f32,
                            view.d_token_vis_lens,
                            d_idx.as_mut_ptr() as *mut i32,
                            total_tokens as i32,
                            sel_w,
                            sel_w,
                            self.stream.raw(),
                        )?;
                        let num_tiles = ((sel_w as usize) + 31) / 32;
                        let num_splits = if total_tokens <= 8 && num_tiles >= 4 {
                            (num_tiles / 2).clamp(1, 32)
                        } else {
                            1
                        };
                        if self.dcp > 1 {
                            let dcp_ws = self.dcp_ws.as_ref().unwrap();
                            let total_dcp_heads = self.dcp * q_h;
                            let dcp_q_dim = total_dcp_heads * hd;
                            let d_q_all = self.arena.alloc(total_tokens * dcp_q_dim * 2)?;
                            let d_dcp_partial_out =
                                self.arena.alloc_typed::<f32>(total_tokens * dcp_q_dim)?;
                            let d_dcp_partial_lse =
                                self.arena.alloc_typed::<f32>(total_tokens * total_dcp_heads)?;

                            // 1. Direct UVA Q-head P2P AllGather across the DCP group.
                            let mut ag_off = 0usize;
                            while ag_off < total_tokens {
                                let ct = (total_tokens - ag_off).min(dcp_ws.max_tokens);
                                let in_chunk = (d_q_ptr as *const u8).add(ag_off * q_dim * 2)
                                    as *const c_void;
                                let out_chunk = (d_q_all.as_mut_ptr() as *mut u8)
                                    .add(ag_off * dcp_q_dim * 2)
                                    as *mut c_void;
                                self.aot.p2p_allgather_fp16(
                                    in_chunk,
                                    out_chunk,
                                    dcp_ws.peer_q_buf_ptrs.as_ptr() as *const u64,
                                    dcp_ws.peer_q_flag_ptrs.as_ptr() as *const u64,
                                    dcp_ws.q_staging.raw_mut_ptr(),
                                    dcp_ws.q_flags.raw_mut_ptr() as *mut u32,
                                    dcp_ws.q_epoch.raw_mut_ptr() as *mut u64,
                                    ct as i64,
                                    q_dim as i32,
                                    self.dcp as i32,
                                    self.dcp_rank as i32,
                                    self.stream.raw(),
                                )?;
                                ag_off += ct;
                            }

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
                                    lut: lut_ptr,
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
                                    num_blocks: self.num_kv_blocks as i32,
                                    num_requests: self.max_seq_slots as i32,
                                    sel_width: sel_w,
                                    page_size: QWEN38_PAGE_SIZE as i32,
                                    table_width: view.table_width as i32,
                                    kv_heads: kv_h as i32,
                                    heads: total_dcp_heads as i32,
                                    num_splits: 1,
                                    kv_format: kv_fmt,
                                    return_lse: 1,
                                };
                                self.aot.qsa_paged_wmma(&qsa_args, self.stream.raw())?;
                            } else {
                                let d_part_out = self
                                    .arena
                                    .alloc_typed::<f32>(num_splits * total_tokens * dcp_q_dim)?;
                                let d_part_lse = self.arena.alloc_typed::<f32>(
                                    num_splits * total_tokens * total_dcp_heads,
                                )?;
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
                                    lut: lut_ptr,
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
                                    num_blocks: self.num_kv_blocks as i32,
                                    num_requests: self.max_seq_slots as i32,
                                    sel_width: sel_w,
                                    page_size: QWEN38_PAGE_SIZE as i32,
                                    table_width: view.table_width as i32,
                                    kv_heads: kv_h as i32,
                                    heads: total_dcp_heads as i32,
                                    num_splits: num_splits as i32,
                                    kv_format: kv_fmt,
                                    return_lse: 1,
                                };
                                self.aot.qsa_paged_wmma(&qsa_args, self.stream.raw())?;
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
                                self.aot.qsa_merge_splitk(&merge_args, self.stream.raw())?;
                            }

                            // 3. Fused Direct UVA DCP FP32 LSE All-to-All Reduce + optional sigmoid gate -> FP16.
                            let gate_mode = if w.is_gated_q { 0i32 } else { -1i32 };
                            let mut dcp_off = 0usize;
                            while dcp_off < total_tokens {
                                let ct = (total_tokens - dcp_off).min(dcp_ws.max_tokens);
                                let po_ptr = (d_dcp_partial_out.as_ptr() as *const f32)
                                    .add(dcp_off * dcp_q_dim);
                                let pl_ptr = (d_dcp_partial_lse.as_ptr() as *const f32)
                                    .add(dcp_off * total_dcp_heads);
                                let gate_chunk = if w.is_gated_q {
                                    (d_gate_ptr as *const u8).add(dcp_off * q_dim * 2)
                                        as *const c_void
                                } else {
                                    std::ptr::null()
                                };
                                let out_chunk = (d_attn_out.as_mut_ptr() as *mut u8)
                                    .add(dcp_off * q_dim * 2)
                                    as *mut c_void;
                                let dcp_args = dcp_ws.build_lse_reduce_args(
                                    po_ptr,
                                    pl_ptr,
                                    std::ptr::null_mut(),
                                    ct,
                                    total_dcp_heads,
                                );
                                self.aot.dcp_direct_a2a_lse_reduce_gated_fp16(
                                    &dcp_args,
                                    gate_chunk,
                                    out_chunk,
                                    gate_mode,
                                    self.stream.raw(),
                                )?;
                                dcp_off += ct;
                            }
                        } else {
                            let eff_gate = if w.is_gated_q {
                                d_gate_ptr
                            } else {
                                self.unit_gate_buf.as_ptr()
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
                                    lut: lut_ptr,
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
                                    num_blocks: self.num_kv_blocks as i32,
                                    num_requests: self.max_seq_slots as i32,
                                    sel_width: sel_w,
                                    page_size: QWEN38_PAGE_SIZE as i32,
                                    table_width: view.table_width as i32,
                                    kv_heads: kv_h as i32,
                                    heads: q_h as i32,
                                    num_splits: 1,
                                    kv_format: kv_fmt,
                                    return_lse: 0,
                                };
                                self.aot.qsa_paged_wmma(&qsa_args, self.stream.raw())?;
                            } else {
                                let d_part_out = self
                                    .arena
                                    .alloc_typed::<f32>(num_splits * total_tokens * q_dim)?;
                                let d_part_lse = self
                                    .arena
                                    .alloc_typed::<f32>(num_splits * total_tokens * q_h)?;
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
                                    lut: lut_ptr,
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
                                    num_blocks: self.num_kv_blocks as i32,
                                    num_requests: self.max_seq_slots as i32,
                                    sel_width: sel_w,
                                    page_size: QWEN38_PAGE_SIZE as i32,
                                    table_width: view.table_width as i32,
                                    kv_heads: kv_h as i32,
                                    heads: q_h as i32,
                                    num_splits: num_splits as i32,
                                    kv_format: kv_fmt,
                                    return_lse: 0,
                                };
                                self.aot.qsa_paged_wmma(&qsa_args, self.stream.raw())?;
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
                                self.aot.qsa_merge_splitk(&merge_args, self.stream.raw())?;
                            }
                        }
                        self.arena.restore(amark);
                    } else {
                        // Ultra-long context tiled WMMA FlashAttention (up to 262,144 tokens = 64 x 4096)
                        // supporting FP16, FP8, NVFP4 KV caches + exact FP32 sigmoid gate + Direct UVA DCP2/4!
                        let em = eager.expect("eager meta required for >4K tiled attention");
                        let amark = self.arena.checkpoint();
                        let eff_heads = if self.dcp > 1 { self.dcp * q_h } else { q_h };
                        let eff_q_dim = eff_heads * hd;
                        let num_kv_chunks =
                            (view.max_vis.max(1) as usize).div_ceil(Q38_TILED_KV_CHUNK).min(64);
                        let d_chunk_idx = self
                            .arena
                            .alloc_typed::<i32>(Q38_TILED_Q_CHUNK * (Q38_TILED_KV_CHUNK + 1))?;
                        let d_part_out = self.arena.alloc_typed::<f32>(
                            num_kv_chunks * Q38_TILED_Q_CHUNK * eff_q_dim,
                        )?;
                        let d_part_lse = self.arena.alloc_typed::<f32>(
                            num_kv_chunks * Q38_TILED_Q_CHUNK * eff_heads,
                        )?;
                        let d_dcp_q_tile = if self.dcp > 1 {
                            Some(self.arena.alloc(Q38_TILED_Q_CHUNK * eff_q_dim * 2)?)
                        } else {
                            None
                        };
                        let d_dcp_merged_out = if self.dcp > 1 {
                            Some(
                                self.arena
                                    .alloc_typed::<f32>(Q38_TILED_Q_CHUNK * eff_q_dim)?,
                            )
                        } else {
                            None
                        };
                        let d_dcp_merged_lse = if self.dcp > 1 {
                            Some(
                                self.arena
                                    .alloc_typed::<f32>(Q38_TILED_Q_CHUNK * eff_heads)?,
                            )
                        } else {
                            None
                        };
                        let mut h_idx_chunk =
                            vec![-1i32; Q38_TILED_Q_CHUNK * (Q38_TILED_KV_CHUNK + 1)];

                        let mut q_off = 0usize;
                        while q_off < total_tokens {
                            let q_ct = (total_tokens - q_off).min(Q38_TILED_Q_CHUNK);
                            let q_sub = (d_q_ptr as *const u8).add(q_off * q_dim * 2) as *const c_void;
                            let out_sub = (d_attn_out.as_mut_ptr() as *mut u8)
                                .add(q_off * q_dim * 2)
                                as *mut c_void;
                            let gate_sub = if w.is_gated_q {
                                (d_gate_ptr as *const u8).add(q_off * q_dim * 2) as *const c_void
                            } else if self.dcp > 1 {
                                std::ptr::null()
                            } else {
                                self.unit_gate_buf.as_ptr()
                            };
                            let t2r_sub = view.d_token_to_req.add(q_off);

                            let q_tile_ptr = if self.dcp > 1 {
                                let dcp_ws = self.dcp_ws.as_ref().unwrap();
                                let q_all_buf = d_dcp_q_tile.as_ref().unwrap();
                                self.aot.p2p_allgather_fp16(
                                    q_sub,
                                    q_all_buf.as_mut_ptr(),
                                    dcp_ws.peer_q_buf_ptrs.as_ptr() as *const u64,
                                    dcp_ws.peer_q_flag_ptrs.as_ptr() as *const u64,
                                    dcp_ws.q_staging.raw_mut_ptr(),
                                    dcp_ws.q_flags.raw_mut_ptr() as *mut u32,
                                    dcp_ws.q_epoch.raw_mut_ptr() as *mut u64,
                                    q_ct as i64,
                                    q_dim as i32,
                                    self.dcp as i32,
                                    self.dcp_rank as i32,
                                    self.stream.raw(),
                                )?;
                                q_all_buf.as_ptr()
                            } else {
                                q_sub
                            };

                            let mut max_vis_chunk = 1usize;
                            for r in 0..q_ct {
                                max_vis_chunk =
                                    max_vis_chunk.max(em.h_token_vis_lens[q_off + r].max(1) as usize);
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
                                self.runtime.memcpy_h2d_async(
                                    d_chunk_idx.as_mut_ptr(),
                                    bytemuck::cast_slice(&h_idx_chunk[..upload_len]),
                                    &self.stream,
                                )?;

                                let part_o_c = (d_part_out.as_mut_ptr() as *mut f32)
                                    .add(c * q_ct * eff_q_dim)
                                    as *mut c_void;
                                let part_l_c = (d_part_lse.as_mut_ptr() as *mut f32)
                                    .add(c * q_ct * eff_heads)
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
                                    lut: lut_ptr,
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
                                    num_blocks: self.num_kv_blocks as i32,
                                    num_requests: self.max_seq_slots as i32,
                                    sel_width: sel_w as i32,
                                    page_size: QWEN38_PAGE_SIZE as i32,
                                    table_width: view.table_width as i32,
                                    kv_heads: kv_h as i32,
                                    heads: eff_heads as i32,
                                    num_splits: 1,
                                    kv_format: kv_fmt,
                                    return_lse: 1,
                                };
                                self.aot.qsa_paged_wmma(&qsa_args, self.stream.raw())?;
                            }

                            if self.dcp > 1 {
                                let dcp_ws = self.dcp_ws.as_ref().unwrap();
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
                                self.aot.qsa_merge_splitk(&merge_args, self.stream.raw())?;

                                let dcp_args = dcp_ws.build_lse_reduce_args(
                                    merged_o.as_ptr() as *const f32,
                                    merged_l.as_ptr() as *const f32,
                                    std::ptr::null_mut(),
                                    q_ct,
                                    eff_heads,
                                );
                                let gate_mode = if w.is_gated_q { 0i32 } else { -1i32 };
                                self.aot.dcp_direct_a2a_lse_reduce_gated_fp16(
                                    &dcp_args,
                                    gate_sub,
                                    out_sub,
                                    gate_mode,
                                    self.stream.raw(),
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
                                self.aot.qsa_merge_splitk(&merge_args, self.stream.raw())?;
                            }
                            q_off += q_ct;
                        }
                        self.arena.restore(amark);
                    }

                    mark!("attention_remaining");
                    q38_dispatch_linear(
                        &self.runtime,
                        &self.aot,
                        cublas,
                        &self.stream,
                        &mut self.arena,
                        &self.int8_act_scratch,
                        self.num_sms,
                        self.decode_w8a8,
                        humming_locks,
                        total_tokens,
                        h,
                        q_dim,
                        d_attn_out.as_ptr(),
                        &w.o_proj,
                        d_local_out.as_mut_ptr(),
                    )?;
                    mark!("attention_output");
                }
            }
            self.arena.restore(mix_mark);

            // AllReduce + Residual Add + Post-Attention RMSNorm.
            self.tp_allreduce_add_rmsnorm(
                d_local_out.as_ptr(),
                d_residual.as_mut_ptr(),
                self.layers[layer_idx].post_attention_layernorm.as_ptr(),
                d_normed.as_mut_ptr(),
                total_tokens,
                h,
                view.in_cuda_graph,
                profiling,
            )?;

            mark!("tp_post_attention");
            // --- B. Dense SwiGLU MLP (NVFP4 on Qwen3.8-NVFP4, Humming INT8 / W8A16 on FP8) ---
            let mlp_mark = self.arena.checkpoint();
            let mlp = &self.layers[layer_idx].mlp;
            let inter = self.inter_local;
            let d_gate_up = self.arena.alloc(total_tokens * (2 * inter) * 2)?;
            q38_dispatch_linear(
                &self.runtime,
                &self.aot,
                cublas,
                &self.stream,
                &mut self.arena,
                &self.int8_act_scratch,
                self.num_sms,
                self.decode_w8a8,
                humming_locks,
                total_tokens,
                2 * inter,
                h,
                d_normed.as_ptr(),
                &mlp.gate_up_proj,
                d_gate_up.as_mut_ptr(),
            )?;

            let tc_min_m = transposed_tc_int8_min_m(self.decode_w8a8);
            let use_fused_int8_down = (total_tokens > 8
                || self.decode_w8a8
                || (total_tokens >= tc_min_m
                    && total_tokens <= 8
                    && self.aot.has_transposed_tc_gemm()))
                && (inter % INT8_GROUP_SIZE) == 0;
            if let (true, Some(down_flat)) = (use_fused_int8_down, mlp.down_proj.as_int8_flat()) {
                let chunk_m = q38_int8_chunk_rows(self.int8_act_scratch.cap_elems, inter);
                if chunk_m > 0 {
                    let q_ptr = self.int8_act_scratch.q_buf.raw_mut_ptr() as *mut i8;
                    let s_ptr = self.int8_act_scratch.s_buf.raw_mut_ptr() as *mut f32;
                    let mut m_off = 0usize;
                    while m_off < total_tokens {
                        let cm = (total_tokens - m_off).min(chunk_m);
                        let gu_c = (d_gate_up.as_ptr() as *const u8)
                            .add(m_off * (2 * inter) * 2)
                            as *const c_void;
                        let out_c = (d_local_out.as_mut_ptr() as *mut u8)
                            .add(m_off * h * 2)
                            as *mut c_void;
                        self.aot.silu_mul_to_int8_g128(
                            gu_c,
                            q_ptr,
                            s_ptr,
                            cm as i32,
                            inter as i32,
                            self.stream.raw(),
                        )?;
                        let mut dispatched_tc = false;
                        if cm >= tc_min_m
                            && cm <= 8
                            && self.aot.has_transposed_tc_gemm()
                            && (!down_flat.bs_is_humming_layout || (h % 64) == 0)
                        {
                            match self.aot.transposed_tc_gemm_int8_g128_m2_8(
                                q_ptr as *const i8,
                                s_ptr as *const f32,
                                down_flat.qweight_flat.as_ptr() as *const i8,
                                down_flat.w_scale.as_ptr() as *const f32,
                                out_c,
                                cm as i32,
                                h as i32,
                                inter as i32,
                                i32::from(down_flat.bs_is_humming_layout),
                                self.stream.raw(),
                            ) {
                                Ok(()) => dispatched_tc = true,
                                Err(Sm75Error::AotKernel {
                                    status: SM75_ERR_UNSUPPORTED,
                                    ..
                                }) => {}
                                Err(err) => return Err(err),
                            }
                        }
                        if !dispatched_tc {
                            dispatch_w8a8_int8_weight(
                                &self.aot,
                                &self.stream,
                                self.num_sms,
                                sk_locks_for_m(humming_locks, cm),
                                cm,
                                h,
                                inter,
                                q_ptr as *const i8,
                                s_ptr as *const f32,
                                down_flat,
                                out_c,
                            )?;
                        }
                        m_off += cm;
                    }
                } else {
                    let d_act_q = self.arena.alloc((total_tokens * inter).max(16))?;
                    let d_act_s = self
                        .arena
                        .alloc_typed::<f32>((total_tokens * (inter / INT8_GROUP_SIZE)).max(1))?;
                    self.aot.silu_mul_to_int8_g128(
                        d_gate_up.as_ptr(),
                        d_act_q.as_mut_ptr() as *mut i8,
                        d_act_s.as_mut_ptr() as *mut f32,
                        total_tokens as i32,
                        inter as i32,
                        self.stream.raw(),
                    )?;
                    let mut dispatched_tc = false;
                    if total_tokens >= tc_min_m
                        && total_tokens <= 8
                        && self.aot.has_transposed_tc_gemm()
                        && (!down_flat.bs_is_humming_layout || (h % 64) == 0)
                    {
                        match self.aot.transposed_tc_gemm_int8_g128_m2_8(
                            d_act_q.as_ptr() as *const i8,
                            d_act_s.as_ptr() as *const f32,
                            down_flat.qweight_flat.as_ptr() as *const i8,
                            down_flat.w_scale.as_ptr() as *const f32,
                            d_local_out.as_mut_ptr(),
                            total_tokens as i32,
                            h as i32,
                            inter as i32,
                            i32::from(down_flat.bs_is_humming_layout),
                            self.stream.raw(),
                        ) {
                            Ok(()) => dispatched_tc = true,
                            Err(Sm75Error::AotKernel {
                                status: SM75_ERR_UNSUPPORTED,
                                ..
                            }) => {}
                            Err(err) => return Err(err),
                        }
                    }
                    if !dispatched_tc {
                        dispatch_w8a8_int8_weight(
                            &self.aot,
                            &self.stream,
                            self.num_sms,
                            sk_locks_for_m(humming_locks, total_tokens),
                            total_tokens,
                            h,
                            inter,
                            d_act_q.as_ptr() as *const i8,
                            d_act_s.as_ptr() as *const f32,
                            down_flat,
                            d_local_out.as_mut_ptr(),
                        )?;
                    }
                }
            } else {
                let d_act = self.arena.alloc(total_tokens * inter * 2)?;
                self.aot.silu_and_mul_fp16(
                    d_gate_up.as_ptr(),
                    d_act.as_mut_ptr(),
                    total_tokens as i64,
                    inter as i32,
                    self.stream.raw(),
                )?;
                q38_dispatch_linear(
                    &self.runtime,
                    &self.aot,
                    cublas,
                    &self.stream,
                    &mut self.arena,
                    &self.int8_act_scratch,
                    self.num_sms,
                    self.decode_w8a8,
                    humming_locks,
                    total_tokens,
                    h,
                    inter,
                    d_act.as_ptr(),
                    &mlp.down_proj,
                    d_local_out.as_mut_ptr(),
                )?;
            }
            mark!("mlp");
            self.arena.restore(mlp_mark);

            // AllReduce + Residual Add + Next Layer Input RMSNorm (or Final RMSNorm on layer 63).
            let next_norm_ptr = if layer_idx + 1 < num_layers {
                self.layers[layer_idx + 1].input_layernorm.as_ptr()
            } else {
                self.final_norm.as_ptr()
            };
            self.tp_allreduce_add_rmsnorm(
                d_local_out.as_ptr(),
                d_residual.as_mut_ptr(),
                next_norm_ptr,
                d_normed.as_mut_ptr(),
                total_tokens,
                h,
                view.in_cuda_graph,
                profiling,
            )?;
            mark!("tp_post_mlp");
            normed_int8_ready = false;

            // Capture DSpark-7 5-layer auxiliary hidden states `[T, 5, H]` at [5, 19, 33, 47, 61].
            if !view.d_dspark_aux.is_null()
                && dspark_tap_idx < QWEN38_AUX_TARGET_LAYERS.len()
                && layer_idx == QWEN38_AUX_TARGET_LAYERS[dspark_tap_idx] as usize
            {
                self.aot.copy_strided_rows_fp16(
                    d_residual.as_ptr(),
                    view.d_dspark_aux,
                    total_tokens as i64,
                    h as i32,
                    (5 * h) as i32,
                    (dspark_tap_idx * h) as i32,
                    self.stream.raw(),
                )?;
                dspark_tap_idx += 1;
            }
        }

        if profiling {
            let phases = self.prefill_profile.as_ref().unwrap().finish()?;
            tracing::info!(
                total_tokens, num_seqs, max_vis = view.max_vis, dcp = self.dcp,
                phase_calls_ms = ?phases, "Qwen3.8 prefill CUDA profile"
            );
        }

        // Capture last-layer post-final-norm hidden `[T, H]` for MTP3/4.
        if !view.d_mtp_hidden.is_null() {
            self.runtime.memcpy_d2d_async(
                view.d_mtp_hidden,
                d_normed.as_ptr(),
                total_tokens * h * 2,
                &self.stream,
            )?;
        }

        // 2. Vocab-Parallel `lm_head` + GPU argmax / top-K / repetition penalty / optional LSE.
        if !view.compute_lm_head {
            return Ok(());
        }
        let lm_mark = self.arena.checkpoint();
        let (lm_in_ptr, lm_rows) = if view.lm_head_all_rows {
            (d_normed.as_ptr(), total_tokens)
        } else {
            let em = eager.expect("eager meta required for last-token lm_head gather");
            let d_last = self.arena.alloc(num_seqs * h * 2)?;
            for s in 0..num_seqs {
                let last_row = (em.h_cu_seqlens[s + 1] - 1).max(0) as usize;
                self.runtime.memcpy_d2d_async(
                    (d_last.as_mut_ptr() as *mut u8).add(s * h * 2) as *mut c_void,
                    (d_normed.as_ptr() as *const u8).add(last_row * h * 2) as *const c_void,
                    h * 2,
                    &self.stream,
                )?;
            }
            (d_last.as_ptr(), num_seqs)
        };

        let d_logits = self.arena.alloc(lm_rows * self.vocab_local * 2)?;
        q38_dispatch_linear(
            &self.runtime,
            &self.aot,
            cublas,
            &self.stream,
            &mut self.arena,
            &self.int8_act_scratch,
            self.num_sms,
            self.decode_w8a8,
            humming_locks,
            lm_rows,
            self.vocab_local,
            h,
            lm_in_ptr,
            &self.lm_head_tp,
            d_logits.as_mut_ptr(),
        )?;

        // Apply per-step GrammarMaskHook bitmask to local FP16 logits prior to argmax/top-K/LSE.
        if !view.in_cuda_graph {
            if let Some(ref hook) = self.grammar_mask_hook {
                if hook.has_any_mask() {
                    let row_bytes = self.vocab_local * 2;
                    let mut h_row = vec![0u16; self.vocab_local];
                    let mut synced = false;
                    for r in 0..lm_rows {
                        let s_idx = if view.lm_head_all_rows {
                            if let Some(em) = eager {
                                (0..num_seqs)
                                    .rev()
                                    .find(|&s| (em.h_cu_seqlens[s] as usize) <= r)
                                    .unwrap_or(0)
                            } else {
                                r.min(num_seqs.saturating_sub(1))
                            }
                        } else {
                            r.min(num_seqs.saturating_sub(1))
                        };
                        if hook.slot_mask(s_idx).is_some() {
                            if !synced {
                                self.stream.synchronize()?;
                                synced = true;
                            }
                            let row_dev = (d_logits.as_mut_ptr() as *mut u8).add(r * row_bytes);
                            self.runtime.memcpy_d2h_async(
                                bytemuck::cast_slice_mut(&mut h_row),
                                row_dev as *const c_void,
                                &self.stream,
                            )?;
                            self.stream.synchronize()?;
                            q38_apply_grammar_mask_f16_shard(
                                hook,
                                s_idx,
                                self.vocab_offset,
                                &mut h_row,
                            );
                            self.runtime.memcpy_h2d_async(
                                row_dev as *mut c_void,
                                bytemuck::cast_slice(&h_row),
                                &self.stream,
                            )?;
                        }
                    }
                }
            }
        }

        if !view.d_penalty_token_ids.is_null() && view.max_penalty_len > 0 {
            self.aot.apply_rep_penalty_and_sample_fp16(
                d_logits.as_mut_ptr(),
                view.d_penalty_token_ids,
                view.d_penalty_lens,
                view.d_rep_penalties,
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                view.d_out_ids,
                view.d_out_vals,
                view.d_out_topk_ids,
                view.d_out_topk_vals,
                lm_rows as i32,
                self.vocab_local as i32,
                self.vocab_offset as i32,
                view.max_penalty_len,
                if view.use_topk_extract {
                    view.extract_k as i32
                } else {
                    0
                },
                self.stream.raw(),
            )?;
        } else if view.use_topk_extract {
            self.aot.topk_vocab_fp16(
                d_logits.as_ptr(),
                view.d_out_topk_ids,
                view.d_out_topk_vals,
                lm_rows as i32,
                self.vocab_local as i32,
                self.vocab_offset as i32,
                view.extract_k as i32,
                self.stream.raw(),
            )?;
        } else {
            self.aot.argmax_with_val_fp16(
                d_logits.as_ptr(),
                view.d_out_ids,
                view.d_out_vals,
                lm_rows as i32,
                self.vocab_local as i32,
                self.vocab_offset as i32,
                self.stream.raw(),
            )?;
        }

        if view.compute_lse && !view.d_lse_max.is_null() && !view.d_lse_sum_exp.is_null() {
            self.aot.vocab_row_lse_fp16(
                d_logits.as_ptr(),
                view.d_lse_max,
                view.d_lse_sum_exp,
                lm_rows as i32,
                self.vocab_local as i32,
                self.stream.raw(),
            )?;
        }
        self.arena.restore(lm_mark);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn finalize_and_propose(
        &mut self,
        plan: &StepPlan,
        state_indices: &[usize],
        row_offsets: &[usize],
        start_positions: &[u32],
        lm_rows: usize,
        lm_head_all_rows: bool,
        use_topk_extract: bool,
        extract_k: usize,
        h_out_ids: &[i32],
        h_out_vals: &[f32],
        h_topk_ids: &[i32],
        h_topk_vals: &[f32],
        h_lse_max: &[f32],
        h_lse_sum: &[f32],
        d_dspark_aux: *const c_void,
        d_mtp_hidden: *const c_void,
    ) -> Result<ForwardOutput> {
        let num_seqs = plan.sequences.len();
        let any_logprobs = plan.sequences.iter().any(|s| s.sampling.logprobs);
        let global_log_z = if any_logprobs && !h_lse_max.is_empty() {
            self.tp_sync
                .reduce_vocab_lse_batch(self.rank as u32, h_lse_max, h_lse_sum)
        } else {
            Vec::new()
        };

        let (row_tokens, merged_topk_ids, merged_topk_vals) = if use_topk_extract {
            let local_u32: Vec<u32> = h_topk_ids.iter().map(|&id| id.max(0) as u32).collect();
            let (m_ids, m_vals) = self.tp_sync.merge_vocab_topk_batch(
                self.rank as u32,
                &local_u32,
                h_topk_vals,
                lm_rows,
                extract_k,
            );
            let mut toks = Vec::with_capacity(lm_rows);
            for r in 0..lm_rows {
                let s_idx = if lm_head_all_rows {
                    row_offsets
                        .iter()
                        .rposition(|&off| off <= r)
                        .unwrap_or(0)
                } else {
                    r.min(num_seqs - 1)
                };
                let sp = &plan.sequences[s_idx].sampling;
                let max_len = m_ids.len().min(m_vals.len());
                let base = r.saturating_mul(extract_k).min(max_len);
                let end = base.saturating_add(extract_k).min(max_len);
                let is_seq_greedy =
                    sp.temperature <= 1e-5 && (sp.repetition_penalty - 1.0).abs() <= 1e-5;
                if is_seq_greedy {
                    let tok = if let Some(ref hook) = self.grammar_mask_hook {
                        m_ids[base..end]
                            .iter()
                            .zip(&m_vals[base..end])
                            .find(|(&id, &v)| {
                                v > f32::NEG_INFINITY && hook.is_token_allowed(s_idx, id as usize)
                            })
                            .map(|(&id, _)| id)
                            .unwrap_or_else(|| {
                                let fallback = m_ids.get(base).copied().unwrap_or(0);
                                q38_enforce_grammar_token(
                                    hook,
                                    s_idx,
                                    fallback,
                                    self.vocab_size as u32,
                                )
                            })
                    } else {
                        m_ids.get(base).copied().unwrap_or(0)
                    };
                    toks.push(tok);
                } else {
                    let seed = sp.seed.unwrap_or(
                        plan.step_id ^ ((plan.sequences[s_idx].seq_id) << 16) ^ (r as u64),
                    );
                    let cands: Vec<(i32, f32)> = m_ids[base..end]
                        .iter()
                        .zip(&m_vals[base..end])
                        .map(|(&id, &v)| {
                            let eff_v = match self.grammar_mask_hook.as_ref() {
                                Some(hook) if !hook.is_token_allowed(s_idx, id as usize) => {
                                    f32::NEG_INFINITY
                                }
                                _ => v,
                            };
                            (id as i32, eff_v)
                        })
                        .collect();
                    let (tok, _) = sample_from_candidates(&cands, sp, seed);
                    toks.push(tok);
                }
            }
            (toks, m_ids, m_vals)
        } else {
            let local_u32: Vec<u32> = h_out_ids.iter().map(|&id| id.max(0) as u32).collect();
            let winners = self
                .tp_sync
                .reduce_vocab_argmax_batch(self.rank as u32, &local_u32, h_out_vals);
            (winners, Vec::new(), Vec::new())
        };

        let mut next_token_ids = Vec::with_capacity(num_seqs);
        let mut emitted_tokens = Vec::with_capacity(num_seqs);
        let mut accepted_drafts = Vec::with_capacity(num_seqs);
        let mut committed_slot_idx = Vec::with_capacity(num_seqs);
        let mut emitted_logprobs = Vec::with_capacity(num_seqs);
        let mut bonus_tokens = Vec::with_capacity(num_seqs);
        let mut next_positions = Vec::with_capacity(num_seqs);
        let mut committed_counts = Vec::with_capacity(num_seqs);

        for (s_idx, seq) in plan.sequences.iter().enumerate() {
            let slot = state_indices[s_idx];
            if seq.is_prefill && !seq.is_final_prefill_chunk {
                emitted_tokens.push(Vec::new());
                accepted_drafts.push(0);
                committed_slot_idx.push(0);
                emitted_logprobs.push(Vec::new());
                bonus_tokens.push(0);
                next_positions.push(seq.context_len);
                committed_counts.push(seq.token_ids.len());
                continue;
            }
            if !seq.is_prefill && !seq.draft_tokens.is_empty() && lm_head_all_rows {
                let r0 = row_offsets[s_idx];
                let r1 = (r0 + seq.token_ids.len()).min(row_tokens.len());
                let mut seq_preds = row_tokens[r0..r1].to_vec();
                if let (Some(ref hook), Some(first)) = (&self.grammar_mask_hook, seq_preds.first_mut()) {
                    *first = q38_enforce_grammar_token(hook, s_idx, *first, self.vocab_size as u32);
                }
                let (emitted, acc, bonus, commit_idx) =
                    q38_verify_draft_rows(&seq_preds, &seq.draft_tokens);
                for &t in &emitted {
                    self.seq_seen_tokens[slot].insert(t);
                }
                if seq.sampling.logprobs && use_topk_extract {
                    let mut lps = Vec::with_capacity(emitted.len());
                    for (j, &tok) in emitted.iter().enumerate() {
                        let r = r0 + j;
                        let base = r.saturating_mul(extract_k);
                        let end = (base + extract_k)
                            .min(merged_topk_ids.len())
                            .min(merged_topk_vals.len());
                        let (ids_s, vals_s) = if base < end {
                            (&merged_topk_ids[base..end], &merged_topk_vals[base..end])
                        } else {
                            (&[][..], &[][..])
                        };
                        let lz = global_log_z.get(r).copied().unwrap_or(f32::NAN);
                        lps.push(q38_build_token_logprob_entry(
                            tok,
                            ids_s,
                            vals_s,
                            lz,
                            seq.sampling.top_logprobs as usize,
                        ));
                    }
                    emitted_logprobs.push(lps);
                } else {
                    emitted_logprobs.push(Vec::new());
                }
                next_token_ids.push(bonus);
                emitted_tokens.push(emitted);
                accepted_drafts.push(acc as u8);
                committed_slot_idx.push(commit_idx as u8);
                bonus_tokens.push(bonus);
                next_positions.push(start_positions[s_idx] + (acc as u32) + 1);
                committed_counts.push(acc + 1);
            } else {
                let row = if lm_head_all_rows {
                    (row_offsets[s_idx] + seq.token_ids.len().saturating_sub(1))
                        .min(row_tokens.len().saturating_sub(1))
                } else {
                    s_idx.min(row_tokens.len().saturating_sub(1))
                };
                let mut tok = row_tokens[row];
                if let Some(ref hook) = self.grammar_mask_hook {
                    tok = q38_enforce_grammar_token(hook, s_idx, tok, self.vocab_size as u32);
                }
                self.seq_seen_tokens[slot].insert(tok);
                if seq.sampling.logprobs && use_topk_extract {
                    let base = row.saturating_mul(extract_k);
                    let end = (base + extract_k)
                        .min(merged_topk_ids.len())
                        .min(merged_topk_vals.len());
                    let (ids_s, vals_s) = if base < end {
                        (&merged_topk_ids[base..end], &merged_topk_vals[base..end])
                    } else {
                        (&[][..], &[][..])
                    };
                    let lz = global_log_z.get(row).copied().unwrap_or(f32::NAN);
                    emitted_logprobs.push(vec![q38_build_token_logprob_entry(
                        tok,
                        ids_s,
                        vals_s,
                        lz,
                        seq.sampling.top_logprobs as usize,
                    )]);
                } else {
                    emitted_logprobs.push(Vec::new());
                }
                next_token_ids.push(tok);
                emitted_tokens.push(vec![tok]);
                accepted_drafts.push(0);
                committed_slot_idx.push(0);
                bonus_tokens.push(tok);
                next_positions.push(seq.context_len);
                committed_counts.push(seq.token_ids.len());
            }
        }

        // Propose next step's speculative draft tokens (`DSpark-7` or `MTP3/4`) on GPU!
        // Reset StaticArena first so the drafter owns the full arena regardless of caller path.
        let mut next_drafts = if self.spec_drafter.is_active() {
            self.arena.reset();
            let cublas_arc = Arc::clone(&self.cublas);
            let cublas = cublas_arc
                .lock()
                .map_err(|_| Sm75Error::Internal("CublasHandle mutex poisoned".to_string()))?;
            let mut refs = SpecRuntimeRefs {
                config: &self.config,
                rank: self.rank as u32,
                world_size: self.tp as u32,
                device_id: self.device_id,
                runtime: &self.runtime,
                aot: &self.aot,
                cublas: &cublas,
                stream: &self.stream,
                p2p_buffers: self.p2p_buffers.as_ref(),
                nccl_comm: self.nccl_comm.as_ref(),
                tp_sync: &self.tp_sync,
                embed_tokens_tp: self.embed_tokens.as_ptr(),
                vocab_start: self.vocab_offset as u32,
                vocab_end: self.vocab_end as u32,
                lm_head_tp: self.lm_head_tp.raw_fp16_ptr(),
                lm_head_int8: self.lm_head_tp.as_shared_lm_head_int8(),
                vocab_size: self.vocab_size as u32,
                arena: &mut self.arena,
            };
            let slots_u32: Vec<u32> = state_indices.iter().map(|&s| s as u32).collect();
            let batch_tokens: Vec<u32> = plan
                .sequences
                .iter()
                .flat_map(|s| s.token_ids.iter().copied())
                .collect();
            self.spec_drafter.propose_after_step_with_tokens(
                &mut refs,
                &slots_u32,
                &bonus_tokens,
                &next_positions,
                row_offsets,
                &committed_counts,
                d_dspark_aux,
                d_mtp_hidden,
                Some(&batch_tokens),
            )?
        } else {
            vec![Vec::new(); num_seqs]
        };
        for (s_idx, seq) in plan.sequences.iter().enumerate() {
            if seq.is_prefill && !seq.is_final_prefill_chunk {
                if let Some(d) = next_drafts.get_mut(s_idx) {
                    d.clear();
                }
            }
        }

        Ok(ForwardOutput {
            next_token_ids,
            target_probs: Vec::new(),
            aux_hidden_layer_ids: if self.spec_drafter.needs_dspark_aux() {
                QWEN38_AUX_TARGET_LAYERS.to_vec()
            } else {
                Vec::new()
            },
            emitted_tokens,
            accepted_drafts,
            committed_slot_idx,
            next_drafts,
            emitted_logprobs,
        })
    }
}

impl ModelForward for Qwen38FullGpuRunner {
    fn geometry(&self) -> &ModelGeometry {
        &self.geom
    }

    fn execution_stream_raw(&self) -> Option<*mut c_void> {
        Some(self.stream.raw())
    }

    fn supports_decode_cuda_graph(&self) -> bool {
        self.config.enable_cuda_graph
    }

    fn warmup_for_cuda_graph(&mut self) -> Result<()> {
        self.runtime.set_device(self.device_id)?;
        let cublas_arc = Arc::clone(&self.cublas);
        let cublas = cublas_arc
            .lock()
            .map_err(|_| Sm75Error::Internal("CublasHandle mutex poisoned".to_string()))?;
        cublas.set_stream(&self.stream)?;
        self.stream.synchronize()?;
        Ok(())
    }

    fn decode_graph_bucket_key(&self, plan: &StepPlan) -> Option<usize> {
        if !self.config.enable_cuda_graph || !plan.is_pure_decode || plan.sequences.is_empty() {
            return None;
        }
        if plan.vision.is_some()
            || plan.sequences.iter().any(|s| {
                s.sampling.logprobs
                    || s.ckpt_slot >= 0
                    || (s.sampling.repetition_penalty - 1.0).abs() > 1e-5
            })
        {
            return None;
        }
        let num_seqs = plan.sequences.len();
        if num_seqs > Q38_MAX_DECODE_GRAPH_SEQS || num_seqs > self.max_seq_slots {
            return None;
        }
        let total_tokens: usize = plan.sequences.iter().map(|s| s.token_ids.len()).sum();
        if total_tokens == 0 || total_tokens > Q38_MAX_DECODE_GRAPH_TOKENS {
            return None;
        }
        if self.tp > 1 && !self.can_use_p2p(total_tokens, self.meta.hidden_size) {
            return None;
        }
        if self.dcp > 1 && !self.dcp_ws.as_ref().is_some_and(|w| w.peers_initialized) {
            return None;
        }
        if self
            .grammar_mask_hook
            .as_ref()
            .is_some_and(GrammarMaskHook::has_any_mask)
        {
            return None;
        }
        let mut max_global_vis = 1usize;
        let mut is_spec = false;
        for seq in &plan.sequences {
            let slen = seq.token_ids.len();
            if slen > self.max_spec_slots {
                return None;
            }
            if slen > 1 || !seq.draft_tokens.is_empty() {
                is_spec = true;
            }
            let needed_blocks = (seq.context_len as usize).div_ceil(QWEN38_PAGE_SIZE * self.dcp);
            if needed_blocks > self.graph_io.max_blocks_per_seq {
                return None;
            }
            max_global_vis = max_global_vis.max(seq.context_len as usize);
        }
        let dcp_max_vis = max_global_vis.div_ceil(self.dcp);
        if dcp_max_vis > Q38_MAX_DECODE_GRAPH_WMMA_CTX {
            return None;
        }
        let (ctx_tier, _) = q38_decode_graph_ctx_tier(dcp_max_vis);
        let all_greedy = plan.sequences.iter().all(|s| {
            s.sampling.temperature <= 1e-5 && (s.sampling.repetition_penalty - 1.0).abs() <= 1e-5
        });
        Some(q38_encode_graph_bucket_key(
            total_tokens,
            num_seqs,
            is_spec,
            !all_greedy,
            ctx_tier,
        ))
    }

    fn prepare_decode_graph_inputs(&mut self, plan: &StepPlan) -> Result<()> {
        self.runtime.set_device(self.device_id)?;
        self.eager_pins.wait_ready()?;

        let num_seqs = plan.sequences.len();
        let total_tokens: usize = plan.sequences.iter().map(|s| s.token_ids.len()).sum();
        let tw = self.graph_io.max_blocks_per_seq;

        let mut h_tok = Vec::with_capacity(total_tokens);
        let mut h_pos = Vec::with_capacity(total_tokens);
        let mut h_rope_pos = Vec::with_capacity(total_tokens);
        let mut h_sm = Vec::with_capacity(total_tokens);
        let mut h_cu = Vec::with_capacity(num_seqs + 1);
        let mut h_st = Vec::with_capacity(num_seqs);
        let mut h_prev = Vec::with_capacity(num_seqs);
        let mut h_t2r = Vec::with_capacity(total_tokens);
        let mut h_vis = Vec::with_capacity(total_tokens);
        let mut h_seq_kv = Vec::with_capacity(num_seqs);
        let mut bt_deltas: Vec<(usize, usize, usize)> = Vec::new();

        self.graph_io.prepared_state_indices.clear();
        self.graph_io.prepared_row_offsets.clear();
        self.graph_io.prepared_start_positions.clear();

        h_cu.push(0i32);
        let mut max_global_vis = 1usize;
        let mut max_seq_tokens = 1usize;
        let mut is_spec = false;

        for (s_idx, seq) in plan.sequences.iter().enumerate() {
            let slot = if seq.gdn_state_slot >= 0 {
                (seq.gdn_state_slot as usize) % self.max_seq_slots
            } else {
                s_idx % self.max_seq_slots
            };
            let slen = seq.token_ids.len();
            let start_pos = seq.context_len.saturating_sub(slen as u32);
            if self.slot_owner[slot] != Some(seq.seq_id) || start_pos == 0 {
                self.reset_slot_state(slot, seq.seq_id)?;
            }
            if slen > 1 || !seq.draft_tokens.is_empty() {
                is_spec = true;
            }
            max_seq_tokens = max_seq_tokens.max(slen);
            self.graph_io.prepared_state_indices.push(slot);
            self.graph_io.prepared_row_offsets.push(h_tok.len());
            self.graph_io.prepared_start_positions.push(start_pos);

            h_st.push(slot as i32);
            h_prev.push(seq.prev_accepted_slot_idx as i32);
            h_seq_kv.push(seq.context_len as i32);
            for (j, &tok) in seq.token_ids.iter().enumerate() {
                let pos = (start_pos + j as u32) as i32;
                let g_slot = seq.slot_mapping.get(j).copied().unwrap_or_else(|| {
                    let u_pos = pos.max(0) as usize;
                    let blk = u_pos / QWEN38_PAGE_SIZE;
                    let off = u_pos % QWEN38_PAGE_SIZE;
                    match seq.block_table.get(blk).copied() {
                        Some(phys) if phys >= 0 => {
                            (phys as i64) * (QWEN38_PAGE_SIZE as i64) + (off as i64)
                        }
                        _ => pos as i64,
                    }
                });
                let dcp_slot =
                    compute_q38_dcp_slot(self.dcp, self.dcp_rank, &seq.block_table, pos, g_slot);
                let rope_pos = crate::rope_pos_with_delta(pos, seq.mrope_position_delta);
                h_tok.push(tok as i32);
                h_pos.push(pos);
                h_rope_pos.push(rope_pos);
                h_sm.push(dcp_slot);
                h_t2r.push(slot as i32);
                let local_vis = compute_q38_dcp_local_vis_len(pos, self.dcp, self.dcp_rank);
                h_vis.push(local_vis);
                max_global_vis = max_global_vis.max((pos + 1).max(1) as usize);
                if j == 0 {
                    self.seq_seen_tokens[slot].insert(tok);
                }
            }
            let needed_blocks = (seq.context_len as usize)
                .div_ceil(q38_logical_page_size(self.dcp))
                .min(tw);
            let fill_n = seq.block_table.len().min(needed_blocks);
            if fill_n == 0 {
                self.slot_uploaded_bt_len[slot] = 0;
            } else {
                let row_off = slot * tw;
                let bt_words: &mut [i32] =
                    bytemuck::cast_slice_mut(self.graph_io.h_block_table.as_mut_slice());
                let row_slice = &mut bt_words[row_off..row_off + tw];
                if let Some((start_blk, end_blk)) = q38_compute_block_table_upload_span(
                    &seq.block_table[..fill_n],
                    row_slice,
                    self.slot_uploaded_bt_len[slot],
                    tw,
                ) {
                    if start_blk == 0 {
                        self.slot_uploaded_bt_len[slot] = 0;
                    }
                    row_slice[start_blk..end_blk]
                        .copy_from_slice(&seq.block_table[start_blk..end_blk]);
                    bt_deltas.push((slot, start_blk, end_blk));
                }
            }
            h_cu.push(h_tok.len() as i32);
        }

        let all_greedy = plan.sequences.iter().all(|s| {
            s.sampling.temperature <= 1e-5 && (s.sampling.repetition_penalty - 1.0).abs() <= 1e-5
        });
        let (_, graph_sel_w) = q38_decode_graph_ctx_tier(max_global_vis.div_ceil(self.dcp));

        self.graph_io.prepared_num_seqs = num_seqs;
        self.graph_io.prepared_total_tokens = total_tokens;
        self.graph_io.prepared_max_seq_tokens = max_seq_tokens;
        self.graph_io.prepared_max_vis = graph_sel_w;
        self.graph_io.prepared_is_spec_verify = is_spec;
        self.graph_io.prepared_all_greedy = all_greedy;

        unsafe {
            self.runtime.memcpy_h2d_async(
                self.graph_io.d_token_ids.raw_mut_ptr(),
                bytemuck::cast_slice(&h_tok),
                &self.stream,
            )?;
            self.runtime.memcpy_h2d_async(
                self.graph_io.d_positions.raw_mut_ptr(),
                bytemuck::cast_slice(&h_pos),
                &self.stream,
            )?;
            self.runtime.memcpy_h2d_async(
                self.graph_io.d_rope_positions.raw_mut_ptr(),
                bytemuck::cast_slice(&h_rope_pos),
                &self.stream,
            )?;
            self.runtime.memcpy_h2d_async(
                self.graph_io.d_slot_mapping.raw_mut_ptr(),
                bytemuck::cast_slice(&h_sm),
                &self.stream,
            )?;
            self.runtime.memcpy_h2d_async(
                self.graph_io.d_cu_seqlens.raw_mut_ptr(),
                bytemuck::cast_slice(&h_cu),
                &self.stream,
            )?;
            self.runtime.memcpy_h2d_async(
                self.graph_io.d_state_indices.raw_mut_ptr(),
                bytemuck::cast_slice(&h_st),
                &self.stream,
            )?;
            self.runtime.memcpy_h2d_async(
                self.graph_io.d_prev_accepted_slots.raw_mut_ptr(),
                bytemuck::cast_slice(&h_prev),
                &self.stream,
            )?;
            self.runtime.memcpy_h2d_async(
                self.graph_io.d_token_to_req.raw_mut_ptr(),
                bytemuck::cast_slice(&h_t2r),
                &self.stream,
            )?;
            self.runtime.memcpy_h2d_async(
                self.graph_io.d_token_vis_lens.raw_mut_ptr(),
                bytemuck::cast_slice(&h_vis),
                &self.stream,
            )?;
            self.runtime.memcpy_h2d_async(
                self.graph_io.d_seq_lens_kv.raw_mut_ptr(),
                bytemuck::cast_slice(&h_seq_kv),
                &self.stream,
            )?;
            // Delta block_table H2D: upload ONLY newly allocated block_table entries per slot.
            let bt_bytes = self.graph_io.h_block_table.as_slice();
            for &(slot, start_blk, end_blk) in &bt_deltas {
                let byte_start = (slot * tw + start_blk) * 4;
                let byte_end = (slot * tw + end_blk) * 4;
                let dst = (self.graph_io.d_block_table.raw_mut_ptr() as *mut u8).add(byte_start)
                    as *mut c_void;
                self.runtime.memcpy_h2d_async(
                    dst,
                    &bt_bytes[byte_start..byte_end],
                    &self.stream,
                )?;
                self.slot_uploaded_bt_len[slot] = end_blk;
            }
        }
        Ok(())
    }

    fn run_decode_graph_body(&mut self, _plan: &StepPlan) -> Result<()> {
        self.arena.reset();
        let cublas_arc = Arc::clone(&self.cublas);
        let cublas = cublas_arc
            .lock()
            .map_err(|_| Sm75Error::Internal("CublasHandle mutex poisoned".to_string()))?;

        let view = Q38StepView {
            total_tokens: self.graph_io.prepared_total_tokens,
            num_seqs: self.graph_io.prepared_num_seqs,
            max_seq_tokens: self.graph_io.prepared_max_seq_tokens,
            table_width: self.graph_io.max_blocks_per_seq,
            max_vis: self.graph_io.prepared_max_vis,
            is_all_single_token: self.graph_io.prepared_max_seq_tokens == 1,
            is_spec_verify: self.graph_io.prepared_is_spec_verify,
            has_prefill: false,
            in_cuda_graph: true,
            compute_lm_head: true,
            lm_head_all_rows: true,
            use_topk_extract: !self.graph_io.prepared_all_greedy,
            compute_lse: false,
            extract_k: Q38_STOCHASTIC_EXTRACT_K,
            d_token_ids: self.graph_io.d_token_ids.as_ptr() as *const i32,
            d_positions: self.graph_io.d_positions.as_ptr() as *const i32,
            d_rope_positions: self.graph_io.d_rope_positions.as_ptr() as *const i32,
            d_slot_mapping: self.graph_io.d_slot_mapping.as_ptr() as *const i64,
            d_cu_seqlens: self.graph_io.d_cu_seqlens.as_ptr() as *const i32,
            d_state_indices: self.graph_io.d_state_indices.as_ptr() as *const i32,
            d_prev_accepted_slots: self.graph_io.d_prev_accepted_slots.as_ptr() as *const i32,
            d_token_to_req: self.graph_io.d_token_to_req.as_ptr() as *const i32,
            d_token_vis_lens: self.graph_io.d_token_vis_lens.as_ptr() as *const i32,
            d_seq_lens_kv: self.graph_io.d_seq_lens_kv.as_ptr() as *const i32,
            d_block_table: self.graph_io.d_block_table.as_ptr() as *const i32,
            d_dspark_aux: if self.spec_drafter.needs_dspark_aux() {
                self.graph_io.d_dspark_aux.raw_mut_ptr()
            } else {
                std::ptr::null_mut()
            },
            d_mtp_hidden: if self.spec_drafter.needs_mtp_hidden() {
                self.graph_io.d_mtp_hidden.raw_mut_ptr()
            } else {
                std::ptr::null_mut()
            },
            d_out_ids: self.graph_io.d_out_ids.raw_mut_ptr() as *mut i32,
            d_out_vals: self.graph_io.d_out_vals.raw_mut_ptr() as *mut f32,
            d_out_topk_ids: self.graph_io.d_out_topk_ids.raw_mut_ptr() as *mut i32,
            d_out_topk_vals: self.graph_io.d_out_topk_vals.raw_mut_ptr() as *mut f32,
            d_lse_max: std::ptr::null_mut(),
            d_lse_sum_exp: std::ptr::null_mut(),
            d_penalty_token_ids: std::ptr::null(),
            d_penalty_lens: std::ptr::null(),
            d_rep_penalties: std::ptr::null(),
            max_penalty_len: 0,
            d_mrope_pos_3d: std::ptr::null(),
            d_mrope_cos_sin: std::ptr::null(),
        };
        unsafe { self.run_transformer_gpu(&cublas, &view, None) }
    }

    fn finish_decode_graph_outputs(&mut self, plan: &StepPlan) -> Result<ForwardOutput> {
        let lm_rows = self.graph_io.prepared_total_tokens;
        let use_topk = !self.graph_io.prepared_all_greedy;
        let extract_k = Q38_STOCHASTIC_EXTRACT_K;

        let mut h_ids = vec![0i32; lm_rows];
        let mut h_vals = vec![0.0f32; lm_rows];
        let mut h_tk_ids = vec![0i32; if use_topk { lm_rows * extract_k } else { 0 }];
        let mut h_tk_vals = vec![0.0f32; if use_topk { lm_rows * extract_k } else { 0 }];

        unsafe {
            if use_topk {
                self.runtime.memcpy_d2h_async(
                    &mut self.graph_io.h_out_topk_ids.as_mut_slice()[..lm_rows * extract_k * 4],
                    self.graph_io.d_out_topk_ids.as_ptr(),
                    &self.stream,
                )?;
                self.runtime.memcpy_d2h_async(
                    &mut self.graph_io.h_out_topk_vals.as_mut_slice()[..lm_rows * extract_k * 4],
                    self.graph_io.d_out_topk_vals.as_ptr(),
                    &self.stream,
                )?;
            } else {
                self.runtime.memcpy_d2h_async(
                    &mut self.graph_io.h_out_ids.as_mut_slice()[..lm_rows * 4],
                    self.graph_io.d_out_ids.as_ptr(),
                    &self.stream,
                )?;
                self.runtime.memcpy_d2h_async(
                    &mut self.graph_io.h_out_vals.as_mut_slice()[..lm_rows * 4],
                    self.graph_io.d_out_vals.as_ptr(),
                    &self.stream,
                )?;
            }
        }
        self.stream.synchronize()?;

        if use_topk {
            h_tk_ids.copy_from_slice(bytemuck::cast_slice(
                &self.graph_io.h_out_topk_ids.as_slice()[..lm_rows * extract_k * 4],
            ));
            h_tk_vals.copy_from_slice(bytemuck::cast_slice(
                &self.graph_io.h_out_topk_vals.as_slice()[..lm_rows * extract_k * 4],
            ));
        } else {
            h_ids.copy_from_slice(bytemuck::cast_slice(
                &self.graph_io.h_out_ids.as_slice()[..lm_rows * 4],
            ));
            h_vals.copy_from_slice(bytemuck::cast_slice(
                &self.graph_io.h_out_vals.as_slice()[..lm_rows * 4],
            ));
        }

        let state_indices = self.graph_io.prepared_state_indices.clone();
        let row_offsets = self.graph_io.prepared_row_offsets.clone();
        let start_positions = self.graph_io.prepared_start_positions.clone();
        let d_aux = if self.spec_drafter.needs_dspark_aux() {
            self.graph_io.d_dspark_aux.as_ptr()
        } else {
            std::ptr::null()
        };
        let d_mtp = if self.spec_drafter.needs_mtp_hidden() {
            self.graph_io.d_mtp_hidden.as_ptr()
        } else {
            std::ptr::null()
        };

        self.finalize_and_propose(
            plan,
            &state_indices,
            &row_offsets,
            &start_positions,
            lm_rows,
            true,
            use_topk,
            extract_k,
            &h_ids,
            &h_vals,
            &h_tk_ids,
            &h_tk_vals,
            &[],
            &[],
            d_aux,
            d_mtp,
        )
    }

    fn forward_step(&mut self, plan: &StepPlan) -> Result<ForwardOutput> {
        if plan.sequences.is_empty() {
            return Err(Sm75Error::InvalidConfig(
                "Qwen38FullGpuRunner::forward_step called with zero sequences".to_string(),
            ));
        }
        self.runtime.set_device(self.device_id)?;
        self.eager_pins.wait_ready()?;
        self.arena.reset();

        let num_seqs = plan.sequences.len();
        let total_tokens: usize = plan.sequences.iter().map(|s| s.token_ids.len()).sum();
        if total_tokens == 0 {
            return Err(Sm75Error::InvalidConfig(
                "StepPlan has zero total tokens".to_string(),
            ));
        }

        let has_prefill = plan.sequences.iter().any(|s| s.is_prefill);
        let is_all_single_token = plan.sequences.iter().all(|s| s.token_ids.len() == 1);
        let is_spec_verify = plan
            .sequences
            .iter()
            .any(|s| !s.is_prefill && (!s.draft_tokens.is_empty() || s.token_ids.len() > 1));
        let any_final = plan
            .sequences
            .iter()
            .any(|s| !s.is_prefill || s.is_final_prefill_chunk);
        let lm_head_all_rows = is_spec_verify || is_all_single_token;

        let logical_page_size = q38_logical_page_size(self.dcp);
        let table_width = plan
            .sequences
            .iter()
            .map(|s| {
                (s.context_len as usize)
                    .div_ceil(logical_page_size)
                    .max(s.block_table.len())
            })
            .max()
            .unwrap_or(1)
            .max(1);

        let any_nonzero_mrope_delta = plan.sequences.iter().any(|s| s.mrope_position_delta != 0);
        let mut h_tok = Vec::with_capacity(total_tokens);
        let mut h_pos = Vec::with_capacity(total_tokens);
        let mut h_rope_pos = if any_nonzero_mrope_delta {
            Vec::with_capacity(total_tokens)
        } else {
            Vec::new()
        };
        let mut h_sm = Vec::with_capacity(total_tokens);
        let mut h_cu = Vec::with_capacity(num_seqs + 1);
        let mut h_st = Vec::with_capacity(num_seqs);
        let mut h_prev = Vec::with_capacity(num_seqs);
        let mut h_t2r = Vec::with_capacity(total_tokens);
        let mut h_vis = Vec::with_capacity(total_tokens);
        let mut h_seq_kv = Vec::with_capacity(num_seqs);
        let mut h_bt = vec![-1i32; self.max_seq_slots * table_width];
        let mut state_indices = Vec::with_capacity(num_seqs);
        let mut row_offsets = Vec::with_capacity(num_seqs);
        let mut start_positions = Vec::with_capacity(num_seqs);
        let mut h_mid_ckpt_rel = vec![-1i32; num_seqs];
        let mut h_mid_ckpt_slots = vec![-1i32; num_seqs];
        let mut boundary_saves: Vec<(usize, usize, i32)> = Vec::new();
        let mut mid_commits: Vec<(usize, i32)> = Vec::new();

        h_cu.push(0i32);
        let mut max_global_vis = 1usize;
        let mut max_seq_tokens = 1usize;

        for (s_idx, seq) in plan.sequences.iter().enumerate() {
            let slot = if seq.gdn_state_slot >= 0 {
                (seq.gdn_state_slot as usize) % self.max_seq_slots
            } else {
                s_idx % self.max_seq_slots
            };
            let slen = seq.token_ids.len();
            let start_pos = seq.context_len.saturating_sub(slen as u32);

            let mut restored_pool3 = false;
            let has_pool3_at_start = seq.ckpt_slot >= 0
                && self
                    .pool3_bank
                    .has_committed(seq.ckpt_slot as usize, start_pos as i32);
            if q38_should_restore_pool3_in_forward_step(
                self.slot_owner[slot],
                seq.seq_id,
                start_pos,
                seq.ckpt_slot,
                seq.ckpt_offset,
                has_pool3_at_start,
            ) {
                restored_pool3 = self.restore_pool3_checkpoint(slot, seq.ckpt_slot as usize)?;
                if restored_pool3 {
                    self.clear_non_ckpt_slot_state(slot, seq.seq_id);
                }
            }
            if !restored_pool3 && (self.slot_owner[slot] != Some(seq.seq_id) || start_pos == 0) {
                self.reset_slot_state(slot, seq.seq_id)?;
            }

            if seq.ckpt_slot >= 0 && seq.ckpt_offset > 0 {
                let cslot = seq.ckpt_slot as usize;
                let end_i = seq.context_len as i32;
                let start_i = start_pos as i32;
                if seq.ckpt_offset == end_i {
                    boundary_saves.push((slot, cslot, end_i));
                } else if seq.ckpt_offset > start_i && seq.ckpt_offset < end_i {
                    self.pool3_bank
                        .ensure_slot(&self.runtime, &self.stream, cslot)?;
                    h_mid_ckpt_rel[s_idx] = seq.ckpt_offset - start_i;
                    h_mid_ckpt_slots[s_idx] = seq.ckpt_slot;
                    mid_commits.push((cslot, seq.ckpt_offset));
                }
            }

            h_st.push(slot as i32);
            h_prev.push(seq.prev_accepted_slot_idx as i32);
            h_seq_kv.push(seq.context_len as i32);
            state_indices.push(slot);
            row_offsets.push(h_tok.len());
            start_positions.push(start_pos);
            max_seq_tokens = max_seq_tokens.max(slen);

            for (j, &tok) in seq.token_ids.iter().enumerate() {
                let pos = (start_pos + j as u32) as i32;
                let g_slot = seq.slot_mapping.get(j).copied().unwrap_or_else(|| {
                    let u_pos = pos.max(0) as usize;
                    let blk = u_pos / QWEN38_PAGE_SIZE;
                    let off = u_pos % QWEN38_PAGE_SIZE;
                    match seq.block_table.get(blk).copied() {
                        Some(phys) if phys >= 0 => {
                            (phys as i64) * (QWEN38_PAGE_SIZE as i64) + (off as i64)
                        }
                        _ => pos as i64,
                    }
                });
                let dcp_slot =
                    compute_q38_dcp_slot(self.dcp, self.dcp_rank, &seq.block_table, pos, g_slot);
                h_tok.push(tok as i32);
                h_pos.push(pos);
                if any_nonzero_mrope_delta {
                    h_rope_pos.push(crate::rope_pos_with_delta(pos, seq.mrope_position_delta));
                }
                h_sm.push(dcp_slot);
                h_t2r.push(slot as i32);
                let local_vis = compute_q38_dcp_local_vis_len(pos, self.dcp, self.dcp_rank);
                h_vis.push(local_vis);
                max_global_vis = max_global_vis.max((pos + 1).max(1) as usize);
                if seq.is_prefill || j == 0 {
                    self.seq_seen_tokens[slot].insert(tok);
                }
            }
            let row_off = slot * table_width;
            for (bi, &bid) in seq.block_table.iter().enumerate().take(table_width) {
                h_bt[row_off + bi] = bid;
            }
            h_cu.push(h_tok.len() as i32);
        }
        let max_vis = max_global_vis.div_ceil(self.dcp).max(1) as i32;

        let all_greedy = plan.sequences.iter().all(|s| {
            s.sampling.temperature <= 1e-5 && (s.sampling.repetition_penalty - 1.0).abs() <= 1e-5
        });
        let any_logprobs = plan.sequences.iter().any(|s| s.sampling.logprobs);
        let use_topk_extract = !all_greedy || any_logprobs;
        let compute_lse = any_logprobs && any_final;
        let has_rep_penalty = plan
            .sequences
            .iter()
            .any(|s| (s.sampling.repetition_penalty - 1.0).abs() > 1e-5);
        let lm_rows = if lm_head_all_rows {
            total_tokens
        } else {
            num_seqs
        };
        let extract_k = if !use_topk_extract {
            1usize
        } else {
            let mut k = if !all_greedy {
                plan.sequences
                    .iter()
                    .map(|s| {
                        if s.sampling.top_k > 0 {
                            (s.sampling.top_k as usize).clamp(32, 256)
                        } else {
                            Q38_STOCHASTIC_EXTRACT_K
                        }
                    })
                    .max()
                    .unwrap_or(Q38_STOCHASTIC_EXTRACT_K)
            } else {
                0usize
            };
            if any_logprobs {
                let max_top = plan
                    .sequences
                    .iter()
                    .filter(|s| s.sampling.logprobs)
                    .map(|s| s.sampling.top_logprobs as usize)
                    .max()
                    .unwrap_or(0);
                k = k.max(max_top.max(20));
            }
            k.clamp(1, 256).min(self.vocab_local)
        };

        let d_tok = self.arena.alloc_typed::<i32>(total_tokens)?;
        let d_pos = self.arena.alloc_typed::<i32>(total_tokens)?;
        let d_rope_pos = if any_nonzero_mrope_delta {
            Some(self.arena.alloc_typed::<i32>(total_tokens)?)
        } else {
            None
        };
        let d_sm = self.arena.alloc_typed::<i64>(total_tokens)?;
        let d_cu = self.arena.alloc_typed::<i32>(num_seqs + 1)?;
        let d_st = self.arena.alloc_typed::<i32>(num_seqs)?;
        let d_prev = self.arena.alloc_typed::<i32>(num_seqs)?;
        let d_t2r = self.arena.alloc_typed::<i32>(total_tokens)?;
        let d_vis = self.arena.alloc_typed::<i32>(total_tokens)?;
        let d_seq_kv = self.arena.alloc_typed::<i32>(num_seqs)?;
        let d_bt = self.arena.alloc_typed::<i32>(self.max_seq_slots * table_width)?;

        let d_out_ids = self.arena.alloc_typed::<i32>(lm_rows.max(1))?;
        let d_out_vals = self.arena.alloc_typed::<f32>(lm_rows.max(1))?;
        let d_out_tk_ids = if use_topk_extract && any_final {
            Some(self.arena.alloc_typed::<i32>(lm_rows * extract_k)?)
        } else {
            None
        };
        let d_out_tk_vals = if use_topk_extract && any_final {
            Some(self.arena.alloc_typed::<f32>(lm_rows * extract_k)?)
        } else {
            None
        };
        let d_lse_max = if compute_lse {
            Some(self.arena.alloc_typed::<f32>(lm_rows.max(1))?)
        } else {
            None
        };
        let d_lse_sum = if compute_lse {
            Some(self.arena.alloc_typed::<f32>(lm_rows.max(1))?)
        } else {
            None
        };

        let (d_pen_ids_ptr, d_pen_lens_ptr, d_pen_rps_ptr, max_pen_len) =
            if !all_greedy && has_rep_penalty && any_final {
                let mut pen_lens = vec![0i32; lm_rows];
                let mut pen_rps = vec![1.0f32; lm_rows];
                let mut pen_ids = vec![0i32; lm_rows * Q38_MAX_GPU_PENALTY_LEN];
                for (s_idx, seq) in plan.sequences.iter().enumerate() {
                    let slot = state_indices[s_idx];
                    let rp = seq.sampling.repetition_penalty;
                    let seen: Vec<i32> = if (rp - 1.0).abs() > 1e-5 {
                        self.seq_seen_tokens[slot]
                            .iter()
                            .take(Q38_MAX_GPU_PENALTY_LEN)
                            .map(|&t| t as i32)
                            .collect()
                    } else {
                        Vec::new()
                    };
                    let rows_for_seq = if lm_head_all_rows {
                        row_offsets[s_idx]..row_offsets[s_idx] + seq.token_ids.len()
                    } else {
                        s_idx..s_idx + 1
                    };
                    for r in rows_for_seq {
                        pen_rps[r] = rp;
                        pen_lens[r] = seen.len() as i32;
                        if !seen.is_empty() {
                            let dst = r * Q38_MAX_GPU_PENALTY_LEN;
                            pen_ids[dst..dst + seen.len()].copy_from_slice(&seen);
                        }
                    }
                }
                let dp_ids = self.arena.alloc_typed::<i32>(lm_rows * Q38_MAX_GPU_PENALTY_LEN)?;
                let dp_lens = self.arena.alloc_typed::<i32>(lm_rows)?;
                let dp_rps = self.arena.alloc_typed::<f32>(lm_rows)?;
                unsafe {
                    self.runtime.memcpy_h2d_async(
                        dp_ids.as_mut_ptr(),
                        bytemuck::cast_slice(&pen_ids),
                        &self.stream,
                    )?;
                    self.runtime.memcpy_h2d_async(
                        dp_lens.as_mut_ptr(),
                        bytemuck::cast_slice(&pen_lens),
                        &self.stream,
                    )?;
                    self.runtime.memcpy_h2d_async(
                        dp_rps.as_mut_ptr(),
                        bytemuck::cast_slice(&pen_rps),
                        &self.stream,
                    )?;
                }
                (
                    dp_ids.as_ptr() as *const i32,
                    dp_lens.as_ptr() as *const i32,
                    dp_rps.as_ptr() as *const f32,
                    Q38_MAX_GPU_PENALTY_LEN as i32,
                )
            } else {
                (std::ptr::null(), std::ptr::null(), std::ptr::null(), 0)
            };

        // `#2032` pre-allocated persistent eager aux/MTP hidden buffers (zero lockless
        // hot-path `alloc_device`); capture `d_mtp_hidden` on BOTH intermediate & final prefill
        // chunks so MTP4 builds full prompt KV context via 2-stage KV-only prefill!
        self.ensure_eager_aux_capacity(total_tokens)?;
        let d_dspark_aux_mut: *mut c_void = if !self.spec_drafter.needs_dspark_aux() {
            std::ptr::null_mut()
        } else if let Some(ref b) = self.eager_dspark_aux {
            b.raw_mut_ptr()
        } else {
            std::ptr::null_mut()
        };
        let d_mtp_hidden_mut: *mut c_void = if !self.spec_drafter.needs_mtp_hidden() {
            std::ptr::null_mut()
        } else if let Some(ref b) = self.eager_mtp_hidden {
            b.raw_mut_ptr()
        } else {
            std::ptr::null_mut()
        };

        let h_mrope_base_pos = if any_nonzero_mrope_delta {
            &h_rope_pos
        } else {
            &h_pos
        };
        let (d_mrope_pos_3d_ptr, d_mrope_cos_sin_ptr) =
            if let Some(flat_3d) =
                q38_build_step_mrope_3d_positions(plan, h_mrope_base_pos, &row_offsets)?
            {
                let max_p = flat_3d.iter().copied().max().unwrap_or(0).max(0) as usize + 1;
                let cache_ptr = self.ensure_mrope_cos_sin_cache(max_p)?;
                let d_m = self.arena.alloc_typed::<i32>(flat_3d.len())?;
                unsafe {
                    self.runtime.memcpy_h2d_async(
                        d_m.as_mut_ptr(),
                        bytemuck::cast_slice(&flat_3d),
                        &self.stream,
                    )?;
                }
                (d_m.as_ptr() as *const i32, cache_ptr)
            } else {
                (std::ptr::null(), std::ptr::null())
            };

        // Pack & upload step metadata via pinned buffer.
        let b_tok = total_tokens * 4;
        let b_pos = total_tokens * 4;
        let b_rope_pos = if any_nonzero_mrope_delta {
            total_tokens * 4
        } else {
            0
        };
        let b_sm = total_tokens * 8;
        let b_cu = (num_seqs + 1) * 4;
        let b_st = num_seqs * 4;
        let b_prev = num_seqs * 4;
        let b_t2r = total_tokens * 4;
        let b_vis = total_tokens * 4;
        let b_seq_kv = num_seqs * 4;
        let b_bt = self.max_seq_slots * table_width * 4;
        let align8 = |x: usize| (x + 7) & !7;
        let mut off = 0usize;
        let o_tok = off; off = align8(off + b_tok);
        let o_pos = off; off = align8(off + b_pos);
        let o_rope_pos = off; off = align8(off + b_rope_pos);
        let o_sm = off; off = align8(off + b_sm);
        let o_cu = off; off = align8(off + b_cu);
        let o_st = off; off = align8(off + b_st);
        let o_prev = off; off = align8(off + b_prev);
        let o_t2r = off; off = align8(off + b_t2r);
        let o_vis = off; off = align8(off + b_vis);
        let o_seq_kv = off; off = align8(off + b_seq_kv);
        let o_bt = off; off = align8(off + b_bt);

        self.eager_pins.ensure_cap(&self.runtime, off)?;
        {
            let m = self.eager_pins.meta_buf.as_mut_slice();
            m[o_tok..o_tok + b_tok].copy_from_slice(bytemuck::cast_slice(&h_tok));
            m[o_pos..o_pos + b_pos].copy_from_slice(bytemuck::cast_slice(&h_pos));
            if b_rope_pos > 0 {
                m[o_rope_pos..o_rope_pos + b_rope_pos]
                    .copy_from_slice(bytemuck::cast_slice(&h_rope_pos));
            }
            m[o_sm..o_sm + b_sm].copy_from_slice(bytemuck::cast_slice(&h_sm));
            m[o_cu..o_cu + b_cu].copy_from_slice(bytemuck::cast_slice(&h_cu));
            m[o_st..o_st + b_st].copy_from_slice(bytemuck::cast_slice(&h_st));
            m[o_prev..o_prev + b_prev].copy_from_slice(bytemuck::cast_slice(&h_prev));
            m[o_t2r..o_t2r + b_t2r].copy_from_slice(bytemuck::cast_slice(&h_t2r));
            m[o_vis..o_vis + b_vis].copy_from_slice(bytemuck::cast_slice(&h_vis));
            m[o_seq_kv..o_seq_kv + b_seq_kv].copy_from_slice(bytemuck::cast_slice(&h_seq_kv));
            m[o_bt..o_bt + b_bt].copy_from_slice(bytemuck::cast_slice(&h_bt));
        }
        unsafe {
            let m = self.eager_pins.meta_buf.as_slice();
            self.runtime
                .memcpy_h2d_async(d_tok.as_mut_ptr(), &m[o_tok..o_tok + b_tok], &self.stream)?;
            self.runtime
                .memcpy_h2d_async(d_pos.as_mut_ptr(), &m[o_pos..o_pos + b_pos], &self.stream)?;
            if let Some(ref d_rp) = d_rope_pos {
                self.runtime.memcpy_h2d_async(
                    d_rp.as_mut_ptr(),
                    &m[o_rope_pos..o_rope_pos + b_rope_pos],
                    &self.stream,
                )?;
            }
            self.runtime
                .memcpy_h2d_async(d_sm.as_mut_ptr(), &m[o_sm..o_sm + b_sm], &self.stream)?;
            self.runtime
                .memcpy_h2d_async(d_cu.as_mut_ptr(), &m[o_cu..o_cu + b_cu], &self.stream)?;
            self.runtime
                .memcpy_h2d_async(d_st.as_mut_ptr(), &m[o_st..o_st + b_st], &self.stream)?;
            self.runtime
                .memcpy_h2d_async(d_prev.as_mut_ptr(), &m[o_prev..o_prev + b_prev], &self.stream)?;
            self.runtime
                .memcpy_h2d_async(d_t2r.as_mut_ptr(), &m[o_t2r..o_t2r + b_t2r], &self.stream)?;
            self.runtime
                .memcpy_h2d_async(d_vis.as_mut_ptr(), &m[o_vis..o_vis + b_vis], &self.stream)?;
            self.runtime.memcpy_h2d_async(
                d_seq_kv.as_mut_ptr(),
                &m[o_seq_kv..o_seq_kv + b_seq_kv],
                &self.stream,
            )?;
            self.runtime
                .memcpy_h2d_async(d_bt.as_mut_ptr(), &m[o_bt..o_bt + b_bt], &self.stream)?;
        }

        let d_rope_pos_ptr = d_rope_pos
            .as_ref()
            .map(|b| b.as_ptr() as *const i32)
            .unwrap_or(d_pos.as_ptr() as *const i32);

        let view = Q38StepView {
            total_tokens,
            num_seqs,
            max_seq_tokens,
            table_width,
            max_vis,
            is_all_single_token,
            is_spec_verify,
            has_prefill,
            in_cuda_graph: false,
            compute_lm_head: any_final,
            lm_head_all_rows,
            use_topk_extract,
            compute_lse,
            extract_k,
            d_token_ids: d_tok.as_ptr() as *const i32,
            d_positions: d_pos.as_ptr() as *const i32,
            d_rope_positions: d_rope_pos_ptr,
            d_slot_mapping: d_sm.as_ptr() as *const i64,
            d_cu_seqlens: d_cu.as_ptr() as *const i32,
            d_state_indices: d_st.as_ptr() as *const i32,
            d_prev_accepted_slots: d_prev.as_ptr() as *const i32,
            d_token_to_req: d_t2r.as_ptr() as *const i32,
            d_token_vis_lens: d_vis.as_ptr() as *const i32,
            d_seq_lens_kv: d_seq_kv.as_ptr() as *const i32,
            d_block_table: d_bt.as_ptr() as *const i32,
            d_dspark_aux: d_dspark_aux_mut,
            d_mtp_hidden: d_mtp_hidden_mut,
            d_out_ids: d_out_ids.as_mut_ptr() as *mut i32,
            d_out_vals: d_out_vals.as_mut_ptr() as *mut f32,
            d_out_topk_ids: d_out_tk_ids
                .as_ref()
                .map(|b| b.as_mut_ptr() as *mut i32)
                .unwrap_or(std::ptr::null_mut()),
            d_out_topk_vals: d_out_tk_vals
                .as_ref()
                .map(|b| b.as_mut_ptr() as *mut f32)
                .unwrap_or(std::ptr::null_mut()),
            d_lse_max: d_lse_max
                .as_ref()
                .map(|b| b.as_mut_ptr() as *mut f32)
                .unwrap_or(std::ptr::null_mut()),
            d_lse_sum_exp: d_lse_sum
                .as_ref()
                .map(|b| b.as_mut_ptr() as *mut f32)
                .unwrap_or(std::ptr::null_mut()),
            d_penalty_token_ids: d_pen_ids_ptr,
            d_penalty_lens: d_pen_lens_ptr,
            d_rep_penalties: d_pen_rps_ptr,
            max_penalty_len: max_pen_len,
            d_mrope_pos_3d: d_mrope_pos_3d_ptr,
            d_mrope_cos_sin: d_mrope_cos_sin_ptr,
        };
        let eager_meta = Q38EagerMeta {
            plan,
            h_cu_seqlens: &h_cu,
            h_state_indices: &h_st,
            h_prev_accepted_slots: &h_prev,
            h_token_vis_lens: &h_vis,
            h_token_to_req: &h_t2r,
            h_mid_ckpt_rel_offsets: &h_mid_ckpt_rel,
            h_mid_ckpt_slots: &h_mid_ckpt_slots,
        };

        {
            let cublas_arc = Arc::clone(&self.cublas);
            let cublas = cublas_arc
                .lock()
                .map_err(|_| Sm75Error::Internal("CublasHandle mutex poisoned".to_string()))?;
            unsafe {
                self.run_transformer_gpu(&cublas, &view, Some(&eager_meta))?;
            }
        }

        // Commit mid-chunk and boundary Pool3 GDN checkpoints before `!any_final` early return.
        for &(cslot, off) in &mid_commits {
            self.pool3_bank.mark_committed(cslot, off);
        }
        for &(slot, cslot, off) in &boundary_saves {
            self.save_pool3_checkpoint(slot, cslot, off)?;
        }

        if !any_final {
            let d_ctx_ptr = if self.spec_drafter.needs_dspark_aux() {
                d_dspark_aux_mut as *const c_void
            } else if self.spec_drafter.needs_mtp_hidden() {
                d_mtp_hidden_mut as *const c_void
            } else {
                std::ptr::null()
            };
            if self.spec_drafter.is_active() && !d_ctx_ptr.is_null() {
                // Synchronize transformer + reset StaticArena so `on_prefill_context` never
                // overlaps transformer arena inputs and always has the full arena available.
                self.stream.synchronize()?;
                self.arena.reset();
                let cublas_arc = Arc::clone(&self.cublas);
                let cublas = cublas_arc.lock().map_err(|_| {
                    Sm75Error::Internal("CublasHandle mutex poisoned".to_string())
                })?;
                let mut refs = SpecRuntimeRefs {
                    config: &self.config,
                    rank: self.rank as u32,
                    world_size: self.tp as u32,
                    device_id: self.device_id,
                    runtime: &self.runtime,
                    aot: &self.aot,
                    cublas: &cublas,
                    stream: &self.stream,
                    p2p_buffers: self.p2p_buffers.as_ref(),
                    nccl_comm: self.nccl_comm.as_ref(),
                    tp_sync: &self.tp_sync,
                    embed_tokens_tp: self.embed_tokens.as_ptr(),
                    vocab_start: self.vocab_offset as u32,
                    vocab_end: self.vocab_end as u32,
                    lm_head_tp: self.lm_head_tp.raw_fp16_ptr(),
                    lm_head_int8: self.lm_head_tp.as_shared_lm_head_int8(),
                    vocab_size: self.vocab_size as u32,
                    arena: &mut self.arena,
                };
                let p_slots: Vec<u32> = state_indices.iter().map(|&s| s as u32).collect();
                let p_counts: Vec<u32> =
                    plan.sequences.iter().map(|s| s.token_ids.len() as u32).collect();
                let p_tokens: Vec<u32> = plan
                    .sequences
                    .iter()
                    .flat_map(|s| s.token_ids.iter().copied())
                    .collect();
                self.spec_drafter.on_prefill_context_with_tokens(
                    &mut refs,
                    &p_slots,
                    &start_positions,
                    &p_counts,
                    d_ctx_ptr,
                    Some(&p_tokens),
                )?;
            }
            self.eager_pins.record_in_flight(&self.runtime, &self.stream)?;
            return Ok(ForwardOutput {
                emitted_tokens: vec![Vec::new(); num_seqs],
                accepted_drafts: vec![0; num_seqs],
                committed_slot_idx: vec![0; num_seqs],
                next_drafts: vec![Vec::new(); num_seqs],
                ..Default::default()
            });
        }

        let mut h_ids = vec![0i32; lm_rows];
        let mut h_vals = vec![0.0f32; lm_rows];
        let mut h_tk_ids = vec![0i32; if use_topk_extract { lm_rows * extract_k } else { 0 }];
        let mut h_tk_vals = vec![0.0f32; if use_topk_extract { lm_rows * extract_k } else { 0 }];
        let mut h_lse_max = vec![0.0f32; if compute_lse { lm_rows } else { 0 }];
        let mut h_lse_sum = vec![0.0f32; if compute_lse { lm_rows } else { 0 }];

        unsafe {
            if use_topk_extract {
                self.runtime.memcpy_d2h_async(
                    bytemuck::cast_slice_mut(&mut h_tk_ids),
                    d_out_tk_ids.as_ref().unwrap().as_ptr(),
                    &self.stream,
                )?;
                self.runtime.memcpy_d2h_async(
                    bytemuck::cast_slice_mut(&mut h_tk_vals),
                    d_out_tk_vals.as_ref().unwrap().as_ptr(),
                    &self.stream,
                )?;
            } else {
                self.runtime.memcpy_d2h_async(
                    bytemuck::cast_slice_mut(&mut h_ids),
                    d_out_ids.as_ptr(),
                    &self.stream,
                )?;
                self.runtime.memcpy_d2h_async(
                    bytemuck::cast_slice_mut(&mut h_vals),
                    d_out_vals.as_ptr(),
                    &self.stream,
                )?;
            }
            if compute_lse {
                self.runtime.memcpy_d2h_async(
                    bytemuck::cast_slice_mut(&mut h_lse_max),
                    d_lse_max.as_ref().unwrap().as_ptr(),
                    &self.stream,
                )?;
                self.runtime.memcpy_d2h_async(
                    bytemuck::cast_slice_mut(&mut h_lse_sum),
                    d_lse_sum.as_ref().unwrap().as_ptr(),
                    &self.stream,
                )?;
            }
        }
        self.stream.synchronize()?;
        self.arena.reset();

        // NOTE: Do NOT call `on_prefill_context` here — `finalize_and_propose` ->
        // `propose_after_step` -> `propose_with_probs` ingests `committed_counts` ONCE for all
        // sequences (fixing double-ingestion of final prefill chunks!).
        let d_aux = d_dspark_aux_mut as *const c_void;
        let d_mtp = d_mtp_hidden_mut as *const c_void;

        self.finalize_and_propose(
            plan,
            &state_indices,
            &row_offsets,
            &start_positions,
            lm_rows,
            lm_head_all_rows,
            use_topk_extract,
            extract_k,
            &h_ids,
            &h_vals,
            &h_tk_ids,
            &h_tk_vals,
            &h_lse_max,
            &h_lse_sum,
            d_aux,
            d_mtp,
        )
    }

    fn pool3_host_snapshot(&self, hash: u64) -> Option<(u32, std::sync::Weak<()>)> {
        self.pool3_bank.host_snapshot(hash)
    }

    fn execute_pool3_ops(&mut self, ops: &[Pool3OpKind]) -> Result<usize> {
        let mut count = 0usize;
        for op in ops {
            match op {
                Pool3OpKind::Save {
                    ckpt_slot,
                    block_hash,
                    ..
                } => {
                    // Forwarded in PreForward right before `forward_step` captures directly into
                    // `ckpt_slot`: register `block_hash` without running a redundant GPU copy!
                    if *ckpt_slot >= 0 {
                        self.pool3_bank
                            .register_slot_hash(*ckpt_slot as usize, *block_hash);
                        count += 1;
                    }
                }
                Pool3OpKind::Restore {
                    seq_id,
                    token_offset,
                    gdn_state_slot,
                    ple_state_slot: _,
                    ckpt_slot,
                    block_hash,
                    from_host_payload,
                } => {
                    if *ckpt_slot >= 0
                        && !self.pool3_bank.restore_offset_matches(
                            *ckpt_slot as usize,
                            *block_hash,
                            *token_offset,
                            *from_host_payload,
                        )
                    {
                        tracing::warn!(
                            rank = self.rank, seq_id, block_hash, ckpt_slot, token_offset, from_host_payload,
                            host_slots = self.pool3_bank.host_spill.len(),
                            host_cap = self.pool3_bank.max_host_spill_slots,
                            "Q38 Pool3 restore rejected before state copy: missing or mismatched source"
                        );
                        continue;
                    }
                    if *ckpt_slot >= 0 {
                        if self.restore_pool3_checkpoint_with_hash(
                            Some(*block_hash),
                            *ckpt_slot as usize,
                            *gdn_state_slot,
                            *from_host_payload,
                        )? && self
                            .pool3_bank
                            .has_committed(*ckpt_slot as usize, *token_offset as i32)
                        {
                            if *gdn_state_slot >= 0 {
                                let slot = (*gdn_state_slot as usize) % self.max_seq_slots;
                                self.clear_non_ckpt_slot_state(slot, *seq_id);
                            }
                            count += 1;
                        }
                    }
                }
                Pool3OpKind::Evict {
                    ckpt_slot,
                    block_hash,
                } => {
                    if *ckpt_slot >= 0 {
                        if self.evict_pool3_checkpoint_with_hash(
                            Some(*block_hash),
                            *ckpt_slot as usize,
                        )? {
                            count += 1;
                        }
                    }
                }
            }
        }
        Ok(count)
    }

    fn execute_kv_block_dma(&mut self, ops: &[KvBlockDmaOp]) -> Result<Vec<usize>> {
        if ops.is_empty() {
            return Ok(Vec::new());
        }
        self.runtime.set_device(self.device_id)?;
        let kv_row_bytes: usize = match self.kv_dtype {
            KvCacheDType::Fp16 => self.meta.head_dim * 2,
            KvCacheDType::Fp8 => self.meta.head_dim,
            KvCacheDType::Nvfp4 => 144,
        };
        let one_kv_block = QWEN38_PAGE_SIZE * self.attn_kv_heads * kv_row_bytes;
        let payload_per_rank = Qwen38FullGpuRunner::kv_block_payload_bytes_per_rank(self);
        let mut copied_per_op = Vec::with_capacity(ops.len());
        let mut any_copied = false;

        if let Some(copy) = &self.peer_copy {
            copy.begin(&self.stream)?;
        }
        while copied_per_op.len() < ops.len() {
            let op = &ops[copied_per_op.len()];
            if op.gpu_block_id < 0 || op.host_ptr_addr == 0 || payload_per_rank == 0 {
                copied_per_op.push(0);
                continue;
            }
            let bid = op.gpu_block_id as usize;
            if (bid as u64) >= self.num_kv_blocks {
                return Err(Sm75Error::InvalidConfig(format!(
                    "Qwen38 KvBlockDmaOp gpu_block_id={bid} >= num_kv_blocks={}",
                    self.num_kv_blocks
                )));
            }
            let rank_base =
                compute_rank_kv_dma_offset(self.rank, self.tp, payload_per_rank, op.byte_len)?;

            if let Some(copy) = &self.peer_copy {
                // SAFETY: the block index and rank payload were validated above.
                let transferred = unsafe {
                    let segments = self.kv_pools.iter().flat_map(|pool| {
                        let segment = |buf: &DeviceBuffer, len: usize| {
                            (
                                buf.raw_mut_ptr()
                                    .cast::<u8>()
                                    .add(op.gpu_block_id as usize * len),
                                len,
                            )
                        };
                        let kv = [
                            segment(&pool.k_cache, one_kv_block),
                            segment(&pool.v_cache, one_kv_block),
                        ];
                        kv.into_iter()
                    });
                    copy.transfer(
                        &ops[copied_per_op.len()..],
                        payload_per_rank,
                        self.num_kv_blocks,
                        segments,
                    )?
                };
                if transferred > 0 {
                    any_copied = true;
                    copied_per_op.resize(copied_per_op.len() + transferred, payload_per_rank);
                    continue;
                }
            }
            let mut host_off = 0usize;
            unsafe {
                for pool in &self.kv_pools {
                    let k_dev = (pool.k_cache.as_ptr() as *const u8).add(bid * one_kv_block);
                    let v_dev = (pool.v_cache.as_ptr() as *const u8).add(bid * one_kv_block);
                    match op.direction {
                        KvDmaDirection::GpuToCpu => {
                            let h_k = std::slice::from_raw_parts_mut(
                                (op.host_ptr_addr + rank_base + host_off) as *mut u8,
                                one_kv_block,
                            );
                            self.runtime
                                .memcpy_d2h_async(h_k, k_dev as *const c_void, &self.stream)?;
                            host_off += one_kv_block;
                            let h_v = std::slice::from_raw_parts_mut(
                                (op.host_ptr_addr + rank_base + host_off) as *mut u8,
                                one_kv_block,
                            );
                            self.runtime
                                .memcpy_d2h_async(h_v, v_dev as *const c_void, &self.stream)?;
                            host_off += one_kv_block;
                        }
                        KvDmaDirection::CpuToGpu => {
                            let h_k = std::slice::from_raw_parts(
                                (op.host_ptr_addr + rank_base + host_off) as *const u8,
                                one_kv_block,
                            );
                            self.runtime
                                .memcpy_h2d_async(k_dev as *mut c_void, h_k, &self.stream)?;
                            host_off += one_kv_block;
                            let h_v = std::slice::from_raw_parts(
                                (op.host_ptr_addr + rank_base + host_off) as *const u8,
                                one_kv_block,
                            );
                            self.runtime
                                .memcpy_h2d_async(v_dev as *mut c_void, h_v, &self.stream)?;
                            host_off += one_kv_block;
                        }
                    }
                }
            }
            any_copied = true;
            copied_per_op.push(host_off);
        }

        if let Some(copy) = &self.peer_copy {
            copy.finish(&self.stream)?;
        }
        if any_copied {
            self.stream.synchronize()?;
        }
        Ok(copied_per_op)
    }

    fn kv_block_payload_bytes_per_rank(&self) -> usize {
        Qwen38FullGpuRunner::kv_block_payload_bytes_per_rank(self)
    }

    fn set_grammar_mask_hook(&mut self, hook: Option<&GrammarMaskHook>) -> Result<()> {
        self.grammar_mask_hook = hook.filter(|h| h.has_any_mask()).cloned();
        Ok(())
    }

    fn pack_cache_status(&self) -> Option<PackCacheStatus> {
        Some(self.pack_cache_status.clone())
    }
}

#[cfg(test)]
mod qwen38_full_tests {
    use super::*;
    use sm75_cuda::DEFAULT_MOCK_T10_MEM_BYTES;
    use sm75_loader::f16_bits_to_f32;

    #[test]
    fn q38_dense_table_slice_requires_in_order_adjacent_slots() {
        assert_eq!(q38_dense_table_start(&[0, 1]), Some(0));
        assert_eq!(q38_dense_table_start(&[3]), Some(3));
        assert_eq!(q38_dense_table_start(&[2, 3]), Some(2));
        for slots in [&[1, 0][..], &[0, 2], &[1, 1], &[-1], &[]] {
            assert_eq!(q38_dense_table_start(slots), None);
        }
    }

    #[test]
    fn q38_profile_reuses_events_and_resets_phase_totals() {
        let rt = CudaRuntime::new_mock(1, DEFAULT_MOCK_T10_MEM_BYTES);
        let stream = rt.create_stream().unwrap();
        let mut profile = Q38PrefillProfile::new(&rt, 1).unwrap();
        profile.begin(&stream).unwrap();
        for phase in ["mlp", "tp_post_mlp", "mlp"] {
            profile.mark(&stream, phase).unwrap();
        }
        let totals = profile.finish().unwrap();
        assert_eq!(totals["mlp"], (2, 0.0));
        assert_eq!(totals["tp_post_mlp"].0, 1);
        profile.begin(&stream).unwrap();
        profile.mark(&stream, "fa2_dcp").unwrap();
        let totals = profile.finish().unwrap();
        assert_eq!(totals.len(), 1);
        assert_eq!(totals["fa2_dcp"].0, 1);
        profile.begin(&stream).unwrap();
        for phase in [
            "embedding",
            "attention_projection_kv",
            "dcp_gather",
            "fa2_dcp",
            "dcp_reduce",
            "attention_remaining",
            "attention_output",
            "tp_nccl",
            "tp_post_attention",
            "mlp",
            "tp_nccl",
            "tp_post_mlp",
        ] {
            profile.mark(&stream, phase).unwrap();
        }
        assert_eq!(profile.finish().unwrap()["tp_nccl"].0, 2);
    }

    fn assert_send_sync_model<T: ModelForward + Send + Sync>() {}

    #[test]
    fn qwen38_full_gpu_runner_satisfies_contract_c_r2_2_traits() {
        assert_send_sync_model::<Qwen38FullGpuRunner>();
    }

    #[test]
    fn qwen38_tp_shard_layout_matches_tp1_tp2_tp4_tp8_and_dcp1_dcp2_dcp4() {
        let tp1 = compute_qwen38_tp_shard_layout(0, 1, 1, QWEN38_VOCAB_SIZE).unwrap();
        assert_eq!(
            (tp1.dcp, tp1.dcp_rank, tp1.head_tp, tp1.q_local, tp1.kv_local, tp1.inter_local, tp1.vocab_local),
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
            assert_eq!((s.dcp * s.q_local) / s.kv_local, 6); // GQA ratio 6 <= QSA_BLOCK_M=8
        }

        // TP4 + DCP4: head_tp = 1, kv_local = 4, kv_rank = 0.
        let tp4_d4 = compute_qwen38_tp_shard_layout(3, 4, 4, QWEN38_VOCAB_SIZE).unwrap();
        assert_eq!((tp4_d4.dcp, tp4_d4.dcp_rank, tp4_d4.head_tp, tp4_d4.q_local, tp4_d4.kv_local, tp4_d4.kv_rank), (4, 3, 1, 6, 4, 0));

        // TP8 + DCP1 replicates KV across pairs (`kv_rank = (rank * 4) / 8`).
        let tp8_r0 = compute_qwen38_tp_shard_layout(0, 8, 1, QWEN38_VOCAB_SIZE).unwrap();
        let tp8_r1 = compute_qwen38_tp_shard_layout(1, 8, 1, QWEN38_VOCAB_SIZE).unwrap();
        let tp8_r7 = compute_qwen38_tp_shard_layout(7, 8, 1, QWEN38_VOCAB_SIZE).unwrap();
        assert_eq!((tp8_r0.q_local, tp8_r0.kv_local, tp8_r0.kv_rank, tp8_r0.inter_local), (3, 1, 0, 2176));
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
    fn q38_pool3_eviction_skips_pinned_snapshots_and_rejects_full_batch() {
        let rt = CudaRuntime::new_mock(1, DEFAULT_MOCK_T10_MEM_BYTES);
        let stream = rt.create_stream().unwrap();
        let mut bank = Q38Pool3CheckpointBank::with_host_spill_cap(1, 1, 16, 1, 2);
        bank.ensure_slot(&rt, &stream, 0).unwrap();
        let spill = |bank: &mut Q38Pool3CheckpointBank, hash| {
            bank.mark_committed_with_hash(0, 384, Some(hash));
            bank.spill_slot_to_host(&rt, &stream, Some(hash), 0)
                .unwrap()
        };
        assert!(spill(&mut bank, 1));
        assert!(spill(&mut bank, 2));
        assert!(bank.restore_offset_matches(0, 1, 384, true));
        assert!(!bank.restore_offset_matches(0, 1, 320, true));
        assert!(!bank.restore_offset_matches(0, 7, 384, true));
        let (offset, first) = bank.host_snapshot(1).unwrap();
        assert_eq!(offset, 384);
        let second = bank.host_snapshot(2).unwrap().1;
        let pin = first.upgrade().unwrap();
        assert!(spill(&mut bank, 3));
        assert!(second.upgrade().is_none());
        let third = bank.host_snapshot(3).unwrap().1.upgrade().unwrap();
        assert!(!spill(&mut bank, 4));
        assert!(!spill(&mut bank, 1));
        assert_eq!(bank.host_spill.len(), 2);
        assert!(!bank.has_committed(0, -1));
        assert!(bank
            .restore_host_to_gpu_slot(&rt, &stream, Some(1), 0)
            .unwrap());
        assert!(bank.restore_offset_matches(0, 1, 384, false));
        assert!(!bank.restore_offset_matches(0, 1, 320, false));
        assert!(!bank.restore_offset_matches(0, 1, u32::MAX, false));
        drop(pin);
        assert!(spill(&mut bank, 4));
        assert!(first.upgrade().is_none());
        assert_eq!(Arc::strong_count(&third), 2);
        assert_eq!(bank.host_spill_lru, [3, 4]);
    }

    #[test]
    fn qwen38_pool3_gdn_checkpoint_bank_enforces_max_slots_single_alloc_and_budget() {
        let rt = CudaRuntime::new_mock(1, DEFAULT_MOCK_T10_MEM_BYTES);
        let stream = rt.create_stream().unwrap();
        let mut bank = Q38Pool3CheckpointBank::new(4, 12, 2560, 4);
        assert_eq!(bank.capacity_slots, 0);
        assert!(!bank.has_committed(1, 2048));
        bank.ensure_slot(&rt, &stream, 1).unwrap();
        assert_eq!(bank.capacity_slots, 4);
        // Hard upper-bound guard rejects `ckpt_slot >= max_slots`.
        assert!(bank.ensure_slot(&rt, &stream, 4).is_err());
        assert!(bank.ensure_slot(&rt, &stream, 9).is_err());

        bank.mark_committed(1, 2048);
        assert!(bank.has_committed(1, 2048));
        assert!(!bank.has_committed(1, 4096));
        bank.evict(1);
        assert!(!bank.has_committed(1, 2048));

        // Verify Qwen3.8 TP4 default Pool3 reservation (8 slots ~= 294 MiB).
        let bytes = Q38Pool3CheckpointBank::bytes_for_slots(
            48,
            12,
            2560,
            DEFAULT_QWEN38_POOL3_MAX_SLOTS,
        );
        assert!(bytes > 280 * 1024 * 1024 && bytes < 310 * 1024 * 1024);

        // Verify TP4/TP8 multi-rank KV DMA disjoint host offsets for Qwen3.8 FP8 KV blocks.
        let payload = 16 * 2 * QWEN38_PAGE_SIZE * 1 * 256; // 131,072 B/rank
        for r in 0..4 {
            assert_eq!(
                compute_rank_kv_dma_offset(r, 4, payload, payload * 4).unwrap(),
                r * payload
            );
        }
        assert!(compute_rank_kv_dma_offset(3, 4, payload, payload * 3).is_err());

        // Verify real D2H spill -> GPU zeroing -> H2D restore bit-exact roundtrip + LRU cap,
        // including PreForward `register_slot_hash` -> `ensure_slot` -> `mark_committed` preserving `block_hash`.
        let mut spill_bank = Q38Pool3CheckpointBank::with_host_spill_cap(2, 1, 16, 2, 2);
        spill_bank.register_slot_hash(0, 0xAA01);
        spill_bank.ensure_slot(&rt, &stream, 0).unwrap();
        let ssm_b = spill_bank.ssm_slot_bytes();
        let conv_b = spill_bank.conv_slot_bytes();
        let pat_ssm: Vec<u8> = (0..ssm_b).map(|i| ((i * 7 + 3) & 0xFF) as u8).collect();
        let pat_conv: Vec<u8> = (0..conv_b).map(|i| ((i * 13 + 5) & 0xFF) as u8).collect();
        unsafe {
            rt.memcpy_h2d_async(spill_bank.gdn_ssm[0].raw_mut_ptr(), &pat_ssm, &stream)
                .unwrap();
            rt.memcpy_h2d_async(spill_bank.gdn_conv[0].raw_mut_ptr(), &pat_conv, &stream)
                .unwrap();
        }
        spill_bank.mark_committed(0, 2048);
        assert!(spill_bank.gpu_slot_matches_hash(0, 0xAA01));
        // Empty slot 1 must NOT spill garbage.
        assert!(!spill_bank
            .spill_slot_to_host(&rt, &stream, Some(0xDEAD), 1)
            .unwrap());
        assert!(!spill_bank.host_spill.contains_key(&0xDEAD));
        // Occupied slot 0 spills to host RAM cleanly.
        assert!(spill_bank
            .spill_slot_to_host(&rt, &stream, Some(0xAA01), 0)
            .unwrap());
        assert!(!spill_bank.has_committed(0, -1));
        assert!(spill_bank.host_spill.contains_key(&0xAA01));

        // Restore host snapshot 0xAA01 into a DIFFERENT GPU slot (slot 1) and verify bit-exact!
        assert!(spill_bank
            .restore_host_to_gpu_slot(&rt, &stream, Some(0xAA01), 1)
            .unwrap());
        assert!(spill_bank.gpu_slot_matches_hash(1, 0xAA01));
        assert!(spill_bank.has_committed(1, 2048));
        let mut got_ssm = vec![0u8; ssm_b];
        let mut got_conv = vec![0u8; conv_b];
        unsafe {
            let s_src = (spill_bank.gdn_ssm[0].as_ptr() as *const u8).add(ssm_b) as *const c_void;
            let c_src = (spill_bank.gdn_conv[0].as_ptr() as *const u8).add(conv_b) as *const c_void;
            rt.memcpy_d2h_async(&mut got_ssm, s_src, &stream).unwrap();
            rt.memcpy_d2h_async(&mut got_conv, c_src, &stream).unwrap();
        }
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
        assert_eq!(spill_bank.host_spill.len(), 2);
        assert!(!spill_bank.host_spill.contains_key(&0xAA01));
        assert!(spill_bank.host_spill.contains_key(&0xAA02));
        assert!(spill_bank.host_spill.contains_key(&0xAA03));
    }

    #[test]
    fn qwen38_spec_verify_and_graph_bucket_keys_exact() {
        let (emitted, acc, bonus, commit_idx) =
            q38_verify_draft_rows(&[10, 20, 99, 40], &[10, 20, 30]);
        assert_eq!(emitted, vec![10, 20, 99]);
        assert_eq!((acc, bonus, commit_idx), (2, 99, 2));

        let k_greedy = q38_encode_graph_bucket_key(1, 1, false, false, 0);
        let k_tier1 = q38_encode_graph_bucket_key(1, 1, false, false, 1);
        let k_spec = q38_encode_graph_bucket_key(8, 1, true, false, 0);
        let k_topk = q38_encode_graph_bucket_key(1, 1, false, true, 0);
        assert_ne!(k_greedy, k_tier1);
        assert_ne!(k_greedy, k_spec);
        assert_ne!(k_greedy, k_topk);
        assert_eq!(q38_decode_graph_ctx_tier(17), (0, 256));
        assert_eq!(q38_decode_graph_ctx_tier(512), (1, 1024));
        assert_eq!(q38_decode_graph_ctx_tier(2048), (2, 4096));
    }

    #[test]
    fn qwen38_nvfp4_sk_policy_and_dspark_taps_exact() {
        assert_eq!(QWEN38_AUX_TARGET_LAYERS, [5, 19, 33, 47, 61]);
        // Every Qwen3.8-27B NVFP4 MLP (`gate_up`/`down`) and vocab-sharded `lm_head` shape across
        // TP1/2/4/8 must run deterministic `use_stream_k = 0` at `M = 1, 8, 31, 32, 64, 69`.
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
        // 1. Delta block_table upload span math: 0 B steady-state, 4 B page growth,
        //    full re-upload on mid-table block replacement or shrink.
        let mut cached = vec![-1i32; 64];
        assert_eq!(q38_compute_block_table_upload_span(&[], &cached, 0, 64), None);
        let bt5 = [10, 11, 12, 13, 14];
        assert_eq!(q38_compute_block_table_upload_span(&bt5, &cached, 0, 64), Some((0, 5)));
        cached[..5].copy_from_slice(&bt5);
        assert_eq!(q38_compute_block_table_upload_span(&bt5, &cached, 5, 64), None);
        let bt6 = [10, 11, 12, 13, 14, 15];
        assert_eq!(q38_compute_block_table_upload_span(&bt6, &cached, 5, 64), Some((5, 6)));
        cached[5] = 15;
        // Mid-table physical block replacement triggers full re-upload `(0, 6)`.
        let bt6_swapped = [10, 11, 99, 13, 14, 15];
        assert_eq!(
            q38_compute_block_table_upload_span(&bt6_swapped, &cached, 6, 64),
            Some((0, 6))
        );
        // Rollback/shrink triggers full re-upload `(0, 2)`.
        let bt2 = [10, 11];
        assert_eq!(q38_compute_block_table_upload_span(&bt2, &cached, 6, 64), Some((0, 2)));
        let bt90: Vec<i32> = (0..90).collect();
        cached.copy_from_slice(&bt90[..64]);
        assert_eq!(q38_compute_block_table_upload_span(&bt90, &cached, 64, 64), None);

        // 2. GrammarMaskHook FP16 shard masking across TP shard offsets.
        let mut hook = GrammarMaskHook::new(64, 2);
        let mask_words: Arc<[u32]> = Arc::from([0u32, (1u32 << 2) | (1u32 << 5)]); // global 34 & 37 allowed
        hook.set_slot_mask(0, Some(mask_words));
        let mut rank1_logits = vec![0x3C00u16; 32]; // vocab_offset = 32 -> global 32..64
        let masked = q38_apply_grammar_mask_f16_shard(&hook, 0, 32, &mut rank1_logits);
        assert_eq!(masked, 30);
        assert_eq!(rank1_logits[2], 0x3C00u16); // global 34 kept
        assert_eq!(rank1_logits[5], 0x3C00u16); // global 37 kept
        assert_eq!(rank1_logits[0], 0xFC00u16); // global 32 -> -inf
        assert_eq!(q38_enforce_grammar_token(&hook, 0, 3, 64), 34);
        assert_eq!(q38_enforce_grammar_token(&hook, 0, 37, 64), 37);

        // 3. Q38PackMeta roundtrip serialization.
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

            // Negative pos, OOB pos, and negative physical block ID all safely yield -1.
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
        // 1. Restore gate prevents multi-chunk prefill continuation or forward-export overwrite.
        assert!(q38_should_restore_pool3_in_forward_step(Some(1), 2, 384, 0, 384, true));
        assert!(!q38_should_restore_pool3_in_forward_step(Some(2), 2, 384, 0, 384, true));
        assert!(!q38_should_restore_pool3_in_forward_step(Some(1), 2, 384, 0, 1024, true));
        assert!(!q38_should_restore_pool3_in_forward_step(Some(1), 2, 0, 0, 0, true));
        assert!(!q38_should_restore_pool3_in_forward_step(Some(1), 2, 384, 0, 384, false));

        // 2. Host slot isolation wipes seen tokens, resets block_table upload cursor, and isolates sibling slots.
        let mut slot_owner = vec![Some(10u64), Some(20u64)];
        let mut slot_uploaded_bt_len = vec![12usize, 6usize];
        let mut seq_seen_tokens = vec![HashSet::from([7u32, 8, 9]), HashSet::from([50u32])];
        q38_clear_slot_host_tracking(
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
        // Resetting upload cursor forces full [0..4] upload on next decode graph step.
        let cached = [10i32, 11, 12, 13];
        assert_eq!(
            q38_compute_block_table_upload_span(&[10, 11, 12, 99], &cached, slot_uploaded_bt_len[0], 64),
            Some((0, 4))
        );

        // 3. Logprobs entry handles exact finite clamp <= 0.0, +inf overflow, -inf filtering, and empty slices.
        let e_clamp = q38_build_token_logprob_entry(5, &[5, 6], &[4.0, 2.0], 3.999_999, 2);
        assert_eq!(e_clamp.logprob, 0.0f32);
        assert!(e_clamp.top_logprobs.iter().all(|&(_, lp)| lp.is_finite() && lp <= 0.0));

        let e_inf = q38_build_token_logprob_entry(
            10,
            &[10, 20, 30, 40],
            &[f32::INFINITY, f32::INFINITY, 2.0, f32::NEG_INFINITY],
            f32::INFINITY,
            4,
        );
        let exp_tie = -(2.0f32).ln();
        assert!((e_inf.logprob - exp_tie).abs() < 1e-6);
        assert_eq!(e_inf.top_logprobs.len(), 3); // -inf entry excluded
        assert_eq!(e_inf.top_logprobs[2], (30, -100.0));

        let e_empty = q38_build_token_logprob_entry(9, &[], &[], f32::NAN, 4);
        assert_eq!(e_empty.logprob, -100.0f32);
        assert!(e_empty.top_logprobs.is_empty());

        // 4. TP4 greedy parity between logprobs=false (`reduce_vocab_argmax_batch`) and logprobs=true (`merge_vocab_topk_batch`).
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
        // 25 MiB cap (`26_214_400` elems) fits `M=4096` and `M=5120` at `K=5120` in 1 single pass!
        assert_eq!(q38_int8_chunk_rows(Q38_INT8_ACT_SCRATCH_MAX_ELEMS, 5120), 5120);
        assert_eq!(q38_int8_chunk_rows(Q38_INT8_ACT_SCRATCH_MAX_ELEMS, 5120) % 64, 0);

        // Non-multiple raw row counts (`26_214_400 / 4352 = 6023`) round down cleanly to a multiple of 64 (`6016`).
        let cm_inter = q38_int8_chunk_rows(Q38_INT8_ACT_SCRATCH_MAX_ELEMS, 4352);
        assert_eq!(cm_inter, 6016);
        assert_eq!(cm_inter % 64, 0);
        assert!(cm_inter * 4352 <= Q38_INT8_ACT_SCRATCH_MAX_ELEMS);

        // Small capacities yielding `< 64` rows preserve exact raw count without rounding to 0.
        assert_eq!(q38_int8_chunk_rows(32 * 5120, 5120), 32);
        assert_eq!(q38_int8_chunk_rows(17 * 5120, 5120), 17);
    }

    #[test]
    fn q38_c203_bounded_32mib_vision_scatter_and_tail_chunk_mrope() {
        use sm75_core::SequenceStep;

        // 1. Staging chunk math stays strictly `<= 32 MiB` (incl. 256 B StaticArena alignment)
        //    for both patch_embeds (`extra=0`) and DeepStack (`extra=4`), even for 64+ high-res images.
        let h = 5120usize;
        let row_bytes = h * 2; // 10_240 B
        let vis_rows = q38_vision_stage_chunk_rows(row_bytes, 0, 256 * 1024 * 1024);
        assert_eq!(vis_rows, 3276);
        assert!(vis_rows * row_bytes <= Q38_VISION_STAGE_MAX_BYTES);
        assert!(((vis_rows * row_bytes + 255) & !255) <= Q38_VISION_STAGE_MAX_BYTES);

        let ds_rows = q38_vision_stage_chunk_rows(row_bytes, 4, 256 * 1024 * 1024);
        assert_eq!(ds_rows, 3275);
        let ds_aligned = ((ds_rows * row_bytes + 255) & !255) + ((ds_rows * 4 + 255) & !255);
        assert!(ds_aligned <= Q38_VISION_STAGE_MAX_BYTES);

        // Tight arena remaining budget (`4 MiB`) automatically shrinks staging slice to fit.
        let tight_avail = 4 * 1024 * 1024;
        let tight_ds_rows = q38_vision_stage_chunk_rows(row_bytes, 4, tight_avail);
        let tight_ds_aligned =
            ((tight_ds_rows * row_bytes + 255) & !255) + ((tight_ds_rows * 4 + 255) & !255);
        assert!(tight_ds_aligned <= tight_avail);

        // 2. Text-only tail chunk after images: empty `patch_embeds_f16` & `vision_token_positions`,
        //    full chunk-length `mrope_pos_ids[0..3]` -> skips scatter while STILL preserving 3D MRoPE.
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

        // 3. Mixed batch (1 decode seq + 1 multimodal prefill tail chunk) merges 1D decode pos
        //    as `(pos, pos, pos)` alongside the prefill chunk's 3D MRoPE coordinates.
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
        // Decode token 0 has identical (t, h, w) = (50, 50, 50).
        assert_eq!(flat_mixed[0], 50);
        assert_eq!(flat_mixed[1 + tail_len], 50);
        assert_eq!(flat_mixed[2 * (1 + tail_len)], 50);

        // 4. End-to-end MockCpu StaticArena bounded scatter: 4000 visual tokens (`40 MiB` > `32 MiB`)
        //    scattered across non-contiguous chunk-relative positions inside a tight `80 MiB` arena
        //    succeeds with `<= 32 MiB` staging peak and bit-exact destination rows!
        let rt = CudaRuntime::new_mock(1, DEFAULT_MOCK_T10_MEM_BYTES);
        let stream = rt.create_stream().unwrap();
        let total_toks = 4096usize;
        let mut arena = StaticArena::new(&rt, 80 * 1024 * 1024).unwrap();
        let d_residual = arena.alloc(total_toks * row_bytes).unwrap(); // 40 MiB
        unsafe {
            rt.memset_zero_async(d_residual.as_mut_ptr(), total_toks * row_bytes, &stream)
                .unwrap();
        }
        let n_vis = 4000usize; // 40 MiB > 32 MiB -> forces 2 bounded H2D slices!
        let mut vis_positions = Vec::with_capacity(n_vis);
        for i in 0..n_vis {
            // Insert a 16-token text gap halfway through to test multi-run D2D coalescing.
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
            q38_scatter_vision_embeds_bounded(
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
        // Verify text tokens stayed 0 and boundary/straddling visual tokens are bit-exact.
        assert_eq!(host_res[0], 0);
        assert_eq!(host_res[2008 * h], 0);
        for check_r in [0usize, 1999, 2000, 3275, 3276, 3999] {
            let dst = vis_positions[check_r] as usize;
            let tag = ((check_r + 1) & 0xFFFF) as u16;
            assert_eq!(host_res[dst * h], tag);
            assert_eq!(host_res[dst * h + h - 1], tag ^ 0x5A5A);
        }
        // Verify MAX_VISION_IMAGES clamp supports 64 & 128 without any legacy 8-image cap.
        assert_eq!(64u32.clamp(1, MAX_VISION_IMAGES), 64);
        assert_eq!(128u32.clamp(1, MAX_VISION_IMAGES), 128);
    }

    #[test]
    fn q38_c301_decode_mrope_delta_and_mixed_batch_continuity() {
        // Verify Qwen3.8 mixed batch preserves `(pos + delta).max(0)` on concurrent multimodal
        // decode tokens while keeping linear KV positions untouched and prefill 3D MRoPE intact.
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
                sm75_core::step::SequenceStep {
                    seq_id: 1,
                    token_ids: vec![77],
                    context_len: (decode_linear_pos + 1) as u32,
                    is_prefill: false,
                    is_final_prefill_chunk: true,
                    mrope_position_delta: decode_delta,
                    ..Default::default()
                },
                sm75_core::step::SequenceStep {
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
        // Decode token 0 uses `(75, 75, 75)` = `(pos + delta)` across all 3 axes.
        assert_eq!(flat[0], 75);
        assert_eq!(flat[n], 75);
        assert_eq!(flat[2 * n], 75);
        // Prefill chunk tokens 1..=8 keep their exact 3D MRoPE coordinates (`20..28`).
        assert_eq!(flat[1], 20);
        assert_eq!(flat[n + 1], 20);
        assert_eq!(flat[2 * n + 1], 20);
    }
}
