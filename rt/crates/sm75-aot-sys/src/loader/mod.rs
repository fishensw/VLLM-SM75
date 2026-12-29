//! Dynamic loader (`libloading`) and typed wrappers for `libvllm_sm75_aot.so`.

mod ffi_types;
mod ops_gdn;
mod ops_gemm;
mod ops_hc_ple;
mod ops_moe;
mod ops_norm_vit_dflash;
mod ops_p2p;
mod ops_qsa;

use self::ffi_types::*;
use crate::types::{Sm75Status, SM75_AOT_ABI_VERSION, SM75_OK};
use libloading::Library;
use sm75_core::{Result, Sm75Error};
use std::path::{Path, PathBuf};

/// Per-token workspace size in bytes required by `sm75_qsa_topk_fast` (128B aligned).
pub const SM75_QSA_TOPK_FAST_WS_PER_TOKEN: usize = 73_856;

/// Dynamically loaded `libvllm_sm75_aot.so` holding verified C-ABI v1 entry points.
pub struct Sm75AotLibrary {
    pub(super) loaded_path: PathBuf,
    pub(super) humming_lib_path: Option<PathBuf>,
    pub(super) abi_version: i32,
    pub(super) fn_verify_device: FnVerifyDevice,
    pub(super) fn_topk_softmax: Option<FnTopkSoftmax>,
    pub(super) fn_dcp_direct: Option<FnDirectDcp>,
    pub(super) fn_qsa_paged: Option<FnQsaPaged>,
    pub(super) fn_qsa_merge_splitk: Option<FnQsaMergeSplitk>,
    pub(super) fn_gdn_pack_qk: Option<FnGdnPackQk>,
    pub(super) fn_gdn_forward: Option<FnGdnForward>,
    pub(super) fn_gdn_wu: Option<FnGdnWu>,
    pub(super) fn_gdn_h: Option<FnGdnH>,
    pub(super) fn_gdn_o: Option<FnGdnO>,
    pub(super) fn_humming_gemm: Option<FnHummingGemm>,
    pub(super) fn_humming_repack: Option<FnHummingRepack>,
    pub(super) fn_humming_kernel_count: Option<FnHummingKernelCount>,
    pub(super) fn_flash_attn: Option<FnFlashAttn>,
    pub(super) fn_hc_expand: Option<FnHcExpand>,
    pub(super) fn_hc_pre_mix: Option<FnHcPreMix>,
    pub(super) fn_hc_post_mix: Option<FnHcPostMix>,
    pub(super) fn_hc_collapse: Option<FnHcCollapse>,
    pub(super) fn_hc_dynamic_gates: Option<FnHcDynamicGates>,
    pub(super) fn_ple_engram_gate_fuse: Option<FnPleEngramGateFuse>,
    pub(super) fn_ple_dilated_conv1d: Option<FnPleDilatedConv1d>,
    pub(super) fn_qsa_kv_quant_store: Option<FnQsaKvQuantStore>,
    pub(super) fn_qsa_mqa_indexer: Option<FnQsaMqaIndexer>,
    pub(super) fn_qsa_persistent_topk: Option<FnQsaPersistentTopk>,
    pub(super) fn_gdn_causal_conv1d: Option<FnGdnCausalConv1d>,
    pub(super) fn_gdn_fused_sigmoid_gating: Option<FnGdnFusedSigmoidGating>,
    pub(super) fn_gdn_state_rollback: Option<FnGdnStateRollback>,
    pub(super) fn_dflash2_grouped_conv: Option<FnDflash2GroupedConv>,
    pub(super) fn_p2p_allreduce: Option<FnP2pAllReduce>,
    pub(super) fn_rmsnorm: Option<FnRmsNorm>,
    pub(super) fn_fused_add_rmsnorm: Option<FnFusedAddRmsNorm>,
    pub(super) fn_qk_rmsnorm: Option<FnQkRmsNorm>,
    pub(super) fn_silu_and_mul: Option<FnSiluAndMul>,
    pub(super) fn_interleaved_mrope_3d: Option<FnInterleavedMrope3d>,
    pub(super) fn_argmax: Option<FnArgmax>,
    pub(super) fn_vit_pos_embed_bilinear: Option<FnVitPosEmbedBilinear>,
    pub(super) fn_vit_rope_2d: Option<FnVitRope2d>,
    pub(super) fn_vit_deepstack_inject: Option<FnVitDeepstackInject>,
    pub(super) fn_vit_layernorm: Option<FnVitLayerNorm>,
    pub(super) fn_vit_bias_act: Option<FnVitBiasAct>,
    pub(super) fn_embedding_lookup_hc: Option<FnEmbeddingLookupHc>,
    pub(super) fn_hc_combine_norm: Option<FnHcCombineNorm>,
    pub(super) fn_hc_silu_div: Option<FnHcSiluDiv>,
    pub(super) fn_hc_gate_mix: Option<FnHcGateMix>,
    pub(super) fn_ple_gate: Option<FnPleGate>,
    pub(super) fn_ple_dilated_conv_add: Option<FnPleDilatedConvAdd>,
    pub(super) fn_gdn_split_l2norm: Option<FnGdnSplitL2norm>,
    pub(super) fn_gdn_rmsnorm_silu_gate: Option<FnGdnRmsnormSiluGate>,
    pub(super) fn_gdn_rmsnorm_sigmoid_gate: Option<FnGdnRmsnormSiluGate>,
    pub(super) fn_qsa_split_qgate: Option<FnQsaSplitQgate>,
    pub(super) fn_qsa_neox_partial_rope: Option<FnQsaNeoxPartialRope>,
    pub(super) fn_moe_align_ep_tokens: Option<FnMoeAlignEpTokens>,
    pub(super) fn_moe_scatter_add_shared: Option<FnMoeScatterAddShared>,
    pub(super) fn_argmax_with_val: Option<FnArgmaxWithVal>,
    pub(super) fn_fp8_dequant_f16: Option<FnFp8DequantF16>,
    pub(super) fn_gdn_chunk_local_cumsum: Option<FnGdnChunkLocalCumsum>,
    pub(super) fn_qsa_relu_sum_4heads: Option<FnQsaReluSum4Heads>,
    pub(super) fn_qsa_dequant_kv_range: Option<FnQsaDequantKvRange>,
    pub(super) fn_qsa_prefill_softmax_mask: Option<FnQsaPrefillSoftmaxMask>,
    pub(super) fn_qsa_online_softmax_update: Option<FnQsaOnlineSoftmaxUpdate>,
    pub(super) fn_qsa_prefill_finalize_gate: Option<FnQsaPrefillFinalizeGate>,
    pub(super) fn_moe_align_ep_compact: Option<FnMoeAlignEpCompact>,
    pub(super) fn_moe_gather_compact: Option<FnMoeGatherCompact>,
    pub(super) fn_silu_and_mul_compact: Option<FnSiluAndMulCompact>,
    pub(super) fn_moe_scatter_add_compact: Option<FnMoeScatterAddCompact>,
    pub(super) fn_humming_select_block_m: Option<FnHummingSelectBlockM>,
    pub(super) fn_humming_gemm_bm: Option<FnHummingGemmBm>,
    pub(super) fn_gdn_forward_indexed: Option<FnGdnForwardIndexed>,
    pub(super) fn_p2p_allreduce_hc_combine_norm: Option<FnP2pAllReduceHcCombineNorm>,
    pub(super) fn_p2p_allreduce_fp32: Option<FnP2pAllReduceFp32>,
    pub(super) fn_p2p_allgather_fp16: Option<FnP2pAllGatherFp16>,
    pub(super) fn_fp16_gemv_nt: Option<FnFp16GemvNt>,
    pub(super) fn_vocab_parallel_embed_hc: Option<FnVocabParallelEmbedHc>,
    pub(super) fn_topk_vocab_fp16: Option<FnTopkVocabFp16>,
    pub(super) fn_apply_rep_penalty_and_sample: Option<FnApplyRepPenaltyAndSample>,
    pub(super) fn_qsa_dcp_localize_packed: Option<FnQsaDcpLocalizePacked>,
    pub(super) fn_qsa_dcp_gate_f32_to_f16: Option<FnQsaDcpGateF32ToF16>,
    pub(super) fn_gdn_spec_verify: Option<FnGdnSpecVerify>,
    pub(super) fn_gdn_causal_conv1d_spec: Option<FnGdnCausalConv1dSpec>,
    pub(super) fn_ple_dilated_conv_spec: Option<FnPleDilatedConvSpec>,
    pub(super) fn_dflash2_dynamic_grouped_conv: Option<FnDflash2DynamicGroupedConv>,
    pub(super) fn_dflash2_residual_rmsnorm_f32: Option<FnDflash2ResidualRmsNormF32>,
    pub(super) fn_dflash2_kv_ring_store: Option<FnDflash2KvRingStore>,
    pub(super) fn_dflash2_swa_attn: Option<FnDflash2SwaAttn>,
    pub(super) fn_dflash2_candidate_edge_partial: Option<FnDflash2CandidateEdgePartial>,
    pub(super) fn_qsa_compress_store: Option<FnQsaCompressStore>,
    pub(super) fn_qsa_mqa_paged_decode: Option<FnQsaMqaPagedDecode>,
    pub(super) fn_qsa_expand_block_indices: Option<FnQsaExpandBlockIndices>,
    pub(super) fn_hc_down_inj_silu_gemv: Option<FnHcDownInjSiluGemv>,
    pub(super) fn_hc_up_gate_mix_gemv: Option<FnHcUpGateMixGemv>,
    pub(super) fn_dcp_direct_gated_fp16: Option<FnDirectDcpGatedFp16>,
    pub(super) fn_qsa_topk_fast: Option<FnQsaTopkFast>,
    pub(super) fn_copy_strided_rows_fp16: Option<FnCopyStridedRowsFp16>,
    pub(super) fn_vocab_row_lse_fp16: Option<FnVocabRowLseFp16>,
    pub(super) fn_dflash2_dynamic_grouped_conv_scaled: Option<FnDflash2DynamicGroupedConvScaled>,
    pub(super) fn_dflash2_residual_rmsnorm_bf16_f32: Option<FnDflash2ResidualRmsNormBf16F32>,
    pub(super) fn_dflash2_swa_attn_scaled: Option<FnDflash2SwaAttnScaled>,
    pub(super) fn_dflash2_mlp_encode_bf16: Option<FnDflash2MlpEncodeBf16>,
    pub(super) fn_dflash2_mlp_sync_scales: Option<FnDflash2MlpSyncScales>,
    pub(super) fn_dflash2_all_edges_partial: Option<FnDflash2AllEdgesPartial>,
    pub(super) fn_p2p_dma_allgather_fp16: Option<FnP2pDmaAllGatherFp16>,
    pub(super) fn_p2p_dma_reducescatter_fp16: Option<FnP2pDmaReduceScatterFp16>,
    pub(super) fn_humming_gemm_int8_group128: Option<FnHummingGemmInt8Group128>,
    pub(super) fn_humming_int8_kernel_count: Option<FnHummingInt8KernelCount>,
    pub(super) fn_humming_register_int8_fallback: Option<FnHummingRegisterInt8Fallback>,
    pub(super) fn_int8_gemv_w8a8_group128: Option<FnInt8GemvW8a8Group128>,
    pub(super) fn_int8_gemv_w8a16_group128: Option<FnInt8GemvW8a16Group128>,
    pub(super) fn_quantize_dynamic_group128_fp16_to_int8: Option<FnQuantizeDynamicGroup128Fp16ToInt8>,
    pub(super) fn_rmsnorm_to_int8_g128: Option<FnRmsnormToInt8G128>,
    pub(super) fn_hc_mix_to_int8_g128: Option<FnHcMixToInt8G128>,
    pub(super) fn_silu_mul_to_int8_g128: Option<FnSiluMulToInt8G128>,
    pub(super) fn_int8_repack_flat_weight: Option<FnInt8RepackFlatWeight>,
    pub(super) fn_hc_down_inj_gemv_w8a16: Option<FnHcDownInjGemvW8a16>,
    pub(super) fn_hc_up_gate_mix_gemv_w8a16: Option<FnHcUpGateMixGemvW8a16>,
    pub(super) fn_hc_combine_norm_to_int8_g128: Option<FnHcCombineNormToInt8G128>,
    pub(super) fn_hc_silu_div_to_int8_g128: Option<FnHcSiluDivToInt8G128>,
    pub(super) fn_fused_qknorm_rope_kv_store: Option<FnFusedQkNormRopeKvStore>,
    pub(super) fn_gdn_wy_prep_ap_fp16: Option<FnGdnWyPrepApFp16>,
    pub(super) fn_gdn_wy_recurrent_o_fp16: Option<FnGdnWyRecurrentOFp16>,
    pub(super) fn_fa2_d256_paged_prefill_fp16: Option<FnFa2D256PagedPrefillFp16>,
    pub(super) fn_nvfp4_repack_vec4: Option<FnNvfp4RepackVec4>,
    pub(super) fn_skinny_moe_nvfp4_w13_swiglu: Option<FnSkinnyMoeNvfp4W13Swiglu>,
    pub(super) fn_skinny_moe_nvfp4_w2_shared_reduce: Option<FnSkinnyMoeNvfp4W2SharedReduce>,
    pub(super) fn_transposed_tc_gemm_fp16_m2_8: Option<FnTransposedTcGemmFp16M28>,
    pub(super) fn_transposed_tc_gemm_int8_g128_m2_8: Option<FnTransposedTcGemmInt8G128M28>,
    pub(super) fn_qsa_union_page_verify_m2_8: Option<FnQsaUnionPageVerifyM28>,
    pub(super) fn_qsa_scorer_hmma_m16n8k8: Option<FnQsaScorerHmmaM16n8k8>,
    pub(super) fn_p2p_top1_reduce_fp16: Option<FnP2pTop1ReduceFp16>,
    pub(super) fn_p2p_spec_selector_graph: Option<FnP2pSpecSelectorGraph>,
    pub(super) fn_lm_head_int4_qpn4_certify_fp16: Option<FnLmHeadInt4Qpn4CertifyFp16>,
    pub(super) fn_mtp_advance_draft_step: Option<FnMtpAdvanceDraftStep>,
    pub(super) fn_mtp_sync_compact: Option<FnMtpSyncCompact>,
    pub(super) fn_lm_head_hot_vocab_nvfp4: Option<FnLmHeadHotVocabNvfp4>,
    pub(super) fn_skinny_moe_int8_g128_w8a16: Option<FnSkinnyMoeInt8G128W8a16>,
    pub(super) fn_moe_scatter_add_weighted_compact_fp16: Option<FnMoeScatterAddWeightedCompactFp16>,
    pub(super) fn_fa2_d256_paged_prefill_lse_fp16: Option<FnFa2D256PagedPrefillLseFp16>,
    pub(super) fn_p2p_allreduce_fp32_hier: Option<FnP2pAllReduceFp32Hier>,
    pub(super) fn_p2p_allgather_fp16_hier: Option<FnP2pAllGatherFp16Hier>,
    pub(super) fn_p2p_sm_uva_canary: Option<FnP2pSmUvaCanary>,
    pub(super) fn_quantize_per_row_i8_fp16: Option<FnQuantizePerRowI8Fp16>,
    pub(super) fn_dequant_i32_per_row_col_to_fp16: Option<FnDequantI32PerRowColToFp16>,
    pub(super) fn_p2p_tp4_direct_rs_push4_fp16: Option<FnP2pTp4DirectRsPush4Fp16>,
    pub(super) fn_p2p_hier_pix_node_ar_fp16: Option<FnP2pHierPixNodeArFp16>,
    pub(super) fn_p2p_ar_postnorm_res_prenorm_fp16: Option<FnP2pArPostnormResPrenormFp16>,
    pub(super) fn_qsa_indexer_causal_scores_fp16: Option<FnQsaIndexerCausalScoresFp16>,
    pub(super) fn_fa2_d128_paged_prefill_fp16: Option<FnFa2D128PagedPrefillFp16>,
    pub(super) fn_fa2_d128_decode_fp16: Option<FnFa2D128DecodeFp16>,
    pub(super) fn_nvfp4_embedding_lookup_fp16: Option<FnNvfp4EmbeddingLookupFp16>,
    pub(super) fn_muse_qknorm_rope_kv_store_fp16: Option<FnMuseQknormRopeKvStoreFp16>,
    pub(super) fn_muse_sigmoid_gate_mul_strided_fp16: Option<FnMuseSigmoidGateMulStridedFp16>,
    pub(super) fn_muse_postnorm_res_prenorm_fp16: Option<FnMusePostnormResPrenormFp16>,
    pub(super) fn_softcap_logits_fp32: Option<FnSoftcapLogitsFp32>,
    pub(super) fn_qsa_plan_direct_bq4_dcp2: Option<FnQsaPlanDirectBq4Dcp2>,
    pub(super) fn_qsa_flash_bq4_g8_bn32_ptx: Option<FnQsaFlashBq4G8Bn32Ptx>,
    pub(super) fn_qsa_indexer_causal_smem_fp16out: Option<FnQsaIndexerCausalSmemFp16Out>,
    pub(super) fn_qsa_topk512_2pass_sorted: Option<FnQsaTopk5122PassSorted>,
    pub(super) fn_dcp2_a2a_lse_reduce_fp16_gated: Option<FnDcp2A2aLseReduceFp16Gated>,
    pub(super) fn_gdn_conv1d_split_l2norm_fp16: Option<FnGdnConv1dSplitL2normFp16>,
    pub(super) fn_hc_stage1_norm_int8_inj_sm75: Option<FnHcStage1NormInt8InjSm75>,
    pub(super) fn_hc_stage2_up_imma_gate_mix_sm75: Option<FnHcStage2UpImmaGateMixSm75>,
    pub(super) fn_moe_prefill_fused_sm75: Option<FnMoePrefillFusedSm75>,
    pub(super) fn_p2p_push_reducescatter4_fp16: Option<FnP2pPushReducescatter4Fp16>,
    pub(super) fn_p2p_push_allgather4_fp16: Option<FnP2pPushAllgather4Fp16>,
    pub(super) fn_dflash_sum_peer_fp16: Option<FnDflashSumPeerFp16>,
    pub(super) fn_moe_prefill_fused_int8_g128_sm75: Option<FnMoePrefillFusedInt8G128Sm75>,
    pub(super) fn_gdn_wy_prep_ap_2cta_sm75: Option<FnGdnWyPrepAp2CtaSm75>,
    pub(super) fn_gdn_wy_recurrent_o_2cta_sm75: Option<FnGdnWyRecurrentO2CtaSm75>,
    pub(super) fn_dense_prefill_int8_g128_fp16out_sm75: Option<FnDensePrefillInt8G128Fp16OutSm75>,
    pub(super) fn_p2p_pair_reduce_fp16: Option<FnP2pPairReduceFp16>,
    pub(super) fn_p2p_pair_copy_fp16: Option<FnP2pPairCopyFp16>,
    pub(super) fn_dcp2_pair_p2p_lse_fp16_gated: Option<FnDcp2PairP2pLseFp16Gated>,
    pub(super) fn_qsa_plan_bq2_union_blocks: Option<FnQsaPlanBq2UnionBlocks>,
    pub(super) fn_qsa_flash_bq2_g8_bn32_ptx: Option<FnQsaFlashBq2G8Bn32Ptx>,
    pub(super) fn_moe_nvfp4_gateup_bm64_fp32_2cta: Option<FnMoeNvfp4GateupBm64Fp322Cta>,
    pub(super) fn_moe_nvfp4_prefill_2cta_fp32_sm75: Option<FnMoeNvfp4Prefill2CtaFp32Sm75>,
    // Kept last so symbols remain valid for the lifetime of this struct.
    pub(super) _humming_lib: Option<std::mem::ManuallyDrop<Library>>,
    pub(super) _lib: std::mem::ManuallyDrop<Library>,
}

// SAFETY: `libloading::Library` keeps the shared object mapped, and all loaded C-ABI
// CUDA kernel launchers are stateless function pointers safe to call from multiple
// GPU worker threads with independent CUDA streams.
unsafe impl Send for Sm75AotLibrary {}
unsafe impl Sync for Sm75AotLibrary {}

impl std::fmt::Debug for Sm75AotLibrary {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Sm75AotLibrary")
            .field("loaded_path", &self.loaded_path)
            .field("humming_lib_path", &self.humming_lib_path)
            .field("abi_version", &self.abi_version)
            .field("missing_symbols", &self.missing_symbols().len())
            .finish()
    }
}

#[inline]
pub(super) fn check_status(status: Sm75Status, op: &'static str) -> Result<()> {
    if status == SM75_OK {
        Ok(())
    } else {
        Err(Sm75Error::AotKernel { status, op })
    }
}

#[inline]
fn load_opt<T: Copy>(lib: &Library, sym: &[u8]) -> Option<T> {
    // SAFETY: Caller supplies matching C-ABI function pointer type and NUL-terminated symbol name.
    unsafe { lib.get::<T>(sym).ok().map(|s| *s) }
}


impl Sm75AotLibrary {
    /// Ordered search path candidates for `libvllm_sm75_aot.so`.
    pub fn search_candidates() -> Vec<PathBuf> {
        let mut candidates = Vec::with_capacity(4);
        if let Ok(env_path) = std::env::var("SM75_AOT_LIB_PATH") {
            let trimmed = env_path.trim();
            if !trimmed.is_empty() {
                candidates.push(PathBuf::from(trimmed));
            }
        }
        if let Ok(exe_path) = std::env::current_exe() {
            if let Some(exe_dir) = exe_path.parent() {
                candidates.push(exe_dir.join("libvllm_sm75_aot.so"));
            }
        }
        candidates.push(PathBuf::from("/usr/local/lib/libvllm_sm75_aot.so"));
        candidates.push(PathBuf::from("./libvllm_sm75_aot.so"));
        candidates
    }

    /// Ordered search path candidates for companion `libhumming_sm75_aot.so`.
    pub fn humming_search_candidates(aot_path: &Path) -> Vec<PathBuf> {
        let mut candidates = Vec::with_capacity(4);
        if let Ok(env_path) = std::env::var("SM75_HUMMING_LIB_PATH") {
            let trimmed = env_path.trim();
            if !trimmed.is_empty() {
                candidates.push(PathBuf::from(trimmed));
            }
        }
        if let Some(parent) = aot_path.parent() {
            if !parent.as_os_str().is_empty() {
                candidates.push(parent.join("libhumming_sm75_aot.so"));
            }
        }
        candidates.push(PathBuf::from("/usr/local/lib/libhumming_sm75_aot.so"));
        candidates.push(PathBuf::from("./libhumming_sm75_aot.so"));
        candidates
    }

    /// Load `libvllm_sm75_aot.so` using the canonical search order and verify ABI v1.
    pub fn load_default() -> Result<Self> {
        let candidates = Self::search_candidates();
        let mut errors = Vec::new();
        for candidate in candidates {
            match Self::load_from_path(&candidate) {
                Ok(lib) => return Ok(lib),
                Err(e) => errors.push(format!("{}: {}", candidate.display(), e)),
            }
        }
        Err(Sm75Error::Loader(format!(
            "failed to load libvllm_sm75_aot.so from all candidates: [{}]",
            errors.join("; ")
        )))
    }

    /// Load `libvllm_sm75_aot.so` from an explicit path and verify `sm75_aot_abi_version() == 1`.
    pub fn load_from_path(path: impl AsRef<Path>) -> Result<Self> {
        let path_ref = path.as_ref();
        // SAFETY: Opening a dynamic library with `libloading::Library::new`.
        let lib = unsafe { Library::new(path_ref) }.map_err(|e| {
            Sm75Error::Loader(format!(
                "dlopen({}) failed: {}",
                path_ref.display(),
                e
            ))
        })?;

        let fn_abi_version: FnAbiVersion = unsafe {
            *lib.get::<FnAbiVersion>(b"sm75_aot_abi_version\0")
                .map_err(|e| {
                    Sm75Error::Loader(format!(
                        "missing required symbol sm75_aot_abi_version in {}: {}",
                        path_ref.display(),
                        e
                    ))
                })?
        };
        let abi_version = unsafe { fn_abi_version() };
        if abi_version != SM75_AOT_ABI_VERSION {
            return Err(Sm75Error::Loader(format!(
                "AOT ABI mismatch in {}: got {}, expected {}",
                path_ref.display(),
                abi_version,
                SM75_AOT_ABI_VERSION
            )));
        }

        let fn_verify_device: FnVerifyDevice = unsafe {
            *lib.get::<FnVerifyDevice>(b"sm75_aot_verify_device\0")
                .map_err(|e| {
                    Sm75Error::Loader(format!(
                        "missing required symbol sm75_aot_verify_device in {}: {}",
                        path_ref.display(),
                        e
                    ))
                })?
        };

        let mut fn_humming_gemm: Option<FnHummingGemm> = load_opt(&lib, b"sm75_humming_gemm\0");
        let mut fn_humming_gemm_bm: Option<FnHummingGemmBm> =
            load_opt(&lib, b"sm75_humming_gemm_bm\0");
        let mut fn_humming_select_block_m: Option<FnHummingSelectBlockM> =
            load_opt(&lib, b"sm75_humming_select_block_m\0");
        let mut fn_humming_repack: Option<FnHummingRepack> =
            load_opt(&lib, b"sm75_humming_repack_weight\0");
        let mut fn_humming_kernel_count: Option<FnHummingKernelCount> =
            load_opt(&lib, b"sm75_humming_registered_kernel_count\0");
        let mut fn_humming_gemm_int8_group128: Option<FnHummingGemmInt8Group128> =
            load_opt(&lib, b"sm75_humming_gemm_int8_group128\0");
        let mut fn_humming_int8_kernel_count: Option<FnHummingInt8KernelCount> =
            load_opt(&lib, b"sm75_humming_int8_registered_kernel_count\0");
        let mut fn_humming_register_int8_fallback: Option<FnHummingRegisterInt8Fallback> =
            load_opt(&lib, b"sm75_humming_register_int8_fallback_kernel\0");
        let mut humming_lib: Option<Library> = None;
        let mut humming_lib_path: Option<PathBuf> = None;

        for cand in Self::humming_search_candidates(path_ref) {
            if cand.as_path() == path_ref || !cand.is_file() {
                continue;
            }
            // SAFETY: Opening companion Humming AOT shared library with matching C-ABI v1 symbols.
            if let Ok(hlib) = unsafe { Library::new(&cand) } {
                let h_cnt_fn: Option<FnHummingKernelCount> =
                    load_opt(&hlib, b"sm75_humming_registered_kernel_count\0");
                let h_gemm_fn: Option<FnHummingGemm> = load_opt(&hlib, b"sm75_humming_gemm\0");
                let h_gemm_bm_fn: Option<FnHummingGemmBm> =
                    load_opt(&hlib, b"sm75_humming_gemm_bm\0");
                let h_select_bm_fn: Option<FnHummingSelectBlockM> =
                    load_opt(&hlib, b"sm75_humming_select_block_m\0");
                let h_repack_fn: Option<FnHummingRepack> =
                    load_opt(&hlib, b"sm75_humming_repack_weight\0");
                let h_int8_gemm_fn: Option<FnHummingGemmInt8Group128> =
                    load_opt(&hlib, b"sm75_humming_gemm_int8_group128\0");
                let h_int8_cnt_fn: Option<FnHummingInt8KernelCount> =
                    load_opt(&hlib, b"sm75_humming_int8_registered_kernel_count\0");
                let h_int8_reg_fn: Option<FnHummingRegisterInt8Fallback> =
                    load_opt(&hlib, b"sm75_humming_register_int8_fallback_kernel\0");
                let count = h_cnt_fn.map(|f| unsafe { f() }).unwrap_or(0);
                let int8_count = h_int8_cnt_fn.map(|f| unsafe { f() }).unwrap_or(0);
                let has_fp_humming = count > 0 && h_gemm_fn.is_some();
                let has_int8_humming = int8_count > 0 && h_int8_gemm_fn.is_some();
                if has_fp_humming || has_int8_humming {
                    if has_fp_humming {
                        fn_humming_gemm = h_gemm_fn;
                        fn_humming_gemm_bm = h_gemm_bm_fn;
                        fn_humming_select_block_m = h_select_bm_fn;
                        if h_repack_fn.is_some() {
                            fn_humming_repack = h_repack_fn;
                        }
                        fn_humming_kernel_count = h_cnt_fn;
                    }
                    if h_int8_gemm_fn.is_some()
                        && (int8_count > 0 || fn_humming_gemm_int8_group128.is_none())
                    {
                        fn_humming_gemm_int8_group128 = h_int8_gemm_fn;
                        fn_humming_int8_kernel_count = h_int8_cnt_fn;
                        fn_humming_register_int8_fallback = h_int8_reg_fn;
                    }
                    humming_lib_path = Some(cand);
                    humming_lib = Some(hlib);
                    break;
                }
            }
        }

        Ok(Self {
            loaded_path: path_ref.to_path_buf(),
            humming_lib_path,
            abi_version,
            fn_verify_device,
            fn_topk_softmax: load_opt(&lib, b"sm75_topk_softmax_token_alpha\0"),
            fn_dcp_direct: load_opt(&lib, b"sm75_dcp_direct_a2a_lse_reduce\0"),
            fn_qsa_paged: load_opt(&lib, b"sm75_qsa_paged_wmma\0"),
            fn_qsa_merge_splitk: load_opt(&lib, b"sm75_qsa_merge_splitk\0"),
            fn_gdn_pack_qk: load_opt(&lib, b"sm75_gdn_pack_qk_fp16\0"),
            fn_gdn_forward: load_opt(&lib, b"sm75_gdn_forward_fp16\0"),
            fn_gdn_wu: load_opt(&lib, b"gdn_wu_fp16\0"),
            fn_gdn_h: load_opt(&lib, b"gdn_h_fp16\0"),
            fn_gdn_o: load_opt(&lib, b"gdn_o_fp16\0"),
            fn_humming_gemm,
            fn_humming_repack,
            fn_humming_kernel_count,
            fn_flash_attn: load_opt(&lib, b"sm75_flash_attn_forward\0"),
            fn_hc_expand: load_opt(&lib, b"sm75_hc_expand_streams_fp16\0"),
            fn_hc_pre_mix: load_opt(&lib, b"sm75_hc_pre_mix_fp16\0"),
            fn_hc_post_mix: load_opt(&lib, b"sm75_hc_post_mix_fp16\0"),
            fn_hc_collapse: load_opt(&lib, b"sm75_hc_collapse_streams_fp16\0"),
            fn_hc_dynamic_gates: load_opt(&lib, b"sm75_hc_dynamic_gates_fp16\0"),
            fn_ple_engram_gate_fuse: load_opt(&lib, b"sm75_ple_engram_gate_fuse_fp16\0"),
            fn_ple_dilated_conv1d: load_opt(&lib, b"sm75_ple_dilated_conv1d_fp16\0"),
            fn_qsa_kv_quant_store: load_opt(&lib, b"sm75_qsa_kv_quant_store\0"),
            fn_qsa_mqa_indexer: load_opt(&lib, b"sm75_qsa_mqa_indexer_fp16\0"),
            fn_qsa_persistent_topk: load_opt(&lib, b"sm75_qsa_persistent_topk\0"),
            fn_gdn_causal_conv1d: load_opt(&lib, b"sm75_gdn_causal_conv1d_fp16\0"),
            fn_gdn_fused_sigmoid_gating: load_opt(&lib, b"sm75_gdn_fused_sigmoid_gating\0"),
            fn_gdn_state_rollback: load_opt(&lib, b"sm75_gdn_state_rollback\0"),
            fn_dflash2_grouped_conv: load_opt(&lib, b"sm75_dflash2_grouped_conv_fp16\0"),
            fn_p2p_allreduce: load_opt(&lib, b"sm75_p2p_allreduce_fp16_residual_rmsnorm\0"),
            fn_rmsnorm: load_opt(&lib, b"sm75_rmsnorm_fp16\0"),
            fn_fused_add_rmsnorm: load_opt(&lib, b"sm75_fused_add_rmsnorm_fp16\0"),
            fn_qk_rmsnorm: load_opt(&lib, b"sm75_qk_rmsnorm_fp16\0"),
            fn_silu_and_mul: load_opt(&lib, b"sm75_silu_and_mul_fp16\0"),
            fn_interleaved_mrope_3d: load_opt(&lib, b"sm75_interleaved_mrope_3d_fp16\0"),
            fn_argmax: load_opt(&lib, b"sm75_argmax_fp16\0"),
            fn_vit_pos_embed_bilinear: load_opt(&lib, b"sm75_vit_pos_embed_bilinear_fp16\0"),
            fn_vit_rope_2d: load_opt(&lib, b"sm75_vit_rope_2d_fp16\0"),
            fn_vit_deepstack_inject: load_opt(&lib, b"sm75_vit_deepstack_inject_fp16\0"),
            fn_vit_layernorm: load_opt(&lib, b"sm75_vit_layernorm_fp16\0"),
            fn_vit_bias_act: load_opt(&lib, b"sm75_vit_bias_act_fp16\0"),
            fn_embedding_lookup_hc: load_opt(&lib, b"sm75_embedding_lookup_hc_fp16\0"),
            fn_hc_combine_norm: load_opt(&lib, b"sm75_hc_combine_norm_fp16\0"),
            fn_hc_silu_div: load_opt(&lib, b"sm75_hc_silu_div_fp16\0"),
            fn_hc_gate_mix: load_opt(&lib, b"sm75_hc_gate_mix_fp16\0"),
            fn_ple_gate: load_opt(&lib, b"sm75_ple_gate_fp16\0"),
            fn_ple_dilated_conv_add: load_opt(&lib, b"sm75_ple_dilated_conv_add_fp16\0"),
            fn_gdn_split_l2norm: load_opt(&lib, b"sm75_gdn_split_l2norm_fp16\0"),
            fn_gdn_rmsnorm_silu_gate: load_opt(&lib, b"sm75_gdn_rmsnorm_silu_gate_fp16\0"),
            fn_gdn_rmsnorm_sigmoid_gate: load_opt(&lib, b"sm75_gdn_rmsnorm_sigmoid_gate_fp16\0"),
            fn_qsa_split_qgate: load_opt(&lib, b"sm75_qsa_split_qgate_fp16\0"),
            fn_qsa_neox_partial_rope: load_opt(&lib, b"sm75_qsa_neox_partial_rope_fp16\0"),
            fn_moe_align_ep_tokens: load_opt(&lib, b"sm75_moe_align_ep_tokens\0"),
            fn_moe_scatter_add_shared: load_opt(&lib, b"sm75_moe_scatter_add_shared_fp16\0"),
            fn_argmax_with_val: load_opt(&lib, b"sm75_argmax_with_val_fp16\0"),
            fn_fp8_dequant_f16: load_opt(&lib, b"sm75_fp8_dequant_f16\0"),
            fn_gdn_chunk_local_cumsum: load_opt(&lib, b"sm75_gdn_chunk_local_cumsum_fp32\0"),
            fn_qsa_relu_sum_4heads: load_opt(&lib, b"sm75_qsa_relu_sum_4heads_fp16\0"),
            fn_qsa_dequant_kv_range: load_opt(&lib, b"sm75_qsa_dequant_kv_range_fp16\0"),
            fn_qsa_prefill_softmax_mask: load_opt(&lib, b"sm75_qsa_prefill_softmax_mask_fp16\0"),
            fn_qsa_online_softmax_update: load_opt(&lib, b"sm75_qsa_online_softmax_update_fp32\0"),
            fn_qsa_prefill_finalize_gate: load_opt(&lib, b"sm75_qsa_prefill_finalize_gate_fp16\0"),
            fn_moe_align_ep_compact: load_opt(&lib, b"sm75_moe_align_ep_compact\0"),
            fn_moe_gather_compact: load_opt(&lib, b"sm75_moe_gather_compact_fp16\0"),
            fn_silu_and_mul_compact: load_opt(&lib, b"sm75_silu_and_mul_compact_fp16\0"),
            fn_moe_scatter_add_compact: load_opt(&lib, b"sm75_moe_scatter_add_compact_fp16\0"),
            fn_humming_select_block_m,
            fn_humming_gemm_bm,
            fn_gdn_forward_indexed: load_opt(&lib, b"sm75_gdn_forward_indexed_fp16\0"),
            fn_p2p_allreduce_hc_combine_norm: load_opt(
                &lib,
                b"sm75_p2p_allreduce_hc_combine_norm_fp16\0",
            ),
            fn_p2p_allreduce_fp32: load_opt(&lib, b"sm75_p2p_allreduce_fp32\0"),
            fn_p2p_allgather_fp16: load_opt(&lib, b"sm75_p2p_allgather_fp16\0"),
            fn_fp16_gemv_nt: load_opt(&lib, b"sm75_fp16_gemv_nt\0"),
            fn_vocab_parallel_embed_hc: load_opt(&lib, b"sm75_vocab_parallel_embed_hc_fp16\0"),
            fn_topk_vocab_fp16: load_opt(&lib, b"sm75_topk_vocab_fp16\0"),
            fn_apply_rep_penalty_and_sample: load_opt(
                &lib,
                b"sm75_apply_rep_penalty_and_sample_fp16\0",
            ),
            fn_qsa_dcp_localize_packed: load_opt(&lib, b"sm75_qsa_dcp_localize_packed_i32\0"),
            fn_qsa_dcp_gate_f32_to_f16: load_opt(&lib, b"sm75_qsa_dcp_gate_f32_to_f16\0"),
            fn_gdn_spec_verify: load_opt(&lib, b"sm75_gdn_spec_verify_fp16\0"),
            fn_gdn_causal_conv1d_spec: load_opt(&lib, b"sm75_gdn_causal_conv1d_spec_fp16\0"),
            fn_ple_dilated_conv_spec: load_opt(&lib, b"sm75_ple_dilated_conv_spec_fp16\0"),
            fn_dflash2_dynamic_grouped_conv: load_opt(
                &lib,
                b"sm75_dflash2_dynamic_grouped_conv_fp16\0",
            ),
            fn_dflash2_residual_rmsnorm_f32: load_opt(&lib, b"sm75_dflash2_residual_rmsnorm_f32\0"),
            fn_dflash2_kv_ring_store: load_opt(&lib, b"sm75_dflash2_kv_ring_store_fp16\0"),
            fn_dflash2_swa_attn: load_opt(&lib, b"sm75_dflash2_swa_attn_fp16\0"),
            fn_dflash2_candidate_edge_partial: load_opt(
                &lib,
                b"sm75_dflash2_candidate_edge_partial_f32\0",
            ),
            fn_qsa_compress_store: load_opt(&lib, b"sm75_qsa_compress_store_fp16\0"),
            fn_qsa_mqa_paged_decode: load_opt(&lib, b"sm75_qsa_mqa_paged_decode_fp16\0"),
            fn_qsa_expand_block_indices: load_opt(&lib, b"sm75_qsa_expand_block_indices\0"),
            fn_hc_down_inj_silu_gemv: load_opt(&lib, b"sm75_hc_down_inj_silu_gemv_fp16\0"),
            fn_hc_up_gate_mix_gemv: load_opt(&lib, b"sm75_hc_up_gate_mix_gemv_fp16\0"),
            fn_dcp_direct_gated_fp16: load_opt(
                &lib,
                b"sm75_dcp_direct_a2a_lse_reduce_gated_fp16\0",
            ),
            fn_qsa_topk_fast: load_opt(&lib, b"sm75_qsa_topk_fast\0"),
            fn_copy_strided_rows_fp16: load_opt(&lib, b"sm75_copy_strided_rows_fp16\0"),
            fn_vocab_row_lse_fp16: load_opt(&lib, b"sm75_vocab_row_lse_fp16\0"),
            fn_dflash2_dynamic_grouped_conv_scaled: load_opt(
                &lib,
                b"sm75_dflash2_dynamic_grouped_conv_scaled_fp16\0",
            ),
            fn_dflash2_residual_rmsnorm_bf16_f32: load_opt(
                &lib,
                b"sm75_dflash2_residual_rmsnorm_bf16_f32\0",
            ),
            fn_dflash2_swa_attn_scaled: load_opt(&lib, b"sm75_dflash2_swa_attn_scaled_fp16\0"),
            fn_dflash2_mlp_encode_bf16: load_opt(&lib, b"sm75_dflash2_mlp_encode_bf16_fp16\0"),
            fn_dflash2_mlp_sync_scales: load_opt(&lib, b"sm75_dflash2_mlp_sync_scales_fp16\0"),
            fn_dflash2_all_edges_partial: load_opt(&lib, b"sm75_dflash2_all_edges_partial_f32\0"),
            fn_p2p_dma_allgather_fp16: load_opt(&lib, b"sm75_p2p_dma_allgather_fp16\0"),
            fn_p2p_dma_reducescatter_fp16: load_opt(&lib, b"sm75_p2p_dma_reducescatter_fp16\0"),
            fn_humming_gemm_int8_group128,
            fn_humming_int8_kernel_count,
            fn_humming_register_int8_fallback,
            fn_int8_gemv_w8a8_group128: load_opt(&lib, b"sm75_int8_gemv_w8a8_group128\0"),
            fn_int8_gemv_w8a16_group128: load_opt(&lib, b"sm75_int8_gemv_w8a16_group128\0"),
            fn_quantize_dynamic_group128_fp16_to_int8: load_opt(
                &lib,
                b"sm75_quantize_dynamic_group128_fp16_to_int8\0",
            ),
            fn_rmsnorm_to_int8_g128: load_opt(&lib, b"sm75_rmsnorm_to_int8_g128\0"),
            fn_hc_mix_to_int8_g128: load_opt(&lib, b"sm75_hc_mix_to_int8_g128\0"),
            fn_silu_mul_to_int8_g128: load_opt(&lib, b"sm75_silu_mul_to_int8_g128\0"),
            fn_int8_repack_flat_weight: load_opt(&lib, b"sm75_int8_repack_flat_weight\0"),
            fn_hc_down_inj_gemv_w8a16: load_opt(&lib, b"sm75_hc_down_inj_gemv_w8a16\0"),
            fn_hc_up_gate_mix_gemv_w8a16: load_opt(&lib, b"sm75_hc_up_gate_mix_gemv_w8a16\0"),
            fn_hc_combine_norm_to_int8_g128: load_opt(&lib, b"sm75_hc_combine_norm_to_int8_g128\0"),
            fn_hc_silu_div_to_int8_g128: load_opt(&lib, b"sm75_hc_silu_div_to_int8_g128\0"),
            fn_fused_qknorm_rope_kv_store: load_opt(&lib, b"sm75_fused_qknorm_rope_kv_store\0"),
            fn_gdn_wy_prep_ap_fp16: load_opt(&lib, b"sm75_gdn_wy_prep_ap_fp16\0"),
            fn_gdn_wy_recurrent_o_fp16: load_opt(&lib, b"sm75_gdn_wy_recurrent_o_fp16\0"),
            fn_fa2_d256_paged_prefill_fp16: load_opt(&lib, b"sm75_fa2_d256_paged_prefill_fp16\0"),
            fn_nvfp4_repack_vec4: load_opt(&lib, b"sm75_nvfp4_repack_vec4\0"),
            fn_skinny_moe_nvfp4_w13_swiglu: load_opt(&lib, b"sm75_skinny_moe_nvfp4_w13_swiglu\0"),
            fn_skinny_moe_nvfp4_w2_shared_reduce: load_opt(
                &lib,
                b"sm75_skinny_moe_nvfp4_w2_shared_reduce\0",
            ),
            fn_transposed_tc_gemm_fp16_m2_8: load_opt(&lib, b"sm75_transposed_tc_gemm_fp16_m2_8\0"),
            fn_transposed_tc_gemm_int8_g128_m2_8: load_opt(
                &lib,
                b"sm75_transposed_tc_gemm_int8_g128_m2_8\0",
            ),
            fn_qsa_union_page_verify_m2_8: load_opt(&lib, b"sm75_qsa_union_page_verify_m2_8\0"),
            fn_qsa_scorer_hmma_m16n8k8: load_opt(&lib, b"sm75_qsa_scorer_hmma_m16n8k8\0"),
            fn_p2p_top1_reduce_fp16: load_opt(&lib, b"sm75_p2p_top1_reduce_fp16\0"),
            fn_p2p_spec_selector_graph: load_opt(&lib, b"sm75_p2p_spec_selector_graph\0"),
            fn_lm_head_int4_qpn4_certify_fp16: load_opt(
                &lib,
                b"sm75_lm_head_int4_qpn4_certify_fp16\0",
            ),
            fn_mtp_advance_draft_step: load_opt(&lib, b"sm75_mtp_advance_draft_step\0"),
            fn_mtp_sync_compact: load_opt(&lib, b"sm75_mtp_sync_compact\0"),
            fn_lm_head_hot_vocab_nvfp4: load_opt(&lib, b"sm75_lm_head_hot_vocab_nvfp4\0"),
            fn_skinny_moe_int8_g128_w8a16: load_opt(&lib, b"sm75_skinny_moe_int8_g128_w8a16\0"),
            fn_moe_scatter_add_weighted_compact_fp16: load_opt(
                &lib,
                b"sm75_moe_scatter_add_weighted_compact_fp16\0",
            ),
            fn_fa2_d256_paged_prefill_lse_fp16: load_opt(
                &lib,
                b"sm75_fa2_d256_paged_prefill_lse_fp16\0",
            ),
            fn_p2p_allreduce_fp32_hier: load_opt(&lib, b"sm75_p2p_allreduce_fp32_hier\0"),
            fn_p2p_allgather_fp16_hier: load_opt(&lib, b"sm75_p2p_allgather_fp16_hier\0"),
            fn_p2p_sm_uva_canary: load_opt(&lib, b"sm75_p2p_sm_uva_canary\0"),
            fn_quantize_per_row_i8_fp16: load_opt(&lib, b"sm75_quantize_per_row_i8_fp16\0"),
            fn_dequant_i32_per_row_col_to_fp16: load_opt(
                &lib,
                b"sm75_dequant_i32_per_row_col_to_fp16\0",
            ),
            fn_p2p_tp4_direct_rs_push4_fp16: load_opt(
                &lib,
                b"sm75_p2p_tp4_direct_rs_push4_fp16\0",
            ),
            fn_p2p_hier_pix_node_ar_fp16: load_opt(&lib, b"sm75_p2p_hier_pix_node_ar_fp16\0"),
            fn_p2p_ar_postnorm_res_prenorm_fp16: load_opt(
                &lib,
                b"sm75_p2p_ar_postnorm_res_prenorm_fp16\0",
            ),
            fn_qsa_indexer_causal_scores_fp16: load_opt(
                &lib,
                b"sm75_qsa_indexer_causal_scores_fp16\0",
            ),
            fn_fa2_d128_paged_prefill_fp16: load_opt(&lib, b"sm75_fa2_d128_paged_prefill_fp16\0"),
            fn_fa2_d128_decode_fp16: load_opt(&lib, b"sm75_fa2_d128_decode_fp16\0"),
            fn_nvfp4_embedding_lookup_fp16: load_opt(&lib, b"sm75_nvfp4_embedding_lookup_fp16\0"),
            fn_muse_qknorm_rope_kv_store_fp16: load_opt(
                &lib,
                b"sm75_muse_qknorm_rope_kv_store_fp16\0",
            ),
            fn_muse_sigmoid_gate_mul_strided_fp16: load_opt(
                &lib,
                b"sm75_muse_sigmoid_gate_mul_strided_fp16\0",
            ),
            fn_muse_postnorm_res_prenorm_fp16: load_opt(
                &lib,
                b"sm75_muse_postnorm_res_prenorm_fp16\0",
            ),
            fn_softcap_logits_fp32: load_opt(&lib, b"sm75_softcap_logits_fp32\0"),
            fn_qsa_plan_direct_bq4_dcp2: load_opt(&lib, b"sm75_qsa_plan_direct_bq4_dcp2\0"),
            fn_qsa_flash_bq4_g8_bn32_ptx: load_opt(&lib, b"sm75_qsa_flash_bq4_g8_bn32_ptx\0"),
            fn_qsa_indexer_causal_smem_fp16out: load_opt(
                &lib,
                b"sm75_qsa_indexer_causal_smem_fp16out\0",
            ),
            fn_qsa_topk512_2pass_sorted: load_opt(&lib, b"sm75_qsa_topk512_2pass_sorted\0"),
            fn_dcp2_a2a_lse_reduce_fp16_gated: load_opt(
                &lib,
                b"sm75_dcp2_a2a_lse_reduce_fp16_gated\0",
            ),
            fn_gdn_conv1d_split_l2norm_fp16: load_opt(
                &lib,
                b"sm75_gdn_conv1d_split_l2norm_fp16\0",
            ),
            fn_hc_stage1_norm_int8_inj_sm75: load_opt(
                &lib,
                b"sm75_hc_stage1_norm_int8_inj_sm75\0",
            ),
            fn_hc_stage2_up_imma_gate_mix_sm75: load_opt(
                &lib,
                b"sm75_hc_stage2_up_imma_gate_mix_sm75\0",
            ),
            fn_moe_prefill_fused_sm75: load_opt(&lib, b"sm75_moe_prefill_fused_sm75\0"),
            fn_p2p_push_reducescatter4_fp16: load_opt(
                &lib,
                b"sm75_p2p_push_reducescatter4_fp16\0",
            ),
            fn_p2p_push_allgather4_fp16: load_opt(&lib, b"sm75_p2p_push_allgather4_fp16\0"),
            fn_dflash_sum_peer_fp16: load_opt(&lib, b"sm75_dflash_sum_peer_fp16\0"),
            fn_moe_prefill_fused_int8_g128_sm75: load_opt(
                &lib,
                b"sm75_moe_prefill_fused_int8_g128_sm75\0",
            ),
            fn_gdn_wy_prep_ap_2cta_sm75: load_opt(&lib, b"sm75_gdn_wy_prep_ap_2cta_sm75\0"),
            fn_gdn_wy_recurrent_o_2cta_sm75: load_opt(
                &lib,
                b"sm75_gdn_wy_recurrent_o_2cta_sm75\0",
            ),
            fn_dense_prefill_int8_g128_fp16out_sm75: load_opt(
                &lib,
                b"sm75_dense_prefill_int8_g128_fp16out_sm75\0",
            ),
            fn_p2p_pair_reduce_fp16: load_opt(&lib, b"sm75_p2p_pair_reduce_fp16\0"),
            fn_p2p_pair_copy_fp16: load_opt(&lib, b"sm75_p2p_pair_copy_fp16\0"),
            fn_dcp2_pair_p2p_lse_fp16_gated: load_opt(
                &lib,
                b"sm75_dcp2_pair_p2p_lse_fp16_gated\0",
            ),
            fn_qsa_plan_bq2_union_blocks: load_opt(&lib, b"sm75_qsa_plan_bq2_union_blocks\0"),
            fn_qsa_flash_bq2_g8_bn32_ptx: load_opt(&lib, b"sm75_qsa_flash_bq2_g8_bn32_ptx\0"),
            fn_moe_nvfp4_gateup_bm64_fp32_2cta: load_opt(
                &lib,
                b"sm75_moe_nvfp4_gateup_bm64_fp32_2cta\0",
            ),
            fn_moe_nvfp4_prefill_2cta_fp32_sm75: load_opt(
                &lib,
                b"sm75_moe_nvfp4_prefill_2cta_fp32_sm75\0",
            ),
            _humming_lib: humming_lib.map(std::mem::ManuallyDrop::new),
            _lib: std::mem::ManuallyDrop::new(lib),
        })
    }

    /// Strict load: fails if ANY C-ABI v1 symbol from `sm75_aot.h` is absent.
    pub fn load_strict(path: impl AsRef<Path>) -> Result<Self> {
        let lib = Self::load_from_path(path)?;
        let missing = lib.missing_symbols();
        if !missing.is_empty() {
            return Err(Sm75Error::Loader(format!(
                "libvllm_sm75_aot.so ({}) is missing {} required symbols: {}",
                lib.loaded_path.display(),
                missing.len(),
                missing.join(", ")
            )));
        }
        Ok(lib)
    }

    pub fn loaded_path(&self) -> &Path {
        &self.loaded_path
    }

    pub fn humming_lib_path(&self) -> Option<&Path> {
        self.humming_lib_path.as_deref()
    }

    pub fn abi_version(&self) -> i32 {
        self.abi_version
    }

    /// Return the list of optional C-ABI v1 kernel symbols not exported by this `.so`.
    pub fn missing_symbols(&self) -> Vec<&'static str> {
        let mut out = Vec::new();
        macro_rules! check_sym {
            ($field:ident, $name:literal) => {
                if self.$field.is_none() {
                    out.push($name);
                }
            };
        }
        check_sym!(fn_topk_softmax, "sm75_topk_softmax_token_alpha");
        check_sym!(fn_dcp_direct, "sm75_dcp_direct_a2a_lse_reduce");
        check_sym!(fn_qsa_paged, "sm75_qsa_paged_wmma");
        check_sym!(fn_qsa_merge_splitk, "sm75_qsa_merge_splitk");
        check_sym!(fn_gdn_pack_qk, "sm75_gdn_pack_qk_fp16");
        check_sym!(fn_gdn_forward, "sm75_gdn_forward_fp16");
        check_sym!(fn_gdn_wu, "gdn_wu_fp16");
        check_sym!(fn_gdn_h, "gdn_h_fp16");
        check_sym!(fn_gdn_o, "gdn_o_fp16");
        check_sym!(fn_humming_gemm, "sm75_humming_gemm");
        check_sym!(fn_humming_repack, "sm75_humming_repack_weight");
        check_sym!(fn_humming_kernel_count, "sm75_humming_registered_kernel_count");
        check_sym!(fn_flash_attn, "sm75_flash_attn_forward");
        check_sym!(fn_hc_expand, "sm75_hc_expand_streams_fp16");
        check_sym!(fn_hc_pre_mix, "sm75_hc_pre_mix_fp16");
        check_sym!(fn_hc_post_mix, "sm75_hc_post_mix_fp16");
        check_sym!(fn_hc_collapse, "sm75_hc_collapse_streams_fp16");
        check_sym!(fn_hc_dynamic_gates, "sm75_hc_dynamic_gates_fp16");
        check_sym!(fn_ple_engram_gate_fuse, "sm75_ple_engram_gate_fuse_fp16");
        check_sym!(fn_ple_dilated_conv1d, "sm75_ple_dilated_conv1d_fp16");
        check_sym!(fn_qsa_kv_quant_store, "sm75_qsa_kv_quant_store");
        check_sym!(fn_qsa_mqa_indexer, "sm75_qsa_mqa_indexer_fp16");
        check_sym!(fn_qsa_persistent_topk, "sm75_qsa_persistent_topk");
        check_sym!(fn_gdn_causal_conv1d, "sm75_gdn_causal_conv1d_fp16");
        check_sym!(fn_gdn_fused_sigmoid_gating, "sm75_gdn_fused_sigmoid_gating");
        check_sym!(fn_gdn_state_rollback, "sm75_gdn_state_rollback");
        check_sym!(fn_dflash2_grouped_conv, "sm75_dflash2_grouped_conv_fp16");
        check_sym!(fn_p2p_allreduce, "sm75_p2p_allreduce_fp16_residual_rmsnorm");
        check_sym!(fn_rmsnorm, "sm75_rmsnorm_fp16");
        check_sym!(fn_fused_add_rmsnorm, "sm75_fused_add_rmsnorm_fp16");
        check_sym!(fn_qk_rmsnorm, "sm75_qk_rmsnorm_fp16");
        check_sym!(fn_silu_and_mul, "sm75_silu_and_mul_fp16");
        check_sym!(fn_interleaved_mrope_3d, "sm75_interleaved_mrope_3d_fp16");
        check_sym!(fn_argmax, "sm75_argmax_fp16");
        check_sym!(fn_vit_pos_embed_bilinear, "sm75_vit_pos_embed_bilinear_fp16");
        check_sym!(fn_vit_rope_2d, "sm75_vit_rope_2d_fp16");
        check_sym!(fn_vit_deepstack_inject, "sm75_vit_deepstack_inject_fp16");
        check_sym!(fn_vit_layernorm, "sm75_vit_layernorm_fp16");
        check_sym!(fn_vit_bias_act, "sm75_vit_bias_act_fp16");
        check_sym!(fn_embedding_lookup_hc, "sm75_embedding_lookup_hc_fp16");
        check_sym!(fn_hc_combine_norm, "sm75_hc_combine_norm_fp16");
        check_sym!(fn_hc_silu_div, "sm75_hc_silu_div_fp16");
        check_sym!(fn_hc_gate_mix, "sm75_hc_gate_mix_fp16");
        check_sym!(fn_ple_gate, "sm75_ple_gate_fp16");
        check_sym!(fn_ple_dilated_conv_add, "sm75_ple_dilated_conv_add_fp16");
        check_sym!(fn_gdn_split_l2norm, "sm75_gdn_split_l2norm_fp16");
        check_sym!(fn_gdn_rmsnorm_silu_gate, "sm75_gdn_rmsnorm_silu_gate_fp16");
        check_sym!(fn_gdn_rmsnorm_sigmoid_gate, "sm75_gdn_rmsnorm_sigmoid_gate_fp16");
        check_sym!(fn_qsa_split_qgate, "sm75_qsa_split_qgate_fp16");
        check_sym!(fn_qsa_neox_partial_rope, "sm75_qsa_neox_partial_rope_fp16");
        check_sym!(fn_moe_align_ep_tokens, "sm75_moe_align_ep_tokens");
        check_sym!(fn_moe_scatter_add_shared, "sm75_moe_scatter_add_shared_fp16");
        check_sym!(fn_argmax_with_val, "sm75_argmax_with_val_fp16");
        check_sym!(fn_fp8_dequant_f16, "sm75_fp8_dequant_f16");
        check_sym!(fn_gdn_chunk_local_cumsum, "sm75_gdn_chunk_local_cumsum_fp32");
        check_sym!(fn_qsa_relu_sum_4heads, "sm75_qsa_relu_sum_4heads_fp16");
        check_sym!(fn_qsa_dequant_kv_range, "sm75_qsa_dequant_kv_range_fp16");
        check_sym!(
            fn_qsa_prefill_softmax_mask,
            "sm75_qsa_prefill_softmax_mask_fp16"
        );
        check_sym!(
            fn_qsa_online_softmax_update,
            "sm75_qsa_online_softmax_update_fp32"
        );
        check_sym!(
            fn_qsa_prefill_finalize_gate,
            "sm75_qsa_prefill_finalize_gate_fp16"
        );
        check_sym!(fn_moe_align_ep_compact, "sm75_moe_align_ep_compact");
        check_sym!(fn_moe_gather_compact, "sm75_moe_gather_compact_fp16");
        check_sym!(fn_silu_and_mul_compact, "sm75_silu_and_mul_compact_fp16");
        check_sym!(
            fn_moe_scatter_add_compact,
            "sm75_moe_scatter_add_compact_fp16"
        );
        check_sym!(fn_humming_select_block_m, "sm75_humming_select_block_m");
        check_sym!(fn_humming_gemm_bm, "sm75_humming_gemm_bm");
        check_sym!(fn_gdn_forward_indexed, "sm75_gdn_forward_indexed_fp16");
        check_sym!(
            fn_p2p_allreduce_hc_combine_norm,
            "sm75_p2p_allreduce_hc_combine_norm_fp16"
        );
        check_sym!(fn_p2p_allreduce_fp32, "sm75_p2p_allreduce_fp32");
        check_sym!(fn_p2p_allgather_fp16, "sm75_p2p_allgather_fp16");
        check_sym!(fn_fp16_gemv_nt, "sm75_fp16_gemv_nt");
        check_sym!(
            fn_vocab_parallel_embed_hc,
            "sm75_vocab_parallel_embed_hc_fp16"
        );
        check_sym!(fn_topk_vocab_fp16, "sm75_topk_vocab_fp16");
        check_sym!(
            fn_apply_rep_penalty_and_sample,
            "sm75_apply_rep_penalty_and_sample_fp16"
        );
        check_sym!(
            fn_qsa_dcp_localize_packed,
            "sm75_qsa_dcp_localize_packed_i32"
        );
        check_sym!(fn_qsa_dcp_gate_f32_to_f16, "sm75_qsa_dcp_gate_f32_to_f16");
        check_sym!(fn_gdn_spec_verify, "sm75_gdn_spec_verify_fp16");
        check_sym!(
            fn_gdn_causal_conv1d_spec,
            "sm75_gdn_causal_conv1d_spec_fp16"
        );
        check_sym!(fn_ple_dilated_conv_spec, "sm75_ple_dilated_conv_spec_fp16");
        check_sym!(
            fn_dflash2_dynamic_grouped_conv,
            "sm75_dflash2_dynamic_grouped_conv_fp16"
        );
        check_sym!(
            fn_dflash2_residual_rmsnorm_f32,
            "sm75_dflash2_residual_rmsnorm_f32"
        );
        check_sym!(fn_dflash2_kv_ring_store, "sm75_dflash2_kv_ring_store_fp16");
        check_sym!(fn_dflash2_swa_attn, "sm75_dflash2_swa_attn_fp16");
        check_sym!(
            fn_dflash2_candidate_edge_partial,
            "sm75_dflash2_candidate_edge_partial_f32"
        );
        check_sym!(fn_qsa_compress_store, "sm75_qsa_compress_store_fp16");
        check_sym!(fn_qsa_mqa_paged_decode, "sm75_qsa_mqa_paged_decode_fp16");
        check_sym!(fn_qsa_expand_block_indices, "sm75_qsa_expand_block_indices");
        check_sym!(fn_hc_down_inj_silu_gemv, "sm75_hc_down_inj_silu_gemv_fp16");
        check_sym!(fn_hc_up_gate_mix_gemv, "sm75_hc_up_gate_mix_gemv_fp16");
        check_sym!(
            fn_dcp_direct_gated_fp16,
            "sm75_dcp_direct_a2a_lse_reduce_gated_fp16"
        );
        check_sym!(fn_qsa_topk_fast, "sm75_qsa_topk_fast");
        check_sym!(fn_copy_strided_rows_fp16, "sm75_copy_strided_rows_fp16");
        check_sym!(fn_vocab_row_lse_fp16, "sm75_vocab_row_lse_fp16");
        check_sym!(
            fn_dflash2_dynamic_grouped_conv_scaled,
            "sm75_dflash2_dynamic_grouped_conv_scaled_fp16"
        );
        check_sym!(
            fn_dflash2_residual_rmsnorm_bf16_f32,
            "sm75_dflash2_residual_rmsnorm_bf16_f32"
        );
        check_sym!(
            fn_dflash2_swa_attn_scaled,
            "sm75_dflash2_swa_attn_scaled_fp16"
        );
        check_sym!(
            fn_dflash2_mlp_encode_bf16,
            "sm75_dflash2_mlp_encode_bf16_fp16"
        );
        check_sym!(
            fn_dflash2_mlp_sync_scales,
            "sm75_dflash2_mlp_sync_scales_fp16"
        );
        check_sym!(
            fn_dflash2_all_edges_partial,
            "sm75_dflash2_all_edges_partial_f32"
        );
        check_sym!(fn_p2p_dma_allgather_fp16, "sm75_p2p_dma_allgather_fp16");
        check_sym!(
            fn_p2p_dma_reducescatter_fp16,
            "sm75_p2p_dma_reducescatter_fp16"
        );
        check_sym!(
            fn_humming_gemm_int8_group128,
            "sm75_humming_gemm_int8_group128"
        );
        check_sym!(
            fn_humming_int8_kernel_count,
            "sm75_humming_int8_registered_kernel_count"
        );
        check_sym!(
            fn_humming_register_int8_fallback,
            "sm75_humming_register_int8_fallback_kernel"
        );
        check_sym!(fn_int8_gemv_w8a8_group128, "sm75_int8_gemv_w8a8_group128");
        check_sym!(fn_int8_gemv_w8a16_group128, "sm75_int8_gemv_w8a16_group128");
        check_sym!(
            fn_quantize_dynamic_group128_fp16_to_int8,
            "sm75_quantize_dynamic_group128_fp16_to_int8"
        );
        check_sym!(fn_rmsnorm_to_int8_g128, "sm75_rmsnorm_to_int8_g128");
        check_sym!(fn_hc_mix_to_int8_g128, "sm75_hc_mix_to_int8_g128");
        check_sym!(fn_silu_mul_to_int8_g128, "sm75_silu_mul_to_int8_g128");
        check_sym!(fn_int8_repack_flat_weight, "sm75_int8_repack_flat_weight");
        check_sym!(fn_hc_down_inj_gemv_w8a16, "sm75_hc_down_inj_gemv_w8a16");
        check_sym!(
            fn_hc_up_gate_mix_gemv_w8a16,
            "sm75_hc_up_gate_mix_gemv_w8a16"
        );
        check_sym!(
            fn_hc_combine_norm_to_int8_g128,
            "sm75_hc_combine_norm_to_int8_g128"
        );
        check_sym!(
            fn_hc_silu_div_to_int8_g128,
            "sm75_hc_silu_div_to_int8_g128"
        );
        check_sym!(
            fn_fused_qknorm_rope_kv_store,
            "sm75_fused_qknorm_rope_kv_store"
        );
        check_sym!(fn_gdn_wy_prep_ap_fp16, "sm75_gdn_wy_prep_ap_fp16");
        check_sym!(fn_gdn_wy_recurrent_o_fp16, "sm75_gdn_wy_recurrent_o_fp16");
        check_sym!(
            fn_fa2_d256_paged_prefill_fp16,
            "sm75_fa2_d256_paged_prefill_fp16"
        );
        check_sym!(fn_nvfp4_repack_vec4, "sm75_nvfp4_repack_vec4");
        check_sym!(
            fn_skinny_moe_nvfp4_w13_swiglu,
            "sm75_skinny_moe_nvfp4_w13_swiglu"
        );
        check_sym!(
            fn_skinny_moe_nvfp4_w2_shared_reduce,
            "sm75_skinny_moe_nvfp4_w2_shared_reduce"
        );
        check_sym!(
            fn_transposed_tc_gemm_fp16_m2_8,
            "sm75_transposed_tc_gemm_fp16_m2_8"
        );
        check_sym!(
            fn_transposed_tc_gemm_int8_g128_m2_8,
            "sm75_transposed_tc_gemm_int8_g128_m2_8"
        );
        check_sym!(
            fn_qsa_union_page_verify_m2_8,
            "sm75_qsa_union_page_verify_m2_8"
        );
        check_sym!(fn_qsa_scorer_hmma_m16n8k8, "sm75_qsa_scorer_hmma_m16n8k8");
        check_sym!(fn_p2p_top1_reduce_fp16, "sm75_p2p_top1_reduce_fp16");
        check_sym!(
            fn_p2p_spec_selector_graph,
            "sm75_p2p_spec_selector_graph"
        );
        check_sym!(
            fn_lm_head_int4_qpn4_certify_fp16,
            "sm75_lm_head_int4_qpn4_certify_fp16"
        );
        check_sym!(fn_mtp_advance_draft_step, "sm75_mtp_advance_draft_step");
        check_sym!(fn_mtp_sync_compact, "sm75_mtp_sync_compact");
        check_sym!(
            fn_lm_head_hot_vocab_nvfp4,
            "sm75_lm_head_hot_vocab_nvfp4"
        );
        check_sym!(
            fn_skinny_moe_int8_g128_w8a16,
            "sm75_skinny_moe_int8_g128_w8a16"
        );
        check_sym!(
            fn_moe_scatter_add_weighted_compact_fp16,
            "sm75_moe_scatter_add_weighted_compact_fp16"
        );
        check_sym!(
            fn_fa2_d256_paged_prefill_lse_fp16,
            "sm75_fa2_d256_paged_prefill_lse_fp16"
        );
        check_sym!(
            fn_p2p_allreduce_fp32_hier,
            "sm75_p2p_allreduce_fp32_hier"
        );
        check_sym!(
            fn_p2p_allgather_fp16_hier,
            "sm75_p2p_allgather_fp16_hier"
        );
        check_sym!(fn_p2p_sm_uva_canary, "sm75_p2p_sm_uva_canary");
        check_sym!(
            fn_quantize_per_row_i8_fp16,
            "sm75_quantize_per_row_i8_fp16"
        );
        check_sym!(
            fn_dequant_i32_per_row_col_to_fp16,
            "sm75_dequant_i32_per_row_col_to_fp16"
        );
        check_sym!(
            fn_p2p_tp4_direct_rs_push4_fp16,
            "sm75_p2p_tp4_direct_rs_push4_fp16"
        );
        check_sym!(
            fn_p2p_hier_pix_node_ar_fp16,
            "sm75_p2p_hier_pix_node_ar_fp16"
        );
        check_sym!(
            fn_p2p_ar_postnorm_res_prenorm_fp16,
            "sm75_p2p_ar_postnorm_res_prenorm_fp16"
        );
        check_sym!(
            fn_qsa_indexer_causal_scores_fp16,
            "sm75_qsa_indexer_causal_scores_fp16"
        );
        check_sym!(
            fn_fa2_d128_paged_prefill_fp16,
            "sm75_fa2_d128_paged_prefill_fp16"
        );
        check_sym!(fn_fa2_d128_decode_fp16, "sm75_fa2_d128_decode_fp16");
        check_sym!(
            fn_nvfp4_embedding_lookup_fp16,
            "sm75_nvfp4_embedding_lookup_fp16"
        );
        check_sym!(
            fn_muse_qknorm_rope_kv_store_fp16,
            "sm75_muse_qknorm_rope_kv_store_fp16"
        );
        check_sym!(
            fn_muse_sigmoid_gate_mul_strided_fp16,
            "sm75_muse_sigmoid_gate_mul_strided_fp16"
        );
        check_sym!(
            fn_muse_postnorm_res_prenorm_fp16,
            "sm75_muse_postnorm_res_prenorm_fp16"
        );
        check_sym!(fn_softcap_logits_fp32, "sm75_softcap_logits_fp32");
        check_sym!(fn_qsa_plan_direct_bq4_dcp2, "sm75_qsa_plan_direct_bq4_dcp2");
        check_sym!(
            fn_qsa_flash_bq4_g8_bn32_ptx,
            "sm75_qsa_flash_bq4_g8_bn32_ptx"
        );
        check_sym!(
            fn_qsa_indexer_causal_smem_fp16out,
            "sm75_qsa_indexer_causal_smem_fp16out"
        );
        check_sym!(fn_qsa_topk512_2pass_sorted, "sm75_qsa_topk512_2pass_sorted");
        check_sym!(
            fn_dcp2_a2a_lse_reduce_fp16_gated,
            "sm75_dcp2_a2a_lse_reduce_fp16_gated"
        );
        check_sym!(
            fn_gdn_conv1d_split_l2norm_fp16,
            "sm75_gdn_conv1d_split_l2norm_fp16"
        );
        check_sym!(
            fn_hc_stage1_norm_int8_inj_sm75,
            "sm75_hc_stage1_norm_int8_inj_sm75"
        );
        check_sym!(
            fn_hc_stage2_up_imma_gate_mix_sm75,
            "sm75_hc_stage2_up_imma_gate_mix_sm75"
        );
        check_sym!(fn_moe_prefill_fused_sm75, "sm75_moe_prefill_fused_sm75");
        check_sym!(
            fn_p2p_push_reducescatter4_fp16,
            "sm75_p2p_push_reducescatter4_fp16"
        );
        check_sym!(fn_p2p_push_allgather4_fp16, "sm75_p2p_push_allgather4_fp16");
        check_sym!(fn_dflash_sum_peer_fp16, "sm75_dflash_sum_peer_fp16");
        check_sym!(
            fn_moe_prefill_fused_int8_g128_sm75,
            "sm75_moe_prefill_fused_int8_g128_sm75"
        );
        check_sym!(
            fn_gdn_wy_prep_ap_2cta_sm75,
            "sm75_gdn_wy_prep_ap_2cta_sm75"
        );
        check_sym!(
            fn_gdn_wy_recurrent_o_2cta_sm75,
            "sm75_gdn_wy_recurrent_o_2cta_sm75"
        );
        check_sym!(
            fn_dense_prefill_int8_g128_fp16out_sm75,
            "sm75_dense_prefill_int8_g128_fp16out_sm75"
        );
        check_sym!(fn_p2p_pair_reduce_fp16, "sm75_p2p_pair_reduce_fp16");
        check_sym!(fn_p2p_pair_copy_fp16, "sm75_p2p_pair_copy_fp16");
        check_sym!(
            fn_dcp2_pair_p2p_lse_fp16_gated,
            "sm75_dcp2_pair_p2p_lse_fp16_gated"
        );
        check_sym!(
            fn_qsa_plan_bq2_union_blocks,
            "sm75_qsa_plan_bq2_union_blocks"
        );
        check_sym!(
            fn_qsa_flash_bq2_g8_bn32_ptx,
            "sm75_qsa_flash_bq2_g8_bn32_ptx"
        );
        check_sym!(
            fn_moe_nvfp4_gateup_bm64_fp32_2cta,
            "sm75_moe_nvfp4_gateup_bm64_fp32_2cta"
        );
        check_sym!(
            fn_moe_nvfp4_prefill_2cta_fp32_sm75,
            "sm75_moe_nvfp4_prefill_2cta_fp32_sm75"
        );
        out
    }

    /* ===================================================================== */
    /* 0. ABI Handshake & Device Verification                                */
    /* ===================================================================== */

    pub fn sm75_aot_verify_device(&self, device_id: i32) -> Result<()> {
        let status = unsafe { (self.fn_verify_device)(device_id) };
        check_status(status, "sm75_aot_verify_device")
    }

    /* ===================================================================== */
    /* 1. Fused SM75 Warp-Level MoE Top-K Softmax + token_alpha              */
    /* ===================================================================== */

    /// True when all 11 v0.3.0 Wave W2 (`§11r`) C-ABI symbols are exported by this `.so`.
    #[inline]
    pub fn has_v030_kernels(&self) -> bool {
        self.has_fused_qknorm_rope_kv_store()
            && self.has_gdn_wy_prefill()
            && self.has_fa2_d256_paged_prefill()
            && self.has_skinny_moe_nvfp4()
            && self.has_transposed_tc_gemm()
            && self.has_qsa_union_scorer()
    }
}
