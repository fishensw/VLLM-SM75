//! Real GPU worker-colocated DFlash2 (`z-lab/Qwen4-35B-A3B-DFlash2-7` &
//! `meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant`) block-diffusion speculative drafter.
//!
//! Shared linear weight types (`DenseLinearWeight`, `Int8FlatWeight`, `SharedLmHeadInt8`,
//! `SharedTargetNvfp4Embed`, `SlicedWeightHost`, `Int8QuantSummary`, `CublasLtInt8PerChannel`)
//! and quantized GEMM dispatch helpers now live in [`crate::common::weights`] and
//! [`crate::common::gemm`].
//!
//! NOTE (Wave 1B / B7-N6 & B7-N10): `MuseAdaptiveDraftController` (along with `DraftWidths`,
//! `DraftHistory`, `MuseDecodeMode`, and `MuseDraftDecision`) has been moved OUT of `spec::dflash2`
//! into Muse-specific `models/muse/adaptive_spec.rs`. `Qwen4DFlash2GpuDrafter` retains only the
//! pure `adaptive_enabled: bool` flag (`adaptive_enabled()` / `set_adaptive_enabled()`).

use crate::common::gemm::{
    can_use_transposed_tc_int8_m2_8, can_use_transposed_tc_int8_m2_8_for_mode,
    dispatch_w8a8_int8_weight, env_int8_decode_w8a8, humming_int8_prefers_stream_k,
    muse_humming_nvfp4_launch_policy, try_dispatch_cublaslt_int8_prefill, FusedSplit2Table,
    FusedSplit3Table,
};
use crate::common::weights::{
    decode_cols_f16, decode_cols_host, decode_full_2d_host, decode_raw_slice_f16, decode_rows_f16,
    decode_rows_host, f32_to_fp8_e4m3fn, fuse_nvfp4_w13_scales, load_full_f16,
    quantize_and_upload_dense_weight, resolve_required, upload_bytes, upload_f16, upload_f32,
    DenseLinearWeight, Int8FlatWeight, Int8QuantSummary, SharedLmHeadInt8,
    SharedTargetNvfp4Embed, SlicedWeightHost,
};
use crate::context::{splitmix64, transposed_tc_int8_min_m};
use crate::spec::workspace::{
    p2p_allreduce_fp16_with_peer_scratch, query_device_sm_count, resolve_device_sm_count,
    spec_allgather_and_sum_peer_fp16, DeviceChainVerifyState, SharedTargetLmHead, SpecRuntimeRefs,
    SPEC_DEVICE_CHAIN_MAX_BATCH,
};
use sm75_aot_sys::{
    Sm75AotLibrary, Sm75HummingGemmArgs, Sm75HummingGemmKind, Sm75HummingRepackArgs,
    Sm75HummingWeightDType, SM75_ERR_UNSUPPORTED,
};
use sm75_core::{
    DenseQuantMode, LmHeadQuantMode, Result, SamplingParams, Sm75Error, DEFAULT_INT8_SQNR_MIN_DB,
};
use sm75_cuda::{
    is_thread_local_capture_active, CublasHandle, CudaBackend, CudaEvent, CudaRuntime, CudaStream,
    DeviceBuffer, PinnedBuffer, StaticArena, ThreadLocalCudaGraph,
};
use sm75_loader::{
    bf16_bits_to_f32, f16_bits_to_f32, f32_to_f16_bits_clamped, fp8_e4m3fn_to_f32,
    should_never_quantize_tensor, transform_humming_nvfp4_weight_scale, wildcard_match,
    RealCheckpointInspector, SafeDType, INT8_BS_TILE_N, INT8_GROUP_SIZE,
};
use std::collections::{BTreeMap, HashMap};
use std::ffi::c_void;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

const DFLASH2_CTX_CHUNK_TOKENS: usize = 512;
const DFLASH2_CTX_GRAPH_MAX_TOKENS: usize = 64;
const DFLASH2_DRAFT_GRAPH_MAX_BATCH: usize = 16;
const DFLASH2_LM_HEAD_CHUNK_ROWS: usize = 64;
const DFLASH2_GEMV_MAX_M: usize = 2;
const DFLASH2_SM75_ACTIVATION_GAIN: f32 = 32.0;
const DFLASH2_SM75_RESIDUAL_GAIN: f32 = 256.0;
const DFLASH2_SM75_HALF_PAYLOAD_LIMIT: f32 = 32752.0;
const DFLASH2_P2P_SINGLE_CTA_MAX_FP16_ELEMS: usize = 32_768;
const DFLASH2_P2P_PER_TOK_MAX_TOKENS: usize = 64;
const DFLASH2_P2P_PER_TOK_HIDDEN_SIZE: usize = 2048;

/// Check whether `(num_tokens, hidden_size)` hits a 1-launch UVA P2P pure-AR fast path in
/// `sm75_p2p_allreduce_hc_combine_norm_fp16` (`residual == nullptr`):
/// - Single-CTA path (`elems <= 32_768`, arbitrary `hidden_size`), matching `kSingleCtaMaxFp16Elems`;
/// - Per-token independent CTA path (`hidden_size == 2048 && num_tokens <= 64`, up to `131_072`
///   elems), matching `kPerTokMaxTokens = 64, kPerTokHiddenSize = 2048` in `p2p_collectives.cu`
///   (covers Qwen4 `C=4, K=7 -> t_draft=32, elems=65_536` in 1 kernel launch!).
#[inline]
pub(crate) const fn dflash2_p2p_fast_ar_eligible(num_tokens: usize, hidden_size: usize) -> bool {
    let elems = num_tokens.saturating_mul(hidden_size);
    elems > 0
        && (elems & 7) == 0
        && (elems <= DFLASH2_P2P_SINGLE_CTA_MAX_FP16_ELEMS
            || (hidden_size == DFLASH2_P2P_PER_TOK_HIDDEN_SIZE
                && num_tokens <= DFLASH2_P2P_PER_TOK_MAX_TOKENS))
}

/// Decide whether DFlash2's shared INT8 `lm_head_tp` should quantize `d_mask_h_ptr` via
/// DynamicGroup128 and dispatch `dispatch_w8a8_int8_weight` (Humming `m8n8k16` IMMA Tensor Core):
/// - `LmHeadQuantMode::Int8Group128`: `m_mask > 8 || decode_w8a8` (unchanged).
/// - `LmHeadQuantMode::W8A16`: keeps `m_mask <= 8` (`C=1, K=7 -> m_mask=7`) strictly on exact
///   `int8_gemv_w8a16_group128`; for `m_mask > 8` (`C=2..4 -> m_mask=14..28`), upgrades to
///   Humming W8A8 IMMA Tensor Core whenever the weight uses Humming layout (`n % 64 == 0`,
///   `h % 128 == 0`, `humming_supported == true`), cutting `[28, 62080, 2048]` GEMV latency!
#[inline]
pub(crate) fn should_use_lm_head_w8a8_tc(
    lm: &SharedLmHeadInt8,
    m_mask: usize,
    h: usize,
    decode_w8a8: bool,
) -> bool {
    if (h % INT8_GROUP_SIZE) != 0 {
        return false;
    }
    match lm.mode {
        LmHeadQuantMode::Int8Group128 => m_mask > 8 || decode_w8a8,
        LmHeadQuantMode::W8A16 => {
            m_mask > 8
                && (lm.weight.n % INT8_BS_TILE_N) == 0
                && lm.weight.bs_is_humming_layout
                && lm.weight.humming_supported.load(Ordering::Relaxed)
        }
        LmHeadQuantMode::Fp16 => false,
    }
}

/* ========================================================================= */
/* Wave R1-B / R1-B.2 (Contract C-R1B.2): Shared SM75 Native INT8 Primitives */
/* ========================================================================= */

/// Check opt-in override `SM75_RT_INT8_DECODE_W8A8=1`.

const fn align4(n: usize) -> usize {
    (n + 3) & !3
}

#[inline]
const fn select_ctx_graph_cap(num_tokens: usize) -> Option<usize> {
    if num_tokens == 0 || num_tokens > DFLASH2_CTX_GRAPH_MAX_TOKENS {
        None
    } else if num_tokens <= 8 {
        Some(8)
    } else if num_tokens <= 16 {
        Some(16)
    } else if num_tokens <= 32 {
        Some(32)
    } else {
        Some(64)
    }
}

/// ModelOpt quantization config parsed from `config.json -> quantization_config`
/// (e.g. `meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant` `W4A16_NVFP4`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DFlash2QuantConfig {
    pub quant_method: String,
    pub quant_algo: String,
    pub group_size: usize,
    pub kv_cache_quant_algo: Option<String>,
    pub exclude_modules: Vec<String>,
}

impl DFlash2QuantConfig {
    /// Canonical Contract C-006 `W4A16_NVFP4` quantization config for
    /// `meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant`.
    pub fn muse_w4a16_nvfp4_default() -> Self {
        Self {
            quant_method: "modelopt".to_string(),
            quant_algo: "W4A16_NVFP4".to_string(),
            group_size: 16,
            kv_cache_quant_algo: None,
            exclude_modules: vec![
                "candidate_selector*".to_string(),
                "*attention_conv*".to_string(),
                "*mlp_conv*".to_string(),
                "*embed_tokens*".to_string(),
                "*lm_head*".to_string(),
            ],
        }
    }

    #[inline]
    pub fn is_w4a16_nvfp4(&self) -> bool {
        self.quant_method.eq_ignore_ascii_case("modelopt")
            && self.quant_algo.to_ascii_uppercase().contains("NVFP4")
            && self.group_size == 16
    }

    /// Returns `true` when `tensor_or_module_name` matches any glob pattern in `exclude_modules`
    /// (tested against raw name, optional `model.`-stripped name, and `.weight`/scale-stripped stem).
    pub fn is_module_excluded(&self, tensor_or_module_name: &str) -> bool {
        fn strip_suffix(s: &str) -> &str {
            for sfx in [
                ".weight_scale_2",
                ".weight_scale",
                ".input_scale",
                ".weight",
                ".bias",
            ] {
                if let Some(stem) = s.strip_suffix(sfx) {
                    return stem;
                }
            }
            s
        }
        let stripped_prefix = tensor_or_module_name
            .strip_prefix("model.")
            .unwrap_or(tensor_or_module_name);
        let candidates = [
            tensor_or_module_name,
            stripped_prefix,
            strip_suffix(tensor_or_module_name),
            strip_suffix(stripped_prefix),
        ];
        self.exclude_modules
            .iter()
            .any(|pat| candidates.iter().any(|c| wildcard_match(pat, c)))
    }

    /// Returns `true` when this config declares `W4A16_NVFP4` and the module is NOT excluded.
    #[inline]
    pub fn is_nvfp4_eligible(&self, tensor_or_module_name: &str) -> bool {
        self.is_w4a16_nvfp4() && !self.is_module_excluded(tensor_or_module_name)
    }
}

/// Validated per-rank TP sharding geometry for a DFlash2 draft model (TP1 / TP2 / TP4 / TP8).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DFlash2TpSharding {
    pub tp: usize,
    pub rank: usize,
    pub q_heads_local: usize,
    pub kv_heads_local: usize,
    pub kv_rank: usize,
    pub q_dim_local: usize,
    pub kv_dim_local: usize,
    pub qkv_dim_local: usize,
    pub inter_local: usize,
    pub rank_local: usize,
    pub num_conv_groups: usize,
}


pub struct DFlash2DraftConfig {
    pub hidden_size: usize,
    pub target_hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub sliding_window: usize,
    pub use_sliding_window: bool,
    pub max_window_layers: Option<usize>,
    pub layer_types: Vec<String>,
    pub is_causal: bool,
    pub is_neox_style: bool,
    pub attention_value_scale: f32,
    pub is_bf16_checkpoint: bool,
    pub rms_norm_eps: f32,
    pub rope_theta: f32,
    pub partial_rotary_factor: f32,
    pub vocab_size: usize,
    pub max_position_embeddings: usize,
    pub num_target_layers: Option<usize>,
    pub bos_token_id: Option<u32>,
    pub eos_token_ids: Vec<u32>,
    pub pad_token_id: Option<u32>,
    pub block_size: usize,
    pub mask_token_id: u32,
    pub target_layer_ids: Vec<usize>,
    pub conv_kernel_size: usize,
    pub conv_group_size: usize,
    pub selector_rank: usize,
    pub selector_top_k: usize,
    pub output_multiplier: f32,
    pub input_embedding_scale: f32,
    pub final_logit_softcapping: Option<f32>,
    pub quantization: Option<DFlash2QuantConfig>,
}

impl Default for DFlash2DraftConfig {
    fn default() -> Self {
        Self {
            hidden_size: 2048,
            target_hidden_size: 2048,
            intermediate_size: 6144,
            num_hidden_layers: 5,
            num_attention_heads: 16,
            num_key_value_heads: 2,
            head_dim: 128,
            sliding_window: 2048,
            use_sliding_window: true,
            max_window_layers: None,
            layer_types: Vec::new(),
            is_causal: false,
            is_neox_style: true,
            attention_value_scale: 1.0,
            is_bf16_checkpoint: false,
            rms_norm_eps: 1e-6,
            rope_theta: 10_000_000.0,
            partial_rotary_factor: 1.0,
            vocab_size: 248_320,
            max_position_embeddings: 1_048_576,
            num_target_layers: None,
            bos_token_id: None,
            eos_token_ids: Vec::new(),
            pad_token_id: None,
            block_size: 8,
            mask_token_id: 248_077,
            target_layer_ids: vec![19, 23, 27, 31, 35],
            conv_kernel_size: 2,
            conv_group_size: 16,
            selector_rank: 256,
            selector_top_k: 16,
            output_multiplier: 1.0,
            input_embedding_scale: 1.0,
            final_logit_softcapping: None,
            quantization: None,
        }
    }
}

impl DFlash2DraftConfig {
    /// Exact Contract C-006 configuration for `meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant`.
    pub fn muse_glimmer_1_5_30b_default() -> Self {
        Self {
            hidden_size: 6656,
            target_hidden_size: 6656,
            intermediate_size: 19968,
            num_hidden_layers: 5,
            num_attention_heads: 32,
            num_key_value_heads: 8,
            head_dim: 128,
            sliding_window: 2048,
            use_sliding_window: true,
            max_window_layers: Some(5),
            layer_types: vec!["sliding_attention".to_string(); 5],
            is_causal: false,
            is_neox_style: true,
            attention_value_scale: 1.0,
            is_bf16_checkpoint: true,
            rms_norm_eps: 1e-5,
            rope_theta: 500_000.0,
            partial_rotary_factor: 1.0,
            vocab_size: 202_048,
            max_position_embeddings: 1_048_576,
            num_target_layers: Some(52),
            bos_token_id: Some(200_000),
            eos_token_ids: vec![200_001, 200_008],
            pad_token_id: Some(200_018),
            block_size: 16,
            mask_token_id: 201_818,
            target_layer_ids: vec![1, 13, 25, 37, 49],
            conv_kernel_size: 2,
            conv_group_size: 16,
            selector_rank: 256,
            selector_top_k: 16,
            output_multiplier: 1.0,
            input_embedding_scale: 1.0,
            final_logit_softcapping: None,
            quantization: Some(DFlash2QuantConfig::muse_w4a16_nvfp4_default()),
        }
    }

    /// True when this config matches the 5-layer Muse-Glimmer-1.5-30B DFlash-2 assistant schema.
    #[inline]
    pub fn is_muse_glimmer(&self) -> bool {
        self.hidden_size == 6656
            && self.num_hidden_layers == 5
            && (self.vocab_size == 202_048
                || self.num_target_layers == Some(52)
                || self.target_layer_ids.as_slice() == [1, 13, 25, 37, 49])
    }

    /// True when all draft layers use `sliding_attention` (or `layer_types` is omitted).
    #[inline]
    pub fn is_all_sliding_attention(&self) -> bool {
        self.layer_types.is_empty()
            || (self.layer_types.len() == self.num_hidden_layers
                && self.layer_types.iter().all(|t| t == "sliding_attention"))
    }

    /// True when `quantization_config` declares ModelOpt `W4A16_NVFP4` (`group_size=16`).
    #[inline]
    pub fn is_w4a16_nvfp4(&self) -> bool {
        self.quantization
            .as_ref()
            .is_some_and(DFlash2QuantConfig::is_w4a16_nvfp4)
    }

    /// True when `quantization_config.exclude_modules` excludes `tensor_or_module_name`.
    #[inline]
    pub fn is_nvfp4_excluded(&self, tensor_or_module_name: &str) -> bool {
        self.quantization
            .as_ref()
            .is_some_and(|q| q.is_module_excluded(tensor_or_module_name))
    }

    /// Compute and validate per-rank TP sharding geometry across TP1 / TP2 / TP4 / TP8.
    pub fn resolve_tp_sharding(&self, tp: usize, rank: usize) -> Result<DFlash2TpSharding> {
        let tp = tp.max(1);
        if rank >= tp {
            return Err(Sm75Error::InvalidConfig(format!(
                "DFlash2 rank={rank} >= world_size={tp}"
            )));
        }
        if self.num_attention_heads == 0 || self.num_attention_heads % tp != 0 {
            return Err(Sm75Error::InvalidConfig(format!(
                "DFlash2 num_attention_heads={} not divisible by tp={tp}",
                self.num_attention_heads
            )));
        }
        let q_heads_local = self.num_attention_heads / tp;

        let (kv_heads_local, kv_rank) = if self.num_key_value_heads >= tp {
            if self.num_key_value_heads % tp != 0 {
                return Err(Sm75Error::InvalidConfig(format!(
                    "DFlash2 num_key_value_heads={} not divisible by tp={tp}",
                    self.num_key_value_heads
                )));
            }
            (self.num_key_value_heads / tp, rank)
        } else {
            if self.num_key_value_heads == 0 || tp % self.num_key_value_heads != 0 {
                return Err(Sm75Error::InvalidConfig(format!(
                    "DFlash2 tp={tp} not divisible by num_key_value_heads={}",
                    self.num_key_value_heads
                )));
            }
            (1usize, (rank * self.num_key_value_heads) / tp)
        };

        if self.intermediate_size == 0 || self.intermediate_size % tp != 0 {
            return Err(Sm75Error::InvalidConfig(format!(
                "DFlash2 intermediate_size={} not divisible by tp={tp}",
                self.intermediate_size
            )));
        }
        let inter_local = self.intermediate_size / tp;

        if self.selector_rank == 0 || self.selector_rank % tp != 0 {
            return Err(Sm75Error::InvalidConfig(format!(
                "DFlash2 selector_rank={} not divisible by tp={tp}",
                self.selector_rank
            )));
        }
        let rank_local = self.selector_rank / tp;

        if self.conv_group_size == 0 || self.hidden_size % self.conv_group_size != 0 {
            return Err(Sm75Error::InvalidConfig(format!(
                "DFlash2 hidden_size={} not divisible by conv_group_size={}",
                self.hidden_size, self.conv_group_size
            )));
        }
        let num_conv_groups = self.hidden_size / self.conv_group_size;
        let q_dim_local = q_heads_local * self.head_dim;
        let kv_dim_local = kv_heads_local * self.head_dim;
        let qkv_dim_local = q_dim_local + 2 * kv_dim_local;

        Ok(DFlash2TpSharding {
            tp,
            rank,
            q_heads_local,
            kv_heads_local,
            kv_rank,
            q_dim_local,
            kv_dim_local,
            qkv_dim_local,
            inter_local,
            rank_local,
            num_conv_groups,
        })
    }

    /// Parse `config.json` in `draft_model_path` (or its parent directory if a file path was passed).
    pub fn load_from_dir(draft_model_path: &Path) -> Result<Self> {
        let dir = if draft_model_path.is_file() {
            draft_model_path.parent().unwrap_or(draft_model_path)
        } else {
            draft_model_path
        };
        let cfg_path = dir.join("config.json");
        if !cfg_path.is_file() {
            return Ok(Self::default());
        }
        let text = std::fs::read_to_string(&cfg_path).map_err(|e| {
            Sm75Error::Loader(format!(
                "failed to read DFlash2 config '{}': {e}",
                cfg_path.display()
            ))
        })?;
        Self::from_json_str(&text)
    }

    pub fn from_json_str(json_str: &str) -> Result<Self> {
        let root: serde_json::Value = serde_json::from_str(json_str).map_err(|e| {
            Sm75Error::Loader(format!("invalid DFlash2 config.json: {e}"))
        })?;
        let mut cfg = Self::default();
        let dflash = root
            .get("dflash_config")
            .or_else(|| root.get("eagle_config"));
        let rope_params = root
            .get("rope_parameters")
            .or_else(|| root.get("rope_scaling"));

        if let Some(v) = root.get("hidden_size").and_then(|v| v.as_u64()) {
            cfg.hidden_size = v as usize;
            cfg.target_hidden_size = v as usize;
        }
        if let Some(v) = root.get("target_hidden_size").and_then(|v| v.as_u64()) {
            cfg.target_hidden_size = v as usize;
        }
        if let Some(v) = root.get("intermediate_size").and_then(|v| v.as_u64()) {
            cfg.intermediate_size = v as usize;
        }
        if let Some(v) = root.get("num_hidden_layers").and_then(|v| v.as_u64()) {
            cfg.num_hidden_layers = v as usize;
        }
        if let Some(v) = root.get("num_attention_heads").and_then(|v| v.as_u64()) {
            cfg.num_attention_heads = v as usize;
        }
        if let Some(v) = root.get("num_key_value_heads").and_then(|v| v.as_u64()) {
            cfg.num_key_value_heads = v as usize;
        }
        if let Some(v) = root.get("head_dim").and_then(|v| v.as_u64()) {
            cfg.head_dim = v as usize;
        } else if cfg.num_attention_heads > 0 {
            cfg.head_dim = cfg.hidden_size / cfg.num_attention_heads;
        }
        if let Some(v) = root.get("sliding_window").and_then(|v| v.as_u64()) {
            cfg.sliding_window = v as usize;
        }
        if let Some(v) = root.get("use_sliding_window").and_then(|v| v.as_bool()) {
            cfg.use_sliding_window = v;
        }
        if let Some(v) = root.get("max_window_layers").and_then(|v| v.as_u64()) {
            cfg.max_window_layers = Some(v as usize);
        }
        if let Some(arr) = root.get("layer_types").and_then(|v| v.as_array()) {
            cfg.layer_types = arr
                .iter()
                .filter_map(|x| x.as_str().map(ToOwned::to_owned))
                .collect();
        }
        // Matches `qwen3_dflash.py:88-92` (`_dflash_layer_causal`): explicit top-level
        // `config.is_causal` is respected first, then `dflash_config.causal` /
        // `dflash_config.is_causal`, falling back to `false` when unspecified.
        if let Some(v) = root.get("is_causal").and_then(|v| v.as_bool()) {
            cfg.is_causal = v;
        } else if let Some(v) = dflash
            .and_then(|dc| dc.get("causal").or_else(|| dc.get("is_causal")))
            .and_then(|v| v.as_bool())
        {
            cfg.is_causal = v;
        }
        if let Some(v) = root
            .get("is_neox_style")
            .and_then(|v| v.as_bool())
            .or_else(|| {
                dflash
                    .and_then(|dc| dc.get("is_neox_style"))
                    .and_then(|v| v.as_bool())
            })
        {
            cfg.is_neox_style = v;
        }
        if let Some(v) = dflash
            .and_then(|dc| {
                dc.get("attention_value_scale")
                    .or_else(|| dc.get("v_scale"))
            })
            .or_else(|| {
                root.get("attention_value_scale")
                    .or_else(|| root.get("v_scale"))
            })
            .and_then(|v| v.as_f64())
        {
            cfg.attention_value_scale = v as f32;
        }
        if let Some(dtype_str) = root
            .get("torch_dtype")
            .or_else(|| root.get("dtype"))
            .and_then(|v| v.as_str())
        {
            let lower = dtype_str.trim().to_ascii_lowercase();
            cfg.is_bf16_checkpoint =
                matches!(lower.as_str(), "bf16" | "bfloat16" | "torch.bfloat16");
        }
        if let Some(v) = root.get("rms_norm_eps").and_then(|v| v.as_f64()) {
            cfg.rms_norm_eps = v as f32;
        }
        if let Some(v) = root
            .get("rope_theta")
            .and_then(|v| v.as_f64())
            .or_else(|| rope_params.and_then(|r| r.get("rope_theta")).and_then(|v| v.as_f64()))
        {
            cfg.rope_theta = v as f32;
        }
        if let Some(v) = root
            .get("partial_rotary_factor")
            .and_then(|v| v.as_f64())
            .or_else(|| {
                rope_params
                    .and_then(|r| r.get("partial_rotary_factor"))
                    .and_then(|v| v.as_f64())
            })
        {
            cfg.partial_rotary_factor = v as f32;
        }
        if let Some(v) = root.get("vocab_size").and_then(|v| v.as_u64()) {
            cfg.vocab_size = v as usize;
        }
        if let Some(v) = root.get("max_position_embeddings").and_then(|v| v.as_u64()) {
            cfg.max_position_embeddings = v as usize;
        }
        if let Some(v) = root.get("num_target_layers").and_then(|v| v.as_u64()) {
            cfg.num_target_layers = Some(v as usize);
        }
        if let Some(v) = root.get("bos_token_id").and_then(|v| v.as_u64()) {
            cfg.bos_token_id = Some(v as u32);
        }
        if let Some(v) = root.get("eos_token_id") {
            if let Some(id) = v.as_u64() {
                cfg.eos_token_ids = vec![id as u32];
            } else if let Some(arr) = v.as_array() {
                cfg.eos_token_ids = arr
                    .iter()
                    .filter_map(|x| x.as_u64().map(|n| n as u32))
                    .collect();
            }
        }
        if let Some(v) = root.get("pad_token_id").and_then(|v| v.as_u64()) {
            cfg.pad_token_id = Some(v as u32);
        }
        if let Some(qc) = root.get("quantization_config").and_then(|v| v.as_object()) {
            let quant_method = qc
                .get("quant_method")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string();
            let quant_algo = qc
                .get("quant_algo")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string();
            let group_size = qc
                .get("group_size")
                .and_then(|v| v.as_u64())
                .unwrap_or(16) as usize;
            let kv_cache_quant_algo = qc
                .get("kv_cache_quant_algo")
                .and_then(|v| v.as_str())
                .map(ToOwned::to_owned);
            let exclude_modules = qc
                .get("exclude_modules")
                .and_then(|v| v.as_array())
                .map(|arr| {
                    arr.iter()
                        .filter_map(|x| x.as_str().map(ToOwned::to_owned))
                        .collect()
                })
                .unwrap_or_default();
            if !quant_method.is_empty() || !quant_algo.is_empty() {
                cfg.quantization = Some(DFlash2QuantConfig {
                    quant_method,
                    quant_algo,
                    group_size,
                    kv_cache_quant_algo,
                    exclude_modules,
                });
            }
        }
        if let Some(arr) = root.get("target_layer_ids").and_then(|v| v.as_array()) {
            let ids: Vec<usize> = arr
                .iter()
                .filter_map(|x| x.as_u64().map(|n| n as usize))
                .collect();
            if !ids.is_empty() {
                cfg.target_layer_ids = ids;
            }
        }

        if let Some(dc) = dflash {
            if let Some(v) = dc.get("block_size").and_then(|v| v.as_u64()) {
                cfg.block_size = v as usize;
            }
            if let Some(v) = dc.get("mask_token_id").and_then(|v| v.as_u64()) {
                cfg.mask_token_id = v as u32;
            }
            if let Some(arr) = dc
                .get("target_layer_ids")
                .or_else(|| dc.get("layer_ids"))
                .and_then(|v| v.as_array())
            {
                let ids: Vec<usize> = arr
                    .iter()
                    .filter_map(|x| x.as_u64().map(|n| n as usize))
                    .collect();
                if !ids.is_empty() {
                    cfg.target_layer_ids = ids;
                }
            }
            if let Some(v) = dc.get("conv_kernel_size").and_then(|v| v.as_u64()) {
                cfg.conv_kernel_size = v as usize;
            }
            if let Some(v) = dc.get("conv_group_size").and_then(|v| v.as_u64()) {
                cfg.conv_group_size = v as usize;
            }
            if let Some(v) = dc.get("selector_rank").and_then(|v| v.as_u64()) {
                cfg.selector_rank = v as usize;
            }
            if let Some(v) = dc.get("selector_top_k").and_then(|v| v.as_u64()) {
                cfg.selector_top_k = v as usize;
            }
            if let Some(v) = dc.get("output_multiplier").and_then(|v| v.as_f64()) {
                cfg.output_multiplier = v as f32;
            }
            if let Some(v) = dc.get("input_embedding_scale").and_then(|v| v.as_f64()) {
                cfg.input_embedding_scale = v as f32;
            }
            if let Some(v) = dc.get("swa_window_size").and_then(|v| v.as_u64()) {
                cfg.sliding_window = v as usize;
            }
            if let Some(v) = dc.get("final_logit_softcapping").and_then(|v| v.as_f64()) {
                if v > 0.0 {
                    cfg.final_logit_softcapping = Some(v as f32);
                }
            }
        }
        Ok(cfg)
    }
}

/* ========================================================================= */
/* Contract C-006: Muse Adaptive Draft Controller & Exact Rollback Contracts */
/* ========================================================================= */

/// Parse `SM75_DFLASH_ADAPTIVE` (`"0"|"false"|"off"|"no"` -> fixed upper bound; default `true`).
#[inline]
pub fn parse_dflash_adaptive_env_value(raw: Option<&str>) -> bool {
    match raw.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
        Some("0" | "false" | "off" | "no") => false,
        _ => true,
    }
}

/// Read `SM75_DFLASH_ADAPTIVE` from environment (defaults to `true` = adaptive enabled).
#[inline]
pub fn env_dflash_adaptive() -> bool {
    parse_dflash_adaptive_env_value(std::env::var("SM75_DFLASH_ADAPTIVE").ok().as_deref())
}

/// Cached `SM75_DFLASH2_VITERBI` selector path mode (`1` when `"1"`, else `0`).
#[inline(always)]
fn env_dflash2_viterbi_path_mode() -> i32 {
    static CACHED: std::sync::OnceLock<i32> = std::sync::OnceLock::new();
    *CACHED.get_or_init(|| {
        if std::env::var("SM75_DFLASH2_VITERBI").as_deref() == Ok("1") {
            1
        } else {
            0
        }
    })
}

/// Default EMA decay for per-sequence adaptive draft width (`alpha_ema = 0.85 * ema + 0.15 * rate`).
pub const DFLASH2_ADAPTIVE_EMA_DECAY: f32 = 0.85;
/// Initial acceptance-rate EMA prior (`0.65 -> max_k`).
pub const DFLASH2_ADAPTIVE_EMA_INIT: f32 = 0.65;
/// Mild hysteresis half-band around tier thresholds (`0.45 / 0.30 / 0.18`) to prevent oscillation.
pub const DFLASH2_ADAPTIVE_HYSTERESIS: f32 = 0.025;

/// Resolve the 4 ordered legal adaptive draft-width tiers `[w_low, w_mid_low, w_mid_high, w_max]`
/// clamped to `1..=max_draft_k` (for Qwen4 `max_draft_k = 7`: `[2, 3, 5, 7]`).
#[inline]
pub fn adaptive_draft_width_tiers(max_draft_k: usize) -> [usize; 4] {
    let cap = max_draft_k.max(1);
    [2usize.min(cap).max(1), 3usize.min(cap), 5usize.min(cap), cap]
}

/// Map an acceptance rate `alpha` directly to a legal adaptive draft width in `[2, 3, 5, max_k]`.
#[inline]
pub fn adaptive_width_for_alpha(alpha: f32, max_draft_k: usize) -> usize {
    let [w0, w1, w2, w3] = adaptive_draft_width_tiers(max_draft_k);
    if alpha >= 0.45 {
        w3
    } else if alpha >= 0.30 {
        w2
    } else if alpha >= 0.18 {
        w1
    } else {
        w0
    }
}

/// Apply mild hysteresis (`±DFLASH2_ADAPTIVE_HYSTERESIS`) around `{0.45, 0.30, 0.18}` given
/// `current_width`, preventing rapid width oscillation near tier boundaries.
#[inline]
pub fn adaptive_width_with_hysteresis(
    alpha: f32,
    current_width: usize,
    max_draft_k: usize,
) -> usize {
    let [w0, w1, w2, w3] = adaptive_draft_width_tiers(max_draft_k);
    let h = DFLASH2_ADAPTIVE_HYSTERESIS;
    let cur_tier: usize = if current_width >= w3 {
        3
    } else if current_width >= w2 {
        2
    } else if current_width >= w1 {
        1
    } else {
        0
    };
    let mut tier = cur_tier;
    while tier > 0 {
        let down_thresh = match tier {
            3 => 0.45 - h,
            2 => 0.30 - h,
            1 => 0.18 - h,
            _ => unreachable!(),
        };
        if alpha < down_thresh {
            tier -= 1;
        } else {
            break;
        }
    }
    if tier == cur_tier {
        while tier < 3 {
            let up_thresh = match tier {
                0 => 0.18 + h,
                1 => 0.30 + h,
                2 => 0.45 + h,
                _ => unreachable!(),
            };
            if alpha >= up_thresh {
                tier += 1;
            } else {
                break;
            }
        }
    }
    [w0, w1, w2, w3][tier]
}

/// Per-sequence acceptance-rate EMA and active hysteretic draft width tracked per slot.
#[derive(Debug, Clone, Copy)]
pub struct AdaptiveDraftSlotState {
    pub seq_id: Option<u64>,
    pub alpha_ema: f32,
    pub current_width: usize,
    pub observations: u64,
}

impl AdaptiveDraftSlotState {
    #[inline]
    pub fn fresh(max_draft_k: usize) -> Self {
        Self {
            seq_id: None,
            alpha_ema: DFLASH2_ADAPTIVE_EMA_INIT,
            current_width: max_draft_k.max(1),
            observations: 0,
        }
    }

    #[inline]
    pub fn reset(&mut self, max_draft_k: usize) {
        *self = Self::fresh(max_draft_k);
    }

    #[inline]
    pub fn observe(
        &mut self,
        seq_id: u64,
        proposed: usize,
        accepted: usize,
        max_draft_k: usize,
    ) {
        if self.seq_id != Some(seq_id) {
            self.reset(max_draft_k);
            self.seq_id = Some(seq_id);
        }
        if proposed == 0 {
            return;
        }
        let step_rate = (accepted.min(proposed) as f32) / (proposed as f32);
        self.alpha_ema = (DFLASH2_ADAPTIVE_EMA_DECAY * self.alpha_ema
            + (1.0 - DFLASH2_ADAPTIVE_EMA_DECAY) * step_rate)
            .clamp(0.0, 1.0);
        self.observations = self.observations.saturating_add(1);
        self.current_width =
            adaptive_width_with_hysteresis(self.alpha_ema, self.current_width, max_draft_k);
    }

    #[inline]
    pub fn width_for(&self, seq_id: u64, max_draft_k: usize) -> usize {
        if self.seq_id == Some(seq_id) {
            self.current_width.clamp(1, max_draft_k.max(1))
        } else {
            max_draft_k.max(1)
        }
    }

    #[inline]
    pub fn ema_for(&self, seq_id: u64) -> f32 {
        if self.seq_id == Some(seq_id) {
            self.alpha_ema
        } else {
            DFLASH2_ADAPTIVE_EMA_INIT
        }
    }
}

/// Optional per-sequence sampling context for temperature-matched lossless speculative drafting.
#[derive(Clone, Copy)]
pub struct DFlash2SamplingBatch<'a> {
    pub seq_ids: &'a [u64],
    pub sampling: &'a [&'a SamplingParams],
    pub step_id: u64,
}

#[derive(Debug, Clone)]
struct CachedDFlash2DraftDist {
    seq_id: u64,
    draft_tokens: Vec<u32>,
    step_dists: Vec<Vec<(u32, f32)>>,
}

/// Compute exact normalized temperature-scaled discrete probability distribution over `(token_id, logit)`
/// candidates, applying `temperature`, `top_k`, `min_p`, and `top_p` (with exact tie preservation),
/// matching `crate::common::sampling::sample_from_candidates` bit-for-bit.
pub fn compute_temperature_dist(
    candidates: &[(u32, f32)],
    sampling: &SamplingParams,
) -> Vec<(u32, f32)> {
    if candidates.is_empty() {
        return Vec::new();
    }
    let mut sorted: Vec<(u32, f32)> = candidates
        .iter()
        .map(|&(id, v)| (id, if v.is_nan() { f32::NEG_INFINITY } else { v }))
        .collect();
    sorted.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    if sampling.temperature <= 1e-5 {
        return vec![(sorted[0].0, 1.0f32)];
    }

    if sampling.top_k > 0 && (sampling.top_k as usize) < sorted.len() {
        sorted.truncate(sampling.top_k as usize);
    }

    let inv_t = 1.0f32 / sampling.temperature.max(1e-5);
    let max_logit = sorted[0].1;
    let mut weights: Vec<(u32, f32)> = Vec::with_capacity(sorted.len());
    let mut sum_exp = 0.0f64;
    if max_logit == f32::INFINITY {
        for &(id, logit) in &sorted {
            if logit == f32::INFINITY {
                sum_exp += 1.0f64;
                weights.push((id, 1.0f32));
            }
        }
    } else if max_logit.is_finite() {
        for &(id, logit) in &sorted {
            if !logit.is_finite() {
                continue;
            }
            let w = (((logit - max_logit) * inv_t) as f64).exp();
            if w > 0.0 && w.is_finite() {
                sum_exp += w;
                weights.push((id, w as f32));
            }
        }
    }
    if weights.is_empty() || sum_exp <= 0.0 || !sum_exp.is_finite() {
        return vec![(sorted[0].0, 1.0f32)];
    }

    let mut max_p = 0.0f32;
    for (_, w) in &mut weights {
        *w = ((*w as f64) / sum_exp) as f32;
        if *w > max_p {
            max_p = *w;
        }
    }

    if sampling.min_p > 0.0 {
        let thresh = sampling.min_p * max_p;
        weights.retain(|&(_, p)| p >= thresh);
        if weights.is_empty() {
            return vec![(sorted[0].0, 1.0f32)];
        }
    }

    let top_p = sampling.top_p.clamp(1e-4, 1.0);
    if top_p < 1.0 {
        let mut cum = 0.0f64;
        let mut keep = 0usize;
        for &(_, p) in &weights {
            cum += p as f64;
            keep += 1;
            if cum >= top_p as f64 {
                break;
            }
        }
        let mut keep = keep.max(1);
        while keep < weights.len() && weights[keep].1 == weights[keep - 1].1 {
            keep += 1;
        }
        weights.truncate(keep);
    }

    let renorm: f64 = weights.iter().map(|&(_, p)| p as f64).sum();
    if renorm <= 0.0 || !renorm.is_finite() {
        return vec![(sorted[0].0, 1.0f32)];
    }
    for (_, p) in &mut weights {
        *p = ((*p as f64) / renorm) as f32;
    }
    weights
}

/// Sample one `(token_id, prob)` from a normalized discrete probability distribution using
/// `u in [0.0, 1.0)`. Never selects a zero-probability entry when positive mass exists.
#[inline]
pub fn sample_from_prob_dist(dist: &[(u32, f32)], u: f32) -> Option<(u32, f32)> {
    if dist.is_empty() {
        return None;
    }
    let total: f64 = dist.iter().map(|&(_, p)| p.max(0.0) as f64).sum();
    if total <= 0.0 || !total.is_finite() {
        return Some((dist[0].0, 1.0));
    }
    let target = (u.clamp(0.0, 0.999_999_94) as f64) * total;
    let mut acc = 0.0f64;
    let mut last_pos: Option<(u32, f64)> = None;
    for &(id, p) in dist {
        let pf = p.max(0.0) as f64;
        if pf > 0.0 {
            last_pos = Some((id, pf));
            acc += pf;
            if acc > target {
                return Some((id, (pf / total) as f32));
            }
        }
    }
    if let Some((id, pf)) = last_pos {
        Some((id, (pf / total) as f32))
    } else {
        Some((dist[0].0, 1.0))
    }
}

/// Allowed legal CUDA Graph draft-width buckets (`k` proposed tokens -> `k + 1` verify rows)
/// for a batch size, matching `fastllm_muse_glimmer.cpp::AllowedDrafts`.

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MuseResidualCapturePlan {
    pub target_layer_ids: Vec<usize>,
    pub hidden_size: usize,
    pub fc_in_dim: usize,
    pub verify_width: usize,
}

impl MuseResidualCapturePlan {
    pub fn new(target_layer_ids: Vec<usize>, hidden_size: usize, verify_width: usize) -> Self {
        let fc_in_dim = target_layer_ids.len() * hidden_size;
        Self {
            target_layer_ids,
            hidden_size,
            fc_in_dim,
            verify_width: verify_width.max(1),
        }
    }

    /// Return the tap slot index (`0..target_layer_ids.len()`) if `layer_idx` should be captured.
    #[inline]
    pub fn capture_slot(&self, layer_idx: usize) -> Option<usize> {
        self.target_layer_ids.iter().position(|&id| id == layer_idx)
    }

    /// Total FP16 bytes required for `d_dflash_aux` across `total_rows`.
    #[inline]
    pub fn aux_buffer_bytes(&self, total_rows: usize) -> usize {
        total_rows.saturating_mul(self.fc_in_dim).saturating_mul(2)
    }

    /// Byte offset inside `d_dflash_aux` for `(row, tap_slot)` FP16 slice `[hidden_size]`.
    #[inline]
    pub fn row_byte_offset(&self, row: usize, tap_slot: usize) -> usize {
        (row.saturating_mul(self.fc_in_dim) + tap_slot.saturating_mul(self.hidden_size))
            .saturating_mul(2)
    }
}

/// Exact Global Paged KV rollback coordinates for Muse's 13 Global NoPE layers (`l % 4 == 3`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MuseGlobalPagedRewind {
    pub page_size: u32,
    pub pages_before: u32,
    pub pages_to_keep: u32,
    pub pages_to_release: u32,
    pub new_last_page_len: u32,
    pub committed_len: u32,
}

/// Exact SWA-2048 Ring KV rollback coordinates for Muse's 39 SWA layers (`l % 4 != 3`) and
/// the 5-layer DFlash-2 SWA draft KV ring.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MuseSwaRingRewind {
    pub window_size: u32,
    pub ring_capacity: u32,
    pub new_committed_len: u32,
    pub new_ring_cursor: u32,
    /// `true` when speculative write of `verify_width` tokens could not overwrite any live token
    /// inside `[new_committed_len - window_size + 1 .. new_committed_len]` (guaranteed when
    /// `pre_verify_len + verify_width <= ring_capacity` or `ring_capacity >= window_size + verify_width - 1`).
    pub wrap_safe: bool,
    /// Whole pages eligible for deferred sliding-window eviction after rollback completes.
    pub paged_swa_drop_pages: u32,
}

/// Input specification for computing a single sequence's exact speculative verification rollback.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MuseSeqRollbackSpec {
    pub seq_slot: u32,
    pub pre_verify_len: u32,
    pub verify_width: u32,
    pub accepted_drafts: u32,
    pub remaining_output_budget: Option<u32>,
    pub verify_row_offset: usize,
}

/// Coordinated rollback plan shared by `muse_glimmer.rs` (39 SWA + 13 Global Paged layers),
/// `sm75-engine` (KV page release), and `Qwen4DFlash2GpuDrafter` (5-layer SWA ring commit/rewind).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MuseRollbackPlan {
    pub seq_slot: u32,
    pub verify_width: u32,
    pub keep: u32,
    pub discard: u32,
    pub committed_len: u32,
    pub commit_row_offset: usize,
    pub global_paged: MuseGlobalPagedRewind,
    pub swa_ring: MuseSwaRingRewind,
}

impl MuseRollbackPlan {
    /// Compute exact rollback for `keep <= verify_width` and `discard = verify_width - keep` across
    /// both Global Paged KV (`page_size`, e.g. 16) and SWA-2048 Ring KV (`swa_window = 2048`).
    pub fn compute(
        spec: MuseSeqRollbackSpec,
        page_size: u32,
        swa_window: u32,
        swa_ring_capacity: u32,
    ) -> Result<Self> {
        if spec.verify_width == 0 || page_size == 0 || swa_window == 0 {
            return Err(Sm75Error::InvalidConfig(format!(
                "invalid MuseRollbackPlan args: verify_width={}, page_size={}, swa_window={}",
                spec.verify_width, page_size, swa_window
            )));
        }
        let budget = spec.remaining_output_budget.unwrap_or(spec.verify_width).max(1);
        let max_valid = spec.verify_width.min(budget);
        let keep = (1u32.saturating_add(spec.accepted_drafts)).min(max_valid).max(1);
        let discard = spec.verify_width - keep;
        let len_before = spec.pre_verify_len.saturating_add(spec.verify_width);
        let committed_len = spec.pre_verify_len.saturating_add(keep);

        let pages_before = len_before.div_ceil(page_size);
        let pages_to_keep = committed_len.div_ceil(page_size);
        let pages_to_release = pages_before.saturating_sub(pages_to_keep);
        let new_last_page_len = committed_len - (pages_to_keep - 1) * page_size;

        let ring_cap = swa_ring_capacity.max(swa_window);
        let wrap_safe = len_before <= ring_cap
            || ring_cap >= swa_window.saturating_add(spec.verify_width.saturating_sub(1));
        let paged_swa_drop_pages = committed_len.saturating_sub(swa_window) / page_size;

        Ok(Self {
            seq_slot: spec.seq_slot,
            verify_width: spec.verify_width,
            keep,
            discard,
            committed_len,
            commit_row_offset: spec.verify_row_offset,
            global_paged: MuseGlobalPagedRewind {
                page_size,
                pages_before,
                pages_to_keep,
                pages_to_release,
                new_last_page_len,
                committed_len,
            },
            swa_ring: MuseSwaRingRewind {
                window_size: swa_window,
                ring_capacity: ring_cap,
                new_committed_len: committed_len,
                new_ring_cursor: committed_len % ring_cap,
                wrap_safe,
                paged_swa_drop_pages,
            },
        })
    }
}

/// DFlash2 linear weight supporting Qwen4 FP16/INT8 (`Dense`) AND checkpoint-native ModelOpt
/// `W4A16_NVFP4` (`group_size=16`, Humming SM75 AOT `"muse_glimmer"`).
pub(crate) enum DFlash2LinearWeight {
    Dense(DenseLinearWeight),
    Nvfp4 {
        repacked: DeviceBuffer,
        scale: DeviceBuffer,
        scale2: DeviceBuffer,
        shape_n: usize,
        shape_k: usize,
    },
}

impl DFlash2LinearWeight {
    #[inline]
    pub(crate) fn is_w8a8(&self) -> bool {
        matches!(self, Self::Dense(w) if w.is_w8a8())
    }

    #[allow(dead_code)]
    #[inline]
    pub(crate) fn is_w8a16(&self) -> bool {
        matches!(self, Self::Dense(w) if w.is_w8a16())
    }

    #[allow(dead_code)]
    #[inline]
    pub(crate) fn is_fp16(&self) -> bool {
        matches!(self, Self::Dense(w) if w.is_fp16())
    }

    #[inline]
    pub(crate) fn is_nvfp4(&self) -> bool {
        matches!(self, Self::Nvfp4 { .. })
    }

    #[allow(dead_code)]
    #[inline]
    pub(crate) fn as_int8_flat(&self) -> Option<&Int8FlatWeight> {
        match self {
            Self::Dense(w) => w.as_int8_flat(),
            Self::Nvfp4 { .. } => None,
        }
    }

    #[inline]
    pub(crate) fn vram_bytes(&self) -> usize {
        match self {
            Self::Dense(w) => w.vram_bytes(),
            Self::Nvfp4 {
                repacked,
                scale,
                scale2,
                ..
            } => repacked.len() + scale.len() + scale2.len(),
        }
    }
}

struct DFlash2ConvWeights {
    base_prepare: DeviceBuffer,     // FP16 [taps, hidden_size]
    base_finish: DeviceBuffer,      // FP16 [taps, hidden_size]
    proj_both: DFlash2LinearWeight, // FP16 (Muse excluded) or INT8 Group128 [2 * taps * num_groups, H]
}

impl DFlash2ConvWeights {
    fn vram_bytes(&self) -> u64 {
        (self.base_prepare.len() + self.base_finish.len() + self.proj_both.vram_bytes()) as u64
    }
}

enum DFlash2QkvWeights {
    Split {
        q_proj: DFlash2LinearWeight, // [q_heads_local * head_dim, H]
        k_proj: DFlash2LinearWeight, // [kv_heads_local * head_dim, H]
        v_proj: DFlash2LinearWeight, // [kv_heads_local * head_dim, H]
    },
    /// Wave R1-B.2 fused single-copy INT8 weights (Qwen4 DFlash2-7):
    /// - `qkv_proj [q_dim + 2 * kv_dim, H]` (draft `M=8` W8A16, batched `M>8` Humming `(768, 2048)`);
    /// - `kv_proj [2 * kv_dim, H]` (context `M<=8` W8A16, prefill `M>8` Humming `(256, 2048)` `sk=1`).
    FusedInt8 {
        qkv_proj: DFlash2LinearWeight,
        kv_proj: DFlash2LinearWeight,
    },
    /// Contract C-006 fused single-copy `W4A16_NVFP4` weight for Muse-Glimmer DFlash-2 assistant,
    /// hitting the exact registered Humming AOT `"muse_glimmer"` QKV kernel (`6144/3072/1536/768 x 6656`).
    FusedNvfp4 {
        qkv_proj: DFlash2LinearWeight,
    },
}

impl DFlash2QkvWeights {
    #[inline]
    fn vram_bytes(&self) -> usize {
        match self {
            Self::Split {
                q_proj,
                k_proj,
                v_proj,
            } => q_proj.vram_bytes() + k_proj.vram_bytes() + v_proj.vram_bytes(),
            Self::FusedInt8 { qkv_proj, kv_proj } => qkv_proj.vram_bytes() + kv_proj.vram_bytes(),
            Self::FusedNvfp4 { qkv_proj } => qkv_proj.vram_bytes(),
        }
    }

    #[inline]
    fn any_w8a8(&self) -> bool {
        match self {
            Self::Split {
                q_proj,
                k_proj,
                v_proj,
            } => q_proj.is_w8a8() || k_proj.is_w8a8() || v_proj.is_w8a8(),
            Self::FusedInt8 { qkv_proj, kv_proj } => qkv_proj.is_w8a8() || kv_proj.is_w8a8(),
            Self::FusedNvfp4 { .. } => false,
        }
    }

    #[inline]
    fn all_kv_w8a8(&self) -> bool {
        match self {
            Self::Split { k_proj, v_proj, .. } => k_proj.is_w8a8() && v_proj.is_w8a8(),
            Self::FusedInt8 { kv_proj, .. } => kv_proj.is_w8a8(),
            Self::FusedNvfp4 { .. } => false,
        }
    }

    #[inline]
    fn any_kv_w8a8(&self) -> bool {
        match self {
            Self::Split { k_proj, v_proj, .. } => k_proj.is_w8a8() || v_proj.is_w8a8(),
            Self::FusedInt8 { kv_proj, .. } => kv_proj.is_w8a8(),
            Self::FusedNvfp4 { .. } => false,
        }
    }

    #[inline]
    fn is_nvfp4(&self) -> bool {
        matches!(self, Self::FusedNvfp4 { .. })
    }
}

struct DFlash2LayerWeights {
    input_layernorm: DeviceBuffer,          // FP16 [H]
    post_attention_layernorm: DeviceBuffer, // FP16 [H]
    attn_conv: DFlash2ConvWeights,
    mlp_conv: DFlash2ConvWeights,
    qkv: DFlash2QkvWeights,
    q_norm: DeviceBuffer,                   // FP16 [head_dim]
    k_norm: DeviceBuffer,                   // FP16 [head_dim]
    o_proj: DFlash2LinearWeight,            // [H, q_heads_local * head_dim]
    sink_bias: Option<DeviceBuffer>,        // FP32 [q_heads_local]
    gate_up_proj: DFlash2LinearWeight,      // [2 * inter_local, H]
    down_proj: DFlash2LinearWeight,         // [H, inter_local]
    down_proj_l2_bound: f32,                // max_row ||down_proj_local[row,:]||_2
}

impl DFlash2LayerWeights {
    fn vram_bytes(&self) -> u64 {
        let sink = self.sink_bias.as_ref().map_or(0, |b| b.len());
        (self.input_layernorm.len()
            + self.post_attention_layernorm.len()
            + self.qkv.vram_bytes()
            + self.q_norm.len()
            + self.k_norm.len()
            + self.o_proj.vram_bytes()
            + sink
            + self.gate_up_proj.vram_bytes()
            + self.down_proj.vram_bytes()) as u64
            + self.attn_conv.vram_bytes()
            + self.mlp_conv.vram_bytes()
    }
}

struct DFlash2CandidateSelectorWeights {
    /// Hard-locked FP16 (Wave R1-B.2 Upgrade 5, aligning with `qwen3_dflash2.py:552` — NEVER quantize!).
    hidden_projection: DeviceBuffer,    // FP16 [rank_local, H]
    predecessor_codebook: DeviceBuffer, // FP16 [codebook_vocab, rank_local]
    successor_codebook: DeviceBuffer,   // FP16 [codebook_vocab, rank_local]
    rank_local: usize,
    codebook_vocab: usize,
}

impl DFlash2CandidateSelectorWeights {
    fn vram_bytes(&self) -> u64 {
        (self.hidden_projection.len()
            + self.predecessor_codebook.len()
            + self.successor_codebook.len()) as u64
    }
}

struct DFlash2KvRingLayer {
    k_ring: DeviceBuffer, // FP16 [max_seq_slots * window_size, kv_heads_local, head_dim]
    v_ring: DeviceBuffer, // FP16 [max_seq_slots * window_size, kv_heads_local, head_dim]
}

impl DFlash2KvRingLayer {
    fn vram_bytes(&self) -> u64 {
        (self.k_ring.len() + self.v_ring.len()) as u64
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct CtxKvItem {
    src_row: usize,
    seq_slot: u32,
    pos: u32,
}

/// Build the minimal set of SWA-ring context KV items for a prefill chunk while keeping
/// `ctx_lens` and modulo ring slot assignments (`pos % sliding_window`) 100% identical to
/// `dflash2_swa_attn_d128_kernel` / `dflash2_swa_splitk_d128_kernel`.
///
/// When `cnt > sliding_window` (e.g. 16K-128K prompts against SWA-2048), any earlier token
/// `j < cnt - sliding_window` would be immediately overwritten in the modulo ring before attention
/// can ever read it, so only the trailing `sliding_window` tokens are projected.
fn build_prefill_context_kv_items(
    seq_slots: &[u32],
    seq_start_positions: &[u32],
    seq_token_counts: &[u32],
    max_seq_slots: usize,
    sliding_window: usize,
    ctx_lens: &mut [u32],
) -> Vec<CtxKvItem> {
    let n = seq_slots
        .len()
        .min(seq_start_positions.len())
        .min(seq_token_counts.len());
    if n == 0 || max_seq_slots == 0 {
        return Vec::new();
    }
    let window = sliding_window as u32;
    let projected_total: usize = seq_token_counts[..n]
        .iter()
        .map(|&c| {
            if window > 0 && c > window {
                window as usize
            } else {
                c as usize
            }
        })
        .sum();
    let mut items = Vec::with_capacity(projected_total);
    let mut cursor = 0usize;
    for s in 0..n {
        let slot = (seq_slots[s] as usize) % max_seq_slots;
        let start_pos = seq_start_positions[s];
        let cnt = seq_token_counts[s];
        if start_pos == 0 {
            ctx_lens[slot] = 0;
        }
        let skip = if window > 0 && cnt > window {
            cnt - window
        } else {
            0
        };
        for j in skip..cnt {
            items.push(CtxKvItem {
                src_row: cursor + j as usize,
                seq_slot: slot as u32,
                pos: start_pos + j,
            });
        }
        cursor += cnt as usize;
        ctx_lens[slot] = start_pos + cnt;
    }
    items
}

/// Persistent page-locked host staging buffers eliminating all pageable H2D/D2H transfers.
struct DFlash2PinnedStaging {
    runtime: Arc<CudaRuntime>,
    ctx_meta: PinnedBuffer,    // packed I32 [pos..., ring_slots...]
    draft_meta: PinnedBuffer,  // packed I32 [ids..., pos..., seq_slots..., ctx_lens...]
    topk_packed: PinnedBuffer, // packed [ids: I32[align4(m_mask*eff_top_k)], vals: F32[m_mask*eff_top_k]]
    edge_in: PinnedBuffer,     // packed I32 [anchor_ids..., cand_ids...]
    edge_out: PinnedBuffer,    // F32 [B * (1 + (K - 1) * top_k) * top_k]
}

impl DFlash2PinnedStaging {
    fn new(
        runtime: &Arc<CudaRuntime>,
        max_seq_slots: usize,
        block_size: usize,
        num_spec_tokens: usize,
        top_k: usize,
    ) -> Result<Self> {
        let slots = max_seq_slots.max(4);
        let k_steps = num_spec_tokens.max(1);
        let tk = top_k.max(1);
        let ctx_bytes = (4096 * 2 * 4).max(DFLASH2_CTX_CHUNK_TOKENS * 2 * 4);
        let draft_bytes = ((slots * block_size * 2 + slots * 2 + 16) * 4).max(1024);
        let topk_elems = slots * k_steps * tk;
        let topk_packed_bytes = ((align4(topk_elems) + topk_elems) * 4).max(2048);
        let edge_in_bytes = ((slots + 4 + topk_elems) * 4).max(1024);
        let rows_per_seq = 1 + k_steps.saturating_sub(1) * tk;
        let edge_out_bytes = (slots * rows_per_seq * tk * 4).max(8192);
        Ok(Self {
            runtime: Arc::clone(runtime),
            ctx_meta: PinnedBuffer::new(Arc::clone(runtime), ctx_bytes)?,
            draft_meta: PinnedBuffer::new(Arc::clone(runtime), draft_bytes)?,
            topk_packed: PinnedBuffer::new(Arc::clone(runtime), topk_packed_bytes)?,
            edge_in: PinnedBuffer::new(Arc::clone(runtime), edge_in_bytes)?,
            edge_out: PinnedBuffer::new(Arc::clone(runtime), edge_out_bytes)?,
        })
    }
}

#[inline]
fn ensure_pinned_bytes(
    runtime: &Arc<CudaRuntime>,
    buf: &mut PinnedBuffer,
    min_bytes: usize,
) -> Result<()> {
    if buf.len() < min_bytes {
        let new_len = min_bytes.next_power_of_two().max(256);
        *buf = PinnedBuffer::new(Arc::clone(runtime), new_len)?;
    }
    Ok(())
}

/// RAII Drop guard ensuring any in-flight async H2D/D2H DMA referencing `DFlash2PinnedStaging`
/// is synchronized on early `Err` / panic before pinned buffers can be reallocated or dropped.
/// Zero overhead on the happy path (disarmed right after explicit `stream.synchronize()`).
struct StreamSyncOnDrop<'a> {
    stream: &'a CudaStream,
    armed: bool,
}

impl<'a> StreamSyncOnDrop<'a> {
    #[inline]
    fn new(stream: &'a CudaStream) -> Self {
        Self {
            stream,
            armed: false,
        }
    }

    #[inline]
    fn arm(&mut self) {
        self.armed = true;
    }

    #[inline]
    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for StreamSyncOnDrop<'_> {
    fn drop(&mut self) {
        if self.armed {
            let _ = self.stream.synchronize();
        }
    }
}

/// Fast FP16 NT linear dispatch:
/// - `M in 2..=8`: SM75 Transposed TC GEMM (`sm75_transposed_tc_gemm_fp16_m2_8`) when available;
/// - `M == 1` (or fallback `M <= 2`, `k % 8 == 0`): `sm75_fp16_gemv_nt`;
/// - Otherwise (`M > 8` / fallback): SM75 cuBLAS Tensor Core `gemm_f16_row_major_nt`.
#[inline]
#[allow(clippy::too_many_arguments)]
unsafe fn gemm_f16_nt(
    refs: &SpecRuntimeRefs<'_>,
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
    if (2..=8).contains(&m) && refs.aot.has_transposed_tc_gemm() {
        match refs.aot.transposed_tc_gemm_fp16_m2_8(
            a,
            b,
            c,
            m as i32,
            n as i32,
            k as i32,
            refs.stream.raw(),
        ) {
            Ok(()) => return Ok(()),
            Err(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                ..
            }) => {}
            Err(e) => return Err(e),
        }
    }
    if m <= DFLASH2_GEMV_MAX_M && (k % 8) == 0 {
        match refs
            .aot
            .fp16_gemv_nt(a, b, c, m as i32, n as i32, k as i32, refs.stream.raw())
        {
            Ok(()) => return Ok(()),
            Err(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                ..
            }) => {}
            Err(e) => return Err(e),
        }
    }
    refs.cublas
        .gemm_f16_row_major_nt(m as i32, n as i32, k as i32, 1.0, a, b, 0.0, c)
}

/// Dispatch a Humming SM75 AOT `W4A16_NVFP4` (`1x16`) dense projection (`"muse_glimmer"`).
/// Uses runtime `num_sms`-aware `muse_humming_nvfp4_launch_policy` so Muse DFlash-2 assistant
/// projections (`N = 1536/3072`) saturate all active SMs on the target GPU via Stream-K at `m <= 16`.
#[inline]
#[allow(clippy::too_many_arguments)]
unsafe fn dflash2_dispatch_nvfp4_humming(
    refs: &SpecRuntimeRefs<'_>,
    num_sms: u32,
    locks: *mut i32,
    m: usize,
    n: usize,
    k: usize,
    a_fp16: *const c_void,
    repacked_ptr: *const c_void,
    scale_ptr: *const c_void,
    scale2_ptr: *const c_void,
    c_fp16: *mut c_void,
) -> Result<()> {
    if m == 0 || n == 0 || k == 0 {
        return Ok(());
    }
    let (use_sk, bm) = muse_humming_nvfp4_launch_policy(m, n, num_sms, !locks.is_null(), false);
    let mut args = Sm75HummingGemmArgs {
        a: a_fp16,
        b: repacked_ptr,
        c: c_fp16,
        bs: scale_ptr,
        bs2: scale2_ptr,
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
    match refs.aot.humming_gemm_bm(&args, bm, refs.stream.raw()) {
        Ok(()) => Ok(()),
        Err(Sm75Error::AotKernel {
            status: SM75_ERR_UNSUPPORTED,
            ..
        }) if bm != 16 || args.use_stream_k != 0 => {
            args.use_stream_k = 0;
            args.locks = std::ptr::null_mut();
            refs.aot.humming_gemm_bm(&args, 16, refs.stream.raw())
        }
        Err(err) => Err(err),
    }
}

/// Dispatch a `DFlash2LinearWeight` using Humming NVFP4 (`"muse_glimmer"`), SM75 Transposed TC
/// INT8 IMMA on `M in 2..=8` when pre-quantized `(a_int8, a_scale)` are supplied, zero-act-quant
/// `W8A16` on `M == 1 && !decode_w8a8`, pre-quantized `(a_int8, a_scale)` (with Humming `m8n8k16`
/// + Stream-K on `M > 8`) when W8A8, `int8_gemv_w8a16_group128` when W8A16, or FP16 `gemm_f16_nt`.
#[inline]
#[allow(clippy::too_many_arguments)]
unsafe fn dflash2_linear_prequant(
    refs: &SpecRuntimeRefs<'_>,
    num_sms: u32,
    decode_w8a8: bool,
    locks: *mut i32,
    m: usize,
    n: usize,
    k: usize,
    a_fp16: *const c_void,
    a_int8: *const i8,
    a_scale: *const f32,
    w: &DFlash2LinearWeight,
    c_fp16: *mut c_void,
) -> Result<()> {
    if m == 0 || n == 0 || k == 0 {
        return Ok(());
    }
    match w {
        DFlash2LinearWeight::Nvfp4 {
            repacked,
            scale,
            scale2,
            shape_n,
            shape_k,
        } => {
            debug_assert_eq!(*shape_n, n);
            debug_assert_eq!(*shape_k, k);
            dflash2_dispatch_nvfp4_humming(
                refs,
                num_sms,
                locks,
                m,
                n,
                k,
                a_fp16,
                repacked.as_ptr(),
                scale.as_ptr(),
                scale2.as_ptr(),
                c_fp16,
            )
        }
        DFlash2LinearWeight::Dense(DenseLinearWeight::Fp16(buf)) => {
            gemm_f16_nt(refs, m, n, k, a_fp16, buf.as_ptr(), c_fp16)
        }
        DFlash2LinearWeight::Dense(DenseLinearWeight::Int8W8A8(flat)) => {
            let use_tc_i8 = !a_int8.is_null()
                && !a_scale.is_null()
                && can_use_transposed_tc_int8_m2_8_for_mode(
                    refs.aot,
                    m,
                    n,
                    k,
                    flat.bs_is_humming_layout,
                    decode_w8a8,
                );
            if m <= 8 && !decode_w8a8 && !use_tc_i8 {
                refs.aot.int8_gemv_w8a16_group128(
                    a_fp16,
                    flat.qweight_flat.as_ptr() as *const i8,
                    flat.w_scale.as_ptr() as *const f32,
                    c_fp16,
                    m as i32,
                    n as i32,
                    k as i32,
                    i32::from(flat.bs_is_humming_layout),
                    refs.stream.raw(),
                )
            } else {
                dispatch_w8a8_int8_weight(
                    refs.aot,
                    refs.stream,
                    num_sms,
                    locks,
                    m,
                    n,
                    k,
                    a_int8,
                    a_scale,
                    flat,
                    c_fp16,
                )
            }
        }
        DFlash2LinearWeight::Dense(DenseLinearWeight::Int8W8A16(flat)) => {
            refs.aot.int8_gemv_w8a16_group128(
                a_fp16,
                flat.qweight_flat.as_ptr() as *const i8,
                flat.w_scale.as_ptr() as *const f32,
                c_fp16,
                m as i32,
                n as i32,
                k as i32,
                i32::from(flat.bs_is_humming_layout),
                refs.stream.raw(),
            )
        }
    }
}

/// Dispatch a `DFlash2LinearWeight` from FP16 activations `a_fp16`:
/// - `Nvfp4`: Humming SM75 AOT `W4A16_NVFP4` (`"muse_glimmer"`).
/// - `Int8W8A8`: `M in 2..=8` with `has_transposed_tc_gemm()` -> quantize + SM75 Transposed TC IMMA;
///   `M == 1 && !decode_w8a8` -> zero-act-quant `int8_gemv_w8a16_group128`;
///   `M > 8 || decode_w8a8` -> quantize into `(d_act_q, d_act_s)` + Humming `m8n8k16` (`sk=1` for skinny-N) / `__dp4a`.
/// - `Int8W8A16`: zero-act-quant `int8_gemv_w8a16_group128` for all `M`.
/// - `Fp16`: `gemm_f16_nt`.
#[inline]
#[allow(clippy::too_many_arguments)]
unsafe fn dflash2_linear_auto(
    refs: &SpecRuntimeRefs<'_>,
    num_sms: u32,
    decode_w8a8: bool,
    locks: *mut i32,
    m: usize,
    n: usize,
    k: usize,
    a_fp16: *const c_void,
    d_act_q: *mut i8,
    d_act_s: *mut f32,
    w: &DFlash2LinearWeight,
    c_fp16: *mut c_void,
) -> Result<()> {
    if m == 0 || n == 0 || k == 0 {
        return Ok(());
    }
    match w {
        DFlash2LinearWeight::Nvfp4 {
            repacked,
            scale,
            scale2,
            shape_n,
            shape_k,
        } => {
            debug_assert_eq!(*shape_n, n);
            debug_assert_eq!(*shape_k, k);
            dflash2_dispatch_nvfp4_humming(
                refs,
                num_sms,
                locks,
                m,
                n,
                k,
                a_fp16,
                repacked.as_ptr(),
                scale.as_ptr(),
                scale2.as_ptr(),
                c_fp16,
            )
        }
        DFlash2LinearWeight::Dense(DenseLinearWeight::Fp16(buf)) => {
            gemm_f16_nt(refs, m, n, k, a_fp16, buf.as_ptr(), c_fp16)
        }
        DFlash2LinearWeight::Dense(DenseLinearWeight::Int8W8A8(flat)) => {
            let use_tc_i8 = !d_act_q.is_null()
                && !d_act_s.is_null()
                && can_use_transposed_tc_int8_m2_8_for_mode(
                    refs.aot,
                    m,
                    n,
                    k,
                    flat.bs_is_humming_layout,
                    decode_w8a8,
                );
            if m <= 8 && !decode_w8a8 && !use_tc_i8 {
                refs.aot.int8_gemv_w8a16_group128(
                    a_fp16,
                    flat.qweight_flat.as_ptr() as *const i8,
                    flat.w_scale.as_ptr() as *const f32,
                    c_fp16,
                    m as i32,
                    n as i32,
                    k as i32,
                    i32::from(flat.bs_is_humming_layout),
                    refs.stream.raw(),
                )
            } else {
                refs.aot.quantize_dynamic_group128_fp16_to_int8(
                    a_fp16,
                    d_act_q,
                    d_act_s,
                    m as i32,
                    k as i32,
                    refs.stream.raw(),
                )?;
                dispatch_w8a8_int8_weight(
                    refs.aot,
                    refs.stream,
                    num_sms,
                    locks,
                    m,
                    n,
                    k,
                    d_act_q as *const i8,
                    d_act_s as *const f32,
                    flat,
                    c_fp16,
                )
            }
        }
        DFlash2LinearWeight::Dense(DenseLinearWeight::Int8W8A16(flat)) => {
            refs.aot.int8_gemv_w8a16_group128(
                a_fp16,
                flat.qweight_flat.as_ptr() as *const i8,
                flat.w_scale.as_ptr() as *const f32,
                c_fp16,
                m as i32,
                n as i32,
                k as i32,
                i32::from(flat.bs_is_humming_layout),
                refs.stream.raw(),
            )
        }
    }
}

/// Direct UVA P2P FP16 AllReduce using the 1-launch fast path (`elems <= 32768` single-CTA or
/// `H == 2048 && num_tokens <= 64` per-token independent CTAs up to `131_072` elems, covering
/// Qwen4 `C=4, K=7 -> t_draft=32, elems=65_536`), falling back to 16B vectorized FP32-accum
/// `sm75_dflash_sum_peer_fp16` (via `spec_allgather_and_sum_peer_fp16` /
/// `p2p_allreduce_fp16_with_peer_scratch`) and multi-CTA P2P/NCCL for larger batches (`Muse B=1..4`).
#[allow(clippy::too_many_arguments)]
unsafe fn dflash2_p2p_allreduce_fp16(
    refs: &SpecRuntimeRefs<'_>,
    in_ptr: *const c_void,
    out_ptr: *mut c_void,
    peer_gather_buf: *mut c_void,
    peer_gather_cap_elems: usize,
    num_tokens: usize,
    hidden_size: usize,
) -> Result<()> {
    let elems = num_tokens * hidden_size;
    if refs.world_size > 1
        && dflash2_p2p_fast_ar_eligible(num_tokens, hidden_size)
        && ((in_ptr as usize) & 15) == 0
        && ((out_ptr as usize) & 15) == 0
    {
        if let Some(p2p) = refs.p2p_buffers {
            if p2p.peers_initialized && elems <= p2p.max_elems {
                let args = p2p.build_args(
                    in_ptr,
                    std::ptr::null_mut(),
                    std::ptr::null(),
                    out_ptr,
                    num_tokens as i64,
                    hidden_size as i32,
                    1e-6,
                );
                match refs.aot.p2p_allreduce_hc_combine_norm_fp16(
                    &args,
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    0,
                    refs.stream.raw(),
                ) {
                    Ok(()) => return Ok(()),
                    Err(Sm75Error::AotKernel {
                        status: SM75_ERR_UNSUPPORTED,
                        ..
                    }) => {
                        if spec_allgather_and_sum_peer_fp16(
                            refs,
                            in_ptr,
                            out_ptr,
                            peer_gather_buf,
                            peer_gather_cap_elems,
                            elems,
                        )? {
                            return Ok(());
                        }
                    }
                    Err(e) => return Err(e),
                }
            }
        }
    }
    p2p_allreduce_fp16_with_peer_scratch(
        refs,
        in_ptr,
        out_ptr,
        peer_gather_buf,
        peer_gather_cap_elems,
        num_tokens,
        hidden_size,
    )
}

/// Vocab-parallel FP16 token embedding lookup using a caller-provided scratch buffer
/// and single-CTA P2P / 16B peer-sum AllReduce when eligible (ZERO arena allocations -> CUDA Graph safe).
#[allow(clippy::too_many_arguments)]
unsafe fn dflash2_tp_embed_tokens_fp16_with_scratch(
    refs: &SpecRuntimeRefs<'_>,
    d_token_ids: *const i32,
    d_local_scratch: *mut c_void,
    out_f16: *mut c_void,
    peer_gather_buf: *mut c_void,
    peer_gather_cap_elems: usize,
    num_tokens: usize,
    hidden_size: usize,
) -> Result<()> {
    if num_tokens == 0 {
        return Ok(());
    }
    if refs.embed_tokens_tp.is_null() {
        return Err(Sm75Error::InvalidConfig(
            "SpecRuntimeRefs::embed_tokens_tp is null".to_string(),
        ));
    }
    if refs.world_size <= 1 {
        return refs.aot.vocab_parallel_embed_hc_fp16(
            refs.embed_tokens_tp,
            d_token_ids,
            out_f16,
            num_tokens as i64,
            hidden_size as i32,
            1,
            refs.vocab_start as i32,
            refs.vocab_end as i32,
            refs.stream.raw(),
        );
    }
    refs.aot.vocab_parallel_embed_hc_fp16(
        refs.embed_tokens_tp,
        d_token_ids,
        d_local_scratch,
        num_tokens as i64,
        hidden_size as i32,
        1,
        refs.vocab_start as i32,
        refs.vocab_end as i32,
        refs.stream.raw(),
    )?;
    dflash2_p2p_allreduce_fp16(
        refs,
        d_local_scratch as *const c_void,
        out_f16,
        peer_gather_buf,
        peer_gather_cap_elems,
        num_tokens,
        hidden_size,
    )
}

/// Pure GPU UVA P2P AllGather of per-row FP32 MLP scales (`[num_rows]` -> `[num_rows, world_size]`)
/// via `sm75_p2p_allgather_fp16` (`2` u16 elements = 4 B per row), with eager NCCL `all_gather_i32`
/// + pure-GPU `copy_strided_rows_fp16` transpose fallback when Direct UVA P2P is unavailable (G04).
unsafe fn dflash2_p2p_allgather_f32_scales(
    refs: &SpecRuntimeRefs<'_>,
    local_scales: *const f32,
    gathered_scales: *mut f32,
    scratch_tmp: *mut f32,
    num_rows: usize,
) -> Result<()> {
    if num_rows == 0 || refs.world_size <= 1 {
        return Ok(());
    }
    if let Some(p2p) = refs.p2p_buffers.filter(|p| p.peers_initialized) {
        let ws = p2p.world_size as usize;
        let max_rows_per_chunk = (p2p.max_elems / 2).max(1);
        let mut row_off = 0usize;
        while row_off < num_rows {
            let cr = (num_rows - row_off).min(max_rows_per_chunk);
            let src_ptr = local_scales.add(row_off) as *const c_void;
            let dst_ptr = gathered_scales.add(row_off * ws) as *mut c_void;
            refs.aot.p2p_allgather_fp16(
                src_ptr,
                dst_ptr,
                p2p.peer_buf_ptrs.as_ptr() as *const u64,
                p2p.peer_flag_ptrs.as_ptr() as *const u64,
                p2p.local_staging.raw_mut_ptr(),
                p2p.local_flags.raw_mut_ptr() as *mut u32,
                p2p.epoch.raw_mut_ptr() as *mut u64,
                cr as i64,
                2,
                p2p.world_size as i32,
                p2p.rank as i32,
                refs.stream.raw(),
            )?;
            row_off += cr;
        }
        return Ok(());
    }

    // G04: Fallback cleanly to eager NCCL `all_gather_i32` (`[ws, num_rows]`) + GPU transpose to
    // `[num_rows, ws]` via `copy_strided_rows_fp16` (`2` FP16 = 4 B per f32), zero host syncs.
    if is_thread_local_capture_active() {
        return Err(Sm75Error::Cuda {
            code: -1,
            msg: format!(
                "DFlash2 TP={} cannot fall back to NCCL all_gather during active CUDA Graph capture",
                refs.world_size
            ),
        });
    }
    if let Some(comm_lock) = refs.nccl_comm {
        if scratch_tmp.is_null() {
            return Err(Sm75Error::Cuda {
                code: -1,
                msg: "DFlash2 NCCL scale AllGather fallback requires non-null scratch_tmp".to_string(),
            });
        }
        let ws = refs.world_size as usize;
        {
            let comm = comm_lock.lock().map_err(|_| {
                Sm75Error::Internal("DFlash2 NcclComm mutex poisoned during scale AllGather".to_string())
            })?;
            comm.all_gather_i32(
                local_scales as *const c_void,
                scratch_tmp as *mut c_void,
                num_rows,
                refs.stream,
            )?;
        }
        for p in 0..ws {
            let src_p = scratch_tmp.add(p * num_rows) as *const c_void;
            refs.aot.copy_strided_rows_fp16(
                src_p,
                gathered_scales as *mut c_void,
                num_rows as i64,
                2,
                (2 * ws) as i32,
                (2 * p) as i32,
                refs.stream.raw(),
            )?;
        }
        return Ok(());
    }

    Err(Sm75Error::Cuda {
        code: -1,
        msg: format!(
            "DFlash2 TP={} MLP scale sync failed: Direct UVA P2P peers are not initialized and no NcclComm fallback is available",
            refs.world_size
        ),
    })
}

/// Dispatch residual RMSNorm with exact SM75 BF16-RNE transport when enabled.
#[inline]
#[allow(clippy::too_many_arguments)]
unsafe fn dflash2_residual_rmsnorm(
    refs: &SpecRuntimeRefs<'_>,
    use_sm75_transport: bool,
    x: *const c_void,
    residual_in: *const f32,
    weight: *const c_void,
    out_f16: *mut c_void,
    residual_out: *mut f32,
    num_rows: i64,
    hidden_size: i32,
    eps: f32,
    x_is_fp32: i32,
    x_scale: f32,
) -> Result<()> {
    if use_sm75_transport {
        refs.aot.dflash2_residual_rmsnorm_bf16_f32(
            x,
            residual_in,
            weight,
            out_f16,
            residual_out,
            num_rows,
            hidden_size,
            eps,
            x_is_fp32,
            x_scale,
            refs.stream.raw(),
        )
    } else {
        refs.aot.dflash2_residual_rmsnorm_f32(
            x,
            residual_in,
            weight,
            out_f16,
            residual_out,
            num_rows,
            hidden_size,
            eps,
            x_is_fp32,
            x_scale,
            refs.stream.raw(),
        )
    }
}

/// Single fixed-address shared GPU workspace for all captured context-KV append CUDA Graph
/// buckets (`cap` in `{8, 16, 32, 64}`) — `pr/07` pattern: 1x scratch allocation instead of 4x!
struct DFlash2SharedCtxWorkspace {
    stream_raw: usize,
    max_cap: usize,
    has_w8a8_scratch: bool,
    d_aux_in: DeviceBuffer, // FP16 [max_cap, fc_in]
    d_meta: DeviceBuffer,   // packed I32 [pos[align4(max_cap)], ring_slots[align4(max_cap)]]
    d_proj: DeviceBuffer,   // FP16 [max_cap, H]
    d_norm: DeviceBuffer,   // FP16 [max_cap, H]
    d_kv: DeviceBuffer,     // FP16 [max_cap, kv_proj_out_dim] (2*kv_dim or q_dim+2*kv_dim for NVFP4)
    d_k: DeviceBuffer,      // FP16 [max_cap, kv_dim]
    d_v: DeviceBuffer,      // FP16 [max_cap, kv_dim]
    d_act_q: DeviceBuffer,  // INT8 [max_cap, max(fc_in, H)] (16 B dummy when FP16/W8A16 only)
    d_act_s: DeviceBuffer,  // FP32 [max_cap, max(fc_in, H) / 128]
}

impl DFlash2SharedCtxWorkspace {
    #[allow(clippy::too_many_arguments)]
    fn new(
        runtime: &Arc<CudaRuntime>,
        stream: &CudaStream,
        max_cap: usize,
        fc_in: usize,
        h: usize,
        kv_dim: usize,
        kv_proj_out_dim: usize,
        need_w8a8_scratch: bool,
    ) -> Result<Self> {
        let cap = max_cap.max(DFLASH2_CTX_GRAPH_MAX_TOKENS);
        let total_meta_i32 = align4(cap) * 2;
        let mut d_aux_in = runtime.alloc_device((cap * fc_in * 2).max(16))?;
        // Ensure padding rows start with clean finite zeros.
        d_aux_in.zero_async(stream)?;
        let d_meta = runtime.alloc_device((total_meta_i32 * 4).max(16))?;
        let d_proj = runtime.alloc_device((cap * h * 2).max(16))?;
        let d_norm = runtime.alloc_device((cap * h * 2).max(16))?;
        let d_kv = runtime.alloc_device((cap * kv_proj_out_dim.max(2 * kv_dim) * 2).max(16))?;
        let d_k = runtime.alloc_device((cap * kv_dim * 2).max(16))?;
        let d_v = runtime.alloc_device((cap * kv_dim * 2).max(16))?;
        let max_k = fc_in.max(h);
        let max_groups = (max_k / INT8_GROUP_SIZE).max(1);
        let d_act_q = runtime.alloc_device(if need_w8a8_scratch {
            (cap * max_k).max(16)
        } else {
            16
        })?;
        let d_act_s = runtime.alloc_device(if need_w8a8_scratch {
            (cap * max_groups * 4).max(16)
        } else {
            16
        })?;
        Ok(Self {
            stream_raw: stream.raw() as usize,
            max_cap: cap,
            has_w8a8_scratch: need_w8a8_scratch,
            d_aux_in,
            d_meta,
            d_proj,
            d_norm,
            d_kv,
            d_k,
            d_v,
            d_act_q,
            d_act_s,
        })
    }

    #[inline]
    fn can_host(&self, stream_raw: usize, cap: usize, need_w8a8_scratch: bool) -> bool {
        self.stream_raw == stream_raw
            && cap <= self.max_cap
            && (!need_w8a8_scratch || self.has_w8a8_scratch)
    }

    #[inline]
    fn vram_bytes(&self) -> u64 {
        (self.d_aux_in.len()
            + self.d_meta.len()
            + self.d_proj.len()
            + self.d_norm.len()
            + self.d_kv.len()
            + self.d_k.len()
            + self.d_v.len()
            + self.d_act_q.len()
            + self.d_act_s.len()) as u64
    }
}

/// Lightweight per-`cap` CUDA Graph record sharing [`DFlash2SharedCtxWorkspace`] (0 duplicate VRAM).
struct DFlash2CtxGraphRecord {
    graph: Mutex<ThreadLocalCudaGraph>,
    warmed_up: bool,
    captured: bool,
    capture_failed: bool,
}

impl DFlash2CtxGraphRecord {
    fn new(runtime: &Arc<CudaRuntime>, cap: usize) -> Self {
        Self {
            graph: Mutex::new(ThreadLocalCudaGraph::new(
                Arc::clone(runtime),
                vec![cap as u32],
            )),
            warmed_up: false,
            captured: false,
            capture_failed: false,
        }
    }
}

/// External runtime pointer bindings baked into the shared DFlash2 draft CUDA Graph workspace.
/// If any external binding changes across steps, records are cleared and the workspace rebinds.
#[derive(Clone, Copy, PartialEq, Eq)]
struct DFlash2DraftGraphBindings {
    stream_raw: usize,
    embed_tokens_tp: usize,
    embed_scale_addr: usize,
    embed_is_nvfp4: bool,
    lm_head_tp: usize,
    lm_head_scale: usize,
    lm_head_scale2: usize,
    lm_head_mode: u8,
    vocab_start: u32,
    vocab_end: u32,
    world_size: u32,
    p2p_staging_addr: u64,
}

/// Raw device pointer bundle shared by both CUDA Graph capture/replay and eager execution
/// of the 5-layer DFlash2 draft + `h_sel` + `lm_head_tp` + `topk_vocab_fp16` body.
#[derive(Clone, Copy)]
struct DFlash2DraftBufs {
    d_draft_ids: *const i32,
    d_draft_pos: *const i32,
    d_seq_slots: *const i32,
    d_ctx_lens: *const i32,
    d_x_f16: *mut c_void,
    d_res_f32: *mut f32,
    d_h_f16: *mut c_void,
    d_h_f32: *mut c_void,
    d_delta_both: *mut c_void,
    d_conv_in: *mut c_void,
    d_qkv: *mut c_void,
    d_q: *mut c_void,
    d_k: *mut c_void,
    d_v: *mut c_void,
    d_attn_out: *mut c_void,
    d_o_local: *mut c_void,
    d_o_reduced: *mut c_void,
    d_peer_gather: *mut c_void,
    peer_gather_cap_elems: usize,
    d_gu: *mut c_void,
    d_act: *mut c_void,
    d_act_q: *mut i8,
    d_act_s: *mut f32,
    d_scales_local: *mut f32,
    d_scales_gathered: *mut f32,
    d_scales_shared: *mut f32,
    d_mask: *mut c_void,
    d_h_sel: *mut c_void,
    d_lm_logits: *mut c_void,
    d_topk_ids: *mut i32,
    d_topk_vals: *mut f32,
}

/// Single `pr/07` shared fixed-address GPU workspace backing ALL `(batch_size, block_size)`
/// DFlash2 draft CUDA Graphs across widths `1/2/3/5/8/16` and batches `B=1..4..16` with
/// ZERO per-width VRAM duplication (eliminates up to 17x redundant scratch allocations!).
struct DFlash2SharedDraftWorkspace {
    bindings: DFlash2DraftGraphBindings,
    cap_batch: usize,
    cap_t_draft: usize,
    cap_m_mask: usize,
    cap_meta_i32: usize,
    cap_topk_packed_elems: usize,
    cap_edge_in_i32: usize,
    cap_edge_elems: usize,
    has_w8a8_scratch: bool,
    d_draft_meta: DeviceBuffer,
    d_x_f16: DeviceBuffer,
    d_res_f32: DeviceBuffer,
    d_h_f16: DeviceBuffer,
    d_h_f32: DeviceBuffer,
    d_delta_both: DeviceBuffer,
    d_conv_in: DeviceBuffer,
    d_qkv: DeviceBuffer,
    d_q: DeviceBuffer,
    d_k: DeviceBuffer,
    d_v: DeviceBuffer,
    d_attn_out: DeviceBuffer,
    d_o_local: DeviceBuffer,
    d_o_reduced: DeviceBuffer,
    d_peer_gather: DeviceBuffer,
    peer_gather_cap_elems: usize,
    d_gu: DeviceBuffer,
    d_act: DeviceBuffer,
    d_act_q: DeviceBuffer,
    d_act_s: DeviceBuffer,
    d_scales_local: DeviceBuffer,
    d_scales_gathered: DeviceBuffer,
    d_scales_shared: DeviceBuffer,
    d_mask: DeviceBuffer,
    d_h_sel: DeviceBuffer,
    d_lm_logits: DeviceBuffer,
    d_topk_packed: DeviceBuffer,
    d_edge_in: DeviceBuffer,
    d_edge_out: DeviceBuffer,
}

impl DFlash2SharedDraftWorkspace {
    #[allow(clippy::too_many_arguments)]
    fn new(
        runtime: &Arc<CudaRuntime>,
        bindings: DFlash2DraftGraphBindings,
        cap_batch: usize,
        cap_block_size: usize,
        cap_k_steps: usize,
        h: usize,
        q_dim: usize,
        kv_dim: usize,
        conv_both_dim: usize,
        inter_local: usize,
        rank_local: usize,
        vocab_local: usize,
        top_k: usize,
        eff_top_k: usize,
        use_sm75_transport: bool,
        need_w8a8_scratch: bool,
    ) -> Result<Self> {
        let cb = cap_batch.max(1);
        let cblk = cap_block_size.max(2);
        let ck = cap_k_steps.max(1);
        let cap_t_draft = cb * cblk;
        let cap_m_mask = cb * ck;

        // Packed `[ids(align4(T)), pos(align4(T)), slots(align4(B)), ctx(align4(B)), anchors(align4(B))]`
        let cap_meta_i32 = align4(cap_t_draft) * 2 + align4(cb) * 3;

        let topk_elems = cap_m_mask * eff_top_k.max(1);
        let cap_topk_packed_elems = align4(topk_elems) + topk_elems;
        let lm_chunk = cap_m_mask.min(DFLASH2_LM_HEAD_CHUNK_ROWS).max(1);

        let rows_per_seq = 1 + ck.saturating_sub(1) * top_k.max(1);
        // Layout: `[anchor_ids(align4(B)), out_cand_ids(align4(M*K)), out_draft_tokens(M)]`
        let cap_edge_in_i32 = align4(cb) + align4(cap_m_mask * top_k.max(1)) + cap_m_mask;
        // Layout: `[edges_f32(B * rows_per_seq * K), unary_f32(M * K)]` for `§11s` in-graph selector!
        let cap_edge_elems = cb * rows_per_seq * top_k.max(1) + cap_m_mask * top_k.max(1);

        let ws = bindings.world_size.max(1) as usize;
        let max_k = h.max(q_dim).max(inter_local);
        let max_groups = (max_k / INT8_GROUP_SIZE).max(1);
        let desired_peer_elems = if ws > 1 && ws <= 8 {
            ws.saturating_mul(cap_t_draft).saturating_mul(h)
        } else {
            0
        };
        let (d_peer_gather, peer_gather_cap_elems) =
            if desired_peer_elems > 0 && desired_peer_elems.saturating_mul(2) <= (16 << 20) {
                (
                    runtime.alloc_device(desired_peer_elems * 2)?,
                    desired_peer_elems,
                )
            } else {
                (runtime.alloc_device(16)?, 0)
            };

        Ok(Self {
            bindings,
            cap_batch: cb,
            cap_t_draft,
            cap_m_mask,
            cap_meta_i32,
            cap_topk_packed_elems,
            cap_edge_in_i32,
            cap_edge_elems,
            has_w8a8_scratch: need_w8a8_scratch,
            d_draft_meta: runtime.alloc_device((cap_meta_i32 * 4).max(16))?,
            d_x_f16: runtime.alloc_device((cap_t_draft * h * 2).max(16))?,
            d_res_f32: runtime.alloc_device((cap_t_draft * h * 4).max(16))?,
            d_h_f16: runtime.alloc_device((cap_t_draft * h * 2).max(16))?,
            d_h_f32: runtime.alloc_device((cap_t_draft * h * 4).max(16))?,
            d_delta_both: runtime.alloc_device((cap_t_draft * conv_both_dim * 2).max(16))?,
            d_conv_in: runtime.alloc_device((cap_t_draft * h * 2).max(16))?,
            d_qkv: runtime.alloc_device((cap_t_draft * (q_dim + 2 * kv_dim) * 2).max(16))?,
            d_q: runtime.alloc_device((cap_t_draft * q_dim * 2).max(16))?,
            d_k: runtime.alloc_device((cap_t_draft * kv_dim * 2).max(16))?,
            d_v: runtime.alloc_device((cap_t_draft * kv_dim * 2).max(16))?,
            d_attn_out: runtime.alloc_device((cap_t_draft * q_dim * 2).max(16))?,
            d_o_local: runtime.alloc_device((cap_t_draft * h * 2).max(16))?,
            d_o_reduced: runtime.alloc_device((cap_t_draft * h * 2).max(16))?,
            d_peer_gather,
            peer_gather_cap_elems,
            d_gu: runtime.alloc_device((cap_t_draft * (2 * inter_local) * 2).max(16))?,
            d_act: runtime.alloc_device((cap_t_draft * inter_local * 2).max(16))?,
            d_act_q: runtime.alloc_device(if need_w8a8_scratch {
                (cap_t_draft * max_k).max(16)
            } else {
                16
            })?,
            d_act_s: runtime.alloc_device(if need_w8a8_scratch {
                (cap_t_draft * max_groups * 4).max(16)
            } else {
                16
            })?,
            d_scales_local: runtime.alloc_device(if use_sm75_transport {
                (cap_t_draft * 4).max(16)
            } else {
                16
            })?,
            d_scales_gathered: runtime.alloc_device(if use_sm75_transport && ws > 1 {
                (cap_t_draft * ws * 4).max(16)
            } else {
                16
            })?,
            d_scales_shared: runtime.alloc_device(if use_sm75_transport && ws > 1 {
                (cap_t_draft * 4).max(16)
            } else {
                16
            })?,
            d_mask: runtime.alloc_device((cap_m_mask * h * 2).max(16))?,
            d_h_sel: runtime.alloc_device((cap_m_mask * rank_local * 2).max(16))?,
            d_lm_logits: runtime.alloc_device((lm_chunk * vocab_local * 2).max(16))?,
            d_topk_packed: runtime.alloc_device((cap_topk_packed_elems * 4).max(16))?,
            d_edge_in: runtime.alloc_device((cap_edge_in_i32 * 4).max(16))?,
            d_edge_out: runtime.alloc_device((cap_edge_elems * 4).max(16))?,
        })
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn can_host(
        &self,
        bindings: DFlash2DraftGraphBindings,
        batch_size: usize,
        t_draft: usize,
        m_mask: usize,
        total_meta_i32: usize,
        total_topk_packed_elems: usize,
        total_edge_in_i32: usize,
        total_edge_elems: usize,
        need_w8a8_scratch: bool,
    ) -> bool {
        self.bindings == bindings
            && batch_size <= self.cap_batch
            && t_draft <= self.cap_t_draft
            && m_mask <= self.cap_m_mask
            && total_meta_i32 <= self.cap_meta_i32
            && total_topk_packed_elems <= self.cap_topk_packed_elems
            && total_edge_in_i32 <= self.cap_edge_in_i32
            && total_edge_elems <= self.cap_edge_elems
            && (!need_w8a8_scratch || self.has_w8a8_scratch)
    }

    #[inline]
    fn vram_bytes(&self) -> u64 {
        (self.d_draft_meta.len()
            + self.d_x_f16.len()
            + self.d_res_f32.len()
            + self.d_h_f16.len()
            + self.d_h_f32.len()
            + self.d_delta_both.len()
            + self.d_conv_in.len()
            + self.d_qkv.len()
            + self.d_q.len()
            + self.d_k.len()
            + self.d_v.len()
            + self.d_attn_out.len()
            + self.d_o_local.len()
            + self.d_o_reduced.len()
            + self.d_peer_gather.len()
            + self.d_gu.len()
            + self.d_act.len()
            + self.d_act_q.len()
            + self.d_act_s.len()
            + self.d_scales_local.len()
            + self.d_scales_gathered.len()
            + self.d_scales_shared.len()
            + self.d_mask.len()
            + self.d_h_sel.len()
            + self.d_lm_logits.len()
            + self.d_topk_packed.len()
            + self.d_edge_in.len()
            + self.d_edge_out.len()) as u64
    }

    #[inline]
    fn as_bufs(
        &self,
        off_pos: usize,
        off_slots: usize,
        off_ctx: usize,
        off_topk_vals_elems: usize,
    ) -> DFlash2DraftBufs {
        let d_draft_ids = self.d_draft_meta.as_ptr() as *const i32;
        let d_topk_ids = self.d_topk_packed.raw_mut_ptr() as *mut i32;
        let d_topk_vals =
            unsafe { (self.d_topk_packed.raw_mut_ptr() as *mut f32).add(off_topk_vals_elems) };
        DFlash2DraftBufs {
            d_draft_ids,
            d_draft_pos: unsafe { d_draft_ids.add(off_pos) },
            d_seq_slots: unsafe { d_draft_ids.add(off_slots) },
            d_ctx_lens: unsafe { d_draft_ids.add(off_ctx) },
            d_x_f16: self.d_x_f16.raw_mut_ptr(),
            d_res_f32: self.d_res_f32.raw_mut_ptr() as *mut f32,
            d_h_f16: self.d_h_f16.raw_mut_ptr(),
            d_h_f32: self.d_h_f32.raw_mut_ptr(),
            d_delta_both: self.d_delta_both.raw_mut_ptr(),
            d_conv_in: self.d_conv_in.raw_mut_ptr(),
            d_qkv: self.d_qkv.raw_mut_ptr(),
            d_q: self.d_q.raw_mut_ptr(),
            d_k: self.d_k.raw_mut_ptr(),
            d_v: self.d_v.raw_mut_ptr(),
            d_attn_out: self.d_attn_out.raw_mut_ptr(),
            d_o_local: self.d_o_local.raw_mut_ptr(),
            d_o_reduced: self.d_o_reduced.raw_mut_ptr(),
            d_peer_gather: self.d_peer_gather.raw_mut_ptr(),
            peer_gather_cap_elems: self.peer_gather_cap_elems,
            d_gu: self.d_gu.raw_mut_ptr(),
            d_act: self.d_act.raw_mut_ptr(),
            d_act_q: self.d_act_q.raw_mut_ptr() as *mut i8,
            d_act_s: self.d_act_s.raw_mut_ptr() as *mut f32,
            d_scales_local: self.d_scales_local.raw_mut_ptr() as *mut f32,
            d_scales_gathered: self.d_scales_gathered.raw_mut_ptr() as *mut f32,
            d_scales_shared: self.d_scales_shared.raw_mut_ptr() as *mut f32,
            d_mask: self.d_mask.raw_mut_ptr(),
            d_h_sel: self.d_h_sel.raw_mut_ptr(),
            d_lm_logits: self.d_lm_logits.raw_mut_ptr(),
            d_topk_ids,
            d_topk_vals,
        }
    }
}

/// Lightweight per-`(batch_size, block_size)` CUDA Graph record referencing the single shared
/// [`DFlash2SharedDraftWorkspace`] (0 duplicate VRAM across widths `1/2/3/5/8/16`).
struct DFlash2DraftGraphRecord {
    graph: Mutex<ThreadLocalCudaGraph>,
    selector_in_graph: bool,
    selector_path_mode: i32,
    warmed_up: bool,
    captured: bool,
    capture_failed: bool,
}

impl DFlash2DraftGraphRecord {
    fn new(
        runtime: &Arc<CudaRuntime>,
        graph_key: usize,
        selector_in_graph: bool,
        selector_path_mode: i32,
    ) -> Self {
        Self {
            graph: Mutex::new(ThreadLocalCudaGraph::new(
                Arc::clone(runtime),
                vec![graph_key as u32],
            )),
            selector_in_graph,
            selector_path_mode,
            warmed_up: false,
            captured: false,
            capture_failed: false,
        }
    }
}

/// Returns `true` when `sm75_p2p_spec_selector_graph` can be chained directly inside the single
/// captured `B=1..4` DFlash-2 draft CUDA Graph (eliminating Sync #1, both CPU TP barriers, and
/// the second H2D transfer for Qwen4 `DFlash2-7` and Muse `DFlash-2`).
#[inline]
fn can_inline_p2p_spec_selector_graph(
    refs: &SpecRuntimeRefs<'_>,
    selector: &DFlash2CandidateSelectorWeights,
    batch_size: usize,
    k_steps: usize,
    top_k: usize,
    eff_top_k: usize,
) -> bool {
    let ws = refs.world_size.max(1) as usize;
    if refs.runtime.backend() != CudaBackend::RealCuda
        || !refs.aot.has_p2p_spec_selector_graph()
        || batch_size == 0
        || batch_size > SPEC_DEVICE_CHAIN_MAX_BATCH
        || k_steps == 0
        || k_steps > 16
        || top_k == 0
        || top_k > 16
        || eff_top_k == 0
        || eff_top_k > 16
        || selector.rank_local == 0
        || selector.codebook_vocab == 0
        || ws > 8
    {
        return false;
    }
    if ws > 1 {
        let m_mask = batch_size * k_steps;
        let rows_per_seq = 1 + k_steps.saturating_sub(1) * top_k;
        let total_edges = batch_size * rows_per_seq * top_k;
        let need_u64_fp16 = ((m_mask * eff_top_k + 1) & !1) * 4;
        let need_f32_fp16 = ((total_edges + 3) & !3) * 2;
        refs.p2p_buffers.is_some_and(|p| {
            p.peers_initialized && p.max_elems >= need_u64_fp16.max(need_f32_fp16)
        })
    } else {
        true
    }
}

/// Pure GPU context-KV projection + ring-store kernel sequence (ZERO host allocs, ZERO arena
/// allocs, ZERO syncs — 100% CUDA Graph capture safe).
#[allow(clippy::too_many_arguments)]
unsafe fn launch_ctx_kv_ops(
    refs: &SpecRuntimeRefs<'_>,
    num_sms: u32,
    decode_w8a8: bool,
    humming_locks: *mut i32,
    qkv_split_tbl: &FusedSplit3Table,
    use_sm75_transport: bool,
    fc_weight: &DFlash2LinearWeight,
    hidden_norm: &DeviceBuffer,
    layers: &[DFlash2LayerWeights],
    kv_rings: &[DFlash2KvRingLayer],
    d_aux_in: *const c_void,
    d_pos: *const i32,
    d_ring_slots: *const i32,
    d_ctx_proj: *mut c_void,
    d_ctx_norm: *mut c_void,
    d_kv: *mut c_void,
    d_k: *mut c_void,
    d_v: *mut c_void,
    d_act_q: *mut i8,
    d_act_s: *mut f32,
    num_tokens: usize,
    h: usize,
    fc_in: usize,
    q_dim: usize,
    kv_h: usize,
    hd: usize,
    eps: f32,
    rotary_dim: i32,
    rope_theta: f32,
) -> Result<()> {
    let kv_dim = kv_h * hd;
    // 1. `fc(d_aux_in)` `[num_tokens, fc_in] -> [num_tokens, H]`
    dflash2_linear_auto(
        refs,
        num_sms,
        decode_w8a8,
        humming_locks,
        num_tokens,
        h,
        fc_in,
        d_aux_in,
        d_act_q,
        d_act_s,
        fc_weight,
        d_ctx_proj,
    )?;

    // 2. `hidden_norm` + optional 1x shared DynamicGroup128 quant reused across all 5 layers' KV
    //    (used when `num_tokens > 8`, `decode_w8a8`, or SM75 Transposed TC INT8 IMMA on `M in 2..=8`).
    let tc_min_m = transposed_tc_int8_min_m(decode_w8a8);
    let use_w8a8_path = num_tokens > 8
        || decode_w8a8
        || (num_tokens >= tc_min_m && num_tokens <= 8 && refs.aot.has_transposed_tc_gemm());
    let all_kv_w8a8 =
        use_w8a8_path && !layers.is_empty() && layers.iter().all(|l| l.qkv.all_kv_w8a8());
    let any_kv_w8a8 = use_w8a8_path && layers.iter().any(|l| l.qkv.any_kv_w8a8());
    if !use_sm75_transport && all_kv_w8a8 && (h % INT8_GROUP_SIZE) == 0 {
        refs.aot.rmsnorm_to_int8_g128(
            d_ctx_proj as *const c_void,
            hidden_norm.as_ptr(),
            d_act_q,
            d_act_s,
            num_tokens as i32,
            h as i32,
            eps,
            0,
            refs.stream.raw(),
        )?;
    } else {
        dflash2_residual_rmsnorm(
            refs,
            use_sm75_transport,
            d_ctx_proj as *const c_void,
            std::ptr::null(),
            hidden_norm.as_ptr(),
            d_ctx_norm,
            std::ptr::null_mut(),
            num_tokens as i64,
            h as i32,
            eps,
            0,
            1.0,
        )?;
        if any_kv_w8a8 {
            refs.aot.quantize_dynamic_group128_fp16_to_int8(
                d_ctx_norm as *const c_void,
                d_act_q,
                d_act_s,
                num_tokens as i32,
                h as i32,
                refs.stream.raw(),
            )?;
        }
    }

    // 3. Per-layer fused `kv_proj` / `qkv_proj` (NVFP4) / split `k_proj`+`v_proj` -> plain `k_norm` -> NeoX RoPE -> KV ring store
    //    (`attention_value_scale` is applied linearly in FP32 inside `swa_attn_scaled`!)
    for (l, layer) in layers.iter().enumerate() {
        match &layer.qkv {
            DFlash2QkvWeights::FusedNvfp4 { qkv_proj } => {
                dflash2_linear_prequant(
                    refs,
                    num_sms,
                    decode_w8a8,
                    humming_locks,
                    num_tokens,
                    q_dim + 2 * kv_dim,
                    h,
                    d_ctx_norm as *const c_void,
                    d_act_q as *const i8,
                    d_act_s as *const f32,
                    qkv_proj,
                    d_kv,
                )?;
                qkv_split_tbl.split_kv_only_fp16(
                    refs.aot,
                    refs.runtime,
                    refs.stream,
                    d_kv as *const c_void,
                    d_k,
                    d_v,
                    num_tokens,
                )?;
            }
            DFlash2QkvWeights::FusedInt8 { kv_proj, .. } => {
                dflash2_linear_prequant(
                    refs,
                    num_sms,
                    decode_w8a8,
                    humming_locks,
                    num_tokens,
                    2 * kv_dim,
                    h,
                    d_ctx_norm as *const c_void,
                    d_act_q as *const i8,
                    d_act_s as *const f32,
                    kv_proj,
                    d_kv,
                )?;
                refs.aot.qsa_split_qgate_fp16(
                    d_kv as *const c_void,
                    d_k,
                    d_v,
                    num_tokens as i64,
                    1,
                    kv_dim as i32,
                    refs.stream.raw(),
                )?;
            }
            DFlash2QkvWeights::Split { k_proj, v_proj, .. } => {
                dflash2_linear_prequant(
                    refs,
                    num_sms,
                    decode_w8a8,
                    humming_locks,
                    num_tokens,
                    kv_dim,
                    h,
                    d_ctx_norm as *const c_void,
                    d_act_q as *const i8,
                    d_act_s as *const f32,
                    k_proj,
                    d_k,
                )?;
                dflash2_linear_prequant(
                    refs,
                    num_sms,
                    decode_w8a8,
                    humming_locks,
                    num_tokens,
                    kv_dim,
                    h,
                    d_ctx_norm as *const c_void,
                    d_act_q as *const i8,
                    d_act_s as *const f32,
                    v_proj,
                    d_v,
                )?;
            }
        }
        refs.aot.qk_rmsnorm_fp16(
            d_k,
            layer.k_norm.as_ptr(),
            num_tokens as i64,
            kv_h as i32,
            hd as i32,
            eps,
            0,
            refs.stream.raw(),
        )?;
        refs.aot.qsa_neox_partial_rope_fp16(
            std::ptr::null_mut(),
            d_k,
            d_pos,
            num_tokens as i64,
            0,
            kv_h as i32,
            hd as i32,
            rotary_dim,
            rope_theta,
            refs.stream.raw(),
        )?;
        refs.aot.dflash2_kv_ring_store_fp16(
            d_k as *const c_void,
            d_v as *const c_void,
            d_ring_slots,
            kv_rings[l].k_ring.raw_mut_ptr(),
            kv_rings[l].v_ring.raw_mut_ptr(),
            num_tokens as i32,
            kv_h as i32,
            hd as i32,
            refs.stream.raw(),
        )?;
    }
    Ok(())
}

/// Pure GPU 5-layer DFlash2 draft + `h_sel` + `lm_head_tp` + `topk_vocab_fp16` kernel sequence.
/// ZERO host allocations, ZERO arena allocations, ZERO syncs, ZERO NCCL — 100% CUDA Graph safe.
#[allow(clippy::too_many_arguments)]
unsafe fn launch_draft_propose_ops(
    refs: &SpecRuntimeRefs<'_>,
    num_sms: u32,
    decode_w8a8: bool,
    humming_locks: *mut i32,
    qkv_split_tbl: &FusedSplit3Table,
    cfg: &DFlash2DraftConfig,
    layers: &[DFlash2LayerWeights],
    kv_rings: &[DFlash2KvRingLayer],
    selector: &DFlash2CandidateSelectorWeights,
    final_norm: &DeviceBuffer,
    mask_embedding: Option<&DeviceBuffer>,
    shared_lm_head: Option<&SharedLmHeadInt8>,
    shared_target_lm_head: Option<&SharedTargetLmHead>,
    shared_nvfp4_embed: Option<SharedTargetNvfp4Embed>,
    q_h: usize,
    kv_h: usize,
    inter_local: usize,
    rotary_dim: i32,
    use_sm75_transport: bool,
    mlp_accum_limit: f32,
    batch_size: usize,
    block_size: usize,
    k_steps: usize,
    eff_top_k: usize,
    vocab_local: usize,
    bufs: DFlash2DraftBufs,
) -> Result<()> {
    let t_draft = batch_size * block_size;
    let m_mask = batch_size * k_steps;
    let h = cfg.hidden_size;
    let hd = cfg.head_dim;
    let q_dim = q_h * hd;
    let kv_dim = kv_h * hd;
    let taps = cfg.conv_kernel_size;
    let group_size = cfg.conv_group_size;
    let conv_proj_dim = taps * (h / group_size);
    let conv_both_dim = 2 * conv_proj_dim;
    let eps = cfg.rms_norm_eps;
    let attn_scale = 1.0f32 / (hd as f32).sqrt();
    let causal_flag = if cfg.is_causal { 1i32 } else { 0i32 };
    let res_gain = if use_sm75_transport {
        DFLASH2_SM75_RESIDUAL_GAIN
    } else {
        1.0
    };
    let attn_out_scale = if use_sm75_transport {
        cfg.attention_value_scale / DFLASH2_SM75_RESIDUAL_GAIN
    } else {
        cfg.attention_value_scale
    };
    let mlp_prep_scale = if use_sm75_transport {
        1.0 / DFLASH2_SM75_ACTIVATION_GAIN
    } else {
        1.0
    };
    let mlp_finish_in_scale = if use_sm75_transport {
        1.0 / DFLASH2_SM75_RESIDUAL_GAIN
    } else {
        1.0
    };
    let d_delta_fin_ptr =
        (bufs.d_delta_both as *const u8).add(conv_proj_dim * 2) as *const c_void;

    // 1. Shared token embeddings -> `d_x_f16 [T_draft, H]` (Muse replicated NVFP4 table or
    //    vocab-parallel FP16 table reusing `d_o_local` scratch).
    if let Some(emb) = shared_nvfp4_embed {
        refs.aot.nvfp4_embedding_lookup_fp16(
            bufs.d_draft_ids,
            emb.w_packed_addr as *const c_void,
            emb.w_scale_fp8_addr as *const c_void,
            emb.w_scale2,
            bufs.d_x_f16,
            t_draft as i32,
            h as i32,
            i32::from(emb.apply_unit_rmsnorm),
            emb.rms_eps,
            refs.stream.raw(),
        )?;
    } else {
        dflash2_tp_embed_tokens_fp16_with_scratch(
            refs,
            bufs.d_draft_ids,
            bufs.d_o_local,
            bufs.d_x_f16,
            bufs.d_peer_gather,
            bufs.peer_gather_cap_elems,
            t_draft,
            h,
        )?;
    }

    // Optional dedicated mask embedding override (if shipped by checkpoint).
    if let Some(mask_emb) = mask_embedding {
        let row_bytes = h * 2;
        for b in 0..batch_size {
            for j in 1..block_size {
                let dst = (bufs.d_x_f16 as *mut u8).add((b * block_size + j) * row_bytes)
                    as *mut c_void;
                refs.runtime
                    .memcpy_d2d_async(dst, mask_emb.as_ptr(), row_bytes, refs.stream)?;
            }
        }
    }

    // Layer 0 input norm initializes FP32 residual (`residual_in = null`, `x_is_fp32 = 0`).
    dflash2_residual_rmsnorm(
        refs,
        use_sm75_transport,
        bufs.d_x_f16 as *const c_void,
        std::ptr::null(),
        layers[0].input_layernorm.as_ptr(),
        bufs.d_h_f16,
        bufs.d_res_f32,
        t_draft as i64,
        h as i32,
        eps,
        0,
        cfg.input_embedding_scale,
    )?;

    // 2. Execute all 5 DFlash2 decoder layers.
    for (l, layer) in layers.iter().enumerate() {
        if l > 0 {
            dflash2_residual_rmsnorm(
                refs,
                use_sm75_transport,
                bufs.d_h_f32 as *const c_void,
                bufs.d_res_f32 as *const f32,
                layer.input_layernorm.as_ptr(),
                bufs.d_h_f16,
                bufs.d_res_f32,
                t_draft as i64,
                h as i32,
                eps,
                1,
                res_gain,
            )?;
        }

        // --- Attention sublayer ---
        dflash2_linear_auto(
            refs,
            num_sms,
            decode_w8a8,
            humming_locks,
            t_draft,
            conv_both_dim,
            h,
            bufs.d_h_f16 as *const c_void,
            bufs.d_act_q,
            bufs.d_act_s,
            &layer.attn_conv.proj_both,
            bufs.d_delta_both,
        )?;
        refs.aot.dflash2_dynamic_grouped_conv_scaled_fp16(
            bufs.d_h_f16 as *const c_void,
            layer.attn_conv.base_prepare.as_ptr(),
            bufs.d_delta_both as *const c_void,
            std::ptr::null(),
            bufs.d_conv_in,
            t_draft as i32,
            block_size as i32,
            h as i32,
            taps as i32,
            group_size as i32,
            conv_both_dim as i32,
            0,
            1.0,
            1.0,
            refs.stream.raw(),
        )?;

        // Fused single-launch `qkv_proj [q_dim + 2*kv_dim, H]` + 128-bit `uint4` unpack
        // (Wave R1-B.2 INT8 or Contract C-006 Muse W4A16_NVFP4), or Split `q`/`k`/`v`.
        match &layer.qkv {
            DFlash2QkvWeights::FusedInt8 { qkv_proj, .. }
            | DFlash2QkvWeights::FusedNvfp4 { qkv_proj } => {
                dflash2_linear_auto(
                    refs,
                    num_sms,
                    decode_w8a8,
                    humming_locks,
                    t_draft,
                    q_dim + 2 * kv_dim,
                    h,
                    bufs.d_conv_in as *const c_void,
                    bufs.d_act_q,
                    bufs.d_act_s,
                    qkv_proj,
                    bufs.d_qkv,
                )?;
                qkv_split_tbl.split_fp16(
                    refs.aot,
                    refs.runtime,
                    refs.stream,
                    bufs.d_qkv as *const c_void,
                    bufs.d_q,
                    bufs.d_k,
                    bufs.d_v,
                    t_draft,
                )?;
            }
            DFlash2QkvWeights::Split {
                q_proj,
                k_proj,
                v_proj,
            } => {
                let tc_min_m = transposed_tc_int8_min_m(decode_w8a8);
                let any_qkv_w8a8 = (t_draft > 8
                    || decode_w8a8
                    || (t_draft >= tc_min_m && t_draft <= 8 && refs.aot.has_transposed_tc_gemm()))
                    && (q_proj.is_w8a8() || k_proj.is_w8a8() || v_proj.is_w8a8());
                if any_qkv_w8a8 {
                    refs.aot.quantize_dynamic_group128_fp16_to_int8(
                        bufs.d_conv_in as *const c_void,
                        bufs.d_act_q,
                        bufs.d_act_s,
                        t_draft as i32,
                        h as i32,
                        refs.stream.raw(),
                    )?;
                }
                dflash2_linear_prequant(
                    refs,
                    num_sms,
                    decode_w8a8,
                    humming_locks,
                    t_draft,
                    q_dim,
                    h,
                    bufs.d_conv_in as *const c_void,
                    bufs.d_act_q as *const i8,
                    bufs.d_act_s as *const f32,
                    q_proj,
                    bufs.d_q,
                )?;
                dflash2_linear_prequant(
                    refs,
                    num_sms,
                    decode_w8a8,
                    humming_locks,
                    t_draft,
                    kv_dim,
                    h,
                    bufs.d_conv_in as *const c_void,
                    bufs.d_act_q as *const i8,
                    bufs.d_act_s as *const f32,
                    k_proj,
                    bufs.d_k,
                )?;
                dflash2_linear_prequant(
                    refs,
                    num_sms,
                    decode_w8a8,
                    humming_locks,
                    t_draft,
                    kv_dim,
                    h,
                    bufs.d_conv_in as *const c_void,
                    bufs.d_act_q as *const i8,
                    bufs.d_act_s as *const f32,
                    v_proj,
                    bufs.d_v,
                )?;
            }
        }

        refs.aot.qk_rmsnorm_fp16(
            bufs.d_q,
            layer.q_norm.as_ptr(),
            t_draft as i64,
            q_h as i32,
            hd as i32,
            eps,
            0,
            refs.stream.raw(),
        )?;
        refs.aot.qk_rmsnorm_fp16(
            bufs.d_k,
            layer.k_norm.as_ptr(),
            t_draft as i64,
            kv_h as i32,
            hd as i32,
            eps,
            0,
            refs.stream.raw(),
        )?;
        refs.aot.qsa_neox_partial_rope_fp16(
            bufs.d_q,
            bufs.d_k,
            bufs.d_draft_pos,
            t_draft as i64,
            q_h as i32,
            kv_h as i32,
            hd as i32,
            rotary_dim,
            cfg.rope_theta,
            refs.stream.raw(),
        )?;

        let sink_ptr = layer
            .sink_bias
            .as_ref()
            .map_or(std::ptr::null(), |b| b.as_ptr() as *const f32);
        refs.aot.dflash2_swa_attn_scaled_fp16(
            bufs.d_q as *const c_void,
            bufs.d_k as *const c_void,
            bufs.d_v as *const c_void,
            kv_rings[l].k_ring.as_ptr(),
            kv_rings[l].v_ring.as_ptr(),
            bufs.d_seq_slots,
            bufs.d_ctx_lens,
            sink_ptr,
            bufs.d_attn_out,
            batch_size as i32,
            block_size as i32,
            q_h as i32,
            kv_h as i32,
            hd as i32,
            cfg.sliding_window as i32,
            causal_flag,
            attn_scale,
            attn_out_scale,
            refs.stream.raw(),
        )?;

        dflash2_linear_auto(
            refs,
            num_sms,
            decode_w8a8,
            humming_locks,
            t_draft,
            h,
            q_dim,
            bufs.d_attn_out as *const c_void,
            bufs.d_act_q,
            bufs.d_act_s,
            &layer.o_proj,
            bufs.d_o_local,
        )?;
        dflash2_p2p_allreduce_fp16(
            refs,
            bufs.d_o_local as *const c_void,
            bufs.d_o_reduced,
            bufs.d_peer_gather,
            bufs.peer_gather_cap_elems,
            t_draft,
            h,
        )?;

        refs.aot.dflash2_dynamic_grouped_conv_scaled_fp16(
            bufs.d_o_reduced as *const c_void,
            layer.attn_conv.base_finish.as_ptr(),
            d_delta_fin_ptr,
            std::ptr::null(),
            bufs.d_h_f32,
            t_draft as i32,
            block_size as i32,
            h as i32,
            taps as i32,
            group_size as i32,
            conv_both_dim as i32,
            1, // FP32 output for SM75 range-preserving residual transport
            1.0,
            1.0,
            refs.stream.raw(),
        )?;

        // --- Post-attention residual RMSNorm ---
        dflash2_residual_rmsnorm(
            refs,
            use_sm75_transport,
            bufs.d_h_f32 as *const c_void,
            bufs.d_res_f32 as *const f32,
            layer.post_attention_layernorm.as_ptr(),
            bufs.d_h_f16,
            bufs.d_res_f32,
            t_draft as i64,
            h as i32,
            eps,
            1,
            res_gain,
        )?;

        // --- MLP sublayer ---
        dflash2_linear_auto(
            refs,
            num_sms,
            decode_w8a8,
            humming_locks,
            t_draft,
            conv_both_dim,
            h,
            bufs.d_h_f16 as *const c_void,
            bufs.d_act_q,
            bufs.d_act_s,
            &layer.mlp_conv.proj_both,
            bufs.d_delta_both,
        )?;
        refs.aot.dflash2_dynamic_grouped_conv_scaled_fp16(
            bufs.d_h_f16 as *const c_void,
            layer.mlp_conv.base_prepare.as_ptr(),
            bufs.d_delta_both as *const c_void,
            std::ptr::null(),
            bufs.d_conv_in,
            t_draft as i32,
            block_size as i32,
            h as i32,
            taps as i32,
            group_size as i32,
            conv_both_dim as i32,
            0,
            1.0,
            mlp_prep_scale,
            refs.stream.raw(),
        )?;

        dflash2_linear_auto(
            refs,
            num_sms,
            decode_w8a8,
            humming_locks,
            t_draft,
            2 * inter_local,
            h,
            bufs.d_conv_in as *const c_void,
            bufs.d_act_q,
            bufs.d_act_s,
            &layer.gate_up_proj,
            bufs.d_gu,
        )?;

        if use_sm75_transport {
            refs.aot.dflash2_mlp_encode_bf16_fp16(
                bufs.d_gu as *const c_void,
                bufs.d_act,
                bufs.d_scales_local,
                t_draft as i64,
                inter_local as i32,
                DFLASH2_SM75_ACTIVATION_GAIN,
                DFLASH2_SM75_HALF_PAYLOAD_LIMIT,
                layer.down_proj_l2_bound,
                mlp_accum_limit,
                refs.stream.raw(),
            )?;

            let d_shared_scales_ptr: *const f32 = if refs.world_size > 1 {
                dflash2_p2p_allgather_f32_scales(
                    refs,
                    bufs.d_scales_local as *const f32,
                    bufs.d_scales_gathered,
                    bufs.d_o_reduced as *mut f32,
                    t_draft,
                )?;
                refs.aot.dflash2_mlp_sync_scales_fp16(
                    bufs.d_act,
                    bufs.d_scales_local as *const f32,
                    bufs.d_scales_gathered as *const f32,
                    bufs.d_scales_shared,
                    t_draft as i64,
                    inter_local as i32,
                    refs.world_size as i32,
                    refs.stream.raw(),
                )?;
                bufs.d_scales_shared as *const f32
            } else {
                bufs.d_scales_local as *const f32
            };

            dflash2_linear_auto(
                refs,
                num_sms,
                decode_w8a8,
                humming_locks,
                t_draft,
                h,
                inter_local,
                bufs.d_act as *const c_void,
                bufs.d_act_q,
                bufs.d_act_s,
                &layer.down_proj,
                bufs.d_o_local,
            )?;
            dflash2_p2p_allreduce_fp16(
                refs,
                bufs.d_o_local as *const c_void,
                bufs.d_o_reduced,
                bufs.d_peer_gather,
                bufs.peer_gather_cap_elems,
                t_draft,
                h,
            )?;
            refs.aot.dflash2_dynamic_grouped_conv_scaled_fp16(
                bufs.d_o_reduced as *const c_void,
                layer.mlp_conv.base_finish.as_ptr(),
                d_delta_fin_ptr,
                d_shared_scales_ptr,
                bufs.d_h_f32,
                t_draft as i32,
                block_size as i32,
                h as i32,
                taps as i32,
                group_size as i32,
                conv_both_dim as i32,
                1,
                mlp_finish_in_scale,
                1.0,
                refs.stream.raw(),
            )?;
        } else {
            if let (true, DFlash2LinearWeight::Dense(DenseLinearWeight::Int8W8A8(flat))) = (
                (t_draft > 8
                    || decode_w8a8
                    || ((2..=8).contains(&t_draft) && refs.aot.has_transposed_tc_gemm()))
                    && (inter_local % INT8_GROUP_SIZE) == 0,
                &layer.down_proj,
            ) {
                refs.aot.silu_mul_to_int8_g128(
                    bufs.d_gu as *const c_void,
                    bufs.d_act_q,
                    bufs.d_act_s,
                    t_draft as i32,
                    inter_local as i32,
                    refs.stream.raw(),
                )?;
                dispatch_w8a8_int8_weight(
                    refs.aot,
                    refs.stream,
                    num_sms,
                    humming_locks,
                    t_draft,
                    h,
                    inter_local,
                    bufs.d_act_q as *const i8,
                    bufs.d_act_s as *const f32,
                    flat,
                    bufs.d_o_local,
                )?;
            } else {
                refs.aot.silu_and_mul_fp16(
                    bufs.d_gu as *const c_void,
                    bufs.d_act,
                    t_draft as i64,
                    inter_local as i32,
                    refs.stream.raw(),
                )?;
                dflash2_linear_auto(
                    refs,
                    num_sms,
                    decode_w8a8,
                    humming_locks,
                    t_draft,
                    h,
                    inter_local,
                    bufs.d_act as *const c_void,
                    bufs.d_act_q,
                    bufs.d_act_s,
                    &layer.down_proj,
                    bufs.d_o_local,
                )?;
            }
            dflash2_p2p_allreduce_fp16(
                refs,
                bufs.d_o_local as *const c_void,
                bufs.d_o_reduced,
                bufs.d_peer_gather,
                bufs.peer_gather_cap_elems,
                t_draft,
                h,
            )?;
            refs.aot.dflash2_dynamic_grouped_conv_scaled_fp16(
                bufs.d_o_reduced as *const c_void,
                layer.mlp_conv.base_finish.as_ptr(),
                d_delta_fin_ptr,
                std::ptr::null(),
                bufs.d_h_f32,
                t_draft as i32,
                block_size as i32,
                h as i32,
                taps as i32,
                group_size as i32,
                conv_both_dim as i32,
                1,
                1.0,
                1.0,
                refs.stream.raw(),
            )?;
        }
    }

    // 3. Final Norm (`d_h_f16` holds final normalized block hidden states `[T_draft, H]`).
    dflash2_residual_rmsnorm(
        refs,
        use_sm75_transport,
        bufs.d_h_f32 as *const c_void,
        bufs.d_res_f32 as *const f32,
        final_norm.as_ptr(),
        bufs.d_h_f16,
        bufs.d_res_f32,
        t_draft as i64,
        h as i32,
        eps,
        1,
        res_gain,
    )?;

    // 4. Extract the `K = num_spec_tokens` mask rows (`1..=K` per seq).
    let d_mask_h_ptr: *const c_void = if batch_size == 1 {
        (bufs.d_h_f16 as *const u8).add(h * 2) as *const c_void
    } else {
        let seq_mask_bytes = k_steps * h * 2;
        for b in 0..batch_size {
            let src =
                (bufs.d_h_f16 as *const u8).add((b * block_size + 1) * h * 2) as *const c_void;
            let dst = (bufs.d_mask as *mut u8).add(b * seq_mask_bytes) as *mut c_void;
            refs.runtime
                .memcpy_d2d_async(dst, src, seq_mask_bytes, refs.stream)?;
        }
        bufs.d_mask as *const c_void
    };

    // 5. Project selector hidden `[M_mask, rank_local]` on GPU — ALWAYS FP16 (Upgrade 5 hard lock).
    gemm_f16_nt(
        refs,
        m_mask,
        selector.rank_local,
        h,
        d_mask_h_ptr,
        selector.hidden_projection.as_ptr(),
        bufs.d_h_sel,
    )?;

    // Quantize `d_mask_h_ptr` when `lm_head_tp` selects W8A8 Tensor Core dispatch:
    // - `Int8Group128`: `m_mask > 8 || decode_w8a8`
    // - `W8A16`: keeps `m_mask <= 8` (`C=1, K=7 -> m_mask=7`) strictly on exact `int8_gemv_w8a16_group128`;
    //   for `m_mask > 8` (`C=2..4 -> m_mask=14..28`), upgrades to Humming `m8n8k16` IMMA Tensor Core!
    let use_lm_w8a8 = shared_lm_head
        .is_some_and(|lm| should_use_lm_head_w8a8_tc(lm, m_mask, h, decode_w8a8));
    if use_lm_w8a8 {
        refs.aot.quantize_dynamic_group128_fp16_to_int8(
            d_mask_h_ptr,
            bufs.d_act_q,
            bufs.d_act_s,
            m_mask as i32,
            h as i32,
            refs.stream.raw(),
        )?;
    }

    // 6. Shared `lm_head_tp` (Muse NVFP4, Qwen4 `W8A16` default, optional `W8A8`, or `Fp16`) + GPU `topk_vocab_fp16`.
    let lm_chunk = m_mask.min(DFLASH2_LM_HEAD_CHUNK_ROWS).max(1);
    let h_groups = h / INT8_GROUP_SIZE;
    let mut row_off = 0usize;
    while row_off < m_mask {
        let cr = (m_mask - row_off).min(lm_chunk);
        let h_chunk_ptr = (d_mask_h_ptr as *const u8).add(row_off * h * 2) as *const c_void;
        let out_off = row_off * eff_top_k;
        if let Some(SharedTargetLmHead::Nvfp4 {
            repacked_addr,
            scale_addr,
            scale2_addr,
            locks_addr,
            num_sms: lm_sms,
        }) = shared_target_lm_head
        {
            let lm_locks = if *locks_addr != 0 {
                *locks_addr as *mut i32
            } else {
                humming_locks
            };
            dflash2_dispatch_nvfp4_humming(
                refs,
                (*lm_sms).max(num_sms),
                lm_locks,
                cr,
                vocab_local,
                h,
                h_chunk_ptr,
                *repacked_addr as *const c_void,
                *scale_addr as *const c_void,
                *scale2_addr as *const c_void,
                bufs.d_lm_logits,
            )?;
        } else if let Some(lm) = shared_lm_head {
            match lm.mode {
                LmHeadQuantMode::W8A16 | LmHeadQuantMode::Int8Group128 => {
                    if use_lm_w8a8 {
                        let q_chunk = bufs.d_act_q.add(row_off * h) as *const i8;
                        let s_chunk = bufs.d_act_s.add(row_off * h_groups) as *const f32;
                        dispatch_w8a8_int8_weight(
                            refs.aot,
                            refs.stream,
                            num_sms,
                            humming_locks,
                            cr,
                            vocab_local,
                            h,
                            q_chunk,
                            s_chunk,
                            &lm.weight,
                            bufs.d_lm_logits,
                        )?;
                    } else {
                        refs.aot.int8_gemv_w8a16_group128(
                            h_chunk_ptr,
                            lm.weight.qweight_flat.as_ptr() as *const i8,
                            lm.weight.w_scale.as_ptr() as *const f32,
                            bufs.d_lm_logits,
                            cr as i32,
                            vocab_local as i32,
                            h as i32,
                            i32::from(lm.weight.bs_is_humming_layout),
                            refs.stream.raw(),
                        )?;
                    }
                }
                LmHeadQuantMode::Fp16 => {
                    gemm_f16_nt(
                        refs,
                        cr,
                        vocab_local,
                        h,
                        h_chunk_ptr,
                        refs.lm_head_tp,
                        bufs.d_lm_logits,
                    )?;
                }
            }
        } else {
            gemm_f16_nt(
                refs,
                cr,
                vocab_local,
                h,
                h_chunk_ptr,
                refs.lm_head_tp,
                bufs.d_lm_logits,
            )?;
        }
        refs.aot.topk_vocab_fp16(
            bufs.d_lm_logits as *const c_void,
            bufs.d_topk_ids.add(out_off),
            bufs.d_topk_vals.add(out_off),
            cr as i32,
            vocab_local as i32,
            refs.vocab_start as i32,
            eff_top_k as i32,
            refs.stream.raw(),
        )?;
        row_off += cr;
    }

    Ok(())
}

/// W3-B active `sm75_aot.h §11s` `sm75_p2p_spec_selector_graph`:
/// Executes in-graph P2P AllGather(top16) + AllReduce(edges) + GPU greedy/Viterbi selection,
/// eliminating Sync #1, both CPU TP barriers, and host-side edge D2H in `finish_topk_and_all_edges`.
#[inline]
#[allow(clippy::too_many_arguments)]
fn try_p2p_spec_selector_graph_w3b(
    refs: &SpecRuntimeRefs<'_>,
    cfg: &DFlash2DraftConfig,
    selector: &DFlash2CandidateSelectorWeights,
    staging: &mut DFlash2PinnedStaging,
    dma_guard: &mut StreamSyncOnDrop<'_>,
    bonus_tokens: &[u32],
    batch_size: usize,
    k_steps: usize,
    top_k: usize,
    eff_top_k: usize,
    off_topk_vals_elems: usize,
    d_h_sel: *const c_void,
    d_topk_packed: *const c_void,
    d_edge_in: *mut c_void,
    d_edge_out: *mut c_void,
) -> Result<Option<Vec<Vec<u32>>>> {
    let ws = refs.world_size.max(1) as usize;
    if refs.runtime.backend() != CudaBackend::RealCuda
        || !refs.aot.has_p2p_spec_selector_graph()
        || batch_size == 0
        || k_steps == 0
        || k_steps > 16
        || top_k == 0
        || top_k > 16
        || eff_top_k == 0
        || eff_top_k > 16
        || ws > 8
    {
        return Ok(None);
    }

    let m_mask = batch_size * k_steps;
    let rows_per_seq = 1 + k_steps.saturating_sub(1) * top_k;
    let total_edges = batch_size * rows_per_seq * top_k;
    let (peer_buf_ptrs, peer_flag_ptrs, local_staging, local_flags, epoch_ptr) = if ws > 1 {
        let Some(p2p) = refs.p2p_buffers else {
            return Ok(None);
        };
        let need_u64_fp16 = ((m_mask * eff_top_k + 1) & !1) * 4;
        let need_f32_fp16 = ((total_edges + 3) & !3) * 2;
        if !p2p.peers_initialized || p2p.max_elems < need_u64_fp16.max(need_f32_fp16) {
            return Ok(None);
        }
        (
            p2p.peer_buf_ptrs.as_ptr() as *const u64,
            p2p.peer_flag_ptrs.as_ptr() as *const u64,
            p2p.local_staging.raw_mut_ptr(),
            p2p.local_flags.raw_mut_ptr() as *mut u32,
            p2p.epoch.raw_mut_ptr() as *mut u64,
        )
    } else {
        (
            std::ptr::null(),
            std::ptr::null(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
        )
    };

    let anchor_bytes = batch_size * 4;
    let draft_out_bytes = m_mask * 4;
    ensure_pinned_bytes(&staging.runtime, &mut staging.edge_in, anchor_bytes)?;
    ensure_pinned_bytes(&staging.runtime, &mut staging.edge_out, draft_out_bytes)?;
    {
        let h_anchors: &mut [i32] =
            bytemuck::cast_slice_mut(&mut staging.edge_in.as_mut_slice()[..anchor_bytes]);
        for b in 0..batch_size {
            h_anchors[b] = bonus_tokens[b] as i32;
        }
    }

    let off_cands_i32 = align4(batch_size);
    let off_drafts_i32 = off_cands_i32 + align4(m_mask * top_k);
    let path_mode: i32 = env_dflash2_viterbi_path_mode();
    let logit_softcap = cfg.final_logit_softcapping.unwrap_or(0.0f32);

    unsafe {
        dma_guard.arm();
        refs.runtime.memcpy_h2d_async(
            d_edge_in,
            &staging.edge_in.as_slice()[..anchor_bytes],
            refs.stream,
        )?;
        let d_anchor_ids = d_edge_in as *const i32;
        let d_out_cand_ids = (d_edge_in as *mut i32).add(off_cands_i32);
        let d_out_draft_tokens = (d_edge_in as *mut i32).add(off_drafts_i32);
        let d_local_topk_ids = d_topk_packed as *const i32;
        let d_local_topk_vals = (d_topk_packed as *const f32).add(off_topk_vals_elems);

        match refs.aot.p2p_spec_selector_graph(
            d_anchor_ids,
            d_local_topk_ids,
            d_local_topk_vals,
            d_h_sel,
            selector.predecessor_codebook.as_ptr(),
            selector.successor_codebook.as_ptr(),
            d_out_draft_tokens,
            d_out_cand_ids,
            d_edge_out as *mut f32,
            peer_buf_ptrs,
            peer_flag_ptrs,
            local_staging,
            local_flags,
            epoch_ptr,
            batch_size as i32,
            k_steps as i32,
            top_k as i32,
            eff_top_k as i32,
            selector.rank_local as i32,
            selector.codebook_vocab as i32,
            cfg.output_multiplier,
            logit_softcap,
            path_mode,
            ws as i32,
            refs.rank as i32,
            refs.stream.raw(),
        ) {
            Ok(()) => {}
            Err(Sm75Error::AotKernel {
                status: SM75_ERR_UNSUPPORTED,
                ..
            }) => {
                refs.stream.synchronize()?;
                dma_guard.disarm();
                return Ok(None);
            }
            Err(err) => return Err(err),
        }

        refs.runtime.memcpy_d2h_async(
            &mut staging.edge_out.as_mut_slice()[..draft_out_bytes],
            d_out_draft_tokens as *const c_void,
            refs.stream,
        )?;
    }
    refs.stream.synchronize()?;
    dma_guard.disarm();

    let h_drafts: &[i32] =
        bytemuck::cast_slice(&staging.edge_out.as_slice()[..draft_out_bytes]);
    let mut chosen: Vec<Vec<u32>> = vec![vec![0u32; k_steps]; batch_size];
    for b in 0..batch_size {
        for step in 0..k_steps {
            chosen[b][step] = h_drafts[b * k_steps + step].max(0) as u32;
        }
    }
    Ok(Some(chosen))
}

/// Select `K` Markov-conditioned draft tokens per sequence from globally merged candidate IDs,
/// unary scores, and global transition edges:
/// - For greedy sequences (`temperature <= 1e-5` or no sampling context): exact argmax Markov walk.
/// - For stochastic sequences (`temperature > 1e-5`): computes normalized temperature-scaled `q_T`
///   (applying `temperature`, `top_k`, `min_p`, `top_p`), deterministically samples each draft token
///   with `splitmix64` (identical across TP ranks), conditions the next Markov edge on the sampled
///   candidate, and returns cached `q_T` distributions for Leviathan et al. lossless verification.
fn select_draft_paths_with_sampling(
    cand_ids: &[i32],
    unary_logits: &[f32],
    edge_global: &[f32],
    batch_size: usize,
    k_steps: usize,
    top_k: usize,
    sampling_ctx: Option<DFlash2SamplingBatch<'_>>,
) -> (Vec<Vec<u32>>, Vec<Option<CachedDFlash2DraftDist>>) {
    let rows_per_seq = 1 + k_steps.saturating_sub(1) * top_k;
    let mut chosen: Vec<Vec<u32>> = vec![vec![0u32; k_steps]; batch_size];
    let mut cached: Vec<Option<CachedDFlash2DraftDist>> = vec![None; batch_size];
    let step_id = sampling_ctx.map_or(0, |sb| sb.step_id);

    for b in 0..batch_size {
        let sp_opt = sampling_ctx.and_then(|sb| sb.sampling.get(b).copied());
        let seq_id = sampling_ctx
            .and_then(|sb| sb.seq_ids.get(b).copied())
            .unwrap_or(0);
        let is_stochastic = sp_opt.is_some_and(|sp| sp.temperature > 1e-5);

        if !is_stochastic {
            let mut prev_c = 0usize;
            for step in 0..k_steps {
                let u_base = (b * k_steps + step) * top_k;
                let row_in_seq = if step == 0 {
                    0
                } else {
                    1 + (step - 1) * top_k + prev_c
                };
                let e_base = (b * rows_per_seq + row_in_seq) * top_k;
                let mut best_c = 0usize;
                let mut best_score = f32::NEG_INFINITY;
                for c in 0..top_k {
                    if cand_ids[u_base + c] < 0 {
                        continue;
                    }
                    let score = unary_logits[u_base + c] + edge_global[e_base + c];
                    if !score.is_nan() && score > best_score {
                        best_score = score;
                        best_c = c;
                    }
                }
                chosen[b][step] = cand_ids[u_base + best_c].max(0) as u32;
                prev_c = best_c;
            }
            continue;
        }

        let sp = sp_opt.expect("checked stochastic");
        let mut prev_c = 0usize;
        let mut step_dists: Vec<Vec<(u32, f32)>> = Vec::with_capacity(k_steps);
        let mut cands_with_idx: Vec<(u32, f32, usize)> = Vec::with_capacity(top_k);
        let mut cand_pairs: Vec<(u32, f32)> = Vec::with_capacity(top_k);
        for step in 0..k_steps {
            let u_base = (b * k_steps + step) * top_k;
            let row_in_seq = if step == 0 {
                0
            } else {
                1 + (step - 1) * top_k + prev_c
            };
            let e_base = (b * rows_per_seq + row_in_seq) * top_k;
            cands_with_idx.clear();
            cand_pairs.clear();
            for c in 0..top_k {
                let cid_i32 = cand_ids[u_base + c];
                if cid_i32 < 0 {
                    continue;
                }
                let score = unary_logits[u_base + c] + edge_global[e_base + c];
                if !score.is_nan() {
                    let cid = cid_i32 as u32;
                    cands_with_idx.push((cid, score, c));
                    cand_pairs.push((cid, score));
                }
            }
            let q_dist = compute_temperature_dist(&cand_pairs, sp);
            let seed = sp
                .seed
                .unwrap_or(0x4446_4C41_5348_3200)
                ^ step_id.wrapping_mul(0x9E37_79B9_7F4A_7C15)
                ^ (seq_id << 32)
                ^ ((step as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9))
                ^ 0xD1B5_4A32_D192_ED03;
            let u = ((splitmix64(seed) >> 40) as f32) / ((1u64 << 24) as f32);
            let chosen_tok = sample_from_prob_dist(&q_dist, u)
                .map(|(tok, _)| tok)
                .unwrap_or_else(|| cand_ids[u_base].max(0) as u32);
            let chosen_c = cands_with_idx
                .iter()
                .find(|&&(id, _, _)| id == chosen_tok)
                .map(|&(_, _, c)| c)
                .unwrap_or(0);
            chosen[b][step] = chosen_tok;
            prev_c = chosen_c;
            step_dists.push(q_dist);
        }
        cached[b] = Some(CachedDFlash2DraftDist {
            seq_id,
            draft_tokens: chosen[b].clone(),
            step_dists,
        });
    }
    (chosen, cached)
}

/// Complete post-draft Top-K D2H (Sync #1), global Top-K merge, 1-launch batched all-edges
/// (Sync #2), TP partial-score sum, and CPU greedy/temperature-matched Markov walk (or
/// single-point W3-B in-graph `sm75_p2p_spec_selector_graph` fast path for greedy).
#[allow(clippy::too_many_arguments)]
fn finish_topk_and_all_edges(
    refs: &SpecRuntimeRefs<'_>,
    cfg: &DFlash2DraftConfig,
    selector: &DFlash2CandidateSelectorWeights,
    staging: &mut DFlash2PinnedStaging,
    dma_guard: &mut StreamSyncOnDrop<'_>,
    bonus_tokens: &[u32],
    batch_size: usize,
    k_steps: usize,
    top_k: usize,
    eff_top_k: usize,
    off_topk_vals_elems: usize,
    total_topk_packed_elems: usize,
    d_h_sel: *const c_void,
    d_topk_packed: *const c_void,
    d_edge_in: *mut c_void,
    d_edge_out: *mut c_void,
    sampling_ctx: Option<DFlash2SamplingBatch<'_>>,
) -> Result<(Vec<Vec<u32>>, Vec<Option<CachedDFlash2DraftDist>>)> {
    let any_stochastic = sampling_ctx.is_some_and(|sb| {
        sb.sampling
            .iter()
            .take(batch_size)
            .any(|sp| sp.temperature > 1e-5)
    });
    if !any_stochastic {
        if let Some(in_graph_chosen) = try_p2p_spec_selector_graph_w3b(
            refs,
            cfg,
            selector,
            staging,
            dma_guard,
            bonus_tokens,
            batch_size,
            k_steps,
            top_k,
            eff_top_k,
            off_topk_vals_elems,
            d_h_sel,
            d_topk_packed,
            d_edge_in,
            d_edge_out,
        )? {
            return Ok((in_graph_chosen, vec![None; batch_size]));
        }
    }
    let m_mask = batch_size * k_steps;
    let topk_elems = m_mask * eff_top_k;
    let total_topk_packed_bytes = total_topk_packed_elems * 4;

    ensure_pinned_bytes(
        &staging.runtime,
        &mut staging.topk_packed,
        total_topk_packed_bytes,
    )?;
    unsafe {
        dma_guard.arm();
        refs.runtime.memcpy_d2h_async(
            &mut staging.topk_packed.as_mut_slice()[..total_topk_packed_bytes],
            d_topk_packed,
            refs.stream,
        )?;
    }
    // Sync #1 of 2: wait for global Top-K candidates (and any prior ctx_meta/draft_meta H2D).
    refs.stream.synchronize()?;
    dma_guard.disarm();

    let packed_bytes = &staging.topk_packed.as_slice()[..total_topk_packed_bytes];
    let local_ids_i32: &[i32] = bytemuck::cast_slice(&packed_bytes[..topk_elems * 4]);
    let local_vals: &[f32] =
        bytemuck::cast_slice(&packed_bytes[off_topk_vals_elems * 4..total_topk_packed_bytes]);
    let local_ids_u32: Vec<u32> = local_ids_i32.iter().map(|&id| id.max(0) as u32).collect();
    let (cand_ids_u32, mut unary_logits) = refs.tp_sync.merge_vocab_topk_batch(
        refs.rank,
        &local_ids_u32,
        local_vals,
        m_mask,
        top_k,
    );

    // Apply `output_multiplier` and optional `final_logit_softcapping` matching `qwen3_dflash2.py`.
    let out_mult = cfg.output_multiplier;
    for v in &mut unary_logits {
        let mut s = *v * out_mult;
        if let Some(cap) = cfg.final_logit_softcapping {
            s = (s / cap).tanh() * cap;
        }
        *v = s;
    }

    // 1-Launch Batched All-Edges Kernel + 1 Pinned D2H + Sync #2 + Fast CPU Greedy Walk.
    let rows_per_seq = 1 + (k_steps - 1) * top_k;
    let total_edge_elems = batch_size * rows_per_seq * top_k;
    let total_edge_bytes = total_edge_elems * 4;
    let off_cands_i32 = align4(batch_size);
    let total_edge_in_i32 = off_cands_i32 + m_mask * top_k;
    let total_edge_in_bytes = total_edge_in_i32 * 4;

    ensure_pinned_bytes(&staging.runtime, &mut staging.edge_in, total_edge_in_bytes)?;
    ensure_pinned_bytes(&staging.runtime, &mut staging.edge_out, total_edge_bytes)?;
    {
        let edge_in_i32: &mut [i32] =
            bytemuck::cast_slice_mut(&mut staging.edge_in.as_mut_slice()[..total_edge_in_bytes]);
        for b in 0..batch_size {
            edge_in_i32[b] = bonus_tokens[b] as i32;
        }
        for (i, &cid) in cand_ids_u32.iter().take(m_mask * top_k).enumerate() {
            edge_in_i32[off_cands_i32 + i] = cid as i32;
        }
    }

    unsafe {
        dma_guard.arm();
        refs.runtime.memcpy_h2d_async(
            d_edge_in,
            &staging.edge_in.as_slice()[..total_edge_in_bytes],
            refs.stream,
        )?;
        let d_anchor_ptr = d_edge_in as *const i32;
        let d_cands_ptr = d_anchor_ptr.add(off_cands_i32);
        refs.aot.dflash2_all_edges_partial_f32(
            d_anchor_ptr,
            d_cands_ptr,
            d_h_sel,
            selector.predecessor_codebook.as_ptr(),
            selector.successor_codebook.as_ptr(),
            d_edge_out as *mut f32,
            batch_size as i32,
            k_steps as i32,
            top_k as i32,
            selector.rank_local as i32,
            selector.codebook_vocab as i32,
            refs.stream.raw(),
        )?;
        refs.runtime.memcpy_d2h_async(
            &mut staging.edge_out.as_mut_slice()[..total_edge_bytes],
            d_edge_out as *const c_void,
            refs.stream,
        )?;
    }
    // Sync #2 of 2: wait for all K steps' transition edge partial scores.
    refs.stream.synchronize()?;
    dma_guard.disarm();

    let local_edges: &[f32] =
        bytemuck::cast_slice(&staging.edge_out.as_slice()[..total_edge_bytes]);
    let edge_global = refs.tp_sync.sum_f32_slice(refs.rank, local_edges);

    let cand_ids_i32: Vec<i32> = cand_ids_u32
        .iter()
        .take(m_mask * top_k)
        .map(|&id| id as i32)
        .collect();
    Ok(select_draft_paths_with_sampling(
        &cand_ids_i32,
        &unary_logits,
        &edge_global,
        batch_size,
        k_steps,
        top_k,
        sampling_ctx,
    ))
}

/// Real GPU worker-colocated DFlash2 speculative drafter supporting both
/// `RadixArk/Qwen4-35B-A3B-Dflash2` (BF16/INT8 `block_size=8`) and
/// `meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant` (`W4A16_NVFP4`, `block_size=16`,
/// 5-layer SWA-2048, adaptive draft width & SWA/Paged rollback).
pub struct Qwen4DFlash2GpuDrafter {
    runtime: Arc<CudaRuntime>,
    cfg: DFlash2DraftConfig,
    num_spec_tokens: usize,
    fc_in_dim: usize,
    q_heads_local: usize,
    kv_heads_local: usize,
    inter_local: usize,
    rotary_dim: i32,
    max_seq_slots: usize,
    use_sm75_transport: bool,
    graph_enabled: bool,
    mlp_accum_limit: f32,
    dense_quant: DenseQuantMode,
    lm_head_quant: LmHeadQuantMode,
    decode_w8a8: bool,
    num_sms: u32,
    need_w8a8_scratch: bool,
    has_any_nvfp4: bool,
    has_nvfp4_qkv: bool,
    quant_summary: Int8QuantSummary,
    // Lightweight per-key thread-local CUDA Graph records + single `pr/07` shared workspaces
    // (declared BEFORE workspaces & GPU weights/KV rings so every `cudaGraphExec_t` is
    // destroyed before any referenced `DeviceBuffer` is freed).
    ctx_graph_records: BTreeMap<usize, DFlash2CtxGraphRecord>,
    draft_graph_records: BTreeMap<(usize, usize), DFlash2DraftGraphRecord>,
    ctx_workspace: Option<DFlash2SharedCtxWorkspace>,
    draft_workspace: Option<DFlash2SharedDraftWorkspace>,
    device_chain: DeviceChainVerifyState,
    // Static Humming Stream-K locks (256 KiB zeroed when W8A8/NVFP4 active) + 3-way QKV gather table
    humming_locks: DeviceBuffer,
    qkv_split_tbl: FusedSplit3Table,
    // GPU weights
    fc_weight: DFlash2LinearWeight,       // FP16, INT8 Group128, or W4A16_NVFP4 [H, fc_in_dim] (replicated)
    hidden_norm: DeviceBuffer,            // FP16 [H]
    final_norm: DeviceBuffer,             // FP16 [H]
    mask_embedding: Option<DeviceBuffer>, // optional FP16 [H]
    layers: Vec<DFlash2LayerWeights>,
    selector: DFlash2CandidateSelectorWeights,
    shared_lm_head_int8: Option<SharedLmHeadInt8>,
    shared_target_lm_head: Option<SharedTargetLmHead>,
    shared_nvfp4_embed: Option<SharedTargetNvfp4Embed>,
    // 5-layer SWA Context KV Ring Pool
    kv_rings: Vec<DFlash2KvRingLayer>,
    ctx_lens: Vec<u32>,
    // Adaptive draft-width controller (`spec_adaptive` / `SM75_DFLASH_ADAPTIVE=1` default)
    adaptive_enabled: bool,
    adaptive_slots: Vec<AdaptiveDraftSlotState>,
    // Cached temperature-matched draft distributions `q_T` per slot for lossless verification
    last_draft_dists: Vec<Option<CachedDFlash2DraftDist>>,
    // Persistent page-locked staging buffers + async `ctx_kv_graph` overlap tracking
    staging: DFlash2PinnedStaging,
    ctx_meta_ev: CudaEvent,
    ctx_meta_in_flight: bool,
    pending_async_ctx: Vec<(u32, u32, usize)>, // (seq_slot, base_pos, covered_rows)
    weights_vram_bytes: u64,
}

impl std::fmt::Debug for Qwen4DFlash2GpuDrafter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let ctx_replays: u64 = self
            .ctx_graph_records
            .values()
            .map(|r| r.graph.try_lock().map(|g| g.total_replays()).unwrap_or(0))
            .sum();
        let draft_replays: u64 = self
            .draft_graph_records
            .values()
            .map(|r| r.graph.try_lock().map(|g| g.total_replays()).unwrap_or(0))
            .sum();
        f.debug_struct("Qwen4DFlash2GpuDrafter")
            .field("hidden_size", &self.cfg.hidden_size)
            .field("num_layers", &self.layers.len())
            .field("block_size", &self.cfg.block_size)
            .field("num_spec_tokens", &self.num_spec_tokens)
            .field("is_causal", &self.cfg.is_causal)
            .field("is_neox_style", &self.cfg.is_neox_style)
            .field("attention_value_scale", &self.cfg.attention_value_scale)
            .field("use_sm75_transport", &self.use_sm75_transport)
            .field("dense_quant", &self.dense_quant)
            .field("lm_head_quant", &self.lm_head_quant)
            .field("decode_w8a8", &self.decode_w8a8)
            .field("has_any_nvfp4", &self.has_any_nvfp4)
            .field("shared_lm_head_int8", &self.shared_lm_head_int8.is_some())
            .field("shared_target_lm_head", &self.shared_target_lm_head.is_some())
            .field("shared_nvfp4_embed", &self.shared_nvfp4_embed.is_some())
            .field("adaptive_enabled", &self.adaptive_enabled)
            .field("quantized_tensors", &self.quant_summary.quantized_tensors)
            .field("graph_enabled", &self.graph_enabled)
            .field("ctx_graph_replays", &ctx_replays)
            .field("draft_graph_replays", &draft_replays)
            .field("q_heads_local", &self.q_heads_local)
            .field("kv_heads_local", &self.kv_heads_local)
            .field("selector_rank_local", &self.selector.rank_local)
            .field("sliding_window", &self.cfg.sliding_window)
            .field("max_seq_slots", &self.max_seq_slots)
            .field("weights_vram_mib", &(self.weights_vram_bytes / (1024 * 1024)))
            .finish()
    }
}

/// Check whether `weight_name` is stored as checkpoint-native ModelOpt NVFP4 (`U8` + `weight_scale_2`).
#[inline]
fn has_nvfp4_weight(inspector: &RealCheckpointInspector, weight_name: &str) -> bool {
    let stem = weight_name.strip_suffix(".weight").unwrap_or(weight_name);
    inspector.has_tensor(&format!("{stem}.weight_scale_2"))
        && inspector
            .tensor_meta(weight_name)
            .is_some_and(|m| m.dtype == SafeDType::U8)
}

/// Rescale FP8 E4M3FN group-16 scales for 3-way fused `qkv_proj = [q_proj, k_proj, v_proj]`
/// onto one common tensor-level FP32 `s2_fused = max(|q_s2|, |k_s2|, |v_s2|, 1e-30)`.
fn fuse_nvfp4_qkv_scales(
    q_scale: &[u8],
    q_s2: f32,
    k_scale: &[u8],
    k_s2: f32,
    v_scale: &[u8],
    v_s2: f32,
) -> (Vec<u8>, f32) {
    let s2_fused = q_s2.abs().max(k_s2.abs()).max(v_s2.abs()).max(1e-30);
    let mut fused = Vec::with_capacity(q_scale.len() + k_scale.len() + v_scale.len());
    for (sl, s2) in [(q_scale, q_s2), (k_scale, k_s2), (v_scale, v_s2)] {
        let ratio = s2 / s2_fused;
        if (ratio - 1.0).abs() < 1e-7 {
            fused.extend_from_slice(sl);
        } else {
            for &b in sl {
                fused.push(f32_to_fp8_e4m3fn(fp8_e4m3fn_to_f32(b) * ratio));
            }
        }
    }
    (fused, s2_fused)
}

/// Repack packed NVFP4 U8 bytes into SM75 Humming layout on `RealCuda` when `aot` is present,
/// or upload directly on `MockCpu` / unit tests.
fn repack_or_upload_nvfp4(
    runtime: &Arc<CudaRuntime>,
    aot: Option<&Sm75AotLibrary>,
    stream: &CudaStream,
    packed_bytes: &[u8],
    shape_n: usize,
    shape_k: usize,
) -> Result<DeviceBuffer> {
    if runtime.backend() == CudaBackend::RealCuda {
        if let Some(lib) = aot {
            let d_src = upload_bytes(runtime, packed_bytes)?;
            let d_repacked = runtime.alloc_device(packed_bytes.len().max(16))?;
            let rargs = Sm75HummingRepackArgs {
                src_weight: d_src.as_ptr(),
                dst_repacked: d_repacked.raw_mut_ptr(),
                num_experts: 1,
                shape_n: shape_n as i32,
                shape_k: shape_k as i32,
                weight_bits: 4,
            };
            unsafe {
                lib.humming_repack_weight(&rargs, stream.raw())?;
            }
            stream.synchronize()?;
            return Ok(d_repacked);
        }
    }
    upload_bytes(runtime, packed_bytes)
}

#[allow(clippy::too_many_arguments)]
fn load_dflash2_nvfp4_row_sharded(
    inspector: &RealCheckpointInspector,
    runtime: &Arc<CudaRuntime>,
    aot: Option<&Sm75AotLibrary>,
    stream: &CudaStream,
    weight_name: &str,
    row_start: usize,
    row_end: usize,
) -> Result<DFlash2LinearWeight> {
    let bundle = inspector.read_nvfp4_linear_bundle(weight_name)?;
    let local_n = row_end.saturating_sub(row_start);
    let shape_k = bundle.shape_k;
    let k_bytes = shape_k / 2;
    let num_groups_k = shape_k / 16;
    if local_n == 0 || local_n % 64 != 0 || row_start % 64 != 0 || row_end > bundle.shape_n {
        return Err(Sm75Error::InvalidConfig(format!(
            "DFlash2 NVFP4 row slice [{row_start}..{row_end}) for '{weight_name}' (N={}) must be 64-aligned",
            bundle.shape_n
        )));
    }
    let w_slice = &bundle.weight_packed[row_start * k_bytes..row_end * k_bytes];
    let mut s_slice = Vec::with_capacity(num_groups_k * local_n);
    for g in 0..num_groups_k {
        let base = g * bundle.shape_n;
        s_slice.extend_from_slice(&bundle.weight_scale_humming[base + row_start..base + row_end]);
    }
    let repacked = repack_or_upload_nvfp4(runtime, aot, stream, w_slice, local_n, shape_k)?;
    Ok(DFlash2LinearWeight::Nvfp4 {
        repacked,
        scale: upload_bytes(runtime, &s_slice)?,
        scale2: upload_f32(runtime, &[bundle.weight_scale_2])?,
        shape_n: local_n,
        shape_k,
    })
}

#[allow(clippy::too_many_arguments)]
fn load_dflash2_nvfp4_col_sharded(
    inspector: &RealCheckpointInspector,
    runtime: &Arc<CudaRuntime>,
    aot: Option<&Sm75AotLibrary>,
    stream: &CudaStream,
    weight_name: &str,
    col_start: usize,
    col_end: usize,
) -> Result<DFlash2LinearWeight> {
    let bundle = inspector.read_nvfp4_linear_bundle(weight_name)?;
    let shape_n = bundle.shape_n;
    let local_k = col_end.saturating_sub(col_start);
    if local_k == 0 || col_start % 16 != 0 || local_k % 16 != 0 || col_end > bundle.shape_k {
        return Err(Sm75Error::InvalidConfig(format!(
            "DFlash2 NVFP4 col slice [{col_start}..{col_end}) for '{weight_name}' (K={}) must be 16-aligned",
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
            w_sl.extend_from_slice(
                &bundle.weight_packed[r * full_k_bytes + b0..r * full_k_bytes + b1],
            );
        }
    }
    let g0 = col_start / 16;
    let g1 = col_end / 16;
    let s_sl = &bundle.weight_scale_humming[g0 * shape_n..g1 * shape_n];
    let repacked = repack_or_upload_nvfp4(runtime, aot, stream, &w_sl, shape_n, local_k)?;
    Ok(DFlash2LinearWeight::Nvfp4 {
        repacked,
        scale: upload_bytes(runtime, s_sl)?,
        scale2: upload_f32(runtime, &[bundle.weight_scale_2])?,
        shape_n,
        shape_k: local_k,
    })
}

#[allow(clippy::too_many_arguments)]
fn load_dflash2_nvfp4_fused_qkv(
    inspector: &RealCheckpointInspector,
    runtime: &Arc<CudaRuntime>,
    aot: Option<&Sm75AotLibrary>,
    stream: &CudaStream,
    q_name: &str,
    k_name: &str,
    v_name: &str,
    q_range: (usize, usize),
    kv_range: (usize, usize),
) -> Result<DFlash2LinearWeight> {
    let qb = inspector.read_nvfp4_linear_bundle(q_name)?;
    let kb = inspector.read_nvfp4_linear_bundle(k_name)?;
    let vb = inspector.read_nvfp4_linear_bundle(v_name)?;
    if qb.shape_k != kb.shape_k || kb.shape_k != vb.shape_k {
        return Err(Sm75Error::InvalidConfig(format!(
            "DFlash2 NVFP4 QKV K mismatch: q={}, k={}, v={}",
            qb.shape_k, kb.shape_k, vb.shape_k
        )));
    }
    let shape_k = qb.shape_k;
    let k_bytes = shape_k / 2;
    let num_groups_k = shape_k / 16;
    let q_n = q_range.1.saturating_sub(q_range.0);
    let kv_n = kv_range.1.saturating_sub(kv_range.0);
    let qkv_n = q_n + 2 * kv_n;
    if qkv_n == 0 || qkv_n % 64 != 0 {
        return Err(Sm75Error::InvalidConfig(format!(
            "DFlash2 NVFP4 fused QKV N={qkv_n} must be 64-aligned"
        )));
    }

    let q_stem = q_name.strip_suffix(".weight").unwrap_or(q_name);
    let k_stem = k_name.strip_suffix(".weight").unwrap_or(k_name);
    let v_stem = v_name.strip_suffix(".weight").unwrap_or(v_name);
    let (qs_raw, _) = inspector.read_tensor_bytes(&format!("{q_stem}.weight_scale"))?;
    let (ks_raw, _) = inspector.read_tensor_bytes(&format!("{k_stem}.weight_scale"))?;
    let (vs_raw, _) = inspector.read_tensor_bytes(&format!("{v_stem}.weight_scale"))?;

    let mut w_cat = Vec::with_capacity(qkv_n * k_bytes);
    w_cat.extend_from_slice(&qb.weight_packed[q_range.0 * k_bytes..q_range.1 * k_bytes]);
    w_cat.extend_from_slice(&kb.weight_packed[kv_range.0 * k_bytes..kv_range.1 * k_bytes]);
    w_cat.extend_from_slice(&vb.weight_packed[kv_range.0 * k_bytes..kv_range.1 * k_bytes]);

    let qs_sl = &qs_raw[q_range.0 * num_groups_k..q_range.1 * num_groups_k];
    let ks_sl = &ks_raw[kv_range.0 * num_groups_k..kv_range.1 * num_groups_k];
    let vs_sl = &vs_raw[kv_range.0 * num_groups_k..kv_range.1 * num_groups_k];
    let (s_cat_raw, s2_fused) = fuse_nvfp4_qkv_scales(
        qs_sl,
        qb.weight_scale_2,
        ks_sl,
        kb.weight_scale_2,
        vs_sl,
        vb.weight_scale_2,
    );
    let s_humming = transform_humming_nvfp4_weight_scale(&s_cat_raw, qkv_n, num_groups_k)?;
    let repacked = repack_or_upload_nvfp4(runtime, aot, stream, &w_cat, qkv_n, shape_k)?;
    Ok(DFlash2LinearWeight::Nvfp4 {
        repacked,
        scale: upload_bytes(runtime, &s_humming)?,
        scale2: upload_f32(runtime, &[s2_fused])?,
        shape_n: qkv_n,
        shape_k,
    })
}

#[allow(clippy::too_many_arguments)]
fn load_dflash2_nvfp4_fused_gate_up(
    inspector: &RealCheckpointInspector,
    runtime: &Arc<CudaRuntime>,
    aot: Option<&Sm75AotLibrary>,
    stream: &CudaStream,
    gate_name: &str,
    up_name: &str,
    row_start: usize,
    row_end: usize,
) -> Result<DFlash2LinearWeight> {
    let gb = inspector.read_nvfp4_linear_bundle(gate_name)?;
    let ub = inspector.read_nvfp4_linear_bundle(up_name)?;
    if gb.shape_n != ub.shape_n || gb.shape_k != ub.shape_k {
        return Err(Sm75Error::InvalidConfig(format!(
            "DFlash2 NVFP4 gate/up shape mismatch: [{},{}] vs [{},{}]",
            gb.shape_n, gb.shape_k, ub.shape_n, ub.shape_k
        )));
    }
    let local_n = row_end.saturating_sub(row_start);
    let shape_k = gb.shape_k;
    let k_bytes = shape_k / 2;
    let num_groups_k = shape_k / 16;
    if local_n == 0 || (2 * local_n) % 64 != 0 || row_end > gb.shape_n {
        return Err(Sm75Error::InvalidConfig(format!(
            "DFlash2 NVFP4 gate_up row slice [{row_start}..{row_end}) incompatible with N={}",
            gb.shape_n
        )));
    }
    let g_stem = gate_name.strip_suffix(".weight").unwrap_or(gate_name);
    let u_stem = up_name.strip_suffix(".weight").unwrap_or(up_name);
    let (gs_raw, _) = inspector.read_tensor_bytes(&format!("{g_stem}.weight_scale"))?;
    let (us_raw, _) = inspector.read_tensor_bytes(&format!("{u_stem}.weight_scale"))?;

    let mut w_cat = Vec::with_capacity(2 * local_n * k_bytes);
    w_cat.extend_from_slice(&gb.weight_packed[row_start * k_bytes..row_end * k_bytes]);
    w_cat.extend_from_slice(&ub.weight_packed[row_start * k_bytes..row_end * k_bytes]);

    let gs_sl = &gs_raw[row_start * num_groups_k..row_end * num_groups_k];
    let us_sl = &us_raw[row_start * num_groups_k..row_end * num_groups_k];
    let (s_cat_raw, s2_fused) =
        fuse_nvfp4_w13_scales(gs_sl, gb.weight_scale_2, us_sl, ub.weight_scale_2);
    let s_humming = transform_humming_nvfp4_weight_scale(&s_cat_raw, 2 * local_n, num_groups_k)?;
    let repacked = repack_or_upload_nvfp4(runtime, aot, stream, &w_cat, 2 * local_n, shape_k)?;
    Ok(DFlash2LinearWeight::Nvfp4 {
        repacked,
        scale: upload_bytes(runtime, &s_humming)?,
        scale2: upload_f32(runtime, &[s2_fused])?,
        shape_n: 2 * local_n,
        shape_k,
    })
}

#[allow(clippy::too_many_arguments)]
fn load_dflash2_nvfp4_presplit_gate_up(
    inspector: &RealCheckpointInspector,
    runtime: &Arc<CudaRuntime>,
    aot: Option<&Sm75AotLibrary>,
    stream: &CudaStream,
    gu_name: &str,
    inter_full: usize,
    row_start: usize,
    row_end: usize,
) -> Result<DFlash2LinearWeight> {
    let b = inspector.read_nvfp4_linear_bundle(gu_name)?;
    let local_n = row_end.saturating_sub(row_start);
    let shape_k = b.shape_k;
    let k_bytes = shape_k / 2;
    let num_groups_k = shape_k / 16;
    if local_n == 0 || (2 * local_n) % 64 != 0 || inter_full + row_end > b.shape_n {
        return Err(Sm75Error::InvalidConfig(format!(
            "DFlash2 NVFP4 fused gate_up_proj slice [{row_start}..{row_end}) out of bounds for N={}",
            b.shape_n
        )));
    }
    let stem = gu_name.strip_suffix(".weight").unwrap_or(gu_name);
    let (s_raw, _) = inspector.read_tensor_bytes(&format!("{stem}.weight_scale"))?;
    let mut w_cat = Vec::with_capacity(2 * local_n * k_bytes);
    w_cat.extend_from_slice(&b.weight_packed[row_start * k_bytes..row_end * k_bytes]);
    w_cat.extend_from_slice(
        &b.weight_packed[(inter_full + row_start) * k_bytes..(inter_full + row_end) * k_bytes],
    );
    let mut s_cat = Vec::with_capacity(2 * local_n * num_groups_k);
    s_cat.extend_from_slice(&s_raw[row_start * num_groups_k..row_end * num_groups_k]);
    s_cat.extend_from_slice(
        &s_raw[(inter_full + row_start) * num_groups_k..(inter_full + row_end) * num_groups_k],
    );
    let s_humming = transform_humming_nvfp4_weight_scale(&s_cat, 2 * local_n, num_groups_k)?;
    let repacked = repack_or_upload_nvfp4(runtime, aot, stream, &w_cat, 2 * local_n, shape_k)?;
    Ok(DFlash2LinearWeight::Nvfp4 {
        repacked,
        scale: upload_bytes(runtime, &s_humming)?,
        scale2: upload_f32(runtime, &[b.weight_scale_2])?,
        shape_n: 2 * local_n,
        shape_k,
    })
}

#[allow(clippy::too_many_arguments)]
fn load_conv_weights(
    inspector: &RealCheckpointInspector,
    runtime: &Arc<CudaRuntime>,
    prefix: &str,
    hidden_size: usize,
    taps: usize,
    num_groups: usize,
    dense_quant: DenseQuantMode,
    exclude_quant: bool,
    int8_sqnr_min_db: f32,
    has_humming_int8: bool,
    rank: u32,
    quant_summary: &mut Int8QuantSummary,
) -> Result<DFlash2ConvWeights> {
    let base_name = resolve_required(
        inspector,
        &[
            format!("{prefix}.base_kernel"),
            format!("{prefix}.base_kernel.weight"),
        ],
        &format!("{prefix}.base_kernel"),
    )?;
    let (base_raw, base_meta) = inspector.read_tensor_bytes(&base_name)?;
    let expected_side_elems = taps * hidden_size;
    let total_elems: usize = base_meta.shape.iter().product();
    if total_elems != 2 * expected_side_elems {
        return Err(Sm75Error::Loader(format!(
            "DFlash2 '{base_name}' expected {} elements ([2, {taps}, {hidden_size}]), got shape {:?}",
            2 * expected_side_elems,
            base_meta.shape
        )));
    }
    let all_base_f16 = decode_raw_slice_f16(base_raw, base_meta.dtype, total_elems, &base_name)?;
    let base_prepare = upload_f16(runtime, &all_base_f16[..expected_side_elems])?;
    let base_finish = upload_f16(runtime, &all_base_f16[expected_side_elems..])?;

    // Keep `kernel_projection.weight [2 * taps * num_groups, hidden_size]` fused so prepare+finish
    // deltas execute in 1 single GEMM (consumed via `delta_row_stride = 2 * taps * num_groups`).
    let proj_name = resolve_required(
        inspector,
        &[
            format!("{prefix}.kernel_projection.weight"),
            format!("{prefix}.kernel_projection"),
        ],
        &format!("{prefix}.kernel_projection"),
    )?;
    let proj_total_rows = 2 * taps * num_groups;
    let eff_quant = if exclude_quant {
        DenseQuantMode::Fp16
    } else {
        dense_quant
    };
    let (proj_host, _, _) = decode_rows_host(inspector, &proj_name, &[(0, proj_total_rows)])?;
    let proj_both = DFlash2LinearWeight::Dense(quantize_and_upload_dense_weight(
        runtime,
        &proj_name,
        proj_host,
        proj_total_rows,
        hidden_size,
        eff_quant,
        int8_sqnr_min_db,
        has_humming_int8,
        rank,
        quant_summary,
    )?);

    Ok(DFlash2ConvWeights {
        base_prepare,
        base_finish,
        proj_both,
    })
}

/// Load DFlash2 per-layer `q_proj` / `k_proj` / `v_proj`:
/// - Checkpoint-native ModelOpt `W4A16_NVFP4` (Muse-Glimmer assistant, not in `exclude_modules`):
///   fuses `[q, k, v]` into one `FusedNvfp4 { qkv_proj }` hitting Humming AOT `"muse_glimmer"` QKV!
/// - `--dense-quant fp16`: keeps exact `Split` FP16 weights with zero duplicate VRAM;
/// - `--dense-quant int8-group128` / `w8a16`: fuses into single-copy `qkv_proj [q_rows + 2*kv_rows, H]`
///   (draft attention) and `kv_proj [2*kv_rows, H]` (context KV append) when aligned & passing SQNR,
///   cleanly falling back to `Split` FP16 on SQNR failure with exact FP16 VRAM parity.
#[allow(clippy::too_many_arguments)]
fn load_dflash2_qkv_weights(
    inspector: &RealCheckpointInspector,
    runtime: &Arc<CudaRuntime>,
    aot: Option<&Sm75AotLibrary>,
    stream: &CudaStream,
    cfg: &DFlash2DraftConfig,
    lp: &str,
    r: usize,
    q_rows: usize,
    kv_rank: usize,
    kv_rows: usize,
    dense_quant: DenseQuantMode,
    int8_sqnr_min_db: f32,
    has_humming_int8: bool,
    rank: u32,
    quant_summary: &mut Int8QuantSummary,
) -> Result<DFlash2QkvWeights> {
    let q_name = format!("{lp}self_attn.q_proj.weight");
    let k_name = format!("{lp}self_attn.k_proj.weight");
    let v_name = format!("{lp}self_attn.v_proj.weight");
    let q_range = [(r * q_rows, (r + 1) * q_rows)];
    let kv_range = [(kv_rank * kv_rows, (kv_rank + 1) * kv_rows)];

    if !cfg.is_nvfp4_excluded(&q_name)
        && !cfg.is_nvfp4_excluded(&k_name)
        && !cfg.is_nvfp4_excluded(&v_name)
        && has_nvfp4_weight(inspector, &q_name)
        && has_nvfp4_weight(inspector, &k_name)
        && has_nvfp4_weight(inspector, &v_name)
    {
        let qkv_proj = load_dflash2_nvfp4_fused_qkv(
            inspector,
            runtime,
            aot,
            stream,
            &q_name,
            &k_name,
            &v_name,
            q_range[0],
            kv_range[0],
        )?;
        return Ok(DFlash2QkvWeights::FusedNvfp4 { qkv_proj });
    }

    if dense_quant == DenseQuantMode::Fp16 {
        let (q_f16, _, _) = decode_rows_f16(inspector, &q_name, &q_range)?;
        let (k_f16, _, _) = decode_rows_f16(inspector, &k_name, &kv_range)?;
        let (v_f16, _, _) = decode_rows_f16(inspector, &v_name, &kv_range)?;
        return Ok(DFlash2QkvWeights::Split {
            q_proj: DFlash2LinearWeight::Dense(DenseLinearWeight::Fp16(upload_f16(runtime, &q_f16)?)),
            k_proj: DFlash2LinearWeight::Dense(DenseLinearWeight::Fp16(upload_f16(runtime, &k_f16)?)),
            v_proj: DFlash2LinearWeight::Dense(DenseLinearWeight::Fp16(upload_f16(runtime, &v_f16)?)),
        });
    }

    let (q_host, q_n, q_k) = decode_rows_host(inspector, &q_name, &q_range)?;
    let (k_host, k_n, k_k) = decode_rows_host(inspector, &k_name, &kv_range)?;
    let (v_host, v_n, v_k) = decode_rows_host(inspector, &v_name, &kv_range)?;
    let kv_n = k_n + v_n;
    let qkv_n = q_n + kv_n;
    let qkv_name = format!("{lp}self_attn.qkv_proj.weight");
    let kv_name = format!("{lp}self_attn.kv_proj.weight");
    let can_fuse = q_k == k_k
        && k_k == v_k
        && !should_never_quantize_tensor(&qkv_name, qkv_n, q_k)
        && !should_never_quantize_tensor(&kv_name, kv_n, k_k);

    if can_fuse {
        let kv_host = SlicedWeightHost::concat(k_host, v_host);
        let kv_qw = kv_host.quantize_int8_g128(kv_n, k_k, true, int8_sqnr_min_db)?;
        let qkv_host = SlicedWeightHost::concat(q_host, kv_host);
        let qkv_qw = qkv_host.quantize_int8_g128(qkv_n, q_k, true, int8_sqnr_min_db)?;

        if qkv_qw.passed_sqnr && kv_qw.passed_sqnr {
            let is_w8a16 = dense_quant == DenseQuantMode::W8A16;
            let fp16_baseline = qkv_n * q_k * 2;
            let qkv_bytes = qkv_qw.qweight_flat.len() + qkv_qw.w_scale.len() * 4;
            let kv_bytes = kv_qw.qweight_flat.len() + kv_qw.w_scale.len() * 4;
            let net_saved = fp16_baseline.saturating_sub(qkv_bytes + kv_bytes) as u64;
            quant_summary.record_quantized(is_w8a16, qkv_qw.sqnr_db, net_saved);
            quant_summary.record_quantized(is_w8a16, kv_qw.sqnr_db, 0);

            let qkv_flat = Arc::new(Int8FlatWeight {
                qweight_flat: upload_bytes(
                    runtime,
                    bytemuck::cast_slice::<i8, u8>(&qkv_qw.qweight_flat),
                )?,
                w_scale: upload_f32(runtime, &qkv_qw.w_scale)?,
                n: qkv_qw.n,
                k: qkv_qw.k,
                bs_is_humming_layout: qkv_qw.bs_is_humming_layout,
                humming_supported: AtomicBool::new(has_humming_int8 && qkv_qw.bs_is_humming_layout),
                humming_sk_supported: AtomicBool::new(
                    has_humming_int8
                        && qkv_qw.bs_is_humming_layout
                        && humming_int8_prefers_stream_k(qkv_qw.n, qkv_qw.k),
                ),
                cublaslt_per_ch: None,
            });
            let kv_flat = Arc::new(Int8FlatWeight {
                qweight_flat: upload_bytes(
                    runtime,
                    bytemuck::cast_slice::<i8, u8>(&kv_qw.qweight_flat),
                )?,
                w_scale: upload_f32(runtime, &kv_qw.w_scale)?,
                n: kv_qw.n,
                k: kv_qw.k,
                bs_is_humming_layout: kv_qw.bs_is_humming_layout,
                humming_supported: AtomicBool::new(has_humming_int8 && kv_qw.bs_is_humming_layout),
                humming_sk_supported: AtomicBool::new(
                    has_humming_int8
                        && kv_qw.bs_is_humming_layout
                        && humming_int8_prefers_stream_k(kv_qw.n, kv_qw.k),
                ),
                cublaslt_per_ch: None,
            });
            let (qkv_proj, kv_proj) = if is_w8a16 {
                (
                    DFlash2LinearWeight::Dense(DenseLinearWeight::Int8W8A16(qkv_flat)),
                    DFlash2LinearWeight::Dense(DenseLinearWeight::Int8W8A16(kv_flat)),
                )
            } else {
                (
                    DFlash2LinearWeight::Dense(DenseLinearWeight::Int8W8A8(qkv_flat)),
                    DFlash2LinearWeight::Dense(DenseLinearWeight::Int8W8A8(kv_flat)),
                )
            };
            return Ok(DFlash2QkvWeights::FusedInt8 { qkv_proj, kv_proj });
        }

        // SQNR below threshold -> record fallback and slice back into zero-redundancy FP16 Split.
        quant_summary.record_fallback();
        quant_summary.record_fallback();
        if rank == 0 {
            tracing::warn!(
                rank,
                layer_prefix = lp,
                qkv_sqnr_db = format_args!("{:.2}", qkv_qw.sqnr_db),
                kv_sqnr_db = format_args!("{:.2}", kv_qw.sqnr_db),
                min_sqnr_db = format_args!("{:.2}", int8_sqnr_min_db),
                "DFlash2 fused qkv/kv INT8 SQNR below threshold; auto-falling back to FP16 Split"
            );
        }
        let all_f16 = qkv_host.into_f16_vec();
        let q_elems = q_n * q_k;
        let k_elems = k_n * k_k;
        return Ok(DFlash2QkvWeights::Split {
            q_proj: DFlash2LinearWeight::Dense(DenseLinearWeight::Fp16(upload_f16(
                runtime,
                &all_f16[..q_elems],
            )?)),
            k_proj: DFlash2LinearWeight::Dense(DenseLinearWeight::Fp16(upload_f16(
                runtime,
                &all_f16[q_elems..q_elems + k_elems],
            )?)),
            v_proj: DFlash2LinearWeight::Dense(DenseLinearWeight::Fp16(upload_f16(
                runtime,
                &all_f16[q_elems + k_elems..],
            )?)),
        });
    }

    let q_proj = DFlash2LinearWeight::Dense(quantize_and_upload_dense_weight(
        runtime,
        &q_name,
        q_host,
        q_n,
        q_k,
        dense_quant,
        int8_sqnr_min_db,
        has_humming_int8,
        rank,
        quant_summary,
    )?);
    let k_proj = DFlash2LinearWeight::Dense(quantize_and_upload_dense_weight(
        runtime,
        &k_name,
        k_host,
        k_n,
        k_k,
        dense_quant,
        int8_sqnr_min_db,
        has_humming_int8,
        rank,
        quant_summary,
    )?);
    let v_proj = DFlash2LinearWeight::Dense(quantize_and_upload_dense_weight(
        runtime,
        &v_name,
        v_host,
        v_n,
        v_k,
        dense_quant,
        int8_sqnr_min_db,
        has_humming_int8,
        rank,
        quant_summary,
    )?);
    Ok(DFlash2QkvWeights::Split {
        q_proj,
        k_proj,
        v_proj,
    })
}

impl Qwen4DFlash2GpuDrafter {
    /// Load all real DFlash2 Safetensors weights (legacy FP16 compatibility signature preserved
    /// for `spec_gpu.rs` and existing tests; delegates to [`Self::load_with_quant`]).
    #[allow(clippy::too_many_arguments)]
    pub fn load(
        draft_model_path: &str,
        requested_num_spec_tokens: u32,
        requested_block_size: u32,
        rank: u32,
        world_size: u32,
        device_id: i32,
        runtime: &Arc<CudaRuntime>,
        max_num_seqs: usize,
    ) -> Result<Self> {
        Self::load_with_quant(
            draft_model_path,
            requested_num_spec_tokens,
            requested_block_size,
            rank,
            world_size,
            device_id,
            runtime,
            max_num_seqs,
            DenseQuantMode::Fp16,
            LmHeadQuantMode::Fp16,
            DEFAULT_INT8_SQNR_MIN_DB,
            false,
            0,
        )
    }

    /// Load all real DFlash2 Safetensors weights with Wave R1-B SM75 native INT8 `Group128`
    /// online quantization and allocate the 5-layer SWA Context KV Ring Pool on `device_id`.
    #[allow(clippy::too_many_arguments)]
    pub fn load_with_quant(
        draft_model_path: &str,
        requested_num_spec_tokens: u32,
        requested_block_size: u32,
        rank: u32,
        world_size: u32,
        device_id: i32,
        runtime: &Arc<CudaRuntime>,
        max_num_seqs: usize,
        dense_quant: DenseQuantMode,
        lm_head_quant: LmHeadQuantMode,
        int8_sqnr_min_db: f32,
        has_humming_int8: bool,
        num_sms: u32,
    ) -> Result<Self> {
        Self::load_with_quant_and_aot(
            draft_model_path,
            requested_num_spec_tokens,
            requested_block_size,
            rank,
            world_size,
            device_id,
            runtime,
            None,
            max_num_seqs,
            dense_quant,
            lm_head_quant,
            int8_sqnr_min_db,
            has_humming_int8,
            num_sms,
        )
    }

    /// Generalized loader supporting BOTH Qwen4 DFlash2-7 (BF16/INT8) and
    /// `meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant` (`W4A16_NVFP4`, repacked via `aot`
    /// for Humming SM75 AOT `"muse_glimmer"` kernels).
    #[allow(clippy::too_many_arguments)]
    pub fn load_with_quant_and_aot(
        draft_model_path: &str,
        requested_num_spec_tokens: u32,
        requested_block_size: u32,
        rank: u32,
        world_size: u32,
        device_id: i32,
        runtime: &Arc<CudaRuntime>,
        aot: Option<&Sm75AotLibrary>,
        max_num_seqs: usize,
        dense_quant: DenseQuantMode,
        lm_head_quant: LmHeadQuantMode,
        int8_sqnr_min_db: f32,
        has_humming_int8: bool,
        num_sms: u32,
    ) -> Result<Self> {
        let trimmed = draft_model_path.trim();
        if trimmed.is_empty() {
            return Err(Sm75Error::InvalidConfig(
                "DFlash2 draft_model_path must be non-empty".to_string(),
            ));
        }

        runtime.set_device(device_id)?;
        let num_sms = resolve_device_sm_count(runtime, device_id, num_sms);
        let load_stream = runtime.create_stream()?;
        let path = Path::new(trimmed);
        let mut cfg = DFlash2DraftConfig::load_from_dir(path)?;
        let inspector = RealCheckpointInspector::open(path)?;

        // Auto-detect optional `model.` prefix.
        let prefix = if inspector.has_tensor("fc.weight") {
            ""
        } else if inspector.has_tensor("model.fc.weight") {
            "model."
        } else {
            return Err(Sm75Error::Loader(format!(
                "DFlash2 checkpoint '{}' missing 'fc.weight' or 'model.fc.weight'",
                path.display()
            )));
        };

        let tp = world_size.max(1) as usize;
        let r = rank as usize;
        if r >= tp {
            return Err(Sm75Error::InvalidConfig(format!(
                "DFlash2 rank={r} >= world_size={tp}"
            )));
        }

        // Verify actual tensor shapes against config.json (handling packed NVFP4 U8 `K/2` dim!).
        let fc_name = format!("{prefix}fc.weight");
        let fc_meta = inspector
            .tensor_meta(&fc_name)
            .ok_or_else(|| Sm75Error::Loader(format!("missing '{fc_name}'")))?;
        if fc_meta.shape.len() != 2 {
            return Err(Sm75Error::Loader(format!(
                "DFlash2 '{fc_name}' expected 2D, got {:?}",
                fc_meta.shape
            )));
        }
        let fc_is_nvfp4 = has_nvfp4_weight(&inspector, &fc_name) && !cfg.is_nvfp4_excluded(&fc_name);
        cfg.hidden_size = fc_meta.shape[0];
        let fc_in_dim = if fc_is_nvfp4 || fc_meta.dtype == SafeDType::U8 {
            fc_meta.shape[1] * 2
        } else {
            fc_meta.shape[1]
        };
        if fc_meta.dtype == SafeDType::BF16 {
            cfg.is_bf16_checkpoint = true;
        }
        let env_sm75_transport = std::env::var("VLLM_DFLASH2_SM75_TRANSPORT")
            .map(|v| v.trim() != "0")
            .unwrap_or(true);
        let use_sm75_transport =
            env_sm75_transport && cfg.is_bf16_checkpoint && !cfg.is_w4a16_nvfp4() && !fc_is_nvfp4;
        let dflash_disable_env = std::env::var("SM75_DFLASH2_DISABLE_GRAPH")
            .ok()
            .or_else(|| std::env::var("SM75_DISABLE_DFLASH_GRAPH").ok())
            .map(|v| {
                matches!(
                    v.trim().to_ascii_lowercase().as_str(),
                    "1" | "true" | "yes" | "on"
                )
            })
            .unwrap_or(false);
        let graph_enabled = !dflash_disable_env && !crate::context::env_disable_cuda_graph();
        let mlp_accum_limit = DFLASH2_SM75_HALF_PAYLOAD_LIMIT / (tp as f32);

        if !cfg.is_neox_style {
            tracing::warn!(
                path = %path.display(),
                "DFlash2 config sets is_neox_style=false, but qsa_neox_partial_rope_fp16 applies NeoX-style RoPE; draft acceptance may degrade if checkpoint expects interleaved RoPE"
            );
        }

        if !cfg.target_layer_ids.is_empty() {
            let expected_fc_in = cfg.target_layer_ids.len() * cfg.target_hidden_size;
            if fc_in_dim != expected_fc_in {
                tracing::warn!(
                    fc_in_dim,
                    expected_fc_in,
                    target_layer_ids = ?cfg.target_layer_ids,
                    target_hidden_size = cfg.target_hidden_size,
                    "DFlash2 fc.weight input dim differs from target_layer_ids.len() * target_hidden_size"
                );
            }
            if cfg.hidden_size == 2048
                && fc_in_dim == 5 * 2048
                && cfg.target_layer_ids.as_slice() != [19, 23, 27, 31, 35]
            {
                tracing::warn!(
                    target_layer_ids = ?cfg.target_layer_ids,
                    expected_qwen4_taps = ?[19, 23, 27, 31, 35],
                    "DFlash2 target_layer_ids differs from Qwen4 captured tap layers [19,23,27,31,35]"
                );
            }
            if cfg.hidden_size == 6656
                && fc_in_dim == 5 * 6656
                && cfg.target_layer_ids.as_slice() != [1, 13, 25, 37, 49]
            {
                tracing::warn!(
                    target_layer_ids = ?cfg.target_layer_ids,
                    expected_muse_taps = ?[1, 13, 25, 37, 49],
                    "DFlash2 target_layer_ids differs from Muse-Glimmer captured tap layers [1,13,25,37,49]"
                );
            }
        }

        let sel_proj_name = resolve_required(
            &inspector,
            &[
                format!("{prefix}candidate_selector.hidden_projection.weight"),
                "candidate_selector.hidden_projection.weight".to_string(),
            ],
            "candidate_selector.hidden_projection.weight",
        )?;
        if let Some(m) = inspector.tensor_meta(&sel_proj_name) {
            if m.shape.len() == 2 {
                cfg.selector_rank = m.shape[0];
            }
        }

        if cfg.block_size < 2 {
            cfg.block_size = (requested_block_size as usize).max(2);
        }
        let num_spec_tokens = if requested_num_spec_tokens > 0 {
            (requested_num_spec_tokens as usize).min(cfg.block_size - 1)
        } else {
            cfg.block_size - 1
        };

        let sharding = cfg.resolve_tp_sharding(tp, r)?;
        let q_heads_local = sharding.q_heads_local;
        let kv_heads_local = sharding.kv_heads_local;
        let kv_rank = sharding.kv_rank;
        let inter_local = sharding.inter_local;
        let rank_local = sharding.rank_local;
        let num_groups = sharding.num_conv_groups;

        let mut quant_summary = Int8QuantSummary::default();

        // 1. Top-level weights (`fc`, `hidden_norm`, `norm`, optional `mask_embedding`).
        let fc_weight = if fc_is_nvfp4 {
            load_dflash2_nvfp4_row_sharded(
                &inspector,
                runtime,
                aot,
                &load_stream,
                &fc_name,
                0,
                cfg.hidden_size,
            )?
        } else {
            let (fc_host, fc_n, fc_k) = decode_full_2d_host(&inspector, &fc_name)?;
            let eff_fc_quant = if cfg.is_nvfp4_excluded(&fc_name) {
                DenseQuantMode::Fp16
            } else {
                dense_quant
            };
            DFlash2LinearWeight::Dense(quantize_and_upload_dense_weight(
                runtime,
                &fc_name,
                fc_host,
                fc_n,
                fc_k,
                eff_fc_quant,
                int8_sqnr_min_db,
                has_humming_int8,
                rank,
                &mut quant_summary,
            )?)
        };
        let hidden_norm_name = resolve_required(
            &inspector,
            &[
                format!("{prefix}hidden_norm.weight"),
                format!("{prefix}encoder.output_norm_enc.weight"),
            ],
            "hidden_norm.weight",
        )?;
        let (hidden_norm, _) = load_full_f16(&inspector, runtime, &hidden_norm_name)?;
        let final_norm_name = format!("{prefix}norm.weight");
        let (final_norm, _) = load_full_f16(&inspector, runtime, &final_norm_name)?;

        let mask_embedding = inspector
            .resolve_first_present(&[&format!("{prefix}mask_embedding"), "mask_embedding"])
            .map(|n| load_full_f16(&inspector, runtime, &n).map(|(b, _)| b))
            .transpose()?;

        // 2. Per-layer weights (`layers.0..num_hidden_layers`).
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        let q_rows = q_heads_local * cfg.head_dim;
        let kv_rows = kv_heads_local * cfg.head_dim;

        for l in 0..cfg.num_hidden_layers {
            let lp = format!("{prefix}layers.{l}.");
            let (input_layernorm, _) =
                load_full_f16(&inspector, runtime, &format!("{lp}input_layernorm.weight"))?;
            let (post_attention_layernorm, _) = load_full_f16(
                &inspector,
                runtime,
                &format!("{lp}post_attention_layernorm.weight"),
            )?;

            let attn_conv_prefix = format!("{lp}attention_conv");
            let attn_conv = load_conv_weights(
                &inspector,
                runtime,
                &attn_conv_prefix,
                cfg.hidden_size,
                cfg.conv_kernel_size,
                num_groups,
                dense_quant,
                cfg.is_nvfp4_excluded(&attn_conv_prefix),
                int8_sqnr_min_db,
                has_humming_int8,
                rank,
                &mut quant_summary,
            )?;
            let mlp_conv_prefix = format!("{lp}mlp_conv");
            let mlp_conv = load_conv_weights(
                &inspector,
                runtime,
                &mlp_conv_prefix,
                cfg.hidden_size,
                cfg.conv_kernel_size,
                num_groups,
                dense_quant,
                cfg.is_nvfp4_excluded(&mlp_conv_prefix),
                int8_sqnr_min_db,
                has_humming_int8,
                rank,
                &mut quant_summary,
            )?;

            let qkv = load_dflash2_qkv_weights(
                &inspector,
                runtime,
                aot,
                &load_stream,
                &cfg,
                &lp,
                r,
                q_rows,
                kv_rank,
                kv_rows,
                dense_quant,
                int8_sqnr_min_db,
                has_humming_int8,
                rank,
                &mut quant_summary,
            )?;

            let (q_norm, _) =
                load_full_f16(&inspector, runtime, &format!("{lp}self_attn.q_norm.weight"))?;
            let (k_norm, _) =
                load_full_f16(&inspector, runtime, &format!("{lp}self_attn.k_norm.weight"))?;

            let o_name = format!("{lp}self_attn.o_proj.weight");
            let o_proj = if !cfg.is_nvfp4_excluded(&o_name) && has_nvfp4_weight(&inspector, &o_name)
            {
                load_dflash2_nvfp4_col_sharded(
                    &inspector,
                    runtime,
                    aot,
                    &load_stream,
                    &o_name,
                    r * q_rows,
                    (r + 1) * q_rows,
                )?
            } else {
                let (o_host, o_n, o_k) =
                    decode_cols_host(&inspector, &o_name, r * q_rows, (r + 1) * q_rows)?;
                DFlash2LinearWeight::Dense(quantize_and_upload_dense_weight(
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
                )?)
            };

            let sink_name = format!("{lp}self_attn.attention_sink_bias");
            let sink_bias = if inspector.has_tensor(&sink_name) {
                let (vals, _) = inspector.read_tensor_as_f32(&sink_name)?;
                let start = r * q_heads_local;
                let end = start + q_heads_local;
                if end > vals.len() {
                    return Err(Sm75Error::Loader(format!(
                        "DFlash2 '{sink_name}' len {} < expected {end}",
                        vals.len()
                    )));
                }
                Some(upload_f32(runtime, &vals[start..end])?)
            } else {
                None
            };

            let gate_name = format!("{lp}mlp.gate_proj.weight");
            let up_name = format!("{lp}mlp.up_proj.weight");
            let fused_gu_name = format!("{lp}mlp.gate_up_proj.weight");
            let gate_up_proj = if inspector.has_tensor(&gate_name) && inspector.has_tensor(&up_name)
            {
                if !cfg.is_nvfp4_excluded(&gate_name)
                    && !cfg.is_nvfp4_excluded(&up_name)
                    && has_nvfp4_weight(&inspector, &gate_name)
                    && has_nvfp4_weight(&inspector, &up_name)
                {
                    load_dflash2_nvfp4_fused_gate_up(
                        &inspector,
                        runtime,
                        aot,
                        &load_stream,
                        &gate_name,
                        &up_name,
                        r * inter_local,
                        (r + 1) * inter_local,
                    )?
                } else {
                    let (gate_host, _, _) = decode_rows_host(
                        &inspector,
                        &gate_name,
                        &[(r * inter_local, (r + 1) * inter_local)],
                    )?;
                    let (up_host, _, _) = decode_rows_host(
                        &inspector,
                        &up_name,
                        &[(r * inter_local, (r + 1) * inter_local)],
                    )?;
                    let gu_host = SlicedWeightHost::concat(gate_host, up_host);
                    DFlash2LinearWeight::Dense(quantize_and_upload_dense_weight(
                        runtime,
                        &fused_gu_name,
                        gu_host,
                        2 * inter_local,
                        cfg.hidden_size,
                        dense_quant,
                        int8_sqnr_min_db,
                        has_humming_int8,
                        rank,
                        &mut quant_summary,
                    )?)
                }
            } else if inspector.has_tensor(&fused_gu_name) {
                if !cfg.is_nvfp4_excluded(&fused_gu_name)
                    && has_nvfp4_weight(&inspector, &fused_gu_name)
                {
                    load_dflash2_nvfp4_presplit_gate_up(
                        &inspector,
                        runtime,
                        aot,
                        &load_stream,
                        &fused_gu_name,
                        cfg.intermediate_size,
                        r * inter_local,
                        (r + 1) * inter_local,
                    )?
                } else {
                    let (gu_host, gu_n, gu_k) = decode_rows_host(
                        &inspector,
                        &fused_gu_name,
                        &[
                            (r * inter_local, (r + 1) * inter_local),
                            (
                                cfg.intermediate_size + r * inter_local,
                                cfg.intermediate_size + (r + 1) * inter_local,
                            ),
                        ],
                    )?;
                    DFlash2LinearWeight::Dense(quantize_and_upload_dense_weight(
                        runtime,
                        &fused_gu_name,
                        gu_host,
                        gu_n,
                        gu_k,
                        dense_quant,
                        int8_sqnr_min_db,
                        has_humming_int8,
                        rank,
                        &mut quant_summary,
                    )?)
                }
            } else {
                return Err(Sm75Error::Loader(format!(
                    "DFlash2 layer {l} missing mlp gate_proj/up_proj or gate_up_proj"
                )));
            };

            let down_name = format!("{lp}mlp.down_proj.weight");
            let (down_proj, down_proj_l2_bound) =
                if !cfg.is_nvfp4_excluded(&down_name) && has_nvfp4_weight(&inspector, &down_name) {
                    let w = load_dflash2_nvfp4_col_sharded(
                        &inspector,
                        runtime,
                        aot,
                        &load_stream,
                        &down_name,
                        r * inter_local,
                        (r + 1) * inter_local,
                    )?;
                    (w, 0.0f32)
                } else {
                    let (down_host, down_n, down_k) = decode_cols_host(
                        &inspector,
                        &down_name,
                        r * inter_local,
                        (r + 1) * inter_local,
                    )?;
                    let l2 = down_host.max_row_l2_norm(cfg.hidden_size, inter_local);
                    let w = DFlash2LinearWeight::Dense(quantize_and_upload_dense_weight(
                        runtime,
                        &down_name,
                        down_host,
                        down_n,
                        down_k,
                        dense_quant,
                        int8_sqnr_min_db,
                        has_humming_int8,
                        rank,
                        &mut quant_summary,
                    )?);
                    (w, l2)
                };

            layers.push(DFlash2LayerWeights {
                input_layernorm,
                post_attention_layernorm,
                attn_conv,
                mlp_conv,
                qkv,
                q_norm,
                k_norm,
                o_proj,
                sink_bias,
                gate_up_proj,
                down_proj,
                down_proj_l2_bound,
            });
        }

        // 3. TP-sharded `candidate_selector`: `hidden_projection` is hard-locked FP16
        //    (Wave R1-B.2 Upgrade 5 & Muse `exclude_modules = ["candidate_selector*", ...]` — NEVER quantize!).
        let (sel_h_f16, _, _) = decode_rows_f16(
            &inspector,
            &sel_proj_name,
            &[(r * rank_local, (r + 1) * rank_local)],
        )?;
        let hidden_projection = upload_f16(runtime, &sel_h_f16)?;

        let pred_name = resolve_required(
            &inspector,
            &[
                format!("{prefix}candidate_selector.predecessor_codebook"),
                "candidate_selector.predecessor_codebook".to_string(),
            ],
            "candidate_selector.predecessor_codebook",
        )?;
        let (pred_f16, pred_vocab, _) =
            decode_cols_f16(&inspector, &pred_name, r * rank_local, (r + 1) * rank_local)?;
        let predecessor_codebook = upload_f16(runtime, &pred_f16)?;

        let succ_name = resolve_required(
            &inspector,
            &[
                format!("{prefix}candidate_selector.successor_codebook"),
                "candidate_selector.successor_codebook".to_string(),
            ],
            "candidate_selector.successor_codebook",
        )?;
        let (succ_f16, succ_vocab, _) =
            decode_cols_f16(&inspector, &succ_name, r * rank_local, (r + 1) * rank_local)?;
        let successor_codebook = upload_f16(runtime, &succ_f16)?;

        let codebook_vocab = pred_vocab.min(succ_vocab);
        let selector = DFlash2CandidateSelectorWeights {
            hidden_projection,
            predecessor_codebook,
            successor_codebook,
            rank_local,
            codebook_vocab,
        };

        // 4. 5-layer SWA Context KV Ring Pool (`[max_seq_slots * sliding_window, kv_heads_local, head_dim]`).
        let max_seq_slots = max_num_seqs.max(1);
        let window = cfg.sliding_window.max(16);
        cfg.sliding_window = window;
        let ring_bytes = max_seq_slots * window * kv_heads_local * cfg.head_dim * 2;
        let mut kv_rings = Vec::with_capacity(cfg.num_hidden_layers);
        for _ in 0..cfg.num_hidden_layers {
            let k_ring = runtime.alloc_device(ring_bytes)?;
            let v_ring = runtime.alloc_device(ring_bytes)?;
            kv_rings.push(DFlash2KvRingLayer { k_ring, v_ring });
        }

        let decode_w8a8 = env_int8_decode_w8a8();
        let has_nvfp4_qkv = layers.iter().any(|l| l.qkv.is_nvfp4());
        let has_any_nvfp4 = fc_weight.is_nvfp4()
            || has_nvfp4_qkv
            || layers.iter().any(|l| {
                l.o_proj.is_nvfp4() || l.gate_up_proj.is_nvfp4() || l.down_proj.is_nvfp4()
            });
        let use_sm75_transport = use_sm75_transport && !has_any_nvfp4;
        let need_w8a8_scratch = fc_weight.is_w8a8()
            || matches!(
                lm_head_quant,
                LmHeadQuantMode::Int8Group128 | LmHeadQuantMode::W8A16
            )
            || layers.iter().any(|l| {
                l.attn_conv.proj_both.is_w8a8()
                    || l.mlp_conv.proj_both.is_w8a8()
                    || l.qkv.any_w8a8()
                    || l.o_proj.is_w8a8()
                    || l.gate_up_proj.is_w8a8()
                    || l.down_proj.is_w8a8()
            });
        // Zeroed Stream-K lock buffer (`65_536 * i32 = 256 KiB` when W8A8/NVFP4 active; `16 B` dummy otherwise).
        let humming_locks = if need_w8a8_scratch || has_any_nvfp4 {
            upload_bytes(runtime, &vec![0u8; 65_536 * std::mem::size_of::<i32>()])?
        } else {
            runtime.alloc_device(16)?
        };
        let qkv_split_tbl = FusedSplit3Table::allocate(
            runtime,
            max_seq_slots
                .max(DFLASH2_DRAFT_GRAPH_MAX_BATCH)
                .saturating_mul(cfg.block_size)
                .max(if has_nvfp4_qkv {
                    DFLASH2_CTX_CHUNK_TOKENS
                } else {
                    1
                }),
            q_rows,
            kv_rows,
            kv_rows,
        )?;

        let mut weights_vram_bytes = (fc_weight.vram_bytes()
            + hidden_norm.len()
            + final_norm.len()
            + mask_embedding.as_ref().map_or(0, |b| b.len())) as u64
            + selector.vram_bytes();
        for layer in &layers {
            weights_vram_bytes += layer.vram_bytes();
        }
        for ring in &kv_rings {
            weights_vram_bytes += ring.vram_bytes();
        }

        let rotary_dim = ((cfg.head_dim as f32) * cfg.partial_rotary_factor)
            .round()
            .clamp(2.0, cfg.head_dim as f32) as i32;
        let rotary_dim = rotary_dim & !1; // Ensure even rotary dimension.

        let staging = DFlash2PinnedStaging::new(
            runtime,
            max_seq_slots,
            cfg.block_size,
            num_spec_tokens,
            cfg.selector_top_k,
        )?;
        let adaptive_enabled = env_dflash_adaptive();

        tracing::info!(
            rank,
            world_size,
            device_id,
            layers = layers.len(),
            block_size = cfg.block_size,
            num_spec_tokens,
            is_causal = cfg.is_causal,
            is_neox_style = cfg.is_neox_style,
            attention_value_scale = cfg.attention_value_scale,
            use_sm75_transport,
            has_any_nvfp4,
            adaptive_draft = adaptive_enabled,
            dense_quant = dense_quant.as_str(),
            lm_head_quant = lm_head_quant.as_str(),
            decode_w8a8,
            quantized_tensors = quant_summary.quantized_tensors,
            fp16_fallback_tensors = quant_summary.fp16_fallback_tensors,
            min_sqnr_db = format_args!("{:.2}", quant_summary.min_sqnr_db_reported()),
            saved_vram_mib = format_args!("{:.1}", quant_summary.saved_vram_mib()),
            graph_enabled,
            target_layer_ids = ?cfg.target_layer_ids,
            q_heads_local,
            kv_heads_local,
            rank_local,
            sliding_window = cfg.sliding_window,
            max_seq_slots,
            vram_mib = weights_vram_bytes / (1024 * 1024),
            path = %path.display(),
            "loaded DFlash2 GPU drafter weights (NVFP4/INT8/FP16), transport, CUDA Graph & SWA KV rings"
        );

        let ctx_meta_ev = runtime.create_event()?;
        Ok(Self {
            runtime: Arc::clone(runtime),
            cfg,
            num_spec_tokens,
            fc_in_dim,
            q_heads_local,
            kv_heads_local,
            inter_local,
            rotary_dim,
            max_seq_slots,
            use_sm75_transport,
            graph_enabled,
            mlp_accum_limit,
            dense_quant,
            lm_head_quant,
            decode_w8a8,
            num_sms,
            need_w8a8_scratch,
            has_any_nvfp4,
            has_nvfp4_qkv,
            quant_summary,
            ctx_graph_records: BTreeMap::new(),
            draft_graph_records: BTreeMap::new(),
            ctx_workspace: None,
            draft_workspace: None,
            device_chain: DeviceChainVerifyState::new(
                max_seq_slots.min(SPEC_DEVICE_CHAIN_MAX_BATCH),
            ),
            humming_locks,
            qkv_split_tbl,
            fc_weight,
            hidden_norm,
            final_norm,
            mask_embedding,
            layers,
            selector,
            shared_lm_head_int8: None,
            shared_target_lm_head: None,
            shared_nvfp4_embed: None,
            kv_rings,
            ctx_lens: vec![0u32; max_seq_slots],
            adaptive_enabled,
            adaptive_slots: vec![AdaptiveDraftSlotState::fresh(num_spec_tokens); max_seq_slots],
            last_draft_dists: vec![None; max_seq_slots],
            staging,
            ctx_meta_ev,
            ctx_meta_in_flight: false,
            pending_async_ctx: Vec::new(),
            weights_vram_bytes,
        })
    }

    /// Attach the target model's shared single-copy INT8 `lm_head_tp` weight (`W8A16` default or
    /// `Int8Group128`) so DFlash2 reuses it with zero duplicate VRAM. Passing `None` (e.g. when
    /// `lm_head_tp` fell back to FP16 on SQNR) resets `self.lm_head_quant` to `LmHeadQuantMode::Fp16`.
    pub(crate) fn set_shared_lm_head_int8(&mut self, shared: Option<SharedLmHeadInt8>) {
        match shared {
            Some(ref s) => {
                self.lm_head_quant = s.mode;
                if matches!(s.mode, LmHeadQuantMode::Int8Group128 | LmHeadQuantMode::W8A16) {
                    self.need_w8a8_scratch = true;
                }
            }
            None => {
                self.lm_head_quant = LmHeadQuantMode::Fp16;
            }
        }
        self.shared_lm_head_int8 = shared;
        self.shared_target_lm_head = None;
        self.draft_graph_records.clear();
    }

    /// Attach a generalized target `SharedTargetLmHead` (FP16, INT8 W8A16/W8A8, or Muse NVFP4
    /// Humming-repacked `lm_head_tp`) with zero weight duplication.
    pub fn set_shared_target_lm_head(&mut self, lm_head: SharedTargetLmHead) {
        match lm_head {
            SharedTargetLmHead::Fp16 => {
                self.set_shared_lm_head_int8(None);
            }
            SharedTargetLmHead::Int8(s) => {
                self.set_shared_lm_head_int8(Some(s));
            }
            SharedTargetLmHead::Nvfp4 { .. } => {
                self.shared_lm_head_int8 = None;
                self.shared_target_lm_head = Some(lm_head);
                self.draft_graph_records.clear();
            }
        }
    }

    /// Attach or clear the target model's shared replicated NVFP4 `embed_tokens` table
    /// (`sm75_nvfp4_embedding_lookup_fp16`, used by Muse-Glimmer-1.5-30B-NVFP4).
    pub fn set_shared_nvfp4_embed(&mut self, embed: Option<SharedTargetNvfp4Embed>) {
        self.shared_nvfp4_embed = embed;
        self.draft_graph_records.clear();
    }

    #[inline]
    pub fn device_chain_state(&self) -> &DeviceChainVerifyState {
        &self.device_chain
    }

    #[inline]
    pub fn device_chain_state_mut(&mut self) -> &mut DeviceChainVerifyState {
        &mut self.device_chain
    }

    #[inline]
    pub fn shared_graph_workspace_bytes(&self) -> u64 {
        self.ctx_workspace.as_ref().map_or(0, |w| w.vram_bytes())
            + self.draft_workspace.as_ref().map_or(0, |w| w.vram_bytes())
    }

    #[inline]
    pub fn draft_graph_record_count(&self) -> usize {
        self.draft_graph_records.len()
    }

    #[inline]
    pub fn ctx_graph_record_count(&self) -> usize {
        self.ctx_graph_records.len()
    }

    #[inline]
    pub fn last_device_draft_tokens_ptr(&self) -> (*const i32, usize, usize) {
        self.device_chain.last_device_draft_tokens_ptr()
    }

    /// Whether adaptive draft width modulation is enabled for this drafter instance.
    /// (Note: `MuseAdaptiveDraftController` lives in `models/muse/adaptive_spec.rs`.)
    #[inline]
    pub fn adaptive_enabled(&self) -> bool {
        self.adaptive_enabled
    }

    /// Override DFlash2 CUDA Graph enable state (used by `load_for_config` to propagate
    /// `config.disable_cuda_graph` / `effective_tuning.disable_cuda_graph`).
    pub fn set_graph_enabled(&mut self, enabled: bool) {
        self.graph_enabled = self.graph_enabled && enabled;
    }

    /// Override DFlash2 adaptive draft-width enable state from `config.spec_adaptive`
    /// / `effective_tuning.spec_adaptive` (never silently ignored when `false`).
    pub fn set_adaptive_enabled(&mut self, enabled: bool) {
        self.adaptive_enabled = enabled;
    }

    #[inline]
    pub fn target_layer_ids(&self) -> &[usize] {
        &self.cfg.target_layer_ids
    }

    #[inline]
    pub fn is_nvfp4_active(&self) -> bool {
        self.has_any_nvfp4
    }

    /// Build a residual capture plan describing the target tap layers and packed `d_dflash_aux`
    /// buffer geometry for `muse_glimmer.rs` / `sm75-engine`.
    #[inline]
    pub fn residual_capture_plan(&self, verify_width: usize) -> MuseResidualCapturePlan {
        MuseResidualCapturePlan::new(
            self.cfg.target_layer_ids.clone(),
            self.cfg.target_hidden_size,
            verify_width,
        )
    }

    /// Strictly rewind drafter SWA KV context cursors by `discard = verify_width - keep`
    /// uncommitted tokens per sequence (called alongside target SWA + Global Paged rollback
    /// when a caller optimistically advanced drafter state).
    pub fn rollback_uncommitted(&mut self, seq_slots: &[u32], discards: &[u32]) -> Result<()> {
        if seq_slots.len() != discards.len() {
            return Err(Sm75Error::InvalidConfig(format!(
                "DFlash2 rollback_uncommitted length mismatch: seq_slots={} vs discards={}",
                seq_slots.len(),
                discards.len()
            )));
        }
        for (&slot, &discard) in seq_slots.iter().zip(discards.iter()) {
            let idx = (slot as usize) % self.max_seq_slots;
            self.ctx_lens[idx] = self.ctx_lens[idx].saturating_sub(discard);
            self.last_draft_dists[idx] = None;
        }
        self.pending_async_ctx.clear();
        self.device_chain.reset();
        Ok(())
    }

    #[inline]
    pub(crate) fn quant_summary(&self) -> &Int8QuantSummary {
        &self.quant_summary
    }

    #[inline]
    pub fn config(&self) -> &DFlash2DraftConfig {
        &self.cfg
    }

    #[inline]
    pub fn num_spec_tokens(&self) -> usize {
        self.num_spec_tokens
    }

    #[inline]
    pub fn weights_vram_bytes(&self) -> u64 {
        self.weights_vram_bytes
    }

    pub fn reset_seq_slot(&mut self, seq_slot: u32) {
        let idx = seq_slot as usize;
        if idx < self.ctx_lens.len() {
            self.ctx_lens[idx] = 0;
        }
        self.remove_seq_state(seq_slot);
        self.pending_async_ctx.clear();
        self.device_chain.reset();
    }

    /// Clean up per-sequence adaptive EMA and cached draft distribution state when a sequence
    /// finishes, is evicted, or its slot is recycled.
    pub fn remove_seq_state(&mut self, seq_slot: u32) {
        let idx = seq_slot as usize;
        if idx < self.adaptive_slots.len() {
            self.adaptive_slots[idx].reset(self.num_spec_tokens);
        }
        if idx < self.last_draft_dists.len() {
            self.last_draft_dists[idx] = None;
        }
    }

    /// Record one verified speculative step `(proposed, accepted)` into the per-sequence EMA
    /// (`decay = 0.85`, init `0.65`) and update its hysteretic draft width tier `{7, 5, 3, 2}`.
    pub fn observe_seq_acceptance(
        &mut self,
        seq_slot: u32,
        seq_id: u64,
        proposed: usize,
        accepted: usize,
    ) {
        if self.max_seq_slots == 0 || self.num_spec_tokens == 0 || proposed == 0 {
            return;
        }
        let idx = (seq_slot as usize) % self.max_seq_slots;
        self.adaptive_slots[idx].observe(seq_id, proposed, accepted, self.num_spec_tokens);
    }

    /// Query the current adaptive draft width for one sequence (or `num_spec_tokens` when
    /// adaptive modulation is disabled).
    #[inline]
    pub fn active_draft_width_for_seq(&self, seq_slot: u32, seq_id: u64) -> usize {
        if !self.adaptive_enabled || self.num_spec_tokens == 0 || self.max_seq_slots == 0 {
            return self.num_spec_tokens;
        }
        let idx = (seq_slot as usize) % self.max_seq_slots;
        self.adaptive_slots[idx].width_for(seq_id, self.num_spec_tokens)
    }

    /// Select one CUDA-Graph-compatible legal draft width `chosen_k` for a batch:
    /// - Single sequence (`B == 1`) or agreeing batch: exact per-sequence hysteretic width.
    /// - Mixed-acceptance multi-sequence batch (`B > 1`): legal bucket matching batch mean EMA so
    ///   target verify keeps `uniform_len == true` and stays 100% on CUDA Graph replay.
    pub fn choose_batch_draft_width(&self, seq_slots: &[u32], seq_ids: &[u64]) -> usize {
        let max_k = self.num_spec_tokens;
        if max_k == 0 || !self.adaptive_enabled || self.max_seq_slots == 0 || seq_slots.is_empty() {
            return max_k;
        }
        let n = seq_slots.len().min(seq_ids.len());
        if n == 0 {
            return max_k;
        }
        let first_slot = (seq_slots[0] as usize) % self.max_seq_slots;
        let first_w = self.adaptive_slots[first_slot].width_for(seq_ids[0], max_k);
        if n == 1 {
            return first_w;
        }
        let mut all_same = true;
        let mut ema_sum = 0.0f32;
        for i in 0..n {
            let slot = (seq_slots[i] as usize) % self.max_seq_slots;
            let w = self.adaptive_slots[slot].width_for(seq_ids[i], max_k);
            if w != first_w {
                all_same = false;
            }
            ema_sum += self.adaptive_slots[slot].ema_for(seq_ids[i]);
        }
        if all_same {
            first_w
        } else {
            adaptive_width_for_alpha(ema_sum / (n as f32), max_k)
        }
    }

    /// Take cached temperature-matched draft candidate distributions `q_T` for `(seq_slot, seq_id)`
    /// if they match the exact prefix `draft_tokens` being verified on this step.
    pub fn take_cached_draft_dists(
        &mut self,
        seq_slot: u32,
        seq_id: u64,
        draft_tokens: &[u32],
    ) -> Option<Vec<Vec<(u32, f32)>>> {
        if self.max_seq_slots == 0 {
            return None;
        }
        let idx = (seq_slot as usize) % self.max_seq_slots;
        let cached = self.last_draft_dists[idx].take()?;
        let k = draft_tokens.len();
        if cached.seq_id != seq_id
            || cached.draft_tokens.len() < k
            || cached.step_dists.len() < k
            || &cached.draft_tokens[..k] != draft_tokens
        {
            return None;
        }
        Some(cached.step_dists.into_iter().take(k).collect())
    }

    /// Clear any cached draft distribution for `seq_slot` (e.g. on greedy verification steps).
    #[inline]
    pub fn clear_cached_draft_dists(&mut self, seq_slot: u32) {
        if self.max_seq_slots == 0 {
            return;
        }
        let idx = (seq_slot as usize) % self.max_seq_slots;
        self.last_draft_dists[idx] = None;
    }

    fn wait_ctx_meta_ready(&mut self) -> Result<()> {
        if self.ctx_meta_in_flight {
            self.ctx_meta_ev.synchronize()?;
            self.ctx_meta_in_flight = false;
        }
        Ok(())
    }

    /// Zero-bubble async `ctx_kv_graph` kick-off right at Verify completion (overlapping GPU
    /// context-KV projection on `refs.stream` with Verify D2H + CPU TP argmax/verify!).
    ///
    /// Ring-wrap safety invariant:
    /// - When all sequences satisfy `start_pos + seq_len <= sliding_window`, projects ALL `seq_len`
    ///   verify rows with zero risk of overwriting any in-window token (`covered = seq_len`).
    /// - When any sequence has wrapped past `sliding_window`, projects only the guaranteed-committed
    ///   root row `j = 0` (`covered = 1`) so live window entries are NEVER clobbered; `propose_after_step`
    ///   appends any additional accepted draft rows `1..committed`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn launch_ctx_kv_async(
        &mut self,
        refs: &SpecRuntimeRefs<'_>,
        seq_slots: &[u32],
        start_positions: &[u32],
        row_offsets: &[usize],
        seq_lens: &[usize],
        d_dflash_aux: *const c_void,
    ) -> Result<bool> {
        self.pending_async_ctx.clear();
        let batch_size = seq_slots
            .len()
            .min(start_positions.len())
            .min(row_offsets.len())
            .min(seq_lens.len());
        let allow_cuda_graph = self.graph_enabled
            && crate::context::cuda_graph_enabled_for_config(refs.config)
            && refs.runtime.backend() == CudaBackend::RealCuda;
        if !allow_cuda_graph || batch_size == 0 || d_dflash_aux.is_null() {
            return Ok(false);
        }

        let window = self.cfg.sliding_window as u32;
        let all_unwrapped = (0..batch_size)
            .all(|s| start_positions[s].saturating_add(seq_lens[s] as u32) <= window);

        let mut items = Vec::with_capacity(if all_unwrapped {
            seq_lens[..batch_size].iter().sum()
        } else {
            batch_size
        });
        let mut coverage = Vec::with_capacity(batch_size);
        for s in 0..batch_size {
            let slot = (seq_slots[s] as usize) % self.max_seq_slots;
            let start_pos = start_positions[s];
            let slen = seq_lens[s];
            let cov = if all_unwrapped { slen } else { slen.min(1) };
            for j in 0..cov {
                items.push(CtxKvItem {
                    src_row: row_offsets[s] + j,
                    seq_slot: slot as u32,
                    pos: start_pos + j as u32,
                });
            }
            coverage.push((slot as u32, start_pos, cov));
        }

        let Some(cap) = select_ctx_graph_cap(items.len()) else {
            return Ok(false);
        };
        self.wait_ctx_meta_ready()?;
        let mut dma_guard = StreamSyncOnDrop::new(refs.stream);
        self.append_context_kv_items_graph(refs, d_dflash_aux, &items, cap, &mut dma_guard)?;
        self.ctx_meta_ev.record(refs.stream)?;
        self.ctx_meta_in_flight = true;
        // Transfer DMA lifetime ownership from stack guard to `ctx_meta_ev` so this call stays
        // 100% asynchronous and overlaps with Verify D2H!
        dma_guard.disarm();
        self.pending_async_ctx = coverage;
        Ok(true)
    }

    /// Eager chunked projection + ring store of committed target auxiliary hidden rows
    /// (used for large prefill chunks `> 64` tokens, `MockCpu`, or `SM75_DFLASH2_DISABLE_GRAPH=1`).
    fn append_context_kv_items_eager(
        &mut self,
        refs: &mut SpecRuntimeRefs<'_>,
        d_dflash_aux: *const c_void,
        items: &[CtxKvItem],
    ) -> Result<()> {
        if items.is_empty() || d_dflash_aux.is_null() {
            return Ok(());
        }

        let h = self.cfg.hidden_size;
        let fc_in = self.fc_in_dim;
        let q_h = self.q_heads_local;
        let kv_h = self.kv_heads_local;
        let hd = self.cfg.head_dim;
        let q_dim = q_h * hd;
        let kv_dim = kv_h * hd;
        let kv_proj_out_dim = if self.has_nvfp4_qkv {
            q_dim + 2 * kv_dim
        } else {
            2 * kv_dim
        };
        let window = self.cfg.sliding_window as u32;
        let total = items.len();

        ensure_pinned_bytes(
            &self.staging.runtime,
            &mut self.staging.ctx_meta,
            total * 2 * 4,
        )?;
        {
            let meta_i32: &mut [i32] = bytemuck::cast_slice_mut(
                &mut self.staging.ctx_meta.as_mut_slice()[..total * 2 * 4],
            );
            for (idx, it) in items.iter().enumerate() {
                meta_i32[idx] = it.pos as i32;
                meta_i32[total + idx] = (it.seq_slot * window + (it.pos % window)) as i32;
            }
        }
        let meta_bytes = self.staging.ctx_meta.as_slice();
        let num_sms = self.num_sms;
        let decode_w8a8 = self.decode_w8a8;
        let humming_locks = if self.humming_locks.len() >= 65_536 * std::mem::size_of::<i32>() {
            self.humming_locks.raw_mut_ptr() as *mut i32
        } else {
            std::ptr::null_mut()
        };
        let qkv_split_tbl = &self.qkv_split_tbl;
        let need_w8a8_scratch = self.need_w8a8_scratch;
        let use_sm75_transport = self.use_sm75_transport;
        let eps = self.cfg.rms_norm_eps;
        let rope_theta = self.cfg.rope_theta;
        let rotary_dim = self.rotary_dim;
        let fc_weight = &self.fc_weight;
        let hidden_norm = &self.hidden_norm;
        let layers = &self.layers;
        let kv_rings = &self.kv_rings;

        let mut offset = 0usize;
        while offset < total {
            let chunk = &items[offset..(offset + DFLASH2_CTX_CHUNK_TOKENS).min(total)];
            let ct = chunk.len();
            let mark = refs.arena.checkpoint();
            let pos_bytes = &meta_bytes[offset * 4..(offset + ct) * 4];
            let ring_bytes = &meta_bytes[(total + offset) * 4..(total + offset + ct) * 4];

            let res = (|refs: &mut SpecRuntimeRefs<'_>| -> Result<()> {
                let base_row = chunk[0].src_row;
                let is_contiguous = chunk
                    .iter()
                    .enumerate()
                    .all(|(i, it)| it.src_row == base_row + i);

                let d_ctx_in_ptr: *const c_void = if is_contiguous {
                    unsafe {
                        (d_dflash_aux as *const u8).add(base_row * fc_in * 2) as *const c_void
                    }
                } else {
                    let d_gathered = refs.arena.alloc(ct * fc_in * 2)?;
                    let row_bytes = fc_in * 2;
                    let mut i = 0usize;
                    while i < ct {
                        let run_src = chunk[i].src_row;
                        let mut run_len = 1usize;
                        while i + run_len < ct && chunk[i + run_len].src_row == run_src + run_len {
                            run_len += 1;
                        }
                        unsafe {
                            let src = (d_dflash_aux as *const u8).add(run_src * row_bytes)
                                as *const c_void;
                            let dst = (d_gathered.as_mut_ptr() as *mut u8).add(i * row_bytes)
                                as *mut c_void;
                            refs.runtime.memcpy_d2d_async(
                                dst,
                                src,
                                run_len * row_bytes,
                                refs.stream,
                            )?;
                        }
                        i += run_len;
                    }
                    d_gathered.as_ptr()
                };

                let d_pos = refs.arena.alloc_typed::<i32>(ct)?;
                let d_ring_slots = refs.arena.alloc_typed::<i32>(ct)?;
                let d_ctx_proj = refs.arena.alloc(ct * h * 2)?;
                let d_ctx_norm = refs.arena.alloc(ct * h * 2)?;
                let d_kv = refs.arena.alloc(ct * kv_proj_out_dim * 2)?;
                let d_k = refs.arena.alloc(ct * kv_dim * 2)?;
                let d_v = refs.arena.alloc(ct * kv_dim * 2)?;
                let max_k = fc_in.max(h);
                let max_groups = (max_k / INT8_GROUP_SIZE).max(1);
                let d_act_q = refs.arena.alloc(if need_w8a8_scratch {
                    (ct * max_k).max(16)
                } else {
                    16
                })?;
                let d_act_s = refs.arena.alloc_typed::<f32>(if need_w8a8_scratch {
                    (ct * max_groups).max(1)
                } else {
                    1
                })?;

                unsafe {
                    refs.runtime
                        .memcpy_h2d_async(d_pos.as_mut_ptr(), pos_bytes, refs.stream)?;
                    refs.runtime.memcpy_h2d_async(
                        d_ring_slots.as_mut_ptr(),
                        ring_bytes,
                        refs.stream,
                    )?;
                    launch_ctx_kv_ops(
                        refs,
                        num_sms,
                        decode_w8a8,
                        humming_locks,
                        qkv_split_tbl,
                        use_sm75_transport,
                        fc_weight,
                        hidden_norm,
                        layers,
                        kv_rings,
                        d_ctx_in_ptr,
                        d_pos.as_ptr() as *const i32,
                        d_ring_slots.as_ptr() as *const i32,
                        d_ctx_proj.as_mut_ptr(),
                        d_ctx_norm.as_mut_ptr(),
                        d_kv.as_mut_ptr(),
                        d_k.as_mut_ptr(),
                        d_v.as_mut_ptr(),
                        d_act_q.as_mut_ptr() as *mut i8,
                        d_act_s.as_mut_ptr() as *mut f32,
                        ct,
                        h,
                        fc_in,
                        q_dim,
                        kv_h,
                        hd,
                        eps,
                        rotary_dim,
                        rope_theta,
                    )
                }
            })(refs);

            refs.arena.restore(mark);
            res?;
            offset += ct;
        }
        Ok(())
    }

    /// CUDA-Graph-accelerated context-KV append for decode steps (`items.len() <= 64`):
    /// packs `pos` + `ring_slots` (padded with `-1`) into 1 pinned H2D + coalesced D2D into shared
    /// `DFlash2SharedCtxWorkspace`, then replays 1 captured CUDA Graph replacing 27 eager kernels!
    fn append_context_kv_items_graph(
        &mut self,
        refs: &SpecRuntimeRefs<'_>,
        d_dflash_aux: *const c_void,
        items: &[CtxKvItem],
        cap: usize,
        dma_guard: &mut StreamSyncOnDrop<'_>,
    ) -> Result<()> {
        if items.is_empty() || d_dflash_aux.is_null() {
            return Ok(());
        }

        let h = self.cfg.hidden_size;
        let fc_in = self.fc_in_dim;
        let q_h = self.q_heads_local;
        let kv_h = self.kv_heads_local;
        let hd = self.cfg.head_dim;
        let q_dim = q_h * hd;
        let kv_dim = kv_h * hd;
        let kv_proj_out_dim = if self.has_nvfp4_qkv {
            q_dim + 2 * kv_dim
        } else {
            2 * kv_dim
        };
        let window = self.cfg.sliding_window as u32;
        let total = items.len();
        let cur_stream_raw = refs.stream.raw() as usize;

        let needs_ws_rebuild = match self.ctx_workspace.as_ref() {
            Some(ws) => !ws.can_host(cur_stream_raw, cap, self.need_w8a8_scratch),
            None => true,
        };
        if needs_ws_rebuild {
            if self.ctx_workspace.is_some() {
                let _ = refs.stream.synchronize();
                for rec in self.ctx_graph_records.values_mut() {
                    rec.graph
                        .get_mut()
                        .unwrap_or_else(|e| e.into_inner())
                        .clear();
                }
                self.ctx_graph_records.clear();
                self.ctx_workspace = None;
            }
            let ws = DFlash2SharedCtxWorkspace::new(
                &self.runtime,
                refs.stream,
                DFLASH2_CTX_GRAPH_MAX_TOKENS.max(cap),
                fc_in,
                h,
                kv_dim,
                kv_proj_out_dim,
                self.need_w8a8_scratch,
            )?;
            self.ctx_workspace = Some(ws);
        }

        let off_ring_i32 = align4(cap);
        let total_meta_i32 = off_ring_i32 + align4(cap);
        let total_meta_bytes = total_meta_i32 * 4;

        ensure_pinned_bytes(
            &self.staging.runtime,
            &mut self.staging.ctx_meta,
            total_meta_bytes,
        )?;
        {
            let meta_i32: &mut [i32] = bytemuck::cast_slice_mut(
                &mut self.staging.ctx_meta.as_mut_slice()[..total_meta_bytes],
            );
            for (idx, it) in items.iter().enumerate() {
                meta_i32[idx] = it.pos as i32;
                meta_i32[off_ring_i32 + idx] = (it.seq_slot * window + (it.pos % window)) as i32;
            }
            for idx in total..off_ring_i32 {
                meta_i32[idx] = 0;
            }
            for idx in total..align4(cap) {
                meta_i32[off_ring_i32 + idx] = -1;
            }
        }

        let runtime_arc = &self.runtime;
        let ws = self
            .ctx_workspace
            .as_ref()
            .expect("shared ctx workspace initialized");
        let rec = self
            .ctx_graph_records
            .entry(cap)
            .or_insert_with(|| DFlash2CtxGraphRecord::new(runtime_arc, cap));
        let meta_bytes = &self.staging.ctx_meta.as_slice()[..total_meta_bytes];
        let num_sms = self.num_sms;
        let decode_w8a8 = self.decode_w8a8;
        let humming_locks = if self.humming_locks.len() >= 65_536 * std::mem::size_of::<i32>() {
            self.humming_locks.raw_mut_ptr() as *mut i32
        } else {
            std::ptr::null_mut()
        };
        let qkv_split_tbl = &self.qkv_split_tbl;
        let use_sm75_transport = self.use_sm75_transport;
        let eps = self.cfg.rms_norm_eps;
        let rope_theta = self.cfg.rope_theta;
        let rotary_dim = self.rotary_dim;
        let fc_weight = &self.fc_weight;
        let hidden_norm = &self.hidden_norm;
        let layers = &self.layers;
        let kv_rings = &self.kv_rings;

        // Stage committed auxiliary rows into shared `ws.d_aux_in` (coalesced D2D runs)
        // + 1 single packed pinned H2D into shared `ws.d_meta`.
        let row_bytes = fc_in * 2;
        let mut i = 0usize;
        while i < total {
            let run_src = items[i].src_row;
            let mut run_len = 1usize;
            while i + run_len < total && items[i + run_len].src_row == run_src + run_len {
                run_len += 1;
            }
            unsafe {
                let src = (d_dflash_aux as *const u8).add(run_src * row_bytes) as *const c_void;
                let dst =
                    (ws.d_aux_in.raw_mut_ptr() as *mut u8).add(i * row_bytes) as *mut c_void;
                refs.runtime
                    .memcpy_d2d_async(dst, src, run_len * row_bytes, refs.stream)?;
            }
            i += run_len;
        }
        unsafe {
            dma_guard.arm();
            refs.runtime
                .memcpy_h2d_async(ws.d_meta.raw_mut_ptr(), meta_bytes, refs.stream)?;
        }

        let d_aux_ptr = ws.d_aux_in.as_ptr();
        let d_pos_ptr = ws.d_meta.as_ptr() as *const i32;
        let d_ring_ptr = unsafe { d_pos_ptr.add(off_ring_i32) };
        let d_proj_ptr = ws.d_proj.raw_mut_ptr();
        let d_norm_ptr = ws.d_norm.raw_mut_ptr();
        let d_kv_ptr = ws.d_kv.raw_mut_ptr();
        let d_k_ptr = ws.d_k.raw_mut_ptr();
        let d_v_ptr = ws.d_v.raw_mut_ptr();
        let d_act_q_ptr = ws.d_act_q.raw_mut_ptr() as *mut i8;
        let d_act_s_ptr = ws.d_act_s.raw_mut_ptr() as *mut f32;

        let launch_body = || unsafe {
            launch_ctx_kv_ops(
                refs,
                num_sms,
                decode_w8a8,
                humming_locks,
                qkv_split_tbl,
                use_sm75_transport,
                fc_weight,
                hidden_norm,
                layers,
                kv_rings,
                d_aux_ptr,
                d_pos_ptr,
                d_ring_ptr,
                d_proj_ptr,
                d_norm_ptr,
                d_kv_ptr,
                d_k_ptr,
                d_v_ptr,
                d_act_q_ptr,
                d_act_s_ptr,
                cap,
                h,
                fc_in,
                q_dim,
                kv_h,
                hd,
                eps,
                rotary_dim,
                rope_theta,
            )
        };

        let ctx_graph = rec.graph.get_mut().unwrap_or_else(|e| e.into_inner());
        if rec.captured && !rec.capture_failed {
            unsafe { ctx_graph.replay_key_on_raw_stream(cap, refs.stream.raw()) }
        } else if !rec.warmed_up {
            refs.cublas.set_stream(refs.stream)?;
            launch_body()?;
            rec.warmed_up = true;
            Ok(())
        } else if !rec.capture_failed {
            // G07 / #2032 dual `tp_sync` barrier: `stream.synchronize()` -> barrier 1 -> capture -> barrier 2
            // so no TP rank holds `libcuda`'s global graph-capture write-lock while a peer runs P2P!
            let mut pre_err: Option<Sm75Error> = refs.cublas.set_stream(refs.stream).err();
            if pre_err.is_none() {
                match refs.stream.synchronize() {
                    Ok(()) => dma_guard.disarm(),
                    Err(e) => pre_err = Some(e),
                }
            }
            let all_pre_ok = refs.tp_sync.barrier_all_ok(refs.rank, pre_err.is_none());
            if !all_pre_ok {
                rec.capture_failed = true;
                ctx_graph.clear();
                return Err(pre_err.unwrap_or_else(|| Sm75Error::Cuda {
                    code: -1,
                    msg: format!(
                        "DFlash2 context-KV CUDA Graph pre-capture failed on >=1 peer TP rank (cap={cap})"
                    ),
                }));
            }
            let cap_res = unsafe {
                ctx_graph.capture_key_on_raw_stream(cap, refs.stream.raw(), || launch_body())
            };
            let all_cap_ok = refs.tp_sync.barrier_all_ok(refs.rank, cap_res.is_ok());
            if all_cap_ok {
                rec.captured = true;
                tracing::info!(
                    rank = refs.rank,
                    cap,
                    "captured DFlash2 context-KV append CUDA Graph (shared workspace)"
                );
                unsafe { ctx_graph.replay_key_on_raw_stream(cap, refs.stream.raw()) }
            } else {
                rec.capture_failed = true;
                ctx_graph.clear();
                tracing::warn!(
                    rank = refs.rank,
                    cap,
                    err = ?cap_res.err(),
                    "DFlash2 context-KV CUDA Graph capture failed on >=1 TP rank; falling back to eager"
                );
                launch_body()
            }
        } else {
            refs.cublas.set_stream(refs.stream)?;
            launch_body()
        }
    }

    /// Append prefill chunk target auxiliary hidden states into all 5 DFlash2 SWA KV rings.
    /// When `cnt > sliding_window`, only the trailing `sliding_window` tokens are projected into
    /// the modulo ring while preserving exact `ctx_lens` and ring write pointers.
    #[allow(clippy::too_many_arguments)]
    pub fn on_prefill_context(
        &mut self,
        refs: &mut SpecRuntimeRefs<'_>,
        seq_slots: &[u32],
        seq_start_positions: &[u32],
        seq_token_counts: &[u32],
        d_dflash_aux: *const c_void,
    ) -> Result<()> {
        if seq_slots.is_empty() || d_dflash_aux.is_null() {
            return Ok(());
        }
        let n = seq_slots
            .len()
            .min(seq_start_positions.len())
            .min(seq_token_counts.len());
        let total: usize = seq_token_counts[..n].iter().map(|&c| c as usize).sum();
        if total == 0 {
            return Ok(());
        }
        for s in 0..n {
            if seq_start_positions[s] == 0 {
                let slot = (seq_slots[s] as usize) % self.max_seq_slots;
                self.adaptive_slots[slot].reset(self.num_spec_tokens);
                self.last_draft_dists[slot] = None;
            }
        }

        let items = build_prefill_context_kv_items(
            &seq_slots[..n],
            &seq_start_positions[..n],
            &seq_token_counts[..n],
            self.max_seq_slots,
            self.cfg.sliding_window,
            &mut self.ctx_lens,
        );
        if items.is_empty() {
            return Ok(());
        }

        self.pending_async_ctx.clear();
        self.wait_ctx_meta_ready()?;
        let mut dma_guard = StreamSyncOnDrop::new(refs.stream);
        dma_guard.arm();
        self.append_context_kv_items_eager(refs, d_dflash_aux, &items)?;
        // Synchronize prefill context KV upload before reusing `ctx_meta` pinned staging.
        refs.stream.synchronize()?;
        dma_guard.disarm();
        Ok(())
    }

    /// Append newly committed context KV (when `!d_dflash_aux.is_null()`), run the DFlash2
    /// block forward (respecting `config.is_causal` / `dflash_config.causal`) with SM75
    /// BF16-range transport or Muse `W4A16_NVFP4` Humming kernels and CUDA Graph replay, select
    /// top-16 candidates via shared `lm_head_tp`, and execute 1-launch batched all-edges + walk.
    #[allow(clippy::too_many_arguments)]
    pub fn propose_after_step(
        &mut self,
        refs: &mut SpecRuntimeRefs<'_>,
        seq_slots: &[u32],
        bonus_tokens: &[u32],
        next_positions: &[u32],
        row_offsets: &[usize],
        committed_counts: &[usize],
        d_dflash_aux: *const c_void,
    ) -> Result<Vec<Vec<u32>>> {
        let default_width = self.num_spec_tokens;
        self.propose_after_step_with_width(
            refs,
            seq_slots,
            bonus_tokens,
            next_positions,
            row_offsets,
            committed_counts,
            d_dflash_aux,
            default_width,
        )
    }

    /// Adaptive-width variant of [`Self::propose_after_step`]:
    /// - `draft_width == 0` (Plain decode fallback): still updates all 5 DFlash-2 SWA KV rings
    ///   with committed target residuals so draft KV history stays hot for instant recovery, then
    ///   returns empty draft slices without launching the 5-layer draft block.
    /// - `draft_width in 1..=self.num_spec_tokens`: executes the exact adaptive block
    ///   (`block_size = draft_width + 1`, or `self.cfg.block_size` at full width) with per-
    ///   `(batch_size, block_size)` CUDA Graph buckets.
    #[allow(clippy::too_many_arguments)]
    pub fn propose_after_step_with_width(
        &mut self,
        refs: &mut SpecRuntimeRefs<'_>,
        seq_slots: &[u32],
        bonus_tokens: &[u32],
        next_positions: &[u32],
        row_offsets: &[usize],
        committed_counts: &[usize],
        d_dflash_aux: *const c_void,
        draft_width: usize,
    ) -> Result<Vec<Vec<u32>>> {
        self.propose_after_step_with_width_and_sampling(
            refs,
            seq_slots,
            bonus_tokens,
            next_positions,
            row_offsets,
            committed_counts,
            d_dflash_aux,
            draft_width,
            None,
        )
    }

    /// Adaptive-width + optional temperature-matched sampling variant of [`Self::propose_after_step`]:
    /// - When `sampling_ctx` is `None` or every sequence has `temperature <= 1e-5`: executes the
    ///   exact greedy fast path (zero extra D2H, bit-for-bit identical CUDA Graph replay).
    /// - When any sequence has `temperature > 1e-5`: reuses the exact same `(batch_size, block_size)`
    ///   captured CUDA Graph, reads back globally merged candidates & edges, samples Markov-chained
    ///   draft tokens from temperature-matched `q_T`, and caches `q_T` per slot for lossless verify.
    #[allow(clippy::too_many_arguments)]
    pub fn propose_after_step_with_width_and_sampling(
        &mut self,
        refs: &mut SpecRuntimeRefs<'_>,
        seq_slots: &[u32],
        bonus_tokens: &[u32],
        next_positions: &[u32],
        row_offsets: &[usize],
        committed_counts: &[usize],
        d_dflash_aux: *const c_void,
        draft_width: usize,
        sampling_ctx: Option<DFlash2SamplingBatch<'_>>,
    ) -> Result<Vec<Vec<u32>>> {
        let batch_size = seq_slots.len();
        if batch_size == 0 || self.num_spec_tokens == 0 {
            return Ok(vec![Vec::new(); batch_size]);
        }
        let any_stochastic = sampling_ctx.is_some_and(|sb| {
            sb.sampling
                .iter()
                .take(batch_size)
                .any(|sp| sp.temperature > 1e-5)
        });
        if bonus_tokens.len() < batch_size
            || next_positions.len() < batch_size
            || row_offsets.len() < batch_size
            || committed_counts.len() < batch_size
        {
            return Err(Sm75Error::InvalidConfig(format!(
                "DFlash2 propose_after_step slice length mismatch for batch_size={batch_size}"
            )));
        }

        let k_steps = draft_width.min(self.num_spec_tokens);
        let vocab_local = refs.vocab_end.saturating_sub(refs.vocab_start) as usize;
        let h_cfg = self.cfg.hidden_size;
        if k_steps > 0 {
            let has_valid_shared_lm_head = self
                .shared_lm_head_int8
                .as_ref()
                .is_some_and(|lm| lm.weight.n == vocab_local && lm.weight.k == h_cfg)
                || matches!(
                    self.shared_target_lm_head,
                    Some(SharedTargetLmHead::Nvfp4 { .. })
                );
            if vocab_local == 0 || (!has_valid_shared_lm_head && refs.lm_head_tp.is_null()) {
                return Err(Sm75Error::InvalidConfig(
                    "DFlash2 requires valid shared lm_head_tp and non-zero vocab_local".to_string(),
                ));
            }
        }

        let mut dma_guard = StreamSyncOnDrop::new(refs.stream);
        let allow_cuda_graph = self.graph_enabled
            && crate::context::cuda_graph_enabled_for_config(refs.config)
            && refs.runtime.backend() == CudaBackend::RealCuda;

        // 1. Optional Context KV Append (skips rows already projected asynchronously by
        //    `launch_ctx_kv_async` during Verify D2H overlap; also runs when `k_steps == 0`
        //    so Plain decode keeps draft SWA KV history synchronized!).
        let prefilled = std::mem::take(&mut self.pending_async_ctx);
        if !d_dflash_aux.is_null() {
            let total_committed: usize = committed_counts[..batch_size].iter().sum();
            if total_committed > 0 {
                let mut items = Vec::with_capacity(total_committed);
                for s in 0..batch_size {
                    let slot = (seq_slots[s] as usize) % self.max_seq_slots;
                    let committed = committed_counts[s];
                    if committed == 0 {
                        continue;
                    }
                    let base_pos = next_positions[s].saturating_sub(committed as u32);
                    if base_pos == 0 {
                        self.ctx_lens[slot] = 0;
                    }
                    let skip_rows = prefilled
                        .get(s)
                        .and_then(|&(pslot, ppos, cov)| {
                            if pslot == slot as u32 && ppos == base_pos {
                                Some(cov.min(committed))
                            } else {
                                None
                            }
                        })
                        .unwrap_or(0);
                    for j in skip_rows..committed {
                        items.push(CtxKvItem {
                            src_row: row_offsets[s] + j,
                            seq_slot: slot as u32,
                            pos: base_pos + j as u32,
                        });
                    }
                    self.ctx_lens[slot] = next_positions[s];
                }
                if !items.is_empty() {
                    self.wait_ctx_meta_ready()?;
                    if let Some(cap) = if allow_cuda_graph {
                        select_ctx_graph_cap(items.len())
                    } else {
                        None
                    } {
                        self.append_context_kv_items_graph(
                            refs,
                            d_dflash_aux,
                            &items,
                            cap,
                            &mut dma_guard,
                        )?;
                    } else {
                        dma_guard.arm();
                        self.append_context_kv_items_eager(refs, d_dflash_aux, &items)?;
                    }
                }
            }
        }

        // Plain-decode maintenance mode: context KV is updated, skip draft generation.
        if k_steps == 0 {
            for &s in seq_slots {
                let slot = (s as usize) % self.max_seq_slots;
                self.last_draft_dists[slot] = None;
            }
            if dma_guard.armed {
                refs.stream.synchronize()?;
                dma_guard.disarm();
            }
            return Ok(vec![Vec::new(); batch_size]);
        }

        // 2. Pack all 5 draft metadata arrays (`ids`, `pos`, `slots`, `ctx_lens`, `anchors`)
        //    into 1 single 16B-aligned pinned H2D transfer!
        let block_size = if k_steps == self.num_spec_tokens {
            self.cfg.block_size
        } else {
            k_steps + 1
        };
        let t_draft = batch_size * block_size;
        let m_mask = batch_size * k_steps;
        let top_k = self.cfg.selector_top_k.max(1);
        let eff_top_k = top_k.min(vocab_local);
        let topk_elems = m_mask * eff_top_k;
        let off_topk_vals_elems = align4(topk_elems);
        let total_topk_packed_elems = off_topk_vals_elems + topk_elems;
        let rows_per_seq = 1 + k_steps.saturating_sub(1) * top_k;
        let total_edge_in_i32 = align4(batch_size) + align4(m_mask * top_k) + m_mask;
        let total_edge_elems = batch_size * rows_per_seq * top_k + m_mask * top_k;

        let h = self.cfg.hidden_size;
        let q_h = self.q_heads_local;
        let kv_h = self.kv_heads_local;
        let hd = self.cfg.head_dim;
        let q_dim = q_h * hd;
        let kv_dim = kv_h * hd;
        let conv_both_dim = 2 * self.cfg.conv_kernel_size * (h / self.cfg.conv_group_size);
        let inter_local = self.inter_local;

        let off_ids = 0usize;
        let off_pos = align4(t_draft);
        let off_slots = off_pos + align4(t_draft);
        let off_ctx = off_slots + align4(batch_size);
        let off_anchors = off_ctx + align4(batch_size);
        let total_meta_i32 = off_anchors + align4(batch_size);
        let total_meta_bytes = total_meta_i32 * 4;

        ensure_pinned_bytes(
            &self.staging.runtime,
            &mut self.staging.draft_meta,
            total_meta_bytes,
        )?;
        let mut chain_slots = [0u32; SPEC_DEVICE_CHAIN_MAX_BATCH];
        {
            let meta_i32: &mut [i32] = bytemuck::cast_slice_mut(
                &mut self.staging.draft_meta.as_mut_slice()[..total_meta_bytes],
            );
            for b in 0..batch_size {
                let slot = (seq_slots[b] as usize) % self.max_seq_slots;
                if b < SPEC_DEVICE_CHAIN_MAX_BATCH {
                    chain_slots[b] = slot as u32;
                }
                meta_i32[off_slots + b] = slot as i32;
                meta_i32[off_ctx + b] = self.ctx_lens[slot] as i32;
                meta_i32[off_anchors + b] = bonus_tokens[b] as i32;

                let row_base = b * block_size;
                meta_i32[off_ids + row_base] = bonus_tokens[b] as i32;
                for j in 1..block_size {
                    meta_i32[off_ids + row_base + j] = self.cfg.mask_token_id as i32;
                }
                let pos0 = next_positions[b];
                for j in 0..block_size {
                    meta_i32[off_pos + row_base + j] = (pos0 + j as u32) as i32;
                }
            }
        }

        // 3. `pr/07` Shared-Workspace CUDA Graph Fast Path (5-layer draft + h_sel + lm_head_tp +
        //    topk, PLUS in-graph `sm75_p2p_spec_selector_graph` for zero-sync `B=1..4` device-chain!).
        let p2p_ok = refs.world_size <= 1
            || refs.p2p_buffers.is_some_and(|p| p.peers_initialized);
        let use_draft_graph = allow_cuda_graph
            && batch_size <= DFLASH2_DRAFT_GRAPH_MAX_BATCH
            && p2p_ok;

        if use_draft_graph {
            let (lm_head_ptr, lm_head_scale_ptr, lm_head_scale2_ptr, lm_head_mode_u8) =
                if let Some(SharedTargetLmHead::Nvfp4 {
                    repacked_addr,
                    scale_addr,
                    scale2_addr,
                    ..
                }) = self.shared_target_lm_head.as_ref()
                {
                    (*repacked_addr, *scale_addr, *scale2_addr, 3u8)
                } else {
                    match self
                        .shared_lm_head_int8
                        .as_ref()
                        .filter(|lm| lm.weight.n == vocab_local && lm.weight.k == h)
                    {
                        Some(lm) => (
                            lm.weight.qweight_flat.as_ptr() as usize,
                            lm.weight.w_scale.as_ptr() as usize,
                            0usize,
                            match lm.mode {
                                LmHeadQuantMode::Fp16 => 0u8,
                                LmHeadQuantMode::W8A16 => 1u8,
                                LmHeadQuantMode::Int8Group128 => 2u8,
                            },
                        ),
                        None => (refs.lm_head_tp as usize, 0usize, 0usize, 0u8),
                    }
                };
            let (embed_ptr, embed_scale_addr, embed_is_nvfp4) = match self.shared_nvfp4_embed {
                Some(emb) => (emb.w_packed_addr, emb.w_scale_fp8_addr, true),
                None => (refs.embed_tokens_tp as usize, 0usize, false),
            };
            let bindings = DFlash2DraftGraphBindings {
                stream_raw: refs.stream.raw() as usize,
                embed_tokens_tp: embed_ptr,
                embed_scale_addr,
                embed_is_nvfp4,
                lm_head_tp: lm_head_ptr,
                lm_head_scale: lm_head_scale_ptr,
                lm_head_scale2: lm_head_scale2_ptr,
                lm_head_mode: lm_head_mode_u8,
                vocab_start: refs.vocab_start,
                vocab_end: refs.vocab_end,
                world_size: refs.world_size,
                p2p_staging_addr: refs
                    .p2p_buffers
                    .map_or(0, |p| p.local_staging.device_addr()),
            };
            let slot_key = (batch_size, block_size);
            let graph_key = (batch_size << 8) | (block_size & 0xFF);
            let inline_selector = can_inline_p2p_spec_selector_graph(
                refs,
                &self.selector,
                batch_size,
                k_steps,
                top_k,
                eff_top_k,
            );
            let selector_path_mode: i32 = env_dflash2_viterbi_path_mode();

            let needs_ws_rebuild = match self.draft_workspace.as_ref() {
                Some(ws) => !ws.can_host(
                    bindings,
                    batch_size,
                    t_draft,
                    m_mask,
                    total_meta_i32,
                    total_topk_packed_elems,
                    total_edge_in_i32,
                    total_edge_elems,
                    self.need_w8a8_scratch,
                ),
                None => true,
            };
            if needs_ws_rebuild {
                if self.draft_workspace.is_some() {
                    let _ = refs.stream.synchronize();
                    for rec in self.draft_graph_records.values_mut() {
                        rec.graph
                            .get_mut()
                            .unwrap_or_else(|e| e.into_inner())
                            .clear();
                    }
                    self.draft_graph_records.clear();
                    self.draft_workspace = None;
                }
                // High-water-mark sizing covers `B=1..4` and all widths `1/2/3/5/8/16` in ONE allocation!
                let hwm_batch =
                    batch_size.max(SPEC_DEVICE_CHAIN_MAX_BATCH.min(self.max_seq_slots.max(1)));
                let hwm_block = block_size.max(self.cfg.block_size.max(2));
                let hwm_k_steps = k_steps.max(self.num_spec_tokens.max(1));
                let ws = DFlash2SharedDraftWorkspace::new(
                    &self.runtime,
                    bindings,
                    hwm_batch,
                    hwm_block,
                    hwm_k_steps,
                    h,
                    q_dim,
                    kv_dim,
                    conv_both_dim,
                    inter_local,
                    self.selector.rank_local,
                    vocab_local,
                    top_k,
                    eff_top_k,
                    self.use_sm75_transport,
                    self.need_w8a8_scratch,
                )?;
                self.draft_workspace = Some(ws);
            }

            let runtime_arc = &self.runtime;
            let ws = self
                .draft_workspace
                .as_ref()
                .expect("shared draft workspace initialized");
            let rec = self
                .draft_graph_records
                .entry(slot_key)
                .or_insert_with(|| {
                    DFlash2DraftGraphRecord::new(
                        runtime_arc,
                        graph_key,
                        inline_selector,
                        selector_path_mode,
                    )
                });
            if rec.selector_in_graph != inline_selector
                || rec.selector_path_mode != selector_path_mode
            {
                let _ = refs.stream.synchronize();
                rec.graph
                    .get_mut()
                    .unwrap_or_else(|e| e.into_inner())
                    .clear();
                rec.selector_in_graph = inline_selector;
                rec.selector_path_mode = selector_path_mode;
                rec.warmed_up = false;
                rec.captured = false;
                rec.capture_failed = false;
            }

            let staging = &mut self.staging;
            let device_chain = &mut self.device_chain;
            let last_draft_dists = &mut self.last_draft_dists;
            let max_seq_slots = self.max_seq_slots;
            let cfg = &self.cfg;
            let layers = &self.layers;
            let kv_rings = &self.kv_rings;
            let selector = &self.selector;
            let final_norm = &self.final_norm;
            let mask_embedding = self.mask_embedding.as_ref();
            let shared_lm_head = self
                .shared_lm_head_int8
                .as_ref()
                .filter(|lm| lm.weight.n == vocab_local && lm.weight.k == h);
            let shared_target_lm_head = self.shared_target_lm_head.as_ref();
            let shared_nvfp4_embed = self.shared_nvfp4_embed;
            let num_sms = self.num_sms;
            let decode_w8a8 = self.decode_w8a8;
            let humming_locks = if self.humming_locks.len() >= 65_536 * std::mem::size_of::<i32>()
            {
                self.humming_locks.raw_mut_ptr() as *mut i32
            } else {
                std::ptr::null_mut()
            };
            let qkv_split_tbl = &self.qkv_split_tbl;
            let use_sm75_transport = self.use_sm75_transport;
            let mlp_accum_limit = self.mlp_accum_limit;
            let rotary_dim = self.rotary_dim;

            let refs_ref: &SpecRuntimeRefs<'_> = &*refs;
            let h2d_res = unsafe {
                dma_guard.arm();
                refs_ref.runtime.memcpy_h2d_async(
                    ws.d_draft_meta.raw_mut_ptr(),
                    &staging.draft_meta.as_slice()[..total_meta_bytes],
                    refs_ref.stream,
                )
            };

            let bufs = ws.as_bufs(off_pos, off_slots, off_ctx, off_topk_vals_elems);
            let d_edge_in_ptr = ws.d_edge_in.raw_mut_ptr();
            let d_edge_out_ptr = ws.d_edge_out.raw_mut_ptr();
            let off_cands_i32 = align4(batch_size);
            let off_drafts_i32 = off_cands_i32 + align4(m_mask * top_k);
            let d_anchor_ids_ptr = unsafe { bufs.d_draft_ids.add(off_anchors) };
            let d_out_cand_ids_ptr = unsafe { (d_edge_in_ptr as *mut i32).add(off_cands_i32) };
            let d_out_draft_tokens_ptr =
                unsafe { (d_edge_in_ptr as *mut i32).add(off_drafts_i32) };
            let logit_softcap = cfg.final_logit_softcapping.unwrap_or(0.0f32);

            let launch_body = || unsafe {
                launch_draft_propose_ops(
                    refs_ref,
                    num_sms,
                    decode_w8a8,
                    humming_locks,
                    qkv_split_tbl,
                    cfg,
                    layers,
                    kv_rings,
                    selector,
                    final_norm,
                    mask_embedding,
                    shared_lm_head,
                    shared_target_lm_head,
                    shared_nvfp4_embed,
                    q_h,
                    kv_h,
                    inter_local,
                    rotary_dim,
                    use_sm75_transport,
                    mlp_accum_limit,
                    batch_size,
                    block_size,
                    k_steps,
                    eff_top_k,
                    vocab_local,
                    bufs,
                )?;
                if inline_selector {
                    let ws_i32 = refs_ref.world_size.max(1) as i32;
                    let (peer_buf_ptrs, peer_flag_ptrs, local_staging, local_flags, epoch_ptr) =
                        if ws_i32 > 1 {
                            let p2p = refs_ref
                                .p2p_buffers
                                .expect("inline_selector checked p2p_buffers");
                            (
                                p2p.peer_buf_ptrs.as_ptr() as *const u64,
                                p2p.peer_flag_ptrs.as_ptr() as *const u64,
                                p2p.local_staging.raw_mut_ptr(),
                                p2p.local_flags.raw_mut_ptr() as *mut u32,
                                p2p.epoch.raw_mut_ptr() as *mut u64,
                            )
                        } else {
                            (
                                std::ptr::null(),
                                std::ptr::null(),
                                std::ptr::null_mut(),
                                std::ptr::null_mut(),
                                std::ptr::null_mut(),
                            )
                        };
                    refs_ref.aot.p2p_spec_selector_graph(
                        d_anchor_ids_ptr,
                        bufs.d_topk_ids as *const i32,
                        bufs.d_topk_vals as *const f32,
                        bufs.d_h_sel as *const c_void,
                        selector.predecessor_codebook.as_ptr(),
                        selector.successor_codebook.as_ptr(),
                        d_out_draft_tokens_ptr,
                        d_out_cand_ids_ptr,
                        d_edge_out_ptr as *mut f32,
                        peer_buf_ptrs,
                        peer_flag_ptrs,
                        local_staging,
                        local_flags,
                        epoch_ptr,
                        batch_size as i32,
                        k_steps as i32,
                        top_k as i32,
                        eff_top_k as i32,
                        selector.rank_local as i32,
                        selector.codebook_vocab as i32,
                        cfg.output_multiplier,
                        logit_softcap,
                        selector_path_mode,
                        ws_i32,
                        refs_ref.rank as i32,
                        refs_ref.stream.raw(),
                    )?;
                }
                Ok(())
            };

            let draft_graph = rec.graph.get_mut().unwrap_or_else(|e| e.into_inner());
            if rec.captured && !rec.capture_failed {
                h2d_res?;
                unsafe {
                    draft_graph.replay_key_on_raw_stream(graph_key, refs_ref.stream.raw())?;
                }
            } else if !rec.warmed_up {
                // 1st call for this (batch_size, block_size): warm up cuBLAS/Humming heuristics eagerly.
                h2d_res?;
                refs_ref.cublas.set_stream(refs_ref.stream)?;
                launch_body()?;
                rec.warmed_up = true;
            } else if !rec.capture_failed {
                // 2nd call: collect H2D / cublas / sync status BEFORE the TP barrier so a
                // single-rank error never strands sibling TP ranks in `Barrier::wait()`.
                let mut pre_err: Option<Sm75Error> = h2d_res.err();
                if pre_err.is_none() {
                    if let Err(e) = refs_ref.cublas.set_stream(refs_ref.stream) {
                        pre_err = Some(e);
                    }
                }
                if pre_err.is_none() {
                    match refs_ref.stream.synchronize() {
                        Ok(()) => dma_guard.disarm(),
                        Err(e) => pre_err = Some(e),
                    }
                }
                let local_pre_ok = if pre_err.is_none() { 1.0f32 } else { 0.0f32 };
                let sum_pre_ok =
                    refs_ref.tp_sync.sum_f32_slice(refs_ref.rank, &[local_pre_ok])[0];
                let all_pre_ok = sum_pre_ok >= (refs_ref.world_size.max(1) as f32) - 0.5;
                if !all_pre_ok {
                    rec.capture_failed = true;
                    draft_graph.clear();
                    return Err(pre_err.unwrap_or_else(|| Sm75Error::Cuda {
                        code: -1,
                        msg: format!(
                            "DFlash2 draft CUDA Graph pre-capture failed on >=1 peer TP rank (batch_size={batch_size}, block_size={block_size})"
                        ),
                    }));
                }

                let cap_res = unsafe {
                    draft_graph.capture_key_on_raw_stream(
                        graph_key,
                        refs_ref.stream.raw(),
                        || launch_body(),
                    )
                };
                let local_ok = if cap_res.is_ok() { 1.0f32 } else { 0.0f32 };
                let sum_ok = refs_ref.tp_sync.sum_f32_slice(refs_ref.rank, &[local_ok])[0];
                let all_ranks_ok = sum_ok >= (refs_ref.world_size.max(1) as f32) - 0.5;

                if all_ranks_ok {
                    rec.captured = true;
                    tracing::info!(
                        rank = refs_ref.rank,
                        batch_size,
                        block_size,
                        t_draft,
                        m_mask,
                        inline_selector,
                        shared_ws_mib = format_args!("{:.1}", ws.vram_bytes() as f64 / (1024.0 * 1024.0)),
                        "captured DFlash2 draft CUDA Graph (pr/07 shared workspace)"
                    );
                    unsafe {
                        draft_graph.replay_key_on_raw_stream(graph_key, refs_ref.stream.raw())?;
                    }
                } else {
                    rec.capture_failed = true;
                    draft_graph.clear();
                    tracing::warn!(
                        rank = refs_ref.rank,
                        batch_size,
                        block_size,
                        err = ?cap_res.err(),
                        "DFlash2 draft CUDA Graph capture failed on >=1 TP rank; falling back to eager"
                    );
                    launch_body()?;
                }
            } else {
                h2d_res?;
                refs_ref.cublas.set_stream(refs_ref.stream)?;
                launch_body()?;
            }

            if inline_selector {
                if !any_stochastic {
                    for &s in seq_slots {
                        let slot = (s as usize) % max_seq_slots;
                        last_draft_dists[slot] = None;
                    }
                    let _ = device_chain.begin_device_draft(
                        batch_size,
                        k_steps,
                        &chain_slots[..batch_size],
                        d_out_draft_tokens_ptr as usize,
                        true,
                    );
                    let draft_out_bytes = m_mask * 4;
                    ensure_pinned_bytes(&staging.runtime, &mut staging.edge_out, draft_out_bytes)?;
                    unsafe {
                        dma_guard.arm();
                        refs_ref.runtime.memcpy_d2h_async(
                            &mut staging.edge_out.as_mut_slice()[..draft_out_bytes],
                            d_out_draft_tokens_ptr as *const c_void,
                            refs_ref.stream,
                        )?;
                    }
                    refs_ref.stream.synchronize()?;
                    dma_guard.disarm();
                    let h_drafts: &[i32] =
                        bytemuck::cast_slice(&staging.edge_out.as_slice()[..draft_out_bytes]);
                    let mut chosen: Vec<Vec<u32>> = vec![vec![0u32; k_steps]; batch_size];
                    for b in 0..batch_size {
                        for step in 0..k_steps {
                            chosen[b][step] = h_drafts[b * k_steps + step].max(0) as u32;
                        }
                    }
                    return Ok(chosen);
                }

                // Stochastic (`temperature > 0`) path reuses the exact same captured CUDA Graph
                // (`0` extra graph captures / `0` extra TP barriers!) and reads back the already-
                // merged global `out_cand_ids` + `[edges_f32, unary_f32]` to sample from `q_T`.
                device_chain.reset();
                let cand_bytes = m_mask * top_k * 4;
                let total_edges = batch_size * rows_per_seq * top_k;
                let edges_and_unary_elems = total_edges + m_mask * top_k;
                let edges_and_unary_bytes = edges_and_unary_elems * 4;
                ensure_pinned_bytes(&staging.runtime, &mut staging.topk_packed, cand_bytes)?;
                ensure_pinned_bytes(
                    &staging.runtime,
                    &mut staging.edge_out,
                    edges_and_unary_bytes,
                )?;
                unsafe {
                    dma_guard.arm();
                    refs_ref.runtime.memcpy_d2h_async(
                        &mut staging.topk_packed.as_mut_slice()[..cand_bytes],
                        d_out_cand_ids_ptr as *const c_void,
                        refs_ref.stream,
                    )?;
                    refs_ref.runtime.memcpy_d2h_async(
                        &mut staging.edge_out.as_mut_slice()[..edges_and_unary_bytes],
                        d_edge_out_ptr as *const c_void,
                        refs_ref.stream,
                    )?;
                }
                refs_ref.stream.synchronize()?;
                dma_guard.disarm();

                let h_cand_ids: &[i32] =
                    bytemuck::cast_slice(&staging.topk_packed.as_slice()[..cand_bytes]);
                let h_edge_and_unary: &[f32] =
                    bytemuck::cast_slice(&staging.edge_out.as_slice()[..edges_and_unary_bytes]);
                let edge_global = &h_edge_and_unary[..total_edges];
                let unary_global = &h_edge_and_unary[total_edges..edges_and_unary_elems];
                let (chosen, cached) = select_draft_paths_with_sampling(
                    h_cand_ids,
                    unary_global,
                    edge_global,
                    batch_size,
                    k_steps,
                    top_k,
                    sampling_ctx,
                );
                for (b, dist_opt) in cached.into_iter().enumerate() {
                    let slot = (seq_slots[b] as usize) % max_seq_slots;
                    last_draft_dists[slot] = dist_opt;
                }
                return Ok(chosen);
            }

            let d_h_sel_ptr = ws.d_h_sel.as_ptr();
            let d_topk_packed_ptr = ws.d_topk_packed.as_ptr();
            let (chosen, cached) = finish_topk_and_all_edges(
                refs_ref,
                cfg,
                selector,
                staging,
                &mut dma_guard,
                bonus_tokens,
                batch_size,
                k_steps,
                top_k,
                eff_top_k,
                off_topk_vals_elems,
                total_topk_packed_elems,
                d_h_sel_ptr,
                d_topk_packed_ptr,
                d_edge_in_ptr,
                d_edge_out_ptr,
                sampling_ctx,
            )?;
            for (b, dist_opt) in cached.into_iter().enumerate() {
                let slot = (seq_slots[b] as usize) % max_seq_slots;
                last_draft_dists[slot] = dist_opt;
            }
            return Ok(chosen);
        }

        // 4. Eager Fallback Path (`MockCpu`, `SM75_DFLASH2_DISABLE_GRAPH=1`, `!enable_cuda_graph`, or `B > 16`).
        let cfg = &self.cfg;
        let layers = &self.layers;
        let kv_rings = &self.kv_rings;
        let selector = &self.selector;
        let final_norm = &self.final_norm;
        let mask_embedding = self.mask_embedding.as_ref();
        let shared_lm_head = self
            .shared_lm_head_int8
            .as_ref()
            .filter(|lm| lm.weight.n == vocab_local && lm.weight.k == h);
        let shared_target_lm_head = self.shared_target_lm_head.as_ref();
        let shared_nvfp4_embed = self.shared_nvfp4_embed;
        let num_sms = self.num_sms;
        let decode_w8a8 = self.decode_w8a8;
        let humming_locks = if self.humming_locks.len() >= 65_536 * std::mem::size_of::<i32>() {
            self.humming_locks.raw_mut_ptr() as *mut i32
        } else {
            std::ptr::null_mut()
        };
        let qkv_split_tbl = &self.qkv_split_tbl;
        let need_w8a8_scratch = self.need_w8a8_scratch;
        let use_sm75_transport = self.use_sm75_transport;
        let mlp_accum_limit = self.mlp_accum_limit;
        let rotary_dim = self.rotary_dim;
        let staging = &mut self.staging;

        let step_mark = refs.arena.checkpoint();
        let result = (|refs: &mut SpecRuntimeRefs<'_>,
                       staging: &mut DFlash2PinnedStaging,
                       dma_guard: &mut StreamSyncOnDrop<'_>|
         -> Result<(Vec<Vec<u32>>, Vec<Option<CachedDFlash2DraftDist>>)> {
            let d_draft_meta = refs.arena.alloc_typed::<i32>(total_meta_i32)?;
            let d_x_f16 = refs.arena.alloc(t_draft * h * 2)?;
            let d_res_f32 = refs.arena.alloc_typed::<f32>(t_draft * h)?;
            let d_h_f16 = refs.arena.alloc(t_draft * h * 2)?;
            let d_h_f32 = refs.arena.alloc_typed::<f32>(t_draft * h)?;
            let d_delta_both = refs.arena.alloc(t_draft * conv_both_dim * 2)?;
            let d_conv_in = refs.arena.alloc(t_draft * h * 2)?;
            let d_qkv = refs.arena.alloc(t_draft * (q_dim + 2 * kv_dim) * 2)?;
            let d_q = refs.arena.alloc(t_draft * q_dim * 2)?;
            let d_k = refs.arena.alloc(t_draft * kv_dim * 2)?;
            let d_v = refs.arena.alloc(t_draft * kv_dim * 2)?;
            let d_attn_out = refs.arena.alloc(t_draft * q_dim * 2)?;
            let d_o_local = refs.arena.alloc(t_draft * h * 2)?;
            let d_o_reduced = refs.arena.alloc(t_draft * h * 2)?;
            let ws_eager = refs.world_size.max(1) as usize;
            let desired_peer_elems = if ws_eager > 1
                && ws_eager <= 8
                && refs.aot.has_dflash_sum_peer_fp16()
            {
                ws_eager.saturating_mul(t_draft).saturating_mul(h)
            } else {
                0
            };
            let (d_peer_gather, peer_gather_cap_elems) =
                if desired_peer_elems > 0 && desired_peer_elems.saturating_mul(2) <= (16 << 20) {
                    (refs.arena.alloc(desired_peer_elems * 2)?, desired_peer_elems)
                } else {
                    (refs.arena.alloc(16)?, 0)
                };
            let d_gu = refs.arena.alloc(t_draft * (2 * inter_local) * 2)?;
            let d_act = refs.arena.alloc(t_draft * inter_local * 2)?;
            let max_k = h.max(q_dim).max(inter_local);
            let max_groups = (max_k / INT8_GROUP_SIZE).max(1);
            let d_act_q = refs.arena.alloc(if need_w8a8_scratch {
                (t_draft * max_k).max(16)
            } else {
                16
            })?;
            let d_act_s = refs.arena.alloc_typed::<f32>(if need_w8a8_scratch {
                (t_draft * max_groups).max(1)
            } else {
                1
            })?;
            let ws = refs.world_size.max(1) as usize;
            let d_scales_local = refs
                .arena
                .alloc_typed::<f32>(if use_sm75_transport { t_draft } else { 1 })?;
            let d_scales_gathered = refs.arena.alloc_typed::<f32>(
                if use_sm75_transport && ws > 1 {
                    t_draft * ws
                } else {
                    1
                },
            )?;
            let d_scales_shared = refs.arena.alloc_typed::<f32>(
                if use_sm75_transport && ws > 1 {
                    t_draft
                } else {
                    1
                },
            )?;
            let d_mask = if batch_size > 1 {
                Some(refs.arena.alloc(m_mask * h * 2)?)
            } else {
                None
            };
            let d_h_sel = refs.arena.alloc(m_mask * selector.rank_local * 2)?;
            let lm_chunk = m_mask.min(DFLASH2_LM_HEAD_CHUNK_ROWS).max(1);
            let d_lm_logits = refs.arena.alloc(lm_chunk * vocab_local * 2)?;
            let d_topk_packed = refs.arena.alloc_typed::<i32>(total_topk_packed_elems)?;

            let rows_per_seq = 1 + (k_steps - 1) * top_k;
            let total_edge_in_i32 = align4(batch_size) + align4(m_mask * top_k) + m_mask;
            let total_edge_elems = batch_size * rows_per_seq * top_k + m_mask * top_k;
            let d_edge_in = refs.arena.alloc_typed::<i32>(total_edge_in_i32)?;
            let d_edge_out = refs.arena.alloc_typed::<f32>(total_edge_elems)?;

            let d_draft_ids = d_draft_meta.as_ptr() as *const i32;
            let d_topk_ids = d_topk_packed.as_mut_ptr() as *mut i32;
            let d_topk_vals =
                unsafe { (d_topk_packed.as_mut_ptr() as *mut f32).add(off_topk_vals_elems) };
            let bufs = DFlash2DraftBufs {
                d_draft_ids,
                d_draft_pos: unsafe { d_draft_ids.add(off_pos) },
                d_seq_slots: unsafe { d_draft_ids.add(off_slots) },
                d_ctx_lens: unsafe { d_draft_ids.add(off_ctx) },
                d_x_f16: d_x_f16.as_mut_ptr(),
                d_res_f32: d_res_f32.as_mut_ptr() as *mut f32,
                d_h_f16: d_h_f16.as_mut_ptr(),
                d_h_f32: d_h_f32.as_mut_ptr(),
                d_delta_both: d_delta_both.as_mut_ptr(),
                d_conv_in: d_conv_in.as_mut_ptr(),
                d_qkv: d_qkv.as_mut_ptr(),
                d_q: d_q.as_mut_ptr(),
                d_k: d_k.as_mut_ptr(),
                d_v: d_v.as_mut_ptr(),
                d_attn_out: d_attn_out.as_mut_ptr(),
                d_o_local: d_o_local.as_mut_ptr(),
                d_o_reduced: d_o_reduced.as_mut_ptr(),
                d_peer_gather: d_peer_gather.as_mut_ptr(),
                peer_gather_cap_elems,
                d_gu: d_gu.as_mut_ptr(),
                d_act: d_act.as_mut_ptr(),
                d_act_q: d_act_q.as_mut_ptr() as *mut i8,
                d_act_s: d_act_s.as_mut_ptr() as *mut f32,
                d_scales_local: d_scales_local.as_mut_ptr() as *mut f32,
                d_scales_gathered: d_scales_gathered.as_mut_ptr() as *mut f32,
                d_scales_shared: d_scales_shared.as_mut_ptr() as *mut f32,
                d_mask: d_mask.map_or(std::ptr::null_mut(), |s| s.as_mut_ptr()),
                d_h_sel: d_h_sel.as_mut_ptr(),
                d_lm_logits: d_lm_logits.as_mut_ptr(),
                d_topk_ids,
                d_topk_vals,
            };

            unsafe {
                dma_guard.arm();
                refs.runtime.memcpy_h2d_async(
                    d_draft_meta.as_mut_ptr(),
                    &staging.draft_meta.as_slice()[..total_meta_bytes],
                    refs.stream,
                )?;
                launch_draft_propose_ops(
                    refs,
                    num_sms,
                    decode_w8a8,
                    humming_locks,
                    qkv_split_tbl,
                    cfg,
                    layers,
                    kv_rings,
                    selector,
                    final_norm,
                    mask_embedding,
                    shared_lm_head,
                    shared_target_lm_head,
                    shared_nvfp4_embed,
                    q_h,
                    kv_h,
                    inter_local,
                    rotary_dim,
                    use_sm75_transport,
                    mlp_accum_limit,
                    batch_size,
                    block_size,
                    k_steps,
                    eff_top_k,
                    vocab_local,
                    bufs,
                )?;
            }

            finish_topk_and_all_edges(
                refs,
                cfg,
                selector,
                staging,
                dma_guard,
                bonus_tokens,
                batch_size,
                k_steps,
                top_k,
                eff_top_k,
                off_topk_vals_elems,
                total_topk_packed_elems,
                d_h_sel.as_ptr(),
                d_topk_packed.as_ptr(),
                d_edge_in.as_mut_ptr(),
                d_edge_out.as_mut_ptr(),
                sampling_ctx,
            )
        })(refs, staging, &mut dma_guard);

        drop(dma_guard);
        refs.arena.restore(step_mark);
        let (chosen, cached) = result?;
        for (b, dist_opt) in cached.into_iter().enumerate() {
            let slot = (seq_slots[b] as usize) % self.max_seq_slots;
            self.last_draft_dists[slot] = dist_opt;
        }
        Ok(chosen)
    }
}

#[cfg(test)]

mod tests {
    use super::*;
    use crate::common::gemm::{
        select_int8_dispatch_path, select_w8a8_dispatch_path, Int8DispatchPath,
        Int8W8A8DispatchPath,
    };
    use crate::common::weights::quantize_and_upload_lm_head_weight;
    use sm75_cuda::DEFAULT_MOCK_T10_MEM_BYTES;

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
    fn dflash2_config_parses_real_qwen4_dflash2_schema() {
        let json = r#"{
            "hidden_size": 2048,
            "intermediate_size": 6144,
            "num_hidden_layers": 5,
            "num_attention_heads": 16,
            "num_key_value_heads": 2,
            "head_dim": 128,
            "sliding_window": 2048,
            "torch_dtype": "bfloat16",
            "rms_norm_eps": 1e-6,
            "rope_theta": 10000000.0,
            "partial_rotary_factor": 1.0,
            "vocab_size": 248320,
            "dflash_config": {
                "block_size": 8,
                "mask_token_id": 248077,
                "target_layer_ids": [19, 23, 27, 31, 35],
                "conv_kernel_size": 2,
                "conv_group_size": 16,
                "selector_rank": 256,
                "selector_top_k": 16,
                "attention_value_scale": 0.70710678,
                "output_multiplier": 1.25,
                "input_embedding_scale": 0.9,
                "final_logit_softcapping": 30.0
            }
        }"#;
        let cfg = DFlash2DraftConfig::from_json_str(json).unwrap();
        assert_eq!(cfg.hidden_size, 2048);
        assert_eq!(cfg.num_hidden_layers, 5);
        assert!(!cfg.is_causal);
        assert!(cfg.is_neox_style);
        assert!(cfg.is_bf16_checkpoint);
        assert!((cfg.attention_value_scale - 0.70710678).abs() < 1e-6);
        assert_eq!(cfg.block_size, 8);
        assert_eq!(cfg.mask_token_id, 248_077);
        assert_eq!(cfg.target_layer_ids, vec![19, 23, 27, 31, 35]);
        assert_eq!(cfg.conv_kernel_size, 2);
        assert_eq!(cfg.conv_group_size, 16);
        assert_eq!(cfg.selector_rank, 256);
        assert_eq!(cfg.selector_top_k, 16);
        assert!((cfg.output_multiplier - 1.25).abs() < 1e-6);
        assert!((cfg.input_embedding_scale - 0.9).abs() < 1e-6);
        assert_eq!(cfg.final_logit_softcapping, Some(30.0));

        // Verify explicit top-level `is_causal` & `is_neox_style` parsing + graph cap buckets.
        let causal_json = r#"{"is_causal": true, "is_neox_style": false, "dflash_config": {"causal": false}}"#;
        let causal_cfg = DFlash2DraftConfig::from_json_str(causal_json).unwrap();
        assert!(causal_cfg.is_causal);
        assert!(!causal_cfg.is_neox_style);
        assert_eq!(select_ctx_graph_cap(0), None);
        assert_eq!(select_ctx_graph_cap(1), Some(8));
        assert_eq!(select_ctx_graph_cap(8), Some(8));
        assert_eq!(select_ctx_graph_cap(9), Some(16));
        assert_eq!(select_ctx_graph_cap(32), Some(32));
        assert_eq!(select_ctx_graph_cap(64), Some(64));
        assert_eq!(select_ctx_graph_cap(65), None);
    }

    #[test]
    fn dflash2_drafter_is_send_and_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<Qwen4DFlash2GpuDrafter>();
    }

    #[test]
    fn dflash2_loads_real_bf16_safetensors_and_shards_tp4_correctly() {
        let dir = std::env::temp_dir().join(format!(
            "sm75_dflash2_unit_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let h = 64usize;
        let inter = 128usize;
        let layers = 2usize;
        let q_heads = 16usize;
        let kv_heads = 2usize;
        let hd = 4usize;
        let taps = 2usize;
        let group_size = 16usize;
        let num_groups = h / group_size; // 4
        let rank_sel = 16usize;
        let vocab = 32usize;
        let fc_in = h * 5;

        let cfg_json = serde_json::json!({
            "hidden_size": h,
            "intermediate_size": inter,
            "num_hidden_layers": layers,
            "num_attention_heads": q_heads,
            "num_key_value_heads": kv_heads,
            "head_dim": hd,
            "sliding_window": 32,
            "torch_dtype": "bfloat16",
            "rms_norm_eps": 1e-6,
            "rope_theta": 10_000_000.0,
            "partial_rotary_factor": 1.0,
            "vocab_size": vocab,
            "dflash_config": {
                "block_size": 8,
                "mask_token_id": 7,
                "target_layer_ids": [19, 23, 27, 31, 35],
                "conv_kernel_size": taps,
                "conv_group_size": group_size,
                "selector_rank": rank_sel,
                "selector_top_k": 4,
                "attention_value_scale": 1.0,
                "output_multiplier": 1.0,
                "input_embedding_scale": 1.0
            }
        });
        std::fs::write(dir.join("config.json"), cfg_json.to_string()).unwrap();

        let bf16_zeros = |n: usize| vec![0u8; n * 2];
        let mut owned: BTreeMap<String, (Vec<usize>, Vec<u8>)> = BTreeMap::new();
        owned.insert("fc.weight".into(), (vec![h, fc_in], bf16_zeros(h * fc_in)));
        owned.insert("hidden_norm.weight".into(), (vec![h], bf16_zeros(h)));
        owned.insert("norm.weight".into(), (vec![h], bf16_zeros(h)));
        for l in 0..layers {
            let p = format!("layers.{l}.");
            owned.insert(format!("{p}input_layernorm.weight"), (vec![h], bf16_zeros(h)));
            owned.insert(
                format!("{p}post_attention_layernorm.weight"),
                (vec![h], bf16_zeros(h)),
            );
            for c in ["attention_conv", "mlp_conv"] {
                owned.insert(
                    format!("{p}{c}.base_kernel"),
                    (vec![2, taps, h], bf16_zeros(2 * taps * h)),
                );
                owned.insert(
                    format!("{p}{c}.kernel_projection.weight"),
                    (
                        vec![2 * taps * num_groups, h],
                        bf16_zeros(2 * taps * num_groups * h),
                    ),
                );
            }
            owned.insert(
                format!("{p}self_attn.q_proj.weight"),
                (vec![q_heads * hd, h], bf16_zeros(q_heads * hd * h)),
            );
            owned.insert(
                format!("{p}self_attn.k_proj.weight"),
                (vec![kv_heads * hd, h], bf16_zeros(kv_heads * hd * h)),
            );
            owned.insert(
                format!("{p}self_attn.v_proj.weight"),
                (vec![kv_heads * hd, h], bf16_zeros(kv_heads * hd * h)),
            );
            owned.insert(
                format!("{p}self_attn.q_norm.weight"),
                (vec![hd], bf16_zeros(hd)),
            );
            owned.insert(
                format!("{p}self_attn.k_norm.weight"),
                (vec![hd], bf16_zeros(hd)),
            );
            owned.insert(
                format!("{p}self_attn.o_proj.weight"),
                (vec![h, q_heads * hd], bf16_zeros(h * q_heads * hd)),
            );
            owned.insert(
                format!("{p}mlp.gate_proj.weight"),
                (vec![inter, h], bf16_zeros(inter * h)),
            );
            owned.insert(
                format!("{p}mlp.up_proj.weight"),
                (vec![inter, h], bf16_zeros(inter * h)),
            );
            owned.insert(
                format!("{p}mlp.down_proj.weight"),
                (vec![h, inter], bf16_zeros(h * inter)),
            );
        }
        owned.insert(
            "candidate_selector.hidden_projection.weight".into(),
            (vec![rank_sel, h], bf16_zeros(rank_sel * h)),
        );
        owned.insert(
            "candidate_selector.predecessor_codebook".into(),
            (vec![vocab, rank_sel], bf16_zeros(vocab * rank_sel)),
        );
        owned.insert(
            "candidate_selector.successor_codebook".into(),
            (vec![vocab, rank_sel], bf16_zeros(vocab * rank_sel)),
        );

        let refs: Vec<(&str, &str, Vec<usize>, Vec<u8>)> = owned
            .iter()
            .map(|(k, (s, b))| (k.as_str(), "BF16", s.clone(), b.clone()))
            .collect();
        write_synthetic_safetensors(&dir.join("model.safetensors"), &refs);

        let rt = CudaRuntime::new_mock(4, DEFAULT_MOCK_T10_MEM_BYTES);
        for rank in 0..4u32 {
            let mut d = Qwen4DFlash2GpuDrafter::load(
                dir.to_str().unwrap(),
                7,
                8,
                rank,
                4,
                rank as i32,
                &rt,
                4,
            )
            .unwrap();
            assert_eq!(d.num_spec_tokens(), 7);
            assert!(!d.config().is_causal);
            assert!(d.use_sm75_transport);
            assert!((d.mlp_accum_limit - (32752.0 / 4.0)).abs() < 1e-4);
            assert_eq!(d.q_heads_local, 4);
            assert_eq!(d.kv_heads_local, 1);
            assert_eq!(d.inter_local, 32);
            assert_eq!(d.selector.rank_local, 4);
            assert!(d.weights_vram_bytes() > 0);
            d.ctx_lens[0] = 42;
            d.reset_seq_slot(0);
            assert_eq!(d.ctx_lens[0], 0);
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn int8_w8a8_dual_path_routing_policy_matches_contract_c_r1b() {
        for m in 0..=8 {
            assert_eq!(
                select_w8a8_dispatch_path(m, true, true),
                Int8W8A8DispatchPath::Dp4aGemv
            );
            // Wave R1-B.2 Turbo default (`decode_w8a8=false`): ALL M <= 8 route to zero-act-quant W8A16!
            assert_eq!(
                select_int8_dispatch_path(m, 256, 8192, false, true, true, true, true),
                Int8DispatchPath::W8A16Gemv
            );
            // Opt-in `SM75_RT_INT8_DECODE_W8A8=1` switches M <= 8 back to __dp4a W8A8 for A/B.
            assert_eq!(
                select_int8_dispatch_path(m, 256, 8192, true, true, true, true, true),
                Int8DispatchPath::Dp4aW8A8Gemv
            );
        }
        assert_eq!(
            select_w8a8_dispatch_path(9, true, true),
            Int8W8A8DispatchPath::HummingImma
        );
        assert_eq!(
            select_w8a8_dispatch_path(64, true, true),
            Int8W8A8DispatchPath::HummingImma
        );
        // Wave R1-B.2 Turbo Prefill (`M > 8`): skinny-N (`N <= 512 && K >= 2048`) selects Stream-K!
        assert_eq!(
            select_int8_dispatch_path(32, 256, 8192, false, true, true, true, true),
            Int8DispatchPath::HummingImmaSk
        );
        assert_eq!(
            select_int8_dispatch_path(32, 256, 2048, false, true, true, true, true),
            Int8DispatchPath::HummingImmaSk
        );
        assert_eq!(
            select_int8_dispatch_path(32, 512, 2048, false, true, true, true, true),
            Int8DispatchPath::HummingImmaSk
        );
        // Without locks or when `sk_supported` latched false -> clean sk=0 Humming IMMA.
        assert_eq!(
            select_int8_dispatch_path(32, 256, 8192, false, true, true, true, false),
            Int8DispatchPath::HummingImma
        );
        assert_eq!(
            select_int8_dispatch_path(32, 256, 8192, false, true, false, true, true),
            Int8DispatchPath::HummingImma
        );
        // Large-N (`N > 512`) or short-K (`K < 2048`) uses standard deterministic `sk=0` Humming.
        assert_eq!(
            select_int8_dispatch_path(32, 3072, 2048, false, true, true, true, true),
            Int8DispatchPath::HummingImma
        );
        assert_eq!(
            select_int8_dispatch_path(32, 256, 1024, false, true, true, true, true),
            Int8DispatchPath::HummingImma
        );
        // Missing Humming registry or non-Humming scale layout cleanly falls back to __dp4a GEMV.
        assert_eq!(
            select_w8a8_dispatch_path(64, false, true),
            Int8W8A8DispatchPath::Dp4aGemv
        );
        assert_eq!(
            select_w8a8_dispatch_path(64, true, false),
            Int8W8A8DispatchPath::Dp4aGemv
        );
        assert_eq!(
            select_int8_dispatch_path(64, 256, 8192, false, false, true, true, true),
            Int8DispatchPath::Dp4aW8A8Gemv
        );
    }

    #[test]
    fn dflash2_int8_group128_quantizes_aligned_layers_and_respects_sqnr_fallback() {
        let dir = std::env::temp_dir().join(format!(
            "sm75_dflash2_int8_unit_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let h = 128usize;
        let inter = 512usize; // inter_local = 128 on TP4
        let layers = 2usize;
        let q_heads = 4usize;
        let kv_heads = 4usize;
        let hd = 128usize; // q_rows = 128, kv_rows = 128 on TP4
        let taps = 2usize;
        let group_size = 4usize;
        let num_groups = h / group_size; // 32 -> conv_both = 128
        let rank_sel = 256usize; // rank_local = 64 on TP4
        let vocab = 64usize;
        let fc_in = h * 5; // 640 (% 128 == 0)

        let cfg_json = serde_json::json!({
            "hidden_size": h,
            "intermediate_size": inter,
            "num_hidden_layers": layers,
            "num_attention_heads": q_heads,
            "num_key_value_heads": kv_heads,
            "head_dim": hd,
            "sliding_window": 32,
            "torch_dtype": "bfloat16",
            "rms_norm_eps": 1e-6,
            "rope_theta": 10_000_000.0,
            "partial_rotary_factor": 1.0,
            "vocab_size": vocab,
            "dflash_config": {
                "block_size": 8,
                "mask_token_id": 7,
                "target_layer_ids": [19, 23, 27, 31, 35],
                "conv_kernel_size": taps,
                "conv_group_size": group_size,
                "selector_rank": rank_sel,
                "selector_top_k": 4,
                "attention_value_scale": 1.0,
                "output_multiplier": 1.0,
                "input_embedding_scale": 1.0
            }
        });
        std::fs::write(dir.join("config.json"), cfg_json.to_string()).unwrap();

        // Smooth deterministic non-zero BF16 weights yield high INT8 Group128 SQNR (~45+ dB).
        let bf16_smooth = |n: usize| -> Vec<u8> {
            let mut bytes = Vec::with_capacity(n * 2);
            for i in 0..n {
                let v = (((i % 29) as f32) - 14.0) * 0.05;
                let bf16 = ((v.to_bits() + 0x7fff + ((v.to_bits() >> 16) & 1)) >> 16) as u16;
                bytes.extend_from_slice(&bf16.to_le_bytes());
            }
            bytes
        };
        let mut owned: BTreeMap<String, (Vec<usize>, Vec<u8>)> = BTreeMap::new();
        owned.insert("fc.weight".into(), (vec![h, fc_in], bf16_smooth(h * fc_in)));
        owned.insert("hidden_norm.weight".into(), (vec![h], bf16_smooth(h)));
        owned.insert("norm.weight".into(), (vec![h], bf16_smooth(h)));
        for l in 0..layers {
            let p = format!("layers.{l}.");
            owned.insert(
                format!("{p}input_layernorm.weight"),
                (vec![h], bf16_smooth(h)),
            );
            owned.insert(
                format!("{p}post_attention_layernorm.weight"),
                (vec![h], bf16_smooth(h)),
            );
            for c in ["attention_conv", "mlp_conv"] {
                owned.insert(
                    format!("{p}{c}.base_kernel"),
                    (vec![2, taps, h], bf16_smooth(2 * taps * h)),
                );
                owned.insert(
                    format!("{p}{c}.kernel_projection.weight"),
                    (
                        vec![2 * taps * num_groups, h],
                        bf16_smooth(2 * taps * num_groups * h),
                    ),
                );
            }
            owned.insert(
                format!("{p}self_attn.q_proj.weight"),
                (vec![q_heads * hd, h], bf16_smooth(q_heads * hd * h)),
            );
            owned.insert(
                format!("{p}self_attn.k_proj.weight"),
                (vec![kv_heads * hd, h], bf16_smooth(kv_heads * hd * h)),
            );
            owned.insert(
                format!("{p}self_attn.v_proj.weight"),
                (vec![kv_heads * hd, h], bf16_smooth(kv_heads * hd * h)),
            );
            owned.insert(
                format!("{p}self_attn.q_norm.weight"),
                (vec![hd], bf16_smooth(hd)),
            );
            owned.insert(
                format!("{p}self_attn.k_norm.weight"),
                (vec![hd], bf16_smooth(hd)),
            );
            owned.insert(
                format!("{p}self_attn.o_proj.weight"),
                (vec![h, q_heads * hd], bf16_smooth(h * q_heads * hd)),
            );
            owned.insert(
                format!("{p}mlp.gate_proj.weight"),
                (vec![inter, h], bf16_smooth(inter * h)),
            );
            owned.insert(
                format!("{p}mlp.up_proj.weight"),
                (vec![inter, h], bf16_smooth(inter * h)),
            );
            owned.insert(
                format!("{p}mlp.down_proj.weight"),
                (vec![h, inter], bf16_smooth(h * inter)),
            );
        }
        owned.insert(
            "candidate_selector.hidden_projection.weight".into(),
            (vec![rank_sel, h], bf16_smooth(rank_sel * h)),
        );
        owned.insert(
            "candidate_selector.predecessor_codebook".into(),
            (vec![vocab, rank_sel], bf16_smooth(vocab * rank_sel)),
        );
        owned.insert(
            "candidate_selector.successor_codebook".into(),
            (vec![vocab, rank_sel], bf16_smooth(vocab * rank_sel)),
        );

        let refs: Vec<(&str, &str, Vec<usize>, Vec<u8>)> = owned
            .iter()
            .map(|(k, (s, b))| (k.as_str(), "BF16", s.clone(), b.clone()))
            .collect();
        write_synthetic_safetensors(&dir.join("model.safetensors"), &refs);

        let rt = CudaRuntime::new_mock(4, DEFAULT_MOCK_T10_MEM_BYTES);
        let fp16_drafter = Qwen4DFlash2GpuDrafter::load_with_quant(
            dir.to_str().unwrap(),
            7,
            8,
            0,
            4,
            0,
            &rt,
            4,
            DenseQuantMode::Fp16,
            LmHeadQuantMode::Fp16,
            DEFAULT_INT8_SQNR_MIN_DB,
            false,
            query_device_sm_count(&rt, 0),
        )
        .unwrap();
        assert!(fp16_drafter.fc_weight.is_fp16());
        assert_eq!(fp16_drafter.quant_summary().quantized_tensors, 0);

        let mut int8_drafter = Qwen4DFlash2GpuDrafter::load_with_quant(
            dir.to_str().unwrap(),
            7,
            8,
            0,
            4,
            0,
            &rt,
            4,
            DenseQuantMode::Int8Group128,
            LmHeadQuantMode::W8A16,
            DEFAULT_INT8_SQNR_MIN_DB,
            true,
            query_device_sm_count(&rt, 0),
        )
        .unwrap();
        // Wave R1-B.2 Turbo: fc (1) + 2 layers x (attn_conv, mlp_conv, fused qkv, fused kv, o, gate_up, down = 7) = 15
        // (`CandidateSelector.hidden_projection` is hard-locked FP16 per Upgrade 5!).
        assert_eq!(int8_drafter.quant_summary().quantized_tensors, 15);
        assert_eq!(int8_drafter.quant_summary().fp16_fallback_tensors, 0);
        assert!(int8_drafter.quant_summary().min_sqnr_db_reported() >= DEFAULT_INT8_SQNR_MIN_DB);
        assert!(int8_drafter.quant_summary().saved_vram_bytes > 0);
        assert!(int8_drafter.weights_vram_bytes() < fp16_drafter.weights_vram_bytes());
        assert!(int8_drafter.fc_weight.is_w8a8());
        // CandidateSelector.hidden_projection MUST stay exact FP16 (`rank_local * h * 2` bytes).
        assert_eq!(
            int8_drafter.selector.hidden_projection.len(),
            int8_drafter.selector.rank_local * h * 2
        );
        assert_eq!(
            int8_drafter.selector.hidden_projection.len(),
            fp16_drafter.selector.hidden_projection.len()
        );
        match &int8_drafter.layers[0].qkv {
            DFlash2QkvWeights::FusedInt8 { qkv_proj, kv_proj } => {
                assert!(qkv_proj.is_w8a8());
                assert!(kv_proj.is_w8a8());
                assert_eq!(qkv_proj.as_int8_flat().unwrap().n, 384);
                assert_eq!(kv_proj.as_int8_flat().unwrap().n, 256);
            }
            DFlash2QkvWeights::Split { .. } | DFlash2QkvWeights::FusedNvfp4 { .. } => {
                panic!("expected FusedInt8 QKV in DFlash2 INT8 mode")
            }
        }
        assert!(int8_drafter.layers[0].down_proj.is_w8a8());
        assert!(int8_drafter.layers[0].down_proj_l2_bound > 0.0);
        // Verify 3-way QKV gather table geometry for `q_dim=128, kv_dim=128`.
        assert_eq!(int8_drafter.qkv_split_tbl.unit_cols, 128);
        assert_eq!(int8_drafter.qkv_split_tbl.u0, 1);
        assert_eq!(int8_drafter.qkv_split_tbl.u1, 1);
        assert_eq!(int8_drafter.qkv_split_tbl.u2, 1);

        // Attach shared W8A16 lm_head with zero extra VRAM allocation.
        let mut lm_summary = Int8QuantSummary::default();
        let lm_bf16: Vec<u16> = (0..(64 * h))
            .map(|i| {
                let v = (((i % 29) as f32) - 14.0) * 0.05;
                ((v.to_bits() + 0x7fff + ((v.to_bits() >> 16) & 1)) >> 16) as u16
            })
            .collect();
        let lm_host = SlicedWeightHost::Bf16(lm_bf16);
        let lm_weight = quantize_and_upload_lm_head_weight(
            &rt,
            "lm_head.weight",
            lm_host,
            64,
            h,
            LmHeadQuantMode::W8A16,
            DEFAULT_INT8_SQNR_MIN_DB,
            true,
            0,
            &mut lm_summary,
        )
        .unwrap();
        assert!(lm_weight.is_w8a16());
        assert_eq!(lm_summary.quantized_tensors, 1);
        assert_eq!(lm_summary.w8a16_tensors, 1);
        assert!(lm_summary.saved_vram_bytes > 0);
        assert!(lm_summary.min_sqnr_db_reported() >= DEFAULT_INT8_SQNR_MIN_DB);
        let shared = lm_weight.as_shared_lm_head().unwrap();
        assert_eq!(shared.mode, LmHeadQuantMode::W8A16);
        int8_drafter.set_shared_lm_head_int8(Some(shared));
        assert!(int8_drafter.shared_lm_head_int8.is_some());
        assert_eq!(int8_drafter.lm_head_quant, LmHeadQuantMode::W8A16);
        // Clearing shared INT8 lm_head (e.g. SQNR fallback to FP16) syncs telemetry to Fp16.
        int8_drafter.set_shared_lm_head_int8(None);
        assert!(int8_drafter.shared_lm_head_int8.is_none());
        assert_eq!(int8_drafter.lm_head_quant, LmHeadQuantMode::Fp16);

        // Strict impossible SQNR threshold forces clean auto-fallback to FP16 on every tensor.
        let fallback_drafter = Qwen4DFlash2GpuDrafter::load_with_quant(
            dir.to_str().unwrap(),
            7,
            8,
            0,
            4,
            0,
            &rt,
            4,
            DenseQuantMode::Int8Group128,
            LmHeadQuantMode::W8A16,
            99.0,
            true,
            query_device_sm_count(&rt, 0),
        )
        .unwrap();
        assert_eq!(fallback_drafter.quant_summary().quantized_tensors, 0);
        assert_eq!(fallback_drafter.quant_summary().fp16_fallback_tensors, 15);
        assert!(fallback_drafter.fc_weight.is_fp16());
        assert!(matches!(
            fallback_drafter.layers[0].qkv,
            DFlash2QkvWeights::Split { .. }
        ));
        assert_eq!(
            fallback_drafter.weights_vram_bytes(),
            fp16_drafter.weights_vram_bytes()
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn muse_dflash2_config_parses_ms_nvfp4_assistant_schema_and_exclusions() {
        // Exact verified schema from `ms_nvfp4_assistant_config.json` (Contract C-006).
        let json = r#"{
            "architectures": ["DFlash2DraftModel"],
            "model_type": "qwen3",
            "hidden_size": 6656,
            "intermediate_size": 19968,
            "num_hidden_layers": 5,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "rms_norm_eps": 1e-05,
            "rope_parameters": {
                "rope_theta": 500000.0,
                "rope_type": "default"
            },
            "vocab_size": 202048,
            "max_position_embeddings": 1048576,
            "hidden_act": "silu",
            "attention_bias": false,
            "tie_word_embeddings": false,
            "is_causal": false,
            "num_target_layers": 52,
            "bos_token_id": 200000,
            "eos_token_id": [200001, 200008],
            "pad_token_id": 200018,
            "dflash_config": {
                "block_size": 16,
                "mask_token_id": 201818,
                "target_layer_ids": [1, 13, 25, 37, 49],
                "conv_kernel_size": 2,
                "conv_group_size": 16,
                "selector_rank": 256,
                "selector_top_k": 16
            },
            "dtype": "bfloat16",
            "sliding_window": 2048,
            "use_sliding_window": true,
            "max_window_layers": 5,
            "layer_types": [
                "sliding_attention",
                "sliding_attention",
                "sliding_attention",
                "sliding_attention",
                "sliding_attention"
            ],
            "quantization_config": {
                "quant_method": "modelopt",
                "quant_algo": "W4A16_NVFP4",
                "group_size": 16,
                "kv_cache_quant_algo": null,
                "exclude_modules": [
                    "candidate_selector*",
                    "*attention_conv*",
                    "*mlp_conv*",
                    "*embed_tokens*",
                    "*lm_head*"
                ]
            },
            "use_cache": false
        }"#;

        let cfg = DFlash2DraftConfig::from_json_str(json).unwrap();
        assert!(cfg.is_muse_glimmer());
        assert_eq!(cfg.hidden_size, 6656);
        assert_eq!(cfg.target_hidden_size, 6656);
        assert_eq!(cfg.intermediate_size, 19968);
        assert_eq!(cfg.num_hidden_layers, 5);
        assert_eq!(cfg.num_attention_heads, 32);
        assert_eq!(cfg.num_key_value_heads, 8);
        assert_eq!(cfg.head_dim, 128);
        assert!((cfg.rms_norm_eps - 1e-5).abs() < 1e-10);
        assert!((cfg.rope_theta - 500_000.0).abs() < 1e-3);
        assert_eq!(cfg.sliding_window, 2048);
        assert!(cfg.use_sliding_window);
        assert_eq!(cfg.max_window_layers, Some(5));
        assert!(cfg.is_all_sliding_attention());
        assert_eq!(cfg.layer_types.len(), 5);
        assert!(!cfg.is_causal);
        assert_eq!(cfg.vocab_size, 202_048);
        assert_eq!(cfg.max_position_embeddings, 1_048_576);
        assert_eq!(cfg.num_target_layers, Some(52));
        assert_eq!(cfg.bos_token_id, Some(200_000));
        assert_eq!(cfg.eos_token_ids, vec![200_001, 200_008]);
        assert_eq!(cfg.pad_token_id, Some(200_018));
        assert_eq!(cfg.block_size, 16);
        assert_eq!(cfg.mask_token_id, 201_818);
        assert_eq!(cfg.target_layer_ids, vec![1, 13, 25, 37, 49]);
        assert_eq!(cfg.conv_kernel_size, 2);
        assert_eq!(cfg.conv_group_size, 16);
        assert_eq!(cfg.selector_rank, 256);
        assert_eq!(cfg.selector_top_k, 16);

        // W4A16_NVFP4 quantization config & exclude_modules verification.
        assert!(cfg.is_w4a16_nvfp4());
        let qc = cfg.quantization.as_ref().unwrap();
        assert_eq!(qc.quant_method, "modelopt");
        assert_eq!(qc.quant_algo, "W4A16_NVFP4");
        assert_eq!(qc.group_size, 16);
        assert_eq!(qc.kv_cache_quant_algo, None);

        // Excluded modules stay BF16/FP16.
        for excluded in [
            "candidate_selector.hidden_projection.weight",
            "model.candidate_selector.hidden_projection.weight",
            "candidate_selector.predecessor_codebook",
            "candidate_selector.successor_codebook",
            "layers.0.attention_conv.kernel_projection.weight",
            "model.layers.4.attention_conv.base_kernel",
            "layers.2.mlp_conv.kernel_projection.weight",
            "model.embed_tokens.weight",
            "lm_head.weight",
        ] {
            assert!(
                qc.is_module_excluded(excluded) && !qc.is_nvfp4_eligible(excluded),
                "expected '{excluded}' to be excluded from W4A16_NVFP4"
            );
        }

        // 5-layer Attention QKV/O, MLP GateUp/Down, and fc are NVFP4-eligible.
        for eligible in [
            "fc.weight",
            "model.fc.weight",
            "layers.0.self_attn.q_proj.weight",
            "layers.0.self_attn.k_proj.weight",
            "layers.0.self_attn.v_proj.weight",
            "layers.0.self_attn.o_proj.weight",
            "layers.4.mlp.gate_proj.weight",
            "layers.4.mlp.up_proj.weight",
            "layers.4.mlp.down_proj.weight",
        ] {
            assert!(
                !qc.is_module_excluded(eligible) && qc.is_nvfp4_eligible(eligible),
                "expected '{eligible}' to be eligible for W4A16_NVFP4"
            );
        }

        // Preset helper matches parsed config.
        let preset = DFlash2DraftConfig::muse_glimmer_1_5_30b_default();
        assert_eq!(preset.hidden_size, cfg.hidden_size);
        assert_eq!(preset.target_layer_ids, cfg.target_layer_ids);
        assert_eq!(preset.mask_token_id, cfg.mask_token_id);
        assert_eq!(preset.quantization, cfg.quantization);
    }

    #[test]
    fn muse_tp1_tp2_tp4_tp8_sharding_and_synthetic_nvfp4_load_verify_contract() {
        let cfg = DFlash2DraftConfig::muse_glimmer_1_5_30b_default();
        let expected = [
            // (tp, q_h, kv_h, q_dim, kv_dim, qkv_dim, inter_local, rank_local)
            (1usize, 32usize, 8usize, 4096usize, 1024usize, 6144usize, 19968usize, 256usize),
            (2, 16, 4, 2048, 512, 3072, 9984, 128),
            (4, 8, 2, 1024, 256, 1536, 4992, 64),
            (8, 4, 1, 512, 128, 768, 2496, 32),
        ];
        for (tp, qh, kvh, qd, kvd, qkvd, inter_l, rank_l) in expected {
            for rank in 0..tp {
                let s = cfg.resolve_tp_sharding(tp, rank).unwrap();
                assert_eq!(s.q_heads_local, qh);
                assert_eq!(s.kv_heads_local, kvh);
                assert_eq!(s.kv_rank, rank);
                assert_eq!(s.q_dim_local, qd);
                assert_eq!(s.kv_dim_local, kvd);
                assert_eq!(s.qkv_dim_local, qkvd);
                assert_eq!(s.inter_local, inter_l);
                assert_eq!(s.rank_local, rank_l);
                assert_eq!(s.num_conv_groups, 416);
                // All Muse Humming AOT NVFP4 dimensions are 64-aligned in N and 16-aligned in K.
                assert_eq!(s.qkv_dim_local % 64, 0);
                assert_eq!(s.q_dim_local % 16, 0);
                assert_eq!((2 * s.inter_local) % 64, 0);
                assert_eq!(s.inter_local % 16, 0);
            }
        }

        // Load a compact synthetic W4A16_NVFP4 Muse DFlash-2 checkpoint across TP1/2/4/8 on MockCpu.
        let dir = std::env::temp_dir().join(format!(
            "sm75_muse_dflash2_nvfp4_unit_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let h = 256usize; // 64-aligned, 16-aligned
        let inter = 512usize; // TP8 -> inter_local=64, 2*inter_local=128 (% 64 == 0)
        let layers = 5usize;
        let q_heads = 32usize;
        let kv_heads = 8usize;
        let hd = 64usize; // TP8 -> q_dim=256, kv_dim=64, qkv_dim=384 (%64==0); TP1 -> qkv_dim=3072
        let taps = 2usize;
        let group_size = 16usize;
        let num_groups = h / group_size;
        let rank_sel = 64usize; // TP8 -> 8
        let vocab = 64usize;
        let fc_in = h * 5;

        let cfg_json = serde_json::json!({
            "architectures": ["DFlash2DraftModel"],
            "model_type": "qwen3",
            "hidden_size": h,
            "intermediate_size": inter,
            "num_hidden_layers": layers,
            "num_attention_heads": q_heads,
            "num_key_value_heads": kv_heads,
            "head_dim": hd,
            "rms_norm_eps": 1e-5,
            "rope_parameters": {"rope_theta": 500000.0, "rope_type": "default"},
            "vocab_size": vocab,
            "is_causal": false,
            "num_target_layers": 52,
            "bos_token_id": 200000,
            "eos_token_id": [200001, 200008],
            "pad_token_id": 200018,
            "dflash_config": {
                "block_size": 16,
                "mask_token_id": 201818,
                "target_layer_ids": [1, 13, 25, 37, 49],
                "conv_kernel_size": taps,
                "conv_group_size": group_size,
                "selector_rank": rank_sel,
                "selector_top_k": 16
            },
            "dtype": "bfloat16",
            "sliding_window": 2048,
            "use_sliding_window": true,
            "max_window_layers": 5,
            "layer_types": [
                "sliding_attention",
                "sliding_attention",
                "sliding_attention",
                "sliding_attention",
                "sliding_attention"
            ],
            "quantization_config": {
                "quant_method": "modelopt",
                "quant_algo": "W4A16_NVFP4",
                "group_size": 16,
                "kv_cache_quant_algo": null,
                "exclude_modules": [
                    "candidate_selector*",
                    "*attention_conv*",
                    "*mlp_conv*",
                    "*embed_tokens*",
                    "*lm_head*"
                ]
            }
        });
        std::fs::write(dir.join("config.json"), cfg_json.to_string()).unwrap();

        let bf16_zeros = |n: usize| vec![0u8; n * 2];
        let mut owned: BTreeMap<String, (&'static str, Vec<usize>, Vec<u8>)> = BTreeMap::new();
        fn add_nvfp4(
            owned: &mut BTreeMap<String, (&'static str, Vec<usize>, Vec<u8>)>,
            stem: String,
            n: usize,
            k: usize,
        ) {
            owned.insert(
                format!("{stem}.weight"),
                ("U8", vec![n, k / 2], vec![0x21u8; n * (k / 2)]),
            );
            owned.insert(
                format!("{stem}.weight_scale"),
                ("F8_E4M3", vec![n, k / 16], vec![0x38u8; n * (k / 16)]),
            );
            owned.insert(
                format!("{stem}.weight_scale_2"),
                ("F32", vec![1], 1.0f32.to_le_bytes().to_vec()),
            );
        }

        add_nvfp4(&mut owned, "fc".into(), h, fc_in);
        owned.insert("hidden_norm.weight".into(), ("BF16", vec![h], bf16_zeros(h)));
        owned.insert("norm.weight".into(), ("BF16", vec![h], bf16_zeros(h)));
        for l in 0..layers {
            let p = format!("layers.{l}.");
            owned.insert(format!("{p}input_layernorm.weight"), ("BF16", vec![h], bf16_zeros(h)));
            owned.insert(
                format!("{p}post_attention_layernorm.weight"),
                ("BF16", vec![h], bf16_zeros(h)),
            );
            for c in ["attention_conv", "mlp_conv"] {
                owned.insert(
                    format!("{p}{c}.base_kernel"),
                    ("BF16", vec![2, taps, h], bf16_zeros(2 * taps * h)),
                );
                owned.insert(
                    format!("{p}{c}.kernel_projection.weight"),
                    (
                        "BF16",
                        vec![2 * taps * num_groups, h],
                        bf16_zeros(2 * taps * num_groups * h),
                    ),
                );
            }
            add_nvfp4(&mut owned, format!("{p}self_attn.q_proj"), q_heads * hd, h);
            add_nvfp4(&mut owned, format!("{p}self_attn.k_proj"), kv_heads * hd, h);
            add_nvfp4(&mut owned, format!("{p}self_attn.v_proj"), kv_heads * hd, h);
            add_nvfp4(&mut owned, format!("{p}self_attn.o_proj"), h, q_heads * hd);
            owned.insert(format!("{p}self_attn.q_norm.weight"), ("BF16", vec![hd], bf16_zeros(hd)));
            owned.insert(format!("{p}self_attn.k_norm.weight"), ("BF16", vec![hd], bf16_zeros(hd)));
            add_nvfp4(&mut owned, format!("{p}mlp.gate_proj"), inter, h);
            add_nvfp4(&mut owned, format!("{p}mlp.up_proj"), inter, h);
            add_nvfp4(&mut owned, format!("{p}mlp.down_proj"), h, inter);
        }
        owned.insert(
            "candidate_selector.hidden_projection.weight".into(),
            ("BF16", vec![rank_sel, h], bf16_zeros(rank_sel * h)),
        );
        owned.insert(
            "candidate_selector.predecessor_codebook".into(),
            ("BF16", vec![vocab, rank_sel], bf16_zeros(vocab * rank_sel)),
        );
        owned.insert(
            "candidate_selector.successor_codebook".into(),
            ("BF16", vec![vocab, rank_sel], bf16_zeros(vocab * rank_sel)),
        );

        let refs: Vec<(&str, &str, Vec<usize>, Vec<u8>)> = owned
            .iter()
            .map(|(k, (dt, s, b))| (k.as_str(), *dt, s.clone(), b.clone()))
            .collect();
        write_synthetic_safetensors(&dir.join("model.safetensors"), &refs);

        for tp in [1u32, 2, 4, 8] {
            let rt = CudaRuntime::new_mock(tp as usize, DEFAULT_MOCK_T10_MEM_BYTES);
            let mut d = Qwen4DFlash2GpuDrafter::load_with_quant_and_aot(
                dir.to_str().unwrap(),
                15,
                16,
                0,
                tp,
                0,
                &rt,
                None,
                4,
                DenseQuantMode::Int8Group128,
                LmHeadQuantMode::W8A16,
                DEFAULT_INT8_SQNR_MIN_DB,
                true,
                query_device_sm_count(&rt, 0),
            )
            .unwrap();
            assert!(d.is_nvfp4_active());
            assert!(!d.use_sm75_transport);
            assert_eq!(d.num_spec_tokens(), 15);
            assert_eq!(d.config().block_size, 16);
            assert_eq!(d.target_layer_ids(), &[1, 13, 25, 37, 49]);
            assert_eq!(d.q_heads_local, 32 / (tp as usize));
            assert_eq!(d.kv_heads_local, 8 / (tp as usize));
            assert!(d.fc_weight.is_nvfp4());
            assert!(matches!(
                d.layers[0].qkv,
                DFlash2QkvWeights::FusedNvfp4 { .. }
            ));
            assert!(d.layers[0].o_proj.is_nvfp4());
            assert!(d.layers[0].gate_up_proj.is_nvfp4());
            assert!(d.layers[0].down_proj.is_nvfp4());
            // Excluded conv modules MUST stay FP16 (never NVFP4 or INT8).
            assert!(d.layers[0].attn_conv.proj_both.is_fp16());
            assert!(d.layers[0].mlp_conv.proj_both.is_fp16());
            // Verify shared NVFP4 target embed + lm_head setters and rollback hook.
            d.set_shared_nvfp4_embed(Some(SharedTargetNvfp4Embed {
                w_packed_addr: 0x1000,
                w_scale_fp8_addr: 0x2000,
                w_scale2: 1.0,
                apply_unit_rmsnorm: true,
                rms_eps: 1e-5,
            }));
            d.set_shared_target_lm_head(SharedTargetLmHead::Nvfp4 {
                repacked_addr: 0x3000,
                scale_addr: 0x4000,
                scale2_addr: 0x5000,
                locks_addr: 0,
                num_sms: query_device_sm_count(&rt, 0),
            });
            d.ctx_lens[0] = 64;
            d.rollback_uncommitted(&[0], &[11]).unwrap();
            assert_eq!(d.ctx_lens[0], 53);
        }
        let _ = std::fs::remove_dir_all(&dir);
    }


    #[test]
    fn muse_swa_ring_and_global_paged_rollback_and_residual_capture_plan() {
        // Residual capture plan for 52L Muse target (`[1, 13, 25, 37, 49]`, H=6656).
        let cap = MuseResidualCapturePlan::new(vec![1, 13, 25, 37, 49], 6656, 16);
        assert_eq!(cap.fc_in_dim, 5 * 6656);
        assert_eq!(cap.capture_slot(1), Some(0));
        assert_eq!(cap.capture_slot(13), Some(1));
        assert_eq!(cap.capture_slot(25), Some(2));
        assert_eq!(cap.capture_slot(37), Some(3));
        assert_eq!(cap.capture_slot(49), Some(4));
        assert_eq!(cap.capture_slot(0), None);
        assert_eq!(cap.capture_slot(51), None);
        assert_eq!(cap.aux_buffer_bytes(16), 16 * 33_280 * 2);
        assert_eq!(cap.row_byte_offset(2, 3), (2 * 33_280 + 3 * 6656) * 2);

        // Exact rollback crossing a 16-token Global Paged KV boundary:
        // pre_verify_len=30, width=16 (len_before=46 -> 3 pages: 16+16+14),
        // accepted_drafts=1 -> keep=2, discard=14, committed_len=32 (exact 2 pages -> release 1 page!).
        let plan = MuseRollbackPlan::compute(
            MuseSeqRollbackSpec {
                seq_slot: 3,
                pre_verify_len: 30,
                verify_width: 16,
                accepted_drafts: 1,
                remaining_output_budget: Some(100),
                verify_row_offset: 16,
            },
            16,
            2048,
            2064,
        )
        .unwrap();
        assert_eq!(plan.keep, 2);
        assert_eq!(plan.discard, 14);
        assert_eq!(plan.committed_len, 32);
        assert_eq!(plan.global_paged.pages_before, 3);
        assert_eq!(plan.global_paged.pages_to_keep, 2);
        assert_eq!(plan.global_paged.pages_to_release, 1);
        assert_eq!(plan.global_paged.new_last_page_len, 16);
        assert!(plan.swa_ring.wrap_safe);
        assert_eq!(plan.swa_ring.new_ring_cursor, 32);
        assert_eq!(plan.swa_ring.paged_swa_drop_pages, 0);

        // Wrapped SWA check (> 2048 tokens) with output budget truncation:
        // pre_verify_len=4096, width=16, accepted=12, remaining_budget=5 -> keep=5, discard=11!
        let wrapped = MuseRollbackPlan::compute(
            MuseSeqRollbackSpec {
                seq_slot: 0,
                pre_verify_len: 4096,
                verify_width: 16,
                accepted_drafts: 12,
                remaining_output_budget: Some(5),
                verify_row_offset: 0,
            },
            16,
            2048,
            2064,
        )
        .unwrap();
        assert_eq!(wrapped.keep, 5);
        assert_eq!(wrapped.discard, 11);
        assert_eq!(wrapped.committed_len, 4101);
        assert!(wrapped.swa_ring.wrap_safe);
        assert_eq!(wrapped.swa_ring.paged_swa_drop_pages, (4101 - 2048) / 16);

        // Undersized ring (`cap == 2048` while `len_before > 2048` and `width == 16`) flags `!wrap_safe`.
        let unsafe_ring = MuseRollbackPlan::compute(
            MuseSeqRollbackSpec {
                seq_slot: 0,
                pre_verify_len: 2048,
                verify_width: 16,
                accepted_drafts: 0,
                remaining_output_budget: None,
                verify_row_offset: 0,
            },
            16,
            2048,
            2048,
        )
        .unwrap();
        assert!(!unsafe_ring.swa_ring.wrap_safe);
    }

    #[test]
    fn dflash2_shared_draft_workspace_hosts_b1_to_b4_and_all_widths_without_duplication() {
        let rt = CudaRuntime::new_mock(4, DEFAULT_MOCK_T10_MEM_BYTES);
        let bindings = DFlash2DraftGraphBindings {
            stream_raw: 0x100,
            embed_tokens_tp: 0x200,
            embed_scale_addr: 0x300,
            embed_is_nvfp4: true,
            lm_head_tp: 0x400,
            lm_head_scale: 0x500,
            lm_head_scale2: 0x600,
            lm_head_mode: 3,
            vocab_start: 0,
            vocab_end: 50_512,
            world_size: 4,
            p2p_staging_addr: 0x700,
        };
        let h = 6656usize;
        let q_dim = 1024usize;
        let kv_dim = 256usize;
        let conv_both_dim = 2 * 2 * (h / 16);
        let inter_local = 4992usize;
        let rank_local = 64usize;
        let vocab_local = 50_512usize;
        let top_k = 16usize;

        let ws = DFlash2SharedDraftWorkspace::new(
            &rt,
            bindings,
            SPEC_DEVICE_CHAIN_MAX_BATCH,
            16,
            15,
            h,
            q_dim,
            kv_dim,
            conv_both_dim,
            inter_local,
            rank_local,
            vocab_local,
            top_k,
            top_k,
            false,
            false,
        )
        .unwrap();
        let single_ws_bytes = ws.vram_bytes();
        assert!(single_ws_bytes > 0);
        assert!(ws.peer_gather_cap_elems >= 4 * 64 * h);

        // Verify ALL `B=1..4` x adaptive widths (`2, 3, 5, 8, 16`) fit inside this ONE shared workspace.
        let mut records: BTreeMap<(usize, usize), DFlash2DraftGraphRecord> = BTreeMap::new();
        for b in 1..=SPEC_DEVICE_CHAIN_MAX_BATCH {
            for &block_size in &[2usize, 3, 5, 8, 16] {
                let k_steps = block_size - 1;
                let t_draft = b * block_size;
                let m_mask = b * k_steps;
                let total_meta_i32 = align4(t_draft) * 2 + align4(b) * 3;
                let topk_elems = m_mask * top_k;
                let total_topk_packed = align4(topk_elems) + topk_elems;
                let rows_per_seq = 1 + k_steps.saturating_sub(1) * top_k;
                let total_edge_in_i32 = align4(b) + align4(m_mask * top_k) + m_mask;
                let total_edge_elems = b * rows_per_seq * top_k + m_mask * top_k;
                assert!(
                    ws.can_host(
                        bindings,
                        b,
                        t_draft,
                        m_mask,
                        total_meta_i32,
                        total_topk_packed,
                        total_edge_in_i32,
                        total_edge_elems,
                        false,
                    ),
                    "shared workspace must host B={b}, block_size={block_size} without rebuild"
                );
                let gkey = (b << 8) | block_size;
                records.insert((b, block_size), DFlash2DraftGraphRecord::new(&rt, gkey, true, 0));
            }
        }
        assert_eq!(records.len(), 20);
        assert_eq!(ws.vram_bytes(), single_ws_bytes);

        // Muse DFlash-2 assistant NVFP4 defaults to 100% deterministic `(sk=0, bm=16)` at `m <= 16`,
        // deterministic `(sk=0, bm=64)` at `m > 16` (`C=4` `m=32` reads 30B weights once!), and
        // opt-in Stream-K `(sk=1, bm=0)` only when `force_sk = true` (`SM75_MUSE_HUMMING_SK=1`).
        let test_sms = query_device_sm_count(&rt, 0);
        assert_eq!(muse_humming_nvfp4_launch_policy(16, 1536, test_sms, true, false), (0, 16));
        assert_eq!(muse_humming_nvfp4_launch_policy(16, 3072, test_sms, true, false), (0, 16));
        assert_eq!(muse_humming_nvfp4_launch_policy(16, 4992, test_sms, true, false), (0, 16));
        assert_eq!(muse_humming_nvfp4_launch_policy(16, 1536, test_sms, true, true), (1, 0));
        assert_eq!(muse_humming_nvfp4_launch_policy(32, 1536, test_sms, true, false), (0, 64));
        assert_eq!(muse_humming_nvfp4_launch_policy(32, 4992, test_sms, true, true), (0, 64));
    }

    #[test]
    fn wave3_w8a16_lm_head_tc_and_p2p_per_tok_64_policy() {
        let rt = CudaRuntime::new_mock(4, DEFAULT_MOCK_T10_MEM_BYTES);
        let mk_shared = |mode: LmHeadQuantMode, n: usize, k: usize, humming_layout: bool, humming_ok: bool| {
            SharedLmHeadInt8 {
                weight: Arc::new(Int8FlatWeight {
                    qweight_flat: rt.alloc_device(16).unwrap(),
                    w_scale: rt.alloc_device(16).unwrap(),
                    n,
                    k,
                    bs_is_humming_layout: humming_layout,
                    humming_supported: AtomicBool::new(humming_ok),
                    humming_sk_supported: AtomicBool::new(false),
                    cublaslt_per_ch: None,
                }),
                mode,
            }
        };

        // W8A16 keeps C=1 (`m_mask <= 8`) strictly on exact W8A16 GEMV (even with decode_w8a8=true),
        // and upgrades C=2..4 (`m_mask = 14, 28`) to Humming IMMA TC when layout & support hold.
        let lm_w8a16 = mk_shared(LmHeadQuantMode::W8A16, 62080, 2048, true, true);
        assert!(!should_use_lm_head_w8a8_tc(&lm_w8a16, 1, 2048, false));
        assert!(!should_use_lm_head_w8a8_tc(&lm_w8a16, 7, 2048, true));
        assert!(!should_use_lm_head_w8a8_tc(&lm_w8a16, 8, 2048, true));
        assert!(should_use_lm_head_w8a8_tc(&lm_w8a16, 9, 2048, false));
        assert!(should_use_lm_head_w8a8_tc(&lm_w8a16, 14, 2048, false));
        assert!(should_use_lm_head_w8a8_tc(&lm_w8a16, 28, 2048, false));
        assert!(!should_use_lm_head_w8a8_tc(&lm_w8a16, 28, 2000, false));

        // Latching `humming_supported = false` or non-Humming layout cleanly falls back to W8A16 GEMV.
        lm_w8a16.weight.humming_supported.store(false, Ordering::Relaxed);
        assert!(!should_use_lm_head_w8a8_tc(&lm_w8a16, 28, 2048, false));
        let lm_non_humming = mk_shared(LmHeadQuantMode::W8A16, 62080, 2048, false, true);
        assert!(!should_use_lm_head_w8a8_tc(&lm_non_humming, 28, 2048, false));

        // Int8Group128 preserves `m_mask > 8 || decode_w8a8`; Fp16 stays false.
        let lm_w8a8 = mk_shared(LmHeadQuantMode::Int8Group128, 62080, 2048, true, true);
        assert!(!should_use_lm_head_w8a8_tc(&lm_w8a8, 7, 2048, false));
        assert!(should_use_lm_head_w8a8_tc(&lm_w8a8, 7, 2048, true));
        assert!(should_use_lm_head_w8a8_tc(&lm_w8a8, 28, 2048, false));
        let lm_fp16 = mk_shared(LmHeadQuantMode::Fp16, 62080, 2048, true, true);
        assert!(!should_use_lm_head_w8a8_tc(&lm_fp16, 28, 2048, true));

        // 1-launch UVA P2P fast AR: covers Qwen4 `t_draft=32, H=2048` (`65_536`) up to `64 x 2048`,
        // and preserves the `<= 32_768` single-CTA cap for arbitrary hidden sizes (e.g. Muse `3328`).
        assert!(dflash2_p2p_fast_ar_eligible(8, 2048));
        assert!(dflash2_p2p_fast_ar_eligible(32, 2048));
        assert!(dflash2_p2p_fast_ar_eligible(64, 2048));
        assert!(!dflash2_p2p_fast_ar_eligible(65, 2048));
        assert!(dflash2_p2p_fast_ar_eligible(8, 3328));
        assert!(!dflash2_p2p_fast_ar_eligible(16, 3328));
        assert!(!dflash2_p2p_fast_ar_eligible(0, 2048));
    }

    #[test]
    fn dflash2_on_prefill_context_long_prompt_ring_parity() {
        let window = 2048usize;
        let max_slots = 4usize;

        // Simulate ring state written by naive full projection vs optimized trailing-window projection.
        let run_chunks = |chunks: &[(&[u32], &[u32], &[u32])]| -> (
            Vec<Vec<Option<(u32, usize)>>>,
            Vec<u32>,
            Vec<Vec<Option<(u32, usize)>>>,
            Vec<u32>,
            usize,
        ) {
            let mut naive_ring = vec![vec![None; window]; max_slots];
            let mut naive_ctx = vec![0u32; max_slots];
            let mut opt_ring = vec![vec![None; window]; max_slots];
            let mut opt_ctx = vec![0u32; max_slots];
            let mut total_opt_items = 0usize;

            for &(slots, starts, counts) in chunks {
                let mut cursor = 0usize;
                for s in 0..slots.len() {
                    let slot = (slots[s] as usize) % max_slots;
                    let start = starts[s];
                    let cnt = counts[s];
                    if start == 0 {
                        naive_ctx[slot] = 0;
                    }
                    for j in 0..cnt {
                        let pos = start + j;
                        naive_ring[slot][(pos as usize) % window] = Some((pos, cursor + j as usize));
                    }
                    cursor += cnt as usize;
                    naive_ctx[slot] = start + cnt;
                }

                let opt_items = build_prefill_context_kv_items(
                    slots,
                    starts,
                    counts,
                    max_slots,
                    window,
                    &mut opt_ctx,
                );
                total_opt_items += opt_items.len();
                for it in &opt_items {
                    opt_ring[it.seq_slot as usize][(it.pos as usize) % window] =
                        Some((it.pos, it.src_row));
                }
            }
            (naive_ring, naive_ctx, opt_ring, opt_ctx, total_opt_items)
        };

        // 1. Single 16K prefill chunk: only 2048 trailing tokens projected, exact ring & ctx_len parity!
        let (nr, nc, or, oc, opt_n) = run_chunks(&[(&[0], &[0], &[16_384])]);
        assert_eq!(opt_n, window);
        assert_eq!(oc[0], 16_384);
        assert_eq!(nc, oc);
        assert_eq!(nr, or);

        // 2. Chunked 128K + tiny 317-token tail: exact SWA-2048 window parity across chunk boundary!
        let (nr2, nc2, or2, oc2, opt_n2) = run_chunks(&[
            (&[1], &[0], &[12_288]),
            (&[1], &[12_288], &[12_288]),
            (&[1], &[24_576], &[317]),
        ]);
        assert_eq!(opt_n2, window + window + 317);
        assert_eq!(oc2[1], 24_893);
        assert_eq!(nc2, oc2);
        // Verify every position visible to `dflash2_swa_attn_d128_kernel` (`[ctx_len - window .. ctx_len)`) matches!
        for p in (oc2[1] - window as u32)..oc2[1] {
            let rpos = (p as usize) % window;
            assert_eq!(or2[1][rpos], nr2[1][rpos], "mismatch at pos={p} rpos={rpos}");
            assert_eq!(or2[1][rpos].map(|(pos, _)| pos), Some(p));
        }

        // 3. Multi-sequence mixed long + short chunk preserves exact `src_row` offsets!
        let (nr3, nc3, or3, oc3, opt_n3) = run_chunks(&[(&[0, 2], &[0, 0], &[5_000, 128])]);
        assert_eq!(opt_n3, window + 128);
        assert_eq!(nc3, oc3);
        assert_eq!(nr3, or3);
        assert_eq!(or3[2][0], Some((0, 5_000)));
        assert_eq!(or3[2][127], Some((127, 5_127)));
    }

    #[test]
    fn dflash2_adaptive_width_ema_hysteresis_and_cleanup() {
        // Initial prior 0.65 -> max_k (7).
        let mut st = AdaptiveDraftSlotState::fresh(7);
        assert!((st.alpha_ema - 0.65).abs() < 1e-6);
        assert_eq!(st.width_for(42, 7), 7);

        // Mild hysteresis: dipping to 0.43 from 7 does NOT drop below 7; rising to 0.46 from 5 does NOT jump back to 7.
        assert_eq!(adaptive_width_with_hysteresis(0.43, 7, 7), 7);
        assert_eq!(adaptive_width_with_hysteresis(0.42, 7, 7), 5);
        assert_eq!(adaptive_width_with_hysteresis(0.46, 5, 7), 5);
        assert_eq!(adaptive_width_with_hysteresis(0.48, 5, 7), 7);
        assert_eq!(adaptive_width_with_hysteresis(0.28, 5, 7), 5);
        assert_eq!(adaptive_width_with_hysteresis(0.27, 5, 7), 3);
        assert_eq!(adaptive_width_with_hysteresis(0.16, 3, 7), 3);
        assert_eq!(adaptive_width_with_hysteresis(0.15, 3, 7), 2);
        assert_eq!(adaptive_width_with_hysteresis(0.20, 2, 7), 2);
        assert_eq!(adaptive_width_with_hysteresis(0.21, 2, 7), 3);

        // Repeated 0-accept steps smoothly walk 7 -> 5 -> 3 -> 2 via EMA decay 0.85.
        let mut widths_seen = vec![st.current_width];
        for _ in 0..20 {
            let cur_w = st.width_for(42, 7);
            st.observe(42, cur_w, 0, 7);
            if widths_seen.last().copied() != Some(st.current_width) {
                widths_seen.push(st.current_width);
            }
        }
        assert_eq!(widths_seen, vec![7, 5, 3, 2]);
        assert!(st.alpha_ema < 0.15);

        // Full-accept recovery steps walk back up to 7.
        for _ in 0..20 {
            let cur_w = st.width_for(42, 7);
            st.observe(42, cur_w, cur_w, 7);
        }
        assert_eq!(st.width_for(42, 7), 7);
        assert!(st.alpha_ema > 0.60);

        // New seq_id reusing the same slot resets cleanly to fresh prior (0.65 -> 7).
        let mut low_st = AdaptiveDraftSlotState::fresh(7);
        for _ in 0..15 {
            low_st.observe(100, 7, 0, 7);
        }
        assert_eq!(low_st.width_for(100, 7), 2);
        assert_eq!(low_st.width_for(101, 7), 7);
        low_st.observe(101, 7, 7, 7);
        assert!(low_st.alpha_ema > 0.65);
        assert_eq!(low_st.width_for(101, 7), 7);

        // Clamping when max_draft_k < 7.
        assert_eq!(adaptive_draft_width_tiers(4), [2, 3, 4, 4]);
        assert_eq!(adaptive_draft_width_tiers(1), [1, 1, 1, 1]);
    }

    #[test]
    fn dflash2_temperature_matched_draft_dist_and_adaptive_qwen4_workspace() {
        // 1. Greedy (T == 0.0) collapses to deterministic argmax with p == 1.0.
        let mut sp_greedy = SamplingParams::default();
        sp_greedy.temperature = 0.0;
        let d0 = compute_temperature_dist(&[(10, 1.0), (20, 4.0), (30, 2.0)], &sp_greedy);
        assert_eq!(d0, vec![(20, 1.0)]);

        // 2. Temperature > 0 computes exact softmax, respects top_k / top_p / min_p, and sums to 1.
        let mut sp_t = SamplingParams::default();
        sp_t.temperature = 0.8;
        sp_t.top_k = 3;
        sp_t.top_p = 0.95;
        sp_t.min_p = 0.0;
        sp_t.seed = Some(1234);
        let dist = compute_temperature_dist(
            &[(100, 2.0), (200, 1.2), (300, 0.4), (400, -3.0)],
            &sp_t,
        );
        assert!(dist.len() <= 3);
        let sum: f32 = dist.iter().map(|&(_, p)| p).sum();
        assert!((sum - 1.0).abs() < 1e-5, "sum={sum}");

        // 3. `select_draft_paths_with_sampling` is deterministic across calls and caches exact `q_T`.
        let cand_ids = vec![10i32, 20, 30, 40, 11, 21, 31, 41];
        let unary = vec![2.0f32, 1.8, 0.5, -1.0, 1.5, 1.4, 0.3, -0.5];
        // batch_size=1, k_steps=2, top_k=4 -> rows_per_seq = 1 + 1*4 = 5 -> 20 edges.
        let edges = vec![0.1f32; 20];
        let sp_refs = [&sp_t];
        let sb = DFlash2SamplingBatch {
            seq_ids: &[7],
            sampling: &sp_refs,
            step_id: 99,
        };
        let (toks_a, cached_a) =
            select_draft_paths_with_sampling(&cand_ids, &unary, &edges, 1, 2, 4, Some(sb));
        let (toks_b, cached_b) =
            select_draft_paths_with_sampling(&cand_ids, &unary, &edges, 1, 2, 4, Some(sb));
        assert_eq!(toks_a, toks_b);
        let c = cached_a[0].as_ref().expect("cached stochastic q_T");
        assert_eq!(c.seq_id, 7);
        assert_eq!(c.draft_tokens, toks_a[0]);
        assert_eq!(c.step_dists.len(), 2);
        assert_eq!(c.step_dists, cached_b[0].as_ref().unwrap().step_dists);
        for (step, &dtok) in c.draft_tokens.iter().enumerate() {
            let p_dtok = c.step_dists[step]
                .iter()
                .find(|&&(id, _)| id == dtok)
                .map(|&(_, p)| p)
                .unwrap_or(0.0);
            assert!(p_dtok > 0.0, "sampled draft token must have q_T(x) > 0");
        }

        // 4. Qwen4 adaptive draft widths {7, 5, 3, 2} (block_size {8, 6, 4, 3}) all fit in ONE
        //    shared CUDA Graph draft workspace across B=1..4 without workspace rebuild!
        let rt = CudaRuntime::new_mock(4, DEFAULT_MOCK_T10_MEM_BYTES);
        let bindings = DFlash2DraftGraphBindings {
            stream_raw: 0x1000,
            embed_tokens_tp: 0x2000,
            embed_scale_addr: 0,
            embed_is_nvfp4: false,
            lm_head_tp: 0x3000,
            lm_head_scale: 0x4000,
            lm_head_scale2: 0,
            lm_head_mode: 1,
            vocab_start: 0,
            vocab_end: 62_080,
            world_size: 4,
            p2p_staging_addr: 0x5000,
        };
        let ws = DFlash2SharedDraftWorkspace::new(
            &rt,
            bindings,
            SPEC_DEVICE_CHAIN_MAX_BATCH,
            8,
            7,
            2048,
            512,
            256,
            512,
            1536,
            64,
            62_080,
            16,
            16,
            true,
            true,
        )
        .unwrap();
        for b in 1..=SPEC_DEVICE_CHAIN_MAX_BATCH {
            for &k_steps in &[7usize, 5, 3, 2] {
                let block_size = k_steps + 1;
                let t_draft = b * block_size;
                let m_mask = b * k_steps;
                let total_meta_i32 = align4(t_draft) * 2 + align4(b) * 3;
                let topk_elems = m_mask * 16;
                let total_topk_packed = align4(topk_elems) + topk_elems;
                let rows_per_seq = 1 + k_steps.saturating_sub(1) * 16;
                let total_edge_in_i32 = align4(b) + align4(m_mask * 16) + m_mask;
                let total_edge_elems = b * rows_per_seq * 16 + m_mask * 16;
                assert!(
                    ws.can_host(
                        bindings,
                        b,
                        t_draft,
                        m_mask,
                        total_meta_i32,
                        total_topk_packed,
                        total_edge_in_i32,
                        total_edge_elems,
                        true,
                    ),
                    "Qwen4 shared workspace must host adaptive B={b}, k={k_steps} without rebuild"
                );
            }
        }
    }
}
