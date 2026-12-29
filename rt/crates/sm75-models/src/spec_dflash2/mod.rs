//! Real GPU `Qwen4DFlash2GpuDrafter` (`RadixArk/Qwen4-35B-A3B-Dflash2`):
//!
//! - Exact BF16 -> FP16 or Wave R1-B zero-redundancy SM75 native INT8 `Group128` weights with full
//!   SM75 BF16-range transport codec (`dflash2_sm75.py` parity:
//!   `attn_out * (attention_value_scale / 256)` before `o_proj`, MLP `x / 32` before `gate_up_proj`,
//!   FP32 BF16-RNE SwiGLU + dynamic pow2 row-scale + GPU P2P `amax` sync before `down_proj` +
//!   `*(shared_scale / 256)`, and FP32 BF16-RNE residual RMSNorm `* 256`).
//! - Wave R1-B.2 Turbo SM75 INT8 dispatch (`Contract C-R1B.2`):
//!   - Decode/verify (`M <= 8`): zero-activation-quantization `int8_gemv_w8a16_group128` by default
//!     (opt-in `SM75_RT_INT8_DECODE_W8A8=1` switches `M <= 8` back to `__dp4a` W8A8 for A/B);
//!   - Context & batched draft (`M > 8`): Humming `m8n8k16` 2x IMMA (`use_stream_k = 1` for skinny
//!     `N <= 512 && K >= 2048` with `humming_locks`, auto-fallback `sk=0` -> `__dp4a` GEMV);
//!   - Fused single-copy `qkv_proj` (`[768, 2048]` draft) & `kv_proj` (`[256, 2048]` context) +
//!     shared `W8A16` `lm_head_tp` + hard-locked FP16 `CandidateSelector.hidden_projection`.
//! - Configurable draft block SWA (`config.is_causal` respected first, then `dflash_config.causal`,
//!   defaulting to `false`, matching `qwen3_dflash.py:88-92`) over 5-layer SWA context KV ring pool
//!   (`window = 2048`, `kv_heads_local = 1` on TP4 -> 20 MiB/rank).
//! - Fused dynamic grouped convolutions (`attention_conv` & `mlp_conv`: single `proj_both` GEMM ->
//!   `sm75_dflash2_dynamic_grouped_conv_scaled_fp16`).
//! - Ultra-low-latency propose (`< 2 ms`): thread-local CUDA Graph capture & replay for both
//!   committed context-KV append (`cap <= 64`) and 5-layer draft + `h_sel` + `lm_head_tp` + `topk`
//!   (`B <= 16`, `SM75_DFLASH2_DISABLE_GRAPH=1` eager fallback), SM75 cuBLAS Tensor Core GEMMs for
//!   FP16 `M >= 3` (`sm75_fp16_gemv_nt` for skinny `M <= 2`), persistent `PinnedBuffer` staging with
//!   RAII `StreamSyncOnDrop`, single-CTA P2P AllReduce (`elems <= 32768`), and 1-launch batched
//!   all-edges kernel (`sm75_dflash2_all_edges_partial_f32`) with only 2x host syncs.

use crate::context::{env_int8_cublaslt_prefill, transposed_tc_int8_min_m};
use crate::muse_glimmer::muse_humming_nvfp4_launch_policy;
use crate::qwen4_full::{f32_to_fp8_e4m3fn, fuse_nvfp4_w13_scales};
use crate::spec_gpu::{
    decode_cols_f16, decode_raw_slice_f16, decode_rows_f16, load_full_f16,
    p2p_allreduce_fp16_with_peer_scratch, resolve_required, spec_allgather_and_sum_peer_fp16,
    upload_bytes, upload_f16, upload_f32, DeviceChainVerifyState, SharedTargetLmHead,
    SpecRuntimeRefs, SPEC_DEVICE_CHAIN_MAX_BATCH,
};
use rayon::prelude::*;
use sm75_aot_sys::types::Sm75HummingInt8GemmArgs;
use sm75_aot_sys::{
    Sm75AotLibrary, Sm75HummingGemmArgs, Sm75HummingGemmKind, Sm75HummingRepackArgs,
    Sm75HummingWeightDType, SM75_ERR_UNSUPPORTED,
};
use sm75_core::{
    DenseQuantMode, LmHeadQuantMode, Result, Sm75Error, DEFAULT_INT8_SQNR_MIN_DB,
};
use sm75_cuda::{
    is_thread_local_capture_active, CublasHandle, CudaBackend, CudaEvent, CudaRuntime, CudaStream,
    DeviceBuffer, PinnedBuffer, StaticArena, ThreadLocalCudaGraph,
};
use sm75_loader::quant_int8::quantize_f32_to_int8_g128_flat;
use sm75_loader::{
    bf16_bits_to_f32, decode_scale_bytes_to_f32, f16_bits_to_f32, f32_to_f16_bits_clamped,
    fp8_e4m3fn_to_f32, quantize_bf16_to_int8_g128_flat, quantize_fp16_to_int8_g128_flat,
    resolve_fp8_scale_block_dims, should_never_quantize_tensor,
    transform_humming_nvfp4_weight_scale, wildcard_match, QuantInt8Weight,
    RealCheckpointInspector, SafeDType, INT8_BS_TILE_N, INT8_GROUP_SIZE,
};
use std::collections::{BTreeMap, HashMap};
use std::ffi::c_void;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

pub(super) const DFLASH2_CTX_CHUNK_TOKENS: usize = 512;
pub(super) const DFLASH2_CTX_GRAPH_MAX_TOKENS: usize = 64;
pub(super) const DFLASH2_DRAFT_GRAPH_MAX_BATCH: usize = 16;
pub(super) const DFLASH2_LM_HEAD_CHUNK_ROWS: usize = 64;
pub(super) const DFLASH2_GEMV_MAX_M: usize = 2;
pub(super) const DFLASH2_SM75_ACTIVATION_GAIN: f32 = 32.0;
pub(super) const DFLASH2_SM75_RESIDUAL_GAIN: f32 = 256.0;
pub(super) const DFLASH2_SM75_HALF_PAYLOAD_LIMIT: f32 = 32752.0;
pub(super) const DFLASH2_P2P_SINGLE_CTA_MAX_FP16_ELEMS: usize = 32_768;
pub(super) const DFLASH2_P2P_PER_TOK_MAX_TOKENS: usize = 64;
pub(super) const DFLASH2_P2P_PER_TOK_HIDDEN_SIZE: usize = 2048;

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

mod adaptive;
mod int8;
mod kernels;
mod loader;
mod runtime;
mod workspace;

pub use adaptive::*;
pub use int8::*;
use kernels::*;
use loader::*;
use workspace::*;

pub(super) const fn align4(n: usize) -> usize {
    (n + 3) & !3
}

#[inline]
pub(super) const fn select_ctx_graph_cap(num_tokens: usize) -> Option<usize> {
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

/// Zero-copy shared reference to a target model's replicated NVFP4 `embed_tokens` table
/// (`sm75_nvfp4_embedding_lookup_fp16`, Contract C-003/C-006 for Muse-Glimmer-1.5-30B-NVFP4).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SharedTargetNvfp4Embed {
    pub w_packed_addr: usize,
    pub w_scale_fp8_addr: usize,
    pub w_scale2: f32,
    pub apply_unit_rmsnorm: bool,
    pub rms_eps: f32,
}

/// Parsed configuration for a DFlash2 draft checkpoint (`config.json` + `dflash_config` +
/// optional ModelOpt `quantization_config`). Supports both Qwen4 DFlash2-7 and
/// `meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant` (`block_size=16`, `H=6656`, `W4A16_NVFP4`).
#[derive(Debug, Clone)]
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

pub(super) struct DFlash2ConvWeights {
    base_prepare: DeviceBuffer,     // FP16 [taps, hidden_size]
    base_finish: DeviceBuffer,      // FP16 [taps, hidden_size]
    proj_both: DFlash2LinearWeight, // FP16 (Muse excluded) or INT8 Group128 [2 * taps * num_groups, H]
}

impl DFlash2ConvWeights {
    fn vram_bytes(&self) -> u64 {
        (self.base_prepare.len() + self.base_finish.len() + self.proj_both.vram_bytes()) as u64
    }
}

pub(super) enum DFlash2QkvWeights {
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

pub(super) struct DFlash2LayerWeights {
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

pub(super) struct DFlash2CandidateSelectorWeights {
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

pub(super) struct DFlash2KvRingLayer {
    k_ring: DeviceBuffer, // FP16 [max_seq_slots * window_size, kv_heads_local, head_dim]
    v_ring: DeviceBuffer, // FP16 [max_seq_slots * window_size, kv_heads_local, head_dim]
}

impl DFlash2KvRingLayer {
    fn vram_bytes(&self) -> u64 {
        (self.k_ring.len() + self.v_ring.len()) as u64
    }
}

#[derive(Clone, Copy)]
pub(super) struct CtxKvItem {
    src_row: usize,
    seq_slot: u32,
    pos: u32,
}

/// Persistent page-locked host staging buffers eliminating all pageable H2D/D2H transfers.
pub(super) struct DFlash2PinnedStaging {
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
pub(super) fn ensure_pinned_bytes(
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
pub(super) struct StreamSyncOnDrop<'a> {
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
    // Adaptive draft-width controller (`SM75_DFLASH_ADAPTIVE=1` default; used by Muse-Glimmer)
    adaptive_ctrl: MuseAdaptiveDraftController,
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
            .field("adaptive_enabled", &self.adaptive_ctrl.is_enabled())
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

impl Qwen4DFlash2GpuDrafter {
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

    #[inline]
    pub fn adaptive_controller(&self) -> &MuseAdaptiveDraftController {
        &self.adaptive_ctrl
    }

    #[inline]
    pub fn adaptive_controller_mut(&mut self) -> &mut MuseAdaptiveDraftController {
        &mut self.adaptive_ctrl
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
        self.pending_async_ctx.clear();
        self.device_chain.reset();
    }

}

#[cfg(test)]
mod tests;
