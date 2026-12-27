//! NVIDIA ModelOpt mixed-precision quantization recipe parser (`quantization_config`
//! inside `config.json` and `hf_quant_config.json`).

use crate::real_weights::CheckpointKind;
use crate::safetensors::SafeDType;
use serde::{Deserialize, Serialize};
use sm75_core::{QuantScheme, Result};
use std::collections::BTreeMap;
use std::path::Path;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LayerPrecision {
    Nvfp4,
    Fp8,
    Fp16,
    Bf16,
    Fp32,
}

impl LayerPrecision {
    pub fn from_algo_str(s: &str) -> Option<Self> {
        let up = s.trim().to_ascii_uppercase();
        if up.contains("NVFP4") || up.contains("FP4") {
            Some(Self::Nvfp4)
        } else if up.contains("FP8") {
            Some(Self::Fp8)
        } else if up == "FP16" || up == "FLOAT16" || up == "HALF" {
            Some(Self::Fp16)
        } else if up == "BF16" || up == "BFLOAT16" {
            Some(Self::Bf16)
        } else if up == "FP32" || up == "FLOAT32" || up == "FLOAT" {
            Some(Self::Fp32)
        } else {
            None
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModeloptMixedRecipe {
    pub quant_method: String,
    pub default_quant_precision: LayerPrecision,
    pub exclude_patterns: Vec<String>,
    pub layer_overrides: BTreeMap<String, LayerPrecision>,
    pub nvfp4_group_size: u32,
}

impl ModeloptMixedRecipe {
    pub fn default_for_scheme(scheme: QuantScheme) -> Self {
        let default_quant_precision = match scheme {
            QuantScheme::Nvfp4Mixed => LayerPrecision::Nvfp4,
            QuantScheme::Fp8 => LayerPrecision::Fp8,
        };
        Self {
            quant_method: match scheme {
                QuantScheme::Nvfp4Mixed => "modelopt_fp4".to_string(),
                QuantScheme::Fp8 => "fp8".to_string(),
            },
            default_quant_precision,
            exclude_patterns: default_fp16_exclusions(),
            layer_overrides: BTreeMap::new(),
            nvfp4_group_size: 16,
        }
    }

    /// Build a recipe tuned for a detected production checkpoint family while keeping
    /// all 5 never-quantize component categories strictly protected.
    pub fn default_for_checkpoint(kind: CheckpointKind) -> Self {
        match kind {
            CheckpointKind::Qwen4Nvfp4 => Self::default_for_scheme(QuantScheme::Nvfp4Mixed),
            CheckpointKind::Qwen4Fp8 => Self {
                quant_method: "fp8".to_string(),
                default_quant_precision: LayerPrecision::Fp8,
                exclude_patterns: default_fp16_exclusions(),
                layer_overrides: BTreeMap::new(),
                nvfp4_group_size: 16,
            },
            CheckpointKind::Qwen38Fp8 => Self {
                quant_method: "fp8".to_string(),
                default_quant_precision: LayerPrecision::Fp8,
                exclude_patterns: default_fp16_exclusions(),
                layer_overrides: BTreeMap::new(),
                nvfp4_group_size: 16,
            },
            CheckpointKind::Qwen38Nvfp4 => {
                // ModelOpt MIXED_PRECISION: MLP + lm_head use NVFP4 (group_size=16),
                // linear_attn / self_attn projections use FP8, MTP & protected modules stay BF16/FP16.
                let mut overrides = BTreeMap::new();
                for pat in [
                    "*mlp.gate_proj",
                    "*mlp.up_proj",
                    "*mlp.down_proj",
                    "lm_head",
                ] {
                    overrides.insert(pat.to_string(), LayerPrecision::Nvfp4);
                }
                for pat in [
                    "*linear_attn.in_proj_qkv",
                    "*linear_attn.in_proj_qkvz",
                    "*linear_attn.in_proj_z",
                    "*linear_attn.out_proj",
                    "*self_attn.q_proj",
                    "*self_attn.k_proj",
                    "*self_attn.v_proj",
                    "*self_attn.o_proj",
                ] {
                    overrides.insert(pat.to_string(), LayerPrecision::Fp8);
                }
                Self {
                    quant_method: "modelopt".to_string(),
                    default_quant_precision: LayerPrecision::Fp16,
                    exclude_patterns: default_fp16_exclusions(),
                    layer_overrides: overrides,
                    nvfp4_group_size: 16,
                }
            }
            CheckpointKind::MuseGlimmerNvfp4 => {
                // NVFP4 W4A16 (group_size=16) + Ephemeral Vision (vision/visual protected FP16)
                // + Hybrid 39L SWA-2048 / 13L Global NoPE KV.
                let mut recipe = Self::default_for_scheme(QuantScheme::Nvfp4Mixed);
                recipe.quant_method = "modelopt_fp4".to_string();
                recipe.nvfp4_group_size = 16;
                recipe
            }
            CheckpointKind::DSparkDraft => Self {
                quant_method: "none".to_string(),
                default_quant_precision: LayerPrecision::Bf16,
                exclude_patterns: default_fp16_exclusions(),
                layer_overrides: BTreeMap::new(),
                nvfp4_group_size: 16,
            },
            CheckpointKind::Unknown => Self::default_for_scheme(QuantScheme::Fp8),
        }
    }

    /// Build a recipe from a model directory using the detected `CheckpointKind` as fallback
    /// and overlaying `config.json` (`quantization_config`) and `hf_quant_config.json`.
    pub fn from_model_dir_for_checkpoint(
        model_dir: &Path,
        kind: CheckpointKind,
    ) -> Result<Self> {
        let cfg_path = model_dir.join("config.json");
        let hf_quant_path = model_dir.join("hf_quant_config.json");
        let cfg_str = if cfg_path.exists() {
            Some(std::fs::read_to_string(&cfg_path)?)
        } else {
            None
        };
        let hf_quant_str = if hf_quant_path.exists() {
            Some(std::fs::read_to_string(&hf_quant_path)?)
        } else {
            None
        };
        Self::from_json_strs_for_checkpoint(cfg_str.as_deref(), hf_quant_str.as_deref(), kind)
    }

    /// Parse recipe JSON text slices seeded with checkpoint-specific defaults.
    pub fn from_json_strs_for_checkpoint(
        config_json: Option<&str>,
        hf_quant_json: Option<&str>,
        kind: CheckpointKind,
    ) -> Result<Self> {
        let mut recipe = Self::default_for_checkpoint(kind);
        let has_explicit_quant_cfg = has_quant_config_block(config_json, hf_quant_json);
        // For MIXED_PRECISION checkpoints, keep seeded overrides unless JSON provides explicit quantized_layers.
        if has_explicit_quant_cfg && kind == CheckpointKind::Qwen38Nvfp4 {
            let json_has_ql = json_has_quantized_layers(config_json, hf_quant_json);
            if json_has_ql {
                recipe.layer_overrides.clear();
            }
        }
        if let Some(raw) = config_json {
            let val: serde_json::Value = serde_json::from_str(raw)?;
            if let Some(qc) = val.get("quantization_config") {
                recipe.apply_quant_object(qc);
            } else if let Some(tc) = val.get("text_config") {
                if let Some(qc) = tc.get("quantization_config") {
                    recipe.apply_quant_object(qc);
                }
            }
        }
        if let Some(raw) = hf_quant_json {
            let val: serde_json::Value = serde_json::from_str(raw)?;
            let q = val.get("quantization").unwrap_or(&val);
            recipe.apply_quant_object(q);
        }
        recipe.exclude_patterns.sort();
        recipe.exclude_patterns.dedup();
        Ok(recipe)
    }

    /// Parse optional `weight_block_size: [block_n, block_k]` from `config.json` / `hf_quant_config.json`,
    /// defaulting to `(128, 128)`.
    pub fn parse_fp8_block_size(
        config_json: Option<&str>,
        hf_quant_json: Option<&str>,
    ) -> (usize, usize) {
        for raw_opt in [hf_quant_json, config_json] {
            let Some(raw) = raw_opt else {
                continue;
            };
            let Ok(val) = serde_json::from_str::<serde_json::Value>(raw) else {
                continue;
            };
            let candidates = [
                val.get("quantization"),
                val.get("quantization_config"),
                val.get("text_config").and_then(|tc| tc.get("quantization_config")),
                Some(&val),
            ];
            for obj_opt in candidates {
                let Some(obj) = obj_opt else {
                    continue;
                };
                if let Some(arr) = obj.get("weight_block_size").and_then(|v| v.as_array()) {
                    if arr.len() == 2 {
                        let bn = arr[0].as_u64().unwrap_or(128) as usize;
                        let bk = arr[1].as_u64().unwrap_or(128) as usize;
                        if bn > 0 && bk > 0 {
                            return (bn, bk);
                        }
                    }
                }
            }
        }
        (128, 128)
    }

    /// Returns `true` if `config.json` or `hf_quant_config.json` declares `MIXED_PRECISION`.
    pub fn is_mixed_precision_config(
        config_json: Option<&str>,
        hf_quant_json: Option<&str>,
    ) -> bool {
        for raw_opt in [hf_quant_json, config_json] {
            let Some(raw) = raw_opt else {
                continue;
            };
            let Ok(val) = serde_json::from_str::<serde_json::Value>(raw) else {
                continue;
            };
            for obj_opt in [
                val.get("quantization"),
                val.get("quantization_config"),
                val.get("text_config").and_then(|tc| tc.get("quantization_config")),
                Some(&val),
            ] {
                if let Some(algo) = obj_opt
                    .and_then(|o| o.get("quant_algo"))
                    .and_then(|v| v.as_str())
                {
                    if algo.to_ascii_uppercase().contains("MIXED") {
                        return true;
                    }
                }
            }
        }
        false
    }

    /// Parse `config.json` (`quantization_config`) and optional `hf_quant_config.json` from a model dir.
    pub fn from_model_dir(model_dir: &Path, fallback_scheme: QuantScheme) -> Result<Self> {
        let cfg_path = model_dir.join("config.json");
        let hf_quant_path = model_dir.join("hf_quant_config.json");
        let cfg_str = if cfg_path.exists() {
            Some(std::fs::read_to_string(&cfg_path)?)
        } else {
            None
        };
        let hf_quant_str = if hf_quant_path.exists() {
            Some(std::fs::read_to_string(&hf_quant_path)?)
        } else {
            None
        };
        Self::from_json_strs(cfg_str.as_deref(), hf_quant_str.as_deref(), fallback_scheme)
    }

    /// Parse recipe directly from optional JSON text slices (`config.json` and `hf_quant_config.json`).
    pub fn from_json_strs(
        config_json: Option<&str>,
        hf_quant_json: Option<&str>,
        fallback_scheme: QuantScheme,
    ) -> Result<Self> {
        let mut recipe = Self::default_for_scheme(fallback_scheme);

        if let Some(raw) = config_json {
            let val: serde_json::Value = serde_json::from_str(raw)?;
            if let Some(qc) = val.get("quantization_config") {
                recipe.apply_quant_object(qc);
            } else if let Some(tc) = val.get("text_config") {
                if let Some(qc) = tc.get("quantization_config") {
                    recipe.apply_quant_object(qc);
                }
            }
        }

        if let Some(raw) = hf_quant_json {
            let val: serde_json::Value = serde_json::from_str(raw)?;
            let q = val.get("quantization").unwrap_or(&val);
            recipe.apply_quant_object(q);
        }

        recipe.exclude_patterns.sort();
        recipe.exclude_patterns.dedup();
        Ok(recipe)
    }

    fn apply_quant_object(&mut self, obj: &serde_json::Value) {
        if let Some(m) = obj.get("quant_method").and_then(|v| v.as_str()) {
            self.quant_method = m.to_string();
        }
        if let Some(algo) = obj.get("quant_algo").and_then(|v| v.as_str()) {
            let up = algo.trim().to_ascii_uppercase();
            if up.contains("MIXED") {
                // MIXED_PRECISION relies on per-layer `quantized_layers`; unlisted weights remain BF16/FP16.
                self.default_quant_precision = LayerPrecision::Fp16;
            } else if let Some(p) = LayerPrecision::from_algo_str(algo) {
                self.default_quant_precision = p;
            }
        } else if let Some(m) = obj.get("quant_method").and_then(|v| v.as_str()) {
            // Standard HF FP8 configs omit `quant_algo` and specify only `"quant_method": "fp8"`.
            let ml = m.trim().to_ascii_lowercase();
            if ml == "fp8" {
                self.default_quant_precision = LayerPrecision::Fp8;
            } else if ml == "modelopt_fp4" || ml == "nvfp4" {
                self.default_quant_precision = LayerPrecision::Nvfp4;
            }
        }
        if let Some(gs) = obj.get("group_size").and_then(|v| v.as_u64()) {
            self.nvfp4_group_size = gs as u32;
        }
        for key in [
            "exclude_modules",
            "ignore",
            "modules_to_not_convert",
            "ignored_layers",
        ] {
            if let Some(arr) = obj.get(key).and_then(|v| v.as_array()) {
                for item in arr {
                    if let Some(pat) = item.as_str() {
                        self.exclude_patterns.push(pat.to_string());
                    }
                }
            }
        }
        if let Some(ql) = obj.get("quantized_layers").and_then(|v| v.as_object()) {
            for (layer_name, spec) in ql {
                let algo = spec
                    .get("quant_algo")
                    .and_then(|v| v.as_str())
                    .or_else(|| spec.as_str());
                if let Some(a) = algo {
                    if let Some(p) = LayerPrecision::from_algo_str(a) {
                        self.layer_overrides.insert(layer_name.clone(), p);
                    }
                }
                if let Some(gs) = spec.get("group_size").and_then(|v| v.as_u64()) {
                    if algo
                        .map(|a| a.to_ascii_uppercase().contains("FP4"))
                        .unwrap_or(false)
                    {
                        self.nvfp4_group_size = gs as u32;
                    }
                }
            }
        }
    }

    /// Resolve effective precision for a given tensor name (e.g. `model.layers.0.mlp.experts.5.down_proj.weight`).
    pub fn precision_for_tensor(&self, tensor_name: &str) -> LayerPrecision {
        let module_name = strip_tensor_suffix(tensor_name);
        let alt_module_name = toggle_language_model_prefix(module_name);

        // 1. Scale metadata tensors always stay FP32 regardless of module overrides.
        if is_scale_tensor(tensor_name) {
            return LayerPrecision::Fp32;
        }

        // 2. Hard lock the 5 never-quantize component categories BEFORE evaluating
        //    `layer_overrides` so prefix/wildcard overrides (`"*"`, `"model.layers.0.mlp"`,
        //    `"model.layers.0.linear_attn"`, etc.) can NEVER bypass protection.
        //    Only an explicit exact (non-wildcard) `lm_head` override is permitted
        //    (supports ModelOpt MIXED_PRECISION `lm_head -> NVFP4`).
        if is_never_quantize_protected(tensor_name) {
            let mod_lower = module_name.to_ascii_lowercase();
            let is_lm_head = mod_lower == "lm_head" || mod_lower.ends_with(".lm_head");
            if is_lm_head {
                if let Some(&prec) = self.layer_overrides.get(tensor_name) {
                    return prec;
                }
                if let Some(&prec) = self.layer_overrides.get(module_name) {
                    return prec;
                }
                if let Some(alt) = alt_module_name.as_deref() {
                    if let Some(&prec) = self.layer_overrides.get(alt) {
                        return prec;
                    }
                }
            }
            return LayerPrecision::Fp16;
        }

        // 3. Exact, prefix, or wildcard match in `quantized_layers` overrides for eligible weights.
        if let Some(&prec) = self.layer_overrides.get(tensor_name) {
            return prec;
        }
        if let Some(&prec) = self.layer_overrides.get(module_name) {
            return prec;
        }
        if let Some(alt) = alt_module_name.as_deref() {
            if let Some(&prec) = self.layer_overrides.get(alt) {
                return prec;
            }
        }
        // Prefer deterministic specificity over `BTreeMap` ASCII order (since `'*' < 'm'`):
        // non-wildcard longest prefix beats wildcard; among wildcards, most literal chars wins.
        let mut best: Option<((u8, usize, usize), LayerPrecision)> = None;
        for (prefix, &prec) in &self.layer_overrides {
            let matched = matches_override(prefix, module_name)
                || alt_module_name
                    .as_deref()
                    .map(|alt| matches_override(prefix, alt))
                    .unwrap_or(false);
            if !matched {
                continue;
            }
            let is_wildcard = prefix.contains('*') || prefix.contains('?');
            let literal_len = prefix.bytes().filter(|&b| b != b'*' && b != b'?').count();
            let rank = (u8::from(!is_wildcard), literal_len, prefix.len());
            if best.map(|(b_rank, _)| rank > b_rank).unwrap_or(true) {
                best = Some((rank, prec));
            }
        }
        if let Some((_, prec)) = best {
            return prec;
        }

        // 4. Inherently FP16/FP32 tensors (any remaining guards not already caught above).
        if is_inherently_fp16(tensor_name, module_name) {
            return LayerPrecision::Fp16;
        }

        // 5. Explicit exclusion patterns from ModelOpt / HF config.
        for pat in &self.exclude_patterns {
            if wildcard_match(pat, tensor_name)
                || wildcard_match(pat, module_name)
                || alt_module_name
                    .as_deref()
                    .map(|alt| wildcard_match(pat, alt))
                    .unwrap_or(false)
            {
                return LayerPrecision::Fp16;
            }
        }

        self.default_quant_precision
    }

    /// Resolve effective precision using real safetensors metadata (handles mixed FP8 + NVFP4
    /// checkpoints such as `Qwen3.8-27B-NVFP4` even when JSON configs omit per-layer entries).
    pub fn precision_for_tensor_with_meta(
        &self,
        tensor_name: &str,
        dtype: SafeDType,
        has_scale_inv: bool,
        has_scale_2: bool,
    ) -> LayerPrecision {
        if is_scale_tensor(tensor_name) {
            return LayerPrecision::Fp32;
        }
        if is_never_quantize_protected(tensor_name) && !tensor_name.to_ascii_lowercase().contains("lm_head") {
            return if dtype == SafeDType::F32 {
                LayerPrecision::Fp32
            } else {
                LayerPrecision::Fp16
            };
        }
        if tensor_name.to_ascii_lowercase().contains("mtp.") {
            return match dtype {
                SafeDType::F32 => LayerPrecision::Fp32,
                SafeDType::BF16 => LayerPrecision::Bf16,
                SafeDType::F8E4M3 => LayerPrecision::Fp8,
                SafeDType::U8 => LayerPrecision::Nvfp4,
                _ => LayerPrecision::Fp16,
            };
        }
        if has_scale_2 || dtype == SafeDType::U8 {
            return LayerPrecision::Nvfp4;
        }
        if dtype == SafeDType::F8E4M3 || has_scale_inv {
            return LayerPrecision::Fp8;
        }
        self.precision_for_tensor(tensor_name)
    }

    /// Whether a weight tensor requires SM75 Humming layout repack (`int32` interleaved tile).
    pub fn needs_humming_repack(&self, tensor_name: &str, dtype: SafeDType) -> bool {
        if !tensor_name.ends_with(".weight") {
            return false;
        }
        match self.precision_for_tensor(tensor_name) {
            LayerPrecision::Nvfp4 => matches!(dtype, SafeDType::U8 | SafeDType::I32 | SafeDType::U32),
            LayerPrecision::Fp8 => matches!(dtype, SafeDType::F8E4M3 | SafeDType::U8),
            _ => false,
        }
    }

    /// Deterministic canonical serialization for `.sm75pack` cache fingerprinting.
    pub fn canonical_bytes(&self) -> Vec<u8> {
        serde_json::to_vec(self).unwrap_or_default()
    }
}

fn default_fp16_exclusions() -> Vec<String> {
    vec![
        "*lm_head*".to_string(),
        "*embed_tokens*".to_string(),
        "*engram*".to_string(),
        "*ple*".to_string(),
        "*router*".to_string(),
        "*shared_expert_gate*".to_string(),
        "*indexer*".to_string(),
        "*index_qk_proj*".to_string(),
        "*conv1d*".to_string(),
        "*norm*".to_string(),
        "*visual*".to_string(),
        "*vision*".to_string(),
        "*mtp*".to_string(),
    ]
}

fn has_quant_config_block(config_json: Option<&str>, hf_quant_json: Option<&str>) -> bool {
    if hf_quant_json.is_some() {
        return true;
    }
    if let Some(raw) = config_json {
        if let Ok(val) = serde_json::from_str::<serde_json::Value>(raw) {
            return val.get("quantization_config").is_some()
                || val
                    .get("text_config")
                    .and_then(|tc| tc.get("quantization_config"))
                    .is_some();
        }
    }
    false
}

fn json_has_quantized_layers(config_json: Option<&str>, hf_quant_json: Option<&str>) -> bool {
    for raw_opt in [hf_quant_json, config_json] {
        let Some(raw) = raw_opt else {
            continue;
        };
        let Ok(val) = serde_json::from_str::<serde_json::Value>(raw) else {
            continue;
        };
        for obj_opt in [
            val.get("quantization"),
            val.get("quantization_config"),
            val.get("text_config").and_then(|tc| tc.get("quantization_config")),
            Some(&val),
        ] {
            if obj_opt
                .and_then(|o| o.get("quantized_layers"))
                .and_then(|v| v.as_object())
                .map(|m| !m.is_empty())
                .unwrap_or(false)
            {
                return true;
            }
        }
    }
    false
}

fn matches_override(prefix: &str, module_name: &str) -> bool {
    if module_name == prefix || module_name.starts_with(&format!("{prefix}.")) {
        return true;
    }
    if prefix.contains('*') || prefix.contains('?') {
        let lower = module_name.to_ascii_lowercase();
        if lower.starts_with("mtp.")
            || lower.contains(".mtp.")
            || lower.contains("visual.")
            || lower.contains("vision_")
            || lower.contains("indexer")
            || lower.contains("index_qk_proj")
            || lower.contains("shared_expert_gate")
        {
            return false;
        }
        return wildcard_match(prefix, module_name);
    }
    false
}

fn toggle_language_model_prefix(module_name: &str) -> Option<String> {
    if let Some(rest) = module_name.strip_prefix("model.language_model.") {
        Some(format!("model.{rest}"))
    } else if let Some(rest) = module_name.strip_prefix("model.") {
        if rest.starts_with("visual.") || rest.starts_with("vision") {
            None
        } else {
            Some(format!("model.language_model.{rest}"))
        }
    } else {
        None
    }
}

fn strip_tensor_suffix(name: &str) -> &str {
    for suffix in [
        ".weight_packed",
        ".weight_scale_inv",
        ".weight_scale_2",
        ".weight_scale",
        ".input_scale",
        ".scale_inv",
        ".scale",
        ".weight",
        ".bias",
    ] {
        if let Some(stripped) = name.strip_suffix(suffix) {
            return stripped;
        }
    }
    name
}

fn is_scale_tensor(name: &str) -> bool {
    name.ends_with("_scale")
        || name.ends_with("_scale_2")
        || name.ends_with("_scale_inv")
        || name.ends_with(".scale")
        || name.ends_with(".scale_inv")
}

/// Name-based guard for the 5 never-quantize component categories (Router/SharedGate,
/// QSA Indexer, `embed_tokens`/RMSNorm/`lm_head`, FP32/GDN/PLE/Engram state, and
/// packed NVFP4 metadata). Does not block `shared_expert.{gate,up,down}_proj` or SwiGLU `gate_proj`.
pub fn is_never_quantize_protected(tensor_name: &str) -> bool {
    let lower = tensor_name.to_ascii_lowercase();
    let module_name = strip_tensor_suffix(&lower);
    if lower.ends_with(".bias") || is_scale_tensor(&lower) || lower.contains("weight_packed") {
        return true;
    }
    if lower.contains("lm_head")
        || lower.contains("embed_tokens")
        || lower.contains("engram")
        || lower.starts_with("ple_")
        || lower.contains(".ple_")
        || lower.contains(".ple.")
        || lower.starts_with("ple.")
        || module_name == "ple"
        || module_name.ends_with(".ple")
        || lower.contains("conv1d")
        || lower.contains("layernorm")
        || lower.contains("rmsnorm")
        || lower.contains("_norm")
        || lower.contains(".norm.")
        || lower.contains("norm")
        || lower.contains("visual.")
        || lower.contains("vision_")
        || lower.contains("indexer")
        || lower.contains("index_qk_proj")
        || lower.contains("wq_b")
        || lower.contains("shared_expert_gate")
        || lower.contains(".router")
        || lower.starts_with("router.")
        || module_name == "router"
        || lower.contains("a_log")
        || lower.contains("dt_bias")
    {
        return true;
    }
    module_name.ends_with(".mlp.gate")
        || module_name.ends_with(".moe.gate")
        || module_name.ends_with(".block_sparse_moe.gate")
        || module_name == "gate"
}

fn is_inherently_fp16(tensor_name: &str, module_name: &str) -> bool {
    let lower = tensor_name.to_ascii_lowercase();
    if lower.ends_with(".bias") {
        return true;
    }
    if lower.contains("lm_head")
        || lower.contains("embed_tokens")
        || lower.contains("engram")
        || lower.starts_with("ple_")
        || lower.contains(".ple_")
        || lower.contains(".ple.")
        || lower.starts_with("ple.")
        || lower.contains("conv1d")
        || lower.contains("layernorm")
        || lower.contains("rmsnorm")
        || lower.contains("_norm")
        || lower.contains(".norm.")
        || lower.contains("visual.")
        || lower.contains("vision_")
        || lower.contains("indexer")
        || lower.contains("index_qk_proj")
        || lower.contains("wq_b")
        || lower.contains("shared_expert_gate")
        || lower.contains("router")
        || lower.contains("a_log")
        || lower.contains("dt_bias")
    {
        return true;
    }
    // MoE router gate (`*.mlp.gate.weight` or `*.block_sparse_moe.gate.weight`) stays FP16,
    // while MLP SwiGLU `gate_proj` remains quantized!
    let mod_lower = module_name.to_ascii_lowercase();
    mod_lower.ends_with(".mlp.gate")
        || mod_lower.ends_with(".moe.gate")
        || mod_lower.ends_with(".block_sparse_moe.gate")
        || mod_lower == "gate"
}

/// Simple glob wildcard matcher supporting `*` and `?` (case-sensitive, zero regex dependency).
pub fn wildcard_match(pattern: &str, text: &str) -> bool {
    let p = pattern.as_bytes();
    let t = text.as_bytes();
    let (mut pi, mut ti) = (0usize, 0usize);
    let mut star_pi: Option<usize> = None;
    let mut star_ti = 0usize;

    while ti < t.len() {
        if pi < p.len() && (p[pi] == b'?' || p[pi] == t[ti]) {
            pi += 1;
            ti += 1;
        } else if pi < p.len() && p[pi] == b'*' {
            star_pi = Some(pi);
            pi += 1;
            star_ti = ti;
        } else if let Some(sp) = star_pi {
            pi = sp + 1;
            star_ti += 1;
            ti = star_ti;
        } else {
            return false;
        }
    }
    while pi < p.len() && p[pi] == b'*' {
        pi += 1;
    }
    pi == p.len()
}
