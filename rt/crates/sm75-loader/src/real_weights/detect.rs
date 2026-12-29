use super::{CheckpointKind, DetectedCheckpoint, RealCheckpointInspector, RealLayerBindingSummary, TensorCheckRecord};
use crate::safetensors::SafeDType;
use std::collections::BTreeSet;
use std::path::Path;

impl RealCheckpointInspector {
    /// Inspect checkpoint tensor names & key metadata lazily to detect Qwen4-NVFP4,
    /// Qwen4-FP8, Qwen3.8-FP8, or Qwen3.8-NVFP4 and validate layer/expert/PLE/ViT coverage.
    pub fn detect_model_arch(&self) -> DetectedCheckpoint {
        let lm_prefix = if self.has_tensor("model.language_model.embed_tokens.weight")
            || self
                .tensor_names()
                .any(|n| n.starts_with("model.language_model.layers."))
        {
            "model.language_model.".to_string()
        } else {
            "model.".to_string()
        };

        let visual_prefix = if self
            .tensor_names()
            .any(|n| n.starts_with("model.visual."))
        {
            Some("model.visual.".to_string())
        } else if self.tensor_names().any(|n| n.starts_with("visual.")) {
            Some("visual.".to_string())
        } else if self
            .tensor_names()
            .any(|n| n.starts_with("model.vision_tower."))
        {
            Some("model.vision_tower.".to_string())
        } else if self.tensor_names().any(|n| n.starts_with("vision_tower.")) {
            Some("vision_tower.".to_string())
        } else {
            None
        };

        let mtp_prefix = if self
            .tensor_names()
            .any(|n| n.starts_with("model.language_model.mtp.layers.0."))
        {
            Some("model.language_model.mtp.".to_string())
        } else if self
            .tensor_names()
            .any(|n| n.starts_with("model.mtp.layers.0."))
        {
            Some("model.mtp.".to_string())
        } else if self
            .tensor_names()
            .any(|n| n.starts_with("mtp.layers.0."))
        {
            Some("mtp.".to_string())
        } else if self.has_tensor("model.language_model.mtp.fc.weight") {
            Some("model.language_model.mtp.".to_string())
        } else if self.has_tensor("mtp.fc.weight") {
            Some("mtp.".to_string())
        } else {
            None
        };
        let has_mtp = mtp_prefix.is_some();

        let layers_prefix = format!("{lm_prefix}layers.");
        let mut all_layers: BTreeSet<usize> = BTreeSet::new();
        let mut gdn_layers: BTreeSet<usize> = BTreeSet::new();
        let mut attn_layers: BTreeSet<usize> = BTreeSet::new();
        let mut expert_ids: BTreeSet<usize> = BTreeSet::new();
        let mut ple_layers: BTreeSet<usize> = BTreeSet::new();
        let mut ple_shard_names: Vec<String> = Vec::new();
        let mut vision_blocks: BTreeSet<usize> = BTreeSet::new();

        for name in self.tensor_names() {
            if let Some(rest) = name.strip_prefix(&layers_prefix) {
                if let Some((idx_str, tail)) = rest.split_once('.') {
                    if let Ok(layer_idx) = idx_str.parse::<usize>() {
                        all_layers.insert(layer_idx);
                        if tail.starts_with("linear_attn.") {
                            gdn_layers.insert(layer_idx);
                        } else if tail.starts_with("self_attn.") {
                            attn_layers.insert(layer_idx);
                        }
                        if tail.starts_with("ple.") {
                            ple_layers.insert(layer_idx);
                            if tail.contains("ngram_embedding.shard_") && tail.ends_with(".weight")
                            {
                                ple_shard_names.push(name.to_string());
                            }
                        }
                        if let Some(exp_rest) = tail.strip_prefix("mlp.experts.") {
                            if let Some((exp_str, _)) = exp_rest.split_once('.') {
                                if let Ok(eid) = exp_str.parse::<usize>() {
                                    expert_ids.insert(eid);
                                }
                            }
                        }
                    }
                }
            }
            if let Some(ref vp) = visual_prefix {
                let blocks_prefix = format!("{vp}blocks.");
                let layers_vis_prefix = format!("{vp}layers.");
                if let Some(rest) = name
                    .strip_prefix(&blocks_prefix)
                    .or_else(|| name.strip_prefix(&layers_vis_prefix))
                {
                    if let Some((blk_str, _)) = rest.split_once('.') {
                        if let Ok(bidx) = blk_str.parse::<usize>() {
                            vision_blocks.insert(bidx);
                        }
                    }
                }
            }
        }

        let embed_name = format!("{lm_prefix}embed_tokens.weight");
        let lm_head_name = "lm_head.weight".to_string();
        let has_embed_tokens = self.has_tensor(&embed_name);
        let has_lm_head = self.has_tensor(&lm_head_name);

        let gdn_qkv_cand_a = format!("{lm_prefix}layers.0.linear_attn.in_proj_qkv.weight");
        let gdn_qkv_cand_b = format!("{lm_prefix}layers.0.linear_attn.in_proj_qkvz.weight");
        let gdn_qkv_base = if self.has_tensor(&gdn_qkv_cand_a) {
            format!("{lm_prefix}layers.0.linear_attn.in_proj_qkv")
        } else if self.has_tensor(&gdn_qkv_cand_b) {
            format!("{lm_prefix}layers.0.linear_attn.in_proj_qkvz")
        } else {
            format!("{lm_prefix}layers.0.linear_attn.in_proj_qkv")
        };
        let gdn_qkv_name = format!("{gdn_qkv_base}.weight");
        let gdn_alog_name = format!("{lm_prefix}layers.0.linear_attn.A_log");
        let gdn_dt_name = format!("{lm_prefix}layers.0.linear_attn.dt_bias");
        let has_gdn_layer0 = self.has_tensor(&gdn_qkv_name) && self.has_tensor(&gdn_alog_name);

        let hc_norm_name = format!("{lm_prefix}layers.0.attn_hyper_connection.hc_norm.weight");
        let hc_down_name =
            format!("{lm_prefix}layers.0.attn_hyper_connection.input_mix_weight_down.weight");
        let hc_up_name =
            format!("{lm_prefix}layers.0.attn_hyper_connection.input_mix_weight_up.weight");
        let hc_inj_name =
            format!("{lm_prefix}layers.0.attn_hyper_connection.block_inject_weight.weight");
        let has_hc_gated_residual = self.has_tensor(&hc_norm_name)
            && self.has_tensor(&hc_down_name)
            && self.has_tensor(&hc_up_name)
            && self.has_tensor(&hc_inj_name);

        let moe_gate_name = format!("{lm_prefix}layers.0.mlp.gate.weight");
        let moe_exp0_gate_name = format!("{lm_prefix}layers.0.mlp.experts.0.gate_proj.weight");
        let moe_exp0_gate_s2 =
            format!("{lm_prefix}layers.0.mlp.experts.0.gate_proj.weight_scale_2");
        let moe_exp0_gate_sinv =
            format!("{lm_prefix}layers.0.mlp.experts.0.gate_proj.weight_scale_inv");
        let has_moe_experts = !expert_ids.is_empty() || self.has_tensor(&moe_exp0_gate_name);

        let qsa_q_name = format!("{lm_prefix}layers.3.self_attn.q_proj.weight");
        let qsa_idx_cand_a = format!("{lm_prefix}layers.3.self_attn.index_qk_proj.weight");
        let qsa_idx_cand_b = format!("{lm_prefix}layers.3.self_attn.indexer.index_qk_proj.weight");
        let qsa_idx_name = if self.has_tensor(&qsa_idx_cand_a) {
            Some(qsa_idx_cand_a.clone())
        } else if self.has_tensor(&qsa_idx_cand_b) {
            Some(qsa_idx_cand_b.clone())
        } else {
            None
        };
        let has_qsa_layer3 = self.has_tensor(&qsa_q_name) && qsa_idx_name.is_some();

        let ple_layer_index = ple_layers.iter().next().copied();
        let has_ple_layer = ple_layer_index.is_some();
        ple_shard_names.sort();

        // Compute exact PLE Engram total bytes from shard metadata (reads headers only, zero data faults).
        let mut ple_engram_total_bytes = 0u64;
        for name in &ple_shard_names {
            if let Some(meta) = self.tensor_meta(name) {
                ple_engram_total_bytes = ple_engram_total_bytes.saturating_add(meta.byte_len() as u64);
            }
        }

        let moe_weight_dtype = self.tensor_meta(&moe_exp0_gate_name).map(|m| m.dtype);
        let dense_probe_name = if self.has_tensor(&gdn_qkv_name) {
            gdn_qkv_name.clone()
        } else {
            format!("{lm_prefix}layers.0.mlp.gate_proj.weight")
        };
        let dense_weight_dtype = self.tensor_meta(&dense_probe_name).map(|m| m.dtype);

        let dense_s2_name = format!("{gdn_qkv_base}.weight_scale_2");
        let dense_sinv_name = format!("{gdn_qkv_base}.weight_scale_inv");
        let mlp0_gate_base = format!("{lm_prefix}layers.0.mlp.gate_proj");
        let mlp0_gate_w = format!("{mlp0_gate_base}.weight");
        let mlp0_gate_s = format!("{mlp0_gate_base}.weight_scale");
        let mlp0_gate_s2 = format!("{mlp0_gate_base}.weight_scale_2");
        let mlp0_gate_sinv = format!("{mlp0_gate_base}.weight_scale_inv");
        let mlp0_gate_dtype = self.tensor_meta(&mlp0_gate_w).map(|m| m.dtype);
        let lm_head_s2_name = "lm_head.weight_scale_2".to_string();

        // Check `config.json` hints for Muse-Glimmer NVFP4 (`modelopt` + `NVFP4` / `W4A16_NVFP4`)
        // and DSparkDraftModel (`model_type="qwen3"`, 5L full_attention).
        let cfg_text = self.read_config_json().ok().flatten();
        let hf_quant_text = self.read_hf_quant_config_json().ok().flatten();
        let (is_muse_model, is_muse_modelopt_nvfp4) =
            parse_muse_config_flags(cfg_text.as_deref(), hf_quant_text.as_deref());
        let muse_gate_proj_name =
            "model.language_model.layers.0.self_attn.gate_proj.weight".to_string();
        let has_muse_gate_proj = self.has_tensor(&muse_gate_proj_name);
        let cfg_is_dspark = cfg_text
            .as_deref()
            .map(|raw| {
                let low = raw.to_ascii_lowercase();
                low.contains("dsparkdraftmodel") || low.contains("\"dspark\"")
            })
            .unwrap_or(false);
        let has_dspark_keys = self.tensor_names().any(|n| {
            let low = n.to_ascii_lowercase();
            low.contains("dspark") || low.contains("markov") || low.contains("confidence_head")
        });
        let l0_self_q_name = format!("{lm_prefix}layers.0.self_attn.q_proj.weight");
        let l0_self_k_name = format!("{lm_prefix}layers.0.self_attn.k_proj.weight");
        let l0_self_q_shape = self.tensor_meta(&l0_self_q_name).map(|m| m.shape.clone());
        let l0_self_k_shape = self.tensor_meta(&l0_self_k_name).map(|m| m.shape.clone());
        let looks_like_qwen38_dspark = all_layers.len() == 5
            && gdn_layers.is_empty()
            && attn_layers.len() == 5
            && l0_self_q_shape.as_deref() == Some(&[4096, 5120][..])
            && l0_self_k_shape.as_deref() == Some(&[1024, 5120][..]);

        // NOTE: In `Qwen3.8-27B-NVFP4` (`modelopt MIXED_PRECISION`), `linear_attn.*` and
        // `self_attn.*` are FP8 while `mlp.{gate,up,down}_proj` and `lm_head` are NVFP4!
        // Always check BOTH `gdn_qkv` AND `mlp.gate_proj` / `lm_head` before picking Qwen38Fp8.
        let has_dense_nvfp4 = self.has_tensor(&dense_s2_name)
            || dense_weight_dtype == Some(SafeDType::U8)
            || self.has_tensor(&mlp0_gate_s2)
            || mlp0_gate_dtype == Some(SafeDType::U8)
            || self.has_tensor(&lm_head_s2_name);
        let has_dense_fp8 = self.has_tensor(&dense_sinv_name)
            || dense_weight_dtype == Some(SafeDType::F8E4M3)
            || mlp0_gate_dtype == Some(SafeDType::F8E4M3);

        let kind = if is_muse_model {
            if is_muse_modelopt_nvfp4 && has_muse_gate_proj {
                CheckpointKind::MuseGlimmerNvfp4
            } else if !is_muse_modelopt_nvfp4 {
                tracing::warn!(
                    model_dir = %self.model_dir.display(),
                    "Detected Muse-Glimmer checkpoint, but only ModelOpt MIXED_PRECISION NVFP4 checkpoints are supported in Phase 1; non-NVFP4 variants (FP8/INT4/BF16) are reserved for Phase 2."
                );
                CheckpointKind::Unknown
            } else {
                tracing::warn!(
                    model_dir = %self.model_dir.display(),
                    missing = %muse_gate_proj_name,
                    "Detected Muse-Glimmer ModelOpt NVFP4 config, but required attention gate tensor is missing."
                );
                CheckpointKind::Unknown
            }
        } else if has_moe_experts || has_hc_gated_residual {
            if self.has_tensor(&moe_exp0_gate_s2) || moe_weight_dtype == Some(SafeDType::U8) {
                CheckpointKind::Qwen4Nvfp4
            } else if self.has_tensor(&moe_exp0_gate_sinv)
                || moe_weight_dtype == Some(SafeDType::F8E4M3)
            {
                CheckpointKind::Qwen4Fp8
            } else {
                CheckpointKind::Unknown
            }
        } else if has_gdn_layer0 {
            if has_dense_nvfp4 {
                CheckpointKind::Qwen38Nvfp4
            } else if has_dense_fp8 {
                CheckpointKind::Qwen38Fp8
            } else {
                CheckpointKind::Unknown
            }
        } else if !attn_layers.is_empty()
            && (cfg_is_dspark || has_dspark_keys || looks_like_qwen38_dspark)
        {
            CheckpointKind::DSparkDraft
        } else {
            CheckpointKind::Unknown
        };

        let mut has_vision_encoder = false;
        let mut vision_pos_embed_shape = None;
        let mut vis_pos_name = None;
        let mut vis_blk0_qkv = None;
        if let Some(ref vp) = visual_prefix {
            if vp.ends_with("vision_tower.") {
                let layer0_prefix = format!("{vp}layers.0.");
                let patch_prefix = format!("{vp}patch_embedder.");
                has_vision_encoder = self
                    .tensor_names()
                    .any(|n| n.starts_with(&layer0_prefix) || n.starts_with(&patch_prefix));
                let pos_n = format!("{vp}pos_embed.weight");
                if let Some(meta) = self.tensor_meta(&pos_n) {
                    vision_pos_embed_shape = Some(meta.shape.clone());
                    vis_pos_name = Some(pos_n);
                }
            } else {
                let pos_n = format!("{vp}pos_embed.weight");
                let qkv_n = format!("{vp}blocks.0.attn.qkv.weight");
                if let Some(meta) = self.tensor_meta(&pos_n) {
                    vision_pos_embed_shape = Some(meta.shape.clone());
                    has_vision_encoder = self.has_tensor(&qkv_n) || !vision_blocks.is_empty();
                }
                vis_pos_name = Some(pos_n);
                vis_blk0_qkv = Some(qkv_n);
            }
        }

        // Build structured `RealLayerBindingSummary`.
        let mut summary = RealLayerBindingSummary::default();
        let mut extra_missing: Vec<String> = Vec::new();
        let mut check_tensor = |role: &str, name: &str, required: bool| {
            if let Some(meta) = self.tensor_meta(name) {
                summary.verified_key_tensors.push(TensorCheckRecord {
                    logical_role: role.to_string(),
                    name: name.to_string(),
                    present: true,
                    dtype: Some(meta.dtype),
                    shape: meta.shape.clone(),
                    byte_len: meta.byte_len(),
                });
            } else {
                summary.verified_key_tensors.push(TensorCheckRecord {
                    logical_role: role.to_string(),
                    name: name.to_string(),
                    present: false,
                    dtype: None,
                    shape: Vec::new(),
                    byte_len: 0,
                });
                if required {
                    summary.missing_expected_tensors.push(name.to_string());
                }
            }
        };

        let is_dspark = kind == CheckpointKind::DSparkDraft;
        let is_muse_glimmer = kind == CheckpointKind::MuseGlimmerNvfp4;
        check_tensor("embed_tokens", &embed_name, !is_dspark);
        check_tensor("lm_head", &lm_head_name, false);
        if !is_dspark && !is_muse_model {
            check_tensor("layer0.gdn.in_proj_qkv", &gdn_qkv_name, true);
            check_tensor("layer0.gdn.A_log", &gdn_alog_name, true);
            check_tensor("layer0.gdn.dt_bias", &gdn_dt_name, true);
            check_tensor(
                "layer0.gdn.conv1d",
                &format!("{lm_prefix}layers.0.linear_attn.conv1d.weight"),
                true,
            );
            check_tensor(
                "layer0.gdn.out_proj",
                &format!("{lm_prefix}layers.0.linear_attn.out_proj.weight"),
                true,
            );
        }

        let is_qwen4 = matches!(kind, CheckpointKind::Qwen4Nvfp4 | CheckpointKind::Qwen4Fp8);
        if is_qwen4 {
            check_tensor("layer0.hc.attn.hc_norm", &hc_norm_name, true);
            check_tensor("layer0.hc.attn.down", &hc_down_name, true);
            check_tensor("layer0.hc.attn.up", &hc_up_name, true);
            check_tensor("layer0.hc.attn.block_inject", &hc_inj_name, true);
            check_tensor("layer0.moe.gate", &moe_gate_name, true);
            check_tensor("layer0.moe.expert0.gate_proj", &moe_exp0_gate_name, true);
            check_tensor(
                "layer0.moe.expert0.up_proj",
                &format!("{lm_prefix}layers.0.mlp.experts.0.up_proj.weight"),
                true,
            );
            check_tensor(
                "layer0.moe.expert0.down_proj",
                &format!("{lm_prefix}layers.0.mlp.experts.0.down_proj.weight"),
                true,
            );
            if kind == CheckpointKind::Qwen4Nvfp4 {
                check_tensor(
                    "layer0.moe.expert0.gate_proj.weight_scale",
                    &format!("{lm_prefix}layers.0.mlp.experts.0.gate_proj.weight_scale"),
                    true,
                );
                check_tensor(
                    "layer0.moe.expert0.gate_proj.weight_scale_2",
                    &moe_exp0_gate_s2,
                    true,
                );
            } else if kind == CheckpointKind::Qwen4Fp8 {
                check_tensor(
                    "layer0.moe.expert0.gate_proj.weight_scale_inv",
                    &moe_exp0_gate_sinv,
                    true,
                );
            }
            if let Some(ple_idx) = ple_layer_index {
                check_tensor(
                    "ple.conv1d",
                    &format!("{lm_prefix}layers.{ple_idx}.ple.conv1d.weight"),
                    true,
                );
                check_tensor(
                    "ple.key_proj",
                    &format!("{lm_prefix}layers.{ple_idx}.ple.key_proj.weight"),
                    true,
                );
                check_tensor(
                    "ple.value_proj",
                    &format!("{lm_prefix}layers.{ple_idx}.ple.value_proj.weight"),
                    true,
                );
                if let Some(first_shard) = ple_shard_names.first() {
                    check_tensor("ple.ngram_embedding.shard_sample", first_shard, false);
                }
            }
            check_tensor("layer3.qsa.q_proj", &qsa_q_name, true);
            check_tensor(
                "layer3.qsa.k_proj",
                &format!("{lm_prefix}layers.3.self_attn.k_proj.weight"),
                true,
            );
            check_tensor(
                "layer3.qsa.v_proj",
                &format!("{lm_prefix}layers.3.self_attn.v_proj.weight"),
                true,
            );
            check_tensor(
                "layer3.qsa.o_proj",
                &format!("{lm_prefix}layers.3.self_attn.o_proj.weight"),
                true,
            );
            let idx_name = qsa_idx_name.as_deref().unwrap_or(&qsa_idx_cand_a);
            check_tensor("layer3.qsa.index_qk_proj", idx_name, true);
        } else if matches!(kind, CheckpointKind::Qwen38Fp8 | CheckpointKind::Qwen38Nvfp4) {
            check_tensor(
                "layer0.input_layernorm",
                &format!("{lm_prefix}layers.0.input_layernorm.weight"),
                false,
            );
            check_tensor("layer0.mlp.gate_proj", &mlp0_gate_w, false);
            check_tensor("layer3.attn.q_proj", &qsa_q_name, false);
            if kind == CheckpointKind::Qwen38Fp8 {
                check_tensor("layer0.gdn.in_proj_qkv.weight_scale_inv", &dense_sinv_name, false);
                check_tensor("layer0.mlp.gate_proj.weight_scale_inv", &mlp0_gate_sinv, false);
            } else {
                check_tensor("layer0.mlp.gate_proj.weight_scale", &mlp0_gate_s, false);
                check_tensor("layer0.mlp.gate_proj.weight_scale_2", &mlp0_gate_s2, false);
                check_tensor("lm_head.weight_scale_2", &lm_head_s2_name, false);
            }
        } else if is_muse_glimmer {
            check_tensor("layer0.self_attn.gate_proj", &muse_gate_proj_name, true);
            check_tensor("layer0.self_attn.q_proj", &l0_self_q_name, false);
            check_tensor("layer0.self_attn.k_proj", &l0_self_k_name, false);
            check_tensor(
                "layer0.self_attn.v_proj",
                &format!("{lm_prefix}layers.0.self_attn.v_proj.weight"),
                false,
            );
            check_tensor(
                "layer0.self_attn.o_proj",
                &format!("{lm_prefix}layers.0.self_attn.o_proj.weight"),
                false,
            );
            check_tensor("layer0.mlp.gate_proj", &mlp0_gate_w, false);
            check_tensor("layer0.mlp.gate_proj.weight_scale", &mlp0_gate_s, false);
            check_tensor("layer0.mlp.gate_proj.weight_scale_2", &mlp0_gate_s2, false);
        } else if is_muse_model {
            if is_muse_modelopt_nvfp4 {
                check_tensor("layer0.self_attn.gate_proj", &muse_gate_proj_name, true);
            } else {
                // Phase 2 placeholder: surface readable error when non-NVFP4 Muse-Glimmer is loaded.
                extra_missing.push(
                    "unsupported_muse_glimmer_quant: only ModelOpt MIXED_PRECISION NVFP4 checkpoints are supported in Phase 1 (FP8/INT4/BF16 deferred to Phase 2)"
                        .to_string(),
                );
            }
        } else if is_dspark {
            check_tensor("layer0.self_attn.q_proj", &l0_self_q_name, true);
            check_tensor("layer0.self_attn.k_proj", &l0_self_k_name, true);
            check_tensor(
                "layer0.self_attn.v_proj",
                &format!("{lm_prefix}layers.0.self_attn.v_proj.weight"),
                true,
            );
            check_tensor(
                "layer0.self_attn.o_proj",
                &format!("{lm_prefix}layers.0.self_attn.o_proj.weight"),
                true,
            );
            check_tensor("layer0.mlp.gate_proj", &mlp0_gate_w, true);
            check_tensor(
                "layer0.mlp.down_proj",
                &format!("{lm_prefix}layers.0.mlp.down_proj.weight"),
                true,
            );
        }

        if let Some(ref pos_n) = vis_pos_name {
            check_tensor("visual.pos_embed", pos_n, false);
        }
        if let Some(ref qkv_n) = vis_blk0_qkv {
            check_tensor("visual.blocks.0.attn.qkv", qkv_n, false);
        }
        summary.missing_expected_tensors.extend(extra_missing);

        DetectedCheckpoint {
            kind,
            lm_prefix,
            visual_prefix,
            has_mtp,
            mtp_prefix,
            tensor_count: self.tensor_count(),
            shard_count: self.shard_count(),
            num_layers: all_layers.len(),
            num_gdn_layers: gdn_layers.len(),
            num_attn_layers: attn_layers.len(),
            num_experts: expert_ids.len(),
            ple_layer_index,
            ple_shard_count: ple_shard_names.len(),
            ple_engram_total_bytes,
            has_embed_tokens,
            has_lm_head,
            has_gdn_layer0,
            has_ple_layer,
            has_qsa_layer3,
            has_hc_gated_residual,
            has_moe_experts,
            moe_weight_dtype,
            dense_weight_dtype,
            has_vision_encoder,
            vision_block_count: vision_blocks.len(),
            vision_pos_embed_shape,
            layer_binding_summary: summary,
        }
    }
}

const AUDIO_TOWER_TENSOR_PREFIXES: &[&str] = &[
    "model.audio.",
    "audio_tower.",
    "model.audio_tower.",
    "thinker.audio_tower.",
    "audio_encoder.",
];

fn is_audio_tower_tensor_key(name: &str) -> bool {
    AUDIO_TOWER_TENSOR_PREFIXES
        .iter()
        .any(|prefix| name.starts_with(prefix))
}

pub(super) fn config_json_has_audio_tower(val: &serde_json::Value) -> bool {
    let check_obj = |obj: &serde_json::Map<String, serde_json::Value>| -> bool {
        if obj
            .get("audio_config")
            .and_then(serde_json::Value::as_object)
            .is_some()
        {
            return true;
        }
        if obj
            .get("audio_token_id")
            .is_some_and(serde_json::Value::is_number)
        {
            return true;
        }
        false
    };
    let Some(root) = val.as_object() else {
        return false;
    };
    if check_obj(root) {
        return true;
    }
    if let Some(thinker) = root
        .get("thinker_config")
        .and_then(serde_json::Value::as_object)
    {
        if check_obj(thinker) {
            return true;
        }
    }
    false
}

fn safetensors_header_has_audio_key(path: &Path) -> bool {
    use std::io::Read as _;
    let Ok(mut file) = std::fs::File::open(path) else {
        return false;
    };
    let mut len_buf = [0u8; 8];
    if file.read_exact(&mut len_buf).is_err() {
        return false;
    }
    let header_len_u64 = u64::from_le_bytes(len_buf);
    let Ok(header_len) = usize::try_from(header_len_u64) else {
        return false;
    };
    if header_len == 0 || header_len > 256 * 1024 * 1024 {
        return false;
    }
    let mut hdr = vec![0u8; header_len];
    if file.read_exact(&mut hdr).is_err() {
        return false;
    }
    let Ok(val) = serde_json::from_slice::<serde_json::Value>(&hdr) else {
        return false;
    };
    val.as_object().is_some_and(|obj| {
        obj.keys()
            .any(|k| k != "__metadata__" && is_audio_tower_tensor_key(k))
    })
}

/// Probe whether a checkpoint directory (or single `.safetensors` file) carries an audio tower.
///
/// Returns `true` ONLY if:
/// (a) `config.json` contains a non-null JSON object `audio_config` or numeric `audio_token_id`, OR
/// (b) `model.safetensors.index.json` (or single `model.safetensors` header) contains any tensor
///     key starting with `model.audio.`, `audio_tower.`, `model.audio_tower.`,
///     `thinker.audio_tower.`, or `audio_encoder.`.
pub fn probe_audio_tower_presence(model_dir: &Path) -> bool {
    if !model_dir.exists() {
        return false;
    }
    if model_dir.is_file() {
        return safetensors_header_has_audio_key(model_dir);
    }

    let config_path = model_dir.join("config.json");
    if config_path.is_file() {
        if let Ok(raw) = std::fs::read_to_string(&config_path) {
            if let Ok(val) = serde_json::from_str::<serde_json::Value>(&raw) {
                if config_json_has_audio_tower(&val) {
                    return true;
                }
            }
        }
    }

    let index_path = model_dir.join("model.safetensors.index.json");
    if index_path.is_file() {
        if let Ok(raw) = std::fs::read_to_string(&index_path) {
            if let Ok(val) = serde_json::from_str::<serde_json::Value>(&raw) {
                if val
                    .get("weight_map")
                    .and_then(serde_json::Value::as_object)
                    .is_some_and(|wmap| wmap.keys().any(|k| is_audio_tower_tensor_key(k)))
                {
                    return true;
                }
            }
        }
    }

    let single_path = model_dir.join("model.safetensors");
    if single_path.is_file() && safetensors_header_has_audio_key(&single_path) {
        return true;
    }

    false
}

fn json_contains_nvfp4(val: &serde_json::Value) -> bool {
    match val {
        serde_json::Value::String(s) => {
            let up = s.to_ascii_uppercase();
            up.contains("NVFP4") || up.contains("W4A16_NVFP4")
        }
        serde_json::Value::Array(arr) => arr.iter().any(json_contains_nvfp4),
        serde_json::Value::Object(map) => map.values().any(json_contains_nvfp4),
        _ => false,
    }
}

pub(super) fn parse_muse_config_flags(cfg_text: Option<&str>, hf_quant_text: Option<&str>) -> (bool, bool) {
    let Some(raw) = cfg_text else {
        return (false, false);
    };
    let Ok(val) = serde_json::from_str::<serde_json::Value>(raw) else {
        return (false, false);
    };
    let top_model_type = val.get("model_type").and_then(|v| v.as_str()).unwrap_or("");
    let text_model_type = val
        .get("text_config")
        .and_then(|tc| tc.get("model_type"))
        .and_then(|v| v.as_str())
        .unwrap_or("");
    let is_muse_arch = val
        .get("architectures")
        .and_then(|v| v.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|x| x.as_str())
                .any(|s| s.contains("MuseGlimmerForConditionalGeneration") || s.contains("MuseGlimmer"))
        })
        .unwrap_or(false);
    let is_muse_model = top_model_type == "muse_glimmer"
        || top_model_type == "muse_glimmer_text"
        || text_model_type == "muse_glimmer"
        || text_model_type == "muse_glimmer_text"
        || is_muse_arch;
    if !is_muse_model {
        return (false, false);
    }

    let hf_q_val = hf_quant_text.and_then(|s| serde_json::from_str::<serde_json::Value>(s).ok());
    let qc = val
        .get("quantization_config")
        .or_else(|| val.get("text_config").and_then(|tc| tc.get("quantization_config")))
        .or(hf_q_val.as_ref());
    let Some(qc) = qc else {
        return (true, false);
    };
    let quant_method_ok = qc
        .get("quant_method")
        .and_then(|v| v.as_str())
        .map(|s| s.eq_ignore_ascii_case("modelopt"))
        .unwrap_or(false);
    let has_nvfp4 = qc
        .get("quantized_layers")
        .map(json_contains_nvfp4)
        .unwrap_or(false)
        || qc.get("quant_algo").map(json_contains_nvfp4).unwrap_or(false);
    (true, quant_method_ok && has_nvfp4)
}

