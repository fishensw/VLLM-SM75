//! `Qwen38DSparkGpuDrafter` and YaRN RoPE / Markov head support.

use super::*;

pub(super) const DSPARK_PAGE_SIZE: usize = 16;
pub(super) const DSPARK_DEFAULT_PAGES_PER_SEQ: usize = 128; // 128 * 16 = 2048 KV slots/seq (last page reserved for draft block)
pub(super) const DSPARK_MAX_KV_BYTES_PER_RANK: usize = 128 * 1024 * 1024;
/// Maximum context tokens processed per chunk inside `Qwen38DSparkGpuDrafter::on_prefill_context`
/// so peak StaticArena scratch stays `< 20 MiB` even at 128K–262K prompt lengths.
pub const DSPARK_CTX_CHUNK: usize = 512;

/// Parsed YaRN RoPE scaling parameters (`rope_parameters` / `rope_scaling`) for `DSpark-7`.
#[derive(Debug, Clone)]
pub struct DSparkYarnRopeConfig {
    pub enabled: bool,
    pub factor: f64,
    pub original_max_position_embeddings: usize,
    pub beta_fast: f64,
    pub beta_slow: f64,
    pub truncate: bool,
    pub attention_factor: Option<f64>,
    pub mscale: Option<f64>,
    pub mscale_all_dim: Option<f64>,
}

impl Default for DSparkYarnRopeConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            factor: 1.0,
            original_max_position_embeddings: 8192,
            beta_fast: 32.0,
            beta_slow: 1.0,
            truncate: true,
            attention_factor: None,
            mscale: None,
            mscale_all_dim: None,
        }
    }
}

/// Precomputed HF-exact YaRN `inv_freq` + `attention_factor` (`mscale`) table for `DSpark-7`.
#[derive(Debug, Clone)]
pub(crate) struct DSparkYarnRopeTable {
    pub enabled: bool,
    pub head_dim: usize,
    pub attention_factor: f64,
    pub inv_freq: Vec<f64>,
}

impl DSparkYarnRopeTable {
    #[inline]
    fn yarn_get_mscale(scale: f64, mscale: f64) -> f64 {
        if scale <= 1.0 {
            1.0
        } else {
            0.1 * mscale * scale.ln() + 1.0
        }
    }

    /// Exact HuggingFace `Qwen3RotaryEmbedding` (`_compute_yarn_parameters`) computation.
    pub fn from_config(head_dim: usize, rope_theta: f64, cfg: &DSparkYarnRopeConfig) -> Self {
        let half = head_dim / 2;
        let base = rope_theta.max(1.0);
        if !cfg.enabled || half == 0 {
            let inv_freq = (0..half)
                .map(|j| 1.0 / base.powf((2 * j) as f64 / (head_dim.max(2) as f64)))
                .collect();
            return Self {
                enabled: false,
                head_dim,
                attention_factor: 1.0,
                inv_freq,
            };
        }

        let factor = cfg.factor.max(1.0);
        let orig_max_pos = cfg.original_max_position_embeddings.max(1) as f64;
        let dim_f = head_dim as f64;
        let attention_factor = if let Some(af) = cfg.attention_factor.filter(|&v| v > 0.0) {
            af
        } else if let (Some(m), Some(mad)) = (
            cfg.mscale.filter(|&v| v > 0.0),
            cfg.mscale_all_dim.filter(|&v| v > 0.0),
        ) {
            Self::yarn_get_mscale(factor, m) / Self::yarn_get_mscale(factor, mad)
        } else {
            Self::yarn_get_mscale(factor, 1.0)
        };

        let find_correction_dim = |num_rot: f64| -> f64 {
            (dim_f * (orig_max_pos / (num_rot * 2.0 * std::f64::consts::PI)).ln())
                / (2.0 * base.ln())
        };
        let mut low = find_correction_dim(cfg.beta_fast);
        let mut high = find_correction_dim(cfg.beta_slow);
        if cfg.truncate {
            low = low.floor();
            high = high.ceil();
        }
        low = low.max(0.0);
        high = high.min((dim_f - 1.0).max(0.0));
        if (high - low).abs() < 1e-12 {
            high = low + 0.001;
        }

        let mut inv_freq = Vec::with_capacity(half);
        for j in 0..half {
            let pos_freq = base.powf((2 * j) as f64 / dim_f);
            let inv_extrap = 1.0 / pos_freq;
            let inv_interp = 1.0 / (factor * pos_freq);
            let ramp = (((j as f64) - low) / (high - low)).clamp(0.0, 1.0);
            let extrap_factor = 1.0 - ramp;
            inv_freq.push(inv_interp * (1.0 - extrap_factor) + inv_extrap * extrap_factor);
        }

        Self {
            enabled: true,
            head_dim,
            attention_factor,
            inv_freq,
        }
    }

    /// Build interleaved `[positions.len(), head_dim]` `(mscale*cos, mscale*sin)` FP32 table
    /// matching `sm75_interleaved_mrope_3d_fp16`'s `cos_sin_cache` layout.
    pub fn build_cos_sin_for_positions(&self, positions: &[i32]) -> Vec<f32> {
        let half = self.inv_freq.len();
        let mut out = Vec::with_capacity(positions.len() * self.head_dim);
        let scale = self.attention_factor;
        for &pos in positions {
            let p = pos as f64;
            for &inv in &self.inv_freq[..half] {
                let (s, c) = (p * inv).sin_cos();
                out.push((c * scale) as f32);
                out.push((s * scale) as f32);
            }
        }
        out
    }
}

/// Compute `(skip_head, keep_tail, new_kv_len)` for ingesting `cnt` context tokens into a DSpark
/// KV ring of capacity `ctx_window_tokens`.
#[inline]
pub(crate) fn compute_dspark_ring_ingest_slice(
    cur_kv_len: usize,
    cnt: usize,
    ctx_window_tokens: usize,
) -> (usize, usize, usize) {
    let win = ctx_window_tokens.max(1);
    let skip = cnt.saturating_sub(win);
    let keep = cnt - skip;
    let new_len = cur_kv_len.saturating_add(cnt).min(win);
    (skip, keep, new_len)
}

/// Build the official `DSpark-7` semi-AR input block `[anchor, mask_token_id * (blk - 1)]`
/// and positions `[base_pos, ..., base_pos + blk - 1]` (all `blk` output rows `0..blk` predict
/// draft tokens `0..blk`).
#[inline]
pub(crate) fn build_dspark_draft_block_inputs(
    anchor_token: u32,
    mask_token_id: u32,
    base_pos: u32,
    block_size: usize,
) -> (Vec<i32>, Vec<i32>) {
    let blk = block_size.max(1);
    let mut toks = Vec::with_capacity(blk);
    let mut pos = Vec::with_capacity(blk);
    for j in 0..blk {
        toks.push(if j == 0 {
            anchor_token as i32
        } else {
            mask_token_id as i32
        });
        pos.push((base_pos + j as u32) as i32);
    }
    (toks, pos)
}

/// Pure CPU reference implementation of `dspark.py` `VanillaMarkov` sequential logit refinement:
/// `logits[j] = base_logits[j] + w2 @ w1[prev_tok]` for `j = 0..k_draft`, where
/// `prev_tok = anchor_token` for `j == 0` and `prev_tok = drafted[j - 1]` for `j > 0`.
#[allow(dead_code)]
pub(crate) fn apply_vanilla_markov_sequence_f32(
    base_logits: &[f32],
    w1: &[f32],
    w2: &[f32],
    vocab_size: usize,
    rank: usize,
    k_draft: usize,
    anchor_token: u32,
) -> Vec<u32> {
    let mut drafted = Vec::with_capacity(k_draft);
    let mut prev_tok = anchor_token as usize;
    for j in 0..k_draft {
        let row_base = j * vocab_size;
        let mut best_id = 0usize;
        let mut best_val = f32::NEG_INFINITY;
        let w1_row = if prev_tok < vocab_size {
            Some(&w1[prev_tok * rank..(prev_tok + 1) * rank])
        } else {
            None
        };
        for v in 0..vocab_size {
            let mut logit = base_logits[row_base + v];
            if let Some(emb) = w1_row {
                let w2_row = &w2[v * rank..(v + 1) * rank];
                let mut dot = 0.0f32;
                for r in 0..rank {
                    dot += emb[r] * w2_row[r];
                }
                logit += dot;
            }
            if logit > best_val {
                best_val = logit;
                best_id = v;
            }
        }
        drafted.push(best_id as u32);
        prev_tok = best_id;
    }
    drafted
}

/// Parsed architecture & runtime configuration for `RadixArk/Qwen3.8-27B-DSpark`.
#[derive(Debug, Clone)]
pub struct Qwen38DSparkConfig {
    pub num_layers: usize,
    pub hidden_size: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub intermediate_size: usize,
    pub block_size: usize,
    pub num_spec_tokens: usize,
    pub mask_token_id: u32,
    pub rope_theta: f32,
    pub yarn_rope: DSparkYarnRopeConfig,
    pub rms_norm_eps: f32,
    pub add_unit_offset: bool,
    pub target_layer_ids: Vec<u32>,
    pub confidence_head_alpha: f32,
    pub confidence_threshold: f32,
    pub markov_rank: u32,
}

impl Default for Qwen38DSparkConfig {
    fn default() -> Self {
        Self {
            num_layers: 5,
            hidden_size: 5120,
            num_attention_heads: 32,
            num_key_value_heads: 8,
            head_dim: 128,
            intermediate_size: 17_408,
            block_size: 7,
            num_spec_tokens: 7,
            mask_token_id: DFLASH2_QWEN38_MASK_TOKEN_ID,
            rope_theta: 10_000_000.0,
            yarn_rope: DSparkYarnRopeConfig::default(),
            rms_norm_eps: 1e-6,
            add_unit_offset: false,
            target_layer_ids: DSPARK_TARGET_LAYERS.to_vec(),
            confidence_head_alpha: DSPARK_DEFAULT_CONFIDENCE_ALPHA,
            confidence_threshold: 0.0,
            markov_rank: DSPARK_DEFAULT_MARKOV_RANK,
        }
    }
}

impl Qwen38DSparkConfig {
    fn from_dir(
        dir: &Path,
        num_spec_tokens: u32,
        block_size: u32,
        confidence_alpha: f32,
        markov_rank: u32,
    ) -> Self {
        let mut cfg = Self::default();
        let cfg_path = dir.join("config.json");
        if let Ok(text) = std::fs::read_to_string(&cfg_path) {
            if let Ok(val) = serde_json::from_str::<serde_json::Value>(&text) {
                if let Some(v) = val.get("num_hidden_layers").and_then(|x| x.as_u64()) {
                    cfg.num_layers = (v as usize).max(1);
                }
                if let Some(v) = val.get("hidden_size").and_then(|x| x.as_u64()) {
                    cfg.hidden_size = v as usize;
                }
                if let Some(v) = val.get("num_attention_heads").and_then(|x| x.as_u64()) {
                    cfg.num_attention_heads = v as usize;
                }
                if let Some(v) = val.get("num_key_value_heads").and_then(|x| x.as_u64()) {
                    cfg.num_key_value_heads = v as usize;
                }
                if let Some(v) = val.get("head_dim").and_then(|x| x.as_u64()) {
                    cfg.head_dim = v as usize;
                } else if cfg.num_attention_heads > 0 {
                    cfg.head_dim = cfg.hidden_size / cfg.num_attention_heads;
                }
                if let Some(v) = val.get("intermediate_size").and_then(|x| x.as_u64()) {
                    cfg.intermediate_size = v as usize;
                }
                if let Some(v) = val.get("rms_norm_eps").and_then(|x| x.as_f64()) {
                    cfg.rms_norm_eps = v as f32;
                }
                let rope_obj = val
                    .get("rope_parameters")
                    .filter(|x| x.is_object())
                    .or_else(|| val.get("rope_scaling").filter(|x| x.is_object()));
                if let Some(v) = val
                    .get("rope_theta")
                    .and_then(|x| x.as_f64())
                    .or_else(|| rope_obj.and_then(|r| r.get("rope_theta").and_then(|x| x.as_f64())))
                {
                    cfg.rope_theta = v as f32;
                }
                if let Some(r) = rope_obj {
                    let rtype = r
                        .get("rope_type")
                        .or_else(|| r.get("type"))
                        .and_then(|x| x.as_str())
                        .unwrap_or("")
                        .to_ascii_lowercase();
                    if rtype == "yarn" {
                        cfg.yarn_rope.enabled = true;
                        if let Some(v) = r.get("factor").and_then(|x| x.as_f64()) {
                            cfg.yarn_rope.factor = v;
                        }
                        if let Some(v) = r
                            .get("original_max_position_embeddings")
                            .and_then(|x| x.as_u64())
                            .or_else(|| val.get("max_position_embeddings").and_then(|x| x.as_u64()))
                        {
                            cfg.yarn_rope.original_max_position_embeddings = v as usize;
                        }
                        if let Some(v) = r.get("beta_fast").and_then(|x| x.as_f64()) {
                            cfg.yarn_rope.beta_fast = v;
                        }
                        if let Some(v) = r.get("beta_slow").and_then(|x| x.as_f64()) {
                            cfg.yarn_rope.beta_slow = v;
                        }
                        if let Some(v) = r.get("truncate").and_then(|x| x.as_bool()) {
                            cfg.yarn_rope.truncate = v;
                        }
                        cfg.yarn_rope.attention_factor =
                            r.get("attention_factor").and_then(|x| x.as_f64());
                        cfg.yarn_rope.mscale = r.get("mscale").and_then(|x| x.as_f64());
                        cfg.yarn_rope.mscale_all_dim =
                            r.get("mscale_all_dim").and_then(|x| x.as_f64());
                    }
                }
                // Official `RadixArk/Qwen3.8-27B-DSpark` uses 1-centered Qwen3 RMSNorm (`false`).
                if let Some(v) = val.get("add_unit_offset").and_then(|x| x.as_bool()) {
                    cfg.add_unit_offset = v;
                }
                let sub = val
                    .get("dspark_config")
                    .or_else(|| val.get("dflash_config"))
                    .unwrap_or(&val);
                if let Some(v) = sub
                    .get("block_size")
                    .or_else(|| val.get("block_size"))
                    .and_then(|x| x.as_u64())
                {
                    cfg.block_size = (v as usize).max(1);
                }
                if let Some(v) = sub
                    .get("mask_token_id")
                    .or_else(|| val.get("mask_token_id"))
                    .and_then(|x| x.as_u64())
                {
                    cfg.mask_token_id = v as u32;
                }
                if let Some(v) = sub
                    .get("confidence_head_alpha")
                    .or_else(|| val.get("confidence_head_alpha"))
                    .and_then(|x| x.as_f64())
                {
                    cfg.confidence_head_alpha = v as f32;
                }
                if let Some(v) = sub
                    .get("markov_rank")
                    .or_else(|| val.get("markov_rank"))
                    .and_then(|x| x.as_u64())
                {
                    cfg.markov_rank = (v as u32).max(1);
                }
                if let Some(arr) = sub
                    .get("target_layer_ids")
                    .or_else(|| val.get("target_layer_ids"))
                    .and_then(|x| x.as_array())
                {
                    let parsed: Vec<u32> = arr
                        .iter()
                        .filter_map(|x| x.as_u64().map(|n| n as u32))
                        .collect();
                    if !parsed.is_empty() {
                        cfg.target_layer_ids = parsed;
                    }
                }
            }
        }
        if num_spec_tokens > 0 {
            cfg.num_spec_tokens = num_spec_tokens as usize;
        }
        if block_size > 0 {
            cfg.block_size = (block_size as usize).max(cfg.num_spec_tokens);
        }
        if confidence_alpha > 0.0 {
            cfg.confidence_head_alpha = confidence_alpha;
        }
        if markov_rank > 0 {
            cfg.markov_rank = markov_rank;
        }
        cfg
    }
}

/// Optional `VanillaMarkov` low-rank transition head (`dspark.py:182-217`):
/// `w1_host` stays in Host RAM (0 MiB VRAM), while `w2_gpu` is vocab-sharded across TP ranks.
pub(super) struct DSparkMarkovHead {
    pub(super) w1_host: Vec<u16>,    // [vocab_size, rank_dim] FP16 in Host RAM
    pub(super) w2_gpu: DeviceBuffer, // [vocab_local, rank_dim] FP16 vocab-sharded on GPU
    pub(super) vocab_size: usize,
    pub(super) vocab_local: usize,
    pub(super) rank_dim: usize,
}

pub(super) struct DSparkLayerWeights {
    pub(super) input_layernorm: DeviceBuffer,
    pub(super) q_proj: DenseLinearWeight,
    pub(super) k_proj: DenseLinearWeight,
    pub(super) v_proj: DenseLinearWeight,
    pub(super) q_norm: Option<DeviceBuffer>,
    pub(super) k_norm: Option<DeviceBuffer>,
    pub(super) o_proj: DenseLinearWeight,
    pub(super) post_attention_layernorm: DeviceBuffer,
    pub(super) gate_up_proj: DenseLinearWeight,
    pub(super) down_proj: DenseLinearWeight,
}

impl DSparkLayerWeights {
    fn vram_bytes(&self) -> u64 {
        (self.input_layernorm.len()
            + self.q_proj.vram_bytes()
            + self.k_proj.vram_bytes()
            + self.v_proj.vram_bytes()
            + self.q_norm.as_ref().map_or(0, DeviceBuffer::len)
            + self.k_norm.as_ref().map_or(0, DeviceBuffer::len)
            + self.o_proj.vram_bytes()
            + self.post_attention_layernorm.len()
            + self.gate_up_proj.vram_bytes()
            + self.down_proj.vram_bytes()) as u64
    }
}

/// Real GPU `RadixArk/Qwen3.8-27B-DSpark` 5-layer Qwen3 Full-Attention semi-autoregressive
/// 7-token probabilistic speculative drafter sharing the target model's `embed_tokens` and `lm_head`.
pub struct Qwen38DSparkGpuDrafter {
    pub(super) cfg: Qwen38DSparkConfig,
    pub(super) q_heads_local: usize,
    pub(super) kv_heads_local: usize,
    pub(super) inter_local: usize,
    pub(super) fc_in_dim: usize,
    pub(super) max_seq_slots: usize,
    pub(super) pages_per_seq: usize,
    pub(super) ctx_window_tokens: usize,
    pub(super) window_tokens: usize,
    pub(super) num_sms: u32,
    pub(super) decode_w8a8: bool,
    pub(super) yarn_table: DSparkYarnRopeTable,
    // GPU weights
    pub(super) fc: Option<DenseLinearWeight>,
    pub(super) hidden_norm: Option<DeviceBuffer>,
    pub(super) layers: Vec<DSparkLayerWeights>,
    pub(super) final_norm: DeviceBuffer,
    pub(super) confidence_head_w: Option<DeviceBuffer>, // FP16 [1, H]
    pub(super) markov_head: Option<DSparkMarkovHead>,
    pub(super) humming_locks: DeviceBuffer,
    // Compact 5-layer paged FP16 KV cache: per layer `[max_seq_slots * pages_per_seq, 16, kv_h, hd]`
    pub(super) k_caches: Vec<DeviceBuffer>,
    pub(super) v_caches: Vec<DeviceBuffer>,
    /// Number of valid committed context KV tokens stored per sequence slot (`0..=window_tokens`).
    pub(super) seq_kv_lens: Vec<usize>,
    /// Shared target `lm_head` reference (FP16 / INT8 W8A16 / NVFP4).
    pub(super) shared_lm_head: SharedTargetLmHead,
    pub(super) quant_summary: Int8QuantSummary,
    pub(super) weights_vram_bytes: u64,
}

impl std::fmt::Debug for Qwen38DSparkGpuDrafter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Qwen38DSparkGpuDrafter")
            .field("num_layers", &self.cfg.num_layers)
            .field("hidden_size", &self.cfg.hidden_size)
            .field("q_heads_local", &self.q_heads_local)
            .field("kv_heads_local", &self.kv_heads_local)
            .field("head_dim", &self.cfg.head_dim)
            .field("inter_local", &self.inter_local)
            .field("num_spec_tokens", &self.cfg.num_spec_tokens)
            .field("block_size", &self.cfg.block_size)
            .field("window_tokens", &self.window_tokens)
            .field("weights_vram_mib", &(self.weights_vram_bytes / (1024 * 1024)))
            .finish()
    }
}

impl Qwen38DSparkGpuDrafter {
    /// Load `RadixArk/Qwen3.8-27B-DSpark` with default FP16/INT8 settings.
    #[allow(clippy::too_many_arguments)]
    pub fn load(
        draft_model_path: &str,
        num_spec_tokens: u32,
        block_size: u32,
        confidence_alpha: f32,
        markov_rank: u32,
        rank: u32,
        world_size: u32,
        device_id: i32,
        runtime: &Arc<CudaRuntime>,
        max_num_seqs: usize,
    ) -> Result<Self> {
        Self::load_with_quant(
            draft_model_path,
            num_spec_tokens,
            block_size,
            confidence_alpha,
            markov_rank,
            rank,
            world_size,
            device_id,
            runtime,
            max_num_seqs,
            DenseQuantMode::Int8Group128,
            DEFAULT_INT8_SQNR_MIN_DB,
            true,
            56,
        )
    }

    /// Load `RadixArk/Qwen3.8-27B-DSpark` real safetensors weights with explicit INT8/FP16 control.
    #[allow(clippy::too_many_arguments)]
    pub fn load_with_quant(
        draft_model_path: &str,
        num_spec_tokens: u32,
        block_size: u32,
        confidence_alpha: f32,
        markov_rank: u32,
        rank: u32,
        world_size: u32,
        device_id: i32,
        runtime: &Arc<CudaRuntime>,
        max_num_seqs: usize,
        dense_quant: DenseQuantMode,
        int8_sqnr_min_db: f32,
        has_humming_int8: bool,
        num_sms: u32,
    ) -> Result<Self> {
        runtime.set_device(device_id)?;
        let dir = Path::new(draft_model_path);
        let cfg = Qwen38DSparkConfig::from_dir(
            dir,
            num_spec_tokens,
            block_size,
            confidence_alpha,
            markov_rank,
        );
        let inspector = RealCheckpointInspector::open(draft_model_path)?;

        let tp = (world_size as usize).max(1);
        let r = rank as usize;
        if r >= tp {
            return Err(Sm75Error::InvalidConfig(format!(
                "Qwen38DSparkGpuDrafter rank={r} >= tp={tp}"
            )));
        }
        if cfg.num_attention_heads % tp != 0 || cfg.intermediate_size % tp != 0 {
            return Err(Sm75Error::InvalidConfig(format!(
                "Qwen38DSparkGpuDrafter Q={} / inter={} not divisible by tp={tp}",
                cfg.num_attention_heads, cfg.intermediate_size
            )));
        }

        let q_heads_local = cfg.num_attention_heads / tp;
        let kv_heads_local = (cfg.num_key_value_heads / tp).max(1);
        let kv_rank = if tp > cfg.num_key_value_heads {
            (r * cfg.num_key_value_heads) / tp
        } else {
            r
        };
        let inter_local = cfg.intermediate_size / tp;
        let h = cfg.hidden_size;
        let hd = cfg.head_dim;

        let mut quant_summary = Int8QuantSummary::default();

        // Optional target-feature `fc.weight` (`[H, 5*H]`) & `hidden_norm.weight` (`[H]`).
        let fc_name = inspector.resolve_first_present(&[
            "fc.weight",
            "model.fc.weight",
            "draft_model.fc.weight",
        ]);
        let (fc, fc_in_dim) = if let Some(ref name) = fc_name {
            let meta = inspector
                .tensor_meta(name)
                .ok_or_else(|| Sm75Error::Loader(format!("missing meta for '{name}'")))?;
            let (rows, cols) = (meta.shape[0], meta.shape[1]);
            let (host, n, k) = decode_rows_host(&inspector, name, &[(0, rows)])?;
            let w = quantize_and_upload_dense_weight(
                runtime,
                name,
                host,
                n,
                k,
                dense_quant,
                int8_sqnr_min_db,
                has_humming_int8,
                rank,
                &mut quant_summary,
            )?;
            (Some(w), cols)
        } else {
            (None, h)
        };

        let hidden_norm = inspector
            .resolve_first_present(&[
                "hidden_norm.weight",
                "model.hidden_norm.weight",
                "draft_model.hidden_norm.weight",
            ])
            .map(|n| load_full_f16(&inspector, runtime, &n).map(|(b, _)| b))
            .transpose()?;

        let confidence_head_w = inspector
            .resolve_first_present(&[
                "confidence_head.weight",
                "model.confidence_head.weight",
                "confidence_proj.weight",
            ])
            .map(|n| load_full_f16(&inspector, runtime, &n).map(|(b, _)| b))
            .transpose()?;

        // Optional `VanillaMarkov` head (`dspark.py:182-217`): keep `w1` on Host RAM (0 MiB VRAM)
        // and shard `w2` along vocab across TP ranks (`~30.3 MiB/rank` on TP4).
        let markov_w1_name = inspector.resolve_first_present(&[
            "markov_head.markov_w1.weight",
            "model.markov_head.markov_w1.weight",
            "draft_model.markov_head.markov_w1.weight",
        ]);
        let markov_w2_name = inspector.resolve_first_present(&[
            "markov_head.markov_w2.weight",
            "model.markov_head.markov_w2.weight",
            "draft_model.markov_head.markov_w2.weight",
        ]);
        let markov_head = match (markov_w1_name, markov_w2_name) {
            (Some(w1_name), Some(w2_name)) => {
                let w1_meta = inspector
                    .tensor_meta(&w1_name)
                    .ok_or_else(|| Sm75Error::Loader(format!("missing meta for '{w1_name}'")))?;
                let w2_meta = inspector
                    .tensor_meta(&w2_name)
                    .ok_or_else(|| Sm75Error::Loader(format!("missing meta for '{w2_name}'")))?;
                if w1_meta.shape.len() == 2 && w1_meta.shape == w2_meta.shape {
                    let mk_vocab = w1_meta.shape[0];
                    let mk_rank = w1_meta.shape[1];
                    let v_off = (mk_vocab * r) / tp;
                    let v_end = (mk_vocab * (r + 1)) / tp;
                    let v_local = v_end.saturating_sub(v_off);
                    let (w1_host, _, _) =
                        decode_rows_f16(&inspector, &w1_name, &[(0, mk_vocab)])?;
                    let (w2_f16, _, _) =
                        decode_rows_f16(&inspector, &w2_name, &[(v_off, v_end)])?;
                    let w2_gpu = upload_f16(runtime, &w2_f16)?;
                    Some(DSparkMarkovHead {
                        w1_host,
                        w2_gpu,
                        vocab_size: mk_vocab,
                        vocab_local: v_local,
                        rank_dim: mk_rank,
                    })
                } else {
                    tracing::warn!(
                        rank,
                        w1_shape = ?w1_meta.shape,
                        w2_shape = ?w2_meta.shape,
                        "skipping DSpark markov_head with mismatched shapes"
                    );
                    None
                }
            }
            _ => None,
        };

        let layer_prefix = if inspector.has_tensor("model.layers.0.input_layernorm.weight") {
            "model.layers."
        } else if inspector.has_tensor("layers.0.input_layernorm.weight") {
            "layers."
        } else if inspector.has_tensor("draft_model.layers.0.input_layernorm.weight") {
            "draft_model.layers."
        } else {
            "model.layers."
        };

        let mut layers = Vec::with_capacity(cfg.num_layers);
        for l in 0..cfg.num_layers {
            let lp = format!("{layer_prefix}{l}.");
            let (input_layernorm, _) =
                load_full_f16(&inspector, runtime, &format!("{lp}input_layernorm.weight"))?;
            let (post_attention_layernorm, _) = load_full_f16(
                &inspector,
                runtime,
                &format!("{lp}post_attention_layernorm.weight"),
            )?;

            let q_rows = q_heads_local * hd;
            let kv_rows = kv_heads_local * hd;
            let q_name = format!("{lp}self_attn.q_proj.weight");
            let k_name = format!("{lp}self_attn.k_proj.weight");
            let v_name = format!("{lp}self_attn.v_proj.weight");
            let o_name = format!("{lp}self_attn.o_proj.weight");

            let (q_host, q_n, q_k) =
                decode_rows_host(&inspector, &q_name, &[(r * q_rows, (r + 1) * q_rows)])?;
            let (k_host, k_n, k_k) = decode_rows_host(
                &inspector,
                &k_name,
                &[(kv_rank * kv_rows, (kv_rank + 1) * kv_rows)],
            )?;
            let (v_host, v_n, v_k) = decode_rows_host(
                &inspector,
                &v_name,
                &[(kv_rank * kv_rows, (kv_rank + 1) * kv_rows)],
            )?;
            let (o_host, o_n, o_k) =
                decode_cols_host(&inspector, &o_name, r * q_rows, (r + 1) * q_rows)?;

            let q_proj = quantize_and_upload_dense_weight(
                runtime,
                &q_name,
                q_host,
                q_n,
                q_k,
                dense_quant,
                int8_sqnr_min_db,
                has_humming_int8,
                rank,
                &mut quant_summary,
            )?;
            let k_proj = quantize_and_upload_dense_weight(
                runtime,
                &k_name,
                k_host,
                k_n,
                k_k,
                dense_quant,
                int8_sqnr_min_db,
                has_humming_int8,
                rank,
                &mut quant_summary,
            )?;
            let v_proj = quantize_and_upload_dense_weight(
                runtime,
                &v_name,
                v_host,
                v_n,
                v_k,
                dense_quant,
                int8_sqnr_min_db,
                has_humming_int8,
                rank,
                &mut quant_summary,
            )?;
            let o_proj = quantize_and_upload_dense_weight(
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
            )?;

            let q_norm = inspector
                .resolve_first_present(&[&format!("{lp}self_attn.q_norm.weight")])
                .map(|n| load_full_f16(&inspector, runtime, &n).map(|(b, _)| b))
                .transpose()?;
            let k_norm = inspector
                .resolve_first_present(&[&format!("{lp}self_attn.k_norm.weight")])
                .map(|n| load_full_f16(&inspector, runtime, &n).map(|(b, _)| b))
                .transpose()?;

            let g_name = format!("{lp}mlp.gate_proj.weight");
            let u_name = format!("{lp}mlp.up_proj.weight");
            let d_name = format!("{lp}mlp.down_proj.weight");
            let (g_host, _, g_k) = decode_rows_host(
                &inspector,
                &g_name,
                &[(r * inter_local, (r + 1) * inter_local)],
            )?;
            let (u_host, _, _) = decode_rows_host(
                &inspector,
                &u_name,
                &[(r * inter_local, (r + 1) * inter_local)],
            )?;
            let gu_host = SlicedWeightHost::concat(g_host, u_host);
            let gate_up_proj = quantize_and_upload_dense_weight(
                runtime,
                &format!("{lp}mlp.gate_up_proj.weight"),
                gu_host,
                2 * inter_local,
                g_k,
                dense_quant,
                int8_sqnr_min_db,
                has_humming_int8,
                rank,
                &mut quant_summary,
            )?;
            let (d_host, d_n, d_k) =
                decode_cols_host(&inspector, &d_name, r * inter_local, (r + 1) * inter_local)?;
            let down_proj = quantize_and_upload_dense_weight(
                runtime,
                &d_name,
                d_host,
                d_n,
                d_k,
                dense_quant,
                int8_sqnr_min_db,
                has_humming_int8,
                rank,
                &mut quant_summary,
            )?;

            layers.push(DSparkLayerWeights {
                input_layernorm,
                q_proj,
                k_proj,
                v_proj,
                q_norm,
                k_norm,
                o_proj,
                post_attention_layernorm,
                gate_up_proj,
                down_proj,
            });
        }

        let norm_name = resolve_required(
            &inspector,
            &[
                "model.norm.weight".to_string(),
                "norm.weight".to_string(),
                "draft_model.norm.weight".to_string(),
            ],
            "DSpark final norm",
        )?;
        let (final_norm, _) = load_full_f16(&inspector, runtime, &norm_name)?;

        let max_seq_slots = max_num_seqs.clamp(1, 64);
        let draft_scratch_pages = cfg.block_size.div_ceil(DSPARK_PAGE_SIZE).max(1);
        let min_pages_per_seq = (draft_scratch_pages + 1).max(4);
        let bytes_per_page_all_layers =
            cfg.num_layers * 2 * DSPARK_PAGE_SIZE * kv_heads_local * hd * 2;
        let max_pages_total = (DSPARK_MAX_KV_BYTES_PER_RANK / bytes_per_page_all_layers.max(1))
            .max(max_seq_slots * min_pages_per_seq);
        let pages_per_seq = (max_pages_total / max_seq_slots)
            .clamp(min_pages_per_seq, DSPARK_DEFAULT_PAGES_PER_SEQ);
        // Reserve the final `draft_scratch_pages` per sequence exclusively for transient draft-block
        // K/V so drafting NEVER overwrites committed context KV on long prompts (`> ctx_window_tokens`).
        let ctx_window_tokens = (pages_per_seq - draft_scratch_pages) * DSPARK_PAGE_SIZE;
        let window_tokens = ctx_window_tokens;
        let total_pages = max_seq_slots * pages_per_seq;
        let one_layer_kv_bytes = total_pages * DSPARK_PAGE_SIZE * kv_heads_local * hd * 2;

        let mut k_caches = Vec::with_capacity(cfg.num_layers);
        let mut v_caches = Vec::with_capacity(cfg.num_layers);
        for _ in 0..cfg.num_layers {
            k_caches.push(runtime.alloc_device(one_layer_kv_bytes)?);
            v_caches.push(runtime.alloc_device(one_layer_kv_bytes)?);
        }

        let mut humming_locks = runtime.alloc_device(16_384 * std::mem::size_of::<i32>())?;
        let zero_stream = runtime.create_stream()?;
        humming_locks.zero_async(&zero_stream)?;
        zero_stream.synchronize()?;

        let yarn_table =
            DSparkYarnRopeTable::from_config(hd, cfg.rope_theta as f64, &cfg.yarn_rope);

        let mut weights_vram_bytes = final_norm.len() as u64
            + fc.as_ref().map_or(0, |w| w.vram_bytes() as u64)
            + hidden_norm.as_ref().map_or(0, |b| b.len() as u64)
            + confidence_head_w.as_ref().map_or(0, |b| b.len() as u64)
            + markov_head.as_ref().map_or(0, |m| m.w2_gpu.len() as u64);
        for lw in &layers {
            weights_vram_bytes += lw.vram_bytes();
        }
        weights_vram_bytes += (cfg.num_layers * 2 * one_layer_kv_bytes) as u64;

        inspector.advise_dontneed_loaded_shards();
        tracing::info!(
            rank,
            tp,
            num_layers = cfg.num_layers,
            hidden_size = h,
            q_heads_local,
            kv_heads_local,
            head_dim = hd,
            inter_local,
            block_size = cfg.block_size,
            ctx_window_tokens,
            yarn_enabled = yarn_table.enabled,
            yarn_mscale = format_args!("{:.4}", yarn_table.attention_factor),
            has_markov_head = markov_head.is_some(),
            weights_mib = weights_vram_bytes / (1024 * 1024),
            "loaded Qwen38DSparkGpuDrafter real weights"
        );

        Ok(Self {
            cfg,
            q_heads_local,
            kv_heads_local,
            inter_local,
            fc_in_dim,
            max_seq_slots,
            pages_per_seq,
            ctx_window_tokens,
            window_tokens,
            num_sms: num_sms.max(1),
            decode_w8a8: env_int8_decode_w8a8(),
            yarn_table,
            fc,
            hidden_norm,
            layers,
            final_norm,
            confidence_head_w,
            markov_head,
            humming_locks,
            k_caches,
            v_caches,
            seq_kv_lens: vec![0; max_seq_slots],
            shared_lm_head: SharedTargetLmHead::Fp16,
            quant_summary,
            weights_vram_bytes,
        })
    }

    pub fn set_shared_lm_head(&mut self, lm_head: SharedTargetLmHead) {
        self.shared_lm_head = lm_head;
    }

    pub fn set_confidence_threshold(&mut self, threshold: f32) {
        self.cfg.confidence_threshold = threshold.clamp(0.0, 1.0);
    }

    #[inline]
    pub fn num_spec_tokens(&self) -> usize {
        self.cfg.num_spec_tokens
    }

    #[inline]
    pub fn block_size(&self) -> usize {
        self.cfg.block_size
    }

    #[inline]
    pub fn num_layers(&self) -> usize {
        self.cfg.num_layers
    }

    #[inline]
    pub fn hidden_size(&self) -> usize {
        self.cfg.hidden_size
    }

    #[inline]
    pub fn target_layer_ids(&self) -> &[u32] {
        &self.cfg.target_layer_ids
    }

    #[inline]
    pub fn weights_vram_bytes(&self) -> u64 {
        self.weights_vram_bytes
    }

    #[inline]
    pub fn has_confidence_head(&self) -> bool {
        self.confidence_head_w.is_some()
    }

    #[inline]
    pub fn has_markov_head(&self) -> bool {
        self.markov_head.is_some()
    }

    #[inline]
    pub fn yarn_enabled(&self) -> bool {
        self.yarn_table.enabled
    }

    #[inline]
    pub fn ctx_window_tokens(&self) -> usize {
        self.ctx_window_tokens
    }

    #[inline]
    pub fn seq_kv_len(&self, seq_slot: u32) -> usize {
        let s = (seq_slot as usize) % self.max_seq_slots;
        self.seq_kv_lens[s]
    }

    #[inline]
    pub fn draft_config(&self) -> &Qwen38DSparkConfig {
        &self.cfg
    }

    #[inline]
    pub(crate) fn quant_summary(&self) -> &Int8QuantSummary {
        &self.quant_summary
    }

    /// Calibrated DSpark confidence score `sigmoid(alpha * (logit_odds - 0.18 * step_idx))`.
    #[inline]
    pub fn calibrated_confidence(&self, top1_prob: f32, step_index: usize) -> f32 {
        let p = top1_prob.clamp(1e-4, 1.0 - 1e-4);
        let raw_logit = (p / (1.0 - p)).ln() - 0.18 * (step_index as f32);
        let scaled = self.cfg.confidence_head_alpha * raw_logit;
        1.0 / (1.0 + (-scaled).exp())
    }

    pub fn reset_seq_slot(&mut self, seq_slot: u32) {
        let s = (seq_slot as usize) % self.max_seq_slots;
        self.seq_kv_lens[s] = 0;
    }

    /// Project target 5-layer auxiliary hidden states `[num_tokens, 5 * H]` -> `[num_tokens, H]`
    /// and append projected K/V into each draft layer's compact paged FP16 KV cache.
    ///
    /// Processes tokens in bounded `DSPARK_CTX_CHUNK = 512` chunks and skips any leading tokens
    /// that would immediately be overwritten in the `ctx_window_tokens` ring buffer, keeping peak
    /// arena scratch `< 20 MiB` even for 128K–262K prompts.
    #[allow(clippy::too_many_arguments)]
    pub fn on_prefill_context(
        &mut self,
        refs: &mut SpecRuntimeRefs<'_>,
        seq_slots: &[u32],
        seq_start_positions: &[u32],
        seq_token_counts: &[u32],
        d_aux_hidden: *const c_void,
    ) -> Result<()> {
        if d_aux_hidden.is_null() || seq_slots.is_empty() {
            return Ok(());
        }
        let ctx_win = self.ctx_window_tokens.max(1);
        if refs.runtime.backend() != CudaBackend::RealCuda {
            for (&slot, &cnt) in seq_slots.iter().zip(seq_token_counts.iter()) {
                let s = (slot as usize) % self.max_seq_slots;
                let (_, _, new_len) =
                    compute_dspark_ring_ingest_slice(self.seq_kv_lens[s], cnt as usize, ctx_win);
                self.seq_kv_lens[s] = new_len;
            }
            return Ok(());
        }

        let total_tokens: usize = seq_token_counts.iter().map(|&c| c as usize).sum();
        if total_tokens == 0 {
            return Ok(());
        }

        let h = self.cfg.hidden_size;
        let hd = self.cfg.head_dim;
        let kv_h = self.kv_heads_local;
        let kv_dim = kv_h * hd;
        let add_unit = i32::from(self.cfg.add_unit_offset);
        let locks = self.humming_locks.raw_mut_ptr() as *mut i32;
        let aux_row_bytes = self.fc_in_dim * 2;
        let use_yarn = self.yarn_table.enabled;

        let mut seq_row_off = 0usize;
        for ((&slot_u, &start_pos), &cnt_u) in seq_slots
            .iter()
            .zip(seq_start_positions.iter())
            .zip(seq_token_counts.iter())
        {
            let cnt = cnt_u as usize;
            if cnt == 0 {
                continue;
            }
            let s = (slot_u as usize) % self.max_seq_slots;
            let base_page = s * self.pages_per_seq;
            let (skip, keep, new_len) =
                compute_dspark_ring_ingest_slice(self.seq_kv_lens[s], cnt, ctx_win);
            self.seq_kv_lens[s] = new_len;

            let seq_keep_row_base = seq_row_off + skip;
            let seq_keep_pos_base = start_pos as usize + skip;
            seq_row_off += cnt;

            let mut chunk_off = 0usize;
            while chunk_off < keep {
                let ct = (keep - chunk_off).min(DSPARK_CTX_CHUNK);
                let mut h_positions = Vec::with_capacity(ct);
                let mut h_slots = Vec::with_capacity(ct);
                for j in 0..ct {
                    let pos = seq_keep_pos_base + chunk_off + j;
                    let ring_pos = pos % ctx_win;
                    let page_id = base_page + (ring_pos / DSPARK_PAGE_SIZE);
                    let page_off = ring_pos % DSPARK_PAGE_SIZE;
                    h_positions.push(pos as i32);
                    h_slots.push((page_id * DSPARK_PAGE_SIZE + page_off) as i64);
                }

                let chunk_aux_ptr = unsafe {
                    (d_aux_hidden as *const u8)
                        .add((seq_keep_row_base + chunk_off) * aux_row_bytes)
                        as *const c_void
                };

                let mark = refs.arena.checkpoint();
                let res = (|refs: &mut SpecRuntimeRefs<'_>| -> Result<()> {
                    let d_pos = refs.arena.alloc_typed::<i32>(ct)?;
                    let d_slot_map = refs.arena.alloc_typed::<i64>(ct)?;
                    let d_ctx_h = refs.arena.alloc(ct * h * 2)?;
                    let d_k = refs.arena.alloc(ct * kv_dim * 2)?;
                    let d_v = refs.arena.alloc(ct * kv_dim * 2)?;

                    let yarn_bufs = if use_yarn {
                        let h_cs = self.yarn_table.build_cos_sin_for_positions(&h_positions);
                        let mut h_p3d = Vec::with_capacity(3 * ct);
                        for _ in 0..3 {
                            for t in 0..ct {
                                h_p3d.push(t as i32);
                            }
                        }
                        let d_p3d = refs.arena.alloc_typed::<i32>(3 * ct)?;
                        let d_cs = refs.arena.alloc_typed::<f32>(h_cs.len())?;
                        unsafe {
                            refs.runtime.memcpy_h2d_async(
                                d_p3d.as_mut_ptr(),
                                bytemuck::cast_slice(&h_p3d),
                                refs.stream,
                            )?;
                            refs.runtime.memcpy_h2d_async(
                                d_cs.as_mut_ptr(),
                                bytemuck::cast_slice(&h_cs),
                                refs.stream,
                            )?;
                        }
                        Some((d_p3d, d_cs))
                    } else {
                        None
                    };

                    unsafe {
                        refs.runtime.memcpy_h2d_async(
                            d_pos.as_mut_ptr(),
                            bytemuck::cast_slice(&h_positions),
                            refs.stream,
                        )?;
                        refs.runtime.memcpy_h2d_async(
                            d_slot_map.as_mut_ptr(),
                            bytemuck::cast_slice(&h_slots),
                            refs.stream,
                        )?;

                        if let Some(ref fc_w) = self.fc {
                            spec_dispatch_dense_linear(
                                refs.aot,
                                refs.cublas,
                                refs.stream,
                                refs.arena,
                                self.num_sms,
                                self.decode_w8a8,
                                locks,
                                ct,
                                h,
                                self.fc_in_dim,
                                chunk_aux_ptr,
                                fc_w,
                                d_ctx_h.as_mut_ptr(),
                            )?;
                        } else {
                            // Take the first tapped layer `[ct, H]` directly when no `fc` projection exists.
                            refs.runtime.memcpy_d2d_async(
                                d_ctx_h.as_mut_ptr(),
                                chunk_aux_ptr,
                                ct * h * 2,
                                refs.stream,
                            )?;
                        }

                        if let Some(ref hn) = self.hidden_norm {
                            refs.aot.rmsnorm_fp16(
                                d_ctx_h.as_ptr(),
                                hn.as_ptr(),
                                d_ctx_h.as_mut_ptr(),
                                ct as i64,
                                h as i32,
                                self.cfg.rms_norm_eps,
                                add_unit,
                                refs.stream.raw(),
                            )?;
                        }

                        // Official `dflash.py:150-153, 347`: `k_ctx = k_proj(target_hidden)` and
                        // `v_ctx = v_proj(target_hidden)` WITHOUT `lw.input_layernorm`!
                        for (layer_idx, lw) in self.layers.iter().enumerate() {
                            spec_dispatch_dense_linear(
                                refs.aot,
                                refs.cublas,
                                refs.stream,
                                refs.arena,
                                self.num_sms,
                                self.decode_w8a8,
                                locks,
                                ct,
                                kv_dim,
                                h,
                                d_ctx_h.as_ptr(),
                                &lw.k_proj,
                                d_k.as_mut_ptr(),
                            )?;
                            spec_dispatch_dense_linear(
                                refs.aot,
                                refs.cublas,
                                refs.stream,
                                refs.arena,
                                self.num_sms,
                                self.decode_w8a8,
                                locks,
                                ct,
                                kv_dim,
                                h,
                                d_ctx_h.as_ptr(),
                                &lw.v_proj,
                                d_v.as_mut_ptr(),
                            )?;
                            if let Some(ref kn) = lw.k_norm {
                                refs.aot.qk_rmsnorm_fp16(
                                    d_k.as_mut_ptr(),
                                    kn.as_ptr(),
                                    ct as i64,
                                    kv_h as i32,
                                    hd as i32,
                                    self.cfg.rms_norm_eps,
                                    add_unit,
                                    refs.stream.raw(),
                                )?;
                            }
                            if let Some((ref d_p3d, ref d_cs)) = yarn_bufs {
                                refs.aot.interleaved_mrope_3d_fp16(
                                    std::ptr::null_mut(),
                                    d_k.as_mut_ptr(),
                                    d_p3d.as_ptr() as *const i32,
                                    d_cs.as_ptr() as *const f32,
                                    ct as i64,
                                    0,
                                    kv_h as i32,
                                    hd as i32,
                                    hd as i32,
                                    (hd / 2) as i32,
                                    0,
                                    0,
                                    refs.stream.raw(),
                                )?;
                            } else {
                                refs.aot.qsa_neox_partial_rope_fp16(
                                    std::ptr::null_mut(),
                                    d_k.as_mut_ptr(),
                                    d_pos.as_ptr() as *const i32,
                                    ct as i64,
                                    0,
                                    kv_h as i32,
                                    hd as i32,
                                    hd as i32,
                                    self.cfg.rope_theta,
                                    refs.stream.raw(),
                                )?;
                            }
                            refs.aot.qsa_kv_quant_store(
                                d_k.as_ptr(),
                                d_v.as_ptr(),
                                d_slot_map.as_ptr() as *const i64,
                                self.k_caches[layer_idx].raw_mut_ptr(),
                                self.v_caches[layer_idx].raw_mut_ptr(),
                                ct as i32,
                                kv_h as i32,
                                hd as i32,
                                DSPARK_PAGE_SIZE as i32,
                                Sm75QsaKvFormat::Fp16 as i32,
                                1.0,
                                1.0,
                                refs.stream.raw(),
                            )?;
                        }
                    }
                    refs.stream.synchronize()?;
                    Ok(())
                })(refs);
                refs.arena.restore(mark);
                res?;
                chunk_off += ct;
            }
        }
        Ok(())
    }

    /// Run 5-layer Qwen3 semi-autoregressive 7-token probabilistic drafting and return
    /// `(draft_tokens, draft_probs)` per sequence (with optional `VanillaMarkov` head &
    /// confidence-gated early stop).
    #[allow(clippy::too_many_arguments)]
    pub fn propose_with_probs(
        &mut self,
        refs: &mut SpecRuntimeRefs<'_>,
        seq_slots: &[u32],
        anchor_tokens: &[u32],
        next_positions: &[u32],
        row_offsets: &[usize],
        committed_counts: &[usize],
        d_aux_hidden: *const c_void,
    ) -> Result<Vec<(Vec<u32>, Vec<f32>)>> {
        let batch = seq_slots.len();
        if batch == 0 {
            return Ok(Vec::new());
        }
        // Official `dflash.py:434-455`: `block_size = 7`, input is `[anchor, MASK * 6]`,
        // and ALL 7 output rows `0..7` predict draft tokens `0..7`!
        let blk = self.cfg.block_size.max(1);
        let k_draft = self.cfg.num_spec_tokens.min(blk).max(1);
        if refs.runtime.backend() != CudaBackend::RealCuda {
            if !d_aux_hidden.is_null() {
                for i in 0..batch {
                    let cnt = committed_counts.get(i).copied().unwrap_or(0);
                    if cnt > 0 {
                        let s = (seq_slots[i] as usize) % self.max_seq_slots;
                        let (_, _, new_len) = compute_dspark_ring_ingest_slice(
                            self.seq_kv_lens[s],
                            cnt,
                            self.ctx_window_tokens,
                        );
                        self.seq_kv_lens[s] = new_len;
                    }
                }
            }
            return Ok(anchor_tokens
                .iter()
                .map(|&tok| (vec![tok; k_draft], vec![0.85f32; k_draft]))
                .collect());
        }

        // 1. Append newly committed target tokens into the 5-layer DSpark KV cache ONCE.
        if !d_aux_hidden.is_null() {
            let stride_bytes = self.fc_in_dim * 2;
            for i in 0..batch {
                let cnt = committed_counts.get(i).copied().unwrap_or(0);
                if cnt == 0 {
                    continue;
                }
                let r0 = row_offsets.get(i).copied().unwrap_or(0);
                let start_pos = next_positions[i].saturating_sub(cnt as u32);
                let sub_aux = unsafe {
                    (d_aux_hidden as *const u8).add(r0 * stride_bytes) as *const c_void
                };
                self.on_prefill_context(
                    refs,
                    &[seq_slots[i]],
                    &[start_pos],
                    &[cnt as u32],
                    sub_aux,
                )?;
            }
        }

        // 2. Build semi-AR draft blocks `[anchor_tok, MASK * (blk - 1)]` of exact length `blk = 7`.
        let total_toks = batch * blk;
        let h = self.cfg.hidden_size;
        let hd = self.cfg.head_dim;
        let q_h = self.q_heads_local;
        let kv_h = self.kv_heads_local;
        let q_dim = q_h * hd;
        let kv_dim = kv_h * hd;
        let inter = self.inter_local;
        let add_unit = i32::from(self.cfg.add_unit_offset);
        let locks = self.humming_locks.raw_mut_ptr() as *mut i32;
        let use_yarn = self.yarn_table.enabled;

        let mut h_tok_ids = Vec::with_capacity(total_toks);
        let mut h_pos_ids = Vec::with_capacity(total_toks);
        let mut h_kv_slots = Vec::with_capacity(total_toks);
        let mut h_cu_q = Vec::with_capacity(batch + 1);
        let mut h_seq_lens_kv = Vec::with_capacity(batch);
        let mut h_block_table = vec![-1i32; batch * self.pages_per_seq];
        h_cu_q.push(0i32);

        for i in 0..batch {
            let s = (seq_slots[i] as usize) % self.max_seq_slots;
            let base_page = s * self.pages_per_seq;
            for p in 0..self.pages_per_seq {
                h_block_table[i * self.pages_per_seq + p] = (base_page + p) as i32;
            }
            // Draft block writes into `[ctx_len .. ctx_len + blk)` (tail / dedicated last scratch
            // page), guaranteeing zero overlap with committed context KV `[0 .. ctx_window_tokens)`.
            let ctx_len = self.seq_kv_lens[s].min(self.ctx_window_tokens);
            let (blk_toks, blk_pos) = build_dspark_draft_block_inputs(
                anchor_tokens[i],
                self.cfg.mask_token_id,
                next_positions[i],
                blk,
            );
            for j in 0..blk {
                let kv_pos = ctx_len + j;
                let page_id = base_page + (kv_pos / DSPARK_PAGE_SIZE);
                let page_off = kv_pos % DSPARK_PAGE_SIZE;
                h_tok_ids.push(blk_toks[j]);
                h_pos_ids.push(blk_pos[j]);
                h_kv_slots.push((page_id * DSPARK_PAGE_SIZE + page_off) as i64);
            }
            h_cu_q.push(((i + 1) * blk) as i32);
            h_seq_lens_kv.push((ctx_len + blk) as i32);
        }

        let draft_rows = batch * k_draft;
        let vocab_local = (refs.vocab_end - refs.vocab_start) as usize;
        let mark = refs.arena.checkpoint();
        let res = (|refs: &mut SpecRuntimeRefs<'_>| -> Result<(Vec<u32>, Vec<f32>, Vec<f32>)> {
            let d_tok_ids = refs.arena.alloc_typed::<i32>(total_toks)?;
            let d_pos_ids = refs.arena.alloc_typed::<i32>(total_toks)?;
            let d_kv_slots = refs.arena.alloc_typed::<i64>(total_toks)?;
            let d_cu_q = refs.arena.alloc_typed::<i32>(batch + 1)?;
            let d_seq_lens_kv = refs.arena.alloc_typed::<i32>(batch)?;
            let d_block_table = refs.arena.alloc_typed::<i32>(batch * self.pages_per_seq)?;

            let yarn_bufs = if use_yarn {
                let h_cs = self.yarn_table.build_cos_sin_for_positions(&h_pos_ids);
                let mut h_p3d = Vec::with_capacity(3 * total_toks);
                for _ in 0..3 {
                    for t in 0..total_toks {
                        h_p3d.push(t as i32);
                    }
                }
                let d_p3d = refs.arena.alloc_typed::<i32>(3 * total_toks)?;
                let d_cs = refs.arena.alloc_typed::<f32>(h_cs.len())?;
                unsafe {
                    refs.runtime.memcpy_h2d_async(
                        d_p3d.as_mut_ptr(),
                        bytemuck::cast_slice(&h_p3d),
                        refs.stream,
                    )?;
                    refs.runtime.memcpy_h2d_async(
                        d_cs.as_mut_ptr(),
                        bytemuck::cast_slice(&h_cs),
                        refs.stream,
                    )?;
                }
                Some((d_p3d, d_cs))
            } else {
                None
            };

            let d_hidden = refs.arena.alloc(total_toks * h * 2)?;
            let d_norm = refs.arena.alloc(total_toks * h * 2)?;
            let d_q = refs.arena.alloc(total_toks * q_dim * 2)?;
            let d_k = refs.arena.alloc(total_toks * kv_dim * 2)?;
            let d_v = refs.arena.alloc(total_toks * kv_dim * 2)?;
            let d_attn_out = refs.arena.alloc(total_toks * q_dim * 2)?;
            let d_local_out = refs.arena.alloc(total_toks * h * 2)?;
            let d_reduced = refs.arena.alloc(total_toks * h * 2)?;
            let d_gu = refs.arena.alloc(total_toks * (2 * inter) * 2)?;
            let d_act = refs.arena.alloc(total_toks * inter * 2)?;
            let d_fa_ws = refs.arena.alloc(64 * 1024)?;

            let d_draft_h_opt = if k_draft < blk {
                Some(refs.arena.alloc(draft_rows * h * 2)?)
            } else {
                None
            };
            let d_logits = refs.arena.alloc(draft_rows * vocab_local * 2)?;

            unsafe {
                refs.runtime.memcpy_h2d_async(
                    d_tok_ids.as_mut_ptr(),
                    bytemuck::cast_slice(&h_tok_ids),
                    refs.stream,
                )?;
                refs.runtime.memcpy_h2d_async(
                    d_pos_ids.as_mut_ptr(),
                    bytemuck::cast_slice(&h_pos_ids),
                    refs.stream,
                )?;
                refs.runtime.memcpy_h2d_async(
                    d_kv_slots.as_mut_ptr(),
                    bytemuck::cast_slice(&h_kv_slots),
                    refs.stream,
                )?;
                refs.runtime.memcpy_h2d_async(
                    d_cu_q.as_mut_ptr(),
                    bytemuck::cast_slice(&h_cu_q),
                    refs.stream,
                )?;
                refs.runtime.memcpy_h2d_async(
                    d_seq_lens_kv.as_mut_ptr(),
                    bytemuck::cast_slice(&h_seq_lens_kv),
                    refs.stream,
                )?;
                refs.runtime.memcpy_h2d_async(
                    d_block_table.as_mut_ptr(),
                    bytemuck::cast_slice(&h_block_table),
                    refs.stream,
                )?;

                tp_embed_tokens_fp16(
                    refs,
                    d_tok_ids.as_ptr() as *const i32,
                    d_hidden.as_mut_ptr(),
                    total_toks,
                    h,
                )?;

                // Execute all 5 Qwen3 Full-Attention layers over `[context | draft_block]`.
                for (layer_idx, lw) in self.layers.iter().enumerate() {
                    refs.aot.rmsnorm_fp16(
                        d_hidden.as_ptr(),
                        lw.input_layernorm.as_ptr(),
                        d_norm.as_mut_ptr(),
                        total_toks as i64,
                        h as i32,
                        self.cfg.rms_norm_eps,
                        add_unit,
                        refs.stream.raw(),
                    )?;
                    spec_dispatch_dense_linear(
                        refs.aot,
                        refs.cublas,
                        refs.stream,
                        refs.arena,
                        self.num_sms,
                        self.decode_w8a8,
                        locks,
                        total_toks,
                        q_dim,
                        h,
                        d_norm.as_ptr(),
                        &lw.q_proj,
                        d_q.as_mut_ptr(),
                    )?;
                    spec_dispatch_dense_linear(
                        refs.aot,
                        refs.cublas,
                        refs.stream,
                        refs.arena,
                        self.num_sms,
                        self.decode_w8a8,
                        locks,
                        total_toks,
                        kv_dim,
                        h,
                        d_norm.as_ptr(),
                        &lw.k_proj,
                        d_k.as_mut_ptr(),
                    )?;
                    spec_dispatch_dense_linear(
                        refs.aot,
                        refs.cublas,
                        refs.stream,
                        refs.arena,
                        self.num_sms,
                        self.decode_w8a8,
                        locks,
                        total_toks,
                        kv_dim,
                        h,
                        d_norm.as_ptr(),
                        &lw.v_proj,
                        d_v.as_mut_ptr(),
                    )?;

                    if let Some(ref qn) = lw.q_norm {
                        refs.aot.qk_rmsnorm_fp16(
                            d_q.as_mut_ptr(),
                            qn.as_ptr(),
                            total_toks as i64,
                            q_h as i32,
                            hd as i32,
                            self.cfg.rms_norm_eps,
                            add_unit,
                            refs.stream.raw(),
                        )?;
                    }
                    if let Some(ref kn) = lw.k_norm {
                        refs.aot.qk_rmsnorm_fp16(
                            d_k.as_mut_ptr(),
                            kn.as_ptr(),
                            total_toks as i64,
                            kv_h as i32,
                            hd as i32,
                            self.cfg.rms_norm_eps,
                            add_unit,
                            refs.stream.raw(),
                        )?;
                    }
                    if let Some((ref d_p3d, ref d_cs)) = yarn_bufs {
                        refs.aot.interleaved_mrope_3d_fp16(
                            d_q.as_mut_ptr(),
                            d_k.as_mut_ptr(),
                            d_p3d.as_ptr() as *const i32,
                            d_cs.as_ptr() as *const f32,
                            total_toks as i64,
                            q_h as i32,
                            kv_h as i32,
                            hd as i32,
                            hd as i32,
                            (hd / 2) as i32,
                            0,
                            0,
                            refs.stream.raw(),
                        )?;
                    } else {
                        refs.aot.qsa_neox_partial_rope_fp16(
                            d_q.as_mut_ptr(),
                            d_k.as_mut_ptr(),
                            d_pos_ids.as_ptr() as *const i32,
                            total_toks as i64,
                            q_h as i32,
                            kv_h as i32,
                            hd as i32,
                            hd as i32,
                            self.cfg.rope_theta,
                            refs.stream.raw(),
                        )?;
                    }
                    // Stage draft block K/V into the transient tail `[ctx_len..ctx_len+blk)` of the KV pool.
                    refs.aot.qsa_kv_quant_store(
                        d_k.as_ptr(),
                        d_v.as_ptr(),
                        d_kv_slots.as_ptr() as *const i64,
                        self.k_caches[layer_idx].raw_mut_ptr(),
                        self.v_caches[layer_idx].raw_mut_ptr(),
                        total_toks as i32,
                        kv_h as i32,
                        hd as i32,
                        DSPARK_PAGE_SIZE as i32,
                        Sm75QsaKvFormat::Fp16 as i32,
                        1.0,
                        1.0,
                        refs.stream.raw(),
                    )?;

                    let fa_args = Sm75FlashAttnArgs {
                        q: d_q.as_ptr(),
                        k: self.k_caches[layer_idx].as_ptr(),
                        v: self.v_caches[layer_idx].as_ptr(),
                        cu_seqlens_q: d_cu_q.as_ptr() as *const i32,
                        cu_seqlens_kv: std::ptr::null(),
                        block_table: d_block_table.as_ptr() as *const i32,
                        seq_lens_kv: d_seq_lens_kv.as_ptr() as *const i32,
                        kv_lut: std::ptr::null(),
                        output: d_attn_out.as_mut_ptr(),
                        lse: std::ptr::null_mut(),
                        workspace: d_fa_ws.as_mut_ptr(),
                        workspace_bytes: d_fa_ws.len(),
                        batch_size: batch as i32,
                        num_qo_tokens: total_toks as i32,
                        num_kv_tokens: total_toks as i32,
                        num_qo_heads: q_h as i32,
                        num_kv_heads: kv_h as i32,
                        head_dim: hd as i32,
                        page_size: DSPARK_PAGE_SIZE as i32,
                        max_blocks_per_seq: self.pages_per_seq as i32,
                        window_left: blk as i32,
                        kv_dtype: Sm75QsaKvFormat::Fp16 as i32,
                        mode: Sm75FlashAttnMode::Dflash2Block as i32,
                        softmax_scale: 1.0f32 / (hd as f32).sqrt(),
                    };
                    refs.aot.flash_attn_forward(&fa_args, refs.stream.raw())?;

                    spec_dispatch_dense_linear(
                        refs.aot,
                        refs.cublas,
                        refs.stream,
                        refs.arena,
                        self.num_sms,
                        self.decode_w8a8,
                        locks,
                        total_toks,
                        h,
                        q_dim,
                        d_attn_out.as_ptr(),
                        &lw.o_proj,
                        d_local_out.as_mut_ptr(),
                    )?;
                    p2p_allreduce_fp16(
                        refs,
                        d_local_out.as_ptr(),
                        d_reduced.as_mut_ptr(),
                        total_toks,
                        h,
                    )?;

                    // `d_hidden += d_reduced; d_reduced = rmsnorm(d_hidden) * post_attention_layernorm`
                    refs.aot.fused_add_rmsnorm_fp16(
                        d_reduced.as_mut_ptr(),
                        d_hidden.as_mut_ptr(),
                        lw.post_attention_layernorm.as_ptr(),
                        total_toks as i64,
                        h as i32,
                        self.cfg.rms_norm_eps,
                        add_unit,
                        refs.stream.raw(),
                    )?;

                    spec_dispatch_dense_linear(
                        refs.aot,
                        refs.cublas,
                        refs.stream,
                        refs.arena,
                        self.num_sms,
                        self.decode_w8a8,
                        locks,
                        total_toks,
                        2 * inter,
                        h,
                        d_reduced.as_ptr(),
                        &lw.gate_up_proj,
                        d_gu.as_mut_ptr(),
                    )?;
                    refs.aot.silu_and_mul_fp16(
                        d_gu.as_ptr(),
                        d_act.as_mut_ptr(),
                        total_toks as i64,
                        inter as i32,
                        refs.stream.raw(),
                    )?;
                    spec_dispatch_dense_linear(
                        refs.aot,
                        refs.cublas,
                        refs.stream,
                        refs.arena,
                        self.num_sms,
                        self.decode_w8a8,
                        locks,
                        total_toks,
                        h,
                        inter,
                        d_act.as_ptr(),
                        &lw.down_proj,
                        d_local_out.as_mut_ptr(),
                    )?;
                    p2p_allreduce_fp16(
                        refs,
                        d_local_out.as_ptr(),
                        d_reduced.as_mut_ptr(),
                        total_toks,
                        h,
                    )?;

                    // Residual add (`d_hidden += d_reduced`) fused with next norm (or `final_norm`).
                    let next_norm_w = if layer_idx + 1 < self.layers.len() {
                        self.layers[layer_idx + 1].input_layernorm.as_ptr()
                    } else {
                        self.final_norm.as_ptr()
                    };
                    refs.aot.fused_add_rmsnorm_fp16(
                        d_reduced.as_mut_ptr(),
                        d_hidden.as_mut_ptr(),
                        next_norm_w,
                        total_toks as i64,
                        h as i32,
                        self.cfg.rms_norm_eps,
                        add_unit,
                        refs.stream.raw(),
                    )?;
                }

                // `d_reduced` holds post-`final_norm` hidden states for `[batch, blk, H]`.
                // Official `dflash.py:434-455`: use ALL `k_draft` rows `0..k_draft` per sequence
                // (`row j` predicts draft token `j` at `start + j + 1`, zero +1 shift!).
                let lm_in_ptr = if let Some(ref d_draft_h) = d_draft_h_opt {
                    let row_bytes = h * 2;
                    for i in 0..batch {
                        let src = (d_reduced.as_ptr() as *const u8)
                            .add((i * blk) * row_bytes)
                            as *const c_void;
                        let dst = (d_draft_h.as_mut_ptr() as *mut u8)
                            .add(i * k_draft * row_bytes)
                            as *mut c_void;
                        refs.runtime
                            .memcpy_d2d_async(dst, src, k_draft * row_bytes, refs.stream)?;
                    }
                    d_draft_h.as_ptr()
                } else {
                    d_reduced.as_ptr()
                };

                // Share target model's vocab-sharded `lm_head` to compute `base_logits [batch * k_draft, vocab_local]`.
                let shared_lm = self.shared_lm_head.clone();
                project_shared_lm_head(
                    refs,
                    &shared_lm,
                    self.num_sms,
                    locks,
                    lm_in_ptr,
                    draft_rows,
                    h,
                    d_logits.as_mut_ptr(),
                )?;
            }

            // 3. Apply optional `VanillaMarkov` sequential transition head (`dspark.py:182-217`),
            //    or extract batched argmax + global LSE directly when no Markov head is present.
            if let Some(mk) = self
                .markov_head
                .as_ref()
                .filter(|mk| mk.vocab_local == vocab_local && mk.rank_dim > 0)
            {
                let d_mk_emb = refs.arena.alloc(batch * mk.rank_dim * 2)?;
                let d_step_logits = if batch > 1 {
                    Some(refs.arena.alloc(batch * vocab_local * 2)?)
                } else {
                    None
                };
                let d_step_ids = refs.arena.alloc_typed::<i32>(batch)?;
                let d_step_vals = refs.arena.alloc_typed::<f32>(batch)?;
                let d_step_lse_max = refs.arena.alloc_typed::<f32>(batch)?;
                let d_step_lse_sum = refs.arena.alloc_typed::<f32>(batch)?;

                let mut prev_tokens: Vec<u32> = anchor_tokens.to_vec();
                let mut h_mk_emb = vec![0u16; batch * mk.rank_dim];
                let mut h_step_ids = vec![0i32; batch];
                let mut h_step_vals = vec![0.0f32; batch];
                let mut h_step_lse_max = vec![0.0f32; batch];
                let mut h_step_lse_sum = vec![0.0f32; batch];
                let mut merged_ids = vec![0u32; draft_rows];
                let mut merged_vals = vec![0.0f32; draft_rows];
                let mut global_log_z = vec![0.0f32; draft_rows];

                for j in 0..k_draft {
                    for i in 0..batch {
                        let pt = prev_tokens[i] as usize;
                        let dst = &mut h_mk_emb[i * mk.rank_dim..(i + 1) * mk.rank_dim];
                        if pt < mk.vocab_size {
                            let src = &mk.w1_host[pt * mk.rank_dim..(pt + 1) * mk.rank_dim];
                            dst.copy_from_slice(src);
                        } else {
                            dst.fill(0);
                        }
                    }

                    unsafe {
                        refs.runtime.memcpy_h2d_async(
                            d_mk_emb.as_mut_ptr(),
                            bytemuck::cast_slice(&h_mk_emb),
                            refs.stream,
                        )?;
                        let step_logits_ptr: *mut c_void = if batch == 1 {
                            (d_logits.as_mut_ptr() as *mut u8).add(j * vocab_local * 2)
                                as *mut c_void
                        } else {
                            let buf = d_step_logits.as_ref().unwrap();
                            let row_b = vocab_local * 2;
                            for i in 0..batch {
                                let src = (d_logits.as_ptr() as *const u8)
                                    .add((i * k_draft + j) * row_b)
                                    as *const c_void;
                                let dst = (buf.as_mut_ptr() as *mut u8).add(i * row_b)
                                    as *mut c_void;
                                refs.runtime
                                    .memcpy_d2d_async(dst, src, row_b, refs.stream)?;
                            }
                            buf.as_mut_ptr()
                        };

                        // `logits[j] += markov_w1[prev_tok] @ markov_w2_shard^T` (`beta = 1.0`).
                        refs.cublas.gemm_f16_row_major_nt(
                            batch as i32,
                            vocab_local as i32,
                            mk.rank_dim as i32,
                            1.0,
                            d_mk_emb.as_ptr(),
                            mk.w2_gpu.as_ptr(),
                            1.0,
                            step_logits_ptr,
                        )?;
                        refs.aot.argmax_with_val_fp16(
                            step_logits_ptr as *const c_void,
                            d_step_ids.as_mut_ptr() as *mut i32,
                            d_step_vals.as_mut_ptr() as *mut f32,
                            batch as i32,
                            vocab_local as i32,
                            refs.vocab_start as i32,
                            refs.stream.raw(),
                        )?;
                        refs.aot.vocab_row_lse_fp16(
                            step_logits_ptr as *const c_void,
                            d_step_lse_max.as_mut_ptr() as *mut f32,
                            d_step_lse_sum.as_mut_ptr() as *mut f32,
                            batch as i32,
                            vocab_local as i32,
                            refs.stream.raw(),
                        )?;
                        refs.runtime.memcpy_d2h_async(
                            bytemuck::cast_slice_mut(&mut h_step_ids),
                            d_step_ids.as_ptr(),
                            refs.stream,
                        )?;
                        refs.runtime.memcpy_d2h_async(
                            bytemuck::cast_slice_mut(&mut h_step_vals),
                            d_step_vals.as_ptr(),
                            refs.stream,
                        )?;
                        refs.runtime.memcpy_d2h_async(
                            bytemuck::cast_slice_mut(&mut h_step_lse_max),
                            d_step_lse_max.as_ptr(),
                            refs.stream,
                        )?;
                        refs.runtime.memcpy_d2h_async(
                            bytemuck::cast_slice_mut(&mut h_step_lse_sum),
                            d_step_lse_sum.as_ptr(),
                            refs.stream,
                        )?;
                    }
                    refs.stream.synchronize()?;

                    let step_local_u32: Vec<u32> =
                        h_step_ids.iter().map(|&id| id.max(0) as u32).collect();
                    let (step_ids, step_vals) = refs.tp_sync.merge_vocab_topk_batch(
                        refs.rank,
                        &step_local_u32,
                        &h_step_vals,
                        batch,
                        1,
                    );
                    let step_lz = refs.tp_sync.reduce_vocab_lse_batch(
                        refs.rank,
                        &h_step_lse_max,
                        &h_step_lse_sum,
                    );
                    for i in 0..batch {
                        let row = i * k_draft + j;
                        merged_ids[row] = step_ids[i];
                        merged_vals[row] = step_vals[i];
                        global_log_z[row] = step_lz[i];
                        prev_tokens[i] = step_ids[i];
                    }
                }
                Ok((merged_ids, merged_vals, global_log_z))
            } else {
                let d_out_ids = refs.arena.alloc_typed::<i32>(draft_rows)?;
                let d_out_vals = refs.arena.alloc_typed::<f32>(draft_rows)?;
                let d_lse_max = refs.arena.alloc_typed::<f32>(draft_rows)?;
                let d_lse_sum = refs.arena.alloc_typed::<f32>(draft_rows)?;

                let mut h_ids = vec![0i32; draft_rows];
                let mut h_vals = vec![0.0f32; draft_rows];
                let mut h_lse_max = vec![0.0f32; draft_rows];
                let mut h_lse_sum = vec![0.0f32; draft_rows];

                unsafe {
                    refs.aot.argmax_with_val_fp16(
                        d_logits.as_ptr(),
                        d_out_ids.as_mut_ptr() as *mut i32,
                        d_out_vals.as_mut_ptr() as *mut f32,
                        draft_rows as i32,
                        vocab_local as i32,
                        refs.vocab_start as i32,
                        refs.stream.raw(),
                    )?;
                    refs.aot.vocab_row_lse_fp16(
                        d_logits.as_ptr(),
                        d_lse_max.as_mut_ptr() as *mut f32,
                        d_lse_sum.as_mut_ptr() as *mut f32,
                        draft_rows as i32,
                        vocab_local as i32,
                        refs.stream.raw(),
                    )?;
                    refs.runtime.memcpy_d2h_async(
                        bytemuck::cast_slice_mut(&mut h_ids),
                        d_out_ids.as_ptr(),
                        refs.stream,
                    )?;
                    refs.runtime.memcpy_d2h_async(
                        bytemuck::cast_slice_mut(&mut h_vals),
                        d_out_vals.as_ptr(),
                        refs.stream,
                    )?;
                    refs.runtime.memcpy_d2h_async(
                        bytemuck::cast_slice_mut(&mut h_lse_max),
                        d_lse_max.as_ptr(),
                        refs.stream,
                    )?;
                    refs.runtime.memcpy_d2h_async(
                        bytemuck::cast_slice_mut(&mut h_lse_sum),
                        d_lse_sum.as_ptr(),
                        refs.stream,
                    )?;
                }
                refs.stream.synchronize()?;

                let local_u32: Vec<u32> = h_ids.iter().map(|&id| id.max(0) as u32).collect();
                let (merged_ids, merged_vals) = refs.tp_sync.merge_vocab_topk_batch(
                    refs.rank,
                    &local_u32,
                    &h_vals,
                    draft_rows,
                    1,
                );
                let global_log_z = refs
                    .tp_sync
                    .reduce_vocab_lse_batch(refs.rank, &h_lse_max, &h_lse_sum);
                Ok((merged_ids, merged_vals, global_log_z))
            }
        })(refs);
        refs.arena.restore(mark);
        let (merged_ids, merged_vals, global_log_z) = res?;

        let mut out = Vec::with_capacity(batch);
        for i in 0..batch {
            let mut toks = Vec::with_capacity(k_draft);
            let mut probs = Vec::with_capacity(k_draft);
            for j in 0..k_draft {
                let row = i * k_draft + j;
                let tok = merged_ids[row];
                let logit = merged_vals[row];
                let lz = global_log_z[row];
                let p = if logit.is_finite() && lz.is_finite() {
                    (logit - lz).exp().clamp(1e-4, 1.0)
                } else {
                    0.5
                };
                let conf = self.calibrated_confidence(p, j);
                if j > 0
                    && self.cfg.confidence_threshold > 0.0
                    && conf < self.cfg.confidence_threshold
                {
                    break;
                }
                toks.push(tok);
                probs.push(p);
            }
            out.push((toks, probs));
        }
        Ok(out)
    }

    /// Convenience wrapper returning only drafted token sequences for `Qwen38SpecDrafterGpu`.
    #[allow(clippy::too_many_arguments)]
    pub fn propose_after_step(
        &mut self,
        refs: &mut SpecRuntimeRefs<'_>,
        seq_slots: &[u32],
        anchor_tokens: &[u32],
        next_positions: &[u32],
        row_offsets: &[usize],
        committed_counts: &[usize],
        d_aux_hidden: *const c_void,
    ) -> Result<Vec<Vec<u32>>> {
        let with_probs = self.propose_with_probs(
            refs,
            seq_slots,
            anchor_tokens,
            next_positions,
            row_offsets,
            committed_counts,
            d_aux_hidden,
        )?;
        Ok(with_probs.into_iter().map(|(t, _)| t).collect())
    }
}

/* ========================================================================= */
/* Qwen38MtpGpuDrafter & Unified MtpGpuDrafter (`mtp.layers.0.*`, MTP3/MTP4) */
/* ========================================================================= */

