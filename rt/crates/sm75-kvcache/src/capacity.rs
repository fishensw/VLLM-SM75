//! Exact 4-pool GPU KV memory layout and `-1` auto-max capacity calculator
//! supporting ALL `SpecMode`s (`Off`, `Mtp`, `DFlash2`, `DSpark`) uniformly.

use sm75_core::{
    config::{
        DenseQuantMode, LayerAttnKind, LmHeadQuantMode, QsaIndexerDType, MAX_MUSE_SWA_RING_SLOTS,
        MUSE_SWA_RING_CAP,
    },
    KvCacheDType, KvPoolStats, ModelArch, ModelGeometry, QuantScheme, Result, Sm75Config,
    Sm75Error, SpecMode,
};

pub const DEFAULT_PAGE_SIZE: u32 = 16;

/// Real Qwen4 QSA Indexer compression ratio (`indexer_compress_ratio = 4`, mean-pool 4 raw K).
pub const QSA_INDEXER_COMPRESS_RATIO: u64 = 4;

/// Real DFlash2/DSpark draft SWA KV ring window length in tokens.
pub const DFLASH2_SLIDING_WINDOW_TOKENS: u64 = 2048;

/// Measured FP16 ViT/Vision encoder VRAM footprint per GPU when `vision_enabled == true`.
pub const VIT_FOOTPRINT_GIB: f64 = 0.96;

/// Minimum fraction of `available_kv_bytes_per_rank` preserved for paged KV (Pools 1 & 2)
/// when sizing Pool 3 L1 GPU checkpoint slots dynamically.
pub const POOL3_MIN_KV_HEADROOM_FRACTION: f64 = 0.75;

/// Default PLE dilated conv1d dilation (`QWEN4_PLE_CONV_DILATION = 3` in `qwen4_full.rs`).
pub const DEFAULT_PLE_CONV_DILATION: u64 = 3;

/// Default Pool 3 GPU checkpoint slot caps aligned with current `qwen35.rs` (`8`) and
/// `qwen4_full.rs` (`16`) GPU banks.
pub const DEFAULT_QWEN38_POOL3_SAFE_CAP: u32 = 8;
pub const DEFAULT_QWEN4_POOL3_SAFE_CAP: u32 = 16;

/// Default Pool 1A SWA-2048 L1 GPU checkpoint slot ceiling for Muse-Glimmer
/// (`8` slots × `41.21 MB/rank` ≈ `314 MiB/rank` at TP4; dynamically scaled down on tight VRAM).
pub const DEFAULT_MUSE_SWA_CKPT_MAX_SLOTS: u32 = 8;
/// Hard upper bound for `SM75_SWA_CKPT_MAX_SLOTS`.
pub const MAX_MUSE_SWA_CKPT_SLOTS: u32 = 64;

/// Unlocked dynamic Pool 3 L1 GPU checkpoint ceilings (for Wave W3 GPU bank expansion via
/// `resolve_pool3_ckpt_slots_for_budget`, preserving `>= 75%` KV headroom).
pub const DEFAULT_QWEN38_POOL3_DYNAMIC_CAP: u32 = 24;
pub const DEFAULT_QWEN4_POOL3_DYNAMIC_CAP: u32 = 64;

/// Under vLLM's uniform-block allocator, QSA MQA Indexer K pages (`16 KiB/page`) are padded
/// to `36 KiB/page` (NVFP4/FP8) or `72 KiB/page` (FP16) to align with uniform hybrid blocks.
pub const VLLM_UNIFORM_QSA_INDEXER_PAGE_NVFP4_FP8: u64 = 36 * 1024;
pub const VLLM_UNIFORM_QSA_INDEXER_PAGE_FP16: u64 = 72 * 1024;

#[derive(Debug, Clone)]
pub struct KvPoolLayout {
    pub page_size: u32,
    pub kv_heads_per_rank: u32,
    pub kv_head_replica_group: u32,
    pub num_attn_layers: u32,
    pub num_swa_layers: u32,
    pub sliding_window: u32,
    /// Physical SWA ring buffer capacity per sequence (e.g. `2064 = 2048 + 16` for Muse DFlash2-15 safety).
    /// Distinct from attention `sliding_window` (`2048`, `window_left = 2047`).
    pub swa_ring_cap: u32,
    pub swa_ring_slot_bytes_per_rank: u64,
    pub swa_ring_bytes_per_rank: u64,
    pub swa_layer_indices: Vec<u32>,
    pub global_attn_layer_indices: Vec<u32>,
    pub has_qsa_indexer: bool,
    pub qsa_indexer_dtype: QsaIndexerDType,
    pub main_layer_page_bytes: u64,
    pub main_all_layers_page_bytes: u64,
    pub indexer_layer_page_bytes: u64,
    pub indexer_all_layers_page_bytes: u64,
    pub decoupled_page_bytes: u64,
    pub vllm_uniform_page_bytes: u64,
    pub num_gdn_layers: u32,
    pub gdn_ssm_layer_bytes_per_rank: u64,
    pub gdn_conv_layer_bytes_per_rank: u64,
    pub gdn_slot_bytes_per_rank: u64,
    pub num_ple_layers: u32,
    pub ple_conv_layer_bytes_per_rank: u64,
    pub ple_slot_bytes_per_rank: u64,
    pub gdn_layer_indices: Vec<u32>,
    pub ple_layer_indices: Vec<u32>,
}

impl KvPoolLayout {
    pub fn compute(config: &Sm75Config, page_size: u32) -> Self {
        let g = config.geometry();
        let tp = config.topology.tp.max(1);
        let dcp = config.topology.dcp.max(1);
        let head_tp = (tp / dcp).max(1);
        let kv_heads_per_rank = (g.num_key_value_heads / head_tp).max(1);
        let kv_head_replica_group = config.topology.kv_head_replica_group(g.num_key_value_heads);

        // Pool 1A (SwaRing): fixed FP16 ring buffer for sliding-window layers (e.g. Muse 39L SWA-2048).
        let swa_layer_indices: Vec<u32> = (0..g.num_hidden_layers)
            .filter(|&l| g.is_sliding_layer(l as usize))
            .collect();
        let global_attn_layer_indices: Vec<u32> = (0..g.num_hidden_layers)
            .filter(|&l| {
                matches!(
                    g.layer_kind(l as usize),
                    LayerAttnKind::FullAttention | LayerAttnKind::QsaSparse
                )
            })
            .collect();
        let num_swa_layers = swa_layer_indices.len() as u32;
        let num_global_attn_layers = g.num_global_attn_layers() as u32;
        let sliding_window = if num_swa_layers > 0 {
            g.sliding_window.unwrap_or(0)
        } else {
            0
        };
        let swa_ring_cap = if num_swa_layers > 0 && sliding_window > 0 {
            if config.arch == ModelArch::MuseGlimmer15_30B {
                MUSE_SWA_RING_CAP.max(sliding_window)
            } else {
                sliding_window
            }
        } else {
            0
        };
        let kv_heads_local_tp = config.topology.local_kv_heads(g.num_key_value_heads);
        let swa_ring_slot_bytes_per_rank = if num_swa_layers > 0 && swa_ring_cap > 0 {
            (num_swa_layers as u64)
                * (swa_ring_cap as u64)
                * 2u64
                * (kv_heads_local_tp as u64)
                * (g.head_dim as u64)
                * 2u64 // Fixed FP16
        } else {
            0
        };
        let swa_seq_slots = config.max_num_seqs.clamp(1, MAX_MUSE_SWA_RING_SLOTS);
        let swa_ring_bytes_per_rank =
            swa_ring_slot_bytes_per_rank.saturating_mul(swa_seq_slots as u64);

        // Pool 1 / 1B (MainAttention): K + V for `page_size` tokens per rank-shard across global attention layers.
        let bytes_per_head_tok = config.kv_dtype.bytes_per_kv_head_token(g.head_dim) as u64;
        let main_layer_page_bytes =
            2u64 * (page_size as u64) * (kv_heads_per_rank as u64) * bytes_per_head_tok;
        let main_all_layers_page_bytes = main_layer_page_bytes * (num_global_attn_layers as u64);

        // Pool 2 (QsaIndexer): dtype-aware 1-head MQA compressed-4 K cache
        // (`comp_page_size = (page_size * dcp) / 4`):
        // - `Fp16`: `comp_page_size * qsa_indexer_dim * 2` (`1,024 / 2,048 / 4,096 B/layer` @ DCP 1/2/4)
        // - `Int8`: Page-Local SoA `comp_page_size * (qsa_indexer_dim + 4)` (`528 / 1,056 / 2,112 B/layer`)
        let has_qsa_indexer = g.qsa_indexer_heads > 0 && g.qsa_indexer_dim > 0;
        let qsa_indexer_dtype = if has_qsa_indexer {
            config.effective_qsa_indexer_dtype()
        } else {
            QsaIndexerDType::Fp16
        };
        let indexer_layer_page_bytes = if has_qsa_indexer {
            let comp_page_size =
                ((page_size as u64) * (dcp as u64) / QSA_INDEXER_COMPRESS_RATIO).max(1);
            qsa_indexer_dtype.bytes_per_compressed_page(comp_page_size, g.qsa_indexer_dim as u64)
        } else {
            0
        };
        let indexer_all_layers_page_bytes =
            indexer_layer_page_bytes * (num_global_attn_layers as u64);

        let decoupled_page_bytes = main_all_layers_page_bytes + indexer_all_layers_page_bytes;

        // Compare against vLLM's uniform-block KV cache allocator:
        let vllm_uniform_page_bytes = if has_qsa_indexer {
            let vllm_idx_layer = match config.kv_dtype {
                KvCacheDType::Fp16 => VLLM_UNIFORM_QSA_INDEXER_PAGE_FP16,
                KvCacheDType::Fp8 | KvCacheDType::Nvfp4 => VLLM_UNIFORM_QSA_INDEXER_PAGE_NVFP4_FP8,
            };
            (main_layer_page_bytes + vllm_idx_layer) * (num_global_attn_layers as u64)
        } else {
            // Hybrid GDN + Full Attention (Qwen3.8): vLLM uniform alignment rounds attention pages
            // up to 32 KiB-aligned hybrid page multiples when mixing 48 GDN + 16 Full layers.
            if g.num_gdn_layers > 0 && main_layer_page_bytes < 32 * 1024 {
                (main_layer_page_bytes + 4096) * (num_global_attn_layers as u64)
            } else {
                decoupled_page_bytes
            }
        };

        // Pool 3 (GdnRecurrent): per-slot FP16 conv state + FP32 SSM state across all GDN layers.
        let (gdn_conv_layer_bytes_per_rank, gdn_ssm_layer_bytes_per_rank, gdn_slot_bytes_per_rank) =
            compute_gdn_slot_breakdown(&g, tp);
        let gdn_layer_indices: Vec<u32> = if g.num_gdn_layers > 0 {
            (0..g.num_hidden_layers)
                .filter(|&l| !g.is_attention_layer(l))
                .take(g.num_gdn_layers as usize)
                .collect()
        } else {
            Vec::new()
        };

        // Pool 4 (AuxStateAndDraft): PLE dilated conv1d state per slot.
        // HF `ple_layer_ids` are 1-based (e.g. `[2]` -> 0-based layer `1`).
        let ple_layer_indices: Vec<u32> = if g.ple_conv_kernel_size > 1 {
            g.ple_layer_ids
                .iter()
                .map(|&id| id.saturating_sub(1))
                .collect()
        } else {
            Vec::new()
        };
        let num_ple_layers = ple_layer_indices.len() as u32;
        let ple_conv_layer_bytes_per_rank = if num_ple_layers > 0 {
            let hc_count = g.hc_count.max(1) as u64;
            let ple_state_len = ((g.ple_conv_kernel_size - 1) as u64) * DEFAULT_PLE_CONV_DILATION;
            // Matches `qwen4_full.rs`: `QWEN4_PLE_STATE_LEN (9) * QWEN4_HC_HIDDEN (2048 * 4) * 2 = 147,456 B`.
            ple_state_len * (g.ple_embed_dim as u64) * hc_count * 2
        } else {
            0
        };
        let ple_slot_bytes_per_rank = (num_ple_layers as u64) * ple_conv_layer_bytes_per_rank;

        Self {
            page_size,
            kv_heads_per_rank,
            kv_head_replica_group,
            num_attn_layers: num_global_attn_layers,
            num_swa_layers,
            sliding_window,
            swa_ring_cap,
            swa_ring_slot_bytes_per_rank,
            swa_ring_bytes_per_rank,
            swa_layer_indices,
            global_attn_layer_indices,
            has_qsa_indexer,
            qsa_indexer_dtype,
            main_layer_page_bytes,
            main_all_layers_page_bytes,
            indexer_layer_page_bytes,
            indexer_all_layers_page_bytes,
            decoupled_page_bytes,
            vllm_uniform_page_bytes,
            num_gdn_layers: g.num_gdn_layers,
            gdn_ssm_layer_bytes_per_rank,
            gdn_conv_layer_bytes_per_rank,
            gdn_slot_bytes_per_rank,
            num_ple_layers,
            ple_conv_layer_bytes_per_rank,
            ple_slot_bytes_per_rank,
            gdn_layer_indices,
            ple_layer_indices,
        }
    }
}

fn compute_gdn_slot_breakdown(g: &ModelGeometry, tp: u32) -> (u64, u64, u64) {
    if g.num_gdn_layers == 0 {
        return (0, 0, 0);
    }
    let hk = (g.linear_num_key_heads / tp).max(1) as u64;
    let hv = (g.linear_num_value_heads / tp).max(1) as u64;
    let dk = g.linear_key_head_dim as u64;
    let dv = g.linear_value_head_dim as u64;
    let conv_channels = 2 * hk * dk + hv * dv;
    let conv_hist = g.linear_conv_kernel_dim.saturating_sub(1) as u64;
    let conv_bytes = conv_channels * conv_hist * 2; // FP16
    let ssm_bytes = hv * dk * dv * 4; // FP32
    let total = (g.num_gdn_layers as u64) * (conv_bytes + ssm_bytes);
    (conv_bytes, ssm_bytes, total)
}

fn dflash_kv_ring_bytes_per_rank(config: &Sm75Config, g: &ModelGeometry) -> u64 {
    let seqs = config.max_num_seqs.max(1) as u64;
    let tp = config.topology.tp.max(1);
    let draft_kv_heads_local = match config.arch {
        ModelArch::MuseGlimmer15_30B => (8u32 / tp).max(1) as u64,
        ModelArch::Qwen4Moe35BA3B | ModelArch::Qwen38Dense27B => {
            (g.num_key_value_heads.clamp(1, 4) / tp).max(1) as u64
        }
    };
    // 5-layer DFlash2/DSpark SWA KV ring:
    // 5L * seqs * 2048 window * 2(K+V) * kv_heads_local * 128 dim * 2 B (FP16)
    // (= 20 MiB/rank for Qwen4 seqs=4 @ TP4; 40 MiB/rank for Muse seqs=4 @ TP4).
    5u64 * seqs * DFLASH2_SLIDING_WINDOW_TOKENS * 2 * draft_kv_heads_local * 128 * 2
}

fn compute_spec_draft_ring_bytes(config: &Sm75Config, g: &ModelGeometry) -> u64 {
    let seqs = config.max_num_seqs.max(1) as u64;
    match &config.spec_mode {
        SpecMode::Off => 0,
        SpecMode::Mtp { num_spec_tokens } => {
            // MTP auxiliary hidden + logit staging ring per active sequence.
            let k = (*num_spec_tokens).max(1) as u64;
            let mtp_layers = g.mtp_num_hidden_layers.max(1) as u64;
            seqs * mtp_layers * (k + 1) * (g.hidden_size as u64) * 2 * 4
        }
        SpecMode::DFlash2 { .. } => dflash_kv_ring_bytes_per_rank(config, g),
        SpecMode::DSpark { markov_rank, .. } => {
            // DSpark draft KV ring + low-rank Markov transition state buffer.
            let kv_ring = dflash_kv_ring_bytes_per_rank(config, g);
            let markov_buf =
                seqs * ((*markov_rank).max(64) as u64) * (g.hidden_size as u64) * 2;
            kv_ring + markov_buf
        }
    }
}

#[derive(Debug, Clone)]
pub struct KvCapacityPlan {
    pub page_size: u32,
    pub dcp_size: u32,
    pub layout: KvPoolLayout,
    pub pool1a_swa_seq_slots: u32,
    pub pool1a_swa_bytes_per_rank: u64,
    pub pool1a_swa_ckpt_slots: u32,
    pub pool1a_swa_ckpt_bytes_per_rank: u64,
    pub pool1_blocks: u64,
    pub pool1_bytes_per_rank: u64,
    pub pool2_blocks: u64,
    pub pool2_bytes_per_rank: u64,
    pub pool3_seq_slots: u32,
    pub pool3_ckpt_slots: u32,
    pub pool3_bytes_per_rank: u64,
    pub pool4_ple_slots: u32,
    pub pool4_draft_ring_bytes: u64,
    pub pool4_bytes_per_rank: u64,
    pub vllm_uniform_blocks: u64,
    pub stats: KvPoolStats,
}

/// Component-wise breakdown of per-rank non-KV runtime VRAM overhead (CUDA context,
/// cuBLAS/StaticArena workspace, CUDA Graph capture pools, NCCL communicators, P2P collective
/// scratch, and DCP staging buffers).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RuntimeVramOverheadBreakdown {
    pub cuda_context_bytes: u64,
    pub workspace_arena_bytes: u64,
    pub cuda_graph_pool_bytes: u64,
    pub nccl_bytes: u64,
    pub p2p_scratch_bytes: u64,
    pub dcp_staging_bytes: u64,
}

impl RuntimeVramOverheadBreakdown {
    #[inline]
    pub const fn total_bytes(&self) -> u64 {
        self.cuda_context_bytes
            .saturating_add(self.workspace_arena_bytes)
            .saturating_add(self.cuda_graph_pool_bytes)
            .saturating_add(self.nccl_bytes)
            .saturating_add(self.p2p_scratch_bytes)
            .saturating_add(self.dcp_staging_bytes)
    }
}

/// Compute component-wise per-rank runtime VRAM overhead accounting for:
/// - CUDA driver/runtime primary context (`268 MiB`)
/// - cuBLAS/cuBLASLt workspace + `StaticArena` (`384 MiB` on `>= 12 GiB` GPUs; `320 MiB` on `< 12 GiB`)
/// - Decode/speculative CUDA Graph capture pools (`128 MiB`, or `0 MiB` when CUDA Graph is disabled)
/// - NCCL communicator rings/channels (`0 MiB` @ TP1, `320 MiB` @ TP2/TP4, `512 MiB` @ TP8)
/// - P2P collective / AllReduce scratch (`0 MiB` @ TP1 or P2P DMA off, `72 MiB` @ TP2, `80 MiB` @ TP4, `135 MiB` @ TP8)
/// - DCP KV-sharding staging buffers (`0 MiB` @ DCP1, `48 MiB` @ DCP2, `72 MiB` @ DCP4)
///
/// Aligned with `sm75_core::hw::estimate_runtime_vram_overhead_bytes` on CUDA Graph / P2P
/// gating while remaining backward-compatible on `4x16 GiB` Tesla T10 (`~1.15-1.20 GiB/rank`),
/// reclaiming single-GPU (`TP1`) VRAM, and reserving real NCCL/P2P/DCP headroom at `TP8`.
pub fn estimate_runtime_vram_overhead_breakdown(
    cfg: &Sm75Config,
    vram_bytes_per_rank: u64,
) -> RuntimeVramOverheadBreakdown {
    const MIB: u64 = 1024 * 1024;
    const GIB_12: u64 = 12 * 1024 * 1024 * 1024;

    let tp = u64::from(cfg.topology.tp.max(1));
    let dcp = u64::from(cfg.topology.dcp.max(1));

    let cuda_context_mib = 268u64;
    let workspace_arena_mib = if vram_bytes_per_rank > 0 && vram_bytes_per_rank < GIB_12 {
        320u64
    } else {
        384u64
    };
    let cuda_graph_disabled = !cfg.enable_cuda_graph
        || cfg
            .effective_tuning
            .as_ref()
            .is_some_and(|e| e.disable_cuda_graph);
    let cuda_graph_pool_mib = if cuda_graph_disabled { 0u64 } else { 128u64 };

    // NCCL communicator buffers (~300-600 MiB at TP8, 0 at TP1).
    let nccl_mib = if tp <= 1 {
        0u64
    } else if tp <= 4 {
        320u64
    } else if tp <= 8 {
        320u64 + (tp - 4) * 48
    } else {
        512u64 + (tp - 8).saturating_mul(32)
    };

    // P2P collective / AllReduce scratch (~72-135 MiB across TP2..TP8, 0 at TP1 or P2P DMA off).
    let p2p_disabled = cfg
        .effective_tuning
        .as_ref()
        .is_some_and(|e| e.p2p_dma_mode == sm75_core::P2pDmaModePolicy::Off);
    let p2p_scratch_mib = if tp <= 1 || p2p_disabled {
        0u64
    } else if tp == 2 {
        72u64
    } else if tp <= 4 {
        80u64
    } else if tp <= 8 {
        80u64 + ((tp - 4) * 55) / 4
    } else {
        135u64 + (tp - 8).saturating_mul(8)
    };

    // DCP staging buffers (~48 MiB at DCP2, ~72 MiB at DCP4, 0 at DCP1).
    let dcp_staging_mib = if dcp <= 1 {
        0u64
    } else if dcp <= 2 {
        48u64
    } else if dcp <= 4 {
        72u64
    } else {
        72u64 + (dcp - 4).saturating_mul(12)
    };

    RuntimeVramOverheadBreakdown {
        cuda_context_bytes: cuda_context_mib * MIB,
        workspace_arena_bytes: workspace_arena_mib * MIB,
        cuda_graph_pool_bytes: cuda_graph_pool_mib * MIB,
        nccl_bytes: nccl_mib * MIB,
        p2p_scratch_bytes: p2p_scratch_mib * MIB,
        dcp_staging_bytes: dcp_staging_mib * MIB,
    }
}

/// Estimate total per-rank non-KV runtime VRAM overhead (bytes) for `cfg` on a GPU with
/// `vram_bytes_per_rank` bytes of VRAM.
pub fn estimate_runtime_vram_overhead_bytes(cfg: &Sm75Config, vram_bytes_per_rank: u64) -> u64 {
    estimate_runtime_vram_overhead_breakdown(cfg, vram_bytes_per_rank).total_bytes()
}

/// Estimate available per-rank GPU KV budget on a GPU of `total_gpu_mem_bytes`
/// (e.g. `16 GiB` on Tesla T10) accounting for exact model weights & runtime workspace.
/// Note: Qwen4's `19.1 GiB` PLE/Engram table lives in host-pinned RAM (`0 B` GPU VRAM).
pub fn estimate_available_kv_bytes_per_rank(config: &Sm75Config, total_gpu_mem_bytes: u64) -> u64 {
    let vit_resident = sm75_core::config::vision_residency_is_resident(config);
    estimate_available_kv_bytes_per_rank_with_vit_resident(
        config,
        total_gpu_mem_bytes,
        vit_resident,
    )
}

fn estimate_available_kv_bytes_per_rank_with_vit_resident(
    config: &Sm75Config,
    total_gpu_mem_bytes: u64,
    vit_resident: bool,
) -> u64 {
    let usable = ((total_gpu_mem_bytes as f64) * (config.gpu_memory_utilization as f64)) as u64;
    let tp = config.topology.tp.max(1) as u64;
    let gib = 1024.0 * 1024.0 * 1024.0;

    let vit_gib = if vit_resident {
        VIT_FOOTPRINT_GIB
    } else {
        0.0
    };

    let g = config.geometry();
    let weights_bytes_per_rank: u64 = match (config.arch, config.quant) {
        // Qwen4-35B-A3B: ~32.2B routed MoE experts are sharded by EP (`ep`) across experts AND
        // by TP (`tp / ep`) along `moe_intermediate_size`, so per-rank MoE weight footprint is
        // `total_moe / (ep * (tp / ep)) = total_moe / tp`; ~3.1B shared/GDN/QSA/embed sharded
        // by TP; ~0.96 GiB ViT FP16 when `vision_enabled`; 19.1 GiB PLE/Engram in host-pinned RAM (0 GPU bytes).
        (ModelArch::Qwen4Moe35BA3B, QuantScheme::Nvfp4Mixed) => {
            let moe_gib = 18.1 / (tp as f64);
            let dense_gib = 4.2 / (tp as f64);
            ((moe_gib + dense_gib + vit_gib) * gib) as u64
        }
        (ModelArch::Qwen4Moe35BA3B, QuantScheme::Fp8) => {
            let moe_gib = 31.2 / (tp as f64);
            let dense_gib = 5.4 / (tp as f64);
            ((moe_gib + dense_gib + vit_gib) * gib) as u64
        }
        // Qwen3.8-27B Dense: ~27B params sharded by TP.
        (ModelArch::Qwen38Dense27B, QuantScheme::Nvfp4Mixed) => {
            let dense_gib = 16.4 / (tp as f64);
            ((dense_gib + vit_gib) * gib) as u64
        }
        (ModelArch::Qwen38Dense27B, QuantScheme::Fp8) => {
            let dense_gib = 27.6 / (tp as f64);
            ((dense_gib + vit_gib) * gib) as u64
        }
        // Muse-Glimmer-1.5-30B NVFP4: ~15.5 GB decimal text weights / TP + ~25 MB per extra KV-head
        // replica group (TP4 -> 2, TP8 -> 4); Ephemeral Vision holds 0 GiB idle VRAM.
        (ModelArch::MuseGlimmer15_30B, QuantScheme::Nvfp4Mixed) => {
            let text_bytes = 15.5e9 / (tp as f64);
            let replica_group = config.topology.kv_head_replica_group(g.num_key_value_heads);
            let kv_replica_bytes = if replica_group > 1 {
                25.0e6 * ((replica_group - 1) as f64)
            } else {
                0.0
            };
            (text_bytes + kv_replica_bytes) as u64
        }
        // Reserved Phase 2 FP8 sizing (~30 GB decimal / TP); Ephemeral Vision holds 0 GiB idle VRAM.
        (ModelArch::MuseGlimmer15_30B, QuantScheme::Fp8) => {
            let text_bytes = 30.0e9 / (tp as f64);
            let replica_group = config.topology.kv_head_replica_group(g.num_key_value_heads);
            let kv_replica_bytes = if replica_group > 1 {
                25.0e6 * ((replica_group - 1) as f64)
            } else {
                0.0
            };
            (text_bytes + kv_replica_bytes) as u64
        }
    };

    // Account for incremental weight delta over quantized baseline (`int8-group128`, `w8a16`, `spec=off`).
    let tp_f = tp as f64;
    let dense_quant_delta_gib = match (config.arch, config.quant, config.dense_quant) {
        (_, _, DenseQuantMode::Int8Group128 | DenseQuantMode::W8A16) => 0.0,
        // Muse-Glimmer is 100% NVFP4/FP16 and ignores `dense_quant`.
        (ModelArch::MuseGlimmer15_30B, _, DenseQuantMode::Fp16) => 0.0,
        // Qwen4: 81 Hyper-Connection blocks are replicated per rank (+0.31 GiB/rank independent
        // of TP), whereas GDN+QSA+Shared FP16 vs int8+cuBLASLt shadow is ~0 GiB net.
        (ModelArch::Qwen4Moe35BA3B, _, DenseQuantMode::Fp16) => 0.31,
        // Qwen3.8 NVFP4-Mixed: only 48 GDN + 16 FullAttn (~7.214B params) switch to FP16 while
        // all 64 MLPs stay NVFP4 (~6.51 GiB total / TP).
        (ModelArch::Qwen38Dense27B, QuantScheme::Nvfp4Mixed, DenseQuantMode::Fp16) => 6.51 / tp_f,
        // Qwen3.8 FP8: native 1-byte Humming FP8_E4M3 linear execution (~6.88 GiB/GPU at TP=4)
        // with zero 2-byte FP16 dequant bloat (matches `tuning.rs` & live 4xT10 silicon).
        (ModelArch::Qwen38Dense27B, QuantScheme::Fp8, DenseQuantMode::Fp16) => 0.0,
    };
    let lm_head_delta_gib = match (config.arch, config.quant, config.lm_head_quant) {
        (_, _, LmHeadQuantMode::W8A16 | LmHeadQuantMode::Int8Group128) => 0.0,
        // Muse-Glimmer ignores `lm_head_quant`; Qwen3.8 NVFP4 keeps `lm_head` in NVFP4.
        (ModelArch::MuseGlimmer15_30B, _, LmHeadQuantMode::Fp16)
        | (ModelArch::Qwen38Dense27B, QuantScheme::Nvfp4Mixed, LmHeadQuantMode::Fp16) => 0.0,
        // Qwen4 (all quants) and Qwen3.8 FP8 dequantize `lm_head` to FP16.
        (ModelArch::Qwen4Moe35BA3B, _, LmHeadQuantMode::Fp16)
        | (ModelArch::Qwen38Dense27B, QuantScheme::Fp8, LmHeadQuantMode::Fp16) => {
            ((g.vocab_size as f64) * (g.hidden_size as f64)) / gib / tp_f
        }
    };
    let draft_weights_gib = match (&config.spec_mode, config.arch) {
        (SpecMode::Off, _) => 0.0,
        (SpecMode::Mtp { .. }, _) => 0.5 / tp_f,
        (SpecMode::DFlash2 { .. }, ModelArch::MuseGlimmer15_30B) => (1.87e9 / gib) / tp_f,
        (SpecMode::DFlash2 { .. }, _) => 1.2 / tp_f,
        (SpecMode::DSpark { .. }, _) => 1.5 / tp_f,
    };
    let extra_weights_bytes =
        ((dense_quant_delta_gib + lm_head_delta_gib + draft_weights_gib) * gib) as u64;

    // TP/DCP/NCCL/P2P/CUDA-Graph-aware runtime overhead per GPU rank.
    let runtime_overhead = estimate_runtime_vram_overhead_bytes(config, total_gpu_mem_bytes);
    usable.saturating_sub(
        weights_bytes_per_rank
            .saturating_add(extra_weights_bytes)
            .saturating_add(runtime_overhead),
    )
}

/// Active per-sequence Pool 3 GDN bytes accounting for `SpecMode` `(K + 1)` SSM state banks
/// (e.g. DFlash2-7 allocates 8x SSM slots per active sequence while conv state stays 1x).
fn compute_active_pool3_bytes_per_rank(
    config: &Sm75Config,
    layout: &KvPoolLayout,
    pool3_seq_slots: u32,
) -> u64 {
    let gdn_layers = layout.num_gdn_layers as u64;
    if gdn_layers == 0 {
        return 0;
    }
    let active_spec_slots = (config.spec_mode.num_draft_tokens() as u64).saturating_add(1);
    let conv_slot_bytes = gdn_layers.saturating_mul(layout.gdn_conv_layer_bytes_per_rank);
    let ssm_slot_bytes = gdn_layers.saturating_mul(layout.gdn_ssm_layer_bytes_per_rank);
    let active_slot_bytes = conv_slot_bytes.saturating_add(ssm_slot_bytes.saturating_mul(active_spec_slots));
    (pool3_seq_slots as u64).saturating_mul(active_slot_bytes)
}

fn cap_pool3_ckpt_slots_by_vram(
    target: u32,
    pool3_seq_slots: u32,
    active_pool3_bytes: u64,
    available_kv_bytes_per_rank: u64,
    layout: &KvPoolLayout,
    pool4_draft_ring_bytes: u64,
) -> u32 {
    if target == 0 {
        return 0;
    }
    let per_ckpt_slot_bytes = layout
        .gdn_slot_bytes_per_rank
        .saturating_add(layout.ple_slot_bytes_per_rank);
    if per_ckpt_slot_bytes == 0 {
        return target;
    }
    let max_fixed_bytes =
        ((available_kv_bytes_per_rank as f64) * (1.0 - POOL3_MIN_KV_HEADROOM_FRACTION)) as u64;
    let active_ple_bytes = (pool3_seq_slots as u64).saturating_mul(layout.ple_slot_bytes_per_rank);
    let base_fixed_bytes = active_pool3_bytes
        .saturating_add(active_ple_bytes)
        .saturating_add(pool4_draft_ring_bytes);
    let ckpt_budget = max_fixed_bytes.saturating_sub(base_fixed_bytes);
    let max_by_vram = (ckpt_budget / per_ckpt_slot_bytes).min(u32::MAX as u64) as u32;
    target.min(max_by_vram)
}

/// Default per-architecture GPU Pool 3 checkpoint slot ceiling matching live GPU banks
/// (`qwen35.rs` = `8`, `qwen4_full.rs` = `16`), overridable via `SM75_POOL3_MAX_SLOTS` (`0..=64`,
/// unified with `qwen4_full.rs` so `0` cleanly disables GPU Pool 3 checkpoints).
pub fn resolve_pool3_max_slots_for_arch(arch: ModelArch, env_override: Option<&str>) -> u32 {
    if arch == ModelArch::MuseGlimmer15_30B {
        return 0;
    }
    let default_cap = match arch {
        ModelArch::Qwen38Dense27B => DEFAULT_QWEN38_POOL3_SAFE_CAP,
        ModelArch::Qwen4Moe35BA3B => DEFAULT_QWEN4_POOL3_SAFE_CAP,
        ModelArch::MuseGlimmer15_30B => return 0,
    };
    env_override
        .and_then(|s| s.trim().parse::<u32>().ok())
        .map(|v| v.clamp(0, 64))
        .unwrap_or(default_cap)
}

/// Compute Pool 3 GPU checkpoint slot count bounded strictly by `resolve_pool3_max_slots_for_arch`
/// (honoring `enable_prefix_caching`, `config.effective_tuning`, and `config.tuning.pool3_max_slots`
/// before falling back to `SM75_POOL3_MAX_SLOTS`).
pub fn resolve_pool3_ckpt_slots(config: &Sm75Config, pool3_seq_slots: u32) -> u32 {
    let g = config.geometry();
    if g.num_gdn_layers == 0 || !config.enable_prefix_caching {
        return 0;
    }
    let arch_max = if let Some(ref eff) = config.effective_tuning {
        eff.pool3_max_slots.min(64)
    } else if let Some(explicit) = config.tuning.pool3_max_slots {
        explicit.min(64)
    } else {
        let env_val = std::env::var("SM75_POOL3_MAX_SLOTS").ok();
        resolve_pool3_max_slots_for_arch(config.arch, env_val.as_deref())
    };
    if arch_max == 0 {
        return 0;
    }
    let desired = pool3_seq_slots.saturating_mul(4);
    let min_slots = 8u32.min(arch_max);
    desired.clamp(min_slots, arch_max)
}

/// Dynamic Pool 3 L1 GPU checkpoint budget (`24` on Qwen3.8, `64` on Qwen4, overridable via
/// typed tuning or `SM75_POOL3_MAX_SLOTS` clamped to `0..=64`) reserving `>= 75%` of
/// `available_kv_bytes_per_rank` for paged KV (Pools 1 & 2).
pub fn resolve_pool3_ckpt_slots_for_budget(
    config: &Sm75Config,
    pool3_seq_slots: u32,
    available_kv_bytes_per_rank: u64,
    layout: &KvPoolLayout,
    pool4_draft_ring_bytes: u64,
) -> u32 {
    let g = config.geometry();
    if g.num_gdn_layers == 0 || !config.enable_prefix_caching {
        return 0;
    }
    let dynamic_default = match config.arch {
        ModelArch::Qwen38Dense27B => DEFAULT_QWEN38_POOL3_DYNAMIC_CAP,
        ModelArch::Qwen4Moe35BA3B => DEFAULT_QWEN4_POOL3_DYNAMIC_CAP,
        ModelArch::MuseGlimmer15_30B => return 0,
    };
    let arch_max = if let Some(explicit) = config.tuning.pool3_max_slots {
        explicit.min(64)
    } else {
        let env_val = std::env::var("SM75_POOL3_MAX_SLOTS").ok();
        env_val
            .as_deref()
            .and_then(|s| s.trim().parse::<u32>().ok())
            .map(|v| v.clamp(0, 64))
            .unwrap_or(dynamic_default)
    };
    if arch_max == 0 {
        return 0;
    }
    let desired = pool3_seq_slots.saturating_mul(4);
    let min_slots = 8u32.min(arch_max);
    let target = desired.clamp(min_slots, arch_max);
    let active_pool3_bytes = compute_active_pool3_bytes_per_rank(config, layout, pool3_seq_slots);
    cap_pool3_ckpt_slots_by_vram(
        target,
        pool3_seq_slots,
        active_pool3_bytes,
        available_kv_bytes_per_rank,
        layout,
        pool4_draft_ring_bytes,
    )
}

/// Resolve the Pool 1A SWA-2048 L1 GPU checkpoint slot cap from `enable_prefix_caching` and
/// optional `SM75_SWA_CKPT_MAX_SLOTS` override (`0..=64`, default `8`).
pub fn resolve_muse_swa_ckpt_max_slots_from_str(
    enable_prefix_caching: bool,
    env_override: Option<&str>,
) -> u32 {
    if !enable_prefix_caching {
        return 0;
    }
    env_override
        .and_then(|s| s.trim().parse::<u32>().ok())
        .map(|v| v.clamp(0, MAX_MUSE_SWA_CKPT_SLOTS))
        .unwrap_or(DEFAULT_MUSE_SWA_CKPT_MAX_SLOTS)
}

/// Returns `true` when PR #23 island-local Muse Radix SWA snapshot reuse is opted in,
/// which replaces GPU Pool 1A SWA checkpoint slots so GPU VRAM is not double-reserved.
#[inline]
fn is_muse_radix_swa_opt_in(config: &Sm75Config) -> bool {
    let effective_radix_slots = config
        .effective_tuning
        .as_ref()
        .map(|e| e.muse_radix_slots)
        .unwrap_or(config.muse_radix_slots)
        .max(config.muse_radix_slots);
    effective_radix_slots > 0
        && config.topology.dp == 1
        && !config.ssd_cache.is_enabled()
        && matches!(config.spec_mode, SpecMode::Off)
}

/// Resolve the Pool 1A SWA-2048 L1 GPU checkpoint slot cap for `config`.
pub fn resolve_muse_swa_ckpt_max_slots(config: &Sm75Config) -> u32 {
    if config.arch != ModelArch::MuseGlimmer15_30B || is_muse_radix_swa_opt_in(config) {
        return 0;
    }
    let prefix_on = config
        .effective_tuning
        .as_ref()
        .map(|e| e.enable_prefix_caching)
        .unwrap_or(config.enable_prefix_caching);
    let env_val = std::env::var("SM75_SWA_CKPT_MAX_SLOTS").ok();
    resolve_muse_swa_ckpt_max_slots_from_str(prefix_on, env_val.as_deref())
}

/// Compute VRAM-safe Pool 1A SWA-2048 L1 GPU checkpoint slot count for Muse-Glimmer:
/// `min(max_cap, vram_budget / swa_snapshot_bytes_per_rank)` while preserving `>= 75%` of
/// `free_vram_budget` (and at least `min_global_kv_bytes`) for Pool 1B Global paged KV so
/// 11 GiB GPUs and TP=1/2 deployments never OOM.
pub fn compute_muse_swa_ckpt_gpu_slots_for_budget(
    config: &Sm75Config,
    free_vram_budget: u64,
    swa_snapshot_bytes_per_rank: u64,
    min_global_kv_bytes: u64,
) -> u32 {
    if is_muse_radix_swa_opt_in(config) {
        return 0;
    }
    let max_cap = resolve_muse_swa_ckpt_max_slots(config);
    if max_cap == 0
        || swa_snapshot_bytes_per_rank == 0
        || free_vram_budget <= min_global_kv_bytes
    {
        return 0;
    }
    let pct_budget =
        ((free_vram_budget as f64) * (1.0 - POOL3_MIN_KV_HEADROOM_FRACTION)) as u64;
    let usable_budget = pct_budget.min(free_vram_budget.saturating_sub(min_global_kv_bytes));
    ((usable_budget / swa_snapshot_bytes_per_rank).min(max_cap as u64)) as u32
}

/// Exact `-1` auto-max capacity calculator working uniformly across
/// `SpecMode::Off`, `Mtp`, `DFlash2`, and `DSpark`.
pub fn compute_auto_capacity(
    config: &Sm75Config,
    available_kv_bytes_per_rank: u64,
    page_size: u32,
) -> Result<KvCapacityPlan> {
    if page_size == 0 || !page_size.is_power_of_two() {
        return Err(Sm75Error::InvalidConfig(format!(
            "KV page_size={page_size} must be a non-zero power of two"
        )));
    }
    let g = config.geometry();
    let layout = KvPoolLayout::compute(config, page_size);
    let dcp = config.topology.dcp.max(1);

    // Pool 1A: Fixed FP16 SWA ring buffer (e.g. Muse-Glimmer 39L ring_cap=2064, sliding_window=2048).
    let pool1a_swa_seq_slots = if layout.swa_ring_slot_bytes_per_rank > 0 {
        config.max_num_seqs.clamp(1, MAX_MUSE_SWA_RING_SLOTS)
    } else {
        0
    };
    let pool1a_swa_bytes_per_rank =
        (pool1a_swa_seq_slots as u64).saturating_mul(layout.swa_ring_slot_bytes_per_rank);

    // Pool 4: PLE dilated conv slots + speculative draft KV ring.
    let pool4_draft_ring_bytes = compute_spec_draft_ring_bytes(config, &g);

    // Pool 1A SWA Checkpoint Pool (Muse L1 GPU snapshots; VRAM-safe, never OOM on 11G / TP1/2).
    let swa_ckpt_free_budget = available_kv_bytes_per_rank
        .saturating_sub(pool1a_swa_bytes_per_rank)
        .saturating_sub(pool4_draft_ring_bytes);
    let mut pool1a_swa_ckpt_slots = if pool1a_swa_seq_slots > 0 {
        compute_muse_swa_ckpt_gpu_slots_for_budget(
            config,
            swa_ckpt_free_budget,
            layout.swa_ring_slot_bytes_per_rank,
            layout.decoupled_page_bytes.saturating_mul(4),
        )
    } else {
        0
    };
    let mut pool1a_swa_ckpt_bytes_per_rank =
        (pool1a_swa_ckpt_slots as u64).saturating_mul(layout.swa_ring_slot_bytes_per_rank);

    // Pool 3: active sequences (with SpecMode `(K+1)` SSM multiplier) + safe GPU checkpoint slots
    // matching live GPU bank caps (`8` / `16`), capped so >= 75% stays for paged KV Pools 1 & 2.
    let pool3_seq_slots = if layout.num_gdn_layers > 0 || layout.num_ple_layers > 0 {
        config.max_num_seqs.max(1)
    } else {
        0
    };
    let active_pool3_bytes = compute_active_pool3_bytes_per_rank(config, &layout, pool3_seq_slots);
    let safe_ckpt_target = resolve_pool3_ckpt_slots(config, pool3_seq_slots);
    let mut pool3_ckpt_slots = cap_pool3_ckpt_slots_by_vram(
        safe_ckpt_target,
        pool3_seq_slots,
        active_pool3_bytes,
        available_kv_bytes_per_rank
            .saturating_sub(pool1a_swa_bytes_per_rank)
            .saturating_sub(pool1a_swa_ckpt_bytes_per_rank),
        &layout,
        pool4_draft_ring_bytes,
    );

    // Gracefully scale down checkpoint slots if running inside a tiny synthetic test budget.
    let mut pool3_bytes_per_rank =
        active_pool3_bytes.saturating_add((pool3_ckpt_slots as u64) * layout.gdn_slot_bytes_per_rank);
    let mut pool4_ple_slots = if layout.ple_slot_bytes_per_rank > 0 {
        pool3_seq_slots + pool3_ckpt_slots
    } else {
        0
    };
    let mut pool4_bytes_per_rank =
        (pool4_ple_slots as u64) * layout.ple_slot_bytes_per_rank + pool4_draft_ring_bytes;

    while pool1a_swa_ckpt_slots > 0
        && pool1a_swa_bytes_per_rank
            + pool1a_swa_ckpt_bytes_per_rank
            + pool3_bytes_per_rank
            + pool4_bytes_per_rank
            + layout.decoupled_page_bytes * 4
            > available_kv_bytes_per_rank
    {
        pool1a_swa_ckpt_slots /= 2;
        pool1a_swa_ckpt_bytes_per_rank =
            (pool1a_swa_ckpt_slots as u64).saturating_mul(layout.swa_ring_slot_bytes_per_rank);
    }

    while pool3_ckpt_slots > 0
        && pool1a_swa_bytes_per_rank
            + pool1a_swa_ckpt_bytes_per_rank
            + pool3_bytes_per_rank
            + pool4_bytes_per_rank
            + layout.decoupled_page_bytes * 4
            > available_kv_bytes_per_rank
    {
        pool3_ckpt_slots /= 2;
        pool3_bytes_per_rank = active_pool3_bytes
            .saturating_add((pool3_ckpt_slots as u64) * layout.gdn_slot_bytes_per_rank);
        pool4_ple_slots = if layout.ple_slot_bytes_per_rank > 0 {
            pool3_seq_slots + pool3_ckpt_slots
        } else {
            0
        };
        pool4_bytes_per_rank =
            (pool4_ple_slots as u64) * layout.ple_slot_bytes_per_rank + pool4_draft_ring_bytes;
    }

    let fixed_bytes = pool1a_swa_bytes_per_rank
        .saturating_add(pool1a_swa_ckpt_bytes_per_rank)
        .saturating_add(pool3_bytes_per_rank)
        .saturating_add(pool4_bytes_per_rank);
    if available_kv_bytes_per_rank <= fixed_bytes + layout.decoupled_page_bytes {
        return Err(Sm75Error::OutOfKvBlocks(format!(
            "available_kv_bytes_per_rank ({available_kv_bytes_per_rank} B) insufficient for fixed pools ({fixed_bytes} B) + 1 page ({} B)",
            layout.decoupled_page_bytes
        )));
    }

    let paged_budget = available_kv_bytes_per_rank - fixed_bytes;
    let total_blocks = paged_budget / layout.decoupled_page_bytes;
    let pool1_blocks = total_blocks;
    let pool1_bytes_per_rank = pool1_blocks * layout.main_all_layers_page_bytes;
    let pool2_blocks = if layout.has_qsa_indexer {
        total_blocks
    } else {
        0
    };
    let pool2_bytes_per_rank = pool2_blocks * layout.indexer_all_layers_page_bytes;

    // Reclaimed padding calculation vs vLLM uniform-block KV cache on the exact same paged budget!
    let vllm_uniform_blocks = if layout.vllm_uniform_page_bytes > 0 {
        paged_budget / layout.vllm_uniform_page_bytes
    } else {
        total_blocks
    };
    let extra_blocks = total_blocks.saturating_sub(vllm_uniform_blocks);
    let padding_reclaimed_bytes_per_rank = extra_blocks * layout.decoupled_page_bytes;

    let logical_page_size = page_size.saturating_mul(dcp.max(1));
    let tokens_per_logical_block = logical_page_size as u64;
    let total_gpu_kv_tokens = total_blocks * tokens_per_logical_block;

    // Exact `-1` auto-max model length across ALL SpecModes (Off / MTP / DFlash2 / DSpark)!
    let effective_max_model_len = if config.max_model_len <= 0 {
        let cap = (total_gpu_kv_tokens.min(g.max_position_embeddings as u64)) as u32;
        let align = logical_page_size.max(1);
        let aligned = (cap / align) * align;
        aligned.max(logical_page_size)
    } else {
        (config.max_model_len as u32).min(g.max_position_embeddings)
    };

    let max_concurrency_ratio = if effective_max_model_len > 0 {
        (total_gpu_kv_tokens as f64) / (effective_max_model_len as f64)
    } else {
        0.0
    };

    let gpu_kv_bytes_per_rank = pool1a_swa_bytes_per_rank
        + pool1a_swa_ckpt_bytes_per_rank
        + pool1_bytes_per_rank
        + pool2_bytes_per_rank
        + pool3_bytes_per_rank
        + pool4_bytes_per_rank;
    let cpu_kv_bytes = if config.cpu_kv_offload_gib > 0.0 {
        let dp = config.topology.dp.max(1) as f64;
        ((config.cpu_kv_offload_gib as f64) * 1024.0 * 1024.0 * 1024.0 / dp) as u64
    } else {
        0
    };
    let stats = KvPoolStats {
        total_blocks,
        used_blocks: 0,
        page_size: logical_page_size,
        gpu_kv_bytes_per_rank,
        cpu_kv_bytes,
        effective_max_model_len,
        total_gpu_kv_tokens,
        max_concurrency_ratio,
        padding_reclaimed_bytes_per_rank,
        prefix_hit_tokens: 0,
        prefix_query_tokens: 0,
        cpu_to_gpu_bytes: 0,
        gpu_to_cpu_bytes: 0,
        preemptions: 0,
    };

    Ok(KvCapacityPlan {
        page_size,
        dcp_size: dcp,
        layout,
        pool1a_swa_seq_slots,
        pool1a_swa_bytes_per_rank,
        pool1a_swa_ckpt_slots,
        pool1a_swa_ckpt_bytes_per_rank,
        pool1_blocks,
        pool1_bytes_per_rank,
        pool2_blocks,
        pool2_bytes_per_rank,
        pool3_seq_slots,
        pool3_ckpt_slots,
        pool3_bytes_per_rank,
        pool4_ple_slots,
        pool4_draft_ring_bytes,
        pool4_bytes_per_rank,
        vllm_uniform_blocks,
        stats,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use sm75_core::ParallelTopology;

    #[test]
    fn qwen4_moe_weight_sharding_scales_by_tp_for_both_pure_tp_and_ep() {
        let t10_mem = 16u64 * 1024 * 1024 * 1024;
        let gib = 1024.0 * 1024.0 * 1024.0;

        for (quant, kv_dtype, min_expected_gib) in [
            (QuantScheme::Nvfp4Mixed, KvCacheDType::Nvfp4, 9.5),
            (QuantScheme::Fp8, KvCacheDType::Fp8, 7.7),
        ] {
            let mut cfg_tp8_ep1 = Sm75Config {
                arch: ModelArch::Qwen4Moe35BA3B,
                quant,
                kv_dtype,
                max_model_len: -1,
                topology: ParallelTopology {
                    tp: 8,
                    ep: 1,
                    dcp: 4,
                    dp: 1,
                },
                ..Default::default()
            };
            cfg_tp8_ep1.normalize_and_validate().unwrap();

            let mut cfg_tp8_ep8 = cfg_tp8_ep1.clone();
            cfg_tp8_ep8.topology.ep = 8;
            cfg_tp8_ep8.normalize_and_validate().unwrap();

            let avail_ep1 = estimate_available_kv_bytes_per_rank(&cfg_tp8_ep1, t10_mem);
            let avail_ep8 = estimate_available_kv_bytes_per_rank(&cfg_tp8_ep8, t10_mem);
            assert_eq!(
                avail_ep1, avail_ep8,
                "Qwen4 ({quant:?}) tp=8/ep=1 must match tp=8/ep=8 per-rank KV budget"
            );
            let avail_gib = (avail_ep1 as f64) / gib;
            assert!(
                avail_gib >= min_expected_gib,
                "Qwen4 ({quant:?}) tp=8/ep=1 expected >= {min_expected_gib} GiB KV, got {avail_gib:.3} GiB"
            );

            let plan = compute_auto_capacity(&cfg_tp8_ep1, avail_ep1, DEFAULT_PAGE_SIZE).unwrap();
            assert!(plan.pool1_blocks > 10_000);
        }

        // Qwen4-NVFP4 pure TP2/EP1 fits cleanly on 16 GiB Tesla T10 with > 1 GiB/rank KV budget.
        let mut cfg_tp2_ep1 = Sm75Config {
            arch: ModelArch::Qwen4Moe35BA3B,
            quant: QuantScheme::Nvfp4Mixed,
            kv_dtype: KvCacheDType::Nvfp4,
            max_model_len: -1,
            topology: ParallelTopology {
                tp: 2,
                ep: 1,
                dcp: 1,
                dp: 1,
            },
            ..Default::default()
        };
        cfg_tp2_ep1.normalize_and_validate().unwrap();
        let avail_tp2 = estimate_available_kv_bytes_per_rank(&cfg_tp2_ep1, t10_mem);
        let avail_tp2_gib = (avail_tp2 as f64) / gib;
        assert!(
            avail_tp2_gib > 1.0,
            "Qwen4-NVFP4 tp=2/ep=1 must have > 1.0 GiB KV on 16 GiB T10, got {avail_tp2_gib:.3} GiB"
        );
        let plan_tp2 = compute_auto_capacity(&cfg_tp2_ep1, avail_tp2, DEFAULT_PAGE_SIZE).unwrap();
        assert!(plan_tp2.pool1_blocks > 1_000);
    }

    #[test]
    fn pool3_ckpt_slots_keeps_safe_arch_caps_and_exposes_dynamic_75pct_budget() {
        assert_eq!(
            resolve_pool3_max_slots_for_arch(ModelArch::Qwen38Dense27B, None),
            8
        );
        assert_eq!(
            resolve_pool3_max_slots_for_arch(ModelArch::Qwen4Moe35BA3B, None),
            16
        );
        assert_eq!(
            resolve_pool3_max_slots_for_arch(ModelArch::Qwen38Dense27B, Some("0")),
            0
        );
        assert_eq!(
            resolve_pool3_max_slots_for_arch(ModelArch::Qwen4Moe35BA3B, Some("0")),
            0
        );
        assert_eq!(
            resolve_pool3_max_slots_for_arch(ModelArch::Qwen4Moe35BA3B, Some("128")),
            64
        );
        assert_eq!(
            resolve_pool3_max_slots_for_arch(ModelArch::Qwen38Dense27B, Some("12")),
            12
        );
        let mut cfg_no_prefix = Sm75Config::default();
        cfg_no_prefix.enable_prefix_caching = false;
        assert_eq!(resolve_pool3_ckpt_slots(&cfg_no_prefix, 4), 0);

        let t10_mem = 16u64 * 1024 * 1024 * 1024;
        let gib = 1024.0 * 1024.0 * 1024.0;
        let mut q38 = Sm75Config {
            arch: ModelArch::Qwen38Dense27B,
            quant: QuantScheme::Fp8,
            dense_quant: DenseQuantMode::Int8Group128,
            lm_head_quant: LmHeadQuantMode::W8A16,
            kv_dtype: KvCacheDType::Fp8,
            max_num_seqs: 8,
            topology: ParallelTopology {
                tp: 4,
                ep: 1,
                dcp: 1,
                dp: 1,
            },
            ..Default::default()
        };
        q38.normalize_and_validate().unwrap();
        assert_eq!(resolve_pool3_ckpt_slots(&q38, 8), 8);
        let q38_avail = estimate_available_kv_bytes_per_rank(&q38, t10_mem);
        let q38_layout = KvPoolLayout::compute(&q38, DEFAULT_PAGE_SIZE);
        let q38_plan = compute_auto_capacity(&q38, q38_avail, DEFAULT_PAGE_SIZE).unwrap();
        assert_eq!(q38_plan.pool3_ckpt_slots, 8);
        assert_eq!(
            resolve_pool3_ckpt_slots_for_budget(&q38, 8, q38_avail, &q38_layout, 0),
            24
        );
        assert!(
            (q38_plan.pool1_bytes_per_rank + q38_plan.pool2_bytes_per_rank) as f64
                >= (q38_avail as f64) * 0.74
        );

        // Qwen3.8 NVFP4-Mixed with default FP16/FP16 gets ~7.52 GiB/rank KV & full Pool 3 slots.
        let mut q38_nvfp4 = Sm75Config {
            arch: ModelArch::Qwen38Dense27B,
            quant: QuantScheme::Nvfp4Mixed,
            kv_dtype: KvCacheDType::Fp8,
            max_num_seqs: 8,
            topology: ParallelTopology {
                tp: 4,
                ep: 1,
                dcp: 1,
                dp: 1,
            },
            ..Default::default()
        };
        q38_nvfp4.normalize_and_validate().unwrap();
        assert_eq!(q38_nvfp4.dense_quant, DenseQuantMode::Fp16);
        assert_eq!(q38_nvfp4.lm_head_quant, LmHeadQuantMode::Fp16);
        let q38_nvfp4_avail = estimate_available_kv_bytes_per_rank(&q38_nvfp4, t10_mem);
        let q38_nvfp4_gib = (q38_nvfp4_avail as f64) / gib;
        assert!(
            (7.50..=7.55).contains(&q38_nvfp4_gib),
            "Qwen3.8 NVFP4 TP4 default FP16 expected ~7.52 GiB KV, got {q38_nvfp4_gib:.3} GiB"
        );
        let q38_nvfp4_layout = KvPoolLayout::compute(&q38_nvfp4, DEFAULT_PAGE_SIZE);
        let q38_nvfp4_plan =
            compute_auto_capacity(&q38_nvfp4, q38_nvfp4_avail, DEFAULT_PAGE_SIZE).unwrap();
        assert_eq!(q38_nvfp4_plan.pool3_ckpt_slots, 8);
        assert_eq!(
            resolve_pool3_ckpt_slots_for_budget(
                &q38_nvfp4,
                8,
                q38_nvfp4_avail,
                &q38_nvfp4_layout,
                0,
            ),
            24
        );

        let mut q4 = Sm75Config {
            arch: ModelArch::Qwen4Moe35BA3B,
            quant: QuantScheme::Nvfp4Mixed,
            kv_dtype: KvCacheDType::Fp8,
            max_num_seqs: 8,
            topology: ParallelTopology::auto_for_gpus(4, ModelArch::Qwen4Moe35BA3B, false),
            ..Default::default()
        };
        q4.normalize_and_validate().unwrap();
        assert_eq!(resolve_pool3_ckpt_slots(&q4, 8), 16);
        assert_eq!(resolve_pool3_ckpt_slots(&q4, 4), 16);
        let q4_avail = estimate_available_kv_bytes_per_rank(&q4, t10_mem);
        let q4_layout = KvPoolLayout::compute(&q4, DEFAULT_PAGE_SIZE);
        assert_eq!(
            resolve_pool3_ckpt_slots_for_budget(&q4, 8, q4_avail, &q4_layout, 0),
            32
        );
        assert_eq!(
            resolve_pool3_ckpt_slots_for_budget(&q4, 16, q4_avail, &q4_layout, 0),
            64
        );

        // Tight TP2 NVFP4 budget caps Pool 3 ckpt slots so >= 75% stays for paged KV.
        let mut q4_tp2 = Sm75Config {
            arch: ModelArch::Qwen4Moe35BA3B,
            quant: QuantScheme::Nvfp4Mixed,
            kv_dtype: KvCacheDType::Nvfp4,
            max_num_seqs: 4,
            topology: ParallelTopology {
                tp: 2,
                ep: 1,
                dcp: 1,
                dp: 1,
            },
            ..Default::default()
        };
        q4_tp2.normalize_and_validate().unwrap();
        let avail_tp2_res =
            estimate_available_kv_bytes_per_rank_with_vit_resident(&q4_tp2, t10_mem, true);
        let plan_tp2_res =
            compute_auto_capacity(&q4_tp2, avail_tp2_res, DEFAULT_PAGE_SIZE).unwrap();
        assert_eq!(plan_tp2_res.pool3_ckpt_slots, 0);
        assert!(
            (plan_tp2_res.pool3_bytes_per_rank + plan_tp2_res.pool4_bytes_per_rank)
                <= (avail_tp2_res / 4)
        );
        // Ephemeral vision reclaims +0.96 GiB/GPU -> 8 Pool 3 ckpt slots on the same TP2 card
        // under default FP16/FP16 (~1.55 GiB KV budget).
        let avail_tp2_eph =
            estimate_available_kv_bytes_per_rank_with_vit_resident(&q4_tp2, t10_mem, false);
        let plan_tp2_eph =
            compute_auto_capacity(&q4_tp2, avail_tp2_eph, DEFAULT_PAGE_SIZE).unwrap();
        assert_eq!(plan_tp2_eph.pool3_ckpt_slots, 8);
        assert!(
            (plan_tp2_eph.pool3_bytes_per_rank + plan_tp2_eph.pool4_bytes_per_rank)
                <= (avail_tp2_eph / 4)
        );
    }

    #[test]
    fn qsa_indexer_compressed4_vit_footprint_dflash2_ring_ple_and_spec_ssm_are_exact() {
        let t10_mem = 16u64 * 1024 * 1024 * 1024;
        let gib = 1024.0 * 1024.0 * 1024.0;

        for (dcp, expected_layer_bytes) in [(1u32, 1024u64), (2u32, 2048u64), (4u32, 4096u64)] {
            let cfg = Sm75Config {
                arch: ModelArch::Qwen4Moe35BA3B,
                topology: ParallelTopology {
                    tp: 8,
                    ep: 1,
                    dcp,
                    dp: 1,
                },
                ..Default::default()
            };
            let layout = KvPoolLayout::compute(&cfg, DEFAULT_PAGE_SIZE);
            assert_eq!(layout.indexer_layer_page_bytes, expected_layer_bytes);
            assert_eq!(layout.indexer_all_layers_page_bytes, expected_layer_bytes * 10);
            // Pool 4 PLE conv state matches `qwen4_full.rs`: 9 * (2048 * 4) * 2 = 147,456 B.
            assert_eq!(layout.ple_slot_bytes_per_rank, 147_456);
        }

        // Pool 2 INT8 Page-Local SoA (`132 B/block`, 16B aligned): exact 528 / 1,056 / 2,112 B/layer.
        for (dcp, expected_int8_layer_bytes) in [(1u32, 528u64), (2u32, 1056u64), (4u32, 2112u64)]
        {
            let cfg = Sm75Config {
                arch: ModelArch::Qwen4Moe35BA3B,
                qsa_indexer_dtype: QsaIndexerDType::Int8,
                topology: ParallelTopology {
                    tp: 8,
                    ep: 1,
                    dcp,
                    dp: 1,
                },
                ..Default::default()
            };
            let layout = KvPoolLayout::compute(&cfg, DEFAULT_PAGE_SIZE);
            assert_eq!(layout.qsa_indexer_dtype, QsaIndexerDType::Int8);
            assert_eq!(layout.indexer_layer_page_bytes, expected_int8_layer_bytes);
            assert_eq!(
                layout.indexer_all_layers_page_bytes,
                expected_int8_layer_bytes * 10
            );
            assert_eq!(layout.indexer_layer_page_bytes % 16, 0);
        }

        // Qwen4 TP4/DCP2 decoupled page savings: FP8 KV 102,400 -> 92,480 B; NVFP4 KV 66,560 -> 56,640 B.
        for (kv_dtype, exp_fp16, exp_int8) in [
            (KvCacheDType::Fp8, 102_400u64, 92_480u64),
            (KvCacheDType::Nvfp4, 66_560u64, 56_640u64),
        ] {
            let fp16_cfg = Sm75Config {
                arch: ModelArch::Qwen4Moe35BA3B,
                kv_dtype,
                qsa_indexer_dtype: QsaIndexerDType::Fp16,
                topology: ParallelTopology {
                    tp: 4,
                    ep: 4,
                    dcp: 2,
                    dp: 1,
                },
                ..Default::default()
            };
            let mut int8_cfg = fp16_cfg.clone();
            int8_cfg.qsa_indexer_dtype = QsaIndexerDType::Int8;
            assert_eq!(
                KvPoolLayout::compute(&fp16_cfg, DEFAULT_PAGE_SIZE).decoupled_page_bytes,
                exp_fp16
            );
            assert_eq!(
                KvPoolLayout::compute(&int8_cfg, DEFAULT_PAGE_SIZE).decoupled_page_bytes,
                exp_int8
            );
        }

        // ViT footprint is 0.96 GiB ONLY when vision_enabled=true AND SM75_VISION is resident/eager;
        // default unset/ephemeral and off modes hold 0.0 GiB idle VRAM.
        let cfg_on = Sm75Config {
            arch: ModelArch::Qwen4Moe35BA3B,
            quant: QuantScheme::Nvfp4Mixed,
            vision_enabled: true,
            topology: ParallelTopology::auto_for_gpus(4, ModelArch::Qwen4Moe35BA3B, false),
            ..Default::default()
        };
        let mut cfg_off = cfg_on.clone();
        cfg_off.vision_enabled = false;
        let is_res = sm75_core::config::vision_residency_is_resident_value;
        assert!(is_res(&cfg_on, Some("resident")));
        assert!(is_res(&cfg_on, Some("eager")));
        assert!(!is_res(&cfg_on, Some("ephemeral")));
        assert!(!is_res(&cfg_on, None));
        assert!(!is_res(&cfg_on, Some("off")));
        assert!(!is_res(&cfg_off, Some("resident")));

        let avail_resident = estimate_available_kv_bytes_per_rank_with_vit_resident(
            &cfg_on,
            t10_mem,
            is_res(&cfg_on, Some("resident")),
        );
        let avail_ephemeral = estimate_available_kv_bytes_per_rank_with_vit_resident(
            &cfg_on,
            t10_mem,
            is_res(&cfg_on, Some("ephemeral")),
        );
        let avail_unset = estimate_available_kv_bytes_per_rank_with_vit_resident(
            &cfg_on,
            t10_mem,
            is_res(&cfg_on, None),
        );
        let avail_off = estimate_available_kv_bytes_per_rank_with_vit_resident(
            &cfg_off,
            t10_mem,
            is_res(&cfg_off, Some("resident")),
        );
        assert_eq!(avail_ephemeral, avail_unset);
        assert_eq!(avail_ephemeral, avail_off);
        let diff_gib = (avail_ephemeral.saturating_sub(avail_resident) as f64) / gib;
        assert!((diff_gib - 0.96).abs() < 1e-4, "expected +0.96 GiB, got {diff_gib:.6}");

        // DFlash2 ring matches 5L * seqs * 2048 * 2(K+V) * kv_heads_local * 128 * 2 B.
        for (tp, expected_bytes) in [(1u32, 40 * 1024 * 1024u64), (4u32, 20 * 1024 * 1024u64)] {
            let cfg_df = Sm75Config {
                arch: ModelArch::Qwen4Moe35BA3B,
                max_num_seqs: 4,
                spec_mode: SpecMode::DFlash2 {
                    draft_model_path: "/models/dflash2".to_string(),
                    num_spec_tokens: 7,
                    block_size: 8,
                },
                topology: ParallelTopology {
                    tp,
                    ep: 1,
                    dcp: 1,
                    dp: 1,
                },
                ..Default::default()
            };
            let g = cfg_df.geometry();
            assert_eq!(compute_spec_draft_ring_bytes(&cfg_df, &g), expected_bytes);
        }

        // SpecMode active Pool 3 SSM scales by (K+1) (DFlash2-7 = 8x), checkpoints stay 1x.
        let cfg_spec = Sm75Config {
            arch: ModelArch::Qwen4Moe35BA3B,
            max_num_seqs: 4,
            spec_mode: SpecMode::DFlash2 {
                draft_model_path: "/models/dflash2".to_string(),
                num_spec_tokens: 7,
                block_size: 8,
            },
            topology: ParallelTopology::auto_for_gpus(4, ModelArch::Qwen4Moe35BA3B, false),
            ..Default::default()
        };
        let layout_spec = KvPoolLayout::compute(&cfg_spec, DEFAULT_PAGE_SIZE);
        let active_off = compute_active_pool3_bytes_per_rank(&cfg_on, &layout_spec, 4);
        let active_df7 = compute_active_pool3_bytes_per_rank(&cfg_spec, &layout_spec, 4);
        let ssm_all = (layout_spec.num_gdn_layers as u64) * layout_spec.gdn_ssm_layer_bytes_per_rank;
        assert_eq!(active_df7 - active_off, 4 * 7 * ssm_all);
    }

    #[test]
    fn budget_factors_dense_quant_lm_head_draft_weights_and_dp_cpu_kv() {
        let t10_mem = 16u64 * 1024 * 1024 * 1024;
        let gib = 1024.0 * 1024.0 * 1024.0;
        let base = Sm75Config {
            arch: ModelArch::Qwen4Moe35BA3B,
            quant: QuantScheme::Nvfp4Mixed,
            cpu_kv_offload_gib: 16.0,
            topology: ParallelTopology {
                tp: 4,
                ep: 4,
                dcp: 2,
                dp: 2,
            },
            ..Default::default()
        };
        assert_eq!(base.dense_quant, DenseQuantMode::Fp16);
        assert_eq!(base.lm_head_quant, LmHeadQuantMode::Fp16);

        let mut int8_dense = base.clone();
        int8_dense.dense_quant = DenseQuantMode::Int8Group128;
        let mut w8a16_lm = base.clone();
        w8a16_lm.lm_head_quant = LmHeadQuantMode::W8A16;
        let mut dflash = base.clone();
        dflash.spec_mode = SpecMode::DFlash2 {
            draft_model_path: "/models/dflash2".to_string(),
            num_spec_tokens: 7,
            block_size: 8,
        };

        let avail_base = estimate_available_kv_bytes_per_rank(&base, t10_mem);
        let avail_int8_dense = estimate_available_kv_bytes_per_rank(&int8_dense, t10_mem);
        let avail_w8a16_lm = estimate_available_kv_bytes_per_rank(&w8a16_lm, t10_mem);
        let avail_draft = estimate_available_kv_bytes_per_rank(&dflash, t10_mem);
        // Opt-in INT8 dense (+0.31 GiB/rank HC delta) and W8A16 lm_head free more KV VRAM than default FP16.
        assert!(avail_int8_dense > avail_base);
        let dense_reclaimed_gib = (avail_int8_dense.saturating_sub(avail_base) as f64) / gib;
        assert!(
            (dense_reclaimed_gib - 0.31).abs() < 1e-3,
            "Qwen4 dense delta should be 0.31 GiB/rank, got {dense_reclaimed_gib:.4}"
        );
        assert!(avail_w8a16_lm > avail_base);
        assert!(avail_draft < avail_base);

        // Muse-Glimmer completely ignores dense_quant & lm_head_quant (0.0 GiB delta).
        let muse_fp16 = Sm75Config {
            arch: ModelArch::MuseGlimmer15_30B,
            quant: QuantScheme::Nvfp4Mixed,
            topology: ParallelTopology::auto_for_gpus(4, ModelArch::MuseGlimmer15_30B, false),
            ..Default::default()
        };
        let mut muse_int8 = muse_fp16.clone();
        muse_int8.dense_quant = DenseQuantMode::Int8Group128;
        muse_int8.lm_head_quant = LmHeadQuantMode::W8A16;
        assert_eq!(
            estimate_available_kv_bytes_per_rank(&muse_fp16, t10_mem),
            estimate_available_kv_bytes_per_rank(&muse_int8, t10_mem)
        );

        // Qwen3.8 NVFP4-Mixed keeps lm_head in NVFP4 (0.0 delta) and shifts only 6.51/tp for dense.
        let q38_nv_fp16 = Sm75Config {
            arch: ModelArch::Qwen38Dense27B,
            quant: QuantScheme::Nvfp4Mixed,
            topology: ParallelTopology::auto_for_gpus(4, ModelArch::Qwen38Dense27B, false),
            ..Default::default()
        };
        let mut q38_nv_w8_lm = q38_nv_fp16.clone();
        q38_nv_w8_lm.lm_head_quant = LmHeadQuantMode::W8A16;
        assert_eq!(
            estimate_available_kv_bytes_per_rank(&q38_nv_fp16, t10_mem),
            estimate_available_kv_bytes_per_rank(&q38_nv_w8_lm, t10_mem)
        );
        let mut q38_nv_int8_dense = q38_nv_fp16.clone();
        q38_nv_int8_dense.dense_quant = DenseQuantMode::Int8Group128;
        let q38_nv_delta_gib = (estimate_available_kv_bytes_per_rank(&q38_nv_int8_dense, t10_mem)
            .saturating_sub(estimate_available_kv_bytes_per_rank(&q38_nv_fp16, t10_mem))
            as f64)
            / gib;
        assert!(
            (q38_nv_delta_gib - 6.51 / 4.0).abs() < 1e-3,
            "Qwen3.8 NVFP4 TP4 dense delta expected 1.6275 GiB, got {q38_nv_delta_gib:.4}"
        );

        // cpu_kv_bytes is divided cleanly by dp=2 so Sm75Engine::kv_stats() sums back to 16 GiB.
        let plan = compute_auto_capacity(&base, avail_base, DEFAULT_PAGE_SIZE).unwrap();
        assert_eq!(plan.stats.cpu_kv_bytes, 8u64 * 1024 * 1024 * 1024);

        // Tiny synthetic budget with max_model_len=-1 floors at logical_page_size (32 for DCP=2).
        let layout = KvPoolLayout::compute(&base, DEFAULT_PAGE_SIZE);
        let fixed_plus_one = layout.gdn_slot_bytes_per_rank * (base.max_num_seqs as u64)
            + layout.ple_slot_bytes_per_rank * (base.max_num_seqs as u64)
            + layout.decoupled_page_bytes * 2;
        let tiny_plan = compute_auto_capacity(&base, fixed_plus_one, DEFAULT_PAGE_SIZE).unwrap();
        assert!(tiny_plan.stats.effective_max_model_len >= DEFAULT_PAGE_SIZE * 2);
    }

    #[test]
    fn muse_glimmer_hybrid_swa_and_1m_capacity_across_tp_and_dp() {
        let t10_mem = 16u64 * 1024 * 1024 * 1024;
        let gib = 1024.0 * 1024.0 * 1024.0;

        // Pool 3 is always 0 for Muse even if env override is supplied.
        assert_eq!(
            resolve_pool3_max_slots_for_arch(ModelArch::MuseGlimmer15_30B, Some("16")),
            0
        );

        // Verify per-token global paged bytes (13L, head_dim=128, kv_heads_local=1 on TP4).
        for (kv_dtype, expected_b_per_tok) in [
            (KvCacheDType::Fp16, 6656u64),
            (KvCacheDType::Fp8, 3328u64),
            (KvCacheDType::Nvfp4, 1872u64),
        ] {
            let mut cfg = Sm75Config {
                arch: ModelArch::MuseGlimmer15_30B,
                quant: QuantScheme::Nvfp4Mixed,
                kv_dtype,
                max_num_seqs: 4,
                max_model_len: -1,
                topology: ParallelTopology::auto_for_gpus(4, ModelArch::MuseGlimmer15_30B, false),
                ..Default::default()
            };
            cfg.normalize_and_validate().unwrap();
            let layout = KvPoolLayout::compute(&cfg, DEFAULT_PAGE_SIZE);
            assert_eq!(layout.num_swa_layers, 39);
            assert_eq!(layout.num_attn_layers, 13);
            assert_eq!(layout.sliding_window, 2048);
            assert_eq!(layout.swa_ring_cap, MUSE_SWA_RING_CAP);
            assert_eq!(layout.kv_heads_per_rank, 1);
            assert_eq!(layout.kv_head_replica_group, 2);
            assert_eq!(layout.num_gdn_layers, 0);
            assert_eq!(layout.num_ple_layers, 0);
            assert_eq!(layout.gdn_slot_bytes_per_rank, 0);
            assert_eq!(layout.ple_slot_bytes_per_rank, 0);
            // Fixed FP16 SWA ring (cap=2064): 39 * 2064 * 2 * 1 * 128 * 2 = 41,213,952 B/seq/GPU.
            assert_eq!(layout.swa_ring_slot_bytes_per_rank, 41_213_952);
            assert_eq!(layout.swa_ring_bytes_per_rank, 4 * 41_213_952);
            assert_eq!(
                layout.main_all_layers_page_bytes,
                expected_b_per_tok * (DEFAULT_PAGE_SIZE as u64)
            );
            assert_eq!(layout.indexer_all_layers_page_bytes, 0);

            // 4x T10 (TP4, SpecMode::Off): ~9.5-10.0 GiB/GPU KV budget, easily >= 1M context.
            let avail = estimate_available_kv_bytes_per_rank(&cfg, t10_mem);
            let avail_gib = (avail as f64) / gib;
            assert!(
                (9.5..=10.0).contains(&avail_gib),
                "Muse TP4 expected 9.5..=10.0 GiB/GPU, got {avail_gib:.3} GiB"
            );
            let plan = compute_auto_capacity(&cfg, avail, DEFAULT_PAGE_SIZE).unwrap();
            assert_eq!(plan.pool1a_swa_seq_slots, 4);
            assert_eq!(plan.pool1a_swa_bytes_per_rank, 4 * 41_213_952);
            assert_eq!(plan.pool3_seq_slots, 0);
            assert_eq!(plan.pool3_ckpt_slots, 0);
            assert_eq!(plan.pool3_bytes_per_rank, 0);
            assert_eq!(plan.stats.effective_max_model_len, 1_048_576);
            assert!(plan.stats.total_gpu_kv_tokens >= 1_048_576);
        }

        // Verify pool1a_swa_seq_slots clamps to MAX_MUSE_SWA_RING_SLOTS (64).
        let cfg_over = Sm75Config {
            arch: ModelArch::MuseGlimmer15_30B,
            quant: QuantScheme::Nvfp4Mixed,
            kv_dtype: KvCacheDType::Fp8,
            max_num_seqs: 128,
            max_model_len: -1,
            topology: ParallelTopology::auto_for_gpus(4, ModelArch::MuseGlimmer15_30B, false),
            ..Default::default()
        };
        let avail_over = estimate_available_kv_bytes_per_rank(&cfg_over, t10_mem);
        let plan_over = compute_auto_capacity(&cfg_over, avail_over, DEFAULT_PAGE_SIZE).unwrap();
        assert_eq!(plan_over.pool1a_swa_seq_slots, MAX_MUSE_SWA_RING_SLOTS);
        assert_eq!(
            plan_over.pool1a_swa_bytes_per_rank,
            (MAX_MUSE_SWA_RING_SLOTS as u64) * 41_213_952
        );

        // Verify Muse DFlash2 ring formula and >= 1M context on both 4x T10 and 2x T10 / DP2xTP2.
        for (topo, expected_ring_bytes) in [
            (ParallelTopology { tp: 1, ep: 1, dcp: 1, dp: 1 }, 160 * 1024 * 1024u64),
            (ParallelTopology { tp: 2, ep: 1, dcp: 1, dp: 1 }, 80 * 1024 * 1024u64),
            (ParallelTopology { tp: 2, ep: 1, dcp: 1, dp: 2 }, 80 * 1024 * 1024u64),
            (ParallelTopology { tp: 4, ep: 1, dcp: 1, dp: 1 }, 40 * 1024 * 1024u64),
            (ParallelTopology { tp: 8, ep: 1, dcp: 1, dp: 1 }, 20 * 1024 * 1024u64),
        ] {
            let mut cfg = Sm75Config {
                arch: ModelArch::MuseGlimmer15_30B,
                quant: QuantScheme::Nvfp4Mixed,
                kv_dtype: KvCacheDType::Fp8,
                max_num_seqs: 4,
                max_model_len: -1,
                vision_enabled: true, // Ephemeral Vision uses 0 GiB idle VRAM.
                spec_mode: SpecMode::DFlash2 {
                    draft_model_path: "/models/muse-dflash2-nvfp4".to_string(),
                    num_spec_tokens: 7,
                    block_size: 8,
                },
                topology: topo,
                ..Default::default()
            };
            cfg.normalize_and_validate().unwrap();
            let g = cfg.geometry();
            assert_eq!(compute_spec_draft_ring_bytes(&cfg, &g), expected_ring_bytes);

            if topo.tp >= 2 {
                let mut cfg_no_vis = cfg.clone();
                cfg_no_vis.vision_enabled = false;
                let avail_vis = estimate_available_kv_bytes_per_rank(&cfg, t10_mem);
                let avail_no_vis = estimate_available_kv_bytes_per_rank(&cfg_no_vis, t10_mem);
                assert_eq!(avail_vis, avail_no_vis, "Muse Ephemeral Vision must reserve 0 GiB idle");
                let plan = compute_auto_capacity(&cfg, avail_vis, DEFAULT_PAGE_SIZE).unwrap();
                assert_eq!(plan.stats.effective_max_model_len, 1_048_576);
                assert!(plan.stats.total_gpu_kv_tokens >= 1_048_576);
                assert_eq!(plan.pool4_draft_ring_bytes, expected_ring_bytes);
                assert_eq!(plan.pool3_bytes_per_rank, 0);
            }
        }
    }

    #[test]
    fn runtime_vram_overhead_scales_cleanly_across_tp1_tp2_tp4_tp8_and_dcp() {
        const MIB: u64 = 1024 * 1024;
        const T10_16G: u64 = 16 * 1024 * 1024 * 1024;
        const RTX2080TI_11G: u64 = 11 * 1024 * 1024 * 1024;

        let make_cfg = |tp: u32, dcp: u32| Sm75Config {
            arch: ModelArch::Qwen4Moe35BA3B,
            topology: ParallelTopology {
                tp,
                ep: 1,
                dcp,
                dp: 1,
            },
            ..Default::default()
        };

        let b_tp1 = estimate_runtime_vram_overhead_breakdown(&make_cfg(1, 1), T10_16G);
        let b_tp2 = estimate_runtime_vram_overhead_breakdown(&make_cfg(2, 1), T10_16G);
        let b_tp4_dcp1 = estimate_runtime_vram_overhead_breakdown(&make_cfg(4, 1), T10_16G);
        let b_tp4_dcp2 = estimate_runtime_vram_overhead_breakdown(&make_cfg(4, 2), T10_16G);
        let b_tp8_dcp1 = estimate_runtime_vram_overhead_breakdown(&make_cfg(8, 1), T10_16G);
        let b_tp8_dcp4 = estimate_runtime_vram_overhead_breakdown(&make_cfg(8, 4), T10_16G);

        // TP1 has zero NCCL, P2P, and DCP overhead (reclaims VRAM on single-GPU setups).
        assert_eq!(b_tp1.nccl_bytes, 0);
        assert_eq!(b_tp1.p2p_scratch_bytes, 0);
        assert_eq!(b_tp1.dcp_staging_bytes, 0);
        assert_eq!(b_tp1.total_bytes(), 780 * MIB);

        // TP2 / TP4 stay backward-compatible with 4x16G T10 (~1.145..1.20 GiB).
        assert_eq!(b_tp2.total_bytes(), 1172 * MIB);
        assert_eq!(b_tp4_dcp1.total_bytes(), 1180 * MIB);
        assert_eq!(b_tp4_dcp2.dcp_staging_bytes, 48 * MIB);
        assert_eq!(b_tp4_dcp2.total_bytes(), 1228 * MIB);

        // TP8 reserves realistic NCCL (~512 MiB), P2P (~135 MiB), and DCP4 (~72 MiB).
        assert!((300 * MIB..=600 * MIB).contains(&b_tp8_dcp4.nccl_bytes));
        assert!((72 * MIB..=135 * MIB).contains(&b_tp8_dcp4.p2p_scratch_bytes));
        assert_eq!(b_tp8_dcp4.dcp_staging_bytes, 72 * MIB);
        assert_eq!(b_tp8_dcp1.total_bytes(), 1427 * MIB);
        assert_eq!(b_tp8_dcp4.total_bytes(), 1499 * MIB);

        // Strictly monotonic in both TP and DCP.
        assert!(b_tp1.total_bytes() < b_tp2.total_bytes());
        assert!(b_tp2.total_bytes() < b_tp4_dcp1.total_bytes());
        assert!(b_tp4_dcp1.total_bytes() < b_tp4_dcp2.total_bytes());
        assert!(b_tp4_dcp2.total_bytes() < b_tp8_dcp1.total_bytes());
        assert!(b_tp8_dcp1.total_bytes() < b_tp8_dcp4.total_bytes());

        // < 12 GiB cards (e.g. 11 GiB 2080Ti) trim workspace arena to avoid unnecessary OOM.
        let b_11g = estimate_runtime_vram_overhead_bytes(&make_cfg(2, 1), RTX2080TI_11G);
        assert!(b_11g < b_tp2.total_bytes());
        assert_eq!(b_tp2.total_bytes() - b_11g, 64 * MIB);

        // Disabling CUDA Graph zeroes the 128 MiB graph pool via either enable_cuda_graph or effective_tuning.
        let mut cfg_no_cg = make_cfg(4, 2);
        cfg_no_cg.enable_cuda_graph = false;
        let b_no_cg = estimate_runtime_vram_overhead_breakdown(&cfg_no_cg, T10_16G);
        assert_eq!(b_no_cg.cuda_graph_pool_bytes, 0);
        assert_eq!(b_tp4_dcp2.total_bytes() - b_no_cg.total_bytes(), 128 * MIB);

        let mut rt_no_cg = sm75_core::RtTuningConfig::default();
        rt_no_cg.disable_cuda_graph = true;
        let eff_no_cg = sm75_core::EffectiveRuntimeConfig::resolve_with_typed_debug_overrides(
            &rt_no_cg,
            &sm75_core::HardwareTopologyProfile::reference_4xt10(),
            ModelArch::Qwen4Moe35BA3B,
            QuantScheme::Nvfp4Mixed,
            sm75_core::DebugOverrides::default(),
        );
        let mut cfg_eff_no_cg = make_cfg(4, 2);
        cfg_eff_no_cg.enable_cuda_graph = true;
        cfg_eff_no_cg.effective_tuning = Some(eff_no_cg);
        let b_eff_no_cg = estimate_runtime_vram_overhead_breakdown(&cfg_eff_no_cg, T10_16G);
        assert_eq!(b_eff_no_cg.cuda_graph_pool_bytes, 0);
        assert_eq!(
            b_tp4_dcp2.total_bytes() - b_eff_no_cg.total_bytes(),
            128 * MIB
        );

        // PR #23 Muse Radix opt-in skips GPU pool1a_swa_ckpt_slots reservation.
        let mut muse_radix_cfg = Sm75Config {
            arch: ModelArch::MuseGlimmer15_30B,
            quant: QuantScheme::Nvfp4Mixed,
            kv_dtype: KvCacheDType::Fp8,
            topology: ParallelTopology::auto_for_gpus(4, ModelArch::MuseGlimmer15_30B, false),
            enable_prefix_caching: true,
            muse_radix_slots: 4,
            spec_mode: SpecMode::Off,
            ..Default::default()
        };
        muse_radix_cfg.normalize_and_validate().unwrap();
        let muse_avail = estimate_available_kv_bytes_per_rank(&muse_radix_cfg, T10_16G);
        let muse_plan = compute_auto_capacity(&muse_radix_cfg, muse_avail, DEFAULT_PAGE_SIZE).unwrap();
        assert_eq!(muse_plan.pool1a_swa_ckpt_slots, 0);
        assert_eq!(muse_plan.pool1a_swa_ckpt_bytes_per_rank, 0);
    }

    #[test]
    fn qwen38_native_fp8_capacity_supports_off_mtp_and_dflash2_on_4x16g() {
        let t10_mem = 16u64 * 1024 * 1024 * 1024;
        let gib = 1024.0 * 1024.0 * 1024.0;
        let min_kv_bytes = (3.5 * gib) as u64;

        let make_q38_fp8 = |spec_mode: SpecMode| {
            let mut cfg = Sm75Config {
                arch: ModelArch::Qwen38Dense27B,
                quant: QuantScheme::Fp8,
                dense_quant: DenseQuantMode::Fp16,
                lm_head_quant: LmHeadQuantMode::Fp16,
                kv_dtype: KvCacheDType::Fp8,
                max_num_seqs: 8,
                max_model_len: -1,
                spec_mode,
                topology: ParallelTopology {
                    tp: 4,
                    ep: 1,
                    dcp: 1,
                    dp: 1,
                },
                ..Default::default()
            };
            cfg.normalize_and_validate().unwrap();
            cfg
        };

        for (label, spec_mode) in [
            ("off", SpecMode::Off),
            ("mtp", SpecMode::Mtp { num_spec_tokens: 4 }),
            (
                "dflash2",
                SpecMode::DFlash2 {
                    draft_model_path: "/models/qwen38-dflash2".to_string(),
                    num_spec_tokens: 7,
                    block_size: 8,
                },
            ),
        ] {
            let cfg = make_q38_fp8(spec_mode);
            let avail = estimate_available_kv_bytes_per_rank(&cfg, t10_mem);
            let avail_gib = (avail as f64) / gib;
            assert!(
                avail >= min_kv_bytes,
                "Qwen3.8-27B native FP8 ({label}) on 4x16G must have >= 3.5 GiB KV/rank, got {avail_gib:.3} GiB"
            );
            let plan = compute_auto_capacity(&cfg, avail, DEFAULT_PAGE_SIZE)
                .unwrap_or_else(|e| panic!("compute_auto_capacity failed for {label}: {e}"));
            assert!(
                plan.pool1_blocks > 10_000,
                "Qwen3.8-27B native FP8 ({label}) expected > 10k KV blocks, got {}",
                plan.pool1_blocks
            );
            assert!(
                plan.stats.total_gpu_kv_tokens >= 262_144,
                "Qwen3.8-27B native FP8 ({label}) expected >= 262k KV tokens, got {}",
                plan.stats.total_gpu_kv_tokens
            );
        }

        // Native 1-byte FP8 has zero extra dense weight delta vs int8-group128 when lm_head is equal.
        let cfg_fp16 = make_q38_fp8(SpecMode::Off);
        let mut cfg_int8_dense = cfg_fp16.clone();
        cfg_int8_dense.dense_quant = DenseQuantMode::Int8Group128;
        assert_eq!(
            estimate_available_kv_bytes_per_rank(&cfg_fp16, t10_mem),
            estimate_available_kv_bytes_per_rank(&cfg_int8_dense, t10_mem)
        );
    }
}
