//! Modular `Qwen4-35B-A3B` (`NVFP4` & `FP8`) adapter for VLLM-SM75-RT v0.2.2-beta7.
//!
//! Submodule architecture:
//! - [`config`]: Architectural constants, [`Qwen4Config`] / [`Qwen4FullConfig`], runtime policy
//!   resolvers, Pool3 checkpoint bank adapter, and per-step execution views.
//! - [`weights`]: GPU weight representations, Safetensors sharding/quantization loaders, and
//!   [`Qwen4FullGpuRunner::load_from_checkpoint`].
//! - [`pack`]: `SM75PK02` `.sm75pack` v2 warm-restart hydration & async commit backed by
//!   `crate::common::pack_io` (finite-safe JSON manifest serialization + legacy `null` recovery).
//! - [`ple`]: Per-Layer Embeddings ([`RealPleDiskTable`], Rank-0 broadcast, async `copy_stream` prefetch).
//! - [`hc`]: Hyper-Connections (HC / HC-SP) fused prefill/decode kernels & TP collectives,
//!   including PR #21 Hunks 2 & 3 (`p2p_push_allgather4_fp16` direct unpack & `agree_first_sp4_mixer`).
//! - [`qsa`]: GDN (30/40 layers, delegating to `crate::common::gdn`) + QSA Sparse Paged Attention
//!   (10/40 layers, compress-4 indexer, BQ=4/BQ=2 sparse flash prefill, `UnifiedDcpStage`).
//! - [`moe`]: Sparse MoE routing, Skinny NVFP4 VEC4, 3-stage fused prefill, 2-CTA FP32_EXACT,
//!   Humming AOT dispatch, shared experts, and dense linear dispatchers.
//! - [`forward`]: [`Qwen4FullGpuRunner`], Pool3/KV-DMA/Vision/MRoPE orchestration, 40-layer
//!   transformer loop, and `sm75_core::ModelForward` implementation.
//! - [`decode_graph`]: `FULL_DECODE_ONLY` & Zero-Bubble Split-Verify (`L0 / L1..39`) CUDA Graphs.
//! - [`ssd_v5`]: Native Rust V5 `O_DIRECT` SSD prefix cache persistence adapter.
//! - [`mock`]: Deterministic CPU/mock [`Qwen4ExpModel`] ([`Qwen4Model`]) & full unit test suite.
//!
//! Re-exports EVERY `pub` and `pub(crate)` item previously exposed by legacy `qwen4_full.rs`
//! and `qwen4.rs` so `lib.rs` facade aliases (`pub use models::qwen4 as qwen4_full; pub use
//! models::qwen4 as qwen4;`) require ZERO caller changes across `sm75-engine`, `context.rs`,
//! and `real_verify.rs`.

pub mod config;
pub mod decode_graph;
pub mod forward;
pub mod hc;
pub mod mock;
pub mod moe;
pub mod pack;
pub mod ple;
pub mod qsa;
pub mod ssd_v5;
pub mod weights;

// Public architectural constants & config types
pub use config::{
    Qwen4Config, Qwen4FullConfig, DEFAULT_QWEN4_POOL3_MAX_HOST_SPILL_SLOTS,
    DEFAULT_QWEN4_POOL3_MAX_SLOTS, QWEN4_DFLASH2_TARGET_LAYERS, QWEN4_EOS_TOKEN_ID,
    QWEN4_HC_COUNT, QWEN4_HC_HIDDEN, QWEN4_HC_LOWRANK, QWEN4_HIDDEN_SIZE, QWEN4_NUM_LAYERS,
    QWEN4_PLE_CONV_DILATION, QWEN4_PLE_CONV_KERNEL, QWEN4_PLE_LAYERS, QWEN4_PLE_LAYER_IDX,
    QWEN4_PLE_STATE_LEN, QWEN4_QSA_BLOCK_TOPK, QWEN4_QSA_COMPRESS_RATIO, QWEN4_QSA_IDX_STRIDE,
    QWEN4_QSA_OUTPUT_WIDTH, QWEN4_QSA_PAGE_SIZE, QWEN4_QSA_RING_CAP, QWEN4_QSA_ROTARY_DIM,
    QWEN4_QSA_TOPK, QWEN4_RMS_EPS, QWEN4_ROPE_THETA, QWEN4_V5_BLOCKS_PER_BLOB, QWEN4_VOCAB_SIZE,
};

// Crate-internal helpers previously exposed by `qwen4_full.rs`
pub(crate) use config::{
    compute_rank_kv_dma_offset, qwen4_collect_vision_scatter_ops, resolve_pool3_max_slots,
    should_enable_skinny_vec4,
};
pub(crate) use crate::common::gemm::sk_locks_for_m;
pub(crate) use weights::load_qwen_vision_transformer;

// Core GPU runner, PLE table, and mock model
pub use forward::Qwen4FullGpuRunner;
pub use mock::{Qwen4ExpModel, Qwen4Model};
pub use ple::RealPleDiskTable;

// Shared public codec / sampling utilities previously exported by `qwen4_full.rs`
pub use crate::common::sampling::sample_from_candidates;
pub use crate::common::weights::{
    build_fp8_e4m3_to_f16_lut, f32_to_fp8_e4m3fn, fp8_e4m3fn_to_f32, fuse_nvfp4_w13_scales,
    is_real_safetensors_dir,
};
