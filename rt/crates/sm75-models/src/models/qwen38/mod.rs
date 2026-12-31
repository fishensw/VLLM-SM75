//! Modular `Qwen3.8-27B` Dense Hybrid (`48 GDN + 16 Full Causal Paged Attention + 64 Dense
//! SwiGLU MLPs`) adapter for VLLM-SM75-RT v0.2.2-beta7.
//!
//! Submodule architecture:
//! - [`config`]: Architectural constants, [`Qwen38Config`] / [`Qwen35Config`], TP/DCP sharding
//!   layout ([`Qwen38TpShardLayout`], [`compute_qwen38_tp_shard_layout`]), PR #22 contiguous
//!   block-table helper, and Drift D8 extended decode CUDA Graph context resolver.
//! - [`weights`]: Safetensors / NVFP4 / INT8 / FP8 loaders, `Int8ActScratch`, zero-overhead GEMM
//!   dispatchers (`common::gemm`), and self-contained Qwen3.8 Vision ViT loader (`VisionEmbedMode`).
//! - [`pack`]: Unified `.sm75pack` v2 warm hydration & async commit via `common::pack_io`
//!   (`PackLayoutFlags` + finite-safe `PackQuantSummary`, closing Drift D10).
//! - [`full_attn`]: 16-layer Full Causal Paged Attention (`head_dim = 256`), absorbing PR #22
//!   zero-copy block-table fast path, Drift D5/D11 generalized `UnifiedDcpStage`, and Drift D8
//!   uncapped graph-safe WMMA attention beyond 4096 context.
//! - [`forward`]: [`Qwen38FullGpuRunner`], C-202 Prefill AR (`common::comm`, Drifts D5/D11),
//!   48-layer GDN (`common::gdn`, Drift D6), `CheckpointBank<48>` lazy-pinned Pool3 (Drift D3),
//!   deterministic `BoundedPenaltyTracker` (Drift D1), Ephemeral Vision + 2 GiB `VisionEmbedCache`
//!   (Drift D9), PR #22 `d_scratch_red` removal, and `ModelForward` implementation.
//! - [`decode_graph`]: Coalesced `VerMetaSlab` single-H2D Decode CUDA Graphs (Drift D7) with
//!   8-tier context ladder lifting the legacy `4096` DCP1 ceiling (Drift D8).
//! - [`ssd_v5`]: Native L3 V5 `O_DIRECT` SSD prefix cache adapter covering 16 Full-Attn KV pools
//!   + 48 GDN SSM/Conv layers (Drift D4).
//! - [`mock`]: Deterministic CPU/mock [`Qwen35Model`] & full unit test suite.
//!
//! Re-exports EVERY `pub` and `pub(crate)` item previously exported by legacy `qwen35.rs` so
//! `lib.rs`'s facade (`pub use models::qwen38 as qwen35;`) remains 100% backward-compatible with
//! `sm75-engine`, `context.rs`, and `real_verify.rs`.

pub mod config;
pub mod decode_graph;
pub mod forward;
pub mod full_attn;
pub mod mock;
pub mod pack;
pub mod ssd_v5;
pub mod weights;

// Public architectural constants, configuration, and TP/DCP sharding layout
pub use config::{
    compute_qwen38_tp_shard_layout, Qwen35Config, Qwen38Config, Qwen38TpShardLayout,
    DEFAULT_QWEN38_POOL3_MAX_HOST_SPILL_SLOTS, DEFAULT_QWEN38_POOL3_MAX_SLOTS,
    Q38_VISION_STAGE_MAX_BYTES, QWEN38_AUX_TARGET_LAYERS, QWEN38_DEFAULT_RMS_EPS,
    QWEN38_DEFAULT_ROPE_THETA, QWEN38_DEFAULT_ROTARY_DIM, QWEN38_GDN_HEAD_DIM,
    QWEN38_GDN_Q_HEADS, QWEN38_GDN_V_HEADS, QWEN38_HEAD_DIM, QWEN38_HIDDEN_SIZE,
    QWEN38_INTERMEDIATE_SIZE, QWEN38_MAX_POS, QWEN38_NUM_KV_HEADS, QWEN38_NUM_LAYERS,
    QWEN38_NUM_Q_HEADS, QWEN38_PAGE_SIZE, QWEN38_V5_BLOCKS_PER_BLOB, QWEN38_VOCAB_SIZE,
};

// Crate-internal helpers previously exposed by `qwen35.rs`
pub(crate) use config::{
    q38_apply_grammar_mask_f16_shard, q38_build_step_mrope_3d_positions,
    q38_collect_vision_scatter_ops, q38_compute_block_table_upload_span, q38_dense_table_start,
    q38_vision_stage_chunk_rows,
};

// Core GPU runner & deterministic CPU/mock model
pub use forward::Qwen38FullGpuRunner;
pub use mock::Qwen35Model;
