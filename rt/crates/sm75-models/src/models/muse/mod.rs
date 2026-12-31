//! Native SM75 52-layer `Muse-Glimmer-1.5-30B-NVFP4` modular adapter (`models::muse`).
//!
//! Standardized modular split replacing the monolithic `muse_glimmer.rs` while preserving
//! 100% backward-compatible `pub use` exports (minus the retired global static
//! `allocated_swa_ckpt_slots_for_device`, migrated to `LoadedRealModel::allocated_swa_ckpt_slots`):
//! - [`config`]: Canonical C-006 constants, TP1/2/4/8 sharding, workspace/Split-KV/ping-pong
//!   sizing, `MuseRuntimeMeta` (`MuseGlimmerConfig`), and PR #23 `resolve_muse_radix_slots`.
//! - [`weights`]: NVFP4 1x16 loaders (`common::weights`), Pool 1A SWA checkpoint bank
//!   (`common::cache_state::CheckpointBank<39>`), and Ephemeral ViT-G/14 + 2 GiB LRU
//!   `VisionEmbedCache` (`common::vision_mrope`, Drift D9).
//! - [`pack`]: `.sm75pack` v2 serialization & warm hydration via `common::pack_io` (Drift D10).
//! - [`forward`]: 52-layer Prefill + eager decode + PR #23 `visit_swa_slot` /
//!   `ModelForward::transfer_swa_boundary` + finite logprobs (`common::sampling`, Drift D2) +
//!   C-202 `PrefillAr2MbBackend` / `UnifiedDcpStage` (`common::comm`, Drift D11).
//! - [`decode_graph`]: Coalesced `VerMetaSlab` + incremental block-table delta (Drift D7) and
//!   full 8-tier decode CUDA Graph buckets up to 1M (Drift D8).
//! - [`ssd_v5`]: Dual-pool L3 V5 `O_DIRECT` SSD prefix cache adapter (`KvReplicaGroup` + SWA).
//! - [`adaptive_spec`]: Muse-owned adaptive DFlash-2 draft controller (`MuseAdaptiveDraftController`).
//! - [`mock`]: Deterministic CPU/mock `MuseGlimmerModel` and comprehensive unit test suite.

pub mod adaptive_spec;
pub mod config;
pub mod decode_graph;
pub mod forward;
pub mod mock;
pub mod pack;
pub mod ssd_v5;
pub mod weights;

// Backward-compatible re-exports from `common::weights` & `common::gemm`.
#[allow(unused_imports)]
pub(crate) use crate::common::gemm::muse_humming_nvfp4_launch_policy;
pub use crate::common::weights::fuse_nvfp4_multi_scales;

// Complete public re-export of Muse adaptive DFlash-2 draft controller (`adaptive_spec`).
pub use adaptive_spec::{
    DraftHistory, DraftWidths, MuseAdaptiveDraftController, MuseBatchTimingState, MuseDecodeMode,
    MuseDraftDecision,
};

// Complete public re-export of canonical constants, sharding, config & planning helpers (`config`).
pub use config::{
    build_muse_prefill_subchunks, compute_muse_layer_workspace_bytes,
    compute_muse_max_prefill_chunk_tokens, compute_muse_tp_shard_layout, muse_f32_to_fp8_e4m3fn,
    muse_softcap_f32, resolve_muse_prefill_arena_bytes, resolve_muse_radix_slots,
    resolve_muse_radix_slots_with_env, MuseGlimmerConfig, MuseRuntimeMeta, MuseTpShardLayout,
    MUSE_DECODE_GRAPH_BUCKETS, MUSE_DEFAULT_PREFILL_CHUNK_TOKENS, MUSE_DFLASH2_TARGET_LAYERS,
    MUSE_FA2_DECODE_SCRATCH_TOKEN_SPLITS, MUSE_FINAL_LOGIT_SOFTCAPPING, MUSE_HEAD_DIM,
    MUSE_HIDDEN_SIZE, MUSE_INTERMEDIATE_SIZE, MUSE_LONG_CTX_SPLIT_THRESHOLD,
    MUSE_MAX_DECODE_GRAPH_SEQS, MUSE_MAX_DECODE_GRAPH_TOKENS, MUSE_MAX_POSITION_EMBEDDINGS,
    MUSE_NUM_GLOBAL_LAYERS, MUSE_NUM_KV_HEADS, MUSE_NUM_LAYERS, MUSE_NUM_Q_HEADS,
    MUSE_NUM_SWA_LAYERS, MUSE_OUTPUT_MULTIPLIER, MUSE_P2P_FUSED_MAX_ROWS, MUSE_PAGE_SIZE,
    MUSE_POST_NORM_EPS, MUSE_QK_SCALE_FACTOR, MUSE_RMS_NORM_EPS, MUSE_ROPE_THETA,
    MUSE_SWA_WINDOW, MUSE_SWA_WINDOW_LEFT, MUSE_VISION_STAGE_MAX_BYTES, MUSE_VOCAB_SIZE,
};

// Complete public re-export of GPU runner (`forward`), mock runner (`mock`), `.sm75pack` (`pack`),
// and L3 V5 SSD prefix cache (`ssd_v5`).
pub use forward::MuseGlimmerGpuRunner;
pub use mock::MuseGlimmerModel;
pub use pack::MuseGlimmerPackMeta;
pub use ssd_v5::{
    build_muse_v5_checkpoint_manifest, muse_v5_checkpoint_key, muse_v5_engine_checkpoint_key,
    muse_v5_group_identity, muse_v5_replica_group, resolve_muse_v5_identity_and_key,
    MuseV5ExportOutcome, MuseV5RestoreOutcome, MuseV5SwaRingSnapshotMeta, MUSE_V5_BLOCKS_PER_BLOB,
};
