//! Shared zero-overhead SM75 model primitives (`common::*`) consumed uniformly by
//! Qwen4 (`models::qwen4`), Qwen3.8 (`models::qwen38`), Muse-Glimmer (`models::muse`),
//! and the speculative decoding suite (`spec::*`).
//!
//! Hard invariants:
//! - Static monomorphization + `#[inline(always)]` hot paths ONLY (zero `&dyn` dispatch,
//!   zero per-token/per-layer heap allocations).
//! - Bit-identical quantization/dequantization math and CUDA Graph memory layouts.

pub mod cache_state;
pub mod comm;
pub mod gdn;
pub mod gemm;
pub mod graph_io;
pub mod kv_tier;
pub mod pack_io;
pub mod profiler;
pub mod sampling;
pub mod vision_mrope;
pub mod weights;

pub use cache_state::{
    compute_rank_kv_dma_offset, resolve_pool3_max_host_spill_slots, resolve_pool3_max_slots,
    CheckpointBank, DFlash2DraftRingCheckpointStore, DFlash2DraftRingSnapshot, HostSlotSnapshot,
    PendingL2StateRestore, PendingL2StateSpill, StagedCheckpointCommit, StateLeaseToken,
    DEFAULT_POOL3_MAX_HOST_SPILL_SLOTS,
};
pub use comm::{
    drain_on_error, has_fast_prefill_all_gather_i32, init_c202_aot_symbols,
    submit_prefill_all_gather_i32_async, submit_prefill_ar_2mb, tp_allgather_fp16,
    tp_allgather_fp16_serialized, tp_allreduce_fp16, tp_reduce_scatter_fp16,
    wait_prefill_all_gather_i32_async, wait_prefill_ar_2mb, Dcp2Fp16Stage, PendingAllGatherI32,
    PrefillAr2MbBackend, PrefillAr2MbTicket, PrefillP2pState, UnifiedDcpStage,
};
pub use gdn::{
    env_gdn_fused_conv_l2_enabled, env_gdn_wy_2cta_enabled, gdn_capture_mid_chunk_conv_ckpt,
    gdn_capture_mid_chunk_conv_ckpt_strided, gdn_conv1d_and_split_l2, gdn_decode_or_spec_step,
    gdn_output_norm_gate, gdn_prefill_wy_chunk_recurrence, gdn_sequence_mix, gdn_sigmoid_gating,
    GdnEagerHostRefs, GdnLayerCkptDst, GdnRecurrentPool, GdnStateLayout, GdnStepParams,
};
pub use gemm::{
    acquire_int8_act_ptrs, can_use_transposed_tc_int8_m2_8,
    can_use_transposed_tc_int8_m2_8_for_mode, dispatch_dense_linear,
    dispatch_dense_linear_with_prefill, dispatch_dense_prequant, dispatch_w8a8_int8_weight,
    env_dense_int8_fused_prefill_enabled, env_int8_decode_w8a8, env_prefill_accum_mode,
    fp8_half_ring_slot_count, gcd_usize, humming_int8_prefers_stream_k, int8_scratch_chunk_rows,
    launch_dense_linear, launch_fp16_gemm, launch_fp16_gemm_on_stream, launch_fp8_linear,
    launch_int8_flat_linear, launch_int8_group128_linear, launch_int8_w8a16_linear,
    launch_nvfp4_linear, muse_humming_nvfp4_launch_policy, parse_dense_int8_fused_prefill_env,
    parse_prefill_accum_mode, q38_nvfp4_use_stream_k, select_int8_dispatch_path,
    select_w8a8_dispatch_path, sk_locks_for_m, try_dispatch_cublaslt_int8_prefill,
    try_dispatch_cublaslt_int8_prefill_chunked, try_dispatch_cublaslt_int8_prefill_multi,
    try_dispatch_cublaslt_int8_prefill_with_min_m, try_dispatch_dense_int8_fused_prefill,
    Fp8DenseKey, Fp8DenseSlotDesc, Fp8HalfRing, FusedSplit2Table, FusedSplit3Table,
    HcInt8ActScratch, Int8ActScratch, Int8DispatchPath, Int8W8A8DispatchPath,
    DEFAULT_CUBLASLT_INT8_PREFILL_SCRATCH_CAP_BYTES,
};
pub use graph_io::{
    compute_block_table_upload_span, encode_decode_graph_bucket_key,
    encode_muse_graph_bucket_key, encode_tiered_decode_graph_bucket_key,
    select_decode_graph_ctx_tier, upload_block_table_row_delta, EagerPinnedStaging, VerMetaSlab,
    VerMetaSlabOffsets, DECODE_GRAPH_CTX_TIERS, DEFAULT_MAX_DECODE_GRAPH_SEQS,
    DEFAULT_MAX_DECODE_GRAPH_TOKENS,
};
pub use kv_tier::{
    coalesce_contiguous_block_runs, export_layer_major_aux_super_blobs,
    export_layer_major_kv_super_blobs, export_state_regions_to_lease, fail_v5_ticket_on_err,
    prefetch_v5_checkpoint_into_l2_pool, read_v5_blobs_into_pinned_leases,
    register_ssd_l2_pool_for_coord, resolve_ssd_l2_pool_for_coord,
    restore_layer_major_aux_super_blobs, restore_layer_major_kv_super_blobs,
    restore_state_regions_from_lease, submit_pinned_v5_checkpoint,
    unregister_ssd_l2_pool_for_coord, v5_prefetch_targets_for_config, validate_v5_super_blob_refs,
    AuxPoolPlane, KvPoolPlane, KvTierTarget, PrefetchedV5Guard, StateCheckpointStore, StateRegion,
    COMMON_V5_BLOCKS_PER_BLOB,
};
pub use pack_io::{
    build_unified_pack_layout_flags, compute_model_pack_abi_u32,
    deserialize_json_with_null_f32_recovery, fingerprint_binary_file,
    fingerprint_binary_file_fast, finite_f32, finite_f64, pack_hydrate_nvfp4_linear,
    pack_read_json_meta, pack_take_buf, pack_take_dense_weight, pack_write_buf_f16,
    pack_write_buf_f32, pack_write_dense_weight, pack_write_dev_buf, pack_write_json_meta,
    pack_write_nvfp4_linear, serialize_json_finite, DensePackKind, PackLayoutFlags,
    PackQuantSummary,
};
pub use profiler::{PrefillProfilerMode, PrefillStageProfiler};
pub use sampling::{
    apply_candidate_penalties, apply_grammar_mask_f16_shard, build_token_logprob_entry,
    build_token_logprob_entry_from_slice, clamp_finite_logprob, clear_slot_host_tracking,
    enforce_grammar_token, launch_gpu_vocab_argmax, launch_gpu_vocab_row_lse,
    launch_gpu_vocab_topk, sample_from_candidates, verify_draft_rows, BoundedPenaltyTracker,
    MIN_FINITE_LOGPROB,
};
pub use vision_mrope::{
    build_step_mrope_3d_positions, build_vision_embed_cache, collect_vision_scatter_ops,
    extract_mrope_t_axis_i64, inject_deepstack_bounded, mrope_cache_req_len,
    resolve_vision_embed_mode, scatter_vision_embeds_bounded, vision_stage_chunk_rows,
    VisionEmbedCache, VisionEmbedMode, VISION_EMBED_CACHE_DEFAULT_BYTES, VISION_STAGE_MAX_BYTES,
};
pub use weights::{
    bf16_slice_to_fp16, bf16_to_fp16, build_fp8_e4m3_to_f16_lut, build_scaled_fp8_f16_lut,
    decode_cols_f16, decode_cols_host, decode_full_2d_host, decode_raw_slice_f16, decode_rows_f16,
    decode_rows_host, dequantize_nvfp4_to_f16, f32_add_unit_offset_to_f16, f32_plain_to_f16,
    f32_to_fp8_e4m3fn, fp8_e4m3fn_to_f32, fuse_nvfp4_multi_scales, fuse_nvfp4_w13_scales,
    has_nvfp4_stem, is_qwen4_cublaslt_dense_proj, is_real_safetensors_dir,
    is_smooth_cublaslt_int8_proj, load_fp16_from_safetensors, load_fp32_from_safetensors,
    load_full_f16, load_full_f16_plus_one, load_linear_weight, maybe_build_cublaslt_per_ch,
    prep_fused_nvfp4_gate_up, quantize_and_upload_dense_weight,
    quantize_and_upload_dense_weight_with_cublaslt_filter, quantize_and_upload_lm_head_weight,
    read_fp8_scale_info, read_i64_vec, read_scalar_f32, read_scalar_f32_with_prefetch,
    repack_nvfp4_to_device, repack_nvfp4_to_device_deferred, resolve_required, slice_nvfp4_cols,
    slice_nvfp4_cols_with_prefetch, slice_nvfp4_rows, slice_nvfp4_rows_with_prefetch,
    tp_shard_range, tp_shard_range_aligned, upload_bytes, upload_f16, upload_f32,
    CublasLtInt8PerChannel, DeferredSyncDrop, DenseLinearWeight, Int8FlatWeight,
    Int8Group128Weight, Int8QuantSummary, LinearShardSpec, Nvfp4LinearWeight, SharedLmHeadInt8,
    SharedTargetNvfp4Embed, SlicedWeightHost, CUBLASLT_INT8_PER_CH_SQNR_MIN_DB, E2M1_LUT,
};
