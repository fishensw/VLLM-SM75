//! Fast, zero-GPU modular parity & facade integration test suite for `sm75-models` (v0.2.2-beta7).
//!
//! Verifies:
//! 1. Compile-time `Send + Sync` guarantees across all modular runners, mocks, shared primitives,
//!    and adaptive speculative controllers.
//! 2. 100% backward-compatible facade identity (`qwen4_full`, `qwen4`, `qwen35`, `muse_glimmer`,
//!    `spec_dflash2`, `spec_gpu`, `spec_mtp`, `DeferredSyncDrop`).
//! 3. `.sm75pack` v2 finite JSON serialization / legacy `null` float recovery & deterministic
//!    `PackLayoutFlags` ABI computation (Drift D10).
//! 4. PR #22 `q38_dense_table_start` contiguous vs non-contiguous / negative / overflow handling.
//! 5. PR #23 `MuseGlimmerModel::allocated_swa_ckpt_slots()`, `LoadedRealModel::allocated_swa_ckpt_slots()`,
//!    and `ModelForward::transfer_swa_boundary` round-trip.
//! 6. Drift D1 `BoundedPenaltyTracker` deterministic bounded tracking past 1,024 unique tokens.
//! 7. Drift D2 `build_token_logprob_entry_from_slice` finite clamping (`-inf`/`NaN` -> valid JSON).
//! 8. `p2p_per_tok_arena_slot_elems` bit-identical Qwen4 invariant (`131_136`) + H=5120/6656 scaling.

use sm75_core::{
    KvCacheDType, ModelArch, ModelForward, ParallelTopology, QuantScheme, SequenceStep, Sm75Config,
    StepPlan, MUSE_SWA_RING_CAP,
};
use sm75_cuda::{CudaRuntime, DEFAULT_MOCK_T10_MEM_BYTES};
use sm75_models::common::cache_state::CheckpointBank;
use sm75_models::common::comm::{PrefillAr2MbBackend, UnifiedDcpStage};
use sm75_models::common::graph_io::VerMetaSlab;
use sm75_models::common::pack_io::{
    build_unified_pack_layout_flags, compute_model_pack_abi_u32,
    deserialize_json_with_null_f32_recovery, serialize_json_finite, PackQuantSummary,
};
use sm75_models::common::sampling::{
    build_token_logprob_entry_from_slice, BoundedPenaltyTracker, MIN_FINITE_LOGPROB,
};
use sm75_models::context::{
    p2p_per_tok_arena_slot_elems, ModelExecutionContext, P2P_PER_TOK_ARENA_SLOT_ELEMS,
};
use sm75_models::models::muse::{
    MuseAdaptiveDraftController, MuseGlimmerGpuRunner, MuseGlimmerModel,
};
use sm75_models::models::qwen38::{Qwen35Model, Qwen38FullGpuRunner};
use sm75_models::models::qwen4::{Qwen4FullGpuRunner, Qwen4Model, RealPleDiskTable};
use sm75_models::{build_model, q38_dense_table_start, DeferredSyncDrop, LoadedRealModel};
use std::any::TypeId;
use std::sync::{Arc, OnceLock};

fn assert_send_sync<T: Send + Sync>() {}

#[test]
fn modular_runners_and_shared_primitives_are_send_sync() {
    assert_send_sync::<Qwen4FullGpuRunner>();
    assert_send_sync::<Qwen4Model>();
    assert_send_sync::<RealPleDiskTable>();
    assert_send_sync::<Qwen38FullGpuRunner>();
    assert_send_sync::<Qwen35Model>();
    assert_send_sync::<MuseGlimmerGpuRunner>();
    assert_send_sync::<MuseGlimmerModel>();
    assert_send_sync::<PrefillAr2MbBackend>();
    assert_send_sync::<UnifiedDcpStage>();
    assert_send_sync::<CheckpointBank<48>>();
    assert_send_sync::<VerMetaSlab>();
    assert_send_sync::<MuseAdaptiveDraftController>();
    assert_send_sync::<LoadedRealModel>();
}

#[test]
fn legacy_facade_aliases_resolve_to_identical_modular_types() {
    assert_eq!(
        TypeId::of::<sm75_models::qwen4_full::Qwen4FullGpuRunner>(),
        TypeId::of::<sm75_models::models::qwen4::Qwen4FullGpuRunner>(),
    );
    assert_eq!(
        TypeId::of::<sm75_models::qwen4::Qwen4Model>(),
        TypeId::of::<sm75_models::models::qwen4::Qwen4Model>(),
    );
    assert_eq!(
        TypeId::of::<sm75_models::qwen4_full::RealPleDiskTable>(),
        TypeId::of::<sm75_models::models::qwen4::RealPleDiskTable>(),
    );
    assert_eq!(
        TypeId::of::<sm75_models::qwen35::Qwen38FullGpuRunner>(),
        TypeId::of::<sm75_models::models::qwen38::Qwen38FullGpuRunner>(),
    );
    assert_eq!(
        TypeId::of::<sm75_models::qwen35::Qwen35Model>(),
        TypeId::of::<sm75_models::models::qwen38::Qwen35Model>(),
    );
    assert_eq!(
        TypeId::of::<sm75_models::muse_glimmer::MuseGlimmerGpuRunner>(),
        TypeId::of::<sm75_models::models::muse::MuseGlimmerGpuRunner>(),
    );
    assert_eq!(
        TypeId::of::<sm75_models::muse_glimmer::MuseGlimmerModel>(),
        TypeId::of::<sm75_models::models::muse::MuseGlimmerModel>(),
    );
    assert_eq!(
        TypeId::of::<sm75_models::spec_dflash2::Qwen4DFlash2GpuDrafter>(),
        TypeId::of::<sm75_models::spec::Qwen4DFlash2GpuDrafter>(),
    );
    assert_eq!(
        TypeId::of::<sm75_models::spec_dflash2::MuseAdaptiveDraftController>(),
        TypeId::of::<sm75_models::models::muse::MuseAdaptiveDraftController>(),
    );
    assert_eq!(
        TypeId::of::<sm75_models::spec_dflash2::SharedLmHeadInt8>(),
        TypeId::of::<sm75_models::spec::SharedLmHeadInt8>(),
    );
    assert_eq!(
        TypeId::of::<sm75_models::spec_dflash2::SharedTargetNvfp4Embed>(),
        TypeId::of::<sm75_models::spec::SharedTargetNvfp4Embed>(),
    );
    assert_eq!(
        TypeId::of::<sm75_models::spec_gpu::Qwen4SpecDrafterGpu>(),
        TypeId::of::<sm75_models::spec::Qwen4SpecDrafterGpu>(),
    );
    assert_eq!(
        TypeId::of::<sm75_models::spec_mtp::Qwen4MtpGpuDrafter>(),
        TypeId::of::<sm75_models::spec::Qwen4MtpGpuDrafter>(),
    );
    assert_eq!(
        TypeId::of::<DeferredSyncDrop<'static>>(),
        TypeId::of::<sm75_models::common::weights::DeferredSyncDrop<'static>>(),
    );
}

#[test]
fn golden_sm75pack_finite_json_recovery_and_abi_determinism() {
    let summary = PackQuantSummary {
        quantized_tensors: 12,
        w8a16_tensors: 4,
        fp16_fallback_tensors: 2,
        sqnr_count: 0,
        sqnr_sum_db: f64::NAN,
        min_sqnr_db: f32::INFINITY,
        saved_vram_bytes: 512 * 1024 * 1024,
    };

    let bytes = serialize_json_finite(&summary).expect("finite JSON serialization must succeed");
    let json_text = std::str::from_utf8(&bytes).expect("serialized JSON must be valid UTF-8");
    assert!(
        !json_text.contains("null"),
        "non-finite f32/f64 must never serialize as JSON null: {json_text}"
    );

    let roundtrip: PackQuantSummary =
        deserialize_json_with_null_f32_recovery(&bytes).expect("finite round-trip must succeed");
    assert_eq!(roundtrip.quantized_tensors, 12);
    assert_eq!(roundtrip.w8a16_tensors, 4);
    assert_eq!(roundtrip.fp16_fallback_tensors, 2);
    assert_eq!(roundtrip.sqnr_count, 0);
    assert!(roundtrip.sqnr_sum_db.is_finite());
    assert!(roundtrip.min_sqnr_db.is_finite());
    assert_eq!(roundtrip.saved_vram_bytes, 512 * 1024 * 1024);

    // Legacy .sm75pack JSON manifests with explicit `null` floats must recover cleanly.
    let legacy_null_json = br#"{
        "quantized_tensors": 8,
        "w8a16_tensors": 1,
        "fp16_fallback_tensors": 0,
        "sqnr_count": 0,
        "sqnr_sum_db": null,
        "min_sqnr_db": null,
        "saved_vram_bytes": 1024
    }"#;
    let recovered: PackQuantSummary =
        deserialize_json_with_null_f32_recovery(legacy_null_json)
            .expect("legacy null float recovery must succeed");
    assert_eq!(recovered.quantized_tensors, 8);
    assert!(recovered.sqnr_sum_db.is_finite());
    assert!(recovered.min_sqnr_db.is_finite());

    // Unified PackLayoutFlags -> u32 ABI word determinism & distinct feature bits.
    let base = build_unified_pack_layout_flags(2, false, false, false, false, false, 0);
    let base_abi = compute_model_pack_abi_u32(base);
    let base_abi_repeat = compute_model_pack_abi_u32(build_unified_pack_layout_flags(
        2, false, false, false, false, false, 0,
    ));
    assert_eq!(base_abi, base_abi_repeat);

    let variants = [
        compute_model_pack_abi_u32(build_unified_pack_layout_flags(
            2, true, false, false, false, false, 0,
        )),
        compute_model_pack_abi_u32(build_unified_pack_layout_flags(
            2, false, true, false, false, false, 0,
        )),
        compute_model_pack_abi_u32(build_unified_pack_layout_flags(
            2, false, false, true, false, false, 0,
        )),
        compute_model_pack_abi_u32(build_unified_pack_layout_flags(
            2, false, false, false, true, false, 0,
        )),
        compute_model_pack_abi_u32(build_unified_pack_layout_flags(
            2, false, false, false, false, true, 0,
        )),
        compute_model_pack_abi_u32(build_unified_pack_layout_flags(
            2, false, false, false, false, false, 3,
        )),
    ];
    for (idx, &abi) in variants.iter().enumerate() {
        assert_ne!(abi, base_abi, "flag variant {idx} must alter ABI word");
        for (other_idx, &other_abi) in variants.iter().enumerate() {
            if idx != other_idx {
                assert_ne!(
                    abi, other_abi,
                    "flag variants {idx} and {other_idx} must occupy distinct ABI bits"
                );
            }
        }
    }
}

#[test]
fn pr22_q38_dense_table_start_contiguous_vs_noncontiguous_and_overflow() {
    // Contiguous sequences (including single nonzero persistent state slot).
    assert_eq!(q38_dense_table_start(&[0]), Some(0));
    assert_eq!(q38_dense_table_start(&[5]), Some(5));
    assert_eq!(q38_dense_table_start(&[0, 1, 2, 3]), Some(0));
    assert_eq!(q38_dense_table_start(&[4, 5, 6]), Some(4));

    // Empty, non-contiguous, duplicated, reversed, negative, and i32::MAX overflow cases.
    assert_eq!(q38_dense_table_start(&[]), None);
    assert_eq!(q38_dense_table_start(&[0, 2]), None);
    assert_eq!(q38_dense_table_start(&[2, 1, 0]), None);
    assert_eq!(q38_dense_table_start(&[1, 1]), None);
    assert_eq!(q38_dense_table_start(&[-1]), None);
    assert_eq!(q38_dense_table_start(&[-1, 0, 1]), None);
    assert_eq!(q38_dense_table_start(&[0, -1]), None);
    assert_eq!(q38_dense_table_start(&[i32::MAX]), Some(i32::MAX as usize));
    assert_eq!(q38_dense_table_start(&[i32::MAX, i32::MIN]), None);
    assert_eq!(q38_dense_table_start(&[i32::MAX, i32::MAX]), None);
}

#[test]
fn pr23_muse_allocated_swa_ckpt_slots_and_transfer_swa_boundary_roundtrip() {
    let rt = CudaRuntime::new_mock(4, DEFAULT_MOCK_T10_MEM_BYTES);
    let mut cfg = Sm75Config {
        arch: ModelArch::MuseGlimmer15_30B,
        quant: QuantScheme::Nvfp4Mixed,
        kv_dtype: KvCacheDType::Fp8,
        enable_prefix_caching: true,
        max_num_seqs: 4,
        topology: ParallelTopology::auto_for_gpus(4, ModelArch::MuseGlimmer15_30B, false),
        ..Default::default()
    };
    cfg.normalize_and_validate().unwrap();

    let ctx = ModelExecutionContext::new(cfg.clone(), 0, 0, Arc::clone(&rt), None).unwrap();
    let mut model = MuseGlimmerModel::new(ctx).unwrap();
    assert_eq!(model.allocated_swa_ckpt_slots(), 4);

    let step = StepPlan {
        step_id: 1,
        sequences: vec![SequenceStep {
            seq_id: 42,
            token_ids: vec![10, 20, 30, 40],
            context_len: 3072,
            is_prefill: true,
            swa_ring_slot: 0,
            ..Default::default()
        }],
        total_tokens: 4,
        is_pure_decode: false,
        spec_k: 0,
        vision: None,
    };
    model.forward_step(&step).unwrap();
    let expected_pos = 3072 % MUSE_SWA_RING_CAP;
    assert_eq!(model.swa_ring_pos_for_slot(0), Some(expected_pos));

    let payload = OnceLock::new();
    assert!(model
        .transfer_swa_boundary(0, 3072, &payload, true)
        .unwrap());
    assert!(payload.get().is_some());
    // Second save into populated OnceLock returns Ok(false).
    assert!(!model
        .transfer_swa_boundary(0, 3072, &payload, true)
        .unwrap());
    // Out-of-bounds slot and zero token count fail closed.
    assert!(!model
        .transfer_swa_boundary(-1, 3072, &payload, false)
        .unwrap());
    assert!(!model
        .transfer_swa_boundary(1, 0, &payload, false)
        .unwrap());
    // Restore into slot 2 reproduces exact saved SWA boundary position.
    assert!(model
        .transfer_swa_boundary(2, 3072, &payload, false)
        .unwrap());
    assert_eq!(model.swa_ring_pos_for_slot(2), Some(expected_pos));
    // Mismatched boundary token count is rejected cleanly.
    assert!(!model
        .transfer_swa_boundary(2, 6144, &payload, false)
        .unwrap());

    // Verify LoadedRealModel::allocated_swa_ckpt_slots() accessor contract (B7-N7 + B7-N6).
    let ctx2 = ModelExecutionContext::new(cfg, 0, 0, rt, None).unwrap();
    let boxed = build_model(ctx2).unwrap();
    let loaded = LoadedRealModel {
        model: boxed,
        allocated_kv_blocks: 128,
        allocated_swa_ckpt_slots: Some(4),
        weights_vram_bytes: 0,
        kv_vram_bytes: 0,
        load_source: "mock".to_string(),
        pack_or_io_ms: 0.0,
        h2d_quant_ms: 0.0,
        kv_alloc_ms: 0.0,
    };
    assert_eq!(loaded.allocated_swa_ckpt_slots(), Some(4));
}

#[test]
fn drift_d1_bounded_penalty_tracker_is_deterministic_past_1024_unique_tokens() {
    let mut t1 = BoundedPenaltyTracker::new(1024);
    let mut t2 = BoundedPenaltyTracker::new(1024);

    // Feed > 2,000 unique tokens with interspersed repeats to force eviction + compaction.
    for step in 0..2500u32 {
        let tok = if step % 17 == 0 {
            step / 17
        } else {
            10_000 + step
        };
        t1.insert(tok);
        t2.insert(tok);
    }

    assert_eq!(t1.len(), 1024);
    assert_eq!(t2.len(), 1024);
    let r1 = t1.recent_tokens_u32();
    let r2 = t2.recent_tokens_u32();
    assert_eq!(r1.len(), 1024);
    assert_eq!(r1, r2, "independent BoundedPenaltyTracker instances must be bit-identical");

    // Most recently inserted token must be at index 0 (step=2499 is divisible by 17 -> 2499/17=147;
    // step=2498 -> 10_000 + 2498 is at index 1).
    assert_eq!(r1[0], 2499 / 17);
    assert_eq!(r1[1], 10_000 + 2498);
    let mut buf1 = vec![0i32; 1024];
    let mut buf2 = vec![0i32; 1024];
    assert_eq!(t1.write_recent_tokens_i32(&mut buf1), 1024);
    assert_eq!(t2.write_recent_tokens_i32(&mut buf2), 1024);
    assert_eq!(buf1, buf2);
}

#[test]
fn drift_d2_token_logprob_entry_clamps_nonfinite_values_to_valid_json() {
    let entry_nan = build_token_logprob_entry_from_slice(
        99,
        &[99, 100, 101],
        &[f32::NEG_INFINITY, f32::NAN, -2.5],
        f32::NAN,
        3,
    );
    assert!(entry_nan.logprob.is_finite());
    assert!(entry_nan.logprob >= MIN_FINITE_LOGPROB);
    for &(_, lp) in &entry_nan.top_logprobs {
        assert!(lp.is_finite());
        assert!(lp >= MIN_FINITE_LOGPROB);
    }
    let json_nan = serde_json::to_string(&entry_nan).expect("entry must serialize to JSON");
    assert!(!json_nan.contains("null"), "logprob JSON must not contain null: {json_nan}");

    let entry_inf = build_token_logprob_entry_from_slice(
        7,
        &[7, 8],
        &[f32::NEG_INFINITY, f32::INFINITY],
        f32::INFINITY,
        2,
    );
    assert!(entry_inf.logprob.is_finite());
    assert!(entry_inf.logprob >= MIN_FINITE_LOGPROB);
    for &(_, lp) in &entry_inf.top_logprobs {
        assert!(lp.is_finite());
        assert!(lp >= MIN_FINITE_LOGPROB);
    }
    let json_inf = serde_json::to_string(&entry_inf).expect("entry must serialize to JSON");
    assert!(!json_inf.contains("null"), "logprob JSON must not contain null: {json_inf}");
}

#[test]
fn p2p_per_tok_arena_slot_elems_preserves_qwen4_invariant_and_scales() {
    // Bit-identical Qwen4 (H=2048) invariant: 64 * 2048 + 64 = 131_136 (16B / 8-FP16 aligned).
    assert_eq!(p2p_per_tok_arena_slot_elems(2048), 131_136);
    assert_eq!(P2P_PER_TOK_ARENA_SLOT_ELEMS, 131_136);
    assert_eq!(p2p_per_tok_arena_slot_elems(0), 131_136);

    // Wider architectures scale proportionally and stay 8-FP16 (16B) aligned.
    let q38 = p2p_per_tok_arena_slot_elems(5120);
    let muse = p2p_per_tok_arena_slot_elems(6656);
    assert_eq!(q38, 64 * 5120 + 64);
    assert_eq!(muse, 64 * 6656 + 64);
    assert_eq!(q38 % 8, 0);
    assert_eq!(muse % 8, 0);
    assert!(muse > q38 && q38 > 131_136);
}

#[test]
fn beta8_model_pack_key_isolates_spec_mode_and_vision_enabled() {
    use sm75_core::SpecMode;
    use sm75_loader::{compute_model_pack_key, ModelPackSpec};

    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let model_dir = std::env::temp_dir().join(format!(
        "sm75_beta8_pack_isolation_{}_{nanos}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&model_dir);
    std::fs::create_dir_all(&model_dir).unwrap();
    std::fs::write(model_dir.join("config.json"), br#"{"hidden_size":2048}"#).unwrap();

    // Minimal valid single-tensor safetensors shard (8-byte LE header len + JSON + 8 zero bytes).
    let header = br#"{"model.norm.weight":{"dtype":"F16","shape":[4],"data_offsets":[0,8]}}"#;
    let mut shard = Vec::with_capacity(8 + header.len() + 8);
    shard.extend_from_slice(&(header.len() as u64).to_le_bytes());
    shard.extend_from_slice(header);
    shard.extend_from_slice(&[0u8; 8]);
    std::fs::write(model_dir.join("model.safetensors"), &shard).unwrap();

    let mut cfg = Sm75Config::default();
    cfg.model_path = model_dir.display().to_string();
    cfg.spec_mode = SpecMode::Off;
    cfg.vision_enabled = false;
    let spec_base = ModelPackSpec::from_config(&cfg, 2, true, false);
    let key_base = compute_model_pack_key(&spec_base).unwrap();

    // SpecMode::Off vs SpecMode::DFlash2 MUST yield identical target pack fingerprint.
    let mut cfg_dflash = cfg.clone();
    cfg_dflash.spec_mode = SpecMode::DFlash2 {
        draft_model_path: "/nonexistent/dflash2".to_string(),
        num_spec_tokens: 7,
        block_size: 8,
    };
    let spec_dflash = ModelPackSpec::from_config(&cfg_dflash, 2, true, false);
    assert!(spec_dflash.draft_dir.is_none());
    let key_dflash = compute_model_pack_key(&spec_dflash).unwrap();
    assert_eq!(key_base.digest_sha256(), key_dflash.digest_sha256());
    assert_eq!(key_base.short_hex(), key_dflash.short_hex());

    // vision_enabled: false vs true MUST yield identical target pack fingerprint.
    let mut cfg_vis = cfg.clone();
    cfg_vis.vision_enabled = true;
    let spec_vis = ModelPackSpec::from_config(&cfg_vis, 2, true, false);
    let key_vis = compute_model_pack_key(&spec_vis).unwrap();
    assert_eq!(key_base.digest_sha256(), key_vis.digest_sha256());
    assert_eq!(key_base.short_hex(), key_vis.short_hex());

    // Combined DFlash2 + vision_enabled=true MUST also hit the exact same target pack.
    let mut cfg_both = cfg_dflash;
    cfg_both.vision_enabled = true;
    let spec_both = ModelPackSpec::from_config(&cfg_both, 2, true, false);
    let key_both = compute_model_pack_key(&spec_both).unwrap();
    assert_eq!(key_base.digest_sha256(), key_both.digest_sha256());

    // SpecMode::Mtp weights live inside target checkpoint shards, so draft_dir stays None
    // and target pack digest matches SpecMode::Off / SpecMode::DFlash2.
    let mut cfg_mtp = cfg.clone();
    cfg_mtp.spec_mode = SpecMode::Mtp { num_spec_tokens: 4 };
    let spec_mtp = ModelPackSpec::from_config(&cfg_mtp, 2, true, false);
    assert!(spec_mtp.draft_dir.is_none());
    let key_mtp = compute_model_pack_key(&spec_mtp).unwrap();
    assert_eq!(key_base.digest_sha256(), key_mtp.digest_sha256());

    // Enabling BIT_INCLUDE_SPEC_DRAFTER in PackLayoutFlags MUST produce a DISTINCT pack key
    // from SpecMode::Off / SpecMode::DFlash2.
    let drafter_flags = sm75_loader::cache::PackLayoutFlags::new(2).with_spec_drafter(true);
    assert_ne!(drafter_flags.to_abi_u32() & sm75_loader::cache::PackLayoutFlags::BIT_INCLUDE_SPEC_DRAFTER, 0);
    let spec_with_drafter = spec_base.clone().with_layout_flags(drafter_flags);
    let key_with_drafter = compute_model_pack_key(&spec_with_drafter).unwrap();
    assert_ne!(key_base.digest_sha256(), key_with_drafter.digest_sha256());
    assert_ne!(key_dflash.digest_sha256(), key_with_drafter.digest_sha256());

    let _ = std::fs::remove_dir_all(&model_dir);
}

#[test]
fn beta8_tuning_moe_top_k_4_8_16_records_fingerprint_and_minimal_cli() {
    use sm75_core::tuning::{
        CliEmitMode, EffectiveRuntimeConfig, HardwareTopologyProfile, ParamSource, RtTuningConfig,
    };

    let hw = HardwareTopologyProfile::reference_4xt10();
    let resolve = |k: Option<usize>| {
        let mut cfg = RtTuningConfig::default();
        cfg.moe_top_k = k;
        EffectiveRuntimeConfig::resolve_with_debug_overrides(
            &cfg,
            &hw,
            ModelArch::Qwen4Moe35BA3B,
            QuantScheme::Nvfp4Mixed,
            Vec::new(),
        )
    };

    let eff_default = resolve(None);
    let eff_4 = resolve(Some(4));
    let eff_8 = resolve(Some(8));
    let eff_16 = resolve(Some(16));

    // All values must be recorded in resolved_params with exact effective value.
    for (eff, expected_k, expected_src) in [
        (&eff_default, 8, ParamSource::Default),
        (&eff_4, 4, ParamSource::Cli),
        (&eff_8, 8, ParamSource::Cli),
        (&eff_16, 16, ParamSource::Cli),
    ] {
        assert_eq!(eff.moe_top_k, Some(expected_k));
        let rec = eff
            .resolved_params
            .iter()
            .find(|p| p.key == "moe_top_k")
            .expect("moe_top_k must be recorded in resolved_params");
        assert_eq!(rec.value, serde_json::json!(expected_k));
        assert_eq!(rec.source, expected_src);
    }

    // Distinct moe_top_k values MUST change config_fingerprint.
    assert_ne!(eff_4.config_fingerprint, eff_8.config_fingerprint);
    assert_ne!(eff_8.config_fingerprint, eff_16.config_fingerprint);
    assert_ne!(eff_4.config_fingerprint, eff_16.config_fingerprint);

    // CliEmitMode::Minimal emits --moe-top-k iff != 8.
    assert!(
        !eff_default
            .to_cli_args(CliEmitMode::Minimal)
            .iter()
            .any(|a| a == "--moe-top-k")
    );
    assert!(
        !eff_8
            .to_cli_args(CliEmitMode::Minimal)
            .iter()
            .any(|a| a == "--moe-top-k")
    );
    assert!(eff_4
        .to_cli_args(CliEmitMode::Minimal)
        .windows(2)
        .any(|w| w[0] == "--moe-top-k" && w[1] == "4"));
    assert!(eff_16
        .to_cli_args(CliEmitMode::Minimal)
        .windows(2)
        .any(|w| w[0] == "--moe-top-k" && w[1] == "16"));
}
