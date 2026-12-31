//! Integration tests for v0.2.2-beta11 Pool-2 QSA10 Indexer INT8 Page-Local SoA sizing,
//! decoupled KV capacity gains, Tier-2 CPU Offload DMA parity, and L3 V5 SSD coexistence.
//!
//! Pure-Rust, deterministic, zero-GPU tests (uses only `sm75-kvcache`, `sm75-core`, `sm75-cuda`,
//! and `serde_json` from `sm75-kvcache`'s existing dependency tree).

use sm75_core::config::{
    DenseQuantMode, LmHeadQuantMode, MoePrefillAccumMode, PrecisionMode, PrefillArDType,
    QsaIndexerDType,
};
use sm75_core::{KvCacheDType, ModelArch, ParallelTopology, QuantScheme, Sm75Config};
use sm75_cuda::{CudaRuntime, DEFAULT_MOCK_T10_MEM_BYTES};
use sm75_kvcache::disk_v5::DEFAULT_QWEN4_POOL2_DTYPE;
use sm75_kvcache::{
    compute_auto_capacity, compute_block_hashes, sha256_hex, AlignedBuf, BlobRef,
    CpuKvOffloadStore, DiskCheckpointManifest, KvCacheManager, KvPoolLayout, ModelPayloadManifest,
    OwnedBlobRead, Qwen4PayloadManifest, V5DiskPrefixStore, DEFAULT_PAGE_SIZE,
};
use std::fs;
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

fn temp_v5_dir(tag: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let dir = std::env::temp_dir().join(format!(
        "sm75_pool2_int8_{tag}_{}_{}",
        std::process::id(),
        nanos
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp dir for V5 coexistence test");
    dir
}

fn pattern_bytes(len: usize, seed: u8) -> Vec<u8> {
    (0..len)
        .map(|i| seed.wrapping_add((i.wrapping_mul(37) ^ (i >> 5)) as u8))
        .collect()
}

fn qwen4_cfg(
    quant: QuantScheme,
    kv_dtype: KvCacheDType,
    tp: u32,
    dcp: u32,
    qsa_indexer_dtype: QsaIndexerDType,
) -> Sm75Config {
    let mut cfg = Sm75Config {
        arch: ModelArch::Qwen4Moe35BA3B,
        quant,
        kv_dtype,
        precision_mode: if qsa_indexer_dtype == QsaIndexerDType::Int8 {
            PrecisionMode::Int8Speed
        } else {
            PrecisionMode::Fp16Quality
        },
        dense_quant: if qsa_indexer_dtype == QsaIndexerDType::Int8 {
            DenseQuantMode::Int8Group128
        } else {
            DenseQuantMode::Fp16
        },
        lm_head_quant: if qsa_indexer_dtype == QsaIndexerDType::Int8 {
            LmHeadQuantMode::W8A16
        } else {
            LmHeadQuantMode::Fp16
        },
        prefill_ar_dtype: if qsa_indexer_dtype == QsaIndexerDType::Int8 {
            PrefillArDType::Int8
        } else {
            PrefillArDType::Fp16
        },
        qsa_indexer_dtype,
        moe_prefill_accum: MoePrefillAccumMode::Auto,
        max_num_seqs: 1,
        max_model_len: -1,
        topology: ParallelTopology {
            tp,
            ep: tp.min(4),
            dcp,
            dp: 1,
        },
        ..Default::default()
    };
    cfg.normalize_and_validate().unwrap();
    cfg
}

#[test]
fn qsa_indexer_dtype_bytes_per_compressed_page_exactness_and_16b_alignment() {
    assert_eq!(QsaIndexerDType::default(), QsaIndexerDType::Fp16);
    assert_eq!(QsaIndexerDType::Fp16.as_str(), "fp16");
    assert_eq!(QsaIndexerDType::Int8.as_str(), "int8");
    assert_eq!(QsaIndexerDType::Fp16.format_tag(), 0);
    assert_eq!(QsaIndexerDType::Int8.format_tag(), 1);
    assert_eq!(QsaIndexerDType::Fp16.manifest_tag(), "fp16");
    assert_eq!(QsaIndexerDType::Int8.manifest_tag(), "int8_soa132");

    for raw in ["", "fp16", "FP16", "lossless", "default"] {
        assert_eq!(QsaIndexerDType::parse_str(raw).unwrap(), QsaIndexerDType::Fp16);
    }
    for raw in ["int8", "INT8", "int8_soa", "int8-soa", "int8_soa132", "i8"] {
        assert_eq!(QsaIndexerDType::parse_str(raw).unwrap(), QsaIndexerDType::Int8);
    }
    assert!(QsaIndexerDType::parse_str("fp8").is_err());

    // DCP 1 / 2 / 4 at page_size=16, compress_ratio=4, idx_dim=128 -> comp_page_size = 4 / 8 / 16.
    let cases = [
        (4u64, 1_024u64, 528u64),
        (8u64, 2_048u64, 1_056u64),
        (16u64, 4_096u64, 2_112u64),
    ];
    for (comp_page_size, expected_fp16, expected_int8) in cases {
        let fp16_b = QsaIndexerDType::Fp16.bytes_per_compressed_page(comp_page_size, 128);
        let int8_b = QsaIndexerDType::Int8.bytes_per_compressed_page(comp_page_size, 128);
        assert_eq!(fp16_b, expected_fp16);
        assert_eq!(int8_b, expected_int8);
        assert_eq!(fp16_b % 16, 0);
        assert_eq!(int8_b % 16, 0);
        // Zero-padding exact SoA formula: comp_page_size * (128 + 4) == comp_page_size * 132.
        assert_eq!(int8_b, comp_page_size * 132);
    }

    // Degenerate zero dims return 0; non-multiple-of-4 comp_page_size still aligns up to 16B.
    assert_eq!(QsaIndexerDType::Int8.bytes_per_compressed_page(0, 128), 0);
    assert_eq!(QsaIndexerDType::Int8.bytes_per_compressed_page(8, 0), 0);
    for cp in 1u64..=32 {
        let b = QsaIndexerDType::Int8.bytes_per_compressed_page(cp, 128);
        assert_eq!(b % 16, 0, "comp_page_size={cp} must stay 16B aligned");
        assert!(b >= cp * 132);
    }
}

#[test]
fn kv_pool_layout_and_auto_capacity_exact_pool2_int8_gains_and_fp16_invariance() {
    // 1. Qwen4 TP4 / DCP2 FP8 KV: 102,400 B -> 92,480 B (+10.73% blocks on identical KV budget).
    let fp8_fp16 = qwen4_cfg(QuantScheme::Fp8, KvCacheDType::Fp8, 4, 2, QsaIndexerDType::Fp16);
    let fp8_int8 = qwen4_cfg(QuantScheme::Fp8, KvCacheDType::Fp8, 4, 2, QsaIndexerDType::Int8);
    let lay_fp8_fp16 = KvPoolLayout::compute(&fp8_fp16, DEFAULT_PAGE_SIZE);
    let lay_fp8_int8 = KvPoolLayout::compute(&fp8_int8, DEFAULT_PAGE_SIZE);

    assert!(lay_fp8_fp16.has_qsa_indexer && lay_fp8_int8.has_qsa_indexer);
    assert_eq!(lay_fp8_fp16.qsa_indexer_dtype, QsaIndexerDType::Fp16);
    assert_eq!(lay_fp8_int8.qsa_indexer_dtype, QsaIndexerDType::Int8);
    assert_eq!(lay_fp8_fp16.main_all_layers_page_bytes, 81_920);
    assert_eq!(lay_fp8_int8.main_all_layers_page_bytes, 81_920);
    assert_eq!(lay_fp8_fp16.indexer_layer_page_bytes, 2_048);
    assert_eq!(lay_fp8_int8.indexer_layer_page_bytes, 1_056);
    assert_eq!(lay_fp8_fp16.indexer_all_layers_page_bytes, 20_480);
    assert_eq!(lay_fp8_int8.indexer_all_layers_page_bytes, 10_560);
    assert_eq!(lay_fp8_fp16.decoupled_page_bytes, 102_400);
    assert_eq!(lay_fp8_int8.decoupled_page_bytes, 92_480);

    let kv_budget = 4u64 * 1024 * 1024 * 1024;
    let plan_fp8_fp16 = compute_auto_capacity(&fp8_fp16, kv_budget, DEFAULT_PAGE_SIZE).unwrap();
    let plan_fp8_int8 = compute_auto_capacity(&fp8_int8, kv_budget, DEFAULT_PAGE_SIZE).unwrap();
    assert_eq!(plan_fp8_fp16.pool1_blocks, plan_fp8_fp16.pool2_blocks);
    assert_eq!(plan_fp8_int8.pool1_blocks, plan_fp8_int8.pool2_blocks);
    let ratio_fp8 = (plan_fp8_int8.pool1_blocks as f64) / (plan_fp8_fp16.pool1_blocks as f64);
    assert!(
        (1.10..=1.115).contains(&ratio_fp8),
        "expected ~+10.7% FP8 KV capacity gain, got ratio={ratio_fp8:.4} ({} -> {})",
        plan_fp8_fp16.pool1_blocks,
        plan_fp8_int8.pool1_blocks
    );

    // 2. Qwen4 TP4 / DCP2 NVFP4 KV: 66,560 B -> 56,640 B (+17.51% blocks on identical KV budget).
    let nv_fp16 = qwen4_cfg(
        QuantScheme::Nvfp4Mixed,
        KvCacheDType::Nvfp4,
        4,
        2,
        QsaIndexerDType::Fp16,
    );
    let nv_int8 = qwen4_cfg(
        QuantScheme::Nvfp4Mixed,
        KvCacheDType::Nvfp4,
        4,
        2,
        QsaIndexerDType::Int8,
    );
    let lay_nv_fp16 = KvPoolLayout::compute(&nv_fp16, DEFAULT_PAGE_SIZE);
    let lay_nv_int8 = KvPoolLayout::compute(&nv_int8, DEFAULT_PAGE_SIZE);

    assert_eq!(lay_nv_fp16.main_all_layers_page_bytes, 46_080);
    assert_eq!(lay_nv_int8.main_all_layers_page_bytes, 46_080);
    assert_eq!(lay_nv_fp16.indexer_all_layers_page_bytes, 20_480);
    assert_eq!(lay_nv_int8.indexer_all_layers_page_bytes, 10_560);
    assert_eq!(lay_nv_fp16.decoupled_page_bytes, 66_560);
    assert_eq!(lay_nv_int8.decoupled_page_bytes, 56_640);

    let plan_nv_fp16 = compute_auto_capacity(&nv_fp16, kv_budget, DEFAULT_PAGE_SIZE).unwrap();
    let plan_nv_int8 = compute_auto_capacity(&nv_int8, kv_budget, DEFAULT_PAGE_SIZE).unwrap();
    assert_eq!(plan_nv_int8.pool1_blocks, plan_nv_int8.pool2_blocks);
    let ratio_nv = (plan_nv_int8.pool1_blocks as f64) / (plan_nv_fp16.pool1_blocks as f64);
    assert!(
        (1.17..=1.185).contains(&ratio_nv),
        "expected ~+17.5% NVFP4 KV capacity gain, got ratio={ratio_nv:.4} ({} -> {})",
        plan_nv_fp16.pool1_blocks,
        plan_nv_int8.pool1_blocks
    );

    // 3. DCP=1 (TP2) and DCP=4 (TP8) exact Pool-2 layer strides.
    let dcp1_fp16 = KvPoolLayout::compute(
        &qwen4_cfg(QuantScheme::Fp8, KvCacheDType::Fp8, 2, 1, QsaIndexerDType::Fp16),
        DEFAULT_PAGE_SIZE,
    );
    let dcp1_int8 = KvPoolLayout::compute(
        &qwen4_cfg(QuantScheme::Fp8, KvCacheDType::Fp8, 2, 1, QsaIndexerDType::Int8),
        DEFAULT_PAGE_SIZE,
    );
    assert_eq!(dcp1_fp16.indexer_layer_page_bytes, 1_024);
    assert_eq!(dcp1_int8.indexer_layer_page_bytes, 528);

    let dcp4_fp16 = KvPoolLayout::compute(
        &qwen4_cfg(QuantScheme::Fp8, KvCacheDType::Fp8, 8, 4, QsaIndexerDType::Fp16),
        DEFAULT_PAGE_SIZE,
    );
    let dcp4_int8 = KvPoolLayout::compute(
        &qwen4_cfg(QuantScheme::Fp8, KvCacheDType::Fp8, 8, 4, QsaIndexerDType::Int8),
        DEFAULT_PAGE_SIZE,
    );
    assert_eq!(dcp4_fp16.indexer_layer_page_bytes, 4_096);
    assert_eq!(dcp4_int8.indexer_layer_page_bytes, 2_112);

    // 4. Default Sm75Config preserves bit-exact Fp16Quality Pool-2 sizing.
    let mut def = Sm75Config::default();
    def.normalize_and_validate().unwrap();
    let lay_def = KvPoolLayout::compute(&def, DEFAULT_PAGE_SIZE);
    assert_eq!(lay_def.qsa_indexer_dtype, QsaIndexerDType::Fp16);
    assert_eq!(lay_def.indexer_layer_page_bytes, 2_048);
    assert_eq!(lay_def.decoupled_page_bytes, 102_400);

    // 5. Non-Qwen4 architectures (Qwen3.8 Dense & Muse-Glimmer) have zero Pool-2 and ignore Int8.
    for (arch, quant) in [
        (ModelArch::Qwen38Dense27B, QuantScheme::Fp8),
        (ModelArch::MuseGlimmer15_30B, QuantScheme::Nvfp4Mixed),
    ] {
        let mut base_cfg = Sm75Config {
            arch,
            quant,
            kv_dtype: KvCacheDType::Fp8,
            topology: ParallelTopology::auto_for_gpus(4, arch, false),
            ..Default::default()
        };
        base_cfg.normalize_and_validate().unwrap();
        let mut forced_int8 = base_cfg.clone();
        forced_int8.qsa_indexer_dtype = QsaIndexerDType::Int8;

        let lay_a = KvPoolLayout::compute(&base_cfg, DEFAULT_PAGE_SIZE);
        let lay_b = KvPoolLayout::compute(&forced_int8, DEFAULT_PAGE_SIZE);
        assert!(!lay_a.has_qsa_indexer && !lay_b.has_qsa_indexer);
        assert_eq!(lay_b.qsa_indexer_dtype, QsaIndexerDType::Fp16);
        assert_eq!(lay_b.indexer_layer_page_bytes, 0);
        assert_eq!(lay_a.decoupled_page_bytes, lay_b.decoupled_page_bytes);
    }
}

#[test]
fn tier2_cpu_offload_dma_roundtrip_with_int8_pool2_page_bytes() {
    let rt = CudaRuntime::new_mock(1, DEFAULT_MOCK_T10_MEM_BYTES);

    for (quant, kv_dtype, expected_page_bytes) in [
        (QuantScheme::Fp8, KvCacheDType::Fp8, 92_480u64),
        (QuantScheme::Nvfp4Mixed, KvCacheDType::Nvfp4, 56_640u64),
    ] {
        let cfg = qwen4_cfg(quant, kv_dtype, 4, 2, QsaIndexerDType::Int8);
        let layout = KvPoolLayout::compute(&cfg, DEFAULT_PAGE_SIZE);
        assert_eq!(layout.decoupled_page_bytes, expected_page_bytes);

        let tiny_budget = layout.gdn_slot_bytes_per_rank
            + layout.ple_slot_bytes_per_rank
            + expected_page_bytes * 4;
        let plan = compute_auto_capacity(&cfg, tiny_budget, DEFAULT_PAGE_SIZE).unwrap();
        assert_eq!(plan.pool1_blocks, 4);
        assert_eq!(plan.pool2_blocks, 4);

        let offload = CpuKvOffloadStore::new(
            &rt,
            (expected_page_bytes as usize) * 8,
            expected_page_bytes as usize,
        )
        .unwrap();
        let mut mgr = KvCacheManager::new_with_gpu_backing(&rt, plan, Some(offload)).unwrap();

        let hashes_a = compute_block_hashes(&(1..=32).collect::<Vec<u32>>(), DEFAULT_PAGE_SIZE, &[]);
        let b0 = mgr.allocate_block_with_eviction().unwrap();
        let b1 = mgr.allocate_block_with_eviction().unwrap();
        let pat0 = pattern_bytes(expected_page_bytes as usize, 0x41);
        let pat1 = pattern_bytes(expected_page_bytes as usize, 0x89);
        mgr.allocator_mut().write_kv_block_payload(b0, &pat0).unwrap();
        mgr.allocator_mut().write_kv_block_payload(b1, &pat1).unwrap();
        mgr.register_computed_blocks(&hashes_a, &[b0, b1], 0, 1.0, None);
        mgr.release_sequence_blocks(&hashes_a, &[b0, b1]);

        // Evict Request A to Tier-2 CPU offload with INT8 Pool-2 page stride.
        let hashes_b =
            compute_block_hashes(&(200..264).collect::<Vec<u32>>(), DEFAULT_PAGE_SIZE, &[]);
        let mut b_ids = Vec::new();
        for _ in 0..4 {
            b_ids.push(mgr.allocate_block_with_eviction().unwrap());
        }
        mgr.register_computed_blocks(&hashes_b, &b_ids, 0, 1.0, None);
        assert_eq!(mgr.stats().gpu_to_cpu_bytes, expected_page_bytes * 2);

        // Release B and restore A back to GPU -> byte-exact Pool-1 + Pool-2 INT8 payload.
        mgr.release_sequence_blocks(&hashes_b, &b_ids);
        let restored = mgr.match_and_restore_prefix(&hashes_a).unwrap();
        assert_eq!(restored.cpu_restored_blocks, 2);
        assert_eq!(mgr.stats().cpu_to_gpu_bytes, expected_page_bytes * 2);

        let mut check0 = vec![0u8; expected_page_bytes as usize];
        let mut check1 = vec![0u8; expected_page_bytes as usize];
        mgr.allocator()
            .read_kv_block_payload(restored.block_ids[0], &mut check0)
            .unwrap();
        mgr.allocator()
            .read_kv_block_payload(restored.block_ids[1], &mut check1)
            .unwrap();
        assert_eq!(check0, pat0);
        assert_eq!(check1, pat1);
    }
}

#[test]
fn qwen4_payload_manifest_legacy_fp16_default_and_int8_soa132_roundtrip() {
    assert_eq!(DEFAULT_QWEN4_POOL2_DTYPE, "fp16");
    assert_eq!(Qwen4PayloadManifest::default().pool2_dtype, "fp16");

    // 1. Legacy pre-beta11 manifest JSON WITHOUT `pool2_dtype` MUST default cleanly to `"fp16"`.
    let legacy_json = serde_json::json!({
        "pool1_qsa_kv": [{ "sha256": sha256_hex(b"p1"), "bytes": 81_920 }],
        "pool2_indexer_k": [{ "sha256": sha256_hex(b"p2-fp16"), "bytes": 20_480 }],
        "pool3_gdn_ssm": [],
        "pool3_gdn_conv": [],
        "pool4_ple_conv": []
    });
    let legacy: Qwen4PayloadManifest = serde_json::from_value(legacy_json).unwrap();
    assert_eq!(legacy.pool2_dtype, "fp16");
    assert_eq!(legacy.pool1_qsa_kv.len(), 1);
    assert_eq!(legacy.pool2_indexer_k[0].bytes, 20_480);

    // 2. Explicit INT8-SoA132 manifest round-trips cleanly inside DiskCheckpointManifest.
    let int8_manifest = DiskCheckpointManifest {
        key: sha256_hex(b"ckpt-int8"),
        identity: sha256_hex(b"id-int8"),
        family: sha256_hex(b"id-int8"),
        kind: "prefix".to_string(),
        length: 4096,
        prefix: "p0".to_string(),
        provenance: "beta11".to_string(),
        kv_dtype: "fp8".to_string(),
        layout: "qwen4".to_string(),
        page_identity: vec![sha256_hex(b"pg0")],
        kv_bundles: Vec::new(),
        prompt_end: false,
        payload: Some(ModelPayloadManifest::Qwen4(Qwen4PayloadManifest {
            pool1_qsa_kv: vec![BlobRef::new(sha256_hex(b"p1"), 81_920)],
            pool2_indexer_k: vec![BlobRef::new(sha256_hex(b"p2-int8"), 10_560)],
            pool3_gdn_ssm: Vec::new(),
            pool3_gdn_conv: Vec::new(),
            pool4_ple_conv: Vec::new(),
            pool2_dtype: QsaIndexerDType::Int8.manifest_tag().to_string(),
        })),
        created_ns: 0,
    };
    let encoded = serde_json::to_string(&int8_manifest).unwrap();
    assert!(encoded.contains("\"pool2_dtype\":\"int8_soa132\""));
    let decoded: DiskCheckpointManifest = serde_json::from_str(&encoded).unwrap();
    match decoded.payload.unwrap() {
        ModelPayloadManifest::Qwen4(q) => {
            assert_eq!(q.pool2_dtype, "int8_soa132");
            assert_eq!(q.pool2_indexer_k[0].bytes, 10_560);
        }
        other => panic!("expected Qwen4 payload, got {other:?}"),
    }
}

#[test]
fn v5_disk_prefix_store_fp16_and_int8_pool2_coexistence_and_zero_cross_read() {
    let dir = temp_v5_dir("coexist");

    // Mirror 3-layer V5 SSD isolation contract:
    // - Legacy/FP16 identity & checkpoint keys remain 100% verbatim (zero invalidation).
    // - Qwen4 INT8 Pool-2 appends `:idx=Int8` to identity & rank-scoped checkpoint key.
    let base_identity_str = "sm75:v5:Qwen4Moe35BA3B:Fp8:tp4:ep4:dcp2:dp1:r0";
    let fp16_identity = sha256_hex(base_identity_str.as_bytes());
    let int8_identity = sha256_hex(format!("{base_identity_str}:idx=Int8").as_bytes());
    assert_ne!(fp16_identity, int8_identity);

    let logical_prefix_key = "prefix-hash-0001:r0";
    let fp16_ckpt_key = sha256_hex(logical_prefix_key.as_bytes());
    let int8_ckpt_key = sha256_hex(format!("{logical_prefix_key}:idx=Int8").as_bytes());
    assert_ne!(fp16_ckpt_key, int8_ckpt_key);

    // Same Pool-1 blob (81,920 B FP8 KV) paired with distinct Pool-2 FP16 (20,480 B) vs INT8 (10,560 B).
    let p1_bytes = pattern_bytes(81_920, 0x10);
    let p2_fp16_bytes = pattern_bytes(20_480, 0x22);
    let p2_int8_bytes = pattern_bytes(10_560, 0x77);
    let r_p1 = BlobRef::from_payload(&p1_bytes);
    let r_p2_fp16 = BlobRef::from_payload(&p2_fp16_bytes);
    let r_p2_int8 = BlobRef::from_payload(&p2_int8_bytes);

    let fp16_manifest = DiskCheckpointManifest {
        key: fp16_ckpt_key.clone(),
        identity: fp16_identity.clone(),
        family: fp16_identity.clone(),
        kind: "prefix".to_string(),
        length: 4096,
        prefix: "p0".to_string(),
        provenance: "fp16_quality".to_string(),
        kv_dtype: "fp8".to_string(),
        layout: "qwen4".to_string(),
        page_identity: vec![sha256_hex(b"pg-0")],
        kv_bundles: vec![r_p1.to_json_value(), r_p2_fp16.to_json_value()],
        prompt_end: false,
        payload: Some(ModelPayloadManifest::Qwen4(Qwen4PayloadManifest {
            pool1_qsa_kv: vec![r_p1.clone()],
            pool2_indexer_k: vec![r_p2_fp16.clone()],
            pool3_gdn_ssm: Vec::new(),
            pool3_gdn_conv: Vec::new(),
            pool4_ple_conv: Vec::new(),
            pool2_dtype: QsaIndexerDType::Fp16.manifest_tag().to_string(),
        })),
        created_ns: 0,
    };

    let int8_manifest = DiskCheckpointManifest {
        key: int8_ckpt_key.clone(),
        identity: int8_identity.clone(),
        family: int8_identity.clone(),
        kind: "prefix".to_string(),
        length: 4096,
        prefix: "p0".to_string(),
        provenance: "int8_speed".to_string(),
        kv_dtype: "fp8".to_string(),
        layout: "qwen4".to_string(),
        page_identity: vec![sha256_hex(b"pg-0")],
        kv_bundles: vec![r_p1.to_json_value(), r_p2_int8.to_json_value()],
        prompt_end: false,
        payload: Some(ModelPayloadManifest::Qwen4(Qwen4PayloadManifest {
            pool1_qsa_kv: vec![r_p1.clone()],
            pool2_indexer_k: vec![r_p2_int8.clone()],
            pool3_gdn_ssm: Vec::new(),
            pool3_gdn_conv: Vec::new(),
            pool4_ple_conv: Vec::new(),
            pool2_dtype: QsaIndexerDType::Int8.manifest_tag().to_string(),
        })),
        created_ns: 0,
    };

    // Session 1: write both FP16 and INT8 entries onto the SAME V5 SSD root.
    {
        let store =
            V5DiskPrefixStore::open_with_quota_bytes(&dir, 64 << 20, 4, 98_304, true).unwrap();
        let writer = store.begin_writer();

        let out_fp16 = store
            .commit_sync(
                writer,
                fp16_manifest.clone(),
                &[
                    (r_p1.sha256.clone(), p1_bytes.clone()),
                    (r_p2_fp16.sha256.clone(), p2_fp16_bytes.clone()),
                ],
            )
            .unwrap();
        assert!(!out_fp16.dedup_hit);

        let out_int8 = store
            .commit_sync(
                writer,
                int8_manifest.clone(),
                &[
                    (r_p1.sha256.clone(), p1_bytes.clone()),
                    (r_p2_int8.sha256.clone(), p2_int8_bytes.clone()),
                ],
            )
            .unwrap();
        assert!(!out_int8.dedup_hit);
        assert_ne!(out_fp16.file_inc, out_int8.file_inc);

        assert_eq!(store.live_checkpoints(), 2);
        assert_eq!(store.file_count(), 2);
        store.release_writer(writer);
    }

    // Session 2 (cold reopen from disk): verify strict namespace isolation & byte-exact restore.
    {
        let store =
            V5DiskPrefixStore::open_with_quota_bytes(&dir, 64 << 20, 4, 98_304, true).unwrap();

        assert_eq!(store.live_checkpoints(), 2);
        assert!(store.has_checkpoint(&fp16_ckpt_key, &fp16_identity));
        assert!(store.has_checkpoint(&int8_ckpt_key, &int8_identity));
        // Zero cross-read between FP16 and INT8 namespaces!
        assert!(!store.has_checkpoint(&fp16_ckpt_key, &int8_identity));
        assert!(!store.has_checkpoint(&int8_ckpt_key, &fp16_identity));
        assert!(store.open_stream(&fp16_ckpt_key, &int8_identity).is_err());
        assert!(store.open_stream(&int8_ckpt_key, &fp16_identity).is_err());

        let fp16_rows = store.list_checkpoints(Some(&fp16_identity), None, u32::MAX, "prefix");
        let int8_rows = store.list_checkpoints(Some(&int8_identity), None, u32::MAX, "prefix");
        assert_eq!(fp16_rows.len(), 1);
        assert_eq!(fp16_rows[0].key, fp16_ckpt_key);
        assert_eq!(int8_rows.len(), 1);
        assert_eq!(int8_rows[0].key, int8_ckpt_key);

        // Restore FP16 checkpoint and verify manifest tag + exact 20,480 B Pool-2 bytes.
        let (loaded_fp16, mut sess_fp16) =
            store.open_stream(&fp16_ckpt_key, &fp16_identity).unwrap();
        match loaded_fp16.payload.as_ref().unwrap() {
            ModelPayloadManifest::Qwen4(q) => {
                assert_eq!(q.pool2_dtype, "fp16");
                assert_eq!(q.pool2_indexer_k[0].bytes, 20_480);
            }
            other => panic!("expected Qwen4 FP16 manifest, got {other:?}"),
        }
        let mut reqs_fp16 = vec![
            OwnedBlobRead {
                digest: r_p1.sha256.clone(),
                expected_bytes: r_p1.bytes,
                buf: AlignedBuf::new(r_p1.bytes as usize).unwrap(),
            },
            OwnedBlobRead {
                digest: r_p2_fp16.sha256.clone(),
                expected_bytes: r_p2_fp16.bytes,
                buf: AlignedBuf::new(r_p2_fp16.bytes as usize).unwrap(),
            },
        ];
        let tel_fp16 = sess_fp16.read_batch_into_aligned_bufs(&mut reqs_fp16).unwrap();
        assert_eq!(tel_fp16.verified_blobs, 2);
        assert_eq!(reqs_fp16[0].buf.as_slice(), p1_bytes.as_slice());
        assert_eq!(reqs_fp16[1].buf.as_slice(), p2_fp16_bytes.as_slice());
        sess_fp16.finish();

        // Restore INT8 checkpoint and verify manifest tag + exact 10,560 B Pool-2 bytes.
        let (loaded_int8, mut sess_int8) =
            store.open_stream(&int8_ckpt_key, &int8_identity).unwrap();
        match loaded_int8.payload.as_ref().unwrap() {
            ModelPayloadManifest::Qwen4(q) => {
                assert_eq!(q.pool2_dtype, "int8_soa132");
                assert_eq!(q.pool2_indexer_k[0].bytes, 10_560);
            }
            other => panic!("expected Qwen4 INT8 manifest, got {other:?}"),
        }
        let mut reqs_int8 = vec![
            OwnedBlobRead {
                digest: r_p1.sha256.clone(),
                expected_bytes: r_p1.bytes,
                buf: AlignedBuf::new(r_p1.bytes as usize).unwrap(),
            },
            OwnedBlobRead {
                digest: r_p2_int8.sha256.clone(),
                expected_bytes: r_p2_int8.bytes,
                buf: AlignedBuf::new(r_p2_int8.bytes as usize).unwrap(),
            },
        ];
        let tel_int8 = sess_int8.read_batch_into_aligned_bufs(&mut reqs_int8).unwrap();
        assert_eq!(tel_int8.verified_blobs, 2);
        assert_eq!(reqs_int8[0].buf.as_slice(), p1_bytes.as_slice());
        assert_eq!(reqs_int8[1].buf.as_slice(), p2_int8_bytes.as_slice());
        sess_int8.finish();
    }

    let _ = fs::remove_dir_all(&dir);
}
