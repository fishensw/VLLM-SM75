//! Zero-copy `memmap2` Safetensors loader, ModelOpt mixed-precision recipe parser,
//! `.sm75pack` v2 streaming binary cache (`SM75PK02`), atomic cache key/lock management,
//! pinned double-buffered parallel-`pread` DMA streaming loader, and single-copy host-shared
//! `PinnedEngramTable`.

pub mod cache;
pub mod engram;
pub mod model_pack;
pub mod pack;
pub mod plan;
pub mod quant_int8;
pub mod real_weights;
pub mod recipe;
pub mod safetensors;
pub mod sha256;
pub mod streaming_budget;

pub use cache::{
    acquire_pack_gc_lock, available_disk_bytes, check_disk_space, cleanup_orphan_pack_locks,
    cleanup_stale_pack_temps, collect_source_shards, count_orphan_pack_locks,
    delete_pack_group_atomic, enforce_pack_cache_quota, file_mtime_secs,
    inspect_pack_cache_directory, is_pure_fp16_quant, parse_pack_group_fingerprint,
    touch_pack_lru, AtomicPackTarget, DraftModelFingerprint, OrphanLockSweepStats,
    PackCacheDirInspection, PackCacheKey, PackDirGroupInfo, PackDirTempInfo, PackFileLock,
    PackQuotaPruneReport, ShardFingerprint, StaleTempCleanupReport, TempFileGuard,
    PACK_CACHE_KEY_DOMAIN_V3, PACK_CACHE_KEY_DOMAIN_V3_EXT, PACK_DISK_HEADROOM_BYTES,
    PACK_GC_LOCK_FILENAME, PACK_WEIGHT_LAYOUT_VERSION,
};
pub use engram::PinnedEngramTable;
pub use model_pack::{
    compute_model_pack_key, pack_async_commit_from_env, pack_cache_disabled_from_env,
    pack_cache_disabled_value, pack_cache_miss_status, probe_model_pack_summary,
    resolve_pack_cache_dir, resolve_pack_cache_dir_with, wait_pending_pack_commits,
    AsyncPackWriter, ModelPackBuilder, ModelPackCommitInfo, ModelPackHydrator, ModelPackKey,
    ModelPackSpec, ModelPackSummary, Nvfp4PackedRecord, PackCacheMode, DEFAULT_PACK_CACHE_SUBDIR,
    DUAL_FP16_PACK_PREFIX, ENV_SM75_PACK_ASYNC_COMMIT, ENV_SM75_PACK_CACHE,
    ENV_SM75_PACK_CACHE_DIR, SPEC_PACK_PREFIX,
};
pub use pack::{
    PackEntryMeta, PackTensorInput, Sm75PackEntry, Sm75PackHeader, Sm75PackManifest,
    Sm75PackReader, Sm75PackWriter, StreamingSm75PackWriter, SM75PACK_FLAG_HAS_PAYLOAD_SHA256,
    SM75PACK_FLAG_REPACKED_SM75, SM75PACK_FORMAT_VERSION, SM75PACK_HEADER_BYTES, SM75PACK_MAGIC,
    SM75PACK_MAGIC_V1, SM75PACK_PAYLOAD_ALIGN, SM75PACK_RESERVED_HEADER_BYTES,
    SM75PACK_SECTION_ALIGN, SM75PACK_WRITE_BUF_BYTES,
};
pub use plan::{
    cgroup_should_drop_pagecache, default_pack_pinned_ring, default_pread_threads,
    is_pagecache_drop_recommended, pread_parallel, read_cgroup_memory_snapshot,
    should_keep_pagecache_from_env, CgroupMemorySnapshot, LoadedGpuTensor, StreamLoadStats,
    StreamingWeightLoader, TensorPlacement, WeightLoadItem, WeightLoadPlan, WeightPlanSummary,
    DEFAULT_PACK_RING_SLOTS, DEFAULT_PACK_RING_SLOT_BYTES,
};
pub use quant_int8::{
    audit_int8_conversion, concat_int8_expert_banks_along_n, concat_int8_flat_along_n,
    decode_scale_bytes_to_f32, dequant_fp8_block_to_f16_bits, fp8_e4m3fn_to_f32, humming_bs_perm,
    is_lm_head_tensor, quantize_bf16_to_int8_g128_flat, quantize_fp16_to_int8_g128_flat,
    quantize_fp8_block128_bytes_to_int8_g128_flat, quantize_fp8_block128_to_int8_g128_flat,
    quantize_fp8_expert_bank_to_int8_g128_flat, quantize_fp8_tensor_to_int8_g128_flat,
    quantize_raw_with_sqnr_gate, resolve_fp8_scale_block_dims, should_never_quantize_fp8_expert,
    should_never_quantize_tensor, Fp8ExpertSource, Int8ConversionAudit, Int8FallbackReason,
    QuantConversionOutcome, QuantInt8ExpertBank, QuantInt8Weight, DEFAULT_INT8_SQNR_MIN_DB,
    INT8_BS_TILE_N, INT8_GROUP_SIZE, INT8_PACK_K,
};
pub use real_weights::{
    bf16_bits_to_f32, bf16_bytes_to_f16_bits, bf16_bytes_to_f32, f16_bits_to_f32, f16_bytes_to_f32,
    f32_to_f16_bits_clamped, transform_humming_nvfp4_weight_scale, CheckpointKind,
    DetectedCheckpoint, Nvfp4WeightBundle, RawTensorSlice, RealCheckpointInspector,
    RealLayerBindingSummary, TensorCheckRecord,
};
pub use recipe::{
    is_never_quantize_protected, wildcard_match, LayerPrecision, ModeloptMixedRecipe,
};
pub use safetensors::{
    encode_safetensors_bytes, SafeDType, SafetensorsRepo, SafetensorsShard, TensorMeta, TensorView,
};
pub use sha256::{sha256_hex, Sha256};
pub use streaming_budget::{
    host_malloc_trim, parse_prefetch_budget_gb_value, prefetch_budget_gb_to_bytes,
    BoundedLayerRawPrefetch, LayerPrefetchHandle, Lease, OwnedLease, PrefetchTensorRequest,
    PrefetchedLayerRaw, PrefetchedTensor, StreamingLoadBudget, DEFAULT_LOAD_PREFETCH_BUDGET_BYTES,
    ENV_SM75_LOAD_PREFETCH_BUDGET_GB,
};

#[cfg(test)]
mod tests {
    use super::*;
    use sm75_core::{ParallelTopology, QuantScheme};
    use sm75_cuda::{CudaRuntime, PinnedRing, DEFAULT_MOCK_T10_MEM_BYTES};
    use std::collections::BTreeMap;
    use std::sync::Arc;

    fn unique_tmp_dir(tag: &str) -> std::path::PathBuf {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let dir = std::env::temp_dir().join(format!(
            "sm75_loader_{tag}_{}_{nanos}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn sha256_matches_nist_vectors() {
        assert_eq!(
            sha256_hex(&Sha256::digest(b"")),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256_hex(&Sha256::digest(b"abc")),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }

    #[test]
    fn safetensors_zero_copy_parsing_and_sharded_index() {
        let w0: [f32; 4] = [1.0, 2.0, 3.0, 4.0];
        let w1: [u16; 6] = [10, 20, 30, 40, 50, 60];
        let mut meta = BTreeMap::new();
        meta.insert("format".to_string(), "pt".to_string());

        let shard0_bytes = encode_safetensors_bytes(
            &[(
                "model.layers.0.mlp.experts.0.down_proj.weight",
                SafeDType::F32,
                &[2, 2],
                bytemuck::cast_slice(&w0),
            )],
            Some(&meta),
        );
        let shard1_bytes = encode_safetensors_bytes(
            &[(
                "lm_head.weight",
                SafeDType::F16,
                &[2, 3],
                bytemuck::cast_slice(&w1),
            )],
            None,
        );

        // Verify in-memory parsing first.
        let mem_shard = SafetensorsShard::from_bytes("mem.safetensors", shard0_bytes.clone()).unwrap();
        assert_eq!(mem_shard.metadata().get("format").map(String::as_str), Some("pt"));
        let view = mem_shard
            .tensor_view("model.layers.0.mlp.experts.0.down_proj.weight")
            .unwrap();
        assert_eq!(view.shape(), &[2, 2]);
        assert_eq!(view.as_typed_slice::<f32>().unwrap(), &w0);

        // Write a real sharded directory with `model.safetensors.index.json` and open via `memmap2`.
        let tmp_dir = unique_tmp_dir("test_sharded");
        std::fs::write(tmp_dir.join("model-00001-of-00002.safetensors"), &shard0_bytes).unwrap();
        std::fs::write(tmp_dir.join("model-00002-of-00002.safetensors"), &shard1_bytes).unwrap();
        let index_json = r#"{
            "metadata": {"total_size": 28},
            "weight_map": {
                "model.layers.0.mlp.experts.0.down_proj.weight": "model-00001-of-00002.safetensors",
                "lm_head.weight": "model-00002-of-00002.safetensors"
            }
        }"#;
        std::fs::write(tmp_dir.join("model.safetensors.index.json"), index_json).unwrap();

        let repo = SafetensorsRepo::open(&tmp_dir).unwrap();
        assert_eq!(repo.shard_count(), 2);
        assert_eq!(repo.tensor_count(), 2);
        assert_eq!(repo.total_tensor_bytes(), 16 + 12);
        let v_lm = repo.tensor_view("lm_head.weight").unwrap();
        assert_eq!(v_lm.as_typed_slice::<u16>().unwrap(), &w1);

        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn modelopt_mixed_recipe_resolves_nvfp4_fp8_fp16_overrides() {
        let hf_quant = r#"{
            "quantization": {
                "quant_algo": "NVFP4",
                "group_size": 16,
                "exclude_modules": ["lm_head", "*conv1d*", "*visual*"],
                "quantized_layers": {
                    "model.layers.3.self_attn.q_proj": {"quant_algo": "FP8"}
                }
            }
        }"#;
        let recipe =
            ModeloptMixedRecipe::from_json_strs(None, Some(hf_quant), QuantScheme::Nvfp4Mixed)
                .unwrap();

        assert_eq!(
            recipe.precision_for_tensor("model.layers.0.mlp.experts.7.down_proj.weight"),
            LayerPrecision::Nvfp4
        );
        assert_eq!(
            recipe.precision_for_tensor("model.layers.3.self_attn.q_proj.weight"),
            LayerPrecision::Fp8
        );
        assert_eq!(
            recipe.precision_for_tensor("lm_head.weight"),
            LayerPrecision::Fp16
        );
        assert_eq!(
            recipe.precision_for_tensor("model.layers.0.mlp.gate.weight"),
            LayerPrecision::Fp16
        );
        assert_eq!(
            recipe.precision_for_tensor("model.layers.0.linear_attn.conv1d.weight"),
            LayerPrecision::Fp16
        );
        assert_eq!(
            recipe.precision_for_tensor("model.layers.0.input_layernorm.weight"),
            LayerPrecision::Fp16
        );
        assert_eq!(
            recipe.precision_for_tensor("visual.blocks.0.attn.qkv.weight"),
            LayerPrecision::Fp16
        );
        // MLP gate_proj is NOT the MoE router gate — stays NVFP4!
        assert_eq!(
            recipe.precision_for_tensor("model.layers.0.mlp.shared_expert.gate_proj.weight"),
            LayerPrecision::Nvfp4
        );
    }

    #[test]
    fn sm75pack_v2_roundtrip_validation_and_pinned_dma_stream() {
        let rt = CudaRuntime::new_mock(4, DEFAULT_MOCK_T10_MEM_BYTES);
        let stream = rt.create_stream().unwrap();
        let mut ring = PinnedRing::double_buffered(&rt, 128).unwrap();

        let expert0: Vec<u8> = (0u8..=255).collect();
        let expert1: Vec<u8> = (0u8..=255).rev().collect();
        let norm: Vec<u8> = vec![0x3c; 64];
        let shard_bytes = encode_safetensors_bytes(
            &[
                (
                    "model.layers.0.mlp.experts.0.down_proj.weight",
                    SafeDType::U8,
                    &[16, 16],
                    &expert0,
                ),
                (
                    "model.layers.0.mlp.experts.1.down_proj.weight",
                    SafeDType::U8,
                    &[16, 16],
                    &expert1,
                ),
                ("model.norm.weight", SafeDType::F16, &[32], &norm),
            ],
            None,
        );
        let shard = SafetensorsShard::from_bytes("model.safetensors", shard_bytes).unwrap();
        let repo = SafetensorsRepo::from_shards(vec![shard]).unwrap();
        let recipe = ModeloptMixedRecipe::default_for_scheme(QuantScheme::Nvfp4Mixed);
        let topo = ParallelTopology {
            tp: 4,
            ep: 4,
            dcp: 2,
            dp: 1,
        };

        let plan_r0 = WeightLoadPlan::build(&repo, &recipe, topo, 0);
        // Rank 0 owns expert 0 + model.norm, skips expert 1.
        assert_eq!(plan_r0.skipped_tensor_count, 1);
        assert_eq!(plan_r0.total_gpu_bytes, 256 + 64);

        let tmp_dir = unique_tmp_dir("pack_v2_roundtrip");
        let pack_path = tmp_dir.join("rank0.sm75pack");

        let mut target = AtomicPackTarget::begin(&pack_path, 4096).unwrap();
        let mut writer = target
            .open_writer(0, topo, plan_r0.fingerprint_sha256, true)
            .unwrap()
            .with_payload_checksum(true)
            .unwrap();
        writer
            .write_tensor(&PackTensorInput {
                name: "model.layers.0.mlp.experts.0.down_proj.weight".to_string(),
                dtype: SafeDType::U8,
                shape: vec![16, 16],
                precision: LayerPrecision::Nvfp4,
                repacked_for_sm75: true,
                bs_is_humming_layout: true,
                scale2: Some(0.25),
                sqnr_fallback_flags: 0x05,
                failed_experts: vec![3, 17],
                quant_kind: "nvfp4_humming".to_string(),
                data: &expert0,
            })
            .unwrap();
        writer
            .write_tensor(&PackTensorInput {
                name: "model.norm.weight".to_string(),
                dtype: SafeDType::F16,
                shape: vec![32],
                precision: LayerPrecision::Fp16,
                repacked_for_sm75: false,
                bs_is_humming_layout: false,
                scale2: None,
                sqnr_fallback_flags: 0,
                failed_experts: Vec::new(),
                quant_kind: "fp16".to_string(),
                data: &norm,
            })
            .unwrap();
        let (_, written_hdr) = target.commit_with_writer(writer).unwrap();
        assert_eq!(written_hdr.format_version, SM75PACK_FORMAT_VERSION);
        assert_eq!(written_hdr.payload_offset, SM75PACK_RESERVED_HEADER_BYTES as u64);
        assert_eq!(written_hdr.payload_offset % (SM75PACK_SECTION_ALIGN as u64), 0);
        assert!(written_hdr.has_payload_checksum());

        let pack_bytes = std::fs::read(&pack_path).unwrap();
        assert_eq!(&pack_bytes[0..8], SM75PACK_MAGIC);

        // Fast zero-tensor-read header check returns manifest + extended metadata.
        let (fast_hdr, manifest) = Sm75PackReader::validate_pack_header(
            &pack_path,
            Some(plan_r0.fingerprint_sha256),
            Some(0),
            Some(topo),
        )
        .unwrap();
        assert_eq!(fast_hdr, written_hdr);
        assert_eq!(manifest.entry_count(), 2);
        let e0 = manifest
            .find_entry("model.layers.0.mlp.experts.0.down_proj.weight")
            .unwrap();
        assert!(e0.bs_is_humming_layout);
        assert_eq!(e0.scale2, Some(0.25));
        assert_eq!(e0.sqnr_fallback_flags, 0x05);
        assert_eq!(e0.failed_experts, vec![3, 17]);
        assert_eq!(e0.quant_kind, "nvfp4_humming");
        assert_eq!(e0.payload_offset % (SM75PACK_PAYLOAD_ALIGN as u64), 0);

        // Wrong fingerprint, rank, or topology MUST be rejected cleanly.
        let bad_fp = [0xAAu8; 32];
        assert!(Sm75PackReader::open_and_validate(&pack_path, bad_fp, 0, topo).is_err());
        assert!(
            Sm75PackReader::open_and_validate(&pack_path, plan_r0.fingerprint_sha256, 1, topo)
                .is_err()
        );
        let bad_topo = ParallelTopology { tp: 2, ..topo };
        assert!(Sm75PackReader::open_and_validate(
            &pack_path,
            plan_r0.fingerprint_sha256,
            0,
            bad_topo
        )
        .is_err());

        // Positional `pread`-backed reader validates optional payload checksum and streams to GPU.
        let reader = Sm75PackReader::open_and_validate(
            &pack_path,
            plan_r0.fingerprint_sha256,
            0,
            topo,
        )
        .unwrap();
        assert!(reader.is_file_backed());
        assert!(reader.tensor_bytes("model.norm.weight").is_none());
        reader.verify_payload_checksum().unwrap();

        let (gpu_tensors, stats) = StreamingWeightLoader::stream_from_pack_with_options(
            &reader, &rt, &mut ring, &stream, 2, true,
        )
        .unwrap();
        assert!(stats.used_pack_cache);
        assert_eq!(stats.tensors_loaded, 2);
        assert_eq!(stats.bytes_transferred, 320);
        assert!(stats.dma_chunks >= 3); // 256 B -> 2 chunks + 64 B -> 1 chunk

        let mut verify_buf = vec![0u8; 256];
        gpu_tensors["model.layers.0.mlp.experts.0.down_proj.weight"]
            .buffer
            .copy_to_host(&mut verify_buf)
            .unwrap();
        assert_eq!(verify_buf, expert0);

        let mut norm_buf = vec![0u8; 64];
        gpu_tensors["model.norm.weight"]
            .buffer
            .copy_to_host(&mut norm_buf)
            .unwrap();
        assert_eq!(norm_buf, norm);

        // `open_mmap_and_validate` and `from_bytes_and_validate` still expose zero-copy slices.
        let mmap_reader = Sm75PackReader::open_mmap_and_validate(
            &pack_path,
            plan_r0.fingerprint_sha256,
            0,
            topo,
        )
        .unwrap();
        assert_eq!(
            mmap_reader.tensor_bytes("model.layers.0.mlp.experts.0.down_proj.weight"),
            Some(expert0.as_slice())
        );
        let mem_reader = Sm75PackReader::from_bytes_and_validate(
            pack_bytes,
            plan_r0.fingerprint_sha256,
            0,
            topo,
        )
        .unwrap();
        assert_eq!(mem_reader.tensor_bytes("model.norm.weight"), Some(norm.as_slice()));

        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn sm75pack_v2_rejects_legacy_v1_and_corrupted_headers() {
        let tmp_dir = unique_tmp_dir("pack_v2_reject");
        let topo = ParallelTopology {
            tp: 4,
            ep: 4,
            dcp: 2,
            dp: 1,
        };
        let fp = [0x42u8; 32];

        // 1. Legacy v1 magic (SM75PK01) MUST be rejected with a clear error.
        let legacy_path = tmp_dir.join("legacy.sm75pack");
        let mut legacy = vec![0u8; SM75PACK_RESERVED_HEADER_BYTES];
        legacy[0..8].copy_from_slice(SM75PACK_MAGIC_V1);
        legacy[8..12].copy_from_slice(&1u32.to_le_bytes());
        std::fs::write(&legacy_path, &legacy).unwrap();
        let err = Sm75PackReader::validate_pack_header(&legacy_path, None, None, None).unwrap_err();
        assert!(err.to_string().contains("SM75PK01"));

        // 2. Truncated file (< 1 MiB) MUST be rejected.
        let trunc_path = tmp_dir.join("truncated.sm75pack");
        let mut trunc = vec![0u8; SM75PACK_HEADER_BYTES];
        trunc[0..8].copy_from_slice(SM75PACK_MAGIC);
        trunc[8..12].copy_from_slice(&SM75PACK_FORMAT_VERSION.to_le_bytes());
        std::fs::write(&trunc_path, &trunc).unwrap();
        assert!(Sm75PackReader::validate_pack_header(&trunc_path, None, None, None).is_err());

        // 3. Valid v2 file with payload checksum -> corrupt manifest & payload bytes.
        let good_path = tmp_dir.join("good.sm75pack");
        let payload = vec![0x5Au8; 512];
        Sm75PackWriter::write_to_file_with_options(
            &good_path,
            0,
            topo,
            fp,
            true,
            true,
            &[PackTensorInput {
                name: "w".to_string(),
                dtype: SafeDType::U8,
                shape: vec![512],
                precision: LayerPrecision::Nvfp4,
                repacked_for_sm75: true,
                bs_is_humming_layout: true,
                scale2: Some(1.0),
                sqnr_fallback_flags: 0,
                failed_experts: Vec::new(),
                quant_kind: "nvfp4".to_string(),
                data: &payload,
            }],
        )
        .unwrap();

        let mut bad_manifest = std::fs::read(&good_path).unwrap();
        bad_manifest[SM75PACK_HEADER_BYTES + 2] ^= 0xFF;
        assert!(Sm75PackReader::from_bytes_and_validate(bad_manifest, fp, 0, topo).is_err());

        let mut bad_version = std::fs::read(&good_path).unwrap();
        bad_version[8..12].copy_from_slice(&99u32.to_le_bytes());
        assert!(Sm75PackReader::from_bytes_and_validate(bad_version, fp, 0, topo).is_err());

        let mut bad_payload = std::fs::read(&good_path).unwrap();
        bad_payload[SM75PACK_RESERVED_HEADER_BYTES + 10] ^= 0x01;
        let reader_bad_payload =
            Sm75PackReader::from_bytes_and_validate(bad_payload, fp, 0, topo).unwrap();
        assert!(reader_bad_payload.verify_payload_checksum().is_err());

        // 4. Duplicate tensor names MUST be rejected by StreamingSm75PackWriter.
        let dup_path = tmp_dir.join("dup.sm75pack");
        let mut writer = StreamingSm75PackWriter::create(&dup_path, 0, topo, fp, false).unwrap();
        let entry = PackTensorInput {
            name: "dup".to_string(),
            dtype: SafeDType::U8,
            shape: vec![4],
            precision: LayerPrecision::Fp16,
            repacked_for_sm75: false,
            bs_is_humming_layout: false,
            scale2: None,
            sqnr_fallback_flags: 0,
            failed_experts: Vec::new(),
            quant_kind: String::new(),
            data: &[1, 2, 3, 4],
        };
        writer.write_tensor(&entry).unwrap();
        assert!(writer.write_tensor(&entry).is_err());

        // 5. Manifest JSON missing new v2 optional fields MUST deserialize cleanly via defaults.
        let minimal_json = r#"{"entries":[{"name":"t","dtype":"F16","shape":[4],"precision":"fp16","repacked_for_sm75":false,"payload_offset":0,"payload_len":8}]}"#;
        let parsed: Sm75PackManifest = serde_json::from_str(minimal_json).unwrap();
        assert_eq!(parsed.entry_count(), 1);
        assert!(!parsed.entries[0].bs_is_humming_layout);
        assert_eq!(parsed.entries[0].scale2, None);
        assert_eq!(parsed.entries[0].sqnr_fallback_flags, 0);
        assert!(parsed.entries[0].failed_experts.is_empty());
        assert_eq!(parsed.entries[0].quant_kind, "");

        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn pack_cache_key_sensitivity_and_canonical_ordering() {
        let base = PackCacheKey {
            model_arch: "qwen4_moe35b_a3b".to_string(),
            tp: 4,
            ep: 4,
            dcp: 2,
            format_version: SM75PACK_FORMAT_VERSION,
            humming_abi_version: 2,
            dense_quant: "int8-group128".to_string(),
            lm_head_quant: "w8a16".to_string(),
            int8_sqnr_min_db: 35.0,
            has_humming_int8: true,
            decode_w8a8: false,
            config_json_raw: br#"{"hidden_size":2048}"#.to_vec(),
            source_shards: vec![
                ShardFingerprint {
                    name: "model-00001.safetensors".to_string(),
                    size: 1000,
                    mtime_secs: 1700000001,
                },
                ShardFingerprint {
                    name: "model-00002.safetensors".to_string(),
                    size: 2000,
                    mtime_secs: 1700000002,
                },
            ],
            draft_model: Some(DraftModelFingerprint {
                dir_name: "dflash2-draft".to_string(),
                config_json_sha256: Some(Sha256::digest(b"{}")),
                config_json_len: 2,
                shards: vec![ShardFingerprint {
                    name: "model.safetensors".to_string(),
                    size: 500,
                    mtime_secs: 1700000010,
                }],
            }),
        };

        let base_hex = base.digest_hex();
        assert_eq!(base_hex.len(), 64);
        assert_eq!(base.short_hex(), &base_hex[..16]);

        // Reordered shards MUST yield identical digest.
        let mut reordered = base.clone();
        reordered.source_shards.reverse();
        assert_eq!(reordered.digest_sha256(), base.digest_sha256());

        // -0.0 and +0.0 SQNR thresholds MUST yield identical digest.
        let mut pos_zero = base.clone();
        pos_zero.int8_sqnr_min_db = 0.0;
        let mut neg_zero = base.clone();
        neg_zero.int8_sqnr_min_db = -0.0;
        assert_eq!(pos_zero.digest_sha256(), neg_zero.digest_sha256());

        // V3: `dcp` is a KV-only axis and MUST NOT invalidate weight `.sm75pack` keys.
        let mut dcp_changed = base.clone();
        dcp_changed.dcp = 1;
        assert_eq!(dcp_changed.digest_sha256(), base.digest_sha256());

        // Every single weight-layout / quant / shard mutation MUST invalidate the fingerprint.
        let mut variants = Vec::new();
        macro_rules! push_var {
            ($mutate:expr) => {{
                let mut k = base.clone();
                let mutate: fn(&mut PackCacheKey) = $mutate;
                mutate(&mut k);
                variants.push(k);
            }};
        }
        push_var!(|k: &mut PackCacheKey| k.model_arch = "qwen38_dense27b".to_string());
        push_var!(|k: &mut PackCacheKey| k.tp = 2);
        push_var!(|k: &mut PackCacheKey| k.ep = 1);
        push_var!(|k: &mut PackCacheKey| k.format_version = 3);
        push_var!(|k: &mut PackCacheKey| k.humming_abi_version = 3);
        push_var!(|k: &mut PackCacheKey| k.dense_quant = "fp16".to_string());
        push_var!(|k: &mut PackCacheKey| k.lm_head_quant = "int8-group128".to_string());
        push_var!(|k: &mut PackCacheKey| k.int8_sqnr_min_db = 35.5);
        push_var!(|k: &mut PackCacheKey| k.has_humming_int8 = false);
        push_var!(|k: &mut PackCacheKey| k.decode_w8a8 = true);
        push_var!(|k: &mut PackCacheKey| k.config_json_raw = br#"{"hidden_size":2049}"#.to_vec());
        push_var!(|k: &mut PackCacheKey| k.source_shards[0].size += 1);
        push_var!(|k: &mut PackCacheKey| k.source_shards[0].mtime_secs += 1);
        push_var!(|k: &mut PackCacheKey| k.source_shards[0].name = "other.safetensors".to_string());
        push_var!(|k: &mut PackCacheKey| k.draft_model = None);
        push_var!(|k: &mut PackCacheKey| {
            if let Some(d) = k.draft_model.as_mut() {
                d.shards[0].mtime_secs += 1;
            }
        });
        push_var!(|k: &mut PackCacheKey| {
            if let Some(d) = k.draft_model.as_mut() {
                d.dir_name = "dspark-draft".to_string();
            }
        });

        for (idx, var) in variants.iter().enumerate() {
            assert_ne!(
                var.digest_sha256(),
                base.digest_sha256(),
                "cache key variant #{idx} failed to change SHA-256 digest"
            );
        }
    }

    #[test]
    fn atomic_pack_target_commit_and_drop_cleanup() {
        let tmp_dir = unique_tmp_dir("atomic_target");
        let final_path = tmp_dir.join("rank0.sm75pack");
        let topo = ParallelTopology {
            tp: 4,
            ep: 4,
            dcp: 2,
            dp: 1,
        };
        let fp = [0x11u8; 32];

        // Dropped uncommitted target MUST clean up `.tmp-*` and leave no final file.
        let leaked_tmp = {
            let target = AtomicPackTarget::begin(&final_path, 1024).unwrap();
            let p = target.temp_path().to_path_buf();
            assert!(p.exists());
            p
        };
        assert!(!leaked_tmp.exists());
        assert!(!final_path.exists());

        // Committed target atomically publishes `.sm75pack` with zero leftover temp files.
        let mut target = AtomicPackTarget::begin(&final_path, 1024).unwrap();
        let tmp_name = target.temp_path().to_path_buf();
        let mut writer = target.open_writer(0, topo, fp, true).unwrap();
        writer
            .write_tensor(&PackTensorInput {
                name: "x".to_string(),
                dtype: SafeDType::U8,
                shape: vec![16],
                precision: LayerPrecision::Fp16,
                repacked_for_sm75: false,
                bs_is_humming_layout: false,
                scale2: None,
                sqnr_fallback_flags: 0,
                failed_experts: Vec::new(),
                quant_kind: String::new(),
                data: &[7u8; 16],
            })
            .unwrap();
        let (committed, _) = target.commit_with_writer(writer).unwrap();
        assert_eq!(committed, final_path);
        assert!(final_path.exists());
        assert!(!tmp_name.exists());

        // Overflowing disk headroom check MUST return Err cleanly.
        assert!(check_disk_space(&tmp_dir, u64::MAX).is_err());

        // Disarmed TempFileGuard MUST retain file.
        let keep_path = tmp_dir.join("keep.bin");
        std::fs::write(&keep_path, b"ok").unwrap();
        {
            let mut g = TempFileGuard::new(keep_path.clone());
            let _ = g.disarm();
        }
        assert!(keep_path.exists());

        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn pread_parallel_multi_chunk_and_cgroup_pagecache_policy() {
        let tmp_dir = unique_tmp_dir("pread_parallel");
        let pack_path = tmp_dir.join("big.sm75pack");
        let topo = ParallelTopology {
            tp: 2,
            ep: 1,
            dcp: 1,
            dp: 1,
        };
        let fp = [0x77u8; 32];
        let size = 3 * 1024 * 1024 + 137; // > 2 MiB exercises multi-thread Rayon pread
        let data: Vec<u8> = (0..size).map(|i| ((i * 31 + 7) & 0xFF) as u8).collect();

        Sm75PackWriter::write_to_file(
            &pack_path,
            0,
            topo,
            fp,
            true,
            &[PackTensorInput {
                name: "big_tensor".to_string(),
                dtype: SafeDType::U8,
                shape: vec![size],
                precision: LayerPrecision::Nvfp4,
                repacked_for_sm75: true,
                bs_is_humming_layout: false,
                scale2: None,
                sqnr_fallback_flags: 0,
                failed_experts: Vec::new(),
                quant_kind: "nvfp4".to_string(),
                data: &data,
            }],
        )
        .unwrap();

        let reader = Sm75PackReader::open_and_validate(&pack_path, fp, 0, topo).unwrap();
        let entry = reader.entry("big_tensor").unwrap();
        let file_off = reader.entry_file_offset(entry).unwrap();
        let mut out = vec![0u8; size];
        pread_parallel(&reader, file_off, &mut out, 4).unwrap();
        assert_eq!(out, data);

        let rt = CudaRuntime::new_mock(2, DEFAULT_MOCK_T10_MEM_BYTES);
        let stream = rt.create_stream().unwrap();
        let mut ring = PinnedRing::double_buffered(&rt, 1024 * 1024).unwrap();
        let (gpu, stats) = StreamingWeightLoader::stream_from_pack_with_options(
            &reader, &rt, &mut ring, &stream, 4, false,
        )
        .unwrap();
        assert_eq!(stats.tensors_loaded, 1);
        assert_eq!(stats.bytes_transferred, size as u64);
        assert_eq!(stats.pread_threads, 4);
        let mut gpu_out = vec![0u8; size];
        gpu["big_tensor"].buffer.copy_to_host(&mut gpu_out).unwrap();
        assert_eq!(gpu_out, data);

        // Cgroup page-cache drop policy checks.
        let low = CgroupMemorySnapshot {
            current_bytes: 10 * 1024 * 1024 * 1024,
            max_bytes: Some(64 * 1024 * 1024 * 1024),
            source: "cgroup_v2",
        };
        assert!(!cgroup_should_drop_pagecache(Some(&low), 0));
        assert!(!cgroup_should_drop_pagecache(Some(&low), 256 * 1024 * 1024));
        assert!(cgroup_should_drop_pagecache(Some(&low), 20 * 1024 * 1024 * 1024));

        let high = CgroupMemorySnapshot {
            current_bytes: 50 * 1024 * 1024 * 1024,
            max_bytes: Some(64 * 1024 * 1024 * 1024),
            source: "cgroup_v2",
        };
        assert!(cgroup_should_drop_pagecache(Some(&high), 1024));
        assert!(cgroup_should_drop_pagecache(None, 2 * 1024 * 1024 * 1024));
        assert!(!cgroup_should_drop_pagecache(None, 64 * 1024 * 1024));
        assert!(!is_pagecache_drop_recommended(20 * 1024 * 1024 * 1024, true));

        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn pinned_engram_table_single_copy_multithread_sharing() {
        let rt = CudaRuntime::new_mock(4, DEFAULT_MOCK_T10_MEM_BYTES);
        let num_rows = 64usize;
        let embed_dim = 16usize; // 16 * 2 B (FP16) = 32 B/row
        let mut raw = vec![0u8; num_rows * embed_dim * 2];
        for r in 0..num_rows {
            let start = r * embed_dim * 2;
            for b in 0..(embed_dim * 2) {
                raw[start + b] = ((r + b) & 0xFF) as u8;
            }
        }

        let table =
            PinnedEngramTable::from_bytes(&rt, num_rows, embed_dim, SafeDType::F16, &raw).unwrap();
        let base_addr = table.raw_addr();

        // Spawn 4 simulated GPU worker threads all sharing ONE Arc<PinnedEngramTable> (zero copy!).
        let mut handles = Vec::new();
        for worker_rank in 0..4u32 {
            let shared = Arc::clone(&table);
            handles.push(std::thread::spawn(move || {
                assert_eq!(shared.raw_addr(), base_addr);
                let toks = [worker_rank, worker_rank + 10, worker_rank + 20];
                let gathered = shared.gather_rows_to_vec(&toks).unwrap();
                assert_eq!(gathered.len(), 3 * 32);
                assert_eq!(&gathered[0..32], shared.row_bytes(worker_rank).unwrap());
                assert_eq!(&gathered[64..96], shared.row_bytes(worker_rank + 20).unwrap());
            }));
        }
        for h in handles {
            h.join().unwrap();
        }
        assert_eq!(Arc::strong_count(&table), 1);
    }

    fn f32_to_bf16_le_bytes(vals: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 2);
        for &v in vals {
            let bits = (v.to_bits() >> 16) as u16;
            out.extend_from_slice(&bits.to_le_bytes());
        }
        out
    }

    fn synth_fp8_e4m3(n: usize, k: usize, seed: usize) -> Vec<u8> {
        // Use valid finite normal FP8 E4M3 codes spanning [-1.5, +1.5] around 0x30..0x3F.
        let palette: [u8; 16] = [
            0x30, 0x31, 0x32, 0x33, 0x34, 0x35, 0x36, 0x37,
            0xB0, 0xB1, 0xB2, 0xB3, 0xB4, 0xB5, 0xB6, 0xB7,
        ];
        let mut out = vec![0u8; n * k];
        for i in 0..(n * k) {
            out[i] = palette[(i * 7 + seed * 13 + (i >> 5)) & 0x0F];
        }
        out
    }

    #[test]
    fn qwen4_fp8_recipe_expert_bank_sqnr_fallback_and_concat() {
        let (n, k) = (64usize, 128usize);
        let e0_w = synth_fp8_e4m3(n, k, 1);
        let e1_w = synth_fp8_e4m3(n, k, 2);
        let mut e2_w_nan = synth_fp8_e4m3(n, k, 3);
        e2_w_nan[17] = 0x7F; // OCP E4M3FN NaN triggers per-expert fallback.
        let sinv_f32 = [0.05f32];
        let sinv_bytes: &[u8] = bytemuck::cast_slice(&sinv_f32);
        let sinv_bf16 = f32_to_bf16_le_bytes(&[0.05f32]);

        let tmp_dir = unique_tmp_dir("r2_qwen4_fp8");

        let bf16_small = f32_to_bf16_le_bytes(&vec![0.1f32; 64 * 128]);
        let alog = [0.1f32; 4];
        let dt = f32_to_bf16_le_bytes(&[0.2f32; 4]);
        let conv = f32_to_bf16_le_bytes(&vec![0.1f32; 8 * 4]);
        let hc_n = f32_to_bf16_le_bytes(&vec![0.1f32; 32]);
        let hc_d = f32_to_bf16_le_bytes(&vec![0.02f32; 4 * 32]);
        let gate_r = f32_to_bf16_le_bytes(&vec![0.05f32; 2 * 8]);

        let shard = encode_safetensors_bytes(
            &[
                ("model.language_model.embed_tokens.weight", SafeDType::BF16, &[64, 128], &bf16_small),
                ("model.language_model.layers.0.linear_attn.in_proj_qkv.weight", SafeDType::BF16, &[64, 128], &bf16_small),
                ("model.language_model.layers.0.linear_attn.A_log", SafeDType::F32, &[4], bytemuck::cast_slice(&alog)),
                ("model.language_model.layers.0.linear_attn.dt_bias", SafeDType::BF16, &[4], &dt),
                ("model.language_model.layers.0.linear_attn.conv1d.weight", SafeDType::BF16, &[8, 1, 4], &conv),
                ("model.language_model.layers.0.linear_attn.out_proj.weight", SafeDType::BF16, &[64, 128], &bf16_small),
                ("model.language_model.layers.0.attn_hyper_connection.hc_norm.weight", SafeDType::BF16, &[32], &hc_n),
                ("model.language_model.layers.0.attn_hyper_connection.input_mix_weight_down.weight", SafeDType::BF16, &[4, 32], &hc_d),
                ("model.language_model.layers.0.attn_hyper_connection.input_mix_weight_up.weight", SafeDType::BF16, &[32, 4], &hc_d),
                ("model.language_model.layers.0.attn_hyper_connection.block_inject_weight.weight", SafeDType::BF16, &[4, 32], &hc_d),
                ("model.language_model.layers.0.mlp.gate.weight", SafeDType::BF16, &[2, 8], &gate_r),
                ("model.language_model.layers.0.mlp.experts.0.gate_proj.weight", SafeDType::F8E4M3, &[64, 128], &e0_w),
                ("model.language_model.layers.0.mlp.experts.0.gate_proj.weight_scale_inv", SafeDType::F32, &[1, 1], sinv_bytes),
                ("model.language_model.layers.0.mlp.experts.0.up_proj.weight", SafeDType::F8E4M3, &[64, 128], &e1_w),
                ("model.language_model.layers.0.mlp.experts.0.up_proj.weight_scale_inv", SafeDType::BF16, &[1, 1], &sinv_bf16),
                ("model.language_model.layers.0.mlp.experts.1.gate_proj.weight", SafeDType::F8E4M3, &[64, 128], &e1_w),
                ("model.language_model.layers.0.mlp.experts.1.gate_proj.weight_scale_inv", SafeDType::F32, &[1, 1], sinv_bytes),
                ("model.language_model.layers.0.mlp.experts.1.up_proj.weight", SafeDType::F8E4M3, &[64, 128], &e0_w),
                ("model.language_model.layers.0.mlp.experts.1.up_proj.weight_scale_inv", SafeDType::F32, &[1, 1], sinv_bytes),
                ("model.language_model.layers.0.mlp.experts.2.gate_proj.weight", SafeDType::F8E4M3, &[64, 128], &e2_w_nan),
                ("model.language_model.layers.0.mlp.experts.2.gate_proj.weight_scale_inv", SafeDType::F32, &[1, 1], sinv_bytes),
                ("model.language_model.layers.0.mlp.experts.0.down_proj.weight", SafeDType::F8E4M3, &[64, 128], &e0_w),
                ("model.language_model.layers.0.mlp.experts.0.down_proj.weight_scale_inv", SafeDType::F32, &[1, 1], sinv_bytes),
            ],
            None,
        );
        std::fs::write(tmp_dir.join("model.safetensors"), &shard).unwrap();
        std::fs::write(
            tmp_dir.join("config.json"),
            r#"{"quantization_config":{"quant_method":"fp8","weight_block_size":[128,128],"modules_to_not_convert":["*indexer*"]}}"#,
        )
        .unwrap();

        let insp = RealCheckpointInspector::open(&tmp_dir).unwrap();
        let det = insp.detect_model_arch();
        assert_eq!(det.kind, CheckpointKind::Qwen4Fp8);
        assert_eq!(det.moe_weight_dtype, Some(SafeDType::F8E4M3));
        assert_eq!(det.dense_weight_dtype, Some(SafeDType::BF16));

        let (recipe, block) = insp.load_recipe().unwrap();
        assert_eq!(block, (128, 128));
        assert_eq!(
            recipe.precision_for_tensor("model.language_model.layers.0.mlp.experts.0.gate_proj.weight"),
            LayerPrecision::Fp8
        );
        assert_eq!(
            recipe.precision_for_tensor("model.language_model.layers.0.mlp.experts.0.gate_proj.weight_scale_inv"),
            LayerPrecision::Fp32
        );
        assert_eq!(
            recipe.precision_for_tensor("model.language_model.layers.0.mlp.gate.weight"),
            LayerPrecision::Fp16
        );
        assert_eq!(
            recipe.precision_for_tensor("model.language_model.layers.3.self_attn.index_qk_proj.weight"),
            LayerPrecision::Fp16
        );

        // Existing dense lock keeps experts blocked; explicit FP8 expert guard allows F8E4M3+scale_inv.
        assert!(should_never_quantize_tensor(
            "model.language_model.layers.0.mlp.experts.0.gate_proj.weight",
            64,
            128
        ));
        assert!(!should_never_quantize_fp8_expert(
            "model.language_model.layers.0.mlp.experts.0.gate_proj.weight",
            SafeDType::F8E4M3,
            true,
            64,
            128
        ));
        assert!(should_never_quantize_fp8_expert(
            "model.language_model.layers.0.mlp.experts.0.gate_proj.weight",
            SafeDType::U8,
            true,
            64,
            128
        ));

        // Bank [0, 1] passes SQNR >= 35 dB and concatenates cleanly into w13 [2, K/16, 128, 16].
        let gate_bank = insp
            .load_fp8_expert_bank_int8_g128(
                "model.language_model.layers.0.mlp.experts",
                "gate_proj",
                &[0, 1],
                block,
                true,
                35.0,
            )
            .unwrap();
        assert!(gate_bank.all_passed);
        assert!(gate_bank.bs_is_humming_layout);
        let up_bank = insp
            .load_fp8_expert_bank_int8_g128(
                "model.language_model.layers.0.mlp.experts",
                "up_proj",
                &[0, 1],
                block,
                true,
                35.0,
            )
            .unwrap();
        assert!(up_bank.all_passed);
        let w13 = concat_int8_expert_banks_along_n(&gate_bank, &up_bank).unwrap();
        assert_eq!(w13.num_experts, 2);
        assert_eq!(w13.n, 128);
        assert_eq!(w13.k, 128);
        assert!(w13.all_passed);

        // Expert 2 has NaN -> bank flags `all_passed == false` and identifies expert 2.
        let bad_bank = insp
            .load_fp8_expert_bank_int8_g128(
                "model.language_model.layers.0.mlp.experts",
                "gate_proj",
                &[0, 2],
                block,
                true,
                35.0,
            )
            .unwrap();
        assert!(!bad_bank.all_passed);
        assert_eq!(bad_bank.failed_experts, vec![2]);

        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn qwen38_nvfp4_mixed_precision_detection_and_recipe_and_dspark() {
        let tmp_dir = unique_tmp_dir("r2_qwen38_nvfp4");

        let fp8_w = synth_fp8_e4m3(64, 128, 5);
        let s_inv = [0.04f32];
        let nvfp4_w = vec![0x21u8; 64 * 64]; // [N=64, K/2=64] -> K=128
        let nvfp4_s = vec![0x38u8; 64 * 8];  // [N=64, K/16=8]
        let nvfp4_s2 = [0.25f32];
        let in_s = [0.5f32];
        let bf16_w = f32_to_bf16_le_bytes(&vec![0.05f32; 64 * 128]);
        let alog = [0.1f32; 4];
        let dt = f32_to_bf16_le_bytes(&[0.2f32; 4]);
        let conv = f32_to_bf16_le_bytes(&vec![0.1f32; 8 * 4]);

        let shard = encode_safetensors_bytes(
            &[
                ("model.language_model.embed_tokens.weight", SafeDType::BF16, &[64, 128], &bf16_w),
                ("lm_head.weight", SafeDType::U8, &[64, 64], &nvfp4_w),
                ("lm_head.weight_scale", SafeDType::F8E4M3, &[64, 8], &nvfp4_s),
                ("lm_head.weight_scale_2", SafeDType::F32, &[], bytemuck::cast_slice(&nvfp4_s2)),
                ("lm_head.input_scale", SafeDType::F32, &[], bytemuck::cast_slice(&in_s)),
                ("model.language_model.layers.0.linear_attn.in_proj_qkv.weight", SafeDType::F8E4M3, &[64, 128], &fp8_w),
                ("model.language_model.layers.0.linear_attn.in_proj_qkv.weight_scale", SafeDType::F32, &[], bytemuck::cast_slice(&s_inv)),
                ("model.language_model.layers.0.linear_attn.A_log", SafeDType::F32, &[4], bytemuck::cast_slice(&alog)),
                ("model.language_model.layers.0.linear_attn.dt_bias", SafeDType::BF16, &[4], &dt),
                ("model.language_model.layers.0.linear_attn.conv1d.weight", SafeDType::BF16, &[8, 1, 4], &conv),
                ("model.language_model.layers.0.linear_attn.out_proj.weight", SafeDType::F8E4M3, &[64, 128], &fp8_w),
                ("model.language_model.layers.0.linear_attn.out_proj.weight_scale_inv", SafeDType::F32, &[1, 1], bytemuck::cast_slice(&s_inv)),
                ("model.language_model.layers.0.mlp.gate_proj.weight", SafeDType::U8, &[64, 64], &nvfp4_w),
                ("model.language_model.layers.0.mlp.gate_proj.weight_scale", SafeDType::F8E4M3, &[64, 8], &nvfp4_s),
                ("model.language_model.layers.0.mlp.gate_proj.weight_scale_2", SafeDType::F32, &[], bytemuck::cast_slice(&nvfp4_s2)),
                ("model.language_model.layers.0.mlp.gate_proj.input_scale", SafeDType::F32, &[], bytemuck::cast_slice(&in_s)),
                ("mtp.layers.0.self_attn.q_proj.weight", SafeDType::BF16, &[64, 128], &bf16_w),
            ],
            None,
        );
        std::fs::write(tmp_dir.join("model.safetensors"), &shard).unwrap();
        std::fs::write(
            tmp_dir.join("hf_quant_config.json"),
            r#"{"quantization":{"quant_algo":"MIXED_PRECISION","exclude_modules":["*mtp*"]}}"#,
        )
        .unwrap();

        let insp = RealCheckpointInspector::open(&tmp_dir).unwrap();
        let det = insp.detect_model_arch();
        // MUST detect Qwen38Nvfp4 even though linear_attn.in_proj_qkv is FP8!
        assert_eq!(det.kind, CheckpointKind::Qwen38Nvfp4);
        assert!(det.has_mtp);

        let (recipe, block) = insp.load_recipe().unwrap();
        assert_eq!(
            recipe.precision_for_tensor("model.language_model.layers.0.mlp.gate_proj.weight"),
            LayerPrecision::Nvfp4
        );
        assert_eq!(
            recipe.precision_for_tensor("lm_head.weight"),
            LayerPrecision::Nvfp4
        );
        assert_eq!(
            recipe.precision_for_tensor("lm_head.weight_scale_2"),
            LayerPrecision::Fp32
        );
        assert_eq!(
            recipe.precision_for_tensor("model.language_model.layers.0.linear_attn.in_proj_qkv.weight"),
            LayerPrecision::Fp8
        );
        assert_eq!(
            recipe.precision_for_tensor("model.language_model.layers.0.linear_attn.in_proj_qkv.weight_scale"),
            LayerPrecision::Fp32
        );
        assert_eq!(
            recipe.precision_for_tensor("mtp.layers.0.self_attn.q_proj.weight"),
            LayerPrecision::Fp16
        );

        let nvfp4 = insp
            .read_nvfp4_linear_bundle("model.language_model.layers.0.mlp.gate_proj")
            .unwrap();
        assert_eq!((nvfp4.shape_n, nvfp4.shape_k), (64, 128));
        assert_eq!(nvfp4.weight_scale_humming.len(), 64 * 8);
        assert_eq!(nvfp4.weight_scale_2, 0.25);
        assert_eq!(nvfp4.input_scale, Some(0.5));

        let (outcome, audit) = insp
            .read_linear_as_int8_g128_or_fallback(
                "model.language_model.layers.0.linear_attn.in_proj_qkv.weight",
                true,
                35.0,
                block,
                false,
            )
            .unwrap();
        assert!(outcome.is_int8());
        assert!(audit.accepted_int8);

        let (nv_outcome, nv_audit) = insp
            .read_linear_as_int8_g128_or_fallback(
                "model.language_model.layers.0.mlp.gate_proj.weight",
                true,
                35.0,
                block,
                false,
            )
            .unwrap();
        assert!(!nv_outcome.is_int8());
        assert_eq!(nv_audit.fallback_reason, Int8FallbackReason::AlreadyNvfp4);

        let topo = ParallelTopology { tp: 1, ep: 1, dcp: 1, dp: 1 };
        let plan = WeightLoadPlan::build_from_inspector(&insp, &recipe, topo, 0).unwrap();
        let sum = plan.summary();
        assert!(sum.fp8_tensor_count >= 2);
        assert!(sum.nvfp4_tensor_count >= 2);

        let _ = std::fs::remove_dir_all(&tmp_dir);

        // DSparkDraftModel (5L qwen3 full_attention) detection check.
        let ds_dir = unique_tmp_dir("r2_dspark");
        let tiny_bf16 = f32_to_bf16_le_bytes(&[0.1f32; 8]);
        let ds_shard = encode_safetensors_bytes(
            &[
                ("model.layers.0.self_attn.q_proj.weight", SafeDType::BF16, &[4, 2], &tiny_bf16),
                ("model.layers.0.self_attn.k_proj.weight", SafeDType::BF16, &[4, 2], &tiny_bf16),
                ("model.layers.0.self_attn.v_proj.weight", SafeDType::BF16, &[4, 2], &tiny_bf16),
                ("model.layers.0.self_attn.o_proj.weight", SafeDType::BF16, &[4, 2], &tiny_bf16),
                ("model.layers.0.mlp.gate_proj.weight", SafeDType::BF16, &[4, 2], &tiny_bf16),
                ("model.layers.0.mlp.down_proj.weight", SafeDType::BF16, &[4, 2], &tiny_bf16),
            ],
            None,
        );
        std::fs::write(ds_dir.join("model.safetensors"), &ds_shard).unwrap();
        std::fs::write(
            ds_dir.join("config.json"),
            r#"{"architectures":["DSparkDraftModel"],"model_type":"qwen3","num_hidden_layers":5,"hidden_size":5120,"num_attention_heads":32,"num_key_value_heads":8,"head_dim":128,"intermediate_size":17408,"vocab_size":248320}"#,
        )
        .unwrap();
        let ds_insp = RealCheckpointInspector::open(&ds_dir).unwrap();
        let ds_det = ds_insp.detect_model_arch();
        assert_eq!(ds_det.kind, CheckpointKind::DSparkDraft);
        assert!(ds_det.layer_binding_summary.missing_expected_tensors.is_empty());
        let (ds_recipe, _) = ds_insp.load_recipe().unwrap();
        assert_eq!(
            ds_recipe.precision_for_tensor("model.layers.0.self_attn.q_proj.weight"),
            LayerPrecision::Bf16
        );
        let _ = std::fs::remove_dir_all(&ds_dir);
    }

    #[test]
    fn wildcard_and_prefix_overrides_cannot_bypass_protected_categories() {
        let mut recipe = ModeloptMixedRecipe::default_for_checkpoint(CheckpointKind::Qwen4Fp8);
        recipe.layer_overrides.insert("*".to_string(), LayerPrecision::Nvfp4);
        recipe.layer_overrides.insert("model".to_string(), LayerPrecision::Fp8);
        recipe
            .layer_overrides
            .insert("model.layers.0.mlp".to_string(), LayerPrecision::Nvfp4);
        recipe
            .layer_overrides
            .insert("model.layers.0.linear_attn".to_string(), LayerPrecision::Fp8);
        recipe
            .layer_overrides
            .insert("model.layers.3.self_attn".to_string(), LayerPrecision::Fp8);
        recipe
            .layer_overrides
            .insert("model.layers.1.ple".to_string(), LayerPrecision::Fp8);

        // Protected 5-category tensors MUST remain FP16/FP32 even under `"*"` and parent prefixes.
        for protected in [
            "model.embed_tokens.weight",
            "model.language_model.embed_tokens.weight",
            "model.norm.weight",
            "model.layers.0.input_layernorm.weight",
            "model.layers.0.linear_attn.A_log",
            "model.layers.0.linear_attn.dt_bias",
            "model.layers.0.linear_attn.conv1d.weight",
            "model.layers.0.mlp.gate.weight",
            "model.layers.0.mlp.router.weight",
            "model.layers.0.mlp.shared_expert_gate.weight",
            "model.layers.3.self_attn.index_qk_proj.weight",
            "model.layers.3.self_attn.indexer.k_proj.weight",
            "model.layers.3.self_attn.indexer.wq_b.weight",
            "model.layers.1.ple.key_proj.weight",
            "model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight",
            "model.engram.table.weight",
            "visual.blocks.0.attn.qkv.weight",
            "lm_head.weight", // wildcard `"*"` must NOT override lm_head
        ] {
            assert_eq!(
                recipe.precision_for_tensor(protected),
                LayerPrecision::Fp16,
                "protected tensor {protected} was bypassed by wildcard/prefix override"
            );
        }
        // Scale metadata always stays FP32.
        assert_eq!(
            recipe.precision_for_tensor("model.layers.0.mlp.gate_proj.weight_scale_inv"),
            LayerPrecision::Fp32
        );
        // Eligible dense projections still respect prefix override.
        assert_eq!(
            recipe.precision_for_tensor("model.layers.0.mlp.gate_proj.weight"),
            LayerPrecision::Nvfp4
        );
        assert_eq!(
            recipe.precision_for_tensor("model.layers.0.linear_attn.in_proj_qkv.weight"),
            LayerPrecision::Fp8
        );
        // Explicit exact `lm_head` override IS allowed (ModelOpt MIXED_PRECISION).
        recipe
            .layer_overrides
            .insert("lm_head".to_string(), LayerPrecision::Nvfp4);
        assert_eq!(
            recipe.precision_for_tensor("lm_head.weight"),
            LayerPrecision::Nvfp4
        );
        assert_eq!(
            recipe.precision_for_tensor("lm_head.weight_scale_2"),
            LayerPrecision::Fp32
        );
    }

    #[test]
    fn muse_glimmer_recipe_and_pack_arch_tag() {
        let recipe = ModeloptMixedRecipe::default_for_checkpoint(CheckpointKind::MuseGlimmerNvfp4);
        assert_eq!(recipe.quant_method, "modelopt_fp4");
        assert_eq!(recipe.nvfp4_group_size, 16);
        assert_eq!(recipe.default_quant_precision, LayerPrecision::Nvfp4);
        assert_eq!(
            recipe.precision_for_tensor("model.layers.0.mlp.down_proj.weight"),
            LayerPrecision::Nvfp4
        );
        assert_eq!(
            recipe.precision_for_tensor("lm_head.weight"),
            LayerPrecision::Fp16
        );
        assert_eq!(
            recipe.precision_for_tensor("model.layers.0.post_attention_layernorm.weight"),
            LayerPrecision::Fp16
        );
        assert_eq!(
            recipe.precision_for_tensor("vision_tower.blocks.0.attn.qkv.weight"),
            LayerPrecision::Fp16
        );
    }
}
