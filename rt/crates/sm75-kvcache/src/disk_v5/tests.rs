use super::format::{decode_header, encode_header, HeaderDecode};
use super::io_ops::{open_data_file, pread_exact, pwrite_all};
use super::state::BusyGuard;
use crate::offload::KvReplicaGroup;
use serde_json::Value;
use sm75_core::config::MUSE_SWA_RING_CAP;
use std::fs::{self, OpenOptions};
use std::path::PathBuf;
use std::sync::Arc;
use std::thread;
use super::*;

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "sm75_v5_{tag}_{}_{}",
        std::process::id(),
        wall_ns()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn pattern_bytes(len: usize, seed: u8) -> Vec<u8> {
    (0..len)
        .map(|i| seed.wrapping_add((i.wrapping_mul(37) ^ (i >> 5)) as u8))
        .collect()
}

#[test]
fn crc32c_hw_matches_soft_and_castagnoli_vector() {
    assert_eq!(crc32c_soft(0, b"123456789"), 0xE306_9283);
    assert_eq!(crc32c_hw(0, b"123456789"), 0xE306_9283);
    assert_eq!(crc32c_hw(0, b""), 0);

    for len in [1, 2, 3, 7, 8, 9, 15, 16, 17, 63, 4096, 12_345] {
        let data = pattern_bytes(len, (len & 0xFF) as u8);
        assert_eq!(crc32c_hw(0, &data), crc32c_soft(0, &data), "len={len}");
        assert_eq!(
            crc32c_hw(0xDEAD_BEEF, &data),
            crc32c_soft(0xDEAD_BEEF, &data),
            "seeded len={len}"
        );
        // Unaligned tail slice.
        if len > 3 {
            assert_eq!(
                crc32c_hw(0, &data[1..len - 1]),
                crc32c_soft(0, &data[1..len - 1])
            );
        }
    }
    // Incremental chaining.
    let full = pattern_bytes(1000, 11);
    let c1 = crc32c_hw(0, &full[..333]);
    let c2 = crc32c_hw(c1, &full[333..]);
    assert_eq!(c2, crc32c_hw(0, &full));
}

#[test]
fn write_and_stream_restore_roundtrip_4k_aligned() {
    let dir = temp_dir("roundtrip");
    let store = V5DiskPrefixStore::open_with_quota_bytes(&dir, 64 << 20, 8, 98_304, true).unwrap();
    let writer = store.begin_writer();

    let identity = sha256_hex(b"conv-roundtrip");
    let b0 = pattern_bytes(17, 0x11);
    let b1 = pattern_bytes(4096, 0x22);
    let b2 = pattern_bytes(12_345, 0x33);
    let r0 = BlobRef::from_payload(&b0);
    let r1 = BlobRef::from_payload(&b1);
    let r2 = BlobRef::from_payload(&b2);

    let manifest = DiskCheckpointManifest {
        key: sha256_hex(b"ckpt-0"),
        identity: identity.clone(),
        family: identity.clone(),
        kind: "prefix".to_string(),
        length: 4096,
        prefix: "p0".to_string(),
        provenance: "prov".to_string(),
        kv_dtype: "fp8".to_string(),
        layout: "qwen4".to_string(),
        page_identity: vec![sha256_hex(b"pg0"), sha256_hex(b"pg1")],
        kv_bundles: vec![r0.to_json_value(), r1.to_json_value()],
        prompt_end: false,
        payload: Some(ModelPayloadManifest::Qwen4(Qwen4PayloadManifest {
            pool1_qsa_kv: vec![r0.clone()],
            pool2_indexer_k: vec![r1.clone()],
            pool3_gdn_ssm: vec![r2.clone()],
            pool3_gdn_conv: Vec::new(),
            pool4_ple_conv: Vec::new(),
        })),
        created_ns: 0,
    };
    let staged = vec![
        (r0.sha256.clone(), b0.clone()),
        (r1.sha256.clone(), b1.clone()),
        (r2.sha256.clone(), b2.clone()),
    ];
    let out = store.commit_sync(writer, manifest.clone(), &staged).unwrap();
    assert!(!out.dedup_hit);
    assert!(!out.branched);
    assert_eq!(out.used_slot, None);

    // Open 8-thread LBA-sorted streaming session and read straight into 4 KiB-aligned buffers.
    let (loaded, mut session) = store.open_stream(&manifest.key, &identity).unwrap();
    assert_eq!(loaded.kv_bundles.len(), 2);
    let mut reqs = vec![
        OwnedBlobRead {
            digest: r2.sha256.clone(),
            expected_bytes: r2.bytes,
            buf: AlignedBuf::new(r2.bytes as usize).unwrap(),
        },
        OwnedBlobRead {
            digest: r0.sha256.clone(),
            expected_bytes: r0.bytes,
            buf: AlignedBuf::new(r0.bytes as usize).unwrap(),
        },
        OwnedBlobRead {
            digest: r1.sha256.clone(),
            expected_bytes: r1.bytes,
            buf: AlignedBuf::new(r1.bytes as usize).unwrap(),
        },
    ];
    assert!(reqs.iter().all(|r| r.buf.is_aligned_4k()));
    let tel = session.read_batch_into_aligned_bufs(&mut reqs).unwrap();
    assert_eq!(tel.bytes_read, r0.bytes + r1.bytes + r2.bytes);
    assert_eq!(tel.verified_blobs, 3);
    assert_eq!(reqs[0].buf.as_slice(), b2.as_slice());
    assert_eq!(reqs[1].buf.as_slice(), b0.as_slice());
    assert_eq!(reqs[2].buf.as_slice(), b1.as_slice());
    session.finish();

    // Metadata + MM namespace roundtrip + junction_pages.
    store.put_metadata("cfg_key", "cfg_val").unwrap();
    assert_eq!(store.get_metadata("cfg_key").unwrap(), "cfg_val");
    store.put_mm_blob("img:1", b"embed-bytes").unwrap();
    assert_eq!(store.get_mm_blob("img:1").unwrap(), b"embed-bytes");
    assert_eq!(
        store.junction_pages(&identity, &[sha256_hex(b"pg0"), sha256_hex(b"pg1"), sha256_hex(b"pgX")]),
        2
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn branching_zero_prefix_copy_and_ping_pong_slots() {
    let dir = temp_dir("branch");
    let store = V5DiskPrefixStore::open_with_quota_bytes(&dir, 64 << 20, 4, 98_304, false).unwrap();
    let w1 = store.begin_writer();
    let identity = sha256_hex(b"conv-branch");

    let kv0 = pattern_bytes(4096, 0x01);
    let r_kv0 = BlobRef::from_payload(&kv0);
    let s0 = pattern_bytes(512, 0xA0);
    let r_s0 = BlobRef::from_payload(&s0);

    // Off-grid prompt end writes into ping-pong slot 0.
    let m1 = DiskCheckpointManifest {
        key: sha256_hex(b"m1"),
        identity: identity.clone(),
        family: identity.clone(),
        kind: "prefix".to_string(),
        length: 2048,
        prefix: "p".to_string(),
        provenance: "pv".to_string(),
        kv_dtype: "fp8".to_string(),
        layout: "qwen4".to_string(),
        page_identity: vec![],
        kv_bundles: vec![r_kv0.to_json_value()],
        prompt_end: true,
        payload: Some(ModelPayloadManifest::Qwen4(Qwen4PayloadManifest {
            pool3_gdn_ssm: vec![r_s0.clone()],
            ..Default::default()
        })),
        created_ns: 0,
    };
    let o1 = store
        .commit_sync(w1, m1, &[(r_kv0.sha256.clone(), kv0.clone()), (r_s0.sha256.clone(), s0)])
        .unwrap();
    assert_eq!(o1.used_slot, Some(0));
    assert!(!o1.branched);

    // Second off-grid prompt end flips to ping-pong slot 1.
    let s1 = pattern_bytes(512, 0xB0);
    let r_s1 = BlobRef::from_payload(&s1);
    let m2 = DiskCheckpointManifest {
        key: sha256_hex(b"m2"),
        identity: identity.clone(),
        family: identity.clone(),
        kind: "prefix".to_string(),
        length: 2048,
        prefix: "p".to_string(),
        provenance: "pv".to_string(),
        kv_dtype: "fp8".to_string(),
        layout: "qwen4".to_string(),
        page_identity: vec![],
        kv_bundles: vec![r_kv0.to_json_value()],
        prompt_end: true,
        payload: Some(ModelPayloadManifest::Qwen4(Qwen4PayloadManifest {
            pool3_gdn_ssm: vec![r_s1.clone()],
            ..Default::default()
        })),
        created_ns: 0,
    };
    let o2 = store
        .commit_sync(w1, m2, &[(r_s1.sha256.clone(), s1)])
        .unwrap();
    assert_eq!(o2.file_inc, o1.file_inc);
    assert_eq!(o2.used_slot, Some(1));

    // Branching from another writer sharing kv0 creates a child file with zero prefix copy!
    let w2 = store.begin_writer();
    let kv1_branch = pattern_bytes(4096, 0x55);
    let r_kv1 = BlobRef::from_payload(&kv1_branch);
    let mb = DiskCheckpointManifest {
        key: sha256_hex(b"mb"),
        identity: identity.clone(),
        family: identity.clone(),
        kind: "prefix".to_string(),
        length: 98_304,
        prefix: "pb".to_string(),
        provenance: "pv".to_string(),
        kv_dtype: "fp8".to_string(),
        layout: "qwen4".to_string(),
        page_identity: vec![],
        kv_bundles: vec![r_kv0.to_json_value(), r_kv1.to_json_value()],
        prompt_end: false,
        payload: None,
        created_ns: 0,
    };
    let ob = store
        .commit_sync(w2, mb.clone(), &[(r_kv1.sha256.clone(), kv1_branch.clone())])
        .unwrap();
    assert!(ob.branched);
    assert_ne!(ob.file_inc, o1.file_inc);

    let (loaded, session) = store.open_stream(&mb.key, &identity).unwrap();
    assert_eq!(loaded.kv_bundles.len(), 2);
    let mut reqs = vec![
        OwnedBlobRead {
            digest: r_kv0.sha256.clone(),
            expected_bytes: r_kv0.bytes,
            buf: AlignedBuf::new(r_kv0.bytes as usize).unwrap(),
        },
        OwnedBlobRead {
            digest: r_kv1.sha256.clone(),
            expected_bytes: r_kv1.bytes,
            buf: AlignedBuf::new(r_kv1.bytes as usize).unwrap(),
        },
    ];
    session.read_batch_into_aligned_bufs(&mut reqs).unwrap();
    assert_eq!(reqs[0].buf.as_slice(), kv0.as_slice());
    assert_eq!(reqs[1].buf.as_slice(), kv1_branch.as_slice());

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn torn_tail_crash_recovery_and_orphan_drop() {
    let dir = temp_dir("recovery");
    let identity = sha256_hex(b"conv-recover");
    let kv0 = pattern_bytes(4096, 0x10);
    let kv1 = pattern_bytes(4096, 0x20);
    let r0 = BlobRef::from_payload(&kv0);
    let r1 = BlobRef::from_payload(&kv1);
    let parent_key = sha256_hex(b"parent");
    let child_key = sha256_hex(b"child");

    let (parent_inc, child_inc) = {
        let store =
            V5DiskPrefixStore::open_with_quota_bytes(&dir, 64 << 20, 4, 98_304, false).unwrap();
        let w1 = store.begin_writer();
        let w2 = store.begin_writer();
        let mp = DiskCheckpointManifest {
            key: parent_key.clone(),
            identity: identity.clone(),
            family: identity.clone(),
            kind: "prefix".to_string(),
            length: 98_304,
            prefix: "p".to_string(),
            provenance: "pv".to_string(),
            kv_dtype: "fp8".to_string(),
            layout: "qwen4".to_string(),
            page_identity: vec![],
            kv_bundles: vec![r0.to_json_value()],
            prompt_end: false,
            payload: None,
            created_ns: 0,
        };
        let op = store
            .commit_sync(w1, mp, &[(r0.sha256.clone(), kv0.clone())])
            .unwrap();

        let mc = DiskCheckpointManifest {
            key: child_key.clone(),
            identity: identity.clone(),
            family: identity.clone(),
            kind: "prefix".to_string(),
            length: 196_608,
            prefix: "pc".to_string(),
            provenance: "pv".to_string(),
            kv_dtype: "fp8".to_string(),
            layout: "qwen4".to_string(),
            page_identity: vec![],
            kv_bundles: vec![r0.to_json_value(), r1.to_json_value()],
            prompt_end: false,
            payload: None,
            created_ns: 0,
        };
        let oc = store
            .commit_sync(w2, mc, &[(r1.sha256.clone(), kv1.clone())])
            .unwrap();
        assert!(oc.branched);
        (op.file_inc, oc.file_inc)
    };

    // 1. Append uncommitted garbage tail bytes to parent file.
    let p_path = dir.join("v5").join(&identity).join(inc_filename(parent_inc));
    let clean_len = fs::metadata(&p_path).unwrap().len();
    {
        use std::io::Write;
        let mut f = OpenOptions::new().append(true).open(&p_path).unwrap();
        f.write_all(&vec![0xFFu8; 7777]).unwrap();
    }
    // 2. Corrupt child's `parent_kv_digest` (re-CRCing header) so startup must drop it as orphan.
    let c_path = dir.join("v5").join(&identity).join(inc_filename(child_inc));
    {
        let f = open_data_file(&c_path, false).unwrap();
        let mut hdr_buf = vec![0u8; K_HEADER_BYTES as usize];
        pread_exact(&f, &mut hdr_buf, 0).unwrap();
        let mut hdr = match decode_header(&hdr_buf) {
            HeaderDecode::Valid(h) => h,
            _ => panic!("expected valid child header"),
        };
        hdr.parent_kv_digest = sha256_hex(b"corrupted-parent-digest");
        let reencoded = encode_header(&hdr);
        pwrite_all(&f, &reencoded, 0).unwrap();
        // Clear backup header copy if present so corrupted primary wins.
        pwrite_all(&f, &vec![0u8; K_HEADER_BYTES as usize], K_HEADER_BYTES).unwrap();
    }

    // Reopen store and verify recovery!
    let reopened =
        V5DiskPrefixStore::open_with_quota_bytes(&dir, 64 << 20, 4, 98_304, false).unwrap();
    let prof = reopened.profile();
    assert_eq!(prof.startup_truncated, 1);
    assert_eq!(prof.startup_dropped, 1);
    assert_eq!(fs::metadata(&p_path).unwrap().len(), clean_len);
    assert!(reopened.open_stream(&parent_key, &identity).is_ok());
    assert!(reopened.open_stream(&child_key, &identity).is_err());

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn d8_trim_floor_and_pin_extents() {
    let dir = temp_dir("trim");
    let store = V5DiskPrefixStore::open_with_quota_bytes(&dir, 64 << 20, 2, 98_304, false).unwrap();
    let w1 = store.begin_writer();
    let identity = sha256_hex(b"conv-trim");

    let b0 = pattern_bytes(8192, 0x01);
    let b1 = pattern_bytes(8192, 0x02);
    let b2 = pattern_bytes(8192, 0x03);
    let r0 = BlobRef::from_payload(&b0);
    let r1 = BlobRef::from_payload(&b1);
    let r2 = BlobRef::from_payload(&b2);

    let mk = |k: &[u8], len: u32, bundles: Vec<Value>| DiskCheckpointManifest {
        key: sha256_hex(k),
        identity: identity.clone(),
        family: identity.clone(),
        kind: "prefix".to_string(),
        length: len,
        prefix: String::new(),
        provenance: "pv".to_string(),
        kv_dtype: "fp8".to_string(),
        layout: "qwen4".to_string(),
        page_identity: vec![],
        kv_bundles: bundles,
        prompt_end: false,
        payload: None,
        created_ns: 0,
    };

    let m0 = mk(b"k0", 98_304, vec![r0.to_json_value()]);
    store
        .commit_sync(w1, m0.clone(), &[(r0.sha256.clone(), b0)])
        .unwrap();
    let m1 = mk(b"k1", 196_608, vec![r0.to_json_value(), r1.to_json_value()]);
    store
        .commit_sync(w1, m1.clone(), &[(r1.sha256.clone(), b1)])
        .unwrap();
    let m2 = mk(
        b"k2",
        294_912,
        vec![r0.to_json_value(), r1.to_json_value(), r2.to_json_value()],
    );
    store
        .commit_sync(w1, m2.clone(), &[(r2.sha256.clone(), b2)])
        .unwrap();
    // Release writer lease so D8 trim is permitted.
    store.release_writer(w1);

    // Pin tail checkpoint m2 -> trim MUST NOT cut any chunk!
    let (_, pin_session) = store.open_stream(&m2.key, &identity).unwrap();
    assert_eq!(store.trim_lru_tail(1 << 20, false), 0);
    drop(pin_session);

    // Branch child at m0 (kv_count == 1), release child writer lease, then pin m0 ->
    // trim can cut m2 and m1 tails, but MUST preserve chunk 0 (trim_floor!).
    let w2 = store.begin_writer();
    let bc = pattern_bytes(8192, 0x09);
    let rc = BlobRef::from_payload(&bc);
    let mb = mk(b"kb", 196_608, vec![r0.to_json_value(), rc.to_json_value()]);
    let ob = store
        .commit_sync(w2, mb, &[(rc.sha256.clone(), bc)])
        .unwrap();
    assert!(ob.branched);
    store.release_writer(w2);

    let freed = store.trim_lru_tail(1 << 20, false);
    assert!(freed > 0);
    // m0 must still be readable (protected by trim_floor from child branch!).
    assert!(store.open_stream(&m0.key, &identity).is_ok());

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn muse_leader_only_and_swa_ring_manifest() {
    let dir = temp_dir("muse");
    let store = V5DiskPrefixStore::open_with_quota_bytes(&dir, 64 << 20, 4, 98_304, false).unwrap();
    let writer = store.begin_writer();
    let identity = sha256_hex(b"muse-conv");

    let kv_global = pattern_bytes(4096, 0x71);
    let swa_snap = pattern_bytes(2064, 0x82);
    let r_kv = BlobRef::from_payload(&kv_global);
    let r_swa = BlobRef::from_payload(&swa_snap);

    // Non-leader rank (TP=4, kv_heads=2 -> group 0 has ranks 0 & 1; rank 1 is non-leader).
    let follower = KvReplicaGroup::compute(1, 4, 1, 2);
    assert!(!follower.is_leader);
    let m_follow = DiskCheckpointManifest {
        key: sha256_hex(b"muse-k"),
        identity: identity.clone(),
        family: identity.clone(),
        kind: "prefix".to_string(),
        length: 4096,
        prefix: "mp".to_string(),
        provenance: "pv".to_string(),
        kv_dtype: "fp8".to_string(),
        layout: "muse_glimmer".to_string(),
        page_identity: vec![],
        kv_bundles: vec![r_kv.to_json_value()],
        prompt_end: true,
        payload: Some(ModelPayloadManifest::MuseGlimmer(
            MuseGlimmerPayloadManifest::from_replica_group(
                follower,
                vec![r_kv.clone()],
                Some(r_swa.clone()),
                4096,
            ),
        )),
        created_ns: 0,
    };
    let skip_out = store
        .commit_sync(
            writer,
            m_follow,
            &[(r_kv.sha256.clone(), kv_global.clone()), (r_swa.sha256.clone(), swa_snap.clone())],
        )
        .unwrap();
    assert!(skip_out.skipped_non_leader);
    assert_eq!(store.live_checkpoints(), 0);

    // Leader rank (rank 0) writes Pool 1B + Pool 1A SwaRing 2064 snapshot into ping-pong slot 0.
    let leader = KvReplicaGroup::compute(0, 4, 1, 2);
    assert!(leader.is_leader);
    let m_lead = DiskCheckpointManifest {
        key: sha256_hex(b"muse-k"),
        identity: identity.clone(),
        family: identity.clone(),
        kind: "prefix".to_string(),
        length: 4096,
        prefix: "mp".to_string(),
        provenance: "pv".to_string(),
        kv_dtype: "fp8".to_string(),
        layout: "muse_glimmer".to_string(),
        page_identity: vec![],
        kv_bundles: vec![r_kv.to_json_value()],
        prompt_end: true,
        payload: Some(ModelPayloadManifest::MuseGlimmer(
            MuseGlimmerPayloadManifest::from_replica_group(
                leader,
                vec![r_kv.clone()],
                Some(r_swa.clone()),
                4096,
            ),
        )),
        created_ns: 0,
    };
    let lead_out = store
        .commit_sync(
            writer,
            m_lead,
            &[(r_kv.sha256.clone(), kv_global.clone()), (r_swa.sha256.clone(), swa_snap.clone())],
        )
        .unwrap();
    assert!(!lead_out.skipped_non_leader);
    assert_eq!(lead_out.used_slot, Some(0));

    let (loaded, session) = store.open_stream(&sha256_hex(b"muse-k"), &identity).unwrap();
    match loaded.payload.unwrap() {
        ModelPayloadManifest::MuseGlimmer(m) => {
            assert_eq!(m.swa_ring_cap, MUSE_SWA_RING_CAP);
            assert_eq!(m.swa_ring_pos, 4096);
            assert!(m.should_write_to_ssd());
            assert_eq!(m.pool1a_swa_ring_snapshot, Some(r_swa.clone()));
        }
        _ => panic!("expected MuseGlimmer manifest"),
    }
    let mut reqs = vec![OwnedBlobRead {
        digest: r_swa.sha256.clone(),
        expected_bytes: r_swa.bytes,
        buf: AlignedBuf::new(r_swa.bytes as usize).unwrap(),
    }];
    session.read_batch_into_aligned_bufs(&mut reqs).unwrap();
    assert_eq!(reqs[0].buf.as_slice(), swa_snap.as_slice());

    let _ = fs::remove_dir_all(&dir);
}

#[cfg(unix)]
#[test]
fn lock_exclusivity_rejects_second_instance() {
    let dir = temp_dir("flock");
    let s1 = V5DiskPrefixStore::open_with_quota_bytes(&dir, 16 << 20, 2, 98_304, false).unwrap();
    let err = V5DiskPrefixStore::open_with_quota_bytes(&dir, 16 << 20, 2, 98_304, false)
        .expect_err("second exclusive flock must fail");
    assert!(err.to_string().contains("v5_lock_held"));
    drop(s1);
    let _s2 = V5DiskPrefixStore::open_with_quota_bytes(&dir, 16 << 20, 2, 98_304, false).unwrap();
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn concurrent_read_batch_into_aligned_bufs_is_serialized_and_exact() {
    let dir = temp_dir("concurrent_read");
    let store = V5DiskPrefixStore::open_with_quota_bytes(&dir, 64 << 20, 4, 98_304, true).unwrap();
    let w = store.begin_writer();
    let identity = sha256_hex(b"conc-rd");
    let b0 = pattern_bytes(8192, 0x31);
    let b1 = pattern_bytes(4096, 0x42);
    let r0 = BlobRef::from_payload(&b0);
    let r1 = BlobRef::from_payload(&b1);
    let m = DiskCheckpointManifest {
        key: sha256_hex(b"conc-k"),
        identity: identity.clone(),
        family: identity.clone(),
        kind: "prefix".to_string(),
        length: 4096,
        prefix: String::new(),
        provenance: "pv".to_string(),
        kv_dtype: "fp8".to_string(),
        layout: "qwen4".to_string(),
        page_identity: vec![],
        kv_bundles: vec![r0.to_json_value(), r1.to_json_value()],
        prompt_end: false,
        payload: None,
        created_ns: 0,
    };
    store
        .commit_sync(w, m.clone(), &[(r0.sha256.clone(), b0.clone()), (r1.sha256.clone(), b1.clone())])
        .unwrap();
    let (_, session) = store.open_stream(&m.key, &identity).unwrap();
    let session = Arc::new(session);
    let mut handles = Vec::new();
    for _ in 0..4 {
        let s = Arc::clone(&session);
        let r0c = r0.clone();
        let r1c = r1.clone();
        let b0c = b0.clone();
        let b1c = b1.clone();
        handles.push(thread::spawn(move || {
            for _ in 0..3 {
                let mut reqs = vec![
                    OwnedBlobRead {
                        digest: r0c.sha256.clone(),
                        expected_bytes: r0c.bytes,
                        buf: AlignedBuf::new(r0c.bytes as usize).unwrap(),
                    },
                    OwnedBlobRead {
                        digest: r1c.sha256.clone(),
                        expected_bytes: r1c.bytes,
                        buf: AlignedBuf::new(r1c.bytes as usize).unwrap(),
                    },
                ];
                let tel = s.read_batch_into_aligned_bufs(&mut reqs).unwrap();
                assert_eq!(tel.verified_blobs, 2);
                assert_eq!(reqs[0].buf.as_slice(), b0c.as_slice());
                assert_eq!(reqs[1].buf.as_slice(), b1c.as_slice());
            }
        }));
    }
    for h in handles {
        h.join().unwrap();
    }
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn refcounted_busy_and_writer_zero_quota_survival() {
    // 1. Refcounted busy map keeps entry pinned until all overlapping guards drop.
    let dir = temp_dir("busy_quota");
    let store = V5DiskPrefixStore::open_with_quota_bytes(&dir, 64 << 20, 2, 98_304, false).unwrap();
    let identity = sha256_hex(b"busy-id");
    let b0 = pattern_bytes(4096, 0x11);
    let r0 = BlobRef::from_payload(&b0);
    let m0 = DiskCheckpointManifest {
        key: sha256_hex(b"busy-k0"),
        identity: identity.clone(),
        family: identity.clone(),
        kind: "prefix".to_string(),
        length: 98_304,
        prefix: String::new(),
        provenance: "pv".to_string(),
        kv_dtype: "fp8".to_string(),
        layout: "qwen4".to_string(),
        page_identity: vec![],
        kv_bundles: vec![r0.to_json_value()],
        prompt_end: false,
        payload: None,
        created_ns: 0,
    };
    let o0 = store.commit_sync(0, m0.clone(), &[(r0.sha256.clone(), b0.clone())]).unwrap();
    {
        let mut st = store.state.lock();
        *st.busy.entry(o0.file_inc).or_insert(0) += 1;
        *st.busy.entry(o0.file_inc).or_insert(0) += 1;
    }
    let g1 = BusyGuard {
        state: Arc::clone(&store.state),
        incs: vec![o0.file_inc],
    };
    let g2 = BusyGuard {
        state: Arc::clone(&store.state),
        incs: vec![o0.file_inc],
    };
    drop(g1);
    assert_eq!(store.state.lock().busy.get(&o0.file_inc).copied(), Some(1));
    assert_eq!(store.trim_lru_tail(1 << 20, true), 0);
    drop(g2);
    assert!(!store.state.lock().busy.contains_key(&o0.file_inc));
    drop(store);

    // 2. Fresh commit with `writer_id == 0` survives post-commit quota recheck.
    let tiny_dir = temp_dir("writer0_tiny");
    let tiny_store = V5DiskPrefixStore::open_with_quota_bytes(&tiny_dir, 20_480, 2, 98_304, false).unwrap();
    let tiny_m = DiskCheckpointManifest {
        key: sha256_hex(b"w0-survive"),
        identity: identity.clone(),
        family: identity.clone(),
        kind: "prefix".to_string(),
        length: 98_304,
        prefix: String::new(),
        provenance: "pv".to_string(),
        kv_dtype: "fp8".to_string(),
        layout: "qwen4".to_string(),
        page_identity: vec![],
        kv_bundles: vec![r0.to_json_value()],
        prompt_end: false,
        payload: None,
        created_ns: 0,
    };
    let ow = tiny_store
        .commit_sync(0, tiny_m.clone(), &[(r0.sha256.clone(), b0)])
        .unwrap();
    assert_eq!(tiny_store.live_checkpoints(), 1);
    assert!(tiny_store.open_stream(&tiny_m.key, &identity).is_ok());
    assert_eq!(ow.file_inc > 0, true);
    let _ = fs::remove_dir_all(&dir);
    let _ = fs::remove_dir_all(&tiny_dir);
}

#[test]
fn round_up_4k_usize_rejects_overflow() {
    assert_eq!(round_up_4k_usize(0).unwrap(), 0);
    assert_eq!(round_up_4k_usize(1).unwrap(), 4096);
    assert_eq!(round_up_4k_usize(4096).unwrap(), 4096);
    assert!(round_up_4k_usize(usize::MAX).is_err());
    assert!(round_up_4k_usize(usize::MAX - 10).is_err());
}

#[test]
fn list_checkpoints_reads_snapshot_while_state_mutex_held() {
    let dir = temp_dir("snapshot_lockfree");
    let store = Arc::new(
        V5DiskPrefixStore::open_with_quota_bytes(&dir, 64 << 20, 2, 98_304, false).unwrap(),
    );
    let identity = sha256_hex(b"snap-id");
    let b0 = pattern_bytes(4096, 0x31);
    let b1 = pattern_bytes(4096, 0x42);
    let r0 = BlobRef::from_payload(&b0);
    let r1 = BlobRef::from_payload(&b1);
    let m0 = DiskCheckpointManifest {
        key: sha256_hex(b"snap-k0"),
        identity: identity.clone(),
        family: identity.clone(),
        kind: "prefix".to_string(),
        length: 98_304,
        prefix: String::new(),
        provenance: "pv".to_string(),
        kv_dtype: "fp8".to_string(),
        layout: "qwen4".to_string(),
        page_identity: vec![],
        kv_bundles: vec![r0.to_json_value()],
        prompt_end: false,
        payload: None,
        created_ns: 0,
    };
    let m1 = DiskCheckpointManifest {
        key: sha256_hex(b"snap-k1"),
        identity: identity.clone(),
        family: identity.clone(),
        kind: "prefix".to_string(),
        length: 196_608,
        prefix: String::new(),
        provenance: "pv".to_string(),
        kv_dtype: "fp8".to_string(),
        layout: "qwen4".to_string(),
        page_identity: vec![],
        kv_bundles: vec![r0.to_json_value(), r1.to_json_value()],
        prompt_end: false,
        payload: None,
        created_ns: 0,
    };
    store
        .commit_sync(0, m0.clone(), &[(r0.sha256.clone(), b0)])
        .unwrap();
    store
        .commit_sync(0, m1.clone(), &[(r1.sha256.clone(), b1)])
        .unwrap();

    // Hold `store.state` exclusively and prove snapshot queries complete immediately.
    let held = store.state.lock();
    let (tx, rx) = std::sync::mpsc::channel();
    let store_c = Arc::clone(&store);
    let id_c = identity.clone();
    let k0_c = m0.key.clone();
    let k1_c = m1.key.clone();
    let reader = thread::spawn(move || {
        let rows = store_c.list_checkpoints(Some(&id_c), None, 200_000, "prefix");
        let has0 = store_c.has_checkpoint(&k0_c, &id_c);
        let has1 = store_c.has_checkpoint(&k1_c, &id_c);
        let has_missing = store_c.has_checkpoint("missing", &id_c);
        let live = store_c.live_checkpoints();
        tx.send((rows, has0, has1, has_missing, live)).unwrap();
    });
    let (rows, has0, has1, has_missing, live) = rx
        .recv_timeout(std::time::Duration::from_secs(2))
        .expect("list_checkpoints must not block while store.state mutex is held");
    drop(held);
    reader.join().unwrap();

    assert_eq!(live, 2);
    assert!(has0 && has1 && !has_missing);
    assert_eq!(rows.len(), 2);
    assert_eq!(rows[0].key, m1.key);
    assert_eq!(rows[1].key, m0.key);

    // Eviction refreshes `index_snapshot` synchronously after dropping `state`.
    assert!(store.trim_lru_tail(1 << 20, true) > 0);
    assert_eq!(store.live_checkpoints(), 0);
    assert!(!store.has_checkpoint(&m0.key, &identity));
    assert!(!store.has_checkpoint(&m1.key, &identity));
    assert!(store
        .list_checkpoints(Some(&identity), None, 200_000, "prefix")
        .is_empty());
    drop(store);
    let _ = fs::remove_dir_all(&dir);
}
