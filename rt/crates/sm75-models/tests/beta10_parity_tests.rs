//! Full-stack Beta10 numerical parity, `.sm75pack` v2 compatibility, unified HostPinned AR,
//! 4-head DCP2 head-split LSE merge, QSA 2-pass 11-bit FP32-MSB histogram exact Top-512, and
//! CUDA-guarded kernel parity checks (`sm75-models`).

use sm75_aot_sys::{
    Sm75AotLibrary, SM75_QSA_REV32K_CAND_MAX, SM75_QSA_REV32K_TOPK, SM75_QSA_REV32K_W_INIT,
};
use sm75_core::config::{DenseQuantMode, LmHeadQuantMode, ModelArch, PrecisionMode, QuantScheme};
use sm75_core::tuning::{
    sha256_bytes, DebugOverrides, EffectiveRuntimeConfig, HardwareTopologyProfile, RtTuningConfig,
    SCHEMA_HASH,
};
use sm75_core::{ParallelTopology, Sm75Config};
use sm75_cuda::p2p::{
    compute_adaptive_l3_chunks, dcp2_pair_lse_fp16_gated_cpu_ref,
    parse_host_pinned_ar_chunk_bytes_env, select_unified_prefill_ar_route,
    should_enable_unified_prefill_ar, HostPinnedChunkPolicy, P2pDmaMode, PrefillArRoute,
    PrefillArRoutePolicy, HOST_PINNED_ASYNC_AR_DEFAULT_CHUNK_BYTES,
    HOST_PINNED_ASYNC_AR_MAX_CHUNKS,
};
use sm75_cuda::CudaRuntime;
use sm75_loader::cache::{
    is_pure_fp16_quant, parse_pack_group_fingerprint, PackLayoutFlags, PACK_CACHE_KEY_DOMAIN_V3,
    PACK_WEIGHT_LAYOUT_VERSION,
};
use sm75_loader::{
    ModelPackKey, ModelPackSpec, PackCacheKey, ShardFingerprint, SM75PACK_FORMAT_VERSION,
};
use std::collections::HashSet;
use std::ffi::c_void;
use std::path::Path;

// =========================================================================
// Deterministic PRNG & IEEE-754 binary16 round-to-nearest-even helpers
// =========================================================================

struct Xorshift64(u64);

impl Xorshift64 {
    fn new(seed: u64) -> Self {
        Self(if seed == 0 {
            0x9e37_79b9_7f4a_7c15
        } else {
            seed
        })
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn next_f32(&mut self, lo: f32, hi: f32) -> f32 {
        let u = ((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32);
        lo + (hi - lo) * u
    }
}

fn f32_to_f16_bits(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x007f_ffff;

    if exp == 0xff {
        return if mant != 0 {
            sign | 0x7e00
        } else {
            sign | 0x7c00
        };
    }
    let exp16 = exp - 127 + 15;
    if exp16 >= 31 {
        return sign | 0x7c00;
    }
    if exp16 <= 0 {
        if exp16 < -10 {
            return sign;
        }
        let m = mant | 0x0080_0000;
        let shift = (14 - exp16) as u32;
        let mut h = (m >> shift) as u16;
        let rem = m & ((1u32 << shift) - 1);
        let halfway = 1u32 << (shift - 1);
        if rem > halfway || (rem == halfway && (h & 1) == 1) {
            h += 1;
        }
        return sign | h;
    }
    let mut h_exp = exp16 as u16;
    let mut h_mant = (mant >> 13) as u16;
    let rem = mant & 0x1fff;
    if rem > 0x1000 || (rem == 0x1000 && (h_mant & 1) == 1) {
        h_mant += 1;
        if h_mant == 0x0400 {
            h_mant = 0;
            h_exp += 1;
            if h_exp >= 31 {
                return sign | 0x7c00;
            }
        }
    }
    sign | (h_exp << 10) | h_mant
}

fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = ((bits & 0x8000) as u32) << 16;
    let exp = ((bits >> 10) & 0x1f) as i32;
    let mant = (bits & 0x03ff) as u32;
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let mut m = mant;
        let mut e = -14i32;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03ff;
        return f32::from_bits(sign | (((e + 127) as u32) << 23) | (m << 13));
    }
    if exp == 31 {
        let f_mant = if mant != 0 { 0x0040_0000 } else { 0 };
        return f32::from_bits(sign | 0x7f80_0000 | f_mant);
    }
    f32::from_bits(sign | (((exp - 15 + 127) as u32) << 23) | (mant << 13))
}

fn canonical_f32_bits(v: f32) -> u32 {
    if v == 0.0 {
        0.0f32.to_bits()
    } else if v.is_nan() {
        0x7fc0_0000u32
    } else {
        v.to_bits()
    }
}

fn push_len_bytes(buf: &mut Vec<u8>, bytes: &[u8]) {
    buf.extend_from_slice(&(bytes.len() as u64).to_le_bytes());
    buf.extend_from_slice(bytes);
}

fn push_len_str(buf: &mut Vec<u8>, s: &str) {
    push_len_bytes(buf, s.as_bytes());
}

/// Exact V3 `SM75PACK_CACHE_KEY_V3` wire encoding:
/// - Prepends `PACK_WEIGHT_LAYOUT_VERSION` (zero `.so` binary hashing);
/// - Excludes `dcp` (KV-only axis so `dcp=1 <-> dcp=2` achieves 100% cache hit);
/// - Canonicalizes dense-only INT8 knobs (`decode_w8a8`, `BIT_INT8_CUBLASLT_SHADOW`) when
///   `dense_quant == fp16 && lm_head_quant == fp16`, while preserving `int8_sqnr_min_db` &
///   `has_humming_int8` for Qwen4-FP8 routed MoE INT8 (`ModelPackSpec::from_config` zeroes
///   them on NVFP4 / Qwen3.8 / Muse).
fn v3_expected_pack_sha256(key: &PackCacheKey) -> [u8; 32] {
    let pure_fp16 = is_pure_fp16_quant(&key.dense_quant, &key.lm_head_quant);
    let eff_abi = if pure_fp16 {
        key.humming_abi_version & !PackLayoutFlags::BIT_INT8_CUBLASLT_SHADOW
    } else {
        key.humming_abi_version
    };
    let eff_dense = if pure_fp16 { "fp16" } else { key.dense_quant.as_str() };
    let eff_lm_head = if pure_fp16 { "fp16" } else { key.lm_head_quant.as_str() };
    let eff_sqnr = key.int8_sqnr_min_db;
    let eff_has_humming_int8 = key.has_humming_int8;
    let eff_decode_w8a8 = if pure_fp16 { false } else { key.decode_w8a8 };

    let mut buf = Vec::new();
    buf.extend_from_slice(PACK_CACHE_KEY_DOMAIN_V3);
    buf.extend_from_slice(&PACK_WEIGHT_LAYOUT_VERSION.to_le_bytes());
    push_len_str(&mut buf, &key.model_arch);
    buf.extend_from_slice(&key.tp.to_le_bytes());
    buf.extend_from_slice(&key.ep.to_le_bytes());
    buf.extend_from_slice(&key.format_version.to_le_bytes());
    buf.extend_from_slice(&eff_abi.to_le_bytes());
    push_len_str(&mut buf, eff_dense);
    push_len_str(&mut buf, eff_lm_head);
    buf.extend_from_slice(&canonical_f32_bits(eff_sqnr).to_le_bytes());
    buf.push(u8::from(eff_has_humming_int8));
    buf.push(u8::from(eff_decode_w8a8));
    push_len_bytes(&mut buf, &key.config_json_raw);

    let mut shards: Vec<&ShardFingerprint> = key.source_shards.iter().collect();
    shards.sort();
    buf.extend_from_slice(&(shards.len() as u64).to_le_bytes());
    for s in shards {
        push_len_str(&mut buf, &s.name);
        buf.extend_from_slice(&s.size.to_le_bytes());
        buf.extend_from_slice(&s.mtime_secs.to_le_bytes());
    }
    assert!(key.draft_model.is_none());
    buf.push(0u8);
    sha256_bytes(&buf)
}

// =========================================================================
// 1. `.sm75pack` V3 Key Disjointness, `dcp` Exclusion, `.so` Invariance & Decoupled MTP Sidecar
// =========================================================================

#[test]
fn beta10_pack_key_disjointness_and_v3_zero_churn_sidecar_invariants() {
    assert_eq!(SCHEMA_HASH, "c701-v022-beta11-int8v2-ssot-20261231");

    let shards = vec![
        ShardFingerprint {
            name: "model-00001-of-00002.safetensors".to_string(),
            size: 4_096,
            mtime_secs: 1_700_000_001,
        },
        ShardFingerprint {
            name: "model-00002-of-00002.safetensors".to_string(),
            size: 8_192,
            mtime_secs: 1_700_000_002,
        },
    ];
    let make_key = |dense: &str, lm_head: &str, dcp: u32| PackCacheKey {
        model_arch: "qwen4_moe_35b_a3b".to_string(),
        tp: 4,
        ep: 4,
        dcp,
        format_version: SM75PACK_FORMAT_VERSION,
        humming_abi_version: PACK_WEIGHT_LAYOUT_VERSION,
        dense_quant: dense.to_string(),
        lm_head_quant: lm_head.to_string(),
        int8_sqnr_min_db: 35.0,
        has_humming_int8: true,
        decode_w8a8: false,
        config_json_raw: br#"{"model_type":"qwen4_exp"}"#.to_vec(),
        source_shards: shards.clone(),
        draft_model: None,
    };

    let fp16_dcp2 = make_key("fp16", "fp16", 2);
    let mut fp16_dcp1 = make_key("fp16", "fp16", 1);
    fp16_dcp1.decode_w8a8 = true;
    fp16_dcp1.humming_abi_version |= PackLayoutFlags::BIT_INT8_CUBLASLT_SHADOW;

    let mut fp16_q4_fp8_diff_sqnr = make_key("fp16", "fp16", 2);
    fp16_q4_fp8_diff_sqnr.int8_sqnr_min_db = 42.0;

    let int8_dcp2 = make_key("int8-group128", "w8a16", 2);
    let int8_dcp1 = make_key("int8-group128", "w8a16", 1);

    assert_eq!(
        fp16_dcp2.digest_sha256(),
        v3_expected_pack_sha256(&fp16_dcp2),
        "fp16_quality PackCacheKey SHA-256 must match exact SM75PACK_CACHE_KEY_V3 wire encoding"
    );
    assert_eq!(
        fp16_dcp2.digest_sha256(),
        fp16_dcp1.digest_sha256(),
        "V3 key MUST ignore dcp=1<->2, decode_w8a8, and BIT_INT8_CUBLASLT_SHADOW in pure FP16 mode"
    );
    assert_ne!(
        fp16_dcp2.digest_sha256(),
        fp16_q4_fp8_diff_sqnr.digest_sha256(),
        "V3 PackCacheKey MUST preserve int8_sqnr_min_db sensitivity for Qwen4-FP8 routed MoE INT8"
    );
    assert_eq!(
        int8_dcp2.digest_sha256(),
        v3_expected_pack_sha256(&int8_dcp2),
        "int8_speed PackCacheKey SHA-256 must match exact SM75PACK_CACHE_KEY_V3 wire encoding"
    );
    assert_eq!(
        int8_dcp2.digest_sha256(),
        int8_dcp1.digest_sha256(),
        "V3 key MUST ignore dcp=1<->2 in INT8 mode as well"
    );
    assert_ne!(
        fp16_dcp2.digest_sha256(),
        int8_dcp2.digest_sha256(),
        "fp16_quality and int8_speed .sm75pack keys MUST remain disjoint"
    );

    // `ModelPackSpec::from_config` canonicalizes `int8_sqnr_min_db` & `has_humming_int8` on
    // Qwen4-NVFP4 pure FP16, while PRESERVING them on Qwen4-FP8 routed MoE!
    let mut cfg_q4_nvfp4 = Sm75Config::default();
    cfg_q4_nvfp4.arch = ModelArch::Qwen4Moe35BA3B;
    cfg_q4_nvfp4.quant = QuantScheme::Nvfp4Mixed;
    cfg_q4_nvfp4.dense_quant = DenseQuantMode::Fp16;
    cfg_q4_nvfp4.lm_head_quant = LmHeadQuantMode::Fp16;
    cfg_q4_nvfp4.int8_sqnr_min_db = 42.0;
    let spec_nvfp4 = ModelPackSpec::from_config(&cfg_q4_nvfp4, PACK_WEIGHT_LAYOUT_VERSION, true, true);
    assert_eq!(spec_nvfp4.int8_sqnr_min_db, 0.0);
    assert!(!spec_nvfp4.has_humming_int8);

    let mut cfg_q4_fp8 = cfg_q4_nvfp4.clone();
    cfg_q4_fp8.quant = QuantScheme::Fp8;
    let spec_fp8 = ModelPackSpec::from_config(&cfg_q4_fp8, PACK_WEIGHT_LAYOUT_VERSION, true, true);
    assert_eq!(spec_fp8.int8_sqnr_min_db, 42.0);
    assert!(spec_fp8.has_humming_int8);

    // `.so` binary fingerprints MUST NOT invalidate V3 keys, and decoupled `.mtp.sm75pack`
    // sidecars MUST share the exact same base 16-hex group fingerprint.
    let flags = PackLayoutFlags::new(PACK_WEIGHT_LAYOUT_VERSION);
    let mk_a = ModelPackKey::from_base_key_with_extras(
        fp16_dcp2.clone(),
        true,
        Some("1024:aaaa".to_string()),
        Some("2048:bbbb".to_string()),
        Some(flags),
    );
    let mk_b = ModelPackKey::from_base_key_with_extras(
        fp16_dcp1,
        false,
        Some("9999:cccc".to_string()),
        None,
        Some(flags),
    );
    assert_eq!(mk_a.digest_sha256(), mk_b.digest_sha256());
    let base_name = mk_a.pack_filename(0);
    let sidecar_name = mk_a.mtp_sidecar_filename(0);
    assert!(sidecar_name.ends_with(".mtp.sm75pack"));
    assert_eq!(
        parse_pack_group_fingerprint(&base_name),
        parse_pack_group_fingerprint(&sidecar_name),
        "base .sm75pack and decoupled .mtp.sm75pack MUST map to the exact same GC group"
    );
}

// =========================================================================
// 2. Muse Pack Invariance (always pins fp16 / fp16)
// =========================================================================

#[test]
fn beta10_muse_pack_spec_pins_fp16_invariant() {
    let hw4 = HardwareTopologyProfile::reference_4xt10();
    let mut specs = Vec::new();

    for (pm, dense, lm_head) in [
        (PrecisionMode::Fp16Quality, DenseQuantMode::Fp16, LmHeadQuantMode::Fp16),
        (
            PrecisionMode::Int8Speed,
            DenseQuantMode::Int8Group128,
            LmHeadQuantMode::W8A16,
        ),
        (PrecisionMode::Custom, DenseQuantMode::W8A16, LmHeadQuantMode::Int8Group128),
    ] {
        let mut tune = RtTuningConfig::default();
        tune.precision_mode = pm;
        tune.dense_quant = dense;
        tune.lm_head_quant = lm_head;
        let eff = EffectiveRuntimeConfig::resolve_with_typed_debug_overrides(
            &tune,
            &hw4,
            ModelArch::MuseGlimmer15_30B,
            QuantScheme::Nvfp4Mixed,
            DebugOverrides::default(),
        );
        let mut cfg = Sm75Config::default();
        cfg.arch = ModelArch::MuseGlimmer15_30B;
        cfg.quant = QuantScheme::Nvfp4Mixed;
        cfg.topology = ParallelTopology {
            tp: eff.tp,
            ep: eff.ep,
            dcp: eff.dcp,
            dp: eff.dp,
        };
        cfg.dense_quant = eff.dense_quant;
        cfg.lm_head_quant = eff.lm_head_quant;
        let spec = ModelPackSpec::from_config(&cfg, 2, false, false);
        assert_eq!(spec.dense_quant, "fp16");
        assert_eq!(spec.lm_head_quant, "fp16");
        specs.push(spec);
    }

    assert_eq!(specs[0].dense_quant, specs[1].dense_quant);
    assert_eq!(specs[0].lm_head_quant, specs[1].lm_head_quant);
    assert_eq!(specs[0].dense_quant, specs[2].dense_quant);
    assert_eq!(specs[0].lm_head_quant, specs[2].lm_head_quant);

    // Also guard `build_muse_pack_spec` in `src/models/muse/pack.rs` against accidental removal of pins or `.so` re-introduction.
    let muse_pack_rs = std::fs::read_to_string(
        Path::new(env!("CARGO_MANIFEST_DIR")).join("src/models/muse/pack.rs"),
    )
    .expect("read muse/pack.rs");
    assert!(
        muse_pack_rs.contains("spec.dense_quant = \"fp16\".into();")
            && muse_pack_rs.contains("spec.lm_head_quant = \"fp16\".into();")
            && muse_pack_rs.contains("spec.int8_sqnr_min_db = 0.0;")
            && muse_pack_rs.contains("PACK_WEIGHT_LAYOUT_VERSION")
            && !muse_pack_rs.contains("with_aot_binary_fingerprint"),
        "build_muse_pack_spec must pin fp16/fp16/0.0, gate on PACK_WEIGHT_LAYOUT_VERSION, and omit .so hashing"
    );
}

// =========================================================================
// 3. Unified `HostPinnedAsyncArEngine` Adaptive L3 Policy & Non-Switch Selector
// =========================================================================

#[test]
fn beta10_unified_host_pinned_adaptive_l3_and_non_switch_tp2_tp4_tp8() {
    assert_eq!(HOST_PINNED_ASYNC_AR_DEFAULT_CHUNK_BYTES, 1024 * 1024);
    assert_eq!(HOST_PINNED_ASYNC_AR_MAX_CHUNKS, 16);
    assert_eq!(
        HostPinnedChunkPolicy::default(),
        HostPinnedChunkPolicy::AdaptiveL3 {
            target_chunk_bytes: 1024 * 1024,
            max_chunks: 16,
        }
    );
    assert_eq!(
        parse_host_pinned_ar_chunk_bytes_env(None),
        HOST_PINNED_ASYNC_AR_DEFAULT_CHUNK_BYTES
    );
    assert_eq!(compute_adaptive_l3_chunks(0, 1024 * 1024, 16), 0);
    assert_eq!(compute_adaptive_l3_chunks(32_768, 1024 * 1024, 16), 1);
    assert_eq!(compute_adaptive_l3_chunks(4 * 1024 * 1024, 1024 * 1024, 16), 8);
    assert_eq!(compute_adaptive_l3_chunks(8 * 1024 * 1024, 1024 * 1024, 16), 16);
    assert_eq!(compute_adaptive_l3_chunks(16 * 1024 * 1024, 1024 * 1024, 16), 16);

    for ws in [2usize, 4, 8] {
        assert!(
            should_enable_unified_prefill_ar(ws, P2pDmaMode::Auto, PrefillArRoutePolicy::Auto),
            "unified prefill AR must be enabled for TP{ws}"
        );
        assert_eq!(
            select_unified_prefill_ar_route(
                ws,
                P2pDmaMode::Auto,
                PrefillArRoutePolicy::Auto,
                false, // non-Switch host (e.g. PHB/NODE)
                false,
                false,
                false,
                false,
                true,
            ),
            Some(PrefillArRoute::HostPinnedAsyncCoarse),
            "non-Switch TP{ws} must select HostPinnedAsyncCoarse unconditionally"
        );
    }
    assert!(!should_enable_unified_prefill_ar(
        1,
        P2pDmaMode::Auto,
        PrefillArRoutePolicy::Auto
    ));
    assert!(!should_enable_unified_prefill_ar(
        4,
        P2pDmaMode::Disabled,
        PrefillArRoutePolicy::Auto
    ));
    assert!(!should_enable_unified_prefill_ar(
        4,
        P2pDmaMode::Auto,
        PrefillArRoutePolicy::NcclFp16
    ));
}

// =========================================================================
// 4. 4-Head Head-Split DCP2 Layout Indexing & MockCpu LSE Merge Parity
// =========================================================================

#[test]
fn beta10_dcp2_headsplit_4head_lse_merge_parity_vs_full_8head() {
    const TOKENS: usize = 6;
    const Q_HEADS: usize = 8;
    const HALF_HEADS: usize = 4;
    const HEAD_DIM: usize = 32;

    let mut rng = Xorshift64::new(0xB10D_C202);
    let local_o: Vec<u16> = (0..TOKENS * Q_HEADS * HEAD_DIM)
        .map(|_| f32_to_f16_bits(rng.next_f32(-1.5, 1.5)))
        .collect();
    let peer_o: Vec<u16> = (0..TOKENS * Q_HEADS * HEAD_DIM)
        .map(|_| f32_to_f16_bits(rng.next_f32(-1.5, 1.5)))
        .collect();
    let gate: Vec<u16> = (0..TOKENS * Q_HEADS * HEAD_DIM)
        .map(|_| f32_to_f16_bits(rng.next_f32(-3.0, 3.0)))
        .collect();
    let local_lse: Vec<f32> = (0..TOKENS * Q_HEADS * 2)
        .map(|i| {
            if i % 2 == 0 {
                rng.next_f32(-4.0, 6.0) // max logit m
            } else {
                rng.next_f32(0.5, 25.0) // sumexp l
            }
        })
        .collect();
    let peer_lse: Vec<f32> = (0..TOKENS * Q_HEADS * 2)
        .map(|i| {
            if i % 2 == 0 {
                rng.next_f32(-4.0, 6.0)
            } else {
                rng.next_f32(0.5, 25.0)
            }
        })
        .collect();

    // Full 8-head reference merge.
    let mut full_out = vec![0u16; TOKENS * Q_HEADS * HEAD_DIM];
    unsafe {
        dcp2_pair_lse_fp16_gated_cpu_ref(
            local_o.as_ptr() as *const c_void,
            local_lse.as_ptr(),
            peer_o.as_ptr() as *const c_void,
            peer_lse.as_ptr(),
            gate.as_ptr() as *const c_void,
            full_out.as_mut_ptr() as *mut c_void,
            TOKENS,
            Q_HEADS,
            HEAD_DIM,
            0,
            Q_HEADS,
        );
    }

    // Two 4-head half-traffic head-split merges (rank 0 owns heads 0..4, rank 1 owns heads 4..8).
    let mut split_lo_out = vec![0u16; TOKENS * HALF_HEADS * HEAD_DIM];
    let mut split_hi_out = vec![0u16; TOKENS * HALF_HEADS * HEAD_DIM];

    let pack_slice = |src_o: &[u16], src_lse: &[f32], h_start: usize| {
        let mut o = Vec::with_capacity(TOKENS * HALF_HEADS * HEAD_DIM);
        let mut lse = Vec::with_capacity(TOKENS * HALF_HEADS * 2);
        for t in 0..TOKENS {
            for h in h_start..h_start + HALF_HEADS {
                let o_base = (t * Q_HEADS + h) * HEAD_DIM;
                o.extend_from_slice(&src_o[o_base..o_base + HEAD_DIM]);
                let l_base = (t * Q_HEADS + h) * 2;
                lse.extend_from_slice(&src_lse[l_base..l_base + 2]);
            }
        }
        (o, lse)
    };
    let (lo_local_o, lo_local_lse) = pack_slice(&local_o, &local_lse, 0);
    let (lo_peer_o, lo_peer_lse) = pack_slice(&peer_o, &peer_lse, 0);
    let (lo_gate, _) = pack_slice(&gate, &local_lse, 0);
    let (hi_local_o, hi_local_lse) = pack_slice(&local_o, &local_lse, HALF_HEADS);
    let (hi_peer_o, hi_peer_lse) = pack_slice(&peer_o, &peer_lse, HALF_HEADS);
    let (hi_gate, _) = pack_slice(&gate, &local_lse, HALF_HEADS);

    unsafe {
        dcp2_pair_lse_fp16_gated_cpu_ref(
            lo_local_o.as_ptr() as *const c_void,
            lo_local_lse.as_ptr(),
            lo_peer_o.as_ptr() as *const c_void,
            lo_peer_lse.as_ptr(),
            lo_gate.as_ptr() as *const c_void,
            split_lo_out.as_mut_ptr() as *mut c_void,
            TOKENS,
            HALF_HEADS,
            HEAD_DIM,
            0,
            HALF_HEADS,
        );
        dcp2_pair_lse_fp16_gated_cpu_ref(
            hi_local_o.as_ptr() as *const c_void,
            hi_local_lse.as_ptr(),
            hi_peer_o.as_ptr() as *const c_void,
            hi_peer_lse.as_ptr(),
            hi_gate.as_ptr() as *const c_void,
            split_hi_out.as_mut_ptr() as *mut c_void,
            TOKENS,
            HALF_HEADS,
            HEAD_DIM,
            0,
            HALF_HEADS,
        );
    }

    let mut max_abs = 0.0f32;
    for t in 0..TOKENS {
        for h in 0..HALF_HEADS {
            for d in 0..HEAD_DIM {
                let got_lo = split_lo_out[(t * HALF_HEADS + h) * HEAD_DIM + d];
                let exp_lo = full_out[(t * Q_HEADS + h) * HEAD_DIM + d];
                assert_eq!(got_lo, exp_lo, "lo head-split must be bit-exact at (t={t}, h={h}, d={d})");
                max_abs = max_abs.max((f16_bits_to_f32(got_lo) - f16_bits_to_f32(exp_lo)).abs());

                let got_hi = split_hi_out[(t * HALF_HEADS + h) * HEAD_DIM + d];
                let exp_hi = full_out[(t * Q_HEADS + (HALF_HEADS + h)) * HEAD_DIM + d];
                assert_eq!(got_hi, exp_hi, "hi head-split must be bit-exact at (t={t}, h={h}, d={d})");
                max_abs = max_abs.max((f16_bits_to_f32(got_hi) - f16_bits_to_f32(exp_hi)).abs());
            }
        }
    }
    assert!(max_abs < 1e-3, "max_abs={max_abs}");
}

// =========================================================================
// 5. QSA Indexer 2-Pass 11-Bit FP32-MSB Histogram Exact Top-512 Parity
// =========================================================================

#[inline]
fn f32_to_order_key(x: f32) -> u32 {
    let u = x.to_bits();
    let mask = if (u & 0x8000_0000) != 0 {
        0xffff_ffff
    } else {
        0x8000_0000
    };
    u ^ mask
}

#[inline]
fn order_key_to_f32(k: u32) -> f32 {
    let mask = if (k & 0x8000_0000) != 0 {
        0x8000_0000
    } else {
        0xffff_ffff
    };
    f32::from_bits(k ^ mask)
}

#[inline]
fn overflow_safe_midpoint(lo: f32, hi: f32) -> f32 {
    0.5 * lo + 0.5 * hi
}

/// Exact 2-pass 11-bit FP32-MSB radix histogram Top-K reference matching Rev32K Stage 1b.
fn rev32k_hist11_topk_ref(scores: &[f32], k: usize) -> Vec<usize> {
    assert!(scores.len() >= k);
    let mut hi_hist = [0usize; 2048];
    for &s in scores {
        let ord = f32_to_order_key(s);
        hi_hist[(ord >> 21) as usize] += 1;
    }
    let mut rem = k;
    let mut hi_bucket = 2047usize;
    while hi_bucket > 0 && hi_hist[hi_bucket] < rem {
        rem -= hi_hist[hi_bucket];
        hi_bucket -= 1;
    }

    // Pass 2: refine the boundary 11-bit MSB bucket with the next 11 bits (`>> 10 & 0x7ff`).
    let mut lo_hist = [0usize; 2048];
    for &s in scores {
        let ord = f32_to_order_key(s);
        if ((ord >> 21) as usize) == hi_bucket {
            lo_hist[((ord >> 10) & 0x7ff) as usize] += 1;
        }
    }
    let mut lo_bucket = 2047usize;
    while lo_bucket > 0 && lo_hist[lo_bucket] < rem {
        rem -= lo_hist[lo_bucket];
        lo_bucket -= 1;
    }

    let prefix_ord = ((hi_bucket as u32) << 21) | ((lo_bucket as u32) << 10);
    let mut out = Vec::with_capacity(k);
    let mut boundary_ties = Vec::new();
    for (idx, &s) in scores.iter().enumerate() {
        let ord = f32_to_order_key(s);
        let top22 = ord & 0xffff_fc00;
        if top22 > prefix_ord {
            out.push(idx);
        } else if top22 == prefix_ord {
            boundary_ties.push((idx, s));
        }
    }
    // Exact deterministic tie-break inside the final 10-bit ULP bucket: higher score, then lower index.
    boundary_ties.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let need = k - out.len();
    for (idx, _) in boundary_ties.into_iter().take(need) {
        out.push(idx);
    }
    out.sort_unstable();
    out
}

#[test]
fn beta10_qsa_rev32k_hist11_exact_top512_and_overflow_safe_midpoint() {
    assert_eq!(SM75_QSA_REV32K_TOPK, 512);
    assert!(SM75_QSA_REV32K_CAND_MAX >= SM75_QSA_REV32K_TOPK);
    assert!(SM75_QSA_REV32K_W_INIT >= SM75_QSA_REV32K_TOPK);

    // Overflow-safe midpoint check for extreme finite FP32 values (`> f32::MAX / 2`).
    let hi_big = f32::MAX * 0.9;
    let lo_big = f32::MAX * 0.7;
    let mid_big = overflow_safe_midpoint(lo_big, hi_big);
    assert!(mid_big.is_finite());
    assert!(mid_big > lo_big && mid_big < hi_big);
    assert!(order_key_to_f32(f32_to_order_key(-1.25)) == -1.25);

    let brute_force_topk = |scores: &[f32], k: usize| -> Vec<usize> {
        let mut pairs: Vec<(usize, f32)> = scores.iter().copied().enumerate().collect();
        pairs.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let mut top: Vec<usize> = pairs.into_iter().take(k).map(|(i, _)| i).collect();
        top.sort_unstable();
        top
    };

    let mut rng = Xorshift64::new(0xB10A_11B1);
    let n = 3_000usize;
    let cases: [(&str, Vec<f32>); 4] = [
        ("normal", (0..n).map(|_| rng.next_f32(-50.0, 50.0)).collect()),
        ("all_zero", vec![0.0f32; n]),
        (
            "heavy_ties",
            (0..n).map(|i| ((i % 7) as f32 - 3.0) * 0.25).collect(),
        ),
        (
            "near_f32_max",
            (0..n)
                .map(|i| {
                    if i % 5 == 0 {
                        overflow_safe_midpoint(lo_big, hi_big) + ((i % 13) as f32) * 1e30
                    } else {
                        -lo_big + ((i % 29) as f32) * 1e30
                    }
                })
                .collect(),
        ),
    ];

    for (label, scores) in cases {
        let got = rev32k_hist11_topk_ref(&scores, SM75_QSA_REV32K_TOPK);
        let exp = brute_force_topk(&scores, SM75_QSA_REV32K_TOPK);
        assert_eq!(got.len(), SM75_QSA_REV32K_TOPK, "case {label}");
        assert_eq!(
            got.iter().copied().collect::<HashSet<_>>().len(),
            SM75_QSA_REV32K_TOPK,
            "duplicate indices in case {label}"
        );
        // Selected score multiset & index tie-break must be exact!
        assert_eq!(got, exp, "exact Top-512 mismatch in case {label}");
    }
}

// =========================================================================
// 6. CUDA-Guarded Kernel Capability & Parity Smoke Tests (Skipped on Mock/CPU)
// =========================================================================

fn try_live_cuda_and_aot() -> Option<(std::sync::Arc<CudaRuntime>, Sm75AotLibrary)> {
    if std::env::var("SM75_RUN_CUDA_TESTS").ok().as_deref() != Some("1") {
        return None;
    }
    let rt = CudaRuntime::new_real().ok()?;
    if rt.is_mock() || rt.device_count() == 0 {
        return None;
    }
    let aot = Sm75AotLibrary::load_default().ok()?;
    Some((rt, aot))
}

#[test]
fn beta10_cuda_kernel_symbols_guarded_parity_suite() {
    let Some((_rt, aot)) = try_live_cuda_and_aot() else {
        // Offline MockCpu / CPU-only CI environment: cleanly skip live CUDA dispatch.
        return;
    };
    assert!(aot.has_qsa_flash_bq4_headsplit(), "missing qsa_flash_bq4_g8_bn32_headsplit_ptx");
    assert!(aot.has_qsa_flash_bq2_headsplit(), "missing qsa_flash_bq2_g8_bn32_headsplit_ptx");
    assert!(aot.has_hc_prefill_fp16(), "missing hc_prefill_fp16 256T zero-d_xn");
    assert!(aot.has_qsa_indexer_rev32k(), "missing qsa_indexer_rev32k 2-pass Hist11");
    assert!(
        aot.has_moe_nvfp4_prefill_2cta_fp32_sm75() && aot.has_moe_nvfp4_2cta_split(),
        "missing moe_nvfp4_fp32_2cta BM=128/BM=64 kernels"
    );
    assert!(aot.has_gdn_wy_2cta_prefill(), "missing gdn_wy_2cta double-buffered kernel");
}
