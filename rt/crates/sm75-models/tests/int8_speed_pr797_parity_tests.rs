//! Full-stack `v0.2.2-beta11` PR #797 INT8 Turbo parity & invariant test suite (`sm75-models`):
//!
//! 1. **Pillar A (INT8-g128 Prefill AllReduce)**:
//!    - Dual-section `132 B / 128 elems` (`-48.44%` PCIe bytes) wire sizing parity across
//!      `sm75-aot-sys` and `sm75-cuda`.
//!    - Balanced-tree FP32 4-rank & 8-rank reduction over Qwen4 (`H=2048`) and Qwen3.8 (`H=5120`)
//!      transformer activations (Gaussian + realistic channel outliers): SQNR `>= 38.0 dB` +
//!      NaN/Inf sanitization (`NaN -> 0.0`, `+/-Inf -> +/-65504.0`).
//!    - End-to-end multi-rank Mock-CUDA `PrefillAr2MbBackend::{allreduce_slot_with_dtype,
//!      submit_slot_with_dtype}` covering bidirectional INT8, `oneway_d2h`, lossless `Fp16`, and
//!      `force_fp16` fallback across TP4 & TP8.
//!    - Strict runtime guard verification (`PrefillAr2MbBackend::can_use_prefill_ar_int8`).
//! 2. **Pillar B (QSA10 Pool-2 Page-Local SoA INT8)**:
//!    - Exact DCP 1/2/4 page byte parity (`528 / 1,056 / 2,112 B`, 16B aligned) between
//!      `QsaIndexerDType::bytes_per_compressed_page` and `sm75_qsa_pool2_int8_soa_page_bytes`.
//!    - Deterministic `D=128, H=4, N=2048` Page-Local SoA `132 B/block` INT8 ReLU-weighted
//!      scoring vs exact FP32 reference: Top-512 recall `>= 99.5%` + dequant SQNR `>= 38.0 dB`.
//!    - Compile-time type isolation of `CompKCachePtr` / `CompKCacheMutPtr`.
//! 3. **V5 SSD Pre-Read Fail-Closed Guard (`qwen4::ssd_v5`)**:
//!    - Direct verification of `validate_qwen4_v5_restore_manifest` across valid FP16/INT8
//!      super-blob manifests and all 5 fail-closed mismatch modes (`pool2_dtype`, `kv_dtype`,
//!      `r.bytes % p2_per_blk != 0`, `> 64` blocks/blob, `sum_p2_blocks != sum_p1_blocks`).
//!    - Direct verification of `qwen4_v5_rank_scoped_keys_with_indexer` FP16 legacy bit-exactness
//!      vs INT8 `:idx=Int8` namespace isolation.
//! 4. **`.sm75pack` v2 `PackCacheKey` Zero-Invalidation**:
//!    - Byte-identical SHA-256, short hex, and rank filename across beta10 vs beta11 runtime knobs
//!      (`prefill_ar_dtype`, `qsa_indexer_dtype`, `moe_prefill_accum`, `prefill_ar_oneway_d2h`,
//!      `precision_mode` with unchanged `dense_quant`/`lm_head_quant`), disjoint FP16 vs INT8
//!      packs, and Muse-Glimmer `("fp16", "fp16")` lock.
//! 5. **Pillar C-2 / C-3 & Arch-Aware SSOT Invariants**:
//!    - `resolve_moe_prefill_accum` (`Fp16Prescaled` strictly Qwen4-FP8 `Int8Speed` only;
//!      Qwen4-NVFP4, Qwen3.8, Muse, and `Fp16Quality` stay `Fp32`).
//!    - `expand_precision_mode_for_arch` / `infer_precision_mode_for_arch` (Qwen3.8 `Int8Speed`
//!      never misclassified as `Custom`; Muse hard-locked `Fp16Quality`).
//!    - `dense_int8_fused_prefill_shape_valid` across all Qwen3.8 TP4 dense projections.
//!    - `PrefillFastPathFlags` bits 7..10 round-trip & `DebugOverrides` rollback isolation.

use sm75_aot_sys::{
    sm75_ar_packed_int8_g128_bytes, sm75_qsa_pool2_int8_soa_page_bytes,
    SM75_INT8_AR_GROUP_BYTES, SM75_MOE_PREFILL_ACCUM_FP16_PRESCALED,
    SM75_MOE_PREFILL_ACCUM_FP32_EXACT, SM75_QSA_POOL2_INT8_SOA_BLOCK_BYTES,
};
use sm75_core::config::{
    DenseQuantMode, KvCacheDType, LmHeadQuantMode, ModelArch, MoePrefillAccumMode, PrecisionMode,
    PrefillArDType, QsaIndexerDType, QuantScheme,
};
use sm75_core::metrics::PrefillFastPathFlags;
use sm75_core::tuning::{
    expand_precision_mode_for_arch, infer_precision_mode_for_arch, resolve_moe_prefill_accum,
    DebugEnvOverride, DebugOverrides, EffectiveRuntimeConfig, HardwareTopologyProfile,
    RtTuningConfig, SCHEMA_HASH,
};
use sm75_core::{ParallelTopology, Sm75Config};
use sm75_cuda::p2p::{
    has_p2p_int8_ar_aot_symbols, int8_ar_packed_bytes, HostPinnedChunkPolicy, INT8_AR_GROUP_BYTES,
    INT8_AR_MAX_PASS_ELEMS, INT8_AR_RING_SLOTS, INT8_AR_RING_SLOT_MAX_ELEMS,
    PREFILL_INT8_AR_MIN_ELEMS,
};
use sm75_cuda::CudaRuntime;
use sm75_kvcache::{
    sha256_hex, BlobRef, DiskCheckpointManifest, ModelPayloadManifest, Qwen4PayloadManifest,
};
use sm75_loader::{ModelPackSpec, PackCacheKey, ShardFingerprint, SM75PACK_FORMAT_VERSION};
use sm75_models::common::comm::PrefillAr2MbBackend;
use sm75_models::common::gemm::dense_int8_fused_prefill_shape_valid;
use sm75_models::models::qwen4::config::QWEN4_V5_BLOCKS_PER_BLOB;
use sm75_models::models::qwen4::ssd_v5::{
    qwen4_v5_rank_scoped_keys, qwen4_v5_rank_scoped_keys_with_indexer,
    validate_qwen4_v5_restore_manifest,
};
use sm75_models::models::qwen4::weights::{CompKCacheMutPtr, CompKCachePtr};
use std::collections::HashSet;
use std::ffi::c_void;
use std::sync::Arc;

// =========================================================================
// Deterministic PRNG, FP16 codec, and exact Pillar-A / Pillar-B CPU math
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

    fn next_u01(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32)
    }

    /// Deterministic Irwin-Hall(12) unit-variance Gaussian approximation (`mean=0, var=1`).
    fn next_normal(&mut self) -> f32 {
        let mut sum = 0.0f32;
        for _ in 0..12 {
            sum += self.next_u01();
        }
        sum - 6.0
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

/// Mirror `p2p_int8_ar_sm75.cu::sanitize_finite_f32`: finite unchanged; NaN -> 0; +/-Inf -> +/-65504.
#[inline]
fn sanitize_finite_f32(v: f32) -> f32 {
    if v.is_finite() {
        v
    } else if v.is_nan() {
        0.0
    } else if v.is_sign_negative() {
        -65504.0
    } else {
        65504.0
    }
}

/// Pack FP32 values (`num_elems % 128 == 0`) into the exact Pillar-A dual-section wire buffer:
/// `[int8_t q[num_elems] | float scale[num_elems / 128]]` (`132 B / 128 elems`).
fn pack_dual_section_int8_g128(src: &[f32]) -> Vec<u8> {
    assert_eq!(src.len() % 128, 0);
    let n = src.len();
    let num_groups = n / 128;
    let mut packed = vec![0u8; n + num_groups * 4];
    for g in 0..num_groups {
        let base = g * 128;
        let mut amax = 0.0f32;
        let mut clean = [0.0f32; 128];
        for j in 0..128 {
            let v = sanitize_finite_f32(src[base + j]);
            clean[j] = v;
            amax = amax.max(v.abs());
        }
        let (scale, inv) = if amax > 1e-30 && amax.is_finite() {
            (amax / 127.0, 127.0 / amax)
        } else {
            (0.0, 0.0)
        };
        for j in 0..128 {
            let q = (clean[j] * inv).round().clamp(-127.0, 127.0) as i8;
            packed[base + j] = q as u8;
        }
        let sc_off = n + g * 4;
        packed[sc_off..sc_off + 4].copy_from_slice(&scale.to_le_bytes());
    }
    packed
}

fn unpack_dual_section_int8_g128(packed: &[u8], num_elems: usize) -> Vec<f32> {
    assert_eq!(num_elems % 128, 0);
    let num_groups = num_elems / 128;
    assert_eq!(packed.len(), num_elems + num_groups * 4);
    let mut out = vec![0.0f32; num_elems];
    for g in 0..num_groups {
        let sc_off = num_elems + g * 4;
        let scale = f32::from_le_bytes([
            packed[sc_off],
            packed[sc_off + 1],
            packed[sc_off + 2],
            packed[sc_off + 3],
        ]);
        let base = g * 128;
        for j in 0..128 {
            let q = packed[base + j] as i8;
            out[base + j] = (q as f32) * scale;
        }
    }
    out
}

/// Deterministic balanced-tree FP32 reduction over `2 | 4 | 8` packed dual-section INT8-g128
/// buffers, returning both FP32 sum (oneway D2H) and re-packed dual-section INT8 (bidirectional).
fn reduce_balanced_tree_int8_g128(rank_packed: &[Vec<u8>], num_elems: usize) -> (Vec<f32>, Vec<u8>) {
    assert!(matches!(rank_packed.len(), 2 | 4 | 8));
    let mut level: Vec<Vec<f32>> = rank_packed
        .iter()
        .map(|p| unpack_dual_section_int8_g128(p, num_elems))
        .collect();
    while level.len() > 1 {
        let mut next = Vec::with_capacity(level.len() / 2);
        for pair in level.chunks_exact(2) {
            let mut sum = vec![0.0f32; num_elems];
            for i in 0..num_elems {
                sum[i] = pair[0][i] + pair[1][i];
            }
            next.push(sum);
        }
        level = next;
    }
    let fp32_sum = level.pop().unwrap();
    let repacked = pack_dual_section_int8_g128(&fp32_sum);
    (fp32_sum, repacked)
}

fn compute_sqnr_db(reference: &[f32], approx: &[f32]) -> f64 {
    assert_eq!(reference.len(), approx.len());
    let mut sig = 0.0f64;
    let mut err = 0.0f64;
    for (&r, &a) in reference.iter().zip(approx.iter()) {
        assert!(a.is_finite(), "non-finite value in SQNR approx: {a}");
        let rf = f64::from(r);
        let d = rf - f64::from(a);
        sig += rf * rf;
        err += d * d;
    }
    if err <= 1e-30 {
        120.0
    } else {
        10.0 * (sig / err).log10()
    }
}

// =========================================================================
// 1. Pillar A — 132 B/128-elem AR SQNR (>= 38 dB), Sanitization & Guards
// =========================================================================

#[test]
fn beta11_pillar_a_int8_ar_wire_format_sqnr_balanced_tree_and_nan_sanitization() {
    // 1. Exact cross-crate wire sizing parity (`132 B / 128 elems`, `-48.4375%` vs FP16).
    assert_eq!(SM75_INT8_AR_GROUP_BYTES, 132);
    assert_eq!(INT8_AR_GROUP_BYTES, 132);
    assert_eq!(PREFILL_INT8_AR_MIN_ELEMS, 8192);
    assert_eq!(INT8_AR_RING_SLOTS, 4);
    assert_eq!(INT8_AR_RING_SLOT_MAX_ELEMS, 1_048_576);
    assert!(INT8_AR_MAX_PASS_ELEMS >= INT8_AR_RING_SLOT_MAX_ELEMS);

    for elems in [128usize, 2048, 5120, 8192, 16_384, 20_480, 1_048_576] {
        let expected = (elems / 128) * 132;
        assert_eq!(sm75_ar_packed_int8_g128_bytes(elems), expected);
        assert_eq!(int8_ar_packed_bytes(elems), expected);
        // Strict 48.4375% wire byte savings vs 2 B/elem FP16.
        let fp16_bytes = elems * 2;
        let savings = 1.0 - (expected as f64) / (fp16_bytes as f64);
        assert!((savings - 0.484375).abs() < 1e-12);
    }

    // 2. Balanced-tree 4-rank & 8-rank SQNR >= 38.0 dB on Qwen4 (H=2048) & Qwen3.8 (H=5120)
    //    transformer activations with realistic 5x channel outlier spikes.
    let mut rng = Xorshift64::new(0xB11A_1001);
    for &(world_size, num_elems) in &[
        (4usize, 8 * 2048usize), // Qwen4 H=2048 (16 g128/row), TP4
        (8usize, 8 * 2048usize), // Qwen4 H=2048, TP8
        (4usize, 4 * 5120usize), // Qwen3.8 H=5120 (40 g128/row), TP4
        (8usize, 4 * 5120usize), // Qwen3.8 H=5120, TP8
    ] {
        let mut rank_f32 = Vec::with_capacity(world_size);
        let mut rank_packed = Vec::with_capacity(world_size);
        for r in 0..world_size {
            let mut v = Vec::with_capacity(num_elems);
            for i in 0..num_elems {
                let mut x = rng.next_normal() * 0.5;
                if (i % 128) == 7 && ((i / 128 + r) % 4) == 0 {
                    x *= 5.0;
                }
                // Round through FP16 to match real GPU FP16 activation inputs.
                v.push(f16_bits_to_f32(f32_to_f16_bits(x)));
            }
            rank_packed.push(pack_dual_section_int8_g128(&v));
            rank_f32.push(v);
        }

        let mut ref_sum = vec![0.0f32; num_elems];
        for r in 0..world_size {
            for i in 0..num_elems {
                ref_sum[i] += rank_f32[r][i];
            }
        }
        let (oneway_fp32, bidir_packed) = reduce_balanced_tree_int8_g128(&rank_packed, num_elems);
        let bidir_fp32 = unpack_dual_section_int8_g128(&bidir_packed, num_elems);

        let sqnr_oneway = compute_sqnr_db(&ref_sum, &oneway_fp32);
        let sqnr_bidir = compute_sqnr_db(&ref_sum, &bidir_fp32);
        assert!(
            sqnr_bidir >= 38.0,
            "bidirectional INT8-g128 AR SQNR below 38 dB for ws={world_size} elems={num_elems}: {sqnr_bidir:.2} dB"
        );
        assert!(
            sqnr_oneway >= sqnr_bidir,
            "one-way D2H INT8 AR SQNR ({sqnr_oneway:.2} dB) must be >= bidirectional ({sqnr_bidir:.2} dB)"
        );
    }

    // 3. NaN / +/-Inf / all-zero group sanitization parity with `p2p_int8_ar_sm75.cu`.
    let mut dirty = vec![0.0f32; 256];
    // Group 0: contains NaN, +Inf, -Inf, and normal finite values.
    dirty[0] = f32::NAN;
    dirty[1] = f32::INFINITY;
    dirty[2] = f32::NEG_INFINITY;
    dirty[3] = 12.5;
    dirty[4] = -25.0;
    // Group 1: exact all-zero group (must produce scale = 0.0 and zero outputs, no div-by-zero NaN).
    let packed_dirty = pack_dual_section_int8_g128(&dirty);
    let unpacked_dirty = unpack_dual_section_int8_g128(&packed_dirty, 256);
    assert!(unpacked_dirty.iter().all(|v| v.is_finite()));
    assert_eq!(unpacked_dirty[0], 0.0);
    assert!((unpacked_dirty[1] - 65504.0).abs() <= 1.0);
    assert!((unpacked_dirty[2] + 65504.0).abs() <= 1.0);
    for &z in &unpacked_dirty[128..256] {
        assert_eq!(z, 0.0);
    }
}

#[test]
fn beta11_pillar_a_prefill_ar_int8_runtime_guards_and_mock_e2e_tp4_tp8() {
    // 1. Strict `PrefillAr2MbBackend::can_use_prefill_ar_int8` guard rejection matrix.
    let aot_loaded = has_p2p_int8_ar_aot_symbols();
    // Must reject lossless Fp16 dtype.
    assert!(!PrefillAr2MbBackend::can_use_prefill_ar_int8(
        PrefillArDType::Fp16,
        16_384,
        4,
        false,
        false
    ));
    // Must reject inside CUDA Graph capture.
    assert!(!PrefillAr2MbBackend::can_use_prefill_ar_int8(
        PrefillArDType::Int8,
        16_384,
        4,
        true,
        false
    ));
    // Must reject when force_fp16 override is active.
    assert!(!PrefillAr2MbBackend::can_use_prefill_ar_int8(
        PrefillArDType::Int8,
        16_384,
        4,
        false,
        true
    ));
    // Must reject num_elems < 8192.
    for small in [0usize, 128, 2048, 4096, 8064] {
        assert!(!PrefillAr2MbBackend::can_use_prefill_ar_int8(
            PrefillArDType::Int8,
            small,
            4,
            false,
            false
        ));
    }
    // Must reject unaligned num_elems % 128 != 0.
    for unaligned in [8193usize, 8200, 8256, 16_384 + 64] {
        assert!(!PrefillAr2MbBackend::can_use_prefill_ar_int8(
            PrefillArDType::Int8,
            unaligned,
            4,
            false,
            false
        ));
    }
    // Must reject unsupported world_size (TP=1, 3, 6, 16).
    for bad_ws in [0usize, 1, 3, 6, 16] {
        assert!(!PrefillAr2MbBackend::can_use_prefill_ar_int8(
            PrefillArDType::Int8,
            16_384,
            bad_ws,
            false,
            false
        ));
    }
    // Eligible shapes across TP=2/4/8 match AOT symbol presence exactly.
    for ws in [2usize, 4, 8] {
        for elems in [8192usize, 8 * 2048, 4 * 5120] {
            assert_eq!(
                PrefillAr2MbBackend::can_use_prefill_ar_int8(
                    PrefillArDType::Int8,
                    elems,
                    ws,
                    false,
                    false
                ),
                aot_loaded
            );
        }
    }

    // 2. End-to-end Mock-CUDA multi-rank `PrefillAr2MbBackend::allreduce_slot_with_dtype` &
    //    `submit_slot_with_dtype` exercising real `HostPinnedAsyncArEngine` INT8-g128 reducers
    //    across TP=4 (Qwen3.8 H=5120) and TP=8 (Qwen4 H=2048).
    let mut rng = Xorshift64::new(0xB11A_2026);
    for &(ws, elems, dev_base) in &[(4usize, 4 * 5120usize, 810i32), (8usize, 8 * 2048usize, 820i32)]
    {
        let rt = CudaRuntime::new_mock(ws, 16 * 1024 * 1024 * 1024);
        let devs: Vec<i32> = (0..ws).map(|i| dev_base + i as i32).collect();
        let backend = PrefillAr2MbBackend::init_host_pinned_async(
            &rt,
            &devs,
            elems,
            HostPinnedChunkPolicy::default(),
        )
        .expect("init mock HostPinnedAsyncArEngine");

        let inputs_f16: Vec<Vec<u16>> = (0..ws)
            .map(|r| {
                (0..elems)
                    .map(|i| {
                        let mut x = rng.next_normal() * 0.4;
                        if (i % 128) == 11 && ((i / 128 + r) % 4) == 0 {
                            x *= 4.0;
                        }
                        f32_to_f16_bits(x)
                    })
                    .collect()
            })
            .collect();
        let mut level_f32: Vec<Vec<f32>> = inputs_f16
            .iter()
            .map(|r| r.iter().map(|&h| f16_bits_to_f32(h)).collect())
            .collect();
        while level_f32.len() > 1 {
            let mut next = Vec::with_capacity(level_f32.len() / 2);
            for pair in level_f32.chunks_exact(2) {
                let mut sum = vec![0.0f32; elems];
                for i in 0..elems {
                    sum[i] = pair[0][i] + pair[1][i];
                }
                next.push(sum);
            }
            level_f32 = next;
        }
        let ref_sum_f32 = level_f32.pop().unwrap();
        let ref_fp16_bits: Vec<u16> = ref_sum_f32.iter().map(|&v| f32_to_f16_bits(v)).collect();

        std::thread::scope(|s| {
            for r in 0..ws {
                let b = backend.clone();
                let rt_r = Arc::clone(&rt);
                let in_r = &inputs_f16[r];
                let ref_f32 = &ref_sum_f32;
                let ref_f16 = &ref_fp16_bits;
                s.spawn(move || {
                    let stream = rt_r.create_stream().unwrap();
                    let mut out_bidir = vec![0u16; elems];
                    let mut out_oneway = vec![0u16; elems];
                    let mut out_fp16 = vec![0u16; elems];
                    let mut out_forced = vec![0u16; elems];
                    unsafe {
                        // Bidirectional INT8-g128 via `allreduce_slot_with_dtype`.
                        b.allreduce_slot_with_dtype(
                            r,
                            in_r.as_ptr() as *const c_void,
                            out_bidir.as_mut_ptr() as *mut c_void,
                            elems,
                            0,
                            PrefillArDType::Int8,
                            false,
                            false,
                            &stream,
                        )
                        .unwrap();
                        // One-way D2H INT8 via `submit_slot_with_dtype` + `wait_ticket`.
                        let tk = b
                            .submit_slot_with_dtype(
                                r,
                                in_r.as_ptr() as *const c_void,
                                out_oneway.as_mut_ptr() as *mut c_void,
                                elems,
                                1,
                                PrefillArDType::Int8,
                                true,
                                false,
                                &stream,
                            )
                            .unwrap();
                        b.wait_ticket(tk, &stream).unwrap();
                        // Lossless FP16 path (`PrefillArDType::Fp16`).
                        b.allreduce_slot_with_dtype(
                            r,
                            in_r.as_ptr() as *const c_void,
                            out_fp16.as_mut_ptr() as *mut c_void,
                            elems,
                            0,
                            PrefillArDType::Fp16,
                            false,
                            false,
                            &stream,
                        )
                        .unwrap();
                        // Rollback `force_fp16 = true` must force lossless FP16 even when dtype=Int8.
                        b.allreduce_slot_with_dtype(
                            r,
                            in_r.as_ptr() as *const c_void,
                            out_forced.as_mut_ptr() as *mut c_void,
                            elems,
                            0,
                            PrefillArDType::Int8,
                            false,
                            true,
                            &stream,
                        )
                        .unwrap();
                    }

                    let got_bidir: Vec<f32> =
                        out_bidir.iter().map(|&h| f16_bits_to_f32(h)).collect();
                    let got_oneway: Vec<f32> =
                        out_oneway.iter().map(|&h| f16_bits_to_f32(h)).collect();
                    let sqnr_b = compute_sqnr_db(ref_f32, &got_bidir);
                    let sqnr_o = compute_sqnr_db(ref_f32, &got_oneway);
                    assert!(
                        sqnr_b >= 38.0,
                        "mock HostPinnedAsyncArEngine bidir INT8 SQNR={sqnr_b:.2} dB < 38 dB (ws={ws}, r={r})"
                    );
                    assert!(
                        sqnr_o >= 38.0,
                        "mock HostPinnedAsyncArEngine oneway INT8 SQNR={sqnr_o:.2} dB < 38 dB (ws={ws}, r={r})"
                    );
                    for i in 0..elems {
                        let both_zero =
                            (out_fp16[i] & 0x7FFF) == 0 && (ref_f16[i] & 0x7FFF) == 0;
                        assert!(
                            both_zero || out_fp16[i].abs_diff(ref_f16[i]) <= 1,
                            "Fp16 route diverged at idx={i}: got={} ref={}",
                            out_fp16[i],
                            ref_f16[i]
                        );
                    }
                    assert_eq!(
                        out_forced, out_fp16,
                        "force_fp16 rollback must be bit-identical to lossless Fp16 route"
                    );
                });
            }
        });
        backend.abort();
    }
}

// =========================================================================
// 2. Pillar B — QSA10 Pool-2 Page-Local SoA INT8 Top-512 Recall (>= 99.5%)
// =========================================================================

#[test]
fn beta11_pillar_b_qsa_pool2_int8_soa_page_sizing_and_top512_recall() {
    // 1. Exact DCP 1/2/4 page byte parity & 16B alignment (`528 / 1,056 / 2,112 B`).
    assert_eq!(SM75_QSA_POOL2_INT8_SOA_BLOCK_BYTES, 132);
    for &(comp_page_size, exp_i8, exp_f16) in &[
        (4usize, 528usize, 1024usize),  // DCP=1 (page_size=16, compress_ratio=4)
        (8usize, 1056usize, 2048usize), // DCP=2 (page_size=32, compress_ratio=4)
        (16usize, 2112usize, 4096usize), // DCP=4 (page_size=64, compress_ratio=4)
    ] {
        let i8_core = QsaIndexerDType::Int8.bytes_per_compressed_page(comp_page_size as u64, 128)
            as usize;
        let i8_aot = sm75_qsa_pool2_int8_soa_page_bytes(comp_page_size);
        let f16_core = QsaIndexerDType::Fp16.bytes_per_compressed_page(comp_page_size as u64, 128)
            as usize;
        assert_eq!(i8_core, exp_i8);
        assert_eq!(i8_aot, exp_i8);
        assert_eq!(f16_core, exp_f16);
        assert_eq!(i8_aot % 16, 0, "Pool-2 SoA page must be 16B aligned for LDG.E.128");
    }

    // 2. Deterministic D=128, H=4, N=2048 blocks stored in exact Page-Local SoA byte layout
    //    `page[p] = [int8_t k_q[page_size][128] | float k_scale[page_size]]` (`page_size = 8`).
    const N_BLOCKS: usize = 2048;
    const D: usize = 128;
    const H: usize = 4;
    const TOPK: usize = 512;
    const PAGE_SIZE: usize = 8;
    const NUM_PAGES: usize = N_BLOCKS / PAGE_SIZE;
    const PAGE_BYTES: usize = PAGE_SIZE * SM75_QSA_POOL2_INT8_SOA_BLOCK_BYTES; // 1056 B
    const SCALE_OFF: usize = PAGE_SIZE * D; // 1024 B

    let mut rng = Xorshift64::new(0xB11B_2002);
    let mut topics = vec![[0.0f32; D]; 16];
    let inv_sqrt_d = 1.0f32 / (D as f32).sqrt();
    for topic in &mut topics {
        for v in topic.iter_mut() {
            *v = rng.next_normal() * inv_sqrt_d;
        }
    }

    let mut k_ref = vec![[0.0f32; D]; N_BLOCKS];
    let mut pool2_soa_buf = vec![0u8; NUM_PAGES * PAGE_BYTES];
    let mut k_deq_flat = Vec::with_capacity(N_BLOCKS * D);
    let mut k_ref_flat = Vec::with_capacity(N_BLOCKS * D);

    for b in 0..N_BLOCKS {
        let t_idx = b % 16;
        let sal = 0.6 + 1.4 * (((b * 37) % 100) as f32) / 100.0;
        let mut vec_k = [0.0f32; D];
        let mut sq_sum = 0.0f32;
        for d in 0..D {
            let v = sal * topics[t_idx][d] + 0.35 * rng.next_normal() * inv_sqrt_d;
            vec_k[d] = v;
            sq_sum += v * v;
        }
        let inv_rms = 1.0 / (sq_sum / (D as f32) + 1e-6).sqrt();
        let mut amax = 0.0f32;
        for d in 0..D {
            let normed = f16_bits_to_f32(f32_to_f16_bits(vec_k[d] * inv_rms));
            k_ref[b][d] = normed;
            k_ref_flat.push(normed);
            amax = amax.max(normed.abs());
        }
        let k_scale = if amax > 1e-30 { amax / 127.0 } else { 0.0 };
        let k_inv = if amax > 1e-30 { 127.0 / amax } else { 0.0 };
        let page = b / PAGE_SIZE;
        let po = b % PAGE_SIZE;
        let page_base = page * PAGE_BYTES;
        for d in 0..D {
            let q = (k_ref[b][d] * k_inv).round().clamp(-127.0, 127.0) as i8;
            pool2_soa_buf[page_base + po * D + d] = q as u8;
            k_deq_flat.push((q as f32) * k_scale);
        }
        let sc_base = page_base + SCALE_OFF + po * 4;
        pool2_soa_buf[sc_base..sc_base + 4].copy_from_slice(&k_scale.to_le_bytes());
    }

    // Verify Pool-2 INT8-SoA dequant round-trip SQNR >= 38 dB.
    let k_sqnr = compute_sqnr_db(&k_ref_flat, &k_deq_flat);
    assert!(
        k_sqnr >= 38.0,
        "QSA Pool-2 INT8-SoA K dequant SQNR={k_sqnr:.2} dB < 38 dB"
    );

    // Evaluate 12 queries mirroring `qsa_pool2_int8_sm75.cu::qsa_scorer_dp4a_int8_soa_kernel`:
    // on-the-fly per-head Q quant -> integer dot product -> ReLU -> head-weighted sum.
    let num_queries = 12usize;
    let mut min_recall = 1.0f64;
    let mut sum_recall = 0.0f64;
    for qi in 0..num_queries {
        let mut q_ref = [[0.0f32; D]; H];
        let mut q_i8 = [[0i8; D]; H];
        let mut q_qw = [0.0f32; H];
        let mut w_head = [0.0f32; H];
        // Mix clean semantic queries and tougher higher-noise queries.
        let noise_std = if qi % 3 == 2 { 0.70f32 } else { 0.40f32 };
        for h in 0..H {
            let t_idx = (qi * 3 + h) % 16;
            let mut sq_sum = 0.0f32;
            for d in 0..D {
                let v = 1.5 * topics[t_idx][d] + noise_std * rng.next_normal() * inv_sqrt_d;
                q_ref[h][d] = v;
                sq_sum += v * v;
            }
            let inv_rms = 1.0 / (sq_sum / (D as f32) + 1e-6).sqrt();
            let mut amax = 0.0f32;
            for d in 0..D {
                let normed = f16_bits_to_f32(f32_to_f16_bits(q_ref[h][d] * inv_rms));
                q_ref[h][d] = normed;
                amax = amax.max(normed.abs());
            }
            let q_sc = if amax > 1e-30 { amax / 127.0 } else { 0.0 };
            let q_inv = if amax > 1e-30 { 127.0 / amax } else { 0.0 };
            for d in 0..D {
                q_i8[h][d] = (q_ref[h][d] * q_inv).round().clamp(-127.0, 127.0) as i8;
            }
            w_head[h] = 0.5 + 0.25 * (h as f32);
            q_qw[h] = q_sc * w_head[h] * inv_sqrt_d;
        }

        let mut ref_scores: Vec<(f32, usize)> = Vec::with_capacity(N_BLOCKS);
        let mut i8_scores: Vec<(f32, usize)> = Vec::with_capacity(N_BLOCKS);
        for b in 0..N_BLOCKS {
            let page = b / PAGE_SIZE;
            let po = b % PAGE_SIZE;
            let page_base = page * PAGE_BYTES;
            let k_q_slice = &pool2_soa_buf[page_base + po * D..page_base + (po + 1) * D];
            let sc_base = page_base + SCALE_OFF + po * 4;
            let k_sc = f32::from_le_bytes([
                pool2_soa_buf[sc_base],
                pool2_soa_buf[sc_base + 1],
                pool2_soa_buf[sc_base + 2],
                pool2_soa_buf[sc_base + 3],
            ]);

            let mut s_ref = 0.0f32;
            let mut s_i8 = 0.0f32;
            for h in 0..H {
                let mut dot_f = 0.0f32;
                let mut dot_i = 0i32;
                for d in 0..D {
                    dot_f += q_ref[h][d] * k_ref[b][d];
                    dot_i += i32::from(q_i8[h][d]) * i32::from(k_q_slice[d] as i8);
                }
                let scaled_ref = dot_f * inv_sqrt_d;
                if scaled_ref > 0.0 {
                    s_ref += w_head[h] * scaled_ref;
                }
                if dot_i > 0 {
                    s_i8 = (dot_i as f32).mul_add(k_sc * q_qw[h], s_i8);
                }
            }
            ref_scores.push((s_ref, b));
            i8_scores.push((s_i8, b));
        }

        let cmp_desc = |a: &(f32, usize), b: &(f32, usize)| {
            b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1))
        };
        ref_scores.sort_by(cmp_desc);
        i8_scores.sort_by(cmp_desc);

        let top_ref: HashSet<usize> = ref_scores.iter().take(TOPK).map(|&(_, idx)| idx).collect();
        let top_i8: HashSet<usize> = i8_scores.iter().take(TOPK).map(|&(_, idx)| idx).collect();
        let recall = (top_ref.intersection(&top_i8).count() as f64) / (TOPK as f64);
        min_recall = min_recall.min(recall);
        sum_recall += recall;
        assert!(
            recall >= 0.995,
            "QSA10 Pool-2 INT8-SoA Top-512 recall {recall:.4} < 0.995 on query {qi}"
        );
    }
    let mean_recall = sum_recall / (num_queries as f64);
    assert!(min_recall >= 0.995 && mean_recall >= 0.995);

    // 3. Compile-time type-safe Pool-2 handle distinction (`CompKCachePtr` / `CompKCacheMutPtr`).
    let mut dummy_byte = 0u8;
    let p_fp16 = CompKCachePtr::Fp16(&dummy_byte as *const u8 as *const c_void);
    let p_i8 = CompKCachePtr::Int8Soa(&dummy_byte as *const u8 as *const c_void);
    let m_fp16 = CompKCacheMutPtr::Fp16(&mut dummy_byte as *mut u8 as *mut c_void);
    let m_i8 = CompKCacheMutPtr::Int8Soa(&mut dummy_byte as *mut u8 as *mut c_void);
    assert!(matches!(p_fp16, CompKCachePtr::Fp16(_)));
    assert!(matches!(p_i8, CompKCachePtr::Int8Soa(_)));
    assert!(matches!(m_fp16, CompKCacheMutPtr::Fp16(_)));
    assert!(matches!(m_i8, CompKCacheMutPtr::Int8Soa(_)));
}

// =========================================================================
// 3. V5 SSD Pre-Read Fail-Closed Guard & Rank-Scoped Namespace Isolation
// =========================================================================

fn make_test_v5_manifest(
    kv_dtype: KvCacheDType,
    pool2_dtype: &str,
    p1_blob_bytes: &[u64],
    p2_blob_bytes: &[u64],
) -> (DiskCheckpointManifest, Qwen4PayloadManifest) {
    let to_refs = |sizes: &[u64], tag: &str| -> Vec<BlobRef> {
        sizes
            .iter()
            .enumerate()
            .map(|(i, &bytes)| BlobRef {
                sha256: sha256_hex(format!("{tag}:{i}:{bytes}").as_bytes()),
                bytes,
            })
            .collect()
    };
    let q4 = Qwen4PayloadManifest {
        pool1_qsa_kv: to_refs(p1_blob_bytes, "p1"),
        pool2_indexer_k: to_refs(p2_blob_bytes, "p2"),
        pool3_gdn_ssm: Vec::new(),
        pool3_gdn_conv: Vec::new(),
        pool4_ple_conv: Vec::new(),
        pool2_dtype: pool2_dtype.to_string(),
    };
    let manifest = DiskCheckpointManifest {
        key: "ckpt_key_test".to_string(),
        identity: "id_test".to_string(),
        family: "qwen4_full".to_string(),
        kind: "prefix".to_string(),
        length: 4096,
        prefix: "ckpt_key_test".to_string(),
        provenance: "rank=0:tp=4:dcp=2".to_string(),
        kv_dtype: format!("{kv_dtype:?}"),
        layout: "q4_p16_dcp2_sb64".to_string(),
        page_identity: Vec::new(),
        kv_bundles: Vec::new(),
        prompt_end: false,
        payload: Some(ModelPayloadManifest::Qwen4(q4.clone())),
        created_ns: 0,
    };
    (manifest, q4)
}

#[test]
fn beta11_v5_ssd_pre_read_fail_closed_guard_and_rank_key_isolation() {
    // Qwen4 TP4/DCP2 FP8 KV: 10 QSA layers * (81,920 B Pool-1 + 20,480 B Pool-2 FP16 or 10,560 B INT8).
    let p1_per_blk = 81_920usize;
    let p2_fp16_per_blk = 20_480usize;
    let p2_i8_per_blk = 10_560usize;
    assert_eq!(QWEN4_V5_BLOCKS_PER_BLOB, 64);

    // 1. Valid multi-super-blob FP16 manifest (64 + 16 = 80 blocks) -> PASS.
    let (m_fp16, q4_fp16) = make_test_v5_manifest(
        KvCacheDType::Fp8,
        "fp16",
        &[(64 * p1_per_blk) as u64, (16 * p1_per_blk) as u64],
        &[(64 * p2_fp16_per_blk) as u64, (16 * p2_fp16_per_blk) as u64],
    );
    assert!(validate_qwen4_v5_restore_manifest(
        &m_fp16,
        &q4_fp16,
        KvCacheDType::Fp8,
        QsaIndexerDType::Fp16,
        p1_per_blk,
        p2_fp16_per_blk,
    ));

    // 2. Valid multi-super-blob INT8-SoA manifest (64 + 16 = 80 blocks) -> PASS.
    let (m_i8, q4_i8) = make_test_v5_manifest(
        KvCacheDType::Fp8,
        "int8_soa132",
        &[(64 * p1_per_blk) as u64, (16 * p1_per_blk) as u64],
        &[(64 * p2_i8_per_blk) as u64, (16 * p2_i8_per_blk) as u64],
    );
    assert!(validate_qwen4_v5_restore_manifest(
        &m_i8,
        &q4_i8,
        KvCacheDType::Fp8,
        QsaIndexerDType::Int8,
        p1_per_blk,
        p2_i8_per_blk,
    ));

    // 3a. Fail-closed on `pool2_dtype` mismatch (`"fp16"` vs `"int8_soa132"`, and unknown tag).
    assert!(!validate_qwen4_v5_restore_manifest(
        &m_fp16,
        &q4_fp16,
        KvCacheDType::Fp8,
        QsaIndexerDType::Int8,
        p1_per_blk,
        p2_i8_per_blk,
    ));
    assert!(!validate_qwen4_v5_restore_manifest(
        &m_i8,
        &q4_i8,
        KvCacheDType::Fp8,
        QsaIndexerDType::Fp16,
        p1_per_blk,
        p2_fp16_per_blk,
    ));
    let (m_bad_tag, q4_bad_tag) = make_test_v5_manifest(
        KvCacheDType::Fp8,
        "int4_bogus",
        &[(8 * p1_per_blk) as u64],
        &[(8 * p2_i8_per_blk) as u64],
    );
    assert!(!validate_qwen4_v5_restore_manifest(
        &m_bad_tag,
        &q4_bad_tag,
        KvCacheDType::Fp8,
        QsaIndexerDType::Int8,
        p1_per_blk,
        p2_i8_per_blk,
    ));

    // 3b. Fail-closed on `kv_dtype` mismatch (`Fp8` vs `Nvfp4`).
    assert!(!validate_qwen4_v5_restore_manifest(
        &m_i8,
        &q4_i8,
        KvCacheDType::Nvfp4,
        QsaIndexerDType::Int8,
        p1_per_blk,
        p2_i8_per_blk,
    ));

    // 3c. Fail-closed on `r.bytes % p2_per_blk != 0` and zero-byte blob.
    let (m_unaligned, q4_unaligned) = make_test_v5_manifest(
        KvCacheDType::Fp8,
        "int8_soa132",
        &[(8 * p1_per_blk) as u64],
        &[(8 * p2_i8_per_blk + 132) as u64],
    );
    assert!(!validate_qwen4_v5_restore_manifest(
        &m_unaligned,
        &q4_unaligned,
        KvCacheDType::Fp8,
        QsaIndexerDType::Int8,
        p1_per_blk,
        p2_i8_per_blk,
    ));
    let (m_zero, q4_zero) = make_test_v5_manifest(
        KvCacheDType::Fp8,
        "int8_soa132",
        &[(8 * p1_per_blk) as u64],
        &[0],
    );
    assert!(!validate_qwen4_v5_restore_manifest(
        &m_zero,
        &q4_zero,
        KvCacheDType::Fp8,
        QsaIndexerDType::Int8,
        p1_per_blk,
        p2_i8_per_blk,
    ));

    // 3d. Fail-closed on `> 64` blocks per super-blob (`QWEN4_V5_BLOCKS_PER_BLOB + 1 = 65`).
    let (m_oversize_p2, q4_oversize_p2) = make_test_v5_manifest(
        KvCacheDType::Fp8,
        "int8_soa132",
        &[(64 * p1_per_blk) as u64, (1 * p1_per_blk) as u64],
        &[(65 * p2_i8_per_blk) as u64],
    );
    assert!(!validate_qwen4_v5_restore_manifest(
        &m_oversize_p2,
        &q4_oversize_p2,
        KvCacheDType::Fp8,
        QsaIndexerDType::Int8,
        p1_per_blk,
        p2_i8_per_blk,
    ));
    let (m_oversize_p1, q4_oversize_p1) = make_test_v5_manifest(
        KvCacheDType::Fp8,
        "int8_soa132",
        &[(65 * p1_per_blk) as u64],
        &[(64 * p2_i8_per_blk) as u64, (1 * p2_i8_per_blk) as u64],
    );
    assert!(!validate_qwen4_v5_restore_manifest(
        &m_oversize_p1,
        &q4_oversize_p1,
        KvCacheDType::Fp8,
        QsaIndexerDType::Int8,
        p1_per_blk,
        p2_i8_per_blk,
    ));

    // 3e. Fail-closed on `sum_p2_blocks != sum_p1_blocks` (both fewer and more Pool-2 blocks).
    let (m_fewer, q4_fewer) = make_test_v5_manifest(
        KvCacheDType::Fp8,
        "int8_soa132",
        &[(16 * p1_per_blk) as u64],
        &[(15 * p2_i8_per_blk) as u64],
    );
    assert!(!validate_qwen4_v5_restore_manifest(
        &m_fewer,
        &q4_fewer,
        KvCacheDType::Fp8,
        QsaIndexerDType::Int8,
        p1_per_blk,
        p2_i8_per_blk,
    ));
    let (m_more, q4_more) = make_test_v5_manifest(
        KvCacheDType::Fp8,
        "int8_soa132",
        &[(16 * p1_per_blk) as u64],
        &[(17 * p2_i8_per_blk) as u64],
    );
    assert!(!validate_qwen4_v5_restore_manifest(
        &m_more,
        &q4_more,
        KvCacheDType::Fp8,
        QsaIndexerDType::Int8,
        p1_per_blk,
        p2_i8_per_blk,
    ));

    // 4. Rank-scoped key parity: rank 0 passthrough; ranks 1..3 FP16 matches legacy bit-for-bit;
    //    INT8 appends `:idx=Int8` yielding completely disjoint keys.
    let (r0_id_f, r0_k_f) = qwen4_v5_rank_scoped_keys_with_indexer(
        "base_id",
        "base_ckpt",
        0,
        4,
        2,
        KvCacheDType::Fp8,
        QsaIndexerDType::Fp16,
    );
    let (r0_id_i, r0_k_i) = qwen4_v5_rank_scoped_keys_with_indexer(
        "base_id",
        "base_ckpt",
        0,
        4,
        2,
        KvCacheDType::Fp8,
        QsaIndexerDType::Int8,
    );
    assert_eq!((r0_id_f.as_str(), r0_k_f.as_str()), ("base_id", "base_ckpt"));
    assert_eq!((r0_id_i.as_str(), r0_k_i.as_str()), ("base_id", "base_ckpt"));

    for rank in 1..4usize {
        let legacy =
            qwen4_v5_rank_scoped_keys("base_id", "base_ckpt", rank, 4, 2, KvCacheDType::Fp8);
        let fp16_new = qwen4_v5_rank_scoped_keys_with_indexer(
            "base_id",
            "base_ckpt",
            rank,
            4,
            2,
            KvCacheDType::Fp8,
            QsaIndexerDType::Fp16,
        );
        let int8_new = qwen4_v5_rank_scoped_keys_with_indexer(
            "base_id",
            "base_ckpt",
            rank,
            4,
            2,
            KvCacheDType::Fp8,
            QsaIndexerDType::Int8,
        );
        assert_eq!(fp16_new, legacy, "FP16 rank-scoped V5 keys must remain legacy bit-exact");
        assert_ne!(int8_new.0, fp16_new.0, "INT8 rank identity must be disjoint from FP16");
        assert_ne!(int8_new.1, fp16_new.1, "INT8 rank ckpt key must be disjoint from FP16");
        let exp_int8_id = sha256_hex(
            format!("qwen4_full:v5:id:base_id:r{rank}:tp4:dcp2:kv=Fp8:idx=Int8").as_bytes(),
        );
        assert_eq!(int8_new.0, exp_int8_id);
    }
}

// =========================================================================
// 4. `.sm75pack` v2 `PackCacheKey` Zero-Invalidation Across Beta10 -> Beta11
// =========================================================================

#[test]
fn beta11_sm75pack_v2_pack_cache_key_zero_invalidation() {
    assert_eq!(SCHEMA_HASH, "c701-v022-beta11-int8v2-ssot-20261231");

    let shards = vec![
        ShardFingerprint {
            name: "model-00001-of-00002.safetensors".to_string(),
            size: 16_384,
            mtime_secs: 1_735_000_001,
        },
        ShardFingerprint {
            name: "model-00002-of-00002.safetensors".to_string(),
            size: 32_768,
            mtime_secs: 1_735_000_002,
        },
    ];

    let spec_to_key = |spec: &ModelPackSpec| PackCacheKey {
        model_arch: spec.model_arch.clone(),
        tp: spec.topology.tp,
        ep: spec.topology.ep,
        dcp: spec.topology.dcp,
        format_version: SM75PACK_FORMAT_VERSION,
        humming_abi_version: spec.humming_abi_version,
        dense_quant: spec.dense_quant.clone(),
        lm_head_quant: spec.lm_head_quant.clone(),
        int8_sqnr_min_db: spec.int8_sqnr_min_db,
        has_humming_int8: spec.has_humming_int8,
        decode_w8a8: spec.decode_w8a8,
        config_json_raw: br#"{"model_type":"qwen4_exp"}"#.to_vec(),
        source_shards: shards.clone(),
        draft_model: None,
    };

    for &(arch, quant) in &[
        (ModelArch::Qwen4Moe35BA3B, QuantScheme::Fp8),
        (ModelArch::Qwen4Moe35BA3B, QuantScheme::Nvfp4Mixed),
        (ModelArch::Qwen38Dense27B, QuantScheme::Fp8),
    ] {
        // Beta10 Int8Speed baseline (only dense_quant + lm_head_quant set, new runtime fields default FP16/Fp32).
        let mut cfg_b10_i8 = Sm75Config::default();
        cfg_b10_i8.arch = arch;
        cfg_b10_i8.quant = quant;
        cfg_b10_i8.topology = ParallelTopology {
            tp: 4,
            ep: 4,
            dcp: 2,
            dp: 1,
        };
        cfg_b10_i8.precision_mode = PrecisionMode::Int8Speed;
        cfg_b10_i8.dense_quant = DenseQuantMode::Int8Group128;
        cfg_b10_i8.lm_head_quant = LmHeadQuantMode::W8A16;
        cfg_b10_i8.prefill_ar_dtype = PrefillArDType::Fp16;
        cfg_b10_i8.qsa_indexer_dtype = QsaIndexerDType::Fp16;
        cfg_b10_i8.moe_prefill_accum = MoePrefillAccumMode::Fp32;
        cfg_b10_i8.prefill_ar_oneway_d2h = false;

        // Beta11 Full Int8Speed (all new runtime INT8 levers turned ON).
        let mut cfg_b11_i8 = cfg_b10_i8.clone();
        cfg_b11_i8.prefill_ar_dtype = PrefillArDType::Int8;
        cfg_b11_i8.qsa_indexer_dtype = QsaIndexerDType::Int8;
        cfg_b11_i8.moe_prefill_accum = MoePrefillAccumMode::Fp16Prescaled;
        cfg_b11_i8.prefill_ar_oneway_d2h = true;

        // Even changing precision_mode tag with identical (dense_quant, lm_head_quant) must not alter pack key.
        let mut cfg_custom_same_weights = cfg_b11_i8.clone();
        cfg_custom_same_weights.precision_mode = PrecisionMode::Custom;

        let k_b10 = spec_to_key(&ModelPackSpec::from_config(&cfg_b10_i8, 2, true, false));
        let k_b11 = spec_to_key(&ModelPackSpec::from_config(&cfg_b11_i8, 2, true, false));
        let k_cus = spec_to_key(&ModelPackSpec::from_config(
            &cfg_custom_same_weights,
            2,
            true,
            false,
        ));

        assert_eq!(k_b10.digest_sha256(), k_b11.digest_sha256());
        assert_eq!(k_b10.short_hex(), k_b11.short_hex());
        assert_eq!(k_b10.pack_filename(0), k_b11.pack_filename(0));
        assert_eq!(k_b10.pack_filename(3), k_b11.pack_filename(3));
        assert_eq!(k_b10.digest_sha256(), k_cus.digest_sha256());

        // FP16 Quality pack must remain strictly disjoint from INT8 Speed pack and invariant to beta11 runtime fields.
        let mut cfg_fp16_a = cfg_b10_i8.clone();
        cfg_fp16_a.precision_mode = PrecisionMode::Fp16Quality;
        cfg_fp16_a.dense_quant = DenseQuantMode::Fp16;
        cfg_fp16_a.lm_head_quant = LmHeadQuantMode::Fp16;

        let mut cfg_fp16_b = cfg_fp16_a.clone();
        cfg_fp16_b.prefill_ar_dtype = PrefillArDType::Int8;
        cfg_fp16_b.qsa_indexer_dtype = QsaIndexerDType::Int8;
        cfg_fp16_b.moe_prefill_accum = MoePrefillAccumMode::Fp16Prescaled;

        let k_fp16_a = spec_to_key(&ModelPackSpec::from_config(&cfg_fp16_a, 2, true, false));
        let k_fp16_b = spec_to_key(&ModelPackSpec::from_config(&cfg_fp16_b, 2, true, false));
        assert_eq!(k_fp16_a.digest_sha256(), k_fp16_b.digest_sha256());
        assert_eq!(k_fp16_a.pack_filename(0), k_fp16_b.pack_filename(0));
        assert_ne!(k_fp16_a.digest_sha256(), k_b11.digest_sha256());
    }
}

// =========================================================================
// 5. Pillar C-2 / C-3, Arch-Aware PrecisionMode SSOT & Rollback Invariants
// =========================================================================

#[test]
fn beta11_pillar_c2_c3_arch_ssot_and_rollback_invariants() {
    // 1. Pillar C-2 (`resolve_moe_prefill_accum`): `Fp16Prescaled` strictly Qwen4-FP8 Int8Speed only!
    let fp8_auto = resolve_moe_prefill_accum(
        ModelArch::Qwen4Moe35BA3B,
        QuantScheme::Fp8,
        PrecisionMode::Int8Speed,
        MoePrefillAccumMode::Auto,
    );
    assert_eq!(fp8_auto, MoePrefillAccumMode::Fp16Prescaled);
    assert_eq!(fp8_auto.to_aot_abi_mode(), SM75_MOE_PREFILL_ACCUM_FP16_PRESCALED);

    // Qwen4-NVFP4 Int8Speed Auto MUST stay Fp32 (`moe_nvfp4_fp32_2cta` preserved!).
    let nvfp4_auto = resolve_moe_prefill_accum(
        ModelArch::Qwen4Moe35BA3B,
        QuantScheme::Nvfp4Mixed,
        PrecisionMode::Int8Speed,
        MoePrefillAccumMode::Auto,
    );
    assert_eq!(nvfp4_auto, MoePrefillAccumMode::Fp32);
    assert_eq!(nvfp4_auto.to_aot_abi_mode(), SM75_MOE_PREFILL_ACCUM_FP32_EXACT);

    // Qwen4-FP8 Fp16Quality MUST stay Fp32 even if Auto.
    assert_eq!(
        resolve_moe_prefill_accum(
            ModelArch::Qwen4Moe35BA3B,
            QuantScheme::Fp8,
            PrecisionMode::Fp16Quality,
            MoePrefillAccumMode::Auto,
        ),
        MoePrefillAccumMode::Fp32
    );
    // Qwen3.8 and Muse MUST stay Fp32 even if Fp16Prescaled requested.
    assert_eq!(
        resolve_moe_prefill_accum(
            ModelArch::Qwen38Dense27B,
            QuantScheme::Fp8,
            PrecisionMode::Int8Speed,
            MoePrefillAccumMode::Fp16Prescaled,
        ),
        MoePrefillAccumMode::Fp32
    );
    assert_eq!(
        resolve_moe_prefill_accum(
            ModelArch::MuseGlimmer15_30B,
            QuantScheme::Nvfp4Mixed,
            PrecisionMode::Int8Speed,
            MoePrefillAccumMode::Fp16Prescaled,
        ),
        MoePrefillAccumMode::Fp32
    );

    // 2. Arch-aware bijection: Qwen4-FP8, Qwen4-NVFP4, Qwen3.8 Int8Speed round-trip without
    //    misclassifying Qwen3.8 as Custom, and Muse hard-locks to Fp16Quality.
    for &(arch, quant, exp_qsa, exp_moe) in &[
        (
            ModelArch::Qwen4Moe35BA3B,
            QuantScheme::Fp8,
            QsaIndexerDType::Int8,
            MoePrefillAccumMode::Fp16Prescaled,
        ),
        (
            ModelArch::Qwen4Moe35BA3B,
            QuantScheme::Nvfp4Mixed,
            QsaIndexerDType::Int8,
            MoePrefillAccumMode::Fp32,
        ),
        (
            ModelArch::Qwen38Dense27B,
            QuantScheme::Fp8,
            QsaIndexerDType::Fp16,
            MoePrefillAccumMode::Fp32,
        ),
    ] {
        let b = expand_precision_mode_for_arch(
            arch,
            quant,
            PrecisionMode::Int8Speed,
            DenseQuantMode::Fp16,
            LmHeadQuantMode::Fp16,
            PrefillArDType::Fp16,
            QsaIndexerDType::Fp16,
            MoePrefillAccumMode::Auto,
        );
        assert_eq!(b.dense_quant, DenseQuantMode::Int8Group128);
        assert_eq!(b.lm_head_quant, LmHeadQuantMode::W8A16);
        assert_eq!(b.prefill_ar_dtype, PrefillArDType::Int8);
        assert_eq!(b.qsa_indexer_dtype, exp_qsa);
        assert_eq!(b.moe_prefill_accum, exp_moe);

        let inferred = infer_precision_mode_for_arch(
            arch,
            quant,
            b.dense_quant,
            b.lm_head_quant,
            b.prefill_ar_dtype,
            b.qsa_indexer_dtype,
            b.moe_prefill_accum,
        );
        assert_eq!(inferred, PrecisionMode::Int8Speed);
    }

    let muse_b = expand_precision_mode_for_arch(
        ModelArch::MuseGlimmer15_30B,
        QuantScheme::Nvfp4Mixed,
        PrecisionMode::Int8Speed,
        DenseQuantMode::Int8Group128,
        LmHeadQuantMode::W8A16,
        PrefillArDType::Int8,
        QsaIndexerDType::Int8,
        MoePrefillAccumMode::Fp16Prescaled,
    );
    assert_eq!(muse_b.dense_quant, DenseQuantMode::Fp16);
    assert_eq!(muse_b.lm_head_quant, LmHeadQuantMode::Fp16);
    assert_eq!(muse_b.prefill_ar_dtype, PrefillArDType::Fp16);
    assert_eq!(muse_b.qsa_indexer_dtype, QsaIndexerDType::Fp16);
    assert_eq!(muse_b.moe_prefill_accum, MoePrefillAccumMode::Fp32);

    // 3. Pillar C-3 (`dense_int8_fused_prefill_shape_valid`): all 6 Qwen3.8 TP4 dense shapes.
    for &(n, k) in &[
        (4096usize, 5120usize), // GDN in_proj_qkvz
        (5120, 1536),           // GDN out_proj
        (3584, 5120),           // FullAttn qkv_proj (gated)
        (5120, 1536),           // FullAttn o_proj
        (8704, 5120),           // MLP gate_up_proj
        (5120, 4352),           // MLP down_proj
    ] {
        assert!(dense_int8_fused_prefill_shape_valid(
            64,
            n,
            k,
            true,
            SM75_MOE_PREFILL_ACCUM_FP16_PRESCALED,
        ));
        assert!(dense_int8_fused_prefill_shape_valid(
            512,
            n,
            k,
            true,
            SM75_MOE_PREFILL_ACCUM_FP32_EXACT,
        ));
        assert!(!dense_int8_fused_prefill_shape_valid(
            16,
            n,
            k,
            true,
            SM75_MOE_PREFILL_ACCUM_FP16_PRESCALED,
        ));
    }
    assert!(!dense_int8_fused_prefill_shape_valid(64, 5120, 5120, true, 2));
    assert!(!dense_int8_fused_prefill_shape_valid(64, 96, 5120, true, 1));
    assert!(dense_int8_fused_prefill_shape_valid(64, 96, 5120, false, 1));

    // 4. `PrefillFastPathFlags` bits 7..10 round-trip & `DebugOverrides` rollback isolation.
    let fp = PrefillFastPathFlags {
        hc_int8_imma: true,
        prefill_ar_i8: true,
        qsa_indexer_i8: true,
        moe_fp16_prescaled: true,
        ..PrefillFastPathFlags::default()
    };
    assert_eq!(PrefillFastPathFlags::from_bitmask(fp.to_bitmask()), fp);
    assert_eq!(fp.to_bitmask() >> 7, 0b1111);

    let hw4 = HardwareTopologyProfile::reference_4xt10();
    let mut tune_i8 = RtTuningConfig::default();
    tune_i8.precision_mode = PrecisionMode::Int8Speed;
    let rollback_dbg = DebugOverrides::from_entries(vec![
        DebugEnvOverride {
            env_var: "SM75_PREFILL_AR_FORCE_FP16".to_string(),
            value: "1".to_string(),
            category: "collectives_ab".to_string(),
            description_zh: String::new(),
        },
        DebugEnvOverride {
            env_var: "SM75_QSA_INDEXER_FORCE_FP16".to_string(),
            value: "1".to_string(),
            category: "kernel_ab".to_string(),
            description_zh: String::new(),
        },
    ]);
    let eff_rb = EffectiveRuntimeConfig::resolve_with_typed_debug_overrides(
        &tune_i8,
        &hw4,
        ModelArch::Qwen4Moe35BA3B,
        QuantScheme::Fp8,
        rollback_dbg,
    );
    assert_eq!(eff_rb.prefill_ar_dtype, PrefillArDType::Fp16);
    assert_eq!(eff_rb.qsa_indexer_dtype, QsaIndexerDType::Fp16);
    assert_eq!(eff_rb.moe_prefill_accum, MoePrefillAccumMode::Fp16Prescaled);

    // Default Fp16Quality must keep all INT8 levers strictly OFF.
    let eff_default = EffectiveRuntimeConfig::resolve_with_typed_debug_overrides(
        &RtTuningConfig::default(),
        &hw4,
        ModelArch::Qwen4Moe35BA3B,
        QuantScheme::Fp8,
        DebugOverrides::default(),
    );
    assert_eq!(eff_default.precision_mode, PrecisionMode::Fp16Quality);
    assert_eq!(eff_default.dense_quant, DenseQuantMode::Fp16);
    assert_eq!(eff_default.lm_head_quant, LmHeadQuantMode::Fp16);
    assert_eq!(eff_default.prefill_ar_dtype, PrefillArDType::Fp16);
    assert_eq!(eff_default.qsa_indexer_dtype, QsaIndexerDType::Fp16);
    assert_eq!(eff_default.moe_prefill_accum, MoePrefillAccumMode::Fp32);
}
