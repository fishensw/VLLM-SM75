//! Fast, zero-GPU Beta9 parity & architectural invariant integration test suite (`sm75-models`).
//!
//! Covers all 7 VLLM-SM75-RT v0.2.2-beta9 optimizations & contracts:
//! 1. #1 HC FP16+FP32 fused reference parity (combine + RMSNorm FP16 rounding + w_down FP32 accum
//!    + `silu(v/4)` + w_up FP32 accum + `sigmoid(fp16(g)) * xn`) and in-place `prev_inj == out_inj`
//!    WAR safety, plus `HcInt8ActScratch` deref contract.
//! 2. #2 QSA Reverse-32K overflow-free FP32 midpoint early-exit exact Top-512 parity vs brute-force
//!    full scan across normal, all-zeros (`tau_0 == 0.0`), heavy ties, `> f32::MAX / 2` scores, and
//!    forced Stage-2 candidate overflow (`> 2048`) triggering 11-bit MSB histogram recompute, plus
//!    `qsa_indexer_rev32k_workspace_bytes` O(1) context scaling.
//! 3. #3 Zero-comm causal-area-balanced TP row bounds (`tp in {1, 2, 4, 8}`), exact row coverage,
//!    visible-block invariance, and `seq_vis_blocks <= 512` skip predicate.
//! 4. #4 MoE router `N=264` zero-padded 16B alignment (`264 % 8 == 0`) preserving cols `0..257`
//!    and algebraic `sigmoid(g)` pre-mul parity (including extreme negative gate `g = -12.0`).
//! 5. #6 `common::gemm::Fp8HalfRing` slot sizing, 256B alignment, public graph/reset APIs, and
//!    LRU / eviction / CUDA-Graph fixed-`slot[0]` tag-invalidation state-machine parity.
//! 6. #7 SP4 9-row halo PLE stitching bit-exact parity (`T_local < 9`, multi-sequence interior
//!    boundaries, padding-row exclusion with `t_pad > total_tokens`, and 3-MB Rank `tp-1` MB `m` ->
//!    Rank `0` MB `m+1` handoff) vs unsharded dilated conv1d (`d=3, k=4, state_len=9`).
//! 7. #8 Non-Qwen4 isolation (`Qwen38Dense27B`, `MuseGlimmer15_30B`), `PrefillStageProfiler` rank-0
//!    vs follower no-op, `publish_prefill_stage_snapshot` -> `EngineMetrics` preserving
//!    `PROMETHEUS_METRIC_GROUP_COUNT == 54`, and `Sm75Config` / `EffectiveRuntimeConfig` /
//!    `DebugOverrides` fingerprint impact.

use sm75_aot_sys::{
    qsa_indexer_rev32k_workspace_bytes, SM75_QSA_REV32K_CAND_MAX, SM75_QSA_REV32K_TOPK,
    SM75_QSA_REV32K_W_INIT,
};
use sm75_core::metrics::{
    drain_published_prefill_stage_snapshots, publish_prefill_stage_snapshot, EngineMetrics,
    PrefillFastPathFlags, PrefillStageKind, PrefillStageSnapshot, PREFILL_STAGE_COUNT,
    PROMETHEUS_METRIC_GROUPS_V3, PROMETHEUS_METRIC_GROUP_COUNT,
    PROMETHEUS_PREFILL_STAGE_METRIC_GROUPS, PROMETHEUS_PREFILL_STAGE_METRIC_GROUP_COUNT,
};
use sm75_core::tuning::{
    AutoBool, CliEmitMode, DebugOverrides, EffectiveRuntimeConfig, HardwareTopologyProfile,
    RtTuningConfig, SCHEMA_HASH,
};
use sm75_core::{ModelArch, ModelForward, ParallelTopology, QuantScheme, Sm75Config};
use sm75_cuda::{CudaRuntime, DEFAULT_MOCK_T10_MEM_BYTES};
use sm75_models::common::gemm::{
    fp8_half_ring_slot_count, Fp8DenseKey, Fp8HalfRing, HcInt8ActScratch, Int8ActScratch,
};
use sm75_models::common::profiler::{PrefillProfilerMode, PrefillStageProfiler};
use sm75_models::context::ModelExecutionContext;
use sm75_models::models::muse::MuseGlimmerModel;
use sm75_models::models::qwen38::Qwen35Model;
use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex};

// =========================================================================
// Deterministic PRNG & exact IEEE-754 binary16 round-to-nearest-even helpers
// =========================================================================

struct Xorshift64(u64);

impl Xorshift64 {
    fn new(seed: u64) -> Self {
        Self(if seed == 0 { 0x9e37_79b9_7f4a_7c15 } else { seed })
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

/// Exact IEEE-754 binary16 round-to-nearest-even conversion from `f32`.
fn f32_to_f16_bits(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x007f_ffff;

    if exp == 0xff {
        if mant != 0 {
            return sign | 0x7e00; // canonical quiet NaN
        }
        return sign | 0x7c00; // infinity
    }
    let exp16 = exp - 127 + 15;
    if exp16 >= 31 {
        return sign | 0x7c00; // overflow -> inf
    }
    if exp16 <= 0 {
        if exp16 < -10 {
            return sign; // underflow -> signed zero
        }
        let m = mant | 0x0080_0000;
        let shift = (14 - exp16) as u32;
        let mut h = (m >> shift) as u16;
        let rem_mask = (1u32 << shift) - 1;
        let rem = m & rem_mask;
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
        let f_exp = ((e + 127) as u32) << 23;
        return f32::from_bits(sign | f_exp | (m << 13));
    }
    if exp == 31 {
        let f_mant = if mant != 0 { 0x0040_0000 } else { 0 };
        return f32::from_bits(sign | 0x7f80_0000 | f_mant);
    }
    let f_exp = ((exp - 15 + 127) as u32) << 23;
    f32::from_bits(sign | f_exp | (mant << 13))
}

#[inline]
fn f16_round(v: f32) -> f32 {
    f16_bits_to_f32(f32_to_f16_bits(v))
}

#[inline]
fn sigmoid_f32(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
fn silu_f32(x: f32) -> f32 {
    x * sigmoid_f32(x)
}

// =========================================================================
// #1 HC FP16+FP32 Reference Parity & In-Place `prev_inj == out_inj` WAR Safety
// =========================================================================

#[test]
fn beta9_opt1_hc_fp16_fp32_reference_parity_and_inplace_war_safety() {
    const HC: usize = 4;
    const H: usize = 64;
    const HC_H: usize = HC * H;
    const RANK: usize = 16;
    const TOKENS: usize = 5;
    const EPS: f32 = 1e-6;

    let mut rng = Xorshift64::new(0xB901_2026);
    let hc_init: Vec<u16> = (0..TOKENS * HC_H)
        .map(|_| f32_to_f16_bits(rng.next_f32(-0.8, 0.8)))
        .collect();
    let block_out: Vec<u16> = (0..TOKENS * H)
        .map(|_| f32_to_f16_bits(rng.next_f32(-0.5, 0.5)))
        .collect();
    let prev_inj_init: Vec<u16> = (0..TOKENS * HC)
        .map(|_| f32_to_f16_bits(rng.next_f32(-4.0, 4.0)))
        .collect();
    let norm_w: Vec<u16> = (0..HC_H)
        .map(|_| f32_to_f16_bits(rng.next_f32(-0.2, 0.2)))
        .collect();
    let w_inj: Vec<u16> = (0..HC * HC_H)
        .map(|_| f32_to_f16_bits(rng.next_f32(-0.1, 0.1)))
        .collect();
    let w_down: Vec<u16> = (0..RANK * HC_H)
        .map(|_| f32_to_f16_bits(rng.next_f32(-0.1, 0.1)))
        .collect();
    let w_up: Vec<u16> = (0..HC_H * RANK)
        .map(|_| f32_to_f16_bits(rng.next_f32(-0.15, 0.15)))
        .collect();

    // Fused 3-stage reference matching `hc_prefill_fp16_sm75.cu`:
    //   Stage 1: single-pass combine + RMSNorm -> rrms + w_inj (snapshots s_prev_inj before write)
    //   Stage 2a: Split-K=4 FP32 accum over the 4 streams reconstructing xn = f16(h * rrms * (1+w))
    //   Stage 2b: silu(f16(down) * 0.25) -> w_up FP32 accum -> f16(g) -> 0.25 * sum sigmoid(g) * xn
    let run_fused = |inplace_inj: bool| -> (Vec<u16>, Vec<u16>, Vec<u16>) {
        let mut hc_streams = hc_init.clone();
        let mut inj_buf = prev_inj_init.clone();
        let mut out_inj_sep = vec![0u16; TOKENS * HC];
        let mut rrms_buf = vec![0.0f32; TOKENS * HC];
        let mut block_in = vec![0u16; TOKENS * H];

        for t in 0..TOKENS {
            // Stage 1: snapshot prev_inj BEFORE mutating out_inj (WAR safety when aliased)
            let mut s_prev_inj = [0.0f32; HC];
            for s in 0..HC {
                let logit = f16_bits_to_f32(inj_buf[t * HC + s]);
                s_prev_inj[s] = 2.0 * sigmoid_f32(logit * 0.25);
            }
            let mut inj_acc = [0.0f32; HC];
            for s in 0..HC {
                let pinj = s_prev_inj[s];
                let mut sq = 0.0f32;
                let mut updated = [0.0f32; H];
                for h in 0..H {
                    let prev_h = f16_bits_to_f32(hc_streams[(t * HC + s) * H + h]);
                    let bo = f16_bits_to_f32(block_out[t * H + h]);
                    let comb_bits = f32_to_f16_bits(pinj.mul_add(bo, prev_h));
                    hc_streams[(t * HC + s) * H + h] = comb_bits;
                    let comb = f16_bits_to_f32(comb_bits);
                    updated[h] = comb;
                    sq = comb.mul_add(comb, sq);
                }
                let rrms = 1.0 / (sq / (H as f32) + EPS).sqrt();
                rrms_buf[t * HC + s] = rrms;
                for h in 0..H {
                    let nw = f16_bits_to_f32(norm_w[s * H + h]);
                    let xn = f16_round(updated[h] * rrms * (1.0 + nw));
                    for j in 0..HC {
                        let wi = f16_bits_to_f32(w_inj[j * HC_H + s * H + h]);
                        inj_acc[j] = xn.mul_add(wi, inj_acc[j]);
                    }
                }
            }
            for j in 0..HC {
                let bits = f32_to_f16_bits(inj_acc[j]);
                if inplace_inj {
                    inj_buf[t * HC + j] = bits;
                } else {
                    out_inj_sep[t * HC + j] = bits;
                }
            }

            // Stage 2a: Split-K=4 FP32 partial reduction reconstructing xn on the fly (zero d_xn)
            let mut partials = [[0.0f32; RANK]; HC];
            for s in 0..HC {
                let rrms = rrms_buf[t * HC + s];
                for k in 0..RANK {
                    let mut acc = 0.0f32;
                    for h in 0..H {
                        let hv = f16_bits_to_f32(hc_streams[(t * HC + s) * H + h]);
                        let nw = f16_bits_to_f32(norm_w[s * H + h]);
                        let xn = f16_round(hv * rrms * (1.0 + nw));
                        let wd = f16_bits_to_f32(w_down[k * HC_H + s * H + h]);
                        acc = xn.mul_add(wd, acc);
                    }
                    partials[s][k] = acc;
                }
            }
            let mut down_f16 = [0u16; RANK];
            for k in 0..RANK {
                let total = partials[0][k] + partials[1][k] + partials[2][k] + partials[3][k];
                down_f16[k] = f32_to_f16_bits(total);
            }

            // Stage 2b: silu(f16(down) * 0.25) -> w_up FP32 accum -> sigmoid(f16(g)) * xn
            let mut act = [0.0f32; RANK];
            for k in 0..RANK {
                let d_val = f16_bits_to_f32(down_f16[k]);
                act[k] = f16_round(silu_f32(d_val * 0.25));
            }
            let mut mix = [0.0f32; H];
            for s in 0..HC {
                let rrms = rrms_buf[t * HC + s];
                for h in 0..H {
                    let mut g_acc = 0.0f32;
                    for k in 0..RANK {
                        let wu = f16_bits_to_f32(w_up[(s * H + h) * RANK + k]);
                        g_acc = act[k].mul_add(wu, g_acc);
                    }
                    let g_f16 = f16_round(g_acc);
                    let hv = f16_bits_to_f32(hc_streams[(t * HC + s) * H + h]);
                    let nw = f16_bits_to_f32(norm_w[s * H + h]);
                    let xn = f16_round(hv * rrms * (1.0 + nw));
                    mix[h] = sigmoid_f32(g_f16).mul_add(xn, mix[h]);
                }
            }
            for h in 0..H {
                block_in[t * H + h] = f32_to_f16_bits(mix[h] * 0.25);
            }
        }
        let out_inj = if inplace_inj { inj_buf } else { out_inj_sep };
        (hc_streams, out_inj, block_in)
    };

    // Naive 5-stage FP32 reference (materializes full xn, down, silu, gate, mix)
    let mut naive_hc = hc_init.clone();
    let mut naive_inj = vec![0u16; TOKENS * HC];
    let mut naive_block_in = vec![0u16; TOKENS * H];
    for t in 0..TOKENS {
        // 1. Combine
        let mut h_f32 = vec![0.0f32; HC_H];
        for s in 0..HC {
            let pinj = 2.0 * sigmoid_f32(f16_bits_to_f32(prev_inj_init[t * HC + s]) * 0.25);
            for h in 0..H {
                let v = f16_bits_to_f32(naive_hc[(t * HC + s) * H + h])
                    + pinj * f16_bits_to_f32(block_out[t * H + h]);
                naive_hc[(t * HC + s) * H + h] = f32_to_f16_bits(v);
                h_f32[s * H + h] = f16_bits_to_f32(naive_hc[(t * HC + s) * H + h]);
            }
        }
        // 2. RMSNorm (materialized xn)
        let mut xn = vec![0.0f32; HC_H];
        for s in 0..HC {
            let sq: f32 = h_f32[s * H..(s + 1) * H].iter().map(|v| v * v).sum();
            let rrms = 1.0 / (sq / (H as f32) + EPS).sqrt();
            for h in 0..H {
                let idx = s * H + h;
                xn[idx] = f16_round(h_f32[idx] * rrms * (1.0 + f16_bits_to_f32(norm_w[idx])));
            }
        }
        // 3. w_inj & w_down
        for j in 0..HC {
            let sum: f32 = (0..HC_H)
                .map(|i| xn[i] * f16_bits_to_f32(w_inj[j * HC_H + i]))
                .sum();
            naive_inj[t * HC + j] = f32_to_f16_bits(sum);
        }
        let mut down = vec![0.0f32; RANK];
        for k in 0..RANK {
            let sum: f32 = (0..HC_H)
                .map(|i| xn[i] * f16_bits_to_f32(w_down[k * HC_H + i]))
                .sum();
            down[k] = f16_round(sum);
        }
        // 4. silu(v / 4) -> w_up
        let act: Vec<f32> = down.iter().map(|&v| f16_round(silu_f32(v * 0.25))).collect();
        let mut gate = vec![0.0f32; HC_H];
        for i in 0..HC_H {
            let sum: f32 = (0..RANK)
                .map(|k| act[k] * f16_bits_to_f32(w_up[i * RANK + k]))
                .sum();
            gate[i] = f16_round(sum);
        }
        // 5. sigmoid(fp16(g)) * xn -> 0.25 * sum across 4 streams
        for h in 0..H {
            let mut acc = 0.0f32;
            for s in 0..HC {
                let idx = s * H + h;
                acc += sigmoid_f32(gate[idx]) * xn[idx];
            }
            naive_block_in[t * H + h] = f32_to_f16_bits(acc * 0.25);
        }
    }

    let (sep_hc, sep_inj, sep_in) = run_fused(false);
    let (inp_hc, inp_inj, inp_in) = run_fused(true);

    // In-place `prev_inj == out_inj` MUST be bit-exact with separate buffers (WAR safety).
    assert_eq!(inp_hc, sep_hc, "in-place HC combine must match separate");
    assert_eq!(inp_inj, sep_inj, "in-place prev_inj==out_inj must be WAR-safe");
    assert_eq!(inp_in, sep_in, "in-place block_in must match separate");

    // Fused 3-stage MUST match naive 5-stage reference within < 1e-3 FP16 tolerance.
    for (label, got, exp) in [
        ("hc_streams", &sep_hc, &naive_hc),
        ("out_inj", &sep_inj, &naive_inj),
        ("block_in", &sep_in, &naive_block_in),
    ] {
        let mut max_diff = 0.0f32;
        for (&g, &e) in got.iter().zip(exp.iter()) {
            let d = (f16_bits_to_f32(g) - f16_bits_to_f32(e)).abs();
            if d > max_diff {
                max_diff = d;
            }
        }
        assert!(
            max_diff < 1e-3,
            "HC {label} max abs diff {max_diff} exceeded 1e-3 FP16 tolerance"
        );
    }

    // Exercise `HcInt8ActScratch` public allocation & `Deref<Target = Int8ActScratch>`.
    let rt = CudaRuntime::new_mock(1, DEFAULT_MOCK_T10_MEM_BYTES);
    let scratch = HcInt8ActScratch::allocate(&rt, false, 0, 16 * 4 * 256 * 4).unwrap();
    let base: &Int8ActScratch = &scratch;
    assert_eq!(base.cap_elems, 0);
    assert_eq!(scratch.hc_down_partial.len(), 65_536);
    assert_eq!(scratch.vram_bytes(), base.vram_bytes() + 65_536);
}

// =========================================================================
// #2 Reverse-32K Overflow-Free FP32 Midpoint Early-Exit Exact Top-512 Parity
// =========================================================================

const REV32K_W_INIT: usize = SM75_QSA_REV32K_W_INIT; // 8192
const REV32K_TOPK: usize = SM75_QSA_REV32K_TOPK; // 512
const REV32K_CAND_MAX: usize = SM75_QSA_REV32K_CAND_MAX; // 2048
const REV32K_SB_BLOCKS: usize = 65_536; // 256K tokens = 65,536 compressed blocks
const REV32K_HIST_BINS: usize = 2048;

#[inline]
fn sanitize_nonneg_score(v: f32) -> f32 {
    if v > 0.0 {
        v.min(f32::MAX)
    } else {
        0.0
    }
}

#[inline]
fn safe_fp32_midpoint(lo: f32, hi: f32, iter: usize) -> f32 {
    let lo_u = lo.to_bits();
    let hi_u = hi.to_bits();
    if iter < 24 {
        let mid = 0.5f32 * lo + 0.5f32 * hi;
        assert!(
            !mid.is_infinite(),
            "overflow-free midpoint produced inf for lo={lo:e}, hi={hi:e}"
        );
        if mid > lo && mid < hi {
            return mid;
        }
    }
    f32::from_bits(lo_u + ((hi_u - lo_u) >> 1))
}

fn find_fp32_midpoint_threshold(
    scores: &[f32],
    target_k: usize,
    init_lo: f32,
    init_hi: f32,
    max_iters: usize,
) -> (bool, f32, f32) {
    let mut lo = init_lo;
    let mut hi = init_hi;
    let mut exact_gt_only = false;
    let mut strict_cut = 0.0f32;
    let mut tau = lo;
    let mut resolved = lo == hi;

    for iter in 0..max_iters {
        if resolved {
            break;
        }
        let lo_u = lo.to_bits();
        let hi_u = hi.to_bits();
        if hi_u <= lo_u + 1 {
            break;
        }
        let mid = safe_fp32_midpoint(lo, hi, iter);
        let mut c_gt = 0usize;
        let mut c_eq = 0usize;
        let mut min_gt = hi;
        let mut max_lt = lo;
        for &sc in scores {
            if sc > mid {
                c_gt += 1;
                if sc < min_gt {
                    min_gt = sc;
                }
            } else if sc == mid {
                c_eq += 1;
            } else if sc > max_lt {
                max_lt = sc;
            }
        }
        if c_gt == target_k {
            exact_gt_only = true;
            strict_cut = mid;
            tau = min_gt;
            resolved = true;
        } else if c_gt < target_k && c_gt + c_eq >= target_k {
            tau = mid;
            resolved = true;
        } else if c_gt > target_k {
            lo = min_gt;
            if lo == hi {
                tau = hi;
                resolved = true;
            }
        } else {
            hi = max_lt;
            if lo == hi {
                tau = lo;
                resolved = true;
            }
        }
    }
    if !resolved {
        if hi.to_bits() > lo.to_bits() {
            let c_ge_hi = scores.iter().filter(|&&sc| sc >= hi).count();
            tau = if c_ge_hi >= target_k { hi } else { lo };
        } else {
            tau = lo;
        }
    }
    (exact_gt_only, strict_cut, tau)
}

fn select_exact_topk_pairs(pairs: &[(f32, i32)], k: usize) -> Vec<(f32, i32)> {
    if pairs.len() <= k {
        return pairs.to_vec();
    }
    let only_scores: Vec<f32> = pairs.iter().map(|p| p.0).collect();
    let init_lo = only_scores.iter().copied().fold(f32::MAX, f32::min);
    let init_hi = only_scores.iter().copied().fold(0.0f32, f32::max);
    let (exact_gt_only, strict_cut, tau) =
        find_fp32_midpoint_threshold(&only_scores, k, init_lo, init_hi, 64);

    let mut out = Vec::with_capacity(k);
    if exact_gt_only {
        for &p in pairs {
            if p.0 > strict_cut {
                out.push(p);
            }
        }
        assert_eq!(out.len(), k);
    } else {
        for &p in pairs {
            if p.0 > tau {
                out.push(p);
            }
        }
        for &p in pairs {
            if out.len() >= k {
                break;
            }
            if p.0 == tau {
                out.push(p);
            }
        }
        assert_eq!(out.len(), k);
    }
    out
}

/// Reference simulation of `sm75_qsa_indexer_rev32k_topk512_fp16`.
/// Returns `(ascending_block_ids, triggered_overflow, stage2_cand_count)`.
fn rev32k_reference_topk512(raw_scores: &[f32]) -> (Vec<i32>, bool, usize) {
    let n = raw_scores.len();
    if n <= REV32K_TOPK {
        return ((0..n as i32).collect(), false, 0);
    }
    let scores: Vec<f32> = raw_scores.iter().copied().map(sanitize_nonneg_score).collect();

    // Stage 1a/1b: latest W_init = 8192 blocks
    let init_start = n.saturating_sub(REV32K_W_INIT);
    let init_pairs: Vec<(f32, i32)> = (init_start..n)
        .map(|blk| (scores[blk], blk as i32))
        .collect();
    let kept = select_exact_topk_pairs(&init_pairs, REV32K_TOPK);
    let tau_0 = kept.iter().map(|p| p.0).fold(f32::MAX, f32::min);

    if init_start == 0 {
        let mut blks: Vec<i32> = kept.into_iter().map(|p| p.1).collect();
        blks.sort_unstable();
        return (blks, false, 0);
    }

    // Stage 2: 256K Superblock reverse scan using Zero-Tie Theorem (strict `score > tau_0`)
    let mut cand: Vec<(f32, i32)> = Vec::new();
    let mut overflow = false;
    let mut sb_end = init_start;
    while sb_end > 0 && !overflow {
        let sb_start = sb_end.saturating_sub(REV32K_SB_BLOCKS);
        for blk in (sb_start..sb_end).rev() {
            let sc = scores[blk];
            if sc > tau_0 {
                if cand.len() >= REV32K_CAND_MAX {
                    overflow = true;
                    break;
                }
                cand.push((sc, blk as i32));
            }
        }
        sb_end = sb_start;
    }
    let stage2_count = cand.len();

    let final_pairs = if !overflow {
        // Stage 3: merge kept[0..512] + cand[0..cnt)
        let mut merged = Vec::with_capacity(kept.len() + cand.len());
        merged.extend_from_slice(&kept);
        merged.extend_from_slice(&cand);
        select_exact_topk_pairs(&merged, REV32K_TOPK)
    } else {
        // OverflowRecompute: 2-pass streaming 11-bit FP32-MSB histogram (2048 bins)
        let mut hist = [0usize; REV32K_HIST_BINS];
        for &sc in &scores {
            let bin = (sc.to_bits() >> 20) as usize;
            debug_assert!(bin < REV32K_HIST_BINS);
            hist[bin] += 1;
        }
        let mut above = 0usize;
        let mut pivot_bin = 0usize;
        for bin in (0..REV32K_HIST_BINS).rev() {
            if above + hist[bin] >= REV32K_TOPK {
                pivot_bin = bin;
                break;
            }
            above += hist[bin];
        }
        let need = REV32K_TOPK - above;
        let pivot_scores: Vec<f32> = scores
            .iter()
            .copied()
            .filter(|&sc| (sc.to_bits() >> 20) as usize == pivot_bin)
            .collect();
        let bin_lo = f32::from_bits((pivot_bin as u32) << 20);
        let bin_hi = f32::from_bits(((pivot_bin as u32 + 1) << 20) - 1).min(f32::MAX);
        let (exact_gt_only, strict_cut, tau) =
            find_fp32_midpoint_threshold(&pivot_scores, need, bin_lo, bin_hi, 64);

        let mut out = Vec::with_capacity(REV32K_TOPK);
        let cut = if exact_gt_only { strict_cut } else { tau };
        for (blk, &sc) in scores.iter().enumerate() {
            if sc > cut {
                out.push((sc, blk as i32));
            }
        }
        if !exact_gt_only {
            for (blk, &sc) in scores.iter().enumerate() {
                if out.len() >= REV32K_TOPK {
                    break;
                }
                if sc == tau {
                    out.push((sc, blk as i32));
                }
            }
        }
        assert_eq!(out.len(), REV32K_TOPK);
        out
    };

    let mut blks: Vec<i32> = final_pairs.into_iter().map(|p| p.1).collect();
    blks.sort_unstable();
    (blks, overflow, stage2_count)
}

fn brute_force_topk512_score_bits(raw_scores: &[f32]) -> Vec<u32> {
    let mut vals: Vec<u32> = raw_scores
        .iter()
        .copied()
        .map(|v| sanitize_nonneg_score(v).to_bits())
        .collect();
    vals.sort_unstable_by(|a, b| b.cmp(a));
    vals.truncate(REV32K_TOPK);
    vals
}

fn assert_rev32k_exact_parity(label: &str, raw_scores: &[f32], expect_overflow: Option<bool>) -> usize {
    let (got_blks, overflow, cand_cnt) = rev32k_reference_topk512(raw_scores);
    let expected_len = raw_scores.len().min(REV32K_TOPK);
    assert_eq!(got_blks.len(), expected_len, "{label}: length mismatch");
    // Strictly ascending unique block IDs
    for w in got_blks.windows(2) {
        assert!(w[0] < w[1], "{label}: block IDs not strictly ascending: {w:?}");
    }
    for &b in &got_blks {
        assert!(b >= 0 && (b as usize) < raw_scores.len(), "{label}: out-of-range blk {b}");
    }
    // 100% EXACT Top-512 score multiset (bit-exact IEEE-754 f32 bits)
    let mut got_bits: Vec<u32> = got_blks
        .iter()
        .map(|&b| sanitize_nonneg_score(raw_scores[b as usize]).to_bits())
        .collect();
    got_bits.sort_unstable_by(|a, b| b.cmp(a));
    let exp_bits = brute_force_topk512_score_bits(raw_scores);
    assert_eq!(got_bits, exp_bits, "{label}: Top-512 score multiset mismatch");
    if let Some(exp_ovf) = expect_overflow {
        assert_eq!(overflow, exp_ovf, "{label}: unexpected overflow flag");
    }
    cand_cnt
}

#[test]
fn beta9_opt2_qsa_rev32k_overflow_free_midpoint_exact_top512_parity() {
    assert_eq!(REV32K_TOPK, 512);
    assert_eq!(REV32K_W_INIT, 8192);
    assert_eq!(REV32K_CAND_MAX, 2048);
    // O(1) workspace invariant in context length above W_init=8192 and 256B alignment.
    let ws_8k = qsa_indexer_rev32k_workspace_bytes(1024, 8193);
    assert_eq!(ws_8k, qsa_indexer_rev32k_workspace_bytes(1024, 65_536));
    assert_eq!(ws_8k, qsa_indexer_rev32k_workspace_bytes(1024, 262_144));
    assert_eq!(ws_8k % 256, 0);
    assert_eq!(qsa_indexer_rev32k_workspace_bytes(1024, 512), 0);

    // Case 0: Path 0 (vis <= 512)
    let small: Vec<f32> = (0..317).map(|i| i as f32 * 0.1).collect();
    let (small_out, small_ovf, small_cand) = rev32k_reference_topk512(&small);
    assert_eq!(small_out, (0..317i32).collect::<Vec<_>>());
    assert!(!small_ovf);
    assert_eq!(small_cand, 0);

    let mut rng = Xorshift64::new(0xB902_32_000);

    // Case 1: Normal FP16-quantized scores beyond W_init (n = 12,000)
    let normal: Vec<f32> = (0..12_000)
        .map(|_| f16_round(rng.next_f32(0.0, 25.0)))
        .collect();
    assert_rev32k_exact_parity("normal_12k", &normal, Some(false));

    // Case 2: All-zeros (`tau_0 == 0.0`, Zero-Tie Theorem must emit ZERO Stage-2 candidates!)
    let zeros = vec![0.0f32; 12_000];
    let z_cand = assert_rev32k_exact_parity("all_zeros_tau0", &zeros, Some(false));
    assert_eq!(z_cand, 0, "Zero-Tie Theorem must emit 0 candidates when tau_0 == 0.0");

    // Case 3: Heavy ties (only 4 distinct levels across 14,000 blocks + exact tau_0 == 0.0 sparse tail)
    let levels = [0.0f32, 1.5, 1.5, 3.0, 3.0, 3.0, 7.25];
    let heavy_ties: Vec<f32> = (0..14_000)
        .map(|_| levels[(rng.next_u64() as usize) % levels.len()])
        .collect();
    assert_rev32k_exact_parity("heavy_ties_14k", &heavy_ties, None);

    let mut sparse_zero_tau = vec![0.0f32; 12_000];
    for idx in (100..12_000).step_by(37) {
        sparse_zero_tau[idx] = f16_round(rng.next_f32(0.25, 12.0));
    }
    assert_rev32k_exact_parity("sparse_zero_tau_12k", &sparse_zero_tau, Some(false));

    // Case 4: Huge FP32 scores > f32::MAX / 2 verifying zero `+inf` overflow in midpoint!
    let huge: Vec<f32> = (0..10_000)
        .map(|_| {
            let frac = rng.next_f32(0.60, 0.99);
            f32::MAX * frac
        })
        .collect();
    assert_rev32k_exact_parity("huge_above_half_flt_max", &huge, Some(false));

    // Case 5: Forced candidate overflow (> 2048) spanning 256K superblock boundary (n = 70,000 > 65,536)
    let mut forced_ovf: Vec<f32> = (0..70_000)
        .map(|_| rng.next_f32(0.0, 1.0))
        .collect();
    // Place 4,000 strictly higher-scoring blocks in [0, 70_000 - 8_192) across both superblocks.
    for i in 0..4_000 {
        let blk = i * 15; // spreads across [0, 60_000)
        forced_ovf[blk] = 10.0 + rng.next_f32(0.0, 100.0);
    }
    let ovf_cand = assert_rev32k_exact_parity("forced_overflow_70k", &forced_ovf, Some(true));
    assert_eq!(ovf_cand, REV32K_CAND_MAX);
}

// =========================================================================
// #3 Zero-Comm Causal-Sharded W_q_idx Parity & Skip Predicate
// =========================================================================

/// Exact mirror of `models::qwen4::config::compute_causal_area_tp_row_bounds`.
fn compute_causal_area_tp_row_bounds_ref(
    score_rows: usize,
    prefix_len: usize,
    tp: usize,
) -> Vec<usize> {
    let tp_n = tp.max(1);
    let mut bounds = vec![0usize; tp_n + 1];
    bounds[tp_n] = score_rows;
    if score_rows == 0 || tp_n == 1 {
        return bounds;
    }
    let p_f = prefix_len as f64;
    let rows_f = score_rows as f64;
    let total_work = (p_f + rows_f) * (p_f + rows_f) - p_f * p_f;
    let mut prev = 0usize;
    for r in 0..(tp_n - 1) {
        let frac = ((r + 1) as f64) / (tp_n as f64);
        let raw_cut = (p_f * p_f + frac * total_work).sqrt() - p_f;
        let rounded = raw_cut.round().max(0.0) as usize;
        let aligned = ((rounded + 8) / 16) * 16;
        let clamped = aligned.clamp(prev, score_rows);
        bounds[r + 1] = clamped;
        prev = clamped;
    }
    bounds
}

#[test]
fn beta9_opt3_causal_area_tp_row_bounds_and_skip_predicate() {
    for tp in [1usize, 2, 4, 8] {
        for prefix_len in [0usize, 127, 4096, 65_536] {
            for score_rows in [0usize, 1, 16, 511, 2048, 5120, 12_288] {
                let bounds = compute_causal_area_tp_row_bounds_ref(score_rows, prefix_len, tp);
                assert_eq!(bounds.len(), tp + 1);
                assert_eq!(bounds[0], 0);
                assert_eq!(bounds[tp], score_rows);
                let mut covered = 0usize;
                for r in 0..tp {
                    assert!(
                        bounds[r] <= bounds[r + 1],
                        "non-monotonic bounds for tp={tp}, prefix={prefix_len}, rows={score_rows}: {bounds:?}"
                    );
                    let my_start = bounds[r];
                    let my_end = bounds[r + 1];
                    // Verify disjoint coverage + exact visible-block identity for every row.
                    for loc in 0..(my_end - my_start) {
                        let global_row = my_start + loc;
                        assert_eq!(
                            (prefix_len + my_start + loc + 1) / 4,
                            (prefix_len + global_row + 1) / 4,
                        );
                    }
                    covered += my_end - my_start;
                }
                assert_eq!(covered, score_rows);
            }
        }
    }

    // Check causal FLOP balance on TP=4, prefix=0, score_rows=12_288:
    // Naive equal split gives rank 3 ~43.75% of FLOPs; causal-area split stays near 25%.
    let rows = 12_288usize;
    let total_work = (rows as f64) * (rows as f64);
    let balanced = compute_causal_area_tp_row_bounds_ref(rows, 0, 4);
    for r in 0..4 {
        let lo = balanced[r] as f64;
        let hi = balanced[r + 1] as f64;
        let share = (hi * hi - lo * lo) / total_work;
        assert!(
            (share - 0.25).abs() < 0.01,
            "rank {r} causal FLOP share {share:.4} drifted from 0.25 (bounds={balanced:?})"
        );
    }

    // Verify `seq_vis_blocks <= 512` skip predicate (Path 0 zero-compute indexer bypass).
    let should_skip = |orig_seq_start_pos: usize, row_count: usize| -> bool {
        let seq_vis_blocks = (orig_seq_start_pos + row_count) / 4;
        seq_vis_blocks <= REV32K_TOPK
    };
    assert!(should_skip(0, 2048)); // 2048 / 4 == 512 -> skip
    assert!(should_skip(512, 1024)); // 1536 / 4 == 384 -> skip
    assert!(!should_skip(0, 2052)); // 2052 / 4 == 513 -> run indexer
    assert!(should_skip(2048, 1)); // 2049 / 4 == 512 -> skip boundary
    assert!(!should_skip(2048, 4)); // 2052 / 4 == 513 -> run indexer
}

// =========================================================================
// #4 MoE Router N=264 Zero-Padding & Algebraic `sigmoid(g)` Pre-Mul Parity
// =========================================================================

#[test]
fn beta9_opt4_moe_router_n264_padding_and_sigmoid_premul_parity() {
    const ROUTED_EXPERTS: usize = 256;
    const UNPAD_N: usize = ROUTED_EXPERTS + 1; // 256 routed + 1 shared expert gate = 257
    const PAD_N: usize = 264; // QWEN4_ROUTER_SG_PADDED_N
    const H: usize = 64; // reduced test width (multiple of 8)
    const INTER: usize = 32;
    const T: usize = 6;

    assert_eq!(PAD_N, 264);
    assert!(PAD_N >= UNPAD_N);
    assert_eq!((PAD_N * 2) % 16, 0, "N=264 FP16 row must be 16B HMMA aligned");
    assert_eq!(PAD_N % 8, 0);

    let mut rng = Xorshift64::new(0xB904_264);
    let x: Vec<u16> = (0..T * H)
        .map(|_| f32_to_f16_bits(rng.next_f32(-1.0, 1.0)))
        .collect();
    let w_router: Vec<u16> = (0..UNPAD_N * H)
        .map(|_| f32_to_f16_bits(rng.next_f32(-0.2, 0.2)))
        .collect();
    let mut w_router_pad = vec![0u16; PAD_N * H];
    for r in 0..UNPAD_N {
        w_router_pad[r * H..(r + 1) * H].copy_from_slice(&w_router[r * H..(r + 1) * H]);
    }
    // Rows 257..264 must be strictly zero-padded.
    assert!(w_router_pad[UNPAD_N * H..].iter().all(|&v| v == 0));

    let mut out_unpad = vec![0.0f32; T * UNPAD_N];
    let mut out_pad = vec![0.0f32; T * PAD_N];
    for t in 0..T {
        for n in 0..UNPAD_N {
            let mut acc = 0.0f32;
            for k in 0..H {
                acc += f16_bits_to_f32(x[t * H + k]) * f16_bits_to_f32(w_router[n * H + k]);
            }
            out_unpad[t * UNPAD_N + n] = f16_round(acc);
        }
        for n in 0..PAD_N {
            let mut acc = 0.0f32;
            for k in 0..H {
                acc += f16_bits_to_f32(x[t * H + k]) * f16_bits_to_f32(w_router_pad[n * H + k]);
            }
            out_pad[t * PAD_N + n] = f16_round(acc);
        }
        // Cols 0..257 match bit-exactly; cols 257..264 remain zero.
        for n in 0..UNPAD_N {
            assert_eq!(
                out_pad[t * PAD_N + n].to_bits(),
                out_unpad[t * UNPAD_N + n].to_bits(),
                "router mismatch at token={t}, col={n}"
            );
        }
        for n in UNPAD_N..PAD_N {
            assert_eq!(out_pad[t * PAD_N + n], 0.0);
        }
    }

    // Algebraic `sigmoid(g)` pre-mul parity:
    //   sigmoid(g) * ((silu(a) * b) @ W2^T)  ==  ((sigmoid(g) * silu(a) * b) @ W2^T)
    let a: Vec<f32> = (0..INTER).map(|_| f16_round(rng.next_f32(-2.0, 2.0))).collect();
    let b: Vec<f32> = (0..INTER).map(|_| f16_round(rng.next_f32(-1.5, 1.5))).collect();
    let w2: Vec<f32> = (0..H * INTER).map(|_| f16_round(rng.next_f32(-0.2, 0.2))).collect();

    for &g_raw in &[-12.0f32, -3.0, -0.5, 0.0, 0.7, 2.5, 8.0] {
        let g = f16_round(g_raw);
        let sg = sigmoid_f32(g);

        let mid_post: Vec<f32> = (0..INTER).map(|i| f16_round(silu_f32(a[i]) * b[i])).collect();
        let mid_pre: Vec<f32> = (0..INTER)
            .map(|i| f16_round(sg * silu_f32(a[i]) * b[i]))
            .collect();

        let mut max_err = 0.0f32;
        let mut max_abs_pre = 0.0f32;
        for h in 0..H {
            let mut acc_post = 0.0f32;
            let mut acc_pre = 0.0f32;
            for i in 0..INTER {
                let w = w2[h * INTER + i];
                acc_post += mid_post[i] * w;
                acc_pre += mid_pre[i] * w;
            }
            let y_post = f16_round(sg * f16_round(acc_post));
            let y_pre = f16_round(acc_pre);
            assert!(y_post.is_finite() && y_pre.is_finite());
            max_err = max_err.max((y_post - y_pre).abs());
            max_abs_pre = max_abs_pre.max(y_pre.abs());
        }
        assert!(
            max_err < 1e-3,
            "sigmoid(g) pre-mul mismatch for g={g_raw}: max_err={max_err}"
        );
        if g_raw == -12.0 {
            assert!(sg < 1e-5, "sigmoid(-12.0) expected < 1e-5, got {sg}");
            assert!(
                max_abs_pre < 1e-4,
                "g=-12.0 contribution should be negligible, got {max_abs_pre}"
            );
        }
    }
}

// =========================================================================
// #6 `Fp8HalfRing` Sizing, Alignment, LRU Eviction & CUDA-Graph Isolation
// =========================================================================

struct MockRingSlot {
    tag: Option<Fp8DenseKey>,
    lru_tick: u64,
}

struct MockFp8HalfRingLru {
    slots: Vec<MockRingSlot>,
    slot_bytes: usize,
    tick: u64,
    hits: u64,
    misses: u64,
    evictions: u64,
    graph_bypasses: u64,
}

impl MockFp8HalfRingLru {
    fn new(tp: usize, slot_bytes: usize) -> Self {
        let count = fp8_half_ring_slot_count(tp);
        Self {
            slots: (0..count).map(|_| MockRingSlot { tag: None, lru_tick: 0 }).collect(),
            slot_bytes,
            tick: 0,
            hits: 0,
            misses: 0,
            evictions: 0,
            graph_bypasses: 0,
        }
    }

    fn next_tick(&mut self) -> u64 {
        self.tick += 1;
        self.tick
    }

    fn victim(&self) -> usize {
        if let Some(empty) = self.slots.iter().position(|s| s.tag.is_none()) {
            return empty;
        }
        self.slots
            .iter()
            .enumerate()
            .min_by_key(|(_, s)| s.lru_tick)
            .map(|(i, _)| i)
            .unwrap()
    }

    fn access(&mut self, key: Fp8DenseKey, req_bytes: usize, in_cuda_graph: bool) -> Result<usize, ()> {
        if req_bytes > self.slot_bytes {
            return Err(());
        }
        if in_cuda_graph {
            // Fixed slot[0], tag invalidated immediately so post-graph eager never trusts stale data.
            self.slots[0].tag = None;
            self.slots[0].lru_tick = 0;
            self.graph_bypasses += 1;
            return Ok(0);
        }
        if let Some(idx) = self.slots.iter().position(|s| s.tag == Some(key)) {
            self.hits += 1;
            self.slots[idx].lru_tick = self.next_tick();
            return Ok(idx);
        }
        self.misses += 1;
        let v = self.victim();
        if self.slots[v].tag.is_some() {
            self.evictions += 1;
        }
        self.slots[v].tag = Some(key);
        self.slots[v].lru_tick = self.next_tick();
        Ok(v)
    }
}

#[test]
fn beta9_opt6_fp8_half_ring_sizing_alignment_lru_and_graph_isolation() {
    // 1. Direct public `common::gemm::Fp8HalfRing` API checks on MockCpu runtime.
    assert_eq!(fp8_half_ring_slot_count(0), 2);
    assert_eq!(fp8_half_ring_slot_count(1), 2);
    assert_eq!(fp8_half_ring_slot_count(2), 4);
    assert_eq!(fp8_half_ring_slot_count(4), 4);
    assert_eq!(fp8_half_ring_slot_count(8), 4);

    let rt = CudaRuntime::new_mock(1, DEFAULT_MOCK_T10_MEM_BYTES);
    let stream = rt.create_stream().unwrap();

    let mut ring_tp1 = Fp8HalfRing::create(&rt, 1, 300).unwrap();
    assert_eq!(ring_tp1.num_slots(), 2);
    assert_eq!(ring_tp1.slot_bytes(), 512);
    assert_eq!(ring_tp1.slot_bytes() % 256, 0);
    assert_eq!(ring_tp1.vram_bytes(), 1024);
    assert_eq!(ring_tp1.hits(), 0);
    assert_eq!(ring_tp1.misses(), 0);
    assert_eq!(ring_tp1.evictions(), 0);
    assert_eq!(ring_tp1.prefetches(), 0);
    assert_eq!(ring_tp1.graph_bypasses(), 0);
    assert_eq!(ring_tp1.slot_tag(0), None);
    assert_eq!(ring_tp1.slot_tag(1), None);
    assert!(!ring_tp1.contains((0, 0)));
    ring_tp1.sync_slot0_after_graph(&stream).unwrap();
    assert_eq!(ring_tp1.slot_tag(0), None);
    ring_tp1.invalidate_all();
    ring_tp1.reset_stats();

    let ring_tp4 = Fp8HalfRing::create(&rt, 4, 4096).unwrap();
    assert_eq!(ring_tp4.num_slots(), 4);
    assert_eq!(ring_tp4.slot_bytes(), 4096);
    assert_eq!(ring_tp4.vram_bytes(), 16_384);
    assert_eq!(ring_tp4.slot_tag(3), None);
    assert_eq!(ring_tp4.slot_tag(4), None);

    let ring_clamped = Fp8HalfRing::create_with_slots(&rt, 0, 10).unwrap();
    assert_eq!(ring_clamped.num_slots(), 1);
    assert_eq!(ring_clamped.slot_bytes(), 256);

    // 2. Reference LRU eviction & CUDA-Graph fixed slot[0] tag invalidation invariants.
    //    (Internal `prefetch_with` / `gemm_or_dequant_with` hooks are directly exercised by
    //     `common::gemm::tests::fp8_half_ring_*`.)
    let mut lru = MockFp8HalfRingLru::new(1, 1024);
    assert_eq!(lru.access((0, 0), 512, false), Ok(0));
    assert_eq!(lru.access((0, 1), 512, false), Ok(1));
    assert_eq!(lru.access((0, 0), 512, false), Ok(0)); // hit refreshes (0,0) as MRU
    assert_eq!(lru.hits, 1);
    assert_eq!(lru.access((0, 2), 512, false), Ok(1)); // MUST evict LRU slot 1 ((0,1))
    assert_eq!(lru.evictions, 1);
    assert_eq!(lru.slots[0].tag, Some((0, 0)));
    assert_eq!(lru.slots[1].tag, Some((0, 2)));
    assert!(lru.access((0, 3), 2048, false).is_err()); // oversize leaves tags untouched
    assert_eq!(lru.slots[0].tag, Some((0, 0)));
    assert_eq!(lru.slots[1].tag, Some((0, 2)));
    assert_eq!(lru.access((1, 0), 512, true), Ok(0)); // graph bypass -> fixed slot[0] invalidated
    assert_eq!(lru.graph_bypasses, 1);
    assert_eq!(lru.slots[0].tag, None);
    assert_eq!(lru.slots[1].tag, Some((0, 2)));
    assert_eq!(lru.access((0, 0), 512, false), Ok(0)); // post-graph eager MUST miss slot[0]
    assert_eq!(lru.misses, 4);
    assert_eq!(lru.evictions, 1);
}

// =========================================================================
// #7 SP4 9-Row Halo PLE Stitching Parity (d=3, k=4, state_len=9)
// =========================================================================

const PLE_CONV_K: usize = 4;
const PLE_CONV_D: usize = 3;
const PLE_STATE_LEN: usize = (PLE_CONV_K - 1) * PLE_CONV_D; // 9
const PLE_DIM: usize = 8; // compact test width (exact element-wise independence across dims)
const PAD_SENTINEL: u16 = 0x7bff; // finite max FP16 sentinel detecting ANY padding leak

#[derive(Clone, Copy)]
enum Sp4LayoutRef {
    SingleBatch {
        total_tokens: usize,
        t_local: usize,
    },
    ThreeMb {
        total_tokens: usize,
        mb_starts: [usize; 3],
        mb_lens: [usize; 3],
        mb_t_locs: [usize; 3],
    },
}

impl Sp4LayoutRef {
    fn num_mbs(self) -> usize {
        match self {
            Self::SingleBatch { .. } => 1,
            Self::ThreeMb { .. } => 3,
        }
    }

    fn total_tokens(self) -> usize {
        match self {
            Self::SingleBatch { total_tokens, .. } | Self::ThreeMb { total_tokens, .. } => {
                total_tokens
            }
        }
    }

    fn span(self, mb_idx: usize, rank: usize) -> (usize, usize, usize) {
        match self {
            Self::SingleBatch {
                total_tokens,
                t_local,
            } => {
                let gs = (rank * t_local).min(total_tokens);
                let ge = ((rank + 1) * t_local).min(total_tokens);
                (gs, ge, t_local)
            }
            Self::ThreeMb {
                total_tokens,
                mb_starts,
                mb_lens,
                mb_t_locs,
            } => {
                let mb_s = mb_starts[mb_idx];
                let mb_e = (mb_s + mb_lens[mb_idx]).min(total_tokens);
                let tl = mb_t_locs[mb_idx];
                let gs = (mb_s + rank * tl).min(mb_e);
                let ge = (mb_s + (rank + 1) * tl).min(mb_e);
                (gs, ge, tl)
            }
        }
    }

    fn owner_of(self, g: usize, tp: usize) -> Option<(usize, usize, usize)> {
        if g >= self.total_tokens() {
            return None;
        }
        for m in 0..self.num_mbs() {
            for r in 0..tp {
                let (gs, ge, _) = self.span(m, r);
                if g >= gs && g < ge {
                    return Some((m, r, g - gs));
                }
            }
        }
        None
    }
}

fn dilated_conv1d_step_f16(
    taps: [&[u16; PLE_DIM]; PLE_CONV_K],
    weights: &[[f32; PLE_CONV_K]; PLE_DIM],
) -> [u16; PLE_DIM] {
    let mut out = [0u16; PLE_DIM];
    for d in 0..PLE_DIM {
        let mut acc = 0.0f32;
        for j in 0..PLE_CONV_K {
            acc = f16_bits_to_f32(taps[j][d]).mul_add(weights[d][j], acc);
        }
        out[d] = f32_to_f16_bits(acc);
    }
    out
}

fn run_unsharded_ple_conv(
    inputs: &[[u16; PLE_DIM]],
    init_states: &[[[u16; PLE_DIM]; PLE_STATE_LEN]],
    cu_seqlens: &[usize],
    weights: &[[f32; PLE_CONV_K]; PLE_DIM],
) -> (Vec<[u16; PLE_DIM]>, Vec<[[u16; PLE_DIM]; PLE_STATE_LEN]>) {
    let mut out = vec![[0u16; PLE_DIM]; inputs.len()];
    let mut final_states = init_states.to_vec();
    for s in 0..(cu_seqlens.len() - 1) {
        let s0 = cu_seqlens[s];
        let s1 = cu_seqlens[s + 1];
        let seq_len = s1 - s0;
        let get_row = |rel: isize| -> &[u16; PLE_DIM] {
            if rel < 0 {
                &init_states[s][(PLE_STATE_LEN as isize + rel) as usize]
            } else {
                &inputs[s0 + rel as usize]
            }
        };
        for rel in 0..seq_len {
            let r = rel as isize;
            let taps = [get_row(r - 9), get_row(r - 6), get_row(r - 3), get_row(r)];
            out[s0 + rel] = dilated_conv1d_step_f16(taps, weights);
        }
        for k in 0..PLE_STATE_LEN {
            let rel = seq_len as isize - PLE_STATE_LEN as isize + k as isize;
            final_states[s][k] = *get_row(rel);
        }
    }
    (out, final_states)
}

fn run_sp4_halo_ple_conv(
    layout: Sp4LayoutRef,
    tp: usize,
    inputs: &[[u16; PLE_DIM]],
    init_states: &[[[u16; PLE_DIM]; PLE_STATE_LEN]],
    cu_seqlens: &[usize],
    weights: &[[f32; PLE_CONV_K]; PLE_DIM],
) -> (Vec<[u16; PLE_DIM]>, Vec<[[u16; PLE_DIM]; PLE_STATE_LEN]>) {
    let num_mbs = layout.num_mbs();
    let num_seqs = cu_seqlens.len() - 1;
    let total_tokens = layout.total_tokens();

    // 1. Shard inputs per (rank, mb) with PAD_SENTINEL filling padded slots (`t_pad > total_tokens`).
    let mut shards: Vec<Vec<Vec<[u16; PLE_DIM]>>> = vec![vec![Vec::new(); num_mbs]; tp];
    for r in 0..tp {
        for m in 0..num_mbs {
            let (gs, ge, cap) = layout.span(m, r);
            let mut buf = vec![[PAD_SENTINEL; PLE_DIM]; cap];
            for loc in 0..(ge - gs) {
                buf[loc] = inputs[gs + loc];
            }
            shards[r][m] = buf;
        }
    }

    // 2. Build deterministic halo schedule (shard tails + interior sequence ends).
    let tail_per_rank = num_mbs * PLE_STATE_LEN;
    let mut global_to_slot: HashMap<usize, (usize, usize)> = HashMap::new();
    let mut extra_per_rank: Vec<Vec<(usize, usize, usize)>> = vec![Vec::new(); tp]; // (m, loc, slot)
    for r in 0..tp {
        for m in 0..num_mbs {
            let (gs, ge, _) = layout.span(m, r);
            let vlen = ge - gs;
            let tail_n = vlen.min(PLE_STATE_LEN);
            for k in 0..tail_n {
                let g = gs + (vlen - tail_n) + k;
                global_to_slot.insert(g, (r, m * PLE_STATE_LEN + k));
            }
        }
    }
    for s in 0..num_seqs {
        let s0 = cu_seqlens[s];
        let s1 = cu_seqlens[s + 1];
        let need = (s1 - s0).min(PLE_STATE_LEN);
        for g in (s1 - need)..s1 {
            if !global_to_slot.contains_key(&g) {
                let (m, owner_r, loc) = layout.owner_of(g, tp).unwrap();
                let slot = tail_per_rank + extra_per_rank[owner_r].len();
                extra_per_rank[owner_r].push((m, loc, slot));
                global_to_slot.insert(g, (owner_r, slot));
            }
        }
    }
    let rows_per_rank = tail_per_rank + extra_per_rank.iter().map(Vec::len).max().unwrap_or(0);

    // 3. AllGather halo buffer filled with PAD_SENTINEL except valid packed tail/extra rows.
    let mut all_halo = vec![[PAD_SENTINEL; PLE_DIM]; tp * rows_per_rank];
    for r in 0..tp {
        for m in 0..num_mbs {
            let (gs, ge, _) = layout.span(m, r);
            let vlen = ge - gs;
            let tail_n = vlen.min(PLE_STATE_LEN);
            for k in 0..tail_n {
                let row = shards[r][m][vlen - tail_n + k];
                assert_ne!(row[0], PAD_SENTINEL, "padding row leaked into shard tail halo");
                all_halo[r * rows_per_rank + m * PLE_STATE_LEN + k] = row;
            }
        }
        for &(m, loc, slot) in &extra_per_rank[r] {
            let row = shards[r][m][loc];
            assert_ne!(row[0], PAD_SENTINEL, "padding row leaked into extra halo");
            all_halo[r * rows_per_rank + slot] = row;
        }
    }

    // 4. Each rank computes its owned spans using ONLY init_state, local shard, or all_halo.
    let mut assembled_out = vec![[PAD_SENTINEL; PLE_DIM]; total_tokens];
    for r in 0..tp {
        for m in 0..num_mbs {
            let (gs, ge, _) = layout.span(m, r);
            for g in gs..ge {
                let seq = (0..num_seqs)
                    .find(|&s| g >= cu_seqlens[s] && g < cu_seqlens[s + 1])
                    .unwrap();
                let s0 = cu_seqlens[seq];
                let rel = (g - s0) as isize;
                let fetch = |target_rel: isize| -> [u16; PLE_DIM] {
                    if target_rel < 0 {
                        return init_states[seq][(PLE_STATE_LEN as isize + target_rel) as usize];
                    }
                    let tg = s0 + target_rel as usize;
                    if tg >= gs && tg < ge {
                        let v = shards[r][m][tg - gs];
                        assert_ne!(v[0], PAD_SENTINEL);
                        v
                    } else {
                        let &(hr, hslot) = global_to_slot
                            .get(&tg)
                            .expect("cross-rank/MB predecessor row missing from 9-row halo");
                        let v = all_halo[hr * rows_per_rank + hslot];
                        assert_ne!(v[0], PAD_SENTINEL);
                        v
                    }
                };
                let t0 = fetch(rel - 9);
                let t1 = fetch(rel - 6);
                let t2 = fetch(rel - 3);
                let t3 = fetch(rel);
                assembled_out[g] = dilated_conv1d_step_f16([&t0, &t1, &t2, &t3], weights);
            }
        }
    }

    // 5. Every rank updates identical `final_states` from init_state + all_halo.
    let mut final_states = init_states.to_vec();
    for s in 0..num_seqs {
        let s0 = cu_seqlens[s];
        let s1 = cu_seqlens[s + 1];
        let seq_len = s1 - s0;
        for k in 0..PLE_STATE_LEN {
            let rel = seq_len as isize - PLE_STATE_LEN as isize + k as isize;
            final_states[s][k] = if rel < 0 {
                init_states[s][(PLE_STATE_LEN as isize + rel) as usize]
            } else {
                let tg = s0 + rel as usize;
                let &(hr, hslot) = global_to_slot.get(&tg).unwrap();
                all_halo[hr * rows_per_rank + hslot]
            };
        }
    }

    (assembled_out, final_states)
}

#[test]
fn beta9_opt7_sp4_9row_halo_ple_stitching_bit_exact_parity() {
    let mut rng = Xorshift64::new(0xB907_9000);
    let mut weights = [[0.0f32; PLE_CONV_K]; PLE_DIM];
    for d in 0..PLE_DIM {
        for j in 0..PLE_CONV_K {
            weights[d][j] = rng.next_f32(-0.4, 0.4);
        }
    }
    let gen_rows = |rng: &mut Xorshift64, n: usize| -> Vec<[u16; PLE_DIM]> {
        (0..n)
            .map(|_| std::array::from_fn(|_| f32_to_f16_bits(rng.next_f32(-0.9, 0.9))))
            .collect()
    };
    let gen_states = |rng: &mut Xorshift64, num_seqs: usize| -> Vec<[[u16; PLE_DIM]; PLE_STATE_LEN]> {
        (0..num_seqs)
            .map(|_| {
                std::array::from_fn(|_| {
                    std::array::from_fn(|_| f32_to_f16_bits(rng.next_f32(-0.5, 0.5)))
                })
            })
            .collect()
    };

    // Case 1: Short shard `T_local < 9` (`total_tokens = 12`, `tp = 4`, `t_local = 3`)
    let in1 = gen_rows(&mut rng, 12);
    let st1 = gen_states(&mut rng, 1);
    let (exp1, exp_st1) = run_unsharded_ple_conv(&in1, &st1, &[0, 12], &weights);
    let (got1, got_st1) = run_sp4_halo_ple_conv(
        Sp4LayoutRef::SingleBatch {
            total_tokens: 12,
            t_local: 3,
        },
        4,
        &in1,
        &st1,
        &[0, 12],
        &weights,
    );
    assert_eq!(got1, exp1, "T_local=3 SP4 PLE output must be bit-exact");
    assert_eq!(got_st1, exp_st1, "T_local=3 SP4 PLE final state must be bit-exact");

    // Case 2: Padding-row exclusion (`t_pad = 8 > total_tokens = 5` on TP4, rank 3 empty)
    let in2 = gen_rows(&mut rng, 5);
    let st2 = gen_states(&mut rng, 1);
    let (exp2, exp_st2) = run_unsharded_ple_conv(&in2, &st2, &[0, 5], &weights);
    let (got2, got_st2) = run_sp4_halo_ple_conv(
        Sp4LayoutRef::SingleBatch {
            total_tokens: 5,
            t_local: 2,
        },
        4,
        &in2,
        &st2,
        &[0, 5],
        &weights,
    );
    assert_eq!(got2, exp2, "padded empty-tail SP4 PLE output must be bit-exact");
    assert_eq!(got_st2, exp_st2);

    // Case 3: 3-MB disjoint sub-shard Rank `tp-1` MB `m` -> Rank `0` MB `m+1` handoff
    //         + boundary-crossing short multi-sequence batch (`num_seqs = 3`) + padding (`t_pad > total_tokens`)
    let cu3 = [0usize, 7, 29, 45];
    let in3 = gen_rows(&mut rng, 45);
    let st3 = gen_states(&mut rng, 3);
    let layout3 = Sp4LayoutRef::ThreeMb {
        total_tokens: 45,
        mb_starts: [0, 17, 32],
        mb_lens: [17, 15, 13],
        mb_t_locs: [5, 4, 4], // padded total = 4*(5+4+4) = 52 > 45!
    };
    let (exp3, exp_st3) = run_unsharded_ple_conv(&in3, &st3, &cu3, &weights);
    let (got3, got_st3) = run_sp4_halo_ple_conv(layout3, 4, &in3, &st3, &cu3, &weights);
    assert_eq!(got3, exp3, "3-MB multi-seq padded SP4 PLE output must be bit-exact");
    assert_eq!(got_st3, exp_st3, "3-MB multi-seq padded SP4 PLE final states must be bit-exact");
}

// =========================================================================
// #8 Profiler Contract, Metrics Additive Compat & Non-Qwen4 Isolation
// =========================================================================

static PROFILER_MAILBOX_LOCK: Mutex<()> = Mutex::new(());

#[test]
fn beta9_opt8_profiler_metrics_and_non_qwen4_isolation_contract() {
    assert_eq!(PROMETHEUS_METRIC_GROUP_COUNT, 54);
    assert_eq!(PROMETHEUS_PREFILL_STAGE_METRIC_GROUP_COUNT, 3);
    assert_eq!(PrefillStageKind::ALL.len(), PREFILL_STAGE_COUNT);
    assert_eq!(SCHEMA_HASH, "c701-v022-beta11-int8v2-ssot-20261231");

    // 1. Follower ranks (`is_rank0 == false`) are zero-overhead no-ops.
    let mut follower = PrefillStageProfiler::new(false);
    assert_eq!(follower.mode(), PrefillProfilerMode::Disabled);
    follower.begin_step(4096, 32_768, PrefillFastPathFlags::default());
    assert!(!follower.is_active());
    follower.add_stage_ms(PrefillStageKind::Gdn, 99.0);
    assert!(follower.finish_step_with_publish(None, false).is_none());
    assert!(follower.take_last_snapshot().is_none());

    // 2. Rank-0 emits 9-stage snapshot, and mailbox -> EngineMetrics preserves 54 core groups.
    let fp = PrefillFastPathFlags {
        hc_fp16_fused: true,
        qsa_rev32k: true,
        split_index_qk: true,
        moe_gdn_strided: true,
        async_ag_i32: true,
        fp8_half_ring: false,
        sp4_l0_ple: true,
        ..Default::default()
    };
    let snap = {
        let _guard = PROFILER_MAILBOX_LOCK.lock().unwrap();
        let _ = drain_published_prefill_stage_snapshots();

        let mut prof = PrefillStageProfiler::new(true);
        assert_eq!(prof.mode(), PrefillProfilerMode::HostInstant);
        prof.begin_step(4096, 32_768, fp);
        prof.add_stage_ms(PrefillStageKind::EmbedPle, 2.0);
        prof.add_stage_ms(PrefillStageKind::Hc, 4.0);
        prof.add_stage_ms(PrefillStageKind::Gdn, 30.0);
        prof.add_stage_ms(PrefillStageKind::QsaIndexer, 10.0);
        prof.add_stage_ms(PrefillStageKind::QsaAttn, 20.0);
        prof.add_stage_ms(PrefillStageKind::FullOrSwaAttn, 1.0);
        prof.add_stage_ms(PrefillStageKind::MoeOrMlp, 50.0);
        prof.add_stage_ms(PrefillStageKind::CommAr, 15.0);
        prof.add_stage_ms(PrefillStageKind::LmHead, 3.0);
        let emitted = prof.finish_step_with_publish(None, true).expect("rank0 snapshot");
        assert_eq!(prof.take_last_snapshot(), Some(emitted.clone()));
        assert!(prof.take_last_snapshot().is_none());

        let drained = drain_published_prefill_stage_snapshots();
        assert_eq!(drained.len(), 1);
        assert_eq!(drained[0], emitted);
        // Second drain is empty.
        assert!(drain_published_prefill_stage_snapshots().is_empty());
        // Direct publish round-trip also works.
        publish_prefill_stage_snapshot(emitted.clone());
        let drained2 = drain_published_prefill_stage_snapshots();
        assert_eq!(drained2, vec![emitted.clone()]);
        emitted
    };

    let metrics = EngineMetrics::default();
    let idle_prom = metrics.render_prometheus("Qwen4-35B-A3B-NVFP4");
    for group in PROMETHEUS_PREFILL_STAGE_METRIC_GROUPS {
        assert!(!idle_prom.contains(group), "idle /metrics must omit {group}");
    }
    metrics.record_prefill_stage_snapshot(snap);
    assert_eq!(metrics.prefill_stage_samples(), 1);
    let prom = metrics.render_prometheus("Qwen4-35B-A3B-NVFP4");
    let type_names: Vec<&str> = prom
        .lines()
        .filter_map(|l| l.strip_prefix("# TYPE "))
        .filter_map(|r| r.split_whitespace().next())
        .collect();
    let unique: HashSet<&str> = type_names.iter().copied().collect();
    assert_eq!(type_names.len(), unique.len(), "duplicate # TYPE declarations");
    for group in PROMETHEUS_METRIC_GROUPS_V3 {
        assert!(unique.contains(group), "missing core v3 group: {group}");
    }
    for group in PROMETHEUS_PREFILL_STAGE_METRIC_GROUPS {
        assert!(unique.contains(group), "missing beta9 additive group: {group}");
    }
    assert!(prom.contains("sm75_prefill_stage_seconds_total{engine=\"0\",model_name=\"Qwen4-35B-A3B-NVFP4\",stage=\"gdn\"} 0.030000"));
    assert!(prom.contains("sm75_prefill_last_step_ms{engine=\"0\",model_name=\"Qwen4-35B-A3B-NVFP4\",stage=\"moe_or_mlp\"} 50.000"));
    assert!(prom.contains("sm75_prefill_last_step_info{"));

    // Sanitize non-finite stage inputs cleanly.
    metrics.record_prefill_stage_snapshot(PrefillStageSnapshot {
        tokens: 64,
        max_vis: 64,
        total_ms: f64::NAN,
        stage_ms: [f64::INFINITY, -5.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        fast_paths: PrefillFastPathFlags::default(),
    });
    assert!(metrics
        .render_prometheus("Qwen4-35B-A3B-NVFP4")
        .lines()
        .filter(|l| !l.trim().is_empty() && !l.starts_with('#'))
        .all(|l| l
            .split_whitespace()
            .last()
            .and_then(|v| v.parse::<f64>().ok())
            .is_some_and(f64::is_finite)));

    // 3. Sm75Config & EffectiveRuntimeConfig Beta9 defaults + DebugOverrides fingerprint impact.
    let cfg_def = Sm75Config::default();
    assert_eq!(cfg_def.fp8_half_ring, "auto");
    assert!(!cfg_def.effective_fp8_half_ring());
    assert!(cfg_def.beta9_hc_fp16_fused);
    assert!(cfg_def.beta9_qsa_rev32k);
    assert!(cfg_def.beta9_split_index_qk);
    assert!(cfg_def.beta9_moe_gdn_strided);
    assert!(cfg_def.beta9_async_ag_i32);
    assert!(cfg_def.beta9_sp4_l0_ple);

    let hw = HardwareTopologyProfile::reference_4xt10();
    let tune_def = RtTuningConfig::default();
    assert_eq!(tune_def.fp8_half_ring, AutoBool::Auto);
    let eff_nvfp4 = EffectiveRuntimeConfig::resolve_with_typed_debug_overrides(
        &tune_def,
        &hw,
        ModelArch::Qwen4Moe35BA3B,
        QuantScheme::Nvfp4Mixed,
        DebugOverrides::default(),
    );
    assert!(!eff_nvfp4.fp8_half_ring);
    assert!(!eff_nvfp4
        .to_cli_args(CliEmitMode::Minimal)
        .iter()
        .any(|a| a == "--fp8-half-ring"));

    let eff_q38_fp8 = EffectiveRuntimeConfig::resolve_with_typed_debug_overrides(
        &tune_def,
        &hw,
        ModelArch::Qwen38Dense27B,
        QuantScheme::Fp8,
        DebugOverrides::default(),
    );
    assert!(eff_q38_fp8.fp8_half_ring);
    assert!(eff_q38_fp8.prefill_fast_path_flags().fp8_half_ring);

    let eff_muse_nvfp4 = EffectiveRuntimeConfig::resolve_with_typed_debug_overrides(
        &tune_def,
        &hw,
        ModelArch::MuseGlimmer15_30B,
        QuantScheme::Nvfp4Mixed,
        DebugOverrides::default(),
    );
    assert!(!eff_muse_nvfp4.fp8_half_ring);

    for env_key in [
        "SM75_BETA9_HC_FP16_FUSED",
        "SM75_BETA9_QSA_REV32K",
        "SM75_BETA9_SPLIT_INDEX_QK",
        "SM75_BETA9_MOE_GDN_STRIDED",
        "SM75_BETA9_ASYNC_AG_I32",
        "SM75_BETA9_SP4_L0_PLE",
    ] {
        let ov = DebugOverrides::from_iter([(env_key, "0")]);
        let eff_ov = EffectiveRuntimeConfig::resolve_with_typed_debug_overrides(
            &tune_def,
            &hw,
            ModelArch::Qwen4Moe35BA3B,
            QuantScheme::Nvfp4Mixed,
            ov,
        );
        assert_ne!(
            eff_ov.config_fingerprint, eff_nvfp4.config_fingerprint,
            "{env_key}=0 must mutate config_fingerprint"
        );
    }

    // 4. Non-Qwen4 mock runners initialize cleanly with beta9 profiler fallback on MockCpu.
    let rt = CudaRuntime::new_mock(4, DEFAULT_MOCK_T10_MEM_BYTES);
    let mut prof_mock = PrefillStageProfiler::with_cuda_events(true, Arc::clone(&rt));
    assert_eq!(prof_mock.mode(), PrefillProfilerMode::HostInstant);
    prof_mock.begin_step(256, 512, PrefillFastPathFlags::default());
    prof_mock.add_stage_ms(PrefillStageKind::FullOrSwaAttn, 4.5);
    assert!(prof_mock.finish_step_with_publish(None, false).is_some());

    let mut q38_cfg = Sm75Config {
        arch: ModelArch::Qwen38Dense27B,
        quant: QuantScheme::Fp8,
        topology: ParallelTopology::auto_for_gpus(4, ModelArch::Qwen38Dense27B, false),
        ..Default::default()
    };
    q38_cfg.normalize_and_validate().unwrap();
    assert!(q38_cfg.effective_fp8_half_ring());
    let q38_ctx = ModelExecutionContext::new(q38_cfg, 0, 0, Arc::clone(&rt), None).unwrap();
    let q38 = Qwen35Model::new(q38_ctx).unwrap();
    assert_eq!(q38.geometry().arch, ModelArch::Qwen38Dense27B);

    let mut muse_cfg = Sm75Config {
        arch: ModelArch::MuseGlimmer15_30B,
        quant: QuantScheme::Nvfp4Mixed,
        topology: ParallelTopology::auto_for_gpus(4, ModelArch::MuseGlimmer15_30B, false),
        ..Default::default()
    };
    muse_cfg.normalize_and_validate().unwrap();
    assert!(!muse_cfg.effective_fp8_half_ring());
    let muse_ctx = ModelExecutionContext::new(muse_cfg, 0, 0, rt, None).unwrap();
    let muse = MuseGlimmerModel::new(muse_ctx).unwrap();
    assert_eq!(muse.geometry().arch, ModelArch::MuseGlimmer15_30B);
}
